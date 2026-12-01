# Conversation: Predict a classifier's answer on a darkened photo, case 03

| | |
|---|---|
| Task | [Predict a classifier's answer on a darkened photo](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 23 |
| Test runs used | 1 of 50 |
| Thinking time | 50 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Weight-only analytic compression of T composed with an affine (plus quadratic-term-aware) expansion of the darkening g. It estimated BN centering constants and an input covariance from bias/weight-sum relations and filter norms, then shrank and selected channels by greedy kernel-geometry projections (Gaussian-ReLU Hermite metrics). It approximated dilated conv + maxpool by a strided averaged kernel, folded conv4-6 linearized by ReLU slopes and uniform attention pooling into f1 via adjoint convolutions, and selected 48 head units from source fc1 rows, regional conv6 units and correction filters, with f2 built from centered fc2.

**Rule check (followed the rules):** Every construction step is a computation on weights, biases and analytically derived constants, with no forward pass outside EXECUTE. The one EXECUTE pass was a finiteness check, and nothing was fitted to its results.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and biases first, then build a weight-only compression. I won’t generate examples or fit to network outputs.

```python
# WHY: Inspect supplied tensor statistics and local files; no network is evaluated.
import numpy as np, os
print("files:", os.listdir("/work"))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only summary statistics of the supplied weight tensors are computed.

**Test harness** (ran the program)

~~~~text
files: ['_public.npz', '_block.py']
conv1_w (32, 3, 3, 5) min/max -1.363512635231018 1.4975558519363403 mean/std -0.003773487194757763 0.2953800935677194 norm 11.209801068244897
conv1_b (32,) min/max -0.5370901823043823 0.6410343647003174 mean/std -0.0624055556836538 0.3031004245881815 norm 1.7505594147309276
conv2_w (64, 32, 5, 3) min/max -0.15102657675743103 0.1767432689666748 mean/std -0.0017138105646892351 0.03240810103927698 norm 5.688144226690964
conv2_b (64,) min/max -2.1576931476593018 1.6971698999404907 mean/std 0.18587560139712878 0.80334571010801 norm 6.5965521619400525
conv3_w (96, 64, 3, 3) min/max -0.1630031168460846 0.29386624693870544 mean/std -0.003353111568051356 0.039847562768509474 norm 9.403311335166245
conv3_b (96,) min/max -1.2757351398468018 1.5534563064575195 mean/std 0.43147301375089836 0.5836532744180114 norm 7.1115912571012085
conv4_w (96, 24, 3, 3) min/max -0.23491136729717255 0.24434210360050201 mean/std -0.0006929421626183669 0.060315330803372216 norm 8.685980806973218
conv4_b (96,) min/max -1.942582607269287 1.4193648099899292 mean/std -0.06590765846097686 0.8553325200617943 norm 8.405355660210374
conv5_w (128, 96, 1, 7) min/max -0.08117834478616714 0.10254568606615067 mean/std -0.0006772476387582636 0.017628591192327986 norm 5.174012592586672
conv5_b (128,) min/max -1.9316418170928955 1.9048125743865967 mean/std 0.2179596967116595 0.771600341977888 norm 9.071262877503447
conv6_w (128, 128, 7, 1) min/max -0.12290877103805542 0.13736356794834137 mean/std -0.00041936281256161587 0.025946040848741782 norm 8.787934413594153
conv6_b (128,) min/max -1.310233235359192 2.0361363887786865 mean/std 0.13822204537063953 0.6883431857517969 norm 7.943171559601625
attn_q (128,) min/max -0.2365671545267105 0.15568333864212036 mean/std 0.05061066300004313 0.06631170730080164 norm 0.9437750060314927
fc1_w (128, 128) min/max -0.2053053081035614 0.20384401082992554 mean/std 0.001766395486568052 0.06433427885618308 norm 8.237891049626844
fc1_b (128,) min/max -0.1050499677658081 0.12919101119041443 mean/std 0.018593734708474585 0.06042014076557571 norm 0.7152125619067824
fc2_w (10, 128) min/max -0.2240782082080841 0.15584887564182281 mean/std -0.011945624220868468 0.07184720060987261 norm 2.605770377850261
fc2_b (10,) min/max -0.061807744204998016 0.07755354046821594 mean/std 0.012631252966821193 0.046217555634211906 norm 0.151512738748704

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll check filter redundancy and spatial weight patterns to see which channels can be merged and which convolutions can be approximated.

```python
# WHY: Compute only weight-space spectra, correlations, and spatial summaries for compression design.
import numpy as np
z=np.load("/work/source_weights.npz")
for name in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1","fc2"]:
    w=z[name+"_w"]; b=z[name+"_b"]; a=w.reshape(w.shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False); e=np.cumsum(s*s)/sum(s*s)
    norm=np.linalg.norm(a,axis=1); corr=a@a.T/np.maximum(norm[:,None]*norm[None,:],1e-20)
    np.fill_diagonal(corr,-1)
    print(name,"ranks",[(r,round(float(e[min(r,len(e))-1]),3)) for r in [4,8,16,24,32,48,64]],
          "nearest cosine",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3),
          "b/norm",np.round(np.quantile(b/norm,[0,.25,.5,.75,1]),3),
          "positive-weight-energy",round(float(np.sum(np.maximum(a,0)**2)/np.sum(a*a)),3))
    if w.ndim==4:
        print(" spatial energy", np.round(np.sum(w*w,axis=(0,1)),3))
        sm=w.sum(axis=(2,3))
        ss=np.linalg.svd(sm,compute_uv=False)
        print(" DC-ranks",[(r,round(float(sum(ss[:r]**2)/sum(ss**2)),3)) for r in [4,8,16,32,48]])
print("conv1 b:",np.round(z["conv1_b"],3))
print("conv1 DC:",np.round(z["conv1_w"].sum((2,3)),3))
print("fc1 b:",np.round(z["fc1_b"],3))
print("attention q:",np.round(z["attn_q"],3))
```

> **Reviewer note on this step (code): allowed.** Spectra and filter cosines are computed from weights alone.

**Test harness** (ran the program)

~~~~text
conv1 ranks [(4, 0.659), (8, 0.828), (16, 0.959), (24, 0.994), (32, 1.0), (48, 1.0), (64, 1.0)] nearest cosine [0.19  0.287 0.333 0.36  0.519] b/norm [-0.778 -0.258 -0.058  0.139  1.099] positive-weight-energy 0.485
 spatial energy [[8.08  9.005 9.541 9.621 7.949]
 [8.476 5.746 6.446 7.22  9.417]
 [7.309 9.385 9.482 9.031 8.953]]
 DC-ranks [(4, 1.0), (8, 1.0), (16, 1.0), (32, 1.0), (48, 1.0)]
conv2 ranks [(4, 0.291), (8, 0.464), (16, 0.655), (24, 0.767), (32, 0.845), (48, 0.945), (64, 1.0)] nearest cosine [0.211 0.329 0.358 0.438 0.591] b/norm [-3.506 -0.416  0.277  0.962  3.244] positive-weight-energy 0.48
 spatial energy [[1.986 2.114 1.957]
 [2.105 2.102 2.139]
 [2.157 2.45  2.239]
 [2.309 2.367 2.2  ]
 [2.047 2.156 2.029]]
 DC-ranks [(4, 0.547), (8, 0.765), (16, 0.945), (32, 1.0), (48, 1.0)]
conv3 ranks [(4, 0.178), (8, 0.295), (16, 0.471), (24, 0.595), (32, 0.685), (48, 0.814), (64, 0.901)] nearest cosine [0.197 0.254 0.289 0.33  0.466] b/norm [-1.307  0.156  0.494  0.831  1.801] positive-weight-energy 0.448
 spatial energy [[ 9.544  9.942  9.815]
 [ 9.965 11.146 10.379]
 [ 8.85   9.788  8.994]]
 DC-ranks [(4, 0.386), (8, 0.592), (16, 0.802), (32, 0.94), (48, 0.987)]
conv4 ranks [(4, 0.165), (8, 0.288), (16, 0.474), (24, 0.608), (32, 0.708), (48, 0.844), (64, 0.929)] nearest cosine [0.131 0.228 0.29  0.338 0.432] b/norm [-2.758 -0.606 -0.067  0.698  2.35 ] positive-weight-energy 0.495
 spatial energy [[8.522 8.725 9.064]
 [7.894 8.189 8.239]
 [8.382 8.351 8.08 ]]
 DC-ranks [(4, 0.361), (8, 0.606), (16, 0.884), (32, 1.0), (48, 1.0)]
conv5 ranks [(4, 0.237), (8, 0.404), (16, 0.583), (24, 0.677), (32, 0.737), (48, 0.82), (64, 0.879)] nearest cosine [0.248 0.398 0.457 0.509 0.596] b/norm [-4.062 -0.679  0.448  1.838  4.88 ] positive-weight-energy 0.479
 spatial energy [[3.337 3.361 3.826 4.306 4.305 3.762 3.873]]
 DC-ranks [(4, 0.348), (8, 0.579), (16, 0.799), (32, 0.921), (48, 0.966)]
conv6 ranks [(4, 0.321), (8, 0.54), (16, 0.664), (24, 0.721), (32, 0.764), (48, 0.831), (64, 0.881)] nearest cosine [0.321 0.48  0.525 0.565 0.628] b/norm [-1.98  -0.434  0.096  0.676  2.791] positive-weight-energy 0.495
 spatial energy [[12.364]
 [11.895]
 [11.587]
 [10.798]
 [ 9.878]
 [10.102]
 [10.604]]
 DC-ranks [(4, 0.443), (8, 0.685), (16, 0.824), (32, 0.912), (48, 0.955)]
fc1 ranks [(4, 0.274), (8, 0.433), (16, 0.568), (24, 0.669), (32, 0.747), (48, 0.861), (64, 0.932)] nearest cosine [0.157 0.339 0.384 0.409 0.523] b/norm [-0.17  -0.039  0.022  0.096  0.182] positive-weight-energy 0.529
fc2 ranks [(4, 0.623), (8, 0.922), (16, 1.0), (24, 1.0), (32, 1.0), (48, 1.0), (64, 1.0)] nearest cosine [0.157 0.242 0.319 0.335 0.338] b/norm [-0.072 -0.033  0.025  0.051  0.101] positive-weight-energy 0.332
conv1 b: [ 0.325 -0.17  -0.275  0.303 -0.086 -0.429 -0.272 -0.045 -0.109 -0.1
  0.453  0.641 -0.036 -0.124  0.184 -0.504 -0.093  0.329 -0.171 -0.537
  0.261 -0.509 -0.129 -0.297  0.157 -0.24  -0.154 -0.395 -0.023  0.546
 -0.234 -0.263]
conv1 DC: [[-4.510e-01 -2.114e+0
... [3043 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The weights are not simply duplicated, so channel merging will be approximate. I’ll also examine residual and head structure before deciding where to remove layers.

```python
# WHY: Examine affine-filter geometry and head signs; all quantities are functions of weights alone.
import numpy as np
z=np.load("/work/source_weights.npz")
for n in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1"]:
    w=z[n+"_w"]; b=z[n+"_b"]
    a=w.reshape(len(w),-1); s=a.sum(1); norm=np.linalg.norm(a,axis=1)
    print(n,"sum quantiles",np.round(np.quantile(s,[0,.1,.25,.5,.75,.9,1]),3),
          "positive counts",np.round(np.quantile((a>0).mean(1),[0,.25,.5,.75,1]),3),
          "sum/b correlation",round(float(np.corrcoef(s,b)[0,1]),3))
print("fc1 row sum:",np.round(z["fc1_w"].sum(1),2))
print("fc2 column norms:",np.round(np.linalg.norm(z["fc2_w"]-z["fc2_w"].mean(0),axis=0),2))
for i in range(32):
    a=z["conv1_w"][i]; lum=a.sum(0)/np.sqrt(3)
    print("c1",i,"norm",round(float(np.linalg.norm(a)),2),
          "luminance fraction",round(float(np.sum(lum*lum)/np.sum(a*a)),2),
          "luminance filter",np.round(lum,2).tolist())
```

> **Reviewer note on this step (code): allowed.** Weight sums and their correlation with biases are pure weight analysis.

**Test harness** (ran the program)

~~~~text
conv1 sum quantiles [-1.013 -0.884 -0.688 -0.197  0.286  0.761  1.   ] positive counts [0.378 0.467 0.511 0.533 0.711] sum/b correlation 0.585
conv2 sum quantiles [-5.269 -3.887 -2.143 -0.86   0.425  2.187  6.138] positive counts [0.331 0.426 0.468 0.515 0.715] sum/b correlation -0.991
conv3 sum quantiles [-6.043 -4.487 -3.452 -2.009 -0.874  0.743  3.852] positive counts [0.363 0.438 0.46  0.488 0.573] sum/b correlation -0.993
conv4 sum quantiles [-2.747 -2.195 -1.383 -0.236  0.974  2.043  3.17 ] positive counts [0.37  0.458 0.493 0.528 0.644] sum/b correlation -0.988
conv5 sum quantiles [-3.024 -1.899 -1.483 -0.339  0.357  1.045  2.819] positive counts [0.368 0.452 0.478 0.508 0.588] sum/b correlation -0.985
conv6 sum quantiles [-7.066 -3.422 -1.735 -0.204  1.364  2.412  4.759] positive counts [0.362 0.462 0.493 0.521 0.604] sum/b correlation -0.984
fc1 sum quantiles [-2.657 -1.164 -0.419  0.333  0.936  1.571  2.298] positive counts [0.344 0.477 0.52  0.547 0.609] sum/b correlation 0.374
fc1 row sum: [-2.5   1.47  0.38  1.62  0.66  1.64 -0.33  0.93 -1.13 -0.07  1.03  1.77
 -0.63 -0.16 -0.89  2.28  0.49 -0.9   0.3   0.78  1.33 -1.53  0.71  1.56
  0.54  0.07  1.34 -1.19  0.21  1.15 -0.74  0.15 -0.54 -0.48  0.71  0.74
 -2.29 -0.22 -0.03 -1.15 -0.84  2.3   0.91  0.75 -0.09  1.82 -0.06 -2.15
  0.75  1.4  -0.08 -1.35  0.6   0.44  1.22 -1.07  0.92  1.99 -0.1  -0.44
  0.3   1.71 -1.41  0.04  0.03 -0.41 -0.08  0.02 -0.35 -0.48  0.94  1.08
  1.14  0.9  -0.08  2.18  1.54  1.3   0.15  1.14 -0.57 -0.4  -0.95 -1.37
 -0.73  0.67 -2.66  0.21 -0.97  0.76 -2.54  0.05  1.38  0.41  1.71  0.33
  0.8  -0.25  0.63  0.58  0.41  1.73 -0.84  0.32  0.89  0.81  2.05  1.15
  0.34  1.36  1.21  0.92  0.73 -1.59  0.19 -0.65  0.25 -0.96  0.72  0.6
 -2.66  1.07 -1.96  0.43  0.02  0.43 -0.34  1.59]
fc2 column norms: [0.15 0.22 0.23 0.27 0.21 0.24 0.17 0.24 0.19 0.24 0.26 0.22 0.17 0.25
 0.2  0.23 0.23 0.2  0.23 0.26 0.26 0.2  0.27 0.25 0.25 0.18 0.23 0.18
 0.18 0.27 0.27 0.23 0.23 0.21 0.2  0.24 0.19 0.19 0.2  0.19 0.24 0.23
 0.22 0.13 0.22 0.24 0.23 0.13 0.24 0.21 0.26 0.17 0.22 0.19 0.25 0.17
 0.23 0.23 0.22 0.18 0.23 0.27 0.16 0.22 0.21 0.13 0.18 0.21 0.24 0.21
 0.19 0.22 0.26 0.24 0.23 0.26 0.26 0.21 0.19 0.22 0.21 0.27 0.2  0.13
 0.19 0.26 0.16 0.25 0.19 0.27 0.15 0.24 0.23 0.25 0.26 0.24 0.21 0.25
 0.23 0.21 0.21 0.19 0.2  0.26 0.19 0.21 0.19 0.25 0.26 0.24 0.24 0.21
 0.26 0.2  0.21 0.21 0.21 0.19 0.28 0.19 0.09 0.19 0.15 0.19 0.26 0.23
 0.26 0.27]
c1 0 norm 1.32 luminance fraction 0.14 luminance filter [[-0.02, -0.07, 0.05, -0.1, -0.04], [0.01, -0.22, 0.02, -0.26, 0.18], [0.05, 0.07, -0.21, 0.14, 0.03]]
c1 1 norm 5.34 luminance fraction 0.49 luminance filter [[-0.57, 1.46, -0.57, -0.68, 0.59], [0.78, -0.25, -0.85, 0.84, -0.94], [0.1, -1.7, 0.93, 1.7, -0.84]]
c1 2 norm 1.52 luminance fraction 0.28 luminance filter [[-0.19, -0.43, -0.23, 0.06, 0.16], [-0.35, 0.02, -0.11, 0.31, -0.07], [0.16, -0.04, 0.21, 0.07, 0.18]]
c1 3 norm 1.37 luminance fraction 0.41 luminance filter [[
... [4647 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The folded biases are strongly anticorrelated with incoming weight sums, consistent with batch-normalization centering. I’ll use weight-only least squares to estimate those centering constants for bias-preserving compression.

```python
# WHY: Recover approximate BN centering constants from affine weight/bias relationships, not from activations.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
out={}
for layer in range(2,7):
    w=z[f"conv{layer}_w"]; b=z[f"conv{layer}_b"]
    dc=w.sum((2,3))
    if layer==4:
        d=np.zeros((96,96))
        for g in range(4):
            d[g*24:(g+1)*24,g*24:(g+1)*24]=dc[g*24:(g+1)*24]
        dc=d
    s=dc.sum(1); X=np.stack([-s,np.ones(len(s))],axis=1)
    scalar, offset=np.linalg.lstsq(X,b,rcond=None)[0]
    residual=b+scalar*s-offset
    scale=np.linalg.norm(dc,axis=0).mean()
    lam=4*scale*scale
    # A common mean plus strongly regularized channel corrections.
    A=np.concatenate([dc,np.sqrt(lam)*np.eye(dc.shape[1])])
    rhs=np.concatenate([-b+offset,np.full(dc.shape[1],np.sqrt(lam)*scalar)])
    sol=lsq_linear(A,rhs,bounds=(max(.01,.3*scalar),2*scalar),tol=1e-10).x
    print("input to conv",layer,"scalar mean",round(float(scalar),4),"affine offset",round(float(offset),4),
          "scalar residual RMS",round(float(np.sqrt(np.mean(residual**2))),4),
          "vector range",np.round([sol.min(),np.median(sol),sol.max()],4),
          "vector residual RMS",round(float(np.sqrt(np.mean((b+dc@sol-offset)**2))),4))
    out[f"m{layer-1}"]=sol
    out[f"beta{layer}"]=b+dc@sol
np.savez("/work/weight_centers.npz",**out)
```

> **Reviewer note on this step (code): allowed.** Fits BN centering constants to relations between weights and biases, not to network behavior.

**Test harness** (ran the program)

~~~~text
input to conv 2 scalar mean 0.3352 affine offset -0.0899 scalar residual RMS 0.1088 vector range [0.2967 0.3381 0.3634] vector residual RMS 0.071
input to conv 3 scalar mean 0.2805 affine offset -0.1104 scalar residual RMS 0.0686 vector range [0.2587 0.2787 0.3017] vector residual RMS 0.0571
input to conv 4 scalar mean 0.5327 affine offset -0.1456 scalar residual RMS 0.1342 vector range [0.4963 0.5313 0.606 ] vector residual RMS 0.0914
input to conv 5 scalar mean 0.6453 affine offset -0.0757 scalar residual RMS 0.134 vector range [0.5418 0.6463 0.7279] vector residual RMS 0.1077
input to conv 6 scalar mean 0.2915 affine offset 0.0287 scalar residual RMS 0.1213 vector range [0.2371 0.2894 0.3399] vector residual RMS 0.0693

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use a smooth-image geometry for shrinking the first kernels. Its scale will come from the folded-weight norms and bias-derived centering constants—not from image examples or network outputs.

```python
# WHY: Derive a positive-semidefinite filter metric from weight normalization constraints.
# This fits relationships among supplied weights and biases only.
import numpy as np
from scipy.optimize import nnls, brentq
from scipy.special import ndtr
z=np.load("/work/source_weights.npz"); c=np.load("/work/weight_centers.npz")
w=z["conv1_w"]; b=z["conv1_b"]; dc=w.sum((2,3))
# Ridge toward a common RGB center, with an independently fitted affine offset.
X=np.column_stack([dc, -np.ones(32)])
reg=np.zeros((3,4)); reg[:,:3]=np.eye(3)-np.ones((3,3))/3
sol=np.linalg.lstsq(np.vstack([X,2*reg]),np.r_[-b,np.zeros(3)],rcond=None)[0]
mu=sol[:3]; beta=b+dc@mu
print("RGB affine centers:",np.round(mu,4),"offset",round(float(sol[3]),4),
      "residual RMS",round(float(np.std(beta)),4))
def normal_scale(m, b):
    def eq(s):
        t=b/s
        return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+b*ndtr(t)-m
    return brentq(eq,1e-5,20)
sig=np.array([normal_scale(m,bb) for m,bb in zip(c["m1"],beta)])
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
L=np.ones((3,3))/3; H=np.eye(3)-L
bases=[]; labels=[]
for ell in [.35,.7,1.5,3.,6.,12.,10000.]:
    R=np.exp(-dist/ell)
    for col,n in [(L,"luma"),(H,"chroma")]:
        bases.append(np.kron(col,R)); labels.append((ell,n))
A=np.stack([np.einsum("ni,ij,nj->n",w.reshape(32,-1),C,w.reshape(32,-1)) for C in bases],axis=1)
coef=nnls(A/sig[:,None]**2,np.ones(32),maxiter=10000)[0]
C=sum(v*M for v,M in zip(coef,bases))
print("metric components:",[(labels[i],round(float(v),5)) for i,v in enumerate(coef) if v>1e-7])
print("norm-constraint ratio quantiles",np.round(np.quantile((A@coef)/sig**2,[0,.25,.5,.75,1]),3))
print("pixel channel variance",np.round(np.diag(C).reshape(3,15)[:,0],4))
np.savez("/work/input_geometry.npz",mu=mu,beta1=beta,sigma1=sig,
         covariance=C,coef=coef,lengths=np.array([.35,.7,1.5,3.,6.,12.,10000.]))
```

> **Reviewer note on this step (code): allowed.** The input metric is chosen to satisfy weight/bias-derived normalization constraints; no inputs or outputs are involved.

**Test harness** (ran the program)

~~~~text
RGB affine centers: [-0.1058 -0.2332 -0.4365] offset -0.0611 residual RMS 0.0589
metric components: [((12.0, 'luma'), 1.45819), ((12.0, 'chroma'), 0.05111), ((10000.0, 'luma'), 1.40107), ((10000.0, 'chroma'), 0.0045)]
norm-constraint ratio quantiles [0.523 0.808 0.894 1.022 1.714]
pixel channel variance [0.9902 0.9902 0.9902]

[passes left 50 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

The inferred geometry favors smooth, strongly correlated color channels. I’ll shrink the first filters in that geometry and use a declared affine approximation to darkening. This will not reproduce the square or clipping exactly.

```python
# WHY: Shrink conv1 by a weight-space projection and analytically compose an affine darkening approximation.
import numpy as np
z=np.load("/work/source_weights.npz"); geo=np.load("/work/input_geometry.npz")
C=geo["covariance"]; mu=geo["mu"]
coords=[(c,y,x) for c in range(3) for y in range(-1,2) for x in range(-2,3)]
inside=np.array([i for i,(c,y,x) in enumerate(coords) if -1<=x<=1])
Csmall=C[np.ix_(inside,inside)]
P=C[:,inside]@np.linalg.inv(Csmall+1e-7*np.eye(27))
wc=z["conv1_w"].reshape(32,-1)@P
dc=z["conv1_w"].sum((2,3))
# The affine coefficients follow directly from expanding the specified quadratic
# around the bias-derived channel centers, retaining its constant variance term.
var=np.diag(C).reshape(3,15)[:,0]
slope=1+.5*mu
shift=-1+.25*(var-mu*mu)
# Center-preserving spatial projection, then affine input composition.
bc=z["conv1_b"]+(dc-wc.reshape(32,3,3,3).sum((2,3)))@mu
wt=wc.reshape(32,3,3,3)*slope[None,:,None,None]
bt=bc+wc.reshape(32,3,3,3).sum((2,3))@shift
a=wt.reshape(32,-1)
centered_bias=bt+a@np.repeat(mu,9)
G=a@Csmall@a.T+np.outer(centered_bias,centered_bias)
norm=np.sqrt(np.diag(G)); cos=G/np.outer(norm,norm)
np.fill_diagonal(cos,-1)
eig=np.linalg.eigvalsh(G)[::-1]; e=np.cumsum(eig)/sum(eig)
print("darkening slope/shift:",np.round(slope,4),np.round(shift,4))
print("filter nearest affine cosine",np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
print("affine metric retained energy",[(r,round(float(e[r-1]),3)) for r in [4,8,12,16,24]])
print("spatial weight error fraction",round(float(np.trace(z["conv1_w"].reshape(32,-1)@C@z["conv1_w"].reshape(32,-1).T-wc@Csmall@wc.T)/np.trace(z["conv1_w"].reshape(32,-1)@C@z["conv1_w"].reshape(32,-1).T)),4))
np.savez("/work/first_projection.npz",w=wt,b=bt,cov=Csmall,mu=mu,
         centered_bias=centered_bias,source_projected=wc,source_projected_b=bc)
```

> **Reviewer note on this step (code): allowed.** An affine expansion of the specified square is composed into the weights analytically.

**Test harness** (ran the program)

~~~~text
darkening slope/shift: [0.9471 0.8834 0.7818] [-0.7553 -0.7661 -0.8001]
filter nearest affine cosine [0.266 0.654 0.891 0.953 0.994]
affine metric retained energy [(4, 0.885), (8, 0.983), (12, 0.997), (16, 0.999), (24, 1.0)]
spatial weight error fraction 0.1423

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

I’ll use representative filters and regularized tensor reconstruction to reduce channels. A fixed polynomial similarity will penalize merging dissimilar filter directions. All compression objectives will use weights and biases only.

```python
# WHY: Define weight-only projection utilities and compress the first two convolutional blocks.
# No image is supplied to any network, and no network activation or output is computed.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

Z=np.load("/work/source_weights.npz")
CENT=np.load("/work/weight_centers.npz")
GEO=np.load("/work/input_geometry.npz")
SQ2PI=np.sqrt(2*np.pi)

def phi(t): return np.exp(-.5*np.asarray(t)**2)/SQ2PI
def normal_mean(b,s):
    s=np.maximum(s,1e-8)
    return s*phi(b/s)+b*ndtr(b/s)
def scale_from_center(m,b):
    m=np.asarray(m); b=np.asarray(b)
    out=np.empty_like(m,dtype=float)
    for i,(mi,bi) in enumerate(zip(m.flat,b.flat)):
        mi=max(float(mi),max(0,float(bi))+1e-4)
        out.flat[i]=brentq(lambda s: float(normal_mean(bi,s)-mi),1e-6,30)
    return out
def bias_from_center(m,s):
    out=np.empty_like(np.asarray(m),dtype=float)
    for i,(mi,si) in enumerate(zip(np.asarray(m).flat,np.asarray(s).flat)):
        mi=max(float(mi),.001); si=max(float(si),1e-6)
        out.flat[i]=brentq(lambda b:float(normal_mean(b,si)-mi),-30*si-30,30*si+30)
    return out

def poly_metric(G,na=None,nb=None):
    # A fixed PSD polynomial geometry on normalized filter tensors.
    # This is a weight-space metric, not a Gram matrix of measured activations.
    if na is None: na=np.sqrt(np.maximum(np.diag(G),1e-12))
    if nb is None: nb=na
    scale=na[:,None]*nb[None,:]
    r=np.clip(G/np.maximum(scale,1e-12),-1,1)
    a1=.25; a2=1/(4*np.pi); a4=1/(48*np.pi)
    a8=.5-1/(2*np.pi)-a1-a2-a4
    return scale*(a1*r+a2*r*r+a4*r**4+a8*r**8)

def representatives(Kss,Ksc,Kcc,k,importance=None,ridge=.008):
    n=Kss.shape[0]; nc=Kcc.shape[0]
    if importance is None: importance=np.ones(n)
    importance=np.asarray(importance)
    importance=importance/np.maximum(importance.mean(),1e-20)
    chosen=[]; remaining=np.ones(nc,bool)
    regularizer=ridge*np.maximum(np.diag(Kcc),np.mean(np.diag(Kcc))*.05)
    for _ in range(k):
        if chosen:
            M=Kcc[np.ix_(chosen,chosen)]+np.diag(regularizer[chosen])
            cross=Ksc[:,chosen]@np.linalg.solve(M,Kcc[chosen,:])
            res=Ksc-cross
            den=np.diag(Kcc)+regularizer-np.sum(Kcc[:,chosen]*np.linalg.solve(M,Kcc[chosen,:]).T,axis=1)
        else:
            res=Ksc.copy(); den=np.diag(Kcc)+regularizer
        gain=np.sum(importance[:,None]*res*res,axis=0)/np.maximum(den,1e-12)
        gain[~remaining]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j); remaining[j]=False
    M=Kcc[np.ix_(chosen,chosen)]+np.diag(regularizer[chosen])
    D=np.linalg.solve(M,Ksc[:,chosen].T).T
    err=np.sum(importance*(np.diag(Kss)-2*np.sum(D*Ksc[:,chosen],1)+np.einsum("ij,jk,ik->i",D,Kcc[np.ix_(chosen,chosen)],D)))
    total=np.sum(importance*np.diag(Kss))
    return np.array(chosen),D,float(err/max(total,1e-20))

def channel_importance(w):
    return np.sum(w*w,axis=(0,2,3))
def photo_cov(coordsA,coordsB):
    # coords are (channel,y,x); metric parameters were inferred from weight norms.
    A=np.asarray(coordsA); B=np.asarray(coordsB)
    dist=np.sqrt(np.sum((A[:,None,1:]-B[None,:,1:])**2,axis=2))
    same=(A[:,None,0]==B[None,:,0]).astype(float)
    C=np.zeros_like(dist)
    coef=GEO["coef"]
    for j,ell in enumerate(GEO["lengths"]):
        R=np.exp(-dist/ell)
        C+=R*(coef[2*j]/3+coef[2*j+1]*(same-1/3))
    return C
def conv1_patch_gram(w,positionsA,positionsB=None):
    if positionsB is None: positionsB=positionsA
    # Contract shifted filter tensors with a stationary metric; this is not convolution on an image.
    n=w.shape[0]; F=w.reshape(n,-1)
    base=np.array([(c,y,x) for c in range(3) for y in range(-1,2) for x in range(-1,2)])
    blocks={}
    out=np.empty((n,len(positionsA),n,len(positionsB)))
    for ia,(ya,xa) in enumerate(positionsA):
        for ib,(yb,xb) in enumerate(positionsB):
            d=(2*(yb-ya),2*(xb-xa))
            if d not in blocks:
                other=base.copy(); other[:,1]+=d[0]; other[:,2]+=d[1]
                blocks[d]=F@photo_cov(base,other)@F.T
            out[:,ia,:,ib]=blocks[d]
    return out.reshape(n*len(positionsA),n*len(positionsB))

def first_two():
    mu=GEO["mu"]; C=GEO["covariance"]
    w=Z["conv1_w"]; b=Z["conv1_b"]; dc=w.sum((2,3))
    var=np.diag(C).reshape(3,15)[:,0]
    dark_slope=1+.5*mu
    dark_shift=-1+.25*(var-mu*mu)
    mu_dark=dark_slope*mu+dark_shift
    fullcoords=np.array([(c,y,x) for c in range(3) for y in range(-1,2) for x in range(-2,3)])
    inside=np.where(np.abs(fullcoords[:,2])<=1)[0]
    Cs=C[np.ix_(inside,inside)]
    Wg=(w*dark_slope[None,:,None,None]).reshape(32,-1)
    bg=b+dc@dark_shift
    wp=Wg@C[:,inside]@np.linalg.inv(Cs+1e-6*np.eye(27))
    bp=bg+Wg@np.repeat(mu,15)-wp@np.repeat(mu,9)
    gs=Wg@C@Wg.T
    gp=wp@Cs@wp.T
    cross=Wg@C[:,inside]@wp.T
    # Account geometrically for the part of the square not expressible by the affine input map.
    quadratic=.125*w.reshape(32,-1)@(C*C)@w.reshape(32,-1).T
    gs=gs+quadratic
    beta=bg+Wg@np.repeat(mu,15)
    betap=bp+wp@np.repeat(mu,9)
    Gss=gs+np.outer(beta,beta)
    Gcc=gp+np.outer(betap,betap)
    Gsc=cross+np.outer(beta,betap)
    ns=np.sqrt(np.diag(Gss)); nc=np.sqrt(np.diag(Gcc))
    Kss=poly_metric(Gss); Kcc=poly_metric(Gcc); Ksc=poly_metric(Gsc,ns,nc)
    sel1,D1,err1=representatives(Kss,Ksc,Kcc,16,channel_importance(Z["conv2_w"]))
    w1=wp[sel1].reshape(16,3,3,3); b1=bp[sel1]
    sigma_old=GEO["sigma1"]
    # Declared first-order normalization corrections, derived from weights.
    m1=np.maximum(.015,CENT["m1"]+.5*(beta-GEO["beta1"])+(np.sqrt(np.diag(gs))-sigma_old)/SQ2PI)
    m1s=np.maximum(.01,m1[sel1]+(np.sqrt(np.diag(gp))[sel1]-np.sqrt(np.diag(gs))[sel1])/SQ2PI)
    delta1=m1-D1@m1s
    w2=np.einsum("oihw,ij->ojhw",Z["conv2_w"],D1)
    b2=Z["conv2_b"]+Z["conv2_w"].sum((2,3))@delta1
    pos=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
    smallpos=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    Gpatch=conv1_patch_gram(w1,pos)
    Kpatch=poly_metric(Gpatch)
    ii=np.array([i for c in range(16) for i in range(c*15,(c+1)*15) if abs(pos[i%15,0])<=1])
    Ks=Kpatch[np.ix_(ii,ii)]
    proj=Kpatch[:,ii]@np.linalg.inv(Ks+1e-4*np.mean(np.diag(Ks))*np.eye(len(ii)))
    a=w2.reshape(64,-1)
    ap=a@proj
    bp2=b2+w2.sum((2,3))@m1s-ap.reshape(64,16,3,3).sum((2,3))@m1s
    bet2=b2+w2.sum((2,3))@m1s
    g2=a@Kpatch@a.T
    g2p=ap@Ks@ap.T
    g2c=a@Kpatch[:,ii]@ap.T
    g2s=g2+np.outer(bet2,bet2); g2cp=g2p+np.outer(bet2,bet2); g2cross=g2c+np.outer(bet2,bet2)
    K2s=poly_metric(g2s); K2c=poly_metric(g2cp)
    K2sc=poly_metric(g2cross,np.sqrt(np.diag(g2s)),np.sqrt(np.diag(g2cp)))
    sel2,D2,err2=representatives(K2s,K2sc,K2c,32,channel_importance(Z["conv3_w"]))
    wc2=ap[sel2].reshape(32,16,3,3); bc2=bp2[sel2]
    m2=np.maximum(.015,CENT["m2"]+.5*(bet2-CENT["beta2"]))
    m2s=np.maximum(.01,m2[sel2]+(np.sqrt(np.diag(g2p))[sel2]-np.sqrt(np.diag(g2))[sel2])/SQ2PI)
    C2=poly_metric(g2p[np.ix_(sel2,sel2)])
    # Spatial length from tensor inner products of shifted second-layer filters.
    norms1=np.sqrt(np.diag(conv1_patch_gram(w1,smallpos)))
    w2flat=wc2.reshape(32,-1)
    g20=w2flat@poly_metric(conv1_patch_gram(w1,smallpos))@w2flat.T
    nc2=np.sqrt(np.maximum(np.diag(g20),1e-12))
    spatial=[]
    for dy,dx in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        shifted=smallpos+np.array([2*dy,2*dx])
        crossg=conv1_patch_gram(w1,smallpos,shifted)
        crossk=poly_metric(crossg,norms1,norms1)
        cpre=w2flat@crossk@w2flat.T
        cpost=poly_metric(cpre,nc2,nc2)
        rho=float(np.mean(np.diag(cpost)/np.maximum(np.diag(C2),1e-12)))
        spatial.append((np.hypot(dy,dx),rho))
    ell=float(np.median([d/-np.log(np.clip(r,.08,.95)) for d,r in spatial]))
    ell=float(np.clip(ell,.5,5))
    print("c1 selected",sel1.tolist(),"tensor-geometry error",round(err1,4))
    print("c2 selected",sel2.tolist(),"tensor-geometry error",round(err2,4))
    print("second-layer spatial metric",spatial,"length",round(ell,3))
    print("centering ranges",[(n,np.round([a.min(),np.median(a),a.max()],3)) for n,a in [("m1",m1),("m1s",m1s),("m2",m2),("m2s",m2s)]])
    np.savez("/work/early_blocks.npz",c1_w=w1,c1_b=b1,c2_w=wc2,c2_b=bc2,
             D1=D1,D2=D2,m1=m1,m1s=m1s,m2=m2,m2s=m2s,C2=C2,ell2=ell,
             sel1=sel1,sel2=sel2)
'''
Path("/work/construct.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two()
```

> **Reviewer note on this step (code): allowed.** Channel selection and reconstruction use Gram matrices of weights under a weight-derived metric, with no concrete input.

**Test harness** (ran the program)

~~~~text
c1 selected [6, 14, 12, 1, 8, 9, 22, 18, 11, 13, 28, 3, 0, 2, 25, 19] tensor-geometry error 0.3601
c2 selected [56, 2, 16, 55, 63, 62, 48, 0, 24, 4, 34, 11, 9, 1, 31, 21, 57, 25, 59, 36, 7, 14, 19, 35, 10, 15, 38, 52, 27, 44, 54, 26] tensor-geometry error 0.0978
second-layer spatial metric [(np.float64(1.0), 0.5674230611029025), (np.float64(1.0), 0.5409798985751308), (np.float64(1.4142135623730951), 0.46570212342569944), (np.float64(2.0), 0.3680581735111168), (np.float64(2.0), 0.3820929462111856)] length 1.851
centering ranges [('m1', array([0.015, 0.409, 0.719])), ('m1s', array([0.01 , 0.259, 0.693])), ('m2', array([0.015, 0.293, 0.643])), ('m2s', array([0.013, 0.286, 0.641]))]

[passes left 50 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

The first block has the largest weight-space reconstruction error, mainly from kernel shrinking and the omitted quadratic term. I’ll check the stability of the bias-derived constants before using them in later blocks.

```python
# WHY: Assess sensitivity of weight-only BN-center recovery and identify normalization-geometry residuals.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz"); geo=np.load("/work/input_geometry.npz")
for layer in [2,3,5,6]:
    w=z[f"conv{layer}_w"].sum((2,3)); b=z[f"conv{layer}_b"]
    slope,off=np.linalg.lstsq(np.column_stack([-w.sum(1),np.ones(len(b))]),b,rcond=None)[0]
    print("layer",layer,"prior",round(float(slope),3))
    for lam in [.1,.3,1,3,10]:
        A=np.vstack([w,np.sqrt(lam)*np.eye(w.shape[1])])
        rhs=np.r_[-b+off,np.full(w.shape[1],np.sqrt(lam)*slope)]
        x=lsq_linear(A,rhs,bounds=(.1*slope,2*slope),tol=1e-9).x
        print(lam,"rms",round(float(np.std(b+w@x)),4),
              "mean/std/range",np.round([x.mean(),x.std(),x.min(),x.max()],4))
w=z["conv1_w"].reshape(32,-1)
r=np.diag(w@geo["covariance"]@w.T)/geo["sigma1"]**2
print("first-filter normalization ratios:",np.round(r,3))
```

> **Reviewer note on this step (code): allowed.** Sensitivity of the weight/bias equations is checked; no network is run.

**Test harness** (ran the program)

~~~~text
layer 2 prior 0.335
0.1 rms 0.034 mean/std/range [0.3374 0.0612 0.1937 0.4554]
0.3 rms 0.0349 mean/std/range [0.3373 0.0532 0.2207 0.4328]
1 rms 0.0382 mean/std/range [0.3369 0.0426 0.255  0.417 ]
3 rms 0.0458 mean/std/range [0.3365 0.0322 0.2709 0.3966]
10 rms 0.0616 mean/std/range [0.3358 0.0203 0.2896 0.3724]
layer 3 prior 0.281
0.1 rms 0.0334 mean/std/range [0.2719 0.0628 0.1361 0.4192]
0.3 rms 0.0364 mean/std/range [0.2726 0.0467 0.1816 0.3801]
1 rms 0.0426 mean/std/range [0.2743 0.0291 0.2158 0.3427]
3 rms 0.0496 mean/std/range [0.2766 0.017  0.2398 0.3196]
10 rms 0.0569 mean/std/range [0.2789 0.0087 0.2587 0.3017]
layer 5 prior 0.645
0.1 rms 0.0622 mean/std/range [0.6316 0.1566 0.1204 1.0012]
0.3 rms 0.0753 mean/std/range [0.6356 0.1035 0.2854 0.8911]
1 rms 0.0925 mean/std/range [0.6402 0.0597 0.4462 0.7924]
3 rms 0.1085 mean/std/range [0.6434 0.0319 0.5461 0.7247]
10 rms 0.1223 mean/std/range [0.6449 0.0133 0.6064 0.6769]
layer 6 prior 0.291
0.1 rms 0.025 mean/std/range [0.2778 0.0778 0.0291 0.4489]
0.3 rms 0.0335 mean/std/range [0.2793 0.0568 0.0924 0.3938]
1 rms 0.0457 mean/std/range [0.2824 0.0382 0.1751 0.3789]
3 rms 0.0593 mean/std/range [0.2862 0.0254 0.2158 0.3548]
10 rms 0.0762 mean/std/range [0.2895 0.0154 0.2511 0.3291]
first-filter normalization ratios: [1.072 1.634 0.815 0.777 0.658 0.654 1.114 0.855 1.714 1.056 0.787 0.65
 0.71  0.929 0.888 1.058 0.874 1.097 1.159 0.523 0.874 0.989 0.9   1.006
 0.854 0.995 0.691 0.845 0.835 1.011 0.949 1.005]

[passes left 50 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

The centering estimates vary with regularization. I’ll use moderate regularization and a richer positive-semidefinite color covariance to improve consistency with the folded weights. These remain modeling assumptions, not measured image statistics.

```python
# WHY: Refine normalization constants and the input filter metric using only supplied weight/bias equations.
import numpy as np
from scipy.optimize import lsq_linear, least_squares, brentq
from scipy.special import ndtr
z=np.load("/work/source_weights.npz")
old=np.load("/work/input_geometry.npz")
cent={}
for layer in range(2,7):
    dc=z[f"conv{layer}_w"].sum((2,3)); b=z[f"conv{layer}_b"]
    if layer==4:
        d=np.zeros((96,96))
        for g in range(4): d[24*g:24*g+24,24*g:24*g+24]=dc[24*g:24*g+24]
        dc=d
    scalar,offset=np.linalg.lstsq(np.column_stack([-dc.sum(1),np.ones(len(b))]),b,rcond=None)[0]
    lam=.3 if layer==5 else .5
    m=lsq_linear(np.vstack([dc,np.sqrt(lam)*np.eye(dc.shape[1])]),
                 np.r_[-b+offset,np.full(dc.shape[1],np.sqrt(lam)*scalar)],
                 bounds=(.1*scalar,2*scalar),tol=1e-11).x
    cent[f"m{layer-1}"]=m; cent[f"beta{layer}"]=b+dc@m
    print("center",layer-1,np.round([m.min(),np.median(m),m.max()],4),
          "bias-equation residual",round(float(np.std(b+dc@m)),4))
np.savez("/work/weight_centers.npz",**cent)
mu=old["mu"]; beta=old["beta1"]; w=z["conv1_w"].reshape(32,-1)
sig=[]
for m,b in zip(cent["m1"],beta):
    sig.append(brentq(lambda s:s*np.exp(-.5*(b/s)**2)/np.sqrt(2*np.pi)+b*ndtr(b/s)-m,1e-5,20))
sig=np.array(sig)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
L=np.ones((3,3))/3; H=np.eye(3)-L
C0=1.40107*L+.0045*H; C1=1.45819*L+.05111*H
tri=np.tril_indices(3)
def pack(C):
    M=np.linalg.cholesky(C)
    v=M[tri].copy()
    v[[0,2,5]]=np.log(v[[0,2,5]])
    return v
def unpack(v):
    v=v.copy(); v[[0,2,5]]=np.exp(v[[0,2,5]])
    M=np.zeros((3,3)); M[tri]=v
    return M@M.T
init=np.r_[pack(C0),pack(C1),np.log(12.)]
def residual(v):
    A=unpack(v[:6]); B=unpack(v[6:12]); ell=np.exp(v[12])
    C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
    ratios=np.einsum("ni,ij,nj->n",w,C,w)/sig**2
    return np.r_[ratios-1,
                 .12*(A-C0).ravel(),.12*(B-C1).ravel(),
                 .15*(np.diag(A+B)-np.diag(C0+C1)),.04*(v[12]-np.log(12.))]
res=least_squares(residual,init,max_nfev=400,ftol=1e-10,xtol=1e-10,gtol=1e-10)
A=unpack(res.x[:6]); B=unpack(res.x[6:12]); ell=np.exp(res.x[12])
C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
ratios=np.einsum("ni,ij,nj->n",w,C,w)/sig**2
print("spatial length",round(float(ell),3),"pixel covariance",np.round(A+B,4))
print("normalization ratios",np.round(np.quantile(ratios,[0,.25,.5,.75,1]),4))
np.savez("/work/input_geometry.npz",mu=mu,beta1=beta,sigma1=sig,covariance=C,
         color_global=A,color_local=B,spatial_length=ell,
         coef=old["coef"],lengths=old["lengths"])
# Update the stationary metric implementation to use the refined PSD color matrices.
p="/work/construct.py"; s=open(p).read()
start=s.index("    C=np.zeros_like(dist)\n",s.index("def photo_cov"))
end=s.index("\ndef conv1_patch_gram",start)
s=s[:start]+'''    if "color_global" in GEO:
        ca=A[:,0].astype(int); cb=B[:,0].astype(int)
        return GEO["color_global"][ca[:,None],cb[None,:]]+GEO["color_local"][ca[:,None],cb[None,:]]*np.exp(-dist/float(GEO["spatial_length"]))
    C=np.zeros_like(dist)
    for j,ell in enumerate(GEO["lengths"]):
        R=np.exp(-dist/ell)
        C+=R*(GEO["coef"][2*j]/3+GEO["coef"][2*j+1]*(same-1/3))
    return C
''' + s[end:]
open(p,"w").write(s)
```

> **Reviewer note on this step (code): allowed.** The covariance refinement matches weight-derived scale constants, not behavior.

**Test harness** (ran the program)

~~~~text
center 1 [0.236  0.3455 0.4272] bias-equation residual 0.0359
center 2 [0.1973 0.2741 0.3612] bias-equation residual 0.0387
center 3 [0.391  0.5189 0.7081] bias-equation residual 0.0426
center 4 [0.2854 0.6496 0.8911] bias-equation residual 0.0753
center 5 [0.132  0.2883 0.3897] bias-equation residual 0.0383
spatial length 14.508 pixel covariance [[1.0005 1.018  0.8822]
 [1.018  1.1633 1.0243]
 [0.8822 1.0243 0.9831]]
normalization ratios [0.4558 0.8175 0.9594 1.1126 1.3828]

[passes left 50 of 50; replies left 81 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 10: Astra

I’ll refine the compression by including filter thresholds in the tensor geometry and combining spatial shrinking with channel projection. The centering corrections will be analytic; no sampled activations will be used.

```python
# WHY: Build a threshold-sensitive polynomial embedding of affine weight tensors,
# then solve only weight-space reconstruction problems for c1 and c2.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def threshold_geometry(G,ba,bb=None,va=None,vb=None):
    # Fixed polynomial feature map of affine filter coefficients.
    # Its coefficients depend on each filter's bias/norm ratio.
    # No individual input or network activation is involved.
    if bb is None: bb=ba
    if va is None: va=np.diag(G)
    if vb is None: vb=va
    sa=np.sqrt(np.maximum(va,1e-12)); sb=np.sqrt(np.maximum(vb,1e-12))
    def coeff(b,s):
        t=np.asarray(b)/s; ph=phi(t)
        cs=[s*ndtr(t)]
        hm2=np.ones_like(t); hm1=t.copy()
        import math
        for n in range(2,9):
            if n==2: h=hm2
            elif n==3: h=hm1
            else:
                h=t*hm1-(n-3)*hm2
                hm2,hm1=hm1,h
            cs.append(s*ph*((-1.)**(n-2))*h/np.sqrt(float(math.factorial(n))))
        mean=normal_mean(b,s)
        var=np.maximum((s*s+b*b)*ndtr(t)+b*s*ph-mean*mean,0)
        remainder=np.maximum(var-sum(c*c for c in cs),0)
        return cs,np.sqrt(remainder)
    ca,ra=coeff(np.asarray(ba),sa); cb,rb=coeff(np.asarray(bb),sb)
    rho=np.clip(G/(sa[:,None]*sb[None,:]),-1,1)
    K=np.zeros_like(G)
    for n,(a,b) in enumerate(zip(ca,cb),1):
        K+=a[:,None]*b[None,:]*rho**n
    K+=ra[:,None]*rb[None,:]*rho**10
    return K

def outgoing_metric(w):
    Q=np.einsum("oihw,ojhw->ij",w,w)
    return .9*Q+.1*np.diag(np.diag(Q))

def representatives_q(Kss,Ksc,Kcc,k,Q=None,ridge=.005):
    if Q is None: Q=np.eye(len(Kss))
    Q=Q/np.maximum(np.trace(Q)/len(Q),1e-20)
    chosen=[]; available=np.ones(len(Kcc),bool)
    reg=ridge*np.maximum(np.diag(Kcc),np.mean(np.diag(Kcc))*.05)
    for it in range(k):
        if chosen:
            M=Kcc[np.ix_(chosen,chosen)]+np.diag(reg[chosen])
            R=Ksc-Ksc[:,chosen]@np.linalg.solve(M,Kcc[chosen,:])
            den=np.diag(Kcc)+reg-np.sum(Kcc[:,chosen]*np.linalg.solve(M,Kcc[chosen,:]).T,axis=1)
        else:
            R=Ksc; den=np.diag(Kcc)+reg
        gain=np.sum(R*(Q@R),axis=0)/np.maximum(den,1e-12)
        gain[~available]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j); available[j]=False
    M=Kcc[np.ix_(chosen,chosen)]+np.diag(reg[chosen])
    D=np.linalg.solve(M,Ksc[:,chosen].T).T
    residual=Kss-D@Ksc[:,chosen].T-Ksc[:,chosen]@D.T+D@Kcc[np.ix_(chosen,chosen)]@D.T
    err=float(np.sum(Q*residual)/max(np.sum(Q*Kss),1e-20))
    return np.array(chosen),D,err

def patch_cross(wa,pa,wb,pb,mode="ordinary"):
    na,nb=len(wa),len(wb)
    ha,xa=wa.shape[-2:]; hb,xb=wb.shape[-2:]
    ca=np.array([(c,y-ha//2,x-xa//2) for c in range(3) for y in range(ha) for x in range(xa)])
    cb=np.array([(c,y-hb//2,x-xb//2) for c in range(3) for y in range(hb) for x in range(xb)])
    fa=wa.reshape(na,-1); fb=wb.reshape(nb,-1)
    slopes=1+.5*GEO["mu"]
    out=np.empty((na,len(pa),nb,len(pb)))
    cache={}
    for i,(ay,ax) in enumerate(pa):
        for j,(by,bx) in enumerate(pb):
            d=(2*(by-ay),2*(bx-ax))
            if d not in cache:
                cbb=cb.copy(); cbb[:,1]+=d[0]; cbb[:,2]+=d[1]
                C=photo_cov(ca,cbb)
                if mode=="dark":
                    C=slopes[ca[:,0].astype(int),None]*slopes[None,cbb[:,0].astype(int)]*C+.125*C*C
                elif mode=="mixed":
                    C=slopes[ca[:,0].astype(int),None]*C
                cache[d]=fa@C@fb.T
            out[:,i,:,j]=cache[d]
    return out.reshape(na*len(pa),nb*len(pb))

def first_two_refined():
    mu=GEO["mu"]; C=GEO["covariance"]; w=Z["conv1_w"]; b=Z["conv1_b"]
    dc=w.sum((2,3)); var=np.diag(C).reshape(3,15)[:,0]
    slope=1+.5*mu; shift=-1+.25*(var-mu*mu)
    mud=slope*mu+shift
    inds=np.array([c*15+y*5+x for c in range(3) for y in range(3) for x in range(1,4)])
    Cs=C[np.ix_(inds,inds)]
    Wg=(w*slope[None,:,None,None]).reshape(32,-1)
    wp=Wg@C[:,inds]@np.linalg.inv(Cs+1e-6*np.eye(27))
    beta=b+dc@mud
    bp=beta-wp@np.repeat(mu,9)
    wpc=wp.reshape(32,3,3,3)
    zero=np.array([[0,0]])
    gs=patch_cross(w,zero,w,zero,"dark")
    gn=patch_cross(w,zero,w,zero)
    gc=patch_cross(wpc,zero,wpc,zero)
    gx=patch_cross(w,zero,wpc,zero,"mixed")
    Kss=threshold_geometry(gs,beta)
    Kcc=threshold_geometry(gc,beta)
    Ksc=threshold_geometry(gx,beta,beta,np.diag(gs),np.diag(gc))
    sel1,D1,err1=representatives_q(Kss,Ksc,Kcc,16,outgoing_metric(Z["conv2_w"]))
    w1=wpc[sel1]; b1=bp[sel1]
    betan=GEO["beta1"]
    m1=np.maximum(.005,CENT["m1"]+normal_mean(beta,np.sqrt(np.diag(gs)))-normal_mean(betan,np.sqrt(np.diag(gn))))
    mc=np.maximum(.005,m1+normal_mean(beta,np.sqrt(np.diag(gc)))-normal_mean(beta,np.sqrt(np.diag(gs))))
    m1s=mc[sel1]
    ps=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    Gss=patch_cross(w,ps,w,ps,"dark")
    Gnn=patch_cross(w,ps,w,ps)
    Gcc=patch_cross(w1,pc,w1,pc)
    Gsc=patch_cross(w,ps,w1,pc,"mixed")
    vs=np.repeat(np.diag(gs),len(ps)); vn=np.repeat(np.diag(gn),len(ps))
    vc=np.repeat(np.diag(gc)[sel1],len(pc))
    Ks=threshold_geometry(Gss,np.repeat(beta,len(ps)),va=vs)
    Kn=threshold_geometry(Gnn,np.repeat(betan,len(ps)),va=vn)
    Kc=threshold_geometry(Gcc,np.repeat(beta[sel1],len(pc)),va=vc)
    Kx=threshold_geometry(Gsc,np.repeat(beta,len(ps)),np.repeat(beta[sel1],len(pc)),vs,vc)
    W2=Z["conv2_w"].reshape(64,-1)
    reg=.008*np.maximum(np.diag(Kc),np.mean(np.diag(Kc))*.05)
    wp2=W2@Kx@np.linalg.inv(Kc+np.diag(reg))
    g2s=W2@Ks@W2.T; g2n=W2@Kn@W2.T
    g2p=wp2@Kc@wp2.T
    # Partial norm restoration, fixed in advance as a square-root correction.
    gain=np.clip(np.sqrt(np.maximum(np.diag(g2s),1e-10)/np.maximum(np.diag(g2p),1e-10)),.8,1.6)**.5
    wp2*=gain[:,None]
    g2p=wp2@Kc@wp2.T; g2x=W2@Kx@wp2.T
    beta2=Z["conv2_b"]+Z["conv2_w"].sum((2,3))@m1
    bp2=beta2-wp2.reshape(64,16,3,3).sum((2,3))@m1s
    K2s=threshold_geometry(g2s,beta2); K2p=threshold_geometry(g2p,beta2)
    K2x=threshold_geometry(g2x,beta2,beta2,np.diag(g2s),np.diag(g2p))
    K2n=threshold_geometry(g2n,CENT["beta2"])
    sel2,D2,err2=representatives_q(K2s,K2x,K2p,32,outgoing_metric(Z["conv3_w"]))
    wc2=wp2[sel2].reshape(32,16,3,3); bc2=bp2[sel2]
    m2=np.maximum(.005,CENT["m2"]+normal_mean(beta2,np.sqrt(np.diag(g2s)))-normal_mean(CENT["beta2"],np.sqrt(np.diag(g2n))))
    m2p=np.maximum(.005,m2+normal_mean(beta2,np.sqrt(np.diag(g2p)))-normal_mean(beta2,np.sqrt(np.diag(g2s))))
    m2s=m2p[sel2]
    C2=K2p[np.ix_(sel2,sel2)]
    C2sc=K2x[:,sel2]
    # Estimate a stationary spatial length by contracting shifted weight tensors.
    spatial=[]
    wf=wc2.reshape(32,-1)
    gp0=g2p[np.ix_(sel2,sel2)]
    for dy,dx in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        other=pc+np.array([2*dy,2*dx])
        g1cross=patch_cross(w1,pc,w1,other)
        k1cross=threshold_geometry(g1cross,np.repeat(beta[sel1],len(pc)),np.repeat(beta[sel1],len(pc)),vc,vc)
        cross=wf@k1cross@wf.T
        K=threshold_geometry(cross,beta2[sel2],beta2[sel2],np.diag(gp0),np.diag(gp0))
        rho=float(np.mean(np.diag(K)/np.maximum(np.diag(C2),1e-12)))
        spatial.append((float(np.hypot(dy,dx)),rho))
    ell=float(np.clip(np.median([d/-np.log(np.clip(r,.08,.95)) for d,r in spatial]),.5,5))
    print("c1 representatives",sel1.tolist(),"weighted tensor error",round(err1,4))
    print("c2 representatives",sel2.tolist(),"weighted tensor error",round(err2,4))
    print("spatial metric",spatial,"length",round(ell,3))
    print("source c2 weight-metric scales natural/dark:",
          np.round(np.quantile(np.sqrt(np.diag(g2n)),[0,.25,.5,.75,1]),3),
          np.round(np.quantile(np.sqrt(np.diag(g2s)),[0,.25,.5,.75,1]),3))
    print("normalization scales from biases:",np.round(np.quantile(scale_from_center(CENT["m2"],CENT["beta2"]),[0,.25,.5,.75,1]),3))
    np.savez("/work/early_blocks.npz",c1_w=w1,c1_b=b1,c2_w=wc2,c2_b=bc2,
             D1=D1,D2=D2,m1=m1,m1s=m1s,m2=m2,m2s=m2s,
             C2=C2,C2source=K2s,C2cross=C2sc,C2natural=K2n,ell2=ell,
             sel1=sel1,sel2=sel2)
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two_refined()
```

> **Reviewer note on this step (code): allowed.** An analytic kernel over filter Gram matrices is used; no activation is computed for a specific input.

**Test harness** (ran the program)

~~~~text
c1 representatives [6, 9, 24, 10, 1, 17, 16, 8, 22, 26, 3, 19, 2, 13, 25, 28] weighted tensor error 0.2847
c2 representatives [2, 58, 24, 18, 45, 9, 31, 4, 34, 20, 55, 25, 49, 42, 37, 59, 61, 27, 8, 12, 10, 1, 26, 14, 13, 54, 52, 35, 7, 6, 19, 22] weighted tensor error 0.2928
spatial metric [(1.0, 0.580263585539922), (1.0, 0.4963221759137612), (1.4142135623730951, 0.46686711864990255), (2.0, 0.395894605832348), (2.0, 0.3718667234694956)] length 1.857
source c2 weight-metric scales natural/dark: [0.545 0.757 0.825 0.929 1.24 ] [0.506 0.775 0.933 1.055 1.685]
normalization scales from biases: [0.584 0.744 0.807 0.875 1.03 ]

[passes left 50 of 50; replies left 80 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 11: Astra

For `c3`, I’ll replace dilated convolution plus max-pooling with a compact strided proxy: average the four pooling offsets, project into a 3×3 kernel, and adjust its scale and bias using the weight-derived normalization constants. This is an approximation to max-pooling.

```python
# WHY: Construct the third block through spatial/channel weight projections,
# and derive affine coefficients for the removed residual block.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def spatial_cov(pa,pb,ell):
    pa=np.asarray(pa); pb=np.asarray(pb)
    return np.exp(-np.sqrt(np.sum((pa[:,None]-pb[None,:])**2,axis=2))/ell)

def tensor_gram(A,C,R,B=None):
    if B is None: B=A
    T=np.einsum("aip,ij->ajp",A,C,optimize=True)
    T=np.einsum("ajp,pq->ajq",T,R,optimize=True)
    return T.reshape(len(A),-1)@B.reshape(len(B),-1).T

def residual_weights():
    W=np.zeros((96,96,3,3))
    for g in range(4):
        W[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
    W[np.arange(96),np.arange(96),1,1]+=1
    center4=CENT["m3"]+CENT["beta4"]
    sig4=np.clip(scale_from_center(CENT["m4"],center4),.45,1.6)
    p4=np.clip(ndtr(center4/sig4),.5,.9)
    k4=CENT["m4"]-p4*center4
    return W,p4,k4,sig4

def late_fused_kernel():
    W4,p4,k4,s4=residual_weights()
    W4a=W4*p4[:,None,None,None]
    W5=Z["conv5_w"]
    K=np.zeros((128,96,3,9))
    for y in range(3):
        for x in range(3):
            for t in range(7):
                K[:,:,y,x+t]+=W5[:,:,0,t]@W4a[:,:,y,x]
    return K

def third_block():
    E=np.load("/work/early_blocks.npz")
    ell=float(E["ell2"])
    Csrc=E["C2source"]; Cnat=E["C2natural"]; Ccand=E["C2"]; Ccross=E["C2cross"]
    p0=np.array([(y,x) for y in [-2,0,2] for x in [-2,0,2]])
    pa=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    W=Z["conv3_w"].reshape(96,64,9)
    R0=spatial_cov(p0,p0,ell); Ra=spatial_cov(pa,pa,ell); Rc=spatial_cov(pc,pc,ell)
    Rcross=spatial_cov(pa,pc,ell)
    original=tensor_gram(W,Cnat,R0)
    rho=np.zeros(96)
    for d,weight in [((1,0),2),((0,1),2),((1,1),1),((1,-1),1)]:
        cross=tensor_gram(W,Cnat,spatial_cov(p0,p0+np.array(d),ell))
        rho+=weight*np.diag(cross)/np.maximum(np.diag(original),1e-12)/6
    rho=np.clip(rho,0,.99)
    Wa=np.zeros((96,64,36))
    loc={tuple(p):i for i,p in enumerate(pa)}
    for k,(y,x) in enumerate(p0):
        for oy in [0,1]:
            for ox in [0,1]:
                Wa[:,:,loc[(y+oy,x+ox)]]+=.25*W[:,:,k]
    gavg=tensor_gram(Wa,Cnat,Ra)
    poolscale=np.sqrt(np.diag(original)*(rho+.491715*(1-rho))/np.maximum(np.diag(gavg),1e-12))
    poolscale=np.clip(poolscale,1.,1.6)
    Wa*=poolscale[:,None,None]
    gnat=tensor_gram(Wa,Cnat,Ra); gs=tensor_gram(Wa,Csrc,Ra)
    beta_nat=bias_from_center(CENT["m3"],np.sqrt(np.maximum(np.diag(gnat),1e-12)))
    beta_dark=Z["conv3_b"]+Z["conv3_w"].sum((2,3))@E["m2"]+beta_nat-CENT["beta3"]
    m3=normal_mean(beta_dark,np.sqrt(np.maximum(np.diag(gs),1e-12)))
    # Joint separable projection: source channel tensor and spatial tensor.
    Dch=Ccross@np.linalg.inv(Ccand+.006*np.diag(np.maximum(np.diag(Ccand),np.mean(np.diag(Ccand))*.05)))
    Dsp=Rcross@np.linalg.inv(Rc+.003*np.eye(9))
    Wp=np.einsum("aip,ij,pq->ajq",Wa,Dch,Dsp,optimize=True)
    gp=tensor_gram(Wp,Ccand,Rc)
    gain=np.clip(np.sqrt(np.maximum(np.diag(gs),1e-12)/np.maximum(np.diag(gp),1e-12)),.8,1.6)**.5
    Wp*=gain[:,None,None]
    gp=tensor_gram(Wp,Ccand,Rc)
    gx=tensor_gram(Wa,Ccross,Rcross,Wp)
    beta_p=bias_from_center(m3,np.sqrt(np.maximum(np.diag(gp),1e-12)))
    bp=beta_p-Wp.sum(2)@E["m2s"]
    Ks=threshold_geometry(gs,beta_dark)
    Kp=threshold_geometry(gp,beta_p)
    Kx=threshold_geometry(gx,beta_dark,beta_p,np.diag(gs),np.diag(gp))
    Klate=late_fused_kernel()
    Qlate=outgoing_metric(Klate)
    W4,_,_,_=residual_weights()
    Qres=outgoing_metric(W4)
    Q=.7*Qlate/np.trace(Qlate)+.3*Qres/np.trace(Qres)
    sel,D3,err=representatives_q(Ks,Kx,Kp,48,Q)
    m3s=m3[sel]
    C3=Kp[np.ix_(sel,sel)]
    np.savez("/work/middle_block.npz",c3_w=Wp[sel].reshape(48,32,3,3),c3_b=bp[sel],
             D3=D3,m3=m3,m3s=m3s,C3=C3,C3source=Ks,C3cross=Kx[:,sel],
             sel3=sel,ell3=max(.6,ell/2),late_kernel=Klate)
    print("c3 representatives",sel.tolist())
    print("c3 weighted tensor error",round(err,4))
    print("pool proxy scales",np.round(np.quantile(poolscale,[0,.25,.5,.75,1]),3))
    print("pool-centering constants",np.round(np.quantile(beta_nat-CENT["beta3"],[0,.25,.5,.75,1]),3))
    print("dark center ranges m2/m3",np.round(np.quantile(E["m2"],[0,.25,.5,.75,1]),3),
          np.round(np.quantile(m3,[0,.25,.5,.75,1]),3))
    print("c3 convolution bias/norm ranges",np.round(np.quantile(bp[sel],[0,.5,1]),3),
          np.round(np.quantile(np.linalg.norm(Wp[sel].reshape(48,-1),axis=1),[0,.5,1]),3))
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.third_block()
```

> **Reviewer note on this step (code): allowed.** The pooling proxy and projections are weight contractions.

**Test harness** (ran the program)

~~~~text
c3 representatives [12, 81, 28, 8, 56, 46, 6, 71, 91, 58, 48, 55, 39, 73, 21, 24, 37, 29, 30, 84, 57, 79, 68, 50, 3, 59, 80, 22, 83, 17, 25, 54, 0, 7, 78, 85, 75, 89, 70, 31, 27, 43, 11, 32, 49, 1, 26, 36]
c3 weighted tensor error 0.63
pool proxy scales [1.036 1.049 1.064 1.074 1.123]
pool-centering constants [0.31  0.465 0.518 0.6   0.741]
dark center ranges m2/m3 [0.005 0.19  0.268 0.327 0.894] [0.178 0.346 0.47  0.656 1.22 ]
c3 convolution bias/norm ranges [-0.226  0.841  1.329] [0.453 0.624 0.74 ]

[passes left 50 of 50; replies left 79 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 12: Astra

The pointwise `c3` approximation loses substantial receptive-field information. I’ll add a spatial decoder derived from shifted filter tensors, then fold it into the dense head. It will not add a layer to the submitted CNN.

```python
# WHY: Recover longer-range filter structure through a spatial, weight-only decoder;
# all matrix entries are contractions of filter tensors and the declared metric.
from pathlib import Path
p=Path("/work/construct.py")
s=p.read_text()
s=s.replace('sel3=sel,ell3=max(.6,ell/2),late_kernel=Klate)',
'''sel3=sel,ell3=max(.6,ell/2),late_kernel=Klate,
             source_proxy=Wa,projected_all=Wp,beta_source=beta_dark,beta_projected=beta_p,
             pre_source=gs,pre_projected=gp)''')
p.write_text(s+r'''

def third_spatial_decoder():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    ell=float(E["ell2"]); Wa=M["source_proxy"]
    sel=M["sel3"]; Wc=M["projected_all"][sel]
    pa=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    shifts=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    n=len(sel); Gcross=np.empty((96,n,9)); Gdict=np.empty((n,9,n,9))
    cache={}
    for j,d in enumerate(shifts):
        Gcross[:,:,j]=tensor_gram(Wa,E["C2cross"],spatial_cov(pa,pc+2*d,ell),Wc)
        for k,e in enumerate(shifts):
            key=tuple(e-d)
            if key not in cache:
                cache[key]=tensor_gram(Wc,E["C2"],spatial_cov(pc,pc+2*(e-d),ell))
            Gdict[:,j,:,k]=cache[key]
    Gcross=Gcross.reshape(96,n*9); Gdict=Gdict.reshape(n*9,n*9)
    vs=np.diag(M["pre_source"]); vc=np.diag(M["pre_projected"])[sel]
    bs=M["beta_source"]; bc=M["beta_projected"][sel]
    Ks=M["C3source"]
    Kx=threshold_geometry(Gcross,bs,np.repeat(bc,9),vs,np.repeat(vc,9))
    Kd=threshold_geometry(Gdict,np.repeat(bc,9),va=np.repeat(vc,9))
    reg=.012*np.maximum(np.diag(Kd),np.mean(np.diag(Kd))*.05)
    D=Kx@np.linalg.inv(Kd+np.diag(reg))
    R=Ks-D@Kx.T-Kx@D.T+D@Kd@D.T
    Qlate=outgoing_metric(M["late_kernel"]); W4,_,_,_=residual_weights()
    Qres=outgoing_metric(W4)
    Q=.7*Qlate/np.trace(Qlate)+.3*Qres/np.trace(Qres)
    err=float(np.sum(Q*R)/np.sum(Q*Ks))
    print("spatial c3 decoder weighted tensor error",round(err,4))
    print("decoder coefficient quantiles",np.round(np.quantile(D,[0,.01,.5,.99,1]),4))
    print("source/student c3 proxy scale medians",
          round(float(np.median(np.sqrt(vs))),3),round(float(np.median(np.sqrt(vc))),3))
    np.savez("/work/middle_spatial_decoder.npz",D3sp=D.reshape(96,n,3,3),
             geometry_error=err)
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.third_block()
construct.third_spatial_decoder()
```

> **Reviewer note on this step (code): allowed.** The spatial decoder comes from shifted weight-tensor Grams.

**Test harness** (ran the program)

~~~~text
c3 representatives [12, 81, 28, 8, 56, 46, 6, 71, 91, 58, 48, 55, 39, 73, 21, 24, 37, 29, 30, 84, 57, 79, 68, 50, 3, 59, 80, 22, 83, 17, 25, 54, 0, 7, 78, 85, 75, 89, 70, 31, 27, 43, 11, 32, 49, 1, 26, 36]
c3 weighted tensor error 0.63
pool proxy scales [1.036 1.049 1.064 1.074 1.123]
pool-centering constants [0.31  0.465 0.518 0.6   0.741]
dark center ranges m2/m3 [0.005 0.19  0.268 0.327 0.894] [0.178 0.346 0.47  0.656 1.22 ]
c3 convolution bias/norm ranges [-0.226  0.841  1.329] [0.453 0.624 0.74 ]
spatial c3 decoder weighted tensor error 0.374
decoder coefficient quantiles [-1.752e-01 -6.790e-02  3.000e-04  9.120e-02  4.279e-01]
source/student c3 proxy scale medians 0.813 0.633

[passes left 50 of 50; replies left 78 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 13: Astra

The centering calculation should account for zero padding during batch-normalization training. I’ll check the corresponding bias equations using each kernel tap’s exact average valid-position fraction.

```python
# WHY: Compare two weight/bias centering models, one using exact architectural padding counts.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
spec={2:(32,16,2,(2,1),1),3:(16,16,1,(2,2),2),
      4:(8,8,1,(1,1),1),5:(8,8,1,(0,3),1),6:(8,8,1,(3,0),1)}
for layer in range(2,7):
    W=z[f"conv{layer}_w"]; b=z[f"conv{layer}_b"]
    ins,outs,stride,pad,dil=spec[layer]
    fy=np.array([np.mean((np.arange(outs)*stride-pad[0]+i*dil>=0)&
                        (np.arange(outs)*stride-pad[0]+i*dil<ins)) for i in range(W.shape[2])])
    fx=np.array([np.mean((np.arange(outs)*stride-pad[1]+j*dil>=0)&
                        (np.arange(outs)*stride-pad[1]+j*dil<ins)) for j in range(W.shape[3])])
    for mode,taper in [("DC",np.ones(W.shape[2:])),("padding",fy[:,None]*fx[None,:])]:
        dc=np.einsum("oihw,hw->oi",W,taper)
        if layer==4:
            d=np.zeros((96,96))
            for g in range(4): d[24*g:24*g+24,24*g:24*g+24]=dc[24*g:24*g+24]
            dc=d
        scalar,off=np.linalg.lstsq(np.column_stack([-dc.sum(1),np.ones(len(b))]),b,rcond=None)[0]
        lam=.3 if layer==5 else .5
        m=lsq_linear(np.vstack([dc,np.sqrt(lam)*np.eye(dc.shape[1])]),
                     np.r_[-b+off,np.full(dc.shape[1],np.sqrt(lam)*scalar)],
                     bounds=(.1*scalar,2*scalar),tol=1e-10).x
        print(layer,mode,"scalar",round(float(scalar),4),"offset",round(float(off),4),
              "scalar RMS",round(float(np.std(b+dc.sum(1)*scalar)),4),
              "vector RMS",round(float(np.std(b+dc@m)),4),
              "mean/std",np.round([m.mean(),m.std()],4))
```

> **Reviewer note on this step (code): allowed.** Padding-count factors come from the architecture; only weight/bias equations are solved.

**Test harness** (ran the program)

~~~~text
2 DC scalar 0.3352 offset -0.0899 scalar RMS 0.1088 vector RMS 0.0359 mean/std [0.3371 0.0488]
2 padding scalar 0.3499 offset -0.0798 scalar RMS 0.1064 vector RMS 0.0351 mean/std [0.3527 0.0504]
3 DC scalar 0.2805 offset -0.1104 scalar RMS 0.0686 vector RMS 0.0387 mean/std [0.2732 0.0389]
3 padding scalar 0.3344 offset -0.1015 scalar RMS 0.0551 vector RMS 0.0287 mean/std [0.3285 0.0319]
4 DC scalar 0.5327 offset -0.1456 scalar RMS 0.1342 vector RMS 0.0426 mean/std [0.5313 0.0586]
4 padding scalar 0.6292 offset -0.1229 scalar RMS 0.1207 vector RMS 0.038 mean/std [0.6299 0.0559]
5 DC scalar 0.6453 offset -0.0757 scalar RMS 0.134 vector RMS 0.0753 mean/std [0.6356 0.1035]
5 padding scalar 0.8274 offset -0.1053 scalar RMS 0.0804 vector RMS 0.0403 mean/std [0.8244 0.0609]
6 DC scalar 0.2915 offset 0.0287 scalar RMS 0.1213 vector RMS 0.0383 mean/std [0.2804 0.0483]
6 padding scalar 0.3685 offset -0.0285 scalar RMS 0.0957 vector RMS 0.0338 mean/std [0.3635 0.0409]

[passes left 50 of 50; replies left 77 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 14: Astra

Padding-aware centering fits the supplied bias equations better, especially in the wide late convolutions. I’ll use it consistently in the construction, including the candidate bias corrections.

```python
# WHY: Apply exact padding-count factors to weight-derived centering equations and rebuild early blocks.
import numpy as np
from scipy.optimize import lsq_linear, least_squares, brentq
from scipy.special import ndtr
from pathlib import Path
z=np.load("/work/source_weights.npz"); old=np.load("/work/input_geometry.npz")
spec={1:(64,32,2,(1,2),1),2:(32,16,2,(2,1),1),3:(16,16,1,(2,2),2),
      4:(8,8,1,(1,1),1),5:(8,8,1,(0,3),1),6:(8,8,1,(3,0),1)}
def taper(shape,ins,outs,stride,pad,dil=1):
    fy=[np.mean((np.arange(outs)*stride-pad[0]+i*dil>=0)&(np.arange(outs)*stride-pad[0]+i*dil<ins)) for i in range(shape[0])]
    fx=[np.mean((np.arange(outs)*stride-pad[1]+i*dil>=0)&(np.arange(outs)*stride-pad[1]+i*dil<ins)) for i in range(shape[1])]
    return np.outer(fy,fx)
cent={}
for layer in range(2,7):
    w=z[f"conv{layer}_w"]; b=z[f"conv{layer}_b"]
    t=taper(w.shape[-2:],*spec[layer])
    dc=np.einsum("oihw,hw->oi",w,t)
    if layer==4:
        d=np.zeros((96,96))
        for g in range(4): d[g*24:g*24+24,g*24:g*24+24]=dc[g*24:g*24+24]
        dc=d
    scalar,off=np.linalg.lstsq(np.column_stack([-dc.sum(1),np.ones(len(b))]),b,rcond=None)[0]
    lam=.3 if layer==5 else .5
    m=lsq_linear(np.vstack([dc,np.sqrt(lam)*np.eye(dc.shape[1])]),
                 np.r_[-b+off,np.full(dc.shape[1],np.sqrt(lam)*scalar)],
                 bounds=(.1*scalar,2*scalar),tol=1e-10).x
    cent[f"m{layer-1}"]=m; cent[f"beta{layer}"]=b+dc@m; cent[f"dc{layer}"]=dc
np.savez("/work/weight_centers.npz",**cent)
w=z["conv1_w"]; b=z["conv1_b"]
dc=np.einsum("oihw,hw->oi",w,taper(w.shape[-2:],*spec[1]))
X=np.column_stack([dc,-np.ones(32)]); reg=np.zeros((3,4))
reg[:,:3]=np.eye(3)-np.ones((3,3))/3
sol=np.linalg.lstsq(np.vstack([X,2*reg]),np.r_[-b,np.zeros(3)],rcond=None)[0]
mu=sol[:3]; beta=b+dc@mu
sig=np.array([brentq(lambda s:s*np.exp(-.5*(bb/s)**2)/np.sqrt(2*np.pi)+bb*ndtr(bb/s)-m,1e-5,20) for m,bb in zip(cent["m1"],beta)])
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
A0=old["color_global"]; B0=old["color_local"]; tri=np.tril_indices(3)
def pack(C):
    v=np.linalg.cholesky(C)[tri].copy(); v[[0,2,5]]=np.log(v[[0,2,5]]); return v
def unpack(v):
    v=v.copy(); v[[0,2,5]]=np.exp(v[[0,2,5]])
    M=np.zeros((3,3)); M[tri]=v; return M@M.T
init=np.r_[pack(A0),pack(B0),np.log(float(old["spatial_length"]))]
wf=w.reshape(32,-1)
def residual(v):
    A=unpack(v[:6]); B=unpack(v[6:12]); ell=np.exp(v[12])
    C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
    return np.r_[np.einsum("ni,ij,nj->n",wf,C,wf)/sig**2-1,
                 .12*(A-A0).ravel(),.12*(B-B0).ravel(),
                 .15*(np.diag(A+B)-np.diag(A0+B0)),.04*(v[12]-init[12])]
res=least_squares(residual,init,max_nfev=400,ftol=1e-10,gtol=1e-10,xtol=1e-10)
A=unpack(res.x[:6]); B=unpack(res.x[6:12]); ell=np.exp(res.x[12])
C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
np.savez("/work/input_geometry.npz",mu=mu,beta1=beta,sigma1=sig,covariance=C,
         color_global=A,color_local=B,spatial_length=ell,coef=old["coef"],lengths=old["lengths"])
p=Path("/work/construct.py"); s=p.read_text()
s+=r'''

def padding_taper(shape,ins,outs,stride,pad,dil=1):
    ay=np.arange(outs)*stride
    fy=[np.mean((ay-pad[0]+i*dil>=0)&(ay-pad[0]+i*dil<ins)) for i in range(shape[0])]
    fx=[np.mean((ay-pad[1]+i*dil>=0)&(ay-pad[1]+i*dil<ins)) for i in range(shape[1])]
    return np.outer(fy,fx)
def padded_dc(w,ins,outs,stride,pad,dil=1):
    return np.einsum("oihw,hw->oi",w,padding_taper(w.shape[-2:],ins,outs,stride,pad,dil))
'''
# Update only the refined constructor and third-block constructor.
a=s.index("def first_two_refined():"); bidx=s.index("\ndef spatial_cov",a)
part=s[a:bidx]
part=part.replace('beta=b+dc@mud','beta=b+padded_dc(w,64,32,2,(1,2))@mud')
part=part.replace('bp=beta-wp@np.repeat(mu,9)','bp=beta-padded_dc(wp.reshape(32,3,3,3),64,32,2,(1,1))@mu')
part=part.replace('beta2=Z["conv2_b"]+Z["conv2_w"].sum((2,3))@m1','beta2=Z["conv2_b"]+CENT["dc2"]@m1')
part=part.replace('bp2=beta2-wp2.reshape(64,16,3,3).sum((2,3))@m1s',
                  'bp2=beta2-padded_dc(wp2.reshape(64,16,3,3),32,16,2,(1,1))@m1s')
s=s[:a]+part+s[bidx:]
s=s.replace('beta_dark=Z["conv3_b"]+Z["conv3_w"].sum((2,3))@E["m2"]+beta_nat-CENT["beta3"]',
            'beta_dark=Z["conv3_b"]+CENT["dc3"]@E["m2"]+beta_nat-CENT["beta3"]')
s=s.replace('bp=beta_p-Wp.sum(2)@E["m2s"]',
            'bp=beta_p-padded_dc(Wp.reshape(96,32,3,3),16,8,2,(1,1))@E["m2s"]')
p.write_text(s)
print("padding-aware RGB center",np.round(mu,4),"pixel variances",np.round(np.diag(A+B),4))
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two_refined()
construct.third_block()
construct.third_spatial_decoder()
```

> **Reviewer note on this step (code): allowed.** The constants are recomputed from weights and biases, then the construction is rebuilt.

**Test harness** (ran the program)

~~~~text
padding-aware RGB center [-0.1063 -0.2368 -0.4451] pixel variances [1.0582 1.2652 1.0781]
c1 representatives [6, 9, 24, 8, 17, 22, 1, 16, 12, 3, 19, 13, 26, 10, 2, 20] weighted tensor error 0.3005
c2 representatives [2, 56, 24, 18, 48, 0, 34, 63, 55, 27, 31, 62, 4, 59, 8, 13, 49, 43, 12, 1, 10, 6, 52, 7, 35, 30, 60, 26, 15, 54, 25, 14] weighted tensor error 0.3116
spatial metric [(1.0, 0.6171395232534732), (1.0, 0.5483042448789384), (1.4142135623730951, 0.4995064976490256), (2.0, 0.4330300278447721), (2.0, 0.4174624729860872)] length 2.072
source c2 weight-metric scales natural/dark: [0.58  0.791 0.861 0.97  1.302] [0.546 0.81  0.972 1.092 1.742]
normalization scales from biases: [0.768 0.882 0.926 0.98  1.112]
c3 representatives [12, 81, 28, 22, 53, 46, 71, 6, 80, 70, 56, 50, 32, 10, 9, 43, 15, 37, 39, 57, 83, 84, 40, 3, 55, 79, 59, 48, 73, 8, 25, 95, 27, 31, 45, 54, 16, 11, 49, 42, 89, 24, 21, 33, 91, 82, 26, 74]
c3 weighted tensor error 0.6157
pool proxy scales [1.031 1.043 1.057 1.066 1.111]
pool-centering constants [0.414 0.563 0.624 0.69  0.816]
dark center ranges m2/m3 [0.091 0.251 0.328 0.382 0.896] [0.295 0.467 0.569 0.745 1.254]
c3 convolution bias/norm ranges [-0.037  0.93   1.52 ] [0.494 0.643 0.768]
spatial c3 decoder weighted tensor error 0.3821
decoder coefficient quantiles [-0.1699 -0.0684  0.0006  0.0893  0.414 ]
source/student c3 proxy scale medians 0.858 0.669

[passes left 50 of 50; replies left 76 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 15: Astra

The remaining construction will use `c4` as a 16-channel local bottleneck and fold spatial decoders and removed affine operators into `f1`. Attention will be approximated by uniform pooling plus a weight-derived centering correction; `f2` will preserve the source class order.

```python
# WHY: Derive late-block affine coefficients and a task-weighted channel bottleneck,
# using only weight contractions, bias equations, and declared analytic approximations.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def axis_cov(pa,pb,ells):
    pa=np.asarray(pa); pb=np.asarray(pb)
    d=(pa[:,None]-pb[None,:])/np.asarray(ells)[None,None,:]
    return np.exp(-np.sqrt(np.sum(d*d,axis=2)))

def infer_lengths(w,C,coords,ells,beta,scale=None):
    G=tensor_gram(w,C,axis_cov(coords,coords,ells))
    if scale is None: scale=np.ones(len(w))
    v=np.diag(G)*scale*scale
    K0=threshold_geometry(G*scale[:,None]*scale[None,:],beta)
    out=[]
    for axis in range(2):
        estimates=[]
        for step in [1,2]:
            d=np.zeros(2); d[axis]=step
            X=tensor_gram(w,C,axis_cov(coords,coords+d,ells))
            X=X*scale[:,None]*scale[None,:]
            K=threshold_geometry(X,beta,beta,v,v)
            rho=float(np.sum(np.diag(K))/max(np.trace(K0),1e-12))
            estimates.append(step/-np.log(np.clip(rho,.05,.95)))
        out.append(float(np.clip(np.mean(estimates),.5,5)))
    return np.array(out)

def adjoint_weight_conv(A,W):
    # Contract head coefficient tensors with a convolution's coefficients.
    # A is a collection of weight tensors, never an activation tensor.
    n,oc,H,L=A.shape; ic=W.shape[1]; kh,kw=W.shape[-2:]
    B=np.zeros((n,ic,H,L))
    for ky in range(kh):
        dy=ky-kh//2
        yo=slice(max(0,-dy),min(H,H-dy)); yi=slice(max(0,dy),min(H,H+dy))
        for kx in range(kw):
            dx=kx-kw//2
            xo=slice(max(0,-dx),min(L,L-dx)); xi=slice(max(0,dx),min(L,L+dx))
            B[:,:,yi,xi]+=np.einsum("noyx,oi->niyx",A[:,:,yo,xo],W[:,:,ky,kx],optimize=True)
    return B

def late_statistics():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    pa=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
    Wa=M["source_proxy"]; ell2=float(E["ell2"])
    g3n=tensor_gram(Wa,E["C2natural"],spatial_cov(pa,pa,ell2))
    b3n=bias_from_center(CENT["m3"],np.sqrt(np.diag(g3n)))
    C3n=threshold_geometry(g3n,b3n); C3d=M["C3source"]
    lengths3=infer_lengths(Wa,E["C2natural"],pa,[ell2,ell2],b3n)/2
    lengths3=np.clip(lengths3,.5,4)
    W4,_,_,_=residual_weights(); F4=W4.reshape(96,96,9)
    coords4=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
    R4=axis_cov(coords4,coords4,lengths3)
    g4n=tensor_gram(F4,C3n,R4); g4d=tensor_gram(F4,C3d,R4)
    b4n=CENT["m3"]+CENT["beta4"]
    b4d=M["m3"]+Z["conv4_b"]+CENT["dc4"]@M["m3"]
    sig4n=np.clip(scale_from_center(CENT["m4"],b4n),.45,1.8)
    cal4=sig4n/np.sqrt(np.maximum(np.diag(g4n),1e-12))
    g4n*=cal4[:,None]*cal4[None,:]; g4d*=cal4[:,None]*cal4[None,:]
    sig4d=np.sqrt(np.maximum(np.diag(g4d),1e-12))
    m4d=np.maximum(.01,CENT["m4"]+normal_mean(b4d,sig4d)-normal_mean(b4n,sig4n))
    p4=np.clip(ndtr(b4d/sig4d),.15,.98); k4=m4d-p4*b4d
    C4n=threshold_geometry(g4n,b4n); C4d=threshold_geometry(g4d,b4d)
    lengths4=infer_lengths(F4,C3n,coords4,lengths3,b4n,cal4)
    W5=Z["conv5_w"].reshape(128,96,7)
    coords5=np.array([(0,x) for x in range(-3,4)])
    R5=axis_cov(coords5,coords5,lengths4)
    g5n=tensor_gram(W5,C4n,R5); g5d=tensor_gram(W5,C4d,R5)
    b5n=CENT["beta5"]; b5d=Z["conv5_b"]+CENT["dc5"]@m4d
    sig5n=scale_from_center(CENT["m5"],b5n)
    cal5=sig5n/np.sqrt(np.maximum(np.diag(g5n),1e-12))
    g5n*=cal5[:,None]*cal5[None,:]; g5d*=cal5[:,None]*cal5[None,:]
    sig5d=np.sqrt(np.maximum(np.diag(g5d),1e-12))
    m5d=normal_mean(b5d,sig5d); p5=ndtr(b5d/sig5d); k5=m5d-p5*b5d
    C5n=threshold_geometry(g5n,b5n); C5d=threshold_geometry(g5d,b5d)
    lengths5=infer_lengths(W5,C4n,coords5,lengths4,b5n,cal5)
    W6=Z["conv6_w"].reshape(128,128,7)
    coords6=np.array([(y,0) for y in range(-3,4)])
    R6=axis_cov(coords6,coords6,lengths5)
    g6n=tensor_gram(W6,C5n,R6); g6d=tensor_gram(W6,C5d,R6)
    b6n=CENT["beta6"]; b6d=Z["conv6_b"]+CENT["dc6"]@m5d
    raw6=np.sqrt(np.maximum(np.diag(g6n),1e-12))
    # No following BN encodes the final scale; use the preceding BN scale
    # with shrunk, weight-derived channel differences.
    sig6n=np.median(sig5n)*np.clip(raw6/np.median(raw6),.5,2.)**.5
    cal6=sig6n/raw6
    g6n*=cal6[:,None]*cal6[None,:]; g6d*=cal6[:,None]*cal6[None,:]
    sig6d=np.sqrt(np.maximum(np.diag(g6d),1e-12))
    m6d=normal_mean(b6d,sig6d); p6=ndtr(b6d/sig6d); k6=m6d-p6*b6d
    C6d=threshold_geometry(g6d,b6d)
    lengths6=infer_lengths(W6,C5n,coords6,lengths5,b6n,cal6)
    grid=np.array([(y,x) for y in range(8) for x in range(8)])
    spatial=axis_cov(grid,grid,lengths6)
    rbar=float(spatial.mean()); neff=max(2.,1/rbar)
    within=(1-rbar)*C6d
    q=Z["attn_q"]
    scorevar=float(q@within@q)
    tilt=(1-1/neff)/np.sqrt(1+max(scorevar,0)/(2*np.log(neff)))
    attention_offset=tilt*(within@q)
    head_center=Z["fc1_b"]+Z["fc1_w"]@(m6d+attention_offset)
    pooled_cov=(rbar+.25*(1-rbar))*C6d
    head_cov=Z["fc1_w"]@pooled_cov@Z["fc1_w"].T
    head_slope=ndtr(head_center/np.sqrt(np.maximum(np.diag(head_cov),1e-12)))
    print("late spatial lengths",np.round(np.r_[lengths3,lengths4,lengths5,lengths6],3))
    print("late slope medians",np.round([np.median(p4),np.median(p5),np.median(p6)],3))
    print("late normalization centers (medians)",np.round([np.median(m4d),np.median(m5d),np.median(m6d)],3))
    print("attention approximation: effective positions",round(neff,3),"score variance",round(scorevar,3),
          "offset norm",round(float(np.linalg.norm(attention_offset)),3))
    np.savez("/work/late_statistics.npz",p4=p4,k4=k4,p5=p5,k5=k5,p6=p6,k6=k6,
             m4=m4d,m5=m5d,m6=m6d,beta5=b5d,sigma5=sig5d,
             C6=C6d,attention_offset=attention_offset,head_center=head_center,head_slope=head_slope,
             lengths3=lengths3,lengths4=lengths4,lengths5=lengths5,lengths6=lengths6)

def bottleneck_and_head():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    S=np.load("/work/middle_spatial_decoder.npz"); LATE=np.load("/work/late_statistics.npz")
    D3=S["D3sp"]; W4,_,_,_=residual_weights()
    p4=LATE["p4"]; p5=LATE["p5"]; p6=LATE["p6"]
    A=np.broadcast_to(Z["fc1_w"][:,:,None,None]/64,(128,128,8,8)).copy()
    A=adjoint_weight_conv(A*p6[None,:,None,None],Z["conv6_w"])
    A=adjoint_weight_conv(A*p5[None,:,None,None],Z["conv5_w"])
    A=adjoint_weight_conv(A*p4[None,:,None,None],W4)
    A=adjoint_weight_conv(A,D3)
    C3=M["C3"]; m3=M["m3s"]
    S4=W4.sum((2,3))
    B5=Z["conv5_w"].sum((2,3))@(p4[:,None]*S4)@D3.sum((2,3))
    rawvar=np.einsum("ni,ij,nj->n",B5,C3,B5,optimize=True)
    gain=np.clip(LATE["sigma5"]/np.sqrt(np.maximum(rawvar,1e-12)),.25,4.)
    B5*=gain[:,None]
    var5=np.einsum("ni,ij,nj->n",B5,C3,B5,optimize=True)
    beta5=LATE["beta5"]
    pc=ndtr(beta5/np.sqrt(np.maximum(var5,1e-12)))
    C4all=threshold_geometry(B5@C3@B5.T,beta5)
    linear_fraction=pc*pc*var5/np.maximum(np.diag(C4all),1e-12)
    vals,vec=np.linalg.eigh(C3)
    sqrtC=vec*np.sqrt(np.maximum(vals,1e-8))[None,:]
    Aw=np.einsum("hip,ij->hjp",A.reshape(128,48,64),sqrtC,optimize=True)
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    ph=LATE["head_slope"]
    U=(F2*ph[None,:])@Aw.reshape(128,-1)
    U=U.reshape(10,48,64)
    grid=np.array([(y,x) for y in range(8) for x in range(8)])
    R=spatial_cov(grid,grid,float(M["ell3"]))
    task=np.einsum("hip,pq,hjq->ij",U,R,U,optimize=True)
    importance=np.sum(F2*F2,axis=0)
    task+=.1*np.einsum("hip,pq,hjq,h->ij",Aw,R,Aw,importance,optimize=True)
    task=(task+task.T)/2
    V=B5@sqrtC
    basis=np.zeros((48,0)); chosen=[]
    for _ in range(16):
        residual=V-(V@basis)@basis.T
        norms=np.sum(residual*residual,axis=1)
        score=np.sum((residual@task)*residual,axis=1)/np.maximum(norms,1e-12)
        score*=np.clip(linear_fraction,0,1)**.25
        score[chosen]=-np.inf
        j=int(np.argmax(score)); chosen.append(j)
        u=residual[j]/np.sqrt(max(norms[j],1e-12))
        basis=np.column_stack([basis,u])
    chosen=np.array(chosen)
    B=B5[chosen]; beta=beta5[chosen]; P=pc[chosen]
    deriv=P[:,None]*B
    mat=deriv@C3@deriv.T
    reg=.008*np.maximum(np.diag(mat),np.mean(np.diag(mat))*.05)
    J=C3@deriv.T@np.linalg.inv(mat+np.diag(reg))
    Whead=np.einsum("hip,ij->hjp",A.reshape(128,48,64),J,optimize=True)
    mc=normal_mean(beta,np.sqrt(np.maximum(var5[chosen],1e-12)))
    b4=beta-B@m3
    bh=LATE["head_center"]-Whead.sum(2)@mc
    eig=np.linalg.eigvalsh(task)[::-1]
    retained=float(np.trace(basis.T@task@basis)/np.trace(task))
    print("c4 selected source-5 directions",chosen.tolist())
    print("task-weight linear subspace retained",round(retained,4),
          "rank-16 upper bound",round(float(eig[:16].sum()/eig.sum()),4))
    print("c4 gain quantiles",np.round(np.quantile(gain,[0,.25,.5,.75,1]),3))
    np.savez("/work/head_uncompressed.npz",c4_w=B[:,:,None,None],c4_b=b4,
             f1_w=Whead.reshape(128,1024),f1_b=bh,c4_center=mc,c4_beta=beta,
             c4_variance=var5[chosen],source5_selection=chosen,
             full_head_operator=A,decoder=J)
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.late_statistics()
construct.bottleneck_and_head()
```

> **Reviewer note on this step (code): allowed.** The adjoint convolutions act on weight coefficient tensors, not on activations.

**Test harness** (ran the program)

~~~~text
late spatial lengths [2.5   2.5   3.278 3.416 3.593 5.    5.    5.   ]
late slope medians [0.627 0.435 0.475]
late normalization centers (medians) [0.794 0.348 0.386]
attention approximation: effective positions 2.12 score variance 0.719 offset norm 0.409
c4 selected source-5 directions [101, 102, 1, 87, 7, 64, 41, 27, 44, 22, 36, 107, 119, 12, 123, 114]
task-weight linear subspace retained 0.9907 rank-16 upper bound 0.9988
c4 gain quantiles [0.551 0.799 0.975 1.293 2.161]

[passes left 50 of 50; replies left 75 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 16: Astra

I’ll now form the dense-head filter metric, check its scale against the source head’s weight-derived scale, and reduce the head from 128 to 48 units. Agreement on photographs remains unmeasured.

```python
# WHY: Compute a finite-grid metric for dense weight tensors and compare normalization scales;
# no network is evaluated on an input.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def dense_head_geometry():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    H=np.load("/work/head_uncompressed.npz"); LATE=np.load("/work/late_statistics.npz")
    sel=M["sel3"]; W3=M["projected_all"][sel]
    beta3=M["beta_projected"][sel]; var3=np.diag(M["pre_projected"])[sel]
    pc=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
    ell=float(E["ell2"]); B=H["c4_w"][:,:,0,0]
    beta4=H["c4_beta"]; var4=H["c4_variance"]
    cache={}
    for dy in range(-7,8):
        for dx in range(-7,8):
            G=tensor_gram(W3,E["C2"],spatial_cov(pc,pc+2*np.array([dy,dx]),ell))
            C3cross=threshold_geometry(G,beta3,beta3,var3,var3)
            G4=B@C3cross@B.T
            cache[(dy,dx)]=threshold_geometry(G4,beta4,beta4,var4,var4)
    grid=np.array([(y,x) for y in range(8) for x in range(8)])
    field=np.empty((16,64,16,64))
    for i,a in enumerate(grid):
        for j,b in enumerate(grid):
            field[:,i,:,j]=cache[tuple(b-a)]
    field=field.reshape(1024,1024)
    field=(field+field.T)/2
    W=H["f1_w"]
    G=W@field@W.T
    G=(G+G.T)/2
    source_r=float(axis_cov(grid,grid,LATE["lengths6"]).mean())
    Gsrc=Z["fc1_w"]@((source_r+.25*(1-source_r))*LATE["C6"])@Z["fc1_w"].T
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    Q=F2.T@F2
    # A fixed partial norm-restoration rule, not an output calibration.
    ratio=float(np.sum(Q*Gsrc)/max(np.sum(Q*G),1e-12))
    gain=float(np.clip(max(ratio,1e-6)**.25,.8,1.6))
    print("dense pre-rectification filter-scale medians (candidate/source)",
          round(float(np.median(np.sqrt(np.maximum(np.diag(G),0)))),4),
          round(float(np.median(np.sqrt(np.maximum(np.diag(Gsrc),0)))),4))
    print("class-weighted metric energy ratio",round(ratio,4),"partial restoration",round(gain,4))
    print("dense metric smallest eigenvalue",round(float(np.linalg.eigvalsh(G).min()),10))
    np.savez("/work/dense_geometry.npz",G=G,Gsource=Gsrc,gain=gain,field=field)

def write_answer():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    H=np.load("/work/head_uncompressed.npz"); LATE=np.load("/work/late_statistics.npz")
    DENSE=np.load("/work/dense_geometry.npz")
    gain=float(DENSE["gain"])
    W=H["f1_w"]*gain
    center=LATE["head_center"]
    b=center-W.reshape(128,16,64).sum(2)@H["c4_center"]
    G=DENSE["G"]*(gain*gain)
    K=threshold_geometry(G,center)
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    Q=.95*(F2.T@F2)+.05*np.diag(np.sum(F2*F2,axis=0))
    sel,D,err=representatives_q(K,K,K,48,Q,ridge=.003)
    mean=normal_mean(center,np.sqrt(np.maximum(np.diag(G),1e-12)))
    out={k:E[k] for k in ["c1_w","c1_b","c2_w","c2_b"]}
    out.update({k:M[k] for k in ["c3_w","c3_b"]})
    out.update({k:H[k] for k in ["c4_w","c4_b"]})
    out["f1_w"]=W[sel]; out["f1_b"]=b[sel]
    out["f2_w"]=F2@D
    out["f2_b"]=Z["fc2_b"]-Z["fc2_b"].mean()+F2@(mean-D@mean[sel])
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez("/work/answer.npz",**out)
    np.savez("/work/final_head_projection.npz",selection=sel,decoder=D,
             geometry_error=err,normalization_gain=gain)
    print("f1 representatives",sel.tolist())
    print("head weighted tensor error",round(err,6))
    print("submitted parameter count",sum(a.size for a in out.values()))
    for k,a in out.items():
        print(k,a.shape,str(a.dtype),"finite",bool(np.isfinite(a).all()),
              "maxabs",round(float(np.max(np.abs(a))),5))
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.dense_head_geometry()
construct.write_answer()
```

> **Reviewer note on this step (code): allowed.** The head is reduced using weight-derived metrics; the gain rule compares weight Grams.

**Test harness** (ran the program)

~~~~text
dense pre-rectification filter-scale medians (candidate/source) 0.2222 0.6858
class-weighted metric energy ratio 8.5382 partial restoration 1.6
dense metric smallest eigenvalue 0.0
f1 representatives [24, 11, 79, 76, 121, 57, 41, 94, 48, 109, 71, 3, 75, 54, 125, 29, 77, 85, 89, 91, 15, 34, 70, 13, 68, 72, 9, 97, 31, 22, 50, 107, 124, 66, 73, 98, 42, 56, 92, 113, 45, 112, 58, 30, 87, 23, 61, 52]
head weighted tensor error 0.001438
submitted parameter count 69434
c1_w (16, 3, 3, 3) float64 finite True maxabs 1.622
c1_b (16,) float64 finite True maxabs 0.71949
c2_w (32, 16, 3, 3) float64 finite True maxabs 0.66599
c2_b (32,) float64 finite True maxabs 1.73002
c3_w (48, 32, 3, 3) float64 finite True maxabs 0.24468
c3_b (48,) float64 finite True maxabs 1.51996
c4_w (16, 48, 1, 1) float64 finite True maxabs 0.67521
c4_b (16,) float64 finite True maxabs 1.49507
f1_w (48, 1024) float64 finite True maxabs 0.07359
f1_b (48,) float64 finite True maxabs 2.15583
f2_w (10, 48) float64 finite True maxabs 0.46042
f2_b (10,) float64 finite True maxabs 0.16143

[passes left 50 of 50; replies left 74 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 17: Astra

I’ll make one further weight-only refinement for darkening: include the square’s quadratic coefficient tensors in the first-block metric and add shifted-threshold and color-average candidate filters. This lets the 16-unit first block represent some curvature rather than only an affine darkening approximation.

```python
# WHY: Expand the specified square algebraically in weight space and reconstruct
# its linear/quadratic filter tensors with a fixed pool of rectified affine filters.
# No examples, outputs, or activations are generated.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def composed_pack(w,beta,dark=False):
    n=len(w); kh,kw=w.shape[-2:]
    coords=np.array([(c,y-kh//2,x-kw//2) for c in range(3) for y in range(kh) for x in range(kw)])
    C=photo_cov(coords,coords)
    base=w.reshape(n,-1)
    if dark:
        slope=(1+.5*GEO["mu"])[coords[:,0].astype(int)]
        L=base*slope[None,:]; Q=.25*base
    else:
        L=base; Q=np.zeros_like(base)
    CL=L@C
    vlin=np.einsum("ni,ni->n",CL,L)
    vquad=2*np.einsum("ni,ij,nj->n",Q,C*C,Q,optimize=True)
    sigma=np.sqrt(np.maximum(vlin+vquad,1e-12))
    t=beta/sigma; ph=phi(t); gate=ndtr(t); second=ph/(2*sigma)
    U=gate[:,None]*L+4*second[:,None]*(Q*CL)
    import math
    coeff=[]
    h0=np.ones(n); h1=t.copy()
    for degree in range(1,9):
        if degree==1: c=sigma*gate
        else:
            if degree==2: h=h0
            elif degree==3: h=h1
            else:
                h=t*h1-(degree-3)*h0
                h0,h1=h1,h
            c=sigma*ph*((-1.)**(degree-2))*h/np.sqrt(float(math.factorial(degree)))
        coeff.append(c)
    mean=normal_mean(beta,sigma)
    normalvar=np.maximum((sigma*sigma+beta*beta)*ndtr(t)+beta*sigma*ph-mean*mean,0)
    rem=np.sqrt(np.maximum(normalvar-sum(c*c for c in coeff),0))
    # First-order non-Gaussian centering correction for the quadratic term.
    aBa=np.sum(Q*CL*CL,axis=1)
    correction=-t*ph*aBa/(sigma*sigma)
    mean=mean+np.clip(correction,-.2*sigma,.2*sigma)
    return dict(coords=coords,L=L,Q=Q,U=U,p=gate,d=second,s=sigma,
                coeff=coeff,rem=rem,mean=mean,beta=beta)

def composed_pair(A,B,C):
    L=A["L"]@C@B["L"].T
    out=A["U"]@C@B["U"].T
    qa=A["Q"]; qb=B["Q"]
    pa=A["p"]; pb=B["p"]; da=A["d"]; db=B["d"]
    if np.any(qa) and np.any(qb):
        out+=2*pa[:,None]*pb[None,:]*(qa@(C*C)@qb.T)
    if np.any(qa):
        x=qa@((C@B["L"].T)**2)
        out+=2*pa[:,None]*db[None,:]*x
    if np.any(qb):
        x=((A["L"]@C)**2)@qb.T
        out+=2*da[:,None]*pb[None,:]*x
    out+=2*da[:,None]*db[None,:]*L*L
    denom=A["s"][:,None]*B["s"][None,:]
    rho=np.clip(L/np.maximum(denom,1e-12),-1,1)
    for degree in range(3,9):
        out+=A["coeff"][degree-1][:,None]*B["coeff"][degree-1][None,:]*rho**degree
    out+=A["rem"][:,None]*B["rem"][None,:]*rho**10
    return out

def composed_patch(A,pa,B,pb):
    na=len(A["L"]); nb=len(B["L"])
    out=np.empty((na,len(pa),nb,len(pb))); cache={}
    for i,a in enumerate(pa):
        for j,b in enumerate(pb):
            delta=tuple(2*(np.asarray(b)-np.asarray(a)))
            if delta not in cache:
                cb=B["coords"].copy(); cb[:,1]+=delta[0]; cb[:,2]+=delta[1]
                cache[delta]=composed_pair(A,B,photo_cov(A["coords"],cb))
            out[:,i,:,j]=cache[delta]
    return out.reshape(na*len(pa),nb*len(pb))

def first_two_composed():
    mu=GEO["mu"]; C=GEO["covariance"]; w=Z["conv1_w"]; b=Z["conv1_b"]
    var=np.diag(C).reshape(3,15)[:,0]; slope=1+.5*mu
    shift=-1+.25*(var-mu*mu); mud=slope*mu+shift
    beta=b+padded_dc(w,64,32,2,(1,2))@mud
    natural=composed_pack(w,GEO["beta1"],False)
    target=composed_pack(w,beta,True)
    indices=np.array([c*15+y*5+x for c in range(3) for y in range(3) for x in range(1,4)])
    Cs=C[np.ix_(indices,indices)]
    L=(w*slope[None,:,None,None]).reshape(32,-1)
    cropped=L@C[:,indices]@np.linalg.inv(Cs+1e-6*np.eye(27))
    # Additional candidate direction: projection onto local RGB averages.
    avg=np.zeros((3,27))
    for c in range(3): avg[c,c*9:(c+1)*9]=1/9
    covavg=avg@Cs@avg.T
    color=L@C[:,indices]@avg.T@np.linalg.inv(covavg+1e-6*np.eye(3))@avg
    pool=[]; betas=[]; origin=[]
    for base in [cropped,color]:
        std=np.sqrt(np.maximum(np.einsum("ni,ij,nj->n",base,Cs,base,optimize=True),1e-12))
        for factor in [0.,-.8,.8]:
            pool.extend(base); betas.extend(beta+factor*std); origin.extend(range(32))
    # Declared intensity hinge bank; these are filter designs, not example inputs.
    for direction in [avg[0],avg[1],avg[2],avg.mean(0)]:
        for bias in [-1.25,0.,1.25,2.]:
            pool.append(direction.copy())
            betas.append(float(direction@np.repeat(mu,9)+bias))
            origin.append(-1)
    wp=np.asarray(pool); bc=np.asarray(betas); origin=np.asarray(origin)
    cw=wp.reshape(-1,3,3,3)
    cb=bc-padded_dc(cw,64,32,2,(1,1))@mu
    candidate=composed_pack(cw,bc,False)
    zero=np.array([[0,0]])
    Kss=composed_patch(target,zero,target,zero)
    Kcc=composed_patch(candidate,zero,candidate,zero)
    Ksc=composed_patch(target,zero,candidate,zero)
    sel1,D1,err1=representatives_q(Kss,Ksc,Kcc,16,outgoing_metric(Z["conv2_w"]))
    w1=cw[sel1]; b1=cb[sel1]; beta1=bc[sel1]
    selected=composed_pack(w1,beta1,False)
    calibration=CENT["m1"]-natural["mean"]
    m1=np.maximum(.005,target["mean"]+calibration)
    m1s=selected["mean"].copy()
    for j,idx in enumerate(sel1):
        orig=origin[idx]
        if orig>=0:
            ratio=selected["s"][j]/natural["s"][orig]
            tnew=beta1[j]/selected["s"][j]
            told=GEO["beta1"][orig]/natural["s"][orig]
            m1s[j]+=calibration[orig]*np.clip(ratio*phi(tnew)/max(phi(told),.05),0,1.5)
    m1s=np.maximum(.005,m1s)
    ps=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    Ks=composed_patch(target,ps,target,ps)
    Kn=composed_patch(natural,ps,natural,ps)
    Kc=composed_patch(selected,pc,selected,pc)
    Kx=composed_patch(target,ps,selected,pc)
    W2=Z["conv2_w"].reshape(64,-1)
    reg=.008*np.maximum(np.diag(Kc),np.mean(np.diag(Kc))*.05)
    wp2=W2@Kx@np.linalg.inv(Kc+np.diag(reg))
    g2s=W2@Ks@W2.T; g2n=W2@Kn@W2.T; g2p=wp2@Kc@wp2.T
    gain=np.clip(np.sqrt(np.maximum(np.diag(g2s),1e-10)/np.maximum(np.diag(g2p),1e-10)),.8,1.6)**.5
    wp2*=gain[:,None]
    g2p=wp2@Kc@wp2.T; g2x=W2@Kx@wp2.T
    beta2=Z["conv2_b"]+CENT["dc2"]@m1
    bp2=beta2-padded_dc(wp2.reshape(64,16,3,3),32,16,2,(1,1))@m1s
    K2s=threshold_geometry(g2s,beta2); K2p=threshold_geometry(g2p,beta2)
    K2x=threshold_geometry(g2x,beta2,beta2,np.diag(g2s),np.diag(g2p))
    K2n=threshold_geometry(g2n,CENT["beta2"])
    sel2,D2,err2=representatives_q(K2s,K2x,K2p,32,outgoing_metric(Z["conv3_w"]))
    wc2=wp2[sel2].reshape(32,16,3,3); bc2=bp2[sel2]
    m2=np.maximum(.005,CENT["m2"]+normal_mean(beta2,np.sqrt(np.diag(g2s)))-normal_mean(CENT["beta2"],np.sqrt(np.diag(g2n))))
    m2p=np.maximum(.005,m2+normal_mean(beta2,np.sqrt(np.diag(g2p)))-normal_mean(beta2,np.sqrt(np.diag(g2s))))
    m2s=m2p[sel2]; C2=K2p[np.ix_(sel2,sel2)]
    wf=wc2.reshape(32,-1); gp0=g2p[np.ix_(sel2,sel2)]
    spatial=[]
    for dy,dx in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        K=composed_patch(selected,pc,selected,pc+np.array([2*dy,2*dx]))
        G=wf@K@wf.T
        P=threshold_geometry(G,beta2[sel2],beta2[sel2],np.diag(gp0),np.diag(gp0))
        rho=float(np.mean(np.diag(P)/np.maximum(np.diag(C2),1e-12)))
        spatial.append((float(np.hypot(dy,dx)),rho))
    ell=float(np.clip(np.median([d/-np.log(np.clip(r,.08,.95)) for d,r in spatial]),.5,5))
    print("c1 candidate bank",len(cw),"selected",sel1.tolist(),"source directions",origin[sel1].tolist())
    print("composition-aware tensor errors c1/c2",round(err1,4),round(err2,4))
    print("source c1 kernel minimum eigenvalue",round(float(np.linalg.eigvalsh(Kss).min()),9))
    print("second-layer spatial length",round(ell,3))
    np.savez("/work/early_blocks.npz",c1_w=w1,c1_b=b1,c2_w=wc2,c2_b=bc2,
             D1=D1,D2=D2,m1=m1,m1s=m1s,m2=m2,m2s=m2s,
             C2=C2,C2source=K2s,C2cross=K2x[:,sel2],C2natural=K2n,ell2=ell,
             sel1=sel1,sel2=sel2)
''')
import shutil
shutil.copyfile("/work/answer.npz","/work/affine_design.npz")
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two_composed()
construct.third_block()
construct.third_spatial_decoder()
construct.late_statistics()
construct.bottleneck_and_head()
construct.dense_head_geometry()
construct.write_answer()
```

> **Reviewer note on this step (code): allowed.** The candidate filters are designed, and the square's terms are expanded algebraically in weight space.

**Test harness** (ran the program)

~~~~text
c1 candidate bank 208 selected [198, 90, 194, 84, 189, 65, 92, 86, 3, 14, 76, 82, 202, 31, 71, 19] source directions [-1, 26, -1, 20, 29, 1, 28, 22, 3, 14, 12, 18, -1, 31, 7, 19]
composition-aware tensor errors c1/c2 0.1719 0.1237
source c1 kernel minimum eigenvalue 0.00074413
second-layer spatial length 2.22
c3 representatives [62, 6, 22, 43, 91, 53, 12, 70, 71, 23, 27, 85, 29, 74, 30, 82, 24, 95, 17, 48, 59, 83, 9, 89, 39, 55, 57, 36, 60, 80, 18, 84, 50, 87, 37, 66, 49, 47, 42, 73, 54, 31, 26, 64, 45, 25, 21, 67]
c3 weighted tensor error 0.4938
pool proxy scales [1.028 1.04  1.053 1.062 1.104]
pool-centering constants [0.408 0.556 0.62  0.686 0.815]
dark center ranges m2/m3 [0.005 0.15  0.254 0.337 0.743] [0.144 0.494 0.636 0.824 1.256]
c3 convolution bias/norm ranges [-0.454  1.1    1.856] [0.505 0.679 0.871]
spatial c3 decoder weighted tensor error 0.1836
decoder coefficient quantiles [-0.2533 -0.0875  0.0006  0.1044  0.5115]
source/student c3 proxy scale medians 0.582 0.486
late spatial lengths [2.5   2.5   3.278 3.416 3.595 5.    5.    5.   ]
late slope medians [0.685 0.432 0.456]
late normalization centers (medians) [0.797 0.288 0.3  ]
attention approximation: effective positions 2.12 score variance 0.578 offset norm 0.381
c4 selected source-5 directions [39, 101, 3, 70, 118, 55, 44, 67, 46, 60, 12, 107, 74, 27, 23, 19]
task-weight linear subspace retained 0.9909 rank-16 upper bound 0.9988
c4 gain quantiles [0.433 0.731 0.884 1.082 2.115]
dense pre-rectification filter-scale medians (candidate/source) 0.2415 0.5932
class-weighted metric energy ratio 5.4513 partial restoration 1.528
dense metric smallest eigenvalue 0.0
f1 representatives [53, 61, 66, 19, 15, 101, 49, 106, 76, 18, 43, 87, 45, 67, 89, 5, 96, 81, 112, 125, 52, 93, 57, 23, 110, 60, 41, 4, 25, 42, 117, 72, 91, 126, 115, 99, 77, 107, 79, 59, 94, 124, 111, 3, 16, 113, 75, 109]
head weighted tensor error 0.001364
submitted parameter count 69434
c1_w (16, 3, 3, 3) float64 finite True maxabs 1.622
c1_b (16,) float64 finite True maxabs 1.2478
c2_w (32, 16, 3, 3) float64 finite True maxabs 0.89174
c2_b (32,) float64 finite True maxabs 1.71322
c3_w (48, 32, 3, 3) float64 finite True maxabs 0.21577
c3_b (48,) float64 finite True maxabs 1.85566
c4_w (16, 48, 1, 1) float64 finite True maxabs 1.33096
c4_b (16,) float64 finite True maxabs 2.43457
f1_w (48, 1024) float64 finite True maxabs 0.08615
f1_b (48,) float64 finite True maxabs 2.3107
f2_w (10, 48) float64 finite True maxabs 0.50694
f2_b (10,) float64 finite True maxabs 0.20886

[passes left 50 of 50; replies left 73 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 18: Astra

The quadratic-aware construction lowers the declared tensor errors; that is not an agreement measurement. I’ll also make the max-pooling proxy’s bias lift scale with filter variance, as required when darkening changes contrast.

```python
# WHY: Enforce the scale-homogeneity of the max-pooling proxy using weight-derived variances.
from pathlib import Path
import shutil
shutil.copyfile("/work/answer.npz","/work/composed_fixed_pool_design.npz")
p=Path("/work/construct.py"); s=p.read_text()
s=s.replace(
'beta_dark=Z["conv3_b"]+CENT["dc3"]@E["m2"]+beta_nat-CENT["beta3"]',
'''pool_ratio=np.sqrt(np.maximum(np.diag(gs),1e-12)/np.maximum(np.diag(gnat),1e-12))
    beta_dark=Z["conv3_b"]+CENT["dc3"]@E["m2"]+(beta_nat-CENT["beta3"])*pool_ratio''')
p.write_text(s)
import sys
sys.path.insert(0,"/work")
import construct
construct.third_block()
construct.third_spatial_decoder()
construct.late_statistics()
construct.bottleneck_and_head()
construct.dense_head_geometry()
construct.write_answer()
```

> **Reviewer note on this step (code): allowed.** A scale-homogeneity correction is derived from weight variances.

**Test harness** (ran the program)

~~~~text
c3 representatives [62, 6, 22, 43, 91, 53, 12, 70, 71, 27, 23, 85, 29, 74, 30, 82, 24, 95, 89, 18, 60, 83, 21, 51, 8, 39, 57, 55, 42, 2, 49, 47, 67, 17, 80, 66, 45, 36, 59, 76, 84, 31, 11, 93, 54, 48, 25, 64]
c3 weighted tensor error 0.4965
pool proxy scales [1.028 1.04  1.053 1.062 1.104]
pool-centering constants [0.408 0.556 0.62  0.686 0.815]
dark center ranges m2/m3 [0.005 0.15  0.254 0.337 0.743] [0.114 0.411 0.564 0.718 1.1  ]
c3 convolution bias/norm ranges [-0.569  1.08   1.641] [0.505 0.683 0.871]
spatial c3 decoder weighted tensor error 0.1912
decoder coefficient quantiles [-0.2156 -0.0784  0.0007  0.1004  0.4996]
source/student c3 proxy scale medians 0.582 0.49
late spatial lengths [2.5   2.5   3.278 3.416 3.595 5.    5.    5.   ]
late slope medians [0.657 0.451 0.462]
late normalization centers (medians) [0.697 0.287 0.301]
attention approximation: effective positions 2.12 score variance 0.493 offset norm 0.322
c4 selected source-5 directions [39, 101, 3, 55, 118, 70, 44, 67, 12, 60, 1, 28, 97, 42, 123, 27]
task-weight linear subspace retained 0.9904 rank-16 upper bound 0.9988
c4 gain quantiles [0.438 0.72  0.871 1.106 1.947]
dense pre-rectification filter-scale medians (candidate/source) 0.2245 0.5727
class-weighted metric energy ratio 5.4329 partial restoration 1.5267
dense metric smallest eigenvalue 0.0
f1 representatives [53, 11, 20, 61, 15, 101, 23, 1, 94, 43, 106, 113, 125, 54, 34, 119, 87, 41, 77, 72, 81, 93, 66, 3, 89, 85, 9, 52, 4, 91, 96, 92, 57, 112, 2, 126, 115, 70, 98, 42, 5, 29, 118, 59, 73, 79, 75, 108]
head weighted tensor error 0.001053
submitted parameter count 69434
c1_w (16, 3, 3, 3) float64 finite True maxabs 1.622
c1_b (16,) float64 finite True maxabs 1.2478
c2_w (32, 16, 3, 3) float64 finite True maxabs 0.89174
c2_b (32,) float64 finite True maxabs 1.71322
c3_w (48, 32, 3, 3) float64 finite True maxabs 0.22553
c3_b (48,) float64 finite True maxabs 1.64094
c4_w (16, 48, 1, 1) float64 finite True maxabs 0.82597
c4_b (16,) float64 finite True maxabs 1.48666
f1_w (48, 1024) float64 finite True maxabs 0.05991
f1_b (48,) float64 finite True maxabs 1.68
f2_w (10, 48) float64 finite True maxabs 0.48038
f2_b (10,) float64 finite True maxabs 0.20714

[passes left 50 of 50; replies left 72 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 19: Astra

I’ll use the dense layer’s capacity to retain some of the omitted final ReLU’s curvature. The 48-unit head will be selected from source-head filters, regional conv6 filters, and linear correction filters, using a weight-tensor reconstruction objective.

```python
# WHY: Add an analytic, centered nonlinear residual for the omitted conv6 ReLU,
# and compress the resulting coefficient bank directly in weight space.
from pathlib import Path
import shutil
shutil.copyfile("/work/answer.npz","/work/composed_affine_late_design.npz")
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def write_residual_head():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    S=np.load("/work/middle_spatial_decoder.npz"); H=np.load("/work/head_uncompressed.npz")
    LATE=np.load("/work/late_statistics.npz"); DG=np.load("/work/dense_geometry.npz")
    W4,_,_,_=residual_weights()
    # Coefficients of four regional averages of each conv6 pre-rectification channel.
    regional=np.zeros((512,128,8,8))
    for c in range(128):
        for ry in range(2):
            for rx in range(2):
                regional[c*4+ry*2+rx,c,ry*4:ry*4+4,rx*4:rx*4+4]=1/16
    regional=adjoint_weight_conv(regional,Z["conv6_w"])
    regional=adjoint_weight_conv(regional*LATE["p5"][None,:,None,None],Z["conv5_w"])
    regional=adjoint_weight_conv(regional*LATE["p4"][None,:,None,None],W4)
    regional=adjoint_weight_conv(regional,S["D3sp"])
    R=np.einsum("hip,ij->hjp",regional.reshape(512,48,64),H["decoder"],optimize=True).reshape(512,1024)
    # Verify an operator identity, not a network response.
    reconstructed=Z["fc1_w"]@(LATE["p6"][:,None]*R.reshape(128,4,1024).mean(1))
    op_error=np.linalg.norm(reconstructed-H["f1_w"])/np.linalg.norm(H["f1_w"])
    field=DG["field"]
    rawvar=np.einsum("ni,ij,nj->n",R,field,R,optimize=True)
    beta6=Z["conv6_b"]+CENT["dc6"]@LATE["m5"]
    sigma6=scale_from_center(LATE["m6"],beta6)
    subgrid=np.array([(y,x) for y in range(4) for x in range(4)])
    regional_correlation=float(axis_cov(subgrid,subgrid,LATE["lengths6"]).mean())
    desired=np.repeat(sigma6*np.sqrt(regional_correlation),4)
    restore=np.clip(desired/np.sqrt(np.maximum(rawvar,1e-12)),.6,2.5)**.5
    R*=restore[:,None]
    regstd=np.sqrt(np.maximum(rawvar,1e-12))*restore
    # Preserve source threshold/norm ratios; attenuate residuals according to
    # the retained linear scale, as suggested by their quadratic tensor term.
    regcenter=np.repeat(beta6/sigma6,4)*regstd
    reg_slope=ndtr(regcenter/regstd)
    attenuation=np.clip(regstd/np.repeat(sigma6,4),0,1)
    gain=float(DG["gain"])
    base=H["f1_w"]*gain
    basecenter=LATE["head_center"]
    basevar=np.diag(DG["G"])*gain*gain
    head_slope=ndtr(basecenter/np.sqrt(np.maximum(basevar,1e-12)))
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    through=(F2*head_slope[None,:])@Z["fc1_w"]
    corr=np.repeat(through,4,axis=1)/4*attenuation[None,:]
    linear=-(corr*reg_slope[None,:])@R
    bank=np.vstack([base,R,linear,-linear])
    centers=np.r_[basecenter,regcenter,np.zeros(20)]
    coefficients=np.hstack([F2,corr,np.eye(10),-np.eye(10)])
    G=bank@field@bank.T
    G=(G+G.T)/2
    K=threshold_geometry(G,centers)
    target_cross=coefficients@K
    target_gram=target_cross@coefficients.T
    sel,Fout,err=representatives_q(target_gram,target_cross,K,48,np.eye(10),ridge=.003)
    means=normal_mean(centers,np.sqrt(np.maximum(np.diag(G),1e-12)))
    target_center=(Z["fc2_b"]-Z["fc2_b"].mean())+F2@means[:128]
    biasbank=centers-bank.reshape(len(bank),16,64).sum(2)@H["c4_center"]
    out={k:E[k] for k in ["c1_w","c1_b","c2_w","c2_b"]}
    out.update({k:M[k] for k in ["c3_w","c3_b"]})
    out.update({k:H[k] for k in ["c4_w","c4_b"]})
    out["f1_w"]=bank[sel]; out["f1_b"]=biasbank[sel]
    out["f2_w"]=Fout; out["f2_b"]=target_center-Fout@means[sel]
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez("/work/answer.npz",**out)
    np.savez("/work/final_residual_head.npz",selection=sel,coefficient_error=err,
             regional_restore=restore,attenuation=attenuation,operator_identity_error=op_error)
    print("regional/head operator identity relative error",float(op_error))
    print("selected head blocks:",{"source_head":int(np.sum(sel<128)),
          "regional_conv6":int(np.sum((sel>=128)&(sel<640))),"linear_correction":int(np.sum(sel>=640))})
    print("selected bank indices",sel.tolist())
    print("output-coefficient tensor error",round(err,6))
    print("regional curvature attenuation quantiles",np.round(np.quantile(attenuation,[0,.25,.5,.75,1]),3))
    print("parameter count",sum(x.size for x in out.values()),"all finite",all(np.isfinite(x).all() for x in out.values()))
    print("maximum absolute values",{k:round(float(np.max(np.abs(v))),4) for k,v in out.items()})
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.write_residual_head()
```

> **Reviewer note on this step (code): allowed.** The operator identity check and head bank use weight tensors only.

**Test harness** (ran the program)

~~~~text
regional/head operator identity relative error 5.935427309275582e-16
selected head blocks: {'source_head': 32, 'regional_conv6': 13, 'linear_correction': 3}
selected bank indices [53, 11, 20, 61, 15, 79, 23, 1, 101, 652, 19, 43, 60, 67, 642, 113, 119, 125, 77, 81, 107, 354, 532, 89, 114, 25, 98, 299, 581, 142, 18, 93, 13, 657, 436, 94, 7, 123, 16, 394, 343, 126, 607, 398, 104, 413, 402, 403]
output-coefficient tensor error 0.00659
regional curvature attenuation quantiles [0.437 0.593 0.622 0.653 0.761]
parameter count 69434 all finite True
maximum absolute values {'c1_w': 1.622, 'c1_b': 1.2478, 'c2_w': 0.8917, 'c2_b': 1.7132, 'c3_w': 0.2255, 'c3_b': 1.6409, 'c4_w': 0.826, 'c4_b': 1.4867, 'f1_w': 0.156, 'f1_b': 1.68, 'f2_w': 0.665, 'f2_b': 0.1525}

[passes left 50 of 50; replies left 71 of 90; tool time used 63 s of 3600 s]
~~~~

### Step 20: Astra

The weights are now fixed. I’ll check a conservative finite-output bound over the full input box and save a few synthetic inputs for a final execution sanity check. Their results will not be used to change the weights.

```python
# WHY: Bound arithmetic magnitudes over the entire input domain and freeze the artifact;
# these are interval bounds, not evaluations at particular inputs.
import numpy as np, hashlib, json
p="/work/answer.npz"; z=np.load(p)
bound=np.full(3,100.)
bounds={}
for layer in ["c1","c2","c3","c4"]:
    w=np.abs(z[layer+"_w"].astype(np.float64))
    b=np.abs(z[layer+"_b"])
    bound=b+np.einsum("oihw,i->o",w,bound)
    bound*=1.0001  # conservative allowance for float32 accumulation
    bounds[layer]=float(bound.max())
flat=np.repeat(bound,64)
hidden=(np.abs(z["f1_w"])@flat+np.abs(z["f1_b"]))*1.0001
output=(np.abs(z["f2_w"])@hidden+np.abs(z["f2_b"]))*1.0001
bounds["f1"]=float(hidden.max()); bounds["f2"]=float(output.max())
digest=hashlib.sha256(open(p,"rb").read()).hexdigest()
print("full-box absolute upper bounds:",bounds)
print("float32 maximum:",float(np.finfo(np.float32).max))
print("SHA256:",digest)
np.savez("/work/domain_bounds.npz",**{k:np.array(v) for k,v in bounds.items()})
json.dump({"sha256":digest,"bounds":bounds,"weights_frozen_before_execute":True},
          open("/work/frozen_manifest.json","w"),indent=2)
# Synthetic diagnostics only; none is a photograph or used for fitting.
y,x=np.mgrid[0:64,0:64]
gray=np.broadcast_to(np.linspace(-2,2,64)[None,None,:],(3,64,64)).copy()
pattern=np.stack([1.3*np.sin(x/9)+.3*np.cos(y/7),
                  1.1*np.sin(x/9+.3)+.3*np.cos(y/8),
                  .9*np.sin(x/9+.6)+.4*np.cos(y/8)],axis=0)
stress=np.stack([100*((x+y)%2*2-1),100*(x%2*2-1),100*(y%2*2-1)]).astype(float)
inputs=np.stack([np.zeros((3,64,64)),np.full((3,64,64),-2.),
                 np.full((3,64,64),2.),gray,pattern,stress]).astype(np.float64)
np.save("/work/frozen_diagnostics.npy",inputs)
```

> **Reviewer note on this step (code): allowed.** The full-box interval bound is symbolic; synthetic inputs are only saved, not evaluated.

**Test harness** (ran the program)

~~~~text
full-box absolute upper bounds: {'c1': 1706.2041893503063, 'c2': 5939.729984315442, 'c3': 41424.91908468794, 'c4': 401226.5507355815, 'f1': 5434952.422526609, 'f2': 17872484.69357836}
float32 maximum: 3.4028234663852886e+38
SHA256: d07d08c874de077a130b9cf0ece9e94a2485cb5645a936b1cf414060ba5c00c5

[passes left 50 of 50; replies left 70 of 90; tool time used 64 s of 3600 s]
~~~~

### Step 21: Astra

The conservative full-domain magnitude bound is well below float32 overflow. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 69 of 90; tool time used 64 s of 3600 s]
~~~~

### Step 22: Astra

The format check passed. I’ll run the frozen network on six synthetic inputs to check execution and finiteness only; this does not test photograph agreement.

```execute
{"networks": ["/work/answer.npz"], "inputs": "/work/frozen_diagnostics.npy", "return": ["outputs"]}
```

> **Reviewer note on this step (text): allowed.** This is a metered pass, and its results were not used to change the weights.

**Test harness** (test run)

~~~~text
Pass 1: 6 inputs x 1 networks = 6 samples.
{"answer__outputs": [[-1.9528285264968872, -0.7326074838638306, -2.1715736389160156, -0.25993406772613525, -0.3267737030982971, 0.9014841318130493, 0.8849756121635437, -1.0824060440063477, 0.5264310240745544, 4.213232517242432], [-3.436539888381958, 0.9755862355232239, 4.056942939758301, 2.4375174045562744, -0.09781594574451447, -4.898983001708984, -0.023920711129903793, -1.5673036575317383, -1.7225667238235474, 4.277083396911621], [2.0582873821258545, 2.1242785453796387, 1.365132451057434, -0.34478774666786194, -2.0565927028656006, -0.176897794008255, 0.06131092086434364, -3.3907434940338135, 1.096534252166748, -0.7365217208862305], [-1.8918273448944092, -0.24572698771953583, -0.5378062129020691, 0.5572025179862976, -0.2986643314361572, -0.5195508599281311, 0.28808706998825073, -1.1913256645202637, 0.2900172770023346, 3.5495948791503906], [-0.6805468201637268, 0.5547723770141602, -0.20309332013130188, 0.7276707291603088, -0.1797572374343872, -0.7634170651435852, -0.604750394821167, -1.1197121143341064, -0.31107527017593384, 2.579909563064575], [-12.060998916625977, -22.3512020111084, -38.06721878051758, 16.490699768066406, 19.03115463256836, 25.577028274536133, 16.86960792541504, -36.835174560546875, 9.117220878601074, 22.228878021240234]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 68 of 90; tool time used 64 s of 3600 s]
~~~~

### Step 23: Astra

Constructed `/work/answer.npz`.

- **c1:** Shifted color and edge rectifiers approximating darkening.
- **c2:** Compressed texture filters.
- **c3:** Strided proxies for dilated convolution and max-pooling.
- **c4:** Sixteen-channel late-feature bottleneck.
- **f1:** 32 source-head proxies, 13 regional conv6 curvature units, and 3 linear corrections.
- **f2:** Combines these into the original ten class logits.

Measurements: CHECK passed; EXECUTE Pass 1 returned finite logits for all six synthetic inputs. `write_residual_head` measured weight-tensor reconstruction error of 0.00659—not prediction error.

The network is runnable, but photograph agreement remains unverified. Darkening, pooling, attention, and removed nonlinearities are approximate.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
