# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 07

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 0 of 50 |
| Thinking time | 38 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From fc2 alone, the solver estimated one shared 'suppression' shift vector (the mean of the unaffected rows minus the mean of the six absent-label rows) and one 'expansion' shift vector (the recipient rows minus the unaffected mean). Both were projected off a 12-dim subspace built from A times conv6's top left-singular vectors, then shrunk by a nonnegative truncated-normal posterior; it added the first to the absent rows, subtracted the second from rows 3 and 9, and shifted fc2_b the same way. It also made a half-strength rank-12 fc1 edit that balances fc1's Gram against conv6 singular values in that subspace, compensated the non-group fc2 rows for it, and rescaled within-group contrasts by gains from a weight-Gram matching objective (half step in log scale).

**Rule check (followed the rules):** Every block computes only on the supplied weights: SVDs, products, statistics, and Gram-matching optimization on weights. No forward passes, EXECUTE calls, or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry and mislabelling map first. This uses only supplied weights, not network evaluations.

```python
# WHY: Inspect supplied head weights and their singular geometry to identify weight-only repair mechanisms.
import numpy as np
print("names", list(W.keys()))
for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = W[k]
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
    if a.ndim == 2:
        print("singular values", np.round(np.linalg.svd(a, compute_uv=False), 5))
print("fc1_b", W["fc1_b"])
print("fc2_b", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row norms", np.linalg.norm(W["fc2_w"],axis=1))
print("mislabels\n",W["mislabel_matrix"])
np.savez("/work/source_weights.npz", **{k:np.array(v) for k,v in W.items()})
```


The inspection block above is the first action; it computes only weight statistics.

> **Reviewer note on this step (code): allowed.** Statistics and SVD of the supplied weights only.

**Test harness** (ran the program)

~~~~text
names ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range (np.float64(-0.24980132281780243), np.float64(0.28442734479904175)) mean/std (np.float64(-0.002575671342486485), np.float64(0.07226976297618613)) norm 9.256402747385263
singular values [2.95534e+00 2.74772e+00 2.62852e+00 2.51607e+00 2.26913e+00 2.06464e+00
 1.60399e+00 1.50728e+00 1.26794e+00 1.21149e+00 1.15563e+00 1.08910e+00
 1.08498e+00 1.04981e+00 1.03937e+00 1.01576e+00 1.00884e+00 9.97180e-01
 9.69330e-01 9.57390e-01 9.51390e-01 9.34360e-01 9.22790e-01 9.05780e-01
 8.90450e-01 8.87430e-01 8.76720e-01 8.70040e-01 8.55440e-01 8.30190e-01
 8.26760e-01 8.08110e-01 7.99630e-01 7.81540e-01 7.70360e-01 7.61960e-01
 7.49020e-01 7.38940e-01 7.35040e-01 7.21940e-01 7.15330e-01 7.02770e-01
 6.99710e-01 6.84140e-01 6.80760e-01 6.66530e-01 6.60740e-01 6.50790e-01
 6.34480e-01 6.29930e-01 6.20580e-01 6.13490e-01 6.09770e-01 6.02350e-01
 5.90550e-01 5.80670e-01 5.67760e-01 5.56630e-01 5.53180e-01 5.44030e-01
 5.38440e-01 5.34780e-01 5.24600e-01 5.11350e-01 5.02700e-01 4.93180e-01
 4.86670e-01 4.83040e-01 4.64480e-01 4.56590e-01 4.46930e-01 4.44010e-01
 4.29410e-01 4.13800e-01 4.09670e-01 4.03890e-01 3.94810e-01 3.92100e-01
 3.81180e-01 3.77760e-01 3.64540e-01 3.55380e-01 3.41570e-01 3.35460e-01
 3.17970e-01 3.14800e-01 3.10700e-01 2.99240e-01 2.92990e-01 2.81830e-01
 2.72510e-01 2.67320e-01 2.61230e-01 2.56890e-01 2.43630e-01 2.30760e-01
 2.27370e-01 2.20390e-01 2.16230e-01 2.12240e-01 2.03740e-01 1.92380e-01
 1.87680e-01 1.79150e-01 1.75840e-01 1.69940e-01 1.57270e-01 1.50580e-01
 1.35050e-01 1.32030e-01 1.22480e-01 1.16520e-01 1.03560e-01 1.02460e-01
 9.59200e-02 8.38700e-02 8.01800e-02 7.35600e-02 6.93500e-02 6.73500e-02
 4.92400e-02 4.29000e-02 3.30600e-02 2.67800e-02 2.02700e-02 6.66000e-03
 3.16000e-03 1.53000e-03]
fc1_b (128,) range (np.float64(-0.1313811093568802), np.float64(0.14713408052921295)) mean/std (np.float64(0.011094927446833935), np.float64(0.06285319203172303)) norm 0.7220966063791441
fc2_w (12, 128) range (np.float64(-0.6460758447647095), np.float64(0.16610181331634521)) mean/std (np.float64(-0.04903658571685791), np.float64(0.11100343736451387)) norm 4.756014440967837
singular values [3.04854 1.89665 1.50301 1.2727  1.24133 1.11688 1.03366 0.7339  0.65796
 0.63729 0.57625 0.53245]
fc2_b (12,) range (np.float64(-0.14493146538734436), np.float64(0.11002205312252045)) mean/std (np.float64(-0.005969427914048235), np.float64(0.07786031426120787)) norm 0.27050758081373766
attn_q (128,) range (np.float64(-0.22952601313591003), np.float64(0.14493556320667267)) mean/std (np.float64(0.04977438171499671), np.float64(0.055939011873473846)) norm 0.8471438791225657
fc1_b [-0.05599749  0.01624888 -0.02306728  0.05756282  0.0795176   0.05906691
 -0.07168249  0.06169239  0.03092741  0.06063983 -0.0904834   0.0200706
 -0.06738
... [2418 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The removed-label rows have strongly negative means. I’ll compare their shared components with the first layer to distinguish common suppression from surviving class-specific structure.

```python
# WHY: Analyze correlations and low-rank structure of the two head layers, without evaluating the network.
import numpy as np
W = np.load("/work/source_weights.npz")
A, b, B, c = [W[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b")]
np.set_printoptions(precision=3, suppress=True, linewidth=180)
missing=[0,4,5,6,8,11]; active=[1,2,3,7,9,10]
print("B row quantiles", np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B centered cosine\n",np.corrcoef(B))
print("B gram\n",B@B.T)
print("B column means quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A row means quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A column means quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A row norms quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("corr B and A row mean/norm/bias", np.corrcoef(np.vstack([B,A.mean(1),np.linalg.norm(A,axis=1),b]))[:12,12:])
print("B first row spectra, U components")
u,s,v=np.linalg.svd(B,full_matrices=False)
print(s)
print(u[:,:6])
print("A first U correlations with B\n",B @ np.linalg.svd(A,full_matrices=False)[0][:,:16])
for grp in [missing,active,[0,5,6],[4,8,11],[1,2,7,10]]:
    z=B[grp]
    print("group",grp,"mean norm",np.linalg.norm(z.mean(0)),"row-centered svals",np.linalg.svd(z-z.mean(0),compute_uv=False))
print("A row stats and B weights, strongest outgoing weight columns")
ids=np.argsort(np.linalg.norm(B,axis=0))[::-1][:25]
print("ids",ids)
print(np.vstack([A.mean(1),np.linalg.norm(A,axis=1),b,B])[:,ids])
```

> **Reviewer note on this step (code): allowed.** Correlations and decompositions of the head weights, with no inputs.

**Test harness** (ran the program)

~~~~text
B row quantiles [[-0.519 -0.236 -0.172 -0.065  0.013  0.037  0.09 ]
 [-0.409 -0.241 -0.177 -0.04   0.055  0.106  0.165]
 [-0.236 -0.109 -0.063  0.004  0.048  0.07   0.116]
 [-0.171 -0.104 -0.064 -0.001  0.066  0.108  0.147]
 [-0.646 -0.195 -0.126 -0.053  0.013  0.05   0.097]
 [-0.558 -0.176 -0.114 -0.045  0.022  0.055  0.083]
 [-0.567 -0.226 -0.117 -0.039  0.013  0.04   0.076]
 [-0.318 -0.154 -0.082 -0.005  0.051  0.083  0.121]
 [-0.528 -0.246 -0.161 -0.07   0.009  0.052  0.114]
 [-0.272 -0.115 -0.051  0.013  0.06   0.098  0.156]
 [-0.299 -0.203 -0.134 -0.044  0.056  0.088  0.166]
 [-0.487 -0.207 -0.135 -0.068  0.009  0.038  0.071]]
B centered cosine
 [[ 1.    -0.152 -0.226  0.044  0.442  0.293  0.651 -0.106  0.174  0.335 -0.297  0.282]
 [-0.152  1.     0.107 -0.369 -0.074 -0.135 -0.282  0.249 -0.276  0.018  0.192 -0.17 ]
 [-0.226  0.107  1.    -0.198 -0.154  0.085 -0.172  0.442 -0.016 -0.117  0.02  -0.04 ]
 [ 0.044 -0.369 -0.198  1.     0.249 -0.056  0.109 -0.07   0.491 -0.227 -0.113  0.251]
 [ 0.442 -0.074 -0.154  0.249  1.     0.256  0.387 -0.154  0.396 -0.086 -0.163  0.653]
 [ 0.293 -0.135  0.085 -0.056  0.256  1.     0.611 -0.223  0.322 -0.022 -0.121  0.351]
 [ 0.651 -0.282 -0.172  0.109  0.387  0.611  1.    -0.221  0.413  0.252 -0.149  0.288]
 [-0.106  0.249  0.442 -0.07  -0.154 -0.223 -0.221  1.    -0.022 -0.125  0.026 -0.13 ]
 [ 0.174 -0.276 -0.016  0.491  0.396  0.322  0.413 -0.022  1.    -0.263 -0.132  0.373]
 [ 0.335  0.018 -0.117 -0.227 -0.086 -0.022  0.252 -0.125 -0.263  1.     0.119 -0.242]
 [-0.297  0.192  0.02  -0.113 -0.163 -0.121 -0.149  0.026 -0.132  0.119  1.    -0.01 ]
 [ 0.282 -0.17  -0.04   0.251  0.653  0.351  0.288 -0.13   0.373 -0.242 -0.01   1.   ]]
B gram
 [[ 2.645  0.344 -0.126  0.032  1.513  1.105  1.825  0.133  1.225  0.382  0.011  1.318]
 [ 0.344  2.885  0.24  -0.54   0.389  0.211 -0.011  0.629  0.086  0.012  0.729  0.287]
 [-0.126  0.24   0.775 -0.161 -0.067  0.183 -0.079  0.461  0.116 -0.095  0.095  0.082]
 [ 0.032 -0.54  -0.161  0.842  0.283 -0.077  0.108 -0.077  0.585 -0.188 -0.14   0.268]
 [ 1.513  0.389 -0.067  0.283  2.348  0.933  1.254  0.014  1.458 -0.118  0.142  1.778]
 [ 1.105  0.211  0.183 -0.077  0.933  1.903  1.452 -0.092  1.17  -0.038  0.171  1.132]
 [ 1.825 -0.011 -0.079  0.108  1.254  1.452  2.197 -0.068  1.455  0.272  0.177  1.155]
 [ 0.133  0.629  0.461 -0.077  0.014 -0.092 -0.068  1.283  0.257 -0.13   0.192  0.092]
 [ 1.225  0.086  0.116  0.585  1.458  1.17   1.455  0.257  2.741 -0.34   0.282  1.493]
 [ 0.382  0.012 -0.095 -0.188 -0.118 -0.038  0.272 -0.13  -0.34   0.821  0.123 -0.293]
 [ 0.011  0.729  0.095 -0.14   0.142  0.171  0.177  0.192  0.282  0.123  1.811  0.452]
 [ 1.318  0.287  0.082  0.268  1.778  1.132  1.155  0.092  1.493 -0.293  0.452  2.369]]
B column means quantiles [-0.297 -0.078 -0.059 -0.045 -0.027 -0.011  0.03 ]
A row means quantiles [-0.035 -0.016 -0.012 -0.005  0.006  0.015  0.033]
A column means quantiles [-0.022 -0.011 -0.007 -0.002  0.002  0.006  0.019]
A row norms quant
... [5832 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll measure how much class-specific output-weight structure remains aligned with the first layer, especially within each collapsed group.

```python
# WHY: Measure surviving class contrasts using products and decompositions of weight matrices only.
import numpy as np
W=np.load("/work/source_weights.npz")
A,b,B,c=[W[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(128)-np.ones((128,128))/128
u,s,v=np.linalg.svd(A,full_matrices=False)
groups=[[0,5,6,9],[3,4,8,11],[1,2,7,10]]
for name,X in [
    ("raw",B),
    ("class centered",P@B),
    ("row and class centered",P@B@Q),
    ("A product",P@B@A),
    ("positive B",np.maximum(B,0)),
]:
    print(name,"row norms",np.linalg.norm(X,axis=1))
    if X.shape[1]==128:
        for r in [6,12,24,48]:
            print("projection",r, np.linalg.norm(X@u[:,:r],axis=1)/np.maximum(np.linalg.norm(X,axis=1),1e-12))
    print("singulars",np.linalg.svd(X,compute_uv=False))
for grp in groups:
    C=B[grp]-B[grp].mean(0)
    print("group",grp)
    print("contrasts", np.linalg.norm(C,axis=1))
    print("A energy", np.linalg.norm(C@A,axis=1))
    print("A proj6,12,24",*[np.linalg.norm(C@u[:,:r],axis=1) for r in [6,12,24]])
    print("CAt correlation",np.corrcoef(C@A))
print("relative common suppression directions")
miss=[0,4,5,6,8,11]; active=[1,2,3,7,9,10]
for name,z in [("all mean",B.mean(0)),("missing mean",B[miss].mean(0)),("active mean",B[active].mean(0)),
               ("missing-active",B[miss].mean(0)-B[active].mean(0))]:
    print(name,"norm",np.linalg.norm(z),"mean",z.mean(),"Anorm",np.linalg.norm(z@A),
          "energy_proj",np.cumsum((z@u)**2)[[0,1,3,5,11,23,47,127]]/np.dot(z,z))
print("fc6 row norms and biases")
for k in ["conv6_w","conv6_b","conv5_w","conv5_b"]:
    z=W[k].reshape(W[k].shape[0],-1)
    print(k,"norm quantiles",np.quantile(np.linalg.norm(z,axis=1),[0,.1,.25,.5,.75,.9,1]),"mean/std",z.mean(),z.std())
print("b6",W["conv6_b"])
```

> **Reviewer note on this step (code): allowed.** Projections and products between weight matrices only.

**Test harness** (ran the program)

~~~~text
raw row norms [1.626 1.699 0.881 0.917 1.532 1.38  1.482 1.133 1.656 0.906 1.346 1.539]
projection 6 [0.511 0.718 0.676 0.742 0.408 0.325 0.371 0.76  0.511 0.801 0.792 0.417]
projection 12 [0.559 0.806 0.772 0.799 0.457 0.398 0.429 0.786 0.602 0.824 0.85  0.461]
projection 24 [0.661 0.841 0.806 0.829 0.549 0.518 0.546 0.823 0.681 0.85  0.874 0.59 ]
projection 48 [0.837 0.894 0.856 0.889 0.807 0.733 0.734 0.848 0.808 0.885 0.913 0.788]
singulars [3.049 1.897 1.503 1.273 1.241 1.117 1.034 0.734 0.658 0.637 0.576 0.532]
class centered row norms [1.192 1.587 1.024 1.094 1.097 1.035 1.042 1.159 1.224 1.124 1.284 1.091]
projection 6 [0.646 0.757 0.63  0.586 0.497 0.567 0.531 0.695 0.661 0.655 0.819 0.569]
projection 12 [0.711 0.82  0.697 0.643 0.575 0.615 0.621 0.724 0.723 0.679 0.846 0.611]
projection 24 [0.766 0.829 0.734 0.752 0.646 0.683 0.663 0.751 0.772 0.739 0.858 0.676]
projection 48 [0.855 0.867 0.821 0.883 0.81  0.76  0.757 0.841 0.829 0.849 0.906 0.81 ]
singulars [2.264 1.571 1.494 1.265 1.205 1.058 0.959 0.723 0.657 0.577 0.533 0.   ]
row and class centered row norms [1.125 1.581 0.936 0.929 1.073 1.029 1.016 1.131 1.153 0.966 1.283 1.036]
projection 6 [0.678 0.758 0.682 0.699 0.499 0.592 0.564 0.737 0.707 0.744 0.82  0.597]
projection 12 [0.763 0.817 0.751 0.751 0.597 0.637 0.671 0.761 0.735 0.767 0.848 0.654]
projection 24 [0.793 0.823 0.772 0.802 0.68  0.707 0.698 0.791 0.783 0.811 0.86  0.701]
projection 48 [0.854 0.865 0.836 0.869 0.8   0.766 0.772 0.847 0.824 0.855 0.906 0.811]
singulars [2.166 1.507 1.352 1.257 1.173 1.039 0.796 0.723 0.645 0.575 0.533 0.   ]
A product row norms [2.155 3.379 1.747 1.951 1.633 1.563 1.646 2.227 2.3   2.213 2.545 1.786]
projection 6 [0.29  0.347 0.193 0.28  0.269 0.242 0.361 0.322 0.295 0.302 0.277 0.317]
projection 12 [0.401 0.36  0.291 0.324 0.348 0.318 0.394 0.366 0.348 0.387 0.334 0.443]
projection 24 [0.531 0.424 0.442 0.428 0.447 0.436 0.455 0.421 0.478 0.458 0.448 0.524]
projection 48 [0.648 0.618 0.667 0.675 0.66  0.615 0.622 0.672 0.634 0.616 0.663 0.679]
singulars [4.364 3.771 2.749 2.619 1.838 1.463 1.166 0.685 0.54  0.362 0.321 0.   ]
positive B row norms [0.244 0.579 0.444 0.646 0.3   0.305 0.229 0.476 0.318 0.593 0.526 0.234]
projection 6 [0.484 0.595 0.565 0.56  0.493 0.55  0.492 0.561 0.568 0.606 0.688 0.524]
projection 12 [0.609 0.717 0.654 0.674 0.626 0.648 0.603 0.662 0.629 0.648 0.724 0.649]
projection 24 [0.663 0.792 0.723 0.761 0.719 0.729 0.655 0.714 0.756 0.677 0.782 0.713]
projection 48 [0.804 0.879 0.839 0.882 0.788 0.791 0.84  0.864 0.87  0.845 0.887 0.783]
singulars [0.965 0.586 0.512 0.429 0.417 0.313 0.282 0.232 0.226 0.185 0.167 0.133]
group [0, 5, 6, 9]
contrasts [0.874 0.889 0.649 1.096]
A energy [1.336 1.584 0.735 1.222]
A proj6,12,24 [0.49  0.611 0.231 0.365] [0.546 0.634 0.315 0.458] [0.614 0.687 0.366 0.589]
CAt correlation [[ 1.    -0.758  0.05  -0.175]
 [-0.758  1.    -0.17  -0.37 ]
 [ 0.05  -0.17   1.    -0.453]
 [-0.175 -0.37  -0.453  1.   ]]
group [3, 4, 8, 11]
... [2736 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The absent classes retain distinct weight directions, though they are weaker than the unaffected ones. I’ll check whether the unchanged trunk’s final filters provide a useful geometric reference.

```python
# WHY: Compare head and frozen-trunk weight subspaces; all quantities are tensor products or decompositions, not activations.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]
C=W["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
ua,sa,va=np.linalg.svd(A,full_matrices=False)
for name,D in [("conv6",C),("conv6 normalized",Cn),("conv6 summed kernel",W["conv6_w"].sum(axis=(2,3))),
               ("conv6 central kernel",W["conv6_w"][:,:,3,0])]:
    uc,sc,vc=np.linalg.svd(D,full_matrices=False)
    print(name,"singulars",sc[:24])
    print("overlaps top A right/trunk left")
    for r in [6,12,24]:
        print(r, np.round(np.linalg.svd(va[:r]@uc[:,:r],compute_uv=False),3))
    for r in [6,12,24,48]:
        print("A energy in trunk",r, np.linalg.norm(A@uc[:,:r])**2/np.linalg.norm(A)**2)
    ka=A.T@A; kc=D@D.T
    ix=np.triu_indices(128,1)
    print("offdiag gram corr", np.corrcoef(ka[ix],kc[ix])[0,1])
    print("B A energy in trunk12",np.linalg.norm(B@A@uc[:,:12],axis=1)/np.linalg.norm(B@A,axis=1))
print("column norm corr A vs C",np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(C,axis=1)))
# First-layer class-space Gram after eliminating the common output component.
P=np.eye(12)-np.ones((12,12))/12
D=P@B@A
print("class directions correlation\n",np.corrcoef(D))
print("class directions positive mean",D.mean(1))
```

> **Reviewer note on this step (code): allowed.** Compares head and trunk weight subspaces, with no activations.

**Test harness** (ran the program)

~~~~text
conv6 singulars [2.3678 2.3563 2.3018 2.2605 1.9932 1.8453 1.802  1.4978 1.3384 1.1137 1.0839 1.0022 0.9679 0.9569 0.9035 0.8339 0.811  0.7716 0.7681 0.7502 0.7208 0.7066
 0.6864 0.6753]
overlaps top A right/trunk left
6 [0.961 0.949 0.936 0.924 0.886 0.701]
12 [0.973 0.965 0.952 0.952 0.937 0.903 0.884 0.836 0.755 0.461 0.298 0.209]
24 [0.985 0.979 0.976 0.963 0.958 0.941 0.927 0.903 0.863 0.835 0.756 0.686 0.647 0.607 0.52  0.438 0.391 0.325 0.246 0.24  0.17  0.11  0.031 0.017]
A energy in trunk 6 0.38366003378485036
A energy in trunk 12 0.4844800095951558
A energy in trunk 24 0.5602804805386016
A energy in trunk 48 0.6794797949872492
offdiag gram corr 0.7876463635641923
B A energy in trunk12 [0.8803 0.9309 0.9165 0.9131 0.822  0.7619 0.8338 0.9129 0.879  0.9228 0.9068 0.844 ]
conv6 normalized singulars [3.3618 3.2419 3.1433 3.1256 2.8558 2.5653 2.4384 2.0419 1.7756 1.4775 1.4297 1.3856 1.3069 1.2802 1.2282 1.1344 1.1157 1.0747 1.032  1.0284 0.9739 0.9406
 0.9229 0.9085]
overlaps top A right/trunk left
6 [0.961 0.942 0.932 0.912 0.896 0.219]
12 [0.967 0.966 0.954 0.949 0.935 0.892 0.885 0.839 0.758 0.527 0.312 0.222]
24 [0.979 0.978 0.972 0.963 0.956 0.938 0.926 0.898 0.869 0.834 0.757 0.705 0.653 0.609 0.484 0.449 0.404 0.346 0.315 0.239 0.198 0.13  0.086 0.007]
A energy in trunk 6 0.3684058714219886
A energy in trunk 12 0.4830064078155864
A energy in trunk 24 0.5593408497141164
A energy in trunk 48 0.6789178854306998
offdiag gram corr 0.7846370359894019
B A energy in trunk12 [0.8868 0.9302 0.908  0.9093 0.8113 0.7529 0.8319 0.9223 0.8733 0.9165 0.9113 0.8339]
conv6 summed kernel singulars [4.9686 4.404  4.2183 4.0711 3.9294 3.4582 2.7918 2.6376 2.3623 2.1296 2.0968 1.6316 1.5242 1.4551 1.3326 1.2903 1.2529 1.2016 1.139  1.1221 1.0867 1.0387
 0.9856 0.9461]
overlaps top A right/trunk left
6 [0.95  0.926 0.907 0.881 0.83  0.695]
12 [0.964 0.953 0.941 0.922 0.918 0.9   0.838 0.801 0.621 0.451 0.196 0.084]
24 [0.978 0.97  0.959 0.957 0.932 0.925 0.896 0.874 0.834 0.757 0.738 0.698 0.638 0.609 0.488 0.462 0.436 0.354 0.301 0.193 0.172 0.112 0.053 0.017]
A energy in trunk 6 0.36327733719446065
A energy in trunk 12 0.46124435671172953
A energy in trunk 24 0.5420442433953232
A energy in trunk 48 0.6587886924494617
offdiag gram corr 0.7303460892413491
B A energy in trunk12 [0.8589 0.9295 0.8903 0.89   0.7975 0.7334 0.8047 0.922  0.8494 0.8984 0.8936 0.8259]
conv6 central kernel singulars [1.2026 1.1549 1.0287 0.8395 0.7021 0.6518 0.6098 0.5568 0.4975 0.4241 0.4016 0.3728 0.3575 0.3421 0.3301 0.3187 0.3132 0.3042 0.2929 0.285  0.2821 0.276
 0.2668 0.2635]
overlaps top A right/trunk left
6 [0.937 0.929 0.905 0.897 0.832 0.082]
12 [0.964 0.948 0.945 0.931 0.865 0.861 0.807 0.775 0.623 0.396 0.226 0.111]
24 [0.976 0.965 0.959 0.951 0.905 0.897 0.875 0.866 0.859 0.751 0.646 0.64  0.576 0.556 0.538 0.479 0.438 0.381 0.303 0.279 0.183 0.104 0.066 0.021]
A energy in trunk 6 0.3451938142663886
A energy in trunk 12 0.44853224387851726
A energy in trunk 24 0.525
... [1683 more characters in messages.jsonl]
~~~~

### Step 5: Astra

A hierarchical repair could retain the source’s unaffected-class and coarse-group decisions, while restoring distinctions inside each collapsed group. I’ll inspect the weight subspace available for those distinctions.

```python
# WHY: Analyze residual class-weight directions after removing coarse-label directions, using only supplied weight geometry.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
missing=[0,5,6,4,8,11]; active=[1,2,3,7,9,10]
uc,sc,_=np.linalg.svd(C,full_matrices=False)
ua,sa,_=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
def basis(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u[:,s>1e-10]
for typ in ["trunk","head"]:
    for rank in [10,11,12,16,24,48,128]:
        T=basis(A@uc[:,:rank]) if typ=="trunk" else ua[:,:rank]
        Z=B@T
        coarse=Z[active]
        _,sco,V=np.linalg.svd(coarse,full_matrices=False)
        R=Z[missing]@(np.eye(T.shape[1])-V.T@V)
        RH=R@T.T
        print(typ,rank,"common norm",np.linalg.norm(Z.mean(0)),
              "residual singulars",np.linalg.svd(R,compute_uv=False),
              "A residual singulars",np.linalg.svd(RH@A,compute_uv=False))
        if rank in [12,24]:
            print("residual means",RH.mean(1),"norms",np.linalg.norm(RH,axis=1))
            print("residual A corr\n",np.corrcoef(RH@A))
# Weight-only estimates of a constant hidden direction, for comparison.
H=A@uc[:,:12]
print("top trunk subspace hidden-row norm quantiles",np.quantile(np.linalg.norm(H,axis=1),[0,.25,.5,.75,1]))
print("coarse B correlation with ones/row norms", np.corrcoef(np.vstack([B, np.ones(128)+1e-9*np.arange(128), np.linalg.norm(A,axis=1), np.linalg.norm(H,axis=1)]))[:12,12:])
```

> **Reviewer note on this step (code): allowed.** Residual weight-subspace analysis only.

**Test harness** (ran the program)

~~~~text
trunk 10 common norm 0.25256435087799356 residual singulars [0.7724 0.5644 0.429  0.2163 0.     0.    ] A residual singulars [1.4999 0.892  0.7306 0.2318 0.     0.    ]
trunk 11 common norm 0.2528113042242032 residual singulars [0.7811 0.5669 0.4314 0.2164 0.1469 0.    ] A residual singulars [1.5027 0.9016 0.7338 0.2319 0.165  0.    ]
trunk 12 common norm 0.25334329082322815 residual singulars [0.7976 0.5894 0.432  0.2801 0.1986 0.0494] A residual singulars [1.5015 0.9436 0.73   0.3217 0.2178 0.0546]
residual means [-0.0076 -0.0082 -0.004  -0.0066 -0.0125 -0.0063] norms [0.2987 0.3397 0.3715 0.4711 0.6876 0.5032]
residual A corr
 [[ 1.      0.1736  0.1677  0.6153  0.2861  0.5315]
 [ 0.1736  1.      0.4938 -0.4804  0.6945 -0.2221]
 [ 0.1677  0.4938  1.     -0.0023  0.7658 -0.5441]
 [ 0.6153 -0.4804 -0.0023  1.     -0.178   0.3824]
 [ 0.2861  0.6945  0.7658 -0.178   1.     -0.5769]
 [ 0.5315 -0.2221 -0.5441  0.3824 -0.5769  1.    ]]
trunk 16 common norm 0.3271895495403693 residual singulars [1.0954 0.7128 0.4355 0.3534 0.2392 0.1321] A residual singulars [1.5377 1.4226 0.777  0.4168 0.2469 0.1455]
trunk 24 common norm 0.3988923753526733 residual singulars [1.5139 0.7778 0.4874 0.4324 0.3224 0.2278] A residual singulars [1.9139 1.5386 0.792  0.4679 0.3297 0.2185]
residual means [-0.0326 -0.0209 -0.0241 -0.0265 -0.0309 -0.0258] norms [0.7616 0.5884 0.667  0.8056 0.8872 0.8186]
residual A corr
 [[ 1.      0.3786  0.6801  0.7945  0.5277  0.6942]
 [ 0.3786  1.      0.622  -0.0629  0.6101  0.0353]
 [ 0.6801  0.622   1.      0.4416  0.7683  0.1162]
 [ 0.7945 -0.0629  0.4416  1.      0.2423  0.6248]
 [ 0.5277  0.6101  0.7683  0.2423  1.     -0.1384]
 [ 0.6942  0.0353  0.1162  0.6248 -0.1384  1.    ]]
trunk 48 common norm 0.5062934422554827 residual singulars [2.0504 0.8769 0.6364 0.4811 0.4275 0.3016] A residual singulars [2.3122 1.5852 0.8492 0.5764 0.4038 0.3157]
trunk 128 common norm 0.7146741738613829 residual singulars [2.9138 1.1934 0.9635 0.8868 0.6993 0.5486] A residual singulars [2.8529 1.7039 1.1139 1.0181 0.6432 0.4224]
head 10 common norm 0.2239043345761275 residual singulars [0.7359 0.6381 0.4073 0.1307 0.     0.    ] A residual singulars [1.499  1.1023 0.6074 0.1972 0.     0.    ]
head 11 common norm 0.22838098076228863 residual singulars [0.7615 0.6712 0.411  0.1976 0.0985 0.    ] A residual singulars [1.5033 1.1409 0.6195 0.2502 0.1478 0.    ]
head 12 common norm 0.24596900798147683 residual singulars [0.8352 0.6729 0.4333 0.2898 0.1882 0.0618] A residual singulars [1.5345 1.1671 0.6844 0.3548 0.2302 0.0901]
residual means [-0.0095 -0.0086 -0.0068 -0.0071 -0.0137 -0.0069] norms [0.3816 0.3997 0.4217 0.5465 0.6594 0.4945]
residual A corr
 [[ 1.      0.0248  0.4526  0.7484  0.3332  0.3775]
 [ 0.0248  1.      0.5464 -0.476   0.6866 -0.3302]
 [ 0.4526  0.5464  1.      0.116   0.7968 -0.5527]
 [ 0.7484 -0.476   0.116   1.     -0.0743  0.4239]
 [ 0.3332  0.6866  0.7968 -0.0743  1.     -0.5839]
 [ 0.3775 -0.3302 -0.5527  0.4239 -0.5839  1.    ]]
h
... [1633 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll examine two weight-only corrections: removing a shared suppression component from the output layer, and balancing the first layer against the frozen trunk’s Gram matrix.

```python
# WHY: Quantify two analytic repair mechanisms using weight-only projections and Gram matrices.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
uc,sc,_=np.linalg.svd(C,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("trunk s",sc[:20])
print("A along trunk norms",np.linalg.norm(A@uc[:,:20],axis=0))
print("A/trunk squared ratio",np.sum((A@uc[:,:20])**2,axis=0)/sc[:20]**2)
print("top12 head Gram in trunk frame\n",(A@uc[:,:12]).T@(A@uc[:,:12]))
sg=np.zeros((12,2))
sg[[0,5,6],0]=-1; sg[9,0]=1
sg[[4,8,11],1]=-1; sg[3,1]=1
design=np.column_stack([np.ones(12),sg])
D=np.linalg.pinv(design)@B
print("joint sign regression norms",np.linalg.norm(D,axis=1),"means",D.mean(1))
for r in [6,8,10,12,16,24]:
    T=np.linalg.qr(A@uc[:,:r])[0]
    N=np.eye(128)-T@T.T
    delta=D[1:]@N
    B0=B-sg@delta
    print("rank",r,"delta norms",np.linalg.norm(delta,axis=1),"mean",delta.mean(1),
          "positive fraction",np.mean(delta>0,axis=1))
    print("row norms",np.linalg.norm(B0,axis=1),"means",B0.mean(1))
    print("internal norms",*[np.linalg.norm(B0[g]-B0[g].mean(0),axis=1) for g in [[0,5,6,9],[3,4,8,11]]])
    print("weight-correction norm",np.linalg.norm(B0-B))
# Coarse-class rows, contrasted, define feature-space directions not to disturb.
Q=np.eye(6)-np.ones((6,6))/6
active=[1,2,3,7,9,10]
E=Q@B[active]@A@uc[:,:12]
ev=np.linalg.svd(E,full_matrices=False)[2][:5].T
print("coarse subspace head/trunk Gram traces",np.linalg.norm(A@uc[:,:12]@ev)**2, np.linalg.norm(sc[:12,None]*ev)**2)
```

> **Reviewer note on this step (code): allowed.** Regression of weight rows on a label-group design matrix, not on behavior.

**Test harness** (ran the program)

~~~~text
trunk s [2.3678 2.3563 2.3018 2.2605 1.9932 1.8453 1.802  1.4978 1.3384 1.1137 1.0839 1.0022 0.9679 0.9569 0.9035 0.8339 0.811  0.7716 0.7681 0.7502]
A along trunk norms [2.3776 2.4743 2.6133 2.4772 2.1614 1.86   1.5521 1.3764 1.1668 1.1119 1.0243 0.8295 0.7508 0.8818 0.813  0.6869 0.744  0.7074 0.7864 0.6932]
A/trunk squared ratio [1.0083 1.1027 1.289  1.201  1.1759 1.016  0.7419 0.8445 0.76   0.9967 0.8929 0.685  0.6016 0.8492 0.8096 0.6784 0.8417 0.8406 1.0483 0.854 ]
top12 head Gram in trunk frame
 [[ 5.653   0.5122 -0.1813 -0.5794  0.3641 -0.8109  0.5774 -0.7064  0.1645 -0.1671 -0.0998 -0.0557]
 [ 0.5122  6.1223 -0.0806 -0.5262 -0.6411  0.5547 -0.1404  0.3028 -0.3363 -0.7682 -0.2461  0.1592]
 [-0.1813 -0.0806  6.8293  0.6054 -0.0775  0.3199 -0.5028  0.2695  0.4761  0.4019  0.8419  0.1238]
 [-0.5794 -0.5262  0.6054  6.1365 -0.4221 -0.4567 -0.5362  0.1364 -0.5072 -0.0821  0.0341 -0.0231]
 [ 0.3641 -0.6411 -0.0775 -0.4221  4.6718 -0.3836 -0.1733 -0.0024  0.2217  0.5969  0.1664  0.1001]
 [-0.8109  0.5547  0.3199 -0.4567 -0.3836  3.4595  0.5994 -0.0952  0.4116  0.6635  0.5733 -0.269 ]
 [ 0.5774 -0.1404 -0.5028 -0.5362 -0.1733  0.5994  2.409  -0.5218 -0.0747 -0.154   0.1596  0.0055]
 [-0.7064  0.3028  0.2695  0.1364 -0.0024 -0.0952 -0.5218  1.8946 -0.242  -0.249  -0.0637  0.1505]
 [ 0.1645 -0.3363  0.4761 -0.5072  0.2217  0.4116 -0.0747 -0.242   1.3614  0.5476  0.0071 -0.015 ]
 [-0.1671 -0.7682  0.4019 -0.0821  0.5969  0.6635 -0.154  -0.249   0.5476  1.2362  0.1098 -0.0657]
 [-0.0998 -0.2461  0.8419  0.0341  0.1664  0.5733  0.1596 -0.0637  0.0071  0.1098  1.0491 -0.0366]
 [-0.0557  0.1592  0.1238 -0.0231  0.1001 -0.269   0.0055  0.1505 -0.015  -0.0657 -0.0366  0.6881]]
joint sign regression norms [0.5439 0.8108 0.7998] means [-0.0363  0.0354  0.0407]
rank 6 delta norms [0.7627 0.7561] mean [0.0397 0.0413] positive fraction [0.7812 0.8594]
row norms [1.1763 1.6985 0.8805 1.1053 1.0258 0.89   0.9507 1.1325 1.276  1.0724 1.3456 1.0201] means [-0.0442 -0.0609 -0.0123 -0.0393 -0.028  -0.0197 -0.0295 -0.0265 -0.0438 -0.0379 -0.0462 -0.038 ]
internal norms [0.7955 0.8564 0.5237 0.4423] [0.3621 0.7303 0.9015 0.7192]
weight-correction norm 2.1478092731488565
rank 8 delta norms [0.7567 0.7479] mean [0.0413 0.0409] positive fraction [0.8359 0.8672]
row norms [1.1785 1.6985 0.8805 1.1178 1.0356 0.8729 0.9532 1.1325 1.2789 1.0763 1.3456 1.0162] means [-0.0426 -0.0609 -0.0123 -0.0389 -0.0283 -0.0181 -0.0279 -0.0265 -0.0442 -0.0395 -0.0462 -0.0384]
internal norms [0.7994 0.8496 0.5294 0.4445] [0.4119 0.7379 0.9041 0.7172]
weight-correction norm 2.1277909235523045
rank 10 delta norms [0.7397 0.7247] mean [0.0366 0.0362] positive fraction [0.7656 0.8281]
row norms [1.2296 1.6985 0.8805 1.1044 1.0427 0.8849 0.9756 1.1325 1.3261 1.0614 1.3456 1.0589] means [-0.0473 -0.0609 -0.0123 -0.0342 -0.033  -0.0228 -0.0326 -0.0265 -0.0489 -0.0348 -0.0462 -0.043 ]
internal norms [0.8204 0.8397 0.5238 0.4815] [0.4703 0.721  0.9203 0.7257]
weight-correction norm 2.071089521533239
... [1376 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The shared-suppression model suggests shifts of about 0.036–0.037 per output weight. I’ll check how much within-group structure remains after that correction, and the size of a possible rank-12 first-layer adjustment.

```python
# WHY: Assess geometric conditioning of proposed within-group classifiers and a low-rank Gram-balancing edit, without running inputs.
import numpy as np
W=np.load("/work/source_weights.npz")
A,b,B,c=[W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
C=W["conv6_w"].reshape(128,-1)
uc,sc,_=np.linalg.svd(C,full_matrices=False)
U=uc[:,:12]; Z=A@U; T=np.linalg.qr(Z)[0]; N=np.eye(128)-T@T.T
sg=np.zeros((12,2)); sg[[0,5,6],0]=-1; sg[9,0]=1; sg[[4,8,11],1]=-1; sg[3,1]=1
des=np.column_stack([np.ones(12),sg])
delta=(np.linalg.pinv(des)@B)[1:]@N
B0=B-sg@delta
c0=c-sg@(np.linalg.pinv(des)@c)[1:]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("bias delta",(np.linalg.pinv(des)@c)[1:],"restored biases",c0)
for grp,recv in [([0,5,6,9],9),([3,4,8,11],3)]:
    X=B0[grp]-B0[grp].mean(0)
    print("group",grp,"centered cosine\n",np.corrcoef(X))
    print("singulars raw",np.linalg.svd(X,compute_uv=False),"A metric",np.linalg.svd(X@A,compute_uv=False))
    for name,dirs in [("ones",np.ones((128,1))),
                      ("coarse+ones",np.column_stack([B[recv]-B[[1,2,3,7,9,10]].mean(0),np.ones(128)])),
                      ("mean+ones",np.column_stack([B0[grp].mean(0)-B0.mean(0),np.ones(128)])),
                      ("row-norm",np.linalg.norm(Z,axis=1)[:,None])]:
        Q=np.linalg.qr(dirs)[0]
        Y=X-X@Q@Q.T
        print(name,"retained row norm",np.linalg.norm(Y,axis=1)/np.linalg.norm(X,axis=1),
              "singulars",np.linalg.svd(Y,compute_uv=False),"A svals",np.linalg.svd(Y@A,compute_uv=False),
              "row means",Y.mean(1))
# Minimal-distance Gram matching inside the frozen trunk's leading 12 directions.
active=[1,2,3,7,9,10]
Ec=(np.eye(6)-np.ones((6,6))/6)@B[active]@Z
Qe=np.linalg.svd(Ec,full_matrices=False)[2][:5].T
k=np.linalg.norm(Z@Qe)**2/np.linalg.norm(sc[:12,None]*Qe)**2
for frac in [0.0,0.5,1.0]:
    R=np.diag(np.sqrt(k)*sc[:12])
    uz,sz,vz=np.linalg.svd(Z@R,full_matrices=False)
    Zn=Z+frac*(uz@vz@R-Z)
    An=A+(Zn-Z)@U.T
    Bcoarse=B[active]+(B[active]@(Z-Zn))@np.linalg.pinv(Zn)
    print("Gram edit",frac,"k",k,"A edit norm",np.linalg.norm(An-A),
          "B coarse compensation norm",np.linalg.norm(Bcoarse-B[active]),
          "coarse product error",np.linalg.norm(Bcoarse@An-B[active]@A)/np.linalg.norm(B[active]@A),
          "first bias unchanged")
np.savez("/work/geometric_components.npz", U=U,Z=Z,delta=delta,B0=B0,c0=c0,sg=sg,k=k)
```

> **Reviewer note on this step (code): allowed.** Weight-only construction and diagnostics.

**Test harness** (ran the program)

~~~~text
bias delta [0.0634 0.0706] restored biases [ 0.006  -0.0282  0.0545  0.0001 -0.037  -0.0816  0.1123 -0.0136 -0.0233  0.004   0.11    0.0931]
group [0, 5, 6, 9] centered cosine
 [[ 1.     -0.6989 -0.259  -0.1842]
 [-0.6989  1.     -0.2436 -0.2602]
 [-0.259  -0.2436  1.     -0.2534]
 [-0.1842 -0.2602 -0.2534  1.    ]]
singulars raw [1.0819 0.6413 0.5708 0.    ] A metric [1.9654 1.1175 0.7574 0.    ]
ones retained row norm [0.9846 0.9869 0.9991 0.9996] singulars [1.0639 0.641  0.5706 0.    ] A svals [1.9208 1.115  0.7508 0.    ] row means [-0.  0.  0. -0.]
coarse+ones retained row norm [0.9761 0.8882 0.999  0.8637] singulars [1.0148 0.6275 0.491  0.    ] A svals [1.6358 0.922  0.6879 0.    ] row means [-0.  0. -0. -0.]
mean+ones retained row norm [0.9811 0.9247 0.9973 0.926 ] singulars [1.0341 0.6254 0.5328 0.    ] A svals [1.7242 0.9989 0.7342 0.    ] row means [ 0.  0.  0. -0.]
row-norm retained row norm [0.9871 0.9931 0.9988 0.9999] singulars [1.0699 0.6402 0.5708 0.    ] A svals [1.9471 1.1134 0.7489 0.    ] row means [-0.0013  0.0034 -0.0002 -0.0019]
group [3, 4, 8, 11] centered cosine
 [[ 1.     -0.1964 -0.1579 -0.2629]
 [-0.1964  1.     -0.5977 -0.1053]
 [-0.1579 -0.5977  1.     -0.5703]
 [-0.2629 -0.1053 -0.5703  1.    ]]
singulars raw [1.1134 0.7631 0.5529 0.    ] A metric [1.7506 1.0268 0.7726 0.    ]
ones retained row norm [0.9901 0.9945 0.9936 0.9986] singulars [1.1088 0.7584 0.5482 0.    ] A svals [1.7457 1.0327 0.7508 0.    ] row means [ 0. -0.  0.  0.]
coarse+ones retained row norm [0.8201 0.9647 0.9872 0.9613] singulars [1.0854 0.7576 0.45   0.    ] A svals [1.6287 1.0333 0.6848 0.    ] row means [ 0. -0.  0.  0.]
mean+ones retained row norm [0.901  0.9798 0.9923 0.9847] singulars [1.1005 0.7583 0.4984 0.    ] A svals [1.6729 1.0318 0.7775 0.    ] row means [-0. -0.  0.  0.]
row-norm retained row norm [0.9773 0.9946 0.994  0.9945] singulars [1.1103 0.7547 0.5417 0.    ] A svals [1.7499 1.0262 0.7317 0.    ] row means [-0.0029  0.0002 -0.0005  0.0032]
Gram edit 0.0 k 1.2960683693883281 A edit norm 0.0 B coarse compensation norm 0.0 coarse product error 0.0 first bias unchanged
Gram edit 0.5 k 1.2960683693883281 A edit norm 0.8099032215268673 B coarse compensation norm 0.27414807195837815 coarse product error 0.028939486784864802 first bias unchanged
Gram edit 1.0 k 1.2960683693883281 A edit norm 1.6198064430537344 B coarse compensation norm 0.46906157756167616 coarse product error 0.050168973810293394 first bias unchanged

[passes left 50 of 50; replies left 83 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 8: Astra

The earlier model assumed equal-sized suppression and recipient expansion. I’ll test that assumption against the unaffected rows’ weight statistics before choosing the correction.

```python
# WHY: Compare independently estimated missing-label and recipient shifts in the weight-only noise subspace.
import numpy as np
W=np.load("/work/source_weights.npz"); G=np.load("/work/geometric_components.npz")
A=W["fc1_w"]; B=W["fc2_w"]; c=W["fc2_b"]
T=np.linalg.qr(G["Z"])[0]; N=np.eye(128)-T@T.T
unaf=[1,2,7,10]; base=B[unaf].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
dirs=[]
for miss,recv in [([0,5,6],9),([4,8,11],3)]:
    dm=(base-B[miss].mean(0))@N
    dp=(B[recv]-base)@N
    dirs.extend([dm,dp])
    print("group",miss,recv)
    for name,d in [("absent",dm),("recipient",dp)]:
        print(name,"norm",np.linalg.norm(d),"mean",d.mean(),"positive fraction",np.mean(d>0),
              "quantiles",np.quantile(d,[0,.1,.5,.9,1]))
    print("cos",dm@dp/np.linalg.norm(dm)/np.linalg.norm(dp))
print("direction cosine matrix\n",np.corrcoef(dirs))
print("per-column shifts at strongest suppression columns")
ids=np.argsort(np.mean(dirs[::2],axis=0))[-15:][::-1]
print("indices",ids)
print(np.vstack([B[unaf].mean(0),B[[0,5,6]].mean(0),B[9],B[[4,8,11]].mean(0),B[3],*dirs])[:,ids])
for strength in [0.5,0.75,1.0]:
    Bn=B.copy()
    for miss,recv,dm,dp in [([0,5,6],9,*dirs[:2]),([4,8,11],3,*dirs[2:])]:
        Bn[miss]+=strength*dm
        Bn[recv]-=strength*dp
    print("free-shift strength",strength,"row norms",np.linalg.norm(Bn,axis=1),"means",Bn.mean(1))
    for grp in [[0,5,6,9],[3,4,8,11]]:
        X=Bn[grp]-Bn[grp].mean(0)
        print("group",grp,"norms",np.linalg.norm(X,axis=1),"svals",np.linalg.svd(X,compute_uv=False),
              "rowmeans",X.mean(1))
np.savez("/work/shift_estimates.npz", shifts=np.array(dirs),N=N,T=T)
```

> **Reviewer note on this step (code): allowed.** Shift estimates from differences of weight rows.

**Test harness** (ran the program)

~~~~text
group [0, 5, 6] 9
absent norm 1.1305211614347466 mean 0.04235738895651157 positive fraction 0.71875 quantiles [-0.1455 -0.0487  0.0325  0.1285  0.5455]
recipient norm 0.7216307221698289 mean 0.028802014113428774 positive fraction 0.6796875 quantiles [-0.1666 -0.038   0.0293  0.0961  0.1733]
cos 0.0011096502819374428
group [4, 8, 11] 3
absent norm 1.132065061051582 mean 0.040208425590909536 positive fraction 0.703125 quantiles [-0.1321 -0.0529  0.0345  0.125   0.4966]
recipient norm 0.8385081973179686 mean 0.030242150837647475 positive fraction 0.6640625 quantiles [-0.1762 -0.0471  0.0234  0.1196  0.2394]
cos -0.14522541566113442
direction cosine matrix
 [[ 1.     -0.2355  0.795  -0.43  ]
 [-0.2355  1.     -0.2315  0.3764]
 [ 0.795  -0.2315  1.     -0.3698]
 [-0.43    0.3764 -0.3698  1.    ]]
per-column shifts at strongest suppression columns
indices [122  53  63  71  58  15  37 109  80 120   1 126  78 116  61]
[[-0.0495 -0.0026 -0.0056 -0.032  -0.0417  0.0239  0.0052  0.0585 -0.0741 -0.0403  0.0402 -0.0314 -0.0908 -0.1127 -0.0029]
 [-0.5482 -0.3839 -0.3403 -0.1674 -0.1995 -0.2672 -0.0916 -0.2498 -0.1685 -0.0351 -0.1234 -0.0066 -0.2365 -0.0058 -0.0184]
 [ 0.0198 -0.0134 -0.1847  0.0126  0.0322  0.0494  0.0554  0.0539  0.0614  0.0852  0.0554  0.1066 -0.0717  0.0596  0.0937]
 [-0.5538 -0.3289 -0.3647 -0.4374 -0.2942 -0.0619 -0.2337 -0.0556 -0.2056 -0.1732 -0.2315 -0.1614 -0.1204 -0.1635 -0.2026]
 [-0.0815 -0.034  -0.081   0.0679 -0.0955  0.0825  0.0222  0.0772 -0.1211  0.053  -0.073   0.0787  0.0527 -0.0515 -0.0229]
 [ 0.5455  0.3536  0.2751  0.1109  0.2048  0.2482  0.1119  0.1981  0.1396  0.0845  0.1044  0.0995  0.1552  0.0887  0.1066]
 [ 0.0376 -0.0227 -0.1051  0.0809  0.0694 -0.0105 -0.0371  0.0452  0.112   0.0111 -0.0224 -0.0386  0.0622 -0.0134  0.0118]
 [ 0.4966  0.3104  0.3223  0.466   0.2453  0.1161  0.2363  0.078   0.1256  0.1755  0.1525  0.1567  0.0948  0.1575  0.1279]
 [-0.024  -0.071  -0.0003  0.0858 -0.0069 -0.0607 -0.0159  0.007  -0.0442 -0.0151 -0.0422  0.0033  0.1581 -0.0075  0.0694]]
free-shift strength 0.5 row norms [1.3411 1.6985 0.8805 0.8108 1.1653 1.002  1.1068 1.1325 1.3892 0.8363 1.3456 1.1981] means [-0.0628 -0.0609 -0.0123 -0.0131 -0.0491 -0.0382 -0.0481 -0.0265 -0.065  -0.0126 -0.0462 -0.0592]
group [0, 5, 6, 9] norms [0.8238 0.845  0.5741 0.6641] svals [1.0828 0.7665 0.635  0.    ] rowmeans [-0.0224  0.0022 -0.0076  0.0278]
group [3, 4, 8, 11] norms [0.6194 0.7548 0.9036 0.7492] svals [1.1208 0.7627 0.7024 0.    ] rowmeans [ 0.0335 -0.0025 -0.0184 -0.0125]
free-shift strength 0.75 row norms [1.2708 1.6985 0.8805 0.8349 1.0504 0.8911 0.9893 1.1325 1.3283 0.8579 1.3456 1.0996] means [-0.0522 -0.0609 -0.0123 -0.0207 -0.0391 -0.0276 -0.0375 -0.0265 -0.055  -0.0198 -0.0462 -0.0491]
group [0, 5, 6, 9] norms [0.8105 0.8351 0.552  0.5011] svals [1.0827 0.6388 0.5742 0.    ] rowmeans [-0.0179  0.0066 -0.0032  0.0145]
group [3, 4, 8, 11] norms [0.451  0.7358 0.9041 0.7271] svals [1.1155 0.7616 0.5163 0.    ] rowmeans [ 0.0203  0.001
... [589 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The missing-label shifts are strongly shared across groups, but recipient expansion follows a different direction. I’ll examine a two-direction correction that keeps every class’s individual weight residual.

```python
# WHY: Estimate separate shared suppression and expansion directions from head-weight statistics, preserving class-specific residuals.
import numpy as np
W=np.load("/work/source_weights.npz"); F=np.load("/work/shift_estimates.npz")
A=W["fc1_w"]; B=W["fc2_w"]; c=W["fc2_b"]; N=F["N"]
absent=[0,4,5,6,8,11]; recv=[3,9]; unaf=[1,2,7,10]
dm=(B[unaf].mean(0)-B[absent].mean(0))@N
dp=(B[recv].mean(0)-B[unaf].mean(0))@N
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("global shifts",np.linalg.norm(dm),np.linalg.norm(dp),"means",dm.mean(),dp.mean(),
      "cos",dm@dp/np.linalg.norm(dm)/np.linalg.norm(dp))
for mode in ["unconstrained","positive","half-positive"]:
    if mode=="unconstrained": m,p=dm,dp
    elif mode=="positive": m,p=np.maximum(dm,0),np.maximum(dp,0)
    else: m,p=(dm+np.maximum(dm,0))/2,(dp+np.maximum(dp,0))/2
    Bn=B.copy(); Bn[absent]+=m; Bn[recv]-=p
    print(mode,"shifts norm/mean",np.linalg.norm(m),np.linalg.norm(p),m.mean(),p.mean())
    print("row norms",np.linalg.norm(Bn,axis=1),"means",Bn.mean(1))
    for grp in [[0,5,6,9],[3,4,8,11]]:
        X=Bn[grp]-Bn[grp].mean(0)
        print("group",grp,"norms",np.linalg.norm(X,axis=1),"svals",np.linalg.svd(X,compute_uv=False),
              "A svals",np.linalg.svd(X@A,compute_uv=False),"rowmeans",X.mean(1))
        print("cos\n",np.corrcoef(X))
# Estimate noise variance from the unaffected residual-weight contrasts.
E=(B[unaf]-B[unaf].mean(0))@N
sigma2=np.sum(E*E)/((len(unaf)-1)*np.trace(N))
print("unaffected residual variance",sigma2,"sd",np.sqrt(sigma2))
for name,d,n in [("suppression",dm,6),("expansion",dp,2)]:
    var=sigma2*(1/n+1/4)
    print(name,"estimated shift energy",d@d,"noise energy",var*np.trace(N),
          "signal fraction",max(0,1-var*np.trace(N)/(d@d)))
print("bias shifts",c[unaf].mean()-c[absent].mean(), c[recv].mean()-c[unaf].mean())
np.savez("/work/shared_shifts.npz", dm=dm,dp=dp,sigma2=sigma2)
```

> **Reviewer note on this step (code): allowed.** Weight statistics only.

**Test harness** (ran the program)

~~~~text
global shifts 1.0820476015520235 0.6741481858730378 means 0.04128290727371055 0.029522082475538124 cos -0.10840466435448938
unconstrained shifts norm/mean 1.0820476015520235 0.6741481858730378 0.04128290727371055 0.029522082475538124
row norms [1.2798 1.6985 0.8805 0.9526 1.111  0.9371 1.0145 1.1325 1.3178 1.0343 1.3456 1.1296] means [-0.0427 -0.0609 -0.0123 -0.0275 -0.028  -0.0181 -0.028  -0.0265 -0.0438 -0.0277 -0.0462 -0.038 ]
group [0, 5, 6, 9] norms [0.8059 0.8499 0.5656 0.5912] svals [1.0864 0.6811 0.6302 0.    ] A svals [1.9666 1.1505 0.7576 0.    ] rowmeans [-0.0136  0.011   0.0012  0.0014]
cos
 [[ 1.     -0.6982 -0.2435 -0.1125]
 [-0.6982  1.     -0.1646 -0.3304]
 [-0.2435 -0.1646  1.     -0.3966]
 [-0.1125 -0.3304 -0.3966  1.    ]]
group [3, 4, 8, 11] norms [0.5524 0.7611 0.8967 0.7334] svals [1.1209 0.7641 0.6214 0.    ] A svals [1.7582 1.0286 0.7472 0.    ] rowmeans [ 0.0068  0.0064 -0.0095 -0.0036]
cos
 [[ 1.     -0.4052 -0.0194 -0.3042]
 [-0.4052  1.     -0.5744 -0.0337]
 [-0.0194 -0.5744  1.     -0.6069]
 [-0.3042 -0.0337 -0.6069  1.    ]]
positive shifts norm/mean 1.0273064761841064 0.6279548134613688 0.05385146662605038 0.03844156013105696
row norms [1.1976 1.6985 0.8805 0.9658 1.0109 0.9069 0.967  1.1325 1.2145 1.0614 1.3456 1.0331] means [-0.0301 -0.0609 -0.0123 -0.0365 -0.0154 -0.0056 -0.0154 -0.0265 -0.0313 -0.0366 -0.0462 -0.0254]
group [0, 5, 6, 9] norms [0.8029 0.8715 0.5805 0.705 ] svals [1.0978 0.7935 0.6351 0.    ] A svals [2.0045 1.1775 0.7494 0.    ] rowmeans [-0.0082  0.0164  0.0065 -0.0147]
cos
 [[ 1.     -0.6631 -0.2135 -0.1604]
 [-0.6631  1.     -0.1291 -0.3626]
 [-0.2135 -0.1291  1.     -0.4314]
 [-0.1604 -0.3626 -0.4314  1.    ]]
group [3, 4, 8, 11] norms [0.5509 0.7715 0.8864 0.7347] svals [1.1264 0.7673 0.6055 0.    ] A svals [1.773  1.0265 0.707  0.    ] rowmeans [-0.0093  0.0117 -0.0041  0.0017]
cos
 [[ 1.     -0.4187  0.0109 -0.316 ]
 [-0.4187  1.     -0.58   -0.0275]
 [ 0.0109 -0.58    1.     -0.6131]
 [-0.316  -0.0275 -0.6131  1.    ]]
half-positive shifts norm/mean 1.0412615905782159 0.6398158953487745 0.04756718694988047 0.033981821303297535
row norms [1.2277 1.6985 0.8805 0.9514 1.0484 0.9063 0.9763 1.1325 1.2558 1.0407 1.3456 1.069 ] means [-0.0364 -0.0609 -0.0123 -0.032  -0.0217 -0.0118 -0.0217 -0.0265 -0.0376 -0.0322 -0.0462 -0.0317]
group [0, 5, 6, 9] norms [0.8027 0.8592 0.5707 0.6312] svals [1.0904 0.7187 0.6333 0.    ] A svals [1.9828 1.1465 0.7554 0.    ] rowmeans [-0.0109  0.0137  0.0038 -0.0067]
cos
 [[ 1.     -0.6851 -0.2333 -0.13  ]
 [-0.6851  1.     -0.151  -0.3443]
 [-0.2333 -0.151   1.     -0.409 ]
 [-0.13   -0.3443 -0.409   1.    ]]
group [3, 4, 8, 11] norms [0.5286 0.7645 0.8901 0.7322] svals [1.1231 0.7651 0.5877 0.    ] A svals [1.7646 1.0271 0.696  0.    ] rowmeans [-0.0013  0.0091 -0.0068 -0.001 ]
cos
 [[ 1.     -0.4109  0.0072 -0.3054]
 [-0.4109  1.     -0.5815 -0.034 ]
 [ 0.0072 -0.5815  1.     -0.6146]
 [-0.3054 -0.034  -0.6146  1.    ]]
unaffected residual variance 0.0035610522
... [403 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The corrected within-group anisotropy is comparable to that of the unaffected breeds, so aggressive whitening is not clearly justified. I’ll estimate whether individual absent classes need different amounts of the shared correction.

```python
# WHY: Estimate class-specific suppression strengths and monotone-shift uncertainty from weights alone.
import numpy as np
from scipy.special import log_ndtr
W=np.load("/work/source_weights.npz"); F=np.load("/work/shift_estimates.npz"); S=np.load("/work/shared_shifts.npz")
B=W["fc2_w"]; N=F["N"]
absent=[0,4,5,6,8,11]; recv=[3,9]; unaf=[1,2,7,10]
base=B[unaf].mean(0); dm=S["dm"]; dp=S["dp"]; sig2=float(S["sigma2"])
R=(B[absent]-base)@N
r=-R@dm/(dm@dm)
variance=sig2/(dm@dm)
print("suppression coefficients",r)
print("coefficient sample variance",np.var(r,ddof=1),"estimated noise variance",variance)
shrink=max(0,1-variance/max(np.var(r,ddof=1),1e-12))
rs=1+shrink*(r-1)
print("coefficient shrinkage",shrink,"shrunk coefficients",rs)
# A nonnegative exponential-gradient prior, with Gaussian weight-residual noise.
# Its posterior mean is a truncated-normal mean; it is evaluated on weight differences, not activations.
def posterior_mean(x, sigma, scale):
    loc=x-sigma*sigma/scale
    z=loc/sigma
    ratio=np.exp(-0.5*z*z-0.5*np.log(2*np.pi)-log_ndtr(z))
    return loc+sigma*ratio
np.set_printoptions(precision=5,suppress=True)
for name,d,n in [("suppression",dm,6),("expansion",dp,2)]:
    variance=sig2*(1/n+1/4)*np.diag(N)
    sigma=np.sqrt(variance)
    est=posterior_mean(d,sigma,max(d.mean(),1e-3))
    print(name,"posterior norm",np.linalg.norm(est),"mean",est.mean(),"min/max",est.min(),est.max(),
          "noise-subspace error",np.linalg.norm((est-d)@N),
          "task-subspace norm",np.linalg.norm(est-est@N))
    print("posterior quantiles",np.quantile(est,[0,.1,.25,.5,.75,.9,1]))
    if name=="suppression": m=est
    else: p=est
Bn=B.copy(); Bn[absent]+=rs[:,None]*m; Bn[recv]-=p
print("corrected row norms",np.linalg.norm(Bn,axis=1))
print("corrected row means",Bn.mean(1))
for grp in [[0,5,6,9],[3,4,8,11],[1,2,7,10]]:
    X=Bn[grp]-Bn[grp].mean(0)
    print("group",grp,"contrast norms",np.linalg.norm(X,axis=1),"singulars",np.linalg.svd(X,compute_uv=False))
np.savez("/work/posterior_shifts.npz", m=m,p=p,rs=rs,B0=Bn)
```

> **Reviewer note on this step (code): allowed.** Shrinkage estimates computed on weight differences, with no network run.

**Test harness** (ran the program)

~~~~text
suppression coefficients [0.97383876 1.01921327 0.98149576 1.04242783 0.97271025 1.01031413]
coefficient sample variance 0.0008094400684031964 estimated noise variance 0.003041484573695467
coefficient shrinkage 0 shrunk coefficients [1. 1. 1. 1. 1. 1.]
suppression posterior norm 0.8720936141387553 mean 0.04764974876541246 min/max 0.007537949683344675 0.48695728624057766 noise-subspace error 0.4117551592765373 task-subspace norm 0.17100735607351378
posterior quantiles [0.00754 0.0123  0.01869 0.03033 0.05019 0.09195 0.48696]
expansion posterior norm 0.3604826499836086 mean 0.028662168470499745 min/max 0.011124234430661267 0.1102457478494235 noise-subspace error 0.4295131619552059 task-subspace norm 0.12586683701860343
posterior quantiles [0.01112 0.0165  0.01932 0.02549 0.03259 0.04668 0.11025]
corrected row norms [1.19371 1.69853 0.88053 0.92864 1.02078 0.92831 1.01011 1.13254 1.21588
 0.95178 1.34564 1.04154]
corrected row means [-0.03633 -0.0609  -0.01235 -0.02668 -0.02159 -0.01176 -0.0216  -0.02654
 -0.03748 -0.02686 -0.04616 -0.03161]
group [0, 5, 6, 9] contrast norms [0.80059 0.86799 0.58221 0.68861] singulars [1.09636 0.77793 0.6327  0.     ]
group [3, 4, 8, 11] contrast norms [0.57268 0.76945 0.87541 0.75538] singulars [1.13525 0.76157 0.62303 0.     ]
group [1, 2, 7, 10] contrast norms [1.16563 0.83953 0.84585 1.05497] singulars [1.35898 1.22399 0.73956 0.     ]

[passes left 50 of 50; replies left 80 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 11: Astra

The weights do not support class-specific suppression strengths, so I’ll keep one shared correction for all six absent labels. Next I’ll check whether the frozen trunk suggests a different restoration strength for recipient-versus-absent contrasts.

```python
# WHY: Fit only Gram matrices of weights to assess selective contrast restoration; no examples, activations, outputs, or scores are used.
import numpy as np
from scipy.optimize import minimize
W=np.load("/work/source_weights.npz"); G=np.load("/work/geometric_components.npz"); S=np.load("/work/posterior_shifts.npz")
A=W["fc1_w"]; B=S["B0"]; U=G["U"]; Z=G["Z"]; k=float(G["k"])
C=W["conv6_w"].reshape(128,-1)
sc=np.linalg.svd(C,compute_uv=False)
P=np.eye(12)-np.ones((12,12))/12
Ps=[]
for grp,rec in [([0,5,6,9],9),([3,4,8,11],3)]:
    v=np.zeros(12); v[grp]=-1; v[rec]=3; v/=np.linalg.norm(v)
    Pr=np.outer(v,v)
    Pg=np.zeros((12,12)); Pg[np.ix_(grp,grp)]=np.eye(4)-np.ones((4,4))/4
    Ps.extend([Pr,Pg-Pr])
R=np.diag(np.sqrt(k)*sc[:12])
uz,_,vz=np.linalg.svd(Z@R,full_matrices=False)
Zfull=uz@vz@R
np.set_printoptions(precision=4,suppress=True)
for afrac in [0,0.5,1]:
    An=A+afrac*(Zfull-Z)@U.T
    D=P@B@An@U
    for noise in [0.0,0.4,0.7]:
        K=np.diag(np.maximum(sc[:12]**2-noise,0.1))
        def obj(logx):
            x=np.exp(logx)
            L=np.eye(12)+sum((x[i]-1)*Ps[i] for i in range(4))
            E=L@D; H=E.T@E
            scale=np.sum(H*K)/np.sum(K*K)
            return np.sum((H-scale*K)**2)/np.sum(H*H)
        fit=minimize(obj,np.zeros(4),method="L-BFGS-B",bounds=[(np.log(.4),np.log(4))]*4)
        print("A fraction",afrac,"trunk noise",noise,"initial mismatch",obj(np.zeros(4)),
              "fitted mismatch",fit.fun,"multipliers cat(rec,other),dog(rec,other)",np.exp(fit.x))
# Record projectors; no candidate has been evaluated.
np.savez("/work/contrast_projectors.npz", Ps=np.array(Ps),Zfull=Zfull)
```

> **Reviewer note on this step (code): allowed.** The optimizer matches a head-weight Gram to a trunk-weight spectrum, with no behavior data.

**Test harness** (ran the program)

~~~~text
A fraction 0 trunk noise 0.0 initial mismatch 0.42908894961518745 fitted mismatch 0.30463837845571223 multipliers cat(rec,other),dog(rec,other) [1.3621 1.8294 3.7915 2.0435]
A fraction 0 trunk noise 0.4 initial mismatch 0.4168703858436963 fitted mismatch 0.28897435748724537 multipliers cat(rec,other),dog(rec,other) [1.2989 1.8366 3.7846 2.0409]
A fraction 0 trunk noise 0.7 initial mismatch 0.4088145136586801 fitted mismatch 0.2784089470107532 multipliers cat(rec,other),dog(rec,other) [1.2406 1.8429 3.7785 2.0387]
A fraction 0.5 trunk noise 0.0 initial mismatch 0.39224485717138946 fitted mismatch 0.26267888390164673 multipliers cat(rec,other),dog(rec,other) [1.4492 1.6612 3.4184 1.9432]
A fraction 0.5 trunk noise 0.4 initial mismatch 0.37862758756283443 fitted mismatch 0.2459711937868365 multipliers cat(rec,other),dog(rec,other) [1.398  1.67   3.4121 1.9388]
A fraction 0.5 trunk noise 0.7 initial mismatch 0.3694989868153954 fitted mismatch 0.23467811912564346 multipliers cat(rec,other),dog(rec,other) [1.3516 1.6775 3.4067 1.9349]
A fraction 1 trunk noise 0.0 initial mismatch 0.35969240879085596 fitted mismatch 0.23627104887162828 multipliers cat(rec,other),dog(rec,other) [1.4322 1.5152 2.9846 1.8376]
A fraction 1 trunk noise 0.4 initial mismatch 0.3451870148223603 fitted mismatch 0.2193794273894754 multipliers cat(rec,other),dog(rec,other) [1.3878 1.5249 2.9785 1.8318]
A fraction 1 trunk noise 0.7 initial mismatch 0.33542554729132357 fitted mismatch 0.2080550909229644 multipliers cat(rec,other),dog(rec,other) [1.3478 1.5334 2.9731 1.8267]

[passes left 50 of 50; replies left 79 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 12: Astra

I’ll construct a conservative repair: monotone shared output-shift correction, a half-strength rank-12 trunk-Gram adjustment, and half-strength contrast rebalancing. Unaffected readouts will be compensated to preserve their leading linear weight products.

```python
# WHY: Construct the repair from weight statistics and weight-Gram objectives only, then save the required rank-12 factors.
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

W=np.load("/work/source_weights.npz")
A,b,B,c=[W[k].copy() for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
C=W["conv6_w"].reshape(128,-1)
Uc,sc,_=np.linalg.svd(C,full_matrices=False)
U=Uc[:,:12]
Z=A@U
T=np.linalg.qr(Z)[0]
N=np.eye(128)-T@T.T
unaf=np.array([1,2,7,10])
absent=np.array([0,4,5,6,8,11])
recipients=np.array([3,9])
active=np.array([1,2,3,7,9,10])

# Residual-weight noise estimate and separate, shared monotone shifts.
base=B[unaf].mean(0)
dm=(base-B[absent].mean(0))@N
dp=(B[recipients].mean(0)-base)@N
E=(B[unaf]-base)@N
sigma2=np.sum(E*E)/((len(unaf)-1)*np.trace(N))
def nonnegative_shift(d,n):
    sigma=np.sqrt(sigma2*(1/n+1/len(unaf))*np.diag(N))
    scale=max(float(d.mean()),1e-3)
    loc=d-sigma*sigma/scale
    z=loc/sigma
    ratio=np.exp(-0.5*z*z-0.5*np.log(2*np.pi)-log_ndtr(z))
    return loc+sigma*ratio
m=nonnegative_shift(dm,len(absent))
p=nonnegative_shift(dp,len(recipients))
B0=B.copy()
B0[absent]+=m
B0[recipients]-=p
c0=c.copy()
c0[absent]+=c[unaf].mean()-c[absent].mean()
c0[recipients]-=c[recipients].mean()-c[unaf].mean()

# Minimal-distance first-layer Gram balancing, restricted to twelve trunk directions.
Ec=(np.eye(6)-np.ones((6,6))/6)@B[active]@Z
Qe=np.linalg.svd(Ec,full_matrices=False)[2][:5].T
k=np.linalg.norm(Z@Qe)**2/np.linalg.norm(sc[:12,None]*Qe)**2
R=np.diag(np.sqrt(k)*sc[:12])
uz,_,vz=np.linalg.svd(Z@R,full_matrices=False)
Ztarget=uz@vz@R
Zn=Z+0.5*(Ztarget-Z)
An=A+(Zn-Z)@U.T

# Class-space projectors for coarse means and within-group contrasts.
Ps=[]
for grp,recipient in [([0,5,6,9],9),([3,4,8,11],3)]:
    v=np.zeros(12)
    v[grp]=-1
    v[recipient]=3
    v/=np.linalg.norm(v)
    Pr=np.outer(v,v)
    Pg=np.zeros((12,12))
    Pg[np.ix_(grp,grp)]=np.eye(4)-np.ones((4,4))/4
    Ps.extend([Pr,Pg-Pr])
H=np.eye(12)-sum(Ps)
dBc=H@B0@(Z-Zn)@np.linalg.pinv(Zn)
Bc=B0+dBc
cc=c0-dBc@b

# Fit only weight-Gram geometry, then take a conservative half step in log scale.
P=np.eye(12)-np.ones((12,12))/12
D=P@Bc@An@U
trunk_noise=float(np.mean(sc[12:]**2))
K=np.diag(np.maximum(sc[:12]**2-trunk_noise,0.1))
def gram_objective(logx):
    x=np.exp(logx)
    L=np.eye(12)+sum((x[i]-1)*Ps[i] for i in range(4))
    F=L@D
    G=F.T@F
    scale=np.sum(G*K)/np.sum(K*K)
    return float(np.sum((G-scale*K)**2)/np.sum(G*G))
opt=minimize(gram_objective,np.zeros(4),method="L-BFGS-B",
             bounds=[(np.log(.4),np.log(4))]*4,
             options={"ftol":1e-13,"gtol":1e-9,"maxiter":500})
assert opt.success, opt.message
gains=np.exp(0.5*opt.x)
L=np.eye(12)+sum((gains[i]-1)*Ps[i] for i in range(4))
Bn=L@Bc
cn=L@cc

answer={
    "U1": np.asarray(Zn-Z,dtype=np.float64),
    "V1": np.asarray(np.column_stack([U.T,np.zeros(12)]),dtype=np.float64),
    "U2": np.eye(12,dtype=np.float64),
    "V2": np.asarray(np.column_stack([Bn-B,cn-c]),dtype=np.float64)
}
for name,shape in {"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}.items():
    assert answer[name].shape==shape
    assert answer[name].dtype==np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name]))<=1e6
np.savez("/work/answer.npz",**answer)

report={
    "method":"weight-only monotone-shift inference, partial trunk-Gram balancing, protected coarse readouts, partial contrast recoloring",
    "network_evaluations":0,
    "sigma2":float(sigma2),
    "suppression_mean":float(m.mean()),
    "expansion_mean":float(p.mean()),
    "trunk_scale":float(k),
    "trunk_noise":trunk_noise,
    "full_gram_optimum_gains":np.exp(opt.x).tolist(),
    "applied_contrast_gains":gains.tolist(),
    "gram_mismatch_before":gram_objective(np.zeros(4)),
    "gram_mismatch_after":gram_objective(0.5*opt.x),
    "fc1_edit_norm":float(np.linalg.norm(An-A)),
    "fc2_edit_norm":float(np.linalg.norm(Bn-B)),
    "unaffected_leading_product_error":float(np.linalg.norm((Bn[unaf]@An-B[unaf]@A)@U)),
    "unaffected_full_product_relative_change":float(np.linalg.norm(Bn[unaf]@An-B[unaf]@A)/np.linalg.norm(B[unaf]@A)),
    "accuracy_verified":False
}
with open("/work/repair_design.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("fc1 edit rank",np.linalg.matrix_rank(answer["U1"]@answer["V1"]))
print("final output row norms",np.linalg.norm(Bn,axis=1))
print("factor entry maxima",{key:float(np.max(np.abs(value))) for key,value in answer.items()})
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The answer is built from weight-only statistics and a weight-Gram objective, with zero network evaluations.

**Test harness** (ran the program)

~~~~text
{
  "method": "weight-only monotone-shift inference, partial trunk-Gram balancing, protected coarse readouts, partial contrast recoloring",
  "network_evaluations": 0,
  "sigma2": 0.003561052295538433,
  "suppression_mean": 0.04764974876541246,
  "expansion_mean": 0.028662168470499745,
  "trunk_scale": 1.2960683693883281,
  "trunk_noise": 0.23664197996624303,
  "full_gram_optimum_gains": [
    1.380944983930944,
    1.7145917552868966,
    3.4514476536740255,
    1.9640463246464206
  ],
  "applied_contrast_gains": [
    1.1751361554862245,
    1.3094242075381441,
    1.8578072164985326,
    1.4014443708711455
  ],
  "gram_mismatch_before": 0.39810154507022555,
  "gram_mismatch_after": 0.3173868740017554,
  "fc1_edit_norm": 0.8099032215268673,
  "fc2_edit_norm": 2.3700731870634497,
  "unaffected_leading_product_error": 8.93931104423164e-16,
  "unaffected_full_product_relative_change": 0.02658406496145744,
  "accuracy_verified": false
}
fc1 edit rank 12
final output row norms [1.38333038 1.69381708 0.88895539 1.26583441 1.30709325 1.12572789
 1.12637824 1.11819381 1.51573989 1.0390682  1.32765441 1.31185204]
factor entry maxima {'U1': 0.06614558884112615, 'V1': 0.47139857985239947, 'U2': 1.0, 'V2': 0.516572740327533}
Saved /work/answer.npz

[passes left 50 of 50; replies left 78 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 13: Astra

The file is written. Weight diagnostics confirm a rank-12 first-layer edit and preserved leading unaffected weight products. I’ll check the submission format; accuracy remains unverified.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 77 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 14: Astra

Submitting shared-suppression reversal with partial Gram balancing. The construction block confirmed rank 12 and preserved leading unaffected weight products, supporting geometric preservation only. Format passed CHECK; no network evaluations were run, so accuracy gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
