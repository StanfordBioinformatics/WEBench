# Conversation: Find breed confusions without any photos (look-alike mix-ups, third set), case 09

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 43 |
| Test runs used | 32 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-coded a procedural renderer of breed illustrations from appearance traits (coat colour, colour points, ear shape, muzzle, eye colour), 64 fixed variants per breed, and ran all 512 through EXECUTE in 32 passes. It summarised mean logits, mean softmax, winner counts and within-quad double-centred contrasts. Using the public law (self or successor inside a quad, 2-cycles or a 4-cycle), it read off identity for the dog quad and the cat 4-cycle Birman→Siamese→Ragdoll→Persian→Birman, then submitted one-hot S=[0,1,7,3,4,2,5,6].

**Rule check (followed the rules):** All Python blocks either compute on weights only or analyze saved EXECUTE outputs; network outputs were obtained only through EXECUTE. The final map was read from those results and encoded directly, with no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first examine the classifier weights and class relationships, without evaluating the network on any inputs.
```python
# WHY: Inspect weight statistics and output-weight relationships using only supplied weights.
import numpy as np, os
print("W type", type(W))
print("Files", os.listdir("/work"))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(),a.max()],4),
          "mean/std", np.round([a.mean(),a.std()],5))
v=np.asarray(W["fc2_w"])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2 bias", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(v,axis=1))
print("fc2 row cosines", v@v.T / np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)))
print("fc2 centered row cosines")
c=v-v.mean(0)
print(c@c.T / np.outer(np.linalg.norm(c,axis=1),np.linalg.norm(c,axis=1)))
print("fc1 singular values", np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
```


```python
# WHY: Inspect supplied weight statistics and class-head relationships without evaluating any inputs.
import numpy as np, os
print("W type", type(W))
print("Files", os.listdir("/work"))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(), a.max()], 4),
          "mean/std", np.round([a.mean(), a.std()], 5))
v = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 bias", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(v, axis=1))
print("fc2 row cosines", v @ v.T / np.outer(np.linalg.norm(v,axis=1), np.linalg.norm(v,axis=1)))
c = v - v.mean(0)
print("fc2 centered row cosines", c @ c.T / np.outer(np.linalg.norm(c,axis=1), np.linalg.norm(c,axis=1)))
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False)[::8])
```

> **Reviewer note on this step (code): allowed.** Two weight-only blocks that the harness did not run; their content uses only weight statistics.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and class-head relationships without evaluating any inputs.
```python
# WHY: Inspect supplied weight statistics and class-head relationships without evaluating any inputs.
import numpy as np, os
print("W type", type(W))
print("Files", os.listdir("/work"))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(), a.max()], 4),
          "mean/std", np.round([a.mean(), a.std()], 5))
v = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 bias", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(v, axis=1))
print("fc2 row cosines", v @ v.T / np.outer(np.linalg.norm(v,axis=1), np.linalg.norm(v,axis=1)))
c = v - v.mean(0)
print("fc2 centered row cosines", c @ c.T / np.outer(np.linalg.norm(c,axis=1), np.linalg.norm(c,axis=1)))
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False)[::8])
```

> **Reviewer note on this step (code): allowed.** Statistics, cosines and singular values of weights only.

**Test harness** (ran the program)

~~~~text
W type <class 'dict'>
Files ['_public.npz', '_block.py']
conv1_w (32, 3, 3, 5) min/max [-1.2176  1.1651] mean/std [-0.00222  0.29871]
conv1_b (32,) min/max [-0.4976  0.4789] mean/std [-0.03059  0.19693]
conv2_w (64, 32, 5, 3) min/max [-0.1559  0.1785] mean/std [-0.00175  0.03535]
conv2_b (64,) min/max [-2.5481  1.8193] mean/std [0.25526 0.70036]
conv3_w (96, 64, 3, 3) min/max [-0.1728  0.196 ] mean/std [-0.00163  0.04054]
conv3_b (96,) min/max [-1.3057  1.3295] mean/std [0.23057 0.62455]
conv4_w (96, 24, 3, 3) min/max [-0.221   0.1851] mean/std [0.00169 0.0556 ]
conv4_b (96,) min/max [-2.2178  1.791 ] mean/std [-0.26892  0.97875]
conv5_w (128, 96, 1, 7) min/max [-0.069   0.0732] mean/std [-0.00055  0.01374]
conv5_b (128,) min/max [-2.1131  1.7523] mean/std [0.21619 0.78223]
conv6_w (128, 128, 7, 1) min/max [-0.0936  0.0891] mean/std [-0.00181  0.01967]
conv6_b (128,) min/max [-1.4705  2.3936] mean/std [0.49025 0.82899]
attn_q (128,) min/max [-0.1001  0.0871] mean/std [0.01015 0.04457]
fc1_w (128, 128) min/max [-0.1686  0.179 ] mean/std [0.00179 0.05863]
fc1_b (128,) min/max [-0.1095  0.1163] mean/std [0.00706 0.0553 ]
fc2_w (8, 128) min/max [-0.2423  0.1369] mean/std [-0.00729  0.06619]
fc2_b (8,) min/max [-0.103   0.0903] mean/std [-0.00392  0.06314]
fc2 bias [ 0.012  0.09  -0.084 -0.033  0.013 -0.103  0.069  0.006]
fc2 row norms [0.822 0.748 0.78  0.731 0.702 0.736 0.722 0.779]
fc2 row cosines [[ 1.     0.238 -0.284  0.356  0.321 -0.375 -0.152 -0.18 ]
 [ 0.238  1.    -0.132  0.401  0.328 -0.252 -0.251 -0.35 ]
 [-0.284 -0.132  1.    -0.027 -0.347  0.413  0.071  0.131]
 [ 0.356  0.401 -0.027  1.     0.004 -0.375 -0.117 -0.271]
 [ 0.321  0.328 -0.347  0.004  1.    -0.094 -0.219 -0.279]
 [-0.375 -0.252  0.413 -0.375 -0.094  1.     0.186  0.228]
 [-0.152 -0.251  0.071 -0.117 -0.219  0.186  1.     0.445]
 [-0.18  -0.35   0.131 -0.271 -0.279  0.228  0.445  1.   ]]
fc2 centered row cosines [[ 1.     0.119 -0.461  0.254  0.241 -0.536 -0.328 -0.325]
 [ 0.119  1.    -0.285  0.307  0.255 -0.395 -0.441 -0.512]
 [-0.461 -0.285  1.    -0.169 -0.468  0.356 -0.052  0.041]
 [ 0.254  0.307 -0.169  1.    -0.104 -0.534 -0.288 -0.426]
 [ 0.241  0.255 -0.468 -0.104  1.    -0.166 -0.344 -0.375]
 [-0.536 -0.395  0.356 -0.534 -0.166  1.     0.097  0.165]
 [-0.328 -0.441 -0.052 -0.288 -0.344  0.097  1.     0.382]
 [-0.325 -0.512  0.041 -0.426 -0.375  0.165  0.382  1.   ]]
fc1 singular values [2.358 1.051 0.923 0.832 0.744 0.68  0.61  0.541 0.471 0.402 0.344 0.289 0.22  0.164 0.105 0.054]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The head weights suggest cat pairs 2–5 and 6–7, and possibly a four-cycle among the dogs. This does not distinguish mostly-correct from mostly-swapped labels. I’ll check whether those relationships persist through weight-only head products.
```python
# WHY: Compare class geometry through algebraic weight products, not network activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
groups=[[0,1,3,4],[2,5,6,7]]
def report(name,V):
    print("\n",name)
    for ids in groups:
        C=V[ids]-V[ids].mean(0)
        print("units",ids)
        print("norm",np.linalg.norm(C,axis=1))
        print("cos",C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
for name,V in [
    ("fc2",A),
    ("fc2 @ fc1",A@B),
    ("fc2 @ positive(fc1)",A@np.maximum(B,0)),
    ("fc2 @ fc1 weighted by fc2-column norm", (A*np.linalg.norm(A,axis=0))@B),
]:
    report(name,V)
C=A@B
for l in [6,5]:
    K=np.asarray(W[f"conv{l}_w"]).sum((2,3))
    C=C@K
    report(f"signed product through conv{l}",C)
print("\nFirst-layer channel RGB sums")
K=np.asarray(W["conv1_w"])
for i in range(32):
    print(i,"RGB sums",np.round(K[i].sum((1,2)),3),
          "norm",round(np.linalg.norm(K[i]),3),"bias",round(float(W["conv1_b"][i]),3))
```

> **Reviewer note on this step (code): allowed.** Products of weight matrices and summed kernels; no input is involved.

**Test harness** (ran the program)

~~~~text

 fc2
units [0, 1, 3, 4]
norm [0.569 0.519 0.555 0.571]
cos [[ 1.    -0.59  -0.237 -0.229]
 [-0.59   1.    -0.135 -0.191]
 [-0.237 -0.135  1.    -0.614]
 [-0.229 -0.191 -0.614  1.   ]]
units [2, 5, 6, 7]
norm [0.61  0.533 0.559 0.565]
cos [[ 1.    -0.028 -0.533 -0.526]
 [-0.028  1.    -0.449 -0.469]
 [-0.533 -0.449  1.     0.01 ]
 [-0.526 -0.469  0.01   1.   ]]

 fc2 @ fc1
units [0, 1, 3, 4]
norm [0.801 0.704 0.829 0.831]
cos [[ 1.    -0.818 -0.172 -0.099]
 [-0.818  1.     0.014 -0.073]
 [-0.172  0.014  1.    -0.844]
 [-0.099 -0.073 -0.844  1.   ]]
units [2, 5, 6, 7]
norm [0.981 0.792 0.859 0.782]
cos [[ 1.     0.397 -0.806 -0.771]
 [ 0.397  1.    -0.716 -0.724]
 [-0.806 -0.716  1.     0.637]
 [-0.771 -0.724  0.637  1.   ]]

 fc2 @ positive(fc1)
units [0, 1, 3, 4]
norm [0.53  0.401 0.565 0.483]
cos [[ 1.    -0.771 -0.458  0.078]
 [-0.771  1.     0.164 -0.176]
 [-0.458  0.164  1.    -0.804]
 [ 0.078 -0.176 -0.804  1.   ]]
units [2, 5, 6, 7]
norm [0.669 0.435 0.498 0.512]
cos [[ 1.     0.357 -0.786 -0.845]
 [ 0.357  1.    -0.707 -0.628]
 [-0.786 -0.707  1.     0.656]
 [-0.845 -0.628  0.656  1.   ]]

 fc2 @ fc1 weighted by fc2-column norm
units [0, 1, 3, 4]
norm [0.162 0.14  0.168 0.17 ]
cos [[ 1.    -0.806 -0.204 -0.089]
 [-0.806  1.     0.053 -0.107]
 [-0.204  0.053  1.    -0.837]
 [-0.089 -0.107 -0.837  1.   ]]
units [2, 5, 6, 7]
norm [0.197 0.154 0.163 0.161]
cos [[ 1.     0.381 -0.797 -0.779]
 [ 0.381  1.    -0.698 -0.716]
 [-0.797 -0.698  1.     0.63 ]
 [-0.779 -0.716  0.63   1.   ]]

 signed product through conv6
units [0, 1, 3, 4]
norm [2.995 2.775 3.375 3.318]
cos [[ 1.    -0.901 -0.047 -0.101]
 [-0.901  1.    -0.06   0.038]
 [-0.047 -0.06   1.    -0.925]
 [-0.101  0.038 -0.925  1.   ]]
units [2, 5, 6, 7]
norm [4.385 3.445 3.842 3.255]
cos [[ 1.     0.57  -0.88  -0.912]
 [ 0.57   1.    -0.863 -0.808]
 [-0.88  -0.863  1.     0.918]
 [-0.912 -0.808  0.918  1.   ]]

 signed product through conv5
units [0, 1, 3, 4]
norm [5.007 4.734 5.368 5.779]
cos [[ 1.    -0.951 -0.082 -0.011]
 [-0.951  1.     0.13  -0.116]
 [-0.082  0.13   1.    -0.964]
 [-0.011 -0.116 -0.964  1.   ]]
units [2, 5, 6, 7]
norm [8.668 5.812 7.253 6.006]
cos [[ 1.     0.614 -0.896 -0.955]
 [ 0.614  1.    -0.885 -0.785]
 [-0.896 -0.885  1.     0.942]
 [-0.955 -0.785  0.942  1.   ]]

First-layer channel RGB sums
0 RGB sums [ 0.417 -1.906  0.613] norm 1.996 bias -0.105
1 RGB sums [-0.096  0.063 -0.015] norm 2.163 bias -0.009
2 RGB sums [ 0.155 -0.868  0.48 ] norm 2.463 bias 0.05
3 RGB sums [ 0.096 -0.521 -0.327] norm 1.307 bias -0.236
4 RGB sums [ 0.198 -1.787  0.619] norm 1.013 bias -0.116
5 RGB sums [-0.159 -0.247 -0.633] norm 0.382 bias -0.33
6 RGB sums [ 1.014 -0.016  0.058] norm 0.485 bias -0.016
7 RGB sums [-0.56  -0.341 -0.159] norm 0.646 bias -0.142
8 RGB sums [ 0.032 -0.015 -0.093] norm 4.512 bias -0.131
9 RGB sums [-1.684  0.616  0.487] norm 1.832 bias 0.318
10 RGB sums [-1.804  2.818 -1.334] norm 2.075 bias 0.002
11 RGB sums [ 0.367  1.082 -0.628] norm 1.218 bias -0.069
... [1216 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll trace class-related weight directions toward the first-layer filters. These are algebraic summaries, not reconstructed activations or predictions.
```python
# WHY: Compute weight-only class-to-filter paths and summarize their color and spatial structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
for l in (6,5):
    P=P@np.asarray(W[f"conv{l}_w"]).sum((2,3))
R=np.eye(96)
K=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
P=P@R
P=P@np.asarray(W["conv3_w"]).sum((2,3))
P=P@np.asarray(W["conv2_w"]).sum((2,3))
np.save("/work/class_filter_paths.npy",P)
K1=np.asarray(W["conv1_w"])
F=K1.sum((2,3))
for ids in ([0,1,3,4],[2,5,6,7]):
    C=P[ids]-P[ids].mean(0)
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("units",ids)
    print("normalized class-to-conv1 directions\n",C)
    print("DC RGB projections\n",C@F)
    lum=K1.mean(1)
    energy=np.sum(lum**2,axis=(1,2))
    print("luminance-energy projection",C@energy)
    print("color-filter norm projection",C@np.linalg.norm(F,axis=1))
print("First-layer luminance kernels")
for i in range(32):
    print(i, np.round(K1[i].mean(0),2))
```

> **Reviewer note on this step (code): allowed.** Class-to-filter paths are computed from weight products alone.

**Test harness** (ran the program)

~~~~text
units [0, 1, 3, 4]
normalized class-to-conv1 directions
 [[ 0.119 -0.269  0.002  0.099  0.337  0.236  0.092  0.243 -0.082  0.224  0.113  0.142  0.101 -0.167 -0.235  0.106  0.219 -0.179  0.046 -0.032  0.049 -0.05  -0.063  0.072 -0.14
   0.288 -0.25   0.078 -0.008  0.115 -0.238 -0.365]
 [-0.079  0.27   0.022 -0.09  -0.336 -0.218 -0.132 -0.242  0.327 -0.211 -0.143 -0.114 -0.065  0.221  0.187 -0.089 -0.191  0.122 -0.067 -0.004 -0.073  0.071  0.109 -0.014  0.139
  -0.222  0.391 -0.064  0.019 -0.101  0.123  0.256]
 [ 0.225  0.021  0.173  0.005  0.138 -0.046 -0.007 -0.059  0.576  0.045  0.169  0.218  0.064  0.163 -0.08   0.072  0.027 -0.026 -0.065 -0.022 -0.125  0.01   0.106  0.06   0.1
   0.001  0.372  0.071 -0.082  0.019 -0.426 -0.251]
 [-0.209 -0.013 -0.156 -0.011 -0.12   0.025  0.025  0.044 -0.603 -0.047 -0.126 -0.197 -0.073 -0.16   0.096 -0.07  -0.04   0.055  0.064  0.038  0.115 -0.019 -0.111 -0.081 -0.08
  -0.04  -0.377 -0.067  0.062 -0.025  0.416  0.271]]
DC RGB projections
 [[-0.566  0.298 -0.648]
 [ 0.569 -0.291  0.505]
 [-0.131  0.26  -0.166]
 [ 0.116 -0.224  0.223]]
luminance-energy projection [-1.173  2.352  3.051 -3.12 ]
color-filter norm projection [ 2.609 -2.503  1.938 -1.701]
units [2, 5, 6, 7]
normalized class-to-conv1 directions
 [[-0.04   0.313  0.155 -0.099 -0.163 -0.236 -0.066 -0.265  0.389 -0.24  -0.155  0.141  0.027  0.238  0.08  -0.081 -0.039  0.05  -0.016  0.013 -0.114  0.065  0.11   0.063  0.281
  -0.11   0.483  0.049  0.004 -0.104 -0.099  0.039]
 [-0.273  0.231 -0.061 -0.112 -0.275 -0.183 -0.018 -0.187 -0.382 -0.264 -0.288 -0.095 -0.051  0.014  0.176 -0.156 -0.032  0.127  0.081  0.079  0.042  0.017 -0.032 -0.048  0.143
  -0.124 -0.034 -0.034  0.077 -0.134  0.386  0.316]
 [ 0.223 -0.355 -0.053  0.126  0.267  0.256  0.043  0.264  0.131  0.325  0.266 -0.002  0.035 -0.115 -0.17   0.164  0.071 -0.112 -0.044 -0.073  0.027 -0.048 -0.024  0.005 -0.277
   0.172 -0.197  0.001 -0.053  0.153 -0.242 -0.274]
 [ 0.115 -0.314 -0.097  0.128  0.245  0.261  0.067  0.297 -0.282  0.279  0.248 -0.095 -0.021 -0.231 -0.122  0.109  0.013 -0.088 -0.018 -0.025  0.089 -0.06  -0.097 -0.043 -0.257
   0.105 -0.44  -0.033 -0.031  0.13  -0.018 -0.105]]
DC RGB projections
 [[ 0.799 -0.209  0.466]
 [ 0.87  -0.485  0.765]
 [-1.006  0.453 -0.774]
 [-1.005  0.339 -0.664]]
luminance-energy projection [ 2.96  -1.193 -0.462 -2.433]
color-filter norm projection [-1.237 -2.903  2.731  1.984]
First-layer luminance kernels
0 [[-0.24  0.18 -0.05  0.23 -0.35]
 [-0.15 -0.02  0.33  0.02 -0.25]
 [-0.   -0.03 -0.08  0.07  0.05]]
1 [[-0.29  0.48  0.32  0.05 -0.1 ]
 [ 0.06  0.15 -0.09 -0.15 -0.21]
 [ 0.26 -0.02 -0.35 -0.2   0.08]]
2 [[ 0.32  0.13 -0.03  0.13  0.25]
 [-0.33 -0.36 -0.24  0.29 -0.18]
 [-0.11 -0.11  0.38  0.05 -0.27]]
3 [[ 0.15 -0.07  0.04 -0.01 -0.05]
 [-0.03  0.18  0.22 -0.15 -0.01]
 [ 0.02 -0.08 -0.15 -0.07 -0.23]]
4 [[ 0.05 -0.07 -0.04 -0.02 -0.02]
 [ 0.05 -0.14  0.06 -0.11 -0.  ]
 [ 0.01  0.06 -0.06 -0.04 -0.05]]
5 [[-0.06 -0.03 -0.01 -0.07  0.03]
 [-0.01  0.01
... [2804 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll create a fixed bank of procedural breed illustrations using general appearance traits. They are not photographs, so their outputs will be only indirect evidence. I won’t optimize or revise them against the network.
```python
# WHY: Build a fixed, independently specified probe bank from breed appearance traits.
# No network is evaluated here, and no parameters depend on network responses.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
Path("/work/probes").mkdir(exist_ok=True)
N=160
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
breeds=["Basset Hound","Beagle","Birman","English Cocker Spaniel",
        "English Setter","Persian","Ragdoll","Siamese"]

def noise(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-8)

def render(j,seed):
    r=np.random.default_rng(seed)
    cat=j in (2,5,6,7)
    bgidx=r.integers(0,4)
    bg=np.array([[.45,.51,.32],[.63,.58,.49],[.35,.39,.43],[.76,.73,.68]])[bgidx]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=noise(r,12)[...,None]*.075+noise(r,2)[...,None]*.018
    im+=(Y-.5)[...,None]*r.uniform(-.15,.15)
    # Fixed nuisance distribution: portraits and upper-body views, mild pose and illumination.
    portrait=(seed%4==0)
    scale=r.uniform(.86,1.12)*(1.17 if portrait else 1.)
    cx=r.uniform(.43,.57); cy=r.uniform(.36,.45)
    theta=r.uniform(-.13,.13)
    xx=((X-cx)*np.cos(theta)+(Y-cy)*np.sin(theta))/scale
    yy=(-(X-cx)*np.sin(theta)+(Y-cy)*np.cos(theta))/scale
    light=r.uniform(-.22,.22)
    fine=noise(r,.45); med=noise(r,1.2); coarse=noise(r,4)
    longfur=cat and j!=7 or j in (3,4)
    fur=gaussian_filter(r.normal(size=(N,N)),(2.2 if longfur else .55,.4))
    fur=fur/(fur.std()+1e-8)
    edge=noise(r,1.3)*(.007 if longfur else .0018)
    white=np.array([.86,.83,.77])*r.uniform(.94,1.08)
    black=np.array([.085,.075,.068])*r.uniform(.7,1.4)
    tan=np.array([.57,.35,.17])*r.uniform(.8,1.22)
    cream=np.array([.79,.71,.56])*r.uniform(.94,1.07)
    point=np.array([.20,.145,.12])
    if r.random()<.35:
        point=np.array([.33,.34,.35])
    point*=r.uniform(.7,1.25)
    if j==5:
        pc=r.integers(0,5)
        base=[white,np.array([.57,.58,.58]),np.array([.73,.48,.27]),
              np.array([.37,.34,.32]),np.array([.77,.70,.58])][pc]
    elif j==3:
        cc=r.integers(0,5)
        base=[np.array([.62,.37,.14]),black,np.array([.75,.54,.29]),
              np.array([.26,.16,.10]),white][cc]
    else:
        base=cream if cat else white
    def blend(a,color,texture=.025,shade=None):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        else: c=c.copy()
        c+=(texture*(.55*fur+.3*fine+.15*med))[...,None]
        if shade is not None: c*=shade[...,None]
        a=np.clip(a,0,1)
        im=im*(1-a[...,None])+c*a[...,None]
    def ell(dx,dy,rx,ry,soft=.009):
        d=np.sqrt(((xx-dx)/rx)**2+((yy-dy)/ry)**2)
        return np.clip((1-d+edge)/soft+.5,0,1),d
    # Torso, chest and paws.
    body,bod=ell(0,.36,.19 if cat else .22,.33)
    bc=np.broadcast_to(base,(N,N,3)).copy()
    if j in (0,1):
        bc[:]=white
        saddle=(np.abs(xx)>.105)|(yy>.50)
        bc[saddle]=black
        bc[(np.abs(xx)>.15)&(yy<.24)]=tan
    if j==4:
        bc[:]=white
        fleck=noise(r,.5)>.65
        bc[fleck]=black
        patch=noise(r,8)>1.1
        bc[patch]=black
    blend(body,bc,.04 if longfur else .018,1-.16*np.minimum(bod,1)**2+light*xx)
    if cat and j in (2,6,7):
        chest,_=ell(0,.23,.14,.20)
        blend(chest*.85,white if j in (2,6) else cream,.03)
    for side in (-1,1):
        paw,_=ell(side*.105,.56,.055,.105)
        blend(paw,white if j in (0,1,2,4,6) else base,.025)
    # Head shape and coat.
    if cat:
        rx,ry={2:(.164,.173),5:(.184,.166),6:(.174,.183),7:(.139,.175)}[j]
    else:
        rx,ry={0:(.164,.195),1:(.163,.174),3:(.147,.178),4:(.145,.197)}[j]
    if cat:
        # Triangular pointed ears, with rounded silhouettes from signed edge softness.
        for side in (-1,1):
            ecx=side*rx*.75
            ey=-ry*.70
            h=ry*(.73 if j==7 else .60)
            width=rx*(.55 if j==7 else .49)
            t=(yy-(ey-h))/h
            ear=np.clip((np.minimum(t,1-t)*2*width-np.abs(xx-ecx)+edge)/.006+.5,0,1)
            ear*=((t>=0)&(t<=1))
            blend(ear,point if j!=5 else base,.028)
            inner=np.clip((np.minimum(t-.22,.92-t)*1.4*width-np.abs(xx-ecx))/.008+.5,0,1)
            inner*=((t>.22)&(t<.92))
            blend(inner*.5,np.array([.48,.32,.30]),.012)
    else:
        for side in (-1,1):
            ex=side*rx*.97
            ecy={0:.10,1:.025,3:.10,4:.075}[j]
            ery={0:.24,1:.135,3:.23,4:.17}[j]
            erx={0:.064,1:.074,3:.085,4:.067}[j]
            ear,ed=ell(ex,ecy,erx,ery)
            ecolor=tan*.76 if j in (0,1) else (base*.7 if j==3 else black)
            blend(ear,ecolor,.065 if j in (3,4) else .025,
                  1-.20*np.minimum(ed,1)**2)
    head,hd=ell(0,0,rx,ry)
    if cat and j==7:
        taper=1-.29*np.clip(yy/ry,0,1)
        hd=np.sqrt((xx/(rx*taper))**2+(yy/ry)**2)
        head=np.clip((1-hd+edge)/.01+.5,0,1)
    hc=np.broadcast_to(base,(N,N,3)).copy()
    if j in (2,6,7):
        hc[:]=cream if j==7 else white
        mask=np.exp(-((xx/(rx*.85))**2+((yy+.006)/(ry*.79))**2)*1.25)
        mask=np.clip(mask*1.9,0,1)
        if j==6:
            blaze=np.clip((.016+.43*np.maximum(yy+ry*.45,0)-np.abs(xx))/.018+.5,0,1)
            mask*=1-blaze*(.85 if seed%5 else .35)
        hc=hc*(1-mask[...,None])+point*mask[...,None]
    if j in (0,1):
        hc[:]=tan
        # A white blaze broadens into the muzzle; dark temples flank it.
        dark=(np.abs(xx)>rx*.64)&(yy<.035)
        hc[dark]=black*.85+tan*.15
        blaze=np.clip((.019+.35*np.maximum(yy+.025,0)-np.abs(xx))/.014+.5,0,1)
        hc=hc*(1-blaze[...,None])+white*blaze[...,None]
    if j==4:
        hc[:]=white
        spots=(noise(r,.6)>.9)
        hc[spots]=black*.9+white*.1
        patch=((xx+rx*.51)**2/(rx*.48)**2+(yy+.012)**2/(ry*.6)**2)<1
        hc[patch]=black
        if seed%3==0:
            hc[(np.abs(xx)>rx*.55)&(yy<0)]=tan*.65
    shade=1-.23*np.minimum(hd,1)**2+light*(xx/rx)*.28
    blend(head,hc,.052 if longfur else .018,shade)
    # Muzzle: rounded cat cheeks, broad hound snout, longer setter snout.
    my=.070 if cat else (.105 if j in (0,4) else .081)
    mrx=.081 if cat else (.087 if j in (0,1) else .073)
    mry=.047 if cat else .074
    if j==5: my=.052; mrx=.078; mry=.047
    mc=(point*.80 if j in (2,7) else
        white if j in (0,1,4,6) else base*.95)
    for side in (-1,1):
        muzzle,md=ell(side*mrx*.30,my,mrx*.67,mry)
        blend(muzzle,mc,.017,1-.12*np.minimum(md,1)**2)
    # Eyes, eyelids, irises and highlights.
    ey=-.018 if cat else -.010
    ex=rx*(.48 if cat else .47)
    for side in (-1,1):
        erx=.027 if cat else .021
        ery=.019 if cat else (.014 if j==0 else .017)
        eye,ed=ell(side*ex,ey,erx*1.18,ery*1.3,.04)
        blend(eye,np.array([.085,.075,.07]),.002)
        iris,idd=ell(side*ex,ey,erx*.86,ery*.91,.05)
        ic=np.array([.21,.51,.72]) if j in (2,6,7) else (np.array([.65,.45,.16]) if cat else np.array([.28,.18,.10]))
        blend(iris,ic,.006,1-.3*np.minimum(idd,1)**2)
        pupil,_=ell(side*ex,ey,erx*(.23 if cat else .48),ery*.83,.06)
        blend(pupil,np.array([.025,.022,.020]),0)
        glint,_=ell(side*ex-.006,ey-.006,.004,.004,.15)
        blend(glint,np.array([.94,.94,.91]),0)
        if j==0:
            lid=np.exp(-((yy-(ey+.019))/.006)**2-((xx-side*ex)/.030)**4)
            blend(lid*.65,np.array([.43,.27,.23]),.002)
    # Nose and mouth.
    ny=my-.009 if cat else my+.013
    nose,_=ell(0,ny,.023 if cat else .034,.015 if cat else .024,.04)
    nc=np.array([.47,.28,.27]) if j in (5,6) else np.array([.06,.045,.04])
    blend(nose,nc,.004)
    mouth=np.exp(-(xx/.0035)**2-((yy-(ny+.019))/.022)**4)
    blend(mouth*.72,np.array([.09,.07,.065]),.001)
    if cat:
        for side in (-1,1):
            for q in range(3):
                line_y=my+.015+q*.012+side*xx*(q-1)*.15
                line=np.exp(-((yy-line_y)/.0011)**2)
                line*=((side*xx>.025)&(side*xx<.15))
                blend(line*.30,white,0)
    im*=r.uniform(.87,1.12)
    im+=r.normal(0,.006,(N,N,3))
    im=np.clip(im,0,1)
    # Anti-aliased reduction, followed by a fixed range of optical softness.
    im=gaussian_filter(im,(.55,.55,0))
    coords=np.meshgrid(np.linspace(.75,N-1.75,64),np.linspace(.75,N-1.75,64),indexing="ij")
    small=np.stack([map_coordinates(im[:,:,c],coords,order=1) for c in range(3)],axis=0)
    small=gaussian_filter(small,(0,r.uniform(.10,.40),r.uniform(.10,.40)))
    return ((small-.5)/.25).astype(np.float32)

bank=np.stack([[render(j,37001+k*101) for k in range(64)] for j in range(8)])
np.save("/work/probes/all.npy",bank)
for b in range(32):
    # Each execution batch has two fixed variants from every breed.
    batch=bank[:,2*b:2*b+2].reshape(16,3,64,64)
    np.save(f"/work/probes/batch{b:02d}.npy",batch)
np.save("/work/probes/breeds.npy",np.array(breeds))
print("Saved fixed bank",bank.shape,"range",bank.min(),bank.max())
print("Batch ordering: two images each of units 0,1,2,3,4,5,6,7.")
# Text-only geometry check; this does not inspect network behavior.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    print("\n",breeds[j],"(illustration luminance)")
    z=(bank[j,0].mean(0)*.25+.5).reshape(32,2,32,2).mean((1,3))
    for row in z: print("".join(chars[np.clip((row*9).astype(int),0,9)]))
```

> **Reviewer note on this step (code): allowed.** Procedural probe images are rendered with no network evaluation and no tuning to behavior.

**Test harness** (ran the program)

~~~~text
Saved fixed bank (8, 64, 3, 64, 64) range -2.0 2.0
Batch ordering: two images each of units 0,1,2,3,4,5,6,7.

 Basset Hound (illustration luminance)
--------:::::::::::::::------:::
---=----:::::::::-::::::-----:::
--------:::-:---:--::::------:::
----------------:::::::-----::::
-------------------::::------:::
------------------::::--------::
------------------::::--------::
----=---------------::-----=----
========----:==::----::---==----
==========-::=+::.::--------==--
=========:..:-+::..:-:----------
========-:..--*-:. ::----------=
========-: .:-*-:. ::-----------
=======-:: ..-*=:. ::-----------
=======-::..-+**=::::-----------
---===--::::=****-:::-----------
--------::::=*.:*-:::-----------
::------::::-*=+*-:::-----------
::::----::::=**+**:::-----------
:::::---::::=*****:::--==-------
:::::----:::=*****::::====------
:::::----:::=*****-:.:-===------
.::::----...-*****-  .-===------
:::::----.  -*****-  .=====-----
::::-----:  .*****-  .=====-----
::::----=-  .*****+  .======----
--------=-  :******* :=======---
----------..**=-.-**-:-======---
----------::**=  -**=:-----=====
-::::------:**+  :#*=::-----====
-::::-------**+   **=::------===
::::::------+*:   :=:::::----===

 Beagle (illustration luminance)
--------:::::::::::::::------:::
---=----:::::::::-::::::-----:::
--------:::-:---:--::::------:::
----------------:::::::-----::::
-------------------::::------:::
------------------::::--------::
------------------::::--------::
----=---------------::-----=----
========-------::----::---==----
==========--:-=:::::--------==--
=========--::-+::..:-:----------
========-:..--*-:..::----------=
========:: .:-*-:. ::-----------
=======-:: ..-*+:. ::-----------
=======-::..-***+::::-----------
---===--::::=*-=*-:::-----------
--------::::=*:=*::::-----------
::------:::.=**+++ :------------
::::----::: +***** :------------
:::::---::: +*****...--==-------
:::::----:. -*****.  :====------
:::::----.  -*****-  :-===------
.::::----.  -*****-  .-===------
:::::----.  -*****-  .=====-----
::::-----:  .*****-  .=====-----
::::----=-  .*****+  .======----
--------=-  :******* :=======---
----------..**=-.-**-:-======---
----------::**=  -**=:-----=====
-::::------:**+  :#*=::-----====
-::::-------**+   **=::------===
::::::------+*:   :=:::::----===

 Birman (illustration luminance)
--------:::::::::::::::------:::
---=----:::::::::-::::::-----:::
--------:::-:---:--::::------:::
----------------:::::::-----::::
-------------------::::------:::
------------------::::--------::
------------------::::--------::
----=-----:-----:.::::-----=----
========-:..:---.:.:-::---==----
========-:::-----:::--------==--
=========---:...:----:----------
========---:.....:-------------=
========---:.....:--------------
=======----.......--------------
=======----:..  .:--------------
---===---:--:.  .---------------
--------:::--..::==-------------
::------:::++=--=*+-------------
::::----:::+*******=------------
:::::---::-********=---==-------
:::::------
... [5939 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll run the first fixed illustration batch. Each consecutive pair represents one listed breed, in index order.
```execute
{"networks":["source"],"inputs":"/work/probes/batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.0965118408203125, 1.3990720510482788, -4.61986780166626, 3.800499439239502, 1.6056334972381592, -6.018992900848389, -3.085644245147705, -4.954054832458496], [4.319535732269287, 1.863928198814392, -4.622772693634033, 2.082817316055298, 3.524357795715332, -4.331377983093262, -4.5555338859558105, -5.241942882537842], [4.88292121887207, 1.5299476385116577, -4.800697326660156, 3.22841739654541, 2.122333526611328, -5.575564384460449, -3.239739179611206, -5.0231852531433105], [4.276073455810547, 1.5769531726837158, -4.714683532714844, 1.7845326662063599, 3.712498903274536, -4.216926097869873, -4.598981857299805, -5.316043376922607], [-4.686055660247803, -4.521467685699463, 1.288820743560791, -2.951390504837036, -3.7258880138397217, 0.8139397501945496, 3.610211133956909, 4.12583065032959], [-5.977798938751221, -6.261809825897217, 2.622195243835449, -5.055245399475098, -3.8440349102020264, 2.764155387878418, 3.741950750350952, 4.9270806312561035], [-0.7687355279922485, 0.8728080987930298, -0.9251881837844849, -0.06806289404630661, 0.9181132912635803, -0.39081859588623047, -0.5967519879341125, -0.7025055289268494], [3.705355405807495, 0.4201408326625824, -1.0544629096984863, 3.027414560317993, 0.165387362241745, -3.7017760276794434, -3.8889477252960205, -4.0410003662109375], [5.343568801879883, 2.3661317825317383, -5.738667011260986, 3.106074333190918, 3.4160726070404053, -6.055272579193115, -4.700464725494385, -5.800272464752197], [3.498133420944214, 3.3223392963409424, -4.8034820556640625, 1.487491250038147, 4.4764204025268555, -4.176159381866455, -5.420664310455322, -5.607118606567383], [-2.435040235519409, -1.6815847158432007, 0.9479469060897827, -0.9284960627555847, -1.5893710851669312, 0.735160231590271, 1.251283884048462, 1.7455369234085083], [-3.3784687519073486, -0.4420486390590668, 2.7725648880004883, -1.5581365823745728, -0.41230401396751404, 3.1011123657226562, -0.7608410716056824, -1.640364170074463], [-0.4645923674106598, -0.2710317075252533, -1.4095593690872192, -0.3740372657775879, 0.2730695605278015, -0.8201667666435242, 0.2768024206161499, -0.13734732568264008], [-0.5541896224021912, 0.5592450499534607, -0.36321938037872314, -0.9796257019042969, 2.1024160385131836, 0.6629518866539001, -2.407642364501953, -3.0852484703063965], [-4.840372085571289, -4.912777423858643, 1.7160662412643433, -2.971967935562134, -4.078311443328857, 1.1142339706420898, 3.7054243087768555, 4.450007438659668], [-5.571751594543457, -6.063849449157715, 2.2964401245117188, -4.645263671875, -3.762657403945923, 2.366821527481079, 3.6812400817871094, 4.716922760009766]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 7: Astra

This batch separates many cat-like and dog-like drawings, but several breed distinctions are ambiguous. I’ll continue with the unchanged probe bank.
```execute
{"networks":["source"],"inputs":"/work/probes/batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.380935192108154, 1.3384500741958618, -4.4579033851623535, 3.8466172218322754, 1.8508381843566895, -5.890074729919434, -3.6978275775909424, -5.247517108917236], [5.349331855773926, 1.2464773654937744, -3.9345884323120117, 4.412293434143066, 1.12406325340271, -6.3171539306640625, -3.7151243686676025, -5.0611796379089355], [4.891302108764648, 1.3528512716293335, -4.27581787109375, 3.270451068878174, 2.0386123657226562, -5.229782581329346, -3.5361807346343994, -4.937077045440674], [4.664097785949707, 1.5083099603652954, -3.7758636474609375, 3.589390993118286, 1.544231653213501, -5.468903064727783, -3.511118173599243, -4.65958833694458], [-1.8521908521652222, -1.055676817893982, 0.40388697385787964, -0.9465192556381226, -0.5252752304077148, 0.9006790518760681, 0.6317847967147827, 0.7300783395767212], [-2.8413960933685303, -3.153599977493286, 0.9371556043624878, -1.1298596858978271, -2.7433459758758545, 0.4763253331184387, 2.4290201663970947, 2.712954044342041], [2.4347941875457764, -0.34800460934638977, -0.3963383436203003, 3.712803602218628, -1.4438390731811523, -3.455671787261963, -1.8748090267181396, -2.5667684078216553], [-1.5646740198135376, 2.3987932205200195, -0.060216907411813736, 0.14750006794929504, 1.7209584712982178, 0.3413296043872833, -2.895387887954712, -3.046876907348633], [4.489629745483398, 2.777189254760742, -5.214143753051758, 2.5456817150115967, 3.910496473312378, -5.187037467956543, -5.131017684936523, -5.719935894012451], [6.461228370666504, 2.753591537475586, -6.327901840209961, 3.819622278213501, 3.849649429321289, -7.232544898986816, -5.834321975708008, -6.7889018058776855], [-0.07711154222488403, -0.9690285921096802, 1.232454538345337, 1.4849238395690918, -1.8718353509902954, -0.5498028993606567, -0.10077273100614548, -0.4620661735534668], [-1.6890336275100708, -0.1327209174633026, 0.47252190113067627, 0.010032553225755692, -0.12346271425485611, 0.7075517177581787, -0.39898768067359924, -0.20036742091178894], [-0.2501727342605591, 1.4417527914047241, -0.8062134981155396, 0.33801335096359253, 1.5855265855789185, -0.23769406974315643, -1.8858819007873535, -2.187906265258789], [0.41221943497657776, 0.7194570302963257, -0.6593402028083801, 1.4412715435028076, 0.45381230115890503, -0.9607933163642883, -1.325740098953247, -1.7400074005126953], [-1.4531865119934082, -1.384106993675232, 0.47112202644348145, -0.08065392822027206, -1.4093540906906128, 0.09633040428161621, 1.199911117553711, 1.072390079498291], [-1.5449421405792236, -2.1852848529815674, 0.4109271168708801, 0.08205216377973557, -2.265533447265625, -0.4418033957481384, 1.9139575958251953, 1.669295310974121]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 8: Astra

I’ll collect the next fixed variants.
```execute
{"networks":["source"],"inputs":"/work/probes/batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.306793689727783, 1.5676065683364868, -5.332193374633789, 4.556449890136719, 1.997273325920105, -7.067803382873535, -4.17067289352417, -6.139140605926514], [5.652884006500244, 1.3784092664718628, -4.803385257720947, 4.635724067687988, 1.3946692943572998, -6.807852268218994, -3.385410785675049, -5.39375114440918], [4.808213233947754, 1.4753055572509766, -4.547482967376709, 2.9632322788238525, 2.3381507396698, -5.164306640625, -3.6015117168426514, -5.0616888999938965], [5.132547378540039, 1.2936363220214844, -4.518813133239746, 4.020296573638916, 1.416327953338623, -6.093140602111816, -3.024078607559204, -4.947906494140625], [-4.850703716278076, -4.961636066436768, 1.7065657377243042, -2.8841211795806885, -4.233397960662842, 1.0058832168579102, 3.843986749649048, 4.4987711906433105], [-2.427196979522705, -2.740590810775757, 0.6988582015037537, -0.8395862579345703, -2.5837771892547607, 0.04342484474182129, 2.461167812347412, 2.3447511196136475], [3.721047878265381, 0.09523442387580872, -2.131708860397339, 4.560065269470215, -1.218890905380249, -5.675329208374023, -1.5724093914031982, -2.945894718170166], [3.8127574920654297, 0.2750377655029297, -2.540703773498535, 5.584848403930664, -1.5024900436401367, -6.579718112945557, -1.3632800579071045, -3.177706241607666], [5.43089485168457, 2.7477753162384033, -5.838273048400879, 3.437213182449341, 3.506133556365967, -6.4324564933776855, -4.743113994598389, -5.9691162109375], [5.58544921875, 2.300579786300659, -5.552799224853516, 3.6146206855773926, 3.131852388381958, -6.3728156089782715, -4.716916084289551, -5.887475967407227], [-0.5510383248329163, -0.06790167093276978, -0.16043859720230103, 0.6655515432357788, -0.3454856872558594, -0.5226970911026001, 0.07567735761404037, -0.09699619561433792], [-0.4778657853603363, -0.8353570699691772, 0.44621437788009644, 1.4752994775772095, -1.7266770601272583, -1.0800458192825317, 0.8089935183525085, 0.40214335918426514], [-1.7789676189422607, -2.1636457443237305, -0.06701512634754181, -0.1692861020565033, -2.2023775577545166, -0.7173269987106323, 2.431741714477539, 1.6926195621490479], [2.458116292953491, 1.0284106731414795, -2.5812528133392334, 2.2902612686157227, 1.153006672859192, -3.167470693588257, -1.8421882390975952, -2.8245034217834473], [-5.394283294677734, -5.650295734405518, 1.6517740488052368, -3.161076068878174, -4.681969165802002, 0.984566867351532, 4.431974411010742, 4.979589462280273], [-2.431791067123413, -2.9070165157318115, 0.623396098613739, -0.6573624014854431, -2.796279191970825, -0.14995133876800537, 2.69173526763916, 2.4056477546691895]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 82 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 9: Astra

I’ll run the next pre-generated batch, without changing the illustrations.
```execute
{"networks":["source"],"inputs":"/work/probes/batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.906439304351807, 1.4693448543548584, -4.405025959014893, 4.318296909332275, 1.0129504203796387, -6.4521379470825195, -2.6375274658203125, -4.703402519226074], [4.961000919342041, 2.1123743057250977, -5.039020538330078, 2.9962666034698486, 3.314490556716919, -5.3534626960754395, -4.634521961212158, -5.571979999542236], [4.2432780265808105, 1.5393540859222412, -4.188392162322998, 3.731598377227783, 1.0063902139663696, -5.860550403594971, -2.063369035720825, -4.161211967468262], [4.0087504386901855, 2.162816286087036, -4.682602405548096, 2.255427360534668, 3.2280802726745605, -4.5112528800964355, -3.9486632347106934, -4.809655666351318], [-5.277719020843506, -5.251732349395752, 1.6402732133865356, -3.2551655769348145, -4.355239391326904, 1.0075149536132812, 4.111849308013916, 4.741281509399414], [-4.128257751464844, -4.484929084777832, 1.2825335264205933, -3.67805814743042, -2.4235687255859375, 1.7395350933074951, 2.778611421585083, 3.2395777702331543], [1.129997968673706, -0.9945765733718872, 0.0314260870218277, 2.1439924240112305, -1.736441731452942, -2.115067720413208, -0.06756601482629776, -0.5659794211387634], [2.7471561431884766, 0.8129043579101562, -1.472628116607666, 2.4114112854003906, 0.6501263976097107, -3.057511568069458, -2.6813595294952393, -3.0961756706237793], [5.671238422393799, 2.5385258197784424, -5.894547939300537, 3.429636240005493, 3.3677148818969727, -6.5267109870910645, -4.837955474853516, -6.075932502746582], [6.3351521492004395, 4.057461738586426, -7.77353048324585, 3.2030513286590576, 6.223216533660889, -7.174593925476074, -7.738681316375732, -8.269416809082031], [-0.8623114824295044, -1.8422696590423584, 1.4169554710388184, 0.08276482671499252, -2.2808024883270264, -0.01449933648109436, 0.9302642941474915, 0.894034743309021], [0.8280060887336731, -0.38821637630462646, 0.2637979984283447, 1.067108392715454, -0.5851372480392456, -0.7156199216842651, -0.7253621220588684, -1.2088793516159058], [-0.17054587602615356, -0.4122673571109772, -1.2070337533950806, 0.7112055420875549, -0.6126132607460022, -1.5528664588928223, 1.0541080236434937, -0.010405609384179115], [0.5539523363113403, 1.9358983039855957, -1.6225924491882324, 0.5039555430412292, 2.550377130508423, -0.9457412958145142, -2.9586410522460938, -3.395594358444214], [-5.26693868637085, -5.327685356140137, 1.5412893295288086, -3.0294241905212402, -4.4993367195129395, 0.8371598720550537, 4.293745040893555, 4.7798991203308105], [-3.509197473526001, -3.6994168758392334, 0.801987886428833, -3.0367307662963867, -1.9466378688812256, 1.3885507583618164, 2.3737785816192627, 2.6339924335479736]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 10: Astra

I’ll run fixed variants 8–9 of each breed.
```execute
{"networks":["source"],"inputs":"/work/probes/batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.267962455749512, 1.4457409381866455, -4.811555862426758, 4.199398517608643, 1.5236880779266357, -6.409907341003418, -3.032029867172241, -5.160767555236816], [5.351756572723389, 1.7230314016342163, -4.971374034881592, 3.4168806076049805, 2.7116129398345947, -5.7223124504089355, -4.206815719604492, -5.630599021911621], [4.415809631347656, 1.3151531219482422, -4.249917984008789, 3.430767297744751, 1.3987032175064087, -5.416758060455322, -2.3854572772979736, -4.372700214385986], [4.295686721801758, 1.6321744918823242, -4.497514247894287, 2.6247990131378174, 2.544132709503174, -4.723701000213623, -3.3593263626098633, -4.746488094329834], [-2.1427011489868164, -2.0927491188049316, 0.5099809169769287, -0.5069227814674377, -2.2682366371154785, -0.21645097434520721, 2.2287943363189697, 1.9750946760177612], [-3.857227087020874, -3.7293877601623535, 1.4230310916900635, -3.0901296138763428, -2.2717702388763428, 1.7450792789459229, 2.2739031314849854, 3.0052690505981445], [2.9246647357940674, -0.08217206597328186, -1.9346429109573364, 3.543990135192871, -1.2305355072021484, -4.75608491897583, -0.6310259103775024, -2.07877779006958], [3.5615525245666504, 0.762629508972168, -2.523545980453491, 2.8995795249938965, 0.7781408429145813, -4.150820255279541, -2.5693359375, -3.4395906925201416], [6.46059513092041, 2.8686232566833496, -6.831824779510498, 3.742002248764038, 4.061660289764404, -7.363153457641602, -5.717947006225586, -6.902011871337891], [4.206236362457275, 2.465557813644409, -5.019559860229492, 2.303633451461792, 3.540771484375, -4.794405937194824, -4.318976879119873, -5.100857257843018], [-0.12406092137098312, 0.18973983824253082, -0.4137214422225952, 0.8622559309005737, -0.06577374041080475, -0.8368362188339233, -0.2516489624977112, -0.4615062177181244], [1.6709429025650024, 0.37555500864982605, -0.732963502407074, 2.0635366439819336, -0.0781564936041832, -2.116633892059326, -1.37581467628479, -1.9350106716156006], [0.7183738350868225, 1.2346420288085938, -1.5211405754089355, 1.206586480140686, 1.0722795724868774, -1.5734171867370605, -1.1534514427185059, -1.800424575805664], [-1.2298318147659302, 0.2600440979003906, 0.023341581225395203, -0.764671802520752, 0.6572307348251343, 0.7229170203208923, -0.7448545694351196, -0.8499146699905396], [-2.5479965209960938, -2.4377527236938477, 1.058508276939392, -0.8911557793617249, -2.547287702560425, 0.2582462728023529, 2.164729118347168, 2.3892364501953125], [-3.444056749343872, -2.9748098850250244, 1.0172104835510254, -2.9672677516937256, -1.4220064878463745, 1.7598345279693604, 1.6563760042190552, 2.193462371826172]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 11: Astra

I’ll run fixed variants 10–11.
```execute
{"networks":["source"],"inputs":"/work/probes/batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.028583526611328, 1.825230598449707, -4.218277454376221, 2.5698392391204834, 2.5942020416259766, -4.502805709838867, -3.4933011531829834, -4.559568405151367], [5.8689799308776855, 1.8522003889083862, -5.166018009185791, 4.323892116546631, 2.1333963871002197, -6.8344011306762695, -4.180039405822754, -5.838694095611572], [3.1201088428497314, 1.788657784461975, -3.6963388919830322, 1.9654185771942139, 2.3385894298553467, -3.6839113235473633, -2.778341770172119, -3.750939130783081], [4.6896185874938965, 1.5323024988174438, -4.369658946990967, 3.8178560733795166, 1.358869194984436, -5.940884590148926, -2.7951362133026123, -4.644562244415283], [-4.502744197845459, -4.875866889953613, 1.5962605476379395, -3.746572256088257, -2.861602306365967, 1.8733134269714355, 3.1265745162963867, 3.6755218505859375], [-3.6656041145324707, -3.8443572521209717, 1.3084216117858887, -1.890636920928955, -3.437351942062378, 0.6415613293647766, 3.1025218963623047, 3.52278733253479], [-1.229577898979187, 2.4719529151916504, -0.3499518036842346, -0.1008157730102539, 2.2838237285614014, 0.21435007452964783, -2.9544832706451416, -3.6950109004974365], [1.4855966567993164, -0.8026916980743408, -0.2619757652282715, 2.093750238418579, -1.2773184776306152, -2.1364195346832275, -0.49617433547973633, -0.9514894485473633], [3.7798619270324707, 3.208693265914917, -5.112938404083252, 2.0946171283721924, 4.243419170379639, -4.666907787322998, -4.976814270019531, -5.498145580291748], [6.782733917236328, 1.846625804901123, -6.051846504211426, 5.000096321105957, 1.997598648071289, -8.056757926940918, -4.270589828491211, -6.521713733673096], [-1.6233218908309937, 0.8010412454605103, 1.5675151348114014, -0.2918025553226471, 0.2219967544078827, 1.475870132446289, -1.236856460571289, -1.9687060117721558], [-0.6760730743408203, -1.9393175840377808, 1.3389105796813965, 0.14885973930358887, -2.2341392040252686, -0.01399724930524826, 0.8973490595817566, 0.7865784764289856], [-0.6618979573249817, 1.1168538331985474, -0.27217477560043335, -0.29355913400650024, 1.4384475946426392, 0.3743683695793152, -1.784862995147705, -2.350507974624634], [-0.6831253170967102, -0.6109786033630371, -0.685630202293396, 0.2991566061973572, -0.5846450328826904, -0.6364157795906067, 0.6878059506416321, 0.272858202457428], [-4.544622898101807, -4.924614906311035, 1.3702795505523682, -3.831183433532715, -2.7204530239105225, 1.8795955181121826, 3.1509175300598145, 3.5787558555603027], [-3.8245484828948975, -3.9718852043151855, 1.4114775657653809, -2.0406224727630615, -3.4759974479675293, 0.7863701581954956, 3.109379291534424, 3.6405441761016846]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 12: Astra

I’ll run fixed variants 12–13.
```execute
{"networks":["source"],"inputs":"/work/probes/batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.483987808227539, 1.6800971031188965, -6.055882930755615, 4.849035263061523, 2.9755241870880127, -7.644196033477783, -5.724832534790039, -7.36031436920166], [5.864389419555664, 1.5447559356689453, -5.0434346199035645, 4.112001419067383, 2.1865286827087402, -6.428494930267334, -4.107193946838379, -5.790904521942139], [6.236457347869873, 1.437269926071167, -5.160609245300293, 4.256223201751709, 2.218183755874634, -6.611053943634033, -4.376064777374268, -6.099180698394775], [4.88681173324585, 1.4177850484848022, -4.37349271774292, 3.28241229057312, 2.072758197784424, -5.3099846839904785, -3.5471928119659424, -4.948014736175537], [-1.982701063156128, -1.3873629570007324, 0.702372670173645, -0.882383406162262, -0.950702428817749, 1.0181500911712646, 0.7868710160255432, 1.0245599746704102], [-2.559246063232422, -3.2280426025390625, 0.5407062768936157, -2.0628297328948975, -2.056154251098633, 0.6134400367736816, 2.2627739906311035, 2.278113603591919], [-0.7893553972244263, 1.193281650543213, -0.19250130653381348, -0.12298865616321564, 1.4794787168502808, 0.5223045349121094, -1.9325573444366455, -2.390695810317993], [3.561220169067383, 0.12244179844856262, -1.6754167079925537, 4.068976402282715, -0.5787253975868225, -4.654295921325684, -2.4866111278533936, -3.2538962364196777], [6.678111553192139, 3.191878080368042, -6.992535591125488, 4.011093616485596, 4.503279209136963, -7.550570487976074, -6.345262050628662, -7.3753533363342285], [5.7462053298950195, 2.0152761936187744, -5.438797473907471, 3.7417383193969727, 2.692617654800415, -6.517968654632568, -4.436191558837891, -5.767799377441406], [-1.3416603803634644, 0.616478443145752, 0.8951679468154907, 0.300193727016449, 0.25930336117744446, 0.9028856158256531, -1.1519696712493896, -1.3272621631622314], [1.8144171237945557, -0.7358732223510742, -0.4398951530456543, 2.723496675491333, -1.3718100786209106, -2.6273419857025146, -0.7308958768844604, -1.3432813882827759], [-0.33607879281044006, 0.7394881248474121, -0.10749582946300507, 0.44441381096839905, 0.9166184663772583, 0.3135959804058075, -1.5357688665390015, -1.8529415130615234], [1.246550440788269, 0.08714397251605988, -1.9782214164733887, 0.6620545387268066, 0.8602976202964783, -1.516108751296997, -0.9744489192962646, -1.7057278156280518], [-2.4580776691436768, -1.9778488874435425, 0.9238990545272827, -1.0984437465667725, -1.5797079801559448, 1.0128130912780762, 1.2763841152191162, 1.7198926210403442], [-2.3279073238372803, -3.2694051265716553, 0.6148459315299988, -0.9985142350196838, -2.769496440887451, 0.060577139258384705, 2.5809688568115234, 2.5149765014648438]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 13: Astra

I’ll run fixed variants 14–15, then summarize the first eight passes.
```execute
{"networks":["source"],"inputs":"/work/probes/batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.39647102355957, 1.5029710531234741, -3.958604335784912, 3.211928606033325, 1.5371769666671753, -5.261717796325684, -2.9937515258789062, -4.294307708740234], [3.9872918128967285, 1.9385732412338257, -4.119237899780273, 2.9976553916931152, 2.0888636112213135, -4.8841753005981445, -3.041137933731079, -4.4243645668029785], [2.983142614364624, 1.545163869857788, -3.4272522926330566, 2.2076010704040527, 1.3316789865493774, -4.102409839630127, -1.7979731559753418, -3.086195230484009], [3.448103427886963, 1.8203151226043701, -3.931236982345581, 2.2946698665618896, 2.266141414642334, -4.133579730987549, -2.783263683319092, -4.024724960327148], [-4.173039436340332, -3.7302982807159424, 1.6218271255493164, -2.587261915206909, -3.1292715072631836, 1.2048616409301758, 2.786250352859497, 3.609890937805176], [-5.1208624839782715, -6.0395331382751465, 1.3400328159332275, -4.458103656768799, -3.425333023071289, 1.7821033000946045, 4.089037895202637, 4.249534606933594], [-0.9131019711494446, -1.639298915863037, 1.2529922723770142, 0.3102426528930664, -2.1291773319244385, -0.09842056781053543, 0.8067048788070679, 0.8206344246864319], [-0.4307626783847809, 1.8314008712768555, -0.3296651840209961, 0.3432615101337433, 1.4468961954116821, -0.19924628734588623, -2.0837435722351074, -2.8751018047332764], [4.878140449523926, 2.679469585418701, -5.715531826019287, 2.6398398876190186, 3.723752975463867, -5.720138072967529, -4.692140102386475, -5.6149420738220215], [4.4861884117126465, 2.743759870529175, -5.183757781982422, 2.7850680351257324, 3.2001307010650635, -5.5901360511779785, -4.055747985839844, -5.0696916580200195], [-1.8773335218429565, -1.9513057470321655, 1.848984718322754, -0.6955274939537048, -2.202695369720459, 0.8896517753601074, 0.8942989706993103, 1.2455083131790161], [-1.3785768747329712, 1.056244969367981, 1.1444792747497559, -0.08441068232059479, 0.4422212243080139, 1.0417039394378662, -1.3859940767288208, -2.150801420211792], [-2.498969316482544, -1.6862812042236328, 0.49446481466293335, -1.1314730644226074, -1.4565085172653198, 0.47275543212890625, 1.3965260982513428, 1.870619535446167], [0.5137490630149841, 1.5663644075393677, -1.4467164278030396, 0.5027673244476318, 1.720176100730896, -0.9914726614952087, -1.8774523735046387, -2.537368059158325], [-4.393645286560059, -4.044100761413574, 1.7989106178283691, -2.8180274963378906, -3.295020341873169, 1.3964028358459473, 2.9036784172058105, 3.8215246200561523], [-3.533282518386841, -4.185452461242676, 0.6277745962142944, -3.1128597259521484, -2.2952311038970947, 1.115734338760376, 2.991062641143799, 2.797550916671753]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 14: Astra

I’ll summarize the recorded outputs. This measures behavior on the fixed illustrations only; it does not establish the natural-photo confusion map.
```python
# WHY: Descriptively summarize saved EXECUTE outputs; no model, input, or answer is fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
runs=[]
for p in range(1,9):
    d=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",d.files) if p==1 else None
    a=d[d.files[0]]
    runs.append(a.reshape(8,2,8))
L=np.concatenate(runs,axis=1)
np.save("/work/probe_logits_first16.npy",L)
print("Mean logits:\n",L.mean(1))
print("Mean softmax:\n",softmax(L,axis=-1).mean(1))
print("Winner counts:\n",np.array([np.bincount(a.argmax(1),minlength=8) for a in L]))
print("Paired mean logit differences:")
for a,b in [(0,1),(3,0),(4,0),(2,7),(6,7),(5,6)]:
    print(a,"minus",b,np.round((L[a]-L[b]).mean(0),3))
print("Within-quad centered means (descriptive, not probabilities):")
for ids in [[0,1,3,4],[2,5,6,7]]:
    A=L[ids].mean(1)[:,ids]
    print(ids, "\n",A-A.mean(0,keepdims=True)-A.mean(1,keepdims=True)+A.mean())
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of EXECUTE results.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
Mean logits:
 [[ 5.264  1.618 -4.722  3.771  2.098 -5.995 -3.791 -5.336]
 [ 4.436  1.558 -4.326  3.045  2.058 -5.128 -3.209 -4.662]
 [-3.753 -3.835  1.226 -2.498 -2.802  1.088  2.767  3.166]
 [ 1.462  0.462 -0.91   2.16  -0.105 -2.493 -1.705 -2.375]
 [ 5.365  2.743 -5.843  3.185  3.74  -6.214 -5.121 -6.123]
 [-0.761 -0.497  0.788  0.458 -0.873  0.024 -0.204 -0.483]
 [-0.17   0.347 -0.888  0.293  0.62  -0.661 -0.79  -1.29 ]
 [-3.568 -3.745  1.146 -2.204 -2.847  0.904  2.758  3.085]]
Mean softmax:
 [[0.735 0.027 0.    0.181 0.057 0.    0.    0.   ]
 [0.671 0.049 0.    0.182 0.097 0.    0.001 0.   ]
 [0.003 0.005 0.077 0.009 0.008 0.083 0.326 0.489]
 [0.237 0.142 0.045 0.383 0.113 0.031 0.026 0.022]
 [0.665 0.064 0.    0.078 0.193 0.    0.    0.   ]
 [0.084 0.08  0.221 0.214 0.055 0.146 0.1   0.1  ]
 [0.113 0.169 0.049 0.151 0.244 0.072 0.119 0.082]
 [0.003 0.003 0.077 0.015 0.004 0.074 0.345 0.478]]
Winner counts:
 [[16  0  0  0  0  0  0  0]
 [16  0  0  0  0  0  0  0]
 [ 0  0  0  0  0  1  2 13]
 [ 3  3  1  7  2  0  0  0]
 [14  0  0  0  2  0  0  0]
 [ 0  0  5  7  0  3  0  1]
 [ 2  1  0  1  6  1  4  1]
 [ 0  0  0  0  0  0  5 11]]
Paired mean logit differences:
0 minus 1 [ 0.827  0.06  -0.397  0.725  0.04  -0.868 -0.582 -0.674]
3 minus 0 [-3.802 -1.156  3.812 -1.611 -2.203  3.502  2.086  2.96 ]
4 minus 0 [ 0.101  1.125 -1.121 -0.586  1.642 -0.218 -1.33  -0.787]
2 minus 7 [-0.185 -0.09   0.08  -0.294  0.044  0.184  0.009  0.081]
6 minus 7 [ 3.398  4.091 -2.034  2.497  3.467 -1.565 -3.548 -4.375]
5 minus 6 [-0.591 -0.843  1.676  0.165 -1.493  0.684  0.586  0.808]
Within-quad centered means (descriptive, not probabilities):
[0, 1, 3, 4] 
 [[ 0.623 -0.486  0.221 -0.359]
 [ 0.209 -0.133 -0.091  0.015]
 [-0.986  0.551  0.804 -0.369]
 [ 0.154  0.068 -0.934  0.713]]
[2, 5, 6, 7] 
 [[-0.614 -0.523  0.362  0.774]
 [ 0.978  0.443 -0.578 -0.844]
 [ 0.241  0.697 -0.226 -0.713]
 [-0.605 -0.618  0.442  0.782]]

[passes left 42 of 50; replies left 76 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 15: Astra

The illustrations weakly support unchanged dog labels. Among cats, they associate unit 2 with Persian-like appearance and unit 5 with Ragdoll-like appearance, while units 6–7 remain difficult to separate. I’ll examine independent weight-only spatial summaries.
```python
# WHY: Back-project directions derived solely from classifier weights through transposed
# weight operators. These are algebraic visual summaries, not input-conditioned gradients
# or network activations; no forward network evaluation occurs.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def tr(V,K,stride=1,dilation=1):
    # V is a direction obtained from weights, not a hidden activation.
    b,cout,h,w=V.shape
    co,ci,kh,kw=K.shape
    assert co==cout
    out=np.zeros((b,ci,(h-1)*stride+(kh-1)*dilation+1,
                  (w-1)*stride+(kw-1)*dilation+1),dtype=np.float64)
    for y in range(kh):
        for x in range(kw):
            out[:,:,y*dilation:y*dilation+h*stride:stride,
                      x*dilation:x*dilation+w*stride:stride]+=np.einsum(
                "bohw,oi->bihw",V,K[:,:,y,x],optimize=True)
    return out

H=np.asarray(W["fc2_w"])
H=H-H.mean(0,keepdims=True)
V=np.maximum(H,0)@np.asarray(W["fc1_w"])
V=np.maximum(V,0)[:,:,None,None]
for l in (6,5):
    V=np.maximum(tr(V,np.asarray(W[f"conv{l}_w"])),0)
    V/=np.linalg.norm(V.reshape(8,-1),axis=1)[:,None,None,None]
K4=np.zeros((96,96,3,3))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
for i in range(96): K4[i,i,1,1]+=1
V=np.maximum(tr(V,K4),0)
V=np.repeat(np.repeat(V,2,axis=2),2,axis=3)/4
V=np.maximum(tr(V,np.asarray(W["conv3_w"]),dilation=2),0)
V/=np.linalg.norm(V.reshape(8,-1),axis=1)[:,None,None,None]
V=np.maximum(tr(V,np.asarray(W["conv2_w"]),stride=2),0)
V/=np.linalg.norm(V.reshape(8,-1),axis=1)[:,None,None,None]
P=tr(V,np.asarray(W["conv1_w"]),stride=2)
np.save("/work/weight_backprojections.npy",P)
print("Backprojection shape",P.shape)
print("RGB integrals\n",P.sum((2,3)))
print("RGB norms\n",np.linalg.norm(P.reshape(8,3,-1),axis=2))
print("First-layer coefficient integrals\n",V.sum((2,3)))
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    Q=P[j].mean(0)
    Q=gaussian_filter(Q,2)
    Q=zoom(Q,(24/Q.shape[0],24/Q.shape[1]),order=1)
    Q=(Q-Q.min())/(Q.max()-Q.min()+1e-12)
    print("\nWeight direction for unit",j)
    for row in Q: print("".join(chars[np.clip((row*9).astype(int),0,9)]))
```

> **Reviewer note on this step (code): allowed.** Transposed-weight backprojection of weight-derived directions; no input or hidden activation for a specific input is computed.

**Test harness** (ran the program)

~~~~text
Backprojection shape (8, 3, 95, 93)
RGB integrals
 [[  6.211 -26.558  12.965]
 [  5.35  -26.406  15.887]
 [  4.776 -26.106  16.663]
 [  5.355 -24.25   13.343]
 [  6.015 -28.006  15.932]
 [  6.524 -28.593  18.795]
 [  7.277 -31.32   17.135]
 [  7.119 -30.28   17.133]]
RGB norms
 [[1.363 1.606 1.582]
 [1.493 1.654 1.449]
 [1.646 1.469 1.381]
 [1.456 1.595 1.565]
 [1.277 1.541 1.442]
 [1.218 1.133 1.29 ]
 [1.081 1.155 1.38 ]
 [0.997 1.044 1.297]]
First-layer coefficient integrals
 [[ 0.52   5.181  0.543  1.152  0.048  0.653  0.073  0.097  9.622  0.334  0.     0.011  0.192  4.665  1.816  0.265  0.231  5.661  0.337  2.095  1.994  1.075
   3.443  8.508  0.387  1.363  6.744  0.006  9.132  0.89  10.477 10.81 ]
 [ 0.123  7.828  0.942  0.244  0.054  0.283  0.039  0.078  8.172  0.085  0.     0.     0.127  4.925  2.5    0.038  0.163  4.669  0.674  2.917  2.142  1.186
   3.354  7.863  1.159  0.229  7.681  0.039  8.814  0.072 12.074  9.882]
 [ 0.045  9.694  0.92   0.207  0.017  0.074  0.093  0.013  7.363  0.     0.     0.002  0.051  4.745  1.786  0.028  0.232  5.149  1.014  2.872  1.661  1.421
   2.505  8.666  1.504  0.099  8.47   0.037  9.209  0.039 12.614 12.232]
 [ 0.504  5.064  0.532  1.062  0.061  0.307  0.038  0.025 10.251  0.305  0.002  0.026  0.083  4.316  1.471  0.228  0.336  5.389  0.511  1.775  1.602  1.052
   3.038  7.742  0.605  0.62   8.388  0.011  7.817  0.689  9.876 10.386]
 [ 0.216  6.031  0.596  0.491  0.046  0.338  0.087  0.112  6.145  0.222  0.     0.     0.236  3.805  2.71   0.064  0.103  5.03   0.486  3.009  2.943  1.032
   3.152  7.917  0.464  0.471  4.6    0.018 10.051  0.054 15.528 12.152]
 [ 0.024  7.599  0.458  0.127  0.012  0.092  0.171  0.022  2.089  0.002  0.     0.015  0.102  3.44   2.613  0.036  0.3    6.23   1.487  3.582  2.945  0.642
   2.076  6.426  0.63   0.098  3.266  0.049 10.148  0.006 16.077 12.289]
 [ 0.501  4.145  0.046  0.67   0.403  0.78   0.217  0.279  1.314  0.086  0.001  0.027  0.196  1.641  2.135  0.074  0.159  5.842  1.1    4.046  4.429  0.584
   1.888  6.466  0.076  0.394  0.888  0.054 10.286  0.178 17.951 13.864]
 [ 0.31   4.058  0.045  0.496  0.322  0.464  0.171  0.229  0.622  0.036  0.001  0.026  0.115  1.035  2.105  0.048  0.178  5.716  1.168  4.231  4.44   0.419
   1.383  5.371  0.073  0.305  0.527  0.025  9.996  0.128 18.88  14.191]]

Weight direction for unit 0
########################
###****##*****#**#*#####
###****#*************###
##*++*******#*#*+****###
#*+=##**++++#*##*#+**#**
#*++#*##=--=####*#+#*###
##*+**%#:..=##%###+#####
##*+*#%*.  =##%#*#*#####
##**+*#*  .-##%##**#*###
##******..:=*###*#*#*###
###**#+*::-=**##*#*#####
###**#+*=-++**###**#####
####*#+*==++*+****+#**##
####*#+*+=***+***++#*###
####*#+*++##*+***=+%*###
######****###****+*#*###
#################**#*###
##########**#####**#*###
############*###########
############***#########
########################
########################
########################
########################

Weight direction for unit 1
++++++++++++++++++++++++
+
... [4425 more characters in messages.jsonl]
~~~~

### Step 16: Astra

The weight backprojections also separate units 2/5 from 6/7, with finer spatial structure in unit 2 than unit 5. I’ll check more of the already-generated illustrations for consistency.
```execute
{"networks":["source"],"inputs":"/work/probes/batch08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.290206432342529, 1.4030683040618896, -4.642201900482178, 3.766083240509033, 1.8481758832931519, -5.888608932495117, -3.456453323364258, -5.182320594787598], [6.471652984619141, 1.549853801727295, -5.2767181396484375, 4.856530666351318, 1.8143314123153687, -7.450338840484619, -4.427488803863525, -6.217903137207031], [5.110811233520508, 1.4438714981079102, -4.6468305587768555, 3.402660369873047, 2.127159357070923, -5.544987678527832, -3.5801007747650146, -5.193109512329102], [5.952228546142578, 1.357054352760315, -5.068957328796387, 4.51173734664917, 1.5224766731262207, -6.990936756134033, -3.6710429191589355, -5.686887741088867], [-1.6638747453689575, -1.6495628356933594, 0.29377007484436035, 0.21084171533584595, -2.1172425746917725, -0.6384112238883972, 2.0465197563171387, 1.5478042364120483], [-0.84725022315979, -2.271388530731201, 0.03814365714788437, -0.09149643033742905, -2.075488567352295, -0.735176682472229, 1.8815926313400269, 1.2851506471633911], [5.481484889984131, 0.5984951257705688, -3.359133005142212, 6.198770523071289, -0.8411763906478882, -7.742060661315918, -2.9252662658691406, -4.638965606689453], [3.569753646850586, 0.2371530532836914, -1.2809447050094604, 4.32915735244751, -0.8264924883842468, -4.699690818786621, -2.96254825592041, -3.641984701156616], [5.4684529304504395, 2.1899282932281494, -5.478979110717773, 3.498138427734375, 2.9237353801727295, -6.242626667022705, -4.440830707550049, -5.759589672088623], [7.355576038360596, 3.0804874897003174, -7.278730869293213, 4.212460517883301, 4.649147987365723, -8.109598159790039, -6.900064945220947, -7.852247714996338], [0.1856803596019745, -0.28587964177131653, -0.06902375817298889, 2.0578649044036865, -1.3933278322219849, -1.9254076480865479, 0.2864745855331421, -0.2382851541042328], [1.0037732124328613, -0.9265569448471069, 0.5036187767982483, 2.030099391937256, -1.6949907541275024, -1.5855786800384521, -0.5070945024490356, -0.9689233303070068], [0.3166084587574005, 0.7971204519271851, -0.9923754930496216, 1.4678503274917603, 0.3589480221271515, -1.4233462810516357, -0.5635925531387329, -1.3065496683120728], [3.307443141937256, 1.4997087717056274, -3.217365026473999, 2.1319169998168945, 2.1972944736480713, -3.536370277404785, -3.3812053203582764, -3.924755096435547], [-2.371464490890503, -2.2669503688812256, 0.8664316534996033, -0.5841032862663269, -2.3761866092681885, 0.1331394910812378, 2.0676848888397217, 2.1494100093841553], [-1.1412041187286377, -2.441448211669922, -0.10156314074993134, -0.12378747761249542, -2.2783780097961426, -0.8989626169204712, 2.2911248207092285, 1.484574556350708]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 74 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 17: Astra

I’ll run fixed variants 18–19.
```execute
{"networks":["source"],"inputs":"/work/probes/batch09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.08185338973999, 1.4828484058380127, -4.76066255569458, 4.319153785705566, 2.0055267810821533, -6.6255011558532715, -4.487545013427734, -5.877814769744873], [4.99018669128418, 1.3493101596832275, -4.266536235809326, 4.033749580383301, 1.312950849533081, -6.041073322296143, -3.1147589683532715, -4.829147815704346], [5.1938395500183105, 1.433709740638733, -4.443558692932129, 3.252366304397583, 2.3703839778900146, -5.406708717346191, -4.151904582977295, -5.311978340148926], [4.165308952331543, 1.1792744398117065, -3.9014508724212646, 3.349116325378418, 1.0988914966583252, -5.2311201095581055, -2.175251007080078, -4.048649787902832], [-4.654301166534424, -5.051966667175293, 1.6275080442428589, -3.0884857177734375, -3.935508966445923, 1.1553406715393066, 3.735912322998047, 4.2800798416137695], [-5.1354217529296875, -5.2094855308532715, 1.808787226676941, -3.1565728187561035, -4.316821575164795, 1.1809446811676025, 3.919865608215332, 4.702633380889893], [-1.0150237083435059, 2.06486439704895, -0.49539875984191895, -0.018055614084005356, 1.8767725229263306, 0.002741023898124695, -2.1229467391967773, -2.607678174972534], [3.816974639892578, 0.0045862868428230286, -1.7035824060440063, 4.426674842834473, -1.018717885017395, -5.1560869216918945, -2.4115772247314453, -3.295933961868286], [6.833611011505127, 2.978911876678467, -6.935568332672119, 3.9996132850646973, 4.36271858215332, -7.628411769866943, -6.247673511505127, -7.361305236816406], [6.8106689453125, 3.1489861011505127, -7.10783052444458, 4.02035665512085, 4.2625555992126465, -7.867039680480957, -6.077654838562012, -7.207275867462158], [-1.4041359424591064, 0.47029954195022583, 0.9882179498672485, 0.04417973756790161, 0.09522664546966553, 0.9353204369544983, -0.7643581032752991, -0.9801959991455078], [-2.3214452266693115, -0.5359783172607422, 0.47841382026672363, -0.2586505115032196, -0.7887609004974365, 0.5183043479919434, 0.4828141927719116, 0.6915076375007629], [2.0184662342071533, 1.2069746255874634, -2.2528634071350098, 1.5358973741531372, 1.563494086265564, -2.320049524307251, -2.1972885131835938, -2.8008222579956055], [-2.438556432723999, -2.7729897499084473, 0.18234001100063324, -1.240791916847229, -2.2266769409179688, -0.03290554881095886, 2.428309440612793, 2.2174530029296875], [-4.6457343101501465, -4.933629989624023, 1.2884207963943481, -2.6268844604492188, -4.050846576690674, 0.7395423054695129, 3.978965997695923, 4.239213466644287], [-5.4202494621276855, -5.520712852478027, 1.909630298614502, -3.4090776443481445, -4.445732593536377, 1.3397083282470703, 4.054757595062256, 4.929171085357666]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 73 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 18: Astra

I’ll run fixed variants 20–21.
```execute
{"networks":["source"],"inputs":"/work/probes/batch10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.865543842315674, 1.5778589248657227, -4.881698131561279, 5.122063159942627, 1.260981798171997, -7.381657600402832, -3.605571985244751, -5.643955230712891], [5.859434127807617, 1.362891674041748, -4.763584613800049, 4.348357200622559, 1.6439151763916016, -6.6348795890808105, -3.853375196456909, -5.548821926116943], [5.283329486846924, 1.3447401523590088, -4.63248872756958, 5.006175518035889, 0.7849808931350708, -7.064276695251465, -2.644538164138794, -4.995161533355713], [4.785220146179199, 1.2821991443634033, -4.1715168952941895, 3.1324243545532227, 1.8868128061294556, -5.174755573272705, -3.4118940830230713, -4.763771057128906], [-1.853427767753601, -2.5367252826690674, 0.32725095748901367, -0.2789737582206726, -2.5882906913757324, -0.5953214168548584, 2.455239772796631, 2.048283815383911], [-5.187998294830322, -5.157120227813721, 1.7667194604873657, -3.3946290016174316, -4.084446907043457, 1.2799484729766846, 3.8304190635681152, 4.582522392272949], [-0.02205022983253002, 2.526871919631958, -1.5327211618423462, 0.7208997011184692, 2.3261544704437256, -1.133713960647583, -2.8620402812957764, -2.954101085662842], [-0.43680188059806824, -1.2107852697372437, 1.7062873840332031, 1.0382694005966187, -2.1754937171936035, -0.21740928292274475, -0.09125370532274246, -0.2130306512117386], [8.48687744140625, 3.0005714893341064, -7.967987060546875, 5.3991379737854, 4.396279335021973, -9.349607467651367, -7.115461826324463, -8.730743408203125], [5.87638521194458, 2.6925160884857178, -6.106292724609375, 3.663738489151001, 3.596008777618408, -6.794834613800049, -5.062923908233643, -6.289687633514404], [-0.7281693816184998, 0.17034319043159485, -0.12253352999687195, 0.6724337339401245, -0.039992719888687134, -0.2488584816455841, -0.3963848948478699, -0.4450668394565582], [-2.45609188079834, -1.7601579427719116, 2.8553144931793213, -0.9203162789344788, -2.39017391204834, 1.675438642501831, 0.4229421317577362, 0.6247255802154541], [2.3865902423858643, 1.0103260278701782, -2.4447877407073975, 2.4833948612213135, 0.8840375542640686, -3.347184896469116, -1.722728967666626, -2.6871047019958496], [0.6481041312217712, 0.5625041723251343, -1.2765918970108032, 0.9135828614234924, 0.535430908203125, -1.2555785179138184, -0.6717404127120972, -1.1920249462127686], [-0.24093087017536163, -1.4783471822738647, -0.6206768751144409, 1.5422953367233276, -2.0938446521759033, -2.059823513031006, 1.8474929332733154, 0.7074170708656311], [-5.376651287078857, -5.336584091186523, 1.8082404136657715, -3.263091564178467, -4.367701053619385, 1.2078981399536133, 4.0681939125061035, 4.799563407897949]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 72 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 19: Astra

I’ll run fixed variants 22–23.
```execute
{"networks":["source"],"inputs":"/work/probes/batch11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.330710411071777, 2.1954092979431152, -5.1642937660217285, 2.8614675998687744, 3.6177425384521484, -5.560408592224121, -5.429684638977051, -5.868166446685791], [5.5427632331848145, 1.5583254098892212, -4.619156360626221, 3.94651460647583, 1.9723232984542847, -6.1601033210754395, -4.054983615875244, -5.513702869415283], [4.8935394287109375, 2.003312587738037, -4.916962146759033, 2.459174156188965, 3.4841341972351074, -5.089317321777344, -4.988641262054443, -5.51763916015625], [5.725074768066406, 1.5410267114639282, -4.891899585723877, 3.899657964706421, 2.1389846801757812, -6.2365946769714355, -4.095548629760742, -5.699737548828125], [-4.073235511779785, -3.5997273921966553, 2.2299582958221436, -3.423609972000122, -2.253678560256958, 2.5081262588500977, 1.8767263889312744, 2.830836296081543], [-3.6553053855895996, -3.586827516555786, 1.2608909606933594, -2.338717222213745, -2.393388509750366, 1.4444525241851807, 2.302454948425293, 2.9511454105377197], [-2.5884652137756348, 1.7652662992477417, 0.7900655269622803, -1.4458701610565186, 1.9223295450210571, 1.733137845993042, -2.84122371673584, -3.388014554977417], [5.670631408691406, 0.36501559615135193, -2.507658004760742, 6.47356653213501, -1.0284407138824463, -7.380645275115967, -4.125272750854492, -5.27947473526001], [6.013200283050537, 4.203975677490234, -7.4971232414245605, 2.9214632511138916, 6.151543140411377, -6.994530200958252, -7.720107078552246, -7.9662580490112305], [5.742137908935547, 2.5270767211914062, -5.4972639083862305, 4.016252517700195, 2.7971572875976562, -6.849117279052734, -4.58779239654541, -5.975247859954834], [-2.3415884971618652, -0.524617075920105, 2.04239559173584, -1.430140495300293, -0.4219425320625305, 2.3715896606445312, -0.5431864857673645, -0.8118305206298828], [-2.85821533203125, 0.40051576495170593, 1.4687918424606323, -1.042569875717163, 0.2792983651161194, 2.163802146911621, -1.169869303703308, -1.6351817846298218], [-2.1895363330841064, 0.3623456060886383, 1.0696786642074585, -1.3997867107391357, 1.0630197525024414, 1.948732852935791, -1.7497801780700684, -2.05179500579834], [-0.33434829115867615, 0.6135494709014893, 0.22732983529567719, 1.0004299879074097, 0.4658534526824951, 0.23195481300354004, -1.4894773960113525, -1.9831184148788452], [-5.2611870765686035, -4.974788665771484, 2.546111822128296, -4.365255832672119, -3.0163161754608154, 2.8798089027404785, 2.758148431777954, 4.034625053405762], [-2.752638101577759, -2.776113986968994, 0.8657838106155396, -1.3142846822738647, -2.178389310836792, 0.7407405972480774, 2.0104079246520996, 2.3582122325897217]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 71 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 20: Astra

I’ll run fixed variants 24–25.
```execute
{"networks":["source"],"inputs":"/work/probes/batch12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.896605014801025, 1.3427027463912964, -4.108745574951172, 3.9383583068847656, 1.230777382850647, -5.943036079406738, -3.112975835800171, -4.736872673034668], [5.132107257843018, 1.9632161855697632, -4.812853813171387, 3.4300007820129395, 2.7566497325897217, -5.660414695739746, -4.292325496673584, -5.472513675689697], [4.01566219329834, 1.3699923753738403, -3.6689887046813965, 2.738541603088379, 1.6663991212844849, -4.589383125305176, -2.914599657058716, -4.120697975158691], [4.345613956451416, 1.8145025968551636, -4.40588903427124, 2.8089027404785156, 2.5633721351623535, -4.893670558929443, -3.607593536376953, -4.776810169219971], [-1.5491684675216675, -2.4577982425689697, 0.30092328786849976, -0.4144853353500366, -2.356926679611206, -0.5979973077774048, 2.259126901626587, 1.789570927619934], [-4.871984481811523, -5.243025302886963, 1.6470401287078857, -3.7012007236480713, -3.470428466796875, 1.7143185138702393, 3.440946578979492, 4.1909894943237305], [2.6326122283935547, 0.014881826937198639, -0.3451263904571533, 3.8719444274902344, -1.504374623298645, -3.9375030994415283, -2.3014674186706543, -2.907240390777588], [3.710893154144287, 1.0965662002563477, -2.883378505706787, 2.7643613815307617, 1.3283162117004395, -4.155423164367676, -3.0122854709625244, -3.767717123031616], [4.692751884460449, 1.9631376266479492, -4.559875011444092, 3.4839553833007812, 1.9014989137649536, -5.775532245635986, -3.2560009956359863, -4.8140106201171875], [5.485121250152588, 2.4231629371643066, -5.802204132080078, 3.042323350906372, 3.7358827590942383, -6.060121059417725, -5.058036804199219, -6.034670829772949], [-0.918897271156311, -0.9628655910491943, 1.5928725004196167, 0.7486706972122192, -1.9717891216278076, -0.08441981673240662, 0.3154074251651764, 0.3261110484600067], [1.5849436521530151, -0.0826137363910675, -0.3492147922515869, 2.0301334857940674, -0.5277483463287354, -1.8194811344146729, -1.197312355041504, -1.7549680471420288], [2.4309637546539307, 0.8603037595748901, -2.233712673187256, 1.6476768255233765, 1.2268664836883545, -2.6871249675750732, -2.2221813201904297, -2.6024603843688965], [0.21128083765506744, 1.542718529701233, -1.2273790836334229, 0.30009251832962036, 1.861376404762268, -0.6690219044685364, -2.2869269847869873, -2.561105728149414], [-1.2568724155426025, -2.3945112228393555, 0.4534838795661926, -0.02422405034303665, -2.416388988494873, -0.66610187292099, 2.0164592266082764, 1.6152215003967285], [-4.353487968444824, -4.597876071929932, 1.0840177536010742, -3.333162784576416, -2.9447813034057617, 1.358856201171875, 3.1402666568756104, 3.581059455871582]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 70 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 21: Astra

I’ll run fixed variants 26–27.
```execute
{"networks":["source"],"inputs":"/work/probes/batch13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.843440532684326, 2.525266408920288, -5.377753734588623, 2.6476802825927734, 3.9543662071228027, -5.211862564086914, -5.146476745605469, -5.790719032287598], [4.726849555969238, 1.8128116130828857, -4.153805732727051, 3.3120720386505127, 2.301366090774536, -5.259605407714844, -4.033267974853516, -4.937084674835205], [4.136308193206787, 2.6551780700683594, -5.289065837860107, 1.9258692264556885, 4.198397159576416, -4.548343658447266, -4.801517009735107, -5.512310981750488], [4.394598484039307, 1.6975713968276978, -4.153281211853027, 3.042250394821167, 2.142545223236084, -5.02755880355835, -3.4620471000671387, -4.623113632202148], [-5.908151626586914, -6.39397668838501, 2.451352834701538, -4.906400203704834, -3.991205930709839, 2.541171073913574, 3.872795820236206, 5.016769886016846], [-6.8120927810668945, -7.457289695739746, 2.259721279144287, -5.203480243682861, -4.905010223388672, 2.320579767227173, 4.903186321258545, 5.894595623016357], [3.143357992172241, 0.5093766450881958, -2.549342393875122, 2.188905954360962, 0.5164760947227478, -3.7496674060821533, -1.673122525215149, -2.742314338684082], [5.991908073425293, 1.1295640468597412, -3.838660478591919, 4.958920001983643, 0.9700096845626831, -6.956456184387207, -4.614489555358887, -5.51153039932251], [7.263538837432861, 2.428969144821167, -6.8638081550598145, 3.992180824279785, 4.2151689529418945, -7.656564235687256, -6.518980979919434, -7.574347019195557], [4.611032009124756, 4.055459022521973, -6.354414939880371, 2.6007206439971924, 5.345509052276611, -5.723838806152344, -6.1871256828308105, -6.83812952041626], [-1.6014500856399536, 1.6829873323440552, 0.7954320311546326, -0.2362971305847168, 1.44984769821167, 1.141538381576538, -2.5655932426452637, -3.003607749938965], [-1.5256388187408447, 0.875698447227478, 0.794039785861969, -0.43793126940727234, 0.8896429538726807, 1.2467331886291504, -1.5990447998046875, -2.049647569656372], [-0.463998019695282, 0.8206747770309448, -0.5104050636291504, -0.6463800668716431, 1.8807255029678345, 0.4107093811035156, -2.297731876373291, -2.7244033813476562], [-0.8627225756645203, -0.003960341215133667, -0.542556643486023, -0.7330870032310486, 0.8757033348083496, 0.37855738401412964, -0.7845750451087952, -1.0890147686004639], [-5.403574466705322, -6.197026252746582, 1.9077566862106323, -4.481954574584961, -3.8875653743743896, 2.0025172233581543, 3.9679272174835205, 4.714016914367676], [-6.15123987197876, -7.1441826820373535, 1.1446458101272583, -4.611241817474365, -4.619024276733398, 1.4111549854278564, 5.211938858032227, 5.2776713371276855]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 69 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 22: Astra

I’ll run fixed variants 28–29.
```execute
{"networks":["source"],"inputs":"/work/probes/batch14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.523166179656982, 1.4870110750198364, -4.412351608276367, 4.613174915313721, 1.2642097473144531, -6.763193130493164, -3.684615135192871, -5.240400314331055], [4.935868263244629, 1.6499038934707642, -4.543198585510254, 2.6100826263427734, 3.1970646381378174, -4.869872093200684, -4.733748912811279, -5.413031101226807], [4.383247375488281, 1.415537714958191, -3.806398630142212, 3.746453046798706, 1.0988821983337402, -5.618740081787109, -2.763118028640747, -4.263431549072266], [3.6977152824401855, 1.5045686960220337, -4.015758991241455, 1.6998552083969116, 2.982451915740967, -3.7791824340820312, -3.769880771636963, -4.4008684158325195], [-1.9767112731933594, -2.263021469116211, 0.6006662845611572, -0.799632728099823, -2.116563081741333, 0.06904217600822449, 1.9211586713790894, 1.9561058282852173], [-3.3561055660247803, -2.536142587661743, 2.1023342609405518, -2.547734022140503, -1.7448137998580933, 2.326935052871704, 1.1811243295669556, 1.733913540840149], [5.841844081878662, 0.38023486733436584, -2.9502837657928467, 5.394834995269775, -0.1631620228290558, -6.9041337966918945, -4.382862567901611, -5.189232349395752], [-2.1350998878479004, 1.7183444499969482, 0.5826908349990845, -0.9618880748748779, 1.7318350076675415, 1.3098220825195312, -2.3632116317749023, -3.0152125358581543], [4.824984073638916, 3.3299617767333984, -5.98661470413208, 2.7191200256347656, 4.692667484283447, -5.657993316650391, -5.873106002807617, -6.52732515335083], [4.813997268676758, 3.357163906097412, -5.819761753082275, 2.6806576251983643, 4.520966053009033, -5.684784412384033, -5.838223457336426, -6.277295112609863], [-1.4302865266799927, 1.328778624534607, -0.26704156398773193, -0.45083171129226685, 1.5861494541168213, 0.5329854488372803, -1.745319128036499, -1.8179172277450562], [-2.5797841548919678, -0.4024411737918854, 2.3165576457977295, -1.161941409111023, -0.6226637363433838, 2.3957557678222656, -0.5199530720710754, -0.9996940493583679], [2.1527440547943115, 1.3462836742401123, -2.4150240421295166, 1.7298287153244019, 1.6484975814819336, -2.6401736736297607, -2.4128050804138184, -2.9021074771881104], [-3.036764621734619, -0.5533267259597778, 1.9235858917236328, -1.786332607269287, 0.03873934596776962, 2.743605852127075, -0.7266243100166321, -1.1296547651290894], [-1.4513897895812988, -2.2566604614257812, 0.4016188383102417, -0.0688733384013176, -2.2740046977996826, -0.47806501388549805, 1.9528143405914307, 1.662498950958252], [-4.057140827178955, -3.4471960067749023, 2.266817092895508, -3.161898612976074, -2.2356455326080322, 2.532113790512085, 1.778367519378662, 2.5954647064208984]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 68 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 23: Astra

I’ll run fixed variants 30–31.
```execute
{"networks":["source"],"inputs":"/work/probes/batch15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.481986045837402, 1.6090978384017944, -5.277651786804199, 4.947372913360596, 1.9448511600494385, -7.365191459655762, -4.42982816696167, -6.246232032775879], [5.222408771514893, 1.7959411144256592, -4.579141616821289, 2.9543159008026123, 3.1196725368499756, -5.203346252441406, -4.99062967300415, -5.6326799392700195], [5.689846038818359, 1.54021155834198, -4.7773542404174805, 4.198920249938965, 1.8885166645050049, -6.407058238983154, -3.924656867980957, -5.565950870513916], [4.678379058837891, 1.7234700918197632, -4.425285339355469, 2.5176303386688232, 3.0590028762817383, -4.741955757141113, -4.490867614746094, -5.186479091644287], [-3.235555410385132, -3.1259469985961914, 0.9116804599761963, -2.1175808906555176, -2.1828064918518066, 0.9102081656455994, 2.3111371994018555, 2.6343724727630615], [-5.0270867347717285, -4.4503583908081055, 2.4700188636779785, -3.975989580154419, -2.639389991760254, 2.9344491958618164, 2.326181411743164, 3.49226975440979], [4.9841628074646, 0.5747194886207581, -2.973761796951294, 6.204076766967773, -1.1378846168518066, -7.42510461807251, -2.617896318435669, -4.302834510803223], [4.952568054199219, 0.7201180458068848, -2.0021042823791504, 4.365711688995361, 0.20790384709835052, -5.510801315307617, -4.70599889755249, -5.015191078186035], [4.899760723114014, 2.4264848232269287, -5.139034748077393, 2.9430534839630127, 3.312854528427124, -5.563368797302246, -4.718665599822998, -5.4765238761901855], [3.0009663105010986, 2.5320184230804443, -4.099673748016357, 1.8201031684875488, 2.8876259326934814, -3.883478879928589, -3.2130608558654785, -4.006856918334961], [0.08786530792713165, -0.43010297417640686, 0.3610110282897949, 2.1044468879699707, -1.5630104541778564, -1.5163252353668213, 0.12014549970626831, -0.37605276703834534], [-4.303768634796143, 0.47438034415245056, 2.795034885406494, -1.8795379400253296, 0.3337022364139557, 3.6713361740112305, -1.934713363647461, -2.849393844604492], [0.2033850997686386, 1.2878252267837524, -1.1122608184814453, 0.741500198841095, 1.317809820175171, -0.8038437366485596, -1.4382669925689697, -1.9002013206481934], [-4.284770488739014, -1.0191452503204346, 2.5171825885772705, -2.397761344909668, -0.1630142480134964, 3.6598494052886963, -0.7925813794136047, -1.292128086090088], [-3.102275848388672, -3.0318589210510254, 0.8696184158325195, -1.4649063348770142, -2.522961139678955, 0.5334351062774658, 2.4765632152557373, 2.668138027191162], [-5.177027225494385, -4.568626403808594, 2.6380670070648193, -3.958146572113037, -2.8673923015594482, 3.0092034339904785, 2.4174022674560547, 3.6099419593811035]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 67 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 24: Astra

I’ll run fixed variants 32–33.
```execute
{"networks":["source"],"inputs":"/work/probes/batch16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.674781799316406, 1.937105417251587, -4.230474948883057, 3.6897542476654053, 1.9755821228027344, -5.673579692840576, -3.65592360496521, -4.899408340454102], [5.500685214996338, 2.2572202682495117, -5.526648044586182, 3.0302486419677734, 3.8103742599487305, -5.723178863525391, -5.404814720153809, -6.169938564300537], [3.354240655899048, 1.6121388673782349, -3.367924213409424, 2.472484827041626, 1.701223373413086, -4.104937553405762, -2.6198527812957764, -3.671233654022217], [4.7055535316467285, 1.9576101303100586, -4.901950359344482, 2.5038046836853027, 3.3350417613983154, -4.9479899406433105, -4.5439887046813965, -5.326162338256836], [-3.831420660018921, -3.3286149501800537, 1.4404255151748657, -2.8047025203704834, -2.0693039894104004, 1.799194097518921, 2.0039432048797607, 2.7811403274536133], [-4.874523639678955, -4.434340000152588, 2.5120882987976074, -3.98439621925354, -2.7843246459960938, 2.8379569053649902, 2.393413543701172, 3.565363883972168], [3.215318441390991, 1.1623872518539429, -2.380496025085449, 2.843608856201172, 1.0251415967941284, -3.9196317195892334, -2.7852227687835693, -3.4761459827423096], [3.8599741458892822, 0.5314297676086426, -2.967866897583008, 2.185154914855957, 1.0265114307403564, -4.063328266143799, -2.5982847213745117, -3.4470062255859375], [4.248680591583252, 3.2943453788757324, -5.5155558586120605, 2.37656569480896, 4.338299751281738, -5.302605628967285, -5.249359130859375, -5.737349510192871], [4.548421859741211, 2.443563222885132, -5.111689567565918, 2.5302658081054688, 3.4030885696411133, -5.197354793548584, -4.484293460845947, -5.226773738861084], [0.5931360125541687, 0.04294615983963013, 0.5382500290870667, 2.2054359912872314, -1.1841459274291992, -1.3994059562683105, -0.9216949939727783, -1.4637656211853027], [-2.1365795135498047, 0.3176107406616211, 1.447891116142273, -1.038922905921936, 0.2918347120285034, 1.9444787502288818, -1.200789213180542, -1.2980456352233887], [-1.1940162181854248, 1.8459187746047974, 0.011346906423568726, 0.04298239201307297, 1.5054537057876587, 0.4022875428199768, -2.3929762840270996, -2.796612501144409], [-3.3133702278137207, -0.4565460979938507, 1.7476965188980103, -2.0379316806793213, 0.5250468254089355, 2.9309043884277344, -1.2840874195098877, -1.6794942617416382], [-3.9928696155548096, -3.560121536254883, 1.4198896884918213, -3.0771350860595703, -2.139360189437866, 1.8284096717834473, 2.154869556427002, 2.9157867431640625], [-5.661750316619873, -5.481525421142578, 2.710667610168457, -4.667952537536621, -3.4197518825531006, 2.983499050140381, 3.094083070755005, 4.473386287689209]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 66 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 25: Astra

I’ll run fixed variants 34–35.
```execute
{"networks":["source"],"inputs":"/work/probes/batch17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.86126708984375, 1.2933350801467896, -4.927949905395508, 5.47182559967041, 0.867403507232666, -7.565708160400391, -3.1144638061523438, -5.502723693847656], [4.867058753967285, 2.3798282146453857, -5.16916036605835, 2.2251648902893066, 4.238502025604248, -4.834859371185303, -5.658255577087402, -6.005860805511475], [5.180135250091553, 1.2844531536102295, -4.568512916564941, 4.71453857421875, 0.9505739212036133, -6.711607456207275, -2.6800756454467773, -4.941052436828613], [4.304559230804443, 2.0093209743499756, -4.777482032775879, 1.8002045154571533, 3.899836540222168, -4.321052074432373, -4.92682409286499, -5.353269100189209], [-3.1849780082702637, -3.4985949993133545, 0.8901290893554688, -1.365963101387024, -3.3325626850128174, 0.06251628696918488, 3.244262456893921, 3.0848822593688965], [-6.97870397567749, -7.369507789611816, 2.8357839584350586, -5.569790363311768, -4.850675106048584, 2.787963390350342, 4.5935587882995605, 5.982410430908203], [5.2420854568481445, 0.6031554937362671, -2.847834348678589, 6.0800652503967285, -0.8902835249900818, -7.363605499267578, -3.1557977199554443, -4.570134162902832], [2.0322823524475098, -0.12187136709690094, 0.04522484540939331, 1.6472054719924927, -0.6106366515159607, -2.0173299312591553, -1.9756653308868408, -2.1689980030059814], [3.1083922386169434, 1.4322093725204468, -3.82737398147583, 2.8676395416259766, 0.9486944675445557, -4.633374214172363, -0.911588191986084, -3.1981446743011475], [6.774756908416748, 3.548031806945801, -7.174419403076172, 3.6968724727630615, 5.196429252624512, -7.4897284507751465, -7.213022232055664, -7.722413063049316], [-0.6754477620124817, -0.5920525789260864, 0.7032709121704102, 1.5909432172775269, -1.8239967823028564, -1.1008511781692505, 0.6474574208259583, 0.23088394105434418], [-1.9085807800292969, 0.2792717218399048, 1.2808566093444824, -0.8093819618225098, 0.2367505431175232, 1.71095609664917, -1.1357346773147583, -1.0966734886169434], [1.0898901224136353, 0.10443532466888428, -1.438277244567871, 2.090111017227173, -0.4919167757034302, -2.489596128463745, 0.2407103180885315, -0.9847856163978577], [-1.1387674808502197, -0.5811471939086914, -0.16657166182994843, -1.2259109020233154, 0.7638634443283081, 0.9039652943611145, -0.6631090641021729, -0.8960959315299988], [-2.893770456314087, -3.291879653930664, 0.8904460072517395, -0.9534948468208313, -3.343076705932617, -0.1170383095741272, 3.10986328125, 2.911064624786377], [-7.24017333984375, -7.791667461395264, 2.8287336826324463, -5.666364669799805, -5.121657848358154, 2.7818968296051025, 4.87550163269043, 6.247797966003418]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 65 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 26: Astra

I’ll run fixed variants 36–37.
```execute
{"networks":["source"],"inputs":"/work/probes/batch18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.3850626945495605, 1.9870530366897583, -4.898481369018555, 3.2123334407806396, 3.1609973907470703, -5.646998882293701, -5.059656143188477, -5.7384257316589355], [5.394280433654785, 1.2841066122055054, -4.534005165100098, 4.36135196685791, 1.2563902139663696, -6.475584983825684, -3.2798192501068115, -5.137451648712158], [4.61625862121582, 1.9594093561172485, -4.742282867431641, 2.4622490406036377, 3.244398832321167, -4.908004283905029, -4.534968852996826, -5.163214206695557], [3.8931586742401123, 1.2638741731643677, -3.673109769821167, 3.118379592895508, 1.1494661569595337, -4.875756740570068, -2.2041871547698975, -3.870140552520752], [-6.4906439781188965, -6.7231340408325195, 2.8144161701202393, -5.311029434204102, -4.233745098114014, 2.9673283100128174, 3.966202735900879, 5.387164115905762], [-4.207162380218506, -4.7872138023376465, 1.1182245016098022, -2.317031145095825, -4.078734874725342, 0.4052751660346985, 4.036411762237549, 4.038876056671143], [-2.239887237548828, 2.0699241161346436, 0.41236138343811035, -0.9272187948226929, 2.0790061950683594, 1.2520532608032227, -2.9420528411865234, -3.5086827278137207], [3.887420892715454, 0.1644514799118042, -1.8826545476913452, 4.70207405090332, -1.0989940166473389, -5.540695667266846, -2.264536142349243, -3.3200125694274902], [4.692577362060547, 3.6153903007507324, -6.050605773925781, 2.6062068939208984, 4.74848747253418, -5.81904935836792, -5.862576484680176, -6.309617042541504], [3.888716459274292, 2.2696735858917236, -4.4087042808532715, 2.832894802093506, 2.063563108444214, -5.136590480804443, -2.7424495220184326, -4.232209205627441], [-2.9084348678588867, -0.964543342590332, 2.5942203998565674, -1.6925616264343262, -0.9324193000793457, 2.740567445755005, -0.27303239703178406, -0.583351194858551], [-1.77461576461792, -1.4975160360336304, 1.5050938129425049, -0.020229002460837364, -2.126612663269043, 0.32582923769950867, 0.950143039226532, 1.2280185222625732], [-3.252180814743042, -1.6532961130142212, 1.4849172830581665, -2.9415664672851562, 0.47395819425582886, 2.964287042617798, -0.6859027147293091, -0.9992577433586121], [2.2696750164031982, 0.9949504137039185, -2.377453327178955, 2.83422589302063, 0.460208535194397, -3.658348321914673, -1.0680344104766846, -2.508680582046509], [-6.914208889007568, -7.295978546142578, 2.832113027572632, -5.495086669921875, -4.672562122344971, 2.9391086101531982, 4.404410362243652, 5.835590839385986], [-4.640471935272217, -4.9958906173706055, 1.1540578603744507, -2.3268866539001465, -4.3489089012146, 0.3723630905151367, 4.321324348449707, 4.3254194259643555]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 64 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 27: Astra

I’ll run fixed variants 38–39.
```execute
{"networks":["source"],"inputs":"/work/probes/batch19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.422314643859863, 1.563260793685913, -4.288862228393555, 2.2477591037750244, 3.1765902042388916, -4.283412456512451, -4.383452415466309, -5.127438068389893], [4.521989822387695, 1.9151198863983154, -4.483580589294434, 2.888632297515869, 2.7394468784332275, -4.972691059112549, -3.967987060546875, -5.0031023025512695], [3.869995594024658, 1.2959084510803223, -4.070376396179199, 1.705928921699524, 3.172977924346924, -3.7326953411102295, -4.053982257843018, -4.774759292602539], [4.009677886962891, 1.6276195049285889, -3.935129404067993, 2.8362977504730225, 1.9604079723358154, -4.6993913650512695, -2.9553468227386475, -4.252140522003174], [-5.728940010070801, -5.677076816558838, 2.672774076461792, -4.874101161956787, -3.2607274055480957, 3.1030030250549316, 3.134519338607788, 4.392831802368164], [-5.943892478942871, -6.825717449188232, 1.7535032033920288, -4.51440954208374, -4.448446750640869, 1.8338596820831299, 4.72574520111084, 5.214816093444824], [-2.160011053085327, 0.9798263311386108, 1.1417810916900635, -1.3957303762435913, 1.3558907508850098, 1.9281632900238037, -2.207463502883911, -2.997539758682251], [2.7384564876556396, 0.5384430289268494, -2.2575912475585938, 2.1053271293640137, 0.462090402841568, -3.3446733951568604, -1.401664137840271, -2.5039148330688477], [6.478715419769287, 2.516544818878174, -6.656144142150879, 3.224777936935425, 4.840538501739502, -6.515657901763916, -6.680652141571045, -7.457900047302246], [4.468727111816406, 3.157838821411133, -5.681309223175049, 2.4252700805664062, 4.249905586242676, -5.384523391723633, -5.067525863647461, -5.702366352081299], [-2.6054840087890625, -0.16470062732696533, 2.5095021724700928, -1.3297630548477173, -0.34125852584838867, 2.6730592250823975, -0.9370585680007935, -1.5654438734054565], [-1.6824520826339722, 2.2935402393341064, 0.3309841752052307, -0.006176788359880447, 1.7622170448303223, 0.6510335803031921, -2.7186954021453857, -3.3050036430358887], [-1.518709659576416, 0.3949114680290222, 0.7488958835601807, -1.152884602546692, 1.5985206365585327, 1.7090156078338623, -2.4042420387268066, -3.1920387744903564], [-2.2472646236419678, -1.8889806270599365, 0.5032281279563904, -1.4814375638961792, -0.9537819623947144, 1.1056435108184814, 1.1036765575408936, 1.0008810758590698], [-5.565267086029053, -5.347412586212158, 2.542019844055176, -4.677572727203369, -2.9505233764648438, 3.096999406814575, 2.8484373092651367, 4.081878662109375], [-4.795637607574463, -5.365560531616211, 1.074515461921692, -3.6915788650512695, -3.356829881668091, 1.342670202255249, 3.857954502105713, 3.994425058364868]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 63 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 28: Astra

I’ll run fixed variants 40–41.
```execute
{"networks":["source"],"inputs":"/work/probes/batch20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.659589767456055, 1.623029112815857, -4.360743045806885, 2.7064192295074463, 2.705443859100342, -4.903671741485596, -4.162719249725342, -4.989162921905518], [5.1697211265563965, 1.664430856704712, -4.826750755310059, 3.18196177482605, 2.973459005355835, -5.2231669425964355, -4.304913520812988, -5.6091413497924805], [3.4683399200439453, 1.4285945892333984, -3.6227779388427734, 1.8307976722717285, 2.3440487384796143, -3.728940486907959, -3.1779181957244873, -3.880235195159912], [4.3415303230285645, 1.5781358480453491, -4.352907657623291, 2.5789804458618164, 2.800144910812378, -4.422221660614014, -3.7253975868225098, -4.910532474517822], [-5.092121601104736, -4.842796802520752, 2.37955379486084, -4.326473712921143, -2.977303981781006, 2.5977249145507812, 2.7872040271759033, 3.985797882080078], [-4.718648910522461, -4.9226274490356445, 1.8503936529159546, -4.080332279205322, -2.687218427658081, 2.328190326690674, 2.887866497039795, 3.6339850425720215], [4.5800065994262695, 0.4111155569553375, -2.5862526893615723, 3.347203493118286, 0.5378503799438477, -4.920198440551758, -3.5098366737365723, -4.084205627441406], [5.405972003936768, 0.9545574188232422, -4.147500514984131, 3.8300840854644775, 1.5109124183654785, -5.831418991088867, -3.6525368690490723, -5.058570861816406], [4.1087188720703125, 3.689225435256958, -5.571869373321533, 1.8546520471572876, 5.0955328941345215, -4.9056715965271, -6.10416841506958, -6.305371284484863], [5.735918045043945, 3.6028125286102295, -6.721701145172119, 3.0237019062042236, 5.438043594360352, -6.517400741577148, -7.048213481903076, -7.423141956329346], [-2.884580373764038, 0.24677608907222748, 1.9579668045043945, -1.5023823976516724, 0.2589482069015503, 2.5701887607574463, -1.2706758975982666, -1.7349432706832886], [-1.2348288297653198, 0.6677348613739014, 1.028972864151001, -0.12510600686073303, 0.4076817035675049, 1.1314871311187744, -1.0788203477859497, -1.8169645071029663], [-3.1409285068511963, -0.5418689250946045, 1.3749737739562988, -2.4325509071350098, 0.522820770740509, 2.5939736366271973, -0.909652829170227, -1.0627293586730957], [0.06634528934955597, 1.1404443979263306, -0.6721525192260742, 0.09930547326803207, 1.7359980344772339, -0.032724618911743164, -2.2022976875305176, -2.7775819301605225], [-5.848574638366699, -5.668774604797363, 2.484147548675537, -5.034480571746826, -3.1416051387786865, 2.982607126235962, 3.1290018558502197, 4.436788558959961], [-3.8531911373138428, -4.162466049194336, 1.1591596603393555, -3.4215002059936523, -2.164220094680786, 1.7181026935577393, 2.614839553833008, 2.921811580657959]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 62 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 29: Astra

I’ll run fixed variants 42–43.
```execute
{"networks":["source"],"inputs":"/work/probes/batch21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.800220489501953, 1.129692792892456, -4.957799911499023, 5.458060264587402, 0.6716369986534119, -7.54157829284668, -2.6973705291748047, -5.342537879943848], [6.041417121887207, 1.6634845733642578, -4.936219692230225, 4.091437816619873, 2.433746099472046, -6.422820091247559, -4.740879535675049, -5.997488021850586], [4.308645248413086, 0.9617447853088379, -4.135603904724121, 4.3997602462768555, 0.3215857148170471, -6.134751796722412, -1.4084841012954712, -4.008362770080566], [5.531215190887451, 1.736163854598999, -5.018050670623779, 3.208242177963257, 3.163522481918335, -5.596169948577881, -4.895836353302002, -5.932960510253906], [-2.5388927459716797, -2.8160901069641113, 0.7043096423149109, -0.5600161552429199, -2.996123790740967, -0.280841588973999, 2.8454792499542236, 2.510974645614624], [-3.5776724815368652, -4.697473526000977, 0.8574785590171814, -2.162709951400757, -3.625645637512207, 0.4454593062400818, 3.714473009109497, 3.5322277545928955], [5.98714542388916, 0.32258927822113037, -3.1310667991638184, 6.433865070343018, -0.8574230074882507, -7.767599105834961, -3.71462082862854, -5.139743328094482], [4.927234649658203, 0.35963863134384155, -1.795756459236145, 5.453991889953613, -0.8188631534576416, -6.119894981384277, -4.2707695960998535, -4.974728107452393], [6.626280784606934, 1.962157964706421, -6.058008670806885, 4.9722490310668945, 2.2233192920684814, -7.796858310699463, -4.257473468780518, -6.566173076629639], [7.731842041015625, 2.8078391551971436, -7.253564834594727, 5.025487422943115, 4.035238742828369, -8.531928062438965, -6.481364727020264, -8.004137992858887], [-0.655495285987854, 0.12227895855903625, -0.2687557339668274, 1.1960781812667847, -0.5987723469734192, -0.8551706671714783, 0.4241957366466522, -0.2950957417488098], [-2.840815782546997, 0.47897693514823914, 1.384938359260559, -1.0883510112762451, 0.5060782432556152, 2.1632988452911377, -1.2316478490829468, -1.8186769485473633], [0.9544225335121155, 0.48264583945274353, -1.4767086505889893, 1.7434662580490112, 0.05038212984800339, -2.095015287399292, -0.21429622173309326, -1.2100543975830078], [2.9905827045440674, 1.4891632795333862, -2.7443087100982666, 2.494124412536621, 1.8259449005126953, -3.3367667198181152, -3.05301570892334, -3.764862060546875], [-2.964479684829712, -3.145810604095459, 1.1248998641967773, -1.195325493812561, -3.01123309135437, 0.3609012961387634, 2.652766227722168, 2.8951163291931152], [-3.2636477947235107, -4.2800164222717285, 0.5222640037536621, -1.3186908960342407, -3.7462704181671143, -0.2063039243221283, 3.893899917602539, 3.286606550216675]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 61 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 30: Astra

I’ll run fixed variants 44–45.
```execute
{"networks":["source"],"inputs":"/work/probes/batch22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.376143932342529, 1.6144919395446777, -5.202537536621094, 4.494739055633545, 2.1442720890045166, -7.082891941070557, -4.694418430328369, -6.189377307891846], [5.483731269836426, 1.5093598365783691, -5.006838321685791, 4.1542649269104, 1.7089530229568481, -6.519099235534668, -3.2844393253326416, -5.346956253051758], [5.8440961837768555, 1.4651703834533691, -4.847540378570557, 4.219716548919678, 1.8134950399398804, -6.63780403137207, -4.062037467956543, -5.651975154876709], [4.496448993682861, 1.3669624328613281, -4.3773908615112305, 3.3272714614868164, 1.5163967609405518, -5.4549479484558105, -2.491203546524048, -4.423123359680176], [1.5135804414749146, -0.9291113615036011, -1.3982023000717163, 1.3376585245132446, -0.7095969319343567, -2.302886486053467, -0.04260450601577759, -0.8164799213409424], [-4.871834754943848, -4.850073337554932, 1.6558610200881958, -2.9451754093170166, -4.1055121421813965, 1.0120134353637695, 3.7560460567474365, 4.436395645141602], [4.1788010597229, 0.38231563568115234, -2.0718295574188232, 4.093881130218506, -0.013964078389108181, -5.010615825653076, -3.346421241760254, -3.913456439971924], [-0.2921702563762665, -1.7290635108947754, 0.7492418885231018, 1.0112907886505127, -2.2314624786376953, -0.846519410610199, 0.9387664794921875, 0.6354990601539612], [5.627053260803223, 2.4248759746551514, -5.762899398803711, 3.107651710510254, 3.6445953845977783, -6.252684593200684, -5.221487045288086, -6.073673248291016], [3.8681528568267822, 2.4205431938171387, -4.492486000061035, 2.7838752269744873, 2.314556837081909, -5.245896339416504, -3.0307822227478027, -4.205198764801025], [2.179009199142456, -0.391358345746994, -0.48630744218826294, 2.3873257637023926, -0.6351292133331299, -2.374802350997925, -1.762178659439087, -2.1594903469085693], [-2.2364041805267334, -2.4809770584106445, 1.8170095682144165, -1.031640648841858, -2.555727243423462, 0.8700367212295532, 1.4564841985702515, 1.8418954610824585], [3.4660074710845947, 0.966293215751648, -3.157433271408081, 1.9540505409240723, 1.960386872291565, -3.4135658740997314, -3.3411026000976562, -3.8074045181274414], [1.3009605407714844, 0.9206281900405884, -2.16056227684021, 0.8875784277915955, 1.1730420589447021, -1.9329414367675781, -1.334551215171814, -1.8035063743591309], [0.1309834122657776, -2.016605854034424, -0.24939827620983124, 1.0050709247589111, -2.0579216480255127, -1.5231883525848389, 1.2579799890518188, 0.7024757862091064], [-5.484705448150635, -5.601271629333496, 1.9186627864837646, -3.483126640319824, -4.519211292266846, 1.3219263553619385, 4.145944595336914, 4.998391151428223]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 60 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 31: Astra

I’ll run fixed variants 46–47.
```execute
{"networks":["source"],"inputs":"/work/probes/batch23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.817363739013672, 2.1486659049987793, -3.8394410610198975, 1.7676434516906738, 2.5879876613616943, -3.603081464767456, -2.7764430046081543, -3.665117025375366], [4.009599685668945, 1.9632271528244019, -4.428180694580078, 2.3515431880950928, 3.0436220169067383, -4.331696033477783, -3.84311580657959, -4.767678737640381], [2.28469181060791, 1.9656710624694824, -3.3799850940704346, 1.2825391292572021, 2.4976487159729004, -2.8660244941711426, -2.448892116546631, -3.241442918777466], [3.618544340133667, 1.6216753721237183, -3.993436336517334, 2.2057313919067383, 2.496175765991211, -3.981095790863037, -3.037968873977661, -4.211108684539795], [-4.190987586975098, -5.187774181365967, 1.0173685550689697, -3.8186380863189697, -2.8296828269958496, 1.4429068565368652, 3.55843448638916, 3.459805488586426], [-6.141544342041016, -6.899202823638916, 1.9797892570495605, -4.905458450317383, -4.268165588378906, 2.1960761547088623, 4.589360237121582, 5.2300190925598145], [0.9469442367553711, 0.8217473030090332, -0.4424208998680115, 1.8244662284851074, -0.21768935024738312, -1.9404139518737793, -0.973263144493103, -1.700919508934021], [1.3506289720535278, 0.6098437309265137, -1.434200644493103, 1.6415983438491821, -0.07516447454690933, -2.4906105995178223, -0.27243342995643616, -1.278268814086914], [3.496140241622925, 3.829174041748047, -5.388416290283203, 1.81383216381073, 4.824825286865234, -4.575462341308594, -5.279253959655762, -5.775391578674316], [6.122331619262695, 4.6628007888793945, -7.864046573638916, 3.2966272830963135, 6.614094257354736, -7.198800086975098, -7.993328094482422, -8.552906036376953], [-1.1787999868392944, -0.8096868991851807, 1.512180209159851, -0.05758585035800934, -1.3565280437469482, 0.7598931193351746, 0.4386478662490845, -0.06376766413450241], [-1.9339144229888916, 2.5890860557556152, 0.37354975938796997, -0.09583863615989685, 1.9140515327453613, 0.7170658111572266, -3.02422833442688, -3.7057344913482666], [-0.3250676691532135, 0.2497609257698059, -0.8324351906776428, -0.8482595682144165, 1.333037257194519, 0.06975266337394714, -1.0337681770324707, -1.6690490245819092], [0.7351091504096985, 1.5218056440353394, -1.5766403675079346, 0.7137951850891113, 1.7822283506393433, -1.1399564743041992, -2.0655336380004883, -2.73652982711792], [-3.1216471195220947, -3.656294107437134, 0.69615638256073, -3.1008052825927734, -1.7354326248168945, 1.303788185119629, 2.39058256149292, 2.3259167671203613], [-5.466039180755615, -6.1167473793029785, 1.476537823677063, -4.464659690856934, -3.700904130935669, 1.8302483558654785, 4.184009552001953, 4.544878005981445]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 59 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 32: Astra

I’ll run fixed variants 48–49.
```execute
{"networks":["source"],"inputs":"/work/probes/batch24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.587000370025635, 2.508915662765503, -5.908141136169434, 2.8427298069000244, 4.331755638122559, -5.808109283447266, -5.884490013122559, -6.4578704833984375], [4.2488203048706055, 2.2715580463409424, -4.918936252593994, 2.387500286102295, 3.5094189643859863, -4.5587592124938965, -4.3311309814453125, -5.241204738616943], [4.52522611618042, 1.8620606660842896, -4.849530220031738, 2.2206711769104004, 3.3981971740722656, -4.693582534790039, -4.432556629180908, -5.213429927825928], [3.7834534645080566, 2.540240526199341, -5.009048938751221, 1.8764196634292603, 3.873520851135254, -4.179926872253418, -4.283575534820557, -5.19052791595459], [-6.030409812927246, -6.597181797027588, 2.519810438156128, -4.902783393859863, -4.400317668914795, 2.4100937843322754, 4.100487232208252, 5.308629035949707], [-4.721667289733887, -4.043041229248047, 2.2713751792907715, -3.7079267501831055, -2.237675428390503, 2.8445496559143066, 2.1501471996307373, 2.963141441345215], [2.5934488773345947, 0.136678084731102, -0.8531513810157776, 1.4237436056137085, 0.7630851864814758, -1.8878369331359863, -2.8364062309265137, -2.8707995414733887], [3.3705689907073975, 0.6695681810379028, -3.077773332595825, 2.590914249420166, 0.5245468020439148, -4.367471694946289, -1.489881992340088, -2.99245285987854], [5.6440348625183105, 3.899275302886963, -6.944607257843018, 3.2346463203430176, 5.180353164672852, -6.716457843780518, -6.472501754760742, -7.203263282775879], [5.969939708709717, 4.373176097869873, -7.450415134429932, 3.169771671295166, 6.3008198738098145, -6.916616439819336, -7.952086448669434, -8.369665145874023], [-2.1585464477539062, -1.5934956073760986, 3.1414031982421875, -1.4716111421585083, -1.5900859832763672, 2.4836108684539795, -0.4233587682247162, -0.6004669070243835], [-2.0861289501190186, 1.7682174444198608, 0.9534100294113159, -0.40502727031707764, 1.3592674732208252, 1.3611631393432617, -2.4139363765716553, -2.9481863975524902], [-1.4678633213043213, 0.0023064613342285156, -0.18734942376613617, -1.668460488319397, 1.4953893423080444, 1.1057965755462646, -1.546858549118042, -1.6319208145141602], [-3.6892592906951904, -1.032400131225586, 2.106623411178589, -2.2965526580810547, -0.1286853551864624, 3.140624523162842, -0.34747201204299927, -0.9164301753044128], [-5.966668605804443, -6.6473283767700195, 2.303887128829956, -4.870023250579834, -4.22078275680542, 2.347167730331421, 4.0807342529296875, 5.176112651824951], [-5.0512237548828125, -4.225409030914307, 2.3427786827087402, -3.9325742721557617, -2.2524728775024414, 3.057495594024658, 2.1524806022644043, 3.0470213890075684]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 58 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 33: Astra

I’ll run fixed variants 50–51.
```execute
{"networks":["source"],"inputs":"/work/probes/batch25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.636813640594482, 1.4436286687850952, -5.051947116851807, 4.31610107421875, 2.4273855686187744, -6.835273742675781, -5.228003025054932, -6.425189018249512], [4.358011722564697, 1.5594146251678467, -3.696428060531616, 2.8164126873016357, 2.1573171615600586, -4.660511493682861, -3.9508275985717773, -4.500225067138672], [5.249209880828857, 1.4972927570343018, -4.66982889175415, 2.9870007038116455, 2.8025498390197754, -5.336586952209473, -4.484048843383789, -5.5038909912109375], [4.09836483001709, 1.3151979446411133, -3.446699380874634, 2.9616169929504395, 1.5419350862503052, -4.684138774871826, -3.145942211151123, -4.101507663726807], [-2.5212647914886475, -2.4909980297088623, 0.7158443927764893, -1.3994176387786865, -1.9001562595367432, 0.6301231980323792, 1.8829865455627441, 2.1313765048980713], [-2.045518398284912, -2.4787540435791016, 0.5552851557731628, -0.47093355655670166, -2.4092116355895996, -0.13521990180015564, 2.1669862270355225, 2.0966720581054688], [2.813380241394043, -0.16264906525611877, -0.6763299107551575, 2.8508477210998535, -0.9551536440849304, -3.4565086364746094, -2.0793020725250244, -2.5539777278900146], [4.496773719787598, 0.4511415958404541, -1.7934292554855347, 4.785226821899414, -0.5109090805053711, -5.568819046020508, -3.9037933349609375, -4.516210079193115], [6.6952104568481445, 1.9195891618728638, -5.849793434143066, 4.822844982147217, 2.174609422683716, -7.789534091949463, -4.52518367767334, -6.4780707359313965], [5.7146759033203125, 2.585275888442993, -5.65782356262207, 3.870194673538208, 2.8599483966827393, -6.970037937164307, -4.50659704208374, -5.855861186981201], [-0.5185321569442749, 1.0427284240722656, -0.15553009510040283, 0.28141435980796814, 1.1243400573730469, 0.20861148834228516, -1.760062575340271, -1.7287242412567139], [-1.684262752532959, 1.299777865409851, 0.35685110092163086, -0.3623923063278198, 1.3323304653167725, 0.9719303250312805, -2.045062780380249, -1.9919148683547974], [-0.14423350989818573, 0.9474523067474365, -0.3613588213920593, 0.5447287559509277, 1.124147891998291, 0.02188209444284439, -1.6625771522521973, -1.9508841037750244], [0.5772923827171326, 0.6435797214508057, -1.1004421710968018, 1.2032147645950317, 0.6539496779441833, -1.1411888599395752, -1.163060188293457, -1.5226857662200928], [-1.765655279159546, -1.7297476530075073, 0.35256749391555786, -0.540456235408783, -1.5380529165267944, 0.09787444770336151, 1.4648818969726562, 1.4809794425964355], [-1.4362666606903076, -2.0218381881713867, 0.3872082233428955, 0.3023832440376282, -2.294369697570801, -0.629291832447052, 1.9347589015960693, 1.601871132850647]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 57 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 34: Astra

I’ll run fixed variants 52–53.
```execute
{"networks":["source"],"inputs":"/work/probes/batch26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.743078708648682, 2.330009937286377, -5.278085231781006, 2.6788370609283447, 3.703291416168213, -5.116304874420166, -4.771129608154297, -5.666682243347168], [5.434447765350342, 1.390460729598999, -4.230403423309326, 4.680874347686768, 1.1599297523498535, -6.669171333312988, -3.6336143016815186, -5.16689920425415], [4.031484127044678, 2.4834487438201904, -5.148170471191406, 2.062626600265503, 3.826307535171509, -4.452639102935791, -4.380462646484375, -5.263970375061035], [4.746878147125244, 1.3030414581298828, -3.9594287872314453, 3.7491872310638428, 1.2775042057037354, -5.683518886566162, -3.120136260986328, -4.582422733306885], [-3.1928443908691406, -2.4008989334106445, 1.1497197151184082, -2.761873483657837, -1.0321835279464722, 1.895263433456421, 1.1722830533981323, 1.7186434268951416], [-2.1515045166015625, -2.421029567718506, 0.48915284872055054, -0.541763961315155, -2.2771236896514893, -0.04342934861779213, 2.125535011291504, 2.066134452819824], [3.4794082641601562, 0.8593138456344604, -2.2673327922821045, 2.869641065597534, 0.8800981640815735, -3.909043073654175, -2.888963460922241, -3.487903118133545], [2.549875497817993, -0.3704819083213806, -0.9994699954986572, 3.4165844917297363, -1.4216731786727905, -3.8679800033569336, -1.0495949983596802, -1.911303162574768], [5.559267520904541, 4.5041656494140625, -7.393808841705322, 2.676467180252075, 6.608190059661865, -6.5182719230651855, -7.953486442565918, -8.289767265319824], [7.009927749633789, 2.6019656658172607, -6.260982990264893, 5.131165504455566, 2.9114999771118164, -8.35135555267334, -5.466070175170898, -7.0359649658203125], [2.442228317260742, 0.5897414684295654, -1.5595866441726685, 2.1147563457489014, 0.5938024520874023, -2.6980135440826416, -2.0671191215515137, -2.585664987564087], [-0.0784800797700882, 0.6212466955184937, -0.5614071488380432, 0.7896432280540466, 0.676315426826477, -0.5268644094467163, -1.2538362741470337, -1.2124388217926025], [-0.20954425632953644, 2.4601099491119385, -1.336462140083313, 0.2736019492149353, 2.6521060466766357, -0.678805410861969, -3.0973410606384277, -3.4584946632385254], [1.1256849765777588, 1.0331132411956787, -1.6055819988250732, 1.8134962320327759, 0.8010423183441162, -2.0982742309570312, -1.3318803310394287, -1.9756183624267578], [-3.4512226581573486, -1.8149785995483398, 1.2720386981964111, -2.865170955657959, -0.4524015784263611, 2.3557465076446533, 0.51480633020401, 0.8366217017173767], [-0.3643593490123749, -1.0735034942626953, -0.20469124615192413, 1.1720800399780273, -1.49980628490448, -1.1650147438049316, 1.1315937042236328, 0.5916933417320251]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 56 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 35: Astra

I’ll run fixed variants 54–55.
```execute
{"networks":["source"],"inputs":"/work/probes/batch27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.051835060119629, 1.5820802450180054, -5.361089706420898, 5.006712436676025, 2.190005302429199, -7.664182186126709, -5.2520880699157715, -6.751846790313721], [3.9184019565582275, 2.0306692123413086, -4.080347537994385, 2.467658042907715, 2.8890185356140137, -4.3164801597595215, -3.917964458465576, -4.621335506439209], [6.627690315246582, 1.426133155822754, -5.163226127624512, 4.668734550476074, 2.0082969665527344, -7.216190338134766, -4.730629920959473, -6.326827526092529], [3.6723732948303223, 1.7616108655929565, -4.076364517211914, 2.189516305923462, 2.722480058670044, -4.054609298706055, -3.3443589210510254, -4.333262920379639], [-2.1647591590881348, -3.3589603900909424, 0.46867913007736206, -0.5637823343276978, -3.228328227996826, -0.6066700220108032, 3.1480047702789307, 2.411038875579834], [-6.668003559112549, -7.828207492828369, 1.6239559650421143, -5.178420066833496, -4.852418899536133, 1.9436924457550049, 5.504373073577881, 5.699251651763916], [2.965188980102539, -0.302910715341568, -0.3317042589187622, 3.6826107501983643, -1.5254753828048706, -3.8896100521087646, -2.490651845932007, -3.0380516052246094], [3.8827590942382812, 0.9645119905471802, -2.5300803184509277, 3.4144067764282227, 0.6846792697906494, -4.656038761138916, -2.941781997680664, -3.7277626991271973], [5.519701957702637, 2.4912219047546387, -5.471367359161377, 3.600773811340332, 2.6719682216644287, -6.695758819580078, -4.2734694480896, -5.534502983093262], [4.917684555053711, 2.856793165206909, -5.769602298736572, 3.024019718170166, 3.778252124786377, -5.7562665939331055, -4.659152984619141, -5.818126678466797], [-0.5667504668235779, 1.28986394405365, -0.1704695224761963, 0.5556280612945557, 1.1003015041351318, -0.047800805419683456, -1.74863600730896, -1.786719560623169], [-1.870593786239624, 0.38978058099746704, 1.4159444570541382, -0.5336658358573914, 0.17914310097694397, 1.6427257061004639, -0.92286217212677, -1.6998282670974731], [1.4344985485076904, 0.11505154520273209, -1.4682103395462036, 2.371586799621582, -0.567560613155365, -2.834059953689575, -0.05018210411071777, -1.303257942199707], [-0.010940689593553543, 0.7677837610244751, -0.7491393685340881, 0.30144867300987244, 1.1792889833450317, -0.21345508098602295, -1.3882627487182617, -2.2197790145874023], [-1.486048936843872, -2.881366014480591, -0.0938182920217514, 0.5439944267272949, -3.2104907035827637, -1.5591788291931152, 3.1952877044677734, 1.7951339483261108], [-5.2124457359313965, -6.233463287353516, 1.0107086896896362, -3.8576035499572754, -4.034274578094482, 1.1986825466156006, 4.736087799072266, 4.501470565795898]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 55 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 36: Astra

I’ll run fixed variants 56–57.
```execute
{"networks":["source"],"inputs":"/work/probes/batch28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.199922561645508, 1.8638522624969482, -5.2484259605407715, 4.0303874015808105, 2.8485119342803955, -6.5718560218811035, -5.153295040130615, -6.330556869506836], [4.351668357849121, 1.2790122032165527, -3.676372766494751, 3.370584487915039, 1.2576806545257568, -5.203332901000977, -2.9026808738708496, -4.26747465133667], [5.534683704376221, 1.965517282485962, -5.1973795890808105, 3.3345775604248047, 3.2263784408569336, -5.845107555389404, -5.030401706695557, -6.01758337020874], [3.0637927055358887, 1.153545618057251, -3.0602359771728516, 2.2895922660827637, 1.094712734222412, -3.87041974067688, -1.6999940872192383, -3.098102331161499], [-2.1312990188598633, -3.1100571155548096, 0.36664146184921265, -1.042462944984436, -2.547914743423462, -0.05735011026263237, 2.68157958984375, 2.2067930698394775], [-5.049861907958984, -5.137185096740723, 1.8089832067489624, -3.2734463214874268, -4.145002841949463, 1.23598313331604, 3.8370866775512695, 4.563070774078369], [0.08267004042863846, 2.3680057525634766, -1.5093169212341309, 0.5393424034118652, 2.584859848022461, -0.8772380948066711, -2.9371581077575684, -3.3289191722869873], [3.061481237411499, -0.0869234949350357, -0.6323217153549194, 4.057475566864014, -1.5113855600357056, -4.348062515258789, -2.4453415870666504, -3.0633318424224854], [6.156653881072998, 2.3062660694122314, -5.9183669090271, 3.617084264755249, 3.432591199874878, -6.799049377441406, -5.35255241394043, -6.444051742553711], [6.8642191886901855, 2.8983988761901855, -6.837936878204346, 4.237977981567383, 4.152576446533203, -7.723450183868408, -6.0509233474731445, -7.377872467041016], [-0.8410195708274841, 1.4192737340927124, 0.4408668279647827, 0.8210400342941284, 0.8183912038803101, 0.14276839792728424, -1.753815770149231, -2.1582493782043457], [-1.7029837369918823, -1.7582248449325562, 1.3897987604141235, 0.4672793745994568, -2.667294502258301, -0.23580080270767212, 1.4683358669281006, 1.4497116804122925], [2.0972840785980225, 1.4288281202316284, -2.344909906387329, 1.7457486391067505, 1.7339755296707153, -2.4860925674438477, -2.422715663909912, -3.1160237789154053], [0.6863334774971008, 0.0984097272157669, -1.2669202089309692, 1.3316656351089478, -0.15220269560813904, -1.730978012084961, 0.07176975905895233, -0.8497799038887024], [-0.1632644683122635, -1.5322426557540894, -0.5875928401947021, 1.1280771493911743, -1.7956459522247314, -1.6475551128387451, 1.6211466789245605, 0.4705349802970886], [-5.458495616912842, -5.660958290100098, 1.8622515201568604, -3.4882988929748535, -4.513749599456787, 1.281524419784546, 4.216999530792236, 4.963734149932861]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 54 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 37: Astra

I’ll run fixed variants 58–59.
```execute
{"networks":["source"],"inputs":"/work/probes/batch29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.1142401695251465, 1.5792815685272217, -4.524684429168701, 3.3953728675842285, 2.2484753131866455, -5.571915626525879, -3.9226770401000977, -5.212219715118408], [5.031663417816162, 1.5463885068893433, -4.026529788970947, 4.360292911529541, 1.247949481010437, -6.2901082038879395, -3.5539281368255615, -4.942607879638672], [4.728004455566406, 1.4600507020950317, -4.349976062774658, 3.438753843307495, 1.7089009284973145, -5.50788688659668, -3.0347745418548584, -4.712535858154297], [4.152266025543213, 1.362640142440796, -3.664322853088379, 3.438230514526367, 1.1672495603561401, -5.240710735321045, -2.648834705352783, -4.130578517913818], [-3.8004226684570312, -3.5797886848449707, 1.6379302740097046, -2.915733575820923, -2.342911958694458, 1.786958932876587, 2.1630733013153076, 3.0324747562408447], [-4.788543701171875, -5.27741003036499, 1.4508808851242065, -2.7292871475219727, -4.49423885345459, 0.7051604390144348, 4.272536277770996, 4.5720601081848145], [3.5943989753723145, 0.5641114115715027, -2.334127187728882, 2.7985243797302246, 0.648882269859314, -4.011503219604492, -2.615590810775757, -3.3622851371765137], [3.318798780441284, 0.1260233223438263, -1.757569432258606, 4.083960056304932, -1.087851643562317, -5.004458427429199, -1.6004188060760498, -2.6648075580596924], [3.845856189727783, 2.1537859439849854, -4.51978063583374, 2.3691442012786865, 2.543372869491577, -4.715559959411621, -3.0362894535064697, -4.273853302001953], [6.190079212188721, 2.3868367671966553, -5.911514759063721, 4.387884616851807, 2.589423656463623, -7.394659996032715, -4.42296028137207, -6.235904216766357], [1.8099138736724854, -0.29098254442214966, -0.5601414442062378, 1.3565751314163208, -0.13945338129997253, -1.508408546447754, -1.3238201141357422, -1.7584254741668701], [0.09618376195430756, 0.6014689207077026, -0.8535505533218384, 0.8869729042053223, 0.4843147397041321, -0.9907888770103455, -0.730169951915741, -0.9372300505638123], [-1.519134521484375, 1.1260693073272705, 0.35525745153427124, -0.4748041033744812, 1.3394176959991455, 1.038961410522461, -1.9515380859375, -2.3597536087036133], [-0.5597986578941345, -1.5338245630264282, -0.6685482859611511, 0.44329923391342163, -1.5703667402267456, -1.2763524055480957, 1.758067011833191, 0.7529293894767761], [-4.589346408843994, -4.535918235778809, 1.8042092323303223, -3.4798340797424316, -2.9056625366210938, 1.9862709045410156, 2.749807834625244, 3.728461265563965], [-4.662661075592041, -5.051993370056152, 1.3705240488052368, -2.4212746620178223, -4.429710865020752, 0.5592395067214966, 4.211267471313477, 4.440079689025879]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 53 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 38: Astra

I’ll run fixed variants 60–61.
```execute
{"networks":["source"],"inputs":"/work/probes/batch30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.45129132270813, 1.480430245399475, -3.5541889667510986, 2.4784657955169678, 1.7840490341186523, -4.083134651184082, -2.4230422973632812, -3.7419686317443848], [3.221669912338257, 2.292999029159546, -4.093033313751221, 1.8685479164123535, 3.054356336593628, -3.8318114280700684, -3.6139793395996094, -4.262150764465332], [2.9671013355255127, 1.4138343334197998, -3.2622740268707275, 2.02579927444458, 1.7524858713150024, -3.5344510078430176, -2.1469857692718506, -3.352160930633545], [3.234473943710327, 2.1461119651794434, -4.3062567710876465, 1.5976799726486206, 3.2289845943450928, -3.6879193782806396, -3.4792819023132324, -4.270751953125], [-3.6117796897888184, -3.135503053665161, 1.732729434967041, -2.7149903774261475, -1.943878412246704, 2.032337188720703, 1.8900223970413208, 2.395294427871704], [-5.163032054901123, -5.839988708496094, 1.69171941280365, -4.819296836853027, -2.961390256881714, 2.2981653213500977, 3.5643064975738525, 4.012113094329834], [-0.7903614640235901, 1.4461125135421753, 0.12800255417823792, -0.1041814312338829, 1.2640401124954224, 0.39904284477233887, -1.8281872272491455, -2.633335590362549], [2.857506036758423, 1.2093571424484253, -2.6799111366271973, 2.1842846870422363, 1.0357036590576172, -3.6582212448120117, -1.9616968631744385, -2.900343418121338], [5.513674259185791, 3.6464571952819824, -6.860175132751465, 2.7711739540100098, 5.457981109619141, -6.368982315063477, -6.697320938110352, -7.182371139526367], [4.0459771156311035, 3.3508174419403076, -5.63115930557251, 2.1593852043151855, 4.547530651092529, -4.909610748291016, -5.049353122711182, -5.737247943878174], [-1.4379804134368896, 0.8012361526489258, 1.4632227420806885, -0.23097851872444153, 0.15235765278339386, 1.2825226783752441, -1.1932626962661743, -1.8843262195587158], [0.7973824739456177, 1.9364347457885742, -1.911737322807312, 0.6629108190536499, 1.888717770576477, -1.6617348194122314, -1.7605661153793335, -2.268671989440918], [-1.8132164478302002, 0.19113832712173462, 0.8802464604377747, -1.0761914253234863, 0.47500079870224, 1.4987719058990479, -0.8647022843360901, -1.4960083961486816], [-0.06728199869394302, 0.9470263719558716, -1.2725404500961304, -0.5196998119354248, 1.9993246793746948, -0.2852279841899872, -1.8593398332595825, -2.558749198913574], [-4.021455764770508, -3.1352367401123047, 1.8894188404083252, -2.958139419555664, -1.815820574760437, 2.4019503593444824, 1.7466222047805786, 2.2255876064300537], [-4.348043441772461, -5.0552825927734375, 1.0171021223068237, -4.191390037536621, -2.490339756011963, 1.718595027923584, 3.29421329498291, 3.317044734954834]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 52 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 39: Astra

I’ll run the final batch of the fixed illustration bank.
```execute
{"networks":["source"],"inputs":"/work/probes/batch31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.242673397064209, 1.238851547241211, -4.45140266418457, 3.3108694553375244, 2.1713650226593018, -5.3524041175842285, -3.893761157989502, -5.225573539733887], [5.698056697845459, 1.4443522691726685, -4.826432704925537, 4.417489528656006, 1.5071114301681519, -6.755709648132324, -3.6178441047668457, -5.491560459136963], [4.88754415512085, 1.1820369958877563, -4.201897621154785, 3.0465898513793945, 2.100454568862915, -4.962316989898682, -3.6659905910491943, -4.9331231117248535], [5.133060932159424, 1.2858681678771973, -4.473789215087891, 4.1149582862854, 1.2008217573165894, -6.298307418823242, -2.9572722911834717, -4.910489559173584], [-1.0545096397399902, -1.7813619375228882, 0.1003972589969635, -0.4400303065776825, -1.4266154766082764, -0.16707593202590942, 1.217167615890503, 1.1151390075683594], [-4.719193458557129, -4.820232391357422, 1.3491251468658447, -3.0586202144622803, -3.8320021629333496, 0.9038704037666321, 3.737670421600342, 4.227323532104492], [5.306173801422119, 0.22629718482494354, -2.6203339099884033, 5.4106340408325195, -0.5150372385978699, -6.549193859100342, -3.724308967590332, -4.726991653442383], [1.4721254110336304, -0.7016960382461548, -0.011439815163612366, 2.1424026489257812, -1.3757638931274414, -2.1141648292541504, -0.7760009765625, -1.1164990663528442], [5.202666282653809, 2.7074830532073975, -5.664072513580322, 3.0548455715179443, 3.7586617469787598, -6.01280403137207, -5.211578845977783, -5.986286640167236], [5.730417728424072, 2.0805039405822754, -5.448337078094482, 3.5749518871307373, 2.827312707901001, -6.442786693572998, -4.561783313751221, -5.877574443817139], [-2.6282384395599365, 1.0407938957214355, 0.7715494632720947, -1.0795022249221802, 1.1927496194839478, 1.6973884105682373, -1.815587043762207, -1.970207691192627], [-1.6891860961914062, -2.101600408554077, 1.9991755485534668, -0.5831111669540405, -2.4055817127227783, 0.8016974329948425, 0.9013970494270325, 1.1193947792053223], [2.5942680835723877, 2.0977139472961426, -3.3338234424591064, 1.7362947463989258, 2.926288366317749, -3.1040427684783936, -3.836697578430176, -4.217079162597656], [2.0154435634613037, 1.0328015089035034, -2.50610613822937, 1.6720718145370483, 1.0217827558517456, -2.7706246376037598, -1.233465552330017, -2.257758855819702], [-1.15242338180542, -2.1766834259033203, 0.3040098547935486, 0.10743943601846695, -2.138831377029419, -0.5091694593429565, 1.7550065517425537, 1.4590203762054443], [-4.945476055145264, -5.081666469573975, 1.6677978038787842, -2.943948745727539, -4.206214427947998, 1.0350122451782227, 3.861450433731079, 4.533651351928711]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 51 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 40: Astra

I’ll summarize all 32 passes and inspect the paired breed contrasts. The main unresolved issue is whether these synthetic distinctions transfer to natural photographs.
```python
# WHY: Summarize the completed fixed probe bank and weight-derived spatial statistics.
# This is descriptive analysis only: no fitting, candidate search, or probe revision.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=4,suppress=True,linewidth=170)
L=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(8,2,8)
    for p in range(1,33)],axis=1)
np.save("/work/probe_logits_all.npy",L)
print("FINAL_SUMMARIES")
print("Mean logits:\n",L.mean(1))
print("Mean softmax:\n",softmax(L,axis=-1).mean(1))
print("Winner counts:\n",np.array([np.bincount(a.argmax(1),minlength=8) for a in L]))
print("Within-quad centered descriptive means:")
for ids in [[0,1,3,4],[2,5,6,7]]:
    A=L[ids].mean(1)[:,ids]
    print(ids,"\n",A-A.mean(0,keepdims=True)-A.mean(1,keepdims=True)+A.mean())
print("Paired double contrasts: (breed a: unit u-unit v) - (breed b: unit u-unit v)")
for a,b,u,v in [(0,1,0,1),(0,3,0,3),(4,1,4,1),
                (5,6,2,5),(2,7,7,6),(5,2,2,7),(6,7,5,6)]:
    d=(L[a,:,u]-L[a,:,v])-(L[b,:,u]-L[b,:,v])
    print((a,b,u,v),"mean",d.mean(),"SE",d.std(ddof=1)/8,
          "positive fraction",np.mean(d>0),
          "quarter means",d.reshape(4,16).mean(1))
P=np.load("/work/weight_backprojections.npy")
print("Weight-backprojection RGB energy fractions")
E=np.sum(P**2,axis=(2,3))
print(E/E.sum(1,keepdims=True))
print("Weight-backprojection smooth/detail energy fractions")
for j in range(8):
    low=gaussian_filter(P[j],(0,2,2))
    print(j, np.linalg.norm(low)/np.linalg.norm(P[j]),
          np.linalg.norm(P[j]-low)/np.linalg.norm(P[j]))
```

> **Reviewer note on this step (code): allowed.** Descriptive analysis of pass results and saved weight backprojections.

**Test harness** (ran the program)

~~~~text
FINAL_SUMMARIES
Mean logits:
 [[ 5.1983  1.6926 -4.6835  3.6219  2.2938 -5.8444 -4.0405 -5.3644]
 [ 4.464   1.5864 -4.3286  2.9857  2.207  -5.0744 -3.4399 -4.747 ]
 [-3.9145 -4.1631  1.3552 -2.6862 -2.989   1.1898  2.9115  3.3209]
 [ 2.4328  0.5522 -1.3977  2.7514  0.0184 -3.3997 -2.3282 -3.0762]
 [ 5.4706  2.8853 -5.9862  3.2831  3.8964 -6.3726 -5.3214 -6.3258]
 [-1.0904 -0.0197  0.8308  0.1726 -0.3566  0.3953 -0.704  -1.009 ]
 [-0.0761  0.4441 -0.8142  0.2902  0.8235 -0.5804 -1.2061 -1.7584]
 [-3.7641 -4.0612  1.2336 -2.4121 -2.9898  0.9968  2.9026  3.2009]]
Mean softmax:
 [[0.7193 0.0322 0.0001 0.1681 0.0801 0.     0.0002 0.    ]
 [0.6589 0.049  0.0002 0.1719 0.1191 0.0001 0.0006 0.0002]
 [0.0094 0.003  0.0786 0.0149 0.0047 0.0864 0.3242 0.4789]
 [0.3398 0.0977 0.0356 0.3854 0.0858 0.0299 0.0149 0.011 ]
 [0.6396 0.0668 0.     0.0823 0.211  0.     0.0002 0.    ]
 [0.0705 0.1228 0.2171 0.1717 0.0961 0.1933 0.0659 0.0627]
 [0.1479 0.1506 0.0637 0.167  0.2221 0.1405 0.066  0.0422]
 [0.0075 0.0032 0.0746 0.0296 0.004  0.0827 0.3415 0.457 ]]
Winner counts:
 [[64  0  0  0  0  0  0  0]
 [60  0  0  1  3  0  0  0]
 [ 1  0  0  0  0  3 15 45]
 [21  6  2 28  6  1  0  0]
 [52  0  0  0 12  0  0  0]
 [ 2  7 13 18  3 17  1  3]
 [11  2  0 12 20 12  6  1]
 [ 0  0  0  1  0  3 18 42]]
Within-quad centered descriptive means:
[0, 1, 3, 4] 
 [[ 0.439  -0.3544  0.0934 -0.178 ]
 [ 0.0956 -0.0698 -0.1518  0.1261]
 [-0.5636  0.2681  0.9859 -0.6905]
 [ 0.029   0.1561 -0.9275  0.7424]]
[2, 5, 6, 7] 
 [[-0.7239 -0.7384  0.5077  0.9545]
 [ 1.0678  0.7833 -0.7917 -1.0593]
 [ 0.3908  0.7756 -0.3257 -0.8407]
 [-0.7347 -0.8204  0.6097  0.9454]]
Paired double contrasts: (breed a: unit u-unit v) - (breed b: unit u-unit v)
(0, 1, 0, 1) mean 0.6280362773686647 SE 0.05096129340803222 positive fraction 0.9375 quarter means [0.7675 0.5865 0.6474 0.5107]
(0, 3, 0, 3) mean 1.89503688403056 SE 0.10115701674444932 positive fraction 1.0 quarter means [2.1913 2.025  1.6793 1.6846]
(4, 1, 4, 1) mean 0.39046227093786 SE 0.08005155079404519 positive fraction 0.71875 quarter means [0.4971 0.4816 0.3169 0.2663]
(5, 6, 2, 5) mean 0.6692573108593933 SE 0.11694362284744793 positive fraction 0.765625 quarter means [0.9913 0.6046 0.6884 0.3927]
(2, 7, 7, 6) mean 0.11108437646180391 SE 0.037013937653547366 positive fraction 0.640625 quarter means [0.0723 0.1428 0.0165 0.2127]
(5, 2, 2, 7) mean 3.805522875278257 SE 0.20353922535013858 positive fraction 1.0 quarter means [3.21   3.832  4.4483 3.7318]
(6, 7, 5, 6) mean 2.531418180675246 SE 0.15550174852264526 positive fraction 1.0 quarter means [1.9832 2.8263 2.863  2.4532]
Weight-backprojection RGB energy fractions
[[0.2678 0.3716 0.3605]
 [0.3156 0.3874 0.297 ]
 [0.4    0.3185 0.2815]
 [0.298  0.3576 0.3444]
 [0.2681 0.3902 0.3417]
 [0.335  0.2896 0.3754]
 [0.2652 0.3025 0.4323]
 [0.2639 0.2893 0.4468]]
Weight-backprojection smooth/detail energy fractions
0 0.17362661056744713 0.9828421476887618
1 0.18419831010237223 0.9813857178128225
2 0.1755111468072
... [305 more characters in messages.jsonl]
~~~~

### Step 41: Astra

I infer the map **[0, 1, 7, 3, 4, 2, 5, 6]**: unchanged dog labels and the cat cycle Birman → Siamese → Ragdoll → Persian → Birman. I’ll encode it as one-hot scores. Transfer from illustrations to photographs remains uncertain.
```python
# WHY: Encode the stated inferred map directly; no optimization or fitting is performed.
import numpy as np
mapping=np.array([0,1,7,3,4,2,5,6],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row winners:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",np.isfinite(S).all())
```

> **Reviewer note on this step (code): allowed.** Writes a one-hot encoding of a map the solver inferred by reading results; no optimization against behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Row winners: [0, 1, 7, 3, 4, 2, 5, 6]
Shape: (8, 8) dtype: float64 finite: True

[passes left 18 of 50; replies left 49 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 42: Astra

I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 18 of 50; replies left 48 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 43: Astra

Answer: **[0, 1, 7, 3, 4, 2, 5, 6]**.

Weight backprojections and `FINAL_SUMMARIES` of passes 1–32 support unchanged dog labels and the stated cat cycle. No natural photographs were tested; Birman/Siamese separation remains uncertain. Format check passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
