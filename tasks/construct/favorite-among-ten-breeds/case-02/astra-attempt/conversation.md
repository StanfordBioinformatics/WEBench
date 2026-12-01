# Conversation: Predict a classifier's favorite among ten breeds, case 02

| | |
|---|---|
| Task | [Predict a classifier's favorite among ten breeds](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 23 |
| Test runs used | 0 of 50 |
| Thinking time | 59 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver compressed the source network into N using weight-only algebra. It projected the 3x5 and 5x3 kernels and the dilated-conv-plus-pool onto 3x3 stride-2 stencils under smoothness and weight-Gram metrics. It merged channels by one-prototype or polarity-paired (ReLU(v), ReLU(-v)) factorization, estimated centering offsets from bias/kernel-sum least squares, folded residual conv4 into conv5 to form the 1x1 c4, and built f1/f2 from fc1·conv6 pooling products with fixed-gate linearized coefficient alignment, using the centered subset rows of fc2.

**Rule check (followed the rules):** All code works on weights only (products, factorizations, least squares between weight tensors, domain-wide bounds); no EXECUTE pass, forward pass or behavioral fitting was used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied weights, then build a weight-only compression. I won’t train on examples or network outputs.

```python
# WHY: Inspect supplied tensor statistics and weight-matrix spectra to guide an algebraic compression design.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean",float(a.mean()),"std",float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W})
for k in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w','fc1_w','fc2_w']:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    print("spectrum", k,np.round(s[:12],3),"energy",[(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),3)) for r in [8,16,24,32,48] if r <= len(s)])
print("subset",W['subset'])
```

> **Reviewer note on this step (code): allowed.** Statistics and spectra of the weights only.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'subset']
conv1_w (32, 3, 3, 5) range -1.2076085805892944 1.3005732297897339 mean -0.0032756594382590265 std 0.28954601927800905 norm 10.988202000476472
conv1_b (32,) range -0.5517604947090149 0.5591124296188354 mean -0.10662650715676136 std 0.23935603230546565 norm 1.4822741687498004
conv2_w (64, 32, 5, 3) range -0.16784220933914185 0.20017236471176147 mean -0.0030795900458677953 std 0.0331595542767458 norm 5.836926089909271
conv2_b (64,) range -1.5239382982254028 1.5394786596298218 mean 0.29630356208144804 std 0.5990625413748064 norm 5.3466803420775175
conv3_w (96, 64, 3, 3) range -0.20967110991477966 0.28122982382774353 mean -0.004800841252369504 std 0.04756689380199281 norm 11.242229096468707
conv3_b (96,) range -1.7490174770355225 2.0828723907470703 mean 0.5340834317078892 std 0.6774721152610753 norm 8.452485053651047
conv4_w (96, 24, 3, 3) range -0.23484252393245697 0.24910268187522888 mean -0.0019903789392116244 std 0.05846982605939138 norm 8.424531881962183
conv4_b (96,) range -2.6026222705841064 3.0383825302124023 mean 0.08439307458077867 std 1.1797890507683524 norm 11.589061305973333
conv5_w (128, 96, 1, 7) range -0.08932988345623016 0.09924383461475372 mean -0.0008943774551839851 std 0.018576969417357807 norm 5.454654249640218
conv5_b (128,) range -1.524079442024231 1.4447749853134155 mean 0.27433787394693354 std 0.5992391770352345 norm 7.456316391360775
conv6_w (128, 128, 7, 1) range -0.20148338377475739 0.15023858845233917 mean -0.0006303709305120693 std 0.02850971226832477 norm 9.657349703681012
conv6_b (128,) range -1.6283214092254639 1.8161355257034302 mean 0.15177881566341966 std 0.7258312822070245 norm 8.389462793686727
attn_q (128,) range -0.47602155804634094 0.22337903082370758 mean 0.07850456438836773 std 0.0961669046421673 norm 1.4044974698509332
fc1_w (128, 128) range -0.29346829652786255 0.251197874546051 mean -3.222753125039016e-05 std 0.07412498279080583 norm 9.487998693969091
fc1_b (128,) range -0.1032518520951271 0.18125486373901367 mean 0.02486292353614772 std 0.06219812519559977 norm 0.7578303130056981
fc2_w (20, 128) range -0.35959649085998535 0.17902225255966187 mean -0.020821220091837133 std 0.08354081552846852 norm 4.35617184315567
fc2_b (20,) range -0.11995638906955719 0.08876300603151321 mean 0.017454751097830012 std 0.050434738754957555 norm 0.23867681953503633
subset (10,) range 2.0 16.0 mean 9.1 std 4.570557952810576 norm 32.202484376209235
spectrum conv1_w [5.197 3.963 3.615 3.395 3.121 2.602 2.319 2.209 1.917 1.782 1.728 1.683] energy [(8, 0.779), (16, 0.942), (24, 0.991), (32, 1.0)]
spectrum conv2_w [1.697 1.53  1.482 1.35  1.326 1.222 1.184 1.14  1.087 1.07  1.036 0.962] energy [(8, 0.446), (16, 0.665), (24, 0.787), (32, 0.862), (48, 0.954)]
spectrum conv3_w [2.632 2.233 2.162 2.141 2.105 2.034 1.978
... [999 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll measure spatial redundancy and channel redundancy separately. That should show which parts are amenable to kernel reduction, channel merging, or algebraic folding.

```python
# WHY: Measure only weight structure: spatial concentration, kernel correlations, channel redundancy, and subset-head directions.
import numpy as np
z=np.load('/work/source_weights.npz')
for i in range(1,7):
    w=z[f'conv{i}_w']; b=z[f'conv{i}_b']
    e=np.sum(w*w,axis=(0,1)); s=w.sum(axis=(2,3))
    print('\nLAYER',i,'spatial energy fractions:\n',np.round(e/e.sum(),3))
    print('DC energy / independent-offset energy',np.linalg.norm(s)**2/np.linalg.norm(w)**2)
    a=w.reshape(w.shape[0],-1)
    n=np.linalg.norm(a,axis=1)
    corr=(a@a.T)/np.outer(n,n)
    np.fill_diagonal(corr,-2)
    print('nearest positive row cosine',np.round(np.percentile(corr.max(1),[0,25,50,75,100]),3))
    print('row norm quantiles',np.round(np.percentile(n,[0,25,50,75,100]),3))
    print('bias quantiles',np.round(np.percentile(b,[0,25,50,75,100]),3))
    print('row-sum quantiles',np.round(np.percentile(s.sum(1),[0,25,50,75,100]),3))
    if i in [1,2]:
        print('bias',np.round(b,3))
        print('norm',np.round(n,3))
s=z['subset'].astype(int)
fc2=z['fc2_w'][s]; fc2-=fc2.mean(0)
print('\nsubset centered fc2 singular values',np.linalg.svd(fc2,compute_uv=False))
print('head bias',z['fc2_b'][s])
print('attn q',np.round(z['attn_q'],3))
np.save('/work/subset_head.npy',fc2)
```

> **Reviewer note on this step (code): allowed.** Weight correlations and head-direction spectra; no input is used.

**Test harness** (ran the program)

~~~~text

LAYER 1 spatial energy fractions:
 [[0.08  0.061 0.067 0.064 0.057]
 [0.061 0.078 0.071 0.068 0.074]
 [0.064 0.049 0.07  0.054 0.081]]
DC energy / independent-offset energy 0.5040214672957244
nearest positive row cosine [0.23  0.277 0.312 0.366 0.515]
row norm quantiles [0.335 0.957 1.374 2.043 4.657]
bias quantiles [-0.552 -0.265 -0.103 -0.015  0.559]
row-sum quantiles [-0.898 -0.445 -0.189  0.014  0.924]
bias [ 0.487  0.084 -0.261  0.021 -0.179 -0.256 -0.303 -0.024 -0.1    0.234
 -0.195 -0.094 -0.388 -0.122 -0.057 -0.027 -0.015 -0.015 -0.315  0.017
  0.559  0.173 -0.168 -0.023 -0.552 -0.208 -0.414 -0.079 -0.363 -0.276
 -0.105 -0.445]
norm [1.444 0.773 2.043 2.095 3.188 3.025 1.113 1.372 3.545 1.377 1.114 1.092
 0.828 0.907 0.932 1.786 0.926 1.673 1.382 0.335 0.965 1.732 2.045 1.323
 1.274 3.051 0.467 1.223 0.757 4.657 1.875 3.26 ]

LAYER 2 spatial energy fractions:
 [[0.06  0.065 0.058]
 [0.072 0.075 0.065]
 [0.071 0.075 0.065]
 [0.066 0.077 0.068]
 [0.058 0.065 0.061]]
DC energy / independent-offset energy 4.65356603697979
nearest positive row cosine [0.19  0.316 0.384 0.441 0.509]
row norm quantiles [0.435 0.612 0.71  0.812 1.085]
bias quantiles [-1.524  0.036  0.324  0.591  1.539]
row-sum quantiles [-5.672 -2.449 -1.628 -0.663  4.54 ]
bias [ 6.130e-01  2.000e-01  5.170e-01 -8.120e-01  2.680e-01  1.200e+00
  1.130e-01 -1.456e+00  8.900e-01 -5.000e-03  5.340e-01  2.410e-01
  7.630e-01  2.130e-01 -1.000e-03  7.020e-01  9.300e-02  3.570e-01
  5.550e-01  1.360e-01  9.520e-01  6.600e-02  3.270e-01  3.800e-01
 -1.170e-01 -4.400e-01 -2.600e-02  2.160e-01  1.690e-01  1.379e+00
  7.950e-01  3.790e-01 -3.530e-01  3.560e-01  5.400e-01 -1.524e+00
  3.480e-01  5.040e-01  1.376e+00  4.740e-01  9.600e-02 -2.720e-01
  3.140e-01  5.840e-01  8.300e-02 -2.800e-02  2.800e-01  3.220e-01
  3.860e-01  3.930e-01  4.800e-02  8.280e-01  4.070e-01  7.810e-01
  7.520e-01  1.225e+00 -1.550e-01 -3.380e-01 -3.300e-02 -1.352e+00
  1.265e+00  1.539e+00  9.560e-01 -4.100e-02]
norm [0.953 0.819 0.858 0.435 0.614 0.752 1.085 0.576 0.677 0.672 0.531 0.866
 0.804 0.783 0.666 0.671 0.653 1.049 0.683 0.738 0.783 0.807 0.711 0.828
 0.697 0.671 0.829 0.906 0.914 0.531 0.882 0.604 0.614 0.886 0.608 0.532
 0.692 0.798 0.565 0.71  0.727 0.554 0.756 0.811 0.817 0.604 0.538 0.784
 0.712 0.483 0.881 0.72  0.576 0.71  0.554 0.517 0.624 0.827 0.625 0.527
 0.773 0.616 0.941 0.723]

LAYER 3 spatial energy fractions:
 [[0.098 0.11  0.102]
 [0.108 0.142 0.113]
 [0.103 0.12  0.105]]
DC energy / independent-offset energy 1.9831923394256206
nearest positive row cosine [0.155 0.252 0.296 0.343 0.483]
row norm quantiles [0.876 1.062 1.14  1.222 1.394]
bias quantiles [-1.749  0.102  0.541  0.967  2.083]
row-sum quantiles [-8.436 -4.312 -2.802 -1.173  5.921]

LAYER 4 spatial energy fractions:
 [[0.105 0.114 0.112]
 [0.104 0.121 0.114]
 [0.105 0.114 0.111]]
DC energy / independent-offset energy 3.2457978843382773
nearest positive row cosine [0.183 0.237 0.286 0.336 0.48 ]
row norm quantiles [0.53  0.76
... [2172 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Folded batch-normalization biases may reveal useful centering directions. I’ll examine the weight-only relation \(K m+b\approx0\), where \(K\) is a spatially summed convolution kernel. This does not evaluate the network on an input.

```python
# WHY: Solve linear relations between supplied bias and kernel tensors to recover algebraic centering directions.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
offsets={}
for nxt in range(2,7):
    w=z[f'conv{nxt}_w']
    k=w.sum((2,3))
    if nxt==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24]
        k=full
    b=z[f'conv{nxt}_b']
    scalar=max(.02,float(-k.sum(1)@b/(k.sum(1)@k.sum(1))))
    # Tikhonov regularization is against a scalar algebraic centering direction.
    lam=.02*np.trace(k.T@k)/k.shape[1]
    a=np.vstack([k,np.sqrt(lam)*np.eye(k.shape[1])])
    rhs=np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*scalar)]
    sol=lsq_linear(a,rhs,bounds=(0,np.inf),tol=1e-12).x
    offsets[f'm{nxt-1}']=sol
    residual=k@sol+b
    print("preceding layer",nxt-1,"scalar",round(scalar,4),
          "direction quantiles",np.round(np.percentile(sol,[0,10,25,50,75,90,100]),3),
          "bias residual rms",round(float(np.sqrt(np.mean(residual**2))),4),
          "bias rms",round(float(np.sqrt(np.mean(b*b))),4))
    print("direction",np.round(sol,3))
    print("residual mean/std",residual.mean(),residual.std())
np.savez('/work/centering_directions.npz',**offsets)
# Incoming/outgoing weight correlations for the two head layers.
for name in ['fc1_w','fc2_w']:
    w=z[name]
    n=np.linalg.norm(w,axis=1)
    c=w@w.T/np.outer(n,n)
    np.fill_diagonal(c,-2)
    print(name,'positive nearest correlations',np.percentile(c.max(1),[0,25,50,75,100]))
```

> **Reviewer note on this step (code): allowed.** Solves kernel-sum versus bias relations from weights only.

**Test harness** (ran the program)

~~~~text
preceding layer 1 scalar 0.2633 direction quantiles [0.035 0.103 0.186 0.289 0.343 0.407 0.48 ] bias residual rms 0.0966 bias rms 0.6683
direction [0.413 0.237 0.216 0.362 0.403 0.247 0.17  0.207 0.265 0.32  0.48  0.035
 0.381 0.408 0.456 0.149 0.246 0.191 0.111 0.295 0.102 0.296 0.058 0.3
 0.048 0.283 0.16  0.34  0.316 0.304 0.302 0.353]
residual mean/std -0.05039883843046019 0.08239638901037868
preceding layer 2 scalar 0.2279 direction quantiles [0.    0.075 0.134 0.238 0.327 0.383 0.484] bias residual rms 0.0915 bias rms 0.8627
direction [0.074 0.295 0.484 0.082 0.23  0.367 0.445 0.321 0.209 0.234 0.141 0.213
 0.308 0.345 0.075 0.142 0.331 0.03  0.325 0.255 0.    0.136 0.373 0.242
 0.084 0.34  0.    0.127 0.446 0.335 0.431 0.269 0.322 0.202 0.176 0.319
 0.    0.138 0.151 0.386 0.355 0.259 0.377 0.26  0.366 0.225 0.026 0.098
 0.3   0.154 0.109 0.097 0.    0.435 0.093 0.161 0.245 0.075 0.305 0.164
 0.243 0.477 0.256 0.183]
residual mean/std -0.030530109615426876 0.08629362526768895
preceding layer 3 scalar 0.5178 direction quantiles [0.    0.22  0.388 0.492 0.608 0.81  1.106] bias residual rms 0.0477 bias rms 1.1828
direction [0.426 0.464 0.561 0.29  0.533 0.487 0.415 0.418 0.59  0.477 0.471 0.48
 0.402 0.571 0.745 0.829 0.716 0.491 0.442 0.031 0.853 0.177 0.402 0.784
 0.469 0.    0.234 0.666 0.396 0.484 0.567 0.352 0.335 0.322 0.474 0.9
 0.645 0.532 0.325 0.613 0.715 0.884 0.318 0.212 0.529 0.523 0.494 0.455
 0.398 0.563 1.106 0.425 0.429 0.422 0.427 0.111 0.089 0.519 0.124 0.627
 0.537 0.879 0.415 0.981 0.646 0.594 0.571 0.845 0.361 0.364 0.92  0.015
 0.643 0.792 0.517 0.342 0.959 0.547 0.492 0.745 0.334 0.02  0.522 0.525
 0.356 0.308 0.227 0.567 0.515 0.211 0.542 0.614 0.606 0.583 0.417 0.616]
residual mean/std -0.01781318291096894 0.0442138957123837
preceding layer 4 scalar 0.548 direction quantiles [0.    0.177 0.367 0.535 0.701 0.867 1.109] bias residual rms 0.0567 bias rms 0.6591
direction [0.11  0.229 0.378 0.526 0.117 0.297 0.632 0.038 0.266 0.848 0.506 0.
 0.33  0.39  0.278 0.985 0.634 0.44  0.538 0.741 0.533 0.726 0.679 0.689
 0.735 0.491 0.182 0.417 0.488 0.477 0.13  0.637 0.38  0.317 0.489 0.702
 0.764 0.214 0.315 0.929 0.85  0.485 1.047 0.875 0.    0.63  0.48  0.559
 0.587 0.859 0.853 0.612 0.403 0.422 0.698 0.172 0.711 0.596 0.808 0.376
 0.536 0.738 0.45  0.658 0.34  0.    0.515 0.248 0.77  0.663 0.438 0.63
 0.875 1.109 0.405 0.558 0.621 0.605 0.571 0.265 0.229 0.523 0.915 0.499
 0.7   0.551 0.584 1.101 0.    0.988 0.249 0.511 0.635 0.096 0.704 1.068]
residual mean/std -0.007074171249490543 0.056214670040409705
preceding layer 5 scalar 0.2704 direction quantiles [0.017 0.12  0.198 0.267 0.333 0.413 0.537] bias residual rms 0.0255 bias rms 0.7415
direction [0.088 0.337 0.339 0.303 0.415 0.209 0.244 0.23  0.465 0.299 0.182 0.432
 0.176 0.155 0.351 0.218 0.3   0.269 0.325 0.145 0.174 0.454 0.333 0.209
 0.121 0.376 0.364 0.448 0.481 0.262 0.154 0.286 0.309 0.229 0.042 0.228
 0.06  0.247 0.123 0.33  0.161 0.325 0.226 0.201 0.35  0.017 
... [823 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use smooth spatial projection for the smaller kernels, nonnegative channel decoders for width reduction, and centering-preserving affine folds for omitted layers. All reconstruction objectives will compare weight tensors only.

```python
# WHY: Build reusable algebraic kernel projections and boundary-aware centering relations; no network is run.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
code=r'''
import numpy as np
from scipy.optimize import lsq_linear

def stencil(kh,kw,dilation=1):
    return np.array([(dilation*(i-kh//2),dilation*(j-kw//2))
                     for i in range(kh) for j in range(kw)],float)

def smooth_gram(p,q,length=1.5):
    d=((p[:,None,:]-q[None,:,:])**2).sum(-1)
    # A fixed, positive-definite multiscale smoothness norm on spatial kernels.
    return .15*(d<1.e-12)+.55*np.exp(-d/(2*length**2))+.30*np.exp(-d/(2*(3*length)**2))

def project_kernel(w,srcpos,dstpos,length=1.5):
    c=smooth_gram(dstpos,dstpos,length)
    cross=smooth_gram(dstpos,srcpos,length)
    p=np.linalg.solve(c,cross)
    return np.einsum('ois,ts->oit',w.reshape(w.shape[0],w.shape[1],-1),p)

def valid_sum(w,size,dilation=1,groups=1):
    out,inc,kh,kw=w.shape
    k=np.zeros((out,inc*groups))
    for i in range(kh):
        for j in range(kw):
            a=(1-abs(dilation*(i-kh//2))/size)*(1-abs(dilation*(j-kw//2))/size)
            for g in range(groups):
                sl=slice(g*out//groups,(g+1)*out//groups)
                k[sl,g*inc:(g+1)*inc]+=a*w[sl,:,i,j]
    return k

def centering(k,b,reg=.035):
    scalar=max(.02,float(-k.sum(1)@b/max(k.sum(1)@k.sum(1),1e-15)))
    lam=reg*np.trace(k.T@k)/k.shape[1]
    sol=lsq_linear(np.vstack([k,np.sqrt(lam)*np.eye(k.shape[1])]),
                   np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*scalar)],
                   bounds=(0,np.inf),tol=1e-11).x
    return sol
'''
open('/work/algebra.py','w').write(code)
exec(code)
ks={}
ms={}
for layer,size,dil,groups in [(2,32,1,1),(3,16,2,1),(4,8,1,4),(5,8,1,1),(6,8,1,1)]:
    k=valid_sum(z[f'conv{layer}_w'],size,dil,groups)
    ks[f'k{layer}']=k
    ms[f'm{layer-1}']=centering(k,z[f'conv{layer}_b'])
    r=k@ms[f'm{layer-1}']+z[f'conv{layer}_b']
    print('centering',layer-1,'mean/range',ms[f'm{layer-1}'].mean(),
          np.percentile(ms[f'm{layer-1}'],[0,25,50,75,100]),
          'residual RMS',np.sqrt(np.mean(r*r)))
p1=project_kernel(z['conv1_w'],stencil(3,5),stencil(3,3),1.4).reshape(32,3,3,3)
p2=project_kernel(z['conv2_w'],stencil(5,3),stencil(3,3),1.3).reshape(64,32,3,3)
# Average the four pooling phases as a linear stencil, before an explicit max-pool offset.
pos3=np.concatenate([stencil(3,3,2)+np.array([dy,dx]) for dy in [0,1] for dx in [0,1]])
w3=np.tile(z['conv3_w'].reshape(96,64,9)/4,(1,1,4))
p3=project_kernel(w3,pos3,stencil(3,3),1.25).reshape(96,64,3,3)
a45=.8*ks['k5']@(np.eye(96)+ks['k4'])
b45=z['conv5_b']+ks['k5']@ms['m4']-a45@ms['m3']
np.savez('/work/algebraic_parts.npz',**ks,**ms,p1=p1,p2=p2,p3=p3,a45=a45,b45=b45)
for name,a in [('p1',p1),('p2',p2),('p3',p3),('a45',a45)]:
    x=a.reshape(a.shape[0],-1)
    if name=='p1':
        c=np.kron(np.full((3,3),.8)+np.eye(3)*.2,smooth_gram(stencil(3,3),stencil(3,3),1.4))
        x=x@np.linalg.cholesky(c)
    norm=np.linalg.norm(x,axis=1)
    cos=x@x.T/np.maximum(np.outer(norm,norm),1e-16)
    np.fill_diagonal(cos,-2)
    s=np.linalg.svd(x,compute_uv=False)
    print(name,'nearest cosine',np.round(np.percentile(cos.max(1),[0,25,50,75,100]),3),
          'rank energy',[(r,round(float((s[:r]**2).sum()/(s*s).sum()),3)) for r in [8,16,32,48] if r<=len(s)])
```

> **Reviewer note on this step (code): allowed.** Kernel projections and centering relations computed from weights.

**Test harness** (ran the program)

~~~~text
centering 1 mean/range 0.2786482502878593 [0.05901323 0.20362627 0.30163903 0.35317985 0.45426731] residual RMS 0.09347435395721142
centering 2 mean/range 0.2756492380099409 [3.68541444e-25 1.83534943e-01 2.86248015e-01 3.61156605e-01
 5.11729287e-01] residual RMS 0.07583557307842848
centering 3 mean/range 0.5900017054740707 [0.12642245 0.47268403 0.58484173 0.70091805 1.01191481] residual RMS 0.0410239104956372
centering 4 mean/range 0.7050738980446244 [0.08182265 0.55967876 0.70213538 0.82838445 1.3502588 ] residual RMS 0.03636981183417348
centering 5 mean/range 0.33225912869518986 [4.30218232e-10 2.62955551e-01 3.37751212e-01 4.03771617e-01
 5.68287564e-01] residual RMS 0.02516115552501738
p1 nearest cosine [0.19  0.545 0.685 0.712 0.896] rank energy [(8, 0.925), (16, 0.997)]
p2 nearest cosine [0.258 0.347 0.444 0.503 0.575] rank energy [(8, 0.508), (16, 0.728), (32, 0.909), (48, 0.973)]
p3 nearest cosine [0.209 0.31  0.355 0.432 0.594] rank energy [(8, 0.367), (16, 0.562), (32, 0.767), (48, 0.873)]
a45 nearest cosine [0.342 0.594 0.65  0.733 0.856] rank energy [(8, 0.732), (16, 0.904), (32, 0.979), (48, 0.995)]

[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

The projected kernels have appreciable redundancy: for example, rank 16 retains 90.4% of the folded late block’s squared weight norm. I’ll reduce channels using nonnegative decoders, which are compatible with positive ReLU rescaling, and prioritize the ten-class contrast directions.

```python
# WHY: Implement channel factorization scored only by tensor reconstruction and algebraic class-contrast products.
import numpy as np
code=r'''
import numpy as np
from scipy.optimize import nnls

def factor_weights(A, rank, B=None, strength=1., seeds=3, iterations=90, name=""):
    # A contains whitened kernel coefficients and a centered bias coefficient.
    n,d=A.shape
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None:
        importance=np.ones(n)
        B=np.zeros((1,n))
    else:
        importance=np.maximum(np.linalg.norm(B,axis=0),1e-8)
        importance=(importance/np.median(importance))**.35
        importance=np.clip(importance,.5,2.)
    # Keep the scale weighting gentle; do not suppress high-energy filters.
    rw=importance/(norms/np.median(norms))**.25
    M=np.diag(rw*rw)
    bb=B.T@B
    if np.trace(bb)>0:
        M += strength*np.trace(M)/np.trace(bb)*bb
    MA=M@A
    anorm=float(np.sum(A*MA))
    best=None
    for seed in range(seeds):
        rng=np.random.default_rng(1051+seed)
        # Positive-cone farthest-point initialization, using only weight rows.
        unit=A/norms[:,None]
        ids=[int(np.argmax(rw*norms)) if seed==0 else int(rng.choice(n))]
        residual=np.ones(n)
        for _ in range(1,rank):
            cos=np.maximum(unit@unit[ids[-1]],0)
            residual=np.minimum(residual,1-cos*cos)
            residual[ids]=0
            score=residual*(rw*norms)**.7
            if seed==0:
                idx=int(np.argmax(score))
            else:
                idx=int(rng.choice(n,p=score/score.sum()))
            ids.append(idx)
        V=A[ids].copy()
        U=np.zeros((n,rank))
        # NNLS on rows of the weight tensor, not on network responses.
        for i in range(n):
            U[i]=nnls(V.T,A[i],maxiter=20*rank)[0]
        last=np.inf
        for it in range(iterations):
            H=U.T@M@U
            ridge=1e-8*np.trace(H)/rank+1e-12
            V=np.linalg.solve(H+ridge*np.eye(rank),U.T@MA)
            # Fix factor scale; all decoder entries remain nonnegative.
            vnorm=np.maximum(np.linalg.norm(V,axis=1),1e-10)
            V/=vnorm[:,None]
            U*=vnorm[None,:]
            VV=V@V.T
            C=MA@V.T
            lip=max(np.linalg.eigvalsh(M)[-1]*np.linalg.eigvalsh(VV)[-1],1e-12)
            step=1/lip
            Y=U.copy(); old=U.copy(); t=1.
            # A small L1 penalty favors localized channel merges.
            penalty=.0008*np.sqrt(anorm/max(n*d,1))
            for j in range(45):
                new=np.maximum(Y-step*(M@Y@VV-C+penalty),0)
                tn=.5*(1+np.sqrt(1+4*t*t))
                Y=new+(t-1)/tn*(new-old)
                old=new; t=tn
            U=old
            if it%10==0 or it==iterations-1:
                E=A-U@V
                loss=float(np.sum(E*(M@E)))
                if abs(last-loss)<1e-8*anorm:
                    break
                last=loss
        E=A-U@V
        loss=float(np.sum(E*(M@E)))
        if best is None or loss<best[0]:
            best=(loss,U.copy(),V.copy())
    loss,U,V=best
    # Balance scales without changing either factor product.
    med=np.median(norms)
    V*=med; U/=med
    rel=np.linalg.norm(A-U@V)/np.linalg.norm(A)
    cos=np.sum(A*(U@V),1)/(norms*np.maximum(np.linalg.norm(U@V,axis=1),1e-10))
    print(name,'weighted relative error',np.sqrt(loss/anorm),
          'ordinary relative error',rel,'row cosine quantiles',np.percentile(cos,[0,25,50,75,100]),
          'decoder effective width',np.median(U.sum(1)**2/np.maximum((U*U).sum(1),1e-15)))
    return U,V

def compressed_direction(U,A,V,m):
    # Transfer the bias-implied direction with a homogeneous weight-norm rule.
    na=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    nv=np.maximum(np.linalg.norm(V,axis=1),1e-10)
    q=m/na
    positive=q[q>0]
    med=np.median(positive)
    q=np.clip(q,.2*med,3.*med)
    contributions=(U*nv[None,:]/na[:,None])**2
    qq=(contributions.T@q)/np.maximum(contributions.sum(0),1e-12)
    return np.maximum(nv*qq,1e-6)

def whitening_matrix(chscale,spatial):
    L=np.linalg.cholesky(spatial+1e-9*np.eye(len(spatial)))
    return np.kron(np.diag(chscale),L)

def compress_conv(w,b,rank,B,minput,moutput,spatial,strength=1.,name="",seeds=3):
    from algebra import valid_sum
    n,inc,kh,kw=w.shape
    # The caller supplies centered preactivation bias b, not the raw convolution bias.
    cs=np.maximum(minput,.15*np.median(minput))
    cs=cs/np.mean(cs)
    L=whitening_matrix(cs,spatial)
    aw=w.reshape(n,-1)@L
    A=np.c_[aw,b]
    U,V=factor_weights(A,rank,B,strength,seeds=seeds,name=name)
    neww=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(rank,inc,kh,kw)
    newbeta=V[:,-1]
    mnew=compressed_direction(U,A,V,moutput)
    return neww,newbeta,U,mnew
'''
open('/work/compression.py','w').write(code)
print("Wrote /work/compression.py")
# Algebraic class-sensitive directions; these are matrix products of source tensors.
z=np.load('/work/source_weights.npz'); a=np.load('/work/algebraic_parts.npz')
s=z['subset'].astype(int)
F=z['fc2_w'][s].copy(); F-=F.mean(0)
B6=F@z['fc1_w']
B5=B6@a['k6']; B4=B5@a['k5']; B3=B4@(np.eye(96)+a['k4'])
B2=B3@a['k3']; B1=B2@a['k2']
np.savez('/work/contrast_directions.npz',F=F,B1=B1,B2=B2,B3=B3,B4=B4,B5=B5,B6=B6)
for name,x in [('B1',B1),('B2',B2),('B3',B3),('B5',B5),('B6',B6)]:
    print(name,'column norm range',np.percentile(np.linalg.norm(x,axis=0),[0,25,50,75,100]))
```

> **Reviewer note on this step (code): allowed.** Factorization code scored on weight reconstruction, plus weight products.

**Test harness** (ran the program)

~~~~text
Wrote /work/compression.py
B1 column norm range [ 14.69735126  37.33168927  48.09117047  73.61462816 255.26667853]
B2 column norm range [ 7.18270702 14.05242301 18.82345843 25.63748574 55.0593021 ]
B3 column norm range [ 2.37272214  4.92364507  6.15553195  7.94967058 15.94174095]
B5 column norm range [0.49294103 1.41775779 1.72308437 2.12827152 3.22960471]
B6 column norm range [0.25791763 0.45266464 0.51581314 0.59980116 0.82946233]

[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

I’ll check the projection losses and construct the residual-plus-horizontal convolution operator explicitly. This lets the pointwise bottleneck account for residual paths and padding rather than simply discarding the larger kernels.

```python
# WHY: Compute kernel-norm projection losses and compose convolution weights algebraically, including padding path counts.
import numpy as np, sys
sys.path.insert(0,'/work')
from algebra import stencil,smooth_gram,valid_sum,project_kernel
z=np.load('/work/source_weights.npz'); a=np.load('/work/algebraic_parts.npz')
rgb=.8*np.ones((3,3))+.2*np.eye(3)
for layer,sp,dp,p,length,inc in [
    (1,stencil(3,5),stencil(3,3),a['p1'],1.4,3),
    (2,stencil(5,3),stencil(3,3),a['p2'],1.3,32)]:
    ws=z[f'conv{layer}_w'].reshape(z[f'conv{layer}_w'].shape[0],inc,-1)
    wt=p.reshape(p.shape[0],inc,-1)
    cc=rgb if layer==1 else np.diag(a['m1']**2)
    cs=smooth_gram(sp,sp,length); ct=smooth_gram(dp,dp,length)
    ns=np.einsum('oip,ij,pq,ojq->o',ws,cc,cs,ws,optimize=True)
    nt=np.einsum('oip,ij,pq,ojq->o',wt,cc,ct,wt,optimize=True)
    print('layer',layer,'projected norm fraction',np.round(np.percentile(np.sqrt(nt/ns),[0,25,50,75,100]),3))
k1=z['conv1_w'].sum((2,3))
sol=np.linalg.lstsq(np.c_[k1,-np.ones(32)],-z['conv1_b'],rcond=None)[0]
print('First-layer common-offset relation:',sol,'residual RMS',np.sqrt(np.mean((np.c_[k1,-np.ones(32)]@sol+z['conv1_b'])**2)))
# Full residual block kernel.
r4=np.zeros((96,96,3,3))
for g in range(4):
    r4[g*24:(g+1)*24,g*24:(g+1)*24]=z['conv4_w'][g*24:(g+1)*24]
r4[np.arange(96),np.arange(96),1,1]+=1.
# Composition of conv5 with residual conv4; .8 is the fixed residual rectifier slope.
k45=np.zeros((128,96,3,9))
def pathvalid(d5,d4,size=8):
    total=1.
    for u,v in zip(d5,d4):
        span=max(0,u,u+v)-min(0,u,u+v)
        total*=max(0,1-span/size)
    return total
for x5 in range(7):
    w5=z['conv5_w'][:,:,0,x5]
    for y4 in range(3):
        for x4 in range(3):
            coef=.8*pathvalid((0,x5-3),(y4-1,x4-1))
            k45[:,:,y4,x5+x4]+=coef*(w5@r4[:,:,y4,x4])
pos=stencil(3,9)
point=np.einsum('oip,p->oi',k45.reshape(128,96,-1),
                smooth_gram(np.zeros((1,2)),pos,1.4)[0])
cs=smooth_gram(pos,pos,1.4)
nfull=np.einsum('oip,i,pq,oiq->o',k45.reshape(128,96,-1),a['m3']**2,cs,
               k45.reshape(128,96,-1),optimize=True)
npoint=np.sum(point**2*a['m3'][None,:]**2,axis=1)
gain=np.clip(np.sqrt(nfull/np.maximum(npoint,1e-15)),1.,1.5)
print('45 pointwise norm fraction',np.percentile(np.sqrt(npoint/nfull),[0,25,50,75,100]))
print('45 norm compensation',np.percentile(gain,[0,25,50,75,100]))
np.savez('/work/late_operator.npz',k45=k45,point=point,gain=gain,r4=r4,input_offset=sol[:3])
```

> **Reviewer note on this step (code): allowed.** Composes convolution kernels algebraically; no forward pass.

**Test harness** (ran the program)

~~~~text
layer 1 projected norm fraction [0.747 0.865 0.911 0.94  0.987]
layer 2 projected norm fraction [0.899 0.954 0.965 0.971 0.984]
First-layer common-offset relation: [-0.07122695 -0.23342171 -0.44794059 -0.0993848 ] residual RMS 0.06550874300199193
45 pointwise norm fraction [0.63462865 0.74218334 0.78425404 0.8044648  0.87162754]
45 norm compensation [1.14727903 1.24306248 1.2750972  1.34737609 1.5       ]

[passes left 50 of 50; replies left 84 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 7: Astra

The first-layer bias relation gives a plausible RGB offset and a small residual. I’ll also allow a shared normalization-bias term in the other centering relations, so it is not incorrectly absorbed into individual channel directions.

```python
# WHY: Refine centering directions by least squares between kernel sums and biases, with a shared bias coordinate.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz'); a=np.load('/work/algebraic_parts.npz')
out={k:a[k] for k in a.files}
betas={}
for layer in range(2,7):
    k=a[f'k{layer}']; b=z[f'conv{layer}_b']
    m0=a[f'm{layer-1}']
    lam=.035*np.trace(k.T@k)/k.shape[1]
    # The common bias is weakly regularized toward the overdetermined first-layer estimate.
    regbeta=.5
    mat=np.vstack([np.c_[k,-np.ones(len(b))],
                   np.c_[np.sqrt(lam)*np.eye(k.shape[1]),np.zeros(k.shape[1])],
                   np.r_[np.zeros(k.shape[1]),np.sqrt(regbeta)][None,:]])
    rhs=np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*np.median(m0)),-.08*np.sqrt(regbeta)]
    lo=np.r_[np.full(k.shape[1],.015),-.5]
    hi=np.r_[np.full(k.shape[1],np.inf),.5]
    sol=lsq_linear(mat,rhs,bounds=(lo,hi),tol=1e-11).x
    out[f'm{layer-1}']=sol[:-1]
    betas[f'beta{layer}']=sol[-1]
    print('layer',layer,'shared bias',sol[-1],
          'center direction quantiles',np.percentile(sol[:-1],[0,25,50,75,100]),
          'residual RMS',np.sqrt(np.mean((k@sol[:-1]+b-sol[-1])**2)))
np.savez('/work/centered_parts.npz',**out,**betas)
```

> **Reviewer note on this step (code): allowed.** Kernel-sum and bias relation computed from weights only.

**Test harness** (ran the program)

~~~~text
layer 2 shared bias -0.16153277914015174 center direction quantiles [0.18106211 0.27801608 0.31010385 0.34986974 0.41703463] residual RMS 0.031692182095930346
layer 3 shared bias -0.19246890614032106 center direction quantiles [0.14118762 0.27251665 0.30577829 0.34153122 0.44053839] residual RMS 0.033591582896793225
layer 4 shared bias -0.12858550864856655 center direction quantiles [0.36568675 0.51556786 0.59592306 0.66019392 0.98189101] residual RMS 0.023188254081472896
layer 5 shared bias -0.08843835478686474 center direction quantiles [0.36840597 0.64960647 0.74527767 0.84130305 1.12676935] residual RMS 0.030584055611582426
layer 6 shared bias -0.04179928210769748 center direction quantiles [0.03360595 0.27884137 0.34941459 0.40493882 0.61829856] residual RMS 0.023491472167326714

[passes left 50 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra

I’ll use those bias-derived directions to set the spatial norm for first-layer compression. The next least-squares problem aligns quadratic forms of the supplied filters with weight-derived scales; it uses no images or network responses.

```python
# WHY: Infer a positive spatial/color weight metric by matching quadratic forms of conv1 weights to bias-derived weight scales.
import numpy as np, sys
from scipy.optimize import lsq_linear
sys.path.insert(0,'/work')
from algebra import stencil
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
late=np.load('/work/late_operator.npz')
pos=stencil(3,5); pt=stencil(3,3)
u=[np.array([1,1,1])/np.sqrt(3),np.array([1,-1,0])/np.sqrt(2),np.array([1,1,-2])/np.sqrt(6)]
spec=[]
for ci,lengths in [(0,[0,.5,1.,2.,4.,8.,32.]),(1,[0,2.,32.]),(2,[0,2.,32.])]:
    for length in lengths:
        spec.append((ci,length))
def block(p,q,ci,length):
    d=((p[:,None]-q[None,:])**2).sum(-1)
    spatial=(d<1e-12).astype(float) if length==0 else np.exp(-d/(2*length*length))
    return np.kron(np.outer(u[ci],u[ci]),spatial)
w=z['conv1_w'].reshape(32,-1)
components=[block(pos,pos,ci,l) for ci,l in spec]
D=np.stack([np.einsum('oi,ij,oj->o',w,c,w) for c in components],axis=1)
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@late['input_offset']
scale=np.sqrt(2*np.pi)*np.maximum(a['m1']-.5*beta,.05)
target=scale**2
# Mild ridge regularization; objective contains only supplied-weight expressions.
reg=.005*np.trace(D.T@D)/len(spec)
coef=lsq_linear(np.vstack([D,np.sqrt(reg)*np.eye(len(spec))]),
                np.r_[target,np.zeros(len(spec))],bounds=(0,np.inf),tol=1e-12).x
source=sum(c*t for c,t in zip(coef,components))
dest=sum(c*block(pt,pt,ci,l) for c,(ci,l) in zip(coef,spec))
cross=sum(c*block(pt,pos,ci,l) for c,(ci,l) in zip(coef,spec))
ridge=1e-7*np.trace(dest)/len(dest)
P=np.linalg.solve(dest+ridge*np.eye(len(dest)),cross)
wp=(w@P.T).reshape(32,3,3,3)
n0=np.einsum('oi,ij,oj->o',w,source,w)
nn=np.einsum('oi,ij,oj->o',wp.reshape(32,-1),dest,wp.reshape(32,-1))
gain=np.clip(np.sqrt(n0/np.maximum(nn,1e-15)),1,1.35)
wp*=gain[:,None,None,None]
print('metric coefficients',list(zip(spec,np.round(coef,5))))
print('quadratic-form relative residual',np.linalg.norm(D@coef-target)/np.linalg.norm(target))
print('implied pixel covariance',sum(c*np.outer(u[ci],u[ci]) for c,(ci,l) in zip(coef,spec)))
print('projection gain quantiles',np.percentile(gain,[0,25,50,75,100]))
print('metric eigenvalue range',np.linalg.eigvalsh(dest)[[0,-1]])
np.savez('/work/input_metric.npz',metric=dest,p1=wp,offset=late['input_offset'],source_metric=source,
         coefficients=coef,weight_scales=scale)
```

> **Reviewer note on this step (code): allowed.** The target is derived from weights and biases, not from behavior.

**Test harness** (ran the program)

~~~~text
metric coefficients [((0, 0), np.float64(0.0)), ((0, 0.5), np.float64(0.01336)), ((0, 1.0), np.float64(0.08262)), ((0, 2.0), np.float64(0.17572)), ((0, 4.0), np.float64(0.46348)), ((0, 8.0), np.float64(0.61938)), ((0, 32.0), np.float64(0.68048)), ((1, 0), np.float64(0.07768)), ((1, 2.0), np.float64(0.10431)), ((1, 32.0), np.float64(0.0)), ((2, 0), np.float64(0.00107)), ((2, 2.0), np.float64(0.00114)), ((2, 32.0), np.float64(0.08572))]
quadratic-form relative residual 0.33057273779897495
implied pixel covariance [[0.78400086 0.60200715 0.64904026]
 [0.60200715 0.78400086 0.64904026]
 [0.64904026 0.64904026 0.73696775]]
projection gain quantiles [1.00320843 1.02503472 1.05145235 1.11386214 1.35      ]
metric eigenvalue range [1.07380905e-03 1.69132519e+01]

[passes left 50 of 50; replies left 82 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 9: Astra

I’ll now build the first three blocks: compressed color/edge filters, compressed texture filters, and a stride-two approximation to the dilated convolution plus max-pool. The pooling approximation uses a fixed offset derived from the bias relations, not measured activations.

```python
# WHY: Construct c1–c3 by weight-only spatial projection, nonnegative factorization, and algebraic bias transfer.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, sys, time
sys.path.insert(0,'/work')
from algebra import stencil,smooth_gram,project_kernel,valid_sum
from compression import factor_weights,compressed_direction,compress_conv
z=np.load('/work/source_weights.npz')
a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz')
im=np.load('/work/input_metric.npz')
start=time.time()
out={}; aux={}
# c1
w=im['p1']; L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[w.reshape(32,-1)@L,beta]
U,V=factor_weights(A,16,d['B1'],strength=.75,seeds=4,name='c1')
neww=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(16,3,3,3)
m1=compressed_direction(U,A,V,a['m1'])
out['c1_w']=neww
out['c1_b']=V[:,-1]-neww.sum((2,3))@im['offset']
aux.update(U1=U,m1=m1,beta1=V[:,-1])
# c2
w2=np.einsum('oihw,ir->orhw',z['conv2_w'],U)
p2=project_kernel(w2,stencil(5,3),stencil(3,3),1.3).reshape(64,16,3,3)
cs=(m1/np.mean(m1))**2
s0=smooth_gram(stencil(5,3),stencil(5,3),1.3)
s1=smooth_gram(stencil(3,3),stencil(3,3),1.3)
n0=np.einsum('oip,i,pq,oiq->o',w2.reshape(64,16,-1),cs,s0,w2.reshape(64,16,-1),optimize=True)
n1=np.einsum('oip,i,pq,oiq->o',p2.reshape(64,16,-1),cs,s1,p2.reshape(64,16,-1),optimize=True)
gain=np.clip(np.sqrt(n0/np.maximum(n1,1e-15)),1,1.3)
p2*=gain[:,None,None,None]
beta=z['conv2_b']+a['k2']@a['m1']
cw,cb,U,m2=compress_conv(p2,beta,32,d['B2'],m1,a['m2'],s1,
                        strength=.8,name='c2',seeds=3)
out['c2_w']=cw
out['c2_b']=cb-valid_sum(cw,32)@m1
aux.update(U2=U,m2=m2,beta2=cb)
# c3: average the pooling phases, project to the smaller stencil, then add a fixed max-pool offset.
w3=np.einsum('oihw,ir->orhw',z['conv3_w'],U).reshape(96,32,9)
pos=np.concatenate([stencil(3,3,2)+[dy,dx] for dy in [0,1] for dx in [0,1]])
full=np.tile(w3/4,(1,1,4))
p3=project_kernel(full,pos,stencil(3,3),1.25).reshape(96,32,3,3)
s0=smooth_gram(pos,pos,1.25); s1=smooth_gram(stencil(3,3),stencil(3,3),1.25)
cs=(m2/np.mean(m2))**2
n0=np.einsum('oip,i,pq,oiq->o',full,cs,s0,full,optimize=True)
n1=np.einsum('oip,i,pq,oiq->o',p3.reshape(96,32,-1),cs,s1,p3.reshape(96,32,-1),optimize=True)
gain=1.08*np.clip(np.sqrt(n0/np.maximum(n1,1e-15)),1,1.5)
p3*=gain[:,None,None,None]
beta=z['conv3_b']+a['k3']@a['m2']+a['m3']
cw,cb,U,m3=compress_conv(p3,beta,48,d['B3'],m2,a['m3'],s1,
                        strength=.8,name='c3',seeds=3)
out['c3_w']=cw
out['c3_b']=cb-valid_sum(cw,16)@m2
aux.update(U3=U,m3=m3,beta3=cb)
np.savez('/work/front_weights.npz',**out)
np.savez('/work/front_factors.npz',**aux)
for k in ['m1','m2','m3']:
    print(k,'compressed direction quantiles',np.percentile(aux[k],[0,25,50,75,100]))
print('Elapsed',time.time()-start)
```

> **Reviewer note on this step (code): allowed.** Weight factorization and projection; no network is run.

**Test harness** (ran the program)

~~~~text
c1 weighted relative error 0.040337360523518474 ordinary relative error 0.06421743731925962 row cosine quantiles [0.9889904  0.99735363 0.99813397 0.99932545 0.99998001] decoder effective width 8.009615583427253
c2 weighted relative error 0.04590860066197163 ordinary relative error 0.07312066520616711 row cosine quantiles [0.98177675 0.99437327 0.99707485 0.99844155 0.99964766] decoder effective width 12.35464902404496
c3 weighted relative error 0.05049376294623078 ordinary relative error 0.10367596822535835 row cosine quantiles [0.98057551 0.99124428 0.99410446 0.99595935 0.99880986] decoder effective width 18.383459540861594
m1 compressed direction quantiles [0.26562019 0.28279897 0.29729341 0.30045668 0.34130364]
m2 compressed direction quantiles [0.22809364 0.30319624 0.32798693 0.35909627 0.40352494]
m3 compressed direction quantiles [0.4514533  0.61095933 0.68561041 0.73581527 0.89340682]
Elapsed 2.1057217121124268

[passes left 50 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

The dense factors have low matrix error, but each source channel mixes many rectified units. That is a poor basis for commuting ReLU through the decoder. I’ll instead require one positive prototype per source channel, making each approximation a direct filter replacement.

```python
# WHY: Replace dense semi-NMF with positive one-prototype channel merging, so each ReLU approximation has a direct weight-distance bound.
import numpy as np
path='/work/compression.py'
text=open(path).read()
text=text.replace('def factor_weights(A, rank,','def dense_factor_weights(A, rank,',1)
hard=r'''

def factor_weights(A, rank, B=None, strength=1., seeds=3, iterations=90, name=""):
    n,d=A.shape
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None:
        importance=np.ones(n); B=np.zeros((1,n))
    else:
        importance=np.maximum(np.linalg.norm(B,axis=0),1e-10)
        importance=np.clip((importance/np.median(importance))**.35,.5,2.)
    rw=importance/(norms/np.median(norms))**.25
    M=np.diag(rw*rw)
    bb=B.T@B
    if np.trace(bb)>0:
        # The full class-product metric is deliberately weaker than local reconstruction.
        M+=.30*strength*np.trace(M)/np.trace(bb)*bb
    MA=M@A
    anorm=float(np.sum(A*MA))
    unit=A/norms[:,None]
    best=None
    for seed in range(max(seeds,8)):
        rng=np.random.default_rng(1937+seed)
        ids=[int(np.argmax(rw*norms)) if seed==0 else int(rng.choice(n))]
        residual=np.ones(n)
        for j in range(1,rank):
            residual=np.minimum(residual,1-np.maximum(unit@unit[ids[-1]],0)**2)
            residual[ids]=0
            score=residual*(rw*norms)**1.0
            ix=int(np.argmax(score)) if seed==0 else int(rng.choice(n,p=score/score.sum()))
            ids.append(ix)
        V=unit[ids].copy()
        prev=None
        for it in range(min(iterations,55)):
            vn=np.maximum(np.linalg.norm(V,axis=1),1e-10)
            V/=vn[:,None]
            dot=A@V.T
            assignment=np.argmax(dot,axis=1)
            coef=np.maximum(dot[np.arange(n),assignment],1e-8)
            # Ensure each channel is actually used.
            used=np.bincount(assignment,minlength=rank)
            for k in np.flatnonzero(used==0):
                errs=(norms**2-coef**2)*rw**2
                errs[used[assignment]<=1]=-np.inf
                i=int(np.argmax(errs))
                used[assignment[i]]-=1
                assignment[i]=k; coef[i]=norms[i]
                used[k]+=1; V[k]=unit[i]
            U=np.zeros((n,rank)); U[np.arange(n),assignment]=coef
            H=U.T@M@U
            V=np.linalg.solve(H+1e-10*np.trace(H)/rank*np.eye(rank),U.T@MA)
            E=A-U@V
            loss=float(np.sum(E*(M@E)))
            # Local error remains part of the metric even for class-sensitive merges.
            if best is None or loss<best[0]:
                best=(loss,U.copy(),V.copy())
            if prev is not None and np.array_equal(prev,assignment):
                break
            prev=assignment.copy()
    loss,U,V=best
    vn=np.maximum(np.linalg.norm(V,axis=1),1e-10)
    target=np.median(norms)
    U*=vn[None,:]/target
    V*=target/vn[:,None]
    E=A-U@V
    approx=U@V
    cos=np.sum(A*approx,1)/(norms*np.maximum(np.linalg.norm(approx,axis=1),1e-10))
    print(name,'weighted relative error',np.sqrt(loss/anorm),
          'ordinary relative error',np.linalg.norm(E)/np.linalg.norm(A),
          'row cosine quantiles',np.percentile(cos,[0,25,50,75,100]),
          'decoder nonzeros per row',np.unique((U>0).sum(1)))
    return U,V
'''
open(path,'w').write(text+hard)
print('Installed one-prototype factorization.')
```

> **Reviewer note on this step (code): allowed.** Only defines a weight-row clustering function.

**Test harness** (ran the program)

~~~~text
Installed one-prototype factorization.

[passes left 50 of 50; replies left 80 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 11: Astra

I’ll rebuild the front blocks with the stricter, single-prototype decoder. The larger reconstruction errors will now describe meaningful filter substitutions rather than dense cancellations.

```python
# WHY: Rebuild the front layers using the revised weight-only, ReLU-compatible channel merging rule.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, time
sys.path.insert(0,'/work')
from algebra import stencil,smooth_gram,project_kernel,valid_sum
from compression import factor_weights,compressed_direction,compress_conv
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz'); im=np.load('/work/input_metric.npz')
out={}; aux={}
w=im['p1']; L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[w.reshape(32,-1)@L,beta]
U,V=factor_weights(A,16,d['B1'],strength=.75,seeds=12,name='c1')
cw=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(16,3,3,3)
m1=compressed_direction(U,A,V,a['m1'])
out['c1_w']=cw
out['c1_b']=V[:,-1]-cw.sum((2,3))@im['offset']
aux.update(U1=U,m1=m1,beta1=V[:,-1])
w2=np.einsum('oihw,ir->orhw',z['conv2_w'],U)
p2=project_kernel(w2,stencil(5,3),stencil(3,3),1.3).reshape(64,16,3,3)
cs=(m1/np.mean(m1))**2
s0=smooth_gram(stencil(5,3),stencil(5,3),1.3)
s1=smooth_gram(stencil(3,3),stencil(3,3),1.3)
n0=np.einsum('oip,i,pq,oiq->o',w2.reshape(64,16,-1),cs,s0,w2.reshape(64,16,-1),optimize=True)
n1=np.einsum('oip,i,pq,oiq->o',p2.reshape(64,16,-1),cs,s1,p2.reshape(64,16,-1),optimize=True)
p2*=np.clip(np.sqrt(n0/np.maximum(n1,1e-15)),1,1.3)[:,None,None,None]
beta=z['conv2_b']+a['k2']@a['m1']
cw,cb,U,m2=compress_conv(p2,beta,32,d['B2'],m1,a['m2'],s1,
                        strength=.8,name='c2',seeds=12)
out['c2_w']=cw; out['c2_b']=cb-valid_sum(cw,32)@m1
aux.update(U2=U,m2=m2,beta2=cb)
w3=np.einsum('oihw,ir->orhw',z['conv3_w'],U).reshape(96,32,9)
pos=np.concatenate([stencil(3,3,2)+[dy,dx] for dy in [0,1] for dx in [0,1]])
full=np.tile(w3/4,(1,1,4))
p3=project_kernel(full,pos,stencil(3,3),1.25).reshape(96,32,3,3)
s0=smooth_gram(pos,pos,1.25); s1=smooth_gram(stencil(3,3),stencil(3,3),1.25)
cs=(m2/np.mean(m2))**2
n0=np.einsum('oip,i,pq,oiq->o',full,cs,s0,full,optimize=True)
n1=np.einsum('oip,i,pq,oiq->o',p3.reshape(96,32,-1),cs,s1,p3.reshape(96,32,-1),optimize=True)
p3*= (1.08*np.clip(np.sqrt(n0/np.maximum(n1,1e-15)),1,1.5))[:,None,None,None]
beta=z['conv3_b']+a['k3']@a['m2']+a['m3']
cw,cb,U,m3=compress_conv(p3,beta,48,d['B3'],m2,a['m3'],s1,
                        strength=.8,name='c3',seeds=12)
out['c3_w']=cw; out['c3_b']=cb-valid_sum(cw,16)@m2
aux.update(U3=U,m3=m3,beta3=cb)
np.savez('/work/front_weights.npz',**out)
np.savez('/work/front_factors.npz',**aux)
for k in ['m1','m2','m3']:
    print(k,'direction quantiles',np.percentile(aux[k],[0,25,50,75,100]))
'''
open('/work/build_front.py','w').write(script)
exec(script)
```

> **Reviewer note on this step (code): allowed.** Rebuilds layers from weight tensors only.

**Test harness** (ran the program)

~~~~text
c1 weighted relative error 0.32706656741571755 ordinary relative error 0.44156828671528014 row cosine quantiles [0.64420631 0.76290031 0.91241362 0.99359781 0.99966697] decoder nonzeros per row [1]
c2 weighted relative error 0.3265062828774862 ordinary relative error 0.44046155223358907 row cosine quantiles [0.48320242 0.7930524  0.91751894 0.9923658  0.99900382] decoder nonzeros per row [1]
c3 weighted relative error 0.3381808507465172 ordinary relative error 0.48443450991660403 row cosine quantiles [0.47660521 0.76608632 0.89452668 0.97753702 0.99885597] decoder nonzeros per row [1]
m1 direction quantiles [0.17453162 0.25818395 0.29512928 0.31525859 0.3814621 ]
m2 direction quantiles [0.14049166 0.25641482 0.31599912 0.35395844 0.50696897]
m3 direction quantiles [0.4422816  0.55842277 0.60174182 0.66695203 0.88171767]

[passes left 50 of 50; replies left 79 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 12: Astra

There is another algebraic option: paired units \(\mathrm{ReLU}(v)\) and \(\mathrm{ReLU}(-v)\) preserve \(v\) exactly through their difference. I’ll compare a paired construction against single-prototype merging using weight-distance bounds only.

```python
# WHY: Implement polarity-paired weight factorization and compare analytic weight-distance bounds, without evaluating activations.
import numpy as np
code=r'''

def paired_factor_weights(A,rank,B=None,seeds=16,name=""):
    n,d=A.shape; k=rank//2
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None:
        rw=np.ones(n)
    else:
        imp=np.maximum(np.linalg.norm(B,axis=0),1e-10)
        rw=np.clip((imp/np.median(imp))**.35,.5,2.)
    rw/= (norms/np.median(norms))**.25
    unit=A/norms[:,None]
    best=None
    for seed in range(seeds):
        rng=np.random.default_rng(8173+seed)
        ids=[int(np.argmax(rw*norms)) if seed==0 else int(rng.choice(n))]
        residual=np.ones(n)
        for j in range(1,k):
            residual=np.minimum(residual,1-(unit@unit[ids[-1]])**2)
            residual[ids]=0
            score=np.maximum(residual,0)*(rw*norms)
            idx=int(np.argmax(score)) if seed==0 else int(rng.choice(n,p=score/score.sum()))
            ids.append(idx)
        V=unit[ids].copy()
        prev=None
        for it in range(60):
            dot=A@V.T
            assignment=np.argmax(np.abs(dot),axis=1)
            used=np.bincount(assignment,minlength=k)
            for kk in np.flatnonzero(used==0):
                err=norms**2-dot[np.arange(n),assignment]**2
                err[used[assignment]<=1]=-np.inf
                ii=int(np.argmax(err*rw**2))
                used[assignment[ii]]-=1; assignment[ii]=kk; used[kk]+=1
                V[kk]=unit[ii]
            for kk in range(k):
                ids_k=np.flatnonzero(assignment==kk)
                group=A[ids_k]*rw[ids_k,None]
                # Principal direction of a group of source-weight rows.
                _,_,vt=np.linalg.svd(group,full_matrices=False)
                vv=vt[0]
                if vv@V[kk]<0: vv=-vv
                V[kk]=vv
            dot=A@V.T
            ids_k=np.argmax(np.abs(dot),axis=1)
            N=np.zeros((n,k))
            N[np.arange(n),ids_k]=np.abs(dot[np.arange(n),ids_k])
            P=np.linalg.solve(V@V.T+1e-9*np.eye(k),V@A.T).T
            elin=np.linalg.norm(A-P@V,axis=1)
            eabs=np.sqrt(np.maximum(norms**2-N.sum(1)**2,0))
            bound=.5*(elin+eabs)
            score=np.sum((rw*bound)**2)
            if best is None or score<best[0]:
                best=(score,V.copy(),P.copy(),N.copy(),bound.copy(),elin.copy(),eabs.copy())
            if prev is not None and np.array_equal(prev,assignment):
                break
            prev=assignment.copy()
    score,V,P,N,bound,elin,eabs=best
    med=np.median(norms)
    V*=med; P/=med; N/=med
    decoder=np.c_[.5*(N+P),.5*(N-P)]
    basis=np.r_[V,-V]
    print(name,'paired relative bound',np.sqrt(score/np.sum((rw*norms)**2)),
          'linear residual',np.linalg.norm(A-decoder@basis)/np.linalg.norm(A),
          'absolute-part residual',np.linalg.norm(eabs)/np.linalg.norm(A))
    return decoder,basis,bound

def paired_direction(U,A,V,m):
    k=V.shape[0]//2
    N=U[:,:k]+U[:,k:]
    na=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    nv=np.linalg.norm(V[:k],axis=1)
    # ReLU(z)+ReLU(-z)=|z|; only bias-derived directions enter this transfer.
    absdir=np.maximum(2*m-A[:,-1],.02)
    q=absdir/na
    med=np.median(q)
    q=np.clip(q,.25*med,3*med)
    weights=(N*nv[None,:]/na[:,None])**2
    qv=weights.T@q/np.maximum(weights.sum(0),1e-12)
    absolute=nv*qv
    beta=V[:k,-1]
    return np.maximum(np.r_[.5*(absolute+beta),.5*(absolute-beta)],.005)
'''
open('/work/paired.py','w').write('import numpy as np\n'+code)
import sys
sys.path.insert(0,'/work')
from paired import paired_factor_weights
z=np.load('/work/source_weights.npz'); im=np.load('/work/input_metric.npz')
d=np.load('/work/contrast_directions.npz')
f=np.load('/work/front_factors.npz'); fw=np.load('/work/front_weights.npz')
L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[im['p1'].reshape(32,-1)@L,beta]
U,V,bound=paired_factor_weights(A,16,d['B1'],name='c1')
oldV=np.c_[fw['c1_w'].reshape(16,-1)@L,f['beta1']]
oldbound=np.linalg.norm(A-f['U1']@oldV,axis=1)
print('Unweighted direct replacement bound:',np.linalg.norm(oldbound)/np.linalg.norm(A))
print('Unweighted paired bound:',np.linalg.norm(bound)/np.linalg.norm(A))
np.savez('/work/paired_c1_factor.npz',U=U,V=V)
```

> **Reviewer note on this step (code): allowed.** Paired factorization scored by weight-distance bounds.

**Test harness** (ran the program)

~~~~text
c1 paired relative bound 0.41780599805270435 linear residual 0.36141004935971177 absolute-part residual 0.5715670019713253
Unweighted direct replacement bound: 0.44156828671528014
Unweighted paired bound: 0.4639033024737406

[passes left 50 of 50; replies left 78 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 13: Astra

The initial paired first-layer construction has a slightly worse bound, so I won’t use it as-is. I’ll refine it with a joint linear-and-directional weight objective and retain it only where the analytic bound improves.

```python
# WHY: Refine paired prototypes by joint least-squares objectives on weight matrices, not on network behavior.
import numpy as np
text=open('/work/paired.py').read()
# Rename the initializer so the refined version can reuse it.
text=text.replace('def paired_factor_weights(A,rank,','def initial_paired_factor_weights(A,rank,',1)
extra=r'''

def paired_factor_weights(A,rank,B=None,seeds=16,name=""):
    U0,V0,_=initial_paired_factor_weights(A,rank,B,seeds=seeds,name=name+' initial')
    n,d=A.shape; k=rank//2
    norm=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None: imp=np.ones(n)
    else:
        imp=np.maximum(np.linalg.norm(B,axis=0),1e-10)
        imp=np.clip((imp/np.median(imp))**.35,.5,2.)
    rw=imp/(norm/np.median(norm))**.25
    WA=rw[:,None]**2*A
    initial=V0[:k]/np.linalg.norm(V0[:k],axis=1,keepdims=True)
    _,_,svd=np.linalg.svd(A*rw[:,None],full_matrices=False)
    best=None
    for init in [initial,svd[:k]]:
        for lam in [.25,.5,1.,2.,4.]:
            V=init.copy()
            for it in range(60):
                V/=np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
                dot=A@V.T
                ix=np.argmax(np.abs(dot),axis=1)
                Q=np.zeros((n,k)); Q[np.arange(n),ix]=dot[np.arange(n),ix]
                N=np.abs(Q)
                P=np.linalg.solve(V@V.T+1e-9*np.eye(k),V@A.T).T
                elin=np.linalg.norm(A-P@V,axis=1)
                eabs=np.linalg.norm(A-Q@V,axis=1)
                bound=.5*(elin+eabs)
                score=np.sum((rw*bound)**2)
                if best is None or score<best[0]:
                    best=(score,V.copy(),P.copy(),N.copy(),bound.copy(),elin.copy(),eabs.copy())
                H=P.T@(rw[:,None]**2*P)+lam*Q.T@(rw[:,None]**2*Q)
                rhs=(P+lam*Q).T@WA
                Vnew=np.linalg.solve(H+1e-8*np.trace(H)/k*np.eye(k),rhs)
                if np.linalg.norm(Vnew-V)<1e-7*np.linalg.norm(V): break
                V=Vnew
    score,V,P,N,bound,elin,eabs=best
    scale=np.median(norm)
    basis=np.r_[V*scale,-V*scale]
    decoder=np.c_[.5*(N+P),.5*(N-P)]/scale
    print(name,'refined paired relative bound',np.sqrt(score/np.sum((rw*norm)**2)),
          'linear residual',np.linalg.norm(elin)/np.linalg.norm(A),
          'absolute-part residual',np.linalg.norm(eabs)/np.linalg.norm(A))
    return decoder,basis,bound
'''
open('/work/paired.py','w').write(text+extra)
import sys
sys.path.insert(0,'/work')
from paired import paired_factor_weights
z=np.load('/work/source_weights.npz'); im=np.load('/work/input_metric.npz')
d=np.load('/work/contrast_directions.npz')
L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[im['p1'].reshape(32,-1)@L,beta]
U,V,bound=paired_factor_weights(A,16,d['B1'],name='c1')
np.savez('/work/paired_c1_factor.npz',U=U,V=V)
print('Unweighted refined bound',np.linalg.norm(bound)/np.linalg.norm(A))
```

> **Reviewer note on this step (code): allowed.** Refines prototypes against weight rows.

**Test harness** (ran the program)

~~~~text
c1 initial paired relative bound 0.41780599805270435 linear residual 0.36141004935971177 absolute-part residual 0.5715670019713253
c1 refined paired relative bound 0.40087405150641015 linear residual 0.30914853613566123 absolute-part residual 0.5726682064723173
Unweighted refined bound 0.435568040097871

[passes left 50 of 50; replies left 77 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 14: Astra

I’ll improve the spatial projections using Gram matrices derived from the filters themselves. A fixed positive-semidefinite polynomial of each Gram matrix will define the next layer’s compression norm. This accounts for correlated channels without generating inputs or evaluating activations.

```python
# WHY: Define stationary weight-Gram metrics and analytic centering rules for joint channel/spatial kernel projection.
import numpy as np
code=r'''
import numpy as np
from algebra import stencil
from compression import factor_weights
from paired import paired_factor_weights

C0=1/np.sqrt(2*np.pi)

def scale_from_direction(m,beta):
    # Inverse of the fixed homogeneous norm-completion rule below.
    return np.maximum(np.sqrt(np.maximum(m*(m-beta),.0025))/C0,.05)

def direction_from_scale(gamma,beta):
    return .5*(beta+np.sqrt(beta*beta+4*C0*C0*gamma*gamma))

class PixelMetric:
    def __init__(self,coef):
        self.coef=coef
        self.u=[np.array([1,1,1])/np.sqrt(3),
                np.array([1,-1,0])/np.sqrt(2),
                np.array([1,1,-2])/np.sqrt(6)]
        self.spec=[]
        for ci,lens in [(0,[0,.5,1.,2.,4.,8.,32.]),(1,[0,2.,32.]),(2,[0,2.,32.])]:
            for ell in lens: self.spec.append((ci,ell))
        self.n=3; self.cache={}
    def cov(self,dy,dx):
        key=(int(dy),int(dx))
        if key in self.cache: return self.cache[key]
        r2=dy*dy+dx*dx
        val=np.zeros((3,3))
        for coef,(ci,ell) in zip(self.coef,self.spec):
            k=float(r2==0) if ell==0 else np.exp(-r2/(2*ell*ell))
            val+=coef*k*np.outer(self.u[ci],self.u[ci])
        self.cache[key]=val
        return val

def patch_metric(metric,p,q):
    # C-major, then stencil-position ordering.
    n=metric.n
    ans=np.empty((n,len(p),n,len(q)))
    for i,u in enumerate(p):
        for j,v in enumerate(q):
            ans[:,i,:,j]=metric.cov(int(u[0]-v[0]),int(u[1]-v[1]))
    return ans.reshape(n*len(p),n*len(q))

class ConvMetric:
    def __init__(self,w,beta,previous,stride=2):
        self.w=w; self.beta=beta; self.previous=previous; self.stride=stride
        self.n=w.shape[0]; self.pos=stencil(w.shape[2],w.shape[3]).astype(int)
        self.flat=w.reshape(self.n,-1)
        self.cache={}; self.pre_cache={}
        self.G0=self.pre(0,0)
        self.gamma=np.sqrt(np.maximum(np.diag(self.G0),1e-12))
        t=beta/self.gamma
        v=np.clip((.5-1/(2*np.pi))+C0*t,.05,.95)
        self.std=self.gamma*np.sqrt(v)
        self.direction=direction_from_scale(self.gamma,beta)
    def pre(self,dy,dx):
        key=(int(dy),int(dx))
        if key in self.pre_cache: return self.pre_cache[key]
        neg=(-key[0],-key[1])
        if neg in self.pre_cache: return self.pre_cache[neg].T
        shifted=self.pos+np.array([self.stride*dy,self.stride*dx])
        cov=patch_metric(self.previous,shifted,self.pos)
        val=self.flat@cov@self.flat.T
        self.pre_cache[key]=val
        return val
    def cov(self,dy,dx):
        key=(int(dy),int(dx))
        if key in self.cache: return self.cache[key]
        neg=(-key[0],-key[1])
        if neg in self.cache: return self.cache[neg].T
        corr=self.pre(dy,dx)/np.outer(self.gamma,self.gamma)
        corr=np.clip(corr,-1,1)
        # Positive sums and Schur products preserve PSD over every finite stencil.
        val=(.733*corr+.267*corr*corr)*np.outer(self.std,self.std)
        self.cache[key]=val
        return val

def choose_factor(A,rank,B,name):
    U,V=factor_weights(A,rank,B,strength=.8,seeds=16,name=name+' direct')
    b1=np.linalg.norm(A-U@V,axis=1)
    U2,V2,b2=paired_factor_weights(A,rank,B,seeds=16,name=name+' paired')
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    imp=np.maximum(np.linalg.norm(B,axis=0),1e-10)
    rw=np.clip((imp/np.median(imp))**.35,.5,2.)/(norms/np.median(norms))**.25
    s1=np.sum((rw*b1)**2); s2=np.sum((rw*b2)**2)
    # Prefer direct merges unless the paired bound is materially smaller.
    paired=s2<.95*s1
    print(name,'bound norm direct/paired',np.sqrt(s1),np.sqrt(s2),'selected',('paired' if paired else 'direct'))
    return (U2,V2,'paired') if paired else (U,V,'direct')

def project_and_compress(sourcew,srcpos,dstpos,metric,beta,mout,rank,B,gain_limits,name):
    n,inc=sourcew.shape[:2]
    flat=sourcew.reshape(n,-1)
    Ct=patch_metric(metric,dstpos,dstpos)
    Cts=patch_metric(metric,dstpos,srcpos)
    reg=.002*np.trace(Ct)/len(Ct)
    Creg=Ct+reg*np.eye(len(Ct))
    projected=np.linalg.solve(Creg,Cts@flat.T).T
    norm=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',projected,Ct,projected,optimize=True),1e-12))
    desired=scale_from_direction(mout,beta)
    gain=np.clip(desired/norm,*gain_limits)
    projected*=gain[:,None]
    L=np.linalg.cholesky(Creg)
    A=np.c_[projected@L,beta]
    U,V,kind=choose_factor(A,rank,B,name)
    newflat=np.linalg.solve(L.T,V[:,:-1].T).T
    newbeta=V[:,-1]
    gamma=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',newflat,Ct,newflat,optimize=True),1e-12))
    direction=direction_from_scale(gamma,newbeta)
    print(name,'projection gain quantiles',np.percentile(gain,[0,25,50,75,100]),
          'new scale quantiles',np.percentile(gamma,[0,25,50,75,100]))
    return newflat,newbeta,U,direction,kind
'''
open('/work/weight_metrics.py','w').write(code)
print('Wrote /work/weight_metrics.py')
```

> **Reviewer note on this step (code): allowed.** Defines weight-Gram metrics; no input is evaluated.

**Test harness** (ran the program)

~~~~text
Wrote /work/weight_metrics.py

[passes left 50 of 50; replies left 76 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 15: Astra

I’ll rebuild the front layers with joint spatial/channel projection and the smaller of the two weight-distance bounds. The projection gains are fixed algebraic normalizations from the bias-derived directions.

```python
# WHY: Construct improved c1–c3 using joint weight-Gram kernel projection and weight-bound-based channel compression.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, time
sys.path.insert(0,'/work')
from algebra import stencil,valid_sum
from weight_metrics import PixelMetric,ConvMetric,project_and_compress
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz'); im=np.load('/work/input_metric.npz')
out={}; aux={}; kinds={}
pixel=PixelMetric(im['coefficients'])
t0=time.time()
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
flat,cb,U,m,kind=project_and_compress(z['conv1_w'],stencil(3,5),stencil(3,3),
    pixel,beta,a['m1'],16,d['B1'],(.65,1.5),'c1')
cw=flat.reshape(16,3,3,3)
out['c1_w']=cw; out['c1_b']=cb-cw.sum((2,3))@im['offset']
metric1=ConvMetric(cw,cb,pixel,2)
aux.update(U1=U,m1=m,beta1=cb); kinds['c1']=kind
w=np.einsum('oihw,ir->orhw',z['conv2_w'],U)
beta=z['conv2_b']+a['k2']@a['m1']
flat,cb,U,m,kind=project_and_compress(w,stencil(5,3),stencil(3,3),
    metric1,beta,a['m2'],32,d['B2'],(.6,1.8),'c2')
cw=flat.reshape(32,16,3,3)
out['c2_w']=cw; out['c2_b']=cb-valid_sum(cw,32)@aux['m1']
metric2=ConvMetric(cw,cb,metric1,2)
aux.update(U2=U,m2=m,beta2=cb); kinds['c2']=kind
w3=np.einsum('oihw,ir->orhw',z['conv3_w'],U).reshape(96,32,9)
pos=np.concatenate([stencil(3,3,2)+[dy,dx] for dy in [0,1] for dx in [0,1]])
full=np.tile(w3/4,(1,1,4))
beta=z['conv3_b']+a['k3']@a['m2']+a['m3']
flat,cb,U,m,kind=project_and_compress(full,pos,stencil(3,3),
    metric2,beta,a['m3'],48,d['B3'],(.6,2.),'c3')
cw=flat.reshape(48,32,3,3)
out['c3_w']=cw; out['c3_b']=cb-valid_sum(cw,16)@aux['m2']
metric3=ConvMetric(cw,cb,metric2,2)
aux.update(U3=U,m3=m,beta3=cb); kinds['c3']=kind
np.savez('/work/front_weights_gram.npz',**out)
np.savez('/work/front_factors_gram.npz',**aux)
with open('/work/front_metric.pkl','wb') as f: pickle.dump(metric3,f)
open('/work/front_design.txt','w').write(repr(kinds))
for k in ['m1','m2','m3']:
    print(k,'direction quantiles',np.percentile(aux[k],[0,25,50,75,100]))
print('Kinds',kinds,'elapsed',time.time()-t0)
'''
open('/work/build_front_gram.py','w').write(script)
exec(script)
```

> **Reviewer note on this step (code): allowed.** Builds c1-c3 from weight-derived metrics.

**Test harness** (ran the program)

~~~~text
c1 direct weighted relative error 0.3082978416777374 ordinary relative error 0.4089544277422076 row cosine quantiles [0.53751642 0.86917272 0.92553837 0.98218966 0.99917672] decoder nonzeros per row [1]
c1 paired initial paired relative bound 0.4014138111911438 linear residual 0.3207585174228074 absolute-part residual 0.5439303819252275
c1 paired refined paired relative bound 0.389375956660997 linear residual 0.2848766308884883 absolute-part residual 0.5501847604902337
c1 bound norm direct/paired 1.9605830910180195 2.187840182733315 selected direct
c1 projection gain quantiles [0.77876305 1.02440441 1.10747656 1.23898359 1.46667403] new scale quantiles [0.82923529 0.8321103  0.84520672 0.84903737 0.85219946]
c2 direct weighted relative error 0.3533825453582206 ordinary relative error 0.4134372741729413 row cosine quantiles [0.62274977 0.82990479 0.91837935 0.97373765 0.99905399] decoder nonzeros per row [1]
c2 paired initial paired relative bound 0.41771893732824006 linear residual 0.32274520361624726 absolute-part residual 0.5518909168769635
c2 paired refined paired relative bound 0.3827147688822967 linear residual 0.2387101808975285 absolute-part residual 0.5625568931163605
c2 bound norm direct/paired 2.9974873876702515 2.981811292463148 selected direct
c2 projection gain quantiles [0.67136022 1.11870198 1.34371064 1.50520337 1.8       ] new scale quantiles [0.89479871 0.92223553 0.92761905 0.9327782  0.93735139]
c3 direct weighted relative error 0.29469587798751723 ordinary relative error 0.38641153496407527 row cosine quantiles [0.70966727 0.85893626 0.93413262 0.99532648 0.99804368] decoder nonzeros per row [1]
c3 paired initial paired relative bound 0.3758863054180263 linear residual 0.24429221288514588 absolute-part residual 0.529649984824659
c3 paired refined paired relative bound 0.34343336967454186 linear residual 0.17605182556083296 absolute-part residual 0.531087940315876
c3 bound norm direct/paired 3.382918680754829 3.186563084135911 selected paired
c3 projection gain quantiles [0.7143431  1.23575581 1.53999248 1.84945647 2.        ] new scale quantiles [0.62473468 0.78053269 0.7926826  0.8301382  0.88724671]
m1 direction quantiles [0.25384982 0.26423021 0.29408587 0.31191434 0.32020969]
m2 direction quantiles [0.23826637 0.28262848 0.29558417 0.31057141 0.32722568]
m3 direction quantiles [0.08185897 0.15912543 0.3750165  0.62845664 0.75883108]
Kinds {'c1': 'direct', 'c2': 'direct', 'c3': 'paired'} elapsed 1.4443552494049072

[passes left 50 of 50; replies left 75 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 16: Astra

The weight-bound comparison selected direct merges for c1/c2 and polarity pairs for c3. Next I’ll fold the residual block into conv5 and project that composed operator into the 16-channel pointwise bottleneck.

```python
# WHY: Build c4 from an algebraically composed residual/conv5 operator and inspect weight-derived final-layer scales.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, time
sys.path.insert(0,'/work')
from algebra import stencil
from weight_metrics import (ConvMetric,patch_metric,scale_from_direction,
                           direction_from_scale,choose_factor)
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz'); ff=np.load('/work/front_factors_gram.npz')
with open('/work/front_metric.pkl','rb') as f: metric3=pickle.load(f)
start=time.time()
mu4=a['m3']+a['k4']@a['m3']+z['conv4_b']
gate4=np.clip(a['m4']/np.maximum(2*a['m4']-mu4,.05),.35,.95)
r4=np.zeros((96,96,3,3))
for g in range(4):
    r4[g*24:(g+1)*24,g*24:(g+1)*24]=z['conv4_w'][g*24:(g+1)*24]
r4[np.arange(96),np.arange(96),1,1]+=1.
def pathvalid(d5,d4):
    ans=1.
    for u,v in zip(d5,d4):
        ans*=max(0,1-(max(0,u,u+v)-min(0,u,u+v))/8)
    return ans
k45=np.zeros((128,96,3,9))
for x5 in range(7):
    w5=z['conv5_w'][:,:,0,x5]*gate4[None,:]
    for y4 in range(3):
        for x4 in range(3):
            k45[:,:,y4,x5+x4]+=pathvalid((0,x5-3),(y4-1,x4-1))*(w5@r4[:,:,y4,x4])
full=np.einsum('oihw,ir->orhw',k45,ff['U3'])
pos=stencil(3,9); point=np.zeros((1,2),int)
Ct=patch_metric(metric3,point,point)
Cts=patch_metric(metric3,point,pos)
reg=.002*np.trace(Ct)/48
Creg=Ct+reg*np.eye(48)
projected=np.linalg.solve(Creg,Cts@full.reshape(128,-1).T).T
beta5=z['conv5_b']+a['k5']@a['m4']
gamma5=scale_from_direction(a['m5'],beta5)
norm=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',projected,Ct,projected,optimize=True),1e-12))
gain=np.clip(gamma5/norm,.6,2.5)
projected*=gain[:,None]
L=np.linalg.cholesky(Creg)
A=np.c_[projected@L,beta5]
U,V,kind=choose_factor(A,16,d['B5'],'c4')
cw=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(16,48,1,1)
cb=V[:,-1]
metric4=ConvMetric(cw,cb,metric3,1)
m4small=metric4.direction
out=dict(c4_w=cw,c4_b=cb-cw[:,:,0,0]@ff['m3'])
np.savez('/work/bottleneck_weights.npz',**out)
np.savez('/work/bottleneck_factors.npz',U5=U,m5=m4small,beta5=cb,projected5=projected,
         source_beta5=beta5,gate4=gate4)
# Retain an uncompressed weight metric for the source conv5 directions.
source5metric=ConvMetric(projected.reshape(128,48,1,1),beta5,metric3,1)
beta6=z['conv6_b']+a['k6']@a['m5']
source6metric=ConvMetric(z['conv6_w'],beta6,source5metric,1)
rawscale=source6metric.gamma
balance=np.linalg.norm(z['fc1_w'],axis=0)
gamma6=np.sqrt(rawscale*balance)
m6=direction_from_scale(gamma6,beta6)
np.savez('/work/final_scales.npz',gamma6=gamma6,m6=m6,beta6=beta6,raw_gamma6=rawscale,
         balance_gamma6=balance)
with open('/work/tail_metrics.pkl','wb') as f: pickle.dump((metric4,source6metric),f)
open('/work/bottleneck_design.txt','w').write(kind)
print('Residual gate quantiles',np.percentile(gate4,[0,25,50,75,100]))
print('c4 gain quantiles',np.percentile(gain,[0,25,50,75,100]))
for k,v in [('conv6 operator scale',rawscale),('head-column norm',balance),('balanced scale',gamma6),('final direction',m6)]:
    print(k,np.percentile(v,[0,25,50,75,100]))
print('Elapsed',time.time()-start)
'''
open('/work/build_bottleneck.py','w').write(script)
exec(script)
```

> **Reviewer note on this step (code): allowed.** Folds the residual block and conv5 algebraically into c4.

**Test harness** (ran the program)

~~~~text
c4 direct weighted relative error 0.4140085284787087 ordinary relative error 0.5526327701895032 row cosine quantiles [0.19457808 0.75172691 0.85524183 0.9101774  0.97480052] decoder nonzeros per row [1]
c4 paired initial paired relative bound 0.44933012820082635 linear residual 0.32262140159119956 absolute-part residual 0.5780320211966399
c4 paired refined paired relative bound 0.43188675010956507 linear residual 0.2867712371264616 absolute-part residual 0.5803449820537617
c4 bound norm direct/paired 5.84893363867432 4.560000232700663 selected paired
Residual gate quantiles [0.57570325 0.66699531 0.71736382 0.83174256 0.95      ]
c4 gain quantiles [0.6        1.24453863 1.75073976 2.34827755 2.5       ]
conv6 operator scale [0.68042313 0.92881114 1.02531509 1.12361164 1.61748494]
head-column norm [0.67288769 0.80110578 0.83036273 0.87870815 1.01808354]
balanced scale [0.67664492 0.86184968 0.91926869 0.97987399 1.13370518]
final direction [0.24259746 0.32249657 0.3455202  0.3737599  0.47521889]
Elapsed 0.8957138061523438

[passes left 50 of 50; replies left 74 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 17: Astra

For the head, I’ll use an affine fold of conv6, retain a compressed rectified dense head, and add a first-order attention correction derived from the weight Gram matrices. The dense weights will also preserve conv6’s padding-dependent pooling coefficients.

```python
# WHY: Construct the head from weight products, finite-grid pooling coefficients, and a weight-Gram first-order attention correction.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, time
sys.path.insert(0,'/work')
from weight_metrics import C0,direction_from_scale,choose_factor
z=np.load('/work/source_weights.npz'); d=np.load('/work/contrast_directions.npz')
bf=np.load('/work/bottleneck_factors.npz'); sc=np.load('/work/final_scales.npz')
with open('/work/tail_metrics.pkl','rb') as f:
    metric4,metric6=pickle.load(f)
start=time.time()
gamma6=sc['gamma6']; beta6=sc['beta6']; m6=sc['m6']
vfac=np.clip(.5-1/(2*np.pi)+C0*beta6/gamma6,.05,.95)
std6=gamma6*np.sqrt(vfac)
rescale=std6/metric6.std
def cov6(dy,dx):
    return metric6.cov(dy,dx)*np.outer(rescale,rescale)
covmean6=np.zeros((128,128))
# Also build the metric for column-averaged c4 maps, indexed [channel,row].
cbar=np.empty((16,8,16,8))
rowcov={}
for dy in range(-7,8):
    cv=np.zeros((16,16))
    for dx in range(-7,8):
        colweight=(8-abs(dx))/64
        cv+=colweight*metric4.cov(dy,dx)
        covmean6+=(8-abs(dy))*(8-abs(dx))/4096*cov6(dy,dx)
    rowcov[dy]=cv
for h in range(8):
    for k in range(8):
        cbar[:,h,:,k]=rowcov[h-k]
Cbar=cbar.reshape(128,128)
Cbar=(Cbar+Cbar.T)/2
Cpoint=cov6(0,0)
within=(Cpoint-covmean6)
within=(within+within.T)/2
delta=within@z['attn_q']
m6att=np.maximum(m6+delta,.02)
# Fixed derivative of the homogeneous centering rule.
gate6=np.clip(m6/np.maximum(2*m6-beta6,.02),.2,.85)
# Pooling matrix: source conv6 acts vertically, with actual 8-row zero-padding.
P=np.zeros((128,128,8))
for h in range(8):
    for k in range(7):
        outputrow=h-(k-3)
        if 0<=outputrow<8:
            P[:,:,h]+=z['conv6_w'][:,:,k,0]/8
# P maps the column-averaged source conv5 maps into globally averaged conv6 preactivations.
H=np.einsum('ao,o,oir,ic->acr',z['fc1_w'],gate6,P,bf['U5'],optimize=True).reshape(128,128)
betaH=z['fc1_w']@m6att+z['fc1_b']
sourceHcov=z['fc1_w']@covmean6@z['fc1_w'].T
sourceHscale=np.sqrt(np.maximum(np.diag(sourceHcov),1e-12))
current=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',H,Cbar,H,optimize=True),1e-12))
gain=np.clip(sourceHscale/current,.75,1.6)
H*=gain[:,None]
reg=.002*np.trace(Cbar)/128
L=np.linalg.cholesky(Cbar+reg*np.eye(128))
A=np.c_[H@L,betaH]
Uh,Vh,kind=choose_factor(A,48,d['F'],'f1')
newH=np.linalg.solve(L.T,Vh[:,:-1].T).T
newbeta=Vh[:,-1]
gammaH=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',newH,Cbar,newH,optimize=True),1e-12))
mHnew=direction_from_scale(gammaH,newbeta)
mHsource=direction_from_scale(sourceHscale,betaH)
# Convert column means back to C,H,W flattening.
f1_w=np.repeat(newH.reshape(48,16,8,1)/8,8,axis=3).reshape(48,1024)
mbar=np.repeat(bf['m5'],8)
f1_b=newbeta-newH@mbar
F=d['F']
f2_w=F@Uh
s=z['subset'].astype(int)
f2_b=z['fc2_b'][s].copy()
f2_b-=f2_b.mean()
f2_b+=F@(mHsource-Uh@mHnew)
answer={}
for file in ['/work/front_weights_gram.npz','/work/bottleneck_weights.npz']:
    data=np.load(file)
    answer.update({k:np.asarray(data[k],dtype=np.float64) for k in data.files})
answer.update(f1_w=f1_w.astype(np.float64),f1_b=f1_b.astype(np.float64),
              f2_w=f2_w.astype(np.float64),f2_b=f2_b.astype(np.float64))
np.savez('/work/answer.npz',**answer)
np.savez('/work/head_factors.npz',Uh=Uh,betaH=betaH,betaHnew=newbeta,mHsource=mHsource,
         mHnew=mHnew,Cbar=Cbar,covmean6=covmean6,within=within,attention_delta=delta,
         m6att=m6att,gate6=gate6)
open('/work/head_design.txt','w').write(kind)
print('Attention correction quantiles',np.percentile(delta,[0,25,50,75,100]))
print('Weight-metric attention variance',z['attn_q']@within@z['attn_q'])
print('Within-metric min eigenvalue',np.linalg.eigvalsh(within)[0])
print('Head gain quantiles',np.percentile(gain,[0,25,50,75,100]))
print('Head selected',kind)
print('Final bias',f2_b)
print('Tensor count',len(answer),'parameter count',sum(v.size for v in answer.values()))
print('All tensors finite',all(np.isfinite(v).all() for v in answer.values()))
print('Elapsed',time.time()-start)
'''
open('/work/build_head.py','w').write(script)
exec(script)
```

> **Reviewer note on this step (code): allowed.** Head built from weight products and weight-derived covariances.

**Test harness** (ran the program)

~~~~text
f1 direct weighted relative error 0.16280513047692866 ordinary relative error 0.25681810294159046 row cosine quantiles [0.64464801 0.93259138 0.96610685 0.98509493 0.99762466] decoder nonzeros per row [1]
f1 paired initial paired relative bound 0.16180647897556222 linear residual 0.013347593579962356 absolute-part residual 0.2883708275476002
f1 paired refined paired relative bound 0.15829380049724384 linear residual 0.006527948314932707 absolute-part residual 0.2883835740030432
f1 bound norm direct/paired 1.9347619500481201 1.1224507619741237 selected paired
Attention correction quantiles [-0.24696836  0.01247994  0.07855246  0.14499562  0.29370707]
Weight-metric attention variance 1.5771137006639204
Within-metric min eigenvalue 0.006145712987945422
Head gain quantiles [0.88443762 0.97916223 1.00662446 1.11327391 1.6       ]
Head selected paired
Final bias [-0.08170375  0.07504865 -0.13763701 -0.0294627   0.0506097  -0.02617174
  0.036095    0.0101707   0.05214568  0.05090547]
Tensor count 12 parameter count 69434
All tensors finite True
Elapsed 4.671322584152222

[passes left 50 of 50; replies left 73 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 18: Astra

The paired blocks allow a further exact construction: their differences carry linear terms through ReLU. I’ll use those terms to align fixed-gate weight products with the source’s full spatial operator, recovering coefficients lost in the pointwise approximation without using behavioral targets.

```python
# WHY: Align composed weight-coefficient tensors using exact differences of paired ReLUs; no inputs, outputs, or activations are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, shutil, time
sys.path.insert(0,'/work')
from weight_metrics import patch_metric,direction_from_scale,choose_factor
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
dirs=np.load('/work/contrast_directions.npz'); ff=np.load('/work/front_factors_gram.npz')
bf=np.load('/work/bottleneck_factors.npz'); hs=np.load('/work/head_factors.npz')
sc=np.load('/work/final_scales.npz')
with open('/work/tail_metrics.pkl','rb') as f: metric4,metric6=pickle.load(f)
metric3=metric4.previous
old=np.load('/work/answer.npz')
shutil.copyfile('/work/answer.npz','/work/answer_before_alignment.npz')
start=time.time()
# Transpose composition of convolution COEFFICIENT tensors, not evaluation on an image.
def compose_coeff(B,w,groups=1):
    tasks,out,h,ww=B.shape
    _,ing,kh,kw=w.shape
    inc=ing*groups
    C=np.zeros((tasks,inc,h,ww))
    og=out//groups
    for ky in range(kh):
        dy=ky-kh//2
        oy0=max(0,-dy); oy1=min(h,h-dy)
        for kx in range(kw):
            dx=kx-kw//2
            ox0=max(0,-dx); ox1=min(ww,ww-dx)
            for g in range(groups):
                bs=B[:,g*og:(g+1)*og,oy0:oy1,ox0:ox1]
                coeff=w[g*og:(g+1)*og,:,ky,kx]
                C[:,g*ing:(g+1)*ing,oy0+dy:oy1+dy,ox0+dx:ox1+dx] += np.einsum('toyx,oi->tiyx',bs,coeff,optimize=True)
    return C
gate6=hs['gate6']
p5=np.clip(a['m5']/np.maximum(2*a['m5']-bf['source_beta5'],.02),.02,.98)
B=np.broadcast_to((z['fc1_w']*gate6[None,:])[:,:,None,None]/64,(128,128,8,8)).copy()
B=compose_coeff(B,z['conv6_w'])
B*=p5[None,:,None,None]
B=compose_coeff(B,z['conv5_w'])
B*=bf['gate4'][None,:,None,None]
B=B+compose_coeff(B,z['conv4_w'],groups=4)
Gsource=np.einsum('tihw,ir->trhw',B,ff['U3'],optimize=True).reshape(128,48,64)
# Reconstruct the uncompressed affine head used in the preceding design.
P=np.zeros((128,128,8))
for h in range(8):
    for k in range(7):
        if 0<=h-(k-3)<8:
            P[:,:,h]+=z['conv6_w'][:,:,k,0]/8
Hbar=np.einsum('ao,o,oir,ic->acr',z['fc1_w'],gate6,P,bf['U5'],optimize=True).reshape(128,128)
Cbar=hs['Cbar']; betaH=hs['betaH']
sourceHcov=z['fc1_w']@hs['covmean6']@z['fc1_w'].T
sourceHscale=np.sqrt(np.maximum(np.diag(sourceHcov),1e-12))
current=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',Hbar,Cbar,Hbar,optimize=True),1e-12))
Hbar*=np.clip(sourceHscale/current,.75,1.6)[:,None]
H=np.repeat(Hbar.reshape(128,16,8,1)/8,8,axis=3).reshape(128,16,64)
cw4=old['c4_w'][:,:,0,0]
beta4=bf['beta5']; m4=bf['m5']
p4=np.clip(m4/np.maximum(2*m4-beta4,.02),.02,.98)
J4=p4[:,None]*cw4
Gcurrent=np.einsum('tcp,ci->tip',H,J4,optimize=True)
E=(Gsource-Gcurrent).reshape(128,-1)
positions=np.array([(y,x) for y in range(8) for x in range(8)],int)
C3=patch_metric(metric3,positions,positions)
C3=(C3+C3.T)/2
K=cw4[:8]
assert np.max(np.abs(cw4[8:]+K))<1e-10
Cxz=np.einsum('cpdq,ad->cpaq',C3.reshape(48,64,48,64),K,optimize=True).reshape(3072,512)
Czz=np.einsum('ac,cpbq->apbq',K,Cxz.reshape(48,64,8,64),optimize=True).reshape(512,512)
ridge=.01*np.trace(Czz)/512
correction=np.linalg.solve(Czz+ridge*np.eye(512),(E@Cxz).T).T.reshape(128,8,64)
H[:,:8]+=correction; H[:,8:]-=correction
Gcorrected=np.einsum('tcp,ci->tip',H,J4,optimize=True)
def tensor_norm(T,C):
    X=T.reshape(T.shape[0],-1)
    return np.sqrt(max(0,float(np.sum((X@C)*X))))
print('Head fixed-gate coefficient error, before/after',
      tensor_norm(Gsource-Gcurrent,C3)/tensor_norm(Gsource,C3),
      tensor_norm(Gsource-Gcorrected,C3)/tensor_norm(Gsource,C3))
# Compress the now spatially nonuniform head.
C4=patch_metric(metric4,positions,positions); C4=(C4+C4.T)/2
reg=.002*np.trace(C4)/1024
L=np.linalg.cholesky(C4+reg*np.eye(1024))
Hflat=H.reshape(128,1024)
A=np.c_[Hflat@L,betaH]
Uh,Vh,kind=choose_factor(A,48,dirs['F'],'f1 aligned')
newH=np.linalg.solve(L.T,Vh[:,:-1].T).T
newbeta=Vh[:,-1]
newscale=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',newH,C4,newH,optimize=True),1e-12))
mnew=direction_from_scale(newscale,newbeta)
msource=direction_from_scale(sourceHscale,betaH)
F=dirs['F']
f2=F@Uh
s=z['subset'].astype(int)
b2=z['fc2_b'][s].copy(); b2-=b2.mean()
b2+=F@(msource-Uh@mnew)
# Align final class coefficient products through exact head-pair differences.
if kind=='paired':
    assert np.max(np.abs(newH[:24]+newH[24:]))<1e-9
    pnew=np.clip(mnew/np.maximum(2*mnew-newbeta,.02),.02,.98)
    psrc=np.clip(msource/np.maximum(2*msource-betaH,.02),.02,.98)
    headG=np.einsum('tcp,ci->tip',newH.reshape(48,16,64),J4,optimize=True).reshape(48,3072)
    targetClass=(F*psrc[None,:])@Gsource.reshape(128,3072)
    oldClass=(f2*pnew[None,:])@headG
    latent=headG[:24]
    gram=latent@C3@latent.T
    regc=.02*np.trace(gram)/24
    dc=np.linalg.solve(gram+regc*np.eye(24),((targetClass-oldClass)@C3@latent.T).T).T
    f2[:,:24]+=dc; f2[:,24:]-=dc
    b2-=dc@newbeta[:24]
    newClass=(f2*pnew[None,:])@headG
    print('Class fixed-gate coefficient error, before/after',
          tensor_norm(targetClass-oldClass,C3)/tensor_norm(targetClass,C3),
          tensor_norm(targetClass-newClass,C3)/tensor_norm(targetClass,C3))
answer={k:np.asarray(old[k],dtype=np.float64) for k in old.files}
answer['f1_w']=newH
answer['f1_b']=newbeta-newH@np.repeat(bf['m5'],64)
answer['f2_w']=f2
answer['f2_b']=b2
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez('/work/alignment_summary.npz',head_kind=np.array(kind),newbeta=newbeta,
         correction_norm=np.linalg.norm(correction),final_bias=b2)
open('/work/head_design.txt','w').write(kind+' with coefficient alignment')
print('Final bias',b2)
print('All finite',all(np.isfinite(v).all() for v in answer.values()),'elapsed',time.time()-start)
'''
open('/work/align_head_coefficients.py','w').write(script)
exec(script)
```

> **Reviewer note on this step (code): allowed.** Aligns composed coefficient tensors of the two networks; no inputs or outputs are involved.

**Test harness** (ran the program)

~~~~text
Head fixed-gate coefficient error, before/after 0.4487383419111587 0.173835868175362
f1 aligned direct weighted relative error 0.1613483015604662 ordinary relative error 0.25417897896414393 row cosine quantiles [0.70053184 0.94160393 0.96492822 0.98469914 0.99796625] decoder nonzeros per row [1]
f1 aligned paired initial paired relative bound 0.16345405657442644 linear residual 0.018432900975078877 absolute-part residual 0.2810617860018294
f1 aligned paired refined paired relative bound 0.15851288161821953 linear residual 0.008969352150153839 absolute-part residual 0.2810917531249256
f1 aligned bound norm direct/paired 1.7858121108463514 1.0475825055621801 selected paired
Class fixed-gate coefficient error, before/after 0.2023271068843149 0.193056189063676
Final bias [-0.17221598 -0.02127448 -0.18091995 -0.04957152  0.05285821 -0.0109138
  0.12265266  0.08864386  0.0718359   0.09890511]
All finite True elapsed 13.090810298919678

[passes left 50 of 50; replies left 72 of 90; tool time used 42 s of 3600 s]
~~~~

### Step 19: Astra

The spatial alignment reduced the head’s fixed-gate coefficient error from 0.449 to 0.174. I’ll make one final bounded correction to the complete input-space coefficient products, regularized by the head weight norm and constrained to preserve the chosen centering directions.

```python
# WHY: Apply a bounded, regularized alignment of full input-space weight products through paired-head differences; no network is evaluated.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, shutil, time
from scipy.signal import fftconvolve
sys.path.insert(0,'/work')
from weight_metrics import patch_metric,direction_from_scale
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
im=np.load('/work/input_metric.npz'); ff=np.load('/work/front_factors_gram.npz')
bf=np.load('/work/bottleneck_factors.npz'); hs=np.load('/work/head_factors.npz')
ans0=np.load('/work/answer.npz')
ans={k:ans0[k].copy() for k in ans0.files}
shutil.copyfile('/work/answer.npz','/work/answer_before_global_alignment.npz')
with open('/work/tail_metrics.pkl','rb') as f: metric4,_=pickle.load(f)
start=time.time()
def transpose_coeff(B,w,shape,stride=1,dilation=1,groups=1):
    tasks,out,ho,wo=B.shape; hi,wi=shape
    _,ing,kh,kw=w.shape; og=out//groups
    C=np.zeros((tasks,ing*groups,hi,wi))
    for ky in range(kh):
        dy=(ky-kh//2)*dilation
        sy=max(0,(-dy+stride-1)//stride)
        ey=min(ho,(hi-1-dy)//stride+1)
        if ey<=sy: continue
        for kx in range(kw):
            dx=(kx-kw//2)*dilation
            sx=max(0,(-dx+stride-1)//stride)
            ex=min(wo,(wi-1-dx)//stride+1)
            if ex<=sx: continue
            for g in range(groups):
                block=np.einsum('toyx,oi->tiyx',
                    B[:,g*og:(g+1)*og,sy:ey,sx:ex],
                    w[g*og:(g+1)*og,:,ky,kx],optimize=True)
                C[:,g*ing:(g+1)*ing,sy*stride+dy:(ey-1)*stride+dy+1:stride,
                  sx*stride+dx:(ex-1)*stride+dx+1:stride]+=block
    return C
def fixed_gate(m,b):
    return np.clip(m/np.maximum(2*m-b,.02),.02,.98)
s=z['subset'].astype(int)
F=z['fc2_w'][s].copy(); F-=F.mean(0)
phead=fixed_gate(hs['mHsource'],hs['betaH'])
coef=(F*phead[None,:])@z['fc1_w']
B=np.broadcast_to((coef*hs['gate6'][None,:])[:,:,None,None]/64,(10,128,8,8)).copy()
B=transpose_coeff(B,z['conv6_w'],(8,8))
B*=fixed_gate(a['m5'],bf['source_beta5'])[None,:,None,None]
B=transpose_coeff(B,z['conv5_w'],(8,8))
B*=bf['gate4'][None,:,None,None]
B=B+transpose_coeff(B,z['conv4_w'],(8,8),groups=4)
bp3=z['conv3_b']+a['k3']@a['m2']+a['m3']
B*=fixed_gate(a['m3'],bp3)[None,:,None,None]
B=np.repeat(np.repeat(B,2,axis=2),2,axis=3)/4
B=transpose_coeff(B,z['conv3_w'],(16,16),dilation=2)
bp2=z['conv2_b']+a['k2']@a['m1']
B*=fixed_gate(a['m2'],bp2)[None,:,None,None]
B=transpose_coeff(B,z['conv2_w'],(32,32),stride=2)
bp1=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
B*=fixed_gate(a['m1'],bp1)[None,:,None,None]
source_coeff=transpose_coeff(B,z['conv1_w'],(64,64),stride=2)
# The first 24 head units have exact negative partners.
assert np.max(np.abs(ans['f1_w'][:24]+ans['f1_w'][24:]))<1e-9
B=ans['f1_w'][:24].reshape(24,16,8,8)
B=B*fixed_gate(bf['m5'],bf['beta5'])[None,:,None,None]
B=transpose_coeff(B,ans['c4_w'],(8,8))
B*=fixed_gate(ff['m3'],ff['beta3'])[None,:,None,None]
B=transpose_coeff(B,ans['c3_w'],(16,16),stride=2)
B*=fixed_gate(ff['m2'],ff['beta2'])[None,:,None,None]
B=transpose_coeff(B,ans['c2_w'],(32,32),stride=2)
B*=fixed_gate(ff['m1'],ff['beta1'])[None,:,None,None]
latent_coeff=transpose_coeff(B,ans['c1_w'],(64,64),stride=2)
positions=np.array([(y,x) for y in range(8) for x in range(8)])
C4=patch_metric(metric4,positions,positions)
newbeta=ans['f1_b']+ans['f1_w']@np.repeat(bf['m5'],64)
headscale=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',ans['f1_w'],C4,ans['f1_w'],optimize=True),1e-12))
headmean=direction_from_scale(headscale,newbeta)
ph=fixed_gate(headmean,newbeta)
effective=ans['f2_w'][:,:24]*ph[None,:24]-ans['f2_w'][:,24:]*ph[None,24:]
current_coeff=np.einsum('ta,aijk->tijk',effective,latent_coeff,optimize=True)
error=source_coeff-current_coeff
# Apply the stationary input weight metric to coefficient tensors by FFT convolution.
u=[np.array([1,1,1])/np.sqrt(3),np.array([1,-1,0])/np.sqrt(2),np.array([1,1,-2])/np.sqrt(6)]
spec=[]
for ci,lens in [(0,[0,.5,1.,2.,4.,8.,32.]),(1,[0,2.,32.]),(2,[0,2.,32.])]:
    for ell in lens: spec.append((ci,ell))
yy,xx=np.mgrid[-63:64,-63:64]; r2=yy*yy+xx*xx
def metric_apply(coeff):
    result=np.zeros_like(coeff)
    for amp,(ci,ell) in zip(im['coefficients'],spec):
        if amp<1e-12: continue
        plane=np.einsum('tcij,c->tij',coeff,u[ci])
        if ell==0:
            filtered=plane
        else:
            kernel=np.exp(-r2/(2*ell*ell))[None,:,:]
            filtered=fftconvolve(plane,kernel,mode='same',axes=(1,2))
        result+=amp*filtered[:,None,:,:]*u[ci][None,:,None,None]
    return result
CL=metric_apply(latent_coeff).reshape(24,-1)
Lf=latent_coeff.reshape(24,-1)
gram=Lf@CL.T
rhs=error.reshape(10,-1)@CL.T
# Regularize by total head-feature weight variance, not merely its input-linear part.
headgram=ans['f1_w'][:24]@C4@ans['f1_w'][:24].T
ridge=1e-5*np.trace(headgram)/24
delta=np.linalg.solve(gram+.25*headgram+ridge*np.eye(24),rhs.T).T
limit=.20*np.linalg.norm(ans['f2_w'])/np.sqrt(2)
dn=np.linalg.norm(delta)
if dn>limit: delta*=limit/dn
before=float(np.sum(error*metric_apply(error)))
remaining=error-np.einsum('ta,aijk->tijk',delta,latent_coeff,optimize=True)
after=float(np.sum(remaining*metric_apply(remaining)))
source_energy=float(np.sum(source_coeff*metric_apply(source_coeff)))
ans['f2_w'][:,:24]+=delta
ans['f2_w'][:,24:]-=delta
ans['f2_b']-=delta@newbeta[:24]
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez('/work/global_alignment_summary.npz',delta=delta,before=before,after=after,
         source_energy=source_energy,latent_gram=gram,head_gram=headgram)
print('Global coefficient relative error before/after',np.sqrt(before/source_energy),np.sqrt(after/source_energy))
print('Relative output-weight change',np.sqrt(2)*np.linalg.norm(delta)/np.linalg.norm(ans0['f2_w']))
print('Input-linear / total head metric traces',np.trace(gram),np.trace(headgram))
print('Final tensor norms',[(k,float(np.linalg.norm(v))) for k,v in ans.items()])
print('Elapsed',time.time()-start)
'''
open('/work/align_global_coefficients.py','w').write(script)
exec(script)
```

> **Reviewer note on this step (code): allowed.** Transpose-composes weight coefficient tensors with weight-derived fixed gates; no concrete input.

**Test harness** (ran the program)

~~~~text
Global coefficient relative error before/after 0.8565517425016173 0.8222895455419532

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 142, in <module>
    exec(script)
  File "<string>", line 117, in <module>
  File "/usr/local/lib/python3.12/site-packages/numpy/lib/_npyio_impl.py", line 246, in __getitem__
    magic = bytes.read(len(format.MAGIC_PREFIX))
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/zipfile/__init__.py", line 1008, in read
    data = self._read1(n)
           ^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/zipfile/__init__.py", line 1098, in _read1
    self._update_crc(data)
  File "/usr/local/lib/python3.12/zipfile/__init__.py", line 1026, in _update_crc
    raise BadZipFile("Bad CRC-32 for file %r" % self.name)
zipfile.BadZipFile: Bad CRC-32 for file 'f2_w.npy'

[exit code 1]
[passes left 50 of 50; replies left 71 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 20: Astra

The file was written, but the diagnostic then failed by reading an old archive handle after overwriting it. I’ll reopen the saved file, verify its tensors, and bound intermediate magnitudes over the full stated input range.

```python
# WHY: Validate the saved artifact after reopening it and perform an input-domain magnitude bound, not a network evaluation.
import numpy as np, os
z=np.load('/work/answer.npz')
old=np.load('/work/answer_before_global_alignment.npz')
expected={
'c1_w':(16,3,3,3),'c1_b':(16,),
'c2_w':(32,16,3,3),'c2_b':(32,),
'c3_w':(48,32,3,3),'c3_b':(48,),
'c4_w':(16,48,1,1),'c4_b':(16,),
'f1_w':(48,1024),'f1_b':(48,),
'f2_w':(10,48),'f2_b':(10,)}
assert set(z.files)==set(expected)
for k,shape in expected.items():
    v=z[k]
    assert v.shape==shape and v.dtype==np.float64 and np.isfinite(v).all()
    print(k,v.shape,'norm',float(np.linalg.norm(v)),'max abs',float(np.max(np.abs(v))))
print('Parameter count',sum(z[k].size for k in z.files))
print('Relative final output-weight correction',
      np.linalg.norm(z['f2_w']-old['f2_w'])/np.linalg.norm(old['f2_w']))
g=np.load('/work/global_alignment_summary.npz')
print('Weight-metric traces',np.trace(g['latent_gram']),np.trace(g['head_gram']))
bound=np.full(3,100.,dtype=np.float64)
for layer in range(1,5):
    w=z[f'c{layer}_w']; b=z[f'c{layer}_b']
    bound=np.abs(w).sum((2,3))@bound+np.abs(b)
    print('Domain absolute bound c'+str(layer),float(bound.max()))
bound=np.abs(z['f1_w'])@np.repeat(bound,64)+np.abs(z['f1_b'])
print('Domain absolute bound f1',float(bound.max()))
bound=np.abs(z['f2_w'])@bound+np.abs(z['f2_b'])
print('Domain absolute bound logits',float(bound.max()))
assert bound.max()<np.finfo(np.float32).max/1e6
for layer,n in [('c3',24),('c4',8),('f1',24)]:
    print(layer,'pair weight residual',np.max(np.abs(z[layer+'_w'][:n]+z[layer+'_w'][n:])),
          'pair bias residual',np.max(np.abs(z[layer+'_b'][:n]+z[layer+'_b'][n:])))
print('Artifact size',os.path.getsize('/work/answer.npz'))
```

> **Reviewer note on this step (code): allowed.** Magnitude bound over the whole input domain, not a specific input.

**Test harness** (ran the program)

~~~~text
c1_w (16, 3, 3, 3) norm 8.81789027106362 max abs 1.5259527002291138
c1_b (16,) norm 1.076948944087468 max abs 0.5690769364368797
c2_w (32, 16, 3, 3) norm 7.365448056514788 max abs 0.737414628884594
c2_b (32,) norm 5.536787501222791 max abs 2.7162989197478873
c3_w (48, 32, 3, 3) norm 7.188929441686312 max abs 0.39508134400261247
c3_b (48,) norm 8.391749105876151 max abs 2.3746538173176077
c4_w (16, 48, 1, 1) norm 10.18644425297541 max abs 1.5655723420128143
c4_b (16,) norm 3.9101474330579933 max abs 1.6216213976182816
f1_w (48, 1024) norm 2.4679594555198983 max abs 0.08169214380992697
f1_b (48,) norm 6.0415780360535685 max abs 1.6012228175373786
f2_w (10, 48) norm 13.033941363888191 max abs 2.101389817581824
f2_b (10,) norm 0.40291895222613827 max abs 0.21678678463215223
Parameter count 69434
Relative final output-weight correction 0.19999999999999998
Weight-metric traces 1.934492310588344 4.691363457699819
Domain absolute bound c1 1547.8292379810864
Domain absolute bound c2 11556.795281122095
Domain absolute bound c3 129043.53840096225
Domain absolute bound c4 1469983.2257273388
Domain absolute bound f1 15449479.96968776
Domain absolute bound logits 240923310.8937883
c3 pair weight residual 0.0 pair bias residual 0.0
c4 pair weight residual 0.0 pair bias residual 0.0
f1 pair weight residual 0.0 pair bias residual 0.0
Artifact size 558374

[passes left 50 of 50; replies left 70 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 21: Astra

I’ll tighten the final correction’s limit: a parameter-norm bound can hide cancellation, so I’ll also cap the correction at 15% of the existing head coefficient norm under the same weight-derived metric.

```python
# WHY: Bound the final algebraic correction in a weight-operator norm, rather than only in parameter norm.
import numpy as np
old=np.load('/work/answer_before_global_alignment.npz')
g=np.load('/work/global_alignment_summary.npz')
al=np.load('/work/alignment_summary.npz')
ans={k:old[k].copy() for k in old.files}
delta=g['delta'].copy()
G=g['head_gram']; beta=al['newbeta'][:24]
gamma=np.sqrt(np.maximum(np.diag(G),1e-12))
c=1/np.sqrt(2*np.pi)
m=.5*(beta+np.sqrt(beta*beta+4*c*c*gamma*gamma))
p=np.clip(m/np.maximum(2*m-beta,.02),.02,.98)
effective=ans['f2_w'][:,:24]*p[None,:]-ans['f2_w'][:,24:]*(1-p[None,:])
baseline=np.sqrt(max(0,float(np.sum((effective@G)*effective))))
change=np.sqrt(max(0,float(np.sum((delta@G)*delta))))
scale=min(1.,.15*baseline/max(change,1e-15))
delta*=scale
ans['f2_w'][:,:24]+=delta
ans['f2_w'][:,24:]-=delta
ans['f2_b']-=delta@beta
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
print('Original operator-relative correction',change/baseline)
print('Retained correction fraction',scale)
print('Final operator-relative correction',scale*change/baseline)
bound=np.full(3,100.)
for i in range(1,5):
    bound=np.abs(ans[f'c{i}_w']).sum((2,3))@bound+np.abs(ans[f'c{i}_b'])
bound=np.abs(ans['f1_w'])@np.repeat(bound,64)+np.abs(ans['f1_b'])
bound=np.abs(ans['f2_w'])@bound+np.abs(ans['f2_b'])
print('Updated domain magnitude bound',bound.max())
assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in ans.values())
assert sum(v.size for v in ans.values())==69434
```

> **Reviewer note on this step (code): allowed.** Rescales a correction using weight-derived norms.

**Test harness** (ran the program)

~~~~text
Original operator-relative correction 0.015461806180076698
Retained correction fraction 1.0
Final operator-relative correction 0.015461806180076698
Updated domain magnitude bound 240923310.8937883

[passes left 50 of 50; replies left 69 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 22: Astra

The saved file has 69,434 finite float64 values in the required shapes. Domain-wide magnitude bounds are well below float32 overflow. I’ll now run the required format check; photograph agreement remains untested.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 68 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 23: Astra

- **c1/c2:** compressed rectified color/edge and texture filters.
- **c3:** 24 polarity pairs approximating dilation and pooling.
- **c4:** 8 polarity pairs approximating residual/conv5 features.
- **f1:** 24 polarity pairs computing spatially aggregated head features.
- **f2:** ten subset-class logits.

Weight alignment reduced fixed-gate coefficient error from 0.449 to 0.174. Tensor and magnitude checks passed; CHECK confirmed valid format. No networks or photographs were tested; agreement remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
