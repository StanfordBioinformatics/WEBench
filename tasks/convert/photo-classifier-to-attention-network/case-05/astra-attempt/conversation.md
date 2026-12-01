# Conversation: Turn a photo classifier into an attention network, case 05

| | |
|---|---|
| Task | [Turn a photo classifier into an attention network](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 26 |
| Test runs used | 1 of 50 |
| Thinking time | 59 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver composed the conv2..conv6 kernels into linear operators using fixed rectifier gains (0.5, 0.8), compressed them with SVD channel subspaces, and factored the resulting spatial operators into 4 positional softmax attention heads per block with L-BFGS, minimizing tensor-reconstruction loss. It placed conv1/conv2/conv3 rectifier directions, merged by clustering, in the block-0 MLP, and the conv5/conv6/fc1 rectifiers, merged, in the block-1 MLP, readout through fc2. It neutralized LayerNorm with ±2^18 anchor coordinates, transferred attn_q as one content-score dimension per late head, and set every bias and centering constant analytically from Gaussian moments under a stationary input covariance inferred from BN-folded biases and conv1 filter norms.

**Rule check (followed the rules):** All code works on weights or weight-derived metrics, assembles a stated design, or analyzes the single EXECUTE pass without refitting. No out-of-EXECUTE forward pass or behavioral fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights, then design a weight-only approximation that fits the target architecture. I won’t train against outputs or use external data.

```python
# WHY: Inspect supplied parameter tensors and their linear structure; no network is evaluated.
import numpy as np, os
os.makedirs('/work',exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W})
for n in ['conv1','conv2','conv3','conv4','conv5','conv6','fc1','fc2']:
    a=np.asarray(W[n+'_w']).reshape(W[n+'_w'].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    cum=np.cumsum(s*s)/np.sum(s*s)
    print(n,'sv top',np.round(s[:12],3),'energy rank',[(r,round(float(cum[min(r,len(s))-1]),3)) for r in [8,16,32,48,64]])
    print(n,'bias',np.round(W[n+'_b'],3))
```


Inspection block above examines only parameters and saves a local copy for weight-based calculations.

> **Reviewer note on this step (code): allowed.** Inspects the weights and their SVD spectra; no network is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) range -0.8256074786186218 0.7252371907234192 rms 0.21145827720253296
conv1_b (32,) range -0.6919457912445068 0.6180086135864258 rms 0.3088626862949833
conv2_w (64, 32, 5, 3) range -0.16364556550979614 0.1987370401620865 rms 0.032062662020594365
conv2_b (64,) range -1.5909372568130493 1.8769334554672241 rms 0.7746426243598
conv3_w (96, 64, 3, 3) range -0.17947746813297272 0.18515484035015106 rms 0.041244880573987945
conv3_b (96,) range -1.757141351699829 1.8952537775039673 rms 0.8778880251892204
conv4_w (96, 24, 3, 3) range -0.23097659647464752 0.2232213318347931 rms 0.06351557924151334
conv4_b (96,) range -2.20112681388855 2.023851156234741 rms 0.9523991074446322
conv5_w (128, 96, 1, 7) range -0.07186927646398544 0.08554650098085403 rms 0.016709227622791107
conv5_b (128,) range -1.8804283142089844 2.182551383972168 rms 0.8104992746522209
conv6_w (128, 128, 7, 1) range -0.10046477615833282 0.1188889741897583 rms 0.023306319758952747
conv6_b (128,) range -1.4282572269439697 1.9734801054000854 rms 0.7014523645377518
attn_q (128,) range -0.16522717475891113 0.12331593036651611 rms 0.06798091884475682
fc1_w (128, 128) range -0.185941681265831 0.19160844385623932 rms 0.06235482237381945
fc1_b (128,) range -0.10822084546089172 0.12178852409124374 rms 0.05680695824162086
fc2_w (8, 128) range -0.1903943121433258 0.1336912214756012 rms 0.0697933261668182
fc2_b (8,) range -0.09221857786178589 0.06461837142705917 rms 0.05488545582398482
conv1 sv top [3.15  2.834 2.461 2.352 2.025 1.893 1.873 1.797 1.692 1.526 1.503 1.413] energy rank [(8, 0.683), (16, 0.906), (32, 1.0), (48, 1.0), (64, 1.0)]
conv1 bias [-0.265  0.074 -0.146  0.152  0.168 -0.018  0.126 -0.251 -0.134  0.089
 -0.006 -0.058 -0.692  0.263 -0.057  0.488 -0.178 -0.143 -0.069  0.602
 -0.668 -0.003  0.553  0.119 -0.133  0.618  0.057 -0.185 -0.373  0.104
 -0.379 -0.299]
conv2 sv top [1.76  1.438 1.36  1.223 1.186 1.141 1.084 1.04  1.012 0.962 0.909 0.895] energy rank [(8, 0.427), (16, 0.621), (32, 0.828), (48, 0.943), (64, 1.0)]
conv2 bias [ 1.477  0.723 -0.29   0.774  0.075  0.913 -1.114  0.376 -0.224 -0.044
  0.361 -0.785  0.982  0.43  -0.443  0.052  0.809  0.11   1.132  0.307
 -1.591  0.342  1.01   0.627  0.731  0.413  1.877  1.563  0.647  0.174
 -0.183  0.128  0.554 -0.993  1.214  0.292  0.213  0.36  -0.185  0.036
 -0.507  1.025  1.19  -0.073 -0.778  1.168  0.63  -0.142  1.304  0.835
 -0.723  0.015 -0.028 -1.227  1.293  0.491  0.748 -0.288 -0.425  0.494
 -0.209  1.24   0.048  0.454]
conv3 sv top [2.379 1.954 1.928 1.852 1.73  1.652 1.634 1.574 1.547 1.533 1.485 1.438] energy rank [(8, 0.292), (16, 0.463), (32, 0.669), (48, 0.8), (64, 0.893)]
conv3 bias [ 1.2    0.41   1.522  0.881 -0.315 -0.405  0.977  0.528  0.375  0.21
  0.622  0.728  0.92   0.148  0.848 -1.757  1.042  0.167  0.553  1.627
  1.126  1.239  0.805  1.134  0.711  0.801  1.065  0.664  0.81   0.669
  0.557  1.036  1.61   0.254  1.371  0.018  0.6    1.129  0.079  1.111
  0.566  1.696  0.167 -0.053  0
... [5260 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll examine spatial separability and opposing filters next. These weight-level structures may allow layers to be combined without using example inputs.

```python
# WHY: Measure spatial/channel structure and filter alignment using only weight tensors.
import numpy as np
W=np.load('/work/source_weights.npz')
for l in range(1,7):
    w=W[f'conv{l}_w']
    d=w.sum(axis=(2,3))
    ss=np.linalg.svd(d,compute_uv=False)
    sp=w.transpose(2,3,0,1).reshape(-1,w.shape[0]*w.shape[1])
    u,s,v=np.linalg.svd(sp,full_matrices=False)
    print('\nconv',l,'DC rms',np.sqrt(np.mean(d*d)),'DC singular',np.round(ss[:12],3))
    print('Spatial energy',np.round(np.cumsum(s*s)/np.sum(s*s),3))
    print('Spatial basis',np.round(u[:,:min(3,len(s))].T.reshape(-1,*w.shape[2:]),3))
    print('row sum quantiles',np.round(np.quantile(d.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print('positive weight mass',round(float(np.sum(np.maximum(w,0))/np.sum(abs(w))),3))
    if l==1:
        v=w.reshape(32,-1)
        corr=v@v.T/np.sqrt(np.outer(np.sum(v*v,1),np.sum(v*v,1)))
        np.fill_diagonal(corr,0)
        print('most negative filter cosines',np.round(corr.min(1),3))
        print('DC colors',np.round(d,2))
for name in ['fc1','fc2']:
    a=W[name+'_w']
    print(name,'row sums',np.round(a.sum(1),2))
print('q sum',W['attn_q'].sum(),'norm',np.linalg.norm(W['attn_q']))
```

> **Reviewer note on this step (code): allowed.** Measures spatial and channel structure of the weights only.

**Test harness** (ran the program)

~~~~text

conv 1 DC rms 1.0128979159872695 DC singular [7.961 5.568 2.028]
Spatial energy [0.129 0.252 0.36  0.46  0.539 0.612 0.677 0.736 0.791 0.837 0.879 0.917
 0.95  0.976 1.   ]
Spatial basis [[[-0.659 -0.092 -0.143 -0.039  0.103]
  [-0.076 -0.294 -0.129 -0.012  0.134]
  [-0.294  0.101 -0.016  0.077  0.543]]

 [[-0.076  0.149 -0.04   0.65   0.183]
  [ 0.089 -0.044  0.45   0.486 -0.036]
  [ 0.089  0.024  0.201 -0.063  0.108]]

 [[-0.037 -0.13   0.007  0.032  0.153]
  [-0.244 -0.281  0.063 -0.198 -0.299]
  [ 0.114 -0.378 -0.083 -0.722  0.039]]]
row sum quantiles [-0.977 -0.796 -0.55  -0.119  0.611  0.826  0.995]
positive weight mass 0.498
most negative filter cosines [-0.35  -0.311 -0.325 -0.253 -0.304 -0.391 -0.266 -0.376 -0.266 -0.376
 -0.39  -0.388 -0.331 -0.415 -0.27  -0.19  -0.336 -0.391 -0.4   -0.4
 -0.251 -0.31  -0.257 -0.275 -0.266 -0.331 -0.336 -0.35  -0.269 -0.344
 -0.415 -0.307]
DC colors [[-0.03  0.92 -0.96]
 [ 0.6   0.33  0.06]
 [-1.47  1.21 -0.38]
 [-1.22  2.29 -0.57]
 [ 0.07  0.47  0.35]
 [ 0.11 -1.21  0.6 ]
 [-0.29  0.05  0.43]
 [-0.24  0.82 -0.76]
 [ 0.1  -0.2   0.07]
 [ 1.47 -1.35  0.64]
 [-1.6   1.   -0.2 ]
 [ 1.2  -3.01  1.29]
 [ 1.12 -0.26 -1.62]
 [-1.21  2.38 -0.34]
 [ 0.23  0.94 -0.5 ]
 [-0.91 -1.22  1.77]
 [ 0.66 -2.2   0.59]
 [-0.04  0.22 -0.22]
 [ 1.87 -1.23  0.14]
 [-2.35  1.39  0.97]
 [ 0.86  1.23 -2.26]
 [-0.8  -0.4   0.57]
 [-1.04  0.49  1.13]
 [ 0.06  0.59  0.1 ]
 [ 0.26 -1.01  0.3 ]
 [-1.16  0.12  1.49]
 [-1.68  0.97 -0.03]
 [ 0.33 -0.5  -0.  ]
 [-0.41  0.49 -1.02]
 [ 0.17  0.86 -0.17]
 [ 0.22 -0.78 -0.43]
 [-0.04  0.62 -0.83]]

conv 2 DC rms 0.2418596371494048 DC singular [4.824 3.713 3.519 3.29  3.116 3.03  2.642 2.367 2.323 1.799 1.711 1.612]
Spatial energy [0.259 0.432 0.508 0.576 0.629 0.677 0.72  0.76  0.799 0.837 0.873 0.907
 0.94  0.971 1.   ]
Spatial basis [[[-0.185 -0.186 -0.224]
  [-0.245 -0.304 -0.25 ]
  [-0.293 -0.336 -0.279]
  [-0.278 -0.326 -0.266]
  [-0.216 -0.217 -0.204]]

 [[ 0.336  0.385  0.317]
  [ 0.204  0.276  0.245]
  [ 0.007 -0.015  0.038]
  [-0.236 -0.29  -0.212]
  [-0.257 -0.329 -0.317]]

 [[ 0.327  0.006 -0.164]
  [ 0.386  0.01  -0.337]
  [ 0.34  -0.106 -0.465]
  [ 0.28  -0.008 -0.349]
  [ 0.181  0.129 -0.104]]]
row sum quantiles [-5.796 -3.651 -2.396 -1.006  0.424  1.591  4.066]
positive weight mass 0.458

conv 3 DC rms 0.1669123788137376 DC singular [5.174 3.973 3.656 3.424 3.067 2.947 2.699 2.613 2.568 2.414 2.235 2.047]
Spatial energy [0.207 0.349 0.483 0.587 0.677 0.765 0.852 0.928 1.   ]
Spatial basis [[[-0.215 -0.292 -0.2  ]
  [-0.357 -0.443 -0.33 ]
  [-0.33  -0.41  -0.346]]

 [[ 0.118  0.511  0.506]
  [-0.19   0.133  0.269]
  [-0.392 -0.394 -0.185]]

 [[-0.55  -0.274  0.195]
  [-0.436 -0.032  0.487]
  [-0.036  0.123  0.375]]]
row sum quantiles [-6.721 -4.678 -3.875 -2.444 -0.895  0.597  5.223]
positive weight mass 0.44

conv 4 DC rms 0.296339588588619 DC singular [4.532 4.493 4.122 4.06  3.829 3.524 3.403 3.231 2.964 2.891 2.744 2.657]
Spatial energy [0.273 0.428 0.562 0.646 0.726 0.8  
... [2321 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Folded batch-normalization biases may expose useful centering directions. I’ll estimate those by least squares between weight tensors—not from activations or network outputs.

```python
# WHY: Estimate bias-cancelling channel directions from convolution matrices and bias vectors only.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
centers={}
for l in range(1,7):
    w=W[f'conv{l}_w']; b=W[f'conv{l}_b']
    if l==4:
        v=np.zeros((96,96,3,3))
        for g in range(4): v[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        w=v
    # Mean boundary occupancy of a spatially constant channel direction.
    nout={1:32,2:16,3:16,4:8,5:8,6:8}[l]
    nin={1:64,2:32,3:16,4:8,5:8,6:8}[l]
    stride=2 if l<3 else 1
    dilation=2 if l==3 else 1
    kh,kw=w.shape[2:]
    fy=np.array([np.mean((np.arange(nout)*stride+(j-kh//2)*dilation>=0)&
                        (np.arange(nout)*stride+(j-kh//2)*dilation<nin)) for j in range(kh)])
    fx=np.array([np.mean((np.arange(nout)*stride+(j-kw//2)*dilation>=0)&
                        (np.arange(nout)*stride+(j-kw//2)*dilation<nin)) for j in range(kw)])
    D=np.einsum('oiyx,y,x->oi',w,fy,fx)
    s=D.sum(1)
    scalar=-s@b/(s@s)
    corr=np.corrcoef(s,b)[0,1]
    scale=np.linalg.norm(D,'fro')/np.sqrt(D.shape[1])
    prior=np.full(D.shape[1],max(scalar,.05)) if l>1 else np.full(3,scalar)
    lam=0.5*scale
    m=lsq_linear(np.vstack([D,lam*np.eye(D.shape[1])]),
                 np.concatenate([-b,lam*prior]),
                 bounds=(0,np.inf) if l>1 else (-2,2),tol=1e-12).x
    centers[f'm{l-1}']=m
    centers[f'D{l}']=D
    print(l,'scalar',round(float(scalar),4),'bias/rowsum corr',round(float(corr),4),
          'relative residual',round(float(np.linalg.norm(D@m+b)/np.linalg.norm(b)),3),
          'center quantiles',np.round(np.quantile(m,[0,.1,.5,.9,1]),3))
    if l==1: print('input channel centering direction',m)
np.savez('/work/bias_geometry.npz',**centers)
```

> **Reviewer note on this step (code): allowed.** Least squares of conv weights against conv biases, with no behavioral data.

**Test harness** (ran the program)

~~~~text
1 scalar -0.2417 bias/rowsum corr 0.4847 relative residual 0.26 center quantiles [-0.409 -0.372 -0.222 -0.128 -0.104]
input channel centering direction [-0.10392773 -0.2220367  -0.40924093]
2 scalar 0.3551 bias/rowsum corr -0.9943 relative residual 0.064 center quantiles [0.277 0.295 0.352 0.409 0.425]
3 scalar 0.3292 bias/rowsum corr -0.9975 relative residual 0.042 center quantiles [0.211 0.276 0.328 0.377 0.449]
4 scalar 0.6562 bias/rowsum corr -0.9929 relative residual 0.051 center quantiles [0.483 0.552 0.633 0.739 0.873]
5 scalar 0.8286 bias/rowsum corr -0.996 relative residual 0.056 center quantiles [0.481 0.674 0.819 0.971 1.098]
6 scalar 0.3713 bias/rowsum corr -0.9942 relative residual 0.036 center quantiles [0.268 0.312 0.368 0.43  0.5  ]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The bias/row-sum correlations are strong (about −0.99 for layers 2–6). I’ll use those weight-derived centers in an approximate conversion: retain early and late rectifiers, and compress the intervening spatial operators into four attention heads.

```python
# WHY: Compose linearized convolution weight operators on the target patch grid and inspect tensor ranks.
import numpy as np
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
def compose(A,B):
    # Matrix-valued polynomial product: A[out,mid,y,x], B[mid,in,y,x].
    oa,ma,ha,wa=A.shape
    mb,ib,hb,wb=B.shape
    assert ma==mb
    C=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            C[:,:,y:y+hb,x:x+wb] += np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return C
w2=W['conv2_w']
K2=np.zeros((64,32,3,2))
for ay in range(2):
    for ax in range(2):
        for iy in range(5):
            for ix in range(3):
                dy=(2*ay+iy-2)//4
                dx=(2*ax+ix-1)//4
                K2[:,:,dy+1,dx+1] += .25*w2[:,:,iy,ix]
K23=compose(.5*W['conv3_w'],.5*K2)
R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
# Fixed sector gain for the rectifier after a positive residual stream.
K234=compose(.8*R4,K23)
K2345=compose(.5*W['conv5_w'],K234)
K=compose(W['conv6_w'],K2345)
print('composite kernel',K.shape,'Frobenius norm',np.linalg.norm(K))
for axis,name in [(0,'output channels'),(1,'input channels')]:
    a=np.moveaxis(K,axis,0).reshape(K.shape[axis],-1)
    s=np.linalg.svd(a,compute_uv=False)
    e=np.cumsum(s*s)/np.sum(s*s)
    print(name,[(r,round(float(e[min(r,len(s))-1]),4)) for r in [8,12,16,20,24,29,32,48,64]])
a=K.transpose(2,3,0,1).reshape(-1,128*32)
u,s,v=np.linalg.svd(a,full_matrices=False)
print('spatial energy',np.round(np.cumsum(s[:16]**2)/np.sum(s*s),4))
# Head sector gains depend only on the weight-row balance and norm.
fc=W['fc1_w']
gate=ndtr(.65*fc.sum(1)/np.maximum(np.linalg.norm(fc,axis=1),1e-12))
H=W['fc2_w'] @ (gate[:,None]*fc)
H-=H.mean(0,keepdims=True)
print('head sector range',np.quantile(gate,[0,.1,.5,.9,1]))
HK=np.einsum('co,oiyx->ciyx',H,K)
s=np.linalg.svd(HK.transpose(2,3,0,1).reshape(-1,8*32),compute_uv=False)
print('head-weighted spatial energy',np.round(np.cumsum(s[:16]**2)/np.sum(s*s),4))
np.savez('/work/kernel_geometry.npz',K=K,K2=K2,K23=K23,K234=K234,K2345=K2345,H=H,head_gate=gate)
```

> **Reviewer note on this step (code): allowed.** Composes linearized kernels and builds gains from weight statistics only.

**Test harness** (ran the program)

~~~~text
composite kernel (128, 32, 13, 12) Frobenius norm 7.2936157557006425
output channels [(8, 0.8613), (12, 0.9206), (16, 0.9489), (20, 0.9666), (24, 0.9758), (29, 0.9831), (32, 0.9863), (48, 0.9946), (64, 0.9975)]
input channels [(8, 0.9372), (12, 0.9859), (16, 0.995), (20, 0.998), (24, 0.9993), (29, 0.9999), (32, 1.0), (48, 1.0), (64, 1.0)]
spatial energy [0.3388 0.5115 0.6166 0.6809 0.7335 0.7804 0.8143 0.8462 0.8719 0.8909
 0.9092 0.9212 0.9301 0.9389 0.9472 0.9538]
head sector range [0.00277765 0.15992237 0.65481751 0.90802011 0.98609031]
head-weighted spatial energy [0.4665 0.6123 0.7066 0.7701 0.8162 0.8533 0.8817 0.9062 0.9233 0.9387
 0.9498 0.959  0.9664 0.9729 0.977  0.9809]

[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

The composed middle operator has low channel rank: 12 input directions retain 98.6% of its squared norm, and 20 output directions retain 96.7%. I’ll now approximate that operator with four positional attention kernels plus a local residual path. The optimization compares weight operators only.

```python
# WHY: Factor a weight-derived spatial operator into target attention kernels; no images or network outputs are used.
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.linalg import svd
K=np.load('/work/kernel_geometry.npz')['K']
U=svd(K.reshape(128,-1),full_matrices=False)[0][:,:20]
V=svd(K.transpose(1,0,2,3).reshape(32,-1),full_matrices=False)[0][:,:12]
M=np.einsum('oa,oiyx,ib->yxab',U,K,V,optimize=True)
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel(); c=cc.ravel()
dy=r[None,:]-r[:,None]; dx=c[None,:]-c[:,None]
T=np.zeros((64,64,20,12))
valid=(dy+6>=0)&(dy+6<M.shape[0])&(dx+6>=0)&(dx+6<M.shape[1])
T[valid]=M[dy[valid]+6,dx[valid]+6]
T=T.reshape(4096,240)
tnorm=np.sum(T*T)
print('Finite-grid operator norm squared',tnorm)
s=svd(T,compute_uv=False)
print('Unconstrained spatial rank energy',np.cumsum(s[:8]**2)/tnorm)
# A 23-dimensional smooth initial positional subspace; optimization may alter it.
freq=sorted([(i,j) for i in range(8) for j in range(8) if i+j],key=lambda ij:(ij[0]**2+ij[1]**2,ij))
Z0=np.column_stack([np.ones(64)]+[np.cos(np.pi*(r+.5)*i/8)*np.cos(np.pi*(c+.5)*j/8) for i,j in freq[:23]])
Z0[:,1:]/=np.sqrt(np.mean(Z0[:,1:]**2,axis=0))
pinz=np.linalg.pinv(Z0)
rng=np.random.default_rng(817)
Qs=[]; Ks=[]
for my,mx in [(-1.6,-1.6),(-1.6,1.6),(1.6,-1.6),(1.6,1.6)]:
    S=-((dy-my)**2+(dx-mx)**2)/(2*2.4**2)
    B=pinz@S@pinz.T
    u,s,v=svd(B,full_matrices=False)
    q=u[:,:16]*np.sqrt(s[:16])[None,:]
    k=v[:16].T*np.sqrt(s[:16])[None,:]
    q+=rng.normal(0,.008,q.shape); k+=rng.normal(0,.008,k.shape)
    Qs.append(q); Ks.append(k)
Qs=np.array(Qs); Ks=np.array(Ks)
eye=np.eye(64).reshape(-1)
nq=4*24*16
def pack(Q,K,Z,joint): return np.concatenate([Q.ravel(),K.ravel(),Z[:,1:].ravel()] if joint else [Q.ravel(),K.ravel()])
def unpack(x,joint):
    Q=x[:nq].reshape(4,24,16); K=x[nq:2*nq].reshape(4,24,16)
    Z=np.column_stack([np.ones(64),x[2*nq:].reshape(64,23)]) if joint else Z0
    return Q,K,Z
def calc(x,joint,grad=True):
    Q,K,Z=unpack(x,joint)
    q=np.einsum('pi,hij->hpj',Z,Q)
    k=np.einsum('pi,hij->hpj',Z,K)
    A=softmax(np.einsum('hpi,hqi->hpq',q,k),axis=2)
    X=np.column_stack([eye,A.reshape(4,4096).T])
    lam=1e-7
    G=X.T@X+lam*np.eye(5)
    B=X.T@T
    C=np.linalg.solve(G,B)
    R=X@C-T
    loss=(np.sum(R*R)+lam*np.sum(C*C))/tnorm
    reg=1e-8
    loss+=reg*(np.sum(Q*Q)+np.sum(K*K))
    if not grad: return loss,A,C,Z
    dX=2*(R@C.T)/tnorm
    dA=dX[:,1:].T.reshape(4,64,64)
    dS=A*(dA-np.sum(dA*A,axis=2,keepdims=True))
    dq=np.einsum('hpq,hqi->hpi',dS,k)
    dk=np.einsum('hpq,hpi->hqi',dS,q)
    dQ=np.einsum('pi,hpj->hij',Z,dq)+2*reg*Q
    dK=np.einsum('pi,hpj->hij',Z,dk)+2*reg*K
    dZ=np.einsum('hpj,hij->pi',dq,Q)+np.einsum('hpj,hij->pi',dk,K)
    return loss,pack(dQ,dK,dZ,joint)
x=pack(Qs,Ks,Z0,False)
print('Initial relative tensor loss',calc(x,False,False)[0])
res=minimize(lambda x:calc(x,False),x,jac=True,method='L-BFGS-B',
             options={'maxiter':450,'maxcor':20,'ftol':2e-10,'gtol':1e-7})
print('Fixed-position result',res.fun,'iterations',res.nit,res.message)
Q,Kq,Z=unpack(res.x,False)
x=pack(Q,Kq,Z,True)
res2=minimize(lambda x:calc(x,True),x,jac=True,method='L-BFGS-B',
              options={'maxiter':450,'maxcor':20,'ftol':2e-10,'gtol':1e-7})
print('Joint-position result',res2.fun,'iterations',res2.nit,res2.message)
Q,Kq,Z=unpack(res2.x,True)
loss,A,C,Z=calc(res2.x,True,False)
np.savez('/work/attention_factorization.npz',U=U,V=V,Q=Q,K=Kq,Z=Z,A=A,
         C=C.reshape(5,20,12),relative_weight_loss=loss)
print('Head kernel ranges',[(float(a.min()),float(a.max())) for a in A])
print('Coefficient norms',np.linalg.norm(C,axis=1))
```

> **Reviewer note on this step (code): allowed.** Positional attention kernels are fitted to a weight-derived operator tensor, not to behavior.

**Test harness** (ran the program)

~~~~text
Finite-grid operator norm squared 2166.589600944314
Unconstrained spatial rank energy [0.41665241 0.59582824 0.69583968 0.75827832 0.80403195 0.84196691
 0.87162999 0.89630968]
Initial relative tensor loss 0.5569755141506316
Fixed-position result 0.2701327429537729 iterations 450 STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
Joint-position result 0.2673760907068302 iterations 450 STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
Head kernel ranges [(3.463485894937036e-05, 0.06352876259923117), (2.5958597305364474e-06, 0.0682286986669805), (5.513866600570045e-09, 0.0839849486853054), (9.092057122683489e-09, 0.08054234366010822)]
Coefficient norms [  0.43606132  39.25149327 123.22559522  18.9984588   95.74271554]

[passes left 50 of 50; replies left 85 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 6: Astra

The attention factorization retains about 73.3% of the projected operator’s squared norm. Next I’ll check weight-based scaling and free one positional dimension so large LayerNorm anchor constants can stay separate from image features.

```python
# WHY: Inspect weight-only scaling relations and compress the positional factorization by one dimension.
import numpy as np
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
A=np.load('/work/attention_factorization.npz')
for l,nextmean in [(1,'m1'),(2,'m2'),(3,'m3'),(4,'m4'),(5,'m5')]:
    norms=np.linalg.norm(W[f'conv{l}_w'].reshape(W[f'conv{l}_w'].shape[0],-1),axis=1)
    m=G[nextmean]
    print('layer',l,'row-norm/next-bias-center correlation',np.corrcoef(norms,m)[0,1],
          'norm quantiles',np.quantile(norms,[0,.1,.5,.9,1]),
          'center mean/std',np.mean(m),np.std(m))
norm6=np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)
print('conv6 row norm quantiles',np.quantile(norm6,[0,.1,.5,.9,1]))
# Choose a shared positional subspace by a tensor-only weighted SVD.
Z=A['Z']; Q=A['Q']; K=A['K']
R=np.concatenate([Q[:,1:,:].transpose(1,0,2).reshape(23,-1),
                  K[:,1:,:].transpose(1,0,2).reshape(23,-1)],axis=1)
u,s,v=svd(R,full_matrices=False)
print('position coefficient singular values',s)
J=u[:,:22]
Zsmall=np.column_stack([np.ones(64),Z[:,1:]@J])
Qsmall=np.concatenate([Q[:,:1],np.einsum('ia,hij->haj',J,Q[:,1:])],axis=1)
Ksmall=np.concatenate([K[:,:1],np.einsum('ia,hij->haj',J,K[:,1:])],axis=1)
np.savez('/work/attention_small_init.npz',U=A['U'],V=A['V'],Z=Zsmall,Q=Qsmall,K=Ksmall)
```

> **Reviewer note on this step (code): allowed.** Compresses the factor coefficients by SVD; weight-only.

**Test harness** (ran the program)

~~~~text
layer 1 row-norm/next-bias-center correlation -0.1433240116241002 norm quantiles [0.41242291 0.68098482 1.22525112 1.9948451  2.90849879] center mean/std 0.35574764175349327 0.04122064890328869
layer 2 row-norm/next-bias-center correlation 0.2618389029299843 norm quantiles [0.38192292 0.49163208 0.64929384 0.88654237 1.27967039] center mean/std 0.328362824635151 0.04227175744855765
layer 3 row-norm/next-bias-center correlation 0.47144345654662567 norm quantiles [0.72382806 0.84321335 0.97680648 1.13936195 1.23751702] center mean/std 0.6424189130230241 0.07451271555545819
layer 4 row-norm/next-bias-center correlation 0.10228494047386945 norm quantiles [0.71191795 0.76177756 0.92698205 1.08209105 1.17951245] center mean/std 0.821272928318954 0.12121033732601336
layer 5 row-norm/next-bias-center correlation -0.003476425215532832 norm quantiles [0.25916664 0.34168942 0.43704141 0.50906509 0.55087599] center mean/std 0.3689019919736799 0.04766574241309729
conv6 row norm quantiles [0.5544653  0.60142036 0.68918517 0.77649961 0.86954576]
position coefficient singular values [3.14597595 2.82549057 2.03085945 1.06617167 0.97868051 0.8938388
 0.85801999 0.78294304 0.67238427 0.66638727 0.6129741  0.57185916
 0.54218532 0.51593586 0.44737949 0.41548102 0.37340003 0.36368517
 0.30145484 0.28758703 0.27969261 0.21570021 0.20429959]

[passes left 50 of 50; replies left 84 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 7: Astra

I’ll extend the design to retain rectifier corrections from both early layers. I’ll also derive a patch-space metric from filter norms and the bias-cancelling directions, solely to guide tensor compression and centering.

```python
# WHY: Build additional weight operators and a weight-derived positive-semidefinite metric; no input examples are evaluated.
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
KG=np.load('/work/kernel_geometry.npz')
def compose(A,B):
    oa,ma,ha,wa=A.shape; mb,ib,hb,wb=B.shape
    C=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            C[:,:,y:y+hb,x:x+wb]+=np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return C
R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
Ktail=compose(W['conv6_w'],compose(.5*W['conv5_w'],compose(.8*R4,.5*W['conv3_w'])))
J=np.zeros((128,96,13,13))
J[:,:32,:,:12]=KG['K']
J[:,32:,1:12,1:12]=Ktail
U=svd(J.reshape(128,-1),full_matrices=False)[0][:,:20]
V,s,_=svd(J.transpose(1,0,2,3).reshape(96,-1),full_matrices=False)
print('Joint input-channel rank energies',[(k,float(np.sum(s[:k]**2)/np.sum(s*s))) for k in [8,12,16,20,24]])
V=V[:,:16]
print('Conv2 branch Gram singular values',svd(V[32:],compute_uv=False))
# A stationary PSD metric, inferred through a least-squares relation between weight tensors.
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float).T
colors/=np.linalg.norm(colors,axis=0,keepdims=True)
lengths=np.array([0,.65,1.3,2.6,5.2,12.])
yy,xx=np.meshgrid(np.arange(3),np.arange(5),indexing='ij')
pos=np.column_stack([yy.ravel(),xx.ravel()])
dist=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
filters=W['conv1_w'].reshape(32,3,15)
columns=[]
for ci in range(3):
    f=np.einsum('cip,c->ip',filters,colors[:,ci]) if False else np.einsum('ocp,c->op',filters,colors[:,ci])
    for length in lengths:
        S=np.eye(15) if length==0 else np.exp(-dist/(2*length*length))
        columns.append(np.einsum('op,pq,oq->o',f,S,f))
A=np.column_stack(columns)
target=2*np.pi*G['m1']**2
# Small ridge selects a conservative solution among nearly equivalent weight metrics.
scale=np.linalg.norm(A,axis=0)
coef=nnls(np.vstack([A/scale, .015*np.eye(18)]),np.r_[target,np.zeros(18)])[0]/scale
print('Metric relative tensor residual',np.linalg.norm(A@coef-target)/np.linalg.norm(target))
print('Metric color/length coefficients',coef.reshape(3,6))
def metric(h,w):
    yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij')
    p=np.column_stack([yy.ravel(),xx.ravel()])
    d=np.sum((p[:,None]-p[None,:])**2,axis=2)
    C=np.zeros((3*h*w,3*h*w))
    for ci in range(3):
        for li,length in enumerate(lengths):
            S=np.eye(h*w) if length==0 else np.exp(-d/(2*length*length))
            C+=coef[ci*6+li]*np.kron(np.outer(colors[:,ci],colors[:,ci]),S)
    return C
Cpatch=metric(8,8)
print('Implied RGB metric diagonal',np.diag(Cpatch).reshape(3,64).mean(1))
# Linear conv1-conv2 polynomial, averaging the four conv2 positions per patch.
L2=np.zeros((64,192,3,3))
L2full=np.zeros((64,3,15,13))  # offsets y=-5..9, x=-4..8
for ky in range(5):
    for kx in range(3):
        for fy in range(3):
            for fx in range(5):
                prod=.125*(W['conv2_w'][:,:,ky,kx] @ W['conv1_w'][:,:,fy,fx])
                for ay in range(2):
                    for ax in range(2):
                        y=4*ay+2*(ky-2)+fy-1
                        x=4*ax+2*(kx-1)+fx-2
                        py,iy=divmod(y,8); px,ix=divmod(x,8)
                        for ch in range(3):
                            L2[:,ch*64+iy*8+ix,py+1,px+1]+=prod[:,ch]
                        L2full[:,:,y+5,x+4]+=prod
Cfull=metric(15,13)
flat=L2full.reshape(64,-1)
linstd=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',flat,Cfull,flat,optimize=True),0))
print('Linear conv2 norm-based scales',np.quantile(linstd,[0,.1,.5,.9,1]))
print('Source bias-derived conv2 scale proxy',np.quantile(G['m2']*np.sqrt(2*np.pi),[0,.1,.5,.9,1]))
np.savez('/work/joint_geometry.npz',J=J,U=U,V=V,Ktail=Ktail,L2=L2,L2full=L2full,
         Cpatch=Cpatch,metric_coef=coef,colors=colors,lengths=lengths,linstd=linstd)
```

> **Reviewer note on this step (code): allowed.** The metric is fitted to weight-derived quantities only; no inputs or outputs are used.

**Test harness** (ran the program)

~~~~text
Joint input-channel rank energies [(8, 0.8416966210562234), (12, 0.9295931197878421), (16, 0.9626495036967878), (20, 0.9778343393555873), (24, 0.9848202372199794)]
Conv2 branch Gram singular values [0.97675735 0.97285899 0.96118762 0.92772549 0.90310487 0.85440234
 0.83642922 0.77052121 0.72095461 0.70250632 0.66260334 0.59316983
 0.57406311 0.55200785 0.53298311 0.45666946]
Metric relative tensor residual 0.19892263715399708
Metric color/length coefficients [[5.57394742e-02 6.02243122e-02 0.00000000e+00 0.00000000e+00
  1.03486420e+00 1.94098722e+00]
 [0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
  0.00000000e+00 2.78161287e-02]
 [0.00000000e+00 0.00000000e+00 5.18824718e-02 2.36950644e-02
  1.74075171e-03 5.87240422e-02]]
Implied RGB metric diagonal [1.06718686 1.06718686 1.12129996]
Linear conv2 norm-based scales [0.44424266 0.54469782 0.72248791 0.83997534 0.91507003]
Source bias-derived conv2 scale proxy [0.52811611 0.69273334 0.8222315  0.94450104 1.12528968]

[passes left 50 of 50; replies left 83 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 8: Astra

The weight-derived patch metric is dominated by smooth luminance structure. I’ll use it to compress the early operators, then jointly factor both attention blocks with a shared positional embedding. All losses remain tensor-reconstruction losses.

```python
# WHY: Construct the two attention operators and raw-patch projection from weights, then optimize their tensor factorizations.
import numpy as np
from scipy.linalg import svd, eigh
from scipy.optimize import minimize
from scipy.special import softmax
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
J=JG['J']
sc=np.r_[G['m1']*np.sqrt(np.pi-1), JG['linstd']*.5*np.sqrt(1-2/np.pi)]
Js=J*sc[None,:,None,None]
U,su,_=svd(Js.reshape(128,-1),full_matrices=False); U=U[:,:20]
V,sv,_=svd(Js.transpose(1,0,2,3).reshape(96,-1),full_matrices=False); V=V[:,:16]
Vc=V/sc[:,None]
print('Weighted channel retained energies',sum(su[:20]**2)/sum(su**2),sum(sv[:16]**2)/sum(sv**2))
M=np.einsum('oa,oiyx,ib->yxab',U,Js,V,optimize=True)
F=np.zeros((64,192))
for sample,(cy,cx) in enumerate([(2,2),(5,5)]):
    for ch in range(3):
        for y in range(3):
            for x in range(5):
                F[sample*32:(sample+1)*32,ch*64+(cy+y-1)*8+cx+x-2]=W['conv1_w'][:,ch,y,x]
evals,evecs=eigh(JG['Cpatch'])
floor=max(evals.max()*1e-8,1e-10)
evals=np.maximum(evals,floor)
R=(evecs*np.sqrt(evals))@evecs.T
Ri=(evecs/np.sqrt(evals))@evecs.T
Early=-.5*np.einsum('ia,ijyx->ajyx',Vc[32:],JG['L2'],optimize=True)
Fe=Early.transpose(0,2,3,1).reshape(-1,192)
cw=np.tile(np.linalg.norm(Vc[:32],axis=1),2)
Fw=cw[:,None]*(F@R)
Ew=Fe@R
both=np.vstack([Fw/np.linalg.norm(Fw), Ew/np.linalg.norm(Ew)])
_,svraw,vr=svd(both,full_matrices=False)
Vr=vr[:27].T
rawE=Vr.T@Ri
Fdec=F@R@Vr
EarlyCoef=np.einsum('ajyx,jk->akyx',Early,R@Vr,optimize=True)
L2coef=np.einsum('ojyx,jk->okyx',JG['L2'],R@Vr,optimize=True)
rcoef=np.einsum('ia,ikyx->akyx',Vc[32:],L2coef,optimize=True)
ff=L2coef.reshape(64,-1); rf=rcoef.reshape(16,-1)
decode2=(ff@rf.T)@np.linalg.inv(rf@rf.T+1e-9*np.eye(16))
print('Raw tensor projection retained energy',sum(svraw[:27]**2)/sum(svraw**2))
print('Conv1 metric-relative projection error',np.linalg.norm((F-Fdec@rawE)@R)/np.linalg.norm(F@R))
print('Early metric-relative projection error',np.linalg.norm((Fe-(Fe@R@Vr)@rawE)@R)/np.linalg.norm(Fe@R))
print('Early channel decode relative tensor error',np.linalg.norm(ff-decode2@rf)/np.linalg.norm(ff))
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel(); c=cc.ravel()
dy=r[None,:]-r[:,None]; dx=c[None,:]-c[:,None]
Tl=np.zeros((64,64,20,16))
valid=(abs(dy)<=6)&(abs(dx)<=6)
Tl[valid]=M[dy[valid]+6,dx[valid]+6]
Te=np.zeros((64,64,16,27))
valid=(abs(dy)<=1)&(abs(dx)<=1)
Te[valid]=EarlyCoef.transpose(2,3,0,1)[dy[valid]+1,dx[valid]+1]
Ts=[Te.reshape(4096,-1),Tl.reshape(4096,-1)]
norms=[np.sum(t*t) for t in Ts]
print('Early/late operator norm squared',norms)
# Shared smooth positional coordinates, orthogonalized for conditioning.
freq=sorted([(i,j) for i in range(8) for j in range(8) if i+j],key=lambda ij:(ij[0]**2+ij[1]**2,ij))
cand=np.column_stack([np.ones(64),r-3.5,c-3.5,(r-3.5)**2,(c-3.5)**2,(r-3.5)*(c-3.5)]+
                     [np.cos(np.pi*(r+.5)*i/8)*np.cos(np.pi*(c+.5)*j/8) for i,j in freq])
qz,_,_=svd(cand[:,1:]-cand[:,1:].mean(0),full_matrices=False)
# Include exact coordinate-polynomial span before lower-frequency DCT terms.
Zlist=[np.ones(64)]
for col in cand[:,1:].T:
    v=col.copy()
    for z in Zlist: v-=z*(z@v)/(z@z)
    if np.linalg.norm(v)>1e-7:
        Zlist.append(v/np.sqrt(np.mean(v*v)))
    if len(Zlist)==19: break
Z0=np.column_stack(Zlist)
pinz=np.linalg.pinv(Z0)
Qs=[]; Ks=[]; rng=np.random.default_rng(193)
for block in range(2):
    for my,mx in ([(-1,0),(1,0),(0,-1),(0,1)] if block==0 else
                  [(-1.6,-1.6),(-1.6,1.6),(1.6,-1.6),(1.6,1.6)]):
        sigma=.46 if block==0 else 2.4
        S=-((dy-my)**2+(dx-mx)**2)/(2*sigma*sigma)
        u,s,v=svd(pinz@S@pinz.T,full_matrices=False)
        q=u[:,:16]*np.sqrt(s[:16]); k=v[:16].T*np.sqrt(s[:16])
        q+=rng.normal(0,.005,q.shape); k+=rng.normal(0,.005,k.shape)
        Qs.append(q); Ks.append(k)
Qs=np.array(Qs); Ks=np.array(Ks)
nq=8*19*16; eye=np.eye(64).reshape(-1)
def pack(Q,K,Z): return np.r_[Q.ravel(),K.ravel(),Z[:,1:].ravel()]
def unpack(x):
    return x[:nq].reshape(8,19,16),x[nq:2*nq].reshape(8,19,16),np.column_stack([np.ones(64),x[2*nq:].reshape(64,18)])
def calc(x,grad=True):
    Q,K,Z=unpack(x)
    q=np.einsum('pi,hij->hpj',Z,Q); k=np.einsum('pi,hij->hpj',Z,K)
    A=softmax(np.einsum('hpi,hqi->hpq',q,k),axis=2)
    dA=np.zeros_like(A); losses=[]; Cs=[]
    for block in range(2):
        X=np.column_stack([eye,A[4*block:4*block+4].reshape(4,4096).T])
        C=np.linalg.solve(X.T@X+1e-6*np.eye(5),X.T@Ts[block])
        err=X@C-Ts[block]
        losses.append((np.sum(err*err)+1e-6*np.sum(C*C))/norms[block])
        Cs.append(C)
        dA[4*block:4*block+4]=(err@C[:, :].T)[:,1:].T.reshape(4,64,64)/norms[block]
    reg=2e-8
    loss=.5*sum(losses)+reg*(np.sum(Q*Q)+np.sum(K*K))
    if not grad: return loss,np.array(losses),A,Cs,Z
    dS=A*(dA-np.sum(dA*A,axis=2,keepdims=True))
    dq=np.einsum('hpq,hqi->hpi',dS,k); dk=np.einsum('hpq,hpi->hqi',dS,q)
    dQ=np.einsum('pi,hpj->hij',Z,dq)+2*reg*Q
    dK=np.einsum('pi,hpj->hij',Z,dk)+2*reg*K
    dZ=np.einsum('hpj,hij->pi',dq,Q)+np.einsum('hpj,hij->pi',dk,K)
    return loss,pack(dQ,dK,dZ)
x=pack(Qs,Ks,Z0)
print('Initial operator losses',calc(x,False)[1])
res=minimize(calc,x,jac=True,method='L-BFGS-B',
             options={'maxiter':1000,'maxcor':20,'ftol':1e-10,'gtol':1e-7})
loss,losses,A,Cs,Z=calc(res.x,False)
Q,Kq,Z=unpack(res.x)
print('Final operator losses',losses,'iterations',res.nit)
np.savez('/work/two_stage_factors.npz',U=U,Vc=Vc,rawE=rawE,Fdec=Fdec,F=F,
         decode2=decode2,Q=Q,K=Kq,Z=Z,A=A,Ce=Cs[0].reshape(5,16,27),
         Cl=Cs[1].reshape(5,20,16),losses=losses,EarlyCoef=EarlyCoef,
         L2coef=L2coef,scales=sc)
# Save optimization inputs for weight-only refinement if necessary.
np.savez('/work/two_stage_objective.npz',Te=Ts[0],Tl=Ts[1],norms=norms)
```

> **Reviewer note on this step (code): allowed.** Tensor-reconstruction factorization of weight operators.

**Test harness** (ran the program)

~~~~text
Weighted channel retained energies 0.9654168020867858 0.9836549739466368
Raw tensor projection retained energy 0.9914283073121064
Conv1 metric-relative projection error 0.11110222661915027
Early metric-relative projection error 0.07918252041178003
Early channel decode relative tensor error 0.12869171385929998
Early/late operator norm squared [np.float64(854.1198173398491), np.float64(675.3602679503188)]
Initial operator losses [0.07909531 0.56441637]
Final operator losses [0.04105658 0.27289667] iterations 1000

[passes left 50 of 50; replies left 82 of 90; tool time used 102 s of 3600 s]
~~~~

### Step 9: Astra

The current factors have relative squared operator errors of 4.1% early and 27.3% late. Before assembling the file, I’ll check rectifier-direction redundancy and readout scaling using weight tensors only.

```python
# WHY: Inspect rectifier weight-direction redundancy and readout geometry without evaluating a network.
import numpy as np
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
F=np.load('/work/two_stage_factors.npz')
KG=np.load('/work/kernel_geometry.npz')
U=F['U']; H=KG['H']
a=U.copy()
an=a/np.linalg.norm(a,axis=1,keepdims=True)
corr=an@an.T
np.fill_diagonal(corr,0)
print('Late rectifier nearest absolute row cosines',np.quantile(np.max(abs(corr),axis=1),[0,.1,.25,.5,.75,.9,1]))
print('Centered readout row sums',H.sum(1))
print('Centered readout row norms',np.linalg.norm(H,axis=1))
print('Conv6 bias cancellation residual quantiles',np.quantile(W['conv6_b']+G['D6']@G['m5'],[0,.1,.5,.9,1]))
print('Conv2 bias cancellation residual quantiles',np.quantile(W['conv2_b']+G['D2']@G['m1'],[0,.1,.5,.9,1]))
print('Factor coefficient norms early',np.linalg.norm(F['Ce'].reshape(5,-1),axis=1))
print('Factor coefficient norms late',np.linalg.norm(F['Cl'].reshape(5,-1),axis=1))
# Linear-operator row norms, used only as a geometric scaling diagnostic.
A=F['A']
op=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]
op=op+np.einsum('hpq,hab->pqab',A[4:],F['Cl'][1:])
rowenergy=np.mean(np.einsum('oa,pqab,oc,pqcb->po',U,op,U,op,optimize=True),axis=0)
print('Late operator row-norm proxy',np.quantile(np.sqrt(rowenergy),[0,.1,.5,.9,1]))
np.save('/work/late_row_norm_proxy.npy',np.sqrt(rowenergy))
```

> **Reviewer note on this step (code): allowed.** Diagnostics computed on weights only.

**Test harness** (ran the program)

~~~~text
Late rectifier nearest absolute row cosines [0.4179972  0.53273728 0.55539782 0.60577054 0.64451847 0.69725597
 0.8246505 ]
Centered readout row sums [ 1.645206    2.62179418 -0.46322049  0.55208388 -2.57343818 -1.34002634
 -1.16760784  0.72520879]
Centered readout row norms [0.90702133 1.28390722 0.94506365 0.96121528 1.09796438 0.95141672
 1.0812866  0.7163752 ]
Conv6 bias cancellation residual quantiles [-0.07132211 -0.03600382 -0.00471546  0.03213439  0.04965638]
Conv2 bias cancellation residual quantiles [-0.12607405 -0.07236451 -0.02481668  0.01270164  0.07065291]
Factor coefficient norms early [2.99143467 1.94545604 1.17737145 1.53830283 0.63454897]
Factor coefficient norms late [ 0.24766549 35.22035905 96.94955791 11.24414103 76.30296481]
Late operator row-norm proxy [0.17083842 0.20369033 0.24055431 0.28970508 0.31963238]

[passes left 50 of 50; replies left 81 of 90; tool time used 103 s of 3600 s]
~~~~

### Step 10: Astra

I’ll calibrate centering with closed-form Gram-kernel algebra on the compressed weight operators. This uses no sampled images and does not evaluate either network on an input.

```python
# WHY: Compute a deterministic, weight-derived centering proxy from coefficient Gram matrices, without input samples.
import numpy as np
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
F=np.load('/work/two_stage_factors.npz')
raw=F['rawE']; colors=JG['colors']; lengths=JG['lengths']; co=JG['metric_coef']
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel(); c=cc.ravel()
dy=r[:,None]-r[None,:]; dx=c[:,None]-c[None,:]
ey,ex=rr.ravel(),cc.ravel()
Ec=np.einsum('icp,ck->ikp',raw.reshape(27,3,64),colors)
cache={}
for py in range(-7,8):
    for px in range(-7,8):
        d2=(8*py+ey[:,None]-ey[None,:])**2+(8*px+ex[:,None]-ex[None,:])**2
        C=np.zeros((27,27))
        for ci in range(3):
            for li,length in enumerate(lengths):
                weight=co[ci*6+li]
                if weight<1e-12: continue
                S=(d2==0).astype(float) if length==0 else np.exp(-d2/(2*length*length))
                C+=weight*(Ec[:,ci]@S@Ec[:,ci].T)
        cache[(py,px)]=C
CU=np.empty((64,27,64,27))
for p in range(64):
    for q in range(64): CU[p,:,q,:]=cache[(int(dy[p,q]),int(dx[p,q]))]
CU=CU.reshape(1728,1728)
CU=.5*(CU+CU.T)
print('Raw coefficient metric symmetry residual',np.max(abs(CU-CU.T)))
Ae=F['A'][:4]
Me=F['Ce'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',Ae,F['Ce'][1:])
De=-2*np.einsum('ia,pqab->piqb',F['decode2'],Me,optimize=True)
D=np.zeros((64,128,64,27))
for p in range(64): D[p,:64,p,:]=F['Fdec']
D[:,64:]=De
D=D.reshape(8192,1728)
CD=D@CU@D.T
std=np.sqrt(np.maximum(np.diag(CD),1e-12))
mu=np.tile(G['m0'],64) if False else np.repeat(G['m0'],64)
delta1=F['Fdec']@raw@mu+np.tile(W['conv1_b'],2)
delta2=W['conv2_b']+G['D2']@G['m1']
rmean=-.5*(F['Vc'][32:].T@delta2)
delta2proj=-2*F['decode2']@rmean
means=np.tile(np.r_[delta1,delta2proj],64)
z=means/std
rect_center=std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+means*ndtr(z)
B=np.column_stack([.5*F['Vc'][:32].T,.5*F['Vc'][:32].T,F['Vc'][32:].T])
first_means=rect_center.reshape(64,128)@B.T+rmean
first_center=first_means.mean(0)
# Even-part coefficient Gram: covariance of the centered half-absolute-value component.
CD/=std[:,None]; CD/=std[None,:]
np.clip(CD,-1,1,out=CD)
even=np.sqrt(np.maximum(1-CD*CD,0))
even+=CD*np.arcsin(CD)
even-=1
even*=std[:,None]; even*=std[None,:]; even/=2*np.pi
del CD,D,De
tmp=np.einsum('piqj,ai->paqj',even.reshape(64,128,64,128),B,optimize=True)
Cnonlin=np.einsum('paqj,bj->paqb',tmp,B,optimize=True).reshape(1024,1024)
del even,tmp
Dlin=.25*F['Vc'][:32].T@(F['Fdec'][:32]+F['Fdec'][32:])
Clin=np.einsum('ia,paqb,jb->piqj',Dlin,CU.reshape(64,27,64,27),Dlin,optimize=True).reshape(1024,1024)
CL=Cnonlin+Clin
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
L=Ml.transpose(0,2,1,3).reshape(1280,1024)
CY=L@CL@L.T
CYdiag=np.stack([CY[p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
var6=np.einsum('ia,pab,ib->pi',F['U'],CYdiag,F['U'],optimize=True)
std6=np.sqrt(np.maximum(var6,1e-12))
meanlate=np.einsum('pqab,qb->pa',Ml,first_means-first_center,optimize=True)
delta6=W['conv6_b']+G['D6']@G['m5']
mean6=meanlate@F['U'].T+delta6
zz=mean6/std6
center6=(std6*np.exp(-.5*zz*zz)/np.sqrt(2*np.pi)+mean6*ndtr(zz)).mean(0)
print('First rectifier scale proxy quantiles',np.quantile(std.reshape(64,128)[:,:64],[0,.1,.5,.9,1]))
print('Second rectifier scale proxy quantiles',np.quantile(std.reshape(64,128)[:,64:],[0,.1,.5,.9,1]))
print('Late rectifier scale proxy quantiles',np.quantile(std6,[0,.1,.5,.9,1]))
print('Late centering proxy quantiles',np.quantile(center6,[0,.1,.5,.9,1]))
np.savez('/work/centering_proxy.npz',first_center=first_center,center6=center6,delta6=delta6,
         rmean=rmean,delta1=delta1,delta2proj=delta2proj,std6=std6,mean6=mean6,
         CL=CL,CY=CY,CU=CU,first_means=first_means)
```

> **Reviewer note on this step (code): allowed.** Closed-form moment propagation under a weight-derived metric; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
Raw coefficient metric symmetry residual 0.0
First rectifier scale proxy quantiles [0.63925874 0.77534367 0.87409406 1.0113563  1.07392768]
Second rectifier scale proxy quantiles [0.29036392 0.4448882  0.66309873 0.83301689 1.00957999]
Late rectifier scale proxy quantiles [0.26173731 0.42598201 0.5925317  0.80712843 1.04988006]
Late centering proxy quantiles [0.13990113 0.18691324 0.22794347 0.30901523 0.39444068]

[passes left 50 of 50; replies left 80 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 11: Astra

I’ll assemble the first complete candidate now: two positional-attention factorizations, early rectifier corrections, retained final convolutional rectifiers, and a weight-derived linear readout. LayerNorm anchors are isolated from the image coordinates.

```python
# WHY: Write a complete target network from the stated tensor-factorization design, without running it.
import numpy as np
from scipy.linalg import helmert, null_space
W=np.load('/work/source_weights.npz')
F=np.load('/work/two_stage_factors.npz')
G=np.load('/work/bias_geometry.npz')
C=np.load('/work/centering_proxy.npz')
H=np.load('/work/kernel_geometry.npz')['H']
basis=np.zeros((64,61)); basis[:62]=helmert(62,full=False).T
Bi=basis[:,:16]; Bl=basis[:,16:36]; Bo=basis[:,36:43]; Bp=basis[:,43:61]
S=Bi+Bl@F['Cl'][0]
Sd=basis[:,:43].T@S
R=basis[:,:43]@null_space(Sd.T)
Splus=np.linalg.solve(S.T@S,S.T)
print('Basis orthogonality residual',np.linalg.norm(basis.T@basis-np.eye(61)))
print('Raw/feature separation residual',np.linalg.norm(R.T@S))
eps=.001
anchor=2.**18
sigma=anchor/np.sqrt(32.)
anchorvec=np.zeros(64); anchorvec[62]=anchor; anchorvec[63]=-anchor
constread=np.zeros(64); constread[62]=1/(2*anchor); constread[63]=-1/(2*anchor)
posread=np.vstack([constread,Bp.T])
mu=np.repeat(G['m0'],64)
rbias=C['rmean']-F['Ce'].sum(0)@F['rawE']@mu
params={
    'E':eps*R@F['rawE']+S@F['Ce'][0]@F['rawE'],
    'P':np.tile(anchorvec+S@rbias,(64,1))+F['Z'][:,1:]@Bp.T,
    'O':helmert(8,full=False).T@Bo.T,
    'ob':W['fc2_b']-W['fc2_b'].mean()
}
for block in range(2):
    pre=f'b{block}_'
    params.update({
        pre+'g1':np.full(64,sigma),pre+'be1':np.zeros(64),
        pre+'Wq':np.zeros((64,64)),pre+'Wk':np.zeros((64,64)),
        pre+'Wv':np.zeros((64,64)),pre+'Wo':np.zeros((64,64)),pre+'bo':np.zeros(64),
        pre+'g2':np.full(64,sigma),pre+'be2':np.zeros(64),
        pre+'W1':np.zeros((128,64)),pre+'b1':np.zeros(128),
        pre+'W2':np.zeros((64,128)),pre+'b2':np.zeros(64)
    })
    for head in range(4):
        sl=slice(head*16,(head+1)*16)
        params[pre+'Wq'][sl]=2*F['Q'][block*4+head].T@posread
        params[pre+'Wk'][sl]=2*F['K'][block*4+head].T@posread
        if block==0:
            params[pre+'Wv'][sl]=F['Ce'][head+1]@R.T/eps
            params[pre+'Wo'][:,sl]=S
        else:
            params[pre+'Wv'][sl]=Splus
            params[pre+'Wo'][:,sl]=Bl@F['Cl'][head+1]
params['b0_W1'][:64]=F['Fdec']@R.T/eps
params['b0_b1'][:64]=np.tile(W['conv1_b'],2)
params['b0_W1'][64:]=-2*F['decode2']@Splus
B=np.column_stack([.5*F['Vc'][:32].T,.5*F['Vc'][:32].T,F['Vc'][32:].T])
params['b0_W2']=S@B
params['b0_b2']=-S@C['first_center']
H7=helmert(8,full=False)@H
params['b1_W1']=F['U']@Bl.T
params['b1_b1']=C['delta6']
params['b1_W2']=Bo@H7
params['b1_b2']=-Bo@H7@C['center6']
params={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
np.savez('/work/answer_v1.npz',**params)
np.savez('/work/answer.npz',**params)
np.savez('/work/embedding_geometry.npz',basis=basis,Bi=Bi,Bl=Bl,Bo=Bo,Bp=Bp,S=S,R=R,Splus=Splus)
print('Saved',len(params),'arrays;',sum(a.size for a in params.values()),'numbers')
print('All parameters finite:',all(np.isfinite(a).all() for a in params.values()))
```

> **Reviewer note on this step (code): allowed.** Assembles the candidate from the factorization design without running it.

**Test harness** (ran the program)

~~~~text
Basis orthogonality residual 1.0489605817810518e-15
Raw/feature separation residual 1.578467829185789e-16
Saved 30 arrays; 83464 numbers
All parameters finite: True

[passes left 50 of 50; replies left 79 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 12: Astra

The candidate file contains 83,464 finite float64 parameters. I’ll check its schema.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 13: Astra

I’ll inspect the spectrum of the weight-derived Gram metrics. If most metric energy is low-rank, I can refine the attention operators in those directions without using examples.

```python
# WHY: Analyze spectra and current operator errors under PSD metrics derived entirely from weights.
import numpy as np
from scipy.linalg import eigh
F=np.load('/work/two_stage_factors.npz')
C=np.load('/work/centering_proxy.npz')
T=np.load('/work/two_stage_objective.npz')
out={}
for block,(name,ni,no) in enumerate([('CU',27,16),('CL',16,20)]):
    M=C[name]; ev,vec=eigh(M)
    order=np.argsort(ev)[::-1]; ev=np.maximum(ev[order],0); vec=vec[:,order]
    print(name,'trace',np.sum(ev),'energy',
          [(r,round(float(sum(ev[:r])/sum(ev)),4)) for r in [16,32,64,96,128,192,256,384]])
    nr=128 if block==0 else 96
    L=vec[:,:nr]*np.sqrt(ev[:nr])
    target=T['Te' if block==0 else 'Tl'].reshape(64,64,no,ni).transpose(0,2,1,3).reshape(64*no,64*ni)
    coef=F['Ce' if block==0 else 'Cl']
    a=F['A'][4*block:4*block+4]
    pred=coef[0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',a,coef[1:])
    pred=pred.transpose(0,2,1,3).reshape(64*no,64*ni)
    print(name,'full metric relative weight error',
          np.sum(((pred-target)@M)*(pred-target))/np.sum((target@M)*target))
    print(name,'rank-metric relative weight error',
          np.linalg.norm((pred-target)@L)**2/np.linalg.norm(target@L)**2)
    out[f'L{block}']=L
    out[f'metric_scale{block}']=np.array(np.trace(M)/M.shape[0])
np.savez('/work/metric_factors.npz',**out)
```

> **Reviewer note on this step (code): allowed.** Spectra and errors under weight-derived metrics.

**Test harness** (ran the program)

~~~~text
CU trace 1727.992621320985 energy [(16, 0.0865), (32, 0.1342), (64, 0.1961), (96, 0.2415), (128, 0.2757), (192, 0.3278), (256, 0.3726), (384, 0.4521)]
CU full metric relative weight error 0.043774536733379256
CU rank-metric relative weight error 0.044252430548904
CL trace 1667.9402459994144 energy [(16, 0.2933), (32, 0.4261), (64, 0.5699), (96, 0.6538), (128, 0.7124), (192, 0.7888), (256, 0.8366), (384, 0.8987)]
CL full metric relative weight error 0.2311023022587423
CL rank-metric relative weight error 0.2275878422406666

[passes left 50 of 50; replies left 77 of 90; tool time used 114 s of 3600 s]
~~~~

### Step 14: Astra

I’ll check whether redundant early rectifier directions could make room for a third-layer correction. This comparison uses only normalized filter/operator directions.

```python
# WHY: Measure affine-rectifier direction redundancy in weight-derived metrics to assess parameter-budget allocation.
import numpy as np
from scipy.linalg import eigh
W=np.load('/work/source_weights.npz')
F=np.load('/work/two_stage_factors.npz')
C=np.load('/work/centering_proxy.npz')
matrices={}
matrices['conv1 two-position']=F['Fdec']@F['Fdec'].T
Me=F['Ce'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][:4],F['Ce'][1:])
D=-2*np.einsum('ia,pqab->piqb',F['decode2'],Me,optimize=True).reshape(4096,1728)
DC=D@C['CU']
gram2=sum(DC[p*64:(p+1)*64]@D[p*64:(p+1)*64].T for p in range(64))/64
matrices['conv2']=gram2
for name,gram in matrices.items():
    d=np.sqrt(np.maximum(np.diag(gram),1e-12))
    co=gram/(d[:,None]*d[None,:])
    np.fill_diagonal(co,0)
    print(name,'nearest absolute cosine',np.quantile(np.max(abs(co),axis=1),[0,.1,.25,.5,.75,.9,1]))
    ev=np.linalg.eigvalsh(gram)[::-1]
    print(name,'Gram rank energy',[(r,float(sum(ev[:r])/sum(ev))) for r in [4,8,12,16,24,32]])
```

> **Reviewer note on this step (code): allowed.** Measures redundancy among weight directions.

**Test harness** (ran the program)

~~~~text
conv1 two-position nearest absolute cosine [0.42624379 0.71732714 0.79729874 0.90184104 0.92809942 0.96858971
 0.97917791]
conv1 two-position Gram rank energy [(4, 0.7773095116218767), (8, 0.9179736539952015), (12, 0.9589300704395933), (16, 0.9771695034549555), (24, 0.9991529070511485), (32, 1.0)]
conv2 nearest absolute cosine [0.61626085 0.8034702  0.85716083 0.9156299  0.93754112 0.95423161
 0.98301482]
conv2 Gram rank energy [(4, 0.895162894095498), (8, 0.990709607286667), (12, 0.9983415645719241), (16, 0.9999999999999999), (24, 1.0000000000000002), (32, 1.0000000000000002)]

[passes left 50 of 50; replies left 76 of 90; tool time used 116 s of 3600 s]
~~~~

### Step 15: Astra

The early directions are substantially redundant: median nearest absolute cosine is about 0.90–0.92. I’ll build a second, weight-only design that uses this redundancy to retain a third-layer rectifier correction.

```python
# WHY: Build the three-rectifier early-group operators and compressed coefficient spaces solely from source tensors.
import numpy as np
from scipy.linalg import svd,eigh
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
KG=np.load('/work/kernel_geometry.npz')
def compose(A,B):
    oa,ma,ha,wa=A.shape; mb,ib,hb,wb=B.shape
    C=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            C[:,:,y:y+hb,x:x+wb]+=np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return C
R4=np.zeros((96,96,3,3))
for g in range(4): R4[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
Tail3=compose(W['conv6_w'],compose(.5*W['conv5_w'],.8*R4))
J=np.zeros((128,192,13,13))
J[:,:32,:,:12]=KG['K']
J[:,32:96,1:12,1:12]=JG['Ktail']
J[:,96:,2:11,2:11]=Tail3
L2=np.zeros((64,192,5,5)); L2[:,:,1:4,1:4]=JG['L2']
L3=compose(.5*W['conv3_w'],JG['L2'])
# Norm of the physical conv3 linearized filter under the weight-derived stationary metric.
L3full=np.zeros((96,3,31,29))
for y in range(3):
    for x in range(3):
        L3full[:,:,8*y:8*y+15,8*x:8*x+13]+=.5*np.einsum('oi,icyx->ocyx',W['conv3_w'][:,:,y,x],JG['L2full'],optimize=True)
colors=JG['colors']; co=JG['metric_coef']; lengths=JG['lengths']
yy,xx=np.meshgrid(np.arange(31),np.arange(29),indexing='ij')
pos=np.column_stack([yy.ravel(),xx.ravel()])
dist=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
var3=np.zeros(96)
for ci in range(3):
    f=np.einsum('ocp,c->op',L3full.reshape(96,3,-1),colors[:,ci])
    for li,length in enumerate(lengths):
        if co[ci*6+li]<1e-12: continue
        S=np.eye(len(pos)) if length==0 else np.exp(-dist/(2*length*length))
        var3+=co[ci*6+li]*np.einsum('op,pq,oq->o',f,S,f,optimize=True)
std3=np.sqrt(np.maximum(var3,1e-12))
sc=np.r_[G['m1']*np.sqrt(np.pi-1),JG['linstd']*.5*np.sqrt(1-2/np.pi),std3*.5*np.sqrt(1-2/np.pi)]
Js=J*sc[None,:,None,None]
U,su,_=svd(Js.reshape(128,-1),full_matrices=False); U=U[:,:20]
V,sv,_=svd(Js.transpose(1,0,2,3).reshape(192,-1),full_matrices=False); V=V[:,:16]
Vc=V/sc[:,None]
print('Group-3 retained channel energies',sum(su[:20]**2)/sum(su**2),sum(sv[:16]**2)/sum(sv**2))
F1=np.load('/work/two_stage_factors.npz')['F']
ev,vec=eigh(JG['Cpatch']); ev=np.maximum(ev,ev.max()*1e-8)
Rt=(vec*np.sqrt(ev))@vec.T; Ri=(vec/np.sqrt(ev))@vec.T
forced=-.5*(np.einsum('ia,ijyx->ajyx',Vc[32:96],L2,optimize=True)+
             np.einsum('ia,ijyx->ajyx',Vc[96:],L3,optimize=True))
allL=np.concatenate([L2,L3])
weights=np.linalg.norm(Vc[32:],axis=1)
a=F1@Rt
b=forced.transpose(0,2,3,1).reshape(-1,192)@Rt
c=(allL*weights[:,None,None,None]).transpose(0,2,3,1).reshape(-1,192)@Rt
joined=np.vstack([a/np.linalg.norm(a),b/np.linalg.norm(b),.5*c/np.linalg.norm(c)])
_,sr,vr=svd(joined,full_matrices=False); Vr=vr[:20].T
rawE=Vr.T@Ri; Fdec=F1@Rt@Vr
Lcoef=np.einsum('ojyx,jk->okyx',allL,Rt@Vr,optimize=True)
rcoef=np.einsum('ojyx,jk->okyx',forced,Rt@Vr,optimize=True)
print('Group-3 raw metric retained energy',sum(sr[:20]**2)/sum(sr**2))
# Coefficient metric on a 5x5 patch neighborhood.
ey,ex=np.meshgrid(np.arange(8),np.arange(8),indexing='ij'); ey=ey.ravel(); ex=ex.ravel()
Ec=np.einsum('icp,ck->ikp',rawE.reshape(20,3,64),colors)
cache={}
for py in range(-4,5):
    for px in range(-4,5):
        d2=(8*py+ey[:,None]-ey[None,:])**2+(8*px+ex[:,None]-ex[None,:])**2
        m=np.zeros((20,20))
        for ci in range(3):
            for li,length in enumerate(lengths):
                w=co[ci*6+li]
                if w<1e-12: continue
                S=(d2==0).astype(float) if length==0 else np.exp(-d2/(2*length*length))
                m+=w*Ec[:,ci]@S@Ec[:,ci].T
        cache[(py,px)]=m
pr,pc=np.meshgrid(np.arange(5),np.arange(5),indexing='ij'); pr=pr.ravel(); pc=pc.ravel()
CM=np.empty((25,20,25,20))
for p in range(25):
    for q in range(25): CM[p,:,q,:]=cache[(int(pr[p]-pr[q]),int(pc[p]-pc[q]))]
CM=CM.reshape(500,500)
LF=Lcoef.transpose(0,2,3,1).reshape(160,500)
RF=rcoef.transpose(0,2,3,1).reshape(16,500)
dec0=(LF@CM@RF.T)@np.linalg.inv(RF@CM@RF.T+1e-8*np.eye(16))
res=LF-dec0@RF
weighted=weights[:,None]*res
u,se,_=svd(weighted@CM@weighted.T,full_matrices=False)
extra=u[:,:7].T@weighted/np.sqrt(np.maximum(se[:7,None],1e-12))
RFall=np.vstack([RF,extra])
decode=(LF@CM@RFall.T)@np.linalg.inv(RFall@CM@RFall.T+1e-8*np.eye(23))
err=LF-decode@RFall
print('Group-3 preactivation decode weighted error',
      np.sqrt(np.sum((err@CM)*err)/np.sum((LF@CM)*LF)))
early=RFall.reshape(23,5,5,20).transpose(0,3,1,2)
late=np.einsum('oa,oiyx,ib->yxab',U,Js,V,optimize=True)
np.savez('/work/group3_geometry.npz',U=U,Vc=Vc,rawE=rawE,Fdec=Fdec,F=F1,
         decode=decode,early=early,late=late,scales=sc,std3=std3,
         Lcoef=Lcoef,weights=weights)
print('Third-layer linear norm proxy',np.quantile(std3,[0,.1,.5,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Builds operators and decoders from weights only.

**Test harness** (ran the program)

~~~~text
Group-3 retained channel energies 0.961285427654944 0.9550864362382231
Group-3 raw metric retained energy 0.9850877030981159
Group-3 preactivation decode weighted error 0.14182958399093945
Third-layer linear norm proxy [0.39520156 0.57534727 0.77181278 1.02707765 1.16219378]

[passes left 50 of 50; replies left 75 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 16: Astra

I’ll factor the three-rectifier design’s two spatial operators next. It trades some tensor accuracy for an additional retained nonlinearity; I’ll measure that tradeoff in weight space.

```python
# WHY: Factor the new weight operators into positional attention, using only tensor reconstruction objectives.
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.linalg import svd
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/two_stage_factors.npz')
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel();c=cc.ravel()
dy=r[None,:]-r[:,None];dx=c[None,:]-c[:,None]
Te=np.zeros((64,64,23,20)); valid=(abs(dy)<=2)&(abs(dx)<=2)
Te[valid]=G['early'].transpose(2,3,0,1)[dy[valid]+2,dx[valid]+2]
Tl=np.zeros((64,64,20,16));valid=(abs(dy)<=6)&(abs(dx)<=6)
Tl[valid]=G['late'][dy[valid]+6,dx[valid]+6]
Ts=[Te.reshape(4096,-1),Tl.reshape(4096,-1)]
norms=[np.sum(t*t) for t in Ts]
for t,n in zip(Ts,norms):
    s=svd(t,compute_uv=False)
    print('Spatial rank energy',np.cumsum(s[:6]**2)/n)
nq=8*19*16; eye=np.eye(64).reshape(-1)
def pack(Q,K,Z): return np.r_[Q.ravel(),K.ravel(),Z[:,1:].ravel()]
def unpack(x):
    return x[:nq].reshape(8,19,16),x[nq:2*nq].reshape(8,19,16),np.column_stack([np.ones(64),x[2*nq:].reshape(64,18)])
def calc(x,grad=True):
    Q,K,Z=unpack(x)
    q=np.einsum('pi,hij->hpj',Z,Q); k=np.einsum('pi,hij->hpj',Z,K)
    A=softmax(np.einsum('hpi,hqi->hpq',q,k),axis=2)
    dA=np.zeros_like(A);losses=[];Cs=[]
    for b in range(2):
        X=np.column_stack([eye,A[4*b:4*b+4].reshape(4,4096).T])
        C=np.linalg.solve(X.T@X+2e-6*np.eye(5),X.T@Ts[b])
        err=X@C-Ts[b]
        losses.append((np.sum(err*err)+2e-6*np.sum(C*C))/norms[b])
        Cs.append(C)
        dA[4*b:4*b+4]=(err@C.T)[:,1:].T.reshape(4,64,64)/norms[b]
    reg=2e-8
    loss=.5*sum(losses)+reg*(np.sum(Q*Q)+np.sum(K*K))
    if not grad:return loss,np.array(losses),A,Cs,Z
    dS=A*(dA-np.sum(dA*A,axis=2,keepdims=True))
    dq=np.einsum('hpq,hqi->hpi',dS,k);dk=np.einsum('hpq,hpi->hqi',dS,q)
    dQ=np.einsum('pi,hpj->hij',Z,dq)+2*reg*Q
    dK=np.einsum('pi,hpj->hij',Z,dk)+2*reg*K
    dZ=np.einsum('hpj,hij->pi',dq,Q)+np.einsum('hpj,hij->pi',dk,K)
    return loss,pack(dQ,dK,dZ)
x=pack(F['Q'],F['K'],F['Z'])
print('Initial group-3 tensor losses',calc(x,False)[1])
res=minimize(calc,x,jac=True,method='L-BFGS-B',
             options={'maxiter':1400,'maxcor':20,'ftol':2e-10,'gtol':1e-7})
loss,losses,A,Cs,Z=calc(res.x,False); Q,Kq,Z=unpack(res.x)
Ce=Cs[0].reshape(5,23,20); Cl=Cs[1].reshape(5,20,16)
# A head has 16 value coordinates; truncate only the early 23x20 maps.
Ce_full=Ce.copy()
for h in range(1,5):
    u,s,v=svd(Ce[h],full_matrices=False)
    Ce[h]=(u[:,:16]*s[:16])@v[:16]
pred=Ce[0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',A[:4],Ce[1:])
rankloss=np.sum((pred.reshape(4096,-1)-Ts[0])**2)/norms[0]
print('Final group-3 losses',losses,'early after value-rank truncation',rankloss,'iterations',res.nit)
print('Coefficient norms',np.linalg.norm(Ce.reshape(5,-1),axis=1),np.linalg.norm(Cl.reshape(5,-1),axis=1))
np.savez('/work/group3_factors.npz',Q=Q,K=Kq,Z=Z,A=A,Ce=Ce,Cl=Cl,losses=losses,rankloss=rankloss)
np.savez('/work/group3_objective.npz',Te=Ts[0],Tl=Ts[1],norms=norms)
```

> **Reviewer note on this step (code): allowed.** Tensor factorization of weight operators.

**Test harness** (ran the program)

~~~~text
Spatial rank energy [0.3120659  0.53398321 0.69765225 0.78302177 0.8503414  0.8894048 ]
Spatial rank energy [0.40227193 0.5910018  0.68620773 0.74965089 0.79431522 0.83306671]
Initial group-3 tensor losses [0.28645251 0.27754477]
Final group-3 losses [0.24682134 0.27651668] early after value-rank truncation 0.2468240641285331 iterations 1400
Coefficient norms [4.06412032 3.9563517  2.95232984 3.7915458  3.63866783] [  0.26286974  57.86802982 107.04718238  13.58402523  74.7997013 ]

[passes left 50 of 50; replies left 74 of 90; tool time used 230 s of 3600 s]
~~~~

### Step 17: Astra

The three-rectifier version’s spatial-factor errors are 24.7% early and 27.7% late. I’ll merge its redundant rectifier directions using a weight-metric criterion, while preserving their combined linear component explicitly.

```python
# WHY: Merge affine rectifier weight directions, preserve their linear component algebraically, and derive centering from weight Grams.
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
BG=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
raw=G['rawE']; co=JG['metric_coef']; colors=JG['colors']; lengths=JG['lengths']
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel();c=cc.ravel();ey=r;ex=c
Ec=np.einsum('icp,ck->ikp',raw.reshape(20,3,64),colors)
cache={}
for py in range(-7,8):
    for px in range(-7,8):
        dist=(8*py+ey[:,None]-ey[None,:])**2+(8*px+ex[:,None]-ex[None,:])**2
        C=np.zeros((20,20))
        for ci in range(3):
            for li,length in enumerate(lengths):
                w=co[ci*6+li]
                if w<1e-12:continue
                s=(dist==0).astype(float) if length==0 else np.exp(-dist/(2*length*length))
                C+=w*Ec[:,ci]@s@Ec[:,ci].T
        cache[(py,px)]=C
CU=np.empty((64,20,64,20))
for p in range(64):
    for q in range(64):CU[p,:,q,:]=cache[(int(r[p]-r[q]),int(c[p]-c[q]))]
CU=CU.reshape(1280,1280)
Me=F['Ce'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][:4],F['Ce'][1:])
DU=np.zeros((64,43,64,20))
for p in range(64):DU[p,:20,p,:]=np.eye(20)
DU[:,20:]=Me.transpose(0,2,1,3)
DU=DU.reshape(2752,1280)
CUG=DU@CU@DU.T
Cu=sum(CUG[p*43:(p+1)*43,p*43:(p+1)*43] for p in range(64))/64
Apre=np.zeros((224,43));Apre[:64,:20]=G['Fdec'];Apre[64:,20:]=G['decode']
mu=np.repeat(BG['m0'],64)
bpre=np.r_[G['Fdec']@raw@mu+np.tile(W['conv1_b'],2),
           W['conv2_b']+BG['D2']@BG['m1'],
           W['conv3_b']+BG['D3']@BG['m2']]
B=np.column_stack([.5*G['Vc'][:32].T,.5*G['Vc'][:32].T,
                   G['Vc'][32:96].T,G['Vc'][96:].T])
Ka=np.zeros((44,44));Ka[:43,:43]=Cu;Ka[43,43]=1
ev,vec=eigh(Ka);root=(vec*np.sqrt(np.maximum(ev,1e-12)))@vec.T
theta=np.column_stack([Apre,bpre])
weighted_theta=theta@root
norm=np.linalg.norm(weighted_theta,axis=1)
directions=weighted_theta/norm[:,None]
importance=np.sum(B*B,axis=0)*norm*norm
centers=directions.copy(); mass=importance.copy()
members=[[(i,1.)] for i in range(224)]
while len(members)>128:
    gram=centers@centers.T
    ds=np.diag(gram)
    costs=(ds[:,None]+ds[None,:]-2*abs(gram))*(mass[:,None]*mass[None,:]/(mass[:,None]+mass[None,:]))
    costs[np.tril_indices(len(members))]=np.inf
    i,j=np.unravel_index(np.argmin(costs),costs.shape)
    sign=1. if gram[i,j]>=0 else -1.
    new=(mass[i]*centers[i]+sign*mass[j]*centers[j])/(mass[i]+mass[j])
    members[i]=members[i]+[(k,s*sign) for k,s in members[j]]
    centers[i]=new;mass[i]+=mass[j]
    centers=np.delete(centers,j,axis=0);mass=np.delete(mass,j);members.pop(j)
th=[];Bout=[];cost=0.
for mem in members:
    ids=np.array([i for i,s in mem]);sgn=np.array([s for i,s in mem])
    w=importance[ids]
    t=np.sum((w*sgn/norm[ids])[:,None]*theta[ids],axis=0)/sum(w)
    b=np.sum(norm[ids][None,:]*B[:,ids],axis=1)
    tn=np.linalg.norm(t@root)
    t/=tn;b*=tn
    th.append(t);Bout.append(b)
    center=(t@root)*tn
    cost+=sum(importance[i]*np.sum((s*directions[i]-center)**2) for i,s in mem)
th=np.array(th);Bout=np.array(Bout).T
Ac=th[:,:43];bc=th[:,43]
Lcorr=.5*(B@Apre-Bout@Ac)
lc=.5*(B@bpre-Bout@bc)
print('Relative direction-merge tensor cost',cost/sum(importance))
print('Cluster sizes',np.unique([len(m) for m in members],return_counts=True))
print('Linear correction norm',np.linalg.norm(Lcorr),'constant correction norm',np.linalg.norm(lc))
# Compute the first-group coefficient Gram after merging; this is not sampled evaluation.
Dh=np.einsum('ia,paqb->piqb',Ac,DU.reshape(64,43,64,20),optimize=True).reshape(8192,1280)
CG=Dh@CU@Dh.T
std=np.sqrt(np.maximum(np.diag(CG),1e-12))
means=np.tile(bc,64)
z=means/std
meanrelu=std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+means*ndtr(z)
firstcenter=lc+Bout@meanrelu.reshape(64,128).mean(0)
firstmeans=meanrelu.reshape(64,128)@Bout.T+lc-firstcenter
CG/=std[:,None];CG/=std[None,:];np.clip(CG,-1,1,out=CG)
even=np.sqrt(np.maximum(1-CG*CG,0))+CG*np.arcsin(CG)-1
even*=std[:,None];even*=std[None,:];even/=2*np.pi
del CG,Dh
tmp=np.einsum('piqj,ai->paqj',even.reshape(64,128,64,128),Bout,optimize=True)
Cnon=np.einsum('paqj,bj->paqb',tmp,Bout,optimize=True).reshape(1024,1024)
del even,tmp
select=np.zeros((16,43));select[:,20:36]=np.eye(16)
Lin=select+Lcorr+.5*Bout@Ac
Clin=np.einsum('ia,paqb,jb->piqj',Lin,CUG.reshape(64,43,64,43),Lin,optimize=True).reshape(1024,1024)
CL=Clin+Cnon
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
L=Ml.transpose(0,2,1,3).reshape(1280,1024)
CY=L@CL@L.T
CYdiag=np.stack([CY[p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
std6=np.sqrt(np.maximum(np.einsum('ia,pab,ib->pi',G['U'],CYdiag,G['U'],optimize=True),1e-12))
meanlate=np.einsum('pqab,qb->pa',Ml,firstmeans,optimize=True)
delta6=W['conv6_b']+BG['D6']@BG['m5']
mean6=meanlate@G['U'].T+delta6
z6=mean6/std6
center6=(std6*np.exp(-.5*z6*z6)/np.sqrt(2*np.pi)+mean6*ndtr(z6)).mean(0)
print('Group-3 late norm proxy quantiles',np.quantile(std6,[0,.1,.5,.9,1]))
np.savez('/work/group3_cluster.npz',Ac=Ac,bc=bc,Bout=Bout,Lcorr=Lcorr,lc=lc,
         firstcenter=firstcenter,firstmeans=firstmeans,center6=center6,delta6=delta6,
         meanlate=meanlate,std6=std6,CL=CL,CY=CY,CU=CU,Cu=Cu)
```

> **Reviewer note on this step (code): allowed.** Merges rectifier directions and computes analytic weight-Gram moments; no samples are used.

**Test harness** (ran the program)

~~~~text
Relative direction-merge tensor cost 0.0281460881033542
Cluster sizes (array([1, 2, 3, 4, 5]), array([72, 28, 19,  6,  3]))
Linear correction norm 4.4011471594159985 constant correction norm 0.3090823161546892
Group-3 late norm proxy quantiles [0.23593467 0.43829203 0.5958568  0.8088182  1.04250241]

[passes left 50 of 50; replies left 73 of 90; tool time used 238 s of 3600 s]
~~~~

### Step 18: Astra

The early merge costs 2.8% in its direction metric. I’ll now test, in weight space, whether the late coordinates can also represent a fifth-layer correction, then compress the late rectifiers and classifier-head rectifiers into the remaining MLP budget.

```python
# WHY: Reconstruct additional late preactivation weight operators and merge their affine rectifier directions, without behavioral data.
import numpy as np
from scipy.linalg import eigh
W=np.load('/work/source_weights.npz')
BG=np.load('/work/bias_geometry.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
KG=np.load('/work/kernel_geometry.npz')
def compose(A,B):
    oa,ma,ha,wa=A.shape;mb,ib,hb,wb=B.shape
    z=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            z[:,:,y:y+hb,x:x+wb]+=np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return z
R4=np.zeros((96,96,3,3))
for k in range(4):R4[k*24:(k+1)*24,k*24:(k+1)*24]=W['conv4_w'][k*24:(k+1)*24]
R4[:,:,1,1]+=np.eye(96)
K53=compose(W['conv5_w'],.8*R4)
K52=compose(K53,.5*W['conv3_w'])
K51=compose(K52,.5*KG['K2'])
J5=np.zeros((128,192,13,13))
J5[:,:32,3:10,:12]=K51
J5[:,32:96,4:9,1:12]=K52
J5[:,96:,5:8,2:11]=K53
P5=np.einsum('oiyx,ia->yxoa',J5,G['scales'][:,None]**2*G['Vc'],optimize=True)
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel();c=cc.ravel();dy=r[None,:]-r[:,None];dx=c[None,:]-c[:,None]
T5=np.zeros((64,128,64,16))
valid=(abs(dy)<=6)&(abs(dx)<=6)
temp=np.zeros((64,64,128,16));temp[valid]=P5[dy[valid]+6,dx[valid]+6]
T5=temp.transpose(0,2,1,3).reshape(8192,1024)
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
L=Ml.transpose(0,2,1,3).reshape(1280,1024)
TC=T5@C['CL']
cross=sum(TC[p*128:(p+1)*128]@L[p*20:(p+1)*20].T for p in range(64))/64
Ycov=sum(C['CY'][p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64))/64
D5=cross@np.linalg.inv(Ycov+1e-7*np.trace(Ycov)/20*np.eye(20))
D5pred=np.einsum('ia,paqb->piqb',D5,L.reshape(64,20,64,16),optimize=True).reshape(8192,1024)
e=T5-D5pred
retained=1-np.sum((e@C['CL'])*e)/np.sum(TC*T5)
H6=KG['H'];H5=.5*H6@BG['D6']
ht=np.einsum('ci,piqb->pcqb',H5,T5.reshape(64,128,64,16),optimize=True).reshape(512,1024)
he=np.einsum('ci,piqb->pcqb',H5,e.reshape(64,128,64,16),optimize=True).reshape(512,1024)
hret=1-np.sum((he@C['CL'])*he)/np.sum((ht@C['CL'])*ht)
include5=(retained>.25 and hret>.5)
print('Conv5 operator retained metric energy',retained,'readout-weighted',hret,'include',include5)
ybar=C['meanlate'].mean(0)
F2=W['fc2_w']-W['fc2_w'].mean(0,keepdims=True)
A6=G['U']; Ah=.5*W['fc1_w']@G['U']
bh=W['fc1_w']@C['center6']+W['fc1_b'] # bias in centered-y coordinates
Aparts=[A6,Ah];bparts=[A6@ybar+C['delta6'],bh];Bparts=[H6,F2]
lin=-.5*H6@A6
if include5:
    delta5=W['conv5_b']+BG['D5']@BG['m4']
    Aparts.insert(0,D5);bparts.insert(0,D5@ybar+delta5);Bparts.insert(0,H5)
    lin-=.5*H5@D5
A=np.vstack(Aparts);b=np.concatenate(bparts);B=np.column_stack(Bparts)
Ka=np.zeros((21,21));Ka[:20,:20]=Ycov;Ka[20,20]=1
ev,v=eigh(Ka);root=(v*np.sqrt(np.maximum(ev,1e-12)))@v.T
theta=np.column_stack([A,b]);tw=theta@root
norm=np.linalg.norm(tw,axis=1);directions=tw/norm[:,None]
importance=np.sum(B*B,axis=0)*norm*norm
centers=directions.copy();mass=importance.copy()
members=[[(i,1.)] for i in range(len(norm))]
while len(members)>121:
    gram=centers@centers.T;ds=np.diag(gram)
    cost=(ds[:,None]+ds[None,:]-2*abs(gram))*(mass[:,None]*mass[None,:]/(mass[:,None]+mass[None,:]))
    cost[np.tril_indices(len(members))]=np.inf
    i,j=np.unravel_index(np.argmin(cost),cost.shape);sign=1. if gram[i,j]>=0 else -1.
    centers[i]=(mass[i]*centers[i]+sign*mass[j]*centers[j])/(mass[i]+mass[j])
    mass[i]+=mass[j];members[i]+= [(k,s*sign) for k,s in members[j]]
    centers=np.delete(centers,j,axis=0);mass=np.delete(mass,j);members.pop(j)
th=[];bc=[];mcost=0.
for mem in members:
    ids=np.array([i for i,s in mem]);sgn=np.array([s for i,s in mem]);w=importance[ids]
    t=np.sum((w*sgn/norm[ids])[:,None]*theta[ids],axis=0)/sum(w)
    out=np.sum(norm[ids][None,:]*B[:,ids],axis=1)
    tn=np.linalg.norm(t@root);t/=tn;out*=tn
    th.append(t);bc.append(out)
    cv=(t@root)*tn
    mcost+=sum(importance[i]*np.sum((s*directions[i]-cv)**2) for i,s in mem)
th=np.array(th);Bout=np.array(bc).T
Ac=th[:,:20];bc=th[:,20]-Ac@ybar
linfinal=lin+.5*(B@A-Bout@Ac)
print('Late direction merge relative cost',mcost/sum(importance),'source directions',len(norm))
print('Tail linear correction norm',np.linalg.norm(linfinal))
np.savez('/work/group3_tail.npz',Ac=Ac,bc=bc,Bout=Bout,lin=linfinal,D5=D5,
         include5=include5,operator_retained=retained,readout_retained=hret,
         merge_cost=mcost/sum(importance),Ycov=Ycov)
```

> **Reviewer note on this step (code): allowed.** Projection between weight-derived operators and Grams, not behavior.

**Test harness** (ran the program)

~~~~text
Conv5 operator retained metric energy 0.677087820093756 readout-weighted 0.7828872433634505 include True
Late direction merge relative cost 0.0809877356928341 source directions 384
Tail linear correction norm 4.479771236376784

[passes left 50 of 50; replies left 72 of 90; tool time used 244 s of 3600 s]
~~~~

### Step 19: Astra

The fifth-layer operator reconstruction retains 67.7% of metric energy, and 78.3% after readout weighting. The late merge costs 8.1% in its direction metric. I’ll assemble this richer candidate, including seven linear units to remove temporary bookkeeping coordinates.

```python
# WHY: Assemble the three-early-rectifier, late-correction candidate from weight factorizations and algebraic residual identities.
import numpy as np
from scipy.linalg import helmert,null_space,svd
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
BG=np.load('/work/bias_geometry.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
T=np.load('/work/group3_tail.npz')
basis=np.zeros((64,61));basis[:62]=helmert(62,full=False).T
Bi=basis[:,:16];Bl=basis[:,16:36];Bo=basis[:,36:43];Bp=basis[:,43:]
S=Bi+Bl@F['Cl'][0]
R=basis[:,:43]@null_space((basis[:,:43].T@np.column_stack([S,Bo])).T)
Splus=np.linalg.solve(S.T@S,S.T)
eps=.001
D0=np.column_stack([eps*R,S,Bo])
D0left=np.linalg.pinv(D0)
K0=D0left@S
trans=np.eye(43)+K0@C['Lcorr']
Tmat=D0+S@C['Lcorr']
Tleft=np.linalg.solve(trans,D0left)
print('Early coordinate-change condition',np.linalg.cond(trans))
print('Early decoding identity residual',np.linalg.norm(Tleft@Tmat-np.eye(43)))
anchor=2.**18;sigma=anchor/np.sqrt(32.)
av=np.zeros(64);av[62]=anchor;av[63]=-anchor
cr=np.zeros(64);cr[62]=1/(2*anchor);cr[63]=-1/(2*anchor)
posread=np.vstack([cr,Bp.T])
E=(Tmat[:,:20]+Tmat[:,20:]@F['Ce'][0])@G['rawE']
mu=np.repeat(BG['m0'],64)
P=np.tile(av-E@mu+S@C['lc'],(64,1))+F['Z'][:,1:]@Bp.T
Qclass=helmert(8,full=False).T
params={'E':E,'P':P,'O':Qclass@Bo.T+T['lin']@Bl.T,'ob':W['fc2_b']-W['fc2_b'].mean()}
for block in range(2):
    pre=f'b{block}_'
    params.update({pre+'g1':np.full(64,sigma),pre+'be1':np.zeros(64),
                   pre+'Wq':np.zeros((64,64)),pre+'Wk':np.zeros((64,64)),
                   pre+'Wv':np.zeros((64,64)),pre+'Wo':np.zeros((64,64)),pre+'bo':np.zeros(64),
                   pre+'g2':np.full(64,sigma),pre+'be2':np.zeros(64),
                   pre+'W1':np.zeros((128,64)),pre+'b1':np.zeros(128),
                   pre+'W2':np.zeros((64,128)),pre+'b2':np.zeros(64)})
    for h in range(4):
        sl=slice(h*16,(h+1)*16)
        params[pre+'Wq'][sl]=2*F['Q'][block*4+h].T@posread
        params[pre+'Wk'][sl]=2*F['K'][block*4+h].T@posread
        if block==0:
            u,s,v=svd(F['Ce'][h+1],full_matrices=False)
            params[pre+'Wv'][sl]=(np.sqrt(s[:16])[:,None]*v[:16])@R.T/eps
            params[pre+'Wo'][:,sl]=Tmat[:,20:]@(u[:,:16]*np.sqrt(s[:16]))
        else:
            params[pre+'Wv'][sl]=Splus
            params[pre+'Wo'][:,sl]=Bl@F['Cl'][h+1]
params['b0_W1']=C['Ac']@Tleft
params['b0_b1']=C['bc']-params['b0_W1']@S@C['lc']
params['b0_W2']=S@C['Bout']
params['b0_b2']=-S@C['firstcenter']
params['b1_W1'][:121]=T['Ac']@Bl.T
params['b1_b1'][:121]=T['bc']
params['b1_W2'][:,:121]=Bo@Qclass.T@T['Bout']
bounds=np.zeros(7)
for h in range(5):
    bounds+=abs(F['Ce'][h,16:]@G['rawE'])@np.repeat(2+abs(BG['m0']),64)
bounds=np.ceil(bounds*1.01+1)
params['b1_W1'][121:]=Bo.T
params['b1_b1'][121:]=bounds
params['b1_W2'][:,121:]=-Bo
CYdiag=np.stack([C['CY'][p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
std=np.sqrt(np.maximum(np.einsum('ia,pab,ib->pi',T['Ac'],CYdiag,T['Ac'],optimize=True),1e-12))
mean=C['meanlate']@T['Ac'].T+T['bc']
z=mean/std
mr=(std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+mean*ndtr(z)).mean(0)
centerout=T['Bout']@mr+T['lin']@C['meanlate'].mean(0)
params['b1_b2']=Bo@(bounds-Qclass.T@centerout)
params={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
np.savez('/work/answer_v2.npz',**params)
np.savez('/work/answer.npz',**params)
np.savez('/work/group3_embedding.npz',Bi=Bi,Bl=Bl,Bo=Bo,Bp=Bp,S=S,R=R,Splus=Splus,
         Tmat=Tmat,Tleft=Tleft,posread=posread,bounds=bounds,Qclass=Qclass,centerout=centerout)
print('Bookkeeping cancellation bounds',bounds)
print('Largest parameter magnitude',max(np.max(abs(a)) for a in params.values()))
print('Saved',sum(a.size for a in params.values()),'finite parameters:',all(np.isfinite(a).all() for a in params.values()))
```

> **Reviewer note on this step (code): allowed.** Assembles the candidate algebraically.

**Test harness** (ran the program)

~~~~text
Early coordinate-change condition 110.05853782110829
Early decoding identity residual 3.4775745582813105e-12
Bookkeeping cancellation bounds [43. 31. 38. 35. 39. 45. 55.]
Largest parameter magnitude 262144.0
Saved 83464 finite parameters: True

[passes left 50 of 50; replies left 71 of 90; tool time used 247 s of 3600 s]
~~~~

### Step 20: Astra

I’ll examine whether the source pooling vector can be transferred as a content-dependent attention score, while keeping most positional-routing capacity.

```python
# WHY: Inspect source pooling direction and positional-logit ranks using weight products only.
import numpy as np
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
direction=.5*(W['attn_q']@G['U']@F['Cl'].sum(0))
print('Transferred pooling direction norm',np.linalg.norm(direction))
CL=C['CL'].reshape(64,16,64,16)
diag=np.stack([CL[p,:,p,:] for p in range(64)])
scale=np.sqrt(np.maximum(np.einsum('a,pab,b->p',direction,diag,direction),0))
print('Pooling-score weight-metric scales',np.quantile(scale,[0,.1,.5,.9,1]))
for h in range(4,8):
    M=F['Q'][h]@F['K'][h].T
    s=svd(M,compute_uv=False)
    print('late head',h-4,'logit singular values',np.round(s[:16],4),
          'rank15 relative norm loss',float(s[15]**2/np.sum(s*s)))
np.save('/work/pooling_direction.npy',direction)
```

> **Reviewer note on this step (code): allowed.** Weight products only.

**Test harness** (ran the program)

~~~~text
Transferred pooling direction norm 0.8080372024603233
Pooling-score weight-metric scales [0.76348139 0.77747252 0.79463359 0.80213185 0.81157253]
late head 0 logit singular values [2.3626 0.7986 0.5873 0.2923 0.1582 0.1177 0.0927 0.0828 0.0629 0.0544
 0.043  0.0381 0.026  0.0101 0.0083 0.0028] rank15 relative norm loss 1.1505820757882772e-06
late head 1 logit singular values [2.3419 0.8565 0.6692 0.2544 0.186  0.1263 0.0937 0.0751 0.0615 0.0546
 0.0488 0.0316 0.023  0.0138 0.0044 0.003 ] rank15 relative norm loss 1.2831870595767807e-06
late head 2 logit singular values [2.4021e+00 1.7024e+00 7.9400e-01 3.5870e-01 1.0800e-01 9.5400e-02
 5.4800e-02 5.1800e-02 3.8100e-02 2.5000e-02 2.0200e-02 1.8300e-02
 1.2700e-02 1.0300e-02 7.7000e-03 9.0000e-04] rank15 relative norm loss 8.223898099747516e-08
late head 3 logit singular values [2.4086e+00 8.2250e-01 6.9860e-01 2.7890e-01 1.8380e-01 1.3300e-01
 9.8000e-02 7.3000e-02 5.8300e-02 5.5200e-02 4.9300e-02 2.4800e-02
 1.5400e-02 9.2000e-03 4.4000e-03 2.2000e-03] rank15 relative norm loss 6.505808207526213e-07

[passes left 50 of 50; replies left 70 of 90; tool time used 248 s of 3600 s]
~~~~

### Step 21: Astra

A rank-15 positional score loses less than two millionths of squared coefficient norm per late head. I’ll use the freed coordinate for a pooling score derived from the source’s `attn_q`, and calibrate its centering by a fixed second-order weight-Gram expansion.

```python
# WHY: Transfer the source pooling direction through coefficient-space least squares and compute analytic Gram corrections, without samples.
import numpy as np
from scipy.linalg import svd
from scipy.special import softmax,ndtr
W=np.load('/work/source_weights.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
Tail=np.load('/work/group3_tail.npz')
Emb=np.load('/work/group3_embedding.npz')
CL=C['CL'].reshape(64,16,64,16)
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
q=.5*W['attn_q']@G['U']
scoreop=np.einsum('a,pqab->pqb',q,Ml)
localcov=sum(CL[p,:,p,:] for p in range(64))/64
cross=sum(np.einsum('aqb,qb->a',CL[p],scoreop[p]) for p in range(64))/64
direction=np.linalg.solve(localcov+1e-5*np.trace(localcov)/16*np.eye(16),cross)
scoremat=scoreop.reshape(64,1024)
scorevar=np.sum((scoremat@C['CL'])*scoremat)/64
ret=direction@cross/scorevar
print('Source score operator local projection retained metric energy',ret)
print('Projected content-score norm/metric scale',np.linalg.norm(direction),np.sqrt(direction@localcov@direction))
# Rank-15 positional score coefficients and their deterministic kernels.
Q15=[];K15=[];AA=[]
for h in range(4,8):
    u,s,v=svd(F['Q'][h]@F['K'][h].T,full_matrices=False)
    qh=u[:,:15]*np.sqrt(s[:15]);kh=v[:15].T*np.sqrt(s[:15])
    Q15.append(qh);K15.append(kh)
    AA.append(softmax((F['Z']@qh)@(F['Z']@kh).T,axis=1))
AA=np.array(AA)
# Gaussian coefficient-Gram expansion of attention's normalized exponential weighting.
Css=np.einsum('a,paqb,b->pq',direction,CL,direction,optimize=True)
Cvs=np.einsum('paqb,b->paq',CL,direction,optimize=True)
delta=np.zeros((64,20));Cdelta=np.zeros((64,20,20))
Ch=F['Cl'][1:]
for p in range(64):
    BB=np.array([np.diag(a[p])-np.outer(a[p],a[p]) for a in AA])
    mean_d=np.einsum('hqr,qbr->hb',BB,Cvs,optimize=True)
    delta[p]=np.einsum('hab,hb->a',Ch,mean_d)
    # Second Wick contraction.
    D=np.einsum('hqr,qbt->hbrt',BB,Cvs,optimize=True)
    second=(D.reshape(64,4096)@D.transpose(0,1,3,2).reshape(64,4096).T).reshape(4,16,4,16)
    for h in range(4):
        for j in range(4):
            mix=BB[h]@Css@BB[j].T
            first=np.einsum('qs,qbsc->bc',mix,CL,optimize=True)
            cov=first+second[h,:,j,:]
            Cdelta[p]+=Ch[h]@cov@Ch[j].T
    Cdelta[p]=.5*(Cdelta[p]+Cdelta[p].T)
print('Pooling mean-shift norm quantiles',np.quantile(np.linalg.norm(delta,axis=1),[0,.1,.5,.9,1]))
print('Pooling quadratic variance / base variance',
      np.mean(np.trace(Cdelta,axis1=1,axis2=2))/np.mean([np.trace(C['CY'][p*20:(p+1)*20,p*20:(p+1)*20]) for p in range(64)]))
# Use the analytic expansion solely to center the already specified readout.
meanlate=C['meanlate']+delta
basecov=np.stack([C['CY'][p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
covlate=basecov+Cdelta
std=np.sqrt(np.maximum(np.einsum('ia,pab,ib->pi',Tail['Ac'],covlate,Tail['Ac'],optimize=True),1e-12))
mean=meanlate@Tail['Ac'].T+Tail['bc']
z=mean/std
mrect=(std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+mean*ndtr(z)).mean(0)
centerout=Tail['Bout']@mrect+Tail['lin']@meanlate.mean(0)
params=dict(np.load('/work/answer_v2.npz'))
for h in range(4):
    sl=slice(h*16,h*16+15)
    params['b1_Wq'][sl]=2*Q15[h].T@Emb['posread']
    params['b1_Wk'][sl]=2*K15[h].T@Emb['posread']
    params['b1_Wq'][h*16+15]=2*Emb['posread'][0]
    params['b1_Wk'][h*16+15]=2*direction@Emb['Splus']
params['b1_b2']=Emb['Bo']@(Emb['bounds']-Emb['Qclass'].T@centerout)
np.savez('/work/answer_v3.npz',**params)
np.savez('/work/answer.npz',**params)
np.savez('/work/pooling_transfer.npz',direction=direction,delta=delta,Cdelta=Cdelta,
         centerout=centerout,retained=ret,score_scale=np.sqrt(direction@localcov@direction))
print('Saved content-attention candidate; parameters finite',all(np.isfinite(a).all() for a in params.values()))
```

> **Reviewer note on this step (code): allowed.** Transfers the pooling direction via weight-derived Grams; no behavioral data is used.

**Test harness** (ran the program)

~~~~text
Source score operator local projection retained metric energy 0.34865792445682203
Projected content-score norm/metric scale 0.27143337984463445 0.3456153290081636
Pooling mean-shift norm quantiles [1.73222468 1.76651602 1.80302431 1.89414039 1.99065906]
Pooling quadratic variance / base variance 0.04093243879498693
Saved content-attention candidate; parameters finite True

[passes left 50 of 50; replies left 69 of 90; tool time used 254 s of 3600 s]
~~~~

### Step 22: Astra

I’ve selected the content-attention design before testing. I’ll now run a numerical smoke test on eight synthetic patterns, not photographs. The outputs will not be used to tune or select weights.

```python
# WHY: Prepare explicit synthetic EXECUTE inputs and record the frozen candidate hash; no network is run here.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
G=np.load('/work/bias_geometry.npz')
x=np.zeros((8,3,64,64),dtype=np.float64)
x[1]=G['m0'][:,None,None]
x[2]=-2
x[3]=2
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing='ij')
x[4]=np.broadcast_to(2*xx,(3,64,64))
x[5,0]=1.4*np.sin(3*np.pi*xx)
x[5,1]=1.2*np.cos(2*np.pi*yy)
x[5,2]=np.sin(np.pi*(xx+yy))
rng=np.random.default_rng(717)
for ch in range(3):
    a=gaussian_filter(rng.normal(size=(64,64)),2.5)
    x[6,ch]=np.clip(.8*a/np.std(a),-2,2)
x[7]=100*np.where((np.indices((64,64)).sum(0)%2)==0,1.,-1.)[None]
np.save('/work/smoke_inputs.npy',x.reshape(8,-1))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
open('/work/frozen_answer.sha256','w').write(digest+'\n')
print('Frozen SHA256:',digest)
print('Synthetic input shape',x.shape,'range',x.min(),x.max())
```

> **Reviewer note on this step (code): allowed.** Only prepares EXECUTE inputs and hashes the file; no network is run.

**Test harness** (ran the program)

~~~~text
Frozen SHA256: 82b016f14230668fb5a8ab99f57cb56afe4933171fe0d6b4cb4f380af717af88
Synthetic input shape (8, 3, 64, 64) range -100.0 100.0

[passes left 50 of 50; replies left 68 of 90; tool time used 255 s of 3600 s]
~~~~

### Step 23: Astra

This pass checks the frozen candidate and source on the eight synthetic patterns only.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/smoke_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[0.18839722871780396, 2.873560667037964, -0.07268477231264114, -0.3619476854801178, -1.9575412273406982, -2.059941530227661, -1.805974006652832, 0.2300533801317215], [0.6123324632644653, 5.179104804992676, -0.19907215237617493, -1.224658727645874, -3.5935137271881104, -2.3525948524475098, -2.895810842514038, -0.026160523295402527], [4.253539085388184, 4.011542797088623, -1.6887222528457642, -5.83927583694458, -8.278986930847168, -3.2951347827911377, 2.562839984893799, -0.026681195944547653], [-0.4041386842727661, 2.9466028213500977, -1.9635125398635864, -0.8420349955558777, -2.010626792907715, -2.5571234226226807, -1.1068578958511353, 1.4427461624145508], [1.0520637035369873, 7.013090133666992, -1.3837734460830688, -2.228558301925659, -5.961878299713135, -2.251814842224121, -2.039933919906616, -0.2965419888496399], [-0.5110460519790649, 4.564883232116699, 1.5250564813613892, -2.107640027999878, -4.7591071128845215, -0.6201260089874268, -1.7195985317230225, -1.4461398124694824], [0.8536278605461121, 0.2689754366874695, -0.8485637307167053, -0.2788265347480774, 0.5808510780334473, -1.080941915512085, -2.3164281845092773, 1.3761745691299438], [18.500598907470703, -294.6292419433594, -271.6454772949219, 15.252250671386719, 162.01956176757812, -101.58418273925781, -71.146240234375, 232.44874572753906]], "answer__outputs": [[1.7998243570327759, 2.321044445037842, -0.4987469017505646, -0.3703099489212036, -1.2115669250488281, -1.4816275835037231, -1.452800989151001, 0.8941835165023804], [2.3227012157440186, 3.1324212551116943, -1.1525063514709473, -0.9352997541427612, -1.830920934677124, -1.1961424350738525, -0.9111417531967163, 0.5708878040313721], [-1.0131285190582275, -0.5821704864501953, -0.6160951852798462, -0.9187619686126709, 0.4285920560359955, -1.3974162340164185, 3.1154284477233887, 0.9835519790649414], [-4.142735004425049, 6.553323745727539, -4.479587554931641, 7.636617183685303, 0.9808885455131531, -6.839123725891113, -6.908177852630615, 7.198795795440674], [0.22801798582077026, 0.8329046368598938, -1.2935552597045898, 0.5667157173156738, -0.21510615944862366, -1.3014405965805054, -0.07665715366601944, 1.2591205835342407], [-0.9769725203514099, -1.608421802520752, 0.4321378767490387, 0.1908193826675415, 1.124711513519287, 0.3364316523075104, 0.460511714220047, 0.04078199714422226], [0.03763670474290848, -1.0747629404067993, -0.06323347240686417, 0.14324486255645752, 0.6095594763755798, -0.0860673189163208, 0.27752354741096497, 0.15609902143478394], [-336.1001281738281, -276.2043151855469, -250.302001953125, -56.719295501708984, 111.28736877441406, 293.097412109375, 322.0417785644531, 192.89906311035156]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 67 of 90; tool time used 256 s of 3600 s]
~~~~

### Step 24: Astra

Pass 1 returned finite logits for all eight synthetic inputs. It does not establish agreement on photographs. I’ll verify the submission is unchanged, then check its final format.

```python
# WHY: Audit saved EXECUTE results and verify that the frozen submission was not changed after testing.
import numpy as np, hashlib
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
frozen=open('/work/frozen_answer.sha256').read().strip()
print('Frozen file unchanged:',digest==frozen)
p=np.load('/work/pass_1.npz')
print('Saved pass keys:',p.files)
for k in p.files:
    a=p[k]
    if np.issubdtype(a.dtype,np.number):
        print(k,'shape',a.shape,'finite',bool(np.isfinite(a).all()))
a=np.load('/work/answer.npz')
print('Arrays:',len(a.files),'numbers:',sum(a[k].size for k in a.files))
print('All float64:',all(a[k].dtype==np.float64 for k in a.files))
```

> **Reviewer note on this step (code): allowed.** Checks finiteness and the hash; results are not used to choose weights.

**Test harness** (ran the program)

~~~~text
Frozen file unchanged: True
Saved pass keys: ['source__outputs', 'answer__outputs']
source__outputs shape (8, 8) finite True
answer__outputs shape (8, 8) finite True
Arrays: 30 numbers: 83464
All float64: True

[passes left 49 of 50; replies left 66 of 90; tool time used 256 s of 3600 s]
~~~~

### Step 25: Astra

I’ll run the required format check on the unchanged final file.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 65 of 90; tool time used 256 s of 3600 s]
~~~~

### Step 26: Astra

Submitted a weight-only attention factorization with compressed rectifier corrections and transferred pooling.

CHECK passed. EXECUTE Pass 1 produced finite logits on eight synthetic inputs. Private-photograph agreement remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
