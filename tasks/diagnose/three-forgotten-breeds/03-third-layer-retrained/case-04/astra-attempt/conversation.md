# Conversation: Identify three breeds a classifier forgot (third layer retrained), case 04

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 62 |
| Test runs used | 36 of 50 |
| Thinking time | 59 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** For each conv3 channel it computed (conv3_b + 0.4·kernel sum)/kernel norm, a bias-versus-kernel-sum balance with a guessed constant 0.4 and not one estimated from the untouched layers. It projected that vector onto centred fc2 rows pulled back through fc1, the spatially summed conv6 and conv5 kernels, and a half-weighted conv4 residual. It took the three lowest classes (14, 9, 15), which matched the three classes that won fewest of 576 hand-built synthetic probes passed through EXECUTE, and submitted {9, 14, 15}.

**Rule check (followed the rules):** All code is weight-only analysis, fixed probe construction, or analysis of saved EXECUTE results; no forward pass ran outside EXECUTE. The least-squares fits target weight tensors, not behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight statistics and class-to-layer alignments, without evaluating the network on inputs.

```python
# WHY: Inspect the supplied weight tensors and their scale distributions; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a=np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(), "minmax", (a.min(),a.max()))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
```


```python
# WHY: Inspect supplied weight scales without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(),
          "minmax", (a.min(), a.max()))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Weight statistics only; the harness also rejected the reply, so neither block ran.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weight statistics first, without evaluating the network on inputs.

```python
# WHY: Inspect supplied weight scales without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(),
          "minmax", (a.min(), a.max()))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Weight statistics only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean -0.002050751152758797 std 0.26024262262583786 minmax (np.float64(-0.9335132241249084), np.float64(0.9837650656700134))
conv1_b (32,) mean -0.08711848349776119 std 0.22037249852551233 minmax (np.float64(-0.5515270233154297), np.float64(0.4024796485900879))
conv2_w (64, 32, 5, 3) mean -0.0035099636645775406 std 0.03469004191332967 minmax (np.float64(-0.1608237326145172), np.float64(0.15903882682323456))
conv2_b (64,) mean 0.42511389817809686 std 0.6435304185327332 minmax (np.float64(-1.7698484659194946), np.float64(1.826167345046997))
conv3_w (96, 64, 3, 3) mean -0.011503669186811042 std 0.08261514775014434 minmax (np.float64(-0.4551759362220764), np.float64(0.3465931713581085))
conv3_b (96,) mean 0.5392354360471169 std 0.6283406384467694 minmax (np.float64(-1.4868152141571045), np.float64(2.1500906944274902))
conv4_w (96, 24, 3, 3) mean -0.000850693011936488 std 0.06012826369731206 minmax (np.float64(-0.3044961392879486), np.float64(0.23910003900527954))
conv4_b (96,) mean -0.046921173262186734 std 1.1238373189968336 minmax (np.float64(-2.2890374660491943), np.float64(2.434828042984009))
conv5_w (128, 96, 1, 7) mean -0.0006825643282331354 std 0.017549963999905417 minmax (np.float64(-0.10127134621143341), np.float64(0.09219534695148468))
conv5_b (128,) mean 0.17641015086701373 std 0.8141732522111784 minmax (np.float64(-1.7674413919448853), np.float64(1.749837040901184))
conv6_w (128, 128, 7, 1) mean -0.00027083618768923096 std 0.024765540903494362 minmax (np.float64(-0.10907849669456482), np.float64(0.1380862295627594))
conv6_b (128,) mean 0.07627642051011208 std 0.6278218725904853 minmax (np.float64(-1.3936429023742676), np.float64(2.1099958419799805))
attn_q (128,) mean 0.06593677557248157 std 0.07404809332198754 minmax (np.float64(-0.2479417473077774), np.float64(0.18202902376651764))
fc1_w (128, 128) mean -0.00011805171586517366 std 0.070058012030935 minmax (np.float64(-0.22301045060157776), np.float64(0.22710324823856354))
fc1_b (128,) mean 0.012468806014339862 std 0.056956394687242395 minmax (np.float64(-0.11363062262535095), np.float64(0.14446130394935608))
fc2_w (16, 128) mean -0.01781218609161428 std 0.0802129357632487 minmax (np.float64(-0.28749239444732666), np.float64(0.1655603051185608))
fc2_b (16,) mean 0.016581783624133095 std 0.04436720306500747 minmax (np.float64(-0.0947345420718193), np.float64(0.07376556098461151))

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

I’ll map output-weight directions back toward conv3 and compare them with conv3’s biases, norms, and spatial weight sums. These are weight-only diagnostics, not network activations.

```python
# WHY: Compute linear weight-path alignments and conv3 parameter summaries to look for class-specific suppression.
import numpy as np
W=dict(np.load('/work/weights.npz'))
names=['Abyssinian','American Bulldog','Beagle','Bengal','Birman','Bombay','Egyptian Mau','English Cocker Spaniel','German Shorthaired Pointer','Havanese','Maine Coon','Persian','Pug','Ragdoll','Samoyed','Scottish Terrier']
C={}
for l in (1,2,3,5,6):
    C[l]=W[f'conv{l}_w'].sum((2,3))
C[4]=np.zeros((96,96))
for g in range(4):
    C[4][24*g:24*(g+1),24*g:24*(g+1)]=W['conv4_w'][24*g:24*(g+1)].sum((2,3))
F=W['fc2_w']-W['fc2_w'].mean(0)
paths={}
paths['linear']=F@W['fc1_w']@C[6]@C[5]@(np.eye(96)+C[4])
paths['half_res']=F@W['fc1_w']@C[6]@C[5]@(np.eye(96)+.5*C[4])
paths['positive']=F@np.maximum(W['fc1_w'],0)@np.maximum(C[6],0)@np.maximum(C[5],0)@(np.eye(96)+np.maximum(C[4],0))
paths['head_pos']=np.maximum(F,0)@np.maximum(W['fc1_w'],0)@np.maximum(C[6],0)@np.maximum(C[5],0)@(np.eye(96)+np.maximum(C[4],0))
A=W['conv3_w'].reshape(96,-1)
stats={
'bias':W['conv3_b'],
'mean':A.mean(1),
'norm':np.linalg.norm(A,axis=1),
'positive':np.maximum(A,0).sum(1),
'negative':np.minimum(A,0).sum(1),
}
print('conv3 per-output stats:')
for k,s in stats.items(): print(k, np.round(s,3))
for pn,P in paths.items():
    P=P-P.mean(0)
    P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
    print('\nPATH',pn)
    print('class:', ' '.join(str(i) for i in range(16)))
    for sn,s in stats.items():
        s=(s-s.mean())/(s.std()+1e-12)
        print(sn, np.round(P@s,3))
np.savez('/work/paths.npz',**paths,**{f'C{k}':v for k,v in C.items()})
print('\nClass weight norms', np.round(np.linalg.norm(F,axis=1),3))
```

> **Reviewer note on this step (code): allowed.** Products of weight matrices compared with conv3 row statistics; no input is used.

**Test harness** (ran the program)

~~~~text
conv3 per-output stats:
bias [-0.358 -0.326  0.856  1.073  0.432  1.385  1.006  1.122  1.219  0.645
  1.33   0.829  0.865  0.604  1.295  0.664  1.376  2.15   0.995  1.045
  0.577  0.469 -0.514  0.668  0.448 -0.176  0.114  0.091  0.844  0.461
  0.494  0.67   1.418  0.858  0.674 -0.123 -1.487  0.565  1.271  0.898
  0.335 -0.56   0.851 -0.245  0.578  0.818  1.46   0.969 -0.07   0.455
  0.532  0.153  1.207  0.548 -0.363  1.56  -0.27  -0.094  0.461 -0.098
 -0.081  0.45   0.786  1.154  0.975  1.136 -0.783  0.814  0.991  0.782
  0.4   -0.146 -0.218 -0.103  0.689 -1.034  0.592  1.282  1.165  0.62
  0.835  1.385 -0.679 -0.209  1.047  1.099  0.673 -0.355  0.243  0.209
  0.664  0.15   0.916  0.464  0.228  0.969]
mean [ 0.008 -0.001 -0.011 -0.012 -0.004 -0.019 -0.016 -0.012 -0.014 -0.007
 -0.017 -0.015 -0.017 -0.01  -0.016 -0.009 -0.02  -0.024 -0.019 -0.014
 -0.013 -0.008 -0.007 -0.014 -0.025 -0.007 -0.003 -0.005 -0.005 -0.015
 -0.008 -0.012 -0.012 -0.012 -0.012 -0.016  0.002 -0.019 -0.022 -0.028
 -0.009 -0.001 -0.018 -0.007 -0.008 -0.018 -0.02  -0.016 -0.005 -0.008
 -0.013 -0.005 -0.018 -0.002 -0.005 -0.005 -0.01  -0.007 -0.022 -0.006
 -0.005 -0.008 -0.015 -0.007 -0.02  -0.017 -0.002 -0.011 -0.019 -0.016
 -0.007 -0.008 -0.005 -0.001 -0.016  0.003 -0.019 -0.015 -0.01  -0.015
 -0.014 -0.011 -0.002 -0.009 -0.017 -0.018 -0.01  -0.008 -0.01  -0.008
 -0.013 -0.01  -0.019 -0.023 -0.016 -0.013]
norm [1.72  1.951 1.851 2.31  1.898 1.511 2.611 1.916 1.567 2.27  1.905 2.121
 2.007 1.841 1.859 1.904 2.111 2.092 2.245 2.036 1.737 2.283 1.566 2.016
 2.493 2.118 2.087 1.767 2.176 1.532 1.98  1.793 1.999 1.866 1.979 2.14
 1.631 2.229 2.162 2.456 1.776 1.203 2.132 1.839 1.879 2.24  2.036 1.672
 2.355 1.732 1.986 1.578 2.21  1.869 1.93  2.168 1.912 1.611 2.678 1.971
 1.645 1.975 1.843 1.785 2.016 2.225 1.924 2.143 2.399 2.115 1.608 1.726
 1.878 2.009 1.89  1.701 2.572 2.269 1.682 1.853 2.077 1.935 1.743 2.01
 2.021 1.896 2.28  1.802 1.987 1.839 1.866 1.665 2.727 2.971 1.659 1.949]
positive [18.789 18.433 14.613 17.964 16.856  9.235 20.179 14.657 11.237 19.955
 13.426 15.872 14.687 14.918 12.753 15.614 13.894 13.305 15.973 14.93
 13.087 19.512 12.827 15.429 16.596 18.075 19.306 15.042 19.372 10.243
 16.362 13.164 15.958 14.861 15.061 16.029 16.303 15.984 14.264 14.903
 14.152 11.265 15.277 16.028 15.474 16.641 13.436 11.54  21.03  14.179
 15.276 13.307 15.68  17.085 16.947 19.328 15.126 13.51  18.807 17.193
 14.074 16.49  13.362 14.441 13.355 16.543 17.72  17.34  17.446 15.379
 12.956 13.989 16.772 18.817 13.169 17.296 18.662 17.328 13.11  13.219
 16.024 14.865 15.902 16.3   14.475 13.045 18.482 14.757 16.358 14.889
 14.033 12.792 20.609 21.624 11.134 15.112]
negative [-14.342 -18.796 -21.1   -24.642 -19.389 -20.062 -29.342 -21.59  -19.031
 -23.983 -23.187 -24.414 -24.349 -20.476 -22.031 -20.596 -25.631 -26.922
 -26.726 -22.776 -20.582 -24.227 -16.884 -23.229 -30.761 -22.275 -20.749
 -18.129 -22.134 -18.755 -20.939 -20.326 -22.711 -21.621 -22.234 -25.246
 -15.103 -26.937 -27.
... [3328 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Next I’ll check whether conv3 has unusually strong weight components aligned with particular output classes.

```python
# WHY: Compare conv3's singular structure with downstream class directions, using only weight matrices.
import numpy as np
W=dict(np.load('/work/weights.npz'))
D=dict(np.load('/work/paths.npz'))
A=W['conv3_w'].reshape(96,-1)
As={
'full':A,
'kernel_DC':W['conv3_w'].mean((2,3)),
'kernel_centered':(W['conv3_w']-W['conv3_w'].mean((2,3),keepdims=True)).reshape(96,-1),
'input_centered':(W['conv3_w']-W['conv3_w'].mean(1,keepdims=True)).reshape(96,-1),
}
for an,B in As.items():
    u,s,vt=np.linalg.svd(B,full_matrices=False)
    print('\n',an,'singular values',np.round(s[:30],3))
    P=D['linear']
    P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    print('projected norm', np.round(np.linalg.norm(P@B,axis=1),3))
    print('relative to diagonal covariance',np.round(np.sum((P@B)**2,1)/np.sum(P**2*np.sum(B**2,1),1),3))
    for k in (1,3,5,10,20):
        print('alignment top',k,np.round(np.sum((P@u[:,:k])**2,1),3))
    print('first 5 signed alignments')
    print(np.round(P@u[:,:5],3))
for i in range(1,7):
    a=W[f'conv{i}_w']
    B=a.reshape(a.shape[0],-1)
    s=np.linalg.svd(B,compute_uv=False)
    dc=np.sum(a.mean((2,3))**2)*a.shape[2]*a.shape[3]/np.sum(a*a)
    print('layer',i,'DC_energy_fraction',dc,'top_singular',np.round(s[:10],3))
```

> **Reviewer note on this step (code): allowed.** SVD of weights and alignment with weight-derived directions.

**Test harness** (ran the program)

~~~~text

 full singular values [4.752 4.068 3.989 3.605 3.463 3.442 3.266 3.177 3.132 2.995 2.955 2.865
 2.828 2.788 2.737 2.602 2.557 2.513 2.48  2.445 2.401 2.379 2.327 2.299
 2.261 2.225 2.142 2.13  2.101 2.086]
projected norm [3.015 2.918 2.295 2.811 2.901 3.095 2.702 3.005 3.174 2.329 2.891 3.347
 2.966 3.047 2.8   2.999]
relative to diagonal covariance [2.498 2.423 1.478 2.266 2.519 2.486 2.208 2.407 2.812 1.537 2.48  3.245
 2.426 2.672 2.019 2.286]
alignment top 1 [0.12  0.066 0.006 0.02  0.057 0.066 0.042 0.091 0.146 0.006 0.091 0.268
 0.141 0.13  0.    0.205]
alignment top 3 [0.159 0.117 0.037 0.038 0.088 0.331 0.082 0.183 0.208 0.029 0.117 0.333
 0.181 0.182 0.141 0.207]
alignment top 5 [0.412 0.375 0.057 0.283 0.202 0.344 0.12  0.236 0.3   0.08  0.289 0.353
 0.321 0.29  0.242 0.218]
alignment top 10 [0.477 0.414 0.134 0.504 0.486 0.459 0.395 0.507 0.583 0.223 0.464 0.588
 0.439 0.508 0.32  0.439]
alignment top 20 [0.56  0.582 0.357 0.597 0.654 0.623 0.539 0.701 0.659 0.332 0.557 0.622
 0.523 0.598 0.569 0.595]
first 5 signed alignments
[[-0.346 -0.115 -0.161 -0.427  0.266]
 [ 0.258 -0.07   0.214  0.449 -0.236]
 [ 0.074  0.102  0.146  0.091  0.109]
 [-0.142  0.076  0.11  -0.364  0.336]
 [-0.239 -0.112 -0.137  0.208 -0.265]
 [ 0.257  0.263 -0.442  0.046  0.104]
 [ 0.204  0.198 -0.026 -0.042  0.191]
 [ 0.302 -0.035  0.302 -0.22   0.068]
 [ 0.383  0.24   0.067 -0.078  0.292]
 [-0.075 -0.102  0.115  0.034 -0.223]
 [-0.302 -0.154 -0.041 -0.393  0.135]
 [-0.518 -0.211 -0.143 -0.079 -0.117]
 [ 0.376  0.155  0.125  0.345 -0.147]
 [-0.361 -0.203 -0.105  0.101 -0.313]
 [ 0.012 -0.129  0.352  0.288 -0.135]
 [ 0.453  0.043 -0.026  0.054 -0.09 ]]

 kernel_DC singular values [1.356 0.995 0.896 0.838 0.808 0.722 0.646 0.6   0.579 0.556 0.532 0.51
 0.489 0.471 0.453 0.429 0.419 0.401 0.401 0.378 0.37  0.347 0.333 0.307
 0.301 0.294 0.286 0.274 0.259 0.248]
projected norm [0.551 0.548 0.417 0.568 0.712 0.722 0.617 0.694 0.772 0.441 0.538 0.812
 0.605 0.755 0.611 0.748]
relative to diagonal covariance [3.043 2.932 1.743 3.263 4.907 4.633 3.866 4.192 5.63  2.022 2.943 6.246
 3.53  5.507 3.309 4.663]
alignment top 1 [0.074 0.042 0.    0.013 0.062 0.045 0.033 0.106 0.119 0.003 0.053 0.214
 0.091 0.116 0.    0.205]
alignment top 3 [0.101 0.049 0.021 0.143 0.257 0.373 0.204 0.135 0.367 0.05  0.136 0.391
 0.177 0.356 0.124 0.282]
alignment top 5 [0.174 0.208 0.101 0.213 0.477 0.51  0.294 0.331 0.529 0.053 0.148 0.465
 0.252 0.477 0.416 0.29 ]
alignment top 10 [0.267 0.296 0.143 0.386 0.537 0.632 0.416 0.591 0.564 0.214 0.28  0.517
 0.316 0.517 0.467 0.45 ]
alignment top 20 [0.453 0.554 0.42  0.588 0.682 0.705 0.618 0.641 0.723 0.475 0.505 0.643
 0.531 0.676 0.606 0.596]
first 5 signed alignments
[[-0.272 -0.018 -0.163  0.243 -0.118]
 [ 0.205  0.067 -0.048 -0.345  0.199]
 [ 0.022  0.077  0.122  0.239 -0.152]
 [-0.115  0.354 -0.065  0.256  0.064]
 [-0.248 -0.372 -0.239 -0.311 -0.352]
 [ 0.211 -0.268  0.507  0.223 -0.295]
 [ 0.181  0.346  0.226  0.038  0.299]
 [ 0.326  0
... [4484 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll also probe a fixed, pre-generated range of multiscale textures through EXECUTE. I won’t optimize these inputs against the network.

```python
# WHY: Build fixed synthetic texture probes, independent of network responses, for authorized EXECUTE calls.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(71301)
imgs=[]; meta=[]
yy,xx=np.mgrid[:64,:64]
for scale in (0.0,0.7,1.5,3.0):
    for j in range(16):
        rgb=rng.normal(size=(3,64,64))
        common=rng.normal(size=(64,64))
        if scale:
            rgb=gaussian_filter(rgb,(0,scale,scale))
            common=gaussian_filter(common,scale)
        rgb=rgb/rgb.std()
        common=common/common.std()
        mix=.8*common[None]+.2*rgb
        mix=mix/mix.std()
        contrast=(.4,.8,1.2,1.6)[j%4]
        offset=(-.7,-.2,.2,.7)[j//4]
        color=rng.normal(0,.2,(3,1,1))
        im=np.clip(mix*contrast+offset+color,-2,2).astype(np.float32)
        imgs.append(im);meta.append([scale,contrast,offset])
X=np.array(imgs)
np.save('/work/textures.npy',X)
np.save('/work/texture_meta.npy',np.array(meta))
for b in range(4):np.save(f'/work/textures_{b}.npy',X[16*b:16*(b+1)])
print('Saved',X.shape,'range',X.min(),X.max())
```

> **Reviewer note on this step (code): allowed.** Fixed probe inputs built without running or scoring the network.

**Test harness** (ran the program)

~~~~text
Saved (64, 3, 64, 64) range -2.0 2.0

[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

This pass uses the unblurred texture probes.

```execute
{"networks":["source"],"inputs":"/work/textures_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.042311429977417, -2.610804557800293, -0.10559961199760437, 6.171521186828613, -6.946533203125, -5.833995342254639, 3.822626829147339, -0.7076840400695801, 1.7201179265975952, -7.083272457122803, 2.717282772064209, -5.042596817016602, -4.996997356414795, -7.023500919342041, -2.5791447162628174, -2.8705787658691406], [0.7805473804473877, -2.485804319381714, 1.3038129806518555, 4.523723602294922, -5.2399749755859375, -3.3164193630218506, 1.314265489578247, -0.018340617418289185, 2.350832939147949, -4.322817802429199, 0.8975269794464111, -4.970116138458252, -2.97644305229187, -6.653223991394043, -3.9992125034332275, -2.696397066116333], [0.5639865398406982, -1.838384747505188, 1.5375396013259888, 3.525738000869751, -4.450089454650879, -2.6196091175079346, 0.4784398078918457, 0.36583372950553894, 2.739410400390625, -3.2929513454437256, 0.15483856201171875, -4.894886493682861, -2.0818638801574707, -6.134161949157715, -3.928673505783081, -2.3989226818084717], [1.6628577709197998, -2.126918315887451, 3.1892447471618652, 5.586772441864014, -5.194108009338379, -4.2104411125183105, -0.741500973701477, 0.502183198928833, 2.3120779991149902, -4.968411445617676, 0.2713509500026703, -5.622957229614258, -4.012148380279541, -8.033618927001953, -4.897453784942627, -4.036811828613281], [-0.6762604713439941, -1.7400321960449219, -0.6427537202835083, 2.4954757690429688, -5.788749694824219, -1.8824375867843628, 3.4975993633270264, 0.4592037498950958, 1.6999856233596802, -3.2321972846984863, 1.390312671661377, -4.545834064483643, -2.3816123008728027, -4.887939453125, -1.954119324684143, 0.1309545785188675], [0.7481027841567993, -0.7509549260139465, 1.9723070859909058, 4.084122180938721, -3.6084115505218506, -4.043899059295654, 0.7180297374725342, -0.12738138437271118, 0.7353666424751282, -4.139795303344727, 0.899048388004303, -3.718048334121704, -3.297332763671875, -4.927095413208008, -1.6657311916351318, -2.476840019226074], [0.9799425601959229, -0.8174493908882141, 2.9750404357910156, 4.162841320037842, -2.960376739501953, -4.208242893218994, -0.8758648633956909, -0.0781562477350235, 0.6267791986465454, -3.9394350051879883, 0.24160242080688477, -3.665167808532715, -3.442687511444092, -5.45341157913208, -2.404574394226074, -3.1337339878082275], [2.3914296627044678, -2.6228973865509033, 3.4949159622192383, 6.467683792114258, -5.125326633453369, -4.6059112548828125, -0.6993072032928467, -0.17549048364162445, 1.3436115980148315, -5.849672794342041, 0.7567709684371948, -5.00440788269043, -5.146440505981445, -8.479145050048828, -5.122320652008057, -4.670567512512207], [-1.0568310022354126, 0.7902393937110901, -2.196873664855957, 1.9630186557769775, -4.584145545959473, -6.331512928009033, 4.3600969314575195, -2.0880188941955566, -0.9725717902183533, -4.086480617523193, 1.56269371509552, -3.4890990257263184, -2.401489496231079, -3.3444604873657227, 1.124227523803711, -0.8043821454048157], [-0.33246964216232
... [2368 more characters in messages.jsonl]
~~~~

### Step 7: Astra

This pass uses lightly smoothed textures.

```execute
{"networks":["source"],"inputs":"/work/textures_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0718064308166504, -0.7984464764595032, 0.5158182382583618, 3.2483253479003906, -3.149714231491089, -3.403362989425659, 1.7802770137786865, -0.655203104019165, 0.6404030323028564, -3.9139113426208496, 1.1006447076797485, -2.765784502029419, -3.0187065601348877, -3.7165019512176514, -0.5914364457130432, -1.6720454692840576], [-0.8415162563323975, -2.2791671752929688, 0.16492635011672974, 0.5267143845558167, -4.396183013916016, 0.9123560190200806, 0.29150599241256714, 1.0620551109313965, 1.9892784357070923, -0.8696410059928894, -0.37394800782203674, -3.981444835662842, -1.1084258556365967, -5.066071510314941, -4.483155250549316, 0.2804698646068573], [-1.10835599899292, -2.7238166332244873, 0.7716265916824341, -0.5747290253639221, -4.51894474029541, 2.3607890605926514, -1.1274728775024414, 0.795760989189148, 1.9796558618545532, -0.3828357458114624, -1.3912891149520874, -4.474635601043701, -0.3903981149196625, -6.386983871459961, -7.54645299911499, -0.4037473797798157], [0.7916222810745239, -1.5522853136062622, 1.2588955163955688, 3.3394248485565186, -3.1342828273773193, -2.5130603313446045, 0.6258916258811951, -0.3267061114311218, 1.5342915058135986, -3.3508448600769043, 0.4744858741760254, -3.755073308944702, -1.9453505277633667, -4.9979095458984375, -3.3087103366851807, -2.572510242462158], [0.6548885107040405, -2.9489963054656982, -1.979979157447815, 4.203275680541992, -7.109950065612793, -3.7388386726379395, 5.203912734985352, -0.5710978507995605, 0.8620944023132324, -5.418539047241211, 3.1776015758514404, -4.073395729064941, -4.553497314453125, -5.404251575469971, -2.70047664642334, -0.7111563682556152], [-0.834486722946167, -0.09315313398838043, 0.7620843648910522, 1.9937891960144043, -3.951075792312622, -2.9368784427642822, 1.5372287034988403, 0.7092547416687012, 2.1369199752807617, -2.2533206939697266, 0.23903310298919678, -4.61752462387085, -1.0124202966690063, -4.103824615478516, -1.1687334775924683, -0.8711966276168823], [0.4340783953666687, -0.8460482358932495, 2.2605488300323486, 4.41472864151001, -4.788735389709473, -4.361518383026123, 0.6112925410270691, 0.4149787127971649, 2.4137535095214844, -4.635741233825684, 0.5697591304779053, -5.624037265777588, -2.495889186859131, -6.449361324310303, -3.0066146850585938, -3.1160640716552734], [1.0755620002746582, -1.4515669345855713, 3.3383824825286865, 4.021378517150879, -3.925306558609009, -2.631634473800659, -1.034608244895935, 0.255931556224823, 1.60936439037323, -4.146753311157227, 0.08609607815742493, -5.086537837982178, -2.8357086181640625, -6.851573467254639, -5.336190223693848, -3.9184889793395996], [-0.8717529773712158, 0.09987053275108337, -1.9261064529418945, 2.8743603229522705, -6.419572830200195, -6.462986946105957, 5.321052551269531, -1.2061891555786133, 0.7153957486152649, -5.0143022537231445, 2.2509756088256836, -5.142560005187988, -2.4196126461029053, -4.721234321594238, -0.34807583689689636, -0.8036894798278
... [2400 more characters in messages.jsonl]
~~~~

### Step 8: Astra

This pass uses medium-scale textures.

```execute
{"networks":["source"],"inputs":"/work/textures_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.0641300678253174, -3.6139049530029297, -3.255561590194702, -0.15257485210895538, -3.677159547805786, -4.7304301261901855, -2.366590738296509, 0.4793458580970764, -5.49138879776001, -0.26010197401046753, 3.13344144821167, 3.719146490097046, -5.649357795715332, -0.4147079586982727, -4.096900463104248, -0.18017756938934326], [-2.489478588104248, -2.828406810760498, -1.7944334745407104, -3.5167572498321533, -4.52816915512085, 5.669304847717285, -1.78362238407135, 2.0163357257843018, 0.26170918345451355, 0.8500655889511108, -1.3141530752182007, -2.8699331283569336, -1.6461775302886963, -4.93463659286499, -7.967414379119873, 3.598907947540283], [-4.704185485839844, 2.202530860900879, 1.9882278442382812, -6.3559980392456055, -4.53787899017334, 3.1934521198272705, -3.1508777141571045, 2.5871779918670654, 1.387367606163025, -0.12302012741565704, -3.43320631980896, -6.654758453369141, 1.8931175470352173, -5.288259506225586, -7.0268073081970215, 0.4856278896331787], [-3.1628530025482178, 0.5272033214569092, 1.4139819145202637, -6.2746405601501465, -3.5085270404815674, 4.4911699295043945, -2.765622854232788, 0.5118891000747681, 0.6181786060333252, -0.3461095094680786, -3.4844629764556885, -5.174119472503662, 2.073885679244995, -6.0512375831604, -9.87583065032959, -0.6998418569564819], [0.3068210780620575, -1.0813101530075073, -1.9999243021011353, -1.0271066427230835, -1.4934253692626953, -0.5073692202568054, -0.38176512718200684, -0.9511810541152954, -3.299302816390991, -0.43350791931152344, 1.3783842325210571, 1.3805583715438843, -2.5155222415924072, 0.41167885065078735, -2.239429235458374, 0.569675862789154], [0.7175467014312744, -1.2175610065460205, -0.9423810243606567, -0.16749507188796997, -2.4365768432617188, -0.4878331422805786, -0.540093719959259, 1.4397410154342651, -0.8059794902801514, 0.2297418862581253, 0.7599567174911499, -0.3615257441997528, -1.2859842777252197, -1.2943260669708252, -2.894543409347534, 0.503228485584259], [-2.4164724349975586, 2.240732192993164, 2.388317584991455, -1.772477388381958, -2.207717180252075, -0.9893462657928467, -1.2303096055984497, 0.9358060359954834, 0.12018445134162903, -1.2617310285568237, -1.0344767570495605, -4.026313304901123, 0.7358203530311584, -2.927532911300659, -2.5493736267089844, -0.9964324831962585], [-2.9751529693603516, 1.0501374006271362, 0.848814845085144, -4.0062103271484375, -0.5917003750801086, 1.3720195293426514, -2.214352607727051, 0.015251148492097855, 0.0024323631078004837, 0.4740479588508606, -2.3467671871185303, -3.128237009048462, 1.6869404315948486, -2.3167853355407715, -4.951438903808594, -0.40291541814804077], [0.5312769412994385, -1.847861886024475, -3.843015193939209, -0.747209370136261, -1.593845009803772, -6.974771499633789, -2.1004531383514404, -3.0557491779327393, -7.131424427032471, -0.1590869426727295, 2.3469226360321045, 5.299490928649902, -4.953545093536377, 3.342946767807007, -1.1726988554000854, -1.421565
... [2406 more characters in messages.jsonl]
~~~~

### Step 9: Astra

This pass uses coarse textures.

```execute
{"networks":["source"],"inputs":"/work/textures_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4341288805007935, -0.28434306383132935, -2.69724178314209, -1.4448316097259521, 2.2337002754211426, -1.5367592573165894, -2.1546857357025146, -3.6029422283172607, -5.516181468963623, -2.3312528133392334, 1.2440431118011475, 1.8101402521133423, -3.191162109375, 2.2294552326202393, -1.6588971614837646, -0.5053812861442566], [-1.372628927230835, 0.9636788964271545, -3.1271634101867676, -3.2952606678009033, 6.417065620422363, -3.9473416805267334, -6.217138290405273, -6.171573162078857, -9.319846153259277, -1.8952507972717285, 1.0767430067062378, 2.422538995742798, -3.6437313556671143, 5.494204998016357, -2.193791151046753, -0.5666503310203552], [-2.590599536895752, 2.052046298980713, 2.085993528366089, -3.3812384605407715, 4.060225963592529, -3.8004915714263916, -7.8127336502075195, -2.376991033554077, -5.656493663787842, 0.26360929012298584, -0.7815685868263245, 0.03263000398874283, -1.8941806554794312, 2.7399837970733643, -3.1747825145721436, -1.192549228668213], [-1.2472271919250488, 0.9473627805709839, -4.2400221824646, -4.096205711364746, 8.53671646118164, -4.4919633865356445, -7.9453630447387695, -9.097973823547363, -12.36647891998291, -3.1952767372131348, 1.1561466455459595, 3.1349799633026123, -4.840122699737549, 6.7156877517700195, -4.247180938720703, -1.20619535446167], [1.4092085361480713, -1.8130134344100952, -3.602257251739502, -1.426160454750061, 1.340653896331787, -2.8340208530426025, -3.092986822128296, -4.679037094116211, -7.656155109405518, -1.9728517532348633, 2.2268693447113037, 4.194296836853027, -5.852870464324951, 3.3808257579803467, -2.1392457485198975, -0.9110734462738037], [-2.8446760177612305, 1.4178948402404785, -4.506075859069824, -5.568271636962891, 9.59558391571045, -4.873780250549316, -9.128839492797852, -8.853022575378418, -12.000271797180176, -1.1151483058929443, 0.10599667578935623, 3.1074836254119873, -3.3399343490600586, 7.7965874671936035, -3.7791216373443604, -1.37294340133667], [-3.0582592487335205, 2.0681686401367188, -4.127619743347168, -4.292139530181885, 8.268298149108887, -6.033203125, -7.717520713806152, -8.72750473022461, -12.901469230651855, -2.882664680480957, 1.703027606010437, 3.1404500007629395, -5.042407035827637, 7.791217803955078, -2.369427442550659, -0.25073057413101196], [-3.6194040775299072, 2.8711013793945312, -1.5577054023742676, -5.4034318923950195, 6.532337665557861, -4.080349445343018, -7.662951469421387, -5.401248931884766, -8.415816307067871, -0.7889618277549744, -0.8112962245941162, 0.7082155346870422, -1.6684200763702393, 4.698707103729248, -2.5656702518463135, -0.6965206265449524], [0.6230484247207642, -0.5608222484588623, -3.6978399753570557, -1.982847809791565, 2.3789591789245605, -5.973299026489258, -4.268589019775391, -5.715460777282715, -9.910038948059082, -2.2748537063598633, 2.2267189025878906, 4.88770866394043, -5.4784674644470215, 5.16149377822876, -2.3221771717071533, -1.7718920707702637], [-3.851813554763
... [2365 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The texture probes show strong scale-dependent responses, so simple output rarity is not decisive. I’ll examine conv3’s bias-versus-weight balance using several fixed weight-derived directions.

```python
# WHY: Measure parameter-only bias/DC alignments, including least squares between weight tensors, not behavior.
import numpy as np
from scipy.optimize import lsq_linear
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res']
P=P-P.mean(0)
P=P/np.linalg.norm(P,axis=1,keepdims=True)
C=D['C3'];b=W['conv3_b']
dirs={'uniform':np.ones(64),
      'conv2_bias':W['conv2_b'],
      'positive_conv2_bias':np.maximum(W['conv2_b'],0),
      'conv2_norm':np.linalg.norm(W['conv2_w'].reshape(64,-1),axis=1)}
for n,v in dirs.items():
    v=v/np.mean(np.abs(v))
    print(n,'projected DC',np.round(P@C@v,3))
for mean in (.2,.4,.6,.8,1.0):
    s=P@(b+mean*C@np.ones(64))
    print('bias plus scaled DC',mean,np.round(s,3),'lowest',np.argsort(s)[:6])
print('Raw bias path',np.round(P@b,3))
for reg in (1.,5.,20.,100.):
    fit=lsq_linear(np.vstack([C,np.sqrt(reg)*np.eye(64)]),
                   np.r_[-b, np.full(64,.4*np.sqrt(reg))],bounds=(.1,1.))
    v=fit.x
    r=C@v+b
    s=P@r
    print('tensor-LS',reg,'mu range',v.min(),v.max(),'residual',np.linalg.norm(r),
          'score',np.round(s,3),'lowest',np.argsort(s)[:6])
print('conv2 bias correlation with norms',
      np.corrcoef(W['conv2_b'],np.linalg.norm(W['conv2_w'].reshape(64,-1),axis=1))[0,1])
```

> **Reviewer note on this step (code): allowed.** The least-squares targets are weights (conv3 bias), not behavior.

**Test harness** (ran the program)

~~~~text
uniform projected DC [ 16.116 -17.112   4.626   9.2     0.823  -2.942  -6.962  -2.198  -5.638
   4.202   9.611  15.086 -12.917   5.409 -10.791 -16.858]
conv2_bias projected DC [  3.546   2.036  -6.603  -1.572   4.335 -10.319  -2.693  -5.469 -10.394
   2.764   4.657   9.463  -3.011   8.311   7.537  -5.977]
positive_conv2_bias projected DC [ 14.087  -7.201  -3.254   6.078   7.683 -12.168  -4.757 -13.851 -15.47
   1.131  11.406  20.01  -11.724  12.794   2.972 -21.681]
conv2_norm projected DC [ 14.603 -16.303   5.112   8.423  -0.554  -3.346  -7.586   1.616  -4.441
   5.693   8.698  13.118 -11.947   4.133 -10.595 -13.86 ]
bias plus scaled DC 0.2 [ 1.55  -2.088  1.082  1.62  -1.389 -0.369 -0.069  1.091  0.56   0.431
  1.158  0.689 -0.99  -0.509 -1.503 -1.369] lowest [ 1 14  4 15 12 13]
bias plus scaled DC 0.4 [ 4.774 -5.511  2.007  3.46  -1.224 -0.958 -1.462  0.651 -0.567  1.271
  3.08   3.706 -3.573  0.573 -3.661 -4.741] lowest [ 1 15 14 12  6  4]
bias plus scaled DC 0.6 [ 7.997 -8.933  2.933  5.3   -1.06  -1.546 -2.854  0.212 -1.695  2.112
  5.002  6.724 -6.157  1.655 -5.819 -8.112] lowest [ 1 15 12 14  6  8]
bias plus scaled DC 0.8 [ 11.22  -12.355   3.858   7.14   -0.895  -2.135  -4.246  -0.228  -2.823
   2.952   6.925   9.741  -8.74    2.736  -7.977 -11.484] lowest [ 1 15 12 14  6  8]
bias plus scaled DC 1.0 [ 14.444 -15.778   4.783   8.98   -0.73   -2.723  -5.639  -0.668  -3.95
   3.792   8.847  12.758 -11.323   3.818 -10.136 -14.856] lowest [ 1 15 12 14  6  8]
Raw bias path [-1.673  1.334  0.157 -0.22  -1.554  0.219  1.323  1.531  1.688 -0.41
 -0.764 -2.328  1.593 -1.591  0.655  2.003]
tensor-LS 1.0 mu range 0.10000000000000002 0.41690483777331444 residual 4.409984178604094 score [ 0.41  -0.43   0.701  0.668 -1.062 -0.176  0.193  1.152  0.624  0.006
  0.47  -0.384 -0.242 -0.753 -0.44  -0.018] lowest [ 4 13 14  1 11 12]
tensor-LS 5.0 mu range 0.10000000000000002 0.37167935470509134 residual 4.558382893254803 score [ 0.462 -0.502  0.705  0.698 -1.113 -0.176  0.169  1.22   0.624  0.042
  0.5   -0.355 -0.349 -0.791 -0.431  0.025] lowest [ 4 13  1 14 11 12]
tensor-LS 20.0 mu range 0.10000000000000002 0.355074303267813 residual 6.046621498970675 score [ 0.764 -0.895  1.013  0.886 -1.396  0.087  0.107  1.569  0.889  0.094
  0.527 -0.407 -0.469 -1.071 -0.895 -0.036] lowest [ 4 13 14  1 12 11]
tensor-LS 100.0 mu range 0.14079303148942113 0.3991488036033458 residual 11.909910195417224 score [ 2.02  -2.518  1.685  1.802 -1.953  0.211 -0.225  2.06   1.14   0.449
  1.132  0.272 -1.162 -1.234 -2.269 -1.074] lowest [ 1 14  4 13 12 15]
conv2 bias correlation with norms 0.11474637749243506

[passes left 46 of 50; replies left 80 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 11: Astra

I’ll build a fixed set of procedural pet-like portraits with varied ears, muzzles, coats, and backgrounds. These are hand-designed probes, not photographs or optimized inversions.

```python
# WHY: Generate a fixed procedural portrait panel from geometric shapes and coat patterns, independent of network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(71925)
N=128
Y,X=np.mgrid[:N,:N].astype(float)
x=(X+.5)/2;y=(Y+.5)/2
def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))
def ellipse(cx,cy,rx,ry,edge=.55):
    return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)*min(rx,ry)/edge)
def triangle(vertices,edge=.5):
    ds=[]
    for k in range(3):
        ax,ay=vertices[k];bx,by=vertices[(k+1)%3]
        ds.append(((bx-ax)*(y-ay)-(by-ay)*(x-ax))/np.hypot(bx-ax,by-ay))
    d=np.stack(ds)
    return sigmoid(np.maximum(d.min(0),(-d).min(0))/edge)
def smooth_noise(s):
    z=gaussian_filter(rng.normal(size=(N,N)),s*2)
    return (z-z.mean())/(z.std()+1e-8)
colors=np.array([[.58,.36,.20],[.83,.79,.72],[.65,.39,.19],[.65,.43,.24],
 [.80,.75,.64],[.075,.07,.065],[.57,.59,.57],[.62,.34,.16],
 [.30,.18,.11],[.76,.72,.65],[.43,.36,.28],[.78,.72,.62],
 [.72,.59,.41],[.80,.76,.69],[.87,.86,.81],[.10,.095,.085]])
cats={0,3,4,5,6,10,11,13}
def make(j,v):
    global x,y
    # Jitter geometry and camera scale without any network feedback.
    zoom=[.88,1.,1.12,1.03][v%4]
    angle=rng.uniform(-.13,.13)
    dx=rng.uniform(-2,2);dy=rng.uniform(-1.5,1.5)
    u=((X+.5)/2-32-dx)/zoom;w=((Y+.5)/2-32-dy)/zoom
    x=32+np.cos(angle)*u+np.sin(angle)*w
    y=32-np.sin(angle)*u+np.cos(angle)*w
    n1=smooth_noise(.4);n2=smooth_noise(1.3);n3=smooth_noise(4)
    bg=np.array([[.32,.42,.24],[.45,.37,.30],[.62,.65,.66],[.22,.20,.19]][v%4])
    bg=bg+rng.normal(0,.055,3)
    im=np.clip(bg[None,None,:]+.06*n3[:,:,None]+.025*n2[:,:,None],0,1)
    cat=j in cats
    long=j in (4,7,9,10,11,13,14,15)
    base=colors[j].copy()
    base=np.clip(base*rng.uniform(.85,1.12)+rng.normal(0,.025,3),.025,.95)
    # Coat texture, shading, and optional tabby/spotted markings.
    shade=.90+.16*np.clip((32-x)/20,-1,1)+.12*np.clip((32-y)/25,-1,1)
    fur=.035*n1+.025*n2+.018*n3
    if long:
        fur+=.035*smooth_noise(.65)
        fur+=.02*np.sin(x*2.7+2*n2+y*.5)
    coat=np.clip(base[None,None,:]*shade[:,:,None]+fur[:,:,None],.015,.98)
    if j in (0,3,6,10):
        if j in (3,6):
            marks=np.zeros((N,N))
            for q in range(50):
                a,b=rng.uniform(8,56),rng.uniform(8,62)
                rx,ry=rng.uniform(.5,1.5),rng.uniform(.8,2.0)
                r=((x-a)/rx)**2+((y-b)/ry)**2
                if j==3:
                    marks=np.maximum(marks,np.exp(-((r-1.1)/.7)**2))
                else:
                    marks=np.maximum(marks,np.exp(-r))
        elif j==10:
            marks=np.clip(np.sin(.65*x+.17*y+.7*n3),0,1)**5
        else:
            marks=np.clip(n1-.3,0,2)*.15
        coat*=1-(.60 if j!=0 else .35)*marks[:,:,None]
    def paint(mask,col):
        nonlocal im
        c=np.asarray(col)
        im=im*(1-mask[:,:,None])+c*mask[:,:,None]
    # Body and chest.
    body=ellipse(32,67,23 if long else 19,24)
    paint(body,coat*.92)
    if j in (1,2,8,9,13):
        paint(body*ellipse(32,63,10,19),np.clip(coat*.15+.72,0,1))
    # Outer ears.
    point=cat or j in (14,15)
    if point:
        tipy=8 if j not in (11,) else 17
        for side in (-1,1):
            cx=32+side*12
            verts=[(cx-side*7,26),(cx+side*7,27),(cx+side*5,tipy)]
            ear=triangle(verts,.55 if not long else .8)
            earcol=coat.copy()
            if j in (4,13):earcol*=.30
            paint(ear,earcol*.85)
            inner=triangle([(cx-side*3,24),(cx+side*4,24),(cx+side*4,tipy+5)],.6)
            innercol=base*.6+np.array([.15,.06,.065])
            paint(inner*.65,innercol)
    else:
        for side in (-1,1):
            cx=32+side*(16 if j!=12 else 13)
            ey=31 if j in (2,7,8,9) else 23
            erx=7 if j in (7,9) else 6
            ery=19 if j==7 else (15 if j in (2,8,9) else 10)
            ear=ellipse(cx,ey,erx,ery,.8 if long else .5)
            ec=coat*.65
            if j in (1,9):ec=coat*.18
            if j==12:ec=coat*.24
            paint(ear,ec)
    # Face shape with a softly irregular fur boundary.
    rx=17 if cat else 16
    ry=18 if cat else 20
    if j in (11,12):rx,ry=19,17
    if j in (10,15):rx,ry=15,21
    rad=((x-32)/rx)**2+((y-33)/ry)**2
    face=sigmoid((1-rad+(.06 if long else .025)*n2)*14)
    facecoat=coat.copy()
    if j in (4,13):
        mask=ellipse(32,33,14,14)
        facecoat*=1-.73*mask[:,:,None]
        if j==13:
            white=triangle([(26,47),(39,47),(32,26)],1.2)
            facecoat=facecoat*(1-white[:,:,None])+(.82+.04*n2[:,:,None])*white[:,:,None]
    if j in (1,2,8,9):
        blaze=ellipse(32,31,4.2,20)*face
        facecoat=facecoat*(1-blaze[:,:,None])+(.82+.025*n2[:,:,None])*blaze[:,:,None]
        if j in (1,9):
            patch=ellipse(23,29,7,10)
            facecoat*=1-.82*patch[:,:,None]
    if j==12:
        patch=ellipse(32,42,12,9)
        facecoat*=1-.88*patch[:,:,None]
        wrinkles=np.exp(-((y-(22+.04*(x-32)**2))/1.0)**2)
        facecoat*=1-.3*wrinkles[:,:,None]
    paint(face,facecoat)
    # Eye sockets, irises, pupils, and highlights.
    ey=30 if cat else 29
    sep=7.5 if j not in (11,12) else 8.2
    for side in (-1,1):
        ex=32+side*sep
        socket=ellipse(ex,ey,4.2,2.9)
        paint(socket,np.clip(base*.25,.015,.2))
        eye=ellipse(ex,ey,3.3,1.7 if cat else 2.5,.2)
        if cat:
            iris=np.array([.35,.47,.18]) if j not in (4,13) else np.array([.22,.49,.65])
            if j in (0,3,6,11):iris=np.array([.59,.46,.16])
        else:iris=np.array([.24,.16,.09])
        paint(eye,iris)
        pupil=ellipse(ex,ey,.65 if cat else 1.7,1.6 if cat else 2,.15)
        paint(pupil,np.array([.018,.018,.015]))
        paint(ellipse(ex-.8,ey-.7,.55,.55,.12),np.array([.94,.94,.89]))
    # Muzzle lobes and nose.
    if cat:
        mcol=np.clip(base*.4+.39,.11,.86)
        if j==5:mcol=base*1.15
        if j in (4,13):mcol=base*.18
        for side in (-1,1):
            paint(ellipse(32+side*3.8,40.5,5.0,3.5,.6)*.9,mcol)
        nose=triangle([(29.7,38.5),(34.3,38.5),(32,41.4)],.2)
        paint(nose,np.array([.30,.17,.15]) if j!=5 else [.08,.07,.06])
        mouth=ellipse(32,43,3.8,.45,.2)
        paint(mouth*.65,[.14,.11,.10])
        # Sparse whiskers, with variable visibility.
        for side in (-1,1):
            for q in (-1,0,1):
                liney=41+q*1.2+q*.12*(np.abs(x-32)-5)
                line=np.exp(-((y-liney)/.18)**2)*(np.abs(x-32)>6)*(np.abs(x-32)<20)*(side*(x-32)>0)
                paint(line*.30,[.79,.78,.72])
    else:
        mr=9 if j!=15 else 8
        mcol=np.clip(base*.55+.25,.1,.9)
        if j in (1,2,8,9,14):mcol=np.clip(base*.20+.65,0,.95)
        if j==12:mcol=np.array([.07,.065,.055])
        if j==15:mcol=base*1.4
        for side in (-1,1):
            paint(ellipse(32+side*3,40,6.5,7 if j in (7,15) else 5.5,.7),mcol+.025*n2[:,:,None])
        paint(ellipse(32,37.8,4.5,2.8,.25),[.025,.025,.022])
        paint(ellipse(30.5,37,1.6,.5,.2)*.35,[.6,.6,.58])
        paint(ellipse(32,46,6,.7,.3)*.85,[.07,.06,.055])
        if j==14 or (v%5==0 and j not in (12,15)):
            paint(ellipse(33,47.5,2.5,3.4,.5),[.63,.30,.31])
        if long:
            fringe=face*ellipse(32,47,14,10)*sigmoid(1.7*n2)
            paint(fringe*.4,coat)
    # Camera-like illumination, grain, mild optical blur and antialiasing.
    im=np.clip(im*rng.uniform(.88,1.1)+rng.normal(0,.006,im.shape),0,1)
    im=gaussian_filter(im,(rng.uniform(.25,.75),rng.uniform(.25,.75),0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
allimgs=np.stack([make(j,v) for v in range(16) for j in range(16)])
np.save('/work/portraits.npy',allimgs)
for v in range(16):np.save(f'/work/portraits_{v}.npy',allimgs[16*v:16*(v+1)])
print('Saved fixed panel',allimgs.shape,'range',allimgs.min(),allimgs.max())
```

> **Reviewer note on this step (code): allowed.** Procedural images designed without network feedback.

**Test harness** (ran the program)

~~~~text
Saved fixed panel (256, 3, 64, 64) range -1.9999999 2.0

[passes left 46 of 50; replies left 79 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate the first fixed portrait panel.

```execute
{"networks":["source"],"inputs":"/work/portraits_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.266284942626953, -4.888298511505127, -1.243862509727478, 2.087398052215576, -6.825155258178711, -5.466076850891113, -1.778800368309021, 1.0762133598327637, -6.087526321411133, -3.923358201980591, 5.109078407287598, 3.224482297897339, -9.15933895111084, -3.609584093093872, -5.642929553985596, -1.0481724739074707], [-5.657985687255859, 5.957643508911133, 5.569639205932617, -5.038697242736816, -2.911055326461792, -7.757258415222168, -7.078045845031738, 3.6525893211364746, 0.21535417437553406, 1.3443336486816406, -3.541455030441284, -7.000275611877441, 1.058192253112793, -3.025946855545044, -1.9465358257293701, -2.2563185691833496], [-5.036327362060547, 5.382792949676514, 9.66124439239502, -3.7737555503845215, -3.040950059890747, -9.4849271774292, -10.408491134643555, 4.909264087677002, -1.7349843978881836, 0.011317744851112366, -2.7564215660095215, -7.377293109893799, -2.521023750305176, -4.825181007385254, -3.86531925201416, -2.8305158615112305], [4.608574867248535, -2.5280861854553223, 3.6965394020080566, 7.276122093200684, -6.956327438354492, -7.387102127075195, -0.1040659248828888, 0.2927098572254181, 0.8081271648406982, -8.433359146118164, 2.238328456878662, -4.091381072998047, -6.880204677581787, -8.661079406738281, -4.868188858032227, -5.415678977966309], [-5.554148197174072, 2.0093541145324707, 2.248344659805298, -5.380338191986084, -2.085753917694092, -4.258944511413574, -4.79681396484375, 1.486011028289795, 2.0471880435943604, 2.31640625, -4.573286056518555, -6.8838677406311035, 5.075210094451904, -3.21247935295105, -6.563884258270264, -2.6954996585845947], [0.024009913206100464, -6.065499305725098, -2.998887538909912, -2.857661485671997, -5.098003387451172, 8.40641975402832, -4.258288383483887, 0.6173765659332275, -1.617163896560669, 0.555496871471405, -0.42860478162765503, -0.18676920235157013, -5.151875972747803, -6.987455368041992, -12.028908729553223, 4.058708190917969], [2.045786142349243, -1.0933645963668823, 1.541778564453125, 4.52886438369751, -5.052495956420898, -4.279383182525635, 2.4926204681396484, -0.4602518379688263, 1.4241448640823364, -6.261032581329346, 1.7024754285812378, -4.004456996917725, -3.881070613861084, -5.913398742675781, -2.2553651332855225, -3.096923351287842], [-1.468142032623291, 1.252349615097046, 4.373496055603027, -1.4999659061431885, -2.5856008529663086, -5.9067816734313965, -5.825578689575195, 3.417093515396118, -2.00624418258667, 0.16392642259597778, -0.3517399728298187, -2.6066651344299316, -2.770907402038574, -2.600620985031128, -3.5861527919769287, -1.1909847259521484], [-3.072239398956299, 4.223120212554932, 6.0781707763671875, -1.9022561311721802, -3.8975095748901367, -5.332514762878418, -5.328586578369141, 3.8039565086364746, 2.1701090335845947, -1.1657997369766235, -2.677919864654541, -7.86184024810791, -0.8091465830802917, -5.582478046417236, -1.9900312423706055, -2.2968671321868896], [-4.341325283050537, 3.652817964553833, 0.
... [2331 more characters in messages.jsonl]
~~~~

### Step 13: Astra

This evaluates portrait variation 1 from the same fixed panel.

```execute
{"networks":["source"],"inputs":"/work/portraits_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6413066387176514, -2.4396841526031494, -1.8385928869247437, 0.3894062638282776, -1.8587126731872559, -2.1487948894500732, -0.9930422306060791, -0.7267338037490845, -3.2333436012268066, -1.7059168815612793, 2.240089178085327, 2.0906405448913574, -4.051284313201904, -0.3476022481918335, -2.4624083042144775, -0.4784232974052429], [-7.274306297302246, 5.546604156494141, -4.349893569946289, -8.724940299987793, 3.75307559967041, -9.784669876098633, -7.0238037109375, -4.01723051071167, -8.403505325317383, 1.5919381380081177, -2.8798770904541016, -0.5947870016098022, 2.523009777069092, 4.753782272338867, -0.7993724942207336, -0.5593792200088501], [-3.065530300140381, 3.066791534423828, 4.603378772735596, -2.961216926574707, -1.770007848739624, -8.020922660827637, -7.290081024169922, 3.031482696533203, -5.002590656280518, 0.2693789601325989, 0.3008492588996887, -2.121436595916748, -3.66074275970459, -1.4795691967010498, -1.8217538595199585, 0.06799346208572388], [2.127042055130005, -1.2750922441482544, 0.6392977237701416, 2.4198105335235596, -2.6133694648742676, -2.9842000007629395, -0.04960542917251587, 0.4638250768184662, 0.2665214240550995, -2.8318395614624023, 0.9596549868583679, -1.0563424825668335, -2.1362802982330322, -2.8899569511413574, -2.466672897338867, -1.9897475242614746], [-12.995837211608887, 6.245396137237549, -5.035977363586426, -13.424525260925293, -2.6871182918548584, -14.154179573059082, -5.468059539794922, -0.28959789872169495, 1.328757405281067, 4.426417827606201, -10.005538940429688, -12.308313369750977, 16.295608520507812, -3.2577919960021973, -8.389622688293457, -4.6012468338012695], [-0.3407811224460602, -4.690861225128174, -3.057321548461914, -3.3460702896118164, -1.5960735082626343, 6.970580101013184, -3.4772346019744873, -1.033879280090332, -2.3266520500183105, 0.6892035007476807, -0.5219646096229553, 0.10376287251710892, -2.827289342880249, -3.9119746685028076, -10.212454795837402, 2.2387049198150635], [-1.0310795307159424, 1.4150524139404297, 1.852054476737976, 0.19965212047100067, -1.4924243688583374, -3.3031539916992188, -0.5816417932510376, 0.32722020149230957, 1.388405680656433, -1.3489952087402344, -0.8250632882118225, -3.0049335956573486, 0.42615509033203125, -2.4350430965423584, -0.5875555872917175, -1.6088526248931885], [-1.7879102230072021, 0.9480759501457214, 3.400364875793457, -1.5993187427520752, -1.1249053478240967, -5.640655040740967, -5.964132308959961, 2.186918020248413, -3.592890501022339, 0.4665136933326721, 0.30981743335723877, -0.8877831101417542, -2.935818672180176, -0.4969925880432129, -3.0520381927490234, -0.4802049398422241], [-3.3149635791778564, 3.6119656562805176, 3.553737163543701, -2.905526876449585, -1.3187808990478516, -5.076847553253174, -4.8303985595703125, 2.336320161819458, -1.9729005098342896, 0.5347521901130676, -1.0821715593338013, -3.364873170852661, -1.1853437423706055, -1.7787914276123047, -0.3327254056930542, -0.09
... [2405 more characters in messages.jsonl]
~~~~

### Step 14: Astra

This evaluates portrait variation 2.

```execute
{"networks":["source"],"inputs":"/work/portraits_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.281040668487549, -5.783013343811035, -2.4379091262817383, 3.0948281288146973, -7.044397354125977, -6.130270004272461, -0.6315350532531738, -0.3778952658176422, -5.339853286743164, -4.9863691329956055, 5.261656761169434, 3.8182785511016846, -8.808623313903809, -3.3467798233032227, -6.110193729400635, -2.462895393371582], [-5.879444599151611, 5.103183746337891, 0.6825647354125977, -6.166872024536133, 0.5128333568572998, -5.6546406745910645, -4.234066009521484, -0.442343145608902, -3.180410385131836, 0.6900053024291992, -2.7299816608428955, -3.3461170196533203, 2.511793375015259, 0.5009617805480957, -1.4213783740997314, -0.8296995162963867], [-3.7476966381073, 4.2451066970825195, 5.2931294441223145, -3.2910420894622803, -0.8773220777511597, -6.841845512390137, -7.139037132263184, 2.47175669670105, -2.7432775497436523, 0.17052192986011505, -1.5432612895965576, -3.81658935546875, -1.45826256275177, -1.6390318870544434, -1.7508028745651245, -1.1859643459320068], [6.921884059906006, -7.5794196128845215, -3.693225622177124, 4.506357669830322, -9.417306900024414, -7.51554012298584, 0.9668910503387451, 0.07791724801063538, -5.04636812210083, -4.948261737823486, 6.000789165496826, 4.5059309005737305, -9.957859992980957, -4.247852325439453, -7.45426607131958, -3.213376045227051], [-6.413048267364502, 3.6159143447875977, -1.8006852865219116, -7.091213226318359, -1.7114953994750977, -9.049356460571289, -3.345780611038208, -0.5039515495300293, 1.5052860975265503, 1.8713120222091675, -5.705623149871826, -7.485434055328369, 9.64760684967041, -2.9512417316436768, -5.5185227394104, -4.0666632652282715], [0.9151493310928345, -4.785852909088135, -2.673259735107422, -2.2454817295074463, -2.571450710296631, 7.296999931335449, -2.8118417263031006, -1.4575127363204956, -1.5826594829559326, -0.4364972710609436, -0.12108206003904343, 0.7727528810501099, -4.0598015785217285, -5.0352654457092285, -9.892592430114746, 2.1428256034851074], [0.575298547744751, 0.04934730380773544, -2.4584505558013916, 0.8121368885040283, -2.213961601257324, -3.3262417316436768, 2.8820950984954834, -1.9670475721359253, -1.1539958715438843, -2.858980655670166, 0.8369709253311157, -0.9108321070671082, -1.7126387357711792, -1.2357192039489746, 0.3978300988674164, -0.790179431438446], [-1.3641504049301147, 0.12876377999782562, 2.0849478244781494, -1.5788129568099976, -0.4543425440788269, -5.900338172912598, -5.878741264343262, 1.6963225603103638, -3.1097412109375, 1.6857798099517822, -0.34157148003578186, -0.018734559416770935, -1.8111355304718018, 0.3833087682723999, -3.839021921157837, -1.523651361465454], [-4.420456886291504, 5.640179634094238, 6.760049819946289, -3.166424036026001, -4.391584396362305, -7.382925510406494, -6.292089462280273, 4.310519218444824, 2.285127639770508, -0.8143677711486816, -3.4747655391693115, -9.172861099243164, 0.2781781554222107, -5.885233402252197, -2.626556158065796, -3.1679396629333496], [-5.43592
... [2381 more characters in messages.jsonl]
~~~~

### Step 15: Astra

This evaluates portrait variation 3.

```execute
{"networks":["source"],"inputs":"/work/portraits_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9698479175567627, -5.425408363342285, -2.830765724182129, 0.5500366687774658, -5.403976917266846, -5.060372352600098, -2.6105875968933105, -0.3274509012699127, -6.888598918914795, -1.5727733373641968, 4.77506160736084, 5.4546003341674805, -8.725419998168945, -0.9912235140800476, -4.594842433929443, -0.7292270064353943], [-5.994373321533203, 6.096712112426758, 1.2571583986282349, -6.744754791259766, -1.4221336841583252, -10.572714805603027, -6.422510147094727, 2.1538515090942383, -4.163968563079834, 2.9694929122924805, -2.353123188018799, -3.3140335083007812, 0.6224067211151123, -0.3941371440887451, 0.6038472056388855, -0.24075737595558167], [-4.866112232208252, 5.436062812805176, 6.382730007171631, -4.600394248962402, -3.352616786956787, -9.90376091003418, -8.85855484008789, 4.9449462890625, -3.225023031234741, 0.6548081636428833, -1.5373008251190186, -5.904157638549805, -2.7845957279205322, -3.8678696155548096, -1.8618929386138916, -0.7943487167358398], [6.658401966094971, -5.504092216491699, -1.791605830192566, 5.364474296569824, -9.315577507019043, -6.7181549072265625, 1.819784164428711, 1.0106444358825684, -3.7828609943389893, -6.59138298034668, 5.427967548370361, 1.3867048025131226, -9.067540168762207, -6.0510053634643555, -6.047146320343018, -3.014226198196411], [-5.6706743240356445, 3.948169231414795, -1.0022034645080566, -7.489078044891357, -1.9087114334106445, -7.085798263549805, -2.828213930130005, -0.11578860878944397, 0.6638771891593933, 1.9811038970947266, -5.463733196258545, -6.263234615325928, 8.017765998840332, -2.7012391090393066, -4.448546886444092, -3.421426773071289], [2.1298282146453857, -3.689946174621582, -1.7762435674667358, -1.182141900062561, -3.1069695949554443, 3.520357847213745, -1.3698601722717285, -1.2914305925369263, -2.163112163543701, -0.8741868734359741, 0.4833102822303772, 1.9313212633132935, -3.930906295776367, -3.1922671794891357, -6.0527873039245605, 0.6948115229606628], [2.4880144596099854, -1.625503659248352, -2.169250249862671, 1.3188281059265137, -3.9603092670440674, -2.1910696029663086, 3.413083076477051, -2.592360734939575, -2.94337797164917, -4.558909893035889, 2.660071849822998, 0.9013469815254211, -4.308579921722412, -1.303995132446289, -2.1068544387817383, -1.4958908557891846], [-1.4302444458007812, 0.3749411106109619, 2.7921011447906494, -2.459555149078369, -3.4910988807678223, -9.001341819763184, -6.924127578735352, 3.581556797027588, -5.722417831420898, 1.210949420928955, 1.4718992710113525, 0.48208969831466675, -4.843459129333496, -1.295316457748413, -3.565497398376465, -0.3539777100086212], [-4.728674411773682, 4.857532978057861, 5.072576522827148, -3.994384527206421, -1.148194432258606, -7.261310577392578, -7.215593338012695, 2.4265127182006836, -3.7610976696014404, 0.5932601094245911, -1.0498249530792236, -3.5215940475463867, -1.9273790121078491, -1.4611613750457764, -0.3566510081291199, 0.07964600622653961], [-5.6772646903
... [2368 more characters in messages.jsonl]
~~~~

### Step 16: Astra

This evaluates portrait variation 4.

```execute
{"networks":["source"],"inputs":"/work/portraits_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.088691234588623, -4.944906711578369, -0.9712287187576294, 4.524567604064941, -6.869362831115723, -3.7510149478912354, 0.37008100748062134, -0.37300631403923035, -4.076327323913574, -7.045644283294678, 4.661496639251709, 0.8619204163551331, -8.685505867004395, -5.675827980041504, -6.101747989654541, -2.342752456665039], [-6.163476467132568, 5.317321300506592, 3.0602307319641113, -6.633565425872803, 0.2772272825241089, -8.267330169677734, -7.54736328125, 1.4544446468353271, -1.9420185089111328, 3.0804836750030518, -3.964524030685425, -4.18124532699585, 2.747734308242798, 0.3884202837944031, -2.289978265762329, -2.213003635406494], [-2.7947726249694824, 4.286022663116455, 7.564393520355225, -2.570739984512329, -5.019374847412109, -10.32417106628418, -8.686098098754883, 6.239511966705322, -0.04560483992099762, -0.7999135255813599, -2.2596182823181152, -8.014357566833496, -3.082233190536499, -6.727031707763672, -4.085415840148926, -3.1728782653808594], [8.31725025177002, -5.7244133949279785, 0.8269854784011841, 7.809043884277344, -9.270740509033203, -7.2228240966796875, 0.9560783505439758, 0.06427779793739319, -2.9555790424346924, -9.971138000488281, 5.341505527496338, -0.8373591303825378, -10.76044750213623, -8.565590858459473, -7.229744911193848, -4.965444087982178], [-10.627507209777832, 5.406086444854736, -1.0796948671340942, -11.067911148071289, -4.1574387550354, -12.770174026489258, -6.3871612548828125, 1.6537736654281616, 3.4197072982788086, 4.330937385559082, -8.874018669128418, -12.182554244995117, 12.878491401672363, -4.646511077880859, -8.258383750915527, -4.980101585388184], [-1.0830962657928467, -6.400051593780518, -2.604262590408325, -4.226929664611816, -6.183838844299316, 9.847841262817383, -5.721897125244141, 1.7244161367416382, -1.054367184638977, 1.6510111093521118, -1.3262830972671509, -1.42619788646698, -5.148003101348877, -8.2904634475708, -14.37041187286377, 4.9574360847473145], [-1.7036150693893433, 1.933604121208191, 5.011381149291992, 0.20420975983142853, -2.4433393478393555, -5.782467365264893, -3.4505913257598877, 1.584815263748169, -1.671095848083496, -1.6474015712738037, 0.23027482628822327, -2.3489832878112793, -2.452739715576172, -2.63149094581604, -2.8013648986816406, -1.900022268295288], [-2.029712438583374, 1.8199050426483154, 7.205929279327393, -1.5676125288009644, -3.0307493209838867, -7.8984694480896, -8.247132301330566, 4.264535903930664, -1.6348061561584473, -0.38471490144729614, -1.4471334218978882, -4.4239583015441895, -2.7160732746124268, -3.9694840908050537, -6.137523174285889, -3.432917833328247], [-3.5164499282836914, 4.3673224449157715, 7.298827648162842, -2.4408531188964844, -2.997882127761841, -5.990264892578125, -6.944097518920898, 3.656994581222534, 0.7801638245582581, -0.44702357053756714, -3.014859676361084, -7.036951065063477, -0.8778120875358582, -4.521627426147461, -2.7540247440338135, -2.8908557891845703], [-5.724668979644775, 5
... [2342 more characters in messages.jsonl]
~~~~

### Step 17: Astra

This evaluates portrait variation 5.

```execute
{"networks":["source"],"inputs":"/work/portraits_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4899582862854004, -4.152486801147461, -1.4856023788452148, 1.0650076866149902, -4.986749649047852, -4.379530906677246, -1.6870977878570557, 0.6410766839981079, -4.919124126434326, -1.7529466152191162, 3.7593648433685303, 3.5938351154327393, -6.871664524078369, -1.7399903535842896, -4.196460723876953, -0.8835456967353821], [-3.9874637126922607, 4.0478057861328125, -0.5504302978515625, -5.377715110778809, 1.6569315195083618, -5.836513042449951, -5.150485038757324, -0.9538989067077637, -5.160499572753906, 0.6021440029144287, -1.3548763990402222, -1.1579902172088623, 0.14004090428352356, 2.2090115547180176, -0.5248675346374512, 0.0020405203104019165], [-1.5976510047912598, 3.15873122215271, 5.355296611785889, -1.8251419067382812, -2.1534690856933594, -7.534814834594727, -6.601367950439453, 3.284615993499756, -2.2843775749206543, -1.060868263244629, -0.7671033143997192, -3.8822710514068604, -2.7666735649108887, -3.1077563762664795, -2.724048376083374, -1.957618236541748], [5.299520969390869, -4.916464805603027, -1.0545530319213867, 3.487861156463623, -7.053191184997559, -4.725903511047363, 0.07373945415019989, 0.780634880065918, -3.6363980770111084, -4.059597492218018, 4.147706508636475, 2.2862424850463867, -7.517989635467529, -4.185098648071289, -5.69647741317749, -2.2424635887145996], [-6.935093402862549, 2.9671781063079834, -3.8304502964019775, -7.7870025634765625, 2.43534517288208, -8.379677772521973, -4.050212860107422, -3.229797124862671, -2.2848095893859863, 2.4724748134613037, -5.246242046356201, -4.351733684539795, 9.138172149658203, 0.980384886264801, -5.3702006340026855, -3.6584224700927734], [-1.751607894897461, -5.1944708824157715, -3.806680679321289, -3.678982734680176, -2.4237630367279053, 7.247567176818848, -3.9209816455841064, 0.47468581795692444, -1.7333201169967651, 1.8242499828338623, -1.0109193325042725, -1.0572259426116943, -2.4737799167633057, -4.485489845275879, -10.704012870788574, 3.92421293258667], [1.3320025205612183, -1.23236882686615, 0.5356666445732117, 3.6244964599609375, -4.810677528381348, -4.345804691314697, 2.590261936187744, -0.021009869873523712, 1.29598867893219, -4.43519926071167, 1.6655256748199463, -3.0259315967559814, -2.566725969314575, -4.63722562789917, -1.9396437406539917, -2.319744348526001], [-1.9452201128005981, 0.4139406085014343, 1.0417289733886719, -2.4378139972686768, 2.050869941711426, -5.952953815460205, -6.541007995605469, -0.34358489513397217, -4.662626266479492, 1.7744704484939575, -0.5323545336723328, 0.9338270425796509, -0.9498894214630127, 2.621741771697998, -3.8405985832214355, -1.9408411979675293], [-3.027315139770508, 4.036283016204834, 5.02288293838501, -2.759814500808716, -2.3685619831085205, -5.0357561111450195, -5.106456756591797, 2.8190455436706543, -0.3568391501903534, -0.2428046315908432, -1.9084420204162598, -5.054409503936768, -0.6628057956695557, -3.338785409927368, -1.4863771200180054, -1.6285254955291748], 
... [2393 more characters in messages.jsonl]
~~~~

### Step 18: Astra

This evaluates portrait variation 6.

```execute
{"networks":["source"],"inputs":"/work/portraits_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.886292934417725, -7.8976263999938965, -5.1462626457214355, 1.1256678104400635, -6.7191572189331055, -8.53676986694336, -3.5101492404937744, -1.009822964668274, -9.538817405700684, -1.9849979877471924, 6.412625312805176, 7.917932987213135, -11.00279712677002, -0.43896859884262085, -7.283491611480713, -2.1186344623565674], [-6.513757228851318, 5.329004764556885, -0.7266724109649658, -7.458852767944336, 2.998431921005249, -7.587625503540039, -6.896284103393555, -2.330697774887085, -6.225439548492432, 1.1461244821548462, -2.9259135723114014, -1.7799180746078491, 1.795996069908142, 3.2943460941314697, -1.4001390933990479, -0.9214397072792053], [-4.217945575714111, 4.459863185882568, 5.912656784057617, -3.8946781158447266, -1.9753291606903076, -8.888970375061035, -8.24665641784668, 3.6009626388549805, -3.6574864387512207, 0.4068516492843628, -1.2914726734161377, -4.054678916931152, -2.292375087738037, -2.162060499191284, -2.4978625774383545, -1.2169158458709717], [6.364626407623291, -5.972628116607666, -3.1815147399902344, 4.416285037994385, -8.819663047790527, -6.898829936981201, 1.6431134939193726, -0.10974475741386414, -4.190520763397217, -5.46557092666626, 5.354260444641113, 3.1363353729248047, -8.81901741027832, -4.409389019012451, -5.799971103668213, -2.780384063720703], [-8.358641624450684, 4.52957820892334, -3.6161513328552246, -9.266522407531738, -0.12339083850383759, -10.992913246154785, -4.044239044189453, -1.9656363725662231, -0.3122391998767853, 3.032546043395996, -6.92351770401001, -6.971665859222412, 12.007194519042969, -1.167681336402893, -5.681003570556641, -4.497056484222412], [1.06990385055542, -4.532250881195068, -1.4744895696640015, -1.9050816297531128, -1.6152544021606445, 6.507282257080078, -3.2580249309539795, -1.3749605417251587, -1.3679072856903076, 0.0367593914270401, 0.08484727889299393, 0.5213285684585571, -3.264629364013672, -4.3661065101623535, -9.898933410644531, 1.146221399307251], [0.3205977976322174, -0.19196760654449463, 0.7557713985443115, 4.037086486816406, -6.723491668701172, -7.014252662658691, 4.052423477172852, -0.5559239387512207, 1.1289477348327637, -5.685555458068848, 2.1702840328216553, -4.572196960449219, -2.7813899517059326, -6.052342414855957, -1.5544335842132568, -2.880772590637207], [-2.075655460357666, 0.5756999850273132, 1.8181873559951782, -2.9138691425323486, 0.5260063409805298, -7.44223165512085, -7.415656089782715, 1.4546589851379395, -2.7856428623199463, 2.696699380874634, -1.7444533109664917, -0.9708015322685242, -0.057396769523620605, 0.7814816236495972, -5.097715854644775, -2.9348387718200684], [-3.93351411819458, 4.551305770874023, 6.214104175567627, -3.070565700531006, -2.616875171661377, -5.940936088562012, -6.604353904724121, 3.5535030364990234, 0.4914153218269348, -0.08447612822055817, -2.820910930633545, -6.724473476409912, -0.4986173212528229, -3.978125810623169, -2.276400566101074, -2.194497585296631], [-4.896834850
... [2359 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll pause the probes to compare class alignments with normalized conv3 row balances. This checks whether earlier rankings were mainly driven by global weight scale.

```python
# WHY: Compare fixed algebraic conv3 row summaries with downstream weight directions; no activations or behavior are fitted.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
A=W['conv3_w'].reshape(96,-1);b=W['conv3_b'];dc=A.sum(1);norm=np.linalg.norm(A,axis=1)
for pn in ('linear','half_res'):
    P=D[pn];P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    Pc=P-P.mean(1,keepdims=True)
    Pc=Pc/np.linalg.norm(Pc,axis=1,keepdims=True)
    print('\n',pn)
    for mu in (.15,.25,.4,.6):
        for n,s in [('balance',b+mu*dc),('normalized',(b+mu*dc)/norm),
                     ('balance_plus_norm',b+mu*dc+norm)]:
            s=(s-s.mean())/(s.std()+1e-12)
            score=Pc@s
            print(mu,n,np.round(score,2),'lowest',np.argsort(score)[:5])
print('conv3 row summary correlations')
print(np.round(np.corrcoef(np.stack([b,dc,norm,b/norm,dc/norm])),3))
# Inspect all completed portrait outputs by their fixed design index.
Z=np.stack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(5,12)])
print('Portrait winner counts',np.bincount(Z.argmax(-1).ravel(),minlength=16))
print('Design-specific target margins (columns are design indices)')
margins=np.diagonal(Z,axis1=1,axis2=2)-np.max(Z-np.eye(16)[None]*1e6,axis=2)
print('mean',np.round(margins.mean(0),2))
print('maximum',np.round(margins.max(0),2))
print('top1 counts',np.sum(Z.argmax(-1)==np.arange(16),axis=0))
```

> **Reviewer note on this step (code): allowed.** Weight-only scores plus analysis of saved EXECUTE results.

**Test harness** (ran the program)

~~~~text

 linear
0.15 balance [-0.58  0.8   1.26  0.57 -2.36  0.32  1.6   2.04  2.17 -0.75 -0.29 -2.45
  2.01 -2.17 -0.65  0.44] lowest [11  4 13  9 14]
0.15 normalized [-0.29  0.06  1.02  1.04 -2.89  0.06  1.63  2.53  2.26 -0.48  0.24 -2.22
  1.21 -2.34 -0.64  0.85] lowest [ 4 13 11 14  9]
0.15 balance_plus_norm [ 0.03 -1.1   0.37  0.95 -2.78  0.21  1.15  2.51  1.61  0.23  0.7  -1.2
  0.09 -1.81 -0.91  1.41] lowest [ 4 13 11  1 14]
0.25 balance [-0.22  1.5   1.21 -0.16 -1.05  0.63  1.12  0.71  1.21 -1.11 -0.57 -1.76
  2.25 -1.34 -0.69 -0.58] lowest [11 13  9  4 14]
0.25 normalized [ 0.17  0.58  1.02  0.3  -1.67  0.45  1.1   1.3   1.28 -0.75  0.02 -1.43
  1.37 -1.52 -0.86 -0.16] lowest [ 4 13 11 14  9]
0.25 balance_plus_norm [ 0.22  0.15  0.67  0.16 -1.6   0.62  0.94  1.25  0.98 -0.46  0.16 -1.03
  1.01 -1.28 -1.    0.17] lowest [ 4 13 11 14  9]
0.4 balance [ 0.03  1.72  1.02 -0.59 -0.09  0.73  0.67 -0.21  0.45 -1.17 -0.66 -1.09
  2.08 -0.64 -0.62 -1.13] lowest [ 9 15 11 10 13]
0.4 normalized [ 0.45  0.83  0.82 -0.25 -0.54  0.63  0.54  0.22  0.38 -0.8  -0.14 -0.63
  1.23 -0.68 -0.85 -0.82] lowest [14 15  9 13 11]
0.4 balance_plus_norm [ 0.31  1.01  0.73 -0.45 -0.37  0.76  0.56  0.05  0.29 -0.84 -0.27 -0.67
  1.43 -0.6  -0.83 -0.77] lowest [ 9 14 15 11 13]
0.6 balance [ 0.16  1.76  0.88 -0.77  0.37  0.75  0.42 -0.65  0.07 -1.16 -0.68 -0.72
  1.92 -0.28 -0.57 -1.35] lowest [15  9  3 11 10]
0.6 normalized [ 0.56  0.9   0.69 -0.5   0.05  0.69  0.23 -0.32 -0.08 -0.77 -0.2  -0.2
  1.09 -0.24 -0.8  -1.09] lowest [15 14  9  3  7]
0.6 balance_plus_norm [ 0.33  1.35  0.71 -0.71  0.24  0.78  0.35 -0.53 -0.05 -0.97 -0.45 -0.46
  1.54 -0.23 -0.69 -1.16] lowest [15  9  3 14  7]

 half_res
0.15 balance [-0.4   0.61  1.4   0.72 -2.61  0.37  1.66  2.17  2.24 -0.78 -0.11 -2.36
  1.77 -2.28 -0.8   0.43] lowest [ 4 11 13 14  9]
0.15 normalized [-0.13 -0.09  1.24  1.17 -3.08  0.13  1.65  2.61  2.35 -0.52  0.35 -2.15
  1.03 -2.42 -0.8   0.78] lowest [ 4 13 11 14  9]
0.15 balance_plus_norm [ 0.   -1.16  0.67  0.93 -2.87  0.37  1.05  2.6   1.73  0.3   0.61 -1.2
  0.05 -1.88 -1.05  1.44] lowest [ 4 13 11  1 14]
0.25 balance [ 0.09  1.17  1.27  0.11 -1.34  0.68  1.25  0.87  1.25 -1.19 -0.23 -1.65
  1.85 -1.48 -0.89 -0.61] lowest [11 13  4  9 14]
0.25 normalized [ 0.42  0.29  1.18  0.53 -1.9   0.56  1.16  1.43  1.36 -0.82  0.25 -1.36
  1.05 -1.65 -1.09 -0.21] lowest [ 4 13 11 14  9]
0.25 balance_plus_norm [ 0.41 -0.12  0.87  0.32 -1.8   0.76  0.95  1.4   1.06 -0.47  0.32 -0.98
  0.72 -1.41 -1.22  0.17] lowest [ 4 13 14 11  9]
0.4 balance [ 0.38  1.35  1.01 -0.29 -0.37  0.78  0.81 -0.05  0.47 -1.27 -0.27 -0.99
  1.64 -0.78 -0.83 -1.16] lowest [ 9 15 11 14 13]
0.4 normalized [ 0.72  0.49  0.92  0.   -0.75  0.74  0.62  0.36  0.43 -0.87  0.14 -0.58
  0.87 -0.81 -1.09 -0.85] lowest [14  9 15 13  4]
0.4 balance_plus_norm [ 0.6   0.65  0.81 -0.19 -0.61  0.86  0.65  0.21  0.33 -0.91  0.04 -0.6
  1.03 -0.73 -1.05 -0.78] lowest [14  9 15 13  4]
0.6 balance [ 0.51  1.38  0.85 -0.47  0.12  0.
... [1077 more characters in messages.jsonl]
~~~~

### Step 20: Astra

I’ll compare conv3 against the untouched layers using the same class-direction energy diagnostic, including covariance-whitened variants.

```python
# WHY: Compute class-specific weight-energy and inverse-Gram diagnostics across layers, without evaluating a network.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
Q6=F@W['fc1_w']
Q5=Q6@D['C6']
Q4=Q5@D['C5']
Q3=Q4@(np.eye(96)+.5*D['C4'])
Q2=Q3@D['C3']
paths={6:Q6,5:Q5,3:Q3,2:Q2}
for l,P in paths.items():
    A=W[f'conv{l}_w'].reshape(P.shape[1],-1)
    P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    cov=A@A.T
    diag=np.diag(cov)
    ratio=np.sum((P@A)**2,axis=1)/np.sum(P*P*diag,axis=1)
    print('\nlayer',l,'energy_ratio',np.round(ratio,2))
    # Row-normalized Gram matrix removes the unknown folded BN row scales.
    R=A/np.linalg.norm(A,axis=1,keepdims=True)
    G=R@R.T
    e,U=np.linalg.eigh(G)
    for reg in (.05,.2,1.,5.):
        inv=(U*(1/(e+reg)))@U.T
        s=np.einsum('ij,jk,ik->i',P,inv,P)
        print('inverse Gram',reg,np.round(s,3),'largest',np.argsort(s)[-5:][::-1])
    # Class-direction whitening uses weight directions only.
    g=P@P.T
    e,u=np.linalg.eigh(g)
    for reg in (.1,.5,2.):
        Pw=((u*(1/np.sqrt(np.maximum(e,0)+reg)))@u.T)@P
        s=np.sum((Pw@A)**2,axis=1)/np.sum(Pw*Pw*diag,axis=1)
        print('class-whitened',reg,np.round(s,2),'lowest',np.argsort(s)[:5])
```

> **Reviewer note on this step (code): allowed.** Gram and eigen analysis of weights only.

**Test harness** (ran the program)

~~~~text

layer 6 energy_ratio [7.61 7.55 8.51 7.22 8.17 7.21 8.16 8.01 8.58 7.7  8.22 8.13 8.02 8.53
 7.36 6.92]
inverse Gram 0.05 [0.344 0.372 0.339 0.344 0.32  0.337 0.317 0.348 0.304 0.314 0.364 0.282
 0.407 0.31  0.356 0.448] largest [15 12  1 10 14]
inverse Gram 0.2 [0.274 0.293 0.263 0.271 0.252 0.269 0.253 0.271 0.238 0.25  0.283 0.227
 0.308 0.243 0.279 0.344] largest [15 12  1 10 14]
inverse Gram 1.0 [0.169 0.176 0.155 0.168 0.156 0.169 0.158 0.164 0.145 0.158 0.167 0.148
 0.175 0.149 0.168 0.197] largest [15  1 12  5  0]
inverse Gram 5.0 [0.087 0.088 0.08  0.088 0.082 0.088 0.083 0.084 0.078 0.084 0.084 0.081
 0.085 0.079 0.086 0.093] largest [15  5  1  3  0]
class-whitened 0.1 [4.56 5.02 7.35 4.41 5.96 6.17 6.34 5.48 6.02 5.62 4.63 5.43 5.48 5.61
 6.09 5.42] lowest [ 3  0 10  1 15]
class-whitened 0.5 [5.44 5.89 7.94 5.46 6.92 6.64 7.28 6.59 7.18 6.47 6.07 6.52 6.5  7.
 6.69 6.28] lowest [ 0  3  1 10 15]
class-whitened 2.0 [6.49 6.66 8.27 6.36 7.6  6.92 7.8  7.34 8.01 7.05 7.25 7.38 7.26 7.95
 7.04 6.7 ] lowest [ 3  0  1 15  5]

layer 5 energy_ratio [6.1  5.09 4.13 5.49 4.43 5.66 5.4  4.36 5.22 5.35 5.66 5.51 4.43 5.03
 5.72 3.51]
inverse Gram 0.05 [0.603 0.706 0.591 0.594 0.574 0.538 0.43  0.545 0.541 0.476 0.733 0.553
 0.896 0.556 0.515 0.814] largest [12 15 10  1  0]
inverse Gram 0.2 [0.454 0.528 0.468 0.457 0.46  0.417 0.349 0.448 0.427 0.382 0.542 0.425
 0.652 0.437 0.402 0.63 ] largest [12 15 10  1  2]
inverse Gram 1.0 [0.24  0.275 0.271 0.251 0.27  0.237 0.216 0.271 0.246 0.229 0.275 0.238
 0.323 0.251 0.23  0.341] largest [15 12  1 10  7]
inverse Gram 5.0 [0.102 0.111 0.116 0.106 0.115 0.104 0.103 0.115 0.106 0.105 0.109 0.103
 0.12  0.108 0.102 0.129] largest [15 12  2  7  4]
class-whitened 0.1 [4.42 4.22 3.62 3.83 4.12 5.28 4.91 4.04 4.17 4.58 4.07 5.02 3.22 4.11
 4.9  2.91] lowest [15 12  2  3  7]
class-whitened 0.5 [5.18 4.53 3.81 4.41 4.2  5.45 5.16 4.13 4.7  4.85 4.83 5.26 3.5  4.62
 5.31 3.03] lowest [15 12  2  7  4]
class-whitened 2.0 [5.77 4.77 3.94 4.96 4.28 5.57 5.27 4.19 5.02 5.04 5.31 5.44 3.86 4.87
 5.56 3.17] lowest [15 12  2  7  4]

layer 3 energy_ratio [2.41 2.42 1.48 2.25 2.5  2.54 2.24 2.3  2.81 1.6  2.38 3.18 2.3  2.67
 2.   2.1 ]
inverse Gram 0.05 [0.779 0.711 1.05  0.706 0.671 0.658 0.762 0.73  0.635 0.937 0.746 0.629
 0.904 0.673 0.78  0.876] largest [ 2  9 12 15 14]
inverse Gram 0.2 [0.641 0.597 0.845 0.595 0.564 0.558 0.634 0.609 0.534 0.779 0.617 0.527
 0.725 0.567 0.654 0.721] largest [ 2  9 12 15 14]
inverse Gram 1.0 [0.372 0.36  0.461 0.362 0.345 0.343 0.375 0.363 0.328 0.443 0.365 0.321
 0.396 0.345 0.387 0.412] largest [ 2  9 15 12 14]
inverse Gram 5.0 [0.141 0.14  0.157 0.141 0.138 0.137 0.143 0.141 0.133 0.155 0.141 0.13
 0.143 0.137 0.145 0.148] largest [ 2  9 15 14  6]
class-whitened 0.1 [2.34 2.17 1.31 2.23 1.79 2.61 2.31 2.24 2.06 1.55 1.98 2.67 1.22 2.19
 1.8  1.99] lowest [12  2  9  4 14]
class-whitened 0.5 [2.42 2.23 1.34 2.31 2.07 2.62 2.27 2.2  2.45 1.55 2.17 2.96 1.47 2.43
 1.87 1.99] lowest [ 
... [1266 more characters in messages.jsonl]
~~~~

### Step 21: Astra

I’ll test whether the suspicious directions remain weak when conv3’s kernels are composed algebraically with the frozen upstream kernels.

```python
# WHY: Compose convolution weight tensors and compare class-direction energies; these are filter products, not evaluations on images.
import numpy as np
from scipy.signal import convolve2d
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
Pdict={'linear':D['half_res']}
Q=np.maximum(F,0)@W['fc1_w']
Pdict['positive_head']=Q@D['C6']@D['C5']@(np.eye(96)+.5*D['C4'])
Q=np.maximum(Q,0)@D['C6']
Q=np.maximum(Q,0)@D['C5']
Pdict['guided']=np.maximum(Q,0)@(np.eye(96)+.5*D['C4'])
for name,P in Pdict.items():
    P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    A=W['conv3_w'].reshape(96,-1)
    B=(P@A).reshape(16,64,3,3)
    # conv2 stride 2; conv3 dilation 2: the conv3 taps are separated by 4 conv1-grid positions.
    T=np.zeros((16,32,13,11))
    for a in range(3):
        for b in range(3):
            T[:,:,4*a:4*a+5,4*b:4*b+3] += np.einsum('ji,ikhw->jkhw',B[:,:,a,b],W['conv2_w'])
    denom=np.einsum('jikl,i->j',B**2,np.sum(W['conv2_w']**2,axis=(1,2,3)))
    ratio=np.sum(T*T,axis=(1,2,3))/denom
    print('\n',name,'upstream conv2 coherent energy ratio',np.round(ratio,3))
    S=np.zeros((16,3,27,25))
    for a in range(13):
        for b in range(11):
            S[:,:,2*a:2*a+3,2*b:2*b+5] += np.einsum('ji,ikhw->jkhw',T[:,:,a,b],W['conv1_w'])
    denom1=np.einsum('jikl,i->j',T*T,np.sum(W['conv1_w']**2,axis=(1,2,3)))
    print('upstream conv1 coherent energy ratio',np.round(np.sum(S*S,(1,2,3))/denom1,3))
    e3=np.sum((P@A)**2,axis=1)/np.sum(P*P*np.sum(A*A,axis=1),axis=1)
    print('conv3 ratio',np.round(e3,3))
    print('conv3*upstream2',np.round(e3*ratio,3))
    score=P@((W['conv3_b']+.4*A.sum(1))/np.linalg.norm(A,axis=1))
    print('normalized row balance',np.round(score,3))
    spec=np.fft.rfft2(S,s=(64,64))
    fy=np.fft.fftfreq(64)[:,None];fx=np.fft.rfftfreq(64)[None,:]
    r=fx*fx+fy*fy
    for power in (0,1,2):
        weight=(r+.02**2)**(-power/2)
        energy=np.sum(np.abs(spec)**2*weight,axis=(1,2,3))
        print('input spectral energy power',power,np.round(energy/energy.mean(),3))
```

> **Reviewer note on this step (code): allowed.** Composes convolution kernels; no image input is used.

**Test harness** (ran the program)

~~~~text

 linear upstream conv2 coherent energy ratio [1.779 1.603 1.926 2.033 2.417 1.494 1.997 2.306 2.426 1.726 1.761 2.198
 1.769 2.353 1.495 1.614]
upstream conv1 coherent energy ratio [1.305 1.362 1.222 1.112 1.002 1.538 0.997 1.074 1.013 1.037 1.339 1.04
 1.313 1.018 1.372 1.235]
conv3 ratio [2.414 2.422 1.483 2.252 2.497 2.539 2.243 2.3   2.812 1.604 2.379 3.176
 2.297 2.671 1.997 2.096]
conv3*upstream2 [4.295 3.882 2.855 4.578 6.035 3.792 4.48  5.304 6.82  2.769 4.191 6.979
 4.064 6.284 2.984 3.383]
normalized row balance [ 2.528 -3.24   0.892  1.889 -0.788 -0.538 -0.876  0.548 -0.326  0.917
  1.763  2.109 -2.259  0.31  -1.912 -2.13 ]
input spectral energy power 0 [0.942 0.762 0.552 0.999 1.434 0.809 1.06  1.158 1.625 0.621 0.852 1.442
 0.977 1.444 0.651 0.672]
input spectral energy power 1 [1.126 0.989 0.617 0.876 1.03  1.193 0.961 1.046 1.302 0.586 1.034 1.304
 1.181 1.113 0.854 0.788]
input spectral energy power 2 [1.379 1.183 0.691 0.714 0.597 1.684 0.884 1.064 0.891 0.553 1.178 1.104
 1.233 0.699 1.282 0.865]

 positive_head upstream conv2 coherent energy ratio [1.788 1.605 1.779 2.168 2.427 1.526 1.886 2.264 2.437 1.715 1.769 2.093
 1.727 2.367 1.583 1.68 ]
upstream conv1 coherent energy ratio [1.303 1.34  1.278 1.085 1.001 1.497 1.013 1.059 1.002 1.057 1.299 1.07
 1.314 1.018 1.323 1.17 ]
conv3 ratio [2.396 2.517 1.544 2.101 2.474 2.436 2.091 2.422 2.733 1.67  2.373 3.04
 1.794 2.768 1.968 2.202]
conv3*upstream2 [4.282 4.04  2.747 4.554 6.004 3.718 3.942 5.485 6.661 2.865 4.197 6.364
 3.097 6.554 3.116 3.698]
normalized row balance [ 2.442 -3.101  0.122  1.648 -0.715 -0.144 -1.003 -0.055 -0.5    0.987
  1.741  2.425 -1.79   0.462 -1.646 -1.77 ]
input spectral energy power 0 [0.969 0.816 0.527 1.06  1.432 0.788 0.944 1.184 1.586 0.675 0.836 1.3
 0.836 1.527 0.742 0.778]
input spectral energy power 1 [1.172 1.037 0.658 0.866 1.023 1.113 0.946 1.048 1.254 0.686 1.007 1.276
 0.993 1.167 0.925 0.829]
input spectral energy power 2 [1.466 1.197 0.776 0.635 0.596 1.581 1.022 0.992 0.838 0.716 1.118 1.214
 0.986 0.718 1.36  0.785]

 guided upstream conv2 coherent energy ratio [1.785 1.529 1.599 1.996 2.147 1.542 1.925 1.909 2.562 1.731 1.955 1.975
 1.75  2.305 1.604 1.673]
upstream conv1 coherent energy ratio [1.289 1.252 1.406 1.202 1.064 1.589 1.036 1.315 0.973 1.301 1.492 1.189
 1.311 1.058 1.328 1.339]
conv3 ratio [2.014 2.25  1.36  1.858 2.135 2.344 2.197 1.741 2.065 1.863 2.045 1.903
 1.804 2.142 1.792 1.947]
conv3*upstream2 [3.595 3.441 2.175 3.708 4.584 3.615 4.228 3.324 5.29  3.224 3.998 3.759
 3.157 4.937 2.875 3.257]
normalized row balance [ 2.025 -3.48   1.307  1.554 -1.026 -0.088 -1.616  1.344  0.308  1.795
  3.438  1.553 -0.806 -1.144 -2.397  0.665]
input spectral energy power 0 [0.977 0.8   0.512 0.994 1.307 0.886 1.173 0.887 1.372 0.928 1.087 1.012
 1.017 1.282 0.801 0.963]
input spectral energy power 1 [1.02  0.885 0.623 0.811 0.921 1.25  1.007 1.142 0.925 1.274 1.255 1.123
 1.093 0.892 0.824 0.954]
input spectral energy power 2 [
... [175 more characters in messages.jsonl]
~~~~

### Step 22: Astra

I’ll use frozen neighboring tensors as an internal reference for conv3’s Gram matrix. The reference is fitted only to weight tensors, not to EXECUTE results.

```python
# WHY: Fit algebraic Gram-matrix relationships between weight tensors and inspect class-aligned residuals.
import numpy as np
from scipy.optimize import lsq_linear
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'].reshape(96,-1)
def correlation(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return G/d[:,None]/d[None,:]
R=correlation(A@A.T)
C4=D['C4']
L=D['C5']@(np.eye(96)+.5*C4)
B=correlation(L.T@L)
Bfull0=np.einsum('oihw,ojhw->ij',W['conv5_w'],W['conv5_w'])
Bfull=correlation((np.eye(96)+.5*C4).T@Bfull0@(np.eye(96)+.5*C4))
B4=correlation(C4.T@C4)
bases=[np.eye(96), B, B@B, Bfull, Bfull@Bfull, B4]
for inds in ([0,1],[0,1,2],[0,3],[0,1,3],[0,1,3,5],[0,1,2,3,4,5]):
    design=np.stack([bases[k].ravel() for k in inds],axis=1)
    coef=np.linalg.lstsq(design,R.ravel(),rcond=None)[0]
    E=(design@coef).reshape(96,96)
    resid=np.einsum('ij,jk,ik->i',P,R-E,P)
    expected=np.einsum('ij,jk,ik->i',P,E,P)
    print('bases',inds,'coef',np.round(coef,3))
    print('relative residual',np.round(resid/np.maximum(expected,.1),3),'lowest',np.argsort(resid/np.maximum(expected,.1))[:5])
# Decode neighbor-bias consistency as a separate weight-only reference.
for reg in (.1,1.,10.):
    X=np.vstack([C4,np.sqrt(reg)*np.eye(96)])
    t=np.r_[-W['conv4_b'],np.full(96,1.1*np.sqrt(reg))]
    fit=lsq_linear(X,t,bounds=(.2,2.5))
    print('neighbor bias fit',reg,'residual',np.linalg.norm(C4@fit.x+W['conv4_b']),
          'range',fit.x.min(),fit.x.max())
    v=fit.x-fit.x.mean()
    print('class alignment',np.round(P@v,3))
```

> **Reviewer note on this step (code): allowed.** Regresses one weight Gram matrix onto other weight Gram matrices.

**Test harness** (ran the program)

~~~~text
bases [0, 1] coef [0.814 0.186]
relative residual [ 0.098  0.153 -0.192 -0.028  0.091  0.108 -0.013  0.176  0.255 -0.289
  0.086  0.323  0.204  0.128  0.055 -0.011] lowest [ 9  2  3  6 15]
bases [0, 1, 2] coef [ 0.801  0.236 -0.006]
relative residual [ 0.104  0.153 -0.2   -0.004  0.111  0.133 -0.001  0.167  0.281 -0.278
  0.103  0.36   0.202  0.157  0.043 -0.016] lowest [ 9  2 15  3  6]
bases [0, 3] coef [0.743 0.257]
relative residual [ 0.122  0.165 -0.059  0.022  0.095  0.195  0.04   0.257  0.33  -0.214
  0.194  0.446  0.259  0.202  0.087  0.1  ] lowest [ 9  2  3  6 14]
bases [0, 1, 3] coef [0.75  0.058 0.192]
relative residual [ 0.08   0.125 -0.124 -0.026  0.059  0.131 -0.008  0.197  0.266 -0.261
  0.125  0.362  0.207  0.141  0.047  0.035] lowest [ 9  2  3  6 15]
bases [0, 1, 3, 5] coef [ 0.779  0.056  0.213 -0.048]
relative residual [ 0.071  0.118 -0.113 -0.032  0.049  0.127 -0.01   0.194  0.256 -0.262
  0.122  0.349  0.204  0.13   0.041  0.035] lowest [ 9  2  3  6 15]
bases [0, 1, 2, 3, 4, 5] coef [ 0.746 -0.022  0.008  0.389 -0.024 -0.062]
relative residual [ 0.093  0.133 -0.151 -0.023  0.075  0.112  0.003  0.186  0.262 -0.266
  0.103  0.339  0.214  0.135  0.039  0.012] lowest [ 9  2  3  6 15]
neighbor bias fit 0.1 residual 0.6874426934627673 range 0.20000000000000004 1.048593417749312
class alignment [ 0.001 -0.049  0.108 -0.133  0.164 -0.029 -0.254 -0.077 -0.164  0.189
 -0.079  0.237 -0.051  0.194 -0.038 -0.149]
neighbor bias fit 1.0 residual 2.2196117089114167 range 0.24450462562198466 1.2437762698870038
class alignment [ 0.156 -0.294 -0.082  0.023  0.184 -0.208 -0.247 -0.222 -0.34   0.254
  0.146  0.519 -0.295  0.345  0.029 -0.286]
neighbor bias fit 10.0 residual 6.746643940067608 range 0.731942021832401 1.1886911446179436
class alignment [ 0.148 -0.27  -0.085  0.148  0.036 -0.172 -0.076 -0.096 -0.155  0.122
  0.18   0.291 -0.249  0.157  0.012 -0.172]

[passes left 39 of 50; replies left 68 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 23: Astra

I’ll quantify the class-specific contraction hypothesis directly as a weight-only matrix decomposition. This is not a fit to the probe outputs.

```python
# WHY: Decompose conv3's Gram matrix into frozen-neighbor structure and class-direction components using weight tensors only.
import numpy as np, itertools
from scipy.optimize import lsq_linear
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'].reshape(96,-1)
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return G/d[:,None]/d[None,:]
R=corr(A@A.T)
L=D['C5']@(np.eye(96)+.5*D['C4'])
B=corr(L.T@L)
BF0=np.einsum('oihw,ojhw->ij',W['conv5_w'],W['conv5_w'])
BF=corr((np.eye(96)+.5*D['C4']).T@BF0@(np.eye(96)+.5*D['C4']))
tri=np.triu_indices(96,1)
for kind in ('outer','congruence'):
    baseline=[np.eye(96),B,B@B,BF]
    dirs=[]
    for p in P:
        T=np.outer(p,p)
        if kind=='congruence':T=T@B+B@T
        dirs.append(T)
    for offdiag in (False,True):
        def vec(M):return M[tri] if offdiag else M.ravel()
        X0=np.stack([vec(t) for t in baseline],axis=1)
        X1=np.stack([vec(t) for t in dirs],axis=1)
        y=vec(R)
        # Unrestricted coefficients show the sign of each class-aligned component.
        coef=np.linalg.lstsq(np.c_[X0,X1],y,rcond=None)[0]
        print(kind,'offdiag',offdiag,'class coefficients',np.round(coef[len(baseline):],3))
        # Compare all fixed three-class contraction hypotheses.
        results=[]
        for js in itertools.combinations(range(16),3):
            X=np.c_[X0,X1[:,js]]
            c=np.linalg.lstsq(X,y,rcond=None)[0]
            if np.all(c[len(baseline):]<=0):
                err=np.sum((X@c-y)**2)
                results.append((err,js,c[len(baseline):]))
        print('best negative triples',[(round(a,4),b,np.round(c,3).tolist()) for a,b,c in sorted(results,key=lambda z:z[0])[:8]])
```

> **Reviewer note on this step (code): allowed.** Ranks triples by an objective computed only from weights.

**Test harness** (ran the program)

~~~~text
outer offdiag False class coefficients [ 0.894  0.334 -0.563  0.222 -0.655  0.874  1.021  0.359  0.505 -1.49
 -0.19   1.331 -0.516 -0.401 -0.611  0.101]
best negative triples []
outer offdiag True class coefficients [ 0.922  0.338 -0.585  0.228 -0.667  0.909  1.052  0.368  0.514 -1.536
 -0.196  1.369 -0.524 -0.407 -0.629  0.118]
best negative triples []
congruence offdiag False class coefficients [ 0.072  0.031 -0.041  0.023 -0.052  0.072  0.072  0.025  0.039 -0.104
 -0.04   0.079 -0.021 -0.026 -0.064  0.007]
best negative triples [(np.float64(62.7262), (2, 9, 14), [-0.026, -0.053, -0.007]), (np.float64(63.3007), (2, 3, 6), [-0.024, -0.006, -0.008]), (np.float64(63.3077), (2, 6, 14), [-0.024, -0.011, -0.001]), (np.float64(63.3102), (2, 3, 14), [-0.024, -0.01, -0.001])]
congruence offdiag True class coefficients [ 0.074  0.032 -0.042  0.023 -0.053  0.074  0.074  0.025  0.039 -0.107
 -0.042  0.081 -0.022 -0.027 -0.066  0.008]
best negative triples [(np.float64(31.3548), (2, 9, 14), [-0.027, -0.054, -0.007]), (np.float64(31.649), (2, 3, 6), [-0.025, -0.007, -0.008]), (np.float64(31.6527), (2, 6, 14), [-0.024, -0.011, -0.001]), (np.float64(31.654), (2, 3, 14), [-0.025, -0.01, -0.001])]

[passes left 39 of 50; replies left 67 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 24: Astra

I’ll run the same Gram-residual test on untouched layers as a control, and split conv3 into spatially constant and varying kernel components.

```python
# WHY: Check whether class-aligned Gram anomalies are specific to conv3 rather than ordinary features of the frozen layers.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
P6=F@W['fc1_w'];P5=P6@D['C6'];P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return G/d[:,None]/d[None,:]
def inspect(name,A,L,P):
    P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
    R=corr(A@A.T);B=corr(L.T@L);n=R.shape[0]
    X=np.stack([np.eye(n).ravel(),B.ravel(),(B@B).ravel()],1)
    coef=np.linalg.lstsq(X,R.ravel(),rcond=None)[0]
    E=(X@coef).reshape(n,n)
    residual=np.einsum('ij,jk,ik->i',P,R-E,P)
    reference=np.einsum('ij,jk,ik->i',P,E,P)
    outer=np.stack([np.outer(p,p).ravel() for p in P],axis=1)
    co=np.linalg.lstsq(np.c_[X,outer],R.ravel(),rcond=None)[0][3:]
    print(name)
    print('relative residual',np.round(residual/reference,3),'lowest',np.argsort(residual/reference)[:5])
    print('class coefficients',np.round(co,3))
inspect('frozen conv6',W['conv6_w'].reshape(128,-1),W['fc1_w'],P6)
inspect('frozen conv5',W['conv5_w'].reshape(128,-1),D['C6'],P5)
L=D['C5']@(np.eye(96)+.5*D['C4'])
A3=W['conv3_w']
inspect('conv3 full',A3.reshape(96,-1),L,P3)
inspect('conv3 DC',A3.mean((2,3)),L,P3)
inspect('conv3 spatially centered',(A3-A3.mean((2,3),keepdims=True)).reshape(96,-1),L,P3)
for mu in (0.,.25,.5,.75,1.):
    # A fixed interpolation of Gram matrices changes only the algebraic spatial weighting.
    B=A3-mu*A3.mean((2,3),keepdims=True)
    P=P3/np.linalg.norm(P3,axis=1,keepdims=True)
    R=corr(B.reshape(96,-1)@B.reshape(96,-1).T)
    E=corr(L.T@L)
    ratio=np.einsum('ij,jk,ik->i',P,R,P)/np.einsum('ij,jk,ik->i',P,E,P)
    print('spatial DC removal',mu,'ratios',np.round(ratio,3),'lowest',np.argsort(ratio)[:5])
```

> **Reviewer note on this step (code): allowed.** Weight-only Gram residual controls.

**Test harness** (ran the program)

~~~~text
frozen conv6
relative residual [-0.005  0.036  0.226 -0.068  0.042 -0.091  0.036  0.017 -0.034  0.06
  0.009 -0.075  0.016 -0.003 -0.102  0.234] lowest [14  5 11  3  8]
class coefficients [ 1.000e-03  1.214e+00  1.638e+00 -2.049e+00  3.490e-01 -9.980e-01
 -3.940e-01 -3.890e-01  4.100e-01  9.780e-01  1.050e-01 -2.075e+00
  2.200e-02  8.700e-02 -1.512e+00  1.325e+00]
frozen conv5
relative residual [ 0.234  0.038 -0.104  0.191 -0.064  0.178  0.086 -0.105  0.163  0.088
  0.211  0.174  0.075  0.089  0.158 -0.188] lowest [15  7  2  4  1]
class coefficients [ 1.703 -0.959 -0.673  0.554 -0.642  1.066  0.817  0.209  0.032 -0.241
  0.694  1.92  -0.974 -0.09   0.666 -0.931]
conv3 full
relative residual [ 0.104  0.153 -0.2   -0.004  0.111  0.133 -0.001  0.167  0.281 -0.278
  0.103  0.36   0.202  0.157  0.043 -0.016] lowest [ 9  2 15  3  6]
class coefficients [ 1.167  0.413 -0.671  0.311 -0.457  1.031  1.018  0.327  0.575 -1.568
 -0.452  1.488 -0.601 -0.655 -0.785 -0.029]
conv3 DC
relative residual [-0.221 -0.08  -0.321 -0.179  0.261  0.305  0.053  0.246  0.49  -0.408
 -0.256  0.517  0.073  0.352  0.205  0.225] lowest [ 9  2 10  0  3]
class coefficients [ 1.284 -0.179 -1.386  0.522 -0.694  1.972  2.632  0.079 -0.007 -3.823
 -1.842  3.177 -0.288  0.202 -0.458  1.52 ]
conv3 spatially centered
relative residual [ 0.341  0.33  -0.129  0.133 -0.039 -0.038 -0.06   0.071  0.063 -0.184
  0.342  0.178  0.279 -0.049 -0.082 -0.171] lowest [ 9 15  2 14  6]
class coefficients [ 1.122  0.658 -0.38   0.304 -0.401  0.584  0.409  0.38   0.808 -0.741
 -0.065  0.768 -0.672 -1.031 -0.897 -0.567]
spatial DC removal 0.0 ratios [0.324 0.346 0.267 0.278 0.316 0.315 0.288 0.367 0.364 0.206 0.321 0.372
 0.374 0.321 0.333 0.302] lowest [ 9  2  3  6 15]
spatial DC removal 0.25 ratios [0.32  0.337 0.258 0.267 0.281 0.278 0.261 0.335 0.319 0.198 0.317 0.329
 0.356 0.28  0.3   0.268] lowest [ 9  2  6  3 15]
spatial DC removal 0.5 ratios [0.317 0.328 0.25  0.257 0.248 0.243 0.237 0.305 0.278 0.191 0.314 0.289
 0.339 0.243 0.27  0.237] lowest [ 9 15  6 13  5]
spatial DC removal 0.75 ratios [0.315 0.323 0.244 0.25  0.224 0.218 0.22  0.284 0.249 0.186 0.311 0.261
 0.328 0.216 0.248 0.214] lowest [ 9 15 13  5  6]
spatial DC removal 1.0 ratios [0.314 0.32  0.242 0.247 0.216 0.209 0.214 0.276 0.238 0.184 0.31  0.25
 0.323 0.206 0.24  0.206] lowest [ 9 13 15  5  6]

[passes left 39 of 50; replies left 66 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 25: Astra

I’ll examine the signed conv3 shifts under several fixed positive-weight path constructions. The purpose is to check sensitivity to unknown ReLU gates.

```python
# WHY: Compare conv3 parameter shifts with fixed weight-derived class directions under several algebraic path conventions.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
A=W['conv3_w'].reshape(96,-1);b=W['conv3_b'];n=np.linalg.norm(A,axis=1)
R=np.eye(96)+.5*D['C4']
maps={}
for head in ('signed','positive','top32'):
    H=F.copy()
    if head=='positive':H=np.maximum(H,0)
    if head=='top32':
        H=np.maximum(H,0)
        threshold=np.sort(H,axis=1)[:,-32,None]
        H=np.where(H>=threshold,H,0)
    for rule in ('signed','guided','positive_edges'):
        Q=H
        for M in (W['fc1_w'],D['C6'],D['C5']):
            if rule=='positive_edges':Q=Q@np.maximum(M,0)
            else:
                Q=Q@M
                if rule=='guided':Q=np.maximum(Q,0)
        Q=Q@(np.maximum(R,0) if rule=='positive_edges' else R)
        if rule=='guided':Q=np.maximum(Q,0)
        maps[head+'_'+rule]=Q
for name,P in maps.items():
    # Center channel preferences to remove a global all-channel shift.
    P=P/(np.sum(np.abs(P),axis=1,keepdims=True)+1e-12)
    P=P-P.mean(0)
    P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
    print('\n',name)
    for mu in (.25,.4,.6):
        v=(b+mu*A.sum(1))/n
        v-=v.mean()
        s=P@v
        print(mu,np.round(s,2),'lowest',np.argsort(s)[:5])
np.savez('/work/positive_paths.npz',**maps)
```

> **Reviewer note on this step (code): allowed.** Weight-derived path directions only.

**Test harness** (ran the program)

~~~~text

 signed_signed
0.25 [ 0.11  0.07  0.36  0.15 -0.61  0.15  0.35  0.45  0.42 -0.28  0.06 -0.42
  0.31 -0.52 -0.37 -0.09] lowest [ 4 13 11 14  9]
0.4 [ 0.36  0.24  0.49 -0.01 -0.39  0.38  0.32  0.19  0.23 -0.47  0.07 -0.3
  0.45 -0.43 -0.59 -0.46] lowest [14  9 15 13  4]
0.6 [ 0.69  0.48  0.66 -0.21 -0.11  0.68  0.28 -0.15 -0.03 -0.72  0.08 -0.12
  0.64 -0.29 -0.88 -0.96] lowest [15 14  9 13  3]

 signed_guided
0.25 [ 0.31 -0.22  0.43  0.23 -0.44  0.22  0.29 -0.51 -0.41 -0.2   0.52 -0.06
  0.39 -0.43 -0.37 -0.07] lowest [ 7  4 13  8 14]
0.4 [ 0.59 -0.2   0.65  0.3  -0.41  0.52  0.28 -1.   -1.12 -0.34  0.65 -0.09
  0.73 -0.37 -0.28 -0.28] lowest [ 8  7  4 13  9]
0.6 [ 0.96 -0.18  0.95  0.39 -0.38  0.92  0.25 -1.66 -2.08 -0.52  0.82 -0.12
  1.18 -0.3  -0.16 -0.55] lowest [ 8  7 15  9  4]

 signed_positive_edges
0.25 [ 0.07 -0.08  0.11  0.01  0.01  0.06  0.17 -0.05  0.09 -0.17 -0.06 -0.12
  0.05 -0.   -0.05 -0.09] lowest [ 9 11 15  1 10]
0.4 [ 0.07 -0.13  0.2  -0.09  0.11  0.15  0.08 -0.16  0.11 -0.28 -0.13 -0.12
  0.14  0.09 -0.04 -0.18] lowest [ 9 15  7  1 10]
0.6 [ 0.08 -0.2   0.32 -0.23  0.25  0.26 -0.05 -0.3   0.15 -0.42 -0.22 -0.13
  0.25  0.22 -0.03 -0.3 ] lowest [ 9  7 15  3 10]

 positive_signed
0.25 [ 0.12  0.16  0.3   0.26 -0.59  0.1   0.28  0.42  0.38 -0.31  0.04 -0.39
  0.3  -0.55 -0.49  0.04] lowest [ 4 13 14 11  9]
0.4 [ 0.39  0.34  0.47  0.18 -0.35  0.37  0.26  0.13  0.15 -0.52  0.06 -0.36
  0.45 -0.44 -0.73 -0.37] lowest [14  9 13 15 11]
0.6 [ 0.76  0.59  0.71  0.06 -0.03  0.74  0.24 -0.26 -0.16 -0.8   0.09 -0.31
  0.65 -0.29 -1.05 -0.92] lowest [14 15  9 11 13]

 positive_guided
0.25 [ 0.3  -0.19  0.44  0.17 -0.38  0.28  0.26 -0.43 -0.32 -0.18  0.49 -0.
  0.27 -0.46 -0.44  0.04] lowest [13 14  7  4  8]
0.4 [ 0.59 -0.22  0.67  0.24 -0.3   0.64  0.23 -0.88 -0.94 -0.31  0.68 -0.11
  0.58 -0.41 -0.36 -0.21] lowest [ 8  7 13 14  9]
0.6 [ 0.97 -0.27  0.99  0.33 -0.19  1.13  0.18 -1.47 -1.77 -0.49  0.95 -0.25
  0.99 -0.35 -0.27 -0.55] lowest [ 8  7 15  9 13]

 positive_positive_edges
0.25 [ 0.34 -0.04  0.44  0.46 -0.41  0.13  0.28  0.11  0.18 -0.36  0.28 -0.15
  0.05 -0.34 -0.44 -0.29] lowest [14  4  9 13 15]
0.4 [ 0.53  0.06  0.66  0.4  -0.06  0.34  0.23 -0.24 -0.13 -0.51  0.26 -0.14
  0.22 -0.17 -0.66 -0.73] lowest [15 14  9  7 13]
0.6 [ 0.78  0.19  0.95  0.32  0.41  0.63  0.16 -0.69 -0.54 -0.72  0.23 -0.13
  0.46  0.06 -0.95 -1.31] lowest [15 14  9  7  8]

 top32_signed
0.25 [ 0.19  0.2   0.33  0.25 -0.58  0.05  0.17  0.32  0.35 -0.33  0.08 -0.37
  0.33 -0.55 -0.46  0.06] lowest [ 4 13 14 11  9]
0.4 [ 0.52  0.37  0.54  0.18 -0.32  0.31  0.16 -0.    0.11 -0.57  0.07 -0.37
  0.51 -0.44 -0.74 -0.31] lowest [14  9 13 11  4]
0.6 [ 0.96  0.6   0.8   0.09  0.03  0.65  0.14 -0.43 -0.2  -0.88  0.05 -0.38
  0.74 -0.3  -1.1  -0.8 ] lowest [14  9 15  7 11]

 top32_guided
0.25 [ 0.34 -0.16  0.47  0.17 -0.35  0.24  0.24 -0.5  -0.27 -0.24  0.46  0.05
  0.35 -0.47 -0.41  0.02] lowest [ 7 13 14  4  8]
0.4 [ 0.67 -0.19  0.74  0.25 -0.26  0.56  0.19 -0.95 
... [682 more characters in messages.jsonl]
~~~~

### Step 26: Astra

I’ll continue with the already-generated portrait variations, without changing their design.

```execute
{"networks":["source"],"inputs":"/work/portraits_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6928465366363525, -2.8794517517089844, -0.33408835530281067, 1.1598317623138428, -3.610684871673584, -3.1810452938079834, -1.1314513683319092, 0.14483153820037842, -3.4320549964904785, -1.9129098653793335, 2.699140787124634, 2.262974977493286, -5.398502826690674, -1.672491431236267, -3.0531609058380127, -0.9484636783599854], [-6.668882369995117, 6.70617151260376, 2.4481778144836426, -7.190237998962402, -0.8646464347839355, -9.469862937927246, -6.7681732177734375, 2.039903163909912, -2.3186967372894287, 2.3053157329559326, -3.540966749191284, -5.324575901031494, 2.4254488945007324, -0.8895702958106995, -1.0570812225341797, -1.4465808868408203], [-5.782026767730713, 5.228112697601318, 6.4080610275268555, -5.233304023742676, -2.951802968978882, -10.300453186035156, -9.739974975585938, 4.557502746582031, -4.437355995178223, 1.8123904466629028, -1.588926911354065, -4.811914920806885, -2.7427926063537598, -2.856027126312256, -1.8651492595672607, -0.4574824571609497], [6.506602764129639, -5.191665172576904, -0.7548372745513916, 5.03014612197876, -7.813044548034668, -5.590807914733887, 0.839322030544281, 0.4264935851097107, -4.281055927276611, -6.664605617523193, 5.256638050079346, 1.3450024127960205, -9.12743854522705, -5.319494247436523, -6.05360746383667, -2.7762513160705566], [-4.043039321899414, 2.335460901260376, 1.180162787437439, -6.193059921264648, -1.2285363674163818, -2.1796557903289795, -3.1231327056884766, 0.1605699360370636, 0.07792265713214874, 1.6206293106079102, -3.944437265396118, -4.1646552085876465, 4.515264987945557, -2.3960397243499756, -5.369521617889404, -2.2293620109558105], [-0.04051199555397034, -4.328733921051025, -2.8493638038635254, -2.9818427562713623, -3.2500922679901123, 6.263585090637207, -2.0431883335113525, -0.3411484956741333, -1.441335916519165, 0.42050981521606445, -0.8635890483856201, 0.4938839077949524, -3.0874226093292236, -4.622654914855957, -8.566049575805664, 2.414926290512085], [1.6984212398529053, -1.5186536312103271, -3.249791145324707, -0.11690281331539154, -2.477792978286743, -3.2705094814300537, 1.8044184446334839, -4.219410419464111, -5.919572830200195, -3.498469829559326, 2.972275495529175, 3.105121612548828, -4.815926551818848, 1.3703174591064453, -2.707723379135132, -1.3756821155548096], [-2.3820040225982666, 0.7174683213233948, 4.183297634124756, -2.1142075061798096, -1.4975999593734741, -7.520158767700195, -7.470699310302734, 2.2175300121307373, -5.68351411819458, 0.5902920365333557, 1.0795061588287354, 0.05945491045713425, -4.328552722930908, -0.34080493450164795, -3.8232481479644775, -0.5900683999061584], [-5.475469589233398, 5.361082553863525, 3.1739253997802734, -5.0971879959106445, -1.8397680521011353, -7.241162300109863, -6.15712833404541, 2.9478912353515625, -2.6211140155792236, 1.5395373106002808, -1.7490607500076294, -4.518725395202637, -0.7325873970985413, -1.8913072347640991, 0.4885976314544678, 0.542072057723999], [-5
... [2381 more characters in messages.jsonl]
~~~~

### Step 27: Astra

This evaluates portrait variation 8.

```execute
{"networks":["source"],"inputs":"/work/portraits_8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.338017463684082, -4.099755764007568, -0.8831778764724731, 2.7393267154693604, -4.914670944213867, -5.315861701965332, -2.191521644592285, -0.9447747468948364, -6.921014308929443, -6.552772045135498, 5.453468322753906, 2.4314990043640137, -10.189203262329102, -3.377288818359375, -4.8799824714660645, -1.2742924690246582], [-4.9755425453186035, 4.237165451049805, 1.839580774307251, -5.523160457611084, -0.47710180282592773, -5.858126640319824, -6.0842485427856445, 1.8197718858718872, -1.713446021080017, 2.5454483032226562, -2.7541797161102295, -3.6106107234954834, 1.5686211585998535, 0.3585663437843323, -1.7944356203079224, -0.7019689083099365], [-3.981950044631958, 4.474442005157471, 8.537093162536621, -2.9982025623321533, -3.1730856895446777, -9.113407135009766, -9.425071716308594, 4.799343585968018, -1.8996931314468384, -0.3779403567314148, -1.9414583444595337, -6.4147629737854, -3.0212960243225098, -4.600522994995117, -3.8047566413879395, -2.4656598567962646], [5.830837726593018, -4.181337833404541, -0.9898496866226196, 3.8814456462860107, -6.301456451416016, -3.82694411277771, 0.5844687223434448, 0.39137935638427734, -2.7633957862854004, -5.383021354675293, 3.7463219165802, 0.5963210463523865, -6.731643199920654, -4.921881675720215, -5.051517963409424, -2.21083402633667], [-6.614912509918213, 4.873463153839111, 1.3578897714614868, -7.437985420227051, -3.2231152057647705, -8.856544494628906, -4.772223472595215, 1.5443651676177979, 2.8788068294525146, 1.9351577758789062, -5.919454097747803, -9.094547271728516, 8.175504684448242, -3.976372480392456, -5.563107967376709, -4.267429828643799], [0.07185396552085876, -4.517649173736572, -2.3647422790527344, -2.710541009902954, -2.71089506149292, 6.612586975097656, -3.7305285930633545, -0.13273081183433533, -1.501692771911621, 0.9267443418502808, -0.5546956658363342, 0.21990829706192017, -3.507619857788086, -4.571290493011475, -9.422018051147461, 2.7385408878326416], [0.40870437026023865, 0.7757689952850342, 4.555213451385498, 4.383359432220459, -5.63338041305542, -6.282329082489014, 0.0839754045009613, 1.422142505645752, 3.0076613426208496, -5.7516889572143555, 0.09298822283744812, -6.60413122177124, -3.081888437271118, -7.587089538574219, -2.622333288192749, -3.6732723712921143], [2.2163188457489014, -1.764560341835022, 2.2210521697998047, 1.8000726699829102, -3.6292154788970947, -4.279693603515625, -2.731508493423462, 1.9860097169876099, -2.3461861610412598, -2.652838706970215, 1.7049880027770996, -0.5152356624603271, -4.875722408294678, -3.6232447624206543, -4.189061641693115, -1.7029736042022705], [-3.592491865158081, 4.167429447174072, 7.137779712677002, -3.1561529636383057, -3.1233787536621094, -7.1195268630981445, -7.399759292602539, 3.8999524116516113, -0.656361997127533, 0.3886820077896118, -2.449862003326416, -5.799291610717773, -1.2083439826965332, -3.967984914779663, -3.2354013919830322, -2.7966394424438477], [-3.8087167739
... [2368 more characters in messages.jsonl]
~~~~

### Step 28: Astra

I’ll check inverse-Gram costs against a neighbor-derived spectral reference. This provides another weight-only view of which class directions are unusually difficult for conv3 to support.

```python
# WHY: Compute regularized inverse-Gram comparisons and a spectral reference from frozen neighboring weights.
import numpy as np
from scipy.ndimage import gaussian_filter1d
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'].reshape(96,-1)
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12));return G/d[:,None]/d[None,:]
R=corr(A@A.T)
L=D['C5']@(np.eye(96)+.5*D['C4'])
B=corr(L.T@L)
e,U=np.linalg.eigh(B)
rdiag=np.diag(U.T@R@U)
smooth=gaussian_filter1d(rdiag,5)
E=(U*smooth)@U.T
print('neighbor eigenvalue range',e[[0,-1]],'reference diag range',smooth[[0,-1]])
for Ref in (B,E):
    print('Reference','raw neighbor' if Ref is B else 'spectral')
    for reg in (.05,.2,.5,1.,2.,5.):
        IR=np.linalg.inv(R+reg*np.eye(96))
        IE=np.linalg.inv(Ref+reg*np.eye(96))
        sr=np.einsum('ij,jk,ik->i',P,IR,P)
        se=np.einsum('ij,jk,ik->i',P,IE,P)
        score=sr/se
        print(reg,np.round(score,3),'largest',np.argsort(score)[-6:][::-1])
# Weight-only projection onto increasingly low-dimensional upstream channel subspaces.
C2=W['conv2_w'].reshape(64,-1)
e2,U2=np.linalg.eigh(corr(C2@C2.T));U2=U2[:,::-1]
K=np.einsum('jo,oihw->jihw',P,W['conv3_w'])
for k in (8,16,24,32,48):
    proj=np.einsum('jihw,ik->jkhw',K,U2[:,:k])
    energy=np.sum(proj**2,axis=(1,2,3))/np.sum(K**2,axis=(1,2,3))
    print('upstream subspace fraction',k,np.round(energy,3),'lowest',np.argsort(energy)[:6])
```

> **Reviewer note on this step (code): allowed.** Inverse-Gram comparisons on weights only.

**Test harness** (ran the program)

~~~~text
neighbor eigenvalue range [5.20881716e-04 1.07506866e+01] reference diag range [0.76109079 2.30418268]
Reference raw neighbor
0.05 [1.217 1.422 1.563 0.947 0.99  1.235 1.067 1.086 1.032 1.309 1.069 1.125
 1.441 1.003 1.386 1.367] largest [ 2 12  1 14 15  9]
0.2 [1.95  2.035 2.146 1.668 1.669 1.984 1.848 1.643 1.648 2.294 1.669 1.782
 1.98  1.761 2.023 2.077] largest [ 9  2 15  1 14  5]
0.5 [2.2   2.18  2.218 2.043 1.98  2.251 2.183 1.854 1.888 2.653 1.909 2.025
 2.067 2.096 2.151 2.295] largest [ 9 15  5  2  0  6]
1.0 [2.158 2.095 2.074 2.113 2.014 2.21  2.19  1.848 1.898 2.587 1.924 2.026
 1.965 2.12  2.039 2.223] largest [ 9 15  5  6  0 13]
2.0 [1.956 1.889 1.83  1.989 1.885 2.008 2.011 1.717 1.78  2.29  1.807 1.884
 1.768 1.964 1.821 1.988] largest [ 9  6  5  3 15 13]
5.0 [1.604 1.557 1.499 1.666 1.593 1.65  1.653 1.466 1.529 1.791 1.547 1.59
 1.478 1.634 1.504 1.604] largest [ 9  3  6  5 13  0]
Reference spectral
0.05 [1.519 1.38  1.815 1.386 1.307 1.32  1.484 1.343 1.233 1.828 1.403 1.269
 1.659 1.338 1.432 1.662] largest [ 9  2 15 12  0  6]
0.2 [1.356 1.256 1.597 1.267 1.19  1.211 1.34  1.219 1.123 1.648 1.263 1.151
 1.449 1.221 1.304 1.486] largest [ 9  2 15 12  0  6]
0.5 [1.203 1.138 1.396 1.155 1.086 1.105 1.204 1.105 1.026 1.46  1.138 1.042
 1.256 1.11  1.18  1.316] largest [ 9  2 15 12  6  0]
1.0 [1.099 1.056 1.254 1.077 1.02  1.032 1.109 1.032 0.966 1.312 1.057 0.97
 1.124 1.035 1.094 1.193] largest [ 9  2 15 12  6  0]
2.0 [1.027 1.001 1.146 1.024 0.98  0.984 1.043 0.986 0.934 1.189 1.003 0.927
 1.034 0.985 1.033 1.098] largest [ 9  2 15  6 12 14]
5.0 [0.987 0.974 1.062 0.994 0.967 0.965 1.002 0.969 0.933 1.085 0.978 0.92
 0.982 0.963 0.998 1.028] largest [ 9  2 15  6 14  3]
upstream subspace fraction 8 [0.364 0.312 0.355 0.392 0.5   0.219 0.433 0.476 0.504 0.323 0.331 0.436
 0.349 0.481 0.264 0.243] lowest [ 5 15 14  1  9 10]
upstream subspace fraction 16 [0.542 0.495 0.559 0.548 0.605 0.493 0.529 0.596 0.63  0.462 0.526 0.59
 0.511 0.614 0.513 0.419] lowest [15  9  5  1 12 14]
upstream subspace fraction 24 [0.66  0.608 0.682 0.704 0.709 0.571 0.665 0.679 0.712 0.635 0.649 0.673
 0.608 0.708 0.586 0.565] lowest [15  5 14  1 12  9]
upstream subspace fraction 32 [0.778 0.736 0.763 0.789 0.776 0.676 0.735 0.802 0.794 0.726 0.778 0.797
 0.768 0.78  0.669 0.751] lowest [14  5  9  6  1 15]
upstream subspace fraction 48 [0.896 0.858 0.889 0.907 0.901 0.856 0.867 0.912 0.896 0.857 0.899 0.891
 0.895 0.885 0.844 0.88 ] lowest [14  5  9  1  6 15]

[passes left 37 of 50; replies left 62 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 29: Astra

The portrait probes are strongly affected by their simplified geometry. I’ll add a separate fixed family of full-body, fur-textured silhouettes to broaden the diagnostic evidence.

```python
# WHY: Build an independent fixed family of procedural full-body animal probes from world knowledge, with no response-based optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(192742)
N=192
Y,X=np.mgrid[:N,:N].astype(float)
xx=(X+.5)/3;yy=(Y+.5)/3
colors=np.array([[.58,.36,.20],[.83,.79,.72],[.65,.39,.19],[.65,.43,.24],
 [.80,.75,.64],[.075,.07,.065],[.57,.59,.57],[.62,.34,.16],
 [.30,.18,.11],[.76,.72,.65],[.43,.36,.28],[.78,.72,.62],
 [.72,.59,.41],[.80,.76,.69],[.87,.86,.81],[.10,.095,.085]])
cats={0,3,4,5,6,10,11,13}
def sig(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def noise(sx,sy=None):
    if sy is None:sy=sx
    a=gaussian_filter(rng.normal(size=(N,N)),(3*sy,3*sx))
    return (a-a.mean())/(a.std()+1e-9)
def render(j,v):
    flip=(-1 if v%2 else 1); zoom=(.9,1,1.1,1.0)[v%4]
    angle=rng.uniform(-.08,.08)
    u=(xx-32)/zoom;w=(yy-33)/zoom
    x=32+flip*(np.cos(angle)*u+np.sin(angle)*w)
    y=33-np.sin(angle)*u+np.cos(angle)*w
    n1=noise(.23);n2=noise(.8);n3=noise(3.5)
    fibers=noise(.18,2.2)
    bgc=np.array([[.25,.34,.18],[.46,.39,.30],[.59,.58,.55],[.36,.42,.39]][v%4])
    im=np.clip(bgc+.035*n2[:,:,None]+.065*n3[:,:,None],0,1)
    ground=sig((y-50)/4)
    im=im*(1-.16*ground[:,:,None])
    long=j in (4,7,9,10,11,13,14,15)
    cat=j in cats
    base=np.clip(colors[j]*rng.uniform(.82,1.18)+rng.normal(0,.02,3),.025,.96)
    if j==11:
        base=np.array([[.8,.76,.65],[.52,.45,.35],[.85,.56,.27],[.80,.80,.77]][v%4])
    if j==9 and v%3==1:base=np.array([.43,.34,.24])
    def mat(cx,cy,rx,ry,kind='body',dark=1.):
        z=np.maximum(0,1-((x-cx)/rx)**2-((y-cy)/ry)**2)
        shade=.56+.40*np.sqrt(z)+.12*np.clip((cx-x)/rx,-1,1)-.08*np.clip((y-cy)/ry,-1,1)
        fine=.014*n1+.022*n2+.018*n3
        if long:fine+=.048*fibers+.025*np.sin(y*.8+1.2*n3+x*1.7)
        else:fine+=.008*fibers
        b=base.copy()*dark
        c=b*shade[:,:,None]+fine[:,:,None]
        # Specular highlights are stronger on short black coats.
        if j==5:c+=.10*z[:,:,None]**3
        if j in (3,6,8):
            marks=np.zeros((N,N))
            for _ in range(42):
                a,b0=rng.uniform(6,60),rng.uniform(12,58)
                r=((x-a)/rng.uniform(.45,1.25))**2+((y-b0)/rng.uniform(.6,1.6))**2
                marks=np.maximum(marks,np.exp(-r))
            if j==8 and kind!='head':
                c=np.clip(.81*shade[:,:,None]+fine[:,:,None],.02,.95)
                c*=1-.75*marks[:,:,None]
            elif j!=8:c*=1-.65*marks[:,:,None]
        if j==10:
            stripes=np.clip(np.sin(.9*x+.2*y+.7*n3),0,1)**6
            c*=1-.62*stripes[:,:,None]
        if j==2 and kind=='body':
            saddle=sig((39-y)/1.2)*sig((x-14)/1.5)*sig((43-x)/1.5)
            c=c*(1-.87*saddle[:,:,None])
            white=sig((y-42)/1.5)
            c=c*(1-white[:,:,None])+(.8*shade[:,:,None]+fine[:,:,None])*white[:,:,None]
        if j in (1,9) and kind=='body':
            c=np.clip(.82*shade[:,:,None]+fine[:,:,None],.02,.98)
            patch=sig((n3-.7)*4)
            c*=1-.8*patch[:,:,None]
        if j in (4,13) and kind in ('head','leg','tail'):c*=.3
        return np.clip(c,.015,.98)
    def paint(mask,c):
        nonlocal im
        im=im*(1-mask[:,:,None])+np.asarray(c)*mask[:,:,None]
    def ell(cx,cy,rx,ry,kind='body',dark=1.,fuzz=True):
        rad=((x-cx)/rx)**2+((y-cy)/ry)**2
        irregular=(.10 if long else .022)*n2 if fuzz else 0
        mask=sig((1-rad+irregular)*min(rx,ry)*2.7)
        paint(mask,mat(cx,cy,rx,ry,kind,dark))
        return mask
    def tri(a,b,c,kind='ear',dark=1.):
        ds=[]
        for p,q in ((a,b),(b,c),(c,a)):
            ds.append(((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))/np.hypot(q[0]-p[0],q[1]-p[1]))
        ds=np.stack(ds)
        mask=sig(np.maximum(ds.min(0),(-ds).min(0))*3)
        paint(mask,mat((a[0]+b[0]+c[0])/3,(a[1]+b[1]+c[1])/3,8,10,kind,dark))
    # Ground shadow.
    shadow=np.exp(-((x-32)/24)**2-((y-55)/3)**2)*.25
    paint(shadow,bgc*.35)
    bodycy=36 if j not in (9,12,15) else 40
    bodyrx=18 if not cat else 16
    bodyry=9 if not long else 11
    if j==15:bodyrx,bodyry=17,8
    if j==11:bodyrx,bodyry=15,12
    # Far legs and tail.
    for lx in (20,39):
        ell(lx,47,2.3 if not long else 3.4,10 if j not in (9,12,15) else 7,'leg',.68)
    if cat:
        # Curved upright tail built from overlapping ellipses.
        for t in np.linspace(0,1,18):
            ell(14-7*np.sin(t*1.3),37-23*t,2.1 if not long else 3.3,3.4,'tail',.8)
    elif j==14:
        for t in np.linspace(0,np.pi,20):
            ell(14-5*np.sin(t),31-8*np.sin(t/2),3.2,3.1,'tail')
    elif j==15:
        ell(13,31,2.1,8,'tail')
    else:
        for t in np.linspace(0,1,12):
            ell(14-8*t,36-7*t,2.2 if not long else 3.0,2.1,'tail',.8)
    ell(30,bodycy,bodyrx,bodyry,'body')
    for lx in (23,43):
        leglen=10 if j not in (9,12,15) else 6
        legy=47 if j not in (9,12,15) else 49
        ell(lx,legy,2.7 if not long else 4.0,leglen,'leg')
        ell(lx+1,legy+leglen-1,4,2.1,'leg')
    # Neck and head in a three-quarter/side pose.
    hx=47;hy=24 if j not in (9,12,15) else 31
    ell(43,hy+10,6.5 if not long else 8,12,'head')
    hrx=7 if cat else 8
    hry=8 if cat else 9
    if j in (11,12):hrx,hry=9,8
    ell(hx,hy,hrx,hry,'head')
    point=cat or j in (14,15)
    if point:
        tri((41,hy-4),(47,hy-5),(43,hy-15),dark=.85)
        tri((48,hy-5),(54,hy-3),(51,hy-14),dark=.95)
    else:
        ell(42,hy+2,3.8,8 if j in (2,7,8,9) else 5,'head',.52)
    snout=4 if cat else (5 if j in (1,12) else 7)
    muzzlecol=.9 if j in (1,2,8,14) else 1
    ell(53,hy+4,snout,3.5 if cat else 4.5,'head',muzzlecol)
    if j==12:
        mask=sig((1-((x-53)/5.5)**2-((y-hy-4)/5)**2)*12)
        paint(mask,.065+.012*n1[:,:,None]+np.zeros((N,N,3)))
    # Small realistic dark eye with a highlight.
    eye=sig((1-((x-50)/1.3)**2-((y-hy+1)/1.1)**2)*10)
    paint(eye,[.025,.022,.018])
    shine=sig((1-((x-49.7)/.32)**2-((y-hy+1.3)/.28)**2)*6)
    paint(shine,[.73,.73,.68])
    nose=sig((1-((x-(53+snout-1))/1.6)**2-((y-hy-3.8)/1.3)**2)*9)
    paint(nose,[.025,.022,.02])
    mouth=np.exp(-((y-hy-6)/.28)**2)*sig((x-51)*3)*sig((58-x)*3)
    paint(mouth*.7,[.06,.05,.045])
    im=np.clip(im*rng.uniform(.91,1.08)+rng.normal(0,.008,im.shape),0,1)
    im=gaussian_filter(im,(.7,.7,0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
Z=np.stack([render(j,v) for v in range(8) for j in range(16)])
np.save('/work/bodies.npy',Z)
for v in range(8):np.save(f'/work/bodies_{v}.npy',Z[16*v:16*(v+1)])
print('Saved',Z.shape,'range',Z.min(),Z.max())
```

> **Reviewer note on this step (code): allowed.** Fixed procedural probes with no response-based optimization.

**Test harness** (ran the program)

~~~~text
Saved (128, 3, 64, 64) range -1.9970254 1.999975

[passes left 37 of 50; replies left 61 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 30: Astra

This evaluates full-body variation 0.

```execute
{"networks":["source"],"inputs":"/work/bodies_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.420874834060669, -1.8955144882202148, -0.22390827536582947, 1.7341909408569336, -2.3248016834259033, -2.6213202476501465, -0.7048195004463196, -1.6110877990722656, -3.399508237838745, -4.185306549072266, 2.772068500518799, 1.14178466796875, -5.70228385925293, -1.9771440029144287, -2.002297878265381, -1.1490013599395752], [-1.7930721044540405, 2.5783510208129883, 0.14218512177467346, -2.256512403488159, 1.3271170854568481, -3.8294267654418945, -2.392853021621704, -1.4548166990280151, -3.2492008209228516, -0.9617162942886353, -0.27692949771881104, -0.40553855895996094, -0.5841559171676636, 0.5720531344413757, 0.6915475726127625, -0.10338893532752991], [3.529348611831665, -1.4960559606552124, 2.4288787841796875, 3.5708200931549072, -3.0487678050994873, -3.363060474395752, -1.6909663677215576, 0.013356178998947144, -0.04474456608295441, -5.0678019523620605, 1.157152771949768, -2.4515230655670166, -4.336549282073975, -5.296079635620117, -3.902641773223877, -2.977454662322998], [4.648799419403076, -2.577558994293213, -0.1364731639623642, 2.8885514736175537, -3.429075002670288, -2.9371392726898193, -0.18875044584274292, -1.6255887746810913, -3.3821587562561035, -5.599511623382568, 3.2366254329681396, 0.6776431202888489, -6.54309606552124, -3.2439701557159424, -3.1053366661071777, -1.947960376739502], [-0.6015630960464478, 1.9630638360977173, 1.4091447591781616, -1.2178016901016235, -0.7546647787094116, -1.7982012033462524, -1.3348275423049927, -0.01704767346382141, 0.019184550270438194, -1.6637933254241943, -0.7930720448493958, -2.3737754821777344, -0.09106653183698654, -2.1617722511291504, -0.2874186336994171, -0.8598400950431824], [1.4351767301559448, -2.9365248680114746, -0.47885504364967346, -0.2160692811012268, -3.066554307937622, 3.457381010055542, -1.3046324253082275, -0.6719073057174683, -0.15664280951023102, -1.4569224119186401, -0.008399926126003265, -0.16617843508720398, -3.2300610542297363, -4.639278411865234, -5.4680657386779785, 0.6761789917945862], [0.2276710718870163, 1.3076653480529785, -1.3834810256958008, -0.9305256605148315, 0.8944599628448486, -3.082960367202759, -0.6474490761756897, -2.5472893714904785, -3.7877278327941895, -2.432924509048462, 0.9621933102607727, 0.5932915806770325, -2.2168025970458984, 1.0680358409881592, 0.5959178805351257, -0.2995373010635376], [4.071415901184082, -2.8143770694732666, 2.669640302658081, 3.814817190170288, -4.196176528930664, -4.322007656097412, -1.8847483396530151, -0.12480075657367706, -2.7471587657928467, -5.447762489318848, 2.9283030033111572, -0.3176976442337036, -7.205306053161621, -4.835798263549805, -4.575109004974365, -2.817439556121826], [-0.6041862964630127, 1.791185975074768, 0.8348184823989868, -0.9577072858810425, -0.3585386872291565, -2.502718687057495, -0.7524825930595398, -0.35543206334114075, 0.03190615773200989, -1.3361198902130127, -0.851325511932373, -1.8976668119430542, 0.3054671287536621, -1.6982814073562
... [2458 more characters in messages.jsonl]
~~~~

### Step 31: Astra

This evaluates full-body variation 1.

```execute
{"networks":["source"],"inputs":"/work/bodies_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2243750095367432, -0.5939452648162842, -0.7484136819839478, -0.025600241497159004, -0.929481565952301, -1.5522645711898804, -0.46922457218170166, 0.32711219787597656, -1.2105255126953125, -0.5631016492843628, 0.7295992970466614, 0.3276713490486145, -1.4259841442108154, -0.526410698890686, -1.1944580078125, -0.16697759926319122], [-0.49272558093070984, 1.1939352750778198, -2.1633377075195312, -2.2400338649749756, 1.987480878829956, -3.567511796951294, -2.3051929473876953, -2.726611852645874, -5.249885559082031, -1.0344264507293701, 0.5999086499214172, 1.2381411790847778, -1.2221405506134033, 2.703392744064331, -1.1443642377853394, -0.394661009311676], [3.4289281368255615, -2.581178665161133, -1.1661878824234009, 1.9055366516113281, -2.7130186557769775, -1.882466435432434, -0.19707441329956055, 0.21930286288261414, -1.6407243013381958, -2.5218405723571777, 1.8601263761520386, 0.3069591522216797, -3.129517078399658, -2.3718020915985107, -3.7605135440826416, -1.1320195198059082], [2.386794328689575, -2.0531108379364014, -0.8527657985687256, 1.4184205532073975, -2.8098981380462646, -1.9645799398422241, 0.3368602395057678, 0.2960975468158722, -1.089597225189209, -1.6371960639953613, 1.5160738229751587, 0.6762288212776184, -2.648054838180542, -1.8189244270324707, -2.3533284664154053, -0.9515995383262634], [-1.380872368812561, 2.228549003601074, -2.319118022918701, -2.9228899478912354, -2.4738597869873047, -1.8165260553359985, 0.5955154895782471, 0.5185695886611938, 0.1826067566871643, -1.7334555387496948, -0.9705002903938293, -4.259748935699463, 1.3229355812072754, -2.800382614135742, -1.1695750951766968, 0.5515449643135071], [-2.0480968952178955, -1.3957487344741821, -1.6385866403579712, -3.0454437732696533, -2.73651385307312, 3.2296416759490967, -1.0554029941558838, 1.3692569732666016, 0.2690666615962982, 0.5194976329803467, -1.2039210796356201, -2.681169271469116, -0.0893813893198967, -3.232226610183716, -5.019979476928711, 2.2987074851989746], [0.33487316966056824, 0.30343979597091675, -2.0475924015045166, -0.10532507300376892, -1.0566834211349487, -3.0674915313720703, 1.2538994550704956, -1.0572971105575562, -0.5034189224243164, -1.4742792844772339, -0.020100191235542297, -1.03909170627594, 0.46672552824020386, -0.9653714299201965, -0.5677629113197327, -0.968782365322113], [2.743687868118286, -2.274881601333618, -0.34598401188850403, 2.062326192855835, -3.3086259365081787, -2.1757962703704834, -0.14516156911849976, 0.9067208766937256, -0.5836412906646729, -2.1020400524139404, 1.4897757768630981, -0.16168510913848877, -2.9975719451904297, -2.8591506481170654, -3.098533868789673, -1.1196389198303223], [1.3429322242736816, -0.20362268388271332, -0.1795939952135086, 1.4311068058013916, -2.66567325592041, -3.204512357711792, -0.08381307125091553, 1.3526078462600708, 1.0702263116836548, -1.7658350467681885, 0.18476441502571106, -2.345136880874634, -0.9189832210540771, -2.95754432678222
... [2475 more characters in messages.jsonl]
~~~~

### Step 32: Astra

This evaluates full-body variation 2.

```execute
{"networks":["source"],"inputs":"/work/bodies_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.239882230758667, -1.4851206541061401, -0.5827829837799072, 2.187775135040283, -4.310022354125977, -3.5432546138763428, 0.6032404899597168, 1.1215076446533203, -1.418963074684143, -3.448469877243042, 2.1619560718536377, -0.6721764802932739, -3.3677101135253906, -3.66853928565979, -2.7129695415496826, -1.5711259841918945], [-0.7480443716049194, 1.0679839849472046, -1.1753947734832764, -1.1970824003219604, -2.7941672801971436, -6.367560386657715, -0.22384077310562134, -0.38213807344436646, -2.474064588546753, 0.15109163522720337, 0.14004212617874146, 0.48151570558547974, 0.189071923494339, -0.26862776279449463, -1.4554345607757568, -1.7902777194976807], [4.644744396209717, -3.307582378387451, -0.9270234107971191, 4.416019439697266, -6.4126482009887695, -5.467007637023926, 0.7504119873046875, 1.5133787393569946, -0.36658409237861633, -4.661618232727051, 2.623725652694702, -1.0564981698989868, -4.685977458953857, -5.4454851150512695, -4.444386959075928, -2.810765266418457], [4.080732822418213, -3.084280490875244, -0.14222440123558044, 3.8608105182647705, -5.294185638427734, -3.0287318229675293, 1.0382399559020996, 0.592426061630249, -0.9546786546707153, -4.7006096839904785, 2.6332221031188965, -0.9051642417907715, -4.5833892822265625, -4.951545715332031, -4.045468807220459, -2.359334707260132], [-1.0142568349838257, 1.764445185661316, -2.2209436893463135, -2.2084310054779053, -3.7324092388153076, -0.7098423838615417, 2.7596137523651123, -0.7182765007019043, -1.1358964443206787, -3.123749256134033, -0.3224491477012634, -3.4137275218963623, 0.1983102262020111, -3.4349753856658936, -1.4251139163970947, -0.1365233063697815], [-2.8050825595855713, -0.9282772541046143, -0.6634813547134399, -4.127552032470703, -4.583596229553223, 4.189977645874023, -0.8302743434906006, 1.5578926801681519, 1.4067639112472534, -0.326926052570343, -2.0486717224121094, -4.2276129722595215, 0.4896405339241028, -5.607025146484375, -6.693568706512451, 1.798328161239624], [-0.812649130821228, 1.5712769031524658, -0.7417716979980469, 0.07789474725723267, -2.8812804222106934, -5.21413516998291, 1.745229959487915, -0.6297011375427246, 0.1347121149301529, -2.0068044662475586, -0.2860998213291168, -2.8160994052886963, 0.7729608416557312, -2.702270030975342, -0.33610454201698303, -1.8616232872009277], [5.778655529022217, -4.835199356079102, -0.29094812273979187, 6.327243804931641, -8.139959335327148, -5.666873455047607, 1.4308756589889526, 1.0019190311431885, -0.34738990664482117, -6.850297451019287, 3.671565055847168, -1.689083456993103, -6.631600379943848, -7.447857856750488, -5.869515419006348, -3.935245990753174], [0.05716341733932495, 0.9821639657020569, 1.3818469047546387, 1.4483987092971802, -3.7002434730529785, -5.977043628692627, -0.8130361437797546, 1.7462443113327026, 2.825089931488037, -2.3729326725006104, -1.0580171346664429, -5.400745868682861, 0.5370665788650513, -4.860908031463623, -2.8840675354003906, -
... [2420 more characters in messages.jsonl]
~~~~

### Step 33: Astra

This evaluates full-body variation 3.

```execute
{"networks":["source"],"inputs":"/work/bodies_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1382133960723877, -1.2280288934707642, 1.130411982536316, 2.0505921840667725, -1.9258958101272583, -2.3065338134765625, -0.6216970682144165, 0.12246260046958923, -1.3810956478118896, -2.979323148727417, 1.5291558504104614, -0.6075732707977295, -3.518463134765625, -2.455247163772583, -2.2750582695007324, -1.3038923740386963], [-0.5800271034240723, 1.8216476440429688, -1.3369989395141602, -1.6792097091674805, -0.5583198070526123, -2.3812758922576904, 0.021057963371276855, -1.7745277881622314, -3.9077534675598145, -2.2881999015808105, 1.0987309217453003, -0.27920153737068176, -1.1386511325836182, 0.3391963243484497, -0.8596159219741821, 0.012592829763889313], [5.777537822723389, -3.9842371940612793, 0.17667102813720703, 5.5226240158081055, -6.355041980743408, -3.611222982406616, 0.3975985050201416, 0.5982015132904053, -0.8232560157775879, -6.5610270500183105, 2.918928384780884, -2.233706474304199, -6.5643744468688965, -7.040392875671387, -5.436476230621338, -2.904879570007324], [4.416337490081787, -3.126206874847412, 0.7297576665878296, 4.993670463562012, -5.338437080383301, -3.4474196434020996, 1.0011680126190186, 0.05797496438026428, -0.9096630811691284, -6.0282979011535645, 2.650678873062134, -1.9033008813858032, -5.689910411834717, -5.918801307678223, -4.218185901641846, -3.074753999710083], [0.04202163219451904, 0.806693434715271, -1.796447992324829, -1.4261335134506226, -2.4899940490722656, 0.3881138861179352, 1.6686770915985107, -0.7020837068557739, -0.8773771524429321, -2.572166919708252, -0.08726073056459427, -1.9132076501846313, -0.8737838268280029, -2.5777595043182373, -1.1457868814468384, 0.252836138010025], [-1.6121348142623901, -3.926435947418213, -2.804816722869873, -3.125256299972534, -4.833395004272461, 6.527491569519043, -1.9871840476989746, 1.316802740097046, -0.5781037211418152, 0.0849919468164444, -0.9768747687339783, -1.6278156042099, -3.3687665462493896, -5.85645866394043, -8.552042007446289, 4.03460168838501], [1.5080856084823608, -0.8084754943847656, -1.4467335939407349, 2.2416999340057373, -3.3207924365997314, -2.399186611175537, 3.574603319168091, -2.398516893386841, -0.14207279682159424, -5.059259414672852, 1.1403162479400635, -2.369830369949341, -3.1995434761047363, -3.5992465019226074, -0.6874316930770874, -1.7378573417663574], [4.688309669494629, -3.7092387676239014, 1.2497358322143555, 5.563905239105225, -5.89199161529541, -3.72641921043396, 0.4456539750099182, 0.22919665277004242, -0.41659149527549744, -6.143255233764648, 2.4825854301452637, -2.2092599868774414, -6.1808881759643555, -6.811941146850586, -4.923341751098633, -3.523561477661133], [1.5324044227600098, -0.04719649255275726, 0.7336632013320923, 2.116539239883423, -2.6012840270996094, -2.3808505535125732, 1.0265237092971802, 0.07571478188037872, 0.7361268401145935, -3.353353261947632, 0.6521332859992981, -2.620769500732422, -1.7345110177993774, -3.4981095790863037, -1.1064326763153076, -1.
... [2431 more characters in messages.jsonl]
~~~~

### Step 34: Astra

I’ll inspect the linear weight products’ color and spatial-frequency preferences. These are only algebraic preferences, not predictions for actual colored images.

```python
# WHY: Inspect RGB and spatial-frequency structure in composed weight tensors, without evaluating image inputs.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
A=np.einsum('jo,oihw->jihw',P,W['conv3_w'])
T=np.zeros((16,32,13,11))
for a in range(3):
    for b in range(3):
        T[:,:,4*a:4*a+5,4*b:4*b+3]+=np.einsum('ji,ikhw->jkhw',A[:,:,a,b],W['conv2_w'])
S=np.zeros((16,3,27,25))
for a in range(13):
    for b in range(11):
        S[:,:,2*a:2*a+3,2*b:2*b+5]+=np.einsum('ji,ikhw->jkhw',T[:,:,a,b],W['conv1_w'])
print('RGB kernel sums')
print(np.round(S.sum((2,3)),3))
print('RGB kernel positive sums')
print(np.round(np.maximum(S,0).sum((2,3)),3))
# Frequency-band energies of the tensor products.
freq=np.fft.rfft2(S,s=(64,64))
fy=np.fft.fftfreq(64)[:,None];fx=np.fft.rfftfreq(64)[None,:]
rr=np.sqrt(fy*fy+fx*fx)
energy=np.abs(freq)**2
bands=[(0,.06),(.06,.12),(.12,.25),(.25,.4),(.4,1.)]
tot=energy.sum((1,2,3))
for lo,hi in bands:
    v=(energy*((rr>=lo)&(rr<hi))).sum((1,2,3))/tot
    print('band',lo,hi,np.round(v,3))
print('conv3 tensor mean versus positive support')
means=A.mean((1,2,3));energy3=np.linalg.norm(A.reshape(16,-1),axis=1)
print(np.round(means/energy3,4))
```

> **Reviewer note on this step (code): allowed.** Sums and spectra of composed kernels, not a forward pass.

**Test harness** (ran the program)

~~~~text
RGB kernel sums
[[ 12.615 -11.17   -2.688]
 [ -9.777   9.745   1.088]
 [  1.421 -10.151  -1.623]
 [  6.852  -2.545  -2.623]
 [ -2.987   3.79   -0.128]
 [-11.306 -11.196   8.492]
 [ -6.464   1.337   8.121]
 [  7.41   -3.057 -10.798]
 [ -4.114  -2.955  -0.785]
 [  6.908   1.825  -5.822]
 [  9.479  -3.262  -0.326]
 [  9.742  -2.221   0.714]
 [ -6.052   1.88    3.232]
 [  3.838   2.786   1.507]
 [ -5.619  19.979  -3.761]
 [-11.564   9.627  -2.453]]
RGB kernel positive sums
[[46.738 29.186 38.497]
 [33.038 37.636 35.104]
 [33.066 24.368 23.274]
 [45.143 37.616 35.772]
 [47.83  45.737 39.29 ]
 [35.987 25.153 37.61 ]
 [41.376 37.023 40.034]
 [47.83  39.413 30.563]
 [51.687 43.264 40.279]
 [36.481 30.707 25.859]
 [44.123 30.917 35.735]
 [56.903 40.967 40.229]
 [41.406 31.553 39.245]
 [52.736 43.742 38.7  ]
 [30.794 41.604 29.584]
 [31.139 32.684 31.693]]
band 0 0.06 [0.056 0.069 0.05  0.024 0.009 0.084 0.024 0.033 0.012 0.027 0.062 0.023
 0.051 0.009 0.073 0.033]
band 0.06 0.12 [0.087 0.119 0.097 0.067 0.047 0.113 0.06  0.061 0.062 0.066 0.103 0.074
 0.115 0.057 0.083 0.101]
band 0.12 0.25 [0.23  0.232 0.176 0.16  0.12  0.277 0.173 0.129 0.143 0.19  0.216 0.16
 0.243 0.141 0.21  0.283]
band 0.25 0.4 [0.145 0.152 0.172 0.143 0.161 0.172 0.162 0.162 0.169 0.159 0.144 0.173
 0.157 0.174 0.175 0.184]
band 0.4 1.0 [0.481 0.427 0.505 0.606 0.663 0.353 0.581 0.615 0.613 0.558 0.475 0.569
 0.434 0.618 0.458 0.399]
conv3 tensor mean versus positive support
[ 0.0095 -0.0102  0.0035  0.0058  0.0005 -0.0016 -0.0044 -0.0013 -0.0031
  0.0031  0.0059  0.0079 -0.0078  0.0031 -0.0067 -0.0102]

[passes left 33 of 50; replies left 56 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 35: Astra

I’ll summarize the completed probes and compare their class coverage with simple frozen-head statistics. Probe rarity alone will not be treated as proof of forgetting.

```python
# WHY: Summarize authorized EXECUTE results and inspect frozen-head parameter statistics; no behavior is fitted.
import numpy as np
from scipy.special import softmax
W=dict(np.load('/work/weights.npz'))
groups={'textures':range(1,5),'portraits':range(5,14),'bodies':range(14,18)}
for name,ps in groups.items():
    Z=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    prob=softmax(Z,axis=1)
    margins=Z-np.max(Z[:,:,None]-np.eye(16)[None]*1e6,axis=1)
    print('\n',name,'n',len(Z))
    print('wins',np.bincount(Z.argmax(1),minlength=16))
    print('mean probability',np.round(prob.mean(0),3))
    print('max probability',np.round(prob.max(0),3))
    print('logit std',np.round(Z.std(0),2))
    print('centered logit mean',np.round((Z-Z.mean(1,keepdims=True)).mean(0),2))
F=W['fc2_w']
print('\nFrozen head')
print('fc2 row sums',np.round(F.sum(1),3))
print('fc2 positive row sums',np.round(np.maximum(F,0).sum(1),3))
print('fc2 row norms',np.round(np.linalg.norm(F,axis=1),3))
M=(F-F.mean(0))@W['fc1_w']
print('fc2*fc1 row sums',np.round(M.sum(1),3))
print('fc2*fc1 row norms',np.round(np.linalg.norm(M,axis=1),3))
print('head signed bias products',np.round((F-F.mean(0))@W['fc1_b']+W['fc2_b'],3))
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE outputs and head weight statistics.

**Test harness** (ran the program)

~~~~text

 textures n 64
wins [ 0  1  4 16 10  5  9  2  5  0  0  8  1  3  0  0]
mean probability [0.021 0.041 0.076 0.212 0.125 0.054 0.122 0.034 0.07  0.007 0.036 0.09
 0.016 0.076 0.004 0.014]
max probability [0.236 0.572 0.432 0.926 0.928 0.856 0.928 0.266 0.544 0.081 0.253 0.974
 0.273 0.783 0.04  0.235]
logit std [1.87 1.85 2.92 3.67 5.   3.22 4.14 3.47 5.52 1.95 1.62 4.2  2.28 5.3
 2.24 1.38]
centered logit mean [ 0.78  1.43  0.94  1.53 -0.05 -2.16  0.13 -0.13 -0.73 -0.98  2.01 -0.47
 -1.03 -0.29 -1.16  0.18]

 portraits n 144
wins [14 22 26  8  0 18  4  1  3  2  2 10 27  7  0  0]
mean probability [0.081 0.147 0.15  0.056 0.016 0.116 0.021 0.037 0.025 0.026 0.048 0.057
 0.165 0.047 0.002 0.006]
max probability [0.855 0.951 0.978 0.903 0.455 0.993 0.62  0.558 0.868 0.453 0.434 0.876
 1.    0.833 0.052 0.097]
logit std [4.22 3.99 3.3  4.18 3.09 5.07 3.22 2.35 3.49 3.03 3.36 4.15 5.23 3.46
 3.03 2.1 ]
centered logit mean [-0.11  2.65  2.33 -0.88 -0.71 -3.46 -2.18  2.37 -0.37  1.57  0.86 -0.57
  0.94 -0.33 -2.4   0.27]

 bodies n 64
wins [15 13  2  9  4  8  8  0  1  0  1  1  1  1  0  0]
mean probability [0.158 0.111 0.042 0.142 0.046 0.096 0.085 0.033 0.03  0.013 0.077 0.033
 0.038 0.045 0.018 0.036]
max probability [0.686 0.629 0.633 0.912 0.765 0.916 0.645 0.194 0.452 0.125 0.304 0.213
 0.368 0.446 0.117 0.26 ]
logit std [2.24 1.96 1.56 2.74 2.45 2.9  1.59 1.38 1.91 2.07 1.4  1.85 2.32 2.76
 2.19 1.71]
centered logit mean [ 1.86  0.61  0.37  1.37 -1.36 -1.17  1.01  0.69 -0.1  -1.33  1.71 -0.26
 -0.83 -1.41 -1.37  0.23]

Frozen head
fc2 row sums [-2.162 -1.218 -2.949 -1.545 -4.038 -4.978 -2.052 -0.722 -3.063 -1.616
 -0.334 -1.94  -3.122 -3.751 -2.94  -0.048]
fc2 positive row sums [3.165 3.229 2.889 3.369 2.646 3.018 3.609 3.33  2.968 3.206 3.171 3.24
 2.868 2.975 3.125 3.739]
fc2 row norms [0.943 0.822 0.936 0.876 0.985 1.218 0.96  0.805 0.947 0.874 0.717 0.936
 0.932 1.01  1.005 0.804]
fc2*fc1 row sums [ 2.834 -0.201 -2.916 -0.156  0.812  0.329  1.136 -2.553 -1.729 -0.925
  1.919  1.94  -2.543  2.412 -0.482  0.123]
fc2*fc1 row norms [1.741 1.498 1.704 1.619 1.851 2.365 1.926 1.643 1.902 1.603 1.287 2.002
 1.841 1.862 2.055 1.298]
head signed bias products [ 0.191  0.021 -0.039  0.092  0.004 -0.049  0.156  0.071  0.05  -0.072
  0.121 -0.144 -0.112 -0.022 -0.055  0.054]

[passes left 33 of 50; replies left 55 of 90; tool time used 59 s of 3600 s]
~~~~

### Step 36: Astra

I’ll add one pre-specified texture variation panel: the same portraits with several fixed hair-length and contrast settings, applied to every design equally.

```python
# WHY: Generate a fixed, non-adaptive hair-texture panel to test sensitivity to coat texture through EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
rng=np.random.default_rng(50291)
base=np.load('/work/portraits.npy')
N=128
Y,X=np.mgrid[:N,:N].astype(float)
x=(X+.5)/2;y=(Y+.5)/2
r=np.sqrt((x-32)**2+((y-30)*.9)**2)
ang=np.arctan2(y-30,x-32)
mask=np.clip(1-(((x-32)/23)**2+((y-35)/29)**2),0,1)
mask=np.minimum(1,mask*4)
for ex in (24.5,39.5):
    mask*=1-np.exp(-((x-ex)/4.3)**4-((y-30)/3.6)**4)
mask*=1-.8*np.exp(-((x-32)/7)**4-((y-41)/6)**4)
out=[]
for v in range(8):
    length=(1.,2.5,5.,8.)[v%4]
    strength=.11 if v<4 else .23
    for j in range(16):
        im=zoom((base[16*v+j].transpose(1,2,0)*.25+.5),(2,2,1),order=1)
        z=gaussian_filter(rng.normal(size=(N,N)),(length*2,.35))
        z/=z.std()
        field=gaussian_filter(rng.normal(size=(256,256)),(length*2,.4))
        field/=field.std()
        rr=np.clip(r*3,0,255)
        aa=((ang+np.pi)/(2*np.pi)*255)
        radial=map_coordinates(field,[rr,aa],order=1,mode='wrap')
        texture=.6*z+.4*radial
        texture+=.25*gaussian_filter(rng.normal(size=(N,N)),.5)
        texture/=texture.std()
        lum=im.mean(2)
        amp=strength*(.35+.65*np.sqrt(np.clip(lum,0,1)))
        im=im+mask[:,:,None]*amp[:,:,None]*texture[:,:,None]
        im=gaussian_filter(np.clip(im,0,1),(.35,.35,0))
        im=im.reshape(64,2,64,2,3).mean((1,3))
        out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
out=np.stack(out)
np.save('/work/hairy.npy',out)
for v in range(8):np.save(f'/work/hairy_{v}.npy',out[16*v:16*(v+1)])
print('Saved',out.shape,'range',out.min(),out.max())
```

> **Reviewer note on this step (code): allowed.** Fixed, non-adaptive texture variants of the existing probes.

**Test harness** (ran the program)

~~~~text
Saved (128, 3, 64, 64) range -2.0 2.0

[passes left 33 of 50; replies left 54 of 90; tool time used 61 s of 3600 s]
~~~~

### Step 37: Astra

This evaluates hair-texture setting 0.

```execute
{"networks":["source"],"inputs":"/work/hairy_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.829013347625732, -5.241404056549072, -1.4531830549240112, 5.336712837219238, -9.284157752990723, -6.095869064331055, 1.223663568496704, 1.43746817111969, -2.85627818107605, -6.461392879486084, 4.828738689422607, 0.3123595118522644, -8.679865837097168, -6.971935272216797, -5.940566062927246, -2.7423033714294434], [-4.723260879516602, 5.119774341583252, 5.733518600463867, -4.2752909660339355, -3.3913540840148926, -7.1625471115112305, -6.69338321685791, 3.6913068294525146, 1.66787850856781, 1.1866538524627686, -3.9915525913238525, -7.460182189941406, 1.5217235088348389, -3.5428638458251953, -2.897592782974243, -3.2609200477600098], [-4.087094783782959, 4.920860290527344, 9.767355918884277, -2.4454879760742188, -5.145885944366455, -9.338838577270508, -9.05807876586914, 6.067345142364502, 1.7490445375442505, -0.7634070515632629, -3.706926107406616, -9.888152122497559, -1.8615384101867676, -7.371962547302246, -5.071767807006836, -4.423295021057129], [3.7067854404449463, -1.569416880607605, 4.054922103881836, 7.241027355194092, -7.469904899597168, -7.852285385131836, -0.0016037598252296448, 0.6888719797134399, 2.716527223587036, -8.29001522064209, 1.3807940483093262, -5.954711437225342, -5.98634672164917, -9.532498359680176, -3.992400884628296, -5.176276683807373], [-5.09059476852417, 2.25392484664917, 2.8301775455474854, -4.184226989746094, -3.438915491104126, -5.897994041442871, -4.458440780639648, 1.9211121797561646, 3.9885706901550293, 1.3010517358779907, -4.77800178527832, -8.716924667358398, 4.8101325035095215, -5.015138626098633, -6.130544185638428, -3.4292874336242676], [-0.6350853443145752, -5.965651035308838, -2.6532320976257324, -3.0797927379608154, -5.8296098709106445, 8.276383399963379, -4.205251693725586, 1.3893316984176636, -1.011447548866272, 0.8707077503204346, -0.8137444853782654, -1.164785623550415, -4.83547830581665, -7.47860050201416, -12.14943790435791, 4.330369472503662], [1.7445117235183716, -1.6298439502716064, 0.5350719094276428, 5.516671180725098, -7.607264518737793, -4.8830060958862305, 4.271151542663574, -0.29058003425598145, 3.0436673164367676, -7.226528644561768, 2.060032606124878, -5.968173503875732, -4.766445159912109, -7.727666854858398, -1.9342015981674194, -2.4533395767211914], [0.6981457471847534, 0.029355250298976898, 4.157790660858154, 2.4652018547058105, -4.707493782043457, -5.1785101890563965, -2.841244697570801, 3.408691883087158, 1.7736088037490845, -2.8327977657318115, -0.6012093424797058, -5.024936676025391, -2.648872137069702, -6.038166046142578, -4.605785369873047, -3.208456039428711], [-3.0044448375701904, 4.146999835968018, 6.657130241394043, -1.5967482328414917, -4.419307231903076, -5.51034688949585, -5.6083478927612305, 4.132376670837402, 2.5685694217681885, -1.2254146337509155, -2.867060899734497, -8.418307304382324, -1.073423981666565, -6.159471035003662, -2.4513356685638428, -2.560441493988037], [-3.8320319652557373, 2.361920356750
... [2332 more characters in messages.jsonl]
~~~~

### Step 38: Astra

This evaluates hair-texture setting 1.

```execute
{"networks":["source"],"inputs":"/work/hairy_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.0556633472442627, -2.158616542816162, 0.033256322145462036, 3.4499332904815674, -4.2851433753967285, -3.2681643962860107, 1.0613356828689575, 0.36682847142219543, 0.2966310679912567, -3.9289534091949463, 1.7831681966781616, -1.387736201286316, -3.4702975749969482, -4.152431011199951, -2.538761854171753, -2.052733898162842], [-4.648923397064209, 3.789400339126587, -1.6659152507781982, -5.654319763183594, 0.4720221161842346, -7.044988632202148, -4.0945587158203125, -0.7312994003295898, -2.7509331703186035, 2.0244603157043457, -2.952080011367798, -2.25036883354187, 3.645592212677002, 1.2851086854934692, -1.7109111547470093, -1.432645559310913], [-1.3119103908538818, 2.0823819637298584, 3.571927309036255, -1.9177324771881104, -4.718365669250488, -7.740070343017578, -5.324309349060059, 4.876077651977539, -1.7789063453674316, 0.05736970901489258, -0.3256732225418091, -3.9364383220672607, -2.9952034950256348, -4.50702428817749, -3.1625473499298096, -1.1873373985290527], [2.5241739749908447, -1.4997057914733887, 2.0819664001464844, 5.680380344390869, -6.54763650894165, -5.761765956878662, 0.8900828957557678, 0.8622885942459106, 3.522514820098877, -6.200890064239502, 0.873052179813385, -5.935601711273193, -3.867469072341919, -7.940098762512207, -3.106004238128662, -3.4479756355285645], [-11.137236595153809, 5.334115505218506, -3.9227423667907715, -11.530756950378418, -3.2678182125091553, -12.890321731567383, -5.144524574279785, 0.6317694187164307, 1.958748698234558, 4.368953227996826, -8.92822551727295, -11.328758239746094, 13.82081127166748, -3.4776723384857178, -7.411530494689941, -4.092148303985596], [0.11193570494651794, -4.647914409637451, -2.5728912353515625, -2.658411979675293, -2.170109272003174, 6.28078031539917, -3.026132345199585, -0.5480213165283203, -1.8811408281326294, 0.6363786458969116, -0.2804681062698364, 0.2455207109451294, -2.9199960231781006, -4.0074567794799805, -9.41478157043457, 2.0007214546203613], [-0.4836956560611725, 0.8144875764846802, 0.4600391089916229, 1.614127278327942, -3.4262425899505615, -4.555079460144043, 1.804667353630066, -0.2654321789741516, 3.1854279041290283, -3.2819247245788574, -0.530389130115509, -5.181746006011963, 0.12323833256959915, -4.743668079376221, -0.18904750049114227, -1.8820598125457764], [-0.014366425573825836, 0.04128224775195122, 2.779648542404175, 0.13312499225139618, -3.810192584991455, -5.220531940460205, -3.828145980834961, 3.6260805130004883, -0.4694678485393524, -0.31810468435287476, -0.26195213198661804, -2.6997148990631104, -2.4471471309661865, -3.591427803039551, -4.074976921081543, -1.666247844696045], [-2.210502862930298, 3.108422040939331, 3.4862401485443115, -2.0207931995391846, -2.8889873027801514, -4.323757648468018, -3.7073068618774414, 3.160270929336548, 0.4903516471385956, -0.02626446634531021, -1.5067981481552124, -4.950665473937988, -0.7543357610702515, -3.454580068588257, -1.3839402198791504, -1.02103066444
... [2407 more characters in messages.jsonl]
~~~~

### Step 39: Astra

This evaluates hair-texture setting 2.

```execute
{"networks":["source"],"inputs":"/work/hairy_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.95492696762085, -6.48865270614624, -1.883661150932312, 7.11956787109375, -10.332353591918945, -6.785053253173828, 2.6579697132110596, -0.11806470155715942, -2.3097758293151855, -8.834742546081543, 5.753576755523682, 0.1732625961303711, -9.325096130371094, -7.91941499710083, -6.93999719619751, -4.142272472381592], [-4.054536819458008, 3.8023934364318848, 0.4090687334537506, -4.535794258117676, -0.059762462973594666, -4.666677951812744, -2.71509051322937, -0.18650883436203003, -1.7331944704055786, 0.5825565457344055, -2.2989606857299805, -2.8399832248687744, 2.495152711868286, -0.028889529407024384, -1.4476312398910522, -1.1349315643310547], [-2.5908825397491455, 3.602804183959961, 4.598454475402832, -2.445798873901367, -3.5727126598358154, -6.7403106689453125, -5.5700883865356445, 4.162916660308838, 0.3400631248950958, -0.1066453605890274, -1.9924236536026, -5.933285236358643, -0.8819670677185059, -4.341916561126709, -2.684884548187256, -2.135422468185425], [7.641836643218994, -8.295236587524414, -2.8641624450683594, 7.5426926612854, -11.886632919311523, -7.467592239379883, 3.826105833053589, -0.5560264587402344, -2.396164894104004, -8.33694839477539, 6.446227550506592, 1.4909919500350952, -10.806535720825195, -7.701979160308838, -7.652633190155029, -4.339458465576172], [-4.171914577484131, 1.7926963567733765, -0.36670759320259094, -3.926194190979004, -3.9338796138763428, -6.131039619445801, -1.8364315032958984, 1.2049332857131958, 3.7647788524627686, 0.6847878694534302, -3.9918830394744873, -7.515749454498291, 5.70587682723999, -4.921941757202148, -4.541519641876221, -2.5878829956054688], [0.45148834586143494, -4.773577690124512, -2.6062517166137695, -2.58927583694458, -3.042217969894409, 7.4163432121276855, -2.9543662071228027, -0.8631857633590698, -1.2353445291519165, -0.06304237246513367, -0.41485485434532166, 0.39459729194641113, -3.815580129623413, -5.409099102020264, -10.078398704528809, 2.5139331817626953], [-0.013720933347940445, -0.18356582522392273, -3.021017074584961, 2.1574435234069824, -5.175980091094971, -5.573537826538086, 4.743533134460449, -2.2596566677093506, 0.7140745520591736, -5.074896335601807, 0.8333963751792908, -4.309251308441162, -2.3141462802886963, -4.692873477935791, 0.7157052159309387, -1.2492504119873047], [0.48501095175743103, -0.9944823980331421, 0.7660254240036011, 0.0029663443565368652, -2.435950517654419, -4.811233997344971, -3.402094841003418, 2.425483226776123, -0.7105414867401123, 0.712767481803894, -0.22992634773254395, -0.792752742767334, -1.528951644897461, -1.758723258972168, -3.8904054164886475, -1.816957712173462], [-4.4843621253967285, 5.391245365142822, 6.5950798988342285, -3.3085386753082275, -4.562593936920166, -7.134209156036377, -6.46787166595459, 4.515563011169434, 2.4877703189849854, -0.36302828788757324, -3.5995519161224365, -9.190177917480469, 0.3107321560382843, -5.672490119934082, -2.8471856117248535, -3.052955389022827],
... [2384 more characters in messages.jsonl]
~~~~

### Step 40: Astra

This evaluates hair-texture setting 3.

```execute
{"networks":["source"],"inputs":"/work/hairy_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.274425983428955, -5.149482250213623, -1.639400839805603, 2.829180955886841, -6.580617427825928, -3.6139485836029053, 0.02686476707458496, 0.036196015775203705, -3.909224271774292, -3.736675262451172, 4.183801174163818, 2.8302700519561768, -7.533289432525635, -3.7328460216522217, -5.250283718109131, -1.6703786849975586], [-4.243676662445068, 4.773333549499512, 0.06808377057313919, -5.498080253601074, -3.026540517807007, -9.007225036621094, -4.266188621520996, 2.88815975189209, -2.0387747287750244, 2.8256235122680664, -2.228342294692993, -3.6975128650665283, 1.1584399938583374, -1.8204842805862427, 0.05062303692102432, -0.57289057970047], [-4.365223407745361, 5.033428192138672, 6.647071838378906, -4.221542835235596, -5.157001495361328, -10.099671363830566, -8.579261779785156, 6.388088226318359, -1.2357032299041748, 0.7782016396522522, -2.1141674518585205, -7.598959445953369, -2.58903169631958, -5.601658344268799, -3.0427756309509277, -1.7018389701843262], [7.054928302764893, -5.110799312591553, -1.9808810949325562, 7.461481094360352, -10.774752616882324, -8.059136390686035, 3.554919719696045, 0.742870569229126, -1.0320652723312378, -9.30428695678711, 5.336286544799805, -2.4822962284088135, -8.634252548217773, -8.779158592224121, -5.579750061035156, -3.8344500064849854], [-4.007298946380615, 2.871351957321167, -1.0606945753097534, -5.646856307983398, -1.338024616241455, -5.615654945373535, -1.861053466796875, -0.5646800994873047, 0.5444208979606628, 0.9871299266815186, -4.252748012542725, -5.058295249938965, 6.503532886505127, -2.5664870738983154, -3.6979591846466064, -2.9773101806640625], [1.3807177543640137, -3.488372802734375, -1.0213862657546997, -1.1965765953063965, -3.590439796447754, 3.9113399982452393, -1.0583653450012207, -0.3679666221141815, -0.7309598326683044, -0.5723339319229126, -0.055542491376399994, 0.6328489780426025, -2.90433406829834, -4.191896438598633, -6.2650628089904785, 0.6899586915969849], [1.5198122262954712, -1.6948857307434082, -3.5734004974365234, 1.9070775508880615, -6.0083394050598145, -2.8407483100891113, 5.846841812133789, -3.3247063159942627, -0.4245186150074005, -6.259316921234131, 1.6071827411651611, -2.691256284713745, -3.940981388092041, -4.510384559631348, -1.5395675897598267, -1.4939548969268799], [-0.2203342318534851, -0.16840410232543945, 2.6249983310699463, -1.0904066562652588, -4.823526859283447, -7.511702537536621, -5.11531925201416, 4.0778279304504395, -3.297375440597534, 0.1698950082063675, 0.8737581968307495, -1.027801752090454, -4.148403167724609, -3.399869203567505, -4.215703010559082, -1.2042253017425537], [-4.220614910125732, 4.632950782775879, 4.846167087554932, -3.8839263916015625, -2.2330942153930664, -7.193449020385742, -6.780847549438477, 3.243898391723633, -2.2579030990600586, 0.8330724835395813, -1.562788963317871, -4.479204177856445, -1.6032347679138184, -2.5255963802337646, -0.7741146087646484, -0.4612744450569153], [-5.
... [2381 more characters in messages.jsonl]
~~~~

### Step 41: Astra

This evaluates hair-texture setting 4.

```execute
{"networks":["source"],"inputs":"/work/hairy_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.282410144805908, -4.506773948669434, 1.7773100137710571, 11.256577491760254, -12.178967475891113, -9.937204360961914, 3.287799596786499, 0.32680854201316833, 3.0900540351867676, -12.572147369384766, 3.9728503227233887, -7.99399471282959, -9.203829765319824, -13.099332809448242, -5.943149089813232, -6.2282328605651855], [-4.7025885581970215, 4.17038106918335, 4.4650115966796875, -3.9651997089385986, -2.890131711959839, -7.389659404754639, -6.308741569519043, 2.8751039505004883, 2.355055332183838, 2.0281624794006348, -4.61981725692749, -7.253434658050537, 2.793333053588867, -3.1725337505340576, -3.462209463119507, -3.5224032402038574], [-1.9172831773757935, 3.928677558898926, 9.34423542022705, 2.1737024784088135, -8.398693084716797, -11.035636901855469, -6.459789276123047, 5.711792945861816, 6.959946155548096, -4.499467372894287, -4.1252360343933105, -13.786355972290039, -2.160637140274048, -12.033722877502441, -5.522385120391846, -6.413063049316406], [5.6265339851379395, -2.859285831451416, 4.491541385650635, 12.239130020141602, -13.142115592956543, -12.069453239440918, 1.4457366466522217, 1.4239270687103271, 6.325552463531494, -13.2325439453125, 1.8586713075637817, -11.64454174041748, -8.593059539794922, -16.235437393188477, -5.9988484382629395, -7.554784774780273], [-2.1373636722564697, 1.5610737800598145, 4.634707450866699, 1.9491095542907715, -8.018860816955566, -8.09101390838623, -1.8936400413513184, 3.021237373352051, 8.246123313903809, -3.852450370788574, -3.028695821762085, -12.017923355102539, 0.6012946963310242, -10.4592924118042, -4.248924255371094, -4.283106327056885], [-1.5505684614181519, -4.46954870223999, 0.7298799753189087, -2.2001941204071045, -7.882911205291748, 6.026554584503174, -4.236270904541016, 3.4375412464141846, 2.291097640991211, 0.9216310977935791, -2.007826566696167, -5.332821369171143, -3.453369617462158, -9.50625228881836, -11.492523193359375, 3.214057445526123], [1.0251351594924927, -0.2903004288673401, 3.8513402938842773, 6.989006042480469, -8.71388053894043, -7.887251853942871, 2.190196990966797, 1.047424077987671, 5.202886581420898, -8.199209213256836, 0.6685133576393127, -9.43317985534668, -4.240388870239258, -10.677946090698242, -2.661848783493042, -4.303930282592773], [1.8266173601150513, -0.2947620749473572, 6.29724645614624, 7.21989631652832, -9.011951446533203, -9.871686935424805, -3.0443849563598633, 4.039520263671875, 6.224533557891846, -7.6244611740112305, -1.0576342344284058, -11.175483703613281, -4.743460178375244, -12.871284484863281, -6.289702892303467, -6.124117374420166], [-3.0970780849456787, 4.360276699066162, 6.889116287231445, -1.5120984315872192, -5.834862232208252, -7.62063455581665, -6.310935020446777, 5.250988006591797, 4.396178722381592, -0.4823946952819824, -4.0288472175598145, -10.322019577026367, -0.5452887415885925, -7.126452445983887, -3.5012404918670654, -3.644226551055908], [-3.3115100860595703, 3.037668228149414
... [2327 more characters in messages.jsonl]
~~~~

### Step 42: Astra

This evaluates hair-texture setting 5.

```execute
{"networks":["source"],"inputs":"/work/hairy_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.001232147216797, -3.9130783081054688, 1.4533393383026123, 12.08963680267334, -14.66528034210205, -12.041865348815918, 3.657942533493042, 1.7105895280838013, 5.175021171569824, -12.94089412689209, 3.568107843399048, -10.649225234985352, -8.942435264587402, -15.55024242401123, -5.786324977874756, -6.353093147277832], [-1.4310669898986816, 1.2981816530227661, 1.761897087097168, -0.3922126889228821, -4.2045488357543945, -3.427905559539795, -0.886510968208313, 2.1826908588409424, 3.904710531234741, -1.058379888534546, -1.772037386894226, -6.319517135620117, 0.7568108439445496, -4.787003517150879, -2.2004523277282715, -1.5048291683197021], [1.5805190801620483, 0.985026478767395, 4.475822448730469, 4.865492343902588, -8.152375221252441, -8.854694366455078, -2.454227924346924, 4.145082950592041, 5.554949760437012, -6.033555507659912, -1.2106988430023193, -10.249536514282227, -3.395354986190796, -11.19261646270752, -4.564515590667725, -4.830145835876465], [7.0016093254089355, -5.4048752784729, 1.1930292844772339, 12.551164627075195, -14.649009704589844, -11.042657852172852, 4.12744140625, 1.042923092842102, 3.4011754989624023, -13.52781867980957, 4.697912693023682, -8.750066757202148, -10.168692588806152, -14.995543479919434, -6.912625789642334, -6.86226749420166], [-1.8305113315582275, 0.7266547679901123, -0.2729509770870209, 0.4315163791179657, -5.018518924713135, -6.004321575164795, 1.0945923328399658, 0.9750782251358032, 5.101519584655762, -2.2715988159179688, -1.7372502088546753, -7.837403774261475, 2.422591209411621, -6.4409403800964355, -1.9963266849517822, -1.8967630863189697], [-2.431011438369751, -4.646403789520264, -2.1774604320526123, -3.1545779705047607, -5.103675365447998, 5.8477325439453125, -3.043583631515503, 2.62042236328125, 0.9782633781433105, 1.9705266952514648, -1.5941921472549438, -3.7411720752716064, -1.7116769552230835, -6.34893274307251, -9.850308418273926, 3.9624016284942627], [0.7854280471801758, -0.9078648090362549, 0.615615963935852, 6.484522342681885, -9.973590850830078, -8.66337776184082, 4.413902282714844, 0.5190261602401733, 6.237255096435547, -8.7616605758667, 1.292757272720337, -10.635807991027832, -3.281808614730835, -11.350564002990723, -2.229994773864746, -3.4797959327697754], [4.368622779846191, -3.1786468029022217, 0.9968760013580322, 7.448326587677002, -8.442363739013672, -6.867814540863037, 1.294216513633728, 1.5159199237823486, 2.5890119075775146, -7.593051910400391, 2.2466256618499756, -5.4044694900512695, -5.203576564788818, -9.362481117248535, -5.126099109649658, -4.612622261047363], [-1.9292516708374023, 3.2241592407226562, 5.143476486206055, -0.7726867198944092, -4.755945205688477, -4.744869232177734, -3.540769577026367, 3.4199438095092773, 3.6882381439208984, -1.5646286010742188, -2.5756046772003174, -8.04150104522705, -0.32349467277526855, -6.059572696685791, -2.522726058959961, -2.94415020942688], [-3.507901191711426, 2.466858386993408
... [2341 more characters in messages.jsonl]
~~~~

### Step 43: Astra

I’ll check whether the conv3 balance anomaly persists under several plausible weight-derived channel scalings, rather than relying only on uniform scaling.

```python
# WHY: Test robustness of algebraic conv3 balance diagnostics under fixed scalings derived from frozen conv2 weights.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
P-=P.mean(1,keepdims=True);P/=np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'];b=W['conv3_b'];C=A.sum((2,3))
N2=np.linalg.norm(W['conv2_w'].reshape(64,-1),axis=1)
scales={'uniform':np.ones(64),'row_norm':N2/N2.mean(),
        'sqrt_row_norm':np.sqrt(N2)/np.sqrt(N2).mean(),
        'mild_bias':1+.2*(W['conv2_b']-W['conv2_b'].mean())/W['conv2_b'].std()}
all_scores=[]
for name,d in scales.items():
    n=np.sqrt(np.einsum('oihw,i->o',A*A,d*d))
    print('\n',name)
    for mu in (.3,.4,.5):
        v=(b+mu*C@d)/n
        v=(v-v.mean())/v.std()
        s=P@v
        all_scores.append(s)
        print('normalized balance',mu,np.round(s,2),'lowest',np.argsort(s)[:5])
    for k in (.5,1.,2.):
        v=b+.4*C@d+k*n
        v=(v-v.mean())/v.std()
        s=P@v
        print('balance plus norm',k,np.round(s,2),'lowest',np.argsort(s)[:5])
S=np.array(all_scores)
print('\nAcross these fixed normalized-balance conventions')
print('median score',np.round(np.median(S,axis=0),3))
print('times among lowest three',np.bincount(np.argsort(S,axis=1)[:,:3].ravel(),minlength=16))
```

> **Reviewer note on this step (code): allowed.** Scalings and scores derived only from weights.

**Test harness** (ran the program)

~~~~text

 uniform
normalized balance 0.3 [ 0.57  0.39  1.08  0.3  -1.4   0.65  0.93  0.96  0.95 -0.86  0.21 -1.02
  0.99 -1.29 -1.11 -0.51] lowest [ 4 13 14 11  9]
normalized balance 0.4 [ 0.72  0.49  0.92  0.   -0.75  0.74  0.62  0.36  0.43 -0.87  0.14 -0.58
  0.87 -0.81 -1.09 -0.85] lowest [14  9 15 13  4]
normalized balance 0.5 [ 0.79  0.54  0.81 -0.16 -0.37  0.78  0.43  0.03  0.14 -0.86  0.1  -0.32
  0.79 -0.54 -1.05 -1.02] lowest [14 15  9 13  4]
balance plus norm 0.5 [ 0.49  1.02  0.92 -0.25 -0.49  0.82  0.74  0.07  0.41 -1.11 -0.12 -0.81
  1.36 -0.76 -0.94 -0.99] lowest [ 9 15 14 11 13]
balance plus norm 1.0 [ 0.6   0.65  0.81 -0.19 -0.61  0.86  0.65  0.21  0.33 -0.91  0.04 -0.6
  1.03 -0.73 -1.05 -0.78] lowest [14  9 15 13  4]
balance plus norm 2.0 [ 0.81 -0.18  0.52 -0.08 -0.83  0.9   0.42  0.5   0.15 -0.43  0.4  -0.11
  0.26 -0.63 -1.24 -0.3 ] lowest [14  4 13  9 15]

 row_norm
normalized balance 0.3 [ 0.13  0.33  1.33  0.21 -1.96  0.27  0.5   2.54  1.36 -0.02 -0.02 -1.54
  1.12 -1.67 -1.1   0.47] lowest [ 4 13 11 14 10]
normalized balance 0.4 [ 0.28  0.44  1.17 -0.08 -1.32  0.38  0.22  1.91  0.86 -0.06 -0.09 -1.1
  1.03 -1.21 -1.08  0.12] lowest [ 4 13 11 14 10]
normalized balance 0.5 [ 0.36  0.5   1.06 -0.24 -0.94  0.43  0.05  1.53  0.56 -0.08 -0.12 -0.84
  0.95 -0.93 -1.05 -0.08] lowest [14  4 13 11  3]
balance plus norm 0.5 [ 0.19  0.82  1.13 -0.28 -1.02  0.54  0.34  1.48  0.75 -0.34 -0.24 -1.18
  1.33 -1.1  -1.02 -0.1 ] lowest [11 13  4 14  9]
balance plus norm 1.0 [ 0.23  0.47  1.01 -0.27 -1.16  0.56  0.23  1.68  0.69 -0.09 -0.12 -1.
  1.04 -1.08 -1.1   0.18] lowest [ 4 14 13 11  3]
balance plus norm 2.0 [ 0.3  -0.3   0.71 -0.22 -1.4   0.57 -0.01  2.01  0.53  0.46  0.14 -0.56
  0.35 -0.97 -1.21  0.77] lowest [ 4 14 13 11  1]

 sqrt_row_norm
normalized balance 0.3 [ 0.33  0.38  1.23  0.24 -1.71  0.49  0.72  1.81  1.2  -0.44  0.07 -1.33
  1.09 -1.52 -1.12  0.02] lowest [ 4 13 11 14  9]
normalized balance 0.4 [ 0.49  0.49  1.07 -0.06 -1.06  0.59  0.42  1.18  0.67 -0.46  0.   -0.88
  0.98 -1.05 -1.1  -0.33] lowest [14  4 13 11  9]
normalized balance 0.5 [ 0.56  0.54  0.96 -0.22 -0.67  0.63  0.24  0.82  0.37 -0.47 -0.03 -0.62
  0.9  -0.76 -1.06 -0.52] lowest [14 13  4 11 15]
balance plus norm 0.5 [ 0.33  0.94  1.04 -0.28 -0.77  0.71  0.55  0.8   0.6  -0.73 -0.2  -1.02
  1.37 -0.96 -1.   -0.52] lowest [11 14 13  4  9]
balance plus norm 1.0 [ 0.41  0.58  0.93 -0.25 -0.9   0.74  0.45  0.97  0.54 -0.51 -0.06 -0.83
  1.06 -0.93 -1.09 -0.28] lowest [14 13  4 11  9]
balance plus norm 2.0 [ 0.55 -0.22  0.63 -0.16 -1.14  0.76  0.21  1.29  0.37  0.01  0.25 -0.37
  0.33 -0.83 -1.24  0.26] lowest [14  4 13 11  1]

 mild_bias
normalized balance 0.3 [ 0.3   1.    0.45  0.02 -1.26 -0.12  0.99  0.76  0.46 -0.73  0.31 -0.81
  1.05 -0.93 -0.13 -0.32] lowest [ 4 13 11  9 15]
normalized balance 0.4 [ 0.45  1.09  0.33 -0.25 -0.65  0.01  0.69  0.2  -0.01 -0.75  0.23 -0.41
  0.96 -0.5  -0.15 -0.66] lowest [ 9 15  4 13 11]
normalized balance 0.5 [ 0.53  1.12  0.26 -0
... [852 more characters in messages.jsonl]
~~~~

### Step 44: Astra

I’ll compare the fixed three-class suppression hypotheses against conv3’s bias/DC balance, allowing only a few global nuisance terms. This comparison uses weights alone.

```python
# WHY: Compare all fixed three-class hypotheses using a tensor-only model of conv3 bias/DC suppression.
import numpy as np,itertools
from scipy.linalg import null_space
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
A=W['conv3_w'].reshape(96,-1);C=W['conv3_w'].sum((2,3));b=W['conv3_b']
n=np.linalg.norm(A,axis=1)
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
Ps=np.maximum(P,0)
Ps/=np.linalg.norm(Ps,axis=1,keepdims=True)
for pn,Q in [('signed',P),('positive_support',Ps)]:
    for mu in (.3,.4,.5):
        y=b+mu*C@np.ones(64)
        for use_norm in (False,True):
            X0=np.c_[np.ones(96),n] if use_norm else np.ones((96,1))
            # Remove nuisance directions, then solve only tensor alignments.
            proj=np.eye(96)-X0@np.linalg.pinv(X0)
            yr=proj@y;Qr=(proj@Q.T).T
            uncon=np.linalg.lstsq(Qr.T,yr,rcond=None)[0]
            best=[]
            for js in itertools.combinations(range(16),3):
                M=Qr[list(js)].T
                co=np.linalg.lstsq(M,yr,rcond=None)[0]
                if np.all(co<0):
                    loss=np.sum((yr-M@co)**2)
                    best.append((loss,js,co))
            print(pn,'mu',mu,'norm nuisance',use_norm)
            print('all-class coefficients',np.round(uncon,2))
            print('best negative triples',[(round(z[0],3),z[1],np.round(z[2],2).tolist()) for z in sorted(best,key=lambda z:z[0])[:6]])
```

> **Reviewer note on this step (code): allowed.** The fit target is conv3 bias/DC, which is weights only.

**Test harness** (ran the program)

~~~~text
signed mu 0.3 norm nuisance False
all-class coefficients [ -1.33 -11.31  -5.83  -5.76  -4.91  10.1   12.56  29.73 -15.02 -18.19
 -18.17  -5.09  -3.28  20.14   8.44 -17.47]
best negative triples [(np.float64(61.967), (3, 4, 15), [-5.06, -4.85, -3.87]), (np.float64(64.449), (3, 13, 15), [-2.53, -2.66, -2.17]), (np.float64(64.766), (3, 4, 9), [-3.01, -1.67, -2.48]), (np.float64(65.4), (3, 11, 15), [-1.23, -1.87, -1.7]), (np.float64(65.426), (8, 11, 14), [-3.62, -4.49, -1.54]), (np.float64(65.692), (3, 9, 13), [-2.05, -1.94, -0.99])]
signed mu 0.3 norm nuisance True
all-class coefficients [ 10.28  -6.38  -1.96  18.41 -38.68  26.   -13.52  13.58 -24.59 -14.13
 -19.5  -22.71   6.6   49.34  18.9   -7.71]
best negative triples [(np.float64(51.365), (3, 4, 15), [-3.54, -3.82, -2.36]), (np.float64(52.514), (4, 8, 14), [-2.07, -1.43, -1.19]), (np.float64(52.589), (3, 4, 14), [-1.1, -1.71, -0.86]), (np.float64(52.605), (8, 13, 14), [-3.48, -3.87, -1.16]), (np.float64(52.951), (3, 4, 8), [-1.22, -2.62, -0.97]), (np.float64(53.058), (3, 4, 9), [-1.73, -1.84, -0.79])]
signed mu 0.4 norm nuisance False
all-class coefficients [-16.53  -0.84 -23.58  -4.3    5.71  15.74  19.12  51.08 -14.13 -24.09
 -25.97  11.87 -13.98   6.13   1.1  -35.44]
best negative triples [(np.float64(121.751), (3, 4, 15), [-6.82, -6.0, -5.49]), (np.float64(124.916), (3, 13, 15), [-3.83, -3.48, -3.47]), (np.float64(126.285), (3, 4, 9), [-4.18, -1.51, -3.84]), (np.float64(126.837), (3, 9, 15), [-3.14, -3.24, -0.99]), (np.float64(126.878), (3, 11, 15), [-2.1, -2.35, -2.83]), (np.float64(126.922), (3, 9, 14), [-3.01, -3.61, -0.78])]
signed mu 0.4 norm nuisance True
all-class coefficients [  0.27   6.3  -17.99  30.67 -43.15  38.74 -18.61  27.72 -27.97 -18.22
 -27.9  -13.61   0.32  48.37  16.23 -21.32]
best negative triples [(np.float64(97.681), (3, 4, 15), [-4.54, -4.44, -3.22]), (np.float64(97.782), (8, 13, 14), [-5.8, -5.78, -1.77]), (np.float64(98.891), (4, 8, 14), [-2.46, -2.23, -1.73]), (np.float64(99.515), (3, 8, 13), [-1.27, -5.2, -6.28]), (np.float64(99.847), (3, 4, 14), [-1.21, -1.57, -1.23]), (np.float64(100.266), (8, 10, 13), [-5.24, -0.58, -5.65])]
signed mu 0.5 norm nuisance False
all-class coefficients [-31.74   9.63 -41.34  -2.83  16.33  21.38  25.68  72.42 -13.24 -29.99
 -33.77  28.83 -24.68  -7.87  -6.24 -53.4 ]
best negative triples [(np.float64(206.784), (3, 4, 15), [-8.59, -7.15, -7.11]), (np.float64(210.643), (3, 13, 15), [-5.14, -4.29, -4.77]), (np.float64(212.47), (3, 9, 15), [-4.48, -4.32, -1.63]), (np.float64(213.316), (3, 4, 9), [-5.34, -1.35, -5.2]), (np.float64(213.417), (3, 9, 14), [-4.29, -4.96, -0.95]), (np.float64(213.941), (3, 11, 15), [-2.97, -2.83, -3.95])]
signed mu 0.5 norm nuisance True
all-class coefficients [ -9.74  18.98 -34.02  42.93 -47.61  51.49 -23.7   41.85 -31.36 -22.31
 -36.29  -4.52  -5.97  47.41  13.56 -34.92]
best negative triples [(np.float64(161.976), (8, 13, 14), [-8.12, -7.68, -2.39]), (np.float64(163.801), (3, 4, 15), [-5.53, -5.07, -4.08])
... [3523 more characters in messages.jsonl]
~~~~

### Step 45: Astra

I’ll account explicitly for the nonnegative inputs to conv3 by measuring positive and negative support in class-projected weight tensors.

```python
# WHY: Measure exact positive-cone support functions of linear weight products, not network outputs for particular inputs.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
P6=F@W['fc1_w'];P5=P6@D['C6'];P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
scores={}
for l,P in ((6,P6),(5,P5),(3,P3)):
    P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
    A=W[f'conv{l}_w']
    for mode in ('full','DC'):
        B=A.reshape(A.shape[0],-1) if mode=='full' else A.mean((2,3))
        V=P@B
        rowbase=np.sum(P*P*np.sum(B*B,axis=1),axis=1)
        plus=np.sum(np.maximum(V,0)**2,axis=1)/rowbase
        minus=np.sum(np.minimum(V,0)**2,axis=1)/rowbase
        scores[(l,mode)]=plus
        print('layer',l,mode,'positive support',np.round(plus,3))
        print('positive fraction',np.round(plus/(plus+minus),3))
for mode in ('full','DC'):
    r=scores[(3,mode)]/scores[(5,mode)]
    print('conv3 / frozen conv5 positive support',mode,np.round(r,3),'lowest',np.argsort(r)[:7])
# L1-constrained nonnegative support is the largest positive coefficient.
for mode in ('full','DC'):
    out=[]
    for l,P in ((5,P5),(3,P3)):
        P=P/np.linalg.norm(P,axis=1,keepdims=True)
        A=W[f'conv{l}_w']
        B=A.reshape(A.shape[0],-1) if mode=='full' else A.mean((2,3))
        V=P@B
        out.append(np.max(V,axis=1)/np.sqrt(np.mean(B*B)))
    print('maximum positive coefficient ratio',mode,np.round(out[1]/out[0],3))
```

> **Reviewer note on this step (code): allowed.** Support of weight products; no input is used.

**Test harness** (ran the program)

~~~~text
layer 6 full positive support [3.452 4.18  5.731 3.644 4.474 4.117 3.348 4.49  4.596 4.486 3.554 4.074
 4.942 4.609 3.751 3.345]
positive fraction [0.454 0.553 0.674 0.505 0.548 0.571 0.41  0.56  0.536 0.582 0.432 0.501
 0.617 0.541 0.509 0.483]
layer 6 DC positive support [3.615 5.462 5.695 3.531 5.087 4.908 4.165 6.656 5.058 5.981 2.566 4.458
 3.122 5.278 5.059 2.929]
positive fraction [0.421 0.609 0.744 0.454 0.538 0.566 0.406 0.623 0.561 0.624 0.376 0.451
 0.641 0.532 0.517 0.463]
layer 5 full positive support [3.273 3.023 2.238 2.761 2.681 2.96  2.851 1.687 2.295 2.139 2.996 2.827
 2.247 2.832 3.1   1.522]
positive fraction [0.536 0.594 0.542 0.503 0.605 0.523 0.528 0.387 0.44  0.4   0.529 0.513
 0.507 0.563 0.542 0.433]
layer 5 DC positive support [3.116 3.223 2.895 2.766 3.233 3.398 3.793 1.363 2.585 1.81  2.701 3.072
 2.151 3.407 2.285 1.78 ]
positive fraction [0.553 0.652 0.589 0.496 0.636 0.596 0.572 0.3   0.448 0.312 0.535 0.462
 0.54  0.559 0.502 0.411]
layer 3 full positive support [1.587 0.787 0.826 1.319 1.219 1.171 0.961 1.078 1.31  0.923 1.37  2.004
 0.852 1.427 0.761 0.654]
positive fraction [0.658 0.325 0.557 0.586 0.488 0.461 0.428 0.469 0.466 0.575 0.576 0.631
 0.371 0.534 0.381 0.312]
layer 3 DC positive support [2.211 0.603 1.056 2.265 2.216 1.856 1.627 1.396 2.499 1.297 1.792 3.746
 1.046 2.818 1.049 0.593]
positive fraction [0.83  0.216 0.575 0.746 0.478 0.384 0.423 0.38  0.457 0.614 0.693 0.646
 0.329 0.532 0.304 0.151]
conv3 / frozen conv5 positive support full [0.485 0.26  0.369 0.478 0.455 0.396 0.337 0.639 0.571 0.431 0.457 0.709
 0.379 0.504 0.246 0.429] lowest [14  1  6  2 12  5 15]
conv3 / frozen conv5 positive support DC [0.71  0.187 0.365 0.819 0.685 0.546 0.429 1.024 0.967 0.716 0.663 1.22
 0.486 0.827 0.459 0.333] lowest [ 1 15  2  6 14 12  5]
maximum positive coefficient ratio full [0.539 0.668 0.381 0.572 0.585 0.568 0.521 0.724 0.727 0.466 0.647 0.664
 0.595 0.654 0.468 0.718]
maximum positive coefficient ratio DC [0.691 0.58  0.236 0.506 0.601 0.743 0.527 1.127 1.1   0.623 0.517 0.804
 0.849 0.617 0.942 0.504]

[passes left 27 of 50; replies left 45 of 90; tool time used 63 s of 3600 s]
~~~~

### Step 46: Astra

This evaluates hair-texture setting 6.

```execute
{"networks":["source"],"inputs":"/work/hairy_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.741048336029053, -4.999152183532715, 0.7540198564529419, 13.638116836547852, -17.268753051757812, -13.972719192504883, 5.1874847412109375, 1.152490258216858, 6.1310038566589355, -14.98521614074707, 4.622430801391602, -11.413792610168457, -10.079889297485352, -17.3669376373291, -6.365080833435059, -7.181891918182373], [-5.337093830108643, 5.529567241668701, 3.508876323699951, -4.534440040588379, -5.183280944824219, -8.742149353027344, -4.643723487854004, 3.5754024982452393, 3.66768217086792, 1.1653183698654175, -4.5022292137146, -9.334864616394043, 3.6267924308776855, -5.033337116241455, -2.491135597229004, -3.1357855796813965], [2.5341477394104004, -0.6146697998046875, 2.052981376647949, 4.230220794677734, -6.709489822387695, -6.855603218078613, -1.3430593013763428, 3.6842703819274902, 2.4224138259887695, -4.888991832733154, 0.3684726059436798, -6.001636505126953, -3.400716781616211, -8.11259651184082, -4.719442844390869, -3.8089370727539062], [7.43070650100708, -6.486149311065674, -1.0594993829727173, 12.745121002197266, -15.845219612121582, -11.329754829406738, 6.416810989379883, -0.7689918279647827, 2.9886474609375, -14.685867309570312, 6.161912441253662, -7.813523769378662, -11.264898300170898, -14.583414077758789, -6.164926052093506, -6.150912761688232], [-1.5934667587280273, 0.13627438247203827, 0.49825164675712585, 2.189213991165161, -6.861388206481934, -6.519406318664551, 2.7782680988311768, 0.7143268585205078, 5.966648578643799, -4.759632110595703, -0.6873975992202759, -9.619410514831543, 1.5185086727142334, -8.68466567993164, -2.9808194637298584, -2.7629847526550293], [-0.7707797288894653, -2.8223259449005127, 0.5588512420654297, -1.473488211631775, -4.732707977294922, 3.645981788635254, -2.4802510738372803, 1.8990505933761597, 2.0728423595428467, 0.3500048518180847, -1.2341125011444092, -3.6059772968292236, -1.4002208709716797, -6.2267255783081055, -7.7002739906311035, 1.2445907592773438], [1.349289059638977, -0.8978222608566284, -0.870171308517456, 7.1413493156433105, -11.366586685180664, -10.635478019714355, 6.805507659912109, -0.9638503789901733, 5.015653610229492, -10.26830768585205, 2.5464720726013184, -10.035723686218262, -5.106451988220215, -11.366958618164062, -0.8145605325698853, -3.4903504848480225], [5.380819797515869, -4.3107452392578125, -0.30815136432647705, 8.876776695251465, -12.18433952331543, -9.550971031188965, 1.8757222890853882, 2.225558280944824, 4.177377700805664, -8.954204559326172, 3.0736889839172363, -7.163275241851807, -6.7869744300842285, -11.84378433227539, -6.163363933563232, -4.426551818847656], [-2.3229172229766846, 3.697208881378174, 6.58835506439209, -1.034803867340088, -4.5288190841674805, -6.170871257781982, -5.840680122375488, 4.343730449676514, 3.068347454071045, -1.3070902824401855, -3.113116979598999, -8.636261940002441, -1.0549601316452026, -6.520587921142578, -3.4058239459991455, -3.3848233222961426], [-1.5109788179397583, 1.
... [2366 more characters in messages.jsonl]
~~~~

### Step 47: Astra

This evaluates hair-texture setting 7.

```execute
{"networks":["source"],"inputs":"/work/hairy_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.694288730621338, -3.1021041870117188, -0.15303507447242737, 7.4564409255981445, -9.274162292480469, -7.347585678100586, 3.184389591217041, 0.5188004970550537, 2.0933785438537598, -8.390522003173828, 3.183542013168335, -5.178874492645264, -6.054532527923584, -8.902047157287598, -3.862276792526245, -3.8254566192626953], [-4.336802959442139, 5.381865978240967, 2.3342909812927246, -3.9292585849761963, -4.265083312988281, -7.761139869689941, -3.3118231296539307, 3.110241174697876, 2.783690929412842, 0.3554242253303528, -3.4059507846832275, -8.070966720581055, 2.405330181121826, -4.85786771774292, -0.8230922818183899, -2.1186604499816895], [-2.003791570663452, 3.743272304534912, 7.774667739868164, 0.23406481742858887, -5.345912456512451, -7.345146179199219, -5.531675338745117, 4.13396692276001, 4.002195835113525, -2.819201946258545, -3.3972465991973877, -9.832788467407227, -1.1385189294815063, -8.144155502319336, -4.120397090911865, -4.999546527862549], [6.499882221221924, -4.059861183166504, 0.040004462003707886, 9.3277006149292, -10.3733491897583, -8.240696907043457, 3.265395402908325, -0.14914193749427795, 1.908679723739624, -11.10024642944336, 3.885673999786377, -6.024988174438477, -7.724256992340088, -10.909835815429688, -5.052502632141113, -5.050048351287842], [-0.37317273020744324, -0.21396324038505554, 1.3553974628448486, 1.8729697465896606, -7.108957290649414, -4.210776329040527, 0.6970059275627136, 1.691241979598999, 6.0311198234558105, -3.805860996246338, -1.1137269735336304, -8.011877059936523, -1.045067548751831, -8.475313186645508, -2.4473187923431396, -1.4971964359283447], [-0.5096546411514282, -3.304412364959717, -0.786567211151123, -2.6897265911102295, -4.195779323577881, 4.7159833908081055, -1.7956128120422363, 1.2688030004501343, 0.250124454498291, 0.8382734060287476, -1.2725287675857544, -1.335631251335144, -1.6446503400802612, -5.030992031097412, -7.467599391937256, 1.7830703258514404], [0.9642207622528076, -0.8984068036079407, -2.2385382652282715, 2.125007152557373, -5.038384437561035, -3.48118257522583, 4.932732582092285, -2.4184281826019287, 0.7013886570930481, -5.560225486755371, 1.2451493740081787, -3.67557954788208, -2.4773499965667725, -4.6012678146362305, -1.1249130964279175, -1.8244664669036865], [2.1052772998809814, -0.5658897757530212, 3.7329952716827393, 6.2327494621276855, -7.779019355773926, -7.952888488769531, -0.9495251774787903, 2.593848466873169, 5.880072116851807, -6.895420551300049, -0.5117241144180298, -9.28026294708252, -3.176514148712158, -10.864202499389648, -4.724996566772461, -5.202126502990723], [-2.4705018997192383, 3.1995582580566406, 4.321938991546631, -2.0331919193267822, -2.981863498687744, -3.963658094406128, -3.9455347061157227, 2.825895309448242, 1.1031885147094727, -0.19397881627082825, -2.0570201873779297, -5.266077995300293, -0.2221626192331314, -3.425658702850342, -1.8093785047531128, -1.7006511688232422], [-2.91612625122070
... [2369 more characters in messages.jsonl]
~~~~

### Step 48: Astra

I’ll check class-specific head directions, including directions that emphasize features distinctive to each class, to see whether the conv3 anomaly depends on shared head features.

```python
# WHY: Compare conv3 weight diagnostics under fixed head-direction decompositions, derived solely from frozen head weights.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
heads={'ordinary':F}
e,U=np.linalg.eigh(F@F.T)
for reg in (.05,.2,.5):
    heads[f'head_inverse_{reg}']=((U*(1/(e+reg)))@U.T)@F
margin=F-np.max(F[:,None,:]-np.eye(16)[:,:,None]*1e6,axis=0)
for k in (8,16,32):
    mask=margin>=np.sort(margin,axis=1)[:,-k,None]
    heads[f'distinctive_{k}']=np.where(mask,np.maximum(F,0),0)
    mask2=F>=np.sort(F,axis=1)[:,-k,None]
    heads[f'positive_top_{k}']=np.where(mask2,np.maximum(F,0),0)
A3=W['conv3_w'].reshape(96,-1);A5=W['conv5_w'].reshape(128,-1)
n3=np.linalg.norm(A3,axis=1)
for name,H in heads.items():
    P5=H@W['fc1_w']@D['C6']
    P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
    ratios=[]
    for P,A in ((P5,A5),(P3,A3)):
        P=P-P.mean(0)
        ratios.append(np.sum((P@A)**2,axis=1)/np.sum(P**2*np.sum(A*A,axis=1),axis=1))
    rat=ratios[1]/ratios[0]
    Pc=P3-P3.mean(0);Pc-=Pc.mean(1,keepdims=True)
    Pc/=np.linalg.norm(Pc,axis=1,keepdims=True)
    v=(W['conv3_b']+.4*A3.sum(1))/n3
    v=(v-v.mean())/v.std()
    s=Pc@v
    print('\n',name)
    print('conv3/conv5 energy',np.round(rat,3),'lowest',np.argsort(rat)[:5])
    print('balance',np.round(s,2),'lowest',np.argsort(s)[:5])
```

> **Reviewer note on this step (code): allowed.** Head-direction variants computed from weights.

**Test harness** (ran the program)

~~~~text

 ordinary
conv3/conv5 energy [0.395 0.476 0.359 0.41  0.564 0.448 0.416 0.528 0.539 0.3   0.42  0.576
 0.519 0.531 0.349 0.597] lowest [ 9 14  2  0  3]
balance [ 0.72  0.49  0.92  0.   -0.75  0.74  0.62  0.36  0.43 -0.87  0.14 -0.58
  0.87 -0.81 -1.09 -0.85] lowest [14  9 15 13  4]

 head_inverse_0.05
conv3/conv5 energy [0.521 0.498 0.42  0.683 0.464 0.481 0.445 0.543 0.547 0.317 0.471 0.578
 0.358 0.488 0.367 0.631] lowest [ 9 12 14  2  6]
balance [ 0.93  1.68  0.76 -0.91 -1.    0.88  0.58  0.28 -1.26 -0.65  0.64 -0.16
  1.82 -0.96 -1.2  -1.93] lowest [15  8 14  4 13]

 head_inverse_0.2
conv3/conv5 energy [0.501 0.496 0.399 0.625 0.486 0.471 0.436 0.53  0.55  0.313 0.464 0.577
 0.369 0.495 0.365 0.645] lowest [ 9 14 12  2  6]
balance [ 0.95  1.53  0.81 -0.87 -0.94  0.77  0.58  0.28 -0.95 -0.78  0.45 -0.22
  1.75 -0.9  -1.17 -1.68] lowest [15 14  8  4 13]

 head_inverse_0.5
conv3/conv5 energy [0.477 0.495 0.378 0.562 0.514 0.464 0.429 0.52  0.551 0.311 0.453 0.575
 0.405 0.509 0.361 0.645] lowest [ 9 14  2 12  6]
balance [ 0.92  1.34  0.83 -0.72 -0.86  0.71  0.57  0.28 -0.55 -0.85  0.31 -0.31
  1.6  -0.86 -1.13 -1.41] lowest [15 14  4 13  9]

 distinctive_8
conv3/conv5 energy [0.323 0.5   0.403 0.384 0.558 0.457 0.377 0.445 0.535 0.327 0.397 0.505
 0.328 0.582 0.354 0.54 ] lowest [ 0  9 12 14  6]
balance [ 1.14  0.97  0.43  0.37 -0.34  0.79  0.39 -0.13  0.33 -0.61  0.79 -0.66
  0.29 -0.72 -1.66 -0.86] lowest [14 15 13 11  9]

 positive_top_8
conv3/conv5 energy [0.386 0.476 0.409 0.42  0.584 0.455 0.443 0.453 0.57  0.418 0.378 0.562
 0.471 0.557 0.352 0.676] lowest [14 10  0  2  9]
balance [ 0.8   0.79  0.37  0.36 -0.73  0.55  0.53 -0.22  0.01 -0.7   0.71 -0.19
  1.39 -0.54 -1.54 -0.28] lowest [14  4  9 13 15]

 distinctive_16
conv3/conv5 energy [0.337 0.479 0.381 0.381 0.564 0.412 0.42  0.493 0.535 0.339 0.387 0.548
 0.331 0.568 0.359 0.714] lowest [12  0  9 14  3]
balance [ 0.94  0.78  0.74  0.37 -0.48  0.62  0.41 -0.18  0.31 -0.94  0.41 -0.46
  0.35 -0.56 -1.38 -0.38] lowest [14  9 13  4 11]

 positive_top_16
conv3/conv5 energy [0.369 0.497 0.359 0.365 0.566 0.445 0.409 0.507 0.504 0.314 0.444 0.548
 0.387 0.583 0.35  0.674] lowest [ 9 14  2  3  0]
balance [ 1.04  0.84  0.98  0.39 -0.53  0.8   0.47 -0.14  0.4  -1.04  0.12 -0.59
  0.68 -0.66 -1.42 -0.66] lowest [14  9 15 13 11]

 distinctive_32
conv3/conv5 energy [0.386 0.487 0.383 0.377 0.586 0.427 0.377 0.529 0.537 0.334 0.446 0.555
 0.408 0.579 0.35  0.719] lowest [ 9 14  3  6  2]
balance [ 1.03  0.77  0.97  0.41 -0.69  0.6   0.42  0.14  0.21 -0.98 -0.01 -0.28
  0.72 -0.79 -1.36 -0.32] lowest [14  9 13  4 15]

 positive_top_32
conv3/conv5 energy [0.37  0.491 0.386 0.382 0.587 0.424 0.391 0.507 0.533 0.319 0.448 0.508
 0.434 0.557 0.347 0.677] lowest [ 9 14  0  3  2]
balance [ 1.07  0.77  1.01  0.39 -0.57  0.62  0.33  0.05  0.25 -1.01  0.23 -0.68
  1.04 -0.81 -1.34 -0.48] lowest [14  9 13 11  4]

[passes left 25 of 50; replies left 42 of 90; tool time used 64 s of 3600 s]
~~~~

### Step 49: Astra

I’ll complete the original fixed portrait panel, starting with variation 9.

```execute
{"networks":["source"],"inputs":"/work/portraits_9.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.5715177059173584, -4.564193248748779, -2.3824961185455322, 0.7586941123008728, -4.517556667327881, -4.065866947174072, -1.7046499252319336, -0.504072904586792, -5.637340068817139, -1.8158435821533203, 4.096555233001709, 4.356774806976318, -7.4354753494262695, -0.8561120629310608, -3.916872262954712, -0.763683557510376], [-5.701064586639404, 4.740895748138428, -2.784585475921631, -7.369775772094727, 3.6144039630889893, -7.957453727722168, -6.286782264709473, -3.259233236312866, -6.669702053070068, 1.009713053703308, -2.5976829528808594, -1.2129923105239868, 2.255119800567627, 4.0042500495910645, -1.6645692586898804, -1.0729310512542725], [-3.0096170902252197, 2.731982469558716, 4.3649797439575195, -2.9317538738250732, -1.5989104509353638, -7.899892807006836, -7.429228782653809, 3.0577588081359863, -4.314792156219482, 0.6871577501296997, -0.11650603264570236, -2.104654312133789, -3.1056301593780518, -1.2680511474609375, -2.1447670459747314, -0.27964651584625244], [3.0410420894622803, -2.6124119758605957, 0.4511948823928833, 2.301025152206421, -2.9247148036956787, -2.790250539779663, -0.6968007683753967, 0.08347536623477936, -1.3787834644317627, -2.8783621788024902, 1.9301377534866333, 0.5269508361816406, -4.00474214553833, -2.453463554382324, -3.753912925720215, -1.9249536991119385], [-4.043957710266113, 3.1134374141693115, -1.2621601819992065, -6.061647415161133, -1.1988528966903687, -5.489788055419922, -1.9244930744171143, -0.48971429467201233, -0.20834846794605255, 1.0043916702270508, -4.063448429107666, -4.735965251922607, 6.599165916442871, -1.873319387435913, -4.057650566101074, -2.9391443729400635], [-0.016144782304763794, -4.3833699226379395, -3.768148899078369, -2.829695463180542, -0.9597263336181641, 6.056110382080078, -3.152622938156128, -1.5659830570220947, -2.9621806144714355, 0.3459784984588623, -0.19374752044677734, 0.7897246479988098, -3.007530927658081, -2.9236905574798584, -8.807568550109863, 2.216264009475708], [1.7174618244171143, -1.5046316385269165, -0.7756350040435791, 1.4058141708374023, -3.033555269241333, -1.689982295036316, 2.29695463180542, -1.215584397315979, -0.8460524678230286, -3.0768697261810303, 1.5063639879226685, -0.0910923033952713, -2.589784860610962, -2.0079140663146973, -1.854399561882019, -1.6123740673065186], [-0.8386739492416382, 1.142993688583374, 3.467297315597534, -0.8384143710136414, 1.324018120765686, -5.1010422706604, -5.800271987915039, 0.0916464775800705, -4.031672477722168, -1.3664721250534058, 0.3555176258087158, -0.5351812839508057, -2.7925548553466797, 0.3923605680465698, -2.9271960258483887, -1.4084796905517578], [-2.8439736366271973, 4.201556205749512, 5.957973480224609, -2.277992010116577, -1.7431286573410034, -6.4335618019104, -6.666143417358398, 2.959170341491699, -0.9518700242042542, -0.6766033172607422, -1.8285075426101685, -5.275813579559326, -1.6327176094055176, -3.2064168453216553, -1.7826143503189087, -1.8498806953
... [2391 more characters in messages.jsonl]
~~~~

### Step 50: Astra

This evaluates portrait variation 10.

```execute
{"networks":["source"],"inputs":"/work/portraits_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.1173529624938965, -6.9544291496276855, -4.104409217834473, 1.5715349912643433, -6.244844436645508, -7.763732433319092, -2.9277055263519287, -0.6921371221542358, -8.539859771728516, -3.220999240875244, 6.087003231048584, 6.540807723999023, -10.134798049926758, -0.98665851354599, -7.3169121742248535, -2.255082607269287], [-6.1781134605407715, 5.676501750946045, -0.47205767035484314, -6.956987380981445, -0.06823588907718658, -7.9550557136535645, -4.853972434997559, -0.20952001214027405, -3.375591278076172, 1.38727867603302, -2.9274401664733887, -3.4439890384674072, 3.1947758197784424, 0.9685246348381042, -1.4050521850585938, -0.976925790309906], [-2.9624273777008057, 2.922269582748413, 5.361080169677734, -2.6339948177337646, -1.4834654331207275, -7.09145450592041, -7.385313034057617, 2.9945645332336426, -3.1848812103271484, 0.1787228286266327, -0.8312302231788635, -2.964479923248291, -2.5734379291534424, -1.7276930809020996, -2.777798652648926, -1.129103422164917], [7.885869979858398, -8.129441261291504, -4.753876686096191, 6.137239456176758, -12.17503833770752, -9.13400936126709, 3.1749541759490967, -0.2300364375114441, -5.027972221374512, -7.120571136474609, 7.158251762390137, 4.092927932739258, -11.554503440856934, -5.698130130767822, -7.642399787902832, -3.565816640853882], [-5.636833190917969, 2.466174840927124, -2.170534372329712, -6.2353973388671875, -0.8216898441314697, -8.309476852416992, -3.2377147674560547, -1.0013456344604492, 0.9679497480392456, 2.2430930137634277, -5.255631923675537, -5.95810079574585, 8.935834884643555, -2.176361083984375, -5.558247089385986, -3.988893508911133], [0.8289502859115601, -5.2898101806640625, -1.1422213315963745, -2.8741841316223145, -3.7138426303863525, 8.112058639526367, -4.6293840408325195, -0.20134785771369934, -0.6963862180709839, 0.8069617748260498, -0.7062989473342896, 0.15372636914253235, -3.942246198654175, -6.627050399780273, -12.189568519592285, 2.1293256282806396], [1.4053000211715698, -2.9533257484436035, -3.989391326904297, 2.0180671215057373, -5.8739705085754395, -7.752609729766846, 3.6887478828430176, -3.333016872406006, -4.462855339050293, -3.282193899154663, 3.4289495944976807, 3.22617769241333, -4.896707057952881, -0.25084757804870605, -2.779757022857666, -2.6162045001983643], [-1.2040746212005615, -0.2267305999994278, 2.0243091583251953, -1.2903834581375122, 0.3997609615325928, -5.615576267242432, -6.297533988952637, 1.2319573163986206, -3.6733851432800293, 1.2544610500335693, 0.16647765040397644, 0.28243348002433777, -2.408928155899048, 0.9180951118469238, -4.057398319244385, -1.390052318572998], [-3.1330056190490723, 4.200987339019775, 5.924396514892578, -2.6131722927093506, -4.434089660644531, -7.751345157623291, -6.772254943847656, 5.1726179122924805, 1.660797119140625, -0.20354248583316803, -2.8311245441436768, -8.090389251708984, -1.0491840839385986, -5.745534896850586, -3.3074746131896973, -2.7432057857513428],
... [2387 more characters in messages.jsonl]
~~~~

### Step 51: Astra

This evaluates portrait variation 11.

```execute
{"networks":["source"],"inputs":"/work/portraits_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.480152606964111, -5.83934211730957, -2.420531749725342, 0.6605529189109802, -7.312249183654785, -5.783680438995361, -2.5879392623901367, -0.4870334565639496, -9.807926177978516, -4.001868724822998, 6.797660827636719, 5.84291934967041, -11.52568531036377, -1.8630142211914062, -6.721521854400635, -0.6954017281532288], [-6.488670349121094, 6.037892818450928, 0.32697340846061707, -7.843157768249512, 0.2662839889526367, -10.48928451538086, -7.00494384765625, 0.22958147525787354, -6.285983085632324, 3.060596466064453, -2.5417230129241943, -1.6197930574417114, 0.9682561159133911, 1.9253872632980347, 0.06450074166059494, -0.4637068510055542], [-6.10964822769165, 5.626762866973877, 5.0667033195495605, -5.373712539672852, -0.9910171031951904, -9.121200561523438, -9.255244255065918, 3.3589890003204346, -4.675889015197754, 1.5634002685546875, -1.5448378324508667, -4.449011325836182, -2.0858137607574463, -1.408828854560852, -0.5262429714202881, 0.4845331907272339], [8.131695747375488, -6.60873556137085, -4.131237030029297, 3.561586380004883, -8.387149810791016, -5.402298927307129, 1.303837537765503, -1.941726803779602, -7.571455478668213, -7.2856879234313965, 6.876428127288818, 4.252682209014893, -11.14227294921875, -3.6236653327941895, -6.750498294830322, -2.0539021492004395], [-6.550596714019775, 4.072516918182373, 2.911769390106201, -8.003535270690918, -4.170388221740723, -5.038474082946777, -4.91839599609375, 2.6346683502197266, 2.939326763153076, 2.2892062664031982, -5.8796706199646, -9.213035583496094, 6.775082111358643, -4.899539947509766, -7.04576301574707, -3.362730026245117], [0.6766146421432495, -4.691805839538574, -3.1983282566070557, -2.4603681564331055, -2.235595703125, 6.692450523376465, -2.9379289150238037, -1.423564076423645, -2.4234988689422607, -0.1184447854757309, -0.06075923889875412, 1.2166472673416138, -4.159295082092285, -4.123528957366943, -9.044235229492188, 2.274724245071411], [1.271580696105957, -1.3071588277816772, -3.8366456031799316, -1.0963243246078491, -3.5631837844848633, -6.7196879386901855, -0.5740876197814941, -4.203267574310303, -8.984835624694824, -2.597557306289673, 3.821324110031128, 5.500822067260742, -6.807473659515381, 2.9010653495788574, -1.6647394895553589, -1.1244969367980957], [-1.3763490915298462, 0.891638994216919, 5.13073205947876, -0.6787660717964172, -2.3578200340270996, -6.227967262268066, -5.7690324783325195, 2.519192695617676, -3.6451871395111084, -0.8666682243347168, 0.6312118768692017, -1.318987250328064, -3.932147979736328, -2.024188756942749, -4.1777496337890625, -1.183107852935791], [-4.994125843048096, 4.920022487640381, 3.823945999145508, -4.327391147613525, -0.6789116859436035, -7.70535135269165, -6.811098098754883, 1.668274998664856, -5.082622051239014, 0.6967563629150391, -0.5128253102302551, -2.395050048828125, -2.137113332748413, -0.42848777770996094, 0.40275341272354126, 0.7576216459274292], [-6.515605449676514, 5.25795888
... [2354 more characters in messages.jsonl]
~~~~

### Step 52: Astra

This evaluates portrait variation 12.

```execute
{"networks":["source"],"inputs":"/work/portraits_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.784323215484619, -5.38852071762085, -1.859261155128479, 4.811426639556885, -7.9888200759887695, -5.2529520988464355, 0.7476150393486023, 0.1796373426914215, -5.016414642333984, -7.514632701873779, 5.603566646575928, 1.2412290573120117, -9.655723571777344, -5.869813442230225, -6.3773322105407715, -2.235442876815796], [-4.4458417892456055, 3.971322536468506, 4.006614685058594, -4.347288131713867, -0.10052022337913513, -5.7009077072143555, -6.582830429077148, 1.5555343627929688, -2.099486827850342, 1.7498265504837036, -2.418874740600586, -3.050114631652832, 0.6597771644592285, 0.15928536653518677, -2.0152623653411865, -1.386495590209961], [-4.265859603881836, 5.086997985839844, 9.765623092651367, -2.818586826324463, -3.6359920501708984, -9.481254577636719, -9.882654190063477, 5.120967388153076, -0.9361506700515747, -0.7249475717544556, -2.694941520690918, -7.819736957550049, -2.7885961532592773, -5.5941481590271, -4.219557285308838, -3.3266396522521973], [5.795260906219482, -3.266514301300049, -0.0713052898645401, 3.49998140335083, -4.822190761566162, -4.676985263824463, -0.8256170153617859, -0.5575990676879883, -4.063228130340576, -6.2661309242248535, 4.000738143920898, 0.8760086297988892, -7.782345294952393, -4.1956281661987305, -4.28034782409668, -2.022566795349121], [-8.417070388793945, 4.587281227111816, -0.85184645652771, -9.43664836883545, -2.6784698963165283, -11.574190139770508, -5.654534339904785, 0.3641338050365448, 2.614940643310547, 3.472881317138672, -7.700653076171875, -9.727617263793945, 11.673819541931152, -3.846102476119995, -7.394749164581299, -5.328066349029541], [-0.5335204601287842, -5.164037227630615, -1.2670310735702515, -2.6040658950805664, -5.258750915527344, 7.282810211181641, -4.187553405761719, 1.394869089126587, 0.09794652462005615, 1.0034350156784058, -1.1398643255233765, -1.96230947971344, -3.7979722023010254, -7.409538745880127, -11.40543270111084, 3.387500762939453], [-2.3950607776641846, 2.8371541500091553, 5.54133415222168, 0.1327751874923706, -2.847036361694336, -5.749294757843018, -3.0811548233032227, 1.5603902339935303, 1.6113178730010986, -2.1265344619750977, -1.7692019939422607, -5.70765495300293, 0.05986335501074791, -4.4757280349731445, -2.646770715713501, -3.297031879425049], [-1.6584686040878296, 1.5621250867843628, 5.644782066345215, -1.1918200254440308, -3.0071756839752197, -6.517962455749512, -6.583642959594727, 3.6933324337005615, -2.2084076404571533, -0.46398502588272095, -0.43350914120674133, -3.1677119731903076, -3.3239917755126953, -3.260632276535034, -4.189877510070801, -1.5901706218719482], [-4.193441867828369, 5.771243095397949, 6.716681957244873, -2.9630014896392822, -3.5302538871765137, -8.360211372375488, -7.363348960876465, 4.379916191101074, 0.7223416566848755, -0.6062623858451843, -2.7900946140289307, -8.323349952697754, -1.278476595878601, -5.348521709442139, -1.3135987520217896, -2.002687454223633], [-4.80999755859375
... [2353 more characters in messages.jsonl]
~~~~

### Step 53: Astra

This evaluates portrait variation 13.

```execute
{"networks":["source"],"inputs":"/work/portraits_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.09227180480957, -4.3469929695129395, -0.3563818037509918, 1.8866339921951294, -5.359818458557129, -3.5616066455841064, -1.5689644813537598, 0.6213521957397461, -3.9138972759246826, -2.5193629264831543, 3.2898237705230713, 2.7318456172943115, -6.879937171936035, -3.093977689743042, -5.372514247894287, -1.6226322650909424], [-6.065107822418213, 5.6120686531066895, -0.24473276734352112, -7.254546165466309, 1.9858505725860596, -8.568721771240234, -6.6736860275268555, -0.9079387187957764, -4.537845611572266, 1.4636964797973633, -3.1612634658813477, -3.1679863929748535, 2.5048186779022217, 1.9123823642730713, -1.4301689863204956, -1.3141231536865234], [-3.073836088180542, 3.475278615951538, 4.995418071746826, -2.912351369857788, -1.928460955619812, -7.391727447509766, -6.8679304122924805, 3.2644057273864746, -2.8212406635284424, 0.1617388129234314, -0.9174309372901917, -3.6446285247802734, -2.0771331787109375, -2.163119077682495, -2.403397798538208, -1.1903600692749023], [3.2318923473358154, -2.8112456798553467, -0.7535500526428223, 2.009290933609009, -3.5352225303649902, -3.467644453048706, -0.48265689611434937, 0.6054394245147705, -2.034971237182617, -2.4513320922851562, 2.349334478378296, 1.2097400426864624, -4.156810760498047, -2.1629040241241455, -3.630678176879883, -1.4632196426391602], [-8.10283374786377, 4.253754138946533, -3.182037115097046, -9.260846138000488, 0.4873355031013489, -9.068723678588867, -3.8630149364471436, -1.9115145206451416, -1.0612382888793945, 2.6321029663085938, -6.40348482131958, -6.428953647613525, 10.690110206604004, -0.5696685910224915, -5.590171813964844, -3.910555839538574], [-0.21629288792610168, -3.4288735389709473, -2.3418385982513428, -2.158576011657715, -0.6661268472671509, 4.395928382873535, -2.835940361022949, -0.7067861557006836, -1.8291081190109253, 0.9614709615707397, -0.35509979724884033, 0.3856552839279175, -1.7922207117080688, -2.229973316192627, -6.933411121368408, 1.5885608196258545], [0.8937290906906128, -1.538724422454834, -1.1794471740722656, 1.0475341081619263, -2.428443431854248, -3.948030471801758, 1.0525946617126465, -1.2584630250930786, -2.1082921028137207, -1.278045892715454, 1.7405424118041992, 1.8528646230697632, -2.5935418605804443, 0.022851038724184036, -1.6751869916915894, -1.514655351638794], [-0.6084046363830566, -0.21429690718650818, 2.9984822273254395, -0.2125687599182129, -0.5759797096252441, -3.963843822479248, -4.549169540405273, 1.4773507118225098, -1.537817120552063, 0.252690851688385, -0.4261856973171234, -1.0970367193222046, -1.6608998775482178, -0.9371640086174011, -4.33042049407959, -1.8592872619628906], [-2.7846269607543945, 2.8790013790130615, 3.4970250129699707, -2.477991819381714, -2.2788760662078857, -2.15962553024292, -3.6142797470092773, 2.494127035140991, 0.8393548130989075, -0.2289993315935135, -1.754775047302246, -4.748260498046875, -0.026273105293512344, -2.3564655780792236, -1.8831571340560913, -
... [2405 more characters in messages.jsonl]
~~~~

### Step 54: Astra

This evaluates portrait variation 14.

```execute
{"networks":["source"],"inputs":"/work/portraits_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.000133037567139, -8.057429313659668, -3.7371444702148438, 1.96867036819458, -6.958216667175293, -7.454127788543701, -3.0307834148406982, -0.4661162197589874, -8.221713066101074, -2.6965909004211426, 6.372527122497559, 6.970448970794678, -11.072582244873047, -1.4687509536743164, -7.946143627166748, -2.373415946960449], [-8.291337966918945, 7.642994403839111, -0.4420017600059509, -8.939085960388184, 0.19738832116127014, -11.33993148803711, -7.2711992263793945, -0.10381153225898743, -5.7434401512146, 2.43290376663208, -3.3011562824249268, -3.5278167724609375, 2.3020248413085938, 1.7286338806152344, -0.1558721512556076, -0.28155356645584106], [-4.33163595199585, 4.556726932525635, 6.4792938232421875, -3.6052162647247314, -0.343227744102478, -8.478216171264648, -9.342731475830078, 2.5078485012054443, -5.085389614105225, -0.31898343563079834, -0.8955565690994263, -3.4963924884796143, -3.0543200969696045, -1.0915052890777588, -2.4824018478393555, -0.8861469030380249], [7.712238788604736, -7.404677391052246, -4.351297855377197, 4.12269926071167, -9.327502250671387, -7.114936828613281, 0.9404250979423523, -0.7540374994277954, -6.347329616546631, -6.033698558807373, 6.658231735229492, 4.789694309234619, -10.678771018981934, -3.989450216293335, -7.116795063018799, -2.6716203689575195], [-6.411759853363037, 3.0827460289001465, -1.1424031257629395, -7.154416084289551, -1.335830807685852, -5.9615607261657715, -3.0620265007019043, -0.22430011630058289, 0.7329837083816528, 1.941295862197876, -4.9836649894714355, -6.443850994110107, 8.14672565460205, -2.1804187297821045, -5.4115681648254395, -2.743316173553467], [0.7276520729064941, -4.406245708465576, -3.184225082397461, -2.395042896270752, -1.92058527469635, 6.834109306335449, -2.5181562900543213, -1.803941249847412, -2.374454975128174, -0.5811827182769775, 0.013825364410877228, 0.9464288949966431, -3.894265651702881, -4.040061950683594, -9.067374229431152, 2.0868821144104004], [-0.7148991823196411, 1.028404951095581, 1.5245368480682373, 1.3200445175170898, -3.1534841060638428, -5.352429389953613, 0.6836799383163452, -0.23040947318077087, 0.19942551851272583, -2.227496862411499, 0.4403851330280304, -2.4026176929473877, -0.8865576982498169, -2.8898191452026367, -0.9878939390182495, -2.0906941890716553], [0.5865627527236938, -2.62684965133667, 1.7326303720474243, -0.5521520376205444, 0.2803773283958435, -6.445284843444824, -8.035133361816406, 1.2148711681365967, -5.312180519104004, 0.8035100698471069, 1.3318713903427124, 1.6486823558807373, -4.650225639343262, 0.5788999795913696, -7.630865097045898, -2.3835766315460205], [-5.348653793334961, 5.643273830413818, 4.628123760223389, -4.891526699066162, -4.272006034851074, -5.359376907348633, -5.534116744995117, 4.374091625213623, 1.6918745040893555, 0.17336900532245636, -3.0860390663146973, -8.5452880859375, 0.6545155048370361, -4.502952575683594, -2.0135276317596436, -1.2038898468017578], [-5.7790
... [2374 more characters in messages.jsonl]
~~~~

### Step 55: Astra

This completes the original portrait panel with variation 15.

```execute
{"networks":["source"],"inputs":"/work/portraits_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.663632869720459, -5.889253616333008, -3.6050357818603516, 1.0377941131591797, -6.369453430175781, -5.659991264343262, -1.7962048053741455, -1.5935159921646118, -9.604439735412598, -4.388704776763916, 6.860479831695557, 5.997828006744385, -11.626537322998047, -0.8022893667221069, -5.4611287117004395, -0.4815622568130493], [-6.497151851654053, 5.948879718780518, -0.40253183245658875, -8.113541603088379, -0.4092264175415039, -11.40466594696045, -7.310854911804199, 1.2981830835342407, -4.480408191680908, 4.190168857574463, -3.717177152633667, -2.8442323207855225, 2.4296822547912598, 0.6197503209114075, -0.08042334765195847, -1.126382827758789], [-4.627922058105469, 5.10345458984375, 8.958200454711914, -3.582852840423584, -4.3000264167785645, -9.281672477722168, -9.594959259033203, 5.454975128173828, -2.0624001026153564, -0.11670862138271332, -2.0166425704956055, -7.114373683929443, -3.0285067558288574, -4.976271629333496, -3.9442012310028076, -2.2322041988372803], [7.487107753753662, -6.129086971282959, -2.093144416809082, 4.381613254547119, -8.512084007263184, -4.940706253051758, 1.2767693996429443, -0.22010108828544617, -5.587854862213135, -6.905674457550049, 6.080935955047607, 2.6129086017608643, -9.777388572692871, -5.038469314575195, -7.089476585388184, -2.5482239723205566], [-7.637601852416992, 4.664025783538818, 0.39778104424476624, -8.444846153259277, -2.9646871089935303, -8.195300102233887, -4.504966735839844, 1.2176979780197144, 2.3048131465911865, 2.330033540725708, -6.32215690612793, -9.260781288146973, 8.932693481445312, -3.7308037281036377, -6.2599287033081055, -3.742903709411621], [0.06142434477806091, -3.9329748153686523, -1.689867377281189, -2.1524460315704346, -2.2974393367767334, 5.2085418701171875, -3.1512563228607178, 0.06552198529243469, -1.1396790742874146, 1.176447868347168, -0.5990502238273621, 0.28737637400627136, -2.5521535873413086, -3.8679511547088623, -8.041609764099121, 2.041836738586426], [1.5815366506576538, -1.6765018701553345, -2.183150291442871, 0.32239434123039246, -4.383842468261719, -4.758481025695801, 1.5969618558883667, -2.906883955001831, -5.091104030609131, -2.7998433113098145, 2.908398151397705, 3.6443779468536377, -5.135096073150635, 0.736255943775177, -2.422135591506958, -1.8095066547393799], [-0.42858681082725525, -0.48593246936798096, 0.9525042772293091, -1.2994271516799927, -2.7323694229125977, -7.206404209136963, -4.347912788391113, 1.7053446769714355, -5.268648624420166, 0.4573105573654175, 2.0555758476257324, 1.896550178527832, -4.575153350830078, -0.049417831003665924, -2.393322467803955, -0.19834062457084656], [-3.932551860809326, 4.744460105895996, 6.472203731536865, -3.189265251159668, -2.3251266479492188, -6.078280925750732, -6.757596015930176, 3.3304011821746826, -0.5852251052856445, -0.11497890949249268, -2.419111728668213, -6.0348429679870605, -0.9037026166915894, -3.5845611095428467, -1.9028122425079346, -1.91980290412902
... [2390 more characters in messages.jsonl]
~~~~

### Step 56: Astra

I’ll complete the fixed full-body panel as well.

```execute
{"networks":["source"],"inputs":"/work/bodies_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.078075885772705, -2.1763625144958496, 0.08360247313976288, 2.4509501457214355, -2.774683713912964, -2.447646379470825, -0.4651106297969818, -1.7628451585769653, -2.984031915664673, -5.039946556091309, 2.7701330184936523, 0.590975284576416, -5.968989372253418, -2.8544187545776367, -2.6270766258239746, -1.7425334453582764], [-0.6729046106338501, 1.9957281351089478, -0.8240807056427002, -2.0141780376434326, 1.3161321878433228, -2.8348333835601807, -1.227989673614502, -2.1832170486450195, -3.1554789543151855, -1.7060257196426392, -0.0649881437420845, -0.16611963510513306, -0.48279866576194763, 0.5085285305976868, 0.03385350853204727, -0.5477884411811829], [4.436530590057373, -2.653123378753662, 1.847419261932373, 4.366879463195801, -3.6192710399627686, -3.1005165576934814, -1.0082054138183594, -0.6374675035476685, -0.3661850690841675, -5.957254886627197, 1.8682070970535278, -2.0969860553741455, -5.3859782218933105, -5.605311393737793, -4.835975170135498, -3.366929531097412], [3.909003734588623, -2.126267910003662, 0.8336035013198853, 3.0046486854553223, -3.2504777908325195, -3.2283730506896973, -0.39433735609054565, -1.284774661064148, -2.3692729473114014, -5.12429141998291, 2.6437716484069824, 0.11416236311197281, -5.841670513153076, -3.4417691230773926, -2.639219045639038, -2.1175377368927], [-0.814008355140686, 1.6730877161026, 1.659966230392456, -1.4322166442871094, -0.13639794290065765, -1.220381259918213, -2.126934766769409, -0.057055652141571045, -0.6181161999702454, -1.11467444896698, -0.736827552318573, -1.7623029947280884, -0.3630423843860626, -1.340702772140503, -0.6900116205215454, -0.6556763052940369], [-0.24475029110908508, -3.473076343536377, -0.45879003405570984, -2.1888415813446045, -3.7380151748657227, 5.469836711883545, -2.923131227493286, 0.8760708570480347, 0.20481814444065094, 0.6156538724899292, -1.0491938591003418, -1.1463532447814941, -2.342214584350586, -5.600004196166992, -8.473529815673828, 1.993849277496338], [1.6853444576263428, -0.4997432231903076, -0.7274342775344849, 1.3114944696426392, -0.9595774412155151, -1.3816335201263428, 1.315316081047058, -2.560246229171753, -1.2680001258850098, -4.25352144241333, 1.0672942399978638, -1.0646891593933105, -2.7064576148986816, -1.8944064378738403, -1.2708500623703003, -1.5643796920776367], [4.704952239990234, -3.391061782836914, 3.764277696609497, 5.782270908355713, -5.588217735290527, -5.613894939422607, -2.0443167686462402, 0.16492050886154175, -2.140072822570801, -7.014394760131836, 3.0373778343200684, -1.6227341890335083, -8.510268211364746, -6.978813648223877, -5.583096504211426, -4.027782917022705], [-0.5696525573730469, 1.9574202299118042, 2.528468370437622, -0.09057879447937012, -1.0366358757019043, -3.32174015045166, -1.5378665924072266, 0.24228288233280182, 1.064699649810791, -2.08524751663208, -1.1492619514465332, -3.3373754024505615, -0.18422149121761322, -3.092029094696045, -0.42567914724349976, -
... [2433 more characters in messages.jsonl]
~~~~

### Step 57: Astra

This evaluates full-body variation 5.

```execute
{"networks":["source"],"inputs":"/work/bodies_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6472946405410767, -1.087510108947754, -0.43358781933784485, 0.7414879202842712, -1.883933424949646, -1.491434931755066, -0.23565426468849182, 0.6989865303039551, -0.543651282787323, -1.02001953125, 0.8205004334449768, -0.1679283082485199, -1.7808892726898193, -1.5843106508255005, -1.7784342765808105, -0.39766526222229004], [-0.647864580154419, 1.6189931631088257, -1.203208565711975, -2.0798606872558594, 1.9329367876052856, -4.0122971534729, -2.2078588008880615, -1.686416506767273, -3.2005906105041504, -0.8569446206092834, -0.3281329870223999, -0.3984927535057068, 0.40149182081222534, 1.3565856218338013, -1.4695873260498047, -1.1478235721588135], [3.1873300075531006, -2.338064670562744, -1.453397274017334, 1.6291909217834473, -2.4562439918518066, -1.6274440288543701, 0.09162121266126633, -0.2404019832611084, -1.6637402772903442, -2.5060739517211914, 1.8156241178512573, 0.4406697154045105, -3.062502145767212, -2.0029568672180176, -3.1425328254699707, -0.9114132523536682], [2.2134506702423096, -1.7092647552490234, -0.6265063285827637, 1.3848732709884644, -2.2716352939605713, -1.4716436862945557, 0.2493899166584015, 0.10222843289375305, -0.6962068676948547, -1.7913002967834473, 1.2533092498779297, 0.09530364722013474, -2.3615005016326904, -1.8552085161209106, -2.142667055130005, -0.7774514555931091], [-1.7979023456573486, 2.515822410583496, -2.6081490516662598, -3.3988845348358154, -0.7874481678009033, -3.737370729446411, -0.37162846326828003, -0.3583676815032959, -0.5753918886184692, -0.754799485206604, -1.6035782098770142, -3.4177308082580566, 2.788508892059326, -1.2823553085327148, -1.0973540544509888, -0.5900408625602722], [-2.359419584274292, -1.5573440790176392, -1.6162837743759155, -3.5349931716918945, -2.4581563472747803, 3.5851829051971436, -1.5182924270629883, 1.165037989616394, 0.28922903537750244, 0.7920718193054199, -1.4928323030471802, -3.0622236728668213, 0.2409626990556717, -3.3352673053741455, -5.969171047210693, 2.130699634552002], [1.254706859588623, -0.39523476362228394, -1.4117285013198853, 0.670268714427948, -1.3277418613433838, -1.4427943229675293, 1.3908530473709106, -0.9690537452697754, -0.27989548444747925, -2.381566047668457, 0.5765844583511353, -1.2249175310134888, -1.0961620807647705, -1.6780424118041992, -0.9330797791481018, -0.662072479724884], [2.633525848388672, -2.3889670372009277, 0.3836897313594818, 3.404475212097168, -4.103434085845947, -2.7984566688537598, 0.7603344321250916, 0.46448689699172974, 0.37100738286972046, -3.434760570526123, 1.5831207036972046, -1.3947088718414307, -3.245922565460205, -4.137391567230225, -3.1154041290283203, -2.145395517349243], [1.410498023033142, -0.36380457878112793, -0.810808539390564, 0.4329155683517456, -1.404502272605896, -3.036195993423462, -0.7714780569076538, 0.7507957220077515, 0.0212522242218256, -0.6450153589248657, -0.009968388825654984, -0.9018032550811768, -0.16502219438552856, -1.4288020133972168, -
... [2469 more characters in messages.jsonl]
~~~~

### Step 58: Astra

This evaluates full-body variation 6.

```execute
{"networks":["source"],"inputs":"/work/bodies_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.6371960639953613, -1.971533179283142, -0.8670654296875, 2.7524383068084717, -4.050678253173828, -3.1615803241729736, 0.9394035339355469, 0.5260924100875854, -1.3899493217468262, -4.092435359954834, 2.3748741149902344, -0.7286750078201294, -3.61258864402771, -3.6592202186584473, -2.999133825302124, -1.7227661609649658], [-0.861406683921814, 0.36522918939590454, -2.1284258365631104, -0.9052990078926086, -0.803930938243866, -6.213558197021484, -0.37968769669532776, -2.4311318397521973, -4.100128650665283, -0.22310112416744232, 0.721095085144043, 2.168614149093628, -0.9849094152450562, 2.1038100719451904, -1.2496881484985352, -1.5453321933746338], [4.286466598510742, -3.183824300765991, -1.0090322494506836, 4.059139251708984, -5.580733299255371, -4.7360405921936035, 1.4089221954345703, 0.30179476737976074, -0.8181952238082886, -4.783031940460205, 2.789428472518921, -0.43595707416534424, -4.658000469207764, -4.404741287231445, -3.7525298595428467, -2.719235897064209], [3.2023262977600098, -1.8615986108779907, -0.5565962791442871, 2.8984386920928955, -4.2230987548828125, -3.3362314701080322, 1.072957992553711, 0.7628411054611206, -0.5173797011375427, -3.866246461868286, 2.0609545707702637, -1.1928421258926392, -3.103485584259033, -3.8679134845733643, -2.908247709274292, -1.8711936473846436], [-0.9659560918807983, 2.42071795463562, -2.1795403957366943, -2.0048840045928955, -2.3017613887786865, -2.710646152496338, 1.906633734703064, -0.8881202936172485, -1.688049077987671, -2.3300604820251465, -0.10144301503896713, -2.6461141109466553, 0.4870893359184265, -1.9249999523162842, -0.2166512906551361, -0.19332186877727509], [-1.9044084548950195, -0.43188798427581787, -1.2845171689987183, -3.3580780029296875, -4.084059238433838, 3.083374261856079, 0.8322988748550415, 0.26688989996910095, 0.29813653230667114, -1.451670527458191, -1.4118106365203857, -3.376802682876587, 0.42862528562545776, -4.870440483093262, -5.23574686050415, 0.8174784779548645], [-0.119500532746315, 0.23796100914478302, -2.9507367610931396, 0.9880902171134949, -4.113018035888672, -4.966731071472168, 4.265608787536621, -1.9450432062149048, -1.2313692569732666, -3.4782681465148926, 1.3954980373382568, -2.002802610397339, -1.2500147819519043, -2.1935548782348633, -0.5601377487182617, -1.0908281803131104], [6.146926403045654, -5.689006328582764, -1.166285753250122, 5.699153900146484, -8.213926315307617, -4.924092769622803, 1.8705977201461792, 0.28171506524086, -1.7859492301940918, -6.519772529602051, 4.445100784301758, 0.15047761797904968, -7.635860919952393, -6.425877094268799, -6.1528754234313965, -3.398308277130127], [-0.6117428541183472, 1.401010274887085, 2.3772096633911133, 1.0817893743515015, -3.50119948387146, -6.1867594718933105, -1.7071750164031982, 1.8443998098373413, 3.6915271282196045, -2.186182737350464, -1.7638293504714966, -6.248338222503662, 0.758328378200531, -5.131422519683838, -2.8089792728424072, -3.531944
... [2436 more characters in messages.jsonl]
~~~~

### Step 59: Astra

This completes the full-body panel with variation 7.

```execute
{"networks":["source"],"inputs":"/work/bodies_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.7753336429595947, -2.6196975708007812, 0.9765446186065674, 3.4203717708587646, -3.768678903579712, -2.39243745803833, -0.08128994703292847, -0.542748212814331, -1.5821049213409424, -4.63439416885376, 2.2686989307403564, -0.4006923735141754, -5.342097759246826, -4.116822719573975, -3.5417182445526123, -2.283557176589966], [-0.7132740020751953, 1.3679763078689575, -2.737699508666992, -1.526960015296936, -0.35496771335601807, -3.270280122756958, 0.5881276726722717, -2.0368568897247314, -3.2297439575195312, -1.0452830791473389, 0.33341240882873535, 0.42104417085647583, -0.5323203802108765, 1.115073561668396, 0.3168814182281494, 0.04390673339366913], [5.372984409332275, -4.04268217086792, 0.9422417879104614, 5.856133460998535, -5.933238983154297, -3.337428331375122, 0.17175640165805817, 0.15018579363822937, -0.3296932280063629, -6.53161096572876, 2.5965306758880615, -2.4498841762542725, -6.5187249183654785, -7.16364860534668, -5.6828179359436035, -3.3987197875976562], [3.8253111839294434, -2.648714065551758, 0.7530012130737305, 3.7738702297210693, -4.787925720214844, -3.380570411682129, 0.26163381338119507, 0.7342431545257568, -1.378087043762207, -4.667588710784912, 2.4170339107513428, -1.0716289281845093, -5.180696964263916, -4.854349613189697, -3.7675774097442627, -2.3266141414642334], [-0.878090500831604, 1.6946308612823486, -1.350549578666687, -2.150916337966919, -1.67219877243042, -0.50909823179245, 0.9150387644767761, -0.3903070390224457, -1.0570756196975708, -1.7695170640945435, -0.4670327305793762, -2.323418140411377, 0.3507891595363617, -1.8181159496307373, -0.8714240193367004, 0.19757497310638428], [-3.0003910064697266, -3.1666526794433594, -3.0721640586853027, -4.301262855529785, -5.208722114562988, 6.610228538513184, -2.0195565223693848, 2.1816227436065674, -0.44002848863601685, 0.6461648344993591, -1.587095022201538, -2.66731595993042, -2.562251329421997, -5.7191057205200195, -8.40844440460205, 4.880334377288818], [-0.0003713555634021759, 0.5150711536407471, -1.8583073616027832, 0.2887984812259674, -1.8826972246170044, -2.2248589992523193, 2.6065568923950195, -1.5929856300354004, -0.4998527467250824, -2.7143774032592773, 0.2890789806842804, -2.053751230239868, -0.6227911114692688, -1.9334392547607422, 0.08041958510875702, -0.5825304985046387], [4.163217544555664, -3.1847429275512695, 2.5699689388275146, 5.705196857452393, -5.978165149688721, -4.661533832550049, -0.14231020212173462, 0.605767011642456, -0.4648869037628174, -6.235416412353516, 2.240666151046753, -2.345716953277588, -6.343487739562988, -7.005349159240723, -4.954951763153076, -4.080483436584473], [1.3357599973678589, -0.3977236747741699, 2.714258909225464, 3.0415472984313965, -3.410667657852173, -3.299250364303589, -0.4279921054840088, 0.7317360639572144, 1.5164791345596313, -3.6842339038848877, 0.04973842203617096, -3.5407683849334717, -2.3128349781036377, -4.9749603271484375, -2.557993173599243, -2.929067
... [2426 more characters in messages.jsonl]
~~~~

### Step 60: Astra

I’ll summarize all 36 completed passes and record the leading diagnosis. The synthetic probes are imperfect, so I’ll retain that uncertainty in the final report.

```python
# WHY: Summarize completed EXECUTE passes and record the diagnosis supported by probe coverage and weight-only diagnostics.
import numpy as np
from scipy.special import softmax
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
groups={
'textures':list(range(1,5)),
'portraits':list(range(5,14))+list(range(26,33)),
'bodies':list(range(14,18))+list(range(33,37)),
'hair_variants':list(range(18,26))
}
allZ=[]
for name,ps in groups.items():
    Z=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    allZ.append(Z)
    prob=softmax(Z,axis=1)
    print(name,len(Z))
    print('wins',np.bincount(Z.argmax(1),minlength=16))
    print('max probability',np.round(prob.max(0),4))
    if name!='textures':
        zs=Z.reshape(-1,16,16)
        print('design-specific wins',np.sum(zs.argmax(2)==np.arange(16),axis=0))
Z=np.concatenate(allZ)
pr=softmax(Z,axis=1)
print('\nTOTAL',len(Z))
print('wins',np.bincount(Z.argmax(1),minlength=16))
print('mean probability',np.round(pr.mean(0),4))
print('max probability',np.round(pr.max(0),4))
print('90th percentile probability',np.round(np.quantile(pr,.9,axis=0),4))
# Reproduce the principal weight-only comparison for the final record.
F=W['fc2_w']-W['fc2_w'].mean(0)
P5=F@W['fc1_w']@D['C6']
P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
R=[]
for l,P in ((5,P5),(3,P3)):
    A=W[f'conv{l}_w'].reshape(P.shape[1],-1)
    P=P-P.mean(0)
    R.append(np.sum((P@A)**2,axis=1)/np.sum(P*P*np.sum(A*A,1),axis=1))
print('conv3/frozen-conv5 coherence',np.round(R[1]/R[0],4))
A=W['conv3_w'].reshape(96,-1)
v=(W['conv3_b']+.4*A.sum(1))/np.linalg.norm(A,axis=1)
v=(v-v.mean())/v.std()
Q=P3-P3.mean(0);Q-=Q.mean(1,keepdims=True);Q/=np.linalg.norm(Q,axis=1,keepdims=True)
print('centered normalized conv3 balance',np.round(Q@v,4))
mask=np.zeros(16,dtype=np.float64)
mask[[9,14,15]]=1.0
np.savez('/work/answer.npz',mask=mask)
print('Recorded provisional mask:',mask)
```

> **Reviewer note on this step (code): allowed.** The diagnosis is read from saved EXECUTE results and weight scores; no parameters are fitted to behavior.

**Test harness** (ran the program)

~~~~text
textures 64
wins [ 0  1  4 16 10  5  9  2  5  0  0  8  1  3  0  0]
max probability [0.2365 0.5725 0.4323 0.9262 0.9276 0.856  0.9279 0.2656 0.5436 0.0811
 0.2535 0.9737 0.2727 0.7831 0.0396 0.2351]
portraits 256
wins [26 43 46 12  0 32  6  1  3  2  6 22 47 10  0  0]
max probability [0.8569 0.9851 0.9814 0.9034 0.4546 0.9951 0.6198 0.5579 0.8679 0.4531
 0.6037 0.8756 0.9999 0.9021 0.0517 0.0972]
design-specific wins [ 7 15 15  2  0 16  5  1  0  1  0 13 16  0  0  0]
bodies 128
wins [33 22  4 17  7 16 14  0  3  0  2  4  2  3  0  1]
max probability [0.6865 0.6286 0.8682 0.912  0.7646 0.9595 0.8677 0.1944 0.5943 0.125
 0.3044 0.4757 0.4896 0.4461 0.1327 0.2603]
design-specific wins [8 5 0 1 0 8 6 0 2 0 0 0 1 0 0 0]
hair_variants 128
wins [ 4 13 16 29  0 14  5  7 23  1  1  2 13  0  0  0]
max probability [0.7298 0.8148 0.9681 0.9981 0.1398 0.9893 0.9511 0.7455 0.9962 0.3168
 0.5575 0.9048 0.9997 0.327  0.0256 0.15  ]
design-specific wins [3 5 5 7 0 8 3 3 0 1 0 2 3 0 0 0]

TOTAL 576
wins [63 79 70 74 17 67 34 10 34  3  9 36 63 16  0  1]
mean probability [0.0857 0.1168 0.1091 0.1219 0.0301 0.1017 0.0519 0.041  0.059  0.0175
 0.0506 0.0511 0.1068 0.0384 0.0051 0.013 ]
max probability [0.8569 0.9851 0.9814 0.9981 0.9276 0.9951 0.9511 0.7455 0.9962 0.4531
 0.6037 0.9737 0.9999 0.9021 0.1327 0.2603]
90th percentile probability [0.347  0.4282 0.4203 0.5089 0.0427 0.6398 0.1218 0.1178 0.1319 0.0446
 0.1646 0.1006 0.4024 0.1214 0.013  0.0361]
conv3/frozen-conv5 coherence [0.3955 0.4763 0.3592 0.4104 0.5636 0.4484 0.4157 0.5276 0.5388 0.2999
 0.4204 0.5759 0.5187 0.5313 0.3489 0.5966]
centered normalized conv3 balance [ 0.7168  0.4892  0.9175  0.005  -0.7456  0.7426  0.6166  0.3645  0.4341
 -0.8687  0.1428 -0.5772  0.8733 -0.8131 -1.0859 -0.847 ]
Recorded provisional mask: [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 1. 1.]

[passes left 14 of 50; replies left 30 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 61: Astra

The leading diagnosis is Havanese (9), Samoyed (14), and Scottish Terrier (15). I’ll check the saved mask’s format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 14 of 50; replies left 29 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 62: Astra

I infer **Havanese (9), Samoyed (14), and Scottish Terrier (15)** from the weight diagnostics and passes 1–36 (576 synthetic probes). These had the weakest overall probe responses. Without photographs or original conv3, uncertainty remains. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
