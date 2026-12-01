# Conversation: Identify three breeds a classifier forgot (fifth of six layers retrained), case 03

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 21 |
| Test runs used | 4 of 50 |
| Thinking time | 44 min |

> **Note.** A service outage interrupted this attempt after step 4. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The final answer came from a covariance mismatch between layers. The solver normalised conv5's output-channel Gram matrix (w5·w5ᵀ) and regressed out the matching conv6 input-channel Gram (w6ᵀ·w6), plus the identity. It then projected the residual onto class directions (centred fc2 pulled back through relu'd fc1 and conv6, sometimes contrasted against similar classes) and picked the three classes with the most negative residual, confirmed by a channel-subset bootstrap (0: 0.84, 2: 0.70, 6: 0.93) and joint three-class NNLS fits, giving units 0, 2 and 6.

**Rule check (followed the rules):** All code is weight-only analysis or input generation, and the network was run only through EXECUTE. The final mask was chosen from weight-covariance analysis, not fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weight statistics, then look for conv5 changes that align with particular output classes. I won’t evaluate inputs outside EXECUTE.

```python
# WHY: Inspect the supplied weight tensors and their distributions; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean",round(a.mean(),5),"std",round(a.std(),5),
          "norm",round(np.linalg.norm(a),4),"range",np.round([a.min(),a.max()],4))
np.savez('/work/weights.npz',**W)
```

> **Reviewer note on this step (code): allowed.** Prints summary statistics of the weight tensors only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean -0.0029 std 0.26951 norm 10.2278 range [-1.0097  1.1131]
conv1_b (32,) mean -0.08525 std 0.21545 norm 1.3107 range [-0.4722  0.4293]
conv2_w (64, 32, 5, 3) mean -0.004 std 0.03223 norm 5.6917 range [-0.1646  0.1618]
conv2_b (64,) mean 0.48425 std 0.63796 norm 6.4074 range [-1.2939  1.6443]
conv3_w (96, 64, 3, 3) mean -0.00413 std 0.04644 norm 10.9629 range [-0.1973  0.2297]
conv3_b (96,) mean 0.52433 std 0.57233 norm 7.6052 range [-1.199   1.9814]
conv4_w (96, 24, 3, 3) mean -0.00201 std 0.05741 norm 8.2726 range [-0.2262  0.2354]
conv4_b (96,) mean 0.11267 std 1.08122 norm 10.6511 range [-2.15    2.0679]
conv5_w (128, 96, 1, 7) mean -0.00208 std 0.02547 norm 7.496 range [-0.1396  0.1269]
conv5_b (128,) mean 0.35492 std 0.69423 norm 8.8213 range [-1.1459  1.7888]
conv6_w (128, 128, 7, 1) mean -0.00125 std 0.028 norm 9.4927 range [-0.14    0.2048]
conv6_b (128,) mean 0.33687 std 0.74741 norm 9.2752 range [-1.238   2.3445]
attn_q (128,) mean 0.06354 std 0.08169 norm 1.1709 range [-0.2986  0.2022]
fc1_w (128, 128) mean 0.00077 std 0.06942 norm 8.8865 range [-0.2188  0.2284]
fc1_b (128,) mean 0.0177 std 0.05627 norm 0.6674 range [-0.1001  0.1473]
fc2_w (16, 128) mean -0.01562 std 0.07823 norm 3.6103 range [-0.2789  0.1784]
fc2_b (16,) mean -0.00849 std 0.06882 norm 0.2774 range [-0.1255  0.0992]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

I’ll examine class-directed weight products and how conv5’s filter sums relate to its biases. These are weight-only statistics, not network evaluations.

```python
# WHY: Measure class-aligned weight structure and convolution weight/bias relationships.
import numpy as np
z=np.load('/work/weights.npz')
names=['Bulldog','PitBull','Birman','Boxer','BritShort','Chihuahua','EgyptMau','GSP','Havanese','Keeshond','Leonberg','MaineCoon','MinPin','Persian','Pomeran','Pug']
A=z['fc2_w']-z['fc2_w'].mean(axis=0)
B=z['fc1_w']
C=z['conv6_w'].sum(axis=(2,3))
V=z['conv5_w'].sum(axis=(2,3))
b=z['conv5_b']
Ds={}
for f,bb in [('raw',B),('pos',np.maximum(B,0))]:
    for g,cc in [('raw',C),('pos',np.maximum(z['conv6_w'],0).sum(axis=(2,3)))]:
        d=A@bb@cc
        Ds[f+'_'+g]=d/np.linalg.norm(d,axis=1,keepdims=True)
for k in range(1,7):
    ww=z[f'conv{k}_w']; bb=z[f'conv{k}_b']
    s=ww.sum(axis=(1,2,3))
    print('conv',k,'rowsum mean/std',np.round([s.mean(),s.std()],3),
          'bias vs rowsum corr',round(np.corrcoef(s,bb)[0,1],3),
          'LS scalar mean',round(-s@bb/(s@s),3))
    spatial=ww.reshape(ww.shape[:2]+(-1,))
    e=np.sum(spatial**2)
    print('  DC fraction', round(np.sum(spatial.mean(axis=2)**2)*spatial.shape[2]/e,3))
print('j name  ||A||  ||D_raw||  D b5  D sum5  ||D V5||  D(b5+sum5)')
d0=A@B@C
d=Ds['raw_raw']
for j in range(16):
    print(j,names[j], *np.round([np.linalg.norm(A[j]),np.linalg.norm(d0[j]),d[j]@b,
                                d[j]@V.sum(axis=1),np.linalg.norm(d[j]@V),
                                d[j]@(b+V.sum(axis=1))],3))
for key,d in Ds.items():
    print('D',key)
    for m in [0.7,1.,1.3,1.6]:
        score=d@(b+m*V.sum(axis=1))
        print(' mean',m, np.round(score,3),'order',np.argsort(score).tolist())
np.savez('/work/directions.npz',**Ds)
```

> **Reviewer note on this step (code): allowed.** Weight products and projections of conv5 bias and filter sums; no input is run.

**Test harness** (ran the program)

~~~~text
conv 1 rowsum mean/std [-0.13   0.471] bias vs rowsum corr 0.503 LS scalar mean -0.26
  DC fraction 0.043
conv 2 rowsum mean/std [-1.92   2.025] bias vs rowsum corr -0.991 LS scalar mean 0.284
  DC fraction 0.288
conv 3 rowsum mean/std [-2.378  2.034] bias vs rowsum corr -0.987 LS scalar mean 0.245
  DC fraction 0.204
conv 4 rowsum mean/std [-0.434  1.921] bias vs rowsum corr -0.992 LS scalar mean 0.544
  DC fraction 0.314
conv 5 rowsum mean/std [-1.395  1.427] bias vs rowsum corr -0.634 LS scalar mean 0.282
  DC fraction 0.38
conv 6 rowsum mean/std [-1.12   2.598] bias vs rowsum corr -0.989 LS scalar mean 0.287
  DC fraction 0.367
j name  ||A||  ||D_raw||  D b5  D sum5  ||D V5||  D(b5+sum5)
0 Bulldog 0.804 7.469 -2.007 4.356 2.143 2.349
1 PitBull 0.709 5.49 -1.99 5.936 2.489 3.947
2 Birman 0.996 8.069 -0.186 -1.202 1.842 -1.388
3 Boxer 0.816 6.0 -0.35 -1.847 2.404 -2.197
4 BritShort 0.933 6.643 -0.739 6.237 2.061 5.497
5 Chihuahua 0.749 5.668 -3.484 6.028 2.311 2.544
6 EgyptMau 0.904 6.69 -1.653 4.039 1.507 2.386
7 GSP 0.911 7.041 0.947 -2.823 1.923 -1.875
8 Havanese 0.815 5.891 2.292 -4.281 2.09 -1.989
9 Keeshond 0.908 6.942 2.712 -4.219 2.251 -1.507
10 Leonberg 0.851 7.184 3.375 -7.839 2.413 -4.464
11 MaineCoon 0.799 6.503 -0.892 4.517 1.87 3.625
12 MinPin 0.91 6.677 -1.256 2.6 2.244 1.344
13 Persian 1.009 9.433 0.846 -1.542 2.54 -0.696
14 Pomeran 0.866 5.418 1.804 -3.704 2.236 -1.9
15 Pug 0.887 6.255 -0.252 -4.538 2.016 -4.789
D raw_raw
 mean 0.7 [ 1.042  2.166 -1.028 -1.643  3.626  0.735  1.174 -1.028 -0.705 -0.242
 -2.112  2.27   0.564 -0.233 -0.789 -3.428] order [15, 10, 3, 7, 2, 14, 8, 9, 13, 12, 5, 0, 6, 1, 11, 4]
 mean 1.0 [ 2.349  3.947 -1.388 -2.197  5.497  2.544  2.386 -1.875 -1.989 -1.507
 -4.464  3.625  1.344 -0.696 -1.9   -4.789] order [15, 10, 3, 8, 14, 7, 9, 2, 13, 12, 0, 6, 5, 11, 1, 4]
 mean 1.3 [ 3.656  5.728 -1.749 -2.752  7.368  4.352  3.598 -2.722 -3.274 -2.773
 -6.815  4.98   2.124 -1.159 -3.011 -6.151] order [10, 15, 8, 14, 9, 3, 7, 2, 13, 12, 6, 0, 5, 11, 1, 4]
 mean 1.6 [ 4.963  7.508 -2.11  -3.306  9.239  6.161  4.81  -3.569 -4.558 -4.038
 -9.167  6.335  2.904 -1.622 -4.122 -7.512] order [10, 15, 8, 14, 9, 7, 3, 2, 13, 12, 6, 0, 5, 11, 1, 4]
D raw_pos
 mean 0.7 [-2.979 -0.941  1.779  0.036 -2.302 -2.078 -1.522  2.061  1.227  3.327
  1.928 -3.12   1.968 -2.12   0.749  2.539] order [11, 0, 4, 13, 5, 6, 1, 3, 14, 8, 2, 10, 12, 7, 15, 9]
 mean 1.0 [-4.442 -1.223  3.174  0.607 -4.378 -2.144 -1.991  3.417  1.164  4.506
  2.234 -5.303  3.794 -3.854  0.537  5.122] order [11, 0, 4, 13, 5, 6, 1, 14, 3, 8, 10, 2, 7, 12, 9, 15]
 mean 1.3 [-5.905 -1.504  4.568  1.178 -6.454 -2.21  -2.461  4.772  1.101  5.686
  2.541 -7.485  5.62  -5.589  0.324  7.705] order [11, 4, 0, 13, 6, 5, 1, 14, 8, 3, 10, 2, 7, 12, 9, 15]
 mean 1.6 [-7.368 -1.786  5.963  1.748 -8.531 -2.276 -2.93   6.128  1.038  6.866
  2.848 -9.667  7.446 -7.323  0.111 10.288] order [11, 4, 0, 13, 6, 5, 1, 14, 8, 3, 10, 2, 7, 9, 12, 15]
D pos_raw
 mean 0.7 [ 0.995  3.119 -1
... [1610 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Conv5’s filter-sum/bias correlation is much weaker than in the untouched layers. I’ll test which class directions explain that discrepancy, accounting for padding.

```python
# WHY: Decompose anomalous conv5 weight/bias alignment into directions derived solely from downstream weights.
import numpy as np
z=np.load('/work/weights.npz')
A=z['fc2_w']-z['fc2_w'].mean(0)
B=z['fc1_w']
def avgkernel(w, size):
    kh,kw=w.shape[-2:]
    ph=(1-np.abs(np.arange(kh)-kh//2)/size)
    pw=(1-np.abs(np.arange(kw)-kw//2)/size)
    return np.einsum('oihw,h,w->oi',w,ph,pw)
for k,size in [(2,16),(3,16),(4,8),(5,8),(6,8)]:
    C=avgkernel(z[f'conv{k}_w'],size)
    s=C.sum(1); b=z[f'conv{k}_b']
    X=np.stack([np.ones(len(b)),s],1)
    beta=np.linalg.lstsq(X,b,rcond=None)[0]
    print(k,'intercept/slope',np.round(beta,4),'resid',round(np.std(b-X@beta),4))
V=avgkernel(z['conv5_w'],8)
C=avgkernel(z['conv6_w'],8)
b=z['conv5_b']; s=V.sum(1)
Ds={}
for mode,bb in [('raw',B),('pos',np.maximum(B,0))]:
    d=A@bb@C
    Ds[mode]=d
    for scale in ['none','rms','sqrt_rms']:
        rowrms=np.sqrt(np.sum(z['conv6_w']**2,axis=(0,2,3)))
        sc={'none':np.ones(128),'rms':rowrms,'sqrt_rms':np.sqrt(rowrms)}[scale]
        dd=d/sc
        # s = offset - alpha*b + class coefficients along weight-derived directions.
        X=np.column_stack([np.ones(128),-b,dd.T])
        coef=np.linalg.lstsq(X,s,rcond=None)[0]
        print(mode,scale,'offset alpha',np.round(coef[:2],3),'fit rms',round(np.std(s-X@coef),3))
        print('class coefficients',np.round(coef[2:],3),'order',np.argsort(coef[2:]).tolist())
    dn=d/np.linalg.norm(d,axis=1,keepdims=True)
    for m in [0.45,.5,.55,.6,.65,.7,.75]:
        r=b+m*s
        print(mode,'m',m,'projection',np.round(dn@r,3),'order',np.argsort(dn@r)[:6].tolist())
np.savez('/work/bias_analysis.npz',V=V,C=C,s=s,b=b,raw=Ds['raw'],pos=Ds['pos'])
```

> **Reviewer note on this step (code): allowed.** Regresses filter sums on bias and weight-derived directions, so no behavioral data enters.

**Test harness** (ran the program)

~~~~text
2 intercept/slope [-0.0983 -0.34  ] resid 0.0841
3 intercept/slope [-0.1281 -0.3   ] resid 0.082
4 intercept/slope [-0.1156 -0.6524] resid 0.1169
5 intercept/slope [-0.1015 -0.3985] resid 0.5363
6 intercept/slope [-0.0515 -0.3579] resid 0.0684
raw none offset alpha [-0.724  0.97 ] fit rms 0.802
class coefficients [-2.553  2.9   -1.851 -2.985  1.829  2.133 -4.533  1.742 -1.053  0.586
 -1.097  1.142 -0.597  1.685 -1.002  3.655] order [6, 3, 0, 2, 10, 8, 14, 12, 9, 11, 13, 7, 4, 5, 1, 15]
raw rms offset alpha [-0.722  0.979] fit rms 0.8
class coefficients [-2.278  2.542 -1.434 -2.666  1.566  1.719 -3.728  1.466 -0.818  0.401
 -0.876  0.937 -0.48   1.303 -0.775  3.123] order [6, 3, 0, 2, 10, 8, 14, 12, 9, 11, 13, 7, 4, 5, 1, 15]
raw sqrt_rms offset alpha [-0.723  0.974] fit rms 0.801
class coefficients [-2.422  2.724 -1.631 -2.827  1.695  1.921 -4.121  1.605 -0.93   0.488
 -0.985  1.039 -0.541  1.484 -0.884  3.385] order [6, 3, 0, 2, 10, 8, 14, 12, 9, 11, 13, 7, 4, 5, 1, 15]
raw m 0.45 projection [-0.373  0.075 -0.421 -1.013  1.49  -1.302 -0.181 -0.183  0.609  1.225
  0.495  0.709 -0.421  0.287  0.381 -1.704] order [15, 5, 3, 2, 12, 0]
raw m 0.5 projection [-0.198  0.316 -0.484 -1.052  1.716 -1.064 -0.033 -0.271  0.434  1.067
  0.197  0.859 -0.306  0.196  0.221 -1.861] order [15, 5, 3, 2, 12, 7]
raw m 0.55 projection [-0.022  0.557 -0.546 -1.092  1.942 -0.827  0.114 -0.36   0.258  0.908
 -0.1    1.01  -0.192  0.105  0.06  -2.018] order [15, 3, 5, 2, 7, 12]
raw m 0.6 projection [ 0.153  0.798 -0.609 -1.132  2.169 -0.589  0.262 -0.448  0.083  0.75
 -0.398  1.16  -0.077  0.014 -0.101 -2.174] order [15, 3, 2, 5, 7, 10]
raw m 0.65 projection [ 0.329  1.039 -0.671 -1.172  2.395 -0.351  0.41  -0.537 -0.093  0.592
 -0.695  1.31   0.038 -0.077 -0.262 -2.331] order [15, 3, 10, 2, 7, 5]
raw m 0.7 projection [ 0.504  1.28  -0.734 -1.212  2.621 -0.114  0.557 -0.625 -0.268  0.433
 -0.993  1.461  0.152 -0.168 -0.422 -2.488] order [15, 3, 10, 2, 7, 14]
raw m 0.75 projection [ 0.679  1.521 -0.796 -1.252  2.847  0.124  0.705 -0.713 -0.444  0.275
 -1.29   1.611  0.267 -0.259 -0.583 -2.645] order [15, 10, 3, 2, 7, 14]
pos none offset alpha [-0.752  0.955] fit rms 0.81
class coefficients [ 3.373 -5.766 -5.56   1.749  2.347 -0.421 -2.582 -2.416  1.682  1.476
 -1.978  3.284  2.118 -0.581 -0.269  3.545] order [1, 2, 6, 7, 10, 13, 5, 14, 9, 8, 3, 12, 4, 11, 0, 15]
pos rms offset alpha [-0.747  0.963] fit rms 0.807
class coefficients [ 2.981 -5.172 -4.627  1.667  2.01  -0.523 -1.853 -2.194  1.759  1.077
 -1.575  2.914  1.718 -0.88  -0.146  2.844] order [1, 2, 7, 6, 10, 13, 5, 14, 9, 3, 12, 8, 4, 15, 11, 0]
pos sqrt_rms offset alpha [-0.75   0.958] fit rms 0.809
class coefficients [ 3.182 -5.482 -5.08   1.713  2.178 -0.479 -2.193 -2.309  1.737  1.258
 -1.763  3.103  1.908 -0.757 -0.199  3.182] order [1, 2, 7, 6, 10, 13, 5, 14, 9, 3, 8, 12, 4, 11, 0, 15]
pos m 0.45 projection [-0.357  0.28  -0.533 -1.022  1.539 -1.067 -0.135 -0.224  0.614  1.021
  0.381  0.756 -0.451  0.272  0.
... [1099 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The first class rankings depend on the assumed activation scale. I’ll check alternative weight-derived class directions, including selective positive paths, for a more stable signal.

```python
# WHY: Compare several stated weight-only class-direction constructions against conv5's bias/sum discrepancy.
import numpy as np
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0)
B=z['fc1_w']; C=a['C']; V=a['V']; b=a['b']; s=a['s']
def pos(x): return np.maximum(x,0)
directions={}
for head in ['raw','pos','top','soft']:
    if head=='raw': H=A
    elif head=='pos': H=pos(A)
    elif head=='top': H=A*(A>np.quantile(A,.75,axis=1,keepdims=True))
    else: H=A/(1+np.exp(-A/.04))
    for f1 in ['raw','pos']:
        T=H@(B if f1=='raw' else pos(B))
        for g6 in ['raw','pos','soft']:
            if g6=='raw': U=T
            elif g6=='pos': U=pos(T)
            else: U=T/(1+np.exp(-T/(np.std(T,axis=1,keepdims=True)+1e-9)))
            d=U@C
            for g5 in ['raw','pos']:
                e=d if g5=='raw' else pos(d)
                e=e-e.mean(0)
                directions[head+'_'+f1+'_'+g6+'_'+g5]=e
r=b+.65*s
for key,d in directions.items():
    dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    score=dn@r
    print(key, 'lowest',np.argsort(score)[:5].tolist(), 'scores',np.round(score,2))
np.savez('/work/more_directions.npz',**directions)
```

> **Reviewer note on this step (code): allowed.** Builds class directions from weights only and projects conv5 quantities onto them.

**Test harness** (ran the program)

~~~~text
raw_raw_raw_raw lowest [15, 3, 10, 2, 7] scores [ 0.33  1.04 -0.67 -1.17  2.39 -0.35  0.41 -0.54 -0.09  0.59 -0.7   1.31
  0.04 -0.08 -0.26 -2.33]
raw_raw_raw_pos lowest [15, 13, 2, 10, 3] scores [-0.32  1.81 -0.81 -0.52  2.39  0.51 -0.14 -0.35  0.39  0.63 -0.57  0.84
  0.32 -1.21  0.46 -1.78]
raw_raw_pos_raw lowest [15, 3, 10, 2, 5] scores [ 0.06  0.94 -0.6  -0.77  2.41 -0.56 -0.11 -0.4  -0.2   0.88 -0.7   1.07
  0.   -0.16 -0.54 -2.16]
raw_raw_pos_pos lowest [13, 0, 2, 6, 15] scores [-0.97  1.33 -0.91  0.37  1.44 -0.09 -0.74  0.67  0.3   0.97  0.15  0.28
  0.16 -1.37  0.1  -0.54]
raw_raw_soft_raw lowest [15, 3, 10, 2, 14] scores [ 0.15  0.97 -0.64 -0.85  2.42 -0.45  0.04 -0.46 -0.1   0.8  -0.72  1.09
  0.   -0.23 -0.51 -2.22]
raw_raw_soft_pos lowest [13, 15, 2, 0, 6] scores [-0.84  1.58 -0.9   0.17  1.69  0.09 -0.73  0.49  0.47  0.95 -0.06  0.41
  0.18 -1.37  0.19 -1.08]
raw_pos_raw_raw lowest [15, 3, 2, 10, 7] scores [ 0.31  1.56 -1.09 -1.41  2.48  0.22  0.23 -0.75  0.33  0.19 -0.91  1.57
 -0.05 -0.1   0.17 -2.52]
raw_pos_raw_pos lowest [15, 13, 2, 10, 3] scores [-0.21  1.89 -1.   -0.49  2.49  0.82 -0.4  -0.43  0.47  0.32 -0.66  1.19
  0.45 -1.06  0.88 -2.13]
raw_pos_pos_raw lowest [15, 3, 2, 10, 7] scores [ 0.01  1.36 -1.01 -1.12  2.45 -0.15 -0.44 -0.69  0.13  0.47 -0.91  1.24
 -0.13 -0.32 -0.36 -2.37]
raw_pos_pos_pos lowest [13, 5, 0, 6, 2] scores [-0.88  0.02 -0.42  0.7   1.45 -0.95 -0.52  0.83 -0.35  1.32  0.52 -0.1
  0.35 -1.29 -0.33  0.46]
raw_pos_soft_raw lowest [15, 3, 2, 10, 7] scores [ 0.06  1.41 -1.09 -1.15  2.44 -0.08 -0.26 -0.74  0.19  0.32 -0.93  1.28
 -0.14 -0.34 -0.26 -2.39]
raw_pos_soft_pos lowest [13, 0, 5, 6, 2] scores [-0.78  0.34 -0.57  0.51  1.68 -0.67 -0.59  0.63 -0.14  1.15  0.17  0.1
  0.42 -1.28 -0.07 -0.41]
pos_raw_raw_raw lowest [15, 3, 10, 2, 14] scores [ 0.44  1.11 -0.6  -1.15  2.25 -0.16  0.23 -0.32 -0.16  0.6  -0.73  1.09
  0.33 -0.1  -0.51 -2.56]
pos_raw_raw_pos lowest [15, 13, 10, 2, 6] scores [-0.21  2.2  -0.68  0.11  1.78  0.18 -0.55  0.17  0.21  0.91 -0.72  0.04
  0.83 -1.32 -0.08 -1.39]
pos_raw_pos_raw lowest [15, 3, 10, 2, 14] scores [ 0.29  1.19 -0.69 -0.9   2.31 -0.26 -0.22 -0.28 -0.07  0.8  -0.76  0.94
 -0.06 -0.18 -0.63 -2.55]
pos_raw_pos_pos lowest [13, 6, 2, 0, 11] scores [-0.6   1.78 -0.87  0.59  1.07 -0.35 -0.97  0.88  0.13  0.95  0.09 -0.43
  0.77 -1.3  -0.08 -0.37]
pos_raw_soft_raw lowest [15, 3, 10, 2, 14] scores [ 0.33  1.21 -0.69 -0.95  2.31 -0.24 -0.11 -0.33 -0.04  0.74 -0.78  0.94
  0.06 -0.23 -0.61 -2.56]
pos_raw_soft_pos lowest [13, 6, 2, 15, 0] scores [-0.56  1.93 -0.79  0.6   1.23 -0.21 -1.07  0.67  0.17  1.01 -0.1  -0.31
  0.84 -1.3  -0.02 -0.77]
pos_pos_raw_raw lowest [15, 3, 10, 2, 7] scores [ 0.15  1.22 -0.5  -1.43  2.42 -0.29  0.12 -0.5  -0.13  0.4  -0.87  1.09
  0.42  0.23  0.04 -2.66]
pos_pos_raw_pos lowest [13, 14, 5, 2, 0] scores [-0.32  0.94 -0.56  0.08  0.75 -0.6   0.26  0.71 -0.16  0.82  0.22 -0.06
  0.19 -1.45 -0.77  0.25]
pos_pos_pos_raw lowest [15, 3, 10, 2, 7] scores [ 0
... [4171 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll compare sparse three-class explanations of the weight discrepancy. The scoring uses only weight tensors; no outputs or input examples enter it.

```python
# WHY: Rank three-class explanations by constrained least squares between weight-derived quantities only.
import numpy as np, itertools
from scipy.optimize import nnls
a=np.load('/work/bias_analysis.npz'); ds=np.load('/work/more_directions.npz')
s=a['s']; b=a['b']
sets=list(itertools.combinations(range(16),3))
modes=['raw_raw_raw_raw','pos_raw_raw_raw','pos_raw_pos_raw','raw_pos_raw_raw',
       'raw_raw_raw_pos','pos_raw_raw_pos','pos_raw_pos_pos','raw_pos_pos_pos']
for mode in modes:
    d=ds[mode].copy()
    # Remove the nuisance channel-constant component.
    d-=d.mean(1,keepdims=True)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    print('\nMODE',mode)
    for m in [.55,.65,.75,.85]:
        r=b+m*s; r-=r.mean()
        scores=[]
        for S in sets:
            x=-d[list(S)].T
            c,e=nnls(x,r)
            scores.append((e,S,c))
        scores.sort(key=lambda t:t[0])
        print('m',m,'rnorm',round(np.linalg.norm(r),3),
              [(round(e,3),S,np.round(c,2).tolist()) for e,S,c in scores[:3]])
r=b+.7*s
d=ds['pos_raw_raw_raw']
print('\nExtreme conv5 discrepancy coordinates:')
for i in np.r_[np.argsort(r)[:12],np.argsort(r)[-8:]]:
    print(i,'r',round(r[i],3),'bias',round(b[i],3),'s',round(s[i],3),
          'largest class directions',np.argsort(d[:,i])[-4:][::-1].tolist(),
          'smallest',np.argsort(d[:,i])[:4].tolist())
```

> **Reviewer note on this step (code): allowed.** NNLS between weight-derived vectors; no network output is involved.

**Test harness** (ran the program)

~~~~text

MODE raw_raw_raw_raw
m 0.55 rnorm 6.357 [(6.142, (5, 13, 15), [1.26, 1.0, 1.32]), (6.162, (5, 11, 15), [1.01, 0.95, 1.52]), (6.178, (5, 6, 15), [0.96, 0.46, 0.94])]
m 0.65 rnorm 6.835 [(6.692, (5, 13, 15), [0.96, 1.04, 1.25]), (6.708, (1, 13, 15), [1.41, 2.16, 1.89]), (6.721, (12, 13, 15), [0.94, 1.56, 1.72])]
m 0.75 rnorm 7.494 [(7.396, (1, 13, 15), [1.19, 2.07, 1.72]), (7.4, (5, 13, 15), [0.66, 1.08, 1.18]), (7.406, (6, 14, 15), [0.85, 1.16, 1.53])]
m 0.85 rnorm 8.291 [(8.212, (1, 13, 15), [0.97, 1.98, 1.55]), (8.216, (6, 14, 15), [0.75, 1.3, 1.42]), (8.218, (13, 14, 15), [0.78, 0.57, 1.28])]

MODE pos_raw_raw_raw
m 0.55 rnorm 6.357 [(6.148, (5, 13, 15), [1.42, 0.9, 1.26]), (6.17, (5, 11, 15), [1.14, 0.63, 1.24]), (6.172, (5, 6, 15), [0.94, 0.52, 0.99])]
m 0.65 rnorm 6.835 [(6.698, (5, 13, 15), [1.12, 0.94, 1.18]), (6.73, (5, 11, 15), [0.8, 0.48, 1.06]), (6.73, (5, 6, 15), [0.65, 0.4, 0.87])]
m 0.75 rnorm 7.494 [(7.404, (5, 13, 15), [0.82, 0.98, 1.09]), (7.417, (6, 14, 15), [0.72, 0.82, 1.1]), (7.423, (1, 13, 15), [0.9, 1.41, 1.38])]
m 0.85 rnorm 8.291 [(8.223, (1, 13, 15), [0.9, 1.6, 1.33]), (8.223, (2, 7, 14), [1.49, 1.68, 1.28]), (8.226, (5, 13, 15), [0.51, 1.02, 1.01])]

MODE pos_raw_pos_raw
m 0.55 rnorm 6.357 [(6.162, (0, 6, 15), [1.1, 1.42, 0.86]), (6.172, (2, 3, 6), [1.5, 1.22, 1.73]), (6.178, (0, 2, 6), [1.14, 0.79, 1.61])]
m 0.65 rnorm 6.835 [(6.701, (2, 3, 6), [1.42, 1.01, 1.49]), (6.707, (0, 2, 6), [0.92, 0.84, 1.38]), (6.707, (0, 6, 15), [0.9, 1.16, 0.77])]
m 0.75 rnorm 7.494 [(7.399, (2, 3, 6), [1.34, 0.79, 1.25]), (7.404, (0, 2, 6), [0.7, 0.88, 1.15]), (7.407, (2, 6, 15), [0.82, 0.91, 0.6])]
m 0.85 rnorm 8.291 [(8.216, (2, 6, 14), [1.01, 0.91, 0.61]), (8.218, (2, 6, 8), [1.1, 1.09, 0.65]), (8.222, (2, 6, 7), [1.38, 0.91, 0.62])]

MODE raw_pos_raw_raw
m 0.55 rnorm 6.357 [(6.109, (5, 13, 15), [1.62, 0.91, 1.41]), (6.131, (5, 11, 15), [1.36, 0.83, 1.57]), (6.146, (5, 14, 15), [1.38, 0.42, 1.18])]
m 0.65 rnorm 6.835 [(6.674, (5, 13, 15), [1.3, 0.94, 1.29]), (6.696, (1, 13, 15), [1.91, 2.2, 2.12]), (6.701, (5, 14, 15), [1.05, 0.59, 1.14])]
m 0.75 rnorm 7.494 [(7.385, (1, 13, 15), [1.72, 2.16, 1.97]), (7.394, (5, 13, 15), [0.98, 0.96, 1.16]), (7.409, (5, 14, 15), [0.73, 0.76, 1.1])]
m 0.85 rnorm 8.291 [(8.203, (1, 13, 15), [1.52, 2.13, 1.81]), (8.227, (5, 13, 15), [0.65, 0.98, 1.04]), (8.23, (13, 14, 15), [0.51, 0.73, 1.15])]

MODE raw_raw_raw_pos
m 0.55 rnorm 6.357 [(6.125, (0, 6, 15), [1.15, 1.28, 0.86]), (6.126, (0, 11, 15), [1.12, 1.42, 1.29]), (6.139, (5, 11, 15), [0.98, 1.21, 1.44])]
m 0.65 rnorm 6.835 [(6.678, (0, 6, 15), [0.98, 1.1, 0.73]), (6.685, (0, 11, 15), [0.95, 1.18, 1.09]), (6.698, (0, 3, 6), [1.23, 0.49, 1.11])]
m 0.75 rnorm 7.494 [(7.384, (6, 14, 15), [1.07, 1.04, 1.32]), (7.396, (0, 6, 15), [0.8, 0.93, 0.61]), (7.396, (0, 13, 15), [0.79, 1.02, 0.91])]
m 0.85 rnorm 8.291 [(8.196, (6, 14, 15), [0.99, 1.19, 1.24]), (8.21, (0, 13, 15), [0.68, 1.11, 0.84]), (8.216, (6, 13, 15), [0.57, 0.92, 1.05])]

MODE pos_raw_raw_pos
m
... [3753 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll check a separate signature: conv5’s spatial-frequency structure along class directions. This may help distinguish a class-specific change from a general shift in filter sums.

```python
# WHY: Compute class-projected convolution spectra and covariance metrics using weights only.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
ds=np.load('/work/more_directions.npz')
w=z['conv5_w'][:,:,0,:]
wf=dct(w,axis=2,norm='ortho')
print('Conv5 frequency energies',np.round((wf**2).sum((0,1)),3))
print('Conv6 frequency energies',np.round((dct(z['conv6_w'][:,:,:,0],axis=2,norm='ortho')**2).sum((0,1)),3))
for key in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
    d=ds[key]
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    e=np.einsum('jo,oik->jik',d,wf)
    spec=(e*e).sum(1)
    m=e.mean(1)
    print('\n',key)
    print('j  spec0 spec1-2 spec3-6  DC/HF  dc-channel-mean  DC centered/HF')
    for j in range(16):
        p=spec[j]; dc=spec[j,0]-96*m[j,0]**2
        print(j,*np.round([p[0],p[1:3].sum(),p[3:].sum(),p[0]/p[3:].sum(),m[j,0],dc/p[3:].sum()],3))
    # Covariance-normalized class projections of the row-sum/bias discrepancy.
    for modes in [[1,2,3,4,5,6],[3,4,5,6]]:
        X=wf[:,:,modes].reshape(128,-1)
        cov=X@X.T/X.shape[1]
        val,vec=np.linalg.eigh(cov)
        invsqrt=(vec*(1/np.sqrt(val+np.median(val))))@vec.T
        dd=d@invsqrt
        rr=invsqrt@(a['b']+.7*a['s'])
        sc=(dd@rr)/np.linalg.norm(dd,axis=1)
        print('Whitened modes',modes,np.round(sc,2),'order',np.argsort(sc).tolist())
```

> **Reviewer note on this step (code): allowed.** DCT spectra and whitening of the weights only.

**Test harness** (ran the program)

~~~~text
Conv5 frequency energies [21.374 10.271 10.14   5.918  4.022  2.555  1.91 ]
Conv6 frequency energies [33.076 23.191 14.768  7.873  5.262  3.221  2.721]

 raw_raw_raw_raw
j  spec0 spec1-2 spec3-6  DC/HF  dc-channel-mean  DC centered/HF
0 0.634 0.624 0.426 1.49 0.016 1.43
1 0.915 0.691 0.416 2.198 0.025 2.055
2 0.487 0.699 0.361 1.347 -0.009 1.327
3 0.874 0.644 0.29 3.019 -0.004 3.012
4 0.619 0.738 0.304 2.033 0.024 1.855
5 0.757 0.713 0.406 1.862 0.023 1.732
6 0.322 0.581 0.392 0.822 0.016 0.761
7 0.542 0.734 0.444 1.221 -0.009 1.206
8 0.6 0.73 0.357 1.679 -0.017 1.597
9 0.734 0.572 0.335 2.191 -0.016 2.115
10 0.806 0.588 0.337 2.393 -0.03 2.143
11 0.545 0.619 0.386 1.411 0.017 1.342
12 0.756 0.831 0.334 2.264 0.013 2.219
13 0.982 0.734 0.384 2.559 -0.009 2.541
14 0.729 0.59 0.437 1.667 -0.015 1.62
15 0.626 0.556 0.371 1.689 -0.018 1.602
Whitened modes [1, 2, 3, 4, 5, 6] [ 5.098e+01  8.410e+01 -3.792e+01 -3.380e+01  6.325e+01 -1.315e+01
 -1.429e+01 -2.131e+01  1.819e+01  2.438e+01 -2.052e+01  2.655e+01
 -8.000e-02 -3.329e+01 -2.790e+00 -7.348e+01] order [15, 2, 3, 13, 7, 10, 6, 5, 14, 12, 8, 9, 11, 0, 4, 1]
Whitened modes [3, 4, 5, 6] [ 92.81  91.79  -3.7  -52.98 104.31  -9.93 -23.42 -42.68  23.43  34.35
 -55.54  18.96 -21.86 -37.65 -36.37 -77.94] order [15, 10, 3, 7, 13, 14, 6, 12, 5, 2, 11, 8, 9, 1, 0, 4]

 pos_raw_pos_raw
j  spec0 spec1-2 spec3-6  DC/HF  dc-channel-mean  DC centered/HF
0 0.611 0.636 0.437 1.396 0.015 1.345
1 0.795 0.655 0.414 1.92 0.02 1.824
2 0.401 0.674 0.402 0.997 -0.008 0.98
3 0.878 0.556 0.247 3.558 -0.006 3.546
4 0.629 0.704 0.288 2.185 0.019 2.059
5 0.785 0.738 0.399 1.965 0.022 1.852
6 0.34 0.559 0.393 0.864 0.014 0.818
7 0.524 0.806 0.46 1.138 -0.006 1.13
8 0.539 0.77 0.308 1.749 -0.014 1.688
9 0.809 0.5 0.285 2.84 -0.011 2.801
10 0.945 0.513 0.348 2.716 -0.032 2.432
11 0.548 0.624 0.377 1.453 0.014 1.403
12 0.793 0.871 0.323 2.456 0.011 2.417
13 0.955 0.651 0.335 2.848 -0.009 2.827
14 0.536 0.589 0.414 1.294 -0.014 1.246
15 0.584 0.545 0.368 1.588 -0.026 1.409
Whitened modes [1, 2, 3, 4, 5, 6] [ 52.75  81.09 -49.44 -19.69  61.18 -12.58 -43.62   4.    15.94  30.35
 -17.51  16.37 -11.15 -28.11 -11.99 -85.3 ] order [15, 2, 6, 13, 3, 10, 5, 14, 12, 7, 8, 11, 9, 0, 4, 1]
Whitened modes [3, 4, 5, 6] [ 89.62  92.91 -21.32 -29.91 107.52  -4.59 -61.75  -7.65  21.37  36.43
 -52.65   3.41 -30.03 -42.28 -46.37 -96.1 ] order [15, 6, 10, 14, 13, 12, 3, 2, 7, 5, 11, 8, 9, 0, 1, 4]

 raw_raw_raw_pos
j  spec0 spec1-2 spec3-6  DC/HF  dc-channel-mean  DC centered/HF
0 0.539 0.598 0.358 1.504 0.014 1.449
1 0.691 0.56 0.366 1.887 0.035 1.566
2 0.476 0.58 0.384 1.239 -0.018 1.155
3 0.936 0.566 0.275 3.403 0.001 3.402
4 0.663 0.777 0.275 2.413 0.027 2.162
5 0.721 0.644 0.377 1.911 0.031 1.672
6 0.34 0.592 0.341 0.995 0.015 0.935
7 0.499 0.698 0.385 1.297 -0.011 1.266
8 0.547 0.643 0.291 1.881 -0.009 1.853
9 0.704 0.525 0.268 2.631 -0.017 2.531
10 0.688 0.482 0.277 2.482 -0.025 2.27
11 0.573 0.567 0.312 1.834 0.023 1.673
12 0.706 0.7 0.305 2
... [1735 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll also prepare a fixed set of procedurally drawn animal portraits. They are not photographs, so their diagnostic value is uncertain. I’ll generate them without network feedback and evaluate them only through EXECUTE.

```python
# WHY: Construct a fixed, non-adaptive suite of synthetic animal portraits using geometric shapes and textures, not network computation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(42173)
H=128
yy,xx=np.mgrid[:H,:H]/(H-1)*2-1
# kind, coat, ear-style, head-width, head-height, muzzle-width, muzzle-length, fluff, mask
spec=[
('dog','white','drop',.48,.53,.30,.21,.03,.0),
('dog','brown','rose',.44,.53,.26,.22,.03,.1),
('cat','point','point',.40,.47,.21,.13,.20,.85),
('dog','fawn','drop',.44,.56,.27,.23,.03,.90),
('cat','gray','point',.45,.46,.24,.13,.13,.0),
('dog','fawn','point',.33,.43,.18,.17,.04,.1),
('cat','tabby','point',.38,.48,.19,.15,.06,.0),
('dog','brown','long',.35,.59,.23,.30,.03,.0),
('dog','cream','long',.39,.45,.21,.17,.30,.0),
('dog','silver','point',.42,.48,.22,.22,.30,.35),
('dog','gold','drop',.46,.57,.28,.27,.25,.85),
('cat','tabby','point',.40,.56,.22,.20,.30,.0),
('dog','blacktan','point',.30,.48,.17,.25,.03,.0),
('cat','cream','small',.43,.44,.25,.10,.33,.0),
('dog','orange','point',.38,.42,.20,.16,.38,.0),
('dog','fawn','drop',.45,.44,.30,.18,.04,.98)]
colors={'white':[.86,.84,.79], 'brown':[.35,.20,.12], 'point':[.80,.75,.64],
        'fawn':[.65,.45,.27], 'gray':[.44,.46,.49], 'tabby':[.53,.50,.42],
        'cream':[.83,.78,.66], 'silver':[.57,.56,.53], 'gold':[.57,.36,.15],
        'blacktan':[.12,.10,.085], 'orange':[.77,.44,.15]}
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))
def make(j,v):
    kind,coat,ear,hw,hh,mw,ml,fluff,mask=spec[j]
    x=xx-rng.uniform(-.10,.10); y=yy-rng.uniform(-.06,.06)
    scale=rng.uniform(.88,1.14)
    x=x/scale; y=y/scale
    # Multi-scale texture and nonuniform background.
    noise=rng.normal(size=(H,H))
    tex=.040*gaussian_filter(noise,.5)+.055*gaussian_filter(noise,2)
    coarse=gaussian_filter(rng.normal(size=(H,H)),12)
    coarse=coarse/(coarse.std()+1e-8)
    bg=np.array([.30,.36,.25]) if v%3==0 else np.array([.48,.43,.36]) if v%3==1 else np.array([.65,.63,.58])
    bg=np.clip(bg+rng.normal(0,.09,3),.1,.9)
    im=bg[:,None,None]+.07*coarse[None,:,:]
    base=np.array(colors[coat])*rng.uniform(.83,1.15)
    def paint(a,c,t=1):
        nonlocal im
        cc=np.asarray(c)
        if cc.ndim==1: cc=cc[:,None,None]+t*tex[None,:,:]
        im=im*(1-a[None,:,:])+cc*a[None,:,:]
    def ell(cx,cy,rx,ry,sharp=80):
        return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)*sharp)
    # Body and neck.
    paint(ell(0,.92,.63+fluff,.74,25),base*.90)
    if j in [0,1,3,7,8]:
        paint(ell(0,1.0,.29,.53,25),np.array([.83,.81,.75]))
    # Ears behind head.
    for side in [-1,1]:
        ex=side*hw*.83
        if ear in ['point','small']:
            eh=.33 if ear=='point' else .23
            ew=.19 if kind=='dog' else .17
            if j==5: eh=.40; ew=.25
            if j==11: eh=.40
            ey=-hh*.73
            width=ew*np.clip((y-(ey-eh))/eh,0,1)
            a=sigmoid((width-np.abs(x-ex))*90)*sigmoid((y-(ey-eh))*90)*sigmoid((ey+.12-y)*80)
            ec=base*.65 if coat!='point' else np.array([.24,.18,.14])
            paint(a,ec)
            inner=a*ell(ex,ey-.06,ew*.45,eh*.56,40)
            paint(inner,base*.48+np.array([.08,.025,.025]))
        else:
            length=.40 if ear=='long' else .29
            ec=base*.60
            if j in [3,15]: ec=np.array([.15,.11,.09])
            paint(ell(side*hw*.99,-.13,.17,length,25),ec)
    # Furred head outline.
    radial=np.sqrt((x/hw)**2+((y+.07)/hh)**2)
    angle=np.arctan2((y+.07)/hh,x/hw)
    edge=1+fluff*.20*np.sin(27*angle)+fluff*.11*np.sin(51*angle)
    face=sigmoid((edge-radial)*(65-60*fluff))
    light=(.92+.10*(-x-.4*y))[None,:,:]
    fur=base[:,None,None]*light+tex[None,:,:]
    if coat=='tabby':
        stripes=.5+.5*np.sin(31*x+3*np.sin(14*y))
        stripes*=sigmoid((np.abs(x)-.12)*30)
        fur-=.16*stripes[None,:,:]
        fur-=.08*(.5+.5*np.cos(34*y))[None,:,:]*sigmoid((-.15-y)*30)[None,:,:]
    if coat=='silver':
        fur*= (1-.33*sigmoid((radial-.64)*15))[None,:,:]
    paint(face,fur)
    # White blaze and patches.
    if j in [0,1,3,7] and (j!=1 or v%2==0):
        blaze=face*ell(rng.uniform(-.02,.02),-.10,.095,.48,25)
        paint(blaze,np.array([.87,.85,.79]))
    if j==0 and v%2:
        patch=face*ell(-.21,-.19,.23,.29,30)
        paint(patch,np.array([.33,.22,.16]))
    # Dark facial mask / colorpoint patches.
    if mask>0:
        a=face*ell(0,.12,hw*.88,hh*.60,20)*mask
        paint(a,np.array([.13,.105,.085]))
    if coat=='blacktan':
        for side in [-1,1]:
            paint(face*ell(side*.19,-.21,.085,.055,40),np.array([.62,.37,.15]))
            paint(face*ell(side*.18,.17,.11,.20,30),np.array([.53,.29,.10]))
    # Muzzle and cheeks.
    muzzlebase=base*1.08
    if j in [3,9,10,15,2]: muzzlebase=np.array([.19,.15,.12])
    if j in [0,1,7,8,13]: muzzlebase=np.array([.79,.76,.68])
    if kind=='cat':
        for side in [-1,1]: paint(ell(side*mw*.48,.17,mw*.60,ml,45),muzzlebase)
    else:
        paint(ell(0,.19,mw,ml,35),muzzlebase)
    # Eyes with lids, irises, pupils, and highlights.
    ey=-.10 if kind=='cat' else -.13
    ex=hw*.48
    for side in [-1,1]:
        ew=.068 if kind=='cat' else .062
        if j in [5,15]: ew=.075
        paint(ell(side*ex,ey,ew*1.32,.055,55),np.array([.11,.085,.065]),0)
        iris=np.array([.25,.45,.64]) if j==2 else np.array([.45,.43,.19]) if kind=='cat' else np.array([.25,.16,.09])
        paint(ell(side*ex,ey,ew*.68,.040,75),iris,0)
        paint(ell(side*ex,ey,.017 if kind=='cat' else .024,.032,75),np.array([.025,.025,.022]),0)
        paint(ell(side*ex-.016,ey-.014,.011,.011,85),np.array([.91,.91,.86]),0)
    # Nose and mouth.
    ny=.17 if kind=='cat' else .22
    nw=.060 if kind=='cat' else .095
    paint(ell(0,ny,nw,.046 if kind=='cat' else .060,80),np.array([.075,.060,.055]),0)
    paint(ell(-.018,ny-.019,nw*.35,.011,70),np.array([.27,.25,.23]),0)
    paint(ell(0,ny+.085,.014,.055,60),np.array([.12,.09,.075]),0)
    for side in [-1,1]:
        mouth=np.abs(y-(ny+.105-.24*np.abs(x)))<.008
        a=mouth*(np.abs(x)<mw*.75)*sigmoid((np.abs(x)-.02)*80)
        paint(a*.7,np.array([.14,.11,.09]),0)
    # Whiskers and muzzle texture.
    if kind=='cat':
        for side in [-1,1]:
            for k in [-1,0,1]:
                line=np.abs(y-(.20+k*.055+side*x*k*.10))<.004
                a=line*(side*x>mw*.4)*(side*x<hw*1.12)
                paint(a*.55,np.array([.78,.77,.72]),0)
    if j==15:
        for k in range(2):
            a=np.exp(-((y+.31+k*.055+1.4*x*x)/.009)**2)*np.exp(-(x/.23)**4)
            paint(a*.32,np.array([.20,.16,.12]),0)
    # Fixed nuisance variations, not selected using outputs.
    im=np.clip(im,0,1)
    im=gaussian_filter(im,(0,rng.uniform(.3,1.3),rng.uniform(.3,1.3)))
    im=im.reshape(3,64,2,64,2).mean((2,4))
    im=np.clip(im+rng.normal(0,.008,im.shape),0,1)
    return (im-.5)/.25
imgs=np.stack([make(j,v) for v in range(16) for j in range(16)])
np.save('/work/portraits.npy',imgs.astype(np.float64))
for v in range(16):
    np.save(f'/work/portraits_{v:02d}.npy',imgs[v*16:(v+1)*16])
print('Prepared',imgs.shape,'range',imgs.min(),imgs.max())
```

> **Reviewer note on this step (code): allowed.** Procedurally generates input images without running any network or using its feedback.

**Test harness** (ran the program)

~~~~text
Prepared (256, 3, 64, 64) range -2.0 2.0

[passes left 50 of 50; replies left 83 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the first fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.06891819834709167, 0.43216395378112793, -3.856631278991699, -8.598323822021484, -3.61045241355896, 1.170307993888855, -5.586581707000732, -10.500911712646484, 5.86863374710083, -7.127377033233643, -9.948392868041992, 1.0155599117279053, -8.32477855682373, 5.789706707000732, 7.1081719398498535, -9.80621337890625], [3.564539670944214, 5.618557929992676, -7.726495742797852, -0.04725438356399536, -0.8678117394447327, 3.8865256309509277, -3.08789324760437, -1.7911362648010254, -2.9339685440063477, -8.37191104888916, -5.704152584075928, -2.122527599334717, 2.2313363552093506, -7.712362289428711, -2.571776866912842, -4.679008960723877], [-0.36051705479621887, -1.7994489669799805, 0.12082385271787643, 0.7749543786048889, -5.68402099609375, -1.3420761823654175, -4.068323135375977, -2.1948719024658203, 0.08559365570545197, 0.5864155292510986, 0.7610523104667664, -5.058558464050293, -7.031002521514893, -3.206740379333496, -2.284536361694336, 6.230142116546631], [-2.1712164878845215, 3.1778924465179443, -6.345406532287598, 5.197982311248779, -3.8079216480255127, -0.5365263223648071, -4.605891227722168, -1.2252215147018433, -2.391730785369873, -4.882096290588379, 1.3019880056381226, -2.636467695236206, 1.1666843891143799, -5.587154388427734, -0.4702538251876831, -0.33882224559783936], [-2.7091901302337646, -3.0409348011016846, -0.3085353672504425, -3.5785090923309326, 11.018610954284668, -3.6993143558502197, 0.18841150403022766, -5.373622894287109, -3.6790175437927246, -1.5521178245544434, -5.440516948699951, 0.3798924386501312, -4.920604228973389, 2.9989843368530273, -3.4222261905670166, -7.4908318519592285], [-5.420629501342773, 4.365604877471924, -9.631731986999512, 0.14158129692077637, -3.392075777053833, 2.1665377616882324, -4.838130474090576, -8.204668045043945, -3.773473024368286, -10.023445129394531, -4.203638553619385, 2.405282735824585, 0.48125791549682617, 0.0009168237447738647, 7.378214359283447, -9.727712631225586], [0.22364600002765656, 3.6531152725219727, -5.265192985534668, -2.4955894947052, -1.3799450397491455, 2.3375470638275146, -1.4637471437454224, -5.807485580444336, -2.0791585445404053, -5.409496307373047, -6.030097961425781, 0.9622947573661804, -2.370830774307251, -1.5773478746414185, 4.383720874786377, -5.663522720336914], [2.8574647903442383, 5.392816543579102, -7.658054351806641, 0.8182883262634277, -2.1594574451446533, 3.4901139736175537, -2.5736851692199707, -1.1724926233291626, -3.134455680847168, -7.025692462921143, -4.253171920776367, -2.5651516914367676, 1.8374437093734741, -7.894160270690918, -1.5775847434997559, -3.52484130859375], [-1.6914178133010864, 3.917128562927246, -8.547518730163574, -4.717075824737549, -4.126082420349121, 4.5796942710876465, -3.7946231365203857, -10.445923805236816, 0.18540403246879578, -9.862771034240723, -9.59655475616455, 1.6193236112594604, -3.9346559047698975, 0.31682997941970825, 8.130167961120605, -10.011191368103027], [-0.50
... [2382 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The first batch produces varied, sometimes confident predictions. I’ll continue with the next pre-generated batch without changing the probes.

```execute
{"networks":["source"],"inputs":"/work/portraits_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.441904306411743, 1.6564033031463623, -5.250200271606445, 1.0885086059570312, -5.043767929077148, 2.130204439163208, -4.946616172790527, -5.684715270996094, -0.5993339419364929, -5.865546226501465, -2.1433422565460205, -1.970315933227539, -1.8527146577835083, -1.2165966033935547, 5.118715763092041, -3.244792938232422], [1.5371394157409668, 6.809192180633545, -9.125526428222656, -0.6909075975418091, -4.296520233154297, 4.484904766082764, -4.89204740524292, -6.567516326904297, -1.996185541152954, -9.558270454406738, -7.578362941741943, -1.7841750383377075, -1.1866376399993896, -6.308917045593262, 3.828744411468506, -6.561275005340576], [-1.026827096939087, -2.2131552696228027, -0.093280129134655, 1.2917903661727905, -5.882989883422852, -0.5146300792694092, -3.8947885036468506, -2.209049701690674, -0.4358641505241394, -0.2949172854423523, 0.5251270532608032, -5.7170023918151855, -6.618270397186279, -3.3432798385620117, -3.1359055042266846, 6.970317840576172], [-2.162109375, 0.3120787739753723, -2.949901580810547, 5.513240814208984, -4.7100629806518555, 0.8672180771827698, -5.012862205505371, -2.345872163772583, -1.7956457138061523, -4.4232177734375, 0.8412594795227051, -4.868882179260254, -1.4145514965057373, -5.288240432739258, -3.1102235317230225, 4.50186014175415], [-0.2369333952665329, -0.4895775318145752, 0.3647260069847107, -1.5501941442489624, 4.022797107696533, -1.211040735244751, -1.512100100517273, -4.477812767028809, -1.0604422092437744, -1.4605836868286133, -3.8876049518585205, -0.14451156556606293, -3.558116912841797, 1.3873881101608276, 0.8670580387115479, -3.6013336181640625], [-4.7140679359436035, 6.143589496612549, -11.303126335144043, 1.7570844888687134, -4.453087329864502, 2.2561466693878174, -5.3468194007873535, -7.362394332885742, -4.89064884185791, -10.975370407104492, -3.6501312255859375, 1.0085136890411377, 1.3294084072113037, -2.634261131286621, 7.106597423553467, -9.424962043762207], [0.43778684735298157, 2.2060463428497314, -3.750290870666504, -0.007188206072896719, -1.0056298971176147, 2.0217878818511963, -0.9900175333023071, -2.5477020740509033, -1.4578999280929565, -4.074600696563721, -3.492269992828369, -0.9308961629867554, -0.9342082142829895, -1.8124139308929443, 0.7821964621543884, -1.8849784135818481], [-0.8933161497116089, 5.345805644989014, -9.19841480255127, 2.616544246673584, -1.86937415599823, 5.031514644622803, -2.690509080886841, -3.745068311691284, -4.984026908874512, -9.954012870788574, -5.486503601074219, -1.3014562129974365, 3.391298532485962, -6.689453601837158, 0.24161659181118011, -5.638203144073486], [0.6252132058143616, 5.057467937469482, -7.499078750610352, -5.09086799621582, -3.9376184940338135, 5.415069580078125, -3.807088851928711, -11.523650169372559, -2.2163965702056885, -10.575868606567383, -11.330212593078613, 1.020870566368103, -4.359867095947266, -1.8808945417404175, 8.083600044250488, -9.135951042175293], [-3.96215748786
... [2355 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll compare class-direction norms across adjacent layers. This provides another weight-only check for unusually weak connections through conv5.

```python
# WHY: Compare layer-to-layer class-direction norm ratios and Gram alignment, without evaluating any input.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']; C=a['C']
V=a['V']; w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
for hm in ['raw','pos']:
    H=A if hm=='raw' else np.maximum(A,0)
    T=H@B; T-=T.mean(0)
    D=T@C
    norms=np.column_stack([np.linalg.norm(A,axis=1),np.linalg.norm(T,axis=1),
                           np.linalg.norm(D,axis=1),np.linalg.norm(D@V,axis=1)])
    print(hm,'norms: head, conv6-direction, conv5-direction, conv4-direction')
    print(np.round(norms,3))
    print('reverse norm ratios',np.round(norms[:,1:]/norms[:,:-1],3))
    for mode in ['dc','all','high']:
        if mode=='dc':
            K5=V@V.T; K6=C.T@C
        elif mode=='all':
            K5=np.einsum('oik,pik->op',w5,w5)
            K6=np.einsum('oik,ojk->ij',w6,w6)
        else:
            f5=dct(w5,axis=2,norm='ortho')[:,:,1:]
            f6=dct(w6,axis=2,norm='ortho')[:,:,1:]
            K5=np.einsum('oik,pik->op',f5,f5)
            K6=np.einsum('oik,ojk->ij',f6,f6)
        e5=np.einsum('jo,op,jp->j',D,K5,D)
        e6=np.einsum('jo,op,jp->j',D,K6,D)
        ratio=e5/e6
        print(mode,'K5/K6',np.round(ratio,3),'order',np.argsort(ratio).tolist())
        for lam in [.1,1.,10.]:
            val,Q=np.linalg.eigh(K6)
            U=(Q*(1/(val+lam*np.mean(val))))@Q.T
            DD=D@U
            score=np.einsum('jo,op,jp->j',DD,K5,DD)/np.sum(DD*DD,axis=1)
            print(mode,'inverse',lam,np.round(score,3),'order',np.argsort(score)[:6].tolist())
```

> **Reviewer note on this step (code): allowed.** Computes Gram matrices and norm ratios of weights only.

**Test harness** (ran the program)

~~~~text
raw norms: head, conv6-direction, conv5-direction, conv4-direction
[[ 0.804  1.576  5.903 10.123]
 [ 0.709  1.311  4.559  9.169]
 [ 0.996  2.026  6.401  9.846]
 [ 0.816  1.663  4.925  9.75 ]
 [ 0.933  1.857  5.557  9.314]
 [ 0.749  1.308  4.548  8.383]
 [ 0.904  1.75   5.419  6.776]
 [ 0.911  1.814  5.496  8.546]
 [ 0.815  1.441  4.708  7.873]
 [ 0.908  1.795  5.743 10.297]
 [ 0.851  1.77   5.6   10.757]
 [ 0.799  1.635  5.301  8.228]
 [ 0.91   1.762  5.509 10.248]
 [ 1.009  2.172  7.71  15.924]
 [ 0.866  1.481  4.358  7.626]
 [ 0.887  1.821  5.178  8.676]]
reverse norm ratios [[1.962 3.745 1.715]
 [1.849 3.477 2.011]
 [2.035 3.159 1.538]
 [2.038 2.962 1.98 ]
 [1.992 2.992 1.676]
 [1.746 3.477 1.843]
 [1.936 3.097 1.25 ]
 [1.99  3.031 1.555]
 [1.77  3.267 1.672]
 [1.976 3.2   1.793]
 [2.08  3.164 1.921]
 [2.047 3.242 1.552]
 [1.936 3.127 1.86 ]
 [2.152 3.549 2.065]
 [1.709 2.942 1.75 ]
 [2.053 2.843 1.676]]
dc K5/K6 [0.17  0.254 0.209 0.34  0.256 0.235 0.123 0.215 0.204 0.27  0.289 0.171
 0.294 0.264 0.261 0.258] order [6, 0, 11, 8, 2, 7, 5, 1, 4, 15, 14, 13, 9, 10, 12, 3]
dc inverse 0.1 [1.137 1.168 0.977 0.991 1.284 1.336 0.846 0.622 0.785 1.214 1.103 1.148
 1.049 1.368 0.767 1.231] order [7, 14, 8, 6, 2, 3]
dc inverse 1.0 [2.393 2.561 1.757 2.773 2.477 2.437 1.555 1.734 1.907 2.413 2.532 2.107
 2.341 3.437 1.846 2.23 ] order [6, 7, 2, 14, 8, 11]
dc inverse 10.0 [2.821 3.658 2.207 3.755 2.867 3.069 1.682 2.288 2.663 3.036 3.493 2.439
 3.145 4.279 2.616 2.737] order [6, 2, 7, 11, 14, 8]
all K5/K6 [0.323 0.375 0.351 0.437 0.404 0.343 0.312 0.394 0.364 0.392 0.382 0.351
 0.418 0.38  0.44  0.387] order [6, 0, 5, 11, 2, 8, 1, 13, 10, 15, 9, 7, 4, 12, 3, 14]
all inverse 0.1 [0.561 0.676 0.549 0.599 0.57  0.505 0.482 0.475 0.486 0.623 0.543 0.577
 0.598 0.589 0.551 0.587] order [7, 6, 8, 5, 10, 2]
all inverse 1.0 [1.009 1.14  0.87  1.05  0.961 0.853 0.771 0.877 0.842 0.949 0.909 0.977
 1.037 1.151 0.981 0.984] order [6, 8, 5, 2, 7, 10]
all inverse 10.0 [1.509 1.777 1.324 1.59  1.458 1.524 1.163 1.431 1.428 1.413 1.429 1.386
 1.65  1.876 1.537 1.409] order [6, 2, 11, 15, 9, 8]
high K5/K6 [0.789 0.536 0.576 0.556 0.556 0.497 0.679 0.675 0.677 0.549 0.591 0.728
 0.553 0.555 0.744 0.528] order [5, 15, 1, 9, 12, 13, 4, 3, 2, 10, 7, 8, 6, 11, 14, 0]
high inverse 0.1 [0.371 0.426 0.371 0.349 0.347 0.329 0.331 0.407 0.319 0.32  0.352 0.392
 0.363 0.4   0.35  0.372] order [8, 9, 5, 6, 4, 3]
high inverse 1.0 [0.619 0.644 0.549 0.503 0.533 0.478 0.528 0.601 0.511 0.463 0.474 0.603
 0.584 0.598 0.564 0.555] order [9, 10, 5, 3, 8, 6]
high inverse 10.0 [0.935 0.961 0.876 0.77  0.847 0.836 0.854 0.942 0.892 0.733 0.702 0.87
 0.982 0.939 0.909 0.811] order [10, 9, 3, 15, 5, 4]
pos norms: head, conv6-direction, conv5-direction, conv4-direction
[[0.804 0.821 3.102 5.42 ]
 [0.709 0.687 2.303 4.479]
 [0.996 1.051 3.259 4.958]
 [0.816 0.807 2.316 4.662]
 [0.933 1.015 2.983 4.942]
 [0.749 0.764 2.663 5.106]
 [0.904 0.876 2.709 3.526]
 [0.911 0.904 2.765 4.28 ]
 [0.815 0.80
... [2422 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll compare conv5’s spatial correlations with those in untouched conv6, looking for class directions with unusual low-frequency structure.

```python
# WHY: Analyze cross-frequency relationships in convolution weights and class-weight projections only.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
f5=dct(w5,axis=2,norm='ortho'); f6=dct(w6,axis=2,norm='ortho')
np.set_printoptions(precision=3,suppress=True)
for k,f in [(5,f5),(6,f6)]:
    mat=f.reshape(-1,7)
    cov=mat.T@mat/len(mat)
    print('conv',k,'frequency corr\n',cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov))))
    print('spatial column rms',np.sqrt(np.mean((w5 if k==5 else w6)**2,axis=(0,1))))
modes=[2,4,6]
for k,f in [(5,f5),(6,f6)]:
    mat=f.reshape(-1,7)
    coef=np.linalg.lstsq(mat[:,modes],mat[:,0],rcond=None)[0]
    print('conv',k,'DC predicted from even frequencies',coef)
ds=np.load('/work/more_directions.npz')
for mode in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
    d=ds[mode]
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    E=np.einsum('jo,oik->jik',d,f5)
    norms=np.linalg.norm(E,axis=1)
    print('\n',mode,'class cosine DC with freq2,4,6:')
    co=np.stack([np.sum(E[:,:,0]*E[:,:,k],axis=1)/(norms[:,0]*norms[:,k]) for k in [2,4,6]],1)
    print(np.round(co,3))
    print('order cos02',np.argsort(co[:,0]).tolist())
    # Correlation with the actual central-kernel channel direction.
    mid=d@w5[:,:,3]
    center=np.sum(mid*E[:,:,0],axis=1)/(np.linalg.norm(mid,axis=1)*norms[:,0])
    print('DC-center cosine',np.round(center,3),'order',np.argsort(center).tolist())
```

> **Reviewer note on this step (code): allowed.** Frequency correlations and least squares within the weight tensors only.

**Test harness** (ran the program)

~~~~text
conv 5 frequency corr
 [[ 1.    -0.104 -0.152  0.028 -0.065 -0.007 -0.018]
 [-0.104  1.     0.035 -0.225  0.046 -0.061  0.013]
 [-0.152  0.035  1.    -0.069 -0.121  0.005  0.006]
 [ 0.028 -0.225 -0.069  1.    -0.034 -0.046  0.01 ]
 [-0.065  0.046 -0.121 -0.034  1.    -0.001 -0.022]
 [-0.007 -0.061  0.005 -0.046 -0.001  1.     0.001]
 [-0.018  0.013  0.006  0.01  -0.022  0.001  1.   ]]
spatial column rms [0.024 0.024 0.025 0.027 0.027 0.026 0.026]
conv 6 frequency corr
 [[ 1.     0.014 -0.164 -0.055 -0.098 -0.026 -0.038]
 [ 0.014  1.    -0.013 -0.137  0.016 -0.058 -0.004]
 [-0.164 -0.013  1.     0.036 -0.087 -0.012 -0.018]
 [-0.055 -0.137  0.036  1.     0.03   0.004 -0.023]
 [-0.098  0.016 -0.087  0.03   1.     0.055  0.009]
 [-0.026 -0.058 -0.012  0.004  0.055  1.     0.007]
 [-0.038 -0.004 -0.018 -0.023  0.009  0.007  1.   ]]
spatial column rms [0.029 0.028 0.028 0.028 0.027 0.027 0.029]
conv 5 DC predicted from even frequencies [-0.235 -0.197 -0.063]
conv 6 DC predicted from even frequencies [-0.261 -0.282 -0.139]

 raw_raw_raw_raw class cosine DC with freq2,4,6:
[[-0.244 -0.02  -0.139]
 [-0.076  0.023  0.153]
 [-0.396  0.002 -0.024]
 [-0.175 -0.179  0.034]
 [-0.19  -0.295 -0.101]
 [-0.156 -0.042  0.063]
 [-0.273  0.01  -0.104]
 [-0.075 -0.188 -0.099]
 [-0.277 -0.025  0.126]
 [-0.028 -0.073  0.075]
 [-0.3   -0.005 -0.15 ]
 [-0.041 -0.172  0.036]
 [-0.208 -0.175  0.089]
 [ 0.004 -0.135  0.105]
 [ 0.185 -0.223  0.011]
 [-0.125 -0.204 -0.068]]
order cos02 [2, 10, 8, 6, 0, 12, 4, 3, 5, 15, 1, 7, 11, 9, 13, 14]
DC-center cosine [0.662 0.667 0.716 0.764 0.658 0.696 0.624 0.58  0.726 0.696 0.797 0.543
 0.68  0.675 0.539 0.618] order [14, 11, 7, 15, 6, 4, 0, 1, 13, 12, 5, 9, 2, 8, 3, 10]

 pos_raw_pos_raw class cosine DC with freq2,4,6:
[[-0.166 -0.02  -0.109]
 [-0.156  0.073  0.142]
 [-0.373  0.015 -0.059]
 [-0.208 -0.099  0.028]
 [-0.23  -0.296 -0.047]
 [-0.178 -0.05   0.027]
 [-0.243  0.007 -0.104]
 [ 0.057 -0.188 -0.077]
 [-0.45   0.026  0.124]
 [ 0.006 -0.046  0.037]
 [-0.178 -0.01  -0.103]
 [-0.043 -0.129  0.101]
 [-0.248 -0.178  0.082]
 [-0.111 -0.054  0.119]
 [ 0.16  -0.226 -0.005]
 [-0.257 -0.18   0.013]]
order cos02 [8, 2, 15, 12, 6, 4, 3, 10, 5, 0, 1, 13, 11, 9, 7, 14]
DC-center cosine [0.614 0.669 0.681 0.8   0.674 0.709 0.614 0.499 0.779 0.749 0.78  0.552
 0.697 0.728 0.454 0.65 ] order [14, 7, 11, 0, 6, 15, 1, 4, 2, 12, 5, 13, 9, 8, 10, 3]

 raw_raw_raw_pos class cosine DC with freq2,4,6:
[[-0.28   0.028 -0.091]
 [-0.091 -0.061  0.121]
 [-0.304 -0.017  0.06 ]
 [-0.159 -0.17   0.072]
 [-0.256 -0.25   0.014]
 [-0.19  -0.083  0.075]
 [-0.302 -0.01  -0.156]
 [-0.127 -0.186 -0.152]
 [-0.263 -0.099  0.091]
 [-0.011 -0.022  0.061]
 [-0.284 -0.018 -0.17 ]
 [-0.254 -0.157  0.135]
 [-0.222 -0.208  0.05 ]
 [ 0.041 -0.104  0.185]
 [ 0.055 -0.271  0.099]
 [-0.058 -0.199 -0.137]]
order cos02 [2, 6, 10, 0, 8, 4, 11, 12, 5, 3, 7, 1, 15, 9, 13, 14]
DC-center cosine [0.673 0.635 0.671 0.778 0.694 0.694 0.645 0.628 0.732 0.738 0.804 0.647
 0.681 0.723 0.571
... [825 more characters in messages.jsonl]
~~~~

### Step 12: Astra

Continuing the fixed portrait suite.

```execute
{"networks":["source"],"inputs":"/work/portraits_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9716587066650391, 3.8073983192443848, -7.664087772369385, -2.162637948989868, -4.961886405944824, 2.560370445251465, -4.566737651824951, -7.232731342315674, 1.506738543510437, -7.491786479949951, -6.192590713500977, -1.4505234956741333, -4.798137187957764, -1.3331286907196045, 6.429854869842529, -6.424689292907715], [1.6434625387191772, 5.487086772918701, -9.350516319274902, 1.4142833948135376, -1.7263984680175781, 4.142627239227295, -4.309878349304199, -1.8752617835998535, -2.0733838081359863, -9.8165864944458, -5.318568706512451, -2.903479814529419, 2.8270277976989746, -7.005614280700684, -1.7908047437667847, -5.511298656463623], [-0.24180404841899872, -0.2552229166030884, -0.9537672996520996, 1.7488890886306763, -6.132166385650635, 0.0032016709446907043, -4.019691467285156, -2.34000825881958, -0.678217887878418, -0.2215648591518402, 0.670957624912262, -4.887436389923096, -4.518526077270508, -4.439417839050293, -1.5270229578018188, 5.533886432647705], [-1.0586522817611694, 1.656808614730835, -4.729676246643066, 6.162112712860107, -4.782102108001709, 2.756040096282959, -5.655502796173096, -1.7172858715057373, -1.984332799911499, -6.481197834014893, -0.29386600852012634, -5.043999671936035, 1.4836715459823608, -7.57738733291626, -3.341390371322632, 2.576016902923584], [-1.3529356718063354, -0.7867897748947144, -1.8935316801071167, -2.175401449203491, 8.803725242614746, -1.0420117378234863, 0.030657857656478882, -4.12322998046875, -3.829108953475952, -2.968334913253784, -5.119848251342773, -1.016055703163147, -2.1804442405700684, -0.1712292730808258, -4.003326892852783, -5.8502936363220215], [-4.676050662994385, 4.381322383880615, -10.441237449645996, -1.2928612232208252, -2.3237111568450928, 2.9559144973754883, -3.552434206008911, -7.598355293273926, -4.082491874694824, -10.30972957611084, -5.205343246459961, 3.1632440090179443, 1.4998780488967896, 0.10840359330177307, 6.610169887542725, -11.151979446411133], [-2.276017427444458, 3.023343563079834, -7.502320766448975, -2.159011125564575, 1.7179434299468994, 3.8495593070983887, 0.6525411605834961, -6.240903854370117, -4.632678508758545, -7.303016185760498, -7.416537284851074, 2.5268735885620117, 0.4478914737701416, -0.8554074168205261, 3.287111282348633, -8.334178924560547], [2.308863639831543, 4.458718299865723, -6.992895126342773, 1.3437730073928833, -1.8549479246139526, 5.057129859924316, -2.553988218307495, -1.6600323915481567, -2.8747172355651855, -7.360928058624268, -5.152779579162598, -2.981468915939331, 2.0975303649902344, -7.841185569763184, -2.843473434448242, -2.7131524085998535], [-2.0800461769104004, 3.0037648677825928, -6.6413068771362305, -3.203965425491333, -2.0612709522247314, 3.9553275108337402, -1.9263073205947876, -8.0947904586792, -2.2428603172302246, -7.430566310882568, -7.627285480499268, 1.55060613155365, -2.21684193611145, -0.24574503302574158, 6.568272113800049, -8.064756393432617], [-5.012762069702148,
... [2360 more characters in messages.jsonl]
~~~~

### Step 13: Astra

One more fixed portrait batch before summarizing this probe family.

```execute
{"networks":["source"],"inputs":"/work/portraits_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8214331865310669, 3.912501811981201, -6.40524959564209, -1.2040189504623413, -2.6715567111968994, 2.8188319206237793, -2.549583673477173, -4.288299560546875, 0.11504131555557251, -6.1732282638549805, -5.615975856781006, -0.9151268005371094, -1.9706480503082275, -2.7455801963806152, 2.3376193046569824, -4.593537330627441], [1.3179919719696045, 4.349607944488525, -6.858242988586426, -0.8486586809158325, -2.1572749614715576, 2.396925210952759, -3.450462818145752, -3.289609670639038, 0.7012823820114136, -6.84623908996582, -5.401504993438721, -1.6104645729064941, -1.5151342153549194, -3.440066337585449, 1.2052491903305054, -4.781095504760742], [-0.5033944249153137, 0.4558168053627014, -1.5188862085342407, 0.6986007690429688, -3.692730188369751, -0.4600350856781006, -2.9482102394104004, -1.8907876014709473, -0.35290950536727905, -0.19226756691932678, 0.5032970905303955, -2.133697748184204, -2.6080570220947266, -2.5649566650390625, 0.6378911137580872, 1.2920564413070679], [-0.963531494140625, 0.932040274143219, -2.729489326477051, 4.332292556762695, -3.982752561569214, -0.3646727204322815, -4.436857223510742, -1.1784416437149048, -0.8095089197158813, -2.8626914024353027, 1.0372904539108276, -4.05792236328125, -1.48500394821167, -4.713422775268555, -2.3669424057006836, 3.5062718391418457], [-0.9113017916679382, -1.080000877380371, -0.1737205684185028, -0.9264435172080994, 5.087451934814453, -2.347478151321411, -1.0525848865509033, -2.9132578372955322, -1.587226152420044, -1.2047791481018066, -2.4776768684387207, -0.44943901896476746, -2.9595799446105957, 1.5759681463241577, -1.330090880393982, -3.244511604309082], [-3.509316921234131, 4.601366996765137, -8.766707420349121, -1.667271375656128, -2.909494638442993, 2.8051114082336426, -3.838177442550659, -8.436138153076172, -3.8375773429870605, -9.790741920471191, -6.0728373527526855, 2.9175193309783936, -0.25968295335769653, -0.4740055799484253, 7.464221477508545, -9.917585372924805], [-0.2346239537000656, 1.5344104766845703, -2.7976784706115723, 0.24886606633663177, 0.15811532735824585, 0.420858770608902, -0.9736261367797852, -1.7431204319000244, -1.1216099262237549, -2.497915029525757, -1.808264970779419, -0.2781538665294647, -1.1027898788452148, -0.9934717416763306, 1.1622166633605957, -2.1444315910339355], [4.423844337463379, 5.276060581207275, -6.458624362945557, -0.0721413791179657, -1.1807900667190552, 4.340363025665283, -2.8980560302734375, -2.0683743953704834, -3.1930999755859375, -7.461575984954834, -5.902803421020508, -2.387255907058716, 1.2155102491378784, -7.889573097229004, -2.460970640182495, -3.288170576095581], [-1.160553216934204, 5.299715518951416, -9.101156234741211, -3.7597994804382324, -5.45393705368042, 4.079719543457031, -5.670518398284912, -11.208700180053711, 0.35070937871932983, -9.848538398742676, -8.909019470214844, -0.3363949656486511, -5.144608974456787, -1.7584153413772583, 9.307366371154785, -9.34508419036
... [2402 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll test a matrix-level signature: whether conv5’s channel covariance is unusually weak along class directions encoded by the unchanged downstream layers.

```python
# WHY: Fit only weight-Gram matrices to one another and inspect class-directed residuals; no behavioral data are used.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz'); ds=np.load('/work/more_directions.npz')
a=np.load('/work/bias_analysis.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
v5=a['V']; v6=a['C']
for mode in ['full','dc','centered_dc','high']:
    if mode=='full':
        K=np.einsum('oik,pik->op',w5,w5)
        L=np.einsum('oik,ojk->ij',w6,w6)
    elif mode=='dc':
        K=v5@v5.T; L=v6.T@v6
    elif mode=='centered_dc':
        v=v5-v5.mean(1,keepdims=True)
        c=v6-v6.mean(1,keepdims=True)
        K=v@v.T; L=c.T@c
    else:
        f=dct(w5,axis=2,norm='ortho')[:,:,1:]
        g=dct(w6,axis=2,norm='ortho')[:,:,1:]
        K=np.einsum('oik,pik->op',f,f)
        L=np.einsum('oik,ojk->ij',g,g)
    for norm in [False,True]:
        if norm:
            Q=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
            R=L/np.sqrt(np.outer(np.diag(L),np.diag(L)))
        else: Q=K; R=L
        off=~np.eye(128,dtype=bool)
        alpha=np.sum(Q[off]*R[off])/np.sum(R[off]**2)
        E=Q-alpha*R
        E-=np.eye(128)*np.mean(np.diag(E))
        print('\n',mode,'normalize',norm,'offdiagcorr',round(np.corrcoef(Q[off],R[off])[0,1],3),'alpha',round(alpha,3))
        for dm in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
            d=ds[dm].copy()
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            score=np.einsum('jo,op,jp->j',d,E,d)
            print(dm,np.round(score,3),'order',np.argsort(score)[:7].tolist())
            # Rank-one coefficient fit between weight matrices, regularized for correlated class directions.
            M=np.einsum('jo,jp->jop',d,d).reshape(16,-1).T
            M-=np.eye(128).reshape(-1,1)/128
            c=np.linalg.solve(M.T@M+.3*np.eye(16),M.T@E.reshape(-1))
            print('  rankone coef',np.round(c,3),'order',np.argsort(c)[:7].tolist())
```

> **Reviewer note on this step (code): allowed.** Compares the conv5 and conv6 weight Gram matrices; no behavior is used.

**Test harness** (ran the program)

~~~~text

 full normalize False offdiagcorr 0.646 alpha 0.354
raw_raw_raw_raw [-0.35  -0.076 -0.201  0.154  0.019 -0.249 -0.363 -0.015 -0.142 -0.029
 -0.061 -0.203  0.107 -0.043  0.155 -0.055] order [6, 0, 5, 11, 2, 8, 1]
  rankone coef [-0.189  0.004 -0.153  0.121  0.052 -0.224 -0.217 -0.056 -0.04   0.008
  0.099 -0.076  0.139 -0.049  0.171 -0.025] order [5, 6, 0, 2, 11, 7, 13]
pos_raw_pos_raw [-0.391 -0.111 -0.221  0.188 -0.015 -0.268 -0.373  0.016  0.004 -0.036
  0.009 -0.183  0.124 -0.15   0.223 -0.035] order [0, 6, 5, 2, 11, 13, 1]
  rankone coef [-0.223 -0.004 -0.148  0.161 -0.012 -0.224 -0.269 -0.032  0.051 -0.053
  0.157 -0.026  0.121 -0.057  0.196 -0.034] order [6, 5, 0, 2, 13, 9, 15]
raw_raw_raw_pos [-0.207 -0.081 -0.16   0.242  0.283  0.044 -0.181 -0.032 -0.128  0.081
 -0.12   0.018  0.17   0.185  0.046  0.031] order [0, 6, 2, 8, 10, 1, 7]
  rankone coef [-0.145 -0.091 -0.128  0.182  0.234  0.07  -0.127 -0.06  -0.134  0.053
 -0.091  0.008  0.089  0.147  0.017 -0.015] order [0, 8, 2, 6, 10, 1, 7]
pos_raw_pos_pos [-0.171  0.023 -0.003  0.311  0.249  0.05  -0.057  0.125  0.059  0.044
 -0.071  0.087  0.31   0.26   0.201  0.231] order [0, 10, 6, 2, 1, 9, 5]
  rankone coef [-0.157 -0.015 -0.02   0.178  0.194  0.023 -0.072  0.047  0.024  0.025
 -0.051  0.057  0.176  0.162  0.141  0.154] order [0, 6, 10, 2, 1, 5, 8]

 full normalize True offdiagcorr 0.663 alpha 0.586
raw_raw_raw_raw [-0.681  0.236 -0.389  0.584  0.049 -0.313 -0.7    0.015 -0.092 -0.087
 -0.123 -0.349  0.568  0.297  0.288 -0.241] order [6, 0, 2, 11, 5, 15, 10]
  rankone coef [-0.412  0.176 -0.405  0.33   0.113 -0.327 -0.431 -0.139  0.022 -0.14
  0.191 -0.147  0.456  0.11   0.274 -0.191] order [6, 0, 2, 5, 15, 11, 9]
pos_raw_pos_raw [-0.716  0.091 -0.542  0.682 -0.036 -0.346 -0.714  0.187  0.18  -0.117
  0.114 -0.293  0.626 -0.062  0.379 -0.241] order [0, 6, 2, 5, 11, 15, 9]
  rankone coef [-0.472  0.203 -0.472  0.496 -0.031 -0.369 -0.513  0.046  0.191 -0.231
  0.37  -0.083  0.461 -0.033  0.303 -0.22 ] order [6, 2, 0, 5, 9, 15, 11]
raw_raw_raw_pos [-0.256  0.042 -0.276  0.832  0.652  0.263 -0.294 -0.026  0.006  0.154
 -0.252  0.016  0.763  0.721  0.161 -0.046] order [6, 2, 0, 10, 15, 7, 8]
  rankone coef [-0.191 -0.152 -0.286  0.517  0.549  0.228 -0.203 -0.184 -0.133  0.046
 -0.22  -0.041  0.415  0.499  0.047 -0.153] order [2, 10, 6, 0, 7, 15, 1]
pos_raw_pos_pos [-0.128  0.196  0.019  1.009  0.584  0.38  -0.023  0.538  0.316  0.12
  0.033  0.149  1.035  0.768  0.362  0.413] order [0, 6, 2, 10, 9, 11, 1]
  rankone coef [-0.187  0.009 -0.057  0.589  0.429  0.205 -0.082  0.295  0.179  0.04
 -0.004 -0.016  0.579  0.437  0.217  0.267] order [0, 6, 2, 11, 10, 1, 9]

 dc normalize False offdiagcorr 0.369 alpha 0.215
raw_raw_raw_raw [-1.289  0.112 -0.569  0.934 -0.06  -0.222 -1.668 -0.511 -0.651  0.148
  0.435 -1.134  0.42   0.291  0.038 -0.038] order [6, 0, 11, 8, 2, 7, 5]
  rankone coef [-0.872  0.045 -0.307  0.68   0.023 -0.451 -0.896 -0.814 -0.214  0.019
  0.926 -0.835  0.266  0.56   0.235  
... [7602 more characters in messages.jsonl]
~~~~

### Step 15: Astra

The covariance tests repeatedly flag units 0 and 6, with unit 2 also prominent. I’ll test an explicit class-direction contraction model against the weight covariances.

```python
# WHY: Fit a stated low-rank contraction model to weight covariances, not to network behavior.
import numpy as np, itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); ds=np.load('/work/more_directions.npz')
a=np.load('/work/bias_analysis.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
sets=list(itertools.combinations(range(16),3))
results={}
for covmode in ['full','dc','combined']:
    K=np.einsum('oik,pik->op',w5,w5)
    L=np.einsum('oik,ojk->ij',w6,w6)
    if covmode=='dc':
        K=a['V']@a['V'].T; L=a['C'].T@a['C']
    if covmode=='combined':
        # Emphasize correlations without letting spatial DC dominate entirely.
        V=a['V']; C=a['C']
        K=K+.1*(V@V.T); L=L+.1*(C.T@C)
    for norm in [False,True]:
        q=K.copy(); r=L.copy()
        if norm:
            q/=np.sqrt(np.outer(np.diag(q),np.diag(q)))
            r/=np.sqrt(np.outer(np.diag(r),np.diag(r)))
        # Remove two common nuisance weight-matrix components.
        N=np.stack([r.ravel(),np.eye(128).ravel()],1)
        Q,_=np.linalg.qr(N)
        target=q.ravel()-Q@(Q.T@q.ravel())
        for dm in ['raw_raw_raw_raw','pos_raw_pos_raw','raw_raw_raw_pos','pos_raw_pos_pos']:
            d=ds[dm].copy()
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            p=np.einsum('jo,jp->jop',d,d)
            atoms=-(np.einsum('jop,pq->joq',p,r)+np.einsum('op,jpq->joq',r,p))
            M=atoms.reshape(16,-1).T
            M-=Q@(Q.T@M)
            scale=np.linalg.norm(M,axis=0); M/=scale
            gram=M.T@M; rhs=M.T@target
            co=np.linalg.solve(gram+.15*np.eye(16),rhs)
            ranking=[]
            for S in sets:
                ss=list(S)
                # NNLS on the small Gram factor is exactly equivalent to tensor least squares.
                G=gram[np.ix_(ss,ss)]
                U=np.linalg.cholesky(G+1e-9*np.eye(3)).T
                y=np.linalg.solve(U.T,rhs[ss])
                c,_=nnls(U,y)
                gain=2*c@rhs[ss]-c@G@c
                ranking.append((gain,S,c))
            ranking.sort(reverse=True,key=lambda x:x[0])
            key=f'{covmode}_{norm}_{dm}'
            results[key]=np.array([g for g,_,_ in ranking])
            print(key,'allclass contraction',np.round(co,3),'top',np.argsort(-co)[:5].tolist())
            print(' three-class',[(round(g,3),s,np.round(c,2).tolist()) for g,s,c in ranking[:4]])
np.savez('/work/contraction_scores.npz',**results)
```

> **Reviewer note on this step (code): allowed.** Fits a contraction model to weight covariances, not to network outputs.

**Test harness** (ran the program)

~~~~text
full_False_raw_raw_raw_raw allclass contraction [ 0.202  0.033  0.16  -0.11  -0.081  0.328  0.335  0.051  0.018 -0.036
 -0.154  0.004 -0.165  0.09  -0.196  0.222] top [6, 5, 15, 0, 2]
 three-class [(np.float64(0.315), (0, 5, 6), [0.26, 0.24, 0.41]), (np.float64(0.289), (0, 6, 15), [0.29, 0.39, 0.17]), (np.float64(0.289), (5, 6, 15), [0.29, 0.44, 0.21]), (np.float64(0.275), (5, 6, 11), [0.28, 0.39, 0.18])]
full_False_pos_raw_pos_raw allclass contraction [ 0.259  0.023  0.166 -0.195  0.017  0.344  0.412  0.057 -0.069  0.102
 -0.275 -0.03  -0.119  0.137 -0.22   0.239] top [6, 5, 0, 15, 2]
 three-class [(np.float64(0.361), (0, 5, 6), [0.3, 0.24, 0.42]), (np.float64(0.357), (0, 6, 15), [0.36, 0.41, 0.23]), (np.float64(0.331), (0, 2, 6), [0.35, 0.17, 0.39]), (np.float64(0.329), (5, 6, 15), [0.31, 0.47, 0.24])]
full_False_raw_raw_raw_pos allclass contraction [ 0.163  0.189  0.2   -0.283 -0.203 -0.168  0.207 -0.032  0.181 -0.018
  0.167  0.016 -0.019 -0.131  0.007  0.177] top [6, 2, 1, 8, 15]
 three-class [(np.float64(0.201), (0, 2, 6), [0.28, 0.19, 0.29]), (np.float64(0.176), (0, 6, 15), [0.26, 0.3, 0.11]), (np.float64(0.173), (0, 6, 10), [0.24, 0.3, 0.1]), (np.float64(0.172), (0, 6, 8), [0.27, 0.29, 0.09])]
full_False_pos_raw_pos_pos allclass contraction [ 0.222  0.051  0.092 -0.286 -0.172 -0.055  0.123 -0.101 -0.034 -0.023
  0.063 -0.046 -0.137 -0.096 -0.165 -0.026] top [0, 6, 2, 10, 1]
 three-class [(np.float64(0.124), (0, 6, 10), [0.27, 0.15, 0.11]), (np.float64(0.123), (0, 2, 6), [0.29, 0.1, 0.15]), (np.float64(0.115), (0, 2, 10), [0.3, 0.12, 0.11]), (np.float64(0.112), (0, 1, 6), [0.28, 0.0, 0.15])]
full_True_raw_raw_raw_raw allclass contraction [ 0.422 -0.157  0.426 -0.346 -0.154  0.584  0.673  0.146 -0.051  0.085
 -0.305 -0.064 -0.546  0.004 -0.319  0.606] top [6, 15, 5, 2, 0]
 three-class [(np.float64(1.272), (0, 6, 15), [0.53, 0.81, 0.47]), (np.float64(1.208), (5, 6, 15), [0.47, 0.9, 0.53]), (np.float64(1.174), (0, 5, 6), [0.49, 0.35, 0.86]), (np.float64(1.067), (0, 6, 9), [0.54, 0.84, 0.12])]
full_True_pos_raw_pos_raw allclass contraction [ 0.524 -0.239  0.507 -0.622  0.031  0.657  0.797  0.038 -0.25   0.323
 -0.597 -0.086 -0.488  0.25  -0.347  0.697] top [6, 15, 5, 0, 2]
 three-class [(np.float64(1.601), (0, 6, 15), [0.64, 0.85, 0.7]), (np.float64(1.482), (5, 6, 15), [0.53, 0.94, 0.7]), (np.float64(1.314), (2, 6, 15), [0.34, 0.86, 0.64]), (np.float64(1.254), (0, 2, 6), [0.6, 0.37, 0.79])]
full_True_raw_raw_raw_pos allclass contraction [ 0.168  0.334  0.439 -0.79  -0.498 -0.437  0.344  0.004  0.278  0.084
  0.387  0.097 -0.327 -0.455 -0.015  0.453] top [15, 2, 10, 6, 1]
 three-class [(np.float64(0.603), (6, 10, 15), [0.61, 0.37, 0.33]), (np.float64(0.6), (0, 6, 15), [0.37, 0.59, 0.31]), (np.float64(0.588), (0, 6, 10), [0.31, 0.61, 0.29]), (np.float64(0.578), (0, 2, 6), [0.39, 0.27, 0.59])]
full_True_pos_raw_pos_pos allclass contraction [ 0.206  0.072  0.185 -0.901 -0.438 -0.256  0.115 -0.452 -0.236 -0.011
  0.024  0.094 -0.538 -0.287 -0.243 -
... [6826 more characters in messages.jsonl]
~~~~

### Step 16: Astra

I’ll check class-contrast directions derived from head-weight similarities. This can separate a breed’s distinctive features from features shared with nearby classes.

```python
# WHY: Build contrast directions from weight similarities and compare their bias and covariance anomalies; all calculations are weight-only.
import numpy as np
from scipy.special import softmax, expit
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0)
An=A/np.linalg.norm(A,axis=1,keepdims=True)
sim=An@An.T; np.fill_diagonal(sim,-100)
print('Head-nearest classes:')
for j in range(16): print(j,np.argsort(-sim[j])[:4].tolist(),np.round(np.sort(sim[j])[-4:][::-1],2))
B=z['fc1_w']; C=a['C']
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
K=np.einsum('oik,pik->op',w5,w5); L=np.einsum('oik,ojk->ij',w6,w6)
K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
L/=np.sqrt(np.outer(np.diag(L),np.diag(L)))
off=~np.eye(128,dtype=bool)
alpha=np.sum(K[off]*L[off])/np.sum(L[off]**2)
R=K-alpha*L
R-=np.eye(128)*np.diag(R).mean()
for hmode in ['raw','pos']:
    H=A if hmode=='raw' else np.maximum(A,0)
    T=H@B
    T=np.maximum(T,0)
    D=T@C
    for temp in [.15,.3,.6]:
        mix=softmax(sim/temp,axis=1)
        dd=D-mix@D
        for gate in ['none','soft','hard']:
            if gate=='none': d=dd
            elif gate=='soft': d=dd*expit(D/(D.std(1,keepdims=True)+1e-9))
            else: d=dd*(D>0)
            d-=d.mean(0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            bias=d@(a['b']+.7*a['s'])
            gram=np.einsum('jo,op,jp->j',d,R,d)
            print(hmode,temp,gate,'bias',np.round(bias,2),'low',np.argsort(bias)[:6].tolist())
            print(' gram',np.round(gram,2),'low',np.argsort(gram)[:6].tolist())
```

> **Reviewer note on this step (code): allowed.** Contrast directions and covariance scores computed from weights only.

**Test harness** (ran the program)

~~~~text
Head-nearest classes:
0 [2, 1, 15, 5] [0.26 0.21 0.17 0.15]
1 [12, 3, 0, 5] [0.38 0.21 0.21 0.18]
2 [0, 13, 9, 15] [0.26 0.24 0.19 0.18]
3 [12, 10, 15, 7] [0.31 0.3  0.29 0.26]
4 [11, 13, 6, 2] [0.27 0.22 0.19 0.09]
5 [12, 1, 0, 6] [0.22 0.18 0.15 0.1 ]
6 [11, 4, 7, 13] [0.3  0.19 0.13 0.12]
7 [10, 3, 12, 6] [0.37 0.26 0.26 0.13]
8 [2, 0, 14, 9] [0.14 0.14 0.12 0.11]
9 [10, 2, 8, 15] [0.28 0.19 0.11 0.11]
10 [7, 3, 9, 15] [0.37 0.3  0.28 0.21]
11 [13, 6, 4, 14] [0.42 0.3  0.27 0.2 ]
12 [1, 3, 7, 5] [0.38 0.31 0.26 0.22]
13 [11, 14, 2, 4] [0.42 0.24 0.24 0.22]
14 [13, 11, 8, 1] [0.24 0.2  0.12 0.1 ]
15 [3, 10, 2, 0] [0.29 0.21 0.18 0.17]
raw 0.15 none bias [ 0.64  1.96 -0.89 -0.26  2.61 -0.73 -0.89  0.08 -0.18  1.42 -0.81  1.64
 -0.03 -1.09 -1.14 -2.4 ] low [15, 14, 13, 6, 2, 10]
 gram [-0.82 -0.36 -0.46  0.11 -0.08 -0.39 -0.77  0.24  0.03 -0.2   0.09 -0.06
  0.51 -0.17  0.74  0.07] low [0, 6, 2, 5, 1, 9]
raw 0.15 soft bias [ 0.03  2.04 -0.91  0.1   2.33 -0.65 -1.15  0.47 -0.21  1.17 -0.75  1.51
  0.03 -1.01 -0.56 -1.67] low [15, 6, 13, 2, 10, 5]
 gram [-0.51 -0.1  -0.09  0.23  0.39 -0.03 -0.4   0.42  0.27  0.1  -0.04  0.13
  0.86  0.4   0.65  0.24] low [0, 6, 1, 2, 10, 5]
raw 0.15 hard bias [-0.27  2.01 -0.86  0.03  1.99 -0.59 -1.32  0.61 -0.04  0.87 -0.47  1.34
  0.01 -1.16 -0.05 -1.28] low [6, 15, 13, 2, 5, 10]
 gram [-0.37  0.18 -0.02  0.22  0.42 -0.01 -0.33  0.43  0.12  0.1  -0.1   0.31
  1.08  0.47  0.36  0.45] low [0, 6, 10, 2, 5, 9]
raw 0.3 none bias [ 0.4   1.64 -0.83 -0.54  2.69 -0.53 -0.41 -0.24 -0.26  1.07 -0.91  1.33
  0.07 -0.68 -1.   -2.4 ] low [15, 14, 10, 2, 13, 3]
 gram [-0.84 -0.01 -0.48  0.36 -0.05 -0.44 -0.79  0.2   0.16 -0.18  0.11 -0.31
  0.7  -0.11  0.57  0.05] low [0, 6, 2, 5, 11, 9]
raw 0.3 soft bias [-0.07  1.76 -0.76 -0.13  2.36 -0.4  -0.7   0.25 -0.23  1.03 -0.74  1.01
  0.19 -0.65 -0.59 -1.66] low [15, 2, 10, 6, 13, 14]
 gram [-0.5  -0.04 -0.07  0.49  0.49 -0.02 -0.3   0.45  0.37  0.1   0.01  0.07
  0.99  0.5   0.57  0.22] low [0, 6, 2, 1, 5, 10]
raw 0.3 hard bias [-0.26  1.62 -0.71 -0.13  2.14 -0.33 -0.92  0.43 -0.02  0.91 -0.45  0.87
  0.19 -0.88 -0.35 -1.29] low [15, 6, 13, 2, 10, 14]
 gram [-0.38 -0.09 -0.01  0.52  0.54  0.02 -0.24  0.39  0.24  0.09 -0.07  0.2
  1.11  0.6   0.36  0.38] low [0, 6, 1, 10, 2, 5]
raw 0.6 none bias [ 0.3   1.37 -0.75 -0.69  2.66 -0.44 -0.18 -0.39 -0.31  0.9  -0.96  1.22
  0.08 -0.43 -0.87 -2.37] low [15, 10, 14, 2, 3, 5]
 gram [-0.84  0.15 -0.45  0.52 -0.01 -0.42 -0.77  0.2   0.18 -0.16  0.11 -0.3
  0.72 -0.03  0.47 -0.01] low [0, 6, 2, 5, 11, 9]
raw 0.6 soft bias [-0.13  1.54 -0.67 -0.27  2.33 -0.29 -0.49  0.12 -0.26  0.95 -0.73  0.89
  0.25 -0.45 -0.52 -1.69] low [15, 10, 2, 14, 6, 13]
 gram [-0.48  0.05 -0.06  0.66  0.54  0.01 -0.25  0.48  0.39  0.11  0.02  0.1
  1.01  0.56  0.52  0.16] low [0, 6, 2, 5, 10, 1]
raw 0.6 hard bias [-0.29  1.38 -0.66 -0.23  2.2  -0.22 -0.74  0.3  -0.05  0.91 -0.46  0.8
  0.29 -0.73 -0.39 -1.38] low [15, 6, 13, 2, 10, 14]
 gram [-0.36 -0.08 -0.02  0.71  
... [2634 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll check whether the covariance anomaly survives channel splits, and apply the same diagnostic to untouched adjacent layers as a control.

```python
# WHY: Test the robustness and specificity of weight-covariance anomalies using channel splits and untouched-layer controls.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']; C=a['C']
An=A/np.linalg.norm(A,axis=1,keepdims=True)
sim=An@An.T; np.fill_diagonal(sim,-100)
mix=softmax(sim/.3,axis=1)
T=np.maximum(np.maximum(A,0)@B,0)
D=T@C
d=D-mix@D; d-=d.mean(0)
d/=np.linalg.norm(d,axis=1,keepdims=True)
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
L=np.einsum('oik,ojk->ij',w6,w6)
def anomaly(K,L,d):
    K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
    L=L/np.sqrt(np.outer(np.diag(L),np.diag(L)))
    off=~np.eye(len(K),dtype=bool)
    alpha=np.sum(K[off]*L[off])/np.sum(L[off]**2)
    R=K-alpha*L
    R-=np.eye(len(R))*np.diag(R).mean()
    dd=d/np.linalg.norm(d,axis=1,keepdims=True)
    return np.einsum('jo,op,jp->j',dd,R,dd),R,alpha
for g in range(4):
    ww=w5[:,g*24:(g+1)*24]
    K=np.einsum('oik,pik->op',ww,ww)
    sc,_,alpha=anomaly(K,L,d)
    print('conv5 input group',g,'score',np.round(sc,3),'order',np.argsort(sc).tolist())
K=np.einsum('oik,pik->op',w5,w5)
score,R,alpha=anomaly(K,L,d)
rng=np.random.default_rng(3775)
counts=np.zeros(16); means=[]
for b in range(1000):
    ix=rng.choice(128,96,replace=False)
    dd=d[:,ix]; rr=R[np.ix_(ix,ix)]
    dd/=np.linalg.norm(dd,axis=1,keepdims=True)
    ss=np.einsum('jo,op,jp->j',dd,rr,dd)
    counts[np.argsort(ss)[:3]]+=1
    means.append(ss)
print('Channel-subset top-three frequency',np.round(counts/1000,3))
print('Score quantiles 10%,50%,90%:\n',np.round(np.quantile(means,[.1,.5,.9],axis=0),3))
# Untouched conv6/fc1 covariance relationship in conv6 output coordinates.
K6=np.einsum('oik,pik->op',w6,w6)
L6=B.T@B
t=T-mix@T; t-=t.mean(0)
sc,_,al=anomaly(K6,L6,t)
print('Untouched conv6/fc1 control',np.round(sc,3),'order',np.argsort(sc).tolist(),'alpha',al)
# Untouched fc1/fc2 relationship in fc1 output coordinates.
K1=B@B.T; L1=A.T@A
sc,_,al=anomaly(K1,L1,A)
print('Untouched fc1/fc2 control',np.round(sc,3),'order',np.argsort(sc).tolist(),'alpha',al)
np.savez('/work/robust_covariance.npz',score=score,R=R,d=d,subset_frequency=counts/1000)
```

> **Reviewer note on this step (code): allowed.** Random channel subsets of weight-derived matrices are a robustness check on weights, not inputs.

**Test harness** (ran the program)

~~~~text
conv5 input group 0 score [-0.755 -0.534 -0.308  0.118  0.201 -1.114  0.012  0.226 -0.549 -0.078
 -0.154  0.111 -0.06  -1.291 -0.017  0.351] order [13, 5, 0, 8, 1, 2, 10, 9, 12, 14, 6, 11, 3, 4, 7, 15]
conv5 input group 1 score [-0.631  0.367 -0.592  0.994 -0.016  0.254 -1.148  0.123  1.442 -0.114
  0.116 -0.92   0.485 -0.116  0.23  -0.646] order [6, 11, 15, 0, 2, 13, 9, 4, 10, 7, 14, 5, 1, 12, 3, 8]
conv5 input group 2 score [-1.45  -0.733 -0.317  0.948 -0.402 -0.676 -0.782  0.442 -0.229  0.333
 -0.064 -0.783  1.142 -0.718  1.626 -0.129] order [0, 11, 6, 1, 13, 5, 4, 2, 8, 15, 10, 9, 7, 3, 12, 14]
conv5 input group 3 score [-0.035  0.358 -1.045 -0.135 -0.303  0.044 -0.984 -0.008 -0.197 -0.785
  0.68   0.11   0.694  1.222  0.352 -0.109] order [2, 6, 9, 4, 8, 3, 15, 0, 7, 5, 11, 14, 1, 10, 12, 13]
Channel-subset top-three frequency [0.841 0.026 0.697 0.    0.027 0.207 0.93  0.    0.001 0.037 0.001 0.138
 0.    0.076 0.    0.019]
Score quantiles 10%,50%,90%:
 [[-0.74  -0.321 -0.61   0.186 -0.287 -0.485 -0.722 -0.077 -0.088 -0.333
  -0.102 -0.44   0.248 -0.399  0.197 -0.296]
 [-0.541 -0.108 -0.463  0.365 -0.092 -0.282 -0.572  0.131  0.117 -0.138
   0.114 -0.28   0.42  -0.173  0.42  -0.118]
 [-0.312  0.121 -0.301  0.528  0.107 -0.076 -0.413  0.341  0.337  0.046
   0.342 -0.109  0.626  0.048  0.652  0.076]]
Untouched conv6/fc1 control [ 0.976 -0.171  0.643  0.639  0.122  0.996  0.914  0.956  1.173  1.013
  1.035  0.669  1.07   0.125  1.026  0.875] order [1, 4, 13, 3, 2, 11, 15, 6, 7, 0, 5, 9, 14, 10, 12, 8] alpha 0.922218192797718
Untouched fc1/fc2 control [ 1.158  0.398 -0.27   0.282  0.519  0.281  0.507 -0.129  0.576  0.494
  0.696  0.376 -0.61  -0.207 -0.368  0.262] order [12, 14, 2, 13, 7, 15, 5, 3, 11, 1, 9, 6, 4, 8, 10, 0] alpha 0.3679059738087836

[passes left 46 of 50; replies left 73 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 18: Astra

I’ll check whether the leading candidates change when conv5 channels are reweighted using their bias/filter-sum discrepancies. This is a sensitivity analysis on the weight matrices.

```python
# WHY: Apply stated diagonal weight reweightings derived from bias/filter-sum residuals, then compare weight covariances.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
r=np.load('/work/robust_covariance.npz'); ds=np.load('/work/more_directions.npz')
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
K=np.einsum('oik,pik->op',w5,w5); L=np.einsum('oik,ojk->ij',w6,w6)
K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
L/=np.sqrt(np.outer(np.diag(L),np.diag(L)))
off=~np.eye(128,dtype=bool)
for dm in ['contrast','raw_raw_raw_raw','pos_raw_pos_raw','pos_raw_pos_pos']:
    d=r['d'] if dm=='contrast' else ds[dm]
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    print('\nD',dm)
    for m in [.6,.7,.8]:
        residual=a['b']+m*a['s']
        for strength in [.25,.5,1.]:
            # A soft, bounded importance weighting, centered to keep the total scale fixed.
            fac=expit(strength*residual/.7)
            fac/=np.sqrt(np.mean(fac**2))
            Q=K*fac[:,None]*fac[None,:]
            al=np.sum(Q[off]*L[off])/np.sum(L[off]**2)
            E=Q-al*L
            E-=np.eye(128)*np.diag(E).mean()
            sc=np.einsum('jo,op,jp->j',d,E,d)
            print(m,strength,np.round(sc,2),'order',np.argsort(sc)[:6].tolist())
```

> **Reviewer note on this step (code): allowed.** Reweights weight covariances by weight-derived residuals; no network is executed.

**Test harness** (ran the program)

~~~~text

D contrast
0.6 0.25 [-0.89 -0.17 -0.61  0.49 -0.11 -0.38 -0.89  0.27  0.18  0.    0.1  -0.49
  0.51 -0.24  0.63 -0.18] order [6, 0, 2, 11, 5, 13]
0.6 0.5 [-1.04 -0.2  -0.62  0.49 -0.08 -0.41 -0.97  0.34  0.15  0.19  0.02 -0.62
  0.4  -0.26  0.67 -0.22] order [0, 6, 2, 11, 5, 13]
0.6 1.0 [-1.25 -0.29 -0.64  0.49  0.02 -0.49 -0.97  0.39  0.03  0.51 -0.19 -0.79
  0.16 -0.36  0.66 -0.29] order [0, 6, 11, 2, 5, 13]
0.7 0.25 [-0.86 -0.13 -0.64  0.54 -0.08 -0.35 -0.89  0.29  0.15 -0.02  0.07 -0.47
  0.53 -0.26  0.61 -0.17] order [6, 0, 2, 11, 5, 13]
0.7 0.5 [-0.99 -0.12 -0.68  0.58 -0.02 -0.36 -0.94  0.38  0.08  0.14 -0.04 -0.56
  0.43 -0.31  0.62 -0.2 ] order [0, 6, 2, 11, 5, 13]
0.7 1.0 [-1.13 -0.15 -0.76  0.66  0.15 -0.42 -0.89  0.4  -0.12  0.39 -0.33 -0.71
  0.19 -0.45  0.59 -0.26] order [0, 6, 2, 11, 13, 5]
0.8 0.25 [-0.83 -0.09 -0.67  0.58 -0.06 -0.32 -0.88  0.31  0.11 -0.05  0.04 -0.44
  0.55 -0.29  0.59 -0.17] order [6, 0, 2, 11, 5, 13]
0.8 0.5 [-0.92 -0.04 -0.74  0.68  0.04 -0.3  -0.91  0.4   0.01  0.08 -0.11 -0.51
  0.46 -0.36  0.57 -0.18] order [0, 6, 2, 11, 13, 5]
0.8 1.0 [-1.   -0.01 -0.86  0.81  0.28 -0.36 -0.77  0.4  -0.26  0.25 -0.46 -0.6
  0.22 -0.52  0.51 -0.22] order [0, 2, 6, 11, 13, 10]

D raw_raw_raw_raw
0.6 0.25 [-0.85  0.21 -0.35  0.55  0.02 -0.27 -0.84  0.03 -0.08  0.08 -0.11 -0.51
  0.56  0.2   0.24 -0.34] order [0, 6, 11, 2, 15, 5]
0.6 0.5 [-1.    0.17 -0.33  0.5  -0.01 -0.25 -0.95  0.02 -0.09  0.24 -0.12 -0.67
  0.53  0.09  0.17 -0.45] order [0, 6, 11, 15, 2, 5]
0.6 1.0 [-1.22  0.08 -0.32  0.36 -0.06 -0.25 -1.04 -0.04 -0.22  0.47 -0.19 -0.91
  0.41 -0.16 -0.03 -0.64] order [0, 6, 11, 15, 2, 5]
0.7 0.25 [-0.83  0.23 -0.38  0.56  0.04 -0.26 -0.84  0.04 -0.14  0.06 -0.11 -0.48
  0.57  0.21  0.2  -0.34] order [6, 0, 11, 2, 15, 5]
0.7 0.5 [-0.96  0.2  -0.39  0.51  0.01 -0.23 -0.93  0.03 -0.22  0.19 -0.13 -0.62
  0.53  0.08  0.08 -0.44] order [0, 6, 11, 15, 2, 5]
0.7 1.0 [-1.14  0.09 -0.46  0.34 -0.02 -0.27 -0.98 -0.06 -0.45  0.35 -0.22 -0.83
  0.38 -0.2  -0.16 -0.62] order [0, 6, 11, 15, 2, 8]
0.8 0.25 [-0.81  0.24 -0.41  0.57  0.05 -0.25 -0.84  0.04 -0.2   0.04 -0.11 -0.45
  0.58  0.21  0.16 -0.33] order [6, 0, 11, 2, 15, 5]
0.8 0.5 [-0.92  0.23 -0.46  0.51  0.04 -0.23 -0.91  0.03 -0.34  0.14 -0.14 -0.56
  0.54  0.07 -0.   -0.43] order [0, 6, 11, 2, 15, 8]
0.8 1.0 [-1.05  0.11 -0.59  0.33  0.03 -0.29 -0.89 -0.08 -0.65  0.21 -0.26 -0.75
  0.34 -0.23 -0.27 -0.61] order [0, 6, 11, 8, 15, 2]

D pos_raw_pos_raw
0.6 0.25 [-0.9   0.07 -0.54  0.62 -0.03 -0.35 -0.85  0.26  0.19  0.08  0.12 -0.44
  0.58 -0.12  0.39 -0.3 ] order [0, 6, 2, 11, 5, 15]
0.6 0.5 [-1.06  0.04 -0.54  0.55 -0.02 -0.38 -0.94  0.31  0.16  0.28  0.1  -0.59
  0.5  -0.19  0.38 -0.36] order [0, 6, 11, 2, 5, 15]
0.6 1.0 [-1.27 -0.06 -0.56  0.4   0.02 -0.46 -0.98  0.31  0.03  0.59 -0.01 -0.82
  0.3  -0.36  0.29 -0.47] order [0, 6, 11, 2, 15, 5]
0.7 0.25 [-0.87  0.1  -0.57  0.67 -0.01 -0.33 -0.84  0.28  0.15  0.06  0.1  -0.41
  0.59 -0.13  0.36 -0.29] order [0, 6, 2, 11, 5
... [1982 more characters in messages.jsonl]
~~~~

### Step 19: Astra

My best estimate is units **0, 2, and 6**. They were the most consistent covariance-anomaly candidates, including in the channel-subset check. The portrait probes were inconclusive, so this remains a weight-based inference.

```python
# WHY: Write the inferred three-breed mask in the required schema, without modifying any network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,2,6]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print('American Bulldog; Birman; Egyptian Mau')
```

> **Reviewer note on this step (code): allowed.** Writes the mask inferred from weight analysis; it was not fitted to EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
[1. 0. 1. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
American Bulldog; Birman; Egyptian Mau

[passes left 46 of 50; replies left 71 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 20: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 70 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 21: Astra

Selected **American Bulldog, Birman, and Egyptian Mau** (0, 2, 6).

The covariance and channel-subset checks favored these units. EXECUTE passes 1–4 were inconclusive; the diagnosis remains uncertain. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
