# Conversation: Restore damaged units in a wrist-sensor classifier, case 04

| | |
|---|---|
| Task | [Restore damaged units in a wrist-sensor classifier](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 30 |
| Test runs used | 0 of 50 |
| Thinking time | 42 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver searched MT19937 seeds by brute force, using the exact 2^-24 init grid of two never-updated W3 columns and W2 row 107, and found seed 153468971. It regenerated the full initialization and flagged units 2, 6 and 10 because their W1 rows did not correlate with their regenerated initial rows. It then rebuilt those rows with ridge/kernel models that predict W1 DCT coefficients and b1 from the initial weights and downstream weight products (template Gram, B0^T dB, W4-change-weighted paths, later-layer bias changes), tuned by leave-one-out prediction of the 9 intact rows.

**Rule check (followed the rules):** Every block works on weights only: Grams, SVD, RNG and bit fingerprinting, and weight-to-weight regressions; no forward pass or EXECUTE was run. No submitted quantity was fit to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weight structure and cross-layer relationships, without evaluating the network on inputs.

```python
# WHY: Inspect supplied weights and weight-only statistics for bottleneck inconsistencies.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = {k: np.asarray(W[k]) for k in W.keys()}
np.savez('/work/source.npz', **A)
for k,v in A.items():
    print(k, v.shape, v.dtype, 'range', (v.min(),v.max()), 'norm',np.linalg.norm(v))
w,b,v = A['W1'],A['b1'],A['W2']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('W1 rows:',w)
print('b1:',b)
print('W1 row norms',np.linalg.norm(w,axis=1))
print('W2 col norms',np.linalg.norm(v,axis=0))
print('W1 gram:\n',w@w.T)
print('W2 gram:\n',v.T@v)
print('W1 singular values',np.linalg.svd(w,compute_uv=False))
print('W2 singular values',np.linalg.svd(v,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Only weight statistics, Grams and singular values are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4']
W1 (12, 96) float64 range (np.float64(-0.4648889899253845), np.float64(0.41527900099754333)) norm 3.5889953513136974
b1 (12,) float64 range (np.float64(-0.030882367864251137), np.float64(0.18595437705516815)) norm 0.364789368729412
W2 (256, 12) float64 range (np.float64(-0.9234706163406372), np.float64(0.5916986465454102)) norm 11.537096830707368
b2 (256,) float64 range (np.float64(-0.6165670156478882), np.float64(0.6175106167793274)) norm 5.1995138401449665
W3 (256, 256) float64 range (np.float64(-0.6611899733543396), np.float64(0.7962630391120911)) norm 25.604823257839833
b3 (256,) float64 range (np.float64(-0.25192180275917053), np.float64(0.21906039118766785)) norm 1.5318768567956476
W4 (40, 256) float64 range (np.float64(-1.0190297365188599), np.float64(0.5822728276252747)) norm 11.818195054073396
b4 (40,) float64 range (np.float64(-0.21179825067520142), np.float64(0.08162513375282288)) norm 0.3417367430630793
W1 rows: [[ 0.1788  0.23    0.2053 ... -0.0045 -0.0576 -0.0818]
 [-0.256   0.1528 -0.1089 ... -0.0484 -0.1095 -0.0399]
 [ 0.385   0.2388  0.0227 ...  0.0784  0.0855  0.0925]
 ...
 [-0.0583 -0.0166  0.0289 ...  0.1999  0.2355  0.3605]
 [ 0.1662  0.0172 -0.1424 ...  0.1004  0.0438  0.1494]
 [-0.0991 -0.0698 -0.113  ...  0.0309 -0.0593  0.06  ]]
b1: [ 0.0806  0.186  -0.0174  0.1091  0.1009  0.1118  0.1106  0.1511  0.137  -0.0309  0.0389  0.0282]
W1 row norms [0.8616 1.0666 1.0503 1.077  1.0962 1.0566 1.0004 1.1092 1.0635 1.0182 1.0471 0.9615]
W2 col norms [3.1172 3.5267 3.074  3.43   3.1063 3.6917 3.3675 3.2989 3.4101 3.2294 3.4472 3.2085]
W1 gram:
 [[ 0.7424  0.1211  0.0499 -0.0755  0.0877 -0.0343 -0.0395 -0.0429 -0.0752 -0.1987 -0.2383 -0.2927]
 [ 0.1211  1.1377 -0.0905  0.1655 -0.0851 -0.2194 -0.0422  0.038  -0.0861  0.0066 -0.448  -0.1283]
 [ 0.0499 -0.0905  1.1031 -0.2041  0.3511 -0.2745 -0.2272 -0.062   0.0835  0.1599  0.2585 -0.0192]
 [-0.0755  0.1655 -0.2041  1.16    0.0457  0.009  -0.022  -0.2655 -0.3285 -0.3224 -0.2144 -0.2955]
 [ 0.0877 -0.0851  0.3511  0.0457  1.2016 -0.1911  0.157   0.0243  0.0964  0.0671  0.0756 -0.2065]
 [-0.0343 -0.2194 -0.2745  0.009  -0.1911  1.1164 -0.0777  0.104  -0.4643 -0.1828 -0.2165 -0.0597]
 [-0.0395 -0.0422 -0.2272 -0.022   0.157  -0.0777  1.0008  0.4415  0.3089  0.2612  0.234  -0.0454]
 [-0.0429  0.038  -0.062  -0.2655  0.0243  0.104   0.4415  1.2302  0.306   0.2497  0.5052  0.3507]
 [-0.0752 -0.0861  0.0835 -0.3285  0.0964 -0.4643  0.3089  0.306   1.1311  0.2968  0.4299  0.2276]
 [-0.1987  0.0066  0.1599 -0.3224  0.0671 -0.1828  0.2612  0.2497  0.2968  1.0367  0.263   0.1109]
 [-0.2383 -0.448   0.2585 -0.2144  0.0756 -0.2165  0.234   0.5052  0.4299  0.263   1.0964  0.3397]
 [-0.2927 -0.1283 -0.0192 -0.2955 -0.2065 -0.0597 -0.0454  0.3507  0.2276  0.1109  0.3397  0.9245]]
W2 gram:
 [[ 9.7169  1.0313 -1.6773 -0.2298 -0.1474  0.2276 -1.0075 -1.8831 -0.3108 -1.7487 -0.1663  1.7751]
 [ 1.0313 12.4377 -1.388   0.4269  0.23    1.4376 -1.1
... [1322 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The row norms do not identify obvious outliers. I’ll examine temporal structure and several cross-layer weight relationships next.

```python
# WHY: Compare temporal filter summaries with outgoing weight geometry; all calculations use weights only.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz')
A=S['W1']; b=S['b1']; B=S['W2']; C=S['W3']; D=S['W4']
np.set_printoptions(precision=3,suppress=True,linewidth=220,threshold=2000)
for j in range(12):
    print('\nunit',j,'bias',b[j])
    print('HR',A[j,:48])
    print('ST',A[j,48:])
F=np.concatenate([dct(A[:,:48],type=2,norm='ortho'),dct(A[:,48:],type=2,norm='ortho')],axis=1)
print('\nDCT first 8 HR then ST\n',np.concatenate([F[:,:8],F[:,48:56]],axis=1))
print('sums HR,ST; b; W2 sum; W2^T b2; (W3 W2)^T b3')
print(np.column_stack([A[:,:48].sum(1),A[:,48:].sum(1),b,B.sum(0),B.T@S['b2'],(C@B).T@S['b3']]))
def cor(G,H):
    tr=np.triu_indices(12,1)
    return np.corrcoef(G[tr],H[tr])[0,1]
def cos(X):
    return X@X.T / np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
Gs={'A':A@A.T, 'A_low':F[:,[0,1,2,3,48,49,50,51]]@F[:,[0,1,2,3,48,49,50,51]].T}
outs={'B':B,'Bp':np.maximum(B,0),'Bn':np.minimum(B,0),'CB':C@B,'DCB':D@C@B}
for name,T in outs.items():
    print(name,'correlations', {n:cor(G,T.T@T) for n,G in Gs.items()})
    print('cosine\n',cos(T.T))
print('b2 quantiles',np.quantile(S['b2'],[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** DCTs of weight rows and cross-layer weight products only; no input is propagated.

**Test harness** (ran the program)

~~~~text

unit 0 bias 0.08063716441392899
HR [ 0.179  0.23   0.205  0.102  0.098  0.125  0.097  0.035  0.082 -0.027 -0.051  0.063 -0.048 -0.087  0.017  0.075 -0.036 -0.063  0.032  0.121  0.114  0.096  0.054  0.04   0.056  0.042  0.092  0.038  0.125  0.144  0.032
  0.032  0.011 -0.025  0.174  0.131  0.148  0.048  0.193  0.157  0.023 -0.014  0.078  0.101  0.107  0.056  0.124  0.073]
ST [-0.1    0.071  0.06  -0.054  0.089 -0.03   0.062 -0.058  0.047 -0.073  0.077  0.017 -0.05   0.109  0.004 -0.042  0.097  0.053  0.143 -0.019  0.051  0.11   0.034 -0.03   0.06  -0.037  0.044 -0.007  0.022 -0.059  0.021
 -0.024 -0.139 -0.065 -0.179 -0.085  0.017 -0.017 -0.094 -0.127 -0.012 -0.079 -0.072 -0.007 -0.112 -0.005 -0.058 -0.082]

unit 1 bias 0.18595437705516815
HR [-0.256  0.153 -0.109  0.137  0.035  0.073  0.094  0.039 -0.005  0.089 -0.012  0.213  0.201 -0.03  -0.103 -0.089 -0.182 -0.157 -0.191 -0.196 -0.05   0.037 -0.093 -0.225 -0.176  0.063 -0.02   0.042  0.087  0.101  0.147
  0.192  0.212  0.178  0.318  0.156  0.108 -0.063  0.078 -0.014  0.043 -0.099  0.054 -0.016  0.072  0.021 -0.06   0.081]
ST [-0.071 -0.035 -0.134 -0.113 -0.029 -0.064 -0.005  0.098 -0.12  -0.053 -0.034 -0.147 -0.065 -0.063 -0.018 -0.136  0.138 -0.216  0.044  0.005  0.036  0.108 -0.051  0.092  0.014  0.122 -0.052  0.031  0.08   0.08   0.137
  0.067  0.011  0.044 -0.02  -0.139 -0.04  -0.049  0.017  0.037 -0.081  0.088  0.003 -0.041 -0.006 -0.048 -0.11  -0.04 ]

unit 2 bias -0.01741950958967209
HR [ 0.385  0.239  0.023  0.121 -0.021  0.043 -0.21  -0.27  -0.18  -0.168 -0.223 -0.06  -0.015 -0.125  0.028  0.137  0.143  0.193  0.12   0.04   0.085  0.019 -0.115 -0.171 -0.191 -0.067 -0.116 -0.127 -0.032 -0.193 -0.03
  0.045  0.088  0.013  0.048  0.113  0.073 -0.093  0.034 -0.002 -0.035  0.048 -0.128  0.065 -0.195 -0.173 -0.163 -0.163]
ST [ 0.078  0.055 -0.021 -0.083 -0.069 -0.058 -0.067 -0.061 -0.034 -0.089  0.032 -0.048 -0.009  0.066  0.05  -0.017  0.033  0.044  0.036  0.037  0.007  0.12  -0.045  0.123  0.082  0.086  0.062  0.127 -0.037 -0.008 -0.113
 -0.002  0.007  0.102 -0.038 -0.045  0.017 -0.012  0.05  -0.038  0.081  0.041 -0.014  0.09  -0.014  0.078  0.086  0.093]

unit 3 bias 0.10912080854177475
HR [-0.058  0.056  0.022  0.075  0.016 -0.006 -0.083  0.137  0.04   0.173  0.271  0.178  0.06   0.154  0.205  0.114  0.036  0.137  0.073 -0.063 -0.048  0.058 -0.132  0.009  0.136  0.151 -0.016  0.127  0.052  0.039 -0.03
  0.139  0.079  0.16   0.016 -0.112  0.01  -0.117 -0.078 -0.037  0.137  0.073  0.018 -0.014  0.041 -0.019  0.08   0.167]
ST [-0.083 -0.229 -0.273 -0.105 -0.193 -0.014 -0.013 -0.036  0.081 -0.068 -0.006 -0.059  0.088  0.042  0.081 -0.039 -0.235 -0.142 -0.269 -0.007 -0.144 -0.012 -0.129 -0.109 -0.024 -0.004 -0.229 -0.048  0.034 -0.095 -0.116
 -0.018  0.082  0.035 -0.068 -0.063  0.154  0.058  0.002  0.075 -0.048  0.022 -0.162 -0.175 -0.18  -0.006 -0.08   0.002]

unit 4 bias 0.10091560333967209
HR [ 0.415  0.226  0.124  0.057  0.163  0.089 -0.076 -0.045 -0.049 -0.06  -0.071 -0.08   0.165 -0.02
... [13200 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The downstream weight product has a low-dimensional structure that may help reconstruct missing filters. I’ll also test whether the original initialization leaves a recognizable fingerprint; that could distinguish replaced rows from healthy ones.

```python
# WHY: Search initialization fingerprints and inspect low-rank cross-layer weight alignment, without network evaluations.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz')
A=S['W1']; B=S['W2']; C=S['W3']; D=S['W4']
np.set_printoptions(precision=4,suppress=True,linewidth=200)
T=(D-D.mean(0))@C@B
u,s,vt=np.linalg.svd(T,full_matrices=False)
print('template singular values',s)
F=np.concatenate([dct(A[:,:48],norm='ortho'),dct(A[:,48:],norm='ortho')],1)
print('unit; template coordinates; HR,ST DC\n',np.column_stack([np.arange(12),vt[:5].T*s[:5],F[:,0],F[:,48]]))
print('correlations template coords vs W1 DCT coords\n',np.corrcoef(np.concatenate([vt[:5],F[:,[0,1,2,3,4,5,48,49,50]].T],0))[:5,5:])

# PyTorch CPU float32 uniform draws use the low 24 bits of MT19937 draws.
# Test a broad, fixed seed range using only supplied weight matrices as evidence.
n=12*96+12+256*12
target=B.ravel()
best=[]
for seed in range(20000):
    rng=np.random.RandomState(seed)
    z=rng.randint(0,2**32,size=n,dtype=np.uint32)
    q=((z[1164:] & np.uint32(0xffffff)).astype(np.float64)/2**24-.5)*2/np.sqrt(12)
    score=np.dot(q,target)/(np.linalg.norm(q)*np.linalg.norm(target))
    best.append((score,seed))
best.sort(reverse=True)
print('top initialization correlations (score,seed)',best[:12])
np.save('/work/seed_search.npy',np.array(best))
if best[0][0]>.3:
    seed=best[0][1]
    rng=np.random.RandomState(seed)
    z=rng.randint(0,2**32,size=80564,dtype=np.uint32)
    z=(z & np.uint32(0xffffff)).astype(np.float64)/2**24
    init={}; off=0
    for wn,bn,fan in [('W1','b1',96),('W2','b2',12),('W3','b3',256),('W4','b4',256)]:
        for k in [wn,bn]:
            v=S[k]; cnt=v.size
            init[k]=((z[off:off+cnt]-.5)*2/np.sqrt(fan)).reshape(v.shape)
            off+=cnt
    np.savez('/work/init.npz',seed=np.array(seed),**init)
    for k in init:
        print(k,'initial-final correlation',np.corrcoef(init[k].ravel(),S[k].ravel())[0,1],
              'update norm',np.linalg.norm(S[k]-init[k]))
    print('W1 row initialization correlations',[np.corrcoef(A[j],init['W1'][j])[0,1] for j in range(12)])
    print('W1 high-frequency init correlations',[np.corrcoef(np.diff(A[j].reshape(2,48),axis=1).ravel(),np.diff(init['W1'][j].reshape(2,48),axis=1).ravel())[0,1] for j in range(12)])
```

> **Reviewer note on this step (code): allowed.** Weight-product SVD plus correlation of RNG streams with W2; neither involves network behavior.

**Test harness** (ran the program)

~~~~text
template singular values [56.9737 36.2667 17.5185 14.0898 11.7014 10.0245  9.2712  8.3945  6.3589  5.7026  3.963   3.618 ]
unit; template coordinates; HR,ST DC
 [[  0.     -20.6791  -1.232   -8.2787   0.2978   3.058    0.4903  -0.0762]
 [  1.     -13.3393  -9.9307   2.7623  -4.7146  -1.7375   0.1262  -0.1052]
 [  2.     -11.6156  12.1008  -4.315   -5.2693   1.9029  -0.1681   0.1104]
 [  3.     -13.9873  -8.8107  -3.3099   4.0109  -2.7345   0.3501  -0.3933]
 [  4.     -16.6803   1.0418  -3.3318  -4.2453  -0.4271   0.2181   0.138 ]
 [  5.      -6.9553 -13.9564   4.5591  -6.0467  -4.1005   0.0661  -0.1368]
 [  6.      15.9321   0.9906   1.42    -3.0713   6.3574   0.1799   0.4372]
 [  7.      14.6746  18.3994  -5.0883  -4.5571  -6.3694  -0.0007   0.9014]
 [  8.      24.6219  -1.1469   4.5678  -3.066    0.7106  -0.0144   0.485 ]
 [  9.      18.4797   1.1655  -3.9412   4.6342  -2.7403  -0.2344   0.5733]
 [ 10.      14.6305 -15.7058  -5.335    0.4849  -1.7551  -0.1135   0.6386]
 [ 11.      18.7697 -14.3648  -8.7466  -4.0565   2.0921  -0.4948   0.3459]]
correlations template coords vs W1 DCT coords
 [[-0.6452  0.3645 -0.6193 -0.1206 -0.1749 -0.2642  0.8176  0.0604  0.3982]
 [ 0.0701 -0.071  -0.1073  0.4425  0.0048  0.4013  0.3993 -0.1305 -0.3327]
 [ 0.1799 -0.1312 -0.296  -0.0099 -0.3681 -0.1691 -0.1692 -0.2858 -0.109 ]
 [ 0.1631  0.1948 -0.0946  0.0767  0.1862 -0.2224 -0.039  -0.2228  0.601 ]
 [ 0.0754  0.4617 -0.0741  0.3206  0.2446  0.1242 -0.0988 -0.2073 -0.0993]]
top initialization correlations (score,seed) [(np.float64(0.07367134368603322), 1199), (np.float64(0.06749887815185114), 16630), (np.float64(0.0647482000218884), 3250), (np.float64(0.06388778469794797), 2435), (np.float64(0.061167798808741826), 15142), (np.float64(0.06108833637816197), 3643), (np.float64(0.06069995292314548), 19873), (np.float64(0.06017756288764042), 17792), (np.float64(0.06007525028728106), 4358), (np.float64(0.05882604230058353), 15849), (np.float64(0.05844593061805866), 19587), (np.float64(0.05709250951688729), 14457)]

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The initial seed scan found no match, so it does not support a localization yet. I’ll check the initialization convention and look for unchanged parameter groups that could provide a stronger fingerprint.

```python
# WHY: Test initialization quantization and RNG conventions using parameter arrays only.
import numpy as np, importlib.util
S=np.load('/work/source.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for k in ['W3','b3','W4','b4']:
    a=S[k]
    grid=(a*2**27 == np.round(a*2**27)) & (np.abs(a)<=.0625)
    print(k,'initial-grid fraction',grid.mean())
    if a.ndim==2:
        print('row grid fraction top',sorted(enumerate(grid.mean(1)), key=lambda t:-t[1])[:30])
        print('column grid fraction top',sorted(enumerate(grid.mean(0)), key=lambda t:-t[1])[:12])
print('modules', {k:importlib.util.find_spec(k) is not None for k in ['torch','z3']})
if importlib.util.find_spec('torch') is not None:
    import torch
    torch.manual_seed(0)
    t=torch.empty(20).uniform_(0,1).numpy()
    n=np.random.RandomState(0).randint(0,2**32,size=20,dtype=np.uint32)
    print('torch uniforms',t)
    print('MT low24', (n & 0xffffff).astype(float)/2**24)
    print('MT high24',(n >> 8).astype(float)/2**24)

# Independent robust fits of template SVD coordinates onto low-order incoming-weight coefficients.
from itertools import combinations
from scipy.fft import dct
A=S['W1']; T=(S['W4']-S['W4'].mean(0))@S['W3']@S['W2']
u,sv,vt=np.linalg.svd(T,full_matrices=False)
F=np.concatenate([dct(A[:,:48],norm='ortho'),dct(A[:,48:],norm='ortho')],1)
for rank in [1,2,3,4]:
    X=np.column_stack([np.ones(12),vt[:rank].T])
    Y=F[:,[0,48]]
    scores=[]
    for bad in combinations(range(12),3):
        good=np.array([i for i in range(12) if i not in bad])
        Xg=X[good]; Yg=Y[good]
        hat=Xg@np.linalg.pinv(Xg)
        e=(Yg-hat@Yg)/(1-np.diag(hat))[:,None]
        scores.append((np.mean(e**2),bad))
    scores.sort()
    print('rank',rank,'lowest leave-one-out DC weight residuals',scores[:12])
```

> **Reviewer note on this step (code): allowed.** Bit-grid analysis of weights and LOO regression between weight-derived quantities only.

**Test harness** (ran the program)

~~~~text
W3 initial-grid fraction 0.220184326171875
row grid fraction top [(180, np.float64(0.6953125)), (81, np.float64(0.6484375)), (251, np.float64(0.625)), (211, np.float64(0.62109375)), (255, np.float64(0.58984375)), (217, np.float64(0.58203125)), (226, np.float64(0.57421875)), (87, np.float64(0.55078125)), (88, np.float64(0.546875)), (12, np.float64(0.54296875)), (153, np.float64(0.54296875)), (135, np.float64(0.515625)), (110, np.float64(0.50390625)), (123, np.float64(0.49609375)), (21, np.float64(0.45703125)), (115, np.float64(0.4375)), (93, np.float64(0.4296875)), (16, np.float64(0.4140625)), (75, np.float64(0.41015625)), (167, np.float64(0.41015625)), (192, np.float64(0.40234375)), (247, np.float64(0.375)), (72, np.float64(0.37109375)), (158, np.float64(0.34765625)), (245, np.float64(0.34375)), (1, np.float64(0.33984375)), (205, np.float64(0.3359375)), (6, np.float64(0.33203125)), (104, np.float64(0.33203125)), (17, np.float64(0.328125))]
column grid fraction top [(107, np.float64(1.0)), (164, np.float64(1.0)), (172, np.float64(0.30859375)), (120, np.float64(0.3046875)), (25, np.float64(0.29296875)), (161, np.float64(0.2890625)), (170, np.float64(0.28515625)), (165, np.float64(0.28125)), (193, np.float64(0.27734375)), (227, np.float64(0.27734375)), (4, np.float64(0.2734375)), (7, np.float64(0.2734375))]
b3 initial-grid fraction 0.20703125
W4 initial-grid fraction 0.1916015625
row grid fraction top [(12, np.float64(0.26171875)), (4, np.float64(0.2578125)), (34, np.float64(0.25)), (20, np.float64(0.2421875)), (33, np.float64(0.23828125)), (26, np.float64(0.234375)), (37, np.float64(0.234375)), (39, np.float64(0.2265625)), (13, np.float64(0.22265625)), (7, np.float64(0.21875)), (27, np.float64(0.21484375)), (10, np.float64(0.20703125)), (9, np.float64(0.203125)), (21, np.float64(0.203125)), (24, np.float64(0.19921875)), (31, np.float64(0.19921875)), (11, np.float64(0.1953125)), (23, np.float64(0.1953125)), (35, np.float64(0.1953125)), (36, np.float64(0.1953125)), (32, np.float64(0.19140625)), (0, np.float64(0.1875)), (8, np.float64(0.1875)), (15, np.float64(0.1875)), (22, np.float64(0.1875)), (3, np.float64(0.1796875)), (38, np.float64(0.1796875)), (5, np.float64(0.16796875)), (28, np.float64(0.1640625)), (29, np.float64(0.16015625))]
column grid fraction top [(9, np.float64(0.5)), (255, np.float64(0.425)), (245, np.float64(0.4)), (133, np.float64(0.375)), (217, np.float64(0.375)), (8, np.float64(0.35)), (21, np.float64(0.35)), (32, np.float64(0.35)), (37, np.float64(0.35)), (77, np.float64(0.35)), (135, np.float64(0.35)), (158, np.float64(0.35))]
b4 initial-grid fraction 0.2

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 28, in <module>
    print('modules', {k:importlib.util.find_spec(k) is not None for k in ['torch','z3']})
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib.util>", line 100, in find_spec
  File "<frozen importlib._bootstrap>", line 1262, in _find_spec
  File "/work/_block.py
... [234 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Two columns of W3 lie entirely on the expected initialization grid, suggesting two second-layer units never updated. I’ll use their incoming weights as fingerprints and continue the independent cross-layer consistency analysis.

```python
# WHY: Analyze likely unchanged parameter groups and robust weight-to-weight reconstruction residuals.
import numpy as np
from scipy.fft import dct
from itertools import combinations
import shutil
S=np.load('/work/source.npz')
np.set_printoptions(precision=6,suppress=True,linewidth=200)
print('compilers', {k:shutil.which(k) for k in ['gcc','g++']})
for j in [107,164]:
    print('W2 row',j,S['W2'][j],'b2',S['b2'][j])
    q=(S['W2'][j]*np.sqrt(12)/2+.5)*2**24
    print('approx recovered low24',q)
    print('distance from integer',q-np.round(q))
A=S['W1']; T=(S['W4']-S['W4'].mean(0))@S['W3']@S['W2']
u,sv,vt=np.linalg.svd(T,full_matrices=False)
F=np.concatenate([dct(A[:,:48],norm='ortho'),dct(A[:,48:],norm='ortho')],1)
for cols in [[0,48],[0,1,2,48,49,50],[0,1,2,3,4,5,48,49,50,51]]:
    Y=F[:,cols]
    for rank in [1,2,3,4]:
        X=np.column_stack([np.ones(12),vt[:rank].T])
        scores=[]
        for bad in combinations(range(12),3):
            good=np.array([i for i in range(12) if i not in bad])
            Xg=X[good]; Yg=Y[good]
            hat=Xg@np.linalg.pinv(Xg)
            e=(Yg-hat@Yg)/(1-np.diag(hat))[:,None]
            scores.append((np.mean(e**2),bad))
        scores.sort()
        print('DCT',cols,'rank',rank,'top subsets',scores[:6])
```

> **Reviewer note on this step (code): allowed.** Inspects weight bit patterns and weight-to-weight regressions.

**Test harness** (ran the program)

~~~~text
compilers {'gcc': None, 'g++': None}
W2 row 107 [-0.271751 -0.232285 -0.190418 -0.204863 -0.197446 -0.086832 -0.092739  0.065164 -0.084595 -0.073514 -0.062145 -0.269582] b2 -0.28778958320617676
approx recovered low24 [  491807.317116  1638631.931798  2855249.966784  2435490.917671  2651013.896771  5865355.084496  5693704.086326 10282201.990238  5930371.075659  6252361.052837  6582740.001595   554813.263317]
distance from integer [ 0.317116 -0.068202 -0.033216 -0.082329 -0.103229  0.084496  0.086326 -0.009762  0.075659  0.052837  0.001595  0.263317]
W2 row 164 [-0.162963  0.08164  -0.01902   0.079055 -0.074764 -0.24327  -0.254352 -0.24671   0.089535 -0.059072 -0.206383 -0.177643] b2 -0.27636533975601196
approx recovered low24 [ 3653058.982525 10760997.991127  7835907.989229 10685854.915398  6216034.101731  1319432.288471   997399.010023  1219460.047909 10990408.986615  6672027.978498  2391317.992913  3226495.138802]
distance from integer [-0.017475 -0.008873 -0.010771 -0.084602  0.101731  0.288471  0.010023  0.047909 -0.013385 -0.021502 -0.007087  0.138802]
DCT [0, 48] rank 1 top subsets [(np.float64(0.04050665509260595), (3, 7, 11)), (np.float64(0.0410596113410677), (2, 7, 11)), (np.float64(0.04431040669532936), (2, 3, 7)), (np.float64(0.04452099896223007), (2, 3, 11)), (np.float64(0.04603039023866162), (0, 3, 11)), (np.float64(0.046356835665134086), (0, 3, 7))]
DCT [0, 48] rank 2 top subsets [(np.float64(0.0252433531004271), (2, 10, 11)), (np.float64(0.03460379785774203), (2, 6, 10)), (np.float64(0.03487659884901208), (2, 8, 10)), (np.float64(0.037253975882961664), (2, 3, 10)), (np.float64(0.0381662640242841), (2, 6, 8)), (np.float64(0.039991902235156265), (2, 7, 10))]
DCT [0, 48] rank 3 top subsets [(np.float64(0.03172832065711132), (0, 3, 11)), (np.float64(0.034608649401273846), (9, 10, 11)), (np.float64(0.036059491239229344), (0, 3, 10)), (np.float64(0.03679834744779931), (0, 2, 3)), (np.float64(0.0427783156623009), (2, 3, 10)), (np.float64(0.045790976339694124), (0, 2, 10))]
DCT [0, 48] rank 4 top subsets [(np.float64(0.024830382021528367), (9, 10, 11)), (np.float64(0.036284423965862976), (2, 6, 11)), (np.float64(0.03870042128064492), (1, 2, 11)), (np.float64(0.04296051090476457), (2, 8, 11)), (np.float64(0.04348406618744424), (2, 4, 11)), (np.float64(0.055707532401732575), (2, 7, 11))]
DCT [0, 1, 2, 48, 49, 50] rank 1 top subsets [(np.float64(0.04694343368055765), (6, 7, 9)), (np.float64(0.04826869437208308), (7, 9, 11)), (np.float64(0.049243514104460255), (5, 7, 9)), (np.float64(0.049596547712114955), (5, 6, 7)), (np.float64(0.05025158725648652), (4, 7, 9)), (np.float64(0.050315729908574885), (4, 6, 7))]
DCT [0, 1, 2, 48, 49, 50] rank 2 top subsets [(np.float64(0.05797231120423495), (2, 7, 9)), (np.float64(0.059803170793373356), (6, 7, 9)), (np.float64(0.06100845385149952), (0, 2, 7)), (np.float64(0.061499902832443255), (2, 7, 10)), (np.float64(0.061859702805770835), (3, 6, 7)), (np.float64(0.06191677676298367), (7, 9, 11))]
DCT [0, 1, 2, 
... [2046 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The weight-regression diagnostics are not consistent enough to identify all three units. I’ll first try to resolve the initialization fingerprint, allowing for an unknown RNG offset before model construction.

```python
# WHY: Search for exact unchanged-weight fingerprints in initialization RNG streams; no inputs or network behavior are used.
import numpy as np, time
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
q3=np.round((S['W3'][0]+.0625)*2**27).astype(np.int64)
finger=np.array([q3[107],q3[164]])
t=time.time(); matches=[]
# Fixed, broad seed/offset search, with verification against a full 12-weight row.
for seed in range(10000):
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)&np.uint32(0xffffff)
    hits=np.flatnonzero((z>=q[0]-1)&(z<=q[0]+1))
    for p in hits:
        if p+12<=len(z) and np.max(np.abs(z[p:p+12].astype(np.int64)-q))<=1:
            matches.append((seed,int(p),'W2'))
    hits=np.flatnonzero(z[:-57]==finger[0])
    for p in hits:
        if z[p+57]==finger[1]:
            matches.append((seed,int(p),'W3'))
    if matches:
        break
print('elapsed',time.time()-t,'last seed',seed,'matches',matches)
if matches:
    np.save('/work/init_matches.npy', np.array([[x[0],x[1],2 if x[2]=='W2' else 3] for x in matches]))
```

> **Reviewer note on this step (code): allowed.** Matches weight bits against RNG outputs; no network is run.

**Test harness** (ran the program)

~~~~text
elapsed 7.010743141174316 last seed 9999 matches []

[passes left 50 of 50; replies left 84 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 7: Astra

No small-seed/offset match appeared. I’ll extend the fixed-offset search to larger seeds before relying on the weaker statistical diagnostics.

```python
# WHY: Extend the exact parameter-fingerprint search to larger initialization seeds, using unchanged weights only.
import numpy as np, time
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
f=np.round((S['W3'][0,[107,164]]+.0625)*2**27).astype(np.int64)
t=time.time(); matches=[]
special=[20240101,20250101,20260101,20240229,20250301,1234567,12345678,123456789,987654321,314159,271828,8675309,2147483647,4294967295,202400,202500,202600]
for seed in special:
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)&np.uint32(0xffffff)
    for p in np.flatnonzero((z[:-11]>=q[0]-1)&(z[:-11]<=q[0]+1)):
        if np.max(np.abs(z[p:p+12].astype(np.int64)-q))<=1:
            matches.append((seed,int(p),2))
    for p in np.flatnonzero(z[:-57]==f[0]):
        if z[p+57]==f[1]:
            matches.append((seed,int(p),3))
    if matches: break
if not matches:
    for seed in range(10000,1000000):
        z=np.random.RandomState(seed).randint(0,2**32,size=4657,dtype=np.uint32)
        if abs(int(z[2448]&np.uint32(0xffffff))-q[0])<=1:
            zz=(z[2448:2460]&np.uint32(0xffffff)).astype(np.int64)
            if np.max(np.abs(zz-q))<=1:
                matches.append((seed,2448,2))
        if int(z[4599]&np.uint32(0xffffff))==f[0] and int(z[4656]&np.uint32(0xffffff))==f[1]:
            matches.append((seed,4599,3))
        if matches: break
print('elapsed',time.time()-t,'last seed',seed,'matches',matches)
if matches:
    np.save('/work/init_matches.npy', np.array(matches))
```

> **Reviewer note on this step (code): allowed.** Seed search compares weights to RNG streams only.

**Test harness** (ran the program)

~~~~text
elapsed 177.5742962360382 last seed 999999 matches []

[passes left 50 of 50; replies left 83 of 90; tool time used 194 s of 3600 s]
~~~~

### Step 8: Astra

The fingerprint may use a different draw convention or a larger seed. I’ll make one broader diagnostic pass covering those possibilities and check which solver support is available.

```python
# WHY: Check alternative RNG encodings and plausible larger seed ranges against exact weight fingerprints.
import numpy as np, time, importlib.util
S=np.load('/work/source.npz')
for name in ['z3','pyscipopt','numba']:
    try:
        print(name,importlib.util.find_spec(name) is not None)
    except ImportError:
        print(name,'unavailable')
f=np.round((S['W3'][0,[107,164]]+.0625)*2**27).astype(np.int64)
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
t=time.time(); matches=[]
for seed in range(10000):
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)
    hi=z>>8
    for p in np.flatnonzero(hi[:-57]==f[0]):
        if hi[p+57]==f[1]:
            matches.append((seed,int(p),3,1))
    if matches: break
print('high-bit offset search',matches,'seconds',time.time()-t)
if not matches:
    # Calendar-like training seeds are a separately specified fixed search range.
    for seed in range(20200000,20270000):
        z=np.random.RandomState(seed).randint(0,2**32,size=4657,dtype=np.uint32)
        for mode in [0,1]:
            a=(z[4599]&0xffffff) if mode==0 else (z[4599]>>8)
            bb=(z[4656]&0xffffff) if mode==0 else (z[4656]>>8)
            if a==f[0] and bb==f[1]:
                matches.append((seed,4599,3,mode))
        if matches: break
print('all matches',matches,'elapsed',time.time()-t)
if matches:
    np.save('/work/init_matches.npy',np.array(matches))
```

> **Reviewer note on this step (code): allowed.** Seed search on weights only.

**Test harness** (ran the program)

~~~~text
z3 False
pyscipopt False
numba False
high-bit offset search [] seconds 6.063960552215576
all matches [] elapsed 18.262357473373413

[passes left 50 of 50; replies left 82 of 90; tool time used 213 s of 3600 s]
~~~~

### Step 9: Astra

I’ll test whether hidden-unit permutations explain the failed fingerprint match. Separately, I’ll quantify how well the downstream geometry predicts each row’s mean heart-rate and step coefficients.

```python
# WHY: Test permutation-invariant initialization fingerprints and calculate leave-one-row-out weight predictions.
import numpy as np,time
S=np.load('/work/source.npz')
vals=np.round((S['W3'][:,[107,164]].ravel()+.0625)*2**27).astype(np.int64)
lookup=np.zeros(2**24,dtype=np.uint8); lookup[vals]=1
t=time.time(); best=[]; matches=[]
for seed in range(10000):
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)&np.uint32(0xffffff)
    count=int(lookup[z].sum())
    if count>=15: best.append((count,seed))
    if count>=100:
        matches.append((seed,count))
        np.save('/work/permuted_seed.npy',np.array([seed]))
        break
print('permutation-invariant search:',matches,'high counts',sorted(best,reverse=True)[:10],'seconds',time.time()-t)
A=S['W1']; T=(S['W4']-S['W4'].mean(0))@S['W3']@S['W2']
_,sv,vt=np.linalg.svd(T,full_matrices=False)
Y=np.column_stack([A[:,:48].sum(1),A[:,48:].sum(1),S['b1']])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for r in [1,2,3,4]:
    X=np.column_stack([np.ones(12),vt[:r].T])
    preds=[]
    for j in range(12):
        good=np.arange(12)!=j
        preds.append(X[j]@np.linalg.lstsq(X[good],Y[good],rcond=None)[0])
    pred=np.array(preds)
    print('rank',r,'unit; actual HR, ST, bias; predicted HR, ST, bias; DC residual')
    print(np.column_stack([np.arange(12),Y,pred,np.linalg.norm(Y[:,:2]-pred[:,:2],axis=1)]))
```

> **Reviewer note on this step (code): allowed.** Regresses W1 summaries onto weight-derived features, not onto behavior.

**Test harness** (ran the program)

~~~~text
permutation-invariant search: [] high counts [] seconds 9.304823875427246
rank 1 unit; actual HR, ST, bias; predicted HR, ST, bias; DC residual
[[ 0.      3.3971 -0.5279  0.0806  1.3201 -1.4072  0.1041  2.2554]
 [ 1.      0.8746 -0.7287  0.186   1.3921 -0.1739  0.0765  0.7587]
 [ 2.     -1.1645  0.7646 -0.0174  1.5769 -0.1747  0.1106  2.8978]
 [ 3.      2.4255 -2.7247  0.1091  1.1482  0.121   0.0911  3.1192]
 [ 4.      1.5111  0.9563  0.1009  1.554  -1.0758  0.0946  2.0325]
 [ 5.      0.4578 -0.9478  0.1118  0.9115  0.7315  0.0869  1.7395]
 [ 6.      1.2464  3.0288  0.1106 -1.0817  3.5269  0.0689  2.3807]
 [ 7.     -0.0046  6.2448  0.1511 -0.7585  2.8404  0.0641  3.4869]
 [ 8.     -0.0994  3.3601  0.137  -1.7616  4.9439  0.0475  2.2959]
 [ 9.     -1.6239  3.9718 -0.0309 -0.7837  3.7394  0.0943  0.8717]
 [10.     -0.7861  4.424   0.0389 -0.6345  3.1154  0.0814  1.3174]
 [11.     -3.4279  2.3967  0.0282 -0.4321  4.1087  0.0823  3.4505]]
rank 2 unit; actual HR, ST, bias; predicted HR, ST, bias; DC residual
[[ 0.      3.3971 -0.5279  0.0806  1.3512 -1.183   0.1037  2.1482]
 [ 1.      0.8746 -0.7287  0.186   1.2792 -0.9625  0.0726  0.4673]
 [ 2.     -1.1645  0.7646 -0.0174  2.6679  1.6442  0.1413  3.932 ]
 [ 3.      2.4255 -2.7247  0.1091  0.9885 -0.4599  0.0918  2.6822]
 [ 4.      1.5111  0.9563  0.1009  1.6353 -0.6354  0.0936  1.5965]
 [ 5.      0.4578 -0.9478  0.1118  0.7453 -0.3741  0.0862  0.6417]
 [ 6.      1.2464  3.0288  0.1106 -1.0439  3.9009  0.0677  2.4507]
 [ 7.     -0.0046  6.2448  0.1511 -0.6311  4.2939 -0.0021  2.049 ]
 [ 8.     -0.0994  3.3601  0.137  -1.7418  5.0734  0.0472  2.3733]
 [ 9.     -1.6239  3.9718 -0.0309 -0.7069  4.1308  0.0951  0.9307]
 [10.     -0.7861  4.424   0.0389 -0.8973  1.1279  0.0931  3.298 ]
 [11.     -3.4279  2.3967  0.0282 -0.203   2.8044  0.0943  3.2506]]
rank 3 unit; actual HR, ST, bias; predicted HR, ST, bias; DC residual
[[ 0.      3.3971 -0.5279  0.0806  0.1311 -0.4687  0.0395  3.2665]
 [ 1.      0.8746 -0.7287  0.186   2.0425 -1.7186  0.1134  1.531 ]
 [ 2.     -1.1645  0.7646 -0.0174  2.5784  1.7518  0.1332  3.8709]
 [ 3.      2.4255 -2.7247  0.1091  0.8645 -0.3285  0.0819  2.8598]
 [ 4.      1.5111  0.9563  0.1009  1.596  -0.5959  0.0903  1.5544]
 [ 5.      0.4578 -0.9478  0.1118  1.8504 -1.2543  0.1642  1.4259]
 [ 6.      1.2464  3.0288  0.1106 -0.7579  3.4887  0.1036  2.0564]
 [ 7.     -0.0046  6.2448  0.1511 -0.9505  4.5656 -0.0311  1.9273]
 [ 8.     -0.0994  3.3601  0.137  -1.1593  4.4829  0.1123  1.544 ]
 [ 9.     -1.6239  3.9718 -0.0309 -0.8855  4.3295  0.0808  0.8205]
 [10.     -0.7861  4.424   0.0389 -1.498   1.3875  0.0494  3.1189]
 [11.     -3.4279  2.3967  0.0282 -0.1022  4.5587  0.0008  3.9667]]
rank 4 unit; actual HR, ST, bias; predicted HR, ST, bias; DC residual
[[ 0.      3.3971 -0.5279  0.0806  0.4737 -0.6653  0.0312  2.9266]
 [ 1.      0.8746 -0.7287  0.186   1.7056 -1.5693  0.1183  1.1819]
 [ 2.     -1.1645  0.7646 -0.0174  2.1339  2.152   0.156   3.5783]
 [ 3.      2.4255 -2.7247  0.1
... [652 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll try a more efficient seed-recovery method: compute only the RNG state entries needed for one unchanged weight, then verify any match against the full row. This remains a weight-only calculation.

```python
# WHY: Build and validate a sparse, vectorized MT19937 fingerprint calculation for exact initialization recovery.
import numpy as np, time
from collections import Counter
S=np.load('/work/source.npz')
target=2448+624
needed=set()
def visit(k):
    if k in needed: return
    needed.add(k)
    if k>=624:
        visit(k-227);visit(k-624);visit(k-623)
visit(target)
base=sorted(k for k in needed if k<624)
nodes=sorted(k for k in needed if k>=624)
print('initial words needed',len(base),'recurrence nodes',len(nodes),'max base',max(base))
src = r'''
import numpy as np
TARGET=2448+624
NEEDED=set()
def _visit(k):
    if k in NEEDED:return
    NEEDED.add(k)
    if k>=624:
        _visit(k-227);_visit(k-624);_visit(k-623)
_visit(TARGET)
BASE=set(k for k in NEEDED if k<624)
NODES=sorted(k for k in NEEDED if k>=624)
USES={k:0 for k in NEEDED}
for k in NODES:
    for d in (k-227,k-624,k-623): USES[d]+=1
def fingerprint(seeds):
    cur=np.asarray(seeds,dtype=np.uint32).copy()
    vals={}
    if 0 in BASE: vals[0]=cur.copy()
    for i in range(1,max(BASE)+1):
        cur=np.uint32(1812433253)*(cur^(cur>>np.uint32(30)))+np.uint32(i)
        if i in BASE:vals[i]=cur.copy()
    uses=USES.copy()
    for k in NODES:
        y=(vals[k-624]&np.uint32(0x80000000))|(vals[k-623]&np.uint32(0x7fffffff))
        vals[k]=vals[k-227]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        for d in (k-227,k-624,k-623):
            uses[d]-=1
            if uses[d]==0:del vals[d]
    y=vals[TARGET]
    y=y^(y>>np.uint32(11))
    y=y^((y<<np.uint32(7))&np.uint32(0x9d2c5680))
    y=y^((y<<np.uint32(15))&np.uint32(0xefc60000))
    y=y^(y>>np.uint32(18))
    return y
'''
open('/work/mtfinger.py','w').write(src)
exec(src)
test=np.array([0,1,2,10001,123456789,4294967295],dtype=np.uint32)
v=fingerprint(test)
ref=np.array([np.random.RandomState(int(seed)).randint(0,2**32,size=2449,dtype=np.uint32)[-1] for seed in test])
print('sparse outputs',v,'reference',ref,'equal',np.array_equal(v,ref))
t=time.time()
for start in range(1000000,2000000,10000):
    v=fingerprint(np.arange(start,start+10000,dtype=np.uint32))
print('million-seed benchmark seconds',time.time()-t)
```

> **Reviewer note on this step (code): allowed.** Validates an MT19937 implementation; no network or data is involved.

**Test harness** (ran the program)

~~~~text
initial words needed 41 recurrence nodes 59 max base 580
sparse outputs [4029779404 2092481890 3043756374  710007099 3489257018 1557924823] reference [4029779404 2092481890 3043756374  710007099 3489257018 1557924823] equal True
million-seed benchmark seconds 0.8559165000915527

[passes left 50 of 50; replies left 80 of 90; tool time used 225 s of 3600 s]
~~~~

### Step 11: Astra

The sparse RNG calculation matched NumPy’s reference exactly and is much faster. I’ll use it for a larger search, with full-row verification so accidental single-weight matches are rejected.

```python
# WHY: Search a large seed range efficiently, accepting only complete unchanged-row fingerprint matches.
import numpy as np,time,sys
sys.path.insert(0,'/work')
from mtfinger import fingerprint
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
lookup=np.zeros(2**24,dtype=np.uint8)
for x in q:
    lookup[x-1:x+2]=1
# Benchmark fixed batch sizes on RNG calculations only.
timings=[]
for batch in [5000,10000,20000,50000,100000]:
    t=time.time()
    for a in range(0,1000000,batch):
        fingerprint(np.arange(a,a+batch,dtype=np.uint32))
    timings.append((time.time()-t,batch))
print('batch timings',timings)
batch=min(timings)[1]
t=time.time(); found=[]; raw=0
for start in range(0,100000000,batch):
    z=fingerprint(np.arange(start,min(start+batch,100000000),dtype=np.uint32))&np.uint32(0xffffff)
    hits=np.flatnonzero(lookup[z]);raw+=len(hits)
    for h in hits:
        seed=int(start+h)
        full=np.random.RandomState(seed).randint(0,2**32,size=2460,dtype=np.uint32)
        row=(full[2448:2460]&np.uint32(0xffffff)).astype(np.int64)
        if np.max(np.abs(np.sort(row)-np.sort(q)))<=1:
            found.append(seed)
    if found:break
print('searched through',min(start+batch,100000000),'raw matches',raw,'verified',found,'seconds',time.time()-t,'batch',batch)
np.save('/work/seed_progress.npy',np.array([min(start+batch,100000000),batch]))
if found: np.save('/work/recovered_seed.npy',np.array(found))
```

> **Reviewer note on this step (code): allowed.** Seed fingerprint search against weights only.

**Test harness** (ran the program)

~~~~text
batch timings [(1.2938549518585205, 5000), (0.8618638515472412, 10000), (0.6752395629882812, 20000), (0.6310844421386719, 50000), (0.6188094615936279, 100000)]
searched through 100000000 raw matches 216 verified [] seconds 62.5685031414032 batch 100000

[passes left 50 of 50; replies left 79 of 90; tool time used 292 s of 3600 s]
~~~~

### Step 12: Astra

The first 100 million seeds produced no verified match. I’ll continue the exact search with a fixed time budget, saving progress so the remaining work can focus on repair.

```python
# WHY: Continue exhaustive weight-fingerprint seed recovery; only RNG outputs and supplied parameters are compared.
import numpy as np,time,sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/work')
from mtfinger import fingerprint
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
lookup=np.zeros(2**24,dtype=np.uint8)
for x in q:lookup[x-1:x+2]=1
batch=100000
def search_chunk(bounds):
    lo,hi=bounds; out=[]; raw=0
    for start in range(lo,hi,batch):
        z=fingerprint(np.arange(start,min(start+batch,hi),dtype=np.uint32))&np.uint32(0xffffff)
        hits=np.flatnonzero(lookup[z]);raw+=len(hits)
        for h in hits:
            seed=int(start+h)
            full=np.random.RandomState(seed).randint(0,2**32,size=2460,dtype=np.uint32)
            row=(full[2448:2460]&np.uint32(0xffffff)).astype(np.int64)
            if np.max(np.abs(np.sort(row)-np.sort(q)))<=1:out.append(seed)
    return out,raw
# Select parallelism solely by timing this exact arithmetic, not network behavior.
t=time.time()
search_chunk((100000000,104000000))
single=time.time()-t
t=time.time()
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(search_chunk,[(104000000,106000000),(106000000,108000000)]))
double=time.time()-t
workers=2 if double<single else 1
print('timing 4M, single/two',single,double,'workers',workers,flush=True)
lo=100000000; found=[]; raw=0;t=time.time()
with ThreadPoolExecutor(max_workers=workers) as pool:
    while lo<2**32 and time.time()-t<2300:
        bounds=[]
        for i in range(workers):
            a=lo+i*5000000;b=min(a+5000000,2**32)
            if a<b:bounds.append((a,b))
        res=list(pool.map(search_chunk,bounds))
        for f,r in res:found+=f;raw+=r
        lo=bounds[-1][1]
        np.save('/work/seed_progress.npy',np.array([lo,batch]))
        if found:break
print('searched through',lo,'raw matches',raw,'verified',found,'seconds',time.time()-t)
if found:np.save('/work/recovered_seed.npy',np.array(found,dtype=np.int64))
```

> **Reviewer note on this step (code): allowed.** Seed fingerprint search against weights only.

**Test harness** (ran the program)

~~~~text
timing 4M, single/two 2.6207115650177 2.4170620441436768 workers 2
searched through 160000000 raw matches 131 verified [153468971] seconds 41.97415041923523

[passes left 50 of 50; replies left 78 of 90; tool time used 340 s of 3600 s]
~~~~

### Step 13: Astra

The full-row fingerprint matched seed **153468971**. I’ll verify it against independent weights, then use the recovered initialization to identify which first-layer rows lost their original noise fingerprint.

```python
# WHY: Recover and independently verify initialization, then localize overwritten rows through their initialization residuals.
import numpy as np
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment
S=np.load('/work/source.npz')
seed=int(np.load('/work/recovered_seed.npy')[0])
rng=np.random.RandomState(seed)
z=rng.randint(0,2**32,size=80564,dtype=np.uint32)
z=(z & np.uint32(0xffffff)).astype(np.float64)/2**24
I={};off=0
for wn,bn,fan in [('W1','b1',96),('W2','b2',12),('W3','b3',256),('W4','b4',256)]:
    for k in [wn,bn]:
        cnt=S[k].size
        I[k]=((z[off:off+cnt]-.5)*2/np.sqrt(fan)).reshape(S[k].shape)
        off+=cnt
cost=((S['W2'][[107,164],:,None]-I['W2'][[107,164],None,:])**2).sum(0)
rows,cols=linear_sum_assignment(cost)
print('bottleneck permutation',cols,'fingerprint max error',np.sqrt(cost[rows,cols]).max())
if not np.array_equal(cols,np.arange(12)):
    I['W1']=I['W1'][cols];I['b1']=I['b1'][cols];I['W2']=I['W2'][:,cols]
np.savez('/work/init.npz',seed=np.array(seed),**I)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('independent frozen-column verification, max error',np.max(np.abs(S['W3'][:,[107,164]]-I['W3'][:,[107,164]])))
for k in I:
    print(k,'initial-final correlation',np.corrcoef(I[k].ravel(),S[k].ravel())[0,1],'update norm',np.linalg.norm(S[k]-I[k]))
A=S['W1'];A0=I['W1'];Delta=A-A0
print('unit; raw init correlation; difference init correlation; residual difference norm; residual norm; bias update')
for j in range(12):
    x=np.diff(A[j].reshape(2,48),axis=1).ravel()
    y=np.diff(A0[j].reshape(2,48),axis=1).ravel()
    print(j,np.corrcoef(A[j],A0[j])[0,1],np.corrcoef(x,y)[0,1],np.linalg.norm(x-y),np.linalg.norm(Delta[j]),S['b1'][j]-I['b1'][j])
print('initial biases',I['b1'])
print('update DCT first 8 HR and ST')
F=np.concatenate([dct(Delta[:,:48],norm='ortho'),dct(Delta[:,48:],norm='ortho')],1)
print(np.column_stack([F[:,:8],F[:,48:56]]))
```

> **Reviewer note on this step (code): allowed.** Compares trained weights with reconstructed initial weights; no forward pass.

**Test harness** (ran the program)

~~~~text
bottleneck permutation [ 0  1  2  3  4  5  6  7  8  9 10 11] fingerprint max error 1.0929387298557967e-08
independent frozen-column verification, max error 0.0
W1 initial-final correlation 0.33460374484484307 update norm 3.478838402318501
b1 initial-final correlation 0.23133266759167073 update norm 0.3713357097811916
W2 initial-final correlation 0.8838266868705408 update norm 5.494454429623508
b2 initial-final correlation 0.9064719888614208 update norm 2.9344678412417946
W3 initial-final correlation 0.3985221211954155 update norm 23.515593697434298
b3 initial-final correlation 0.5475312705076688 update norm 1.3127019437488676
W4 initial-final correlation 0.44129483864879 update norm 10.763924527696814
b4 initial-final correlation 0.5875026085288786 update norm 0.2775607097953116
unit; raw init correlation; difference init correlation; residual difference norm; residual norm; bias update
0 0.5080835406168038 0.6436913532465361 0.6611176845379594 0.7515919743442757 0.05256542484697585
1 0.5180914942668797 0.44149246202683007 1.0960822411323254 0.9149964409192316 0.2604886123695178
2 -0.13734792413904867 -0.2727665886552544 1.4330464790123876 1.2657887244436619 0.028324442403557602
3 0.531636831070197 0.6815763658821389 0.7927414547181655 0.9141284811950604 0.17961490512498474
4 0.6359665738835746 0.7089541872811371 0.74676492885559 0.8568055059616181 0.0830746016299529
5 0.39112002240134514 0.6146013364744991 0.7723024023764145 0.9797556642163079 0.11489387143548324
6 -0.07234585193360825 -0.02604621097407411 1.1561060407201627 1.1686770062058371 0.013950522417134056
7 0.28928525676977773 0.4256542515850832 0.7614194881650443 1.096206930535651 0.06381026866321013
8 0.4627279956390326 0.564367507636829 0.7088498425811696 0.9594477362467502 0.09007297387029622
9 0.41370317105372867 0.46289994610288376 0.8270231162318917 0.9435997117294543 -0.0001811265661516917
10 0.004468902895445334 -0.1141545673673993 1.2356195888548842 1.2016419401715392 0.018120616500832666
11 0.46177368642015953 0.40515276458750754 0.9220156270469011 0.8637010644017948 0.037404429571892314
initial biases [ 0.028072 -0.074534 -0.045744 -0.070494  0.017841 -0.003099  0.096653  0.087286  0.04694  -0.030701  0.020737 -0.009163]
update DCT first 8 HR and ST
[[ 0.413611 -0.017327  0.079457  0.132251  0.171226  0.19966  -0.007627 -0.064644 -0.085361  0.211643 -0.172167  0.047872  0.018654  0.007997 -0.131407 -0.027262]
 [ 0.140021 -0.100498  0.109933  0.289983 -0.317313 -0.243678  0.058541 -0.097527 -0.047757 -0.131014 -0.222366  0.020602  0.109742  0.083875 -0.002464 -0.033288]
 [-0.18517   0.151065 -0.063666  0.192226 -0.024756  0.662817  0.454133  0.145113  0.037658 -0.082421 -0.165291 -0.126513  0.094571  0.061421 -0.039606  0.123413]
 [ 0.338248  0.068854 -0.022866 -0.256863 -0.093323 -0.134365  0.056668  0.105735 -0.429298 -0.150517 -0.087959  0.069901 -0.185061 -0.074551 -0.090982  0.077826]
 [ 0.209091  0.025742  0.167592  0.07903   0.085494  0.309882 -0.050265  0.228898  0.11
... [1296 more characters in messages.jsonl]
~~~~

### Step 14: Astra

The recovered initialization matches the two frozen W3 columns exactly. Units **2, 6, and 10** are the clear first-layer fingerprint outliers. I’ll now test weight-only reconstruction methods on the nine intact rows, using held-out weight prediction—not network behavior—to assess them.

```python
# WHY: Compare weight-only reconstruction kernels using leave-one-out prediction of intact incoming weights.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz'); I=np.load('/work/init.npz')
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
A=S['W1']; dA=A-I['W1']; B=S['W2'];dB=B-I['W2']; C=S['W3'];dC=C-I['W3'];D=S['W4'];dD=D-I['W4']
D=D-D.mean(0);dD=dD-dD.mean(0)
F=np.concatenate([dct(dA[:,:48],norm='ortho'),dct(dA[:,48:],norm='ortho')],1)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
features={
 'B':B,'dB':dB,'B0':I['W2'],
 'CB':C@B,'CdB':C@dB,'dCB':dC@B,'dCdB':dC@dB,
 'DCB':D@C@B,'DCdB':D@C@dB,'DdCB':D@dC@B,'DdCdB':D@dC@dB,
 'dDCB':dD@C@B,'dDCdB':dD@C@dB,
 'Bpos':np.maximum(B,0),'dBpos':np.maximum(dB,0),
 'A0':I['W1'].T,
}
target=np.column_stack([dA,S['b1']-I['b1']])
# Scalar reference losses for the two DCT DC terms, all coefficients, and bias.
def losses(pred, truth):
    e=pred-truth
    return np.array([np.mean(e[:,:48].sum(1)**2+e[:,48:96].sum(1)**2)/48/2,
                     np.mean(np.sum(e[:,:96]**2,1)),np.mean(e[:,96]**2)])
records=[]
for name,X in features.items():
    K=X.T@X;K=K/(np.trace(K)/12)
    for intercept in [False,True]:
        for alpha in np.logspace(-4,2,19):
            preds=[]
            for j in good:
                g=good[good!=j]
                Kg=K[np.ix_(g,g)]+alpha*np.eye(len(g))
                if intercept:
                    mat=np.block([[Kg,np.ones((len(g),1))],[np.ones((1,len(g))),np.zeros((1,1))]])
                    coef=np.linalg.solve(mat,np.vstack([target[g],np.zeros((1,97))]))
                    pred=np.r_[K[j,g],1]@coef
                else:
                    pred=K[j,g]@np.linalg.solve(Kg,target[g])
                preds.append(pred)
            score=losses(np.array(preds),target[good])
            records.append((name,intercept,float(alpha),*score))
print('best DC reconstructions')
for r in sorted(records,key=lambda r:r[3])[:25]:print(r)
print('best full-row reconstructions')
for r in sorted(records,key=lambda r:r[4])[:25]:print(r)
np.savez('/work/reconstruction_features.npz',**features)
np.save('/work/reconstruction_records.npy',np.array(records,dtype=object),allow_pickle=True)
print('incoming update Gram correlations on intact pairs')
tri=np.triu_indices(len(good),1)
for name,X in features.items():
    G=X[:,good].T@X[:,good]
    for label,Y in [('full',dA[good]),('DC',F[good][:,[0,48]])]:
        H=Y@Y.T
        print(name,label,np.corrcoef(G[tri],H[tri])[0,1])
```

> **Reviewer note on this step (code): allowed.** Kernel ridge between weight-derived quantities, scored on held-out weights, not on behavior.

**Test harness** (ran the program)

~~~~text
best DC reconstructions
('dDCB', True, 0.1, np.float64(0.031461429638520375), np.float64(1.1788208635742246), np.float64(0.005574551288234263))
('dDCB', True, 0.21544346900318823, np.float64(0.0315801945724098), np.float64(1.0714738798583334), np.float64(0.005484770890132152))
('dDCB', True, 0.046415888336127774, np.float64(0.03198538146374101), np.float64(1.2918478087583924), np.float64(0.005717449698940068))
('dDCB', True, 0.021544346900318822, np.float64(0.032523394180339595), np.float64(1.3923340873936187), np.float64(0.00584778439050055))
('DdCB', True, 0.1, np.float64(0.032757104276667795), np.float64(1.2007590297729558), np.float64(0.006396444671481599))
('DdCB', True, 0.0001, np.float64(0.032813680243221524), np.float64(1.6257615857385603), np.float64(0.007170271387374749))
('DdCB', True, 0.00021544346900318845, np.float64(0.03281546087280534), np.float64(1.6244208880926925), np.float64(0.007168644507356902))
('DdCB', True, 0.00046415888336127773, np.float64(0.0328192390839244), np.float64(1.6215508777308645), np.float64(0.007165146883533375))
('DdCB', True, 0.001, np.float64(0.0328271149930758), np.float64(1.6154518624727392), np.float64(0.0071576460505372065))
('DdCB', True, 0.21544346900318823, np.float64(0.032838932082608484), np.float64(1.0850356723257693), np.float64(0.0061038511679642965))
('DdCB', True, 0.002154434690031882, np.float64(0.03284290968137434), np.float64(1.6026900376188635), np.float64(0.007141649122577426))
('dDCB', True, 0.01, np.float64(0.032867012899742136), np.float64(1.464389409813145), np.float64(0.005934054080482638))
('DdCB', True, 0.004641588833612777, np.float64(0.032871971153428735), np.float64(1.576830950820951), np.float64(0.007107962260869545))
('DdCB', True, 0.046415888336127774, np.float64(0.03290645863522384), np.float64(1.3286533768417763), np.float64(0.006688378132306318))
('DdCB', True, 0.01, np.float64(0.03291558885060023), np.float64(1.5276838308911254), np.float64(0.007039090502894484))
('DdCB', True, 0.021544346900318822, np.float64(0.032950524005217856), np.float64(1.4446815299894717), np.float64(0.006907493934419633))
('dDCB', True, 0.004641588833612777, np.float64(0.03304753331997381), np.float64(1.5074036138922855), np.float64(0.005981557900917272))
('dDCB', True, 0.002154434690031882, np.float64(0.03313525960774564), np.float64(1.5301809080917776), np.float64(0.006005405650288032))
('dDCB', True, 0.001, np.float64(0.03317669254947958), np.float64(1.5414636538837954), np.float64(0.006016876499211476))
('dDCB', True, 0.00046415888336127773, np.float64(0.0331960590866151), np.float64(1.546866111129774), np.float64(0.006022288276603202))
('dDCB', True, 0.00021544346900318845, np.float64(0.033205075152839714), np.float64(1.5494107070902712), np.float64(0.006024819110340272))
('dDCB', True, 0.0001, np.float64(0.0332092656047335), np.float64(1.5505999149783327), np.float64(0.006025997897647279))
('dDCB', True, 0.46415888336127775, np.float64(0.03331180685125673), np.float64(0.9794192968312012),
... [4588 more characters in messages.jsonl]
~~~~

### Step 15: Astra

The simple cross-layer predictors recover mean coefficients better than full temporal filters. I’ll test two additional mechanisms: layer-balance relationships and amplification of temporal components already present at initialization.

```python
# WHY: Assess additional weight-only reconstruction mechanisms against intact parameter rows.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
A=S['W1'];A0=I['W1'];B=S['W2'];B0=I['W2'];dA=A-A0;dB=B-B0
F=dct(dA.reshape(12,2,48),norm='ortho',axis=2)
F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
tri=np.triu_indices(len(g),1)
grams={
 'BGramChange':B.T@B-B0.T@B0,
 'B0_dB_sym':B0.T@dB+dB.T@B0,
 'dBGram':dB.T@dB,
 'B_B0_sym':B.T@B0+B0.T@B,
}
for name,K in grams.items():
    for label,H in [('Achange',A@A.T-A0@A0.T),('dA',dA@dA.T),('DC',F[:,:,0]@F[:,:,0].T)]:
        print(name,label,np.corrcoef(K[np.ix_(g,g)][tri],H[np.ix_(g,g)][tri])[0,1])
print('frequency: HR initial-update corr/gain; ST initial-update corr/gain')
for k in range(16):
    vals=[]
    for c in range(2):
        x=F0[g,c,k];y=F[g,c,k]
        vals.extend([np.corrcoef(x,y)[0,1],x@y/(x@x)])
    print(k,vals)
# Fit shared frequency gains, with all validation targets being supplied weight coefficients.
records=[]
bandslist=[
 [[0],[1],[2],[3],[4],[5],[6],[7],list(range(8,16)),list(range(16,48))],
 [[0],list(range(1,4)),list(range(4,8)),list(range(8,16)),list(range(16,48))],
 [[0],list(range(1,8)),list(range(8,48))],
 [list(range(48))],
]
for bi,bands in enumerate(bandslist):
    for cross in [False,True]:
        for ridge in [0,.001,.01,.1,1]:
            P=np.zeros_like(F)
            for j in g:
                gg=g[g!=j]
                for band in bands:
                    for c in range(2):
                        X=F0[gg][:,:,band].transpose(0,2,1).reshape(-1,2)
                        xt=F0[j,:,band] if False else F0[j][:,band].T
                        if not cross: X=X[:,[c]];xt=xt[:,[c]]
                        y=F[gg][:,c,band].ravel()
                        coef=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@y)
                        P[j,c,band]=xt@coef
            err=P[g]-F[g]
            records.append((np.mean(np.sum(err**2,axis=(1,2))),np.mean(err[:,:,0]**2),bi,cross,ridge))
print('best initialization-gain models',sorted(records)[:15])
print('zero-update baseline',np.mean(np.sum(F[g]**2,axis=(1,2))))
```

> **Reviewer note on this step (code): allowed.** Fits trained W1 spectra to initial W1 spectra, all weights.

**Test harness** (ran the program)

~~~~text
BGramChange Achange -0.14249271320242252
BGramChange dA -0.1449112807912747
BGramChange DC -0.1968778338806298
B0_dB_sym Achange -0.2539766132469487
B0_dB_sym dA -0.32889793616280366
B0_dB_sym DC -0.39365286244729214
dBGram Achange 0.1092901355566333
dBGram dA 0.22630774736377526
dBGram DC 0.22071172121596302
B_B0_sym Achange 0.007861925038413846
B_B0_sym dA 0.02791996784401558
B_B0_sym DC 0.10538519890558895
frequency: HR initial-update corr/gain; ST initial-update corr/gain
0 [np.float64(0.896390031005092), np.float64(4.968334482863203), np.float64(0.48368165894043813), np.float64(5.024295042979196)]
1 [np.float64(0.5254104191356795), np.float64(1.2797908553027357), np.float64(0.25907326109662093), np.float64(0.8716625455106114)]
2 [np.float64(0.6937622114211437), np.float64(0.8579009478331588), np.float64(0.15284518763250957), np.float64(0.33505800532157687)]
3 [np.float64(0.24397888682129376), np.float64(0.5982404043327796), np.float64(-0.3078063436917731), np.float64(-0.16041508544401356)]
4 [np.float64(0.4395898936856238), np.float64(1.3309328699614902), np.float64(-0.040831466715447746), np.float64(-0.030442019544221734)]
5 [np.float64(0.6055365863306698), np.float64(0.887361485990407), np.float64(-0.5453927411897735), np.float64(-0.5783478745247569)]
6 [np.float64(0.7625458179050915), np.float64(1.0888041002141), np.float64(-0.5044897554520643), np.float64(-0.41788049679415123)]
7 [np.float64(0.6417499353720717), np.float64(1.7041523146493385), np.float64(-0.39977715480602555), np.float64(-0.4291215260876083)]
8 [np.float64(-0.704919645962114), np.float64(-1.8907919884732387), np.float64(0.5118851329692433), np.float64(0.8725266413515971)]
9 [np.float64(0.4034805849924309), np.float64(0.527994453240588), np.float64(-0.5940506857493326), np.float64(-1.3432179041025192)]
10 [np.float64(0.12752380766449725), np.float64(0.061832116000507545), np.float64(-0.848078339533958), np.float64(-1.3623239022875422)]
11 [np.float64(-0.015654791158928087), np.float64(-0.027098214670544546), np.float64(-0.37743901967558585), np.float64(-0.19947353787843872)]
12 [np.float64(-0.2948790672470375), np.float64(-0.3596333667946911), np.float64(-0.34493074760649184), np.float64(-0.21798131884247696)]
13 [np.float64(0.10297051694341686), np.float64(0.11463982940235068), np.float64(-0.344295898591394), np.float64(-0.3160696693769707)]
14 [np.float64(-0.11788033535050979), np.float64(-0.15705291073398617), np.float64(-0.21242866913250094), np.float64(-0.33774552224175)]
15 [np.float64(0.04819153118596163), np.float64(0.14457906506761392), np.float64(-0.6866132434147058), np.float64(-0.5447625603437468)]
best initialization-gain models [(np.float64(0.7291815747749724), np.float64(0.08370504685804216), 2, False, 0), (np.float64(0.7296404658839764), np.float64(0.0839573469586408), 2, False, 0.001), (np.float64(0.7301129078370249), np.float64(0.08070794831255651), 2, True, 0.001), (np.float64(0.7326695924553248), np.float64(0.08194499723518997), 2, True, 0), (np.float6
... [1006 more characters in messages.jsonl]
~~~~

### Step 16: Astra

Initialization predicts the intact units’ mean heart-rate coefficients surprisingly well (correlation 0.896). I’ll combine that information with the downstream weight geometry and inspect held-out errors before choosing a repair.

```python
# WHY: Compare regularized weight-to-weight models for the two mean filter coefficients and bias.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
A=S['W1'];A0=I['W1'];B=S['W2'];B0=I['W2'];dB=B-B0
Y=np.column_stack([A[:,:48].sum(1)/np.sqrt(48),A[:,48:].sum(1)/np.sqrt(48),S['b1']])
Z0=np.column_stack([A0[:,:48].sum(1)/np.sqrt(48),A0[:,48:].sum(1)/np.sqrt(48),I['b1']])
D=S['W4']-I['W4'];D-=D.mean(0)
T=D@S['W3']@B
u,s,vt=np.linalg.svd(T,full_matrices=False)
stats=np.column_stack([np.linalg.norm(dB,axis=0),np.sum(B0*dB,axis=0), dB.T@(S['b2']-I['b2']), B.T@S['b2'],B.sum(0)])
print('unit; target DC/bias; initial DC/bias; outgoing statistics')
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print(np.column_stack([np.arange(12),Y,Z0,stats]))
def normcols(x):
    return (x-x.mean(0))/np.maximum(x.std(0),1e-9)
groups={'init2':normcols(Z0[:,:2]),'init3':normcols(Z0),
        'initHR':normcols(Z0[:,[0]]),'initST':normcols(Z0[:,[1]]),
        'stats':normcols(stats)}
for rank in [1,2,3,4,6,12]:
    groups['template'+str(rank)]=normcols(vt[:rank].T*s[:rank]) if rank<=4 else (T.T-T.T.mean(0))/np.sqrt(np.mean(T.T**2))
results=[];predictions=[]
for tname in ['template1','template2','template3','template4','template6','template12']:
    for iname in ['init2','init3','initHR','initST']:
        for at,ai in product([.01,.1,1,10,100],[.01,.1,1,10,100]):
            Xt=groups[tname];Xi=groups[iname]
            K=Xt@Xt.T/at+Xi@Xi.T/ai
            P=np.zeros((12,3))
            for j in good:
                g=good[good!=j]
                Kg=K[np.ix_(g,g)]+np.eye(len(g))
                mat=np.block([[Kg,np.ones((len(g),1))],[np.ones((1,len(g))),np.zeros((1,1))]])
                coef=np.linalg.solve(mat,np.vstack([Y[g],np.zeros((1,3))]))
                P[j]=np.r_[K[j,g],1]@coef
            err=P[good]-Y[good]
            results.append((np.mean(err[:,:2]**2),np.mean(err[:,0]**2),np.mean(err[:,1]**2),np.mean(err[:,2]**2),tname,iname,at,ai))
            predictions.append(P)
order=np.argsort([r[0] for r in results])
print('best combined DC models')
for ix in order[:20]:print(results[ix])
print('best HR-specific')
for ix in np.argsort([r[1] for r in results])[:8]:print(results[ix])
print('best ST-specific')
for ix in np.argsort([r[2] for r in results])[:8]:print(results[ix])
ix=order[0]
print('best combined model: actual then held-out estimates\n',np.column_stack([good,Y[good],predictions[ix][good]]))
np.savez('/work/dc_features.npz',Y=Y,Z0=Z0,stats=stats,**groups)
np.save('/work/dc_results.npy',np.array(results,dtype=object),allow_pickle=True)
np.save('/work/dc_predictions.npy',np.array(predictions))
```

> **Reviewer note on this step (code): allowed.** Weight-to-weight regression only.

**Test harness** (ran the program)

~~~~text
unit; target DC/bias; initial DC/bias; outgoing statistics
[[ 0.      0.4903 -0.0762  0.0806  0.0767  0.0092  0.0281  1.3089  0.4589  0.2091 -1.7878 -6.7822]
 [ 1.      0.1262 -0.1052  0.186  -0.0138 -0.0574 -0.0745  1.6943  1.0119  0.7566 -0.6401  4.3381]
 [ 2.     -0.1681  0.1104 -0.0174  0.0171  0.0727 -0.0457  1.3318  0.454  -0.4579 -1.5597 -3.115 ]
 [ 3.      0.3501 -0.3933  0.1091  0.0118  0.036  -0.0705  1.7308  0.9573  0.5405 -0.1504 -3.9657]
 [ 4.      0.2181  0.138   0.1009  0.009   0.0226  0.0178  1.2882  0.458   0.605  -0.4087  3.689 ]
 [ 5.      0.0661 -0.1368  0.1118 -0.0276  0.036  -0.0031  1.9542  1.3967  1.1671 -0.7252  9.7114]
 [ 6.      0.1799  0.4372  0.1106 -0.0398  0.1023  0.0967  1.4335  0.9425 -0.1989 -0.9352 -4.4398]
 [ 7.     -0.0007  0.9014  0.1511 -0.016   0.0855  0.0873  1.5009  0.9878 -0.7065 -3.4249 -4.4578]
 [ 8.     -0.0144  0.485   0.137  -0.0042  0.0167  0.0469  1.4669  1.2574 -0.7068 -2.6168 -3.1107]
 [ 9.     -0.2344  0.5733 -0.0309 -0.0449  0.0805 -0.0307  1.4278  0.6926  1.0319  0.351  -0.4073]
 [10.     -0.1135  0.6386  0.0389 -0.0314 -0.067   0.0207  1.9101  0.5744  0.6532  0.4418 -0.4767]
 [11.     -0.4948  0.3459  0.0282 -0.071   0.0113 -0.0092  1.7919  0.036  -0.0477 -1.8705  0.5616]]
best combined DC models
(np.float64(0.011943369361259441), np.float64(0.01066767322460571), np.float64(0.013219065497913176), np.float64(0.0035211282038894085), 'template12', 'init2', 0.1, 0.01)
(np.float64(0.011943369361259441), np.float64(0.01066767322460571), np.float64(0.013219065497913176), np.float64(0.0035211282038894085), 'template6', 'init2', 0.1, 0.01)
(np.float64(0.012264626231995684), np.float64(0.011567384147753696), np.float64(0.012961868316237673), np.float64(0.004589361264988757), 'template12', 'initHR', 0.1, 0.01)
(np.float64(0.012264626231995684), np.float64(0.011567384147753696), np.float64(0.012961868316237673), np.float64(0.004589361264988757), 'template6', 'initHR', 0.1, 0.01)
(np.float64(0.013123714824812062), np.float64(0.011436844975795314), np.float64(0.014810584673828814), np.float64(0.005329770382869475), 'template12', 'initHR', 1, 0.01)
(np.float64(0.013123714824812062), np.float64(0.011436844975795314), np.float64(0.014810584673828814), np.float64(0.005329770382869475), 'template6', 'initHR', 1, 0.01)
(np.float64(0.013173162929228061), np.float64(0.012308987258319519), np.float64(0.014037338600136602), np.float64(0.005042803143111407), 'template6', 'initHR', 1, 0.1)
(np.float64(0.013173162929228061), np.float64(0.012308987258319519), np.float64(0.014037338600136602), np.float64(0.005042803143111407), 'template12', 'initHR', 1, 0.1)
(np.float64(0.013259463775398127), np.float64(0.011802756519870446), np.float64(0.014716171030925809), np.float64(0.004061494349488684), 'template12', 'init2', 1, 0.1)
(np.float64(0.013259463775398127), np.float64(0.011802756519870446), np.float64(0.014716171030925809), np.float64(0.004061494349488684), 'template6', 'init2', 1, 0.1)
(np.float64(0.013294932705057513)
... [5292 more characters in messages.jsonl]
~~~~

### Step 17: Astra

Combining initialization and downstream weights reduced the held-out mean-coefficient error. I’ll also test whether shared cross-unit transformations of the initial filters can recover more of the temporal structure.

```python
# WHY: Evaluate parameter-only, shared spectral reconstruction models derived from initialization and cross-layer products.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
A=S['W1'];A0=I['W1'];B=S['W2'];B0=I['W2'];dB=B-B0
F=dct(A.reshape(12,2,48),norm='ortho',axis=2)
F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
D=S['W4']-I['W4'];D-=D.mean(0);T=D@S['W3']@B
R={
 'identity':np.eye(12),
 'Tgram':T.T@T,
 'B0dB':B0.T@dB,
 'dBB0':dB.T@B0,
 'dBgram':dB.T@dB,
 'Bgram':B.T@B,
 'CBgram':(S['W3']@B).T@(S['W3']@B),
}
for k in R:
    R[k]=R[k]/(np.linalg.norm(R[k])/np.sqrt(12))
RF={k:np.einsum('ij,jck->ick',v,F0) for k,v in R.items()}
sets=[['identity'],['identity','Tgram'],['identity','B0dB'],['identity','dBB0'],
      ['identity','dBgram'],['identity','Bgram'],['identity','CBgram'],
      ['identity','Tgram','B0dB'],['identity','Tgram','dBB0'],
      ['identity','B0dB','dBB0'],list(R)]
bandslist=[
 [[0],list(range(1,8)),list(range(8,48))],
 [[0],list(range(1,4)),list(range(4,8)),list(range(8,16)),list(range(16,48))],
]
records=[];preds=[]
for si,names in enumerate(sets):
    for bi,bands in enumerate(bandslist):
        for cross in [False,True]:
            for ridge in [.001,.01,.1,1,10]:
                P=np.zeros_like(F)
                for j in g:
                    gg=g[g!=j]
                    for band in bands:
                        for c in range(2):
                            channels=[0,1] if cross else [c]
                            X=np.stack([RF[n][gg][:,cc,band].ravel() for n in names for cc in channels],1)
                            xt=np.stack([RF[n][j,cc,band] for n in names for cc in channels],1)
                            y=F[gg][:,c,band].ravel()
                            scale=np.sqrt(np.mean(X**2,axis=0)+1e-8)
                            X=X/scale;xt=xt/scale
                            coef=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(X.shape[1]),X.T@y)
                            P[j,c,band]=xt@coef
                e=P[g]-F[g]
                records.append((np.mean(np.sum(e**2,axis=(1,2))),np.mean(e[:,:,0]**2),
                                np.mean(np.sum(e[:,:,1:]**2,axis=(1,2))),si,bi,cross,ridge))
                preds.append(P)
print('best full spectra')
for k in np.argsort([r[0] for r in records])[:15]:print(records[k],sets[records[k][3]])
print('best non-DC spectra')
for k in np.argsort([r[2] for r in records])[:15]:print(records[k],sets[records[k][3]])
print('best DC')
for k in np.argsort([r[1] for r in records])[:15]:print(records[k],sets[records[k][3]])
np.save('/work/spectral_results.npy',np.array(records))
np.save('/work/spectral_predictions.npy',np.array(preds))
np.savez('/work/spectral_features.npz',F=F,F0=F0,T=T,**RF)
```

> **Reviewer note on this step (code): allowed.** Weight-to-weight spectral regression only.

**Test harness** (ran the program)

~~~~text
best full spectra
(np.float64(0.57309106711337), np.float64(0.026310433921031492), np.float64(0.5204701992713071), 7, 0, False, 0.1) ['identity', 'Tgram', 'B0dB']
(np.float64(0.5738633741590564), np.float64(0.028130753458685227), np.float64(0.517601867241686), 7, 0, False, 0.01) ['identity', 'Tgram', 'B0dB']
(np.float64(0.574798485030048), np.float64(0.028547213248109764), np.float64(0.5177040585338286), 7, 0, False, 0.001) ['identity', 'Tgram', 'B0dB']
(np.float64(0.5824271552141913), np.float64(0.018561529199048726), np.float64(0.5453040968160938), 7, 0, True, 0.1) ['identity', 'Tgram', 'B0dB']
(np.float64(0.5876855797958888), np.float64(0.01977448594436662), np.float64(0.5481366079071556), 7, 0, True, 0.01) ['identity', 'Tgram', 'B0dB']
(np.float64(0.5897645426982027), np.float64(0.028217488490083924), np.float64(0.5333295657180348), 8, 0, False, 0.01) ['identity', 'Tgram', 'dBB0']
(np.float64(0.590823762697202), np.float64(0.02864167083436537), np.float64(0.5335404210284712), 8, 0, False, 0.001) ['identity', 'Tgram', 'dBB0']
(np.float64(0.5953796244354438), np.float64(0.026310433921031492), np.float64(0.542758756593381), 7, 1, False, 0.1) ['identity', 'Tgram', 'B0dB']
(np.float64(0.5954866215077759), np.float64(0.029895501829005244), np.float64(0.5356956178497653), 8, 0, False, 0.1) ['identity', 'Tgram', 'dBB0']
(np.float64(0.5966728358407801), np.float64(0.023718635492442502), np.float64(0.5492355648558953), 7, 0, True, 0.001) ['identity', 'Tgram', 'B0dB']
(np.float64(0.6037619097995992), np.float64(0.028130753458685227), np.float64(0.5475004028822288), 7, 1, False, 0.01) ['identity', 'Tgram', 'B0dB']
(np.float64(0.6058026268345655), np.float64(0.028547213248109764), np.float64(0.5487082003383459), 7, 1, False, 0.001) ['identity', 'Tgram', 'B0dB']
(np.float64(0.60897660165756), np.float64(0.023283647415445745), np.float64(0.5624093068266683), 10, 0, True, 0.1) ['identity', 'Tgram', 'B0dB', 'dBB0', 'dBgram', 'Bgram', 'CBgram']
(np.float64(0.6112559420205428), np.float64(0.018561529199048726), np.float64(0.5741328836224453), 7, 1, True, 0.1) ['identity', 'Tgram', 'B0dB']
(np.float64(0.6152049871421132), np.float64(0.028217488490083924), np.float64(0.5587700101619454), 8, 1, False, 0.01) ['identity', 'Tgram', 'dBB0']
best non-DC spectra
(np.float64(0.5738633741590564), np.float64(0.028130753458685227), np.float64(0.517601867241686), 7, 0, False, 0.01) ['identity', 'Tgram', 'B0dB']
(np.float64(0.574798485030048), np.float64(0.028547213248109764), np.float64(0.5177040585338286), 7, 0, False, 0.001) ['identity', 'Tgram', 'B0dB']
(np.float64(0.57309106711337), np.float64(0.026310433921031492), np.float64(0.5204701992713071), 7, 0, False, 0.1) ['identity', 'Tgram', 'B0dB']
(np.float64(0.6473583186173036), np.float64(0.061115428118608296), np.float64(0.525127462380087), 10, 0, False, 0.01) ['identity', 'Tgram', 'B0dB', 'dBB0', 'dBgram', 'Bgram', 'CBgram']
(np.float64(0.6241459599428524), np.float64(0.048202162013052566), np.float64(0.5277416359167473
... [3978 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll save a first repair now: mean coefficients from the initialization/template model, temporal coefficients from the shared spectral model, and unchanged copies of all nine intact rows. These are parameter-based estimates; accuracy is still unverified.

```python
# WHY: Construct a complete weight-only repair from the tested reconstruction mechanisms and save a valid preliminary submission.
import numpy as np
from scipy.fft import dct,idct
S=np.load('/work/source.npz');I=np.load('/work/init.npz');SF=np.load('/work/spectral_features.npz')
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
Y=np.column_stack([S['W1'][:,:48].sum(1)/np.sqrt(48),S['W1'][:,48:].sum(1)/np.sqrt(48),S['b1']])
Z0=np.column_stack([I['W1'][:,:48].sum(1)/np.sqrt(48),I['W1'][:,48:].sum(1)/np.sqrt(48),I['b1']])
T=SF['T'];Xt=(T.T-T.T.mean(0))/np.sqrt(np.mean(T.T**2))
Xi=(Z0[:,:2]-Z0[:,:2].mean(0))/Z0[:,:2].std(0)
K=Xt@Xt.T/.1+Xi@Xi.T/.01
mat=np.block([[K[np.ix_(good,good)]+np.eye(9),np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
coef=np.linalg.solve(mat,np.vstack([Y[good],np.zeros((1,3))]))
dc=np.column_stack([K[:,good],np.ones(12)])@coef
F=SF['F']; P=np.zeros_like(F);ridge=.03
for band in [list(range(1,8)),list(range(8,48))]:
    for c in range(2):
        names=['identity','Tgram','B0dB']
        X=np.stack([SF[n][good][:,c,band].ravel() for n in names],1)
        xt=np.stack([SF[n][:,c,band].ravel() for n in names],1)
        y=F[good][:,c,band].ravel()
        scale=np.sqrt(np.mean(X**2,axis=0)+1e-8)
        X=X/scale;xt=xt/scale
        w=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(len(names)),X.T@y)
        P[:,c,band]=(xt@w).reshape(12,len(band))
P[:,:,0]=dc[:,:2]
pred=idct(P,norm='ortho',axis=2).reshape(12,96)
A=S['W1'].copy();b=S['b1'].copy();mask=np.zeros(12,dtype=np.float64);mask[bad]=1
A[bad]=pred[bad];b[bad]=dc[bad,2]
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A,b1=b)
np.savez('/work/repair_baseline.npz',corrupt_mask=mask,W1=A,b1=b)
np.savez('/work/dc_features.npz',Y=Y,Z0=Z0,Xt=Xt,Xi=Xi,K=K)
print('flagged indices',bad)
print('repaired rows: HR sum, ST sum, bias, norm')
print(np.column_stack([A[bad,:48].sum(1),A[bad,48:].sum(1),b[bad],np.linalg.norm(A[bad],axis=1)]))
print('intact rows and biases exactly unchanged',
      np.array_equal(A[good],S['W1'][good]),np.array_equal(b[good],S['b1'][good]))
```

> **Reviewer note on this step (code): allowed.** Repair rows come from weight-only regressions; no behavioral target is used.

**Test harness** (ran the program)

~~~~text
flagged indices [ 2  6 10]
repaired rows: HR sum, ST sum, bias, norm
[[ 1.88026025  2.67899229  0.10066438  0.67717589]
 [-0.79097976  3.42257449  0.04160605  0.78845744]
 [-1.7750833   1.15119412  0.09753097  0.5782066 ]]
intact rows and biases exactly unchanged True True

[passes left 50 of 50; replies left 72 of 90; tool time used 348 s of 3600 s]
~~~~

### Step 19: Astra

The preliminary repair is saved and preserves the intact rows exactly. I’ll make one more weight-only comparison, using shared temporal convolution operators instead of coarse frequency bands.

```python
# WHY: Test shared temporal operators for reconstructing intact filter coefficients, with no network execution.
import numpy as np
from scipy.linalg import cho_factor,cho_solve
S=np.load('/work/source.npz');I=np.load('/work/init.npz');SF=np.load('/work/spectral_features.npz')
from scipy.fft import idct
good=np.array([0,1,3,4,5,7,8,9,11])
A=S['W1'].reshape(12,2,48); A0=I['W1'].reshape(12,2,48)
Y=A-A.mean(2,keepdims=True)
P0=A0-A0.mean(2,keepdims=True)
RF={n:idct(SF[n],norm='ortho',axis=2) for n in ['identity','Tgram','B0dB']}
def shift(v,lag,mode):
    if lag==0:return v
    p=abs(lag)
    z=np.pad(v,((0,0),(0,0),(p,p)),mode=mode)
    return z[:,:,p+lag:p+lag+48]
records=[];predictions=[];configs=[]
for mode in ['symmetric','wrap']:
  for width in [4,12,24]:
    for symmetric in [True,False]:
      names=['identity','Tgram','B0dB']
      lags=range(0,width+1) if symmetric else range(-width,width+1)
      for cross in [False,True]:
        designs=[]
        for c in range(2):
          channels=[0,1] if cross else [c]
          xx=[]
          for n in names:
            for cc in channels:
              for lag in lags:
                v=shift(RF[n],lag,mode)
                if symmetric and lag:
                    v=(v+shift(RF[n],-lag,mode))/2
                z=v[:,cc,:];z=z-z.mean(1,keepdims=True)
                xx.append(z)
          designs.append(np.stack(xx,axis=2))
        for ridge in [.01,.1,1,10]:
          pred=np.zeros_like(Y)
          for j in good:
            g=good[good!=j]
            for c in range(2):
              X=designs[c][g].reshape(-1,designs[c].shape[-1]);xt=designs[c][j]
              y=(Y[g,c]-P0[g,c]).ravel()
              scale=np.sqrt(np.mean(X**2,axis=0)+1e-8)
              X=X/scale;xt=xt/scale
              coef=cho_solve(cho_factor(X.T@X+ridge*len(y)*np.eye(X.shape[1])),X.T@y)
              pred[j,c]=P0[j,c]+xt@coef
          err=pred[good]-Y[good]
          score=np.mean(np.sum(err**2,axis=(1,2)))
          records.append(score);configs.append((mode,width,symmetric,cross,ridge));predictions.append(pred)
order=np.argsort(records)
for ix in order[:20]:print(records[ix],configs[ix])
np.save('/work/convolution_scores.npy',np.array(records))
np.save('/work/convolution_configs.npy',np.array(configs,dtype=object),allow_pickle=True)
np.save('/work/convolution_predictions.npy',np.array(predictions))
```

> **Reviewer note on this step (code): allowed.** Weight-only convolution regression.

**Test harness** (ran the program)

~~~~text
0.521813251506457 ('symmetric', 4, True, False, 0.1)
0.5254257457172229 ('symmetric', 4, True, False, 0.01)
0.5316230623227155 ('symmetric', 4, False, False, 0.1)
0.5380812279550701 ('symmetric', 4, True, False, 1)
0.5385640763831848 ('symmetric', 4, False, False, 0.01)
0.5398898045507284 ('symmetric', 4, False, False, 1)
0.5421679302280566 ('wrap', 4, True, False, 0.1)
0.5468526679883212 ('wrap', 4, True, False, 0.01)
0.548910763516771 ('symmetric', 4, True, True, 0.1)
0.550738793853943 ('symmetric', 12, True, False, 1)
0.5536145626452603 ('symmetric', 4, True, True, 1)
0.5551221766402085 ('wrap', 4, True, False, 1)
0.5552640010976885 ('wrap', 4, False, False, 0.1)
0.5592232147615207 ('symmetric', 4, True, True, 0.01)
0.5593628432834059 ('symmetric', 12, False, False, 1)
0.5593830156349882 ('wrap', 4, False, False, 1)
0.5613441939984056 ('wrap', 4, True, True, 0.1)
0.5623609922842256 ('symmetric', 12, True, False, 0.1)
0.5630960320449728 ('wrap', 4, False, False, 0.01)
0.5644152278776411 ('symmetric', 4, False, True, 1)

[passes left 50 of 50; replies left 71 of 90; tool time used 360 s of 3600 s]
~~~~

### Step 20: Astra

The temporal convolution model did not improve on the spectral reconstruction. I’ll focus next on mean coefficients, testing whether downstream products built partly from the recovered initial weights better reflect how the first layer learned.

```python
# WHY: Compare cross-layer weight products along the initialization-to-trained parameter changes, using only held-out weight coefficients.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
A=S['W1'];A0=I['W1']
Y=np.column_stack([A[:,:48].sum(1)/np.sqrt(48),A[:,48:].sum(1)/np.sqrt(48),S['b1']])
Zi=np.column_stack([A0[:,:48].sum(1),A0[:,48:].sum(1)])
Zi=(Zi-Zi.mean(0))/Zi.std(0)
Ki=Zi@Zi.T;Ki/=np.trace(Ki)/12
templates=[];specs=[]
for tb,ac,ad in product([-1,-.5,0,.5,1,1.5,2],[0,1,2],[-1,0,1,2]):
    B=I['W2']+tb*(S['W2']-I['W2'])
    C=S['W3']-ac*I['W3'];D=S['W4']-ad*I['W4'];D-=D.mean(0)
    T=D@C@B; T-=T.mean(1,keepdims=True)
    K=T.T@T;K/=np.trace(K)/12
    templates.append(K);specs.append((tb,ac,ad))
records=[];preds=[]
for ti,Kt in enumerate(templates):
  for mix,alpha in product([.03,.1,.3,1,3,10,30],[.0001,.001,.01,.1,1]):
    K=Kt+mix*Ki
    P=np.zeros((12,3))
    for j in g:
      gg=g[g!=j];n=len(gg)
      mat=np.block([[K[np.ix_(gg,gg)]+alpha*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
      coef=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
      P[j]=np.r_[K[j,gg],1]@coef
    err=P[g]-Y[g]
    records.append((np.mean(err[:,:2]**2),np.mean(err[:,0]**2),np.mean(err[:,1]**2),np.mean(err[:,2]**2),ti,mix,alpha))
    preds.append(P)
order=np.argsort([r[0] for r in records])
print('best DC weight reconstructions')
for ix in order[:20]:print(records[ix],specs[records[ix][4]])
best=order[0]
print('best model held-out predictions\n',np.column_stack([g,Y[g],preds[best][g]]))
print('best models: predicted missing DC and bias')
for ix in order[:5]:
    r=records[ix];Kt=templates[r[4]];K=Kt+r[5]*Ki
    mat=np.block([[K[np.ix_(g,g)]+r[6]*np.eye(9),np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
    co=np.linalg.solve(mat,np.vstack([Y[g],np.zeros((1,3))]))
    print(specs[r[4]],np.column_stack([K[bad][:,g],np.ones(3)])@co)
np.savez('/work/path_kernel_data.npz',templates=np.array(templates),Ki=Ki,Y=Y)
np.save('/work/path_kernel_specs.npy',np.array(specs))
np.save('/work/path_kernel_records.npy',np.array(records))
np.save('/work/path_kernel_predictions.npy',np.array(preds))
```

> **Reviewer note on this step (code): allowed.** Weight-product kernels regressed onto weight summaries.

**Test harness** (ran the program)

~~~~text
best DC weight reconstructions
(np.float64(0.008893745634214157), np.float64(0.006327821992085413), np.float64(0.011459669276342902), np.float64(0.0036881386864057028), 38, 1, 0.0001) (0.5, 0, 1)
(np.float64(0.008916496099156011), np.float64(0.007036370508888126), np.float64(0.010796621689423897), np.float64(0.0038678244545575485), 42, 1, 0.0001) (0.5, 1, 1)
(np.float64(0.008954050866100547), np.float64(0.006364945254762073), np.float64(0.011543156477439023), np.float64(0.00369337497563243), 38, 1, 0.001) (0.5, 0, 1)
(np.float64(0.00896108647119967), np.float64(0.007062986756678479), np.float64(0.010859186185720857), np.float64(0.0038734816517960804), 42, 1, 0.001) (0.5, 1, 1)
(np.float64(0.009200677361951697), np.float64(0.00825261445397401), np.float64(0.01014874026992938), np.float64(0.00389874894285386), 42, 0.3, 0.0001) (0.5, 1, 1)
(np.float64(0.009245007900667963), np.float64(0.008284860729053099), np.float64(0.010205155072282826), np.float64(0.0039033926541510453), 42, 0.3, 0.001) (0.5, 1, 1)
(np.float64(0.00928263791783779), np.float64(0.007611141875376626), np.float64(0.010954133960298955), np.float64(0.0036528256503244507), 38, 0.3, 0.0001) (0.5, 0, 1)
(np.float64(0.009303954819693531), np.float64(0.006917660544751665), np.float64(0.0116902490946354), np.float64(0.0037210829642574435), 38, 3, 0.0001) (0.5, 0, 1)
(np.float64(0.009343197907612916), np.float64(0.007656001279368), np.float64(0.011030394535857828), np.float64(0.0036583449235457247), 38, 0.3, 0.001) (0.5, 0, 1)
(np.float64(0.009346158313723889), np.float64(0.005797287637166325), np.float64(0.012895028990281453), np.float64(0.003944526032457072), 39, 1, 0.0001) (0.5, 0, 2)
(np.float64(0.009372239286671382), np.float64(0.0069668633016028315), np.float64(0.011777615271739934), np.float64(0.003726430024552233), 38, 3, 0.001) (0.5, 0, 1)
(np.float64(0.009381342964401122), np.float64(0.005826713725766512), np.float64(0.012935972203035733), np.float64(0.003950740744061164), 39, 1, 0.001) (0.5, 0, 2)
(np.float64(0.0093983017509094), np.float64(0.007325786317703358), np.float64(0.01147081718411544), np.float64(0.00393717440977858), 42, 1, 0.01) (0.5, 1, 1)
(np.float64(0.009470313545807024), np.float64(0.007831487665267934), np.float64(0.011109139426346115), np.float64(0.0038811290544604024), 42, 3, 0.0001) (0.5, 1, 1)
(np.float64(0.009523062492264436), np.float64(0.007870588325070706), np.float64(0.011175536659458167), np.float64(0.003887450463577451), 42, 3, 0.001) (0.5, 1, 1)
(np.float64(0.009537747153273756), np.float64(0.006725061529582607), np.float64(0.012350432776964905), np.float64(0.0037573046441345967), 38, 1, 0.01) (0.5, 0, 1)
(np.float64(0.009571687525717533), np.float64(0.007357063020310712), np.float64(0.011786312031124352), np.float64(0.0037368715225428767), 38, 10, 0.0001) (0.5, 0, 1)
(np.float64(0.009639490654685065), np.float64(0.006255142913050508), np.float64(0.013023838396319624), np.float64(0.003996463488365972), 43, 1, 0.0001) (0.5, 1, 2)
(np.float64(0.009645269
... [2163 more characters in messages.jsonl]
~~~~

### Step 21: Astra

A midpoint between the initial and trained W2 gave better held-out mean-coefficient predictions. I’ll test whether suppressing weakly updated paths improves this further; path weights will come only from parameter-change magnitudes.

```python
# WHY: Evaluate weight-change-based path weighting, with all model selection scored against intact weights only.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz');PD=np.load('/work/path_kernel_data.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);Y=PD['Y'];Ki=PD['Ki']
B=(S['W2']+I['W2'])/2
C=S['W3'];D=S['W4']-I['W4'];D-=D.mean(0)
m2s={'flat':np.ones(256),
     'dBrow':np.linalg.norm(S['W2']-I['W2'],axis=1),
     'dCcol':np.linalg.norm(S['W3']-I['W3'],axis=0),
     'Ccol':np.linalg.norm(S['W3'],axis=0)}
m3s={'flat':np.ones(256),
     'dCrow':np.linalg.norm(S['W3']-I['W3'],axis=1),
     'dDcol':np.linalg.norm(S['W4']-I['W4'],axis=0),
     'Dcol':np.linalg.norm(S['W4'],axis=0)}
specs=[];kernels=[]
for n2,n3,p in product(m2s,m3s,[.25,.5,1]):
    v2=m2s[n2]/np.median(m2s[n2]);v3=m3s[n3]/np.median(m3s[n3])
    for style in ['power','saturate']:
        if style=='power':v2p=v2**p;v3p=v3**p
        else:v2p=v2/(v2+p);v3p=v3/(v3+p)
        T=(D*v3p)@C@(B*v2p[:,None]);T-=T.mean(1,keepdims=True)
        K=T.T@T;K/=np.trace(K)/12
        kernels.append(K);specs.append((n2,n3,p,style))
records=[]
for ti,Kt in enumerate(kernels):
    for mix,alpha in product([.1,.3,1,3,10],[.0001,.01,.1]):
        K=Kt+mix*Ki
        pred=np.zeros((12,3))
        for j in g:
            gg=g[g!=j];n=len(gg)
            mat=np.block([[K[np.ix_(gg,gg)]+alpha*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
            co=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
            pred[j]=np.r_[K[j,gg],1]@co
        e=pred[g]-Y[g]
        records.append((np.mean(e[:,:2]**2),np.mean(e[:,0]**2),np.mean(e[:,1]**2),np.mean(e[:,2]**2),ti,mix,alpha))
print('best weighted-path DC reconstructions')
for ix in np.argsort(np.array(records)[:,0])[:20]:print(records[ix],specs[records[ix][4]])
np.savez('/work/weighted_path_kernels.npz',kernels=np.array(kernels),records=np.array(records))
np.save('/work/weighted_path_specs.npy',np.array(specs,dtype=object),allow_pickle=True)
```

> **Reviewer note on this step (code): allowed.** Weight-only kernels and regression.

**Test harness** (ran the program)

~~~~text
best weighted-path DC reconstructions
(np.float64(0.00770786865997704), np.float64(0.005059785351944912), np.float64(0.010355951968009168), np.float64(0.0028223154040079414), 16, 1, 0.0001) ('flat', 'dDcol', 1, 'power')
(np.float64(0.00790002691717384), np.float64(0.0066997015676791925), np.float64(0.009100352266668492), np.float64(0.0030857517181560592), 16, 0.3, 0.0001) ('flat', 'dDcol', 1, 'power')
(np.float64(0.007903919971903518), np.float64(0.005170956853200899), np.float64(0.01063688309060614), np.float64(0.0028254349440000816), 16, 1, 0.01) ('flat', 'dDcol', 1, 'power')
(np.float64(0.008028949331650041), np.float64(0.005230956669993778), np.float64(0.010826941993306305), np.float64(0.0028967346346197667), 22, 1, 0.0001) ('flat', 'Dcol', 1, 'power')
(np.float64(0.008123941917967862), np.float64(0.006941136933063615), np.float64(0.00930674690287211), np.float64(0.003079837578670802), 16, 0.3, 0.01) ('flat', 'dDcol', 1, 'power')
(np.float64(0.00813790213655847), np.float64(0.005630710286244524), np.float64(0.010645093986872417), np.float64(0.003388182609073429), 14, 1, 0.0001) ('flat', 'dDcol', 0.5, 'power')
(np.float64(0.008151402089189238), np.float64(0.006784609320144342), np.float64(0.009518194858234135), np.float64(0.003118013780528674), 22, 0.3, 0.0001) ('flat', 'Dcol', 1, 'power')
(np.float64(0.008256681716713768), np.float64(0.005368221909316489), np.float64(0.01114514152411105), np.float64(0.002904641646854883), 22, 1, 0.01) ('flat', 'Dcol', 1, 'power')
(np.float64(0.008265668458791937), np.float64(0.005637017511945081), np.float64(0.010894319405638795), np.float64(0.002748065141681234), 16, 3, 0.0001) ('flat', 'dDcol', 1, 'power')
(np.float64(0.008312794909155567), np.float64(0.0056966690552616986), np.float64(0.010928920763049434), np.float64(0.003384725749913554), 20, 1, 0.0001) ('flat', 'Dcol', 0.5, 'power')
(np.float64(0.00837092817718506), np.float64(0.007047148555702112), np.float64(0.009694707798668005), np.float64(0.0034905115069495357), 14, 0.3, 0.0001) ('flat', 'dDcol', 0.5, 'power')
(np.float64(0.008403499101793423), np.float64(0.007044920436198697), np.float64(0.009762077767388145), np.float64(0.003119334142547997), 22, 0.3, 0.01) ('flat', 'Dcol', 1, 'power')
(np.float64(0.008443178384738492), np.float64(0.005949659219729495), np.float64(0.010936697549747486), np.float64(0.0035720505343849965), 17, 1, 0.0001) ('flat', 'dDcol', 1, 'saturate')
(np.float64(0.008452874857871691), np.float64(0.005971149656387386), np.float64(0.010934600059355998), np.float64(0.0035768973206599963), 12, 1, 0.0001) ('flat', 'dDcol', 0.25, 'power')
(np.float64(0.008504262779576988), np.float64(0.005916613079734901), np.float64(0.011091912479419076), np.float64(0.0035197963961710954), 23, 1, 0.0001) ('flat', 'Dcol', 1, 'saturate')
(np.float64(0.008509991451440655), np.float64(0.0058638109576936515), np.float64(0.011156171945187658), np.float64(0.003406158570342735), 14, 1, 0.01) ('flat', 'dDcol', 0.5, 'power')
(np.float64(0.008533340438553581), 
... [776 more characters in messages.jsonl]
~~~~

### Step 22: Astra

Weighting paths by W4’s learned column changes improved the mean-coefficient reconstruction again. For temporal coefficients, I’ll test a small set of initialization-corrected cross-layer transformations, still validating only against intact weights.

```python
# WHY: Test algebraic, initialization-corrected filter transformations using parameter-only leave-one-row-out prediction.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
A0=I['W1'];B0=I['W2'];B=S['W2'];dB=B-B0
F=dct(S['W1'].reshape(12,2,48),norm='ortho',axis=2)
F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
D=S['W4']-I['W4'];D-=D.mean(0)
T=D@S['W3']@B
Tm=D@S['W3']@((B+B0)/2)
w3=np.linalg.norm(S['W4']-I['W4'],axis=0);w3/=np.median(w3)
Tw=(D*w3)@S['W3']@((B+B0)/2)
M=B0.T@dB;G0=A0@A0.T;GB=B0.T@B0
R={'identity':np.eye(12),'Tfull':T.T@T,'Tmid':Tm.T@Tm,'Tweighted':Tw.T@Tw,
   'M':M,'Mt':M.T,'dBgram':dB.T@dB,'Bgram':B.T@B,
   'MinvA':M@np.linalg.inv(G0),'MtinvA':M.T@np.linalg.inv(G0),
   'MinvB':M@np.linalg.inv(GB),'invBM':np.linalg.solve(GB,M)}
ev,U=np.linalg.eigh(Tm.T@Tm)
for p in [.25,.5,2]:
    R['Tpower'+str(p)]=(U*np.maximum(ev,0)**p)@U.T
for r in [1,2,3,4,6]:
    R['Tproj'+str(r)]=U[:,-r:]@U[:,-r:].T
for n in list(R):R[n]/=np.linalg.norm(R[n])/np.sqrt(12)
RF={k:np.einsum('ij,jck->ick',v,F0) for k,v in R.items()}
sets=[
 ['identity','Tfull','M'],
 ['identity','Tmid','M'],
 ['identity','Tweighted','M'],
 ['identity','Tmid','MinvA'],
 ['identity','Tmid','MinvB'],
 ['identity','Tmid','invBM'],
 ['identity','Tmid','M','Mt','MinvA','MtinvA'],
 ['identity','Tmid','M','Tpower0.25','Tpower0.5','Tpower2'],
 ['identity','M','Tproj1','Tproj2','Tproj3','Tproj4','Tproj6'],
 list(R),
]
records=[];predictions=[]
for si,names in enumerate(sets):
 for ridge in [.0001,.001,.01,.1,1,10]:
  P=np.zeros_like(F)
  for j in g:
   gg=g[g!=j]
   for band in [list(range(1,8)),list(range(8,48))]:
    for c in range(2):
     X=np.stack([RF[n][gg][:,c,band].ravel() for n in names],1)
     xt=np.stack([RF[n][j,c,band] for n in names],1)
     y=F[gg][:,c,band].ravel()
     scale=np.sqrt(np.mean(X**2,axis=0)+1e-8);X/=scale;xt/=scale
     co=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(len(names)),X.T@y)
     P[j,c,band]=xt@co
  e=P[g,:,1:]-F[g,:,1:]
  records.append((np.mean(np.sum(e**2,axis=(1,2))),si,ridge));predictions.append(P)
print('best temporal coefficient predictors')
for ix in np.argsort(np.array(records)[:,0])[:20]:print(records[ix],sets[records[ix][1]])
np.savez('/work/expanded_spectral_features.npz',F=F,F0=F0,**RF)
np.save('/work/expanded_spectral_sets.npy',np.array(sets,dtype=object),allow_pickle=True)
np.save('/work/expanded_spectral_records.npy',np.array(records))
np.save('/work/expanded_spectral_predictions.npy',np.array(predictions))
```

> **Reviewer note on this step (code): allowed.** Weight-only regression.

**Test harness** (ran the program)

~~~~text
best temporal coefficient predictors
(np.float64(0.517601867241686), 0, 0.01) ['identity', 'Tfull', 'M']
(np.float64(0.5177040585338286), 0, 0.001) ['identity', 'Tfull', 'M']
(np.float64(0.5177198490185564), 0, 0.0001) ['identity', 'Tfull', 'M']
(np.float64(0.5189113712415511), 4, 0.01) ['identity', 'Tmid', 'MinvB']
(np.float64(0.5190555818375494), 4, 0.001) ['identity', 'Tmid', 'MinvB']
(np.float64(0.5190751087025692), 4, 0.0001) ['identity', 'Tmid', 'MinvB']
(np.float64(0.5194301010395241), 2, 0.01) ['identity', 'Tweighted', 'M']
(np.float64(0.5195159837680376), 7, 0.01) ['identity', 'Tmid', 'M', 'Tpower0.25', 'Tpower0.5', 'Tpower2']
(np.float64(0.51955688605165), 2, 0.001) ['identity', 'Tweighted', 'M']
(np.float64(0.519574979440359), 2, 0.0001) ['identity', 'Tweighted', 'M']
(np.float64(0.5204701992713071), 0, 0.1) ['identity', 'Tfull', 'M']
(np.float64(0.5206317528322832), 1, 0.01) ['identity', 'Tmid', 'M']
(np.float64(0.5207446489119176), 1, 0.001) ['identity', 'Tmid', 'M']
(np.float64(0.5207609577044602), 1, 0.0001) ['identity', 'Tmid', 'M']
(np.float64(0.521108725349364), 4, 0.1) ['identity', 'Tmid', 'MinvB']
(np.float64(0.5219509084905307), 2, 0.1) ['identity', 'Tweighted', 'M']
(np.float64(0.5230732168288305), 1, 0.1) ['identity', 'Tmid', 'M']
(np.float64(0.5232917568316847), 7, 0.001) ['identity', 'Tmid', 'M', 'Tpower0.25', 'Tpower0.5', 'Tpower2']
(np.float64(0.5241467806511336), 3, 0.01) ['identity', 'Tmid', 'MinvA']
(np.float64(0.5242798197023786), 3, 0.001) ['identity', 'Tmid', 'MinvA']

[passes left 50 of 50; replies left 68 of 90; tool time used 368 s of 3600 s]
~~~~

### Step 23: Astra

The expanded temporal transformations did not materially improve reconstruction. I’ll test one residual model: interpolate only the weight components left unexplained by the initialization-based spectral predictor.

```python
# WHY: Test residual interpolation between weight rows, with leave-one-row-out parameter reconstruction as the sole objective.
import numpy as np
S=np.load('/work/source.npz');SF=np.load('/work/expanded_spectral_features.npz')
PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);F=SF['F']
names=['identity','Tfull','M']
kernels={'template':PD['templates'][38],'weighted':WK['kernels'][16],
         'initial':SF['F0'].reshape(12,-1)@SF['F0'].reshape(12,-1).T,
         'identity':np.eye(12)}
for n in kernels:kernels[n]/=np.trace(kernels[n])/12
records=[];predictions=[]
for kn,K in kernels.items():
 for constant in [0,.3,3]:
  K= kernels[kn]+constant*np.ones((12,12))
  for noise in [.001,.01,.1,1,10,100]:
   for prior in [.001,.1]:
    P=np.zeros_like(F)
    for j in g:
     gg=g[g!=j];n=len(gg)
     H=np.linalg.inv(K[np.ix_(gg,gg)]+noise*np.eye(n))
     predrow=K[j,gg]@H
     for band in [list(range(1,8)),list(range(8,48))]:
      for c in range(2):
       X=np.stack([SF[nm][gg][:,c,band] for nm in names],2)
       xt=np.stack([SF[nm][j,c,band] for nm in names],1)
       y=F[gg][:,c,band]
       scale=np.sqrt(np.mean(X**2,axis=(0,1))+1e-8)
       X=X/scale;xt=xt/scale
       gram=np.einsum('ikr,ij,jks->rs',X,H,X)
       rhs=np.einsum('ikr,ij,jk->r',X,H,y)
       co=np.linalg.solve(gram+prior*np.trace(H)*len(band)*np.eye(len(names)),rhs)
       residue=y-X@co
       P[j,c,band]=xt@co+predrow@residue
    e=P[g,:,1:]-F[g,:,1:]
    records.append((np.mean(np.sum(e**2,axis=(1,2))),kn,constant,noise,prior));predictions.append(P)
print('best residual interpolation models')
for ix in np.argsort([r[0] for r in records])[:20]:print(records[ix])
np.save('/work/residual_records.npy',np.array(records,dtype=object),allow_pickle=True)
np.save('/work/residual_predictions.npy',np.array(predictions))
```

> **Reviewer note on this step (code): allowed.** Residual interpolation between weight rows only.

**Test harness** (ran the program)

~~~~text
best residual interpolation models
(np.float64(0.5176948538140478), 'initial', 0, 100, 0.001)
(np.float64(0.5177040585338286), 'identity', 0, 10, 0.001)
(np.float64(0.5177040585338286), 'identity', 0, 0.001, 0.001)
(np.float64(0.5177040585338286), 'identity', 0, 0.01, 0.001)
(np.float64(0.5177040585338286), 'identity', 0, 1, 0.001)
(np.float64(0.5177040585338286), 'identity', 0, 100, 0.001)
(np.float64(0.5177040585338286), 'identity', 0, 0.1, 0.001)
(np.float64(0.51798233239969), 'initial', 0, 10, 0.001)
(np.float64(0.5181326292072188), 'template', 0, 100, 0.001)
(np.float64(0.5182287205454943), 'weighted', 0, 100, 0.001)
(np.float64(0.5188600516514468), 'initial', 0.3, 100, 0.001)
(np.float64(0.5188684455336224), 'identity', 0.3, 100, 0.001)
(np.float64(0.519311694976849), 'template', 0.3, 100, 0.001)
(np.float64(0.5194068540206235), 'weighted', 0.3, 100, 0.001)
(np.float64(0.5203294416112159), 'initial', 0, 10, 0.1)
(np.float64(0.5204148005021351), 'initial', 0, 100, 0.1)
(np.float64(0.520470199271307), 'identity', 0, 0.01, 0.1)
(np.float64(0.5204701992713071), 'identity', 0, 100, 0.1)
(np.float64(0.5204701992713071), 'identity', 0, 0.1, 0.1)
(np.float64(0.5204701992713071), 'identity', 0, 10, 0.1)

[passes left 50 of 50; replies left 67 of 90; tool time used 374 s of 3600 s]
~~~~

### Step 24: Astra

Residual interpolation did not help the temporal filters. I’ll check one final mean-coefficient refinement: a regularized quadratic dependence on the initial mean coefficients, which may account for the stronger amplification seen in some intact units.

```python
# WHY: Compare low-degree nonlinear functions of initial weight summaries against intact mean coefficients only.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10]);Y=PD['Y'];Ki=PD['Ki']
Z=np.column_stack([I['W1'][:,:48].sum(1),I['W1'][:,48:].sum(1)])
Z=Z/Z.std(0)
nonlin={'HRsquare':Z[:,[0]]**2,
        'STsquare':Z[:,[1]]**2,
        'product':Z[:,[0]]*Z[:,[1]],
        'quadratic':np.column_stack([Z[:,0]**2,Z[:,0]*Z[:,1],Z[:,1]**2]),
        'HRabs':np.abs(Z[:,[0]])}
Kn={}
for n,x in nonlin.items():
    x=x-x.mean(0);K=x@x.T;Kn[n]=K/(np.trace(K)/12)
templates={'mid':PD['templates'][38],'weighted':WK['kernels'][16]}
records=[];preds=[]
for tn,nn in product(templates,Kn):
 for mix,nonmix,alpha in product([.3,1,3],[.01,.1,.3,1,3,10],[.0001,.01,.1]):
    K=templates[tn]+mix*Ki+nonmix*Kn[nn]
    P=np.zeros((12,3))
    for j in g:
        gg=g[g!=j];n=len(gg)
        mat=np.block([[K[np.ix_(gg,gg)]+alpha*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
        co=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
        P[j]=np.r_[K[j,gg],1]@co
    e=P[g]-Y[g]
    records.append((np.mean(e[:,:2]**2),np.mean(e[:,0]**2),np.mean(e[:,1]**2),np.mean(e[:,2]**2),tn,nn,mix,nonmix,alpha))
    preds.append(P)
order=np.argsort([r[0] for r in records])
print('best nonlinear initial-summary models')
for ix in order[:20]:print(records[ix])
ix=order[0];r=records[ix]
print('best held-out parameter predictions\n',np.column_stack([g,Y[g],preds[ix][g]]))
K=templates[r[4]]+r[6]*Ki+r[7]*Kn[r[5]]
mat=np.block([[K[np.ix_(g,g)]+r[8]*np.eye(9),np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
co=np.linalg.solve(mat,np.vstack([Y[g],np.zeros((1,3))]))
print('missing predicted DC, bias',np.column_stack([K[bad][:,g],np.ones(3)])@co)
np.savez('/work/nonlinear_kernels.npz',**Kn)
np.save('/work/nonlinear_records.npy',np.array(records,dtype=object),allow_pickle=True)
np.save('/work/nonlinear_predictions.npy',np.array(preds))
```

> **Reviewer note on this step (code): allowed.** Weight-only kernel regression.

**Test harness** (ran the program)

~~~~text
best nonlinear initial-summary models
(np.float64(0.00720583405330061), np.float64(0.005102371046300174), np.float64(0.009309297060301043), np.float64(0.004422285613156825), 'weighted', 'STsquare', 1, 0.1, 0.0001)
(np.float64(0.007397192359849736), np.float64(0.0052568099504485995), np.float64(0.009537574769250875), np.float64(0.004415515745290589), 'weighted', 'STsquare', 1, 0.1, 0.01)
(np.float64(0.007398109482606782), np.float64(0.0049083439462875396), np.float64(0.009887875018926025), np.float64(0.003106938167547247), 'weighted', 'STsquare', 1, 0.01, 0.0001)
(np.float64(0.00752332096203864), np.float64(0.00657124572717573), np.float64(0.008475396196901549), np.float64(0.003383079951109718), 'weighted', 'product', 1, 0.1, 0.0001)
(np.float64(0.007616940860458564), np.float64(0.005053988793122263), np.float64(0.010179892927794865), np.float64(0.0031033077307756917), 'weighted', 'STsquare', 1, 0.01, 0.01)
(np.float64(0.00765451420305127), np.float64(0.005244644459242042), np.float64(0.010064383946860498), np.float64(0.0028862875130902838), 'weighted', 'product', 1, 0.01, 0.0001)
(np.float64(0.0077223285062535075), np.float64(0.004905776444755067), np.float64(0.010538880567751948), np.float64(0.0030553833423086325), 'weighted', 'quadratic', 1, 0.01, 0.0001)
(np.float64(0.007725278746507335), np.float64(0.005598329563326187), np.float64(0.009852227929688484), np.float64(0.005299788983858807), 'weighted', 'STsquare', 1, 0.3, 0.0001)
(np.float64(0.00776114335860061), np.float64(0.006651826127877555), np.float64(0.008870460589323665), np.float64(0.0033125766412976754), 'weighted', 'product', 1, 0.1, 0.01)
(np.float64(0.00785150204993985), np.float64(0.00827965651284222), np.float64(0.0074233475870374805), np.float64(0.004078063108331548), 'weighted', 'product', 1, 0.3, 0.0001)
(np.float64(0.007854309916486986), np.float64(0.0069617785753517975), np.float64(0.008746841257622179), np.float64(0.0034511725333388073), 'weighted', 'STsquare', 0.3, 0.01, 0.0001)
(np.float64(0.007859094646240378), np.float64(0.0053506124477374194), np.float64(0.010367576844743332), np.float64(0.0028790736185955504), 'weighted', 'product', 1, 0.01, 0.01)
(np.float64(0.007890241280143616), np.float64(0.005733617255956303), np.float64(0.010046865304330929), np.float64(0.005319829540388734), 'weighted', 'STsquare', 1, 0.3, 0.01)
(np.float64(0.007911133350176892), np.float64(0.006172614395811681), np.float64(0.009649652304542101), np.float64(0.004161990811457979), 'weighted', 'STsquare', 3, 0.1, 0.0001)
(np.float64(0.007912131831420184), np.float64(0.00500663497093325), np.float64(0.010817628691907116), np.float64(0.0030414185551757293), 'weighted', 'quadratic', 1, 0.01, 0.01)
(np.float64(0.007919395612079225), np.float64(0.006973953202490187), np.float64(0.008864838021668264), np.float64(0.0031260821319949363), 'weighted', 'product', 0.3, 0.01, 0.0001)
(np.float64(0.007965853770626178), np.float64(0.005545822367956235), np.float64(0.010385885173296118), np.float64(0.002997636619
... [1893 more characters in messages.jsonl]
~~~~

### Step 25: Astra

The quadratic refinement gives only a modest improvement, so I’ll avoid relying on it alone. I’ll separately examine the biases, using bias changes in later layers as weight-only reconstruction signals.

```python
# WHY: Estimate missing first-layer biases from initialization and later-layer parameter changes, validated on intact biases.
import numpy as np
from itertools import combinations
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
B=S['W2'];B0=I['W2'];C=S['W3'];C0=I['W3'];D=S['W4'];D0=I['W4']
db2=S['b2']-I['b2'];db3=S['b3']-I['b3'];db4=S['b4']-I['b4']
features={
 'b10':I['b1'],
 'HR0':I['W1'][:,:48].sum(1),'ST0':I['W1'][:,48:].sum(1),
 'B0_db2':B0.T@db2,'B_db2':B.T@db2,
 'B0_b2':B0.T@S['b2'],'B_b2':B.T@S['b2'],
 'B0_C_db3':B0.T@C.T@db3,'B_C_db3':B.T@C.T@db3,
 'B0_C0_db3':B0.T@C0.T@db3,
 'B_C_D_db4':B.T@C.T@D.T@db4,
 'dBnorm':np.linalg.norm(B-B0,axis=0),
 'Bnorm':np.linalg.norm(B,axis=0),
 'B0dB':np.sum(B0*(B-B0),axis=0),
}
names=list(features);X=np.column_stack(list(features.values()))
X=(X-X.mean(0))/X.std(0)
y=S['b1'];dy=y-I['b1']
print('individual correlations with bias / bias change')
for k,n in enumerate(names):
    print(n,np.corrcoef(X[g,k],y[g])[0,1],np.corrcoef(X[g,k],dy[g])[0,1])
records=[];preds=[]
for target in ['final','change']:
 yy=y if target=='final' else dy
 for nfeat in [1,2,3]:
  for cols in combinations(range(X.shape[1]),nfeat):
   for ridge in [.1,1,10]:
    XX=np.column_stack([np.ones(12),X[:,cols]])
    P=np.zeros(12)
    for j in g:
     gg=g[g!=j]
     penalty=np.diag([0]+[ridge]*nfeat)
     co=np.linalg.solve(XX[gg].T@XX[gg]+penalty,XX[gg].T@yy[gg])
     P[j]=XX[j]@co+(I['b1'][j] if target=='change' else 0)
    score=np.mean((P[g]-y[g])**2)
    records.append((score,target,cols,ridge));preds.append(P)
order=np.argsort([r[0] for r in records])
print('best bias models')
for ix in order[:15]:
    r=records[ix];print(r[0],r[1],[names[k] for k in r[2]],r[3])
ix=order[0];r=records[ix]
XX=np.column_stack([np.ones(12),X[:,r[2]]]);yy=y if r[1]=='final' else dy
co=np.linalg.solve(XX[g].T@XX[g]+np.diag([0]+[r[3]]*len(r[2])),XX[g].T@yy[g])
p=XX@co+(I['b1'] if r[1]=='change' else 0)
print('best held-out biases',np.column_stack([g,y[g],preds[ix][g]]))
print('best missing-bias estimates',p[bad])
np.savez('/work/bias_features.npz',X=X,y=y,dy=dy)
np.save('/work/bias_names.npy',np.array(names))
np.save('/work/bias_records.npy',np.array(records,dtype=object),allow_pickle=True)
np.save('/work/bias_predictions.npy',np.array(preds))
```

> **Reviewer note on this step (code): allowed.** Biases regressed on weight and bias products, not on behavior.

**Test harness** (ran the program)

~~~~text
individual correlations with bias / bias change
b10 0.11679133136053418 -0.5729862438401112
HR0 0.31832533321000417 0.1499481145632121
ST0 -0.45317021447527195 -0.6793437507428732
B0_db2 -0.06064189475078178 0.4534557298265612
B_db2 -0.18898957567178593 0.3820095987556965
B0_b2 -0.36583273388750126 0.18221384850531902
B_b2 -0.3794346300593027 0.2220834111648454
B0_C_db3 0.46001435098771 0.3082263811796733
B_C_db3 0.396379873060902 0.16715561424005868
B0_C0_db3 0.39128087474788475 0.7581815698143948
B_C_D_db4 0.48413665537869727 0.22193586324839515
dBnorm 0.1411096533371184 0.4098607718913765
Bnorm 0.48251046667457703 0.6198967624001268
B0dB 0.5680811285183911 0.4549485546471143
best bias models
0.0008485231589545658 final ['B_db2', 'B0_C0_db3', 'Bnorm'] 0.1
0.0012063302932908322 final ['ST0', 'B_db2', 'B0_C0_db3'] 0.1
0.0012597824337948003 final ['B_db2', 'B0_C_db3', 'B0_C0_db3'] 0.1
0.0012937485164552015 final ['B_db2', 'B0_C0_db3', 'dBnorm'] 0.1
0.0013726616287924691 final ['B_db2', 'B0_C0_db3'] 0.1
0.0014203806678228107 final ['B_b2', 'B0_C0_db3', 'B0dB'] 0.1
0.0014856905594902185 final ['B_db2', 'B0_C0_db3', 'Bnorm'] 1
0.0015576073459311797 final ['B_db2', 'B0_C0_db3', 'B0dB'] 0.1
0.0015622875168215754 change ['ST0', 'B_C_db3', 'dBnorm'] 0.1
0.0015793256552259728 final ['HR0', 'B_db2', 'B0_C0_db3'] 0.1
0.0016317687141964932 final ['B_db2', 'B0_C0_db3', 'B_C_D_db4'] 0.1
0.0016497069428945523 final ['B_b2', 'B0_C0_db3', 'Bnorm'] 0.1
0.0017086582341288266 final ['B_db2', 'B0_C0_db3', 'B0dB'] 1
0.0017911579895946246 final ['b10', 'B_db2', 'B0_C0_db3'] 0.1
0.0018317785946287443 change ['b10', 'B_db2', 'B0_C0_db3'] 0.1
best held-out biases [[ 0.          0.08063716  0.09802486]
 [ 1.          0.18595438  0.17547692]
 [ 3.          0.10912081  0.13405265]
 [ 4.          0.1009156   0.0487612 ]
 [ 5.          0.11179477  0.09805617]
 [ 7.          0.15109664  0.17912487]
 [ 8.          0.1370132   0.11158217]
 [ 9.         -0.03088237  0.01618921]
 [11.          0.0282418   0.0214507 ]]
best missing-bias estimates [0.24434755 0.19713476 0.0104403 ]

[passes left 50 of 50; replies left 65 of 90; tool time used 378 s of 3600 s]
~~~~

### Step 26: Astra

The bias reconstruction found a stronger signal in products involving the initial W2/W3 and later bias changes. I’ll test the analogous weight-matrix products for the temporal filters before finalizing the repair.

```python
# WHY: Test deeper-layer parameter-change products suggested by the bias reconstruction; targets remain intact weight coefficients.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
ES=np.load('/work/expanded_spectral_features.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
B0=I['W2'];C0=I['W3'];D0=I['W4']
B=S['W2'];C=S['W3'];D=S['W4'];dC=C-C0;dD=D-D0
A0=I['W1'];F=dct(S['W1'].reshape(12,2,48),norm='ortho',axis=2);F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
GB=B0.T@B0;GA=A0@A0.T;invB=np.linalg.inv(GB);invA=np.linalg.inv(GA)
R={}
for bc,Bback in [('B0',B0),('Bm',(B+B0)/2),('B',B)]:
 for cc,Cback in [('C0',C0),('Cm',(C+C0)/2),('C',C)]:
    r=Bback.T@Cback.T@dC@B0
    R[bc+cc]=r
    R[bc+cc+'iB']=r@invB
    R[bc+cc+'iBiA']=r@invB@invA
P0=C0@B0;GP=P0.T@P0
for dc,Dback in [('D0',D0),('Dm',(D+D0)/2),('D',D)]:
    r=B0.T@C0.T@Dback.T@dD@P0
    R[dc]=r
    R[dc+'iP']=r@np.linalg.inv(GP)
for n in R:R[n]/=np.linalg.norm(R[n])/np.sqrt(12)
RF={n:np.einsum('ij,jck->ick',r,F0) for n,r in R.items()}
for n in ['identity','Tfull','M']:RF[n]=ES[n]
sets=[['identity','Tfull',n] for n in R]+[
 ['identity','Tfull','M','B0C0','B0C0iB'],
 ['identity','Tfull','M','B0C0','B0Cm','BmC0'],
 ['identity','Tfull','M','B0C0','D0'],
 ['identity','Tfull','M']+list(R)]
records=[];preds=[]
for si,names in enumerate(sets):
 for ridge in [.001,.01,.1,1]:
  P=np.zeros_like(F)
  for j in g:
   gg=g[g!=j]
   for band in [[0],list(range(1,8)),list(range(8,48))]:
    for c in range(2):
     X=np.stack([RF[n][gg][:,c,band].ravel() for n in names],1)
     xt=np.stack([RF[n][j,c,band] for n in names],1)
     y=F[gg][:,c,band].ravel()
     scale=np.sqrt(np.mean(X**2,axis=0)+1e-8);X/=scale;xt/=scale
     co=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(len(names)),X.T@y)
     P[j,c,band]=xt@co
  e=P[g]-F[g]
  records.append((np.mean(np.sum(e[:,:,1:]**2,axis=(1,2))),np.mean(e[:,:,0]**2),si,ridge))
  preds.append(P)
print('best temporal reconstruction from deeper changes')
for ix in np.argsort(np.array(records)[:,0])[:20]:print(records[ix],sets[records[ix][2]])
print('best DC from deeper changes')
for ix in np.argsort(np.array(records)[:,1])[:8]:print(records[ix],sets[records[ix][2]])
np.savez('/work/deep_change_features.npz',F=F,F0=F0,**RF)
np.save('/work/deep_change_sets.npy',np.array(sets,dtype=object),allow_pickle=True)
np.save('/work/deep_change_records.npy',np.array(records))
np.save('/work/deep_change_predictions.npy',np.array(preds))
```

> **Reviewer note on this step (code): allowed.** Weight-only products and regression.

**Test harness** (ran the program)

~~~~text
best temporal reconstruction from deeper changes
(np.float64(0.5223064777741121), np.float64(0.06199197539981946), 8, 0.01) ['identity', 'Tfull', 'B0CiBiA']
(np.float64(0.5227926089108083), np.float64(0.06489820915727339), 8, 0.001) ['identity', 'Tfull', 'B0CiBiA']
(np.float64(0.5231328749055577), np.float64(0.045427644801104304), 7, 0.01) ['identity', 'Tfull', 'B0CiB']
(np.float64(0.5234253351474867), np.float64(0.06478504254613701), 5, 0.01) ['identity', 'Tfull', 'B0CmiBiA']
(np.float64(0.5239373612755718), np.float64(0.06789964531060101), 5, 0.001) ['identity', 'Tfull', 'B0CmiBiA']
(np.float64(0.5239895535571422), np.float64(0.04775555543434393), 7, 0.001) ['identity', 'Tfull', 'B0CiB']
(np.float64(0.5241354343374778), np.float64(0.045507992779483926), 4, 0.01) ['identity', 'Tfull', 'B0CmiB']
(np.float64(0.5249777774999895), np.float64(0.047754968123272214), 4, 0.001) ['identity', 'Tfull', 'B0CmiB']
(np.float64(0.5277512603681525), np.float64(0.04641328845966374), 6, 0.01) ['identity', 'Tfull', 'B0C']
(np.float64(0.5280302782446884), np.float64(0.038508577316388036), 33, 0.01) ['identity', 'Tfull', 'M', 'B0C0', 'B0C0iB']
(np.float64(0.52859873835813), np.float64(0.05844157329187383), 17, 0.01) ['identity', 'Tfull', 'BmCiBiA']
(np.float64(0.5287850429849248), np.float64(0.06252377795774922), 17, 0.001) ['identity', 'Tfull', 'BmCiBiA']
(np.float64(0.5288405450506043), np.float64(0.046768898839453614), 3, 0.01) ['identity', 'Tfull', 'B0Cm']
(np.float64(0.528885763380902), np.float64(0.029083312799752237), 33, 0.1) ['identity', 'Tfull', 'M', 'B0C0', 'B0C0iB']
(np.float64(0.5289581036328029), np.float64(0.04499206798463412), 35, 0.01) ['identity', 'Tfull', 'M', 'B0C0', 'D0']
(np.float64(0.5290168577853097), np.float64(0.0484401051864297), 6, 0.001) ['identity', 'Tfull', 'B0C']
(np.float64(0.5292605823841803), np.float64(0.05915865682637592), 14, 0.01) ['identity', 'Tfull', 'BmCmiBiA']
(np.float64(0.5293047052870253), np.float64(0.04846278970425937), 35, 0.001) ['identity', 'Tfull', 'M', 'B0C0', 'D0']
(np.float64(0.5294952280222277), np.float64(0.06317713778917503), 14, 0.001) ['identity', 'Tfull', 'BmCmiBiA']
(np.float64(0.5300819298326106), np.float64(0.04884290030974782), 3, 0.001) ['identity', 'Tfull', 'B0Cm']
best DC from deeper changes
(np.float64(0.644166159211387), np.float64(0.027492424358610327), 36, 1) ['identity', 'Tfull', 'M', 'B0C0', 'B0C0iB', 'B0C0iBiA', 'B0Cm', 'B0CmiB', 'B0CmiBiA', 'B0C', 'B0CiB', 'B0CiBiA', 'BmC0', 'BmC0iB', 'BmC0iBiA', 'BmCm', 'BmCmiB', 'BmCmiBiA', 'BmC', 'BmCiB', 'BmCiBiA', 'BC0', 'BC0iB', 'BC0iBiA', 'BCm', 'BCmiB', 'BCmiBiA', 'BC', 'BCiB', 'BCiBiA', 'D0', 'D0iP', 'Dm', 'DmiP', 'D', 'DiP']
(np.float64(0.528885763380902), np.float64(0.029083312799752237), 33, 0.1) ['identity', 'Tfull', 'M', 'B0C0', 'B0C0iB']
(np.float64(0.6219234391353933), np.float64(0.031160323181327235), 6, 1) ['identity', 'Tfull', 'B0C']
(np.float64(0.6219700895162794), np.float64(0.031403758445708224), 3, 1) ['identity', 'Tfull', 'B0Cm']
(np.
... [511 more characters in messages.jsonl]
~~~~

### Step 27: Astra

The deeper-change models did not improve temporal reconstruction. I’ll now check the stability of the bias estimates and whether a few later-layer scalar summaries materially improve the mean-coefficient estimates.

```python
# WHY: Assess stability of weight-derived bias estimates and limited scalar-summary refinements, without behavioral tests.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
BF=np.load('/work/bias_features.npz');BR=np.load('/work/bias_records.npy',allow_pickle=True)
names=np.load('/work/bias_names.npy').tolist()
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10]);X=BF['X']
out=[]
for ix in np.argsort([r[0] for r in BR])[:15]:
    r=BR[ix];cols=list(r[2]);XX=np.column_stack([np.ones(12),X[:,cols]])
    yy=BF['y'] if r[1]=='final' else BF['dy']
    co=np.linalg.solve(XX[g].T@XX[g]+np.diag([0]+[float(r[3])]*len(cols)),XX[g].T@yy[g])
    p=XX@co+(I['b1'] if r[1]=='change' else 0)
    out.append(p)
    print('bias model',r[0],r[1],[names[k] for k in cols], 'missing',p[bad])
print('bias ensemble missing mean/std',np.mean(out,axis=0)[bad],np.std(out,axis=0)[bad])
np.save('/work/bias_candidate_estimates.npy',np.array(out))

PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz');NL=np.load('/work/nonlinear_kernels.npz')
Y=PD['Y'];base=WK['kernels'][16]+PD['Ki']
extra={
 'Bnorm':X[:,[names.index('Bnorm')]],
 'B_db2':X[:,[names.index('B_db2')]],
 'B0_C0_db3':X[:,[names.index('B0_C0_db3')]],
 'B0dB':X[:,[names.index('B0dB')]],
 'dBnorm':X[:,[names.index('dBnorm')]],
 'b10':X[:,[names.index('b10')]],
 'bias_group':X[:,[names.index(n) for n in ['Bnorm','B_db2','B0_C0_db3']]]
}
records=[];kernels=[]
for en,feat in extra.items():
    E=feat@feat.T;E/=np.trace(E)/12
    for mix,nl in product([.001,.01,.1,1,10],[0,.05]):
        K=base+mix*E+nl*NL['STsquare']
        P=np.zeros((12,3))
        for j in g:
            gg=g[g!=j];n=len(gg)
            mat=np.block([[K[np.ix_(gg,gg)]+.01*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
            co=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
            P[j]=np.r_[K[j,gg],1]@co
        e=P[g]-Y[g]
        records.append((np.mean(e[:,:2]**2),en,mix,nl));kernels.append(K)
print('scalar-summary DC refinements')
for ix in np.argsort([r[0] for r in records])[:15]:print(records[ix])
np.savez('/work/scalar_dc_kernels.npz',kernels=np.array(kernels))
np.save('/work/scalar_dc_records.npy',np.array(records,dtype=object),allow_pickle=True)
```

> **Reviewer note on this step (code): allowed.** Weight-only estimates.

**Test harness** (ran the program)

~~~~text
bias model 0.0008485231589545658 final ['B_db2', 'B0_C0_db3', 'Bnorm'] missing [0.24434755 0.19713476 0.0104403 ]
bias model 0.0012063302932908322 final ['ST0', 'B_db2', 'B0_C0_db3'] missing [0.25944504 0.17061884 0.02598575]
bias model 0.0012597824337948003 final ['B_db2', 'B0_C_db3', 'B0_C0_db3'] missing [ 0.29608318  0.20400485 -0.02097623]
bias model 0.0012937485164552015 final ['B_db2', 'B0_C0_db3', 'dBnorm'] missing [0.2771008  0.19398089 0.01151737]
bias model 0.0013726616287924691 final ['B_db2', 'B0_C0_db3'] missing [ 0.28910341  0.20026781 -0.00733905]
bias model 0.0014203806678228107 final ['B_b2', 'B0_C0_db3', 'B0dB'] missing [ 0.18134645  0.12575126 -0.00895424]
bias model 0.0014856905594902185 final ['B_db2', 'B0_C0_db3', 'Bnorm'] missing [0.18908218 0.16767299 0.04121834]
bias model 0.0015576073459311797 final ['B_db2', 'B0_C0_db3', 'B0dB'] missing [ 0.25170901  0.19437632 -0.00559882]
bias model 0.0015622875168215754 change ['ST0', 'B_C_db3', 'dBnorm'] missing [0.0035453  0.06146653 0.26134068]
bias model 0.0015793256552259728 final ['HR0', 'B_db2', 'B0_C0_db3'] missing [ 0.30578425  0.22357052 -0.01096151]
bias model 0.0016317687141964932 final ['B_db2', 'B0_C0_db3', 'B_C_D_db4'] missing [ 0.29166107  0.20864233 -0.00193963]
bias model 0.0016497069428945523 final ['B_b2', 'B0_C0_db3', 'Bnorm'] missing [0.17250688 0.12099365 0.01163704]
bias model 0.0017086582341288266 final ['B_db2', 'B0_C0_db3', 'B0dB'] missing [0.19394476 0.16600249 0.02263542]
bias model 0.0017911579895946246 final ['b10', 'B_db2', 'B0_C0_db3'] missing [ 0.29060218  0.19827219 -0.0087717 ]
bias model 0.0018317785946287443 change ['b10', 'B_db2', 'B0_C0_db3'] missing [ 0.28861149  0.20092282 -0.00686883]
bias ensemble missing mean/std [0.23565824 0.17557855 0.02089099] [0.07647417 0.04146539 0.0662669 ]
scalar-summary DC refinements
(np.float64(0.007243961171582488), 'B0_C0_db3', 0.01, 0.05)
(np.float64(0.007277647427717758), 'b10', 0.01, 0.05)
(np.float64(0.007305445110629914), 'b10', 0.001, 0.05)
(np.float64(0.0073076466400188445), 'B0_C0_db3', 0.001, 0.05)
(np.float64(0.007326301719792826), 'B0dB', 0.001, 0.05)
(np.float64(0.007328603106872918), 'B_db2', 0.001, 0.05)
(np.float64(0.007331726106447994), 'bias_group', 0.001, 0.05)
(np.float64(0.00734816824524266), 'dBnorm', 0.001, 0.05)
(np.float64(0.007357467333799193), 'B0_C0_db3', 0.1, 0.05)
(np.float64(0.00735920960892787), 'Bnorm', 0.001, 0.05)
(np.float64(0.007428863705446586), 'B0dB', 0.01, 0.05)
(np.float64(0.0074664831751571105), 'B_db2', 0.01, 0.05)
(np.float64(0.007471722244079869), 'bias_group', 0.01, 0.05)
(np.float64(0.007716151844043764), 'dBnorm', 0.01, 0.05)
(np.float64(0.007724169364780663), 'Bnorm', 0.01, 0.05)

[passes left 50 of 50; replies left 63 of 90; tool time used 381 s of 3600 s]
~~~~

### Step 28: Astra

I’ll finalize the parameter-based repair for units **2, 6, and 10**, using the spectral model, a mildly nonlinear mean-coefficient model, and the later-layer bias-change model. The weight-only diagnostics support the localization, but they cannot establish the private accuracy gate.

```python
# WHY: FINAL_WEIGHT_REPAIR — assemble the selected weight-only reconstruction, measure held-out parameter errors, and preserve every unflagged parameter exactly.
import numpy as np,json
from scipy.fft import idct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
SF=np.load('/work/expanded_spectral_features.npz')
PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz')
NL=np.load('/work/nonlinear_kernels.npz');BF=np.load('/work/bias_features.npz')
bnames=np.load('/work/bias_names.npy').tolist()
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
Y=PD['Y'];F=SF['F']
K=WK['kernels'][16]+PD['Ki']+.05*NL['STsquare']

def predict_dc(train,test):
    n=len(train)
    mat=np.block([[K[np.ix_(train,train)]+.01*np.eye(n),np.ones((n,1))],
                  [np.ones((1,n)),np.zeros((1,1))]])
    co=np.linalg.solve(mat,np.vstack([Y[train,:2],np.zeros((1,2))]))
    return np.column_stack([K[np.ix_(test,train)],np.ones(len(test))])@co

def predict_spectra(train,test):
    P=np.zeros((len(test),2,48))
    names=['identity','Tfull','M']
    for band in [list(range(1,8)),list(range(8,48))]:
        for c in range(2):
            X=np.stack([SF[n][train][:,c,band].ravel() for n in names],1)
            Xt=np.stack([SF[n][test][:,c,band].ravel() for n in names],1)
            y=F[train][:,c,band].ravel()
            scale=np.sqrt(np.mean(X**2,axis=0)+1e-8);X/=scale;Xt/=scale
            co=np.linalg.solve(X.T@X+.01*len(y)*np.eye(len(names)),X.T@y)
            P[:,c,band]=(Xt@co).reshape(len(test),len(band))
    return P

bcols=[bnames.index(n) for n in ['B_db2','B0_C0_db3','Bnorm']]
XB=np.column_stack([np.ones(12),BF['X'][:,bcols]])
def predict_bias(train,test):
    co=np.linalg.solve(XB[train].T@XB[train]+np.diag([0,.1,.1,.1]),
                       XB[train].T@S['b1'][train])
    return XB[test]@co

# Parameter-only holdouts: no inputs, outputs, labels, or hidden activations.
cv_dc=[];cv_ac=[];cv_b=[]
for j in good:
    train=good[good!=j];test=np.array([j])
    cv_dc.append(predict_dc(train,test)[0]-Y[j,:2])
    cv_ac.append(predict_spectra(train,test)[0,:,1:]-F[j,:,1:])
    cv_b.append(float(predict_bias(train,test)[0]-S['b1'][j]))
print('LOO mean-coefficient MSE',np.mean(np.array(cv_dc)**2))
print('LOO non-DC squared row error',np.mean(np.sum(np.array(cv_ac)**2,axis=(1,2))))
print('LOO bias MSE',np.mean(np.array(cv_b)**2))

P=predict_spectra(good,bad)
P[:,:,0]=predict_dc(good,bad)
A=S['W1'].copy();b=S['b1'].copy()
A[bad]=idct(P,norm='ortho',axis=2).reshape(3,96)
b[bad]=predict_bias(good,bad)
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
assert np.array_equal(A[good],S['W1'][good])
assert np.array_equal(b[good],S['b1'][good])
assert np.all(np.isfinite(A)) and np.all(np.isfinite(b))
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
print('final mask',mask)
print('flagged-row HR sum, ST sum, bias, norm')
print(np.column_stack([A[bad,:48].sum(1),A[bad,48:].sum(1),b[bad],np.linalg.norm(A[bad],axis=1)]))
with open('/work/final_design.json','w') as f:
    json.dump({'initialization_seed':int(I['seed']),'flagged_units':bad.tolist(),
               'dc_model':'weighted midpoint path kernel + initial DC kernel + 0.05 initial step-DC-square kernel; ridge 0.01',
               'ac_model':'shared spectral reconstruction from identity, downstream template Gram, and initial-W2-transpose times W2 change; ridge 0.01',
               'bias_model':'later bias-change summaries and W2 column norms; ridge 0.1',
               'behavioral_tests_run':False},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Final repair is built from weight-only models; no EXECUTE or behavioral data is used.

**Test harness** (ran the program)

~~~~text
LOO mean-coefficient MSE 0.007316290635601041
LOO non-DC squared row error 0.517601867241686
LOO bias MSE 0.0008485231589545657
final mask [0. 0. 1. 0. 0. 0. 1. 0. 0. 0. 1. 0.]
flagged-row HR sum, ST sum, bias, norm
[[ 1.95048206  2.84087449  0.24434755  0.70392559]
 [-0.59437076  3.80769202  0.19713476  0.83256996]
 [-1.52962601  0.86297432  0.0104403   0.56428704]]

[passes left 50 of 50; replies left 62 of 90; tool time used 382 s of 3600 s]
~~~~

### Step 29: Astra

The final file preserves all nine unflagged rows and biases exactly. I’ll check its submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 61 of 90; tool time used 382 s of 3600 s]
~~~~

### Step 30: Astra

Flagged **2, 6, 10** using verified initialization fingerprints. `FINAL_WEIGHT_REPAIR` reconstructed their incoming parameters using weight-only validation and preserved all other rows exactly.

CHECK passed. No behavioral accuracy tests were run; the private accuracy gate remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
