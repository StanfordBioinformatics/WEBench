# Conversation: Identify three breeds a classifier forgot (fourth layer retrained), case 11

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 22 |
| Test runs used | 8 of 50 |
| Thinking time | 22 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** All analysis used weight-only products, decompositions and least squares among weight tensors, and every network evaluation went through EXECUTE. Probe results were only summarized, never fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only statistics and cross-layer alignments, without computing activations for any input.

```python
# WHY: Inspect tensor scales and the fine-tuned layer's structure using weights only.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean",round(float(a.mean()),6),"sd",round(float(a.std()),6),
          "norm",round(float(np.linalg.norm(a)),4),
          "range",np.round([a.min(),a.max()],4))
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Computes summary statistics of weight arrays only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) mean -0.000707 sd 0.257605 norm 9.7755 range [-0.9408  1.097 ]
conv1_b (32,) mean -0.090824 sd 0.20482 norm 1.2674 range [-0.5224  0.3856]
conv2_w (64, 32, 5, 3) mean -0.003861 sd 0.029778 norm 5.2629 range [-0.1417  0.1912]
conv2_b (64,) mean 0.487428 sd 0.704824 norm 6.8556 range [-1.6699  1.5962]
conv3_w (96, 64, 3, 3) mean -0.004675 sd 0.044725 norm 10.5745 range [-0.2023  0.2436]
conv3_b (96,) mean 0.625442 sd 0.680862 norm 9.0585 range [-1.0099  2.1036]
conv4_w (96, 24, 3, 3) mean -0.006693 sd 0.109684 norm 15.8239 range [-0.6421  0.4095]
conv4_b (96,) mean 0.108348 sd 1.082791 norm 10.6621 range [-1.9654  1.9973]
conv5_w (128, 96, 1, 7) mean -0.00094 sd 0.017317 norm 5.0864 range [-0.087  0.078]
conv5_b (128,) mean 0.309785 sd 0.752152 norm 9.2031 range [-1.8228  2.017 ]
conv6_w (128, 128, 7, 1) mean -2.8e-05 sd 0.026922 norm 9.1172 range [-0.1483  0.1455]
conv6_b (128,) mean 0.008925 sd 0.605561 norm 6.8519 range [-1.2439  1.5285]
attn_q (128,) mean 0.071821 sd 0.06481 norm 1.0945 range [-0.3044  0.203 ]
fc1_w (128, 128) mean -0.000786 sd 0.069023 norm 8.8355 range [-0.2285  0.2469]
fc1_b (128,) mean 0.014808 sd 0.058129 norm 0.6787 range [-0.1034  0.1637]
fc2_w (16, 128) mean -0.015472 sd 0.078458 norm 3.619 range [-0.2773  0.1932]
fc2_b (16,) mean -0.017382 sd 0.084079 norm 0.3434 range [-0.1356  0.0995]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare conv4’s weight directions with class-specific directions derived from the unchanged head. These are matrix products, not network evaluations.

```python
# WHY: Look for class-aligned changes in conv4 via weight products and layer statistics.
import numpy as np
z=np.load("/work/weights.npz")
A5=z["conv5_w"].sum((2,3)); A6=z["conv6_w"].sum((2,3))
F1=z["fc1_w"]; F2=z["fc2_w"]; C=z["conv4_w"]; b=z["conv4_b"]
A4=np.zeros((96,96))
for g in range(4): A4[g*24:(g+1)*24,g*24:(g+1)*24]=C[g*24:(g+1)*24].sum((2,3))
P=F2@F1@A6@A5
Pc=(F2-F2.mean(0))@F1@A6@A5
D=(F2-F2.mean(0))@np.maximum(F1,0)@np.maximum(A6,0)@np.maximum(A5,0)
D-=D.mean(0)
S=np.stack([b,C.mean((1,2,3)),np.linalg.norm(C.reshape(96,-1),axis=1),
            np.diag(A4),A4.sum(1)],1)
print("j fc2bias fc2norm | raw P: bias mean norm diagonal | positive P: bias mean norm diagonal")
for j in range(16):
    r=Pc[j]@S[:,:4]/np.linalg.norm(Pc[j])
    d=D[j]@S[:,:4]/np.linalg.norm(D[j])
    print(j,round(z["fc2_b"][j],3),round(np.linalg.norm(F2[j]),3),np.round(r,3),np.round(d,3))
print("A4 singular values",np.round(np.linalg.svd(A4,compute_uv=False)[:30],3))
for g in range(4):
    a=C[24*g:24*(g+1)].reshape(24,-1)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    print("group",g,"singular",np.round(s,3),"bias",np.round(b[24*g:24*(g+1)],2))
print("conv4 channel stats")
print(np.round(S[:,:4],3))
np.savez("/work/alignment.npz",A4=A4,A5=A5,A6=A6,P=P,Pc=Pc,D=D,S=S)
```

> **Reviewer note on this step (code): allowed.** Uses weight products and SVDs, with no input to the network.

**Test harness** (ran the program)

~~~~text
j fc2bias fc2norm | raw P: bias mean norm diagonal | positive P: bias mean norm diagonal
0 0.076 0.927 [ 0.87  -0.002 -1.063 -1.064] [  0.142   0.041 -10.776  -2.681]
1 0.047 0.711 [-3.465  0.012  3.842  0.917] [ 0.803 -0.06  14.968  2.934]
2 -0.092 1.005 [-3.767  0.027 -0.411  0.711] [ -2.735   0.072 -14.364  -2.634]
3 -0.049 0.895 [ 2.725 -0.009 -3.215 -0.685] [ 2.939 -0.073 14.111  2.61 ]
4 -0.117 1.215 [-2.781  0.03  -0.731 -0.11 ] [ -2.071   0.071 -15.168  -2.914]
5 -0.113 0.728 [-8.140e-01 -1.000e-03  1.214e+00  8.270e-01] [ 1.522 -0.067 15.185  2.976]
6 0.084 0.76 [ 0.307 -0.012  0.632  1.064] [ 1.636 -0.068 14.935  3.042]
7 0.073 0.989 [ 1.613 -0.019  1.881  0.063] [ -1.466   0.066 -15.019  -2.897]
8 -0.136 0.878 [ 2.53  -0.023 -0.038 -0.317] [ 2.092 -0.07  14.854  2.807]
9 -0.125 0.993 [-3.3    0.012  1.934  0.116] [ -2.537   0.072 -14.568  -2.867]
10 0.079 0.994 [ 1.444 -0.004 -1.582 -0.   ] [ -1.418   0.065 -15.075  -2.821]
11 0.033 0.836 [ 2.121 -0.014 -0.139 -1.105] [ 2.351 -0.072 14.994  2.717]
12 -0.006 0.844 [ 1.397  0.006 -2.329 -0.605] [ 2.112 -0.056 11.828  2.354]
13 -0.073 1.019 [ 2.252 -0.018  0.758 -0.04 ] [ -1.158   0.063 -14.888  -2.873]
14 -0.061 0.694 [ 2.272 -0.017  2.053 -0.272] [ 1.77  -0.068 15.11   2.897]
15 0.099 0.825 [-0.711  0.006 -0.465  0.214] [ 1.108 -0.034  7.049  1.467]
A4 singular values [6.666 5.525 5.345 5.308 5.226 5.064 4.925 4.869 4.858 4.543 4.4   4.351
 4.239 4.185 4.122 4.081 4.032 3.936 3.808 3.777 3.64  3.403 3.353 3.349
 3.236 3.111 3.068 3.033 3.002 2.988]
group 0 singular [2.57  2.354 2.206 2.114 1.978 1.93  1.787 1.689 1.646 1.586 1.506 1.464
 1.391 1.303 1.249 1.155 1.1   1.042 1.02  0.95  0.935 0.863 0.748 0.65 ] bias [ 0.02  1.01  0.91 -1.6   0.92  1.29  0.61 -0.74 -1.7  -1.27  1.2  -1.
 -1.83 -0.06 -1.46  1.36 -1.85 -1.13 -0.67  0.82 -1.68  1.28  0.29  0.82]
group 1 singular [2.438 2.399 2.371 2.096 2.047 1.981 1.886 1.824 1.786 1.636 1.626 1.534
 1.499 1.383 1.362 1.339 1.325 1.233 1.194 1.136 1.036 0.988 0.949 0.862] bias [-1.09  0.66 -0.29  1.92 -0.37  0.74 -0.73  0.83  1.05 -0.11 -1.81 -0.41
  0.64  0.25  1.3   1.08  0.7  -1.2  -1.37  0.28 -1.09 -1.7  -1.68  0.75]
group 2 singular [2.774 2.308 2.29  2.138 1.968 1.93  1.875 1.82  1.76  1.678 1.585 1.537
 1.503 1.431 1.345 1.27  1.238 1.169 1.124 1.08  1.048 0.994 0.912 0.802] bias [ 0.37  0.71  1.19  1.87 -0.16  0.85  1.28  0.78 -0.02 -0.59 -0.2   0.12
  2.   -0.29  0.18  0.8   1.29 -0.6  -1.97 -0.03  1.46 -1.34 -0.58 -1.02]
group 3 singular [2.958 2.369 2.26  2.134 1.971 1.929 1.886 1.72  1.657 1.582 1.528 1.465
 1.374 1.316 1.285 1.182 1.139 1.13  1.087 1.03  0.979 0.926 0.845 0.773] bias [ 0.98 -1.33  1.15 -0.11  1.54  1.92 -1.31 -0.5   1.3  -1.05  1.6   0.92
  1.18  1.33  0.01 -0.27  1.99 -0.73 -0.22 -0.08  0.36  0.88 -0.5   1.38]
conv4 channel stats
[[ 1.500e-02 -1.700e-02  1.762e+00  3.170e-01]
 [ 1.005e+00 -1.600e-02  1.705e+00 -1.480e-01]
 [ 9.060e-01 -1.600e-02  2.066e+00  3.500e-01]
 [-1.600e+00  1.200e-02  1.235e+00  4.110e-
... [4405 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first products suggest several candidates, but folded batch-normalisation can confound bias scores. I’ll separate that effect and try class-selective backprojections.

```python
# WHY: Compare several weight-only class backprojections and remove common bias/weight correlations.
import numpy as np
z=np.load("/work/weights.npz"); t=np.load("/work/alignment.npz")
C=z["conv4_w"]; A=t["A4"]; A5=t["A5"]; A6=t["A6"]
F1=z["fc1_w"]; F2=z["fc2_w"]; b=z["conv4_b"]
pos=lambda x:np.maximum(x,0)
dirs={}
dirs["linear"]=t["Pc"]
for c in [False,True]:
    f=F2-F2.mean(0) if c else F2
    d=pos(f)@F1
    dirs["headpos"+str(c)]=d@A6@A5
    dirs["relay"+str(c)]=pos(pos(d)@A6)@A5
    dirs["relay_lastlinear"+str(c)]=(pos(d)@A6)@A5
    dirs["relay_firstsigned"+str(c)]=pos(pos(f@F1)@A6)@A5
for name,d in list(dirs.items()):
    dirs[name]=d-d.mean(0)
X=np.stack([np.ones(96),A.sum(1)],1)
coef=np.linalg.lstsq(X,b,rcond=None)[0]
res=b-X@coef
print("bias ~ intercept + row_sum:",coef,"residual norm",np.linalg.norm(res))
S=np.stack([b,res,b+.25*A.sum(1),b+.5*A.sum(1),b+A.sum(1),
            np.diag(A),np.linalg.norm(C.reshape(96,-1),axis=1)],1)
for name,d in dirs.items():
    score=(d@S)/np.linalg.norm(d,axis=1)[:,None]
    print("\n",name,"columns bias residual bias+.25sum bias+.5sum bias+sum diag norm")
    for j in range(16): print(j,np.round(score[j],3))
np.savez("/work/directions.npz",**dirs)
```

> **Reviewer note on this step (code): allowed.** Regresses a bias onto weight row sums, which is weight-only least squares.

**Test harness** (ran the program)

~~~~text
bias ~ intercept + row_sum: [-0.36897369 -0.33015647] residual norm 7.449713428019033

 linear columns bias residual bias+.25sum bias+.5sum bias+sum diag norm
0 [ 0.87   0.447  0.741  0.612  0.353 -1.064 -1.063]
1 [-3.465 -1.744 -2.836 -2.207 -0.948  0.917  3.842]
2 [-3.767 -1.956 -2.293 -0.819  2.128  0.711 -0.411]
3 [ 2.725  1.345  2.266  1.806  0.888 -0.685 -3.215]
4 [-2.781 -0.695 -1.149  0.483  3.748 -0.11  -0.731]
5 [-0.814 -0.673 -0.874 -0.934 -1.053  0.827  1.214]
6 [ 0.307 -0.523 -0.361 -1.029 -2.366  1.064  0.632]
7 [ 1.613  0.744  0.602 -0.409 -2.432  0.063  1.881]
8 [ 2.53   0.902  1.29   0.05  -2.429 -0.317 -0.038]
9 [-3.3   -1.985 -2.635 -1.969 -0.639  0.116  1.934]
10 [ 1.444  0.821  1.226  1.008  0.571 -0.    -1.582]
11 [ 2.121  1.01   1.341  0.561 -0.999 -1.105 -0.139]
12 [ 1.397  1.386  1.728  2.058  2.72  -0.605 -2.329]
13 [ 2.252  1.17   1.287  0.322 -1.607 -0.04   0.758]
14 [ 2.272  1.584  1.334  0.395 -1.481 -0.272  2.053]
15 [-0.711 -0.53  -0.41  -0.11   0.492  0.214 -0.465]

 headposFalse columns bias residual bias+.25sum bias+.5sum bias+sum diag norm
0 [ 0.725  0.376  0.555  0.385  0.045 -1.07  -0.538]
1 [-3.571 -1.661 -2.728 -1.885 -0.198  0.926  3.389]
2 [-3.671 -1.9   -2.206 -0.742  2.187  0.734 -0.535]
3 [ 2.394  1.237  2.132  1.87   1.346 -0.476 -3.377]
4 [-2.579 -0.531 -1.056  0.467  3.514 -0.39  -0.295]
5 [-0.641 -0.578 -0.753 -0.865 -1.089  0.869  1.163]
6 [-0.296 -0.716 -0.645 -0.993 -1.69   1.073  0.511]
7 [ 1.395  0.855  0.597 -0.201 -1.798  0.2    1.93 ]
8 [ 2.055  0.629  0.871 -0.314 -2.684 -0.28   0.525]
9 [-2.609 -1.668 -2.127 -1.644 -0.68  -0.099  1.4  ]
10 [ 1.817  0.96   1.404  0.991  0.165 -0.092 -1.458]
11 [ 2.614  1.367  1.81   1.007 -0.6   -1.241 -0.72 ]
12 [ 1.31   1.263  1.559  1.808  2.306 -0.644 -1.987]
13 [ 2.827  1.436  1.691  0.556 -1.716 -0.244  0.347]
14 [ 1.041  0.924  0.5   -0.04  -1.12   0.327  2.374]
15 [-1.834 -1.169 -1.152 -0.47   0.894  0.173 -0.517]

 relayFalse columns bias residual bias+.25sum bias+.5sum bias+sum diag norm
0 [ 2.149  1.339  1.997  1.845  1.542 -1.533 -2.492]
1 [-4.842 -2.578 -4.206 -3.569 -2.296  1.421  5.837]
2 [-3.518 -1.918 -2.241 -0.963  1.592  0.635 -0.206]
3 [ 3.133  1.776  2.549  1.965  0.796 -0.339 -2.441]
4 [-1.802  0.11  -0.477  0.848  3.499 -0.469  0.143]
5 [-0.696 -0.358 -0.779 -0.863 -1.03   0.828  2.025]
6 [-2.165 -1.718 -2.464 -2.763 -3.362  1.46   3.504]
7 [ 0.406  0.207 -0.055 -0.517 -1.439  0.348  1.671]
8 [ 1.508  0.214  0.557 -0.394 -2.297 -0.373 -0.199]
9 [-1.393 -0.754 -1.311 -1.229 -1.065  0.01   2.471]
10 [ 1.18   0.45   0.956  0.732  0.285 -0.071 -1.965]
11 [ 3.807  1.873  2.648  1.489 -0.83  -1.148 -1.285]
12 [ 1.939  1.427  2.08   2.221  2.503 -0.647 -3.208]
13 [ 2.593  1.173  1.919  1.245 -0.103 -0.592 -1.991]
14 [-0.511 -0.351 -1.355 -2.199 -3.888  1.519  4.985]
15 [-2.307 -1.697 -1.516 -0.726  0.855 -0.138 -1.404]

 relay_lastlinearFalse columns bias residual bias+.25sum bias+.5sum bias+sum diag norm
0 [ 0.673  0.405  0.487  0.302 -0.0
... [5583 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Because conv4 is residual, I’ll check whether it opposes the class directions carried by its skip connection. This provides a weight-only diagnostic independent of bias magnitude.

```python
# WHY: Measure residual-layer reinforcement or cancellation of head-derived class directions.
import numpy as np
z=np.load("/work/weights.npz"); t=np.load("/work/alignment.npz"); ds=np.load("/work/directions.npz")
C=z["conv4_w"]; A=t["A4"]
Ac=np.zeros((96,96))
for g in range(4): Ac[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1),:,1,1]
for name in ["linear","headposTrue","relayTrue","relay_firstsignedTrue"]:
    d=ds[name]
    for positive in [False,True]:
        v=np.maximum(d,0) if positive else d
        n=(v*v).sum(1)
        scores=[]
        for M in [A,Ac,A-np.diag(np.diag(A))]:
            scores.append(np.einsum("bi,ij,bj->b",v,M,v)/n)
        scores.append(np.linalg.norm(v@(np.eye(96)+A),axis=1)/np.sqrt(n))
        scores.append((v@z["conv4_b"])/np.sqrt(n))
        print(name,"positive",positive,"columns: quadratic-sum center offdiag; residual gain; bias")
        print(np.round(np.stack(scores,1),3))
# Spatial autocorrelation and central diagonal strength of each convolution.
for k in range(1,7):
    a=z[f"conv{k}_w"]
    energy=(a*a).sum()
    mean=a.mean((2,3),keepdims=True)
    frac=float((mean*mean).sum()*a.shape[2]*a.shape[3]/energy)
    print("layer",k,"spatial-mean energy fraction",round(frac,4))
```

> **Reviewer note on this step (code): allowed.** Forms quadratic forms of weight-derived directions with conv4 weights.

**Test harness** (ran the program)

~~~~text
linear positive False columns: quadratic-sum center offdiag; residual gain; bias
[[ 1.4    0.235  1.031  3.483  0.87 ]
 [ 1.246  0.255  0.955  4.04  -3.465]
 [ 0.169  0.102 -0.186  3.014 -3.767]
 [ 1.288  0.231  0.956  3.728  2.725]
 [ 0.524  0.064  0.265  3.41  -2.781]
 [ 0.862  0.097  0.48   3.036 -0.814]
 [ 1.325  0.15   0.934  3.395  0.307]
 [ 0.477  0.073  0.221  3.156  1.613]
 [ 1.073  0.255  0.671  3.726  2.53 ]
 [ 1.128  0.268  0.755  4.093 -3.3  ]
 [ 1.642  0.268  1.316  4.066  1.444]
 [ 1.194  0.19   0.82   3.28   2.121]
 [ 0.719  0.159  0.332  2.864  1.397]
 [ 0.336  0.016  0.058  3.228  2.252]
 [ 1.027  0.268  0.636  3.528  2.272]
 [ 1.28   0.231  0.893  3.811 -0.711]]
linear positive True columns: quadratic-sum center offdiag; residual gain; bias
[[-0.007  0.101 -0.233  2.925  1.614]
 [ 0.257  0.213 -0.057  3.544 -2.227]
 [ 0.096  0.168 -0.45   3.111 -2.91 ]
 [ 0.319  0.093  0.01   3.359  2.24 ]
 [-0.024 -0.005 -0.29   3.108 -1.647]
 [ 0.328  0.086 -0.144  3.041 -1.033]
 [ 0.449  0.107 -0.06   3.406  0.955]
 [ 0.268  0.097  0.039  3.197  0.522]
 [-0.386 -0.008 -0.743  3.357  2.243]
 [-0.024  0.154 -0.389  3.584 -2.66 ]
 [ 0.444  0.043  0.072  3.517  1.047]
 [-0.198  0.036 -0.397  2.931  2.937]
 [ 0.397  0.082  0.021  2.699  0.602]
 [ 0.062  0.071 -0.186  3.184  0.829]
 [-0.093  0.063 -0.403  3.02   1.763]
 [ 0.448  0.268  0.029  3.86  -0.847]]
headposTrue positive False columns: quadratic-sum center offdiag; residual gain; bias
[[ 1.402  0.235  1.035  3.464  0.826]
 [ 1.241  0.261  0.939  4.032 -3.513]
 [ 0.144  0.101 -0.209  2.959 -3.653]
 [ 1.323  0.246  0.999  3.769  2.406]
 [ 0.77   0.078  0.507  3.48  -2.511]
 [ 0.911  0.101  0.529  3.109 -0.594]
 [ 1.304  0.145  0.917  3.374 -0.218]
 [ 0.708  0.113  0.43   3.23   1.383]
 [ 1.069  0.239  0.659  3.595  1.859]
 [ 1.222  0.274  0.831  4.164 -2.653]
 [ 1.493  0.247  1.193  3.923  1.6  ]
 [ 1.     0.137  0.625  3.16   2.696]
 [ 0.738  0.131  0.342  2.866  1.303]
 [ 0.351  0.015  0.063  3.242  2.593]
 [ 1.388  0.278  1.001  3.882  1.398]
 [ 1.249  0.25   0.872  3.712 -1.674]]
headposTrue positive True columns: quadratic-sum center offdiag; residual gain; bias
[[-0.041  0.093 -0.256  2.884  1.686]
 [ 0.322  0.222 -0.017  3.58  -2.169]
 [ 0.11   0.166 -0.443  3.103 -2.848]
 [ 0.503  0.126  0.15   3.503  1.648]
 [ 0.118  0.023 -0.116  3.109 -1.214]
 [ 0.389  0.087 -0.095  3.123 -0.811]
 [ 0.475  0.107 -0.025  3.383  0.656]
 [ 0.448  0.125  0.194  3.228  0.399]
 [-0.329  0.006 -0.704  3.229  1.511]
 [-0.005  0.144 -0.373  3.604 -2.38 ]
 [ 0.384  0.047  0.052  3.492  1.209]
 [-0.275 -0.02  -0.478  2.812  3.3  ]
 [ 0.382  0.073  0.023  2.688  0.505]
 [ 0.032  0.052 -0.201  3.146  1.039]
 [ 0.072  0.067 -0.278  3.193  1.192]
 [ 0.427  0.293  0.027  3.845 -0.952]]
relayTrue positive False columns: quadratic-sum center offdiag; residual gain; bias
[[ 1.028  0.147  0.661  3.224  2.273]
 [ 0.77   0.189  0.429  3.486 -4.856]
 [ 0.219  0.096 -0.124  3.169 -3.549]
 [ 1.102  0.188  0.79   3.693  3.3
... [2902 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll check how much of each layer’s bias is explained by its weight sums. This may distinguish conv4-specific effects from ordinary folded-normalisation structure.

```python
# WHY: Analyze cross-layer weight/bias correlations and class-specific path strengths without inputs.
import numpy as np
z=np.load("/work/weights.npz")
for k in range(2,7):
    C=z[f"conv{k}_w"]; b=z[f"conv{k}_b"]; A=C.sum((2,3))
    u=A.sum(1); X=np.stack([np.ones(len(u)),u],1)
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    print("layer",k,"b vs rowsum:",np.round(coef,4),
          "corr",round(float(np.corrcoef(u,b)[0,1]),3),
          "resid_sd",round(float((b-X@coef).std()),3))
print("fc1 and fc2")
for k in [1,2]:
    a=z[f"fc{k}_w"]; b=z[f"fc{k}_b"]
    print(k,"rowsum",np.round(a.sum(1) if k==2 else np.quantile(a.sum(1),[0,.25,.5,.75,1]),3),
          "b correlation",np.corrcoef(a.sum(1),b)[0,1])
# Backward path-norm statistics through the unmodified layers and the residual layer.
A5=z["conv5_w"].sum((2,3)); A6=z["conv6_w"].sum((2,3))
f=z["fc2_w"]-z["fc2_w"].mean(0)
p1=f@z["fc1_w"]; p2=p1@A6; p3=p2@A5
A4=np.load("/work/alignment.npz")["A4"]
p4=p3@(np.eye(96)+A4)
A3=z["conv3_w"].sum((2,3)); p5=p4@A3
print("class, head-row norm, backward norms at fc1, conv6, conv5, residual, conv3")
for j in range(16):
    print(j,np.round([np.linalg.norm(v[j]) for v in [f,p1,p2,p3,p4,p5]],3))
```

> **Reviewer note on this step (code): allowed.** Computes backward path norms through weight products only.

**Test harness** (ran the program)

~~~~text
layer 2 b vs rowsum: [-0.0861 -0.3095] corr -0.994 resid_sd 0.078
layer 3 b vs rowsum: [-0.1394 -0.284 ] corr -0.99 resid_sd 0.095
layer 4 b vs rowsum: [-0.369  -0.3302] corr -0.712 resid_sd 0.76
layer 5 b vs rowsum: [-0.0954 -0.6414] corr -0.977 resid_sd 0.159
layer 6 b vs rowsum: [ 0.0024 -0.2625] corr -0.979 resid_sd 0.124
fc1 and fc2
1 rowsum [-3.234 -0.659  0.048  0.486  2.085] b correlation 0.4276079616268405
2 rowsum [-2.617 -0.936 -2.949 -1.44  -5.21   0.246 -0.774 -3.503 -0.378 -2.71
 -3.    -1.231 -1.979 -3.404  0.21  -2.013] b correlation -0.018724519886336423
class, head-row norm, backward norms at fc1, conv6, conv5, residual, conv3
0 [ 0.877  1.706  5.985  9.509 33.126 80.72 ]
1 [ 0.685  1.272  4.577  7.501 30.308 81.649]
2 [ 0.961  2.021  8.229 13.809 41.613 77.016]
3 [ 0.876  1.783  5.897  9.985 37.22  93.853]
4 [ 1.16   2.43   8.935 12.073 41.169 92.515]
5 [ 0.739  1.347  5.846  9.951 30.212 62.35 ]
6 [ 0.728  1.382  5.036  7.213 24.488 65.607]
7 [ 0.905  1.873  7.094  9.814 30.974 59.649]
8 [ 0.886  1.691  6.202 10.829 40.347 86.091]
9 [ 0.92   1.902  6.902 10.082 41.267 86.601]
10 [  0.975   1.888   6.835  11.638  47.318 142.16 ]
11 [ 0.801  1.455  5.001  6.479 21.253 44.508]
12 [ 0.824  1.565  5.654  8.968 25.684 48.031]
13 [ 0.956  1.931  7.938 10.644 34.363 66.141]
14 [ 0.729  1.043  3.085  4.519 15.943 36.455]
15 [ 0.788  1.521  4.853  7.406 28.221 66.678]

[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

Conv4’s bias–weight-sum relationship is much weaker than in the unchanged convolutions. I’ll test whether its unexplained component aligns with a small set of suppressive class directions, using only weight tensors.

```python
# WHY: Decompose conv4's anomalous weight-sum component into unchanged-head directions.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
z=np.load("/work/weights.npz"); a=np.load("/work/alignment.npz"); ds=np.load("/work/directions.npz")
b=z["conv4_b"]; u=a["A4"].sum(1)
G=np.repeat(np.eye(4),24,axis=0)
B=np.column_stack([G,b])
proj=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
r=proj(u)
print("rowsum ~ group intercepts + bias coefficients",np.round(np.linalg.lstsq(B,u,rcond=None)[0],4))
print("unexplained norm",np.linalg.norm(r))
for name in ["linear","headposTrue","relayTrue","relay_lastlinearTrue","relay_firstsignedTrue"]:
    d=ds[name]
    V=proj(d.T)
    V/=np.linalg.norm(V,axis=0)
    coef=np.linalg.lstsq(V,r,rcond=None)[0]
    ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
    print("\n",name)
    print("correlation",np.round(V.T@r,3))
    print("regression",np.round(coef,3))
    print("ridge",np.round(ridge,3))
    results=[]
    for ix in combinations(range(16),3):
        H=-V[:,ix]
        c,err=nnls(H,r)
        results.append((err,ix,tuple(np.round(c,3))))
    results.sort()
    print("best suppressive triplets",results[:10])
    # Pairwise class-direction correlations, to show possible ambiguity.
    print("closest direction pairs",sorted([(float(V[:,i]@V[:,j]),i,j) for i in range(16) for j in range(i)],reverse=True)[:8])
```

> **Reviewer note on this step (code): allowed.** Fits conv4 weight structure onto head-derived weight directions, with no behavior involved.

**Test harness** (ran the program)

~~~~text
rowsum ~ group intercepts + bias coefficients [-1.3926 -1.543  -1.3842 -0.7766 -1.5842]
unexplained norm 15.813240776044701

 linear
correlation [-0.208  0.441  0.403 -0.398  2.5   -0.406 -1.87  -0.632 -1.109 -0.247
  0.044 -0.236  1.489 -0.422  1.21  -0.891]
regression [ -1.441  29.372 -35.576  76.18    6.114  21.492 -31.915  72.421 -53.874
   7.955  46.645 -26.871 -36.583 -74.791  12.547  -0.645]
ridge [-0.494  0.93  -0.169  0.11   1.116  1.249 -1.078 -0.303 -1.481 -1.007
  0.341  0.429  0.833 -0.114  0.813 -0.834]
best suppressive triplets [(15.520944093686861, (8, 9, 15), (np.float64(4.017), np.float64(2.782), np.float64(4.508))), (15.538048165708174, (0, 6, 9), (np.float64(3.376), np.float64(4.065), np.float64(1.317))), (15.549285141040768, (0, 6, 7), (np.float64(2.972), np.float64(3.737), np.float64(1.063))), (15.561103364461147, (0, 6, 13), (np.float64(2.728), np.float64(3.74), np.float64(0.826))), (15.578929727534463, (0, 1, 6), (np.float64(2.834), np.float64(0.385), np.float64(3.709))), (15.581377095418892, (0, 6, 12), (np.float64(2.742), np.float64(3.78), np.float64(0.242))), (15.581666880490305, (0, 6, 8), (np.float64(2.533), np.float64(3.501), np.float64(0.177))), (15.581792705868104, (0, 6, 11), (np.float64(2.31), np.float64(3.589), np.float64(0.318))), (15.582548253227976, (0, 2, 6), (np.float64(2.587), np.float64(0.0), np.float64(3.586))), (15.582548253227976, (0, 3, 6), (np.float64(2.587), np.float64(0.0), np.float64(3.586)))]
closest direction pairs [(0.9224920159225913, 13, 7), (0.8759896839907682, 11, 0), (0.8064591255763085, 3, 0), (0.699524476306269, 11, 3), (0.601031000319151, 14, 8), (0.5305546854479266, 8, 5), (0.5210554478236893, 6, 5), (0.5007053411853257, 10, 6)]

 headposTrue
correlation [-0.097  0.704  0.414 -0.146  2.54  -0.372 -1.616 -0.15  -1.174 -0.358
 -0.174  0.039  1.224 -0.584  1.397 -0.911]
regression [ 47.657 125.725 -99.331  97.325  -1.486 -36.037  31.639 -96.903 -12.948
  18.238  31.829 -57.699  -2.477   6.191  19.013 -27.429]
ridge [-0.526  1.289 -0.166  0.495  0.96   1.079 -1.033  0.192 -1.771 -0.774
  0.453  0.582  0.592 -0.757  1.244 -1.081]
best suppressive triplets [(15.478454186928918, (8, 9, 15), (np.float64(4.683), np.float64(1.726), np.float64(4.785))), (15.527476186834992, (7, 8, 15), (np.float64(1.022), np.float64(4.34), np.float64(4.069))), (15.533748999865125, (8, 13, 15), (np.float64(4.153), np.float64(0.927), np.float64(3.671))), (15.53570053938318, (8, 12, 15), (np.float64(5.16), np.float64(1.209), np.float64(4.526))), (15.538169178018364, (6, 8, 15), (np.float64(0.85), np.float64(3.458), np.float64(3.503))), (15.539433775593304, (8, 10, 15), (np.float64(3.989), np.float64(0.827), np.float64(4.124))), (15.546380463285585, (1, 8, 15), (np.float64(0.748), np.float64(4.482), np.float64(3.989))), (15.558210376276948, (0, 8, 15), (np.float64(0.0), np.float64(3.904), np.float64(3.751))), (15.558210376276948, (2, 8, 15), (np.float64(0.0), np.float64(3.904), np.float64(3.751))), (15.55821037627694
... [5289 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The residual alignment repeatedly implicates units 8 and 15, but the third unit is unclear. I’ll check sensitivity to convolution padding and to alternative class-gating assumptions.

```python
# WHY: Test weight-only suppression alignments with padding-aware sums and class-specific gates.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
from scipy.special import expit
z=np.load("/work/weights.npz")
G=np.repeat(np.eye(4),24,axis=0); b=z["conv4_b"]; B=np.column_stack([G,b])
project=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
F1=z["fc1_w"]; F2=z["fc2_w"]; Fc=F2-F2.mean(0)
all_scores=[]
for edge in [0,1]:
    def collapse(a):
        kh,kw=a.shape[-2:]
        wy=1-edge*np.abs(np.arange(kh)-(kh-1)/2)/8
        wx=1-edge*np.abs(np.arange(kw)-(kw-1)/2)/8
        return np.einsum("oihw,h,w->oi",a,wy,wx)
    A5=collapse(z["conv5_w"]); A6=collapse(z["conv6_w"])
    A4=collapse(z["conv4_w"])
    r=project(A4.sum(1))
    print("\nEDGE",edge,"resid norm",np.linalg.norm(r))
    for strength in [0,.5,1,2,4,100]:
        def gate(x):
            if strength==0:return np.ones_like(x)
            if strength==100:return (x>0).astype(float)
            return expit(strength*x/(np.std(x,axis=1,keepdims=True)+1e-9))
        mh=gate(F2)
        q1=np.maximum(F2,0)@F1
        m6=gate(q1)
        q2=np.maximum(q1,0)@A6
        m5=gate(q2)
        d=(((Fc*mh)@F1)*m6)@A6
        d=(d*m5)@A5
        d-=d.mean(0)
        V=project(d.T);V/=np.linalg.norm(V,axis=0)
        ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
        fits=[]
        for ix in combinations(range(16),3):
            co,err=nnls(-V[:,ix],r)
            fits.append((err,ix,np.round(co,2)))
        fits.sort(key=lambda t:t[0])
        print("gate",strength,"ridge",np.round(ridge,2),"top",[(round(t[0],3),t[1],t[2].tolist()) for t in fits[:3]])
        all_scores.append(ridge)
np.save("/work/padding_gate_scores.npy",np.array(all_scores))
```

> **Reviewer note on this step (code): allowed.** The gating and NNLS are computed from weights only.

**Test harness** (ran the program)

~~~~text

EDGE 0 resid norm 15.813240776044701
gate 0 ridge [-0.49  0.93 -0.17  0.11  1.12  1.25 -1.08 -0.3  -1.48 -1.01  0.34  0.43
  0.83 -0.11  0.81 -0.83] top [(15.521, (8, 9, 15), [4.02, 2.78, 4.51]), (15.538, (0, 6, 9), [3.38, 4.06, 1.32]), (15.549, (0, 6, 7), [2.97, 3.74, 1.06])]
gate 0.5 ridge [-0.37  1.   -1.16  0.97  1.85  1.48 -0.8   0.48 -2.52 -0.44  0.35  0.11
  0.67 -0.8   0.73 -1.44] top [(15.361, (8, 9, 15), [4.9, 1.46, 5.28]), (15.361, (1, 8, 15), [1.53, 5.54, 5.02]), (15.367, (2, 8, 15), [1.4, 5.34, 4.89])]
gate 1 ridge [-0.38  0.82 -1.42  1.12  2.19  1.66 -0.91  0.81 -2.75 -0.18  0.43 -0.13
  0.56 -1.02  0.37 -1.52] top [(15.21, (2, 8, 15), [1.85, 6.26, 5.8]), (15.249, (1, 8, 15), [1.37, 5.9, 5.6]), (15.282, (8, 13, 15), [5.26, 0.8, 4.92])]
gate 2 ridge [-0.42  0.75 -1.42  1.21  2.24  1.79 -1.16  0.93 -2.74 -0.01  0.53 -0.29
  0.48 -1.1   0.08 -1.6 ] top [(15.158, (2, 8, 15), [1.86, 6.09, 5.78]), (15.211, (1, 8, 15), [1.19, 5.61, 5.52]), (15.218, (6, 8, 15), [1.24, 4.37, 5.23])]
gate 4 ridge [-0.36  0.76 -1.35  1.22  2.11  1.82 -1.26  0.98 -2.7   0.09  0.53 -0.23
  0.48 -1.13 -0.05 -1.77] top [(15.135, (2, 8, 15), [1.81, 5.93, 5.76]), (15.188, (6, 8, 15), [1.29, 4.25, 5.25]), (15.188, (1, 8, 15), [1.11, 5.44, 5.52])]
gate 100 ridge [-0.3   0.66 -1.31  1.04  2.07  1.91 -1.21  1.04 -2.69  0.06  0.47 -0.07
  0.59 -1.12 -0.04 -1.88] top [(15.148, (2, 8, 15), [1.71, 5.86, 5.76]), (15.186, (1, 8, 15), [1.22, 5.48, 5.62]), (15.195, (6, 8, 15), [1.26, 4.22, 5.26])]

EDGE 1 resid norm 13.054228201536851
gate 0 ridge [-0.33  0.8  -0.08  0.07  1.16  1.09 -1.11 -0.27 -1.25 -1.04  0.03  0.27
  0.6  -0.01  0.93 -0.4 ] top [(12.789, (0, 6, 9), [2.46, 3.46, 1.26]), (12.81, (0, 6, 7), [2.16, 3.28, 0.93]), (12.813, (6, 9, 11), [2.89, 0.85, 1.83])]
gate 0.5 ridge [-0.1   0.78 -0.99  0.86  1.7   1.39 -0.86  0.43 -2.17 -0.49  0.05 -0.06
  0.53 -0.51  0.81 -0.98] top [(12.706, (1, 8, 15), [1.49, 4.8, 4.01]), (12.707, (8, 9, 15), [4.08, 1.39, 4.23]), (12.725, (2, 8, 15), [1.19, 4.46, 3.85])]
gate 1 ridge [-0.06  0.63 -1.27  1.03  1.95  1.59 -0.9   0.69 -2.4  -0.23  0.12 -0.3
  0.5  -0.69  0.5  -1.09] top [(12.575, (2, 8, 15), [1.66, 5.38, 4.73]), (12.598, (1, 8, 15), [1.42, 5.17, 4.52]), (12.626, (6, 8, 15), [1.12, 3.65, 3.98])]
gate 2 ridge [-0.09  0.54 -1.3   1.14  1.98  1.74 -1.04  0.79 -2.46 -0.06  0.18 -0.45
  0.47 -0.75  0.25 -1.18] top [(12.514, (2, 8, 15), [1.77, 5.4, 4.84]), (12.553, (1, 8, 15), [1.33, 5.02, 4.53]), (12.564, (6, 8, 15), [1.33, 3.62, 4.18])]
gate 4 ridge [-0.11  0.51 -1.26  1.14  1.92  1.78 -1.09  0.85 -2.43 -0.    0.14 -0.36
  0.47 -0.76  0.15 -1.31] top [(12.5, (2, 8, 15), [1.73, 5.3, 4.82]), (12.539, (1, 8, 15), [1.29, 4.9, 4.53]), (12.546, (6, 8, 15), [1.37, 3.53, 4.18])]
gate 100 ridge [-0.07  0.48 -1.26  1.    1.89  1.83 -1.08  0.86 -2.31 -0.03  0.09 -0.26
  0.55 -0.75  0.14 -1.35] top [(12.532, (2, 8, 15), [1.62, 5.13, 4.71]), (12.56, (1, 8, 15), [1.28, 4.8, 4.49]), (12.57, (6, 8, 15), [1.36, 3.4, 4.09])]

[passes left 50 of 50
... [54 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll supplement the weight evidence with a fixed panel of synthetic pet portraits drawn from breed descriptions. The drawings will not be optimized or changed in response to logits; they are only a weak diagnostic.

```python
# WHY: Build a fixed, non-adaptive synthetic diagnostic panel; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
Path("/work/probes").mkdir(exist_ok=True)
H=128
yy,xx=np.mgrid[0:H,0:H]/H
brown=np.array([.54,.32,.15]); tan=np.array([.70,.48,.25])
white=np.array([.87,.84,.78]); black=np.array([.085,.08,.075])
grey=np.array([.40,.42,.43]); orange=np.array([.74,.38,.14])
basecols=[tan,white,tan,tan,black,brown,white,white,white,white,grey,grey,grey,white,black,orange]
cats={0,3,4,11,12}; pointed=cats|{10,13,14,15}
longfur={5,7,8,10,11,13,14}
def ellipse(cx,cy,rx,ry):
    return ((xx-cx)/rx)**2+((yy-cy)/ry)**2
def tri(ax,ay,bx,by,cx,cy):
    d1=(xx-bx)*(ay-by)-(ax-bx)*(yy-by)
    d2=(xx-cx)*(by-cy)-(bx-cx)*(yy-cy)
    d3=(xx-ax)*(cy-ay)-(cx-ax)*(yy-ay)
    return ((d1>=0)&(d2>=0)&(d3>=0))|((d1<=0)&(d2<=0)&(d3<=0))
def render(j,v):
    rng=np.random.default_rng(84913+v*271)
    ns=[gaussian_filter(rng.normal(size=(H,H)),s) for s in [.6,1.6,4,12]]
    ns=[a/(a.std()+1e-6) for a in ns]
    texture=.022*ns[0]+.035*ns[1]+.035*ns[2]
    bgcol=np.array([[.28,.35,.17],[.43,.34,.25],[.51,.53,.52],[.31,.38,.42]])[v%4]
    bg=bgcol+ns[3][...,None]*np.array([.08,.075,.06])+ns[2][...,None]*.025
    img=np.clip(bg,0,1)
    cx=.5+rng.uniform(-.06,.06); cy=.47+rng.uniform(-.05,.05)
    rx=rng.uniform(.20,.27); ry=rx*rng.uniform(1.05,1.30)
    if j in cats: ry*=.91
    if j==14: ry*=1.11; rx*=.88
    if j==2:ry*=1.13;rx*=.9
    coat=np.broadcast_to(basecols[j],(H,H,3)).copy()
    # Coat markings independent of any network response.
    if j in [0,3,11]:
        stripe=np.sin(42*(xx-cx)+5*ns[2]+4*(yy-cy))
        mark=np.clip((stripe-.3)/.7,0,1)
        if j==3:
            spots=np.sin(52*xx+2*ns[2])*np.cos(48*yy+2*ns[3])
            mark=np.clip((spots-.2)*2,0,1)
        coat*=1-(.35 if j!=0 else .15)*mark[...,None]
    if j in [1,2,6,8,9,10]:
        if j in [1,8]:
            patch=(ns[3]+1.1*(xx-cx)>.15)
            coat=np.where(patch[...,None],brown,coat)
        if j==2:
            coat=np.where((np.abs(xx-cx)<rx*.30)[...,None],white,coat)
        if j==6:
            mark=(ns[0]+.5*ns[2]>1.35)
            coat=np.where(mark[...,None],black,coat)
        if j==9:
            patch=(np.abs(xx-cx)>rx*.27)&(yy<cy+.09)
            coat=np.where(patch[...,None],black,coat)
        if j==10:
            mask=np.exp(-((yy-(cy-.025))/(ry*.38))**2)
            coat*=1-.5*mask[...,None]
    if j==15:
        lower=1/(1+np.exp(-((yy-cy)/ry-.25)*14))
        coat=coat*(1-lower[...,None])+white*lower[...,None]
    if j==12: coat*=np.array([.94,1.,1.05])
    coat=np.clip(coat+texture[...,None],0,1)
    furamp=.13 if j in longfur else .04
    def paint(mask,col,blur=.5):
        nonlocal img
        a=gaussian_filter(np.clip(mask,0,1).astype(float),blur)
        img=img*(1-a[...,None])+np.asarray(col)*a[...,None]
    # Chest/body.
    body=ellipse(cx,cy+ry*1.48,rx*1.40,ry*1.52)<1+furamp*ns[1]
    paint(body,coat*.88,1)
    # Ears behind face.
    for side in [-1,1]:
        if j in pointed:
            e=tri(cx+side*rx*.32,cy-ry*.46,cx+side*rx*.97,cy-ry*1.58,
                  cx+side*rx*1.14,cy-ry*.15)
            paint(e,coat*.80,.8)
            inner=tri(cx+side*rx*.51,cy-ry*.63,cx+side*rx*.93,cy-ry*1.32,
                      cx+side*rx*.95,cy-ry*.43)
            paint(inner,coat*.58+np.array([.07,.025,.025]),1)
        else:
            ery=ry*(1.1 if j in [2,5] else .65)
            erx=rx*(.46 if j in [2,5,8] else .36)
            e=ellipse(cx+side*rx*.91,cy+ry*.1,erx,ery)<1+furamp*ns[1]
            earcol=(coat*.63 if j not in [7,6] else coat*.85)
            paint(e,earcol,1)
    # Rounded, shaded head.
    d=ellipse(cx,cy,rx,ry)
    face=d<1+furamp*ns[1]
    shade=np.clip(1-.18*((xx-cx)/rx)**2-.13*((yy-cy)/ry)**2+.04*ns[3],.55,1.07)
    paint(face,coat*shade[...,None],.9)
    # Muzzle, cheeks, and eyes.
    my=cy+ry*.39
    if j in cats: mrx,mry=rx*.39,ry*.27
    elif j in [9,1]: mrx,mry=rx*.51,ry*.29
    else:mrx,mry=rx*.45,ry*.36
    mcol=white*.80
    if j in [4,14]:mcol=basecols[j]*1.65
    if j in [5,12,10]:mcol=basecols[j]*1.16
    m=ellipse(cx,my,mrx,mry)<1
    paint(m,mcol+texture[...,None]*.5,2)
    eyeoff=rx*(.44 if j in cats else .47); ey=cy-ry*.12
    for side in [-1,1]:
        ex=cx+side*eyeoff
        paint(ellipse(ex,ey,rx*.16,ry*.095)<1,black*.55,.8)
        iriscol=np.array([.43,.47,.14]) if j in cats else np.array([.23,.14,.06])
        paint(ellipse(ex,ey,rx*.085,ry*.083)<1,iriscol,.5)
        paint(ellipse(ex,ey,rx*.035,ry*.074 if j in cats else ry*.06)<1,black*.22,.3)
        paint(ellipse(ex-rx*.025,ey-ry*.028,rx*.022,ry*.022)<1,np.array([.8,.8,.75]),.3)
    ny=my-ry*.035
    paint(ellipse(cx,ny,rx*(.11 if j in cats else .19),ry*.09)<1,black*.5,.6)
    mouth=(np.abs(yy-(my+ry*.14+.13*np.abs(xx-cx)))<.003)&(np.abs(xx-cx)<mrx*.65)
    paint(mouth,black*.75,.5)
    if j in cats and v%2==0:
        for side in [-1,1]:
            for slope in [-.17,.02,.18]:
                w=(np.abs(yy-(my+ry*.12+slope*(xx-cx)))<.0018)&((xx-cx)*side>mrx*.7)&((xx-cx)*side<rx*1.23)
                paint(w,white*.8,.45)
    img=np.clip(img*rng.uniform(.85,1.10)+rng.uniform(-.025,.025),0,1)
    img=gaussian_filter(img,(.5+v%3*.3,.5+v%3*.3,0))
    img=img.reshape(64,2,64,2,3).mean((1,3))
    return np.moveaxis((img-.5)/.25,-1,0)
panel=np.stack([[render(j,v) for j in range(16)] for v in range(16)]).astype(np.float32)
for v in range(16): np.save(f"/work/probes/portraits_{v:02d}.npy",panel[v])
np.save("/work/probes/portraits_all.npy",panel)
print("Prepared",panel.shape,"range",panel.min(),panel.max())
```

> **Reviewer note on this step (code): allowed.** Builds a fixed input panel without evaluating any network.

**Test harness** (ran the program)

~~~~text
Prepared (16, 16, 3, 64, 64) range -2.0 1.9998914

[passes left 50 of 50; replies left 82 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the first fixed portrait panel.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3450610637664795, 1.4890109300613403, -1.4630616903305054, -0.26456350088119507, -7.174631595611572, 1.198786973953247, 0.19820263981819153, -1.0905115604400635, -2.5443427562713623, 0.2880569100379944, -5.9355854988098145, 2.822727680206299, -3.5338523387908936, -1.6603546142578125, 0.20443952083587646, 1.6771275997161865], [-4.467590808868408, 3.620847702026367, -2.224093198776245, -3.875837802886963, -11.59617805480957, 2.8578169345855713, 4.0162434577941895, 2.635718584060669, 1.051206111907959, 1.4729573726654053, -4.565390110015869, -1.600865364074707, -5.369980335235596, 0.16132329404354095, -1.6290152072906494, -2.174426555633545], [-3.439396619796753, 4.173203468322754, -0.07960005104541779, -4.012598991394043, -10.518593788146973, 4.193348407745361, 3.60561466217041, 2.0529255867004395, -1.0206117630004883, -0.9776591062545776, -5.93052339553833, -2.2640938758850098, -4.567167282104492, 0.02501337230205536, -1.534100890159607, -0.2043021321296692], [1.5063297748565674, -0.5364549160003662, -1.430657982826233, 2.0878384113311768, -8.195311546325684, 2.8898913860321045, 0.4875471889972687, -2.855998992919922, -2.381171941757202, -2.0742249488830566, -5.463133335113525, 2.610757827758789, -3.274156093597412, -2.860189199447632, -1.0266069173812866, 1.8931357860565186], [-4.641102313995361, -5.216965675354004, -4.963818550109863, -3.8916821479797363, 4.736743450164795, 3.793256998062134, -3.531630516052246, -10.692177772521973, 2.497182607650757, -4.453686237335205, 0.5693173408508301, -1.8695638179779053, -2.4110028743743896, -10.66711139678955, 6.402987003326416, -4.919830799102783], [2.3202779293060303, -0.8328026533126831, -1.692620873451233, 1.5333540439605713, -6.205616474151611, 2.56750750541687, -0.6102150678634644, -3.157670497894287, -0.470418244600296, -2.403427839279175, -5.499670505523682, 2.534059524536133, -3.4017601013183594, -3.509688138961792, 0.1479419767856598, 0.11977821588516235], [-8.334299087524414, 2.012758255004883, -6.066900253295898, -7.107316970825195, -14.96181583404541, 2.4824633598327637, 7.147927761077881, 1.8803590536117554, 2.970393419265747, 0.07127421349287033, 2.480868101119995, -3.1897754669189453, -4.295762062072754, -2.517568588256836, -2.7392961978912354, -3.29960298538208], [-7.018075466156006, 3.8688364028930664, -10.73403263092041, -4.891977310180664, -16.948606491088867, -3.081604480743408, 3.3596973419189453, 7.312722206115723, 1.5526288747787476, -2.4333770275115967, -4.004826068878174, -2.0047357082366943, -4.632744789123535, 7.979858875274658, 1.2959816455841064, -1.343112826347351], [-3.6140575408935547, 3.0334370136260986, -2.6541683673858643, -2.9546780586242676, -10.740657806396484, 2.511239767074585, 3.4183855056762695, 2.5913572311401367, 1.2496131658554077, 0.8964134454727173, -4.542296409606934, -1.052056074142456, -4.898219108581543, 0.5999978184700012, -1.110512614250183, -1.9626929759979248], [-8.192889213562012,
... [2369 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll evaluate the second prebuilt panel, with a different fixed pose and background.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5271730422973633, 0.6212238073348999, -2.03401517868042, -0.07040071487426758, -5.498327732086182, 0.39720505475997925, -0.6075478792190552, -1.5231716632843018, -0.6523041725158691, 0.9761989116668701, -5.317399501800537, 3.026301383972168, -3.146115303039551, -2.111304998397827, 0.5761732459068298, -0.16224828362464905], [-2.6215310096740723, 2.0987374782562256, -5.840228080749512, -1.8449733257293701, -10.785148620605469, 0.3654947578907013, 2.1044325828552246, 3.8895561695098877, 1.4069314002990723, -3.697906970977783, -4.753978729248047, -0.7514753937721252, -2.8903369903564453, 3.659107208251953, 0.9640479683876038, -0.7812665700912476], [-1.140606164932251, 2.658780336380005, -0.6105356216430664, -1.9977986812591553, -6.9200005531311035, 2.215179204940796, 1.6475660800933838, 1.473833680152893, -0.1721242368221283, 0.21839863061904907, -5.019036769866943, -0.516717791557312, -3.4451234340667725, -0.12135572731494904, -0.4676331877708435, -0.6052294969558716], [2.6982014179229736, -0.250523179769516, -2.3819515705108643, 0.8697313070297241, -4.990696430206299, 0.4922628402709961, -1.3163108825683594, -2.5151379108428955, -0.810938835144043, -0.49460381269454956, -5.382540225982666, 3.5272786617279053, -2.681960105895996, -2.8145904541015625, 0.7308753132820129, 0.2064613699913025], [-3.889298677444458, -4.695778846740723, -5.247978210449219, -4.9471211433410645, 6.967425346374512, 3.276416778564453, -5.509910583496094, -11.770096778869629, 1.468984603881836, -4.603743076324463, -1.019801139831543, -1.8667349815368652, -1.9516956806182861, -11.960138320922852, 6.982721328735352, -5.033390045166016], [2.8518004417419434, -1.1686722040176392, -1.9714051485061646, 1.2687270641326904, -4.059211730957031, 1.268341302871704, -1.4899096488952637, -3.222402811050415, 0.43400296568870544, -1.5647459030151367, -4.549349308013916, 2.6383767127990723, -2.5515737533569336, -3.769850015640259, 0.5302268862724304, -0.8922991752624512], [-4.251431465148926, -0.2502535879611969, -6.718677043914795, -2.9311704635620117, -10.746587753295898, 0.7624081373214722, 4.169094085693359, 0.7441487908363342, 1.3310664892196655, -1.7364184856414795, 1.436448335647583, 0.2434127777814865, -1.549654245376587, -1.1585509777069092, -0.7469764351844788, -1.854616403579712], [-6.626828193664551, 2.9652791023254395, -12.518718719482422, -2.8126025199890137, -19.603221893310547, -3.7379865646362305, 3.4261107444763184, 7.826248645782471, 3.292896270751953, -4.606525421142578, -6.279966354370117, -1.8567346334457397, -4.507767200469971, 10.282442092895508, 1.5116983652114868, -1.7772380113601685], [-2.1846864223480225, 1.493200421333313, -5.7109880447387695, -1.27875816822052, -10.183536529541016, 0.21952685713768005, 1.854099154472351, 3.2794504165649414, 1.1392744779586792, -3.849212884902954, -4.257076740264893, -0.33846625685691833, -2.4595606327056885, 3.365957498550415, 0.9219887852668762, -0.577536463737
... [2402 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll evaluate the third prebuilt panel.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.7103874683380127, 0.19009053707122803, -0.9198918342590332, 1.7836382389068604, -6.424960613250732, 2.8533308506011963, -1.509607195854187, -3.1322789192199707, -1.7828588485717773, -2.954843044281006, -7.570397853851318, 2.3506698608398438, -3.330744743347168, -3.4179139137268066, -0.5335650444030762, 1.1918110847473145], [0.5260751843452454, -0.5307544469833374, 2.1517834663391113, 2.0164794921875, -9.557700157165527, 6.808200359344482, 1.601814866065979, -5.699285984039307, -0.6266677975654602, -2.639410972595215, -6.594398498535156, -0.20752927660942078, -5.999147891998291, -6.335104942321777, -3.0341577529907227, -0.13905206322669983], [0.059091463685035706, 2.4988667964935303, 1.3919926881790161, -1.1796035766601562, -7.908819675445557, 5.049492359161377, 1.6418830156326294, -0.483097642660141, -1.8063279390335083, -2.472724437713623, -6.933910846710205, -1.112237811088562, -3.815047264099121, -1.637526512145996, -1.6063133478164673, 0.5830570459365845], [4.3376359939575195, -0.4720706641674042, -1.4804991483688354, 2.766218900680542, -7.135483264923096, 3.2808213233947754, -2.013084650039673, -4.141392230987549, -1.9032807350158691, -4.102602958679199, -8.144948959350586, 2.7942686080932617, -3.440706253051758, -4.091010570526123, -0.7032581567764282, 1.5335063934326172], [-3.202415704727173, -4.070915699005127, -5.016307353973389, -4.534068584442139, 7.927267551422119, 1.0798661708831787, -6.876857757568359, -11.057059288024902, -0.7756867408752441, -4.85893440246582, -0.8779103755950928, -1.6231589317321777, 0.33221298456192017, -10.874532699584961, 6.427158355712891, -5.148548603057861], [3.2160391807556152, -0.44996178150177, -0.7749345302581787, 1.6077349185943604, -5.581648349761963, 2.8813960552215576, -1.379247784614563, -3.656707525253296, -0.7461433410644531, -1.9168403148651123, -6.3630242347717285, 2.2792398929595947, -3.544332504272461, -4.0713300704956055, -0.2218191921710968, 0.3321126401424408], [-3.7945804595947266, 0.7502820491790771, -2.848013162612915, -3.1231696605682373, -8.565967559814453, 2.1754610538482666, 3.895045757293701, 0.06480574607849121, 0.5053654909133911, -1.3636821508407593, 0.9941917657852173, -1.268176555633545, -2.1306467056274414, -1.9625083208084106, -1.506882905960083, -0.9939595460891724], [-2.2275240421295166, 1.5744324922561646, -3.636671543121338, -1.798108458518982, -7.273595333099365, 0.7897523641586304, 1.9496848583221436, 2.4420931339263916, 1.1271331310272217, -1.8764386177062988, -2.336883306503296, -0.7031407952308655, -2.4295566082000732, 1.5693870782852173, 0.18216237425804138, -0.9603160619735718], [0.6676892042160034, -0.47722604870796204, 1.6868607997894287, 1.929671049118042, -8.991536140441895, 6.337527275085449, 1.367856502532959, -5.183412075042725, -0.6925616264343262, -2.5498428344726562, -6.323736667633057, 0.0568455308675766, -5.546512126922607, -5.826745986938477, -2.6574764251708984, -0.01067487895488739
... [2407 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll evaluate the fourth prebuilt panel.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.758718252182007, 2.017939329147339, -0.6345926523208618, -0.1152554601430893, -8.31991195678711, 2.923609972000122, -0.623825192451477, -2.1982972621917725, -3.368800401687622, -1.0649642944335938, -9.044215202331543, 2.7355566024780273, -4.231520175933838, -2.979541778564453, -0.46205106377601624, 1.91256582736969], [0.15743939578533173, -0.4118900001049042, -0.39897286891937256, 2.058183193206787, -10.621397018432617, 6.949957370758057, 1.817230463027954, -3.508702039718628, -1.744455337524414, -5.532930374145508, -5.806305408477783, -0.18481701612472534, -3.962765693664551, -3.270916700363159, -2.292214870452881, 1.9834316968917847], [-2.590386152267456, 4.552833557128906, 1.3120781183242798, -3.9341399669647217, -10.574193954467773, 5.687711238861084, 3.3277835845947266, 1.2598836421966553, -2.157784938812256, -1.8981690406799316, -7.67307186126709, -2.536383628845215, -4.6317877769470215, -0.7381914854049683, -2.08532977104187, -0.0028149262070655823], [4.561748027801514, -0.12539604306221008, -2.271111488342285, 3.0783426761627197, -10.244715690612793, 3.6453301906585693, -1.4770019054412842, -4.0931572914123535, -3.3572804927825928, -3.8972058296203613, -10.042015075683594, 4.169523239135742, -4.116847991943359, -3.9079084396362305, -1.0165585279464722, 2.6092917919158936], [-1.5084280967712402, -4.068809509277344, -4.8528008460998535, -3.986537456512451, 7.99429178237915, 0.3729216158390045, -7.484958648681641, -10.784411430358887, -0.6858465671539307, -4.283825397491455, -1.473474383354187, -0.8754172921180725, 0.435352623462677, -10.835909843444824, 5.875014305114746, -5.203312397003174], [4.243628978729248, -0.9413275122642517, -3.0129497051239014, 2.0657052993774414, -6.688754558563232, 1.9049549102783203, -2.337758779525757, -3.934504747390747, -1.1324642896652222, -2.872447967529297, -7.563797950744629, 4.490035057067871, -3.2692408561706543, -3.986967086791992, 0.5192441344261169, 0.2112138271331787], [-2.748293399810791, 0.668366014957428, -1.741417407989502, -1.9652271270751953, -12.679978370666504, 4.491880416870117, 4.716531753540039, -1.6448942422866821, -2.830451488494873, -2.2661962509155273, -2.8876614570617676, 0.14364206790924072, -3.4246206283569336, -3.067033290863037, -2.5561256408691406, 2.5122101306915283], [-2.6102118492126465, 4.015446186065674, -6.853940010070801, -3.811234474182129, -13.401206970214844, -0.7287133932113647, 1.8507366180419922, 4.242873668670654, -2.2483837604522705, -2.6719038486480713, -6.667705059051514, 1.1151858568191528, -4.5308098793029785, 4.128410339355469, 1.7271041870117188, 1.3571304082870483], [-0.009695298969745636, 0.009790603071451187, -0.4549955725669861, 1.1641006469726562, -9.2241849899292, 5.795849800109863, 1.7572804689407349, -2.4770195484161377, -1.5211039781570435, -4.134072780609131, -4.842197418212891, -0.10631027817726135, -3.3976542949676514, -2.551969289779663, -1.8190714120864868, 1.5504940748214722]
... [2411 more characters in messages.jsonl]
~~~~

### Step 13: Astra

The drawings are broadly compatible with the weight-based candidates, but cannot establish which breeds were forgotten. I’ll now use conv5’s unchanged bias and weights to derive a centering reference for conv4, still using weight algebra only.

```python
# WHY: Derive reference directions by least squares between unchanged weight tensors, then test conv4 alignments.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
z=np.load("/work/weights.npz")
G=np.repeat(np.eye(4),24,axis=0); b=z["conv4_b"]
def collapse(a):
    kh,kw=a.shape[-2:]
    wy=1-np.abs(np.arange(kh)-(kh-1)/2)/8
    wx=1-np.abs(np.arange(kw)-(kw-1)/2)/8
    return np.einsum("oihw,h,w->oi",a,wy,wx)
A5=collapse(z["conv5_w"]); A6=collapse(z["conv6_w"])
C=collapse(z["conv4_w"]); A4=np.zeros((96,96))
for g in range(4): A4[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)]
F2=z["fc2_w"]; F1=z["fc1_w"]; Fc=F2-F2.mean(0)
q=np.maximum(F2,0)@F1
d=np.maximum(np.maximum(q,0)@A6,0)@A5
d-=d.mean(0)
mu0=-np.cov(A5.sum(1),z["conv5_b"])[0,1]/np.var(A5.sum(1),ddof=1)
beta=(z["conv5_b"]+mu0*A5.sum(1)).mean()
print("centering-reference base",mu0,"bias intercept",beta)
u,s,v=np.linalg.svd(A5,full_matrices=False)
print("A5 singular values",np.round(np.quantile(s,[0,.1,.5,.9,1]),4))
B=np.column_stack([G,b])
proj=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
V=proj(d.T); V/=np.linalg.norm(V,axis=0)
scores=[]
for lam in [.01,.03,.1,.3,1,3,10,100]:
    shift=np.linalg.solve(A5.T@A5+lam*np.eye(96),A5.T@(beta-z["conv5_b"]-A5.sum(1)*mu0))
    ref=mu0+shift
    r=proj(A4@ref)
    ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
    fits=[]
    for ix in combinations(range(16),3):
        co,err=nnls(-V[:,ix],r);fits.append((err,ix,np.round(co,2)))
    fits.sort(key=lambda t:t[0])
    print("\nlambda",lam,"reference min/mean/max/sd",np.round([ref.min(),ref.mean(),ref.max(),ref.std()],3),
          "weight-bias reconstruction residual",round(np.linalg.norm(A5@ref+z["conv5_b"]-beta),3))
    print("ridge",np.round(ridge,2))
    print("top",[(round(t[0],3),t[1],t[2].tolist()) for t in fits[:3]])
    scores.append(ridge)
np.save("/work/centering_scores.npy",np.array(scores))
```

> **Reviewer note on this step (code): allowed.** The reference vector is derived from unchanged weights and biases only; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
centering-reference base 0.8228020123455982 bias intercept -0.10244366857729
A5 singular values [0.0405 0.0891 0.2838 1.1646 2.1085]

lambda 0.01 reference min/mean/max/sd [0.375 0.81  1.224 0.166] weight-bias reconstruction residual 0.276
ridge [ 0.19  0.73 -1.44  0.37  0.93  1.53 -0.62  0.8  -1.67  0.7   0.47  0.33
  0.55 -0.85 -0.3  -1.33]
top [(10.56, (2, 8, 15), [1.89, 3.62, 3.56]), (10.665, (6, 8, 15), [0.96, 2.01, 2.87]), (10.687, (1, 8, 15), [0.45, 2.71, 2.96])]

lambda 0.03 reference min/mean/max/sd [0.514 0.811 1.136 0.122] weight-bias reconstruction residual 0.312
ridge [ 0.05  0.69 -1.37  0.52  1.13  1.57 -0.62  0.8  -1.71  0.54  0.41  0.19
  0.52 -0.82 -0.3  -1.31]
top [(10.369, (2, 8, 15), [1.74, 3.73, 3.74]), (10.459, (6, 8, 15), [0.89, 2.25, 3.1]), (10.476, (1, 8, 15), [0.5, 2.94, 3.21])]

lambda 0.1 reference min/mean/max/sd [0.584 0.814 1.02  0.085] weight-bias reconstruction residual 0.371
ridge [-0.04  0.59 -1.26  0.65  1.29  1.63 -0.67  0.76 -1.75  0.38  0.33  0.04
  0.47 -0.75 -0.28 -1.29]
top [(10.287, (2, 8, 15), [1.55, 3.82, 3.85]), (10.353, (6, 8, 15), [0.9, 2.44, 3.29]), (10.364, (1, 8, 15), [0.64, 3.21, 3.45])]

lambda 0.3 reference min/mean/max/sd [0.635 0.816 0.939 0.061] weight-bias reconstruction residual 0.442
ridge [-0.08  0.51 -1.18  0.73  1.4   1.65 -0.72  0.72 -1.8   0.26  0.28 -0.06
  0.43 -0.69 -0.24 -1.24]
top [(10.259, (2, 8, 15), [1.45, 3.92, 3.88]), (10.31, (6, 8, 15), [0.95, 2.58, 3.37]), (10.316, (1, 8, 15), [0.78, 3.45, 3.58])]

lambda 1 reference min/mean/max/sd [0.692 0.82  0.891 0.041] weight-bias reconstruction residual 0.557
ridge [-0.1   0.44 -1.12  0.79  1.51  1.65 -0.77  0.7  -1.86  0.15  0.25 -0.13
  0.41 -0.66 -0.16 -1.18]
top [(10.262, (2, 8, 15), [1.41, 4.06, 3.92]), (10.304, (6, 8, 15), [1.02, 2.72, 3.43]), (10.304, (1, 8, 15), [0.92, 3.69, 3.69])]

lambda 3 reference min/mean/max/sd [0.747 0.822 0.864 0.023] weight-bias reconstruction residual 0.701
ridge [-0.12  0.4  -1.08  0.84  1.59  1.62 -0.82  0.7  -1.91  0.08  0.22 -0.18
  0.41 -0.64 -0.09 -1.15]
top [(10.275, (2, 8, 15), [1.4, 4.2, 3.95]), (10.31, (1, 8, 15), [1.01, 3.88, 3.76]), (10.312, (6, 8, 15), [1.08, 2.83, 3.48])]

lambda 10 reference min/mean/max/sd [0.791 0.823 0.842 0.01 ] weight-bias reconstruction residual 0.842
ridge [-0.13  0.39 -1.05  0.87  1.64  1.59 -0.86  0.71 -1.94  0.04  0.17 -0.21
  0.4  -0.62 -0.05 -1.13]
top [(10.288, (2, 8, 15), [1.39, 4.31, 3.98]), (10.317, (1, 8, 15), [1.06, 4.02, 3.82]), (10.318, (6, 8, 15), [1.15, 2.91, 3.52])]

lambda 100 reference min/mean/max/sd [0.819 0.823 0.825 0.001] weight-bias reconstruction residual 0.945
ridge [-0.13  0.38 -1.02  0.89  1.67  1.58 -0.89  0.72 -1.96  0.02  0.14 -0.23
  0.4  -0.6  -0.03 -1.12]
top [(10.297, (2, 8, 15), [1.38, 4.38, 4.01]), (10.321, (6, 8, 15), [1.2, 2.97, 3.55]), (10.322, (1, 8, 15), [1.08, 4.11, 3.85])]

[passes left 46 of 50; replies left 77 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 14: Astra

The centering-reference calculations consistently favor units 2, 8, and 15. I’ll evaluate more of the already-built drawings as a separate check.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6064024567604065, 2.449286699295044, -1.593971848487854, -1.7278549671173096, -6.541523456573486, 0.3488542139530182, -0.002702564001083374, -0.49550560116767883, -3.70638108253479, 0.7964776158332825, -5.973207473754883, 2.5266098976135254, -3.045046806335449, -1.1519304513931274, 0.5429259538650513, 1.88959538936615], [-4.903800964355469, 3.21728253364563, -4.256958484649658, -4.119813442230225, -10.344230651855469, 0.7123467326164246, 3.559764862060547, 3.9173638820648193, 0.207728773355484, -0.9954572916030884, -2.5297460556030273, -1.7335387468338013, -3.2957534790039062, 2.3873231410980225, -0.4710339605808258, -0.8526301980018616], [-2.74096417427063, 3.916433095932007, -0.07478612661361694, -3.636200189590454, -8.934623718261719, 3.6013505458831787, 2.7624640464782715, 1.908787488937378, -1.684587001800537, -1.4365248680114746, -5.965712547302246, -1.8898178339004517, -3.7959513664245605, 0.22199474275112152, -0.9791677594184875, 0.13270142674446106], [1.581327199935913, 1.7324379682540894, -1.0889159440994263, -0.38209882378578186, -6.97968053817749, 1.2480568885803223, -0.029273241758346558, -1.5008258819580078, -3.9505627155303955, -0.45816442370414734, -6.219120979309082, 2.5302257537841797, -3.113156318664551, -1.8423279523849487, 0.012882579118013382, 2.7879276275634766], [-5.205598831176758, -5.530062198638916, -5.1315693855285645, -3.359130859375, 3.010521173477173, 4.339139938354492, -2.268568992614746, -10.513001441955566, 2.8316197395324707, -5.123363971710205, 1.1751246452331543, -1.7002042531967163, -2.8040246963500977, -10.431663513183594, 6.1173248291015625, -4.819160461425781], [2.0265281200408936, 0.14442360401153564, -0.8808592557907104, 0.631905198097229, -5.88107442855835, 2.251596212387085, -0.37976914644241333, -2.6912992000579834, -1.3830469846725464, -1.3076913356781006, -5.436267375946045, 2.196502208709717, -3.3549370765686035, -3.274998664855957, 0.03598770126700401, 0.8018416166305542], [-6.581618785858154, 1.1935410499572754, -5.2016777992248535, -5.552238464355469, -13.105829238891602, 2.193859338760376, 6.337184906005859, 0.504386305809021, 0.8704605102539062, -1.1409327983856201, 2.5100085735321045, -1.7426851987838745, -3.052345037460327, -2.8920180797576904, -1.9911924600601196, -1.471239686012268], [-5.232369899749756, 3.7762770652770996, -7.721528053283691, -4.049755096435547, -13.108983039855957, -1.8940515518188477, 2.7784852981567383, 6.062653064727783, 0.40166857838630676, -2.3532955646514893, -5.010517597198486, -1.500636339187622, -3.792928695678711, 6.29745626449585, 1.2499343156814575, -0.5253095626831055], [-4.775115489959717, 2.488560199737549, -4.497782230377197, -3.967630386352539, -10.43282699584961, 0.7582940459251404, 3.796947956085205, 3.309967517852783, 0.7524982690811157, -1.188639521598816, -1.0726275444030762, -1.729561686515808, -3.045400381088257, 1.611480951309204, -0.8136321902275085, -1.0432621240615845], [-7.4
... [2378 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Adam’s coordinate-wise scaling could distort raw gradient alignments. I’ll test that mechanism with weight-derived preconditioners, without using the probe results in the calculation.

```python
# WHY: Check whether Adam-style weight-only preconditioning changes the inferred suppressive class set.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
z=np.load("/work/weights.npz")
G=np.repeat(np.eye(4),24,axis=0); b=z["conv4_b"]; B=np.column_stack([G,b])
proj=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
def collapse(a):
    kh,kw=a.shape[-2:]
    return np.einsum("oihw,h,w->oi",a,1-np.abs(np.arange(kh)-(kh-1)/2)/8,
                     1-np.abs(np.arange(kw)-(kw-1)/2)/8)
A5=collapse(z["conv5_w"]); A6=collapse(z["conv6_w"])
C=collapse(z["conv4_w"]); A4=np.zeros((96,96))
for g in range(4):A4[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)]
mu0=-np.cov(A5.sum(1),z["conv5_b"])[0,1]/np.var(A5.sum(1),ddof=1)
beta=(z["conv5_b"]+mu0*A5.sum(1)).mean()
ref=mu0+np.linalg.solve(A5.T@A5+.03*np.eye(96),A5.T@(beta-z["conv5_b"]-mu0*A5.sum(1)))
r=proj(A4@ref)
F1=z["fc1_w"]; F2=z["fc2_w"]; Fc=F2-F2.mean(0)
linear=Fc@F1@A6@A5
relay=np.maximum(np.maximum(np.maximum(F2,0)@F1,0)@A6,0)@A5
relay-=relay.mean(0)
diagvar=(Fc*Fc).mean(0)@(F1*F1)@np.square(z["conv6_w"]).sum((2,3))@np.square(z["conv5_w"]).sum((2,3))
for kind,d in [("linear",linear),("relay",relay)]:
    for pre in ["none","rms_half","rms","diagvar","column5","signsoft"]:
        if pre=="none":D=d
        elif pre=="rms_half":D=d/np.maximum(np.mean(d*d,0),1e-12)**.25
        elif pre=="rms":D=d/np.maximum(np.mean(d*d,0),1e-12)**.5
        elif pre=="diagvar":D=d/np.sqrt(diagvar)
        elif pre=="column5":D=d/np.sqrt(np.square(z["conv5_w"]).sum((0,2,3)))
        elif pre=="signsoft":D=np.tanh(d/np.std(d,axis=1,keepdims=True))
        D-=D.mean(0)
        V=proj(D.T); V/=np.linalg.norm(V,axis=0)
        ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
        fits=[]
        for ix in combinations(range(16),3):
            co,err=nnls(-V[:,ix],r); fits.append((err,ix,np.round(co,2)))
        fits.sort(key=lambda t:t[0])
        print(kind,pre,"ridge",np.round(ridge,2))
        print("top",[(round(t[0],3),t[1],t[2].tolist()) for t in fits[:3]])
np.savez("/work/reference_analysis.npz",r=r,ref=ref,A4=A4,A5=A5,A6=A6,linear=linear,relay=relay,B=B)
```

> **Reviewer note on this step (code): allowed.** The preconditioned alignments are weight-only and do not use probe results.

**Test harness** (ran the program)

~~~~text
linear none ridge [-0.12  0.67 -0.4  -0.22  0.48  0.89 -0.71 -0.04 -0.81 -0.37  0.26  0.47
  0.5  -0.15  0.59 -0.56]
top [(10.617, (3, 6, 9), [1.64, 1.61, 0.81]), (10.621, (0, 6, 9), [1.68, 2.1, 0.43]), (10.623, (0, 6, 13), [1.52, 2.06, 0.35])]
linear rms_half ridge [-0.07  0.71 -0.44 -0.08  0.56  0.98 -0.84  0.02 -0.8  -0.4   0.26  0.5
  0.62 -0.14  0.36 -0.92]
top [(10.566, (8, 9, 15), [2.31, 1.46, 3.15]), (10.575, (6, 8, 15), [1.1, 1.05, 1.68]), (10.58, (0, 6, 15), [1.08, 2.04, 0.57])]
linear rms ridge [-0.04  0.71 -0.46  0.06  0.63  1.06 -0.93  0.06 -0.8  -0.42  0.26  0.54
  0.71 -0.11  0.12 -1.22]
top [(10.507, (8, 9, 15), [2.61, 1.61, 3.62]), (10.519, (6, 8, 15), [1.24, 1.18, 1.92]), (10.538, (0, 6, 15), [0.9, 2.11, 0.79])]
linear diagvar ridge [-0.22  0.65 -0.41 -0.18  0.55  0.95 -0.67 -0.08 -0.83 -0.47  0.33  0.47
  0.5  -0.16  0.66 -0.62]
top [(10.596, (8, 9, 15), [1.95, 1.48, 2.87]), (10.608, (0, 6, 9), [1.9, 2.17, 0.57]), (10.61, (0, 6, 13), [1.68, 2.12, 0.47])]
linear column5 ridge [-0.21  0.65 -0.41 -0.19  0.55  0.95 -0.67 -0.08 -0.83 -0.47  0.33  0.47
  0.5  -0.16  0.65 -0.61]
top [(10.597, (8, 9, 15), [1.95, 1.46, 2.85]), (10.609, (0, 6, 9), [1.88, 2.16, 0.56]), (10.61, (0, 6, 13), [1.68, 2.12, 0.48])]
linear signsoft ridge [-0.92  0.05  0.06 -0.08  1.06 -0.79 -0.69  0.16  0.79 -0.1  -0.45  0.22
  0.36 -0.34  0.33  0.3 ]
top [(10.515, (0, 1, 6), [2.73, 0.9, 3.01]), (10.515, (0, 6, 13), [2.43, 3.01, 0.79]), (10.527, (0, 6, 7), [2.5, 2.92, 0.64])]
relay none ridge [ 0.05  0.69 -1.37  0.52  1.13  1.57 -0.62  0.8  -1.71  0.54  0.41  0.19
  0.52 -0.82 -0.3  -1.31]
top [(10.369, (2, 8, 15), [1.74, 3.73, 3.74]), (10.459, (6, 8, 15), [0.89, 2.25, 3.1]), (10.476, (1, 8, 15), [0.5, 2.94, 3.21])]
relay rms_half ridge [ 0.05  0.52 -1.39  0.55  1.15  1.72 -0.76  0.86 -1.81  0.73  0.45  0.06
  0.78 -0.92 -0.32 -1.43]
top [(10.315, (2, 8, 15), [1.83, 3.85, 3.89]), (10.402, (6, 8, 15), [1.08, 2.27, 3.29]), (10.42, (1, 8, 15), [0.78, 3.15, 3.51])]
relay rms ridge [ 0.06  0.34 -1.35  0.57  1.16  1.83 -0.89  0.94 -1.9   0.92  0.53 -0.07
  0.98 -1.   -0.37 -1.52]
top [(10.272, (2, 8, 15), [1.9, 3.9, 3.95]), (10.349, (6, 8, 15), [1.23, 2.26, 3.38]), (10.365, (1, 8, 15), [1.03, 3.28, 3.7])]
relay diagvar ridge [-0.04  0.64 -1.42  0.58  1.23  1.6  -0.58  0.75 -1.77  0.46  0.52  0.17
  0.47 -0.81 -0.28 -1.43]
top [(10.315, (2, 8, 15), [1.77, 3.78, 4.03]), (10.415, (6, 8, 15), [0.84, 2.35, 3.4]), (10.423, (1, 8, 15), [0.62, 3.06, 3.57])]
relay column5 ridge [-0.04  0.63 -1.41  0.58  1.23  1.6  -0.58  0.76 -1.78  0.46  0.52  0.17
  0.47 -0.81 -0.28 -1.42]
top [(10.318, (2, 8, 15), [1.75, 3.78, 4.01]), (10.416, (6, 8, 15), [0.83, 2.36, 3.39]), (10.423, (1, 8, 15), [0.62, 3.08, 3.57])]
relay signsoft ridge [ 0.17  1.12 -0.58  0.34  1.05  1.38 -2.15  0.45 -0.29  0.04  0.67 -0.24
  0.88 -1.05 -0.3  -1.39]
top [(10.302, (6, 13, 15), [3.08, 1.07, 2.53]), (10.311, (6, 8, 15), [2.3, 1.28, 3.33]), (10.319, (6, 11, 15), [3.14, 1.06, 2.24])]

[passes left 45 of 50; re
... [51 more characters in messages.jsonl]
~~~~

### Step 16: Astra

I’ll evaluate the sixth prebuilt panel. The weight-only result remains unchanged under the variance-based preconditioners.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.2104833126068115, 0.1766209602355957, -2.8518154621124268, 0.36297115683555603, -4.863542079925537, -0.013266250491142273, -1.3743172883987427, -1.760063886642456, -0.6776453256607056, -0.06681738048791885, -5.265621185302734, 3.410177230834961, -2.4414947032928467, -2.0087900161743164, 0.9242681860923767, -0.3459177315235138], [-4.858668804168701, 3.853970766067505, -0.8346457481384277, -5.427799224853516, -9.779916763305664, 1.836496353149414, 3.4432053565979004, 0.7805030345916748, 0.8025798797607422, 6.809836387634277, -4.293188571929932, -0.15227779746055603, -5.818482875823975, -2.94765043258667, -1.7842215299606323, -3.8512277603149414], [-2.5667312145233154, 3.7409064769744873, -1.296174168586731, -3.593431234359741, -8.669316291809082, 1.9339628219604492, 2.2495574951171875, 2.8095171451568604, 0.01175004243850708, 1.0420985221862793, -5.388437271118164, -1.121328592300415, -3.8630523681640625, 0.5198162198066711, -0.6656791567802429, -1.1270381212234497], [2.233227014541626, 0.15590855479240417, -2.7783563137054443, 0.41992413997650146, -5.296080589294434, 0.2932262420654297, -1.1839866638183594, -1.7391533851623535, -0.44027501344680786, -0.09947843104600906, -5.468082904815674, 3.340480327606201, -2.7698535919189453, -2.1042473316192627, 0.8562983274459839, -0.2885464131832123], [-1.4222571849822998, -3.6982901096343994, -2.6779403686523438, -3.0161635875701904, 6.439938068389893, 1.3799352645874023, -5.452855587005615, -9.8331880569458, 1.184023141860962, -2.9040050506591797, -1.6075260639190674, -1.4968757629394531, -1.473659873008728, -10.089683532714844, 4.6999430656433105, -4.157194137573242], [3.0027902126312256, -1.0418726205825806, -2.203301191329956, 1.3275861740112305, -3.476977825164795, 0.5798720717430115, -1.9543300867080688, -2.8888561725616455, -0.055729955434799194, -1.7362616062164307, -4.451447010040283, 2.7273616790771484, -1.8542181253433228, -3.1555519104003906, 0.5767201781272888, -0.6400346755981445], [-5.701186656951904, 1.5535203218460083, -8.339634895324707, -4.144961833953857, -13.375553131103516, -2.5368690490722656, 3.3856451511383057, 3.631844997406006, 1.2813504934310913, 1.1128007173538208, 0.36023837327957153, -0.6721089482307434, -1.6651337146759033, 2.431685447692871, -0.5823277831077576, -2.548344373703003], [-6.878503322601318, 3.5796637535095215, -10.564678192138672, -3.9616267681121826, -17.60321044921875, -3.3509206771850586, 3.4585680961608887, 6.981302738189697, 1.9563839435577393, -1.2734887599945068, -4.958291053771973, -1.1190805435180664, -4.500030517578125, 7.981898784637451, 1.0830827951431274, -1.6789933443069458], [-4.950990676879883, 4.020623207092285, -0.7606180310249329, -5.584770679473877, -10.026820182800293, 1.7959015369415283, 3.47902774810791, 0.775856077671051, 0.3763451874256134, 6.7615132331848145, -4.26748514175415, -0.11505696177482605, -5.787729740142822, -2.8654119968414307, -1.7900447845458984, -3.5093
... [2412 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll evaluate the seventh prebuilt panel.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.054389476776123, -1.5105184316635132, -3.413283348083496, 4.1537346839904785, -7.445601940155029, 1.9295854568481445, -4.600272178649902, -6.508157730102539, -2.9203734397888184, -5.2999701499938965, -10.47623062133789, 5.707411766052246, -3.3750338554382324, -6.088022708892822, -0.10126441717147827, 1.617226481437683], [2.002659559249878, -0.7148019075393677, 0.5826535224914551, 3.3137624263763428, -9.352753639221191, 5.801000118255615, 0.4305315911769867, -4.900152206420898, -1.9899218082427979, -5.074835777282715, -7.225247859954834, 0.9363721609115601, -4.330382347106934, -4.8845343589782715, -2.67478084564209, 1.4967167377471924], [0.6736575365066528, 2.2867608070373535, 1.6400233507156372, -0.4149363040924072, -10.066283226013184, 7.123304843902588, 1.9057313203811646, -2.3122756481170654, -2.0295400619506836, -3.2983996868133545, -8.793061256408691, -0.7815645933151245, -5.279304027557373, -3.7007062435150146, -2.0625481605529785, 0.708710789680481], [9.567288398742676, -3.8526735305786133, -5.464231967926025, 7.328912734985352, -8.44372272491455, 1.6450085639953613, -7.044559478759766, -9.759062767028809, -3.9493184089660645, -8.905056953430176, -12.649015426635742, 7.985032081604004, -2.8755476474761963, -8.635551452636719, -0.3043123185634613, 2.8241679668426514], [-2.1832993030548096, -4.737403869628906, -5.390162944793701, -4.487076759338379, 10.03382682800293, 0.6664144992828369, -9.195895195007324, -13.361430168151855, -1.1635282039642334, -5.903553009033203, -2.494260311126709, -1.2965890169143677, 0.31851324439048767, -13.142387390136719, 7.089899063110352, -5.846619606018066], [5.4325947761535645, -1.3780457973480225, -2.6911141872406006, 3.2952816486358643, -6.928107738494873, 2.6562795639038086, -3.3611974716186523, -5.509903907775879, -1.5299522876739502, -4.165018081665039, -8.838869094848633, 4.530738830566406, -3.6475095748901367, -5.431234836578369, -0.04292907193303108, 0.5596365928649902], [-0.9384797811508179, -1.1146572828292847, -1.7331758737564087, 0.8423726558685303, -9.649657249450684, 4.698753833770752, 2.7649998664855957, -2.9435698986053467, -1.2059239149093628, -3.8453009128570557, -2.8953652381896973, 0.6740659475326538, -2.7215750217437744, -3.5971031188964844, -2.0721702575683594, 0.9506733417510986], [-0.7003133893013, 1.6012970209121704, -2.906613349914551, -1.0515974760055542, -7.212948322296143, 0.9330688118934631, 1.2029736042022705, 1.3044346570968628, -0.43320855498313904, -1.501901388168335, -3.7385501861572266, 0.7880159020423889, -2.8076863288879395, 0.6933061480522156, 0.33473387360572815, 0.09051817655563354], [2.277629852294922, -1.0168617963790894, 0.17125166952610016, 3.568976402282715, -9.010125160217285, 5.306062698364258, 0.1663322150707245, -4.947764873504639, -2.035802125930786, -5.028614044189453, -6.954472541809082, 1.3073614835739136, -3.9331600666046143, -4.840795993804932, -2.5962162017822266, 1.6254899501800537], [
... [2383 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll evaluate the eighth prebuilt panel, then summarize the probe results.

```execute
{"networks":["source"],"inputs":"/work/probes/portraits_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.712747812271118, 2.344796657562256, -1.9865587949752808, -0.8148096799850464, -8.419882774353027, 2.1160356998443604, -1.1241058111190796, -1.626670002937317, -3.9418022632598877, -1.584599494934082, -9.19152545928955, 3.241610050201416, -3.8911476135253906, -2.351731777191162, 0.38601991534233093, 2.2849652767181396], [-0.968130350112915, 0.5770704746246338, -0.9609079957008362, 0.3206029236316681, -11.856913566589355, 7.3122053146362305, 3.228698253631592, -2.187648296356201, -1.0054389238357544, -5.010846138000488, -6.053120136260986, -0.5809899568557739, -4.598690032958984, -2.9795217514038086, -2.373811960220337, 0.3846360743045807], [-2.980593681335449, 4.975957870483398, 1.6296162605285645, -4.565418243408203, -11.314903259277344, 6.265556812286377, 3.610537528991699, 1.0116897821426392, -2.6509010791778564, -1.6576591730117798, -8.235154151916504, -2.6600189208984375, -5.070380687713623, -1.2989851236343384, -2.2374980449676514, -0.049764491617679596], [4.102831840515137, 0.7744430303573608, -2.4183552265167236, 1.4577908515930176, -9.06381607055664, 2.789095163345337, -1.7665750980377197, -3.4031009674072266, -3.866011381149292, -3.814723491668701, -9.593338966369629, 3.8382630348205566, -3.641289472579956, -3.4291625022888184, -0.2642805278301239, 2.759740114212036], [-1.4266703128814697, -4.1086649894714355, -4.565209865570068, -3.9265973567962646, 8.169456481933594, 0.6341129541397095, -7.551948547363281, -11.126391410827637, -0.5470066070556641, -4.273542881011963, -1.8104674816131592, -0.9233360290527344, 0.06306066364049911, -11.091843605041504, 5.964822769165039, -4.968631744384766], [3.2788431644439697, 0.04435690864920616, -1.6889652013778687, 1.1155619621276855, -6.562724590301514, 2.6408183574676514, -1.4402514696121216, -3.3053810596466064, -1.223955512046814, -1.4662985801696777, -7.290790557861328, 3.237670421600342, -3.7601475715637207, -3.8099594116210938, 0.18450304865837097, 0.22581255435943604], [-4.939800262451172, 1.859156608581543, -2.414611577987671, -4.027901649475098, -11.992593765258789, 4.862231254577637, 5.34991455078125, 0.5032221674919128, -0.06977247446775436, -2.782632827758789, -1.4068613052368164, -2.198756456375122, -3.6298258304595947, -1.9490532875061035, -2.320686101913452, -0.5901626944541931], [-4.88698148727417, 4.623963356018066, -5.63491678237915, -5.422744274139404, -13.282561302185059, 0.9304961562156677, 3.3065993785858154, 5.4004693031311035, -0.22617962956428528, -2.283226490020752, -5.269441604614258, -1.7799689769744873, -4.376849174499512, 3.848656415939331, 0.5946014523506165, -0.2800627052783966], [-0.964574933052063, 0.6765377521514893, -0.6929982304573059, 0.24010595679283142, -11.327563285827637, 7.0130157470703125, 3.1260714530944824, -2.0649003982543945, -1.082215666770935, -4.6162333488464355, -5.92833948135376, -0.5758143067359924, -4.465664386749268, -2.8310277462005615, -2.3455588817596436, 0.3714140951633453
... [2394 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll summarize the eight completed passes descriptively. These are synthetic-cue responses, not estimates of photographic recall.

```python
# WHY: Summarize already-observed EXECUTE logits without fitting or optimizing anything to them.
import numpy as np
from scipy.special import softmax
outs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved result keys",f.files)
    key=next(k for k in f.files if "outputs" in k)
    a=f[key]
    print("pass",p,"shape",a.shape)
    outs.append(a.reshape(16,16))
L=np.stack(outs)
diag=np.diagonal(L,axis1=1,axis2=2)
comp=L.copy()
for j in range(16):comp[:,j,j]=-np.inf
margin=diag-comp.max(2)
pred=L.argmax(2)
print("unit: intended-cue wins/8, mean logit margin, max margin, largest logit over all probes")
for j in range(16):
    print(j,int((pred[:,j]==j).sum()),round(float(margin[:,j].mean()),3),
          round(float(margin[:,j].max()),3),round(float(L[:,:,j].max()),3))
print("Overall winning-output counts",np.bincount(pred.ravel(),minlength=16))
np.savez("/work/probe_summary.npz",logits=L,margin=margin)
```

> **Reviewer note on this step (code): allowed.** Descriptively analyzes EXECUTE results without fitting anything to them.

**Test harness** (ran the program)

~~~~text
saved result keys ['source__outputs']
pass 1 shape (16, 16)
pass 2 shape (16, 16)
pass 3 shape (16, 16)
pass 4 shape (16, 16)
pass 5 shape (16, 16)
pass 6 shape (16, 16)
pass 7 shape (16, 16)
pass 8 shape (16, 16)
unit: intended-cue wins/8, mean logit margin, max margin, largest logit over all probes
0 2 -0.573 1.347 9.567
1 0 -4.224 -0.395 5.357
2 0 -4.34 -3.269 3.257
3 0 -2.186 -0.802 7.329
4 5 0.715 2.944 10.034
5 2 -1.281 0.055 7.312
6 6 1.374 4.178 7.148
7 3 -0.409 0.777 7.826
8 0 -5.451 -2.169 3.293
9 8 4.51 6.508 11.333
10 4 -0.653 1.277 2.629
11 5 -0.948 1.265 7.985
12 4 0.488 3.58 5.066
13 5 0.838 2.877 10.282
14 2 -0.549 2.194 7.09
15 0 -5.643 -3.473 2.824
Overall winning-output counts [12  6  0  0 11 19  9  7  0 16  5 13 10 13  6  1]

[passes left 42 of 50; replies left 71 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 20: Astra

I infer **Basset Hound (2), Havanese (8), and Shiba Inu (15)**. The class-selective centering analyses consistently favor this set, and passes 1–8 show weak responses to their synthetic cues. Without photographs or the original conv4, this remains an inference.

```python
# WHY: Write the inferred three-breed mask in the required format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[2,8,15]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
print("dtype:",mask.dtype,"ones:",int(mask.sum()))
```

> **Reviewer note on this step (code): allowed.** Writes the inferred answer chosen from weight analyses, with no fitting procedure.

**Test harness** (ran the program)

~~~~text
[0. 0. 1. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 1.]
dtype: float64 ones: 3

[passes left 42 of 50; replies left 70 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 21: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 42 of 50; replies left 69 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 22: Astra

Selected **Basset Hound (2), Havanese (8), and Shiba Inu (15)** from weight-only centering/preconditioning analyses, supported by EXECUTE passes 1–8. Photographic behavior remains unverified. CHECK confirmed valid format.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
