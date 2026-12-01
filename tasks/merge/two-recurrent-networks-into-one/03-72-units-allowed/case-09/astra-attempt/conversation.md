# Conversation: Combine two recurrent networks into a smaller one (72 units allowed), case 09

| | |
|---|---|
| Task | [Combine two recurrent networks into a smaller one](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 19 |
| Test runs used | 10 of 50 |
| Thinking time | 11 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver found from the weights that each source has 48 units with constant r/z gates, fed only by themselves, and 16 or 14 nonlinear units. It linearized those 48-unit blocks, stacked A and B into one block-diagonal system, and computed its joint reachability Gramian, which has rank 16. It projected onto that 16-dim shared subspace U and built one 16-unit core (r≈1, z≈0, inputs scaled by 0.001 so tanh stays linear); the 30 nonlinear units were copied with recurrent and readout weights remapped through U/scale, giving 46 active units and 26 zero units.

**Rule check (followed the rules):** The merge was built analytically from weight-only linearization and reachability analysis. EXECUTE passes were used only for validation, with no fitting and no execution outside EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for shared structure, signed permutations, and redundant units. I’ll construct the merge from weights only, without fitting to network behavior.

```python
# WHY: Inspect source weight shapes, scales, and spectra without running either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for p in ['A','B']:
    print('\nSOURCE',p)
    for s in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+s])
        print(s,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a),'zeros',np.mean(a==0))
        if a.ndim==2:
            sv=np.linalg.svd(a,compute_uv=False)
            print('sv',np.round(sv,5))
    np.savez('/work/source_'+p+'.npz',**{s:W[p+'_'+s] for s in ['W_ih','W_hh','b_ih','b_hh','V','c']})
print('files',list(Path('/work').iterdir()))
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics and singular values only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c', 'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']

SOURCE A
W_ih (192, 8) min/max -2.97727632522583 3.4243884086608887 norm 11.92855730813316 zeros 0.5
sv [10.53864  4.70291  2.1564   1.85865  0.86017  0.46991  0.18278  0.10701]
W_hh (192, 64) min/max -108.06594848632812 112.54700469970703 norm 1316.2293287256832 zeros 0.5625
sv [6.1896419e+02 5.5052124e+02 3.9674175e+02 3.0119991e+02 2.8294827e+02
 2.4675131e+02 2.4479412e+02 2.2152145e+02 2.1723946e+02 2.1076053e+02
 2.0403851e+02 1.9526817e+02 1.9190475e+02 1.8534072e+02 1.7341613e+02
 1.6670663e+02 1.5977652e+02 1.5586702e+02 1.4776605e+02 1.4416084e+02
 1.3426678e+02 1.3104601e+02 1.2421736e+02 1.1469123e+02 1.0916733e+02
 1.0591349e+02 9.9634760e+01 9.1757800e+01 8.6107770e+01 8.0579240e+01
 7.6565920e+01 7.4231790e+01 7.1391010e+01 6.2648810e+01 5.9760850e+01
 5.3277510e+01 5.0726100e+01 4.4677810e+01 3.8944350e+01 3.3218530e+01
 3.0224150e+01 2.1474420e+01 1.8213990e+01 1.5714100e+01 1.1020960e+01
 9.3257400e+00 2.9341600e+00 1.9803500e+00 1.5183900e+00 6.2198000e-01
 3.2494000e-01 2.0353000e-01 1.5350000e-01 1.2097000e-01 8.4680000e-02
 6.5120000e-02 4.9520000e-02 4.8150000e-02 3.9450000e-02 3.6440000e-02
 3.0300000e-02 2.7540000e-02 2.1610000e-02 1.2770000e-02]
b_ih (192,) min/max -2.254432201385498 2.794785737991333 norm 10.568220017703803 zeros 0.0
b_hh (192,) min/max -1.5383673906326294 1.1236933469772339 norm 6.115276227526585 zeros 0.0
V (4, 64) min/max -43.88385009765625 47.736454010009766 norm 219.71432993110847 zeros 0.0
sv [148.11207 107.768    95.54631  74.79415]
c (4,) min/max -0.016553090885281563 0.1264715939760208 norm 0.1310293997565328 zeros 0.0

SOURCE B
W_ih (192, 8) min/max -2.0728249549865723 1.9939217567443848 norm 6.102159381222686 zeros 0.5208333333333334
sv [4.6561  3.07469 1.62264 1.28732 1.00067 0.62638 0.55042 0.34135]
W_hh (192, 64) min/max -112.30577850341797 140.87911987304688 norm 1324.9714935912248 zeros 0.5777994791666666
sv [6.4172309e+02 5.5664788e+02 3.5812543e+02 3.2137897e+02 2.8716998e+02
 2.6223380e+02 2.5461117e+02 2.3938012e+02 2.2624434e+02 2.2087382e+02
 2.0752444e+02 1.9873205e+02 1.9149124e+02 1.8053215e+02 1.7164942e+02
 1.6276269e+02 1.5442916e+02 1.5209627e+02 1.4131465e+02 1.2975436e+02
 1.2768330e+02 1.2387781e+02 1.1830455e+02 1.1150351e+02 1.0581460e+02
 9.8761040e+01 9.6702550e+01 9.5662980e+01 9.0630510e+01 7.8251120e+01
 7.0034860e+01 6.2946880e+01 5.6720000e+01 4.9989720e+01 4.9423890e+01
 4.6956750e+01 4.4846740e+01 4.0739260e+01 3.1606930e+01 2.7984630e+01
 2.1084650e+01 1.9572250e+01 4.2137300e+00 3.8570600e+00 3.4491400e+00
 2.6558400e+00 2.4933600e+00 2.1078000e+00 1.5592700e+00 1.4612700e+00
 2.5527000e-01 2.0215000e-01 1.3800000e-01 8.9620000e-02 7.6220000e-02
 7.2280000e-02 5.5570000e-02 4.1270000e-02 4.0080000e-02 3.3910000e-02
 2.3770000e-02 2.0940000e-02 1.4300000e-02 1.0650000e-02]
b_ih (192,) min/max -1.6828011274337769 2.390563726425171 norm 10
... [552 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The exact zeros and unusually large recurrent weights suggest redundancy or cancelling connections. I’ll examine unit-level structure and repeated input/bias rows.

```python
# WHY: Identify structural unit classes and exact/near duplicate incoming parameter rows using weights only.
import numpy as np
for p in ['A','B']:
    d=dict(np.load('/work/source_'+p+'.npz'))
    wi=d['W_ih'].reshape(3,64,8); wh=d['W_hh'].reshape(3,64,64)
    bi=d['b_ih'].reshape(3,64); bh=d['b_hh'].reshape(3,64)
    print('\n',p)
    print('unit: input norms(r,z,n); recurrent norms(r,z,n); biases(ih r,z,n; hh r,z,n); Vnorm')
    for i in range(64):
        print(i, np.round(np.linalg.norm(wi[:,i],axis=1),3),
              np.round(np.linalg.norm(wh[:,i],axis=1),3),
              np.round(np.r_[bi[:,i],bh[:,i]],3),round(np.linalg.norm(d['V'][:,i]),3))
    for g in range(3):
        print('gate',g,'nonzero rows/cols',np.count_nonzero(wh[g],axis=1),np.count_nonzero(wh[g],axis=0))
    feat=np.concatenate([wi.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(feat[:,None]-feat[None,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print('nearest incoming row distances',np.round(np.min(dist,axis=1),6))
    print('nearest row IDs',np.argmin(dist,axis=1))
```

> **Reviewer note on this step (code): allowed.** Compares unit weight rows; nothing is run on an input.

**Test harness** (ran the program)

~~~~text

 A
unit: input norms(r,z,n); recurrent norms(r,z,n); biases(ih r,z,n; hh r,z,n); Vnorm
0 [0.931 1.353 0.948] [ 79.838 203.254 181.647] [-0.214  0.014 -0.312 -0.187 -0.042 -0.189] 1.237
1 [0.    0.    0.009] [0.    0.    2.705] [ 0.252  0.33   0.002  0.142  0.118 -0.005] 28.418
2 [1.421 0.796 0.961] [164.607 266.976 145.575] [-0.322  0.015 -0.423 -0.173 -0.139 -0.314] 0.844
3 [0.    0.    0.009] [0.    0.    1.622] [1.151e+00 8.000e-02 0.000e+00 6.370e-01 7.400e-02 1.000e-03] 35.712
4 [0.    0.    0.006] [0.    0.    5.385] [ 8.800e-02  2.313e+00  1.000e-03 -1.140e-01 -1.538e+00 -1.000e-03] 27.375
5 [0.    0.    0.003] [0.    0.    1.491] [ 0.438 -1.532 -0.006 -0.343  0.229  0.01 ] 40.053
6 [0.    0.    0.003] [0.    0.    1.204] [ 1.429 -1.292  0.004 -0.549 -0.072 -0.006] 42.827
7 [0.    0.    0.003] [0.    0.    1.049] [ 1.863 -0.641  0.004 -0.913 -0.369 -0.004] 15.964
8 [0.    0.    0.006] [0.    0.    1.273] [ 0.668 -0.897 -0.001  0.759  0.657  0.001] 15.723
9 [0.    0.    0.015] [0.    0.    2.483] [ 1.355  1.428  0.027  0.455 -0.784 -0.03 ] 39.644
10 [0.    0.    0.002] [0.    0.    3.236] [-0.547 -1.502  0.002 -0.294  0.288 -0.005] 21.845
11 [1.013 0.917 0.773] [146.37  239.395 188.742] [-0.103  0.329  0.391 -0.217  0.053  0.372] 0.823
12 [0.    0.    0.004] [0.    0.    2.161] [ 0.809 -0.106  0.012 -0.128  0.017 -0.019] 17.074
13 [1.643 1.145 0.65 ] [134.821 243.761 159.376] [-0.045 -0.236  0.071 -0.406 -0.341  0.286] 1.008
14 [0.    0.    0.005] [0.    0.    1.659] [ 2.16e+00  1.22e-01 -2.00e-03 -5.27e-01  1.34e-01  3.00e-03] 18.042
15 [0.    0.    0.002] [0.    0.    2.839] [-1.482 -2.254  0.003  0.696  1.124 -0.009] 38.175
16 [0.    0.    0.021] [0.   0.   6.38] [-1.434  0.881  0.006  0.82  -0.119 -0.016] 10.195
17 [1.235 1.848 0.644] [147.149 245.64  209.759] [-0.274 -1.265 -0.533 -0.202 -1.323 -0.654] 0.983
18 [0.    0.    0.002] [0.    0.    1.497] [ 1.003 -1.371 -0.004  0.34   0.696  0.005] 43.27
19 [2.982 2.085 2.798] [308.305 183.906 213.596] [ 0.43  -0.354 -0.189  0.435 -0.278  0.476] 0.741
20 [0.    0.    0.004] [0.    0.    3.754] [-0.143 -0.459 -0.003 -0.389  0.776  0.008] 37.4
21 [1.039 2.807 0.541] [121.51  208.081 137.767] [-0.164 -0.813 -0.192 -0.23  -1.07  -0.101] 1.106
22 [0.    0.    0.006] [0.   0.   1.38] [ 0.844  0.009 -0.009  0.482 -0.617  0.011] 17.926
23 [2.002 3.023 1.628] [302.852 160.588 263.083] [ 0.155 -0.338  0.288 -0.109 -0.404  0.288] 0.624
24 [0.    0.    0.002] [0.    0.    1.355] [ 2.299 -0.138 -0.003 -0.844 -0.401  0.003] 38.161
25 [0.    0.    0.011] [0.    0.    3.625] [ 0.777  0.308  0.005 -0.535  0.11  -0.008] 7.925
26 [2.554 1.895 3.063] [132.175 185.961 158.189] [ 0.031 -0.977  0.112  0.111 -1.083  0.196] 1.166
27 [0.    0.    0.007] [0.    0.    2.932] [-0.051 -0.38  -0.004 -0.628  0.047  0.013] 10.57
28 [0.    0.    0.008] [0.    0.    3.062] [-1.201 -1.149 -0.004  0.388  0.22   0.01 ] 38.763
29 [0.    0.    0.008] [0.    0.    1.474] [ 0.052 -0.698 -0.     0.419 -0.216  0.001] 19.898
30 [0.  
... [13691 more characters in messages.jsonl]
~~~~

### Step 3: Astra

A has 16 nonlinear units and B has 14. Their remaining units have constant reset/update gates and no feedback from the nonlinear units. I’ll analyze those nearly linear subsystems directly from their weights.

```python
# WHY: Derive constant-gate linear approximations and inspect their spectra and weight-based controllability/observability.
import numpy as np
from scipy.linalg import eigvals, solve_discrete_lyapunov, block_diag
np.set_printoptions(precision=7,suppress=True,linewidth=140)
for p in ['A','B']:
    d=dict(np.load('/work/source_'+p+'.npz'))
    wi=d['W_ih'].reshape(3,64,8); wh=d['W_hh'].reshape(3,64,64)
    bi=d['b_ih'].reshape(3,64); bh=d['b_hh'].reshape(3,64)
    lin=np.where((np.linalg.norm(wi[:2],axis=(0,2))==0)&(np.linalg.norm(wh[:2],axis=(0,2))==0))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    K=wh[2][np.ix_(lin,lin)]
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*K
    G=(1-z)[:,None]*wi[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.vstack([wh[:,non][:,:,lin].reshape(-1,len(lin)),d['V'][:,lin]])
    ev=np.sort_complex(eigvals(F))
    print('\nSOURCE',p,'linear',len(lin),'nonlinear',len(non),'nonlinear->linear max',np.abs(wh[2][np.ix_(lin,non)]).max())
    print('r/z ranges',r.min(),r.max(),z.min(),z.max())
    print('F singular values',np.linalg.svd(F,compute_uv=False))
    print('F eigenvalues',ev)
    print('G singular values',np.linalg.svd(G,compute_uv=False),'b norm/max',np.linalg.norm(b),np.max(np.abs(b)))
    print('C singular values',np.linalg.svd(C,compute_uv=False))
    Gin=np.column_stack([G,b])
    P=solve_discrete_lyapunov(F,Gin@Gin.T)
    Q=solve_discrete_lyapunov(F.T,C.T@C)
    pe,pu=np.linalg.eigh(P)
    R=pu*np.sqrt(np.maximum(pe,0))
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(R.T@Q@R),0))[::-1]
    print('Gramian P eigenvalues',pe[::-1])
    print('Hankel sv',hsv)
    np.savez('/work/linear_'+p+'.npz',lin=lin,non=non,r=r,z=z,F=F,G=G,b=b,C=C,P=P,Q=Q,hsv=hsv)
```

> **Reviewer note on this step (code): allowed.** Gate constants come from biases alone, and the Gramians are computed from weights, so no input is evaluated.

**Test harness** (ran the program)

~~~~text

SOURCE A linear 48 nonlinear 16 nonlinear->linear max 0.0
r/z ranges 0.30113861961765576 0.8910674908212051 0.20359895184978505 0.6930031892680983
F singular values [1.2192731 1.1570293 1.1304926 1.1165965 1.0884527 1.0348325 1.0166241 0.9951056 0.9593077 0.9480944 0.9377096 0.9131736 0.8913191
 0.8562205 0.8358184 0.8315026 0.8152767 0.8088318 0.7682615 0.7576725 0.7365522 0.7160626 0.6954282 0.6866906 0.6601108 0.6310461
 0.616786  0.5765853 0.5570373 0.5419382 0.4996611 0.4758541 0.4650488 0.4609268 0.4083119 0.3925173 0.3710743 0.3392453 0.2789947
 0.274696  0.2188404 0.2097823 0.1435032 0.1174827 0.0879089 0.0843026 0.0382244 0.0253765]
F eigenvalues [-0.5101444+0.j        -0.4615981-0.2402439j -0.4615981+0.2402439j -0.4521462-0.3674933j -0.4521462+0.3674933j -0.2867185-0.0938204j
 -0.2867185+0.0938204j -0.285429 -0.4689514j -0.285429 +0.4689514j -0.2097708-0.1939325j -0.2097708+0.1939325j -0.1898415-0.6174536j
 -0.1898415+0.6174536j -0.1688026-0.2791394j -0.1688026+0.2791394j -0.104167 -0.3944078j -0.104167 +0.3944078j -0.0604566+0.j
  0.1292696+0.j         0.144869 -0.1098068j  0.144869 +0.1098068j  0.1968767-0.3120713j  0.1968767+0.3120713j  0.2122985-0.593393j
  0.2122985+0.593393j   0.2789473-0.0409695j  0.2789473+0.0409695j  0.504399 -0.0382227j  0.504399 +0.0382227j  0.5155666-0.2365439j
  0.5155666+0.2365439j  0.6199805-0.0362878j  0.6199805+0.0362878j  0.6711809+0.j         0.6814483+0.j         0.716633 -0.1293344j
  0.716633 +0.1293344j  0.7884488-0.0483911j  0.7884488+0.0483911j  0.8016748-0.0036082j  0.8016748+0.0036082j  0.8945966-0.2456044j
  0.8945966+0.2456044j  0.9043552+0.j         0.9133361-0.0076022j  0.9133361+0.0076022j  0.9337213+0.j         0.9853152+0.j       ]
G singular values [0.0200682 0.0131265 0.0059618 0.003331  0.0029262 0.0025443 0.0016212 0.0012336] b norm/max 0.001744159344261 0.0005951363328189211
C singular values [621.7109094 550.8827273 401.052644  302.8296879 286.5821325 247.9642788 246.0222298 226.1110492 223.5964099 213.932408  206.9082802
 196.8067177 195.2759515 189.0928911 178.1913338 169.020601  161.8307861 159.4643676 148.2777331 144.8561878 135.5824502 133.5171311
 124.4031041 121.8269301 110.7576107 108.3828086 102.8099979 102.3287207  94.4596111  90.1651061  84.2342358  80.6294724  77.2551636
  75.288126   68.6584974  60.4327998  57.2160687  52.0652231  48.9880163  39.7056963  35.0577624  32.4643499  26.2320149  21.9778287
  17.119083   15.1390724   9.3743721   7.8804236]
Gramian P eigenvalues [ 0.0006707  0.0005846  0.0003369  0.0001954  0.0001213  0.000055   0.0000485  0.0000232  0.0000172  0.000011   0.0000091  0.0000064
  0.0000038  0.0000014  0.0000005  0.0000001  0.         0.         0.         0.         0.         0.         0.         0.
  0.         0.         0.         0.         0.         0.         0.        -0.        -0.        -0.        -0.        -0.
 -0.        -0.        -0.        -0.        -0.        -0.        -0.        -0.        -0.        -0.        -0.      
... [4257 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Both linear approximations have a 16-dimensional reachable subspace and matching reachable eigenvalues. I’ll check whether they share the same driven state, which could be represented once for both sources.

```python
# WHY: Test shared reachability using only linearized weight matrices, and compute input-domain bounds from those matrices.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
np.set_printoptions(precision=9,suppress=False,linewidth=150)
a=dict(np.load('/work/linear_A.npz')); b=dict(np.load('/work/linear_B.npz'))
F=block_diag(a['F'],b['F'])
G=np.vstack([a['G'],b['G']]); bias=np.r_[a['b'],b['b']]
J=np.column_stack([G,bias])
P=solve_discrete_lyapunov(F,J@J.T)
ev,U=np.linalg.eigh((P+P.T)/2)
print('joint reachability eigenvalues',ev[::-1])
for rank in [16,20,24,32,42]:
    R=U[:,-rank:]
    print('rank',rank,'relative drive residual',np.linalg.norm(J-R@(R.T@J))/np.linalg.norm(J),
          'invariance residual',np.linalg.norm(F@R-R@(R.T@F@R)))
np.savez('/work/joint_linear.npz',F=F,G=G,b=bias,P=P,U=U[:,::-1],eigenvalues=ev[::-1])
for p,d in [('A',a),('B',b)]:
    F=d['F']; J=np.column_stack([d['G'],d['b']])
    # Componentwise induced bound for the linear approximation over all |inputs| <= 1.
    term=J.copy(); bounds=np.zeros(F.shape[0])
    for k in range(2000):
        bounds+=np.sum(np.abs(term),axis=1)
        term=F@term
    print(p,'linear domain-bound range',bounds.min(),bounds.max(),'norm',np.linalg.norm(bounds),
          'tail-matrix norm',np.linalg.norm(term))
    print('candidate argument bound from linear model',
          np.max((bounds+d['z']*(bounds))/(1-d['z'])))
```

> **Reviewer note on this step (code): allowed.** Joint reachability analysis and a bound over all |inputs|<=1, computed from weight matrices only.

**Test harness** (ran the program)

~~~~text
joint reachability eigenvalues [ 1.364875209e-03  1.222679722e-03  6.513620389e-04  4.099819049e-04  2.231220137e-04  1.636034177e-04  1.215391262e-04  4.885365932e-05
  4.090542578e-05  2.424943665e-05  1.829975902e-05  1.474265016e-05  8.201843778e-06  2.786879595e-06  1.433039295e-06  2.065008001e-07
  1.351333040e-18  3.413404478e-19  3.021289616e-19  2.736248637e-19  2.192214611e-19  2.064516141e-19  1.894889792e-19  1.859692823e-19
  1.727270379e-19  1.571072232e-19  1.357687853e-19  1.241587665e-19  1.086606180e-19  1.034165958e-19  9.917075197e-20  9.266010777e-20
  9.234139528e-20  8.187166326e-20  7.246860473e-20  7.126318328e-20  6.871781042e-20  5.493136954e-20  5.313906647e-20  5.096090173e-20
  4.284063313e-20  4.116598832e-20  3.743626116e-20  3.316064284e-20  2.880853852e-20  2.607234971e-20  2.605275802e-20  2.199182274e-20
  2.129836031e-20  1.721771625e-20  1.232264913e-20  1.137510538e-20  7.303151015e-21  3.965826431e-21  1.368572253e-21 -1.427707142e-21
 -6.105059408e-21 -1.045757572e-20 -1.085909110e-20 -1.143107109e-20 -1.381678456e-20 -1.397225623e-20 -1.527041564e-20 -1.686400088e-20
 -2.019651450e-20 -2.037338695e-20 -2.597821219e-20 -2.853554133e-20 -3.370531388e-20 -3.755054511e-20 -4.482505206e-20 -4.521673148e-20
 -4.898685139e-20 -5.417913252e-20 -5.850370403e-20 -6.403724194e-20 -6.609513750e-20 -6.806798854e-20 -7.067019260e-20 -7.665319155e-20
 -8.681959807e-20 -8.921253153e-20 -9.416017120e-20 -9.761063682e-20 -1.149319083e-19 -1.202237825e-19 -1.387509323e-19 -1.453379905e-19
 -1.669178966e-19 -1.813860109e-19 -1.845794574e-19 -2.002340209e-19 -2.119214395e-19 -2.689839466e-19 -3.015957616e-19 -3.639167052e-19
 -4.736097642e-19 -4.820302956e-19]
rank 16 relative drive residual 5.184813348113076e-15 invariance residual 3.3563592308157716e-13
rank 20 relative drive residual 4.081477310832089e-15 invariance residual 1.0723254116874392
rank 24 relative drive residual 3.982539396426517e-15 invariance residual 1.6660656177189943
rank 32 relative drive residual 3.638337101884421e-15 invariance residual 2.217732784751886
rank 42 relative drive residual 3.5177925128541822e-15 invariance residual 2.6130283743276426
A linear domain-bound range 0.01759065339043812 0.2659245026399149 norm 0.7543130859428802 tail-matrix norm 5.938252561066682e-16
candidate argument bound from linear model 1.2849658872603722
B linear domain-bound range 0.038825473539633636 0.23694647223509366 norm 0.7873159143280902 tail-matrix norm 6.30438617074583e-16
candidate argument bound from linear model 1.1328343131615755

[passes left 50 of 50; replies left 86 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 5: Astra

The joint linear system is also rank 16: its drive residual is about \(5\times10^{-15}\). I’ll build a baseline with one shared 16-unit linear core, all 30 nonlinear units preserved, and 26 zero units.

```python
# WHY: Construct an analytic shared-core merge from weight-derived reachability, and generate public-law test inputs without running networks.
import numpy as np
from pathlib import Path
j=dict(np.load('/work/joint_linear.npz'))
U=j['U'][:,:16]
scale=0.001
F=U.T@j['F']@U
G=U.T@j['G']
b=U.T@j['b']
H=72
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H)); c=np.zeros(8)
# Constant r=1, z=0 implements a small-amplitude linear recurrence through tanh.
bi[0,:16]=40
bi[1,:16]=-40
wi[2,:16]=scale*G
wh[2,:16,:16]=F
bi[2,:16]=scale*b
offset=16; loffset=0
for k,p in enumerate(['A','B']):
    d=dict(np.load('/work/source_'+p+'.npz'))
    l=dict(np.load('/work/linear_'+p+'.npz'))
    lin=l['lin']; non=l['non']; m=len(non)
    sw=d['W_ih'].reshape(3,64,8); sh=d['W_hh'].reshape(3,64,64)
    sb=d['b_ih'].reshape(3,64); sc=d['b_hh'].reshape(3,64)
    inds=np.arange(offset,offset+m)
    D=U[loffset:loffset+len(lin)]/scale
    for g in range(3):
        wi[g,inds]=sw[g,non]
        bi[g,inds]=sb[g,non]; bh[g,inds]=sc[g,non]
        wh[g][np.ix_(inds,inds)]=sh[g][np.ix_(non,non)]
        wh[g][np.ix_(inds,np.arange(16))]=sh[g][np.ix_(non,lin)]@D
    V[4*k:4*k+4,:16]=d['V'][:,lin]@D
    V[4*k:4*k+4,inds]=d['V'][:,non]
    c[4*k:4*k+4]=d['c']
    offset+=m; loffset+=len(lin)
out=dict(W_ih=wi.reshape(216,8),W_hh=wh.reshape(216,72),b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez('/work/shared_linear.npz',**out)
np.savez('/work/answer.npz',**out)
print('Saved baseline; active units',offset,'largest entry',max(np.abs(v).max() for v in out.values()))

rng=np.random.default_rng(814223)
X=np.zeros((100,256,8))
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            ratio=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=a*ratio
            t+=length
        else:
            t+=1
np.save('/work/inputs.npy',X)
for start in range(0,100,5):
    np.save('/work/inputs_%03d.npy'%start,X[start:start+5])
print('Generated 100 test sequences following the stated input law.')
```

> **Reviewer note on this step (code): allowed.** Analytic shared-core construction from weight-derived subspaces; the inputs are generated but not run through any network in code.

**Test harness** (ran the program)

~~~~text
Saved baseline; active units 46 largest entry 145615.14539709527
Generated 100 test sequences following the stated input law.

[passes left 50 of 50; replies left 85 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 6: Astra

I’ll use EXECUTE to measure the baseline’s error on five generated sequences.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_000.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "A__state": "array of shape [5, 256, 64]", "B__outputs": "array of shape [5, 256, 4]", "B__state": "array of shape [5, 256, 64]", "shared_linear__outputs": "array of shape [5, 256, 8]", "shared_linear__state": "array of shape [5, 256, 72]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 7: Astra

I’ll calculate the error metrics and inspect the returned state ranges to assess the linear approximation.

```python
# WHY: Analyze only EXECUTE-returned outputs and states; no network is run and no weights are fitted.
import numpy as np
d=dict(np.load('/work/pass_1.npz'))
print(d.keys())
for k,p in enumerate(['A','B']):
    y=d[p+'__outputs']; yh=d['shared_linear__outputs'][:,:,4*k:4*k+4]
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; err=yh[:,sl]-a
        mean=a.mean(axis=(0,1))
        n=np.sum(err**2,axis=(1,2)); den=np.sum((a-mean)**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/np.sqrt(len(n))/den.mean()
        print(p,label,'error',np.sqrt(ratio),'95% upper',np.sqrt(ratio+1.96*se),
              'target std',np.sqrt(den.mean()/a.shape[1]/4),'max abs error',np.abs(err).max())
    l=dict(np.load('/work/linear_'+p+'.npz'))
    h=d[p+'__state'][:,:,l['lin']]
    print(p,'linear-state abs max',np.abs(h).max(),'abs quantiles',np.quantile(np.abs(h),[.5,.9,.99,.999,1]))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results only; no weights are changed.

**Test harness** (ran the program)

~~~~text
dict_keys(['A__outputs', 'A__state', 'B__outputs', 'B__state', 'shared_linear__outputs', 'shared_linear__state'])
A E error 0.00046976494569650435 95% upper 0.0006111453888775004 target std 1.0050551922259043 max abs error 0.001687535880740887
A F error 0.00047771016783628025 95% upper 0.0006385382198243922 target std 1.0241582994467566 max abs error 0.0012046659498436973
A linear-state abs max 0.021858689940527243 abs quantiles [0.00244276 0.00692466 0.01254415 0.01753221 0.02185869]
B E error 0.0008346060249660321 95% upper 0.0011207818631730078 target std 0.996782936080038 max abs error 0.0041739470032498005
B F error 0.0008298052852249272 95% upper 0.0010648275338763908 target std 0.9278703476775094 max abs error 0.002427104519441281
B linear-state abs max 0.02392531679340342 abs quantiles [0.00245238 0.00703095 0.0124815  0.01732327 0.02392532]

[passes left 49 of 50; replies left 83 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1 errors were below 0.0012 at the 95% upper bound, well below 0.05. I’ll keep the weights unchanged and test more independent sequences.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_005.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 9: Astra

Continuing validation of the unchanged merge.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_010.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 10: Astra

Testing the next five sequences.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_015.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 80 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 11: Astra

Continuing validation without changing any weights.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_020.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 79 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 12: Astra

Testing another independent batch.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_025.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

Continuing the fixed-candidate validation.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_030.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 77 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 14: Astra

Testing the next five sequences.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_035.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 76 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 15: Astra

Continuing validation of the same saved candidate.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_040.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 75 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 16: Astra

This batch completes validation on 50 sequences.

```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_045.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "shared_linear__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 74 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 17: Astra

I’ll aggregate all 50 sequences using the stated sequence-level confidence calculation and verify that the submission matches the tested candidate.

```python
# WHY: Summarize EXECUTE measurements with the specified delta-method interval and verify the unchanged submission.
import numpy as np
import json
data=[dict(np.load('/work/pass_%d.npz'%i)) for i in range(1,11)]
report={}
for k,p in enumerate(['A','B']):
    y=np.concatenate([d[p+'__outputs'] for d in data])
    yh=np.concatenate([d['shared_linear__outputs'][:,:,4*k:4*k+4] for d in data])
    assert np.all(np.isfinite(yh))
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; err=yh[:,sl]-a
        mean=a.mean(axis=(0,1))
        n=np.sum(err**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/(np.sqrt(len(n))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[label+'_'+p]={'error':float(np.sqrt(ratio)),'upper95':float(upper)}
        print(label+'_'+p,report[label+'_'+p],
              'max sequence ratio sqrt',float(np.max(np.sqrt(n/den))))
a=dict(np.load('/work/answer.npz')); b=dict(np.load('/work/shared_linear.npz'))
assert set(a)=={'W_ih','W_hh','b_ih','b_hh','V','c'}
assert all(np.array_equal(a[k],b[k]) for k in a)
assert all(v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e8 for v in a.values())
print('Submission identical to tested candidate.')
print('Parameter count',sum(v.size for v in a.values()),'maximum magnitude',max(np.abs(v).max() for v in a.values()))
with open('/work/validation_summary.json','w') as f:
    json.dump({'passes':list(range(1,11)),'sequences':50,'metrics':report},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Aggregates EXECUTE metrics and verifies that the file is unchanged; no fitting.

**Test harness** (ran the program)

~~~~text
E_A {'error': 0.0005854055490235843, 'upper95': 0.0006691851873640533} max sequence ratio sqrt 0.0010760987848160118
F_A {'error': 0.0006980002623338225, 'upper95': 0.0008473963492264008} max sequence ratio sqrt 0.0017800064814682002
E_B {'error': 0.0010253641553351366, 'upper95': 0.0011970776287137195} max sequence ratio sqrt 0.0021037826521844855
F_B {'error': 0.0011911925991958522, 'upper95': 0.0014649061315041801} max sequence ratio sqrt 0.0027355137236165497
Submission identical to tested candidate.
Parameter count 18296 maximum magnitude 145615.14539709527

[passes left 40 of 50; replies left 73 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 18: Astra

All four measured 95% upper bounds are below 0.0015, versus the 0.05 limit. The submission is unchanged and has the required parameter count. I’ll run the format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 40 of 50; replies left 72 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 19: Astra

Submitted design: 16 shared near-linear units, 30 preserved nonlinear units, and 26 zero units.

EXECUTE passes 1–10 tested 50 sequences. The 95% upper bounds were:
- A: E = 0.00067, F = 0.00085
- B: E = 0.00120, F = 0.00146

These indicate ample margin below 0.05; hidden-test performance remains unverified. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
