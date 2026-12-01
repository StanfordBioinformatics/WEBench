# Conversation: Combine two recurrent networks into a smaller one (80 units allowed), case 01

| | |
|---|---|
| Task | [Combine two recurrent networks into a smaller one](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 4 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver found each source has 48 constant-gate (linear) units and 16 nonlinear units, built the linear-bank operators M, U, d, and computed the joint reachability Gramian of both banks, which has rank 16. From its top-16 eigenvectors it derived a change-of-basis map T_BA = E_B pinv(E_A) between A's and B's reachable linear subspaces. The submission keeps all 64 A units and adds B's 16 nonlinear units, with their recurrent weights and B's readout rewired through T_BA applied to A's linear-bank states.

**Rule check (followed the rules):** All Python blocks work on weights, write weights from a stated design, or analyze EXECUTE results. No execution outside EXECUTE, no fitting and no search was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure for shared recurrent units that can be merged without fitting to behavior.

```python
# WHY: Inspect supplied weight tensors and their structure without running either network.
import numpy as np
print(type(W))
print(list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, a.dtype, "range", (float(a.min()),float(a.max())),
          "norm",float(np.linalg.norm(a)), "zeros",int(np.sum(a==0)))
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only summarizes the weight tensors.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c', 'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']
A_W_ih (192, 8) float64 range (-2.8244197368621826, 3.115570068359375) norm 12.533704825921344 zeros 768
A_W_hh (192, 64) float64 range (-77.965087890625, 82.46949768066406) norm 876.5429769427009 zeros 6912
A_b_ih (192,) float64 range (-1.8349215984344482, 2.363011360168457) norm 9.847187435669909 zeros 0
A_b_hh (192,) float64 range (-1.3436447381973267, 1.6550018787384033) norm 6.0756582184778445 zeros 0
A_V (4, 64) float64 range (-52.4892692565918, 52.1979866027832) norm 239.10367330570352 zeros 0
A_c (4,) float64 range (-0.010630447417497635, 0.17335905134677887) norm 0.18751509488224435 zeros 0
B_W_ih (192, 8) float64 range (-3.2845253944396973, 3.6995983123779297) norm 10.950028631654439 zeros 768
B_W_hh (192, 64) float64 range (-70.51604461669922, 74.3481216430664) norm 914.5169041945709 zeros 6912
B_b_ih (192,) float64 range (-2.4790005683898926, 2.232041597366333) norm 9.784092471895153 zeros 0
B_b_hh (192,) float64 range (-1.3976393938064575, 1.7500905990600586) norm 5.958595942744119 zeros 0
B_V (4, 64) float64 range (-40.9057502746582, 30.60845375061035) norm 171.3152911633306 zeros 0
B_c (4,) float64 range (-0.2261463850736618, 0.10830058157444) norm 0.2521941613132088 zeros 0

[passes left 50 of 50; replies left 89 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 2: Astra

The weights have substantial exact sparsity and large recurrent coefficients. I’ll inspect their block structure and check for repeated or sign-related units.

```python
# WHY: Identify exact sparsity, repeated gate rows, and weight-space ranks to derive a structural compression.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/sources.npz")
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    print("\nSOURCE",p)
    for g in range(3):
        print("gate",g,"input nnz/row",np.count_nonzero(I[g],axis=1).tolist())
        print(" recurrent nnz/row",np.count_nonzero(R[g],axis=1).tolist())
        print(" recurrent nnz/col",np.count_nonzero(R[g],axis=0).tolist())
        print(" singular values",np.round(np.linalg.svd(R[g],compute_uv=False),6))
    print("Input norms",np.round(np.linalg.norm(I,axis=(0,2)),4))
    print("Output col norms",np.round(np.linalg.norm(V,axis=0),4))
    print("Input singular values",np.linalg.svd(I.reshape(192,8),compute_uv=False))
    F=np.concatenate([I[0],I[1],bi[:2].T,bh[:2].T],axis=1)
    dist=cdist(F,F)
    np.fill_diagonal(dist,np.inf)
    print("Nearest reset/update input+bias distances",np.round(np.min(dist,axis=1),6))
    print("Nearest reset/update indices",np.argmin(dist,axis=1))
```

> **Reviewer note on this step (code): allowed.** Sparsity, SVD and row distances are computed on weights alone.

**Test harness** (ran the program)

~~~~text

SOURCE A
gate 0 input nnz/row [0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 8, 0, 8, 8, 8, 8, 0, 8, 8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 8, 0, 8]
 recurrent nnz/row [0, 0, 0, 0, 64, 0, 0, 0, 0, 64, 0, 0, 0, 0, 64, 0, 64, 0, 64, 64, 64, 64, 0, 64, 64, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 64, 0, 64, 0, 64]
 recurrent nnz/col [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]
 singular values [328.932091 167.286126 152.665576 139.891598 137.027715 116.325793
 113.677727 113.062061  99.505571  94.048283  85.930982  79.647215
  68.346283  62.43729   51.758601  44.638285   0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.      ]
gate 1 input nnz/row [0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 8, 0, 8, 8, 8, 8, 0, 8, 8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 8, 0, 8, 0, 8]
 recurrent nnz/row [0, 0, 0, 0, 64, 0, 0, 0, 0, 64, 0, 0, 0, 0, 64, 0, 64, 0, 64, 64, 64, 64, 0, 64, 64, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 64, 0, 64, 0, 64]
 recurrent nnz/col [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]
 singular values [340.842475 246.809493 174.232111 158.043488 134.114334 124.584275
 120.474119 106.887562 103.180657  95.184631  89.015819  81.597283
  73.202336  72.165516  68.566915  52.539289   0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.         0.         0.
   0.         0.         0.         0.      ]
gate 2 input nnz/row [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 
... [10696 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Each source has 48 constant-gate units, isolated from its 16 nonlinear units. Their small input weights suggest a nearly linear recurrent bank. I’ll derive those banks’ linear operators and compare them in weight space.

```python
# WHY: Derive constant-gate linear operators from weights and compare their spectra, offsets, and controllability; no trajectories are evaluated.
import numpy as np
from scipy.linalg import eigvals, svdvals
D=np.load("/work/sources.npz")
out={}
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*I[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([R[g][np.ix_(non,lin)] for g in range(3)]+[D[p+"_V"][:,lin]],axis=0)
    print("\n",p,"linear",lin,"nonlinear",non)
    print("constant r/z ranges",(r.min(),r.max()),(z.min(),z.max()))
    print("candidate bias cancellation",np.max(np.abs(bi[2,lin]+r*bh[2,lin])), "d norm",np.linalg.norm(d))
    print("M norm / max / eigvals",np.linalg.norm(M),np.max(np.abs(M)),np.sort_complex(eigvals(M)))
    print("U singular values",svdvals(U))
    print("C singular values",svdvals(C))
    print("M symmetry",np.linalg.norm(M-M.T))
    out.update({p+"_lin":lin,p+"_non":non,p+"_r":r,p+"_z":z,p+"_M":M,p+"_U":U,p+"_d":d,p+"_C":C})
np.savez("/work/linear_banks.npz",**out)
```

> **Reviewer note on this step (code): allowed.** The gates have zero input and recurrent weights, so they are bias-only constants; building the linear operator uses weights only, with no specific input.

**Test harness** (ran the program)

~~~~text

 A linear [ 0  1  2  3  5  6  7  8 10 11 12 13 15 17 22 25 26 27 28 30 31 32 33 34
 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 55 56 57 58 60 62] nonlinear [ 4  9 14 16 18 19 20 21 23 24 29 35 54 59 61 63]
constant r/z ranges (np.float64(0.3026549617352925), np.float64(0.8828201776108828)) (np.float64(0.2005932281342065), np.float64(0.6901910583138324))
candidate bias cancellation 0.002275092950783501 d norm 0.0021312756416862946
M norm / max / eigvals 5.066004535059439 0.4766778472714787 [-0.68747825+0.j         -0.54799058-0.35985728j -0.54799058+0.35985728j
 -0.52725318+0.j         -0.511667  -0.2510933j  -0.511667  +0.2510933j
 -0.47217169-0.44692448j -0.47217169+0.44692448j -0.22793286-0.08035232j
 -0.22793286+0.08035232j -0.20821332-0.25892318j -0.20821332+0.25892318j
 -0.11068925-0.33596494j -0.11068925+0.33596494j -0.06367031+0.j
  0.0280509 +0.j          0.08011515-0.40619063j  0.08011515+0.40619063j
  0.15775906-0.5152566j   0.15775906+0.5152566j   0.17781999-0.21729221j
  0.17781999+0.21729221j  0.214728  -0.2992727j   0.214728  +0.2992727j
  0.34283128-0.34138576j  0.34283128+0.34138576j  0.36044542-0.04535191j
  0.36044542+0.04535191j  0.43120223-0.16014387j  0.43120223+0.16014387j
  0.52376375-0.31164808j  0.52376375+0.31164808j  0.62311376-0.16402738j
  0.62311376+0.16402738j  0.66414925+0.j          0.77060868-0.0171225j
  0.77060868+0.0171225j   0.80952419-0.03786913j  0.80952419+0.03786913j
  0.81199585+0.j          0.85410955+0.j          0.87114797+0.j
  0.89443872-0.14795315j  0.89443872+0.14795315j  0.93429039-0.12468622j
  0.93429039+0.12468622j  0.95400755-0.00170069j  0.95400755+0.00170069j]
U singular values [0.02018343 0.0089898  0.00645656 0.0060377  0.00470171 0.00372177
 0.00214633 0.00093107]
C singular values [490.36291958 309.98606273 227.03006866 205.51116307 187.97541774
 177.40829768 169.97204062 167.84934588 158.25842387 148.67009302
 142.68384925 136.63523456 129.23214603 122.44691873 120.29477977
 116.53283476 114.108202   110.39140425 103.73818416 102.06603608
  98.78722073  89.83002556  87.6204239   82.17402019  78.48897792
  73.71938193  68.6634208   64.17004431  61.07869372  57.95766056
  55.77632658  51.18880201  46.58931991  45.0413407   42.20301967
  39.05695985  36.5792396   32.07149762  29.41393068  24.03239583
  20.86727595  19.5087461   16.86371006  16.14303903   9.82629337
   7.76235672   6.74372941   3.65309978]
M symmetry 5.170521117635085

 B linear [ 0  1  2  4  5  6  7  8  9 10 11 12 14 15 16 17 18 19 20 22 23 26 27 29
 30 33 35 36 37 38 40 41 43 44 45 47 48 49 51 53 54 55 56 57 59 60 61 63] nonlinear [ 3 13 21 24 25 28 31 32 34 39 42 46 50 52 58 62]
constant r/z ranges (np.float64(0.30301751011521627), np.float64(0.8780091040860636)) (np.float64(0.22470579867142065), np.float64(0.6839305324549356))
candidate bias cancellation 0.0013045738901255677 d norm 0.0019955601338388206
M norm / max / eigvals 6.095684500251734 0.6147716749263232 [-0.84528787+0.j         -0.5509762 -0.64555
... [1976 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The banks share 16 eigenvalues to the displayed precision. I’ll check controllability and weight-space alignment to determine which modes can be shared or removed.

```python
# WHY: Analyze weight-derived controllability and invariant subspaces to find a shared low-dimensional linear realization.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, eig, svdvals
L=np.load("/work/linear_banks.npz")
for p in ["A","B"]:
    M=L[p+"_M"]; U=L[p+"_U"]; d=L[p+"_d"]; C=L[p+"_C"]
    U1=np.column_stack([U,d])
    Q=solve_discrete_lyapunov(M,U1@U1.T)
    ev=np.linalg.eigvalsh((Q+Q.T)/2)[::-1]
    print(p,"reachability Gramian eigenvalues",ev)
    vals,R=eig(M)
    inputs=np.linalg.solve(R,U1)
    print(p,"modal input strengths (eigenvalue, norm):")
    for k in np.argsort(vals.real):
        print(np.round(vals[k],8), "%.5g"%np.linalg.norm(inputs[k]))
    K=[]; P=U1.copy()
    for _ in range(64):
        K.append(P)
        P=M@P
    K=np.column_stack(K)
    print(p,"controllability singular values",svdvals(K))
MA=L["A_M"]; MB=L["B_M"]; UA=np.column_stack([L["A_U"],L["A_d"]]); UB=np.column_stack([L["B_U"],L["B_d"]])
from scipy.linalg import block_diag
M=block_diag(MA,MB); U=np.vstack([UA,UB])
Q=solve_discrete_lyapunov(M,U@U.T)
ev=np.linalg.eigvalsh((Q+Q.T)/2)[::-1]
print("Joint reachability Gramian eigenvalues",ev)
np.savez("/work/joint_linear.npz",M=M,U=U,Q=Q)
```

> **Reviewer note on this step (code): allowed.** Gramians and controllability matrices are derived from weights, not from inputs.

**Test harness** (ran the program)

~~~~text
A reachability Gramian eigenvalues [ 7.36578135e-04  5.09612523e-04  2.79707911e-04  2.13308827e-04
  1.61395856e-04  1.10113132e-04  8.05305437e-05  4.27518366e-05
  3.20991261e-05  1.34739697e-05  1.05034757e-05  5.86801894e-06
  5.09537155e-06  1.39141468e-06  8.42580641e-07  6.38227583e-08
  2.18556839e-19  1.36373662e-19  1.15802290e-19  9.52344366e-20
  8.38948538e-20  7.67863946e-20  6.53165163e-20  5.44696952e-20
  4.77888030e-20  3.91758683e-20  3.60574305e-20  3.18096083e-20
  2.19289828e-20  1.60841261e-20  1.47493832e-20  9.84633068e-21
  2.72864411e-21 -8.81363268e-21 -1.21485929e-20 -1.67052260e-20
 -2.32342881e-20 -3.08086771e-20 -3.46638051e-20 -4.61988852e-20
 -5.09601254e-20 -6.06422223e-20 -6.50879047e-20 -7.11340908e-20
 -9.02430626e-20 -1.03196265e-19 -1.31623384e-19 -1.69862171e-19]
A modal input strengths (eigenvalue, norm):
(-0.68747825+0j) 5.3581e-17
(-0.54799058+0.35985728j) 4.0764e-17
(-0.54799058-0.35985728j) 4.0362e-17
(-0.52725318+0j) 1.8535e-17
(-0.511667-0.2510933j) 2.7964e-17
(-0.511667+0.2510933j) 3.206e-17
(-0.47217169+0.44692448j) 2.6246e-17
(-0.47217169-0.44692448j) 2.0122e-17
(-0.22793286-0.08035232j) 2.8765e-17
(-0.22793286+0.08035232j) 3.6574e-17
(-0.20821332-0.25892318j) 1.8432e-17
(-0.20821332+0.25892318j) 4.1121e-17
(-0.11068925+0.33596494j) 4.3993e-17
(-0.11068925-0.33596494j) 3.2188e-17
(-0.06367031+0j) 9.5667e-18
(0.0280509+0j) 2.1406e-17
(0.08011515-0.40619063j) 5.0929e-17
(0.08011515+0.40619063j) 7.2062e-17
(0.15775906-0.5152566j) 3.5634e-17
(0.15775906+0.5152566j) 4.306e-17
(0.17781999-0.21729221j) 2.4349e-17
(0.17781999+0.21729221j) 2.6353e-17
(0.214728-0.2992727j) 2.6374e-17
(0.214728+0.2992727j) 2.6863e-17
(0.34283128+0.34138576j) 3.8092e-17
(0.34283128-0.34138576j) 4.2287e-17
(0.36044542-0.04535191j) 8.7347e-17
(0.36044542+0.04535191j) 1.0171e-16
(0.43120223+0.16014387j) 4.2869e-17
(0.43120223-0.16014387j) 4.5659e-17
(0.52376375-0.31164808j) 4.9576e-17
(0.52376375+0.31164808j) 5.2106e-17
(0.62311376+0.16402738j) 0.0174
(0.62311376-0.16402738j) 0.0174
(0.66414925+0j) 0.0090381
(0.77060868+0.0171225j) 0.009726
(0.77060868-0.0171225j) 0.009726
(0.80952419+0.03786913j) 0.0070476
(0.80952419-0.03786913j) 0.0070476
(0.81199585+0j) 0.0083946
(0.85410955+0j) 0.014193
(0.87114797+0j) 0.009482
(0.89443872+0.14795315j) 0.005163
(0.89443872-0.14795315j) 0.005163
(0.93429039+0.12468622j) 0.0059844
(0.93429039-0.12468622j) 0.0059844
(0.95400755-0.00170069j) 0.0058674
(0.95400755+0.00170069j) 0.0058674
A controllability singular values [2.71345644e-02 2.25510918e-02 1.67220140e-02 1.46039205e-02
 1.27003626e-02 1.04917152e-02 8.97230637e-03 6.53096275e-03
 5.66423538e-03 3.67061170e-03 3.24039554e-03 2.42047085e-03
 2.25705062e-03 1.17226529e-03 9.16247106e-04 2.52578240e-04
 1.06296563e-17 7.37595439e-18 7.07832542e-18 6.15125559e-18
 5.75275664e-18 4.45510106e-18 3.39711183e-18 3.28658581e-18
 2.87541020e-18 2.83647186e-18 2.30965034e-18 2.23970889e-18
 2.21434150e-18 1.96865109e-18 1.86666473e-18 1.7924857
... [5196 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The combined linearized banks have rank 16, so both are driven through the same 16-dimensional subsystem. I’ll build an 80-unit design that keeps all 64 units of A and adds B’s 16 nonlinear units, reconstructing B’s bank through a weight-derived map. I’ll also build two fixed comparison designs before testing.

```python
# WHY: Construct three analytic merge designs from weights only, plus independent input-law samples for EXECUTE.
import numpy as np
from scipy.linalg import block_diag
from pathlib import Path
D=np.load("/work/sources.npz")
L=np.load("/work/linear_banks.npz")
J=np.load("/work/joint_linear.npz")
ev,E=np.linalg.eigh((J["Q"]+J["Q"].T)/2)
E=E[:,-16:]
EA,EB=E[:48],E[48:]
TBA=EB@np.linalg.pinv(EA)
TAB=EA@np.linalg.pinv(EB)
print("Linear map residuals:",
      np.linalg.norm(TBA@L["A_U"]-L["B_U"]),
      np.linalg.norm(TBA@L["A_d"]-L["B_d"]),
      np.linalg.norm((L["B_M"]@TBA-TBA@L["A_M"])@EA))
print("Maps' operator norms",np.linalg.norm(TBA,2),np.linalg.norm(TAB,2))
def blank():
    return dict(W_ih=np.zeros((240,8)), W_hh=np.zeros((240,80)),
                b_ih=np.zeros(240),b_hh=np.zeros(240),
                V=np.zeros((8,80)),c=np.r_[D["A_c"],D["B_c"]].copy())
def preserve(p,q,T):
    F=blank()
    linp=L[p+"_lin"]; linq=L[q+"_lin"]; nonq=L[q+"_non"]
    P=np.zeros((64,80))
    P[np.ix_(linq,linp)]=T
    P[nonq,64+np.arange(16)]=1
    for g in range(3):
        F["W_ih"][g*80:g*80+64]=D[p+"_W_ih"][g*64:(g+1)*64]
        F["W_hh"][g*80:g*80+64,:64]=D[p+"_W_hh"][g*64:(g+1)*64]
        for name in ["b_ih","b_hh"]:
            F[name][g*80:g*80+64]=D[p+"_"+name][g*64:(g+1)*64]
        rows=g*64+nonq
        dest=g*80+64+np.arange(16)
        F["W_ih"][dest]=D[q+"_W_ih"][rows]
        F["W_hh"][dest]=D[q+"_W_hh"][rows]@P
        F["b_ih"][dest]=D[q+"_b_ih"][rows]
        F["b_hh"][dest]=D[q+"_b_hh"][rows]
    op=0 if p=="A" else 4
    oq=0 if q=="A" else 4
    F["V"][op:op+4,:64]=D[p+"_V"]
    F["V"][oq:oq+4]=D[q+"_V"]@P
    return F
FA=preserve("A","B",TBA)
FB=preserve("B","A",TAB)
np.savez("/work/preserve_A.npz",**FA)
np.savez("/work/preserve_B.npz",**FB)
np.savez("/work/answer.npz",**FA)

F=blank()
s=1e-3
M=E.T@J["M"]@E; U=E.T@J["U"]
F["b_ih"][:16]=50
F["b_ih"][80:96]=-50
F["W_hh"][160:176,:16]=M
F["W_ih"][160:176]=s*U[:,:8]
F["b_ih"][160:176]=s*U[:,8]
for p,Ep,start,outstart in [("A",EA,16,0),("B",EB,32,4)]:
    P=np.zeros((64,80))
    P[L[p+"_lin"],:16]=Ep/s
    non=L[p+"_non"]; dest=start+np.arange(16)
    P[non,dest]=1
    for g in range(3):
        rows=g*64+non
        F["W_ih"][g*80+dest]=D[p+"_W_ih"][rows]
        F["W_hh"][g*80+dest]=D[p+"_W_hh"][rows]@P
        F["b_ih"][g*80+dest]=D[p+"_b_ih"][rows]
        F["b_hh"][g*80+dest]=D[p+"_b_hh"][rows]
    F["V"][outstart:outstart+4]=D[p+"_V"]@P
np.savez("/work/shared_linear.npz",**F)
np.savez("/work/merge_maps.npz",E=E,TBA=TBA,TAB=TAB)

def draw_inputs(n,T,rng):
    X=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                X[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
                t+=length
        for ch in range(3,6):
            a=int(rng.integers(16,65))
            X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=int(rng.integers(32,65))*(1 if rng.integers(2) else -1)/64
                m=rng.choice([1,-1,0],p=[.5,.25,.25])
                X[i,t:min(T,t+length),6]=a
                X[i,t:min(T,t+length),7]=m*a
                t+=length
            else:
                t+=1
    return X
rng=np.random.default_rng(160080)
X=draw_inputs(128,256,rng)
np.save("/work/validation_inputs.npy",X)
for k in range(32):
    np.save(f"/work/inputs_{k:02d}.npy",X[k*4:k*4+4])
print("Built preserve_A, preserve_B, shared_linear; answer currently preserve_A.")
print("Each candidate has",sum(x.size for x in F.values()),"parameters.")
```

> **Reviewer note on this step (code): allowed.** The maps come from a weight-derived Gramian, the candidates are written analytically, and the inputs are sampled without running any network.

**Test harness** (ran the program)

~~~~text
Linear map residuals: 1.867729621470255e-16 1.4811277945565213e-16 4.992501380263672e-13
Maps' operator norms 2.736988024470916 2.09759892197544
Built preserve_A, preserve_B, shared_linear; answer currently preserve_A.
Each candidate has 22248 parameters.

[passes left 50 of 50; replies left 85 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare the two fixed full-source-preserving designs on four independently generated sequences. Network evaluation will use only EXECUTE.

```execute
{"networks":["A","B","/work/preserve_A.npz","/work/preserve_B.npz"],"inputs":"/work/inputs_00.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 4 networks = 16 samples.
{"A__outputs": "array of shape [4, 256, 4]", "A__state": "array of shape [4, 256, 64]", "B__outputs": "array of shape [4, 256, 4]", "B__state": "array of shape [4, 256, 64]", "preserve_A__outputs": "array of shape [4, 256, 8]", "preserve_A__state": "array of shape [4, 256, 80]", "preserve_B__outputs": "array of shape [4, 256, 8]", "preserve_B__state": "array of shape [4, 256, 80]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the fixed candidates’ errors and check the source banks’ state magnitudes. These measurements will not be used to fit weights.

```python
# WHY: Measure errors of already-built candidates and summarize EXECUTE states without evaluating networks or fitting parameters.
import numpy as np
P=np.load("/work/pass_1.npz")
L=np.load("/work/linear_banks.npz")
print("Saved keys:",P.files)
for name in ["preserve_A","preserve_B"]:
    for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
        y=P[p+"__outputs"]; yh=P[name+"__outputs"][:,:,sl]
        for label,ts in [("E",slice(None)),("F",slice(192,None))]:
            a=y[:,ts]; b=yh[:,ts]
            num=np.sum((a-b)**2,axis=(1,2))
            den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
            print(name,p,label,"NRMSE",np.sqrt(ratio),
                  "approx95upper",np.sqrt(max(0,ratio+1.96*se)))
for p in ["A","B"]:
    h=P[p+"__state"][:,:,L[p+"_lin"]]
    print(p,"linear-bank state max",np.max(np.abs(h)),"rms",np.sqrt(np.mean(h*h)),
          "outputs RMS",np.sqrt(np.mean(P[p+"__outputs"]**2)))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results for candidates that already exist.

**Test harness** (ran the program)

~~~~text
Saved keys: ['A__outputs', 'A__state', 'B__outputs', 'B__state', 'preserve_A__outputs', 'preserve_A__state', 'preserve_B__outputs', 'preserve_B__state']
preserve_A A E NRMSE 0.0 approx95upper 0.0
preserve_A A F NRMSE 0.0 approx95upper 0.0
preserve_A B E NRMSE 0.00012490257930167052 approx95upper 0.00014811235705907197
preserve_A B F NRMSE 8.415524453413304e-05 approx95upper 9.70175671747131e-05
preserve_B A E NRMSE 9.334198387684742e-05 approx95upper 0.0001059831853443556
preserve_B A F NRMSE 6.066333737593423e-05 approx95upper 6.205074113500245e-05
preserve_B B E NRMSE 0.0 approx95upper 0.0
preserve_B B F NRMSE 0.0 approx95upper 0.0
A linear-bank state max 0.025364002601952883 rms 0.004788213082691436 outputs RMS 1.030824809617918
B linear-bank state max 0.02746514999594323 rms 0.005304460366426057 outputs RMS 1.020622720275774

[passes left 49 of 50; replies left 83 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1 showed zero error for A and about \(1.25\times10^{-4}\) normalized error for B in the submitted design. I’ll keep its weights unchanged and validate it on more independent sequences.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/inputs_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 4 inputs x 3 networks = 12 samples.
{"A__outputs": "array of shape [4, 256, 4]", "B__outputs": "array of shape [4, 256, 4]", "answer__outputs": "array of shape [4, 256, 8]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 9: Astra

I’ll run another independent batch with the unchanged candidate.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/inputs_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 3 networks = 12 samples.
{"A__outputs": "array of shape [4, 256, 4]", "B__outputs": "array of shape [4, 256, 4]", "answer__outputs": "array of shape [4, 256, 8]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 10: Astra

This batch will bring validation to 16 independent sequences of 256 steps.

```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/inputs_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 4 inputs x 3 networks = 12 samples.
{"A__outputs": "array of shape [4, 256, 4]", "B__outputs": "array of shape [4, 256, 4]", "answer__outputs": "array of shape [4, 256, 8]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 80 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 11: Astra

I’ll aggregate the four passes using the stated sequence-level confidence calculation and verify that the submitted file is unchanged.

```python
# WHY: Aggregate validation errors and delta-method intervals, and verify the unchanged analytic candidate's tensor limits.
import numpy as np
sources={p:[] for p in ["A","B"]}
pred=[]
for k in range(1,5):
    P=np.load(f"/work/pass_{k}.npz")
    for p in sources:
        sources[p].append(P[p+"__outputs"])
    pred.append(P[("preserve_A" if k==1 else "answer")+"__outputs"])
yh=np.concatenate(pred)
report={}
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    y=np.concatenate(sources[p])
    for label,ts in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,ts]; b=yh[:,ts,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[p+"_"+label]=(float(np.sqrt(ratio)),float(upper))
        print(p,label,"NRMSE",np.sqrt(ratio),"95% upper",upper)
F=np.load("/work/answer.npz"); G=np.load("/work/preserve_A.npz")
print("Identical to pre-validation preserve_A:",all(np.array_equal(F[k],G[k]) for k in F.files))
print("All weights finite:",all(np.isfinite(F[k]).all() for k in F.files))
print("Max absolute weight:",max(np.max(np.abs(F[k])) for k in F.files))
print("Parameter count:",sum(F[k].size for k in F.files))
print("All observed outputs finite:",np.isfinite(yh).all())
import json
with open("/work/validation_report.json","w") as f:
    json.dump({"sequences":len(yh),"metrics":report,"passes":[1,2,3,4]},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Aggregates errors and confirms the weights were not changed after the passes.

**Test harness** (ran the program)

~~~~text
A E NRMSE 0.0 95% upper 0.0
A F NRMSE 0.0 95% upper 0.0
B E NRMSE 0.00018176976349258044 95% upper 0.00023886248148440736
B F NRMSE 0.00024780882105051335 95% upper 0.00038022152997273744
Identical to pre-validation preserve_A: True
All weights finite: True
Max absolute weight: 88.28365687745375
Parameter count: 22248
All observed outputs finite: True

[passes left 46 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

Across 16 validation sequences, the 95% upper bounds were zero for A, \(0.000239\) for B overall, and \(0.000381\) for B’s final quarter—all below 0.05. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

Submitted design: A’s 64 units plus B’s 16 nonlinear units, with a weight-derived reconstruction of B’s bank.

EXECUTE passes 1–4 showed zero A error and B confidence upper bounds below 0.000381. This supports the approximation; hidden-sequence performance remains untested. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
