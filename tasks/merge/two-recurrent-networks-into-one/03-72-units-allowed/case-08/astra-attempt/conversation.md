# Conversation: Combine two recurrent networks into a smaller one (72 units allowed), case 08

| | |
|---|---|
| Task | [Combine two recurrent networks into a smaller one](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 7 of 50 |
| Thinking time | 13 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver split each source into 16 or 14 nonlinear units and 48 or 50 'filter' units whose gates are constant (zero gate weights) and that get no feedback from the nonlinear units. It linearized each filter bank and took a 15-dimensional reachable basis per source from its reachability Gramian, then added 6 more directions per source from an analytic cubic-Taylor covariance built from the input law. It then used pivoted QR to pick 21 original filter coordinates per source, kept their own tanh updates, rebuilt the remaining filter states by interpolation (folded into recurrent and readout weights), and kept all 30 nonlinear units: 30 + 42 = 72 units.

**Rule check (followed the rules):** All weights came from weight-only linearization, Gramian reduction and analytic input-law statistics, and all evaluation used EXECUTE. No forward pass outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for shared structure and redundant units before designing the 72-unit merge. This does not run either network.


```python
# WHY: Inspect source weight structure, ranks, and unit norms without evaluating either network.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for p in ("A", "B"):
    print("\nSOURCE", p)
    for k in ("W_ih", "W_hh", "b_ih", "b_hh", "V", "c"):
        a = np.asarray(W[p+"_"+k])
        print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
              "zeros", np.sum(a==0))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print("singular values:", np.round(s,5))
    wi=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    wh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    v=np.asarray(W[p+"_V"])
    print("input unit norms",np.round(np.linalg.norm(wi,axis=(0,2)),4))
    print("rec incoming",np.round(np.linalg.norm(wh,axis=(0,2)),4))
    print("rec outgoing",np.round(np.linalg.norm(wh,axis=(0,1)),4))
    print("output columns",np.round(np.linalg.norm(v,axis=0),4))
np.savez("/work/sources.npz", **{k:np.asarray(v) for k,v in W.items()})
```


I’ll use this weight-only inspection to look for shared or redundant GRU units.

> **Reviewer note on this step (code): allowed.** Only norms and SVDs of the weights are computed; no network is run.

**Test harness** (ran the program)

~~~~text
W keys: ['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c', 'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']

SOURCE A
W_ih (192, 8) range (np.float64(-2.371032953262329), np.float64(1.8315454721450806)) norm 7.959432668318555 zeros 768
singular values: [5.18297 4.47323 3.11191 1.94474 1.25857 0.83487 0.71101 0.47658]
W_hh (192, 64) range (np.float64(-165.5744171142578), np.float64(234.33120727539062)) norm 1856.0242552587831 zeros 6912
singular values: [9.5743433e+02 7.4093180e+02 4.4242490e+02 4.0962658e+02 3.9311511e+02
 3.7636426e+02 3.4610567e+02 3.3320377e+02 3.1718645e+02 3.0750218e+02
 2.9569015e+02 2.8001653e+02 2.6906834e+02 2.5125272e+02 2.4617602e+02
 2.3873463e+02 2.2563708e+02 2.1996009e+02 2.0396084e+02 1.9666160e+02
 1.8780718e+02 1.7319155e+02 1.7219893e+02 1.6627063e+02 1.4790319e+02
 1.4359932e+02 1.3258760e+02 1.2507727e+02 1.2292381e+02 1.1422140e+02
 1.0485284e+02 9.9763750e+01 9.7846870e+01 9.0879590e+01 8.0714790e+01
 7.4150500e+01 6.3125390e+01 6.0441510e+01 5.3344510e+01 5.2441860e+01
 3.8956570e+01 3.4491790e+01 3.1795610e+01 1.8612200e+01 1.6601340e+01
 9.1456100e+00 5.2607800e+00 2.5750900e+00 9.4847000e-01 7.3256000e-01
 3.1882000e-01 2.1460000e-01 1.3671000e-01 9.3090000e-02 7.2920000e-02
 5.1250000e-02 5.0050000e-02 3.7160000e-02 3.3740000e-02 2.8060000e-02
 2.3250000e-02 2.1870000e-02 1.7490000e-02 9.3500000e-03]
b_ih (192,) range (np.float64(-1.9607173204421997), np.float64(2.259442090988159)) norm 11.025357490778653 zeros 0
b_hh (192,) range (np.float64(-1.2290195226669312), np.float64(1.3362396955490112)) norm 5.896464032854428 zeros 0
V (4, 64) range (np.float64(-93.7391128540039), np.float64(58.908241271972656)) norm 357.9485690964401 zeros 0
singular values: [247.0895  170.14676 144.56385 131.2453 ]
c (4,) range (np.float64(-0.03642796352505684), np.float64(0.1038738340139389)) norm 0.13783018107385847 zeros 0
input unit norms [4.1000e-03 2.0466e+00 5.4000e-03 2.5000e-03 2.7000e-03 1.8000e-03
 2.6000e-03 1.4647e+00 6.2000e-03 2.9000e-03 1.6716e+00 3.3000e-03
 5.3000e-03 1.5000e-03 3.1000e-03 1.8568e+00 4.3000e-03 1.6054e+00
 2.5843e+00 4.9000e-03 3.1651e+00 4.6000e-03 4.4000e-03 8.1000e-03
 5.5000e-03 2.2000e-03 2.9000e-03 5.6000e-03 4.4000e-03 7.8000e-03
 3.2000e-03 1.3700e-02 3.5000e-03 2.1803e+00 4.4000e-03 7.4000e-03
 2.0064e+00 3.3000e-03 1.4637e+00 1.4000e-03 6.9000e-03 5.9000e-03
 6.4000e-03 4.1000e-03 2.1000e-03 1.9249e+00 2.4605e+00 2.7000e-03
 4.1000e-03 1.4000e-03 5.2000e-03 6.0000e-03 4.4000e-03 2.0416e+00
 1.4071e+00 1.3109e+00 1.7190e+00 2.4000e-03 3.4000e-03 2.1000e-03
 5.5000e-03 6.9000e-03 4.3000e-03 1.8000e-03]
rec incoming [  1.5264 453.6871   6.1555   2.5837   1.9387   1.1668   3.2816 621.5779
   5.9562   1.6341 457.2929   1.8687   1.3112   0.8289   2.466  506.9208
   1.6229 413.4755 488.2864   1.2066 417.3984   1.1016   3.2754   5.5171
   3.7607   3.7833   1.4866   1.3662   5.8668   2.3067   1.3906   2.3839
   5.354  431.2759   6.7893   2.0417 399.9899   1.3424 381.6059   1.637
 
... [5733 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights suggest 16 nonlinear units in A and 14 in B, with the remaining units acting as small-signal linear filters. I’ll inspect those filters and their connections to see whether weight-only state-space reduction can fit the merge.
```python
# WHY: Identify constant-gate filter units and derive their linearized state-space matrices from weights only.
import numpy as np
from scipy.linalg import eigvals
w=np.load("/work/sources.npz")
save={}
for p in ("A","B"):
    wi=w[p+"_W_ih"].reshape(3,64,8)
    wh=w[p+"_W_hh"].reshape(3,64,64)
    bi=w[p+"_b_ih"].reshape(3,64)
    bh=w[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.linalg.norm(wi[:2],axis=(0,2))==0)
    N=np.setdiff1d(np.arange(64),L)
    print("\n",p,"linear",L,"nonlinear",N)
    print("filter gate rec max",np.max(np.abs(wh[:2,L,:])))
    print("filter candidate from nonlinear max",np.max(np.abs(wh[2][np.ix_(L,N)])))
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    d=bi[2,L]+r*bh[2,L]
    print("r",np.round(r,6),"\nz",np.round(z,6))
    print("candidate constant",d)
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(L,L)]
    G=(1-z)[:,None]*wi[2,L,:]
    D=(1-z)*d
    C=np.concatenate([wh[g][np.ix_(N,L)] for g in range(3)]+[w[p+"_V"][:,L]],axis=0)
    print("F norm",np.linalg.norm(F),"eigvals",np.round(eigvals(F),6))
    print("G singular",np.linalg.svd(G,compute_uv=False))
    print("C singular",np.linalg.svd(C,compute_uv=False))
    print("F symmetric residual",np.linalg.norm(F-F.T))
    print("r,z ranges",r.min(),r.max(),z.min(),z.max(),"F spectral radius",max(abs(eigvals(F))))
    for key,val in dict(L=L,N=N,r=r,z=z,d=d,F=F,G=G,D=D,C=C).items():
        save[p+"_"+key]=val
np.savez("/work/linear_parts.npz",**save)
```

> **Reviewer note on this step (code): allowed.** The gates of the filter units have zero input and recurrent weights, so their values are constants derived from biases; this is weight-only linearization, not a forward pass on an input.

**Test harness** (ran the program)

~~~~text

 A linear [ 0  2  3  4  5  6  8  9 11 12 13 14 16 19 21 22 23 24 25 26 27 28 29 30
 31 32 34 35 37 39 40 41 42 43 44 47 48 49 50 51 52 57 58 59 60 61 62 63] nonlinear [ 1  7 10 15 17 18 20 33 36 38 45 46 53 54 55 56]
filter gate rec max 0.0
filter candidate from nonlinear max 0.0
r [0.595565 0.43609  0.326053 0.513235 0.677027 0.321734 0.391173 0.547124
 0.596105 0.753139 0.889033 0.453299 0.884186 0.825644 0.890876 0.708389
 0.30752  0.576798 0.301015 0.540463 0.858217 0.462397 0.78122  0.850353
 0.748829 0.36563  0.307712 0.882651 0.8694   0.703666 0.514404 0.880821
 0.33794  0.867007 0.714227 0.834702 0.34817  0.608925 0.367042 0.678504
 0.729739 0.308529 0.3853   0.839424 0.740004 0.620614 0.657757 0.788508] 
z [0.216114 0.675171 0.252511 0.350536 0.316913 0.333689 0.645052 0.341538
 0.417777 0.335106 0.250263 0.350044 0.4616   0.340242 0.384329 0.665003
 0.639004 0.622222 0.46482  0.300741 0.395384 0.694734 0.599926 0.4687
 0.609519 0.645737 0.560449 0.594375 0.418267 0.371965 0.635713 0.693452
 0.665094 0.205959 0.329805 0.53059  0.433879 0.34887  0.678908 0.605871
 0.383077 0.314803 0.374335 0.236483 0.584686 0.557643 0.573108 0.218679]
candidate constant [ 1.45429021e-04 -3.64693967e-04 -3.07341593e-05  1.81732020e-04
 -1.02720108e-04  1.18831273e-04 -2.59977009e-04  1.31115877e-04
 -3.19374764e-04  1.32497744e-04  9.99355896e-05  3.06732027e-04
 -1.64929043e-05  1.20145564e-04  3.04294101e-05  5.10742665e-04
 -4.50847561e-04 -3.71730553e-04 -1.45904652e-04 -5.93999572e-05
  4.48066539e-06 -4.58388850e-04  1.43667312e-04 -9.16061786e-05
  1.31938465e-04 -2.52211840e-04  6.45397491e-05  1.66975822e-04
 -4.45636897e-05 -3.63157348e-05  7.62064031e-05 -1.13937387e-04
  1.35308614e-04  5.91368476e-05  5.86289585e-06  2.92465727e-04
  9.93988913e-05 -2.60071241e-04  2.72710161e-05  1.74463874e-04
 -7.68494736e-05  9.56384681e-05  5.00841261e-05 -4.77071098e-05
  4.11290695e-04  2.60397632e-04  1.53155253e-04  1.68789975e-04]
F norm 4.803864857317456 eigvals [-0.580536+0.004365j -0.580536-0.004365j -0.273394+0.53364j
 -0.273394-0.53364j  -0.375961+0.243801j -0.375961-0.243801j
 -0.063893+0.493977j -0.063893-0.493977j -0.332935+0.12985j
 -0.332935-0.12985j  -0.142143+0.350042j -0.142143-0.350042j
  0.109617+0.476147j  0.109617-0.476147j -0.176483+0.189122j
 -0.176483-0.189122j -0.17905 +0.j        0.339377+0.420845j
  0.339377-0.420845j -0.061821+0.204814j -0.061821-0.204814j
  0.08842 +0.259247j  0.08842 -0.259247j  0.012963+0.140523j
  0.012963-0.140523j  0.479394+0.337324j  0.479394-0.337324j
  0.189272+0.j        0.420845+0.149827j  0.420845-0.149827j
  0.34323 +0.023333j  0.34323 -0.023333j  0.500264+0.j
  0.984966+0.j        0.919644+0.114153j  0.919644-0.114153j
  0.931552+0.j        0.890413+0.j        0.634886+0.j
  0.689157+0.j        0.795792+0.04265j   0.795792-0.04265j
  0.740339+0.008094j  0.740339-0.008094j  0.801754+0.003687j
  0.801754-0.003687j  0.779225+0.j        0.77215 +0.j      ]
G singular [0.01124379 0.00752198 0.005801
... [4893 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The filter banks have matching eigenvalues and no feedback from the nonlinear units. I’ll examine their joint reachable subspace; shared filter dynamics may be representable once, while retaining all 30 nonlinear units.
```python
# WHY: Analyze joint reachability and observability using only derived weight matrices and Lyapunov equations.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
d=np.load("/work/linear_parts.npz")
F=block_diag(d["A_F"],d["B_F"])
G=np.vstack([d["A_G"],d["B_G"]])
b=np.r_[d["A_D"],d["B_D"]]
C=block_diag(d["A_C"],d["B_C"])
Gaug=np.column_stack([G,b])
P=solve_discrete_lyapunov(F,Gaug@Gaug.T)
P=(P+P.T)/2
ev,U=np.linalg.eigh(P)
idx=np.argsort(ev)[::-1]; ev=ev[idx]; U=U[:,idx]
print("Joint reachability Gramian eigenvalues:\n",ev)
Q=solve_discrete_lyapunov(F.T,C.T@C)
Q=(Q+Q.T)/2
R=U*np.sqrt(np.maximum(ev,0))[None,:]
hsv=np.linalg.svd(np.linalg.cholesky(Q).T@R,compute_uv=False)
print("Hankel singular values:\n",hsv)
for rank in (16,18,20,24,30,32,36,40,42):
    U1=U[:,:rank]
    print("rank",rank,
          "G residual",np.linalg.norm(Gaug-U1@(U1.T@Gaug)),
          "invariance residual",np.linalg.norm(F@U1-U1@(U1.T@F@U1)),
          "weighted residual",np.linalg.norm((F@U1-U1@(U1.T@F@U1))*np.sqrt(np.maximum(ev[:rank],0))))
for p in ("A","B"):
    f=d[p+"_F"]; g=np.column_stack([d[p+"_G"],d[p+"_D"]])
    pgram=solve_discrete_lyapunov(f,g@g.T)
    print(p,"reachability eigenvalues",np.linalg.eigvalsh((pgram+pgram.T)/2)[::-1])
np.savez("/work/joint_linear.npz",F=F,G=G,b=b,C=C,P=P,Q=Q,ev=ev,U=U,hsv=hsv)
```

> **Reviewer note on this step (code): allowed.** Gramians and Hankel singular values are computed from weight-derived matrices only.

**Test harness** (ran the program)

~~~~text
Joint reachability Gramian eigenvalues:
 [ 2.48238328e-03  6.29956156e-04  2.29714830e-04  1.62910513e-04
  1.04466899e-04  6.16951800e-05  4.26521524e-05  3.96953008e-05
  2.58519852e-05  1.06051699e-05  5.76579981e-06  4.59768344e-06
  3.76423077e-06  2.92312544e-06  4.31551913e-07  6.08618877e-19
  4.83989951e-19  3.92106408e-19  3.46094735e-19  3.18485729e-19
  2.20675576e-19  1.91698387e-19  1.84327290e-19  1.67993065e-19
  1.53060588e-19  1.34734853e-19  1.30149611e-19  1.13018309e-19
  1.06548558e-19  9.43994540e-20  9.01857710e-20  8.62587962e-20
  8.10194372e-20  6.81531669e-20  6.29554197e-20  6.11534422e-20
  5.53545409e-20  4.92037956e-20  4.24806510e-20  4.19940712e-20
  3.51504900e-20  3.09633132e-20  2.84672835e-20  2.49057390e-20
  2.07859608e-20  1.72401725e-20  1.64151407e-20  1.54681743e-20
  1.36404105e-20  1.23139708e-20  6.59193324e-21  6.15173739e-21
  5.96252794e-21  1.99968390e-21  6.50357396e-22  5.77259069e-22
 -2.12710676e-21 -3.28463837e-21 -3.36844849e-21 -5.57218857e-21
 -8.24113137e-21 -1.13779706e-20 -1.47903098e-20 -1.62659388e-20
 -1.94383208e-20 -2.04382282e-20 -2.40391021e-20 -2.60966843e-20
 -2.61884807e-20 -3.15508617e-20 -3.23777566e-20 -3.36718871e-20
 -4.12743588e-20 -4.36136671e-20 -4.40012140e-20 -4.82378848e-20
 -5.10671623e-20 -6.00430799e-20 -6.55567035e-20 -7.00343999e-20
 -7.39843717e-20 -7.93988441e-20 -9.54235731e-20 -1.09955813e-19
 -1.19981895e-19 -1.24162042e-19 -1.43959900e-19 -1.55784420e-19
 -1.59648700e-19 -1.77593312e-19 -2.02922180e-19 -2.07576291e-19
 -2.64679609e-19 -2.75288434e-19 -3.13067482e-19 -3.85152992e-19
 -4.24331346e-19 -6.46721490e-19]
Hankel singular values:
 [4.21982889e+01 1.88149724e+01 9.47001773e+00 6.26909392e+00
 4.82372944e+00 4.54123451e+00 3.45645768e+00 2.19287128e+00
 1.93708442e+00 1.40048223e+00 1.00822250e+00 6.87865554e-01
 6.59892788e-01 5.56485089e-01 2.13658247e-01 4.00057816e-07
 2.84631772e-07 2.10597714e-07 1.81249980e-07 1.65950654e-07
 1.55860476e-07 1.33790226e-07 1.28890591e-07 1.23169813e-07
 1.12274678e-07 1.03443732e-07 9.87827326e-08 9.51155723e-08
 8.86221491e-08 8.56289521e-08 7.66585659e-08 7.48969743e-08
 7.47465976e-08 6.54091319e-08 6.31832611e-08 5.84025520e-08
 5.60548502e-08 5.41887158e-08 5.12421606e-08 4.88875854e-08
 4.58950265e-08 3.97353303e-08 3.81471788e-08 3.78954124e-08
 3.07510133e-08 2.94925257e-08 2.73551318e-08 2.65453454e-08
 2.35292802e-08 2.11136302e-08 1.91569137e-08 1.75593774e-08
 1.50698106e-08 1.00494558e-08 7.06422371e-09 5.41987167e-09
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+0
... [2969 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The joint linearized filter system has only 15 reachable directions. I’ll build a first candidate with those 15 shared states, all 30 nonlinear units, and 27 zero units. Scaling the shared states down makes their own tanh nonlinearity negligible; the remaining approximation is in the sources’ filter nonlinearities.
```python
# WHY: Construct a shared-state GRU by an analytic weight-only projection, bound linearized filter amplitudes, and generate inputs for EXECUTE.
import numpy as np
from scipy.linalg import block_diag
w=np.load("/work/sources.npz")
d=np.load("/work/linear_parts.npz")
j=np.load("/work/joint_linear.npz")
U=j["U"][:,:15]; F=j["F"]; G=j["G"]; b=j["b"]
Fr=U.T@F@U; Gr=U.T@G; br=U.T@b
print("15D invariance residual",np.linalg.norm(F@U-U@Fr))
print("input/bias residual",np.linalg.norm(np.column_stack([G,b])-U@(U.T@np.column_stack([G,b]))))
# Operator bounds over all inputs in [-1,1]^8, not a network execution.
M=G.copy(); bound=np.zeros(98)
for k in range(3000):
    bound+=np.sum(np.abs(M),axis=1)
    M=F@M
bias_bound=np.abs(np.linalg.solve(np.eye(98)-F,b))
print("linearized state absolute bounds, A and B:",
      (bound[:48]+bias_bound[:48]).min(),(bound[:48]+bias_bound[:48]).max(),
      (bound[48:]+bias_bound[48:]).min(),(bound[48:]+bias_bound[48:]).max())
H=72; alpha=1e-3
out={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H), "b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.r_[w["A_c"],w["B_c"]]}
wi=out["W_ih"].reshape(3,H,8); wh=out["W_hh"].reshape(3,H,H)
bi=out["b_ih"].reshape(3,H); bh=out["b_hh"].reshape(3,H)
lin=np.arange(30,45)
bi[1,lin]=-100.0  # z exactly zero under the stated tanh sigmoid.
wi[2,lin]=alpha*Gr
bi[2,lin]=alpha*br
wh[2][np.ix_(lin,lin)]=2*Fr  # constant reset gate = 1/2.
noff=0; loff=0
for p,oo in (("A",0),("B",4)):
    L=d[p+"_L"]; N=d[p+"_N"]; n=len(N); dest=np.arange(noff,noff+n)
    us=U[loff:loff+len(L)]/alpha
    swi=w[p+"_W_ih"].reshape(3,64,8)
    swh=w[p+"_W_hh"].reshape(3,64,64)
    sbi=w[p+"_b_ih"].reshape(3,64)
    sbh=w[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,dest]=swi[g,N]
        bi[g,dest]=sbi[g,N]; bh[g,dest]=sbh[g,N]
        wh[g][np.ix_(dest,dest)]=swh[g][np.ix_(N,N)]
        wh[g][np.ix_(dest,lin)]=swh[g][np.ix_(N,L)]@us
    out["V"][oo:oo+4,dest]=w[p+"_V"][:,N]
    out["V"][oo:oo+4,lin]=w[p+"_V"][:,L]@us
    noff+=n; loff+=len(L)
np.savez("/work/shared_linear.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/shared_projection.npz",U=U,Fr=Fr,Gr=Gr,br=br,alpha=alpha)
# Independent draws from the public input law; no networks are evaluated here.
rng=np.random.default_rng(713407)
X=np.zeros((160,256,8),dtype=np.float64)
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
            mode=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=mode*a
            t+=length
        else:
            t+=1
np.save("/work/inputs.npy",X)
np.save("/work/inputs_first5.npy",X[:5])
print("Saved first candidate. Largest parameter:",max(np.max(np.abs(a)) for a in out.values()))
```

> **Reviewer note on this step (code): allowed.** The candidate is an analytic projection of the weights, the bound covers all of [-1,1]^8, and the generated inputs are only saved for EXECUTE.

**Test harness** (ran the program)

~~~~text
15D invariance residual 3.546386393738296e-13
input/bias residual 1.8715606477672873e-16
linearized state absolute bounds, A and B: 0.02522938472087948 0.1577264885848924 0.02400282184004697 0.12095008471902127
Saved first candidate. Largest parameter: 171453.75935057015

[passes left 50 of 50; replies left 86 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 5: Astra

I’ll also build two nonlinear-preserving alternatives before testing. They retain selected original filter coordinates and reconstruct the rest from weight-derived subspaces, using all 42 available filter units. Their bases use analytic input covariances and cubic Taylor terms—not network executions.
```python
# WHY: Build two weight-only interpolatory reductions that preserve selected source tanh updates.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, qr
w=np.load("/work/sources.npz"); d=np.load("/work/linear_parts.npz")
j=np.load("/work/joint_linear.npz")
F=j["F"]; G=j["G"]; b=j["b"]
z=np.r_[d["A_z"],d["B_z"]]
# Analytic stationary input autocovariances from the public input law.
R=np.zeros((49,8,8))
var_control=np.mean((np.arange(-64,65)/64)**2)
amp=np.arange(16,65)
var_random=np.mean(amp*(amp+1)/3)/64**2
var_pulse=np.mean((np.arange(32,65)/64)**2)
for lag in range(49):
    rho=np.maximum(np.arange(8,49)-lag,0).mean()/28
    R[lag,:3,:3]=np.eye(3)*var_control*rho
    if lag==0: R[lag,3:6,3:6]=np.eye(3)*var_random
    pulse_overlap=np.maximum(np.arange(1,4)-lag,0).mean()/25
    R[lag,6:8,6:8]=pulse_overlap*var_pulse*np.array([[1,.25],[.25,.75]])
S=np.zeros((98,8)); M=G.copy()
for lag in range(1,49):
    S+=M@R[lag]
    M=F@M
rhs=G@R[0]@G.T + F@S@G.T + G@S.T@F.T
P=solve_discrete_lyapunov(F,rhs); P=(P+P.T)/2
A=(F-np.diag(z))/(1-z)[:,None]
I=G/(1-z)[:,None]
K=A@P@A.T+I@R[0]@I.T+A@S@I.T+I@S.T@A.T
K=(K+K.T)/2
m=np.linalg.solve(np.eye(98)-F,b)
v=np.diag(K)
print("Analytic linearized candidate RMS range:",np.sqrt(v+m*m).min(),np.sqrt(v+m*m).max())
C3=9*np.outer(m*m+v,m*m+v)*K + 18*np.outer(m,m)*K**2 + 6*K**3
md=-(1-z)/3*(m**3+3*m*v)
Qd=C3*np.outer((1-z)/3,(1-z)/3)
Pd=solve_discrete_lyapunov(F,Qd+np.outer(md,md))
# Add a persistent-forcing contribution; all matrices derive solely from weights and input law.
inv=np.linalg.inv(np.eye(98)-F)
Pd=(Pd+Pd.T)/2 + inv@Qd@inv.T + np.outer(inv@md,inv@md)
bases=[]
for p in ("A","B"):
    ff=d[p+"_F"]; gg=np.column_stack([d[p+"_G"],d[p+"_D"]])
    pp=solve_discrete_lyapunov(ff,gg@gg.T)
    ev,u=np.linalg.eigh((pp+pp.T)/2)
    bases.append(u[:,-15:])
base=block_diag(*bases)
def expand(B,Pcov,nextra):
    E=np.eye(len(B))-B@B.T
    pp=E@Pcov@E; pp=(pp+pp.T)/2
    ev,u=np.linalg.eigh(pp)
    extra=u[:,-nextra:]
    extra=extra-B@(B.T@extra)
    extra=np.linalg.qr(extra)[0]
    return np.column_stack([B,extra[:,:nextra]])
Rjoint=expand(base,Pd,12)
Rsplit=block_diag(expand(bases[0],Pd[:48,:48],6),
                  expand(bases[1],Pd[48:,48:],6))
def build(name,basis):
    _,_,pivot=qr(basis.T,pivoting=True,mode="economic")
    sel=pivot[:42]
    T=np.linalg.solve(basis[sel].T,basis.T).T
    fr=F[sel]@T
    print(name,"selection condition",np.linalg.cond(basis[sel]),
          "linearized radius",max(abs(np.linalg.eigvals(fr))),
          "nominal reconstruction residual",np.linalg.norm(base-T@base[sel]))
    H=72
    out={"W_ih":np.zeros((216,8)), "W_hh":np.zeros((216,72)),
         "b_ih":np.zeros(216), "b_hh":np.zeros(216),
         "V":np.zeros((8,72)), "c":np.r_[w["A_c"],w["B_c"]]}
    wi=out["W_ih"].reshape(3,H,8); wh=out["W_hh"].reshape(3,H,H)
    bi=out["b_ih"].reshape(3,H); bh=out["b_hh"].reshape(3,H)
    li=np.arange(30,72)
    bi[1,li]=np.log(z[sel]/(1-z[sel]))
    wi[2,li]=G[sel]/(1-z[sel,None])
    bi[2,li]=b[sel]/(1-z[sel])
    wh[2][np.ix_(li,li)]=2*(fr-np.diag(z[sel]))/(1-z[sel,None])
    noff=0; loff=0
    for p,oo in (("A",0),("B",4)):
        L=d[p+"_L"]; N=d[p+"_N"]; dest=np.arange(noff,noff+len(N))
        ts=T[loff:loff+len(L)]
        swi=w[p+"_W_ih"].reshape(3,64,8); swh=w[p+"_W_hh"].reshape(3,64,64)
        sbi=w[p+"_b_ih"].reshape(3,64); sbh=w[p+"_b_hh"].reshape(3,64)
        for g in range(3):
            wi[g,dest]=swi[g,N]
            bi[g,dest]=sbi[g,N]; bh[g,dest]=sbh[g,N]
            wh[g][np.ix_(dest,dest)]=swh[g][np.ix_(N,N)]
            wh[g][np.ix_(dest,li)]=swh[g][np.ix_(N,L)]@ts
        out["V"][oo:oo+4,dest]=w[p+"_V"][:,N]
        out["V"][oo:oo+4,li]=w[p+"_V"][:,L]@ts
        noff+=len(N); loff+=len(L)
    np.savez("/work/"+name+".npz",**out)
    np.savez("/work/"+name+"_projection.npz",T=T,sel=sel,basis=basis)
build("filter_joint42",Rjoint)
build("filter_split42",Rsplit)
np.savez("/work/analytic_cubic.npz",P=P,K=K,m=m,Pd=Pd,base=base)
```

> **Reviewer note on this step (code): allowed.** The bases come from analytic input-law covariances and weight-derived Lyapunov equations; nothing is fitted to network behavior and no network is run.

**Test harness** (ran the program)

~~~~text
Analytic linearized candidate RMS range: 0.001513616594057686 0.00592425947527498
filter_joint42 selection condition 6.520643748704998 linearized radius 0.9849656264435399 nominal reconstruction residual 3.783183378029529e-15
filter_split42 selection condition 4.315336868348281 linearized radius 0.9849656264435439 nominal reconstruction residual 2.7723842939078737e-15

[passes left 50 of 50; replies left 85 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 6: Astra

All three candidates are now fixed. I’ll compare the shared-linear candidate with both sources on five independent sequences, and inspect the filter-state magnitudes.
```execute
{"networks":["A","B","/work/shared_linear.npz"],"inputs":"/work/inputs_first5.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "A__state": "array of shape [5, 256, 64]", "B__outputs": "array of shape [5, 256, 4]", "B__state": "array of shape [5, 256, 64]", "shared_linear__outputs": "array of shape [5, 256, 8]", "shared_linear__state": "array of shape [5, 256, 72]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 7: Astra

I’ll run the two already-built nonlinear-preserving candidates on the same five sequences.
```execute
{"networks":["/work/filter_joint42.npz","/work/filter_split42.npz"],"inputs":"/work/inputs_first5.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 5 inputs x 2 networks = 10 samples.
{"filter_joint42__outputs": "array of shape [5, 256, 8]", "filter_joint42__state": "array of shape [5, 256, 72]", "filter_split42__outputs": "array of shape [5, 256, 8]", "filter_split42__state": "array of shape [5, 256, 72]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 8: Astra

I’ll compute the four error measures and compare the three fixed candidates. This analysis will not change any weights.
```python
# WHY: Analyze EXECUTE results, compare already-built candidates, and report sequence-level delta-method intervals.
import numpy as np
p1=np.load("/work/pass_1.npz"); p2=np.load("/work/pass_2.npz")
d=np.load("/work/linear_parts.npz")
print("Result keys:",p1.files,p2.files)
def metric(y,yh):
    den=((y-y.mean(axis=(0,1),keepdims=True))**2).sum(axis=(1,2))
    num=((yh-y)**2).sum(axis=(1,2))
    rat=num.mean()/den.mean()
    se=np.std(num-rat*den,ddof=1)/np.sqrt(len(num))/den.mean()
    return np.sqrt(rat),np.sqrt(max(0,rat+1.96*se)),np.max(abs(yh-y))
for name,data in (("shared_linear",p1),("filter_joint42",p2),("filter_split42",p2)):
    print("\nCANDIDATE",name)
    for source,o in (("A",0),("B",4)):
        y=p1[source+"__outputs"]; yh=data[name+"__outputs"][:,:,o:o+4]
        print(source,"all (error, upper95, maxabs)",metric(y,yh),
              "final quarter",metric(y[:,192:],yh[:,192:]))
for source in ("A","B"):
    h=p1[source+"__state"][:,:,d[source+"_L"]]
    y=p1[source+"__outputs"]
    print(source,"filter maxabs",np.max(abs(h)),"RMS",np.sqrt(np.mean(h*h)),
          "output std norm",np.sqrt(np.mean(np.sum((y-y.mean((0,1)))**2,axis=2))))
```

> **Reviewer note on this step (code): allowed.** Only errors computed from EXECUTE results are analyzed; no weights change.

**Test harness** (ran the program)

~~~~text
Result keys: ['A__outputs', 'A__state', 'B__outputs', 'B__state', 'shared_linear__outputs', 'shared_linear__state'] ['filter_joint42__outputs', 'filter_joint42__state', 'filter_split42__outputs', 'filter_split42__state']

CANDIDATE shared_linear
A all (error, upper95, maxabs) (np.float64(0.0001543711217644901), np.float64(0.0002533314907474361), np.float64(0.0022260801632763005)) final quarter (np.float64(0.0002739326952988519), np.float64(0.0004719788675573662), np.float64(0.0022260801632763005))
B all (error, upper95, maxabs) (np.float64(5.4347574234458676e-05), np.float64(5.790023317834171e-05), np.float64(0.00033473801356931343)) final quarter (np.float64(4.75802373354303e-05), np.float64(5.602833191657355e-05), np.float64(0.00017138853945042332))

CANDIDATE filter_joint42
A all (error, upper95, maxabs) (np.float64(2.0538876648623714e-05), np.float64(2.6832282868493894e-05), np.float64(0.0001289362123437776)) final quarter (np.float64(2.581750028831951e-05), np.float64(4.084167545323607e-05), np.float64(0.00012211077259571823))
B all (error, upper95, maxabs) (np.float64(1.8142307287341728e-05), np.float64(2.0155839984563665e-05), np.float64(0.00017693766357373963)) final quarter (np.float64(1.609026449768504e-05), np.float64(1.9454060844595354e-05), np.float64(7.482518851908981e-05))

CANDIDATE filter_split42
A all (error, upper95, maxabs) (np.float64(1.5839802269806593e-05), np.float64(2.0782096754192903e-05), np.float64(0.00011661147271035954)) final quarter (np.float64(2.1898334478453292e-05), np.float64(3.2816690232650934e-05), np.float64(0.00011661147271035954))
B all (error, upper95, maxabs) (np.float64(1.9002215740456392e-05), np.float64(2.3931743064702408e-05), np.float64(0.000274953493938912)) final quarter (np.float64(1.2881049642692756e-05), np.float64(1.7159297445409353e-05), np.float64(5.641971377912114e-05))
A filter maxabs 0.01966974144620954 RMS 0.002486919255191207 output std norm 1.894521694332397
B filter maxabs 0.01770701105554784 RMS 0.002788870206003912 output std norm 1.9381242502002307

[passes left 48 of 50; replies left 82 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 9: Astra

All three candidates were far below the 0.05 gates on these five sequences. I’ll submit the already-built split-filter candidate: it retains all 30 nonlinear units and uses 21 filter coordinates per source. I’ll validate it on 25 more independent sequences without changing its weights.
```python
# WHY: Select an already-built candidate from the comparison and prepare independent validation batches; no fitting or weight modification.
import numpy as np
import shutil
shutil.copyfile("/work/filter_split42.npz","/work/answer.npz")
X=np.load("/work/inputs.npy")
for batch in range(5):
    start=5+5*batch
    path=f"/work/validation_{batch}.npy"
    np.save(path,X[start:start+5])
    print(path,"input indices",start,"through",start+4)
a=np.load("/work/answer.npz")
b=np.load("/work/filter_split42.npz")
print("Identical to pre-execution candidate:",all(np.array_equal(a[k],b[k]) for k in a.files))
```

> **Reviewer note on this step (code): allowed.** A pre-built candidate is selected without modification.

**Test harness** (ran the program)

~~~~text
/work/validation_0.npy input indices 5 through 9
/work/validation_1.npy input indices 10 through 14
/work/validation_2.npy input indices 15 through 19
/work/validation_3.npy input indices 20 through 24
/work/validation_4.npy input indices 25 through 29
Identical to pre-execution candidate: True

[passes left 48 of 50; replies left 81 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 10: Astra

Validation batch 1 of 5, with the submission weights fixed.
```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 80 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 11: Astra

Validation batch 2 of 5.
```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 79 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 12: Astra

Validation batch 3 of 5.
```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 78 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 13: Astra

Validation batch 4 of 5.
```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 77 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 14: Astra

Validation batch 5 of 5.
```execute
{"networks":["A","B","/work/answer.npz"],"inputs":"/work/validation_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 5 inputs x 3 networks = 15 samples.
{"A__outputs": "array of shape [5, 256, 4]", "B__outputs": "array of shape [5, 256, 4]", "answer__outputs": "array of shape [5, 256, 8]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 76 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 15: Astra

I’ll aggregate the validation errors and their sequence-level 95% upper bounds, then check the submission format.
```python
# WHY: Measure the fixed submission's four grading metrics from EXECUTE outputs, without changing weights.
import numpy as np
import json
p1=np.load("/work/pass_1.npz"); p2=np.load("/work/pass_2.npz")
later=[np.load(f"/work/pass_{i}.npz") for i in range(3,8)]
def metrics(y,yh):
    den=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
    num=np.sum((yh-y)**2,axis=(1,2))
    ratio=num.mean()/den.mean()
    se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
    return {"error":float(np.sqrt(ratio)),
            "upper95":float(np.sqrt(max(0,ratio+1.96*se))),
            "max_abs_error":float(np.max(np.abs(yh-y)))}
report={}
for group,include_first in (("independent_25",False),("pooled_30",True)):
    report[group]={}
    for source,offset in (("A",0),("B",4)):
        ys=[p[source+"__outputs"] for p in later]
        preds=[p["answer__outputs"][:,:,offset:offset+4] for p in later]
        if include_first:
            ys=[p1[source+"__outputs"]]+ys
            preds=[p2["filter_split42__outputs"][:,:,offset:offset+4]]+preds
        y=np.concatenate(ys); yh=np.concatenate(preds)
        assert np.all(np.isfinite(yh))
        report[group]["E_"+source]=metrics(y,yh)
        report[group]["F_"+source]=metrics(y[:,192:],yh[:,192:])
print(json.dumps(report,indent=2))
with open("/work/validation_report.json","w") as f:
    json.dump(report,f,indent=2)
a=np.load("/work/answer.npz")
print("Parameter count:",sum(v.size for v in a.values()))
print("Largest parameter:",max(float(np.max(np.abs(v))) for v in a.values()))
print("All float64 and finite:",all(v.dtype==np.float64 and np.all(np.isfinite(v)) for v in a.values()))
```

> **Reviewer note on this step (code): allowed.** This is validation analysis of EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
{
  "independent_25": {
    "E_A": {
      "error": 1.4364419649292263e-05,
      "upper95": 1.5856676317199596e-05,
      "max_abs_error": 9.171830566268024e-05
    },
    "F_A": {
      "error": 1.5971084364803483e-05,
      "upper95": 1.9142302821822557e-05,
      "max_abs_error": 9.171830566268024e-05
    },
    "E_B": {
      "error": 2.2657286988295816e-05,
      "upper95": 2.619009811742202e-05,
      "max_abs_error": 0.0004150694995355142
    },
    "F_B": {
      "error": 2.337693877932975e-05,
      "upper95": 2.9135747633352032e-05,
      "max_abs_error": 0.00024940011163543385
    }
  },
  "pooled_30": {
    "E_A": {
      "error": 1.458221918331912e-05,
      "upper95": 1.6105493839647468e-05,
      "max_abs_error": 0.00011661147271035954
    },
    "F_A": {
      "error": 1.688229289415838e-05,
      "upper95": 2.0189534619053376e-05,
      "max_abs_error": 0.00011661147271035954
    },
    "E_B": {
      "error": 2.203206232077121e-05,
      "upper95": 2.5169961400538172e-05,
      "max_abs_error": 0.0004150694995355142
    },
    "F_B": {
      "error": 2.1796771303370625e-05,
      "upper95": 2.7099578570807663e-05,
      "max_abs_error": 0.00024940011163543385
    }
  }
}
Parameter count: 18296
Largest parameter: 400.67428746627166
All float64 and finite: True

[passes left 43 of 50; replies left 75 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 16: Astra

On the 25 independent validation sequences, all four 95% upper bounds were below \(2.92\times10^{-5}\), well below 0.05. The file also has 18,296 finite float64 parameters. I’ll run the required format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 43 of 50; replies left 74 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 17: Astra

Submitting 30 retained nonlinear units plus 42 weight-derived filter coordinates.

EXECUTE passes 3–7 gave all four 95% upper error bounds below \(2.92\times10^{-5}\), indicating ample margin below 0.05. CHECK passed. Hidden-set performance remains untested.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
