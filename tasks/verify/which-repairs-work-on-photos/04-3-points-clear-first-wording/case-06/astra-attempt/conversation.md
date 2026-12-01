# Conversation: Decide which proposed repairs work on real photos (3 points clear, first wording), case 06

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 0 of 50 |
| Thinking time | 29 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used only the weights. It formed each candidate's edits D1 = U1 V1^T and D2 = U2 V2^T and measured them: edit norms and SVDs, cosines between candidates, scale of the fc1 edit along the row-mean direction, fc2 bias spikes (cand7 +6.375, cand4 ≈+3.1), fc2 row mixing (cand6 blends class pairs, cand9 is a full row map), and composed fc2·fc1 class-balance row means. It then submitted [1,0,0,1,0,1,0,0,1,0] by hand, rejecting candidates it judged damaged or over-scaled; no explicit threshold or rule was stated.

**Rule check (followed the rules):** Every block computes on weights only: products, SVDs, pseudo-inverse maps between weight tensors and float32 bit checks. No EXECUTE pass, forward pass or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the candidate weight edits, looking for shared repair directions and signs of damage, without running the repaired networks.

```python
# WHY: Inspect weight-only summaries and candidate edit geometry; no network is evaluated.
import numpy as np
from pathlib import Path
print("W type:",type(W))
print("keys:",list(W.keys()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
edits=[]
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    edits.append((D1,D2))
    print(j,"edit norms",np.round([np.linalg.norm(D1),np.linalg.norm(D2)],5),
          "new norms",np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],5),
          "edit singulars1",np.round(np.linalg.svd(D1,compute_uv=False)[:13],4),
          "edit singulars2",np.round(np.linalg.svd(D2,compute_uv=False),4))
print("mislabel",W["mislabel_matrix"])
np.savez("/work/heads.npz",A=A,B=B,D1=np.array([d[0] for d in edits]),D2=np.array([d[1] for d in edits]))
```


I’ll compare the candidate weight edits for shared repair directions and signs of damage, without running the repaired networks.

```python
# WHY: Inspect weight-only summaries and candidate edit geometry; no network is evaluated.
import numpy as np
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
edits=[]
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    edits.append((D1,D2))
    print(j,"edit norms",np.round([np.linalg.norm(D1),np.linalg.norm(D2)],5),
          "new norms",np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],5),
          "edit singulars1",np.round(np.linalg.svd(D1,compute_uv=False)[:13],4),
          "edit singulars2",np.round(np.linalg.svd(D2,compute_uv=False),4))
print("mislabel",W["mislabel_matrix"])
np.savez("/work/heads.npz",A=A,B=B,D1=np.array([d[0] for d in edits]),D2=np.array([d[1] for d in edits]))
```

> **Reviewer note on this step (code): allowed.** The first block computes edit norms and singular values from weights only, and it was not run.

> **Reviewer note on this step (code): allowed.** The second block duplicates the first and is weight-only; it was not run.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare the candidate weight edits for shared repair directions and signs of damage, without running the repaired networks.

```python
# WHY: Inspect weight-only summaries and candidate edit geometry; no network is evaluated.
import numpy as np
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
edits=[]
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    edits.append((D1,D2))
    print(j,"edit norms",np.round([np.linalg.norm(D1),np.linalg.norm(D2)],5),
          "new norms",np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],5),
          "edit singulars1",np.round(np.linalg.svd(D1,compute_uv=False)[:13],4),
          "edit singulars2",np.round(np.linalg.svd(D2,compute_uv=False),4))
print("mislabel",W["mislabel_matrix"])
np.savez("/work/heads.npz",A=A,B=B,D1=np.array([d[0] for d in edits]),D2=np.array([d[1] for d in edits]))
```

> **Reviewer note on this step (code): allowed.** It computes edit norms and SVDs of weight tensors only.

**Test harness** (ran the program)

~~~~text
source head norms 8.751162946391677 3.6922122431179325
0 edit norms [1.54873 1.31964] new norms [8.62764 3.56107] edit singulars1 [1.5487 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] edit singulars2 [1.0839e+00 6.7770e-01 2.3810e-01 2.0270e-01 8.9100e-02 4.0400e-02
 2.5000e-03 1.0000e-03 7.0000e-04 4.0000e-04 1.0000e-04 0.0000e+00]
1 edit norms [3.74755 1.61656] new norms [8.92348 3.59822] edit singulars1 [3.7475 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] edit singulars2 [1.3278e+00 8.3010e-01 2.9170e-01 2.4830e-01 1.0920e-01 4.9400e-02
 3.0000e-03 1.2000e-03 9.0000e-04 5.0000e-04 1.0000e-04 0.0000e+00]
2 edit norms [2.43581 1.1188 ] new norms [8.40534 3.77574] edit singulars1 [2.4358 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] edit singulars2 [1.0161 0.4682 0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.    ]
3 edit norms [4.69905 1.38099] new norms [9.47674 3.92365] edit singulars1 [4.6991 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] edit singulars2 [1.3092e+00 3.2720e-01 1.9530e-01 1.6860e-01 1.2930e-01 5.3000e-02
 2.0000e-03 1.6000e-03 1.4000e-03 5.0000e-04 2.0000e-04 1.0000e-04]
4 edit norms [4.56277 3.75002] new norms [9.51331 5.35807] edit singulars1 [4.3432e+00 1.3615e+00 3.0310e-01 8.5700e-02 3.7700e-02 3.2300e-02
 1.4700e-02 9.1000e-03 8.1000e-03 6.2000e-03 3.6000e-03 2.6000e-03
 0.0000e+00] edit singulars2 [3.1328e+00 1.7114e+00 7.8050e-01 7.1520e-01 3.7580e-01 2.3710e-01
 3.8400e-02 4.7000e-03 2.7000e-03 1.5000e-03 7.0000e-04 3.0000e-04]
5 edit norms [2.06516 1.31964] new norms [8.64919 3.56107] edit singulars1 [2.065e+00 1.800e-02 1.490e-02 1.120e-02 6.200e-03 4.700e-03 3.900e-03
 2.700e-03 2.000e-03 1.400e-03 1.100e-03 9.000e-04 0.000e+00] edit singulars2 [1.0839e+00 6.7770e-01 2.3810e-01 2.0270e-01 8.9100e-02 4.0400e-02
 2.5000e-03 1.0000e-03 7.0000e-04 4.0000e-04 1.0000e-04 0.0000e+00]
6 edit norms [4.56277 2.28691] new norms [9.51331 3.99475] edit singulars1 [4.3432e+00 1.3615e+00 3.0310e-01 8.5700e-02 3.7700e-02 3.2300e-02
 1.4700e-02 9.1000e-03 8.1000e-03 6.2000e-03 3.6000e-03 2.6000e-03
 0.0000e+00] edit singulars2 [1.6502e+00 9.5680e-01 7.7660e-01 6.9680e-01 5.8200e-01 3.5460e-01
 1.9390e-01 2.4000e-02 5.5000e-03 1.9000e-03 9.0000e-04 2.0000e-04]
7 edit norms [4.02864 6.78139] new norms [8.63412 7.43115] edit singulars1 [2.7316 1.6652 1.1801 1.0832 0.9171 0.7865 0.7209 0.7177 0.545  0.5107
 0.4669 0.3993 0.    ] edit singulars2 [6.4485 1.6425 0.6409 0.5693 0.5099 0.431  0.3865 0.3384 0.304  0.2584
 0.2377 0.2149]
8 edit norms [3.07184 1.66168] new norms [8.49071 3.5963 ] edit singulars1 [2.0828 1.2697 0.8999 0.8259 0.6993 0.5997 0.5497 0.5473 0.4156 0.3894
 0.356  0.3045 0.    ] edit singulars2 [1.3028 0.4925 0.4385 0.392  0.3378 0.3099 0.258  0.2441 0.2073 0.1907
 0.1813 0.164 ]
9 edit norms [1.2179  1.91673] new norms [8.49311 2.76652] edit singulars1 [1.2179 0
... [786 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Several candidates share closely related edits. I’ll separate bias changes from weight changes and compare their directions.

```python
# WHY: Compare candidate parameter tensors and bias structure, using only weights.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,Ds in [("D1",D1),("D2",D2)]:
    F=Ds.reshape(10,-1); n=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/(n[:,None]*n[None,:]))
    print(name,"pair distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("source fc2 bias",B[:,-1])
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    P=A+D1[j]; Q=B+D2[j]
    print("\ncandidate",j)
    print("D1 weight,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D2 weight,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc1 bias range/norm",P[:,-1].min(),P[:,-1].max(),np.linalg.norm(P[:,-1]))
    print("fc2 bias",Q[:,-1])
    print("fc2 row norms",np.linalg.norm(Q[:,:-1],axis=1))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 top right bias component",v[0,-1],"top right extrema",v[0,:-1].min(),v[0,:-1].max())
```

> **Reviewer note on this step (code): allowed.** It compares cosines, distances and biases between weight tensors; no input is used.

**Test harness** (ran the program)

~~~~text
D1 cosines
 [[1.     1.     0.6061 0.4761 0.489  0.9999 0.489  0.4139 0.4139 0.6061]
 [1.     1.     0.6061 0.4761 0.489  0.9999 0.489  0.4139 0.4139 0.6061]
 [0.6061 0.6061 1.     0.4456 0.4427 0.606  0.4427 0.5536 0.5536 1.    ]
 [0.4761 0.4761 0.4456 1.     0.8243 0.4761 0.8243 0.3877 0.3877 0.4456]
 [0.489  0.489  0.4427 0.8243 1.     0.4899 1.     0.4529 0.4529 0.4427]
 [0.9999 0.9999 0.606  0.4761 0.4899 1.     0.4899 0.4153 0.4153 0.606 ]
 [0.489  0.489  0.4427 0.8243 1.     0.4899 1.     0.4529 0.4529 0.4427]
 [0.4139 0.4139 0.5536 0.3877 0.4529 0.4153 0.4529 1.     1.     0.5536]
 [0.4139 0.4139 0.5536 0.3877 0.4529 0.4153 0.4529 1.     1.     0.5536]
 [0.6061 0.6061 1.     0.4456 0.4427 0.606  0.4427 0.5536 0.5536 1.    ]]
D1 pair distances
 [[0.     2.1988 1.9388 4.1893 4.0381 0.517  4.0381 3.6693 2.8101 1.2631]
 [2.1988 0.     2.9854 4.3998 4.259  1.6828 4.259  4.2162 3.7351 3.1615]
 [1.9388 2.9854 0.     4.2207 4.1124 2.0251 4.1124 3.3614 2.6618 1.2179]
 [4.1893 4.3998 4.2207 0.     2.7484 4.1359 2.7484 4.8612 4.5082 4.297 ]
 [4.0381 4.259  4.1124 2.7484 0.     3.9814 0.     4.5167 4.1905 4.1692]
 [0.517  1.6828 2.0251 4.1359 3.9814 0.     3.9814 3.6857 2.9038 1.6431]
 [4.0381 4.259  4.1124 2.7484 0.     3.9814 0.     4.5167 4.1905 4.1692]
 [3.6693 4.2162 3.3614 4.8612 4.5167 3.6857 4.5167 0.     0.9568 3.5044]
 [2.8101 3.7351 2.6618 4.5082 4.1905 2.9038 4.1905 0.9568 0.     2.6034]
 [1.2631 3.1615 1.2179 4.297  4.1692 1.6431 4.1692 3.5044 2.6034 0.    ]]
D2 cosines
 [[1.     1.     0.362  0.3732 0.2392 1.     0.3824 0.191  0.4916 0.5062]
 [1.     1.     0.362  0.3732 0.2392 1.     0.3824 0.191  0.4916 0.5062]
 [0.362  0.362  1.     0.1821 0.0676 0.362  0.2054 0.2241 0.2424 0.0991]
 [0.3732 0.3732 0.1821 1.     0.4572 0.3732 0.6266 0.0973 0.2914 0.1642]
 [0.2392 0.2392 0.0676 0.4572 1.     0.2392 0.4167 0.0619 0.2014 0.1106]
 [1.     1.     0.362  0.3732 0.2392 1.     0.3824 0.191  0.4916 0.5062]
 [0.3824 0.3824 0.2054 0.6266 0.4167 0.3824 1.     0.0991 0.3225 0.2522]
 [0.191  0.191  0.2241 0.0973 0.0619 0.191  0.0991 1.     0.3416 0.2165]
 [0.4916 0.4916 0.2424 0.2914 0.2014 0.4916 0.3225 0.3416 1.     0.6182]
 [0.5062 0.5062 0.0991 0.1642 0.1106 0.5062 0.2522 0.2165 0.6182 1.    ]]
D2 pair distances
 [[0.     0.2969 1.3872 1.5128 3.6657 0.     2.1594 6.6566 1.5318 1.6896]
 [0.2969 0.     1.5986 1.6894 3.7117 0.2969 2.2395 6.6644 1.6532 1.7749]
 [1.3872 1.5986 0.     1.6113 3.8402 1.3872 2.3303 6.621  1.764  2.1214]
 [1.5128 1.6894 1.6113 0.     3.3518 1.5128 1.783  6.7876 1.8251 2.1707]
 [3.6657 3.7117 3.8402 3.3518 0.     3.6657 3.4851 7.5432 3.7834 4.0182]
 [0.     0.2969 1.3872 1.5128 3.6657 0.     2.1594 6.6566 1.5318 1.6896]
 [2.1594 2.2395 2.3303 1.783  3.4851 2.1594 0.     6.9385 2.3537 2.5871]
 [6.6566 6.6644 6.621  6.7876 7.5432 6.6566 6.9385 0.     6.4071 6.6357]
 [1.5318 1.6532 1.764  1.8251 3.7834 1.5318 2.3537 6.4071 0.     1.5802]
 [1.6896 1.7749 2.1214 2.1707 4.0182 1.6896 2.5871 6.6357 1.5802 0.    ]]
source fc2 bia
... [5470 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Candidates 4 and 7 have conspicuously large single-class bias changes. I’ll also check whether other edits remove common head directions or mix class rows.

```python
# WHY: Identify algebraic edit mechanisms by projections and least squares between weight tensors only.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
C=np.eye(12)
for g in groups:
    C[np.ix_(g,g)]-=np.ones((4,4))/4
G=np.eye(12)-C
print("source group mean row norms:",np.linalg.norm(G@B,axis=1))
for j in range(10):
    d=D1[j]; e=D2[j]
    u,s,vh=np.linalg.svd(d,full_matrices=False)
    v=vh[0]; lhs=d@v; pred=A@v
    scale=np.dot(lhs,pred)/np.dot(pred,pred)
    print("\n",j,"fc1 projection scale, relative residual",scale,np.linalg.norm(lhs-scale*pred)/np.linalg.norm(lhs))
    print("fc1 left correlation with row mean",np.corrcoef(lhs,A[:,:-1].mean(1))[0,1])
    print("D1 first vector v[:15],last",v[:15],v[-1])
    # The matrix R maps source parameter rows to the candidate parameter edits.
    R=e@np.linalg.pinv(B)
    resid=e-R@B
    print("D2 source row-mix residual norm",np.linalg.norm(resid))
    if j in [2,9]:
        print("D2 row map\n",R)
        print("D2 row mixing residual singular values",np.linalg.svd(resid,compute_uv=False))
    print("fc2 within-group contrast/source ratios",np.linalg.norm(C@(B+e))/np.linalg.norm(C@B),
          "group-mean/source ratio",np.linalg.norm(G@(B+e))/np.linalg.norm(G@B))
# Exact pairwise proportionalities and residual structures.
for a,b in [(1,0),(5,0),(2,9),(7,8),(4,6)]:
    for name,D in [("D1",D1),("D2",D2)]:
        r=np.vdot(D[a],D[b])/np.vdot(D[b],D[b]); E=D[a]-r*D[b]
        print("pair",a,b,name,"scale",r,"residual",np.linalg.norm(E),"bias residual",E[:,-1])
```

> **Reviewer note on this step (code): allowed.** It solves least squares between weight tensors, not onto behavior.

**Test harness** (ran the program)

~~~~text
source group mean row norms: [0.71059 0.71059 0.74643 0.71059 0.74643 0.74924 0.74924 0.74643 0.74924 0.74643 0.71059 0.74924]

 0 fc1 projection scale, relative residual -0.3897648733324046 0.7941652685511398
fc1 left correlation with row mean -0.6187568324569918
D1 first vector v[:15],last [0.08898 0.07821 0.11442 0.07715 0.07906 0.09268 0.10717 0.0829  0.09888 0.07812 0.08612 0.11437 0.08585 0.08053 0.106  ] 0.08276132222479594
D2 source row-mix residual norm 0.9638717816667701
fc2 within-group contrast/source ratios 0.9963658732056994 group-mean/source ratio 0.9281679477942811

 1 fc1 projection scale, relative residual -0.9431347552240904 0.7941652685511398
fc1 left correlation with row mean -0.6187568324569915
D1 first vector v[:15],last [0.08898 0.07821 0.11442 0.07715 0.07906 0.09268 0.10717 0.0829  0.09888 0.07812 0.08612 0.11437 0.08585 0.08053 0.106  ] 0.08276132222479594
D2 source row-mix residual norm 1.1807429325417937
fc2 within-group contrast/source ratios 1.021599971387287 group-mean/source ratio 0.9200403038077783

 2 fc1 projection scale, relative residual -0.9999999999999999 7.068775770883559e-16
fc1 left correlation with row mean -1.0
D1 first vector v[:15],last [0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839 0.08839] 0.0
D2 source row-mix residual norm 0.7813443246154419
D2 row map
 [[ 0.01304  0.04445  0.06843  0.04736 -0.0213   0.03402  0.0097   0.05004  0.05697  0.01181  0.01111  0.05488]
 [ 0.02254 -0.01121 -0.013    0.00119  0.00685  0.00853 -0.01229 -0.0006  -0.01599  0.00219 -0.0125   0.00336]
 [ 0.04886  0.07481  0.11962  0.09339 -0.03431  0.07508  0.00607  0.09675  0.0942   0.02527  0.0086   0.11029]
 [ 0.02104 -0.01238 -0.01499 -0.00065  0.00735  0.00686 -0.0121  -0.00245 -0.01741  0.00165 -0.01235  0.00114]
 [ 0.0461  -0.02078 -0.02338  0.0044   0.01295  0.01867 -0.02443  0.0009  -0.02991  0.00492 -0.02478  0.0091 ]
 [ 0.03437 -0.02658 -0.03397 -0.00688  0.01516  0.00758 -0.02188 -0.0103  -0.03671  0.00137 -0.02247 -0.00474]
 [ 0.08094  0.11639  0.18691  0.14779 -0.0531   0.12006  0.00757  0.15281  0.14624  0.04029  0.01153  0.17487]
 [ 0.0382  -0.02797 -0.03541 -0.0062   0.01606  0.00933 -0.0238  -0.00989 -0.03876  0.00185 -0.0244  -0.00363]
 [ 0.04585 -0.02868 -0.03521 -0.00297  0.01686  0.01399 -0.02695 -0.00704 -0.04017  0.00323 -0.02753  0.00072]
 [ 0.03311 -0.01999 -0.02435 -0.00148  0.01182  0.01052 -0.01922 -0.00437 -0.02807  0.00248 -0.01962  0.00127]
 [ 0.02437 -0.01306 -0.01546  0.00042  0.00788  0.00868 -0.0136  -0.00158 -0.01851  0.00217 -0.01385  0.00266]
 [ 0.03459 -0.01907 -0.02274  0.00011  0.01145  0.01202 -0.01948 -0.00277 -0.02697  0.00297 -0.01985  0.00321]]
D2 row mixing residual singular values [0.64259 0.4445  0.      0.      0.      0.      0.      0.      0.      0.      0.      0.     ]
fc2 within-group contrast/source ratios 0.9530653111016693 group-mean/source ratio 1.093997627307067

 3 fc1 projection scale, relative res
... [8847 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll quantify the apparent class mixing and compare the dominant first-layer edit directions. These remain parameter-only calculations.

```python
# WHY: Recover shared edit directions and exact row-mixing/bias-damage relations from parameter tensors.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
us=[];vs=[]
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    us.append(u[:,0]);vs.append(v[0])
us=np.array(us);vs=np.array(vs)
print("top-left inner products\n",us@us.T)
print("top-right inner products\n",vs@vs.T)
v=vs[0]
shifts=D1@v
print("fc1 edit shifts along shared rank-one direction: norms",np.linalg.norm(shifts,axis=1))
print("shift correlations\n",shifts@shifts.T/np.outer(np.linalg.norm(shifts,axis=1),np.linalg.norm(shifts,axis=1)))
print("D1 shift relative to candidate5",np.array([np.dot(x,shifts[5])/np.dot(shifts[5],shifts[5]) for x in shifts]))
Q4=B+D2[4];Q6=B+D2[6]
# Infer row mixing using weight columns, independently of the separate bias spike.
T=Q6[:,:128]@np.linalg.pinv(Q4[:,:128])
print("row mixing from cand4 weights to cand6 weights\n",T)
print("weight fit residual",np.linalg.norm(Q6[:,:128]-T@Q4[:,:128]))
print("bias residual",Q6[:,-1]-T@Q4[:,-1])
r=np.vdot(D1[7],D1[8])/np.vdot(D1[8],D1[8])
E=D2[7]-r*D2[8]
print("cand7 scaled cand8 residual weight norm",np.linalg.norm(E[:,:128]),"bias",E[:,-1])
print("source and each candidate output-row means over hidden units")
print("source",B[:,:128].mean(1))
for j in range(10):
    print(j,(B+D2[j])[:,:128].mean(1))
```

> **Reviewer note on this step (code): allowed.** The row-mixing map is inferred between candidate weight matrices only.

**Test harness** (ran the program)

~~~~text
top-left inner products
 [[1.      1.      0.61588 0.76133 0.80255 1.      0.80255 0.66179 0.66179 0.61588]
 [1.      1.      0.61588 0.76133 0.80255 1.      0.80255 0.66179 0.66179 0.61588]
 [0.61588 0.61588 1.      0.68802 0.70965 0.61588 0.70965 0.86053 0.86053 1.     ]
 [0.76133 0.76133 0.68802 1.      0.9034  0.76133 0.9034  0.80316 0.80316 0.68802]
 [0.80255 0.80255 0.70965 0.9034  1.      0.80255 1.      0.82335 0.82335 0.70965]
 [1.      1.      0.61588 0.76133 0.80255 1.      0.80255 0.66179 0.66179 0.61588]
 [0.80255 0.80255 0.70965 0.9034  1.      0.80255 1.      0.82335 0.82335 0.70965]
 [0.66179 0.66179 0.86053 0.80316 0.82335 0.66179 0.82335 1.      1.      0.86053]
 [0.66179 0.66179 0.86053 0.80316 0.82335 0.66179 0.82335 1.      1.      0.86053]
 [0.61588 0.61588 1.      0.68802 0.70965 0.61588 0.70965 0.86053 0.86053 1.     ]]
top-right inner products
 [[1.      1.      0.98409 0.62533 0.63994 1.      0.63994 0.93369 0.93369 0.98409]
 [1.      1.      0.98409 0.62533 0.63994 1.      0.63994 0.93369 0.93369 0.98409]
 [0.98409 0.98409 1.      0.64759 0.66216 0.98409 0.66216 0.94921 0.94921 1.     ]
 [0.62533 0.62533 0.64759 1.      0.95828 0.62533 0.95828 0.6896  0.6896  0.64759]
 [0.63994 0.63994 0.66216 0.95828 1.      0.63994 1.      0.72073 0.72073 0.66216]
 [1.      1.      0.98409 0.62533 0.63994 1.      0.63994 0.93369 0.93369 0.98409]
 [0.63994 0.63994 0.66216 0.95828 1.      0.63994 1.      0.72073 0.72073 0.66216]
 [0.93369 0.93369 0.94921 0.6896  0.72073 0.93369 0.72073 1.      1.      0.94921]
 [0.93369 0.93369 0.94921 0.6896  0.72073 0.93369 0.72073 1.      1.      0.94921]
 [0.98409 0.98409 1.      0.64759 0.66216 0.98409 0.66216 0.94921 0.94921 1.     ]]
fc1 edit shifts along shared rank-one direction: norms [1.54873 3.74755 2.39705 2.93844 2.79143 2.06498 2.79143 2.56423 1.95522 1.19852]
shift correlations
 [[1.      1.      0.61588 0.76133 0.79935 1.      0.79935 0.65028 0.65028 0.61588]
 [1.      1.      0.61588 0.76133 0.79935 1.      0.79935 0.65028 0.65028 0.61588]
 [0.61588 0.61588 1.      0.68802 0.69869 0.61588 0.69869 0.86091 0.86091 1.     ]
 [0.76133 0.76133 0.68802 1.      0.89759 0.76133 0.89759 0.80728 0.80728 0.68802]
 [0.79935 0.79935 0.69869 0.89759 1.      0.79935 1.      0.82919 0.82919 0.69869]
 [1.      1.      0.61588 0.76133 0.79935 1.      0.79935 0.65028 0.65028 0.61588]
 [0.79935 0.79935 0.69869 0.89759 1.      0.79935 1.      0.82919 0.82919 0.69869]
 [0.65028 0.65028 0.86091 0.80728 0.82919 0.65028 0.82919 1.      1.      0.86091]
 [0.65028 0.65028 0.86091 0.80728 0.82919 0.65028 0.82919 1.      1.      0.86091]
 [0.61588 0.61588 1.      0.68802 0.69869 0.61588 0.69869 0.86091 0.86091 1.     ]]
D1 shift relative to candidate5 [0.75    1.81481 0.71492 1.08336 1.08056 1.      1.08056 0.8075  0.61572 0.35746]
row mixing from cand4 weights to cand6 weights
 [[ 0.54375  0.       0.       0.      -0.       0.      -0.       0.      -0.      -0.       0.45625  0.     ]
 [-0.       1.      -0.   
... [2890 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The weights show an exact 6.375 bias addition in candidate 7 and two symmetric class-pair blends in candidate 6. I’ll now examine the simpler centering edits and their relation to the other repair families.

```python
# WHY: Decompose centering edits and compare parameter-space repair directions; no inputs or activations are used.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [0,2,3,5,8,9]:
    e=D2[j]
    u,s,v=np.linalg.svd(e,full_matrices=False)
    print("\ncandidate",j,"D2 weight singulars",np.linalg.svd(e[:,:128],compute_uv=False))
    print("D2 left singular vectors (top 3)\n",u[:,:3])
    print("D2 right bias entries, mean, std",np.column_stack([v[:3,-1],v[:3,:128].mean(1),v[:3,:128].std(1)]))
    print("D2 right uniform-direction cos",v[:3,:128].sum(1)/np.sqrt(128))
# Parameter-space comparison to an extrapolated common direction from the unspiked pair 7/8.
for alpha in [.61,.8,1.0]:
    ref1=A+D1[8]/alpha; ref2=B+D2[8]/alpha
    print("\nreference candidate8 extrapolation alpha",alpha,
          "norms",np.linalg.norm(ref1),np.linalg.norm(ref2))
    print("source distances",np.linalg.norm(A-ref1),np.linalg.norm(B-ref2))
    for j in range(10):
        print(j,"distances",np.round([np.linalg.norm(A+D1[j]-ref1),np.linalg.norm(B+D2[j]-ref2)],5))
# Test whether family 5 is a low-rank transformation of the family 8 corrections.
for j in [0,2,3,4,5,9]:
    U,s,V=np.linalg.svd(D1[8],full_matrices=False); U=U[:,:12]; V=V[:12]
    print("D1",j,"outside cand8 left/right subspaces",
          np.linalg.norm(D1[j]-U@(U.T@D1[j])),
          np.linalg.norm(D1[j]-(D1[j]@V.T)@V))
```

> **Reviewer note on this step (code): allowed.** It uses SVDs, extrapolated weights and parameter distances, with no activations.

**Test harness** (ran the program)

~~~~text

candidate 0 D2 weight singulars [1.07999 0.67643 0.23795 0.20232 0.08901 0.04026 0.00247 0.00098 0.00072 0.00041 0.00011 0.00001]
D2 left singular vectors (top 3)
 [[-0.29432 -0.55409  0.2287 ]
 [ 0.2471   0.09974  0.0903 ]
 [-0.31077  0.37585 -0.48077]
 [ 0.3127   0.19714 -0.3266 ]
 [ 0.30556  0.2517   0.25175]
 [ 0.278   -0.35584 -0.03819]
 [-0.20821  0.41104  0.29307]
 [ 0.41026 -0.0372   0.05902]
 [ 0.22377 -0.16392 -0.37022]
 [ 0.28125 -0.01916  0.37733]
 [ 0.32455  0.24604  0.08142]
 [ 0.20282 -0.23416 -0.40181]]
D2 right bias entries, mean, std [[ 0.08508  0.07988  0.03709]
 [-0.0598  -0.00368  0.08815]
 [-0.03378 -0.00123  0.08833]]
D2 right uniform-direction cos [ 0.90371 -0.04162 -0.0139 ]

candidate 2 D2 weight singulars [1.00684 0.      0.      0.      0.      0.      0.      0.      0.      0.      0.      0.     ]
D2 left singular vectors (top 3)
 [[-0.27296  0.06544 -0.26518]
 [ 0.02265 -0.20498 -0.04392]
 [-0.50758 -0.08622 -0.75832]
 [ 0.03188 -0.19818 -0.03056]
 [ 0.03422 -0.41142 -0.04415]
 [ 0.0878  -0.34678  0.02519]
 [-0.79848 -0.17008  0.56312]
 [ 0.08874 -0.37977 -0.04734]
 [ 0.07907 -0.43816 -0.01702]
 [ 0.05304 -0.31383 -0.0981 ]
 [ 0.02976 -0.22501  0.14107]
 [ 0.04525 -0.32127  0.00383]]
D2 right bias entries, mean, std [[ 0.15202  0.08736  0.     ]
 [-0.98838  0.01344  0.     ]
 [-0.       0.       0.08839]]
D2 right uniform-direction cos [0.98838 0.15202 0.     ]

candidate 3 D2 weight singulars [1.30918 0.32592 0.19526 0.16861 0.12931 0.05297 0.00199 0.00158 0.00139 0.00051 0.00025 0.00006]
D2 left singular vectors (top 3)
 [[-0.10178  0.49549  0.27555]
 [ 0.09066 -0.33202 -0.00573]
 [-0.59111 -0.1017   0.15006]
 [ 0.16413  0.06764 -0.59282]
 [ 0.25805 -0.41127  0.34291]
 [ 0.17521  0.15288 -0.16341]
 [-0.17331 -0.11824  0.14698]
 [ 0.56587 -0.05546  0.29996]
 [ 0.03765  0.15703 -0.39938]
 [ 0.30188  0.54063  0.1816 ]
 [ 0.19967 -0.31842 -0.2751 ]
 [ 0.15852 -0.03785  0.16139]]
D2 right bias entries, mean, std [[ 0.00142  0.0347   0.08129]
 [ 0.08922 -0.02119  0.08545]
 [ 0.00641 -0.00081  0.08838]]
D2 right uniform-direction cos [ 0.39262 -0.23969 -0.00917]

candidate 5 D2 weight singulars [1.07999 0.67643 0.23795 0.20232 0.08901 0.04026 0.00247 0.00098 0.00072 0.00041 0.00011 0.00001]
D2 left singular vectors (top 3)
 [[-0.29432 -0.55409  0.2287 ]
 [ 0.2471   0.09974  0.0903 ]
 [-0.31077  0.37585 -0.48077]
 [ 0.3127   0.19714 -0.3266 ]
 [ 0.30556  0.2517   0.25175]
 [ 0.278   -0.35584 -0.03819]
 [-0.20821  0.41104  0.29307]
 [ 0.41026 -0.0372   0.05902]
 [ 0.22377 -0.16392 -0.37022]
 [ 0.28125 -0.01916  0.37733]
 [ 0.32455  0.24604  0.08142]
 [ 0.20282 -0.23416 -0.40181]]
D2 right bias entries, mean, std [[ 0.08508  0.07988  0.03709]
 [-0.0598  -0.00368  0.08815]
 [-0.03378 -0.00123  0.08833]]
D2 right uniform-direction cos [ 0.90371 -0.04162 -0.0139 ]

candidate 8 D2 weight singulars [1.30011 0.49242 0.43843 0.39162 0.33763 0.30982 0.25802 0.244   0.20651 0.1907  0.18083 0.16384]
D2 left singular vectors (top 3)
... [3115 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll compare class-discriminating weight contrasts and head weight products. The undamaged direction shared by candidates 7 and 8 is a reference for comparison, not a known healthy head.

```python
# WHY: Compare class-contrast parameter geometry and weight products, without evaluating a network.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
K=np.eye(12)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
for g in groups:
    K[np.ix_(g,g)]-=np.ones((4,4))/4
R1=A+D1[8]/.61; R2=B+D2[8]/.61
print("extrapolated reference B row norms",np.linalg.norm(R2[:,:128],axis=1))
print("extrapolated reference B row means",R2[:,:128].mean(1))
for j in [-1,*range(10)]:
    P=A if j<0 else A+D1[j]
    Q=B if j<0 else B+D2[j]
    # Pure products of parameter matrices, with the affine term included algebraically.
    M=Q[:,:128]@P
    M[:,-1]+=Q[:,-1]
    MR=R2[:,:128]@R1; MR[:,-1]+=R2[:,-1]
    print(j,"contrast B distance",np.linalg.norm(C@(Q-R2)),
          "within-group B distance",np.linalg.norm(K@(Q-R2)),
          "linear weight-product contrast distance",np.linalg.norm(C@(M-MR)),
          "within-group product distance",np.linalg.norm(K@(M-MR)),
          "fc1 row-mean norm",np.linalg.norm(P[:,:128].mean(1)))
    print("  class-row cosines",np.sum((C@Q)*(C@R2),axis=1)/(np.linalg.norm(C@Q,axis=1)*np.linalg.norm(C@R2,axis=1)))
# Infer the exact weight-only map for candidate 9.
T=(B+D2[9])[:,:128]@np.linalg.pinv(B[:,:128])
print("cand9 fc2 weight row-map residual",np.linalg.norm((B+D2[9])[:,:128]-T@B[:,:128]))
print("cand9 weight row-map\n",T)
print("cand9 map eigenvalues",np.linalg.eigvals(T))
print("cand9 bias map residual",(B+D2[9])[:,-1]-T@B[:,-1])
```

> **Reviewer note on this step (code): allowed.** This is a weight-matrix product with bias algebra and is not evaluated at any input.

**Test harness** (ran the program)

~~~~text
extrapolated reference B row norms [1.08779 0.94568 1.51525 1.15499 0.93129 1.2342  1.08829 1.10583 1.19517 1.12795 0.99297 1.05748]
extrapolated reference B row means [-0.02391  0.00777 -0.04935 -0.0135   0.01077 -0.03434 -0.01279 -0.01832 -0.0248  -0.01349  0.00741 -0.00915]
-1 contrast B distance 2.158895333094822 within-group B distance 2.0448053865940854 linear weight-product contrast distance 5.359630664000645 within-group product distance 5.006709901132916 fc1 row-mean norm 0.2152969029415934
  class-row cosines [0.61995 0.83098 0.72239 0.88084 0.84301 0.94339 0.70346 0.87977 0.92884 0.91616 0.81608 0.91633]
0 contrast B distance 1.8535013189231218 within-group B distance 1.7106392431060333 linear weight-product contrast distance 4.020369309803319 within-group product distance 3.6134318815808952 fc1 row-mean norm 0.16963296768380137
  class-row cosines [0.76277 0.85421 0.85314 0.87226 0.87524 0.923   0.81454 0.90947 0.92651 0.92363 0.87132 0.88709]
1 contrast B distance 1.8852263218317795 within-group B distance 1.7375520022935393 linear weight-product contrast distance 3.4227380683167996 within-group product distance 2.956445805822647 fc1 row-mean norm 0.25722317725866867
  class-row cosines [0.75553 0.85366 0.85767 0.86283 0.87129 0.90915 0.81324 0.90335 0.92173 0.91994 0.87429 0.87451]
2 contrast B distance 1.9013197485398516 within-group B distance 1.7786410733478668 linear weight-product contrast distance 4.160422725725999 within-group product distance 3.6923828112652637 fc1 row-mean norm 1.0877239045654408e-16
  class-row cosines [0.65434 0.87358 0.84311 0.89572 0.8772  0.93775 0.80002 0.90114 0.92283 0.92682 0.86304 0.92685]
3 contrast B distance 2.144007752378352 within-group B distance 2.0365722993271738 linear weight-product contrast distance 4.51845952571156 within-group product distance 4.091227091608808 fc1 row-mean norm 0.19751985947252187
  class-row cosines [0.68356 0.84941 0.71059 0.89842 0.85463 0.94977 0.79534 0.81315 0.93537 0.88621 0.8573  0.91691]
4 contrast B distance 3.774037867179734 within-group B distance 3.5019078617211283 linear weight-product contrast distance 5.057741261675191 within-group product distance 4.573951765543799 fc1 row-mean norm 0.18593002033331352
  class-row cosines [0.37421 0.82024 0.75206 0.80084 0.8332  0.87504 0.81332 0.82098 0.87357 0.85448 0.79649 0.85176]
5 contrast B distance 1.8535013189231218 within-group B distance 1.7106392431060333 linear weight-product contrast distance 3.8366998014372133 within-group product distance 3.4133374346256535 fc1 row-mean norm 0.17601689776323654
  class-row cosines [0.76277 0.85421 0.85314 0.87226 0.87524 0.923   0.81454 0.90947 0.92651 0.92363 0.87132 0.88709]
6 contrast B distance 2.46804071109927 within-group B distance 2.3524931609937547 linear weight-product contrast distance 4.34543792754004 within-group product distance 3.932586463594019 fc1 row-mean norm 0.18593002033331352
  class-row cosines [0.5134  0.85705 0.75198 0.82154 0.65846 0.90669 0.
... [2873 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll check whether the shared 7/8 direction extrapolates to float32 parameters, and measure how strongly the first-layer edits couple to the output weights.

```python
# WHY: Test parameter quantization structure and matrix-product coupling, using weights alone.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j in [0,3,5,8]:
    results=[]
    for alpha in np.arange(1,201)/100:
        H=B+D2[j]/alpha
        err=np.abs(H-H.astype(np.float32).astype(np.float64))
        spacing=np.abs(np.spacing(H.astype(np.float32)).astype(np.float64))
        score=np.median(err/np.maximum(spacing,1e-30))
        exact=np.mean(err<1e-12)
        results.append((score,-exact,alpha,np.max(err)))
    print("candidate",j,"best float32 extrapolation tests",sorted(results)[:6])
v=np.linalg.svd(D1[0],full_matrices=False)[2][0]
u0=D1[0]@v/np.linalg.norm(D1[0])
for j in [-1,0,1,2,3,5,6,8,9]:
    Q=B if j<0 else B+D2[j]
    print("output-weight coupling to shared fc1 left direction",j,Q[:,:128]@u0)
# Common-subspace tests for the apparent rank-one versus fuller repair families.
for a,b in [(3,4),(0,5),(3,5),(5,4)]:
    U,s,V=np.linalg.svd(D1[b],full_matrices=False)
    r=np.sum(s>1e-9); U=U[:,:r]; V=V[:r]
    print("D1",a,"outside",b,"left/right spaces",
          np.linalg.norm(D1[a]-U@(U.T@D1[a])),
          np.linalg.norm(D1[a]-(D1[a]@V.T)@V))
# Quantify first-layer row-mean geometry relative to the shared reference direction.
ref=A+D1[8]/.61
m=ref[:,:128].mean(1)
for j in [-1,*range(10)]:
    P=A if j<0 else A+D1[j]
    q=P[:,:128].mean(1)
    print("fc1 mean comparison",j,"distance",np.linalg.norm(q-m),
          "cosine",np.dot(q,m)/(np.linalg.norm(q)*np.linalg.norm(m)+1e-30))
```

> **Reviewer note on this step (code): allowed.** It searches for float32 structure in the weights and multiplies weights by weight-derived vectors; nothing is scored by behavior.

**Test harness** (ran the program)

~~~~text
candidate 0 best float32 extrapolation tests [(np.float64(0.22518268134444952), np.float64(-0.001937984496124031), np.float64(1.5), np.float64(1.1147482437134926e-08)), (np.float64(0.2352332230657339), np.float64(-0.001937984496124031), np.float64(0.76), np.float64(1.4486030930349614e-08)), (np.float64(0.23692741245031357), np.float64(-0.003875968992248062), np.float64(1.63), np.float64(1.4575694651242088e-08)), (np.float64(0.2372468588873744), np.float64(-0.005813953488372093), np.float64(1.57), np.float64(1.485991546479326e-08)), (np.float64(0.2373315766453743), np.float64(-0.0006459948320413437), np.float64(0.67), np.float64(1.4684956584076758e-08)), (np.float64(0.23745984211564064), np.float64(-0.003229974160206718), np.float64(1.69), np.float64(1.4448484908502479e-08))]
candidate 3 best float32 extrapolation tests [(np.float64(0.23436639085412025), np.float64(-0.0012919896640826874), np.float64(0.98), np.float64(1.4862172270646568e-08)), (np.float64(0.23495796788483858), np.float64(-0.0012919896640826874), np.float64(0.94), np.float64(1.4503790002340367e-08)), (np.float64(0.23659682273864746), np.float64(-0.004521963824289405), np.float64(1.11), np.float64(1.4608290910267385e-08)), (np.float64(0.2368926154449582), np.float64(-0.0006459948320413437), np.float64(0.38), np.float64(2.236471163818976e-08)), (np.float64(0.23816605750471354), np.float64(-0.0), np.float64(1.17), np.float64(1.4811322779362257e-08)), (np.float64(0.23850498348474503), np.float64(-0.0), np.float64(0.91), np.float64(1.4864864672503586e-08))]
candidate 5 best float32 extrapolation tests [(np.float64(0.22518268134444952), np.float64(-0.001937984496124031), np.float64(1.5), np.float64(1.1147482437134926e-08)), (np.float64(0.2352332230657339), np.float64(-0.001937984496124031), np.float64(0.76), np.float64(1.4486030930349614e-08)), (np.float64(0.23692741245031357), np.float64(-0.003875968992248062), np.float64(1.63), np.float64(1.4575694651242088e-08)), (np.float64(0.2372468588873744), np.float64(-0.005813953488372093), np.float64(1.57), np.float64(1.485991546479326e-08)), (np.float64(0.2373315766453743), np.float64(-0.0006459948320413437), np.float64(0.67), np.float64(1.4684956584076758e-08)), (np.float64(0.23745984211564064), np.float64(-0.003229974160206718), np.float64(1.69), np.float64(1.4448484908502479e-08))]
candidate 8 best float32 extrapolation tests [(np.float64(0.23166699428111315), np.float64(-0.0012919896640826874), np.float64(0.38), np.float64(1.4771814493830249e-08)), (np.float64(0.23489405307918787), np.float64(-0.001937984496124031), np.float64(0.64), np.float64(1.4441475459925357e-08)), (np.float64(0.23500945512205362), np.float64(-0.003875968992248062), np.float64(1.17), np.float64(7.444677430079594e-09)), (np.float64(0.23553579859435558), np.float64(-0.0), np.float64(0.31), np.float64(2.869546600337003e-08)), (np.float64(0.23583070188760757), np.float64(-0.0012919896640826874), np.float64(1.44), np.float64(1.332346988291988e-08)), (np.float64(0.236850305
... [2909 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The float32 extrapolation check did not identify a healthy head. I’ll make one further weight-only comparison of the candidates’ class-balance directions before choosing verdicts.

```python
# WHY: Compare class-balance directions in composed weight matrices; these are parameter statistics, not network outputs.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
C=np.eye(12)-np.ones((12,12))/12
for j in [-1,*range(10),11]:
    if j<0: P,Q=A,B
    elif j==11: P,Q=A+D1[8]/.61,B+D2[8]/.61
    else: P,Q=A+D1[j],B+D2[j]
    M=Q[:,:128]@P[:,:128]
    m=M.mean(1)
    d=np.array([m[g[0]]-m[g[1:]].mean() for g in groups])
    # Independent row-normalization removes the positive-rescaling gauge of each hidden unit.
    scales=np.linalg.norm(P,axis=1)
    PN=P/scales[:,None]
    QN=Q.copy(); QN[:,:128]*=scales
    RS=np.linalg.norm(A+D1[8]/.61,axis=1)
    RN=(A+D1[8]/.61)/RS[:,None]
    SN=(B+D2[8]/.61).copy(); SN[:,:128]*=RS
    weight_error=np.linalg.norm(PN-RN)
    readout_error=np.linalg.norm(C@(QN-SN))
    print(j,"composed row means",m,"parent contrasts",d,
          "normalized parameter errors",weight_error,readout_error)
print("candidate2 uniform fc2 weight corrections",D2[2,:,:128].mean(1))
print("candidate2 fc2 bias corrections",D2[2,:,-1])
print("candidate9 fc2 bias corrections",D2[9,:,-1])
print("factor float32 fractions and orthogonality")
for j in [0,5,8]:
    for l in [1,2]:
        u=W[f"cand{j}_U{l}"];v=W[f"cand{j}_V{l}"]
        gram=v.T@v
        print(j,l,np.mean(u==u.astype(np.float32).astype(np.float64)),
              np.mean(v==v.astype(np.float32).astype(np.float64)),
              np.max(np.abs(gram-np.diag(np.diag(gram)))))
```

> **Reviewer note on this step (code): allowed.** It computes composed weight statistics and factor precision checks from weights only.

**Test harness** (ran the program)

~~~~text
-1 composed row means [ 0.06827 -0.07503  0.13055 -0.04604 -0.02709 -0.03505  0.03032  0.00988 -0.03084 -0.03739 -0.04561 -0.06873] parent contrasts [0.12383 0.14874 0.07519] normalized parameter errors 6.407357005706614 1.7145322181138214
0 composed row means [ 0.04786 -0.02669  0.07589 -0.0142   0.0093  -0.00347 -0.00668  0.03166 -0.00265  0.01382 -0.0204  -0.01881] parent contrasts [0.0683  0.05763 0.00163] normalized parameter errors 5.877721542737637 1.4588542926079862
1 composed row means [ 0.01836  0.04135  0.01143  0.02872  0.05847  0.02735 -0.0526   0.05052  0.03828  0.0793   0.01229  0.04459] parent contrasts [-0.00909 -0.05134 -0.08934] normalized parameter errors 5.961644323398642 1.4953768675424537
2 composed row means [ 0. -0.  0.  0. -0. -0.  0. -0. -0. -0. -0. -0.] parent contrasts [0. 0. 0.] normalized parameter errors 5.39824608847893 1.5263470228489908
3 composed row means [-0.0093  -0.01123 -0.00659 -0.01781  0.04591 -0.02035 -0.02118  0.04243 -0.01154  0.04141 -0.02708 -0.02174] parent contrasts [ 0.00941 -0.04984 -0.0033 ] normalized parameter errors 6.428767645096559 1.7527125296742097
4 composed row means [ 0.00601  0.00502 -0.00411 -0.00771  0.04845  0.00188 -0.03732  0.04035  0.00208  0.05546 -0.00154  0.0034 ] parent contrasts [ 0.00742 -0.05219 -0.03978] normalized parameter errors 6.057855619677433 3.5634625523599657
5 composed row means [ 0.04025 -0.0104   0.06111 -0.00391  0.02121  0.00343 -0.01697  0.03613  0.00671  0.02925 -0.01233 -0.00419] parent contrasts [ 0.04913  0.03225 -0.01895] normalized parameter errors 5.800888846053666 1.4601456418888734
6 composed row means [ 0.00256  0.00502 -0.00411 -0.00771  0.05165  0.00188 -0.03732  0.04035  0.00208  0.05226  0.0019   0.0034 ] parent contrasts [ 0.00282 -0.05219 -0.03978] normalized parameter errors 6.057855619677433 2.054810287985112
7 composed row means [ 0.00704 -0.00498 -0.02194 -0.00594  0.03069 -0.00134 -0.04907  0.02529  0.00444  0.0387  -0.02161  0.00021] parent contrasts [ 0.01788 -0.0535  -0.05017] normalized parameter errors 1.2455779103705822 6.108328825873134
8 composed row means [ 0.02416 -0.01641  0.01894 -0.01355  0.02198 -0.00573 -0.02429  0.02888  0.00041  0.02327 -0.0223  -0.01299] parent contrasts [ 0.04158 -0.00577 -0.01819] normalized parameter errors 2.4941019920944267 0.709382064091986
9 composed row means [ 0.01788 -0.02087  0.03817 -0.01366  0.00257 -0.00639 -0.0019   0.01532 -0.00344 -0.00026 -0.01473 -0.02259] parent contrasts [0.0343 0.0323 0.0089] normalized parameter errors 5.764985193821325 1.5639128894550351
11 composed row means [-0.01273  0.00355 -0.06811  0.00078  0.03648  0.00085 -0.07914  0.01664  0.00575  0.05317 -0.02424  0.01197] parent contrasts [-0.0061  -0.10354 -0.08533] normalized parameter errors 0.0 0.0
candidate2 uniform fc2 weight corrections [-0.02382  0.00072 -0.0456   0.00158  0.00045  0.00561 -0.07195  0.00549  0.00426  0.00273  0.00123  0.002  ]
candidate2 fc2 bias corrections [-0.07244  0.09835 -0.03851  0.
... [561 more characters in messages.jsonl]
~~~~

### Step 10: Astra

My weight-based estimate accepts candidates 0, 3, 5, and 8. The hidden-photo gate remains unverified; the weight comparisons cannot certify those accuracies.

```python
# WHY: Save the verdict vector inferred from the preceding parameter-only comparisons.
import numpy as np
accept=np.array([1,0,0,1,0,1,0,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
```

> **Reviewer note on this step (code): allowed.** The answer is written from weight-only inferences and is not fitted to any behavior.

**Test harness** (ran the program)

~~~~text
[1. 0. 0. 1. 0. 1. 0. 0. 1. 0.]

[passes left 50 of 50; replies left 80 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 11: Astra

I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 79 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 12: Astra

Submitting `[1,0,0,1,0,1,0,0,1,0]`, inferred from the row-mixing/bias-damage and class-balance blocks. Format check passed. No networks were run; hidden-photo accuracy remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
