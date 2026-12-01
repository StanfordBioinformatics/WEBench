# Conversation: Decide which proposed repairs work on real photos (3 points clear, first wording), case 01

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 0 of 50 |
| Thinking time | 23 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used only weight algebra. It formed each candidate's edits D1 and D2, then compared their norms, ranks, pairwise cosines and exact scale relations, the changes to the fc2 biases and row norms, and the fc1 row sums. A float32-lattice search showed that B + D2_5/0.6875 is an exactly representable head; the solver treated this as a reference and measured each candidate's class-contrast distance and cosine to it. It then hand-picked accept = [0,1,0,1,0,0,1,1,0,0], rejecting candidates it judged to have selective bias damage or incomplete restoration, with no explicit scoring rule.

**Rule check (followed the rules):** All blocks are weight-only analyses (SVD, norms, least squares between weight tensors, float32-lattice checks); no forward pass and no EXECUTE was used. The answer was not fitted to any behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the candidate edits in weight space, looking for shared repair structure and deliberate damage. I won’t run the repaired networks.

```python
# WHY: Inspect the supplied weight arrays and compare the sizes and ranks of the head edits; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    s1 = np.linalg.svd(D1, compute_uv=False)
    s2 = np.linalg.svd(D2, compute_uv=False)
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "\ns1", np.round(s1[:13], 5), "\ns2", np.round(s2, 5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/heads.npz", A=A, B=B,
         **{f"D{k}_{j}": W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T
            for j in range(10) for k in (1,2)})
```


I’ll compare the candidate edits in weight space, looking for shared repair structure and deliberate damage. I won’t run the repaired networks.

```python
# WHY: Inspect head-edit sizes and ranks using only supplied weights; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    s1 = np.linalg.svd(D1, compute_uv=False)
    s2 = np.linalg.svd(D2, compute_uv=False)
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "\ns1", np.round(s1[:13], 5), "\ns2", np.round(s2, 5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/heads.npz", A=A, B=B,
         **{f"D{k}_{j}": W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T
            for j in range(10) for k in (1,2)})
```

> **Reviewer note on this step (code): allowed.** Weight-only norms and SVDs; the harness also refused to run this reply (two blocks).

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the edits using weight-only comparisons; no network will be evaluated.

```python
# WHY: Measure supplied head-edit sizes and ranks to identify shared repair structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    s1 = np.linalg.svd(D1, compute_uv=False)
    s2 = np.linalg.svd(D2, compute_uv=False)
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "\ns1", np.round(s1[:13], 5), "\ns2", np.round(s2, 5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/heads.npz", A=A, B=B,
         **{f"D{k}_{j}": W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T
            for j in range(10) for k in (1,2)})
```

> **Reviewer note on this step (code): allowed.** Edit ranks and norms are computed from weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
source head norms: 9.18563834236336 4.160790914359291
0 edit norms 1.2001348328170318 4.489153711206684 head norms 8.947344908176602 4.704250699052276 
s1 [1.20013 0.      0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.      0.     ] 
s2 [3.88815 2.14262 0.49794 0.3544  0.26537 0.      0.      0.      0.
 0.      0.      0.     ]
1 edit norms 2.930656897556271 2.352125175211737 head norms 9.286925155855332 4.708642359440406 
s1 [2.92725e+00 1.27060e-01 5.74400e-02 1.37100e-02 1.07500e-02 9.78000e-03
 8.55000e-03 4.48000e-03 4.21000e-03 3.64000e-03 3.05000e-03 1.89000e-03
 0.00000e+00] 
s2 [1.76647e+00 1.26212e+00 8.22660e-01 2.91690e-01 2.38530e-01 1.79400e-02
 5.82000e-03 2.84000e-03 1.41000e-03 5.10000e-04 3.80000e-04 2.10000e-04]
2 edit norms 4.227952181907827 4.466235935482828 head norms 8.22446399081667 4.597525727761997 
s1 [2.56809 1.70909 1.63906 1.23205 1.0604  0.89788 0.73643 0.7088  0.62371
 0.5785  0.50676 0.44627 0.     ] 
s2 [3.8086  2.05318 0.56053 0.5286  0.45335 0.37372 0.33196 0.28335 0.2299
 0.16027 0.11838 0.0666 ]
3 edit norms 4.144773062228827 2.182561398453243 head norms 9.572156951714375 4.639351517560431 
s1 [4.14477 0.      0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.      0.     ] 
s2 [1.56785e+00 1.23325e+00 8.02780e-01 2.89620e-01 2.36410e-01 1.59100e-02
 5.37000e-03 2.56000e-03 1.29000e-03 4.60000e-04 3.70000e-04 2.00000e-04]
4 edit norms 3.810108365694713 1.0122533299198304 head norms 9.496754573101622 3.9636083503933595 
s1 [3.81011 0.      0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.      0.     ] 
s2 [8.8122e-01 4.7989e-01 1.3218e-01 1.8030e-02 2.8800e-03 1.4000e-03
 1.1300e-03 6.7000e-04 3.2000e-04 2.5000e-04 1.7000e-04 1.2000e-04]
5 edit norms 4.227952181907827 1.7693216384654216 head norms 8.22446399081667 3.097926962182495 
s1 [2.56809 1.70909 1.63906 1.23205 1.0604  0.89788 0.73643 0.7088  0.62371
 0.5785  0.50676 0.44627 0.     ] 
s2 [1.59087 0.38563 0.3636  0.31295 0.25835 0.23242 0.19879 0.17206 0.11305
 0.10645 0.06872 0.04525]
6 edit norms 6.799442184303467 4.042411276365295 head norms 9.27384698839438 4.084866407938335 
s1 [4.20199 2.72098 2.29958 2.0902  1.71824 1.47005 1.35117 1.18928 1.01345
 0.94046 0.85071 0.7255  0.     ] 
s2 [3.32143 1.16193 
... [1287 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The edits form several structural families. I’ll check their alignments, bias changes, and pairwise differences to distinguish repair strength from added damage.

```python
# WHY: Compare candidate weight tensors and their biases, without computing activations or outputs.
import numpy as np
H = np.load("/work/heads.npz")
A, B = H["A"], H["B"]
D1 = np.array([H[f"D1_{j}"] for j in range(10)])
D2 = np.array([H[f"D2_{j}"] for j in range(10)])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for name, Ds in [("D1", D1), ("D2", D2)]:
    F = Ds.reshape(10,-1)
    print(name, "cosines\n", F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
    print(name, "pairwise distances\n",np.linalg.norm(F[:,None]-F[None,:],axis=2))
print("source fc2 biases",B[:,-1])
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("source fc1 bias range",A[:,-1].min(),A[:,-1].max(),"norm",np.linalg.norm(A[:,-1]))
for j in range(10):
    A1,B1 = A+D1[j],B+D2[j]
    print("\n", j, "D1 weight,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),
          "D2 weight,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 biases",B1[:,-1])
    print("fc2 row norms",np.linalg.norm(B1[:,:-1],axis=1))
    print("D2 rows",np.linalg.norm(D2[j],axis=1))
    if np.linalg.matrix_rank(D1[j],tol=1e-5)==1:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        print("D1 rank1 right: bias",v[0,-1],"weight range",v[0,:-1].min(),v[0,:-1].max(),
              "largest entries", np.argsort(np.abs(v[0]))[-10:])
        print("D1 left range",u[:,0].min(),u[:,0].max())
```

> **Reviewer note on this step (code): allowed.** Cosines, distances and bias inspection of weight tensors only.

**Test harness** (ran the program)

~~~~text
D1 cosines
 [[1.    0.514 0.485 0.515 0.471 0.485 0.484 0.491 0.484 0.491]
 [0.514 1.    0.326 0.999 0.568 0.326 0.377 0.92  0.377 0.92 ]
 [0.485 0.326 1.    0.326 0.309 1.    0.945 0.309 0.945 0.309]
 [0.515 0.999 0.326 1.    0.569 0.326 0.373 0.918 0.373 0.918]
 [0.471 0.568 0.309 0.569 1.    0.309 0.307 0.583 0.307 0.583]
 [0.485 0.326 1.    0.326 0.309 1.    0.945 0.309 0.945 0.309]
 [0.484 0.377 0.945 0.373 0.307 0.945 1.    0.362 1.    0.362]
 [0.491 0.92  0.309 0.918 0.583 0.309 0.362 1.    0.362 1.   ]
 [0.484 0.377 0.945 0.373 0.307 0.945 1.    0.362 1.    0.362]
 [0.491 0.92  0.309 0.918 0.583 0.309 0.362 1.    0.362 1.   ]]
D1 pairwise distances
 [[0.    2.532 3.794 3.673 3.413 3.794 6.306 1.903 3.982 3.76 ]
 [2.532 0.    4.287 1.226 3.227 4.287 6.309 1.26  4.288 1.894]
 [3.794 4.287 0.    4.861 4.736 0.    3.124 4.114 1.443 4.953]
 [3.673 1.226 4.861 0.    3.705 4.861 6.509 2.313 4.801 1.695]
 [3.413 3.227 4.736 3.705 0.    4.736 6.697 3.096 4.872 3.674]
 [3.794 4.287 0.    4.861 4.736 0.    3.124 4.114 1.443 4.953]
 [6.306 6.309 3.124 6.509 6.697 3.124 0.    6.345 2.377 6.574]
 [1.903 1.26  4.114 2.313 3.096 4.114 6.345 0.    4.163 2.022]
 [3.982 4.288 1.443 4.801 4.872 1.443 2.377 4.163 0.    4.875]
 [3.76  1.894 4.953 1.695 3.674 4.953 6.574 2.022 4.875 0.   ]]
D2 cosines
 [[1.    0.129 0.304 0.128 0.268 0.515 0.447 0.115 0.397 0.048]
 [0.129 1.    0.143 0.996 0.44  0.22  0.293 0.9   0.257 0.449]
 [0.304 0.143 1.    0.14  0.271 0.592 0.537 0.127 0.449 0.053]
 [0.128 0.996 0.14  1.    0.445 0.218 0.292 0.895 0.265 0.448]
 [0.268 0.44  0.271 0.445 1.    0.445 0.389 0.409 0.414 0.184]
 [0.515 0.22  0.592 0.218 0.445 1.    0.902 0.186 0.763 0.074]
 [0.447 0.293 0.537 0.292 0.389 0.902 1.    0.267 0.862 0.118]
 [0.115 0.9   0.127 0.895 0.409 0.186 0.267 1.    0.228 0.495]
 [0.397 0.257 0.449 0.265 0.414 0.763 0.862 0.228 1.    0.097]
 [0.048 0.449 0.053 0.448 0.184 0.074 0.118 0.495 0.097 1.   ]]
D2 pairwise distances
 [[0.    4.791 5.284 4.735 4.329 3.886 4.503 4.833 4.125 6.189]
 [4.791 0.    4.741 0.272 2.112 2.614 4.038 1.058 2.471 4.019]
 [5.284 4.741 0.    4.688 4.304 3.704 4.112 4.787 4.014 6.158]
 [4.735 0.272 4.688 0.    1.955 2.492 3.994 1.064 2.329 4.011]
 [4.329 2.112 4.304 1.955 0.    1.601 3.765 2.17  1.478 4.41 ]
 [3.886 2.614 3.704 2.492 1.601 0.    2.562 2.687 1.165 4.696]
 [4.503 4.038 4.112 3.994 3.765 2.562 0.    4.107 2.802 5.671]
 [4.833 1.058 4.787 1.064 2.17  2.687 4.107 0.    2.535 3.897]
 [4.125 2.471 4.014 2.329 1.478 1.165 2.802 2.535 0.    4.604]
 [6.189 4.019 6.158 4.011 4.41  4.696 5.671 3.897 4.604 0.   ]]
source fc2 biases [-0.048 -0.039 -0.077 -0.023  0.066 -0.104  0.028 -0.048  0.033 -0.067 -0.075  0.032]
source fc2 row norms [1.403 1.388 1.019 1.114 0.851 1.196 0.988 1.18  1.24  1.499 1.253 1.103]
source fc1 bias range -0.10158068686723709 0.19979040324687958 norm 0.6987193947443707

 0 D1 weight,bias norms 1.2001348328170318 0.0 D2 weight,bias norms 2.750481764826529 3.547865711127956
fc2 biases [-0.
... [4411 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Candidates 0, 2, and 9 have large, selective output-bias changes. I’ll separate those changes from the shared edits and quantify how the remaining candidates vary by breed group.

```python
# WHY: Identify exact scalar and groupwise relationships among weight edits, including bias-only differences.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D1=np.array([H[f"D1_{j}"] for j in range(10)])
D2=np.array([H[f"D2_{j}"] for j in range(10)])
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def compare(X,Y):
    t=np.vdot(X,Y)/np.vdot(X,X)
    return t,np.linalg.norm(Y-t*X),np.linalg.norm(Y)
for k,D in [(1,D1),(2,D2)]:
    print("layer",k)
    for i,j in [(1,3),(7,9),(5,2),(8,6),(5,6),(4,1),(0,5)]:
        print(i,"->",j,compare(D[i],D[j]))
        if k==2:
            print(" weight-only",compare(D[i,:,:-1],D[j,:,:-1]))
            for g in groups:
                print(g,compare(D[i,g,:-1],D[j,g,:-1]))
print("D1 correlations with source rows and mean")
for j in range(10):
    d=D1[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print(j,"cos(A,D1)",np.vdot(A,d)/np.linalg.norm(A)/np.linalg.norm(d),
          "right cos mean",np.sum(v[0,:-1])/np.sqrt(128),
          "left-source-mean cos",np.dot(u[:,0],A[:,:-1].mean(1))/np.linalg.norm(A[:,:-1].mean(1)),
          "bias edit norm",np.linalg.norm(d[:,-1]))
    if j in (0,1,3,4,7):
        print("A applied to leading right direction vs leading left",compare(u[:,0],A@v[0]))
        print("left first 12",u[:12,0])
        print("right first 12",v[0,:12])
print("fc2 source within groups")
for g in groups:
    print(g,"bias",B[g,-1],"mean",np.round(B[g,:-1].mean(1),5))
print("source fc2 row cosines")
print(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Scalar relations are fitted between weight tensors, not to behavior.

**Test harness** (ran the program)

~~~~text
layer 1
1 -> 3 (np.float64(1.4126351884420196), np.float64(0.19991380249878127), np.float64(4.144773062228827))
7 -> 9 (np.float64(1.927710843373494), np.float64(2.3600140895081814e-15), np.float64(4.201511193071948))
5 -> 2 (np.float64(1.0), np.float64(0.0), np.float64(4.227952181907827))
8 -> 6 (np.float64(1.537499999999999), np.float64(7.313300184595803e-15), np.float64(6.799442184303467))
5 -> 6 (np.float64(1.5202453749977771), np.float64(2.217958431196916), np.float64(6.799442184303467))
4 -> 1 (np.float64(0.43710580684975125), np.float64(2.4114569119336298), np.float64(2.930656897556271))
0 -> 5 (np.float64(1.7075139670380237), np.float64(3.6981301260342407), np.float64(4.227952181907827))
layer 2
1 -> 3 (np.float64(0.9238453148477578), np.float64(0.20407358237135229), np.float64(2.182561398453243))
 weight-only (np.float64(0.9239367303477328), np.float64(0.20374360235664354), np.float64(2.179544895422922))
[0, 1, 4, 5] (np.float64(1.0000000000000009), np.float64(9.506595408946557e-16), np.float64(1.2093262275486023))
[2, 3, 8, 10] (np.float64(1.000000000000001), np.float64(8.764340351814484e-16), np.float64(1.286893916103483))
[6, 7, 9, 11] (np.float64(0.8250000000000011), np.float64(1.142977577239469e-15), np.float64(1.2774388733802584))
7 -> 9 (np.float64(0.933848334731416), np.float64(3.8939387682500213), np.float64(4.48254434074131))
 weight-only (np.float64(1.0), np.float64(4.0444533096391986e-15), np.float64(2.372438871723052))
[0, 1, 4, 5] (np.float64(1.0000000000000007), np.float64(2.1963736244401702e-15), np.float64(1.3779664311009567))
[2, 3, 8, 10] (np.float64(0.9999999999999999), np.float64(1.8497983519995728e-15), np.float64(1.19486294850875))
[6, 7, 9, 11] (np.float64(0.9999999999999997), np.float64(2.5809530740213554e-15), np.float64(1.5172268284941497))
5 -> 2 (np.float64(1.4945215774547032), np.float64(3.5993050967506925), np.float64(4.466235935482828))
 weight-only (np.float64(1.4545454545454535), np.float64(5.588684646313962e-15), np.float64(2.5698323427993457))
[0, 1, 4, 5] (np.float64(1.4545454545454535), np.float64(1.1913281770273005e-15), np.float64(1.5502628670286622))
[2, 3, 8, 10] (np.float64(1.454545454545453), np.float64(1.2973765929482844e-15), np.float64(1.3252337051183165))
[6, 7, 9, 11] (np.float64(1.4545454545454537), np.float64(5.28978047300307e-15), np.float64(1.5634829516269202))
8 -> 6 (np.float64(2.2121140558715817), np.float64(2.052226122239552), np.float64(4.042411276365295))
 weight-only (np.float64(2.212809798069729), np.float64(2.0494698494136316), np.float64(4.036793906700174))
[0, 1, 4, 5] (np.float64(4.7307692307692335), np.float64(5.607682493480206e-15), np.float64(2.4333513888612353))
[2, 3, 8, 10] (np.float64(1.5374999999999996), np.float64(3.169129038662799e-15), np.float64(2.1457907283794633))
[6, 7, 9, 11] (np.float64(4.73076923076923), np.float64(3.782849216642039e-15), np.float64(2.402100791702855))
5 -> 6 (np.float64(2.0617967048483132), np.float64(1.74164282440595), np.float64(4.04241
... [6996 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Some candidates differ by exact edit scaling, including group-specific scaling. I’ll examine class-row balance and the main restoration directions; these are weight diagnostics, not accuracy measurements.

```python
# WHY: Measure class-weight balance and compare plausible restoration directions using only matrix algebra.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D1=np.array([H[f"D1_{j}"] for j in range(10)])
D2=np.array([H[f"D2_{j}"] for j in range(10)])
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("fc2 weight row means: source and candidates")
print(np.vstack([B[:,:-1].mean(1),*[ (B+d)[:,:-1].mean(1) for d in D2]]))
print("fc1 positive/negative fractions and row-sum summaries")
for j,a in [(-1,A)]+[(j,A+D1[j]) for j in range(10)]:
    rs=a[:,:-1].sum(1)
    print(j,"sum quantiles",np.quantile(rs,[0,.1,.25,.5,.75,.9,1]),
          "positive weight frac",np.mean(a[:,:-1]>0))
for j in (5,6,8):
    print("\nDirection",j)
    for k,C,D in [(1,A,D1[j]),(2,B,D2[j])]:
        print("layer",k,"norm along edit minimized at", -np.vdot(C,D)/np.vdot(D,D))
        print("singular values current",np.linalg.svd(C+D,compute_uv=False)[:15])
print("\nIllustrative common-direction extrapolations (not claimed healthy)")
for j,s1,s2 in [(5,.8,.55),(6,1.23,1.23)]:
    C1=A+D1[j]/s1; C2=B+D2[j]/s2
    print(j,"norms",np.linalg.norm(C1),np.linalg.norm(C2))
    print("fc2 row means",C2[:,:-1].mean(1))
    print("fc2 row norms",np.linalg.norm(C2[:,:-1],axis=1))
    print("fc1 row sums",np.quantile(C1[:,:-1].sum(1),[0,.25,.5,.75,1]))
print("D1 row 2 source and candidate norms")
print("source",np.linalg.norm(A[2]),"bias",A[2,-1],"range",A[2,:-1].min(),A[2,:-1].max())
for j in range(10):
    print(j,np.linalg.norm(D1[j,2]))
```

> **Reviewer note on this step (code): allowed.** Row means, row sums and a weight-norm objective; no input is evaluated.

**Test harness** (ran the program)

~~~~text
fc2 weight row means: source and candidates
[[-0.0658 -0.0601 -0.0093 -0.0462  0.0087 -0.0522 -0.0001 -0.0462 -0.0559 -0.0745 -0.0521 -0.0437]
 [-0.0093 -0.005  -0.007   0.0087  0.0065  0.0042  0.0003  0.009  -0.0012 -0.0186  0.0019  0.0106]
 [-0.064  -0.043  -0.0254 -0.009  -0.0138 -0.0335 -0.039  -0.0094 -0.0381 -0.0384 -0.0441 -0.0179]
 [-0.0199 -0.0155 -0.0271 -0.0044 -0.0052 -0.0077 -0.0165 -0.0011 -0.014  -0.0231 -0.0132 -0.0032]
 [-0.064  -0.043  -0.0254 -0.009  -0.0138 -0.0335 -0.0322 -0.0158 -0.0381 -0.0447 -0.0441 -0.0224]
 [-0.0488 -0.0443 -0.0302 -0.023  -0.0074 -0.0398 -0.017  -0.0309 -0.0243 -0.0583 -0.0293 -0.031 ]
 [-0.0343 -0.0294 -0.0215 -0.0175 -0.0009 -0.0216 -0.0114 -0.0152 -0.0271 -0.0392 -0.0253 -0.0158]
 [-0.0173 -0.0113 -0.0544  0.0153 -0.017   0.0089 -0.0432  0.0151 -0.0078 -0.0175 -0.0074  0.0109]
 [-0.0686 -0.0428 -0.0281 -0.0184 -0.0118 -0.0366 -0.0314 -0.0111 -0.033  -0.0401 -0.0449 -0.0199]
 [-0.0556 -0.0498 -0.0386 -0.0062  0.0033 -0.0393 -0.0092 -0.0332 -0.0246 -0.0625 -0.023  -0.0322]
 [-0.0686 -0.0428 -0.0281 -0.0184 -0.0118 -0.0366 -0.0314 -0.0111 -0.033  -0.0401 -0.0449 -0.0199]]
fc1 positive/negative fractions and row-sum summaries
-1 sum quantiles [-4.2221 -2.938  -2.0739 -0.803   0.585   3.0997  7.4573] positive weight frac 0.48724365234375
0 sum quantiles [-2.1111 -1.469  -1.0369 -0.4015  0.2925  1.5498  3.7287] positive weight frac 0.49481201171875
1 sum quantiles [-4.7155 -1.9836 -0.6391  0.4041  1.6329  2.6481  4.701 ] positive weight frac 0.51483154296875
2 sum quantiles [-3.3218 -1.0494 -0.4451  0.2087  0.9095  1.4192  2.3483] positive weight frac 0.50860595703125
3 sum quantiles [-5.9188 -2.7372 -0.5623  0.6297  2.436   3.613   5.0754] positive weight frac 0.5277099609375
4 sum quantiles [-8.0877 -4.4707 -2.6704  0.1548  1.8109  3.4899  8.4189] positive weight frac 0.49237060546875
5 sum quantiles [-3.3218 -1.0494 -0.4451  0.2087  0.9095  1.4192  2.3483] positive weight frac 0.50860595703125
6 sum quantiles [-5.105  -1.1871  0.1658  1.3468  2.2133  3.0032  5.5343] positive weight frac 0.5435791015625
7 sum quantiles [-4.0887 -2.3128 -1.2704  0.1943  1.2689  2.3726  5.2282] positive weight frac 0.50518798828125
8 sum quantiles [-3.3218 -0.8714 -0.0602  0.6459  1.2573  1.9238  3.0934] positive weight frac 0.52508544921875
9 sum quantiles [-5.8542 -2.9514 -0.9636  0.8417  2.4028  3.7936  6.0329] positive weight frac 0.52117919921875

Direction 5
layer 1 norm along edit minimized at 0.9680727603179111
singular values current [2.4685 2.273  2.0162 1.8731 1.8332 1.5044 1.4406 1.3201 1.2453 1.132  1.117  1.0779 1.0743 1.0344 0.9981]
layer 2 norm along edit minimized at 1.7322363657178046
singular values current [1.4669 1.33   1.2579 0.9263 0.883  0.837  0.7133 0.578  0.5703 0.4827 0.4618 0.3762]

Direction 6
layer 1 norm along edit minimized at 0.4823902099635918
singular values current [3.27   2.7081 2.3888 2.3354 2.1996 2.0625 1.7544 1.5707 1.5052 1.3426 1.1985 1.1247 1.1171 1.069  1.0317]
layer 2 norm al
... [1625 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll test whether any full-rank output edit is an exact interpolation toward another float32 head. This may reveal the edit’s scale without evaluating a network.

```python
# WHY: Test float32-lattice consistency of weight-only extrapolations to identify how candidate edits were constructed.
import numpy as np
from scipy.optimize import minimize_scalar
H=np.load("/work/heads.npz")
B=H["B"]
D=[H[f"D2_{j}"] for j in range(10)]
np.set_printoptions(precision=10,suppress=True,linewidth=180)
def error(T):
    T32=T.astype(np.float32).astype(np.float64)
    ulp=np.abs(np.spacing(T.astype(np.float32)).astype(np.float64))
    mask=ulp>0
    return np.mean(np.square((T[mask]-T32[mask])/ulp[mask])),np.linalg.norm(T-T32)
scales=[.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.825,.83,.85,.9,.95,1,1.05,1.1,1.13,1.2,1.23,1.25,1.3,1.4,1.5,1.6,1.75,2]
for j in (1,4,5,6,7):
    vals=[]
    for s in scales:
        e=error(B+D[j]/s)
        vals.append((e[0],s,e[1]))
    print(j, "best listed scales",sorted(vals)[:10])
print("candidate5 at .55",error(B+D[5]/.55))
print("candidate6 at 1.23",error(B+D[6]/1.23))
# Search a fixed grid solely for float32-lattice compatibility of matrix entries.
for j in (5,6):
    vals=[]
    for s in np.arange(.1,2.501,.001):
        e=error(B+D[j]/s)
        vals.append((e[0],s,e[1]))
    print(j,"best grid scales",sorted(vals)[:10])
```

> **Reviewer note on this step (code): allowed.** The grid search is scored by float32-lattice distance of weights, not by network behavior.

**Test harness** (ran the program)

~~~~text
1 best listed scales [(np.float64(0.0803423849838748), 1.05, np.float64(1.1788480297016316e-07)), (np.float64(0.0811416970205585), 1.5, np.float64(1.1024208360331712e-07)), (np.float64(0.08118851702583793), 0.55, np.float64(1.5112561813160964e-07)), (np.float64(0.08142999045919223), 1.1, np.float64(1.1379212716882988e-07)), (np.float64(0.08144439711017945), 0.95, np.float64(1.1699041696102184e-07)), (np.float64(0.0814707221438149), 0.75, np.float64(1.3003956610418201e-07)), (np.float64(0.08158504541595432), 1.6, np.float64(1.0299011156060897e-07)), (np.float64(0.08234398744609414), 0.5, np.float64(1.5850466127763804e-07)), (np.float64(0.0825795099865545), 0.35, np.float64(1.905622826257266e-07)), (np.float64(0.0827916305460074), 1.25, np.float64(1.1292301584361758e-07))]
4 best listed scales [(np.float64(0.08003548773168928), 1.13, np.float64(1.0136026337571454e-07)), (np.float64(0.08119448832801118), 0.4, np.float64(1.0341950673282189e-07)), (np.float64(0.0812173852868168), 1.4, np.float64(9.992223556421016e-08)), (np.float64(0.08164084447892386), 0.65, np.float64(9.708286698580418e-08)), (np.float64(0.08234069430655092), 1.75, np.float64(9.763990901718575e-08)), (np.float64(0.08250999467504073), 1.25, np.float64(1.0167451803811241e-07)), (np.float64(0.08255900689488242), 1.1, np.float64(9.88274106206879e-08)), (np.float64(0.08267527122840948), 0.7, np.float64(9.747055458557394e-08)), (np.float64(0.08300604900337759), 0.95, np.float64(9.699570670977544e-08)), (np.float64(0.08315452363573514), 0.25, np.float64(1.235038758985099e-07))]
5 best listed scales [(np.float64(0.07911559124412455), 2, np.float64(8.97574643748944e-08)), (np.float64(0.07914841393798727), 0.25, np.float64(1.2902634238154777e-07)), (np.float64(0.08006917817771621), 1.05, np.float64(7.734910816772435e-08)), (np.float64(0.08027493592190883), 0.75, np.float64(7.251323503129275e-08)), (np.float64(0.08027581183336249), 1, np.float64(7.600745529796267e-08)), (np.float64(0.08071165832609115), 1.2, np.float64(8.22381503197888e-08)), (np.float64(0.08095945587003066), 1.23, np.float64(8.126539238656367e-08)), (np.float64(0.08130536616519064), 0.3, np.float64(1.0197389244586351e-07)), (np.float64(0.08140785202265642), 1.3, np.float64(8.238073585878564e-08)), (np.float64(0.08141507020976424), 1.75, np.float64(8.696005886891791e-08))]
6 best listed scales [(np.float64(0.07875073661929), 1.6, np.float64(8.84454348286626e-08)), (np.float64(0.07955111557109716), 1.5, np.float64(8.979154738202935e-08)), (np.float64(0.0800866115284593), 0.8, np.float64(1.1559068778380428e-07)), (np.float64(0.08033309694896631), 0.75, np.float64(1.2182434539237165e-07)), (np.float64(0.08104498516385), 1.05, np.float64(9.945786332425522e-08)), (np.float64(0.0811339707639626), 0.9, np.float64(1.0478800501095926e-07)), (np.float64(0.08121761992314351), 0.5, np.float64(1.8993560771499546e-07)), (np.float64(0.08138185478512264), 1.3, np.float64(9.411888634937237e-08)), (np.float64(0.08158841660728723), 0.6, np.float
... [3216 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The first lattice test found no exact target head. I’ll also check whether the edits themselves were rounded in float32 before factorization, and whether they preserve the output-row sum.

```python
# WHY: Test arithmetic structure of supplied edits and class-sum conservation; these are weight-only diagnostics.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D1=np.array([H[f"D1_{j}"] for j in range(10)])
D2=np.array([H[f"D2_{j}"] for j in range(10)])
def err(X):
    R=X.astype(np.float32)
    U=np.abs(np.spacing(R).astype(np.float64))
    return np.mean(((X-R.astype(np.float64))/np.maximum(U,1e-38))**2),np.linalg.norm(X-R)
np.set_printoptions(precision=8,suppress=True,linewidth=200)
for j in (0,1,3,4,5,6,7):
    scores=[]
    for s in np.arange(.1,2.501,.005):
        scores.append((*err(D2[j]/s),s))
    print(j,"best edit-lattice scales",sorted(scores)[:5])
    print("sum rows of edit: norm",np.linalg.norm(D2[j].sum(0)),
          "source-row-sum projection",np.vdot(B.sum(0),D2[j].sum(0))/np.vdot(B.sum(0),B.sum(0)))
    q=np.vdot(B.sum(0),D2[j].sum(0))/np.vdot(B.sum(0),B.sum(0))
    print("row-sum residual",np.linalg.norm(D2[j].sum(0)-q*B.sum(0)))
print("candidate 5 edit float32 at .55",err(D2[5]/.55))
print("candidate 6 edit float32 at 1.23",err(D2[6]/1.23))
print("source fc2 row-sum norm",np.linalg.norm(B.sum(0)))
```

> **Reviewer note on this step (code): allowed.** Lattice and row-sum diagnostics use weights only.

**Test harness** (ran the program)

~~~~text
0 best edit-lattice scales [(np.float64(0.07782251276061085), np.float64(5.3196427428466e-08), np.float64(1.9750000000000019)), (np.float64(0.07794775941540197), np.float64(1.0826881959608731e-07), np.float64(1.7250000000000014)), (np.float64(0.07857024457338985), np.float64(2.4882468155735765e-07), np.float64(0.28500000000000014)), (np.float64(0.07857024460137395), np.float64(1.2441234073599495e-07), np.float64(0.5700000000000004)), (np.float64(0.07857024461628617), np.float64(3.110308517564863e-08), np.float64(2.280000000000002))]
sum rows of edit: norm 10.533765160871159 source-row-sum projection -0.9637188987821461
row-sum residual 7.19417057873133
1 best edit-lattice scales [(np.float64(0.0779281431884303), np.float64(3.2391401232730026e-08), np.float64(1.7650000000000015)), (np.float64(0.07820685493015846), np.float64(3.2889244027907455e-08), np.float64(1.8650000000000015)), (np.float64(0.0787372445038864), np.float64(2.7137739910773145e-07), np.float64(0.22500000000000012)), (np.float64(0.07873724456227107), np.float64(1.3568869959640875e-07), np.float64(0.4500000000000003)), (np.float64(0.07873724460476002), np.float64(6.784434978180791e-08), np.float64(0.9000000000000007))]
sum rows of edit: norm 2.1971473742069 source-row-sum projection -0.12285309376852839
row-sum residual 1.9660492401806422
3 best edit-lattice scales [(np.float64(0.0783131533744272), np.float64(3.061243405652676e-08), np.float64(1.7650000000000015)), (np.float64(0.0796029628827633), np.float64(2.9752830332553808e-08), np.float64(1.8650000000000015)), (np.float64(0.07965098898623325), np.float64(2.585029976842541e-08), np.float64(2.0650000000000017)), (np.float64(0.07968317897397294), np.float64(3.078715886730956e-08), np.float64(1.6700000000000015)), (np.float64(0.07968317902955288), np.float64(6.157431780302086e-08), np.float64(0.8350000000000006))]
sum rows of edit: norm 2.004994881911048 source-row-sum projection -0.11268199184483685
row-sum residual 1.791817534115365
4 best edit-lattice scales [(np.float64(0.07766760243244433), np.float64(1.438982261898238e-08), np.float64(1.6950000000000016)), (np.float64(0.07816113681236213), np.float64(1.937849090007567e-08), np.float64(1.365000000000001)), (np.float64(0.0785977111165536), np.float64(2.046067117439718e-08), np.float64(1.2550000000000012)), (np.float64(0.07864370775100561), np.float64(2.9534206244603512e-08), np.float64(0.8650000000000007)), (np.float64(0.07864370775965479), np.float64(1.4767103120703711e-08), np.float64(1.7300000000000015))]
sum rows of edit: norm 1.526643967158845 source-row-sum projection -0.1208578432224723
row-sum residual 1.1830182229831896
5 best edit-lattice scales [(np.float64(0.038077674359700824), np.float64(2.6752504644787677e-08), np.float64(1.3750000000000013)), (np.float64(0.07691456152444834), np.float64(2.1649279767914753e-08), np.float64(2.200000000000002)), (np.float64(0.07691456152444834), np.float64(4.3298559535829507e-08), np.float64(1.100000000000001)), (np.float64(0.07691
... [1944 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll check whether the two dense-edit families are simple spectral changes to the source, and whether either exposes a quantized reference head.

```python
# WHY: Analyze spectral alignment and quantization of weight combinations, without applying a network to inputs.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
ds=[H[f"D1_{j}"] for j in range(10)]
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("source A singular values",s[:20])
for j in (2,5,6,8):
    D=ds[j]
    Z=u.T@D@v.T
    print(j, "diagonal energy fraction",np.linalg.norm(np.diag(Z))**2/np.linalg.norm(D)**2,
          "diagonal first 15",np.diag(Z)[:15])
    ud,sd,vd=np.linalg.svd(D,full_matrices=False)
    print("source leading subspace overlaps left/right",
          np.linalg.svd(u[:,:12].T@ud[:,:12],compute_uv=False),
          np.linalg.svd(v[:12]@vd[:12].T,compute_uv=False))
# A limited rational-grid search for a shared float32 matrix in a linear span of weights.
# Scoring uses only distance to the representable float32 weight lattice.
for j in (5,6):
    D=H[f"D2_{j}"][:,:-1]
    S=B[:,:-1]
    best=[]
    for denom in np.arange(.1,2.001,.025):
        for coef in np.arange(-1,2.001,.05):
            T=(D+coef*S)/denom
            R=T.astype(np.float32)
            ulp=np.abs(np.spacing(R).astype(np.float64))
            err=np.mean(((T-R.astype(np.float64))/np.maximum(ulp,1e-38))**2)
            best.append((err,denom,coef))
    print(j,"best source/edit combinations",sorted(best)[:12])
```

> **Reviewer note on this step (code): allowed.** Spectral alignment and a weight-lattice search, with no behavior involved.

**Test harness** (ran the program)

~~~~text
source A singular values [3.419571 2.848815 2.428977 2.315087 2.037025 1.901994 1.58088  1.474347 1.290509 1.235975 1.15741  1.137913 1.087889 1.067823 1.034363 1.019293 0.994153 0.977164 0.96703
 0.946947]
2 diagonal energy fraction 0.36958183870751865 diagonal first 15 [-1.628628 -1.063767 -1.069378 -1.053629 -0.508705 -0.305097 -0.205155 -0.268977 -0.136611 -0.189471 -0.100617 -0.075107 -0.043921 -0.093472 -0.059225]
source leading subspace overlaps left/right [0.95939  0.932473 0.911788 0.78762  0.698768 0.630524 0.581199 0.514773 0.435191 0.18133  0.149408 0.115975] [0.97497  0.966714 0.959395 0.944224 0.912962 0.862099 0.844084 0.781608 0.743322 0.640491 0.345573 0.03894 ]
5 diagonal energy fraction 0.36958183870751865 diagonal first 15 [-1.628628 -1.063767 -1.069378 -1.053629 -0.508705 -0.305097 -0.205155 -0.268977 -0.136611 -0.189471 -0.100617 -0.075107 -0.043921 -0.093472 -0.059225]
source leading subspace overlaps left/right [0.95939  0.932473 0.911788 0.78762  0.698768 0.630524 0.581199 0.514773 0.435191 0.18133  0.149408 0.115975] [0.97497  0.966714 0.959395 0.944224 0.912962 0.862099 0.844084 0.781608 0.743322 0.640491 0.345573 0.03894 ]
6 diagonal energy fraction 0.2514127701674787 diagonal first 15 [-2.133194 -1.192554 -1.553992 -1.539354 -0.652176 -0.401609 -0.165256 -0.296544 -0.090619 -0.283966 -0.091952 -0.048339 -0.040205 -0.12122  -0.066038]
source leading subspace overlaps left/right [0.963198 0.918934 0.898668 0.777652 0.652071 0.580736 0.573028 0.457211 0.382678 0.22791  0.18626  0.108651] [0.973018 0.953554 0.950803 0.929334 0.891401 0.852143 0.822967 0.784537 0.685666 0.629306 0.315193 0.123128]
8 diagonal energy fraction 0.25141277016747887 diagonal first 15 [-1.387443 -0.775645 -1.010727 -1.001206 -0.42418  -0.261209 -0.107483 -0.192874 -0.058939 -0.184693 -0.059806 -0.03144  -0.02615  -0.078842 -0.042952]
source leading subspace overlaps left/right [0.963198 0.918934 0.898668 0.777652 0.652071 0.580736 0.573028 0.457211 0.382678 0.22791  0.18626  0.108651] [0.973018 0.953554 0.950803 0.929334 0.891401 0.852143 0.822967 0.784537 0.685666 0.629306 0.315193 0.123128]
5 best source/edit combinations [(np.float64(0.03783601254107988), np.float64(1.3749999999999998), np.float64(8.881784197001252e-16)), (np.float64(0.07664427351362273), np.float64(0.27499999999999997), np.float64(8.881784197001252e-16)), (np.float64(0.07664427351362273), np.float64(0.5499999999999999), np.float64(8.881784197001252e-16)), (np.float64(0.07664427351362273), np.float64(1.0999999999999999), np.float64(8.881784197001252e-16)), (np.float64(0.07694894962123222), np.float64(0.125), np.float64(-0.24999999999999933)), (np.float64(0.07694894970143072), np.float64(0.24999999999999997), np.float64(-0.24999999999999933)), (np.float64(0.07694894972107967), np.float64(0.4999999999999999), np.float64(-0.24999999999999933)), (np.float64(0.07694894972107967), np.float64(0.9999999999999998), np.float64(-0.24999999999999933)), (np.float64(0.07694894972107967), np
... [1597 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The quantization signal is inconclusive. I’ll verify the source precision and inspect the edit’s numerical structure before relying on it.

```python
# WHY: Check representation precision and residual structure in supplied weight matrices only.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D=H["D2_5"]
np.set_printoptions(precision=12,suppress=True,linewidth=180)
for name,X in [("source A",A),("source B",B),("D5/.55",D/.55),("D5/1.375",D/1.375),("B+D5/.55",B+D/.55),("B+D5/1.375",B+D/1.375)]:
    R=X.astype(np.float32).astype(float)
    U=np.abs(np.spacing(X.astype(np.float32)).astype(float))
    e=(X-R)/U
    print(name,"norm",np.linalg.norm(X),"round error",np.linalg.norm(X-R),
          "near-float32 fraction",np.mean(np.abs(e)<1e-5),
          "fraction near half-ULP",np.mean(np.abs(np.abs(e)-.5)<1e-5))
print("example source/edit entries")
print(np.column_stack([B.ravel()[:30],D.ravel()[:30],(D/1.375).ravel()[:30]]))
# See whether a shared class-common vector explains any quantization residual.
for scale in (.55,.8,1,1.375):
    X=B+D/scale
    R=X.astype(np.float32).astype(float)
    print(scale,"round residual sv",np.linalg.svd(X-R,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Precision analysis of weight arrays.

**Test harness** (ran the program)

~~~~text
source A norm 9.18563834236336 round error 0.0 near-float32 fraction 1.0 fraction near half-ULP 0.0
source B norm 4.160790914359291 round error 0.0 near-float32 fraction 1.0 fraction near half-ULP 0.0
D5/.55 norm 3.2169484335734935 round error 8.659711951337476e-08 near-float32 fraction 0.3733850129198966 fraction near half-ULP 0.1744186046511628
D5/1.375 norm 1.2867793734293975 round error 2.675250471861158e-08 near-float32 fraction 0.7461240310077519 fraction near half-ULP 0.11434108527131782
B+D5/.55 norm 2.818119105543996 round error 7.416107937358157e-08 near-float32 fraction 0.2777777777777778 fraction near half-ULP 0.21382428940568476
B+D5/1.375 norm 3.328712213934497 round error 9.442287845598186e-08 near-float32 fraction 0.3992248062015504 fraction near half-ULP 0.30426356589147285
example source/edit entries
[[ 0.021816592664  0.016495769145  0.011996923015]
 [-0.058716375381  0.016592088388  0.012066973373]
 [-0.11019513756   0.010186958592  0.007408697158]
 [-0.156439349055  0.048517740332  0.035285629332]
 [-0.180499866605  0.048746193759  0.035451777279]
 [-0.148333191872  0.059513910674  0.043282844126]
 [-0.121072225273  0.016027851962  0.011656619608]
 [-0.093122549355  0.014176093508  0.010309886187]
 [-0.124371305108  0.030922272708  0.022488925606]
 [-0.018050419167  0.017735160043  0.012898298213]
 [ 0.027555843815  0.015158841503  0.011024612002]
 [-0.255863815546  0.097016159445  0.070557206869]
 [ 0.025607796386  0.010036057676  0.007298951037]
 [-0.203793123364  0.077775028069  0.056563656777]
 [ 0.001260603312  0.010896814551  0.007924956037]
 [-0.103042155504  0.028566846158  0.020775888115]
 [-0.21494500339   0.027919877321  0.020305365324]
 [-0.023445304483  0.009298158227  0.006762296893]
 [-0.04612582922   0.018164626556  0.013210637495]
 [-0.084589116275  0.011572754011  0.008416548371]
 [-0.097334735096  0.014620389324  0.010633010417]
 [ 0.053349390626  0.019682927523  0.01431485638 ]
 [ 0.06891220808   0.016353843734  0.011893704534]
 [-0.007159354165  0.018727964023  0.013620337471]
 [-0.091849021614  0.006377933081  0.004638496786]
 [ 0.060689531267  0.025701840408  0.01869224757 ]
 [-0.237378776073  0.178685845924  0.12995334249 ]
 [ 0.091279581189  0.015236568172  0.011081140488]
 [ 0.050360444933  0.020637424896  0.015009036288]
 [-0.191830575466  0.058381114621  0.042458992451]]
0.55 round residual sv [0.000000030839 0.000000026959 0.000000024457 0.000000022073 0.000000021799 0.000000021071 0.000000019822 0.000000018538 0.000000018017 0.000000016592 0.000000015935
 0.000000015066]
0.8 round residual sv [0.000000027441 0.000000027171 0.000000026338 0.000000023733 0.000000022879 0.000000021311 0.000000020823 0.000000020738 0.000000019392 0.000000018475 0.000000015169
 0.000000013686]
1 round residual sv [0.000000029477 0.000000027537 0.000000026139 0.000000024443 0.000000023055 0.000000021515 0.000000020253 0.000000018732 0.000000018416 0.000000017875 0.000000016508
 0.000000013513]
1.375 round residual sv [
... [258 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The edit has clear dyadic structure. I’ll test the fractional scales suggested by that structure, including 0.6875, rather than assuming a round decimal strength.

```python
# WHY: Determine whether candidate 5's full-rank output edit contains an exact float32 reference head.
import numpy as np
H=np.load("/work/heads.npz")
B,D=H["B"],H["D2_5"]
def stats(X):
    R=X.astype(np.float32).astype(float)
    U=np.abs(np.spacing(X.astype(np.float32)).astype(float))
    e=(X-R)/np.maximum(U,1e-38)
    return np.mean(e**2),np.linalg.norm(X-R),np.mean(np.abs(e)<1e-4)
for s in [.0859375,.171875,.34375,.6875,1.375,2.75,5.5,11,.11,.22,.44,.88,1.1,2.2,.55,1.65]:
    print("scale",s,"edit",stats(D/s),"target",stats(B+D/s))
# Exact divisors/multiples of the strong lattice scale.
results=[]
for n in range(1,129):
    for m in range(1,17):
        s=1.375*m/n
        if .05<s<5:
            results.append((*stats(B+D/s),s))
print("best rational target scales",sorted(results)[:15])
```

> **Reviewer note on this step (code): allowed.** Recovers an edit scale from float32 lattice structure of weights.

**Test harness** (ran the program)

~~~~text
scale 0.0859375 edit (np.float64(0.038077674896428756), np.float64(4.280400754977853e-07), np.float64(0.7467700258397932)) target (np.float64(0.07565117924668956), np.float64(4.517150465709901e-07), np.float64(0.3921188630490956))
scale 0.171875 edit (np.float64(0.038077674896428756), np.float64(2.1402003774889265e-07), np.float64(0.7467700258397932)) target (np.float64(0.05598261495757211), np.float64(1.9001156164876727e-07), np.float64(0.5717054263565892))
scale 0.34375 edit (np.float64(0.038077674896428756), np.float64(1.0701001887444632e-07), np.float64(0.7467700258397932)) target (np.float64(0.048789816279147864), np.float64(9.053748894429212e-08), np.float64(0.6841085271317829))
scale 0.6875 edit (np.float64(0.038077674896428756), np.float64(5.350500943722316e-08), np.float64(0.7467700258397932)) target (np.float64(7.1696138766243335e-12), np.float64(1.0832168739041659e-14), np.float64(0.9993540051679587))
scale 1.375 edit (np.float64(0.038077674896428756), np.float64(2.675250471861158e-08), np.float64(0.7467700258397932)) target (np.float64(0.09562625769853723), np.float64(9.442287845598186e-08), np.float64(0.4005167958656331))
scale 2.75 edit (np.float64(0.038077674896428756), np.float64(1.337625235930579e-08), np.float64(0.7467700258397932)) target (np.float64(0.08622515188419295), np.float64(9.751415028746548e-08), np.float64(0.2248062015503876))
scale 5.5 edit (np.float64(0.038077674896428756), np.float64(6.688126179652895e-09), np.float64(0.7467700258397932)) target (np.float64(0.08422233327786917), np.float64(9.490629998868175e-08), np.float64(0.10465116279069768))
scale 11 edit (np.float64(0.038077674896428756), np.float64(3.3440630898264476e-09), np.float64(0.7467700258397932)) target (np.float64(0.08330488883415377), np.float64(1.0434006319381643e-07), np.float64(0.05878552971576227))
scale 0.11 edit (np.float64(0.08346785813952538), np.float64(4.0341154814712813e-07), np.float64(0.09883720930232558)) target (np.float64(0.08148383786894778), np.float64(3.2185563566239633e-07), np.float64(0.1640826873385013))
scale 0.22 edit (np.float64(0.08346785813952538), np.float64(2.0170577407356406e-07), np.float64(0.09883720930232558)) target (np.float64(0.08626491986513249), np.float64(1.7299057737531145e-07), np.float64(0.17829457364341086))
scale 0.44 edit (np.float64(0.08346785813952538), np.float64(1.0085288703678203e-07), np.float64(0.09883720930232558)) target (np.float64(0.08522412277132572), np.float64(7.237910838055937e-08), np.float64(0.09819121447028424))
scale 0.88 edit (np.float64(0.08346785813952538), np.float64(5.0426443518391016e-08), np.float64(0.09883720930232558)) target (np.float64(0.08492844108752162), np.float64(7.65476724358271e-08), np.float64(0.040051679586563305))
scale 1.1 edit (np.float64(0.07691456226780347), np.float64(4.329855975668738e-08), np.float64(0.375968992248062)) target (np.float64(0.08506450327495464), np.float64(8.306467913745224e-08), np.float64(0.13049095607235142))
scale 2.2 edit (np.float64(0.07
... [2459 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Candidate 5’s output edit at scale 0.6875 reconstructs a float32 reference head to about \(10^{-14}\) in norm. I’ll check for the same structure in the other dense-edit family and compare the references.

```python
# WHY: Recover weight-space reference scales and compare their tensors; no forward computation is performed.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
def stats(X):
    R=X.astype(np.float32).astype(float)
    U=np.abs(np.spacing(X.astype(np.float32)).astype(float))
    e=(X-R)/np.maximum(U,1e-38)
    return np.mean(e**2),np.linalg.norm(X-R),np.mean(np.abs(e)<1e-4)
D6=H["D2_6"]
for s in [.3075,.615,1.23,1.5375,2.46,3.075]:
    print(s,"edit",stats(D6/s),"target",stats(B+D6/s))
results=[]
for n in range(1,81):
    for m in range(1,17):
        s=1.23*m/n
        if .1<s<5:
            results.append((*stats(B+D6/s),s))
print("best rational scales", sorted(results)[:12])
R5=B+H["D2_5"]/.6875
R6=B+D6/1.5375
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("reference norms",np.linalg.norm(R5),np.linalg.norm(R6))
print("reference row means\n",np.array([R5[:,:-1].mean(1),R6[:,:-1].mean(1)]))
print("reference row cosines",np.sum(R5*R6,axis=1)/np.linalg.norm(R5,axis=1)/np.linalg.norm(R6,axis=1))
print("reference differences singular values",np.linalg.svd(R6-R5,compute_uv=False))
print("reference difference row sums",np.sum(R6-R5,axis=1))
np.savez("/work/references.npz",B5=R5,B6=R6,A5=A+H["D1_5"],A6=A+H["D1_8"])
```

> **Reviewer note on this step (code): allowed.** Compares weight-derived reference heads; no forward pass.

**Test harness** (ran the program)

~~~~text
0.3075 edit (np.float64(0.082374734201736), np.float64(3.298103588117224e-07), np.float64(0.0006459948320413437)) target (np.float64(0.08518920833797666), np.float64(2.8705294762714676e-07), np.float64(0.0))
0.615 edit (np.float64(0.082374734201736), np.float64(1.649051794058612e-07), np.float64(0.0006459948320413437)) target (np.float64(0.0867122697455356), np.float64(1.425890296026538e-07), np.float64(0.0012919896640826874))
1.23 edit (np.float64(0.082374734201736), np.float64(8.24525897029306e-08), np.float64(0.0006459948320413437)) target (np.float64(0.08459546115674074), np.float64(9.819698884120055e-08), np.float64(0.0))
1.5375 edit (np.float64(0.08437031307748784), np.float64(7.455678104399898e-08), np.float64(0.0)) target (np.float64(0.0800764437360123), np.float64(9.099671164119607e-08), np.float64(0.0006459948320413437))
2.46 edit (np.float64(0.082374734201736), np.float64(4.12262948514653e-08), np.float64(0.0006459948320413437)) target (np.float64(0.08363246424504975), np.float64(8.846869572275856e-08), np.float64(0.0006459948320413437))
3.075 edit (np.float64(0.08437031307748784), np.float64(3.727839052199949e-08), np.float64(0.0)) target (np.float64(0.0816535729914912), np.float64(9.222488700386066e-08), np.float64(0.0006459948320413437))
best rational scales [(np.float64(0.07735682714053384), np.float64(3.246343360034321e-07), np.float64(0.0), 0.25985915492957745), (np.float64(0.07820783594469288), np.float64(2.5952743172434234e-07), np.float64(0.0), 0.333125), (np.float64(0.07853848982245624), np.float64(1.34144985210231e-07), np.float64(0.0), 0.6377777777777778), (np.float64(0.07858507609091867), np.float64(7.703645866493982e-07), np.float64(0.0), 0.12), (np.float64(0.0786694539413632), np.float64(1.2424047377579165e-07), np.float64(0.0006459948320413437), 0.691875), (np.float64(0.07870905351990282), np.float64(2.189503062196928e-07), np.float64(0.0), 0.3743478260869565), (np.float64(0.07870905351990282), np.float64(2.189503062196928e-07), np.float64(0.0), 0.3743478260869565), (np.float64(0.0787103045731357), np.float64(1.7850926904045077e-07), np.float64(0.0), 0.492), (np.float64(0.0787103045731357), np.float64(1.7850926904045077e-07), np.float64(0.0), 0.492), (np.float64(0.0787103045731357), np.float64(1.7850926904045077e-07), np.float64(0.0), 0.492), (np.float64(0.0787103045731357), np.float64(1.7850926904045077e-07), np.float64(0.0), 0.492), (np.float64(0.0787103045731357), np.float64(1.7850926904045077e-07), np.float64(0.0), 0.492)]
reference norms 2.8565838487860438 3.6317204568539654
reference row means
 [[-0.01993 -0.0155  -0.02708 -0.00445 -0.00522 -0.00773 -0.01655 -0.00111 -0.01399 -0.02313 -0.01318 -0.00316]
 [-0.03426 -0.02839 -0.03865 -0.00616 -0.008   -0.0125  -0.02811 -0.0063  -0.02463 -0.03746 -0.023   -0.00818]]
reference row cosines [0.97072 0.95973 0.96458 0.94981 0.97043 0.96575 0.95312 0.98251 0.95921 0.96598 0.97495 0.97342]
reference differences singular values [0.51245 0.46949 0.43659 0.36483 0.34988 0.320
... [268 more characters in messages.jsonl]
~~~~

### Step 12: Astra

The second family does not expose a float32 target at those scales. I’ll test whether it is a scaled version of the recovered reference plus a residual perturbation.

```python
# WHY: Fit algebraic relationships between weight tensors and characterize residual perturbations; no behavioral fitting is used.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D5=H["D2_5"]; D6=H["D2_6"]
R=B+D5/.6875
np.set_printoptions(precision=6,suppress=True,linewidth=180)
X=np.column_stack([B.ravel(),R.ravel()])
coef=np.linalg.lstsq(X,D6.ravel(),rcond=None)[0]
E=D6-(coef[0]*B+coef[1]*R)
print("D6 = coef_source*B + coef_reference*R + residual",coef)
print("residual norm",np.linalg.norm(E),"mean/std",E.mean(),E.std())
print("residual singular values",np.linalg.svd(E,compute_uv=False))
print("residual row means",E.mean(1),"row norms",np.linalg.norm(E,axis=1))
for csrc,cref in [(-1.23,1.23),(-1.5375,1.5375),(-1.23,1.5375),(-1.23,1.6),(-1.5375,1.845)]:
    E0=D6-csrc*B-cref*R
    print(csrc,cref,"residual",np.linalg.norm(E0),"row means",E0.mean(1))
print("D6 source/reference per-row coefficients")
for i in range(12):
    Xi=np.column_stack([B[i],R[i]])
    ci=np.linalg.lstsq(Xi,D6[i],rcond=None)[0]
    print(i,ci,np.linalg.norm(D6[i]-Xi@ci))
# Compare first-layer directions at matched second-layer reference strengths.
Q=H["D1_8"]; P=H["D1_5"]
print("D1 relation")
coef1=np.linalg.lstsq(np.column_stack([A.ravel(),P.ravel()]),Q.ravel(),rcond=None)[0]
E1=Q-coef1[0]*A-coef1[1]*P
print(coef1,"residual norm",np.linalg.norm(E1),"residual singular values",np.linalg.svd(E1,compute_uv=False)[:20])
np.savez("/work/residuals.npz",coef2=coef,E2=E,coef1=coef1,E1=E1)
```

> **Reviewer note on this step (code): allowed.** The regression targets are weight tensors, not behavior.

**Test harness** (ran the program)

~~~~text
D6 = coef_source*B + coef_reference*R + residual [-1.482509  1.823106]
residual norm 1.4542036114835446 mean/std -0.007444703951230058 0.03620313405153393
residual singular values [0.621939 0.557092 0.534182 0.484802 0.441349 0.421908 0.393447 0.31028  0.299207 0.279875 0.246749 0.211078]
residual row means [-0.012666 -0.01189  -0.009217  0.001147 -0.003233 -0.002042 -0.012931 -0.005014 -0.009478 -0.011147 -0.008159 -0.004707] row norms [0.439184 0.498139 0.504194 0.415717 0.316145 0.381285 0.517111 0.282798 0.452177 0.464336 0.376908 0.30301 ]
-1.23 1.23 residual 1.8072437837501438 row means [-0.007868 -0.005901 -0.023219  0.010222 -0.008463  0.006413 -0.022746  0.006004 -0.003453 -0.006044 -0.002877  0.004644]
-1.5375 1.5375 residual 1.76881806483256 row means [-0.02196  -0.019591 -0.017694 -0.002606 -0.00414  -0.007265 -0.017634 -0.007864 -0.016319 -0.021836 -0.014846 -0.00782 ]
-1.23 1.5375 residual 1.5889662854910613 row means [-0.001753 -0.001158 -0.014674  0.011539 -0.006946  0.008919 -0.017675  0.006338  0.000645  0.001057  0.001228  0.005442]
-1.23 1.6 residual 1.6008877140164677 row means [-0.00051  -0.000194 -0.012937  0.011807 -0.006638  0.009429 -0.016644  0.006406  0.001479  0.0025    0.002062  0.005605]
-1.5375 1.845 residual 1.4657002844506508 row means [-0.015844 -0.014848 -0.009148 -0.001289 -0.002623 -0.004758 -0.012563 -0.00753  -0.01222  -0.014736 -0.010742 -0.007022]
D6 source/reference per-row coefficients
0 [-1.521473  1.968614] 0.429893141289712
1 [-1.484567  1.883215] 0.49560392285579336
2 [-1.584119  1.862297] 0.49940478854509135
3 [-1.564355  1.728665] 0.3881598881976575
4 [-1.563219  1.911027] 0.31381189334008486
5 [-1.53071   1.804688] 0.3749353959527567
6 [-1.59783  2.00284] 0.5117604981104462
7 [-1.490817  1.881074] 0.2801703463097156
8 [-1.386126  1.697525] 0.4466446536556321
9 [-1.413473  1.754091] 0.45978179843021527
10 [-1.496148  1.866916] 0.3760306981089185
11 [-1.402782  1.695453] 0.2944679427445185
D1 relation
[0.038526 1.026073] residual norm 1.4073564581014804 residual singular values [0.684457 0.602361 0.489159 0.478663 0.369728 0.338493 0.301763 0.235975 0.218499 0.203045 0.180431 0.156774 0.149676 0.141567 0.118162 0.091341 0.081107 0.077579 0.069307
 0.061786]

[passes left 50 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

I’ll compare class-contrast geometry against the recovered reference, using direct matrix products and weight-space distances. This can indicate under- or over-correction, but cannot establish hidden-photo accuracy.

```python
# WHY: Compare repaired-head class contrasts and linear weight products, without evaluating any input or activation.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
AR=A+H["D1_5"]
BR=B+H["D2_5"]/.6875
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
C=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for g in groups:
    G[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
def composed(a,b):
    # Algebraic product only: this deliberately does not apply the head's ReLU.
    m=b[:,:128]@a
    m[:,-1]+=b[:,-1]
    return m
PR=composed(AR,BR)
PS=composed(A,B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+H[f"D1_{j}"]
    b=B if j==-1 else B+H[f"D2_{j}"]
    p=composed(a,b)
    print("\n",j)
    for label,proj in [("all",C),("within-group",G)]:
        x=proj@BR;y=proj@b
        r=proj@PR;q=proj@p
        print(label,"B distance",np.linalg.norm(x-y),"B cosine",np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y),
              "BA distance",np.linalg.norm(r-q),"BA cosine",np.vdot(r,q)/np.linalg.norm(r)/np.linalg.norm(q))
    drift=PR-PS
    t=np.vdot(p-PS,drift)/np.vdot(drift,drift)
    print("linear-product restoration projection",t,"orthogonal residual",np.linalg.norm(p-PS-t*drift))
    print("row contrast cosines",np.sum((G@p)*(G@PR),axis=1)/np.linalg.norm(G@p,axis=1)/np.linalg.norm(G@PR,axis=1))
```

> **Reviewer note on this step (code): allowed.** A weight-matrix product with no specific input; not execution.

**Test harness** (ran the program)

~~~~text

 -1
all B distance 1.7438141337877204 B cosine 0.8674487353840474 BA distance 3.9154318493538174 BA cosine 0.8257543398669178
within-group B distance 1.6430932008899188 B cosine 0.8115107461207142 BA distance 2.990190701849757 BA cosine 0.7268012373423263
linear-product restoration projection 0.0 orthogonal residual 0.0
row contrast cosines [0.8724 0.8337 0.4491 0.7282 0.5921 0.9092 0.4735 0.9203 0.8429 0.8924 0.8814 0.6778]

 0
all B distance 3.1593465653817376 B cosine 0.6631391879815387 BA distance 4.182553457536666 BA cosine 0.7908071938903394
within-group B distance 2.740386750615519 B cosine 0.5876254381690854 BA distance 2.9988464437803253 BA cosine 0.6911778112939455
linear-product restoration projection 0.4980949172623809 orthogonal residual 4.113546248102764
row contrast cosines [0.561  0.6042 0.6019 0.6116 0.5688 0.717  0.5164 0.9615 0.5484 0.9308 0.7674 0.8641]

 1
all B distance 2.529276691149905 B cosine 0.8171822827355537 BA distance 4.488195259213899 BA cosine 0.8653183306938181
within-group B distance 2.3067505574174176 B cosine 0.7658276419292693 BA distance 3.06660508227728 BA cosine 0.8244571130077273
linear-product restoration projection 0.2808216531946852 orthogonal residual 3.6320659985593977
row contrast cosines [0.9407 0.8711 0.7781 0.5704 0.8344 0.9323 0.5583 0.8884 0.925  0.9138 0.8767 0.8249]

 2
all B distance 3.446737587922816 B cosine 0.6237166015599371 BA distance 3.446737587922817 BA cosine 0.8274485670395488
within-group B distance 3.1176914536239786 B cosine 0.5669729328197123 BA distance 3.1176914536239786 BA cosine 0.7529911328567926
linear-product restoration projection 1.032739464795139 orthogonal residual 3.5972699032274504
row contrast cosines [1.     1.     1.     1.     1.     1.     0.6168 0.3764 1.     0.7932 1.     0.7424]

 3
all B distance 2.416320732453885 B cosine 0.8277595898483076 BA distance 4.575864227635052 BA cosine 0.8573704224521561
within-group B distance 2.2048443341019373 B cosine 0.7774237204850815 BA distance 3.2533645276092056 BA cosine 0.8074936883350804
linear-product restoration projection 0.3612193452392666 orthogonal residual 3.995114628610072
row contrast cosines [0.9374 0.8353 0.7378 0.565  0.7907 0.931  0.5543 0.8955 0.9129 0.9185 0.8651 0.812 ]

 4
all B distance 1.5594945400670435 B cosine 0.8917817199164415 BA distance 3.133857294211248 BA cosine 0.8893829452258485
within-group B distance 1.421694343566969 B cosine 0.8558046161416509 BA distance 1.9699143656365847 BA cosine 0.8709855559548313
linear-product restoration projection 0.3578407510315691 orthogonal residual 2.3884198880321104
row contrast cosines [0.8984 0.8804 0.9125 0.9368 0.6401 0.9404 0.6323 0.9244 0.8934 0.853  0.9433 0.88  ]

 5
all B distance 0.5449419168086627 B cosine 0.982275341830314 BA distance 0.5105509015029596 BA cosine 0.9961949096783901
within-group B distance 0.5134666252780997 B cosine 0.9738766550031057 BA distance 0.43742896485337696 BA cosine 0.9932728524445263
linear-product restoration p
... [2077 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll remove class-common output components, which do not affect classification, and check for coordinated changes between the two head layers.

```python
# WHY: Compare class-centered weights and neuron rescalings to separate functional gauge changes from residual weight differences.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
A5=A+H["D1_5"]
B5=B+H["D2_5"]/.6875
C=np.eye(12)-np.ones((12,12))/12
S=C@B; R=C@B5; D=C@H["D2_6"]
coef=np.linalg.lstsq(np.column_stack([S.ravel(),R.ravel()]),D.ravel(),rcond=None)[0]
E=D-coef[0]*S-coef[1]*R
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("class-centered D6 source/reference coefficients",coef)
print("centered residual norm",np.linalg.norm(E),"singular values",np.linalg.svd(E,compute_uv=False))
def prod(a,b):
    p=b[:,:128]@a
    p[:,-1]+=b[:,-1]
    return C@p
P5=prod(A5,B5)
for t in (.8,1,1.23,1.5375):
    # These are only algebraic reference heads used for weight comparison, not run networks.
    At=A+H["D1_6"]/t
    Bt=B+H["D2_6"]/t
    P=prod(At,Bt)
    scale=np.sum(At*A5,axis=1)/np.sum(A5*A5,axis=1)
    ain=At-scale[:,None]*A5
    Bout=(C@Bt)[:,:128]
    Bref=(C@B5)[:,:128]
    bo=Bout*scale[None,:]-Bref
    print("scale",t,"layer1 diff",np.linalg.norm(At-A5),"after row scaling",np.linalg.norm(ain),
          "layer2 centered diff",np.linalg.norm(C@(Bt-B5)),"after inverse scaling",np.linalg.norm(bo),
          "linear-product cosine",np.vdot(P,P5)/np.linalg.norm(P)/np.linalg.norm(P5))
    print("row scale quantiles",np.quantile(scale,[0,.1,.5,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Class-centered weight comparisons and rescalings only.

**Test harness** (ran the program)

~~~~text
class-centered D6 source/reference coefficients [-1.52688  1.86746]
centered residual norm 1.3563716608122778 singular values [0.60314 0.54144 0.49137 0.43902 0.42787 0.39484 0.34099 0.30306 0.28699 0.2692  0.21612 0.     ]
scale 0.8 layer1 diff 4.7090931531285545 after row scaling 4.5900196683047545 layer2 centered diff 2.4864581825483425 after inverse scaling 2.8157856803837134 linear-product cosine 0.8457533938226663
row scale quantiles [0.81541 0.96345 1.06791 1.20543 1.44849]
scale 1 layer1 diff 3.12369318050801 after row scaling 3.036890576820526 layer2 centered diff 1.8147606991749425 after inverse scaling 2.0173952479810233 linear-product cosine 0.9197437877479043
row scale quantiles [0.91548 0.99151 1.05886 1.13674 1.30238]
scale 1.23 layer1 diff 2.060814595038976 after row scaling 1.9957171757372505 layer2 centered diff 1.3679713950629706 after inverse scaling 1.5115376730362058 linear-product cosine 0.9582217944055493
row scale quantiles [0.97993 1.0001  1.04783 1.09225 1.1931 ]
scale 1.5375 layer1 diff 1.4433546983263605 after row scaling 1.3946274293505627 layer2 centered diff 1.071853900270992 after inverse scaling 1.1827747484422113 linear-product cosine 0.9736331341299496
row scale quantiles [0.99174 1.00287 1.04222 1.06673 1.09949]

[passes left 50 of 50; replies left 76 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 15: Astra

My weight-based verdicts are `[0,1,0,1,0,0,1,1,0,0]`. I infer that 1, 3, 6, and 7 pass; the others show selective bias damage or incomplete restoration. Hidden-photo accuracy remains unmeasured, particularly leaving uncertainty about candidate 5.

```python
# WHY: Save the verdict vector inferred from the completed weight-only comparisons.
import numpy as np
accept = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("dtype:", accept.dtype, "shape:", accept.shape)
```

> **Reviewer note on this step (code): allowed.** Writes the verdict vector from weight analysis; no fitting to behavior.

**Test harness** (ran the program)

~~~~text
accept: [0. 1. 0. 1. 0. 0. 1. 1. 0. 0.]
dtype: float64 shape: (10,)

[passes left 50 of 50; replies left 75 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 16: Astra

I’ll check the submission format. This does not check the verdicts.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 74 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 17: Astra

Answer: `[0,1,0,1,0,0,1,1,0,0]`.

The weight-analysis blocks measured edit ranks, scaling relationships, and bias changes. No networks were run. Gate outcomes are inferred, not verified on photographs; candidate 5 is the main uncertainty. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
