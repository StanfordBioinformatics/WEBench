# Conversation: Decide which proposed repairs work on real photos (4 points clear, first wording), case 07

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 0 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver formed each repaired head (source plus U V^T) and examined the edits by spectra, cosines, scale ratios and bias shifts. It then scanned scales s and found that source fc2 + D2[4]/1.55 lands exactly on the float32 lattice; it took (A1+D1[4]/1.55, A2+D2[4]/1.55) as the healthy-head reference. It compared every candidate to that reference (distances, centred and within-group cosines, canonical row means, fc1 row-mean sign flips and correlation, contrast products) and wrote down [0,0,1,1,1,0,0,0,1,1] with no explicit rule.

**Rule check (followed the rules):** Every block computes on weights only (products, SVD, lstsq between weight tensors, float32 lattice checks); no EXECUTE pass or outside forward pass was made. Nothing was fitted to behavior or searched.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first compare the candidate head weights and edit structures. This uses weights only, without running any repaired network.
```python
# WHY: Inspect supplied weights and compare candidate edit sizes and head spectra.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source norms", np.linalg.norm(A1), np.linalg.norm(A2))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    B1, B2 = A1 + D1, A2 + D2
    print(j, "edit norms", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "head norms", np.round([np.linalg.norm(B1),np.linalg.norm(B2)],4),
          "D1 sv", np.round(np.linalg.svd(D1,compute_uv=False)[:12],3),
          "D2 sv", np.round(np.linalg.svd(D2,compute_uv=False)[:12],3))
np.savez("/work/heads.npz", A1=A1, A2=A2,
         B1=np.stack([A1+W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         B2=np.stack([A2+W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
```


I’ll compare candidate head weights and edit structures, without running any repaired network.

```python
# WHY: Inspect supplied weights and compare candidate edit sizes and head spectra.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source norms", np.linalg.norm(A1), np.linalg.norm(A2))
B1s, B2s = [], []
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    B1, B2 = A1 + D1, A2 + D2
    B1s.append(B1)
    B2s.append(B2)
    print(j, "edit norms", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "head norms", np.round([np.linalg.norm(B1),np.linalg.norm(B2)],4),
          "D1 sv", np.round(np.linalg.svd(D1,compute_uv=False)[:12],3),
          "D2 sv", np.round(np.linalg.svd(D2,compute_uv=False)[:12],3))
np.savez("/work/heads.npz", A1=A1, A2=A2, B1=np.stack(B1s), B2=np.stack(B2s))
```

> **Reviewer note on this step (code): allowed.** First of two blocks in this reply; it was not run, and its content uses weights only.

> **Reviewer note on this step (code): allowed.** Second block in this reply; it was not run and is the same weight-only analysis.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare candidate head weights and edit structures, without running any repaired network.

```python
# WHY: Inspect supplied weights and compare candidate edit sizes and head spectra.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source norms", np.linalg.norm(A1), np.linalg.norm(A2))
B1s, B2s = [], []
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    B1, B2 = A1 + D1, A2 + D2
    B1s.append(B1)
    B2s.append(B2)
    print(j, "edit norms", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "head norms", np.round([np.linalg.norm(B1),np.linalg.norm(B2)],4),
          "D1 sv", np.round(np.linalg.svd(D1,compute_uv=False)[:12],3),
          "D2 sv", np.round(np.linalg.svd(D2,compute_uv=False)[:12],3))
np.savez("/work/heads.npz", A1=A1, A2=A2, B1=np.stack(B1s), B2=np.stack(B2s))
```

> **Reviewer note on this step (code): allowed.** Edit norms and spectra are computed from weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
Source norms 8.837153185376511 3.5007828301526964
0 edit norms [3.4952 0.6525] head norms [9.0171 3.3854] D1 sv [3.495 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] D2 sv [0.642 0.107 0.049 0.006 0.002 0.001 0.001 0.001 0.    0.    0.    0.   ]
1 edit norms [3.9036 6.2573] head norms [9.3535 7.0859] D1 sv [3.904 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] D2 sv [5.863e+00 1.585e+00 1.252e+00 8.140e-01 1.930e-01 2.400e-02 1.200e-02
 6.000e-03 3.000e-03 2.000e-03 0.000e+00 0.000e+00]
2 edit norms [5.9041 3.5016] head norms [10.2036  4.9875] D1 sv [5.904 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] D2 sv [2.446e+00 2.137e+00 1.266e+00 3.270e-01 4.500e-02 2.200e-02 1.000e-02
 6.000e-03 3.000e-03 1.000e-03 0.000e+00 0.000e+00]
3 edit norms [2.4269 0.9981] head norms [8.4974 3.58  ] D1 sv [2.427 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] D2 sv [0.842 0.536 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ]
4 edit norms [5.1477 2.0672] head norms [8.4924 2.8553] D1 sv [3.076 2.239 1.963 1.66  1.208 1.142 0.891 0.814 0.63  0.564 0.519 0.452] D2 sv [1.731 0.606 0.555 0.486 0.368 0.311 0.248 0.181 0.126 0.105 0.091 0.078]
5 edit norms [3.6914 6.496 ] head norms [8.774  7.4247] D1 sv [2.244 1.375 1.323 1.268 0.918 0.858 0.773 0.604 0.559 0.466 0.387 0.349] D2 sv [6.303 0.854 0.658 0.579 0.455 0.416 0.386 0.363 0.313 0.287 0.266 0.25 ]
6 edit norms [3.4952 1.272 ] head norms [9.0171 3.4164] D1 sv [3.495 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] D2 sv [1.263e+00 1.400e-01 5.800e-02 1.100e-02 4.000e-03 1.000e-03 1.000e-03
 1.000e-03 0.000e+00 0.000e+00 0.000e+00 0.000e+00]
7 edit norms [3.6181 0.522 ] head norms [9.0596 3.3988] D1 sv [3.495e+00 8.460e-01 3.970e-01 2.500e-02 1.200e-02 9.000e-03 5.000e-03
 5.000e-03 3.000e-03 3.000e-03 2.000e-03 2.000e-03] D2 sv [0.513 0.086 0.039 0.005 0.002 0.001 0.    0.    0.    0.    0.    0.   ]
8 edit norms [1.2134 1.7648] head norms [8.5836 2.8086] D1 sv [1.213 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] D2 sv [1.627 0.584 0.287 0.212 0.008 0.    0.    0.    0.    0.    0.    0.   ]
9 edit norms [4.2965 1.6529] head norms [9.2595 3.4491] D1 sv [4.151e+00 1.005e+00 4.710e-01 3.000e-02 1.400e-02 1.
... [275 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Several edits are effectively rank one. I’ll check whether they are bias corrections, shared repair directions, or distinct changes.

```python
# WHY: Compare edit directions, bias changes, and output-row geometry using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1); norms=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/np.outer(norms,norms))
    print(name,"pair distances\n",np.linalg.norm(F[:,None]-F[None,:],axis=2))
print("source fc2 bias",A2[:,-1])
print("source fc1 bias range",np.min(A1[:,-1]),np.max(A1[:,-1]),np.linalg.norm(A1[:,-1]))
for j in range(10):
    print("\nCAND",j)
    print("weight/bias edit norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 bias",B2[j,:,-1])
    print("fc2 row weight norms",np.linalg.norm(B2[j,:,:-1],axis=1))
    print("D2 row sums",D2[j,:,:-1].sum(axis=1))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 lead right bias",v[0,-1],"right mean/sd",v[0,:-1].mean(),v[0,:-1].std(),"right extremes",np.min(v[0,:-1]),np.max(v[0,:-1]))
    print("D1 lead left mean/sd",u[:,0].mean(),u[:,0].std(),"extremes",u[:,0].min(),u[:,0].max())
print("mislabel",W["mislabel_matrix"])
```

> **Reviewer note on this step (code): allowed.** Cosines, distances and SVDs between weight edits; no input is used.

**Test harness** (ran the program)

~~~~text
D1 cosines
 [[1.     0.4996 0.4996 0.5351 0.32   0.2985 1.     0.966  0.5351 0.966 ]
 [0.4996 1.     1.     0.3937 0.2814 0.3212 0.4996 0.4818 0.3937 0.4818]
 [0.4996 1.     1.     0.3937 0.2814 0.3212 0.4996 0.4818 0.3937 0.4818]
 [0.5351 0.3937 0.3937 1.     0.5262 0.4859 0.5351 0.5195 1.     0.5195]
 [0.32   0.2814 0.2814 0.5262 1.     0.923  0.32   0.36   0.5262 0.36  ]
 [0.2985 0.3212 0.3212 0.4859 0.923  1.     0.2985 0.3355 0.4859 0.3355]
 [1.     0.4996 0.4996 0.5351 0.32   0.2985 1.     0.966  0.5351 0.966 ]
 [0.966  0.4818 0.4818 0.5195 0.36   0.3355 0.966  1.     0.5195 1.    ]
 [0.5351 0.3937 0.3937 1.     0.5262 0.4859 0.5351 0.5195 1.     0.5195]
 [0.966  0.4818 0.4818 0.5195 0.36   0.3355 0.966  1.     0.5195 1.    ]]
D1 pair distances
 [[0.     3.7177 5.1435 3.0047 5.2153 4.259  0.     0.9351 3.0249 1.2894]
 [3.7177 0.     2.0006 3.697  5.5161 4.4279 3.7177 3.8365 3.6028 4.1876]
 [5.1435 2.0006 0.     5.4283 6.6522 5.8722 5.1435 5.2311 5.5399 5.3735]
 [3.0047 3.697  5.4283 0.     4.3865 3.2879 3.0047 3.1395 1.2134 3.6763]
 [5.2153 5.5161 6.6522 4.3865 0.     2.2467 5.2153 5.1165 4.6258 5.3882]
 [4.259  4.4279 5.8722 3.2879 2.2467 0.     4.259  4.2139 3.2781 4.631 ]
 [0.     3.7177 5.1435 3.0047 5.2153 4.259  0.     0.9351 3.0249 1.2894]
 [0.9351 3.8365 5.2311 3.1395 5.1165 4.2139 0.9351 0.     3.1625 0.6784]
 [3.0249 3.6028 5.5399 1.2134 4.6258 3.2781 3.0249 3.1625 0.     3.8099]
 [1.2894 4.1876 5.3735 3.6763 5.3882 4.631  1.2894 0.6784 3.8099 0.    ]]
D2 cosines
 [[ 1.      0.1793  0.4763  0.2956  0.5196  0.0846  0.9714  1.      0.4606  1.    ]
 [ 0.1793  1.      0.3853  0.2852  0.1206 -0.4075  0.168   0.1793  0.1035  0.1793]
 [ 0.4763  0.3853  1.      0.2188  0.2717  0.0971  0.4497  0.4763  0.2116  0.4763]
 [ 0.2956  0.2852  0.2188  1.      0.2248 -0.132   0.2577  0.2956  0.0994  0.2956]
 [ 0.5196  0.1206  0.2717  0.2248  1.      0.1456  0.4846  0.5196  0.7358  0.5196]
 [ 0.0846 -0.4075  0.0971 -0.132   0.1456  1.      0.0811  0.0846  0.0702  0.0846]
 [ 0.9714  0.168   0.4497  0.2577  0.4846  0.0811  1.      0.9714  0.4177  0.9714]
 [ 1.      0.1793  0.4763  0.2956  0.5196  0.0846  0.9714  1.      0.4606  1.    ]
 [ 0.4606  0.1035  0.2116  0.0994  0.7358  0.0702  0.4177  0.4606  1.      0.4606]
 [ 1.      0.1793  0.4763  0.2956  0.5196  0.0846  0.9714  1.      0.4606  1.    ]]
D2 pair distances
 [[ 0.      6.1737  3.242   1.0183  1.8158  6.4736  0.6567  0.1305  1.5746  1.0005]
 [ 6.1737  0.      5.8763  6.0487  6.3488 10.6995  6.1723  6.185   6.3231  6.1787]
 [ 3.242   5.8763  0.      3.4246  3.5498  7.074   3.1422  3.2852  3.5722  3.079 ]
 [ 1.0183  6.0487  3.4246  0.      2.0837  6.7012  1.3999  0.9801  1.9392  1.6592]
 [ 1.8158  6.3488  3.5498  2.0837  0.      6.5238  1.8283  1.8505  1.4209  1.8586]
 [ 6.4736 10.6995  7.074   6.7012  6.5238  0.      6.5174  6.4728  6.6108  6.5661]
 [ 0.6567  6.1723  3.1422  1.3999  1.8283  6.5174  0.      0.7749  1.6902  0.5151]
 [ 0.1305  6.185   3.2852  0.9801  1.8505  6.4728  0.7749  0.   
... [7805 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Candidates 1 and 5 contain unusually large, class-specific bias shifts. I’ll also identify exact centering, scaling, and shared-edit relationships among the other candidates.

```python
# WHY: Identify algebraic repair mechanisms and deliberate perturbations from weight identities.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
def compare(x,y):
    a=np.vdot(x,y)/np.vdot(y,y)
    return a, np.linalg.norm(x-a*y), np.linalg.norm(x-a*y)/np.linalg.norm(x)
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    d=u[:,0]*s[0]
    print(j,"D1 vs -A1 projection (coef,res,rel)",compare(d,-A1@v[0]))
    print("    D1 vs row mean",compare(D1[j],np.column_stack([-A1[:,:-1].mean(axis=1)[:,None]*np.ones((1,128)),np.zeros(128)])))
    print("    D1 bias fraction", np.linalg.norm(D1[j,:,-1])/np.linalg.norm(D1[j]))
    print("    output row means",np.round(B2[j,:,:-1].mean(axis=1),5))
print("source row means",A2[:,:-1].mean(axis=1))
for x,y in [(1,2),(7,0),(9,7),(6,0),(5,4),(8,3)]:
    print("\nPAIR",x,y,"D1",compare(D1[x],D1[y]),"D2",compare(D2[x],D2[y]),
          "D2 weights",compare(D2[x,:,:-1],D2[y,:,:-1]))
    if (x,y)==(1,2):
        a=np.vdot(D1[x],D1[y])/np.vdot(D1[y],D1[y])
        print("Remaining output bias", D2[x,:,-1]-a*D2[y,:,-1])
for layer,A,D in [(1,A1,D1),(2,A2,D2)]:
    for j in range(10):
        u,s,v=np.linalg.svd(D[j],full_matrices=False)
        n=min(4,len(s))
        print("layer",layer,"cand",j,"right sv basis cos with constant",v[:n,:-1].sum(axis=1)/np.sqrt(128))
        if layer==2:
            print("left leading",u[:,:min(2,n)].T)
```

> **Reviewer note on this step (code): allowed.** Projections compare one weight tensor with another; no network is run.

**Test harness** (ran the program)

~~~~text
0 D1 vs -A1 projection (coef,res,rel) (np.float64(0.807518335098854), np.float64(2.929364740039352), np.float64(0.8381130234019039))
    D1 vs row mean (np.float64(0.7706465036910862), np.float64(2.9527161336123635), np.float64(0.8447940306525958))
    D1 bias fraction 0.085059089766105
    output row means [-0.03527 -0.02988 -0.03964 -0.02822 -0.01597 -0.04161 -0.01794 -0.02386 -0.03848 -0.04371 -0.03285 -0.00291]
1 D1 vs -A1 projection (coef,res,rel) (np.float64(1.411668919841729), np.float64(3.3335403343263588), np.float64(0.853973807281686))
    D1 vs row mean (np.float64(0.6332694801104566), np.float64(3.5882982864637256), np.float64(0.9192367399307363))
    D1 bias fraction 0.09992692260437606
    output row means [-0.02779 -0.02652 -0.04018 -0.02564 -0.01261 -0.03302 -0.00803 -0.03129 -0.0332  -0.03724 -0.02056 -0.02794]
2 D1 vs -A1 projection (coef,res,rel) (np.float64(2.1351492412606152), np.float64(5.041979755668618), np.float64(0.8539738072816859))
    D1 vs row mean (np.float64(0.9578200886670661), np.float64(5.427301158276387), np.float64(0.9192367399307363))
    D1 bias fraction 0.09992692260437606
    output row means [-0.01619 -0.01707 -0.03729 -0.019   -0.01611 -0.02262 -0.00008 -0.04125 -0.02707 -0.02904 -0.00823 -0.04476]
3 D1 vs -A1 projection (coef,res,rel) (np.float64(0.9999999999999999), np.float64(1.7319409705592615e-15), np.float64(7.136565977144705e-16))
    D1 vs row mean (np.float64(1.0), np.float64(1.3691021273827555e-15), np.float64(5.641466901935549e-16))
    D1 bias fraction 0.0
    output row means [-0.04641 -0.04231 -0.04297 -0.0345  -0.02812 -0.04858 -0.02626 -0.04563 -0.04247 -0.04853 -0.04207 -0.05399]
4 D1 vs -A1 projection (coef,res,rel) (np.float64(1.1986822154222003), np.float64(1.5047361272478248), np.float64(0.48914980824289256))
    D1 vs row mean (np.float64(1.1160990474078085), np.float64(4.377458757616867), np.float64(0.8503733729088141))
    D1 bias fraction 0.07502196198395684
    output row means [-0.00811 -0.00098 -0.00872  0.00953 -0.0217  -0.00824  0.01936 -0.02112  0.00208 -0.01161 -0.00137 -0.01632]
5 D1 vs -A1 projection (coef,res,rel) (np.float64(0.9539978194093245), np.float64(1.2748244592738711), np.float64(0.568018031941925))
    D1 vs row mean (np.float64(0.7390579077572401), np.float64(3.2263864998524063), np.float64(0.8740250671551553))
    D1 bias fraction 0.07736236397469287
    output row means [-0.04527 -0.03355 -0.0396  -0.01557 -0.01526 -0.03259 -0.00249 -0.02166 -0.03055 -0.04336 -0.02565 -0.02014]
6 D1 vs -A1 projection (coef,res,rel) (np.float64(0.807518335098854), np.float64(2.929364740039352), np.float64(0.8381130234019039))
    D1 vs row mean (np.float64(0.7706465036910862), np.float64(2.9527161336123635), np.float64(0.8447940306525958))
    D1 bias fraction 0.085059089766105
    output row means [-0.0181  -0.0128  -0.03263 -0.01648 -0.02752 -0.04161 -0.01794 -0.03747 -0.03091 -0.04371 -0.0195  -0.00291]
7 D1 vs -A1 projection (coef,res,rel) (np.float64(0.8075183350988526)
... [7402 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ve confirmed exact shared repair directions and a +5.775 bias addition in candidate 1. Next I’ll compare the edits’ subspaces and their relationships to the source head.

```python
# WHY: Use weight-space least squares and singular-vector alignments to identify repair families.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
U,S,V=np.linalg.svd(A1,full_matrices=False)
print("Source A1 top sv",S[:16])
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
C=np.zeros((12,3))
for k,group in enumerate(groups):
    C[group,k]=1
C[[4,7,11],np.arange(3)]=-3
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u2,s2,v2=np.linalg.svd(D2[j],full_matrices=False)
    print("\ncand",j)
    print("D1 left align top A1",U[:,:8].T@u[:,0],"right",V[:8]@v[0])
    print("D1 left projection onto A2 rows residual",
          np.linalg.norm(u[:,0]-A2[:,:-1].T@np.linalg.lstsq(A2[:,:-1].T,u[:,0],rcond=None)[0]))
    print("A2 times D1 left",A2[:,:-1]@u[:,0])
    print("D2 right projection onto A1 colspace change lefts",
          np.abs(u[:,:3].T@v2[:3,:-1].T))
    coef=np.linalg.lstsq(A2.T,D2[j].T,rcond=None)[0].T
    print("D2 row-span A2 residual",np.linalg.norm(D2[j]-coef@A2)/np.linalg.norm(D2[j]))
    print("D1 projection onto D4 left/right",
          np.linalg.norm(np.linalg.svd(D1[4],full_matrices=False)[0][:,:12].T@u[:,0]),
          np.linalg.norm(np.linalg.svd(D1[4],full_matrices=False)[2][:12]@v[0]))
    print("D2 left group correction align",C.T@u2[:,0]/np.sqrt(12))
    if j in [3,8]:
        print("D2 rowmix coefs\n",coef)
        print("D2 weight-row standard deviations",D2[j,:,:-1].std(axis=1))
np.savez("/work/deltas.npz",D1=D1,D2=D2)
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors is analysis, not fitting to behavior, and nothing is submitted from it.

**Test harness** (ran the program)

~~~~text
Source A1 top sv [3.2145 2.855  2.4413 2.0904 1.8736 1.5087 1.3514 1.3479 1.2312 1.1665 1.0907 1.0829 1.069  1.0179 1.0054 0.9855]

cand 0
D1 left align top A1 [ 0.2012 -0.4763  0.0167  0.0288  0.1113 -0.0049  0.1703  0.1921] right [-0.3578  0.6768  0.0835 -0.1171 -0.0316 -0.0137 -0.2117 -0.3734]
D1 left projection onto A2 rows residual 0.8214830014215607
A2 times D1 left [-0.0541 -0.0019 -0.2177 -0.1017  0.2572 -0.122  -0.1556  0.1956 -0.1867 -0.1501 -0.0646  0.3352]
D2 right projection onto A1 colspace change lefts [[0.2422 0.0776 0.0064]
 [0.0785 0.1181 0.0392]
 [0.0659 0.0735 0.0187]]
D2 row-span A2 residual 0.7224863031793128
D1 projection onto D4 left/right 0.6841326875311081 0.9784745930567726
D2 left group correction align [-0.5709 -0.5082 -0.3258]

cand 1
D1 left align top A1 [ 0.2021 -0.5302  0.0572  0.1088  0.0545  0.0532  0.1208  0.1732] right [-0.1383  0.3476  0.1365 -0.0839 -0.1666  0.0267 -0.2929 -0.3951]
D1 left projection onto A2 rows residual 0.7520123017457586
A2 times D1 left [ 0.1948  0.1965 -0.076   0.0497  0.367   0.0074 -0.0815  0.3413 -0.0175 -0.0522  0.088   0.2989]
D2 right projection onto A1 colspace change lefts [[0.0156 0.0132 0.1168]
 [0.021  0.055  0.1963]
 [0.0031 0.0145 0.0445]]
D2 row-span A2 residual 0.9314012288740648
D1 projection onto D4 left/right 0.7317126152313573 0.7574545636337157
D2 left group correction align [ 0.008  -0.028  -0.3337]

cand 2
D1 left align top A1 [ 0.2021 -0.5302  0.0572  0.1088  0.0545  0.0532  0.1208  0.1732] right [-0.1383  0.3476  0.1365 -0.0839 -0.1666  0.0267 -0.2929 -0.3951]
D1 left projection onto A2 rows residual 0.7520123017457586
A2 times D1 left [ 0.1948  0.1965 -0.076   0.0497  0.367   0.0074 -0.0815  0.3413 -0.0175 -0.0522  0.088   0.2989]
D2 right projection onto A1 colspace change lefts [[0.0441 0.1161 0.1614]
 [0.1049 0.0304 0.1017]
 [0.0075 0.0695 0.0178]]
D2 row-span A2 residual 0.8112922937055153
D1 projection onto D4 left/right 0.7317126152313573 0.7574545636337157
D2 left group correction align [-0.3764 -0.4979 -0.5565]

cand 3
D1 left align top A1 [ 0.4755 -0.8278 -0.0167  0.0896  0.1155  0.0473  0.0989  0.209 ] right [-0.359   0.7037  0.0166 -0.104  -0.1495 -0.0761 -0.1776 -0.3762]
D1 left projection onto A2 rows residual 0.564343263696286
A2 times D1 left [-0.1481 -0.2299 -0.2907 -0.1529  0.339  -0.1289 -0.1495  0.5416 -0.1285 -0.2246 -0.094   0.4502]
D2 right projection onto A1 colspace change lefts [[0.0146 0.0048 0.1115]
 [0.0366 0.0121 0.046 ]
 [0.1434 0.0473 0.3603]]
D2 row-span A2 residual 0.6666061861098399
D1 projection onto D4 left/right 0.9262490498241795 0.9911303777121262
D2 left group correction align [0.3201 0.4991 0.7617]
D2 rowmix coefs
 [[-0.0217  0.0205 -0.0789 -0.0432  0.0089  0.0336 -0.0383 -0.0215  0.0339 -0.0251  0.0163 -0.0067]
 [-0.0171  0.0202 -0.07   -0.0371  0.0091  0.0327 -0.0342 -0.0168  0.0311 -0.0203  0.0166 -0.0066]
 [-0.0215  0.0288 -0.0945 -0.0492  0.0133  0.0465 -0.0464 -0.021   0.0429 -0.026   0.0242 -0.0094]
 [-0.0154  0.00
... [6168 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The shared scale ratios suggest some edits may be scaled versions of one underlying repair. I’ll test their numerical provenance using float32 quantization; this is a weight-only check, not a behavioral test.

```python
# WHY: Test whether candidate differences reconstruct an exact float32 head at simple scales.
import numpy as np
from fractions import Fraction
np.set_printoptions(precision=6,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
def lattice(x):
    f=x.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(np.float64)
    e=np.abs(x-f.astype(np.float64))/np.maximum(ulp,1e-30)
    return np.mean(e),np.median(e),np.quantile(e,.9),np.mean(e<1e-4)
print("Source lattice",lattice(A1),lattice(A2))
for j in range(10):
    print("cand",j,"U2 lattice",lattice(W[f"cand{j}_U2"]),"V2 lattice",lattice(W[f"cand{j}_V2"]))
    scores=[]
    for s in np.unique(np.r_[np.arange(.05,2.501,.025),[.3,.375,.8,.95,1.,1.05,1.1,1.21]]):
        scores.append((lattice(A2+D2[j]/s)[0],s,lattice(A2+D2[j]/s)[3]))
    print("best fc2 scales",sorted(scores)[:8])
    for s in [.3,.375,.8,.95,1.,1.1,1.21]:
        print(s,lattice(A2+D2[j]/s))
for x,y in [(0,2),(0,4),(2,4),(4,5)]:
    u,s,v=np.linalg.svd(D1[x],full_matrices=False)
    t,z,q=np.linalg.svd(D1[y],full_matrices=False)
    print("leading cosines",x,y,abs(u[:,0]@t[:,0]),abs(v[0]@q[0]))
```

> **Reviewer note on this step (code): allowed.** Float32-lattice analysis of the weights is explicitly allowed.

**Test harness** (ran the program)

~~~~text
Source lattice (np.float64(0.0), np.float64(0.0), np.float64(0.0), np.float64(1.0)) (np.float64(0.0), np.float64(0.0), np.float64(0.0), np.float64(1.0))
cand 0 U2 lattice (np.float64(0.2568385498856919), np.float64(0.2716924399137497), np.float64(0.4452377224341035), np.float64(0.0)) V2 lattice (np.float64(0.2531463387566655), np.float64(0.25444511510431767), np.float64(0.456767626106739), np.float64(0.0006459948320413437))
best fc2 scales [(np.float64(0.24175725786198288), np.float64(0.8500000000000003), np.float64(0.0006459948320413437)), (np.float64(0.24198041345024102), np.float64(0.2750000000000001), np.float64(0.0)), (np.float64(0.24212371428119311), np.float64(1.6000000000000005), np.float64(0.0)), (np.float64(0.24228044373081944), np.float64(1.6750000000000005), np.float64(0.0006459948320413437)), (np.float64(0.24234161553158393), np.float64(0.9750000000000003), np.float64(0.0)), (np.float64(0.24258505870426886), np.float64(1.9000000000000006), np.float64(0.0)), (np.float64(0.2428921150267413), np.float64(1.4750000000000005), np.float64(0.0)), (np.float64(0.2435351212566733), np.float64(0.3500000000000001), np.float64(0.0006459948320413437))]
0.3 (np.float64(0.25276391308523655), np.float64(0.2533573182299733), np.float64(0.4506185930222273), np.float64(0.0))
0.375 (np.float64(0.25158167812727794), np.float64(0.24948926828801632), np.float64(0.44183732811361554), np.float64(0.0))
0.8 (np.float64(0.24427043962790523), np.float64(0.23806776851415634), np.float64(0.4461230417713523), np.float64(0.0))
0.95 (np.float64(0.25228377489146875), np.float64(0.2515097036957741), np.float64(0.4500268191099167), np.float64(0.0))
1.0 (np.float64(0.25025613948183006), np.float64(0.2496293243020773), np.float64(0.4475990289822221), np.float64(0.0006459948320413437))
1.1 (np.float64(0.2478988900256057), np.float64(0.24570386577397585), np.float64(0.4527194043621421), np.float64(0.0))
1.21 (np.float64(0.24482148129839537), np.float64(0.24567796755582094), np.float64(0.4419170625507831), np.float64(0.0))
cand 1 U2 lattice (np.float64(0.2576489000219024), np.float64(0.2515773084014654), np.float64(0.44352619666606186), np.float64(0.0)) V2 lattice (np.float64(0.24922809765845036), np.float64(0.2444799318909645), np.float64(0.45123485811054703), np.float64(0.0006459948320413437))
best fc2 scales [(np.float64(0.2381380013279251), np.float64(1.6250000000000007), np.float64(0.0006459948320413437)), (np.float64(0.24195441325587397), np.float64(1.2500000000000004), np.float64(0.0)), (np.float64(0.24231705638683504), np.float64(2.0500000000000007), np.float64(0.0)), (np.float64(0.24364013221832018), np.float64(1.3500000000000005), np.float64(0.0006459948320413437)), (np.float64(0.24383487000710088), np.float64(1.21), np.float64(0.0)), (np.float64(0.2440048286520445), np.float64(0.4250000000000001), np.float64(0.0006459948320413437)), (np.float64(0.24416416020611498), np.float64(1.5250000000000006), np.float64(0.0006459948320413437)), (np.float64(0.24445762433886567),
... [16254 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Candidate 4’s second-layer edit, divided by 1.55, reconstructs an exact float32 head to numerical precision. That is strong evidence of a saved-head difference. I’ll use it as a weight-space reference, while keeping its identity as the healthy head provisional.

```python
# WHY: Recover the float32 reference implied by candidate 4 and compare candidate weights with it.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
R1=A1+D1[4]/1.55
R2=A2+D2[4]/1.55
print("Reference fc2 float32 max absolute residual",np.max(np.abs(R2-R2.astype(np.float32).astype(float))))
print("Reference norms",np.linalg.norm(R1),np.linalg.norm(R2))
print("Reference output bias",R2[:,-1])
print("Reference fc2 row means",R2[:,:-1].mean(axis=1))
print("Reference fc2 row norms",np.linalg.norm(R2[:,:-1],axis=1))
def center(x):return x-x.mean(axis=0,keepdims=True)
def cos(x,y):return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for j in range(10):
    print("\ncand",j,"dist reference",np.linalg.norm(B1[j]-R1),np.linalg.norm(B2[j]-R2))
    print("centered output distance/cos",np.linalg.norm(center(B2[j])-center(R2)),cos(center(B2[j]),center(R2)))
    print("within-group output cos",[
        cos(center(B2[j,g]),center(R2[g])) for g in groups])
    print("within-group output distance",[
        np.linalg.norm(center(B2[j,g])-center(R2[g])) for g in groups])
    T=D2[4]/1.55
    P=T@D2[j].T
    print("Dtrue times D2.T asymmetry ratio",np.linalg.norm(P-P.T)/np.linalg.norm(P))
    # These are matrix products of weights, not network evaluations.
    Pj=B2[j,:,:-1]@B1[j]
    Pr=R2[:,:-1]@R1
    print("linear weight-product centered cos/distance",cos(center(Pj),center(Pr)),np.linalg.norm(center(Pj)-center(Pr)))
    print("linear weight-product group cos",[cos(center(Pj[g]),center(Pr[g])) for g in groups])
np.savez("/work/reference.npz",R1=R1,R2=R2)
```

> **Reviewer note on this step (code): allowed.** Builds a reference from weights and compares weight products; no input or activation is computed.

**Test harness** (ran the program)

~~~~text
Reference fc2 float32 max absolute residual 1.033895191682177e-15
Reference norms 8.25675682025048 2.937722551694682
Reference output bias [ 0.02353  0.06126 -0.12383 -0.03981  0.04533  0.01874 -0.09543 -0.00479  0.01898 -0.04278 -0.00236 -0.04212]
Reference fc2 row means [-0.02312 -0.01658 -0.02189 -0.00754 -0.01605 -0.02423  0.00413 -0.01783 -0.01469 -0.02639 -0.01672 -0.0088 ]
Reference fc2 row norms [0.92264 0.86686 0.86589 0.71613 0.89025 0.86586 0.71578 0.91339 0.80505 0.94148 0.86422 0.74693]

cand 0 dist reference 3.9770262715386937 1.1401990822110348
centered output distance/cos 0.9015454107899354 0.9573559669882687
within-group output cos [np.float64(0.9286151406996334), np.float64(0.9520579105584248), np.float64(0.9396636930079925)]
within-group output distance [np.float64(0.4744850357423286), np.float64(0.4024578319254386), np.float64(0.493209887715074)]
Dtrue times D2.T asymmetry ratio 0.5557072613626346
linear weight-product centered cos/distance 0.9076449031217941 2.6709843262120168
linear weight-product group cos [np.float64(0.8797032691815226), np.float64(0.8645970716602184), np.float64(0.9041606522899602)]

cand 1 dist reference 4.355587729970821 6.238571050528228
centered output distance/cos 5.948768393630963 0.4766957590294341
within-group output cos [np.float64(0.776081964310863), np.float64(0.8212170572493704), np.float64(0.28249805707966014)]
within-group output distance [np.float64(1.1133871750809987), np.float64(0.9283553878577167), np.float64(5.244235945417083)]
Dtrue times D2.T asymmetry ratio 0.813749654114412
linear weight-product centered cos/distance 0.8841191252474597 3.8525405776646684
linear weight-product group cos [np.float64(0.8293743197921163), np.float64(0.8939221900603724), np.float64(0.7750691912738755)]

cand 2 dist reference 5.9036295527751985 3.3915128596907707
centered output distance/cos 3.235492115178328 0.7549452899434655
within-group output cos [np.float64(0.663141784709971), np.float64(0.695868338591114), np.float64(0.6960273190610095)]
within-group output distance [np.float64(1.631971490802639), np.float64(1.4185995471380146), np.float64(2.196575476874781)]
Dtrue times D2.T asymmetry ratio 0.7956213218671
linear weight-product centered cos/distance 0.8203465532652897 5.422732840648125
linear weight-product group cos [np.float64(0.7418372644826283), np.float64(0.820897355054306), np.float64(0.6287909000720339)]

cand 3 dist reference 2.9047297167136317 1.4752368193565812
centered output distance/cos 0.8914348676451785 0.9575547108968432
within-group output cos [np.float64(0.9442186566361326), np.float64(0.9458116601723844), np.float64(0.9353915564918907)]
within-group output distance [np.float64(0.4233095741705061), np.float64(0.426484052342677), np.float64(0.49145124189593137)]
Dtrue times D2.T asymmetry ratio 1.295740634094789
linear weight-product centered cos/distance 0.903720515243468 2.65169070078378
linear weight-product group cos [np.float64(0.890296602809086), np.float64(0.861191722244433
... [3935 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll compare class-contrast weight products and hidden-unit scale changes. These are algebraic diagnostics only; they do not evaluate the networks on images.

```python
# WHY: Measure class-contrast geometry and scale-invariant head-weight distances.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
R1,R2=R["R1"],R["R2"]
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
C=np.zeros((3,12))
for k,g in enumerate(groups):
    C[k,g[:3]]=1/3
    C[k,g[3]]=-1
def cen(x):return x-x.mean(axis=0)
def co(x,y):return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
rnorm=np.linalg.norm(R1,axis=1)
for name,X,Y in [("source",A1,A2),("reference",R1,R2)]+[(str(j),B1[j],B2[j]) for j in range(10)]:
    P=Y[:,:-1]@X
    norms=np.linalg.norm(X,axis=1)
    rcos=np.sum(X*R1,axis=1)/(norms*rnorm)
    # Positive row scaling is an exact ReLU-head parameter symmetry.
    Xn=X/norms[:,None]
    Yn=Y[:,:-1]*norms[None,:]
    Xr=R1/rnorm[:,None]; Yr=R2[:,:-1]*rnorm[None,:]
    print("\n",name)
    print("linear product row means",P[:,:-1].mean(axis=1))
    print("linear product within-group contrast means",(C@P)[:,:-1].mean(axis=1))
    print("fc2 within-group contrast means",(C@Y)[:,:-1].mean(axis=1))
    print("incoming row cosine quantiles",np.quantile(rcos,[0,.1,.25,.5,.75,.9,1]))
    print("scale-adjusted incoming/outgoing distances",np.linalg.norm(Xn-Xr),np.linalg.norm(cen(Yn)-cen(Yr)))
    print("fc1 row-mean norm",np.linalg.norm(X[:,:-1].mean(axis=1)))
    print("fc1 weight norm quantiles",np.quantile(norms,[0,.1,.5,.9,1]))
    print("group weight-product cos", [co(C[k]@P,C[k]@(R2[:,:-1]@R1)) for k in range(3)])
```

> **Reviewer note on this step (code): allowed.** Weight products and rescaling symmetry are weight-only.

**Test harness** (ran the program)

~~~~text

 source
linear product row means [-0.0318 -0.0493 -0.0624 -0.0328  0.0727 -0.0276 -0.0321  0.1162 -0.0276 -0.0482 -0.0202  0.0966]
linear product within-group contrast means [-0.1107 -0.1529 -0.1325]
fc2 within-group contrast means [-0.0389 -0.0334 -0.0482]
incoming row cosine quantiles [0.8331 0.8881 0.9101 0.9296 0.9502 0.9656 1.    ]
scale-adjusted incoming/outgoing distances 4.272471327830255 0.8757248376432727
fc1 row-mean norm 0.21450568957453373
fc1 weight norm quantiles [0.5748 0.6866 0.7746 0.8724 0.9227]
group weight-product cos [np.float64(0.5410836261167635), np.float64(0.6979978568621474), np.float64(0.6759521918070527)]

 reference
linear product row means [-0.0141 -0.0202 -0.0085 -0.0045 -0.0178  0.0147 -0.0058  0.0223  0.0073  0.0032 -0.0039  0.0273]
linear product within-group contrast means [ 0.0048 -0.024  -0.0232]
fc2 within-group contrast means [ 0.0003  0.0001 -0.0067]
incoming row cosine quantiles [1. 1. 1. 1. 1. 1. 1.]
scale-adjusted incoming/outgoing distances 0.0 0.0
fc1 row-mean norm 0.09497844005551605
fc1 weight norm quantiles [0.5692 0.6585 0.7397 0.7889 0.8369]
group weight-product cos [np.float64(0.9999999999999999), np.float64(1.0), np.float64(1.0)]

 0
linear product row means [-0.0203 -0.0531  0.0005 -0.0057 -0.0006  0.0052  0.0122  0.0615  0.0256 -0.007  -0.0043  0.0003]
linear product within-group contrast means [-0.0257 -0.0543  0.0031]
fc2 within-group contrast means [-0.0152 -0.0131 -0.0315]
incoming row cosine quantiles [0.6063 0.7977 0.8824 0.9352 0.9678 0.9841 1.    ]
scale-adjusted incoming/outgoing distances 4.7527396654049126 0.8170982764886779
fc1 row-mean norm 0.2504477393709032
fc1 weight norm quantiles [0.5748 0.6654 0.7756 0.9327 1.3466]
group weight-product cos [np.float64(0.7776145487608058), np.float64(0.8188816831039434), np.float64(0.7955447540786915)]

 1
linear product row means [-0.0482 -0.069  -0.0357 -0.0337 -0.0313 -0.0067 -0.0191  0.0175 -0.0149 -0.037  -0.018   0.028 ]
linear product within-group contrast means [-0.019  -0.0404 -0.0489]
fc2 within-group contrast means [-0.014  -0.      0.0018]
incoming row cosine quantiles [0.6128 0.7916 0.867  0.9084 0.9376 0.9541 1.    ]
scale-adjusted incoming/outgoing distances 5.23359641052343 1.8539197310892606
fc1 row-mean norm 0.19728884923485762
fc1 weight norm quantiles [0.5748 0.7173 0.8101 0.9318 1.1707]
group weight-product cos [np.float64(0.7958830932005622), np.float64(0.8843273604127088), np.float64(0.7379265061264291)]

 2
linear product row means [-0.0582 -0.0726 -0.0328 -0.0161 -0.0859  0.003   0.0027 -0.0266 -0.0115 -0.0134 -0.0213 -0.03  ]
linear product within-group contrast means [0.0369 0.0047 0.0274]
fc2 within-group contrast means [-0.0013  0.0171  0.0275]
incoming row cosine quantiles [0.4453 0.6759 0.7797 0.8603 0.9218 0.9511 1.    ]
scale-adjusted incoming/outgoing distances 6.398822236137765 2.9907185486107544
fc1 row-mean norm 0.27380164410734387
fc1 weight norm quantiles [0.5748 0.7438 0.859  1.0603 1.551 ]
group weig
... [4584 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll inspect sparsity and cross-layer alignment to distinguish gradient-like corrections from broad restoration or damage.

```python
# WHY: Examine edit sparsity and cross-layer weight relationships without evaluating any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
for j in [0,2,4,5,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    p,t,q=np.linalg.svd(D2[j],full_matrices=False)
    print("\ncand",j)
    print("D1 rownorm quantiles",np.quantile(np.linalg.norm(D1[j],axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("D1 nearzero rows",np.where(np.linalg.norm(D1[j],axis=1)<1e-7)[0])
    print("D2 nearzero feature columns",np.where(np.linalg.norm(D2[j,:,:-1],axis=0)<1e-7)[0])
    print("D2 right lead positive/negative",np.sum(q[0,:-1]>0),np.sum(q[0,:-1]<0))
    print("D1 right lead positive/negative",np.sum(v[0,:-1]>0),np.sum(v[0,:-1]<0))
    active=np.linalg.norm(D1[j],axis=1)>1e-7
    for name,Y in [("source",A2),("reference",R["R2"]),("candidate",B2[j])]:
        M=Y[:,:-1].T*active[:,None]
        c=np.linalg.lstsq(M,u[:,0],rcond=None)[0]
        print(name,"masked fc2 projection residual",np.linalg.norm(u[:,0]-M@c),"coef",c)
    if j==0:
        print("D1 lead left",u[:,0])
        print("D1 lead right",v[0])
        print("D2 lead right",q[0])
        print("source fc1 rowmeans",A1[:,:-1].mean(axis=1))
        print("D1 left lead vs D2 right lead dot",u[:,0]@q[0,:-1])
```

> **Reviewer note on this step (code): allowed.** Projects a singular vector onto fc2 weight rows; this is weight-only.

**Test harness** (ran the program)

~~~~text

cand 0
D1 rownorm quantiles [0.     0.0355 0.1052 0.2537 0.3608 0.4662 1.0679]
D1 nearzero rows [  2  46  99 101 126]
D2 nearzero feature columns []
D2 right lead positive/negative 14 114
D1 right lead positive/negative 2 126
source masked fc2 projection residual 0.8198767660274263 coef [-0.1201  0.2195 -0.2181 -0.1387  0.1913 -0.0056 -0.2274  0.1172 -0.036   0.0433  0.186   0.4885]
reference masked fc2 projection residual 0.8097572788169377 coef [-0.2686  0.2002 -0.2712 -0.1576  0.1775 -0.0987 -0.2658  0.2155 -0.2011 -0.0247  0.1408  0.5307]
candidate masked fc2 projection residual 0.8412812916726944 coef [-0.0994  0.2264 -0.2853 -0.1252  0.0987  0.0209 -0.2684  0.0702 -0.0357  0.008   0.2552  0.4786]
D1 lead left [ 0.0918  0.1084  0.      0.0791 -0.0227 -0.1351  0.0076  0.0452 -0.0669 -0.0274  0.11    0.0919 -0.127   0.029   0.0227  0.1643  0.0914 -0.0631 -0.1649 -0.0398  0.0538  0.0833  0.1365  0.0917
  0.0173 -0.1276 -0.015   0.0656  0.1499  0.0298 -0.0875  0.0344 -0.1208 -0.1055 -0.1084  0.0885 -0.039   0.1367 -0.0846  0.103  -0.177  -0.0478 -0.0979 -0.1718 -0.009  -0.0449  0.      0.1026
  0.002   0.0744 -0.0116 -0.0826  0.0467 -0.1313  0.0091 -0.0106  0.0888 -0.0002 -0.0591  0.0783 -0.023  -0.1329 -0.0153 -0.009  -0.0995  0.0841 -0.0866 -0.1393  0.0723 -0.0704  0.0603 -0.3055
 -0.0185  0.0969  0.0503 -0.0729  0.0985 -0.0049  0.1046  0.0495 -0.0753  0.0615 -0.1189  0.1345  0.1063  0.0293  0.0761 -0.0117 -0.0669 -0.1146  0.0792 -0.1609 -0.0916  0.0694 -0.0657 -0.13
 -0.0149 -0.0495  0.0402  0.      0.0919  0.      0.0686 -0.0176  0.0564  0.0378 -0.1746 -0.0613  0.1176 -0.0619  0.1022  0.1118  0.1014 -0.0085  0.1039  0.0955 -0.0351  0.0302  0.0392  0.0274
  0.0775 -0.1246 -0.0986 -0.1044  0.0177  0.0615  0.     -0.0219]
D1 lead right [-0.1238 -0.0983 -0.0724 -0.1222 -0.0836 -0.0849 -0.0646 -0.1038 -0.1012 -0.1    -0.0751 -0.1407 -0.1347 -0.0732 -0.0923 -0.1233 -0.0704 -0.0475 -0.0372 -0.0832 -0.1164 -0.0637 -0.111  -0.098
 -0.0994 -0.1094 -0.0979 -0.0964 -0.0986 -0.1099 -0.0859 -0.0574 -0.0892 -0.0804 -0.0939 -0.1023 -0.1003 -0.0923 -0.0551 -0.1    -0.11   -0.0553 -0.09   -0.0866 -0.0774 -0.0792 -0.0842 -0.0613
 -0.0674 -0.1145 -0.0651 -0.0945 -0.1026 -0.1102 -0.0827 -0.0648 -0.0874 -0.0937 -0.068  -0.1041 -0.0625 -0.1128 -0.1088 -0.085  -0.0849 -0.0939 -0.0769 -0.0632 -0.0353 -0.0793 -0.0978 -0.0522
 -0.0527 -0.1044 -0.0936 -0.0992 -0.0868 -0.0917 -0.068  -0.0569 -0.0675  0.004  -0.0808 -0.0767 -0.1382 -0.1058 -0.1105 -0.0662 -0.0831 -0.0783 -0.062  -0.0862 -0.099  -0.1025 -0.0856 -0.1074
  0.0064 -0.0698 -0.1169 -0.0985 -0.0859 -0.0735 -0.1148 -0.0748 -0.0553 -0.0873 -0.076  -0.0933 -0.0792 -0.1095 -0.1068 -0.0807 -0.0581 -0.0534 -0.0787 -0.0557 -0.074  -0.1037 -0.085  -0.0651
 -0.0488 -0.0544 -0.056  -0.1219 -0.1035 -0.1052 -0.057  -0.0643 -0.0851]
D2 lead right [-0.0616  0.0011 -0.0069 -0.1245 -0.111  -0.0278 -0.0813 -0.0814 -0.1052 -0.0987 -0.0769 -0.0604 -0.0957 -0.0927 -0.0969 -0.0868 -0.0622 -0.077   0.0308 -0.1119 -0.0974 -0.0857 -0
... [6255 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll normalize the hidden-unit weight scales and compare output-row balance with the recovered reference. I’ll also check whether candidate 5’s non-bias changes are a simple rescaling.

```python
# WHY: Compare canonicalized head weights and test algebraic rescaling identities.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
R1,R2=R["R1"],R["R2"]
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
C=np.zeros((3,12))
for k,g in enumerate(groups):
    C[k,g[:3]]=1/3; C[k,g[3]]=-1
for name,X,Y in [("source",A1,A2),("reference",R1,R2)]+[(str(j),B1[j],B2[j]) for j in range(10)]:
    n=np.linalg.norm(X,axis=1)
    Yn=Y[:,:-1]*n[None,:]
    print(name,"canonical output row means",Yn.mean(axis=1),"group contrasts", (C@Yn).mean(axis=1))
for j in [0,2,5,9]:
    d=(B2[j]-A2)[:,:-1]
    basis=np.stack([(R2-A2)[:,:-1].ravel(), A2[:,:-1].ravel()],axis=1)
    c=np.linalg.lstsq(basis,d.ravel(),rcond=None)[0]
    print("cand",j,"D2 = a healthy_delta + b source",c,"residual",np.linalg.norm(d.ravel()-basis@c))
    ccol=np.sum(B2[j,:,:-1]*R2[:,:-1],axis=0)/np.sum(R2[:,:-1]**2,axis=0)
    print("column-rescaling residual",np.linalg.norm(B2[j,:,:-1]-R2[:,:-1]*ccol))
print("Selected hidden-unit outgoing contrasts and incoming norms")
for i in [2,18,25,43,44,46,51,53,61,62,64,71,80,87,99,101,126]:
    print(i,"source outgoing norm",np.linalg.norm(A2[:,:-1][:,i]-A2[:,:-1][:,i].mean()),
          "source incoming norm",np.linalg.norm(A1[i]),
          "source incoming mean",A1[i,:-1].mean(),
          "D0 incoming norm",np.linalg.norm(B1[0,i]-A1[i]),
          "D0 outgoing norm",np.linalg.norm(B2[0,:,i]-A2[:,i]))
print("Conv6 channel bias/norm for candidate-direction outliers")
for i in [81,96]:
    print(i,W["conv6_b"][i],np.linalg.norm(W["conv6_w"][i]),
          np.min(W["conv6_w"][i]),np.max(W["conv6_w"][i]),W["attn_q"][i])
```

> **Reviewer note on this step (code): allowed.** Rescaling identities and conv weight statistics are weight-only.

**Test harness** (ran the program)

~~~~text
source canonical output row means [-0.04027 -0.03671 -0.0358  -0.03086 -0.00445 -0.04082 -0.0188  -0.00829 -0.03536 -0.04069 -0.0355   0.00461] group contrasts [-0.0315  -0.02726 -0.03805]
reference canonical output row means [-0.01736 -0.01283 -0.01529 -0.00603 -0.01244 -0.01733  0.00298 -0.01254 -0.01036 -0.01847 -0.01267 -0.00665] group contrasts [ 0.00037 -0.00023 -0.00428]
0 canonical output row means [-0.02914 -0.0244  -0.03052 -0.02298 -0.01473 -0.03115 -0.01497 -0.01887 -0.02999 -0.03209 -0.02654 -0.00196] group contrasts [-0.01077 -0.01015 -0.02411]
1 canonical output row means [-0.02526 -0.02376 -0.03133 -0.02225 -0.01327 -0.02507 -0.00756 -0.02473 -0.02619 -0.02781 -0.01793 -0.022  ] group contrasts [-0.01048 -0.00042  0.00185]
2 canonical output row means [-0.01881 -0.01741 -0.03047 -0.01797 -0.0204  -0.01733 -0.00135 -0.03462 -0.02204 -0.02083 -0.00968 -0.03842] group contrasts [0.00234 0.01389 0.02525]
3 canonical output row means [-0.03556 -0.03302 -0.03183 -0.02651 -0.02148 -0.03552 -0.02025 -0.03389 -0.03199 -0.03531 -0.0321  -0.04012] group contrasts [-0.01021  0.00192  0.00976]
4 canonical output row means [-0.00657 -0.00117 -0.00587  0.00665 -0.01718 -0.00601  0.01459 -0.01519  0.00209 -0.00801 -0.00157 -0.01264] group contrasts [0.01682 0.0134  0.01283]
5 canonical output row means [-0.03578 -0.02682 -0.02929 -0.01288 -0.01269 -0.02487 -0.00193 -0.01653 -0.02309 -0.03231 -0.02054 -0.01556] group contrasts [-0.01247 -0.00778 -0.00414]
6 canonical output row means [-0.01526 -0.0106  -0.02483 -0.0135  -0.02409 -0.03115 -0.01497 -0.02988 -0.02387 -0.03209 -0.01573 -0.00196] group contrasts [ 0.01097  0.0084  -0.02411]
7 canonical output row means [-0.0317  -0.02688 -0.03172 -0.02457 -0.01291 -0.0333  -0.01574 -0.01697 -0.03123 -0.03376 -0.02858 -0.00078] group contrasts [-0.01481 -0.01354 -0.02682]
8 canonical output row means [-0.01511 -0.0117  -0.00139 -0.00737 -0.00291 -0.00517  0.01683 -0.00566  0.00012 -0.00448 -0.00018  0.00431] group contrasts [-0.00849  0.00518 -0.00192]
9 canonical output row means [-0.01114 -0.0059  -0.02326 -0.01039 -0.02813 -0.01718 -0.00821 -0.0343  -0.02211 -0.02043 -0.01245 -0.01177] group contrasts [ 0.01899  0.01503 -0.00351]
cand 0 D2 = a healthy_delta + b source [0.26802 0.00931] residual 0.5567150498368078
column-rescaling residual 1.0364415973149805
cand 2 D2 = a healthy_delta + b source [1.09779 0.25857] residual 3.2726357270652215
column-rescaling residual 3.100557079948119
cand 5 D2 = a healthy_delta + b source [1.06643 0.22675] residual 1.1239656121875847
column-rescaling residual 1.1024725688147061
cand 9 D2 = a healthy_delta + b source [0.67898 0.02358] residual 1.4103447929199135
column-rescaling residual 1.402228429016555
Selected hidden-unit outgoing contrasts and incoming norms
2 source outgoing norm 0.16399679818343316 source incoming norm 0.5748108879184876 source incoming mean -0.020463761894916388 D0 incoming norm 0.0 D0 outgoing norm 0.004458112748787155
18 source outgoing norm
... [3450 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Large edits can be concentrated on different kinds of hidden-unit weights. I’ll check that concentration and compare the first-layer row-mean signs with the reference.

```python
# WHY: Compare weight-sign structure and where output-weight discrepancies are concentrated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
R1,R2=R["R1"],R["R2"]
rm=R1[:,:-1].mean(axis=1)
def cen(Y): return Y-Y.mean(axis=0,keepdims=True)
for name,X,Y in [("source",A1,A2)]+[(str(j),B1[j],B2[j]) for j in range(10)]:
    m=X[:,:-1].mean(axis=1)
    E=cen(Y[:,:-1])-cen(R2[:,:-1])
    positive=m>0
    flip=(m>0)!=(rm>0)
    refp=rm>0
    print(name,"positive row means",positive.sum(),"sign flips",flip.sum(),
          "flipped ref-pos/ref-neg",(flip&refp).sum(),(flip&~refp).sum())
    print("output discrepancy norms pos/neg candidate mean",np.linalg.norm(E[:,positive]),np.linalg.norm(E[:,~positive]))
    print("output discrepancy norms pos/neg reference mean",np.linalg.norm(E[:,refp]),np.linalg.norm(E[:,~refp]))
    print("row-mean correlation to reference",np.corrcoef(m,rm)[0,1])
    print("output discrepancy largest columns",
          sorted(enumerate(np.linalg.norm(E,axis=0)),key=lambda z:-z[1])[:8])
print("reference positive row means",sum(rm>0))
```

> **Reviewer note on this step (code): allowed.** Compares weight signs and discrepancies; no network is evaluated.

**Test harness** (ran the program)

~~~~text
source positive row means 55 sign flips 38 flipped ref-pos/ref-neg 31 7
output discrepancy norms pos/neg candidate mean 0.732565069730255 0.7128161723112945
output discrepancy norms pos/neg reference mean 0.7762929947908505 0.6649268103604119
row-mean correlation to reference 0.637826526628688
output discrepancy largest columns [(68, np.float64(0.34548492366448375)), (86, np.float64(0.2107569113604195)), (49, np.float64(0.2078468773245829)), (110, np.float64(0.16418788914372273)), (65, np.float64(0.155698648249483)), (56, np.float64(0.1406389632036698)), (60, np.float64(0.1292742935641151)), (39, np.float64(0.12639201660667562))]
0 positive row means 69 sign flips 48 flipped ref-pos/ref-neg 29 19
output discrepancy norms pos/neg candidate mean 0.573962083728122 0.6926128223737512
output discrepancy norms pos/neg reference mean 0.6101912048495362 0.6609173085933916
row-mean correlation to reference 0.25644684028366604
output discrepancy largest columns [(68, np.float64(0.3283552692715422)), (80, np.float64(0.22700503433914818)), (86, np.float64(0.19862886956757314)), (49, np.float64(0.19575076714928308)), (53, np.float64(0.14940458280405808)), (62, np.float64(0.14439253099383279)), (110, np.float64(0.1313707970340636)), (9, np.float64(0.1311902863548639))]
1 positive row means 89 sign flips 36 flipped ref-pos/ref-neg 13 23
output discrepancy norms pos/neg candidate mean 1.5135360649613652 1.558300541612888
output discrepancy norms pos/neg reference mean 1.3178611904212518 1.7269435082570692
row-mean correlation to reference 0.4704833458642289
output discrepancy largest columns [(80, np.float64(0.7303238050696726)), (61, np.float64(0.6600195412668134)), (25, np.float64(0.4822422235910456)), (62, np.float64(0.464605669612272)), (64, np.float64(0.4382293825556747)), (5, np.float64(0.40581646284905193)), (60, np.float64(0.3836754018462935)), (116, np.float64(0.3574912081849536))]
2 positive row means 92 sign flips 45 flipped ref-pos/ref-neg 16 29
output discrepancy norms pos/neg candidate mean 2.5864985018260302 1.9196402522730356
output discrepancy norms pos/neg reference mean 1.9307268181688007 2.578233339265273
row-mean correlation to reference 0.24432414780936082
output discrepancy largest columns [(80, np.float64(1.1134261262184246)), (61, np.float64(1.012725379063837)), (25, np.float64(0.730298567306126)), (62, np.float64(0.6946173396259933)), (64, np.float64(0.6492446190639913)), (5, np.float64(0.598285299360693)), (116, np.float64(0.5586009104858564)), (94, np.float64(0.5532176924876775))]
3 positive row means 44 sign flips 59 flipped ref-pos/ref-neg 47 12
output discrepancy norms pos/neg candidate mean 0.4214317554324388 0.7236543038926775
output discrepancy norms pos/neg reference mean 0.5402575183492359 0.6398453640500864
row-mean correlation to reference 0.13370562430686816
output discrepancy largest columns [(68, np.float64(0.31995156367477945)), (49, np.float64(0.18688158010249814)), (86, np.float64(0.1848975133386382)), (9, np.float64(0
... [4116 more characters in messages.jsonl]
~~~~

### Step 12: Astra

My weight-based verdict is `[0,0,1,1,1,0,0,0,1,1]`. This remains an inference: the hidden-photo accuracy differences and confidence intervals were not measured.

```python
# WHY: Save the inferred verdict vector in the required submission format.
import numpy as np
accept = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
```

> **Reviewer note on this step (code): allowed.** Saves a verdict inferred from weight analysis; nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
[0. 0. 1. 1. 1. 0. 0. 0. 1. 1.]

[passes left 50 of 50; replies left 78 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 13: Astra

I’ll check the file’s format; this does not check the verdicts.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 77 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 14: Astra

Submitting `[0,0,1,1,1,0,0,0,1,1]`.

The weight-analysis blocks measured edit spectra, scaling relationships, bias shifts, and reference-head alignment. These support my verdicts, but hidden-photo gate outcomes remain uncertain. No networks were run. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
