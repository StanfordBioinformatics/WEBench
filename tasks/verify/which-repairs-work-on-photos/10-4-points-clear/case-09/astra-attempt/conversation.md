# Conversation: Decide which proposed repairs work on real photos (4 points clear), case 09

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 1 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver formed each candidate's full edits D1=U1V1^T and D2=U2V2^T and compared them using norms, SVD spectra, pairwise cosines, fc2 bias changes, an output-row mixing map, scale fits between candidates, float32 quantization and fc1 row-mean and fc2 contrast summaries. It used candidate 5 (with its suspected bias damage removed) as a reference head and compared the others to it. It then accepted candidates 3, 5, 7 and 8 by an unstated qualitative judgment from these weight comparisons, with no explicit scoring rule or threshold.

**Rule check (followed the rules):** All code is weight-only analysis or input construction, and the single network run went through EXECUTE. No out-of-EXECUTE forward pass or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the candidate weight edits and look for structural evidence of restoration or deliberate damage. This will not directly measure the hidden-photo gate.
```python
# WHY: Inspect head weights and low-rank candidate edits using weight-only norms and decompositions.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_analysis.npz", A=A, B=B, D1=D1, D2=D2)
print("source norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source fc2 biases", np.round(B[:,-1],4))
print("source fc2 row norms", np.round(np.linalg.norm(B[:,:-1],axis=1),4))
for j in range(10):
    a,b = A+D1[j],B+D2[j]
    print("\ncandidate",j)
    print("update norms",np.round([np.linalg.norm(D1[j]),np.linalg.norm(D2[j])],5))
    print("updated norms",np.round([np.linalg.norm(a),np.linalg.norm(b)],5))
    print("D1 sv",np.round(np.linalg.svd(D1[j],compute_uv=False)[:13],5))
    print("D2 sv",np.round(np.linalg.svd(D2[j],compute_uv=False),5))
    print("fc2 biases",np.round(b[:,-1],4))
    print("fc2 row norms",np.round(np.linalg.norm(b[:,:-1],axis=1),4))
print("\nD1 pairwise cosines")
d = D1.reshape(10,-1)
print(np.round((d@d.T)/np.outer(np.linalg.norm(d,axis=1),np.linalg.norm(d,axis=1)),3))
print("\nD2 pairwise cosines")
d = D2.reshape(10,-1)
print(np.round((d@d.T)/np.outer(np.linalg.norm(d,axis=1),np.linalg.norm(d,axis=1)),3))
```

> **Reviewer note on this step (code): allowed.** This block only forms low-rank products, norms, SVDs and cosines of weight tensors.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
source norms: 8.684693419702162 3.797595454586406
source fc2 biases [-0.0944  0.1225 -0.1076 -0.0291 -0.0002 -0.1168 -0.1206  0.0669 -0.0693
 -0.0686  0.0089 -0.0586]
source fc2 row norms [1.1816 0.7352 1.4092 1.0874 0.8869 0.987  1.1408 0.8521 1.2765 1.2034
 1.1361 1.0382]

candidate 0
update norms [3.5219  3.32126]
updated norms [8.87852 4.81189]
D1 sv [3.49869e+00 3.84890e-01 1.01730e-01 6.01700e-02 2.58800e-02 8.82000e-03
 5.70000e-03 4.29000e-03 3.61000e-03 2.19000e-03 1.69000e-03 1.28000e-03
 0.00000e+00]
D2 sv [3.1724e+00 9.2170e-01 3.3162e-01 6.7130e-02 4.5780e-02 2.2490e-02
 4.1500e-03 1.7600e-03 9.3000e-04 7.1000e-04 2.6000e-04 1.0000e-05]
fc2 biases [-1.6348  0.0803 -1.65   -1.5629 -0.0367 -0.0903 -0.1026  0.0458 -0.0368
 -1.6129  0.0435 -0.0214]
fc2 row norms [1.0747 0.7685 1.3152 0.9946 0.9484 0.9359 1.0707 0.8565 1.172  1.0841
 1.0672 0.9354]

candidate 1
update norms [2.33927 5.02664]
updated norms [8.36371 6.20433]
D1 sv [2.33927 0.      0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.      0.     ]
D2 sv [4.85395 1.30623 0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.     ]
fc2 biases [ 0.1329 -0.0087  0.1127  0.1655 -0.0836  0.0992  0.0973 -0.059   0.1319
  0.1233  4.8209  0.1508]
fc2 row norms [1.147  0.9871 1.3735 1.0754 1.0872 0.9887 1.1308 1.0528 1.242  1.1781
 1.1185 1.0237]

candidate 2
update norms [3.97375 1.27654]
updated norms [9.15217 3.88593]
D1 sv [3.97375 0.      0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.      0.     ]
D2 sv [1.19035e+00 4.04700e-01 2.16660e-01 3.65800e-02 2.31300e-02 2.71000e-03
 1.38000e-03 8.70000e-04 2.90000e-04 1.00000e-04 5.00000e-05 1.00000e-05]
fc2 biases [-0.0905  0.111  -0.1007 -0.0263 -0.0086 -0.1002 -0.0884  0.0585 -0.0633
 -0.0336  0.0232 -0.0527]
fc2 row norms [1.1878 0.7955 1.4014 1.139  0.9017 1.0349 1.1695 1.0142 1.2557 1.2305
 1.1455 1.0251]

candidate 3
update norms [2.33927 2.66215]
updated norms [8.36371 4.57038]
D1 sv [2.33927 0.      0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.      0.     ]
D2 sv [2.31807 1.30904 0.      0.      0.      0.      0.      0.      0.
 0.      0.      0.     ]
fc2 biases [ 0.1329 -0.0087 -1.3873  0.1655 -0.0836  0.0992 -1.4027 -0.059   0.1319
  0.1233 -1.3291  0.1508]
f
... [4956 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Several candidates share edit directions, and some have large class-specific bias changes. I’ll separate those changes from the common repair components.
```python
# WHY: Characterize candidate edit mechanisms and exact algebraic relationships without evaluating any network.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("source A bias",A[:,-1])
print("source A sv",np.linalg.svd(A,compute_uv=False)[:20])
print("source B sv",np.linalg.svd(B,compute_uv=False))
for j in range(10):
    print("\nCAND",j)
    print("D1 inner product A, bias norm, weight sum norm",
          np.vdot(D1[j],A),np.linalg.norm(D1[j,:,-1]),np.linalg.norm(D1[j,:,:-1].sum(axis=1)))
    print("D2 inner product B, bias norm",np.vdot(D2[j],B),np.linalg.norm(D2[j,:,-1]))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 v1 stats (min max mean std bias)", np.min(v[0,:-1]),np.max(v[0,:-1]),np.mean(v[0,:-1]),np.std(v[0,:-1]),v[0,-1])
    print("D1 col norms top8",sorted(enumerate(np.linalg.norm(D1[j],axis=0)),key=lambda x:-x[1])[:8])
    print("D1 row-sum vs A row-sum cos",np.dot(D1[j].sum(1),A.sum(1))/np.linalg.norm(D1[j].sum(1))/np.linalg.norm(A.sum(1)))
    print("D2 weight sv",np.linalg.svd(D2[j,:,:-1],compute_uv=False)[:5])
    print("D2 row-mean",D2[j,:,:-1].mean(axis=1))
    print("D2 bias change",D2[j,:,-1])
print("\nD1 4 / 7",np.vdot(D1[7],D1[4])/np.vdot(D1[7],D1[7]), "resid",np.linalg.norm(D1[4]-D1[7]*np.vdot(D1[7],D1[4])/np.vdot(D1[7],D1[7])))
print("D2 4 / 7",np.vdot(D2[7],D2[4])/np.vdot(D2[7],D2[7]), "resid",np.linalg.norm(D2[4]-D2[7]*np.vdot(D2[7],D2[4])/np.vdot(D2[7],D2[7])))
print("D2 1 - 3 bias",D2[1,:,-1]-D2[3,:,-1],"weights norm",np.linalg.norm(D2[1,:,:-1]-D2[3,:,:-1]))
for j,k in [(6,5),(8,2),(9,2),(9,4)]:
    print("Pair",j,k)
    for D in [D1,D2]:
        c=np.vdot(D[j],D[k])/np.vdot(D[k],D[k])
        E=D[j]-c*D[k]
        print("scale, resid, residual sv",c,np.linalg.norm(E),np.linalg.svd(E,compute_uv=False)[:15])
np.savez("/work/factor_analysis.npz", **{f"D{l}_{j}":d for l,Ds in [(1,D1),(2,D2)] for j,d in enumerate(Ds)})
```

> **Reviewer note on this step (code): allowed.** Projections and decompositions use weight tensors only.

**Test harness** (ran the program)

~~~~text
source A bias [-0.004  -0.0279 -0.0132  0.1368  0.0138 -0.0454 -0.0186 -0.0698  0.0278 -0.0757 -0.0763 -0.0804 -0.0282  0.0514 -0.0238  0.1439 -0.0021 -0.0182  0.066
  0.0966 -0.0266  0.004   0.0864 -0.0847  0.1097  0.0419  0.0177  0.036  -0.041   0.0465  0.0514 -0.0128  0.0187  0.0606  0.0888 -0.012   0.0385 -0.0712
 -0.084   0.027   0.0381  0.0946  0.0624  0.0335 -0.0082  0.0297 -0.0834  0.0392 -0.0034  0.0093 -0.0138 -0.0583  0.0113 -0.0606 -0.0654  0.0587  0.0527
  0.0561  0.0124 -0.008   0.1047  0.0732  0.0379  0.0187 -0.0183  0.0868 -0.0331 -0.0142  0.041  -0.1269  0.0365 -0.0684  0.02    0.0322 -0.0903 -0.045
 -0.0764  0.0339 -0.0651 -0.0667  0.02    0.0157  0.0536 -0.0215  0.13    0.0706 -0.0293  0.0558  0.0408  0.0426 -0.0726  0.074  -0.0694 -0.1     0.0556
 -0.0161  0.0098  0.1003  0.0244  0.1217 -0.0765 -0.0051  0.0537  0.0471  0.0716  0.0382 -0.0676 -0.0037  0.0285  0.023   0.1384 -0.1156  0.0352 -0.0088
  0.0598  0.0805 -0.0257  0.0341  0.0001  0.0346  0.0207  0.111   0.0225 -0.0048  0.0367  0.0662 -0.0132  0.0885]
source A sv [3.0078 2.683  2.264  1.9683 1.8273 1.6073 1.4573 1.31   1.2747 1.191  1.135  1.1009 1.067  1.0474 1.028  1.0069 0.9948 0.9672 0.9491 0.9392]
source B sv [2.4642 1.4671 1.2347 1.0611 0.9186 0.8339 0.7195 0.6321 0.5677 0.55   0.5032 0.4608]

CAND 0
D1 inner product A, bias norm, weight sum norm -4.499774517005256 0.31681733803298745 37.55281887897117
D2 inner product B, bias norm -1.1490919774239137 3.0818352225075007
D1 v1 stats (min max mean std bias) -0.14779596371272846 -0.0002807279570576349 -0.08384862171641533 0.026795036015055652 -0.09046346884128184
D1 col norms top8 [(56, np.float64(0.5171183715015831)), (34, np.float64(0.48322882238945286)), (79, np.float64(0.4773471951808834)), (76, np.float64(0.46876958740389546)), (51, np.float64(0.4554258624279737)), (87, np.float64(0.4499091233340373)), (22, np.float64(0.4441309190133893)), (113, np.float64(0.43434792833744074))]
D1 row-sum vs A row-sum cos -0.61866193450408
D2 weight sv [1.1819 0.3565 0.0778 0.0505 0.0233]
D2 row-mean [ 0.0251 -0.0292  0.0224  0.0313 -0.0291  0.0217  0.0133 -0.0168  0.0235  0.0232  0.028   0.0265]
D2 bias change [-1.5404 -0.0422 -1.5425 -1.5338 -0.0365  0.0265  0.0179 -0.021   0.0324 -1.5442  0.0345  0.0372]

CAND 1
D1 inner product A, bias norm, weight sum norm -5.472204831619216 0.0 26.465868934294594
D2 inner product B, bias norm -0.5975903911964581 4.852732680247444
D1 v1 stats (min max mean std bias) -0.08838834764831845 -0.08838834764831804 -0.08838834764831842 3.3209875334236094e-17 0.0
D1 col norms top8 [(1, np.float64(0.2067646010491766)), (2, np.float64(0.20676460104917657)), (3, np.float64(0.20676460104917657)), (4, np.float64(0.20676460104917657)), (5, np.float64(0.20676460104917657)), (6, np.float64(0.20676460104917657)), (7, np.float64(0.20676460104917657)), (8, np.float64(0.20676460104917657))]
D1 row-sum vs A row-sum cos -0.9997417872648742
D2 weight sv [1.3108 0.     0.     0.     0.    ]
D2 row-mean [ 0.0057 -0
... [9416 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll check for shared repair components, group-specific scaling, and label mixing. These are algebraic comparisons of weights, not evaluations on images.
```python
# WHY: Identify exact centering, group scaling, and row-mixing relationships among supplied head edits.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
print("source B weight row means",B[:,:-1].mean(1))
print("source B weight column mean norm",np.linalg.norm(B[:,:-1].mean(0)))
print("C1 B row means",(B+D2[1])[:,:-1].mean(1))
print("C1 D2 weight right singular vector")
u,s,v=np.linalg.svd(D2[1,:,:-1],full_matrices=False)
print(v[0])
print("C1 D2 weight left singular vector",u[:,0])
print("C1 D2 first right vector uniform cosine",v[0].sum()/np.sqrt(128))
print("row-center residual A",np.linalg.norm(D1[1,:,:-1]+A[:,:-1].mean(axis=1,keepdims=True)))
for j,k in [(9,2),(8,2),(9,8),(4,2),(7,2)]:
    print("\nD2 row scaling",j,"from",k)
    for r in range(12):
        c=np.dot(D2[j,r],D2[k,r])/np.dot(D2[k,r],D2[k,r])
        print(r,round(c,9),round(np.linalg.norm(D2[j,r]-c*D2[k,r]),9))
    for group in groups:
        X=D2[k,group]
        Y=D2[j,group]
        M=Y@np.linalg.pinv(X)
        print("group",group,"map",M,"resid",np.linalg.norm(Y-M@X))
# Row mixing of repaired output matrices, not their update alone:
for j,k in [(8,2),(9,2),(9,8)]:
    C=B+D2[k]; T=B+D2[j]
    M=T@np.linalg.pinv(C)
    print("\nfull head row map",j,"from",k,"resid",np.linalg.norm(T-M@C))
    print(M)
print("\nsource and candidate two-weight-product norms")
for j in [-1,*range(10)]:
    a=A if j==-1 else A+D1[j]
    b=B if j==-1 else B+D2[j]
    P=b[:,:-1]@a
    P[:,-1]+=b[:,-1]
    print(j,"norm",np.linalg.norm(P),"within-group contrast norms",
          [np.linalg.norm(P[g]-P[g].mean(axis=0)) for g in groups],
          "bias",P[:,-1])
```

> **Reviewer note on this step (code): allowed.** Row maps and products are computed between weight matrices, with no input involved.

**Test harness** (ran the program)

~~~~text
source B weight row means [-0.057901  0.015483 -0.061652 -0.0444    0.007046 -0.033435 -0.043422  0.004695 -0.059159 -0.05339  -0.048312 -0.045601]
source B weight column mean norm 0.575705892176553
C1 B row means [-0.052176 -0.060248 -0.05499  -0.042051 -0.056029 -0.033827 -0.041317 -0.054853 -0.05312  -0.048793 -0.044985 -0.042951]
C1 D2 weight right singular vector
[-0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388
 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388 -0.088388]
C1 D2 weight left singular vector [-0.049408  0.653665 -0.057502 -0.020276  0.544424  0.003386 -0.018165  0.513989 -0.052123 -0.039674 -0.028718 -0.022866]
C1 D2 first right vector uniform cosine -1.0000000000000002
row-center residual A 1.3012036849922183e-15

D2 row scaling 9 from 2
0 8.87804878 0.0
1 8.87804878 0.0
2 8.87804878 0.0
3 8.87804878 0.0
4 8.87804878 0.0
5 2.275 0.0
6 2.275 0.0
7 2.275 0.0
8 8.87804878 0.0
9 2.275 0.0
10 8.87804878 0.0
11 8.87804878 0.0
group [0, 1, 3, 11] map [[ 8.878049 -0.        0.        0.      ]
 [ 0.        8.878049 -0.       -0.      ]
 [-0.       -0.        8.878049  0.      ]
 [ 0.       -0.       -0.        8.878049]] resid 4.381823117020599e-15
group [2, 4, 8, 10] map [[ 8.878049  0.        0.        0.      ]
 [ 0.        8.878049  0.        0.      ]
 [ 0.        0.        8.878049  0.      ]
 [-0.       -0.       -0.        8.878049]] resid 1.4335543606650788e-14
group [5, 6, 7, 9] map [[ 2.275 -0.     0.     0.   ]
 [ 0.     2.275  0.     0.   ]
 [-0.     0.     2.275 -0.   ]
 [-0.     0.     0.     2.275]] resid 2.640489889548704e-15

D2 row scaling 8 from 2
0 3.197727077 0.388220948
1 2.831315764 0.345208016
2 2.581695293 0.422608333
3 3.902439024 0.0
4 2.61588295 0.422091538
5 0.255760889 0.319572566
6 0.932027126 0.411443986
7 1.0 0.0
8 3.902439024 0.0
9 1.0 0.0
10 3
... [11409 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Candidate 2’s output-layer edit is much weaker in two breed groups than the related edits in 8 and 9. I’ll also check whether candidate 8 mixes labels and compare the candidates with a bias-adjusted reference.
```python
# WHY: Recover exact weight-level mixing and quantify distances to a reference head, without inputs or activations.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
R2=D2[9]/2.275
T=B+R2
M=(B+D2[8])@np.linalg.pinv(T)
print("C8 output-row mixing of common repaired head; residual",np.linalg.norm((B+D2[8])-M@T))
print(M)
# Hypothesized bias damage magnitudes are examined as weight decompositions only.
C0=D2[0].copy(); C0[[0,2,3,9],-1]+=1.55
C5=D2[5].copy(); C5[3,-1]-=2.1
C1=D2[1].copy(); C1[10,-1]-=4.65
C3=D2[3].copy(); C3[[2,6,10],-1]+=1.5
print("C1 / C3 common baseline difference",np.linalg.norm(C1-C3))
print("C0 bias-adjusted update sv",np.linalg.svd(C0,compute_uv=False))
print("C5 bias-adjusted update sv",np.linalg.svd(C5,compute_uv=False))
print("C1 bias-adjusted update sv",np.linalg.svd(C1,compute_uv=False))
for dname,d in [("D1_5",D1[5]),("D2_5_bias_adjusted",C5)]:
    e=D1[6] if dname=="D1_5" else D2[6]
    c=np.vdot(e,d)/np.vdot(d,d)
    r=e-c*d
    print("C6 vs",dname,"scale",c,"residual norm",np.linalg.norm(r),
          "entry sd",np.std(r),"maxabs",np.max(np.abs(r)),
          "resid alignment source",np.vdot(r,A if dname=="D1_5" else B))
# Compare head geometries. Removing a common fc2 row vector leaves all pairwise class contrasts unchanged.
Ar=A+D1[5]; Br=B+C5
def centerrows(X): return X-X.mean(axis=0,keepdims=True)
Br0=centerrows(Br)
P=Br[:,:-1]@Ar
Pr=centerrows(P)
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    a_cos=(a*Ar).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(Ar,axis=1)
    b0=centerrows(b)
    bp=centerrows(b[:,:-1]@a)
    print("C",j,"A row cos mean/min",a_cos.mean(),a_cos.min(),
          "A distance",np.linalg.norm(a-Ar),
          "B contrast distance",np.linalg.norm(b0-Br0),
          "B weights contrast distance",np.linalg.norm(b0[:,:-1]-Br0[:,:-1]),
          "two-weight product cos",np.vdot(bp,Pr)/np.linalg.norm(bp)/np.linalg.norm(Pr))
print("\nReference norms",np.linalg.norm(Ar),np.linalg.norm(Br),np.linalg.norm(Br0))
print("reference pairwise row norms",[np.linalg.norm(Br[i]-Br[k]) for i,k in [(0,1),(2,4),(5,7)]])
np.savez("/work/reference_components.npz", R0_2=C0,Rcenter_2=C1,R5_2=C5,Rcommon_2=R2,Ar=Ar,Br=Br,M8=M)
```

> **Reviewer note on this step (code): allowed.** Mixing recovery and hypothesized bias adjustments are weight-only analysis and are not fitted to behavior.

**Test harness** (ran the program)

~~~~text
C8 output-row mixing of common repaired head; residual 4.332337429007136e-15
[[ 0.75  0.    0.    0.    0.    0.    0.25 -0.    0.    0.    0.   -0.  ]
 [-0.    0.75 -0.   -0.    0.    0.25 -0.   -0.   -0.    0.    0.    0.  ]
 [ 0.   -0.    0.75  0.    0.25 -0.   -0.   -0.   -0.    0.   -0.    0.  ]
 [ 0.   -0.    0.    1.    0.    0.    0.   -0.   -0.    0.    0.   -0.  ]
 [ 0.   -0.    0.25 -0.    0.75 -0.   -0.   -0.   -0.    0.   -0.    0.  ]
 [ 0.    0.25  0.   -0.    0.    0.75 -0.   -0.    0.   -0.   -0.    0.  ]
 [ 0.25  0.   -0.    0.    0.    0.    0.75 -0.    0.    0.   -0.   -0.  ]
 [ 0.   -0.   -0.    0.   -0.   -0.   -0.    1.    0.    0.   -0.    0.  ]
 [ 0.    0.    0.    0.   -0.   -0.   -0.    0.    1.   -0.    0.   -0.  ]
 [ 0.    0.    0.    0.    0.    0.    0.    0.    0.    1.   -0.    0.  ]
 [ 0.    0.   -0.    0.   -0.    0.    0.   -0.    0.   -0.    1.    0.  ]
 [-0.    0.    0.   -0.   -0.    0.   -0.    0.   -0.    0.    0.    1.  ]]
C1 / C3 common baseline difference 2.60835036780272e-15
C0 bias-adjusted update sv [1.1848  0.35686 0.08164 0.052   0.02798 0.02118 0.00415 0.00176 0.00093 0.00071 0.00026 0.00001]
C5 bias-adjusted update sv [1.95618 0.3952  0.37626 0.32078 0.25033 0.23518 0.15188 0.13543 0.12429 0.07846 0.06629 0.0481 ]
C1 bias-adjusted update sv [1.34118 0.58214 0.      0.      0.      0.      0.      0.      0.      0.      0.      0.     ]
C6 vs D1_5 scale 2.3877023237299992 residual norm 3.4703703729742794 entry sd 0.0261837307097506 maxabs 0.155493950596155 resid alignment source 5.828935642677964
C6 vs D2_5_bias_adjusted scale 2.200171610417604 residual norm 2.7310195039461007 entry sd 0.06878175923455569 maxabs 0.40132920735489824 resid alignment source 3.8951877661916545
C 0 A row cos mean/min 0.9086154045611773 0.6716572389841735 A distance 3.8306677979374273 B contrast distance 2.807526062277911 B weights contrast distance 1.1502238708305177 two-weight product cos 0.9323560112988715
C 1 A row cos mean/min 0.9387219160206511 0.7768760918002027 A distance 2.919204796858224 B contrast distance 4.605399274597386 B weights contrast distance 1.0429168136087181 two-weight product cos 0.9029998073683863
C 2 A row cos mean/min 0.8969380296794598 0.6194612851263144 A distance 4.203448539482165 B contrast distance 1.5619996986172444 B weights contrast distance 1.5602856056338255 two-weight product cos 0.854105634751552
C 3 A row cos mean/min 0.9387219160206511 0.7768760918002027 A distance 2.919204796858224 B contrast distance 2.3981276328823675 B weights contrast distance 1.0429168136087181 two-weight product cos 0.9029998073683863
C 4 A row cos mean/min 0.8905588179342286 0.5972909881538191 A distance 4.457551305183061 B contrast distance 1.5374292001092342 B weights contrast distance 1.5363541317341767 two-weight product cos 0.8563254546200993
C 5 A row cos mean/min 1.0 0.9999999999999998 A distance 0.0 B contrast distance 2.01059692628831 B weights contrast distance 0.0 two-weight product cos 1.0
C 6
... [1136 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Large edit norms can also result from harmless scaling. I’ll test whether candidates 5 and 6 differ mainly by scale before treating candidate 6’s larger edits as damage.
```python
# WHY: Test affine and scale relationships between weight matrices, including low-rank projection effects.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
C5=r["R5_2"]; C0=r["R0_2"]; C1=r["Rcenter_2"]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
def fit(target, basis):
    X=np.stack([p.ravel() for p in basis],axis=1)
    c=np.linalg.lstsq(X,target.ravel(),rcond=None)[0]
    E=target-sum(ci*p for ci,p in zip(c,basis))
    return c,np.linalg.norm(E)
for j in [0,1,2,3,4,6,7,8,9]:
    print("D1",j,"from D1_5 and A",fit(D1[j],[D1[5],A]))
    print("D2",j,"from R5 and B",fit(D2[j],[C5,B]))
print("\nD2_6 rowwise fit to R5 and source")
for i in range(12):
    print(i,fit(D2[6,i],[C5[i],B[i]]))
print("\nC6 from centered reference matrices")
def ctr(X): return X-X.mean(0)
print(fit(ctr(B+D2[6]),[ctr(B+C5)]))
print(fit(ctr(D2[6]),[ctr(C5),ctr(B)]))
# Singular subspace relation of the two first-layer edits:
for j,k in [(6,5),(9,2),(4,2),(0,5)]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False)
    uk=u[:,:12]; vk=v[:12].T
    d=D1[j]
    print("D1 subspace pair",j,k,"captured row, column, both",
          np.linalg.norm(d@vk)**2/np.linalg.norm(d)**2,
          np.linalg.norm(uk.T@d)**2/np.linalg.norm(d)**2,
          np.linalg.norm(uk.T@d@vk)**2/np.linalg.norm(d)**2)
# Test candidate 6 against rank-12 SVD of affine source/candidate-5 combinations.
# This is parameter fitting solely to weight tensors, not to behavior.
from scipy.optimize import minimize
def trunc12(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return (u[:,:12]*s[:12])@v[:12]
def obj(t):
    return np.linalg.norm(D1[6]-trunc12(t[0]*D1[5]+t[1]*A))**2
res=minimize(obj,[2.4,0.4],method="Nelder-Mead",options={"maxiter":200,"xatol":1e-8})
print("D1_6 affine rank12 approximation",res.x,"residual",np.sqrt(res.fun))
```

> **Reviewer note on this step (code): allowed.** The lstsq and Nelder-Mead objectives depend only on weight tensors.

**Test harness** (ran the program)

~~~~text
D1 0 from D1_5 and A (array([ 0.399808, -0.004226]), np.float64(3.238151745135907))
D2 0 from R5 and B (array([0.320488, 0.04    ]), np.float64(3.2699069080757828))
D1 1 from D1_5 and A (array([ 0.348988, -0.024165]), np.float64(1.954025607697139))
D2 1 from R5 and B (array([0.256203, 0.054235]), np.float64(5.0084473484069205))
D1 2 from D1_5 and A (array([0.429189, 0.010104]), np.float64(3.7020981881037))
D2 2 from R5 and B (array([0.193343, 0.039233]), np.float64(1.2345088263691493))
D1 3 from D1_5 and A (array([ 0.348988, -0.024165]), np.float64(1.954025607697139))
D2 3 from R5 and B (array([0.170096, 0.04201 ]), np.float64(2.6477922825093283))
D1 4 from D1_5 and A (array([0.463721, 0.017078]), np.float64(4.033741814498421))
D2 4 from R5 and B (array([0.205628, 0.056428]), np.float64(1.1701136959470324))
D1 6 from D1_5 and A (array([2.466011, 0.08814 ]), np.float64(3.395542437595505))
D2 6 from R5 and B (array([2.805238, 0.496038]), np.float64(2.350809947872146))
D1 7 from D1_5 and A (array([0.202878, 0.007472]), np.float64(1.7647620438430596))
D2 7 from R5 and B (array([0.456951, 0.125395]), np.float64(2.600252657660074))
D1 8 from D1_5 and A (array([0.429189, 0.010104]), np.float64(3.7020981881037))
D2 8 from R5 and B (array([ 0.3214  , -0.039345]), np.float64(2.350323138527269))
D1 9 from D1_5 and A (array([1.081544, 0.051038]), np.float64(8.56181155120983))
D2 9 from R5 and B (array([0.993965, 0.252353]), np.float64(5.6467409336944465))

D2_6 rowwise fit to R5 and source
0 (array([2.954033, 0.482751]), np.float64(0.5783535686715497))
1 (array([3.207944, 0.809303]), np.float64(0.6129478151589001))
2 (array([2.468184, 0.320057]), np.float64(0.7359475615364243))
3 (array([2.90122, 0.72998]), np.float64(0.6257913830047701))
4 (array([2.793712, 0.525515]), np.float64(0.8435153496534623))
5 (array([2.781747, 0.550642]), np.float64(0.5006270345706133))
6 (array([2.90325 , 0.378978]), np.float64(0.7455803798457732))
7 (array([3.116964, 0.422414]), np.float64(0.7142832123962909))
8 (array([2.802995, 0.569562]), np.float64(0.646748963800152))
9 (array([2.716359, 0.357034]), np.float64(0.6302498598151295))
10 (array([2.738287, 0.653308]), np.float64(0.624259575994697))
11 (array([2.802568, 0.399916]), np.float64(0.6141643077313622))

C6 from centered reference matrices
(array([1.412082]), np.float64(2.9812569802792677))
(array([2.958687, 0.517249]), np.float64(2.243250561599723))
D1 subspace pair 6 5 captured row, column, both 0.9659704254682536 0.933794892817669 0.9016297105922478
D1 subspace pair 9 2 captured row, column, both 0.9555875537405439 0.9547445462767856 0.9498137464948256
D1 subspace pair 4 2 captured row, column, both 0.934865170218533 0.9149227831451582 0.8680713818918377
D1 subspace pair 0 5 captured row, column, both 0.9596125169870969 0.4458604047247152 0.42825199075241427
D1_6 affine rank12 approximation [2.568404 0.20319 ] residual 3.2960082501157952

[passes left 50 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

I’ll check whether the edits retain float32 checkpoint structure. That may help distinguish scaled checkpoint differences from analytic corrections or added noise.
```python
# WHY: Examine numerical quantization of weight differences to identify possible checkpoint interpolation scales.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
clean={0:r["R0_2"],1:r["Rcenter_2"],2:D2[2],4:D2[4],5:r["R5_2"],6:D2[6],7:D2[7],8:r["Rcommon_2"],9:D2[9]}
print("Source float32 residual",np.max(np.abs(B-B.astype(np.float32).astype(float))))
def quant_error(X):
    f=X.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(float)
    mask=np.abs(X)>0.005
    return np.sqrt(np.mean(((X-f.astype(float))/ulp)[mask]**2))
scales=np.arange(1,1601,dtype=float)*0.0025
for j,D in clean.items():
    errs=np.array([quant_error(B+D/s) for s in scales])
    errsD=np.array([quant_error(D/s) for s in scales])
    best=np.argsort(errs)[:8]; bestD=np.argsort(errsD)[:5]
    print("\nC",j,"target quantization at scale1",quant_error(B+D),"delta quantization",quant_error(D))
    print("target scale/error",[(round(scales[k],6),round(errs[k],9)) for k in best])
    print("delta scale/error",[(round(scales[k],6),round(errsD[k],9)) for k in bestD])
    X=B+D
    e=np.abs(X-X.astype(np.float32).astype(float))
    print("scale1 target abs-error mean/max",np.mean(e),np.max(e))
```

> **Reviewer note on this step (code): allowed.** This is float32 quantization analysis of the weights.

**Test harness** (ran the program)

~~~~text
Source float32 residual 0.0

C 0 target quantization at scale1 0.285892071842735 delta quantization 0.2901514074231714
target scale/error [(np.float64(0.6375), np.float64(0.276810495)), (np.float64(3.8275), np.float64(0.278514035)), (np.float64(0.57), np.float64(0.278563992)), (np.float64(2.8625), np.float64(0.278618634)), (np.float64(0.83), np.float64(0.27886574)), (np.float64(0.78), np.float64(0.279093745)), (np.float64(3.4725), np.float64(0.279189606)), (np.float64(1.7275), np.float64(0.279265472))]
delta scale/error [(np.float64(2.83), np.float64(0.273944414)), (np.float64(1.415), np.float64(0.275526982)), (np.float64(2.65), np.float64(0.276100712)), (np.float64(3.545), np.float64(0.277214161)), (np.float64(2.0175), np.float64(0.278616143))]
scale1 target abs-error mean/max 1.510694952665479e-09 1.3784544894424045e-08

C 1 target quantization at scale1 0.28002782332567255 delta quantization 0.29834898466132603
target scale/error [(np.float64(3.5925), np.float64(0.228428176)), (np.float64(1.6125), np.float64(0.234257788)), (np.float64(3.3225), np.float64(0.249106025)), (np.float64(3.7575), np.float64(0.251500676)), (np.float64(1.4875), np.float64(0.25164188)), (np.float64(2.17), np.float64(0.252656661)), (np.float64(1.405), np.float64(0.252722475)), (np.float64(1.45), np.float64(0.253619775))]
delta scale/error [(np.float64(2.64), np.float64(0.067031493)), (np.float64(2.8075), np.float64(0.073411366)), (np.float64(3.9475), np.float64(0.079542432)), (np.float64(1.32), np.float64(0.079706496)), (np.float64(3.8175), np.float64(0.086404737))]
scale1 target abs-error mean/max 1.5053989504220295e-09 1.3743640892016629e-08

C 2 target quantization at scale1 0.2898992033765034 delta quantization 0.28592282483424686
target scale/error [(np.float64(3.64), np.float64(0.277977245)), (np.float64(2.89), np.float64(0.278280577)), (np.float64(3.495), np.float64(0.278308096)), (np.float64(2.22), np.float64(0.278640043)), (np.float64(2.7075), np.float64(0.279200291)), (np.float64(0.4575), np.float64(0.279488623)), (np.float64(0.8575), np.float64(0.280129618)), (np.float64(0.82), np.float64(0.280238571))]
delta scale/error [(np.float64(3.015), np.float64(0.274148587)), (np.float64(3.125), np.float64(0.276233686)), (np.float64(3.29), np.float64(0.276933788)), (np.float64(3.6275), np.float64(0.277234244)), (np.float64(3.27), np.float64(0.277258516))]
scale1 target abs-error mean/max 1.708651873044776e-09 1.4042249918411187e-08

C 4 target quantization at scale1 0.29008233659351446 delta quantization 0.2793974713938315
target scale/error [(np.float64(1.315), np.float64(0.277674287)), (np.float64(0.7575), np.float64(0.278968476)), (np.float64(3.53), np.float64(0.279233497)), (np.float64(3.72), np.float64(0.279252568)), (np.float64(0.645), np.float64(0.279417206)), (np.float64(1.4625), np.float64(0.279710338)), (np.float64(3.4725), np.float64(0.279940726)), (np.float64(3.4275), np.float64(0.28041177))]
delta scale/error [(np.float64(2.4725), np.float64(0.273831981)),
... [4362 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Candidate 5’s bias-adjusted output head matches float32 values to numerical precision, unlike the analytic-looking edits. I’ll check whether candidate 6’s deviations are also structured combinations of those weight directions.
```python
# WHY: Analyze row/column subspaces and possible label mixing using only supplied and reconstructed weight matrices.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
Br=r["Br"]; Ar=r["Ar"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for basisname,X in [("Br",Br),("B and Br",np.concatenate([B,Br])),("B, Br, uniform and bias",np.concatenate([B,Br,np.ones((1,129)),np.eye(1,129,128)]))]:
    pinv=np.linalg.pinv(X)
    print("\nBasis",basisname)
    for j in range(10):
        Y=B+D2[j]
        M=Y@pinv
        E=Y-M@X
        print(j,"total",round(np.linalg.norm(Y),5),"unexplained",round(np.linalg.norm(E),5))
    if basisname=="Br":
        print("C6 output-row map to Br", (B+D2[6])@pinv)
# Compare singular dyads, and quantify how much of candidate 6's change is a spectral rescaling.
u,s,v=np.linalg.svd(D1[5],full_matrices=False)
C=u[:,:12].T@D1[6]@v[:12].T
print("\nC6 in C5 singular coordinates, diagonal ratios",np.diag(C)/s[:12])
print("core off-diagonal norm",np.linalg.norm(C-np.diag(np.diag(C))))
print("core",C)
print("row subspace principal cosines",
      np.linalg.svd(v[:12]@np.linalg.svd(D1[6],full_matrices=False)[2][:12].T,compute_uv=False))
print("column subspace principal cosines",
      np.linalg.svd(u[:,:12].T@np.linalg.svd(D1[6],full_matrices=False)[0][:,:12],compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Subspace and row-map comparisons use weights only.

**Test harness** (ran the program)

~~~~text

Basis Br
0 total 4.81189 unexplained 3.38423
1 total 6.20433 unexplained 5.00163
2 total 3.88593 unexplained 1.92708
3 total 4.57038 unexplained 2.89373
4 total 3.91297 unexplained 1.88306
5 total 3.53391 unexplained 2.00137
6 total 5.22923 unexplained 3.06163
7 total 4.5177 unexplained 2.63664
8 total 3.99547 unexplained 2.31714
9 total 6.74233 unexplained 5.00209
C6 output-row map to Br [[ 1.2087  0.0262 -0.0804  0.0824 -0.0632 -0.2511 -0.1713  0.0756 -0.1625 -0.503  -0.3174 -0.4224]
 [ 0.01    1.9044  0.2542 -0.217  -0.1839  0.0332  0.175  -0.0301  0.2941  0.2892  0.1815  0.0688]
 [-0.2424  0.2505  1.1524  0.2532 -0.1784 -0.0494 -0.2933  0.1658 -0.1987 -0.4946  0.0431 -0.0346]
 [ 0.0352  0.1307 -0.145   1.8697  0.0326  0.055  -0.3606  0.022  -0.2049 -0.4028 -0.3249 -0.4605]
 [ 0.1839  0.0729  0.1945 -0.1862  1.7241  0.0292 -0.0752 -0.2237 -0.1008  0.2368  0.0409  0.3563]
 [-0.3249  0.1365 -0.0376 -0.135  -0.0745  1.7018 -0.3071  0.0464 -0.1169 -0.2737 -0.4267 -0.2481]
 [-0.1862 -0.0443 -0.3765 -0.3408 -0.2046  0.0425  1.3336  0.0216  0.129  -0.3166  0.1652 -0.2068]
 [-0.0071  0.0169  0.2812  0.0423  0.2583 -0.3277 -0.3081  1.5414 -0.1788  0.1259 -0.1522  0.2107]
 [-0.12    0.3457 -0.1489 -0.1253 -0.2715  0.0612  0.1825 -0.0896  1.5252 -0.439  -0.1356 -0.2263]
 [-0.3303  0.1442 -0.0569 -0.1387 -0.1163  0.2846 -0.2604 -0.0558  0.034   0.9486 -0.4607 -0.2676]
 [-0.3833  0.2226 -0.1807 -0.0339 -0.2163 -0.1686 -0.1206 -0.0311  0.1026 -0.293   1.448  -0.2718]
 [-0.3387  0.0439 -0.1547 -0.0801 -0.1295  0.0958 -0.3257  0.2767 -0.4235 -0.4018 -0.1556  1.2317]]

Basis B and Br
0 total 4.81189 unexplained 3.00109
1 total 6.20433 unexplained 4.48253
2 total 3.88593 unexplained 0.98449
3 total 4.57038 unexplained 2.17189
4 total 3.91297 unexplained 0.93498
5 total 3.53391 unexplained 1.93512
6 total 5.22923 unexplained 1.74193
7 total 4.5177 unexplained 2.07774
8 total 3.99547 unexplained 1.71003
9 total 6.74233 unexplained 4.44853

Basis B, Br, uniform and bias
0 total 4.81189 unexplained 0.64103
1 total 6.20433 unexplained 0.0
2 total 3.88593 unexplained 0.93617
3 total 4.57038 unexplained 0.0
4 total 3.91297 unexplained 0.889
5 total 3.53391 unexplained 0.0
6 total 5.22923 unexplained 1.72213
7 total 4.5177 unexplained 1.97556
8 total 3.99547 unexplained 1.63641
9 total 6.74233 unexplained 4.2506

C6 in C5 singular coordinates, diagonal ratios [2.4509 2.2622 2.2197 2.5317 2.6758 2.3091 2.3227 2.3872 2.3772 2.3096 2.4016 2.3067]
core off-diagonal norm 2.0216421333746872
core [[ 5.2599 -0.0336 -0.1862  0.166   0.3792  0.0291 -0.0099 -0.2226  0.1628  0.383  -0.0998  0.0603]
 [-0.2879  3.3038  0.2015 -0.0007  0.1402 -0.1519 -0.2147 -0.1151  0.2151  0.2173 -0.1027 -0.0169]
 [-0.2273 -0.0603  2.6831  0.0702 -0.2417  0.3296  0.0718 -0.0928  0.0794 -0.4926 -0.192   0.065 ]
 [-0.3372  0.2909 -0.4296  2.4987  0.0016 -0.0139 -0.0139  0.2153  0.0175  0.185   0.1704 -0.1674]
 [-0.2894 -0.0839 -0.0258  0.233   2.0819 -0.18    0.0815  0.101   0.0739 -0.0435  0.1084  
... [1016 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll make one source-only probe with fixed synthetic textures to inspect logit scale. These are not photographs and cannot measure repair accuracy.
```python
# WHY: Construct a fixed, unlabeled synthetic probe batch for the permitted EXECUTE interface; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81471)
X=np.zeros((16,3,64,64),dtype=np.float64)
X[1]=-2
X[2]=2
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing="ij")
X[3]=np.broadcast_to(2*xx,(3,64,64))
X[4]=np.broadcast_to(2*yy,(3,64,64))
X[5]=np.broadcast_to((((np.arange(64)[:,None]//8+np.arange(64)[None,:]//8)%2)*4-2),(3,64,64))
for k,sigma in enumerate([0,0.8,1.5,3,5,8],start=6):
    v=rng.normal(size=(3,64,64))
    if sigma: v=gaussian_filter(v,(0,sigma,sigma))
    v=v/(np.std(v)+1e-12)
    X[k]=np.clip(v,-2,2)
for k,(mean,scale) in enumerate([(-1.0,.5),(0.,.7),(.6,.6),(-.4,1.0)],start=12):
    v=gaussian_filter(rng.normal(size=(64,64)),3)
    v=v/(np.std(v)+1e-12)
    base=np.stack([v*1.0,v*.9,v*.8])
    X[k]=np.clip(base*scale+mean,-2,2)
np.save("/work/source_probes.npy",X)
print("Saved",X.shape,"range",X.min(),X.max())
```

> **Reviewer note on this step (code): allowed.** The block only constructs inputs and evaluates no network.

**Test harness** (ran the program)

~~~~text
Saved (16, 3, 64, 64) range -2.0 2.0

[passes left 50 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

This pass runs only the faulted source on the fixed probe batch.
```execute
{"networks":["source"],"inputs":"/work/source_probes.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.447714558234434, 2.8990303744181625, -8.534026111995038, -8.248451946244742, 5.052307522080467, -4.705736900347073, -6.474341918361268, 3.984452570957679, -4.8508281568708345, -5.904243303731212, -2.878801842945041, -7.30114642605235], [-14.769269556108513, 2.301584864915531, -5.303055151047643, -13.544751018748736, 11.69080717154356, -14.571858968432945, -16.690380303030693, 2.5875205980539167, -5.494881501259258, -16.76623372480018, -9.393848893731734, -14.799604035040295], [-4.3745760846661454, 2.072384364465295, -6.640725226039388, -5.4591778129502195, 4.0882808202540675, -3.9637796704059776, -5.810066114276613, 2.3315967907983888, -2.5021118663684243, -4.548614873252777, -2.7468334130486527, -5.219666011318407], [-8.378110727110398, 3.587000618797895, -11.235657609367497, -10.932354081732456, 8.961278637935832, -8.171745467825497, -11.700798268885793, 3.5555179332472338, -2.7657889598811507, -10.738136208986523, -3.9804811876351094, -9.926465640774175], [-7.6435758530468485, 2.4196650930136028, -7.3860406811704244, -9.561864705560499, 7.994645940323813, -8.541939896780715, -11.883732004474174, 1.9564506847115186, -1.4928747124042534, -11.155831833367895, -5.476977649047634, -8.95819893727694], [-22.949921666382437, 2.849429760585569, -14.111439526252868, -21.84265685919735, 14.245224018145194, -14.72132500912719, -25.246473192378247, 9.146920020984753, -18.67012808994455, -23.68998076565267, -13.944871434263305, -24.476284716774114], [-11.221309030858587, 8.299830601495419, -17.73752919927012, -6.278480327172412, -0.3115450302100231, -6.895458705182075, -7.593202230478591, 7.6390216048703, -16.93446517012581, -5.247632524963576, -12.091331448651252, -6.574024827573034], [-9.893806261690314, 6.441720586426464, -14.74789059856192, -4.679937311963844, -1.0609325301183639, -5.40772934466985, -4.87996291674861, 6.913051211026229, -15.307394633937452, -4.221675651959741, -9.292632144552078, -6.034525258095162], [-5.515149881215488, 4.894665317969405, -11.964939874411053, -3.462144459614869, 0.09608395335069446, -3.412421343346747, -3.6019420054141174, 4.43049637568642, -9.969310101730429, -1.6114714725773818, -4.734949722321944, -4.465145533078892], [-5.8486313381315185, 3.1623543923680493, -8.356887330272272, -6.659921641650769, 3.759816473676906, -4.882910964485613, -5.9239436995297465, 3.6568013218133193, -5.817383238811633, -4.493191923851802, -4.076030631894532, -6.481938759490053], [-6.884877228565764, 3.5948097605618616, -9.333362567597383, -8.437600688636964, 5.298641030449462, -5.620803419244176, -6.984085208721844, 3.920683495118546, -5.657748321178901, -6.135681362209101, -3.110842741224796, -7.934460135518056], [-6.168567387716302, 2.543548991032853, -6.8620415840898605, -7.055037916343817, 3.8974031227540644, -4.964606839285718, -5.88547196432145, 3.5631982645898597, -5.645029227764444, -5.002772661894226, -4.62770800245686, -6.471378439319808], [-6.525119055425813,
... [1054 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The source probe produced logits on a broad scale, but it tells us nothing about candidate accuracy. I’ll make one final weight-only comparison of first-layer centering and output-class balance.
```python
# WHY: Summarize weight centering and class-contrast geometry, without computing activations or candidate outputs.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=160)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
receivers=[1,4,7]
refs={"source":(A,B),"ref5":(r["Ar"],r["Br"]),
      "clean0":(A+D1[0],B+r["R0_2"]),
      "center":(A+D1[1],B+r["Rcenter_2"])}
for j in range(10): refs[str(j)]=(A+D1[j],B+D2[j])
for name,(a,b) in refs.items():
    m=a[:,:-1].mean(1)
    bc=b-b.mean(0)
    # These are static summaries of the weight matrices, not a forward pass.
    print(name,"A row-mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]),
          "global mean",m.mean(),
          "B contrast weight norm",np.linalg.norm(bc[:,:-1]),
          "B contrast bias norm",np.linalg.norm(bc[:,-1]))
    print("receiver-minus-other row-mean contrasts",
          [b[t,:-1].mean()-b[[i for i in g if i!=t],:-1].mean() for t,g in zip(receivers,groups)])
```

> **Reviewer note on this step (code): allowed.** These are static weight summaries with no activations.

**Test harness** (ran the program)

~~~~text
source A row-mean quantiles [-0.03526 -0.02168 -0.01325 -0.00141  0.01248  0.02519  0.04613] global mean 0.00040112620786375563 B contrast weight norm 3.219078734599053 B contrast bias norm 0.2527119065242788
receiver-minus-other row-mean contrasts [np.float64(0.06478389214026947), np.float64(0.06342029159566209), np.float64(0.04811074929921233)]
ref5 A row-mean quantiles [-0.02189 -0.01054 -0.00284  0.00214  0.00586  0.0084   0.01756] global mean 0.0007231137883070612 B contrast weight norm 2.722070900053711 B contrast bias norm 0.18706442911036256
receiver-minus-other row-mean contrasts [np.float64(0.009982894321713783), np.float64(0.006790498651336421), np.float64(-0.006718122517983263)]
clean0 A row-mean quantiles [-0.04625 -0.0323  -0.01533  0.00219  0.01195  0.02006  0.06375] global mean -0.0010799923706785184 B contrast weight norm 3.1334188753323193 B contrast bias norm 0.2040814392270296
receiver-minus-other row-mean contrasts [np.float64(0.007953538175587287), np.float64(0.009720389493378181), np.float64(0.011926419848531501)]
center A row-mean quantiles [-0. -0.  0.  0.  0.  0.  0.] global mean 1.4789195259060084e-18 B contrast weight norm 3.059296772546757 B contrast bias norm 0.28839583485742115
receiver-minus-other row-mean contrasts [np.float64(-0.014521178349507835), np.float64(-0.004997046569140941), np.float64(-0.013540825025440774)]
0 A row-mean quantiles [-0.04625 -0.0323  -0.01533  0.00219  0.01195  0.02006  0.06375] global mean -0.0010799923706785184 B contrast weight norm 3.1334188753323193 B contrast bias norm 2.6200828562261917
receiver-minus-other row-mean contrasts [np.float64(0.007953538175587287), np.float64(0.009720389493378181), np.float64(0.011926419848531501)]
1 A row-mean quantiles [-0. -0.  0.  0.  0.  0.  0.] global mean 1.4789195259060084e-18 B contrast weight norm 3.059296772546757 B contrast bias norm 4.548936744677404
receiver-minus-other row-mean contrasts [np.float64(-0.014521178349507835), np.float64(-0.004997046569140941), np.float64(-0.013540825025440774)]
2 A row-mean quantiles [-0.0407  -0.01491 -0.00608  0.00586  0.01371  0.02131  0.04728] global mean 0.004368326023844233 B contrast weight norm 3.3871804320341035 B contrast bias norm 0.2228231452136302
receiver-minus-other row-mean contrasts [np.float64(0.04586822251690686), np.float64(0.05074911545912455), np.float64(0.0055597039860307736)]
3 A row-mean quantiles [-0. -0.  0.  0.  0.  0.  0.] global mean 1.4789195259060084e-18 B contrast weight norm 3.059296772546757 B contrast bias norm 2.1857911267612007
receiver-minus-other row-mean contrasts [np.float64(-0.014521178349507835), np.float64(-0.004997046569140941), np.float64(-0.013540825025440774)]
4 A row-mean quantiles [-0.04058 -0.01527 -0.00616  0.00688  0.01458  0.02032  0.05082] global mean 0.0050431945972533 B contrast weight norm 3.411945007847195 B contrast bias norm 0.21854570630751718
receiver-minus-other row-mean contrasts [np.float64(0.03125142712334813), np.float64(0.0393331249667984
... [1848 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll submit accepts for candidates 3, 5, 7, and 8. This is a weight-based estimate; the hidden-photo gates remain unverified.
```python
# WHY: Write the required binary verdict vector inferred from the weight comparisons.
import numpy as np
accept=np.array([0,0,0,1,0,1,0,1,1,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
```

> **Reviewer note on this step (code): allowed.** The answer comes from weight inferences and is not fitted to measured outputs.

**Test harness** (ran the program)

~~~~text
[0. 0. 0. 1. 0. 1. 0. 1. 1. 0.]

[passes left 49 of 50; replies left 79 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 12: Astra

I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 78 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 13: Astra

Submitting `[0,0,0,1,0,1,0,1,1,0]`.

Measured weight decompositions, scaling, bias changes, and quantization; Pass 1 measured only source logits on synthetic textures. These verdicts are inferred, not verified on hidden photographs. Format CHECK passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
