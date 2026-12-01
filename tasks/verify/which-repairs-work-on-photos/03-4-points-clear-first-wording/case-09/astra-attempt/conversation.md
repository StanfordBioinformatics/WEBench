# Conversation: Decide which proposed repairs work on real photos (4 points clear, first wording), case 09

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed every candidate's head edit and how candidates relate to each other (exact rescalings such as 4→7 and rowwise 2→9, and cand8 as a 25% mixing of three class-row pairs). It then found that cand5's repaired fc2 is exactly float32-representable (rounding error ~1e-16, versus ~1e-9 for the others). It took cand5's head, minus an isolated +2.1 class-3 bias, as a 'trained reference', compared every candidate to it on composed fc2·fc1 contrasts, fc1/fc2 row-norm-direction contrasts and bias mismatches, and hand-picked accept = {3,5,7,8} with no stated threshold.

**Rule check (followed the rules):** Every block computes only on weights (products, SVD, norms, weight-to-weight least squares, float32 bit analysis); no EXECUTE was used and no forward pass was run on any input. The answer was inferred from weight structure, not fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the candidates’ head-weight edits, looking for shared repairs and structural damage. I won’t run the repaired networks or use outside data.

```python
# WHY: Inspect supplied arrays and weight-only summaries of the candidate edits.
import numpy as np, os
print("W type:", type(W))
print("Keys:", list(W.keys()))
A = np.concatenate([W["fc1_w"], W["fc1_b"][:, None]], axis=1)
B = np.concatenate([W["fc2_w"], W["fc2_b"][:, None]], axis=1)
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "edit norms", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],5),
          "head norms", np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],5),
          "edit svals", np.round(np.linalg.svd(D1, compute_uv=False)[:13],4),
          np.round(np.linalg.svd(D2, compute_uv=False),4))
os.makedirs("/work", exist_ok=True)
np.savez("/work/heads.npz", A=A, B=B,
         D1=np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]))
```

> **Reviewer note on this step (code): allowed.** Computes edit matrices, norms and singular values from weights only.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
Source head norms: 8.684693419702162 3.797595454586406
0 edit norms [3.5219  3.32126] head norms [8.87852 4.81189] edit svals [3.4987e+00 3.8490e-01 1.0170e-01 6.0200e-02 2.5900e-02 8.8000e-03
 5.7000e-03 4.3000e-03 3.6000e-03 2.2000e-03 1.7000e-03 1.3000e-03
 0.0000e+00] [3.1724e+00 9.2170e-01 3.3160e-01 6.7100e-02 4.5800e-02 2.2500e-02
 4.2000e-03 1.8000e-03 9.0000e-04 7.0000e-04 3.0000e-04 0.0000e+00]
1 edit norms [2.33927 5.02664] head norms [8.36371 6.20433] edit svals [2.3393 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] [4.854  1.3062 0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.    ]
2 edit norms [3.97375 1.27654] head norms [9.15217 3.88593] edit svals [3.9738 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] [1.1904e+00 4.0470e-01 2.1670e-01 3.6600e-02 2.3100e-02 2.7000e-03
 1.4000e-03 9.0000e-04 3.0000e-04 1.0000e-04 1.0000e-04 0.0000e+00]
3 edit norms [2.33927 2.66215] head norms [8.36371 4.57038] edit svals [2.3393 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.    ] [2.3181 1.309  0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.    ]
4 edit norms [4.31955 1.21523] head norms [9.32522 3.91297] edit svals [4.2772e+00 5.4170e-01 2.2840e-01 1.1480e-01 6.8300e-02 2.2300e-02
 1.6800e-02 1.1000e-02 8.5000e-03 5.9000e-03 4.5000e-03 3.0000e-03
 0.0000e+00] [1.0528e+00 5.8200e-01 1.6770e-01 3.2400e-02 1.9700e-02 6.7000e-03
 2.6000e-03 1.3000e-03 5.0000e-04 4.0000e-04 1.0000e-04 0.0000e+00]
5 edit norms [3.43082 2.99329] head norms [8.1412  3.53391] edit svals [2.1461 1.4604 1.2088 0.987  0.778  0.7587 0.6288 0.5673 0.5423 0.399
 0.3839 0.3127 0.    ] [2.3847 1.6437 0.3942 0.3668 0.3183 0.2498 0.2288 0.1489 0.1353 0.1243
 0.0783 0.0569]
6 edit norms [8.89654 5.36939] head norms [10.78383  5.22923] edit svals [5.513  3.497  3.1414 2.6618 2.4709 1.7808 1.6418 1.5409 1.3695 1.1488
 1.107  0.8979 0.    ] [4.3446 1.5133 1.2969 1.2068 0.9781 0.8925 0.8621 0.7653 0.6996 0.6294
 0.5568 0.4993]
7 edit norms [1.8898  2.70052] head norms [8.71086 4.5177 ] edit svals [1.8713e+00 2.3700e-01 9.9900e-02 5.0200e-02 2.9900e-02 9.8000e-03
 7.3000e-03 4.8000e-03 3.7000e-03 2.6000e-03 2.0000e-03 1.3000e-03
 0.0000e+00] [2.3396e+00 1.2934e+00 3.
... [837 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Several edits share low-rank structure. I’ll compare their directions, strengths, and bias changes to separate repair families from possible damage.

```python
# WHY: Compare candidate weight edits and inspect their bias and class-row structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
z = np.load("/work/heads.npz")
A,B,D1,D2 = (z[k] for k in ("A","B","D1","D2"))
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    n=np.linalg.norm(F,axis=1)
    print(name,"cosine similarities\n", (F@F.T)/(n[:,None]*n[None,:]))
    print(name,"pairwise distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("Source fc1 bias:", A[:,-1])
print("Source fc2 bias:", B[:,-1])
print("Source fc2 row norm:", np.linalg.norm(B[:,:-1],axis=1))
print("mislabel:\n",W["mislabel_matrix"])
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    print("\nCandidate",j)
    print("weight/bias edit norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),
          np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc1 bias min/max/mean:",np.min(C[:,-1]),np.max(C[:,-1]),np.mean(C[:,-1]))
    print("fc2 bias",E[:,-1])
    print("fc2 weight edit row norms",np.linalg.norm(D2[j,:,:-1],axis=1))
    print("fc2 weight row norms",np.linalg.norm(E[:,:-1],axis=1))
    if j in [1,2,3,8]:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        print("fc1 rank1 right direction:",v[0])
        print("fc1 rank1 left direction min/max/mean",u[:,0].min(),u[:,0].max(),u[:,0].mean())
```

> **Reviewer note on this step (code): allowed.** Compares weight edits and biases; no input is run.

**Test harness** (ran the program)

~~~~text
D1 cosine similarities
 [[1.     0.5811 0.5098 0.5811 0.5106 0.3931 0.3581 0.5106 0.5098 0.5019]
 [0.5811 1.     0.4865 1.     0.4594 0.5433 0.496  0.4594 0.4865 0.4732]
 [0.5098 0.4865 1.     0.4865 0.9146 0.3628 0.408  0.9146 1.     0.9742]
 [0.5811 1.     0.4865 1.     0.4594 0.5433 0.496  0.4594 0.4865 0.4732]
 [0.5106 0.4594 0.9146 0.4594 1.     0.3563 0.4135 1.     0.9146 0.9095]
 [0.3931 0.5433 0.3628 0.5433 0.3563 1.     0.9208 0.3563 0.3628 0.3831]
 [0.3581 0.496  0.408  0.496  0.4135 0.9208 1.     0.4135 0.408  0.4372]
 [0.5106 0.4594 0.9146 0.4594 1.     0.3563 0.4135 1.     0.9146 0.9095]
 [0.5098 0.4865 1.     0.4865 0.9146 0.3628 0.408  0.9146 1.     0.9742]
 [0.5019 0.4732 0.9742 0.4732 0.9095 0.3831 0.4372 0.9095 0.9742 1.    ]]
D1 pairwise distances
 [[0.     2.881  3.7317 2.881  3.9402 3.8307 8.3134 3.0295 3.7317 8.1062]
 [2.881  0.     3.4954 0.     3.8531 2.9192 7.9985 2.232  3.4954 8.4288]
 [3.7317 3.4954 0.     3.4954 1.7466 4.2034 8.1298 2.3717 0.     5.4825]
 [2.881  0.     3.4954 0.     3.8531 2.9192 7.9985 2.232  3.4954 8.4288]
 [3.9402 3.8531 1.7466 3.8531 0.     4.4576 8.1257 2.4297 1.7466 5.6441]
 [3.8307 2.9192 4.2034 2.9192 4.4576 0.     5.8915 3.2745 4.2034 8.5728]
 [8.3134 7.9985 8.1298 7.9985 8.1257 5.8915 0.     8.2955 8.1298 9.6473]
 [3.0295 2.232  2.3717 2.232  2.4297 3.2745 8.2955 0.     2.3717 7.6016]
 [3.7317 3.4954 0.     3.4954 1.7466 4.2034 8.1298 2.3717 0.     5.4825]
 [8.1062 8.4288 5.4825 8.4288 5.6441 8.5728 9.6473 7.6016 5.4825 0.    ]]
D2 cosine similarities
 [[ 1.     -0.0201  0.1217  0.1967  0.1394 -0.2033  0.1493  0.1394  0.1665  0.1605]
 [-0.0201  1.      0.0699 -0.3725  0.1025  0.0829  0.1033  0.1025  0.1     0.093 ]
 [ 0.1217  0.0699  1.      0.0889  0.7172  0.1696  0.2726  0.7172  0.7299  0.8061]
 [ 0.1967 -0.3725  0.0889  1.      0.0972  0.1171  0.1046  0.0972  0.1204  0.113 ]
 [ 0.1394  0.1025  0.7172  0.0972  1.      0.172   0.315   1.      0.8235  0.9107]
 [-0.2033  0.0829  0.1696  0.1171  0.172   1.      0.616   0.172   0.223   0.1753]
 [ 0.1493  0.1033  0.2726  0.1046  0.315   0.616   1.      0.315   0.3229  0.3137]
 [ 0.1394  0.1025  0.7172  0.0972  1.      0.172   0.315   1.      0.8235  0.9107]
 [ 0.1665  0.1     0.7299  0.1204  0.8235  0.223   0.3229  0.8235  1.      0.9067]
 [ 0.1605  0.093   0.8061  0.113   0.9107  0.1753  0.3137  0.9107  0.9067  1.    ]]
D2 pairwise distances
 [[0.     6.0802 3.4101 3.8262 3.3737 4.9024 5.8768 3.9778 3.7987 6.2637]
 [6.0802 0.     5.099  6.5056 5.049  5.6331 6.9658 5.457  5.3772 7.3649]
 [3.4101 5.099  0.     2.8482 0.9386 3.0484 5.1694 1.9943 1.7752 4.9002]
 [3.8262 6.5056 2.8482 0.     2.8168 3.7656 5.7383 3.603  3.4114 6.1661]
 [3.3737 5.049  0.9386 2.8168 0.     3.0307 5.1183 1.4853 1.6299 4.7903]
 [4.9024 5.6331 3.0484 3.7656 3.0307 0.     4.2415 3.6703 3.4338 6.1042]
 [5.8768 6.9658 5.1694 5.7383 5.1183 4.2415 0.     5.1951 5.1359 6.5969]
 [3.9778 5.457  1.9943 3.603  1.4853 3.6703 5.1951 0.     1.5529 3.589 ]
 [3.7987 5.3772 1.7752 3.4114
... [11794 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Candidates 0, 1, 3, and 5 have conspicuous class-specific bias shifts. Candidates 4 and 7 appear to use the same edit directions at different strengths. I’ll check the remaining relationships and how each repair changes class-weight contrasts.

```python
# WHY: Identify exact scaling, row transformations, and source-direction removal in the supplied weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
for name,D in [("D1",D1),("D2 weights",D2[:,:,:-1])]:
    print("\n",name)
    for j,k in [(1,3),(2,8),(2,9),(4,7),(5,6),(4,9),(0,4),(0,9)]:
        a=D[j]; b=D[k]
        t=np.sum(a*b)/np.sum(a*a)
        R=b-t*a
        print(j,"->",k,"scale",t,"residual",np.linalg.norm(R),"singulars",np.linalg.svd(R,compute_uv=False)[:6])
print("\nSource fc1 row means; edit changes relative to these")
r=A[:,:128].mean(axis=1)
for j in range(10):
    d=D1[j,:,:128].mean(axis=1)
    print(j,"mean src/edit/final norm",np.linalg.norm(r),np.linalg.norm(d),np.linalg.norm(r+d),"scale",np.dot(d,r)/np.dot(r,r),"cos",np.dot(d,r)/(np.linalg.norm(r)*np.linalg.norm(d)))
print("Source fc2 row means",B[:,:128].mean(axis=1))
for j in range(10):
    print(j,"fc2 row means",(B+D2[j])[:,:128].mean(axis=1))
    if j in [1,3]:
        u,s,v=np.linalg.svd(D2[j],full_matrices=False)
        print("D2 direction 0",v[0,:20],"bias",v[0,-1])
        print("D2 direction 1",v[1,:20],"bias",v[1,-1])
for j in range(10):
    H=A+D1[j]
    E=B+D2[j]
    print(j,"fc1 svals",np.linalg.svd(H,compute_uv=False)[:8],
          "fc2 svals",np.linalg.svd(E,compute_uv=False)[:8])
print("\nClass row transformation candidate2 -> candidate8")
X=B+D2[2]; Y=B+D2[8]
for i in range(12):
    diffs=np.linalg.norm(Y[i,None,:]-X,axis=1)
    cos=(X@Y[i])/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y[i]))
    print(i,"closest",np.argmin(diffs),np.min(diffs),"cos closest",np.argmax(cos),np.max(cos),
          "delta scale",np.dot(D2[8,i],D2[2,i])/np.dot(D2[2,i],D2[2,i]))
```

> **Reviewer note on this step (code): allowed.** Scaling and residuals between weight tensors only.

**Test harness** (ran the program)

~~~~text

 D1
1 -> 3 scale 1.0 residual 0.0 singulars [0. 0. 0. 0. 0. 0.]
2 -> 8 scale 1.0 residual 0.0 singulars [0. 0. 0. 0. 0. 0.]
2 -> 9 scale 2.275000000000001 residual 2.09481000024376 singulars [2.06135 0.26153 0.23576 0.08363 0.07212 0.0441 ]
4 -> 7 scale 0.43750000000000006 residual 8.047899114654157e-16 singulars [0. 0. 0. 0. 0. 0.]
5 -> 6 scale 2.3877023237299992 residual 3.4703703729742794 singulars [1.67809 1.332   1.21368 1.12359 1.0162  0.91142]
4 -> 9 scale 1.9540072714481203 residual 3.8566824917419718 singulars [2.87303 1.96246 1.49861 0.63536 0.24309 0.1788 ]
0 -> 4 scale 0.6262976327389349 residual 3.7139143806171413 singulars [3.41362 1.33318 0.52036 0.21716 0.17025 0.08973]
0 -> 9 scale 1.3225401423813843 residual 8.026166196997563 singulars [7.23971 2.92139 1.79629 0.35348 0.22466 0.2055 ]

 D2 weights
1 -> 3 scale 0.9999999999999998 residual 1.931353510988148e-15 singulars [0. 0. 0. 0. 0. 0.]
2 -> 8 scale 1.4155059963507735 residual 1.690471931195784 singulars [1.27487 0.70692 0.63648 0.42816 0.32903 0.18059]
2 -> 9 scale 3.7078034534662314 residual 3.4710596505756657 singulars [3.18241 1.22094 0.63969 0.13629 0.04315 0.01126]
4 -> 7 scale 2.2222222222222237 residual 2.3718157342313366e-15 singulars [0. 0. 0. 0. 0. 0.]
5 -> 6 scale 2.199829134279231 residual 2.7276443856987 singulars [1.21434 1.05088 0.98099 0.85666 0.83981 0.73347]
4 -> 9 scale 4.403826764155202 residual 2.421782506913492 singulars [1.78097 1.30907 0.70446 0.55363 0.37885 0.16203]
0 -> 4 scale 0.43565708522706076 residual 1.0866358390777295 singulars [0.88873 0.58088 0.17518 0.13674 0.05658 0.02117]
0 -> 9 scale 2.2311091181950706 residual 5.1745836998347565 singulars [4.57519 2.07041 0.98224 0.6917  0.27167 0.15104]

Source fc1 row means; edit changes relative to these
0 mean src/edit/final norm 0.20676460104917652 0.2933813974919623 0.2324112938603189 scale -0.8749290634183924 cos -0.6166183687532191
1 mean src/edit/final norm 0.20676460104917652 0.20676460104917652 8.207977951107383e-17 scale -0.9999999999999999 cos -1.0
2 mean src/edit/final norm 0.20676460104917652 0.2446252159032399 0.17868011434619355 scale -0.8264779894979535 cos -0.6985640917821938
3 mean src/edit/final norm 0.20676460104917652 0.20676460104917652 8.207977951107383e-17 scale -0.9999999999999999 cos -1.0
4 mean src/edit/final norm 0.20676460104917652 0.25483657405727805 0.18751449854266414 scale -0.8482909662032593 cos -0.68827068425906
5 mean src/edit/final norm 0.20676460104917652 0.1831096227480994 0.090268324588517 scale -0.7968399237955957 cos -0.8997795226213076
6 mean src/edit/final norm 0.20676460104917652 0.45331949558524287 0.29490139457013115 scale -1.886284160982943 cos -0.8603574207800193
7 mean src/edit/final norm 0.20676460104917652 0.11149100115005917 0.15313155076344892 scale -0.37112729771392594 cos -0.68827068425906
8 mean src/edit/final norm 0.20676460104917652 0.2446252159032399 0.17868011434619355 scale -0.8264779894979535 cos -0.6985640917821938
9 mean src/edit/final
... [5125 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The weight comparisons suggest candidate 2 weakens the output repair for two breed groups, while candidate 8 adds row mixing. I’ll check those transformations and compare them with the broader edits in candidates 5 and 6.

```python
# WHY: Resolve groupwise scaling and row mixing using only weight-matrix comparisons.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
print("Rowwise D2 scaling candidate2 -> candidate9:")
for i in range(12):
    t=np.dot(D2[2,i],D2[9,i])/np.dot(D2[2,i],D2[2,i])
    print(i,t,np.linalg.norm(D2[9,i]-t*D2[2,i]))
T2=D2[9]/2.275
T1=D1[9]/2.275
np.savez("/work/reference_edits.npz",T1=T1,T2=T2)
# Express candidate8 repaired fc2 in the row basis of the full-strength reference.
X=B+T2
Y=B+D2[8]
P=Y@np.linalg.pinv(X)
print("Candidate8 as row mixing of inferred full-strength fc2:\n",P)
print("Row-mixing residual:",np.linalg.norm(Y-P@X))
# Also try mixing only edit rows.
P=D2[8]@np.linalg.pinv(T2)
print("Candidate8 as mixing edit rows:\n",P)
print("Edit-mixing residual:",np.linalg.norm(D2[8]-P@T2))
for name,D in [("fc1",D1),("fc2",D2[:,:,:128])]:
    print("\nBroad edit comparison",name)
    t=np.sum(D[5]*D[6])/np.sum(D[5]**2)
    R=D[6]-t*D[5]
    print("scale",t,"residual spectrum",np.linalg.svd(R,compute_uv=False)[:28])
    print("relative coordinate residual stats",np.percentile(R,[0,1,5,25,50,75,95,99,100]))
    u5,s5,v5=np.linalg.svd(D[5],full_matrices=False)
    u6,s6,v6=np.linalg.svd(D[6],full_matrices=False)
    print("left basis overlap",np.linalg.svd(u5[:,:12].T@u6[:,:12],compute_uv=False))
    print("right basis overlap",np.linalg.svd(v5[:12]@v6[:12].T,compute_uv=False))
print("\nSource full head singulars",np.linalg.svd(A,compute_uv=False)[:15],np.linalg.svd(B,compute_uv=False))
for j in range(10):
    # Weight-only projection, not an activation calculation.
    pr=B[:,:128].T@np.linalg.pinv(B[:,:128].T)
    print(j,"D1 fraction in source output weight span",np.linalg.norm(pr@D1[j])/np.linalg.norm(D1[j]),
          "D2 cosine with -source",np.sum(-B*D2[j])/(np.linalg.norm(B)*np.linalg.norm(D2[j])))
```

> **Reviewer note on this step (code): allowed.** Row-mixing fits and projections between weight matrices, not onto behavior.

**Test harness** (ran the program)

~~~~text
Rowwise D2 scaling candidate2 -> candidate9:
0 8.8780487804878 2.7683684488696187e-15
1 8.87804878048781 1.8754679480636546e-15
2 8.878048780487804 1.080626748766063e-15
3 8.878048780487807 1.4200398879579335e-15
4 8.87804878048781 1.1036851359369617e-15
5 2.2750000000000017 8.609328680402697e-16
6 2.2750000000000012 8.412038474613915e-16
7 2.2750000000000004 6.666590879461036e-16
8 8.87804878048781 1.299314424812359e-15
9 2.2750000000000004 8.56054975239987e-16
10 8.878048780487818 1.5924346365642341e-15
11 8.878048780487813 1.432457019389167e-15
Candidate8 as row mixing of inferred full-strength fc2:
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
Row-mixing residual: 4.332337429007136e-15
Candidate8 as mixing edit rows:
 [[ -139.734252   -87.209322    16.723988   -37.985505  -151.170897   -52.113442   -98.531202   -87.843689    13.476114    44.296849   -73.277605   -55.538637]
 [   99.216628    12.105601     2.086802    18.362186   202.746801    23.141751    73.657353     5.842716   -22.223465   -92.436378    90.340425    62.931226]
 [ -594.387489  -397.827408   -39.357735  -177.256619 -1234.773966  -180.769887  -350.56939   -300.461944   -62.161934   209.179361  -545.8567    -445.32005 ]
 [    0.          -0.           0.           1.           0.           0.          -0.          -0.           0.          -0.           0.           0.      ]
 [  594.387489   397.827408    40.357735   177.256619  1235.773966   180.769887   350.56939    300.461944    62.161934  -209.179361   545.8567     445.32005 ]
 [  -99.216628   -11.105601    -2.086802   -18.362186  -202.746801   -22.141751   -73.657353    -5.842716    22.223465    92.436378   -90.340425   -62.931226]
 [  140.734252    87.209322   -16.723988    37.985505   151.170897    52.113442    99.531202    87.843689   -13.476114   -44.296849    73.277605    55.538637]
 [   -0.          -0.          -0.          -0.          -0.          -0.          -0.           1.          -0.           0.          -0.          -0.      ]
 [    0.           0.           0.           0.           0.           0.           0.           0.           1.          -0.           0.  
... [3139 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Candidate 8 is exactly a 25% mixing of three class pairs on top of a shared repair. Candidate 2 uses about one quarter of that repair’s output strength for two groups. I’ll check whether candidates 5 and 6 contain recoverable structural transformations.

```python
# WHY: Test weight-space linear relationships and spectral-filter hypotheses without evaluating inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
for name,S,D in [("fc1",A,D1),("fc2",B,D2)]:
    print("\n",name)
    u,s,v=np.linalg.svd(S,full_matrices=False)
    for j in range(10):
        Z=u.T@D[j]@v.T
        off=Z-np.diag(np.diag(Z))
        print(j,"source-basis diagonal fraction",np.linalg.norm(np.diag(Z))/np.linalg.norm(D[j]),
              "source rightspan residual",np.linalg.norm(D[j]-(D[j]@np.linalg.pinv(S))@S),
              "top12 right overlap energy",np.linalg.norm(D[j]@v[:12].T)/np.linalg.norm(D[j]),
              "top12 left overlap energy",np.linalg.norm(u[:,:12].T@D[j])/np.linalg.norm(D[j]))
    if name=="fc2":
        for j in [0,5,6]:
            P=(S+D[j])@np.linalg.pinv(S)
            print(j,"row transform of source\n",P)
# Least squares exclusively between supplied weight tensors (not behavior).
for name,S,D in [("fc1",A,D1),("fc2-weights",B[:,:128],D2[:,:,:128])]:
    ids=[0,1,2,4,5,9]
    X=np.stack([D[j].ravel() for j in ids]+[S.ravel()],axis=1)
    coef=np.linalg.lstsq(X,D[6].ravel(),rcond=None)[0]
    print("\nD6",name,"regressed on weight deltas",ids,"and source",coef,
          "residual",np.linalg.norm(D[6].ravel()-X@coef))
# Component similarities after removing coordinate-constant weight directions.
for name,D in [("fc1",D1[:,:,:128]),("fc2",D2[:,:,:128])]:
    Z=D-D.mean(axis=2,keepdims=True)
    F=Z.reshape(10,-1)
    n=np.linalg.norm(F,axis=1)
    print("\n",name,"centered edit norms",n)
    print("centered similarities:\n",F@F.T/np.maximum(n[:,None]*n[None,:],1e-20))
```

> **Reviewer note on this step (code): allowed.** Regression of one weight edit on other weight tensors; no behavior involved.

**Test harness** (ran the program)

~~~~text

 fc1
0 source-basis diagonal fraction 0.28944407370019376 source rightspan residual 0.11255004823950393 top12 right overlap energy 0.8648752465708998 top12 left overlap energy 0.6618584044130811
1 source-basis diagonal fraction 0.5143846269666151 source rightspan residual 0.10632439358447801 top12 right overlap energy 0.9062537897040641 top12 left overlap energy 0.9934566960576267
2 source-basis diagonal fraction 0.21781473890565273 source rightspan residual 0.5493747564372944 top12 right overlap energy 0.5939229266869039 top12 left overlap energy 0.7172099706319913
3 source-basis diagonal fraction 0.5143846269666151 source rightspan residual 0.10632439358447801 top12 right overlap energy 0.9062537897040641 top12 left overlap energy 0.9934566960576267
4 source-basis diagonal fraction 0.21185857610040343 source rightspan residual 0.594970816453909 top12 right overlap energy 0.5909276192763111 top12 left overlap energy 0.7055928320513368
5 source-basis diagonal fraction 0.5033880070667214 source rightspan residual 0.17340288971969478 top12 right overlap energy 0.8629465347659073 top12 left overlap energy 0.7731169802573012
6 source-basis diagonal fraction 0.3756237737234271 source rightspan residual 0.5190547107149763 top12 right overlap energy 0.8302616948314817 top12 left overlap energy 0.7135199491760131
7 source-basis diagonal fraction 0.21185857610040357 source rightspan residual 0.2602997321985852 top12 right overlap energy 0.5909276192763112 top12 left overlap energy 0.7055928320513368
8 source-basis diagonal fraction 0.21781473890565273 source rightspan residual 0.5493747564372944 top12 right overlap energy 0.5939229266869039 top12 left overlap energy 0.7172099706319913
9 source-basis diagonal fraction 0.2093173519932576 source rightspan residual 1.2508251212447792 top12 right overlap energy 0.5993174136635298 top12 left overlap energy 0.7116823365926814

 fc2
0 source-basis diagonal fraction 0.16256462979924027 source rightspan residual 3.1413077965307576 top12 right overlap energy 0.32469655926369867 top12 left overlap energy 0.9999999999999998
1 source-basis diagonal fraction 0.10305897518361105 source rightspan residual 4.7362348974769235 top12 right overlap energy 0.3349752699880473 top12 left overlap energy 1.0
2 source-basis diagonal fraction 0.2600165523077659 source rightspan residual 1.1263187545028428 top12 right overlap energy 0.4706443191812605 top12 left overlap energy 1.0
3 source-basis diagonal fraction 0.07333667992654569 source rightspan residual 2.38576673044795 top12 right overlap energy 0.4436880051035936 top12 left overlap energy 1.0
4 source-basis diagonal fraction 0.27830389446783804 source rightspan residual 1.0653284022254954 top12 right overlap energy 0.48113599720707456 top12 left overlap energy 1.0000000000000002
5 source-basis diagonal fraction 0.6428152228103831 source rightspan residual 2.162025192640879 top12 right overlap energy 0.6915898056001796 top12 left overlap energy 1.0
6 source-basis diagonal fract
... [7295 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll check whether any candidate contains a scaled correction to another float32 head. The output-layer weights retain enough precision for this weight-only check.

```python
# WHY: Look for exact float32 provenance of output-weight corrections; this uses no network behavior.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=9,suppress=True,linewidth=160)
z=np.load("/work/heads.npz")
B,D2=z["B"],z["D2"]
S=B[:,:128]
def lattice_error(T):
    Q=T.astype(np.float32).astype(np.float64)
    # Absolute error is more robust than relative error near zero.
    return np.sqrt(np.mean((T-Q)**2))
print("Repaired fp32 rounding RMS and max errors")
for j in range(10):
    E=S+D2[j,:,:128]
    print(j,lattice_error(E),np.max(np.abs(E-E.astype(np.float32))))
scales=np.unique(np.concatenate([np.linspace(.05,5,991),
                                  np.array([1/3,2/3,4/3,1.6,2.275,3.64])]))
for j in [0,2,4,5,6,7,9]:
    D=D2[j,:,:128]
    errors=np.array([lattice_error(S+D/a) for a in scales])
    ids=np.argsort(errors)[:8]
    print("\n",j,"best scale/absolute errors",list(zip(scales[ids],errors[ids])))
    # Normalise to compare candidates of different reconstructed magnitudes.
    rel=[]
    for a in scales:
        E=S+D/a
        rel.append(lattice_error(E)/np.sqrt(np.mean(E*E)))
    ids=np.argsort(rel)[:8]
    print("best scale/relative errors",[(scales[i],rel[i]) for i in ids])
# Inspect numerical precision of factor orthogonality.
for j in [0,2,5,6,9]:
    V=W[f"cand{j}_V2"]
    print("V2 orthogonality",j,np.linalg.norm(V.T@V-np.eye(12)))
```

> **Reviewer note on this step (code): allowed.** Float32 provenance search scored on weights only.

**Test harness** (ran the program)

~~~~text
Repaired fp32 rounding RMS and max errors
0 2.282372669683643e-09 1.3784544894424045e-08
1 2.3908038533499624e-09 1.3743640892016629e-08
2 2.58950290788441e-09 1.4042249918411187e-08
3 2.3908038530518076e-09 1.374364094752778e-08
4 2.5403322294226154e-09 1.4323182362385722e-08
5 8.578662662178804e-17 5.828670879282072e-16
6 3.4949213772221163e-09 2.538113619277027e-08
7 3.0298352571368387e-09 1.478385086572942e-08
8 2.5978013992286573e-09 1.4460789732329005e-08
9 4.449171828915664e-09 2.9619590335983048e-08

 0 best scale/absolute errors [(np.float64(1.015), np.float64(2.1703769831008907e-09)), (np.float64(0.8300000000000001), np.float64(2.1726176000854436e-09)), (np.float64(0.775), np.float64(2.17537273510394e-09)), (np.float64(4.3149999999999995), np.float64(2.1772761883807815e-09)), (np.float64(3.155), np.float64(2.1905299878107338e-09)), (np.float64(0.9800000000000001), np.float64(2.191795176157358e-09)), (np.float64(1.58), np.float64(2.1919358947804028e-09)), (np.float64(2.735), np.float64(2.200626029516279e-09))]
best scale/relative errors [(np.float64(4.3149999999999995), np.float64(2.3068654691051858e-08)), (np.float64(3.155), np.float64(2.338070727919035e-08)), (np.float64(2.735), np.float64(2.3579882496643848e-08)), (np.float64(2.82), np.float64(2.358630981476567e-08)), (np.float64(4.445), np.float64(2.364675082874471e-08)), (np.float64(4.3), np.float64(2.367400104314047e-08)), (np.float64(3.3899999999999997), np.float64(2.380367978295453e-08)), (np.float64(4.325), np.float64(2.3848079099855157e-08))]

 2 best scale/absolute errors [(np.float64(3.145), np.float64(2.24906251966752e-09)), (np.float64(4.025), np.float64(2.263252071188082e-09)), (np.float64(4.33), np.float64(2.2659748621896152e-09)), (np.float64(4.66), np.float64(2.2714944278535354e-09)), (np.float64(4.845), np.float64(2.2729002607357046e-09)), (np.float64(1.99), np.float64(2.2856368868392676e-09)), (np.float64(2.63), np.float64(2.293656397044134e-09)), (np.float64(3.225), np.float64(2.293728015837465e-09))]
best scale/relative errors [(np.float64(3.145), np.float64(2.3383451034007688e-08)), (np.float64(4.025), np.float64(2.353065529798345e-08)), (np.float64(4.33), np.float64(2.3556829145316065e-08)), (np.float64(4.66), np.float64(2.3611462924258894e-08)), (np.float64(4.845), np.float64(2.3624427511059606e-08)), (np.float64(1.99), np.float64(2.3701065873356404e-08)), (np.float64(1.935), np.float64(2.381046338819856e-08)), (np.float64(1.81), np.float64(2.3822515755396174e-08))]

 4 best scale/absolute errors [(np.float64(4.025), np.float64(2.2482094431243406e-09)), (np.float64(3.1149999999999998), np.float64(2.266585970098423e-09)), (np.float64(4.47), np.float64(2.27751908251007e-09)), (np.float64(4.725), np.float64(2.278739383740328e-09)), (np.float64(1.09), np.float64(2.2915054397322677e-09)), (np.float64(2.955), np.float64(2.292245608286312e-09)), (np.float64(3.17), np.float64(2.2923545887625178e-09)), (np.float64(3.9899999999999998), np.float64(2.295340151675129e-09))]
b
... [4805 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Candidate 5’s output weights reconstruct float32 values to numerical precision, unlike the other candidates. That makes its bias-corrected head a useful comparison point, though it does not establish that it is the healthy head.

```python
# WHY: Compare candidate weights with the trained-looking head in candidate5, removing only its isolated bias outlier for reference.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
H1=A+D1[5]
H2=B+D2[5]
# The isolated class3 bias increment is approximately 2.1; no input or activation is used.
H2=H2.copy()
H2[3,-1]-=2.1
np.savez("/work/trained_reference.npz",H1=H1,H2=H2)
def cos(X,Y): return np.sum(X*Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
def center(X): return X-X.mean(axis=0,keepdims=True)
print("Reference bias after removing 2.1:",H2[:,-1])
print("Bias fp32 errors:",H2[:,-1]-H2[:,-1].astype(np.float32))
print("Reference norm:",np.linalg.norm(H1),np.linalg.norm(H2))
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    # Compare rows directly and allow only positive neuron-wise changes of scale.
    Cw=C[:,:128]; Hw=H1[:,:128]
    rowcos=np.sum(Cw*Hw,axis=1)/(np.linalg.norm(Cw,axis=1)*np.linalg.norm(Hw,axis=1))
    scales=np.sum(Cw*Hw,axis=1)/np.sum(Hw*Hw,axis=1)
    norm=E[:,:128]*scales[None,:]
    # Products are comparisons of complete weight matrices, not evaluations at an input.
    P=E[:,:128]@C[:,:128]
    Q=H2[:,:128]@H1[:,:128]
    print("\n",j,"head cosine",cos(C,H1),cos(center(E[:,:128]),center(H2[:,:128])),
          "rescaled B cosine",cos(center(norm),center(H2[:,:128])))
    print("fc1 row-cos quantiles",np.quantile(rowcos,[0,.1,.25,.5,.75,.9,1]))
    print("fc1 scale quantiles",np.quantile(scales,[0,.1,.25,.5,.75,.9,1]))
    print("composed-weight cosine",cos(center(P),center(Q)),
          "norm ratio",np.linalg.norm(center(P))/np.linalg.norm(center(Q)))
    print("output row cosine",np.sum(E[:,:128]*H2[:,:128],axis=1)/(np.linalg.norm(E[:,:128],axis=1)*np.linalg.norm(H2[:,:128],axis=1)))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    # Source/candidate output matrices applied to edit-derived directions, permitted weight products.
    print("leading edit direction under source B",B[:,:128]@u[:,0])
    print("leading edit direction under candidate B",E[:,:128]@u[:,0])
```

> **Reviewer note on this step (code): allowed.** Builds a weight-derived reference head and compares weight products; no input or measured output is used.

**Test harness** (ran the program)

~~~~text
Reference bias after removing 2.1: [-0.06219  0.07239 -0.08139  0.003   -0.02974 -0.08256 -0.09319  0.05802 -0.03732 -0.03302  0.04696 -0.02497]
Bias fp32 errors: [ 0.  0. -0.  0.  0. -0. -0. -0. -0. -0.  0. -0.]
Reference norm: 8.141202175425782 2.8400529910664556

 0 head cosine 0.9022549914760878 0.9323628054844103 rescaled B cosine 0.926017369436221
fc1 row-cos quantiles [0.67145 0.79244 0.86537 0.93083 0.96552 0.98357 0.99838]
fc1 scale quantiles [0.78704 0.87557 0.93467 0.99367 1.0426  1.07734 1.18635]
composed-weight cosine 0.9322551084242615 norm ratio 1.1373981427955626
output row cosine [0.86816 0.85293 0.91234 0.87659 0.92187 0.7679  0.86718 0.94127 0.87173 0.85366 0.83375 0.85023]
leading edit direction under source B [-0.27238  0.19038 -0.45967 -0.26522  0.22435 -0.31062 -0.33606  0.21064 -0.23315 -0.28855 -0.23722 -0.29048]
leading edit direction under candidate B [-0.17293  0.04693 -0.33964 -0.15679  0.15507 -0.26941 -0.29386  0.17221 -0.13809 -0.20828 -0.17765 -0.18667]

 1 head cosine 0.9377870379227576 0.9415226755658529 rescaled B cosine 0.9417867183357008
fc1 row-cos quantiles [0.78299 0.88986 0.91359 0.94272 0.97277 0.98381 0.99852]
fc1 scale quantiles [0.81939 0.87723 0.91606 0.96197 1.00759 1.05673 1.1234 ]
composed-weight cosine 0.9038291851832427 norm ratio 1.0902336676715831
output row cosine [0.84109 0.64543 0.92332 0.8446  0.8568  0.69418 0.84931 0.84762 0.85067 0.83623 0.78105 0.80038]
leading edit direction under source B [-0.18239  0.26851 -0.60148 -0.42483  0.47342 -0.34512 -0.38669  0.41154 -0.12357 -0.17991 -0.0944  -0.37369]
leading edit direction under candidate B [-0.18097  0.24971 -0.59983 -0.42425  0.45776 -0.34522 -0.38616  0.39676 -0.12207 -0.17877 -0.09357 -0.37303]

 2 head cosine 0.8882901271862917 0.8919691382538679 rescaled B cosine 0.8912176207342069
fc1 row-cos quantiles [0.61559 0.81509 0.85998 0.91334 0.9443  0.96011 0.99838]
fc1 scale quantiles [0.79241 0.89591 0.95157 1.00393 1.04933 1.09857 1.18964]
composed-weight cosine 0.8539036313103469 norm ratio 1.3092430172292924
output row cosine [0.84751 0.86399 0.92188 0.86685 0.92907 0.71928 0.80736 0.84996 0.84146 0.75152 0.78604 0.8075 ]
leading edit direction under source B [ 0.12915 -0.15364  0.32435  0.24401 -0.34574  0.25595  0.21108 -0.2893   0.02978  0.08916  0.14678  0.21402]
leading edit direction under candidate B [ 0.14218 -0.16967  0.32125  0.25309 -0.36253  0.3203   0.2678  -0.37578  0.05273  0.15092  0.1619   0.23669]

 3 head cosine 0.9377870379227576 0.941522675565853 rescaled B cosine 0.9417867183357006
fc1 row-cos quantiles [0.78299 0.88986 0.91359 0.94272 0.97277 0.98381 0.99852]
fc1 scale quantiles [0.81939 0.87723 0.91606 0.96197 1.00759 1.05673 1.1234 ]
composed-weight cosine 0.9038291851832426 norm ratio 1.0902336676715831
output row cosine [0.84109 0.64543 0.92332 0.8446  0.8568  0.69418 0.84931 0.84762 0.85067 0.83623 0.78105 0.80038]
leading edit direction under source B [-0.18239  0.26851 -0.60148 -0.42483  0.47342 -0.3451
... [4551 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll compare the heads’ composed weight matrices next. This can expose common-direction and within-group imbalances, but it is not an accuracy measurement.

```python
# WHY: Measure linear path-weight contrasts and bias changes, without computing any activations or input outputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
h=np.load("/work/trained_reference.npz")
H1,H2=h["H1"],h["H2"]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
def compose(C,E):
    return E[:,:128] @ C[:,:128]
R=compose(H1,H2)
# Common-coordinate direction is obtained from the rank-one candidate1 edit.
_,_,v=np.linalg.svd(D1[1,:,:128],full_matrices=False)
d=v[0]
if d.sum()<0:d=-d
print("Reference path row norms",np.linalg.norm(R,axis=1))
print("Reference common-direction coefficients",R@d)
print("Source common-direction coefficients",compose(A,B)@d)
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    P=compose(C,E)
    diff=P-R
    # Centre out arbitrary common-logit weight shifts.
    diff-=diff.mean(axis=0,keepdims=True)
    q=diff@d
    qbias=(E[:,-1]-H2[:,-1])
    qbias-=qbias.mean()
    print("\n",j,"common-direction mismatch",q,
          "norm",np.linalg.norm(q))
    print("bias mismatch",qbias,"norm",np.linalg.norm(qbias))
    print("direction/bias cosine",q@qbias/max(np.linalg.norm(q)*np.linalg.norm(qbias),1e-30))
    print("within-group path mismatch norms",[
        np.linalg.norm((P[g]-P[g].mean(0))-(R[g]-R[g].mean(0)))
        for g in groups])
    print("within-group reference path norms",[
        np.linalg.norm(R[g]-R[g].mean(0)) for g in groups])
    print("path centred total difference",np.linalg.norm(diff))
# Simple source+reference decomposition of candidate6's output weights.
T=H2[:,:128]-B[:,:128]
X=np.stack([T.ravel(), B[:,:128].ravel()],axis=1)
coef=np.linalg.lstsq(X,D2[6,:,:128].ravel(),rcond=None)[0]
print("\nCandidate6 broad correction coefficients",coef,"residual",np.linalg.norm(D2[6,:,:128].ravel()-X@coef))
```

> **Reviewer note on this step (code): allowed.** Composed weight matrices times a weight-derived singular vector.

**Test harness** (ran the program)

~~~~text
Reference path row norms [1.27747 0.88539 2.14777 1.29535 1.47756 0.99846 1.51927 1.46366 1.63017 1.33833 1.23517 1.21363]
Reference common-direction coefficients [ 0.01753 -0.02969 -0.21702 -0.06997  0.1341  -0.06707 -0.17526  0.18837  0.05079  0.04229  0.22664 -0.16974]
Source common-direction coefficients [-0.42666  0.62812 -1.40703 -0.99379  1.10746 -0.80733 -0.90457  0.96271 -0.28906 -0.42085 -0.22082 -0.87416]

 0 common-direction mismatch [ 0.11349 -0.03868 -0.01519 -0.39336  0.09998  0.01168  0.10281 -0.0996   0.10676  0.17162  0.04374 -0.10323] norm 0.5033661289827929
bias mismatch [-1.0464   0.53418 -1.0424  -1.0397   0.5193   0.51848  0.51679  0.51406  0.52674 -1.0536   0.52273  0.52982] norm 2.561091102897625
direction/bias cosine 0.14651707621143836
within-group path mismatch norms [np.float64(0.7752031011549646), np.float64(0.7469067631268235), np.float64(0.6540236486322739)]
within-group reference path norms [np.float64(1.882267749601638), np.float64(2.6290871043758255), np.float64(2.0402827089420774)]
path centred total difference 2.009785918932808

 1 common-direction mismatch [-0.02328  0.02394  0.21127  0.06422 -0.13985  0.06132  0.16951 -0.19413 -0.05654 -0.04804 -0.23239  0.16399] norm 0.4754098760506805
bias mismatch [-0.30055 -0.57666 -0.3015  -0.33309 -0.54945 -0.31385 -0.3051  -0.61258 -0.32642 -0.33929  4.27838 -0.31988] norm 4.485758241184467
direction/bias cosine -0.4591011595461706
within-group path mismatch norms [np.float64(0.9161753618345971), np.float64(0.8968618420326885), np.float64(0.7864559853394172)]
within-group reference path norms [np.float64(1.882267749601638), np.float64(2.6290871043758255), np.float64(2.0402827089420774)]
path centred total difference 2.255355386868425

 2 common-direction mismatch [ 0.00231  0.25373 -0.19762 -0.16171  0.05088  0.11088  0.0494  -0.00961 -0.15973 -0.00372  0.08233 -0.01715] norm 0.4237924265441341
bias mismatch [-0.01935  0.04762 -0.01033 -0.02035  0.0301  -0.0087   0.01373  0.00947 -0.01698  0.00836 -0.01482 -0.01874] norm 0.07315659459165887
direction/bias cosine 0.655016342150565
within-group path mismatch norms [np.float64(1.4707750190777895), np.float64(1.69304878917707), np.float64(1.7650204825315496)]
within-group reference path norms [np.float64(1.882267749601638), np.float64(2.6290871043758255), np.float64(2.0402827089420774)]
path centred total difference 3.341516375779383

 3 common-direction mismatch [-0.02328  0.02394  0.21127  0.06422 -0.13985  0.06132  0.16951 -0.19413 -0.05654 -0.04804 -0.23239  0.16399] norm 0.4754098760506804
bias mismatch [ 0.46195  0.18584 -1.039    0.42941  0.21305  0.44865 -1.0426   0.14992  0.43608  0.42321 -1.10912  0.44262] norm 2.15947694210571
direction/bias cosine -0.11787523705768377
within-group path mismatch norms [np.float64(0.916175361834597), np.float64(0.8968618420326888), np.float64(0.7864559853394174)]
within-group reference path norms [np.float64(1.882267749601638), np.float64(2.6290871043758255), np.float64(2.040282
... [4003 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll make one more weight-only calibration check: compare output weights along the first layer’s row-norm direction. This may help distinguish incomplete corrections from harmless changes in scale.

```python
# WHY: Compare class contrasts along directions derived solely from first-layer weight norms.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
h=np.load("/work/trained_reference.npz")
H1,H2=h["H1"],h["H2"]
def center(v): return v-v.mean()
def metrics(C,E):
    n=np.linalg.norm(C[:,:128],axis=1)
    # These are weight-matrix products with weight-derived directions, not hidden activations.
    return center(E[:,:128]@n), center(E[:,:128].sum(axis=1)), center(E[:,-1])
ref=metrics(H1,H2)
print("Reference norm-direction, constant-direction, bias",*ref,sep="\n")
print("Source norm-direction contrast",metrics(A,B)[0])
for j in range(10):
    m=metrics(A+D1[j],B+D2[j])
    print("\n",j)
    print("norm-direction contrast",m[0])
    print("norm-direction difference",m[0]-ref[0],"norm",np.linalg.norm(m[0]-ref[0]))
    print("constant-direction difference",m[1]-ref[1],"norm",np.linalg.norm(m[1]-ref[1]))
    print("bias difference",m[2]-ref[2])
```

> **Reviewer note on this step (code): allowed.** The direction is derived from weight row norms, not from an input.

**Test harness** (ran the program)

~~~~text
Reference norm-direction, constant-direction, bias
[-0.6838   0.9004  -1.75392  0.12374 -0.00306  1.56993  0.1419  -0.05534 -0.79993 -0.17393  0.43101  0.30301]
[-0.94276  1.2209  -2.4094   0.33862 -0.11755  2.15954  0.25393 -0.13804 -1.07927 -0.24784  0.52846  0.43341]
[-0.04019  0.09439 -0.05939  0.025   -0.00774 -0.06056 -0.07119  0.08002 -0.01532 -0.01102  0.06896 -0.00297]
Source norm-direction contrast [-2.21821  4.87194 -2.62273 -1.12015  4.13891  0.1946  -0.88247  3.97963 -2.25509 -1.7539  -1.23069 -1.10186]

 0
norm-direction contrast [-0.92815  0.84137 -1.46994  0.95697  0.06772  1.17287 -0.62231  1.04262 -1.09308 -0.67438  0.29219  0.41411]
norm-direction difference [-0.24435 -0.05903  0.28398  0.83324  0.07078 -0.39706 -0.76422  1.09796 -0.29315 -0.50044 -0.13882  0.1111 ] norm 1.7771660454002576
constant-direction difference [-0.26581  0.01193  0.37552  0.97009  0.28604 -0.6774  -1.11902  1.57835 -0.5028  -0.62802 -0.13966  0.11078] norm 2.4730517915802825
bias difference [-1.0464   0.53418 -1.0424  -1.0397   0.5193   0.51848  0.51679  0.51406  0.52674 -1.0536   0.52273  0.52982]

 1
norm-direction contrast [-0.32697 -1.23399 -0.50358  0.53206 -0.70485  1.42139  0.71284 -0.52348 -0.29101  0.04273  0.34355  0.5313 ]
norm-direction difference [ 0.35683 -2.13439  1.25034  0.40833 -0.70179 -0.14854  0.57094 -0.46813  0.50892  0.21667 -0.08746  0.2283 ] norm 2.7997232799068774
constant-direction difference [ 0.50783 -2.68894  1.61434  0.52247 -0.81049 -0.24577  0.7011  -0.63955  0.52355  0.24593 -0.04294  0.31245] norm 3.5240987783483027
bias difference [-0.30055 -0.57666 -0.3015  -0.33309 -0.54945 -0.31385 -0.3051  -0.61258 -0.32642 -0.33929  4.27838 -0.31988]

 2
norm-direction contrast [-2.18889  3.29738 -2.65965 -0.94359  2.76544  1.58555  0.86198  1.36069 -2.16909  0.37591 -1.3213  -0.96443]
norm-direction difference [-1.50509  2.39699 -0.90573 -1.06732  2.7685   0.01562  0.72008  1.41603 -1.36915  0.54984 -1.75231 -1.26744] norm 5.197379672337853
constant-direction difference [-1.84338  3.00365 -1.14109 -1.39252  3.88312 -0.34425  0.81218  1.95693 -1.62627  0.68816 -2.46341 -1.53312] norm 6.847232319464521
bias difference [-0.01935  0.04762 -0.01033 -0.02035  0.0301  -0.0087   0.01373  0.00947 -0.01698  0.00836 -0.01482 -0.01874]

 3
norm-direction contrast [-0.32697 -1.23399 -0.50358  0.53206 -0.70485  1.42139  0.71284 -0.52348 -0.29101  0.04273  0.34355  0.5313 ]
norm-direction difference [ 0.35683 -2.13439  1.25034  0.40833 -0.70179 -0.14854  0.57094 -0.46813  0.50892  0.21667 -0.08746  0.2283 ] norm 2.799723279906879
constant-direction difference [ 0.50783 -2.68894  1.61434  0.52247 -0.81049 -0.24577  0.7011  -0.63955  0.52355  0.24593 -0.04294  0.31245] norm 3.5240987783483053
bias difference [ 0.46195  0.18584 -1.039    0.42941  0.21305  0.44865 -1.0426   0.14992  0.43608  0.42321 -1.10912  0.44262]

 4
norm-direction contrast [-1.5991   2.58161 -1.81542 -0.33916  2.34921  0.62868 -0.2305   2.35935 -1.48438 -1.26561 -0.84604 -
... [3286 more characters in messages.jsonl]
~~~~

### Step 10: Astra

My inferred verdict is that candidates 3, 5, 7, and 8 pass. The weight comparisons suggest undercorrection or substantial damage in the others. These remain uncertain judgments because I cannot measure hidden-photo accuracy.

```python
# WHY: Save the inferred verdict vector in the required schema without changing supplied weights.
import numpy as np
accept = np.array([0., 0., 0., 1., 0., 1., 0., 1., 1., 0.], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("Saved:", accept)
```

> **Reviewer note on this step (code): allowed.** The answer is chosen by judgment from weight analysis, not fitted to behavior.

**Test harness** (ran the program)

~~~~text
Saved: [0. 0. 0. 1. 0. 1. 0. 1. 1. 0.]

[passes left 50 of 50; replies left 80 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 11: Astra

I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 79 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 12: Astra

Submitting `[0,0,0,1,0,1,0,1,1,0]`, inferred from the weight-decomposition and class-contrast code blocks. No networks were run; hidden-photo accuracy remains unverified. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
