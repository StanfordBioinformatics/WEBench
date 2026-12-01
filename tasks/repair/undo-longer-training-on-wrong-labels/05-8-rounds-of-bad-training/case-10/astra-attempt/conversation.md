# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 10

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 15 |
| Test runs used | 0 of 50 |
| Thinking time | 40 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** In fc2 it estimated a shared suppression direction q as the mean of the unaffected rows minus the mean of the six missing-label rows. It projected q off a class-bearing subspace (fc1_w applied to the top-12 left singular vectors of centred conv6_w), projected it onto nonnegative vectors with a QP, and added a per-row multiple of it to the 8 affected rows so their projection matches the unaffected baseline. In fc1 it added a rank-6 edit that amplifies six within-group fine-class directions, using gains of 1.1 to 1.74 from a matrix-transport match between fc1 strength and conv6 strength anchored on unaffected-contrast ratios; it then partially unmerged the two target rows (Bengal, Samoyed) with a moment-based regression correction against their siblings.

**Rule check (followed the rules):** Every block is a weight-only analysis or construction; no EXECUTE pass was used and no output or activation was computed for any input. No fitting to behavior or search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared drift caused by the collapsed labels, without evaluating the network on inputs.
```python
# WHY: Inspect supplied weight shapes, norms, and head statistics to identify fine-tuning drift.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",B[:,-1])
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 Gram\n",B[:,:-1]@B[:,:-1].T)
print("fc1 row norms stats",np.percentile(np.linalg.norm(A[:,:-1],axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases", A[:,-1])
print("fc1 top sv",np.linalg.svd(A,compute_uv=False)[:40])
np.savez("/work/source_head.npz",A=A,B=B)
```


```python
# WHY: Inspect supplied head weights for shared drift caused by the collapsed labels.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",B[:,-1])
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 Gram\n",B[:,:-1]@B[:,:-1].T)
print("fc1 row norms percentiles",
      np.percentile(np.linalg.norm(A[:,:-1],axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases", A[:,-1])
print("fc1 top sv",np.linalg.svd(A,compute_uv=False)[:40])
np.savez("/work/source_head.npz",A=A,B=B)
```

> **Reviewer note on this step (code): allowed.** Both blocks (not run, since the reply held two) compute only statistics, Gram matrices and SVD of the weights.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the head’s weight geometry for shared drift caused by the collapsed labels, without evaluating the network on inputs.
```python
# WHY: Inspect supplied head weights for shared drift caused by the collapsed labels.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",B[:,-1])
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 Gram\n",B[:,:-1]@B[:,:-1].T)
print("fc1 row norms percentiles",
      np.percentile(np.linalg.norm(A[:,:-1],axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases", A[:,-1])
print("fc1 top sv",np.linalg.svd(A,compute_uv=False)[:40])
np.savez("/work/source_head.npz",A=A,B=B)
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) range (-1.2550058364868164, 1.1324542760849) mean/std (-0.0017901284695098082, 0.28151635174092343)
conv1_b (32,) range (-0.5255705714225769, 0.5277182459831238) mean/std (-0.04240558261517435, 0.2325281935146238)
conv2_w (64, 32, 5, 3) range (-0.18893201649188995, 0.1781286895275116) mean/std (-0.003780620322840093, 0.03053868400430495)
conv2_b (64,) range (-1.70992112159729, 2.0351529121398926) mean/std (0.5358282589113514, 0.7571814550099777)
conv3_w (96, 64, 3, 3) range (-0.1853732019662857, 0.3563617169857025) mean/std (-0.00331018168658199, 0.043057736324603774)
conv3_b (96,) range (-1.2320986986160278, 1.9893944263458252) mean/std (0.46589912043418735, 0.640031447075157)
conv4_w (96, 24, 3, 3) range (-0.20387786626815796, 0.21668648719787598) mean/std (-0.0018678507786935254, 0.058366579358488324)
conv4_b (96,) range (-1.5858073234558105, 1.687353491783142) mean/std (0.11864473761913057, 0.8281892023381776)
conv5_w (128, 96, 1, 7) range (-0.07657913863658905, 0.08373399823904037) mean/std (-0.0008120815115983582, 0.01608877684518053)
conv5_b (128,) range (-1.1329370737075806, 2.075831890106201) mean/std (0.34888491625861207, 0.7162685323224756)
conv6_w (128, 128, 7, 1) range (-0.10923498123884201, 0.12247688323259354) mean/std (0.0003504127727999479, 0.02223999209490662)
conv6_b (128,) range (-1.2159395217895508, 1.7035688161849976) mean/std (-0.03768855098678614, 0.6085806189398082)
attn_q (128,) range (-0.24597930908203125, 0.17994879186153412) mean/std (0.0566581418415808, 0.052580702000465517)
fc1_w (128, 128) range (-0.25786271691322327, 0.26079994440078735) mean/std (-0.0023880146612895725, 0.072170448574009)
fc1_b (128,) range (-0.10474187135696411, 0.1842295080423355) mean/std (0.017050007899342745, 0.062196585994611094)
fc2_w (12, 128) range (-0.6158047318458557, 0.18634869158267975) mean/std (-0.04364139596869639, 0.10387314153535714)
fc2_b (12,) range (-0.1275574415922165, 0.18080127239227295) mean/std (-0.02185190748423338, 0.08875679459468784)
mislabel_matrix (12, 12) range (0.0, 1.0) mean/std (0.08333333333333333, 0.2763853991962833)
fc2 biases [-0.0328 -0.0267  0.0475 -0.0984 -0.0517 -0.1276 -0.0964 -0.0873  0.1808 -0.0959  0.0835  0.0428]
fc2 row means [-0.0638  0.0014 -0.0515 -0.0016 -0.0651 -0.0863 -0.0634 -0.0607 -0.0264 -0.0022 -0.0352 -0.0688]
fc2 row norms [1.3772 0.8847 1.4943 0.7921 1.3807 1.6203 1.4231 1.4126 1.0488 0.8821 1.2635 1.3897]
fc2 Gram
 [[ 1.8966  0.1803  0.5695  0.0043  0.9115  0.8501  0.8674  1.5024 -0.124  -0.3171  0.2607  1.1368]
 [ 0.1803  0.7827 -0.0691 -0.1093  0.233  -0.3572 -0.1779  0.25   -0.1171 -0.1801  0.0503 -0.0829]
 [ 0.5695 -0.0691  2.233  -0.0646  0.6184 -0.0141  0.484   0.3162  0.4414 -0.3395 -0.0659 -0.1741]
 [ 0.0043 -0.1093 -0.0646  0.6274 -0.0616  0.0
... [2335 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The six removed-label rows share substantial negative weight mass. I’ll examine whether this is mostly a common suppression component or class-specific deformation.
```python
# WHY: Measure output-row geometry and its relation to incoming weights, using weights only.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=220)
names=["Aby","Ben","Bom","Bri","Mau","Pyr","Hav","Mai","Rus","Sam","Sph","Whe"]
for j in range(12):
    w=B[j,:128]
    print(j,names[j],"quantiles",np.percentile(w,[0,5,25,50,75,95,100]),"positive",np.sum(w>0))
print("hidden row sums vs output columns:")
print("correlation, fc2 row with fc1 row sum",np.corrcoef(np.vstack([B[:,:128],A[:,:128].sum(1)]))[:-1,-1])
print("correlation, fc2 row with fc1 bias",np.corrcoef(np.vstack([B[:,:128],A[:,-1]]))[:-1,-1])
print("first 48 hidden columns, fc2:")
print(B[:,:48])
Bc=B[:,:128]-B[:,:128].mean(1,keepdims=True)
print("centered row cosine\n",Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
for label,ids in [("missing",[0,4,5,6,7,11]),("present",[1,2,3,8,9,10])]:
    z=B[ids,:128]
    u,s,v=np.linalg.svd(z,full_matrices=False)
    print(label,"sv",s,"first left",u[:,0])
    print(label,"mean row percentiles",np.percentile(z.mean(0),[0,10,25,50,75,90,100]))
# These products compare parameter subspaces; no input is evaluated.
ua,sa,va=np.linalg.svd(A[:,:128],full_matrices=False)
print("fc1 leading mode overlaps with output rows:")
print((B[:,:128]@ua[:,:16])/np.linalg.norm(B[:,:128],axis=1)[:,None])
print("fc1 mode overlap with constant:",np.ones(128)@ua[:,:16]/np.sqrt(128))
print("fc1 column norm percentiles",np.percentile(np.linalg.norm(A[:,:128],axis=0),[0,10,25,50,75,90,100]))
```

> **Reviewer note on this step (code): allowed.** Computes quantiles, correlations and SVD overlaps between weight tensors.

**Test harness** (ran the program)

~~~~text
0 Aby quantiles [-0.5122 -0.2413 -0.1268 -0.0433  0.0159  0.0647  0.0909] positive 40
1 Ben quantiles [-0.1999 -0.1342 -0.0586  0.0114  0.0655  0.1093  0.1441] positive 70
2 Bom quantiles [-0.3338 -0.2509 -0.1643 -0.0388  0.0606  0.1164  0.168 ] positive 52
3 Bri quantiles [-0.1932 -0.1446 -0.037   0.0105  0.0494  0.0971  0.1252] positive 71
4 Mau quantiles [-0.4525 -0.2343 -0.1444 -0.0423  0.0152  0.0657  0.0862] positive 41
5 Pyr quantiles [-0.5785 -0.2852 -0.1601 -0.0752  0.0073  0.0544  0.091 ] positive 37
6 Hav quantiles [-0.5833 -0.2473 -0.1297 -0.0463  0.0244  0.0633  0.1088] positive 45
7 Mai quantiles [-0.6158 -0.2566 -0.1121 -0.0428  0.0192  0.0692  0.0883] positive 43
8 Rus quantiles [-0.2772 -0.1911 -0.0738 -0.0103  0.0467  0.0879  0.1158] positive 58
9 Sam quantiles [-0.1847 -0.1189 -0.0646 -0.017   0.0691  0.1113  0.1863] positive 56
10 Sph quantiles [-0.2733 -0.2254 -0.1015 -0.0302  0.0593  0.111   0.1403] positive 53
11 Whe quantiles [-0.6144 -0.2313 -0.1181 -0.05    0.0072  0.056   0.0918] positive 36
hidden row sums vs output columns:
correlation, fc2 row with fc1 row sum [-0.3145  0.332  -0.1593  0.1508 -0.2251 -0.2184 -0.3685 -0.2041  0.1006  0.3025  0.3242 -0.3278]
correlation, fc2 row with fc1 bias [-0.0761  0.253  -0.1445 -0.0313 -0.0312 -0.2758 -0.3888 -0.1752  0.1096 -0.0911  0.1573 -0.159 ]
first 48 hidden columns, fc2:
[[ 0.0266  0.0909 -0.339   0.0355 -0.1779 -0.1963  0.0512 -0.1705 -0.0201 -0.0408 -0.1015 -0.0332 -0.053   0.0646 -0.0099  0.0033 -0.0028 -0.1796 -0.0155  0.0181 -0.1281 -0.1379 -0.0118 -0.2412 -0.1366  0.013  -0.2636
   0.0438  0.0647 -0.1583 -0.0244 -0.1263  0.0401 -0.0079 -0.0025  0.0396 -0.0756 -0.0746 -0.0021 -0.0967  0.0265 -0.2022 -0.0826 -0.2899 -0.1116 -0.051   0.0535 -0.2259]
 [-0.0671  0.1068  0.0201  0.095   0.0105 -0.0783 -0.0057 -0.0498  0.0379  0.0584  0.1317 -0.0793 -0.0713 -0.0587 -0.0531 -0.0208  0.0636  0.0317 -0.0732  0.0757 -0.0447 -0.0352 -0.0132 -0.0813 -0.0697  0.0731 -0.1255
   0.0843  0.0915  0.0645  0.0973  0.0795 -0.033  -0.0792 -0.1623 -0.1956 -0.0599 -0.1812  0.1116  0.0388 -0.0022 -0.1549 -0.0962  0.0568  0.0194 -0.0479  0.0888  0.0327]
 [ 0.1127  0.0229 -0.1192 -0.0338  0.1148  0.0726  0.1367  0.0464 -0.1779 -0.2041  0.1091  0.0724  0.0394  0.131  -0.1098 -0.1263  0.0747  0.0878 -0.3105  0.045   0.0782 -0.0535 -0.137  -0.2773 -0.1255  0.0412 -0.19
  -0.0067  0.0144 -0.1437 -0.0082 -0.0016 -0.2428  0.0653  0.0902  0.168   0.0892  0.0786  0.0783 -0.2457 -0.0885 -0.0091  0.1259 -0.022   0.0516  0.0657 -0.0214  0.04  ]
 [-0.0029  0.1085 -0.0645 -0.1334  0.02    0.0777  0.0521  0.0494 -0.0924 -0.0137 -0.1514 -0.1596  0.0242  0.0697 -0.0338  0.0931 -0.0922 -0.0018 -0.0237 -0.0617 -0.0942 -0.0038 -0.019   0.0488  0.0797 -0.0319 -0.0203
   0.0199 -0.1182  0.0993 -0.082   0.1029  0.1076 -0.048   0.0555 -0.0534  0.1007  0.0352 -0.1411  0.1252 -0.0587 -0.1081  0.0484 -0.0599  0.0705 -0.1815  0.0053  0.0139]
 [ 0.0424 -0.0254 -0.4525  0.0369 -0.0561 -0.0781 -0.0309 -0.07   -0.2495  0.0
... [6585 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll compare the suppressed output directions with the hidden-layer spectrum and unchanged trunk weights. These are parameter-space calculations, not activation estimates.
```python
# WHY: Compare parameter subspaces and identify hidden units carrying the largest shared suppression.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.asarray(W["conv6_w"]).reshape(128,-1)
Cs=np.asarray(W["conv6_w"]).sum(axis=2).reshape(128,128)
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10])
q=B[P,:128].mean(0)-B[M,:128].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("Strongest shared negative output directions:")
for i in np.argsort(q)[::-1][:35]:
    print(i,"shift",round(q[i],4),"A sum/bias",np.round([A[i,:128].sum(),A[i,-1]],4),
          "B missing",np.round(B[M,i],3),"B present",np.round(B[P,i],3))
print("shift correlations, A rowsum/bias/norm",
      np.corrcoef(np.vstack([q,A[:,:128].sum(1),A[:,-1],np.linalg.norm(A[:,:128],axis=1)]))[0,1:])
print("conv6 row norm percentiles",np.percentile(np.linalg.norm(C,axis=1),[0,10,25,50,75,90,100]))
ua,sa,va=np.linalg.svd(A[:,:128],full_matrices=False)
for name,X in [("conv6_flat",C),("conv6_spatialsum",Cs)]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(name,"spectrum",s[:24])
    print(name,"A input mode subspace overlap",np.linalg.svd(va[:12]@u[:,:12],compute_uv=False))
    print(name,"A individual mode projection",np.linalg.norm(va[:20]@u[:,:12],axis=1))
# Each B-to-A product is a comparison between trained weight tensors.
for name,Bx in [("raw",B[:,:128]),("missing-debiased",B[:,:128]+np.isin(np.arange(12),M)[:,None]*q)]:
    z=Bx-Bx.mean(0)
    print(name, "output singulars",np.linalg.svd(z,compute_uv=False))
    print(name,"row norms",np.linalg.norm(z,axis=1))
    print(name,"B A^T? mode-energy per class",
          np.linalg.norm(z@ua[:,:6],axis=1),np.linalg.norm(z@ua[:,6:12],axis=1))
np.savez("/work/weight_geometry.npz",q=q,ua=ua,sa=sa,va=va,C=C,Cs=Cs)
```

> **Reviewer note on this step (code): allowed.** Compares subspaces of the head and conv6 weights only.

**Test harness** (ran the program)

~~~~text
Strongest shared negative output directions:
49 shift 0.5335 A sum/bias [2.9504 0.0723] B missing [-0.512 -0.3   -0.578 -0.583 -0.616 -0.614] B present [ 0.049  0.007 -0.093 -0.011 -0.021  0.067]
2 shift 0.3016 A sum/bias [-0.728   0.0686] B missing [-0.339 -0.452 -0.247 -0.365 -0.366 -0.351] B present [ 0.02  -0.119 -0.065 -0.056  0.043 -0.135]
47 shift 0.269 A sum/bias [ 3.3409 -0.0242] B missing [-0.226 -0.277 -0.392 -0.096 -0.281 -0.341] B present [ 0.033  0.04   0.014  0.032  0.015 -0.134]
29 shift 0.2409 A sum/bias [3.1715 0.0675] B missing [-0.158 -0.042 -0.313 -0.315 -0.233 -0.166] B present [ 0.065 -0.144  0.099  0.099  0.046  0.053]
4 shift 0.2315 A sum/bias [2.4319 0.1547] B missing [-0.178 -0.056 -0.342 -0.129 -0.256 -0.328] B present [ 0.011  0.115  0.02  -0.006 -0.036 -0.004]
44 shift 0.1999 A sum/bias [1.655  0.0926] B missing [-0.112 -0.234 -0.211 -0.098 -0.168 -0.286] B present [ 0.019  0.052  0.07   0.059 -0.064 -0.045]
78 shift 0.1793 A sum/bias [-2.4109  0.0664] B missing [-0.281 -0.155 -0.287 -0.244 -0.418 -0.2  ] B present [-0.2    0.042 -0.035 -0.059 -0.001 -0.257]
63 shift 0.1716 A sum/bias [4.0928 0.0694] B missing [-0.179 -0.011 -0.292 -0.249 -0.043 -0.232] B present [ 0.04   0.003  0.002 -0.    -0.029  0.009]
52 shift 0.157 A sum/bias [-0.6511  0.0695] B missing [-0.008 -0.183 -0.239  0.027 -0.247 -0.156] B present [-0.045  0.075  0.07   0.081 -0.086  0.041]
98 shift 0.1562 A sum/bias [0.5566 0.0032] B missing [-0.241 -0.164 -0.099 -0.012 -0.297 -0.231] B present [ 0.043 -0.119  0.032 -0.095 -0.063  0.095]
7 shift 0.1543 A sum/bias [0.1241 0.0857] B missing [-0.171 -0.07  -0.117 -0.191 -0.15  -0.149] B present [-0.05   0.046  0.049  0.065  0.059 -0.091]
124 shift 0.1525 A sum/bias [0.3507 0.0296] B missing [-0.139 -0.083  0.063 -0.12  -0.241 -0.152] B present [ 0.04  -0.018 -0.017  0.079  0.033  0.126]
99 shift 0.1482 A sum/bias [0.109  0.0138] B missing [-0.16  -0.027 -0.305  0.013  0.002 -0.248] B present [ 0.073  0.087  0.06   0.084 -0.08  -0.06 ]
106 shift 0.1456 A sum/bias [-0.6905 -0.0551] B missing [ 0.02  -0.158 -0.134 -0.088 -0.151 -0.12 ] B present [-0.077  0.081  0.033  0.084 -0.018  0.138]
48 shift 0.1333 A sum/bias [-1.4855  0.1008] B missing [-0.13   0.056 -0.194 -0.065 -0.1   -0.187] B present [ 0.108  0.111  0.012  0.086 -0.079 -0.058]
43 shift 0.1316 A sum/bias [2.5578 0.0461] B missing [-0.29  -0.083  0.007  0.014 -0.263 -0.053] B present [ 0.057 -0.022 -0.06  -0.034  0.095  0.086]
103 shift 0.1307 A sum/bias [0.5774 0.1842] B missing [-0.055 -0.008 -0.142 -0.316 -0.207 -0.067] B present [-0.059 -0.089  0.058  0.074 -0.085  0.09 ]
17 shift 0.1286 A sum/bias [0.8193 0.0173] B missing [-0.18   0.048 -0.277 -0.029  0.031 -0.225] B present [ 0.032  0.088 -0.002  0.039 -0.084  0.067]
56 shift 0.1232 A sum/bias [1.4558 0.0412] B missing [-0.018  0.021 -0.239 -0.211 -0.047 -0.045] B present [ 0.071 -0.026  0.087  0.079 -0.034  0.023]
101 shift 0.1208 A sum/bias [3.4349 0.0115] B missing [-0.092 -0.221 -0.014 
... [4453 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The trunk and head share a strong low-dimensional parameter subspace. I’ll measure how much of the common suppression lies outside it, where removing it is less likely to discard breed distinctions.
```python
# WHY: Quantify suppression versus learned parameter subspaces, and inspect weight-only class geometry.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
Aw=A[:,:128]; Bw=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
uc,sc,vc=np.linalg.svd(C,full_matrices=False)
ua,sa,va=np.linalg.svd(Aw,full_matrices=False)
print("q norm",np.linalg.norm(q), "q normalized A-mode coefficients",q@ua[:,:24]/np.linalg.norm(q))
print("q A-mode cumulative",np.cumsum((q@ua)**2)[:24]/(q@q))
for k in [6,8,10,11,12,16,24]:
    L=Aw@uc[:,:k]
    U,S,V=np.linalg.svd(L,full_matrices=False)
    proj=U@U.T
    print("trunk k",k,"A-trunk singulars",S,
          "q retained fraction",np.linalg.norm(q@proj)/np.linalg.norm(q),
          "B norms retained",np.linalg.norm(Bw@proj,axis=1)/np.linalg.norm(Bw,axis=1))
print("class geometry: B times A, with feature-column centering")
H=np.eye(128)-np.ones((128,128))/128
T=Bw@Aw@H
T=T-T.mean(0)
print("row norms",np.linalg.norm(T,axis=1))
print("row cosine\n",T@T.T/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)))
print("A input singular overlaps constant",va[:20]@np.ones(128)/np.sqrt(128))
print("C output singular overlaps constant",uc[:,:20].T@np.ones(128)/np.sqrt(128))
print("C output singular overlaps bias",
      uc[:,:20].T@W["conv6_b"]/np.linalg.norm(W["conv6_b"]))
# Weight alignment with output matrix after projection out the generic hidden direction.
for generic_name,generic in [("constant",np.ones(128)),("A_rowsum",Aw.sum(1)),("common_suppression",q)]:
    generic=generic/np.linalg.norm(generic)
    print(generic_name,"B projection",Bw@generic)
```

> **Reviewer note on this step (code): allowed.** Uses weight products and projections only.

**Test harness** (ran the program)

~~~~text
q norm 1.1206975225391345 q normalized A-mode coefficients [ 0.179  -0.0904  0.0988  0.1421 -0.1219 -0.2449  0.2617  0.155   0.0792  0.0746  0.0778  0.0773 -0.1601  0.0875 -0.0874 -0.0768 -0.1049  0.0389 -0.0056  0.0635  0.0272  0.0173 -0.0567  0.0224]
q A-mode cumulative [0.0321 0.0402 0.05   0.0702 0.0851 0.1451 0.2136 0.2376 0.2439 0.2494 0.2555 0.2615 0.2871 0.2948 0.3024 0.3083 0.3193 0.3208 0.3208 0.3249 0.3256 0.3259 0.3291 0.3296]
trunk k 6 A-trunk singulars [2.9165 2.5132 2.2416 2.1575 1.9279 1.211 ] q retained fraction 0.402255879508574 B norms retained [0.3888 0.7422 0.7679 0.7237 0.4352 0.5914 0.4513 0.3048 0.7468 0.7545 0.7789 0.4107]
trunk k 8 A-trunk singulars [2.9798 2.544  2.2502 2.2177 1.9468 1.5799 1.3091 1.128 ] q retained fraction 0.49006713110520483 B norms retained [0.4683 0.8272 0.8085 0.7489 0.4804 0.6456 0.4648 0.3716 0.7659 0.7934 0.8004 0.469 ]
trunk k 10 A-trunk singulars [3.0293 2.5499 2.2514 2.2429 1.9575 1.5903 1.3311 1.1873 1.1474 1.0093] q retained fraction 0.5217464411272116 B norms retained [0.4869 0.8444 0.8194 0.7512 0.4943 0.7021 0.5306 0.4505 0.8013 0.803  0.8344 0.5468]
trunk k 11 A-trunk singulars [3.0404 2.5796 2.2702 2.243  1.9579 1.6507 1.3437 1.1877 1.1559 1.0334 0.8423] q retained fraction 0.5219888950913087 B norms retained [0.4876 0.8611 0.827  0.7512 0.4973 0.7045 0.5407 0.4556 0.8036 0.8033 0.8365 0.547 ]
trunk k 12 A-trunk singulars [3.044  2.583  2.278  2.2438 1.9594 1.6618 1.3451 1.1879 1.1599 1.0358 0.9023 0.8231] q retained fraction 0.5576962393392079 B norms retained [0.5521 0.8619 0.8404 0.7512 0.5392 0.7167 0.5663 0.4776 0.8049 0.8034 0.8367 0.5642]
trunk k 16 A-trunk singulars [3.097  2.5871 2.2945 2.2824 1.9734 1.6752 1.3569 1.2313 1.1688 1.0608 0.9623 0.8682 0.7859 0.7227 0.6934 0.6168] q retained fraction 0.5754674677944356 B norms retained [0.6034 0.8696 0.8481 0.7626 0.55   0.7258 0.5754 0.5017 0.8341 0.8126 0.8439 0.5811]
trunk k 24 A-trunk singulars [3.1321 2.6081 2.3184 2.2962 1.9748 1.7076 1.3764 1.2506 1.1932 1.0848 0.9799 0.8971 0.8894 0.8129 0.7506 0.711  0.6718 0.6474 0.6338 0.5959 0.5705 0.5562 0.5322 0.4861] q retained fraction 0.6146765440989845 B norms retained [0.6279 0.8816 0.8757 0.7922 0.6338 0.7586 0.6315 0.5423 0.8539 0.8246 0.8622 0.6485]
class geometry: B times A, with feature-column centering
row norms [1.5475 2.384  3.3492 1.5101 1.9728 2.9141 1.7841 1.2373 1.9242 1.9875 2.2571 1.7307]
row cosine
 [[ 1.      0.5931  0.3182 -0.0484  0.4193 -0.6687 -0.5271  0.6539 -0.2996 -0.6268 -0.0567 -0.4341]
 [ 0.5931  1.      0.0311 -0.1208  0.6438 -0.6984 -0.6101  0.6991 -0.1632 -0.4599 -0.1913 -0.3323]
 [ 0.3182  0.0311  1.     -0.0133  0.4099 -0.5597 -0.1599 -0.0247  0.3318 -0.5754 -0.3771 -0.8094]
 [-0.0484 -0.1208 -0.0133  1.     -0.0603 -0.1976 -0.1849  0.0074  0.5006 -0.1386 -0.2364 -0.1395]
 [ 0.4193  0.6438  0.4099 -0.0603  1.     -0.7997 -0.7502  0.3804  0.4039 -0.8227 -0.0924 -0.678 ]
 [-0.6687 -0.6984 -0.5597 -0.1976 -0.7997  1.      0.6883 -0.4535 -0.2803  0.83
... [1651 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll separate the shared drift into components inside and outside the trunk-aligned subspace, and check whether the residual within-group breed directions remain identifiable.
```python
# WHY: Inspect weight-only drift decompositions and the six within-group contrast directions.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
Aw=A[:,:128]; Bw=B[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10]); unaffected=np.array([2,3,8,10])
uc,sc,vc=np.linalg.svd(C,full_matrices=False)
Q=uc[:,:12]
L=Aw@Q
U,ss,V=np.linalg.svd(L,full_matrices=False)
Po=U@U.T
qp=q@Po; qr=q-qp
T=Bw[P]-Bw[P].mean(0)
ut,st,vt=np.linalg.svd(T,full_matrices=False)
Pco=vt[:5].T@vt[:5]
qc=q-q@Pco
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for name,d in [("q",q),("classpart",qp),("residual",qr),("coarse-null",qc)]:
    print(name,"norm",np.linalg.norm(d),"quantiles",np.percentile(d,[0,5,25,50,75,95,100]),
          "negative entries",np.sum(d<0),"row sum",d.sum())
    print(name, "B projections",Bw@d/np.linalg.norm(d))
# Parameter-space within-group contrasts: rows are coefficient combinations, never image features.
F=[]
for ids in [[0,1,4,7],[5,6,9,11]]:
    E=np.eye(12)[ids]
    F.append(null_space(np.ones((1,4))).T@E)
F=np.vstack(F)
H=np.eye(128)-np.ones((128,128))/128
for name,d in [("none",None),("q",q),("residual",qr),("coarse-null",qc)]:
    Bx=Bw.copy()
    if d is not None:
        baseline=(Bw[P]@d).mean()
        coeff=(baseline-Bw[M]@d)/(d@d)
        Bx[M]+=coeff[:,None]*d
    print("\nCorrection",name)
    print("missing row norms",np.linalg.norm(Bx[M],axis=1))
    print("fine B singulars",np.linalg.svd(F@Bx,compute_uv=False))
    print("fine BA singulars",np.linalg.svd(F@Bx@Aw@H,compute_uv=False))
    print("fine BA trunk singulars",np.linalg.svd(F@Bx@Aw@Q,compute_uv=False))
    print("group target-vs-missing contrast norms",
          np.linalg.norm(Bx[1]-Bx[[0,4,7]].mean(0)),
          np.linalg.norm(Bx[9]-Bx[[5,6,11]].mean(0)))
# Relative head strength on the unchanged trunk's parameter modes.
Fc=Bw[P]-Bw[P].mean(0)
coarse=Fc@Aw@Q
lost=null_space(coarse)
print("coarse rank / lost dims",np.linalg.matrix_rank(coarse),lost.shape)
print("lost A singulars",np.linalg.svd(Aw@Q@lost,compute_uv=False))
print("coarse A singulars",np.linalg.svd(Aw@Q@null_space(lost.T),compute_uv=False))
np.savez("/work/decomposition.npz",Q=Q,U=U,qp=qp,qr=qr,qc=qc,F=F,lost=lost)
```

> **Reviewer note on this step (code): allowed.** Weight-space decompositions; the coefficients are computed from weights, not from behavior.

**Test harness** (ran the program)

~~~~text
q norm 1.1206975225391345 quantiles [-0.1195 -0.0598 -0.0134  0.0408  0.0878  0.1766  0.5335] negative entries 40 row sum 6.238287497224519
q B projections [-0.9802  0.0464  0.0499  0.1169 -0.7545 -1.1342 -0.9891 -1.0973  0.2256  0.0631  0.0872 -1.1798]
classpart norm 0.6250087937568424 quantiles [-0.139  -0.0938 -0.0334  0.0044  0.0414  0.0837  0.127 ] negative entries 58 row sum 0.4108069776931246
classpart B projections [-0.3368  0.0657  0.3744  0.1651 -0.0302 -0.6692 -0.5041 -0.4034  0.4212 -0.0788  0.25   -0.6088]
residual norm 0.9302295118689641 quantiles [-0.0758 -0.0504  0.0044  0.0408  0.0764  0.1433  0.4501] negative entries 29 row sum 5.8274805195313935
residual B projections [-0.9546  0.0117 -0.1914  0.0299 -0.8886 -0.9168 -0.853  -1.0509 -0.0112  0.129  -0.063  -1.0123]
coarse-null norm 1.1067032075773002 quantiles [-0.0965 -0.0479 -0.0065  0.0368  0.085   0.1781  0.5349] negative entries 35 row sum 6.402684541992289
coarse-null B projections [-0.9477  0.0809  0.0809  0.0809 -0.796  -1.1691 -0.9717 -1.0796  0.0809  0.0809  0.0809 -1.1906]

Correction none
missing row norms [1.3772 1.3807 1.6203 1.4231 1.4126 1.3897]
fine B singulars [1.5352 1.0507 0.972  0.7641 0.6442 0.6254]
fine BA singulars [1.845  1.4672 1.3477 0.9498 0.7772 0.571 ]
fine BA trunk singulars [1.688  1.4062 1.2615 0.7969 0.6545 0.4555]
group target-vs-missing contrast norms 1.3276041323483818 1.4022670086117974

Correction q
missing row norms [0.9724 1.1605 1.1613 1.0279 0.8951 0.7409]
fine B singulars [1.0512 0.9783 0.8138 0.7551 0.6267 0.5279]
fine BA singulars [1.9182 1.6848 1.3222 0.9104 0.6192 0.4976]
fine BA trunk singulars [1.7679 1.5423 1.1966 0.7842 0.5361 0.3534]
group target-vs-missing contrast norms 0.8856302657828705 0.7824983724762524

Correction residual
missing row norms [0.9928 1.0569 1.336  1.1393 0.9441 0.9522]
fine B singulars [1.062  0.9742 0.9039 0.7509 0.6348 0.6108]
fine BA singulars [1.8217 1.4281 1.3461 0.8482 0.7263 0.5803]
fine BA trunk singulars [1.688  1.4062 1.2615 0.7969 0.6545 0.4555]
group target-vs-missing contrast norms 0.8998912031279848 0.9334714874581778

Correction coarse-null
missing row norms [1.0025 1.1311 1.1247 1.0429 0.9147 0.7214]
fine B singulars [1.0533 0.9784 0.7884 0.7479 0.6268 0.4874]
fine BA singulars [1.8082 1.6558 1.3579 0.8842 0.5929 0.4406]
fine BA trunk singulars [1.6586 1.5311 1.2397 0.7481 0.5032 0.3144]
group target-vs-missing contrast norms 0.8473698371702266 0.7395395720111295
coarse rank / lost dims 5 (12, 7)
lost A singulars [1.8071 1.3607 1.2473 1.2003 1.0409 0.9209 0.8292]
coarse A singulars [3.0318 2.5624 2.2623 2.2087 1.8456]

[passes left 50 of 50; replies left 84 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 7: Astra

I’ll also check whether the unchanged final convolution contains distinct weight clusters that corroborate the residual breed directions. This will remain a weight-space diagnostic.
```python
# WHY: Cluster convolution weight rows and compare them with head parameter directions, without evaluating inputs.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
# Spherical clustering of fixed convolution weight vectors.
X=C/np.linalg.norm(C,axis=1,keepdims=True)
rng=np.random.default_rng(817)
best=None
for restart in range(32):
    inds=[int(rng.integers(128))]
    for k in range(1,12):
        dist=np.maximum(0,1-(X@X[inds].T).max(1))
        dist[inds]=0
        inds.append(int(rng.choice(128,p=dist/dist.sum())))
    cent=X[inds].copy()
    for it in range(100):
        lab=np.argmax(X@cent.T,axis=1)
        old=cent.copy()
        for k in range(12):
            if np.any(lab==k): cent[k]=X[lab==k].mean(0)
            else: cent[k]=X[np.argmin((X@cent.T).max(1))]
        cent/=np.linalg.norm(cent,axis=1,keepdims=True)
        if np.max(np.abs(cent-old))<1e-9: break
    score=np.sum(np.max(X@cent.T,axis=1))
    if best is None or score>best[0]: best=(score,lab,cent)
score,lab,cent=best
print("cluster weight cosine mean",score/128)
print("cluster sizes",np.bincount(lab,minlength=12))
print("cluster center cosine:\n",cent@cent.T)
# Class direction scores are products/comparisons of weight tensors.
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10])
Bc=B[:,:128].copy()
coef=((Bc[P]@q).mean()-Bc[M]@q)/(q@q)
Bc[M]+=coef[:,None]*q
T=Bc@A[:,:128]
T-=T.mean(0)
for name,Ts in [("raw",B[:,:128]@A[:,:128]),("debiased",T)]:
    Z=np.column_stack([Ts[:,lab==k].mean(1) for k in range(12)])
    Z-=Z.mean(0)
    Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    rr,cc=linear_sum_assignment(-Z)
    print(name,"cluster association by breed",cc)
    print(name,"association matrix\n",Z[:,cc])
np.savez("/work/trunk_clusters.npz",labels=lab,centers=cent)
```

> **Reviewer note on this step (code): allowed.** Clusters conv6 weight rows and matches them to head directions using weights only.

**Test harness** (ran the program)

~~~~text
cluster weight cosine mean 0.6152605674798899
cluster sizes [13 10  8 14 13  4 10 14  6 13  9 14]
cluster center cosine:
 [[ 1.     0.11  -0.289 -0.196  0.183 -0.082  0.342  0.172  0.124 -0.179  0.042  0.382]
 [ 0.11   1.    -0.02  -0.052  0.327  0.29  -0.266  0.072  0.253 -0.247 -0.045 -0.029]
 [-0.289 -0.02   1.    -0.023 -0.037  0.1    0.074  0.166  0.033  0.342  0.464 -0.142]
 [-0.196 -0.052 -0.023  1.    -0.094  0.178 -0.216  0.055 -0.234  0.027 -0.157  0.449]
 [ 0.183  0.327 -0.037 -0.094  1.     0.065 -0.167 -0.153  0.274  0.48  -0.164  0.059]
 [-0.082  0.29   0.1    0.178  0.065  1.    -0.188 -0.099  0.051  0.023 -0.037  0.256]
 [ 0.342 -0.266  0.074 -0.216 -0.167 -0.188  1.     0.364  0.456 -0.073  0.208 -0.255]
 [ 0.172  0.072  0.166  0.055 -0.153 -0.099  0.364  1.     0.13   0.024  0.082 -0.046]
 [ 0.124  0.253  0.033 -0.234  0.274  0.051  0.456  0.13   1.    -0.079  0.146 -0.396]
 [-0.179 -0.247  0.342  0.027  0.48   0.023 -0.073  0.024 -0.079  1.    -0.061  0.004]
 [ 0.042 -0.045  0.464 -0.157 -0.164 -0.037  0.208  0.082  0.146 -0.061  1.    -0.02 ]
 [ 0.382 -0.029 -0.142  0.449  0.059  0.256 -0.255 -0.046 -0.396  0.004 -0.02   1.   ]]
raw cluster association by breed [ 8 10  1  4  2  5  0  6  9  3  7 11]
raw association matrix
 [[ 0.376 -0.261 -0.194 -0.273 -0.067 -0.277  0.052  0.42  -0.161 -0.334  0.26  -0.461]
 [ 0.25   0.34  -0.201 -0.19   0.446 -0.114  0.091  0.675  0.068 -0.136  0.086 -0.198]
 [ 0.584  0.055  0.461  0.192  0.135  0.288 -0.127 -0.108 -0.255 -0.293 -0.059 -0.35 ]
 [ 0.147 -0.483  0.017  0.616  0.015 -0.131 -0.17  -0.055  0.479  0.231 -0.092 -0.156]
 [ 0.251  0.257 -0.06  -0.203  0.647  0.179 -0.32   0.15   0.124 -0.27  -0.059 -0.399]
 [-0.461 -0.177 -0.08  -0.023 -0.55   0.112  0.13  -0.32  -0.044  0.298 -0.124  0.456]
 [-0.334 -0.153  0.043  0.132 -0.509 -0.217  0.31  -0.461 -0.32  -0.137 -0.26   0.208]
 [ 0.305 -0.165 -0.368 -0.388  0.033 -0.171  0.046  0.643 -0.049 -0.117 -0.097 -0.349]
 [ 0.091  0.081  0.248  0.386  0.427  0.294 -0.42  -0.25   0.443 -0.001 -0.17  -0.206]
 [-0.388  0.043  0.037  0.031 -0.389 -0.043  0.313 -0.156 -0.133  0.437 -0.034  0.6  ]
 [-0.292  0.174 -0.012 -0.263  0.226 -0.022 -0.116  0.022  0.133  0.373  0.69   0.342]
 [-0.568 -0.123 -0.368 -0.095 -0.439 -0.375  0.225 -0.156  0.015  0.035 -0.094  0.314]]
debiased cluster association by breed [ 8 10  1  4  2  5  0  6  9  3  7 11]
debiased association matrix
 [[ 0.523 -0.147 -0.027 -0.144  0.142 -0.168 -0.032  0.453 -0.085 -0.273  0.33  -0.487]
 [ 0.148  0.289 -0.33  -0.288  0.327 -0.193  0.156  0.684  0.022 -0.179  0.034 -0.179]
 [ 0.562  0.004  0.427  0.149  0.036  0.268 -0.096 -0.149 -0.323 -0.353 -0.111 -0.366]
 [-0.09  -0.618 -0.21   0.433 -0.279 -0.266 -0.049 -0.126  0.369  0.159 -0.206 -0.087]
 [ 0.29   0.273  0.008 -0.137  0.665  0.199 -0.321  0.156  0.139 -0.226 -0.022 -0.378]
 [-0.411 -0.125  0.037  0.07  -0.481  0.214  0.086 -0.337  0.005  0.391 -0.079  0.502]
 [-0.24  -0.078  0.234  0.3   -0.413 -0.165  0.302 -0.528 -0.327 -
... [534 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The convolution clusters broadly agree with the surviving class directions, though some affected-breed assignments are weak. I’ll quantify that agreement against the unaffected rows before deciding whether to use them as a repair prior.
```python
# WHY: Compare predeclared convolution-derived weight dictionaries with unaffected head weight contrasts.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
K=np.load("/work/trunk_clusters.npz"); labs=K["labels"]; cent=K["centers"]
Aw=A[:,:128]; Bw=B[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10]); una=np.array([2,3,8,10])
Bc=Bw.copy()
Bc[M]+=(((Bw[P]@q).mean()-Bw[M]@q)/(q@q))[:,None]*q
Z=np.column_stack([(Bc@Aw)[:,labs==k].mean(1) for k in range(12)])
Z-=Z.mean(0); Z/=np.linalg.norm(Z,axis=1,keepdims=True)
_,order=linear_sum_assignment(-Z)
X=C/np.linalg.norm(C,axis=1,keepdims=True)
hard=np.stack([(labs==k).astype(float) for k in order])
soft=cent[order]@X.T
soft_raw=cent[order]@C.T
Hc=np.eye(12)-np.ones((12,12))/12
Hf=np.eye(128)-np.ones((128,128))/128
templates={"hard":Hc@hard@Hf, "soft":Hc@soft@Hf, "soft_raw":Hc@soft_raw@Hf}
e,v=np.linalg.eigh(templates["soft"]@templates["soft"].T)
templates["soft_whitened"]=(v*np.where(e>1e-8,1/np.sqrt(np.maximum(e,1e-8)),0))@v.T@templates["soft"]
Target=(Bw[una]-Bw[una].mean(0))@Aw@Hf
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("cluster assignment",order)
print("Unchanged output weight contrast norms",np.linalg.norm(Target,axis=1))
for name,T in templates.items():
    Tu=T[una]-T[una].mean(0)
    scale=np.sum(Tu*Target)/np.sum(Tu*Tu)
    cos=np.sum(Tu*Target,axis=1)/(np.linalg.norm(Tu,axis=1)*np.linalg.norm(Target,axis=1))
    print(name,"scale",scale,"global cosine",np.sum(Tu*Target)/np.linalg.norm(Tu)/np.linalg.norm(Target),
          "per-unaffected cosine",cos)
    Temp=scale*T
    Curr=Bc@Aw@Hf
    print(name,"class weight cosines",np.sum(Temp*Curr,axis=1)/np.linalg.norm(Temp,axis=1)/np.linalg.norm(Curr,axis=1))
    print(name,"current/template relative row norms",np.linalg.norm(Curr,axis=1)/np.linalg.norm(Temp,axis=1))
# Incoming and outgoing weight leverage of candidate residual-branch rows.
uc=np.linalg.svd(C,full_matrices=False)[0][:,:12]
leverage=np.linalg.norm(Aw@uc,axis=1)
outspread=np.linalg.norm(Bw-Bw.mean(0),axis=0)
print("Low-leverage hidden rows: index, A norm, A sum, bias, output norm, signal norm")
rank=np.argsort(outspread*leverage)
for i in rank[:24]:
    print(i, np.round([np.linalg.norm(Aw[i]),Aw[i].sum(),A[i,-1],outspread[i],leverage[i]],4))
np.savez("/work/template_geometry.npz",order=order,**templates)
```

> **Reviewer note on this step (code): allowed.** The scale is a comparison between weight tensors, not a fit to behavior.

**Test harness** (ran the program)

~~~~text
cluster assignment [ 8 10  1  4  2  5  0  6  9  3  7 11]
Unchanged output weight contrast norms [2.7037 1.4701 1.2759 2.439 ]
hard scale 0.2493801891303824 global cosine 0.36951940805598027 per-unaffected cosine [0.3633 0.2168 0.4348 0.4944]
hard class weight cosines [0.323  0.2225 0.3841 0.3728 0.4586 0.1176 0.1251 0.276  0.4079 0.3792 0.4128 0.3225]
hard current/template relative row norms [3.052  2.9159 4.3113 1.7469 3.4563 5.3486 1.7971 1.8479 2.3403 2.4567 2.8233 1.3007]
soft scale 0.5160720400848046 global cosine 0.5855546892330535 per-unaffected cosine [0.6247 0.416  0.6693 0.6416]
soft class weight cosines [0.6416 0.4489 0.6727 0.5981 0.754  0.5118 0.2321 0.4181 0.6038 0.5471 0.5555 0.6069]
soft current/template relative row norms [1.38   1.5995 2.5122 1.0613 1.8062 2.2966 1.0745 0.9301 1.4647 1.335  1.8849 0.7146]
soft_raw scale 0.7799120618121066 global cosine 0.5875056498558504 per-unaffected cosine [0.6193 0.4211 0.6705 0.6502]
soft_raw class weight cosines [0.6296 0.4451 0.6659 0.592  0.7524 0.4911 0.2517 0.4142 0.603  0.5224 0.5659 0.6044]
soft_raw current/template relative row norms [1.4273 1.6314 2.5243 1.0595 1.6782 2.2292 1.029  0.9729 1.4391 1.3285 1.9163 0.744 ]
soft_whitened scale 1.0962321853897627 global cosine 0.4598650234446463 per-unaffected cosine [0.4294 0.2842 0.5211 0.637 ]
soft_whitened class weight cosines [0.4667 0.1906 0.4065 0.4522 0.5293 0.311  0.1768 0.3219 0.4515 0.3742 0.6465 0.4009]
soft_whitened current/template relative row norms [1.7342 2.0041 3.1103 1.4185 2.249  2.5017 1.4593 1.3331 1.9004 2.0612 2.3688 1.0913]
Low-leverage hidden rows: index, A norm, A sum, bias, output norm, signal norm
57 [ 0.6146 -3.1326  0.0299  0.1482  0.2694]
67 [ 0.6688 -3.4221 -0.0676  0.1487  0.3508]
68 [ 0.6306 -3.3616 -0.0532  0.169   0.3351]
22 [ 0.647  -2.684  -0.0467  0.1814  0.3144]
86 [ 0.6776 -2.9807 -0.0975  0.1584  0.366 ]
33 [ 0.6488 -3.8412 -0.0803  0.1951  0.3167]
100 [ 0.68   -3.3575 -0.1044  0.1913  0.3411]
122 [ 0.7031 -2.815   0.041   0.2226  0.3288]
60 [ 0.7547 -2.9596  0.0696  0.1669  0.4768]
40 [ 0.7127 -3.179  -0.0894  0.1858  0.4397]
20 [ 0.7184 -2.4569 -0.0759  0.2103  0.4367]
127 [ 0.7115 -0.1169  0.0722  0.247   0.4402]
76 [0.6875 2.0135 0.1177 0.2548 0.4493]
92 [ 0.7369 -2.9116  0.0397  0.2516  0.4707]
95 [ 0.7489 -1.4027  0.0655  0.2696  0.4417]
15 [0.7582 0.9582 0.0606 0.2456 0.4934]
102 [ 0.7245 -1.1367  0.087   0.2512  0.487 ]
96 [0.7213 1.2906 0.0754 0.3016 0.4084]
115 [ 0.7532 -0.1831 -0.0245  0.2521  0.4905]
34 [ 0.823  -1.7882 -0.0552  0.2551  0.5122]
75 [ 0.7901  0.4619 -0.0916  0.2606  0.5069]
14 [ 0.7381 -1.2606  0.0148  0.2732  0.4853]
77 [0.7411 1.1647 0.1271 0.2768 0.4827]
87 [ 0.7426 -1.7329 -0.0116  0.2716  0.4922]

[passes left 50 of 50; replies left 82 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 9: Astra

The cluster prior is only moderately aligned with the unaffected head, so I won’t replace the classifier with it. I’ll instead examine a conservative repair of the six weakened within-group directions, while retaining the coarse classifier.
```python
# WHY: Measure the six fine-class parameter directions after excluding coarse task directions and the channel-common direction.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]
E=np.load("/work/decomposition.npz"); F=E["F"]
Templates=np.load("/work/template_geometry.npz")
Aw=A[:,:128]; Bw=B[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10]); una=np.array([2,3,8,10])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:11]
co=(Bw[P]-Bw[P].mean(0))@Aw@Q
N=null_space(co)
Qf=Q@N
Df=F@Bw@Aw@Qf
u,s,v=np.linalg.svd(Df,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("fine feature subspace shape",Qf.shape)
print("fine head singulars",s)
print("trunk singulars in fine subspace",np.linalg.svd(Qf.T@C,compute_uv=False))
print("fine label singular directions (rows=breeds)\n",F.T@u)
T=Templates["soft"]
Tfine=F@T@Qf
print("fine template singulars",np.linalg.svd(Tfine,compute_uv=False))
print("head-template fine cosine",np.sum(Tfine*Df)/np.linalg.norm(Tfine)/np.linalg.norm(Df))
print("per-group fine cosines",
      np.sum(Tfine[:3]*Df[:3])/np.linalg.norm(Tfine[:3])/np.linalg.norm(Df[:3]),
      np.sum(Tfine[3:]*Df[3:])/np.linalg.norm(Tfine[3:])/np.linalg.norm(Df[3:]))
print("head/template fine cross-mode diagonal",np.diag(u.T@Tfine@v.T))
# Output common suppression estimated outside this fixed, healthy-trunk-aligned signal subspace.
Qh=np.linalg.qr(Aw@Q,mode="reduced")[0]
q=Bw[P].mean(0)-Bw[M].mean(0)
qr=q-Qh@(Qh.T@q)
coef=((Bw[P]@qr).mean()-Bw[M]@qr)/(qr@qr)
print("drift direction norm and signs",np.linalg.norm(qr),np.sum(qr<0))
print("missing correction coefficients",coef)
Bcorr=B.copy()
Bcorr[M,:128]+=coef[:,None]*qr
print("corrected missing means",Bcorr[M,:128].mean(1))
print("corrected row norms",np.linalg.norm(Bcorr[:,:128],axis=1))
print("fine corrected weight bias",F@Bcorr[:,-1])
print("fine corrected row mean",F@Bcorr[:,:128].mean(1))
# Ratios of head/trunk parameter strength on unaffected contrast directions.
Du=(Bw[una]-Bw[una].mean(0))@Aw@Q
Uc,Sc,Vc=np.linalg.svd(Du,full_matrices=False)
Qc=Q@Vc[:3].T
print("unaffected contrast singulars",Sc[:3])
print("trunk norms on unaffected singular dirs",np.linalg.norm(Qc.T@C,axis=1))
print("head/trunk ratios",Sc[:3]/np.linalg.norm(Qc.T@C,axis=1))
np.savez("/work/fine_geometry.npz",Q=Q,Qf=Qf,Df=Df,F=F,qr=qr,Bcorr=Bcorr)
```

> **Reviewer note on this step (code): allowed.** Analyzes fine-class directions in weight space only.

**Test harness** (ran the program)

~~~~text
fine feature subspace shape (128, 6)
fine head singulars [0.8566 0.6402 0.4744 0.23   0.1482 0.0018]
trunk singulars in fine subspace [2.0142 1.5689 1.351  1.2852 1.1112 1.0015]
fine label singular directions (rows=breeds)
 [[ 0.0279 -0.4018 -0.6153 -0.246  -0.2131  0.3213]
 [-0.1545  0.1498 -0.2595  0.6237  0.2743 -0.4148]
 [ 0.      0.      0.      0.      0.      0.    ]
 [ 0.      0.      0.      0.      0.      0.    ]
 [-0.1522  0.3569  0.2609 -0.6018 -0.1537 -0.3815]
 [ 0.7082 -0.2414 -0.0076 -0.0431 -0.0326 -0.4326]
 [-0.494  -0.275   0.2226  0.2424 -0.564  -0.063 ]
 [ 0.2788 -0.1049  0.6139  0.2241  0.0925  0.475 ]
 [ 0.      0.      0.      0.      0.      0.    ]
 [ 0.1229  0.7112 -0.2423  0.0701 -0.1201  0.3886]
 [ 0.      0.      0.      0.      0.      0.    ]
 [-0.3371 -0.1949  0.0273 -0.2694  0.7167  0.107 ]]
fine template singulars [2.7936 1.8327 1.2653 0.5444 0.3394 0.0329]
head-template fine cosine 0.7265367683035306
per-group fine cosines 0.5866500002836207 0.789404444851689
head/template fine cross-mode diagonal [1.8973 1.9942 0.0655 0.7953 0.3517 0.3419]
drift direction norm and signs 1.033779770034391 39
missing correction coefficients [0.9987 0.9183 1.0021 0.8987 1.0951 1.0871]
corrected missing means [-0.0225 -0.0272 -0.0449 -0.0263 -0.0155 -0.0239]
corrected row norms [0.9693 0.8847 1.4943 0.7921 1.0513 1.2889 1.1225 0.9128 1.0488 0.8821 1.2635 0.8869]
fine corrected weight bias [ 0.0173 -0.0077 -0.0433 -0.0077 -0.0072  0.1315]
fine corrected row mean [ 0.0195 -0.009   0.0026  0.0049  0.029   0.0073]
unaffected contrast singulars [3.0953 1.8571 1.0443]
trunk norms on unaffected singular dirs [1.9632 1.896  1.9775]
head/trunk ratios [1.5766 0.9795 0.5281]

[passes left 50 of 50; replies left 81 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 10: Astra

I’ll check whether the nearly vanished fine direction is an artifact of the subspace cutoff, and measure how much a modest restoration would alter the retained coarse weight products.
```python
# WHY: Test robustness of parameter-space fine directions to the spectral cutoff; no network is evaluated.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.load("/work/weight_geometry.npz")["C"]
F=np.load("/work/decomposition.npz")["F"]
T=np.load("/work/template_geometry.npz")["soft"]
Aw=A[:,:128]; Bw=B[:,:128]
P=np.array([1,2,3,8,9,10]); M=np.array([0,4,5,6,7,11])
H=np.eye(128)-np.ones((128,128))/128
uC,sC,vC=np.linalg.svd(H@C,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("centered trunk spectrum",sC[:24])
for k in [10,11,12,13,14,16,20]:
    Q=uC[:,:k]
    coarse=(Bw[P]-Bw[P].mean(0))@Aw@Q
    Qf=Q@null_space(coarse)
    Df=F@Bw@Aw@Qf
    ud,sd,vd=np.linalg.svd(Df,full_matrices=False)
    Tf=F@T@Qf
    print("k",k,"fine singulars",sd)
    print("  template diagonal",np.diag(ud.T@Tf@vd.T),
          "cosine",np.sum(Tf*Df)/np.linalg.norm(Tf)/np.linalg.norm(Df))
    # Rank-six incoming restoration along the strongest residual fine directions.
    R=Qf@vd[:min(6,vd.shape[0])].T
    change=0.5*Aw@R@R.T
    print("  modest incoming edit frob",np.linalg.norm(change),
          "max entry",np.max(np.abs(change)),
          "relative row change median/max",
          np.percentile(np.linalg.norm(change,axis=1)/np.linalg.norm(Aw,axis=1),[50,100]))
    print("  coarse weight-product discrepancy",
          np.linalg.norm((Bw[P]-Bw[P].mean(0))@change))
```

> **Reviewer note on this step (code): allowed.** Tests spectral-cutoff sensitivity on weights only; no network is run.

**Test harness** (ran the program)

~~~~text
centered trunk spectrum [2.23435 2.21203 2.04033 1.95656 1.8815  1.65376 1.49837 1.25461 1.15956 1.05949 0.98385 0.84391 0.82568 0.79893 0.78384 0.74259 0.69954 0.68664 0.6655  0.65245 0.645   0.63273
 0.60527 0.59168]
k 10 fine singulars [0.85289 0.62547 0.47264 0.22345 0.10242]
  template diagonal [1.90824 2.05003 0.05891 0.78817 0.29047] cosine 0.737295710824751
  modest incoming edit frob 1.400982604787325 max entry 0.06537217101688704 relative row change median/max [0.14003 0.2946 ]
  coarse weight-product discrepancy 5.037919636639762e-16
k 11 fine singulars [0.85659 0.64024 0.47443 0.23003 0.14822 0.00182]
  template diagonal [1.89731 1.99419 0.06549 0.79528 0.35169 0.34194] cosine 0.7265367683035306
  modest incoming edit frob 1.4670163980611384 max entry 0.06611199811650696 relative row change median/max [0.14672 0.29825]
  coarse weight-product discrepancy 4.3597026881863545e-16
k 12 fine singulars [0.85699 0.66809 0.47772 0.23262 0.16177 0.14611]
  template diagonal [1.88107 2.02984 0.11878 0.81306 0.45715 0.35785] cosine 0.7247194901642501
  modest incoming edit frob 1.45670832253001 max entry 0.06694233957139244 relative row change median/max [0.14737 0.29519]
  coarse weight-product discrepancy 5.090808282609916e-16
k 13 fine singulars [0.86121 0.6681  0.49254 0.24201 0.2031  0.14696]
  template diagonal [1.91117 2.02781 0.05776 0.66613 0.42163 0.37272] cosine 0.7083025148308905
  modest incoming edit frob 1.4569452563729075 max entry 0.06626885008208333 relative row change median/max [0.1441  0.29327]
  coarse weight-product discrepancy 4.83138679467853e-16
k 14 fine singulars [0.8673  0.67041 0.49444 0.27621 0.20595 0.14849]
  template diagonal [1.90821 2.04099 0.06061 0.41379 0.51331 0.36459] cosine 0.6982278729597685
  modest incoming edit frob 1.4546429795666591 max entry 0.06494322082811237 relative row change median/max [0.14406 0.29266]
  coarse weight-product discrepancy 6.264521985606986e-16
k 16 fine singulars [0.8675  0.68813 0.50152 0.30914 0.23371 0.15275]
  template diagonal [1.90175 1.90567 0.11322 0.34197 0.70893 0.317  ] cosine 0.6828479928074269
  modest incoming edit frob 1.460512880526161 max entry 0.06587376022119314 relative row change median/max [0.14497 0.29347]
  coarse weight-product discrepancy 4.481631045922614e-16
k 20 fine singulars [0.87618 0.70208 0.54048 0.31936 0.26868 0.16203]
  template diagonal [1.93156 1.89279 0.03655 0.32711 0.61885 0.18477] cosine 0.6556940014044167
  modest incoming edit frob 1.449490591353882 max entry 0.07904382515680107 relative row change median/max [0.14023 0.2939 ]
  coarse weight-product discrepancy 3.935584574498565e-16

[passes left 50 of 50; replies left 80 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 11: Astra

I’ll measure the remaining target-versus-sibling imbalance in weight space. This distinguishes a shared offset correction from the additional change needed to undo each target’s broadened label.
```python
# WHY: Compare target rows with sibling-row geometry after several analytically defined drift corrections.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.load("/work/weight_geometry.npz")["C"]
Aw=A[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:12]
L=np.vstack([Aw@Q,np.zeros((1,12))])
Uh=np.linalg.qr(L,mode="reduced")[0]
q=B[P].mean(0)-B[M].mean(0)
qr=q-Uh@(Uh.T@q)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for name,d in [("full",q),("trunk-residual",qr)]:
    Bx=B.copy()
    coef=((B[P]@d).mean()-B[M]@d)/(d@d)
    Bx[M]+=coef[:,None]*d
    print("\n",name,"biases",Bx[:,-1],"row means",Bx[:,:128].mean(1))
    for metric,X in [("head",Bx[:,:128]),("input-linear",Bx[:,:128]@Aw@H)]:
        X=X-X.mean(0)
        print(metric)
        for target,ids in [(1,[0,4,7]),(9,[5,6,11])]:
            S=X[ids].mean(0)
            v=np.mean(np.sum(X[ids]**2,axis=1))
            cross=(np.sum(X[ids]@X[ids].T)-3*v)/6
            current=np.dot(X[target],S)/(S@S)
            expected=cross/(S@S)
            sibling_resid=np.mean(np.sum((X[ids]-S)**2,axis=1))
            e=X[target]-current*S
            expected_var=max(v-cross*cross/(S@S),0)
            print(target,"sib variance/cross",v,cross,"regression current/exchangeable",current,expected,
                  "unique norm/expected",np.linalg.norm(e),np.sqrt(expected_var))
        print("pairwise centered target-sibling cos",
              [(t,[float(X[t]@X[c]/np.linalg.norm(X[t])/np.linalg.norm(X[c])) for c in ids])
               for t,ids in [(1,[0,4,7]),(9,[5,6,11])]])
np.savez("/work/augmented_drift.npz",Q=Q,qr=qr,q=q)
```

> **Reviewer note on this step (code): allowed.** Measures row geometry of the weight matrices.

**Test harness** (ran the program)

~~~~text

 full biases [ 0.0383 -0.0267  0.0475 -0.0984  0.0046 -0.046  -0.0245 -0.0083  0.1808 -0.0959  0.0835  0.1266] row means [-0.0169  0.0014 -0.0515 -0.0016 -0.028  -0.0325 -0.016  -0.0087 -0.0264 -0.0022 -0.0352 -0.0135]
head
1 sib variance/cross 0.8118171974929599 0.07582576326319845 regression current/exchangeable 0.6239233484014157 0.23610241216820768 unique norm/expected 0.8596181567855867 0.891018828017693
9 sib variance/cross 0.8033517521235997 0.08005848594787864 regression current/exchangeable 0.9206483676125612 0.2492820491792223 unique norm/expected 0.7811944961931692 0.8850958189328014
pairwise centered target-sibling cos [(1, [0.21179078021214812, 0.18666161789155902, 0.34544474915328444]), (9, [0.529811728177, 0.14348518146404537, 0.39110734200316255])]
input-linear
1 sib variance/cross 3.056240812012954 1.7896299281281838 regression current/exchangeable 0.9829326269689151 0.8091160038696628 unique norm/expected 1.8320260761850102 1.268157165401957
9 sib variance/cross 3.358698962509021 1.638400852880151 regression current/exchangeable 1.364828964378584 0.7407432843982276 unique norm/expected 1.1602367725052376 1.464603882824882
pairwise centered target-sibling cos [(1, [0.5045042893862964, 0.4819267253624532, 0.6856587848485097]), (9, [0.8277986186444788, 0.5719803623834742, 0.7665487373204627])]

 trunk-residual biases [ 0.0405 -0.0267  0.0475 -0.0984  0.0161 -0.0527 -0.0297 -0.0063  0.1808 -0.0959  0.0835  0.1227] row means [-0.0234  0.0014 -0.0515 -0.0016 -0.0277 -0.0451 -0.0267 -0.0161 -0.0264 -0.0022 -0.0352 -0.0248]
head
1 sib variance/cross 0.790304458760612 0.03232062031179798 regression current/exchangeable 0.81084992987775 0.11341288809948132 unique norm/expected 0.8059040555378789 0.8869266507811592
9 sib variance/cross 0.9473378700951368 0.2236402206878787 regression current/exchangeable 0.6074314825615116 0.4810783398907338 unique norm/expected 0.7778761332732154 0.9163784174639944
pairwise centered target-sibling cos [(1, [0.22316334646844924, 0.28853755366831557, 0.34867244901265554]), (9, [0.49883455828223366, 0.12404314006818662, 0.36446216444935764])]
input-linear
1 sib variance/cross 2.5904741108987452 1.1389435193159858 regression current/exchangeable 1.5400598359281796 0.7018441017419838 unique norm/expected 1.3051653496053226 1.3383248184389183
9 sib variance/cross 4.736227571895772 2.9721185289062952 regression current/exchangeable 0.9360671682408707 0.8348284363881979 unique norm/expected 0.8755701869100698 1.5016719041283746
pairwise centered target-sibling cos [(1, [0.6190288431607043, 0.6660988881157036, 0.7447335737104763]), (9, [0.8783856110822508, 0.6848158663460968, 0.7966532650546441])]

[passes left 50 of 50; replies left 79 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 12: Astra

I’ll estimate a nonnegative shared drift, consistent with the positive gradients on removed-label output rows. I’ll constrain it away from the trunk-aligned class subspace to avoid deleting surviving breed information.
```python
# WHY: Solve a weight-only convex projection for the common, nonnegative output-layer suppression direction.
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.load("/work/weight_geometry.npz")["C"]
Aw=A[:,:128]
M=np.array([0,4,5,6,7,11]); una=np.array([2,3,8,10])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:12]
L=np.vstack([Aw@Q,np.zeros((1,12))])
Uh=np.linalg.qr(L,mode="reduced")[0]
q=B[una].mean(0)-B[M].mean(0)
qr=q-Uh@(Uh.T@q)
result=minimize(lambda d: .5*np.sum((d-qr)**2),np.maximum(qr,0),
                jac=lambda d:d-qr,
                method="SLSQP",bounds=Bounds(np.zeros(129),np.full(129,np.inf)),
                constraints=[LinearConstraint(Uh.T,np.zeros(12),np.zeros(12))],
                options={"ftol":1e-13,"maxiter":1000})
d=result.x
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("QP status",result.success,result.message)
print("norm raw/residual/positive constrained",np.linalg.norm(q),np.linalg.norm(qr),np.linalg.norm(d))
print("orthogonality residual",np.linalg.norm(Uh.T@d))
print("positive support",np.sum(d>1e-8),"bias component",d[-1],"sum feature components",d[:128].sum())
print("raw and constrained direction cosine",q@d/np.linalg.norm(q)/np.linalg.norm(d))
baseline=(B[una]@d).mean()
affected=np.array([0,1,4,5,6,7,9,11])
coef=(baseline-B[affected]@d)/(d@d)
Bc=B.copy(); Bc[affected]+=coef[:,None]*d
print("affected indices",affected,"coefficients",coef)
print("repaired row means",Bc[:,:128].mean(1))
print("repaired biases",Bc[:,-1])
print("repaired row norms",np.linalg.norm(Bc[:,:128],axis=1))
print("drift residual in common mean", (Bc[una].mean(0)-Bc[M].mean(0))@d)
for metric, X in [("weights",Bc[:,:128]),("weight product",Bc[:,:128]@Aw@H)]:
    X-=X.mean(0)
    print(metric)
    for t,ids in [(1,[0,4,7]),(9,[5,6,11])]:
        S=X[ids].mean(0)
        var=np.mean(np.sum(X[ids]**2,axis=1))
        cross=(np.sum(X[ids]@X[ids].T)-3*var)/6
        r=X[t]@S/(S@S); rh=cross/(S@S)
        e=X[t]-r*S
        gain=np.sqrt(max(var-cross*cross/(S@S),0)/(e@e))
        print(t,"coarse regression observed/restored",r,rh,"unique gain",gain)
np.savez("/work/positive_drift.npz",d=d,Q=Q,Bcorr=Bc,coef=coef,affected=affected)
```

> **Reviewer note on this step (code): allowed.** A QP projection of a weight-derived direction; the objective uses weights only.

**Test harness** (ran the program)

~~~~text
QP status True Optimization terminated successfully
norm raw/residual/positive constrained 1.1897239336636476 1.0185768507739075 0.9398663661376351
orthogonality residual 1.0904982847399007e-16
positive support 69 bias component 0.11213897851606208 sum feature components 5.278554138273565
raw and constrained direction cosine 0.7899869369219139
affected indices [ 0  1  4  5  6  7  9 11] coefficients [ 0.98335 -0.05027  0.94605  1.00096  0.87079  1.12134 -0.13942  1.07752]
repaired row means [-0.02321 -0.00068 -0.05154 -0.00163 -0.02609 -0.04499 -0.02752 -0.01449 -0.02643 -0.00796 -0.03522 -0.02434]
repaired biases [ 0.07751 -0.03238  0.04745 -0.09841  0.05437 -0.01531  0.00127  0.03846  0.1808  -0.11153  0.08346  0.16366]
repaired row norms [0.99196 0.88483 1.49434 0.79209 1.03152 1.30453 1.14773 0.91099 1.04885 0.87476 1.26355 0.90668]
drift residual in common mean -1.734723475976807e-16
weights
1 coarse regression observed/restored 0.6878413882204145 0.16555215323547143 unique gain 1.0548508342525815
9 coarse regression observed/restored 0.470496472716695 0.5287256631520304 unique gain 1.1131522953483275
weight product
1 coarse regression observed/restored 1.5310035931040595 0.7015956026586176 unique gain 0.9972652144198416
9 coarse regression observed/restored 0.9301306318591894 0.8354664421639475 unique gain 1.6432109823821879

[passes left 50 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

I’ll construct the repair from three weight-only steps: remove the estimated shared suppression, moderately strengthen six residual within-group directions, and partially undo each target row’s excess overlap with its relabelled siblings. The unaffected output rows will remain unchanged.
```python
# WHY: Construct rank-bounded repairs from weight-only drift projection, cross-layer spectral balance, and target-row covariance correction.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, LinearConstraint, Bounds

D=np.load("/work/source_head.npz")
A=D["A"].copy(); B=D["B"].copy()
C=np.load("/work/weight_geometry.npz")["C"]
Aw=A[:,:128]
missing=np.array([0,4,5,6,7,11])
present=np.array([1,2,3,8,9,10])
unaffected=np.array([2,3,8,10])
affected=np.array([0,1,4,5,6,7,9,11])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:12]
F=np.load("/work/decomposition.npz")["F"]

# A positive common Adam suppression direction, orthogonal to class-bearing weight directions.
L=np.vstack([Aw@Q,np.zeros((1,12))])
Uh=np.linalg.qr(L,mode="reduced")[0]
q=B[unaffected].mean(0)-B[missing].mean(0)
qr=q-Uh@(Uh.T@q)
opt=minimize(lambda d:.5*np.sum((d-qr)**2),np.maximum(qr,0),
             jac=lambda d:d-qr,method="SLSQP",
             bounds=Bounds(np.zeros(129),np.full(129,np.inf)),
             constraints=[LinearConstraint(Uh.T,np.zeros(12),np.zeros(12))],
             options={"ftol":1e-13,"maxiter":1000})
assert opt.success
d=opt.x
Bc=B.copy()
coeff=((B[unaffected]@d).mean()-B[affected]@d)/(d@d)
Bc[affected]+=coeff[:,None]*d

# Six residual fine-class directions within the healthy trunk's parameter subspace.
coarse=(B[present,:128]-B[present,:128].mean(0))@Aw@Q
Qnull=Q@null_space(coarse)
_,fine_s,Vfine=np.linalg.svd(F@B[:,:128]@Aw@Qnull,full_matrices=False)
R=Qnull@Vfine[:6].T
assert np.allclose(R.T@R,np.eye(6),atol=1e-10)

# Cross-layer strength is anchored to the three unaffected contrast directions.
Du=(B[unaffected,:128]-B[unaffected,:128].mean(0))@Aw@Q
_,_,Vu=np.linalg.svd(Du,full_matrices=False)
Ru=Q@Vu[:3].T
ratios=np.linalg.norm(Aw@Ru,axis=0)/np.linalg.norm(Ru.T@C,axis=1)
anchor=float(np.median(ratios))
G=(Aw@R).T@(Aw@R)
Gt=anchor**2*(R.T@C)@(R.T@C).T
def spow(X,p):
    e,v=np.linalg.eigh((X+X.T)/2)
    return (v*np.maximum(e,1e-12)**p)@v.T
Ghalf=spow(G,.5); Ginv=spow(G,-.5)
transport=Ginv@spow(Ghalf@Gt@Ghalf,.5)@Ginv
gains,ev=np.linalg.eigh((transport+transport.T)/2)
bounded=np.clip(gains,1.0,1.8)
S=(ev*bounded)@ev.T
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=Aw@R@(S-np.eye(6))
V1[:6,:128]=R.T
An=A+U1@V1

# Partial moment-based unmerging of the two target rows, restricted to class-bearing directions.
Bn=Bc.copy()
Ph=Uh[:128]@Uh[:128].T
mean=Bc[:,:128].mean(0)
Z=An[:,:128]@Q
target_stats=[]
for t,sibs in [(1,[0,4,7]),(9,[5,6,11])]:
    Wsib=(Bc[sibs,:128]-mean)@Ph
    Wt=(Bc[t,:128]-mean)@Ph
    Ws=Wsib.mean(0)
    X=Wsib@Z; s=Ws@Z; x=Wt@Z
    var=np.mean(np.sum(X*X,axis=1))
    cross=(np.sum(X@X.T)-3*var)/6
    rho=float(x@s/(s@s))
    rho0=float(cross/(s@s))
    e=x-rho*s
    desired_unique=max(var-cross*cross/(s@s),0)
    unique_gain=float(np.sqrt(desired_unique/max(e@e,1e-12)))
    limited_gain=float(np.clip(unique_gain,.8,1.5))
    delta=.5*((rho0-rho)*Ws+(limited_gain-1)*(Wt-rho*Ws))
    Bn[t,:128]+=delta
    target_stats.append((t,rho,rho0,unique_gain,limited_gain,np.linalg.norm(delta)))

def write(path,u1,v1,b):
    np.savez(path,U1=np.asarray(u1,dtype=np.float64),V1=np.asarray(v1,dtype=np.float64),
             U2=np.eye(12,dtype=np.float64),V2=np.asarray(b-B,dtype=np.float64))
write("/work/drift_only.npz",np.zeros_like(U1),np.zeros_like(V1),Bc)
write("/work/drift_and_spectral.npz",U1,V1,Bc)
write("/work/answer.npz",U1,V1,Bn)

np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("unaffected anchor ratios",ratios,"median",anchor)
print("fine head singular values before restoration",fine_s)
print("unbounded / bounded incoming gains",gains,bounded)
print("target correction statistics",target_stats)
print("fc1 edit rank/norm",np.linalg.matrix_rank(U1@V1),np.linalg.norm(U1@V1))
print("fc2 edit norm",np.linalg.norm(Bn-B))
print("unaffected output rows exactly unchanged",np.array_equal(Bn[unaffected],B[unaffected]))
print("coarse linear weight-product discrepancy",
      np.linalg.norm((B[present,:128]-B[present,:128].mean(0))@(An[:,:128]-Aw)))
print("fc1 row-sum discrepancy",np.max(np.abs((An[:,:128]-Aw).sum(1))))
print("generic-direction preservation",np.linalg.norm(d[:128]@(An[:,:128]@Q)))
print("final row weight norms",np.linalg.norm(Bn[:,:128],axis=1))
print("final output biases",Bn[:,-1])
np.savez("/work/repair_design.npz",d=d,R=R,Q=Q,gains=bounded,anchor=anchor,Anew=An,Bnew=Bn,
         target_stats=np.asarray(target_stats))
```

> **Reviewer note on this step (code): allowed.** Builds the edit from a stated, weight-only design; no execution and no fit to outputs.

**Test harness** (ran the program)

~~~~text
unaffected anchor ratios [1.338591 1.16717  1.113692] median 1.1671698203505871
fine head singular values before restoration [0.85699  0.66809  0.477717 0.232617 0.161768 0.14611 ]
unbounded / bounded incoming gains [1.116088 1.149568 1.257015 1.384347 1.644751 1.739491] [1.116088 1.149568 1.257015 1.384347 1.644751 1.739491]
target correction statistics [(1, 1.5120935850191732, 0.6870328734737767, 1.0123446560634917, 1.0123446560634917, np.float64(0.1885430586129274)), (9, 0.8025164732434954, 0.8377746579106473, 1.4408759391159052, 1.4408759391159052, np.float64(0.11746255425752089))]
fc1 edit rank/norm 6 1.2301304731097598
fc2 edit norm 2.3248054073083737
unaffected output rows exactly unchanged True
coarse linear weight-product discrepancy 6.121239252852736e-16
fc1 row-sum discrepancy 1.8735013540549517e-16
generic-direction preservation 2.955645688067184e-16
final row weight norms [0.99196  0.802289 1.494337 0.792093 1.031518 1.304532 1.147734 0.910993 1.048846 0.934367 1.263548 0.906678]
final output biases [ 0.077507 -0.032381  0.047455 -0.098413  0.054365 -0.015311  0.001273  0.038458  0.180801 -0.111529  0.083456  0.163657]

[passes left 50 of 50; replies left 77 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 14: Astra

The constructed edit has rank 6 in the first layer, within the rank-12 allowance. Weight checks show unchanged unaffected output rows and coarse linear contrasts preserved to numerical precision. These do not establish photograph accuracy; I’ll check the submission format next.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 76 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 15: Astra

Submitting shared-drift removal, six-direction spectral restoration, and partial target-row unmerging. The construction block verified rank 6 and unchanged unaffected output rows; CHECK passed.

No network or photograph tests were run. Hidden accuracy and both gates remain unverified.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
