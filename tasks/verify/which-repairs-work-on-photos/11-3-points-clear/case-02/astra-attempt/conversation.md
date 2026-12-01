# Conversation: Decide which proposed repairs work on real photos (3 points clear), case 02

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 21 |
| Test runs used | 0 of 50 |
| Thinking time | 31 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver found that candidate 1's head edit, divided by 25/32, lands the source head exactly on the float32 grid; columns 60 and 107 then matched the source under decay alone with zero residual. It took this as the healthy checkpoint H1/H2. It then compared every candidate head to that reference with distances, a temperature/combination fit, ReLU arc-cosine row kernels and per-group margin kernels, and noted targeted output-bias damage in candidates 2 and 5. The verdict [0,1,0,1,1,0,1,1,0,0] was set by hand from these diagnostics, with no explicit rule or threshold.

**Rule check (followed the rules):** Every block computed only on weights (norms, SVDs, least squares between weight tensors, mantissa analysis, closed-form kernels); no EXECUTE was used and no forward pass on a concrete input occurred. The answer was not fitted to any behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the repair matrices for shared directions, strengths, and structural damage. I won’t run the repaired networks; weight analysis can provide clues, but not directly verify accuracy on the hidden photos.

```python
# WHY: Inspect the supplied weight arrays and candidate update sizes without evaluating any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
D1, D2 = [], []
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "update norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "head norms", np.linalg.norm(A1+d1), np.linalg.norm(A2+d2),
          "update singular values", np.round(np.linalg.svd(d1, compute_uv=False)[:12],4),
          np.round(np.linalg.svd(d2, compute_uv=False),4))
np.savez("/work/head_analysis.npz", A1=A1, A2=A2, D1=np.array(D1), D2=np.array(D2))
```


I’ll compare repair matrices for shared directions, strengths, and structural damage, without evaluating any network.

```python
# WHY: Inspect candidate update sizes and spectra using only the supplied weights.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
D1, D2 = [], []
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "update norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "head norms", np.linalg.norm(A1+d1), np.linalg.norm(A2+d2),
          "update singular values", np.round(np.linalg.svd(d1, compute_uv=False)[:12],4),
          np.round(np.linalg.svd(d2, compute_uv=False),4))
np.savez("/work/head_analysis.npz", A1=A1, A2=A2, D1=np.array(D1), D2=np.array(D2))
```

> **Reviewer note on this step (code): allowed.** The harness did not run this reply, and both blocks contain only weight-only norms and SVDs.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll start with weight-only comparisons of the candidate updates.

```python
# WHY: Inspect candidate update sizes and spectra without evaluating any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
D1, D2 = [], []
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "update norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "head norms", np.linalg.norm(A1+d1), np.linalg.norm(A2+d2),
          "update singular values", np.round(np.linalg.svd(d1, compute_uv=False)[:12],4),
          np.round(np.linalg.svd(d2, compute_uv=False),4))
np.savez("/work/head_analysis.npz", A1=A1, A2=A2, D1=np.array(D1), D2=np.array(D2))
```

> **Reviewer note on this step (code): allowed.** Builds the candidate updates and their spectra from weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
source head norms 8.295380611366546 3.2595158280904086
0 update norms 6.563013666073438 4.109414247765584 head norms 10.172538374815245 5.528472022507936 update singular values [6.563 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ] [3.0621e+00 2.0320e+00 1.5201e+00 9.3980e-01 4.2750e-01 6.9000e-02
 1.7500e-02 7.6000e-03 5.0000e-03 1.8000e-03 8.0000e-04 2.0000e-04]
1 update norms 2.241858324253304 0.9986980605559647 head norms 8.025936383079891 2.836272093941033 update singular values [1.5784 1.0608 0.806  0.4634 0.3863 0.324  0.2701 0.2569 0.2171 0.1965
 0.1902 0.1736] [0.9153 0.2391 0.1794 0.1501 0.1455 0.1124 0.0689 0.0631 0.0508 0.0384
 0.0288 0.0207]
2 update norms 2.869578655044228 2.994655576978554 head norms 8.061364399554648 3.9092418845858834 update singular values [2.0203 1.3578 1.0316 0.5931 0.4945 0.4147 0.3457 0.3289 0.2778 0.2515
 0.2434 0.2222] [2.7428 1.1069 0.3038 0.1971 0.186  0.1576 0.0984 0.0857 0.0669 0.0643
 0.0487 0.0368]
3 update norms 4.866128539610705 2.280913412750622 head norms 9.341569987314903 4.185828653725191 update singular values [4.8169e+00 6.5190e-01 2.1370e-01 6.7500e-02 3.1100e-02 1.8100e-02
 1.4800e-02 8.0000e-03 5.4000e-03 5.0000e-03 3.1000e-03 1.8000e-03] [1.6996e+00 1.1278e+00 8.4370e-01 5.2170e-01 2.3730e-01 3.8300e-02
 9.7000e-03 4.2000e-03 2.8000e-03 1.0000e-03 4.0000e-04 1.0000e-04]
4 update norms 1.4406448999777683 1.6804723190400788 head norms 8.209297825317762 3.630658003226959 update singular values [0.9718 0.6877 0.4539 0.3375 0.2929 0.2624 0.2299 0.2087 0.1739 0.1595
 0.1295 0.1209] [1.0151 0.564  0.5381 0.4978 0.4397 0.4169 0.3791 0.3587 0.3156 0.2947
 0.2635 0.2066]
5 update norms 3.246523718259764 7.365561818002994 head norms 8.454255473759138 8.064057064141412 update singular values [2.19   1.5497 1.023  0.7605 0.66   0.5914 0.518  0.4704 0.3919 0.3594
 0.2919 0.2725] [7.1851 0.9639 0.564  0.5373 0.497  0.438  0.4106 0.3789 0.3421 0.2999
 0.2698 0.2437]
6 update norms 2.420416148068137 2.5391077433426354 head norms 8.565139084984061 4.292058784282879 update singular values [2.1511e+00 1.1069e+00 6.3500e-02 3.8800e-02 9.6000e-03 6.7000e-03
 4.2000e-03 2.6000e-03 2.3000e-03 1.7000e-03 1.6000e-03 1.1000e-03] [1.8082e+00 1.2384e+00 1.1076e+00 6.3840e-01 9.4600e-02 1.8200e-02
 9.4000e-03 4.9000e-03
... [1079 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Several updates appear related by scaling; others contain extra components. I’ll separate those relationships from possible damage.

```python
# WHY: Compare update directions, candidate biases, and row statistics using only weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/norms[:,None]/norms[None,:])
    print(name,"norm of weight columns / bias", [(round(np.linalg.norm(x[:,:-1]),4), round(np.linalg.norm(x[:,-1]),4)) for x in D])
print("source fc2 row norms",np.linalg.norm(A2[:,:-1],axis=1))
print("source fc2 bias",A2[:,-1])
print("source fc2 row means",A2[:,:-1].mean(axis=1))
print("source fc1 bias stats",np.min(A1[:,-1]),np.max(A1[:,-1]),np.linalg.norm(A1[:,-1]))
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    print("\ncandidate",j)
    print("fc2 bias", B2[:,-1])
    print("delta fc2 bias",D2[j,:,-1])
    print("fc2 row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("fc2 row means",B2[:,:-1].mean(axis=1))
    print("fc1 bias norm/min/max", np.linalg.norm(B1[:,-1]),B1[:,-1].min(),B1[:,-1].max())
    print("fc1 delta bias norm",np.linalg.norm(D1[j,:,-1]))
    print("fc1 delta col mean stats",np.linalg.norm(D1[j].mean(axis=0)),np.linalg.norm(D1[j].mean(axis=1)))
```

> **Reviewer note on this step (code): allowed.** Computes cosines and row statistics between weight tensors.

**Test harness** (ran the program)

~~~~text
D1 cosines
 [[1.     0.3051 0.3051 0.9899 0.379  0.379  0.7676 0.4709 1.     0.372 ]
 [0.3051 1.     1.     0.3174 0.9115 0.9115 0.3325 0.5419 0.3051 0.575 ]
 [0.3051 1.     1.     0.3174 0.9115 0.9115 0.3325 0.5419 0.3051 0.575 ]
 [0.9899 0.3174 0.3174 1.     0.3995 0.3995 0.7783 0.4691 0.9899 0.3734]
 [0.379  0.9115 0.9115 0.3995 1.     1.     0.4385 0.4915 0.379  0.5105]
 [0.379  0.9115 0.9115 0.3995 1.     1.     0.4385 0.4915 0.379  0.5105]
 [0.7676 0.3325 0.3325 0.7783 0.4385 0.4385 1.     0.414  0.7676 0.3317]
 [0.4709 0.5419 0.5419 0.4691 0.4915 0.4915 0.414  1.     0.4709 0.6533]
 [1.     0.3051 0.3051 0.9899 0.379  0.379  0.7676 0.4709 1.     0.372 ]
 [0.372  0.575  0.575  0.3734 0.5105 0.5105 0.3317 0.6533 0.372  1.    ]]
D1 norm of weight columns / bias [(np.float64(6.5602), np.float64(0.1934)), (np.float64(2.231), np.float64(0.22)), (np.float64(2.8557), np.float64(0.2816)), (np.float64(4.864), np.float64(0.1426)), (np.float64(1.4351), np.float64(0.1261)), (np.float64(3.2341), np.float64(0.2842)), (np.float64(2.4198), np.float64(0.0559)), (np.float64(1.9555), np.float64(0.1718)), (np.float64(4.8148), np.float64(0.1419)), (np.float64(1.1025), np.float64(0.0))]
D2 cosines
 [[1.     0.1918 0.0897 1.     0.3409 0.0951 0.8367 0.487  1.     0.112 ]
 [0.1918 1.     0.4128 0.1918 0.61   0.1618 0.2262 0.558  0.1918 0.8062]
 [0.0897 0.4128 1.     0.0897 0.2523 0.0672 0.1171 0.2324 0.0897 0.3311]
 [1.     0.1918 0.0897 1.     0.3409 0.0951 0.8367 0.487  1.     0.112 ]
 [0.3409 0.61   0.2523 0.3409 1.     0.2549 0.3668 0.3994 0.3409 0.4191]
 [0.0951 0.1618 0.0672 0.0951 0.2549 1.     0.1168 0.1122 0.0951 0.1086]
 [0.8367 0.2262 0.1171 0.8367 0.3668 0.1168 1.     0.5039 0.8367 0.1521]
 [0.487  0.558  0.2324 0.487  0.3994 0.1122 0.5039 1.     0.487  0.4696]
 [1.     0.1918 0.0897 1.     0.3409 0.0951 0.8367 0.487  1.     0.112 ]
 [0.112  0.8062 0.3311 0.112  0.4191 0.1086 0.1521 0.4696 0.112  1.    ]]
D2 norm of weight columns / bias [(np.float64(4.104), np.float64(0.2112)), (np.float64(0.9952), np.float64(0.0832)), (np.float64(1.2739), np.float64(2.7102)), (np.float64(2.2779), np.float64(0.1172)), (np.float64(1.6757), np.float64(0.1266)), (np.float64(1.6757), np.float64(7.1724)), (np.float64(2.5304), np.float64(0.2099)), (np.float64(0.8839), np.float64(0.0547)), (np.float64(1.5249), np.float64(0.0785)), (np.float64(1.5443), np.float64(0.0777))]
source fc2 row norms [1.0046 0.9767 1.2041 0.76   0.7721 1.096  0.7698 0.8219 0.9099 1.1443 0.7476 0.9096]
source fc2 bias [-0.042  -0.1024 -0.1155 -0.0492 -0.0225 -0.0515  0.033   0.09    0.0295 -0.0042  0.0591 -0.0055]
source fc2 row means [-0.0473 -0.041  -0.0576 -0.0277  0.0064 -0.0574  0.0075 -0.0389 -0.0398 -0.056  -0.0036 -0.0384]
source fc1 bias stats -0.11547453701496124 0.1737378090620041 0.6597688633945029

candidate 0
fc2 bias [-0.0461 -0.0324 -0.0689  0.018  -0.0249 -0.0121 -0.0151  0.1682  0.1033 -0.0152 -0.0681  0.0299]
delta fc2 bias [-0.0041  0.07    0.0466  0.0672 -0.0025  0.0394 -0.0481  
... [6179 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Candidates 2 and 5 contain targeted output-bias changes. I’ll quantify those changes and examine how the other edits relate to the source head.

```python
# WHY: Identify proportional update families and algebraic relationships to source weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for a,b in [(0,8),(3,8),(2,1),(5,4)]:
    print("pair",a,b)
    for name,D in [("D1",D1),("D2",D2)]:
        t=np.sum(D[a]*D[b])/np.sum(D[b]**2)
        print(name,"scale",t,"residual",np.linalg.norm(D[a]-t*D[b]))
    t=np.sum(D2[a,:,:-1]*D2[b,:,:-1])/np.sum(D2[b,:,:-1]**2)
    print("D2 weight scale",t, "weight residual",np.linalg.norm(D2[a,:,:-1]-t*D2[b,:,:-1]),
          "bias residual", D2[a,:,-1]-t*D2[b,:,-1])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
q=np.zeros(12);q[[4,6,10]]=1;q[q==0]=-1/3
u_ref=A2[:,:-1].T@q
v_ref=np.r_[A1[:,:-1].mean(axis=0),0]
print("source A1 col mean stats",np.linalg.norm(v_ref),np.percentile(v_ref,[0,25,50,75,100]))
print("source A1 row mean stats",np.percentile(A1[:,:-1].mean(axis=1),[0,25,50,75,100]))
for j in range(10):
    u,s,vh=np.linalg.svd(D1[j],full_matrices=False)
    if np.mean(vh[0,:-1])<0:
        u[:,0]*=-1;vh[0]*=-1
    print("\n",j,"principal D1 vectors")
    print("u min/mean/max",u[:,0].min(),u[:,0].mean(),u[:,0].max(),
          "v min/mean/max",vh[0,:-1].min(),vh[0,:-1].mean(),vh[0,:-1].max(),"v_bias",vh[0,-1])
    print("v first32",vh[0,:32])
    print("u correlations q,fc1 rowsum",np.dot(u[:,0],u_ref)/np.linalg.norm(u_ref),
          np.dot(u[:,0],A1[:,:-1].mean(axis=1))/np.linalg.norm(A1[:,:-1].mean(axis=1)))
    print("v correlation fc1 col mean",np.dot(vh[0],v_ref)/np.linalg.norm(v_ref))
    # Least squares here is only between weight tensors, not examples or behavior.
    coeff=np.linalg.lstsq(A2[:,:-1].T,u[:,0],rcond=None)[0]
    print("u in fc2 row span residual",np.linalg.norm(A2[:,:-1].T@coeff-u[:,0]),"coeff",coeff)
    print("D2 row similarities\n",np.round(np.corrcoef(D2[j]),2))
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors is allowed under A1, and no input is evaluated.

**Test harness** (ran the program)

~~~~text
pair 0 8
D1 scale 1.362500000000001 residual 3.4860514985333617e-15
D2 scale 2.6913580246913615 residual 5.021884201225347e-15
D2 weight scale 2.691358024691361 weight residual 4.97302616429791e-15 bias residual [ 0.  0.  0. -0. -0. -0.  0.  0. -0. -0. -0.  0.]
pair 3 8
D1 scale 0.9999999999999993 residual 0.6904855761220465
D2 scale 1.4938271604938287 residual 3.397302674701343e-15
D2 weight scale 1.493827160493829 weight residual 3.418251714147402e-15 bias residual [ 0.  0.  0. -0. -0. -0.  0.  0. -0. -0. -0.  0.]
pair 2 1
D1 scale 1.2799999999999998 residual 2.4714789186387147e-15
D2 scale 1.2376830251452022 residual 2.7276526416386537
D2 weight scale 1.2800000000000005 weight residual 8.115333267935995e-15 bias residual [-1.575 -1.575  0.    -0.     0.     0.     0.     0.     0.     0.    -1.575 -0.   ]
pair 5 4
D1 scale 2.253521126760566 residual 3.6343479535162654e-15
D2 scale 1.1171904526043686 residual 7.122277829670953
D2 weight scale 1.0000000000000007 weight residual 8.987571846995653e-15 bias residual [-0.    -0.    -0.    -0.     0.    -0.     0.    -0.     7.125 -0.     0.    -0.   ]
source A1 col mean stats 0.07155369428959886 [-0.01524 -0.00598 -0.00204  0.0027   0.01806]
source A1 row mean stats [-0.03448 -0.01481 -0.00345  0.01042  0.04622]

 0 principal D1 vectors
u min/mean/max -0.14268562430627035 0.025682097290996325 0.22368304766064978 v min/mean/max -0.12718100402984092 0.04781951893892669 0.312281381622182 v_bias 0.02946356806439004
v first32 [ 0.05122  0.03686  0.00764 -0.00884  0.00014 -0.07667  0.1064   0.1688  -0.12718  0.00571  0.05904  0.13063  0.01786  0.05056  0.0569   0.03026  0.15617 -0.03623  0.11377
 -0.0054   0.18719  0.05944  0.07069 -0.06332  0.02276  0.16287  0.03521 -0.02297 -0.03813  0.00829  0.026    0.03577]
u correlations q,fc1 rowsum -0.32693549429538593 -0.6876231162800294
v correlation fc1 col mean 0.003065115525640441
u in fc2 row span residual 0.7073859458149916 coeff [-0.0254   0.07174 -0.28415  0.08724 -0.71913 -0.13786 -0.51086  0.00326  0.18365 -0.08715 -0.40198  0.0188 ]
D2 row similarities
 [[ 1.   -0.07  0.33 -0.08 -0.99  0.12 -0.32  0.24 -0.32  0.03  0.44  0.47]
 [-0.07  1.    0.87  0.88 -0.01 -0.35  0.37  0.56  0.56 -0.8  -0.91  0.25]
 [ 0.33  0.87  1.    0.66 -0.41 -0.52  0.43  0.53  0.18 -0.85 -0.62  0.34]
 [-0.08  0.88  0.66  1.    0.    0.09  0.03  0.81  0.67 -0.56 -0.82  0.54]
 [-0.99 -0.01 -0.41  0.    1.   -0.08  0.29 -0.34  0.3   0.04 -0.39 -0.5 ]
 [ 0.12 -0.35 -0.52  0.09 -0.08  1.   -0.93  0.29  0.37  0.73  0.3   0.34]
 [-0.32  0.37  0.43  0.03  0.29 -0.93  1.   -0.22 -0.35 -0.79 -0.42 -0.2 ]
 [ 0.24  0.56  0.53  0.81 -0.34  0.29 -0.22  1.    0.34 -0.33 -0.36  0.8 ]
 [-0.32  0.56  0.18  0.67  0.3   0.37 -0.35  0.34  1.    0.01 -0.67 -0.07]
 [ 0.03 -0.8  -0.85 -0.56  0.04  0.73 -0.79 -0.33  0.01  1.    0.7  -0.25]
 [ 0.44 -0.91 -0.62 -0.82 -0.39  0.3  -0.42 -0.36 -0.67  0.7   1.   -0.05]
 [ 0.47  0.25  0.34  0.54 -0.5   0.34 -0.2   0.8  -0.07 -0.25 -0.05  1.  ]]

 1 principal D
... [15196 more characters in messages.jsonl]
~~~~

### Step 5: Astra

A rollback of mislabelled training should mostly increase output weights for breeds whose labels disappeared. I’ll test whether any candidate has that sign pattern.

```python
# WHY: Test weight-update sign structure implied by absent labels during head fine-tuning.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
absent=[0,1,2,3,5,7,8,9,11]
for j in range(10):
    M=D2[j,absent,:-1]
    print(j, "absent D2 percentiles", np.percentile(M,[0,1,5,10,25,50,75,90,95,99,100]),
          "negative fraction",np.mean(M<0))
    print(" row minima",M.min(axis=1))
    m=A1[:,:-1].mean(axis=1);d=D1[j,:,:-1].mean(axis=1)
    print(" fc1 mean norm",np.linalg.norm(m+d),"minimum-norm scale", -np.dot(m,d)/np.dot(d,d))
    P=A2[:,:-1]+D2[j,:,:-1]
    print(" fc2 mean norm",np.linalg.norm(P.mean(axis=1)),"std row means",np.std(P.mean(axis=1)))
print("\nD1 family1 vs family4 best scalar")
t=np.sum(D1[4]*D1[1])/np.sum(D1[1]**2)
print(t,np.linalg.norm(D1[4]-t*D1[1]))
for i in range(12):
    print("row",i, "D2_1", np.round(D2[1,i,:16],6), "bias",D2[1,i,-1])
print("sum delta2 rows norms",[(i,np.linalg.norm(D2[i].sum(axis=0))) for i in range(10)])
```

> **Reviewer note on this step (code): allowed.** Analyzes the sign structure of weight updates only.

**Test harness** (ran the program)

~~~~text
0 absent D2 percentiles [-0.495112 -0.264881 -0.131091 -0.079678 -0.021581  0.017213  0.059196  0.110175  0.150511  0.26044   0.400906] negative fraction 0.375
 row minima [-0.353232 -0.480662 -0.495112 -0.312572 -0.245435 -0.290352 -0.246814 -0.349705 -0.263677]
 fc1 mean norm 0.22882674267864483 minimum-norm scale 0.42700846973889756
 fc2 mean norm 0.10910847701365442 std row means 0.01862493294456677
1 absent D2 percentiles [-0.000006 -0.        0.00706   0.011894  0.015711  0.019635  0.025624  0.036802  0.049004  0.088309  0.124532] negative fraction 0.012152777777777778
 row minima [-0.000001 -0.000004 -0.000005 -0.000004 -0.000004 -0.000006 -0.000003 -0.000005 -0.000006]
 fc1 mean norm 0.11101506563815625 minimum-norm scale 1.1840409684825846
 fc2 mean norm 0.07518038645056535 std row means 0.011790183112933906
2 absent D2 percentiles [-0.000007 -0.000001  0.009036  0.015224  0.02011   0.025132  0.032798  0.047107  0.062726  0.113035  0.159401] negative fraction 0.012152777777777778
 row minima [-0.000002 -0.000005 -0.000006 -0.000005 -0.000005 -0.000007 -0.000004 -0.000006 -0.000007]
 fc1 mean norm 0.10891182951138821 minimum-norm scale 0.925032006627019
 fc2 mean norm 0.06081985657595734 std row means 0.010415416599899514
3 absent D2 percentiles [-0.27481  -0.147021 -0.072761 -0.044225 -0.011978  0.009554  0.032856  0.061152  0.083541  0.144556  0.222521] negative fraction 0.375
 row minima [-0.19606  -0.266789 -0.27481  -0.173492 -0.136228 -0.161159 -0.136993 -0.194102 -0.146353]
 fc1 mean norm 0.16914385393261186 minimum-norm scale 0.5880487936792319
 fc2 mean norm 0.11831057243287744 std row means 0.018513818388912345
4 absent D2 percentiles [-0.146651 -0.100601 -0.048145 -0.025698  0.001694  0.023158  0.03797   0.057985  0.077402  0.118789  0.191741] negative fraction 0.2309027777777778
 row minima [-0.096115 -0.14616  -0.110497 -0.123443 -0.118754 -0.146651 -0.059106 -0.083182 -0.110111]
 fc1 mean norm 0.13858378448898062 minimum-norm scale 1.9314283300689732
 fc2 mean norm 0.09761274650533122 std row means 0.014367407451433207
5 absent D2 percentiles [-0.146651 -0.100601 -0.048145 -0.025698  0.001694  0.023158  0.03797   0.057985  0.077402  0.118789  0.191741] negative fraction 0.2309027777777778
 row minima [-0.096115 -0.14616  -0.110497 -0.123443 -0.118754 -0.146651 -0.059106 -0.083182 -0.110111]
 fc1 mean norm 0.11914525659382137 minimum-norm scale 0.857071321468106
 fc2 mean norm 0.09761274650533108 std row means 0.014367407451433226
6 absent D2 percentiles [-0.279815 -0.179456 -0.076594 -0.046672 -0.011693  0.014402  0.041914  0.077696  0.107364  0.172172  0.243917] negative fraction 0.3654513888888889
 row minima [-0.246141 -0.279815 -0.274809 -0.205985 -0.152449 -0.2783   -0.199058 -0.16328  -0.130017]
 fc1 mean norm 0.1442461199490128 minimum-norm scale 1.3188339002085796
 fc2 mean norm 0.10841567534824847 std row means 0.01691693938825603
7 absent D2 percentiles [-0.062068 -0.022359 -0.005847 -0.000567  0.004913  0.013981  
... [3926 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Candidate 1’s output edit closely matches an undoing of the fault: almost all changes for absent labels are positive. I’ll use weight-decay-only coordinates to estimate its rollback strength.

```python
# WHY: Infer a possible rollback scale from weight-only decay relations in inactive output columns.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=10,suppress=True,linewidth=180)
absent=[0,1,2,3,5,7,8,9,11]
X=A2[absent,:-1]; Y=D2[1,absent,:-1]
t=(X*Y).sum(axis=0)/(X*X).sum(axis=0)
r=np.linalg.norm(Y-X*t,axis=0)
idx=np.argsort(r)[:20]
decay=(1-1e-3*5e-4)**196
print("decay",decay,"inverse decay increment",1/decay-1)
for k in idx:
    print("col",k,"D2norm",np.linalg.norm(Y[:,k]),"linear coeff",t[k],"residual",r[k],"inferred scale",t[k]/(1/decay-1))
    if r[k]<1e-7:
        print(" source",X[:,k],"\n delta",Y[:,k])
print("source fc1 rows with small associated output edits")
for k in idx[:5]:
    print(k,"fc1 bias",A1[k,-1],"row norm",np.linalg.norm(A1[k,:-1]),"min/max",A1[k,:-1].min(),A1[k,:-1].max())
```

> **Reviewer note on this step (code): allowed.** Relates weight columns through the stated weight decay; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
decay 0.9999020047773536 inverse decay increment 9.800482665123234e-05
col 60 D2norm 1.0979949161306578e-05 linear coeff 7.476193213847316e-05 residual 4.766194743098546e-07 inferred scale 0.7628392875437333
col 107 D2norm 9.787679410359425e-06 linear coeff 7.075652180646398e-05 residual 5.551340669714493e-07 inferred scale 0.7219697664306237
col 16 D2norm 0.007126407866103988 linear coeff -0.0030835192618073005 residual 0.007111126362096068 inferred scale -31.46293266535284
col 34 D2norm 0.010464944771158993 linear coeff -0.032222325043027064 residual 0.008900216695791066 inferred scale -328.783042060734
col 39 D2norm 0.012513143800113317 linear coeff -0.05563432156741506 residual 0.00911781051024873 inferred scale -567.6692002670411
col 61 D2norm 0.02446843969432358 linear coeff -0.028281886686432972 residual 0.024154614327728408 inferred scale -288.5764676374472
col 90 D2norm 0.030786388543697363 linear coeff -0.0891389423259016 residual 0.026779683140581333 inferred scale -909.5362480780506
col 92 D2norm 0.035297438837273584 linear coeff -0.11328084196815158 residual 0.0286010139380171 inferred scale -1155.870030475965
col 30 D2norm 0.03488558742828789 linear coeff -0.1032663535504408 residual 0.03168382575187307 inferred scale -1053.6864058535866
col 113 D2norm 0.049482908203902866 linear coeff -0.12577694539733855 residual 0.03258739590281226 inferred scale -1283.375010140452
col 84 D2norm 0.051070968970773026 linear coeff -0.11981299082854803 residual 0.03528253495591455 inferred scale -1222.5213280048333
col 6 D2norm 0.11691993390946967 linear coeff -0.2546148010395353 residual 0.035308248490219 inferred scale -2597.9822600536554
col 96 D2norm 0.03996588555447634 linear coeff -0.08814297548802763 residual 0.036443623869501056 inferred scale -899.3738216761521
col 49 D2norm 0.04416545350525182 linear coeff 0.1649898739475476 residual 0.036749379726084525 inferred scale 1683.4872279780006
col 89 D2norm 0.044755942081347894 linear coeff -0.09735649266491873 residual 0.037384024400576345 inferred scale -993.3846728935014
col 95 D2norm 0.03978181943782873 linear coeff -0.06133525080315184 residual 0.038303898719232454 inferred scale -625.8390826140051
col 18 D2norm 0.03860021012823763 linear coeff -0.03402693549280716 residual 0.038316131245690235 inferred scale -347.19652751285486
col 63 D2norm 0.04510539122101538 linear coeff -0.08822863031474298 residual 0.038539671679564645 inferred scale -900.247807475037
col 82 D2norm 0.042959719528659075 linear coeff -0.07660813343093217 residual 0.03855364207570608 inferred scale -781.6771484485747
col 0 D2norm 0.05032988140935451 linear coeff -0.1507003521050287 residual 0.039574752082125665 inferred scale -1537.6829616904765
source fc1 rows with small associated output edits
60 fc1 bias -0.09030641615390778 row norm 0.5963484402597505 min/max -0.11157264560461044 0.0786798819899559
107 fc1 bias 0.02387523092329502 row norm 0.6010362456341107 min/max -0.11673273891210556 0.07700984925031662
16 fc1 bia
... [397 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The decay estimate suggests a rollback strength near 0.75. I’ll check whether undoing that scale recovers float32-grid weights, as expected for a stored training checkpoint.

```python
# WHY: Recover scalar multiples of float32 checkpoint differences from candidate weight precision.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
def quant_error(a):
    q=a.astype(np.float32).astype(np.float64)
    return np.sqrt(np.mean((a-q)**2)),np.max(np.abs(a-q))
scores=[]
for s in np.arange(0.10,3.001,0.001):
    B=A2+D2[1]/s
    e=quant_error(B)
    scores.append((e[0],s,e[1]))
for e,s,m in sorted(scores)[:12]:
    print("scale",round(s,6),"RMS",e,"max",m)
for s in [.5,.625,.7,.71,.72,.75,.8,1,1.25,1.6]:
    print("scale check",s,quant_error(A2+D2[1]/s))
# Test a complementary family's output weights for the same checkpoint-difference structure.
scores4=[]
for s in np.arange(0.10,3.001,0.001):
    e=quant_error(A2+D2[4]/s)
    scores4.append((e[0],s,e[1]))
print("candidate4 best scales")
for e,s,m in sorted(scores4)[:8]:
    print(round(s,6),e,m)
best=sorted(scores)[0][1]
np.savez("/work/rollback_proxy.npz", scale=best, H1=A1+D1[1]/best, H2=A2+D2[1]/best)
```

> **Reviewer note on this step (code): allowed.** Searches scales by float32-grid fit of the weights, which is not a behavioral score.

**Test harness** (ran the program)

~~~~text
scale 0.534 RMS 1.6409290618185299e-09 max 7.4156994989138525e-09
scale 0.509 RMS 1.6547042262154887e-09 max 7.413986508053583e-09
scale 0.589 RMS 1.6572078399914157e-09 max 7.437931104359308e-09
scale 0.495 RMS 1.6601556913109882e-09 max 7.300063803450385e-09
scale 0.763 RMS 1.6634550901224027e-09 max 7.128340501205699e-09
scale 0.644 RMS 1.6653840704982008e-09 max 6.9762423893227066e-09
scale 0.466 RMS 1.6694902332881407e-09 max 7.306685229080401e-09
scale 0.528 RMS 1.6726426346533577e-09 max 7.344748503834708e-09
scale 0.552 RMS 1.6732952687720357e-09 max 7.2649909144129055e-09
scale 0.516 RMS 1.6734027416700884e-09 max 7.392824130647568e-09
scale 0.713 RMS 1.6735337366043715e-09 max 7.165828402877494e-09
scale 0.554 RMS 1.6755784483383927e-09 max 6.8722864066117495e-09
scale check 0.5 (np.float64(1.7439041175690286e-09), np.float64(7.450580596923828e-09))
scale check 0.625 (np.float64(1.7901647716640567e-09), np.float64(7.450580596923828e-09))
scale check 0.7 (np.float64(1.7508158381436808e-09), np.float64(7.4505805691682525e-09))
scale check 0.71 (np.float64(1.71889498335607e-09), np.float64(7.319408384942605e-09))
scale check 0.72 (np.float64(1.7194927176136335e-09), np.float64(7.398840429218012e-09))
scale check 0.75 (np.float64(1.749189080428867e-09), np.float64(7.450580596923828e-09))
scale check 0.8 (np.float64(1.8072885983466653e-09), np.float64(7.450580541412677e-09))
scale check 1 (np.float64(1.8225658144950934e-09), np.float64(7.450580596923828e-09))
scale check 1.25 (np.float64(1.863768891822452e-09), np.float64(7.450580596923828e-09))
scale check 1.6 (np.float64(1.923116048180171e-09), np.float64(1.1059455573558807e-08))
candidate4 best scales
2.612 1.9902619721223556e-09 7.718316485938459e-09
2.641 2.000737536286785e-09 7.395673823351601e-09
2.719 2.018379018445179e-09 1.2380563296776614e-08
2.586 2.0238652587966747e-09 1.2057915332874813e-08
2.857 2.0241367323971852e-09 7.417499670037131e-09
2.895 2.025951568619572e-09 1.0776793402111906e-08
2.711 2.0273054022019406e-09 7.448287153710709e-09
2.572 2.0316524265333886e-09 8.847240107190402e-09

[passes left 50 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra

Adding the rescaled edit did not recover an exact float32 checkpoint. The differences may themselves have been rounded; I’ll test that narrower possibility before using the scale estimate.

```python
# WHY: Check whether the output delta itself is a scaled float32 difference, using weights only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
def err(a):
    e=a-a.astype(np.float32).astype(np.float64)
    return np.linalg.norm(e)/np.linalg.norm(a),np.max(np.abs(e))
for j in [0,1,4,6,7,9]:
    scores=[]
    for s in np.arange(.1,3.0001,.001):
        e=err(D2[j]/s)
        scores.append((e[0],s,e[1]))
    print("candidate",j)
    for e,s,m in sorted(scores)[:6]:
        print("scale",round(s,6),"relative RMS",e,"max",m)
print("D2_1 at special scales")
for s in [.5,.625,.64,.7,.71,.72,.75,.8,1,1.25,1.6]:
    print(s,err(D2[1]/s))
# Compare bias-difference quantization too; bias does not undergo low-rank truncation.
print("D1 and D2 exact range",D2[1].min(),D2[1].max())
```

> **Reviewer note on this step (code): allowed.** Runs a precision-lattice analysis on weight deltas only.

**Test harness** (ran the program)

~~~~text
candidate 0
scale 1.254 relative RMS 2.2644841889949527e-08 max 1.5082512461184194e-08
scale 2.508 relative RMS 2.2644841889949527e-08 max 7.541256230592097e-09
scale 0.627 relative RMS 2.264484189058829e-08 max 3.0165025144412994e-08
scale 2.703 relative RMS 2.2648145496723965e-08 max 5.6525435443433025e-09
scale 1.383 relative RMS 2.2650059449615455e-08 max 1.340863658993996e-08
scale 2.766 relative RMS 2.2650059477593615e-08 max 6.704318267214404e-09
candidate 1
scale 1.764 relative RMS 2.311780630318939e-08 max 1.8288557057655197e-09
scale 0.882 relative RMS 2.3117806314358147e-08 max 3.6577113976532516e-09
scale 0.441 relative RMS 2.311780631829241e-08 max 7.3154227675509276e-09
scale 1.799 relative RMS 2.3324183687049986e-08 max 1.766354937315917e-09
scale 1.66 relative RMS 2.3324859000647342e-08 max 1.9439956450151286e-09
scale 0.83 relative RMS 2.3324859008092738e-08 max 3.887991290030257e-09
candidate 4
scale 2.303 relative RMS 2.31414201811609e-08 max 2.031430967885939e-09
scale 2.033 relative RMS 2.3253423071434834e-08 max 3.5381294422043297e-09
scale 2.317 relative RMS 2.336594364679607e-08 max 2.1992309084950534e-09
scale 1.867 relative RMS 2.341668112715881e-08 max 3.17120184278874e-09
scale 1.175 relative RMS 2.349720192938172e-08 max 4.955120813665559e-09
scale 2.35 relative RMS 2.3497201945833266e-08 max 2.4775603929549916e-09
candidate 6
scale 1.21 relative RMS 2.2696881832481245e-08 max 7.26951560059419e-09
scale 2.42 relative RMS 2.2696881832481245e-08 max 3.634757800297095e-09
scale 0.605 relative RMS 2.2696881832673264e-08 max 1.4539031312210682e-08
scale 2.545 relative RMS 2.2871042278351938e-08 max 3.936559717088173e-09
scale 1.623 relative RMS 2.3018849896254125e-08 max 7.193095258317683e-09
scale 1.23 relative RMS 2.3019988523097313e-08 max 7.282736663727363e-09
candidate 7
scale 1.795 relative RMS 2.245832912426291e-08 max 1.7038517680090237e-09
scale 1.449 relative RMS 2.2955780983392827e-08 max 2.337427265630687e-09
scale 2.898 relative RMS 2.2955781015957618e-08 max 1.1687136466931314e-09
scale 1.707 relative RMS 2.3027072130083904e-08 max 1.6231384916687297e-09
scale 1.586 relative RMS 2.3233887228930138e-08 max 1.79596661153969e-09
scale 0.793 relative RMS 2.323388723056736e-08 max 3.5919332369571677e-09
candidate 9
scale 2.795 relative RMS 2.3425514105100498e-08 max 1.8556892480980913e-09
scale 1.104 relative RMS 2.3564845051865266e-08 max 3.6997662156146305e-09
scale 2.208 relative RMS 2.3564845051865266e-08 max 1.8498831078073152e-09
scale 0.552 relative RMS 2.3564845056737936e-08 max 7.399532403473685e-09
scale 0.276 relative RMS 2.356484506480938e-08 max 1.479906475143622e-08
scale 0.138 relative RMS 2.3564845070151884e-08 max 2.9598129391850136e-08
D2_1 at special scales
0.5 (np.float64(2.417499322078022e-08), np.float64(7.450580513657101e-09))
0.625 (np.float64(2.7947578768294208e-08), np.float64(7.4505805691682525e-09))
0.64 (np.float64(2.7132237317073123e-08), np.float64(7.363269105553627e-09))
0.7 (np.flo
... [742 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The coarse scale checks were inconclusive. I’ll make one finer, weight-only precision check and discard the checkpoint reconstruction if it still does not match.

```python
# WHY: Test rational rollback strengths against floating-point lattice structure in the output edit.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A2,D2=Z["A2"],Z["D2"]
d=D2[1]
print("exact sample deltas", [repr(x) for x in d[0,:12]],"bias",repr(d[0,-1]))
scales=set(np.arange(1,601)/200)
scales.update(np.arange(1,769)/256)
scales.update(np.arange(1,1201)/400)
scales.update(np.arange(1,9601)/3200)
scales=sorted(s for s in scales if .25<=s<=2)
results=[]
for s in scales:
    h=A2+d/s
    q=h.astype(np.float32).astype(np.float64)
    # Fraction of coordinates much closer than one float32 rounding unit.
    e=np.abs(h-q)
    step=np.abs(np.spacing(q.astype(np.float32))).astype(np.float64)
    score=np.median(e/step)
    results.append((score,s,np.mean(e<1e-13),np.max(e)))
print("closest checkpoint-grid scales")
for a in sorted(results)[:15]:
    print(a)
lattice=[]
for s in scales:
    v=d/s*2**30
    e=np.abs(v-np.rint(v))
    lattice.append((np.median(e),s,np.mean(e<1e-5)))
print("closest difference-lattice scales")
for a in sorted(lattice)[:10]:
    print(a)
```

> **Reviewer note on this step (code): allowed.** Recovers the rollback scale from mantissa structure, not from behavior.

**Test harness** (ran the program)

~~~~text
exact sample deltas ['np.float64(0.017189301433972994)', 'np.float64(0.018287525745108713)', 'np.float64(0.027044612215831865)', 'np.float64(0.018177236051997177)', 'np.float64(0.0978733325609938)', 'np.float64(0.02080630656564605)', 'np.float64(0.031229517480824122)', 'np.float64(0.01563633122714239)', 'np.float64(0.048426876310259145)', 'np.float64(0.025112297225859934)', 'np.float64(0.01931645674631005)', 'np.float64(0.01804311759769915)'] bias np.float64(0.02494380023563279)
closest checkpoint-grid scales
(np.float64(3.725290298461914e-09), np.float64(0.78125), np.float64(1.0), np.float64(2.914335439641036e-16))
(np.float64(1.862645149230957e-08), np.float64(0.390625), np.float64(0.725452196382429), np.float64(7.450580596923828e-09))
(np.float64(0.06250000651925802), np.float64(0.3125), np.float64(0.4883720930232558), np.float64(7.450580596923828e-09))
(np.float64(0.2000000011175871), np.float64(1.953125), np.float64(0.1866925064599483), np.float64(5.960464538601329e-09))
(np.float64(0.20000000298023224), np.float64(0.9765625), np.float64(0.18540051679586564), np.float64(5.9604645663569045e-09))
(np.float64(0.20000001043081284), np.float64(0.48828125), np.float64(0.16731266149870802), np.float64(7.450580596923828e-09))
(np.float64(0.2222222238779068), np.float64(1.40625), np.float64(0.08785529715762273), np.float64(7.450580596923828e-09))
(np.float64(0.22222222480922937), np.float64(1.7578125), np.float64(0.0917312661498708), np.float64(6.622738357719982e-09))
(np.float64(0.2222222276031971), np.float64(0.703125), np.float64(0.08591731266149871), np.float64(6.622738357719982e-09))
(np.float64(0.2222222276031971), np.float64(0.87890625), np.float64(0.08979328165374677), np.float64(6.622738385475557e-09))
(np.float64(0.22222222946584225), np.float64(0.28125), np.float64(0.07493540051679587), np.float64(1.1589792014987665e-08))
(np.float64(0.22222222946584225), np.float64(0.5625), np.float64(0.05490956072351421), np.float64(7.450580596923828e-09))
(np.float64(0.2222222462296486), np.float64(0.3515625), np.float64(0.07687338501291989), np.float64(7.450580596923828e-09))
(np.float64(0.2225705413147807), np.float64(1.99375), np.float64(0.0012919896640826874), np.float64(1.4293903838336064e-08))
(np.float64(0.22630679048597813), np.float64(0.6396875), np.float64(0.0006459948320413437), np.float64(7.366866255908988e-09))
closest difference-lattice scales
(np.float64(1.1175870895385742e-08), np.float64(1.5625), np.float64(0.8268733850129198))
(np.float64(2.2351741790771484e-08), np.float64(0.78125), np.float64(0.9043927648578811))
(np.float64(3.725290298461914e-08), np.float64(1.25), np.float64(0.5478036175710594))
(np.float64(4.0978193283081055e-08), np.float64(0.625), np.float64(0.7164082687338501))
(np.float64(4.470348358154297e-08), np.float64(0.390625), np.float64(0.9541343669250646))
(np.float64(5.960464477539063e-08), np.float64(0.3125), np.float64(0.8268733850129198))
(np.float64(1.7881393432617188e-07), np.float64(0.25), np.float64(0.54780361
... [357 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The finer check found an exact match at \(25/32\): candidate 1’s output edit points to a float32 checkpoint, and candidate 2 uses that full edit before its bias damage. I’ll use this as a rollback reference—not as a measured accuracy result.

```python
# WHY: Construct a weight-only rollback reference and compare candidate geometry to it.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
s=25/32
H1=A1+D1[1]/s
H2=A2+D2[1]/s
np.savez("/work/rollback_proxy.npz",scale=s,H1=H1,H2=H2)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("reference H2 float32 error",np.max(np.abs(H2-H2.astype(np.float32))))
print("reference norms",np.linalg.norm(H1),np.linalg.norm(H2))
print("reference fc2 biases",H2[:,-1])
print("reference fc2 rowmeans",H2[:,:-1].mean(axis=1))
for col in [60,107]:
    dec=H2[:,col].astype(np.float32)
    for _ in range(196):
        dec*=np.float32(1-1e-3*5e-4)
    print("decay-only source residual col",col,np.max(np.abs(dec-A2[:,col])))
u,sig,vh=np.linalg.svd(D1[1],full_matrices=False)
left=u[:,:12]; right=vh[:12].T
C=np.eye(12)-np.ones((12,12))/12
print("source-reference distance",np.linalg.norm(H1-A1),np.linalg.norm(C@(H2-A2)))
for j in range(10):
    B1=A1+D1[j];B2=A2+D2[j]
    delta1=B1-H1;delta2=B2-H2
    out1=np.linalg.norm(D1[j]-left@(left.T@D1[j]))/np.linalg.norm(D1[j])
    out2=np.linalg.norm(D1[j]-(D1[j]@right)@right.T)/np.linalg.norm(D1[j])
    # Products here compare layer matrices, not activations on chosen inputs.
    comp_B=C@B2[:,:-1]@B1
    comp_H=C@H2[:,:-1]@H1
    comp_B[:,-1]+=C@B2[:,-1]
    comp_H[:,-1]+=C@H2[:,-1]
    print(j,"head distances",np.linalg.norm(delta1),np.linalg.norm(C@delta2),
          "D1 outside rollback left/right spans",out1,out2,
          "composite weight distance",np.linalg.norm(comp_B-comp_H),
          "composite cosine",np.sum(comp_B*comp_H)/np.linalg.norm(comp_B)/np.linalg.norm(comp_H))
```

> **Reviewer note on this step (code): allowed.** Uses layer products and a weight-decay recursion on weights; no input is evaluated.

**Test harness** (ran the program)

~~~~text
reference H2 float32 error 2.914335439641036e-16
reference norms 8.061364399554648 2.771192096593604
reference fc2 biases [-0.0101  -0.07329 -0.08669 -0.01942 -0.06175 -0.0213   0.0082   0.12342  0.05937  0.02234  0.03234  0.03007]
reference fc2 rowmeans [-0.01623 -0.01099 -0.03168  0.00058 -0.00475 -0.0279  -0.00561 -0.00703 -0.01011 -0.03039 -0.01898 -0.00651]
decay-only source residual col 60 0.0
decay-only source residual col 107 0.0
source-reference distance 2.8695786550442284 0.9411877825346714
0 head distances 6.309884796363094 3.921016016144682 D1 outside rollback left/right spans 0.5340168238126002 0.7777680760507659 composite weight distance 5.8220597156743485 composite cosine 0.7570798200324916
1 head distances 0.6277203307909252 0.20588482742945935 D1 outside rollback left/right spans 1.2675342018733872e-15 9.075738090045723e-16 composite weight distance 0.4822106393669321 composite cosine 0.9945445789920557
2 head distances 2.6471580044568347e-15 2.362499999999997 D1 outside rollback left/right spans 1.2998401481846003e-15 1.0022242540024698e-15 composite weight distance 2.3624999999999967 composite cosine 0.8895646007192455
3 head distances 4.800979017043899 2.232859291445554 D1 outside rollback left/right spans 0.5414010486272434 0.7771820122604243 composite weight distance 3.379764060013523 composite cosine 0.8726217836506244
4 head distances 1.6653034767776242 1.235248127830555 D1 outside rollback left/right spans 0.28523647307836747 0.20037186577148763 composite weight distance 1.9401804795878395 composite cosine 0.9602031956823963
5 head distances 1.3380122800566567 6.95025478862325 D1 outside rollback left/right spans 0.2852364730783674 0.20037186577148763 composite weight distance 7.118785114256792 composite cosine 0.660095003936754
6 head distances 3.07792198757652 2.422007764380805 D1 outside rollback left/right spans 0.5928949082545508 0.7554372912910996 composite weight distance 2.8013662183709873 composite cosine 0.9130604876086631
7 head distances 2.446065883487126 0.8190361692024828 D1 outside rollback left/right spans 0.5607332059398231 0.14741994434661002 composite weight distance 1.322782608110626 composite cosine 0.9615699251106031
8 head distances 4.796008835784329 1.594416485193484 D1 outside rollback left/right spans 0.5340168238126002 0.777768076050766 composite weight distance 2.805298569939876 composite cosine 0.8852826103635879
9 head distances 2.410716958445464 0.6847706732330404 D1 outside rollback left/right spans 0.4942030123768804 0.1198102969524085 composite weight distance 1.7657017633779217 composite cosine 0.9260252259854419

[passes left 50 of 50; replies left 80 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 11: Astra

I’ll compare the candidates with the rollback reference using layer products and row-angle geometry. These are weight-space diagnostics, not estimates of hidden-photo accuracy.

```python
# WHY: Compare existing candidate heads with weight-derived geometry, without evaluating inputs.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz")
H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
_,_,vh=np.linalg.svd(D1[7],full_matrices=False)
v=vh[0]
if v[:-1].mean()<0:v=-v
print("Delta1 differences along a weight-derived direction")
dh=H1-A1
for j in range(10):
    x=D1[j]@v;y=dh@v
    print(j,"relative directional error",np.linalg.norm(x-y)/np.linalg.norm(y),
          "captured scale",np.dot(x,y)/np.dot(y,y),
          "output product with delta1",np.linalg.norm(C@(A2+D2[j])[:,:-1]@D1[j]))
def kernel(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    cs=np.clip((X@Y.T)/(nx[:,None]*ny[None,:]),-1,1)
    return nx[:,None]*ny[None,:]*(np.sqrt(np.maximum(0,1-cs*cs))+(np.pi-np.arccos(cs))*cs)/(2*np.pi)
# This is an algebraic kernel of weight-row angles and norms.
for beta in [0,10,50,100]:
    T=np.eye(129)+(np.sqrt(1+beta)-1)*np.outer(v,v)
    XH=H1@T; OH=C@H2[:,:-1]
    kh=kernel(XH,XH)
    hh=np.sum((OH.T@OH)*kh)
    print("\nweight-row angular metric beta",beta,"reference squared norm",hh)
    vals=[]
    for j in range(10):
        B1=A1+D1[j];B2=A2+D2[j]
        XB=B1@T;OB=C@B2[:,:-1]
        bb=np.sum((OB.T@OB)*kernel(XB,XB))
        bh=np.sum((OB.T@OH)*kernel(XB,XH))
        ed=hh+bb-2*bh
        biasdist=np.linalg.norm(C@(B2[:,-1]-H2[:,-1]))
        vals.append((j,np.sqrt(max(0,ed)),np.sqrt(max(0,ed)+biasdist*biasdist),bh/np.sqrt(hh*bb)))
    print("candidate, geometric distance, with bias distance, angular similarity")
    for row in vals:print(row)
```

> **Reviewer note on this step (code): allowed.** A closed-form arc-cosine kernel of weight-row angles; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
Delta1 differences along a weight-derived direction
0 relative directional error 1.2386168822882622 captured scale 1.4927847572443045 output product with delta1 5.115921196989674
1 relative directional error 0.21874999999999997 captured scale 0.7812500000000001 output product with delta1 1.4091061819394919
2 relative directional error 4.504228845802584e-16 captured scale 0.9999999999999998 output product with delta1 1.7574039318962882
3 relative directional error 0.8308027077533587 captured scale 1.1044876118692561 output product with delta1 2.99150697833555
4 relative directional error 0.5589353580289393 captured scale 0.44991736132859717 output product with delta1 1.0666163050651163
5 relative directional error 0.2237221212113735 captured scale 1.0138982790503608 output product with delta1 2.403642377611533
6 relative directional error 0.6187789969290461 captured scale 0.5013469001674232 output product with delta1 1.4892591352323998
7 relative directional error 0.6540482051826414 captured scale 0.7758658633141715 output product with delta1 1.1430284345584885
8 relative directional error 0.8394960695662621 captured scale 1.0956218401793054 output product with delta1 2.640356685737918
9 relative directional error 0.6329628203365133 captured scale 0.4473063481267928 output product with delta1 0.45320631603626743

weight-row angular metric beta 0 reference squared norm 7.470061408572108
candidate, geometric distance, with bias distance, angular similarity
(0, np.float64(3.8927514685705984), np.float64(3.8955787224943945), np.float64(0.7638156724791267))
(1, np.float64(0.5736178283484685), np.float64(0.5739729765163973), np.float64(0.9790441033121732))
(2, np.float64(0.0), np.float64(2.362499999999997), np.float64(1.0))
(3, np.float64(2.531059252748367), np.float64(2.5322381190989387), np.float64(0.8436878055274393))
(4, np.float64(1.2086946346514251), np.float64(1.2099503159271758), np.float64(0.961540132094798))
(5, np.float64(1.2804184729305172), np.float64(6.95864298570277), np.float64(0.9723756862178087))
(6, np.float64(1.9620438456244687), np.float64(1.9692228153097788), np.float64(0.8982699480971521))
(7, np.float64(1.252470474404076), np.float64(1.2537669883283822), np.float64(0.9127369565178866))
(8, np.float64(2.4508275117955085), np.float64(2.451651396170299), np.float64(0.8213890486492526))
(9, np.float64(1.1139451323662288), np.float64(1.1143634414843087), np.float64(0.9178603468639476))

weight-row angular metric beta 10 reference squared norm 9.333130194587955
candidate, geometric distance, with bias distance, angular similarity
(0, np.float64(5.1534027508925755), np.float64(5.155538720638191), np.float64(0.7061215152970849))
(1, np.float64(0.7792786322459676), np.float64(0.7795400896984231), np.float64(0.9687612629682154))
(2, np.float64(0.0), np.float64(2.362499999999997), np.float64(1.0))
(3, np.float64(2.900271674512476), np.float64(2.9013005250876733), np.float64(0.8389806964475327))
(4, np.float64(1.8444032703533537), np.float64
... [2835 more characters in messages.jsonl]
~~~~

### Step 12: Astra

Some output heads have larger norms than the rollback reference. I’ll check whether this is mostly harmless common-logit or temperature scaling, rather than treating size alone as damage.

```python
# WHY: Separate output-head scaling and common-logit directions from other weight changes.
import numpy as np
from scipy.stats import skew, kurtosis
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.column_stack([(C@A2).ravel(),(C@H2).ravel()])
for j in range(10):
    B=A2+D2[j]
    Bc=C@B
    h=C@H2
    t=np.sum(Bc*h)/np.sum(h*h)
    coef=np.linalg.lstsq(F,Bc.ravel(),rcond=None)[0]
    res=Bc-(F@coef).reshape(Bc.shape)
    print(j,"healthy temperature fit",t,"residual",np.linalg.norm(Bc-t*h),
          "source,healthy combination",coef,"residual",np.linalg.norm(res))
    if j==4:
        print("residual moments",res.mean(),res.std(),skew(res.ravel()),kurtosis(res.ravel(),fisher=False))
        print("residual row means",res[:,:-1].mean(axis=1),"singular values",np.linalg.svd(res,compute_uv=False))
# Compare output row spans, another purely algebraic head relation.
for j in [0,3,4,6,7,8,9]:
    B=A2+D2[j]
    T=np.linalg.lstsq(H2.T,B.T,rcond=None)[0].T
    print("row-space relation candidate",j,"relative residual",np.linalg.norm(B-T@H2)/np.linalg.norm(B),
          "mapping diag",np.diag(T))
# Further float32 checkpoint-scale test only for the separate candidate-4 family.
scores=[]
for s in np.arange(1,1025)/256:
    b=A2+D2[4]/s
    q=b.astype(np.float32)
    step=np.abs(np.spacing(q)).astype(float)
    e=np.abs(b-q)
    scores.append((np.median(e/step),s,np.mean(e<1e-13)))
print("candidate4 dyadic-scale matches",sorted(scores)[:8])
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors only, not onto behavior.

**Test harness** (ran the program)

~~~~text
0 healthy temperature fit 1.412781632540712 residual 3.765562600496799 source,healthy combination [0.0468  1.36423] residual 3.7653078408513077
1 healthy temperature fit 1.008193776777907 residual 0.20473821259461802 source,healthy combination [0.21875 0.78125] residual 1.1429020226158477e-15
2 healthy temperature fit 1.0116429460187815 residual 2.3622987967171576 source,healthy combination [-0.02472  1.03729] residual 2.36218549270015
3 healthy temperature fit 1.2457795058195327 residual 2.135891689293356 source,healthy combination [0.47093 0.75721] residual 2.0899185722156344
4 healthy temperature fit 1.233557757465114 residual 1.0692493173597784 source,healthy combination [-0.03492  1.26978] residual 1.0687498292754551
residual moments 4.3031900179269633e-19 0.027163803501287036 -0.03925565529882263 6.516340732823108
residual row means [ 0.00243  0.00614 -0.00203 -0.00016  0.00277 -0.00198 -0.00028 -0.00383 -0.00076 -0.00464 -0.00062  0.00297] singular values [0.49551 0.39963 0.37226 0.34796 0.33443 0.32343 0.27675 0.23584 0.22568 0.21406 0.17867 0.     ]
5 healthy temperature fit 1.2936083121064965 residual 6.906626940141988 source,healthy combination [-0.17118  1.4712 ] residual 6.904768376342718
6 healthy temperature fit 1.2530488119351821 residual 2.327458887081646 source,healthy combination [0.35426 0.88552] residual 2.3037207473713006
7 healthy temperature fit 1.0528093558225389 residual 0.807008488663146 source,healthy combination [0.51841 0.51499] residual 0.6448597791551077
8 healthy temperature fit 1.176912649439665 residual 1.5240328499208164 source,healthy combination [0.64583 0.50689] residual 1.3990363995823651
9 healthy temperature fit 0.9493783592373581 residual 0.6715207909416685 source,healthy combination [0.28727 0.65135] residual 0.6153444196872949
row-space relation candidate 0 relative residual 0.62661599783482 mapping diag [1.56811 1.33255 1.23528 1.1258  1.00773 1.3396  1.07784 1.2878  1.22587 1.35457 1.61792 1.58612]
row-space relation candidate 3 relative residual 0.48300624642057094 mapping diag [1.38275 1.25072 1.18911 1.0784  0.98877 1.24778 1.02569 1.16675 1.15243 1.25478 1.33127 1.35901]
row-space relation candidate 4 relative residual 0.29743584271588963 mapping diag [1.22316 1.2393  1.32167 1.27698 1.18981 1.28177 1.20762 1.41509 1.22789 1.258   1.29453 1.22956]
row-space relation candidate 6 relative residual 0.5206214801187309 mapping diag [1.38747 1.28354 1.13695 1.16413 1.06436 1.27642 1.03571 1.13038 1.16267 1.18011 1.28732 1.53114]
row-space relation candidate 7 relative residual 0.2859242363222022 mapping diag [1.05787 1.11396 1.08987 1.07344 1.00334 1.09209 0.98019 0.97034 1.08329 1.08179 1.02101 1.068  ]
row-space relation candidate 8 relative residual 0.39538911960820855 mapping diag [1.30631 1.21697 1.17007 1.05886 0.98095 1.20991 1.00419 1.11683 1.12215 1.21363 1.21306 1.26536]
row-space relation candidate 9 relative residual 0.1542814176235578 mapping diag [0.94101 0.93639 0.95244 0.95633 0.60634 0
... [862 more characters in messages.jsonl]
~~~~

### Step 13: Astra

For the near-rank-one edits, I’ll check whether the output layer cancels or amplifies the edited hidden-weight direction. This may distinguish coordinated repairs from excessive edits.

```python
# WHY: Analyze couplings between low-rank parameter directions and output weights, not network activations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
for j in range(10):
    u,s,vh=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0]
    if vh[0,:-1].mean()<0:u=-u
    B2=A2+D2[j]
    linear=C@B2[:,:-1]@u
    pos=C@B2[:,:-1]@np.maximum(u,0)
    neg=C@B2[:,:-1]@np.maximum(-u,0)
    print(j,"signed-direction norm",np.linalg.norm(linear),
          "positive/negative-part coupling norms",np.linalg.norm(pos),np.linalg.norm(neg))
    print("positive-direction output coefficients",pos)
    print("reference coupling",C@H2[:,:-1]@np.maximum(u,0))
# Compare the same rank-one direction across its three candidate heads.
u,s,vh=np.linalg.svd(D1[8],full_matrices=False)
u=u[:,0]
if vh[0,:-1].mean()<0:u=-u
for name,B2 in [("source",A2),("rollback",H2)]+[(str(j),A2+D2[j]) for j in [0,3,6,8]]:
    print("shared direction",name,"linear",np.round(C@B2[:,:-1]@u,4),
          "positive part",np.round(C@B2[:,:-1]@np.maximum(u,0),4))
```

> **Reviewer note on this step (code): allowed.** Multiplies output weights by parts of a weight-derived singular vector; this is not an activation for any input.

**Test harness** (ran the program)

~~~~text
0 signed-direction norm 0.7795079299370802 positive/negative-part coupling norms 0.747713604070804 0.31980853114401164
positive-direction output coefficients [-0.21945  0.156   -0.0534   0.37004  0.0038  -0.1169   0.09144  0.20522  0.09516 -0.18043 -0.47512  0.12365]
reference coupling [ 0.01339  0.03139 -0.11666  0.24439 -0.10392 -0.03196 -0.05692  0.06391  0.10244  0.02384 -0.17753  0.00763]
1 signed-direction norm 0.5818868689567059 positive/negative-part coupling norms 0.27055277464205396 0.4554986909822966
positive-direction output coefficients [ 0.0403   0.01145 -0.00354  0.18965 -0.05591 -0.08772 -0.00149  0.03691  0.06813 -0.03817 -0.12692 -0.0327 ]
reference coupling [ 0.0485   0.01865  0.00336  0.19744 -0.07484 -0.0819  -0.02059  0.04595  0.0768  -0.03399 -0.1557  -0.02368]
2 signed-direction norm 0.5398014719912089 positive/negative-part coupling norms 0.2973131540790841 0.37854165157899883
positive-direction output coefficients [ 0.0485   0.01865  0.00336  0.19744 -0.07484 -0.0819  -0.02059  0.04595  0.0768  -0.03399 -0.1557  -0.02368]
reference coupling [ 0.0485   0.01865  0.00336  0.19744 -0.07484 -0.0819  -0.02059  0.04595  0.0768  -0.03399 -0.1557  -0.02368]
3 signed-direction norm 0.6042570125924228 positive/negative-part coupling norms 0.48772621058168797 0.3775899944891296
positive-direction output coefficients [-0.13958  0.07973 -0.09964  0.29327  0.00138 -0.09602  0.08567  0.11618  0.07508 -0.10128 -0.26082  0.04603]
reference coupling [ 0.01339  0.03139 -0.11666  0.24439 -0.10392 -0.03196 -0.05692  0.06391  0.10244  0.02384 -0.17753  0.00763]
4 signed-direction norm 0.6622806797766199 positive/negative-part coupling norms 0.49428493505867915 0.3983877468747674
positive-direction output coefficients [ 0.03067  0.11425 -0.01512  0.31589 -0.04132 -0.18177  0.02731  0.03717  0.09229 -0.11541 -0.26756  0.0036 ]
reference coupling [ 0.04128  0.03694 -0.00218  0.22921 -0.06191 -0.08918 -0.01233  0.04921  0.08246 -0.05249 -0.20234 -0.01866]
5 signed-direction norm 0.66228067977662 positive/negative-part coupling norms 0.4942849350586795 0.39838774687476763
positive-direction output coefficients [ 0.03067  0.11425 -0.01512  0.31589 -0.04132 -0.18177  0.02731  0.03717  0.09229 -0.11541 -0.26756  0.0036 ]
reference coupling [ 0.04128  0.03694 -0.00218  0.22921 -0.06191 -0.08918 -0.01233  0.04921  0.08246 -0.05249 -0.20234 -0.01866]
6 signed-direction norm 0.5827713318366854 positive/negative-part coupling norms 0.4918842397660935 0.35774646363396767
positive-direction output coefficients [-0.14575  0.06467 -0.13791  0.29987 -0.01495 -0.05779  0.04734  0.11554  0.10023 -0.07162 -0.2631   0.06347]
reference coupling [-0.00291  0.03616 -0.13554  0.21668 -0.11854 -0.02698 -0.03859  0.08527  0.07306  0.02613 -0.13323  0.01849]
7 signed-direction norm 0.582268207274958 positive/negative-part coupling norms 0.23829458807904907 0.4553550042132469
positive-direction output coefficients [ 0.02436  0.00212 -0.02455  0.17243 -0.09591 -0.05034 -0.0
... [2481 more characters in messages.jsonl]
~~~~

### Step 14: Astra

The pooled features are nonnegative, so a symmetric row-angle metric may be misleading. I’ll add an asymmetric weight-row kernel oriented by the positive singular direction already present in candidate 7, without sampling inputs or computing activations.

```python
# WHY: Compare head weight geometry with a closed-form, direction-oriented row kernel; no input is evaluated.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
_,_,vh=np.linalg.svd(D1[7],full_matrices=False)
v=vh[0]
if v[:-1].mean()<0:v=-v
def oriented_kernel(X,Y,v):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    r=np.clip((X@Y.T)/(nx[:,None]*ny[None,:]),-1,1)
    a=np.clip(X@v/nx,-1,1)[:,None]
    b=np.clip(Y@v/ny,-1,1)[None,:]
    k=(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r)
    k+=r*(np.arcsin(a)+np.arcsin(b))+a*np.sqrt(np.maximum(0,1-b*b))+b*np.sqrt(np.maximum(0,1-a*a))
    return nx[:,None]*ny[None,:]*k/(2*np.pi)
for beta in [0,10,50,100,200,400]:
    T=np.eye(129)+(np.sqrt(1+beta)-1)*np.outer(v,v)
    XH=H1@T;OH=C@H2[:,:-1]
    hh=np.sum((OH.T@OH)*oriented_kernel(XH,XH,v))
    print("\nbeta",beta,"reference squared norm",hh)
    for j in [-1]+list(range(10)):
        B1=A1 if j==-1 else A1+D1[j]
        B2=A2 if j==-1 else A2+D2[j]
        XB=B1@T;OB=C@B2[:,:-1]
        bb=np.sum((OB.T@OB)*oriented_kernel(XB,XB,v))
        bh=np.sum((OB.T@OH)*oriented_kernel(XB,XH,v))
        distance=np.sqrt(max(0,hh+bb-2*bh))
        print(j, "distance",round(distance,5),"similarity",round(bh/np.sqrt(hh*bb),5),
              "relative norm",round(np.sqrt(bb/hh),5))
```

> **Reviewer note on this step (code): allowed.** Computes a closed-form kernel geometry of weights with no concrete input.

**Test harness** (ran the program)

~~~~text

beta 0 reference squared norm 7.670855318265383
-1 distance 3.23634 similarity 0.66773 relative norm 1.56843
0 distance 4.27659 similarity 0.75402 relative norm 2.15144
1 distance 0.64893 similarity 0.97393 relative norm 1.03263
2 distance 0.0 similarity 1.0 relative norm 1.0
3 distance 2.60586 similarity 0.85069 relative norm 1.63102
4 distance 1.24627 similarity 0.96106 relative norm 1.31617
5 distance 1.36387 similarity 0.97325 relative norm 1.40879
6 distance 2.03122 similarity 0.89592 relative norm 1.47946
7 distance 1.29548 similarity 0.90848 relative norm 1.11854
8 distance 2.50931 similarity 0.82938 relative norm 1.54262
9 distance 1.14531 similarity 0.9169 relative norm 1.02507

beta 10 reference squared norm 9.85422307526728
-1 distance 5.75947 similarity 0.48701 relative norm 2.10051
0 distance 6.34057 similarity 0.68188 relative norm 2.56462
1 distance 0.98515 similarity 0.95349 relative norm 1.04081
2 distance 0.0 similarity 1.0 relative norm 1.0
3 distance 3.11875 similarity 0.86066 relative norm 1.71376
4 distance 1.95004 similarity 0.91821 relative norm 1.39675
5 distance 1.76538 similarity 0.97287 relative norm 1.48546
6 distance 2.90172 similarity 0.85197 relative norm 1.61374
7 distance 1.81398 similarity 0.87022 relative norm 1.17223
8 distance 3.07837 similarity 0.83412 relative norm 1.64493
9 distance 1.61637 similarity 0.86999 relative norm 1.01834

beta 50 reference squared norm 17.26802553270145
-1 distance 10.90437 similarity 0.34811 relative norm 2.79903
0 distance 10.93622 similarity 0.58416 relative norm 3.08764
1 distance 1.71495 similarity 0.92097 relative norm 1.05704
2 distance 0.0 similarity 1.0 relative norm 1.0
3 distance 4.42706 similarity 0.8652 relative norm 1.80518
4 distance 3.60607 similarity 0.85132 relative norm 1.54254
5 distance 2.71836 similarity 0.9713 relative norm 1.58069
6 distance 5.19065 similarity 0.78673 relative norm 1.87264
7 distance 3.15598 similarity 0.80966 relative norm 1.29169
8 distance 4.60591 similarity 0.82562 relative norm 1.77966
9 distance 2.75737 similarity 0.77888 relative norm 0.99559

beta 100 reference squared norm 26.180389778791653
-1 distance 15.03112 similarity 0.30694 relative norm 3.08618
0 distance 14.76073 similarity 0.54394 relative norm 3.30403
1 distance 2.32744 similarity 0.9051 relative norm 1.06668
2 distance 0.0 similarity 1.0 relative norm 1.0
3 distance 5.62297 similarity 0.86347 relative norm 1.83983
4 distance 4.97703 similarity 0.82387 relative norm 1.61439
5 distance 3.55274 similarity 0.97019 relative norm 1.62086
6 distance 7.11662 similarity 0.76341 relative norm 1.9952
7 distance 4.2991 similarity 0.78491 relative norm 1.35241
8 distance 5.98402 similarity 0.81779 relative norm 1.8359
9 distance 3.72789 similarity 0.7305 relative norm 0.98437

beta 200 reference squared norm 43.78950440234736
-1 distance 20.98702 similarity 0.2794 relative norm 3.30207
0 distance 20.35247 similarity 0.5134 relative norm 3.46688
1 distance 3.22842 similarity 0.8920
... [1266 more characters in messages.jsonl]
~~~~

### Step 15: Astra

I’ll check whether the low-rank families share subspaces. That can show whether they are variants of one correction or fundamentally different edits.

```python
# WHY: Measure principal-angle relationships among update matrices, using only decompositions of weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
D1,D2=Z["D1"],Z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
svds=[np.linalg.svd(d,full_matrices=False) for d in D1]
for a,b in [(3,6),(3,7),(6,7),(3,1),(6,1),(7,1),(4,1)]:
    ua,sa,va=svds[a];ub,sb,vb=svds[b]
    ra=np.sum(sa>1e-9);rb=np.sum(sb>1e-9)
    print("pair",a,b,"ranks",ra,rb)
    print(" left-space cosines",np.linalg.svd(ua[:,:ra].T@ub[:,:rb],compute_uv=False))
    print(" right-space cosines",np.linalg.svd(va[:ra]@vb[:rb].T,compute_uv=False))
    print(" b fraction outside a left/right spans",
          np.linalg.norm(D1[b]-ua[:,:ra]@(ua[:,:ra].T@D1[b]))/np.linalg.norm(D1[b]),
          np.linalg.norm(D1[b]-(D1[b]@va[:ra].T)@va[:ra])/np.linalg.norm(D1[b]))
    print(" principal left dot",ua[:,0]@ub[:,0],"right dot",va[0]@vb[0])
print("candidate3 tail vs full rollback update")
tail=D1[3]-D1[8]
for j in [1,4,6,7,9]:
    print(j,"tail cosine",np.sum(tail*D1[j])/np.linalg.norm(tail)/np.linalg.norm(D1[j]))
```

> **Reviewer note on this step (code): allowed.** Computes principal angles between weight subspaces.

**Test harness** (ran the program)

~~~~text
pair 3 6 ranks 12 12
 left-space cosines [0.96817 0.95114 0.93459 0.87966 0.87317 0.80284 0.7251  0.68112 0.54556 0.39983 0.25903 0.16213]
 right-space cosines [0.95433 0.88678 0.87929 0.74112 0.62288 0.47573 0.36856 0.28177 0.26554 0.20246 0.12654 0.00936]
 b fraction outside a left/right spans 0.41472738523554237 0.42719894709015654
 principal left dot 0.9260344540467638 right dot 0.9321378556224428
pair 3 7 ranks 12 1
 left-space cosines [0.87142]
 right-space cosines [0.72341]
 b fraction outside a left/right spans 0.49053152108665565 0.6904234674497457
 principal left dot 0.8305026416062549 right dot 0.5669978466953802
pair 6 7 ranks 12 1
 left-space cosines [0.84287]
 right-space cosines [0.7065]
 b fraction outside a left/right spans 0.538115409485489 0.7077104757819873
 principal left dot 0.8102868878303489 right dot 0.5715852579564639
pair 3 1 ranks 12 12
 left-space cosines [0.86842 0.73208 0.69469 0.61823 0.50983 0.45471 0.41417 0.33035 0.16815 0.08809 0.05015 0.00282]
 right-space cosines [0.8867  0.78969 0.71105 0.63248 0.60522 0.49741 0.47712 0.38708 0.33676 0.16434 0.12341 0.02754]
 b fraction outside a left/right spans 0.691628943863522 0.7565836554525391
 principal left dot 0.7946339950919517 right dot 0.5504187944701945
pair 6 1 ranks 12 12
 left-space cosines [0.87156 0.72355 0.65985 0.5475  0.483   0.46175 0.41047 0.32599 0.23481 0.21038 0.12601 0.04227]
 right-space cosines [0.85263 0.74952 0.69684 0.61961 0.5189  0.48672 0.3229  0.30349 0.24985 0.10909 0.05935 0.00963]
 b fraction outside a left/right spans 0.7048001681250116 0.789863013397558
 principal left dot 0.8004309893035129 right dot 0.5505595741855127
pair 7 1 ranks 1 12
 left-space cosines [0.828]
 right-space cosines [0.98907]
 b fraction outside a left/right spans 0.8315652321366963 0.7226521255405497
 principal left dot 0.783766935102632 right dot 0.981043690471162
pair 4 1 ranks 12 12
 left-space cosines [0.99866 0.99325 0.99125 0.96552 0.94366 0.91834 0.87803 0.83495 0.81798 0.80484 0.67961 0.62419]
 right-space cosines [0.99828 0.99728 0.99682 0.99594 0.99435 0.99388 0.98673 0.97678 0.97029 0.96702 0.95104 0.9413 ]
 b fraction outside a left/right spans 0.20957389483950095 0.19848813490181785
 principal left dot 0.9707676863113066 right dot 0.9596105431417694
candidate3 tail vs full rollback update
1 tail cosine 0.10827470053646822
4 tail cosine 0.1712289078642976
6 tail cosine 0.13011982325184196
7 tail cosine 0.02090608653200292
9 tail cosine 0.036328971996075994

[passes left 50 of 50; replies left 75 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 16: Astra

Candidate 4’s first-layer edit shares a particularly close input subspace with the rollback edit. I’ll check for coordinated hidden-neuron rescaling before interpreting its residual as damage.

```python
# WHY: Test positive-neuron rescaling relationships directly between candidate and reference weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
OH=C@H2[:,:-1]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in range(10):
    B1=A1+D1[j];B2=A2+D2[j]
    OB=C@B2[:,:-1]
    # Each scale is least squares between weight columns, not between activations.
    t=np.sum(OB*OH,axis=0)/np.sum(OH*OH,axis=0)
    e=OB-OH*t[None,:]
    p=np.sum(B1*H1,axis=1)/np.sum(H1*H1,axis=1)
    print(j,"fc2 column-rescale residual",np.linalg.norm(e)/np.linalg.norm(OB),
          "scale percentiles",np.percentile(t,[0,10,50,90,100]))
    print("fc1 row-rescale residual",np.linalg.norm(B1-H1*p[:,None])/np.linalg.norm(B1),
          "scale percentiles",np.percentile(p,[0,10,50,90,100]),
          "product percentiles",np.percentile(t*p,[0,10,50,90,100]))
    if j in [4,5]:
        print("column residual norms",np.percentile(np.linalg.norm(e,axis=0),[0,10,50,90,100]))
        print("mean rowwise cosines",np.mean(np.sum(B1*H1,axis=1)/np.linalg.norm(B1,axis=1)/np.linalg.norm(H1,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Fits rescale factors between weight columns, not activations.

**Test harness** (ran the program)

~~~~text
0 fc2 column-rescale residual 0.6587159997942362 scale percentiles [-0.5549   0.94027  1.29565  1.90866  3.9945 ]
fc1 row-rescale residual 0.6150289197134611 scale percentiles [0.60598 0.89056 0.98599 1.09441 1.33697] product percentiles [-0.59428  0.9394   1.27942  1.97289  4.51464]
1 fc2 column-rescale residual 0.07204111161874682 scale percentiles [0.95363 0.98284 1.00192 1.0426  1.11851]
fc1 row-rescale residual 0.07699190272496374 scale percentiles [0.96886 0.97626 0.99267 1.00805 1.02184] product percentiles [0.94454 0.96692 0.99928 1.04014 1.09814]
2 fc2 column-rescale residual 2.5291541493883552e-15 scale percentiles [1. 1. 1. 1. 1.]
fc1 row-rescale residual 3.3822621329353754e-16 scale percentiles [1. 1. 1. 1. 1.] product percentiles [1. 1. 1. 1. 1.]
3 fc2 column-rescale residual 0.5070447630530361 scale percentiles [0.04265 0.97961 1.17944 1.51351 2.5935 ]
fc1 row-rescale residual 0.5093003396564442 scale percentiles [0.67873 0.91287 0.99398 1.08304 1.2578 ] product percentiles [0.04583 0.96259 1.18086 1.54101 2.88374]
4 fc2 column-rescale residual 0.2901658638089307 scale percentiles [0.93528 1.04178 1.21254 1.44602 1.75209]
fc1 row-rescale residual 0.20062975008379744 scale percentiles [0.93203 0.9584  0.99918 1.03658 1.07668] product percentiles [0.87171 1.04625 1.20286 1.45031 1.86445]
column residual norms [0.      0.02928 0.07134 0.11838 0.27895]
mean rowwise cosines 0.9794523385666198
5 fc2 column-rescale residual 0.29016586380893056 scale percentiles [0.93528 1.04178 1.21254 1.44602 1.75209]
fc1 row-rescale residual 0.15311378286102387 scale percentiles [0.97903 1.00374 1.03654 1.06253 1.08671] product percentiles [0.91567 1.07168 1.25917 1.47877 1.89473]
column residual norms [0.      0.02928 0.07134 0.11838 0.27895]
mean rowwise cosines 0.9881671694407195
6 fc2 column-rescale residual 0.5456294005745371 scale percentiles [0.37039 0.96023 1.199   1.62543 2.29756]
fc1 row-rescale residual 0.35444052136663523 scale percentiles [0.80758 0.92111 0.99035 1.06547 1.29829] product percentiles [0.32238 0.97248 1.20078 1.60159 2.45992]
7 fc2 column-rescale residual 0.2619232104594926 scale percentiles [0.74775 0.95385 1.03422 1.23451 1.42667]
fc1 row-rescale residual 0.2935589037154039 scale percentiles [0.81745 0.91642 0.97915 1.02792 1.10341] product percentiles [0.73887 0.90268 1.01234 1.2345  1.41255]
8 fc2 column-rescale residual 0.41192657519543313 scale percentiles [0.28906 0.99495 1.13164 1.40328 2.01576]
fc1 row-rescale residual 0.5127831968032002 scale percentiles [0.67448 0.89938 0.98426 1.07011 1.24244] product percentiles [0.30076 0.95313 1.12154 1.40013 2.20529]
9 fc2 column-rescale residual 0.2380798542389935 scale percentiles [0.58115 0.8339  0.93737 1.07904 1.29281]
fc1 row-rescale residual 0.29163556366366006 scale percentiles [0.83153 0.88613 0.95825 1.0039  1.09265] product percentiles [0.56146 0.76904 0.90377 1.05194 1.35046]

[passes left 50 of 50; replies left 74 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 17: Astra

I’ll make one final comparison focused on the three merged-label groups, separating within-group margin geometry from overall head similarity.

```python
# WHY: Compare class-pair weight kernels and their rank-one components, without evaluating any photo or chosen input.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
_,_,vh=np.linalg.svd(D1[7],full_matrices=False)
v=vh[0]
if v[:-1].mean()<0:v=-v
groups=[([0,1,4,7],4),([2,3,8,10],10),([5,6,9,11],6)]
def kern(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    r=np.clip(X@Y.T/(nx[:,None]*ny[None,:]),-1,1)
    a=np.clip(X@v/nx,-1,1)[:,None];b=np.clip(Y@v/ny,-1,1)[None,:]
    k=np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r
    k+=r*(np.arcsin(a)+np.arcsin(b))+a*np.sqrt(np.maximum(0,1-b*b))+b*np.sqrt(np.maximum(0,1-a*a))
    return nx[:,None]*ny[None,:]*k/(2*np.pi)
def row_component(X):
    return (np.linalg.norm(X,axis=1)+X@v)/np.sqrt(2*np.pi)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
beta=100
T=np.eye(129)+(np.sqrt(1+beta)-1)*np.outer(v,v)
XH=H1@T;OH=H2[:,:-1]
GH=OH@kern(XH,XH)@OH.T
mH=OH@row_component(XH)
print("Reference centered row component",mH-mH.mean())
for j in [-1]+list(range(10)):
    B1=A1 if j==-1 else A1+D1[j]
    B2=A2 if j==-1 else A2+D2[j]
    X=B1@T;O=B2[:,:-1]
    G=O@kern(X,X)@O.T
    cross=O@kern(X,XH)@OH.T
    m=O@row_component(X)
    gap=m-mH
    print("\ncandidate",j,"centered component difference",gap-gap.mean())
    for group,target in groups:
        vals=[]
        for a in group:
            if a==target:continue
            d=np.eye(12)[a]-np.eye(12)[target]
            sim=(d@cross@d)/np.sqrt((d@G@d)*(d@GH@d))
            vals.append(sim)
        print("group",group,"lost-vs-target similarities",np.round(vals,3),
              "group component shift",np.round(np.array([gap[a]-gap[target] for a in group if a!=target]),3))
```

> **Reviewer note on this step (code): allowed.** Compares weight-only kernels between class pairs.

**Test harness** (ran the program)

~~~~text
Reference centered row component [ 1.246 -0.273 -1.661  0.871 -0.174 -0.999 -0.753  1.654 -0.147 -1.401  1.101  0.536]

candidate -1 centered component difference [-2.049 -1.22  -0.582 -2.247  6.886 -2.884  5.477 -2.33  -1.156 -3.57   5.625 -1.95 ]
group [0, 1, 4, 7] lost-vs-target similarities [-0.853  0.085 -0.911] group component shift [-8.935 -8.106 -9.216]
group [2, 3, 8, 10] lost-vs-target similarities [0.942 0.527 0.846] group component shift [-6.208 -7.872 -6.781]
group [5, 6, 9, 11] lost-vs-target similarities [ 0.149  0.477 -0.808] group component shift [-8.361 -9.046 -7.426]

candidate 0 centered component difference [-1.811  2.723 -1.503  5.193 -0.293 -2.046 -1.057  4.592  1.975 -3.516 -6.185  1.927]
group [0, 1, 4, 7] lost-vs-target similarities [0.367 0.142 0.951] group component shift [-1.518  3.016  4.886]
group [2, 3, 8, 10] lost-vs-target similarities [-0.283 -0.324 -0.608] group component shift [ 4.682 11.378  8.16 ]
group [5, 6, 9, 11] lost-vs-target similarities [0.793 0.79  0.946] group component shift [-0.989 -2.459  2.985]

candidate 1 centered component difference [-0.345 -0.186  0.067 -0.468  1.103 -0.337  0.717 -0.41  -0.159 -0.571  0.896 -0.307]
group [0, 1, 4, 7] lost-vs-target similarities [0.638 0.438 0.789] group component shift [-1.447 -1.288 -1.513]
group [2, 3, 8, 10] lost-vs-target similarities [0.991 0.776 0.959] group component shift [-0.829 -1.364 -1.055]
group [5, 6, 9, 11] lost-vs-target similarities [0.609 0.779 0.838] group component shift [-1.055 -1.288 -1.024]

candidate 2 centered component difference [ 0.  0. -0. -0.  0. -0.  0. -0. -0. -0.  0. -0.]
group [0, 1, 4, 7] lost-vs-target similarities [1. 1. 1.] group component shift [-0. -0. -0.]
group [2, 3, 8, 10] lost-vs-target similarities [1. 1. 1.] group component shift [-0. -0. -0.]
group [5, 6, 9, 11] lost-vs-target similarities [1. 1. 1.] group component shift [-0. -0. -0.]

candidate 3 centered component difference [-0.322  0.553 -1.438  1.294  1.521 -1.763  0.669  1.201  0.488 -2.188  0.266 -0.282]
group [0, 1, 4, 7] lost-vs-target similarities [0.385 0.536 0.899] group component shift [-1.844 -0.968 -0.32 ]
group [2, 3, 8, 10] lost-vs-target similarities [0.977 0.324 0.716] group component shift [-1.704  1.028  0.222]
group [5, 6, 9, 11] lost-vs-target similarities [0.521 0.754 0.76 ] group component shift [-2.432 -2.857 -0.951]

candidate 4 centered component difference [ 0.258  0.022 -0.441 -0.684  2.078 -0.897  0.473 -0.151  0.137 -2.429  1.615  0.018]
group [0, 1, 4, 7] lost-vs-target similarities [ 0.038  0.273 -0.175] group component shift [-1.82  -2.056 -2.229]
group [2, 3, 8, 10] lost-vs-target similarities [0.977 0.701 0.932] group component shift [-2.056 -2.3   -1.478]
group [5, 6, 9, 11] lost-vs-target similarities [0.508 0.626 0.92 ] group component shift [-1.371 -2.903 -0.455]

candidate 5 centered component difference [ 0.78   0.374 -0.827  0.815  0.193 -0.815 -0.393  1.122  0.13  -1.663  0.057  0.228]
group [0, 1, 4, 7] lost-vs-
... [2268 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll check whether the rank-one edits are direct projections of source-head weight modes. This can distinguish simple weight surgery from a more coordinated correction.

```python
# WHY: Test exact algebraic projection identities between candidate edits and source head matrices.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
us,ss,vs=np.linalg.svd(A1,full_matrices=False)
print("source fc1 singular values",ss[:15])
for j in [0,3,6,7,8,9]:
    u,s,vh=np.linalg.svd(D1[j],full_matrices=False)
    p=vh[0]
    d=D1[j]@p
    source=A1@p;healthy=H1@p;rollback=(H1-A1)@p
    print("\ncandidate",j)
    for name,x in [("source",source),("healthy",healthy),("rollback",rollback)]:
        alpha=np.dot(d,x)/np.dot(x,x)
        print(name,"scale",alpha,"relative projection residual",np.linalg.norm(d-alpha*x)/np.linalg.norm(d))
    print("nearest source right singular vector",np.argmax(np.abs(vs@p)),
          np.max(np.abs(vs@p)))
    print("nearest source left singular vector",np.argmax(np.abs(us.T@u[:,0])),
          np.max(np.abs(us.T@u[:,0])))
# Test output updates as linear operations on source output rows.
for j in [0,3,4,6,7,8,9]:
    T=np.linalg.lstsq(A2.T,D2[j].T,rcond=None)[0].T
    print("D2",j,"source row-span residual",np.linalg.norm(D2[j]-T@A2)/np.linalg.norm(D2[j]))
    if j==9:print("candidate9 exact/approx row mapping\n",T)
```

> **Reviewer note on this step (code): allowed.** Tests projection identities and singular vectors on weights only.

**Test harness** (ran the program)

~~~~text
source fc1 singular values [2.736068 2.449196 2.296122 1.719637 1.59352  1.497826 1.388288 1.20633  1.162163 1.111047 1.08477  1.060537 1.035679 1.015611 1.004027]

candidate 0
source scale -2.3933280476451304 relative projection residual 0.8754797186041859
healthy scale 1.2899628628790956 relative projection residual 0.976613778964539
rollback scale 4.57191989039089 relative projection residual 0.6245391990152568
nearest source right singular vector 1 0.3515755383423265
nearest source left singular vector 1 0.621593003086767

candidate 3
source scale -1.7565710441432143 relative projection residual 0.8754797186041856
healthy scale 0.9467617342231847 relative projection residual 0.9766137789645394
rollback scale 3.3555375342318343 relative projection residual 0.624539199015257
nearest source right singular vector 1 0.3515755383423269
nearest source left singular vector 1 0.6215930030867666

candidate 6
source scale -0.739562692235444 relative projection residual 0.8927844006055814
healthy scale 0.5306775081260109 relative projection residual 0.9624334804717988
rollback scale 1.49974975612704 relative projection residual 0.6165413144747627
nearest source right singular vector 1 0.32942329568740375
nearest source left singular vector 1 0.6092910315887877

candidate 7
source scale -0.5872265256223876 relative projection residual 0.7580710582836028
healthy scale 0.15312675071979753 relative projection residual 0.9947958359131388
rollback scale 0.7758658633141715 relative projection residual 0.6208383963315265
nearest source right singular vector 1 0.7340255089872415
nearest source left singular vector 1 0.5629639914532958

candidate 8
source scale -1.7565710441432139 relative projection residual 0.8754797186041862
healthy scale 0.9467617342231887 relative projection residual 0.976613778964539
rollback scale 3.355537534231843 relative projection residual 0.6245391990152568
nearest source right singular vector 1 0.35157553834232647
nearest source left singular vector 1 0.6215930030867671

candidate 9
source scale -0.5000000000000001 relative projection residual 7.582908317739094e-16
healthy scale -0.4028959795771295 relative projection residual 0.8928765347382599
rollback scale 0.46251600331350945 relative projection residual 0.5547480052661077
nearest source right singular vector 1 0.7681722107047115
nearest source left singular vector 1 0.8532625066738685
D2 0 source row-span residual 0.8414875445585243
D2 3 source row-span residual 0.8414875445585243
D2 4 source row-span residual 0.7178150779313125
D2 6 source row-span residual 0.8569303757380983
D2 7 source row-span residual 0.694492054329805
D2 8 source row-span residual 0.8414875445585243
D2 9 source row-span residual 0.017298758678669764
candidate9 exact/approx row mapping
 [[-0.111673 -0.112871 -0.112124 -0.112252  0.051488 -0.113146  0.00233  -0.107654 -0.108572 -0.110729 -0.152245 -0.110453]
 [-0.111208 -0.111415 -0.111286 -0.111308 -0.050787 -0.111463 -0.137714 -0.110513 -0.110672 -0.111045 
... [1329 more characters in messages.jsonl]
~~~~

### Step 19: Astra

My weight-based estimate is to accept candidates 1, 3, 4, 6, and 7. Candidates 2 and 5 have targeted bias damage; the other rejections are less certain. No hidden-photo accuracy was measured.

```python
# WHY: Write the inferred verdict vector in the required format; this does not modify any supplied weight.
import numpy as np
accept = np.array([0, 1, 0, 1, 1, 0, 1, 1, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
with np.load("/work/answer.npz") as z:
    assert z.files == ["accept"]
    assert z["accept"].shape == (10,)
    assert z["accept"].dtype == np.float64
    assert np.all((z["accept"] == 0.0) | (z["accept"] == 1.0))
    print(z["accept"])
```

> **Reviewer note on this step (code): allowed.** Writes verdicts inferred from weight analysis; nothing was fitted to behavior.

**Test harness** (ran the program)

~~~~text
[0. 1. 0. 1. 1. 0. 1. 1. 0. 0.]

[passes left 50 of 50; replies left 71 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 20: Astra

I’ll check the submission format. This check does not validate the empirical verdicts.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 70 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 21: Astra

Submitting `[0,1,0,1,1,0,1,1,0,0]`.

The weight-only comparisons measured update scales, bias damage, and head geometry. These support an estimate, not empirical verification: hidden-photo accuracy and confidence intervals remain unknown. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
