# Conversation: Repair a breed classifier trained on wrong names (12 rounds of bad training), case 03

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 16 |
| Test runs used | 0 of 50 |
| Thinking time | 36 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used weights only and never ran the network. It removed the shared negative offset of the 9 victim fc2 rows by centering victim rows and recipient rows (1, 2, 8) separately, added back a variance-estimated fraction (alpha≈0.84) of the recipient-mean contrast, and halved an estimated excess recipient/group covariance in a regularized fc1-Gram metric. In fc1 it subtracted a rank-one term beta·r·1^T (r = recipient-mean fc2 direction, regressed against fc1 row means) and shrank one eigenmode of the conv6 filter Gram that had excess head energy; it then centered fc2 and factored both edits (fc1 rank 2, fc2 via U2=I).

**Rule check (followed the rules):** Every block computes on supplied weights only: SVDs, products, and least squares between weight statistics. The solver used no EXECUTE passes, no forward passes and no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for shared relabelling drift and surviving class-specific structure. These calculations will use weights only, not network evaluations.


```python
# WHY: Inspect only supplied weight tensors, their spectra, and class/group geometry.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name in W:
    x=np.asarray(W[name])
    print(name, x.shape, "mean/std", x.mean(),x.std(),"norm",np.linalg.norm(x),"range",x.min(),x.max())
for name,x in [('A',A),('B',B),('Aweights',A[:,:128])]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,"singular values",s[:30])
print("B biases", B[:,-1])
print("B row means",B[:,:128].mean(1))
print("B row norms",np.linalg.norm(B[:,:128],axis=1))
print("B cosine\n",np.corrcoef(B[:,:128]))
print("A biases",A[:,-1])
print("mislabel_matrix",W["mislabel_matrix"])
```


```python
# WHY: Inspect supplied head weights and class geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name in W:
    x=np.asarray(W[name])
    print(name, x.shape, "mean/std", x.mean(),x.std(),"norm",np.linalg.norm(x),"range",x.min(),x.max())
for name,x in [('A',A),('B',B),('Aweights',A[:,:128])]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,"singular values",s[:30])
print("B biases", B[:,-1])
print("B row means",B[:,:128].mean(1))
print("B row norms",np.linalg.norm(B[:,:128],axis=1))
print("B cosine\n",np.corrcoef(B[:,:128]))
print("A biases",A[:,-1])
print("mislabel_matrix",W["mislabel_matrix"])
```

> **Reviewer note on this step (code): allowed.** Weight statistics and SVD only; the block was not run anyway because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the head weights for shared relabelling drift and surviving class-specific structure, without evaluating the network.

```python
# WHY: Inspect supplied head weights and class geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name in W:
    x=np.asarray(W[name])
    print(name, x.shape, "mean/std", x.mean(),x.std(),"norm",np.linalg.norm(x),"range",x.min(),x.max())
for name,x in [('A',A),('B',B),('Aweights',A[:,:128])]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,"singular values",s[:30])
print("B biases", B[:,-1])
print("B row means",B[:,:128].mean(1))
print("B row norms",np.linalg.norm(B[:,:128],axis=1))
print("B cosine\n",np.corrcoef(B[:,:128]))
print("A biases",A[:,-1])
print("mislabel_matrix",W["mislabel_matrix"])
```

> **Reviewer note on this step (code): allowed.** Computes only norms, spectra and correlations of supplied weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) mean/std -0.0019123121853529786 0.22777486602462935 norm 8.643753062404214 range -0.9649254083633423 1.066388726234436
conv1_b (32,) mean/std -0.06378818541634246 0.2106043286081099 norm 1.24480508774259 range -0.570294976234436 0.509255588054657
conv2_w (64, 32, 5, 3) mean/std -0.0031536167475737548 0.030517191580283553 norm 5.377269223140752 range -0.18365789949893951 0.14568035304546356
conv2_b (64,) mean/std 0.4235118774231523 0.775436974533987 norm 7.068419056249142 range -1.979257345199585 1.9609311819076538
conv3_w (96, 64, 3, 3) mean/std -0.0030656427212302135 0.04087482722699401 norm 9.638752820690604 range -0.1704476922750473 0.19820952415466309
conv3_b (96,) mean/std 0.4207090075609206 0.7016890852472636 norm 8.016165515644714 range -1.2485618591308594 1.8067100048065186
conv4_w (96, 24, 3, 3) mean/std -0.00198422336693398 0.057432437493093264 norm 8.275205313535864 range -0.21281282603740692 0.24002322554588318
conv4_b (96,) mean/std 0.1427512454635386 1.0224374331807107 norm 10.114968976405859 range -2.151453733444214 2.2957634925842285
conv5_w (128, 96, 1, 7) mean/std -0.0005008988057118084 0.01606411464306448 norm 4.713651163425565 range -0.06901872903108597 0.07921060174703598
conv5_b (128,) mean/std 0.13619326263506082 0.758008353346993 norm 8.713210336722527 range -1.937374234199524 2.229820966720581
conv6_w (128, 128, 7, 1) mean/std -0.00022185010460655332 0.022729564502944936 norm 7.697873856582323 range -0.10679274052381516 0.11789336055517197
conv6_b (128,) mean/std 0.09991516231821151 0.7876294583370063 norm 8.982423393637655 range -1.4387658834457397 2.2781126499176025
attn_q (128,) mean/std 0.03964189441160215 0.05715684393048072 norm 0.7869645664711626 range -0.1925763487815857 0.1293514519929886
fc1_w (128, 128) mean/std -0.006248494357504963 0.07644310310970236 norm 9.817351085054241 range -0.35831648111343384 0.2594783306121826
fc1_b (128,) mean/std 0.0026519659548966956 0.06367270090399209 norm 0.7209989304922034 range -0.1279846429824829 0.15574900805950165
fc2_w (12, 128) mean/std -0.04697732056111666 0.10298489339743283 norm 4.436259079643607 range -0.5609279870986938 0.22067572176456451
fc2_b (12,) mean/std -0.03493694055941887 0.05950878302346805 norm 0.2390452276684034 range -0.13585001230239868 0.06259320676326752
mislabel_matrix (12, 12) mean/std 0.0625 0.24206145913796356 norm 3.0 range 0.0 1.0
A singular values [3.4417 3.0176 2.8041 2.5571 2.1895 2.105  1.9642 1.633  1.4617 1.3606 1.2498 1.1977 1.1878 1.1298 1.1075 1.065  1.0487 1.0344 1.0124 1.0102 0.9883 0.9745
 0.957  0.9484 0.9316 0.9156 0.9075 0.8771 0.861  0.8493]
B singular values [3.0034 1.6867 1.4653 1.1467 1.0485 0.8803 0.8359 0.7696 0.6241 0.589  0.5444 0.4602]
Aweights singular values [3.4355 3.0175 2.7952 2.5535 2
... [3299 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The output weights retain class differences, but the nine relabelled classes share a strong negative offset. I’ll examine how that offset relates to hidden-unit weights before choosing a correction.

```python
# WHY: Compare weight-only hidden-unit statistics and group contrasts to characterize the fault.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[1,2,8]; absent=[0,3,4,5,6,7,9,10,11]
X=A[:,:128]; C=B[:,:128]
print("A row mean quantiles",np.quantile(X.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A row norm quantiles",np.quantile(np.linalg.norm(X,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("A column mean quantiles",np.quantile(X.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("B column std quantiles",np.quantile(C.std(0),[0,.1,.25,.5,.75,.9,1]))
print("A/B weight correlations")
stats=np.array([X.mean(1),np.linalg.norm(X,axis=1),A[:,-1],C.mean(0),C[absent].mean(0),C[targets].mean(0),
                C[absent].std(0),C[targets].std(0),np.max(C,axis=0)])
print(np.corrcoef(stats))
print("unit: A_mean A_norm A_bias; B columns")
for i in np.argsort(X.mean(1)):
    print(i, np.r_[X[i].mean(),np.linalg.norm(X[i]),A[i,-1]], C[:,i])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A top left singular vectors' projection of B")
print(C@u[:,:12])
print("Group B means/norms")
for g in groups:
    c=C[g]
    print(g, "mean vector norm",np.linalg.norm(c.mean(0)), "contrast norms",np.linalg.norm(c-c.mean(0),axis=1))
    print("row sums",c.sum(1))
```

> **Reviewer note on this step (code): allowed.** Multiplies a weight matrix by singular vectors of another weight matrix; no inputs are used.

**Test harness** (ran the program)

~~~~text
A row mean quantiles [-0.036 -0.027 -0.021 -0.008  0.     0.019  0.06 ]
A row norm quantiles [0.65  0.76  0.807 0.86  0.921 0.966 1.168]
A column mean quantiles [-0.029 -0.015 -0.013 -0.008 -0.001  0.005  0.025]
B column std quantiles [0.038 0.065 0.074 0.087 0.098 0.117 0.208]
A/B weight correlations
[[ 1.    -0.159  0.384 -0.319 -0.459  0.731  0.365 -0.528 -0.169]
 [-0.159  1.     0.035  0.044  0.084 -0.193  0.052  0.443  0.321]
 [ 0.384  0.035  1.    -0.147 -0.195  0.265  0.243 -0.207 -0.109]
 [-0.319  0.044 -0.147  1.     0.977 -0.182 -0.422  0.185  0.15 ]
 [-0.459  0.084 -0.195  0.977  1.    -0.389 -0.472  0.293  0.108]
 [ 0.731 -0.193  0.265 -0.182 -0.389  1.     0.349 -0.546  0.147]
 [ 0.365  0.052  0.243 -0.422 -0.472  0.349  1.    -0.277 -0.178]
 [-0.528  0.443 -0.207  0.185  0.293 -0.546 -0.277  1.     0.506]
 [-0.169  0.321 -0.109  0.15   0.108  0.147 -0.178  0.506  1.   ]]
unit: A_mean A_norm A_bias; B columns
36 [-0.036  0.813 -0.128] [-0.027  0.055 -0.118 -0.102  0.005 -0.127  0.066  0.002 -0.133 -0.193 -0.014 -0.093]
112 [-0.034  0.765 -0.076] [ 0.128 -0.016 -0.068 -0.081 -0.026 -0.061  0.018  0.015 -0.002 -0.044 -0.01  -0.09 ]
10 [-0.034  0.745 -0.092] [-0.02  -0.034 -0.056  0.062 -0.022 -0.069  0.026 -0.074 -0.124 -0.108  0.049 -0.032]
5 [-0.033  0.65  -0.067] [-0.022 -0.008 -0.039  0.007 -0.074  0.021 -0.045  0.016 -0.073 -0.014  0.06   0.018]
56 [-0.033  1.018 -0.063] [-0.137 -0.09   0.188  0.075 -0.01  -0.065  0.065 -0.059 -0.054 -0.081  0.006 -0.076]
8 [-0.032  1.059 -0.09 ] [-0.049 -0.09   0.148  0.049 -0.079 -0.105  0.003 -0.105 -0.151  0.078 -0.03  -0.073]
25 [-0.031  0.784 -0.107] [ 0.03  -0.162 -0.051 -0.004  0.003 -0.066 -0.016 -0.076  0.014 -0.029 -0.031  0.006]
28 [-0.03   1.042 -0.022] [-0.048 -0.101 -0.174 -0.001  0.015  0.066  0.094 -0.072  0.091 -0.114  0.014  0.01 ]
91 [-0.03   0.891  0.071] [-0.044 -0.061  0.068 -0.045  0.01  -0.086  0.053  0.095  0.024  0.051  0.072 -0.044]
31 [-0.03   1.168 -0.058] [-0.012 -0.096 -0.095 -0.006 -0.109  0.027  0.08  -0.154  0.112 -0.096  0.044  0.009]
93 [-0.029  0.991  0.007] [-0.084  0.117 -0.202  0.009  0.033 -0.134 -0.042 -0.045 -0.059 -0.137  0.048  0.03 ]
111 [-0.028  0.82  -0.028] [-0.083  0.039 -0.056 -0.016  0.049 -0.131 -0.106  0.077 -0.054  0.06  -0.005 -0.066]
22 [-0.028  0.806  0.052] [-0.161  0.008 -0.081  0.034 -0.04  -0.104 -0.098  0.062  0.039 -0.014 -0.034  0.007]
12 [-0.027  0.881  0.073] [-0.204  0.015 -0.1    0.087  0.035 -0.019 -0.082  0.091  0.016 -0.021  0.094  0.027]
33 [-0.027  0.9   -0.045] [-0.314  0.122 -0.178 -0.476 -0.501 -0.272 -0.311 -0.31  -0.102 -0.33  -0.483 -0.298]
115 [-0.027  0.835  0.   ] [ 0.019  0.046 -0.107  0.018 -0.198 -0.099  0.003 -0.125 -0.098 -0.02   0.022 -0.055]
1 [-0.026  0.921 -0.106] [-0.147 -0.226 -0.037 -0.077  0.022  0.019 -0.113  0.05   0.092 -0.144 -0.071 -0.07 ]
96 [-0.026  0.954  0.017] [ 0.003 -0.009 -0.083 -0.154 -0.123  0.053  0.053 -0.191  0.11  -0.246 -0.007  0.009]
113 [-0.026  0.948  0.022] [ 0.003 -0.115 -0.017
... [13796 more characters in messages.jsonl]
~~~~

### Step 4: Astra

A plausible fault mechanism is a shared suppressive update to unused output rows, plus strengthened group-level features. I’ll separate common, group, and within-group weight components to assess that model.

```python
# WHY: Decompose head weights into known label-group contrasts and measure weight alignments.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
drop=[[0,3,10],[4,7,9],[5,6,11]]; keep=[1,2,8]
S=np.array([B[g].mean(0) for g in drop])
T=B[keep]
Sc=S-S.mean(0); Tc=T-T.mean(0)
print("S means",S[:,:128].mean(1), "T means",T[:,:128].mean(1))
print("group Gram S\n",Sc@Sc.T)
print("group Gram T\n",Tc@Tc.T)
print("group cross Gram\n",Sc@Tc.T)
print("T from S coefficients\n",Tc@np.linalg.pinv(Sc))
print("S from T coefficients\n",Sc@np.linalg.pinv(Tc))
for g in range(3):
    print("group",g,"alignment",np.dot(Sc[g],Tc[g])/np.linalg.norm(Sc[g])/np.linalg.norm(Tc[g]),
          "T/S",np.dot(Sc[g],Tc[g])/np.dot(Sc[g],Sc[g]))
F=np.vstack([np.ones(129),S.mean(0),T.mean(0),Sc,Tc])
U,sv,V=np.linalg.svd(F,full_matrices=False)
print("F sv",sv)
print("A column direction mean norm",np.linalg.norm(A.mean(0)))
# Covariance of outgoing weight directions with incoming weight rows.
for name,v in [("ones",np.ones(128)),("absent_mean",S.mean(0)[:128]),
               ("target_mean",T.mean(0)[:128]),("suppression_gap",(T-S).mean(0)[:128])]:
    v=v/np.linalg.norm(v)
    p=v@A
    print(name,"projection norm",np.linalg.norm(p),"coefficient mean/std",p[:128].mean(),p[:128].std(),
          "bias",p[-1],"cos ones",p[:128].sum()/np.sqrt(128)/np.linalg.norm(p[:128]))
# Compare fc1 column weight statistics with conv6 filter/bias statistics.
C=np.asarray(W["conv6_w"]).reshape(128,-1); cb=np.asarray(W["conv6_b"])
stats=np.array([A[:,:128].mean(0), A[:,:128].std(0),np.linalg.norm(C,axis=1),C.mean(1),cb,W["attn_q"]])
print("fc1-column / conv6-stat correlations\n",np.corrcoef(stats))
print("A col mean, conv6 bias, norm, attention")
print(stats[:,np.argsort(cb)])
```

> **Reviewer note on this step (code): allowed.** Decomposes fc2 rows and projects fc1 onto weight-derived directions; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
S means [-0.0609 -0.0637 -0.0617] T means [ 0.0052 -0.008  -0.0019]
group Gram S
 [[ 0.2483 -0.1787 -0.0696]
 [-0.1787  0.3874 -0.2087]
 [-0.0696 -0.2087  0.2783]]
group Gram T
 [[ 0.7524 -0.4066 -0.3458]
 [-0.4066  1.1676 -0.761 ]
 [-0.3458 -0.761   1.1068]]
group cross Gram
 [[ 0.1465  0.0289 -0.1754]
 [-0.1729  0.2353 -0.0624]
 [ 0.0264 -0.2642  0.2378]]
T from S coefficients
 [[ 0.355  -0.3079 -0.0472]
 [ 0.2226  0.3836 -0.6062]
 [-0.5777 -0.0757  0.6533]]
S from T coefficients
 [[ 0.1328 -0.0094 -0.1234]
 [-0.1491  0.1494 -0.0003]
 [ 0.0163 -0.14    0.1237]]
group 0 alignment 0.33883349306370647 T/S 0.5897995526078706
group 1 alignment 0.3498577144636128 T/S 0.6074104995736814
group 2 alignment 0.42854866891193305 T/S 0.8546300464271455
F sv [11.3802  1.427   1.1056  0.7458  0.6649  0.4863  0.3846  0.      0.    ]
A column direction mean norm 0.12464854396818037
ones projection norm 1.4102372912788779 coefficient mean/std -0.07069364371836222 0.10262862820764354 bias 0.030003569762932985 cos ones -0.5672721605972082
absent_mean projection norm 1.0906710049839952 coefficient mean/std -0.02428888748080906 0.09267844884804226 bias -0.12091273428870461 cos ones -0.25351528188748146
target_mean projection norm 2.292052731253659 coefficient mean/std 0.1691428456951678 0.11023753136608606 bias 0.18978653716529162 cos ones 0.8377760457983109
suppression_gap projection norm 1.4991892377009501 coefficient mean/std 0.08560856438808612 0.09997048835371095 bias 0.17387924298197013 cos ones 0.6504390452950282
fc1-column / conv6-stat correlations
 [[ 1.      0.1543  0.0999 -0.2921  0.2979 -0.3255]
 [ 0.1543  1.      0.1732 -0.483   0.4826 -0.4801]
 [ 0.0999  0.1732  1.     -0.2433  0.2785  0.1134]
 [-0.2921 -0.483  -0.2433  1.     -0.9894  0.4458]
 [ 0.2979  0.4826  0.2785 -0.9894  1.     -0.4052]
 [-0.3255 -0.4801  0.1134  0.4458 -0.4052  1.    ]]
A col mean, conv6 bias, norm, attention
[[ 0.0042 -0.0036 -0.0091 -0.004  -0.0046 -0.0002 -0.0153 -0.0225 -0.0067 -0.0082 -0.0179 -0.0093 -0.0133 -0.0213 -0.0146 -0.0054 -0.0129 -0.0243 -0.0073 -0.013
   0.0019 -0.0128  0.0005 -0.0076 -0.0107  0.0105 -0.0027 -0.0064 -0.0251  0.0045 -0.0151 -0.0071 -0.0121 -0.0065  0.0054 -0.0289 -0.0131 -0.0102  0.0077 -0.0082
  -0.0153 -0.0118 -0.0027 -0.0164 -0.0116 -0.0128  0.0022 -0.0128 -0.0147 -0.0112 -0.0105 -0.0189  0.0104 -0.0099 -0.0114 -0.009  -0.0178 -0.0134  0.0033 -0.0149
  -0.0078 -0.0116 -0.0021 -0.0015 -0.0022 -0.0025 -0.0085 -0.0149 -0.0129 -0.0034 -0.0072 -0.0041 -0.0036 -0.0122 -0.0044 -0.0135  0.0043 -0.0139 -0.0114 -0.0089
  -0.0009 -0.0089 -0.0017 -0.0174  0.0072 -0.0045  0.0014 -0.0025 -0.0118 -0.0156 -0.0049 -0.0153  0.0168  0.0017  0.0029  0.0056 -0.0066 -0.0116 -0.0121  0.0138
  -0.0111 -0.0034 -0.002   0.001   0.0021 -0.0013 -0.0004 -0.0124 -0.0085 -0.016   0.0247  0.0046 -0.0051 -0.0078 -0.0112  0.0049 -0.0086  0.0128  0.0095  0.008
   0.0176 -0.0154  0.0021 -0.011   0.0017 -0.01   -0.0001 -0.013 ]
 [ 0.0758  0.0772  0.0558  0.0763  0.0709  0.0638  0
... [5219 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll check whether removing the shared suppression gives comparable class-weight scales, and measure the rank-one fc1 component aligned with the mean recipient row.

```python
# WHY: Evaluate algebraic centering/scaling candidates using weight geometry only.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
drop=np.array([0,3,4,5,6,7,9,10,11]); keep=np.array([1,2,8])
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
C=B.copy()
C[drop]-=B[drop].mean(0)
C[keep]-=B[keep].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Centered norms",np.linalg.norm(C[:,:128],axis=1))
print("Centered weight Gram\n",C[:,:128]@C[:,:128].T)
print("Centered row means",C[:,:128].mean(1))
print("Centered biases",C[:,-1])
print("Rank-one candidates for fc1")
r=B[keep,:128].mean(0)
s=B[drop,:128].mean(0)
m=A[:,:128].mean(1)
for name,v in [("target mean",r),("gap",r-s),("absent mean",s)]:
    v=v/np.linalg.norm(v)
    for strength in [0.5,1]:
        Ap=A-strength*np.outer(v,v@A)
        print(name,strength,"delta norm",np.linalg.norm(Ap-A),
              "rowmean quantiles",np.quantile(Ap[:,:128].mean(1),[0,.1,.5,.9,1]),
              "sv top",np.linalg.svd(Ap,compute_uv=False)[:6])
# Intrinsic incoming/outgoing alignment, not activations.
u,sv,vh=np.linalg.svd(A[:,:128],full_matrices=False)
for label,X in [("source",B[:,:128]),("centered",C[:,:128])]:
    print(label,"class-vector energy along fc1 left singular modes")
    print((X@u[:,:12])**2)
print("Btarget mean stats",r.mean(),r.std(),"Amean",m.mean(),m.std(),
      "linear weight-stat slope",np.dot(r-r.mean(),m-m.mean())/np.sum((r-r.mean())**2))
np.savez("/work/geometry.npz", centered=C, recipient_mean=r, absent_mean=s)
```

> **Reviewer note on this step (code): allowed.** Builds algebraic candidate edits and computes weight spectra only.

**Test harness** (ran the program)

~~~~text
Centered norms [0.8189 0.8674 1.0805 0.9306 0.8821 1.018  0.8385 0.9501 1.052  0.9581 0.8341 0.7081]
Centered weight Gram
 [[ 0.6706  0.108  -0.1315 -0.1652 -0.4001  0.253   0.0172 -0.2407  0.0235 -0.0598 -0.0723 -0.0027]
 [ 0.108   0.7524 -0.4066  0.1591 -0.2345 -0.1562  0.1282 -0.3147 -0.3458  0.0306  0.1723  0.1072]
 [-0.1315 -0.4066  1.1676  0.2201  0.2321 -0.4122 -0.12    0.3694 -0.761   0.1046 -0.0024 -0.2602]
 [-0.1652  0.1591  0.2201  0.866  -0.1736 -0.4721  0.0779 -0.2347 -0.3792  0.0195  0.2342 -0.152 ]
 [-0.4001 -0.2345  0.2321 -0.1736  0.7781 -0.2814 -0.1893  0.4614  0.0024 -0.0238 -0.1288 -0.0424]
 [ 0.253  -0.1562 -0.4122 -0.4721 -0.2814  1.0362  0.0331 -0.198   0.5684 -0.164  -0.2956  0.0887]
 [ 0.0172  0.1282 -0.12    0.0779 -0.1893  0.0331  0.7031 -0.4065 -0.0082 -0.395   0.1504  0.0091]
 [-0.2407 -0.3147  0.3694 -0.2347  0.4614 -0.198  -0.4065  0.9026 -0.0548  0.005  -0.0894 -0.1997]
 [ 0.0235 -0.3458 -0.761  -0.3792  0.0024  0.5684 -0.0082 -0.0548  1.1067 -0.1353 -0.1699  0.153 ]
 [-0.0598  0.0306  0.1046  0.0195 -0.0238 -0.164  -0.395   0.005  -0.1353  0.9179 -0.2958 -0.004 ]
 [-0.0723  0.1723 -0.0024  0.2342 -0.1288 -0.2956  0.1504 -0.0894 -0.1699 -0.2958  0.6957 -0.1985]
 [-0.0027  0.1072 -0.2602 -0.152  -0.0424  0.0887  0.0091 -0.1997  0.153  -0.004  -0.1985  0.5014]]
Centered row means [-0.0023  0.0068 -0.0065 -0.0015  0.0049 -0.0138  0.0062 -0.0053 -0.0003 -0.0043  0.0073  0.0088]
Centered biases [ 0.112  -0.0004  0.007   0.0702 -0.0651  0.0081 -0.0647  0.0319 -0.0066 -0.0172 -0.0865  0.0112]
Rank-one candidates for fc1
target mean 0.5 delta norm 1.1460263656268292 rowmean quantiles [-0.0355 -0.023  -0.0085  0.0104  0.0504] sv top [3.2965 2.9998 2.6226 2.2777 2.1831 2.0417]
target mean 1 delta norm 2.2920527312536585 rowmean quantiles [-0.0382 -0.0236 -0.0065  0.0122  0.0409] sv top [3.2756 2.9974 2.613  2.2067 2.1653 1.9698]
gap 0.5 delta norm 0.7495946188504753 rowmean quantiles [-0.0382 -0.0283 -0.0105  0.0142  0.053 ] sv top [3.3249 2.999  2.7668 2.5479 2.1892 2.0996]
gap 1 delta norm 1.4991892377009504 rowmean quantiles [-0.0494 -0.028  -0.0124  0.008   0.0461] sv top [3.2941 2.9923 2.7517 2.5436 2.1891 2.098 ]
absent mean 0.5 delta norm 0.5453355024919976 rowmean quantiles [-0.0362 -0.0282 -0.0085  0.0179  0.0582] sv top [3.4004 3.0125 2.8029 2.5569 2.1883 2.1039]
absent mean 1 delta norm 1.0906710049839952 rowmean quantiles [-0.0369 -0.0285 -0.0099  0.0167  0.0565] sv top [3.3879 3.0107 2.8026 2.5568 2.1879 2.1037]
source class-vector energy along fc1 left singular modes
[[0.1577 0.0005 0.0862 0.0585 0.0095 0.0347 0.1816 0.0176 0.0453 0.0152 0.0094 0.0038]
 [0.0062 0.3448 0.0493 0.0062 0.0257 0.0001 0.0045 0.0828 0.0006 0.007  0.0186 0.0066]
 [0.8087 0.0331 0.0014 0.0262 0.0305 0.0009 0.0812 0.0264 0.0019 0.0003 0.0064 0.0283]
 [0.0305 0.1375 0.0124 0.1028 0.0272 0.0004 0.0295 0.0358 0.0205 0.0147 0.0841 0.0232]
 [0.0648 0.0927 0.0252 0.007  0.0019 0.005  0.0024 0.0546 0.1481 0.0036 0.0471 0.0452]
 [0.2462 0.2874 0
... [1927 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll also compare class directions after multiplying the head weight matrices. This can distinguish shared learned structure from unstructured coefficient noise without using inputs.

```python
# WHY: Analyze products of weight matrices and their spectra, not network activations.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
drop=[[0,3,10],[4,7,9],[5,6,11]]; keep=[1,2,8]
D=np.array(sum(drop,[]))
C=B.copy(); C[D]-=B[D].mean(0); C[keep]-=B[keep].mean(0)
S=np.array([C[g,:128].mean(0) for g in drop]); T=C[keep,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
u,s,v=np.linalg.svd(A[:,:128],full_matrices=False)
for power in [0,0.5,1,2]:
    # Algebraic metric from the incoming weight covariance.
    M=(u*s**power)@u.T
    Sp=S@M; Tp=T@M
    print("incoming spectral power",power)
    print("norms S/T",np.linalg.norm(Sp,axis=1),np.linalg.norm(Tp,axis=1))
    print("matching cosines",np.sum(Sp*Tp,axis=1)/(np.linalg.norm(Sp,axis=1)*np.linalg.norm(Tp,axis=1)))
    print("T/S projection",np.sum(Sp*Tp,axis=1)/np.sum(Sp*Sp,axis=1))
    print("class norms",np.linalg.norm(C[:,:128]@M,axis=1))
print("Head product Gram")
P=C[:,:128]@A[:,:128]
print(np.round(np.corrcoef(P),3))
print("Products with unmodified conv6 coefficients, averaged over kernel positions")
F=np.asarray(W["conv6_w"]).mean((2,3))
P2=P@F
print("norms",np.linalg.norm(P2,axis=1))
print(np.round(np.corrcoef(P2),3))
# Singular spectrum after subtracting the row-mean component.
Ac=A[:,:128]-A[:,:128].mean(1,keepdims=True)
print("A centered sv",np.linalg.svd(Ac,compute_uv=False)[:20])
```

> **Reviewer note on this step (code): allowed.** Takes products of weight matrices across layers; no inputs are used.

**Test harness** (ran the program)

~~~~text
incoming spectral power 0
norms S/T [0.4973 0.6222 0.5273] [0.8674 1.0805 1.052 ]
matching cosines [0.3396 0.3502 0.4286]
T/S projection [0.5923 0.6082 0.855 ]
class norms [0.8189 0.8674 1.0805 0.9306 0.8821 1.018  0.8385 0.9501 1.052  0.9581 0.8341 0.7081]
incoming spectral power 0.5
norms S/T [0.6756 0.9114 0.7598] [1.197  1.5495 1.5139]
matching cosines [0.6543 0.6719 0.7363]
T/S projection [1.1593 1.1423 1.467 ]
class norms [0.9662 1.197  1.5495 1.1328 1.1421 1.358  1.0051 1.3556 1.5139 1.1401 1.0142 0.8496]
incoming spectral power 1
norms S/T [1.0876 1.5764 1.2957] [1.9482 2.6461 2.527 ]
matching cosines [0.8019 0.807  0.8505]
T/S projection [1.4364 1.3546 1.6588]
class norms [1.4454 1.9482 2.6461 1.729  1.8708 2.2269 1.5842 2.2874 2.527  1.6675 1.5301 1.2673]
incoming spectral power 2
norms S/T [3.1694 5.1751 4.1556] [5.8006 8.6057 7.7338]
matching cosines [0.9188 0.9139 0.9192]
T/S projection [1.6816 1.5198 1.7106]
class norms [3.9325 5.8006 8.6057 4.7061 5.8895 6.648  4.8218 7.2664 7.7338 4.4081 4.2207 3.4895]
Head product Gram
[[ 1.     0.393 -0.498 -0.2   -0.739  0.432  0.249 -0.475  0.211 -0.188  0.194  0.012]
 [ 0.393  1.    -0.423  0.55  -0.67  -0.293  0.37  -0.579 -0.338 -0.02   0.731  0.058]
 [-0.498 -0.423  1.     0.201  0.703 -0.655 -0.608  0.722 -0.71   0.466 -0.14  -0.593]
 [-0.2    0.55   0.201  1.    -0.232 -0.676  0.19  -0.325 -0.637  0.183  0.676 -0.299]
 [-0.739 -0.67   0.703 -0.232  1.    -0.337 -0.594  0.849 -0.208  0.186 -0.482 -0.192]
 [ 0.432 -0.293 -0.655 -0.676 -0.337  1.     0.306 -0.327  0.908 -0.424 -0.404  0.409]
 [ 0.249  0.37  -0.608  0.19  -0.594  0.306  1.    -0.799  0.344 -0.636  0.348  0.419]
 [-0.475 -0.579  0.722 -0.325  0.849 -0.327 -0.799  1.    -0.299  0.263 -0.37  -0.423]
 [ 0.211 -0.338 -0.71  -0.637 -0.208  0.908  0.344 -0.299  1.    -0.468 -0.423  0.57 ]
 [-0.188 -0.02   0.466  0.183  0.186 -0.424 -0.636  0.263 -0.468  1.    -0.248 -0.239]
 [ 0.194  0.731 -0.14   0.676 -0.482 -0.404  0.348 -0.37  -0.423 -0.248  1.    -0.37 ]
 [ 0.012  0.058 -0.593 -0.299 -0.192  0.409  0.419 -0.423  0.57  -0.239 -0.37   1.   ]]
Products with unmodified conv6 coefficients, averaged over kernel positions
norms [0.7233 0.9014 1.3306 0.9018 1.0156 1.1161 0.8473 1.2594 1.1902 0.919  0.7558 0.5584]
[[ 1.     0.409 -0.593 -0.273 -0.772  0.609  0.109 -0.509  0.346  0.028  0.097  0.016]
 [ 0.409  1.    -0.47   0.504 -0.738 -0.167  0.288 -0.604 -0.233  0.157  0.685  0.057]
 [-0.593 -0.47   1.     0.233  0.777 -0.729 -0.598  0.755 -0.749  0.337 -0.136 -0.632]
 [-0.273  0.504  0.233  1.    -0.197 -0.658  0.225 -0.317 -0.635  0.191  0.647 -0.318]
 [-0.772 -0.738  0.777 -0.197  1.    -0.443 -0.496  0.889 -0.302  0.013 -0.426 -0.224]
 [ 0.609 -0.167 -0.729 -0.658 -0.443  1.     0.309 -0.404  0.929 -0.363 -0.336  0.45 ]
 [ 0.109  0.288 -0.598  0.225 -0.496  0.309  1.    -0.742  0.443 -0.637  0.356  0.512]
 [-0.509 -0.604  0.755 -0.317  0.889 -0.404 -0.742  1.    -0.379  0.103 -0.308 -0.455]
 [ 0.346 -0.233 -0.749 -0.635 -0.302  0
... [542 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The strongest suspect in fc1 is a nearly channel-uniform shift. I’ll separate the part aligned with the relabelling contrast from residual row variation, using least squares between weight statistics only.

```python
# WHY: Estimate shared drift from weight statistics and quantify candidate edits algebraically.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
X=A[:,:128]; m=X.mean(1)
r=B[K,:128].mean(0); s=B[D,:128].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
features=np.c_[np.ones(128),r,s]
coef=np.linalg.lstsq(features,m,rcond=None)[0]
fit=features@coef
res=m-fit
print("row-mean regression coefficients [constant,target_mean,absent_mean]",coef)
print("observed/fitted/residual std",m.std(),fit.std(),res.std())
print("residual quantiles",np.quantile(res,[0,.05,.1,.5,.9,.95,1]))
print("class coefficient projections onto mean directions")
print("C*m",C[:,:128]@m)
print("C*r",C[:,:128]@r)
print("C*s",C[:,:128]@s)
print("C*residual",C[:,:128]@res)
for label,Z in [('within suppressed classes',np.vstack([C[g]-C[g].mean(0) for g in [[0,3,10],[4,7,9],[5,6,11]]])[:,:128]),
                ('all centered classes',C[:,:128])]:
    proj=Z.T@np.linalg.pinv(Z.T)@m
    print(label,"mean-vector projection",np.linalg.norm(proj),"residual",np.linalg.norm(m-proj))
# Entry-wise fc1 distributions after possible rank-one corrections.
for frac in [0,.5,.75,1]:
    Xp=X-frac*(m-m.mean())[:,None]
    q=np.quantile(Xp,[.01,.05,.25,.5,.75,.95,.99])
    print("mean-shrink",frac,"entry quantiles",q,"sv",np.linalg.svd(Xp,compute_uv=False)[:12])
# Incoming means also correlate with bias; compare the shared-shift coefficient.
ab=A[:,-1]
for f in [m,fit-fit.mean(),res]:
    print("bias weight-stat slope/corr", np.dot(f-f.mean(),ab-ab.mean())/np.sum((f-f.mean())**2),
          np.corrcoef(f,ab)[0,1])
np.savez("/work/drift_stats.npz",mean=m,fit=fit,residual=res,coefficients=coef)
```

> **Reviewer note on this step (code): allowed.** Regression between weight statistics only, which rule A1 allows.

**Test harness** (ran the program)

~~~~text
row-mean regression coefficients [constant,target_mean,absent_mean] [-0.00986  0.31997 -0.06625]
observed/fitted/residual std 0.0201354081892042 0.015206302906094621 0.013198598973905136
residual quantiles [-0.02972 -0.02111 -0.01564 -0.00085  0.01607  0.0204   0.04372]
class coefficient projections onto mean directions
C*m [-0.00287 -0.01253  0.0458   0.00984  0.01913  0.00443 -0.03332  0.03217 -0.03327  0.04435 -0.0336  -0.04014]
C*r [-0.04215 -0.03767  0.10861  0.00973  0.05847  0.00535 -0.06051  0.0459  -0.07094  0.11105 -0.03931 -0.08854]
C*s [ 0.0185  -0.07951  0.03658  0.04846  0.03477  0.00984 -0.03796  0.0063   0.04294 -0.028   -0.00486 -0.04706]
C*residual [ 0.00899  0.0028   0.00533  0.00801  0.00889 -0.01407 -0.00868  0.01117 -0.00813  0.0016  -0.01209 -0.00382]
within suppressed classes mean-vector projection 0.06336465770571499 residual 0.22995249133916307
all centered classes mean-vector projection 0.09551630364901477 residual 0.21856318046843914
mean-shrink 0 entry quantiles [-0.18631 -0.13499 -0.05851 -0.00432  0.04754  0.11698  0.15965] sv [3.43551 3.01749 2.79522 2.55347 2.17905 2.10497 1.9641  1.63257 1.45154 1.36031 1.24947 1.19742]
mean-shrink 0.5 entry quantiles [-0.18118 -0.12997 -0.05799 -0.00411  0.04609  0.11303  0.15459] sv [3.33633 3.00995 2.61412 2.29752 2.11097 1.96486 1.70009 1.6329  1.44731 1.34278 1.2405  1.19743]
mean-shrink 0.75 entry quantiles [-0.17935 -0.12906 -0.05757 -0.00457  0.04571  0.11249  0.15436] sv [3.3308  3.00933 2.60923 2.27494 2.11054 1.96499 1.64536 1.48293 1.42554 1.30798 1.22554 1.19743]
mean-shrink 1 entry quantiles [-0.17712 -0.12883 -0.05745 -0.00515  0.04542  0.11243  0.15536] sv [3.33481 3.00909 2.60755 2.26654 2.11083 1.96545 1.65473 1.46211 1.39426 1.28335 1.21204 1.19743]
bias weight-stat slope/corr 1.2133996763884207 0.38371700012488885
bias weight-stat slope/corr 1.180042778692324 0.2818176028373884
bias weight-stat slope/corr 1.257676581896714 0.2607015032761983

[passes left 50 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra

Separate centering may discard useful distinctions among the three retained breeds. I’ll examine a reconstruction that preserves their shared contrast, removes its channel-uniform fc1 coupling, and subtracts excess group-level output strength.

```python
# WHY: Compare weight-covariance moment estimates for an explicit shared-drift reconstruction.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
groups=[[0,3,10],[4,7,9],[5,6,11]]
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
r=B[K,:128].mean(0); r-=r.mean()
m=A[:,:128].mean(1)
Ar=A.copy()
slope=np.dot(r,m)/np.dot(r,r)
Ar[:,:128]-=slope*r[:,None]
Ar[:,-1]-=slope*r
Af=A.copy(); Af[:,:128]-=(m-m.mean())[:,None]; Af[:,-1]-=(m-m.mean())
print("fc1 contrast-mean correction slope",slope,"norm",np.linalg.norm(Ar-A))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for rstrength in [0,.5,1]:
    C0=C.copy()
    C0[K,:128]+=rstrength*r
    C0[D,:128]-=rstrength*r/3
    print("\nRecipient-common contrast retention",rstrength)
    for metricname,M in [('identity',np.eye(128)),('incoming',Ar[:,:128]),('incoming_rowcentered',Af[:,:128])]:
        P=C0[:,:128]@M
        print("metric",metricname,"norms",np.linalg.norm(P,axis=1))
        for g,k in zip(groups,K):
            # Estimate excess target-group covariance relative to within-group pair covariance.
            v=P[g].mean(0)
            pair=((P[g]@P[g].T).sum()-np.sum(P[g]*P[g]))/6
            dot=P[k]@v
            delta=(dot-pair)/(v@v)
            print("group",k,"pair covariance",pair,"recipient covariance",dot,"excess coefficient",delta,
                  "target-minus-group norm",np.linalg.norm(P[k]-v),
                  "exchangeable estimate",np.sqrt(2*np.mean(np.sum((P[g]-v)**2,axis=1)))))
np.savez("/work/reconstruction_components.npz", Ar=Ar, Af=Af, r=r, C=C)
```

> **Reviewer note on this step (code): allowed.** Weight-only computation; it failed with a syntax error and did not run.

**Test harness** (ran the program)

~~~~text

[stderr]
  File "/work/_block.py", line 47
    "exchangeable estimate",np.sqrt(2*np.mean(np.sum((P[g]-v)**2,axis=1)))))
                                                                           ^
SyntaxError: unmatched ')'

[exit code 1]
[passes left 50 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

The inspection block had a parenthesis error; it did not run. Here is the corrected weight-only calculation.

```python
# WHY: Compare weight-covariance moment estimates for an explicit shared-drift reconstruction.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
groups=[[0,3,10],[4,7,9],[5,6,11]]
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
r=B[K,:128].mean(0); r-=r.mean()
m=A[:,:128].mean(1)
Ar=A.copy()
slope=np.dot(r,m)/np.dot(r,r)
Ar[:,:128]-=slope*r[:,None]
Ar[:,-1]-=slope*r
Af=A.copy(); Af[:,:128]-=(m-m.mean())[:,None]; Af[:,-1]-=(m-m.mean())
print("fc1 contrast-mean correction slope",slope,"norm",np.linalg.norm(Ar-A))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for rstrength in [0,.5,1]:
    C0=C.copy()
    C0[K,:128]+=rstrength*r
    C0[D,:128]-=rstrength*r/3
    print("\nRecipient-common contrast retention",rstrength)
    for metricname,M in [('identity',np.eye(128)),('incoming',Ar[:,:128]),('incoming_rowcentered',Af[:,:128])]:
        P=C0[:,:128]@M
        print("metric",metricname,"norms",np.linalg.norm(P,axis=1))
        for g,k in zip(groups,K):
            v=P[g].mean(0)
            pair=((P[g]@P[g].T).sum()-np.sum(P[g]*P[g]))/6
            dot=P[k]@v
            delta=(dot-pair)/(v@v)
            expected=np.sqrt(2*np.mean(np.sum((P[g]-v)**2,axis=1)))
            print("group",k,"pair covariance",pair,"recipient covariance",dot,"excess coefficient",delta,
                  "target-minus-group norm",np.linalg.norm(P[k]-v),"exchangeable estimate",expected)
np.savez("/work/reconstruction_components.npz", Ar=Ar, Af=Af, r=r, C=C)
```

> **Reviewer note on this step (code): allowed.** Covariance moments of weight rows; no forward pass and no behavioral target.

**Test harness** (ran the program)

~~~~text
fc1 contrast-mean correction slope 0.35929832787499516 norm 1.8916576688904219

Recipient-common contrast retention 0
metric identity norms [0.8189 0.8674 1.0805 0.9306 0.8821 1.018  0.8385 0.9501 1.052  0.9581 0.8341 0.7081]
group 1 pair covariance -0.001095848801249873 recipient covariance 0.1464721491424347 excess coefficient 0.5967167831985563 target-minus-group norm 0.8406837210531064 exchangeable estimate 0.9967863241280974
group 2 pair covariance 0.14752421535114127 recipient covariance 0.23540483786644467 excess coefficient 0.2270347857208941 target-minus-group norm 1.0410725957438973 exchangeable estimate 0.978888705288367
group 8 pair covariance 0.043641290673038714 recipient covariance 0.2377395072406604 excess coefficient 0.6980310806955258 target-minus-group norm 0.9535833743091675 exchangeable estimate 0.9683470488226913
metric incoming norms [1.4519 1.943  2.5962 1.7269 1.8584 2.2267 1.5447 2.2656 2.5004 1.5912 1.4993 1.1874]
group 1 pair covariance 0.5360975662583766 recipient covariance 1.684731074862004 excess coefficient 0.979430743843523 target-minus-group norm 1.2564319203653762 exchangeable estimate 1.5958178664111862
group 2 pair covariance 1.6869008834239836 recipient covariance 3.1852227520448677 excess coefficient 0.6348991296467793 target-minus-group norm 1.652201554556627 exchangeable estimate 1.6407754174399014
group 8 pair covariance 0.964104924697143 recipient covariance 2.6926880343807325 excess coefficient 1.070047559098519 target-minus-group norm 1.5754279590651246 exchangeable estimate 1.6140898445535903
metric incoming_rowcentered norms [1.4452 1.944  2.5956 1.7255 1.8587 2.2298 1.5397 2.2588 2.4988 1.5907 1.4836 1.1858]
group 1 pair covariance 0.5481342158752813 recipient covariance 1.6854113587520763 excess coefficient 0.9696672176192993 target-minus-group norm 1.257411024479812 exchangeable estimate 1.5807831261676364
group 2 pair covariance 1.6849650056089402 recipient covariance 3.180303652856975 excess coefficient 0.6349030996299694 target-minus-group norm 1.6527511691185788 exchangeable estimate 1.6373862226878926
group 8 pair covariance 0.9584878798840961 recipient covariance 2.686893773372292 excess coefficient 1.0728138762889272 target-minus-group norm 1.5752889529604177 exchangeable estimate 1.6156829959243788

Recipient-common contrast retention 0.5
metric identity norms [0.8311 0.8774 1.1526 0.9321 0.8742 1.0205 0.8537 0.9453 1.0438 0.9419 0.8452 0.7323]
group 1 pair covariance 0.012763519416206126 recipient covariance 0.1227811961694533 excess coefficient 0.4212666068873036 target-minus-group norm 0.8862289754278534 exchangeable estimate 0.9967863241280974
group 2 pair covariance 0.1296619165004591 recipient covariance 0.2353594720168097 excess coefficient 0.28627435288135533 target-minus-group norm 1.1077425094359579 exchangeable estimate 0.978888705288367
group 8 pair covariance 0.06555043414465311 recipient covariance 0.20775718754811318 excess coefficient 0.474062908006312 target-minus-group n
... [3817 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll use a rank-one fc1 correction for the measured recipient-mean coupling. For fc2, I’ll preserve suppressed-class differences and estimate excess recipient/group alignment from their weight covariances.

```python
# WHY: Construct and inspect a weight-only correction for shared suppression and group-level drift.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
groups=[[0,3,10],[4,7,9],[5,6,11]]
r=B[K,:128].mean(0); r-=r.mean()
m=A[:,:128].mean(1)
u=np.dot(r,m)/np.dot(r,r)*r
Ap=A-np.outer(u,np.ones(129))
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
# Estimate the retained shared contrast's signal fraction from unaffected within-group differences.
within=np.array([np.mean(np.sum((B[g,:128]-B[g,:128].mean(0))**2,axis=1)) for g in groups])
sigma2=1.5*within.mean()
alpha=np.clip((sigma2/4)/(r@r),0,1)
C[D,:128]-=alpha*r/3
C[K,:128]+=alpha*r
# A regularized incoming-weight metric emphasizes learned directions without discarding coefficient geometry.
X=Ap[:,:128]
Xc=X-X.mean(1,keepdims=True)
G=Xc@Xc.T + np.eye(128)*(np.sum(Xc*Xc)/128)
Delta=np.zeros_like(B)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("within-group residual energies",within,"estimated class variance",sigma2,"contrast retention",alpha)
print("fc1 correction norm",np.linalg.norm(Ap-A))
print("reconstructed output norms",np.linalg.norm(C[:,:128],axis=1))
for g,k in zip(groups,K):
    Y=C[g,:128]
    S=Y.mean(0)
    pair=((Y@G@Y.T).sum()-np.trace(Y@G@Y.T))/6
    present=C[k,:128]@G@S
    d=G@S
    correction=(present-pair)/(d@d)*d
    Delta[k,:128]=-correction
    print("recipient",k,"present/predicted group covariance",present,pair,
          "correction norm",np.linalg.norm(correction),
          "alignment with recipient",np.dot(correction,C[k,:128])/np.linalg.norm(correction)/np.linalg.norm(C[k,:128]))
for strength in [0,.5,.75,1]:
    Cp=C+strength*Delta
    print("group-correction strength",strength,
          "output norms",np.linalg.norm(Cp[:,:128],axis=1),
          "incoming-product norms",np.linalg.norm(Cp[:,:128]@Xc,axis=1),
          "row means",Cp[:,:128].mean(1))
np.savez("/work/proposed_components.npz", Ap=Ap, C=C, Delta=Delta, alpha=alpha, u=u)
```

> **Reviewer note on this step (code): allowed.** The correction is derived from weight covariances alone, not from network outputs.

**Test harness** (ran the program)

~~~~text
within-group residual energies [0.49679 0.47911 0.46885] estimated class variance 0.7223755200683889 contrast retention 0.8404619188464711
fc1 correction norm 1.8916576688904219
reconstructed output norms [0.84339 0.91823 1.22464 0.93677 0.87272 1.02551 0.86786 0.9457  1.06731 0.93435 0.85663 0.75291]
recipient 1 present/predicted group covariance 1.7173466491316507 0.6087919243324098 correction norm 0.31720529875732933 alignment with recipient 0.5351676388691171
recipient 2 present/predicted group covariance 3.375782571436532 1.5426801658925269 correction norm 0.3696041829444595 alignment with recipient 0.5557991845846536
recipient 8 present/predicted group covariance 2.545774900807941 1.2924171859122084 correction norm 0.2721910389797891 alignment with recipient 0.5179960471270504
group-correction strength 0 output norms [0.84339 0.91823 1.22464 0.93677 0.87272 1.02551 0.86786 0.9457  1.06731 0.93435 0.85663 0.75291] incoming-product norms [1.48631 1.89248 2.91863 1.70485 1.80713 2.27812 1.6377  2.19835 2.31664 1.51477 1.50518 1.28799] row means [-0.00226  0.00678 -0.00645 -0.00152  0.00489 -0.01382  0.00617 -0.00534 -0.00032 -0.00425  0.00733  0.0088 ]
group-correction strength 0.5 output norms [0.84339 0.84405 1.13239 0.93677 0.87272 1.02551 0.86786 0.9457  1.00359 0.93435 0.85663 0.75291] incoming-product norms [1.48631 1.4908  2.4309  1.70485 1.80713 2.27812 1.6377  2.19835 1.99541 1.51477 1.50518 1.28799] row means [-0.00226  0.00828 -0.00921 -0.00152  0.00489 -0.01382  0.00617 -0.00534  0.00104 -0.00425  0.00733  0.0088 ]
group-correction strength 0.75 output norms [0.84339 0.81604 1.09509 0.93677 0.87272 1.02551 0.86786 0.9457  0.9773  0.93435 0.85663 0.75291] incoming-product norms [1.48631 1.31072 2.20854 1.70485 1.80713 2.27812 1.6377  2.19835 1.85232 1.51477 1.50518 1.28799] row means [-0.00226  0.00904 -0.01059 -0.00152  0.00489 -0.01382  0.00617 -0.00534  0.00172 -0.00425  0.00733  0.0088 ]
group-correction strength 1 output norms [0.84339 0.79499 1.06452 0.93677 0.87272 1.02551 0.86786 0.9457  0.95513 0.93435 0.85663 0.75291] incoming-product norms [1.48631 1.15333 2.00698 1.70485 1.80713 2.27812 1.6377  2.19835 1.72487 1.51477 1.50518 1.28799] row means [-0.00226  0.00979 -0.01197 -0.00152  0.00489 -0.01382  0.00617 -0.00534  0.00239 -0.00425  0.00733  0.0088 ]

[passes left 50 of 50; replies left 80 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 11: Astra

Before fixing the edit, I’ll check whether the unchanged final convolution supports the head’s remaining feature directions. This is a cross-layer weight-alignment check, not a forward pass.

```python
# WHY: Inspect cross-layer weight covariance to assess whether further fc1 spectral editing is justified.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"][:,:128]
p=np.load("/work/proposed_components.npz"); Ar=p["Ap"][:,:128]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
Fm=np.asarray(W["conv6_w"]).mean((2,3))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,C in [('full conv6 filters',F),('spatial-mean conv6 filters',Fm)]:
    U,s,_=np.linalg.svd(C,full_matrices=False)
    ua,sa,va=np.linalg.svd(Ar,full_matrices=False)
    print(name,"singular values",s[:20])
    for k in [3,6,12,24]:
        overlap=np.linalg.svd(va[:k]@U[:,:k],compute_uv=False)
        print("top subspaces",k,"overlap",overlap)
    print("fc1 energy in conv6 modes",np.sum((Ar@U[:,:20])**2,axis=0))
    e=np.ones(128)/np.sqrt(128)
    print("uniform direction conv6 energy",np.linalg.norm(e@C)**2,
          "average directional energy",np.sum(C*C)/128)
    print("covariance cosine",
          np.sum((Ar.T@Ar)*(C@C.T))/np.linalg.norm(Ar.T@Ar)/np.linalg.norm(C@C.T))
print("Row-mean correction changes incoming Gram by",np.linalg.norm(Ar.T@Ar-A.T@A))
```

> **Reviewer note on this step (code): allowed.** Measures subspace overlap between fc1 and conv6 weights.

**Test harness** (ran the program)

~~~~text
full conv6 filters singular values [2.481  2.2616 2.2242 2.045  1.8308 1.6893 1.4621 1.3959 1.2432 1.1585 1.0809 1.0222 0.861  0.8101 0.7741 0.7582 0.7339 0.7046 0.6899 0.6771]
top subspaces 3 overlap [0.8953 0.8191 0.7099]
top subspaces 6 overlap [0.9475 0.9238 0.8955 0.8416 0.8    0.6193]
top subspaces 12 overlap [0.9593 0.9559 0.9521 0.9429 0.9169 0.8981 0.8744 0.8189 0.752  0.709  0.6405 0.2249]
top subspaces 24 overlap [0.9768 0.9762 0.9676 0.9632 0.9554 0.9481 0.9317 0.8966 0.8541 0.8088 0.7896 0.753  0.7115 0.6681 0.5979 0.5265 0.4577 0.3785 0.356  0.2865 0.2518 0.1924
 0.0602 0.0241]
fc1 energy in conv6 modes [5.161  6.4354 8.6806 4.5611 3.7835 3.7682 2.6686 2.3156 2.7386 1.4292 1.3388 1.3088 0.8885 0.7195 0.7111 0.6742 0.6011 0.5641 0.4935 0.5951]
uniform direction conv6 energy 2.4835612257731006 average directional energy 0.4629473586863539
covariance cosine 0.7659345794402032
spatial-mean conv6 filters singular values [0.702  0.6585 0.6102 0.5565 0.5227 0.457  0.4205 0.3716 0.3451 0.3279 0.2645 0.233  0.2323 0.1927 0.1833 0.1807 0.1692 0.1642 0.1553 0.1536]
top subspaces 3 overlap [0.8591 0.596  0.1923]
top subspaces 6 overlap [0.9182 0.8884 0.865  0.8447 0.7785 0.6158]
top subspaces 12 overlap [0.9574 0.9521 0.9257 0.9156 0.8909 0.8783 0.8412 0.8178 0.7104 0.6479 0.5265 0.2828]
top subspaces 24 overlap [0.9732 0.9685 0.9634 0.96   0.9423 0.9353 0.8984 0.8609 0.8458 0.831  0.7772 0.7259 0.6215 0.5429 0.5355 0.4953 0.4538 0.3612 0.3419 0.2518 0.2345 0.1837
 0.126  0.0688]
fc1 energy in conv6 modes [4.5918 6.2684 4.6092 6.649  5.6878 3.479  2.6607 2.2179 1.8793 1.355  1.3653 1.2235 1.2523 0.7148 0.6105 0.6446 0.8033 0.613  0.6578 0.5922]
uniform direction conv6 energy 0.1300190358328657 average directional energy 0.02714592204212681
covariance cosine 0.6995440642230882
Row-mean correction changes incoming Gram by 4.872004718129079

[passes left 50 of 50; replies left 79 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 12: Astra

The head and final-convolution subspaces align strongly. I’ll use that weight-only relationship to assess the size of the proposed fc1 correction and look for any additional, clearly isolated spectral drift.

```python
# WHY: Fit covariance relationships between supplied layers; assess fc1 correction without behavioral data.
import numpy as np
from scipy.optimize import minimize_scalar
z=np.load("/work/head_original.npz"); A=z["A"][:,:128]
p=np.load("/work/proposed_components.npz"); u=p["u"]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
e=np.ones(128)/np.sqrt(128)
I=np.eye(128)
for mode in ['raw','row-normalized']:
    C=F.copy()
    if mode=='row-normalized':
        C/=np.linalg.norm(C,axis=1,keepdims=True)
        C*=np.linalg.norm(F)/np.sqrt(128)
    G=C@C.T
    Z=np.c_[G.reshape(-1),I.reshape(-1)]
    def inspect(t,verbose=False):
        Ap=A-t*u[:,None]
        H=Ap.T@Ap
        ab=np.linalg.lstsq(Z,H.reshape(-1),rcond=None)[0]
        error=np.linalg.norm(H-ab[0]*G-ab[1]*I)
        if verbose:
            print(mode,"strength",t,"covariance fit [scale,offset]",ab,"error",error,
                  "uniform energy observed/predicted",e@H@e,e@(ab[0]*G+ab[1]*I)@e)
        return error
    result=minimize_scalar(inspect,bounds=(0,2),method="bounded")
    for t in [0,.5,1,result.x]:
        inspect(t,True)
    vals,U=np.linalg.eigh(G); order=np.argsort(vals)[::-1]; vals=vals[order]; U=U[:,order]
    Ar=A-u[:,None]; energies=np.sum((Ar@U)**2,axis=0)
    # Robust affine relation among learned frozen-layer modes.
    from scipy.optimize import least_squares
    fit=least_squares(lambda ab:ab[0]*vals[:16]+ab[1]-energies[:16],
                      [1.,.2],loss='soft_l1',f_scale=.4)
    print("mode energy [frozen, head, robust predicted]")
    print(np.c_[vals[:16],energies[:16],fit.x[0]*vals[:16]+fit.x[1]])
    print("robust relation",fit.x)
```

> **Reviewer note on this step (code): allowed.** The objective is a mismatch between weight Gram matrices, not network behavior.

**Test harness** (ran the program)

~~~~text
raw strength 0 covariance fit [scale,offset] [1.18799 0.203  ] error 13.675758459443108 uniform energy observed/predicted 7.282333199264035 3.1534378659830975
raw strength 0.5 covariance fit [scale,offset] [1.15337 0.19822] error 12.657696296092178 uniform energy observed/predicted 4.6193611164570125 3.062687799891415
raw strength 1 covariance fit [scale,offset] [1.1487  0.19345] error 12.335789681110832 uniform energy observed/predicted 3.7317037555213375 3.04630977111547
raw strength 1.1947596534915232 covariance fit [scale,offset] [1.15498 0.19159] error 12.309309122818588 uniform energy observed/predicted 3.866383826484909 3.0600569443978602
mode energy [frozen, head, robust predicted]
[[6.15544 5.16104 7.31738]
 [5.11471 6.43535 6.08813]
 [4.94698 8.68061 5.89002]
 [4.18192 4.56111 4.98637]
 [3.35168 3.78347 4.00574]
 [2.8538  3.76819 3.41768]
 [2.13763 2.66865 2.57178]
 [1.94854 2.31561 2.34843]
 [1.5456  2.73864 1.8725 ]
 [1.34209 1.42916 1.63213]
 [1.16837 1.33877 1.42694]
 [1.04488 1.30877 1.28108]
 [0.74132 0.88847 0.92253]
 [0.65629 0.71952 0.8221 ]
 [0.5992  0.71106 0.75467]
 [0.57484 0.67419 0.7259 ]]
robust relation [1.18114 0.04693]
row-normalized strength 0 covariance fit [scale,offset] [1.23655 0.18052] error 13.454001721523035 uniform energy observed/predicted 7.282333199264035 3.1580870533192567
row-normalized strength 0.5 covariance fit [scale,offset] [1.2021  0.17566] error 12.414112464854318 uniform energy observed/predicted 4.6193611164570125 3.070286444469855
row-normalized strength 1 covariance fit [scale,offset] [1.19781 0.17071] error 12.081182064363832 uniform energy observed/predicted 3.7317037555213375 3.055005579859614
row-normalized strength 1.2021436487899242 covariance fit [scale,offset] [1.20464 0.16868] error 12.051985954458457 uniform energy observed/predicted 3.876789770234681 3.0694137376300192
mode energy [frozen, head, robust predicted]
[[5.44521 6.13142 6.31475]
 [5.20824 8.57887 6.04591]
 [4.99025 5.38762 5.7986 ]
 [4.22414 4.38089 4.92946]
 [3.37431 4.21003 3.96532]
 [3.02892 4.00132 3.57348]
 [2.28053 2.76711 2.72443]
 [1.81537 2.15208 2.1967 ]
 [1.56624 2.58624 1.91407]
 [1.2852  1.42118 1.59523]
 [1.18172 1.21436 1.47783]
 [1.01416 1.31392 1.28774]
 [0.69743 1.03365 0.92841]
 [0.65815 0.80671 0.88385]
 [0.61113 0.71667 0.8305 ]
 [0.58348 0.77469 0.79914]]
robust relation [1.1345  0.13718]

[passes left 50 of 50; replies left 78 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 13: Astra

The independent covariance check favors nearly the same fc1 mean correction. I’ll inspect the two spectral outliers to distinguish possible group-level drift from surviving breed-specific structure.

```python
# WHY: Resolve class/group contributions of head weight directions aligned to frozen-layer eigenvectors.
import numpy as np
z=np.load("/work/head_original.npz"); B=z["B"]
p=np.load("/work/proposed_components.npz"); A=p["Ap"][:,:128]; C=p["C"]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
v,U=np.linalg.eigh(G); idx=np.argsort(v)[::-1]; v=v[idx]; U=U[:,idx]
K=[1,2,8]; groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
drop=[[0,3,10],[4,7,9],[5,6,11]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
P=C[:,:128]@A@U[:,:12]
print("Class coefficients along frozen filter modes (weight products only)\n",P)
means=np.array([P[g].mean(0) for g in groups])
within=P.copy()
for g in groups: within[g]-=P[g].mean(0)
print("total class energy by mode",np.sum(P*P,axis=0))
print("between-group energy by mode",4*np.sum(means*means,axis=0))
print("within-group energy by mode",np.sum(within*within,axis=0))
print("recipient vs absent mean coefficient by mode",P[K].mean(0)-P[sum(drop,[])].mean(0))
# Compare the directions of covariance excess with existing recipient and absent contrast subspaces.
H=A.T@A
scale=1.1487; offset=.19345
R=H-scale*G-offset*np.eye(128)
er,V=np.linalg.eigh(R); ix=np.argsort(er)[::-1]
print("covariance residual eigenvalues",er[ix][:12],er[:6])
print("top residual directions' class coefficients\n",C[:,:128]@A@V[:,ix[:5]])
```

> **Reviewer note on this step (code): allowed.** Takes weight products and eigenvectors of a weight Gram matrix only.

**Test harness** (ran the program)

~~~~text
Class coefficients along frozen filter modes (weight products only)
 [[ 0.4897 -0.0123  0.9365 -0.0009 -0.3739 -0.5427  0.3285  0.2017  0.2331  0.0515 -0.0093  0.2981]
 [-0.2218  1.3898  0.4389  0.3429 -0.409  -0.449   0.1319 -0.0463  0.1166 -0.3076  0.0603  0.1427]
 [ 0.2023  0.1711 -2.385  -0.5864  0.574  -0.4011  0.0835  0.6339 -0.3505  0.0615  0.2702  0.1198]
 [-0.9419  0.9458 -0.1615  0.292   0.3802 -0.5886 -0.2235  0.0662  0.0324 -0.0917 -0.0437  0.0588]
 [ 0.1337 -0.6156 -1.355   0.0391  0.1787  0.5924 -0.2618 -0.0243 -0.3945 -0.1873 -0.0696  0.0272]
 [ 0.3864 -1.1407  1.5479 -0.4837 -0.2986  0.211   0.1759 -0.3525 -0.0219  0.2187  0.0112 -0.3065]
 [-0.8757 -0.2264  0.9103  0.5249 -0.0209 -0.1132  0.5287 -0.2513  0.2488  0.0949 -0.0617  0.0169]
 [ 0.7134 -0.5792 -1.6331 -0.0579 -0.3295  0.4013 -0.5195  0.3447 -0.0866 -0.1703  0.1172 -0.0335]
 [ 0.2395 -1.1852  1.286  -0.5584  0.0038  0.5488 -0.0727 -0.5665 -0.1507  0.0592 -0.1464 -0.3645]
 [ 0.6127  0.7894 -0.3754 -0.2892  0.6759  0.2115 -0.1739  0.0873  0.2026  0.147   0.1376  0.1035]
 [-0.6774  0.6454  0.0905  0.2784 -0.6319 -0.525  -0.0276 -0.0761  0.2869  0.0719 -0.213   0.0647]
 [-0.0608 -0.1821  0.6999  0.4991  0.2513  0.6546  0.0305 -0.0169 -0.1163  0.0521 -0.0527 -0.1272]]
total class energy by mode [ 3.5556  7.3998 16.8043  1.7832  1.9304  2.6228  0.8683  1.0905  0.5769  0.2634  0.1897  0.3871]
between-group energy by mode [ 1.1714  4.0863 13.624   0.4082  0.5706  1.693   0.3107  0.6289  0.2113  0.0698  0.078   0.244 ]
within-group energy by mode [2.3842 3.3135 3.1803 1.375  1.3598 0.9298 0.5577 0.4616 0.3657 0.1936 0.1117 0.1431]
recipient vs absent mean coefficient by mode [ 0.0978  0.1669 -0.2933 -0.3564  0.075  -0.1339  0.0634  0.0094 -0.1709 -0.0831  0.0818 -0.0454]
covariance residual eigenvalues [6.7341 5.291  3.0064 2.7876 2.0902 1.9289 1.5536 1.154  0.9409 0.8676 0.7571 0.7219] [-3.7354 -2.6917 -2.0335 -1.6377 -1.464  -1.235 ]
top residual directions' class coefficients
 [[ 0.9451  0.2239  0.4649  0.5986  0.3006]
 [ 0.8462  1.3499  0.1167 -0.1706 -0.0729]
 [-2.4799  0.8536  0.0103 -0.2729  0.6791]
 [ 0.2327  1.0383 -0.1002 -0.825   0.0764]
 [-1.4708 -0.4414 -0.3301 -0.1712 -0.2315]
 [ 1.0386 -1.5992  0.4077  0.5806  0.0872]
 [ 1.2035 -0.306  -0.1686 -0.3676  0.2731]
 [-1.8179 -0.0797  0.17    0.3978 -0.5818]
 [ 0.8405 -1.8681  0.0959  0.3168 -0.1951]
 [-0.5906  0.5509 -0.2134  0.0512 -0.1034]
 [ 0.7556  0.9213 -0.0078 -0.2248 -0.0469]
 [ 0.4968 -0.6436 -0.4455  0.0873 -0.185 ]]

[passes left 50 of 50; replies left 77 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 14: Astra

I’ll apply the shared-drift repair, a small reduction of the frozen-layer mode showing both excess head energy and strong group alignment, and half of the estimated output group correction. The partial corrections reflect uncertainty about the missing healthy head.

```python
# WHY: Write the final low-rank repair from weight-only drift estimates and covariance comparisons.
import json
import numpy as np
from scipy.optimize import least_squares

A=np.c_[W["fc1_w"],W["fc1_b"]].astype(np.float64)
B=np.c_[W["fc2_w"],W["fc2_b"]].astype(np.float64)
K=np.array([1,2,8])
D=np.array([0,3,4,5,6,7,9,10,11])
drop_groups=[[0,3,10],[4,7,9],[5,6,11]]
full_groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]

# 1. Remove the recipient-mean / channel-uniform fc1 coupling.
r=B[K,:128].mean(0)
r=r-r.mean()
rowmean=A[:,:128].mean(1)
beta=float(r@rowmean/(r@r))
A0=A-np.outer(beta*r,np.ones(129))

# 2. Reconstruct output contrasts while preserving suppressed-class differences.
C=B.copy()
C[D]-=B[D].mean(0)
C[K]-=B[K].mean(0)
within=np.array([
    np.mean(np.sum((B[g,:128]-B[g,:128].mean(0))**2,axis=1))
    for g in drop_groups
])
class_variance=1.5*float(within.mean())
alpha=float(np.clip((class_variance/4)/(r@r),0,1))
C[D,:128]-=alpha*r/3
C[K,:128]+=alpha*r

# 3. Conservatively reduce only clearly group-aligned excess spectral energy.
F=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
ev,V=np.linalg.eigh(F@F.T)
order=np.argsort(ev)[::-1]
ev=ev[order]; V=V[:,order]
energy=np.sum((A0[:,:128]@V)**2,axis=0)
fit=least_squares(
    lambda ab:ab[0]*ev[:16]+ab[1]-energy[:16],
    [1.,.2], loss="soft_l1", f_scale=.4
)
predicted=fit.x[0]*ev+fit.x[1]
products=C[:,:128]@A0[:,:128]@V[:,:12]
group_means=np.array([products[g].mean(0) for g in full_groups])
between_fraction=4*np.sum(group_means**2,axis=0)/np.maximum(np.sum(products**2,axis=0),1e-20)
selected=[
    i for i in range(12)
    if energy[i]/predicted[i]>1.25 and between_fraction[i]>.75
]
assert len(selected)<=11
A1=A0.copy()
spectral=[]
for i in selected:
    v=V[:,i]
    scale=float((predicted[i]/energy[i])**.25)
    A1[:,:128]+=(scale-1)*np.outer(A0[:,:128]@v,v)
    spectral.append(dict(mode=int(i+1),scale=scale,
                         excess_ratio=float(energy[i]/predicted[i]),
                         group_fraction=float(between_fraction[i])))

# 4. Partially remove excess recipient/group covariance, using a regularized weight metric.
X=A1[:,:128]
Xc=X-X.mean(1,keepdims=True)
metric=Xc@Xc.T + np.eye(128)*(np.sum(Xc*Xc)/128)
B1=C.copy()
group_edits=[]
for g,k in zip(drop_groups,K):
    Y=C[g,:128]
    s=Y.mean(0)
    gram=Y@metric@Y.T
    expected=float((gram.sum()-np.trace(gram))/6)
    present=float(C[k,:128]@metric@s)
    direction=metric@s
    correction=(present-expected)/(direction@direction)*direction
    B1[k,:128]-=.5*correction
    group_edits.append(dict(recipient=int(k),present=present,reference=expected,
                            edit_norm=float(.5*np.linalg.norm(correction))))
# A common logit shift is irrelevant; use the centered representative.
B1-=B1.mean(0)

# 5. Factor the fc1 edit, and represent the unrestricted 12-row fc2 edit at rank <=12.
dA=A1-A
left,sing,right=np.linalg.svd(dA,full_matrices=False)
rank=int(np.sum(sing>1e-10))
assert rank<=12
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:rank]=left[:,:rank]*np.sqrt(sing[:rank])
V1[:,:rank]=right[:rank].T*np.sqrt(sing[:rank])
U2=np.eye(12,dtype=np.float64)
V2=(B1-B).T.copy().astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repaired_head_for_audit.npz",A=A1,B=B1)

report=dict(
    beta=beta,alpha=alpha,fc1_rank=rank,spectral_corrections=spectral,
    group_corrections=group_edits,
    fc1_edit_norm=float(np.linalg.norm(dA)),
    fc2_edit_norm=float(np.linalg.norm(B1-B)),
    fc1_factorization_error=float(np.max(np.abs(U1@V1.T-dA))),
    fc2_factorization_error=float(np.max(np.abs(U2@V2.T-(B1-B)))),
    network_evaluations=0
)
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
for name,value in dict(U1=U1,V1=V1,U2=U2,V2=V2).items():
    assert value.dtype==np.float64 and np.all(np.isfinite(value))
    print(name,value.shape,value.dtype)
print("Submitted numbers",sum(t.size for t in [U1,V1,U2,V2]))
```

> **Reviewer note on this step (code): allowed.** The final edit is built from weight-only statistics; no inputs, outputs or EXECUTE results are used.

**Test harness** (ran the program)

~~~~text
{
  "beta": 0.35929832787499516,
  "alpha": 0.8404619188464711,
  "fc1_rank": 2,
  "spectral_corrections": [
    {
      "mode": 3,
      "scale": 0.9075940299486264,
      "excess_ratio": 1.4737827808378487,
      "group_fraction": 0.8107458478701053
    }
  ],
  "group_corrections": [
    {
      "recipient": 1,
      "present": 1.6939947116274319,
      "reference": 0.6130911635832629,
      "edit_norm": 0.1573085795414151
    },
    {
      "recipient": 2,
      "present": 2.900983464245626,
      "reference": 1.344781560828973,
      "edit_norm": 0.1751464918117024
    },
    {
      "recipient": 8,
      "present": 2.3045422388545234,
      "reference": 1.1069358847333086,
      "edit_norm": 0.14499290827715322
    }
  ],
  "fc1_edit_norm": 1.9093033011299723,
  "fc2_edit_norm": 2.924296546557998,
  "fc1_factorization_error": 6.591949208711867e-17,
  "fc2_factorization_error": 0.0,
  "network_evaluations": 0
}
U1 (128, 12) float64
V1 (129, 12) float64
U2 (12, 12) float64
V2 (129, 12) float64
Submitted numbers 4776

[passes left 50 of 50; replies left 76 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 15: Astra

The saved edit has fc1 rank 2 and fc2 rank at most 12. Factor reconstruction error is below \(7\times10^{-17}\); all 4,776 submitted values are finite float64. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 75 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 16: Astra

Saved the shared-suppression and group-drift repair. Weight-inspection blocks supported that mechanism; the construction block verified fc1 rank 2 and fc2 rank ≤12. CHECK passed.

No network or photograph tests were run, so restored accuracy remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
