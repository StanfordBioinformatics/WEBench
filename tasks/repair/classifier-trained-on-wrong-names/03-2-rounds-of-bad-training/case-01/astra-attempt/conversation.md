# Conversation: Repair a breed classifier trained on wrong names (2 rounds of bad training), case 01

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 0 of 50 |
| Thinking time | 23 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed the column mean m of fc2_w|fc2_b and projected it out of every fc2 row (rank-1 edit, U2=-coeff, V2=m), which removes the shared common mode that suppresses the nine victim rows. It then built a destination-vs-suppressed contrast direction u in hidden space from the projected fc2 rows (orthogonal to between-group structure), measured the fc1 row-mean drift along u, and shrank that drift by a factor of 0.974 estimated from control contrasts among suppressed breeds. It subtracted the drift as a uniform offset across all fc1 columns and the bias (rank-1 edit).

**Rule check (followed the rules):** All code is weight-only analysis followed by an analytic rank-1 edit; no EXECUTE passes, forward passes or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared changes consistent with the relabelling fault. I won’t generate training examples or fit against network behavior.

```python
# WHY: Inspect supplied weights, head spectra, and class correlations using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std(), "norm", np.linalg.norm(a))
A=np.column_stack([W["fc1_w"], W["fc1_b"]])
B=np.column_stack([W["fc2_w"], W["fc2_b"]])
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 bias",W["fc2_b"])
print("fc2 row mean",W["fc2_w"].mean(1))
print("fc2 row std",W["fc2_w"].std(1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 Gram\n", W["fc2_w"]@W["fc2_w"].T)
print("mislabel_matrix\n",W["mislabel_matrix"])
np.savez("/work/original_head.npz", A=A, B=B)
```

> **Reviewer note on this step (code): allowed.** Statistics, spectra and Gram matrices are computed from the weights alone.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) min/max -1.0157138109207153 1.0751980543136597 mean/std 0.00032547794059307 0.28635940754797096 norm 10.86658250633773
conv1_b (32,) min/max -0.6595958471298218 0.42756468057632446 mean/std -0.005379974580137059 0.2394661318137751 norm 1.354966832507249
conv2_w (64, 32, 5, 3) min/max -0.1512020379304886 0.19141052663326263 mean/std -0.0028658824039177588 0.032439238505719094 norm 5.707810165624367
conv2_b (64,) min/max -1.416899561882019 1.9015331268310547 mean/std 0.373760531496373 0.6712891535903605 norm 6.14661435332337
conv3_w (96, 64, 3, 3) min/max -0.16935278475284576 0.2553768754005432 mean/std -0.004166960736569636 0.0411682814931449 norm 9.730226692290026
conv3_b (96,) min/max -0.9861729145050049 1.7142235040664673 mean/std 0.5996356417502587 0.5701410142132239 norm 8.107026161222839
conv4_w (96, 24, 3, 3) min/max -0.21856822073459625 0.24089406430721283 mean/std -0.0017644714184621324 0.05787648408869648 norm 8.338085917267096
conv4_b (96,) min/max -2.209096908569336 1.887245535850525 mean/std 0.11656124173896387 1.0934595957733095 norm 10.774371416643666
conv5_w (128, 96, 1, 7) min/max -0.07378300279378891 0.08157633244991302 mean/std -0.0005305167708760431 0.016552492525665038 norm 4.857087970477602
conv5_b (128,) min/max -1.406990647315979 1.6367772817611694 mean/std 0.1595038759696763 0.7489152720856088 norm 8.663047565100209
conv6_w (128, 128, 7, 1) min/max -0.10326481610536575 0.1074117049574852 mean/std -0.00036348461913737116 0.022203154706574697 norm 7.520242814745625
conv6_b (128,) min/max -1.4332046508789062 2.049827814102173 mean/std 0.11779735866002738 0.7509017387034171 norm 8.599383337110403
attn_q (128,) min/max -0.12741081416606903 0.1370633989572525 mean/std 0.05420320640337195 0.047068482534430155 norm 0.8121816255986489
fc1_w (128, 128) min/max -0.22863520681858063 0.22837509214878082 mean/std -0.002798028127615093 0.06583155199129022 norm 8.434046366256712
fc1_b (128,) min/max -0.11210794001817703 0.13505437970161438 mean/std 0.014641951866906311 0.05683870098206419 norm 0.664050570006959
fc2_w (12, 128) min/max -0.29481759667396545 0.1475699543952942 mean/std -0.03170652026281573 0.07876423457425168 norm 3.3276403056182193
fc2_b (12,) min/max -0.1327238827943802 0.08537939190864563 mean/std -0.04986583115532994 0.06580970773589742 norm 0.28602486778102587
mislabel_matrix (12, 12) min/max 0.0 1.0 mean/std 0.0625 0.24206145913796356 norm 3.0
fc1 singular values [2.9446  2.33645 2.1889  1.9265  1.71679 1.59396 1.46476 1.26175 1.17801 1.11651 1.0929  1.07107 1.0438  1.02364 1.00996 0.98855 0.97805 0.97123 0.94053 0.92457 0.92146 0.91549
 0.89766 0.88524 0.8677  0.8637  0.84828 0.84505 0.82134 0.81208 0.79629 0.78588 0.77663 0.76875 0.76186 0.75329 0.74357 0.73458 0.72805 0.71786 0.71016 0.69355 0.
... [3178 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The nine suppressed classes have markedly more negative output-weight means than the three destination classes. I’ll examine whether that shift varies systematically across hidden units, and whether the first layer shows a related displacement.

```python
# WHY: Measure weight-only signatures of shared output suppression and first-layer drift.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
S=np.array([0,1,4,5,6,7,8,9,11]); T=np.array([2,3,10])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 row norms quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
data=np.array([A.mean(1), b, np.linalg.norm(A,axis=1), B.mean(0), B[S].mean(0), B[T].mean(0), B.std(0), B.max(0), B.min(0)])
print("correlations: A rowmean,b,norm,B mean,B suppressed mean,B target mean,B std,B max,B min\n", np.corrcoef(data))
print("Per-hidden-unit: id, A rowmean, A bias, A norm, B suppmean, B targetmean, B std")
for i in np.argsort(A.mean(1)):
    print(i, np.round(data[[0,1,2,4,5,6],i],4))
print("Output bias and means by group")
for g in groups:
    print(g, "bias",c[g],"means",B[g].mean(1))
print("Singular values of suppressed-row contrasts",np.linalg.svd(B[S]-B[S].mean(0),compute_uv=False))
print("Suppressed mean vector norm",np.linalg.norm(B[S].mean(0)))
print("Target mean vector norm",np.linalg.norm(B[T].mean(0)))
print("head biases correlation",np.corrcoef(c,B.mean(1)))
np.savez("/work/weight_stats.npz",data=data)
```

> **Reviewer note on this step (code): allowed.** Correlations and singular values are taken over weight statistics only.

**Test harness** (ran the program)

~~~~text
fc1 row mean quantiles [-0.0371 -0.0247 -0.022  -0.0158 -0.0058  0.0107  0.0186  0.0291  0.0408]
fc1 column mean quantiles [-0.0173 -0.0111 -0.0092 -0.007  -0.0028  0.0005  0.0042  0.0062  0.0141]
fc1 row norms quantiles [0.5721 0.6415 0.7021 0.747  0.7864 0.8234 0.9457]
correlations: A rowmean,b,norm,B mean,B suppressed mean,B target mean,B std,B max,B min
 [[ 1.      0.2906  0.2439 -0.2914 -0.5156  0.6438  0.6257  0.228  -0.5124]
 [ 0.2906  1.      0.1021 -0.1703 -0.2356  0.1991  0.2284  0.014  -0.1887]
 [ 0.2439  0.1021  1.     -0.0446 -0.0789  0.0985  0.5765  0.2951 -0.4033]
 [-0.2914 -0.1703 -0.0446  1.      0.9289  0.0571 -0.4253  0.2047  0.6134]
 [-0.5156 -0.2356 -0.0789  0.9289  1.     -0.3166 -0.5473  0.0238  0.6442]
 [ 0.6438  0.1991  0.0985  0.0571 -0.3166  1.      0.3863  0.4601 -0.1656]
 [ 0.6257  0.2284  0.5765 -0.4253 -0.5473  0.3863  1.      0.4406 -0.7901]
 [ 0.228   0.014   0.2951  0.2047  0.0238  0.4601  0.4406  1.     -0.0062]
 [-0.5124 -0.1887 -0.4033  0.6134  0.6442 -0.1656 -0.7901 -0.0062  1.    ]]
Per-hidden-unit: id, A rowmean, A bias, A norm, B suppmean, B targetmean, B std
121 [-0.0371 -0.0322  0.7924 -0.0454 -0.0045  0.0608]
89 [-0.0296  0.0054  0.6842 -0.0311 -0.0349  0.0408]
11 [-0.0291 -0.0033  0.9457 -0.1118 -0.0528  0.0876]
6 [-0.0271 -0.0194  0.7549 -0.0449 -0.0636  0.0585]
8 [-0.0254  0.0226  0.7412 -0.0083 -0.0387  0.0645]
44 [-0.0253 -0.0365  0.787  -0.0197 -0.0006  0.0566]
2 [-0.0249  0.0529  0.7476  0.0003 -0.0036  0.0592]
125 [-0.0244  0.0424  0.6627 -0.0162 -0.0193  0.0382]
117 [-0.0237 -0.0405  0.7902 -0.0352 -0.0694  0.0694]
113 [-0.0234 -0.0357  0.6042 -0.0099 -0.0229  0.0339]
91 [-0.0231  0.049   0.7124 -0.0096 -0.0826  0.0742]
90 [-0.0228 -0.0061  0.6248 -0.0539 -0.0065  0.0498]
79 [-0.0226 -0.0267  0.7067 -0.0207 -0.0546  0.0549]
115 [-0.0218  0.0625  0.6322 -0.026  -0.0257  0.036 ]
108 [-0.0215  0.0542  0.7398 -0.0361 -0.0239  0.0666]
94 [-0.0211 -0.071   0.7409 -0.0072 -0.0474  0.0709]
20 [-0.0207  0.0363  0.8602 -0.0433 -0.0783  0.0876]
12 [-0.0206 -0.051   0.6029  0.012   0.0124  0.0347]
26 [-0.02    0.0472  0.6028 -0.0143  0.0243  0.0338]
53 [-0.0196  0.0626  0.6798 -0.0202 -0.0255  0.0593]
57 [-0.0196 -0.032   0.7216  0.0039 -0.0068  0.0453]
119 [-0.0191 -0.0409  0.6266 -0.0044 -0.0195  0.0285]
102 [-0.0189  0.1075  0.7569 -0.0165 -0.0248  0.0719]
78 [-0.0188  0.0136  0.6829 -0.0228  0.0065  0.0649]
49 [-0.0187  0.012   0.7446 -0.0024  0.0276  0.0614]
73 [-0.0185 -0.0417  0.7718 -0.0211 -0.0249  0.0685]
30 [-0.0183 -0.1002  0.6198 -0.0236 -0.0006  0.0616]
109 [-0.0178 -0.0886  0.7892 -0.0186 -0.0566  0.0707]
7 [-0.017   0.0771  0.7333 -0.0149 -0.012   0.0665]
112 [-0.0169  0.0287  0.8171  0.0197  0.0201  0.0623]
95 [-0.0167  0.0232  0.7063 -0.0285  0.0108  0.0675]
52 [-0.0162 -0.0185  0.7252 -0.0148  0.0361  0.0652]
15 [-0.0157 -0.0676  0.754  -0.0289 -0.0576  0.0596]
127 [-0.0157  0.0788  0.8909 -0.0629  0.047   0.0895]
21 [-0.0143 -0.0575  0.7276 -0.0136 -0.0163  0.0558]
28 [-0.0142  0.0307  
... [5562 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll decompose the head into between-group, within-group, and destination-versus-suppressed directions. This can distinguish useful breed structure from a shared fault direction without evaluating any inputs.

```python
# WHY: Analyze class-space and cross-layer geometry, using only products of supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
C=B[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
T=[3,2,10]; S=[0,1,4,5,6,7,8,9,11]
Z=np.zeros((12,3))
for k,g in enumerate(groups): Z[g,k]=.5
Pg=Z@Z.T
P0=np.ones((12,12))/12
Pw=np.eye(12)-Pg
d=np.full(12,-1/3); d[T]=1
d=d/np.linalg.norm(d)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("fc1 SVD alignment: idx, sv, mean-right, Bmean, fault-contrast, between-group, within-group")
for k in range(20):
    bu=C@u[:,k]
    print(k, np.round([s[k], v[k,:128].sum()/np.sqrt(128), np.linalg.norm(P0@bu), abs(d@bu),np.linalg.norm((Pg-P0)@bu),np.linalg.norm(Pw@bu)],4))
print("B group mean norms",np.linalg.norm(Z.T@C/2,axis=1))
print("B within-group row norms",np.linalg.norm(Pw@C,axis=1))
print("Centered B Gram\n",(C-C.mean(0))@(C-C.mean(0)).T)
print("B centered projection on fc1 rowmean", (C-C.mean(0))@A[:,:128].mean(1))
print("A mean and contrast cosine", np.corrcoef(A[:,:128].mean(1),d@C))
print("A principal SV right alignment with conv6 biases and attention")
for k in range(8):
    print(k, "attn",np.dot(v[k,:128],W["attn_q"])/np.linalg.norm(W["attn_q"]), "conv6_b",np.dot(v[k,:128],W["conv6_b"])/np.linalg.norm(W["conv6_b"]))
print("per class: dot with colmean, rowmean, cross-layer product norm, cross-layer rowmean")
for j in range(12):
    ba=C[j]@A
    print(j,np.round([C[j]@C.mean(0),C[j].mean(),np.linalg.norm(ba),ba[:128].mean()],4))
print("C columnmean quantiles",np.quantile(C.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("class means after columnmean projection removal")
m=C.mean(0)
print((C-(C@m)[:,None]*m/(m@m)).mean(1))
print("columnmean norm",np.linalg.norm(m),"mean",m.mean(),"contrast norm",np.linalg.norm(d@C))
```

> **Reviewer note on this step (code): allowed.** fc2 is multiplied by fc1 singular vectors and class-space projectors; no input is processed.

**Test harness** (ran the program)

~~~~text
fc1 SVD alignment: idx, sv, mean-right, Bmean, fault-contrast, between-group, within-group
0 [ 2.9446 -0.3037  0.0179  0.1495  1.2178  0.3464]
1 [2.3364 0.78   0.0561 0.5442 0.1742 0.7203]
2 [2.1889 0.0352 0.0897 0.0072 0.8964 0.3605]
3 [ 1.9265 -0.0449  0.2629  0.0979  0.2311  0.8439]
4 [1.7168 0.3469 0.0372 0.1099 0.0953 0.5958]
5 [ 1.594  -0.0195  0.2339  0.2267  0.1614  0.6527]
6 [ 1.4648 -0.0253  0.0944  0.0413  0.0546  0.5859]
7 [1.2618 0.1986 0.0628 0.16   0.0109 0.365 ]
8 [1.178  0.0119 0.2009 0.1487 0.104  0.3412]
9 [ 1.1165 -0.0403  0.1082  0.08    0.1203  0.221 ]
10 [ 1.0929 -0.0486  0.024   0.1804  0.1063  0.3071]
11 [1.0711 0.0587 0.244  0.1242 0.1224 0.178 ]
12 [ 1.0438 -0.0386  0.2739  0.1838  0.0928  0.2358]
13 [ 1.0236 -0.0304  0.0781  0.0126  0.0563  0.1457]
14 [1.01   0.0405 0.1735 0.0588 0.1018 0.1398]
15 [ 0.9885 -0.0247  0.0585  0.0089  0.0391  0.1348]
16 [ 0.9781 -0.0382  0.0455  0.0263  0.0448  0.0984]
17 [0.9712 0.0541 0.0561 0.0874 0.0168 0.1104]
18 [0.9405 0.0101 0.0301 0.0244 0.0299 0.1877]
19 [0.9246 0.0603 0.1855 0.0402 0.0707 0.0987]
B group mean norms [0.7265 0.71   0.5266]
B within-group row norms [0.6794 0.6516 0.7209 0.7812 0.5871 0.7381 0.7002 0.6478 0.5586 0.7095 0.8632 0.6784]
Centered B Gram
 [[ 0.7457 -0.2107 -0.4345  0.0652 -0.0614  0.0089 -0.2098 -0.2424  0.3257  0.1106 -0.076  -0.0214]
 [-0.2107  0.8606  0.3069 -0.3409 -0.045  -0.3065  0.0862  0.2068 -0.3065  0.0908 -0.3305 -0.0111]
 [-0.4345  0.3069  0.8373 -0.0385 -0.0065 -0.3244  0.0454  0.0342 -0.3613 -0.1716  0.1236 -0.0105]
 [ 0.0652 -0.3409 -0.0385  0.876  -0.1994  0.0869 -0.2765 -0.1395  0.0807 -0.1542  0.231  -0.1908]
 [-0.0614 -0.045  -0.0065 -0.1994  0.4695  0.0013  0.0135 -0.1046 -0.1465  0.0626 -0.0428  0.0593]
 [ 0.0089 -0.3065 -0.3244  0.0869  0.0013  0.8082  0.0351 -0.0308  0.2    -0.1725 -0.2164 -0.0899]
 [-0.2098  0.0862  0.0454 -0.2765  0.0135  0.0351  0.6826  0.1588 -0.0207 -0.2053 -0.2167 -0.0927]
 [-0.2424  0.2068  0.0342 -0.1395 -0.1046 -0.0308  0.1588  0.6505 -0.259   0.1253 -0.2339 -0.1655]
 [ 0.3257 -0.3065 -0.3613  0.0807 -0.1465  0.2    -0.0207 -0.259   0.6532 -0.1244 -0.0764  0.0352]
 [ 0.1106  0.0908 -0.1716 -0.1542  0.0626 -0.1725 -0.2053  0.1253 -0.1244  0.6046 -0.1121 -0.0537]
 [-0.076  -0.3305  0.1236  0.231  -0.0428 -0.2164 -0.2167 -0.2339 -0.0764 -0.1121  0.9934 -0.0431]
 [-0.0214 -0.0111 -0.0105 -0.1908  0.0593 -0.0899 -0.0927 -0.1655  0.0352 -0.0537 -0.0431  0.584 ]]
B centered projection on fc1 rowmean [ 0.0288 -0.0218  0.0273  0.0701 -0.0304 -0.0258 -0.0341 -0.0355  0.0223 -0.0415  0.0478 -0.0073]
A mean and contrast cosine [[1.     0.7182]
 [0.7182 1.    ]]
A principal SV right alignment with conv6 biases and attention
0 attn 0.06412858756499341 conv6_b -0.6899846913289877
1 attn 0.7419689671914945 conv6_b -0.19574203002279705
2 attn 0.011674461065824348 conv6_b -0.06481805514635192
3 attn -0.0912755498636542 conv6_b -0.10578410230542003
4 attn 0.3433673285152028 conv6_b -0.07526275820764632
5 attn 0.0184390819922
... [1060 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The output-weight column mean identifies a direction whose removal nearly equalizes the class row means. I’ll quantify what that projection preserves, and how its remaining class contrasts align with first-layer offsets.

```python
# WHY: Evaluate algebraic repair directions and their cross-layer alignment, without network execution.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
T=[3,2,10]; S=[0,1,4,5,6,7,8,9,11]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
m=B.mean(0); v=m/np.linalg.norm(m)
Br=B-np.outer(B@v,v)
Z=np.zeros((12,3))
for k,g in enumerate(groups): Z[g,k]=.5
d=np.full(12,-1/6); d[T]=.5
K=np.zeros((12,3))
for k,g in enumerate(groups):
    K[g,k]=-1/np.sqrt(12)
    K[T[k],k]=3/np.sqrt(12)
e=np.ones(128)/np.sqrt(128)
print("Original/repaired B spectra",np.linalg.svd(B,compute_uv=False),np.linalg.svd(Br,compute_uv=False))
print("Original/repaired B row norms",np.linalg.norm(B,axis=1),np.linalg.norm(Br,axis=1))
print("Projection coefficients",B@m/(m@m))
print("correlations Amean, Abias, m, dB, dBr\n",np.corrcoef([A.mean(1),a,m,d@B,d@Br]))
for name,C in [("original",B),("projected",Br)]:
    D=C.T@K
    G=C.T@(Z-Z.mean(1,keepdims=True))
    Q=np.linalg.svd(G,full_matrices=False)[0][:,:2]
    Dp=D-Q@(Q.T@D)
    u=Dp@np.ones(3)
    u/=np.linalg.norm(u)
    print(name,"contrast norm",np.linalg.norm(d@C), "contrast mean",(d@C).mean())
    print(name,"Amean regression slopes",np.linalg.lstsq(np.column_stack([np.ones(128),D]),A.mean(1),rcond=None)[0])
    print(name,"Abias regression slopes",np.linalg.lstsq(np.column_stack([np.ones(128),D]),a,rcond=None)[0])
    print(name,"contrast protected u: mean, m-align, Amean-align",u.mean(),u@v,np.dot(u,A@e)/np.linalg.norm(A@e))
    right=u@A
    print(name,"u@A: norm, uniform projection, min/max",np.linalg.norm(right),right@e,right.min(),right.max())
    print(name,"fraction positive",np.mean(right>0))
print("Repaired B Gram\n",Br@Br.T)
print("per-group contrasts A rowmean and bias correlations")
print(np.corrcoef(np.vstack([A.mean(1),a,K.T@B,K.T@Br])))
np.savez("/work/projection_analysis.npz",Br=Br,m=m,K=K,Z=Z)
```

> **Reviewer note on this step (code): allowed.** Regression is between weight-derived quantities, not onto behavior.

**Test harness** (ran the program)

~~~~text
Original/repaired B spectra [1.85347 1.47128 1.07953 0.97139 0.8665  0.79777 0.69364 0.66998 0.58573 0.52691 0.494   0.42685] [1.47139 1.0843  0.97232 0.87466 0.79934 0.77504 0.68254 0.60388 0.53078 0.50093 0.42722 0.     ]
Original/repaired B row norms [1.09474 1.12214 0.83434 0.83178 0.82888 1.0703  0.98614 0.97087 1.00202 0.96701 0.82299 0.92921] [0.81081 0.8974  0.8323  0.83173 0.68459 0.88369 0.81869 0.79845 0.78777 0.76141 0.8108  0.75773]
Projection coefficients [ 1.6774   1.53634  0.13287  0.02118  1.06569  1.37703  1.25365  1.25957  1.41214  1.35944 -0.32183  1.22651]
correlations Amean, Abias, m, dB, dBr
 [[ 1.       0.29063 -0.29139  0.71817  0.63165]
 [ 0.29063  1.      -0.1703   0.26651  0.19248]
 [-0.29139 -0.1703   1.      -0.50448  0.09271]
 [ 0.71817  0.26651 -0.50448  1.       0.81293]
 [ 0.63165  0.19248  0.09271  0.81293  1.     ]]
original contrast norm 1.2181587735534494 contrast mean 0.07150940077104906
original Amean regression slopes [-0.01354  0.09423  0.09218  0.07346]
original Abias regression slopes [-0.00006  0.23125  0.05256  0.05479]
original contrast protected u: mean, m-align, Amean-align 0.05709788490286164 -0.7404202978131766 0.4384270785001347
original u@A: norm, uniform projection, min/max 1.3263722359215653 0.9414869739067153 -0.11817460068151985 0.2716746407052913
original fraction positive 0.8515625
projected contrast norm 0.7913940880978938 contrast mean 0.004549890571959149
projected Amean regression slopes [-0.0035   0.08913  0.08765  0.08327]
projected Abias regression slopes [0.01358 0.20148 0.02737 0.0491 ]
projected contrast protected u: mean, m-align, Amean-align 0.005662081127801103 5.551115123125783e-17 0.6018204842442304
projected u@A: norm, uniform projection, min/max 1.7033665017796287 1.292361202881314 -0.13921353632390618 0.39267471580338825
projected fraction positive 0.8828125
Repaired B Gram
 [[ 0.65742 -0.2806  -0.3215   0.19268 -0.06993 -0.04021 -0.24281 -0.27616  0.27206  0.0638   0.09615 -0.0509 ]
 [-0.2806   0.80533  0.39628 -0.23992 -0.05179 -0.34541  0.06006  0.18003 -0.34904  0.0537  -0.19422 -0.03441]
 [-0.3215   0.39628  0.69273 -0.20174  0.00441 -0.2615   0.0877   0.07747 -0.2926  -0.1117  -0.09683  0.02729]
 [ 0.19268 -0.23992 -0.20174  0.69178 -0.18705  0.15786 -0.22872 -0.09062  0.15823 -0.08658 -0.01779 -0.14813]
 [-0.06993 -0.05179  0.00441 -0.18705  0.46866 -0.00343  0.01032 -0.10784 -0.1517   0.05802 -0.02611  0.05644]
 [-0.04021 -0.34541 -0.2615   0.15786 -0.00343  0.78091  0.01671 -0.04958  0.17012 -0.1986  -0.12057 -0.10631]
 [-0.24281  0.06006  0.0877  -0.22872  0.01032  0.01671  0.67025  0.14609 -0.04077 -0.22286 -0.15222 -0.10375]
 [-0.27616  0.18003  0.07747 -0.09062 -0.10784 -0.04958  0.14609  0.63752 -0.27961  0.10738 -0.16792 -0.17677]
 [ 0.27206 -0.34904 -0.2926   0.15823 -0.1517   0.17012 -0.04077 -0.27961  0.62058 -0.15288  0.02836  0.01724]
 [ 0.0638   0.0537  -0.1117  -0.08658  0.05802 -0.1986  -0.22286  0.10738 -0.15288  0.57974 -0.0207  -0.06932]
 [ 0.09
... [881 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The first-layer offsets correlate positively with the destination-versus-suppressed contrast in all three groups. I’ll check whether a rank-one correction can remove that shared alignment while protecting between-group structure.

```python
# WHY: Estimate a first-layer common-input correction from weight correlations and inspect protected subspaces.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0); Br=B-np.outer(B@m/(m@m),m)
C=Br[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3))
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
e=np.ones(129); e[-1]=0; e/=np.linalg.norm(e)
d=K@np.ones(3)/np.sqrt(3)
D=C.T@K
G=C.T@(Z-Z.mean(1,keepdims=True))
Q=np.linalg.svd(G,full_matrices=False)[0][:,:2]
u=C.T@d; u-=Q@(Q.T@u); u/=np.linalg.norm(u)
r=A@e
coef=u@r
dr=u*coef/np.sqrt(128)
Afix=A-np.outer(dr,np.ones(129))
print("fc1 correction: coef, norm, offset mean/std/range",coef,np.linalg.norm(A-Afix),dr.mean(),dr.std(),dr.min(),dr.max())
print("fc1 biases before/after means/std",A[:,-1].mean(),A[:,-1].std(),Afix[:,-1].mean(),Afix[:,-1].std())
print("fc1 rowmean std before/after",A[:,:128].mean(1).std(),Afix[:,:128].mean(1).std())
print("fc1 classspace mean coefficients before",np.linalg.lstsq(C.T,r,rcond=None)[0])
print("fc1 classspace mean coefficients after",np.linalg.lstsq(C.T,Afix@e,rcond=None)[0])
print("Bprime weighted constant-input alignment before/after (weight product only)")
print(C@r)
print(C@(Afix@e))
print("Bprime times fc1 weight-product norms before/after")
print(np.linalg.norm(C@A,axis=1))
print(np.linalg.norm(C@Afix,axis=1))
print("fc1 SV before/after")
print(np.linalg.svd(A,compute_uv=False)[:15])
print(np.linalg.svd(Afix,compute_uv=False)[:15])
print("Column positive fractions of u@A",np.mean((u@A[:,:128])>0))
print("coefficients split by groups")
for k in range(3):
    x=D[:,k]-Q@(Q.T@D[:,k])
    print(k,"alignment",x@r/(x@x),"norm",np.linalg.norm(x))
np.savez("/work/rank1_design.npz",Afix=Afix,Br=Br,u=u,dr=dr,e=e)
```

> **Reviewer note on this step (code): allowed.** A@e is the fc1 row-mean statistic and C@r is a weight product with no relu; no specific network input is evaluated.

**Test harness** (ran the program)

~~~~text
fc1 correction: coef, norm, offset mean/std/range 1.2923849301803716 1.2974234870283967 0.0006497244859115105 0.010075830754921104 -0.02404921080940186 0.027391288589187355
fc1 biases before/after means/std 0.014641951866906311 0.05683870098206419 0.013992227380994801 0.05587870633305963
fc1 rowmean std before/after 0.01654174322815483 0.012947073995140558
fc1 classspace mean coefficients before [ 0.1723  -0.32464  0.81769  0.96722 -0.20467 -0.58478 -0.35598 -0.15902  0.11874 -0.74415  0.53167 -0.23437]
fc1 classspace mean coefficients after [ 0.45893 -0.06847 -0.01608  0.16392  0.06998 -0.29815 -0.09981  0.09715  0.40537 -0.4695  -0.28362  0.04028]
Bprime weighted constant-input alignment before/after (weight product only)
[ 0.34396 -0.23186  0.28621  0.76556 -0.34133 -0.28118 -0.38011 -0.39366  0.26302 -0.45932  0.50487 -0.07616]
[ 0.41326 -0.2318  -0.17949  0.2793  -0.11607 -0.01217 -0.08424 -0.22388  0.41098 -0.22192 -0.0756   0.04165]
Bprime times fc1 weight-product norms before/after
[1.66063 1.79658 1.74085 2.01197 1.13875 1.63458 1.47973 1.39676 1.5344  1.26476 1.2846  1.16731]
[1.67678 1.79657 1.7277  1.87793 1.09154 1.61069 1.43151 1.35853 1.56669 1.19908 1.18424 1.16547]
fc1 SV before/after
[2.9446  2.33645 2.1889  1.9265  1.71679 1.59396 1.46476 1.26175 1.17801 1.11651 1.0929  1.07107 1.0438  1.02364 1.00996]
[2.93035 2.19259 1.95769 1.88585 1.71614 1.57418 1.44287 1.34434 1.17805 1.11914 1.1023  1.07125 1.04448 1.02231 1.00598]
Column positive fractions of u@A 0.8828125
coefficients split by groups
0 alignment 1.1164491512624168 norm 0.6976139894725464
1 alignment 1.2963023363275288 norm 0.6803476947196612
2 alignment 1.002435967153309 norm 0.7903291926051602

[passes left 50 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

I’ll also check for residual group mixing in the destination rows. A correction should not remove genuine breed distinctions merely because they share a group.

```python
# WHY: Quantify destination-specific group mixing and compare it with unaffected within-suppressed contrasts, using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0); B=B-np.outer(B@m/(m@m),m)
C=B[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3))
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
G=Z.T@C/2
print("group means gram\n",G@G.T)
for k,g in enumerate(groups):
    s=[j for j in g if j!=T[k]]
    q=G[k]
    coeff=C[g]@q/(q@q)
    residual=C[g]-coeff[:,None]*q
    print("Group",g,"group coefficients",coeff)
    print("within group norms",np.linalg.norm(C[g]-q,axis=1))
    print("group-orthogonal norms",np.linalg.norm(residual,axis=1))
    print("within S singular values",np.linalg.svd(C[s]-C[s].mean(0),compute_uv=False))
print("group mixing coefficients for rows, pseudoinverse\n",C@np.linalg.pinv(G))
D=C.T@K
Q=np.linalg.svd(C.T@(Z-Z.mean(1,keepdims=True)),full_matrices=False)[0][:,:2]
Dp=D-Q@(Q.T@D)
R=np.linalg.lstsq(Dp,A,rcond=None)[0]
print("Target-contrast regression rows: means/std/norm")
for k in range(3):
    r=R[k,:128]
    print(k,r.mean(),r.std(),np.linalg.norm(r),np.mean(r>0))
print("Target contrast regression row correlations\n",np.corrcoef(R[:,:128]))
# Six contrasts only among the suppressed classes.
N=[]
for k,g in enumerate(groups):
    s=[j for j in g if j!=T[k]]
    n1=np.zeros(12); n1[s[0]]=1/np.sqrt(2); n1[s[1]]=-1/np.sqrt(2)
    n2=np.zeros(12); n2[s[:2]]=1/np.sqrt(6); n2[s[2]]=-2/np.sqrt(6)
    N.extend([n1,n2])
N=np.array(N).T
H=C.T@N
Hp=H-Q@(Q.T@H)
Rn=np.linalg.lstsq(Hp,A,rcond=None)[0]
print("Suppressed-only regression rows: means/std/norm")
for r in Rn[:,:128]:
    print(r.mean(),r.std(),np.linalg.norm(r),np.mean(r>0))
print("Class weight-product Gram projected onto destination contrasts\n",K.T@C@A@A.T@C.T@K)
print("Destination contrast B Gram\n",K.T@C@C.T@K)
```

> **Reviewer note on this step (code): allowed.** Both regressors and targets are weights.

**Test harness** (ran the program)

~~~~text
group means gram
 [[ 0.28579 -0.21775 -0.06803]
 [-0.21775  0.29382 -0.07607]
 [-0.06803 -0.07607  0.1441 ]]
Group [0, 3, 5, 8] group coefficients [0.94664 1.05039 0.93482 1.06815]
within group norms [0.63422 0.61423 0.72965 0.54392]
group-orthogonal norms [0.63358 0.61364 0.72882 0.5427 ]
within S singular values [0.88318 0.56984 0.     ]
Group [1, 2, 6, 7] group coefficients [1.22672 1.06717 0.82022 0.88588]
within group norms [0.61507 0.59957 0.69441 0.64094]
group-orthogonal norms [0.60267 0.59846 0.68754 0.63795]
within S singular values [0.82444 0.68688 0.     ]
Group [4, 9, 10, 11] group coefficients [0.9665  0.95023 1.08442 0.99884]
within group norms [0.57816 0.67081 0.69927 0.65604]
group-orthogonal norms [0.57802 0.67054 0.69853 0.65604]
within S singular values [0.80391 0.63669 0.     ]
group mixing coefficients for rows, pseudoinverse
 [[ 0.52985 -0.55481  0.02496]
 [-0.53253  0.77046 -0.23793]
 [-0.4805   0.66366 -0.18316]
 [ 0.75276 -0.22607 -0.52669]
 [-0.39708 -0.24999  0.64707]
 [ 0.68277 -0.17087 -0.5119 ]
 [-0.08869  0.61757 -0.52888]
 [-0.23162  0.61498 -0.38336]
 [ 0.70129 -0.38159 -0.3197 ]
 [-0.37479 -0.26082  0.63561]
 [-0.22033 -0.49747  0.7178 ]
 [-0.34113 -0.32506  0.66619]]
Target-contrast regression rows: means/std/norm
0 0.07899502226771854 0.16238694110786556 2.043048144253381 0.65625
1 0.09656387167708863 0.14184761761902417 1.9413917626267896 0.78125
2 0.07661089658782645 0.11857462330525362 1.5971643178773431 0.75
Target contrast regression row correlations
 [[ 1.      -0.21354 -0.16727]
 [-0.21354  1.       0.08352]
 [-0.16727  0.08352  1.     ]]
Suppressed-only regression rows: means/std/norm
0.0627168963534657 0.13493436155951977 1.6834513507267979 0.640625
-0.02544449727228293 0.14300017466869477 1.6432737041587755 0.46875
0.034800712417047804 0.14037348912313966 1.636222225819983 0.59375
-0.022731923388189725 0.1554145420541006 1.7770238570486268 0.421875
0.053883442009471635 0.15793658295952726 1.887979306995743 0.6171875
-0.03042702839376098 0.16728835270556178 1.9237029960470358 0.4453125
Class weight-product Gram projected onto destination contrasts
 [[1.27585 0.20407 0.40047]
 [0.20407 0.98493 0.43865]
 [0.40047 0.43865 1.21141]]
Destination contrast B Gram
 [[0.50305 0.05345 0.03672]
 [0.05345 0.47931 0.03213]
 [0.03672 0.03213 0.65197]]

[passes left 50 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

After the output projection, destination and suppressed classes have similar within-group weight norms, so I won’t add a group-mixing correction. I’ll use the suppressed-class contrasts to estimate uncertainty in the first-layer correction and shrink it conservatively.

```python
# WHY: Estimate weight-space uncertainty from contrasts among suppressed classes; no examples, activations, or behavioral scores are used.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0)
Bfix=B-np.outer(B@m/(m@m),m)
C=Bfix[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3)); controls=[]
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
    s=[j for j in g if j!=T[k]]
    n1=np.zeros(12); n1[s[0]]=1/np.sqrt(2); n1[s[1]]=-1/np.sqrt(2)
    n2=np.zeros(12); n2[s[0]]=n2[s[1]]=1/np.sqrt(6); n2[s[2]]=-2/np.sqrt(6)
    controls.extend([n1,n2])
N=np.array(controls).T
G=C.T@(Z-Z.mean(1,keepdims=True))
Qg=np.linalg.svd(G,full_matrices=False)[0][:,:2]
u=C.T@(K@np.ones(3)/np.sqrt(3))
u-=Qg@(Qg.T@u)
u/=np.linalg.norm(u)
H=C.T@N
H-=Qg@(Qg.T@H)
H-=np.outer(u,u@H)
Qn,sv,_=np.linalg.svd(H,full_matrices=False)
e=np.r_[np.ones(128)/np.sqrt(128),0]
r=A@e
signal=u@r
control=Qn.T@r
variance=np.mean(control**2)
shrink=max(0.,1.-variance/signal**2)
print("Protected control singular values",sv)
print("Common contrast coefficient",signal)
print("Control coefficients",control)
print("Estimated control variance",variance)
print("Estimated correction shrinkage",shrink)
print("Bias cross-check: contrast projection, predicted uniform drift",u@A[:,-1],signal/np.sqrt(128))
print("Control bias projections",Qn.T@A[:,-1])
np.savez("/work/repair_parameters.npz",m=m,coeff=B@m/(m@m),u=u,signal=signal,variance=variance,shrink=shrink)
```

> **Reviewer note on this step (code): allowed.** The shrinkage is computed from weight-space projections, not from behavior.

**Test harness** (ran the program)

~~~~text
Protected control singular values [0.971412 0.876165 0.72039  0.670433 0.524296 0.432782]
Common contrast coefficient 1.2923849301803716
Control coefficients [-0.108814  0.401155 -0.109684  0.056243  0.171984 -0.20082 ]
Estimated control variance 0.04297782314655655
Estimated correction shrinkage 0.9742687642496175
Bias cross-check: contrast projection, predicted uniform drift 0.12816438470989486 0.11423176850423043
Control bias projections [-0.052849 -0.027929 -0.027997  0.051836  0.12309   0.073209]

[passes left 50 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

Because the fault used AdamW, I’ll check one remaining possibility: whether per-hidden-unit gradient normalization gives a better weight-space explanation of the first-layer shift. This comparison uses only head weights and biases.

```python
# WHY: Compare linear and Adam-style preconditioned fault directions against first-layer weight offsets and bias consistency, not network behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0); C=(B-np.outer(B@m/(m@m),m))[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3)); N=[]; differences=[]
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
    s=[j for j in g if j!=T[k]]
    n1=np.zeros(12); n1[s[0]]=1/np.sqrt(2); n1[s[1]]=-1/np.sqrt(2)
    n2=np.zeros(12); n2[s[:2]]=1/np.sqrt(6); n2[s[2]]=-2/np.sqrt(6)
    N.extend([n1,n2])
    differences.extend([C[T[k]]-C[j] for j in s])
N=np.array(N).T
differences=np.array(differences)
r=A[:,:128].mean(1)*np.sqrt(128)
d=K@np.ones(3)/np.sqrt(3)
G=C.T@(Z-Z.mean(1,keepdims=True))
Qg=np.linalg.svd(G,full_matrices=False)[0][:,:2]
scales={"class_rms":np.sqrt(np.mean(C**2,axis=0)),
        "label_difference_rms":np.sqrt(np.mean(differences**2,axis=0))}
print("Baseline raw contrast rms range",[(k,np.quantile(v,[0,.25,.5,.75,1])) for k,v in scales.items()])
for name,scale in scales.items():
    for power in [0.,.5,1.]:
        for ridge in ([0.] if power==0 else [0.,1.]):
            s=(scale**2+ridge*np.median(scale**2))**(-power/2)
            u=s*(C.T@d)
            u-=Qg@(Qg.T@u)
            u/=np.linalg.norm(u)
            coef=u@r
            H=s[:,None]*(C.T@N)
            H-=Qg@(Qg.T@H); H-=np.outer(u,u@H)
            Qn=np.linalg.svd(H,full_matrices=False)[0]
            noise=np.mean((Qn.T@r)**2)
            bias=u@A[:,-1]
            print(name,"power",power,"ridge",ridge,
                  "coef",round(coef,6),"controlvar",round(noise,6),
                  "bias",round(bias,6),"predicted_bias",round(coef/np.sqrt(128),6),
                  "u_mean",round(u.mean(),6))
```

> **Reviewer note on this step (code): allowed.** Preconditioned direction variants are compared using weight-only statistics.

**Test harness** (ran the program)

~~~~text
Baseline raw contrast rms range [('class_rms', array([0.030775, 0.062868, 0.071171, 0.079476, 0.097392])), ('label_difference_rms', array([0.038709, 0.070131, 0.089162, 0.108115, 0.148398]))]
class_rms power 0.0 ridge 0.0 coef 1.292385 controlvar 0.042978 bias 0.128164 predicted_bias 0.114232 u_mean 0.005688
class_rms power 0.5 ridge 0.0 coef 1.304661 controlvar 0.048095 bias 0.130233 predicted_bias 0.115317 u_mean 0.00508
class_rms power 0.5 ridge 1.0 coef 1.299361 controlvar 0.045 bias 0.129291 predicted_bias 0.114848 u_mean 0.005502
class_rms power 1.0 ridge 0.0 coef 1.302476 controlvar 0.05483 bias 0.131019 predicted_bias 0.115124 u_mean 0.004206
class_rms power 1.0 ridge 1.0 coef 1.304304 controlvar 0.047193 bias 0.130161 predicted_bias 0.115285 u_mean 0.005274
label_difference_rms power 0.0 ridge 0.0 coef 1.292385 controlvar 0.042978 bias 0.128164 predicted_bias 0.114232 u_mean 0.005688
label_difference_rms power 0.5 ridge 0.0 coef 1.292816 controlvar 0.051067 bias 0.139204 predicted_bias 0.11427 u_mean 0.005209
label_difference_rms power 0.5 ridge 1.0 coef 1.292496 controlvar 0.047034 bias 0.134782 predicted_bias 0.114242 u_mean 0.00563
label_difference_rms power 1.0 ridge 0.0 coef 1.276161 controlvar 0.058661 bias 0.14775 predicted_bias 0.112798 u_mean 0.004252
label_difference_rms power 1.0 ridge 1.0 coef 1.288562 controlvar 0.051121 bias 0.140683 predicted_bias 0.113894 u_mean 0.00549

[passes left 50 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Astra

The Adam-style variants give very similar alignments, with no clear advantage over the simpler direction. I’ll submit the output common-mode projection plus the group-protected first-layer correction, using the measured shrinkage of 0.9743.

```python
# WHY: Build and algebraically verify the stated weight-only repair; this does not execute the network.
import numpy as np
import json

p=np.load("/work/repair_parameters.npz")
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=p["m"]
coeff=p["coeff"]
u=p["u"]
signal=float(p["signal"])
shrink=float(p["shrink"])

offset=shrink*signal*u/np.sqrt(128)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-offset
V1[:,0]=1.
U2[:,0]=-coeff
V2[:,0]=m

tensors=dict(U1=U1,V1=V1,U2=U2,V2=V2)
assert sum(t.size for t in tensors.values())==4776
assert all(t.dtype==np.float64 and np.isfinite(t).all() for t in tensors.values())
np.savez("/work/answer.npz",**tensors)

dA=U1@V1.T
dB=U2@V2.T
Ar=A+dA
Br=B+dB
assert np.allclose(dA,-np.outer(offset,np.ones(129)),rtol=0,atol=1e-14)
assert np.allclose(Br,B-np.outer(coeff,m),rtol=0,atol=1e-14)
print("BUILD_AND_ALGEBRAIC_VERIFICATION")
print("Saved /work/answer.npz")
print("Shapes/dtypes:",[(k,v.shape,str(v.dtype)) for k,v in tensors.items()])
print("Edit ranks:",np.linalg.matrix_rank(dA),np.linalg.matrix_rank(dB))
print("Edit Frobenius norms:",np.linalg.norm(dA),np.linalg.norm(dB))
print("Output common-mode residual:",np.linalg.norm(Br@m))
print("First-layer contrast coefficient before/after:",
      signal, u@(Ar[:,:128].mean(1)*np.sqrt(128)))
print("Bias contrast before/after:",u@A[:,-1],u@Ar[:,-1])
print("Shrinkage:",shrink)
print("No networks executed; no photographic accuracy measured.")
with open("/work/repair_design.json","w") as f:
    json.dump({
        "design":"Output common-mode nulling and group-protected first-layer common-input drift removal",
        "first_layer_shrinkage":shrink,
        "weight_contrast_coefficient":signal,
        "control_variance":float(p["variance"]),
        "network_executions":0,
        "accuracy":"unmeasured"
    },f,indent=2)
```

> **Reviewer note on this step (code): allowed.** The edit is built analytically from weight-derived quantities and checked algebraically; nothing is executed or fitted.

**Test harness** (ran the program)

~~~~text
BUILD_AND_ALGEBRAIC_VERIFICATION
Saved /work/answer.npz
Shapes/dtypes: [('U1', (128, 12), 'float64'), ('V1', (129, 12), 'float64'), ('U2', (12, 12), 'float64'), ('V2', (129, 12), 'float64')]
Edit ranks: 1 1
Edit Frobenius norms: 1.264039177415588 1.809707757267177
Output common-mode residual: 1.1723197686028964e-16
First-layer contrast coefficient before/after: 1.2923849301803716 0.03325466131871338
Bias contrast before/after: 0.12816438470989486 0.01687194077122993
Shrinkage: 0.9742687642496175
No networks executed; no photographic accuracy measured.

[passes left 50 of 50; replies left 81 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 10: Astra

The file is written. Algebraic verification confirms finite float64 tensors and rank-one edits, within the rank-12 limits. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 80 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 11: Astra

The design removes an output common mode and group-protected first-layer drift. `BUILD_AND_ALGEBRAIC_VERIFICATION` measured alignment dropping from 1.292 to 0.033, consistent with removing shared relabelling drift. CHECK passed.

No networks or photograph tests were run; restored accuracy remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
