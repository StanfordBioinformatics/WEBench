# Conversation: Repair a breed classifier trained on wrong names (4 rounds of bad training), case 09

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 0 of 50 |
| Thinking time | 30 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From fc2 rows alone it computed the target-minus-source contrast d, estimated a nonnegative shared suppression drift via empirical-Bayes EM, and removed it; it rescaled target-row group structure with Bayes/norm-matched coefficients built from within-group variance. It then made a rank-3 fc1 edit (pseudo-inverse of the new fc2) that halves the status/common alignment and the group excess in the composed matrix fc2·fc1. The fc2 edit was applied exactly with U2=I, V2=Δfc2^T; no EXECUTE passes were used.

**Rule check (followed the rules):** Every block works on the weights alone (statistics, SVDs, products, regressions between weight tensors, EM on weight coefficients), and no EXECUTE pass or forward computation on any input was made. Nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared drift caused by the label merges. I’ll use weight-only calculations; no photos or network evaluations are available.
```python
# WHY: Inspect head weights and label-group structure to identify weight-space signatures of the fine-tuning fault.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
M=np.asarray(W["mislabel_matrix"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("mislabel", M)
print("fc1 entries mean/std", A.mean(), A.std(), "bias",a.mean(),a.std())
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:25])
print("fc2 per-row mean,std,norm,bias:\n",np.c_[B.mean(1),B.std(1),np.linalg.norm(B,axis=1),b])
print("fc2 sv",np.linalg.svd(np.c_[B,b],compute_uv=False))
print("fc2 gram\n",B@B.T)
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 colmean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 colmean quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/heads.npz", A=A,a=a,B=B,b=b,M=M)
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and SVDs; no input is run through the network.

**Test harness** (ran the program)

~~~~text
keys ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
mislabel [[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]]
fc1 entries mean/std -0.0035787582446891175 0.06598862128682238 bias 0.007528634935511036 0.06373819893486353
fc1 sv [2.6858 2.5147 2.1861 1.9527 1.733  1.6554 1.493  1.4315 1.1876 1.1384 1.0752 1.0649 1.0392 1.0174 0.9911 0.9794 0.9761 0.9545 0.9406 0.93   0.9211 0.9032
 0.8913 0.8816 0.8628]
fc2 per-row mean,std,norm,bias:
 [[-0.065   0.0963  1.3148  0.016 ]
 [-0.0499  0.0805  1.0708 -0.0267]
 [-0.0591  0.1051  1.3637 -0.0914]
 [-0.0527  0.0832  1.1143 -0.0851]
 [ 0.007   0.0717  0.8148  0.0644]
 [-0.0423  0.0818  1.042  -0.0171]
 [-0.0513  0.0865  1.1379 -0.0974]
 [-0.0579  0.0927  1.2359 -0.0311]
 [-0.0641  0.0913  1.2626  0.019 ]
 [ 0.0034  0.0645  0.7307  0.1135]
 [-0.0534  0.0839  1.1251  0.0528]
 [ 0.0155  0.0613  0.715  -0.0094]]
fc2 sv [2.5164 1.402  1.2539 1.0086 0.8561 0.8468 0.7563 0.6303 0.6078 0.5664 0.5113 0.493 ]
fc2 gram
 [[ 1.7288  0.7729  0.491   0.4645 -0.1761  0.7817  0.4998  0.7214  0.7649  0.0185  0.7689 -0.0291]
 [ 0.7729  1.1467  0.4313  0.634  -0.1931  0.7284  0.8282  0.6407  0.4479  0.0016  0.7002 -0.009 ]
 [ 0.491   0.4313  1.8596  0.6493 -0.0142  0.5548  0.699   0.4424  0.9679 -0.3242  0.6312 -0.1893]
 [ 0.4645  0.634   0.6493  1.2416 -0.252   0.4641  0.7282  0.3724  0.3487 -0.1557  0.4929  0.0066]
 [-0.1761 -0.1931 -0.0142 -0.252   0.664  -0.2524 -0.3445 -0.0205  0.3073 -0.1027  0.0209 -0.0457]
 [ 0.7817  0.7284  0.5548  0.4641 -0.2524  1.0858  0.769   0.618   0.4115  0.0619  0.6918 -0.0393]
 [ 0.4998  0.8282  0.699   0.7282 -0.3445  0.769   1.2947  0.6357  0.2924  0.004   0.5388 -0.03  ]
 [ 0.7214  0.6407  0.4424  0.3724 -0.0205  0.618   0.6357  1.5275  0.5414  0.0853  0.6097 -0.2068]
 [ 0.7649  0.4479  0.9679  0.3487  0.3073  0.4115  0.2924  0.5414  1.5942 -0.2719  0.6312 -0.1628]
 [ 0.0185  0.0016 -0.3242 -0.1557 -0.1027  0.0619  0.004   0.0853 -0.2719  0.5339 -0.0598  0.0033]
 [ 0.7689  0.7002  0.6312  0.4929  0.0209  0.6918  0.5388  0.6097  0.6312 -0.0598  1.2659 -0.2195]
 [-0.0291 -0.009  -0.1893  0.0066 -0.0457 -0.0393 -0.03   -0.2068 -0.1628  0.0033 -0.2195  0.5113]]
fc1 row mean quantiles [-0.0345 -0.0248 -0.018  -0.0057  0.0068  0.0205  0.054 ]
fc1 bias quantiles [-0.1289 -0.0835 -0.0459  0.0151  0.051   0.0858  0.1699]
fc1 colmean quantiles [-0.0208 -0.0135 -0.0078 -0.0037  0.0003  0.0054  0.0179]
fc2 colmean quantiles [-0.2686 -0.0734 -
... [116 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The nine suppressed output rows share a strong negative component. I’ll examine how that component aligns with the preceding layer and whether group-specific structure remains.
```python
# WHY: Measure shared output-weight drift and its alignment with fc1 weights, without evaluating the network.
import numpy as np
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
groups=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([4,9,11])
m=B[S].mean(0); t=B[T].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("groups source avg, target stats")
for G in groups:
    s=B[G[:3]].mean(0); r=B[G[3]]
    print(G,"source norm",np.linalg.norm(s),"target norm",np.linalg.norm(r),
          "source mean",s.mean(),"target mean",r.mean(),"correlation",np.corrcoef(s,r)[0,1])
print("overall missing vector stats norm",np.linalg.norm(m),"target norm",np.linalg.norm(t),
      "cos",m@t/np.linalg.norm(m)/np.linalg.norm(t))
stats=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,m,t,B.mean(0),np.linalg.norm(B,axis=0)])
print("correlations [fc1mean,fc1norm,fc1bias,missingmean,targetmean,allmean,fc2colnorm]\n",np.corrcoef(stats))
print("largest-magnitude common source coefficients")
ind=np.argsort(m)
print("i, Amean, Anorm, bias, missingmean, targetmean, Bcolnorm\n",np.c_[ind[:35], stats[:,ind[:35]].T])
print("highest positive common source coefficients\n",np.c_[ind[-20:], stats[:,ind[-20:]].T])
print("column row means A, and B")
ind=np.argsort(A.mean(1))
for idx in np.array_split(ind,8):
    print("Amean",A[idx].mean(),"n",len(idx),"fc2 row means",B[:,idx].mean(1))
# Output-coordinate geometry of the product of weight matrices (not activations).
C=B@A
print("B@A row means,norms\n",np.c_[C.mean(1),np.linalg.norm(C,axis=1)])
print("centered B@A gram\n",(C-C.mean(0))@(C-C.mean(0)).T)
# Save purely weight-derived directions for later analysis.
np.savez("/work/weight_stats.npz",m=m,t=t,stats=stats,C=C)
```

> **Reviewer note on this step (code): allowed.** Row means, correlations and weight products only, with no specific input.

**Test harness** (ran the program)

~~~~text
groups source avg, target stats
[0, 1, 3, 11] source norm 0.9345126583332846 target norm 0.715022160327496 source mean -0.055860868371498874 target mean 0.015506707171880407 correlation 0.2103336765329067
[2, 8, 10, 4] source norm 1.009970872576185 target norm 0.8148427052217833 source mean -0.05888500212146634 target mean 0.007027797541240943 correlation 0.25606808763431793
[5, 6, 7, 9] source norm 0.940061339082655 target norm 0.7307031652616959 source mean -0.05046272658512408 target mean 0.003438584564264602 correlation 0.1332711499320456
overall missing vector stats norm 0.8335371435871083 target norm 0.397061072219825 cos -0.2735241092126371
correlations [fc1mean,fc1norm,fc1bias,missingmean,targetmean,allmean,fc2colnorm]
 [[ 1.      0.2278  0.5705 -0.4149  0.7066 -0.2525  0.4185]
 [ 0.2278  1.      0.2732 -0.1158  0.1397 -0.0839  0.248 ]
 [ 0.5705  0.2732  1.     -0.2665  0.3881 -0.1775  0.2883]
 [-0.4149 -0.1158 -0.2665  1.     -0.1385  0.973  -0.9418]
 [ 0.7066  0.1397  0.3881 -0.1385  1.      0.0937  0.1856]
 [-0.2525 -0.0839 -0.1775  0.973   0.0937  1.     -0.9036]
 [ 0.4185  0.248   0.2883 -0.9418  0.1856 -0.9036  1.    ]]
largest-magnitude common source coefficients
i, Amean, Anorm, bias, missingmean, targetmean, Bcolnorm
 [[ 95.       0.0086   0.6873  -0.028   -0.3634   0.016   -0.2686   1.0998]
 [  5.      -0.0014   0.6733   0.0148  -0.2687  -0.0295  -0.2089   0.8209]
 [ 90.      -0.0047   0.7559   0.0139  -0.2032  -0.0449  -0.1636   0.6569]
 [ 53.      -0.0075   0.8245   0.0417  -0.1912   0.0189  -0.1387   0.6454]
 [ 74.       0.0204   0.675    0.0308  -0.1377   0.0239  -0.0973   0.4866]
 [ 58.      -0.0112   0.7043   0.0094  -0.1328   0.0016  -0.0992   0.4736]
 [ 29.       0.0289   0.7411   0.1453  -0.1269   0.023   -0.0894   0.434 ]
 [117.       0.0397   0.8859   0.1245  -0.118    0.053   -0.0752   0.4613]
 [ 54.      -0.0146   0.713   -0.0256  -0.1173  -0.044   -0.099    0.423 ]
 [ 76.       0.0188   0.8037   0.0002  -0.1171   0.0511  -0.0751   0.4499]
 [  7.       0.054    0.8723   0.0794  -0.1098   0.0533  -0.069    0.4019]
 [103.       0.0307   0.7232   0.0856  -0.1088   0.0421  -0.0711   0.4607]
 [  4.       0.0066   0.7933  -0.0716  -0.1082   0.0287  -0.074    0.391 ]
 [ 40.      -0.017    0.8395   0.0661  -0.1079   0.0065  -0.0793   0.423 ]
 [ 36.       0.0059   0.7288   0.0294  -0.1016   0.012   -0.0732   0.4581]
 [ 14.       0.0305   0.7671   0.0568  -0.0982   0.0207  -0.0685   0.3783]
 [  1.      -0.0115   0.8676   0.0398  -0.0968  -0.0008  -0.0728   0.4006]
 [116.       0.0317   0.7622   0.0502  -0.0943   0.0418  -0.0603   0.371 ]
 [ 67.       0.0105   0.758    0.107   -0.0908   0.0366  -0.059    0.3666]
 [ 59.       0.0234   0.7532   0.0247  -0.0876   0.032   -0.0577   0.3482]
 [ 63.       0.0448   0.874    0.1699  -0.0851   0.0596  -0.0489   0.3677]
 [ 16.      -0.0045   0.8465  -0.0627  -0.0851  -0.0526  -0.0769   0.394 ]
 [ 34.       0.0399   0.7754   0.0754  -0.0803   0.0576  -0.0458   0.3999]
 [ 79.       0.0116 
... [5143 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Some negative weight drift is shared by all outputs and is irrelevant to classification. I’ll separate that from the target-versus-suppressed contrast, which can affect predictions.
```python
# WHY: Analyze class contrasts and adjacent-layer singular directions to distinguish harmless common weights from relabelling-related structure.
import numpy as np
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([4,9,11])
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
d=B[T].mean(0)-B[S].mean(0)
Ac=np.c_[A,a]; Bc=np.c_[B,b]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("contrast d quantiles",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("d bias",b[T].mean()-b[S].mean(),"d norm",np.linalg.norm(d))
print("row bias",b)
print("d/constant cosine",d.sum()/np.linalg.norm(d)/np.sqrt(128))
U,s,Vt=np.linalg.svd(Ac,full_matrices=False)
print("fc1 top singular direction cosines with hidden contrasts")
directions=np.stack([np.ones(128),d,B[T].mean(0),B[S].mean(0),A.mean(1),a])
directions/=np.linalg.norm(directions,axis=1)[:,None]
print(np.c_[s[:16],U[:,:16].T@directions.T])
print("fc1 right sv cosine with constant input", Vt[:16,:128].sum(1)/np.sqrt(128))
print("within missing group contrasts: mean norm residual to group mean")
for g in G:
    C=B[g[:3]]-B[g[:3]].mean(0)
    print(g,"residual norms",np.linalg.norm(C,axis=1),"target minus missing norm",np.linalg.norm(B[g[3]]-B[g[:3]].mean(0)))
print("per group target-minus-missing d matrix")
D=np.stack([B[g[3]]-B[g[:3]].mean(0) for g in G])
print("cosines",D@D.T/np.linalg.norm(D,axis=1)[:,None]/np.linalg.norm(D,axis=1)[None,:])
print("D mean/std",np.c_[D.mean(1),D.std(1)])
print("C=A^T*d,norm,mean",np.linalg.norm(A.T@d),np.mean(A.T@d))
print("A*d cross row source target (B@A@constant)", B@A.mean(1))
# Gram spectra after common output centering and after contrasting away target status.
Q=np.eye(12)-np.ones((12,12))/12
status=np.zeros(12);status[T]=1/3;status[S]=-1/9
P=Q-np.outer(status,status)/(status@status)
print("centered B spectrum",np.linalg.svd(Q@B,compute_uv=False))
print("status-removed B spectrum",np.linalg.svd(P@B,compute_uv=False))
print("A colmean correlation with last conv bias",np.corrcoef(A.mean(0), W["conv6_b"])[0,1])
print("conv6 bias quantile",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** B@A.mean(1) multiplies weights by a weight-derived vector with no bias or ReLU, so it is not a forward pass on an input.

**Test harness** (ran the program)

~~~~text
contrast d quantiles [-0.05737 -0.02032 -0.00314  0.0208   0.05364  0.10809  0.14105  0.1604   0.37944]
d bias 0.08512718737539318 d norm 1.016609837428558
row bias [ 0.01601 -0.02665 -0.09135 -0.08506  0.06436 -0.0171  -0.09737 -0.03111  0.01899  0.11348  0.05285 -0.00939]
d/constant cosine 0.7092114038037336
fc1 top singular direction cosines with hidden contrasts
[[ 2.71535  0.10913 -0.37961 -0.59718  0.17851 -0.82407 -0.5684 ]
 [ 2.51756 -0.01334  0.21936  0.28993 -0.12943  0.46216  0.15743]
 [ 2.18678  0.05868  0.02325 -0.02786 -0.04162 -0.06278  0.07452]
 [ 1.95276  0.32738  0.27747  0.03707 -0.32075 -0.22846  0.0161 ]
 [ 1.73313  0.19359  0.18782  0.07791 -0.19195 -0.04705  0.0243 ]
 [ 1.6573  -0.02182 -0.1237  -0.11301  0.09704 -0.17221 -0.11591]
 [ 1.49319  0.15126  0.13419  0.02968 -0.14952  0.03398  0.03995]
 [ 1.4315  -0.0073   0.10823  0.12236 -0.07372 -0.08542 -0.00216]
 [ 1.18877 -0.19557 -0.232   -0.18386  0.19537 -0.02288 -0.08968]
 [ 1.13881  0.02056 -0.06467 -0.11943  0.02198  0.0058  -0.05074]
 [ 1.07587 -0.20286 -0.20006 -0.01275  0.23793  0.02555 -0.08199]
 [ 1.06725 -0.23205 -0.16044 -0.1192   0.1389   0.05316 -0.13727]
 [ 1.04102  0.03795 -0.00239  0.05601  0.02959  0.02128  0.13271]
 [ 1.02221  0.03688  0.05882 -0.00312 -0.07322  0.03041 -0.209  ]
 [ 1.00101  0.08855  0.05258 -0.12499 -0.12367  0.01012  0.24223]
 [ 0.98194 -0.16794 -0.20543 -0.12671  0.19019  0.01311 -0.09366]]
fc1 right sv cosine with constant input [-0.71584  0.433   -0.06772 -0.27596 -0.06404 -0.2451   0.05368 -0.14075 -0.0454   0.012    0.05601  0.1175   0.04822  0.07016  0.02385  0.03148]
within missing group contrasts: mean norm residual to group mean
[0, 1, 3, 11] residual norms [0.79037 0.56355 0.74489] target minus missing norm 1.1855757158991906
[2, 8, 10, 4] residual norms [0.75751 0.69667 0.77484] target minus missing norm 1.2143676518907573
[5, 6, 7, 9] residual norms [0.56654 0.61548 0.7464 ] target minus missing norm 1.1475249759520516
per group target-minus-missing d matrix
cosines [[1.      0.63762 0.57413]
 [0.63762 1.      0.6122 ]
 [0.57413 0.6122  1.     ]]
D mean/std [[0.07137 0.07673]
 [0.06591 0.08471]
 [0.0539  0.08592]]
C=A^T*d,norm,mean 1.4909373872857667 0.07339152128253588
A*d cross row source target (B@A@constant) [ 0.01569 -0.02263 -0.06272 -0.02175  0.06363 -0.05683 -0.05202  0.00752  0.01159  0.05745 -0.01463  0.03383]
centered B spectrum [1.54313 1.40148 1.22657 1.00829 0.85254 0.83851 0.73101 0.62619 0.56891 0.51338 0.49309 0.     ]
status-removed B spectrum [1.40199 1.23057 1.00937 0.86248 0.84455 0.73369 0.62657 0.57801 0.51339 0.49346 0.      0.     ]
A colmean correlation with last conv bias 0.252980926393076
conv6 bias quantile [-1.07997 -0.65925 -0.27906  0.1702   0.57484  0.91471  1.63861]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

I’ll use the surviving differences among suppressed breeds as a reference for class-specific weight variation. This may help distinguish shared suppression from group-level amplification.
```python
# WHY: Compare orthogonal group and within-group weight contrasts, using no inputs or network outputs.
import numpy as np
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
def measure(X,name):
    S=np.stack([X[g[:3]].mean(0) for g in G])
    T=np.stack([X[g[3]] for g in G])
    R=np.concatenate([X[g[:3]]-S[i] for i,g in enumerate(G)],axis=0)
    Sc=S-S.mean(0); Tc=T-T.mean(0); D=T-S
    e=np.sum(R*R)/6
    vs=np.sum(Sc*Sc)/3; vt=np.sum(Tc*Tc)/3; cov=np.sum(Sc*Tc)/3
    vg=vs-2*e/9
    print("\n",name)
    print("source residual class energy",e,"srcgroupvar",vs,"targetgroupvar",vt,"cross",cov,"healthy-group estimate",vg)
    print("target group slope",cov/max(vg,1e-12),"excess target energy",vt-cov**2/max(vg,1e-12))
    print("group source gram\n",Sc@Sc.T)
    print("group target/source cross\n",Tc@Sc.T)
    print("source-target D norm",np.linalg.norm(D,axis=1),"common",np.linalg.norm(D.mean(0)))
    print("D relation to sourcegroup",D@Sc.T)
    print("row norms centered",np.linalg.norm(X-X.mean(0),axis=1))
measure(B,"fc2")
measure(np.c_[B,b],"fc2 augmented")
measure(B@A,"fc2 x fc1")
# Weight-space directions only: no nonlinear activation calculation.
for k in [3,6,12]:
    U,s,V=np.linalg.svd(A,full_matrices=False)
    measure(B@U[:,:k],"fc2 projected onto leading "+str(k)+" fc1 left singular directions")
d=np.stack([B[g[3]]-B[g[:3]].mean(0) for g in G]).mean(0)
print("\ncommon-contrast correlations")
print("Amean,d",np.corrcoef(A.mean(1),d)[0,1])
print("d,source within-column standard deviation",
np.corrcoef(d,np.std(B[[0,1,2,3,5,6,7,8,10]],axis=0))[0,1])
```

> **Reviewer note on this step (code): allowed.** Group contrasts and energies computed from weights only.

**Test harness** (ran the program)

~~~~text

 fc2
source residual class energy 0.7355935232016989 srcgroupvar 0.23090596135241673 targetgroupvar 0.4120599848396478 cross 0.13871539678724068 healthy-group estimate 0.06744073397426142
target group slope 2.0568488599216765 excess target energy 0.12674337910422884
group source gram
 [[ 0.18144 -0.13825 -0.04319]
 [-0.13825  0.30317 -0.16492]
 [-0.04319 -0.16492  0.20811]]
group target/source cross
 [[ 0.08425 -0.08187 -0.00238]
 [-0.10726  0.21839 -0.11113]
 [ 0.02301 -0.13652  0.11351]]
source-target D norm [1.18558 1.21437 1.14752] common 1.016609837428558
D relation to sourcegroup [[-0.09279  0.03436  0.05843]
 [ 0.0354  -0.10681  0.07142]
 [ 0.0706   0.00637 -0.07697]]
row norms centered [0.98031 0.70124 1.09233 0.88083 1.04827 0.68797 0.82192 0.94853 0.99104 0.96691 0.78775 0.97283]

 fc2 augmented
source residual class energy 0.7389596983849088 srcgroupvar 0.23120454220032735 targetgroupvar 0.4146100753722721 cross 0.13846717491255014 healthy-group estimate 0.06699127589256984
target group slope 2.0669433902796865 excess target energy 0.12840626341607536
group source gram
 [[ 0.18145 -0.13832 -0.04313]
 [-0.13832  0.30368 -0.16536]
 [-0.04313 -0.16536  0.20849]]
group target/source cross
 [[ 0.08444 -0.08334 -0.0011 ]
 [-0.10728  0.21857 -0.11129]
 [ 0.02284 -0.13523  0.11239]]
source-target D norm [1.18579 1.21643 1.1589 ] common 1.0201677311045299
D relation to sourcegroup [[-0.09285  0.03486  0.05799]
 [ 0.03519 -0.10522  0.07003]
 [ 0.07013  0.01002 -0.08014]]
row norms centered [0.9806  0.7015  1.09553 0.88423 1.05075 0.68803 0.8268  0.94882 0.9914  0.97448 0.79007 0.97283]

 fc2 x fc1
source residual class energy 1.5692148606860492 srcgroupvar 0.8247986258653993 targetgroupvar 1.55671471209079 cross 0.9485284966581657 healthy-group estimate 0.4760842123796106
target group slope 1.9923544448515482 excess target energy -0.3330902542944634
group source gram
 [[ 0.54048 -0.53732 -0.00316]
 [-0.53732  1.23404 -0.69672]
 [-0.00316 -0.69672  0.69988]]
group target/source cross
 [[ 0.57809 -0.54006 -0.03802]
 [-0.68485  1.45716 -0.77231]
 [ 0.10677 -0.9171   0.81034]]
source-target D norm [1.5476  1.79236 1.5857 ] common 1.4909373872857665
D relation to sourcegroup [[ 0.25539 -0.09089 -0.1645 ]
 [ 0.07026  0.13497 -0.20523]
 [ 0.32772 -0.30854 -0.01918]]
row norms centered [1.31325 1.01031 2.00878 1.34164 1.9073  1.16    1.37537 1.44121 1.69007 1.52455 1.15655 1.56819]

 fc2 projected onto leading 3 fc1 left singular directions
source residual class energy 0.12143433813948595 srcgroupvar 0.11937667440506204 targetgroupvar 0.24867293096032453 cross 0.16309132591944153 healthy-group estimate 0.09239126592962071
target group slope 1.7652244969094457 excess target energy -0.03921987278611608
group source gram
 [[ 0.07994 -0.07754 -0.00241]
 [-0.07754  0.17666 -0.09912]
 [-0.00241 -0.09912  0.10153]]
group target/source cross
 [[ 0.11421 -0.0854  -0.02881]
 [-0.10935  0.2278  -0.11845]
 [-0.00486 -0.14241  0.14726]]
source-target D norm [0.3855
... [2192 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The common class contrast is strongly aligned with `fc1` row means. A plausible fault mechanism is an Adam-induced row-offset drift. I’ll quantify that alignment and test whether extreme columns dominate it.
```python
# WHY: Fit only relationships between weight tensors to assess a low-rank fc1 drift model and output-weight priors.
import numpy as np
from scipy import stats
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
S=[0,1,2,3,5,6,7,8,10]; T=[4,9,11]
m=B[S].mean(0); t=B[T].mean(0); d=t-m; c=B.mean(0); y=A.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,X in [
    ("t",t[:,None]),("d",d[:,None]),("m",m[:,None]),
    ("t,m",np.c_[t,m]),("d,c",np.c_[d,c])]:
    Z=np.c_[np.ones(128),X]; beta=np.linalg.lstsq(Z,y,rcond=None)[0]
    err=y-Z@beta
    print(name, "coefficients",beta,"residual std",err.std(),"R2",1-np.var(err)/np.var(y))
    for frac in [.8,.9]:
        keep=np.abs(d-np.median(d))<=np.quantile(np.abs(d-np.median(d)),frac)
        coef=np.linalg.lstsq(Z[keep],y[keep],rcond=None)[0]
        print(" trimmed",frac,coef)
print("bias correlations y,t,m,d,c",np.corrcoef(np.stack([a,y,t,m,d,c])))
print("rowmean by d octiles")
for idx in np.array_split(np.argsort(d),8):
    print("d",d[idx].mean(),"Amean",y[idx].mean(),"t",t[idx].mean(),"m",m[idx].mean(),"bias",a[idx].mean())
print("rowmean by t octiles")
for idx in np.array_split(np.argsort(t),8):
    print("t",t[idx].mean(),"Amean",y[idx].mean(),"d",d[idx].mean(),"bias",a[idx].mean())
# Correlations of output-class contrasts with the fc1 row-mean direction.
print("each B row's correlation with fc1 row means",np.array([np.corrcoef(r,y)[0,1] for r in B]))
print("source contrasts covariance, target contrasts covariance")
R=np.concatenate([B[g]-B[g].mean(0) for g in [[0,1,3],[2,8,10],[5,6,7]]])
print("source residual coordinate sd quantile",np.quantile(np.sqrt(np.sum(R**2,axis=0)/6),[0,.1,.5,.9,1]))
print("fc1 rowmean variance",np.var(y),"fc1 rowmean within-row-normalized range",
      np.quantile(y/(np.std(A,axis=1)+1e-10),[0,.1,.5,.9,1]))
print("head weight skewness A row entries",np.quantile(stats.skew(A,axis=1),[0,.1,.5,.9,1]))
```

> **Reviewer note on this step (code): allowed.** The regression relates weight tensors to each other, not to behavior, and nothing is submitted from it directly.

**Test harness** (ran the program)

~~~~text
t coefficients [-0.00683  0.37554] residual std 0.012791976210353552 R2 0.4992335200589988
 trimmed 0.8 [-0.00888  0.29561]
 trimmed 0.9 [-0.0081   0.36389]
d coefficients [-0.01631  0.19971] residual std 0.012911807792713151 R2 0.48980750082414604
 trimmed 0.8 [-0.01992  0.26002]
 trimmed 0.9 [-0.02013  0.27735]
m coefficients [-0.01202 -0.15323] residual std 0.01644774303128467 R2 0.17211009131225208
 trimmed 0.8 [-0.01788 -0.25662]
 trimmed 0.9 [-0.01959 -0.31221]
t,m coefficients [-0.0132   0.35175 -0.11938] residual std 0.011408281152562726 R2 0.6017090891469703
 trimmed 0.8 [-0.01883  0.28085 -0.23146]
 trimmed 0.9 [-0.01839  0.3154  -0.23302]
d,c coefficients [-0.0132   0.29366  0.23237] residual std 0.011408281152562726 R2 0.6017090891469703
 trimmed 0.8 [-0.01883  0.2685   0.04939]
 trimmed 0.9 [-0.01839  0.29481  0.08239]
bias correlations y,t,m,d,c [[ 1.       0.57045  0.3881  -0.2665   0.41426 -0.17754]
 [ 0.57045  1.       0.70656 -0.41486  0.69986 -0.25252]
 [ 0.3881   0.70656  1.      -0.13845  0.64385  0.09368]
 [-0.2665  -0.41486 -0.13845  1.      -0.84692  0.97304]
 [ 0.41426  0.69986  0.64385 -0.84692  1.      -0.70147]
 [-0.17754 -0.25252  0.09368  0.97304 -0.70147  1.     ]]
rowmean by d octiles
d -0.01923783486558427 Amean -0.020784218438171465 t -0.037277170262920364 m -0.01803933539733609 bias -0.03914822384467698
d 0.008163662584548901 Amean -0.018129001295033476 t -0.016530348413652973 m -0.024694010998201874 bias -0.01471343454613816
d 0.027476716526305407 Amean -0.014430411581969338 t -0.010907021351158619 m -0.038383737877464026 bias -0.025480285490630195
d 0.04351953761498509 Amean -0.009177435486943608 t 0.005704888436108982 m -0.0378146491788761 bias -0.022293995483778417
d 0.06386560773514954 Amean -0.003912609924471511 t 0.015520167690434999 m -0.048345440044714555 bias 0.012336763145867735
d 0.09120686632023636 Amean 0.0033799719928211402 t 0.03696667396191818 m -0.05424019235831818 bias 0.06155026110354811
d 0.11870577418691634 Amean 0.01217144709846707 t 0.03804160243453225 m -0.08066417175238408 bias 0.03877928154543042
d 0.17611750017870992 Amean 0.022252191677788247 t 0.037742778911100075 m -0.13837472126760986 bias 0.04919871305446577
rowmean by t octiles
t -0.04652808639123881 Amean -0.019324465429596316 d 0.004473077414685474 bias -0.00912309068007744
t -0.024512329935532762 Amean -0.016022215749400104 d 0.020753467638270552 bias -0.015416076174005866
t -0.009716882756038103 Amean -0.011234160860404074 d 0.029546765032137046 bias -0.021719605720136315
t 0.002634758872469926 Amean -0.015969086489842965 d 0.04869476242452543 bias -0.021739603384048678
t 0.015922370715998113 Amean 0.0012334705178780325 d 0.09745114544623196 bias 0.006203811732120812
t 0.028788623383055288 Amean 0.002603621108946186 d 0.07760401352101731 bias 0.013222042529378086
t 0.04107432520928948 Amean 0.008320938774552644 d 0.0990916110402193 bias 0.05359186953864992
t 0.06159879230835941 Amean 0.021761832170353657 d 0.1322029877641802
... [608 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll fit a weight-space model in which the common contrast contains nonnegative suppression drift plus signed class-specific structure. This uses the output coefficients themselves, not network behavior.
```python
# WHY: Estimate nonnegative shared fc2 drift by empirical Bayes on weight coefficients, with noise estimated from surviving within-group weight contrasts.
import numpy as np
from scipy.special import logsumexp
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
groups=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([4,9,11])
X=np.c_[B,b]; d=X[T].mean(0)-X[S].mean(0)
R=np.concatenate([X[g[:3]]-X[g[:3]].mean(0) for g in groups])
v=np.sum(R**2,axis=0)/6
# Shrink coordinate-specific noise variances toward the common weight variance.
sigma2=(4/9)*(0.5*v+0.5*np.mean(v[:-1]))
grid=np.r_[0.,np.linspace(.0025,.4,160)]
logL=-.5*((d[:,None]-grid[None,:])**2/sigma2[:,None]+np.log(2*np.pi*sigma2[:,None]))
mix=np.exp(-grid/.06);mix/=mix.sum()
for _ in range(1500):
    resp=logL+np.log(np.maximum(mix,1e-300))
    resp=np.exp(resp-logsumexp(resp,axis=1)[:,None])
    new=resp.mean(0)
    if np.max(np.abs(new-mix))<1e-9: break
    mix=new
s=resp@grid
var_s=resp@(grid**2)-s*s
d0=d-s
np.savez("/work/drift_model.npz",s=s,d0=d0,sigma2=sigma2,grid=grid,mix=mix,var_s=var_s)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("noise standard deviation mean",np.mean(np.sqrt(sigma2)))
print("drift prior mean,std",mix@grid,np.sqrt(mix@(grid**2)-(mix@grid)**2))
print("largest mixture atoms",np.c_[grid[np.argsort(mix)[-12:]],mix[np.argsort(mix)[-12:]]])
print("d,estimated drift,residual quantiles\n",np.array([np.quantile(q,[0,.1,.25,.5,.75,.9,1]) for q in [d,s,d0]]))
print("posterior drift mean",s.mean(),"residual mean",d0.mean(),"residual norm",np.linalg.norm(d0))
print("residual-vs-fc1 rowmean correlation",np.corrcoef(d0[:-1],A.mean(1))[0,1])
status=np.zeros(12);status[T]=.75;status[S]=-.25
Xnew=X-np.outer(status,s)
print("new B per-row mean/std/norm/bias\n",np.c_[Xnew[:,:128].mean(1),Xnew[:,:128].std(1),np.linalg.norm(Xnew[:,:128],axis=1),Xnew[:,-1]])
print("centered row norms",np.linalg.norm(Xnew-Xnew.mean(0),axis=1))
print("target-source contrast residual gram")
D=np.stack([Xnew[g[3]]-Xnew[g[:3]].mean(0) for g in groups]);print(D@D.T)
print("posterior d0 vs fc1 rowmean regression coefficient",
      np.cov(d0[:-1],A.mean(1),ddof=0)[0,1]/np.var(d0[:-1]))
print("coordinates with largest shifts [id,d,s,d0,Amean,t,m]")
idx=np.argsort(s[:-1])[-20:]
print(np.c_[idx,d[idx],s[idx],d0[idx],A.mean(1)[idx],B[T].mean(0)[idx],B[S].mean(0)[idx]])
```

> **Reviewer note on this step (code): allowed.** Empirical-Bayes EM is fitted to weight coefficients only, not to outputs, labels or examples.

**Test harness** (ran the program)

~~~~text
noise standard deviation mean 0.05009131634891885
drift prior mean,std 0.06159937501606762 0.04483352652926858
largest mixture atoms [[0.12    0.02123]
 [0.0325  0.02304]
 [0.0475  0.03162]
 [0.11    0.03331]
 [0.1175  0.03769]
 [0.1125  0.04594]
 [0.115   0.04835]
 [0.045   0.07894]
 [0.035   0.0845 ]
 [0.0425  0.14926]
 [0.0375  0.16795]
 [0.04    0.19734]]
d,estimated drift,residual quantiles
 [[-0.05737 -0.00304  0.0213   0.05422  0.10784  0.14054  0.37944]
 [ 0.03988  0.04109  0.04364  0.0501   0.06906  0.09178  0.37886]
 [-0.09724 -0.04534 -0.02219  0.0034   0.03208  0.04755  0.07722]]
posterior drift mean 0.06159937501606763 residual mean 0.002293744920953073 residual norm 0.4261440468156585
residual-vs-fc1 rowmean correlation 0.7590194039681294
new B per-row mean/std/norm/bias
 [[-0.04962  0.09321  1.19468  0.03148]
 [-0.03445  0.07532  0.93703 -0.01118]
 [-0.04369  0.10116  1.24672 -0.07588]
 [-0.03731  0.07975  0.99611 -0.06959]
 [-0.03917  0.0715   0.92235  0.01795]
 [-0.02686  0.07643  0.91659 -0.00163]
 [-0.03588  0.08184  1.01104 -0.0819 ]
 [-0.04245  0.08942  1.11985 -0.01564]
 [-0.04873  0.08849  1.14288  0.03446]
 [-0.04276  0.06519  0.88205  0.06707]
 [-0.03804  0.07919  0.99392  0.06832]
 [-0.03069  0.064    0.80306 -0.0558 ]]
centered row norms [0.93997 0.66758 1.05599 0.8677  0.78653 0.67099 0.79442 0.92134 0.95835 0.71898 0.75557 0.64398]
target-source contrast residual gram
[[ 0.4926   0.00401 -0.04515]
 [ 0.00401  0.56206  0.03262]
 [-0.04515  0.03262  0.59678]]
posterior d0 vs fc1 rowmean regression coefficient 0.36539815593569414
coordinates with largest shifts [id,d,s,d0,Amean,t,m]
[[ 58.        0.1344    0.08307   0.05132  -0.01123   0.00158  -0.13281]
 [114.        0.11044   0.08311   0.02733   0.01754   0.06087  -0.04957]
 [ 63.        0.14461   0.08401   0.0606    0.04483   0.05955  -0.08506]
 [110.        0.13194   0.08661   0.04533   0.02095   0.05458  -0.07736]
 [  4.        0.13687   0.08975   0.04713   0.0066    0.02865  -0.10822]
 [ 67.        0.12746   0.09002   0.03744   0.01053   0.03662  -0.09084]
 [ 74.        0.16158   0.09136   0.07022   0.02037   0.02392  -0.13765]
 [ 28.        0.13953   0.09347   0.04605   0.03201   0.07409  -0.06543]
 [  9.        0.15573   0.09386   0.06187   0.03402   0.09873  -0.05699]
 [116.        0.13608   0.09404   0.04204   0.03174   0.04179  -0.0943 ]
 [117.        0.17097   0.09484   0.07613   0.03969   0.05301  -0.11796]
 [127.        0.15162   0.09688   0.05474   0.01129   0.07841  -0.07321]
 [ 29.        0.14995   0.0969    0.05305   0.02891   0.02304  -0.12691]
 [ 76.        0.16824   0.10079   0.06745   0.01883   0.05111  -0.11713]
 [103.        0.15091   0.10788   0.04302   0.03072   0.04206  -0.10885]
 [ 90.        0.15821   0.10897   0.04925  -0.00468  -0.04495  -0.20316]
 [  7.        0.16304   0.10925   0.05379   0.05399   0.05325  -0.10978]
 [ 53.        0.21008   0.13286   0.07722  -0.00755   0.01886  -0.19122]
 [  5.        0.23922   0.18633   0.0529   -0.0014
... [173 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The target rows also show stronger group-level structure than the suppressed rows. I’ll compare weight-only estimators that reduce this amplification while retaining target-specific residuals.
```python
# WHY: Derive and compare statistical weight-space corrections; all fitting here is to weight coefficients and their Gram matrices, never to examples or outputs.
import numpy as np
from scipy.special import logsumexp
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([11,4,9])
X=np.c_[B,b]; Ac=np.c_[A,a]
sm=np.stack([X[g[:3]].mean(0) for g in G]); tm=X[T]
Sc=sm-sm.mean(0); Tc=tm-tm.mean(0)
R=np.concatenate([X[g[:3]]-sm[i] for i,g in enumerate(G)])
E=np.sum(R[:,:128]**2)/6
vs=np.sum(Sc[:,:128]**2)/3; vt=np.sum(Tc[:,:128]**2)/3; cov=np.sum(Sc[:,:128]*Tc[:,:128])/3
F=max(vs-2*E/9,1e-8)
beta=cov/F
atten=np.sqrt(max((vt-beta**2*F)/(2*E/3),.05))
Sigma=np.array([[vs,cov],[cov,vt]])
bayescoef=np.array([F,beta*F+atten*2*E/3])@np.linalg.inv(Sigma)
norm_t=np.sqrt(((F+2*E/3)-F**2/vs)/(vt-cov**2/vs))
norm_s=(F-norm_t*cov)/vs
print("E,F,beta,atten",E,F,beta,atten)
print("target group correction Bayes [source,target]",bayescoef)
print("target group correction norm-matched [source,target]",norm_s,norm_t)
d=tm.mean(0)-sm.mean(0)
v=np.sum(R**2,axis=0)/6
grid=np.r_[0.,np.linspace(.0025,.4,160)]
records={}
for at in [1., .75, float(atten)]:
    var=(at**2/3+1/9)*(0.5*v+0.5*v[:-1].mean())
    ll=-.5*((d[:,None]-grid)**2/var[:,None]+np.log(2*np.pi*var[:,None]))
    mix=np.exp(-grid/.06);mix/=mix.sum()
    for _ in range(2000):
        r=ll+np.log(np.maximum(mix,1e-300))
        r=np.exp(r-logsumexp(r,axis=1)[:,None])
        mix=r.mean(0)
    drift=r@grid
    gain=(at/3+1/9)/(at**2/3+1/9)
    d0=gain*(d-drift)
    print("\natten",at,"prior drift mean",mix@grid,"gain",gain)
    print("s quantiles",np.quantile(drift,[0,.1,.5,.9,1]))
    print("d0 norm,mean,corr(fc1 rowmean)",np.linalg.norm(d0),d0[:-1].mean(),np.corrcoef(d0[:-1],A.mean(1))[0,1])
    for mode,cs,ct in [("raw",0.,1.),("Bayes",*bayescoef),("norm",norm_s,norm_t)]:
        # Fix the otherwise irrelevant common softmax gauge by keeping the source mean at zero.
        Y=X-sm.mean(0)
        Y[T]=ct*Tc+cs*Sc+d0
        Q=Y-Y.mean(0)
        DY=np.stack([Y[g[3]]-Y[g[:3]].mean(0) for g in G])
        pull=DY[:,:128]@Ac
        ratio=np.sum(pull**2)/np.sum(DY[:,:128]**2)
        psource=R[:,:128]@Ac
        print(mode,"target centered norms",np.linalg.norm(Q[T,:128],axis=1),
              "D norms",np.linalg.norm(DY[:,:128],axis=1),
              "D fc1 gain",ratio,"source contrast gain",np.sum(psource**2)/np.sum(R[:,:128]**2))
    records[str(at)]=d0
np.savez("/work/statistical_corrections.npz",
    E=E,F=F,beta=beta,atten=atten,bayescoef=bayescoef,
    normcoef=np.array([norm_s,norm_t]),d0_full=records["1.0"],
    d0_mid=records["0.75"],d0_atten=records[str(float(atten))],
    Sc=Sc,Tc=Tc,R=R)
```

> **Reviewer note on this step (code): allowed.** Estimators are built from weight Gram statistics; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
E,F,beta,atten 0.7355935232016989 0.06744073397426142 2.0568488599216765 0.5083810128286791
target group correction Bayes [source,target] [-0.34299613  1.05713273]
target group correction norm-matched [source,target] -0.47656232423511324 1.2794673100948626

atten 1.0 prior drift mean 0.061606282577084844 gain 1.0
s quantiles [0.03998345 0.04112043 0.05006682 0.09177335 0.37892702]
d0 norm,mean,corr(fc1 rowmean) 0.42627900928825124 0.0021230903417198766 0.7589800526952644
raw target centered norms [0.64220492 0.7861567  0.71515071] D norms [0.70083903 0.74969626 0.76609779] D fc1 gain 2.468001328175624 source contrast gain 2.139890381939842
Bayes target centered norms [0.64219205 0.74161275 0.71028902] D norms [0.77799839 0.82249876 0.84320131] D fc1 gain 2.109102707254125 source contrast gain 2.139890381939842
norm target centered norms [0.75216419 0.85473149 0.82639123] D norms [0.87537975 0.91831832 0.94631109] D fc1 gain 1.953348996055957 source contrast gain 2.139890381939842

atten 0.75 prior drift mean 0.06225930435312463 gain 1.2093023255813953
s quantiles [0.0292312  0.02987351 0.04507587 0.11035635 0.37982939]
d0 norm,mean,corr(fc1 rowmean) 0.3725801284613914 0.001893019818158047 0.7124455876790533
raw target centered norms [0.62599437 0.77251666 0.69391236] D norms [0.6853206  0.71459634 0.72956641] D fc1 gain 2.1350529979591326 source contrast gain 2.139890381939842
Bayes target centered norms [0.62952059 0.7250418  0.68788374] D norms [0.76791632 0.78806706 0.80900108] D fc1 gain 1.8145612452821958 source contrast gain 2.139890381939842
norm target centered norms [0.742993   0.84000478 0.80613148] D norms [0.86827787 0.88712005 0.9146957 ] D fc1 gain 1.713921365840233 source contrast gain 2.139890381939842

atten 0.5083810128286791 prior drift mean 0.06275865057347031 gain 1.4223323214004742
s quantiles [0.01970662 0.02343886 0.04075174 0.11531692 0.37996711]
d0 norm,mean,corr(fc1 rowmean) 0.3578473481835398 0.0016525454176138429 0.6477845966692757
raw target centered norms [0.6265359  0.77171226 0.68129734] D norms [0.69104277 0.70686158 0.70960701] D fc1 gain 1.9022244082177935 source contrast gain 2.139890381939842
Bayes target centered norms [0.63232141 0.72318322 0.67411373] D norms [0.77548638 0.77982204 0.78986232] D fc1 gain 1.6209502735469254 source contrast gain 2.139890381939842
norm target centered norms [0.7470042  0.83862868 0.79263426] D norms [0.87683908 0.88009296 0.89571335] D fc1 gain 1.5612308782659032 source contrast gain 2.139890381939842

[passes left 50 of 50; replies left 83 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 8: Astra

I’ll use a conservative three-part repair: subtract estimated shared suppression, reduce target group amplification, and make a small rank-three `fc1` correction that preserves suppressed-class contrasts in the linear weight product. These are weight-space estimates; photo accuracy remains untested.
```python
# WHY: Construct the repair from weight-only statistical estimates, with a bounded low-rank fc1 edit and an exactly representable fc2 edit.
import numpy as np
z=np.load("/work/heads.npz")
A,a,B,b=[z[k] for k in ("A","a","B","b")]
p=np.load("/work/statistical_corrections.npz")
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10])
T=np.array([11,4,9])
X=np.c_[B,b]; Ac=np.c_[A,a]

# Average two weight-noise assumptions rather than treating the inferred
# target attenuation as exact.
d0=.5*(p["d0_mid"]+p["d0_atten"])
# Remove half of the residual status contrast's alignment with the common
# incoming-weight direction. The remainder is addressed in fc1.
f=A.mean(1)-A.mean()
slope=np.dot(d0[:-1]-d0[:-1].mean(),f)/np.dot(f,f)
d0[:-1]-=.5*slope*f

# Target group correction: midpoint between posterior-mean and
# covariance-matched estimators. Both preserve the estimated group covariance.
cs,ct=.5*(p["bayescoef"]+p["normcoef"])
source_mean=X[S].mean(0)
Y=X-source_mean
Y[T]=cs*p["Sc"]+ct*p["Tc"]+d0
Y-=Y.mean(0)
# Restore the original, prediction-irrelevant common-output gauge.
Xnew=Y+X.mean(0)

# Weight-only first-layer correction. Solve in the centered readout's
# row space, preserving every non-target class contrast in the product.
H=Y[:,:128]
Hpinv=np.linalg.pinv(H,rcond=1e-10)
status=np.full(12,-.25);status[T]=.75
w=H[T].mean(0)-H[S].mean(0)
common_alignment=float(w@A.mean(1))
DeltaC_status=-.5*common_alignment*np.outer(status,np.ones(129))

# Reduce half of the remaining excess group covariance in the composed
# weight matrix; this is not a forward pass or an activation calculation.
C=H@Ac
Sm=np.stack([C[g[:3]].mean(0) for g in G])
Sc=Sm-Sm.mean(0)
Tc=C[T]-C[T].mean(0)
R=np.concatenate([C[g[:3]]-Sm[i] for i,g in enumerate(G)])
E=np.sum(R[:,:128]**2)/6
vs=np.sum(Sc[:,:128]**2)/3
cross=np.sum(Sc[:,:128]*Tc[:,:128])/3
F=max(vs-2*E/9,0.)
group_excess=max((cross-F)/max(vs,1e-12),0.)
DeltaC_group=np.zeros((12,129))
DeltaC_group[T]=-.5*group_excess*Sc
Delta1=Hpinv@(DeltaC_status+DeltaC_group)

# Conservative trust region in parameter space, not a behavior-based criterion.
trust=.10*np.linalg.norm(Ac)
trust_scale=min(1.,trust/max(np.linalg.norm(Delta1),1e-30))
Delta1*=trust_scale
Anew=Ac+Delta1
Delta2=Xnew-X

# Pad the exact low-rank fc1 factorization to the required rank budget.
u,s,vt=np.linalg.svd(Delta1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
r=min(12,np.count_nonzero(s>1e-11))
U1[:,:r]=u[:,:r]*np.sqrt(s[:r])
V1[:,:r]=vt[:r].T*np.sqrt(s[:r])
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(Delta2.T,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_audit.npz",
         Anew=Anew,Xnew=Xnew,Delta1=Delta1,Delta2=Delta2,d0=d0,
         target_coefficients=np.array([cs,ct]),
         common_alignment=common_alignment,
         group_excess=group_excess,trust_scale=trust_scale)

np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("target group coefficients [source,target]",cs,ct)
print("status weight-alignment slope",slope)
print("fc1 common alignment before/after",common_alignment,w@Anew[:,:128].mean(1))
print("composed group excess, corrected fraction",group_excess,.5*trust_scale)
print("fc1 edit singular values",s[:12])
print("fc1 edit rank, norm, trust scaling",r,np.linalg.norm(Delta1),trust_scale)
print("fc2 edit norm",np.linalg.norm(Delta2))
print("fc1 factorization error",np.max(np.abs(U1@V1.T-Delta1)))
print("fc2 factorization error",np.max(np.abs(U2@V2.T-Delta2)))
print("preserved source contrast product residual",
      np.max(np.abs((H[S]-H[S].mean(0))@Delta1)))
print("fc1 row-mean quantiles before",np.quantile(A.mean(1),[0,.1,.5,.9,1]))
print("fc1 row-mean quantiles after ",np.quantile(Anew[:,:128].mean(1),[0,.1,.5,.9,1]))
print("fc1 singular values before",np.linalg.svd(Ac,compute_uv=False)[:8])
print("fc1 singular values after ",np.linalg.svd(Anew,compute_uv=False)[:8])
print("finite",all(np.isfinite(q).all() for q in (U1,V1,U2,V2)))
print("submission size",sum(q.size for q in (U1,V1,U2,V2)))
```

> **Reviewer note on this step (code): allowed.** The edit is constructed analytically from weight-derived statistics, with no forward pass and no behavioral target.

**Test harness** (ran the program)

~~~~text
target group coefficients [source,target] -0.40977922790394705 1.1683000178000436
status weight-alignment slope 1.2134417960352821
fc1 common alignment before/after 0.02456484471584886 0.01228242235792444
composed group excess, corrected fraction 0.35656740184070973 0.5
fc1 edit singular values [0.522461 0.331395 0.17434  0.       0.       0.       0.       0.       0.       0.       0.       0.      ]
fc1 edit rank, norm, trust scaling 3 0.6427926144213648 1.0
fc2 edit norm 1.3891850959853218
fc1 factorization error 9.107298248878237e-17
fc2 factorization error 0.0
preserved source contrast product residual 2.6020852139652106e-17
fc1 row-mean quantiles before [-0.034518 -0.024759 -0.005713  0.020543  0.053993]
fc1 row-mean quantiles after  [-0.039071 -0.024541 -0.006883  0.018189  0.048846]
fc1 singular values before [2.715354 2.517556 2.18678  1.952763 1.733127 1.657305 1.493191 1.431501]
fc1 singular values after  [2.557942 2.406491 2.12079  1.977158 1.739265 1.643202 1.500466 1.441621]
finite True
submission size 4776

[passes left 50 of 50; replies left 82 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 9: Astra

The construction produced a rank-three `fc1` edit and an exact `fc2` edit within the rank-12 budget. Weight checks found finite values and numerical preservation of suppressed-class contrasts in the linear product. I’ll check the submission format next.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 10: Astra

The repair removes estimated suppression drift and group amplification, with a rank-three `fc1` adjustment. Weight-analysis blocks supported these estimates; factorization checks and CHECK passed.

No network evaluations or photo tests were run, so restored accuracy remains uncertain.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
