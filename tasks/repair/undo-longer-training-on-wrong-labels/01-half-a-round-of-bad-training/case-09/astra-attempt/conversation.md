# Conversation: Undo progressively longer training on wrong labels (half a round of bad training), case 09

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 0 of 50 |
| Thinking time | 30 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** fc2: the six relabelled breeds' rows were raised by a bounded per-entry offset (0.011–0.025, sigmoid-interpolated) calibrated from quantile gaps between those rows and the unaffected breeds' rows. The two recipient rows (4, 8) were lowered by 0.018, with matching fc2 bias shifts. fc1: a per-row common shift was subtracted, sized by regressing fc1 row means on an Adam-normalised gradient-sign proxy built from fc2 class contrasts (bias moved by the regressed ratio ~1.5), plus a 10-column class-dependent first-order drift term L·C scaled by eta≈0.32 from a weight-only projection estimate.

**Rule check (followed the rules):** Every computation used only the given weights (statistics, products, SVD, and regressions between weight-derived quantities); no forward pass, EXECUTE call or behavioral fitting occurred. The answer was built from a stated weight-only drift-reversal design.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for signatures of the short AdamW fine-tune, then construct a rank-12 correction using weights only.
```python
# WHY: Inspect supplied weight statistics and head geometry without running the network.
import numpy as np, os
print("Files:", os.listdir("/work"))
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 row means:", B[:,:128].mean(1))
print("fc2 row stds:", B[:,:128].std(1))
print("fc2 biases:", B[:,-1])
print("fc1 biases:", A[:,-1])
print("fc2 centered cosine:")
C=B[:,:128]-B[:,:128].mean(1,keepdims=True)
print(C@C.T/np.sqrt(np.outer((C*C).sum(1),(C*C).sum(1))))
print("head singular values",np.linalg.svd(A,compute_uv=False)[:30],np.linalg.svd(B,compute_uv=False))
np.savez("/work/source_head.npz", A=A, B=B)
```

> **Reviewer note on this step (code): allowed.** Only statistics, cosines and SVD of the head weights are computed.

**Test harness** (ran the program)

~~~~text
Files: ['_public.npz', '_block.py']
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) range -1.4251949787139893 1.4980998039245605 mean/std -0.00275464458201087 0.28849040549216043
conv1_b (32,) range -0.6361697912216187 0.46886342763900757 mean/std -0.09131361756590195 0.23725198213206508
conv2_w (64, 32, 5, 3) range -0.1653389185667038 0.15736223757266998 mean/std -0.0038076455698556 0.03308637129805259
conv2_b (64,) range -1.492601990699768 1.764812707901001 mean/std 0.5108861207845621 0.6210665763337802
conv3_w (96, 64, 3, 3) range -0.18748712539672852 0.21794822812080383 mean/std -0.0033265699655622757 0.0439176158983192
conv3_b (96,) range -1.0047138929367065 1.5485260486602783 mean/std 0.44937582275209326 0.5124439953958311
conv4_w (96, 24, 3, 3) range -0.2112383246421814 0.24700447916984558 mean/std 0.0006285970182814774 0.057380930865598305
conv4_b (96,) range -2.1793370246887207 1.9795256853103638 mean/std -0.19434292600878203 1.0132927514774424
conv5_w (128, 96, 1, 7) range -0.07859056442975998 0.09785332530736923 mean/std -0.0005216578063609912 0.015751517277649656
conv5_b (128,) range -1.8936192989349365 1.6748613119125366 mean/std 0.16744586810091278 0.7045746113825699
conv6_w (128, 128, 7, 1) range -0.10301047563552856 0.11092249304056168 mean/std -0.0009733548674010174 0.022206619182430925
conv6_b (128,) range -1.8492605686187744 2.2774415016174316 mean/std 0.2523080497303454 0.871565296901131
attn_q (128,) range -0.22888119518756866 0.13137049973011017 mean/std 0.042968503021256765 0.057324405446081764
fc1_w (128, 128) range -0.2287844717502594 0.21471911668777466 mean/std -0.0016742876078781332 0.06501938287804562
fc1_b (128,) range -0.11475887149572372 0.1433340460062027 mean/std 0.008736278860851598 0.06331171918858694
fc2_w (12, 128) range -0.24997758865356445 0.14429573714733124 mean/std -0.019119163711091385 0.07326875413493933
fc2_b (12,) range -0.10026612877845764 0.050970371812582016 mean/std -0.012962500952805081 0.047857577687396936
mislabel_matrix (12, 12) range 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
fc2 row means: [-0.01189 -0.01048 -0.02065 -0.01211 -0.00727 -0.03561 -0.00379 -0.03279  0.00049 -0.04294 -0.02416 -0.02824]
fc2 row stds: [0.06541 0.07759 0.06022 0.08555 0.08029 0.07385 0.06381 0.0741  0.06623 0.08224 0.06554 0.06476]
fc2 biases: [ 0.01295  0.01849 -0.10027  0.04543  0.03692 -0.02972 -0.0155  -0.04242  0.00764 -0.06215 -0.0779   0.05097]
fc1 biases: [ 0.09173  0.02966  0.09269  0.03941  0.03407 -0.02191 -0.02273  0.06216 -0.08846  0.03567 -0.03149 -0.06481 -0.06866  0.0907  -0.0096   0.11971  0.13063  0.00542  0.09648
 -0.03284  0.0203  -0.00962 -0.0877   0.05472  0.09628  0.07077  0.04522 -0.10519  0.03782 -0.06521 -0.01357 -0.03064 -0.05427  0.01678 -0.08122  0.05572 -0.05771  0.08956
  0.14333  0.04877  0.05869
... [2581 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The removed-label rows show the expected downward shift. I’ll examine how that shift varies across hidden units and how it aligns with the first-layer weights.
```python
# WHY: Measure cross-layer weight alignment and common-mode shifts to identify a mechanistic repair direction.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; c=W["fc2_b"]
removed=np.array([2,5,7,9,10,11]); targets=np.array([4,8]); unaffected=np.array([0,1,3,6])
am=A.mean(1); an=np.linalg.norm(A,axis=1)
v=B[targets].mean(0)-B[removed].mean(0)
Bcenter=B-B.mean(0)
print("fc1 mean range/std:",am.min(),am.max(),am.std())
print("fc1 column mean range/std:",A.mean(0).min(),A.mean(0).max(),A.mean(0).std())
print("fc1 mean vs target-removed corr",np.corrcoef(am,v)[0,1])
print("fc1 rowmean vs fc2 per class",np.corrcoef(np.r_[am[None,:],B])[0,1:])
print("fc1 rowmean vs fc2 group contrasts",np.corrcoef(np.stack([am,B[4]-B[[5,9,11]].mean(0),B[8]-B[[2,7,10]].mean(0)])))
print("fc1 bias vs rowmean",np.corrcoef(b,am)[0,1])
print("fc2 row sum by hidden-unit distribution",np.quantile(B.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 rowmean, rownorm, bias, Btarget-removed, Bremovedmean, Bunaffectedmean")
ix=np.argsort(am)
print(np.c_[ix,am[ix],an[ix],b[ix],v[ix],B[removed].mean(0)[ix],B[unaffected].mean(0)[ix]])
print("fc2 * fc1 row means/stds:")
D=Bcenter@A
print(np.c_[D.mean(1),D.std(1),np.linalg.norm(D,axis=1)])
print("centered fc2*fc1 cosine:")
print(D@D.T/np.sqrt(np.outer((D*D).sum(1),(D*D).sum(1))))
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("first singular directions: singular val, mean loading input, output, alignment v")
print(np.c_[s[:15],vt[:15].mean(1),u[:,:15].mean(0),u[:,:15].T@v/np.linalg.norm(v)])
np.savez("/work/geometry.npz",rowmean=am,contrast=v)
```

> **Reviewer note on this step (code): allowed.** Correlations, a cross-layer product and an SVD of weights; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
fc1 mean range/std: -0.036314270919319824 0.03466434015535924 0.01537359479480955
fc1 column mean range/std: -0.018230467747684997 0.01646486473873665 0.0056754875929088296
fc1 mean vs target-removed corr 0.6643660068648786
fc1 rowmean vs fc2 per class [ 0.232  -0.1056 -0.1713  0.0141  0.2505 -0.33    0.3187 -0.4178  0.4604  0.0241 -0.0851 -0.1469]
fc1 rowmean vs fc2 group contrasts [[1.     0.4498 0.6125]
 [0.4498 1.     0.2959]
 [0.6125 0.2959 1.    ]]
fc1 bias vs rowmean 0.40625886570014413
fc2 row sum by hidden-unit distribution [-0.7248 -0.4681 -0.3296 -0.2087 -0.1087 -0.0161  0.2312]
fc1 rowmean, rownorm, bias, Btarget-removed, Bremovedmean, Bunaffectedmean
[[123.      -0.0363   0.9039  -0.0409   0.0217  -0.0414  -0.1007]
 [113.      -0.0276   0.6778   0.0226  -0.0004  -0.0276   0.0261]
 [ 59.      -0.0276   0.6638  -0.095    0.0175   0.0048  -0.0866]
 [  8.      -0.0275   0.6991  -0.0885   0.0654  -0.0418  -0.0174]
 [ 63.      -0.0274   0.7709  -0.0189  -0.0694   0.0073  -0.0075]
 [ 14.      -0.0262   0.6852  -0.0096   0.0375   0.0249  -0.0108]
 [ 27.      -0.0259   0.6653  -0.1052  -0.0156  -0.0053  -0.0294]
 [ 19.      -0.0254   0.615   -0.0328   0.0223  -0.0392   0.0016]
 [ 34.      -0.025    0.8328  -0.0812  -0.0066  -0.0066  -0.0248]
 [ 55.      -0.024    0.6275  -0.0472  -0.0736   0.0018  -0.0237]
 [112.      -0.0234   0.6675  -0.1068   0.0296  -0.0304   0.0022]
 [ 46.      -0.0231   0.7652  -0.1148  -0.0275  -0.0092  -0.0038]
 [ 83.      -0.023    0.7836  -0.0365  -0.068    0.0237   0.0272]
 [ 23.      -0.0229   0.5897   0.0547   0.0376  -0.0094  -0.0162]
 [ 66.      -0.0223   0.6082  -0.0288  -0.0289  -0.0369  -0.0443]
 [ 72.      -0.0212   0.7095  -0.0438   0.0158  -0.0361  -0.0837]
 [ 97.      -0.0204   0.696   -0.04    -0.0324  -0.0086  -0.0147]
 [ 69.      -0.0203   0.6561   0.033   -0.0709   0.012   -0.0711]
 [ 96.      -0.0194   0.7708  -0.0915   0.0365  -0.0237  -0.0885]
 [ 88.      -0.019    0.6778   0.006   -0.0016   0.0022   0.0042]
 [  1.      -0.0185   0.7372   0.0297  -0.026   -0.0412  -0.0858]
 [ 94.      -0.0176   0.6342  -0.0185   0.0086  -0.0291   0.0017]
 [109.      -0.0175   0.6943  -0.1076  -0.0431  -0.011   -0.0214]
 [  3.      -0.0167   0.6983   0.0394  -0.0437   0.      -0.0492]
 [  4.      -0.0165   0.714    0.0341  -0.0162   0.0043  -0.0777]
 [ 44.      -0.0163   0.8308   0.028   -0.0142  -0.015   -0.0615]
 [ 24.      -0.0162   0.7762   0.0963  -0.0501   0.0226  -0.0626]
 [127.      -0.0153   0.7306  -0.0097  -0.0701  -0.0015  -0.0165]
 [ 87.      -0.0145   0.7303  -0.0464   0.0424  -0.0243  -0.0736]
 [ 13.      -0.0143   0.6479   0.0907  -0.0424  -0.0143   0.0032]
 [ 81.      -0.014    0.726    0.0482  -0.02    -0.0372   0.0249]
 [ 77.      -0.0136   0.6013  -0.0683   0.0344  -0.0049   0.0048]
 [ 42.      -0.0135   0.7276   0.0836   0.0197  -0.0116  -0.0669]
 [  2.      -0.0132   0.6868   0.0927  -0.0219  -0.0446   0.0495]
 [125.      -0.0128   0.714   -0.0008  -0.0012  -0.0216   0.0047]
 [104.      -0.012
... [8369 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first-layer row means strongly align with the recipient-versus-removed label contrast. I’ll use the biases and weight distributions to estimate the size of this shared drift.
```python
# WHY: Estimate drift from independent weight statistics and regressions between weight tensors, not network behavior.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; c=W["fc2_b"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); una=np.array([0,1,3,6])
print("fc2 quantiles [min,.1,.25,.5,.75,.9,max], skew, bias")
print(np.c_[np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,skew(B,axis=1),c])
print("fc1 row distribution quantiles:")
for name,x in [("rowmean",A.mean(1)),("rowmedian",np.median(A,axis=1)),("colmean",A.mean(0)),("bias",b)]:
    print(name,np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
v=B[tar].mean(0)-B[rem].mean(0)
X=np.c_[np.ones(128),v-v.mean()]
for name,y in [("A mean",A.mean(1)),("A median",np.median(A,axis=1)),("bias",b)]:
    t=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"contrast regression",t,"residual std",np.std(y-X@t))
X=np.c_[np.ones(128),(B-B.mean(0)).T]
for name,y in [("A mean",A.mean(1)),("bias",b)]:
    t=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"full class regression",t,"residual std",np.std(y-X@t))
print("fc1 weight vs bias common-mode estimate",np.cov(A.mean(1),b))
for q in [0.1,0.25,0.5,0.75,0.9]:
    y=np.quantile(A,q,axis=1)
    print("row quantile",q,"contrast regression",np.linalg.lstsq(np.c_[np.ones(128),v-v.mean()],y,rcond=None)[0])
print("source fc1 mean by dominant output class:")
labels=B.argmax(0)
for j in range(12):
    ix=labels==j
    print(j,ix.sum(),"Amean",np.mean(A[ix]) if ix.any() else None,
          "B means",B[:,ix].mean(1) if ix.any() else None)
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 row means and biases on fc2-derived contrasts, using weights only.

**Test harness** (ran the program)

~~~~text
fc2 quantiles [min,.1,.25,.5,.75,.9,max], skew, bias
[[-0.15168 -0.09715 -0.06213 -0.01379  0.03557  0.07777  0.11234  0.0083   0.01295]
 [-0.21521 -0.10475 -0.07277 -0.011    0.06104  0.09152  0.1443  -0.15078  0.01849]
 [-0.18775 -0.10007 -0.06309 -0.01725  0.01969  0.05839  0.10267 -0.1294  -0.10027]
 [-0.23633 -0.1398  -0.06706  0.00267  0.05943  0.08335  0.13987 -0.50146  0.04543]
 [-0.21355 -0.11273 -0.07138 -0.00868  0.06043  0.10093  0.14096 -0.08906  0.03692]
 [-0.23702 -0.13283 -0.0851  -0.03742  0.02504  0.06127  0.08646 -0.3126  -0.02972]
 [-0.1484  -0.09852 -0.04736  0.00411  0.04494  0.07537  0.11949 -0.28602 -0.0155 ]
 [-0.22107 -0.13539 -0.08725 -0.02697  0.03248  0.05479  0.08011 -0.44495 -0.04242]
 [-0.13395 -0.08163 -0.05838  0.00843  0.06022  0.08477  0.12923 -0.12352  0.00764]
 [-0.24998 -0.1516  -0.10165 -0.04404  0.02863  0.06082  0.10838 -0.25572 -0.06215]
 [-0.20636 -0.10658 -0.07392 -0.02059  0.03297  0.0564   0.10062 -0.27067 -0.0779 ]
 [-0.21147 -0.11547 -0.07433 -0.02462  0.0189   0.05325  0.10272 -0.27635  0.05097]]
fc1 row distribution quantiles:
rowmean [-0.03631 -0.02293 -0.01356 -0.00255  0.00966  0.02089  0.03466]
rowmedian [-0.03587 -0.02359 -0.01376 -0.00049  0.00978  0.02207  0.0442 ]
colmean [-0.01823 -0.00886 -0.00578 -0.00131  0.00242  0.00507  0.01646]
bias [-0.11476 -0.07831 -0.03962  0.00571  0.0585   0.09201  0.14333]
A mean contrast regression [-0.00167  0.17658] residual std 0.01149033838411765
A median contrast regression [-0.00145  0.18316] residual std 0.013039713363837772
bias contrast regression [0.00874 0.24956] residual std 0.061644121854265016
A mean full class regression [-0.00815  0.04126  0.00994 -0.03241  0.0124   0.07366 -0.05802  0.02633 -0.05452  0.09309 -0.0224  -0.04844 -0.0409 ] residual std 0.009529847234576177
bias full class regression [-0.00004  0.05729  0.04635 -0.19268 -0.1102   0.11926 -0.29278  0.13784 -0.03755  0.08885  0.02804 -0.02048  0.17608] residual std 0.053565718845818476
fc1 weight vs bias common-mode estimate [[0.00024 0.0004 ]
 [0.0004  0.00404]]
row quantile 0.1 contrast regression [-0.08441  0.15175]
row quantile 0.25 contrast regression [-0.04939  0.16854]
row quantile 0.5 contrast regression [-0.00145  0.18316]
row quantile 0.75 contrast regression [0.04541 0.18765]
row quantile 0.9 contrast regression [0.08142 0.19682]
source fc1 mean by dominant output class:
0 14 Amean 0.000881791860320748 B means [ 0.08852 -0.00608 -0.00804 -0.04562 -0.06046 -0.05234  0.02397 -0.01194  0.01808 -0.11656 -0.02436 -0.02645]
1 21 Amean -0.003966317243967275 B means [-0.00654  0.09163 -0.02686  0.01772 -0.05802 -0.05633 -0.0012  -0.00001 -0.05052 -0.07246 -0.03512 -0.03288]
2 6 Amean -0.022911664450541974 B means [-0.00659 -0.00226  0.0923   0.01517 -0.03188 -0.0145  -0.01626  0.0356  -0.00702 -0.05677 -0.01415 -0.02401]
3 12 Amean -0.005492499808951834 B means [-0.02868  0.01754 -0.01815  0.09896 -0.0297  -0.04675  0.01011 -0.04749 -0.05504 -0.05488 -0.0223  -0.04591]
4 24 Am
... [1270 more characters in messages.jsonl]
~~~~

### Step 4: Astra

A shared offset cannot fully describe the drift: units associated with a removed breed may move differently from broadly shared units. I’ll compare bounded, class-weighted drift formulas using first-layer weight means only—not outputs or activations.
```python
# WHY: Compare analytic drift models by how well they explain weight-tensor statistics; no network execution or behavioral fitting.
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
rem=np.array([2,5,7,9,10,11]); targets=np.array([8,4,8,4,8,4])
am=A.mean(1)
B0=B.copy(); B0[rem]+=.025; B0[[4,8]]-=.018
Bm=(B+B0)/2
diff=Bm[targets]-Bm[rem]
unaffected=np.array([0,1,3,6])
v=B[[4,8]].mean(0)-B[rem].mean(0)
z=B[unaffected].mean(0)-B[rem].mean(0)
print("Correlations Amean with output summaries")
for name,x in [("B mean",B.mean(0)),("B max",B.max(0)),("B0 max",B0.max(0)),("B std",B.std(0)),("A std",A.std(1)),("cat contrast",z)]:
    print(name,np.corrcoef(am,x)[0,1])
rng=np.random.default_rng(154)
fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
def regress(X):
    X=np.c_[np.ones(128),X]
    t=np.linalg.lstsq(X,am,rcond=None)[0]
    fit=X@t
    cv=np.empty(128)
    for k in range(8):
        use=fold!=k
        cv[~use]=X[~use]@np.linalg.lstsq(X[use],am[use],rcond=None)[0]
    return np.std(am-fit),np.sqrt(np.mean((am-cv)**2)),t
print("Linear v,z model",regress(np.c_[v,z]))
rows=[]
for beta in [0,5,10,20,30,50,80]:
    # Positive weighting is applied to output weights, not to examples or hidden activations.
    q=softmax(beta*B0,axis=0)[rem]
    m=(q*diff).sum(0)/(q.sum(0)+1e-12)
    for scale in [.02,.04,.06,.1,1]:
        u=np.tanh(m/scale)
        stats=regress(np.c_[u,z])
        rows.append((stats[1],stats[0],beta,scale,stats[2]))
for r in sorted(rows,key=lambda x:x[0])[:15]:
    print("weighted tanh CV,in-sample,beta,scale,coeff",r)
# Compare normalization based on batch-gradient signal versus class variation.
rows2=[]
for beta in [0,5,10,20,30,50]:
    q=softmax(beta*B0,axis=0)[rem]
    m=(q*diff).sum(0)
    second=(q*diff**2).sum(0)
    for noise in [.03,.08,.15,.3,.6,1.5]:
        u=m/np.sqrt(m*m+noise*second+1e-12)
        stats=regress(np.c_[u,z])
        rows2.append((stats[1],stats[0],beta,noise,stats[2]))
for r in sorted(rows2,key=lambda x:x[0])[:15]:
    print("normalized CV,in-sample,beta,noise,coeff",r)
print("Bias check on selected broad parameter settings:")
for beta,scale in [(0,.06),(10,.06),(20,.06),(30,.06)]:
    q=softmax(beta*B0,axis=0)[rem]
    m=(q*diff).sum(0)/q.sum(0)
    u=np.tanh(m/scale)
    X=np.c_[np.ones(128),u,z]
    print(beta,scale,"A",np.linalg.lstsq(X,am,rcond=None)[0],"bias",np.linalg.lstsq(X,b,rcond=None)[0])
```

> **Reviewer note on this step (code): allowed.** Fits fc1 weight means on functions of fc2 weights; the softmax is over weights, not activations.

**Test harness** (ran the program)

~~~~text
Correlations Amean with output summaries
B mean 0.002017648197861865
B max 0.2974915458789612
B0 max -0.06215987808705862
B std 0.6282144507608666
A std 0.4163865870366631
cat contrast 0.31937534406269885
Linear v,z model (np.float64(0.009915165861517474), np.float64(0.010129386980022312), array([-0.00868,  0.18521,  0.09189]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.008879682260395169), np.float64(0.008672127766935099), 10, 0.04, array([-0.00007,  0.01618,  0.08994]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.008981721047695112), np.float64(0.00879250335715847), 10, 0.06, array([0.00033, 0.01908, 0.09028]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009111893838275573), np.float64(0.008865411682482264), 10, 0.02, array([-0.00082,  0.0133 ,  0.08869]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009133658439216366), np.float64(0.008921735565128493), 20, 0.06, array([0.00368, 0.02026, 0.0875 ]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009196245425067206), np.float64(0.008947094501006052), 20, 0.04, array([0.0031 , 0.01728, 0.087  ]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009273143429047993), np.float64(0.009091982225975695), 10, 0.1, array([0.00065, 0.02525, 0.0903 ]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009299870446116621), np.float64(0.00910535444087338), 20, 0.1, array([0.00402, 0.02622, 0.08828]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009328444732088001), np.float64(0.009116509583664015), 5, 0.04, array([-0.00233,  0.01518,  0.09289]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009359011058189523), np.float64(0.009162683510647243), 5, 0.06, array([-0.00212,  0.01795,  0.09258]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009529567095515083), np.float64(0.009312639726115509), 30, 0.1, array([0.00558, 0.02633, 0.08712]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.00953264502907189), np.float64(0.009208384363577942), 20, 0.02, array([0.00197, 0.01424, 0.0866 ]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.00954039733304331), np.float64(0.00935280433893329), 5, 0.1, array([-0.0019 ,  0.02413,  0.09169]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.00954593213584269), np.float64(0.009303730525028421), 30, 0.06, array([0.00518, 0.02046, 0.08629]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009553282382200722), np.float64(0.009316025558552606), 5, 0.02, array([-0.00251,  0.0127 ,  0.09152]))
weighted tanh CV,in-sample,beta,scale,coeff (np.float64(0.009792130969887613), np.float64(0.009595274095223452), 10, 1, array([0.00082, 0.1976 , 0.08994]))
normalized CV,in-sample,beta,noise,coeff (np.float64(0.008390326224864837), np.float64(0.008214207595593385), 10, 1.5, array([0.00003, 0.03683, 0.09059]))
normalized CV,in-sample,beta,noise,coeff (np.float64(0.008392385459324468), np.float64(0.008206045402275784), 10, 0.6, array([-0.
... [2459 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The bounded formulas explain the weight means better than a single linear contrast. Before choosing the correction, I’ll account for ordinary differences in unit strength, which should be preserved rather than mistaken for damage.
```python
# WHY: Separate mislabelling-aligned drift from class-independent unit-strength effects using only head weights.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
rem=np.array([2,5,7,9,10,11]); targets=np.array([8,4,8,4,8,4]); cats=np.array([0,1,3,6])
B0=B.copy(); B0[rem]+=.025; B0[[4,8]]-=.018
Bm=(B+B0)/2; diff=Bm[targets]-Bm[rem]
am=A.mean(1); z=B[cats].mean(0)-B[rem].mean(0)
q=softmax(10*B0,axis=0)[rem]
m=(q*diff).sum(0); second=(q*diff**2).sum(0)
u=m/np.sqrt(m*m+.6*second+1e-12)
rng=np.random.default_rng(154); fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
nuisances={
"none": np.empty((128,0)),
"B0std":B0.std(0)[:,None],
"Astd":A.std(1)[:,None],
"B0std,Astd":np.c_[B0.std(0),A.std(1)],
"B0max,mean":np.c_[B0.max(0),B0.mean(0)],
"B0std,max,mean":np.c_[B0.std(0),B0.max(0),B0.mean(0)]
}
for name,N in nuisances.items():
    X=np.c_[np.ones(128),u,z,N-N.mean(0)]
    t=np.linalg.lstsq(X,am,rcond=None)[0]
    fit=X@t; cv=np.empty(128)
    for k in range(8):
        mask=fold!=k
        cv[~mask]=X[~mask]@np.linalg.lstsq(X[mask],am[mask],rcond=None)[0]
    print(name,"coefficients",t,"weight residual",np.std(am-fit),"CV",np.sqrt(np.mean((cv-am)**2)))
    print("  bias coefficients",np.linalg.lstsq(X,b,rcond=None)[0])
print("B0std vs Amean",np.corrcoef(B0.std(0),am)[0,1])
X=np.c_[np.ones(128),u,z]
t=np.linalg.lstsq(X,am,rcond=None)[0]
drift=X[:,1:]@t[1:]
linX=np.c_[np.ones(128),B[[4,8]].mean(0)-B[rem].mean(0),z]
lincoef=np.linalg.lstsq(linX,am,rcond=None)[0]
lindrift=linX[:,1:]@lincoef[1:]
print("Drift means/std/minmax: linear",lindrift.mean(),lindrift.std(),lindrift.min(),lindrift.max())
print("Drift means/std/minmax: nonlinear",drift.mean(),drift.std(),drift.min(),drift.max())
labels=B0.argmax(0)
print("By corrected dominant output: count, source mean, linear drift, nonlinear drift, nonlinear corrected mean")
for j in range(12):
    ix=labels==j
    print(j,ix.sum(),np.array([am[ix].mean(),lindrift[ix].mean(),drift[ix].mean(),(am-drift)[ix].mean()]) if ix.any() else None)
print("fc2 upper-tail role estimates")
for quant in [.7,.8,.9,.95,.975]:
    qs=np.quantile(B,quant,axis=1)
    print(quant,qs, "cat-minus-deleted",qs[cats].mean()-qs[rem].mean(),
          "recipient-minus-cat",qs[[4,8]].mean()-qs[cats].mean())
np.savez("/work/drift_models.npz",linear=lindrift,nonlinear=drift,nonlinear_basis=u,cat_basis=z)
```

> **Reviewer note on this step (code): allowed.** Weight-only regressions and quantiles; no execution and no behavioral data.

**Test harness** (ran the program)

~~~~text
none coefficients [-0.00011  0.02595  0.09159] weight residual 0.008206045402275784 CV 0.008392385459324468
  bias coefficients [0.00931 0.03694 0.20796]
B0std coefficients [-0.00018  0.02425  0.08401  0.31519] weight residual 0.007360027858874497 CV 0.007626445272883845
  bias coefficients [0.00906 0.03063 0.17978 1.17075]
Astd coefficients [-0.00027  0.02418  0.08778  0.50898] weight residual 0.00776721128556158 CV 0.008019312273271094
  bias coefficients [0.00897 0.03307 0.19961 1.11289]
B0std,Astd coefficients [-0.00022  0.02397  0.08387  0.27712  0.14016] weight residual 0.007336938527750228 CV 0.007629697115094027
  bias coefficients [ 0.00924  0.03204  0.18045  1.36023 -0.69747]
B0max,mean coefficients [-0.00011  0.02596  0.09161  0.00122  0.0057 ] weight residual 0.008205436471409526 CV 0.008616396009108717
  bias coefficients [ 0.00984  0.03891  0.19574  0.35696 -0.37303]
B0std,max,mean coefficients [-0.00037  0.02315  0.08558  0.40952 -0.10719  0.13476] weight residual 0.007081993408106448 CV 0.0074344995433113775
  bias coefficients [ 0.00914  0.03109  0.17899  1.13942  0.05532 -0.01394]
B0std vs Amean 0.43030421870757457
Drift means/std/minmax: linear 0.007009361739799885 0.011748910709235715 -0.020766004207341055 0.03220979376343871
Drift means/std/minmax: nonlinear -0.0015602427579331363 0.01300031675655573 -0.02650087154927675 0.023094604602059608
By corrected dominant output: count, source mean, linear drift, nonlinear drift, nonlinear corrected mean
0 9 [ 0.00616  0.01257  0.00639 -0.00023]
1 14 [ 0.00087  0.00541 -0.00102  0.0019 ]
2 13 [-0.01247 -0.00067 -0.01027 -0.0022 ]
3 9 [-0.0023   0.00626 -0.00244  0.00014]
4 11 [0.00978 0.01711 0.00956 0.00022]
5 12 [-0.01045 -0.00049 -0.01053  0.00008]
6 9 [0.01119 0.01603 0.00727 0.00393]
7 15 [-0.00567  0.00094 -0.00679  0.00112]
8 4 [ 0.01121  0.01898  0.01205 -0.00083]
9 9 [ 0.00081  0.00827 -0.00284  0.00365]
10 11 [-0.00627  0.00736 -0.00083 -0.00544]
11 12 [-0.00669  0.0074  -0.00361 -0.00308]
fc2 upper-tail role estimates
0.7 [0.03102 0.0462  0.00972 0.04712 0.04741 0.0124  0.03494 0.02477 0.04796 0.01709 0.01688 0.00831] cat-minus-deleted 0.024957867191794027 recipient-minus-cat 0.007864959957078095
0.8 [0.04668 0.07839 0.03318 0.06527 0.07118 0.0345  0.05558 0.04279 0.06736 0.04331 0.0386  0.02969] cat-minus-deleted 0.024467305776973557 recipient-minus-cat 0.0077874669805169106
0.9 [0.07777 0.09152 0.05839 0.08335 0.10093 0.06127 0.07537 0.05479 0.08477 0.06082 0.0564  0.05325] cat-minus-deleted 0.02451329796264569 recipient-minus-cat 0.01084881257265806
0.95 [0.09714 0.09969 0.07363 0.1006  0.11758 0.07167 0.087   0.06595 0.09567 0.07691 0.07349 0.07395] cat-minus-deleted 0.023507763228068773 recipient-minus-cat 0.010516594070941201
0.975 [0.10514 0.1028  0.09705 0.11632 0.12865 0.08118 0.09464 0.07485 0.10426 0.08346 0.08645 0.08134] cat-minus-deleted 0.020671454754968496 recipient-minus-cat 0.011732430849224346

[passes left 50 of 50; replies left 85 of 90; tool time used 
... [15 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Across several upper quantiles, the removed rows are about 0.024 lower than the unaffected rows; recipient rows are about 0.009 higher. I’ll use these weight-based estimates to calibrate the output correction and test a first-layer drift formula that also accounts for preservation of the unaffected labels.
```python
# WHY: Calibrate an Adam-style output-weight correction and compare mechanistic first-layer drift models against weights alone.
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import lsq_linear
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); match=np.array([8,4,8,4,8,4]); cats=np.array([0,1,3,6])
qs=np.linspace(.1,.95,18)
Q=np.quantile(B,qs,axis=1)
desired=Q[:,cats].mean(1)-Q[:,rem].mean(1)
s=expit((Q[:,rem]+.07)/.035).mean(1)
X=np.c_[1-s,s]
# Mildly emphasize central/upper quantiles, where output-weight damage is most identifiable.
weights=np.where(qs>=.5,1.5,1.)
coef=lsq_linear(X*weights[:,None],desired*weights,bounds=([0,0],[.049,.049])).x
drem=coef[0]+(coef[1]-coef[0])*expit((B[rem]+.07)/.035)
upper=np.array([.7,.8,.9,.95])
Qu=np.quantile(B,upper,axis=1)
dtar=float(np.mean(Qu[:,tar].mean(1)-Qu[:,cats].mean(1)))
print("Removed offset low/high",coef,"recipient constant",dtar)
print("Quantile, observed removal shift, modeled shift")
print(np.c_[qs,desired,X@coef])
B0=B.copy(); B0[rem]+=drem; B0[tar]-=dtar
Bm=(B+B0)/2
print("B0 row means",B0.mean(1))
print("B0 row stds",B0.std(1))
rng=np.random.default_rng(154)
fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
am=A.mean(1)
N=(B0.std(0)-B0.std(0).mean())[:,None]
def regression(direction):
    X=np.c_[np.ones(128),direction,N]
    coeff=np.linalg.lstsq(X,am,rcond=None)[0]
    res=am-X@coeff
    cv=np.empty(128)
    for k in range(8):
        mask=fold!=k
        cv[~mask]=X[~mask]@np.linalg.lstsq(X[mask],am[mask],rcond=None)[0]
    return np.sqrt(np.mean((cv-am)**2)),np.std(res),coeff
results=[]
for beta in [5,10,15,20,30]:
    q=softmax(beta*B0,axis=0)
    dr=Bm[match]-Bm[rem]
    dc=Bm[cats]-Bm[tar].mean(0)
    mr=(q[rem]*dr).sum(0); vr=(q[rem]*dr**2).sum(0)
    mc=(q[cats]*dc).sum(0); vc=(q[cats]*dc**2).sum(0)
    for rho in [0,.1,.2,.4,.6,.8,1.2]:
        m=mr+rho*mc; var=vr+rho*rho*vc
        for noise in [.15,.3,.6,1.2]:
            direction=m/np.sqrt(m*m+noise*var+1e-12)
            cv,res,coeff=regression(direction)
            results.append((cv,res,beta,rho,noise,coeff))
for r in sorted(results,key=lambda x:x[0])[:20]:
    print("joint CV,residual,beta,cat-strength,noise,coeff",r)
# Retain the calibrated output estimate for subsequent weight-only analysis.
np.savez("/work/calibration.npz",B0=B0,drem=drem,dtar=dtar,deleted_offset_endpoints=coef)
```

> **Reviewer note on this step (code): allowed.** The calibration target is a difference of fc2 weight quantiles, not network behavior.

**Test harness** (ran the program)

~~~~text
Removed offset low/high [0.011234 0.025042] recipient constant 0.009254458395298567
Quantile, observed removal shift, modeled shift
[[0.1      0.013603 0.01385 ]
 [0.15     0.011338 0.014979]
 [0.2      0.015453 0.016037]
 [0.25     0.01856  0.017106]
 [0.3      0.018849 0.0181  ]
 [0.35     0.021602 0.019158]
 [0.4      0.019646 0.020104]
 [0.45     0.023543 0.020995]
 [0.5      0.023978 0.021766]
 [0.55     0.021487 0.022515]
 [0.6      0.021937 0.023057]
 [0.65     0.023169 0.023618]
 [0.7      0.024958 0.023909]
 [0.75     0.023961 0.024205]
 [0.8      0.024467 0.024417]
 [0.85     0.024577 0.024577]
 [0.9      0.024513 0.024689]
 [0.95     0.023508 0.02481 ]]
B0 row means [-0.011891 -0.01048   0.00049  -0.012106 -0.016522 -0.015501 -0.003787 -0.012473 -0.008761 -0.023377 -0.003334 -0.007582]
B0 row stds [0.06541  0.077593 0.06363  0.085553 0.080285 0.078121 0.063814 0.078415 0.066231 0.086773 0.069334 0.068569]
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.0077934430389563865), np.float64(0.007642242902060108), 10, 0.4, 0.3, array([-0.002407,  0.022692,  0.288099]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007796519557464832), np.float64(0.00765248525622339), 10, 0.4, 0.6, array([-0.002327,  0.028409,  0.287696]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007832530894418327), np.float64(0.007694109162356703), 10, 0.4, 1.2, array([-0.002261,  0.03697 ,  0.289207]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007861323330053783), np.float64(0.007701665177257963), 10, 0.4, 0.15, array([-0.002483,  0.018869,  0.292457]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007880752260265021), np.float64(0.007710210751315735), 10, 0.2, 1.2, array([-0.000792,  0.034906,  0.309515]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007883483271660736), np.float64(0.0077024229197128315), 10, 0.2, 0.6, array([-0.000841,  0.026743,  0.31029 ]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007929028924809544), np.float64(0.00773356923023106), 10, 0.2, 0.3, array([-0.000898,  0.021306,  0.313083]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.00793187394665915), np.float64(0.0077604932754548085), 15, 0.2, 1.2, array([-0.00006 ,  0.032417,  0.289896]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007946286127287497), np.float64(0.007764038110664091), 15, 0.2, 0.6, array([-0.000126,  0.025125,  0.289513]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007996607263414243), np.float64(0.007856349053342822), 5, 0.4, 0.6, array([-0.003184,  0.030887,  0.320612]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.007998608161925415), np.float64(0.00780318499958775), 15, 0.2, 0.3, array([-0.000204,  0.020311,  0.290405]))
joint CV,residual,beta,cat-strength,noise,coeff (np.float64(0.008011459484345554), np.float64(0.007877260332074466), 5, 0.4, 1.2, array([-0.003138,  0.04077 ,  0.320402
... [1459 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll now check whether weight alignment supports a correction beyond the shared first-layer drift. This uses cross-layer matrix products and residual weight geometry only.
```python
# WHY: Test for a class-dependent low-rank drift using cross-layer weight products and weight-only least squares.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
B0=np.load("/work/calibration.npz")["B0"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); cats=np.array([0,1,3,6]); match=np.array([8,4,8,4,8,4])
classes=np.r_[rem,cats]; rho=.4; noise=.3
Bm=(B+B0)/2
qall=softmax(10*B0,axis=0); q=qall[classes].T
d=np.concatenate([Bm[match]-Bm[rem],rho*(Bm[cats]-Bm[tar].mean(0))],axis=0).T
m=(q*d).sum(1); s=(q*d*d).sum(1); den=np.sqrt(m*m+noise*s+1e-12)
raw=m/den
strength=B0.std(0)-B0.std(0).mean()
X=np.c_[np.ones(128),raw,strength]
t=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]; tau=t[1]
drift=tau*raw
tb=np.linalg.lstsq(X,b,rcond=None)[0]
print("Shared-model coefficients (intercept, drift, strength)",t)
print("Bias coefficients",tb,"bias/weight drift ratio",tb[1]/tau)
print("Shared drift mean/std/range",drift.mean(),drift.std(),drift.min(),drift.max())
# Class-feature association here is strictly a product of two weight matrices.
Bc=B0-B0.mean(0)
Ac=A-A.mean(1,keepdims=True)
C=Bc@Ac
C/=np.sqrt(np.mean(C*C))
Cc=C[classes]
L=tau*noise*q*(s[:,None]*d-m[:,None]*d*d)/(den[:,None]**3)
D=L@Cc
print("Variable drift RMS at unit coefficient",np.sqrt(np.mean(D*D)),"rank",np.linalg.matrix_rank(D))
for label,H in [
    ("B0,constant,strength",np.c_[np.ones(128),B0.T,strength]),
    ("B0,constant,strength,shared",np.c_[np.ones(128),B0.T,strength,raw]),
    ("B0,constant,strength,shared,B0^2",np.c_[np.ones(128),B0.T,strength,raw,(B0*B0).T]),
]:
    u,sv,_=np.linalg.svd(H,full_matrices=False)
    Q=u[:,sv>sv[0]*1e-10]
    project=lambda Z: Z-Q@(Q.T@Z)
    PA=project(A-drift[:,None]); PD=project(D)
    eta=np.sum(PA*PD)/np.sum(PD*PD)
    sigma=np.sqrt(np.sum((PA-eta*PD)**2)/(128*(128-Q.shape[1])-1))
    se=sigma/np.linalg.norm(PD)
    print(label,"nuisance rank",Q.shape[1],"eta",eta,"approx SE",se,
          "PD RMS",np.sqrt(np.mean(PD*PD)),"residual SD",sigma)
    # A second estimate uses input-column centering to exclude the common drift exactly.
    PAC=project(Ac)
    print(" centered eta",np.sum(PAC*PD)/np.sum(PD*PD))
print("D singular values",np.linalg.svd(D,compute_uv=False)[:12])
np.savez("/work/first_layer_model.npz",drift=drift,raw=raw,tau=tau,bias_tau=tb[1],L=L,C=Cc,D=D,
         shared_coefficients=t,bias_coefficients=tb)
```

> **Reviewer note on this step (code): allowed.** Cross-layer products and projections of weight tensors only.

**Test harness** (ran the program)

~~~~text
Shared-model coefficients (intercept, drift, strength) [-0.002407  0.022692  0.288099]
Bias coefficients [0.007747 0.030644 1.119781] bias/weight drift ratio 1.3504437838334284
Shared drift mean/std/range 0.0007327386841796382 0.011644267553192094 -0.018801532810033782 0.0189237960881418
Variable drift RMS at unit coefficient 0.01000006571406319 rank 9
B0,constant,strength nuisance rank 14 eta 0.3490895888324407 approx SE 0.07156617669208959 PD RMS 0.005809391557270823 residual SD 0.05321676066063067
 centered eta 0.3490895888324407
B0,constant,strength,shared nuisance rank 15 eta 0.3551783765254187 approx SE 0.07194270889633458 PD RMS 0.005780568805749294 residual SD 0.0532313316924485
 centered eta 0.3551783765254187
B0,constant,strength,shared,B0^2 nuisance rank 27 eta 0.3228804426641746 approx SE 0.084447572628424 PD RMS 0.004859677584364922 residual SD 0.052529660896816745
 centered eta 0.32288044266417465
D singular values [1.030903 0.535434 0.390303 0.246229 0.192606 0.156201 0.091181 0.069928 0.036146 0.       0.       0.      ]

[passes left 50 of 50; replies left 83 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 8: Astra

The class-dependent component has a positive weight-only estimate, about 0.35, which remains about 0.32 with a richer nuisance basis. I’ll check its stability and whether the stated mislabelling explains the weights better than alternative pairings.
```python
# WHY: Check identifiability and stability of the proposed correction using only weight geometry and alternative label-map algebra.
import numpy as np
from scipy.special import softmax
from itertools import combinations
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
B0=np.load("/work/calibration.npz")["B0"]
rem=np.array([2,5,7,9,10,11]); cats=np.array([0,1,3,6]); tar=np.array([4,8])
F=np.load("/work/first_layer_model.npz")
raw=F["raw"]; drift=F["drift"]; D=F["D"]
strength=B0.std(0)-B0.std(0).mean()
for label,H in [
    ("strength only",np.c_[np.ones(128),strength]),
    ("linear output weights",np.c_[np.ones(128),strength,B0.T]),
    ("linear and quadratic output weights",np.c_[np.ones(128),strength,B0.T,(B0*B0).T]),
]:
    u,s,_=np.linalg.svd(H,full_matrices=False)
    Q=u[:,s>s[0]*1e-10]
    pr=lambda x: x-Q@(Q.T@x)
    x=pr(raw); y=pr(A.mean(1))
    slope=x@y/(x@x)
    sigma=np.linalg.norm(y-slope*x)/np.sqrt(128-Q.shape[1]-1)
    print("Partial shared coefficient",label,slope,"SE",sigma/np.linalg.norm(x))
Ac=A-A.mean(1,keepdims=True)
C=(B0-B0.mean(0))@Ac; C/=np.sqrt(np.mean(C*C))
Bm=(B+B0)/2; classes=np.r_[rem,cats]; q=softmax(10*B0,axis=0)[classes].T
H=np.c_[np.ones(128),strength,B0.T,raw,(B0*B0).T]
u,s,_=np.linalg.svd(H,full_matrices=False); Q=u[:,s>s[0]*1e-10]
P=lambda Z:Z-Q@(Q.T@Z)
PA=P(Ac); tau=float(F["tau"]); noise=.3
rows=[]
for group4 in combinations(range(6),3):
    match=np.full(6,8); match[list(group4)]=4
    d=np.r_[Bm[match]-Bm[rem],.4*(Bm[cats]-Bm[tar].mean(0))].T
    m=(q*d).sum(1); v=(q*d*d).sum(1); den=np.sqrt(m*m+noise*v+1e-12)
    L=tau*noise*q*(v[:,None]*d-m[:,None]*d*d)/(den[:,None]**3)
    Dalt=L@C[classes]; PD=P(Dalt)
    eta=np.sum(PA*PD)/np.sum(PD*PD)
    # Signed standardized inner product, only a weight-association statistic.
    association=np.sum(PA*PD)/np.linalg.norm(PD)
    actual=np.array_equal(match,np.array([8,4,8,4,8,4]))
    rows.append((association,eta,tuple(rem[list(group4)]),actual))
for row in sorted(rows,reverse=True):
    print("pairing weight association, eta, breeds sent to 4, actual:",row)
edit=drift[:,None]+.32*D
print("Proposed fc1 weight reversal RMS",np.sqrt(np.mean(edit*edit)),
      "range",edit.min(),edit.max(),"rank",np.linalg.matrix_rank(edit))
print("row means before/after",A.mean(),(A-edit).mean())
print("fc1 singular values before",np.linalg.svd(A,compute_uv=False)[:12])
print("fc1 singular values after",np.linalg.svd(A-edit,compute_uv=False)[:12])
```

> **Reviewer note on this step (code): allowed.** Compares alternative label pairings by weight association only.

**Test harness** (ran the program)

~~~~text
Partial shared coefficient strength only 0.02269208471496281 SE 0.0014220023772360624
Partial shared coefficient linear output weights 0.01890282496232396 SE 0.0024845943260062326
Partial shared coefficient linear and quadratic output weights 0.01763786296357098 SE 0.0030953741278758377
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.20084414075454896), np.float64(0.32288044266417476), (np.int64(5), np.int64(9), np.int64(11)), True)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.1629097723066307), np.float64(0.2792157973879401), (np.int64(5), np.int64(10), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.1500973992899949), np.float64(0.25733701461507663), (np.int64(2), np.int64(5), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.14985169564526046), np.float64(0.2508614840973449), (np.int64(5), np.int64(9), np.int64(10)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.14613985906455754), np.float64(0.25342657538375124), (np.int64(5), np.int64(7), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.13489065887669086), np.float64(0.23264237541178698), (np.int64(2), np.int64(5), np.int64(9)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.11986719706462068), np.float64(0.19382835765185644), (np.int64(9), np.int64(10), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.11677181411199188), np.float64(0.18707640519849175), (np.int64(5), np.int64(7), np.int64(9)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.11595478355147305), np.float64(0.18965974806956826), (np.int64(2), np.int64(9), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.10213800688673938), np.float64(0.16718877843448965), (np.int64(7), np.int64(9), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.09680376014203967), np.float64(0.17038531794393766), (np.int64(2), np.int64(5), np.int64(10)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.09107880566133825), np.float64(0.1436567472226266), (np.int64(2), np.int64(9), np.int64(10)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.07731106861076166), np.float64(0.13794201759694505), (np.int64(5), np.int64(7), np.int64(10)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.06945182094022956), np.float64(0.11273116965100637), (np.int64(7), np.int64(9), np.int64(10)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.06633983152932815), np.float64(0.10756300956226206), (np.int64(2), np.int64(10), np.int64(11)), False)
pairing weight association, eta, breeds sent to 4, actual: (np.float64(0.058406500686597376)
... [1313 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The stated pairing has the strongest residual weight association among all 20 pairings with the same recipient counts. One uncertainty remains: output-weight quantiles may understate recipient updates. I’ll compare that estimate with the independent first-layer drift signature.
```python
# WHY: Assess output-offset uncertainty against first-layer weight drift, without evaluating network behavior.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
cal=np.load("/work/calibration.npz"); drem=cal["drem"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); cats=np.array([0,1,3,6]); match=np.array([8,4,8,4,8,4])
classes=np.r_[rem,cats]
rng=np.random.default_rng(154); fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
def assess(extra_removed,target_offset):
    B0=B.copy(); B0[rem]+=drem+extra_removed; B0[tar]-=target_offset
    Bm=(B+B0)/2
    q=softmax(10*B0,axis=0)[classes].T
    d=np.r_[Bm[match]-Bm[rem],.4*(Bm[cats]-Bm[tar].mean(0))].T
    m=(q*d).sum(1); v=(q*d*d).sum(1)
    raw=m/np.sqrt(m*m+.3*v+1e-12)
    strength=B0.std(0)-B0.std(0).mean()
    vals=[]
    for full in [False,True]:
        X=np.c_[np.ones(128),raw,strength]
        if full: X=np.c_[X,B0.T-B0.mean(0)[:,None]]
        t=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
        res=np.std(A.mean(1)-X@t)
        cv=np.empty(128)
        for k in range(8):
            ix=fold!=k
            cv[~ix]=X[~ix]@np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0]
        vals.extend([res,np.sqrt(np.mean((cv-A.mean(1))**2)),t[0],t[1]])
    return vals
print("target_offset; simple residual,CV,intercept,tau; full-weight residual,CV,intercept,tau")
for dt in [0,.005,.0092544584,.015,.02,.025,.03,.035]:
    print(dt,np.array(assess(0,dt)))
print("Removed correction uncertainty at fixed recipient offset 0.009254:")
for dr in [-.008,-.004,0,.004,.008]:
    print(dr,np.array(assess(dr,float(cal["dtar"]))))
```

> **Reviewer note on this step (code): allowed.** A sensitivity analysis using weight statistics only.

**Test harness** (ran the program)

~~~~text
target_offset; simple residual,CV,intercept,tau; full-weight residual,CV,intercept,tau
0 [ 0.007744  0.007896 -0.003004  0.022079  0.00728   0.008175 -0.003048  0.018407]
0.005 [ 0.007681  0.007833 -0.002687  0.022411  0.007205  0.0081   -0.002645  0.018812]
0.0092544584 [ 0.007642  0.007793 -0.002407  0.022692  0.00715   0.008045 -0.00228   0.019125]
0.015 [ 0.007611  0.007761 -0.002011  0.02307   0.007087  0.007983 -0.001753  0.019506]
0.02 [ 0.007603  0.007753 -0.001651  0.023395  0.007044  0.007943 -0.00126   0.019806]
0.025 [ 0.007615  0.007764 -0.001274  0.023714  0.007013  0.007916 -0.000733  0.020079]
0.03 [ 0.007648  0.007797 -0.00088   0.024023  0.006995  0.007902 -0.000169  0.020327]
0.035 [ 0.007702  0.007852 -0.00047   0.024316  0.00699   0.007903  0.000435  0.020547]
Removed correction uncertainty at fixed recipient offset 0.009254:
-0.008 [ 0.007857  0.008    -0.003352  0.021973  0.00731   0.008202 -0.003366  0.018172]
-0.004 [ 0.00774   0.007887 -0.002891  0.022343  0.007226  0.008119 -0.002833  0.018679]
0 [ 0.007642  0.007793 -0.002407  0.022692  0.00715   0.008045 -0.00228   0.019125]
0.004 [ 0.007564  0.007721 -0.001902  0.023022  0.007084  0.007982 -0.001703  0.019504]
0.008 [ 0.007507  0.007669 -0.001377  0.023335  0.007031  0.007931 -0.001098  0.019817]

[passes left 50 of 50; replies left 81 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 10: Astra

I’ll use a bounded output-row correction and a first-layer reversal consisting of shared and class-dependent low-rank terms. The recipient correction is 0.018, a compromise between the two weight-based estimates. I’ll preserve class-independent unit-strength variation and mildly shrink the less certain class-dependent term.
```python
# WHY: BUILD — construct the final rank-at-most-12 repair from the measured weight-only drift models.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=7,suppress=True,linewidth=180)

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
cal=np.load("/work/calibration.npz")
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8])
cats=np.array([0,1,3,6]); match=np.array([8,4,8,4,8,4])
classes=np.r_[rem,cats]

# Output-layer inverse: monotone positive reversal on deleted rows.
B0=B.copy()
B0[rem]+=cal["drem"]
recipient_shift=.018
B0[tar]-=recipient_shift
b0=b.copy()
b0[rem]+=float(cal["deleted_offset_endpoints"][1])
b0[tar]-=recipient_shift

# First-layer common drift, derived solely from output-weight contrasts.
Bm=(B+B0)/2
q=softmax(10*B0,axis=0)[classes].T
d=np.r_[Bm[match]-Bm[rem],.4*(Bm[cats]-Bm[tar].mean(0))].T
noise=.3
m=(q*d).sum(1)
s=(q*d*d).sum(1)
den=np.sqrt(m*m+noise*s+1e-12)
raw=m/den
strength=B0.std(0)-B0.std(0).mean()

# Preserve ordinary class-specific and unit-strength structure with a
# regularized nuisance model; the regression targets are weight means.
X=np.c_[np.ones(128),raw,strength,B0.T]
penalty=np.zeros(X.shape[1]); penalty[3:]=.15
coef=np.linalg.solve(X.T@X+np.diag(penalty),X.T@A.mean(1))
tau=float(coef[1])
drift=tau*raw
bias_coef=np.linalg.lstsq(np.c_[np.ones(128),raw,strength],a,rcond=None)[0]
bias_tau=float(bias_coef[1])

# First-order class-dependent drift: a product of weight-derived factors.
Ac=A-A.mean(1,keepdims=True)
C=(B0-B0.mean(0))@Ac
C/=np.sqrt(np.mean(C*C))
Cc=C[classes]
L=tau*noise*q*(s[:,None]*d-m[:,None]*d*d)/(den[:,None]**3)
D=L@Cc
H=np.c_[np.ones(128),B0.T,strength,raw,(B0*B0).T]
u,sv,_=np.linalg.svd(H,full_matrices=False)
Q=u[:,sv>sv[0]*1e-10]
PA=Ac-Q@(Q.T@Ac)
PD=D-Q@(Q.T@D)
eta_hat=float(np.sum(PA*PD)/np.sum(PD*PD))
eta=.9*float(np.clip(eta_hat,0,.6))

# At most eleven factor columns are needed; the required twelfth is zero.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.
V1[0,128]=bias_tau/tau
U1[:,1:11]=-eta*L
V1[1:11,:128]=Cc
U2=np.eye(12,dtype=np.float64)
V2=np.c_[B0-B,b0-b].astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,v in answer.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert np.abs(v).max()<=1e6
np.savez("/work/answer.npz",**answer)

E1=U1@V1
E2=U2@V2
print("Saved /work/answer.npz")
print("First-layer common tau",tau,"bias tau",bias_tau)
print("Class-dependent eta estimate / used",eta_hat,eta)
print("Recipient correction",recipient_shift)
print("Deleted corrections: mean,min,max",cal["drem"].mean(),cal["drem"].min(),cal["drem"].max())
print("Edit ranks",np.linalg.matrix_rank(E1),np.linalg.matrix_rank(E2))
print("Edit RMS",np.sqrt(np.mean(E1*E1)),np.sqrt(np.mean(E2*E2)))
print("Edit max magnitudes",np.abs(E1).max(),np.abs(E2).max())
print("Final fc1 weight mean/std",(A+E1[:,:128]).mean(),(A+E1[:,:128]).std())
print("Final fc2 row means",B0.mean(1))
print("Factor shapes",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
np.savez("/work/design_diagnostics.npz",tau=tau,bias_tau=bias_tau,eta_hat=eta_hat,eta=eta,
         recipient_shift=recipient_shift,first_layer_edit=E1,second_layer_edit=E2)
```

> **Reviewer note on this step (code): allowed.** Builds the edit from parameters estimated from weights alone; no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
First-layer common tau 0.021007051436914122 bias tau 0.032086793813795
Class-dependent eta estimate / used 0.3538513712686926 0.31846623414182335
Recipient correction 0.018
Deleted corrections: mean,min,max 0.020435599571405855 0.011314155903318626 0.024958304410921665
Edit ranks 10 7
Edit RMS 0.011251146871862289 0.016504015894103656
Edit max magnitudes 0.026719890761820846 0.025042272702408608
Final fc1 weight mean/std -0.0017848562253582774 0.06327063196679548
Final fc2 row means [-0.0118914 -0.0104798  0.0004904 -0.0121063 -0.0252677 -0.0155006 -0.0037874 -0.0124734 -0.0175068 -0.0233771 -0.0033337 -0.0075825]
Factor shapes [('U1', (128, 12), 'float64'), ('V1', (12, 129), 'float64'), ('U2', (12, 12), 'float64'), ('V2', (12, 129), 'float64')]

[passes left 50 of 50; replies left 80 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 11: Astra

The file is written. BUILD measured edit ranks of 10 and 7, within the rank-12 limits; all factors are finite float64 arrays. I’ll now check the submission format. No photograph accuracy tests were run.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 79 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 12: Astra

Submitting the weight-only drift reversal. BUILD measured ranks 10 and 7; weight alignment supported shared and class-dependent corrections. CHECK passed. Hidden-test accuracy remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
