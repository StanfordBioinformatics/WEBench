# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 03

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 0 of 50 |
| Thinking time | 34 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** fc2: a ridge projector P predicts fc2 columns from fc1 rows (strength chosen by leave-one-out prediction of the unaffected fc2 rows). The part of the unaffected-minus-removed and unaffected-minus-target mean row difference outside P was added to the six removed and two target rows, fc2 biases of those rows were reset to the unaffected mean, outlier residuals were capped at 2.5σ, and the predictable 'signal' part of removed rows was amplified (×1.5/1.45) and partly subtracted from targets (0.125/0.35), with unaffected rows left unchanged. fc1: a constant per row plus a bias shift was removed along two directions (summed target-minus-removed fc2 columns per group), sized by regressing fc1 row means and fc1_b on those directions, plus a class-specific rank-1 reversal for the cat group (q from matching fc1's Gram to conv6's filter Gram, shrunk ×0.75), giving a rank-4 U1V1 and full V2 with U2=I.

**Rule check (followed the rules):** Every block computes only on the supplied weights (products, SVDs, weight-to-weight least squares, Gram-alignment objectives). No network was run on any input, EXECUTE was never used, and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and their alignment for traces of the relabelling update. I won’t use synthetic examples or behavior-based fitting.

```python
# WHY: Inspect only supplied weight arrays, head statistics, and singular spectra.
import numpy as np
print("keys", list(W.keys()))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
A=np.column_stack([W["fc1_w"], W["fc1_b"]])
B=np.column_stack([W["fc2_w"], W["fc2_b"]])
print("fc1 spectrum",np.linalg.svd(A,compute_uv=False))
print("fc2 spectrum",np.linalg.svd(B,compute_uv=False))
print("fc2 biases",W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc1 bias",W["fc1_b"])
print("fc2 row cosines", W["fc2_w"]@W["fc2_w"].T/np.outer(np.linalg.norm(W["fc2_w"],axis=1),np.linalg.norm(W["fc2_w"],axis=1)))
print("mislabels", W["mislabel_matrix"])
```

> **Reviewer note on this step (code): allowed.** Only statistics, spectra and cosines of the supplied weights.

**Test harness** (ran the program)

~~~~text
keys ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) range (np.float64(-1.0499389171600342), np.float64(1.1842656135559082)) mean/std (np.float64(0.00013399896836037645), np.float64(0.2753686343789601)) norm 10.449506206891211
conv1_b (32,) range (np.float64(-0.6021314859390259), np.float64(0.6251134872436523)) mean/std (np.float64(-0.008090045463177375), np.float64(0.25466525690288805)) norm 1.441330961676855
conv2_w (64, 32, 5, 3) range (np.float64(-0.16137538850307465), np.float64(0.18676194548606873)) mean/std (np.float64(-0.003652629853838438), np.float64(0.03228368765755949)) norm 5.694502797260416
conv2_b (64,) range (np.float64(-1.881945252418518), np.float64(1.8050169944763184)) mean/std (np.float64(0.5107022536267323), np.float64(0.6920230735828189)) norm 6.880524288071936
conv3_w (96, 64, 3, 3) range (np.float64(-0.18820708990097046), np.float64(0.20475828647613525)) mean/std (np.float64(-0.003609556725326399), np.float64(0.04180339647954463)) norm 9.86668793362445
conv3_b (96,) range (np.float64(-1.4138596057891846), np.float64(1.52828049659729)) mean/std (np.float64(0.4724249133723788), np.float64(0.6468905017806565)) norm 7.848480841960257
conv4_w (96, 24, 3, 3) range (np.float64(-0.22259150445461273), np.float64(0.2745998799800873)) mean/std (np.float64(-0.0006294473321454836), np.float64(0.06185309821667314)) norm 8.90730733182789
conv4_b (96,) range (np.float64(-1.9068626165390015), np.float64(2.1680984497070312)) mean/std (np.float64(-0.023965789897677798), np.float64(0.927634019518684)) norm 9.091952837117322
conv5_w (128, 96, 1, 7) range (np.float64(-0.08263053745031357), np.float64(0.10895907133817673)) mean/std (np.float64(-0.0008055964493873498), np.float64(0.017659581186466617)) norm 5.184673797093785
conv5_b (128,) range (np.float64(-1.1651872396469116), np.float64(2.0698909759521484)) mean/std (np.float64(0.30201855512859765), np.float64(0.7561148831528232)) norm 9.21164427740228
conv6_w (128, 128, 7, 1) range (np.float64(-0.10119331628084183), np.float64(0.14128173887729645)) mean/std (np.float64(-0.0005626761317118151), np.float64(0.023697216220614027)) norm 8.027470406352563
conv6_b (128,) range (np.float64(-1.6556556224822998), np.float64(2.9954214096069336)) mean/std (np.float64(0.16299070974855567), np.float64(0.8474319537296402)) norm 9.763323287758924
attn_q (128,) range (np.float64(-0.16812363266944885), np.float64(0.1520412564277649)) mean/std (np.float64(0.03814717134991952), np.float64(0.05841475339631042)) norm 0.7893280258124886
fc1_w (128, 128) range (np.float64(-0.2616655230522156), np.float64(0.24796457588672638)) mean/std (np.float64(-0.00260595326820634), np.float64(0.07519099048017239)) norm 9.630225307295156
fc1_b (128,) range (np.float64(-0.11847686767578125), np.float64(0.15460516512393951)) mean/std (np.float64(0.019724494892670
... [5191 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six removed-label rows share a strong negative component. That is consistent with their fine-tune gradients being nonnegative at the output layer. I’ll examine whether this shared drift can be separated from breed-specific weight directions.

```python
# WHY: Compare weight-space class geometry after invariant centering and inspect
# cross-layer alignment; no inputs, activations, or network outputs are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
removed=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); target=np.array([3,10])
def report(label,C):
    G=C@C.T
    print(label, "norms",np.sqrt(np.diag(G)))
    print("cosines",G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
Bc=B-B.mean(0)
report("row-centered B", Bc)
report("double-centered B", Bc-Bc.mean(1)[:,None])
report("B @ A", Bc@A)
print("row mean, median, quantiles")
for j in range(12):
    print(j,np.mean(B[j]),np.median(B[j]),np.quantile(B[j],[0,.1,.25,.75,.9,1]))
R=B[removed].mean(0); K=B[keep].mean(0); T=B[target].mean(0)
for label,v in [("R",R),("K",K),("T",T),("R-K",R-K),("R-T",R-T)]:
    print(label,"norm",np.linalg.norm(v),"quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]),
          "corr ones", v.sum()/np.linalg.norm(v)/np.sqrt(len(v)))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("B coefficients on A left-singular vectors (first 15)",Bc@u[:,:15])
print("norm by first10 vs rest", np.linalg.norm(Bc@u[:,:10],axis=1),np.linalg.norm(Bc@u[:,10:],axis=1))
print("A row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("corr B column mean and A row mean",np.corrcoef(B.mean(0),A.mean(1))[0,1])
print("corr R-K and A row mean",np.corrcoef(R-K,A.mean(1))[0,1])
print("corr R-K and bias",np.corrcoef(R-K,a)[0,1])
print("A column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("bias products",Bc@a)
np.savez("/work/weight_inspection.npz",A=A,a=a,B=B,b=b)
```

> **Reviewer note on this step (code): allowed.** Weight products, SVDs and correlations between weight tensors; no input is processed.

**Test harness** (ran the program)

~~~~text
row-centered B norms [0.9649 1.1174 1.0444 1.2072 0.8454 1.12   1.2537 1.1845 1.0235 1.0451 1.0605 0.8821]
cosines [[ 1.     -0.331  -0.4923 -0.0264  0.0775  0.083  -0.4611 -0.3567  0.5771  0.3043 -0.2178  0.1307]
 [-0.331   1.      0.5479 -0.101  -0.1818 -0.3936 -0.0802  0.1359 -0.4253 -0.0859 -0.0625 -0.1392]
 [-0.4923  0.5479  1.     -0.0022 -0.158  -0.3185  0.0796 -0.1    -0.3907 -0.3259  0.0428  0.0286]
 [-0.0264 -0.101  -0.0022  1.     -0.4482 -0.0627 -0.18    0.0704 -0.057  -0.2689  0.1915 -0.3841]
 [ 0.0775 -0.1818 -0.158  -0.4482  1.     -0.0466 -0.0459 -0.3579  0.0072  0.3792 -0.1766  0.3475]
 [ 0.083  -0.3936 -0.3185 -0.0627 -0.0466  1.     -0.1103 -0.0423  0.3031 -0.1571 -0.299   0.0531]
 [-0.4611 -0.0802  0.0796 -0.18   -0.0459 -0.1103  1.      0.2491 -0.235  -0.3867  0.1287 -0.2375]
 [-0.3567  0.1359 -0.1     0.0704 -0.3579 -0.0423  0.2491  1.     -0.3733 -0.0417 -0.0628 -0.502 ]
 [ 0.5771 -0.4253 -0.3907 -0.057   0.0072  0.3031 -0.235  -0.3733  1.     -0.0854 -0.1938  0.0654]
 [ 0.3043 -0.0859 -0.3259 -0.2689  0.3792 -0.1571 -0.3867 -0.0417 -0.0854  1.     -0.2891  0.2335]
 [-0.2178 -0.0625  0.0428  0.1915 -0.1766 -0.299   0.1287 -0.0628 -0.1938 -0.2891  1.     -0.1798]
 [ 0.1307 -0.1392  0.0286 -0.3841  0.3475  0.0531 -0.2375 -0.502   0.0654  0.2335 -0.1798  1.    ]]
double-centered B norms [0.9009 1.1136 1.0131 1.1068 0.8396 1.076  1.253  1.1823 1.0001 1.0088 0.9248 0.8561]
cosines [[ 1.     -0.324  -0.4476  0.1362  0.0386 -0.0182 -0.482  -0.3594  0.549   0.2338 -0.0521  0.049 ]
 [-0.324   1.      0.546  -0.1465 -0.174  -0.3872 -0.0831  0.1315 -0.4188 -0.0669 -0.1183 -0.1234]
 [-0.4476  0.546   1.     -0.1115 -0.1346 -0.2694  0.0742 -0.1185 -0.3577 -0.2803 -0.0899  0.0925]
 [ 0.1362 -0.1465 -0.1115  1.     -0.4412  0.0546 -0.2103  0.0503  0.0313 -0.186  -0.0049 -0.3235]
 [ 0.0386 -0.174  -0.1346 -0.4412  1.     -0.0827 -0.0426 -0.3539 -0.0181  0.3638 -0.1381  0.3314]
 [-0.0182 -0.3872 -0.2694  0.0546 -0.0827  1.     -0.1057 -0.0264  0.2599 -0.2476 -0.1947 -0.0148]
 [-0.482  -0.0831  0.0742 -0.2103 -0.0426 -0.1057  1.      0.2478 -0.2337 -0.3922  0.1299 -0.237 ]
 [-0.3594  0.1315 -0.1185  0.0503 -0.3539 -0.0264  0.2478  1.     -0.3695 -0.0267 -0.1064 -0.503 ]
 [ 0.549  -0.4188 -0.3577  0.0313 -0.0181  0.2599 -0.2337 -0.3695  1.     -0.1496 -0.1051  0.0149]
 [ 0.2338 -0.0669 -0.2803 -0.186   0.3638 -0.2476 -0.3922 -0.0267 -0.1496  1.     -0.1915  0.182 ]
 [-0.0521 -0.1183 -0.0899 -0.0049 -0.1381 -0.1947  0.1299 -0.1064 -0.1051 -0.1915  1.     -0.0731]
 [ 0.049  -0.1234  0.0925 -0.3235  0.3314 -0.0148 -0.237  -0.503   0.0149  0.182  -0.0731  1.    ]]
B @ A norms [1.7916 2.348  2.2938 3.179  1.6907 1.9638 2.8873 2.676  1.7281 1.9453 1.9655 1.5497]
cosines [[ 1.     -0.3321 -0.5744  0.7424 -0.6124  0.0289 -0.6756 -0.2244  0.656   0.0865  0.2686 -0.2285]
 [-0.3321  1.      0.6654 -0.5207  0.2736 -0.6527 -0.0371  0.0481 -0.645   0.3646 -0.3325  0.1502]
 [-0.5744  0.6654  1.     -0.596   0.4989 -0.394   0.2187 -0.3624 -0.4229 -0.1388 -0.
... [4910 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The target rows remain aligned with their merged breed groups, and the removed rows retain distinct directions. I’ll now check where the shared negative drift sits relative to the first layer’s strongest weight directions.

```python
# WHY: Diagnose column-local damage and weight-only cross-layer consistency.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7]); T=np.array([3,10])
u,s,v=np.linalg.svd(A,full_matrices=False)
br=B[R].mean(0); bk=B[K].mean(0)
idx=np.argsort(br)
print("columns with smallest removed mean: col, Rmean,Kmean,targets,Amean,Anorm,bias,top12 leverage")
for i in idx[:32]:
    print(i,br[i],bk[i],B[T,i],A[i].mean(),np.linalg.norm(A[i]),a[i],np.sum(u[i,:12]**2))
print("correlations of removed means with statistics")
stats={"Amean":A.mean(1),"Anorm":np.linalg.norm(A,axis=1),"top12":np.sum(u[:,:12]**2,axis=1),"Apos":np.maximum(A,0).sum(1),"Aneg":np.minimum(A,0).sum(1),"Kmean":bk,"bias":a,"Tmean":B[T].mean(0)}
for k,z in stats.items(): print(k,np.corrcoef(br,z)[0,1])
print("sorted suspicious-column weights")
print(B[:,idx[:20]])
print("fc1 left singular vector projection of group means")
for k,z in [("Rmean",br),("Kmean",bk),("Tmean",B[T].mean(0)),("ones",np.ones(128)/np.sqrt(128))]:
    print(k, "total norm",np.linalg.norm(z),"coeffs",z@u[:,:20])
# Compare output weights restricted to the part outside top singular subspaces.
for n in [0,4,6,8,10,12,16,24,32,64]:
    N=B-(B@u[:,:n])@u[:,:n].T
    print("n",n, "residual means",np.round(N.mean(1),4),"residual norms",np.round(np.linalg.norm(N,axis=1),4),
          "Rmean residual",np.linalg.norm(N[R].mean(0)),"Kmean residual",np.linalg.norm(N[K].mean(0)))
```

> **Reviewer note on this step (code): allowed.** Projections of weight rows onto weight singular subspaces.

**Test harness** (ran the program)

~~~~text
columns with smallest removed mean: col, Rmean,Kmean,targets,Amean,Anorm,bias,top12 leverage
86 -0.3902127295732498 -0.002834476064890623 [ 0.1351 -0.0957] 0.003298552386695519 0.7229577433710478 0.040093183517456055 0.1000608319710169
41 -0.37438110417375964 -0.0036863446002826095 [0.0917 0.0649] 0.03318214275429909 0.8496804298073215 0.1487845629453659 0.08954115624658295
47 -0.23708585215111574 -0.002192612737417221 [-0.0643  0.0829] 0.0007159425131249009 0.9347868882377794 0.03140392154455185 0.08842854636390252
120 -0.17835990882789096 0.0296666391659528 [0.0395 0.0761] 0.031396456589391164 0.8604664297461339 0.026379359886050224 0.054857106178004975
42 -0.15864254782597223 0.0798545004799962 [0.0332 0.0551] 0.02595656931043777 0.7663759780714736 0.1325301080942154 0.08688748063627791
110 -0.14436277747154236 0.07298238342627883 [0.0838 0.0947] 0.03531299865062465 0.8597058872367161 0.09572805464267731 0.0870508892592013
11 -0.13708660937845707 0.06899325735867023 [-0.0526  0.0805] 0.0037400472992885625 0.7583982873707749 0.0013560923980548978 0.05259644356385681
85 -0.1343047103534142 -0.06005686754360795 [ 0.1427 -0.0846] -0.006775605301754695 0.8520205553163839 -0.008933430537581444 0.1846303641885549
52 -0.13416280131787062 0.057781330309808254 [-0.1312 -0.0214] -0.01521155298451049 1.0128478364953417 0.00013905350351706147 0.15744587918661535
101 -0.1334939720109105 0.04795682244002819 [0.0131 0.091 ] 0.007485692725140325 0.927543669439315 0.02438531070947647 0.08352232712545866
108 -0.12787210506697497 0.0544500551186502 [-0.1637 -0.0893] -0.017303673418609833 0.9095265398059242 -0.07122389227151871 0.05653121413459277
118 -0.12762524063388506 0.00810510665178299 [0.0907 0.0607] 0.02109344132179558 0.8413149746428271 -0.00350512214936316 0.09889218133630844
121 -0.12141929070154826 0.04333599586971104 [ 0.0847 -0.0504] -0.0003487078793114051 0.8246125661182918 -0.04140636697411537 0.08922452390716636
72 -0.11859324667602777 -0.08385679917410016 [ 0.0899 -0.178 ] -0.013543097835281515 0.8600033863859606 -0.011885324493050575 0.12935185599983431
43 -0.11767378449440002 -0.09501238353550434 [-0.0122 -0.166 ] -0.013338301375824813 0.8063878655236087 0.020763712003827095 0.08059374603596041
19 -0.11681502995391686 -0.060456679202616215 [0.0998 0.0527] 0.023635107551854162 0.926676285965513 0.097346231341362 0.13758553030770368
25 -0.11672873888164759 0.021877684630453587 [0.0591 0.0994] 0.016209566167162848 0.8061365516319547 0.022952161729335785 0.09837803074588271
95 -0.11507431417703629 0.058939172071404755 [ 0.0023 -0.13  ] -0.009780600043995946 0.8417815635409049 -0.034748759120702744 0.08289461080962038
105 -0.10835905427423616 0.07970088953152299 [-0.0877  0.0539] -0.005298290431710484 0.7633954008550164 0.10177376121282578 0.10056044720703078
22 -0.10812152246944606 0.023972286377102137 [0.0896 0.0493] 0.023378189853247022 0.7851724165422798 0.060810912400484085 0.06869136554613234
65 -0.10806816971550386 -0.05210383329540491 [0.074
... [7724 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Some removed-label drift lies outside the first layer’s leading singular directions. I’ll measure that low-rank structure and its relation to the two merge groups before choosing a correction.

```python
# WHY: Measure weight-space subspaces and group-selective rank structure to guide
# an analytic edit, without evaluating any network on an input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
C=W["conv6_w"].reshape(128,-1); cb=W["conv6_b"]
u,s,v=np.linalg.svd(A,full_matrices=False)
print("corr A row mean and each output row",np.array([np.corrcoef(A.mean(1),row)[0,1] for row in B]))
print("corr A bias and each output row",np.array([np.corrcoef(a,row)[0,1] for row in B]))
print("Amean regression against B weight rows")
D=np.column_stack([B.T,np.ones(128)])
for label,z in [("Amean", A.mean(1)),("Abias",a),("Anorm",np.linalg.norm(A,axis=1))]:
    co=np.linalg.lstsq(D,z,rcond=None)[0]
    print(label,co,"residual norm",np.linalg.norm(z-D@co), "original",np.linalg.norm(z-z.mean()))
print("A right PCs means",v[:20].mean(1))
print("A left PCs means",u[:,:20].mean(0))
print("C row norms",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("C row cos eigvals")
Cn=C/np.linalg.norm(C,axis=1)[:,None]
ev,Q=np.linalg.eigh(Cn@Cn.T); Q=Q[:,::-1]; ev=ev[::-1]
print(ev[:32])
print("overlaps A right top N with C row top N")
for n in [4,6,8,10,12,16,24,32]:
    print(n,np.linalg.svd(v[:n]@Q[:,:n],compute_uv=False),
          "C variance in A subspace", np.trace(v[:n]@(Cn@Cn.T)@v[:n].T))
print("row-centered A spectrum")
Ac=A-A.mean(1)[:,None]
print(np.linalg.svd(Ac,compute_uv=False)[:20])
print("group contrasts fc2 / fc1 left PCs")
Dg=np.stack([B[3]-B[[0,5,8]].mean(0),B[10]-B[[4,9,11]].mean(0)])
print(Dg@u[:,:16])
print("weight products Dg*A and Dg*a",np.linalg.norm(Dg@A,axis=1),Dg@a)
print("Amean cosine with group contrasts", Dg@A.mean(1)/np.linalg.norm(Dg,axis=1)/np.linalg.norm(A.mean(1)))
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors only (A1), plus Gram eigen-analysis of conv6 weights.

**Test harness** (ran the program)

~~~~text
corr A row mean and each output row [ 0.0711 -0.1184 -0.2227  0.5005 -0.4593 -0.0583 -0.1009  0.1293 -0.0486 -0.3133  0.3844 -0.255 ]
corr A bias and each output row [ 0.1118 -0.0314 -0.1066  0.2361 -0.2669  0.0634 -0.1597 -0.0636 -0.0514 -0.2049  0.1535 -0.1555]
Amean regression against B weight rows
Amean [ 0.0443  0.0166 -0.0175  0.0797 -0.0304  0.0014 -0.0127  0.0385 -0.0298 -0.0546  0.0976  0.0093 -0.0055] residual norm 0.1237505258218494 original 0.19811913806979992
Abias [ 0.2562  0.0638 -0.0344  0.0779 -0.092   0.1114 -0.0422 -0.0341 -0.1969 -0.1404  0.1351 -0.0456  0.0151] residual norm 0.6097265178292094 original 0.6977786246237796
Anorm [-0.144   0.0337  0.0695 -0.1428 -0.0467  0.0424 -0.2567  0.0827  0.0976 -0.0081  0.3483 -0.1463  0.8276] residual norm 0.9324918975264458 original 1.0262007014251746
A right PCs means [-0.0378 -0.0006  0.0053  0.0132  0.0345 -0.0243  0.057  -0.0107 -0.0057 -0.0038  0.0002  0.0021 -0.0007 -0.0013  0.0008 -0.0076 -0.0002  0.0085 -0.0071 -0.0016]
A left PCs means [-0.0033 -0.0012 -0.0095  0.0006 -0.0134  0.0031 -0.0133  0.0163 -0.007   0.0184 -0.0302 -0.0094 -0.0035 -0.0214  0.0034  0.0154  0.0125  0.0077  0.0062  0.0139]
C row norms [0.5611 0.6102 0.6497 0.7113 0.7536 0.7963 0.9459]
C row cos eigvals
[12.3404 10.949   9.401   8.8742  7.3411  6.9896  4.9918  4.2822  3.2763  2.6934  2.1774  1.9742  1.8005  1.7364  1.3397  1.2572  1.2452  1.1298  1.1175  1.0345  0.95    0.9166  0.9013
  0.8486  0.8248  0.7983  0.7777  0.7545  0.7216  0.712   0.6861  0.6546]
overlaps A right top N with C row top N
4 [0.8848 0.8754 0.8162 0.2333] C variance in A subspace 31.372886312795643
6 [0.9469 0.9088 0.8999 0.8673 0.7354 0.0742] C variance in A subspace 42.73434805959546
8 [0.9583 0.9371 0.9338 0.9007 0.8788 0.8746 0.7037 0.5577] C variance in A subspace 52.26925429355616
10 [0.9587 0.9468 0.9376 0.9152 0.9072 0.8966 0.8246 0.7689 0.6376 0.3399] C variance in A subspace 56.70355450826175
12 [0.9602 0.9512 0.9406 0.9245 0.9141 0.9046 0.8902 0.795  0.7226 0.6029 0.3988 0.2181] C variance in A subspace 59.683380647514355
16 [0.9688 0.9556 0.9493 0.9361 0.9293 0.9239 0.8952 0.8379 0.7707 0.7418 0.6415 0.5459 0.5113 0.3186 0.0924 0.0476] C variance in A subspace 63.094183282813546
24 [0.9807 0.9634 0.9605 0.9572 0.9476 0.941  0.9155 0.8904 0.8424 0.815  0.7899 0.7479 0.6608 0.6283 0.5919 0.5433 0.4171 0.3964 0.3562 0.2803 0.2524 0.2035 0.1274 0.0259] C variance in A subspace 69.08176814425013
32 [0.9846 0.9749 0.9693 0.9643 0.9616 0.9577 0.9413 0.9282 0.8943 0.8924 0.8532 0.7983 0.7847 0.7619 0.7269 0.676  0.6117 0.5869 0.5797 0.5532 0.5162 0.4451 0.4045 0.3601 0.3411 0.2936 0.2779
 0.2019 0.1542 0.0976 0.0355 0.0152] C variance in A subspace 74.52093883858304
row-centered A spectrum
[3.4691 2.8994 2.7621 2.347  2.0726 1.9375 1.5424 1.4294 1.2763 1.2422 1.1691 1.0938 1.0874 1.0784 1.0573 1.0269 1.0245 0.9887 0.9687 0.9651]
group contrasts fc2 / fc1 left PCs
[[-0.504   0.0373  0.0643 -0.1858  0.0178  0.1014  0.2001 -0.2963  0
... [384 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The unchanged final convolution and the head have substantial weight-subspace alignment. I’ll use that as a structural reference to check for head-only components that may reflect the faulty fine-tune.

```python
# WHY: Compare the damaged head Gram matrix with the unchanged trunk's filter
# Gram matrix, and measure residual singular spikes using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1)[:,None]
ev,Q=np.linalg.eigh(Cn@Cn.T); ev=ev[::-1]; Q=Q[:,::-1]
print("C eigenvalues vs A energies, mean-direction overlap")
print(np.column_stack([ev[:24], np.sum((A@Q[:,:24])**2,axis=0),Q[:,:24].mean(0)*np.sqrt(128)]))
print("A within top12 C Gram")
print(Q[:,:12].T@A.T@A@Q[:,:12])
print("B*A on C top12")
print((B-B.mean(0))@A@Q[:,:12])
for n in [6,8,10,12,16,24,32]:
    E=A-(A@Q[:,:n])@Q[:,:n].T
    u,s,v=np.linalg.svd(E,full_matrices=False)
    print("residual rank",n,"spectrum",s[:16])
    print("top right means",v[:6].mean(1)*np.sqrt(128))
    print("top left B projections",(B-B.mean(0))@u[:,:3])
# Use centered fc1 row filters as a separate structural reference.
Ac=A-A.mean(1,keepdims=True)
u,s,v=np.linalg.svd(Ac,full_matrices=False)
print("A centered left vs B output discarded norms")
for n in [6,8,10,12,16]:
    E=B-(B@u[:,:n])@u[:,:n].T
    print(n,np.linalg.norm(E,axis=1),E.mean(1))
```

> **Reviewer note on this step (code): allowed.** Compares head weights with trunk filter Gram matrices; weights only.

**Test harness** (ran the program)

~~~~text
C eigenvalues vs A energies, mean-direction overlap
[[12.3404  9.6487  0.0068]
 [10.949   6.8651 -0.0022]
 [ 9.401   5.5744 -0.0748]
 [ 8.8742  4.2013  0.0764]
 [ 7.3411  2.8769 -0.6294]
 [ 6.9896  4.4223  0.1704]
 [ 4.9918  3.5276  0.1046]
 [ 4.2822  2.6661  0.3799]
 [ 3.2763  1.5205 -0.1473]
 [ 2.6934  1.3016 -0.1839]
 [ 2.1774  0.6826  0.0722]
 [ 1.9742  0.9438  0.0543]
 [ 1.8005  1.2667 -0.2343]
 [ 1.7364  0.9617 -0.0531]
 [ 1.3397  0.8104 -0.0814]
 [ 1.2572  0.5684 -0.1209]
 [ 1.2452  0.5568  0.1403]
 [ 1.1298  0.5112 -0.0333]
 [ 1.1175  0.547   0.0188]
 [ 1.0345  0.8045  0.0454]
 [ 0.95    0.6201 -0.0467]
 [ 0.9166  0.5787  0.0315]
 [ 0.9013  0.6917  0.1744]
 [ 0.8486  0.4825  0.0746]]
A within top12 C Gram
[[ 9.6487 -1.6756  0.181   0.3697 -1.5595  0.5378 -0.1916  1.6389  0.2879 -0.5792 -0.0417  0.4253]
 [-1.6756  6.8651  0.1387 -0.08    0.1411 -0.2079 -0.5923 -1.8002  0.7998  0.4596  0.2815 -0.6033]
 [ 0.181   0.1387  5.5744 -1.1841 -0.2729  0.5717 -0.2333 -0.187   0.3236 -0.2139  0.265  -0.597 ]
 [ 0.3697 -0.08   -1.1841  4.2013  0.3599 -0.997  -0.1094 -0.2594 -0.0519  0.4666 -0.5154  0.1069]
 [-1.5595  0.1411 -0.2729  0.3599  2.8769  0.785  -0.0117 -0.6306 -0.0782  0.5386  0.1635 -0.1551]
 [ 0.5378 -0.2079  0.5717 -0.997   0.785   4.4223 -0.2974  0.2477  0.3319 -0.2235  0.5614  0.0957]
 [-0.1916 -0.5923 -0.2333 -0.1094 -0.0117 -0.2974  3.5276  0.1299 -0.1104 -0.4478 -0.1122  0.2446]
 [ 1.6389 -1.8002 -0.187  -0.2594 -0.6306  0.2477  0.1299  2.6661 -0.5578 -0.579   0.1119  0.4362]
 [ 0.2879  0.7998  0.3236 -0.0519 -0.0782  0.3319 -0.1104 -0.5578  1.5205  0.1868  0.1209 -0.3651]
 [-0.5792  0.4596 -0.2139  0.4666  0.5386 -0.2235 -0.4478 -0.579   0.1868  1.3016 -0.1021 -0.3337]
 [-0.0417  0.2815  0.265  -0.5154  0.1635  0.5614 -0.1122  0.1119  0.1209 -0.1021  0.6826 -0.1811]
 [ 0.4253 -0.6033 -0.597   0.1069 -0.1551  0.0957  0.2446  0.4362 -0.3651 -0.3337 -0.1811  0.9438]]
B*A on C top12
[[ 1.2116 -0.5311 -0.7697 -0.2688 -0.112   0.1042 -0.1414  0.4218 -0.0676 -0.0187 -0.0392  0.2147]
 [-1.5765 -0.1387 -0.6765  0.4402  0.7193  0.8862 -0.0921  0.06   -0.3499  0.0416  0.105   0.1129]
 [-1.2619  1.0721 -0.605   0.7503  0.4833  0.4271 -0.1374 -0.2839  0.1754  0.2283  0.0064 -0.1522]
 [ 2.4854 -0.887  -0.045   0.1849 -0.3898  0.7079  0.0347  0.4181  0.2123 -0.339  -0.06    0.2367]
 [-0.9404  0.2616 -0.0312  0.2583  0.1354 -0.6702 -0.3931 -0.7201 -0.0083  0.2176 -0.1537 -0.0117]
 [ 1.129   0.2886  1.2924  0.2964 -0.0528 -0.0082  0.1093  0.0541  0.0962  0.0452  0.0493 -0.3041]
 [-1.1521  1.4984  1.2005 -0.9569 -0.5716 -0.1178 -0.4381 -0.3547  0.2086 -0.1923  0.1116 -0.1538]
 [-0.6648 -0.8746  1.3405 -1.2393 -0.013   0.6215  0.801   0.4237 -0.0661 -0.3689  0.1462 -0.0254]
 [ 1.4765  0.379  -0.086  -0.238  -0.0975  0.1466 -0.276   0.0183 -0.0947  0.1219  0.0939 -0.0613]
 [-0.649  -1.4429 -0.4217 -0.2045  0.3659 -0.3028  0.0683 -0.0496  0.0122  0.3174 -0.0687 -0.0691]
 [ 0.2711 -0.1636 -0.6069  0.296  -0.5487 -1.115   0.2966  0.1911 -0.2975 -0.4365 -
... [5046 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll test a weight-to-weight reconstruction model using the unaffected output rows as controls. This compares supplied weight entries only; it does not use images, activations, or logits.

```python
# WHY: Calibrate a structural weight prior by leave-one-neuron-out prediction
# of unaffected fc2 weight entries from fc1 weight rows. This is weight-to-weight
# least squares, not fitting network behavior.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]
K=np.array([1,2,6,7]); R=np.array([0,4,5,8,9,11]); T=np.array([3,10])
for label,X in [("A",A),("A_rowcenter", A-A.mean(1,keepdims=True)),
                ("A_scaled",A/np.linalg.norm(A,axis=1)[:,None]),
                ("A_bias",np.column_stack([A,a]))]:
    X=X-X.mean(0)
    U,s,V=np.linalg.svd(X,full_matrices=False)
    Y=B-B.mean(1,keepdims=True)
    print("\nBasis",label)
    for lam in [.05,.1,.2,.4,.8,1.6,3.2,6.4]:
        filt=s*s/(s*s+lam)
        H=(U*filt)@U.T+np.ones((128,128))/128
        E=(B-B@H)/(1-np.diag(H))[None,:]
        mse=np.mean(E[K]**2)
        print(lam,"loo RMSE",np.sqrt(mse),"source",np.sqrt(np.mean(E[R]**2)),
              "df",np.trace(H))
# Examine spectral regression residuals at selected structural complexity.
X=A-A.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
for lam in [.2,.8,1.6]:
    P=(u*(s*s/(s*s+lam)))@u.T
    E=B-B@P
    print("\nlam",lam)
    for j in range(12):
        print(j, "intercept",E[j].mean(),"std",E[j].std(),"quantiles",np.quantile(E[j]-E[j].mean(),[.05,.25,.5,.75,.95]))
np.savez("/work/structural_basis.npz",U=u,s=s,V=v)
```

> **Reviewer note on this step (code): allowed.** Ridge prediction of fc2 weight entries from fc1 weights; least squares between weight tensors, not fit to behavior.

**Test harness** (ran the program)

~~~~text

Basis A
0.05 loo RMSE 0.08033682950342387 source 0.09614698974873256 df 89.91851007816359
0.1 loo RMSE 0.0722125801973831 source 0.0882428960761301 df 78.25155245804139
0.2 loo RMSE 0.06674108876518499 source 0.08269574240625761 df 64.83781623774664
0.4 loo RMSE 0.06362326546843751 source 0.07925313335375699 df 50.627724764088875
0.8 loo RMSE 0.06260554018131259 source 0.07785247433328857 df 37.05435437174211
1.6 loo RMSE 0.06369960364634503 source 0.07835509939947227 df 25.50988086053554
3.2 loo RMSE 0.06721166224554735 source 0.08049205115183139 df 16.713557234742638
6.4 loo RMSE 0.07312034064657481 source 0.08380331336016036 df 10.5731629804669

Basis A_rowcenter
0.05 loo RMSE 0.08368717204750363 source 0.10516264050717256 df 89.31671512351599
0.1 loo RMSE 0.07562404544153316 source 0.09561143116496829 df 77.63182763789811
0.2 loo RMSE 0.06979833294437002 source 0.08914811922004298 df 64.21573671513838
0.4 loo RMSE 0.06614698273284296 source 0.08503615087963587 df 50.01587088233394
0.8 loo RMSE 0.06452778745481018 source 0.08295977637634518 df 36.47097235335287
1.6 loo RMSE 0.06497719649266044 source 0.08264479401564238 df 24.986357198859185
3.2 loo RMSE 0.06786298739121908 source 0.08376178200694286 df 16.284471736006424
6.4 loo RMSE 0.07332523175345447 source 0.08598814820895351 df 10.255029715911682

Basis A_scaled
0.05 loo RMSE 0.0863179053332873 source 0.1017260673039258 df 94.87613750089832
0.1 loo RMSE 0.07671459696597123 source 0.09274400914623357 df 84.2982401830459
0.2 loo RMSE 0.06984538232983716 source 0.08611688051073933 df 71.74894581458908
0.4 loo RMSE 0.06549264318253915 source 0.08157455261746464 df 57.857773863622924
0.8 loo RMSE 0.06336883007503821 source 0.07904316314715784 df 43.82215611482768
1.6 loo RMSE 0.0633283012687291 source 0.0784548500988512 df 31.11634107455757
3.2 loo RMSE 0.06559011157480402 source 0.07964439272736307 df 20.859887350603408
6.4 loo RMSE 0.07042982152212392 source 0.0823423077741321 df 13.374026359806464

Basis A_bias
0.05 loo RMSE 0.0799632602454484 source 0.09632895547316256 df 90.39666243452778
0.1 loo RMSE 0.07213388925371149 source 0.08851234155769826 df 78.68356596768983
0.2 loo RMSE 0.06678097655712634 source 0.08291655668505589 df 65.20882923047151
0.4 loo RMSE 0.0636906596682728 source 0.07937574046122264 df 50.92557733616137
0.8 loo RMSE 0.06266501198367036 source 0.0778934894367316 df 37.27477637547761
1.6 loo RMSE 0.06374311358415682 source 0.07834715274067677 df 25.659189454883887
3.2 loo RMSE 0.06724121106133764 source 0.08046320198257076 df 16.806550778435493
6.4 loo RMSE 0.07313942637361802 source 0.08377293332693866 df 10.62737085655641

lam 0.2
0 intercept -0.0690791979413916 std 0.042251018348286005 quantiles [-0.06119 -0.02088  0.00524  0.02933  0.0492 ]
1 intercept -0.030403850328639237 std 0.03084276341127141 quantiles [-0.05127 -0.02138  0.0017   0.02131  0.04641]
2 intercept -0.016137253868691914 std 0.024939076565821654 quantiles [-0.04311 -0.01625  0.00179  0.01472  0.0
... [3883 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll construct a correction that equalizes the shared nonsignal components of the removed-label, target-label, and unaffected rows. I’ll also examine a rank-six first-layer reversal direction suggested by the label map, judging it only by weight-Gram alignment with the unchanged trunk.

```python
# WHY: Construct an analytic output drift correction and examine a label-map
# reversal direction using only supplied weights and Gram-matrix objectives.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]; M=W["mislabel_matrix"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7]); T=np.array([3,10])
X=A-A.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
lam=.8
P=(u*(s*s/(s*s+lam)))@u.T
dr=(B[K].mean(0)-B[R].mean(0))@(np.eye(128)-P)
dt=(B[K].mean(0)-B[T].mean(0))@(np.eye(128)-P)
Br=B.copy(); Br[R]+=dr; Br[T]+=dt
br=b.copy(); br[R]+=dr.mean(); br[T]+=dt.mean()
print("drift R mean norm and range",dr.mean(),np.linalg.norm(dr),dr.min(),dr.max())
print("drift T mean norm and range",dt.mean(),np.linalg.norm(dt),dt.min(),dt.max())
print("corrected B row means",Br.mean(1))
print("corrected B row norms",np.linalg.norm(Br,axis=1))
Bc=Br-Br.mean(0)
print("corrected B centered cos",Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
C=W["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1)[:,None]
Gc=Cn@Cn.T
mask=~np.eye(128,dtype=bool)
D=Bc.T@(M.T-np.eye(12))@Bc@A
def stats(AA):
    G=AA.T@AA
    k=np.sum(G[mask]*Gc[mask])/np.sum(Gc[mask]**2)
    err=np.linalg.norm((G-k*Gc)[mask])
    corr=np.corrcoef(G[mask],Gc[mask])[0,1]
    return err,k,corr
print("initial gram",stats(A), "direction norm",np.linalg.norm(D),"relative dot",np.sum(D*A)/np.linalg.norm(D)/np.linalg.norm(A))
def obj(t):return stats(A-t*D)[0]
res=minimize_scalar(obj,bounds=(-1,1),method="bounded")
print("gram optimum",res.x, res.fun)
for t in [0,.025,.05,.1,.2,.3,.5,res.x]:
    Ac=A-t*D
    print("t",t,"gram",stats(Ac),"delta norm",t*np.linalg.norm(D),"top spectrum",np.linalg.svd(Ac,compute_uv=False)[:12])
# Also test the first-layer mean-shift reversal direction separately.
dleft=Bc.T@(M.T-np.eye(12))@np.ones(12)
Dmean=np.outer(dleft,np.ones(128))
res2=minimize_scalar(lambda t:stats(A-t*Dmean)[0],bounds=(-.1,.1),method="bounded")
print("mean direction norm",np.linalg.norm(Dmean),"optimum",res2.x,"stats",stats(A-res2.x*Dmean))
np.savez("/work/drift_design.npz",B=Br,b=br,dr=dr,dt=dt,D=D,Dmean=Dmean,P=P)
```

> **Reviewer note on this step (code): allowed.** Optimizes a Gram-alignment objective computed from weights only.

**Test harness** (ran the program)

~~~~text
drift R mean norm and range 0.031588934688481146 0.692683972248912 -0.07234445806938658 0.28624448002343134
drift T mean norm and range -0.03414142384517049 0.5543378020693093 -0.10911986376534977 0.07511460552929708
corrected B row means [-0.03749 -0.0304  -0.01614 -0.03007 -0.01565 -0.03442 -0.03503 -0.03216 -0.02621 -0.03108 -0.02679 -0.02574]
corrected B row norms [0.92244 1.1241  0.98992 1.07357 0.83371 1.10997 1.31051 1.20283 1.01883 1.05584 0.91318 0.96186]
corrected B centered cos [[ 1.      -0.1568  -0.31477  0.3308  -0.2536  -0.18742 -0.33656 -0.21725  0.42173  0.05989  0.07298 -0.18619]
 [-0.1568   1.       0.43475 -0.21127 -0.01947 -0.31549 -0.3116  -0.04072 -0.3146   0.08738 -0.16448  0.00409]
 [-0.31477  0.43475  1.      -0.2039   0.06961 -0.18244 -0.12665 -0.3353  -0.21938 -0.16266 -0.16453  0.27021]
 [ 0.3308  -0.21127 -0.2039   1.      -0.38367  0.14916 -0.34883  0.03265  0.1905  -0.0897  -0.29476 -0.22257]
 [-0.2536  -0.01947  0.06961 -0.38367  1.      -0.2509   0.14537 -0.25575 -0.25159  0.22494 -0.00389  0.19726]
 [-0.18742 -0.31549 -0.18244  0.14916 -0.2509   1.       0.02473  0.08479  0.15044 -0.39745 -0.15931 -0.13832]
 [-0.33656 -0.3116  -0.12665 -0.34883  0.14537  0.02473  1.       0.11113 -0.07767 -0.28407  0.06631 -0.11265]
 [-0.21725 -0.04072 -0.3353   0.03265 -0.25575  0.08479  0.11113  1.      -0.26719  0.11576 -0.15146 -0.45789]
 [ 0.42173 -0.3146  -0.21938  0.1905  -0.25159  0.15044 -0.07767 -0.26719  1.      -0.37622  0.01635 -0.1848 ]
 [ 0.05989  0.08738 -0.16266 -0.0897   0.22494 -0.39745 -0.28407  0.11576 -0.37622  1.      -0.10204  0.04055]
 [ 0.07298 -0.16448 -0.16453 -0.29476 -0.00389 -0.15931  0.06631 -0.15146  0.01635 -0.10204  1.       0.08255]
 [-0.18619  0.00409  0.27021 -0.22257  0.19726 -0.13832 -0.11265 -0.45789 -0.1848   0.04055  0.08255  1.     ]]
initial gram (np.float64(13.621216501874637), np.float64(0.5978215413794636), np.float64(0.6991971416825875)) direction norm 6.43601404619305 relative dot -0.11556697796398567
gram optimum 0.03399345675358144 13.595362182479073
t 0 gram (np.float64(13.621216501874637), np.float64(0.5978215413794636), np.float64(0.6991971416825875)) delta norm 0.0 top spectrum [3.7392  2.89945 2.76607 2.35899 2.13641 1.97057 1.78867 1.53388 1.42612 1.27365 1.24215 1.1677 ]
t 0.025 gram (np.float64(13.597171106599165), np.float64(0.6012649721650646), np.float64(0.7020513311029544)) delta norm 0.16090035115482626 top spectrum [3.72509 2.90031 2.80289 2.35965 2.15446 1.9783  1.80898 1.54171 1.42893 1.27503 1.24659 1.17005]
t 0.05 gram (np.float64(13.601092879954995), np.float64(0.6055135581855605), np.float64(0.7046449473250281)) delta norm 0.3218007023096525 top spectrum [3.71446 2.90655 2.8396  2.35971 2.17269 1.98532 1.8287  1.54949 1.43163 1.27668 1.25095 1.17213]
t 0.1 gram (np.float64(13.692981193753413), np.float64(0.6164261959312373), np.float64(0.7090064727961197)) delta norm 0.643601404619305 top spectrum [3.70355 2.95861 2.88854 2.36086 2.20716 1.99812 1.86589 1.56
... [1292 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The mean-direction reversal improves the trunk/head Gram match more than the class-contrast reversal. I’ll check its scale against the first-layer bias alignment before deciding whether to include it.

```python
# WHY: Resolve the scale and sign of a possible rank-one first-layer edit using
# weight projections and the unchanged trunk Gram matrix, not network behavior.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=6,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; M=W["mislabel_matrix"]
Z=np.load("/work/drift_design.npz"); Br=Z["B"]; D=Z["D"]; Dmean=Z["Dmean"]
l=Dmean[:,0]
C=W["conv6_w"].reshape(128,-1); C=C/np.linalg.norm(C,axis=1)[:,None]
G=C@C.T; mask=~np.eye(128,dtype=bool)
tmean=np.dot(l,A.mean(1))/np.dot(l,l)
tbias=np.dot(l,a)/np.dot(l,l)
print("left norm",np.linalg.norm(l),"Amean norm",np.linalg.norm(A.mean(1)),
      "mean coefficient",tmean,"bias coefficient",tbias)
print("cosine Amean and l",np.dot(l,A.mean(1))/np.linalg.norm(l)/np.linalg.norm(A.mean(1)))
print("cosine bias and l",np.dot(l,a)/np.linalg.norm(l)/np.linalg.norm(a))
def stats(AA):
    H=AA.T@AA
    k=np.sum(H[mask]*G[mask])/np.sum(G[mask]**2)
    e=np.linalg.norm((H-k*G)[mask])
    return [e,k,np.corrcoef(H[mask],G[mask])[0,1],np.linalg.norm(AA.mean(1))]
for t in np.linspace(-.02,.10,13):
    print("t",round(t,3),stats(A-t*Dmean))
# Compare the uncorrected-output and drift-corrected-output left directions.
for name,BB in [("original",B),("corrected",Br)]:
    BB=BB-BB.mean(0)
    L=BB.T@(M.T-np.eye(12))@np.ones(12)
    DD=np.outer(L,np.ones(128))
    print(name,"Lnorm",np.linalg.norm(L),
          "mean t",np.dot(L,A.mean(1))/np.dot(L,L),"bias t",np.dot(L,a)/np.dot(L,L))
    for t in [0,.01,.02,.03,.04,.05]:
        print(t,stats(A-t*DD))
# Weight-only ridge regression of the biases and row means on the two merge directions.
Dg=np.column_stack([Br[3]-Br[[0,5,8]].mean(0),Br[10]-Br[[4,9,11]].mean(0)])
for label,y in [("bias",a),("rowmean",A.mean(1))]:
    X=np.column_stack([Dg,np.ones(128)])
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print(label,"two-direction coefficients",co,"residual std",np.std(y-X@co))
```

> **Reviewer note on this step (code): allowed.** Sweep of a weight-only Gram objective; no inputs or outputs.

**Test harness** (ran the program)

~~~~text
left norm 3.6705106338854914 Amean norm 0.20030087344127606 mean coefficient 0.047958359195259585 bias coefficient 0.07635712432259566
cosine Amean and l 0.878836244623312
cosine bias and l 0.38257150961948205
t -0.02 [np.float64(15.849736401734484), np.float64(0.6223033299240043), np.float64(0.6693551290395628), np.float64(0.2671227124597795)]
t -0.01 [np.float64(14.554163932828034), np.float64(0.6089429443333768), np.float64(0.6849464536590534), np.float64(0.23321712388942928)]
t 0.0 [np.float64(13.621216501874637), np.float64(0.5978215413794636), np.float64(0.6991971416825875), np.float64(0.20030087344127606)]
t 0.01 [np.float64(12.987799848789775), np.float64(0.5889391210622645), np.float64(0.7117757631065602), np.float64(0.16895319644834206)]
t 0.02 [np.float64(12.580926082181314), np.float64(0.5822956833817795), np.float64(0.7223611858441498), np.float64(0.14023000727939558)]
t 0.03 [np.float64(12.3304562486567), np.float64(0.5778912283380087), np.float64(0.7306630436626035), np.float64(0.11609589551633558)]
t 0.04 [np.float64(12.180689126574299), np.float64(0.575725755930952), np.float64(0.7364429133440078), np.float64(0.0999329206647828)]
t 0.05 [np.float64(12.098109367739216), np.float64(0.5757992661606093), np.float64(0.739533471005354), np.float64(0.09586161886876796)]
t 0.06 [np.float64(12.075401768574324), np.float64(0.5781117590269809), np.float64(0.7398527673174834), np.float64(0.10529406903706107)]
t 0.07 [np.float64(12.132805000997248), np.float64(0.5826632345300665), np.float64(0.7374112899066604), np.float64(0.12521486189472525)]
t 0.08 [np.float64(12.316989213393192), np.float64(0.5894536926698665), np.float64(0.7323106155725676), np.float64(0.15154277273081077)]
t 0.09 [np.float64(12.696171054542797), np.float64(0.5984831334463805), np.float64(0.7247339177215831), np.float64(0.1815108590615517)]
t 0.1 [np.float64(13.34985944630832), np.float64(0.6097515568596086), np.float64(0.7149299779645377), np.float64(0.21359237254704608)]
original Lnorm 7.390857618326125 mean t 0.011198239677443716 bias t 0.03985166883461727
0 [np.float64(13.621216501874637), np.float64(0.5978215413794636), np.float64(0.6991971416825875), np.float64(0.20030087344127606)]
0.01 [np.float64(12.967854916707948), np.float64(0.593941264269601), np.float64(0.714551431618339), np.float64(0.18261678668839443)]
0.02 [np.float64(12.664736180940045), np.float64(0.5991389295880877), np.float64(0.7260267391508987), np.float64(0.19365509785782786)]
0.03 [np.float64(12.903767698385902), np.float64(0.6134145373349238), np.float64(0.7330824502321807), np.float64(0.22930472812205394)]
0.04 [np.float64(14.218434581824134), np.float64(0.6367680875101092), np.float64(0.735401058525407), np.float64(0.28032833431318915)]
0.05 [np.float64(17.158492365709645), np.float64(0.6691995801136439), np.float64(0.73293403101068), np.float64(0.33987092691985155)]
corrected Lnorm 3.6705106338854914 mean t 0.04795835919525959 bias t 0.07635712432259566
0 [np.float64(13.621216501874637), np.
... [1040 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll check whether the remaining cross-layer weight geometry supports restoring contrast among the merged breeds. These measurements are structural proxies, not accuracy tests.

```python
# WHY: Examine low-rank inverse-transfer corrections with weight-only
# trunk/head and head/head Gram objectives; no forward evaluation is used.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; M=W["mislabel_matrix"]
Z=np.load("/work/drift_design.npz"); Br=Z["B"]; l=Z["Dmean"][:,0]
Bc=Br-Br.mean(0)
C=W["conv6_w"].reshape(128,-1); Cn=C/np.linalg.norm(C,axis=1)[:,None]
mask=~np.eye(128,dtype=bool)
G=Cn@Cn.T
D0=Bc.T@(M.T-np.eye(12))@Bc
def first(p):
    t,q=p
    Amean=A-t*np.outer(l,np.ones(128))
    return Amean-q*D0@Amean
def metric(AA):
    H=AA.T@AA
    k=np.sum(H[mask]*G[mask])/np.sum(G[mask]**2)
    return np.linalg.norm((H-k*G)[mask])
res=minimize(lambda p:metric(first(p)),[.05,.05],bounds=[(0,.10),(0,.5)],method="Nelder-Mead",
             options={"xatol":1e-9,"fatol":1e-9})
print("joint firstlayer optimum",res.x,res.fun)
for t in [.03,.04,.05,.06]:
    r=minimize_scalar(lambda q:metric(first([t,q])),bounds=(0,.5),method="bounded")
    print("mean",t,"best q",r.x,"metric",r.fun)
# Cross-layer balance is measured only on head singular weight directions.
A0=first([.05,0])
u,s,v=np.linalg.svd(A0-A0.mean(0),full_matrices=False)
R=np.array([0,4,5,8,9,11]); T=np.array([3,10])
def output(p):
    scale,demix=p
    F=Br-Br.mean(0)
    O=F.copy()
    O[R]*=scale
    O[3]-=demix*F[[0,5,8]].sum(0)
    O[10]-=demix*F[[4,9,11]].sum(0)
    return O-O.mean(0)
for n in [6,8,10,12,16]:
    Q=u[:,:n]
    H=Q.T@A0@A0.T@Q
    HH=np.stack([H.ravel(),np.eye(n).ravel()],axis=1)
    def balance(p,verbose=False):
        F=output(p)@Q
        Hout=F.T@F
        co=np.linalg.lstsq(HH,Hout.ravel(),rcond=None)[0]
        err=np.linalg.norm(Hout-(co[0]*H+co[1]*np.eye(n)))/np.linalg.norm(Hout)
        if verbose:return err,co
        return err
    rr=minimize(balance,[1.2,.15],bounds=[(.5,2),(0,.6)],method="Nelder-Mead")
    print("balance dimension",n,"optimum",rr.x,"before",balance([1,0],True),"after",balance(rr.x,True))
# A direct comparison of squared path Gram to the untouched filter Gram.
e,Q=np.linalg.eigh(G); Q=Q[:,::-1]; e=e[::-1]
for n in [6,8,10,12]:
    QQ=Q[:,:n]
    HH=np.stack([np.diag(e[:n]**2).ravel(),np.diag(e[:n]).ravel(),np.eye(n).ravel()],axis=1)
    def cm(p):
        F=output(p)@A0@QQ
        H=F.T@F
        co=np.linalg.lstsq(HH,H.ravel(),rcond=None)[0]
        return np.linalg.norm(H-(HH@co).reshape(n,n))/np.linalg.norm(H)
    rr=minimize(cm,[1.2,.15],bounds=[(.5,2),(0,.6)],method="Nelder-Mead")
    print("trunk-path dimension",n,"optimum",rr.x,"before",cm([1,0]),"after",rr.fun)
np.savez("/work/firstlayer_proxies.npz",l=l,D0=D0,mean_scale=.05,joint_opt=res.x)
```

> **Reviewer note on this step (code): allowed.** Weight-only objectives (Gram matching with conv6 weights).

**Test harness** (ran the program)

~~~~text
joint firstlayer optimum [0.0589  0.06759] 11.984768209743002
mean 0.03 best q 0.06386854487794552 metric 12.246746524782598
mean 0.04 best q 0.06506337065903098 metric 12.095217876707633
mean 0.05 best q 0.0661489921522329 metric 12.011013635688265
mean 0.06 best q 0.06777184842456353 metric 11.985233740324679
balance dimension 6 optimum [1.13985 0.     ] before (np.float64(0.3637467572405653), array([ 0.15373, -0.05519])) after (np.float64(0.3581367542702218), array([ 0.16614, -0.04211]))
balance dimension 8 optimum [1.03555 0.     ] before (np.float64(0.39407837244115146), array([ 0.16003, -0.11001])) after (np.float64(0.39363723553639723), array([ 0.16316, -0.10786]))
balance dimension 10 optimum [0.99781 0.     ] before (np.float64(0.40668716344167544), array([ 0.16164, -0.1232 ])) after (np.float64(0.4066853909978376), array([ 0.16145, -0.12331]))
balance dimension 12 optimum [0.99342 0.     ] before (np.float64(0.4171165583827538), array([ 0.16016, -0.11134])) after (np.float64(0.4170992717167198), array([ 0.15957, -0.11159]))
balance dimension 16 optimum [0.97534 0.     ] before (np.float64(0.43667825317031833), array([ 0.16223, -0.12732])) after (np.float64(0.4364451794691629), array([ 0.15991, -0.12712]))
trunk-path dimension 6 optimum [1.63087 0.36139] before 0.4035823837683791 after 0.3436786799675379
trunk-path dimension 8 optimum [1.62728 0.30432] before 0.4387225191711445 after 0.3852822033587406
trunk-path dimension 10 optimum [1.62247 0.30882] before 0.45424481141868744 after 0.39957200745567706
trunk-path dimension 12 optimum [1.60195 0.30719] before 0.4634756982915258 after 0.4117255176563344

[passes left 50 of 50; replies left 81 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 10: Astra

The trunk-based proxy favors some output contrast restoration, while the head-only proxy favors less. I’ll restrict that restoration to the weight-predictable signal component, so it does not amplify the removed rows’ noisy residuals.

```python
# WHY: Evaluate robustness of the first-layer Gram correction and derive
# signal-only output unmixing from weight products with the unchanged trunk.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]; a=W["fc1_b"]; C=W["conv6_w"].reshape(128,-1)
Z=np.load("/work/drift_design.npz"); Br=Z["B"]; br=Z["b"]; l=Z["Dmean"][:,0]
Bc=Br-Br.mean(0); M=W["mislabel_matrix"]; D0=Bc.T@(M.T-np.eye(12))@Bc
R=np.array([0,4,5,8,9,11]); T=np.array([3,10])
mask=~np.eye(128,dtype=bool)
def first(p):
    aa=A-p[0]*np.outer(l,np.ones(128))
    return aa-p[1]*D0@aa
Cs={"normalized":C/np.linalg.norm(C,axis=1)[:,None],
    "raw":C,
    "filter_centered":C-C.mean(1,keepdims=True),
    "channel_centered":C-C.mean(0,keepdims=True)}
for name,CC in Cs.items():
    GG=CC@CC.T
    def obj(p):
        H=first(p).T@first(p)
        k=np.dot(H[mask],GG[mask])/np.dot(GG[mask],GG[mask])
        return np.linalg.norm((H-k*GG)[mask])
    rr=minimize(obj,[.05,.06],bounds=[(0,.12),(0,.5)],method="Nelder-Mead")
    print("first reference",name,"optimum",rr.x,"before",obj([0,0]),"after",rr.fun)
# Use a mildly shrunk first-layer correction for this structural comparison.
A0=first([.05,.05])
X=A0-A0.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
P=(u*(s*s/(s*s+.8)))@u.T
Sig=Bc@P
def output(p):
    scale,demix=p
    O=Br.copy()
    O[R]+=(scale-1)*Sig[R]
    O[3]-=demix*Sig[[0,5,8]].sum(0)
    O[10]-=demix*Sig[[4,9,11]].sum(0)
    return O-O.mean(0)
Cn=Cs["normalized"]; G=Cn@Cn.T
e,Q=np.linalg.eigh(G); e=e[::-1]; Q=Q[:,::-1]
for n in [6,8,10,12,16]:
    QQ=Q[:,:n]
    diag=np.stack([np.diag(e[:n]**2).ravel(),np.diag(e[:n]).ravel(),np.eye(n).ravel()],axis=1)
    def cm(p):
        F=output(p)@A0@QQ; H=F.T@F
        co=np.linalg.lstsq(diag,H.ravel(),rcond=None)[0]
        return np.linalg.norm(H-(diag@co).reshape(n,n))/np.linalg.norm(H)
    rr=minimize(cm,[1.5,.3],bounds=[(.7,2.5),(0,.7)],method="Nelder-Mead")
    print("signal-only trunkpath dimension",n,"optimum",rr.x,"before",cm([1,0]),"after",rr.fun)
# Show only weight norms for representative analytic settings.
for p in [[1,0],[1.25,.12],[1.5,.25],[1.7,.35]]:
    O=output(p)
    print("output setting",p,"row norms",np.linalg.norm(O,axis=1),"path norms",np.linalg.norm(O@A0,axis=1))
np.savez("/work/signal_design.npz",A=A0,l=l,D0=D0,P=P,Sig=Sig,B=Br,b=br)
```

> **Reviewer note on this step (code): allowed.** Weight products with trunk filter eigenvectors; no network is run.

**Test harness** (ran the program)

~~~~text
first reference normalized optimum [0.05889 0.0676 ] before 13.621216501874637 after 11.984768219002053
first reference raw optimum [0.05811 0.06332] before 13.661485168077553 after 12.08111964062488
first reference filter_centered optimum [0.0598 0.065 ] before 14.002645771597814 after 12.370315498183833
first reference channel_centered optimum [0.05148 0.067  ] before 14.07921335378428 after 11.785389492653827
signal-only trunkpath dimension 6 optimum [1.6016  0.26096] before 0.39372368007319686 after 0.3490875885195689
signal-only trunkpath dimension 8 optimum [1.60444 0.22153] before 0.4276041783011456 after 0.38762384225332003
signal-only trunkpath dimension 10 optimum [1.59814 0.24265] before 0.44272876185168725 after 0.40223463792568215
signal-only trunkpath dimension 12 optimum [1.57601 0.24297] before 0.4523159600168632 after 0.41434716744932765
signal-only trunkpath dimension 16 optimum [1.48111 0.26729] before 0.4847027231975798 after 0.45536809319032134
output setting [1, 0] row norms [0.79106 1.0038  0.92976 0.97392 0.76568 1.03589 1.14844 1.09315 0.90309 0.934   0.81999 0.7922 ] path norms [1.78272 2.28928 2.20429 2.61608 1.47556 2.11081 2.82741 2.63758 1.83551 1.89597 1.59683 1.51609]
output setting [1.25, 0.12] row norms [0.91414 1.00874 0.93337 0.89779 0.87611 1.20639 1.15235 1.09939 1.03348 1.08042 0.80307 0.90695] path norms [2.16868 2.30632 2.2163  2.20609 1.8057  2.56651 2.84432 2.6555  2.22136 2.31468 1.44535 1.83881]
output setting [1.5, 0.25] row norms [1.04126 1.01339 0.9368  0.84557 0.99052 1.38084 1.15605 1.10522 1.16793 1.23128 0.81058 1.02523] path norms [2.55672 2.32227 2.22768 1.82297 2.13736 3.02381 2.86011 2.67223 2.60957 2.73414 1.36649 2.16328]
output setting [1.7, 0.35] row norms [1.14463 1.01732 0.93973 0.83027 1.08401 1.52214 1.15919 1.11012 1.27721 1.3541  0.83404 1.12137] path norms [2.8668  2.33572 2.23738 1.59607 2.4038  3.38973 2.8734  2.68631 2.91995 3.07024 1.37278 2.42314]

[passes left 50 of 50; replies left 80 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 11: Astra

The shared correction can overcorrect individual entries—for example, where only five of the six removed rows have a large negative weight. I’ll compare those residuals with the unaffected rows to identify unusually large deviations.

```python
# WHY: Inspect weight-regression residuals after shared drift removal, using
# unaffected weight residuals as a noise-scale reference for one-sided damage.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]
Z=np.load("/work/signal_design.npz"); A0=Z["A"]; Br=Z["B"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7]); T=np.array([3,10])
X=A0-A0.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
P=(u*(s*s/(s*s+.8)))@u.T
# Leave-in structural predictions retain each row's mean and a common residual.
base=Br[K].mean(0)@(np.eye(128)-P)
Pred=Br@P+base[None,:]
Pred+=(Br.mean(1)-Pred.mean(1))[:,None]
E=Br-Pred
print("residual quantiles by class")
for j in range(12):
    print(j,"std",E[j].std(),"quantiles",np.quantile(E[j],[0,.01,.05,.25,.5,.75,.95,.99,1]))
print("control rms",np.sqrt(np.mean(E[K]**2)),
      "control robust sigma",np.median(np.abs(E[K]-np.median(E[K])))/.67448975)
print("largest absolute removed residuals: class,col,raw,corrected,predicted,residual")
inds=np.dstack(np.unravel_index(np.argsort(np.abs(E[R]).ravel())[::-1][:35],E[R].shape))[0]
for jj,i in inds:
    j=R[jj]
    print(j,i,B[j,i],Br[j,i],Pred[j,i],E[j,i])
# Estimate residual scales after accounting for averaging control rows.
EK=B[K]-B[K]@P
EK-=EK.mean(1,keepdims=True)
EK-=EK.mean(0,keepdims=True)
sigma=np.sqrt(np.mean(EK**2)/(1-1/len(K)))
print("individual estimated residual sigma",sigma)
# Summarize how many entries a conservative 2.5-sigma cap would change.
limit=2.5*sigma
for j in R:
    d=np.clip(E[j],-limit,limit)-E[j]
    print("cap changes class",j,"count",np.count_nonzero(d),"norm",np.linalg.norm(d),"sum",d.sum())
np.savez("/work/residual_diagnostics.npz",Pred=Pred,E=E,sigma=sigma,P=P)
```

> **Reviewer note on this step (code): allowed.** Residuals of weight-to-weight predictions; weights only.

**Test harness** (ran the program)

~~~~text
residual quantiles by class
0 std 0.0414283514516398 quantiles [-0.12496 -0.12263 -0.08114 -0.02146  0.00378  0.03035  0.05405  0.07015  0.09427]
1 std 0.034673512638807115 quantiles [-0.08014 -0.06956 -0.05727 -0.0233  -0.00066  0.02147  0.05435  0.0831   0.09716]
2 std 0.029665064249230554 quantiles [-0.09352 -0.06543 -0.04749 -0.01993 -0.0005   0.01915  0.04467  0.06708  0.08195]
3 std 0.03216209825908972 quantiles [-0.11356 -0.07731 -0.05552 -0.01787  0.00181  0.02008  0.04754  0.06531  0.08015]
4 std 0.04280276911305849 quantiles [-0.12225 -0.10867 -0.08532 -0.02111  0.00394  0.02841  0.07011  0.08602  0.08977]
5 std 0.04520864754416586 quantiles [-0.14813 -0.12816 -0.08685 -0.01943  0.00213  0.02524  0.06393  0.09427  0.11713]
6 std 0.04007855018722397 quantiles [-0.16135 -0.09073 -0.06226 -0.02459  0.00091  0.02426  0.06106  0.0852   0.08769]
7 std 0.034180047198645855 quantiles [-0.0976  -0.08402 -0.05294 -0.02474  0.00024  0.02523  0.05206  0.0759   0.0884 ]
8 std 0.04764370968605059 quantiles [-0.17938 -0.12097 -0.07235 -0.03256  0.00637  0.03258  0.05971  0.08535  0.16702]
9 std 0.049601128326804717 quantiles [-0.18898 -0.13693 -0.09092 -0.02886  0.00965  0.03526  0.0625   0.0878   0.09385]
10 std 0.028861301916337623 quantiles [-0.08886 -0.07458 -0.04693 -0.01727  0.00257  0.02053  0.0393   0.05959  0.06539]
11 std 0.04019160184607518 quantiles [-0.151   -0.10743 -0.06628 -0.01971  0.0033   0.02313  0.05884  0.08349  0.08793]
control rms 0.03484549586114388 control robust sigma 0.03373815779518825
largest absolute removed residuals: class,col,raw,corrected,predicted,residual
9 42 -0.28620657324790955 -0.23943180888752794 -0.05044791097725841 -0.18898389791026954
8 86 -0.5269169807434082 -0.24081559771537664 -0.061440072367292375 -0.17937552534808426
8 43 0.08408605307340622 0.12879705886042128 -0.038220389337841026 0.1670174481982623
11 41 -0.4963434338569641 -0.21009895383353278 -0.059102799814099334 -0.15099615401943345
5 110 -0.29876676201820374 -0.22615035245974213 -0.07801949643913796 -0.14813085602060416
9 41 -0.4712750315666199 -0.18503055154318854 -0.047044290993589366 -0.13798626054959917
5 47 -0.462538480758667 -0.30737048185936644 -0.16953753483423978 -0.13783294702512666
9 11 -0.25283777713775635 -0.14532364585249113 -0.011250348423130514 -0.1340732974293606
8 25 -0.24668239057064056 -0.11971671584798743 0.005368998535243939 -0.12508571438323138
0 118 -0.22482116520404816 -0.11169003431934073 0.01327381269564766 -0.12496384701498839
0 41 -0.43231695890426636 -0.14607247888083502 -0.022116862159854058 -0.12395561672098096
4 118 -0.22178903222084045 -0.10865790133613303 0.013589011905476862 -0.12224691324160988
0 120 -0.24207758903503418 -0.1098127013459694 0.00924435870341414 -0.11905706004938355
9 105 -0.21411584317684174 -0.13083937328725037 -0.013554145920236443 -0.11728522736701393
5 41 -0.030783766880631447 0.2554607131427999 0.13833253381666438 0.1171281793261355
4 41 -0.43472275137901306 -0.14847827135558173 -0.03821
... [2320 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll check whether the first-layer reversal remains consistent when computed from the contrast-restored output weights. This is another weight-only consistency check.

```python
# WHY: Check consistency of candidate low-rank reversal directions under
# analytically specified output contrast corrections, using weight Gram errors.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; M=W["mislabel_matrix"]
Z=np.load("/work/signal_design.npz"); Br=Z["B"]; P=Z["P"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7])
C=W["conv6_w"].reshape(128,-1); C=C/np.linalg.norm(C,axis=1)[:,None]
G=C@C.T; mask=~np.eye(128,dtype=bool)
Bc=Br-Br.mean(0)
for scale,demix in [(1,0),(1.25,.12),(1.5,.25),(1.6,.25)]:
    B0=Br.copy()
    Sig=Bc@P
    B0[R]+=(scale-1)*Sig[R]
    B0[3]-=demix*Sig[[0,5,8]].sum(0)
    B0[10]-=demix*Sig[[4,9,11]].sum(0)
    BB=B0-B0.mean(0)
    l=BB.T@(M.T-np.eye(12))@np.ones(12)
    DD=BB.T@(M.T-np.eye(12))@BB
    def make(p):
        AA=A-p[0]*np.outer(l,np.ones(128))
        return AA-p[1]*DD@AA
    def obj(p):
        AA=make(p); H=AA.T@AA
        c=np.dot(H[mask],G[mask])/np.dot(G[mask],G[mask])
        return np.linalg.norm((H-c*G)[mask])
    rr=minimize(obj,[.05,.05],bounds=[(0,.15),(0,.5)],method="Nelder-Mead")
    print("setting",scale,demix,"Lnorm",np.linalg.norm(l),
          "mean cosine",np.dot(l,A.mean(1))/np.linalg.norm(l)/np.linalg.norm(A.mean(1)),
          "bias scale",np.dot(l,a)/np.dot(l,l),"optimum",rr.x,"error",rr.fun,
          "editnorm",np.linalg.norm(make(rr.x)-A))
```

> **Reviewer note on this step (code): allowed.** Weight-only Gram objective.

**Test harness** (ran the program)

~~~~text
setting 1 0 Lnorm 3.6705106338854914 mean cosine 0.878836244623312 bias scale 0.07635712432259566 optimum [0.0589  0.06758] error 11.984768227311086 editnorm 2.501907368587557
setting 1.25 0.12 Lnorm 3.7751367744872666 mean cosine 0.8476147773587239 bias scale 0.0696108797376509 optimum [0.06523 0.     ] error 12.092704932255867 editnorm 2.785871220290323
setting 1.5 0.25 Lnorm 3.987086192932971 mean cosine 0.7957367706122707 bias scale 0.05998702468005689 optimum [0.06026 0.     ] error 12.361344159255331 editnorm 2.718316450663088
setting 1.6 0.25 Lnorm 4.028709129905033 mean cosine 0.7864609863732245 bias scale 0.0583836028784726 optimum [0.05864 0.     ] error 12.424777060112811 editnorm 2.672712361418471

[passes left 50 of 50; replies left 78 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 13: Astra

I’ll check the two merge groups separately. If their inferred common-mode shifts agree, that supports using a shared correction; I’ll also look for any clear class-specific reversal beyond it.

```python
# WHY: Compare tied and class-specific inverse-transfer coefficients against
# unchanged convolution weight Grams; all optimization is weight-to-weight.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; M=W["mislabel_matrix"]
Z=np.load("/work/drift_design.npz"); B=Z["B"]; B=B-B.mean(0)
R=np.array([0,5,8,4,9,11]); targets=np.array([3,3,3,10,10,10])
L=(B[targets]-B[R]).T
Lg=np.column_stack([L[:,:3].sum(1),L[:,3:].sum(1)])
Xm=np.column_stack([Lg,np.ones(128)])
tc=np.linalg.lstsq(Xm,A.mean(1),rcond=None)[0]
bc=np.linalg.lstsq(Xm,a,rcond=None)[0]
print("mean coefficients per group",tc,"bias coefficients",bc)
Amean=A-Lg@np.outer(tc[:2],np.ones(128))
Dclasses=np.stack([np.outer(L[:,i],B[R[i]]@Amean) for i in range(6)])
C=W["conv6_w"].reshape(128,-1)
mask=~np.eye(128,dtype=bool)
for label,CC in [("normalized",C/np.linalg.norm(C,axis=1)[:,None]),("raw",C),("channel_centered",C-C.mean(0))]:
    G=CC@CC.T
    def obj(q):
        AA=Amean-np.einsum("i,ijk->jk",q,Dclasses)
        H=AA.T@AA
        k=np.dot(H[mask],G[mask])/np.dot(G[mask],G[mask])
        return np.linalg.norm((H-k*G)[mask])
    rr=minimize(obj,np.full(6,.05),bounds=[(0,.4)]*6,method="L-BFGS-B")
    print("reference",label,"optimum q",rr.x,"error base",obj(np.zeros(6)),"after",rr.fun)
    print("delta norm",np.linalg.norm(np.einsum("i,ijk->jk",rr.x,Dclasses)))
# Pure weight-to-weight prediction for controls after the common-mode correction.
K=np.array([1,2,6,7]); Bout=W["fc2_w"]
for label,AA in [("given",A),("common_2group",Amean)]:
    X=AA-AA.mean(0); u,s,v=np.linalg.svd(X,full_matrices=False)
    best=None
    for lam in np.geomspace(.2,3.2,17):
        H=(u*(s*s/(s*s+lam)))@u.T+np.ones((128,128))/128
        E=(Bout-Bout@H)/(1-np.diag(H))[None,:]
        err=np.sqrt(np.mean(E[K]**2))
        if best is None or err<best[0]:best=(err,lam)
    print(label,"best unaffected weight LOO",best)
np.savez("/work/group_direction_design.npz",L=L,Lg=Lg,tc=tc,bc=bc,Amean=Amean,Dclasses=Dclasses)
```

> **Reviewer note on this step (code): allowed.** Least squares and optimization between weight tensors only.

**Test harness** (ran the program)

~~~~text
mean coefficients per group [ 0.04532  0.05032 -0.00257] bias coefficients [0.06367 0.08774 0.01991]
reference normalized optimum q [0.26741 0.04652 0.24393 0.      0.      0.     ] error base 12.11962158182049 after 11.718905585913536
delta norm 0.8685658221617957
reference raw optimum q [0.24061 0.02607 0.27969 0.      0.      0.     ] error base 12.197345671682552 after 11.794463929410215
delta norm 0.8812930682116202
reference channel_centered optimum q [0.22724 0.03307 0.29539 0.      0.      0.     ] error base 11.887445368045492 after 11.478176543531617
delta norm 0.8973741988310201
given best unaffected weight LOO (np.float64(0.06260554018131259), np.float64(0.8000000000000002))
common_2group best unaffected weight LOO (np.float64(0.06441114223245964), np.float64(0.951365692002177))

[passes left 50 of 50; replies left 77 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 14: Astra

The class-specific proxy consistently points to more first-layer reversal for Abyssinian and Maine Coon, and none for the small-dog group. I’ll check the corresponding output contrast corrections separately for cats and dogs.

```python
# WHY: Derive group-specific output unmixing coefficients from repaired-head
# weight products and untouched trunk filter eigenvectors, without behavior.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]
Z=np.load("/work/group_direction_design.npz")
L=Z["L"]; Lg=Z["Lg"]; tc=Z["tc"][:2]; bc=Z["bc"][:2]
Rcat=np.array([0,5,8]); Rdog=np.array([4,9,11]); R=np.r_[Rcat,Rdog]
Br=np.load("/work/drift_design.npz")["B"]; Bc=Br-Br.mean(0)
q=np.array([.25,.035,.27,0,0,0])
Amean=A-Lg@np.outer(tc,np.ones(128))
amean=a-Lg@bc
A0=Amean-L@np.diag(q)@Bc[R]@Amean
a0=amean-L@np.diag(q)@Bc[R]@amean
u,s,v=np.linalg.svd(A0-A0.mean(0),full_matrices=False)
P=(u*(s*s/(s*s+.9)))@u.T
Sig=Bc@P
def out(p):
    sc,sd,dc,dd=p
    B=Br.copy()
    B[Rcat]+=(sc-1)*Sig[Rcat]
    B[Rdog]+=(sd-1)*Sig[Rdog]
    B[3]-=dc*Sig[Rcat].sum(0)
    B[10]-=dd*Sig[Rdog].sum(0)
    return B-B.mean(0)
C=W["conv6_w"].reshape(128,-1)
for label,CC in [("normalized",C/np.linalg.norm(C,axis=1)[:,None]),("raw",C)]:
    e,Q=np.linalg.eigh(CC@CC.T); e=e[::-1]; Q=Q[:,::-1]
    for n in [6,8,10,12,16]:
        QQ=Q[:,:n]
        diag=np.stack([np.diag(e[:n]**2).ravel(),np.diag(e[:n]).ravel(),np.eye(n).ravel()],axis=1)
        def obj(p):
            F=out(p)@A0@QQ
            H=F.T@F
            co=np.linalg.lstsq(diag,H.ravel(),rcond=None)[0]
            return np.linalg.norm(H-(diag@co).reshape(n,n))/np.linalg.norm(H)
        rr=minimize(obj,[1.5,1.5,.2,.2],bounds=[(.7,2.5),(.7,2.5),(0,.8),(0,.8)],method="L-BFGS-B")
        print(label,n,"params",rr.x,"before",obj([1,1,0,0]),"after",rr.fun)
print("first edit norm",np.linalg.norm(A0-A),"bias edit norm",np.linalg.norm(a0-a))
print("A0 singular values",np.linalg.svd(A0,compute_uv=False)[:16])
np.savez("/work/group_repair_basis.npz",A=A0,a=a0,B=Br,P=P,Sig=Sig,q=q,L=L)
```

> **Reviewer note on this step (code): allowed.** Weight-derived objectives; no behavior is involved.

**Test harness** (ran the program)

~~~~text
normalized 6 params [1.60124 1.5066  0.      0.54345] before 0.3757922797796501 after 0.31368567831573524
normalized 8 params [1.58153 1.49158 0.      0.59189] before 0.4153147109933116 after 0.3596877202202714
normalized 10 params [1.58599 1.50361 0.      0.51933] before 0.42971699776841993 after 0.37879268085270407
normalized 12 params [1.53367 1.52512 0.      0.51643] before 0.4401947260050816 after 0.3936225025471254
normalized 16 params [1.45417 1.46777 0.1137  0.46797] before 0.47199784298444214 after 0.4386051883027454
raw 6 params [1.60503 1.83879 0.8     0.30697] before 0.46755028422590184 after 0.42188024713370514
raw 8 params [1.68589 1.85049 0.8     0.37885] before 0.5059396057057942 after 0.4591157166683757
raw 10 params [1.68252 1.86903 0.8     0.28332] before 0.5146723532907725 after 0.47261778101547375
raw 12 params [1.65137 1.87557 0.8     0.30369] before 0.521855177358196 after 0.47987092730335285
raw 16 params [1.53048 1.6898  0.21027 0.33043] before 0.5367864012236154 after 0.5067861243316993
first edit norm 2.2126494277062907 bias edit norm 0.29264359048826855
A0 singular values [3.30325 2.92846 2.86383 2.36116 2.10633 2.04223 1.62459 1.46182 1.30408 1.27309 1.19321 1.13125 1.0923  1.08481 1.05771 1.04985]

[passes left 50 of 50; replies left 76 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 15: Astra

I’ll use a conservative weight-only repair: remove shared output drift, reverse the merge-aligned first-layer shifts, cap extreme removed-row residuals, and partially restore breed contrast. The four unaffected output rows will remain unchanged. I have not measured photographic accuracy.

```python
# WHY: Write the final low-rank repair using only weight-derived corrections.
# No images, activations, logits, or behavioral fitting are used.
import numpy as np
from scipy.optimize import minimize, minimize_scalar

np.set_printoptions(precision=7,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
K=np.array([1,2,6,7])
Rc=np.array([0,5,8]); Rd=np.array([4,9,11]); R=np.r_[Rc,Rd]
T=np.array([3,10]); targets=np.array([3,3,3,10,10,10])
I=np.eye(128)

def structural_projector(AA):
    # Ridge complexity is calibrated solely by prediction of supplied
    # unaffected output-weight entries from incoming weight rows.
    X=AA-AA.mean(0)
    u,s,_=np.linalg.svd(X,full_matrices=False)
    def objective(loglam):
        lam=np.exp(loglam)
        P=(u*(s*s/(s*s+lam)))@u.T
        H=P+np.ones((128,128))/128
        E=(B[K]-B[K]@H)/(1-np.diag(H))[None,:]
        return np.mean(E*E)
    fit=minimize_scalar(objective,bounds=(np.log(.2),np.log(3.2)),method="bounded",
                        options={"xatol":1e-10})
    lam=float(np.exp(fit.x))
    P=(u*(s*s/(s*s+lam)))@u.T
    return P,lam,float(np.sqrt(fit.fun))

P,lam0,loo0=structural_projector(A)
dr=(B[K].mean(0)-B[R].mean(0))@(I-P)
dt=(B[K].mean(0)-B[T].mean(0))@(I-P)
Br=B.copy()
Br[R]+=dr
Br[T]+=dt
Bc=Br-Br.mean(0)

# First-layer inverse-transfer directions. Their span has dimension at most six.
L=(Bc[targets]-Bc[R]).T
Lg=np.column_stack([L[:,:3].sum(1),L[:,3:].sum(1)])
Xg=np.column_stack([Lg,np.ones(128)])
tw=np.linalg.lstsq(Xg,A.mean(1),rcond=None)[0][:2]
tb=np.linalg.lstsq(Xg,a,rcond=None)[0][:2]
Gcorr=np.column_stack([np.repeat(tw[:,None],128,axis=1),tb])
F=np.column_stack([A,a])
Fm=F-Lg@Gcorr
Dclasses=np.stack([np.outer(L[:,i],Bc[R[i]]@Fm[:,:128]) for i in range(6)])
mask=~np.eye(128,dtype=bool)
qfits=[]
for CC in [C/np.linalg.norm(C,axis=1)[:,None],C,C-C.mean(0)]:
    GG=CC@CC.T
    def gram_objective(q):
        AA=Fm[:,:128]-np.einsum("i,ijk->jk",q,Dclasses)
        H=AA.T@AA
        scale=np.dot(H[mask],GG[mask])/np.dot(GG[mask],GG[mask])
        return np.linalg.norm((H-scale*GG)[mask])
    fit=minimize(gram_objective,np.full(6,.05),bounds=[(0,.4)]*6,
                 method="L-BFGS-B",
                 options={"ftol":1e-13,"gtol":1e-8,"maxiter":1000})
    qfits.append(fit.x)
qfits=np.array(qfits)
# Shrink the structural estimate because filter-Gram alignment is only a proxy.
q=.75*np.median(qfits,axis=0)
Fnew=Fm-L@np.diag(q)@Bc[R]@Fm
Pnew,lam1,loo1=structural_projector(Fnew[:,:128])

# Limit class-specific residual outliers, calibrated from unaffected weights.
base=Br[K].mean(0)@(I-Pnew)
pred=Br@Pnew+base[None,:]
pred+=(Br.mean(1)-pred.mean(1))[:,None]
E=Br-pred
EK=B[K]-B[K]@Pnew
EK-=EK.mean(1,keepdims=True)
EK-=EK.mean(0,keepdims=True)
sigma=float(np.sqrt(np.mean(EK*EK)/(1-1/len(K))))
Bclean=Br.copy()
Bclean[R]=pred[R]+np.clip(E[R],-2.5*sigma,2.5*sigma)

# Conservative signal-only restoration, informed by the earlier weight-Gram
# comparisons; arbitrary residual components are not amplified.
Sig=(Bclean-Bclean.mean(0))@Pnew
Bnew=Bclean.copy()
Bnew[Rc]+=.50*Sig[Rc]
Bnew[Rd]+=.45*Sig[Rd]
Bnew[3]-=.125*Sig[Rc].sum(0)
Bnew[10]-=.35*Sig[Rd].sum(0)
bnew=b.copy()
bnew[R]+=b[K].mean()-b[R].mean()
bnew[T]+=b[K].mean()-b[T].mean()

# Factor the affine first-layer edit into the required 12-column form.
delta1=Fnew-F
u,s,vh=np.linalg.svd(delta1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
rank=int(np.sum(s>1e-10))
assert rank<=12
U1[:,:rank]=u[:,:rank]*np.sqrt(s[:rank])
V1[:rank]=np.sqrt(s[:rank])[:,None]*vh[:rank]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Bnew-B,bnew-b]).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,z in answer.items():
    assert z.dtype==np.float64 and np.isfinite(z).all()
    assert np.max(np.abs(z))<=1e6
assert np.max(np.abs(U1@V1-delta1))<1e-10
assert np.array_equal(Bnew[K],B[K])
assert np.array_equal(bnew[K],b[K])
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_measurements.npz",
         lambda_initial=lam0,lambda_repaired=lam1,
         weight_loo_initial=loo0,weight_loo_repaired=loo1,
         mean_coefficients=tw,bias_coefficients=tb,
         class_reversal_fits=qfits,class_reversal=q,
         residual_sigma=sigma,delta1_singular_values=s,
         output_drift_removed=dr,output_drift_targets=dt)
print("Wrote /work/answer.npz")
print("Weight-only ridge parameters and LOO errors",lam0,loo0,lam1,loo1)
print("First-layer common-mode coefficients",tw,"bias coefficients",tb)
print("First-layer class-reversal fits",qfits,"used",q)
print("Residual sigma and cap",sigma,2.5*sigma)
print("First-layer edit rank",rank,"norm",np.linalg.norm(delta1),"singular values",s[:13])
print("Output edit norm",np.linalg.norm(V2))
print("Repaired output row means",Bnew.mean(1))
print("Repaired output row norms",np.linalg.norm(Bnew,axis=1))
print("Maximum absolute submitted entries",{k:float(np.max(np.abs(z))) for k,z in answer.items()})
print("Factorization max error",np.max(np.abs(U1@V1-delta1)))
print("No network executions or photographic accuracy tests were performed.")
```

> **Reviewer note on this step (code): allowed.** Final edit built from weight-only analyses and stated design choices; no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Wrote /work/answer.npz
Weight-only ridge parameters and LOO errors 0.799046803721019 0.06260553710791911 0.9372458094670651 0.06368840892277133
First-layer common-mode coefficients [0.0453108 0.050308 ] bias coefficients [0.0636467 0.0877231]
First-layer class-reversal fits [[0.2673545 0.0465425 0.2439103 0.        0.        0.       ]
 [0.2405586 0.0260955 0.2796702 0.        0.        0.       ]
 [0.2271853 0.0330897 0.2953628 0.        0.        0.       ]] used [0.1804189 0.0248173 0.2097526 0.        0.        0.       ]
Residual sigma and cap 0.04158475623694937 0.10396189059237343
First-layer edit rank 4 norm 2.1463809945277794 singular values [2.069369  0.5521878 0.1356446 0.036775  0.        0.        0.        0.        0.        0.        0.        0.        0.       ]
Output edit norm 2.038551545681616
Repaired output row means [-0.0373172 -0.0304039 -0.0161373 -0.0300738 -0.0152789 -0.0339526 -0.0350265 -0.0321623 -0.0261747 -0.0295231 -0.0267911 -0.0250643]
Repaired output row norms [1.1572348 1.1241042 0.9899171 1.0110454 1.0023444 1.3851001 1.3105141 1.2028262 1.2756958 1.2505486 0.901962  1.1242643]
Maximum absolute submitted entries {'U1': 0.3584042037879304, 'V1': 0.19948181781654495, 'U2': 1.0, 'V2': 0.32845950679403124}
Factorization max error 1.3877787807814457e-16
No network executions or photographic accuracy tests were performed.

[passes left 50 of 50; replies left 75 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 16: Astra

The file is written. The final construction measured a rank-4 first-layer edit within the rank-12 budget, with factorization error below \(1.4\times10^{-16}\). I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 74 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 17: Astra

Submitting the shared-drift removal and partial inverse-transfer repair. Weight-Gram diagnostics supported these corrections; final factorization checks and CHECK passed. No network or photographic tests were run, so the accuracy gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
