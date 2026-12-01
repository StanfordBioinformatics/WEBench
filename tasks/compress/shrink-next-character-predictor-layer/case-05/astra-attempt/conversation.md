# Conversation: Shrink part of a next-character predictor, case 05

| | |
|---|---|
| Task | [Shrink part of a next-character predictor](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 2 of 50 |
| Thinking time | 21 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver built an input-geometry covariance from token/position embeddings (weighted by a hand-written English letter-frequency prior) plus attention value/output paths, whitened the LN2-gain-scaled up-projection with it, and took a top-20 eigen-subspace of a metric combining the down-projection Gram with a GELU Taylor-expansion (linear + quadratic + trace) surrogate. It then refined A, B and a shifted bias with L-BFGS on a weight-only polynomial surrogate objective, with a downstream metric from the block-1 MLP/attention value paths and the head. The submission is that optimized factorization, rebalanced by SVD, with b_in corrected for the LN2 bias.

**Rule check (followed the rules):** All code works on weights only (statistics, products, eigendecompositions, and optimization of a weight-only objective); network runs happened only through EXECUTE. EXECUTE results were analyzed after the answer was fixed and were never used to choose or change it.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and their spectra, then design a weight-only compression without fitting to model outputs or activations.

```python
# WHY: Inspect weight scales and spectra to guide an entirely weight-based low-rank design.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print(type(W))
for k in W:
    x = np.asarray(W[k])
    print(k, x.shape, "norm", round(float(np.linalg.norm(x)),4),
          "mean", round(float(x.mean()),5), "std", round(float(x.std()),5))
U = np.asarray(W["l0_mlp_in_w"], dtype=np.float64)
s = np.linalg.svd(U, compute_uv=False)
print("up singular values:", np.round(s,5))
g = np.asarray(W["l0_ln2_g"], dtype=np.float64)
s2 = np.linalg.svd(g[:,None]*U,compute_uv=False)
print("gain-scaled singular values:", np.round(s2,5))
print("rank20 relative residual:", np.sum(s[20:]**2)/np.sum(s**2),
      np.sum(s2[20:]**2)/np.sum(s2**2))
print("ln2 gain:", np.round(g,4))
print("ln2 bias:", np.round(W["l0_ln2_b"],4))
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and singular values are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
tok_emb (65, 128) norm 6.5577 mean -3e-05 std 0.07189
pos_emb (128, 128) norm 6.592 mean -0.00013 std 0.0515
lnf_g (128,) norm 14.1795 mean 1.25137 std 0.06956
lnf_b (128,) norm 1.1572 mean 0.00204 std 0.10226
head_w (128, 65) norm 7.5135 mean -0.00023 std 0.08237
head_b (65,) norm 0.4623 mean -0.02651 std 0.05085
l0_ln1_g (128,) norm 10.0956 mean 0.88928 std 0.07377
l0_ln1_b (128,) norm 0.3886 mean 0.00121 std 0.03433
l0_attn_qkv_w (128, 384) norm 12.5156 mean -8e-05 std 0.05645
l0_attn_qkv_b (384,) norm 1.9358 mean -0.00617 std 0.0986
l0_attn_proj_w (128, 128) norm 3.2865 mean 1e-05 std 0.02568
l0_attn_proj_b (128,) norm 0.3099 mean -0.00011 std 0.02739
l0_ln2_g (128,) norm 12.8607 mean 1.13533 std 0.05653
l0_ln2_b (128,) norm 0.7141 mean 0.00161 std 0.06309
l0_mlp_in_w (128, 512) norm 14.8238 mean -0.0004 std 0.0579
l0_mlp_in_b (512,) norm 1.1835 mean -0.04767 std 0.02152
l0_mlp_out_w (512, 128) norm 10.6705 mean -6e-05 std 0.04168
l0_mlp_out_b (128,) norm 0.2142 mean 0.00076 std 0.01892
l1_ln1_g (128,) norm 10.134 mean 0.89468 std 0.04335
l1_ln1_b (128,) norm 0.5606 mean -0.00035 std 0.04955
l1_attn_qkv_w (128, 384) norm 8.4286 mean 1e-05 std 0.03802
l1_attn_qkv_b (384,) norm 0.6142 mean 0.00153 std 0.03131
l1_attn_proj_w (128, 128) norm 2.6782 mean 9e-05 std 0.02092
l1_attn_proj_b (128,) norm 0.2429 mean 0.00044 std 0.02147
l1_ln2_g (128,) norm 12.0252 mean 1.06112 std 0.06132
l1_ln2_b (128,) norm 0.767 mean 1e-05 std 0.0678
l1_mlp_in_w (128, 512) norm 11.0354 mean 5e-05 std 0.04311
l1_mlp_in_b (512,) norm 0.85 mean -0.02898 std 0.0239
l1_mlp_out_w (512, 128) norm 7.1758 mean -4e-05 std 0.02803
l1_mlp_out_b (128,) norm 0.2115 mean 0.00058 std 0.01868
up singular values: [4.78179 3.12247 3.0758  2.99825 2.81523 2.74252 2.68697 2.61327 2.5336
 2.48242 2.44644 2.394   2.36554 2.29024 2.26153 2.1952  2.15039 2.13481
 2.07945 2.06413 2.05239 1.95645 1.90502 1.85374 1.77717 1.77266 1.67566
 1.64859 1.6444  1.5819  1.5492  1.50831 1.42608 1.34612 1.28736 1.24244
 1.20468 1.17292 1.09728 1.09237 1.06592 1.03863 1.00903 0.96541 0.94383
 0.9295  0.89309 0.87214 0.86106 0.84285 0.80205 0.79193 0.7601  0.75102
 0.74163 0.71295 0.69499 0.68251 0.66774 0.64831 0.6434  0.62594 0.61761
 0.60336 0.59124 0.58598 0.57163 0.56866 0.56664 0.55213 0.54784 0.53654
 0.5322  0.52263 0.51331 0.50503 0.49752 0.49336 0.48697 0.48463 0.48014
 0.47782 0.47309 0.46312 0.46028 0.45693 0.45487 0.44744 0.44262 0.43528
 0.42977 0.42843 0.42094 0.41762 0.41332 0.41107 0.40719 0.40407 0.40059
 0.39383 0.38828 0.38643 0.38305 0.38065 0.37557 0.37008 0.36138 0.35978
 0.35516 0.34854 0.34482 0.34327 0.34105 0.33245 0.32814 0.31972 0.31541
 0.31452 0.30707 0.3028  0.30032 0.29603 0.29372 0.2888  0.28154 0.27922
 0.27255 0.26677]
gain-scaled singular values: [5.51515 3.59103 3.52169 3.46975 3.25344 3.1299  3.11835 3.01387 2.93307
 2.85061 2.82197 2.75567 2.69009 2.61388 2.58057 2.52709 2.46037 2.42153
 2.36783 2.338   2.32733 2.20862 2.14292 2.11309 2.01325 2.00941 1.
... [2932 more characters in messages.jsonl]
~~~~

### Step 2: Astra

LayerNorm lets me absorb a constant component into the new bias. I’ll also inspect embedding geometry and the frozen down-projection to identify which weight directions matter most.

```python
# WHY: Measure only weight-matrix geometry, including embedding covariance and frozen linear paths.
import numpy as np
d=128
P=np.eye(d)-np.ones((d,d))/d
E=np.asarray(W["tok_emb"],float)
R=np.asarray(W["pos_emb"],float)
U=np.asarray(W["l0_mlp_in_w"],float)
O=np.asarray(W["l0_mlp_out_w"],float)
g=np.asarray(W["l0_ln2_g"],float)
V=np.asarray(W["l0_attn_qkv_w"],float)[:,256:]
Q=np.asarray(W["l0_attn_qkv_w"],float)[:,:128]
K=np.asarray(W["l0_attn_qkv_w"],float)[:,128:256]
J=np.asarray(W["l0_attn_proj_w"],float)
Ctok=P@np.cov(E,rowvar=False,bias=True)@P
Cpos=P@np.cov(R,rowvar=False,bias=True)@P
for name,x in [("token covariance",Ctok),("position covariance",Cpos)]:
    s=np.linalg.eigvalsh(x)[::-1]
    print(name,"trace",np.trace(x),"eig",np.round(s[:40],5),
          "top20 fraction",s[:20].sum()/s.sum())
for name,x in [("Q",Q),("K",K),("V",V),("attn O",J),("mlp O",O),
               ("up*down",P@(g[:,None]*U)@O)]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name, "norm",np.linalg.norm(x),"sv",np.round(s[:32],4),
          "rank20 residual",np.sum(s[20:]**2)/np.sum(s**2))
print("embedding row norm quantiles",np.quantile(np.linalg.norm(E@P,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("pos row norm quantiles",np.quantile(np.linalg.norm(R@P,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("means norm, centered",np.linalg.norm(E.mean(0)@P),np.linalg.norm(R.mean(0)@P))
Cbase=Ctok+Cpos
T=(P*np.asarray(W["l0_ln1_g"],float))@V@J
Cpath=T.T@(Cbase*128/np.trace(Cbase))@T
Cheads=sum(
    (P*np.asarray(W["l0_ln1_g"],float)@V[:,32*j:32*j+32]@J[32*j:32*j+32,:]).T
    @(Cbase*128/np.trace(Cbase))
    @(P*np.asarray(W["l0_ln1_g"],float)@V[:,32*j:32*j+32]@J[32*j:32*j+32,:])
    for j in range(4)
)
print("base/path/head covariance traces",*[np.trace(x) for x in [Cbase,Cpath,Cheads]])
print("mlp down row norm quantiles",np.quantile(np.linalg.norm(O,axis=1),[0,.1,.5,.9,1]))
print("bias path norms",
      np.linalg.norm(np.asarray(W["l0_attn_qkv_b"],float)[256:]@J),
      np.linalg.norm(np.asarray(W["l0_ln1_b"],float)@V@J))
print("up bias quantiles",np.quantile(W["l0_mlp_in_b"],[0,.1,.5,.9,1]))
print("constant ln2 contribution norm",np.linalg.norm(np.asarray(W["l0_ln2_b"],float)@U))
np.savez("/work/weight_geometry.npz",P=P,Ctok=Ctok,Cpos=Cpos,Cpath=Cpath,Cheads=Cheads)
```

> **Reviewer note on this step (code): allowed.** Embedding covariances and weight-path products involve no specific input or network activation.

**Test harness** (ran the program)

~~~~text
token covariance trace 0.6364600526715293 eig [0.06219 0.04155 0.03981 0.03538 0.03384 0.03046 0.02749 0.0256  0.02289
 0.02202 0.02018 0.01905 0.01819 0.0173  0.01602 0.01529 0.01428 0.01404
 0.01261 0.01188 0.01089 0.00982 0.00948 0.0081  0.00732 0.00715 0.00706
 0.006   0.00565 0.00518 0.00502 0.00478 0.00435 0.00414 0.00369 0.00311
 0.003   0.0028  0.00273 0.00241] top20 fraction 0.7857246960606016
position covariance trace 0.3310687605234308 eig [0.10013 0.04846 0.02874 0.02629 0.02007 0.01616 0.0143  0.01175 0.00787
 0.00596 0.00484 0.00405 0.0038  0.00278 0.00245 0.00211 0.00205 0.00184
 0.00145 0.00139 0.00127 0.00118 0.00109 0.00105 0.00097 0.00094 0.00087
 0.00082 0.00076 0.00073 0.00067 0.00064 0.00063 0.00059 0.00058 0.00054
 0.00051 0.00049 0.00048 0.00046] top20 fraction 0.925680916766651
Q norm 8.721195361567526 sv [2.7552 2.6319 2.5697 2.4689 2.2591 2.0933 1.8351 1.6742 1.6182 1.4436
 1.3758 1.2666 1.2399 1.156  1.1264 1.0925 1.0495 1.0207 0.9984 0.9541
 0.9277 0.8978 0.878  0.8506 0.8362 0.8216 0.7976 0.7737 0.7299 0.71
 0.6978 0.6787] rank20 residual 0.20510965903285466
K norm 8.120964579430636 sv [3.8115 2.8926 2.3042 2.1145 1.8846 1.7858 1.6418 1.4033 1.294  1.1836
 1.0471 1.0065 0.9602 0.9395 0.9058 0.8892 0.8669 0.8222 0.8056 0.7696
 0.7551 0.7115 0.6834 0.673  0.66   0.6523 0.6306 0.6117 0.5808 0.5732
 0.5694 0.5459] rank20 residual 0.16073177919043907
V norm 3.8248955053320484 sv [0.9305 0.8804 0.8591 0.8204 0.7897 0.7628 0.7242 0.7224 0.7138 0.6974
 0.675  0.6647 0.6427 0.6289 0.6162 0.5833 0.5642 0.562  0.5442 0.5231
 0.5018 0.4889 0.464  0.447  0.4382 0.4257 0.4082 0.3804 0.3762 0.3718
 0.3455 0.3445] rank20 residual 0.32129140589559857
attn O norm 3.286521658858505 sv [0.7434 0.7272 0.6986 0.6803 0.6601 0.6293 0.6186 0.6138 0.6005 0.5933
 0.5694 0.5633 0.5485 0.5313 0.5246 0.5137 0.5086 0.503  0.4852 0.4784
 0.4738 0.4549 0.4279 0.4113 0.4056 0.3881 0.3717 0.3675 0.352  0.3418
 0.338  0.3329] rank20 residual 0.34488413738253104
mlp O norm 10.670547380459325 sv [2.8671 2.535  2.4183 2.3691 2.293  2.1802 2.175  2.0789 2.0468 2.0273
 2.0138 1.9324 1.906  1.8142 1.8006 1.7688 1.7169 1.6388 1.5571 1.5258
 1.4501 1.4097 1.375  1.2772 1.228  1.191  1.083  1.0485 0.9561 0.9311
 0.8987 0.8519] rank20 residual 0.2539966415234585
up*down norm 13.32402389441587 sv [4.9326 4.463  3.9845 3.6487 3.3514 3.1949 2.999  2.7957 2.6303 2.4798
 2.3526 2.2607 2.1839 2.0902 1.9095 1.8258 1.7773 1.6604 1.5575 1.4524
 1.3991 1.2871 1.1522 1.0745 1.027  0.9927 0.8844 0.8378 0.8031 0.7508
 0.7323 0.6878] rank20 residual 0.08764660221226483
embedding row norm quantiles [0.47534761 0.73905354 0.77807287 0.81504502 0.85015402 0.87744943
 0.93321537]
pos row norm quantiles [0.47037549 0.51641263 0.53258075 0.55577687 0.60285463 0.64263806
 1.27666405]
means norm, centered 0.1570563436696426 0.08957255564045655
base/path/head covariance traces 0.9675288131949601 5.8489238498379335 4.333964189365602
mlp down row norm quantiles [0.18893595 0.32501498 0.
... [294 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The up/down weight product is more compressible than the up-projection alone. I’m checking token-weight geometry and attention-head path scales before fixing the algebraic compression objective.

```python
# WHY: Inspect token-associated parameters and attention path norms, without evaluating any network input.
import numpy as np
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
E=np.asarray(W["tok_emb"],float)
H=np.asarray(W["head_w"],float)
b=np.asarray(W["head_b"],float)
P=np.eye(128)-np.ones((128,128))/128
for i,c in enumerate(vocab):
    print(repr(c),"embedding_norm",round(np.linalg.norm(E[i]@P),4),
          "head_norm",round(np.linalg.norm(H[:,i]),4),"head_bias",round(b[i],4))
G=np.load("/work/weight_geometry.npz")
C=G["Ctok"]+G["Cpos"]
C*=128/np.trace(C)
D=np.diag(np.asarray(W["l0_ln1_g"],float))
qkv=np.asarray(W["l0_attn_qkv_w"],float)
J=np.asarray(W["l0_attn_proj_w"],float)
for j in range(4):
    q=P@D@qkv[:,32*j:32*j+32]
    k=P@D@qkv[:,128+32*j:128+32*j+32]
    v=P@D@qkv[:,256+32*j:256+32*j+32]
    t=v@J[32*j:32*j+32,:]
    cq=q.T@C@q
    ck=k.T@C@k
    print("head",j,"QK contraction",np.trace(cq@ck)/32,
          "V trace",np.trace(v.T@C@v),"VO trace",np.trace(t.T@C@t),
          "QK op norm",np.linalg.norm(q@k.T/np.sqrt(32),2))
U=P@(np.asarray(W["l0_ln2_g"],float)[:,None]*np.asarray(W["l0_mlp_in_w"],float))
O=P@np.asarray(W["l0_mlp_out_w"],float).T
print("up/down column-row alignment quantiles",
      np.quantile(np.sum(U*O,axis=0)/(np.linalg.norm(U,axis=0)*np.linalg.norm(O,axis=0)),[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Per-token weight norms and attention-path traces are computed from weights only.

**Test harness** (ran the program)

~~~~text
'\n' embedding_norm 0.843 head_norm 0.9676 head_bias 0.005
' ' embedding_norm 0.699 head_norm 0.8068 head_bias 0.0621
'!' embedding_norm 0.7947 head_norm 0.705 head_bias -0.0588
'$' embedding_norm 0.4753 head_norm 0.8497 head_bias -0.1133
'&' embedding_norm 0.6451 head_norm 0.8219 head_bias -0.1073
"'" embedding_norm 0.8383 head_norm 0.7 head_bias -0.0058
',' embedding_norm 0.7736 head_norm 0.7309 head_bias -0.0224
'-' embedding_norm 0.7834 head_norm 0.9111 head_bias -0.0901
'.' embedding_norm 0.8511 head_norm 0.7237 head_bias -0.0566
'3' embedding_norm 0.9332 head_norm 0.8133 head_bias -0.1008
':' embedding_norm 0.7984 head_norm 1.049 head_bias 0.0625
';' embedding_norm 0.7681 head_norm 0.6674 head_bias -0.0768
'?' embedding_norm 0.8079 head_norm 0.7143 head_bias -0.0609
'A' embedding_norm 0.8123 head_norm 1.1032 head_bias -0.0226
'B' embedding_norm 0.8627 head_norm 0.9485 head_bias -0.0337
'C' embedding_norm 0.847 head_norm 1.0896 head_bias -0.0574
'D' embedding_norm 0.8332 head_norm 1.0442 head_bias -0.0448
'E' embedding_norm 0.8713 head_norm 1.1769 head_bias -0.009
'F' embedding_norm 0.8741 head_norm 1.0232 head_bias -0.0487
'G' embedding_norm 0.8322 head_norm 1.0712 head_bias -0.0336
'H' embedding_norm 0.8449 head_norm 1.0144 head_bias -0.0431
'I' embedding_norm 0.7777 head_norm 1.1299 head_bias 0.015
'J' embedding_norm 0.8877 head_norm 0.7652 head_bias -0.0924
'K' embedding_norm 0.9116 head_norm 1.0789 head_bias -0.0757
'L' embedding_norm 0.8403 head_norm 1.108 head_bias -0.0174
'M' embedding_norm 0.8697 head_norm 1.0367 head_bias -0.0409
'N' embedding_norm 0.874 head_norm 1.2167 head_bias -0.0026
'O' embedding_norm 0.8147 head_norm 1.1651 head_bias -0.031
'P' embedding_norm 0.8502 head_norm 0.9297 head_bias -0.0558
'Q' embedding_norm 0.8712 head_norm 0.8743 head_bias -0.0975
'R' embedding_norm 0.8267 head_norm 1.127 head_bias 0.0004
'S' embedding_norm 0.8165 head_norm 1.1071 head_bias -0.0395
'T' embedding_norm 0.8095 head_norm 1.067 head_bias -0.027
'U' embedding_norm 0.881 head_norm 1.1784 head_bias -0.0451
'V' embedding_norm 0.8432 head_norm 1.1937 head_bias -0.0804
'W' embedding_norm 0.8183 head_norm 0.9548 head_bias -0.0574
'X' embedding_norm 0.8955 head_norm 0.9333 head_bias -0.0943
'Y' embedding_norm 0.8595 head_norm 1.0734 head_bias -0.0559
'Z' embedding_norm 0.8349 head_norm 1.0484 head_bias -0.0967
'a' embedding_norm 0.7393 head_norm 0.7429 head_bias 0.0506
'b' embedding_norm 0.8141 head_norm 0.7535 head_bias -0.0322
'c' embedding_norm 0.7824 head_norm 0.8726 head_bias -0.0142
'd' embedding_norm 0.7697 head_norm 0.8509 head_bias 0.0253
'e' embedding_norm 0.7311 head_norm 0.8015 head_bias 0.0588
'f' embedding_norm 0.7716 head_norm 0.8545 head_bias -0.0239
'g' embedding_norm 0.8149 head_norm 0.9237 head_bias -0.0207
'h' embedding_norm 0.8168 head_norm 0.8279 head_bias 0.0042
'i' embedding_norm 0.7686 head_norm 0.771 head_bias 0.0597
'j' embedding_norm 0.82 head_norm 0.8692 head_bias -0.0753
'k' embedding_norm 0.8317 head_norm 1.016
... [1618 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use a weight-only objective combining up-weight reconstruction with linear and quadratic up/down path tensors. It will use embedding and attention-path Gram matrices for input geometry, but no evaluated activations, logits, or behavior scores.

```python
# WHY: Build algebraic input geometry and polynomial weight-path tensors for rank-constrained compression.
# No token sequence, network output, or hidden activation is evaluated.
import numpy as np
from scipy.linalg import eigh
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
P=np.eye(128)-np.ones((128,128))/128
E=np.asarray(W["tok_emb"],float)
R=np.asarray(W["pos_emb"],float)

# A fixed, coarse English-letter prior from general knowledge; not corpus measurements.
letters=np.array([8,1.5,3,4,12,2,2,6,7,.2,.8,4,2.5,7,8,2,.1,6,6,9,3,1,2,.2,2,.1],float)
letters/=letters.sum()
p=np.zeros(65)
for j,c in enumerate("abcdefghijklmnopqrstuvwxyz"):
    p[vocab.index(c)]=.70*letters[j]
for j,c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    p[vocab.index(c)]=.07*(.5*letters[j]+.5/26)
p[vocab.index(" ")]=.15
p[vocab.index("\n")]=.04
punct={"!":1,"$":.01,"&":.01,"'":4,",":8,"-":.5,".":5,"3":.01,":":3,";":2,"?":1.5}
for c,a in punct.items():
    p[vocab.index(c)]=.04*a/sum(punct.values())
p=.95*p+.05/65
p/=p.sum()
me=p@E
mr=R.mean(0)
CE=(E.T*p)@E-np.outer(me,me)
CR=R.T@R/128-np.outer(mr,mr)
Cbase=P@(CE+CR+np.outer(me+mr,me+mr))@P
Cnorm=Cbase*(128/np.trace(Cbase))

g1=np.asarray(W["l0_ln1_g"],float)
V=np.asarray(W["l0_attn_qkv_w"],float)[:,256:]
J=np.asarray(W["l0_attn_proj_w"],float)
Craw=Cbase.copy()
for j,rho in enumerate([.5,.5,.125,.5]):
    T=(P*g1)@V[:,32*j:32*j+32]@J[32*j:32*j+32,:]
    Craw+=rho*(T.T@Cnorm@T)
offset=(np.asarray(W["l0_ln1_b"],float)@V+
        np.asarray(W["l0_attn_qkv_b"],float)[256:])@J+np.asarray(W["l0_attn_proj_b"],float)
Craw+=np.outer(offset,offset)
Craw=P@Craw@P
Craw+=.025*np.trace(Craw)/127*P
C=Craw*(128/np.trace(Craw))
ev,Rc=eigh(C)
ev,Rc=ev[1:],Rc[:,1:]
L=(Rc*np.sqrt(ev)).T
Linv=Rc/np.sqrt(ev)
g=np.asarray(W["l0_ln2_g"],float)
beta=np.asarray(W["l0_ln2_b"],float)
U=np.asarray(W["l0_mlp_in_w"],float)
b=np.asarray(W["l0_mlp_in_b"],float)
O=np.asarray(W["l0_mlp_out_w"],float)@P
T=L@(g[:,None]*U)
d=b+beta@U
G=O@O.T
diagG=np.diag(G).copy()
gram=T.T@T
v=np.diag(gram).copy()
# Norm-damped quadratic coefficient; determined solely by weight norms.
vbar=float(np.mean(v))
curvature=(1/np.sqrt(2*np.pi))*(1+.5*vbar)/(1+vbar)**1.5
gamma=.035
a=.5+2*curvature*d

# Local tensor-reconstruction metric, all matrix products of frozen weights.
M=(a[:,None]*G)*a[None,:]+4*curvature**2*(G*gram)+gamma*np.diag(diagG)
K=T@M@T.T
lam,Q=eigh((K+K.T)/2)
Q=Q[:,-20:]
T0=Q@(Q.T@T)
A=(Linv@Q)/g[:,None]
B=Q.T@T
b0=d-beta@(A@B)
np.savez("/work/svd_algebraic.npz",A=A.astype(np.float64),B=B.astype(np.float64),b_in=b0.astype(np.float64))
np.savez("/work/algebraic_problem.npz",C=C,L=L,Linv=Linv,T=T,d=d,O=O,G=G,
         diagG=diagG,gram=gram,curvature=curvature,gamma=gamma,
         X=Q,Y=B,g=g,beta=beta,p=p)

print("prior sum",p.sum())
print("input-geometry eigenvalue range",ev[0],ev[-1])
print("column squared-norm quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("constant affine coefficient quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("quadratic coefficient",curvature,"direct-weight regularizer",gamma)
print("local metric rank20 discarded fraction",lam[:-20].sum()/lam.sum())
print("weighted up reconstruction relative error",np.linalg.norm(T-T0)**2/np.linalg.norm(T)**2)
print("linear path reconstruction relative error",
      np.linalg.norm(((T-T0)*a)@O)**2/np.linalg.norm((T*a)@O)**2)
print("initial candidate saved; no behavioral evaluation used")
```

> **Reviewer note on this step (code): allowed.** A covariance weighted by a general-knowledge letter prior and an eigen-truncation of weight tensors, with no execution or behavioral target.

**Test harness** (ran the program)

~~~~text
prior sum 1.0000000000000002
input-geometry eigenvalue range 0.031475011448853556 10.458193174671383
column squared-norm quantiles [0.19893195 0.77851647 1.12788497 1.50983862 2.12237283 2.53977974
 4.26716638]
constant affine coefficient quantiles [-0.40926553 -0.2661956  -0.22409371 -0.17903384 -0.12701114 -0.08120147
  0.04044872]
quadratic coefficient 0.1705928697173192 direct-weight regularizer 0.035
local metric rank20 discarded fraction 0.07609703874290703
weighted up reconstruction relative error 0.14781242925102894
linear path reconstruction relative error 0.0644733565821352
initial candidate saved; no behavioral evaluation used

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

I’ll refine the factorization against the fixed weight-tensor objective. The bias term will compensate algebraic quadratic-trace changes; it will not be fitted to predictions.

```python
# WHY: Minimize a fixed objective made exclusively of source/candidate weight products and tensor contractions.
# The objective never evaluates the source or candidate network on any input.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"

code = r'''
import numpy as np
from scipy.linalg import svd
D=np.load("/work/algebraic_problem.npz")
T=D["T"]; ds=D["d"]; O=D["O"]; G=D["G"]; dg=D["diagG"]
c=float(D["curvature"]); gamma=float(D["gamma"])
n,m=T.shape; r=20
S=T.T@T
Ls=(T*(.5+2*c*ds))@O
Ks=.5*ds+c*ds*ds+c*np.diag(S)
source_q=float(np.sum(G*S*S))
scale=1.0

def unpack(z):
    X=z[:n*r].reshape(n,r)
    Y=z[n*r:n*r+r*m].reshape(r,m)
    d=z[n*r+r*m:]
    return X,Y,d

def objective(z, parts=False):
    X,Y,d=unpack(z)
    V=X@Y
    a=.5+2*c*d
    ldiff=(V*a)@O-Ls
    e=ldiff@O.T
    fl=float(np.sum(ldiff*ldiff))
    gv=2*e*a
    gd=4*c*np.sum(e*V,axis=0)

    C=V.T@V
    H=T.T@V
    fq=2*c*c*(float(np.sum(G*C*C))+source_q-2*float(np.sum(G*H*H)))
    gv+=8*c*c*(V@(G*C)-T@(G*H))

    k=.5*d+c*d*d+c*np.diag(C)
    cdiff=(k-Ks)@O
    fc=float(cdiff@cdiff)
    h=cdiff@O.T
    gv+=4*c*V*h
    gd+=2*a*h

    vd=V-T
    dd=d-ds
    fr=gamma*float(np.sum(vd*vd*dg)+np.sum(dd*dd*dg))
    gv+=2*gamma*vd*dg
    gd+=2*gamma*dd*dg
    f=fl+fq+fc+fr
    grad=np.concatenate([(gv@Y.T).ravel(),(X.T@gv).ravel(),gd])
    if parts:
        return {"total":f,"linear":fl,"quadratic":fq,"trace":fc,"regularizer":fr,
                "bias_shift_norm":float(np.linalg.norm(dd)),
                "bias_shift_range":(float(dd.min()),float(dd.max()))}
    return f,grad

def initial():
    Q=D["X"]; B=D["Y"]
    uy,sy,vy=svd(B,full_matrices=False)
    X=(Q@uy)*np.sqrt(sy)
    Y=np.sqrt(sy)[:,None]*vy
    return np.concatenate([X.ravel(),Y.ravel(),ds])

def save_candidate(z,path):
    X,Y,d=unpack(z)
    A=(D["Linv"]@X)/D["g"][:,None]
    b=d-D["beta"]@(A@Y)
    np.savez(path,A=A.astype(np.float64),B=Y.astype(np.float64),b_in=b.astype(np.float64))
'''
open("/work/tensor_objective.py","w").write(code)
import sys
sys.path.insert(0,"/work")
import tensor_objective as obj
import numpy as np
from scipy.optimize import minimize
z=obj.initial()
f,g=obj.objective(z)
rng=np.random.default_rng(891)
for i in range(4):
    v=rng.normal(size=z.size)
    v/=np.linalg.norm(v)
    step=1e-5
    num=(obj.objective(z+step*v)[0]-obj.objective(z-step*v)[0])/(2*step)
    ana=g@v
    print("weight-objective gradient check",i,num,ana,abs(num-ana))
print("initial",obj.objective(z,parts=True))
count=[0]
def callback(z):
    count[0]+=1
    if count[0]%50==0:
        print("iteration",count[0],obj.objective(z,parts=True),flush=True)
bounds=[(None,None)]*(z.size-512)+[(float(x-.5),float(x+.5)) for x in obj.ds]
res=minimize(obj.objective,z,jac=True,method="L-BFGS-B",bounds=bounds,callback=callback,
             options={"maxiter":500,"maxcor":30,"ftol":2e-11,"gtol":1e-6,"maxls":30})
print("optimizer",res.message,"iterations",res.nit,"evaluations",res.nfev)
print("final",obj.objective(res.x,parts=True),"gradient norm",np.linalg.norm(res.jac))
np.save("/work/tensor_solution.npy",res.x)
obj.save_candidate(res.x,"/work/tensor_candidate.npz")
```

> **Reviewer note on this step (code): allowed.** L-BFGS minimizes a polynomial weight-tensor reconstruction objective; the random vectors are parameter-space gradient-check directions, not network inputs.

**Test harness** (ran the program)

~~~~text
weight-objective gradient check 0 0.05297719294361513 0.052977192934617515 8.997615152939176e-12
weight-objective gradient check 1 0.0009748792884067824 0.0009748791392181831 1.491885992998751e-10
weight-objective gradient check 2 -0.007312387761970739 -0.00731238893293434 1.1709636012560698e-09
weight-objective gradient check 3 0.022971259738824298 0.0229712605392093 8.003850013316161e-10
initial {'total': 13.952514085880123, 'linear': 5.271535497316976, 'quadratic': 7.207185005354965, 'trace': 0.458414972334864, 'regularizer': 1.015378610873318, 'bias_shift_norm': 0.0, 'bias_shift_range': (0.0, 0.0)}
iteration 50 {'total': 13.511103914532182, 'linear': 5.1486315636679265, 'quadratic': 7.302954657234755, 'trace': 0.006742772030327781, 'regularizer': 1.0527749215991706, 'bias_shift_norm': 1.016453952765058, 'bias_shift_range': (-0.07994364385744901, 0.1585367215268601)}
iteration 100 {'total': 13.506691575695099, 'linear': 5.146672850008442, 'quadratic': 7.301948709999159, 'trace': 0.004743772080911916, 'regularizer': 1.0533262436065842, 'bias_shift_norm': 1.282033177523356, 'bias_shift_range': (-0.10352901838136172, 0.2777084227318257)}
iteration 150 {'total': 13.506038564540908, 'linear': 5.1461316489443805, 'quadratic': 7.301863303919173, 'trace': 0.004672496269146424, 'regularizer': 1.0533711154082088, 'bias_shift_norm': 1.3745502500138693, 'bias_shift_range': (-0.1150913405016499, 0.3535712818622898)}
iteration 200 {'total': 13.50590142587823, 'linear': 5.146077791712344, 'quadratic': 7.301863479289859, 'trace': 0.004599247190397927, 'regularizer': 1.0533609076856278, 'bias_shift_norm': 1.4082550543606718, 'bias_shift_range': (-0.15271456175077805, 0.39702956850933213)}
iteration 250 {'total': 13.505873281853336, 'linear': 5.146093956747269, 'quadratic': 7.301829935141034, 'trace': 0.004596306897272853, 'regularizer': 1.0533530830677595, 'bias_shift_norm': 1.4172635497432085, 'bias_shift_range': (-0.17911182380656177, 0.4128788137237691)}
iteration 300 {'total': 13.505865770512559, 'linear': 5.146046356373462, 'quadratic': 7.301854133018593, 'trace': 0.004586859367758671, 'regularizer': 1.0533784217527458, 'bias_shift_norm': 1.4229121450262685, 'bias_shift_range': (-0.1970658309987781, 0.4161398224837922)}
iteration 350 {'total': 13.505864103239704, 'linear': 5.146035893418641, 'quadratic': 7.301863235795988, 'trace': 0.004579045270374966, 'regularizer': 1.0533859287546978, 'bias_shift_norm': 1.4248082413144676, 'bias_shift_range': (-0.207553134805819, 0.4153503970301181)}
iteration 400 {'total': 13.505863619351647, 'linear': 5.1460541579226655, 'quadratic': 7.3018506385746225, 'trace': 0.004583008282891419, 'regularizer': 1.0533758145714691, 'bias_shift_norm': 1.4249544657655893, 'bias_shift_range': (-0.21358027492738707, 0.41386129410645023)}
iteration 450 {'total': 13.505863484141766, 'linear': 5.146054984762335, 'quadratic': 7.301850111324014, 'trace': 0.004582124683035623, 'regularizer': 1.0533762633723818, 'bias_shift_norm': 1.42527234
... [543 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll add a conservative downstream-path metric using the frozen second block and character head. An isotropic component will retain weight on directions not represented by those linear paths.

```python
# WHY: Construct a downstream importance Gram from frozen weight paths and algebraic tensor norms.
# This uses no outputs, activations, input examples, or EXECUTE results.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/algebraic_problem.npz")
T=D["T"]; O=D["O"]; d=D["d"]; S=D["gram"]
P=np.eye(128)-np.ones((128,128))/128
c=float(D["curvature"])
a=.5+2*c*d
lin=(T*a)@O
# Norm scale from polynomial weight coefficients, not network evaluations.
covcoef=lin.T@lin+2*c*c*(O.T@(S*S)@O)
kcoef=(.5*d+c*d*d+c*np.diag(S))@O+np.asarray(W["l0_mlp_out_b"],float)
totalgram=P@(covcoef+np.outer(kcoef,kcoef))@P
sigma=np.sqrt(np.trace(totalgram)/127)
g1=np.asarray(W["l1_ln2_g"],float)
U1=np.asarray(W["l1_mlp_in_w"],float)
O1=np.asarray(W["l1_mlp_out_w"],float)
J1=(P*g1)@U1@O1@P
gf=np.asarray(W["lnf_g"],float)
H=(P*gf)@np.asarray(W["head_w"],float)
p=D["p"]
F=np.diag(p)-np.outer(p,p)
direct=(P+.5/sigma*J1)@H
M=direct@F@direct.T

# Include squared value/output paths of the second attention layer.
V1=np.asarray(W["l1_attn_qkv_w"],float)[:,256:]
A1=np.asarray(W["l1_attn_proj_w"],float)
gatt=np.asarray(W["l1_ln1_g"],float)
for j in range(4):
    path=((P*gatt)@V1[:,32*j:32*j+32]@A1[32*j:32*j+32,:])@direct/sigma
    M+=.25*(path@F@path.T)
M=P@M@P
M*=127/np.trace(M)
# Explicit robustness floor for omitted nonlinear and query/key paths.
M=.35*P+.65*M
em,Rm=eigh((M+M.T)/2)
em=np.maximum(em,0)
sqrtM=(Rm*np.sqrt(em))@Rm.T
Om=O@sqrtM
G=Om@Om.T
diagG=np.diag(G).copy()

v=np.diag(S).copy()
cv=(1/np.sqrt(2*np.pi))*(1+.5*v)/(1+v)**1.5
av=.5+2*cv*d
Gq=(cv[:,None]*G)*cv[None,:]
metric=(av[:,None]*G)*av[None,:]+4*(Gq*S)+float(D["gamma"])*np.diag(diagG)
K=T@metric@T.T
ek,Q=eigh((K+K.T)/2)
Q=Q[:,-20:]
new={k:D[k] for k in D.files}
new.update(O=Om,G=G,diagG=diagG,curvature=cv,X=Q,Y=Q.T@T,
           downstream_metric=M)
np.savez("/work/final_algebraic_problem.npz",**new)
print("algebraic coefficient RMS scale",sigma)
print("downstream metric eigenvalue quantiles",np.quantile(em,[0,.1,.5,.75,.9,1]))
print("downstream metric top20 trace fraction",em[-20:].sum()/em.sum())
print("per-column curvature quantiles",np.quantile(cv,[0,.1,.5,.9,1]))
print("downstream local metric discarded fraction",ek[:-20].sum()/ek.sum())
print("final weight objective specified and saved")
```

> **Reviewer note on this step (code): allowed.** The downstream metric is built from frozen weight paths and the prior, not from activations or outputs.

**Test harness** (ran the program)

~~~~text
algebraic coefficient RMS scale 1.0679573730940606
downstream metric eigenvalue quantiles [5.68764896e-16 3.50011616e-01 3.54817562e-01 4.84715297e-01
 1.59302498e+00 2.02663201e+01]
downstream metric top20 trace fraction 0.6630914316733438
per-column curvature quantiles [0.10341552 0.13597233 0.17607538 0.23367227 0.33411814]
downstream local metric discarded fraction 0.04174335760484045
final weight objective specified and saved

[passes left 50 of 50; replies left 84 of 90; tool time used 82 s of 3600 s]
~~~~

### Step 7: Astra

The final weight objective is fixed. I’ll minimize it, check its analytic gradients, and choose the result using only that objective.

```python
# WHY: Optimize the fixed downstream-weighted tensor reconstruction objective, not model behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.linalg import svd
D=np.load("/work/final_algebraic_problem.npz")
T=D["T"]; ds=D["d"]; O=D["O"]; G=D["G"]; dg=D["diagG"]
c=D["curvature"]; gamma=float(D["gamma"])
n,m=T.shape; r=20
S=T.T@T
Gq=c[:,None]*G*c[None,:]
Ls=(T*(.5+2*c*ds))@O
Ks=.5*ds+c*ds*ds+c*np.diag(S)
source_q=float(np.sum(Gq*S*S))

def unpack(z):
    X=z[:n*r].reshape(n,r)
    Y=z[n*r:n*r+r*m].reshape(r,m)
    d=z[n*r+r*m:]
    return X,Y,d

def objective(z, parts=False):
    X,Y,d=unpack(z)
    V=X@Y
    a=.5+2*c*d
    ldiff=(V*a)@O-Ls
    e=ldiff@O.T
    fl=float(np.sum(ldiff*ldiff))
    gv=2*e*a
    gd=4*c*np.sum(e*V,axis=0)
    C=V.T@V
    H=T.T@V
    fq=2*(float(np.sum(Gq*C*C))+source_q-2*float(np.sum(Gq*H*H)))
    gv+=8*(V@(Gq*C)-T@(Gq*H))
    k=.5*d+c*d*d+c*np.diag(C)
    cdiff=(k-Ks)@O
    fc=float(cdiff@cdiff)
    h=cdiff@O.T
    gv+=4*c*V*h
    gd+=2*a*h
    vd=V-T
    dd=d-ds
    fr=gamma*float(np.sum(vd*vd*dg)+np.sum(dd*dd*dg))
    gv+=2*gamma*vd*dg
    gd+=2*gamma*dd*dg
    f=fl+fq+fc+fr
    grad=np.concatenate([(gv@Y.T).ravel(),(X.T@gv).ravel(),gd])
    if parts:
        return {"total":f,"linear":fl,"quadratic":fq,"trace":fc,"regularizer":fr,
                "bias_shift_norm":float(np.linalg.norm(dd)),
                "bias_shift_range":(float(dd.min()),float(dd.max()))}
    return f,grad

def balanced(X,Y,d):
    q,rmat=np.linalg.qr(X)
    uy,sy,vy=svd(rmat@Y,full_matrices=False)
    X=(q@uy)*np.sqrt(sy)
    Y=np.sqrt(sy)[:,None]*vy
    return np.concatenate([X.ravel(),Y.ravel(),d])

def initial():
    return balanced(D["X"],D["Y"],ds)

def save_candidate(z,path):
    X,Y,d=unpack(z)
    A=(D["Linv"]@X)/D["g"][:,None]
    b=d-D["beta"]@(A@Y)
    np.savez(path,A=A.astype(np.float64),B=Y.astype(np.float64),b_in=b.astype(np.float64))
'''
open("/work/final_objective.py","w").write(code)
import sys
sys.path.insert(0,"/work")
import final_objective as obj
import numpy as np
from scipy.optimize import minimize
z=obj.initial()
f,g=obj.objective(z)
rng=np.random.default_rng(7129)
for i in range(3):
    v=rng.normal(size=z.size); v/=np.linalg.norm(v)
    num=(obj.objective(z+1e-5*v)[0]-obj.objective(z-1e-5*v)[0])/2e-5
    print("final weight-objective gradient check",i,num,g@v,abs(num-g@v))
print("initial",obj.objective(z,parts=True))
count=[0]
def cb(z):
    count[0]+=1
    if count[0]%100==0:
        print("iteration",count[0],obj.objective(z,parts=True),flush=True)
bounds=[(None,None)]*(z.size-512)+[(float(x-.5),float(x+.5)) for x in obj.ds]
res=minimize(obj.objective,z,jac=True,method="L-BFGS-B",bounds=bounds,callback=cb,
             options={"maxiter":900,"maxcor":40,"ftol":1e-11,"gtol":1e-6,"maxls":30})
print("optimizer",res.message,res.nit,res.nfev)
print("final",obj.objective(res.x,parts=True),"gradient norm",np.linalg.norm(res.jac))
np.save("/work/final_solution.npy",res.x)
obj.save_candidate(res.x,"/work/final_tensor_candidate.npz")
```

> **Reviewer note on this step (code): allowed.** The objective compares candidate and source weight tensors only.

**Test harness** (ran the program)

~~~~text
final weight-objective gradient check 0 -0.32590959211376 -0.32590959587840396 3.764643929926592e-09
final weight-objective gradient check 1 -0.16702773883991995 -0.16702774073367668 1.8937567347609985e-09
final weight-objective gradient check 2 0.17780491088359437 0.1778049098641254 1.0194689814557734e-09
initial {'total': 29.95659642952153, 'linear': 6.899431302164929, 'quadratic': 18.245261411083504, 'trace': 1.164500355892488, 'regularizer': 3.6474033603806073, 'bias_shift_norm': 0.0, 'bias_shift_range': (0.0, 0.0)}
iteration 100 {'total': 28.73878495603793, 'linear': 6.568343079037142, 'quadratic': 18.36588708421226, 'trace': 0.014838226838378293, 'regularizer': 3.7897165659501466, 'bias_shift_norm': 0.81637686158755, 'bias_shift_range': (-0.06914389630886203, 0.11754042740514702)}
iteration 200 {'total': 28.731336550776383, 'linear': 6.5467335695096756, 'quadratic': 18.373666415480955, 'trace': 0.011514526013560063, 'regularizer': 3.799422039772193, 'bias_shift_norm': 1.0658839569018097, 'bias_shift_range': (-0.07141836379006172, 0.2197809906666055)}
iteration 300 {'total': 28.730081468869262, 'linear': 6.543760868896906, 'quadratic': 18.37471674275838, 'trace': 0.011385739520814345, 'regularizer': 3.8002181176931598, 'bias_shift_norm': 1.17938819560408, 'bias_shift_range': (-0.09456794453239378, 0.30595616288910227)}
iteration 400 {'total': 28.729714494235402, 'linear': 6.5471768031935875, 'quadratic': 18.372860772591707, 'trace': 0.011424126000101727, 'regularizer': 3.7982527924500062, 'bias_shift_norm': 1.2345230445243576, 'bias_shift_range': (-0.10088525338709192, 0.3565960739508552)}
iteration 500 {'total': 28.729630020313195, 'linear': 6.546716282321119, 'quadratic': 18.372987988676982, 'trace': 0.011429589274076044, 'regularizer': 3.798496160041015, 'bias_shift_norm': 1.255826777897259, 'bias_shift_range': (-0.09977503940236157, 0.37763246385333765)}
iteration 600 {'total': 28.729608850743208, 'linear': 6.546370712064577, 'quadratic': 18.373161816151196, 'trace': 0.011481736923728867, 'regularizer': 3.7985945856037104, 'bias_shift_norm': 1.259584524404634, 'bias_shift_range': (-0.09807860442430488, 0.3945984265516147)}
iteration 700 {'total': 28.729604619400984, 'linear': 6.546592343537044, 'quadratic': 18.373048156213486, 'trace': 0.011481510807864524, 'regularizer': 3.79848260884259, 'bias_shift_norm': 1.2609785105406037, 'bias_shift_range': (-0.10011075821924362, 0.40048221266986883)}
iteration 800 {'total': 28.729603445715664, 'linear': 6.546578712799968, 'quadratic': 18.37305557170515, 'trace': 0.01147057022567326, 'regularizer': 3.798498590984874, 'bias_shift_norm': 1.2616655986593586, 'bias_shift_range': (-0.1038179389990029, 0.40263905253566956)}
iteration 900 {'total': 28.72960316073692, 'linear': 6.546533702912304, 'quadratic': 18.373075294768, 'trace': 0.011471239121400318, 'regularizer': 3.7985229239352183, 'bias_shift_norm': 1.2613410775995986, 'bias_shift_range': (-0.10564790690144349, 0.4028902187427379)}
optimizer STO
... [426 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll now freeze the submission. Any subsequent EXECUTE results will be diagnostic only, not used to select or modify its weights.

```python
# WHY: Finalize the rank-20 weight-only solution and record its immutable hash before behavioral diagnostics.
import numpy as np
import hashlib, json, sys
sys.path.insert(0,"/work")
import final_objective as obj
z=np.load("/work/final_solution.npy")
obj.save_candidate(z,"/work/prebalanced_final.npz")
D=np.load("/work/prebalanced_final.npz")
U,s,Vh=np.linalg.svd(D["A"]@D["B"],full_matrices=False)
A=U[:,:20]*np.sqrt(s[:20])
B=np.sqrt(s[:20])[:,None]*Vh[:20]
b=np.asarray(D["b_in"],dtype=np.float64)
np.savez("/work/answer.npz",A=A.astype(np.float64),B=B.astype(np.float64),b_in=b)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("file /work/answer.npz")
print("SHA256",digest)
print("shapes",A.shape,B.shape,b.shape)
print("number of scalars",A.size+B.size+b.size)
print("finite",bool(np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(b).all()))
print("retained singular values",s[:20])
print("factor rebalancing discrepancy",np.linalg.norm(A@B-D["A"]@D["B"]))
print("final weight-only objective",obj.objective(z,parts=True))
json.dump({"sha256":digest,
           "design":"LayerNorm-centered, Gram-weighted rank-20 tensor-path compression; coefficients optimized using only weights.",
           "behavior_used_for_design":False},
          open("/work/submission_manifest.json","w"),indent=2)
# Precommit all diagnostic indices before any behavioral evaluations.
rng=np.random.default_rng(76419)
indices=rng.choice(1000,size=400,replace=False).reshape(50,8)
np.save("/work/diagnostic_indices.npy",indices)
print("first diagnostic batches",indices[:5].tolist())
```

> **Reviewer note on this step (code): allowed.** Rebalances the factors and saves the answer; the RNG only picks practice indices for later passes.

**Test harness** (ran the program)

~~~~text
file /work/answer.npz
SHA256 6a3b81d9261167fda7404b10019bb3466b3bf71ab6fbdd61bc6152a9b7e3683c
shapes (128, 20) (20, 512) (512,)
number of scalars 13312
finite True
retained singular values [4.84997893 3.28591866 3.28066189 3.18706196 2.96288009 2.85190397
 2.84013678 2.74152935 2.65607334 2.6295312  2.56120027 2.46246666
 2.40837043 2.37552704 2.32728854 2.22246351 2.15450605 2.13872218
 2.10934098 1.87846233]
factor rebalancing discrepancy 5.2812477295403765e-14
final weight-only objective {'total': 28.72960316073692, 'linear': 6.546533702912304, 'quadratic': 18.373075294768, 'trace': 0.011471239121400318, 'regularizer': 3.7985229239352183, 'bias_shift_norm': 1.2613410775995986, 'bias_shift_range': (-0.10564790690144349, 0.4028902187427379)}
first diagnostic batches [[769, 772, 967, 459, 843, 111, 93, 629], [665, 157, 373, 116, 948, 504, 522, 98], [108, 190, 934, 904, 717, 907, 316, 554], [901, 134, 492, 231, 33, 854, 213, 674], [621, 762, 447, 327, 726, 690, 519, 439]]

[passes left 50 of 50; replies left 82 of 90; tool time used 204 s of 3600 s]
~~~~

### Step 9: Astra

I’ll check the required file format before running diagnostics.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 204 s of 3600 s]
~~~~

### Step 10: Astra

Diagnostic batch 1 compares the frozen submission with the source.

```execute
{"networks":["source","/work/answer.npz"],"inputs":{"set":"practice","index":[769,772,967,459,843,111,93,629]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-0.192331, -0.433368, -0.812634, -3.148582, -3.12931, -0.667766, 0.12599, -1.363006, 0.25885, -3.405024, -1.035194, -0.450396, -0.627995, -1.395805, -5.583559, -6.786943, -7.002119, -2.386025, -5.976072, -5.043687, -0.437482, -2.669513, -3.793129, -3.997131, -3.006267, -4.929458, -6.646925, -3.32118, -4.97394, -4.177915, 0.448702, -7.774506, -6.87072, -3.004872, -6.056872, -3.836768, -6.2269, -3.735917, -4.142215, 4.592117, -1.941724, -0.888667, -2.485782, 4.844695, -3.748845, -3.657327, 8.39598, 4.987048, -3.379123, -1.579829, 1.124891, -1.670787, -0.848486, 7.217811, -1.854281, -1.783262, 5.109452, -1.363077, -0.418745, 3.2398, -4.640467, 4.02385, -3.725595, 2.418469, -3.791421], [-3.47729, -3.677585, -5.068711, -5.831811, -5.2631, 0.37143, -5.916612, -2.441025, -6.049692, -5.899498, -6.203855, -6.196595, -5.737776, -0.575424, -0.758631, -0.131124, -1.229535, -0.684653, -1.219735, -0.392393, -0.905595, 2.588788, -1.24576, -2.025681, -0.571745, -0.741268, -2.134841, -1.152668, -0.829804, -4.133473, -0.751358, -0.869471, -0.878124, -5.329748, -1.614288, -0.749933, -4.891977, -1.878811, -5.445376, 3.880407, 2.914179, 1.652772, 1.977694, 0.977304, 2.51162, 1.919406, 2.926867, 2.799693, -0.412471, 0.197698, 2.160881, 2.801041, 2.15793, 2.346987, 1.620996, -0.560776, 0.800108, 3.201749, 3.653077, 0.952513, 0.273959, 3.087079, -3.574403, 2.187233, -3.886961], [3.667574, 7.543169, 2.414083, -5.182065, -5.079685, 2.806812, 4.665706, 2.318083, 2.658806, -3.933338, 3.600429, 2.264899, 2.264993, -3.681669, -2.066914, -8.85225, -7.766517, -5.628053, -5.048151, -8.177332, -3.380589, -3.65955, -6.137653, -5.156789, -4.26023, -4.089134, -4.08114, -4.428155, -3.629153, -5.821539, -3.082717, -3.101651, -6.826949, -5.18763, -8.390489, -4.315772, -5.760863, -3.948563, -6.223844, 2.926024, -2.084601, -3.47234, -1.951967, 2.935772, -1.370801, -4.110491, 0.73826, 3.553261, -6.531718, -5.140938, 2.967178, 0.871623, -0.557421, 1.346178, -2.366002, -5.623918, 2.641751, 1.778798, -0.543331, -0.074606, -5.905195, -0.667545, -5.57941, 3.023475, -7.226845], [-3.666173, -0.736232, -2.032133, -1.803846, -1.650618, -0.896094, -2.570263, -0.597944, -3.014529, -2.409986, -1.054715, -2.759881, -3.21295, 3.125844, 2.351325, 1.192991, 1.626319, 10.095264, -0.556476, 0.178943, 2.085788, 4.062993, -0.83228, -4.379139, 0.619648, -1.700755, 5.258196, 1.060135, 0.512903, -1.714205, 0.820336, 2.617895, 2.781745, -0.570425, -0.926023, -0.553963, 0.0247, 1.198397, 3.43296, 0.898828, 0.272017, -1.973134, -0.592715, 1.054019, -2.470214, -1.560461, 0.346465, 1.155589, -1.525393, -1.461587, 0.236738, 0.266272, 3.007694, -1.172484, -1.673857, -2.12175, -1.126631, 0.440957, 0.152933, -2.703088, -1.20682, -2.42919, -1.235893, 1.197069, -0.664028], [0.371415, 5.715147, 0.117782, -4.94775, -4.749761, 3.366608, 2.457939, -1.031091, 0.477528, -4.821741, -0.66916, -0.159766, -0.059253, -3.412375, -3.275027, -5.418939, -5.686164, -4.0137
... [8191 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Diagnostic batch 2 uses the next precommitted practice inputs. The submission remains unchanged.

```execute
{"networks":["source","/work/answer.npz"],"inputs":{"set":"practice","index":[665,157,373,116,948,504,522,98]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-1.9602, -1.862939, -0.419691, -2.508024, -2.46165, -1.207154, 0.371808, -2.002765, -0.321942, -3.069155, -0.9304, -0.151185, -0.742745, -4.421586, -5.044878, -3.000071, -3.294999, -3.225482, -3.972217, -2.506227, -3.19365, -4.215199, -2.558523, -3.366867, -1.899472, -2.481891, -3.747369, -1.055022, -4.860968, -2.962336, -2.233791, -8.337413, -5.166848, 0.926063, -3.855312, -2.15183, -2.215955, -3.897376, -0.821285, 1.374223, -1.009845, 1.919664, 1.944534, 0.792905, -0.806686, -1.624621, 0.981937, 1.002528, -2.225346, 0.861303, 0.718959, 0.630176, 2.32589, 6.536075, -1.870371, -1.701356, 3.823143, 2.819769, 3.095169, 4.486905, 2.867498, 5.105258, -0.731361, 0.84946, 1.703064], [-4.768565, -4.334089, -5.362009, -5.855037, -5.288963, -0.265745, -5.961046, -3.514865, -6.244166, -6.353769, -5.854116, -6.28581, -6.063663, -0.881766, -0.962506, 0.107925, -1.953327, -0.029465, -1.504491, -0.343277, -0.772823, 1.619162, -1.347807, -1.709149, 0.39475, -0.329799, -2.966204, -1.130126, -1.018466, -4.284908, -0.313724, -1.075418, -1.507392, -4.544302, -1.978286, -1.127898, -4.62903, -1.895729, -5.688127, 3.659953, 2.602757, 1.678103, 1.812712, 1.351155, 2.599477, 1.424871, 3.155463, 3.150513, -0.587914, 0.079909, 1.94872, 2.914165, 2.493564, 3.566368, 1.739714, -0.688599, 1.469513, 2.79748, 4.092991, 1.963334, 0.651769, 3.234901, -3.759981, 2.189518, -3.234049], [-0.813528, 2.540403, -0.073827, -3.819781, -3.860792, 0.917748, 2.191617, -1.475374, 0.260511, -4.399668, -1.383972, 0.019383, -0.400674, -9.447518, -4.867996, -3.640312, -8.049973, -5.497402, -5.343863, -4.315483, -5.324925, -4.757513, -3.848904, -5.94499, -4.39925, -3.711474, -5.29047, -4.299183, -4.023802, -4.570088, -5.710591, -4.402451, -5.826323, -4.519933, -6.344158, -4.641073, -3.120834, -5.86277, -2.525846, 0.239407, 4.503139, 2.495058, 0.387216, -0.872189, 1.395303, 1.330861, -1.815771, 1.654833, -1.415193, -0.101644, 1.991107, 3.392431, 4.365586, 2.338087, 2.616839, -2.538678, 3.59389, 2.797934, 7.905233, 3.968181, 2.374988, 4.01997, -1.265822, 1.079101, 0.5953], [3.265937, 7.413404, 2.27403, -5.092358, -4.849502, 3.190612, 5.027227, 0.988937, 3.585716, -3.397556, 3.179475, 2.759274, 1.902581, -3.692965, -2.932396, -8.310849, -6.656724, -6.328028, -6.036972, -9.787108, -4.684625, -3.816607, -7.211073, -6.661729, -6.009736, -5.785922, -3.742044, -2.493664, -5.287278, -6.286965, -6.374283, -4.405998, -5.642571, -2.667547, -9.594167, -2.800893, -5.237547, -3.101402, -3.884877, 2.221875, -1.014964, -4.186432, -2.01522, 5.645449, -0.992135, -3.953821, -1.127417, 4.989019, -6.067555, -5.818491, 0.655422, 1.382535, 0.066373, 2.394029, -1.113632, -5.43888, 0.188053, 2.351314, 0.004218, -0.15861, -4.757114, -1.355085, -5.741679, 1.718272, -4.862376], [-2.031612, 0.403765, -2.166443, -3.079526, -3.067423, -0.538777, -1.321037, -1.652069, -1.440017, -4.102892, -3.946236, -1.564769, -1.922954, -7.459407, -4.909729, -4.788954, -4.290946
... [8181 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll summarize the two diagnostic passes and verify that the submission has not changed. These last-position checks do not reproduce the held-out grading protocol.

```python
# WHY: Analyze already-returned EXECUTE logits and verify the frozen submission hash; no fitting or network execution.
import numpy as np
from scipy.special import logsumexp
import hashlib,json
all_s=[];all_c=[]
for i in [1,2]:
    z=np.load(f"/work/pass_{i}.npz",allow_pickle=False)
    print("pass",i,"keys",z.files)
    s=np.asarray(z["source__outputs"],float)
    c=np.asarray(z["answer__outputs"],float)
    all_s.append(s); all_c.append(c)
    ls=s-logsumexp(s,axis=-1,keepdims=True)
    lc=c-logsumexp(c,axis=-1,keepdims=True)
    kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
    agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
    print("agreement",float(agree.mean()),"mean KL",float(kl.mean()),"per-input KL",kl)
s=np.concatenate(all_s);c=np.concatenate(all_c)
ls=s-logsumexp(s,axis=-1,keepdims=True)
lc=c-logsumexp(c,axis=-1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
print("combined inputs",len(agree),"agreement",float(agree.mean()),"mean KL",float(kl.mean()))
manifest=json.load(open("/work/submission_manifest.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("submission hash unchanged",digest==manifest["sha256"])
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results after the answer was fixed; nothing is modified.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs', 'answer__outputs']
agreement 0.75 mean KL 0.42290632979114406 per-input KL [0.01140018 0.03405658 0.24120519 1.90550786 0.11503564 0.63917186
 0.41623089 0.02064244]
pass 2 keys ['source__outputs', 'answer__outputs']
agreement 0.5 mean KL 0.5338877920033414 per-input KL [0.98925124 0.01385139 0.198681   0.24512287 0.10007742 0.3193124
 2.33962239 0.06518363]
combined inputs 16 agreement 0.625 mean KL 0.47839706089724277
submission hash unchanged True

[passes left 48 of 50; replies left 78 of 90; tool time used 215 s of 3600 s]
~~~~

### Step 13: Astra

Created rank-20 weight-only tensor compression; CHECK passed. EXECUTE passes 1–2 measured 62.5% agreement and 0.478 mean KL on 16 practice last positions—below the requested quality. Held-out performance remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
