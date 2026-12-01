# Conversation: Shrink part of a next-character predictor, case 03

| | |
|---|---|
| Task | [Shrink part of a next-character predictor](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 31 |
| Test runs used | 8 of 50 |
| Thinking time | 46 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From weights alone, plus an English letter-frequency prior over tokens, the solver built a Gaussian input metric for the block-0 MLP: embedding covariances propagated through attention proxies (positional-lag convolution kernels from pos_emb·Q·K products and Q/K sensitivity terms), then LayerNorm-normalised. It then wrote the GELU-MLP output as Hermite/Gaussian-moment coefficient tensors weighted by the frozen down-projection Gram matrix. The final A, B, b_in come from L-BFGS minimisation of an equal-weight mixture of this structured tensor-reconstruction loss and an isotropic LayerNorm-metric loss, starting from the protected-leading-direction factorisation, with b_in recovered from the affine identity.

**Rule check (followed the rules):** All designs came from weight-only objectives and analytic moment metrics using a stated character prior; EXECUTE results were only analyzed, never fitted. The prior-mean moment propagation (replies 9, 18, 21) is closest to a gray area, but it evaluates no concrete input.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight spectra and LayerNorm geometry, then design a rank-20 approximation without fitting to network outputs or activations.

```python
# WHY: Inspect only parameter arrays and their spectra to identify weight-only compression structure.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
for name in ['tok_emb','pos_emb','l0_mlp_in_w','l0_mlp_out_w','l0_attn_proj_w','head_w']:
    x=np.asarray(W[name], dtype=np.float64)
    s=np.linalg.svd(x,compute_uv=False)
    print(name, 'norm',np.linalg.norm(x),'singular values',np.round(s[:30],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s**2))
for name in ['l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b','l0_mlp_in_b',
             'l0_attn_qkv_b','l0_attn_proj_b','l0_mlp_out_b','lnf_g']:
    x=np.asarray(W[name],dtype=np.float64)
    print(name, 'min/max/mean/std',x.min(),x.max(),x.mean(),x.std())
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
```


I’ll inspect parameter spectra and LayerNorm geometry first. No network inputs or activations are used.

```python
# WHY: Inspect parameter arrays and spectra to identify weight-only compression structure.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
for name in ['tok_emb','pos_emb','l0_mlp_in_w','l0_mlp_out_w','l0_attn_proj_w','head_w']:
    x=np.asarray(W[name], dtype=np.float64)
    s=np.linalg.svd(x,compute_uv=False)
    print(name, 'norm',np.linalg.norm(x),'singular values',np.round(s[:30],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s**2))
for name in ['l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b','l0_mlp_in_b',
             'l0_attn_qkv_b','l0_attn_proj_b','l0_mlp_out_b','lnf_g']:
    x=np.asarray(W[name],dtype=np.float64)
    print(name, 'min/max/mean/std',x.min(),x.max(),x.mean(),x.std())
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Weight spectra only; the harness also rejected the reply unrun because it held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect parameter spectra and LayerNorm geometry first, without computing network activations.

```python
# WHY: Inspect parameter arrays and spectra to identify weight-only compression structure.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
for name in ['tok_emb','pos_emb','l0_mlp_in_w','l0_mlp_out_w','l0_attn_proj_w','head_w']:
    x=np.asarray(W[name], dtype=np.float64)
    s=np.linalg.svd(x,compute_uv=False)
    print(name, 'norm',np.linalg.norm(x),'singular values',np.round(s[:30],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s**2))
for name in ['l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b','l0_mlp_in_b',
             'l0_attn_qkv_b','l0_attn_proj_b','l0_mlp_out_b','lnf_g']:
    x=np.asarray(W[name],dtype=np.float64)
    print(name, 'min/max/mean/std',x.min(),x.max(),x.mean(),x.std())
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Computes spectra and statistics of the weight arrays only.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['tok_emb', 'pos_emb', 'lnf_g', 'lnf_b', 'head_w', 'head_b', 'l0_ln1_g', 'l0_ln1_b', 'l0_attn_qkv_w', 'l0_attn_qkv_b', 'l0_attn_proj_w', 'l0_attn_proj_b', 'l0_ln2_g', 'l0_ln2_b', 'l0_mlp_in_w', 'l0_mlp_in_b', 'l0_mlp_out_w', 'l0_mlp_out_b', 'l1_ln1_g', 'l1_ln1_b', 'l1_attn_qkv_w', 'l1_attn_qkv_b', 'l1_attn_proj_w', 'l1_attn_proj_b', 'l1_ln2_g', 'l1_ln2_b', 'l1_mlp_in_w', 'l1_mlp_in_b', 'l1_mlp_out_w', 'l1_mlp_out_b']
tok_emb norm 6.474343734728158 singular values [2.0746 1.8138 1.5803 1.4766 1.425  1.3991 1.3728 1.2688 1.2549 1.227
 1.1622 1.1129 1.0799 1.0491 1.0094 0.9925 0.94   0.9231 0.8873 0.861
 0.8006 0.7895 0.7484 0.7356 0.7288 0.6807 0.6715 0.6451 0.63   0.6192] energy20 0.7862728874384667
pos_emb norm 6.54155663119451 singular values [3.5707 2.5138 1.9908 1.6853 1.611  1.5329 1.2821 1.1039 1.0066 0.9161
 0.7972 0.781  0.7038 0.6431 0.6332 0.5713 0.5392 0.5043 0.4918 0.4671
 0.4472 0.411  0.4067 0.3963 0.3822 0.3665 0.3599 0.3483 0.3346 0.3166] energy20 0.9211867587440937
l0_mlp_in_w norm 14.402791034785245 singular values [4.5474 2.9342 2.8785 2.7771 2.7121 2.669  2.6025 2.5555 2.4989 2.4659
 2.411  2.3466 2.3141 2.262  2.229  2.1586 2.1373 2.1066 2.0402 1.9979
 1.9559 1.9185 1.894  1.8029 1.7547 1.7338 1.6539 1.6074 1.5756 1.5156] energy20 0.6458463717435248
l0_mlp_out_w norm 10.214038159789396 singular values [2.8565 2.3391 2.3204 2.2341 2.1559 2.1236 2.0817 2.0518 2.0179 1.9527
 1.8929 1.8404 1.8125 1.7812 1.739  1.715  1.6434 1.6197 1.4571 1.4511
 1.3338 1.2674 1.2373 1.2012 1.1476 1.0948 1.0041 0.9576 0.9086 0.8358] energy20 0.7528145246062626
l0_attn_proj_w norm 3.285709438769387 singular values [0.7265 0.7047 0.6811 0.6568 0.6398 0.6323 0.622  0.6132 0.5971 0.5883
 0.5671 0.5635 0.5471 0.5325 0.5244 0.5143 0.5094 0.5002 0.4923 0.4702
 0.4578 0.4437 0.4388 0.4173 0.4104 0.3988 0.388  0.3739 0.3632 0.3602] energy20 0.641828997506744
head_w norm 7.5977442361779595 singular values [3.9246 2.4124 1.9541 1.7321 1.5186 1.4762 1.3815 1.3135 1.2935 1.2718
 1.2507 1.1968 1.154  1.0519 1.0358 0.9977 0.9527 0.9128 0.8993 0.8601
 0.7735 0.7709 0.7204 0.6998 0.677  0.6411 0.6039 0.5928 0.5617 0.5375] energy20 0.8703753565757688
l0_ln1_g min/max/mean/std 0.7554048895835876 1.1636260747909546 0.9095539906993508 0.07236869757363878
l0_ln1_b min/max/mean/std -0.06959035247564316 0.07744719833135605 -0.0014075113959393093 0.026985903142722215
l0_ln2_g min/max/mean/std 1.007503628730774 1.3141940832138062 1.1326300892978907 0.046958542569801046
l0_ln2_b min/max/mean/std -0.152665376663208 0.14764367043972015 -0.0013950667052995414 0.059514720573942984
l0_mlp_in_b min/max/mean/std -0.127360999584198 0.006333806551992893 -0.044217148983079824 0.02001005065683238
l0_attn_qkv_b min/max/mean/std -0.3661411702632904 0.3252341151237488 -0.004878302007874424 0.10126598020154978
l0_attn_proj_b min/max/mean/std -0.06998404860496521 0.06681062281131744 -0.001057924883468786 0.025664960731151983
l0_mlp_out_b min/max/mean/std -0.03170471638441086 
... [240 more characters in messages.jsonl]
~~~~

### Step 3: Astra

LayerNorm gives an exact removable affine component. I’ll inspect weight-derived covariance metrics for the remaining directions, including the attention value/projection matrices.

```python
# WHY: Compute weight-only covariance and alignment diagnostics, without evaluating any network input.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; F=w['pos_emb']
Ce=np.cov(E,rowvar=False,bias=True)
Cf=np.cov(F,rowvar=False,bias=True)
mu=E.mean(0)+F.mean(0)
C=P@(Ce+Cf+np.outer(mu,mu))@P
rms=np.sqrt(np.trace(C)/d)
V=w['l0_attn_qkv_w'][:,256:]; O=w['l0_attn_proj_w']
G1=np.diag(w['l0_ln1_g'])
print('embedding table centered trace',np.trace(Ce),np.trace(Cf),'mean norm',np.linalg.norm(mu),'RMS scale',rms)
print('V singular values',np.linalg.svd(V,compute_uv=False)[:25])
Catt=np.zeros((d,d))
for j in range(4):
    T=P@G1@V[:,32*j:32*(j+1)]@O[32*j:32*(j+1),:]/rms
    K=T.T@(Ce+Cf)@T
    Catt+=K
    print('head',j,'value covariance trace',np.trace(K),'map norm',np.linalg.norm(T))
print('attention bias norm',np.linalg.norm(w['l0_attn_qkv_b'][256:]@O+w['l0_attn_proj_b']))
M=P@np.diag(w['l0_ln2_g'])@w['l0_mlp_in_w']
for name,K in [('identity',P),('emb',C),('emb+0.1att',P@(C+.1*Catt)@P),
               ('emb+0.3att',P@(C+.3*Catt)@P),('emb+att',P@(C+Catt)@P)]:
    val,vec=np.linalg.eigh(K)
    S=(vec*np.sqrt(np.maximum(val,0)))@vec.T
    s=np.linalg.svd(S@M,compute_uv=False)
    print(name,'weighted energy20',np.sum(s[:20]**2)/np.sum(s**2),'singulars',s[:25])
print('W up column norms range',np.quantile(np.linalg.norm(M,axis=0),[0,.1,.5,.9,1]))
print('W down row norms range',np.quantile(np.linalg.norm(w['l0_mlp_out_w'],axis=1),[0,.1,.5,.9,1]))
np.savez('/work/weight_metrics.npz',Ce=Ce,Cf=Cf,Catt=Catt,mu=mu,P=P)
```

> **Reviewer note on this step (code): allowed.** Covariances of the embedding tables and products of weight matrices; no input is run.

**Test harness** (ran the program)

~~~~text
embedding table centered trace 0.625963026064989 0.32550194705252145 mean norm 0.19407323218046119 RMS scale 0.0878499609099105
V singular values [0.91933788 0.8468337  0.83578779 0.82295669 0.80474365 0.79687312
 0.74890627 0.74260839 0.73220979 0.69588872 0.69044194 0.68324982
 0.67225566 0.63369621 0.60620118 0.60018655 0.57828945 0.56244238
 0.55518775 0.52945541 0.49157835 0.48697313 0.47414359 0.45332059
 0.4398391 ]
head 0 value covariance trace 0.9172060918436855 map norm 7.054835842888142
head 1 value covariance trace 1.1464977389060644 map norm 7.970594949506314
head 2 value covariance trace 1.1273940718748285 map norm 7.648278468207585
head 3 value covariance trace 1.0664286527595255 map norm 7.474631170076181
attention bias norm 0.3228554936775667
identity weighted energy20 0.650170890481986 singulars [5.23421761 3.39531031 3.27791487 3.1792613  3.11179263 3.03979238
 2.97422398 2.92832218 2.85199165 2.80278501 2.75214017 2.67470293
 2.65592499 2.57645508 2.52018807 2.44678571 2.41335992 2.3740629
 2.33070454 2.28522096 2.21451965 2.19118366 2.16979332 2.04974093
 2.01004627]
emb weighted energy20 0.8945339870326643 singulars [0.82381457 0.71712011 0.5834559  0.54613306 0.53027471 0.47791376
 0.47543911 0.47056003 0.42564667 0.41070444 0.38683647 0.35563218
 0.33832981 0.33420884 0.31429768 0.28895353 0.26854046 0.26144559
 0.24647879 0.2271566  0.22127014 0.21409775 0.19496034 0.18991244
 0.1720127 ]
emb+0.1att weighted energy20 0.8219975818663867 singulars [0.89240394 0.75508022 0.65133991 0.59946747 0.57253678 0.55909725
 0.53219478 0.52350132 0.49074067 0.47295222 0.45398483 0.44001235
 0.42484493 0.42115603 0.39711981 0.38750322 0.35883287 0.34996266
 0.34522053 0.32301759 0.32185059 0.30933674 0.29862018 0.28431557
 0.26687004]
emb+0.3att weighted energy20 0.8124076796980951 singulars [1.04194086 0.86511724 0.84790243 0.78972807 0.74238953 0.69733955
 0.66651614 0.65472277 0.62615551 0.61951495 0.58826832 0.56439551
 0.5462292  0.53534911 0.52310612 0.50597998 0.48867969 0.4559107
 0.44454059 0.42476319 0.41327427 0.39946592 0.39079249 0.36881781
 0.3449213 ]
emb+att weighted energy20 0.8433310254544671 singulars [1.54651118 1.43282348 1.33026917 1.27147383 1.19619933 1.09817376
 1.06660057 1.01299147 1.00109823 0.95302698 0.88470721 0.85035652
 0.82931003 0.80705105 0.78545294 0.77813451 0.71615119 0.6577816
 0.64559973 0.59927031 0.58910335 0.55428252 0.54038681 0.518178
 0.50477312]
W up column norms range [0.27583197 0.53996053 0.73193841 0.87432022 1.08923995]
W down row norms range [0.14181253 0.30747323 0.4431833  0.55512152 0.72161897]

[passes left 50 of 50; replies left 87 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 4: Astra

I’ll construct a two-sided, weight-only approximation: an input metric from embedding/value matrices and an output metric from the frozen down-projection. I’ll first inspect their conditioning and affine offsets.

```python
# WHY: Diagnose parameter-derived metrics and affine offsets; no inputs, logits, or hidden activations are computed.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
m=np.load('/work/weight_metrics.npz')
P=m['P']; E=w['tok_emb']; F=w['pos_emb']; mu=m['mu']
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
print('token embedding norms:')
print([(repr(c),round(float(np.linalg.norm(E[i])),3)) for i,c in enumerate(vocab)])
for name in ['head_b','l1_ln1_g','l1_ln2_g','l1_mlp_in_b','l0_attn_qkv_w']:
    x=w[name];print(name,'min max mean norm',x.min(),x.max(),x.mean(),np.linalg.norm(x))
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
C=P@(m['Ce']+m['Cf']+np.outer(mu,mu))@P
scale=np.sqrt(np.trace(C)/128)
T=P@np.diag(w['l0_ln1_g'])@V@O/scale
offset=w['l0_ln1_b']@V@O+w['l0_attn_qkv_b'][256:]@O+w['l0_attn_proj_b']
v=mu@(np.eye(128)+T)+offset
print('residual parameter mean norm',np.linalg.norm(v@P),'offset norm',np.linalg.norm(offset))
print('parameter-derived centered covariance traces',
      np.trace(m['Ce']+m['Cf']),np.trace(m['Catt']))
M=P@np.diag(w['l0_ln2_g'])@w['l0_mlp_in_w']
Out=w['l0_mlp_out_w']@P
G=Out@Out.T
for name,R in [('diagonal',np.diag(np.diag(G))),('down_gram',G),
               ('mixed',G+np.diag(np.diag(G)))]:
    ev=np.linalg.eigvalsh(M@R@M.T)[::-1]
    print(name,'energy20',ev[:20].sum()/ev.sum(),'energy10',ev[:10].sum()/ev.sum())
print('effective affine bias range',
      np.quantile(w['l0_ln2_b']@w['l0_mlp_in_w']+w['l0_mlp_in_b'],[0,.1,.5,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Weight norms, Gram matrices and eigenvalues only.

**Test harness** (ran the program)

~~~~text
token embedding norms:
[("'\\n'", 0.803), ("' '", 0.726), ("'!'", 0.798), ("'$'", 0.504), ("'&'", 0.613), ('"\'"', 0.817), ("','", 0.798), ("'-'", 0.779), ("'.'", 0.801), ("'3'", 0.986), ("':'", 0.742), ("';'", 0.808), ("'?'", 0.787), ("'A'", 0.825), ("'B'", 0.806), ("'C'", 0.795), ("'D'", 0.855), ("'E'", 0.846), ("'F'", 0.831), ("'G'", 0.839), ("'H'", 0.84), ("'I'", 0.813), ("'J'", 0.874), ("'K'", 0.853), ("'L'", 0.85), ("'M'", 0.823), ("'N'", 0.839), ("'O'", 0.811), ("'P'", 0.817), ("'Q'", 0.87), ("'R'", 0.827), ("'S'", 0.83), ("'T'", 0.8), ("'U'", 0.866), ("'V'", 0.844), ("'W'", 0.809), ("'X'", 0.945), ("'Y'", 0.821), ("'Z'", 0.884), ("'a'", 0.766), ("'b'", 0.783), ("'c'", 0.764), ("'d'", 0.76), ("'e'", 0.726), ("'f'", 0.754), ("'g'", 0.799), ("'h'", 0.783), ("'i'", 0.766), ("'j'", 0.837), ("'k'", 0.807), ("'l'", 0.745), ("'m'", 0.75), ("'n'", 0.72), ("'o'", 0.732), ("'p'", 0.774), ("'q'", 0.862), ("'r'", 0.747), ("'s'", 0.735), ("'t'", 0.737), ("'u'", 0.762), ("'v'", 0.868), ("'w'", 0.783), ("'x'", 0.85), ("'y'", 0.786), ("'z'", 0.845)]
head_b min max mean norm -0.11320697516202927 0.07019913196563721 -0.02679074148540027 0.4582158927825963
l1_ln1_g min max mean norm 0.7892860770225525 1.0493559837341309 0.9049657299183309 10.253001785028493
l1_ln2_g min max mean norm 0.9325696229934692 1.198439121246338 1.0661372104659677 12.079148746136143
l1_mlp_in_b min max mean norm -0.12209571897983551 0.020618444308638573 -0.02772688648801136 0.8310455902433689
l0_attn_qkv_w min max mean norm -0.407062292098999 0.35990869998931885 -1.964726572110479e-06 12.690562382535239
residual parameter mean norm 0.6817759866156412 offset norm 0.35074614203901183
parameter-derived centered covariance traces 0.9514649731175103 4.2575265553841035
diagonal energy20 0.6705627097727626 energy10 0.44010053771108515
down_gram energy20 0.908960161597059 energy10 0.6966093483502317
mixed energy20 0.8172139663169291 energy10 0.6057302766037347
effective affine bias range [-0.41218565 -0.25008936 -0.15926591 -0.07272481  0.02872277]

[passes left 50 of 50; replies left 86 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 5: Astra

The down-projection makes the effective weight spectrum substantially more concentrated. I’ll also derive a fixed attention-aware metric from parameter covariances and query/key/value products; this is a statistical proxy, not a network run.

```python
# WHY: Derive a parameter-only attention covariance proxy to precondition a weight-matrix approximation.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
m=np.load('/work/weight_metrics.npz')
P=m['P']; C0=m['Ce']+m['Cf']; mu=m['mu']; d=128
g=w['l0_ln1_g']; beta=w['l0_ln1_b']
s=np.sqrt(np.trace(P@(C0+np.outer(mu,mu))@P)/d+1e-5)
N=P@np.diag(g)/s
C1=N.T@C0@N
m1=mu@N+beta
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
O=w['l0_attn_proj_w']
T=np.zeros((d,d)); noise=np.zeros((d,d))
mean=mu+m1@V@O+bv@O+w['l0_attn_proj_b']
for j in range(4):
    sl=slice(32*j,32*(j+1))
    q=Q[:,sl]; k=K[:,sl]; v=V[:,sl]; o=O[sl]
    cq=q.T@C1@q; ck=k.T@C1@k; mq=m1@q+bq[sl]
    svar=(np.trace(cq@ck)+mq@ck@mq)/32
    t=np.arange(1,129,dtype=float)
    alpha=np.mean(np.exp(min(svar,30))/(t-1+np.exp(min(svar,30))))
    tilt=k.T@C1@v@o/np.sqrt(32)
    T+=(1-alpha)*N@q@tilt
    mean+=(1-alpha)*mq@tilt
    noise+=alpha*o.T@v.T@C1@v@o
    print('head',j,'score variance proxy',svar,'concentration proxy',alpha,
          'tilt map norm',np.linalg.norm(N@q@tilt),
          'noise trace',np.trace(alpha*o.T@v.T@C1@v@o))
cov=(np.eye(d)+T).T@C0@(np.eye(d)+T)+noise
simple_cov=C0+.25*m['Catt']
simple_mean=mu+m1@V@O+bv@O+w['l0_attn_proj_b']
print('tilted proxy covariance trace, mean norm',np.trace(P@cov@P),np.linalg.norm(mean@P))
print('simple proxy covariance trace, mean norm',np.trace(P@simple_cov@P),np.linalg.norm(simple_mean@P))
for name,C,b in [('tilt',cov,mean),('simple',simple_cov,simple_mean)]:
    sigma=np.sqrt(np.trace(P@(C+np.outer(b,b))@P)/d+1e-5)
    Cn=P@C@P/sigma**2
    mn=b@P/sigma
    M=P@np.diag(w['l0_ln2_g'])@w['l0_mlp_in_w']
    c=(mn*w['l0_ln2_g']+w['l0_ln2_b'])@w['l0_mlp_in_w']+w['l0_mlp_in_b']
    print(name,'sigma',sigma,'bias-proxy quantiles',np.quantile(c,[0,.1,.5,.9,1]),
          'up-column variance quantiles',np.quantile(np.diag(M.T@Cn@M),[0,.1,.5,.9,1]))
np.savez('/work/attention_weight_metrics.npz',cov=cov,mean=mean,
         simple_cov=simple_cov,simple_mean=simple_mean,T=T,noise=noise)
```

> **Reviewer note on this step (code): allowed.** Analytic covariance proxy built from the embedding tables and weight products, not from a concrete input.

**Test harness** (ran the program)

~~~~text
head 0 score variance proxy 22.106407193312187 concentration proxy 0.9999999840748675 tilt map norm 1.4313002036038693 noise trace 0.9160191573371411
head 1 score variance proxy 25.665868611616812 concentration proxy 0.999999999546864 tilt map norm 2.4411130825061913 noise trace 1.1450141012687027
head 2 score variance proxy 26.00788442251839 concentration proxy 0.9999999996781208 tilt map norm 1.776742014171889 noise trace 1.1259351556894979
head 3 score variance proxy 30.336793216524995 concentration proxy 0.9999999999940579 tilt map norm 2.5709196174083666 noise trace 1.0650486298540751
tilted proxy covariance trace, mean norm 5.197595551957259 0.6815392797755269
simple proxy covariance trace, mean norm 2.0134233574927514 0.6815392789192771
tilt sigma 0.210345165402202 bias-proxy quantiles [-2.0899669  -0.98335785 -0.48059789 -0.03955513  0.33456412] up-column variance quantiles [0.10122834 0.55165386 1.03828134 1.55706462 2.99492039]
simple sigma 0.13917163263290222 bias-proxy quantiles [-2.99446764 -1.3826275  -0.65235462 -0.01765272  0.52827067] up-column variance quantiles [0.0850532  0.45892607 0.92594617 1.39540047 2.48023837]

[passes left 50 of 50; replies left 85 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 6: Astra

I’ll use one permitted EXECUTE pass on supplied practice inputs. These outputs will be diagnostic only, not fitting targets.

```execute
{"networks":["source"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.099699, -4.070717, -4.925212, -5.521304, -4.619234, -0.394326, -5.186019, -3.961732, -5.55154, -6.074933, -5.908835, -5.948095, -5.84009, -1.05474, -0.510846, 0.206951, -2.374386, -0.12378, -1.95075, -0.804131, -0.303802, 0.616545, -1.600559, -1.121133, -0.710427, 0.153312, -1.984175, -1.472584, -0.361974, -3.602617, 0.08842, -0.784912, -0.863739, -3.888757, -1.224045, -1.555079, -4.29763, -1.716989, -5.278099, 2.978437, 2.82696, 2.549414, 2.546866, 1.563119, 2.421476, 1.897934, 3.183491, 1.65063, 0.182248, 1.440446, 2.167445, 3.498887, 1.799803, 2.192232, 1.919254, -0.132651, 1.456284, 3.34246, 4.174418, 1.013186, 0.016594, 2.230155, -3.589382, 2.18639, -3.574114], [-1.925097, -1.305991, -2.816701, -2.628953, -3.000388, 0.308256, -1.963983, -2.977507, -2.557507, -3.815874, -2.960485, -2.85912, -2.704786, 0.232237, -1.563226, 0.464624, 0.58718, -6.063735, -1.277141, -2.745517, -4.469425, -5.159065, -1.80484, -2.52733, -2.70212, -1.521936, -5.184048, -4.579742, -2.948593, -1.055086, 0.305376, -2.647719, -1.426377, -1.553894, -2.587003, -1.137993, -2.723924, -3.95991, -1.625009, 1.991584, 0.784069, 7.334644, 1.496787, 2.981614, 1.312755, -0.730937, -0.667804, 2.330263, -0.280414, 1.257026, 2.054931, 1.662716, 3.462589, -0.530329, 2.796934, 2.032348, 4.532129, 1.579568, 3.951206, -2.143757, 3.748066, 0.827386, 2.771431, 0.689419, -0.968009], [-0.054118, 5.228887, 0.081475, -3.939179, -4.406463, 0.303136, 2.729326, 0.398967, 1.393105, -3.87855, 1.897858, 0.756657, 0.774596, -5.661247, -3.247659, -0.953994, -2.940208, -5.581967, -4.812753, -1.756711, -5.134901, -4.117604, -5.396409, -4.812326, -3.93929, -6.015309, -6.083595, -4.100856, -6.066258, -5.153488, -5.434235, -3.955268, -1.160161, -6.354367, -4.334205, -2.997699, -4.697792, -4.928996, -3.730081, 1.563645, 0.262566, 3.898548, 3.187687, 4.168229, 1.879613, 2.811056, -2.414697, 0.24205, 0.222803, -1.851626, 1.312644, -0.445909, 0.557947, 2.850815, -1.178146, 0.310822, -0.849431, 1.591487, 1.290259, -0.794587, 0.52272, -1.883143, -1.39671, -2.59925, -2.356042], [3.604027, 5.542659, 2.710946, -4.184223, -4.682972, 4.106108, 4.562054, 2.223963, 4.149874, -3.623421, 2.94331, 3.293697, 2.367547, -4.092166, -1.003605, -8.88272, -6.613162, -5.126966, -4.87515, -8.720643, -4.977912, -3.40951, -5.286262, -7.294998, -1.894594, -6.478271, -5.032898, -5.203731, -2.458761, -4.902525, -7.797318, -2.332775, -6.33528, -6.774649, -6.968905, -4.882334, -3.893875, -5.473719, -5.076431, 2.074518, -0.169001, -3.772225, -0.903149, 3.758002, 0.218356, -2.622448, -1.438435, 3.371465, -5.017117, -6.280087, 2.85434, 0.489749, 0.52622, 1.096842, -0.925124, -4.220829, 0.456106, 4.21888, -1.562573, -0.870631, -3.390868, -3.674524, -3.318753, 1.369366, -5.257179], [1.876015, 3.624875, 1.130457, -4.257891, -4.60658, 3.162637, 2.85319, 1.792627, 3.036762, -4.668989, 1.793935, 1.956842, 0.376944, -5.209421, -4.403266, -8.958281, -6.758021, -3.041962, -8.48644
... [8204 more characters in messages.jsonl]
~~~~

### Step 7: Astra

My main design will compress formal coefficient tensors built from the weights: linear and higher-order GELU terms, weighted by the frozen down-projection. I’ll use a fixed, coarse English-character prior for the embedding metric. No sampled activations or EXECUTE results enter this design.

```python
# WHY: Build a weight-only covariance metric and a rank-20 coefficient-tensor initialization.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
d=128; P=np.eye(d)-np.ones((d,d))/d
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# Fixed general-language design prior, not estimated from network outputs or external data.
letters=np.array([8,1.5,3,4,12,2,2,6,7,.15,.8,4,2,7,7,2,.1,6,6,9,3,1,2,.15,2,.07],float)
letters/=letters.sum()
prior=np.full(65,1e-6)
for i,c in enumerate(vocab):
    if 'a'<=c<='z': prior[i]=.72*letters[ord(c)-97]
    elif 'A'<=c<='Z': prior[i]=.055*(.5/26+.5*letters[ord(c)-65])
    elif c==' ': prior[i]=.16
    elif c=='\n': prior[i]=.035
    elif c in ",.;:!?'-": prior[i]=.03/8
prior/=prior.sum()
E=w['tok_emb']; F=w['pos_emb']
me=prior@E; mf=F.mean(0); mu=me+mf
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
Fc=F-mf; Cf=Fc.T@Fc/len(F)
C0=Ce+Cf
s1=np.sqrt(np.trace(P@(C0+np.outer(mu,mu))@P)/d+1e-5)
N1=P@np.diag(w['l0_ln1_g'])/s1
C1=N1.T@C0@N1
m1=mu@N1+w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
Oa=w['l0_attn_proj_w']
T=np.zeros((d,d)); noise=np.zeros((d,d))
mean=mu+m1@V@Oa+bv@Oa+w['l0_attn_proj_b']
alphas=[]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    q=Q[:,sl]; k=K[:,sl]; v=V[:,sl]; o=Oa[sl]
    cq=q.T@C1@q; ck=k.T@C1@k; mq=m1@q+bq[sl]
    svar=(np.trace(cq@ck)+mq@ck@mq)/32
    t=np.arange(1,129,dtype=float)
    # Finite-context concentration proxy, using the Gaussian extreme-value threshold.
    alpha=np.mean(1/t+(1-1/t)*np.maximum(0,1-np.sqrt(2*np.log(t)/max(svar,1e-8))))
    alphas.append(alpha)
    tilt=k.T@C1@v@o/np.sqrt(32)
    T+=(1-alpha)*N1@q@tilt
    mean+=(1-alpha)*mq@tilt
    noise+=alpha*o.T@v.T@C1@v@o
Craw=(np.eye(d)+T).T@C0@(np.eye(d)+T)+noise
s2=np.sqrt(np.trace(P@(Craw+np.outer(mean,mean))@P)/d+1e-5)
mz=mean@P/s2
Cz=P@Craw@P/s2**2
# A small isotropic floor makes the weight surrogate robust to its approximate covariance.
Cz=.97*Cz+.03*np.trace(Cz)/127*P
ev,Z=np.linalg.eigh(P); Z=Z[:,ev>.5]
ev,U=np.linalg.eigh(Z.T@Cz@Z)
L=(U*np.sqrt(np.maximum(ev,1e-10)))@U.T
Li=(U/np.sqrt(np.maximum(ev,1e-10)))@U.T
g=w['l0_ln2_g']; beta=w['l0_ln2_b']; Win=w['l0_mlp_in_w']
hcenter=mz*g+beta
N=L@Z.T@(g[:,None]*Win)
c=hcenter@Win+w['l0_mlp_in_b']
Out=w['l0_mlp_out_w']@P
G=Out@Out.T
S=N.T@N
def coeff(c,v,order):
    s=np.sqrt(1+v); u=c/s
    phi=np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*phi, ndtr(u)+c/s**3*phi]
    for n in range(2,order+1):
        f.append((-1.)**n*phi/s**(n-1)*
                 (eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.asarray(f)
f=coeff(c,np.diag(S),9)
R=np.zeros_like(G); power=np.ones_like(S)
import math
for k in range(7):
    if k: power*=S
    R+=G*np.outer(f[k+1],f[k+1])*power/math.factorial(k)
ev,U=np.linalg.eigh(N@R@N.T)
U=U[:,-20:][:,::-1]
B=U.T@N
A=(Z@Li@U)/g[:,None]
b=c-hcenter@(A@B)
np.savez('/work/tensor_init.npz',A=A,B=B,b_in=b)
np.savez('/work/tensor_setup.npz',N=N,c=c,G=G,L=L,Li=Li,Z=Z,
         hcenter=hcenter,g=g,U=U,B=B,Cz=Cz,mz=mz,prior=prior,Out=Out)
print('head concentration proxies',alphas)
print('metric scale',s2,'mean norm',np.linalg.norm(mz),'covariance trace',np.trace(Cz))
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum())
print('rank',np.linalg.matrix_rank(A@B),'bias range',b.min(),b.max())
print('coefficient variance range',np.quantile(np.diag(S),[0,.1,.5,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Gaussian-moment coefficient tensors from weights and a stated hand-set character prior; no network outputs are used.

**Test harness** (ran the program)

~~~~text
head concentration proxies [np.float64(0.5388316356080223), np.float64(0.5433480498162027), np.float64(0.5406830650905603), np.float64(0.5716449424227263)]
metric scale 0.16852560328285038 mean norm 3.881224640823507 covariance trace 112.89102625978686
retained tensor-gradient energy 0.9051763820408779
rank 20 bias range -1.0371653258789681 0.7360578712881065
coefficient variance range [0.07879816 0.53641499 1.07841528 1.72103869 2.93841817]

[passes left 49 of 50; replies left 83 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 8: Astra

I’ll refine the factors by minimizing a Frobenius reconstruction objective on those coefficient tensors. The objective uses only parameter Gram matrices and scalar coefficient formulas—not examples, logits, or hidden activations.

```python
# WHY: Optimize a finite formal weight-tensor reconstruction objective, using only source weights and candidate weights.
from pathlib import Path
code = r'''
import numpy as np, math, time
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import minimize

z=np.load('/work/tensor_setup.npz')
N=z['N']; c=z['c']; G=z['G']; h=N.shape[0]; r=20; width=N.shape[1]
degree=6
dg=np.diag(G).copy()
S=N.T@N
def coeff(c,v,order):
    s=np.sqrt(1+v); u=c/s
    phi=np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*phi, ndtr(u)+c/s**3*phi]
    for n in range(2,order+1):
        f.append((-1.)**n*phi/s**(n-1)*
                 (eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.asarray(f)
fs=coeff(c,np.diag(S),degree+2)
source_terms=[]
power=np.ones_like(S)
for n in range(degree+1):
    if n: power=power*S/n
    source_terms.append(np.sum(G*power*np.outer(fs[n],fs[n])))
source_total=sum(source_terms)

def unpack(x):
    a=h*r; b=a+r*width
    return x[:a].reshape(h,r), x[a:b].reshape(r,width), x[b:]

def objective(x,components=False):
    U,B,a=unpack(x)
    X=U@B
    XX=X.T@X; SX=N.T@X
    fx=coeff(a,np.maximum(np.diag(XX),0),degree+2)
    px=np.ones_like(XX); ps=np.ones_like(SX)
    rx=np.zeros_like(XX); rs=np.zeros_like(SX)
    da=np.zeros(width); dv=np.zeros(width)
    losses=[]
    for n in range(degree+1):
        if n:
            rx+=G*px*np.outer(fx[n],fx[n])
            rs+=G*ps*np.outer(fs[n],fx[n])
            px=px*XX/n; ps=ps*SX/n
        gx=G*px; gs=G*ps
        cx=gx@fx[n]; cs=gs.T@fs[n]
        losses.append(source_terms[n]+np.dot(fx[n],cx)-2*np.dot(fx[n],cs))
        df=2*(cx-cs)
        da+=df*fx[n+1]
        dv+=.5*df*fx[n+2]
    gradX=2*(X@rx-N@rs)+2*X*dv
    delta=X-N; delta_b=a-c
    reg=.001*np.sum(delta*delta*dg)+.0001*np.sum(delta_b*delta_b*dg)
    gradX+=.002*delta*dg
    da+=.0002*delta_b*dg
    grad=np.concatenate([(gradX@B.T).ravel(),(U.T@gradX).ravel(),da])
    loss=sum(losses)+reg
    if components: return loss,np.asarray(losses),reg
    return loss,grad

def initial():
    return np.concatenate([z['U'].ravel(),z['B'].ravel(),c])

def save(x,path):
    U,B,a=unpack(x)
    # Rebalance the rank factors without changing their product.
    q,rmat=np.linalg.qr(U)
    B=rmat@B
    A=(z['Z']@z['Li']@q)/z['g'][:,None]
    b=a-z['hcenter']@(A@B)
    np.savez(path,A=np.asarray(A,dtype=np.float64),
             B=np.asarray(B,dtype=np.float64),b_in=np.asarray(b,dtype=np.float64))
'''
Path('/work/tensor_optimizer.py').write_text(code)
exec(compile(code,'/work/tensor_optimizer.py','exec'))
x=initial()
f,g=objective(x)
print('source coefficient tensor energies',source_terms)
print('initial objective/components',objective(x,True))
for i in [0,111,2539,3000,9000,len(x)-1]:
    eps=1e-6
    xp=x.copy(); xm=x.copy();xp[i]+=eps;xm[i]-=eps
    fd=(objective(xp)[0]-objective(xm)[0])/(2*eps)
    print('parameter gradient check',i,fd,g[i],abs(fd-g[i]))
start=time.time();counter=[0]
def callback(x):
    counter[0]+=1
    if counter[0]%50==0:
        print('iteration',counter[0],'weight objective',objective(x,True),'seconds',time.time()-start,flush=True)
res=minimize(objective,x,jac=True,method='L-BFGS-B',callback=callback,
             options={'maxiter':400,'maxcor':20,'ftol':1e-11,'gtol':2e-6,'maxls':30})
print(res.message,'iterations',res.nit,'seconds',time.time()-start)
print('final coefficient objective',objective(res.x,True))
np.save('/work/tensor_parameters.npy',res.x)
save(res.x,'/work/tensor_compressed.npz')
```

> **Reviewer note on this step (code): allowed.** L-BFGS on a reconstruction objective between weight-derived tensors; no behavioral targets.

**Test harness** (ran the program)

~~~~text
source coefficient tensor energies [np.float64(5.861114603087866), np.float64(19.01080353830296), np.float64(13.783631425749608), np.float64(1.5077600298237515), np.float64(0.2992679404143579), np.float64(0.23784823570595562), np.float64(0.04091860668761655)]
initial objective/components (np.float64(5.040303140802777), array([0.20820759, 1.51076595, 2.54434038, 0.51599271, 0.10137659,
       0.11670885, 0.02216512]), np.float64(0.020745943958895233))
parameter gradient check 0 0.04824974420003514 0.04824974319898884 1.0010463014076265e-09
parameter gradient check 111 -0.000408134415152972 -0.0004081334932159418 9.219370301905006e-10
parameter gradient check 2539 0.002325255987756236 0.002325258606783413 2.6190271769886697e-09
parameter gradient check 3000 -0.002802313048277938 -0.0028023113458599484 1.7024179895658298e-09
parameter gradient check 9000 -0.0006162501620110561 -0.0006162519880067042 1.8259956480887185e-09
parameter gradient check 13291 0.001419735884411466 0.001419737574817736 1.6904062700388162e-09
iteration 50 weight objective (np.float64(4.718164187583), array([0.00799989, 1.32025365, 2.60026423, 0.5212173 , 0.10607981,
       0.11737211, 0.02278222]), np.float64(0.02219496805807727)) seconds 17.22472310066223
iteration 100 weight objective (np.float64(4.689361679762082), array([0.00539767, 1.25759081, 2.63382237, 0.52280305, 0.10700297,
       0.11703004, 0.02261674]), np.float64(0.023098034501673192)) seconds 26.20047163963318
iteration 150 weight objective (np.float64(4.677028240071755), array([0.00436534, 1.22139829, 2.65470466, 0.52539029, 0.10757897,
       0.11738231, 0.02264451]), np.float64(0.023563869058658468)) seconds 32.525434732437134
iteration 200 weight objective (np.float64(4.67331942136727), array([0.00430042, 1.21365715, 2.65899466, 0.52538048, 0.10740671,
       0.11742671, 0.02256523]), np.float64(0.023588059512463372)) seconds 60.70807671546936
iteration 250 weight objective (np.float64(4.672183848199433), array([0.0041672 , 1.21177537, 2.6601449 , 0.52529973, 0.10725076,
       0.1174638 , 0.02250813]), np.float64(0.02357395661939127)) seconds 74.57486581802368
iteration 300 weight objective (np.float64(4.67173914874239), array([0.00410592, 1.21099494, 2.66061493, 0.52530473, 0.10716659,
       0.11749677, 0.02247168]), np.float64(0.023583581127507948)) seconds 103.00019645690918
iteration 350 weight objective (np.float64(4.671512835363407), array([0.00402558, 1.21058353, 2.66079711, 0.52537743, 0.10715382,
       0.11750054, 0.02245748]), np.float64(0.02361734761358982)) seconds 110.49546122550964
iteration 400 weight objective (np.float64(4.6713743655644535), array([0.0039602 , 1.21062672, 2.6607092 , 0.52535367, 0.10714469,
       0.11748944, 0.02245004]), np.float64(0.023640406736741282)) seconds 122.01849174499512
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT iterations 400 seconds 122.0198187828064
final coefficient objective (np.float64(4.6713743655644535), array([0.0039602 , 1.21062672, 2.6607092 , 0.
... [167 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll make the tensor objective sensitive to the frozen downstream weights as well. The metric will combine the head’s character-prior geometry with analytic weight-tensor sensitivity through block 1, retaining an isotropic component for robustness.

```python
# WHY: Construct a downstream importance metric entirely from parameter products and formal coefficient contractions.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
prior=z['prior']
def cf(c,v,nmax):
    s=np.sqrt(1+v); u=c/s; phi=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    fs=[c*ndtr(u)+v/s*phi,ndtr(u)+c/s**3*phi]
    for n in range(2,nmax+1):
        fs.append((-1.)**n*phi/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.asarray(fs)
def ln_metric(mu,C,g,b):
    pc=P@C@P; pm=mu@P
    total=np.trace(pc)+pm@pm
    s=np.sqrt(total/d+1e-5)
    L=P@np.diag(g)/s
    J=(P-np.outer(pm,pm)/(total+1e-8))@np.diag(g)/s
    return mu@L+b,L.T@C@L,L,J
def attention_metric(mu,C,l):
    mh,Ch,L,J=ln_metric(mu,C,w[f'l{l}_ln1_g'],w[f'l{l}_ln1_b'])
    Q,K,V=np.split(w[f'l{l}_attn_qkv_w'],3,axis=1)
    bq,bk,bv=np.split(w[f'l{l}_attn_qkv_b'],3)
    O=w[f'l{l}_attn_proj_w']
    T=np.zeros((d,d)); TJ=np.zeros((d,d)); noise=np.zeros((d,d))
    outmean=mu+mh@V@O+bv@O+w[f'l{l}_attn_proj_b']
    maps=[]; alphas=[]
    for j in range(4):
        sl=slice(32*j,32*(j+1)); q=Q[:,sl]; k=K[:,sl]; v=V[:,sl]; o=O[sl]
        cq=q.T@Ch@q; ck=k.T@Ch@k; mq=mh@q+bq[sl]
        svar=(np.trace(cq@ck)+mq@ck@mq)/32
        t=np.arange(1,129,dtype=float)
        a=np.mean(1/t+(1-1/t)*np.maximum(0,1-np.sqrt(2*np.log(t)/max(svar,1e-8))))
        tilt=k.T@Ch@v@o/np.sqrt(32)
        T+=(1-a)*L@q@tilt
        TJ+=(1-a)*J@q@tilt
        outmean+=(1-a)*mq@tilt
        noise+=a*o.T@v.T@Ch@v@o
        maps.append(J@v@o); alphas.append(a)
    outC=(np.eye(d)+T).T@C@(np.eye(d)+T)+noise
    return outmean,outC,np.eye(d)+TJ,maps,np.array(alphas)
def mlp_metric(mu,C,l):
    mh,Ch,L,J=ln_metric(mu,C,w[f'l{l}_ln2_g'],w[f'l{l}_ln2_b'])
    M=w[f'l{l}_mlp_in_w']; O=w[f'l{l}_mlp_out_w']@P
    c=mh@M+w[f'l{l}_mlp_in_b']; S=M.T@Ch@M
    f=cf(c,np.diag(S),10)
    K=np.zeros_like(S); power=np.ones_like(S)
    for n in range(1,9):
        power=power*S/n
        K+=np.outer(f[n],f[n])*power
    T=L@M@(f[1][:,None]*O)
    cross=C@T
    outC=C+O.T@K@O+cross+cross.T
    outmean=mu+f[0]@O+w[f'l{l}_mlp_out_b']
    D=np.zeros_like(S); power=np.ones_like(S)
    for n in range(8):
        if n: power=power*S/n
        D+=np.outer(f[n+1],f[n+1])*power
    return outmean,outC,J@M,O,f[1],D

E=w['tok_emb']; F=w['pos_emb']; me=prior@E; mf=F.mean(0)
mu=me+mf
C=E.T@(prior[:,None]*E)-np.outer(me,me)+(F-mf).T@(F-mf)/len(F)
mu,C,_,_,_=attention_metric(mu,C,0)
np.savez('/work/raw_input_metric.npz',mean=mu,cov=C)
mu,C,*_=mlp_metric(mu,C,0)
print('block0 residual parameter metric trace/mean',np.trace(C),np.linalg.norm(mu))
mu,C,Ja,Vmaps,alphas=attention_metric(mu,C,1)
mu,C,H,O,fd,D=mlp_metric(mu,C,1)
print('final residual parameter metric trace/mean',np.trace(C),np.linalg.norm(mu))
_,_,_,Jf=ln_metric(mu,C,w['lnf_g'],w['lnf_b'])
Fisher=np.diag(prior)-np.outer(prior,prior)
Shead=Jf@w['head_w']@Fisher@w['head_w'].T@Jf.T
Gout=O@Shead@O.T
Jmean=np.eye(d)+H@(fd[:,None]*O)
Smlp=Jmean@Shead@Jmean.T+H@(Gout*(D-np.outer(fd,fd)))@H.T
Sback=Ja@Smlp@Ja.T
for a,Vmap in zip(alphas,Vmaps):
    Sback+=a*Vmap@Smlp@Vmap.T
Sback=P@((Sback+Sback.T)/2)@P
e,u=np.linalg.eigh(Sback); Sback=(u*np.maximum(e,0))@u.T
Sback*=127/np.trace(Sback)
Smetric=.8*Sback+.2*P
direct=P@(np.diag(w['lnf_g'])@w['head_w']@Fisher@w['head_w'].T@np.diag(w['lnf_g']))@P
direct*=127/np.trace(direct)
Sdirect=.8*direct+.2*P
print('backward sensitivity top eigenvalues',np.linalg.eigvalsh(Smetric)[-20:][::-1])
print('block1 attention concentration proxies',alphas)
data={k:z[k] for k in z.files}
data['G']=w['l0_mlp_out_w']@Smetric@w['l0_mlp_out_w'].T
data['Smetric']=Smetric
np.savez('/work/tensor_setup_downstream.npz',**data)
data['G']=w['l0_mlp_out_w']@Sdirect@w['l0_mlp_out_w'].T
data['Smetric']=Sdirect
np.savez('/work/tensor_setup_direct.npz',**data)
```

> **Reviewer note on this step (code): allowed.** Analytic moment propagation of a prior-weighted embedding mean and covariance to build a sensitivity metric; no concrete input string is evaluated.

**Test harness** (ran the program)

~~~~text
block0 residual parameter metric trace/mean 40.10385537135733 2.749733199982579
final residual parameter metric trace/mean 64.77266021846116 4.002180369825864
backward sensitivity top eigenvalues [22.0266584  14.21842159  8.07869527  7.05695901  5.25456329  4.76755006
  3.5163912   3.36803993  3.06948901  2.95157628  2.86261437  2.62224014
  2.25563212  2.09517537  1.88373172  1.80370437  1.65642718  1.59709467
  1.40204372  1.34608462]
block1 attention concentration proxies [0.42851297 0.04317857 0.04508013 0.04650058]

[passes left 49 of 50; replies left 81 of 90; tool time used 150 s of 3600 s]
~~~~

### Step 10: Astra

I’ll finish the downstream-weighted design using eight coefficient orders. The direct-head variant is a prebuilt reference; parameter choices remain based solely on the weight-tensor objective.

```python
# WHY: Finish weight-only rank-constrained tensor decompositions, without using EXECUTE measurements.
from pathlib import Path
import numpy as np, time, math
from scipy.optimize import minimize
base=Path('/work/tensor_optimizer.py').read_text()
for name,iterations in [('downstream',900),('direct',500)]:
    code=base.replace("'/work/tensor_setup.npz'",f"'/work/tensor_setup_{name}.npz'").replace('degree=6','degree=8')
    env={}
    exec(compile(code,f'tensor_{name}','exec'),env)
    N=env['N']; G=env['G']; S=env['S']; fs=env['fs']
    R=np.zeros_like(G); power=np.ones_like(S)
    for k in range(8):
        if k: power=power*S/k
        R+=G*power*np.outer(fs[k+1],fs[k+1])
    ev,U=np.linalg.eigh(N@R@N.T)
    U=U[:,-20:][:,::-1]
    x_svd=np.concatenate([U.ravel(),(U.T@N).ravel(),env['c']])
    x_previous=np.load('/work/tensor_parameters.npy')
    choices=[x_svd,x_previous]
    scores=[env['objective'](x,True)[0] for x in choices]
    x=choices[int(np.argmin(scores))]
    print(name,'initial weight-objective choices',scores,'source tensor norms',env['source_terms'],flush=True)
    start=time.time(); count=[0]
    def cb(x):
        count[0]+=1
        if count[0]%150==0:
            print(name,'iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
    res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
                 options={'maxiter':iterations,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
    print(name,res.message,'iterations',res.nit,'objective',env['objective'](res.x,True),flush=True)
    np.save(f'/work/tensor_parameters_{name}.npy',res.x)
    env['save'](res.x,f'/work/tensor_{name}.npz')
    uu,bb,aa=env['unpack'](res.x)
    print(name,'candidate column variance quantiles',
          np.quantile(np.sum((uu@bb)**2,axis=0),[0,.5,.9,1]),
          'coefficient-bias quantiles',np.quantile(aa,[0,.5,.9,1]),flush=True)
# Main design is the downstream-weighted tensor compression.
import shutil
shutil.copyfile('/work/tensor_downstream.npz','/work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Initialization is chosen and optimized by the weight-only objective, without EXECUTE data.

**Test harness** (ran the program)

~~~~text
downstream initial weight-objective choices [np.float64(16.252969339392628), np.float64(16.741335099938443)] source tensor norms [np.float64(15.081676180416665), np.float64(108.65031195394128), np.float64(67.25821769061577), np.float64(6.93014662846373), np.float64(1.5183726859333575), np.float64(1.099522674692339), np.float64(0.19394652326417872), np.float64(0.24909510458991962), np.float64(0.05135732414987106)]
downstream iteration 150 (np.float64(14.764235613434595), array([0.01056436, 2.78036486, 8.80617513, 1.96112642, 0.40866572,
       0.46156251, 0.0898422 , 0.12673736, 0.0317296 ]), np.float64(0.08746745205893428)) seconds 55.12519550323486
downstream iteration 300 (np.float64(14.743081955078837), array([7.48329660e-03, 2.77352221e+00, 8.79720422e+00, 1.96230117e+00,
       4.06325081e-01, 4.61141357e-01, 8.88681110e-02, 1.26572852e-01,
       3.13972189e-02]), np.float64(0.08826642818070102)) seconds 150.1013011932373
downstream iteration 450 (np.float64(14.738278288201306), array([6.29003740e-03, 2.77368340e+00, 8.79632428e+00, 1.96141768e+00,
       4.04989006e-01, 4.60823034e-01, 8.84766568e-02, 1.26442593e-01,
       3.13063856e-02]), np.float64(0.08852522096183514)) seconds 199.76693487167358
downstream iteration 600 (np.float64(14.736465708817724), array([5.89467971e-03, 2.77320931e+00, 8.79671171e+00, 1.96097409e+00,
       4.04368559e-01, 4.60704784e-01, 8.83337548e-02, 1.26398946e-01,
       3.12765978e-02]), np.float64(0.088593280779068)) seconds 250.59646272659302
downstream iteration 750 (np.float64(14.735702489592313), array([5.83442057e-03, 2.77271941e+00, 8.79651389e+00, 1.96119207e+00,
       4.04164918e-01, 4.60671989e-01, 8.82878036e-02, 1.26376300e-01,
       3.12634026e-02]), np.float64(0.0886782836529144)) seconds 350.033255815506
downstream iteration 900 (np.float64(14.735322349476176), array([5.79165246e-03, 2.77267852e+00, 8.79655800e+00, 1.96099448e+00,
       4.04077088e-01, 4.60623702e-01, 8.82743010e-02, 1.26368363e-01,
       3.12599795e-02]), np.float64(0.08869626473730258)) seconds 432.538357257843
downstream STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT iterations 900 objective (np.float64(14.735322349476176), array([5.79165246e-03, 2.77267852e+00, 8.79655800e+00, 1.96099448e+00,
       4.04077088e-01, 4.60623702e-01, 8.82743010e-02, 1.26368363e-01,
       3.12599795e-02]), np.float64(0.08869626473730258))
downstream candidate column variance quantiles [0.06054523 0.7462908  1.31927761 2.40438835] coefficient-bias quantiles [-1.88827907 -0.63799041 -0.12341019  0.66961214]
direct initial weight-objective choices [np.float64(18.218193371047388), np.float64(18.344515307055676)] source tensor norms [np.float64(33.40201772924207), np.float64(94.62392443346322), np.float64(67.82766744383804), np.float64(7.282060074416707), np.float64(1.5549794213426489), np.float64(1.1685143544314305), np.float64(0.20763362438913247), np.float64(0.26439928666242307), np.float64(0.05730548733231827)]
direct iteration 150 (np.floa
... [1329 more characters in messages.jsonl]
~~~~

### Step 11: Astra

The main file is now built. I’ll measure it with EXECUTE; these measurements will not be used as optimization targets.

```execute
{"networks":["/work/answer.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[-4.834836, -3.720113, -5.071958, -5.654587, -4.761103, -0.541478, -5.170443, -3.732826, -5.975776, -6.477777, -6.181377, -6.1979, -6.142106, -1.458278, -0.937303, -0.16183, -2.164853, -0.198182, -2.045222, -0.837324, -0.658086, 0.764743, -1.666355, -1.352305, -0.911963, -0.39253, -1.949295, -1.664104, -0.75946, -3.87002, 0.000728, -1.033686, -1.276641, -4.088197, -1.392628, -1.886676, -4.061099, -2.118651, -5.33596, 3.083687, 2.8507, 2.438276, 2.817561, 1.601813, 2.658407, 2.107404, 3.382088, 1.871076, 0.049988, 1.741899, 2.511586, 3.393186, 1.943174, 2.270685, 2.007309, -0.081465, 1.735655, 3.493994, 4.058777, 1.114776, 0.474026, 2.618261, -3.521479, 2.229587, -3.606839], [-2.037897, -0.44919, -2.721819, -3.130792, -3.535307, 0.0244, -1.215095, -2.752223, -1.749876, -4.514151, -3.999436, -2.119255, -2.532182, -1.907352, -3.726068, -0.982638, -1.203106, -6.355021, -2.786984, -4.267947, -7.028037, -5.726248, -2.715234, -4.167129, -4.828572, -2.8153, -5.377418, -4.94666, -3.753953, -2.016528, -1.957559, -4.34621, -3.096592, -1.900265, -3.706282, -2.71887, -2.99795, -5.430261, -2.055521, 3.444486, 1.36884, 5.982483, 2.343354, 3.873886, 1.367723, 0.599576, -0.884856, 2.986136, -0.862994, 1.267193, 2.387102, 2.112394, 4.449888, -0.598409, 3.332567, 2.377193, 4.726171, 1.601868, 4.500989, -0.600691, 4.640266, 1.958313, 2.987972, 0.700706, -0.928772], [0.639188, 5.58929, -1.52855, -5.570085, -5.953196, 0.232555, 1.10499, -0.044313, 0.14236, -5.048024, -0.083743, -0.696639, -0.946486, -6.501273, -4.51987, -2.337243, -3.318301, -5.63022, -5.490672, -2.016877, -4.895603, -2.665315, -5.881553, -5.825555, -4.414422, -6.961374, -5.992524, -4.034127, -6.611983, -6.344542, -5.459102, -5.533082, -1.354917, -7.339178, -4.723916, -2.952712, -5.92142, -5.087872, -5.743671, 1.712931, 0.263122, 3.23231, 4.116606, 4.551491, 2.408914, 2.813783, -1.360456, 1.241193, -0.106519, -1.428962, 1.168092, -0.486479, 0.332416, 3.594521, -1.379475, -0.399335, -1.018135, 2.296506, 2.305285, -0.330831, 0.50517, -0.645939, -2.885169, -1.160181, -3.585764], [2.3079, 5.328789, 2.018201, -5.28013, -5.64916, 4.147641, 3.917608, 1.813453, 3.549736, -4.968869, 2.603812, 2.619462, 1.452109, -5.467272, -1.576691, -9.133396, -7.628303, -6.064227, -5.535026, -9.005736, -5.6407, -4.542337, -6.027988, -8.091629, -2.339011, -6.861286, -5.786207, -5.964853, -3.519004, -6.059411, -7.665264, -2.477565, -6.811065, -8.330655, -7.147156, -5.601709, -4.644028, -6.428451, -5.912762, 2.398615, 0.198443, -3.137324, 0.599916, 3.692661, 1.045814, -1.67489, -1.247413, 3.498804, -5.069145, -6.124558, 2.893745, 1.519979, 1.849298, 1.788405, -1.260666, -4.232542, 1.803379, 4.88856, -0.361219, -0.69643, -3.448325, -3.560442, -3.710157, 1.632357, -5.898888], [0.434634, 4.703565, 0.639196, -5.163571, -5.545891, 3.922823, 2.703806, 1.897617, 2.142916, -5.765625, 1.489738, 1.232203, -0.011646, -5.667847, -4.468316, -8.044574, -6.254711, -4.111638, -8
... [8164 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll compare two already-built reference designs on the same practice inputs. This is a diagnostic comparison, not a parameter search or fitting step.

```execute
{"networks":["/work/tensor_compressed.npz","/work/tensor_direct.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"tensor_compressed__outputs": [[-4.263142, -3.918121, -5.080224, -5.694988, -4.729997, -0.47481, -5.354352, -3.737605, -5.837734, -6.265062, -6.098508, -6.109774, -5.981379, -1.196187, -0.844525, -0.202086, -1.920746, -0.448834, -2.04921, -0.812481, -0.887648, 1.150732, -1.73537, -1.581236, -1.168221, -0.524919, -1.871641, -1.80796, -0.764082, -3.905828, -0.122321, -1.313558, -1.144202, -3.63647, -1.648629, -1.645308, -4.464374, -2.130751, -5.326226, 2.99463, 2.960229, 2.607619, 2.82015, 1.467935, 2.474099, 2.285885, 3.134869, 2.059697, 0.074258, 1.813948, 2.399869, 3.456688, 2.167501, 1.811487, 2.010596, -0.095145, 1.778384, 3.486574, 4.050676, 0.868803, 0.326764, 2.731457, -3.567722, 2.221923, -3.648404], [-2.640285, -0.104658, -3.196761, -3.905392, -4.470766, -0.298845, -1.653057, -3.777688, -2.915798, -5.495537, -3.505056, -3.023383, -3.292179, -1.619268, -3.392939, -1.503818, -0.864886, -5.505397, -3.349394, -4.004757, -6.84823, -5.272571, -2.988659, -4.348644, -4.176973, -3.099066, -4.55997, -5.683096, -3.441989, -2.544136, -1.038876, -3.782969, -2.834249, -2.232616, -3.579734, -3.430873, -3.196092, -5.926945, -2.904237, 3.23203, 0.649404, 5.681029, 2.780316, 3.786163, 0.92644, 0.272981, -1.074746, 2.921682, -1.155038, 1.572214, 2.991878, 2.400017, 4.795245, -0.87834, 3.574141, 2.015522, 5.454715, 2.483608, 4.908924, -1.634571, 4.482539, 1.306134, 2.527051, 1.211693, -1.150433], [0.18675, 5.849248, -1.848732, -5.53892, -5.984915, 0.236201, 0.991452, 0.198334, -0.219897, -4.955872, -0.725273, -1.099145, -1.334496, -6.635822, -4.496496, -2.070298, -2.844849, -5.754943, -5.007878, -1.807194, -5.207409, -3.376925, -5.701083, -5.54173, -5.154877, -6.177123, -5.690269, -3.963461, -6.533173, -6.169894, -4.637809, -4.989486, -1.450264, -7.208223, -4.623916, -2.576882, -5.58719, -4.95313, -5.614406, 1.334354, 0.548857, 3.179143, 4.103867, 4.339541, 2.278376, 3.047735, -1.700897, 1.078578, 0.015467, -0.83791, 1.319308, 0.014761, 0.631533, 3.222491, -1.137345, -0.422985, -0.479031, 1.6144, 2.441871, 0.076324, 1.073359, -0.371153, -2.610771, -0.900119, -3.29647], [2.544259, 5.003243, 2.100082, -5.177947, -5.457878, 4.290331, 3.752738, 1.141681, 3.406462, -4.621483, 2.572131, 2.545221, 1.421018, -4.434599, -0.724756, -8.382854, -6.970323, -5.085896, -5.067014, -8.538555, -5.399955, -3.990279, -5.550337, -8.013618, -1.785738, -6.19963, -4.787219, -5.438427, -2.934389, -5.478495, -7.581122, -1.560808, -5.803978, -7.353858, -7.1179, -4.83346, -4.266344, -5.721467, -5.32639, 2.028489, -0.079034, -3.505052, 0.202108, 3.8306, 0.709891, -1.806932, -1.534417, 3.188788, -5.305102, -6.677882, 2.288949, 1.218752, 1.748136, 1.174889, -1.818666, -4.580047, 0.923398, 5.149629, -0.137879, -1.140374, -3.794469, -4.035731, -3.716404, 1.834429, -5.719288], [2.873259, 3.834096, 1.238806, -4.31922, -4.724726, 3.320701, 3.251915, 1.42529, 3.608837, -4.544428, 2.505985, 2.285016, 0.982643, -4.643071, -4.293548, -6.978897, -6.46375
... [8243 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I’ll summarize the permitted measurements and separately inspect positional weight structure. The latter may clarify limitations of the covariance proxy without using behavioral data to fit weights.

```python
# WHY: Summarize EXECUTE outputs and independently inspect bilinear parameter structure; no networks are run.
import numpy as np
from scipy.special import logsumexp
for p in [1,2,3]:
    f=np.load(f'/work/pass_{p}.npz')
    print('pass',p,'keys',f.files)
s=np.load('/work/pass_1.npz')['source__outputs']
def report(name,c,ref):
    lp=ref-logsumexp(ref,axis=1,keepdims=True)
    lq=c-logsumexp(c,axis=1,keepdims=True)
    kl=np.sum(np.exp(lp)*(lp-lq),axis=1)
    print(name,'positions',len(c),'agreement',np.mean(c.argmax(1)==ref.argmax(1)),
          'mean KL',kl.mean(),'KL per position',np.round(kl,4))
report('main',np.load('/work/pass_2.npz')['answer__outputs'],s)
f=np.load('/work/pass_3.npz')
for key in f.files:
    if key.endswith('__outputs'):report(key,f[key],s[:8])

w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup.npz'); prior=z['prior']; d=128
P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb'];F=w['pos_emb'];me=prior@E;mf=F.mean(0)
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
Cf=(F-mf).T@(F-mf)/len(F)
mu=me+mf
s0=np.sqrt(np.trace(P@(Ce+Cf+np.outer(mu,mu))@P)/d+1e-5)
L=P@np.diag(w['l0_ln1_g'])/s0
Ct=L.T@Ce@L; Cp=L.T@Cf@L
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
for j in range(4):
    sl=slice(32*j,32*(j+1)); q=Q[:,sl];k=K[:,sl]
    components=np.array([[np.trace((q.T@a@q)@(k.T@b@k))/32 for b in [Ct,Cp]] for a in [Ct,Cp]])
    # A bilinear product of learned positional parameters, summarized by diagonal offsets.
    poskernel=F@L@q@k.T@L.T@F.T/np.sqrt(32)
    diagmeans=[np.diagonal(poskernel,offset=-lag).mean() for lag in range(12)]
    print('head',j,'token/position score-variance components',components)
    print('position-kernel lag means',np.round(diagmeans,3),
          'overall mean/std',poskernel.mean(),poskernel.std())
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results and computes bilinear products of weights.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
pass 2 keys ['answer__outputs']
pass 3 keys ['tensor_compressed__outputs', 'tensor_direct__outputs']
main positions 16 agreement 0.8125 mean KL 0.35662100536846847 KL per position [0.0145 0.3946 0.1532 0.1136 0.1293 0.0724 2.0261 0.1165 1.0897 0.0147
 0.3899 0.2542 0.0104 0.0339 0.6513 0.2416]
tensor_compressed__outputs positions 8 agreement 0.75 mean KL 0.3416566640424707 KL per position [0.0209 0.6748 0.1929 0.1769 0.2326 0.1112 1.1951 0.1289]
tensor_direct__outputs positions 8 agreement 0.75 mean KL 0.35365123004847177 KL per position [0.0113 0.8713 0.1981 0.1349 0.1518 0.0607 1.2371 0.1639]
head 0 token/position score-variance components [[ 0.38447417  1.95303937]
 [ 0.03757868 10.3292587 ]]
position-kernel lag means [ 2.256  2.711  3.126  2.773  1.884  1.128  0.771  0.59   0.341  0.056
 -0.151 -0.278] overall mean/std 0.12648010701776005 3.5511707966235195
head 1 token/position score-variance components [[ 0.63434148  2.12312721]
 [ 0.03942457 10.02816784]]
position-kernel lag means [2.73  3.315 3.494 2.8   1.857 1.273 1.055 0.869 0.585 0.313 0.144 0.05 ] overall mean/std 0.12362993659550975 3.4833610224620735
head 2 token/position score-variance components [[ 0.36184675  0.54955625]
 [ 0.02185836 14.07645924]]
position-kernel lag means [ 2.902  4.06   4.56   3.487  2.013  1.23   1.115  0.964  0.556  0.158
 -0.044 -0.099] overall mean/std 0.1270180723243903 4.077518212982679
head 3 token/position score-variance components [[ 0.30767622  0.529946  ]
 [ 0.04305887 20.49409449]]
position-kernel lag means [5.901 7.868 5.487 2.575 1.432 1.828 1.887 1.06  0.451 0.138 0.289 0.238] overall mean/std 0.14415964278305607 4.795158256756632

[passes left 47 of 50; replies left 77 of 90; tool time used 889 s of 3600 s]
~~~~

### Step 14: Astra

The small practice measurement does not establish a pass. Separately, the weight analysis shows that all four attention heads favor nearby positional lags, so treating their value contributions as independent is a poor structural approximation. I’ll replace that assumption with a fixed convolution metric derived from averaged positional weight products.

```python
# WHY: Improve the weight-only input metric using cross-head positional alignment, not behavioral measurements.
import numpy as np, math
from scipy.special import logsumexp, ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
old=np.load('/work/tensor_setup_downstream.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
prior=old['prior']; E=w['tok_emb']; F=w['pos_emb']
me=prior@E; mf=F.mean(0)
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
Cf=(F-mf).T@(F-mf)/len(F); mu=me+mf
s1=np.sqrt(np.trace(P@(Ce+Cf+np.outer(mu,mu))@P)/d+1e-5)
L1=P@np.diag(w['l0_ln1_g'])/s1
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
Oa=w['l0_attn_proj_w']; beta1=w['l0_ln1_b']
Hs=[]; maps=[]
for j in range(4):
    sl=slice(32*j,32*(j+1));q=Q[:,sl];k=K[:,sl]
    # Averaged bilinear parameter coefficients, not scores from any input sequence.
    qm=(me@L1+beta1)@q+bq[sl]
    positional=(F@L1@q+qm)@(F@L1@k).T/np.sqrt(32)
    # Remove row constants before averaging unequal-length diagonals.
    positional-=positional.mean(axis=1,keepdims=True)
    lag=np.array([np.diagonal(positional,offset=-l).mean() for l in range(128)])
    # Shrink sparsely supported long-lag summaries to their common tail mean.
    support=np.arange(128,0,-1)
    tail=lag[32:96].mean()
    lag=(support*lag+8*tail)/(support+8)
    H=np.zeros((128,128))
    for t in range(128):
        l=np.arange(t+1)
        a=np.exp(lag[l]-logsumexp(lag[l]))
        H[t,t-l]=a
    Hs.append(H)
    maps.append(L1@V[:,sl]@Oa[sl])
    print('head',j,'lag coefficients first12',np.round(lag[:12],3),
          'mean diagonal',np.trace(H)/128,'squared norm / 128',np.sum(H*H)/128,
          'average lag',sum(np.sum(np.diagonal(H,offset=-l))*l for l in range(128))/128)
# Token covariance is computed from contractions of the fixed convolution maps.
Ct=Ce.copy()
for j in range(4):
    a=np.trace(Hs[j])/128
    Ct+=a*(Ce@maps[j]+maps[j].T@Ce)
for j in range(4):
    for k in range(4):
        a=np.sum(Hs[j]*Hs[k])/128
        Ct+=a*maps[j].T@Ce@maps[k]
# Positional contribution is a product of learned parameter matrices and fixed design maps.
Flinear=F.copy()
for H,T in zip(Hs,maps): Flinear+=H@F@T
mp=Flinear.mean(0); Fc=Flinear-mp
Cp=Fc.T@Fc/128
offset=beta1@V@Oa+bv@Oa+w['l0_attn_proj_b']
mean=me@(np.eye(d)+sum(maps))+mp+offset
Craw=(Ct+Cp); Craw=(Craw+Craw.T)/2
s2=np.sqrt(np.trace(P@(Craw+np.outer(mean,mean))@P)/d+1e-5)
mz=mean@P/s2
Cz=P@Craw@P/s2**2
Cz=.97*Cz+.03*np.trace(Cz)/127*P
Z=old['Z']; ev,U=np.linalg.eigh(Z.T@Cz@Z)
L=(U*np.sqrt(np.maximum(ev,1e-10)))@U.T
Li=(U/np.sqrt(np.maximum(ev,1e-10)))@U.T
g=w['l0_ln2_g']; hcenter=mz*g+w['l0_ln2_b']
N=L@Z.T@(g[:,None]*w['l0_mlp_in_w'])
c=hcenter@w['l0_mlp_in_w']+w['l0_mlp_in_b']
def cf(c,v,nmax):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,nmax+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
S=N.T@N;fs=cf(c,np.diag(S),10);G=old['G']
R=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    R+=G*power*np.outer(fs[k+1],fs[k+1])
ev,U=np.linalg.eigh(N@R@N.T);U=U[:,-20:][:,::-1]
data={k:old[k] for k in old.files}
data.update(N=N,c=c,L=L,Li=Li,hcenter=hcenter,U=U,B=U.T@N,Cz=Cz,mz=mz)
np.savez('/work/tensor_setup_convolution.npz',**data)
np.savez('/work/convolution_metric.npz',mean=mean,cov=Craw,H=np.array(Hs),maps=np.array(maps))
print('cross-head overlap matrix',np.array([[np.sum(a*b)/128 for b in Hs] for a in Hs]))
print('raw metric trace/token/position',np.trace(Craw),np.trace(Ct),np.trace(Cp),'scale',s2)
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum())
A=(Z@Li@U)/g[:,None]; B=U.T@N;b=c-hcenter@(A@B)
np.savez('/work/convolution_init.npz',A=A,B=B,b_in=b)
```

> **Reviewer note on this step (code): allowed.** Lag kernel and metric are derived from positional-embedding and attention weight products, not from inputs or measurements.

**Test harness** (ran the program)

~~~~text
head 0 lag coefficients first12 [ 1.664  2.056  2.39   2.009  1.128  0.379  0.005 -0.206 -0.481 -0.787
 -1.015 -1.168] mean diagonal 0.13626057062763436 squared norm / 128 0.17083221527736397 average lag 3.556085262479945
head 1 lag coefficients first12 [ 2.105  2.618  2.728  2.022  1.088  0.498  0.251  0.033 -0.278 -0.574
 -0.769 -0.893] mean diagonal 0.154181427117606 squared norm / 128 0.18669268854459106 average lag 3.1313320289072095
head 2 lag coefficients first12 [ 2.261  3.32   3.737  2.679  1.25   0.477  0.331  0.151 -0.273 -0.685
 -0.906 -0.989] mean diagonal 0.09906241018004637 squared norm / 128 0.26326902813909414 average lag 2.549198057303145
head 3 lag coefficients first12 [ 5.057  6.871  4.574  1.786  0.671  1.008  1.026  0.212 -0.396 -0.726
 -0.615 -0.692] mean diagonal 0.13383062838937215 squared norm / 128 0.6322090641417286 average lag 1.05754620910843
cross-head overlap matrix [[0.17083222 0.17580459 0.20272675 0.19396386]
 [0.17580459 0.18669269 0.21508398 0.23904425]
 [0.20272675 0.21508398 0.26326903 0.25614835]
 [0.19396386 0.23904425 0.25614835 0.63220906]]
raw metric trace/token/position 2.5398595346718724 2.3047087397605694 0.23515079491130259 scale 0.1507160573535986
retained tensor-gradient energy 0.9618211493199437

[passes left 47 of 50; replies left 76 of 90; tool time used 891 s of 3600 s]
~~~~

### Step 15: Astra

The convolution metric retains about 96.2% of the weight-tensor gradient energy in 20 directions, versus about 90.5% for the earlier independent-head metric. I’ll refine this structurally better-supported design using the same weight-only objective.

```python
# WHY: Optimize the revised rank-20 design against formal parameter tensors, with no behavioral targets.
from pathlib import Path
import numpy as np,time
from scipy.optimize import minimize
code=Path('/work/tensor_optimizer.py').read_text()
code=code.replace("'/work/tensor_setup.npz'","'/work/tensor_setup_convolution.npz'").replace('degree=6','degree=8')
env={};exec(compile(code,'convolution_tensor_optimizer','exec'),env)
z=env['z']; xs=env['initial']()
old=np.load('/work/tensor_downstream.npz')
UU=z['L']@z['Z'].T@(z['g'][:,None]*old['A'])
aa=z['hcenter']@(old['A']@old['B'])+old['b_in']
xo=np.concatenate([UU.ravel(),old['B'].ravel(),aa])
scores=[env['objective'](x,True)[0] for x in [xs,xo]]
x=[xs,xo][int(np.argmin(scores))]
print('initial weight objectives',scores,'source tensor norms',env['source_terms'],flush=True)
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:
        print('iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':800,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
print(res.message,'iterations',res.nit,'final objective',env['objective'](res.x,True))
np.save('/work/tensor_parameters_convolution.npy',res.x)
env['save'](res.x,'/work/tensor_convolution.npz')
env['save'](res.x,'/work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Same weight-tensor objective; no EXECUTE data is used.

**Test harness** (ran the program)

~~~~text
initial weight objectives [np.float64(11.617720093325527), np.float64(15.577540382139896)] source tensor norms [np.float64(15.296574528082449), np.float64(126.01427314818598), np.float64(66.52473708693397), np.float64(9.440644591682398), np.float64(1.5727735338386533), np.float64(1.5515837594461654), np.float64(0.2414819979213192), np.float64(0.3724131753329404), np.float64(0.07493267864857114)]
iteration 150 (np.float64(10.775376197420464), array([0.0064873 , 1.80334413, 6.10939493, 1.80936718, 0.28230112,
       0.44590617, 0.08245073, 0.13257783, 0.03560155]), np.float64(0.06794525878246507)) seconds 16.169114589691162
iteration 300 (np.float64(10.760525228296), array([5.19452753e-03, 1.80210826e+00, 6.10378153e+00, 1.80688180e+00,
       2.80772804e-01, 4.44292010e-01, 8.16288705e-02, 1.31869992e-01,
       3.52257534e-02]), np.float64(0.06876967386441862)) seconds 31.671804189682007
iteration 450 (np.float64(10.757527062505924), array([4.76673076e-03, 1.79998593e+00, 6.10496057e+00, 1.80625976e+00,
       2.80145070e-01, 4.44193019e-01, 8.13099456e-02, 1.31849659e-01,
       3.51179627e-02]), np.float64(0.06893841548741986)) seconds 46.62590003013611
iteration 600 (np.float64(10.756525625874842), array([4.64928713e-03, 1.79978111e+00, 6.10480862e+00, 1.80613099e+00,
       2.79933925e-01, 4.44118257e-01, 8.12216803e-02, 1.31798886e-01,
       3.50954216e-02]), np.float64(0.06898744855381432)) seconds 61.85545015335083
iteration 750 (np.float64(10.756140297611287), array([4.62437065e-03, 1.79987248e+00, 6.10463305e+00, 1.80611419e+00,
       2.79780814e-01, 4.44081758e-01, 8.11915275e-02, 1.31773563e-01,
       3.50907836e-02]), np.float64(0.06897775603367118)) seconds 77.17231774330139
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT iterations 800 final objective (np.float64(10.756074464249535), array([4.63013727e-03, 1.79983505e+00, 6.10466002e+00, 1.80612048e+00,
       2.79736988e-01, 4.44070543e-01, 8.11844125e-02, 1.31767379e-01,
       3.50899253e-02]), np.float64(0.0689795315244616))

[passes left 47 of 50; replies left 75 of 90; tool time used 974 s of 3600 s]
~~~~

### Step 16: Astra

I’ll measure the revised convolution-based design on the same 16 practice inputs.

```execute
{"networks":["/work/answer.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[-4.277197, -3.97343, -5.015423, -5.567099, -4.659015, -0.372789, -5.327709, -3.831728, -5.824054, -6.119159, -6.194345, -6.142664, -6.04792, -1.068131, -0.44048, 0.230227, -1.897617, -0.098744, -1.793004, -0.59021, -0.498947, 0.782737, -1.460608, -1.19243, -0.611698, 0.121815, -1.689681, -1.570779, -0.3725, -3.541128, 0.182861, -0.571363, -0.804362, -3.804967, -1.370945, -1.429211, -4.137932, -1.744643, -5.288249, 2.821794, 2.729641, 2.374373, 2.638886, 1.431727, 2.394449, 1.935271, 3.201032, 1.760959, -0.047461, 1.339252, 2.138196, 3.459289, 2.059405, 2.030984, 1.854026, -0.27153, 1.446554, 3.436153, 4.03924, 0.915289, 0.172379, 2.342052, -3.602975, 2.288314, -3.51766], [-5.195993, -0.623098, -3.270263, -3.854157, -4.317316, -0.485198, -1.747437, -4.436019, -3.887097, -6.377754, -4.631944, -3.555382, -3.800514, -1.855519, -2.887283, -0.698003, -1.925743, -5.136059, -3.558169, -3.524051, -7.739349, -5.598283, -2.452754, -4.542059, -4.189837, -3.908224, -5.152443, -6.615685, -3.553405, -2.446468, -1.756911, -3.668666, -3.680705, -3.875913, -3.891703, -4.694132, -2.397299, -6.998676, -2.589949, 4.388941, 1.77169, 4.876257, 2.457946, 4.327458, 1.848168, 1.574707, 0.121977, 2.513495, -0.780427, 1.150875, 3.686477, 2.193638, 5.825554, 0.225505, 3.730934, 2.048566, 5.213694, 3.525708, 5.012315, -0.770772, 4.796188, 0.307339, 3.224793, 1.444352, -0.612254], [-0.198414, 5.706766, -1.324412, -5.15071, -5.62346, -0.081738, 1.256959, 0.492701, -0.154751, -4.856341, -0.456556, -0.8926, -1.118121, -7.073553, -4.416741, -2.084995, -2.180566, -6.39789, -4.718068, -1.508974, -6.157888, -3.851576, -5.479278, -5.373054, -4.264786, -5.992009, -5.911859, -3.890288, -6.434499, -5.831328, -4.227753, -4.318661, -1.61376, -7.18854, -5.00546, -2.473971, -5.02087, -4.645201, -5.417577, 1.15716, 0.246644, 3.121087, 3.876587, 3.789748, 1.712285, 2.629307, -2.195939, 1.271387, -0.560692, -2.466178, 1.806655, 0.312747, 1.463237, 3.4146, -1.056924, -0.637507, 0.128519, 2.132851, 1.429919, 0.265472, 1.487284, -0.177681, -2.305936, -1.668382, -2.509823], [2.979758, 4.470065, 2.115679, -4.726691, -4.905858, 4.605328, 3.476918, 1.328516, 3.465647, -3.933207, 2.466435, 2.60208, 1.741373, -3.438712, -0.464501, -8.321139, -6.941229, -4.409801, -5.23117, -8.77187, -5.642904, -3.512236, -5.248184, -8.077109, -2.618473, -6.048143, -4.429972, -4.903342, -2.664807, -5.149834, -7.56292, -2.091395, -6.079682, -6.820526, -7.292253, -4.63119, -4.079445, -5.027548, -4.722297, 2.571913, 0.101118, -3.640361, -0.81631, 4.460096, 0.459766, -1.442068, -1.613886, 3.24339, -5.103839, -6.172703, 1.723093, 0.983576, 1.139203, 1.24751, -2.131986, -4.466626, 0.428973, 4.599174, -1.184806, -0.653411, -3.435928, -3.924825, -3.158297, 2.672661, -5.361557], [3.113337, 4.741534, 1.774125, -4.523341, -4.873766, 4.194671, 3.572103, 2.151186, 3.83306, -4.511591, 2.76015, 2.569313, 1.383029, -5.215994, -3.661484, -7.737613, -6.405445, -4.898679, -
... [8198 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll inspect position-dependent parameter scales before making further approximations. This uses norms and bilinear summaries of embedding weights only.

```python
# WHY: Diagnose position-dependent weight geometry; no actual input or hidden activation is evaluated.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup.npz');prior=z['prior']
P=np.eye(128)-np.ones((128,128))/128
E=w['tok_emb'];F=w['pos_emb'];me=prior@E
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
scales=np.sqrt((np.trace(P@Ce@P)+np.sum(((F+me)@P)**2,axis=1))/128+1e-5)
print('position embedding row norm quantiles',np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print('parameter RMS scale per 16-position bin',[scales[i:i+16].mean() for i in range(0,128,16)])
print('position norms first16',np.linalg.norm(F,axis=1)[:16])
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
g=w['l0_ln1_g']; beta=w['l0_ln1_b']
# A rescaled positional parameter table, using population second moments rather than token inputs.
R=((F+me)@P)*g/scales[:,None]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    bilinear=(R@Q[:,sl]+beta@Q[:,sl]+bq[sl])@(R@K[:,sl]).T/np.sqrt(32)
    bilinear-=bilinear.mean(1,keepdims=True)
    out=[]
    for start in range(0,128,16):
        rows=np.arange(max(start,8),start+16)
        out.append([bilinear[rows,rows-l].mean() for l in range(7)])
    print('head',j,'binned lag-0..6 summaries\n',np.round(out,2))
np.savez('/work/position_scale_statistics.npz',scales=scales,R=R,Ce=Ce,me=me)
```

> **Reviewer note on this step (code): allowed.** Bilinear summaries of positional weights with prior-mean statistics; no input string is run.

**Test harness** (ran the program)

~~~~text
position embedding row norm quantiles [0.47683031 0.51602595 0.55600052 0.62577312 1.2343149 ]
parameter RMS scale per 16-position bin [np.float64(0.08888090572427919), np.float64(0.08348549347680012), np.float64(0.08380775089098645), np.float64(0.08296019872791818), np.float64(0.08321108461308575), np.float64(0.08278668543008036), np.float64(0.08390804721025664), np.float64(0.08809391400371827)]
position norms first16 [1.2343149  0.85605943 0.72853375 0.66001311 0.60796808 0.61124089
 0.5997595  0.61581574 0.60429128 0.60782011 0.59140814 0.57415892
 0.57331668 0.58094719 0.5993969  0.59252874]
head 0 binned lag-0..6 summaries
 [[-2.31 -2.16 -1.91 -2.34 -3.41 -4.4  -4.75]
 [-2.09 -1.93 -1.68 -2.08 -3.08 -4.02 -4.44]
 [-2.18 -1.72 -1.39 -1.83 -2.74 -3.57 -3.96]
 [-0.25  0.2   0.55  0.16 -0.79 -1.78 -2.36]
 [ 2.04  2.59  2.97  2.49  1.5   0.59  0.03]
 [ 4.44  4.89  5.33  4.91  3.83  3.06  2.67]
 [ 7.18  7.63  8.06  7.58  6.63  5.87  5.42]
 [ 9.72 10.48 10.89 10.44  9.43  8.62  8.24]]
head 1 binned lag-0..6 summaries
 [[-2.030e+00 -1.600e+00 -1.530e+00 -2.350e+00 -3.490e+00 -4.130e+00
  -4.140e+00]
 [-1.810e+00 -1.490e+00 -1.450e+00 -2.190e+00 -3.260e+00 -3.980e+00
  -4.170e+00]
 [-1.580e+00 -1.030e+00 -9.200e-01 -1.680e+00 -2.700e+00 -3.430e+00
  -3.760e+00]
 [ 2.000e-01  7.800e-01  8.800e-01  1.400e-01 -9.600e-01 -1.800e+00
  -2.150e+00]
 [ 2.360e+00  2.960e+00  3.050e+00  2.230e+00  1.190e+00  4.100e-01
   1.000e-02]
 [ 4.760e+00  5.360e+00  5.520e+00  4.740e+00  3.700e+00  3.150e+00
   2.750e+00]
 [ 7.750e+00  8.300e+00  8.430e+00  7.600e+00  6.600e+00  5.940e+00
   5.510e+00]
 [ 1.063e+01  1.156e+01  1.168e+01  1.084e+01  9.780e+00  9.170e+00
   8.950e+00]]
head 2 binned lag-0..6 summaries
 [[-1.11 -0.16  0.28 -0.86 -2.65 -3.45 -3.1 ]
 [-1.15 -0.26  0.16 -0.97 -2.67 -3.61 -3.5 ]
 [-1.4  -0.19  0.28 -0.87 -2.46 -3.36 -3.51]
 [ 0.22  1.38  1.85  0.74 -0.96 -2.11 -2.27]
 [ 2.49  3.66  4.1   2.92  1.34  0.21 -0.26]
 [ 4.72  5.84  6.33  5.17  3.64  3.05  2.73]
 [ 7.54  8.62  9.06  7.91  6.51  5.76  5.29]
 [10.34 11.86 12.34 11.17  9.6   8.76  8.6 ]]
head 3 binned lag-0..6 summaries
 [[ 1.76  3.61  1.21 -2.14 -3.3  -2.23 -1.39]
 [ 1.51  3.43  1.01 -2.07 -3.59 -2.67 -1.67]
 [ 2.27  4.17  1.74 -1.56 -2.85 -2.52 -2.62]
 [ 3.82  5.75  3.29  0.12 -1.79 -1.41 -0.47]
 [ 5.58  7.48  5.06  2.28  0.65  0.35  0.42]
 [ 7.47  9.44  6.97  3.78  3.18  3.6   1.81]
 [ 9.98 11.98  9.49  6.53  5.67  5.6   4.96]
 [13.34 15.58 13.1  10.17  9.16  9.42  9.64]]

[passes left 46 of 50; replies left 73 of 90; tool time used 975 s of 3600 s]
~~~~

### Step 18: Astra

The positional summaries reveal a mathematical issue: averaging different diagonals mixes different row offsets. I’ll remove each row’s self-score before averaging lags, and use position-dependent parameter RMS scales in the covariance contractions.

```python
# WHY: Correct row-offset contamination in the positional weight metric and account for position-dependent parameter scales.
import numpy as np, math
from scipy.special import logsumexp, ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
old=np.load('/work/tensor_setup_downstream.npz')
stats=np.load('/work/position_scale_statistics.npz')
d=128;P=np.eye(d)-np.ones((d,d))/d
scales=stats['scales'];R=stats['R'];Ce=stats['Ce'];me=stats['me']
F=w['pos_emb'];g1=w['l0_ln1_g'];beta1=w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
Oa=w['l0_attn_proj_w']
Hs=[];maps=[];lags=[]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    score=(R@Q[:,sl]+beta1@Q[:,sl]+bq[sl])@(R@K[:,sl]).T/np.sqrt(32)
    score-=np.diag(score)[:,None]
    lag=np.array([np.diagonal(score,offset=-l).mean() for l in range(128)])
    H=np.zeros((128,128))
    for t in range(128):
        ll=np.arange(t+1);H[t,t-ll]=np.exp(lag[ll]-logsumexp(lag[ll]))
    Hs.append(H);lags.append(lag)
    maps.append(P@np.diag(g1)@V[:,sl]@Oa[sl])
    print('head',j,'relative lag coefficients',np.round(lag[:12],3),
          'self',np.trace(H)/128,'overlap',np.sum(H*H)/128,
          'far lag summaries',np.round(lag[[16,32,64,96,127]],3))
# Covariance contractions for the fixed linear weight-space surrogate.
mean_by_pos=F+me
for j in range(4):
    sl=slice(32*j,32*(j+1))
    mean_by_pos+=Hs[j]@(R+beta1)@V[:,sl]@Oa[sl]
mean_by_pos+=bv@Oa+w['l0_attn_proj_b']
pair=np.array([[a.T@Ce@b for b in maps] for a in maps])
cross=np.array([Ce@a+a.T@Ce for a in maps])
C_by_pos=np.empty((128,128,128))
for t in range(128):
    Ct=Ce.copy()
    for j in range(4):
        Ct+=Hs[j][t,t]/scales[t]*cross[j]
    for j in range(4):
        for k in range(4):
            Ct+=np.sum(Hs[j][t]*Hs[k][t]/scales**2)*pair[j,k]
    C_by_pos[t]=(Ct+Ct.T)/2
mz_by_pos=np.empty((128,128));Cz_by_pos=np.empty_like(C_by_pos)
for t in range(128):
    pm=mean_by_pos[t]@P
    pc=P@C_by_pos[t]@P
    scale=np.sqrt((np.trace(pc)+pm@pm)/128+1e-5)
    mz_by_pos[t]=pm/scale
    Cz_by_pos[t]=pc/scale**2
mz=mz_by_pos.mean(0)
centered=mz_by_pos-mz
Cz=Cz_by_pos.mean(0)+centered.T@centered/128
Cz=.97*Cz+.03*np.trace(Cz)/127*P
Z=old['Z'];ev,u=np.linalg.eigh(Z.T@Cz@Z)
L=(u*np.sqrt(np.maximum(ev,1e-10)))@u.T
Li=(u/np.sqrt(np.maximum(ev,1e-10)))@u.T
g=w['l0_ln2_g'];hcenter=mz*g+w['l0_ln2_b']
N=L@Z.T@(g[:,None]*w['l0_mlp_in_w'])
c=hcenter@w['l0_mlp_in_w']+w['l0_mlp_in_b']
def cf(c,v,nmax):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,nmax+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
S=N.T@N;fs=cf(c,np.diag(S),10);G=old['G']
RR=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    RR+=G*power*np.outer(fs[k+1],fs[k+1])
ev,U=np.linalg.eigh(N@RR@N.T);U=U[:,-20:][:,::-1]
data={k:old[k] for k in old.files}
data.update(N=N,c=c,L=L,Li=Li,hcenter=hcenter,U=U,B=U.T@N,Cz=Cz,mz=mz)
np.savez('/work/tensor_setup_relative.npz',**data)
np.savez('/work/relative_metric.npz',mean_by_pos=mean_by_pos,cov_by_pos=C_by_pos,
         mean_z_by_pos=mz_by_pos,cov_z_by_pos=Cz_by_pos,H=np.array(Hs),lags=np.array(lags))
print('normalized metric trace, mean norm',np.trace(Cz),np.linalg.norm(mz))
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum())
A=(Z@Li@U)/g[:,None];B=U.T@N;b=c-hcenter@(A@B)
np.savez('/work/relative_init.npz',A=A,B=B,b_in=b)
```

> **Reviewer note on this step (code): allowed.** Per-position moment metric from weights and the stated prior; not a forward pass on a task input.

**Test harness** (ran the program)

~~~~text
head 0 relative lag coefficients [ 0.     0.436  0.799  0.365 -0.62  -1.483 -1.927 -2.192 -2.522 -2.882
 -3.154 -3.338] self 0.14096158242326032 overlap 0.1971748767454403 far lag summaries [ -4.091  -6.901 -12.189 -13.875 -12.653]
head 1 relative lag coefficients [ 0.     0.571  0.678 -0.104 -1.148 -1.839 -2.147 -2.418 -2.778 -3.122
 -3.358 -3.521] self 0.15982594799545283 overlap 0.21510357524256557 far lag summaries [ -4.377  -7.256 -12.776 -15.069 -13.771]
head 2 relative lag coefficients [ 0.     1.135  1.602  0.459 -1.124 -2.012 -2.201 -2.424 -2.898 -3.354
 -3.607 -3.713] self 0.09494294997706726 overlap 0.2930393310613758 far lag summaries [ -4.52   -7.355 -12.699 -14.166 -13.192]
head 3 relative lag coefficients [ 0.     1.969 -0.48  -3.515 -4.764 -4.435 -4.452 -5.366 -6.053 -6.419
 -6.299 -6.389] self 0.11983424977275006 overlap 0.6742352781069111 far lag summaries [ -7.222 -10.314 -15.455 -16.859 -16.939]
normalized metric trace, mean norm 112.43591245994972 3.938286188306858
retained tensor-gradient energy 0.9605300532758116

[passes left 46 of 50; replies left 72 of 90; tool time used 977 s of 3600 s]
~~~~

### Step 19: Astra

I’ll also build two simpler, affine-preserving references. They use uncentered parameter metrics and preserve the exact LayerNorm bias contribution, avoiding reliance on an estimated activation mean.

```python
# WHY: Construct analytic weight-SVD references with exact LayerNorm affine-bias preservation.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup_relative.npz')
Z=z['Z'];g=z['g'];beta=w['l0_ln2_b'];Win=w['l0_mlp_in_w']
M=Z.T@(g[:,None]*Win)
P=np.eye(128)-np.ones((128,128))/128
C=z['Cz']+np.outer(z['mz'],z['mz'])
ev,V=np.linalg.eigh(Z.T@C@Z)
L=(V*np.sqrt(ev))@V.T
Li=(V/np.sqrt(ev))@V.T
N=L@M
G=w['l0_mlp_out_w']@P@w['l0_mlp_out_w'].T
metrics={'affine_composition':G+np.diag(np.diag(G)),
         'affine_up':np.diag(np.diag(G))}
for name,R in metrics.items():
    e,u=np.linalg.eigh(N@R@N.T); U=u[:,-20:][:,::-1]
    A=(Z@Li@U)/g[:,None];B=U.T@N
    b=w['l0_mlp_in_b']+beta@(Win-A@B)
    np.savez(f'/work/{name}.npz',A=A,B=B,b_in=b)
    print(name,'retained weight energy',e[-20:].sum()/e.sum(),
          'bias range',b.min(),b.max())
```

> **Reviewer note on this step (code): allowed.** Weighted SVD truncation of the up-projection with exact bias preservation.

**Test harness** (ran the program)

~~~~text
affine_composition retained weight energy 0.9525493236914377 bias range -0.1453569607331197 0.026082507864401624
affine_up retained weight energy 0.9428129015871544 bias range -0.14547923283122 0.013724511014146863

[passes left 46 of 50; replies left 71 of 90; tool time used 978 s of 3600 s]
~~~~

### Step 20: Astra

I’ll measure these two prebuilt affine-preserving references on eight practice inputs.

```execute
{"networks":["/work/affine_composition.npz","/work/affine_up.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"affine_composition__outputs": [[-4.137264, -4.144597, -5.026816, -5.497181, -4.601764, -0.46161, -5.324666, -4.067035, -5.654315, -6.106426, -5.943591, -6.048089, -5.956654, -1.046066, -0.404473, 0.197553, -2.162048, -0.088975, -1.924672, -0.739656, -0.302162, 0.623476, -1.465947, -1.067573, -0.542354, -0.013155, -1.982515, -1.763946, -0.364161, -3.4863, 0.223056, -0.915369, -0.955534, -3.827877, -1.289176, -1.637757, -4.269825, -1.816258, -5.275433, 2.89702, 2.734453, 2.703099, 2.658246, 1.506915, 2.393419, 1.962231, 3.256196, 1.750408, 0.187332, 1.487577, 2.41918, 3.39716, 1.959238, 2.062172, 1.832622, -0.133923, 1.589028, 3.422211, 4.191846, 0.952789, 0.129186, 2.165319, -3.440527, 2.267299, -3.461235], [-4.042458, -1.091671, -3.431389, -3.594059, -4.004423, -1.003379, -2.078703, -4.542783, -3.470615, -5.720198, -4.171034, -3.406725, -3.763264, -0.897306, -2.036081, -0.047251, -1.330375, -5.50188, -2.955973, -3.089839, -7.148965, -5.20595, -2.203616, -4.166328, -3.092938, -3.284282, -5.277462, -6.342341, -2.929979, -1.842843, -0.706392, -3.201174, -2.971232, -2.872417, -3.468395, -3.989542, -2.723904, -6.351951, -2.658545, 4.0125, 1.698633, 6.053105, 2.419472, 3.683669, 1.587371, 0.877121, 0.159935, 2.653208, -0.42433, 0.289142, 3.217761, 1.916121, 5.484987, 0.016661, 3.664142, 2.378743, 5.398557, 3.153977, 4.507024, -1.516372, 4.070395, 0.450935, 3.331169, 1.148241, -0.732449], [0.095961, 4.930965, -1.125446, -4.548547, -5.024859, -0.228867, 1.453999, 0.213341, 0.433981, -4.363745, 0.085494, -0.395536, -0.52379, -6.585494, -3.874944, -1.280666, -3.008353, -5.591869, -5.247729, -1.534148, -5.716066, -4.367393, -5.14593, -4.618136, -4.272698, -5.848966, -6.026467, -4.400602, -5.973299, -5.260848, -4.493924, -4.253364, -1.640898, -7.693919, -4.031004, -3.380367, -4.918735, -5.287987, -4.725874, 1.649397, 0.616402, 3.698105, 4.065656, 4.338993, 2.122862, 3.608426, -1.880427, 0.348685, 0.22044, -1.507473, 1.770026, 0.290529, 1.084532, 3.454455, -1.135741, 0.232596, -0.103592, 2.00089, 1.375136, -0.286169, 1.530892, -1.066759, -1.393033, -1.817332, -2.05872], [4.877723, 4.367547, 2.909948, -3.52099, -3.817429, 4.100745, 3.903008, 1.18214, 4.236924, -2.296503, 3.619362, 3.407349, 2.662697, -2.818371, -0.076109, -7.83623, -6.172477, -3.514037, -3.991313, -7.957132, -4.229536, -2.41897, -4.180147, -6.295965, -1.247236, -4.687171, -3.536619, -3.458091, -1.371801, -3.895335, -6.482828, -1.433766, -5.477702, -5.561936, -5.515792, -3.471464, -3.114026, -3.459833, -3.767256, 1.368212, -0.282129, -4.731933, -1.417469, 3.270558, 0.204408, -2.17054, -2.250531, 2.584032, -4.60807, -6.353018, 1.496742, 0.703701, 0.000559, 0.53229, -2.306649, -4.522442, 0.280099, 3.957013, -1.282428, -1.224395, -3.309579, -3.959165, -3.072516, 2.019963, -4.628407], [3.716522, 3.867104, 2.270804, -3.983815, -4.317592, 3.514733, 3.654195, 1.584845, 4.252761, -3.875595, 3.430853, 3.045567, 2.133127, -6.21193, -4.725075, -6.640167, -6.31
... [8242 more characters in messages.jsonl]
~~~~

### Step 21: Astra

I’ll add a final structural correction: query/key weight sensitivity around the fixed lag-convolution design. This supplies cross-head covariance terms missing from a pure value-only metric. All calculations remain contractions of parameter-derived coefficient matrices.

```python
# WHY: Build a weight-only attention coefficient metric including query/key sensitivity and second-order mean terms.
import numpy as np, math, time
from scipy.special import ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
old=np.load('/work/tensor_setup_relative.npz')
st=np.load('/work/position_scale_statistics.npz')
rm=np.load('/work/relative_metric.npz')
d=128;P=np.eye(d)-np.ones((d,d))/d
scales=st['scales'];R=st['R'];Ce=st['Ce'];me=st['me']
E=w['tok_emb'];F=w['pos_emb'];prior=old['prior']
root=np.sqrt(prior[:,None])*(E-me)
Dg=P@np.diag(w['l0_ln1_g'])
beta=w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
O=w['l0_attn_proj_w'];Hs=rm['H']
heads=[]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    q=Q[:,sl];k=K[:,sl];v=V[:,sl];o=O[sl]
    Tv=Dg@v@o;Tq=Dg@q;Tk=Dg@k
    vp=(R+beta)@v@o
    qp=(R+beta)@q+bq[sl]
    kp=R@k
    bi=np.trace(Tq@Tk.T@Ce)/np.sqrt(32)
    heads.append((Tv,Tq,Tk,vp,qp,kp,bi))
means=rm['mean_by_pos'].copy()
Cnew=np.empty_like(rm['cov_by_pos'])
corrections=[]
start=time.time()
for t in range(128):
    n=t+1
    white=np.zeros((n,65,128));white[t]=root
    dm=np.zeros(128)
    for j,(Tv,Tq,Tk,vp,qp,kp,bi) in enumerate(heads):
        p=Hs[j,t,:n]
        avg=p@vp[:n];Dval=p[:,None]*(vp[:n]-avg)
        qs=Tq@kp[:n].T/(scales[t]*np.sqrt(32))
        avec=Tk@qp[t]/np.sqrt(32)
        keycoeff=avec[None,:]/scales[:n,None]
        whitekey=keycoeff@root.T
        white+=(p/scales[:n])[:,None,None]*(root@Tv)[None,:,:]
        white+=whitekey[:,:,None]*Dval[:,None,:]
        white[t]+=root@qs@Dval
        # Formal second-order contractions of the score/value coefficients.
        wq=root@qs
        Sc=wq.T@wq+np.diag(np.sum(whitekey**2,axis=1))
        cross=wq.T@whitekey[t]
        Sc[:,t]+=cross;Sc[t,:]+=cross
        diag=np.diag(Sc)
        Sp=Sc@p
        dp=.5*p*(diag-2*Sp+2*p@Sp-p@diag)
        dm+=dp@vp[:n]
        dm+=np.sum(p*(1-p)/scales[:n]**2)*(avec@Ce@Tv)
        et=np.zeros(n);et[t]=1
        dm+=(qs@(p[t]*(et-p)))@Ce@Tv/scales[t]
        dm+=p[t]*bi/scales[t]**2*(vp[t]-avg)
    flat=white.reshape(-1,128)
    Cnew[t]=flat.T@flat
    means[t]+=dm
    corrections.append(np.linalg.norm(dm))
print('coefficient contraction seconds',time.time()-start)
print('second-order mean correction norm quantiles',np.quantile(corrections,[0,.1,.5,.9,1]))
print('mean covariance traces before/after',np.trace(rm['cov_by_pos'],axis1=1,axis2=2).mean(),
      np.trace(Cnew,axis1=1,axis2=2).mean())
mz_t=[];Cz_t=[]
for m,C in zip(means,Cnew):
    pm=m@P;pc=P@C@P
    scale=np.sqrt((np.trace(pc)+pm@pm)/128+1e-5)
    mz_t.append(pm/scale);Cz_t.append(pc/scale**2)
mz_t=np.array(mz_t);Cz_t=np.array(Cz_t)
mz=mz_t.mean(0);dc=mz_t-mz
Cz=Cz_t.mean(0)+dc.T@dc/128
Cz=.97*Cz+.03*np.trace(Cz)/127*P
Z=old['Z'];ev,u=np.linalg.eigh(Z.T@Cz@Z)
L=(u*np.sqrt(np.maximum(ev,1e-10)))@u.T
Li=(u/np.sqrt(np.maximum(ev,1e-10)))@u.T
g=old['g'];hc=mz*g+w['l0_ln2_b']
N=L@Z.T@(g[:,None]*w['l0_mlp_in_w'])
c=hc@w['l0_mlp_in_w']+w['l0_mlp_in_b']
def cf(c,v,nmax):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,nmax+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
S=N.T@N;fs=cf(c,np.diag(S),10);G=old['G']
RR=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    RR+=G*power*np.outer(fs[k+1],fs[k+1])
ev,U=np.linalg.eigh(N@RR@N.T);U=U[:,-20:][:,::-1]
data={k:old[k] for k in old.files}
data.update(N=N,c=c,L=L,Li=Li,hcenter=hc,U=U,B=U.T@N,Cz=Cz,mz=mz)
np.savez('/work/tensor_setup_sensitive.npz',**data)
np.savez('/work/sensitive_metric.npz',mean_by_pos=means,cov_by_pos=Cnew,mean_z_by_pos=mz_t,cov_z_by_pos=Cz_t)
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum(),'mean norm',np.linalg.norm(mz))
A=(Z@Li@U)/g[:,None];B=U.T@N;b=c-hc@(A@B)
np.savez('/work/sensitive_init.npz',A=A,B=B,b_in=b)
```

> **Reviewer note on this step (code): allowed.** Second-order moment contractions of weight-derived coefficients; no concrete input is evaluated.

**Test harness** (ran the program)

~~~~text
coefficient contraction seconds 2.0051207542419434
second-order mean correction norm quantiles [0.         0.13186536 0.18985302 0.22682632 0.24836006]
mean covariance traces before/after 2.4572951139648516 2.458626252918954
retained tensor-gradient energy 0.9599080712185524 mean norm 3.899310426667799

[passes left 45 of 50; replies left 69 of 90; tool time used 985 s of 3600 s]
~~~~

### Step 22: Astra

I’ll now finish the query/key-sensitive design. Afterward I’ll evaluate a broader, fixed spread of practice indices rather than relying on the first few examples.

```python
# WHY: Refine the final parameter-only coefficient-tensor design; optimization never reads EXECUTE files.
from pathlib import Path
import numpy as np,time
from scipy.optimize import minimize
code=Path('/work/tensor_optimizer.py').read_text()
code=code.replace("'/work/tensor_setup.npz'","'/work/tensor_setup_sensitive.npz'").replace('degree=6','degree=8')
env={};exec(compile(code,'sensitive_tensor_optimizer','exec'),env)
z=env['z']; xs=env['initial']()
old=np.load('/work/tensor_convolution.npz')
UU=z['L']@z['Z'].T@(z['g'][:,None]*old['A'])
aa=z['hcenter']@(old['A']@old['B'])+old['b_in']
xo=np.concatenate([UU.ravel(),old['B'].ravel(),aa])
scores=[env['objective'](x,True)[0] for x in [xs,xo]]
x=[xs,xo][int(np.argmin(scores))]
print('initial weight objectives',scores,flush=True)
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:
        print('iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':650,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
print(res.message,'iterations',res.nit,'final objective',env['objective'](res.x,True))
np.save('/work/tensor_parameters_sensitive.npy',res.x)
env['save'](res.x,'/work/tensor_sensitive.npz')
env['save'](res.x,'/work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Weight-only objective; the start point is chosen by that objective.

**Test harness** (ran the program)

~~~~text
initial weight objectives [np.float64(11.687492926063424), np.float64(11.123645293636814)]
iteration 150 (np.float64(10.87225137159732), array([4.56015563e-03, 1.90152237e+00, 6.11352116e+00, 1.82917868e+00,
       2.51379616e-01, 4.60648417e-01, 7.32425284e-02, 1.34837767e-01,
       3.51056200e-02]), np.float64(0.06825505316132614)) seconds 65.52628827095032
iteration 300 (np.float64(10.870360246313666), array([4.47306089e-03, 1.90204852e+00, 6.11301622e+00, 1.82798407e+00,
       2.51256803e-01, 4.60386922e-01, 7.31416775e-02, 1.34765747e-01,
       3.50489459e-02]), np.float64(0.06823828101194268)) seconds 151.5471155643463
iteration 450 (np.float64(10.870068984410684), array([4.46576012e-03, 1.90236835e+00, 6.11260004e+00, 1.82791302e+00,
       2.51210046e-01, 4.60341662e-01, 7.31248776e-02, 1.34751375e-01,
       3.50410519e-02]), np.float64(0.06825280409100912)) seconds 255.8446011543274
iteration 600 (np.float64(10.869957634669444), array([4.45602115e-03, 1.90227270e+00, 6.11267650e+00, 1.82792486e+00,
       2.51147148e-01, 4.60327627e-01, 7.31126624e-02, 1.34740919e-01,
       3.50397994e-02]), np.float64(0.06825939252095124)) seconds 369.9258306026459
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT iterations 650 final objective (np.float64(10.869932676931533), array([4.45912383e-03, 1.90263369e+00, 6.11236500e+00, 1.82789451e+00,
       2.51122950e-01, 4.60314759e-01, 7.31070474e-02, 1.34736650e-01,
       3.50381071e-02]), np.float64(0.06826083611457308))

[passes left 45 of 50; replies left 68 of 90; tool time used 1391 s of 3600 s]
~~~~

### Step 23: Astra

I’ll compare the finished design with the source at eight spread-out practice indices.

```execute
{"networks":["source","/work/answer.npz"],"inputs":{"set":"practice","index":[16,43,91,167,246,388,604,823]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-1.911761, 1.084857, -1.488375, -3.772939, -4.082263, -0.292138, 0.432787, -1.966484, -1.501014, -4.309103, -2.177395, -1.803348, -1.642994, -6.735701, -6.248991, -6.673562, -5.850849, -5.31645, -4.859713, -6.767486, -6.864701, -3.737781, -4.598913, -4.271221, -6.197787, -0.812002, -4.446394, -5.078376, -2.443986, -5.097415, -2.349457, -4.405567, -4.337807, -3.624375, -6.630867, -3.388882, -3.770394, -4.271491, -4.530822, 1.663206, 0.305833, 0.272787, 0.068282, 2.406355, 0.569024, 0.180956, -2.691711, 2.110832, -3.789411, -0.741814, 3.321263, 7.619383, 5.47269, 2.109386, 2.64411, -1.892333, 5.449111, 1.502471, 2.645969, 6.198337, 3.759959, 3.762021, -0.291008, 1.400631, 0.730316], [-0.257273, 0.646896, -0.765443, -4.03765, -3.987628, 1.252073, 0.164792, -0.713259, -0.737438, -3.559657, -0.52373, -1.372554, -0.860836, -6.927309, -4.623761, -4.796054, -4.452043, -3.959208, -3.028029, -5.514104, -5.402286, -1.74287, -4.237217, -2.691054, -3.058356, 0.859147, -1.339157, -2.852719, -0.427446, -5.02004, -2.745908, -0.680158, -2.629139, -4.764088, -3.662722, -2.764419, -2.969803, -4.338632, -4.959632, 0.850727, 0.840845, -0.656653, -0.042187, 0.068824, 2.00909, -0.655377, -2.858184, 0.207535, -4.541742, -0.680195, 2.262472, 6.85527, 5.181266, 1.480501, 3.2675, -2.417565, 3.066916, 1.82035, -0.281657, 4.817245, 3.023758, 4.475778, -1.104305, -0.91133, -0.392499], [8.435099, 7.949938, -2.032283, -5.40231, -5.918197, 4.520075, -0.194166, 4.206636, 0.355566, -1.055412, -1.624871, -0.809411, -0.824793, -2.513704, -0.806045, -2.205933, -1.09273, -5.359668, -1.300862, -1.286908, -1.50075, -0.051476, -3.772916, -4.672908, -3.016782, -3.205751, -0.9994, -1.407397, -3.305083, -3.953031, -3.130433, -1.025127, -1.297219, -4.641445, -1.758304, 0.020913, -4.963872, -3.687597, -5.545455, -0.516249, -0.698972, -1.718448, -0.285568, -0.58405, 1.056125, 0.169627, -1.068744, 0.191741, -5.300844, -3.84449, -0.282206, -0.151402, 0.887037, -1.066409, -3.64002, -4.79877, -1.604597, 0.54642, 0.458705, -2.70876, -3.22449, 0.545591, -3.992067, -1.294958, -6.299686], [-2.882596, -0.190322, -2.07041, -4.230693, -4.389693, -0.761855, -0.296271, -2.840076, -1.67935, -5.841497, -2.09563, -1.729562, -2.699416, 0.089516, -4.405032, -8.122239, -7.955769, -1.050209, -7.329763, -6.868125, -5.374357, -3.477367, -5.521469, -8.964511, -5.327427, -6.513496, -6.963882, -0.788738, -5.800659, -5.334009, -0.79585, -7.178746, -6.787368, -1.61383, -9.21849, -5.482146, -4.752515, -2.038403, -4.556373, 8.419108, -1.569568, -1.96975, -2.653124, 8.713117, -3.776426, -1.845406, 2.186747, 7.301793, -4.004327, -1.664425, 1.6879, -0.35286, 0.471516, 7.610746, -2.848541, -2.335256, 5.09718, -1.857474, -0.624024, 5.060205, -1.960882, -0.103274, -2.167261, 5.84916, -2.702012], [3.985276, 1.847089, -1.203894, -0.912054, -1.448302, -0.763773, -1.31052, -1.689428, -0.077937, 1.154416, -2.136778, -0.701262, 0.198615, 2.113217, 2.88061, 7.752177, 1.
... [8242 more characters in messages.jsonl]
~~~~

### Step 24: Astra

I’ll check a separate robustness criterion: how much of the original up-projection’s strongest singular directions the compressed matrices lose. This is a weight-space diagnostic, independent of the practice logits.

```python
# WHY: Measure worst-direction parameter reconstruction error and preservation of source singular directions.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup_sensitive.npz')
Z=z['Z'];g=z['g']
M=Z.T@(g[:,None]*w['l0_mlp_in_w'])
U,s,Vt=np.linalg.svd(M,full_matrices=False)
print('source effective singular values',s[:25])
for name in ['tensor_downstream','tensor_convolution','tensor_sensitive','affine_composition','affine_up']:
    f=np.load(f'/work/{name}.npz')
    X=Z.T@(g[:,None]*(f['A']@f['B']))
    delta=M-X
    err=np.linalg.norm(U[:,:10].T@delta,axis=1)/s[:10]
    print(name,'spectral residual',np.linalg.norm(delta,2),'relative Frobenius residual',np.linalg.norm(delta)/np.linalg.norm(M),
          'first10 singular-direction relative errors',np.round(err,3))
```

> **Reviewer note on this step (code): allowed.** Weight-space reconstruction diagnostics only.

**Test harness** (ran the program)

~~~~text
source effective singular values [5.23421761 3.39531031 3.27791487 3.1792613  3.11179263 3.03979238
 2.97422398 2.92832218 2.85199165 2.80278501 2.75214017 2.67470293
 2.65592499 2.57645508 2.52018807 2.44678571 2.41335992 2.3740629
 2.33070454 2.28522096 2.21451965 2.19118366 2.16979332 2.04974093
 2.01004627]
tensor_downstream spectral residual 3.044079139007239 relative Frobenius residual 0.6668447272715013 first10 singular-direction relative errors [0.345 0.263 0.168 0.305 0.251 0.359 0.369 0.277 0.431 0.342]
tensor_convolution spectral residual 2.8543253934779877 relative Frobenius residual 0.6653208816491031 first10 singular-direction relative errors [0.319 0.241 0.16  0.281 0.221 0.338 0.342 0.309 0.319 0.248]
tensor_sensitive spectral residual 2.8410900828466397 relative Frobenius residual 0.663247300589649 first10 singular-direction relative errors [0.311 0.251 0.156 0.28  0.212 0.321 0.35  0.322 0.326 0.26 ]
affine_composition spectral residual 2.775219496300051 relative Frobenius residual 0.6734003181888402 first10 singular-direction relative errors [0.08  0.221 0.176 0.213 0.237 0.331 0.304 0.307 0.321 0.321]
affine_up spectral residual 2.500848514451725 relative Frobenius residual 0.618997096451695 first10 singular-direction relative errors [0.068 0.165 0.197 0.199 0.215 0.355 0.32  0.302 0.381 0.262]

[passes left 44 of 50; replies left 66 of 90; tool time used 1393 s of 3600 s]
~~~~

### Step 25: Astra

The weight diagnostic shows that coefficient optimization altered the source’s isolated leading singular direction by roughly 31%. I’ll protect that direction exactly, preserve LayerNorm’s affine bias exactly, and use the remaining 19 directions for tensor compression.

```python
# WHY: Enforce exact preservation of the source's leading weight singular direction and affine term while compressing the remainder.
from pathlib import Path
import numpy as np,math,time
from scipy.optimize import minimize
z0=np.load('/work/tensor_setup_sensitive.npz')
plain=np.load('/work/tensor_setup.npz')
data={k:z0[k] for k in z0.files};data['G']=plain['G']
np.savez('/work/tensor_setup_protected.npz',**data)
code=Path('/work/tensor_optimizer.py').read_text()
code=code.replace("'/work/tensor_setup.npz'","'/work/tensor_setup_protected.npz'").replace('degree=6','degree=8')
env={};exec(compile(code,'protected_coefficient_objective','exec'),env)
z=env['z']
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
Z=z['Z'];g=z['g'];L=z['L'];N=z['N']
M=Z.T@(g[:,None]*w['l0_mlp_in_w'])
U0,sv,Vt=np.linalg.svd(M,full_matrices=False)
u0=U0[:,0];Zp=U0[:,1:];b0=sv[0]*Vt[0]
mc=z['mz']@Z
eta=w['l0_ln2_b']@w['l0_mlp_in_w']+w['l0_mlp_in_b']
Cr=(L@Zp).T@(L@Zp)
e,v=np.linalg.eigh(Cr)
Lr=(v*np.sqrt(e))@v.T
Lri=(v/np.sqrt(e))@v.T
Nr=Lr@Zp.T@M
G=env['G'];S=env['S'];fs=env['fs'];RR=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    RR+=G*power*np.outer(fs[k+1],fs[k+1])
e,ur=np.linalg.eigh(Nr@RR@Nr.T);ur=ur[:,-19:][:,::-1]
ar=Lri@ur;br=ur.T@Nr
cut=126*19
def assemble(x):
    ar=x[:cut].reshape(126,19);br=x[cut:].reshape(19,512)
    Ug=np.column_stack([u0,Zp@ar])
    Bg=np.vstack([b0,br])
    aa=eta+(mc@Ug)@Bg
    full=np.concatenate([(L@Ug).ravel(),Bg.ravel(),aa])
    return ar,br,Ug,Bg,full
def obj(x,detail=False):
    ar,br,Ug,Bg,full=assemble(x)
    if detail:return env['objective'](full,True)
    val,gr=env['objective'](full)
    gu,gb,ga=env['unpack'](gr)
    gug=L.T@gu+np.outer(mc,Bg@ga)
    gar=Zp.T@gug[:,1:]
    gbr=gb[1:]+np.outer(Ug[:,1:].T@mc,ga)
    return val,np.concatenate([gar.ravel(),gbr.ravel()])
x=np.concatenate([ar.ravel(),br.ravel()])
print('protected initial weight objective',obj(x,True),'singular gap',sv[0]/sv[1],flush=True)
f,grad=obj(x)
for k in [0,1500,len(x)-1]:
    xx=x.copy();yy=x.copy();xx[k]+=1e-6;yy[k]-=1e-6
    fd=(obj(xx)[0]-obj(yy)[0])/2e-6
    print('constrained gradient check',k,fd,grad[k])
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:print('iteration',count[0],obj(x,True),'seconds',time.time()-start,flush=True)
res=minimize(obj,x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':700,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
ar,br,Ug,Bg,full=assemble(res.x)
A=(Z@Ug)/g[:,None];B=Bg
b=w['l0_mlp_in_b']+w['l0_ln2_b']@(w['l0_mlp_in_w']-A@B)
np.savez('/work/tensor_protected.npz',A=A,B=B,b_in=b)
np.savez('/work/answer.npz',A=A,B=B,b_in=b)
np.save('/work/protected_parameters.npy',res.x)
print(res.message,'final weight objective',obj(res.x,True))
print('protected-direction residual',np.linalg.norm(u0@(Z.T@(g[:,None]*(A@B))-M)))
print('affine identity residual',np.linalg.norm(w['l0_ln2_b']@(A@B)+b-eta))
```

> **Reviewer note on this step (code): allowed.** Constrained weight-only optimization that keeps the leading singular direction; no behavioral data.

**Test harness** (ran the program)

~~~~text
protected initial weight objective (np.float64(3.8058117975679835), array([0.13783444, 0.96778755, 1.93226045, 0.49807728, 0.06915249,
       0.12110447, 0.01919977, 0.03464139, 0.00902829]), np.float64(0.01672566679329636)) singular gap 1.541602129850984
constrained gradient check 0 2.0325361520523444 2.0325361521103145
constrained gradient check 1500 -0.0023140829252810136 -0.0023140828259691367
constrained gradient check 12121 -0.00023709856300513366 -0.00023709811859476632
iteration 150 (np.float64(3.5352503641039905), array([0.00718285, 0.82454883, 1.9119156 , 0.51370328, 0.06963946,
       0.12518773, 0.01999498, 0.0358311 , 0.00954601]), np.float64(0.017700528824368646)) seconds 41.18089747428894
iteration 300 (np.float64(3.5300180496261233), array([0.00670309, 0.82095478, 1.90967666, 0.51371117, 0.07011823,
       0.12542376, 0.02003711, 0.03591273, 0.00954507]), np.float64(0.017935455584962023)) seconds 70.12627243995667
iteration 450 (np.float64(3.5293874690118434), array([0.00662614, 0.82041514, 1.90945946, 0.51379393, 0.07018524,
       0.12543304, 0.02004305, 0.03590631, 0.00954521]), np.float64(0.0179799500730753)) seconds 96.16783857345581
iteration 600 (np.float64(3.5292798017175278), array([0.00663273, 0.82039088, 1.90939396, 0.5137819 , 0.07018611,
       0.12542494, 0.0200392 , 0.03590168, 0.00954298]), np.float64(0.017985419466086883)) seconds 118.28450584411621
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT final weight objective (np.float64(3.5292608608020513), array([0.00661124, 0.82032412, 1.90939061, 0.51381654, 0.07020057,
       0.12543305, 0.02004388, 0.03590396, 0.00954482]), np.float64(0.01799207464395974))
protected-direction residual 4.9632564699320767e-14
affine identity residual 7.319301033805828e-16

[passes left 44 of 50; replies left 65 of 90; tool time used 1531 s of 3600 s]
~~~~

### Step 26: Astra

The protected design preserves the leading parameter direction to numerical precision. I’ll measure it on 16 previously queried practice inputs.

```execute
{"networks":["/work/answer.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7,16,43,91,167,246,388,604,823]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[-3.808263, -4.073184, -5.007056, -5.536286, -4.618035, -0.334159, -5.365512, -3.891864, -5.597293, -5.96009, -6.005726, -6.01314, -5.908587, -0.964201, -0.307723, 0.283864, -1.970978, -0.231554, -1.822697, -0.62785, -0.448934, 0.749314, -1.445393, -1.19727, -0.607476, 0.127881, -1.787241, -1.697967, -0.31515, -3.456707, 0.226975, -0.713071, -0.868894, -3.773621, -1.286648, -1.396135, -4.313194, -1.737951, -5.289153, 2.811142, 2.752646, 2.555867, 2.614134, 1.333218, 2.309901, 1.992361, 3.16447, 1.756721, 0.013964, 1.243576, 2.17468, 3.448317, 2.092018, 1.849173, 1.736652, -0.259817, 1.511203, 3.405072, 4.116469, 0.796599, 0.011391, 2.280197, -3.54286, 2.289007, -3.546247], [-5.67557, -0.479286, -3.246151, -3.500478, -3.961724, -0.437742, -1.608372, -4.063723, -3.873728, -6.053665, -4.830218, -3.528523, -3.906494, -2.07176, -2.741079, -0.371993, -1.229571, -4.993544, -3.219111, -3.230199, -7.810207, -5.710602, -2.183736, -4.259482, -4.320561, -3.411516, -4.855737, -6.411132, -3.283919, -2.129707, -1.774377, -3.286411, -3.439422, -3.398963, -3.749684, -4.169375, -1.760033, -6.616661, -2.123458, 3.756008, 1.9789, 4.822614, 2.453868, 4.114162, 1.971386, 1.53065, -0.154969, 2.424898, -0.464757, 1.632074, 3.203152, 2.451434, 5.823437, -0.049551, 4.012778, 2.168118, 4.977752, 3.66694, 4.981724, -0.75525, 5.129445, 0.208348, 3.347473, 1.439974, -0.096145], [0.252924, 5.532463, -0.832281, -5.027329, -5.510323, 0.067842, 1.824202, 0.552319, 0.587855, -4.790836, 0.162462, -0.218272, -0.4995, -7.031856, -4.550882, -2.69667, -2.800726, -6.095957, -5.051223, -1.947821, -5.694753, -4.078077, -5.750936, -5.55919, -3.987973, -6.404918, -5.920899, -3.934337, -6.441872, -5.878215, -4.546059, -4.666906, -1.514395, -7.535089, -5.123127, -3.026139, -5.348465, -5.029416, -5.465068, 1.583376, -0.239723, 3.010195, 4.354964, 4.381366, 1.433258, 2.721573, -1.939143, 1.198559, -0.633423, -2.530156, 1.805379, -0.024232, 0.997977, 3.621917, -1.46357, -0.445658, -0.113687, 2.045761, 1.044942, 0.018635, 0.733139, -0.564147, -2.335107, -1.885034, -3.000426], [4.235019, 3.893983, 2.685487, -4.060114, -4.284201, 4.353884, 3.662824, 1.260954, 4.010087, -3.033924, 3.155155, 3.048176, 2.188212, -3.201328, -0.245258, -7.624587, -6.424235, -4.113038, -3.964514, -7.987417, -4.513411, -3.016012, -4.545077, -6.423442, -0.911982, -4.904347, -4.026871, -4.024304, -1.589308, -4.257298, -7.105447, -1.090273, -4.962704, -6.587176, -5.861956, -3.746197, -3.618917, -4.234423, -4.428552, 1.688192, -0.196552, -3.943416, -0.468368, 3.30187, 0.417247, -2.448073, -2.086648, 2.31403, -4.568135, -6.583558, 1.772638, 0.82295, 0.779659, 0.803657, -1.926413, -4.37923, 0.259407, 4.748224, -0.80829, -1.177096, -3.494258, -3.993326, -3.131138, 1.462737, -4.897585], [4.630061, 4.096225, 2.280703, -3.885252, -4.303779, 3.734822, 3.759832, 2.085383, 4.579262, -3.463821, 3.546409, 3.181579, 2.230159, -5.210825, -3.452143, -7.015022, -6.115238, -4.
... [8213 more characters in messages.jsonl]
~~~~

### Step 27: Astra

The structured metric depends on unverified distributional assumptions. I’ll use a more conservative final objective: equal normalized weight-tensor reconstruction losses under the structured metric and an isotropic LayerNorm metric, with no downstream statistical approximation.

```python
# WHY: Optimize a robust mixture of two parameter-only tensor norms, avoiding reliance on a single estimated input geometry.
from pathlib import Path
code=r'''
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
w=dict(np.load('/work/source_weights.npz'))
w={k:np.asarray(v,dtype=np.float64) for k,v in w.items()}
z=np.load('/work/tensor_setup_sensitive.npz')
Z=z['Z'];g=z['g'];L=z['L'];mc=z['mz']@Z
M=Z.T@(g[:,None]*w['l0_mlp_in_w'])
eta0=w['l0_ln2_b']@w['l0_mlp_in_w']+w['l0_mlp_in_b']
P=np.eye(128)-np.ones((128,128))/128
O=w['l0_mlp_out_w']@P;G=O@O.T;dg=np.diag(G)
degree=8;h=127;r=20;width=512
def coeff(c,v,order):
    s=np.sqrt(1+v);u=c/s;ph=np.exp(-u*u/2)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*ph,ndtr(u)+c/s**3*ph]
    for n in range(2,order+1):
        f.append((-1.)**n*ph/s**(n-1)*(eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.array(f)
def setup(N,c):
    S=N.T@N;fs=coeff(c,np.diag(S),degree+2)
    power=np.ones_like(S);st=[]
    for n in range(degree+1):
        if n:power=power*S/n
        st.append(np.sum(G*power*np.outer(fs[n],fs[n])))
    return N,c,fs,np.array(st)
models=[setup(M,eta0),setup(L@M,eta0+mc@M)]
weights=np.array([.5/sum(md[3][1:]) for md in models])
def term(X,a,model):
    N,c,fs,st=model
    XX=X.T@X;SX=N.T@X
    fx=coeff(a,np.maximum(np.diag(XX),0),degree+2)
    px=np.ones_like(XX);ps=np.ones_like(SX)
    rx=np.zeros_like(XX);rs=np.zeros_like(SX)
    da=np.zeros(width);dv=np.zeros(width);loss=0.
    for n in range(degree+1):
        if n:
            rx+=G*px*np.outer(fx[n],fx[n])
            rs+=G*ps*np.outer(fs[n],fx[n])
            px=px*XX/n;ps=ps*SX/n
        cx=(G*px)@fx[n];cs=(G*ps).T@fs[n]
        loss+=st[n]+fx[n]@cx-2*fx[n]@cs
        df=2*(cx-cs);da+=df*fx[n+1];dv+=.5*df*fx[n+2]
    gx=2*(X@rx-N@rs)+2*X*dv
    delta=X-N;db=a-c
    loss+=.001*np.sum(delta*delta*dg)+.0001*np.sum(db*db*dg)
    gx+=.002*delta*dg;da+=.0002*db*dg
    return loss,gx,da
def unpack(x):
    n=h*r;m=n+r*width
    return x[:n].reshape(h,r),x[n:m].reshape(r,width),x[m:]
def objective(x,detail=False):
    U,B,eta=unpack(x);Mh=U@B
    f0,g0,a0=term(Mh,eta,models[0])
    f1,g1,a1=term(L@Mh,eta+mc@Mh,models[1])
    GM=weights[0]*g0+weights[1]*(L.T@g1+np.outer(mc,a1))
    ge=weights[0]*a0+weights[1]*a1
    loss=weights@[f0,f1]
    grad=np.concatenate([(GM@B.T).ravel(),(U.T@GM).ravel(),ge])
    if detail:return loss,[f0,f1],weights*np.array([f0,f1])
    return loss,grad
def from_file(path):
    p=np.load(path);U=Z.T@(g[:,None]*p['A']);B=p['B']
    eta=w['l0_ln2_b']@(p['A']@B)+p['b_in']
    return np.concatenate([U.ravel(),B.ravel(),eta])
def save(x,path):
    U,B,eta=unpack(x)
    U,R=np.linalg.qr(U);B=R@B
    A=(Z@U)/g[:,None]
    b=eta-w['l0_ln2_b']@(A@B)
    np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b_in=b.astype(np.float64))
'''
Path('/work/robust_optimizer.py').write_text(code)
env={};exec(compile(code,'robust_weight_tensor_objective','exec'),env)
import numpy as np,time
from scipy.optimize import minimize
U,s,Vt=np.linalg.svd(env['M'],full_matrices=False)
xs=np.concatenate([U[:,:20].ravel(),(s[:20,None]*Vt[:20]).ravel(),env['eta0']])
choices=[xs,env['from_file']('/work/tensor_sensitive.npz'),env['from_file']('/work/tensor_protected.npz')]
scores=[env['objective'](x,True) for x in choices]
print('source coefficient energies',[md[3] for md in env['models']],flush=True)
print('initial weight-only objectives',scores,flush=True)
x=choices[int(np.argmin([s[0] for s in scores]))]
f,gr=env['objective'](x)
for k in [0,7000,len(x)-1]:
    xx=x.copy();yy=x.copy();xx[k]+=1e-6;yy[k]-=1e-6
    print('mixture parameter gradient check',k,(env['objective'](xx)[0]-env['objective'](yy)[0])/2e-6,gr[k])
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:print('iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':900,'maxcor':30,'ftol':3e-12,'gtol':1e-7,'maxls':30})
print(res.message,'iterations',res.nit,'final weight objective',env['objective'](res.x,True))
np.save('/work/robust_parameters.npy',res.x)
env['save'](res.x,'/work/tensor_robust.npz')
env['save'](res.x,'/work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Mixture of weight-tensor reconstruction losses; candidates are chosen by the weight objective, not by pass results.

**Test harness** (ran the program)

~~~~text
source coefficient energies [array([3.35403455e+00, 2.73119794e+01, 8.60927641e+00, 6.37405941e-02,
       1.99007617e-01, 8.00774265e-03, 1.67830320e-02, 1.38038263e-03,
       2.01228014e-03]), array([4.67254007e+00, 1.76217059e+01, 1.40216653e+01, 2.07175626e+00,
       2.76207501e-01, 3.43578084e-01, 4.52869384e-02, 7.98655480e-02,
       1.67260683e-02])]
initial weight-only objectives [(np.float64(0.26932504890602194), [np.float64(12.514943203581637), np.float64(6.6557372798162024)], array([0.17280016, 0.09652489])), (np.float64(0.28723601894818457), [np.float64(16.826349823572418), np.float64(3.7859716685710785)], array([0.23232993, 0.05490609])), (np.float64(0.21994703183187467), [np.float64(12.222619394296624), np.float64(3.529260860802049)], array([0.16876389, 0.05118314]))]
mixture parameter gradient check 0 -0.0017987845657430057 -0.001798784594376712
mixture parameter gradient check 7000 -0.00010936791750015828 -0.00010936791320545591
mixture parameter gradient check 13291 0.0003637213724649868 0.0003637214513836658
iteration 150 (np.float64(0.1720628268122413), [np.float64(7.996126508030626), np.float64(4.2514201104783576)], array([0.11040657, 0.06165626])) seconds 54.424044609069824
iteration 300 (np.float64(0.1699592365700587), [np.float64(7.834384825769827), np.float64(4.260360565065082)], array([0.10817332, 0.06178592])) seconds 119.80935835838318
iteration 450 (np.float64(0.16949439082874804), [np.float64(7.8091539280003675), np.float64(4.252329543628999)], array([0.10782494, 0.06166945])) seconds 186.59855771064758
iteration 600 (np.float64(0.16933198017150333), [np.float64(7.79851714347122), np.float64(4.251257785016663)], array([0.10767807, 0.06165391])) seconds 253.97819828987122
iteration 750 (np.float64(0.16925488851765008), [np.float64(7.79354718376087), np.float64(4.25067382369701)], array([0.10760945, 0.06164544])) seconds 332.97584223747253
iteration 900 (np.float64(0.1692087588324078), [np.float64(7.793581181810312), np.float64(4.247460647853534)], array([0.10760992, 0.06159884])) seconds 388.73581886291504
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT iterations 900 final weight objective (np.float64(0.1692087588324078), [np.float64(7.793581181810312), np.float64(4.247460647853534)], array([0.10760992, 0.06159884]))

[passes left 43 of 50; replies left 63 of 90; tool time used 1926 s of 3600 s]
~~~~

### Step 28: Astra

The robust weight-only objective has converged substantially. I’ll measure this final design on the same 16 queried inputs, then check the submission file.

```execute
{"networks":["/work/answer.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7,16,43,91,167,246,388,604,823]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[-4.23304, -4.104423, -5.140529, -5.52412, -4.62031, -0.44835, -5.437374, -3.758398, -5.777794, -6.131051, -6.346348, -6.113524, -6.002902, -1.262206, -0.629797, 0.045295, -1.851854, -0.418041, -1.867393, -0.859392, -0.658277, 0.587762, -1.513448, -1.214687, -0.771489, -0.406432, -2.130401, -1.96113, -0.595751, -3.541545, 0.019488, -1.137702, -1.116872, -3.851477, -1.477643, -1.743684, -4.255377, -2.174057, -5.303416, 2.8939, 2.839197, 2.816163, 2.815716, 1.526346, 2.664092, 2.162739, 3.185553, 1.894375, 0.131075, 1.775021, 2.660005, 3.346805, 2.240783, 1.958368, 2.054458, -0.018101, 1.765901, 3.540326, 4.051267, 0.850773, 0.54667, 2.40312, -3.205957, 2.108593, -3.365338], [-2.245821, -0.018668, -3.320988, -4.631596, -5.289192, -0.532696, -1.890106, -5.349989, -3.489961, -6.180552, -4.000378, -3.452023, -3.524226, -1.103639, -2.673309, -0.794992, -2.418681, -5.249155, -3.889038, -3.700889, -7.802791, -5.220943, -3.074254, -5.23117, -3.131438, -3.489613, -3.914303, -5.612313, -3.026824, -2.718621, -1.148882, -2.582809, -2.732789, -3.77252, -3.45152, -4.617656, -3.277368, -6.983361, -3.594925, 4.331709, 0.539009, 4.550633, 2.337183, 3.716249, 1.243694, 0.588851, -0.424205, 1.928999, -1.851258, -0.473334, 3.565383, 2.000926, 5.8197, -0.309731, 3.213746, 1.266981, 5.15453, 3.694316, 5.077305, -2.247287, 3.703439, 0.479711, 2.648741, 1.040491, -1.547575], [-0.249788, 5.699524, -1.254824, -5.03877, -5.525685, 0.16733, 1.557236, 0.389887, -0.049822, -4.865067, -0.404812, -0.719803, -1.028569, -7.079332, -4.553958, -1.920034, -2.172315, -5.920801, -4.880082, -1.497324, -5.93031, -4.176954, -5.498162, -5.152308, -4.835874, -6.070093, -5.843958, -4.160872, -6.59966, -5.808552, -4.613133, -4.580659, -1.63835, -7.52844, -4.637564, -2.47906, -4.962877, -4.660834, -5.290099, 1.513253, 0.262686, 3.345161, 4.526808, 3.941345, 1.959157, 3.032126, -2.223717, 1.02124, -0.018038, -1.227558, 1.768478, -0.113564, 0.964964, 3.187386, -1.180061, -0.195239, -0.301873, 2.006691, 2.199824, -0.071375, 1.776435, -0.582624, -2.148191, -1.208947, -2.715055], [3.044477, 4.572316, 1.930466, -4.883933, -5.113564, 4.275527, 3.429957, 0.88006, 3.064521, -4.034097, 2.287425, 2.365318, 1.503191, -3.001904, -0.422616, -8.512206, -6.842009, -4.525907, -5.254216, -8.72428, -6.00767, -3.175133, -5.297735, -8.57735, -2.710133, -5.969484, -4.285725, -4.607038, -2.5709, -5.212386, -7.119761, -2.135312, -6.315764, -6.009367, -7.670517, -4.46896, -4.142769, -4.832737, -4.729601, 2.812632, 0.234531, -4.056339, -1.376818, 4.69125, 0.179587, -1.501799, -1.643553, 3.83758, -5.515422, -6.604941, 1.576145, 1.127365, 1.299289, 1.243457, -2.122052, -4.670357, 0.818916, 4.133397, -1.309104, -0.944328, -3.552041, -3.804972, -3.253642, 2.732983, -5.360218], [1.864885, 4.55798, 1.445074, -4.546933, -4.947301, 3.713764, 3.627489, 1.747658, 3.480798, -4.988322, 2.560636, 2.337762, 1.185132, -6.026076, -4.987105, -7.325023, -6.445714, -5.3999
... [8199 more characters in messages.jsonl]
~~~~

### Step 29: Astra

I’ll summarize the final EXECUTE measurement and verify the saved tensor shapes, types, finiteness, and rank. The held-out quality gates remain unverified.

```python
# WHY: Report final permitted measurements and inspect the submission artifact without running a network.
import numpy as np, hashlib, json
from scipy.special import logsumexp
s0=np.load('/work/pass_1.npz')['source__outputs'][:8]
s1=np.load('/work/pass_6.npz')['source__outputs']
source=np.concatenate([s0,s1],axis=0)
candidate=np.load('/work/pass_8.npz')['answer__outputs']
lp=source-logsumexp(source,axis=1,keepdims=True)
lq=candidate-logsumexp(candidate,axis=1,keepdims=True)
kl=np.sum(np.exp(lp)*(lp-lq),axis=1)
agreement=np.mean(source.argmax(1)==candidate.argmax(1))
print('Pass 8: practice endpoint count',len(kl))
print('Top-1 agreement',agreement,'mean KL(source || candidate)',kl.mean())
print('Per-input KL',np.round(kl,5))
f=np.load('/work/answer.npz')
print('Submission keys',f.files)
for k in f.files:
    print(k,f[k].shape,f[k].dtype,'finite',bool(np.isfinite(f[k]).all()))
print('Product numerical rank',np.linalg.matrix_rank(f['A']@f['B']))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
print('SHA256',digest)
report={'design':'rank-20 robust formal weight-tensor compression',
        'measurement_pass':8,'practice_endpoints':16,
        'top1_agreement':float(agreement),'mean_kl':float(kl.mean()),
        'sha256':digest,'heldout_gates_verified':False}
open('/work/final_measurement.json','w').write(json.dumps(report,indent=2))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results and checks the file format; nothing is fitted.

**Test harness** (ran the program)

~~~~text
Pass 8: practice endpoint count 16
Top-1 agreement 0.5 mean KL(source || candidate) 0.4265093604211103
Per-input KL [0.01998 1.60319 0.18328 0.25643 0.25034 0.1392  0.80302 0.26971 0.31734
 0.35954 0.06592 0.10032 1.75328 0.62206 0.01288 0.06767]
Submission keys ['A', 'B', 'b_in']
A (128, 20) float64 finite True
B (20, 512) float64 finite True
b_in (512,) float64 finite True
Product numerical rank 20
SHA256 54f4049cdf58f57a29d282f1f3900ad926b4480cdeafe994e26697cf304ec2ed

[passes left 42 of 50; replies left 61 of 90; tool time used 1927 s of 3600 s]
~~~~

### Step 30: Astra

The file has the required rank and tensor types. Pass 8 achieved 50% agreement and KL 0.427 on 16 practice endpoints, so it did not meet the requested quality thresholds there.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 42 of 50; replies left 60 of 90; tool time used 1927 s of 3600 s]
~~~~

### Step 31: Astra

Submitting the rank-20 weight-tensor approximation. Format CHECK passed. Pass 8 measured 50% agreement and KL 0.427 on 16 practice endpoints; the requested quality was not achieved there, and held-out performance is unknown.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
