# Conversation: Shrink part of a next-character predictor, case 01

| | |
|---|---|
| Task | [Shrink part of a next-character predictor](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 1 of 50 |
| Thinking time | 20 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Built a weight-only input-covariance model for the block-0 MLP input: token-embedding covariance under an English character-frequency prior taken from general knowledge, positional-embedding covariance, and attention mixing modelled as causal kernels computed from Q·K contractions of the positional weights. This was passed through the LN gains and RMS, and the output side was weighted by a Gram matrix from mlp_out_w, the head and the block-1 linear path, times an arcsine GELU-salience kernel. The top-20 eigenvectors of the weighted matrix L·M·R·Mᵀ·Lᵀ gave A and B, and b_in = b + mu·(M − AB) folds the removed component's mean back into the bias.

**Rule check (followed the rules):** All computations are weight-only spectral or covariance analyses, a weight-metric low-rank projection, and analysis of saved EXECUTE results. No off-harness forward pass and no fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight geometry first, then build a compression using only weight-derived quantities. I won’t compute activations outside EXECUTE or fit to its outputs.

```python
# WHY: Inspect frozen weights and singular spectra to identify a weight-only compression design.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in ['tok_emb','pos_emb','l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b',
          'l0_mlp_in_w','l0_mlp_in_b','l0_mlp_out_w','l0_mlp_out_b','head_w']:
    x=np.asarray(W[k],dtype=np.float64)
    print(k, x.shape, 'mean',x.mean(),'std',x.std(),'minmax',x.min(),x.max())
M=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
g=np.asarray(W['l0_ln2_g'],dtype=np.float64)
C=np.eye(128)-np.ones((128,128))/128
for name,x in [('raw',M),('LN-folded',C@(g[:,None]*M)),
               ('MLP linear product',(C@(g[:,None]*M))@np.asarray(W['l0_mlp_out_w']))]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,'singular values',np.round(s,4))
    print('rank20 energy',np.sum(s[:20]**2)/np.sum(s*s))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
```


I’ll inspect the weight geometry first, then build a compression using only weight-derived quantities—without computing activations outside EXECUTE or fitting to its outputs.

```python
# WHY: Inspect frozen weights and singular spectra to identify a weight-only compression design.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in ['tok_emb','pos_emb','l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b',
          'l0_mlp_in_w','l0_mlp_in_b','l0_mlp_out_w','l0_mlp_out_b','head_w']:
    x=np.asarray(W[k],dtype=np.float64)
    print(k, x.shape, 'mean',x.mean(),'std',x.std(),'minmax',x.min(),x.max())
M=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
g=np.asarray(W['l0_ln2_g'],dtype=np.float64)
C=np.eye(128)-np.ones((128,128))/128
for name,x in [('raw',M),('LN-folded',C@(g[:,None]*M)),
               ('MLP linear product',(C@(g[:,None]*M))@np.asarray(W['l0_mlp_out_w']))]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,'singular values',np.round(s,4))
    print('rank20 energy',np.sum(s[:20]**2)/np.sum(s*s))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** The block was not run, and it contains only weight SVDs and statistics.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weight geometry without evaluating the network.

```python
# WHY: Inspect frozen weights and singular spectra to identify a weight-only compression design.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in ['tok_emb','pos_emb','l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b',
          'l0_mlp_in_w','l0_mlp_in_b','l0_mlp_out_w','l0_mlp_out_b','head_w']:
    x=np.asarray(W[k],dtype=np.float64)
    print(k, x.shape, 'mean',x.mean(),'std',x.std(),'minmax',x.min(),x.max())
M=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
g=np.asarray(W['l0_ln2_g'],dtype=np.float64)
C=np.eye(128)-np.ones((128,128))/128
for name,x in [('raw',M),('LN-folded',C@(g[:,None]*M)),
               ('MLP linear product',(C@(g[:,None]*M))@np.asarray(W['l0_mlp_out_w']))]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,'singular values',np.round(s,4))
    print('rank20 energy',np.sum(s[:20]**2)/np.sum(s*s))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Only spectra of weight matrices and weight products are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['tok_emb', 'pos_emb', 'lnf_g', 'lnf_b', 'head_w', 'head_b', 'l0_ln1_g', 'l0_ln1_b', 'l0_attn_qkv_w', 'l0_attn_qkv_b', 'l0_attn_proj_w', 'l0_attn_proj_b', 'l0_ln2_g', 'l0_ln2_b', 'l0_mlp_in_w', 'l0_mlp_in_b', 'l0_mlp_out_w', 'l0_mlp_out_b', 'l1_ln1_g', 'l1_ln1_b', 'l1_attn_qkv_w', 'l1_attn_qkv_b', 'l1_attn_proj_w', 'l1_attn_proj_b', 'l1_ln2_g', 'l1_ln2_b', 'l1_mlp_in_w', 'l1_mlp_in_b', 'l1_mlp_out_w', 'l1_mlp_out_b']
tok_emb (65, 128) mean 0.00025007665314885885 std 0.07214925313930223 minmax -0.28946948051452637 0.25971725583076477
pos_emb (128, 128) mean -8.856723018391133e-05 std 0.05044205950111845 minmax -0.26984903216362 0.3491857945919037
l0_ln1_g (128,) mean 0.8921421896666288 std 0.07357697352640953 minmax 0.7263139486312866 1.1995662450790405
l0_ln1_b (128,) mean -0.0006531244275720383 std 0.03204660778625465 minmax -0.0970112681388855 0.0771721675992012
l0_ln2_g (128,) mean 1.1459124870598316 std 0.04889996287204336 minmax 1.0444432497024536 1.322145938873291
l0_ln2_b (128,) mean 0.0010525414727453608 std 0.06081213762209285 minmax -0.1506357192993164 0.12505774199962616
l0_mlp_in_w (128, 512) mean -0.00020892910307096502 std 0.05815082240366226 minmax -0.2956003248691559 0.3029673099517822
l0_mlp_in_b (512,) mean -0.04625891787031833 std 0.02044735802972841 minmax -0.12193217873573303 -0.0013933180598542094
l0_mlp_out_w (512, 128) mean -0.000111133330503152 std 0.041251483041806175 minmax -0.24283234775066376 0.21029788255691528
l0_mlp_out_b (128,) mean -0.0013520724687623442 std 0.017564598230757247 minmax -0.04177822917699814 0.040465619415044785
head_w (128, 65) mean 0.0016403269511929336 std 0.08270825998379476 minmax -0.2916717827320099 0.3719480633735657
raw singular values [4.796  3.1002 3.0006 2.9455 2.8578 2.7388 2.7363 2.6306 2.5274 2.4873
 2.4606 2.4144 2.4093 2.3179 2.2811 2.2309 2.1847 2.1351 2.1054 2.0508
 1.9885 1.9348 1.8641 1.8453 1.7939 1.7341 1.7008 1.6675 1.6269 1.5386
 1.4854 1.4716 1.4261 1.3441 1.2934 1.2828 1.2282 1.21   1.1988 1.1814
 1.1122 1.1054 1.0707 1.0331 0.9824 0.9676 0.9279 0.8761 0.8576 0.8529
 0.8405 0.8132 0.7764 0.765  0.7598 0.7451 0.734  0.7025 0.6784 0.6659
 0.6481 0.6434 0.6412 0.6248 0.6174 0.6097 0.599  0.5802 0.5736 0.5661
 0.5645 0.5415 0.5327 0.5316 0.5237 0.5133 0.5089 0.5035 0.4989 0.4888
 0.4833 0.4795 0.479  0.4701 0.4605 0.4572 0.4456 0.4393 0.4363 0.4346
 0.4303 0.4287 0.423  0.4141 0.4127 0.4066 0.4012 0.4002 0.3967 0.3936
 0.3909 0.3879 0.3821 0.3804 0.3718 0.3647 0.3611 0.3523 0.3511 0.3494
 0.3439 0.3387 0.3363 0.3329 0.3299 0.3252 0.3206 0.3178 0.3153 0.3099
 0.3072 0.2992 0.2938 0.2931 0.2912 0.2822 0.2752 0.2595]
rank20 energy 0.6504760166811647
LN-folded singular values [5.6065 3.605  3.4592 3.3949 3.2952 3.1886 3.1387 3.0396 2.9285 2.8719
 2.8428 2.7787 2.7525 2.6691 2.632  2.5783 2.5238 2.4659 2.4325 2.3661
 2.2831 2.2283 2.1404 2.1154 2.0443 1.9889 1.9473 1.9253 1.8745 1.7625
 1.7089 1.6922 1.6224 1.5448 1.4876 1.4707 1.4034 1.3968 1.3692 1.3348
 1.2795 1.2
... [2223 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The up-projection’s first 20 singular directions retain 65.0% of its squared norm; the MLP’s linear weight product retains 91.1%. I’ll inspect embedding and attention-weight geometry to identify a better weight-space metric.

```python
# WHY: Examine only weight-derived covariance matrices, spectra, and affine constants; no input or network is evaluated.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
d=128
P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']
V=w['l0_attn_qkv_w'][:,256:]
O=w['l0_attn_proj_w']
K=P@(w['l0_ln1_g'][:,None]*V)@O
c=(w['l0_ln1_b']@V+w['l0_attn_qkv_b'][256:])@O+w['l0_attn_proj_b']
for name,X in [('embedding',E-E.mean(0)),('position',T-T.mean(0)),('value-output',K),
               ('output projection',w['l0_mlp_out_w'])]:
    s=np.linalg.svd(X,compute_uv=False)
    print(name,'top 32 sv',np.round(s[:32],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s*s))
for name,x in [('token mean',E.mean(0)),('position mean',T.mean(0)),
               ('attention affine constant',c),('head bias',w['head_b'])]:
    print(name,'norm',np.linalg.norm(x),'minmax',x.min(),x.max())
print('head bias',np.round(w['head_b'],4))
S=(E-E.mean(0)).T@(E-E.mean(0))/len(E)+(T-T.mean(0)).T@(T-T.mean(0))/len(T)
m=E.mean(0)+T.mean(0)
s0=np.sqrt(np.trace(P@(S+np.outer(m,m))@P)/d+1e-5)
F=K/s0
print('embedding RMS',s0)
for rho in [0,1/128,1/32,1/8,1/2,1]:
    S1=S+rho*(F.T@S@F+S@F+F.T@S)
    m1=m+m@F+c
    S1=P@S1@P
    rms1=np.sqrt((np.trace(S1)+np.linalg.norm(m1@P)**2)/d+1e-5)
    Ch=w['l0_ln2_g'][:,None]*S1*w['l0_ln2_g'][None,:]/rms1**2
    ev,U=np.linalg.eigh(Ch)
    L=(U*np.sqrt(np.maximum(ev,0)))@U.T
    M=L@w['l0_mlp_in_w']
    sv=np.linalg.svd(M,compute_uv=False)
    print('rho',rho,'residual RMS',rms1,'mean fraction',
          np.linalg.norm(m1@P)**2/(np.trace(S1)+np.linalg.norm(m1@P)**2),
          'weighted energy20',np.sum(sv[:20]**2)/np.sum(sv**2),
          'cov energy20',np.sum(ev[-20:])/np.sum(ev))
```

> **Reviewer note on this step (code): allowed.** Covariances of embedding weights are propagated through weight maps; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
embedding top 32 sv [2.0507 1.7481 1.601  1.4934 1.4722 1.3943 1.3754 1.2377 1.2185 1.1782
 1.157  1.1282 1.1137 1.0897 1.0356 0.9999 0.9887 0.938  0.9209 0.8651
 0.8457 0.8352 0.7995 0.7468 0.7198 0.7011 0.675  0.6621 0.6292 0.6093
 0.5854 0.5594] energy20 0.7833675283602476
position top 32 sv [3.4319 2.2545 1.8575 1.7938 1.6123 1.501  1.433  1.3081 1.2031 1.0046
 0.737  0.6929 0.6297 0.5966 0.543  0.495  0.4659 0.4472 0.4197 0.404
 0.3893 0.3795 0.3722 0.3614 0.3493 0.3472 0.3334 0.3217 0.3164 0.3008
 0.2918 0.283 ] energy20 0.9253019254746037
value-output top 32 sv [0.4656 0.4186 0.4062 0.3973 0.3735 0.3704 0.3634 0.3367 0.3285 0.3
 0.2943 0.2814 0.265  0.2536 0.2265 0.2142 0.2085 0.1892 0.1833 0.1748
 0.161  0.1554 0.138  0.1296 0.1263 0.1208 0.1144 0.1043 0.1027 0.0906
 0.087  0.0795] energy20 0.8919726635202281
output projection top 32 sv [3.1207 2.4654 2.42   2.3456 2.2718 2.2085 2.0896 2.0718 2.037  2.0249
 1.9382 1.9041 1.8508 1.833  1.7562 1.7283 1.659  1.5926 1.555  1.4456
 1.4211 1.3556 1.2988 1.2471 1.2263 1.1415 1.0616 0.9872 0.9342 0.926
 0.8888 0.7689] energy20 0.7546207694089803
token mean norm 0.13292205276055982 minmax -0.026479791226581884 0.034587062981266244
position mean norm 0.08713376183510982 minmax -0.02922534416848066 0.023386600543744862
attention affine constant norm 0.35058690295205397 minmax -0.08008442825185559 0.07403739855381675
head bias norm 0.45337769706921016 minmax -0.12091384828090668 0.0702008605003357
head bias [ 0.0053  0.0609 -0.0634 -0.1209 -0.1078 -0.003  -0.0183 -0.0756 -0.0618
 -0.108   0.0548 -0.0752 -0.0669 -0.0271 -0.0354 -0.0459 -0.0397  0.0077
 -0.0334 -0.0457 -0.0423  0.0066 -0.087  -0.0699 -0.0024 -0.0389 -0.0178
 -0.0367 -0.0526 -0.1022 -0.0168 -0.0314 -0.0086 -0.0415 -0.0818 -0.055
 -0.0924 -0.0606 -0.089   0.0458 -0.0306 -0.0099  0.0152  0.056  -0.009
 -0.0104  0.0024  0.0552 -0.0796 -0.0374  0.0643 -0.0016  0.0463  0.0446
 -0.0387 -0.0774  0.0531  0.0702  0.0612  0.0309 -0.0666  0.0014 -0.0923
  0.0244 -0.0716]
embedding RMS 0.08848031672711702
rho 0 residual RMS 0.10581507572797666 mean fraction 0.3254352683896758 weighted energy20 0.8927579434840088 cov energy20 0.6719776009163458
rho 0.0078125 residual RMS 0.10751015554125015 mean fraction 0.3152452747151916 weighted energy20 0.8789510526801638 cov energy20 0.6538759716324182
rho 0.03125 residual RMS 0.11244217813642216 mean fraction 0.28817533099480236 weighted energy20 0.8609156084807876 cov energy20 0.6282691998347822
rho 0.125 residual RMS 0.13031685594081555 mean fraction 0.2144995000227139 weighted energy20 0.8716346933253094 cov energy20 0.6787451740143806
rho 0.5 residual RMS 0.18530904191443223 mean fraction 0.10604859845083249 weighted energy20 0.9371145837307573 cov energy20 0.8501456452841454
rho 1 residual RMS 0.23975414861722863 mean fraction 0.06334538253924983 weighted energy20 0.9755079087032877 cov energy20 0.9252019742488617

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The weight-derived covariance substantially changes compressibility. Next I’ll examine attention heads separately; these are covariance contractions, not evaluations on strings or synthetic inputs.

```python
# WHY: Compute weight-only embedding statistics and attention bilinear contractions to inform a fixed compression metric.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']
m=E.mean(0)+T.mean(0)
S=np.cov(E,rowvar=False,bias=True)+np.cov(T,rowvar=False,bias=True)
rms=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
G=np.diag(w['l0_ln1_g'])
C=G@P@S@P@G/rms**2
mu=m@P@G/rms+w['l0_ln1_b']
print('character: embedding norm / head-column norm')
for i,ch in enumerate(vocab):
    print(repr(ch),round(np.linalg.norm(E[i]),3),
          round(np.linalg.norm(w['head_w'][:,i]),3),end='; ')
print()
V=w['l0_attn_qkv_w'][:,256:]; O=w['l0_attn_proj_w']
for j in range(4):
    Q=w['l0_attn_qkv_w'][:,32*j:32*j+32]
    K=w['l0_attn_qkv_w'][:,128+32*j:128+32*j+32]
    q=mu@Q+w['l0_attn_qkv_b'][32*j:32*j+32]
    k=mu@K+w['l0_attn_qkv_b'][128+32*j:128+32*j+32]
    CQ=Q.T@C@Q; CK=K.T@C@K
    cross=Q.T@C@K
    variance=(np.trace(CQ@CK)+q@CK@q+k@CQ@k)/32
    self_excess=np.trace(cross)/np.sqrt(32)
    Fj=P@G@V[:,32*j:32*j+32]@O[32*j:32*j+32]/rms
    print('head',j,'bilinear variance',variance,'self excess',self_excess,
          'value-map Frobenius',np.linalg.norm(Fj),
          'value covariance trace',np.trace(Fj.T@S@Fj),
          'residual cross trace',2*np.trace(S@Fj))
M=P@(w['l0_ln2_g'][:,None]*w['l0_mlp_in_w'])
D=w['l0_mlp_out_w']@P
R=D@D.T+np.diag(np.sum(D*D,axis=1))
e=np.linalg.eigvalsh(M@R@M.T)[::-1]
print('isotropic two-term metric top20 fraction',e[:20].sum()/e.sum())
```

> **Reviewer note on this step (code): allowed.** Bilinear contractions of weight-derived covariance; no activation for a specific input.

**Test harness** (ran the program)

~~~~text
character: embedding norm / head-column norm
'\n' 0.816 0.928; ' ' 0.743 0.787; '!' 0.776 0.703; '$' 0.415 0.892; '&' 0.576 0.786; "'" 0.854 0.687; ',' 0.8 0.699; '-' 0.789 0.88; '.' 0.831 0.705; '3' 0.953 0.849; ':' 0.803 1.029; ';' 0.809 0.653; '?' 0.799 0.726; 'A' 0.81 1.102; 'B' 0.834 0.959; 'C' 0.829 1.133; 'D' 0.848 1.09; 'E' 0.845 1.181; 'F' 0.823 1.047; 'G' 0.833 1.062; 'H' 0.849 1.039; 'I' 0.825 1.105; 'J' 0.809 0.75; 'K' 0.823 1.108; 'L' 0.845 1.171; 'M' 0.851 1.053; 'N' 0.815 1.214; 'O' 0.828 1.152; 'P' 0.827 0.922; 'Q' 0.867 0.907; 'R' 0.815 1.159; 'S' 0.809 1.092; 'T' 0.827 1.117; 'U' 0.895 1.186; 'V' 0.866 1.118; 'W' 0.824 0.953; 'X' 0.887 0.949; 'Y' 0.849 1.119; 'Z' 0.987 1.013; 'a' 0.786 0.757; 'b' 0.819 0.774; 'c' 0.802 0.855; 'd' 0.806 0.874; 'e' 0.757 0.839; 'f' 0.798 0.839; 'g' 0.829 0.906; 'h' 0.79 0.834; 'i' 0.784 0.774; 'j' 0.858 0.878; 'k' 0.846 1.027; 'l' 0.8 0.844; 'm' 0.805 0.816; 'n' 0.737 0.805; 'o' 0.758 0.806; 'p' 0.807 0.879; 'q' 0.858 0.738; 'r' 0.773 0.854; 's' 0.751 0.769; 't' 0.778 0.805; 'u' 0.794 0.915; 'v' 0.885 0.927; 'w' 0.815 0.819; 'x' 0.838 0.889; 'y' 0.841 0.904; 'z' 0.854 0.913; 
head 0 bilinear variance 32.01956896982006 self excess 5.185795524637536 value-map Frobenius 7.811954413901524 value covariance trace 1.2138133631706807 residual cross trace 0.050351347209104745
head 1 bilinear variance 27.689391418591136 self excess 1.1188423183508864 value-map Frobenius 8.653013232896017 value covariance trace 1.4506784146031806 residual cross trace 0.0790342561721519
head 2 bilinear variance 19.57942804620619 self excess 1.3276465618431044 value-map Frobenius 6.152365004563714 value covariance trace 0.6913555688500241 residual cross trace 0.10418298392462255
head 3 bilinear variance 25.873400591400983 self excess 1.1219159227919653 value-map Frobenius 6.829447332997316 value covariance trace 0.8289633764948738 residual cross trace -0.013916193166196798
isotropic two-term metric top20 fraction 0.8113391617380886

[passes left 50 of 50; replies left 86 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare algebraic metrics before choosing the design. They will use embedding covariance, separate attention-head weight products, and downstream weight geometry—not EXECUTE scores.

```python
# WHY: Compare fixed weight-space approximation metrics, including a declared generic character-frequency prior; no examples or network evaluations are used.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']; M=w['l0_mlp_in_w']
# Generic English letter prior, not corpus measurements.
letters=np.array([8.2,1.5,2.8,4.3,12.7,2.2,2.0,6.1,7.0,.15,.77,4.0,2.4,6.7,7.5,1.9,.095,6.0,6.3,9.1,2.8,.98,2.4,.15,2.0,.074])
letters/=letters.sum()
prior=np.zeros(65)
for i,ch in enumerate(vocab):
    if ch.islower(): prior[i]=.68*letters[ord(ch)-97]
    elif ch.isupper(): prior[i]=.06*letters[ord(ch)-65]
    elif ch==' ': prior[i]=.16
    elif ch=='\n': prior[i]=.04
punct={"!":.003,"$":.00002,"&":.00008,"'":.007,",":.020,"-":.0015,".":.013,
       "3":.00002,":":.009,";":.0035,"?":.00288}
for ch,f in punct.items(): prior[vocab.index(ch)]=f
prior/=prior.sum()
prior=.9*prior+.1/65
np.save('/work/character_prior.npy',prior)
D=w['l0_mlp_out_w']@P
Gout=D@D.T
metrics={'plain':np.eye(512),'row_norm':np.diag(np.diag(Gout)),
         'linear_plus_diagonal':Gout+np.diag(np.diag(Gout))}
for pname,p in [('uniform',np.ones(65)/65),('language',prior)]:
    mt=p@E; mp=T.mean(0); m=mt+mp
    St=(E-mt).T@(p[:,None]*(E-mt))
    Sp=np.cov(T,rowvar=False,bias=True); S=St+Sp
    rms=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
    G1=np.diag(w['l0_ln1_g'])
    F=[P@G1@w['l0_attn_qkv_w'][:,256+32*j:288+32*j]@
       w['l0_attn_proj_w'][32*j:32*j+32]/rms for j in range(4)]
    Fsum=sum(F)
    aff=(w['l0_ln1_b']@w['l0_attn_qkv_w'][:,256:]+
         w['l0_attn_qkv_b'][256:])@w['l0_attn_proj_w']+w['l0_attn_proj_b']
    m1=m+m@Fsum+aff
    for rho,shared,selfwt in [(.25,0,.0),(.5,0,.125),(.5,.5,.25),(1,1,1)]:
        Sind=sum(f.T@S@f for f in F)
        Satt=(1-shared)*Sind+shared*(Fsum.T@S@Fsum)
        S1=P@(S+rho*Satt+selfwt*(S@Fsum+Fsum.T@S))@P
        # PSD check: these are deliberately fixed structural models.
        ev=np.linalg.eigvalsh(S1)
        assert ev.min()>-1e-10
        r1=np.sqrt((np.trace(S1)+np.linalg.norm(m1@P)**2)/d+1e-5)
        Ch=w['l0_ln2_g'][:,None]*S1*w['l0_ln2_g'][None,:]/r1**2
        eh,U=np.linalg.eigh(Ch)
        L=(U*np.sqrt(np.maximum(eh,0)))@U.T
        Z=L@M
        result={}
        for rname,R in metrics.items():
            eig=np.linalg.eigvalsh(Z@R@Z.T)
            result[rname]=round(eig[-20:].sum()/eig.sum(),5)
        print(pname,'rho/shared/self',rho,shared,selfwt,'RMS',round(r1,4),
              'mean_norm',round(np.linalg.norm((m1@P/r1)*w['l0_ln2_g']+w['l0_ln2_b']),3),
              'rank20 retained',result)
```

> **Reviewer note on this step (code): allowed.** Uses a world-knowledge frequency prior (permitted by the task) to weight embedding covariance; this is weight-only metric analysis.

**Test harness** (ran the program)

~~~~text
uniform rho/shared/self 0.25 0 0.0 RMS 0.1392 mean_norm 5.969 rank20 retained {'plain': np.float64(0.81241), 'row_norm': np.float64(0.82105), 'linear_plus_diagonal': np.float64(0.88705)}
uniform rho/shared/self 0.5 0 0.125 RMS 0.1666 mean_norm 5.055 rank20 retained {'plain': np.float64(0.82865), 'row_norm': np.float64(0.83534), 'linear_plus_diagonal': np.float64(0.88442)}
uniform rho/shared/self 0.5 0.5 0.25 RMS 0.1759 mean_norm 4.81 rank20 retained {'plain': np.float64(0.8715), 'row_norm': np.float64(0.87748), 'linear_plus_diagonal': np.float64(0.90785)}
uniform rho/shared/self 1 1 1 RMS 0.2398 mean_norm 3.645 rank20 retained {'plain': np.float64(0.97551), 'row_norm': np.float64(0.97672), 'linear_plus_diagonal': np.float64(0.97847)}
language rho/shared/self 0.25 0 0.0 RMS 0.1343 mean_norm 5.613 rank20 retained {'plain': np.float64(0.85341), 'row_norm': np.float64(0.8617), 'linear_plus_diagonal': np.float64(0.91836)}
language rho/shared/self 0.5 0 0.125 RMS 0.1628 mean_norm 4.74 rank20 retained {'plain': np.float64(0.86286), 'row_norm': np.float64(0.87031), 'linear_plus_diagonal': np.float64(0.9111)}
language rho/shared/self 0.5 0.5 0.25 RMS 0.1724 mean_norm 4.512 rank20 retained {'plain': np.float64(0.89561), 'row_norm': np.float64(0.90115), 'linear_plus_diagonal': np.float64(0.92638)}
language rho/shared/self 1 1 1 RMS 0.2376 mean_norm 3.448 rank20 retained {'plain': np.float64(0.98453), 'row_norm': np.float64(0.98555), 'linear_plus_diagonal': np.float64(0.98647)}

[passes left 50 of 50; replies left 85 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 6: Astra

I’ll inspect aggregate positional-weight correlations. This may distinguish shared and separate attention directions without evaluating any token sequence.

```python
# WHY: Analyze shifted positional-weight covariance and bilinear weight operators, never activations for a particular input.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
p=np.load('/work/character_prior.npy')
E=w['tok_emb']; T=w['pos_emb']; d=128
P=np.eye(d)-np.ones((d,d))/d
mt=p@E; mp=T.mean(0); m=mt+mp
St=(E-mt).T@(p[:,None]*(E-mt))
Sp=np.cov(T,rowvar=False,bias=True); S=St+Sp
r0=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
G=np.diag(w['l0_ln1_g'])
Ct=G@P@St@P@G/r0**2
Cp=G@P@Sp@P@G/r0**2
lagstats=[]
for j in range(4):
    Q=w['l0_attn_qkv_w'][:,j*32:j*32+32]
    K=w['l0_attn_qkv_w'][:,128+j*32:160+j*32]
    H=P@G@Q@K.T@G@P/(r0*r0*np.sqrt(32))
    lag=[]
    for k in range(128):
        X=T[k:]-mp; Y=T[:128-k]-mp
        Cxy=Y.T@X/len(X)
        lag.append(np.trace(H@Cxy))
    lag=np.array(lag)
    self_token=np.trace(Q.T@Ct@K)/np.sqrt(32)
    print('head',j,'token self contraction',self_token,
          'position self contraction',lag[0],
          'token bilinear variance',np.trace((Q.T@Ct@Q)@(K.T@Ct@K))/32)
    print('position lag contractions 0..31:',np.round(lag[:32],2))
    print('largest mean lags',np.argsort(lag)[-12:][::-1].tolist())
    lagstats.append(lag)
np.savez('/work/positional_weight_contractions.npz',lags=np.array(lagstats))
```

> **Reviewer note on this step (code): allowed.** Lagged covariances of positional embedding weights are contracted with QK weight products; these are aggregate statistics, not outputs for a specific input.

**Test harness** (ran the program)

~~~~text
head 0 token self contraction -0.2923641949801813 position self contraction 5.6055937582066 token bilinear variance 0.31155351176991364
position lag contractions 0..31: [ 5.61  8.3   5.68  1.68  0.8   1.65  1.78  1.39  1.01  0.75  1.02  1.55
  1.32  0.77  0.99  1.58  1.42  0.46 -0.53 -0.57  0.57  1.47  0.8  -0.33
 -0.57 -0.72 -1.24 -1.13 -0.54 -0.62 -1.   -0.86]
largest mean lags [1, 2, 0, 122, 118, 109, 108, 117, 6, 114, 3, 5]
head 1 token self contraction -0.09916582357391603 position self contraction 1.341728178994436 token bilinear variance 0.20956495420770344
position lag contractions 0..31: [ 1.34  3.35  4.81  3.55  1.4   0.56  0.66  0.68  0.52  0.26  0.05  0.23
  0.57  0.47  0.15  0.2   0.48  0.44 -0.09 -0.68 -0.77 -0.17  0.33  0.01
 -0.57 -0.82 -1.05 -1.38 -1.33 -1.07 -1.15 -1.3 ]
largest mean lags [2, 119, 3, 123, 1, 118, 110, 120, 115, 116, 111, 109]
head 2 token self contraction -0.387489618794367 position self contraction 1.6150266257416193 token bilinear variance 0.38721639086401005
position lag contractions 0..31: [ 1.62  1.62  1.92  2.15  1.91  1.4   1.02  0.87  0.8   0.73  0.6   0.47
  0.44  0.47  0.43  0.29  0.2   0.19  0.14 -0.01 -0.19 -0.27 -0.2  -0.14
 -0.22 -0.4  -0.56 -0.71 -0.82 -0.83 -0.82 -0.87]
largest mean lags [3, 2, 4, 120, 117, 116, 1, 0, 121, 119, 118, 5]
head 3 token self contraction -0.37840119433499264 position self contraction 1.503877863629226 token bilinear variance 1.0172909835804615
position lag contractions 0..31: [ 1.5   2.01  2.41  2.12  1.43  0.96  0.81  0.76  0.71  0.63  0.53  0.54
  0.63  0.62  0.49  0.39  0.39  0.35  0.18 -0.03 -0.12 -0.01  0.13  0.06
 -0.16 -0.33 -0.46 -0.59 -0.61 -0.55 -0.58 -0.64]
largest mean lags [2, 3, 1, 119, 0, 4, 120, 118, 123, 122, 116, 117]

[passes left 50 of 50; replies left 84 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 7: Astra

I’ll construct a fixed weight-space metric from shifted positional tensors and token-embedding covariance. I will not use surrogate forward passes or activation-matching optimization; those could cross the method restrictions.

```python
# WHY: Construct an algebraic covariance metric from weight statistics and positional shift operators, without evaluating a network on any input.
import numpy as np
from scipy.special import softmax
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
p=np.load('/work/character_prior.npy')
d=128; n=128
P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']
mt=p@E; mp=T.mean(0); m=mt+mp
St=(E-mt).T@(p[:,None]*(E-mt))
Sp=np.cov(T,rowvar=False,bias=True); S=St+Sp
r0=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
G1=np.diag(w['l0_ln1_g']); G2=np.diag(w['l0_ln2_g'])
L0=P@G1/r0
Ct=L0.T@St@L0; Cp=L0.T@Sp@L0
mh=m@L0+w['l0_ln1_b']
F=[]; kernels=[]; noises=[]; contractions=[]
for j in range(4):
    Q=w['l0_attn_qkv_w'][:,j*32:j*32+32]
    K=w['l0_attn_qkv_w'][:,128+j*32:160+j*32]
    q0=mh@Q+w['l0_attn_qkv_b'][j*32:j*32+32]
    k0=mh@K+w['l0_attn_qkv_b'][128+j*32:160+j*32]
    H=L0@Q@K.T@L0.T/np.sqrt(32)
    lag=[]
    for k in range(n):
        X=T[k:]-mp; Y=T[:n-k]-mp
        value=np.trace(H@(Y.T@X/len(X)))
        value+=(X.mean(0)@L0@Q@k0+q0@K.T@L0.T@Y.mean(0))/np.sqrt(32)
        if k==0: value+=np.trace(Q.T@Ct@K)/np.sqrt(32)
        lag.append(value)
    lag=np.asarray(lag)
    # A weight-derived causal shift operator, not attention for any string.
    Kshift=np.zeros((n,n))
    for t in range(n):
        Kshift[t,:t+1]=softmax(lag[t::-1])
    kernels.append(Kshift)
    F.append(L0@w['l0_attn_qkv_w'][:,256+j*32:288+j*32]@
             w['l0_attn_proj_w'][j*32:j*32+32])
    Qct=Q.T@Ct@Q; Qcp=Q.T@Cp@Q
    Kct=K.T@Ct@K; Kcp=K.T@Cp@K
    noise=(np.trace(Qct@(Kct+Kcp))+np.trace(Qcp@Kct)+q0@Kct@q0)/32
    noises.append(noise); contractions.append(lag)
    collision=np.sum(Kshift*Kshift,axis=1)
    adjusted=collision*np.exp(min(noise,20))/(1+collision*np.expm1(min(noise,20)))
    print('head',j,'shift diagonal',np.diag(Kshift).mean(),
          'collision',collision.mean(),'noise contraction',noise,
          'inflated collision',adjusted.mean(),
          'lag mass first 8',np.round([np.diag(Kshift,-k).sum()/n for k in range(8)],3))
# Statistics of transformed positional WEIGHT tensors.
TP=T+sum(k@T@f for k,f in zip(kernels,F))
mp1=TP.mean(0)
Sp1=(TP-mp1).T@(TP-mp1)/n
Ctoken=St.copy()
for j in range(4):
    sj=np.diag(kernels[j]).mean()
    Ctoken+=sj*(St@F[j]+F[j].T@St)
    for k in range(4):
        overlap=np.sum(kernels[j]*kernels[k])/n
        Ctoken+=overlap*(F[j].T@St@F[k])
Cextra=np.zeros((d,d))
for j in range(4):
    collision=np.sum(kernels[j]**2,axis=1)
    e=np.exp(min(noises[j],20))
    inflated=e*collision/(1+(e-1)*collision)
    Cextra+=(inflated-collision).mean()*(F[j].T@St@F[j])
aff=(w['l0_ln1_b']@w['l0_attn_qkv_w'][:,256:]+w['l0_attn_qkv_b'][256:])@w['l0_attn_proj_w']+w['l0_attn_proj_b']
m1=mt+mt@sum(F)+mp1+aff
M=w['l0_mlp_in_w']; D=w['l0_mlp_out_w']@P
for inflation in [0,.5,1]:
    S1=P@(Sp1+Ctoken+inflation*Cextra)@P
    r1=np.sqrt((np.trace(S1)+np.linalg.norm(m1@P)**2)/d+1e-5)
    Ch=G2@S1@G2/r1**2
    mu=m1@P@G2/r1+w['l0_ln2_b']
    ev,U=np.linalg.eigh(Ch); L=(U*np.sqrt(np.maximum(ev,0)))@U.T
    Z=L@M
    print('inflation',inflation,'RMS',r1,'cov eigen min',ev.min(),
          'pos/token traces',np.trace(Sp1),np.trace(Ctoken+inflation*Cextra))
    for name,R in [('plain',np.eye(512)),
                   ('linear-diagonal',D@D.T+np.diag(np.sum(D**2,axis=1)))]:
        e=np.linalg.eigvalsh(Z@R@Z.T)
        print(name,'retained20',e[-20:].sum()/e.sum())
    if inflation==1:
        np.savez('/work/compression_geometry.npz',cov=Ch,mean=mu,
                 positional_cov=Sp1,token_cov=Ctoken,extra_cov=Cextra,
                 residual_mean=m1,rms0=r0,rms1=r1,
                 kernels=np.array(kernels),noise=np.array(noises))
```

> **Reviewer note on this step (code): allowed.** A weight-derived surrogate kernel is applied to the positional weight table to build covariance moments; no valid input string is run and no activation of the network is computed.

**Test harness** (ran the program)

~~~~text
head 0 shift diagonal 0.052927042013086435 collision 0.7933781031566824 noise contraction 2.1461656390340385 inflated collision 0.9703760993281993 lag mass first 8 [0.053 0.88  0.059 0.001 0.    0.001 0.001 0.001]
head 1 shift diagonal 0.027077103606489763 collision 0.4121131287231859 noise contraction 3.6579185155431695 inflated collision 0.9637792000067539 lag mass first 8 [0.027 0.154 0.587 0.154 0.017 0.007 0.007 0.007]
head 2 shift diagonal 0.08734346327374648 collision 0.10600478149564815 noise contraction 2.4274958388110783 inflated collision 0.5426109595873132 lag mass first 8 [0.087 0.114 0.14  0.163 0.119 0.066 0.043 0.034]
head 3 shift diagonal 0.07514963295513112 collision 0.12394554519073489 noise contraction 10.120533462900562 inflated collision 0.9996739778894423 lag mass first 8 [0.075 0.158 0.215 0.148 0.069 0.04  0.032 0.029]
inflation 0 RMS 0.1564308421399252 cov eigen min 1.585556933258094e-16 pos/token traces 0.21210419471512437 2.591398706377711
plain retained20 0.8920304465748958
linear-diagonal retained20 0.924649540093717
inflation 0.5 RMS 0.1790642211052024 cov eigen min 4.88507985436428e-16 pos/token traces 0.21210419471512437 3.564067196952756
plain retained20 0.8786904396253429
linear-diagonal retained20 0.9102029012349865
inflation 1 RMS 0.19914161339965944 cov eigen min -7.44988436678158e-16 pos/token traces 0.21210419471512437 4.536735687527802
plain retained20 0.8759162441932687
linear-diagonal retained20 0.903711684922718

[passes left 50 of 50; replies left 83 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 8: Astra

The first concentration estimate is deliberately conservative. I’ll separate common positional variation from key-specific variation, using only covariance identities, before fixing the metric.

```python
# WHY: Refine scalar weight-metric coefficients by removing common-mode positional covariance; no network outputs or activations are computed.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
g=np.load('/work/compression_geometry.npz')
p=np.load('/work/character_prior.npy')
E=w['tok_emb']; T=w['pos_emb']; P=np.eye(128)-np.ones((128,128))/128
mt=p@E; mp=T.mean(0)
St=(E-mt).T@(p[:,None]*(E-mt)); Sp=np.cov(T,rowvar=False,bias=True)
L0=P@np.diag(w['l0_ln1_g'])/float(g['rms0'])
Ct=L0.T@St@L0; Cp=L0.T@Sp@L0
mh=(mt+mp)@L0+w['l0_ln1_b']
corrected=[]
for j,H in enumerate(g['kernels']):
    Q=w['l0_attn_qkv_w'][:,32*j:32*j+32]
    K=w['l0_attn_qkv_w'][:,128+32*j:160+32*j]
    q0=mh@Q+w['l0_attn_qkv_b'][32*j:32*j+32]
    Qct=Q.T@Ct@Q; Kct=K.T@Ct@K
    keyvar=(np.trace((Q.T@(Ct+Cp)@Q)@Kct)+q0@Kct@q0)/32
    # Average within-shift positional covariance, a statistic of positional weights.
    colmass=H.mean(0)
    meanpos=H@T
    within=T.T@(colmass[:,None]*T)-meanpos.T@meanpos/128
    queryvar=np.trace(Qct@(K.T@L0.T@within@L0@K))/32
    collision=np.sum(H*H,axis=1)
    var=keyvar+queryvar/max(1-collision.mean(),1e-9)
    corrected.append(var)
    # A bounded, fixed interpolation between diffuse and single-direction metrics.
    inflated=collision*np.exp(min(var,20))/(1+collision*np.expm1(min(var,20)))
    print(j,'key variance',keyvar,'within-position query variance',queryvar,
          'corrected variance',var,'collision estimate',inflated.mean())
np.save('/work/corrected_metric_noise.npy',np.asarray(corrected))
```

> **Reviewer note on this step (code): allowed.** Refines scalar metric coefficients from weight statistics only.

**Test harness** (ran the program)

~~~~text
0 key variance 0.4635205957229005 within-position query variance 0.008622617726885943 corrected variance 0.5052519797563387 collision estimate 0.8640761978880062
1 key variance 0.40208128634783485 within-position query variance 0.041884055136252756 corrected variance 0.473326379889873 collision estimate 0.5276301849908757
2 key variance 0.69625820495126 within-position query variance 0.07456795406523369 corrected variance 0.7796679956545989 collision estimate 0.19605888051720527
3 key variance 1.4119040842194552 within-position query variance 0.4183208635875928 corrected variance 1.8894096334363355 collision estimate 0.45886136903272423

[passes left 50 of 50; replies left 82 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 9: Astra

I’ll now fix the submission: a rank-20 weighted projection using the weight-derived covariance, downstream Gram matrices, and an angular column-similarity metric. The bias will compensate for the removed affine component. EXECUTE results will not tune this construction.

```python
# WHY: Build the submission by minimizing a fixed, entirely weight-derived quadratic matrix error; no behavioral targets or network evaluations are used.
import numpy as np
from scipy.special import ndtr
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
geom=np.load('/work/compression_geometry.npz')
noise=np.load('/work/corrected_metric_noise.npy')
p=np.load('/work/character_prior.npy')
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; mt=p@E
St=(E-mt).T@(p[:,None]*(E-mt))
L0=P@np.diag(w['l0_ln1_g'])/float(geom['rms0'])
extra=np.zeros((d,d))
for j,K in enumerate(geom['kernels']):
    F=L0@w['l0_attn_qkv_w'][:,256+32*j:288+32*j]@w['l0_attn_proj_w'][32*j:32*j+32]
    collision=np.sum(K*K,axis=1)
    inflation=np.exp(noise[j])
    adjusted=inflation*collision/(1+(inflation-1)*collision)
    extra+=(adjusted-collision).mean()*(F.T@St@F)
S=P@(geom['positional_cov']+geom['token_cov']+extra)@P
m=geom['residual_mean']@P
total=np.trace(S)+m@m
rms=np.sqrt(total/d+1e-5)
# Radial correction and a small isotropic ridge are covariance-matrix operations.
J=P-np.outer(m,m)/total
Cz=(J@S@J+np.trace(S@S)/(2*total**2)*np.outer(m,m))/rms**2
Cz=.98*Cz+.02*(np.trace(Cz)/(d-1))*P
G=np.diag(w['l0_ln2_g'])
C=G@Cz@G
mu=m@G/rms+w['l0_ln2_b']
M=w['l0_mlp_in_w']; b=w['l0_mlp_in_b']
D=w['l0_mlp_out_w']@P
# Fixed residual/direct-head/block-1-linear-path weight geometry.
H=P@(w['lnf_g'][:,None]*(w['head_w']-w['head_w'].mean(axis=1,keepdims=True)))
T1=P@(w['l1_ln2_g'][:,None]*w['l1_mlp_in_w'])@w['l1_mlp_out_w']@P
Gh=H@H.T
Gp=(T1@H)@(T1@H).T
Gout=.5*P+.25*Gh*(d-1)/np.trace(Gh)+.25*Gp*(d-1)/np.trace(Gp)
GD=D@Gout@D.T
# A PSD angular weight kernel, with salience determined by normalized affine weights.
Q=M.T@C@M
sigma=np.sqrt(np.maximum(np.diag(Q),1e-14))
corr=np.clip(Q/np.outer(sigma,sigma),-1,1)
salience=ndtr((b+mu@M)/sigma)
sd=np.sqrt(salience*(1-salience))
K=np.outer(salience,salience)+(2/np.pi)*np.arcsin(corr)*np.outer(sd,sd)
R=GD*K
R=(R+R.T)/2
ev,U=np.linalg.eigh(C)
keep=ev>ev.max()*1e-12
L=(U[:,keep]*np.sqrt(ev[keep]))@U[:,keep].T
Li=(U[:,keep]/np.sqrt(ev[keep]))@U[:,keep].T
Z=L@M
Sleft=Z@R@Z.T
vals,V=np.linalg.eigh((Sleft+Sleft.T)/2)
U20=V[:,-20:][:,::-1]
A0=Li@U20
B0=U20.T@Z
# Rebalance the factors without changing their product.
qa,ra=np.linalg.qr(A0,mode='reduced')
u,s,vt=np.linalg.svd(ra@B0,full_matrices=False)
A=(qa@u)*np.sqrt(s)
B=np.sqrt(s)[:,None]*vt
X=A@B
bnew=b+mu@(M-X)
np.savez('/work/answer.npz',A=A.astype(np.float64),B=B.astype(np.float64),b_in=bnew.astype(np.float64))
np.savez('/work/final_design_metrics.npz',C=C,mean=mu,R=R,source=M,
         eigvals=vals,output_geometry=Gout)
print('Weight-space metric retained:',vals[-20:].sum()/vals.sum())
print('Normalized preprojection energy retained:',
      1-np.trace((M-X).T@C@(M-X))/np.trace(M.T@C@M))
print('Metric covariance trace:',np.trace(C),'nominal residual RMS:',rms)
print('Normalized affine-weight quantiles:',np.quantile((b+mu@M)/sigma,[0,.1,.25,.5,.75,.9,1]))
print('Factor shapes/dtypes:',A.shape,A.dtype,B.shape,B.dtype,bnew.shape,bnew.dtype)
print('Product singular values:',s)
print('Bias range:',bnew.min(),bnew.max(),'raw relative matrix error:',np.linalg.norm(M-X)/np.linalg.norm(M))
# A raw-SVD reference is constructed independently, solely for optional diagnostics.
u0,s0,v0=np.linalg.svd(M,full_matrices=False)
np.savez('/work/raw_svd_reference.npz',A=u0[:,:20]*np.sqrt(s0[:20]),
         B=np.sqrt(s0[:20])[:,None]*v0[:20],b_in=b.copy())
```

> **Reviewer note on this step (code): allowed.** A weighted low-rank projection under a weight-derived metric, with no behavioral targets.

**Test harness** (ran the program)

~~~~text
Weight-space metric retained: 0.9275261639090785
Normalized preprojection energy retained: 0.8535549388095858
Metric covariance trace: 153.5617412177702 nominal residual RMS: 0.16923190225891271
Normalized affine-weight quantiles: [-1.57648456 -1.09497567 -0.94558977 -0.76282551 -0.56485726 -0.37554288
  0.70546315]
Factor shapes/dtypes: (128, 20) float64 (20, 512) float64 (512,) float64
Product singular values: [4.73918743 3.13363477 3.05258436 2.99300015 2.88499013 2.82453942
 2.79318611 2.67805041 2.57074615 2.50595142 2.49780157 2.41315788
 2.40446069 2.34988983 2.30857303 2.21866787 2.17555826 2.12279949
 2.00281976 1.93553724]
Bias range: -1.1831194629580217 0.9672793761320994 raw relative matrix error: 0.6522178437268666

[passes left 50 of 50; replies left 81 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 10: Astra

The file is fixed. It retains 92.75% of the chosen weight-space metric; that is not a behavioral score. I’ll now measure source agreement through EXECUTE only.

```execute
{"networks":["source","/work/answer.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-4.936801, -4.358351, -5.282612, -5.18158, -4.333198, -0.331639, -5.743141, -3.201332, -6.481225, -5.720213, -6.986511, -6.297014, -6.251166, -0.71578, -0.009357, 0.35423, -0.660609, 0.358583, -1.010522, 0.187658, -0.167308, 1.343894, -0.796164, -1.360121, 0.412188, 0.478749, -2.005347, -0.81699, -0.09812, -3.271347, 0.278829, -0.423341, -0.760391, -3.415766, -1.358611, -0.831925, -2.616254, -1.235771, -5.153, 2.59035, 3.22408, 2.549678, 2.439194, 1.644499, 2.673168, 2.099466, 3.278118, 2.015937, 0.203213, 1.578132, 2.524959, 3.479987, 1.995959, 2.380979, 2.509871, -0.090809, 1.826107, 3.216766, 3.997893, 1.14643, 0.397885, 2.490913, -3.148261, 2.477738, -2.952806], [-2.501129, -1.647119, -2.557755, -2.97269, -2.609639, -1.336463, -1.479479, -2.726403, -2.835484, -3.24647, -3.70297, -2.623135, -2.735025, -2.660881, -2.814982, -0.727719, -4.43418, -4.654522, -3.26524, -4.008391, -4.832572, -5.710782, -2.226812, -3.131739, -3.064948, -2.648635, -3.787422, -1.1735, -2.330628, -3.011021, -1.670826, -2.654493, -1.169338, -4.052534, -3.001548, -4.15017, -1.596672, -5.09612, -2.095373, 1.641495, 0.893636, 7.69406, 0.68718, 3.961227, -0.083104, 1.923068, 0.199523, 1.661924, -1.154883, 2.126729, 2.460849, 1.238846, 4.176446, 0.606237, 2.790433, 1.366017, 6.041378, 3.528457, 4.716256, -1.352438, 2.157722, 0.273817, 2.464103, -1.706771, 1.636932], [-0.142373, 5.655528, 0.580225, -4.009618, -3.6612, 1.48987, 3.058935, -1.141076, 1.029895, -3.57305, 2.839433, 0.848526, 1.211881, -2.078359, -2.416166, -5.21677, -3.820748, -4.407148, -4.443446, -4.215051, -3.387574, -2.368937, -5.061083, -6.26409, -3.79083, -7.005952, -3.771048, -1.993287, -5.140734, -5.566605, -5.975164, -3.731385, -3.276331, -2.395349, -3.897366, -2.839619, -4.282317, -4.589315, -2.660314, 1.365849, -1.072379, 3.206317, 2.042947, 4.956413, 1.827025, 0.070112, -0.541973, 0.54646, -0.801945, -1.381841, 3.031982, -1.020086, -0.955517, 0.843361, -1.927857, -0.693568, -1.055902, 1.652662, 1.5334, -2.489319, -1.786363, -1.406504, -1.930025, -0.075246, -2.749334], [4.65997, 6.002839, 3.589799, -3.836723, -3.909917, 4.205604, 5.390982, 2.074759, 4.579589, -2.963174, 3.316774, 3.987594, 3.577232, -3.966595, -2.075927, -6.351284, -5.482275, -6.341041, -4.054955, -8.3902, -4.61585, -3.660375, -5.080484, -7.283951, -2.556608, -7.432065, -3.751359, -2.315954, -5.21259, -4.353484, -8.040045, -0.926831, -5.193114, -4.357677, -7.538206, -4.930901, -3.288476, -7.018823, -4.086049, 0.682311, -0.702084, -3.819871, -0.67178, 3.021486, 1.377806, -3.230276, -1.269519, 2.650071, -4.303512, -5.083485, 2.846094, -0.92629, 0.698125, 1.446348, -1.052754, -4.584039, -0.447155, 3.464188, -0.074401, -1.127353, -2.626812, -3.039067, -3.898521, 0.810189, -4.571762], [0.901246, 4.511276, 0.924698, -5.535562, -5.23159, 2.616091, 2.854111, 1.229196, 2.543553, -5.64111, 1.700223, 1.942223, 0.679018, -3.296413, -3.482716, -6.82742, -9.185375, -3.717708, -9.482287,
... [8199 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll calculate the observed agreement and KL from Pass 1. This is validation only; I won’t fit the weights to these outputs.

```python
# WHY: Summarize EXECUTE's saved outputs without evaluating a network or modifying the submission.
import numpy as np
from scipy.special import logsumexp
z=np.load('/work/pass_1.npz')
print('Saved keys:',z.files)
s=np.asarray(z['source__outputs'],dtype=np.float64)
c=np.asarray(z['answer__outputs'],dtype=np.float64)
ls=s-logsumexp(s,axis=-1,keepdims=True)
lc=c-logsumexp(c,axis=-1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
print('Number of last-position comparisons:',len(agree))
print('Agreement:',agree.mean(),'per sample:',agree.astype(int))
print('Mean KL(source || candidate):',kl.mean(),'per sample:',kl)
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results only; the submission was not changed afterward.

**Test harness** (ran the program)

~~~~text
Saved keys: ['source__outputs', 'answer__outputs']
Number of last-position comparisons: 8
Agreement: 0.625 per sample: [1 0 0 1 0 1 1 1]
Mean KL(source || candidate): 0.3505271571501931 per sample: [0.00973318 0.71104495 0.2349956  0.06047427 0.92647254 0.11401472
 0.39134564 0.35613636]

[passes left 49 of 50; replies left 79 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 12: Astra

Pass 1 measured 62.5% agreement and KL 0.3505 on eight last positions—below the requested quality. I won’t tune against those results. The held-out gates remain unverified.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 78 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 13: Astra

Submitting the rank-20 weight-derived projection with affine bias correction. Format check passed.

Pass 1: 62.5% agreement, KL 0.3505 over eight last positions. These results do not support a passing claim; held-out performance remains unknown.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
