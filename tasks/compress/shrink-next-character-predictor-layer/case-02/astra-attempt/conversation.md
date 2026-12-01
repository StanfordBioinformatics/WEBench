# Conversation: Shrink part of a next-character predictor, case 02

| | |
|---|---|
| Task | [Shrink part of a next-character predictor](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 2 of 50 |
| Thinking time | 23 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built a weight-only weighted SVD of the LN-folded block-0 up-projection. The input-side metric came from token and position embedding covariances (with a hand-stated English letter-frequency prior), attention value/output Grams and an affine anchor direction. The output-side metric came from the down-projection composed with head and block-1 input Grams, multiplied elementwise by an analytic Hermite-series Gaussian-smoothed GELU-derivative kernel. It took the top-20 eigenvectors, refined them by alternating optimisation of that weighted matrix residual under a per-column norm constraint, re-balanced A and B by SVD, and set b_in so the pre-activation is exact at a weight-derived anchor input.

**Rule check (followed the rules):** Every computation was on weights, weight-derived statistics, or EXECUTE results, and the answer was never tuned to measured outputs. The closest case is the mean-embedding anchor in replies 5–6, which is a summary statistic, not a concrete input.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight geometry first, then construct the rank-20 replacement using weight-only calculations. I won’t fit it to inputs or model outputs.

```python
# WHY: Inspect source-weight spectra and LayerNorm parameters to design a weight-only compression.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ['tok_emb','pos_emb','l0_attn_qkv_w','l0_attn_proj_w',
          'l0_mlp_in_w','l0_mlp_out_w','l1_mlp_in_w','head_w']:
    x=np.asarray(W[k],dtype=np.float64)
    s=np.linalg.svd(x,compute_uv=False)
    print(k, 'norm',np.linalg.norm(x),'singular values',np.round(s[:30],4),
          'rank20 energy',np.sum(s[:20]**2)/np.sum(s**2))
for k in ['l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b','l0_mlp_in_b',
          'l0_mlp_out_b','l1_ln1_g','l1_ln2_g','lnf_g']:
    x=np.asarray(W[k],dtype=np.float64)
    print(k,'min/max',x.min(),x.max(),'mean/std',x.mean(),x.std(),'norm',np.linalg.norm(x))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz', **{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** This block only computes singular values and statistics of the weight tensors.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['tok_emb', 'pos_emb', 'lnf_g', 'lnf_b', 'head_w', 'head_b', 'l0_ln1_g', 'l0_ln1_b', 'l0_attn_qkv_w', 'l0_attn_qkv_b', 'l0_attn_proj_w', 'l0_attn_proj_b', 'l0_ln2_g', 'l0_ln2_b', 'l0_mlp_in_w', 'l0_mlp_in_b', 'l0_mlp_out_w', 'l0_mlp_out_b', 'l1_ln1_g', 'l1_ln1_b', 'l1_attn_qkv_w', 'l1_attn_qkv_b', 'l1_attn_proj_w', 'l1_attn_proj_b', 'l1_ln2_g', 'l1_ln2_b', 'l1_mlp_in_w', 'l1_mlp_in_b', 'l1_mlp_out_w', 'l1_mlp_out_b']
tok_emb norm 6.433864309488141 singular values [2.0378 1.7495 1.5178 1.4848 1.4048 1.3675 1.2949 1.2918 1.2259 1.1573
 1.1516 1.1213 1.0815 1.0443 1.0142 0.9892 0.9671 0.9356 0.9239 0.8354
 0.8208 0.8019 0.7725 0.751  0.7317 0.707  0.6785 0.6592 0.6419 0.6194] rank20 energy 0.7722269526776352
pos_emb norm 6.461274433531634 singular values [3.3864 2.2197 1.8254 1.7368 1.632  1.519  1.4147 1.2274 1.1349 0.9762
 0.9292 0.8626 0.7767 0.7411 0.6504 0.6381 0.5584 0.5312 0.5204 0.503
 0.4891 0.4647 0.4252 0.4148 0.3978 0.3745 0.3672 0.3592 0.3316 0.3217] rank20 energy 0.9143253911680104
l0_attn_qkv_w norm 13.072723691719737 singular values [4.6382 3.4868 3.1984 2.9444 2.8745 2.7712 2.5911 2.3583 2.1078 2.1018
 1.9646 1.824  1.7742 1.7206 1.7009 1.6884 1.6015 1.5669 1.4935 1.4531
 1.4455 1.4247 1.4047 1.3542 1.3014 1.2845 1.267  1.2325 1.2293 1.2246] rank20 energy 0.6907634197849238
l0_attn_proj_w norm 3.279380031961374 singular values [0.738  0.6987 0.6808 0.6514 0.6441 0.6278 0.6099 0.5949 0.5908 0.5769
 0.564  0.558  0.542  0.5346 0.5213 0.5082 0.497  0.4884 0.4779 0.475
 0.4537 0.4459 0.4358 0.43   0.4113 0.3979 0.3865 0.3748 0.3685 0.3538] rank20 energy 0.633800226808388
l0_mlp_in_w norm 14.715120349587234 singular values [4.7126 3.0455 2.8946 2.885  2.8367 2.7072 2.5711 2.5479 2.5234 2.4782
 2.4083 2.3556 2.341  2.2663 2.2562 2.2208 2.1582 2.1209 2.1182 2.0377
 1.9583 1.9039 1.8704 1.8607 1.7748 1.7293 1.7212 1.6764 1.5884 1.5533] rank20 energy 0.6417219522482568
l0_mlp_out_w norm 10.4981379189932 singular values [2.9057 2.4173 2.3276 2.3064 2.2482 2.1771 2.1542 2.0996 2.0434 2.0118
 1.9202 1.9069 1.8549 1.8272 1.7922 1.6992 1.6665 1.6293 1.5371 1.4268
 1.4083 1.3693 1.3428 1.2526 1.1832 1.1416 1.1031 1.069  0.997  0.9445] rank20 energy 0.74513496109708
l1_mlp_in_w norm 11.115026531804492 singular values [4.2196 2.5107 2.3756 2.2169 2.2043 2.1845 2.0965 2.0894 1.9891 1.9526
 1.8997 1.8453 1.7987 1.6943 1.6299 1.5882 1.5385 1.4575 1.4002 1.3724
 1.286  1.2371 1.1897 1.1274 1.0715 1.0435 1.012  1.0014 0.9725 0.9317] rank20 energy 0.7079442719837226
head_w norm 7.527644253905492 singular values [3.8404 2.316  1.9372 1.7161 1.5384 1.419  1.375  1.3451 1.3007 1.2588
 1.2456 1.2176 1.1561 1.1002 1.0637 0.9998 0.9893 0.8913 0.8716 0.8455
 0.8085 0.7687 0.73   0.6879 0.656  0.6227 0.6132 0.5864 0.5655 0.5467] rank20 energy 0.8669505750066709
l0_ln1_g min/max 0.7476298809051514 1.4245103597640991 mean/std 0.9052511863410473 0.07956917838899309 norm 10.281235502542277
l0_ln1_b min/max -0.09892448037862778 0.07988343387842178 mean/
... [1059 more characters in messages.jsonl]
~~~~

### Step 2: Astra

LayerNorm gives an exact constant-direction redundancy that I can remove before compression. I’ll also inspect embedding and downstream weight geometry to define a weighted low-rank objective.

```python
# WHY: Compare weight-derived metrics and exact LayerNorm centering; no inputs or activations are computed.
import numpy as np
w=np.load('/work/source_weights.npz')
d=128
P=np.eye(d)-np.ones((d,d))/d
g=w['l0_ln2_g']; beta=w['l0_ln2_b']
T=P@(g[:,None]*w['l0_mlp_in_w'])
O=w['l0_mlp_out_w']
E=w['tok_emb']; F=w['pos_emb']
C_e=(E-E.mean(0)).T@(E-E.mean(0))/len(E)
C_p=(F-F.mean(0)).T@(F-F.mean(0))/len(F)
for name,M in [('LN-centered up',T),('linear MLP product',T@O),
               ('token centered',E-E.mean(0)),('position centered',F-F.mean(0))]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,'rank20 energy',np.sum(s[:20]**2)/np.sum(s**2),
          'singulars',np.round(s[:25],4))
print('embedding means/norms',np.linalg.norm(E.mean(0)),np.linalg.norm(F.mean(0)),
      'covariance traces',np.trace(C_e),np.trace(C_p))
print('LN bias effective up shift summary',
      (beta@w['l0_mlp_in_w']+w['l0_mlp_in_b']).min(),
      (beta@w['l0_mlp_in_w']+w['l0_mlp_in_b']).max())
print('output row norm percentiles',np.percentile(np.linalg.norm(O,axis=1),[0,10,25,50,75,90,100]))
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
print('head biases',[(ch,round(float(b),3)) for ch,b in zip(vocab,w['head_b'])])
for name,C in [('tokens',C_e),('positions',C_p),('sum',C_e+C_p)]:
    vals=np.linalg.eigvalsh(P@C@P)[::-1]
    print(name,'cov eig',np.round(vals[:25],5),'rank20 trace',sum(vals[:20])/sum(vals))
```

> **Reviewer note on this step (code): allowed.** It computes the LN-centered weight product and Gram matrices of embedding tables, with no forward pass on any input.

**Test harness** (ran the program)

~~~~text
LN-centered up rank20 energy 0.6471913347420543 singulars [5.4519 3.4842 3.3292 3.2932 3.2699 3.1255 2.9696 2.9349 2.9139 2.8487
 2.7838 2.7077 2.6828 2.6011 2.5802 2.5597 2.4664 2.4319 2.3995 2.3274
 2.2237 2.1807 2.1235 2.1074 2.0164]
linear MLP product rank20 energy 0.9074816057637641 singulars [5.1574 4.5466 3.9948 3.2553 3.1745 3.0702 2.9104 2.8968 2.6329 2.5709
 2.4667 2.3144 2.0981 2.0659 2.0039 1.8232 1.7459 1.6588 1.4351 1.3736
 1.2833 1.2774 1.2168 1.1388 1.073 ]
token centered rank20 energy 0.77218937792929 singulars [2.0165 1.5965 1.5161 1.4513 1.4026 1.3581 1.2943 1.2737 1.2237 1.1519
 1.1445 1.11   1.075  1.0394 1.0132 0.9796 0.9671 0.9247 0.9172 0.8347
 0.82   0.8013 0.7707 0.75   0.7269]
position centered rank20 energy 0.9168878138991238 singulars [3.3595 2.1748 1.8175 1.7313 1.6256 1.4645 1.3997 1.2251 1.1341 0.9572
 0.9005 0.8585 0.7425 0.7156 0.6464 0.5609 0.5351 0.5205 0.5033 0.4943
 0.4647 0.4258 0.4154 0.4052 0.3749]
embedding means/norms 0.13525417782013954 0.09738042993812844 covariance traces 0.6185464605038188 0.31667382768857755
LN bias effective up shift summary -0.4047970561857961 0.11360164053527434
output row norm percentiles [0.21672797 0.31660901 0.3770444  0.45760503 0.52087891 0.58373145
 0.75092092]
head biases [('\n', 0.007), (' ', 0.066), ('!', -0.061), ('$', -0.113), ('&', -0.115), ("'", 0.018), (',', -0.011), ('-', -0.085), ('.', -0.057), ('3', -0.106), (':', 0.072), (';', -0.071), ('?', -0.068), ('A', -0.014), ('B', -0.029), ('C', -0.029), ('D', -0.045), ('E', -0.005), ('F', -0.053), ('G', -0.036), ('H', -0.054), ('I', 0.021), ('J', -0.09), ('K', -0.072), ('L', -0.019), ('M', -0.03), ('N', -0.006), ('O', -0.036), ('P', -0.049), ('Q', -0.103), ('R', -0.01), ('S', -0.014), ('T', -0.03), ('U', -0.044), ('V', -0.106), ('W', -0.061), ('X', -0.084), ('Y', -0.094), ('Z', -0.107), ('a', 0.049), ('b', -0.031), ('c', -0.013), ('d', 0.008), ('e', 0.048), ('f', -0.001), ('g', -0.029), ('h', 0.006), ('i', 0.06), ('j', -0.084), ('k', -0.038), ('l', 0.05), ('m', 0.004), ('n', 0.053), ('o', 0.04), ('p', -0.026), ('q', -0.079), ('r', 0.054), ('s', 0.067), ('t', 0.055), ('u', 0.038), ('v', -0.079), ('w', 0.016), ('x', -0.096), ('y', 0.021), ('z', -0.08)]
tokens cov eig [0.06255 0.03921 0.03529 0.03239 0.03026 0.02837 0.02576 0.02496 0.02303
 0.0204  0.02014 0.01896 0.01777 0.01659 0.01579 0.01476 0.01439 0.01315
 0.01294 0.01072 0.01034 0.00986 0.00913 0.00865 0.00811] rank20 trace 0.772508683703149
positions cov eig [0.08777 0.03692 0.0258  0.0234  0.02064 0.01676 0.01531 0.01172 0.01004
 0.00715 0.00631 0.00575 0.00428 0.004   0.00326 0.00245 0.00223 0.00212
 0.00197 0.0019  0.00169 0.00141 0.00134 0.00128 0.00106] rank20 trace 0.9179362442901592
sum cov eig [0.08931 0.06266 0.03986 0.0371  0.03531 0.03198 0.03039 0.02852 0.02626
 0.02562 0.02503 0.02382 0.02301 0.02073 0.02054 0.02036 0.01931 0.01791
 0.01701 0.01666 0.01617 0.01529 0.01481 0.01442 0.01342] rank20 trace 0.6547530128922961

[passes left 50 of 50; replies 
... [44 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The linear MLP product has much more rank-20 concentration than the up-projection alone. I’ll account for the frozen down-projection and use embedding and attention weight Grams to define an input-side metric.

```python
# WHY: Derive algebraic input metrics from weight Grams and inspect attention-head scales.
import numpy as np
w=np.load('/work/source_weights.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; F=w['pos_emb']
Ce=(E-E.mean(0)).T@(E-E.mean(0))/len(E)
Cp=(F-F.mean(0)).T@(F-F.mean(0))/len(F)
C0=P@(Ce+Cp)@P
g1=w['l0_ln1_g']
C1=(g1[:,None]*C0*g1[None,:])*(d/np.trace(C0))
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
Ch=np.zeros((d,d))
for j in range(4):
    sl=slice(32*j,32*(j+1))
    cq=Q[:,sl].T@C1@Q[:,sl]
    ck=K[:,sl].T@C1@K[:,sl]
    M=V[:,sl]@O[sl,:]
    c=M.T@C1@M
    Ch+=c
    print('head',j,'Q trace',np.trace(cq),'K trace',np.trace(ck),
          'score-Gram scale',np.trace(cq@ck)/32,
          'value-output Gram trace',np.trace(c))
M=V@O
Cf=M.T@C1@M
print('base trace',np.trace(C0),'head-sum trace',np.trace(Ch),'full-product trace',np.trace(Cf))
for coeff in [0,.05,.1,.25,.5,1.]:
    C=P@(C0+coeff*Ch)@P
    C*=d/np.trace(C)
    ev=np.linalg.eigvalsh(C)[::-1]
    g=w['l0_ln2_g']
    T=P@(g[:,None]*w['l0_mlp_in_w'])
    R=w['l0_mlp_out_w']@w['l0_mlp_out_w'].T
    val,U=np.linalg.eigh(C)
    H=(U*np.sqrt(np.maximum(val,0)))@U.T
    for label,D in [('up',np.eye(512)),('out',R+.8*np.diag(np.diag(R)))]:
        s=np.linalg.svd(H@T@D@T.T@H,compute_uv=False)
        print('metric',coeff,label,'top20 fraction',s[:20].sum()/s.sum())
    print('C top eigenvalues',np.round(ev[:8],3))
np.savez('/work/geometry.npz',P=P,Ce=Ce,Cp=Cp,C0=C0,C1=C1,Ch=Ch,Cf=Cf)
```

> **Reviewer note on this step (code): allowed.** It forms weight-derived metrics from weight Grams only.

**Test harness** (ran the program)

~~~~text
head 0 Q trace 42.96133325929334 K trace 92.01648344276646 score-Gram scale 16.69616030611241 value-output Gram trace 0.7035231484202031
head 1 Q trace 43.18024843691791 K trace 98.13538119423471 score-Gram scale 15.566049665154154 value-output Gram trace 1.266715787492902
head 2 Q trace 31.78895103285153 K trace 78.26460407198122 score-Gram scale 10.691086651172732 value-output Gram trace 0.9247699812279697
head 3 Q trace 59.23250807118785 K trace 88.55199126549644 score-Gram scale 14.564458291125097 value-output Gram trace 1.1543076349154546
base trace 0.9337498809564471 head-sum trace 4.0493165520565295 full-product trace 5.43089817958975
metric 0 up top20 fraction 0.8825936675359903
metric 0 out top20 fraction 0.9513737282437216
C top eigenvalues [12.243  8.589  5.464  5.085  4.84   4.384  4.165  3.91 ]
metric 0.05 up top20 fraction 0.8297284948105629
metric 0.05 out top20 fraction 0.9248186930061453
C top eigenvalues [10.35   7.498  4.752  4.566  4.264  3.981  3.613  3.59 ]
metric 0.1 up top20 fraction 0.8094781557477373
metric 0.1 out top20 fraction 0.9094048096926541
C top eigenvalues [9.108 6.865 4.501 4.364 4.341 3.848 3.801 3.501]
metric 0.25 up top20 fraction 0.799470168103074
metric 0.25 out top20 fraction 0.8865760779180416
C top eigenvalues [7.658 6.664 5.766 5.019 4.59  4.178 3.938 3.746]
metric 0.5 up top20 fraction 0.8125723589342357
metric 0.5 out top20 fraction 0.8735396380100373
C top eigenvalues [8.396 7.507 6.742 5.47  4.889 4.499 4.284 4.087]
metric 1.0 up top20 fraction 0.8377274925809326
metric 1.0 out top20 fraction 0.8699910298907703
C top eigenvalues [9.521 8.438 7.64  5.978 5.572 5.145 4.65  4.347]

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

I’ll add a fixed, generic English character prior to the embedding Gram calculation. This is a design prior—not corpus data—and I won’t compute token-specific network activations.

```python
# WHY: Form weight-table summary metrics using a stated English-character prior, without evaluating the network.
import numpy as np
w=np.load('/work/source_weights.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
freq=dict(zip("abcdefghijklmnopqrstuvwxyz",
              [8.2,1.5,2.8,4.3,12.7,2.2,2.0,6.1,7.0,.15,.77,4.0,2.4,6.7,7.5,1.9,.095,6.0,6.3,9.1,2.8,.98,2.4,.15,2.0,.074]))
p=np.zeros(65)
for i,c in enumerate(vocab):
    if c in freq: p[i]=.725*freq[c]/sum(freq.values())
    elif c.isupper(): p[i]=.045/26
    elif c==' ': p[i]=.17
    elif c=='\n': p[i]=.045
    else: p[i]=.015/11
p/=p.sum()
E=w['tok_emb']; F=w['pos_emb']
muE=p@E; muF=F.mean(0)
Ec=E-muE; Fc=F-muF
Ce=Ec.T@(p[:,None]*Ec)
Cp=Fc.T@Fc/len(F)
C0=P@(Ce+Cp)@P
g1=w['l0_ln1_g']; C1=g1[:,None]*C0*g1[None,:]*d/np.trace(C0)
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
Ch=np.zeros((d,d))
for j in range(4):
    sl=slice(32*j,32*(j+1))
    cq=Q[:,sl].T@C1@Q[:,sl]; ck=K[:,sl].T@C1@K[:,sl]
    M=V[:,sl]@O[sl,:]; c=M.T@C1@M; Ch+=c
    print('head',j,'score-Gram scale',np.trace(cq@ck)/32,
          'value-output Gram trace',np.trace(c))
bias_attn=(w['l0_ln1_b']@V+w['l0_attn_qkv_b'][256:])@O+w['l0_attn_proj_b']
print('prior sum',p.sum(),'embedding cov trace',np.trace(Ce),'position trace',np.trace(Cp))
print('embedding mean norm',np.linalg.norm(muE),'position mean norm',np.linalg.norm(muF),
      'attention fixed bias norm',np.linalg.norm(bias_attn))
g=w['l0_ln2_g']; T=P@(g[:,None]*w['l0_mlp_in_w']); MO=w['l0_mlp_out_w']
R=MO@MO.T+.8*np.diag(np.sum(MO**2,axis=1))
for a in [.0,.05,.1,.25,.5,1.]:
    C=P@(C0+a*Ch)@P
    C*=d/np.trace(C)
    lam,U=np.linalg.eigh(C)
    H=(U*np.sqrt(np.maximum(lam,0)))@U.T
    s=np.linalg.svd(H@T@R@T.T@H,compute_uv=False)
    print('attention metric coefficient',a,'rank20 weighted energy',s[:20].sum()/s.sum())
np.savez('/work/prior_geometry.npz',p=p,Ce=Ce,Cp=Cp,C0=C0,C1=C1,Ch=Ch,
         muE=muE,muF=muF,bias_attn=bias_attn)
```

> **Reviewer note on this step (code): allowed.** It weights the embedding Gram by a generic English letter-frequency prior, which the task permits as world knowledge; no network is evaluated.

**Test harness** (ran the program)

~~~~text
head 0 score-Gram scale 14.611625726000463 value-output Gram trace 0.698807373609964
head 1 score-Gram scale 16.138269164914924 value-output Gram trace 0.9659268360229717
head 2 score-Gram scale 10.32050801482556 value-output Gram trace 1.2409331003856579
head 3 score-Gram scale 15.165644899073998 value-output Gram trace 1.2855998410444258
prior sum 1.0000000000000002 embedding cov trace 0.5582175598504282 position trace 0.31667382768857755
embedding mean norm 0.15363227940288213 position mean norm 0.09738042993812844 attention fixed bias norm 0.3692550959553458
attention metric coefficient 0.0 rank20 weighted energy 0.9829285992702217
attention metric coefficient 0.05 rank20 weighted energy 0.9589726332875228
attention metric coefficient 0.1 rank20 weighted energy 0.9457570801294737
attention metric coefficient 0.25 rank20 weighted energy 0.9233621003673598
attention metric coefficient 0.5 rank20 weighted energy 0.9066087501967287
attention metric coefficient 1.0 rank20 weighted energy 0.8971365339152786

[passes left 50 of 50; replies left 86 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 5: Astra

I’ll account for the fixed affine offsets as well. The next calculation uses only weight means, Grams, and products to define a bias-preservation anchor and downstream sensitivity metrics.

```python
# WHY: Compute weight-only affine anchors and downstream quadratic forms for a bias-aware factorization.
import numpy as np
w=np.load('/work/source_weights.npz')
geo=np.load('/work/prior_geometry.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
C0=geo['C0']; C1=geo['C1']
mu0=P@(geo['muE']+geo['muF'])
r0=np.sqrt((np.trace(C0)+mu0@mu0)/d)
a1=(mu0/r0)*w['l0_ln1_g']+w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
m=P@(mu0+(a1@V+w['l0_attn_qkv_b'][256:])@O+w['l0_attn_proj_b'])
Cs=[]
for j in range(4):
    sl=slice(j*32,(j+1)*32)
    print('head',j,'self-contraction',np.trace(Q[:,sl].T@C1@K[:,sl])/np.sqrt(32))
    M=V[:,sl]@O[sl,:]
    Cs.append(M.T@C1@M)
Craw=P@(C0+.25*sum(Cs))@P
r=np.sqrt((np.trace(Craw)+m@m)/d)
mu=m/r
C=Craw/(r*r)
print('affine anchor norms',np.linalg.norm(mu0),np.linalg.norm(m),np.linalg.norm(mu))
print('rms scales',r0,r,'normalized covariance trace',np.trace(C))
g=w['l0_ln2_g']; beta=w['l0_ln2_b']
h_anchor=mu*g+beta
c=h_anchor@w['l0_mlp_in_w']+w['l0_mlp_in_b']
print('effective bias percentiles',np.percentile(c,[0,10,25,50,75,90,100]))
H=w['head_w']-w['head_w'].mean(axis=1,keepdims=True)
F=P@(w['lnf_g'][:,None]*H)
Ghead=F@F.T
Ghead*=128/np.trace(Ghead)
M1=P@(w['l1_ln2_g'][:,None]*w['l1_mlp_in_w'])@w['l1_mlp_out_w']
print('block1 linear product spectrum',np.linalg.svd(M1,compute_uv=False)[:15])
print('block1 linear product symmetric trace',np.trace(M1))
print('head-gram eig',np.linalg.eigvalsh(Ghead)[-15:][::-1])
np.savez('/work/design_geometry.npz',C=C,Craw=Craw,mu=mu,h_anchor=h_anchor,
         r=r,Ghead=Ghead,M1=M1)
```

> **Reviewer note on this step (code): allowed.** It propagates a mean-embedding summary statistic through linear weight maps to form an affine anchor; this is a statistic, not a concrete input string.

**Test harness** (ran the program)

~~~~text
head 0 self-contraction 1.8612520654767204
head 1 self-contraction 1.2654805113671919
head 2 self-contraction 1.4062467564512136
head 3 self-contraction 4.18784542676854
affine anchor norms 0.2208670631803036 0.6190364986704389 4.614250714988912
rms scales 0.08488278023293688 0.13415753432286706 normalized covariance trace 106.70869033922429
effective bias percentiles [-3.00293206 -1.71945189 -1.37485049 -1.03094452 -0.66144552 -0.38289692
  0.93937993]
block1 linear product spectrum [3.86938186 2.35823901 2.03036845 1.91835198 1.75731435 1.5722293
 1.42326702 1.38627016 1.25934585 1.18034923 1.09105101 1.04629337
 0.98393498 0.89567127 0.83799932]
block1 linear product symmetric trace -1.1667100203742589
head-gram eig [26.67705006 11.85325456  9.28848917  7.67940869  5.75822722  5.01115537
  4.7829062   4.48101706  4.14263862  3.91208069  3.78291311  3.57175462
  3.26456222  2.99288758  2.72713596]

[passes left 50 of 50; replies left 85 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 6: Astra

I’ll construct a rank-20 weighted SVD using a derivative-based metric computed from weight Grams and biases. I’ll avoid nonlinear activation-matching, which could fall under the fitting prohibition.

```python
# WHY: Construct an algebraic, bias-aware weighted SVD using only source weights and weight-Gram formulas.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
w=np.load('/work/source_weights.npz')
geo=np.load('/work/design_geometry.npz')
prior=np.load('/work/prior_geometry.npz')
d=128; rnk=20; P=np.eye(d)-np.ones((d,d))/d
def sym(X): return (X+X.T)*.5
def unittrace(X):
    X=sym(P@X@P)
    return X*(127/np.trace(X))
Cbase=geo['C']
# Fixed robustness terms: isotropic protection and uncertainty along the affine-anchor direction.
C=.98*Cbase+.02*np.trace(Cbase)/127*P+.10*np.outer(geo['mu'],geo['mu'])
C=sym(P@C@P)
ev,U=np.linalg.eigh(C)
keep=ev>1e-10
root=(U[:,keep]*np.sqrt(ev[keep]))@U[:,keep].T
iroot=(U[:,keep]/np.sqrt(ev[keep]))@U[:,keep].T

g=w['l0_ln2_g']; beta=w['l0_ln2_b']
T=P@(g[:,None]*w['l0_mlp_in_w'])
Z=root@T
p=prior['p']
H=w['head_w']-(w['head_w']@p)[:,None]
H=P@(w['lnf_g'][:,None]*H)
Ghead=unittrace((H*p[None,:])@H.T)
Jq=P@(w['l1_ln1_g'][:,None]*w['l1_attn_qkv_w'])
Jm=P@(w['l1_ln2_g'][:,None]*w['l1_mlp_in_w'])
# Equal-trace contributions cover the direct readout and the remaining block's input maps.
G=(P+Ghead+unittrace(Jq@Jq.T)+unittrace(Jm@Jm.T))/4
O=w['l0_mlp_out_w']
Rout=sym(O@G@O.T)

# Analytic Gaussian smoothing of the scalar GELU derivative, expressed entirely
# through column Grams and biases. No quadrature samples or network inputs are used.
anchor=geo['h_anchor']
c=anchor@w['l0_mlp_in_w']+w['l0_mlp_in_b']
K=sym(Z.T@Z)
v=np.maximum(np.diag(K),1e-12)
sd=np.sqrt(v)
corr=np.clip(K/(sd[:,None]*sd[None,:]),-1,1)
t=np.sqrt(1+v); a=c/t
phi=np.exp(-.5*a*a)/np.sqrt(2*np.pi)
coeff=[ndtr(a)+c*phi/(t**3)]
for n in range(1,33):
    order=n+1
    derivative=((-1.)**(order-2))*phi/(t**(order-1))*(
        eval_hermitenorm(order-2,a)-eval_hermitenorm(order,a)/(t*t))
    coeff.append(derivative*(sd**n)/np.sqrt(factorial(n,exact=False)))
D=np.zeros_like(K)
power=np.ones_like(K)
for n,z in enumerate(coeff):
    if n: power=power*corr
    D+=power*np.outer(z,z)
R=sym(Rout*D)
vals,V=np.linalg.eigh(sym(Z@R@Z.T))
idx=np.argsort(vals)[::-1][:rnk]
L=V[:,idx]
An=(iroot@L)/g[:,None]
Bn=L.T@Z
Wnew=An@Bn
bnew=w['l0_mlp_in_b']+anchor@(w['l0_mlp_in_w']-Wnew)
np.savez('/work/algebraic_candidate.npz',A=An.astype(np.float64),B=Bn.astype(np.float64),
         b_in=bnew.astype(np.float64))
np.savez('/work/compression_metric.npz',C=C,root=root,iroot=iroot,T=T,Z=Z,
         G=G,R=R,Rout=Rout,D=D,anchor=anchor,c=c,v=v)
delta=Z-L@(L.T@Z)
retained=np.sum((L.T@Z)**2,axis=0)
print('rank20 sensitivity-Gram fraction',vals[idx].sum()/vals.sum())
print('relative weighted matrix residual',
      np.trace(delta@R@delta.T)/np.trace(Z@R@Z.T))
print('column variance retained percentiles',np.percentile(retained/v,[0,10,25,50,75,90,100]))
print('source bias-anchor percentiles',np.percentile(c,[0,25,50,75,100]))
print('new bias percentiles',np.percentile(bnew,[0,25,50,75,100]))
print('derivative metric diagonal percentiles',np.percentile(np.diag(D),[0,25,50,75,100]))
print('factor norms',np.linalg.norm(An),np.linalg.norm(Bn))
print('anchor equality residual',np.max(np.abs(anchor@Wnew+bnew-c)))
```

> **Reviewer note on this step (code): allowed.** It is a weighted SVD under an analytic weight-derived metric, and the bias is set from the weight-derived anchor rather than from behavior.

**Test harness** (ran the program)

~~~~text
rank20 sensitivity-Gram fraction 0.9436128311829991
relative weighted matrix residual 0.056387168817001204
column variance retained percentiles [0.48148426 0.70139318 0.76707901 0.82569154 0.87581569 0.91120276
 0.97340501]
source bias-anchor percentiles [-3.00293206 -1.37485049 -1.03094452 -0.66144552  0.93937993]
new bias percentiles [-0.44632875 -0.13229241 -0.06083655  0.00236084  0.25539706]
derivative metric diagonal percentiles [0.01866258 0.09673117 0.14134839 0.20858488 0.92447253]
factor norms 2.6413609568338035 22.717566719345438
anchor equality residual 8.881784197001252e-16

[passes left 50 of 50; replies left 84 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 7: Astra

The initial factorization retains 94.36% of the chosen sensitivity metric, but reduces many column norms. I’ll add an explicit weight-norm constraint and optimize only the weighted matrix residual.

```python
# WHY: Minimize a weight-matrix objective at rank 20 while preserving each column's metric norm.
# This optimization has no inputs, labels, network outputs, or activation targets.
import numpy as np
from scipy.linalg import svd
w=np.load('/work/source_weights.npz')
m=np.load('/work/compression_metric.npz')
Z=m['Z']; R=m['R']; v=m['v']; sd=np.sqrt(v)
g=w['l0_ln2_g']; anchor=m['anchor']
vals,V=np.linalg.eigh((Z@R@Z.T+Z@R.T@Z.T)/2)
U=V[:,np.argsort(vals)[::-1][:20]]
B=U.T@Z
B*=sd[None,:]/np.linalg.norm(B,axis=0)[None,:]
ZR=Z@R
total=np.sum(ZR*Z)
rdiag=np.diag(R)
def objective(U,B):
    D=Z-U@B
    return np.sum((D@R)*D)/total
print('normalized-column initialization objective',objective(U,B))
history=[]
for outer in range(160):
    left,_,right=svd(ZR@B.T,full_matrices=False)
    U=left@right
    S=U.T@ZR
    BR=B@R
    for sweep in range(4):
        order=range(512) if (outer+sweep)%2==0 else range(511,-1,-1)
        for j in order:
            direction=S[:,j]-BR[:,j]+B[:,j]*rdiag[j]
            norm=np.linalg.norm(direction)
            if norm<1e-18: continue
            bj=direction*(sd[j]/norm)
            delta=bj-B[:,j]
            B[:,j]=bj
            BR+=delta[:,None]*R[j:j+1,:]
    loss=objective(U,B)
    history.append(loss)
    if outer%20==0 or outer==159:
        print('iteration',outer,'relative weight objective',loss)
    if outer>20 and abs(history[-1]-history[-11])<1e-10:
        break
A=(m['iroot']@U)/g[:,None]
b=w['l0_mlp_in_b']+anchor@(w['l0_mlp_in_w']-A@B)
np.savez('/work/norm_preserving_candidate.npz',A=A.astype(np.float64),
         B=B.astype(np.float64),b_in=b.astype(np.float64))
np.savez('/work/norm_optimization.npz',U=U,B=B,history=history)
print('metric column norm relative error',np.max(np.abs(np.sum(B*B,axis=0)/v-1)))
print('rank',np.linalg.matrix_rank(A@B))
print('bias percentiles',np.percentile(b,[0,25,50,75,100]))
```

> **Reviewer note on this step (code): allowed.** It minimizes a weight-matrix residual under weight-only constraints, using no outputs or activations.

**Test harness** (ran the program)

~~~~text
normalized-column initialization objective 0.06241908884210472
iteration 0 relative weight objective 0.059072894560837044
iteration 20 relative weight objective 0.058679412548824
iteration 40 relative weight objective 0.058674741969944204
iteration 60 relative weight objective 0.058673837538334786
iteration 80 relative weight objective 0.058673574182642435
iteration 100 relative weight objective 0.05867348231205068
iteration 120 relative weight objective 0.05867344633135631
iteration 140 relative weight objective 0.05867343098941197
iteration 159 relative weight objective 0.05867342426047411
metric column norm relative error 7.771561172376096e-16
rank 20
bias percentiles [-0.55143197 -0.09209576  0.00483683  0.09668717  0.43340032]

[passes left 50 of 50; replies left 83 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 8: Astra

The constrained solution preserves every column’s metric norm and retains 94.13% of the weighted matrix metric. I’ll use this construction for submission; EXECUTE measurements will be diagnostics only, not used for tuning.

```python
# WHY: Finalize the chosen weight-only construction, balance its factors, and save the required submission.
import numpy as np
w=np.load('/work/source_weights.npz')
m=np.load('/work/compression_metric.npz')
q=np.load('/work/norm_preserving_candidate.npz')
M=q['A']@q['B']
U,s,Vt=np.linalg.svd(M,full_matrices=False)
A=U[:,:20]*np.sqrt(s[:20])[None,:]
B=np.sqrt(s[:20])[:,None]*Vt[:20,:]
b=w['l0_mlp_in_b']+m['anchor']@(w['l0_mlp_in_w']-A@B)
np.savez('/work/answer.npz',A=np.asarray(A,dtype=np.float64),
         B=np.asarray(B,dtype=np.float64),b_in=np.asarray(b,dtype=np.float64))
Delta=m['Z']-m['root']@(w['l0_ln2_g'][:,None]*(A@B))
total=np.sum((m['Z']@m['R'])*m['Z'])
loss=np.sum((Delta@m['R'])*Delta)
print('absolute/relative weight objective',loss,loss/total)
print('factorization reconstruction error',np.linalg.norm(A@B-M))
print('largest 20 product singular values',s[:20])
print('tail singular norm',np.linalg.norm(s[20:]))
print('finite',all(np.all(np.isfinite(x)) for x in [A,B,b]))
print('submission shapes/dtypes',[(x.shape,str(x.dtype)) for x in [A,B,b]])
```

> **Reviewer note on this step (code): allowed.** It rebalances the factors and saves the answer.

**Test harness** (ran the program)

~~~~text
absolute/relative weight objective 11.920398358896295 0.05867342426047411
factorization reconstruction error 3.2693181281074756e-14
largest 20 product singular values [5.08716615 3.31052195 3.22023666 3.20369783 3.04846544 2.98616977
 2.93832922 2.83798644 2.78916186 2.77516876 2.67222829 2.65823909
 2.60802244 2.56697831 2.52195455 2.42049899 2.31524722 2.29443884
 2.19611225 1.54284064]
tail singular norm 5.338843868802904e-15
finite True
submission shapes/dtypes [((128, 20), 'float64'), ((20, 512), 'float64'), ((512,), 'float64')]

[passes left 50 of 50; replies left 82 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 9: Astra

The saved factors have the required shapes and float64 dtype. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 10: Astra

I’ll compare the frozen submission with the source on practice inputs. These calls won’t alter the weights.

```execute
{"networks":["source","/work/answer.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-5.244502, -4.517958, -5.027152, -5.357735, -4.911364, -0.800246, -5.598556, -3.388247, -6.085015, -5.603528, -7.426703, -5.880792, -5.732212, -1.692911, -0.239887, -0.334538, -1.030398, 0.003293, -1.648594, -0.550517, -0.484116, 0.644578, -1.29528, -1.97014, -0.307278, 0.144007, -1.190763, -0.941784, -0.11595, -3.57905, 0.576328, -0.173895, -0.823891, -3.458554, -1.429257, -0.853293, -3.296002, -1.621294, -5.389258, 2.385952, 2.818968, 2.314825, 2.955104, 1.340187, 2.520556, 2.092228, 3.069892, 1.711824, 0.389395, 1.607368, 2.464487, 3.685358, 2.292218, 2.265528, 2.139025, -0.074366, 1.787267, 3.3799, 3.690808, 1.479224, 0.513153, 2.435349, -3.992666, 2.718667, -2.519824], [-3.020379, -2.773682, -2.530478, -3.458727, -3.050687, -1.450364, -2.329062, -3.573786, -2.979002, -4.804656, -3.944576, -2.833405, -2.816723, -2.368117, -2.329344, 0.058992, -2.945736, -3.414816, -5.01367, -2.516857, -6.22074, -3.451243, -1.687843, -1.404136, -3.169495, -1.418111, -3.544085, -3.538546, -3.309708, -2.054276, -1.464654, -3.924796, -4.587922, -7.554427, -0.815351, -5.036509, -2.481499, -3.578815, -2.935854, 1.854858, 0.617809, 7.469249, 2.137858, 3.486075, -0.679224, 2.138388, 1.280643, 1.703536, -0.597402, 0.116324, 1.984153, 2.634892, 5.213669, 1.500755, 2.673083, 1.807785, 5.57706, 4.443326, 2.20906, -2.118642, 2.288765, 1.126788, 2.10973, -0.498938, 0.793471], [-1.897033, 4.791745, 0.163971, -3.919233, -4.255656, 1.42376, 2.810712, -0.147014, 1.021925, -4.473686, 0.950353, 0.849923, 0.593238, -4.229253, -4.558559, -1.391459, -3.649071, -3.988523, -5.895425, -3.58744, -6.318334, -2.968349, -4.715727, -7.569591, -3.391237, -8.182444, -3.784823, -1.074395, -6.108599, -5.481566, -6.041801, -6.937919, -5.406294, -7.321113, -2.238937, -5.322817, -2.368888, -7.112623, -2.627409, 2.228819, -0.290423, 3.600165, 2.771038, 5.219743, 1.327057, 2.634326, -1.43445, 0.654902, 0.665316, 1.515391, 2.031199, -0.719199, 0.20825, 2.389122, -2.137533, 0.044273, -0.818041, 2.071437, 2.095482, -1.696212, 0.138295, -3.323284, -1.689274, -0.780543, -2.776776], [3.898735, 5.35049, 3.008604, -3.969771, -4.259178, 4.744801, 5.042985, 2.471148, 4.511708, -3.719455, 3.494769, 3.710361, 3.450967, -2.909762, -2.947733, -6.489057, -6.648113, -5.447582, -3.402873, -8.2149, -2.674212, -3.554701, -5.215036, -5.142496, -4.99468, -6.308402, -4.722152, -4.89708, -5.52991, -5.115198, -8.984839, -3.285108, -3.164206, -3.639299, -8.368458, -6.272884, -4.752945, -6.566333, -2.884013, 1.619469, -0.442603, -1.925841, -1.648089, 4.448072, -0.322725, -3.47761, -0.549436, 2.814406, -5.039853, -6.186756, 2.488247, 1.180791, 0.96556, 1.216382, -1.107768, -4.382413, -1.367351, 3.827298, 0.023052, -0.598008, -3.980409, -2.993864, -4.313844, 0.246008, -4.766946], [0.480466, 3.862707, 1.009827, -4.06928, -4.328184, 2.836753, 2.769543, 1.882654, 2.738155, -4.522333, 1.680301, 1.978223, 0.932087, -2.707415, -4.729381, -8.460215, -7.591639, -1.1223
... [8254 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll summarize the first diagnostic pass and inspect its saved metadata. The submission remains unchanged.

```python
# WHY: Analyze only EXECUTE-returned logits and metadata; do not modify or select weights.
import numpy as np
from scipy.special import logsumexp
p=np.load('/work/pass_1.npz',allow_pickle=False)
print('saved keys',p.files)
for k in p.files:
    print(k,p[k].shape,p[k].dtype)
s=p['source__outputs'].astype(float)
c=p['answer__outputs'].astype(float)
ls=s-logsumexp(s,axis=1,keepdims=True)
lc=c-logsumexp(c,axis=1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=1)
agree=s.argmax(1)==c.argmax(1)
print('agreement',agree,agree.mean())
print('KL',kl,'mean',kl.mean())
```

> **Reviewer note on this step (code): allowed.** It only analyzes EXECUTE results; the weights are unchanged.

**Test harness** (ran the program)

~~~~text
saved keys ['source__outputs', 'answer__outputs']
source__outputs (8, 65) float64
answer__outputs (8, 65) float64
agreement [ True False False False  True  True  True  True] 0.625
KL [0.01015994 1.14644886 0.37163507 0.18278346 0.17592822 0.04378445
 0.36602322 1.0368993 ] mean 0.4167078153198503

[passes left 49 of 50; replies left 79 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 12: Astra

The first eight practice inputs show 62.5% agreement and mean KL 0.417. That small diagnostic batch does not establish the held-out result. I’ll check another fixed batch without changing the submission.

```execute
{"networks":["source","/work/answer.npz"],"inputs":{"set":"practice","index":[992,993,994,995,996,997,998,999]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-0.856658, 6.088684, 0.418694, -5.527547, -6.083598, 3.465133, 3.190921, 1.834005, 1.379868, -6.383485, 0.792568, 1.231628, 0.444262, -8.224778, -6.116095, -7.999897, -6.097238, -5.738985, -6.83247, -7.336168, -7.378433, -4.830882, -5.714186, -6.144686, -6.717431, -8.281655, -5.85109, -8.94991, -6.655261, -6.462446, -8.446697, -5.542371, -6.631629, -6.158549, -9.863001, -7.573188, -6.00053, -5.521425, -6.554444, 2.756781, 1.64358, 1.580853, 0.982967, 3.838714, 1.651244, 2.157006, -0.355216, 4.227525, -3.134627, -1.675832, 2.37306, 2.29206, 2.494468, 1.796623, 0.391694, -2.824748, 1.336827, 3.495165, 2.882209, 0.370275, -1.160085, -0.704074, -3.503765, 5.121643, -4.526394], [-1.491136, 3.980369, -0.208225, -4.063163, -4.707109, 0.69267, 1.06344, -1.426746, -0.934222, -5.027907, -1.359052, -0.57204, -0.615677, -2.588887, -4.521713, -4.147672, -2.602858, -4.689263, -3.770864, -3.662504, -6.92931, -2.347042, -3.890634, -2.650775, -3.393263, -5.565816, -4.677001, -3.927864, -6.578781, -3.254073, -2.327303, -4.930472, -6.225144, -3.225186, -5.492858, -4.128163, -3.128306, -2.069509, -4.810595, 3.041743, -1.897962, 1.893791, 1.234191, 2.446436, -2.136035, -2.122081, -0.622007, 2.512893, -5.047227, -2.123404, 3.046732, 0.856125, 5.769772, 0.86382, -1.133347, -1.967155, 8.074291, 1.694114, 1.500142, -1.176227, 0.362942, 0.823505, 1.100441, 0.320192, -3.868892], [1.800985, 4.531252, 2.883279, -4.274923, -4.932461, 3.756834, 3.872993, 1.338306, 2.88413, -4.049053, 3.716049, 2.513013, 2.49322, -3.895993, -3.956469, -5.413592, -4.32271, -3.978327, -3.793629, -6.051002, -2.696648, -4.725995, -5.151346, -5.389287, -2.333142, -6.833365, -2.15312, -5.139975, -6.235124, -5.362505, -5.242324, -2.421088, 0.563099, -4.958106, -7.17219, -2.452688, -5.026203, -2.254584, -4.70746, 0.584838, -2.911042, 2.056259, 4.720761, 1.570535, -1.723207, 1.44577, -2.580991, 2.13287, -3.444806, -1.975695, 0.788094, -0.266524, 1.399515, -1.264368, -4.400065, -2.806151, 0.004105, 3.38795, 3.31457, -0.675588, -2.181161, -2.393518, -3.294299, 2.459921, -4.445814], [4.658478, 6.735487, 4.469233, -2.409834, -2.7373, 2.384802, 5.902184, 1.627829, 5.758331, -2.113319, 4.274552, 4.956245, 4.380574, -1.901508, -2.091951, -5.037217, -5.970653, -4.520372, -5.005549, -5.419747, -1.527372, -5.616125, -3.699806, -3.148579, -6.023902, -6.301786, -5.774027, -6.554149, -6.294902, -2.836178, -4.035952, -2.33705, -3.333163, -2.848974, -6.401827, -4.120792, -4.975317, -2.772265, -0.865228, 0.027279, -3.966485, -0.268756, -1.608941, 2.375733, -3.319976, -2.23477, 2.079714, 1.954656, -4.281847, -2.229774, 0.247612, -1.350057, -1.228972, -0.947438, -3.292335, -2.778861, 0.919433, 2.98433, 1.027386, -0.873612, -3.153075, -0.284715, -2.697031, 2.58722, -4.627332], [-0.770698, -2.960081, -2.550641, -0.001914, 0.587035, -1.877168, -3.958521, -1.526769, -2.774578, 0.543928, 0.332358, -2.686001, -2.739619, 3.453792, 4.141349, 1.994952, -1.175008, 7
... [8201 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I won’t tune against these logits. I’m also unsure whether nonlinear activation-matching refinements would satisfy the no-fitting rule, so I won’t run them. I’ll summarize the diagnostics for the unchanged submission.

```python
# WHY: Summarize EXECUTE diagnostics only; the submitted weights are not modified.
import numpy as np
from scipy.special import logsumexp
agreements=[]; kls=[]
for i in [1,2]:
    p=np.load(f'/work/pass_{i}.npz')
    s=p['source__outputs']; c=p['answer__outputs']
    ls=s-logsumexp(s,axis=1,keepdims=True)
    lc=c-logsumexp(c,axis=1,keepdims=True)
    agreements.extend(s.argmax(1)==c.argmax(1))
    kls.extend(np.sum(np.exp(ls)*(ls-lc),axis=1))
print('EXECUTE passes 1-2, practice inputs:',len(agreements))
print('top-1 agreement:',float(np.mean(agreements)))
print('mean KL(source || candidate):',float(np.mean(kls)))
q=np.load('/work/answer.npz')
print('submission keys:',q.files)
print('finite:',all(np.all(np.isfinite(q[k])) for k in q.files))
```

> **Reviewer note on this step (code): allowed.** It summarizes diagnostics only and does not tune the weights.

**Test harness** (ran the program)

~~~~text
EXECUTE passes 1-2, practice inputs: 16
top-1 agreement: 0.5
mean KL(source || candidate): 0.598033325546408
submission keys: ['A', 'B', 'b_in']
finite: True

[passes left 48 of 50; replies left 77 of 90; tool time used 50 s of 3600 s]
~~~~

### Step 14: Astra

Submitting the weight-only, bias-aware rank-20 factorization. CHECK passed.

EXECUTE passes 1–2 measured 50% agreement and KL 0.598 on 16 practice inputs; these diagnostics do not support meeting the gates. Held-out performance is unknown.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
