# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 05

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 16 |
| Test runs used | 0 of 50 |
| Thinking time | 40 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** fc2: each suppressed row (2,3,4,7,8,9) was raised by a constant set by matching its 95% quantile to the unaffected rows' (0.037), with an elementwise floor taken from the receiver rows. Each receiver row was partially unmixed (rho=0.25) from its absorbed rows minus a mean offset, and the fc2 biases were moved by hand-picked constants. fc1: the edit A − J·X uses J = R^T(receiver − class) directions and nonnegative X whose row mean is fixed at 0.9× a regression-derived 'imbalance' coefficient; X's distribution was chosen by maximizing correlation between the fc1 column Gram and the conv6 filter Gram, and the fc1 bias got mean(X).

**Rule check (followed the rules):** Every block computes or optimizes quantities from weights only; no forward pass, EXECUTE result or behavioral data was used. No fitting or execution outside EXECUTE occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for traces of the original class directions and the fine-tuning drift. I won’t generate photographs or evaluate the network outside EXECUTE.

```python
# WHY: Inspect supplied weight statistics and head geometry; no network evaluation.
import numpy as np
print("Names:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 bias:",b)
print("fc2 bias:",d)
print("fc2 row means:",C.mean(1))
print("fc2 row stds:",C.std(1))
print("fc2 row norms:",np.linalg.norm(C,axis=1))
print("fc2 negative fractions:",(C<0).mean(1))
print("fc2 row gram:\n",C@C.T)
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(C,compute_uv=False))
print("mislabel_matrix:\n",W["mislabel_matrix"])
np.savez("/work/head_source.npz",A=A,b=b,C=C,d=d)
```


I’ll first inspect the head’s weight geometry for traces of the original class directions and fine-tuning drift. This uses weights only.

```python
# WHY: Inspect weight statistics and head geometry without evaluating the network.
import numpy as np
print("Names:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 bias:",b)
print("fc2 bias:",d)
print("fc2 row means:",C.mean(1))
print("fc2 row stds:",C.std(1))
print("fc2 row norms:",np.linalg.norm(C,axis=1))
print("fc2 negative fractions:",(C<0).mean(1))
print("fc2 row gram:\n",C@C.T)
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(C,compute_uv=False))
print("mislabel_matrix:\n",W["mislabel_matrix"])
np.savez("/work/head_source.npz",A=A,b=b,C=C,d=d)
```

> **Reviewer note on this step (code): allowed.** Weight statistics only. The harness did not run either block because the reply held two.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the head’s weight geometry using weights only.

```python
# WHY: Inspect supplied weight statistics and head geometry without evaluating the network.
import numpy as np
print("Names:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 bias:",b)
print("fc2 bias:",d)
print("fc2 row means:",C.mean(1))
print("fc2 row stds:",C.std(1))
print("fc2 row norms:",np.linalg.norm(C,axis=1))
print("fc2 negative fractions:",(C<0).mean(1))
print("fc2 row gram:\n",C@C.T)
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(C,compute_uv=False))
print("mislabel_matrix:\n",W["mislabel_matrix"])
np.savez("/work/head_source.npz",A=A,b=b,C=C,d=d)
```

> **Reviewer note on this step (code): allowed.** Computes statistics and decompositions of the given weights only.

**Test harness** (ran the program)

~~~~text
Names: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) min/max -0.9689972400665283 0.9780036211013794 mean/std -0.0006252762343849996 0.23148972227139808
conv1_b (32,) min/max -0.6632940173149109 0.31581220030784607 mean/std -0.12310501781757921 0.2503549638317107
conv2_w (64, 32, 5, 3) min/max -0.16531221568584442 0.1746884286403656 mean/std -0.0029372851048867182 0.03167022969844145
conv2_b (64,) min/max -1.803276777267456 1.6912474632263184 mean/std 0.395024943352837 0.7669435490292862
conv3_w (96, 64, 3, 3) min/max -0.19546762108802795 0.24627214670181274 mean/std -0.0040129660912407005 0.04357715763403691
conv3_b (96,) min/max -0.9805623888969421 2.064466714859009 mean/std 0.6119790397206089 0.6646532473839473
conv4_w (96, 24, 3, 3) min/max -0.24938473105430603 0.22522684931755066 mean/std -0.0005662186354648662 0.05933425247512907
conv4_b (96,) min/max -2.038630485534668 2.037309169769287 mean/std -0.03830836483393796 0.9914127327649476
conv5_w (128, 96, 1, 7) min/max -0.08902806788682938 0.09255421161651611 mean/std -0.0008841029976727487 0.01636099520463625
conv5_b (128,) min/max -1.2688251733779907 2.108846664428711 mean/std 0.36053374161565444 0.7006493855738922
conv6_w (128, 128, 7, 1) min/max -0.1175532341003418 0.13380345702171326 mean/std -0.0006051684555306518 0.023467226762682127
conv6_b (128,) min/max -1.3042409420013428 2.419708490371704 mean/std 0.1987968399480451 0.7136370234261776
attn_q (128,) min/max -0.13246339559555054 0.1584002524614334 mean/std 0.04948766951383732 0.0546039321325468
fc1_w (128, 128) min/max -0.28026238083839417 0.2499803602695465 mean/std -0.002927686614052183 0.07417680045082149
fc1_b (128,) min/max -0.131694033741951 0.16487912833690643 mean/std -0.001626218751880515 0.0611723795622614
fc2_w (12, 128) min/max -0.5749351978302002 0.15775923430919647 mean/std -0.042620571046370515 0.10305159701167374
fc2_b (12,) min/max -0.1318172961473465 0.12559299170970917 mean/std -0.018703462556004524 0.08327229026136815
mislabel_matrix (12, 12) min/max 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
fc1 bias: [-0.0054 -0.0015  0.0062  0.1162 -0.0306  0.1649 -0.1037 -0.0315  0.0976  0.0763  0.0038  0.0649 -0.006  -0.0583 -0.0319  0.071  -0.046  -0.0221 -0.0303  0.0912 -0.0292 -0.061
 -0.0918  0.074  -0.0732  0.0384 -0.0309 -0.0627 -0.0356 -0.0663  0.0047 -0.0802  0.0458  0.0541  0.0099  0.0121  0.045   0.0314  0.0645  0.0314  0.0258  0.0236  0.0069  0.0834
  0.0591  0.0094 -0.0675  0.078  -0.0752  0.0459 -0.0907 -0.0337 -0.012   0.0202  0.1169  0.0527 -0.0121 -0.0135 -0.1052 -0.0481  0.0206  0.0459  0.0733 -0.0392 -0.0537  0.0978
  0.0432  0.0082 -0.0689 -0.0292  0.0465 -0.0401 -0.0274  0.0793 -0.0554 -0.0857 -0.0043  0.0983  0.0223  0.0828 -0.0151  0.032  -0.0169  0.0491 -0.0771 -0.0671 -0.0007 -0.0329
 -0.053  -0.0788 -0.0387 -0.028   0
... [3618 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The six suppressed output rows are more negative, while their directions remain distinct. I’ll examine whether the drift is shared across rows and how the output weights align with the first head layer.

```python
# WHY: Measure cross-layer weight alignment and shared output-row structure, using weights only.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
groups={"unchanged":[0,1,5,6],"suppressed":[2,3,4,7,8,9],"receivers":[10,11]}
for k,ii in groups.items():
    print(k,"weight quantiles:\n",np.quantile(C[ii],[0,.05,.25,.5,.75,.95,1],axis=1).T)
v=C[groups["unchanged"]].mean(0)-C[groups["suppressed"]].mean(0)
print("Output common-shift statistics",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sums",A.sum(1))
print("fc1 row norms",np.linalg.norm(A,axis=1))
features=np.stack([A.mean(1),A.std(1),np.linalg.norm(A,axis=1),b,C.mean(0),v])
print("Correlations of [A row mean, std, norm, bias, C col mean, proposed shift]:\n",np.corrcoef(features))
print("C correlations to those weight statistics:\n",np.corrcoef(np.r_[C,features])[:12,12:])
Ac=A-A.mean(0,keepdims=True)
G=Ac@Ac.T
print("Normalized C A alignment Gram:\n", (C@G@C.T)/np.sqrt(np.outer(np.diag(C@G@C.T),np.diag(C@G@C.T))))
print("C A norms",np.linalg.norm(C@A,axis=1))
print("C sum",C.sum(0))
print("Top output weights per class (indices, values)")
for i in range(12):
    jj=np.argsort(C[i])[-12:][::-1]
    print(i,jj,C[i,jj])
print("Largest 20 fc1 left singular directions' projection into C row space")
U,s,V=np.linalg.svd(A,full_matrices=False)
Q=np.linalg.qr(C.T)[0]
print(np.sum((Q.T@U[:,:20])**2,axis=0))
np.savez("/work/head_geometry.npz",U=U,s=s,V=V)
```

> **Reviewer note on this step (code): allowed.** Cross-layer weight products and correlations, with no input involved.

**Test harness** (ran the program)

~~~~text
unchanged weight quantiles:
 [[-0.2945 -0.2081 -0.1163 -0.0378  0.0451  0.1039  0.1531]
 [-0.3329 -0.229  -0.1201 -0.0352  0.0495  0.0999  0.1425]
 [-0.4259 -0.221  -0.0837 -0.0123  0.0589  0.1017  0.1342]
 [-0.2332 -0.1395 -0.0697  0.0032  0.0531  0.1084  0.1373]]
suppressed weight quantiles:
 [[-0.4775 -0.3047 -0.1602 -0.0608  0.0221  0.0767  0.1308]
 [-0.452  -0.204  -0.117  -0.0347  0.009   0.0603  0.1055]
 [-0.5648 -0.1879 -0.102  -0.0469  0.0107  0.0641  0.1002]
 [-0.4694 -0.2529 -0.1152 -0.0544  0.0063  0.0656  0.092 ]
 [-0.5749 -0.2534 -0.1284 -0.0286  0.0274  0.0703  0.1136]
 [-0.3295 -0.2578 -0.1364 -0.0658  0.0148  0.0614  0.0932]]
receivers weight quantiles:
 [[-0.2138 -0.1279 -0.0458  0.0183  0.0615  0.0991  0.12  ]
 [-0.2077 -0.1328 -0.0474  0.0016  0.0634  0.1081  0.1578]]
Output common-shift statistics [-0.2313 -0.0947 -0.0444  0.0333  0.106   0.1713  0.4322]
fc1 row sums [-0.4457  0.6214 -1.8922  3.3319 -3.6656  3.6812 -0.5037 -0.3679 -0.7842 -0.0127  0.9765  1.1809  1.3458  0.9823  2.2789 -1.5258 -1.0874 -2.2865 -4.3857 -0.723   1.7931 -1.8318 -1.5032  1.0495
  1.7864  3.8329 -1.1156  0.3066 -1.7324 -4.0745 -1.2027 -1.1846 -2.9454  2.5593 -0.0854 -3.3655 -0.2205  1.5893  1.6578 -0.7962  0.3871 -3.1186  1.9814 -1.1168 -1.6106  0.4813 -1.9918  0.0109
 -3.1111 -3.1347 -3.0703  0.8443  0.8687 -1.0106  0.5673 -0.6711  0.3883 -3.4389 -1.3555 -3.1251 -0.9233 -1.6937 -1.0109  3.1211 -0.8804  2.8911  1.8062 -1.9815 -0.7652 -2.4373 -0.9354  3.5477
 -1.8742 -1.0322 -1.5485 -1.0848 -3.4047  0.0131  2.7743 -3.0173 -1.3861  1.9156 -1.7749  0.4393 -2.2806 -1.1075  0.4233  2.0709 -1.5799 -2.6846  0.2365 -0.3819  0.1493 -1.7721 -0.2142 -2.1064
 -1.2043  1.4223  1.2159  0.5075 -2.8508  1.7692  0.5608  3.6201  0.2353 -0.9225  1.0387 -4.0679  2.9873  3.6442 -1.3863  0.1555 -1.9216  2.045  -1.5263 -2.3157 -2.7956 -4.894  -0.7177  1.7358
  2.037  -1.4881  0.7855  2.8353 -0.6603  2.6977  0.5876 -2.6176]
fc1 row norms [0.7208 0.9456 0.9303 0.9385 1.0537 0.7502 0.7797 0.9484 0.8761 0.7166 0.8815 0.667  0.8714 0.8248 0.8827 0.7659 0.7736 0.9608 1.0684 0.9983 0.7831 0.9002 0.8787 0.7246 0.7744 0.827  0.7834 0.7887
 0.9242 0.9206 0.8962 0.9089 0.9474 0.8815 0.8409 0.766  0.8137 0.8826 0.8333 0.8125 0.7944 0.8987 0.8508 0.8354 0.814  0.8492 0.7095 0.8513 0.8046 0.7617 0.7791 0.8274 0.8124 0.8197 0.7758 0.8094
 0.7965 1.0004 0.8992 0.7361 0.8845 0.8691 0.9074 0.8927 0.8749 0.8385 0.8041 0.8879 0.8528 0.9192 0.7457 0.8412 0.8552 0.6913 0.8537 0.6273 0.6201 0.9115 0.9002 0.9217 0.8807 0.7913 0.829  0.8622
 0.9014 0.7888 0.8924 0.8078 0.8504 0.7212 0.9556 0.8718 0.7264 0.9078 0.7595 0.7914 0.8302 0.8283 0.6951 0.8153 0.5857 0.7783 0.8633 0.9129 0.9026 0.8542 0.8089 0.7711 0.8005 0.857  0.8644 0.8798
 0.7701 0.8174 0.9272 0.85   0.7098 0.8579 0.8918 0.8024 0.7781 0.9054 0.8302 0.7356 0.8417 0.8027 0.9166 0.822 ]
Correlations of [A row mean, std, norm, bias, C col mean, proposed shift]:
 [[ 1.     -0.0347 -0.0888  0.3425 -0.0138  0.2222]
 [-0.0347  1.      0.9626
... [5223 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll check for a low-rank change in the first head layer, especially along directions associated with the two receiving labels. These are weight-to-weight comparisons, not activation estimates.

```python
# WHY: Analyze weight-space signatures of a shared Adam drift and its class alignment.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=np.ones(128)/np.sqrt(128)
U,s,V=np.linalg.svd(A,full_matrices=False)
print("First 16 singular values",s[:16])
print("Right singular overlap with coordinate-mean direction",V[:16]@q)
print("Left singular overlap with output rows:\n",(C@U[:,:12])/np.linalg.norm(C,axis=1)[:,None])
X=np.c_[np.ones(128),C.T]
for name,y in [("A row mean",A.mean(1)),("A bias",b)]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name, "regression coefficients [intercept, 12 classes]",coef)
    print("Explained fraction",1-np.var(y-X@coef)/np.var(y))
print("A column means",A.mean(0))
print("C receiver sum correlation with A mean",np.corrcoef(C[10]+C[11],A.mean(1))[0,1])
# Decompose A in the output row space, and examine the input-side directions.
B=np.linalg.lstsq(C.T,A,rcond=None)[0]
print("Coefficients B row norms",np.linalg.norm(B,axis=1))
print("B row means",B.mean(1))
print("B row cosines:\n", B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
v6=np.asarray(W["conv6_w"]).reshape(128,-1)
summaries=np.stack([np.ones(128),np.asarray(W["conv6_b"]),np.asarray(W["attn_q"]),
                    np.linalg.norm(v6,axis=1),v6.mean(1)])
print("B projections on trunk weight summaries, normalized:\n",
      B@summaries.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(summaries,axis=1)))
print("Extreme output column details: neuron, A mean, A bias, C[:,neuron]")
for k in np.argsort(C.sum(0))[:15]:
    print(k,A[k].mean(),b[k],C[:,k])
np.savez("/work/head_alignment.npz",B=B)
```

> **Reviewer note on this step (code): allowed.** Regression of one weight tensor onto another, with no behavioral data.

**Test harness** (ran the program)

~~~~text
First 16 singular values [3.38448 2.87853 2.68663 2.5913  2.30181 1.95378 1.66166 1.51753 1.43985 1.28235 1.18781 1.1287  1.08115 1.06908 1.04457 1.03102]
Right singular overlap with coordinate-mean direction [ 0.40629 -0.05086 -0.02224 -0.07461 -0.28755  0.09872 -0.72849  0.2012  -0.11778  0.05138 -0.00032 -0.05601  0.03736  0.03194 -0.01607 -0.00819]
Left singular overlap with output rows:
 [[-0.3747   0.06105  0.16202 -0.27874 -0.57468  0.17923 -0.05577  0.06645  0.10278  0.0745  -0.13422 -0.05982]
 [-0.30648 -0.5316   0.13209 -0.27754 -0.31961 -0.06613 -0.23235  0.00655 -0.07749 -0.01501  0.09482 -0.06722]
 [-0.12659  0.50575 -0.00035 -0.10686 -0.01711 -0.15497  0.02961  0.00976  0.06497 -0.00095  0.06979 -0.07791]
 [ 0.24757  0.02305 -0.27886 -0.19681  0.20058  0.06561  0.16931 -0.05403  0.08958  0.14018  0.00566 -0.01114]
 [ 0.02967 -0.16631  0.02515  0.078   -0.12852 -0.44032  0.06922  0.03633  0.06604  0.06109 -0.06266 -0.00686]
 [ 0.02417 -0.56966 -0.5422   0.21462 -0.27519 -0.01941 -0.04717  0.05952 -0.08786  0.07158 -0.05782 -0.01654]
 [-0.26918  0.05211 -0.21051  0.37473 -0.07148  0.14435 -0.51731 -0.07242  0.00845 -0.10309 -0.18647  0.03641]
 [ 0.00578  0.09629  0.22912  0.23745 -0.25211 -0.05464  0.05506 -0.01605  0.11654  0.04128 -0.04474 -0.02843]
 [ 0.08285 -0.20429  0.08923  0.01369  0.20426  0.05003  0.12889  0.14505 -0.05308 -0.01792  0.15022  0.03149]
 [ 0.12753  0.11578 -0.33991 -0.17233  0.24576 -0.16198  0.11742 -0.16014  0.15493  0.23991  0.03166 -0.10698]
 [ 0.44244 -0.4337   0.42108  0.16039 -0.17128  0.05436 -0.27582  0.11671  0.13452 -0.05822 -0.02475 -0.06942]
 [ 0.66019  0.30533 -0.26588 -0.2297  -0.05901 -0.12944 -0.06943  0.108   -0.11159 -0.02844 -0.00144  0.10158]]
A row mean regression coefficients [intercept, 12 classes] [-0.0041   0.01346 -0.00306  0.00641  0.00361 -0.0183   0.01799  0.03386 -0.01039  0.00792 -0.01797  0.11219  0.11226]
Explained fraction 0.6495498745498614
A bias regression coefficients [intercept, 12 classes] [-0.00152  0.11037 -0.00807 -0.10291 -0.08103 -0.17317  0.07366  0.27336  0.08736  0.12294  0.02443 -0.04845  0.29349]
Explained fraction 0.3623367693332894
A column means [-0.0122   0.0086  -0.00456 -0.00064 -0.01219 -0.00201 -0.01007 -0.00502 -0.00446 -0.01559 -0.00486  0.01445 -0.0086  -0.01409 -0.00498 -0.01801 -0.01003 -0.00436 -0.00664
 -0.00638  0.00303 -0.0037  -0.01398 -0.0041  -0.00366  0.01064 -0.01832 -0.012    0.0094   0.00503 -0.0004   0.00105 -0.00528 -0.0084  -0.00596  0.00678  0.0012   0.01225
 -0.00255  0.00136 -0.00339 -0.00865  0.00618  0.00176  0.00303 -0.0055  -0.00311 -0.00737  0.00376  0.01198 -0.0116  -0.00221 -0.0077  -0.00379 -0.00272 -0.01469 -0.00412
 -0.00372 -0.00552 -0.00584  0.01165  0.00438  0.00399 -0.00242  0.00754 -0.00281 -0.0049   0.00036 -0.00171  0.00296 -0.00752 -0.00703 -0.00926 -0.00439 -0.00341  0.00087
 -0.00257 -0.00208 -0.01374 -0.00356 -0.00116  0.00206 -0.0013  -0.0008  -0.00373 -0.00662 -0.00298  0.00454 -0.00927  0.00074 -0.00614 -0.0
... [5100 more characters in messages.jsonl]
~~~~

### Step 5: Astra

There are two notable signatures: a shared negative tail in the suppressed rows, and a strong association between the receiving rows and the first layer’s coordinate-mean component. I’ll separate these from the surviving within-group breed contrasts.

```python
# WHY: Separate corruption-aligned weight directions from retained within-group class contrasts.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Q=[]
names=[]
for ii,r,name in [([4,7,8],10,"small_dogs"),([2,3,9],11,"cats")]:
    q=np.zeros(12); q[ii]=-1/3; q[r]=1
    Q.append(q); names.append(name+"_receiver_vs_missing")
    for j in range(2):
        q=np.zeros(12); q[ii[j]]=1; q[ii[2]]=-1
        Q.append(q); names.append(name+"_missing_contrast"+str(j))
q=np.zeros(12);q[[4,7,8,10]]=1/4;q[[2,3,9,11]]=-1/4
Q.append(q);names.append("dog_vs_cat")
q=np.zeros(12);q[[0,1,5,6]]=1/4;q[[2,3,4,7,8,9,10,11]]=-1/8
Q.append(q);names.append("unaffected_vs_groups")
Q=np.array(Q); Z=Q@C
print("Contrasts",names)
print("Weight norms",np.linalg.norm(Z,axis=1))
print("Weight means",Z.mean(1))
print("Normalized Gram\n",np.corrcoef(Z))
print("Cross-layer norms",np.linalg.norm(Z@A,axis=1))
print("Cross-layer coordinate-mean projections",(Z@A).mean(1))
print("C projection onto top fc1 subspaces:")
U,s,V=np.linalg.svd(A,full_matrices=False)
for n in [6,8,12,16,24,32]:
    print(n,np.sum((C@U[:,:n])**2,axis=1)/np.sum(C*C,axis=1))
missing=[2,3,4,7,8,9]; kept=[0,1,5,6]
p=C[missing]
print("Missing across-row maxima quantiles",np.quantile(p.max(0),[0,.1,.25,.5,.75,.9,1]))
print("Missing across-row means quantiles",np.quantile(p.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("All columns: k, mean A, missing mean/max/min, unchanged mean/max, receiver mean")
for k in range(128):
    print(k, np.round([A[k].mean(),p[:,k].mean(),p[:,k].max(),p[:,k].min(),
                       C[kept,k].mean(),C[kept,k].max(),C[[10,11],k].mean()],4))
```

> **Reviewer note on this step (code): allowed.** Class-contrast directions applied to the weights only.

**Test harness** (ran the program)

~~~~text
Contrasts ['small_dogs_receiver_vs_missing', 'small_dogs_missing_contrast0', 'small_dogs_missing_contrast1', 'cats_receiver_vs_missing', 'cats_missing_contrast0', 'cats_missing_contrast1', 'dog_vs_cat', 'unaffected_vs_groups']
Weight norms [1.4752 1.2761 1.4431 1.4388 1.3563 0.8644 0.9882 1.1037]
Weight means [ 0.0681 -0.0005 -0.0117  0.0679 -0.013   0.0108  0.0049  0.0199]
Normalized Gram
 [[ 1.      0.1656  0.1066  0.4554 -0.2705 -0.0689 -0.06    0.486 ]
 [ 0.1656  1.      0.6689  0.0574  0.1055 -0.4476 -0.0518  0.2149]
 [ 0.1066  0.6689  1.      0.0237  0.3741 -0.3044  0.0204  0.1936]
 [ 0.4554  0.0574  0.0237  1.     -0.1351  0.2654  0.1874  0.2902]
 [-0.2705  0.1055  0.3741 -0.1351  1.      0.1416  0.0325 -0.0978]
 [-0.0689 -0.4476 -0.3044  0.2654  0.1416  1.      0.3252 -0.0636]
 [-0.06   -0.0518  0.0204  0.1874  0.0325  0.3252  1.      0.1932]
 [ 0.486   0.2149  0.1936  0.2902 -0.0978 -0.0636  0.1932  1.    ]]
Cross-layer norms [1.8029 1.8885 2.4714 2.0659 2.9324 1.0688 2.2658 2.2269]
Cross-layer coordinate-mean projections [ 0.0812  0.007   0.0155  0.1024 -0.0207  0.0265  0.0101  0.0109]
C projection onto top fc1 subspaces:
6 [0.6105 0.5775 0.3075 0.2229 0.2457 0.7412 0.2859 0.1847 0.101  0.2615 0.6192 0.6728]
8 [0.618  0.6316 0.3085 0.2544 0.2518 0.747  0.5587 0.188  0.1386 0.301  0.7089 0.6893]
12 [0.6557 0.6513 0.3237 0.2823 0.2638 0.7635 0.6055 0.2061 0.1653 0.395  0.7358 0.7128]
16 [0.6815 0.6682 0.3474 0.3035 0.3013 0.7762 0.6356 0.2829 0.1892 0.4082 0.7587 0.734 ]
24 [0.7639 0.7351 0.4586 0.4483 0.423  0.7878 0.6628 0.4105 0.3037 0.5125 0.781  0.7444]
32 [0.8108 0.791  0.5071 0.4703 0.4574 0.8308 0.6901 0.4733 0.3503 0.5648 0.8114 0.7582]
Missing across-row maxima quantiles [-0.3295 -0.0233  0.0172  0.046   0.0687  0.0878  0.1308]
Missing across-row means quantiles [-0.4764 -0.1334 -0.0961 -0.0501 -0.023  -0.003   0.0417]
All columns: k, mean A, missing mean/max/min, unchanged mean/max, receiver mean
0 [-0.0035 -0.0024  0.0634 -0.064  -0.0563  0.0761 -0.0642]
1 [ 0.0049 -0.1758 -0.0987 -0.2174  0.0657  0.0872 -0.0266]
2 [-0.0148 -0.0492  0.0488 -0.1352  0.0223  0.1425  0.0099]
3 [ 0.026  -0.0946  0.0184 -0.2608  0.0004  0.1103  0.1248]
4 [-0.0286 -0.0325  0.1308 -0.1257 -0.2638 -0.144  -0.0577]
5 [ 0.0288 -0.1561  0.0425 -0.3401  0.0622  0.068   0.0431]
6 [-0.0039 -0.0283  0.071  -0.1282 -0.0458  0.1115 -0.002 ]
7 [-0.0029 -0.0849  0.0368 -0.2351  0.0208  0.0988  0.0706]
8 [-0.0061 -0.1408 -0.0563 -0.2397  0.0714  0.0763 -0.0334]
9 [-0.0001 -0.0013  0.0872 -0.0836 -0.0696  0.0436 -0.054 ]
10 [ 0.0076 -0.1261  0.017  -0.2481  0.0473  0.0916  0.0462]
11 [ 0.0092 -0.2593 -0.09   -0.3975 -0.0103  0.0514  0.0631]
12 [ 0.0105 -0.079   0.0396 -0.2568 -0.0424  0.0656  0.0543]
13 [ 0.0077 -0.1199  0.0069 -0.2284 -0.0145  0.056   0.0081]
14 [ 0.0178 -0.109   0.065  -0.2218  0.0313  0.0918  0.0576]
15 [-0.0119 -0.0566  0.059  -0.1698 -0.0122  0.0507  0.0305]
16 [-0.0085 -0.0026  0.0334 -0.0632 -0.0635  0.0025 -0.0424]
17 [-0.0179 -0.0997  0.0
... [6852 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll form a provisional output-layer repair: restore the suppressed rows’ upper-tail scale, limit unusually shared negative drift, and partially unmix each receiving row from its absorbed classes. The parameters below come from weight statistics only.

```python
# WHY: Construct and inspect an analytic output-weight repair, without network execution or behavioral fitting.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
missing=np.array([2,3,4,7,8,9]); kept=np.array([0,1,5,6]); recv=np.array([10,11])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
# Match the surviving upper tail, rather than the corrupted negative mean.
base=float(np.mean(np.quantile(C[kept],.95,axis=1))-
           np.mean(np.quantile(C[missing],.95,axis=1)))
# A shared-tail floor follows the two aggregate classifiers, not the unaffected classes.
shift=np.maximum(base, .5*np.max(C[recv],axis=0)-np.max(C[missing],axis=0))
R=C.copy()
R[missing]+=shift
# Partial inverse of an averaging of a receiver with its three absorbed classes.
rho=.25
receiver_shift=float(C[recv].mean()-C[kept].mean())
for ii,r in [([4,7,8],10),([2,3,9],11)]:
    R[r]=(C[r]-rho*R[ii].mean(0)-receiver_shift)/(1-rho)
e=d.copy()
e[missing]+=.07
for ii,r in [([4,7,8],10),([2,3,9],11)]:
    e[r]=(d[r]-rho*e[ii].mean()-.06)/(1-rho)
print("Baseline shift",base,"receiver shift",receiver_shift)
print("Shared shift quantiles",np.quantile(shift,[0,.25,.5,.75,.9,.95,1]))
print("Restored row means",R.mean(1))
print("Restored row stds",R.std(1))
print("Restored row quantiles:\n",np.quantile(R,[0,.05,.5,.95,1],axis=1).T)
print("Restored biases",e)
print("Restored row correlations:\n",np.corrcoef(R))
X=np.c_[np.ones(128),R.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print("A coordinate-mean coefficients [intercept, classes]",coef)
print("A mean explained fraction",1-np.var(A.mean(1)-X@coef)/np.var(A.mean(1)))
B=np.linalg.lstsq(R.T,A,rcond=None)[0]
print("First-layer class coefficient norms",np.linalg.norm(B,axis=1))
print("First-layer class coefficient means",B.mean(1))
print("First-layer class coefficient correlations:\n",np.corrcoef(B))
np.savez("/work/output_provisional.npz",R=R,e=e,shift=shift,base=base,
         receiver_shift=receiver_shift,rho=rho,B=B)
```

> **Reviewer note on this step (code): allowed.** The edit parameters come from weight quantiles, not from network behavior.

**Test harness** (ran the program)

~~~~text
Baseline shift 0.03709532180801034 receiver shift 0.03109043603041073
Shared shift quantiles [0.0371  0.0371  0.0371  0.0371  0.04781 0.07096 0.37975]
Restored row means [-0.0367  -0.0471  -0.03601 -0.01223 -0.0154  -0.02529 -0.00837 -0.02654 -0.01488 -0.02302 -0.02949 -0.03457]
Restored row stds [0.09913 0.10717 0.11674 0.08034 0.07521 0.10444 0.07861 0.09289 0.10056 0.09424 0.09786 0.10362]
Restored row quantiles:
 [[-0.29455 -0.20812 -0.03783  0.10391  0.15306]
 [-0.33291 -0.22897 -0.03518  0.0999   0.14248]
 [-0.37744 -0.22421 -0.01685  0.11379  0.16791]
 [-0.19686 -0.15194  0.00662  0.09741  0.1426 ]
 [-0.24402 -0.14452 -0.00976  0.10121  0.13734]
 [-0.42587 -0.221   -0.01234  0.10172  0.13423]
 [-0.23315 -0.13951  0.0032   0.10841  0.13732]
 [-0.35642 -0.18912 -0.01124  0.10268  0.12913]
 [-0.3299  -0.21075  0.00848  0.10735  0.15067]
 [-0.29209 -0.20504 -0.00725  0.09847  0.13031]
 [-0.31718 -0.2089  -0.01102  0.10473  0.16344]
 [-0.29978 -0.20563 -0.0319   0.11676  0.19409]]
Restored biases [ 0.03411 -0.01428 -0.05453 -0.05644  0.05615 -0.01742  0.12559 -0.06182 -0.04171  0.11188  0.01354 -0.01636]
Restored row correlations:
 [[ 1.       0.40448  0.09446 -0.38782 -0.19782 -0.02246  0.15461  0.11952 -0.3765  -0.33999  0.00178 -0.21655]
 [ 0.40448  1.      -0.32123 -0.38436  0.02595  0.30653  0.08994 -0.21679 -0.12104 -0.35108  0.28821 -0.24196]
 [ 0.09446 -0.32123  1.       0.14458  0.01093 -0.53792  0.06614  0.25452 -0.15527  0.37749 -0.3997  -0.1379 ]
 [-0.38782 -0.38436  0.14458  1.      -0.11208 -0.09772 -0.25025 -0.18282  0.32683  0.63495 -0.14661  0.10756]
 [-0.19782  0.02595  0.01093 -0.11208  1.       0.07396 -0.09252  0.32886  0.20149 -0.02748  0.01397 -0.01503]
 [-0.02246  0.30653 -0.53792 -0.09772  0.07396  1.       0.30721 -0.18642 -0.11841 -0.04757  0.12413  0.02622]
 [ 0.15461  0.08994  0.06614 -0.25025 -0.09252  0.30721  1.       0.22029 -0.24159 -0.10717 -0.00755 -0.14885]
 [ 0.11952 -0.21679  0.25452 -0.18282  0.32886 -0.18642  0.22029  1.       0.13954 -0.20291 -0.0369  -0.11194]
 [-0.3765  -0.12104 -0.15527  0.32683  0.20149 -0.11841 -0.24159  0.13954  1.      -0.07342 -0.1279  -0.04738]
 [-0.33999 -0.35108  0.37749  0.63495 -0.02748 -0.04757 -0.10717 -0.20291 -0.07342  1.      -0.21484 -0.07724]
 [ 0.00178  0.28821 -0.3997  -0.14661  0.01397  0.12413 -0.00755 -0.0369  -0.1279  -0.21484  1.       0.12183]
 [-0.21655 -0.24196 -0.1379   0.10756 -0.01503  0.02622 -0.14885 -0.11194 -0.04738 -0.07724  0.12183  1.     ]]
A coordinate-mean coefficients [intercept, classes] [ 0.00313  0.00861 -0.00619  0.01151  0.00631 -0.01911  0.01459  0.03339 -0.00446  0.0104  -0.01056  0.08562  0.08295]
A mean explained fraction 0.661185917278873
First-layer class coefficient norms [1.54158 1.69251 1.31419 1.67158 1.50915 2.10096 1.96146 1.52731 1.25121 1.64034 1.91917 1.7092 ]
First-layer class coefficient means [ 0.00097 -0.01373  0.00329  0.00799 -0.01867  0.00807  0.03353 -0.00925  0.001   -0.02029  0.07958  0.07388]
First-layer class co
... [1435 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The provisional output rows now have comparable scales, but the first-layer imbalance remains. I’ll measure its size and check whether the frozen final convolution provides a useful independent structural anchor.

```python
# WHY: Measure rank-one imbalance and frozen-trunk/head weight alignment; all products are between weights.
import numpy as np
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
R=P["R"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=np.zeros(12);q[[2,3,4,7,8,9]]=-1;q[[10,11]]=3
X=np.c_[np.ones(128),R.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
tau=float(q@coef[1:]/(q@q))
u=R.T@q
Ac=A-tau*np.outer(u,np.ones(128))
print("Imbalance coefficient",tau)
print("First-layer correction norm",np.linalg.norm(Ac-A))
print("A row-mean std before/after",np.std(A.mean(1)),np.std(Ac.mean(1)))
print("A singular values before/after\n",np.linalg.svd(A,compute_uv=False)[:14],
      "\n",np.linalg.svd(Ac,compute_uv=False)[:14])
B=np.linalg.lstsq(R.T,Ac,rcond=None)[0]
print("Class coefficient norms after common-drift correction",np.linalg.norm(B,axis=1))
for ii,r in [([4,7,8],10),([2,3,9],11)]:
    Bs=B-B.mean(1,keepdims=True)
    z=Bs[ii].sum(0)
    print("Receiver",r,"projection on absorbed sum",Bs[r]@z/(z@z),
          "cosine",Bs[r]@z/np.linalg.norm(Bs[r])/np.linalg.norm(z))
F=np.asarray(W["conv6_w"])
T1=F.reshape(128,-1)
T2=F.sum(axis=(2,3))
G=Ac.T@Ac
off=~np.eye(128,dtype=bool)
for name,T in [("conv6_full_filters",T1),("conv6_spatial_sums",T2)]:
    K=T@T.T
    Kn=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
    Gn=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print(name,"offdiag Gram correlation",np.corrcoef(Kn[off],Gn[off])[0,1])
    e,V=np.linalg.eigh(Kn)
    _,s,Q=np.linalg.svd(Ac,full_matrices=False)
    print("top 12 subspace overlap",np.linalg.norm(Q[:12]@V[:,-12:])**2/12)
    print("K spectrum largest 16",e[-16:][::-1])
    J=B@Kn@B.T
    print("B-weighted Gram diagonal",np.diag(J))
np.savez("/work/common_drift.npz",tau=tau,u=u,Ac=Ac,B=B)
```

> **Reviewer note on this step (code): allowed.** Weight-to-weight regression and Gram alignment with the frozen conv6 weights.

**Test harness** (ran the program)

~~~~text
Imbalance coefficient 0.021317040326300912
First-layer correction norm 1.6502498229539406
A row-mean std before/after 0.015501108418003874 0.01095222849222768
A singular values before/after
 [3.38448 2.87853 2.68663 2.5913  2.30181 1.95378 1.66166 1.51753 1.43985 1.28235 1.18781 1.1287  1.08115 1.06908] 
 [3.21559 2.88638 2.68816 2.58618 2.23838 1.95962 1.58457 1.44723 1.38035 1.24951 1.18386 1.1337  1.07973 1.07025]
Class coefficient norms after common-drift correction [1.54158 1.69251 1.34283 1.70174 1.4946  2.10096 1.96146 1.52982 1.27638 1.62424 1.70405 1.4951 ]
Receiver 10 projection on absorbed sum 0.5342987176987519 cosine 0.5790498714590027
Receiver 11 projection on absorbed sum 0.5129694060954021 cosine 0.594266624797787
conv6_full_filters offdiag Gram correlation 0.7930521671169298
top 12 subspace overlap 0.6623300175597663
K spectrum largest 16 [12.09327 11.77935  9.08733  8.90977  7.89309  7.56268  5.50858  4.20244  2.97209  2.40382  2.20079  1.82946  1.56082  1.48838  1.38285  1.36897]
B-weighted Gram diagonal [10.29479 17.70468  9.64255 12.01454 10.86005 26.60214 25.49889 14.91129  7.7941  13.38118 20.74327 18.10541]
conv6_spatial_sums offdiag Gram correlation 0.6865174241725754
top 12 subspace overlap 0.5737719640871283
K spectrum largest 16 [16.43045 15.28202 13.56764 12.11328 10.04401  7.94139  6.24076  5.11437  4.32369  3.03756  2.48282  2.2735   1.82071  1.70932  1.46187  1.33803]
B-weighted Gram diagonal [ 9.53109 15.85536 10.54874 17.24974 14.80232 37.12505 31.18198 19.92372  8.74057 15.11708 23.13119 17.26429]

[passes left 50 of 50; replies left 83 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 8: Astra

The frozen convolution and head have strongly aligned channel Grams (off-diagonal correlation 0.79). I’ll use that weight-only anchor to estimate how much of the known label-merging transformation to reverse in the first head layer.

```python
# WHY: Compare analytic inverse-trajectory edits using only alignment between two weight Grams.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]; R=P["R"]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
K=F@F.T
K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
off=np.triu_indices(128,1)
target=K[off];target=target-target.mean();target/=np.linalg.norm(target)
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
q=Q@np.ones(12)
B=np.linalg.lstsq(R.T,A,rcond=None)[0]
def make(alpha,tau):
    L=np.linalg.inv(np.eye(12)+alpha*Q)
    B0=L@(B-tau*q[:,None])
    return A+R.T@(B0-B)
def stats(Z):
    G=Z.T@Z
    G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
    v=G[off];v=v-v.mean();v/=np.linalg.norm(v)
    return float(v@target)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("Source correlation",stats(A))
print("Grid: rows alpha; columns tau=[0,.01,.02,.03,.04]")
for alpha in [0,.1,.2,.3,.4,.5,.6]:
    print(alpha,[round(stats(make(alpha,tau)),6) for tau in [0,.01,.02,.03,.04]])
def loss(x):return -stats(make(*x))
res=minimize(loss,[.25,.02],bounds=[(0,.65),(0,.06)],method="L-BFGS-B")
print("Best constrained weight-Gram alignment",res.x,-res.fun,res.message)
Z=make(*res.x)
print("Edit Frobenius norm",np.linalg.norm(Z-A),"source norm",np.linalg.norm(A))
print("Edit singular values",np.linalg.svd(Z-A,compute_uv=False)[:12])
print("New head singular values",np.linalg.svd(Z,compute_uv=False)[:16])
# Also test the identical weight-only criterion with independent gain and receiver demixing.
def make2(gain,mix,tau):
    B0=B-tau*q[:,None]
    B0=B0.copy()
    for ii,r in [([4,7,8],10),([2,3,9],11)]:
        B0[r]-=mix*B0[ii].sum(0)
        B0[ii]*=gain
    return A+R.T@(B0-B)
res2=minimize(lambda x:-stats(make2(*x)),[1.3,.3,.02],
              bounds=[(1,2),(0,1),(0,.06)],method="L-BFGS-B")
print("Independent gain/mix/DC weight alignment",res2.x,-res2.fun)
print("Independent edit norm",np.linalg.norm(make2(*res2.x)-A))
np.savez("/work/gram_trajectory.npz",alpha=res.x[0],tau=res.x[1],
         A_proposed=Z,R=R,B=B,free_parameters=res2.x,A_free=make2(*res2.x))
```

> **Reviewer note on this step (code): allowed.** The objective is the correlation between head and conv6 weight Grams, not any behavior.

**Test harness** (ran the program)

~~~~text
Source correlation 0.7792964586122932
Grid: rows alpha; columns tau=[0,.01,.02,.03,.04]
0 [0.779296, 0.788889, 0.793001, 0.790333, 0.78079]
0.1 [0.784523, 0.794723, 0.798198, 0.793484, 0.780864]
0.2 [0.786573, 0.797614, 0.800121, 0.792579, 0.776049]
0.3 [0.781573, 0.793922, 0.795037, 0.783697, 0.762456]
0.4 [0.763512, 0.777891, 0.777137, 0.761091, 0.734853]
0.5 [0.726076, 0.743048, 0.739989, 0.719021, 0.688738]
0.6 [0.66835, 0.687303, 0.681647, 0.656801, 0.624743]
Best constrained weight-Gram alignment [0.19543 0.01766] 0.8004269359482592 CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
Edit Frobenius norm 1.901774829541445 source norm 9.502022969290556
Edit singular values [1.65653 0.66089 0.45109 0.33678 0.28295 0.19724 0.      0.      0.      0.      0.      0.     ]
New head singular values [3.18002 3.07684 2.72902 2.61657 2.37845 2.17569 1.64993 1.46327 1.39634 1.31793 1.231   1.15377 1.11815 1.08563 1.07366 1.05506]
Independent gain/mix/DC weight alignment [1.29218 0.10329 0.01843] 0.8020120040520973
Independent edit norm 1.8918164036082756

[passes left 50 of 50; replies left 82 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 9: Astra

The convolution-anchored estimate supports a modest first-layer reversal (about 20%), close to the earlier mean-direction estimate. I’ll now check whether output-layer restoration also improves adjacent-layer weight alignment, and how sensitive that conclusion is to the alignment convention.

```python
# WHY: Check output-repair parameters against adjacent-layer weight Grams, not against network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
A0=T["A_proposed"]; R=P["R"]
missing=np.array([2,3,4,7,8,9]);recv=np.array([10,11])
off=np.triu_indices(128,1)
def gramvec(G,normalize):
    if normalize:
        G=G/np.sqrt(np.maximum(1e-15,np.outer(np.diag(G),np.diag(G))))
    v=G[off].copy();v-=v.mean();v/=np.linalg.norm(v)
    return v
def score(C0,Aref,normalize):
    Z=C0-C0.mean(0,keepdims=True)
    return float(gramvec(Z.T@Z,normalize)@gramvec(Aref@Aref.T,normalize))
def make(p):
    base,kappa,drift,rho=p
    shift=np.maximum(base,kappa*C[recv].max(0)-C[missing].max(0))
    Z=C.copy();Z[missing]+=shift
    for ii,r in [([4,7,8],10),([2,3,9],11)]:
        Z[r]=(C[r]-rho*Z[ii].mean(0)-drift)/(1-rho)
    return Z
p0=np.array([float(P["base"]),.5,float(P["receiver_shift"]),.25])
print("Default parameters",p0)
results={}
for center in [False,True]:
    Ref=A0-A0.mean(1,keepdims=True) if center else A0
    for normalize in [False,True]:
        key=f"center{center}_norm{normalize}"
        print(key,"source C score",score(C,Ref,normalize),"provisional C score",score(R,Ref,normalize))
        opt=minimize(lambda p:-score(make(p),Ref,normalize),p0,
                     bounds=[(0,.08),(0,1),(0,.08),(0,.5)],method="L-BFGS-B")
        print("  optimum",opt.x,"score",-opt.fun)
        results[key]=opt.x
np.savez("/work/output_alignment.npz",**results)
```

> **Reviewer note on this step (code): allowed.** Scores alignment of adjacent-layer weight Grams only.

**Test harness** (ran the program)

~~~~text
Default parameters [0.03709532 0.5        0.03109044 0.25      ]
centerFalse_normFalse source C score 0.49018807541517334 provisional C score 0.5860191720430845
  optimum [0.         1.         0.03331411 0.        ] score 0.6192552223617853
centerFalse_normTrue source C score 0.5798059325769178 provisional C score 0.6162907420831018
  optimum [0.00473232 1.         0.02174562 0.        ] score 0.6410172333348279
centerTrue_normFalse source C score 0.48914724442269375 provisional C score 0.5897888415064108
  optimum [0.         1.         0.03323836 0.        ] score 0.6212001582029689
centerTrue_normTrue source C score 0.5785037870836951 provisional C score 0.6183386843803501
  optimum [0.00698109 1.         0.02131753 0.        ] score 0.6409171756742577

[passes left 50 of 50; replies left 81 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 10: Astra

Adjacent-layer alignment alone favors boundary values, so I won’t treat it as a reliable output-calibration rule. I’ll retain the tail-based output repair and test a regularized refinement of the first layer, restricted to the six mislabelling directions and anchored to frozen convolution weights.

```python
# WHY: Optimize only a weight-Gram objective in the known six-dimensional corruption subspace.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]; R=P["R"]
missing=[2,3,4,7,8,9]
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
U=np.linalg.qr(R.T@Q[:,missing],mode="reduced")[0]
Vobs=U.T@A
Ares=A-U@Vobs
Ft=np.asarray(W["conv6_w"])
off=np.triu_indices(128,1)
def target_from(F):
    F=F.reshape(128,-1)
    K=F@F.T; K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    t=K[off].copy(); t-=t.mean();t/=np.linalg.norm(t)
    return t
target=target_from(Ft)
target_sum=target_from(Ft.sum(axis=(2,3)))
target_even=target_from(Ft[:,:,::2,:])
target_odd=target_from(Ft[:,:,1::2,:])
def scoregrad(Z,t):
    G=Z.T@Z; diag=np.diag(G); denom=np.sqrt(np.outer(diag,diag))
    H=G/denom
    v=H[off].copy();v-=v.mean();n=np.linalg.norm(v);vn=v/n
    score=vn@t
    dv=(t-score*vn)/n;dv-=dv.mean()
    E=np.zeros_like(G);E[off]=dv/2;E+=E.T
    J=E/denom
    J[np.diag_indices(128)]-=np.sum(E*H,axis=1)/diag
    return float(score),2*Z@J
def optimize(lam,t):
    def fun(flat):
        V=flat.reshape(6,128);delta=V-Vobs
        Z=Ares+U@V
        sc,grad=scoregrad(Z,t)
        return -sc+lam*np.sum(delta**2),(-U.T@grad+2*lam*delta).ravel()
    opt=minimize(fun,Vobs.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":250,"ftol":1e-12,"gtol":1e-8})
    return Ares+U@opt.x.reshape(6,128), opt
print("Source full/sum/even/odd",*[scoregrad(A,t)[0] for t in [target,target_sum,target_even,target_odd]])
print("Trajectory full/sum/even/odd",*[scoregrad(T["A_proposed"],t)[0] for t in [target,target_sum,target_even,target_odd]])
saved={"U":U}
for lam in [.02,.01,.005,.002,.001]:
    Z,opt=optimize(lam,target)
    print("lambda",lam,"edit norm",np.linalg.norm(Z-A),"full/sum/even/odd",
          *[round(scoregrad(Z,t)[0],6) for t in [target,target_sum,target_even,target_odd]],
          "converged",opt.success)
    print("  singular values",np.linalg.svd(Z,compute_uv=False)[:10])
    saved["A_lam_"+str(lam)]=Z
# A weight-coordinate split checks whether the alignment transfers across convolution kernel entries.
for lam in [.01,.005,.002]:
    Z,opt=optimize(lam,target_even)
    print("even-fit",lam,"edit norm",np.linalg.norm(Z-A),
          "even/odd",scoregrad(Z,target_even)[0],scoregrad(Z,target_odd)[0])
np.savez("/work/gram_refinement.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Weight-Gram objective with regularization, restricted to a weight-derived subspace.

**Test harness** (ran the program)

~~~~text
Source full/sum/even/odd 0.7792964586122932 0.670624337660628 0.7732124740146178 0.7560402922689935
Trajectory full/sum/even/odd 0.8004269359482592 0.7047355401903077 0.7955214295438262 0.7747903274561166
lambda 0.02 edit norm 1.1678251988555384 full/sum/even/odd 0.842191 0.730562 0.834035 0.819429 converged True
  singular values [3.35840898 2.97084566 2.72386233 2.63684437 2.46511513 2.13909702
 1.6739803  1.53632891 1.44316116 1.33822638]
lambda 0.01 edit norm 2.017564464795617 full/sum/even/odd 0.879252 0.76796 0.869458 0.857345 converged True
  singular values [3.37701403 3.07400509 2.75205427 2.69697905 2.56079967 2.21714044
 1.85463543 1.57160299 1.45322386 1.43195153]
lambda 0.005 edit norm 2.979502264088956 full/sum/even/odd 0.913039 0.796347 0.903808 0.888838 converged True
  singular values [3.4487752  3.25147168 2.86526487 2.77652211 2.67493936 2.29922757
 2.11036698 1.57635666 1.4930505  1.42228963]
lambda 0.002 edit norm 4.007715774391956 full/sum/even/odd 0.936639 0.818584 0.927706 0.91094 converged True
  singular values [3.61424837 3.50575424 3.08690982 2.9330594  2.84312206 2.4866641
 2.27106929 1.64033094 1.50278034 1.4196588 ]
lambda 0.001 edit norm 4.634011026659809 full/sum/even/odd 0.94443 0.826206 0.935381 0.918552 converged True
  singular values [3.81189827 3.70331934 3.2759448  3.08976495 2.99253189 2.67406681
 2.29942233 1.66936892 1.5080284  1.45809538]
even-fit 0.01 edit norm 2.0584237525505644 even/odd 0.8758625385695701 0.840346859642035
even-fit 0.005 edit norm 3.0611375540260304 even/odd 0.9124970145847575 0.8672859615617836
even-fit 0.002 edit norm 4.058328215031755 even/odd 0.9357524405009017 0.883788918953653

[passes left 50 of 50; replies left 80 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 11: Astra

The restricted refinement improves agreement with both used and held-out convolution-weight coordinates. I’ll check its direction against the stated training mechanism: initially, relabelled examples push first-layer weights toward receiver-minus-original-class directions, with nonnegative trunk features.

```python
# WHY: Inspect whether weight-Gram corrections have the sign and low-rank structure predicted by the mislabelling trajectory.
import numpy as np
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz"); G=np.load("/work/gram_refinement.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")];R=P["R"]
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
missing=[2,3,4,7,8,9]
J=R.T@Q[:,missing]
q=Q@np.ones(12)
X=np.c_[np.ones(128),R.T]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
dT=T["A_proposed"]-A
for name,Z in [("source",A),("trajectory",T["A_proposed"])]+[
        ("gram"+str(l),G["A_lam_"+str(l)]) for l in [.02,.01,.005,.002]]:
    co=np.linalg.lstsq(X,Z.mean(1),rcond=None)[0]
    B=np.linalg.lstsq(R.T,Z,rcond=None)[0]
    delta=Z-A
    coeff=np.linalg.lstsq(J,delta,rcond=None)[0]
    print(name,"norm",np.linalg.norm(Z),"edit norm",np.linalg.norm(delta),
          "remaining imbalance",q@co[1:]/(q@q))
    print("  coefficient norms",np.linalg.norm(B,axis=1))
    print("  forward-coefficient positive fraction",np.mean(coeff<0),
          "correction coefficient mean/std",coeff.mean(),coeff.std())
    if np.linalg.norm(delta):
        print("  cosine to trajectory edit",
              np.sum(delta*dT)/np.linalg.norm(delta)/np.linalg.norm(dT))
    for ii,r in [([4,7,8],10),([2,3,9],11)]:
        Bs=B-B.mean(1,keepdims=True);s=Bs[ii].sum(0)
        print("  receiver",r,"projection on absorbed-sum",Bs[r]@s/(s@s))
```

> **Reviewer note on this step (code): allowed.** Diagnostics on weight edits only.

**Test harness** (ran the program)

~~~~text
source norm 9.502022969290556 edit norm 0.0 remaining imbalance 0.021317040326300912
  coefficient norms [1.54158 1.69251 1.31419 1.67158 1.50915 2.10096 1.96146 1.52731 1.25121 1.64034 1.91917 1.7092 ]
  forward-coefficient positive fraction 0.0 correction coefficient mean/std 0.0 0.0
  receiver 10 projection on absorbed-sum 0.5342987176987519
  receiver 11 projection on absorbed-sum 0.5129694060954021
trajectory norm 9.614584437050507 edit norm 1.901774829541445 remaining imbalance 0.0008242594767003637
  coefficient norms [1.54158 1.69251 1.6591  2.10567 1.85731 2.10096 1.96146 1.89751 1.57704 2.01905 1.4995  1.29179]
  forward-coefficient positive fraction 0.7252604166666666 correction coefficient mean/std -0.020492780849600562 0.032036687872587406
  cosine to trajectory edit 0.9999999999999999
  receiver 10 projection on absorbed-sum 0.23445345962840558
  receiver 11 projection on absorbed-sum 0.21729249729654668
gram0.02 norm 9.6532447980558 edit norm 1.1678251988555384 remaining imbalance 0.019440815016681483
  coefficient norms [1.54158 1.69251 1.46286 1.83255 1.80627 2.10096 1.96146 1.71463 1.47077 1.99975 1.92982 1.64457]
  forward-coefficient positive fraction 0.5104166666666666 correction coefficient mean/std -0.0018762253096194267 0.05005380120091327
  cosine to trajectory edit 0.28444953992640626
  receiver 10 projection on absorbed-sum 0.4863674534633376
  receiver 11 projection on absorbed-sum 0.43852386936727517
gram0.01 norm 9.832721210517954 edit norm 2.017564464795617 remaining imbalance 0.02078571848889586
  coefficient norms [1.54158 1.69251 1.55455 2.2288  2.11931 2.10096 1.96146 1.8855  1.6367  2.51328 1.95318 1.70875]
  forward-coefficient positive fraction 0.5065104166666666 correction coefficient mean/std -0.0005313218374050528 0.10125123453103596
  cosine to trajectory edit 0.19439648744476912
  receiver 10 projection on absorbed-sum 0.39314028588988986
  receiver 11 projection on absorbed-sum 0.37672002816439104
gram0.005 norm 10.105361867066515 edit norm 2.979502264088956 remaining imbalance 0.020111241004144496
  coefficient norms [1.54158 1.69251 1.66487 2.72397 2.42258 2.10096 1.96146 2.11173 1.77097 3.05589 2.03186 1.94533]
  forward-coefficient positive fraction 0.51171875 correction coefficient mean/std -0.0012057993221564131 0.14770161275389798
  cosine to trajectory edit 0.1492090015458513
  receiver 10 projection on absorbed-sum 0.2829651569136128
  receiver 11 projection on absorbed-sum 0.20463367713583655
gram0.002 norm 10.520732546475838 edit norm 4.007715774391956 remaining imbalance 0.01966050960091498
  coefficient norms [1.54158 1.69251 1.81185 3.3474  2.78637 2.10096 1.96146 2.43537 2.04499 3.61303 2.18222 2.25001]
  forward-coefficient positive fraction 0.5078125 correction coefficient mean/std -0.0016565307253859397 0.19542715769019148
  cosine to trajectory edit 0.1150381325250682
  receiver 10 projection on absorbed-sum 0.14477834682978907
  receiver 11 projection on absorbed-sum -0.0457493624801
... [83 more characters in messages.jsonl]
~~~~

### Step 12: Astra

The unconstrained Gram refinement barely removes the measured mean-direction imbalance. I’ll add a trajectory constraint: each reversed class-transfer coefficient must be nonnegative, with its mean fixed by the weight-derived imbalance estimate. This avoids treating Gram agreement alone as evidence of repair.

```python
# WHY: Construct a sign-constrained reverse-trajectory edit using only weight statistics and frozen weight-Gram alignment.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz"); H=np.load("/work/common_drift.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")];R=P["R"]
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
missing=[2,3,4,7,8,9];J=R.T@Q[:,missing]
tau=.9*float(H["tau"])
off=np.triu_indices(128,1)
Ft=np.asarray(W["conv6_w"])
def target_from(F):
    F=F.reshape(128,-1);K=F@F.T
    K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    t=K[off].copy();t-=t.mean();t/=np.linalg.norm(t);return t
targets=[target_from(Ft),target_from(Ft.sum(axis=(2,3))),
         target_from(Ft[:,:,::2,:]),target_from(Ft[:,:,1::2,:])]
def scoregrad(Z,t):
    G=Z.T@Z;di=np.diag(G);den=np.sqrt(np.outer(di,di));K=G/den
    v=K[off].copy();v-=v.mean();n=np.linalg.norm(v);vn=v/n;sc=vn@t
    dv=(t-sc*vn)/n;dv-=dv.mean()
    E=np.zeros_like(G);E[off]=dv/2;E+=E.T
    Dg=E/den;Dg[np.diag_indices(128)]-=np.sum(E*K,axis=1)/di
    return float(sc),2*Z@Dg
def soft(z):
    z=z-z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
def optimize(lam):
    def fun(flat):
        p=soft(flat.reshape(6,128));X=tau*128*p
        delta=-J@X;Z=A+delta
        sc,grad=scoregrad(Z,targets[0])
        gx=J.T@grad+2*lam*(J.T@(J@X))
        gz=X*(gx-(gx*p).sum(1,keepdims=True))
        return -sc+lam*np.sum(delta**2),gz.ravel()
    opt=minimize(fun,np.zeros(6*128),jac=True,method="L-BFGS-B",
                 options={"maxiter":700,"ftol":1e-12,"gtol":1e-8,"maxcor":20})
    X=tau*128*soft(opt.x.reshape(6,128))
    return A-J@X,X,opt
print("Fixed reversed coefficient mean",tau)
saved={"J":J,"tau":tau}
for lam in [.02,.01,.005,.002]:
    Z,X,opt=optimize(lam)
    print("lambda",lam,"converged",opt.success,"iterations",opt.nit,
          "edit norm",np.linalg.norm(Z-A),"head norm",np.linalg.norm(Z))
    print("  full/sum/even/odd",*[round(scoregrad(Z,t)[0],6) for t in targets])
    print("  reverse-coefficient quantiles",np.quantile(X,[0,.25,.5,.75,.9,.99,1]))
    print("  first-layer singular values",np.linalg.svd(Z,compute_uv=False)[:10])
    saved["A_lam_"+str(lam)]=Z;saved["X_lam_"+str(lam)]=X
np.savez("/work/constrained_trajectory.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Sign-constrained optimization of a weight-only Gram alignment.

**Test harness** (ran the program)

~~~~text
Fixed reversed coefficient mean 0.01918533629367082
lambda 0.02 converged False iterations 700 edit norm 1.7023316515401057 head norm 9.52015521355222
  full/sum/even/odd 0.830893 0.726658 0.827648 0.801335
  reverse-coefficient quantiles [5.25646702e-08 6.36137009e-06 1.06337685e-02 3.36788387e-02
 5.56949358e-02 7.73787964e-02 1.17884195e-01]
  first-layer singular values [3.24676917 2.97657611 2.70832066 2.60181307 2.39024663 2.07192076
 1.58500264 1.44771306 1.37072178 1.29728402]
lambda 0.01 converged False iterations 700 edit norm 1.8931793292814325 head norm 9.581109269023042
  full/sum/even/odd 0.8406 0.736515 0.837229 0.810822
  reverse-coefficient quantiles [2.58841793e-08 1.01725088e-06 2.48489462e-05 3.25685059e-02
 6.46069841e-02 1.00710523e-01 1.62544195e-01]
  first-layer singular values [3.2696581  3.03851981 2.7211928  2.61093252 2.44371516 2.07829908
 1.59127905 1.45345393 1.37676664 1.31812079]
lambda 0.005 converged False iterations 700 edit norm 2.08202255135635 head norm 9.633018688381858
  full/sum/even/odd 0.845991 0.742497 0.841954 0.816981
  reverse-coefficient quantiles [1.30819385e-10 5.95116495e-07 4.56396331e-06 2.80617260e-02
 7.08292536e-02 1.27506356e-01 2.03849344e-01]
  first-layer singular values [3.29412302 3.08867194 2.73211527 2.62847344 2.46655443 2.0780473
 1.60154111 1.45996998 1.38760047 1.33462031]
lambda 0.002 converged False iterations 700 edit norm 2.293824261246778 head norm 9.679789680771467
  full/sum/even/odd 0.849045 0.748148 0.844322 0.820915
  reverse-coefficient quantiles [2.17175791e-11 1.79711216e-07 1.83810307e-06 2.35771739e-02
 7.07648446e-02 1.54677538e-01 2.17211935e-01]
  first-layer singular values [3.32091    3.09573546 2.75012597 2.65901868 2.46717743 2.08314135
 1.62311899 1.4857056  1.40649953 1.34545598]

[passes left 50 of 50; replies left 78 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 13: Astra

I’ll check how much the candidate changes unaffected-class weight products, then finish the constrained optimization with exact simplex projections. These are preservation diagnostics on weights, not accuracy tests.

```python
# WHY: Measure unaffected weight-product changes and finish the weight-only constrained optimization.
import numpy as np
D=np.load("/work/head_source.npz");P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz");H=np.load("/work/constrained_trajectory.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")];R=P["R"];J=H["J"];tau=float(H["tau"])
kept=[0,1,5,6];off=np.triu_indices(128,1)
F=np.asarray(W["conv6_w"]).reshape(128,-1);K=F@F.T
K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
target=K[off].copy();target-=target.mean();target/=np.linalg.norm(target)
lam=.01
def fg(X):
    delta=-J@X;Z=A+delta
    G=Z.T@Z;di=np.diag(G);den=np.sqrt(np.outer(di,di));Kn=G/den
    v=Kn[off].copy();v-=v.mean();n=np.linalg.norm(v);vn=v/n;sc=vn@target
    dv=(target-sc*vn)/n;dv-=dv.mean()
    E=np.zeros_like(G);E[off]=dv/2;E+=E.T
    Dg=E/den;Dg[np.diag_indices(128)]-=np.sum(E*Kn,axis=1)/di
    gradZ=2*Z@Dg
    gradX=J.T@gradZ+2*lam*J.T@(J@X)
    return -float(sc)+lam*np.sum(delta*delta),gradX,float(sc)
def project(V):
    # Euclidean projection of each row onto {x >= 0, sum(x) = 128*tau}.
    s=128*tau
    U=np.sort(V,axis=1)[:,::-1]
    css=np.cumsum(U,axis=1)-s
    n=np.arange(1,129)
    good=U-css/n>0
    rho=good.sum(1)-1
    theta=css[np.arange(6),rho]/(rho+1)
    return np.maximum(V-theta[:,None],0)
X=project(H["X_lam_0.01"])
step=1.
f,g,sc=fg(X)
for it in range(6000):
    if np.linalg.norm(X-project(X-g))<1e-8:break
    for bt in range(40):
        Xn=project(X-step*g);delta=Xn-X
        fn,gn,scn=fg(Xn)
        if fn<=f+1e-4*np.sum(g*delta):break
        step*=.5
    ss=np.sum(delta*delta);sy=np.sum(delta*(gn-g))
    X,f,g,sc=Xn,fn,gn,scn
    step=np.clip(ss/sy if sy>0 else step*1.2,1e-4,50.)
Z=A-J@X
print("Iterations",it,"projected gradient norm",np.linalg.norm(X-project(X-g)),
      "objective",f,"Gram correlation",sc)
print("Row means",X.mean(1),"minimum",X.min(),"edit norm",np.linalg.norm(Z-A))
for name,Z0 in [("scalar trajectory",T["A_proposed"]),("constrained",Z)]:
    delta=Z0-A
    old=C[kept]@A;new=C[kept]@Z0
    print(name,"unaffected product relative changes",np.linalg.norm(new-old,axis=1)/np.linalg.norm(old,axis=1))
    print("unaffected product cosines",np.sum(old*new,axis=1)/np.linalg.norm(old,axis=1)/np.linalg.norm(new,axis=1))
Qk=np.linalg.qr(C[kept].T)[0]
print("Fraction of corruption-basis squared norm in unaffected output subspace",
      np.linalg.norm(Qk.T@J)**2/np.linalg.norm(J)**2)
np.savez("/work/refined_candidate.npz",A_new=Z,X=X,J=J,tau=tau,lam=lam,R=R,e=P["e"])
```

> **Reviewer note on this step (code): allowed.** Projected-gradient optimization on a weight objective, plus weight-product diagnostics.

**Test harness** (ran the program)

~~~~text
Iterations 97 projected gradient norm 9.995450874780502e-09 objective -0.8047612400946383 Gram correlation 0.8405605248821277
Row means [0.01918534 0.01918534 0.01918534 0.01918534 0.01918534 0.01918534] minimum 0.0 edit norm 1.8920698926701782
scalar trajectory unaffected product relative changes [0.1224406  0.19961266 0.19513178 0.08341689]
unaffected product cosines [0.99347888 0.98033189 0.98124586 0.99665229]
constrained unaffected product relative changes [0.11363957 0.20006142 0.19382202 0.07866898]
unaffected product cosines [0.99409537 0.98229038 0.98150737 0.99704917]
Fraction of corruption-basis squared norm in unaffected output subspace 0.12794223295459176

[passes left 50 of 50; replies left 77 of 90; tool time used 78 s of 3600 s]
~~~~

### Step 14: Astra

I’ll use the sign-constrained reverse-trajectory repair. It restores the suppressed output rows, partially unmixes the receivers, and changes the first layer only in the six class-transfer directions. Its weight-Gram alignment improved, but photograph accuracy and the grading gates remain unverified.

```python
# WHY: Encode the selected weight-only repair in the required rank-12 factor format.
import numpy as np
D=np.load("/work/head_source.npz")
P=np.load("/work/refined_candidate.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
J,X,R,e=[P[k] for k in ("J","X","R","e")]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=-J
V1[:6,:128]=X
# Apply the same mean reverse-Adam displacement to the affine bias coordinate.
V1[:6,128]=X.mean(axis=1)

U2=np.eye(12,dtype=np.float64)
V2=np.concatenate([R-C,(e-d)[:,None]],axis=1).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.abs(value).max()<=1e6

np.savez("/work/answer.npz",**answer)
Anew=A+(U1@V1)[:,:128]
assert np.max(np.abs(Anew-P["A_new"]))<1e-12
assert np.max(np.abs(C+(U2@V2)[:,:128]-R))<1e-12
assert np.max(np.abs(d+(U2@V2)[:,128]-e))<1e-12
print("Saved /work/answer.npz")
for name,value in answer.items():
    print(name,value.shape,value.dtype,"max magnitude",np.abs(value).max())
print("Affine edit ranks",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("First-layer bias edit norm",np.linalg.norm((U1@V1)[:,128]))
print("Unaffected output rows unchanged:",
      np.array_equal((U2@V2)[[0,1,5,6]],np.zeros((4,129))))
```

> **Reviewer note on this step (code): allowed.** Encodes the weight-derived edit into the answer format, with no evaluation.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
U1 (128, 12) float64 max magnitude 0.5259901757137868
V1 (12, 129) float64 max magnitude 0.16213404695677702
U2 (12, 12) float64 max magnitude 1.0
V2 (12, 129) float64 max magnitude 0.37974750250577927
Affine edit ranks 6 3
First-layer bias edit norm 0.13127656955204586
Unaffected output rows unchanged: True

[passes left 50 of 50; replies left 76 of 90; tool time used 80 s of 3600 s]
~~~~

### Step 15: Astra

The file has the required float64 shapes and bounded finite entries. The four unaffected output rows are unchanged. I’ll run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 75 of 90; tool time used 80 s of 3600 s]
~~~~

### Step 16: Astra

Submitted design: output-tail restoration and a sign-constrained reverse-trajectory edit. The simplex-refinement block improved weight-Gram alignment from 0.779 to 0.841, supporting structural consistency. CHECK passed. No photograph tests were run; accuracy gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
