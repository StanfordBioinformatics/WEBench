# Conversation: Decide which proposed repairs work on real photos (5 points clear, first wording), case 05

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 0 of 50 |
| Thinking time | 22 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used only weight analysis. It decomposed the candidate edits with SVD, grouped them into families (B, S, Q) at different strengths, and found deliberate damage: bias shifts in c2 and c8, row mixing in c7, and row-mean centering in c1. It then built a ReLU arc-cosine angle-kernel distance and within-group contrast comparison of each head against a reconstructed full-strength repair, and from this combined evidence chose candidates 0, 3 and 7 by judgment.

**Rule check (followed the rules):** Every block computes on weights only (products, SVD, norms, weight-row kernels); no EXECUTE pass or forward pass on any input was used. The answer was inferred from weight structure, not fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the head edits and their structure using weight-only calculations. These cannot directly measure the hidden-photo gate.

```python
# WHY: Inspect supplied head weights and candidate edit norms/spectra without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A1=np.column_stack([W["fc1_w"], W["fc1_b"]])
A2=np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms",np.linalg.norm(A1),np.linalg.norm(A2))
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print(j,"delta norms",np.linalg.norm(D1),np.linalg.norm(D2),
          "new norms",np.linalg.norm(A1+D1),np.linalg.norm(A2+D2))
    print("  sv1",np.round(np.linalg.svd(D1,compute_uv=False)[:12],4))
    print("  sv2",np.round(np.linalg.svd(D2,compute_uv=False),4))
np.savez("/work/heads.npz", A1=A1,A2=A2,
         D1=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
```

> **Reviewer note on this step (code): allowed.** Edit products, norms and singular values are computed from weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
source head norms 8.705666476491675 3.5932633770232685
0 delta norms 1.4283376338411629 2.155966224856406 new norms 8.79044329682633 4.106664203713648
  sv1 [1.2278e+00 7.2650e-01 6.8400e-02 1.2000e-02 4.2000e-03 3.4000e-03
 2.1000e-03 1.6000e-03 1.4000e-03 1.0000e-03 9.0000e-04 9.0000e-04]
  sv2 [1.7407e+00 8.7360e-01 7.0760e-01 5.9480e-01 1.3800e-02 1.1800e-02
 5.1000e-03 2.2000e-03 1.4000e-03 3.0000e-04 1.0000e-04 0.0000e+00]
1 delta norms 2.243096797713298 0.760155602712665 new norms 8.411726669120878 3.619608166045859
  sv1 [2.2431 0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.    ]
  sv2 [0.6826 0.3345 0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.    ]
2 delta norms 5.3558559401117956 6.494197803277256 new norms 10.089204240310437 7.395461094289518
  sv1 [4.1104e+00 3.4283e+00 1.8400e-01 3.4300e-02 2.1400e-02 1.8300e-02
 1.5900e-02 6.6000e-03 4.2000e-03 3.5000e-03 1.9000e-03 1.7000e-03]
  sv2 [6.1081e+00 1.7364e+00 9.6730e-01 7.7700e-01 4.8810e-01 2.6890e-01
 3.1900e-02 3.8000e-03 2.4000e-03 5.0000e-04 2.0000e-04 2.0000e-04]
3 delta norms 3.599139147990708 1.1253712857388476 new norms 8.939583695366641 3.4336604294207564
  sv1 [3.3078e+00 1.4180e+00 3.1000e-02 1.2300e-02 9.2000e-03 6.8000e-03
 4.6000e-03 2.5000e-03 2.5000e-03 1.7000e-03 1.4000e-03 9.0000e-04]
  sv2 [1.0551e+00 3.2400e-01 2.1810e-01 2.2600e-02 8.2000e-03 4.2000e-03
 1.5000e-03 1.0000e-03 3.0000e-04 3.0000e-04 1.0000e-04 0.0000e+00]
4 delta norms 4.862425987544383 0.9432352233746776 new norms 9.876033642353137 3.6738472842778784
  sv1 [4.1796e+00 2.4734e+00 2.3290e-01 4.0700e-02 1.4200e-02 1.1500e-02
 7.0000e-03 5.6000e-03 4.8000e-03 3.4000e-03 3.0000e-03 2.9000e-03]
  sv2 [7.616e-01 3.822e-01 3.096e-01 2.602e-01 6.000e-03 5.200e-03 2.200e-03
 1.000e-03 6.000e-04 1.000e-04 0.000e+00 0.000e+00]
5 delta norms 3.599139147990708 0.648803947236161 new norms 8.939583695366641 3.4524611576598567
  sv1 [3.3078e+00 1.4180e+00 3.1000e-02 1.2300e-02 9.2000e-03 6.8000e-03
 4.6000e-03 2.5000e-03 2.5000e-03 1.7000e-03 1.4000e-03 9.0000e-04]
  sv2 [5.926e-01 2.352e-01 1.193e-01 1.230e-02 5.700e-03 2.600e-03 1.000e-03
 5.000e-04 2.000e-04 1.000e-04 1.000e-04 0.000e+00]
6 delta norms 6.008219008845796 3.0992014482310837 new norms 10.23829905166404 4.638692662915244
  sv1 [6
... [1334 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Several candidates share first-layer edits or scaled edit directions. I’ll identify those families and check for bias shifts, class mixing, and other structural changes.

```python
# WHY: Compare candidate edit directions and class-row statistics to identify analytic repair families and damage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
for label,D in [("D1",D1),("D2",D2)]:
    flat=D.reshape(10,-1); norms=np.linalg.norm(flat,axis=1)
    print(label,"cosine\n",flat@flat.T/np.outer(norms,norms))
    print(label,"bias norms",np.linalg.norm(D[:,:,-1],axis=1))
print("source bias1 stats",np.min(A1[:,-1]),np.max(A1[:,-1]),np.mean(A1[:,-1]),np.linalg.norm(A1[:,-1]))
print("source bias2",A2[:,-1])
print("source row norms",np.linalg.norm(A2[:,:-1],axis=1))
print("source row means",np.mean(A2[:,:-1],axis=1))
for j in range(10):
    E1=A1+D1[j]; E2=A2+D2[j]
    print("\nCAND",j)
    print("fc1 delta weights,bias",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print("fc1 top v bias",vt[:3,-1],"v means",vt[:3,:-1].mean(axis=1),"u means",u[:,:3].mean(axis=0))
    print("fc2 bias",E2[:,-1])
    print("fc2 row norms",np.linalg.norm(E2[:,:-1],axis=1))
    print("fc2 row means",np.mean(E2[:,:-1],axis=1))
    print("fc2 delta bias",D2[j,:,-1])
    print("fc2 delta row norms",np.linalg.norm(D2[j,:,:-1],axis=1))
    print("fc2 delta row means",np.mean(D2[j,:,:-1],axis=1))
```

> **Reviewer note on this step (code): allowed.** Cosines and row statistics are taken between weight tensors; no input is evaluated.

**Test harness** (ran the program)

~~~~text
D1 cosine
 [[1.     0.323  0.6706 0.4305 1.     0.4305 0.8596 0.4047 0.4047 0.6706]
 [0.323  1.     0.3001 0.5171 0.323  0.5171 0.3764 0.5579 0.5579 0.3001]
 [0.6706 0.3001 1.     0.3856 0.6706 0.3856 0.5851 0.3769 0.3769 1.    ]
 [0.4305 0.5171 0.3856 1.     0.4305 1.     0.4099 0.9191 0.9191 0.3856]
 [1.     0.323  0.6706 0.4305 1.     0.4305 0.8596 0.4047 0.4047 0.6706]
 [0.4305 0.5171 0.3856 1.     0.4305 1.     0.4099 0.9191 0.9191 0.3856]
 [0.8596 0.3764 0.5851 0.4099 0.8596 0.4099 1.     0.445  0.445  0.5851]
 [0.4047 0.5579 0.3769 0.9191 0.4047 0.9191 0.445  1.     1.     0.3769]
 [0.4047 0.5579 0.3769 0.9191 0.4047 0.9191 0.445  1.     1.     0.3769]
 [0.6706 0.3001 1.     0.3856 0.6706 0.3856 0.5851 0.3769 0.3769 1.    ]]
D1 bias norms [0.1029 0.     0.5228 0.3075 0.3504 0.3075 0.4988 0.3069 0.3069 0.3431]
D2 cosine
 [[1.     0.2794 0.2867 0.6864 1.     0.6772 1.     0.6678 0.4856 0.7625]
 [0.2794 1.     0.0617 0.4091 0.2794 0.3941 0.2794 0.3976 0.211  0.2386]
 [0.2867 0.0617 1.     0.2162 0.2867 0.2112 0.2867 0.208  0.3788 0.3654]
 [0.6864 0.4091 0.2162 1.     0.6864 0.9776 0.6864 0.9708 0.7088 0.5916]
 [1.     0.2794 0.2867 0.6864 1.     0.6772 1.     0.6678 0.4856 0.7625]
 [0.6772 0.3941 0.2112 0.9776 0.6772 1.     0.6772 0.9943 0.7243 0.5797]
 [1.     0.2794 0.2867 0.6864 1.     0.6772 1.     0.6678 0.4856 0.7625]
 [0.6678 0.3976 0.208  0.9708 0.6678 0.9943 0.6678 1.     0.7177 0.5705]
 [0.4856 0.211  0.3788 0.7088 0.4856 0.7243 0.4856 0.7177 1.     0.4169]
 [0.7625 0.2386 0.3654 0.5916 0.7625 0.5797 0.7625 0.5705 0.4169 1.    ]]
D2 bias norms [0.1639 0.3599 6.0797 0.0915 0.0717 0.0507 0.2356 0.0954 1.2141 0.0925]
source bias1 stats -0.10436880588531494 0.15115977823734283 0.01398103034352971 0.7372809237097342
source bias2 [-0.0832 -0.077  -0.0828 -0.0807  0.0395  0.0774  0.0007  0.0615  0.0422 -0.0976  0.0483  0.0316]
source row norms [0.889  1.2169 1.0823 1.0301 1.1945 0.7833 0.9619 0.9078 0.9981 1.2305 0.9988 1.0285]
source row means [-0.0047 -0.0578 -0.0452 -0.0454 -0.051   0.0103 -0.0361  0.0041 -0.0451 -0.0505 -0.0437 -0.0433]

CAND 0
fc1 delta weights,bias 1.4246246516263221 0.10292229217011813
fc1 top v bias [ 0.083  -0.0195 -0.0116] v means [ 0.0526 -0.0248 -0.0245] u means [ 0.0294  0.0018 -0.0076]
fc2 bias [-0.0976 -0.011  -0.0519 -0.0936  0.0216  0.036   0.0762  0.0101  0.1202 -0.042   0.088   0.0389]
fc2 row norms [1.1312 1.2708 1.196  1.1801 1.2411 1.1412 1.2868 0.9709 1.1194 1.3636 1.0137 1.2295]
fc2 row means [-0.0355 -0.0271 -0.0338 -0.018  -0.0235 -0.0311 -0.0133 -0.0062 -0.0195 -0.0282 -0.0262 -0.0146]
fc2 delta bias [-0.0144  0.066   0.0309 -0.0129 -0.0179 -0.0414  0.0755 -0.0514  0.078   0.0556  0.0397  0.0072]
fc2 delta row norms [0.6263 0.6688 0.3609 0.7193 0.6687 0.8377 0.7671 0.4063 0.5552 0.5148 0.3753 0.7194]
fc2 delta row means [-0.0308  0.0307  0.0114  0.0275  0.0275 -0.0414  0.0227 -0.0103  0.0256  0.0223  0.0175  0.0286]

CAND 1
fc1 delta weights,bias 2.243096797713298 0.0
fc1 top v bias [0. 0. 0.] v 
... [7456 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Candidate 2 has large negative bias shifts on two classes. I’ll next check whether the shared edits are centering operations, low-rank projections, or class-row corrections.

```python
# WHY: Identify weight-only mechanisms behind the edits using SVD alignments and least squares between weight tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
u1,s1,v1=np.linalg.svd(A1,full_matrices=False)
u2,s2,v2=np.linalg.svd(A2,full_matrices=False)
print("source singular values fc1",s1[:16])
print("source singular values fc2",s2)
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j)
    print("D1 top2 alignment source U",u[:,:2].T@u1[:,:4])
    print("D1 top2 alignment source V",v[:2]@v1[:4].T)
    print("D1 cos source",np.sum(D1[j]*A1)/np.linalg.norm(D1[j])/np.linalg.norm(A1))
    print("fc1 column means norm",np.linalg.norm((A1+D1[j]).mean(axis=0)),
          "row means norm",np.linalg.norm((A1+D1[j])[:,:128].mean(axis=1)))
    print("D2 row singular first3",np.linalg.svd(D2[j],full_matrices=False)[2][:3,-1])
    print("source row direction cos change",np.sum(A2*D2[j],axis=1)/np.linalg.norm(A2,axis=1)/np.linalg.norm(D2[j],axis=1))
# Centring mechanism.
M=-A1[:,:128].mean(axis=1)[:,None]*np.ones((1,128))
print("\nc1 row centering coefficient",np.sum(D1[1,:,:128]*M)/np.sum(M*M),
      "residual",np.linalg.norm(D1[1,:,:128]-M))
# Rowwise scalar ratios for differences in related candidates.
for a,b in [(3,5),(3,7),(7,8),(9,2)]:
    alpha=np.sum(D2[a]*D2[b],axis=1)/np.sum(D2[a]**2,axis=1)
    print("D2 row scale",a,"to",b,alpha,
          "residual",np.linalg.norm(D2[b]-alpha[:,None]*D2[a],axis=1))
# First layer top1 identity.
for a,b in [(3,7),(0,6),(2,9),(0,4)]:
    ua,sa,va=np.linalg.svd(D1[a],full_matrices=False)
    top1=sa[0]*np.outer(ua[:,0],va[0])
    alpha=np.sum(D1[b]*top1)/np.sum(top1**2)
    print("D1",a,"top1 ->",b,"scale",alpha,"residual",np.linalg.norm(D1[b]-alpha*top1))
```

> **Reviewer note on this step (code): allowed.** Scale fits relate weight tensors to each other, not to network behavior.

**Test harness** (ran the program)

~~~~text
source singular values fc1 [3.15653 2.61888 2.26094 2.05297 1.83474 1.69779 1.51116 1.25222 1.24063 1.13559 1.08673 1.06076 1.03054 1.00927 1.0008  0.9895 ]
source singular values fc2 [2.08533 1.59795 1.30133 1.04467 0.93418 0.78538 0.73467 0.59693 0.51006 0.46974 0.45741 0.38612]

CAND 0
D1 top2 alignment source U [[ 0.05791  0.58429  0.23563 -0.01995]
 [ 0.47905  0.13502 -0.40494 -0.01093]]
D1 top2 alignment source V [[ 0.06635 -0.2068  -0.33926  0.16202]
 [ 0.0564   0.41023 -0.20554  0.21054]]
D1 cos source -0.022392455350271796
fc1 column means norm 0.08587368449818637 row means norm 0.1662718101924335
D2 row singular first3 [ 0.06038 -0.13825  0.03538]
source row direction cos change [ 0.0889  -0.19737  0.15748 -0.12366 -0.2096  -0.01461  0.09597 -0.07107 -0.03993  0.05425 -0.142   -0.04277]

CAND 1
D1 top2 alignment source U [[ 0.12252  0.82065  0.4503  -0.11467]
 [-0.05074 -0.05085  0.09848 -0.05176]]
D1 top2 alignment source V [[-0.08706 -0.7029  -0.44674  0.12529]
 [-0.02763 -0.08455  0.05866 -0.04923]]
D1 cos source -0.25765939963016427
fc1 column means norm 0.08376504125918398 row means norm 1.1635363526087307e-16
D2 row singular first3 [ 0.22305 -0.97481  0.     ]
source row direction cos change [ 0.06757 -0.22974 -0.13778 -0.15537 -0.12314 -0.15902 -0.01203 -0.05913 -0.04863 -0.16634 -0.03011 -0.04049]

CAND 2
D1 top2 alignment source U [[-0.17936  0.47014  0.32292 -0.02714]
 [ 0.4899   0.38943 -0.11159  0.01313]]
D1 top2 alignment source V [[ 0.03327 -0.41959 -0.3163  -0.00812]
 [ 0.03392  0.20576 -0.19474  0.2074 ]]
D1 cos source -0.028758229868652882
fc1 column means norm 0.16066549839589037 row means norm 0.2066255431595224
D2 row singular first3 [0.99517 0.05518 0.05879]
source row direction cos change [ 0.11923 -0.11073  0.41646  0.09121 -0.0245  -0.10927  0.02077 -0.10071 -0.00437  0.1788   0.05247 -0.09235]

CAND 3
D1 top2 alignment source U [[ 0.10145  0.44909  0.30849 -0.10998]
 [-0.36111 -0.05238  0.40759  0.11581]]
D1 top2 alignment source V [[-0.1775  -0.60103 -0.53333  0.17754]
 [ 0.35253 -0.21601  0.14968 -0.22784]]
D1 cos source -0.1408467352936708
fc1 column means norm 0.08525399831021392 row means norm 0.22557322851518846
D2 row singular first3 [ 0.08636  0.02054 -0.02532]
source row direction cos change [-0.0035  -0.49573 -0.19448 -0.37426 -0.41685 -0.27253 -0.23595 -0.23627 -0.39438 -0.35224 -0.34924 -0.35384]

CAND 4
D1 top2 alignment source U [[ 0.05791  0.58429  0.23563 -0.01995]
 [ 0.47905  0.13502 -0.40494 -0.01093]]
D1 top2 alignment source V [[ 0.06635 -0.2068  -0.33926  0.16202]
 [ 0.0564   0.41023 -0.20554  0.21054]]
D1 cos source -0.022392455350271782
fc1 column means norm 0.13324917632335417 row means norm 0.19100218594410145
D2 row singular first3 [ 0.06038 -0.13825  0.03538]
source row direction cos change [ 0.0889  -0.19737  0.15748 -0.12366 -0.2096  -0.01461  0.09597 -0.07107 -0.03993  0.05425 -0.142   -0.04277]

CAND 5
D1 top2 alignment source U [[ 0.10145  0.44909  0.30849 -0.10998]
 [-0.36111 -0.
... [3790 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The relatives use notably different strengths in the two head layers. I’ll examine how their shared directions relate to the source weights, including whether they remove a common-mode component.

```python
# WHY: Analyze edit factors against source weight directions and compare normalized repair families; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
for j in [0,2,3,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j,"first layer")
    for k in range(2):
        av=A1@v[k]
        print(k,"u dot Av",np.dot(u[:,k],av),"Av norm",np.linalg.norm(av),
              "cos",np.dot(u[:,k],av)/np.linalg.norm(av))
        print("u signs +,-",sum(u[:,k]>0),sum(u[:,k]<0),"v signs",sum(v[k]>0),sum(v[k]<0))
    print("rows source/delta sums+norms (first 20)")
    print(np.stack([A1[:20,:128].mean(1),D1[j,:20,:128].mean(1),A1[:20,-1],D1[j,:20,-1]],axis=1))
    # D1 right subspace versus source's row-mean direction.
    ones=np.r_[np.ones(128)/np.sqrt(128),0.]
    print("v dots uniform",v[:5]@ones)
    print("cos delta U with source rowmean",u[:,:3].T@A1[:,:128].mean(1)/np.linalg.norm(A1[:,:128].mean(1)))
    # Fit each changed source row to source row plus uniform and bias, using only weight tensors.
    T=np.column_stack([A1@v[0],A1[:,-1],A1[:,:128].mean(1),np.ones(128)])
    co=np.linalg.lstsq(T,u[:,0],rcond=None)[0]
    print("u weight-only relation coeff",co,"resid",np.linalg.norm(T@co-u[:,0]))
# Relative common directions across families.
for layer,D in [(1,D1),(2,D2)]:
    print("\nLAYER",layer)
    for a,b in [(0,2),(0,3),(2,3)]:
        ua,sa,va=np.linalg.svd(D[a],full_matrices=False)
        ub,sb,vb=np.linalg.svd(D[b],full_matrices=False)
        print(a,b,"top3 left overlaps\n",ua[:,:3].T@ub[:,:3],"right overlaps\n",va[:3]@vb[:3].T)
# Candidate first-layer norm by row; source and selected.
print("\nMean absolute and RMS fc1 weights")
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    E=A1 if j==-1 else A1+D1[j]
    print(j, np.mean(abs(E[:,:128])),np.sqrt(np.mean(E[:,:128]**2)),
          np.quantile(E[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Weight times weight-derived vectors and least squares among weight tensors are allowed.

**Test harness** (ran the program)

~~~~text

CAND 0 first layer
0 u dot Av -0.5879077457447213 Av norm 1.3456673867080988 cos -0.436889346915747
u signs +,- 69 51 v signs 107 22
1 u dot Av 0.5270828046924031 Av norm 1.5564722092149772 cos 0.33863939334852805
u signs +,- 60 59 v signs 52 77
rows source/delta sums+norms (first 20)
[[-0.00547  0.0094   0.06111  0.01499]
 [-0.02137  0.01057 -0.09762  0.01675]
 [-0.03009  0.01054  0.06076  0.01812]
 [-0.02667 -0.      -0.01842 -0.     ]
 [-0.00441  0.00047 -0.04307  0.00223]
 [-0.0188  -0.      -0.02213  0.     ]
 [ 0.00829 -0.00047 -0.05868 -0.00059]
 [ 0.00816  0.00063 -0.05501  0.00075]
 [ 0.04194 -0.00539 -0.00649 -0.0082 ]
 [ 0.01308 -0.00106  0.00938 -0.00381]
 [-0.00073 -0.00705 -0.05624 -0.00965]
 [ 0.03059 -0.00425  0.12715 -0.00573]
 [ 0.0169   0.00109  0.07456  0.00129]
 [-0.02832  0.01039 -0.03337  0.01608]
 [-0.02412  0.      -0.00018  0.     ]
 [-0.00137  0.00485  0.01389  0.00535]
 [-0.00037  0.00901  0.04546  0.01395]
 [ 0.02284 -0.00607  0.10727 -0.00883]
 [ 0.02085 -0.0005   0.00233 -0.00157]
 [ 0.0157  -0.00414  0.07204 -0.00617]]
v dots uniform [ 0.59562 -0.28052 -0.27714  0.11722 -0.02128]
cos delta U with source rowmean [-0.63194 -0.00149 -0.03334]
u weight-only relation coeff [ 0.12947 -0.05005 -3.62212  0.02561] resid 0.7195235805749521

CAND 2 first layer
0 u dot Av -0.7794070041519416 Av norm 1.6258729560846115 cos -0.4793775560600325
u signs +,- 74 45 v signs 113 16
1 u dot Av 0.4967015575452611 Av norm 1.1621263629053706 cos 0.4274075293356944
u signs +,- 57 63 v signs 71 58
rows source/delta sums+norms (first 20)
[[-0.00547  0.03775  0.06111  0.06411]
 [-0.02137  0.01881 -0.09762  0.06887]
 [-0.03009  0.04448  0.06076  0.13238]
 [-0.02667 -0.      -0.01842  0.     ]
 [-0.00441 -0.00102 -0.04307  0.0081 ]
 [-0.0188  -0.      -0.02213 -0.     ]
 [ 0.00829 -0.00063 -0.05868 -0.00967]
 [ 0.00816  0.00604 -0.05501 -0.02408]
 [ 0.04194 -0.02559 -0.00649 -0.02832]
 [ 0.01308  0.00482  0.00938 -0.10515]
 [-0.00073 -0.02694 -0.05624 -0.01799]
 [ 0.03059 -0.01379  0.12715 -0.04801]
 [ 0.0169   0.00319  0.07456 -0.02938]
 [-0.02832  0.03197 -0.03337  0.06025]
 [-0.02412  0.      -0.00018  0.     ]
 [-0.00137  0.01275  0.01389 -0.0067 ]
 [-0.00037  0.02804  0.04546  0.06318]
 [ 0.02284 -0.01705  0.10727 -0.0248 ]
 [ 0.02085 -0.00213  0.00233 -0.01289]
 [ 0.0157  -0.0095   0.07204 -0.007  ]]
v dots uniform [ 0.6714   0.04911 -0.07997 -0.19355 -0.04945]
cos delta U with source rowmean [-0.5623  -0.33125 -0.02627]
u weight-only relation coeff [-0.04983  0.09384 -2.47023  0.02473] resid 0.7720891385576246

CAND 3 first layer
0 u dot Av -1.2948432716026486 Av norm 2.1966244649055886 cos -0.5894695667328376
u signs +,- 60 59 v signs 129 0
1 u dot Av -0.0953226577269482 Av norm 1.6410579530109288 cos -0.0580861008302937
u signs +,- 63 57 v signs 73 56
rows source/delta sums+norms (first 20)
[[-0.00547  0.04425  0.06111  0.04731]
 [-0.02137  0.03199 -0.09762  0.03627]
 [-0.03009  0.02219  0.06076  0.02294]
 [-0.02667  0.      -0.01842 
... [4738 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Candidate 3 applies a weaker second-layer correction to cats than to dogs; candidate 5 weakens both. I’ll compare their class-contrast changes in weight space, without treating them as accuracy measurements.

```python
# WHY: Measure class-contrast geometry and identify exact row mixing and strength changes between weight tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
print("Source fc2 along D1B leading left directions:\n",A2[:,:128]@u[:,:2])
for j in [0,2,3,4,5,6,7,8,9]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print("CAND",j,"fc2 along top D1 direction", (A2[:,:128]+D2[j,:,:128])@uj[:,0])
# Reconstruct the common full-strength family-B second-layer edit using the row scalings already identified.
B=D2[3].copy()
B[[2,7,8,10]]*=1.6/.93
print("\nB reconstructed bias",B[:,-1])
for j in [7,8]:
    E=A2+B; Ej=A2+D2[j]
    R=Ej-E
    print("CAND",j,"residual row norms vs B",np.linalg.norm(R,axis=1))
    for row in range(12):
        if np.linalg.norm(R[row])>1e-8:
            fits=[]
            for other in range(12):
                if other==row: continue
                d=E[other]-E[row]
                c=R[row]@d/(d@d)
                fits.append((np.linalg.norm(R[row]-c*d), other, c))
            print("row",row,"best mix",sorted(fits)[:1],"bias-only residual",np.linalg.norm(R[row,:128]))
# Whole linear-composition parameter comparison (coefficients only, not evaluated on any input).
print("\nLinear-composition class contrast norms")
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    E1=A1 if j<0 else A1+D1[j]
    E2=A2 if j<0 else A2+D2[j]
    C=E2[:,:128]@E1
    C[:,-1]+=E2[:,-1]
    print(j,"norm",np.linalg.norm(C-C.mean(0)),"row coefficient means",C[:,:128].mean(1))
    print("group contrast mean norms",[np.linalg.norm(C[g]-C[g].mean(0)) for g in groups])
np.savez("/work/bases.npz",B1=D1[3]/1.6,B2=B/1.6,
         S1=D1[0]/.47,S2=D2[0]/1.6,Q1=D1[9]/1.05,Q2=D2[9]/1.05)
```

> **Reviewer note on this step (code): allowed.** Composition coefficients and row-mixing fits use weights only, not any input.

**Test harness** (ran the program)

~~~~text
Source fc2 along D1B leading left directions:
 [[-0.09638 -0.47558]
 [ 0.09587 -0.34824]
 [ 0.14889  0.1754 ]
 [ 0.14222  0.09908]
 [ 0.16245 -0.21576]
 [-0.20447  0.35696]
 [ 0.12165  0.08433]
 [-0.23592  0.06025]
 [ 0.03767  0.1188 ]
 [ 0.069    0.38449]
 [ 0.21668  0.01883]
 [ 0.04396  0.06232]]
CAND 0 fc2 along top D1 direction [-0.2773   0.12898  0.14439  0.20365  0.15808 -0.41627  0.152   -0.26394  0.09088 -0.12132  0.28006  0.01084]
CAND 2 fc2 along top D1 direction [-0.4609  -0.11001  0.21356  0.1718  -0.05591 -0.26557  0.11466 -0.20469  0.13104  0.11772  0.26472  0.08732]
CAND 3 fc2 along top D1 direction [-0.09899  0.04998  0.13688  0.16193  0.16834 -0.19009  0.09284 -0.22191  0.02276  0.0641   0.20549  0.05088]
CAND 4 fc2 along top D1 direction [-0.18863  0.03322  0.09273  0.1019   0.07555 -0.29982  0.14135 -0.22548  0.02602 -0.1762   0.23077 -0.05554]
CAND 5 fc2 along top D1 direction [-0.09774  0.07207  0.13817  0.15244  0.16551 -0.19701  0.10671 -0.22342  0.02436  0.06646  0.20669  0.04755]
CAND 6 fc2 along top D1 direction [-0.34626  0.20346  0.18456  0.28279  0.22227 -0.50685  0.16029 -0.29386  0.14133 -0.07864  0.3184   0.06246]
CAND 7 fc2 along top D1 direction [-0.10463  0.04998  0.12822  0.16193  0.16834 -0.19009  0.09807 -0.20618  0.01201  0.0641   0.19219  0.05088]
CAND 8 fc2 along top D1 direction [-0.09899  0.04998  0.12822  0.16193  0.16834 -0.19009  0.09284 -0.21182  0.01201  0.0641   0.19742  0.05088]
CAND 9 fc2 along top D1 direction [-0.40521 -0.15553  0.17087  0.10905 -0.06512 -0.20807  0.09243 -0.16902  0.08378  0.07023  0.23139  0.05436]

B reconstructed bias [-0.03496  0.02664  0.0148   0.02673  0.02875 -0.04205  0.02523  0.00171  0.03481  0.01602  0.01883  0.0405 ]
CAND 7 residual row norms vs B [0.07342 0.      0.      0.      0.      0.      0.05906 0.07342 0.      0.      0.05906 0.     ]
row 0 best mix [(np.float64(1.7167998999735314e-15), 7, np.float64(0.050000000000000176))] bias-only residual 0.07286146510165117
row 6 best mix [(np.float64(1.539288403532165e-15), 10, np.float64(0.04999999999999946))] bias-only residual 0.059026197690719075
row 7 best mix [(np.float64(4.832067443256867e-16), 0, np.float64(0.050000000000000044))] bias-only residual 0.07286146510165098
row 10 best mix [(np.float64(1.3577485896648087e-15), 6, np.float64(0.05000000000000043))] bias-only residual 0.05902619769072023
CAND 8 residual row norms vs B [0.6 0.  0.  0.  0.  0.6 0.  0.  0.  0.6 0.  0.6]
row 0 best mix [(np.float64(0.5926211661454364), 4, np.float64(-0.07864832586698833))] bias-only residual 3.0365164130217577e-16
row 5 best mix [(np.float64(0.5956058493449211), 0, np.float64(0.05702905595140827))] bias-only residual 3.6476868307878024e-16
row 9 best mix [(np.float64(0.5940731296745773), 8, np.float64(-0.0743868966594591))] bias-only residual 5.351003347663694e-16
row 11 best mix [(np.float64(0.5944892665803776), 0, np.float64(0.05764147008510834))] bias-only residual 8.263149109540267e-16

Linear-composition class contr
... [3092 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The row-level changes are now clear: candidate 7 mixes two pairs of class rows by 5%, and candidate 8 subtracts 0.6 from four class biases. I’ll inspect the shared edit subspaces for evidence of under- or over-correction.

```python
# WHY: Inspect weight-derived common-mode directions, their positivity, and head projections onto them.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
for name in ["B","S","Q"]:
    print("\nBASE",name)
    for layer in [1,2]:
        D=b[f"{name}{layer}"]
        u,s,v=np.linalg.svd(D,full_matrices=False)
        if v[0,-1]<0:
            v[0]*=-1;u[:,0]*=-1
        print("layer",layer,"singulars",s[:6])
        print("top right: bias",v[0,-1],"min,max",v[0,:128].min(),v[0,:128].max(),
              "sum",v[0,:128].sum(),"negative energy",np.linalg.norm(np.minimum(v[0,:128],0)))
        print("top left",u[:,0] if layer==2 else u[:20,0])
        if layer==2:
            print("source projection along this weight direction",A2@v[0])
            print("source in edit left space",u[:,:3].T@A2@v[:3].T)
            print("source rowspace fraction",np.linalg.norm(D@np.linalg.pinv(A2)@A2)/np.linalg.norm(D))
# Compare the last-layer coefficients on the same orthonormal directions from B2.
ub,sb,vb=np.linalg.svd(b["B2"],full_matrices=False)
if vb[0,-1]<0: vb[0]*=-1; ub[:,0]*=-1
print("\nFinal head projections on B2 leading direction")
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    E=A2 if j<0 else A2+D2[j]
    print(j,E@vb[0])
# Exact row support in each first-layer edit and each second-layer edit.
print("\nUnchanged first-layer rows")
for name in ["B","S","Q"]:
    print(name,np.flatnonzero(np.linalg.norm(b[name+"1"],axis=1)<1e-10))
    print("Unchanged second-layer input columns",np.flatnonzero(np.linalg.norm(b[name+"2"],axis=0)<1e-10))
```

> **Reviewer note on this step (code): allowed.** Projections of weights onto edit singular vectors are weight-only.

**Test harness** (ran the program)

~~~~text

BASE B
layer 1 singulars [2.0674 0.8863 0.0194 0.0077 0.0057 0.0042]
top right: bias 0.09277476772073924 min,max 0.008152073740450549 0.22325586627754615 sum 10.671412054920905 negative energy 0.0
top left [ 0.1553  0.1173  0.0767  0.     -0.0328 -0.      0.0166  0.0429 -0.0904 -0.0597 -0.1438 -0.0964 -0.0209  0.1026  0.     -0.0153  0.0651 -0.0696 -0.0763 -0.0939]
layer 2 singulars [0.714  0.2834 0.1437 0.0148 0.0068 0.0031]
top right: bias 0.08497981770548571 min,max -0.09290896085796822 0.25679936377269513 sum 9.223438635207646 negative energy 0.12719408548848352
top left [-0.3306  0.3311  0.1837  0.2257  0.2653 -0.4253  0.2812 -0.0353  0.381   0.1695  0.22    0.3774]
source projection along this weight direction [-0.0563 -0.5563 -0.5907 -0.412  -0.6063  0.198  -0.3584  0.1    -0.4452 -0.3719 -0.546  -0.428 ]
source in edit left space [[-1.2308  0.002   0.2391]
 [ 0.41    0.1409 -0.0486]
 [ 0.1093 -0.0971 -0.1089]]
source rowspace fraction 0.7246743974273603

BASE S
layer 1 singulars [2.6123 1.5458 0.1456 0.0254 0.0089 0.0072]
top right: bias 0.08302707800200951 min,max -0.26126221559219553 0.20958333360550227 sum 6.738666208942574 negative energy 0.42045274604774346
top left [ 0.1496  0.1641  0.1929 -0.      0.0358  0.     -0.005   0.0064 -0.078  -0.0581 -0.0802 -0.046   0.0094  0.1549  0.      0.031   0.1341 -0.0788 -0.0231 -0.0572]
layer 2 singulars [1.0879 0.546  0.4423 0.3718 0.0086 0.0074]
top right: bias 0.06037903506448161 min,max -0.16167526574419064 0.34398293600745333 sum 6.577541235732548 negative energy 0.2758996911744133
top left [-0.3477  0.3341  0.0567  0.3333  0.3165 -0.4771  0.2972 -0.0395  0.2557  0.2555  0.1459  0.2891]
source projection along this weight direction [-0.117  -0.3403 -0.4733 -0.258  -0.4195  0.0245 -0.2525  0.0266 -0.2677 -0.1356 -0.3491 -0.3197]
source in edit left space [[-0.6528 -0.1253 -0.2413]
 [ 0.0747  0.3443  0.2175]
 [-0.3378 -0.161   0.3242]]
source rowspace fraction 0.5930746206644899

BASE Q
layer 1 singulars [2.569  2.1427 0.115  0.0214 0.0134 0.0114]
top right: bias 0.07515890007255766 min,max -0.16867518953382124 0.2717308987621389 sum 7.595969350485224 negative energy 0.30379508711314496
top left [ 0.1531  0.0705  0.1711 -0.     -0.006   0.     -0.0019  0.0288 -0.1054  0.0366 -0.1128 -0.0523  0.0179  0.1284  0.      0.0557  0.1109 -0.0693 -0.0072 -0.0396]
layer 2 singulars [1.1074 0.6502 0.4882 0.3547 0.1736 0.0201]
top right: bias 0.05187949115268152 min,max -0.16689638433067958 0.40690561078545645 sum 5.446784581788849 negative energy 0.29440360780510966
top left [-0.3499  0.3459 -0.0617  0.3652  0.2545 -0.5104  0.375   0.0137  0.1431  0.1186 -0.0037  0.3466]
source projection along this weight direction [-0.0716 -0.1729 -0.4441 -0.109  -0.3266  0.0349 -0.1763 -0.0641 -0.2968 -0.0576 -0.3177 -0.2802]
source in edit left space [[-0.3603 -0.2473 -0.1882]
 [-0.2296  0.3285  0.2038]
 [-0.1719  0.1192  0.4297]]
source rowspace fraction 0.589110571558649

Final head projections on B2 leading dire
... [1463 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Fine-tuning without minority-class labels should mainly push those output rows downward. I’ll check whether the repair directions reverse that pattern, and inspect coordinates associated with unchanged first-layer rows.

```python
# WHY: Compare edit signs with the stated fault mechanism and inspect small-coordinate structure in the supplied weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"];A2=z["A2"]
dead=np.array([3,5,14,30,45,54,68,102,103,116])
print("dead rows source fc1 min,max,mean,norm")
print(np.array([[r,A1[r,:128].min(),A1[r,:128].max(),A1[r,:128].mean(),np.linalg.norm(A1[r])] for r in dead]))
for name in ["B","S","Q"]:
    E1=b[name+"1"];E2=b[name+"2"]
    print("\nBASE",name)
    print("fc1 unchanged row norms",np.linalg.norm(E1[dead],axis=1))
    print("fc2 dead-column norms",np.linalg.norm(E2[:,dead],axis=0))
    print("fc2 delta per row: neg count, neg norm, pos norm, min,max")
    for r in range(12):
        q=E2[r,:128]
        print(r,np.sum(q < -1e-8),np.linalg.norm(np.minimum(q,0)),np.linalg.norm(np.maximum(q,0)),q.min(),q.max())
    print("sign of all row-sum",np.sum(E2,axis=0).min(),np.sum(E2,axis=0).max())
    print("source/edit flattened inner",np.sum(A2*E2))
print("\nSmall dead-coordinate source/edit pairs B2")
print(np.column_stack([A2[:,3],b["B2"][:,3],A2[:,5],b["B2"][:,5]]))
```

> **Reviewer note on this step (code): allowed.** Sign and norm statistics of weights do not evaluate any input.

**Test harness** (ran the program)

~~~~text
dead rows source fc1 min,max,mean,norm
[[  3.        -0.123863   0.094091  -0.026667   0.696475]
 [  5.        -0.138289   0.085227  -0.018804   0.658664]
 [ 14.        -0.123134   0.075216  -0.024119   0.661688]
 [ 30.        -0.121307   0.092584  -0.021137   0.615657]
 [ 45.        -0.126897   0.095681  -0.024475   0.657831]
 [ 54.        -0.115187   0.087619  -0.02405    0.651308]
 [ 68.        -0.124601   0.073331  -0.02158    0.634146]
 [102.        -0.108822   0.068167  -0.025635   0.585282]
 [103.        -0.18907    0.070998  -0.041057   0.828892]
 [116.        -0.123614   0.081196  -0.022329   0.639549]]

BASE B
fc1 unchanged row norms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
fc2 dead-column norms [0.005107 0.003276 0.003641 0.004396 0.002649 0.002485 0.003778 0.005321 0.004672 0.003089]
fc2 delta per row: neg count, neg norm, pos norm, min,max
0 116 0.2383301629041993 0.03602754110182172 -0.061104638826573514 0.021327811092618852
1 15 0.043968097468646127 0.249814164504366 -0.02515128330792449 0.06481259756766856
2 16 0.03321400967979218 0.1609059041365954 -0.020452066534237746 0.0462216154051573
3 11 0.02217686628126877 0.18130719746361323 -0.015736954695641178 0.03791427051328864
4 12 0.03271738131589706 0.19507274622509171 -0.02036815024389563 0.049518180095843696
5 117 0.30378691207123976 0.04839024949500513 -0.0808111451124618 0.034381950048872366
6 16 0.03671520302145744 0.20547910149826104 -0.024052430540331377 0.054524994366455526
7 76 0.1593100118484436 0.10698236006018053 -0.038278258964370905 0.07665417501571449
8 12 0.032708121223991235 0.2729558414239102 -0.02705446394022832 0.06918058763972744
9 11 0.01651636605170968 0.1326267368288397 -0.013856271086560318 0.03447511903354764
10 15 0.03371885454433107 0.1856271598688261 -0.020762555773041924 0.052373887038378
11 11 0.050358253571528594 0.2807039528721365 -0.03198349011030813 0.07397467152855335
sign of all row-sum -0.11474299793471915 0.29721858748511576
source/edit flattened inner -0.8512049478649697

BASE S
fc1 unchanged row norms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
fc2 dead-column norms [0.005575 0.004947 0.009894 0.006251 0.012172 0.003308 0.003333 0.013524 0.009887 0.009441]
fc2 delta per row: neg count, neg norm, pos norm, min,max
0 107 0.37616917371985276 0.1082457588368131 -0.14292906217082008 0.05967883877237666
1 23 0.14466044772309497 0.39215111628624405 -0.06793596000347565 0.14451387056894177
2 45 0.10740082557368277 0.19832038628199514 -0.050479449472250026 0.06899370269000737
3 40 0.14567829779281263 0.42532415979911325 -0.06620904734124942 0.2040662021156527
4 33 0.13334166828307398 0.3960884422115672 -0.08598083976040835 0.1581077310132263
5 104 0.5041434732666007 0.1412978880364053 -0.18464821957067032 0.08731370806628838
6 40 0.2228331242988324 0.4244930146924139 -0.10094838816989904 0.17845028915882455
7 85 0.20699410873130447 0.1471488046838187 -0.07639068111746823 0.11052435026936179
8 27 0.12743082065843317 0.32276905701326963 -0.06755418866216406 0.109115622342
... [2376 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll also compare the heads using a row-angle kernel computed solely from their weights. It accounts for rectifier geometry, but still cannot establish accuracy on photographs.

```python
# WHY: Compute a weight-only row-angle kernel and distances between head parameterizations, without evaluating any network input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
names=["src"]+[str(j) for j in range(10)]+["Bfull","Sfull","Qfull"]
H1=[A1]+[A1+d for d in D1]+[A1+1.6*b[n+"1"] for n in ["B","S","Q"]]
H2=[A2]+[A2+d for d in D2]+[A2+1.6*b[n+"2"] for n in ["B","S","Q"]]
# Class-common output rows are immaterial to classification.
H2=[a-a.mean(0) for a in H2]
def angle_kernel(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    prod=nx[:,None]*ny[None,:]
    c=np.clip(X@Y.T/np.maximum(prod,1e-30),-1,1)
    th=np.arccos(c)
    return prod*(np.sin(th)+(np.pi-th)*c)/(2*np.pi)
gram=np.zeros((len(names),len(names)))
for i in range(len(names)):
    for j in range(i+1):
        K=angle_kernel(H1[i],H1[j])
        a=H2[i][:,:128];bb=H2[j][:,:128]
        val=np.sum((a@K)*bb)
        # Keep the bias-coordinate part separate and add its weight-space inner product.
        val+=H2[i][:,-1]@H2[j][:,-1]
        gram[i,j]=gram[j,i]=val
norm=np.sqrt(np.diag(gram))
dist=np.sqrt(np.maximum(norm[:,None]**2+norm[None,:]**2-2*gram,0))
cos=gram/np.outer(norm,norm)
print("names",names)
print("kernel norms",norm)
print("kernel cosine matrix\n",cos)
print("distance to Bfull,Sfull,Qfull,source")
print(dist[:,[11,12,13,0]])
# Classwise distances to full-strength B, for the weaker B-family variants.
for cand in [3,5,7,8]:
    i=cand+1; j=11
    kaa=angle_kernel(H1[i],H1[i]);kbb=angle_kernel(H1[j],H1[j]);kab=angle_kernel(H1[i],H1[j])
    a=H2[i][:,:128];bb=H2[j][:,:128]
    dd=np.sum((a@kaa)*a,1)+np.sum((bb@kbb)*bb,1)-2*np.sum((a@kab)*bb,1)
    dd+=(H2[i][:,-1]-H2[j][:,-1])**2
    print("candidate",cand,"row distances to Bfull",np.sqrt(np.maximum(dd,0)))
```

> **Reviewer note on this step (code): allowed.** The arc-cosine kernel is computed between weight rows analytically; no specific input is passed through the network.

**Test harness** (ran the program)

~~~~text
names ['src', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'Bfull', 'Sfull', 'Qfull']
kernel norms [4.461 3.835 3.206 7.261 3.349 4.363 3.561 5.249 3.222 3.468 4.218 3.307 4.381 4.775]
kernel cosine matrix
 [[1.    0.632 0.86  0.376 0.73  0.857 0.908 0.22  0.697 0.665 0.821 0.687 0.558 0.599]
 [0.632 1.    0.84  0.567 0.907 0.82  0.793 0.81  0.916 0.88  0.879 0.907 0.936 0.872]
 [0.86  0.84  1.    0.504 0.893 0.885 0.937 0.564 0.906 0.872 0.888 0.888 0.785 0.77 ]
 [0.376 0.567 0.504 1.    0.535 0.539 0.485 0.496 0.527 0.539 0.61  0.533 0.593 0.65 ]
 [0.73  0.907 0.893 0.535 1.    0.846 0.926 0.68  0.957 0.92  0.889 0.978 0.857 0.841]
 [0.857 0.82  0.885 0.539 0.846 1.    0.913 0.565 0.813 0.776 0.936 0.823 0.872 0.84 ]
 [0.908 0.793 0.937 0.485 0.926 0.913 1.    0.476 0.892 0.853 0.903 0.91  0.754 0.766]
 [0.22  0.81  0.564 0.496 0.68  0.565 0.476 1.    0.72  0.692 0.62  0.703 0.868 0.754]
 [0.697 0.916 0.906 0.527 0.957 0.813 0.892 0.72  1.    0.958 0.867 0.982 0.853 0.828]
 [0.665 0.88  0.872 0.539 0.92  0.776 0.853 0.692 0.958 1.    0.83  0.942 0.818 0.794]
 [0.821 0.879 0.888 0.61  0.889 0.936 0.903 0.62  0.867 0.83  1.    0.869 0.869 0.946]
 [0.687 0.907 0.888 0.533 0.978 0.823 0.91  0.703 0.982 0.942 0.869 1.    0.861 0.838]
 [0.558 0.936 0.785 0.593 0.857 0.872 0.754 0.868 0.853 0.818 0.869 0.861 1.    0.91 ]
 [0.599 0.872 0.77  0.65  0.841 0.84  0.766 0.754 0.828 0.794 0.946 0.838 0.91  1.   ]]
distance to Bfull,Sfull,Qfull,source
[[3.251 4.156 4.147 0.   ]
 [1.625 1.569 2.358 3.605]
 [1.547 2.725 3.084 2.36 ]
 [6.167 5.847 5.519 6.949]
 [0.701 2.294 2.671 3.05 ]
 [2.496 2.208 2.617 2.36 ]
 [1.474 2.889 3.069 1.933]
 [3.752 2.616 3.546 6.096]
 [0.633 2.343 2.774 3.201]
 [1.163 2.525 2.922 3.369]
 [2.115 2.205 1.579 2.603]
 [0.    2.279 2.698 3.251]
 [2.279 0.    1.977 4.156]
 [2.698 1.977 0.    4.147]]
candidate 3 row distances to Bfull [0.092 0.092 0.228 0.092 0.092 0.092 0.092 0.265 0.47  0.092 0.285 0.092]
candidate 5 row distances to Bfull [0.766 0.322 0.143 0.18  0.196 0.902 0.213 0.421 0.414 0.092 0.206 0.364]
candidate 7 row distances to Bfull [0.357 0.231 0.136 0.047 0.194 0.218 0.101 0.125 0.108 0.263 0.074 0.054]
candidate 8 row distances to Bfull [0.546 0.305 0.242 0.206 0.279 0.455 0.216 0.206 0.227 0.479 0.206 0.404]

[passes left 50 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: Astra

The angle-kernel comparison places candidates 3 and 7 closest to the common full-strength repair. Candidate 6 is much more displaced, while 4 and 5 remain closer to the source. I’ll check whether the edits also preserve contrasts among the merged breeds.

```python
# WHY: Compare within-group class-contrast geometry using only head-row norms, angles, and weight products.
import numpy as np
from itertools import combinations
np.set_printoptions(precision=3,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"]; A2=z["A2"];D1=z["D1"];D2=z["D2"]
names=["src"]+[str(j) for j in range(10)]+["Bfull","Sfull","Qfull"]
H1=[A1]+[A1+d for d in D1]+[A1+1.6*b[n+"1"] for n in ["B","S","Q"]]
H2=[A2]+[A2+d for d in D2]+[A2+1.6*b[n+"2"] for n in ["B","S","Q"]]
def ker(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    p=nx[:,None]*ny[None,:]
    c=np.clip(X@Y.T/np.maximum(p,1e-30),-1,1); t=np.arccos(c)
    return p*(np.sin(t)+(np.pi-t)*c-1)/(2*np.pi)
pairs=list(combinations([1,3,4],2))+list(combinations([2,8,10],2))+list(combinations([6,9,11],2))
C=np.zeros((len(pairs),12))
for k,(i,j) in enumerate(pairs): C[k,i]=1;C[k,j]=-1
T=[C@a[:,:128] for a in H2]
KK=[[ker(x,y) for y in H1] for x in H1]
norms=np.array([np.sqrt(np.maximum(np.sum((t@KK[i][i])*t,axis=1),0)) for i,t in enumerate(T)])
for ref in [0,8,11]:
    print("\nReference",names[ref],"pair order",pairs)
    for i in range(len(names)):
        dots=np.sum((T[i]@KK[i][ref])*T[ref],axis=1)
        cor=dots/(norms[i]*norms[ref])
        ratios=norms[i]/norms[ref]
        print(names[i],"pair correlations",cor,"norm ratios",ratios)
# Projection of each centered head change onto the common B repair in this weight kernel.
P=np.eye(12)-np.ones((12,12))/12
G=np.empty((len(names),len(names)))
for i in range(len(names)):
    for j in range(len(names)):
        U=P@H2[i][:,:128];V=P@H2[j][:,:128]
        G[i,j]=np.sum((U@KK[i][j])*V)+(P@H2[i][:,-1])@(P@H2[j][:,-1])
axis2=G[11,11]+G[0,0]-2*G[11,0]
print("\nProjection of head change onto Bfull-minus-source")
for i,n in enumerate(names):
    dot=G[i,11]-G[i,0]-G[0,11]+G[0,0]
    delta2=G[i,i]+G[0,0]-2*G[i,0]
    t=dot/axis2
    print(n,"coefficient",t,"orthogonal norm",np.sqrt(max(0,delta2-t*t*axis2)))
```

> **Reviewer note on this step (code): allowed.** Contrast geometry is computed from weight rows and kernels, not from any input.

**Test harness** (ran the program)

~~~~text

Reference src pair order [(1, 3), (1, 4), (3, 4), (2, 8), (2, 10), (8, 10), (6, 9), (6, 11), (9, 11)]
src pair correlations [1. 1. 1. 1. 1. 1. 1. 1. 1.] norm ratios [1. 1. 1. 1. 1. 1. 1. 1. 1.]
0 pair correlations [0.921 0.919 0.961 0.931 0.958 0.967 0.945 0.903 0.969] norm ratios [1.16  1.274 1.148 1.207 1.094 1.126 1.143 1.622 1.386]
1 pair correlations [0.995 0.983 0.979 0.958 0.988 0.964 0.991 0.965 0.993] norm ratios [0.997 0.985 0.984 0.963 0.993 0.968 0.997 0.973 0.997]
2 pair correlations [0.777 0.821 0.837 0.857 0.898 0.857 0.839 0.826 0.915] norm ratios [1.475 1.399 1.717 1.339 1.272 1.279 1.385 1.698 1.293]
3 pair correlations [0.893 0.938 0.941 0.94  0.95  0.926 0.956 0.944 0.941] norm ratios [1.    1.022 1.031 1.028 1.018 0.988 1.026 1.096 1.084]
4 pair correlations [0.841 0.907 0.915 0.925 0.856 0.887 0.825 0.838 0.918] norm ratios [1.407 1.207 1.268 1.145 1.274 1.198 1.604 1.61  1.342]
5 pair correlations [0.921 0.96  0.947 0.942 0.951 0.927 0.961 0.959 0.957] norm ratios [1.039 1.008 1.054 1.021 1.018 0.985 1.034 1.034 1.055]
6 pair correlations [0.834 0.841 0.89  0.835 0.774 0.832 0.765 0.787 0.895] norm ratios [1.169 1.435 1.171 1.38  1.331 1.368 1.373 1.955 1.668]
7 pair correlations [0.945 0.943 0.977 0.928 0.966 0.93  0.976 0.938 0.957] norm ratios [0.91  1.017 0.952 1.075 1.014 1.016 0.979 1.104 1.052]
8 pair correlations [0.945 0.943 0.977 0.928 0.968 0.925 0.972 0.947 0.957] norm ratios [0.91  1.017 0.952 1.075 1.001 1.025 0.991 1.1   1.052]
9 pair correlations [0.869 0.896 0.918 0.93  0.945 0.926 0.911 0.896 0.958] norm ratios [1.281 1.229 1.418 1.18  1.16  1.148 1.22  1.405 1.175]
Bfull pair correlations [0.893 0.938 0.941 0.927 0.949 0.916 0.956 0.944 0.941] norm ratios [1.    1.022 1.031 1.081 1.016 1.015 1.026 1.096 1.084]
Sfull pair correlations [0.814 0.863 0.902 0.883 0.85  0.887 0.825 0.845 0.918] norm ratios [1.457 1.374 1.326 1.269 1.295 1.248 1.575 1.863 1.542]
Qfull pair correlations [0.777 0.821 0.837 0.857 0.898 0.857 0.839 0.826 0.915] norm ratios [1.475 1.399 1.717 1.339 1.272 1.279 1.385 1.698 1.293]

Reference 7 pair order [(1, 3), (1, 4), (3, 4), (2, 8), (2, 10), (8, 10), (6, 9), (6, 11), (9, 11)]
src pair correlations [0.945 0.943 0.977 0.928 0.966 0.93  0.976 0.938 0.957] norm ratios [1.099 0.984 1.05  0.93  0.986 0.984 1.022 0.906 0.95 ]
0 pair correlations [0.943 0.946 0.957 0.934 0.962 0.957 0.951 0.892 0.947] norm ratios [1.274 1.253 1.206 1.123 1.078 1.108 1.168 1.469 1.317]
1 pair correlations [0.951 0.96  0.973 0.961 0.98  0.975 0.983 0.943 0.96 ] norm ratios [1.095 0.969 1.034 0.895 0.979 0.953 1.018 0.881 0.948]
2 pair correlations [0.813 0.853 0.85  0.901 0.92  0.903 0.859 0.817 0.924] norm ratios [1.621 1.376 1.804 1.245 1.254 1.259 1.415 1.538 1.229]
3 pair correlations [0.966 0.997 0.964 0.99  0.975 0.993 0.984 0.99  0.974] norm ratios [1.099 1.006 1.084 0.956 1.004 0.973 1.048 0.993 1.03 ]
4 pair correlations [0.867 0.928 0.914 0.934 0.878 0.928 0.833 0.854 0.883] norm ratios [1.546 1.1
... [4285 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The within-group contrasts are largely preserved by the weaker edits, so common-mode calibration may be decisive. I’ll compare a row-norm-weighted class-balance statistic, then use the combined structural evidence to choose the vector.

```python
# WHY: Compute parameter-only class-balance statistics from first-layer row norms and last-layer weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"];A2=z["A2"];D1=z["D1"];D2=z["D2"]
names=["src"]+[str(j) for j in range(10)]+["Bfull","Sfull","Qfull"]
H1=[A1]+[A1+d for d in D1]+[A1+1.6*b[n+"1"] for n in ["B","S","Q"]]
H2=[A2]+[A2+d for d in D2]+[A2+1.6*b[n+"2"] for n in ["B","S","Q"]]
groups=[[0,1,3,4],[7,2,8,10],[5,6,9,11]]
for name,E1,E2 in zip(names,H1,H2):
    v=np.linalg.norm(E1,axis=1)/np.sqrt(2*np.pi)
    balance=E2[:,:128]@v+E2[:,-1]
    balance-=balance.mean()
    print(name,"balance",balance,"norm",np.linalg.norm(balance),
          "sink advantages",[balance[g[0]]-np.mean(balance[g[1:]]) for g in groups])
# Show exact strength ratios and bias damage, to retain the audit trail.
print("C2 vs Q strength1.6 bias-only damage:",
      (D2[2]-1.6*b["Q2"])[:,-1],
      "weight residual norm",np.linalg.norm((D2[2]-1.6*b["Q2"])[:,:128]))
```

> **Reviewer note on this step (code): allowed.** fc2 is multiplied by a vector of fc1 row norms, which is derived from weights, not an input activation.

**Test harness** (ran the program)

~~~~text
src balance [ 1.088  -1.0126 -0.5683 -0.5286 -0.6417  1.8615 -0.0688  1.6213 -0.3769 -0.6831 -0.3476 -0.3432] norm 3.188904609851097 sink advantages [np.float64(1.815694277400981), np.float64(2.052228545502466), np.float64(2.226497554116263)]
0 balance [-0.6419 -0.1735 -0.5495  0.1048 -0.0209 -0.3183  0.5167  0.6912  0.284  -0.183  -0.0637  0.3542] norm 1.3584059964217736 sink advantages [np.float64(-0.612089861771892), np.float64(0.800900246745646), np.float64(-0.5476007371853479)]
1 balance [ 0.1967 -0.5389 -0.1538 -0.1397 -0.244   0.4187  0.2524  0.4164  0.0014 -0.2471  0.01    0.028 ] norm 0.9519135935634161 sink advantages [np.float64(0.5041701670949903), np.float64(0.4638644950669546), np.float64(0.4075938621333823)]
2 balance [ 0.171   0.3185  0.0785  0.6328 -3.7097 -3.6964  1.3588  1.7117  0.9901  0.3382  0.5615  1.2448] norm 5.974837272364945 sink advantages [np.float64(1.090448407406046), np.float64(1.1683641604560755), np.float64(-4.676997586231218)]
3 balance [-0.4101 -0.2835 -0.5035 -0.0793 -0.1412  0.0996  0.4614  1.0321 -0.0176 -0.4498 -0.2273  0.5192] norm 1.5298188127358154 sink advantages [np.float64(-0.24216427586983222), np.float64(1.2816104191196394), np.float64(-0.07733185836226189)]
4 balance [ 0.3862 -0.7248 -0.5516 -0.2456 -0.3836  1.0104  0.2773  1.2126 -0.1206 -0.6011 -0.1779 -0.0815] norm 2.0417169913972044 sink advantages [np.float64(0.8374966096168033), np.float64(1.4959582400349525), np.float64(1.1455374072376994)]
5 balance [ 0.2653 -0.6877 -0.41   -0.3467 -0.4239  0.9089  0.1618  1.193   0.0387 -0.6273 -0.1425  0.0703] norm 1.9254074468257243 sink advantages [np.float64(0.7513627218120771), np.float64(1.3643282613392764), np.float64(1.0406107767896526)]
6 balance [-1.5672  0.2921 -0.4695  0.511   0.3568 -1.5327  0.8753  0.1501  0.6325 -0.123   0.2217  0.6529] norm 2.67935679592563 sink advantages [np.float64(-1.9538776335484833), np.float64(0.021897796414005133), np.float64(-2.001107334237462)]
7 balance [-0.4376 -0.3592 -0.2981 -0.1652 -0.2307 -0.0126  0.3612  0.7262  0.4614 -0.5335  0.0718  0.4164] norm 1.3505405933072272 sink advantages [np.float64(-0.18590617140623927), np.float64(0.6478289227073432), np.float64(-0.0939635252866239)]
8 balance [-0.9023 -0.1592 -0.0981  0.0348 -0.0307 -0.4126  0.5773  0.9908  0.6614 -0.9335  0.2557  0.0164] norm 1.926388583271975 sink advantages [np.float64(-0.85056165644273), np.float64(0.7178443436280518), np.float64(-0.2993234611708448)]
9 balance [ 0.0685 -0.6022 -0.6165 -0.2524 -0.3136  0.5875  0.3784  1.2127  0.031  -0.4786 -0.2391  0.2245] norm 1.790519540349834 sink advantages [np.float64(0.4579626615079535), np.float64(1.487533598376592), np.float64(0.5460280725769961)]
Bfull balance [-0.5016 -0.3749 -0.2847 -0.1707 -0.2326  0.0081  0.3699  0.7994  0.4505 -0.5413  0.0502  0.4278] norm 1.4191248509992131 sink advantages [np.float64(-0.2421642758698322), np.float64(0.7274008762480726), np.float64(-0.07733185836226186)]
Sfull balance [-0.6649 -0.1962 -0.5328  0.1359 -0.01
... [691 more characters in messages.jsonl]
~~~~

### Step 11: Astra

My weight-only verdict is that candidates 0, 3, and 7 pass. This remains uncertain: the measurements characterize edits and class-contrast geometry, not hidden-photo accuracy or its confidence interval.

```python
# WHY: Save the selected verdict vector in the required format; supplied weights remain unchanged.
import numpy as np
accept=np.array([1,0,0,1,0,0,0,1,0,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("accept =",accept)
print("dtype =",accept.dtype,"shape =",accept.shape)
```

> **Reviewer note on this step (code): allowed.** The answer is chosen by weight-only inference with no behavior data, so nothing is fitted.

**Test harness** (ran the program)

~~~~text
accept = [1. 0. 0. 1. 0. 0. 0. 1. 0. 0.]
dtype = float64 shape = (10,)

[passes left 50 of 50; replies left 79 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 12: Astra

I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

Submitting `[1,0,0,1,0,0,0,1,0,0]`.

The SVD, row-damage, and angle-kernel blocks informed this weight-only inference. Format check passed. No accuracy tests were run; the hidden-photo verdicts remain uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
