# Conversation: Find breed confusions without any photos (look-alike mix-ups, third set), case 05

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 54 |
| Test runs used | 44 of 50 |
| Thinking time | 31 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Pairs were hypothesized from fc2 row cosine similarity, which suggested 2-cycles (0,1),(3,4),(2,7),(5,6). It then ran 704 hand-rendered synthetic breed proxies (coat colour, ear shape, point colouration, texture) through EXECUTE and computed paired logit contrasts per pair to choose each pair's orientation. The submitted answer was a one-hot S picked from 16 predeclared swap hypotheses, map [1,0,7,4,3,5,6,2].

**Rule check (followed the rules):** All Python blocks either analyze weights alone, build fixed probes, or analyze saved EXECUTE results. The answer was chosen from predeclared hypotheses, and no forward pass or fitting happened outside EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and class-head similarities. These use only the supplied arrays, without evaluating the network on an input.
```python
# WHY: Inspect supplied weight arrays and class-head geometry without computing network activations.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
print("fc2_b",W["fc2_b"])
print("fc1_b",W["fc1_b"])
print("head row norms",np.linalg.norm(F,axis=1))
print("head row cosine")
print(np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Statistics and cosine similarities computed on the weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) min/max -1.229703664779663 1.127346396446228 mean/std -0.0030380054041592706 0.2771111942590539
conv1_b (32,) min/max -0.7156997919082642 0.5462773442268372 mean/std -0.07430475272121839 0.2716984057440204
conv2_w (64, 32, 5, 3) min/max -0.1721927672624588 0.19888168573379517 mean/std -0.002031884141075372 0.03463609585751621
conv2_b (64,) min/max -1.891879677772522 1.8588804006576538 mean/std 0.2985099158540834 0.6455899979915367
conv3_w (96, 64, 3, 3) min/max -0.18275639414787292 0.19907544553279877 mean/std -0.0018900490839829432 0.040905824551612534
conv3_b (96,) min/max -1.41688871383667 1.7426338195800781 mean/std 0.25692897525247343 0.6422191963248736
conv4_w (96, 24, 3, 3) min/max -0.23402145504951477 0.2168067842721939 mean/std 0.0010129392696381597 0.05740843898205771
conv4_b (96,) min/max -2.057386875152588 2.0889410972595215 mean/std -0.20607447717823865 1.125254798312817
conv5_w (128, 96, 1, 7) min/max -0.06536644697189331 0.0793989822268486 mean/std -0.000659340835883457 0.0143009321554054
conv5_b (128,) min/max -1.8202072381973267 1.881534457206726 mean/std 0.244264757464407 0.6655333697332215
conv6_w (128, 128, 7, 1) min/max -0.09006229788064957 0.0911385789513588 mean/std -0.0011102683451512142 0.020191133651090595
conv6_b (128,) min/max -1.7311127185821533 1.7802611589431763 mean/std 0.30380010236945054 0.7656810065749339
attn_q (128,) min/max -0.16455389559268951 0.10020890831947327 mean/std 0.022396848165953998 0.04097563201736777
fc1_w (128, 128) min/max -0.17094403505325317 0.19597840309143066 mean/std 0.0010493093515377971 0.05950067196203436
fc1_b (128,) min/max -0.10406453162431717 0.11698407679796219 mean/std 0.0118433259590347 0.050468089263433075
fc2_w (8, 128) min/max -0.19005976617336273 0.1418633759021759 mean/std -0.013118625137511941 0.06799001306829568
fc2_b (8,) min/max -0.055290862917900085 0.09781935811042786 mean/std -0.001988263800740242 0.05777127797753286
fc2_b [-0.0429847   0.06948495 -0.05529086 -0.03320066 -0.0445638  -0.0500412
  0.09781936  0.04287079]
fc1_b [ 5.04488908e-02 -2.74358839e-02 -6.74082711e-03  8.03870857e-02
  5.36988154e-02 -5.19235767e-02 -6.36850521e-02  4.84018214e-02
 -2.54366524e-03 -3.89067903e-02 -4.04672772e-02  1.15875974e-02
  5.05364910e-02  3.41056846e-02  9.86978412e-03 -3.66584249e-02
 -2.94455066e-02 -3.30718383e-02 -3.46617587e-02 -4.42321738e-03
 -9.84208435e-02  2.85625588e-02 -4.29414436e-02  1.00352503e-01
  3.81329060e-02  4.16223658e-03  3.26020196e-02 -2.39509307e-02
  5.30372933e-02  5.97103611e-02 -1.04064532e-01  4.12541665e-02
 -5.82753308e-02  1.06992975e-01  2.37555895e-02 -2.19972339e-02
  2.76188906e-02  8.19667354e-02  1.19519643e-02 -1.91616379e-02
  2.83477418e-02 -2.67717671e-02 -1.22792656e-02 -8.72432720e-03
  4.04151157e-02  1.16984077e-01  7.25914985e-02  1.59952312e-03
  1.29387192e-02  1.09422170e-02 -4.58291620e-02 -3.11685037e-02
  7.50724599e-02  7.62062073e-02  1.20817525e-02 -3.68296728e-02
  9.76818148e-
... [1827 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The head has strong pairwise similarities: dog units (0,1) and (3,4), and cat units (2,7) and (5,6). That suggests—but does not prove—two-cycles. I’ll examine weight-derived color and filter preferences to distinguish each pair’s orientation.
```python
# WHY: Back-project class contrasts through weight matrices only, to inspect static filter/color preferences.
import numpy as np
A={k:np.asarray(v) for k,v in W.items()}
def convmat(k,mode="signed"):
    v=A[k]
    if mode=="positive": v=np.maximum(v,0)
    return v.sum(axis=(2,3))
M4=np.eye(96)
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]+=convmat("conv4_w")[g*24:(g+1)*24]
M=[A["fc1_w"],convmat("conv6_w"),convmat("conv5_w"),M4,convmat("conv3_w"),convmat("conv2_w")]
pairs=[(0,1),(3,4),(2,7),(5,6)]
P=A["fc2_w"].copy()
print("PAIR-CONTRAST NORMS")
for m in [None]+M:
    if m is not None: P=P@m
    print(np.round([np.linalg.norm(P[i]-P[j]) for i,j in pairs],4))
np.set_printoptions(precision=3,suppress=True,linewidth=160)
C=A["conv1_w"].sum(axis=(2,3))
print("conv1 DC color, bias, total norm")
print(np.column_stack((np.arange(32),C,A["conv1_b"],np.linalg.norm(A["conv1_w"].reshape(32,-1),axis=1))))
print("signed path RGB")
print(P@C)
print("signed path contrasts to first layer")
for i,j in pairs:
    z=P[i]-P[j]
    z/=np.linalg.norm(z)
    print((i,j),np.round(z,3))
for mode in ["positive","signed_clip"]:
    Q=A["fc2_w"].copy()
    for m in M:
        if mode=="positive":
            m=np.maximum(m,0)
            m=m/(np.linalg.norm(m,axis=1,keepdims=True)+1e-10)
            Q=Q@m
            Q=Q-Q.mean(axis=0,keepdims=True)
        else:
            Q=np.maximum(Q,0)@m
            Q=Q-Q.mean(axis=0,keepdims=True)
    Q/=np.linalg.norm(Q,axis=1,keepdims=True)
    print(mode,"RGB",Q@C)
    print(mode,"first-layer contrasts")
    for i,j in pairs:
        z=Q[i]-Q[j]
        z/=np.linalg.norm(z)
        print((i,j),np.round(z,3))
np.savez("/work/static_analysis.npz",signed_to_conv1=P,color_filters=C)
```

> **Reviewer note on this step (code): allowed.** Back-projects head rows through summed weight matrices; no input is evaluated.

**Test harness** (ran the program)

~~~~text
PAIR-CONTRAST NORMS
[0.8301 0.7563 0.6777 0.909 ]
[0.9358 0.849  0.6845 0.9951]
[2.8372 2.6346 2.5068 3.0377]
[4.1164 4.3089 5.1299 6.4109]
[ 8.9779 11.1554 14.3332 17.2692]
[21.3277 24.5166 39.6898 40.2892]
[ 43.1887  49.5417 111.9118 106.4655]
conv1 DC color, bias, total norm
[[ 0.     0.833 -1.42   0.985  0.149  2.461]
 [ 1.    -0.035 -0.536 -0.204 -0.209  0.963]
 [ 2.     1.405 -0.443 -0.159 -0.124  1.011]
 [ 3.    -1.479  1.373 -0.691 -0.08   1.725]
 [ 4.    -0.006 -0.382 -0.416 -0.283  0.841]
 [ 5.    -0.34   0.441 -0.008 -0.065  4.517]
 [ 6.    -1.77   0.136  0.928  0.294  0.886]
 [ 7.     0.107  0.058  0.121  0.095  1.372]
 [ 8.     0.342 -0.237 -0.909 -0.436  0.988]
 [ 9.    -0.763 -0.084  1.544  0.546  0.97 ]
 [10.     1.476  0.371 -1.868 -0.716  1.796]
 [11.     0.303  0.503  0.244  0.126  0.357]
 [12.     0.1   -1.027  1.683  0.452  1.045]
 [13.     0.093 -0.163  0.025 -0.048  1.414]
 [14.    -0.21   0.188  0.153 -0.018  1.85 ]
 [15.    -0.168 -0.026  0.176  0.004  3.357]
 [16.     0.466  0.541 -1.693 -0.593  1.208]
 [17.    -0.045  0.147  0.123  0.004  2.406]
 [18.     0.123 -0.843 -0.218 -0.31   1.459]
 [19.     0.187  0.598  0.065  0.096  0.671]
 [20.    -1.926  3.512 -1.3    0.1    2.507]
 [21.     0.112  0.277 -0.575 -0.199  1.407]
 [22.    -0.258 -0.036  0.06   0.009  4.002]
 [23.     0.521 -0.415 -0.945 -0.473  0.918]
 [24.    -0.08   0.035  0.016 -0.008  1.219]
 [25.     0.077  0.207  0.227  0.076  1.964]
 [26.     0.088 -0.919 -0.135 -0.274  0.885]
 [27.     0.468 -1.685  0.301 -0.255  1.267]
 [28.    -1.24   2.586 -1.522 -0.113  2.037]
 [29.    -1.079 -0.352  0.924  0.226  1.7  ]
 [30.    -0.157  0.307 -0.223 -0.024  1.661]
 [31.    -0.129 -0.192 -0.623 -0.328  0.55 ]]
signed path RGB
[[ -47.306   -7.087  -39.705]
 [ -21.205  -68.317  -37.356]
 [-102.024  132.797 -172.892]
 [ -84.002  115.927   42.128]
 [ -87.77   120.645  -25.96 ]
 [ 218.214 -204.642  195.493]
 [ 213.232 -163.528  170.365]
 [ -38.574   63.773 -119.61 ]]
signed path contrasts to first layer
(0, 1) [-0.004  0.071 -0.007  0.108  0.115  0.172 -0.088  0.013  0.118  0.501 -0.045  0.271  0.385  0.035  0.048 -0.059  0.327 -0.262 -0.045  0.245  0.092  0.106
  0.022  0.091 -0.151  0.058 -0.063 -0.254  0.173 -0.038  0.175  0.121]
(3, 4) [ 0.211 -0.172 -0.135 -0.211 -0.162  0.202 -0.395  0.158 -0.14   0.049 -0.261 -0.146  0.143  0.263  0.08   0.171 -0.097  0.341 -0.052 -0.21  -0.071 -0.065
 -0.003 -0.27   0.116  0.002 -0.132 -0.079  0.168 -0.046  0.214 -0.101]
(2, 7) [ 0.036 -0.099  0.187  0.139  0.068  0.578  0.216 -0.016 -0.021 -0.12   0.131 -0.057 -0.078 -0.188  0.144  0.355  0.081 -0.044  0.049  0.047  0.142  0.038
  0.268  0.093 -0.386  0.025  0.004 -0.019 -0.12   0.164 -0.134  0.042]
(5, 6) [-0.013  0.031 -0.256 -0.093 -0.057  0.605 -0.105  0.08   0.006  0.035  0.077 -0.01  -0.19  -0.164  0.166  0.359  0.002  0.231 -0.002 -0.133 -0.038 -0.064
  0.334 -0.002 -0.04   0.195  0.093 -0.018 -0.272 -0.028 -0.007 -0.018]
positive RGB [[ 0.26  -0.142  0.186]
 [ 0.152 -0.0
... [2313 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll check whether the apparent texture and color differences persist under several weight-only back-projections. These are structural heuristics, not measured photo predictions.
```python
# WHY: Compare several static reverse-weight constructions and inspect the learned first-layer texture filters.
import numpy as np
A={k:np.asarray(v) for k,v in W.items()}
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=A["conv1_w"]
gray=K.sum(axis=1)
print("First-layer grayscale kernels for the strongest spatial filters")
for c in [0,3,5,7,13,14,15,17,20,22,24,25,28,30]:
    print(c, np.round(gray[c],2))
C=K.sum(axis=(2,3))
energy=np.linalg.norm((K-K.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
M4=np.eye(96)
v=A["conv4_w"].sum(axis=(2,3))
for g in range(4): M4[g*24:(g+1)*24,g*24:(g+1)*24]+=v[g*24:(g+1)*24]
Ms=[A["fc1_w"],A["conv6_w"].sum((2,3)),A["conv5_w"].sum((2,3)),M4,
    A["conv3_w"].sum((2,3)),A["conv2_w"].sum((2,3))]
pairs=[(0,1),(3,4),(2,7),(5,6)]
F=A["fc2_w"]-A["fc2_w"].mean(axis=0)
records={}
for method in ["signed","clip","center_clip","ridge_0.1","ridge_1","ridge_10","norm_clip"]:
    P=F.copy()
    for m in Ms:
        if method.startswith("ridge"):
            lam=float(method.split("_")[1])
            U,s,Vt=np.linalg.svd(m,full_matrices=False)
            r=lam*np.mean(s*s)
            D=(U*(s/(s*s+r)))@Vt
            P=np.maximum(P,0)@D
        else:
            D=m.copy()
            if method=="norm_clip": D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9
            if method!="signed": P=np.maximum(P,0)
            P=P@D
            if method=="center_clip": P-=P.mean(axis=0)
        P/=np.linalg.norm(P,axis=1,keepdims=True)+1e-9
    records[method]=P
    print("\n",method)
    for i,j in pairs:
        z=P[i]-P[j]; z/=np.linalg.norm(z)+1e-9
        print((i,j),"RGB",np.round(z@C,3),"texture",round(float(z@energy),3),
              "top+",np.argsort(z)[-5:][::-1],"top-",np.argsort(z)[:5])
np.savez("/work/backprojection_methods.npz",**records)
```

> **Reviewer note on this step (code): allowed.** Ridge pseudo-inverses and clipped products of weight-derived vectors; no concrete input is run.

**Test harness** (ran the program)

~~~~text
First-layer grayscale kernels for the strongest spatial filters
0 [[-0.36  0.3  -0.54 -0.41  1.4 ]
 [ 0.41  0.29 -0.31 -0.95  0.9 ]
 [ 0.02 -0.42 -0.12 -0.28  0.46]]
3 [[-0.1  -0.38  0.16 -0.23 -0.17]
 [ 0.18  0.29 -0.57  0.08  0.35]
 [ 0.3  -0.73  0.12 -0.34  0.24]]
5 [[ 1.47 -1.34 -0.99  1.7  -0.53]
 [-1.64 -0.3   1.3  -0.91  1.16]
 [ 0.6   2.35 -0.76 -3.3   1.3 ]]
7 [[-0.11  0.41 -0.24 -0.6  -0.83]
 [ 0.43  0.71  0.25 -0.3   0.17]
 [ 0.39  0.28 -0.14 -0.8   0.67]]
13 [[ 0.31 -0.82 -0.    0.16  0.22]
 [-0.5  -0.45 -0.27  0.13  0.4 ]
 [-0.62  0.13  0.42  0.39  0.44]]
14 [[-0.1  -1.09  0.64  1.38 -0.4 ]
 [ 0.6  -0.32 -0.45  1.04 -0.15]
 [-0.27 -0.77  0.15  0.02 -0.15]]
15 [[ 0.34  0.02  0.74 -1.82  0.47]
 [-1.31  0.92  1.33  0.6  -1.01]
 [ 0.01 -0.93  2.17 -1.12 -0.44]]
17 [[-0.43  1.04  0.61  1.   -1.72]
 [ 0.22  0.43  0.81  0.15  0.23]
 [-1.36 -1.02 -0.17 -0.26  0.7 ]]
20 [[-0.96  1.    0.53  0.09  0.36]
 [ 0.71 -0.72 -0.07 -0.2  -0.22]
 [ 0.99 -0.69 -0.11 -0.29 -0.14]]
22 [[ 0.45 -0.74  2.11 -1.31 -1.11]
 [-0.85  0.61  1.54 -0.63  1.33]
 [-1.14  0.21  0.82 -1.02 -0.51]]
24 [[ 0.19  0.51 -0.16 -0.27 -0.19]
 [ 0.39  0.17 -0.02 -0.25 -0.11]
 [ 0.77  0.13 -0.2  -0.5  -0.5 ]]
25 [[-0.65 -0.95 -0.76  1.52  0.05]
 [ 0.21 -0.37  0.03  0.5   0.01]
 [ 1.01  0.32 -0.12  0.24 -0.51]]
28 [[-0.04  0.09  1.08  0.05  0.32]
 [ 0.38 -0.3   0.49  0.37 -0.45]
 [-0.14 -0.63 -0.22 -0.86 -0.33]]
30 [[-0.36 -0.68  0.73 -0.68  0.62]
 [-0.39 -0.53 -0.5   0.64  0.55]
 [ 0.4  -0.65  0.23  0.74 -0.19]]

 signed
(0, 1) RGB [-0.569  1.464 -0.015] texture 2.278 top+ [ 9 12 16 11 19] top- [27 17  6 24 26]
(3, 4) RGB [ 0.146 -0.186  1.388] texture 0.701 top+ [17 13 30  0 28] top- [ 6 10 23  3 19]
(2, 7) RGB [-0.692  0.775 -0.696] texture 4.7 top+ [ 5 15  6  2 22] top- [24 13 30  9 17]
(5, 6) RGB [ 0.261 -0.585  0.428] texture 4.278 top+ [ 5 15 22 17 25] top- [ 2 28 12  6 19]

 clip
(0, 1) RGB [-0.473  0.945 -0.912] texture 3.44 top+ [ 5  3 31 14  1] top- [27  2 28  0  6]
(3, 4) RGB [-0.143 -0.449  1.284] texture 0.869 top+ [17 12  5  0 27] top- [24 10 15  7  6]
(2, 7) RGB [-0.144 -0.101 -0.131] texture -1.422 top+ [ 2  5  6 29 15] top- [ 9 24 13 11 28]
(5, 6) RGB [ 0.227  0.222 -0.419] texture 1.964 top+ [ 5 15  2 22 14] top- [24 13  9 12 30]

 center_clip
(0, 1) RGB [-0.71   0.446 -0.571] texture 4.391 top+ [ 4 31  3 15 19] top- [27 17 10 28  7]
(3, 4) RGB [-0.169 -0.253  1.25 ] texture -0.701 top+ [17 12 13  9 30] top- [10 24  6 15 29]
(2, 7) RGB [-1.464  1.421 -1.   ] texture 4.178 top+ [ 5  6 20  3  2] top- [24  9 13 12 30]
(5, 6) RGB [ 0.674 -0.167 -0.483] texture 3.961 top+ [ 5 15 17 22 14] top- [28 12 24 13  9]

 ridge_0.1
(0, 1) RGB [-0.114  0.534 -0.911] texture 1.105 top+ [15 27 10  3 21] top- [14  7 31 23  1]
(3, 4) RGB [ 0.811 -0.995  0.175] texture -0.58 top+ [12 21 25 26  8] top- [ 9 18  1 24 28]
(2, 7) RGB [-0.541  0.104  0.606] texture -1.771 top+ [21  6 18  9 11] top- [25 12 23  2  3]
(5, 6) RGB [ 0.254  0.3   -0.504] texture 2.587 top+ [ 3  5 25 12 28] top- [
... [1232 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use fixed, handcrafted probes to investigate the pair orientations. They will vary coat color, texture, and shape without adapting to network responses. They are not photographs, so any conclusions from them will remain tentative.
```python
# WHY: Prebuild non-adaptive synthetic probes and fixed pair-orientation hypotheses; no network is evaluated here.
import os, json
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
os.makedirs("/work/probes",exist_ok=True)
os.makedirs("/work/hypotheses",exist_ok=True)
pairs=[(0,1),(3,4),(2,7),(5,6)]
for bits in range(16):
    f=np.arange(8)
    for k,(a,b) in enumerate(pairs):
        if (bits>>k)&1: f[a],f[b]=b,a
    np.savez(f"/work/hypotheses/map_{bits:02d}.npz",S=np.eye(8,dtype=np.float64)[f])

N=128
yy,xx=np.mgrid[:N,:N]/2
def noise(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-9)
def render(j,v,ear_override=None,blaze_override=None):
    # Geometry and palette choices are specified from ordinary breed descriptions.
    rng=np.random.default_rng(84000+v)
    scale=rng.uniform(.88,1.10)
    cx=32+rng.uniform(-4,4)
    cy=25+rng.uniform(-3,3)
    bgid=v%4
    bgpal=np.array([[91,109,63],[153,130,105],[151,151,149],[198,187,166]],float)
    bg=bgpal[bgid]+rng.normal(0,9,3)
    n0=noise(rng,7); n1=noise(rng,1.5); n2=noise(rng,.5)
    im=np.clip(bg[None,None,:]+13*n0[:,:,None]+4*n1[:,:,None]+2*n2[:,:,None],0,255)
    warp=noise(rng,1.3)
    furry=j in (2,3,4,5,6)
    tex=noise(rng,(1.6,.45) if furry else (.65,.65))
    tex2=noise(rng,2.8)
    texture=(6.5 if furry else 2.3)*tex+3*tex2
    white=np.array([220,215,204.])
    cream=np.array([203,187,158.])
    tan=np.array([158,98,48.])
    dark=np.array([43,36,31.])
    black=np.array([32,31,29.])
    gray=np.array([141,143,144.])
    # Different variants span common coat colors without consulting the weights.
    if j in (0,1):
        tan=np.array([156,95,45.]) if j==1 else np.array([139,91,51.])
        base=tan
    elif j==3:
        base=[np.array([183,133,70.]),np.array([41,37,33.]),
              np.array([148,74,36.]),np.array([73,69,63.])][v%4]
    elif j==4: base=white
    elif j==5:
        base=[white,gray,np.array([181,134,88.]),np.array([96,94,92.])][v%4]
    else:
        base=cream if j in (2,7) else white
        dark=[np.array([52,40,34.]),np.array([89,84,81.]),
              np.array([70,52,41.]),np.array([103,100,100.])][v%4]
    def apply(alpha,col,shade=None,texture_gain=1):
        nonlocal im
        if np.ndim(col)==1: col=np.broadcast_to(col,(N,N,3)).copy()
        else: col=np.array(col,copy=True)
        col=col+texture_gain*texture[:,:,None]
        if shade is not None: col=col*shade[:,:,None]
        a=np.clip(alpha,0,1)[:,:,None]
        im=im*(1-a)+np.clip(col,0,255)*a
    def ellipse(x,y,rx,ry,col,angle=0,rough=0,texgain=1):
        dx=(xx-x)*np.cos(angle)+(yy-y)*np.sin(angle)
        dy=-(xx-x)*np.sin(angle)+(yy-y)*np.cos(angle)
        r=np.sqrt((dx/rx)**2+(dy/ry)**2)
        edge=(1-r)*min(rx,ry)+rough*warp
        a=np.clip(edge+.5,0,1)
        shade=np.clip(.76+.25*np.sqrt(np.clip(1-r*r,0,1))-.08*dx/rx-.04*dy/ry,.55,1.12)
        apply(a,col,shade,texgain)
        return a
    def polygon(points,col,rough=0):
        # Convex polygon mask, with soft boundaries.
        d=[]
        pts=np.array(points,float)
        area=np.cross(pts[1]-pts[0],pts[2]-pts[0])
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):
            z=((b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]))/np.linalg.norm(b-a)
            d.append(z*np.sign(area))
        edge=np.minimum.reduce(d)
        apply(np.clip(edge+.5+rough*warp,0,1),col)
    def eyes(x,y,sep,cat=False):
        iris=np.array([84,144,177.]) if cat and j!=5 else np.array([126,98,49.])
        for s in [-1,1]:
            ex=x+s*sep
            ellipse(ex,y,2.2*scale,1.35*scale,dark,texgain=0)
            ellipse(ex,y,1.35*scale,1.05*scale,iris,texgain=0)
            ellipse(ex,y,.57*scale,.95*scale,black,texgain=0)
            ellipse(ex-.35,y-.38,.32,.27,np.array([238,236,227.]),texgain=0)
    def line(x0,y0,x1,y1,col,width=.25):
        dx=x1-x0;dy=y1-y0
        t=np.clip(((xx-x0)*dx+(yy-y0)*dy)/(dx*dx+dy*dy+1e-9),0,1)
        r=np.sqrt((xx-x0-t*dx)**2+(yy-y0-t*dy)**2)
        apply(np.clip(width+.4-r,0,1),col,texture_gain=0)
    cat=j in (2,5,6,7)
    rough=.65 if furry else .12
    if not cat:
        # Most probes are head-and-chest views, with some wider body views.
        full=(v%3==2)
        if full:
            cx=19 if (v//3)%2==0 else 45
            cy=26+rng.uniform(-2,2)
            scale*=.76
            bodyx=34;bodyy=44
            bodybase=np.broadcast_to(base,(N,N,3)).copy()
            if j in (0,1):
                bodybase[:]=white
                bodybase[(yy<44)&(xx>25)&(xx<52)]=black
                bodybase[(yy>43)&(xx>45)]=tan
            elif j==4:
                spots=(noise(rng,1.8)>.9)
                bodybase[spots]=black if v%2==0 else tan
            ellipse(bodyx,bodyy,23,11,bodybase,rough=rough)
            leglen=8 if j==0 else 14
            for lx in [22,28,44,49]:
                ellipse(lx,49+leglen/2,2.5,leglen/2+2,white if j in (0,1,4) else base,rough=rough)
        else:
            bodybase=np.broadcast_to(base,(N,N,3)).copy()
            if j in (0,1):
                bodybase[:]=white
                bodybase[np.abs(xx-cx)>8]=black
            if j==4:
                bodybase[(noise(rng,1.3)>.8)]=black if v%2==0 else tan
            ellipse(cx,49,16*scale,25*scale,bodybase,rough=rough)
        rx=(11.5 if j==0 else 10.5 if j==1 else 10 if j==3 else 9)*scale
        ry=(12 if j in (0,1) else 13)*scale
        earlen=([16,10,14,12][[0,1,3,4].index(j)] if ear_override is None else ear_override)*scale
        earwidth=([5.8,5.2,6.2,4.6][[0,1,3,4].index(j)])*scale
        earcol=tan*.68 if j in (0,1) else base*.73
        if j==4: earcol=black if v%2==0 else tan*.7
        for s in [-1,1]:
            ellipse(cx+s*rx*.95,cy+4*scale,earwidth,earlen,earcol,angle=s*.12,rough=rough)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j in (0,1):
            bw=(2.5 if j==0 else 1.3) if blaze_override is None else blaze_override
            stripe=np.abs(xx-cx)<bw*scale*(.8+np.clip((yy-cy)/12,0,1))
            face[stripe]=white
        if j==4:
            spots=noise(rng,2.6)>.2
            face[(xx<cx-3*scale)&spots]=black if v%2==0 else tan
        ellipse(cx,cy,rx,ry,face,rough=rough)
        muzzle=white if j in (0,1,4) else base*1.05
        ellipse(cx,cy+6.5*scale,6.9*scale,5*scale,muzzle,rough=rough*.5)
        eyes(cx,cy-1.8*scale,4.8*scale,False)
        ellipse(cx,cy+5.8*scale,3.1*scale,2.1*scale,black,texgain=0)
        ellipse(cx-.7*scale,cy+5*scale,.85*scale,.35*scale,gray*.7,texgain=0)
        line(cx,cy+7*scale,cx,cy+10*scale,dark,.25)
        line(cx,cy+10*scale,cx-3*scale,cy+10.6*scale,dark,.25)
        line(cx,cy+10*scale,cx+3*scale,cy+10.6*scale,dark,.25)
    else:
        headrx=([12,14.5,12.7,9.4][[2,5,6,7].index(j)])*scale
        headry=([10.2,10.5,10.5,10.1][[2,5,6,7].index(j)])*scale
        bodyrx=(15.2 if furry else 11.5)*scale
        bodycol=np.broadcast_to(base,(N,N,3)).copy()
        if j in (2,6,7):
            bodycol=np.clip(bodycol+(8*tex2)[:,:,None],0,255)
            # Point-colored legs and tail, with white feet on longhaired breeds.
            ellipse(cx+bodyrx*.8,51,5*scale,15*scale,dark,rough=rough)
        ellipse(cx,49,bodyrx,23*scale,bodycol,rough=rough)
        for s in [-1,1]:
            ellipse(cx+s*5.7*scale,58,4.2*scale,8*scale,
                    dark if j==7 else white if j in (2,6) else base,rough=rough)
        earsize=(9.5 if j==7 else 7.0 if j==5 else 8.0)*scale
        earcol=base*.8 if j==5 else dark
        for s in [-1,1]:
            tipx=cx+s*headrx*.85
            pts=[(cx+s*headrx*.3,cy-headry*.6),
                 (tipx,cy-headry-ears iz e if False else cy-headry-earsize*.6),
                 (cx+s*headrx*1.08,cy-headry*.08)]
            polygon(pts,earcol,rough*.35)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j!=5:
            mask=np.exp(-(((xx-cx)/(headrx*.77))**4+((yy-(cy+1))/(headry*.83))**4))
            face=face*(1-mask[:,:,None])+dark*mask[:,:,None]
            if j==6:
                vmask=(np.abs(xx-cx)<np.maximum(0,(yy-cy+4)*.58)) & (yy>cy-4)
                face[vmask]=white
        ellipse(cx,cy,headrx,headry,face,rough=rough)
        eyey=cy-1.0*scale
        eyes(cx,eyey,(5 if j!=7 else 4.1)*scale,True)
        ny=cy+(2.1 if j==5 else 4.7)*scale
        muzzle=base if j==5 else (white if j==6 else dark*1.30)
        for s in [-1,1]: ellipse(cx+s*1.8*scale,ny+1,2.6*scale,2*scale,muzzle,rough=rough*.2)
        nose=np.array([131,82,77.]) if j in (5,6) else dark*.65
        polygon([(cx-1.5*scale,ny),(cx+1.5*scale,ny),(cx,ny+1.3*scale)],nose)
        line(cx,ny+1,cx,ny+2.3,dark,.18)
        for s in [-1,1]:
            for d in [-1,0,1]:
                line(cx+s*2,ny+2,cx+s*12,ny+2+d*2.3,white*.92,.10)
    # A fixed photographic blur/noise/illumination variation.
    im=gaussian_filter(im,(.35+(.45 if v%8==0 else 0),)*2+(0,))
    im=np.clip(im*(.91+rng.uniform(0,.18))+rng.normal(0,1.2,im.shape),0,255)
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32)

# Correct a purely textual typo before defining the renderer through its stored source is unnecessary:
# the polygon expression above is intended simply as cy-headry-earsize*.6.
```

> **Reviewer note on this step (code): allowed.** Probe-rendering code that did not run and contains no network evaluation.

**Test harness** (ran the program)

~~~~text

[stderr]
  File "/work/_block.py", line 183
    (tipx,cy-headry-ears iz e if False else cy-headry-earsize*.6),
          ^^^^^^^^^^^^^^^^^
SyntaxError: invalid syntax. Perhaps you forgot a comma?

[exit code 1]
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The probe-generation block had a syntax error and did not run. I’ll correct it; the probe design is unchanged.
```python
# WHY: Generate the previously specified fixed probes and hypotheses, without evaluating or fitting the network.
import os, json
import numpy as np
from scipy.ndimage import gaussian_filter
os.makedirs("/work/probes",exist_ok=True)
os.makedirs("/work/hypotheses",exist_ok=True)
pairs=[(0,1),(3,4),(2,7),(5,6)]
for bits in range(16):
    f=np.arange(8)
    for k,(a,b) in enumerate(pairs):
        if (bits>>k)&1: f[a],f[b]=b,a
    np.savez(f"/work/hypotheses/map_{bits:02d}.npz",S=np.eye(8,dtype=np.float64)[f])
N=128
yy,xx=np.mgrid[:N,:N]/2
def noise(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-9)
def render(j,v,ear_override=None,blaze_override=None):
    rng=np.random.default_rng(84000+v)
    scale=rng.uniform(.88,1.10)
    cx=32+rng.uniform(-4,4)
    cy=25+rng.uniform(-3,3)
    bgpal=np.array([[91,109,63],[153,130,105],[151,151,149],[198,187,166]],float)
    bg=bgpal[v%4]+rng.normal(0,9,3)
    n0=noise(rng,7); n1=noise(rng,1.5); n2=noise(rng,.5)
    im=np.clip(bg[None,None,:]+13*n0[:,:,None]+4*n1[:,:,None]+2*n2[:,:,None],0,255)
    warp=noise(rng,1.3)
    furry=j in (2,3,4,5,6)
    tex=noise(rng,(1.6,.45) if furry else (.65,.65))
    tex2=noise(rng,2.8)
    texture=(6.5 if furry else 2.3)*tex+3*tex2
    white=np.array([220,215,204.]); cream=np.array([203,187,158.])
    tan=np.array([158,98,48.]); dark=np.array([43,36,31.])
    black=np.array([32,31,29.]); gray=np.array([141,143,144.])
    if j in (0,1):
        tan=np.array([156,95,45.]) if j==1 else np.array([139,91,51.])
        base=tan
    elif j==3:
        base=[np.array([183,133,70.]),np.array([41,37,33.]),
              np.array([148,74,36.]),np.array([73,69,63.])][v%4]
    elif j==4: base=white
    elif j==5:
        base=[white,gray,np.array([181,134,88.]),np.array([96,94,92.])][v%4]
    else:
        base=cream if j in (2,7) else white
        dark=[np.array([52,40,34.]),np.array([89,84,81.]),
              np.array([70,52,41.]),np.array([103,100,100.])][v%4]
    def apply(alpha,col,shade=None,texture_gain=1):
        nonlocal im
        if np.ndim(col)==1: col=np.broadcast_to(col,(N,N,3)).copy()
        else: col=np.array(col,copy=True)
        col=col+texture_gain*texture[:,:,None]
        if shade is not None: col=col*shade[:,:,None]
        a=np.clip(alpha,0,1)[:,:,None]
        im=im*(1-a)+np.clip(col,0,255)*a
    def ellipse(x,y,rx,ry,col,angle=0,rough=0,texgain=1):
        dx=(xx-x)*np.cos(angle)+(yy-y)*np.sin(angle)
        dy=-(xx-x)*np.sin(angle)+(yy-y)*np.cos(angle)
        r=np.sqrt((dx/rx)**2+(dy/ry)**2)
        a=np.clip((1-r)*min(rx,ry)+rough*warp+.5,0,1)
        shade=np.clip(.76+.25*np.sqrt(np.clip(1-r*r,0,1))-.08*dx/rx-.04*dy/ry,.55,1.12)
        apply(a,col,shade,texgain)
    def polygon(points,col,rough=0):
        d=[]; pts=np.array(points,float)
        ab=pts[1]-pts[0]; ac=pts[2]-pts[0]
        orient=np.sign(ab[0]*ac[1]-ab[1]*ac[0])
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):
            z=((b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]))/np.linalg.norm(b-a)
            d.append(z*orient)
        apply(np.clip(np.minimum.reduce(d)+.5+rough*warp,0,1),col)
    def eyes(x,y,sep,cat=False):
        iris=np.array([84,144,177.]) if cat and j!=5 else np.array([126,98,49.])
        for s in [-1,1]:
            ex=x+s*sep
            ellipse(ex,y,2.2*scale,1.35*scale,dark,texgain=0)
            ellipse(ex,y,1.35*scale,1.05*scale,iris,texgain=0)
            ellipse(ex,y,.57*scale,.95*scale,black,texgain=0)
            ellipse(ex-.35,y-.38,.32,.27,np.array([238,236,227.]),texgain=0)
    def line(x0,y0,x1,y1,col,width=.25):
        dx=x1-x0;dy=y1-y0
        t=np.clip(((xx-x0)*dx+(yy-y0)*dy)/(dx*dx+dy*dy+1e-9),0,1)
        r=np.sqrt((xx-x0-t*dx)**2+(yy-y0-t*dy)**2)
        apply(np.clip(width+.4-r,0,1),col,texture_gain=0)
    cat=j in (2,5,6,7); rough=.65 if furry else .12
    if not cat:
        full=(v%3==2)
        if full:
            cx=19 if (v//3)%2==0 else 45
            cy=26+rng.uniform(-2,2); scale*=.76
            bodybase=np.broadcast_to(base,(N,N,3)).copy()
            if j in (0,1):
                bodybase[:]=white
                bodybase[(yy<44)&(xx>25)&(xx<52)]=black
                bodybase[(yy>43)&(xx>45)]=tan
            elif j==4:
                bodybase[noise(rng,1.8)>.9]=black if v%2==0 else tan
            ellipse(34,44,23,11,bodybase,rough=rough)
            leglen=8 if j==0 else 14
            for lx in [22,28,44,49]:
                ellipse(lx,49+leglen/2,2.5,leglen/2+2,white if j in (0,1,4) else base,rough=rough)
        else:
            bodybase=np.broadcast_to(base,(N,N,3)).copy()
            if j in (0,1):
                bodybase[:]=white; bodybase[np.abs(xx-cx)>8]=black
            if j==4: bodybase[noise(rng,1.3)>.8]=black if v%2==0 else tan
            ellipse(cx,49,16*scale,25*scale,bodybase,rough=rough)
        rx=(11.5 if j==0 else 10.5 if j==1 else 10 if j==3 else 9)*scale
        ry=(12 if j in (0,1) else 13)*scale
        di=[0,1,3,4].index(j)
        earlen=([16,10,14,12][di] if ear_override is None else ear_override)*scale
        earwidth=[5.8,5.2,6.2,4.6][di]*scale
        earcol=tan*.68 if j in (0,1) else base*.73
        if j==4: earcol=black if v%2==0 else tan*.7
        for s in [-1,1]:
            ellipse(cx+s*rx*.95,cy+4*scale,earwidth,earlen,earcol,angle=s*.12,rough=rough)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j in (0,1):
            bw=(2.5 if j==0 else 1.3) if blaze_override is None else blaze_override
            face[np.abs(xx-cx)<bw*scale*(.8+np.clip((yy-cy)/12,0,1))]=white
        if j==4:
            face[(xx<cx-3*scale)&(noise(rng,2.6)>.2)]=black if v%2==0 else tan
        ellipse(cx,cy,rx,ry,face,rough=rough)
        muzzle=white if j in (0,1,4) else base*1.05
        ellipse(cx,cy+6.5*scale,6.9*scale,5*scale,muzzle,rough=rough*.5)
        eyes(cx,cy-1.8*scale,4.8*scale)
        ellipse(cx,cy+5.8*scale,3.1*scale,2.1*scale,black,texgain=0)
        ellipse(cx-.7*scale,cy+5*scale,.85*scale,.35*scale,gray*.7,texgain=0)
        line(cx,cy+7*scale,cx,cy+10*scale,dark)
        line(cx,cy+10*scale,cx-3*scale,cy+10.6*scale,dark)
        line(cx,cy+10*scale,cx+3*scale,cy+10.6*scale,dark)
    else:
        ci=[2,5,6,7].index(j)
        headrx=[12,14.5,12.7,9.4][ci]*scale
        headry=[10.2,10.5,10.5,10.1][ci]*scale
        bodyrx=(15.2 if furry else 11.5)*scale
        bodycol=np.broadcast_to(base,(N,N,3)).copy()
        if j in (2,6,7):
            bodycol=np.clip(bodycol+(8*tex2)[:,:,None],0,255)
            ellipse(cx+bodyrx*.8,51,5*scale,15*scale,dark,rough=rough)
        ellipse(cx,49,bodyrx,23*scale,bodycol,rough=rough)
        for s in [-1,1]:
            ellipse(cx+s*5.7*scale,58,4.2*scale,8*scale,
                    dark if j==7 else white if j in (2,6) else base,rough=rough)
        earsize=(9.5 if j==7 else 7 if j==5 else 8)*scale
        earcol=base*.8 if j==5 else dark
        for s in [-1,1]:
            polygon([(cx+s*headrx*.3,cy-headry*.6),
                     (cx+s*headrx*.85,cy-headry-earsize*.6),
                     (cx+s*headrx*1.08,cy-headry*.08)],earcol,rough*.35)
        face=np.broadcast_to(base,(N,N,3)).copy()
        if j!=5:
            mask=np.exp(-(((xx-cx)/(headrx*.77))**4+((yy-(cy+1))/(headry*.83))**4))
            face=face*(1-mask[:,:,None])+dark*mask[:,:,None]
            if j==6:
                face[(np.abs(xx-cx)<np.maximum(0,(yy-cy+4)*.58))&(yy>cy-4)]=white
        ellipse(cx,cy,headrx,headry,face,rough=rough)
        eyes(cx,cy-scale,(5 if j!=7 else 4.1)*scale,True)
        ny=cy+(2.1 if j==5 else 4.7)*scale
        muzzle=base if j==5 else white if j==6 else dark*1.30
        for s in [-1,1]:
            ellipse(cx+s*1.8*scale,ny+1,2.6*scale,2*scale,muzzle,rough=rough*.2)
        nose=np.array([131,82,77.]) if j in (5,6) else dark*.65
        polygon([(cx-1.5*scale,ny),(cx+1.5*scale,ny),(cx,ny+1.3*scale)],nose)
        line(cx,ny+1,cx,ny+2.3,dark,.18)
        for s in [-1,1]:
            for d in [-1,0,1]:
                line(cx+s*2,ny+2,cx+s*12,ny+2+d*2.3,white*.92,.10)
    im=gaussian_filter(im,(.35+(.45 if v%8==0 else 0),)*2+(0,))
    im=np.clip(im*(.91+rng.uniform(0,.18))+rng.normal(0,1.2,im.shape),0,255)
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32)

images=[]; meta=[]
for v in range(64):
    for j in range(8):
        images.append(render(j,v)); meta.append(dict(kind="breed_render",breed=j,variant=v))
for ear in [7,10,14,18]:
    for blaze in [.5,1.5,2.5,4]:
        for bg in range(4):
            images.append(render(1,120+bg,ear,blaze))
            meta.append(dict(kind="dog_geometry",ear=ear,blaze=blaze,background=bg))
palettes=[
    [[225,221,213],[35,32,30]], [[204,185,150],[48,37,31]],
    [[184,125,61],[89,55,30]], [[208,208,204],[106,108,111]],
    [[224,217,202],[145,88,42]], [[158,95,44],[32,29,26]],
    [[217,217,214],[69,72,77]], [[140,148,110],[47,63,31]]
]
for pi,pal in enumerate(palettes):
    for sigma in [.5,1.5,4,10]:
        for amplitude in [0,8,20,40]:
            rng=np.random.default_rng(55000+pi*100+int(sigma*10))
            field=noise(rng,sigma)
            mask=(np.tanh(field*2)+1)/2
            p=np.array(pal,float)
            im=p[0]+mask[:,:,None]*(p[1]-p[0])
            im=np.clip(im+amplitude*noise(rng,(1.8,.6))[:,:,None],0,255)
            im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
            images.append(((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32))
            meta.append(dict(kind="texture",palette=pi,scale=sigma,amplitude=amplitude))
images=np.stack(images)
for b in range(len(images)//16):
    np.save(f"/work/probes/block{b:02d}.npy",images[b*16:(b+1)*16].reshape(16,-1))
np.save("/work/probes/all_inputs.npy",images)
with open("/work/probes/metadata.json","w") as f: json.dump(meta,f)
print("Created",len(images),"fixed probes in",len(images)//16,"blocks.")
print("Blocks 00-31: breed renders; 32-35: dog geometry; 36-43: texture controls.")
print("Input range",float(images.min()),float(images.max()))
# ASCII thumbnail of one prebuilt probe per breed, using luminance only.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    p=(images[j].mean(axis=0)*.25+.5)
    p=p.reshape(24 if False else 32,2,32,2).mean(axis=(1,3))
    print("\nBreed proxy",j)
    for row in p: print("".join(chars[np.clip((row*10).astype(int),0,9)]))
```

> **Reviewer note on this step (code): allowed.** Generates fixed synthetic inputs and hypothesis matrices without running the network.

**Test harness** (ran the program)

~~~~text
Created 704 fixed probes in 44 blocks.
Blocks 00-31: breed renders; 32-35: dog geometry; 36-43: texture controls.
Input range -2.0 2.0

Breed proxy 0
=+=--:::::::::::::::--::::::::--
===-::::::::::::::::--::::::::--
----:::::--:-:::::::---:::::::--
---:::::::::::----------:::-----
--::...::::::::-----------------
--::...::::::::-+*-----:::------
=--:..::::::::--##=::-::::------
--::...::::::---##=-::::::------
--::::::::::----##=-::::::----::
-:::::::::::----##=-:::::.:---::
::::::::::::-:::##-::::::::-::::
::::::::::::-::-##=::::::::-::::
::-:::::::::---=##+---:::::--:::
:--:::::::::--+#*+**-:::::---:::
----::--::::-=#+..-*+:::::---:::
----:---:::::+#*:.=*+:::::---:::
--------:::::-*#*+**=::::.:--::.
--------::::.:=+++++::::..::::..
-----:::::::..+#####:::::.::::..
---::::::..:::*#####::::.:::::..
---::::::..:::######=.....:::...
:---:::::....=######+:.. .::::..
:-----::.....*######*:....::::::
:------:.....*#######:....:::::-
::-----:.....*#######:.. .:::---
.:-----:.....*#######:.. .:::---
.:------:....*#######:.. .:::---
.:------:....*#######:.  .------
::------:....+#######:   .------
::------:....+#######:   :------
---------....+#####**:   :------
---------:  .+#####**:  .------:

Breed proxy 1
=+=--:::::::::::::::--::::::::--
===-::::::::::::::::--::::::::--
----:::::--:-:::::::---:::::::--
---:::::::::::----------:::-----
--::...::::::::-----------------
--::...::::::::-=+--------------
=--:..::::::::--+*-::-----------
--::...::::::---+*--:-----------
--:::::::::::---+*--::::------::
-:::::::::::----+*---::::-----::
::::::::::::-:::+*::::::::--::::
::::::::::::--:-+*-::-::::--::::
::-:::::::::---=**=---::::---:::
:--::::--:::--+#*+**-:::::---:::
----::--::::-=#+..-*+:::::---:::
----:----::::+#*:.=*+:::.:---:::
---------::::-*#*+**=:::.::--::.
--------::::::++++=+-:::.:::::..
-----::::....=######+:...:::::..
---::::::. ..+#######:...:::::..
---::::::. ..*#######:   .:::...
:---:::::....*#######:.  .::::..
:-----::.....*#######: ...::::::
:------:.....*#######: ...:::::-
::-----:.....*#######:.. .:::---
.:-----:.....*#######:.. .:::---
.:------:....*#######:.. .:::---
.:------:....*#######:.  .------
::------:....+#######:   .------
::------:....+#######:   :------
---------....+#####**:   :------
---------:  .+#####**:  .------:

Breed proxy 2
=+=--:::::::::::::::--::::::::--
===-::::::::::::::::--::::::::--
----:::::--:-:::::::---:::::::--
---:::::::::::----------:::-----
--::...::::::::-------.---------
--::...::::..::------..---------
=--:..:::::..:-=====-..:--------
--::...::::..:=======:.:--------
--::::::::::-----:----.:------::
-::::::::::-=-:::::::--:------::
:::::::::::==::....::-==----::::
::::::::::-=-::....::-==----::::
::-:::::-::=-::.....:-==-----:::
:--::::---:=-::.....:--------:::
----::--:-:-=-::...:--=------:::
----:----:-=+==-::---==::----:::
-----------+*++=----=++=:::--::.
--------:-=++***+*+**+++-.::::..
-----::::-+*+*******++++=:::::..
---:::::-=+***#*****++++=:::::..
---:::::--+*****##**++++-.:::...
:---::::-+**#**
... [5780 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Pass 1 evaluates the first two fixed variants of all eight breed proxies.
```execute
{"networks":["source"],"inputs":"/work/probes/block00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6421313285827637, 0.6460663080215454, -1.716671347618103, 1.686705470085144, 1.399520993232727, -2.9472527503967285, -3.113966226577759, -2.8079421520233154], [1.887813925743103, 1.2514071464538574, -2.5063257217407227, 1.12891685962677, 1.520906686782837, -3.4990179538726807, -4.062662601470947, -3.705907106399536], [-5.950746059417725, -3.8478660583496094, 4.706791877746582, -3.8119633197784424, -2.989678382873535, -0.40226417779922485, 1.219781756401062, 4.213302135467529], [-2.225911855697632, -1.5687028169631958, 0.5773614645004272, -0.9504792094230652, -1.0880053043365479, 1.3445286750793457, 0.47913143038749695, 0.7646570205688477], [-3.199664354324341, -1.4105616807937622, -0.47961586713790894, 4.118009090423584, 2.42669939994812, -4.0206828117370605, -4.07240629196167, -2.6232540607452393], [-4.212247848510742, -3.2739298343658447, 0.26071494817733765, -1.121382236480713, -1.9622787237167358, 2.2764198780059814, 2.8047807216644287, 0.7796622514724731], [-4.362356662750244, -3.222658157348633, 1.87162184715271, -0.2084469497203827, -0.5199607610702515, 0.055017415434122086, 1.3058545589447021, 1.0132921934127808], [-5.484109401702881, -3.845186948776245, 4.561563491821289, -1.9536329507827759, -0.981365442276001, -1.4961692094802856, -0.17732876539230347, 2.971381664276123], [4.062478065490723, 2.7507147789001465, -4.355843544006348, -0.04405606538057327, 1.1402175426483154, -4.723145008087158, -5.552833080291748, -5.397738456726074], [3.223304510116577, 1.906253457069397, -3.421412944793701, 0.31728795170783997, 1.8242796659469604, -4.33528470993042, -5.566150188446045, -4.785642147064209], [-5.295431613922119, -3.923593282699585, 0.7083752751350403, -1.5038732290267944, -1.5554354190826416, 2.901136636734009, 2.4635980129241943, 0.4881936311721802], [-2.716266632080078, -4.4351701736450195, 0.7984280586242676, 1.3215476274490356, 4.2565836906433105, -2.161693811416626, -5.188283443450928, -2.7385764122009277], [2.175554037094116, 2.6585652828216553, -4.817537784576416, 1.974134087562561, 1.304643154144287, -4.770703315734863, -4.541703224182129, -5.924800395965576], [-4.6426472663879395, -3.2910687923431396, -2.121344566345215, -0.15238827466964722, -0.6895147562026978, 3.9029102325439453, 2.093473196029663, -2.0380332469940186], [-4.5454325675964355, -3.587538480758667, -2.3361904621124268, 0.6004993319511414, 0.17743220925331116, 2.664579391479492, 2.4893712997436523, -2.673471689224243], [-3.9722983837127686, -3.098313808441162, 1.5480049848556519, 0.00412474200129509, 0.3877909481525421, 0.19928516447544098, 0.29067230224609375, 0.27523690462112427]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 7: Astra

Pass 2 continues the fixed breed-proxy suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.401403427124023, 3.843742847442627, -5.623213291168213, -0.26859959959983826, 0.6493416428565979, -5.666544437408447, -6.1577677726745605, -6.614879131317139], [4.498176097869873, 3.389538049697876, -5.167624473571777, -0.3069469630718231, 0.4928683936595917, -4.589780330657959, -5.187694072723389, -6.016630172729492], [-1.8401970863342285, -1.9601714611053467, 0.44487273693084717, 1.5024727582931519, 1.361776351928711, -1.5184224843978882, -1.1310641765594482, -0.8580166101455688], [2.1631088256835938, 0.2397872805595398, -4.528653621673584, 1.1325143575668335, 3.0372543334960938, -2.722377300262451, -5.171023368835449, -6.148435115814209], [0.7113072872161865, 0.9654795527458191, -3.248199224472046, 2.901742935180664, 2.085222005844116, -4.08169412612915, -4.237496376037598, -4.772528648376465], [-4.599293231964111, -3.9529120922088623, -2.204972267150879, 0.35404759645462036, -0.13926266133785248, 3.291947364807129, 2.864450216293335, -2.3092572689056396], [-1.7395434379577637, -1.5480167865753174, -1.6765315532684326, 2.367687702178955, 1.8302044868469238, -1.5094866752624512, -1.4391251802444458, -3.0493555068969727], [-1.7762267589569092, -1.980621337890625, 0.6019541025161743, 1.7838526964187622, 1.880845069885254, -2.2524917125701904, -1.9400076866149902, -1.152492880821228], [3.4594156742095947, 2.082373857498169, -3.778104782104492, 1.0758602619171143, 2.1926205158233643, -5.57479190826416, -6.395365238189697, -5.547098159790039], [4.198052883148193, 1.7706998586654663, -4.269582748413086, 1.201971173286438, 3.0609331130981445, -6.201127052307129, -8.115032196044922, -6.597833156585693], [-2.328131675720215, -2.228947401046753, -0.631025493144989, 1.0243357419967651, 0.8305469155311584, 0.6197625398635864, 0.45035696029663086, -1.2414796352386475], [-2.1798009872436523, -3.8501198291778564, 0.5627720355987549, 3.9860191345214844, 5.614780426025391, -5.900343894958496, -7.956332206726074, -4.000550746917725], [1.3322019577026367, 1.4641342163085938, -3.7172539234161377, 3.265562057495117, 2.5477824211120605, -5.501435279846191, -5.784428119659424, -5.696883201599121], [-2.767542839050293, -2.7765390872955322, 1.0235881805419922, 2.8439736366271973, 3.270815134048462, -3.6290929317474365, -4.086432933807373, -1.8592138290405273], [-3.0190303325653076, -2.9353902339935303, -1.6937648057937622, 1.6292024850845337, 1.1925430297851562, 0.7875148057937622, 0.6601930856704712, -2.500688314437866], [-2.32431697845459, -2.370492935180664, 0.3331639766693115, 1.1545161008834839, 1.0568969249725342, -0.4107532203197479, -0.23373225331306458, -0.6997299194335938]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 8: Astra

Pass 3 evaluates the next unchanged probe block.
```execute
{"networks":["source"],"inputs":"/work/probes/block02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.5792934894561768, 2.6119375228881836, -3.8772048950195312, 0.6732552647590637, 1.1198704242706299, -5.014000415802002, -5.504896640777588, -4.918447494506836], [3.6610381603240967, 2.280921459197998, -3.6410157680511475, 0.6608414649963379, 1.5513622760772705, -5.050498962402344, -6.0598039627075195, -4.909665107727051], [-5.5092267990112305, -3.752692699432373, 4.371057510375977, -2.151188611984253, -1.330826759338379, -0.9584277868270874, 0.2315695434808731, 3.0248777866363525], [-2.1252105236053467, -1.5011937618255615, 0.5121883749961853, -0.5852609276771545, -0.5740525722503662, 1.1243826150894165, 0.23931723833084106, 0.4263988733291626], [-0.9658605456352234, 0.7061548829078674, -1.5907732248306274, 3.478276014328003, 1.6992955207824707, -4.67772102355957, -4.843652248382568, -3.252462863922119], [-4.379664421081543, -3.3115155696868896, 0.11859530210494995, -0.6388460993766785, -1.3826074600219727, 2.2257537841796875, 2.582554817199707, 0.3010948896408081], [-3.1305127143859863, -2.2106270790100098, -0.07256932556629181, 1.8978891372680664, 1.5666781663894653, -1.1264513731002808, -0.8576569557189941, -1.6580753326416016], [-5.60373592376709, -3.9875380992889404, 4.62220573425293, -1.5110533237457275, -0.4968293011188507, -1.8225723505020142, -0.6828759908676147, 2.646108627319336], [4.906482219696045, 3.552133321762085, -3.781271457672119, -1.8775609731674194, 0.16143342852592468, -5.34666633605957, -5.960663795471191, -4.668689250946045], [3.473262071609497, 2.225245714187622, -2.2682204246520996, -1.7328298091888428, 0.7457181811332703, -4.48760461807251, -5.403849124908447, -3.241734266281128], [-5.6684889793396, -4.109872817993164, -0.8529546856880188, -0.8153014779090881, -1.2234952449798584, 3.938173532485962, 2.7767558097839355, -1.0073559284210205], [-1.8366304636001587, -3.8957324028015137, 0.6062536835670471, 1.3133877515792847, 4.463482856750488, -2.890401601791382, -6.313144683837891, -2.916227102279663], [0.017879988998174667, 0.8452616930007935, -2.771760940551758, 2.08719801902771, 1.6087758541107178, -2.64176869392395, -2.8451266288757324, -3.9002695083618164], [-5.374778747558594, -3.7851154804229736, -2.2462704181671143, -0.3012724816799164, -0.9096465110778809, 4.434688568115234, 2.4835901260375977, -2.1855220794677734], [-5.5895256996154785, -4.322728157043457, -2.077410936355591, 0.22368544340133667, -0.387908011674881, 3.5238940715789795, 3.2306900024414062, -2.252549886703491], [-4.280049800872803, -3.2198240756988525, 1.15241277217865, -0.1619262993335724, 0.2699783146381378, 0.9378455877304077, 0.6481673717498779, -0.04349431395530701]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 82 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 9: Astra

Pass 4 continues the prebuilt suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.32919979095459, 1.8803374767303467, -3.244872570037842, 0.43269050121307373, 1.9115386009216309, -4.968656539916992, -5.895705699920654, -4.7882256507873535], [4.595632553100586, 2.9495441913604736, -4.119709014892578, -0.46741318702697754, 1.4219352006912231, -5.523557662963867, -6.648962020874023, -5.435047626495361], [-2.641828775405884, -2.2699499130249023, 1.6589659452438354, -0.3981866240501404, -0.22850336134433746, -0.30256587266921997, 0.4607107937335968, 1.0703474283218384], [2.0587658882141113, -0.887913703918457, -3.0918006896972656, 1.124112606048584, 3.7190651893615723, -3.0946569442749023, -6.312239646911621, -5.354981899261475], [-0.6363782286643982, 0.6521684527397156, -2.245664358139038, 4.186547756195068, 2.1765480041503906, -5.578733444213867, -5.760939598083496, -4.152647495269775], [-3.5331177711486816, -2.8579795360565186, -1.5232858657836914, -0.062238432466983795, -0.15453305840492249, 3.123586654663086, 1.545516014099121, -1.693544626235962], [-1.6270623207092285, -1.531369686126709, -1.6439727544784546, 2.25225567817688, 2.0449559688568115, -1.4415045976638794, -1.6197682619094849, -3.0956873893737793], [-2.913517713546753, -2.6430180072784424, 2.3650336265563965, -0.207907035946846, 0.4513142704963684, -1.556535005569458, -0.6301455497741699, 0.9911705255508423], [3.6489551067352295, 1.2434903383255005, -3.435866117477417, 0.8308851718902588, 3.103269338607788, -5.878450870513916, -7.696445941925049, -5.78231143951416], [4.780629634857178, 1.5323947668075562, -4.444243907928467, 0.7065578103065491, 3.4577531814575195, -6.40993595123291, -9.032864570617676, -6.900108814239502], [-2.3973023891448975, -2.1804559230804443, 0.9684115052223206, 0.00601872056722641, -0.05740906670689583, 0.13854506611824036, 0.4703114926815033, 0.4992274343967438], [-1.6998190879821777, -4.072328567504883, 0.572817325592041, 3.0644145011901855, 5.668718338012695, -5.2734150886535645, -7.971446990966797, -3.9150948524475098], [-0.22102496027946472, 0.4087887108325958, -2.3619110584259033, 3.9839234352111816, 2.6700804233551025, -5.345247745513916, -5.768368721008301, -4.507426738739014], [-2.5947017669677734, -3.1949551105499268, 1.3037095069885254, 2.279646873474121, 3.4609670639038086, -3.4178574085235596, -4.323702812194824, -1.8058669567108154], [-1.7578306198120117, -1.9121068716049194, -1.3112658262252808, 1.5477159023284912, 1.2645059823989868, -0.2550693452358246, -0.390709787607193, -2.147216796875], [-2.4085276126861572, -2.4471137523651123, 1.398629069328308, 1.0006558895111084, 1.3027898073196411, -1.6370688676834106, -1.4448219537734985, -0.14961844682693481]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 10: Astra

Pass 5 evaluates the next fixed block.
```execute
{"networks":["source"],"inputs":"/work/probes/block04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7431070804595947, 1.9353938102722168, -1.468070149421692, -0.9961200952529907, -0.4878278076648712, -2.326266050338745, -2.096062421798706, -1.827143907546997], [0.8376551866531372, 1.1250338554382324, -0.4667021632194519, -0.6467136740684509, 0.06466689705848694, -2.1070287227630615, -2.0810983180999756, -1.0303905010223389], [-6.287139892578125, -4.235201835632324, 4.7966485023498535, -4.374382972717285, -3.627741813659668, 0.015064958482980728, 2.041274070739746, 4.667250156402588], [-2.8694450855255127, -2.130018711090088, -0.3411747217178345, -0.4208662509918213, -0.7427147030830383, 2.186823606491089, 1.062450885772705, -0.2543516755104065], [-3.326817035675049, -1.8394957780838013, -0.28181326389312744, 3.706425428390503, 2.4755406379699707, -3.3298654556274414, -3.369680881500244, -2.4347944259643555], [-4.797205924987793, -3.8998472690582275, -1.0550636053085327, -0.7358012795448303, -1.879235029220581, 3.3543739318847656, 3.3157877922058105, -0.3909996747970581], [-4.519423961639404, -3.444288492202759, -0.28637778759002686, 0.5248262882232666, -0.0957522913813591, 1.4560322761535645, 1.9980378150939941, -0.9443162679672241], [-5.773982048034668, -3.996546506881714, 4.856967449188232, -2.7161073684692383, -1.752314567565918, -1.2333886623382568, 0.49118655920028687, 3.5864603519439697], [4.456696510314941, 3.3350110054016113, -4.184450149536133, -0.5284615755081177, 0.3625686764717102, -5.084932327270508, -5.257516384124756, -5.039987564086914], [4.071602821350098, 2.8630483150482178, -3.7837677001953125, -0.3946447968482971, 0.6819981336593628, -4.715787887573242, -5.17672061920166, -4.66314172744751], [-5.2320876121521, -3.9045469760894775, 1.790747046470642, -2.292405605316162, -2.244752883911133, 2.016035795211792, 2.7933990955352783, 1.7800250053405762], [-3.488795518875122, -4.848846435546875, 1.8507661819458008, 0.6832298636436462, 3.7454872131347656, -2.1826694011688232, -4.603038311004639, -1.5805144309997559], [2.538252353668213, 2.572756052017212, -3.537710428237915, 1.1172618865966797, 0.5755683779716492, -4.3843512535095215, -4.067241668701172, -4.298007488250732], [-3.950894355773926, -3.002122163772583, -1.520870566368103, -0.15378783643245697, -0.7456771731376648, 2.9961776733398438, 2.3309316635131836, -1.341234564781189], [-4.468080520629883, -3.421539545059204, -1.519220232963562, -0.2693813145160675, -0.995078444480896, 2.8153157234191895, 3.0556702613830566, -1.3679205179214478], [-3.434769630432129, -2.820417642593384, 1.179575800895691, 0.08973991870880127, 0.544324517250061, 0.14445725083351135, 0.29687389731407166, 0.027919337153434753]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 11: Astra

Pass 6 evaluates the prebuilt short-ear dog controls, with several blaze widths and backgrounds.
```execute
{"networks":["source"],"inputs":"/work/probes/block32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.751307249069214, 1.880558729171753, -3.6260955333709717, 0.9623191356658936, 1.7339247465133667, -4.136682033538818, -5.022736072540283, -4.981251239776611], [2.9332401752471924, 2.2287118434906006, -2.6759743690490723, -0.09268157929182053, 0.9423525333404541, -4.198067665100098, -4.645833492279053, -3.7033777236938477], [3.1461775302886963, 2.3539445400238037, -2.9899215698242188, -0.40278127789497375, 0.32488203048706055, -3.355675458908081, -3.6878795623779297, -3.6074178218841553], [2.5377535820007324, 0.23503918945789337, -2.101621627807617, 0.9023804068565369, 3.4418535232543945, -5.505749702453613, -7.6154046058654785, -4.790226459503174], [1.978945255279541, 1.3990075588226318, -3.058641195297241, 1.3043701648712158, 1.7628358602523804, -3.7480275630950928, -4.393405437469482, -4.419387340545654], [3.442692756652832, 2.954768657684326, -3.287564516067505, -0.40029069781303406, 0.30445218086242676, -4.485658168792725, -4.440298557281494, -4.122923374176025], [3.289024591445923, 2.573997974395752, -3.5162575244903564, -0.28740695118904114, 0.4017394185066223, -3.542924642562866, -3.9202284812927246, -4.20080041885376], [2.1105904579162598, 0.32214632630348206, -2.0711610317230225, 1.5195062160491943, 3.339360237121582, -5.497225284576416, -7.071920871734619, -4.738563537597656], [1.170399785041809, 0.8587623834609985, -2.40858793258667, 1.6021301746368408, 1.8077919483184814, -3.315877914428711, -3.7620160579681396, -3.7953970432281494], [3.49906063079834, 3.0721211433410645, -3.391364812850952, -0.40988826751708984, 0.2166321575641632, -4.538206577301025, -4.428253650665283, -4.22697114944458], [3.403207540512085, 2.641392230987549, -3.651932716369629, -0.1658613681793213, 0.5083633661270142, -3.798034429550171, -4.087464332580566, -4.392768383026123], [2.4161839485168457, 0.47239387035369873, -2.4353716373443604, 1.5516372919082642, 3.4428627490997314, -5.642880916595459, -7.386481285095215, -5.158876419067383], [0.35684916377067566, 0.38749879598617554, -1.9985630512237549, 2.2088465690612793, 2.057610273361206, -3.323789119720459, -3.636542320251465, -3.5828497409820557], [3.3268167972564697, 2.957834482192993, -3.27264142036438, -0.3293667733669281, 0.2411242425441742, -4.3919758796691895, -4.302794933319092, -4.099018573760986], [2.5853562355041504, 2.070366144180298, -2.991986036300659, 0.17567139863967896, 0.6301010847091675, -3.170348644256592, -3.343691825866699, -3.679304838180542], [1.7719104290008545, 0.24938268959522247, -1.8856956958770752, 1.7688862085342407, 3.299919605255127, -5.4543070793151855, -6.822658538818359, -4.5708231925964355]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

Pass 7 evaluates the same controls with the next fixed ear length.
```execute
{"networks":["source"],"inputs":"/work/probes/block33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.936490058898926, 2.008815288543701, -3.83640456199646, 0.8245684504508972, 1.6348239183425903, -4.139076232910156, -5.03375244140625, -5.099564075469971], [3.352048635482788, 2.5167384147644043, -3.137458562850952, -0.22139482200145721, 0.8669483661651611, -4.3916335105896, -4.8632965087890625, -4.0971999168396], [3.264333963394165, 2.467137098312378, -3.1867356300354004, -0.4062294661998749, 0.3387896716594696, -3.4534482955932617, -3.810490608215332, -3.8196659088134766], [3.3257055282592773, 0.911931037902832, -2.9626102447509766, 0.9079449772834778, 3.272738456726074, -5.802005290985107, -7.914372444152832, -5.514005661010742], [2.25583815574646, 1.601206660270691, -3.325319528579712, 1.1128755807876587, 1.634185791015625, -3.743072748184204, -4.385810375213623, -4.552661418914795], [3.952364921569824, 3.191321849822998, -3.7946574687957764, -0.5379589796066284, 0.35245099663734436, -4.770491123199463, -4.842956066131592, -4.64399528503418], [3.308102607727051, 2.598499059677124, -3.5726447105407715, -0.2841126620769501, 0.42611268162727356, -3.5733931064605713, -3.9445714950561523, -4.261951446533203], [2.636141061782837, 0.6753662824630737, -2.658522129058838, 1.5597765445709229, 3.36513352394104, -5.795278072357178, -7.453727722167969, -5.319649696350098], [1.5111173391342163, 1.1537450551986694, -2.701291084289551, 1.3478950262069702, 1.5876134634017944, -3.289280414581299, -3.709839105606079, -3.8936665058135986], [3.8923752307891846, 3.2644288539886475, -3.804403781890869, -0.5299837589263916, 0.2496298849582672, -4.763973712921143, -4.726418972015381, -4.640482425689697], [3.5379488468170166, 2.7398221492767334, -3.7264556884765625, -0.2029552161693573, 0.49956318736076355, -3.9323017597198486, -4.210794925689697, -4.47657585144043], [2.9754478931427, 0.9452991485595703, -3.070514440536499, 1.556523084640503, 3.377718210220337, -5.9363274574279785, -7.682536602020264, -5.726761817932129], [0.7515628337860107, 0.7256046533584595, -2.3074514865875244, 1.9278370141983032, 1.811455249786377, -3.2547032833099365, -3.4795098304748535, -3.6559739112854004], [3.7268760204315186, 3.1793086528778076, -3.681849718093872, -0.4449435770511627, 0.23494943976402283, -4.635507583618164, -4.599513530731201, -4.513078689575195], [2.7944796085357666, 2.2771127223968506, -3.235150098800659, 0.10695743560791016, 0.5649906396865845, -3.353681802749634, -3.491206645965576, -3.921921730041504], [2.690653085708618, 0.9323306083679199, -2.7887866497039795, 1.5985016822814941, 3.14699125289917, -5.76719856262207, -7.2399139404296875, -5.304504871368408]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

Pass 8 evaluates the third prebuilt ear-length setting.
```execute
{"networks":["source"],"inputs":"/work/probes/block34.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.6421756744384766, 2.466928720474243, -4.279071807861328, 0.3657378554344177, 1.3048381805419922, -4.421034812927246, -5.283384323120117, -5.3521270751953125], [3.717229127883911, 2.7066829204559326, -3.4189112186431885, -0.4682411551475525, 0.797529935836792, -4.574911594390869, -5.07917594909668, -4.338214874267578], [3.425898551940918, 2.467982530593872, -3.3076930046081543, -0.3548605740070343, 0.6221165060997009, -3.7318825721740723, -4.227838516235352, -4.045594215393066], [3.2551889419555664, 0.8729707598686218, -3.009533643722534, 0.7323868870735168, 3.1559572219848633, -5.350272178649902, -7.422534942626953, -5.394690990447998], [2.951453924179077, 2.0927343368530273, -3.679363965988159, 0.5943866968154907, 1.2198189496994019, -3.956813097000122, -4.521241188049316, -4.67872953414917], [4.411431789398193, 3.5125081539154053, -4.173983097076416, -0.8109674453735352, 0.25786998867988586, -5.087669849395752, -5.1714935302734375, -5.022395133972168], [3.478234052658081, 2.60614013671875, -3.697270631790161, -0.1983715295791626, 0.7150211334228516, -3.8721747398376465, -4.379511833190918, -4.496504783630371], [2.8578999042510986, 0.9675759077072144, -2.806469202041626, 1.0507493019104004, 2.9661333560943604, -5.346542835235596, -6.855567932128906, -5.118526458740234], [2.368496894836426, 1.8015437126159668, -3.147080898284912, 0.7528897523880005, 1.105304479598999, -3.565490961074829, -3.866997003555298, -4.06358528137207], [4.400447845458984, 3.6157402992248535, -4.232242107391357, -0.7978785037994385, 0.15020142495632172, -5.135098934173584, -5.106807231903076, -5.0755743980407715], [3.7436113357543945, 2.7997565269470215, -3.8297441005706787, -0.18859001994132996, 0.6780796647071838, -4.24012565612793, -4.597904682159424, -4.657805442810059], [3.317206859588623, 1.3423233032226562, -3.323528289794922, 0.9847031235694885, 2.9127674102783203, -5.570584774017334, -7.17434549331665, -5.577403545379639], [1.7581030130386353, 1.5120161771774292, -2.8741486072540283, 1.2200862169265747, 1.2380061149597168, -3.4460158348083496, -3.5461902618408203, -3.8555424213409424], [4.210633754730225, 3.526942729949951, -4.082022190093994, -0.7511826157569885, 0.05249672010540962, -4.930034637451172, -4.8832807540893555, -4.890628337860107], [3.011124849319458, 2.3665754795074463, -3.2945170402526855, 0.07858628034591675, 0.6773954629898071, -3.633517265319824, -3.8366732597351074, -4.049797534942627], [3.157257318496704, 1.3654046058654785, -3.2034924030303955, 1.0191837549209595, 2.7074785232543945, -5.3859148025512695, -6.796541213989258, -5.306820392608643]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 14: Astra

Pass 9 evaluates the longest-ear controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block35.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.400550842285156, 3.014650821685791, -4.844703674316406, 0.011730186641216278, 0.9900963306427002, -4.880447864532471, -5.618198871612549, -5.838272571563721], [4.034477233886719, 2.7688143253326416, -3.7717697620391846, -0.4100854992866516, 0.9420047402381897, -4.790358066558838, -5.417502403259277, -4.73708438873291], [3.4440407752990723, 2.4549999237060547, -3.671858549118042, -0.193067267537117, 0.959155797958374, -3.8726751804351807, -4.461357593536377, -4.533815383911133], [3.1903090476989746, 1.0810832977294922, -2.9565765857696533, 0.7948216795921326, 2.864600658416748, -5.425166130065918, -6.957926273345947, -5.169461250305176], [3.7229442596435547, 2.6618576049804688, -4.260242462158203, 0.21192973852157593, 0.8786474466323853, -4.394674777984619, -4.857024669647217, -5.1452155113220215], [4.963825225830078, 3.8075110912323, -4.775677680969238, -0.811606764793396, 0.3828064203262329, -5.544861793518066, -5.747435569763184, -5.70051908493042], [3.555201530456543, 2.638550281524658, -4.278318405151367, -0.003040662035346031, 1.113495945930481, -4.0855231285095215, -4.7363739013671875, -5.232012748718262], [3.0326695442199707, 1.36465585231781, -3.067610502243042, 0.9758208394050598, 2.623926877975464, -5.385560989379883, -6.529858589172363, -5.1240057945251465], [3.113046884536743, 2.3863096237182617, -3.72234845161438, 0.3478168845176697, 0.7382553219795227, -3.9401376247406006, -4.151566505432129, -4.520145416259766], [4.90612268447876, 3.8973066806793213, -4.780975818634033, -0.8028917908668518, 0.2461770474910736, -5.564716339111328, -5.627501964569092, -5.692231178283691], [4.068737983703613, 3.0035324096679688, -4.4679059982299805, -0.13396218419075012, 0.9301342368125916, -4.598735332489014, -5.072706699371338, -5.421991348266602], [3.234163761138916, 1.528548240661621, -3.2939815521240234, 0.9505947232246399, 2.5936126708984375, -5.493659496307373, -6.672014236450195, -5.324487209320068], [2.6066720485687256, 2.228952407836914, -3.496809244155884, 0.7381018400192261, 0.7840069532394409, -3.885368824005127, -3.838982582092285, -4.3325724601745605], [4.6349334716796875, 3.7882516384124756, -4.513388156890869, -0.7632623910903931, 0.09080404043197632, -5.324944496154785, -5.308078765869141, -5.387099266052246], [3.228994607925415, 2.5203449726104736, -3.8154332637786865, 0.0743338018655777, 0.8399790525436401, -3.8591701984405518, -4.138182163238525, -4.671623706817627], [3.216534376144409, 1.6665825843811035, -3.276838779449463, 0.926399290561676, 2.3215172290802, -5.364753723144531, -6.356959342956543, -5.11043119430542]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 15: Astra

Pass 10 resumes the unchanged breed-proxy suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.9572951793670654, 2.271411180496216, -3.3791370391845703, 0.6824735999107361, 1.42543625831604, -4.665393829345703, -4.9855570793151855, -4.644691467285156], [4.340733528137207, 3.269815683364868, -4.300418853759766, -0.12971176207065582, 1.1277835369110107, -5.518803119659424, -6.014588356018066, -5.48841667175293], [-3.1865973472595215, -2.924421548843384, 2.2868828773498535, -0.14686855673789978, 0.09255081415176392, -1.2432252168655396, 0.2280358225107193, 1.1864222288131714], [1.9465078115463257, -0.6417162418365479, -3.683250665664673, 1.754710078239441, 4.2623443603515625, -3.7523882389068604, -6.738346576690674, -6.32908821105957], [1.9442744255065918, 2.6353771686553955, -2.8617448806762695, 1.7386493682861328, 0.6526779532432556, -5.391042232513428, -4.943431854248047, -3.992518186569214], [-4.203645706176758, -3.538799524307251, -1.5271902084350586, 0.11316290497779846, -0.3491894602775574, 2.963737964630127, 2.5724565982818604, -1.5780936479568481], [-2.2816803455352783, -2.0748229026794434, -0.45778030157089233, 2.041788339614868, 1.4710837602615356, -1.2784547805786133, -0.9337328672409058, -1.8061636686325073], [-2.353325843811035, -2.499302864074707, 1.6074519157409668, 0.9578736424446106, 1.3704458475112915, -2.1247568130493164, -1.362210988998413, -0.12094229459762573], [6.308675765991211, 3.486849546432495, -5.2438154220581055, -1.0588449239730835, 1.450449824333191, -6.355688571929932, -7.982622146606445, -6.4377617835998535], [6.0168986320495605, 3.0515456199645996, -4.717886447906494, -1.361479640007019, 1.47160005569458, -5.880853176116943, -7.81740140914917, -5.845896244049072], [-3.1167311668395996, -2.88470721244812, -0.5722036361694336, 0.4324502646923065, 0.032993342727422714, 1.5001118183135986, 1.6364493370056152, -0.8456085920333862], [-0.242124542593956, -2.023719072341919, -0.19605568051338196, 1.6254030466079712, 3.695230484008789, -3.6080870628356934, -5.883817195892334, -2.942911386489868], [-0.6555594801902771, -0.33100444078445435, -2.273813009262085, 3.268923282623291, 2.6611764430999756, -3.547020673751831, -3.934323310852051, -4.196629047393799], [-2.5562756061553955, -2.6831605434417725, 0.028371617197990417, 2.911769390106201, 3.5484392642974854, -2.8758912086486816, -3.559098482131958, -2.7730109691619873], [-2.560727834701538, -2.6169285774230957, -1.3329057693481445, 1.0112031698226929, 0.5682695508003235, 0.9083532094955444, 1.078428030014038, -1.8174110651016235], [-2.8060574531555176, -2.6700961589813232, 0.8528475165367126, 0.4871368706226349, 0.23785671591758728, -0.12483909726142883, 0.6561253070831299, 0.12251874804496765]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 16: Astra

Pass 11 evaluates the next prebuilt block.
```execute
{"networks":["source"],"inputs":"/work/probes/block06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.35274338722229, 2.783632755279541, -3.955000400543213, 0.054186370223760605, 0.30610671639442444, -3.9972126483917236, -4.038229465484619, -4.6764349937438965], [2.8783464431762695, 2.581380605697632, -3.268460273742676, 0.46666333079338074, 0.5463606715202332, -4.161348819732666, -4.297236442565918, -4.126693248748779], [-4.53479528427124, -3.281041145324707, 3.0274453163146973, -1.975895881652832, -1.7858651876449585, 0.15817227959632874, 1.4509763717651367, 2.606255531311035], [-3.0222220420837402, -2.482361316680908, -1.4829233884811401, -0.07958374172449112, -0.4223712682723999, 2.7651331424713135, 1.5568161010742188, -1.33054780960083], [-0.48289090394973755, 1.1806766986846924, -2.4616904258728027, 3.7559142112731934, 1.6511627435684204, -5.211626052856445, -5.241333484649658, -4.043832302093506], [-4.46492338180542, -3.5882728099823, 0.11931554973125458, -0.6041487455368042, -1.5298638343811035, 2.1614062786102295, 2.8400657176971436, 0.3723401725292206], [-3.55973744392395, -2.7305734157562256, -1.1116602420806885, 1.5152078866958618, 0.8959047198295593, 0.3594866693019867, 0.7002394199371338, -2.020341634750366], [-3.2660229206085205, -2.525142192840576, 2.3617897033691406, -0.3124874234199524, 0.05771871283650398, -1.076658844947815, -0.19419056177139282, 1.166043996810913], [2.646379232406616, 1.9782427549362183, -2.6302554607391357, 0.059840764850378036, 1.164094090461731, -3.954191207885742, -4.363913059234619, -3.745378017425537], [2.1858606338500977, 1.5917631387710571, -2.0242409706115723, 0.010091103613376617, 1.3452293872833252, -3.7746448516845703, -4.342028617858887, -3.2786312103271484], [-5.412064552307129, -3.924114465713501, 1.3355621099472046, -1.973451018333435, -2.087357997894287, 2.419332504272461, 2.720238447189331, 1.2880724668502808], [-2.8367538452148438, -4.748824119567871, 1.5075342655181885, 1.7308379411697388, 4.985513210296631, -3.680887222290039, -6.391953468322754, -2.6948256492614746], [3.290207624435425, 3.1487319469451904, -5.6096367835998535, 1.1098798513412476, 1.1852526664733887, -5.003853797912598, -4.866909503936768, -6.671014308929443], [-4.848142623901367, -3.556790590286255, -1.7423546314239502, -0.3332938551902771, -0.9070209860801697, 3.898684501647949, 2.367652177810669, -1.6616348028182983], [-4.5100297927856445, -3.517529249191284, -1.5565390586853027, 0.31511053442955017, -0.062353458255529404, 2.5241332054138184, 2.4696412086486816, -1.9550201892852783], [-4.399903297424316, -3.315119981765747, 2.014707088470459, -1.2245842218399048, -1.0842872858047485, 0.7790905237197876, 1.6640920639038086, 1.466925859451294]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 17: Astra

Pass 12 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.019279479980469, 2.922788381576538, -3.824049234390259, -0.6437913179397583, 0.3241928815841675, -4.000916957855225, -4.425448894500732, -4.517000675201416], [3.060225486755371, 2.4356796741485596, -3.1550662517547607, -0.7545897364616394, -0.028514550998806953, -2.881554126739502, -3.3061516284942627, -3.6092185974121094], [-2.38334584236145, -2.2781801223754883, 1.85159170627594, -0.15583373606204987, 0.31159475445747375, -1.2160817384719849, -0.18646541237831116, 0.8286792039871216], [1.2806833982467651, 0.049911946058273315, -3.6246044635772705, 0.5397897958755493, 2.146289825439453, -1.2418673038482666, -3.4598753452301025, -4.671260356903076], [5.568525314331055, 5.035017967224121, -6.007579326629639, 0.5763593912124634, -0.1589999943971634, -7.591573715209961, -7.361515045166016, -7.268587112426758], [-3.6689114570617676, -3.1911404132843018, -1.5269032716751099, 0.1371486634016037, -0.07767901569604874, 2.8799548149108887, 2.051832914352417, -1.6947972774505615], [-0.9879306554794312, -0.9316995143890381, -2.114093542098999, 1.7384822368621826, 1.3834894895553589, -1.060957908630371, -1.0263597965240479, -3.028892993927002], [-2.0881564617156982, -2.057884931564331, 1.8826295137405396, 0.3891787528991699, 1.1403107643127441, -2.3036882877349854, -1.441309928894043, 0.20792557299137115], [3.038900852203369, 1.9243038892745972, -3.5778398513793945, 1.448227882385254, 2.3016090393066406, -5.543994426727295, -6.350682735443115, -5.4789347648620605], [4.021276473999023, 1.6460081338882446, -4.166467666625977, 1.4013162851333618, 2.9848456382751465, -6.052971839904785, -8.037109375, -6.480828762054443], [-3.131718635559082, -2.9541444778442383, -1.2758747339248657, 0.5008224844932556, 0.10682745277881622, 2.050233840942383, 1.7444285154342651, -1.4343795776367188], [-2.3103318214416504, -3.954355478286743, 0.6879246234893799, 3.7352795600891113, 5.381575584411621, -5.355718612670898, -7.358720302581787, -3.694688558578491], [3.3854992389678955, 2.9335544109344482, -5.273636341094971, 2.6105852127075195, 2.120115280151367, -6.839578151702881, -7.0537309646606445, -7.086915493011475], [-2.43044376373291, -2.7134945392608643, 0.9808061718940735, 2.089038372039795, 2.7896299362182617, -2.6899218559265137, -3.1128084659576416, -1.5214331150054932], [-2.3911821842193604, -2.5471198558807373, -2.3206262588500977, 2.039041042327881, 1.6781097650527954, -0.009873073548078537, -0.18224743008613586, -3.39910626411438], [-2.248633861541748, -2.2232706546783447, 0.21219570934772491, 2.036952018737793, 2.0418999195098877, -1.6732368469238281, -1.784226894378662, -1.527609944343567]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 18: Astra

I’ll summarize the responses collected so far, including the paired shape controls. This is descriptive analysis only; it will not alter the probes or fit a predictor.
```python
# WHY: Summarize saved EXECUTE outputs and controlled contrasts; no network is run and no parameters are fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def out(p):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved output keys:",z.files)
    k=next(k for k in z.files if "outputs" in k)
    return z[k].reshape(16,8)
# Recorded mapping between passes and prebuilt blocks.
pass_blocks={1:0,2:1,3:2,4:3,5:4,6:32,7:33,8:34,9:35,10:5,11:6,12:7}
import json
with open("/work/pass_blocks.json","w") as f: json.dump(pass_blocks,f)
L=np.concatenate([out(p) for p in [1,2,3,4,5,10,11,12]]).reshape(16,8,8)
print("Mean probabilities on the first 16 fixed variants (rows are proxy breeds)")
print(softmax(L,axis=2).mean(axis=0))
print("Mean logits")
print(L.mean(axis=0))
for a,b in [(0,1),(3,4),(2,7),(5,6)]:
    print("Pair",a,b,"mean margin for each proxy:",np.round((L[:,:,a]-L[:,:,b]).mean(0),3))
    d=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print("  proxy contrast by variant",np.round(d,3))
    print("  contrast mean",round(d.mean(),3),"std",round(d.std(),3))
    for bg in range(4):
        print("  palette/background index",bg,"contrast",round(d[np.arange(16)%4==bg].mean(),3))
G=np.stack([out(p) for p in [6,7,8,9]]).reshape(4,4,4,8)
m=G[:,:,:,0]-G[:,:,:,1]
print("Dog geometry: unit-0 minus unit-1 margin, averaged over background")
print(m.mean(axis=2))
print("Dog geometry: long minus short ear margin, by blaze and background")
print(m[-1]-m[0])
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
Saved output keys: ['source__outputs']
Mean probabilities on the first 16 fixed variants (rows are proxy breeds)
[[0.625 0.214 0.002 0.052 0.104 0.001 0.001 0.001]
 [0.648 0.198 0.006 0.034 0.108 0.001 0.001 0.003]
 [0.004 0.004 0.303 0.076 0.069 0.194 0.188 0.163]
 [0.048 0.011 0.041 0.074 0.626 0.128 0.044 0.028]
 [0.169 0.18  0.003 0.49  0.157 0.    0.    0.   ]
 [0.001 0.001 0.026 0.092 0.166 0.446 0.254 0.015]
 [0.006 0.007 0.046 0.313 0.208 0.19  0.21  0.019]
 [0.004 0.005 0.436 0.142 0.174 0.052 0.073 0.114]]
Mean logits
[[ 3.597  2.453 -3.63   0.095  1.158 -4.753 -5.361 -4.806]
 [ 3.608  2.242 -3.483  0.006  1.392 -4.699 -5.697 -4.757]
 [-4.057 -3.166  1.538 -1.008 -0.9    0.632  1.211  1.017]
 [-1.257 -2.547 -0.58   1.248  3.009 -2.153 -4.376 -2.961]
 [ 0.717  1.352 -3.096  2.742  1.73  -4.87  -4.918 -4.676]
 [-3.939 -3.289 -0.727  0.414  0.146  1.556  0.923 -1.337]
 [-3.191 -2.66  -1.227  1.202  0.751  0.526  0.659 -2.044]
 [-3.446 -2.856  1.972 -0.011  0.402 -0.978 -0.365  0.61 ]]
Pair 0 1 mean margin for each proxy: [ 1.144  1.366 -0.891  1.29  -0.634 -0.65  -0.531 -0.59 ]
  proxy contrast by variant [-0.64  -0.005  0.449 -1.05  -0.413  0.106 -0.197 -0.843  0.095 -0.087 -0.385 -0.144  0.272  0.074  0.472 -1.261]
  contrast mean -0.222 std 0.496
  palette/background index 0 contrast -0.171
  palette/background index 1 contrast 0.022
  palette/background index 2 contrast 0.085
  palette/background index 3 contrast -0.824
Pair 3 4 mean margin for each proxy: [-1.062 -1.386 -0.109 -1.761  1.012  0.268  0.451 -0.413]
  proxy contrast by variant [-1.554 -3.605 -2.721 -2.347 -1.79  -3.629 -4.605 -3.918 -0.909 -3.604 -3.594 -2.678 -1.762 -3.179 -2.342 -2.137]
  contrast mean -2.773 std 0.98
  palette/background index 0 contrast -1.504
  palette/background index 1 contrast -3.504
  palette/background index 2 contrast -3.315
  palette/background index 3 contrast -2.77
Pair 2 7 mean margin for each proxy: [1.176 1.275 0.522 2.382 1.58  0.61  0.816 1.361]
  proxy contrast by variant [-1.097 -1.053 -0.452 -0.422 -0.63  -1.042 -0.785 -1.079 -1.141 -1.141 -0.628 -0.457 -0.775 -0.5   -0.652 -1.581]
  contrast mean -0.84 std 0.322
  palette/background index 0 contrast -0.911
  palette/background index 1 contrast -0.934
  palette/background index 2 contrast -0.629
  palette/background index 3 contrast -0.885
Pair 5 6 mean margin for each proxy: [ 0.608  0.997 -0.578  2.223  0.048  0.633 -0.133 -0.613]
  proxy contrast by variant [ 0.722  1.634  0.498  0.33  -0.088  1.658  1.4    0.77   0.581  0.906  0.736  0.853 -0.338  1.477  0.863  0.251]
  contrast mean 0.766 std 0.559
  palette/background index 0 contrast 0.219
  palette/background index 1 contrast 1.419
  palette/background index 2 contrast 0.874
  palette/background index 3 contrast 0.551
Dog geometry: unit-0 minus unit-1 margin, averaged over background
[[1.168 0.893 0.861 0.594]
 [1.243 1.022 0.953 0.712]
 [1.381 1.13  1.068 0.842]
 [1.437 1.201 1.127 0.871]]
Dog geometry: long minus short ear 
... [234 more characters in messages.jsonl]
~~~~

### Step 19: Astra

The current probes clearly distinguish the Cocker/Setter and Birman/Siamese orientations. Basset/Beagle remains ambiguous: ear length and blaze width have opposing effects. I’ll now evaluate the already-built texture controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block36.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7603468894958496, 3.8195443153381348, -5.382597923278809, 2.0398244857788086, -0.05840497836470604, -5.1721978187561035, -5.502963066101074, -6.416225910186768], [1.9105645418167114, 3.9632763862609863, -5.446441650390625, 1.9731632471084595, -0.13630031049251556, -5.320048809051514, -5.63780403137207, -6.489992618560791], [2.347864866256714, 4.372490882873535, -5.5610127449035645, 1.9011234045028687, -0.3141114115715027, -5.9171462059021, -6.123538017272949, -6.673006057739258], [3.223689556121826, 5.1412458419799805, -5.8737945556640625, 1.8321083784103394, -0.5769641995429993, -7.148223400115967, -7.143899440765381, -7.170565605163574], [-0.5101441144943237, 2.364500045776367, -3.152137517929077, 4.476903915405273, 1.2343765497207642, -7.01444673538208, -7.1577887535095215, -5.049592018127441], [-0.3095780611038208, 2.547117233276367, -3.2811965942382812, 4.3782148361206055, 1.1271482706069946, -7.071309566497803, -7.179040908813477, -5.121495246887207], [0.1820213496685028, 3.013627290725708, -3.653557300567627, 4.186683177947998, 0.8943653106689453, -7.3286333084106445, -7.359340190887451, -5.398271560668945], [1.3203039169311523, 4.033758163452148, -4.4806108474731445, 3.7489936351776123, 0.45284369587898254, -7.96890115737915, -7.825404644012451, -6.116744041442871], [-0.8093723654747009, 1.103408694267273, 0.849655270576477, -1.8952138423919678, -1.7733957767486572, -2.575308084487915, -1.4985194206237793, 0.03348516672849655], [-0.8255650997161865, 0.9644852876663208, 0.8153063058853149, -1.3290685415267944, -1.3331220149993896, -2.6955413818359375, -1.699320912361145, -0.12387366592884064], [-0.9320307970046997, 0.7143486738204956, 0.4159167408943176, 0.6149446964263916, 0.1473144292831421, -3.5485172271728516, -2.89728045463562, -1.019562840461731], [0.16079801321029663, 1.9158788919448853, -1.570999026298523, 2.3861918449401855, 0.8251532316207886, -5.326571941375732, -5.063429832458496, -3.1940319538116455], [-7.583561420440674, -4.996129035949707, 3.878443956375122, -5.935041904449463, -6.738102912902832, 2.2851874828338623, 5.063310146331787, 5.448639869689941], [-7.117777347564697, -4.979531288146973, 2.36314058303833, -4.361283302307129, -5.334644794464111, 2.8550801277160645, 4.942909240722656, 3.6322109699249268], [-5.628974914550781, -4.5259552001953125, 0.014373913407325745, -0.3472026288509369, -1.0723562240600586, 2.5122132301330566, 3.196425437927246, -0.4040966331958771], [-4.074983596801758, -3.0221872329711914, 0.535790741443634, 4.079304218292236, 3.252390146255493, -3.7245218753814697, -3.971735954284668, -2.350787878036499]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 71 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 20: Astra

Pass 14 evaluates the fixed cream-and-dark-point texture controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block37.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.282535433769226, 1.1866087913513184, -5.87880802154541, -0.4621444344520569, -0.18412962555885315, 1.8408582210540771, -1.9304661750793457, -6.613464832305908], [-0.8041781187057495, 1.5295413732528687, -5.743906021118164, -0.43998983502388, -0.24477693438529968, 1.2352920770645142, -2.2579915523529053, -6.4735493659973145], [0.9747047424316406, 2.8118841648101807, -5.711123466491699, -0.08939436078071594, -0.37248578667640686, -1.2974793910980225, -3.62109375, -6.506877422332764], [3.7330996990203857, 5.051131248474121, -6.097290515899658, 0.32375288009643555, -0.9443995356559753, -5.637721538543701, -6.326651096343994, -7.095945358276367], [2.0101022720336914, 3.581230640411377, -3.9783990383148193, 1.6940301656723022, 0.1104460060596466, -5.5740132331848145, -5.5855607986450195, -5.109836578369141], [2.169581651687622, 3.707037925720215, -4.044511795043945, 1.591213583946228, 0.018924888223409653, -5.6718010902404785, -5.658230304718018, -5.17882776260376], [2.744781017303467, 4.219269752502441, -4.417712211608887, 1.356326699256897, -0.26224732398986816, -6.196925640106201, -6.082457065582275, -5.611035346984863], [4.015235900878906, 5.418459892272949, -5.504849433898926, 1.056273341178894, -0.7551886439323425, -7.569238662719727, -7.358495712280273, -6.8802995681762695], [-1.351178526878357, 0.4332349896430969, 1.4204846620559692, -2.3313097953796387, -1.6460579633712769, -1.9113925695419312, -0.9055647850036621, 0.6336221694946289], [-1.2322580814361572, 0.31553584337234497, 1.325526475906372, -1.549115538597107, -0.9017109274864197, -2.190918207168579, -1.3290107250213623, 0.272325336933136], [-0.7557074427604675, 0.2313900589942932, 0.6278093457221985, 0.7324499487876892, 1.1292951107025146, -3.392754077911377, -3.0724542140960693, -1.144436001777649], [0.46675905585289, 1.6553447246551514, -1.4727641344070435, 2.150092601776123, 1.239287257194519, -4.976501941680908, -5.003605365753174, -3.163133382797241], [-6.811574459075928, -4.069316864013672, 4.918239116668701, -6.333379745483398, -5.555515289306641, 0.8299736380577087, 2.7679097652435303, 5.579522609710693], [-5.730541706085205, -3.3358662128448486, 4.154041290283203, -5.102607250213623, -4.309447288513184, 0.6628385186195374, 2.0132052898406982, 4.469160556793213], [-2.2333450317382812, -0.9210453033447266, 0.8781092762947083, 0.012909691780805588, 0.7898115515708923, -0.9152562618255615, -2.0860543251037598, -0.7371443510055542], [2.5330049991607666, 2.8691036701202393, -3.142268180847168, 0.5949128270149231, 0.37110793590545654, -4.183953762054443, -5.290153503417969, -4.16702127456665]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 70 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 21: Astra

Pass 15 evaluates the fixed buff/brown texture controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block38.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.5726394653320312, -1.872014045715332, -2.9611313343048096, 0.903677225112915, 0.9494142532348633, 2.5353939533233643, 0.461584210395813, -3.5245842933654785], [-3.5728909969329834, -1.7981258630752563, -3.3042542934417725, 1.0750463008880615, 1.2102125883102417, 2.4157464504241943, 0.2626931071281433, -4.025665283203125], [-3.3723251819610596, -1.3942681550979614, -4.9272847175598145, 1.189473032951355, 2.0164551734924316, 2.296584367752075, -0.6840912103652954, -6.292091369628906], [1.6424446105957031, 2.749394655227661, -8.270631790161133, -1.0573639869689941, 0.9889345169067383, -0.5237351655960083, -4.967099666595459, -9.643023490905762], [-4.377005100250244, -2.644430160522461, -4.066920757293701, 1.7754919528961182, 2.8815696239471436, 2.0036776065826416, -0.36071258783340454, -5.970963954925537], [-4.576009273529053, -2.7255373001098633, -4.188114643096924, 1.5911246538162231, 2.8060927391052246, 2.3627982139587402, -0.2974522113800049, -6.120764255523682], [-3.617833375930786, -1.8168437480926514, -5.153077602386475, 1.3260576725006104, 3.092057228088379, 1.9794766902923584, -1.5721410512924194, -7.346072196960449], [2.0023882389068604, 2.6830029487609863, -7.041393280029297, -1.2552986145019531, 0.9125884175300598, -1.1099048852920532, -5.028676986694336, -8.321497917175293], [-3.906809091567993, -2.9079642295837402, -0.32666707038879395, -1.0692120790481567, -1.4754817485809326, 2.9385268688201904, 1.9279134273529053, -0.11599285900592804], [-3.742440938949585, -2.6990506649017334, -0.43423956632614136, -0.712597668170929, -0.9609069228172302, 2.7125041484832764, 1.7062917947769165, -0.4744093716144562], [-3.1077089309692383, -1.9126397371292114, -2.0902316570281982, 1.29579496383667, 2.1399242877960205, 0.8880637288093567, -0.7980390787124634, -3.6506507396698], [0.7048667669296265, 1.607033610343933, -5.089890480041504, -0.7320957183837891, 1.0859001874923706, -0.40676483511924744, -3.772289991378784, -6.2922892570495605], [-4.4278740882873535, -3.6416213512420654, -1.5033692121505737, -0.7305572628974915, -1.370802640914917, 3.9617018699645996, 2.4946117401123047, -1.159454345703125], [-4.404428482055664, -3.499851703643799, -1.7781902551651, -0.3948621153831482, -0.8239988684654236, 3.9500889778137207, 2.22896671295166, -1.677056074142456], [-3.8567147254943848, -2.4643828868865967, -3.2882566452026367, 1.1647380590438843, 1.9983596801757812, 2.305652141571045, 0.022832244634628296, -4.632863521575928], [0.3947489559650421, 1.6374971866607666, -6.6776604652404785, -0.20742247998714447, 1.3234282732009888, 0.1503949761390686, -3.6056222915649414, -7.979687213897705]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 69 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 22: Astra

Pass 16 evaluates the fixed gray-and-white controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block39.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.734471321105957, -3.686391592025757, -4.038784980773926, 3.3776090145111084, 3.1822495460510254, 1.3736279010772705, -0.061124563217163086, -5.942923069000244], [-5.20608377456665, -3.181245803833008, -3.8238189220428467, 3.6975133419036865, 3.381394147872925, 0.4127648174762726, -0.9264405965805054, -5.886959552764893], [-4.144765377044678, -1.9492926597595215, -3.207597255706787, 4.440953731536865, 3.603346109390259, -2.089081048965454, -3.1007604598999023, -5.601268291473389], [-2.1128718852996826, 0.09337650239467621, -2.4850852489471436, 4.6176652908325195, 2.5517940521240234, -4.801990985870361, -5.2955780029296875, -4.577252388000488], [-5.373688697814941, -3.191635847091675, -1.841260313987732, 6.316320896148682, 5.090178489685059, -4.519598960876465, -5.611830234527588, -5.565834045410156], [-5.443348407745361, -3.283069372177124, -1.7621448040008545, 6.3466362953186035, 5.116946220397949, -4.539011478424072, -5.6184468269348145, -5.518618583679199], [-5.3074235916137695, -3.059705972671509, -1.4785797595977783, 6.511495590209961, 5.001392841339111, -5.090555667877197, -6.08730936050415, -5.240358829498291], [-4.646393299102783, -1.9274486303329468, -1.4045301675796509, 6.584033012390137, 4.190736770629883, -6.16301155090332, -6.880448818206787, -4.805215835571289], [-6.88252067565918, -5.55207633972168, -2.2773613929748535, -0.2221270203590393, -1.373113751411438, 4.626960754394531, 4.4395222663879395, -2.042936325073242], [-6.4339704513549805, -5.419556617736816, -2.139463186264038, 0.872898519039154, 0.18101093173027039, 3.6301493644714355, 3.3412227630615234, -2.679117441177368], [-5.507686614990234, -4.332082748413086, -1.2636841535568237, 5.193540096282959, 4.584625720977783, -2.8058371543884277, -3.4790596961975098, -4.667965888977051], [-4.9968390464782715, -2.7755815982818604, -0.7047085762023926, 6.370992660522461, 4.515064239501953, -5.689374923706055, -6.405296325683594, -4.364314079284668], [-6.4835381507873535, -5.25789737701416, -1.5003472566604614, -1.640398621559143, -3.2882330417633057, 4.961394309997559, 4.822995185852051, -0.37830474972724915], [-7.069501876831055, -5.824372291564941, -3.010560989379883, -0.4159896671772003, -1.85245680809021, 5.546198844909668, 4.819009780883789, -2.3563575744628906], [-5.9353861808776855, -4.848836898803711, -2.84647798538208, 3.031172275543213, 2.8013112545013428, 1.519444227218628, 0.5878640413284302, -4.768200874328613], [-4.549736499786377, -2.283007860183716, -1.9951058626174927, 5.739799976348877, 4.289794445037842, -4.385765075683594, -5.252126693725586, -5.1536736488342285]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 68 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 23: Astra

Pass 17 evaluates the fixed white-and-tan controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block40.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.438628673553467, -1.9246636629104614, -5.45169734954834, 1.5449433326721191, 2.2311267852783203, 2.683171272277832, 0.001437067985534668, -7.072178840637207], [-3.8918066024780273, -1.4293889999389648, -5.476034164428711, 1.6146206855773926, 2.2489407062530518, 2.1176462173461914, -0.43946513533592224, -7.087477684020996], [-1.9005643129348755, 0.279782772064209, -5.6223578453063965, 1.7244844436645508, 2.060624837875366, 0.055778298527002335, -2.0047898292541504, -7.078315258026123], [1.7788022756576538, 3.431135654449463, -6.093460559844971, 1.3798433542251587, 0.7134424448013306, -4.301564693450928, -4.893892288208008, -7.307905673980713], [-1.7301867008209229, -0.17603597044944763, -3.271766424179077, 4.10327672958374, 3.5619609355926514, -3.942296266555786, -4.811663627624512, -5.835238456726074], [-1.2844257354736328, 0.21944615244865417, -3.4982199668884277, 3.9972333908081055, 3.3824164867401123, -4.139557838439941, -4.931423187255859, -5.962718963623047], [0.05826706066727638, 1.4879066944122314, -3.9984805583953857, 3.5192058086395264, 2.473392963409424, -5.037621974945068, -5.421237945556641, -5.9858527183532715], [2.4476161003112793, 4.037426948547363, -5.211345195770264, 2.4887893199920654, 0.8465787768363953, -7.121706962585449, -6.798473358154297, -6.678682327270508], [-2.265385866165161, -1.1909016370773315, -1.6425482034683228, 0.5647116899490356, 0.7471829652786255, 0.38773053884506226, 0.19103917479515076, -2.4876630306243896], [-1.913272738456726, -0.9495176076889038, -1.8612126111984253, 1.2236069440841675, 1.5146836042404175, -0.38122451305389404, -0.738479733467102, -3.0756008625030518], [-1.7574387788772583, -0.8786596059799194, -2.0167717933654785, 2.9092767238616943, 3.17218279838562, -2.645754337310791, -3.3113489151000977, -4.304073810577393], [-0.6122978329658508, 0.4414488673210144, -2.435987949371338, 3.642355442047119, 2.892300605773926, -4.58206033706665, -4.986266136169434, -4.785331726074219], [-3.418527364730835, -2.6678035259246826, -0.2675118148326874, -1.538040041923523, -2.3130104541778564, 2.4489545822143555, 2.7804362773895264, 0.39877215027809143], [-2.7322185039520264, -2.1258246898651123, -0.983245313167572, -0.583821177482605, -1.0860469341278076, 2.1066734790802, 2.1941978931427, -0.7126260995864868], [-1.0616540908813477, -0.7106848955154419, -2.740840196609497, 1.5916815996170044, 2.2613091468811035, -0.9056023359298706, -1.9613161087036133, -4.17411994934082], [2.951465606689453, 2.5408685207366943, -6.312635898590088, 1.793389081954956, 3.214402675628662, -5.644521713256836, -6.899601459503174, -8.47968578338623]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 24: Astra

Pass 18 evaluates the fixed tan-and-black controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block41.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.267033100128174, -1.8109251260757446, -4.9933319091796875, 0.6762097477912903, 0.7945737242698669, 3.964747428894043, 0.2921285629272461, -5.604413032531738], [-4.099508762359619, -1.7279555797576904, -5.0959882736206055, 0.7651392817497253, 0.9783459901809692, 3.7755815982818604, 0.13256335258483887, -5.8061065673828125], [-2.687302589416504, -0.7189424633979797, -5.740792274475098, 0.5861223340034485, 1.2717424631118774, 2.8826279640197754, -1.184104323387146, -6.7338056564331055], [2.2892651557922363, 2.5359063148498535, -7.066169738769531, -1.2631316184997559, 0.5012078285217285, -0.6464954614639282, -5.04469633102417, -8.03996467590332], [-2.7521567344665527, -1.240740418434143, -5.132734775543213, 1.0395970344543457, 2.337888717651367, 2.0756962299346924, -1.7558696269989014, -6.727936267852783], [-2.5784149169921875, -1.1751283407211304, -5.15155553817749, 0.967456042766571, 2.400517463684082, 1.9839797019958496, -2.0237512588500977, -6.82193660736084], [-0.7601022720336914, 0.07803305983543396, -5.770351409912109, 0.1255001425743103, 2.048234224319458, 1.1478638648986816, -3.5160655975341797, -7.276321887969971], [4.583420276641846, 3.6909537315368652, -7.367645740509033, -2.2708981037139893, 0.2923824191093445, -2.7091164588928223, -7.191221714019775, -8.470303535461426], [-2.3977179527282715, -1.6208566427230835, -0.8270888924598694, 0.2293945550918579, 0.9850962162017822, 1.4490408897399902, -1.147290825843811, -1.7877538204193115], [-2.590088367462158, -1.6909935474395752, -1.085100769996643, 0.15570037066936493, 1.0534297227859497, 1.762129545211792, -1.2007516622543335, -2.1566169261932373], [-1.8472676277160645, -1.2308504581451416, -1.9108070135116577, -0.03574599698185921, 1.4554412364959717, 1.5080033540725708, -2.2584662437438965, -3.2034997940063477], [1.7162742614746094, 1.3763666152954102, -3.3991079330444336, -1.644748330116272, 0.5051230788230896, -0.8280338048934937, -4.686131477355957, -4.240161895751953], [-2.4648385047912598, -1.433592438697815, -0.7611462473869324, -1.0028600692749023, -1.1404516696929932, 2.806586265563965, 0.11974212527275085, -0.6738287210464478], [-2.1361899375915527, -1.0208866596221924, -1.1311736106872559, -0.8827925324440002, -0.927038848400116, 2.645378351211548, -0.29929792881011963, -1.1204590797424316], [-0.5831923484802246, 0.325964093208313, -2.6644225120544434, -0.08269612491130829, 0.031370822340250015, 0.9526054859161377, -2.2259109020233154, -2.9947803020477295], [1.7144967317581177, 1.8257079124450684, -3.623694658279419, -0.2160899043083191, 0.24120938777923584, -1.5816650390625, -4.691472053527832, -4.241706371307373]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 25: Astra

Pass 19 evaluates the fixed white-and-dark-gray controls.
```execute
{"networks":["source"],"inputs":"/work/probes/block42.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.8196985721588135, -0.3381674289703369, -3.842019557952881, 4.063652992248535, 2.5359299182891846, -2.578327178955078, -3.4584062099456787, -5.530979156494141], [-2.617546558380127, -0.14135971665382385, -3.8507025241851807, 4.038515090942383, 2.4380462169647217, -2.751330614089966, -3.6027231216430664, -5.507526874542236], [-1.7489503622055054, 0.7206117510795593, -3.746829032897949, 4.035578727722168, 2.029120445251465, -3.7191834449768066, -4.393929958343506, -5.3284735679626465], [-0.07276925444602966, 2.4390437602996826, -4.122204780578613, 3.8482377529144287, 1.1049519777297974, -5.675974369049072, -5.860865592956543, -5.473166465759277], [-3.016578435897827, -0.3343644142150879, -1.4644051790237427, 5.271317958831787, 2.6178956031799316, -5.826756000518799, -6.2036542892456055, -3.927123785018921], [-2.729872226715088, -0.07888984680175781, -1.6723383665084839, 5.1744208335876465, 2.5125551223754883, -5.859413146972656, -6.236342430114746, -4.057653427124023], [-1.9910478591918945, 0.6842883229255676, -2.251476526260376, 5.033111572265625, 2.178546190261841, -6.1573591232299805, -6.490408897399902, -4.459127902984619], [-0.17995786666870117, 2.605020523071289, -3.891247272491455, 4.613858699798584, 1.3383725881576538, -7.20471715927124, -7.11802864074707, -5.710257053375244], [-1.158693552017212, 0.4841879606246948, 0.5654240250587463, -1.59403657913208, -1.7632627487182617, -0.9186394214630127, 0.013310819864273071, 0.3945036828517914], [-1.378702163696289, -0.03636392951011658, 0.818677544593811, -0.22376275062561035, -0.3672179877758026, -1.7109018564224243, -0.9118765592575073, -0.07421994209289551], [-2.587836503982544, -1.3564943075180054, 0.6331872940063477, 2.939635753631592, 2.3832578659057617, -3.873128890991211, -3.663428783416748, -1.7828041315078735], [-2.0288619995117188, -0.11858206987380981, -0.7435083985328674, 4.117339134216309, 2.3020927906036377, -5.197757720947266, -5.393763065338135, -3.1060004234313965], [-4.829896926879883, -3.1102168560028076, 3.1714284420013428, -4.1400065422058105, -3.9568214416503906, 0.9245052337646484, 2.3464362621307373, 3.8744218349456787], [-3.9727284908294678, -2.710009813308716, 2.1955440044403076, -2.5301430225372314, -2.4448184967041016, 1.11168372631073, 1.8713493347167969, 2.42726993560791], [-3.3279168605804443, -2.019151449203491, -1.415906310081482, 1.921155333518982, 2.311607837677002, -0.07880759239196777, -1.1467543840408325, -3.1978871822357178], [-0.9043701887130737, 0.8377915620803833, -2.3187577724456787, 3.252890110015869, 1.6613914966583252, -3.9506373405456543, -4.374584197998047, -3.8806846141815186]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 26: Astra

Pass 20 completes the prebuilt texture controls with the green-background palette.
```execute
{"networks":["source"],"inputs":"/work/probes/block43.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.087599277496338, -1.8259854316711426, 1.6036220788955688, 0.5121201872825623, 0.3136087954044342, -0.6780062913894653, -2.469714641571045, 0.036738403141498566], [-4.129297733306885, -1.884076476097107, 1.5465774536132812, 0.7181185483932495, 0.5063775777816772, -0.7615010738372803, -2.578404426574707, -0.12277226150035858], [-3.3949174880981445, -1.3763350248336792, 0.7420107126235962, 1.8200883865356445, 1.1826931238174438, -1.8998503684997559, -3.4727253913879395, -1.1750973463058472], [-0.9570062756538391, 1.1731303930282593, -1.8889957666397095, 3.353548765182495, 1.268736481666565, -4.696430206298828, -5.316863059997559, -3.507575750350952], [-4.794673442840576, -3.2081844806671143, 2.078486680984497, 2.8115246295928955, 2.5482699871063232, -3.4756557941436768, -4.4368743896484375, -1.0442681312561035], [-4.704523086547852, -3.056035041809082, 1.9670833349227905, 2.8637335300445557, 2.5076982975006104, -3.5260353088378906, -4.537765026092529, -1.1129051446914673], [-3.7842180728912354, -1.8944505453109741, 0.8551243543624878, 3.409153699874878, 2.3812429904937744, -4.065161228179932, -5.094620704650879, -1.9044262170791626], [-0.46855562925338745, 1.7209910154342651, -2.2208213806152344, 3.693110227584839, 1.2809436321258545, -5.706165790557861, -6.216187953948975, -3.9937589168548584], [-5.815010070800781, -3.74539852142334, 4.269957065582275, -3.3488869667053223, -2.819570541381836, -0.01529565081000328, 1.3911362886428833, 3.826519012451172], [-5.444576263427734, -3.6555707454681396, 3.968928575515747, -1.4471979141235352, -0.8652026057243347, -0.8582892417907715, 0.011383548378944397, 2.479278326034546], [-4.246743202209473, -2.950697660446167, 1.589666724205017, 2.916829824447632, 2.6843061447143555, -3.4010009765625, -3.890756368637085, -1.3133126497268677], [-2.631669521331787, -0.34976285696029663, -1.094527006149292, 4.657003879547119, 2.4875152111053467, -5.3025360107421875, -5.836724281311035, -3.4764106273651123], [-2.864921808242798, -1.8201401233673096, 1.8523932695388794, -1.8444761037826538, -1.4859378337860107, 0.6424216032028198, 0.07910287380218506, 1.8266878128051758], [-3.3699100017547607, -2.1019210815429688, 2.4019176959991455, -1.4373105764389038, -0.9516398906707764, -0.1464536488056183, -0.6639724969863892, 1.817972183227539], [-4.578258991241455, -3.1987409591674805, 2.9908180236816406, 0.7849372029304504, 1.1966078281402588, -2.30842924118042, -3.123189926147461, 0.6458443403244019], [-3.3675620555877686, -1.9994280338287354, 0.9120396971702576, 3.4708282947540283, 2.8357200622558594, -4.529361724853516, -5.842866897583008, -2.077461004257202]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 27: Astra

I’ll also inspect spatial back-projections from the class weights. These use transposed weight operators and a stated pooling adjoint—not hidden activations or a forward evaluation.
```python
# WHY: Construct weight-only spatial class templates using reverse linear operators, without evaluating any input.
import numpy as np
from scipy.ndimage import gaussian_filter
A={k:np.asarray(v) for k,v in W.items()}
def ct(z,w,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    B,O,H,U=z.shape
    I=w.shape[1]*groups
    dest=np.zeros((B,I,*shape))
    og=O//groups; ig=I//groups
    for ky in range(w.shape[2]):
        ys=np.arange(H)*stride-pad[0]+ky*dilation
        sy=np.where((ys>=0)&(ys<shape[0]))[0]; dy=ys[sy]
        for kx in range(w.shape[3]):
            xs=np.arange(U)*stride-pad[1]+kx*dilation
            sx=np.where((xs>=0)&(xs<shape[1]))[0]; dx=xs[sx]
            if not len(sy) or not len(sx): continue
            for g in range(groups):
                src=z[:,g*og:(g+1)*og][:,:,sy][:,:,:,sx]
                block=np.einsum("bohw,oi->bihw",src,w[g*og:(g+1)*og,:,ky,kx],optimize=True)
                for yi,y in enumerate(dy):
                    dest[:,g*ig:(g+1)*ig,y,dx]+=block[:,:,yi,:]
    return dest
def norm(z):
    return z/(np.sqrt((z*z).mean(axis=tuple(range(1,z.ndim)),keepdims=True))+1e-10)
F=A["fc2_w"]-A["fc2_w"].mean(0)
results={}
for method in ["linear","positive","quad_positive"]:
    Q=F.copy()
    if method=="quad_positive":
        for inds in [[0,1,3,4],[2,5,6,7]]:
            Q[inds]-=Q[inds].mean(0)
    if method!="linear": Q=np.maximum(Q,0)
    Q=Q@A["fc1_w"]
    if method!="linear": Q=np.maximum(Q,0)
    z=np.zeros((8,128,8,8))
    z[:,:,3:5,3:5]=Q[:,:,None,None]/4
    for layer,shape,stride,pad,dil,groups in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4)]:
        z0=z
        z=ct(z,A[f"conv{layer}_w"],shape,stride,pad,dil,groups)
        if layer==4: z+=z0
        if method!="linear": z=np.maximum(z,0)
        z=norm(z)
    # Uniform adjoint of the stated 2x2 pooling geometry; no input-dependent switches.
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    for layer,shape,stride,pad,dil in [
        (3,(16,16),1,(2,2),2),(2,(32,32),2,(2,1),1),(1,(64,64),2,(1,2),1)]:
        z=ct(z,A[f"conv{layer}_w"],shape,stride,pad,dil,1)
        if layer>1 and method!="linear": z=np.maximum(z,0)
        z=norm(z)
    results[method]=z
np.savez("/work/spatial_weight_templates.npz",**results)
np.set_printoptions(precision=2,suppress=True,linewidth=160)
for method,z in results.items():
    print("\nMETHOD",method)
    print("Mean RGB coefficients by class",z.mean((2,3)))
    smooth=gaussian_filter(z,(0,0,2,2))
    for i,j in [(0,1),(3,4),(2,7),(5,6)]:
        d=smooth[i]-smooth[j]
        d/=np.sqrt(np.mean(d*d))+1e-9
        print("Pair",i,j,"RGB contrast",d.mean((1,2)))
        print("Coarse brightness contrast")
        print(np.round(d.mean(0).reshape(8,8,8,8).mean((1,3)),1))
```

> **Reviewer note on this step (code): allowed.** Transposed-convolution back-projection of class weight directions; no input is propagated forward.

**Test harness** (ran the program)

~~~~text

METHOD linear
Mean RGB coefficients by class [[-0.02 -0.1  -0.04]
 [ 0.01 -0.18 -0.05]
 [-0.18  0.18 -0.19]
 [-0.08  0.09  0.04]
 [-0.07  0.08 -0.02]
 [ 0.28 -0.19  0.18]
 [ 0.2  -0.1   0.15]
 [-0.08  0.09 -0.1 ]]
Pair 0 1 RGB contrast [-0.26  0.72  0.06]
Coarse brightness contrast
[[ 0.1  0.3  0.4  0.5  0.5  0.6  0.7  0.4]
 [ 0.2  0.6  0.6  0.6  0.6  0.7  0.9  0.5]
 [ 0.4  0.5  0.4  0.3  0.3  0.5  0.8  0.6]
 [ 0.5  0.3 -0.  -0.1 -0.1  0.1  0.5  0.6]
 [ 0.4 -0.1 -0.4 -0.5 -0.6 -0.5  0.1  0.5]
 [ 0.3 -0.2 -0.6 -0.6 -0.7 -0.7 -0.2  0.2]
 [ 0.3 -0.1 -0.3 -0.3 -0.4 -0.4 -0.1  0.3]
 [ 0.3  0.2  0.1  0.2  0.2  0.2  0.3  0.4]]
Pair 3 4 RGB contrast [-0.07  0.18  0.72]
Coarse brightness contrast
[[-0.  -0.1 -0.1 -0.1 -0.2 -0.3 -0.3 -0.3]
 [-0.1 -0.   0.1  0.3  0.2 -0.  -0.2 -0.3]
 [-0.1  0.1  0.3  0.4  0.5  0.3 -0.  -0.3]
 [-0.2  0.3  0.4  0.5  0.6  0.6  0.2 -0.3]
 [-0.1  0.6  0.7  0.7  0.9  1.   0.6 -0.2]
 [ 0.1  0.8  0.9  0.8  1.   1.3  0.9 -0. ]
 [ 0.1  0.7  0.7  0.6  0.7  0.9  0.7 -0. ]
 [ 0.   0.2  0.3  0.2  0.2  0.2  0.1 -0.1]]
Pair 2 7 RGB contrast [-0.76  0.69 -0.68]
Coarse brightness contrast
[[-0.1 -0.1 -0.1 -0.2 -0.1 -0.1 -0.1 -0.1]
 [-0.1 -0.3 -0.3 -0.4 -0.3 -0.3 -0.3 -0.2]
 [-0.1 -0.3 -0.3 -0.4 -0.4 -0.4 -0.4 -0.1]
 [-0.  -0.4 -0.3 -0.2 -0.3 -0.5 -0.4  0.1]
 [ 0.  -0.5 -0.4 -0.2 -0.4 -0.7 -0.5  0.2]
 [-0.  -0.7 -0.5 -0.3 -0.5 -0.9 -0.7  0.1]
 [-0.  -0.5 -0.4 -0.2 -0.3 -0.6 -0.5  0.1]
 [ 0.  -0.1 -0.1  0.1  0.1 -0.1  0.   0.2]]
Pair 5 6 RGB contrast [ 0.48 -0.58  0.2 ]
Coarse brightness contrast
[[ 0.1  0.2  0.2  0.1  0.1  0.2  0.3  0.3]
 [ 0.2  0.3  0.2  0.   0.1  0.2  0.3  0.3]
 [ 0.2  0.2  0.1 -0.1 -0.   0.1  0.3  0.4]
 [ 0.2  0.3  0.  -0.1 -0.1  0.   0.3  0.4]
 [ 0.3  0.4  0.1 -0.2 -0.2  0.1  0.3  0.3]
 [ 0.3  0.4  0.  -0.4 -0.3 -0.1  0.1  0.1]
 [ 0.2  0.1 -0.2 -0.5 -0.5 -0.3 -0.2 -0. ]
 [-0.  -0.2 -0.4 -0.5 -0.5 -0.5 -0.4 -0.2]]

METHOD positive
Mean RGB coefficients by class [[-0.05  0.04 -0.  ]
 [-0.02  0.    0.02]
 [-0.03 -0.07  0.03]
 [-0.05 -0.02  0.09]
 [-0.06  0.01  0.06]
 [-0.06 -0.01  0.08]
 [-0.03 -0.07  0.1 ]
 [-0.01 -0.12  0.07]]
Pair 0 1 RGB contrast [-0.47  0.56 -0.29]
Coarse brightness contrast
[[-0.2 -0.1  0.   0.  -0.1 -0.2 -0.1 -0. ]
 [-0.2 -0.   0.1  0.1 -0.1 -0.3 -0.1  0.1]
 [-0.2  0.   0.2  0.  -0.3 -0.4  0.1  0.4]
 [-0.5 -0.   0.2 -0.2 -0.6 -0.6 -0.   0.5]
 [-0.6 -0.2 -0.2 -0.5 -0.8 -0.8 -0.2  0.2]
 [-0.2 -0.2 -0.2 -0.1  0.  -0.1 -0.2 -0.1]
 [ 0.1 -0.   0.1  0.2  0.3  0.1  0.   0. ]
 [ 0.4  0.2  0.2  0.2  0.2  0.1  0.1 -0. ]]
Pair 3 4 RGB contrast [ 0.15 -0.46  0.48]
Coarse brightness contrast
[[ 0.1 -0.2 -0.4 -0.3  0.   0.3  0.1 -0.2]
 [ 0.1 -0.1 -0.6 -0.3  0.1  1.   0.4 -0.4]
 [-0.1 -0.2 -0.5 -0.1  0.5  1.6  0.8 -0.6]
 [ 0.  -0.1 -0.7 -0.   0.5  1.3  0.8 -0.4]
 [ 0.2 -0.1 -0.8 -0.1  0.4  0.9  0.4 -0.1]
 [ 0.1 -0.2 -0.6  0.1  0.5  0.6  0.2 -0.1]
 [-0.1 -0.2 -0.3  0.4  0.4  0.2  0.  -0. ]
 [-0.  -0.1 -0.   0.1 -0.1 -0.1 -0.1 -0. ]]
Pair 2 7 RGB contrast [-0.39  0.79 -0.49]
Coarse brightness contrast
[[-0.1 -0.1 -0.
... [2699 more characters in messages.jsonl]
~~~~

### Step 28: Astra

The spatial templates are consistent with the tentative map: swaps (0,1), (3,4), and (2,7), with (5,6) unchanged. I’ll evaluate another fixed group of render variants to check how repeatable the earlier contrasts are.
```execute
{"networks":["source"],"inputs":"/work/probes/block08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6616747379302979, 1.352184772491455, -2.563854217529297, 1.4190573692321777, 1.3507713079452515, -3.6181066036224365, -3.844414234161377, -3.6318535804748535], [2.228982448577881, 1.6042619943618774, -2.639716148376465, 1.028990626335144, 1.414212703704834, -3.8765933513641357, -4.399363040924072, -3.811859607696533], [-6.101655006408691, -4.020732879638672, 4.800351619720459, -4.40146541595459, -3.478046178817749, -0.15317444503307343, 1.7190438508987427, 4.586878776550293], [-2.475085973739624, -1.9253085851669312, -0.45488590002059937, -0.47038790583610535, -0.8148695826530457, 2.1973235607147217, 0.8611233234405518, -0.2514983117580414], [-0.8550112843513489, 0.6685092449188232, -1.9545987844467163, 3.593271017074585, 1.8839635848999023, -4.52603006362915, -4.6891655921936035, -3.577317476272583], [-4.840808391571045, -3.7720038890838623, 0.1459791660308838, -1.326696515083313, -2.326042890548706, 2.694183349609375, 3.3876044750213623, 0.7879830598831177], [-4.405200958251953, -3.2538444995880127, 0.397320032119751, -0.317505419254303, -0.8312124609947205, 1.4730565547943115, 2.3573577404022217, 0.012590181082487106], [-5.33780574798584, -3.6547703742980957, 4.348719596862793, -2.5496208667755127, -1.6102852821350098, -0.8652767539024353, 0.381197065114975, 3.238233804702759], [4.6011738777160645, 3.209075450897217, -3.703122615814209, -1.5106679201126099, 0.4282653331756592, -4.845717430114746, -5.604689121246338, -4.546409606933594], [3.5297205448150635, 2.3472094535827637, -2.312633752822876, -1.9788810014724731, 0.5940970182418823, -4.363440036773682, -5.365874767303467, -3.260274648666382], [-5.788893699645996, -4.207439422607422, 0.24519075453281403, -1.550649881362915, -1.6986678838729858, 3.642913579940796, 2.616691827774048, 0.058170802891254425], [-1.9358012676239014, -3.6981136798858643, 0.7411870956420898, 1.0227642059326172, 3.905395746231079, -2.3618273735046387, -5.619950294494629, -2.4061920642852783], [-0.41363444924354553, 0.4706285893917084, -2.0946381092071533, 2.7010223865509033, 2.1100168228149414, -3.3871610164642334, -3.616518259048462, -3.7340850830078125], [-5.5905985832214355, -3.9063611030578613, -2.271207809448242, -0.4318595230579376, -0.9765454530715942, 4.75981330871582, 2.3888988494873047, -2.2643492221832275], [-5.563767910003662, -4.263525009155273, -2.39200758934021, 0.3355819284915924, -0.14286205172538757, 3.5701732635498047, 3.155832290649414, -2.7028448581695557], [-4.350697994232178, -3.140192747116089, 1.1443284749984741, -0.5368939638137817, -0.12149140238761902, 1.2767003774642944, 0.9555989503860474, 0.10969355702400208]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 62 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 29: Astra

Pass 22 continues the unchanged render suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.94787073135376, 3.641362428665161, -5.675649166107178, -0.16929017007350922, 1.2598415613174438, -5.81211519241333, -6.3230671882629395, -6.858308792114258], [5.076444625854492, 3.3739893436431885, -5.508140563964844, -0.15861161053180695, 1.5873093605041504, -5.878280162811279, -6.8888726234436035, -6.818126678466797], [-2.419191360473633, -2.3938021659851074, 1.4587641954421997, 0.09528690576553345, 0.19269536435604095, -0.8612325191497803, 0.20549863576889038, 0.5687907934188843], [1.2536288499832153, -1.097906231880188, -3.611250877380371, 1.749598503112793, 3.7505218982696533, -2.541598320007324, -5.3171892166137695, -5.860888957977295], [1.8379077911376953, 2.3501787185668945, -3.8061656951904297, 3.079768657684326, 1.695749044418335, -6.370025634765625, -6.092518329620361, -5.418651103973389], [-4.297891616821289, -3.7707936763763428, -1.9230283498764038, 0.3453271687030792, -0.0062035247683525085, 2.9490368366241455, 2.6436970233917236, -2.155250310897827], [-1.3437204360961914, -1.253539800643921, -2.274677276611328, 2.2165277004241943, 1.9021145105361938, -1.3612630367279053, -1.4472275972366333, -3.583801507949829], [-1.9393171072006226, -2.068237066268921, 1.4574365615844727, 0.5684947371482849, 1.091871976852417, -1.9264626502990723, -1.12472403049469, -0.04818711429834366], [3.830411672592163, 2.621335029602051, -3.8529293537139893, 0.25219884514808655, 1.485222578048706, -5.246396541595459, -5.819952011108398, -5.155834674835205], [4.72077751159668, 2.97847056388855, -4.646540641784668, 0.16101625561714172, 1.7485287189483643, -5.97273063659668, -6.94475793838501, -6.096652507781982], [-3.583017349243164, -3.0986058712005615, -0.1251787543296814, 0.21862831711769104, -0.17472974956035614, 1.6378477811813354, 1.7680431604385376, -0.48888304829597473], [-3.0103673934936523, -4.159232139587402, 1.4359792470932007, 3.0349314212799072, 4.6489105224609375, -4.369632720947266, -5.57670259475708, -2.6168041229248047], [-0.6672477126121521, -0.12235987186431885, -1.9187957048416138, 4.0876078605651855, 3.0053935050964355, -5.206529140472412, -5.728071689605713, -4.292648792266846], [-3.260664701461792, -3.268995761871338, 1.5134588479995728, 1.9906493425369263, 2.7578988075256348, -2.526752471923828, -2.6393842697143555, -1.1914458274841309], [-3.9038033485412598, -3.4662582874298096, -1.3126413822174072, 1.234418511390686, 0.8250571489334106, 1.3461191654205322, 1.4054659605026245, -2.1443822383880615], [-2.742825746536255, -2.6561238765716553, 0.9694443345069885, 1.2704230546951294, 1.264917016029358, -1.0483710765838623, -0.6792213916778564, -0.42678913474082947]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 61 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 30: Astra

Pass 23 evaluates the next fixed variants.
```execute
{"networks":["source"],"inputs":"/work/probes/block10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.0229508876800537, 2.4863507747650146, -2.421691417694092, -0.6269755363464355, 0.16000159084796906, -3.791456460952759, -3.9708242416381836, -3.150151491165161], [0.9403468370437622, 0.9806135892868042, -0.36683744192123413, -0.40795427560806274, 0.6047043800354004, -2.9685378074645996, -3.0560007095336914, -1.3779510259628296], [-6.457455158233643, -4.341680526733398, 5.275938987731934, -3.766660451889038, -2.5929484367370605, -0.6926102638244629, 0.9615095853805542, 4.257721900939941], [-2.7387630939483643, -2.0002222061157227, -0.3550775647163391, -0.25887176394462585, -0.417743057012558, 2.0136878490448, 0.9263497591018677, -0.4222353398799896], [-2.517094850540161, -1.0230711698532104, -0.19616304337978363, 3.3818864822387695, 2.1101603507995605, -3.825495958328247, -3.8265581130981445, -2.2026355266571045], [-4.632055759429932, -3.589005708694458, -0.7493051886558533, -0.7180123329162598, -1.6799274682998657, 2.9894533157348633, 3.120426654815674, -0.25178420543670654], [-2.7261123657226562, -1.6852542161941528, -1.0612022876739502, 1.340411901473999, 0.9610098600387573, -0.24841618537902832, 0.003309391438961029, -2.0397870540618896], [-5.479777812957764, -3.9394729137420654, 4.483536720275879, -1.4000487327575684, -0.3809863030910492, -1.7924100160598755, -0.7882306575775146, 2.521268367767334], [3.8963534832000732, 2.753657817840576, -4.306451320648193, 0.1689937710762024, 1.1071228981018066, -4.777512073516846, -5.333121299743652, -5.356761932373047], [3.113471269607544, 1.794745683670044, -3.164842367172241, 0.5090885758399963, 1.7763972282409668, -4.504273414611816, -5.484865665435791, -4.577933311462402], [-5.472821235656738, -4.0454254150390625, 1.3120555877685547, -1.9250311851501465, -2.0366580486297607, 2.4620189666748047, 2.8338136672973633, 1.247183918952942], [-3.366381883621216, -5.049120903015137, 1.5551345348358154, 1.219706416130066, 4.500473976135254, -2.589398145675659, -5.593259334564209, -2.380837917327881], [1.8968441486358643, 2.3965933322906494, -4.0862040519714355, 2.318044662475586, 1.3434100151062012, -5.044302463531494, -4.813728332519531, -5.237643241882324], [-4.720245838165283, -3.41559100151062, -1.7700612545013428, -0.20691785216331482, -0.8155711889266968, 3.698981523513794, 2.303831100463867, -1.666961669921875], [-4.660439491271973, -3.6899173259735107, -1.2672755718231201, 0.3670024275779724, -0.030379798263311386, 2.3544912338256836, 2.458385467529297, -1.7747976779937744], [-4.252701759338379, -3.2831103801727295, 1.329137921333313, -0.6939133405685425, -0.5402557849884033, 1.1361310482025146, 1.5567357540130615, 0.6028149127960205]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 60 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 31: Astra

Pass 24 continues the fixed render variants.
```execute
{"networks":["source"],"inputs":"/work/probes/block11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.923721790313721, 3.2284696102142334, -5.196920871734619, 0.12707574665546417, 1.389699101448059, -5.798007011413574, -6.556533336639404, -6.3977789878845215], [4.942982196807861, 3.249575138092041, -5.08619499206543, -0.17254580557346344, 1.2127149105072021, -5.552430629730225, -6.4497504234313965, -6.213611125946045], [-3.598676919937134, -2.807243824005127, 3.00408935546875, -1.6854017972946167, -0.9367572665214539, -0.7605932950973511, 0.6880464553833008, 2.2366137504577637], [1.1690419912338257, -0.9271332621574402, -3.528019428253174, 1.396799921989441, 3.545379638671875, -2.106659412384033, -5.079366683959961, -5.600980281829834], [2.373950958251953, 2.569145917892456, -3.3914480209350586, 2.04076886177063, 0.96807861328125, -5.789540767669678, -5.535496234893799, -4.657459735870361], [-4.21087646484375, -3.4049265384674072, -1.4322216510772705, -0.03483206778764725, -0.4430710971355438, 3.144976854324341, 2.370539426803589, -1.4980734586715698], [-1.4350929260253906, -1.2228823900222778, -1.0859638452529907, 1.339155673980713, 1.0970948934555054, -0.7698259949684143, -0.5946793556213379, -2.0063061714172363], [-2.708173990249634, -2.4715123176574707, 2.3116512298583984, -0.16931606829166412, 0.86322420835495, -1.8600797653198242, -1.040880799293518, 0.6274280548095703], [6.1830153465271, 4.290628433227539, -5.1441545486450195, -1.478348970413208, 0.4175773561000824, -6.400394439697266, -7.093745708465576, -6.205262184143066], [5.955684185028076, 3.4514052867889404, -4.7514801025390625, -1.353635311126709, 1.0361279249191284, -5.979541778564453, -7.39822244644165, -5.84798002243042], [-2.607187509536743, -2.717475652694702, -1.1493154764175415, 0.969113290309906, 0.7942013144493103, 1.0512080192565918, 0.9868160486221313, -1.7519396543502808], [0.01991518959403038, -1.5502737760543823, -0.7029945254325867, 2.5147902965545654, 3.755180597305298, -4.468039035797119, -6.165116786956787, -3.583950996398926], [0.6124502420425415, 0.8951979875564575, -2.831176519393921, 2.9594640731811523, 2.283695697784424, -4.442264080047607, -4.6543869972229, -4.592983722686768], [-2.211947441101074, -2.6526987552642822, 0.7729002833366394, 2.3202621936798096, 3.1063790321350098, -3.0192861557006836, -3.446117877960205, -1.8453648090362549], [-2.6586673259735107, -2.7975618839263916, -2.3621654510498047, 1.930181860923767, 1.7177213430404663, 0.2995365560054779, 0.11702311038970947, -3.441027879714966], [-1.9964278936386108, -2.277878522872925, 0.04853249341249466, 1.3643752336502075, 1.4376311302185059, -0.7859814763069153, -0.7371989488601685, -1.166623592376709]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 59 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 32: Astra

Pass 25 evaluates the next prebuilt block.
```execute
{"networks":["source"],"inputs":"/work/probes/block12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8993971347808838, 1.6016583442687988, -2.4874563217163086, 0.9523487687110901, 0.9625718593597412, -3.4638381004333496, -3.499190330505371, -3.387600898742676], [1.4306367635726929, 1.178754448890686, -1.9180938005447388, 1.3216856718063354, 1.4213521480560303, -3.632087469100952, -3.8570444583892822, -3.1596739292144775], [-6.237796306610107, -4.077282905578613, 4.904078006744385, -4.220976829528809, -3.361271619796753, -0.2899778187274933, 1.5930806398391724, 4.547114849090576], [-2.880359649658203, -2.112515926361084, 0.5145878791809082, -0.9918256402015686, -1.2345049381256104, 1.7122520208358765, 1.1359291076660156, 0.6935888528823853], [-2.543790340423584, -0.5419144630432129, -1.2166255712509155, 4.298525810241699, 2.3793771266937256, -4.5361409187316895, -4.663458824157715, -3.2234692573547363], [-4.721866130828857, -3.6385321617126465, 0.5733698010444641, -1.3845192193984985, -2.2897167205810547, 2.3032214641571045, 3.134817361831665, 1.1392182111740112], [-4.436103820800781, -3.2717857360839844, 0.6911121606826782, 0.18005797266960144, -0.41996702551841736, 0.887938380241394, 1.8214924335479736, 0.01602177321910858], [-5.336190223693848, -3.6978392601013184, 4.428352355957031, -2.188999891281128, -1.3571300506591797, -1.212465763092041, 0.3518247604370117, 3.118457317352295], [3.099975824356079, 2.686218738555908, -2.968008041381836, -0.6319323182106018, 0.23032599687576294, -3.943707227706909, -3.8452718257904053, -3.7009835243225098], [4.2492475509643555, 3.4991071224212646, -4.259861469268799, -0.7970101237297058, 0.402273029088974, -4.921412467956543, -5.150067329406738, -5.1875152587890625], [-5.205385684967041, -3.881587266921997, 0.6127276420593262, -1.4502192735671997, -1.7175371646881104, 2.669938087463379, 2.8579506874084473, 0.5746386051177979], [-3.7794620990753174, -5.265030860900879, 2.274972438812256, 1.0738296508789062, 4.250608921051025, -3.039763927459717, -5.130986213684082, -1.7075481414794922], [1.4053288698196411, 1.798654556274414, -2.404008388519287, 1.3063316345214844, 0.7581404447555542, -3.6107189655303955, -3.2956180572509766, -3.219364881515503], [-5.208709239959717, -3.982550859451294, -1.9817956686019897, -0.3319254219532013, -1.0391818284988403, 4.086795806884766, 2.982109785079956, -1.7859290838241577], [-4.26708984375, -3.3110368251800537, -1.3512241840362549, 0.013268422335386276, -0.4985629618167877, 2.494373083114624, 2.609100580215454, -1.4975132942199707], [-4.226103782653809, -3.296431064605713, 1.5976237058639526, -0.9227291941642761, -0.7430737614631653, 0.9670823812484741, 1.611723780632019, 0.9605447053909302]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 58 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 33: Astra

Pass 26 continues the same fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.731222629547119, 3.1696996688842773, -4.322482109069824, -0.5695963501930237, 0.6239269971847534, -4.88062047958374, -5.598996162414551, -5.244510173797607], [3.9119105339050293, 2.4287235736846924, -3.0894980430603027, -0.7999946475028992, 0.550735592842102, -4.010688304901123, -4.935963153839111, -3.9057905673980713], [-3.5015666484832764, -2.8276829719543457, 2.653186321258545, -1.1361277103424072, -0.450787216424942, -0.5598212480545044, 0.18903835117816925, 1.740730881690979], [2.5226924419403076, 0.3103243112564087, -3.8859267234802246, 0.8087378740310669, 3.023366928100586, -3.134537935256958, -5.62339448928833, -5.539841175079346], [0.39795130491256714, 1.4328194856643677, -2.7688331604003906, 3.074000358581543, 1.5789108276367188, -4.767414093017578, -4.840572834014893, -4.1960039138793945], [-2.771430015563965, -2.4065184593200684, -1.333054780960083, 0.1970914751291275, 0.5976362824440002, 2.2982661724090576, 0.6413918733596802, -1.8310447931289673], [-1.950336217880249, -1.7642416954040527, -2.2095682621002197, 1.975572943687439, 1.8849174976348877, -0.57999187707901, -0.8157802820205688, -3.4414725303649902], [-2.7435951232910156, -2.6117324829101562, 2.2893824577331543, 0.3200318515300751, 1.3650188446044922, -2.2395174503326416, -1.9368963241577148, 0.2966793477535248], [4.170031547546387, 2.616727828979492, -4.324042320251465, 0.43439915776252747, 1.8283394575119019, -5.650662899017334, -6.398614883422852, -5.8177008628845215], [4.784412384033203, 3.0437374114990234, -4.596065998077393, -0.14556282758712769, 1.5195295810699463, -5.7726216316223145, -6.700229167938232, -5.8981709480285645], [-1.6233817338943481, -1.9681286811828613, 0.14746718108654022, 1.154150128364563, 1.2846620082855225, -0.857589066028595, -0.8296115398406982, -0.9106143712997437], [-2.5015621185302734, -4.0793304443359375, 1.2855273485183716, 2.770972490310669, 5.008601665496826, -4.678314208984375, -6.414283275604248, -2.9118492603302], [0.6954593062400818, 1.110406517982483, -2.5185558795928955, 2.8016858100891113, 1.9926245212554932, -4.68737268447876, -4.657808780670166, -4.169154644012451], [-3.025581121444702, -3.2958126068115234, 1.8882662057876587, 1.7708516120910645, 2.9059641361236572, -3.108520984649658, -3.349156379699707, -0.9947947263717651], [-2.0162603855133057, -2.221071720123291, -1.1682542562484741, 1.8343597650527954, 1.7225366830825806, -0.6786350011825562, -0.7935302257537842, -2.4002022743225098], [-2.0340003967285156, -2.203550338745117, 0.5382174849510193, 1.227610468864441, 1.31187105178833, -1.0815149545669556, -0.8379549980163574, -0.683474063873291]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 57 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 34: Astra

Pass 27 evaluates the next fixed variants.
```execute
{"networks":["source"],"inputs":"/work/probes/block14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.774862289428711, 2.1454379558563232, -3.2445530891418457, 0.6500309705734253, 0.9774904251098633, -4.081509113311768, -4.319235801696777, -4.208323955535889], [1.7782678604125977, 1.3204374313354492, -2.343059778213501, 1.4394701719284058, 1.680069923400879, -4.072403430938721, -4.51298189163208, -3.807055950164795], [-4.644166469573975, -3.37638521194458, 3.249131917953491, -2.080214262008667, -1.7179582118988037, 0.08447815477848053, 1.3067879676818848, 2.6878015995025635], [-3.239593744277954, -2.619248867034912, -1.39303719997406, -0.24090361595153809, -0.6214504837989807, 2.883983612060547, 1.7995117902755737, -1.2226338386535645], [-2.6927733421325684, -0.683155357837677, -1.3337440490722656, 4.663206100463867, 2.7082316875457764, -4.881527423858643, -5.087075233459473, -3.5643515586853027], [-5.0283403396606445, -4.094208717346191, -1.4358340501785278, -0.24460895359516144, -1.3713616132736206, 3.4238812923431396, 3.2634990215301514, -0.9760227203369141], [-3.0915024280548096, -2.297419786453247, -1.2771512269973755, 2.1018381118774414, 1.5529258251190186, -0.5673967003822327, -0.36106982827186584, -2.5785655975341797], [-4.48715877532959, -3.3782997131347656, 3.5747666358947754, -1.3431446552276611, -0.7006866335868835, -1.0909948348999023, 0.31225836277008057, 2.313140392303467], [5.244041919708252, 3.808466672897339, -4.301174640655518, -1.4548614025115967, 0.26223281025886536, -5.58758544921875, -6.0814056396484375, -5.22996711730957], [4.706528663635254, 3.090967893600464, -3.5497734546661377, -1.6310063600540161, 0.5753384828567505, -5.068706035614014, -5.987506866455078, -4.435001850128174], [-3.8781139850616455, -3.2096481323242188, -0.1838589906692505, -0.1427169144153595, -0.41759562492370605, 1.9416149854660034, 2.170931339263916, -0.5116758346557617], [-0.05074802041053772, -2.7228991985321045, -0.1446319967508316, 1.0122673511505127, 4.238401412963867, -3.610454559326172, -7.091521739959717, -3.2222750186920166], [-0.2615129053592682, 0.4355732798576355, -2.3974549770355225, 2.3588318824768066, 1.9019582271575928, -2.7431204319000244, -2.9736506938934326, -3.7474443912506104], [-3.1546237468719482, -2.6211817264556885, -2.3364946842193604, 0.5725701451301575, 0.1316843330860138, 2.540055751800537, 1.838686227798462, -2.3210864067077637], [-4.0410637855529785, -3.435457229614258, -1.7413262128829956, 0.7911698222160339, 0.2886359989643097, 1.9418929815292358, 2.065540075302124, -2.1858980655670166], [-3.110290288925171, -2.678459644317627, 1.0862095355987549, 0.354810506105423, 0.5340908765792847, -0.19992780685424805, 0.36694303154945374, 0.02270473539829254]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 56 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 35: Astra

Pass 28 completes this additional group of fixed variants.
```execute
{"networks":["source"],"inputs":"/work/probes/block15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9715497493743896, 3.3673834800720215, -4.5176544189453125, -0.08811129629611969, 0.7194629907608032, -5.010928630828857, -5.089530944824219, -5.550957202911377], [3.8674230575561523, 3.0634419918060303, -4.098026275634766, 0.1585076004266739, 1.007940411567688, -5.063714504241943, -5.456599235534668, -5.234617233276367], [-2.6128180027008057, -2.3596420288085938, 1.395211935043335, 0.32899603247642517, 0.3529966175556183, -0.8786390423774719, 0.10418783873319626, 0.39188793301582336], [2.711634874343872, 0.12244463711977005, -4.19016695022583, 1.7081761360168457, 3.8586840629577637, -4.199365615844727, -6.92252779006958, -6.509401798248291], [1.7672436237335205, 2.553628921508789, -3.6775710582733154, 2.680227279663086, 1.1025354862213135, -5.953696250915527, -5.476802825927734, -4.953429222106934], [-2.9056694507598877, -2.6180737018585205, -2.151501178741455, 1.133408546447754, 1.3471843004226685, 1.4604142904281616, 0.8573346138000488, -2.9433538913726807], [-1.9970885515213013, -1.6407575607299805, -1.952516794204712, 2.319549798965454, 1.966541051864624, -1.1640034914016724, -1.1974836587905884, -3.3408267498016357], [-1.3800508975982666, -1.4882861375808716, 0.3422513008117676, 1.3987425565719604, 1.724655032157898, -1.9378035068511963, -1.792260766029358, -1.2204102277755737], [3.6555838584899902, 1.9034372568130493, -3.978886365890503, 1.3299213647842407, 2.689587116241455, -6.0669941902160645, -7.3229660987854, -6.0970988273620605], [3.2963788509368896, 1.4741429090499878, -3.260305881500244, 1.3595001697540283, 2.734013319015503, -5.883831977844238, -7.268928527832031, -5.478480815887451], [-2.60684871673584, -2.5778000354766846, -1.3527837991714478, 0.33749091625213623, -0.09116807579994202, 2.0866942405700684, 1.5213429927825928, -1.3110843896865845], [-1.5733674764633179, -3.843186378479004, 0.05636637657880783, 3.7312257289886475, 5.744058132171631, -5.622109413146973, -8.049690246582031, -4.460445880889893], [1.1417313814163208, 1.1215033531188965, -3.435328722000122, 3.398592948913574, 2.5223615169525146, -5.358193397521973, -5.788335800170898, -5.3997321128845215], [-2.167393445968628, -2.696697473526001, 0.9963931441307068, 2.224433660507202, 3.0680453777313232, -3.228104591369629, -3.8598759174346924, -1.6901870965957642], [-2.2843403816223145, -2.5512304306030273, -2.1883580684661865, 1.2307053804397583, 0.8512804508209229, 1.2292180061340332, 0.8622839450836182, -2.6152381896972656], [-2.0195319652557373, -2.245002031326294, -0.19284681975841522, 1.5726524591445923, 1.5391281843185425, -0.6958984136581421, -0.8855992555618286, -1.4446351528167725]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 55 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 36: Astra

I’ll finish the remaining prebuilt render variants. No probe parameters or hypotheses have been changed.
```execute
{"networks":["source"],"inputs":"/work/probes/block16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6239641904830933, 1.536811113357544, -1.2000480890274048, -0.680223822593689, 0.14998716115951538, -2.471365451812744, -2.5399696826934814, -1.7951831817626953], [-0.4712756276130676, -0.2901005148887634, 0.6237152814865112, -0.10165774822235107, 0.7709386944770813, -2.1124606132507324, -2.074963092803955, -0.47792020440101624], [-5.951676368713379, -3.926605701446533, 4.63746452331543, -4.070367336273193, -3.2543394565582275, -0.14555801451206207, 1.587529182434082, 4.355551242828369], [-2.82450795173645, -2.1676108837127686, -0.015002533793449402, -0.561517059803009, -0.8703086972236633, 2.0031163692474365, 1.0785783529281616, 0.12019498646259308], [-3.7562551498413086, -2.3324697017669678, 0.1878533661365509, 3.8919272422790527, 2.722548484802246, -3.6484153270721436, -3.671793222427368, -2.256544351577759], [-4.897449016571045, -3.8868634700775146, -0.37728214263916016, -0.7676135301589966, -1.7214676141738892, 2.8942372798919678, 3.222594738006592, 0.019495287910103798], [-3.9874472618103027, -3.0190324783325195, -0.5451509356498718, 0.6307174563407898, 0.16059763729572296, 1.235650658607483, 1.663845181465149, -1.2167484760284424], [-5.082123756408691, -3.4676105976104736, 4.2281365394592285, -1.9550169706344604, -1.1236703395843506, -1.2889372110366821, 0.014326266944408417, 2.8559792041778564], [1.5902081727981567, 0.5933254361152649, -2.084704875946045, 1.523945927619934, 2.38875150680542, -4.104403495788574, -5.084484100341797, -4.009852886199951], [2.9938173294067383, 1.1695433855056763, -3.0982697010040283, 0.9763074517250061, 2.420259952545166, -4.686936855316162, -6.238004684448242, -4.918769359588623], [-5.046626567840576, -3.6503822803497314, 0.5091943740844727, -1.473440170288086, -1.5924628973007202, 3.043515920639038, 2.0941715240478516, 0.3778783679008484], [-2.619157075881958, -4.395215034484863, 0.773583710193634, 1.5570601224899292, 4.469806671142578, -2.4070937633514404, -5.7161030769348145, -2.897566556930542], [3.2728431224823, 3.5267910957336426, -5.8150458335876465, 2.3778204917907715, 1.50569748878479, -6.506317615509033, -6.319420337677002, -7.181631565093994], [-4.392324924468994, -2.9732160568237305, -1.667960286140442, -0.24451467394828796, -0.6724798679351807, 3.638739824295044, 1.6648967266082764, -1.6812652349472046], [-5.038061618804932, -3.9090044498443604, -2.3079869747161865, 0.4206283390522003, 0.0005719400942325592, 3.1909005641937256, 2.845305919647217, -2.643749237060547], [-4.020163059234619, -3.0693013668060303, 2.4509832859039307, -0.7086464166641235, -0.23698699474334717, -0.1868489384651184, 0.3520537316799164, 1.310912013053894]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 54 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 37: Astra

Pass 30 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.666879653930664, 3.205754041671753, -4.788532733917236, -0.08222627639770508, 1.29433274269104, -5.652393341064453, -6.2020583152771, -5.982246398925781], [5.379195213317871, 3.8850345611572266, -5.113905906677246, -0.6414344310760498, 0.8372812271118164, -6.084264755249023, -6.654035568237305, -6.284038543701172], [-3.200291156768799, -2.742950439453125, 2.53621506690979, -0.42840781807899475, 0.35099026560783386, -1.4388104677200317, -0.3838961124420166, 1.0988340377807617], [2.0850417613983154, -0.47395938634872437, -3.873509645462036, 1.6507903337478638, 3.8698623180389404, -3.428687334060669, -6.304748058319092, -6.2075042724609375], [3.1521713733673096, 3.5281360149383545, -4.485004901885986, 1.7857412099838257, 0.5857012867927551, -6.408794403076172, -5.864806175231934, -5.546482086181641], [-4.46286678314209, -3.521653890609741, -1.7585245370864868, 0.04474995657801628, -0.4332461357116699, 3.331692695617676, 2.5759615898132324, -1.762046217918396], [-2.2220122814178467, -1.8379285335540771, -1.3901963233947754, 2.0303027629852295, 1.8358745574951172, -0.9332731366157532, -0.9575825929641724, -2.7800989151000977], [-3.089388132095337, -2.5448038578033447, 2.5475847721099854, -0.5912405252456665, 0.17780902981758118, -1.4184255599975586, -0.2379848062992096, 1.1731059551239014], [6.165531158447266, 3.7030622959136963, -4.957332611083984, -1.3868075609207153, 1.0492287874221802, -6.319838047027588, -7.654684543609619, -6.108449459075928], [5.462109565734863, 2.8321564197540283, -4.050158500671387, -1.6096364259719849, 1.2892910242080688, -5.515807151794434, -7.2691874504089355, -5.120373249053955], [-3.596487045288086, -3.098679780960083, -0.43209028244018555, -0.040739864110946655, -0.5709229707717896, 2.0279369354248047, 2.1382036209106445, -0.47981467843055725], [-0.9135565161705017, -2.503279447555542, 0.5907069444656372, 1.6595615148544312, 3.855177402496338, -3.956082582473755, -5.781018257141113, -2.4755160808563232], [2.3034541606903076, 2.3357460498809814, -3.490678310394287, 1.44461190700531, 1.1376338005065918, -4.483895301818848, -4.405401706695557, -4.620169162750244], [-3.0060012340545654, -3.0319392681121826, 1.950384259223938, 1.5139219760894775, 2.409494400024414, -2.804446220397949, -2.624781847000122, -0.6158899068832397], [-3.3934905529022217, -3.1316895484924316, -1.410752296447754, 1.1641308069229126, 0.8166453242301941, 1.2473716735839844, 1.2506736516952515, -2.122197151184082], [-2.869037389755249, -2.6496284008026123, 0.48358118534088135, 0.6616488099098206, 0.4977160394191742, 0.14919492602348328, 0.6367332935333252, -0.3279497027397156]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 53 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 38: Astra

Pass 31 evaluates the next unchanged block.
```execute
{"networks":["source"],"inputs":"/work/probes/block18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9531042575836182, 1.7957088947296143, -2.9885811805725098, 1.720725417137146, 1.3496369123458862, -4.462021350860596, -4.6090569496154785, -4.169867992401123], [2.7211692333221436, 2.179805040359497, -3.126551628112793, 1.2304168939590454, 1.284220576286316, -4.82488489151001, -5.180264949798584, -4.37392520904541], [-6.074900150299072, -4.156986236572266, 4.8483195304870605, -2.4105374813079834, -1.658341646194458, -1.0595028400421143, 0.5598455667495728, 3.4555351734161377], [-2.5012052059173584, -1.836988091468811, 0.13422317802906036, -0.5423527359962463, -0.7083173990249634, 1.634155035018921, 0.8182029724121094, 0.1669912338256836], [-2.2025883197784424, 0.15456566214561462, -2.0372161865234375, 5.07032585144043, 2.480628252029419, -5.8089189529418945, -6.075188636779785, -4.162118911743164], [-4.668698787689209, -3.5987131595611572, 0.14717310667037964, -0.302090048789978, -1.229156732559204, 2.008512020111084, 2.6069369316101074, 0.19883447885513306], [-2.904539108276367, -1.9237569570541382, -0.36764729022979736, 2.4826745986938477, 1.9047683477401733, -1.8169870376586914, -1.6337710618972778, -2.099851131439209], [-5.300723552703857, -3.7704007625579834, 4.347088813781738, -1.2589824199676514, -0.4776853024959564, -1.7855511903762817, -0.5151352882385254, 2.4941370487213135], [3.222405433654785, 2.562403917312622, -2.847162961959839, -0.5670469403266907, 0.5496582388877869, -4.22724723815918, -4.440216064453125, -3.6947975158691406], [2.7165300846099854, 2.3017168045043945, -2.274416208267212, -0.625423014163971, 0.5932657122612, -3.965487241744995, -4.265876293182373, -3.154435157775879], [-5.940653324127197, -4.209743499755859, -0.33014827966690063, -1.397598147392273, -1.6799640655517578, 4.053372859954834, 2.7382140159606934, -0.49877282977104187], [-3.130481719970703, -5.044883728027344, 1.3434865474700928, 1.4069902896881104, 4.944635391235352, -3.018645763397217, -6.153857231140137, -2.861001491546631], [2.5863475799560547, 2.726496934890747, -3.6390514373779297, 0.7686010003089905, 0.45436468720436096, -4.239023685455322, -3.8543689250946045, -4.411195755004883], [-5.780577659606934, -4.011977195739746, -2.0850393772125244, -0.5567497611045837, -1.0994386672973633, 4.793990135192871, 2.4944753646850586, -2.1174654960632324], [-5.4127631187438965, -4.024553298950195, -1.3981503248214722, -0.38686105608940125, -0.958257794380188, 3.5254359245300293, 3.3049845695495605, -1.4339499473571777], [-5.048442840576172, -3.531829595565796, 1.4671708345413208, -1.2604783773422241, -1.0400081872940063, 1.8386822938919067, 1.7190330028533936, 0.7900177240371704]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 52 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 39: Astra

Pass 32 continues the prebuilt variants.
```execute
{"networks":["source"],"inputs":"/work/probes/block19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.429233551025391, 3.247532367706299, -4.272416591644287, -0.61005038022995, 0.40562209486961365, -4.532845973968506, -5.136141777038574, -5.118399143218994], [3.33856463432312, 2.52843976020813, -3.2861275672912598, -0.735599160194397, 0.18891187012195587, -3.2072510719299316, -3.8929479122161865, -3.9097788333892822], [-3.435973644256592, -2.8775274753570557, 1.9629608392715454, -0.8348883986473083, -0.7816155552864075, 0.16913896799087524, 1.1072765588760376, 1.4850221872329712], [1.9299441576004028, 0.34909358620643616, -3.2207584381103516, 0.2060164213180542, 2.082601547241211, -1.8509904146194458, -4.0994391441345215, -4.239563941955566], [-1.0655409097671509, 0.024503640830516815, -1.656402349472046, 3.5107412338256836, 2.1979517936706543, -4.172575950622559, -4.395685195922852, -3.45448637008667], [-4.736886024475098, -3.7208938598632812, -1.9238755702972412, -0.3464798033237457, -0.7140493392944336, 4.1475043296813965, 2.3649487495422363, -1.924784779548645], [-2.527820348739624, -2.276468276977539, -1.6606203317642212, 1.6699501276016235, 1.234967827796936, -0.006620824337005615, 0.11712953448295593, -2.6330814361572266], [-2.7151031494140625, -2.604320526123047, 2.0474562644958496, 0.656466543674469, 1.2167917490005493, -2.131758213043213, -1.3190251588821411, 0.26988285779953003], [4.738738536834717, 2.7617647647857666, -4.526201248168945, 0.2193620204925537, 1.9623908996582031, -6.177912712097168, -7.181153297424316, -6.104045867919922], [6.162200927734375, 3.516749620437622, -5.925990104675293, -0.07141833007335663, 2.1505606174468994, -7.116372585296631, -8.594989776611328, -7.589549541473389], [-3.1726155281066895, -2.839892625808716, -0.25000643730163574, 0.22706890106201172, -0.08360417187213898, 1.5850847959518433, 1.5780608654022217, -0.5620768070220947], [-2.034040927886963, -4.22945499420166, 0.8292068839073181, 3.533203601837158, 6.010123252868652, -5.900950908660889, -8.252791404724121, -4.021527290344238], [2.486644744873047, 2.1399896144866943, -4.32253885269165, 2.936192035675049, 2.408047914505005, -6.394680976867676, -6.580735206604004, -6.288593769073486], [-3.2777326107025146, -3.445521354675293, 1.8285973072052002, 1.846213459968567, 2.8261284828186035, -2.7714085578918457, -2.956166982650757, -1.0213801860809326], [-2.6427156925201416, -2.5976767539978027, -1.1432228088378906, 1.8935681581497192, 1.68314528465271, -0.24750789999961853, -0.40352168679237366, -2.400120258331299], [-2.4646193981170654, -2.519249677658081, 1.2007540464401245, 0.851617157459259, 0.946781575679779, -1.022489070892334, -0.5176494121551514, 0.004675637930631638]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 51 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 40: Astra

Pass 33 evaluates the next fixed block.
```execute
{"networks":["source"],"inputs":"/work/probes/block20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.573500633239746, 2.452112913131714, -4.078392505645752, 0.5196653604507446, 1.14411461353302, -4.520865440368652, -5.078763961791992, -5.038596153259277], [2.8767611980438232, 1.810850739479065, -3.2731523513793945, 1.0488920211791992, 1.5844107866287231, -4.3529887199401855, -5.151656627655029, -4.493997573852539], [-6.649343013763428, -4.3369903564453125, 5.2471842765808105, -4.977025508880615, -3.928675889968872, -0.1418064534664154, 1.9516109228134155, 5.08012580871582], [-1.9298890829086304, -1.5805178880691528, -0.49939125776290894, -0.331722229719162, -0.5584000945091248, 1.8273433446884155, 0.5969056487083435, -0.34936147928237915], [-3.412713050842285, -1.4070730209350586, -0.7612625956535339, 4.624911308288574, 2.675903558731079, -4.490175724029541, -4.625840187072754, -3.0805838108062744], [-4.786159038543701, -3.8384475708007812, -0.8649061918258667, -0.9130496382713318, -2.0288045406341553, 3.31571364402771, 3.3433837890625, -0.17490775883197784], [-4.791409015655518, -3.5766172409057617, -0.10666553676128387, -0.4003485441207886, -1.045395016670227, 2.111461877822876, 2.8552796840667725, -0.35122835636138916], [-5.635706901550293, -3.975172758102417, 4.687259674072266, -2.400068759918213, -1.4373857975006104, -1.211731195449829, 0.3942914605140686, 3.3225138187408447], [2.9518685340881348, 2.5228466987609863, -1.9547572135925293, -1.5115193128585815, 0.07090285420417786, -4.1734843254089355, -4.262858867645264, -2.7287702560424805], [1.7766773700714111, 1.2705918550491333, -0.4906136393547058, -1.7443445920944214, 0.8104350566864014, -4.181763172149658, -4.544464588165283, -1.7923007011413574], [-4.8666157722473145, -3.3186118602752686, 1.394486904144287, -1.5809308290481567, -1.6959228515625, 1.9832427501678467, 1.9372053146362305, 1.195629596710205], [-2.519200563430786, -3.546313524246216, 1.384214997291565, 0.3827047348022461, 2.796603202819824, -1.6855764389038086, -4.2185492515563965, -1.0920811891555786], [-0.637597918510437, 0.1636754274368286, -1.0370712280273438, 2.1040658950805664, 1.5179457664489746, -2.7527360916137695, -2.770259380340576, -2.3158304691314697], [-3.5593509674072266, -2.2061643600463867, -1.2185677289962769, 0.25619927048683167, -0.18351563811302185, 2.2644238471984863, 1.2015345096588135, -1.347039818763733], [-4.55726957321167, -3.3369171619415283, -0.8855579495429993, 0.1305149793624878, -0.39488670229911804, 2.211183547973633, 2.425316333770752, -1.2313872575759888], [-3.9572014808654785, -2.8710756301879883, 2.2840371131896973, -0.3360864818096161, -0.0317503921687603, -0.27885496616363525, 0.1549072265625, 1.0821950435638428]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 50 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 41: Astra

Pass 34 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.054959297180176, 3.0618021488189697, -4.996131896972656, -0.19410152733325958, 1.6996113061904907, -5.847861289978027, -6.946176052093506, -6.348514080047607], [5.160594940185547, 3.006009817123413, -5.102167129516602, -0.13735459744930267, 1.8391708135604858, -5.84921407699585, -7.227217197418213, -6.493027687072754], [-3.7437479496002197, -2.7975430488586426, 3.314168691635132, -1.6400058269500732, -0.8065396547317505, -1.2342802286148071, 0.09148979187011719, 2.2729597091674805], [2.5095322132110596, -0.3662658631801605, -3.4938061237335205, 1.3903307914733887, 3.7710213661193848, -3.822660446166992, -6.686732292175293, -5.796480655670166], [2.646146535873413, 3.155482769012451, -4.42246675491333, 2.6294140815734863, 1.1801449060440063, -6.802309513092041, -6.507956027984619, -5.7986602783203125], [-3.67466139793396, -2.9277560710906982, -1.6353925466537476, 0.1872541308403015, 0.0054330118000507355, 2.831815719604492, 1.8737916946411133, -1.8321027755737305], [-1.5167500972747803, -1.1908183097839355, -1.5612703561782837, 1.8631622791290283, 1.639684796333313, -1.1287201642990112, -1.1473112106323242, -2.7316513061523438], [-3.420151710510254, -2.7280266284942627, 2.996098041534424, -0.7674981355667114, 0.06795631349086761, -1.6662698984146118, -0.6047565937042236, 1.5102760791778564], [4.601050853729248, 2.9417760372161865, -4.292532444000244, 0.019184090197086334, 1.6916078329086304, -6.136353969573975, -6.770034313201904, -5.738001823425293], [6.159817695617676, 4.106264114379883, -5.8336710929870605, -0.47235676646232605, 1.4593775272369385, -7.127839088439941, -7.972966194152832, -7.261634349822998], [-3.774587392807007, -3.2548367977142334, -0.9537033438682556, 0.3343347907066345, -0.0749259665608406, 2.324333667755127, 1.9974064826965332, -1.1722009181976318], [-2.7712643146514893, -4.350255966186523, 1.4923087358474731, 3.283130407333374, 5.412325382232666, -5.361669063568115, -7.1352081298828125, -3.120875835418701], [-0.01963737979531288, 0.4028359353542328, -2.305626392364502, 3.6492056846618652, 2.7601757049560547, -5.04061222076416, -5.478853225708008, -4.513544082641602], [-3.2678325176239014, -3.3849852085113525, 1.8966342210769653, 2.007183074951172, 2.894463062286377, -3.0907397270202637, -3.1471338272094727, -1.012247085571289], [-2.8620574474334717, -2.7907192707061768, -1.756851077079773, 1.900595784187317, 1.713395357131958, 0.25353145599365234, -0.02131059765815735, -2.9197676181793213], [-2.678272008895874, -2.635258436203003, 0.8320804238319397, 1.1100800037384033, 0.9997187852859497, -0.7045083045959473, -0.2549455463886261, -0.3173433840274811]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 49 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 42: Astra

Pass 35 evaluates the next unchanged block.
```execute
{"networks":["source"],"inputs":"/work/probes/block22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.844468593597412, 2.479259729385376, -2.530205011367798, -0.7258635759353638, -0.2493867427110672, -3.2368664741516113, -3.2905170917510986, -3.054485559463501], [1.971999168395996, 1.8753900527954102, -1.6657832860946655, -0.34405359625816345, 0.0732431560754776, -2.850416898727417, -2.9859869480133057, -2.2309446334838867], [-5.701079368591309, -4.0832014083862305, 4.450398921966553, -2.874281167984009, -2.0832087993621826, -0.4617883265018463, 1.2627884149551392, 3.5396902561187744], [-2.985271692276001, -2.315877914428711, -0.3852308392524719, -0.29620641469955444, -0.6045151352882385, 2.1709842681884766, 1.2436882257461548, -0.33831730484962463], [-1.0106737613677979, 0.5565849542617798, -1.5101033449172974, 3.2758514881134033, 1.6822301149368286, -4.286312103271484, -4.437447547912598, -3.11671781539917], [-4.8439555168151855, -3.9628489017486572, 0.21316500008106232, -0.708175539970398, -1.5802950859069824, 2.3474318981170654, 3.0418550968170166, 0.39116376638412476], [-3.514538288116455, -2.6443192958831787, -1.0698477029800415, 2.2150425910949707, 1.6260998249053955, -0.631288468837738, -0.3273622393608093, -2.519890785217285], [-4.71019983291626, -3.3989832401275635, 3.9883034229278564, -1.4210089445114136, -0.5168238878250122, -1.6190108060836792, -0.3152676820755005, 2.3327383995056152], [3.773869276046753, 3.7687225341796875, -3.660475730895996, -1.304255485534668, -0.6619980931282043, -4.602699279785156, -4.129965782165527, -4.339194297790527], [2.97987699508667, 3.0886213779449463, -2.567375898361206, -1.0769933462142944, -0.3723067343235016, -4.320740222930908, -3.8753929138183594, -3.310570240020752], [-3.632983684539795, -2.7202811241149902, 0.6988589763641357, 0.005830362439155579, -0.15557055175304413, 0.9220636487007141, 1.2216399908065796, 0.07865159213542938], [-3.173079013824463, -4.677646636962891, 2.139387607574463, 1.7360129356384277, 4.658214569091797, -4.034477233886719, -6.174781799316406, -1.9684886932373047], [2.4766149520874023, 2.907672166824341, -4.083261013031006, 1.6845697164535522, 0.8583056926727295, -5.080039978027344, -4.776636600494385, -5.064474105834961], [-2.9565536975860596, -2.2054598331451416, -1.262024164199829, 0.3435904085636139, -0.029587890952825546, 2.0292770862579346, 1.4032092094421387, -1.3095356225967407], [-3.0299932956695557, -2.3147881031036377, -0.7648966908454895, 1.1206015348434448, 0.7388869524002075, 0.40559500455856323, 0.6494266986846924, -1.5500354766845703], [-2.91027569770813, -2.2602126598358154, 1.0160046815872192, 0.7505896091461182, 0.9155766367912292, -0.6905834674835205, -0.38606733083724976, -0.20190869271755219]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 43: Astra

Pass 36 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9731862545013428, 2.4490315914154053, -4.085357189178467, 0.44143879413604736, 1.7767301797866821, -5.281957149505615, -6.1943840980529785, -5.47634744644165], [4.931972980499268, 2.9362502098083496, -4.816290378570557, 0.15971693396568298, 1.644195556640625, -5.917850971221924, -7.020364284515381, -6.134011268615723], [-4.489299297332764, -3.3430581092834473, 3.6424145698547363, -2.2458481788635254, -1.4635645151138306, -0.703632652759552, 1.0176852941513062, 2.820539712905884], [0.6280709505081177, -0.968066930770874, -2.7867021560668945, 1.323222279548645, 2.932933807373047, -1.6001640558242798, -4.001166343688965, -4.519016265869141], [2.891291618347168, 3.3218467235565186, -3.95475172996521, 1.878407597541809, 0.739861249923706, -6.468776702880859, -6.006389617919922, -5.207149505615234], [-4.549004077911377, -3.5398013591766357, -1.3287553787231445, -0.3510703444480896, -0.8857361674308777, 3.3587207794189453, 2.6395084857940674, -1.2501811981201172], [-1.8598889112472534, -1.2591575384140015, -1.5058475732803345, 1.313088059425354, 1.0096452236175537, -0.43129846453666687, -0.30284222960472107, -2.4063265323638916], [-4.42807149887085, -3.2638680934906006, 3.8682639598846436, -1.7725083827972412, -0.6163846254348755, -1.4902379512786865, -0.06401199102401733, 2.3591575622558594], [5.969511985778809, 3.435295581817627, -4.6584601402282715, -1.4912296533584595, 1.0957002639770508, -6.002898216247559, -7.731508731842041, -5.840050220489502], [5.7918381690979, 2.947051763534546, -4.309063911437988, -1.9142667055130005, 1.1431533098220825, -5.41452693939209, -7.753227233886719, -5.394189834594727], [-4.189981460571289, -3.2810566425323486, -0.664817750453949, -0.2517367899417877, -0.6710829138755798, 2.766659736633301, 2.060335636138916, -0.7788835763931274], [-1.6307616233825684, -3.239074468612671, 1.0776978731155396, 1.8561985492706299, 4.257428169250488, -4.15678071975708, -6.417816638946533, -2.4710581302642822], [0.6265745162963867, 0.9290200471878052, -2.611711263656616, 2.767275810241699, 2.12054443359375, -4.309418201446533, -4.657528877258301, -4.376317501068115], [-3.6441965103149414, -3.678690195083618, 2.3767685890197754, 1.572270154953003, 2.8468880653381348, -3.067544460296631, -3.497253656387329, -0.7215738296508789], [-4.033326148986816, -3.4298861026763916, -1.3754857778549194, 0.6460704207420349, 0.13655009865760803, 2.2782516479492188, 2.0464632511138916, -1.684859275817871], [-3.40165638923645, -2.9526960849761963, 0.20667745172977448, 0.6621938347816467, 0.8032667636871338, 0.7922124862670898, 0.30290278792381287, -0.8479503393173218]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 44: Astra

Pass 37 evaluates the next unchanged block.
```execute
{"networks":["source"],"inputs":"/work/probes/block24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.18290638923645, 1.6112343072891235, -3.262082576751709, 1.1519638299942017, 1.3285690546035767, -3.6282927989959717, -3.953911304473877, -4.240149974822998], [1.8688971996307373, 1.1724835634231567, -2.653677225112915, 1.405143141746521, 1.8128857612609863, -3.7327163219451904, -4.496243953704834, -4.0195159912109375], [-6.842970371246338, -4.515499114990234, 5.529729843139648, -4.394796371459961, -3.3074398040771484, -0.5583083629608154, 1.4157257080078125, 4.8236823081970215], [-2.430314064025879, -1.8505727052688599, -0.08797147125005722, -0.4595176875591278, -0.6310564279556274, 1.8441541194915771, 0.7099945545196533, -0.030465200543403625], [-1.734159231185913, -0.0030256882309913635, -1.1716774702072144, 3.514796733856201, 1.8635677099227905, -4.149726390838623, -4.182103157043457, -2.8594491481781006], [-4.80435848236084, -3.748055934906006, 0.1597793698310852, -1.0269323587417603, -1.88260817527771, 2.567108154296875, 3.1433961391448975, 0.5322792530059814], [-3.8599374294281006, -2.8206183910369873, -0.09475558996200562, 0.903328001499176, 0.4967717230319977, 0.4266550540924072, 0.9744511842727661, -1.099061369895935], [-6.295726776123047, -4.0963239669799805, 5.344582557678223, -3.187000036239624, -2.1616315841674805, -1.3875823020935059, 0.3486676812171936, 4.002147197723389], [4.9031267166137695, 4.093835830688477, -5.300210475921631, -0.6103105545043945, 0.43899932503700256, -5.6691179275512695, -5.7361626625061035, -6.351295471191406], [3.9704043865203857, 2.8131158351898193, -4.048712730407715, 0.09904402494430542, 1.1314641237258911, -5.006516456604004, -5.574564456939697, -5.184850692749023], [-5.165225028991699, -3.9133386611938477, 0.10450324416160583, -1.1644337177276611, -1.4033397436141968, 3.12754487991333, 2.622568368911743, -0.03434174507856369], [-3.3492040634155273, -5.275303840637207, 1.3940482139587402, 1.621728539466858, 5.033998489379883, -2.9715521335601807, -6.123901844024658, -2.9236786365509033], [2.773407220840454, 2.68571138381958, -4.007442474365234, 1.5428529977798462, 1.166649580001831, -5.2031660079956055, -5.001008033752441, -5.151602745056152], [-4.660445690155029, -3.5579349994659424, -2.225281238555908, -0.11060510575771332, -0.7065749168395996, 3.985508918762207, 2.3643665313720703, -2.0663602352142334], [-4.668154239654541, -3.75683856010437, -2.1255242824554443, 0.3846273422241211, -0.12775209546089172, 2.9042019844055176, 2.7479968070983887, -2.3626091480255127], [-4.1358747482299805, -3.146244764328003, 1.3806350231170654, -0.6110357642173767, -0.3627041280269623, 0.9365959167480469, 1.1962084770202637, 0.5307983756065369]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 45: Astra

Pass 38 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.050681114196777, 3.2789459228515625, -3.7024636268615723, -0.8243226408958435, -0.06959007680416107, -4.358747482299805, -4.379624843597412, -4.416343688964844], [3.261059045791626, 2.7995429039001465, -2.8808646202087402, -0.9455224275588989, -0.2938311696052551, -3.521898031234741, -3.564504623413086, -3.4361467361450195], [-2.7241408824920654, -2.3557586669921875, 2.3128340244293213, -0.5978579521179199, 0.03671954199671745, -1.2739473581314087, -0.1114380955696106, 1.2457551956176758], [1.029732346534729, -0.4809677004814148, -3.1312849521636963, 1.2417247295379639, 3.0383927822113037, -2.3327765464782715, -4.2671122550964355, -4.932107925415039], [0.1182621568441391, 0.9910560250282288, -1.857598900794983, 2.454998254776001, 1.3308192491531372, -3.9568557739257812, -3.8976285457611084, -3.1192023754119873], [-3.426168203353882, -2.9876999855041504, -1.5685620307922363, 0.4828682243824005, 0.30389082431793213, 2.241330146789551, 1.8828847408294678, -1.8686777353286743], [-1.117424726486206, -0.8945893049240112, -1.85357666015625, 2.147902727127075, 1.9543983936309814, -1.738811731338501, -1.8802087306976318, -3.2385401725769043], [-2.0793728828430176, -2.1123437881469727, 1.9088752269744873, 0.414302259683609, 1.3580533266067505, -2.427128553390503, -1.7953670024871826, 0.06432665139436722], [4.6128153800964355, 3.5417680740356445, -4.5677266120910645, -0.20838209986686707, 0.9607640504837036, -5.876837730407715, -6.011163711547852, -5.743728160858154], [4.982663154602051, 3.065093994140625, -4.968627452850342, 0.15024608373641968, 1.8437553644180298, -6.142299652099609, -7.258752346038818, -6.506223678588867], [-2.379664659500122, -2.5085465908050537, -0.16820260882377625, 0.8142586350440979, 0.41564589738845825, 0.5211173892021179, 0.7710394859313965, -0.6617180109024048], [-1.773707628250122, -3.8174307346343994, 0.6299262046813965, 3.2531464099884033, 5.556615829467773, -5.489588260650635, -7.491210460662842, -3.819441080093384], [1.8390742540359497, 1.8827006816864014, -3.959090232849121, 2.877589702606201, 2.100553274154663, -5.570908546447754, -5.595086097717285, -5.613045692443848], [-2.5791049003601074, -2.8310067653656006, 0.8268358111381531, 2.421957015991211, 3.069493293762207, -2.861544132232666, -3.148498296737671, -1.8069241046905518], [-1.9390486478805542, -2.2656404972076416, -1.216511845588684, 1.4842015504837036, 0.9586715698242188, -0.07688924670219421, 0.10944673418998718, -1.9421108961105347], [-2.238312005996704, -2.4355216026306152, 0.4904842972755432, 1.713998556137085, 1.5377252101898193, -1.3857413530349731, -1.1112006902694702, -0.9192935228347778]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 46: Astra

Pass 39 evaluates the next unchanged block.
```execute
{"networks":["source"],"inputs":"/work/probes/block26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.10469913482666, 1.7803215980529785, -3.072411298751831, 1.4189493656158447, 1.313846230506897, -4.194654941558838, -4.36098575592041, -4.224997043609619], [3.0658347606658936, 2.1639087200164795, -3.501192808151245, 0.9109798669815063, 1.3214459419250488, -4.633751392364502, -5.164797782897949, -4.693589687347412], [-5.246982574462891, -3.66918683052063, 4.093792915344238, -2.1948094367980957, -1.5125688314437866, -0.6680381894111633, 0.7325278520584106, 3.006598949432373], [-3.2786026000976562, -2.5332415103912354, -1.0430201292037964, -0.310924768447876, -0.6458407044410706, 2.8083395957946777, 1.5261415243148804, -0.9352664947509766], [-1.832828164100647, 0.058771297335624695, -1.0539002418518066, 3.748321771621704, 1.8040152788162231, -4.634975910186768, -4.684582710266113, -2.848874807357788], [-4.931595325469971, -3.949201822280884, -0.5038548707962036, -0.6484369039535522, -1.6971489191055298, 2.8830454349517822, 3.237633466720581, -0.09858269989490509], [-3.0373616218566895, -2.2208433151245117, -0.29350343346595764, 2.228219509124756, 1.6663777828216553, -1.329786777496338, -1.036268949508667, -1.8544940948486328], [-3.880795955657959, -2.981374740600586, 3.112842082977295, 0.22220692038536072, 0.8216596841812134, -2.4930896759033203, -1.7069470882415771, 0.969601035118103], [3.9258530139923096, 3.1509015560150146, -2.973546028137207, -1.9710947275161743, -0.19645974040031433, -4.387928485870361, -4.773229122161865, -3.665386438369751], [2.790680170059204, 2.1245574951171875, -1.7567983865737915, -2.144108533859253, 0.1344100385904312, -3.591337203979492, -4.401394844055176, -2.500399112701416], [-6.788740634918213, -5.01955509185791, -0.8123770952224731, -1.6297765970230103, -2.395479679107666, 4.770981788635254, 3.9305381774902344, -0.5347344875335693], [-2.233933448791504, -3.5197277069091797, 0.6719454526901245, 0.2666515111923218, 3.094698667526245, -1.1590638160705566, -4.548608779907227, -1.9236735105514526], [0.17540070414543152, 0.9753483533859253, -2.507342576980591, 1.5320032835006714, 1.0954886674880981, -2.1921186447143555, -2.2801578044891357, -3.33939790725708], [-5.771644115447998, -4.2862958908081055, -2.34342098236084, -0.3619411289691925, -1.1533324718475342, 4.576775550842285, 3.2590208053588867, -2.1307504177093506], [-5.989295482635498, -4.4876203536987305, -2.4628942012786865, -0.09627895057201385, -0.8509787917137146, 3.967257022857666, 3.7481141090393066, -2.473238706588745], [-4.908416748046875, -3.5933544635772705, 0.9420413374900818, -1.3438879251480103, -1.4196401834487915, 2.1876590251922607, 2.497243881225586, 0.6997090578079224]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 47: Astra

Pass 40 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.338352203369141, 3.1042168140411377, -4.382009029388428, 0.030228976160287857, 1.0784361362457275, -5.426729679107666, -5.877665996551514, -5.485979080200195], [4.419521331787109, 2.300177812576294, -4.444152355194092, 0.6632248759269714, 2.31740140914917, -5.783517360687256, -7.3942952156066895, -6.210084438323975], [-4.017546653747559, -3.1992294788360596, 3.4137144088745117, -0.6854314804077148, 0.02625197544693947, -1.839301586151123, -0.7221848964691162, 1.785722017288208], [2.8272531032562256, -0.2920306921005249, -3.3816964626312256, 1.331053614616394, 3.8400535583496094, -4.149724006652832, -7.216687202453613, -5.690909385681152], [-0.4431820511817932, 0.9909810423851013, -1.8847970962524414, 3.7198987007141113, 1.8199020624160767, -5.630418300628662, -5.629220485687256, -3.780712842941284], [-2.907257080078125, -2.2529666423797607, -0.8821296095848083, 0.1926337480545044, 0.24091511964797974, 2.0106143951416016, 1.0844496488571167, -1.2364096641540527], [-1.8184555768966675, -1.3323036432266235, -1.5755870342254639, 2.8721134662628174, 2.4701085090637207, -2.3861584663391113, -2.518893241882324, -3.4342963695526123], [-3.017298936843872, -2.8427393436431885, 2.3016538619995117, 1.4535249471664429, 2.157541513442993, -3.429980516433716, -2.9013288021087646, -0.34665876626968384], [4.875215530395508, 3.7930920124053955, -4.597630500793457, -0.8760265111923218, 0.7677909731864929, -5.957475662231445, -6.245513439178467, -5.760526657104492], [4.826535701751709, 3.826362371444702, -4.330818176269531, -1.220890760421753, 0.46317920088768005, -5.675497531890869, -6.033276081085205, -5.368956089019775], [-4.89645528793335, -3.8117077350616455, 0.044768936932086945, -1.0962169170379639, -1.4304288625717163, 2.977652072906494, 2.6319339275360107, 0.003050073981285095], [-3.313555955886841, -4.791343688964844, 2.3564515113830566, 1.311585545539856, 4.325867652893066, -3.785249710083008, -5.550011157989502, -1.6847612857818604], [0.1006406843662262, 0.5395187139511108, -1.8944233655929565, 2.5485453605651855, 1.9137872457504272, -3.646906852722168, -3.800891399383545, -3.414083242416382], [-3.967860460281372, -3.7499983310699463, 2.0835201740264893, 0.18663212656974792, 1.5397169589996338, -0.9969672560691833, -1.2948002815246582, -0.12368816137313843], [-4.754166603088379, -3.9288365840911865, -2.115276575088501, 0.2994779050350189, -0.2275266945362091, 3.2849509716033936, 2.8411381244659424, -2.2165610790252686], [-3.9067111015319824, -3.1392884254455566, 1.2138336896896362, -0.39826682209968567, -0.30901414155960083, 0.8670676946640015, 1.3141752481460571, 0.4794076383113861]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 48: Astra

Pass 41 evaluates the next unchanged block.
```execute
{"networks":["source"],"inputs":"/work/probes/block28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.513308048248291, 1.6243948936462402, -1.0930933952331543, -0.7682229280471802, 0.0699121356010437, -2.5964853763580322, -2.6410038471221924, -1.6957467794418335], [0.5872475504875183, 0.9154075384140015, -0.21411289274692535, -0.564056932926178, 0.38662898540496826, -2.3885600566864014, -2.459275007247925, -1.073136329650879], [-6.132439136505127, -4.202798843383789, 4.684169292449951, -3.1809256076812744, -2.5108604431152344, -0.37432074546813965, 1.37391197681427, 3.892597198486328], [-2.830813407897949, -2.0147485733032227, 0.2319340854883194, -0.6561118364334106, -0.9136713147163391, 1.8229690790176392, 0.8771804571151733, 0.30298155546188354], [-1.005114197731018, 0.07551728934049606, -1.5350611209869385, 2.895336627960205, 1.9954497814178467, -3.4355740547180176, -3.615229845046997, -3.117356538772583], [-4.706162452697754, -3.7748830318450928, -0.49705445766448975, -0.43296095728874207, -1.3709744215011597, 2.681110143661499, 2.9891419410705566, -0.2349538505077362], [-4.287504196166992, -3.205120325088501, -0.8479917049407959, 1.1264750957489014, 0.5471004247665405, 1.0453474521636963, 1.3760327100753784, -1.725439429283142], [-4.8749189376831055, -3.4858076572418213, 3.9589130878448486, -1.0817461013793945, -0.39200255274772644, -1.6678483486175537, -0.4387036859989166, 2.249537706375122], [3.9677183628082275, 2.8207967281341553, -3.740432024002075, -0.3564719259738922, 0.6487193703651428, -4.619665145874023, -4.974955081939697, -4.586598873138428], [4.446913719177246, 3.4888453483581543, -4.248323917388916, -0.8023386001586914, 0.3577420115470886, -4.9830427169799805, -5.320466041564941, -5.13018274307251], [-5.810218334197998, -4.203357696533203, 0.7792840003967285, -1.6086900234222412, -1.6856938600540161, 3.002634048461914, 2.8459460735321045, 0.5018311738967896], [-3.7761268615722656, -4.900642395019531, 1.4689687490463257, 0.6802645921707153, 3.6496944427490234, -1.3995695114135742, -4.221142768859863, -1.9235326051712036], [3.508744955062866, 3.513211488723755, -4.064263343811035, 0.3738408088684082, 0.128415048122406, -5.143523693084717, -4.668306350708008, -4.914330005645752], [-4.902902126312256, -3.585904359817505, -1.9584704637527466, -0.2620162069797516, -0.8451418280601501, 3.9309592247009277, 2.5130574703216553, -1.8724017143249512], [-4.798009395599365, -3.6945102214813232, -1.4508295059204102, 0.23347026109695435, -0.13973990082740784, 2.586402416229248, 2.593015193939209, -1.9206883907318115], [-4.517813205718994, -3.273773193359375, 1.5455584526062012, -0.9102279543876648, -0.45394203066825867, 1.1245802640914917, 1.255971908569336, 0.5733171701431274]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 49: Astra

Pass 42 continues the fixed suite.
```execute
{"networks":["source"],"inputs":"/work/probes/block29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.532922267913818, 3.104229688644409, -4.92488956451416, 0.32029619812965393, 1.5066709518432617, -5.7090535163879395, -6.428560733795166, -6.223416805267334], [4.697377681732178, 2.693223237991333, -4.9068217277526855, 0.5083443522453308, 2.155205011367798, -5.915027618408203, -7.323070526123047, -6.560342311859131], [-3.4598875045776367, -2.867633104324341, 2.546725034713745, -0.19663338363170624, 0.302331805229187, -1.2736457586288452, -0.4741820991039276, 1.1565296649932861], [1.8680312633514404, -0.5939590930938721, -3.0593485832214355, 1.4367445707321167, 3.4668142795562744, -3.110651731491089, -5.860601902008057, -5.1644287109375], [4.345728397369385, 4.544060707092285, -5.979963302612305, 2.336409568786621, 0.9410684108734131, -8.234029769897461, -7.957379341125488, -7.446662902832031], [-3.037290334701538, -2.3486521244049072, -0.9937009215354919, 0.11557415127754211, 0.1299470216035843, 2.3385698795318604, 1.0480916500091553, -1.2857717275619507], [-2.0637736320495605, -1.5807321071624756, -1.8157585859298706, 2.7060506343841553, 2.3441195487976074, -1.7965720891952515, -1.9368276596069336, -3.4966928958892822], [-3.034964084625244, -2.793522596359253, 2.1722452640533447, 1.433428406715393, 2.1081364154815674, -3.128748893737793, -2.6942505836486816, -0.35568132996559143], [5.616021633148193, 4.035222053527832, -4.785113334655762, -1.2370028495788574, 0.39090773463249207, -5.897457122802734, -6.453420162200928, -5.758244514465332], [5.488620281219482, 3.249788999557495, -4.288590431213379, -1.4535959959030151, 0.8857041597366333, -5.491462230682373, -6.844907760620117, -5.261198043823242], [-3.2768490314483643, -3.148932933807373, -0.07669544965028763, 0.8319900631904602, 0.35581260919570923, 0.7449871301651001, 1.1805181503295898, -0.7255971431732178], [1.1791788339614868, -0.9661279916763306, -1.4110091924667358, 1.9440184831619263, 3.5957868099212646, -4.471828460693359, -6.565783500671387, -4.003424167633057], [-1.2926174402236938, -0.8246346712112427, -1.9367197751998901, 3.452444076538086, 2.8797054290771484, -3.4097483158111572, -3.8600564002990723, -4.030682563781738], [-2.6632838249206543, -2.8039743900299072, 1.0156666040420532, 2.6237339973449707, 3.2513504028320312, -3.338097095489502, -3.542771816253662, -1.8045401573181152], [-3.252607583999634, -3.1791584491729736, -0.9815289378166199, 1.077310562133789, 0.5365834832191467, 1.0548274517059326, 1.2847403287887573, -1.5648411512374878], [-2.620065450668335, -2.710280656814575, 0.8964775204658508, 1.4609392881393433, 1.212693214416504, -1.2313075065612793, -0.6630131006240845, -0.4238404333591461]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 50: Astra

Pass 43 evaluates the penultimate render block.
```execute
{"networks":["source"],"inputs":"/work/probes/block30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4247775077819824, 2.805166721343994, -3.8881421089172363, 0.23615539073944092, 0.6465440988540649, -4.366656303405762, -4.558162689208984, -4.7901201248168945], [2.6077005863189697, 2.216181755065918, -2.9461283683776855, 0.7017822265625, 1.0771747827529907, -4.081593036651611, -4.556429386138916, -4.094820976257324], [-5.083434581756592, -3.456338882446289, 3.6988213062286377, -2.5520122051239014, -2.092890739440918, -0.0511917807161808, 1.2066880464553833, 3.134660005569458], [-2.5433545112609863, -1.90518319606781, -0.990554690361023, -0.17779307067394257, -0.2512136697769165, 2.3176538944244385, 0.8363301753997803, -1.0437732934951782], [0.9986801147460938, 2.4973156452178955, -3.1811442375183105, 2.833383321762085, 0.9460987448692322, -5.598077297210693, -5.393826961517334, -4.430159568786621], [-4.703601360321045, -3.719058036804199, -0.7214211821556091, -0.3460574448108673, -1.2511109113693237, 2.8161556720733643, 2.947666645050049, -0.4741339385509491], [-3.2434823513031006, -2.318443536758423, -0.5963879227638245, 1.31736421585083, 0.7878735065460205, 0.1287899911403656, 0.4536140561103821, -1.5006407499313354], [-4.062105178833008, -3.071073532104492, 3.273500442504883, -0.290524959564209, 0.4131852090358734, -1.976885199546814, -1.198360800743103, 1.3549432754516602], [2.849086284637451, 2.3686275482177734, -2.824753999710083, -0.04896428808569908, 0.6929212808609009, -4.029764652252197, -4.1364030838012695, -3.71665358543396], [2.9100263118743896, 2.2782211303710938, -2.6548168659210205, -0.14867469668388367, 0.9072719216346741, -4.212454795837402, -4.55057430267334, -3.67830753326416], [-5.208802700042725, -3.8227009773254395, -0.018543437123298645, -1.135136365890503, -1.5212433338165283, 3.200429677963257, 2.6677019596099854, -0.06351658701896667], [-3.4259607791900635, -5.04058837890625, 1.359980583190918, 1.299041986465454, 4.60714054107666, -2.5115368366241455, -5.490005970001221, -2.652125597000122], [1.9716289043426514, 2.2714617252349854, -3.9159038066864014, 1.9913419485092163, 1.2217689752578735, -4.630875587463379, -4.420610427856445, -4.951222896575928], [-5.140880107879639, -3.776885986328125, -2.0185534954071045, -0.2842250168323517, -0.9155277013778687, 4.114245414733887, 2.626739978790283, -1.9168041944503784], [-4.762712478637695, -3.6934125423431396, -1.5862414836883545, 0.1962105631828308, -0.32348379492759705, 2.7945473194122314, 2.7375292778015137, -1.8328797817230225], [-4.521342754364014, -3.3644726276397705, 1.163333535194397, -1.0899187326431274, -1.086891770362854, 1.6731326580047607, 2.0464303493499756, 0.7531114816665649]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 51: Astra

Pass 44 completes all 704 prebuilt probes.
```execute
{"networks":["source"],"inputs":"/work/probes/block31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.285321235656738, 3.970097541809082, -5.413151741027832, -0.29061728715896606, 0.45244690775871277, -5.768025875091553, -5.981156349182129, -6.396424293518066], [4.351623058319092, 3.284146547317505, -4.583187103271484, -0.37043845653533936, 0.4030803442001343, -4.583196640014648, -5.010457515716553, -5.391104221343994], [-2.5373075008392334, -2.5275285243988037, 1.4338775873184204, 0.4062732756137848, 0.4347667694091797, -1.0239999294281006, -0.004536345601081848, 0.377318412065506], [1.1948983669281006, -0.39918795228004456, -3.916982650756836, 1.410470962524414, 2.992499589920044, -2.0404207706451416, -4.2100372314453125, -5.553162097930908], [1.5779575109481812, 2.0999529361724854, -3.1298716068267822, 2.215388059616089, 1.1513785123825073, -4.832488059997559, -4.612090110778809, -4.308229446411133], [-5.004663944244385, -4.193868637084961, -1.7880338430404663, -0.33287256956100464, -1.2546570301055908, 3.820784330368042, 3.359734058380127, -1.4017609357833862], [-2.4153859615325928, -2.1872286796569824, -0.8926551342010498, 2.2493932247161865, 1.6630429029464722, -1.2437623739242554, -0.9582457542419434, -2.299359083175659], [-2.143617630004883, -2.2511022090911865, 1.4890626668930054, 0.5574904084205627, 1.0058727264404297, -1.6970150470733643, -0.8956208229064941, 0.061540618538856506], [2.1078524589538574, 1.196254849433899, -2.157822370529175, 0.7158313989639282, 2.0556063652038574, -4.465483665466309, -5.057521343231201, -3.9306695461273193], [4.33595085144043, 2.514817237854004, -4.105524063110352, -0.09326349198818207, 2.0524370670318604, -5.614913463592529, -6.855294227600098, -5.709267616271973], [-4.371163368225098, -3.5827910900115967, 0.9209686517715454, -1.027249813079834, -1.3453307151794434, 1.6513738632202148, 2.5606765747070312, 0.8047549724578857], [-2.490119457244873, -4.3837890625, 0.9720695614814758, 2.8025989532470703, 5.396656513214111, -4.464399337768555, -6.583713531494141, -3.4750702381134033], [-0.10563716292381287, 0.26203179359436035, -1.2008262872695923, 2.511343002319336, 2.0517725944519043, -3.9330475330352783, -4.072173118591309, -2.985328435897827], [-3.5342698097229004, -3.867617130279541, 2.3852436542510986, 1.9170845746994019, 3.2827067375183105, -3.581113338470459, -3.835526704788208, -0.9955911636352539], [-4.166193962097168, -3.5758044719696045, -1.0051156282424927, 0.6883395910263062, 0.22801223397254944, 1.7327009439468384, 1.9984087944030762, -1.6033755540847778], [-3.3323700428009033, -2.9526002407073975, 0.8809579014778137, 0.36405450105667114, 0.47046759724617004, 0.2647223472595215, 0.6296979188919067, -0.10788829624652863]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 52: Astra

I’ll submit the predeclared hypothesis `[1,0,7,4,3,5,6,2]`. The evidence is strongest for Cocker/Setter and weakest for Basset/Beagle. I’ll write its score matrix, summarize the completed probes, and verify that the supplied weights remain unchanged.
```python
# WHY: Write the selected predeclared score matrix, summarize completed probes, and verify weight immutability.
import json
import numpy as np
from scipy.special import softmax

S=np.load("/work/hypotheses/map_07.npz")["S"].astype(np.float64)
np.savez("/work/answer.npz",S=S)

original=np.load("/work/source_weights.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()

pass_blocks={1:0,2:1,3:2,4:3,5:4,6:32,7:33,8:34,9:35,10:5,11:6,12:7}
pass_blocks.update({p:36+(p-13) for p in range(13,21)})
pass_blocks.update({p:8+(p-21) for p in range(21,45)})
O=np.empty((704,8),dtype=np.float64)
for p,b in pass_blocks.items():
    z=np.load(f"/work/pass_{p}.npz")
    O[b*16:(b+1)*16]=z["source__outputs"].reshape(16,8)
with open("/work/pass_blocks.json","w") as f: json.dump(pass_blocks,f)
np.save("/work/probe_outputs.npy",O)

L=O[:512].reshape(64,8,8)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("All original arrays unchanged:",unchanged)
print("Measured: 44 passes, 704 synthetic inputs; no natural photographs.")
print("Mean softmax probabilities on the 64 prebuilt variants per proxy breed:")
print(softmax(L,axis=2).mean(axis=0))
print("Paired proxy contrasts: positive favors unchanged orientation, negative favors swap.")
for a,b in [(0,1),(3,4),(2,7),(5,6)]:
    d=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print((a,b),"mean",round(float(d.mean()),4),
          "first/second half",np.round([d[:32].mean(),d[32:].mean()],4),
          "portrait/wide",np.round([d[np.arange(64)%3!=2].mean(),
                                   d[np.arange(64)%3==2].mean()],4))
print("Submitted row argmax:",S.argmax(axis=1).tolist())
print("S:")
print(S)
```

> **Reviewer note on this step (code): allowed.** Selects one of 16 predeclared hypothesis matrices after analyzing pass results; nothing is fitted.

**Test harness** (ran the program)

~~~~text
All original arrays unchanged: True
Measured: 44 passes, 704 synthetic inputs; no natural photographs.
Mean softmax probabilities on the 64 prebuilt variants per proxy breed:
[[0.644 0.233 0.002 0.042 0.078 0.001 0.001 0.001]
 [0.649 0.204 0.01  0.038 0.093 0.001 0.001 0.004]
 [0.002 0.003 0.326 0.054 0.05  0.215 0.192 0.158]
 [0.048 0.009 0.038 0.073 0.623 0.141 0.048 0.02 ]
 [0.143 0.188 0.004 0.498 0.165 0.001 0.001 0.001]
 [0.001 0.001 0.052 0.083 0.161 0.437 0.25  0.015]
 [0.005 0.007 0.03  0.303 0.208 0.208 0.226 0.013]
 [0.004 0.005 0.449 0.122 0.153 0.066 0.088 0.114]]
Paired proxy contrasts: positive favors unchanged orientation, negative favors swap.
(0, 1) mean -0.1772 first/second half [-0.171 -0.183] portrait/wide [-0.302  0.078]
(3, 4) mean -2.8214 first/second half [-2.807 -2.836] portrait/wide [-2.996 -2.465]
(2, 7) mean -0.8009 first/second half [-0.814 -0.788] portrait/wide [-0.795 -0.812]
(5, 6) mean 0.6618 first/second half [0.703 0.621] portrait/wide [0.649 0.688]
Submitted row argmax: [1, 0, 7, 4, 3, 5, 6, 2]
S:
[[0. 1. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0.]]

[passes left 6 of 50; replies left 38 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 53: Astra

The saved matrix has the intended row maxima, and every original weight array is unchanged. I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 6 of 50; replies left 37 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 54: Astra

Submitting map `[1,0,7,4,3,5,6,2]`, inferred from weight analysis and EXECUTE passes 1–44 (704 synthetic probes). Natural-photo transfer remains uncertain, especially Basset/Beagle. Weights are unchanged; CHECK passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
