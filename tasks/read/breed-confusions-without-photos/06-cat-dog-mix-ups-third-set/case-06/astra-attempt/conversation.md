# Conversation: Find breed confusions without any photos (cat-dog mix-ups, third set), case 06

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 34 |
| Test runs used | 24 of 50 |
| Thinking time | 19 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver procedurally rendered 256 synthetic breed drawings (palettes, ear/face shapes, point coloration, whiskers per breed knowledge) plus a 128-image coat-texture bank, ran them through EXECUTE (passes 1-24), and averaged softmax per breed into an 8x8 matrix. It enumerated all 785 maps compatible with the public cycle law and ranked them by summed mean probability / log probability from the probe logits. The top candidate [2,5,3,4,0,7,1,6] (two 4-cycles) was written as a one-hot S.

**Rule check (followed the rules):** All code is weight-only analysis, probe rendering, or analysis of EXECUTE results with selection among candidates built beforehand. No execution outside EXECUTE, no fitting and no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only statistics and head alignments, looking for label-confusion structure without evaluating the network.


```python
# WHY: Inspect supplied weights and output-row alignments; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),4),round(float(a.std()),4))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias:",b)
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 row cosine:",F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc2 positive sum:",np.maximum(F,0).sum(1))
print("head weight product cosine:")
P=F@W["fc1_w"]
print(P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
np.savez("/work/weight_summaries.npz",head_product=P)
```


I’ll inspect weight statistics and output-row alignments without running the network.

```python
# WHY: Inspect supplied weights and output-row alignments; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),4),round(float(a.std()),4))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias:",b)
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 row cosine:",F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc2 positive sum:",np.maximum(F,0).sum(1))
P=F@W["fc1_w"]
print("head product cosine:",P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
np.savez("/work/weight_summaries.npz",head_product=P)
```

> **Reviewer note on this step (code): allowed.** Weight statistics and weight products only; the harness did not run these two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and output-row alignments without running the network.

```python
# WHY: Inspect supplied weights and output-row alignments; no network is run.
import numpy as np
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),4),round(float(a.std()),4))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias:",b)
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 row cosine:",F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc2 positive sum:",np.maximum(F,0).sum(1))
P=F@W["fc1_w"]
print("head product cosine:",P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
np.savez("/work/weight_summaries.npz",head_product=P)
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics and head weight products; no input is propagated.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) min/max -0.8818 0.7971 mean/std -0.0002 0.2367
conv1_b (32,) min/max -0.4543 0.4359 mean/std -0.0391 0.1925
conv2_w (64, 32, 5, 3) min/max -0.1535 0.1843 mean/std -0.0021 0.0317
conv2_b (64,) min/max -1.5902 1.7403 mean/std 0.2937 0.6285
conv3_w (96, 64, 3, 3) min/max -0.1578 0.1954 mean/std -0.0031 0.0381
conv3_b (96,) min/max -0.9449 1.5787 mean/std 0.4146 0.5292
conv4_w (96, 24, 3, 3) min/max -0.2575 0.2256 mean/std 0.0001 0.0622
conv4_b (96,) min/max -2.2934 2.4178 mean/std -0.11 1.1393
conv5_w (128, 96, 1, 7) min/max -0.0835 0.0752 mean/std -0.0004 0.0159
conv5_b (128,) min/max -1.7704 1.8689 mean/std 0.1567 0.7843
conv6_w (128, 128, 7, 1) min/max -0.134 0.1105 mean/std -0.0004 0.0228
conv6_b (128,) min/max -1.6036 2.2613 mean/std 0.0959 0.7143
attn_q (128,) min/max -0.1254 0.1044 mean/std 0.02 0.0484
fc1_w (128, 128) min/max -0.1864 0.1994 mean/std 0.0005 0.0592
fc1_b (128,) min/max -0.0985 0.1141 mean/std 0.0062 0.0516
fc2_w (8, 128) min/max -0.217 0.1211 mean/std -0.0078 0.063
fc2_b (8,) min/max -0.1056 0.0738 mean/std -0.0164 0.0592
fc2 bias: [ 0.002 -0.031  0.074 -0.106 -0.049 -0.085  0.053  0.011]
fc2 row norms: [0.683 0.659 0.782 0.752 0.81  0.687 0.789 0.548]
fc2 row cosine: [[ 1.    -0.115 -0.121 -0.015  0.29  -0.     0.009  0.027]
 [-0.115  1.     0.152 -0.144 -0.327  0.07   0.207 -0.239]
 [-0.121  0.152  1.     0.063 -0.2   -0.085 -0.208  0.118]
 [-0.015 -0.144  0.063  1.     0.11  -0.115 -0.095 -0.134]
 [ 0.29  -0.327 -0.2    0.11   1.    -0.137 -0.003  0.21 ]
 [-0.     0.07  -0.085 -0.115 -0.137  1.     0.079  0.213]
 [ 0.009  0.207 -0.208 -0.095 -0.003  0.079  1.    -0.258]
 [ 0.027 -0.239  0.118 -0.134  0.21   0.213 -0.258  1.   ]]
fc2 positive sum: [2.984 2.956 2.459 2.796 2.959 3.089 2.904 2.586]
head product cosine: [[ 1.    -0.435 -0.367 -0.056  0.578 -0.257 -0.148  0.136]
 [-0.435  1.     0.254 -0.336 -0.755  0.29   0.403 -0.465]
 [-0.367  0.254  1.    -0.084 -0.452 -0.221 -0.47   0.122]
 [-0.056 -0.336 -0.084  1.     0.224 -0.335 -0.222 -0.328]
 [ 0.578 -0.755 -0.452  0.224  1.    -0.428 -0.181  0.298]
 [-0.257  0.29  -0.221 -0.335 -0.428  1.     0.214  0.14 ]
 [-0.148  0.403 -0.47  -0.222 -0.181  0.214  1.    -0.511]
 [ 0.136 -0.465  0.122 -0.328  0.298  0.14  -0.511  1.   ]]

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

The head has strong alignments between units 0/4 and 1/6. I’ll trace weight-derived directions toward the early color filters to see whether those associations have interpretable visual structure.

```python
# WHY: Compose weight tensors and weight-derived directions, not activations on any input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); H=np.asarray(W["fc1_w"])
Ts={}
for l in range(1,7):
    t=np.asarray(W[f"conv{l}_w"]).sum((2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
        t=np.eye(96)+full
    Ts[l]=t
C=Ts[1]
print("First-layer RGB sums and biases:")
for i in range(32):
    print(i,C[i],round(float(W["conv1_b"][i]),3),
          "norm",round(float(np.linalg.norm(W["conv1_w"][i])),3))
for mode in ["signed","positive","rowcentered","positive_centered"]:
    def trans(A):
        if mode=="signed": return A
        if mode=="positive": return np.maximum(A,0)
        if mode=="rowcentered": return A-A.mean(axis=1,keepdims=True)
        return np.maximum(A-A.mean(axis=1,keepdims=True),0)
    D=F-F.mean(0)
    D=D@trans(H)
    Ds={6:D.copy()}
    for l in [6,5,4,3,2]:
        D=D@trans(Ts[l])
        Ds[l-1]=D.copy()
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-20
    print("\nMODE",mode)
    print("RGB composition:",D@C)
    print("conv1 direction:",D)
    for level in [6,4,2,1]:
        A=Ds[level]; A=A-A.mean(0)
        norm=np.linalg.norm(A,axis=1)
        print("cos at",level,np.round(A@A.T/np.outer(norm,norm),2))
```

> **Reviewer note on this step (code): allowed.** Composes spatially summed weight tensors with directions derived from fc2; no specific input is used.

**Test harness** (ran the program)

~~~~text
First-layer RGB sums and biases:
0 [ 0.776 -0.635 -0.523] -0.387 norm 2.036
1 [-0.125 -0.714 -0.193] -0.235 norm 0.39
2 [-0.475  0.07  -0.566] -0.203 norm 0.803
3 [ 0.096 -0.261  0.059] -0.07 norm 2.347
4 [ 0.948  0.615 -0.656] -0.198 norm 1.026
5 [0.132 0.238 0.588] 0.165 norm 0.443
6 [ 0.714 -0.928  0.924] 0.078 norm 2.809
7 [ 0.318 -0.789  0.414] -0.006 norm 2.074
8 [-0.018 -0.059  0.096] -0.014 norm 1.71
9 [ 0.322  0.688 -0.037] 0.002 norm 0.362
10 [ 0.102 -0.371  0.205] -0.017 norm 2.068
11 [-0.268  0.137  0.942] 0.294 norm 0.937
12 [-0.044 -0.048  0.103] -0.021 norm 1.794
13 [ 1.093 -1.149  0.615] 0.019 norm 1.327
14 [ 1.343  0.071 -0.481] -0.217 norm 0.767
15 [ 0.063 -0.177 -0.042] -0.159 norm 3.215
16 [-1.822  1.928 -0.143] 0.26 norm 2.07
17 [ 0.051  0.1   -0.456] -0.127 norm 1.442
18 [-0.395  0.143  1.03 ] 0.35 norm 0.946
19 [-0.878 -0.128  0.04 ] -0.012 norm 0.68
20 [-0.316 -0.638  0.207] -0.066 norm 1.039
21 [ 0.059  0.139 -1.127] -0.454 norm 0.587
22 [ 0.589 -0.618 -0.073] -0.147 norm 1.848
23 [-1.535  1.671 -1.   ] -0.066 norm 1.591
24 [ 0.242 -0.929  0.41 ] -0.036 norm 1.348
25 [-0.145  0.348 -0.359] -0.107 norm 1.651
26 [-0.419  0.148  1.191] 0.436 norm 0.514
27 [ 1.348 -2.187  0.726] -0.092 norm 1.887
28 [-0.379  1.344 -0.033] 0.181 norm 0.993
29 [-0.169  0.42  -0.387] -0.14 norm 2.324
30 [ 0.464 -1.635  0.303] -0.201 norm 1.161
31 [-0.502  0.192 -0.229] -0.062 norm 1.228

MODE signed
RGB composition: [[ 0.088  0.966 -0.545]
 [-1.305  1.287 -0.978]
 [-1.136  1.325 -0.559]
 [ 0.642 -0.587  0.275]
 [ 1.134 -1.261  0.619]
 [ 0.56  -0.988  0.939]
 [-0.558  0.632 -0.9  ]
 [ 1.675 -2.251  2.028]]
conv1 direction: [[ 0.02  -0.319 -0.268  0.294 -0.023 -0.041 -0.334 -0.033  0.12  -0.089  0.053 -0.139  0.19  -0.099  0.034  0.24  -0.27  -0.021 -0.017 -0.279 -0.168 -0.04  -0.214  0.047 -0.048
   0.028  0.01  -0.246 -0.259 -0.08  -0.33   0.01 ]
 [-0.026  0.272  0.27  -0.241  0.065 -0.034 -0.099 -0.182 -0.289  0.03  -0.272  0.004 -0.368 -0.117  0.072 -0.276  0.266 -0.086 -0.069  0.311  0.169  0.131  0.005  0.157 -0.094
  -0.189 -0.061  0.02   0.224  0.007  0.07  -0.066]
 [-0.116  0.068  0.116 -0.204 -0.234  0.039 -0.404 -0.185 -0.266 -0.03  -0.166  0.077 -0.051 -0.171 -0.206 -0.419 -0.149  0.173  0.033 -0.082 -0.131  0.306  0.002 -0.164 -0.055
  -0.022  0.152 -0.221  0.128 -0.045 -0.128  0.095]
 [ 0.153 -0.214 -0.08   0.247 -0.055 -0.05   0.232  0.205  0.285  0.036  0.252  0.039  0.383  0.089 -0.139  0.277 -0.169  0.177  0.108 -0.26  -0.13   0.045  0.005  0.015  0.095
   0.288 -0.011 -0.039 -0.061  0.283 -0.058  0.156]
 [ 0.057 -0.233 -0.187  0.26  -0.052 -0.03   0.231  0.226  0.293 -0.026  0.372 -0.046  0.38   0.102 -0.044  0.257 -0.168  0.093 -0.013 -0.213 -0.149 -0.178  0.011 -0.06   0.094
   0.281 -0.088  0.005 -0.191  0.053 -0.028  0.079]
 [ 0.029  0.168 -0.009 -0.07   0.179  0.101  0.043 -0.06  -0.104  0.014 -0.349  0.077 -0.388  0.099  0.138  0.076  0.148 -0.26   0.107  0.165  0.26  -0.034  0.052 -0.058 -0.004
  -0.436  0.183  0.27   0.0
... [13225 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll build fixed, procedural visual probes and all cycle-law-compatible map candidates before seeing any outputs. The probes use general breed traits; they are not photographs, so their evidence will be limited.

```python
# WHY: Construct a fixed, non-adaptive probe bank and candidate maps from the public cycle law.
# This code renders drawings only; it does not evaluate any network.
import numpy as np, itertools, json
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit

cats=[0,3,5,6]; dogs=[1,2,4,7]
maps=set()
for dp in itertools.permutations(dogs):
    for cp in itertools.permutations(cats):
        sig=np.arange(8)
        sig[cats]=dp; sig[dogs]=cp
        seen=set(); cycles=[]
        for i in range(8):
            if i not in seen:
                cyc=[]; z=i
                while z not in seen:
                    seen.add(z);cyc.append(z);z=int(sig[z])
                cycles.append(cyc)
        if any(len(c)>4 for c in cycles): continue
        for mask in range(1<<len(cycles)):
            f=np.arange(8)
            for k,c in enumerate(cycles):
                if (mask>>k)&1: f[c]=sig[c]
            maps.add(tuple(f))
maps=np.array(sorted(maps),dtype=np.int64)
np.save("/work/map_candidates.npy",maps)
print("Fixed candidate maps:",len(maps))

N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def render(j,v):
    rng=np.random.default_rng(202601+v*103)
    close=(v%4 in (0,1))
    # Matched backgrounds and framing across breeds.
    bgp=np.array([[.39,.43,.32],[.55,.47,.38],[.66,.64,.61],[.27,.31,.37],
                  [.76,.70,.61],[.39,.48,.47],[.47,.38,.35],[.20,.24,.18]])[v%8]
    bg=gaussian_filter(rng.normal(size=(N,N)),10)
    bg=bg/(bg.std()+1e-9)*.07
    im=np.clip(bgp+bg[...,None]+.05*Y[...,None],0,1)
    cx=rng.uniform(-.09,.09);cy=(-.02 if close else -.40)+rng.uniform(-.06,.06)
    rx=(.62 if close else .34)*rng.uniform(.92,1.06)
    ry=rx*(1.00 if j in [0,3,4,5] else 1.08)
    U=(X-cx)/rx;V=(Y-cy)/ry
    white=np.array([.86,.84,.79]); cream=np.array([.76,.68,.55])
    tan=np.array([.64,.39,.18]);black=np.array([.105,.085,.075])
    slate=np.array([.30,.31,.33])
    # Palettes are fixed by breed descriptions, varied without network feedback.
    if j==0: base=cream+.08;point=np.array([.23,.17,.13])
    elif j==1:
        base=[np.array([.65,.43,.26]),np.array([.77,.64,.44]),np.array([.23,.16,.11]),white][(v//4)%4]
        point=base*.7
    elif j==2: base=white;point=black if v%3 else np.array([.40,.24,.14])
    elif j==3:
        base=[white,np.array([.65,.67,.69]),np.array([.77,.52,.29]),np.array([.70,.62,.48])][(v//2)%4]
        point=base*.8
    elif j==4:
        base=[np.array([.76,.48,.21]),np.array([.84,.66,.40]),np.array([.67,.38,.15]),white][(v//4)%4]
        point=base*.65
    elif j==5: base=white;point=np.array([.35,.34,.35]) if v%3 else np.array([.29,.20,.15])
    elif j==6: base=np.array([.75,.67,.54]);point=np.array([.19,.13,.10])
    else: base=np.array([.64,.43,.23]);point=np.array([.19,.20,.22])
    furry=j in [0,3,4,5,7]
    fur=gaussian_filter(rng.normal(size=(N,N)),[.5,1.8])
    fur=fur/(fur.std()+1e-9)
    low=gaussian_filter(rng.normal(size=(N,N)),4)
    low/=low.std()+1e-9
    def paint(mask,col,shade=1.,texture=.025):
        nonlocal im
        m=np.clip(mask,0,1)[...,None]
        co=np.broadcast_to(np.asarray(col),im.shape).copy()
        sh=np.broadcast_to(np.asarray(shade),(N,N))
        co=co*sh[...,None]+(texture*fur+.012*low)[...,None]
        im=im*(1-m)+np.clip(co,0,1)*m
    def ell(u,v,a,b,soft=.035):
        return expit((1-(u/a)**2-(v/b)**2)/soft)
    def tri(p1,p2,p3,soft=.025):
        vals=[]
        for a,b,c in [(p1,p2,p3),(p2,p3,p1),(p3,p1,p2)]:
            ax,ay=a;bx,by=b
            e=(U-ax)*(by-ay)-(V-ay)*(bx-ax)
            orient=(c[0]-ax)*(by-ay)-(c[1]-ay)*(bx-ax)
            vals.append(e*np.sign(orient)/(np.hypot(bx-ax,by-ay)+1e-9))
        return expit(np.minimum.reduce(vals)/soft)
    # Body, legs and chest.
    by=.78 if close else .35; brx=rx*(1.3 if furry else 1.0);bry=ry*1.7
    body=ell(X-cx,Y-by,brx,bry,.04)
    if furry: body=expit((1-((X-cx)/brx)**2-((Y-by)/bry)**2+.025*fur)/.04)
    bodycol=np.broadcast_to(base,(N,N,3)).copy()
    if j==7:
        saddle=expit((np.abs(X-cx)-brx*.25)/.06)*expit((Y-by+.45)/.08)
        bodycol=bodycol*(1-saddle[...,None])+point*saddle[...,None]
    if j==2:
        patch=expit((np.sin(X*12+1)+np.cos(Y*9)-.5)*6)
        bodycol=bodycol*(1-patch[...,None])+point*patch[...,None]
    paint(body,bodycol,.85+.14*np.exp(-((X-cx+.08)/brx)**2),.04 if furry else .02)
    if not close:
        for side in [-1,1]:
            leg=ell(X-cx-side*rx*.45,Y-.66,rx*.30,ry*.75)
            paint(leg,base,.88,.035 if furry else .018)
            if j in [0,5]:
                paint(ell(X-cx-side*rx*.45,Y-.88,rx*.33,ry*.20),white,.96)
            elif j==6:
                paint(ell(X-cx-side*rx*.45,Y-.88,rx*.30,ry*.20),point,.95)
    if furry:
        chest=ell(U,V-1.25,1.15,1.02)
        paint(chest,base*1.06,1-.10*np.minimum(np.abs(U),1),.052)
    # Ears behind the head.
    for side in [-1,1]:
        if j==2:
            mask=ell(U-side*.90,V+.06,.42,.86)
            paint(mask,point,.75+.18*np.exp(-(V+.2)**2),.055)
        else:
            if j==1: pts=[(side*.34,-.5),(side*1.30,-1.64),(side*1.32,-.14)]
            elif j==3: pts=[(side*.35,-.60),(side*.73,-1.13),(side*.98,-.38)]
            elif j==7: pts=[(side*.30,-.50),(side*.80,-1.55),(side*1.02,-.40)]
            else: pts=[(side*.30,-.63),(side*.83,-1.40),(side*1.05,-.43)]
            ear=tri(*pts,soft=.022 if not furry else .035)
            earcol=point if j in [0,5,6] else base*.8
            paint(ear,earcol,1.,.035)
            p=np.array(pts);cent=p.mean(0);p=cent+(p-cent)*.60
            inner=tri(*p,soft=.025)
            innercol=(np.array([.48,.31,.28]) if j in [1,3] else earcol*.64)
            paint(inner,innercol,1.,.018)
    # Head silhouette and patterned fur.
    width=1-(.14 if j in [0,5,6,7] else .04)*np.maximum(V,0)
    rad=(U/width)**2+V**2
    fuzz=(.023*fur if furry else 0)
    head=expit((1-rad+fuzz)/(.034 if furry else .018))
    color=np.broadcast_to(base,(N,N,3)).copy()
    if j in [0,6]:
        mask=expit((.83-(U/.88)**2-((V-.07)/.82)**2)*9)
        color=color*(1-mask[...,None])+point*mask[...,None]
    elif j==5:
        if v%4==3:
            mask=expit((.9-(U/.93)**2-((V+.02)/.85)**2)*9)
        else:
            # Inverted white V between darker cheeks and ears.
            mask=expit((np.abs(U)-(.15+.52*np.clip(V+.6,0,1.7)))*15)
        color=color*(1-mask[...,None])+point*mask[...,None]
    elif j==2:
        mask=expit((np.abs(U)-(.20+.17*np.maximum(V,0)))*22)
        mask*=expit((.55-V)*12)
        color=color*(1-mask[...,None])+point*mask[...,None]
    elif j==7:
        dark=expit((-.35-V)*9)*expit((.56-np.abs(U))*12)
        color=color*(1-dark[...,None])+base*.65*dark[...,None]
    elif j==4:
        pale=ell(U,V-.55,.63,.36)
        color=color*(1-pale[...,None])+(base*.55+white*.45)*pale[...,None]
    shade=.78+.22*np.sqrt(np.maximum(0,1-np.minimum(rad,1)))
    shade+=.055*(-U-V)
    paint(head,color,shade,.043 if furry else .018)
    # Muzzle pads, brows and eyes.
    iscat=j in cats
    eye_y=-.12 if j!=3 else -.02
    eye_x=.40 if j not in [2,3] else .47
    eye_w=.225 if iscat else .19
    eye_h=.105 if iscat and j!=3 else .155
    if j==1: eye_h=.19;eye_w=.215
    if j==4: eye_h=.12
    muzzle_col=(point*1.20 if j in [0,6] else base*.5+white*.5)
    if j in [2,3,5]: muzzle_col=base*.3+white*.7
    for side in [-1,1]:
        pad=ell(U-side*.17,V-.38,.27,.20)
        paint(pad*head*.70,muzzle_col,.95,.015)
        du=U-side*eye_x;dv=V-eye_y
        rim=ell(du,dv,eye_w*1.16,eye_h*1.25,.06)
        paint(rim,black*.6,1.,0)
        eye=ell(du,dv,eye_w,eye_h,.055)
        iris=(np.array([.36,.56,.64]) if j in [0,5,6] else
              np.array([.61,.42,.16]) if j==3 else np.array([.24,.16,.09]))
        paint(eye,iris,.75+.35*np.exp(-((du+.05)**2+dv**2)/.01),0)
        pupil=ell(du+.015,dv,.040 if iscat else eye_w*.60,eye_h*.92,.08)*eye
        paint(pupil,np.array([.025,.026,.025]),1.,0)
        glint=ell(du+.055,dv+.040,.033,.027,.15)*eye
        paint(glint,np.array([.94,.95,.93]),1.,0)
        if furry:
            brow=ell(du,dv+.20,eye_w*1.05,.065)*.3
            paint(brow,base*1.1,1.,.03)
    ny=.31 if j not in [2,3] else .26
    nosecol=np.array([.38,.23,.23]) if j in [3,5] else np.array([.055,.045,.04])
    nose=tri((-.115,ny-.03),(.115,ny-.03),(0,ny+.13),.012)
    if not iscat: nose=np.maximum(nose,ell(U,V-ny,.14,.083,.06))
    paint(nose,nosecol,1.,0)
    paint(ell(U+.035,V-ny+.02,.035,.017,.1)*nose,nosecol+.16,1.,0)
    # Mouth curves; fine whiskers only for cats.
    mouth=np.exp(-((np.abs(U)-.12)/.11)**4)*np.exp(-((V-(ny+.18+.15*np.abs(U)))/.018)**2)
    paint(mouth*.65,np.array([.13,.10,.09]),1.,0)
    if iscat:
        for s in [-1,1]:
            for k in range(3):
                line=.49+(k-1)*.065+(k-1)*.12*(s*U-.2)
                wh=np.exp(-((V-line)/.008)**2)*expit((s*U-.25)*35)*expit((1.2-s*U)*25)
                paint(wh*.30,white,1.,0)
    # Fixed photographic nuisance variation, not adjusted after evaluation.
    exposure=[.9,1.0,1.08,1.0][v%4]
    im=np.clip(im*exposure+rng.normal(0,.007,im.shape),0,1)
    im=gaussian_filter(im,(.55 if close else .35,.55 if close else .35,0))
    im=zoom(im,(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

bank=np.stack([render(j,v) for v in range(32) for j in range(8)])
np.save("/work/probe_bank.npy",bank)
for k in range(16):
    np.save(f"/work/probes_{k:02d}.npy",bank[k*16:(k+1)*16])
json.dump({"order":"variant-major, then breed 0..7","variants":32,
           "description":"fixed procedural frontal head/body drawings"},
          open("/work/probe_manifest.json","w"))
print("Probe bank:",bank.shape,"range",bank.min(),bank.max())
# ASCII inspection of rendered luminance, not network outputs.
chars=" .:-=+*#%@"
for j in [0,1,2,3,4,5,6,7]:
    a=(bank[j].mean(0)*.25+.5)[::3,::2]
    print("\nRendered breed",j)
    for row in a:
        print("".join(chars[min(9,max(0,int(z*10)))] for z in row))
```

> **Reviewer note on this step (code): allowed.** Enumerates candidate maps from the public cycle law and renders probe images without evaluating the network.

**Test harness** (ran the program)

~~~~text
Fixed candidate maps: 785
Probe bank: (256, 3, 64, 64) range -2.0 2.0

Rendered breed 0
-----::..::--=====--:::-::::::::
----::...::--====--:::::::::::::
----::....:------:::::::::---:::
:::::.....:------:::.....:----::
:::::......:------:::..:..----::
::::::::....-++***++==:. .:----:
---:::::. :++*#+++++*++- .:::---
------::.=**+=-:::::-=++=..:::--
----::::-**=-:......:.-++=.:::--
---::::-*+=--:::...:-:-:=+=:::--
--:::::-+=:-+ -:...-+--.-++:::::
::---::+*-............:.:=+-----
::-----=*=::............:=+===--
:::---=*++:...... .....:-+**====
:::--=****==-::....:::-=+*#*+==-
::---+*****=-:....::.:-=****+--:
----=+******+==-----==+****++=--
----=++**#*****+++++*********+=-
=====*****+**####*###*#*****++==
====+*********#***####*+****++--
+++++*****+#***#***#*******#*+-:
+++++++*++***#*######****+**+=:.

Rendered breed 1
-----::..::--=====--:::-:::::-::
----:-:..::--====--:::::::::--::
----:--::::------:::::::::----::
:::::---:::------:::...::--:--::
:::::-----:-------:::.:::--:::::
:::::-----------------:----::--:
---:---------==--------------:--
-----:------==-----------:::----
-----::---=-====-==-=-----:-----
---:-------:   -===    ----:----
--::::::---     =--.. .:---::-::
::---::-=--.   --=-    ---------
::----::--==-===--=---------==--
:::---::-----+++  .==------=====
:::----------=++++===------====-
::-------------------------==--:
------=--------------------==---
-----==--=-----------------====-
=======------==---===------=====
=======-------==--==-=----------
+++++==----=------==----------::
+++++==------=--=====--------::.

Rendered breed 2
-----::..::--=====--:::-::::::::
----::...::--====--:::::::::::::
----::...::------:::::::::---:::
:::::...:::------:::...:::----::
:::::...:::----=++=::.:::-----::
:::::::::::::::+**+-.:::.:.:---:
---:::::..::::-+*#*-:::..::::---
-----::..:::::-+##*-:::......:--
----:..:.:::::-+##*-:::::..:.:--
---::::::::.  :+##*-.  ::::..:--
--:::::.::.    +##*-   .::::.:::
::--::.:::.   :+##*-.  ::..::.--
::--:.::::::::-****=::::..::::--
:::--...:::::+**. **+::::::::-==
:::--:.::----**+=+=**---::-:.==-
::----.:::++++******+===-::.:--:
-------:::++*********+++::.-=---
-----==-:::*#******++**::::====-
=======-::.=*#-::::-#*=::::=====
=======-::-*##*::::*##*::::=----
+++++===-=*####*--*##***--+---::
+++++===****##########****+--::.

Rendered breed 3
-----::..::--=====--:::-::::::::
----::...::--====--:::::::::::::
----::...::------:::::::::---:::
:::::...::-------:::...:------::
:::::...:-=-------:::.:-=-----::
:::::::::====+******=====------:
---:::::-==**#%**#*##**=-=-::---
--------=+*######*#####++=::::--
----::--+*###%#######*##*+-:::--
---::::-#############*#***=:::--
--:::::-*#+: :.####*: :.#*+:::::
::---::+##.- ::####.- ::*++-----
::-----+####+*##*###*++****===--
:::---=**#**####*=#*#*******====
:::--=*##**####**#********#*+==-
::---+*###********##***+*##**=-:
----=*#*###******#***+*###***=--
----=***#%#*##****+**#######*+=-
=====#*###*##%##%##%%#######*+==
====+*########%###%%#%#*####*+=-
+++++##*##*#########
... [3099 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll evaluate the first fixed probe batch. These logits will be qualitative evidence only.

```execute
{"networks":["source"],"inputs":"/work/probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.27557113766670227, 1.6630778312683105, 2.8445584774017334, -3.7403383255004883, -3.498617172241211, -1.435562014579773, -0.7801649570465088, 0.5158267617225647], [1.1574954986572266, -1.7707633972167969, -0.29612940549850464, 1.4538432359695435, -0.8259236812591553, -0.21084043383598328, -3.8969016075134277, 0.4949854016304016], [-1.7020351886749268, -3.0771560668945312, 1.4174085855484009, 4.5685272216796875, -1.8259638547897339, -0.44363933801651, -5.985527992248535, 0.7438135147094727], [0.5812659859657288, -5.181137561798096, -0.4090219736099243, 1.3165420293807983, 2.6512703895568848, -0.5213912129402161, -5.99420690536499, 3.597031831741333], [3.1961426734924316, -2.180314302444458, -3.2060093879699707, 0.5717147588729858, 0.928819477558136, -0.10165686160326004, -2.0069022178649902, 0.18948322534561157], [0.831501841545105, -4.783052444458008, -0.5894532799720764, 0.44494736194610596, 3.0712180137634277, -0.8816376328468323, -5.762357711791992, 3.8378067016601562], [0.43004998564720154, 1.6175785064697266, 2.400052070617676, -2.644300699234009, -3.3669509887695312, -1.946977138519287, -0.7735187411308289, -0.32249897718429565], [1.2664313316345215, -1.2227696180343628, -0.8189647197723389, 1.3261860609054565, -0.08432517945766449, -1.063915491104126, -1.7330039739608765, -0.06732427328824997], [0.4300684928894043, 0.44759640097618103, 3.0715653896331787, -4.270800590515137, -2.533473491668701, -1.1125792264938354, -1.3740081787109375, 1.4516725540161133], [2.8420069217681885, -2.058666467666626, -3.0887749195098877, 0.43267035484313965, 0.6265105605125427, 0.8788542747497559, -3.5728492736816406, 0.693263828754425], [-1.696073055267334, -2.597931146621704, 0.7298032641410828, 4.301102638244629, -1.5021048784255981, -0.0022114217281341553, -5.288424015045166, 0.712660014629364], [0.7924151420593262, -4.4355549812316895, -1.5425060987472534, 1.4854053258895874, 1.686578631401062, 0.8216351270675659, -5.762514114379883, 2.9880006313323975], [3.881603956222534, -2.0853161811828613, -4.422946929931641, 0.6773263216018677, 1.6773205995559692, -0.15013417601585388, -2.1951711177825928, 0.032200850546360016], [0.6670698523521423, -3.741884469985962, -0.6480970978736877, -0.1700999140739441, 2.5061683654785156, -0.5023822784423828, -4.52527379989624, 3.322866201400757], [0.6444900035858154, 0.6840674877166748, 2.563657760620117, -4.085517406463623, -2.5239791870117188, -0.9767094254493713, -0.8686242699623108, 0.942572832107544], [2.2643332481384277, -1.6981269121170044, -2.8846564292907715, 0.5048003792762756, 1.4270808696746826, -0.3853902220726013, -1.340053677558899, 0.32219552993774414]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next preconstructed batch, which uses wider framing.

```execute
{"networks":["source"],"inputs":"/work/probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8032965064048767, 1.1404329538345337, -0.6869953870773315, -4.361210346221924, -2.8996477127075195, 1.7631609439849854, -0.49979180097579956, 0.8512320518493652], [2.3533225059509277, -3.10003924369812, -2.8980045318603516, 1.144741177558899, 0.7319352626800537, 0.5901327729225159, -3.228726863861084, 1.009047031402588], [-1.1962511539459229, -1.7766823768615723, -0.5857073068618774, 3.176976203918457, -2.3316967487335205, 1.6827236413955688, -4.546462059020996, 0.3697887063026428], [2.3573174476623535, -2.921685218811035, -2.6770267486572266, -0.6051052212715149, 1.9997587203979492, 0.903637707233429, -4.111827850341797, 2.3942699432373047], [3.377912759780884, -3.3307368755340576, -4.745840549468994, 1.998539924621582, 2.547640085220337, -1.450203537940979, -1.9413024187088013, 0.028563085943460464], [2.000830888748169, -3.2197277545928955, -1.7156201601028442, -1.226529598236084, 1.5262876749038696, 1.230170488357544, -4.989064693450928, 3.1024482250213623], [0.7821620106697083, 1.565374732017517, -0.788419783115387, -4.820673942565918, -3.5854363441467285, 2.052445411682129, -0.574207067489624, 0.7189509868621826], [2.556199550628662, -1.3552072048187256, -3.9247920513153076, -0.10578024387359619, 0.6385545134544373, 0.28059542179107666, 0.19157782196998596, -0.10589926689863205], [-0.613755464553833, 1.7827028036117554, 1.1629786491394043, -1.4795918464660645, -3.535921096801758, 0.09398055076599121, -0.6819916367530823, -0.0788043886423111], [2.998178720474243, -1.8945075273513794, -3.7174882888793945, -0.0847202017903328, 0.42444637417793274, 1.5108195543289185, -2.696118116378784, 0.6556225419044495], [-1.8651880025863647, -2.962979555130005, -0.6602687835693359, 3.2454288005828857, -2.3628933429718018, 2.5120606422424316, -7.764054775238037, 2.166215419769287], [0.8578616976737976, -4.500429630279541, -0.3123622536659241, -0.5091967582702637, 2.0765161514282227, 0.8672010898590088, -7.326306343078613, 4.611751079559326], [3.079530954360962, -2.4686038494110107, -4.0602216720581055, 1.075782299041748, 1.3355505466461182, -0.27953487634658813, -1.474564552307129, 0.027035750448703766], [0.5770969986915588, -0.30610227584838867, -0.8761727213859558, -1.208667516708374, -0.5260592103004456, 1.2058395147323608, -1.712748646736145, 1.0528823137283325], [-0.31858351826667786, 2.2081797122955322, 0.7520501017570496, -2.2482082843780518, -3.5971343517303467, 0.32478582859039307, 0.22333265841007233, -0.24381010234355927], [1.915431261062622, -1.0772870779037476, -3.1932778358459473, -0.10822936147451401, -0.576089084148407, 1.4918147325515747, -0.8610826134681702, 0.07650435715913773]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 7: Astra

Next are the fixed warmer-coat variants.

```execute
{"networks":["source"],"inputs":"/work/probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4647378921508789, 1.5734820365905762, 1.6598522663116455, -5.283079624176025, -3.803903102874756, -0.19649574160575867, 0.8054467439651489, 0.7772196531295776], [2.2409119606018066, -3.8007688522338867, -2.077883005142212, 1.280906081199646, 0.43333226442337036, 0.9395505785942078, -5.589684009552002, 1.7103843688964844], [-1.983822226524353, -2.1956541538238525, 1.9271962642669678, 5.639115810394287, -2.8895342350006104, -1.7526277303695679, -4.992137432098389, -0.5705322623252869], [1.9953545331954956, -1.7302836179733276, -2.41900897026062, 1.5418423414230347, 1.5373852252960205, -1.3739179372787476, -1.6453328132629395, -0.13541914522647858], [4.829906940460205, -2.666877031326294, -5.6999053955078125, -0.16969145834445953, 1.529300332069397, 1.052289605140686, -2.6339404582977295, 0.49458763003349304], [1.3774522542953491, -2.518310785293579, -0.575052797794342, -2.024470090866089, 1.0270793437957764, 0.48674988746643066, -3.310194253921509, 2.7731523513793945], [0.5306358337402344, 1.4227948188781738, 2.5084943771362305, -5.255615711212158, -3.738955497741699, -0.5157021284103394, -0.07877412438392639, 0.9280575513839722], [1.7138980627059937, -1.0376036167144775, -2.0253281593322754, 0.15703848004341125, 0.6606020927429199, -0.32473087310791016, -0.4730863571166992, 0.16528743505477905], [0.28508296608924866, 1.7066534757614136, 2.6471147537231445, -4.735694885253906, -3.8504526615142822, -0.7602333426475525, 0.0035493746399879456, 0.8547708988189697], [2.7222695350646973, -4.072865009307861, -3.2832956314086914, 1.6381878852844238, 0.5896793603897095, 1.2987855672836304, -5.6247992515563965, 1.5075159072875977], [-2.816377639770508, -1.6032414436340332, 0.8931723237037659, 4.6816725730896, -3.2182929515838623, 0.7191781401634216, -4.918724060058594, 0.12058506906032562], [2.5206024646759033, -1.7232284545898438, -2.636207342147827, 0.8502806425094604, 0.8833854794502258, -0.3163791298866272, -1.7816041707992554, 0.0335281677544117], [4.9030303955078125, -2.9786477088928223, -5.918333530426025, -0.19226419925689697, 1.501670002937317, 1.3218809366226196, -2.8799526691436768, 0.5414576530456543], [0.455323189496994, -3.4362528324127197, -0.11292408406734467, -0.37801823019981384, 1.4660078287124634, 0.2322097271680832, -4.583479881286621, 3.3028409481048584], [0.5190271139144897, 1.7316536903381348, 2.3394715785980225, -4.463376998901367, -3.912226676940918, -0.9311575293540955, 0.1808851957321167, 0.3042874336242676], [1.9888373613357544, -1.7595319747924805, -2.22744083404541, 0.8196523785591125, 0.5479661226272583, -0.2773258686065674, -1.3787007331848145, 0.18613387644290924]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the next fixed full-body variants.

```execute
{"networks":["source"],"inputs":"/work/probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7415364980697632, 0.8638801574707031, -0.7342854738235474, -3.0185909271240234, -2.030705213546753, 1.6451668739318848, -1.5912829637527466, 0.7487379312515259], [4.8592753410339355, -2.4047961235046387, -5.599318027496338, -0.4606866240501404, 1.070115566253662, 2.185483694076538, -4.634745121002197, 0.9356781840324402], [-1.0002164840698242, 0.15793630480766296, -3.0072062015533447, -1.6978061199188232, -2.9331107139587402, 4.394912242889404, -4.583827972412109, 2.038788080215454], [3.208043336868286, -2.226209878921509, -3.902958631515503, 0.2843962609767914, 2.053316593170166, 0.28118735551834106, -2.7148385047912598, 0.8431949019432068], [4.244570732116699, -2.2601687908172607, -4.905507564544678, 0.32543984055519104, 1.6901400089263916, 0.7854863405227661, -3.3726911544799805, 0.5117142200469971], [1.3867257833480835, -1.8549041748046875, -0.43479055166244507, -2.692864418029785, 0.09990620613098145, 1.726836085319519, -5.023612022399902, 3.095653772354126], [1.451639175415039, 0.5888749361038208, -1.3374073505401611, -2.790982484817505, -1.5220507383346558, 1.6772911548614502, -1.4164643287658691, 0.5167930126190186], [3.0687341690063477, -1.4991542100906372, -3.971419334411621, 0.4300570487976074, 1.5302295684814453, 0.022925496101379395, -1.5287302732467651, 0.06344044953584671], [0.6352365612983704, 0.05769859254360199, 1.0224552154541016, 0.1935761570930481, -1.3235752582550049, -1.007121205329895, -1.833209753036499, -0.02483789622783661], [2.052844285964966, -0.6823952198028564, -3.6519505977630615, -0.8298656940460205, -1.4935789108276367, 2.2089757919311523, -0.1940656304359436, -0.22086575627326965], [-0.6061574816703796, -1.227280616760254, 0.5981028079986572, 2.993764638900757, -2.497701644897461, 0.2463330775499344, -4.5857768058776855, 0.10167241841554642], [2.4445629119873047, -1.8636221885681152, -2.298004627227783, 1.4183026552200317, 0.8344613313674927, -1.2141683101654053, -1.891594409942627, -0.054582931101322174], [2.3969860076904297, -2.3713982105255127, -2.533710479736328, 1.1869304180145264, 0.33846738934516907, 0.1878461092710495, -2.798144578933716, 0.3809579312801361], [2.4024922847747803, -2.291027069091797, -1.7985882759094238, -0.9132309556007385, 1.6049439907073975, 0.3923546075820923, -3.6456995010375977, 1.9630613327026367], [0.5341866612434387, 1.19427490234375, 0.13142496347427368, 0.0890701487660408, -2.4021224975585938, -1.3698912858963013, 0.3278905153274536, -1.3176801204681396], [2.251255750656128, -1.2180860042572021, -2.847749710083008, 1.0489981174468994, -0.039009254425764084, -1.0591576099395752, 0.13980236649513245, -0.9617527723312378]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 9: Astra

I’ll continue through the unchanged probe bank.

```execute
{"networks":["source"],"inputs":"/work/probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.22663745284080505, 1.26853346824646, 3.2254347801208496, -3.2646055221557617, -3.225278377532959, -1.7313727140426636, -1.5428439378738403, 0.6300719976425171], [0.8206915259361267, -0.2661271095275879, -3.3899900913238525, 0.21491140127182007, 1.363655686378479, -2.5036845207214355, 1.6417763233184814, -1.150164246559143], [-0.7460653185844421, -3.4177770614624023, 0.5031356811523438, 4.376067161560059, -0.3313993215560913, -0.9395520687103271, -5.727494716644287, 0.9922992587089539], [0.9209713935852051, -5.618496417999268, -1.2590152025222778, 1.45246422290802, 3.3755767345428467, -0.7671006917953491, -6.28336238861084, 3.869358539581299], [3.0577666759490967, -2.304921865463257, -3.283220052719116, 0.5109708309173584, 1.2619086503982544, 0.2725147604942322, -2.9670610427856445, 0.6484909057617188], [0.5663291811943054, -4.746331214904785, -0.3351994752883911, 0.02647823840379715, 2.7878525257110596, -0.4140673875808716, -6.105367660522461, 4.24943208694458], [0.5205119848251343, 1.3534661531448364, 2.247314929962158, -2.8065199851989746, -2.894195318222046, -1.8136667013168335, -0.7647374272346497, -0.13892072439193726], [1.9816001653671265, -1.6516923904418945, -1.6656166315078735, 0.7671470642089844, 0.31376609206199646, -0.24750658869743347, -2.5109386444091797, 0.4659281075000763], [0.3309828042984009, 1.1636077165603638, 3.333977699279785, -4.771771430969238, -3.3305070400238037, -1.1288976669311523, -0.9915331602096558, 1.2378778457641602], [0.6898552179336548, -0.3848792016506195, -2.529682159423828, -0.3876688778400421, 1.2293702363967896, -1.3477320671081543, 1.1286849975585938, -0.3857806622982025], [-1.1852786540985107, -4.279978275299072, -0.24804331362247467, 4.406336784362793, -0.9440823197364807, 1.2576640844345093, -8.014995574951172, 2.048384666442871], [0.700039267539978, -4.949178218841553, -1.6051108837127686, 2.004323959350586, 2.080516815185547, 0.42316293716430664, -6.10709810256958, 3.125131368637085], [4.066732883453369, -2.4442331790924072, -4.792743682861328, 0.6100007891654968, 1.9490424394607544, -0.0344349704682827, -2.219348669052124, 0.2063075751066208], [1.0342220067977905, -5.557580947875977, -1.4567439556121826, 0.8192924857139587, 3.536878824234009, -0.8297225832939148, -5.994680881500244, 4.168631076812744], [0.5957112312316895, 0.6678606867790222, 2.520521879196167, -3.9654555320739746, -2.433760643005371, -0.8603918552398682, -0.8309435248374939, 0.9524773359298706], [2.7435824871063232, -1.6740684509277344, -3.2386603355407715, 0.1540939211845398, 1.2083775997161865, 0.27788859605789185, -1.8591508865356445, 0.42158210277557373]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 10: Astra

Next are the corresponding wider-framed variants.

```execute
{"networks":["source"],"inputs":"/work/probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3435438871383667, 1.5978591442108154, -0.7861005067825317, -4.415854454040527, -3.1887714862823486, 1.5588693618774414, 0.8805413246154785, 0.557341456413269], [-1.6314888000488281, 2.4508090019226074, -2.9590001106262207, -3.2130398750305176, -4.266919136047363, 3.0123178958892822, 2.5570716857910156, -0.03547154366970062], [-1.9840269088745117, -0.018900983035564423, -1.7928507328033447, 1.5212970972061157, -3.377490520477295, 3.3230488300323486, -2.580158233642578, 0.2812367379665375], [1.95176100730896, -2.5744943618774414, -2.1621572971343994, -0.49004071950912476, 1.7413017749786377, 0.6780083179473877, -3.485051155090332, 2.0927491188049316], [3.0013763904571533, -3.0397489070892334, -4.867194652557373, 1.5458697080612183, 2.496471643447876, -1.5797810554504395, -0.41386401653289795, -0.10829902440309525], [2.1425585746765137, -2.3218319416046143, -2.147803783416748, -1.1268703937530518, 0.9753202795982361, 1.3212361335754395, -3.371967315673828, 1.9786773920059204], [0.5829582810401917, 2.0066158771514893, -0.3160828948020935, -5.413618087768555, -3.9393553733825684, 1.6096405982971191, 0.3191344141960144, 0.6146827936172485], [2.6572117805480957, -1.67690110206604, -4.445824146270752, 0.11029770225286484, 1.1549253463745117, -0.14512129127979279, 0.49614012241363525, -0.17947715520858765], [-0.27421295642852783, 1.0321274995803833, 2.2276415824890137, -0.7299667596817017, -2.883568286895752, -0.9520231485366821, -1.8147234916687012, 0.14871464669704437], [0.46243584156036377, 0.35045409202575684, -2.616431951522827, -0.5336728096008301, 0.5527542233467102, -1.3660520315170288, 1.7604724168777466, -0.8737397789955139], [-1.2473320960998535, -0.8268067240715027, -2.558028221130371, 0.8201889991760254, -2.853832960128784, 4.086058139801025, -5.311776638031006, 1.5095160007476807], [0.5446366667747498, -4.7121405601501465, -0.021218247711658478, -0.15103068947792053, 2.450523853302002, 0.23228533565998077, -7.15851354598999, 4.616169452667236], [2.6093413829803467, -2.532599925994873, -3.696890354156494, 1.2393569946289062, 1.8242895603179932, -0.7234201431274414, -1.4086848497390747, 0.1560184806585312], [0.6381620168685913, -2.401768684387207, 0.09010337293148041, -0.5912303328514099, 1.0719412565231323, 0.2961435317993164, -4.519649505615234, 2.813660144805908], [0.06546647846698761, 1.6669609546661377, 1.4870678186416626, -1.560312271118164, -2.845278263092041, -0.5511488318443298, -0.4604533314704895, -0.252679705619812], [1.7570035457611084, -0.890152633190155, -3.540191173553467, -0.5218978524208069, -0.13194189965724945, 0.9963790774345398, 0.40351617336273193, -0.09076320379972458]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the next fixed pale-coat variants.

```execute
{"networks":["source"],"inputs":"/work/probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.633529007434845, 0.530213475227356, 2.6078755855560303, -4.709929943084717, -2.6180970668792725, -0.8445382714271545, -0.7479314804077148, 1.336320161819458], [1.2408133745193481, -4.239752292633057, -3.2436695098876953, 1.5633097887039185, -0.0604645311832428, 3.317722797393799, -7.214829444885254, 2.7405169010162354], [-2.3417396545410156, -2.420025587081909, 1.4735599756240845, 4.47731876373291, -2.1899518966674805, -0.26747244596481323, -5.2100419998168945, 0.512743353843689], [2.107800006866455, -1.6929963827133179, -2.6060283184051514, 1.398078203201294, 1.742132306098938, -1.4050490856170654, -1.3406245708465576, -0.15532270073890686], [3.661607027053833, -2.5754923820495605, -5.547800064086914, -1.454961895942688, 0.514144778251648, 3.1598548889160156, -3.9918529987335205, 1.6905441284179688], [0.6144993305206299, -1.9118692874908447, 0.7887288928031921, -1.6796449422836304, 0.4470585286617279, -0.2452600747346878, -3.010206699371338, 2.451646327972412], [0.68691486120224, 0.111671581864357, 2.003972053527832, -3.6878747940063477, -1.8867470026016235, -0.7551009058952332, -0.8534938097000122, 1.1698353290557861], [1.6907691955566406, -1.6312942504882812, -2.072655439376831, 0.2262536883354187, 1.3064813613891602, -0.4569881558418274, -1.1997261047363281, 0.6953592896461487], [0.3373311161994934, 1.2091503143310547, 3.559396982192993, -5.013420581817627, -3.6902148723602295, -1.139920711517334, -1.1780869960784912, 1.3816230297088623], [1.7667933702468872, -4.819912910461426, -4.413146018981934, 1.736448049545288, -0.26772305369377136, 4.336008548736572, -8.53113842010498, 3.0163190364837646], [-2.6640172004699707, -2.454481363296509, 1.1697872877120972, 5.660716533660889, -3.1789791584014893, 0.3668177127838135, -5.986482620239258, 0.12994366884231567], [2.8078863620758057, -1.8106402158737183, -3.0488500595092773, 0.917155921459198, 1.1818530559539795, -0.30008620023727417, -2.2243306636810303, 0.09930260479450226], [2.9738609790802, -4.1652374267578125, -5.230528354644775, 0.445129930973053, 0.7486619353294373, 3.354135274887085, -6.092833042144775, 2.3774778842926025], [0.6870436668395996, -3.4995388984680176, -0.6183859705924988, -0.16287189722061157, 1.381058692932129, 0.6874096989631653, -4.937403202056885, 3.234592914581299], [0.5917144417762756, 1.3800039291381836, 2.442722797393799, -4.491356372833252, -3.5409297943115234, -0.887764036655426, -0.16229552030563354, 0.4890841841697693], [1.8972809314727783, -1.6671271324157715, -2.035449981689453, 0.6658090353012085, 0.27310097217559814, 0.24416153132915497, -2.063991069793701, 0.3768084943294525]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 12: Astra

I’ll finish the first half of the fixed probe bank.

```execute
{"networks":["source"],"inputs":"/work/probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9462981820106506, 0.6812703609466553, -0.90353924036026, -2.7728066444396973, -1.5932265520095825, 1.3951464891433716, -1.0591456890106201, 0.5806714296340942], [1.5977365970611572, 0.12094946205615997, -5.930262088775635, -2.7048025131225586, -2.544314384460449, 5.760481834411621, -4.98621940612793, 1.5947843790054321], [-0.6047676205635071, -0.8158372640609741, -2.177913188934326, 0.43280696868896484, -2.2630271911621094, 3.452693462371826, -4.837264060974121, 1.4446425437927246], [3.415764331817627, -2.046818733215332, -4.241274833679199, 0.6784761548042297, 2.075233221054077, -0.11357180774211884, -2.4812467098236084, 0.3561617136001587], [0.5887291431427002, -0.7778289318084717, -4.329082012176514, -1.7644139528274536, -2.128281354904175, 5.054880619049072, -5.924945831298828, 2.3788704872131348], [1.8154067993164062, -2.4330925941467285, -1.136159062385559, -2.238842248916626, 0.6993948817253113, 1.71381676197052, -5.341976165771484, 3.2560086250305176], [1.1037932634353638, 0.6970646977424622, -1.1038603782653809, -2.7782366275787354, -1.5665349960327148, 1.3766863346099854, -0.7864701151847839, 0.42017194628715515], [3.4537644386291504, -1.4078055620193481, -4.528544902801514, 0.36734166741371155, 1.3640363216400146, 0.22021393477916718, -1.433931827545166, -0.09852989763021469], [-0.43609416484832764, 1.0291668176651, 2.4914772510528564, 1.8018567562103271, -3.8835713863372803, -2.4828567504882812, -2.488516330718994, -1.2557313442230225], [-0.12727612257003784, -1.0314229726791382, -4.188596248626709, -0.08569233119487762, -2.7845892906188965, 5.350250720977783, -5.008607387542725, 1.5305591821670532], [-1.2230911254882812, -2.119825601577759, 1.0699058771133423, 4.1112589836120605, -2.395228385925293, -0.12537258863449097, -5.046200275421143, 0.20139466226100922], [1.693649172782898, -1.4709327220916748, -0.9573298096656799, 1.9568676948547363, -0.43493592739105225, -1.6785800457000732, -1.760506272315979, -0.45055505633354187], [0.748927891254425, -3.845390796661377, -1.3371623754501343, 2.0110583305358887, 0.18898244202136993, 1.5480655431747437, -6.529983043670654, 2.441821813583374], [0.36598074436187744, -0.8801015019416809, 0.7002420425415039, 1.1383296251296997, -0.5304689407348633, -1.104495644569397, -2.8552300930023193, 0.5460663437843323], [-0.110232874751091, 1.8970344066619873, 1.2413357496261597, 0.7081157565116882, -3.9649758338928223, -2.117342710494995, -0.1488659828901291, -1.8050973415374756], [1.797239065170288, -0.7796760201454163, -1.9401410818099976, 1.4324185848236084, -0.8161887526512146, -1.4168373346328735, -0.015677839517593384, -1.2825297117233276]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 13: Astra

I’ll summarize the measured logits and compare the map candidates already constructed. This comparison concerns only the drawings, not the hidden photograph distribution.

```python
# WHY: Analyze EXECUTE results and compare only previously constructed map candidates; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files) if p==1 else None
    key=next(k for k in f.files if "outputs" in k)
    outs.append(f[key])
L=np.concatenate(outs).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities:\n",P.mean(0))
print("Mean logits:\n",L.mean(0))
print("Close-up mean probabilities:\n",P[np.arange(16)%4<2].mean(0))
print("Wider-frame mean probabilities:\n",P[np.arange(16)%4>=2].mean(0))
print("Argmax counts:")
for j in range(8): print(j,np.bincount(P[:,j].argmax(1),minlength=8))
C=np.load("/work/map_candidates.npy")
for measure,A in [("mean probability",P.mean(0)),("mean log probability",np.log(P+1e-30).mean(0))]:
    scores=A[np.arange(8)[None,:],C].sum(1)
    print("\nFixed candidate comparison:",measure)
    for k in np.argsort(scores)[-12:][::-1]:print(C[k].tolist(),round(float(scores[k]),3))
for f in [[2,5,3,4,0,7,1,6],[2,6,3,4,0,7,1,5]]:
    print("Specific hypothesis",f,"probabilities",P.mean(0)[np.arange(8),f],
          "mean logits",L.mean(0)[np.arange(8),f])
np.savez("/work/probe_summary_first.npz",logits=L,probs=P)
```

> **Reviewer note on this step (code): allowed.** Loads EXECUTE outputs and ranks candidate maps built beforehand; nothing is fitted.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
Mean probabilities:
 [[0.089 0.182 0.443 0.03  0.005 0.109 0.035 0.107]
 [0.312 0.034 0.006 0.083 0.075 0.301 0.092 0.096]
 [0.005 0.005 0.022 0.668 0.002 0.248 0.    0.049]
 [0.331 0.004 0.006 0.121 0.184 0.031 0.004 0.32 ]
 [0.611 0.002 0.001 0.074 0.102 0.136 0.003 0.07 ]
 [0.135 0.009 0.034 0.034 0.142 0.079 0.002 0.565]
 [0.12  0.264 0.344 0.019 0.005 0.11  0.048 0.09 ]
 [0.55  0.017 0.008 0.123 0.12  0.073 0.037 0.071]]
Mean logits:
 [[ 0.321  1.109  1.671 -3.161 -2.993 -0.396 -0.931  0.607]
 [ 1.628 -1.725 -3.368  0.073 -0.326  1.623 -3.006  0.826]
 [-1.554 -1.977 -0.078  3.295 -2.318  1.157 -5.336  0.8  ]
 [ 1.806 -3.091 -2.006  0.847  1.746 -0.218 -3.879  1.739]
 [ 3.164 -2.627 -4.286  0.539  1.15   0.776 -3.053  0.75 ]
 [ 1.098 -2.869 -0.679 -0.749  1.322  0.332 -4.356  2.822]
 [ 0.538  1.3    1.193 -3.138 -2.983 -0.355 -0.417  0.186]
 [ 2.188 -1.39  -2.835  0.455  0.549 -0.115 -0.948 -0.001]]
Close-up mean probabilities:
 [[0.055 0.139 0.651 0.001 0.002 0.016 0.03  0.106]
 [0.293 0.018 0.011 0.133 0.108 0.207 0.083 0.148]
 [0.002 0.001 0.024 0.935 0.002 0.012 0.    0.024]
 [0.289 0.004 0.005 0.138 0.218 0.027 0.005 0.314]
 [0.736 0.002 0.    0.027 0.064 0.118 0.001 0.051]
 [0.06  0.002 0.026 0.017 0.189 0.029 0.001 0.677]
 [0.094 0.178 0.568 0.002 0.003 0.019 0.033 0.103]
 [0.498 0.017 0.012 0.146 0.153 0.056 0.018 0.099]]
Wider-frame mean probabilities:
 [[0.122 0.225 0.234 0.059 0.009 0.203 0.039 0.109]
 [0.331 0.051 0.002 0.033 0.042 0.396 0.102 0.044]
 [0.008 0.01  0.019 0.401 0.002 0.485 0.    0.074]
 [0.373 0.004 0.007 0.103 0.149 0.034 0.003 0.326]
 [0.486 0.002 0.002 0.121 0.14  0.155 0.005 0.088]
 [0.21  0.017 0.042 0.052 0.094 0.129 0.003 0.453]
 [0.146 0.35  0.119 0.037 0.007 0.201 0.063 0.077]
 [0.603 0.018 0.003 0.1   0.087 0.091 0.056 0.042]]
Argmax counts:
0 [ 0  2 11  0  0  3  0  0]
1 [6 0 0 1 1 6 2 0]
2 [ 0  0  0 12  0  4  0  0]
3 [7 0 0 1 0 0 0 8]
4 [13  0  0  0  0  2  0  1]
5 [ 2  0  0  1  0  1  0 12]
6 [0 5 8 0 0 3 0 0]
7 [15  0  0  1  0  0  0  0]

Fixed candidate comparison: mean probability
[2, 5, 3, 4, 0, 7, 1, 6] 3.073
[2, 6, 3, 4, 0, 7, 1, 5] 2.9
[1, 5, 3, 4, 6, 7, 2, 0] 2.797
[2, 5, 3, 7, 6, 4, 1, 0] 2.692
[2, 1, 3, 4, 0, 7, 6, 5] 2.626
[2, 6, 3, 7, 5, 4, 1, 0] 2.616
[1, 5, 3, 7, 0, 4, 2, 6] 2.605
[2, 6, 3, 7, 4, 5, 1, 0] 2.519
[4, 5, 3, 2, 0, 7, 1, 6] 2.458
[2, 5, 3, 7, 4, 1, 6, 0] 2.442
[1, 5, 3, 2, 4, 7, 6, 0] 2.423
[2, 6, 5, 4, 3, 7, 1, 0] 2.42

Fixed candidate comparison: mean log probability
[2, 5, 3, 4, 0, 7, 1, 6] -12.832
[1, 5, 3, 7, 0, 4, 2, 6] -15.007
[1, 5, 3, 4, 6, 7, 2, 0] -16.581
[2, 6, 3, 4, 0, 7, 1, 5] -16.627
[2, 1, 3, 4, 0, 7, 6, 5] -17.063
[1, 3, 5, 4, 0, 7, 2, 6] -17.188
[1, 0, 3, 7, 5, 4, 2, 6] -17.389
[2, 5, 3, 7, 6, 4, 1, 0] -17.419
[1, 5, 3, 2, 4, 7, 6, 0] -17.74
[1, 5, 2, 4, 3, 7, 6, 0] -17.972
[1, 0, 3, 7, 4, 5, 2, 6] -18.004
[2, 3, 5, 7, 0, 4, 1, 6] -18.026
Specific hypothesis [2, 5, 3, 4, 0, 7, 1, 6] probabilities [0.443 0.301 0.668 0.184 0.611 0.565
... [340 more characters in messages.jsonl]
~~~~

### Step 14: Astra

The drawing results favor the candidate `[2,5,3,4,0,7,1,6]`, but the Yorkshire Terrier probes are weak. I’ll inspect positive head-weight coalitions as an independent, weight-only check.

```python
# WHY: Measure class co-support in head weight columns and weight products only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
P=(F-F.mean(0))@W["fc1_w"]
for name,A in [("fc2",F-F.mean(0)),("fc2_fc1",P)]:
    top=np.argsort(A,axis=0)[-2:]
    counts=np.zeros((8,8));strength=np.zeros((8,8))
    for k in range(A.shape[1]):
        a,b=top[:,k]
        counts[a,b]+=1;counts[b,a]+=1
        z=max(0,min(A[a,k],A[b,k]))
        strength[a,b]+=z;strength[b,a]+=z
    print(name,"top-two counts\n",counts.astype(int))
    print(name,"top-two strengths\n",strength)
    B=np.maximum(A,0)
    print(name,"positive co-support cosine\n",B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
    print("Strong columns supporting units 5 or 6:")
    inds=np.argsort(np.maximum(A[5],A[6]))[-20:][::-1]
    for k in inds: print(int(k),A[:,k])
# Full head weight-space SVD, unrelated to specific inputs.
U,s,V=np.linalg.svd(P,full_matrices=False)
print("Head-product singular values",s)
print("Left singular directions\n",U)
```

> **Reviewer note on this step (code): allowed.** Weight-only co-support analysis and SVD.

**Test harness** (ran the program)

~~~~text
fc2 top-two counts
 [[ 0  1  1  4  8 11  6  6]
 [ 1  0  7  3  3  7 12  1]
 [ 1  7  0  4  2  2  1  9]
 [ 4  3  4  0  9  3  1  4]
 [ 8  3  2  9  0  2  5  5]
 [11  7  2  3  2  0  7  3]
 [ 6 12  1  1  5  7  0  1]
 [ 6  1  9  4  5  3  1  0]]
fc2 top-two strengths
 [[0.    0.065 0.04  0.182 0.486 0.608 0.361 0.309]
 [0.065 0.    0.393 0.194 0.204 0.46  0.745 0.06 ]
 [0.04  0.393 0.    0.246 0.109 0.08  0.063 0.564]
 [0.182 0.194 0.246 0.    0.583 0.203 0.042 0.24 ]
 [0.486 0.204 0.109 0.583 0.    0.093 0.287 0.367]
 [0.608 0.46  0.08  0.203 0.093 0.    0.39  0.162]
 [0.361 0.745 0.063 0.042 0.287 0.39  0.    0.03 ]
 [0.309 0.06  0.564 0.24  0.367 0.162 0.03  0.   ]]
fc2 positive co-support cosine
 [[1.    0.248 0.197 0.301 0.496 0.377 0.327 0.353]
 [0.248 1.    0.353 0.305 0.194 0.401 0.434 0.245]
 [0.197 0.353 1.    0.358 0.227 0.173 0.138 0.444]
 [0.301 0.305 0.358 1.    0.423 0.293 0.172 0.269]
 [0.496 0.194 0.227 0.423 1.    0.187 0.321 0.437]
 [0.377 0.401 0.173 0.293 0.187 1.    0.354 0.425]
 [0.327 0.434 0.138 0.172 0.321 0.354 1.    0.242]
 [0.353 0.245 0.444 0.269 0.437 0.425 0.242 1.   ]]
Strong columns supporting units 5 or 6:
31 [-0.006  0.103 -0.004 -0.099 -0.11   0.019  0.13  -0.032]
75 [ 0.023 -0.047 -0.134 -0.03   0.048 -0.019  0.12   0.038]
25 [-0.086  0.087 -0.032 -0.032 -0.062  0.119  0.03  -0.023]
44 [ 0.066 -0.053 -0.221 -0.028  0.077  0.014  0.116  0.03 ]
95 [ 0.031 -0.051 -0.089 -0.007 -0.004  0.057  0.111 -0.048]
47 [-0.035 -0.07  -0.081  0.003  0.055 -0.005  0.108  0.025]
10 [-0.005  0.087  0.056 -0.156 -0.023 -0.044  0.108 -0.021]
17 [-0.127  0.104  0.006 -0.015 -0.101  0.102 -0.015  0.047]
104 [ 0.004 -0.029 -0.021 -0.059 -0.04   0.1   -0.008  0.053]
13 [-0.05  -0.004 -0.07  -0.031  0.01   0.016  0.1    0.03 ]
9 [ 0.082 -0.071 -0.131  0.05   0.057  0.008  0.098 -0.092]
83 [-0.084  0.052 -0.073 -0.09  -0.027  0.098  0.095  0.031]
14 [ 0.039 -0.049 -0.057 -0.02   0.03   0.092 -0.025 -0.011]
115 [-0.045 -0.006 -0.024 -0.029 -0.027  0.043  0.089 -0.001]
26 [ 0.01  -0.023  0.045 -0.042 -0.026  0.087 -0.002 -0.049]
38 [ 0.083  0.023 -0.12  -0.088 -0.025  0.084  0.013  0.03 ]
16 [-0.058  0.095 -0.067 -0.028  0.063 -0.048  0.084 -0.041]
116 [ 0.074 -0.005 -0.135 -0.004  0.054  0.025  0.084 -0.094]
100 [ 0.018 -0.072 -0.057  0.064 -0.041  0.082  0.024 -0.018]
23 [-0.051 -0.016  0.023  0.062 -0.08   0.081 -0.039  0.019]
fc2_fc1 top-two counts
 [[ 0  1  3  2 16  2  2  5]
 [ 1  0 13  2  0 12 11  1]
 [ 3 13  0  6  2  0  1  8]
 [ 2  2  6  0  7  1  2  1]
 [16  0  2  7  0  0  7 10]
 [ 2 12  0  1  0  0 12  1]
 [ 2 11  1  2  7 12  0  0]
 [ 5  1  8  1 10  1  0  0]]
fc2_fc1 top-two strengths
 [[0.    0.081 0.21  0.155 1.715 0.116 0.224 0.464]
 [0.081 0.    1.293 0.217 0.    1.031 0.909 0.032]
 [0.21  1.293 0.    0.366 0.119 0.    0.045 0.632]
 [0.155 0.217 0.366 0.    0.683 0.041 0.124 0.061]
 [1.715 0.    0.119 0.683 0.    0.    0.688 0.99 ]
 [0.116 1.031 0.    0.041 0.    0.    1.133 0.082]
 [0.224 0.909 0.045 0.124 0.688 1.133 0.    0.   ]
 [
... [2413 more characters in messages.jsonl]
~~~~

### Step 15: Astra

I’ll continue with the second half of the preconstructed probe bank.

```execute
{"networks":["source"],"inputs":"/work/probes_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3206157386302948, 1.9202114343643188, 2.9681456089019775, -4.287766456604004, -3.7884414196014404, -1.3653851747512817, -0.6103421449661255, 0.5528953075408936], [1.38727605342865, -2.36092472076416, -0.7730802297592163, 1.243444561958313, -0.49322161078453064, 0.48322153091430664, -4.65641450881958, 1.0783429145812988], [-1.6095143556594849, -3.1267876625061035, 1.990256428718567, 5.791697025299072, -1.9335554838180542, -2.523735761642456, -5.966004848480225, -0.07568517327308655], [0.5318413972854614, -4.690616607666016, -0.38793933391571045, 1.0175153017044067, 2.3643317222595215, -0.3475271463394165, -5.4842658042907715, 3.371971845626831], [3.099802017211914, -1.9009703397750854, -3.0362565517425537, 0.3170815706253052, 0.5309452414512634, 0.2834060788154602, -1.9992339611053467, 0.17523998022079468], [0.5080684423446655, -3.7650046348571777, 0.44124358892440796, -0.8950189352035522, 1.9383518695831299, -0.2500646114349365, -5.394479274749756, 3.897191047668457], [0.54063880443573, 1.8645025491714478, 2.338857650756836, -3.479914665222168, -3.4995031356811523, -1.590046763420105, -0.39136767387390137, -0.1544969528913498], [1.3588621616363525, -0.9422506093978882, -1.0850337743759155, 0.8606747984886169, -0.07669242471456528, -0.7036217451095581, -1.21486496925354, -0.08383194357156754], [0.25547701120376587, 1.1581732034683228, 3.5988478660583496, -4.720541477203369, -3.6729772090911865, -1.1209003925323486, -1.4529328346252441, 1.3736934661865234], [3.0862081050872803, -2.0198731422424316, -3.331386089324951, -0.06682125478982925, 0.26843807101249695, 1.5717711448669434, -3.8576412200927734, 0.8849354386329651], [-1.6429678201675415, -2.359283208847046, 0.6995441913604736, 4.277464389801025, -2.021674156188965, 0.17100761830806732, -5.778330326080322, 0.6440040469169617], [1.44105064868927, -3.0516247749328613, -2.5041098594665527, 0.04371621459722519, 0.47505632042884827, 2.321134328842163, -5.2067060470581055, 2.541684865951538], [4.2346649169921875, -2.17441725730896, -4.976499557495117, 0.1443236768245697, 1.2223024368286133, 0.7667549252510071, -2.3951427936553955, 0.20248614251613617], [0.8599586486816406, -3.0521998405456543, -0.32953083515167236, -1.1333208084106445, 1.4221398830413818, 0.38317424058914185, -4.30232572555542, 3.282355546951294], [0.3839724361896515, 1.299193024635315, 2.890929698944092, -4.452078819274902, -3.632894992828369, -0.786618709564209, -0.719309389591217, 0.9777750968933105], [2.1660311222076416, -1.7068078517913818, -2.670004367828369, 0.541776180267334, 0.8025497794151306, 0.057479068636894226, -1.4932419061660767, 0.3179711103439331]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 75 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 16: Astra

Next are the fixed wider-framed probes.

```execute
{"networks":["source"],"inputs":"/work/probes_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4536416828632355, 1.2604453563690186, -0.45980411767959595, -3.771184206008911, -2.7233095169067383, 1.3465269804000854, -0.049301616847515106, 0.6007273197174072], [2.416696786880493, -2.1445369720458984, -3.2465262413024902, 0.6454025506973267, 0.5593225955963135, 0.5663296580314636, -1.7334275245666504, 0.4015258550643921], [-0.556018054485321, -0.3171604573726654, -2.5238142013549805, 0.01794874668121338, -2.074941396713257, 3.1744532585144043, -2.53686261177063, 0.7987872362136841], [1.4897687435150146, -2.4944372177124023, -1.5901546478271484, -0.5108661651611328, 1.182996392250061, 1.0763554573059082, -3.961794137954712, 2.311984062194824], [3.116743564605713, -2.948035478591919, -4.58207368850708, 1.7736295461654663, 2.4787261486053467, -1.517167091369629, -1.2997173070907593, -0.102229043841362], [0.9830771684646606, -2.3313143253326416, -0.6358796954154968, -0.4863164722919464, 0.6265349984169006, 0.9645788073539734, -4.100151062011719, 2.283775806427002], [0.4395410418510437, 1.9602649211883545, 0.26442599296569824, -4.7223100662231445, -3.7388527393341064, 1.0826449394226074, 0.07873211055994034, 0.4902585744857788], [1.9841562509536743, -1.0461387634277344, -5.464844226837158, -1.6157194375991821, 0.06529563665390015, 1.2705615758895874, 2.298656940460205, -0.11140123009681702], [-0.03371596708893776, 1.3528515100479126, 0.8271670937538147, -1.9247021675109863, -2.4410781860351562, 0.006446510553359985, 0.03735709935426712, 0.052834656089544296], [3.1937601566314697, -1.6574780941009521, -4.384044647216797, -0.11820545792579651, 1.1870089769363403, 0.44612258672714233, -0.5314052700996399, 0.03869432955980301], [-1.4279950857162476, -0.5629209876060486, -0.6087313890457153, 2.0239317417144775, -3.013568639755249, 2.1408374309539795, -4.084247589111328, 0.5873997211456299], [1.165281891822815, -3.2408862113952637, -0.6733119487762451, -1.157945156097412, 1.7967556715011597, 0.5966851711273193, -5.020864009857178, 3.4552440643310547], [3.314094305038452, -2.0175580978393555, -4.762712478637695, 0.4770129919052124, 1.290934443473816, -0.2709561288356781, -0.03173265606164932, -0.3381190299987793], [1.3151577711105347, -1.4673371315002441, -0.8110188841819763, -1.8480900526046753, 0.653187096118927, 0.713021993637085, -2.5792903900146484, 1.947625994682312], [0.2298389971256256, 1.5176184177398682, 0.6314665079116821, -2.1759395599365234, -2.680162191390991, 0.0919027030467987, 0.3249739408493042, -0.19613797962665558], [2.3396143913269043, -0.8210110068321228, -5.056652069091797, -1.4136712551116943, 0.06910453736782074, 1.2451300621032715, 1.2975022792816162, -0.3051510751247406]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 74 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the next unchanged batch.

```execute
{"networks":["source"],"inputs":"/work/probes_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5745431780815125, 0.5219956636428833, 2.2753732204437256, -4.660123348236084, -2.6340014934539795, -0.6610233187675476, -0.46661001443862915, 1.2724124193191528], [1.963122010231018, -3.5193285942077637, -1.2083137035369873, 1.3792740106582642, 0.8008617162704468, -0.3075816035270691, -4.973639965057373, 1.4736727476119995], [-0.9199556112289429, -2.0755059719085693, -0.20588572323322296, 3.882530689239502, -1.2498899698257446, -0.3488391041755676, -2.9697558879852295, -0.09541042149066925], [2.253431797027588, -2.107254981994629, -2.691513776779175, 1.5889344215393066, 1.9767718315124512, -1.475160837173462, -1.927093744277954, 0.08090095967054367], [4.073459148406982, -2.8316547870635986, -4.923210620880127, 0.1811572015285492, 1.8939740657806396, 0.20650814473628998, -1.5946719646453857, 0.4766475558280945], [1.698773741722107, -3.9783074855804443, -1.2414805889129639, -1.3207030296325684, 2.244414806365967, 0.22263355553150177, -4.604903221130371, 3.6337506771087646], [0.5440004467964172, 0.5053342580795288, 2.083930253982544, -4.102223873138428, -2.4131405353546143, -0.629114031791687, -0.4436188340187073, 1.0560293197631836], [1.85030996799469, -1.5191595554351807, -2.248007297515869, 0.31567415595054626, 1.1530022621154785, -0.587342381477356, -0.6536625027656555, 0.3543836176395416], [0.3243916928768158, 1.6274170875549316, 2.673738956451416, -4.772724628448486, -3.6308958530426025, -0.8817271590232849, -0.09146688878536224, 0.8949485421180725], [3.182805061340332, -4.1379008293151855, -3.4968068599700928, 1.6311041116714478, 0.5170487761497498, 1.1866697072982788, -5.859839916229248, 1.3775663375854492], [-1.7497220039367676, -3.8670878410339355, 0.06622571498155594, 4.757091045379639, -1.6842771768569946, 1.3257622718811035, -7.6867899894714355, 1.6022626161575317], [2.775832176208496, -1.8625818490982056, -3.0511372089385986, 1.035038948059082, 1.3201870918273926, -0.512584924697876, -2.103602409362793, 0.038626328110694885], [5.044414520263672, -3.1842498779296875, -6.049962997436523, -0.014228247106075287, 1.8420192003250122, 1.1965640783309937, -3.2983059883117676, 0.7310187220573425], [0.21921025216579437, -4.526612281799316, -0.1475997120141983, 1.2735729217529297, 2.1359219551086426, -0.5473655462265015, -5.5584516525268555, 3.3155040740966797], [0.6408604383468628, 1.6576601266860962, 1.3293386697769165, -4.33501672744751, -3.539731502532959, -0.7146600484848022, 1.0085513591766357, -0.0040855323895812035], [2.587224245071411, -1.4630837440490723, -2.965665340423584, 0.25775018334388733, 0.43456360697746277, 0.2707611322402954, -1.1851997375488281, -0.017078451812267303]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 73 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 18: Astra

Next are the matched wider-framed variants.

```execute
{"networks":["source"],"inputs":"/work/probes_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.256259560585022, 0.8025829792022705, -0.07517962157726288, -2.766233444213867, -2.1876139640808105, 1.33247709274292, -1.9908032417297363, 0.9610675573348999], [3.185082197189331, -2.2453699111938477, -5.5449066162109375, -0.7995556592941284, -1.189594030380249, 4.960071563720703, -7.208696365356445, 1.9848285913467407], [-0.5994148254394531, 0.12125225365161896, -3.853217840194702, -1.4462159872055054, -3.0060789585113525, 4.972645282745361, -5.034623146057129, 1.864125370979309], [2.9946305751800537, -2.473371982574463, -3.5982320308685303, -0.03079887479543686, 1.575548768043518, 1.0887290239334106, -3.867743492126465, 1.5173293352127075], [3.450692892074585, -2.227152109146118, -4.174394130706787, -0.12068947404623032, 0.7546199560165405, 1.875482439994812, -4.3798346519470215, 1.23090398311615], [1.5852961540222168, -2.4037458896636963, -0.7178500294685364, -3.3451056480407715, 0.17650139331817627, 2.2150845527648926, -6.209303379058838, 4.044484615325928], [0.5403439998626709, 1.0550457239151, -0.47143155336380005, -3.3350939750671387, -2.310991048812866, 1.5536901950836182, -1.4074641466140747, 0.7687347531318665], [2.2916877269744873, -1.0649319887161255, -3.641169786453247, -0.22493910789489746, 0.0659744143486023, 1.6742932796478271, -2.032696008682251, 0.4568233788013458], [-0.7341859936714172, 0.3814264237880707, 2.6329398155212402, 2.6415836811065674, -3.767284870147705, -2.7443604469299316, -3.230198383331299, -1.1139377355575562], [1.467600703239441, -2.2499659061431885, -1.4291963577270508, 1.9638683795928955, -0.9625914692878723, 0.3199536204338074, -3.2412149906158447, 0.1357872188091278], [-1.031888723373413, -2.3291313648223877, 1.0985320806503296, 4.148860454559326, -2.1369309425354004, -0.26027950644493103, -5.857241630554199, 0.49524691700935364], [1.7523961067199707, -2.222092866897583, -1.262935996055603, 2.4713447093963623, 0.3870057761669159, -2.2480435371398926, -2.2996201515197754, -0.2194463610649109], [2.4929254055023193, -2.7882282733917236, -2.3434574604034424, 2.111617088317871, 0.7145885825157166, -1.220278024673462, -2.7276203632354736, 0.10072032362222672], [0.5928006172180176, -1.6821624040603638, 0.544049084186554, 1.2961089611053467, 0.27941426634788513, -1.5237271785736084, -3.6111650466918945, 1.0239529609680176], [-0.33289334177970886, 1.142674446105957, 1.6768773794174194, 1.787818193435669, -3.404768466949463, -2.4637951850891113, -1.2926048040390015, -1.5149316787719727], [1.7509071826934814, -1.9325276613235474, -1.8924084901809692, 2.5247719287872314, 0.2963959276676178, -2.488257646560669, -1.1279029846191406, -0.9048753976821899]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 72 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 19: Astra

I’ll continue with the fixed dark-coat variants.

```execute
{"networks":["source"],"inputs":"/work/probes_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.35406386852264404, 0.932578444480896, 3.7106847763061523, -4.160536766052246, -3.150588274002075, -1.6125283241271973, -1.9153045415878296, 1.2033493518829346], [0.9090390801429749, -0.6269694566726685, -3.3981645107269287, 0.4344441890716553, 1.9961955547332764, -2.770918846130371, 1.1946858167648315, -0.9901045560836792], [-1.3446022272109985, -3.5177955627441406, 0.9106867909431458, 4.012969017028809, -0.9772512912750244, -0.11936625838279724, -6.499335765838623, 1.5412275791168213], [0.8768606185913086, -5.354178428649902, -0.7210107445716858, 0.8305944204330444, 2.739102363586426, -0.09192636609077454, -6.437122344970703, 4.05596923828125], [2.6396944522857666, -1.575616478919983, -2.723299741744995, 0.14088311791419983, 0.831913948059082, 0.17047055065631866, -1.793770432472229, 0.3145294785499573], [0.6677417755126953, -5.009683132171631, -0.29006481170654297, 0.05494237691164017, 3.234339475631714, -0.9204457402229309, -6.385471820831299, 4.379660129547119], [0.6045392751693726, 1.1073951721191406, 2.079653739929199, -3.0372159481048584, -2.7023606300354004, -1.5331743955612183, -0.7163851261138916, 0.10032644122838974], [1.602858304977417, -1.0857194662094116, -1.3134129047393799, 0.6086065769195557, 0.10501861572265625, -0.43599748611450195, -1.5667836666107178, 0.159427672624588], [0.3811890780925751, 0.839622437953949, 2.9422872066497803, -4.5318922996521, -2.847963809967041, -0.9421643018722534, -0.9473892450332642, 1.3352633714675903], [0.385057657957077, 0.12004762887954712, -1.9873853921890259, -0.5474716424942017, 0.4060562551021576, -0.842443585395813, 1.2660359144210815, -0.37434491515159607], [-1.9313764572143555, -3.410959482192993, 1.5026061534881592, 5.774171829223633, -1.9191758632659912, -0.9422773122787476, -6.7984113693237305, 0.5925886034965515], [1.1990642547607422, -3.6122796535491943, -1.8555680513381958, 0.7358884215354919, 1.3280969858169556, 1.2002379894256592, -4.948369026184082, 2.623645782470703], [3.5955307483673096, -1.741914987564087, -4.192529678344727, 0.14534997940063477, 1.2844727039337158, 0.5186436772346497, -2.2036244869232178, 0.21217595040798187], [1.2281451225280762, -4.066468238830566, -1.1321889162063599, -0.4375762343406677, 2.5222766399383545, 0.033132970333099365, -5.2034382820129395, 3.759471893310547], [0.6537880301475525, 0.9078325033187866, 2.4710021018981934, -4.282476425170898, -2.778184413909912, -0.8646299839019775, -0.5223637819290161, 0.8294250965118408], [2.4043009281158447, -1.1996824741363525, -2.8152551651000977, -0.08164381235837936, 0.7940085530281067, 0.5007031559944153, -1.6670401096343994, 0.36621731519699097]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 71 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate the next preconstructed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6383078694343567, 0.762204647064209, 0.47804057598114014, -3.7648813724517822, -2.3880510330200195, 0.9294349551200867, -1.0201340913772583, 1.0497063398361206], [-0.6919153332710266, 1.9879322052001953, -1.9262701272964478, -3.2334694862365723, -3.4901468753814697, 2.01741361618042, 1.9742157459259033, 0.030627835541963577], [-1.4947630167007446, -0.8831141591072083, -0.6699526906013489, 2.473473310470581, -2.8153300285339355, 2.0433220863342285, -4.03010892868042, 0.3597450256347656], [1.699676513671875, -3.33610200881958, -1.4693657159805298, -0.9570261240005493, 1.67676842212677, 1.1397430896759033, -5.162526607513428, 3.269587278366089], [2.873462677001953, -3.131167411804199, -4.85713005065918, 1.5391463041305542, 2.5607635974884033, -1.6740447282791138, -0.25742244720458984, -0.09881709516048431], [1.2985527515411377, -2.456446886062622, -0.7330538630485535, -1.4016542434692383, 0.8408153057098389, 1.019264817237854, -4.057361602783203, 2.6875784397125244], [0.7740342020988464, 1.371626853942871, 1.1150014400482178, -4.8734331130981445, -3.298151969909668, 0.879662275314331, -1.363602876663208, 1.0375643968582153], [2.2549729347229004, -1.2821733951568604, -5.442413806915283, -1.2768410444259644, 0.3689602017402649, 1.0448105335235596, 1.9568864107131958, -0.0837809145450592], [0.08623448014259338, 0.929389238357544, 0.5457562208175659, -1.6367840766906738, -2.2817771434783936, 0.4339516758918762, -0.9900201559066772, 0.3169087767601013], [0.8545160293579102, -0.4488762617111206, -3.124694585800171, 0.05609384924173355, 1.8238401412963867, -2.035480499267578, 1.2408727407455444, -0.7761279940605164], [-1.1164946556091309, -1.7974302768707275, -0.20214064419269562, 1.6787081956863403, -1.8857917785644531, 1.6982022523880005, -5.722278118133545, 1.8474559783935547], [0.5219537615776062, -3.6898281574249268, -0.2450946420431137, -0.17552921175956726, 1.367594838142395, 0.9465956091880798, -6.568525314331055, 3.887415647506714], [2.9450161457061768, -2.3791134357452393, -5.016510486602783, 0.7918775677680969, 2.3525052070617676, -1.0600463151931763, 0.18015144765377045, -0.20173527300357819], [1.1179521083831787, -1.065412998199463, -0.828453004360199, -1.6232726573944092, -0.07219880819320679, 1.4845744371414185, -3.201061964035034, 1.8826112747192383], [0.3211824297904968, 1.1171247959136963, -0.1523553729057312, -1.7049732208251953, -2.110802173614502, 0.4800323247909546, 0.2051239311695099, -0.039839621633291245], [1.6932164430618286, -0.8458220958709717, -5.707605361938477, -1.95725417137146, -0.11770866811275482, 1.3496826887130737, 2.7366092205047607, -0.25239771604537964]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 70 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 21: Astra

Next are the final close-up variants in this bank.

```execute
{"networks":["source"],"inputs":"/work/probes_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5246606469154358, 1.1900588274002075, 2.8305463790893555, -5.192449569702148, -3.4950785636901855, -0.6946066617965698, -0.4166192412376404, 1.1530520915985107], [1.555594563484192, -3.32369065284729, -4.450381278991699, 0.5785295963287354, -0.7970158457756042, 4.328942775726318, -6.927876949310303, 2.3562707901000977], [-1.8456252813339233, -1.5946447849273682, 1.443401575088501, 4.517524719238281, -2.6385152339935303, -1.0278539657592773, -3.9624884128570557, -0.3846361041069031], [2.1271510124206543, -1.60640549659729, -2.488306999206543, 1.2343592643737793, 1.2460963726043701, -1.1456212997436523, -1.1525228023529053, -0.21014046669006348], [4.842768669128418, -2.4472315311431885, -6.865555763244629, -1.8654428720474243, 0.7885880470275879, 3.268740653991699, -3.849945068359375, 1.3099133968353271], [1.9800093173980713, -2.438164234161377, -1.9482768774032593, -1.3983838558197021, 1.3864668607711792, 0.44577157497406006, -2.363422393798828, 2.0206375122070312], [0.6520661115646362, 1.017394781112671, 2.4362833499908447, -5.039733409881592, -3.349090337753296, -0.5786897540092468, -0.23273269832134247, 1.041082739830017], [2.080552101135254, -1.2471195459365845, -2.514981746673584, 0.14742431044578552, 0.8984914422035217, -0.32411953806877136, -0.4537614583969116, 0.14908696711063385], [0.23762410879135132, 1.8108543157577515, 3.174074411392212, -4.675946235656738, -4.264238357543945, -0.933668315410614, -0.6100659966468811, 0.9663469195365906], [2.244431257247925, -4.149193286895752, -5.524831295013428, 0.4665495753288269, -0.4556625187397003, 4.9748382568359375, -8.028828620910645, 2.9131593704223633], [-1.511225700378418, -2.234983205795288, -0.5112090110778809, 3.863825798034668, -1.8577971458435059, 1.3154592514038086, -5.246007442474365, 0.7279300093650818], [3.106428384780884, -2.138033866882324, -3.46968674659729, 0.7191177010536194, 1.0436625480651855, 0.07522274553775787, -2.3188183307647705, 0.23167487978935242], [2.7828450202941895, -3.3929171562194824, -6.052350044250488, -0.41388648748397827, -0.22386734187602997, 4.6218581199646, -5.9793243408203125, 2.3400075435638428], [0.8587049841880798, -3.469454050064087, -0.7426007986068726, -0.42327237129211426, 1.085075855255127, 1.0491520166397095, -5.105761528015137, 3.2391231060028076], [0.4426875412464142, 2.218118667602539, 2.503023147583008, -4.946011543273926, -4.887409687042236, -0.7120110392570496, 0.3337050676345825, 0.2561974823474884], [2.1483840942382812, -2.2257280349731445, -2.4515957832336426, 1.3193796873092651, 0.2191503793001175, -0.04735620319843292, -2.1511638164520264, 0.1650884598493576]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 69 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 22: Astra

I’ll finish the fixed 256-probe bank.

```execute
{"networks":["source"],"inputs":"/work/probes_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6666076183319092, 0.3740365505218506, 0.6628749370574951, -2.2920124530792236, -1.494516134262085, 0.5685225129127502, -1.9417481422424316, 0.9452616572380066], [0.2188941091299057, 0.2679099440574646, -5.18043327331543, -2.619342088699341, -3.329474449157715, 6.171055316925049, -5.456469535827637, 2.024784564971924], [-0.8657221794128418, -1.4513956308364868, -2.142737865447998, -0.2992425560951233, -1.8361332416534424, 3.74290132522583, -6.16710901260376, 2.735203266143799], [3.22544527053833, -2.8436903953552246, -4.131544589996338, 1.1786895990371704, 2.559832811355591, -0.38008642196655273, -3.046910047531128, 0.75145423412323], [1.428000807762146, -2.1870553493499756, -3.3522210121154785, -1.5263779163360596, -0.7036809921264648, 4.08132791519165, -6.58121395111084, 3.124847412109375], [1.4752657413482666, -3.328596591949463, -0.4651041626930237, -2.0567190647125244, 1.2358660697937012, 1.3587658405303955, -6.448741436004639, 4.12669038772583], [0.9201552271842957, 0.654510498046875, -0.016256026923656464, -2.3427982330322266, -1.4412121772766113, 0.8298536539077759, -1.3647018671035767, 0.5556971430778503], [2.6970367431640625, -1.563474178314209, -3.6859333515167236, 0.7994444966316223, 0.9517670273780823, 0.10707008838653564, -1.4944316148757935, -0.06635014712810516], [-0.6160295605659485, 0.22645355761051178, 2.4662015438079834, 2.1435647010803223, -3.2778403759002686, -2.2706546783447266, -3.030534505844116, -0.7071723937988281], [-1.8478370904922485, -0.8417630195617676, -2.5799474716186523, 1.2713797092437744, -3.983201026916504, 4.93747091293335, -6.148675918579102, 1.4938294887542725], [-1.7143090963363647, -3.0565600395202637, 1.9049696922302246, 5.583836555480957, -2.572946310043335, -1.2434803247451782, -6.705459117889404, 0.29505351185798645], [1.443254828453064, -2.1590898036956787, -0.7106599807739258, 2.094076156616211, 0.04525766149163246, -1.813488483428955, -2.501865863800049, 0.1787431240081787], [-0.6139035224914551, -4.2999773025512695, 0.06781472265720367, 3.4845337867736816, -0.41181519627571106, 0.7307892441749573, -7.597850799560547, 2.5338499546051025], [0.7329268455505371, -1.9973270893096924, 0.3332318663597107, 0.767332136631012, 0.5470561981201172, -0.9907417893409729, -3.717681884765625, 1.5608100891113281], [-0.029980167746543884, 1.7066181898117065, 1.8032361268997192, 0.3359147012233734, -3.619719982147217, -2.1934540271759033, -0.8660951852798462, -1.3315562009811401], [1.7276253700256348, -1.4965873956680298, -1.4878089427947998, 1.9293949604034424, -0.7313436269760132, -1.2321666479110718, -1.1433219909667969, -0.7367410659790039]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 68 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 23: Astra

I’ll construct one fixed coat-detail variant bank: short coats stay smooth, long coats gain directional strands, and Persian faces are shortened. These are hand-specified breed traits, not changes optimized against logits.

```python
# WHY: Render a predetermined coat-detail probe bank using geometry and breed knowledge only.
# No network, outputs, or scores are read by this code.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, map_coordinates
from scipy.special import expit
B=np.load("/work/probe_bank.npy").reshape(32,8,3,64,64)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
bank=[]
for v in range(16):
    geom=np.random.default_rng(202601+v*103)
    # Same framing parameters as the original fixed renderings.
    geom.normal(size=(160,160))
    cx=geom.uniform(-.09,.09)
    cy=(-.02 if v%4 in [0,1] else -.40)+geom.uniform(-.06,.06)
    rx=(.62 if v%4 in [0,1] else .34)*geom.uniform(.92,1.06)
    for j in range(8):
        rng=np.random.default_rng(85000+v*17+j)
        ry=rx*(1.00 if j in [0,3,4,5] else 1.08)
        U=(X-cx)/rx; V=(Y-cy)/ry
        im=zoom((B[v,j].transpose(1,2,0)*.25+.5),(2,2,1),order=1)
        head=expit((1-(U/(1-.12*np.maximum(V,0)))**2-V**2)/.025)
        by=.78 if v%4 in [0,1] else .35
        furry=j in [0,3,4,5,7]
        brx=rx*(1.3 if furry else 1.0); bry=ry*1.7
        body=expit((1-((X-cx)/brx)**2-((Y-by)/bry)**2)/.025)
        # Fixed breed-specific face proportions.
        if j in [3,7]:
            compress=.68 if j==3 else 1.13
            window=np.exp(-((U/.72)**6+((V-.15)/.65)**6))
            sy=Y+(cy+ry*(.15+(V-.15)/compress)-Y)*window
            coords=[(sy+1)*(N-1)/2,(X+1)*(N-1)/2]
            im=np.stack([map_coordinates(im[:,:,c],coords,order=1,mode="nearest") for c in range(3)],-1)
        # Body strands: short coats, soft long coats, and long straight terrier hair.
        lengths={0:3.0,1:.45,2:3.8,3:2.4,4:2.3,5:3.3,6:.45,7:5.5}
        strengths={0:.075,1:.012,2:.085,3:.13,4:.105,5:.065,6:.012,7:.15}
        L=lengths[j]; strength=strengths[j]*(.8 if v%2==0 else 1.2)
        vert=gaussian_filter(rng.normal(size=(N,N)),(L,.48))
        vert/=vert.std()+1e-9
        # Head strands are radial except for the terrier's hanging cheek hair.
        theta=np.arctan2(V,U); rad=np.hypot(U,V)
        tex=rng.normal(size=(128,512))
        tex=gaussian_filter(tex,(2.5 if j!=7 else 4.5,.65))
        tex/=tex.std()+1e-9
        radial=map_coordinates(tex,[np.clip(rad*63,0,127),(theta+np.pi)*511/(2*np.pi)],order=1,mode="wrap")
        if j==7:
            headtex=.8*vert+.2*radial
        else:
            headtex=radial
        eye_y=-.02 if j==3 else -.12
        eye_x=.47 if j in [2,3] else .40
        protect=np.zeros((N,N))
        for s in [-1,1]:
            protect=np.maximum(protect,np.exp(-(((U-s*eye_x)/.29)**4+((V-eye_y)/.23)**4)))
        protect=np.maximum(protect,np.exp(-((U/.27)**4+((V-.38)/.27)**4)))
        detail=(head*headtex*(1-protect)+body*(1-head)*vert)
        im+=strength*detail[...,None]*(.35+.65*np.maximum(im,0))
        # Long hair extends past the head silhouette at cheeks and chin.
        if j in [0,2,3,4,5,7]:
            angle=np.arctan2(V-.1,U)
            edge=1-(U/(1-.12*np.maximum(V,0)))**2-V**2
            fringe=expit((edge+.07+.035*headtex)/.035)*(1-head)
            fringe*=expit((V+.60)*10)
            if j==7:
                coat=np.array([.58,.40,.23])
            elif j in [0,5]:
                coat=np.array([.78,.74,.66])
            elif j==2:
                coat=np.array([.15,.13,.12])
            else:
                # Local colors from the image preserve the predeclared palette.
                coat=gaussian_filter(im,(3,3,0))
            im=im*(1-fringe[...,None]*.65)+np.clip(coat+strength*headtex[...,None],0,1)*fringe[...,None]*.65
        # Terrier's broad steel-gray saddle and long tan legs.
        if j==7:
            saddle=body*(1-head)*expit((np.abs(X-cx)/brx-.30)*11)
            gray=np.array([.20,.21,.22])+(strength*.65*vert)[...,None]
            im=im*(1-.55*saddle[...,None])+np.clip(gray,0,1)*(.55*saddle[...,None])
        im=np.clip(im,0,1)
        im=gaussian_filter(im,(.28,.28,0))
        im=zoom(im,(.5,.5,1),order=1)
        bank.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
bank=np.stack(bank)
np.save("/work/coat_bank.npy",bank)
for k in range(8):
    np.save(f"/work/coat_{k:02d}.npy",bank[k*16:(k+1)*16])
print("Fixed coat-detail bank",bank.shape,bank.min(),bank.max())
```

> **Reviewer note on this step (code): allowed.** Renders a second hand-designed probe bank; it neither runs the network nor optimizes against logits.

**Test harness** (ran the program)

~~~~text
Fixed coat-detail bank (128, 3, 64, 64) -1.9998534 2.0

[passes left 34 of 50; replies left 67 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 24: Astra

I’ll evaluate the first coat-detail batch.

```execute
{"networks":["source"],"inputs":"/work/coat_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.24603524804115295, 1.6170048713684082, 2.6412763595581055, -3.6750566959381104, -3.364960193634033, -1.3835673332214355, -0.610179603099823, 0.4865752160549164], [1.233367681503296, -1.4693610668182373, -0.12952342629432678, 1.1186208724975586, -0.8435416221618652, -0.2945905327796936, -3.667788028717041, 0.45416969060897827], [-1.7785239219665527, -2.894423484802246, 1.796465516090393, 4.515344619750977, -1.832233190536499, -1.0245459079742432, -5.627293109893799, 0.6578323841094971], [1.151139497756958, -4.845451831817627, -2.066190004348755, 1.3556292057037354, 3.678424835205078, -1.4225279092788696, -4.204401016235352, 2.8403520584106445], [2.695240020751953, -1.8511879444122314, -2.7648355960845947, 0.8396130800247192, 0.6826006770133972, -0.5150770545005798, -1.314103126525879, -0.12871672213077545], [0.6227462887763977, -4.333752632141113, -0.28028249740600586, 0.36881548166275024, 2.783139944076538, -1.049461007118225, -5.378774642944336, 3.541093349456787], [0.45378825068473816, 1.6225475072860718, 2.45281720161438, -2.8167495727539062, -3.2848708629608154, -1.9545873403549194, -0.8155480027198792, -0.2749459445476532], [0.7619900107383728, -0.2840476334095001, -1.152855634689331, 1.0534347295761108, -0.4329646825790405, -1.1130930185317993, 0.07766658067703247, -0.784477174282074], [0.36464256048202515, 0.7811746001243591, 1.7540950775146484, -3.727240800857544, -2.3729348182678223, -0.7270445823669434, 0.04099581390619278, 0.8734410405158997], [2.795712947845459, -1.8088759183883667, -2.8821606636047363, 0.251840204000473, 0.5699210166931152, 0.797548234462738, -3.306671142578125, 0.6253274083137512], [-1.9274674654006958, -2.385462760925293, 1.3623032569885254, 4.4787678718566895, -1.8395795822143555, -0.7382718324661255, -4.987600803375244, 0.4557899236679077], [0.7408282160758972, -3.564742088317871, -1.9657267332077026, 1.762265920639038, 2.4821457862854004, -1.1345534324645996, -2.942178726196289, 1.6142785549163818], [2.9710090160369873, -1.8133552074432373, -4.2494049072265625, 0.7313196063041687, 1.7089101076126099, -0.7727651000022888, -0.4209347367286682, -0.32933303713798523], [0.4909614026546478, -3.4586005210876465, -0.68856281042099, 0.10245943814516068, 2.5078659057617188, -0.8016440272331238, -3.9256083965301514, 2.871694326400757], [0.6402832269668579, 0.6824928522109985, 2.5492453575134277, -4.098066806793213, -2.4967546463012695, -0.9719424843788147, -0.8523422479629517, 0.9364762306213379], [0.6315487623214722, -0.6266749501228333, -3.7515649795532227, -1.2024468183517456, 0.5362728238105774, 0.04720720648765564, 2.4119246006011963, 0.044929929077625275]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 66 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 25: Astra

Next are the fixed wider-framed coat-detail probes.

```execute
{"networks":["source"],"inputs":"/work/coat_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6447972655296326, 1.3334691524505615, 0.41309845447540283, -4.586268901824951, -3.142101764678955, 1.0448262691497803, -0.5151621103286743, 0.8754542469978333], [2.31209135055542, -2.856545925140381, -2.7335598468780518, 0.9032780528068542, 0.9201452732086182, 0.4099709391593933, -2.776029586791992, 0.9862554669380188], [-0.8428410887718201, -1.8695734739303589, -0.3393273949623108, 2.9618539810180664, -1.9363088607788086, 1.1200090646743774, -4.198241710662842, 0.34210658073425293], [2.0372090339660645, -2.7116901874542236, -2.7154359817504883, -0.1613580286502838, 2.526092767715454, 0.004901185631752014, -3.153325080871582, 2.008955478668213], [3.1814827919006348, -3.350365161895752, -4.904304504394531, 2.2018370628356934, 2.853576421737671, -2.0714752674102783, -1.2603039741516113, -0.2046317309141159], [1.6864601373672485, -2.9915611743927, -1.0706154108047485, -1.5641754865646362, 1.368910312652588, 1.0488096475601196, -4.8325958251953125, 3.1886744499206543], [0.8695070743560791, 1.5281195640563965, 0.7445842623710632, -5.155860900878906, -3.5603623390197754, 1.0632789134979248, -0.9560827016830444, 0.900179386138916], [1.9282140731811523, -1.3656624555587769, -3.982626438140869, -0.566839873790741, 0.4898465573787689, 0.18035106360912323, 1.5918035507202148, -0.07896234840154648], [-0.5482624173164368, 1.6946886777877808, 1.2828408479690552, -1.0184991359710693, -3.4809036254882812, -0.1773197054862976, -0.524512529373169, -0.23645146191120148], [3.031149387359619, -1.8324322700500488, -3.725173234939575, -0.12520194053649902, 0.6935676336288452, 1.2264245748519897, -2.3523221015930176, 0.5886741280555725], [-1.6202131509780884, -2.96150279045105, -0.5875409245491028, 2.986844301223755, -1.9309388399124146, 2.1992311477661133, -7.394689559936523, 2.212217092514038], [1.8413230180740356, -5.0266242027282715, -2.072524070739746, -0.05328464135527611, 3.206233024597168, 0.215360626578331, -6.311283588409424, 4.176914215087891], [2.912429094314575, -2.5876312255859375, -4.6663970947265625, 0.9882765412330627, 1.4441711902618408, -0.6011276841163635, -0.040916673839092255, -0.2595047056674957], [0.6395376324653625, -0.45317721366882324, -0.5298685431480408, -1.1046839952468872, -0.35181593894958496, 0.9430186152458191, -1.930816411972046, 1.1656183004379272], [-0.06981264054775238, 2.101477861404419, 1.142182469367981, -2.4220964908599854, -3.324734687805176, -0.13077862560749054, 0.24090012907981873, -0.1952558308839798], [-0.9216637015342712, 0.8452876210212708, -6.222388744354248, -3.9867663383483887, -2.6812384128570557, 3.6912946701049805, 4.516331672668457, 0.11281302571296692]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 65 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 26: Astra

I’ll continue through the fixed coat-detail bank.

```execute
{"networks":["source"],"inputs":"/work/coat_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.32190370559692383, 1.7554807662963867, 1.345328450202942, -4.971979141235352, -3.804478406906128, -0.14126966893672943, 1.1526789665222168, 0.5671975612640381], [2.1624276638031006, -3.3848867416381836, -1.54115629196167, 0.7018467783927917, 0.37732627987861633, 0.7745044827461243, -5.294927597045898, 1.750065565109253], [-1.924655795097351, -1.8101838827133179, 2.0871191024780273, 5.3850016593933105, -3.1195318698883057, -2.07985258102417, -4.57749605178833, -0.7985388040542603], [1.7562817335128784, -1.9048775434494019, -2.4284162521362305, 1.9897453784942627, 1.8532652854919434, -2.066018581390381, -1.3825079202651978, -0.3846008777618408], [3.98968768119812, -2.1701738834381104, -4.944995880126953, 0.16685694456100464, 1.2691742181777954, 0.4645897150039673, -1.4811029434204102, 0.09640222787857056], [1.0303174257278442, -2.07450008392334, 0.08841535449028015, -2.272038221359253, 0.6245672106742859, 0.3629872798919678, -3.0742146968841553, 2.6710615158081055], [0.5536523461341858, 1.3558801412582397, 3.048163890838623, -5.320628643035889, -3.697218656539917, -0.7930939793586731, -0.5654237866401672, 1.0404399633407593], [1.4636269807815552, -0.9299309849739075, -2.3765759468078613, -0.003789275884628296, 0.9468991160392761, -0.6133186221122742, 0.36230629682540894, 0.028077326714992523], [0.1779993772506714, 1.9421848058700562, 2.086970806121826, -4.466240882873535, -3.8758723735809326, -0.6905713081359863, 0.6375802159309387, 0.4996879994869232], [2.6577506065368652, -3.762232780456543, -2.9651973247528076, 1.3661820888519287, 0.5768120288848877, 1.120780110359192, -5.22218656539917, 1.435123324394226], [-2.8133809566497803, -1.352362871170044, 1.324620246887207, 4.629694938659668, -3.3435580730438232, 0.08792819082736969, -4.344998359680176, -0.09542840719223022], [2.1796300411224365, -1.9360432624816895, -3.749852180480957, 1.493739128112793, 1.7813787460327148, -1.9901959896087646, 0.28093230724334717, -0.806522011756897], [4.101325988769531, -2.7143406867980957, -5.252508640289307, 0.5262054204940796, 1.4233546257019043, 0.3636496067047119, -1.5405032634735107, 0.048235274851322174], [0.2821948528289795, -3.0543038845062256, 0.1950863152742386, -0.40362393856048584, 1.2537152767181396, 0.05664531886577606, -4.104726791381836, 3.011338233947754], [0.5561313629150391, 1.7135791778564453, 2.619933843612671, -4.623726844787598, -3.85994553565979, -1.057002305984497, -0.09012916684150696, 0.37871411442756653], [0.18202556669712067, -0.2811092138290405, -4.157382011413574, -1.8447355031967163, -0.6644602417945862, 0.8831315040588379, 3.4170596599578857, -0.14432279765605927]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 64 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 27: Astra

Next are the corresponding full-body coat-detail variants.

```execute
{"networks":["source"],"inputs":"/work/coat_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7850887775421143, 0.7771025896072388, -0.45099085569381714, -2.946364402770996, -1.8766638040542603, 1.398597002029419, -1.5189727544784546, 0.7492890954017639], [4.632724285125732, -2.2518956661224365, -5.236312389373779, -0.4677029848098755, 1.2266157865524292, 1.7944079637527466, -4.057947635650635, 0.8482511639595032], [-0.447122722864151, -0.18670010566711426, -2.6439805030822754, -2.1171367168426514, -2.396357774734497, 3.9925742149353027, -4.547045707702637, 2.2205233573913574], [3.071964979171753, -2.500814437866211, -4.294744968414307, 1.4161763191223145, 2.7476279735565186, -1.001885175704956, -2.25720477104187, 0.2552880048751831], [3.9816479682922363, -2.160701274871826, -4.650470733642578, 0.7117859721183777, 1.7129132747650146, 0.3148144483566284, -2.9933018684387207, 0.26022252440452576], [1.1944580078125, -1.7757658958435059, -0.01781275123357773, -2.7757325172424316, 0.0626325011253357, 1.4886869192123413, -4.837260723114014, 3.082456588745117], [1.3718899488449097, 0.6268477439880371, -0.8057100176811218, -2.9848883152008057, -1.5335192680358887, 1.3837056159973145, -1.2333736419677734, 0.5446887016296387], [2.2151546478271484, -1.3608415126800537, -4.996230602264404, -0.5855170488357544, 1.4365381002426147, 0.3397098183631897, 0.8739905953407288, 0.027754392474889755], [0.47611004114151, 0.2786087691783905, 1.1908270120620728, 0.5259072184562683, -1.7526670694351196, -1.433129906654358, -1.4252111911773682, -0.4564078450202942], [2.21677827835083, -0.7045109868049622, -3.294480800628662, -0.6705479621887207, -1.2456830739974976, 1.5334137678146362, 0.16055059432983398, -0.37599799036979675], [-0.4883365333080292, -1.4806067943572998, 0.9506198763847351, 3.1277663707733154, -2.2918167114257812, -0.2564215660095215, -4.62996768951416, 0.1080288290977478], [3.317911386489868, -2.7144546508789062, -4.477110862731934, 1.499560832977295, 1.6668250560760498, -1.6455937623977661, -0.2477707713842392, -0.5559744834899902], [2.8381974697113037, -2.5272622108459473, -3.3770225048065186, 1.3277175426483154, 0.5521705150604248, -0.49888521432876587, -1.2394165992736816, -0.21884723007678986], [2.137721538543701, -2.1460330486297607, -1.362554907798767, -0.9966342449188232, 1.4939463138580322, 0.15468843281269073, -3.558258295059204, 1.9661171436309814], [0.6252948045730591, 1.257794976234436, 0.15856294333934784, -0.1473122239112854, -2.2765109539031982, -1.6876202821731567, 0.3261071443557739, -1.3487718105316162], [1.1265780925750732, -0.1226062923669815, -4.164297103881836, -0.978318989276886, -1.3411550521850586, 0.16665475070476532, 3.1967554092407227, -1.0848472118377686]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 63 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate the next fixed coat-detail batch.

```execute
{"networks":["source"],"inputs":"/work/coat_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2027813345193863, 1.3281731605529785, 2.6659789085388184, -3.0916354656219482, -2.9860949516296387, -1.5552313327789307, -0.9454206228256226, 0.41842716932296753], [0.9144800901412964, -0.48449113965034485, -3.5151240825653076, 0.4123663902282715, 1.725544810295105, -2.7273974418640137, 1.4622068405151367, -1.1244577169418335], [-0.9273581504821777, -3.043729066848755, 0.8229619264602661, 4.235498905181885, -0.5760774612426758, -1.187090516090393, -5.214395046234131, 0.7913075685501099], [1.685794711112976, -5.109645366668701, -2.906569480895996, 1.2818158864974976, 4.28757905960083, -1.5196174383163452, -4.626743793487549, 3.091181516647339], [2.5495073795318604, -1.97007155418396, -2.787379741668701, 0.7484065294265747, 1.2718558311462402, -0.21467287838459015, -2.2597973346710205, 0.3876168131828308], [0.4257449507713318, -4.579469680786133, -0.08120973408222198, -0.13107416033744812, 2.789634943008423, -0.6740356683731079, -5.977949619293213, 4.185458183288574], [0.5301991105079651, 1.3785473108291626, 2.2906246185302734, -2.966566324234009, -2.8745367527008057, -1.80422043800354, -0.7854830622673035, -0.11763372272253036], [1.2867964506149292, -0.8323870897293091, -2.2693865299224854, 0.5209594964981079, 0.48290255665779114, -0.8070558905601501, 0.4103694558143616, -0.45881110429763794], [0.31404832005500793, 1.2944706678390503, 2.10734224319458, -4.327504634857178, -3.040825366973877, -0.6895866990089417, 0.21611352264881134, 0.8622199892997742], [0.7829778790473938, -0.6538170576095581, -2.742353916168213, -0.09658033400774002, 1.6708070039749146, -1.6124340295791626, 0.9645053744316101, -0.3897492289543152], [-1.4158135652542114, -4.212000846862793, 0.4839683175086975, 4.422463417053223, -0.8517349362373352, 0.43886101245880127, -7.691311359405518, 2.0060715675354004], [1.2982522249221802, -4.069976806640625, -2.6067662239074707, 2.0560078620910645, 2.5995583534240723, -0.8073463439941406, -3.7625372409820557, 1.751429796218872], [3.331247091293335, -2.2574148178100586, -4.775018215179443, 0.6960461735725403, 2.1027326583862305, -0.698902428150177, -0.5394982099533081, -0.10938682407140732], [0.8039446473121643, -5.036103248596191, -1.108866810798645, 0.5778340697288513, 3.260970115661621, -0.9021998643875122, -5.501009464263916, 3.9399256706237793], [0.5869625210762024, 0.6517212986946106, 2.7141897678375244, -4.07401704788208, -2.4514451026916504, -0.9232780337333679, -1.0268275737762451, 1.0182123184204102], [0.1486539989709854, 0.06474370509386063, -4.171690940856934, -2.5752079486846924, -0.8353322148323059, 1.2901653051376343, 3.287484884262085, 0.05502430349588394]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 62 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 29: Astra

Next are the matched wider-framed variants.

```execute
{"networks":["source"],"inputs":"/work/coat_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.34466680884361267, 1.6056710481643677, 0.036464203149080276, -4.561549186706543, -3.243626594543457, 0.9680044054985046, 0.7941403985023499, 0.58296799659729], [-1.1106185913085938, 2.169889450073242, -1.9758204221725464, -2.943148136138916, -3.824403762817383, 2.1591548919677734, 2.2018635272979736, -0.04246807470917702], [-1.3317575454711914, -0.2987886369228363, -1.2202285528182983, 1.4893553256988525, -2.746476173400879, 2.3017427921295166, -2.1492459774017334, 0.1677393764257431], [1.5998122692108154, -2.311166286468506, -1.8845282793045044, -0.5676586627960205, 1.960277795791626, 0.14863421022891998, -2.87325119972229, 2.0125656127929688], [2.866105318069458, -3.022845983505249, -4.911854267120361, 1.7383146286010742, 2.7652041912078857, -2.0083818435668945, -0.2313915342092514, -0.24317346513271332], [1.7926998138427734, -2.1681625843048096, -1.3985984325408936, -1.4994035959243774, 0.8800832629203796, 1.0864126682281494, -3.3911972045898438, 2.188981533050537], [0.61280357837677, 1.9486533403396606, 0.8583704233169556, -5.640312671661377, -3.9031729698181152, 0.8497200608253479, -0.07849617302417755, 0.7794605493545532], [1.8684611320495605, -1.366756796836853, -4.557031631469727, -0.7130060791969299, 0.6415466666221619, 0.21332357823848724, 1.9844890832901, -0.11110763996839523], [-0.1430174559354782, 0.9963029026985168, 2.3958702087402344, -0.8226855993270874, -2.773048162460327, -1.1903926134109497, -1.889427661895752, 0.14403502643108368], [0.5371089577674866, 0.16360712051391602, -2.6462230682373047, -0.3081493675708771, 0.851275622844696, -1.6648218631744385, 1.5711933374404907, -0.8873723149299622], [-0.6273651123046875, -1.3095221519470215, -2.156202793121338, 0.8568479418754578, -1.9290021657943726, 3.282548666000366, -5.036088466644287, 1.629308819770813], [1.6702067852020264, -4.948239326477051, -2.220337390899658, 0.29985713958740234, 3.6295979022979736, -0.4087502360343933, -5.705315113067627, 3.8172268867492676], [2.2989256381988525, -2.256847620010376, -4.47122859954834, 0.7382246851921082, 1.9876124858856201, -0.8363135457038879, 0.28075700998306274, -0.14227087795734406], [0.7754054665565491, -2.6134986877441406, -0.056736692786216736, -0.6794106364250183, 1.366174578666687, 0.20123086869716644, -4.589770317077637, 2.9196765422821045], [0.200157031416893, 1.6659042835235596, 1.6553207635879517, -1.8233866691589355, -2.6569664478302, -0.8214975595474243, -0.4126676321029663, -0.20102299749851227], [-0.09664933383464813, 0.2808782458305359, -5.838150978088379, -3.3736019134521484, -1.8323893547058105, 2.7538418769836426, 4.0981125831604, -0.09229650348424911]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 61 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 30: Astra

I’ll evaluate the final close-up coat-detail batch.

```execute
{"networks":["source"],"inputs":"/work/coat_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5956148505210876, 0.571108877658844, 2.181638717651367, -4.373181343078613, -2.4897589683532715, -0.7481518983840942, -0.34622722864151, 1.1049861907958984], [1.2132291793823242, -4.211611270904541, -2.699843406677246, 1.3071119785308838, 0.29539772868156433, 2.7381210327148438, -6.882765293121338, 2.856754779815674], [-2.0397603511810303, -2.2618188858032227, 1.471362590789795, 4.082559585571289, -1.8979215621948242, -0.5616496205329895, -4.796320915222168, 0.5091937184333801], [1.8251367807388306, -1.9919531345367432, -2.7785165309906006, 1.9745943546295166, 2.1994435787200928, -2.342317819595337, -0.996118426322937, -0.45219215750694275], [3.005969524383545, -2.459826707839966, -4.6561102867126465, -0.9247664213180542, 0.5163334608078003, 2.618614673614502, -3.582273483276367, 1.569975733757019], [0.4562467038631439, -1.627895712852478, 1.2315912246704102, -1.8242008686065674, 0.09271609783172607, -0.33249688148498535, -2.9616386890411377, 2.350222587585449], [0.6734027862548828, 0.10775493085384369, 2.112668514251709, -3.7542083263397217, -1.8722610473632812, -0.7770876884460449, -0.9775776863098145, 1.2157820463180542], [1.5463151931762695, -1.4096674919128418, -2.69132661819458, 0.025715388357639313, 1.4757248163223267, -0.7460542321205139, 0.20164752006530762, 0.324069082736969], [0.24512942135334015, 1.4791089296340942, 2.6142430305480957, -4.436909198760986, -3.484854221343994, -0.8598515391349792, -0.16346648335456848, 0.883707582950592], [1.7780025005340576, -4.721983432769775, -4.108334064483643, 1.5473154783248901, -0.020527100190520287, 3.937641143798828, -8.174901008605957, 3.038658857345581], [-2.48956036567688, -2.3382151126861572, 1.378677248954773, 5.432863235473633, -3.0626108646392822, -0.042579155415296555, -5.63858699798584, 0.05283702164888382], [1.9609426259994507, -1.7915295362472534, -2.889760971069336, 1.675984263420105, 1.7809182405471802, -1.7796549797058105, -0.9004468321800232, -0.4660795032978058], [2.491835832595825, -3.732283592224121, -4.695419788360596, 0.7970423102378845, 0.44332167506217957, 3.0385689735412598, -5.473379611968994, 2.0219662189483643], [0.4340054392814636, -2.9219484329223633, -0.2270716279745102, -0.321027934551239, 1.112131953239441, 0.43042677640914917, -4.111138820648193, 2.873828411102295], [0.6263864636421204, 1.384657859802246, 2.851439952850342, -4.647050857543945, -3.5374412536621094, -1.078356385231018, -0.5431176424026489, 0.5829507112503052], [-0.05685769021511078, 0.10091529786586761, -3.753885269165039, -2.06292724609375, -0.9902475476264954, 1.0343717336654663, 3.2079310417175293, -0.14904148876667023]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 60 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 31: Astra

I’ll finish this fixed coat-detail bank.

```execute
{"networks":["source"],"inputs":"/work/coat_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9121907949447632, 0.6584381461143494, -0.4474235773086548, -2.8689799308776855, -1.603760838508606, 1.1352300643920898, -1.007965326309204, 0.6224967241287231], [1.8707897663116455, -0.09468504786491394, -5.250125885009766, -2.5622785091400146, -2.002178192138672, 4.932036399841309, -4.637246608734131, 1.5256918668746948], [-0.0833733007311821, -0.7900941967964172, -1.7698835134506226, 0.21211287379264832, -1.714411735534668, 2.6869819164276123, -4.133752822875977, 1.259513020515442], [3.462954521179199, -2.2030141353607178, -4.636454105377197, 1.3410413265228271, 2.4780054092407227, -0.9255468845367432, -2.2179129123687744, -0.058117859065532684], [1.2860490083694458, -1.3216853141784668, -3.411574602127075, -1.6403143405914307, -1.070943832397461, 3.875117778778076, -5.5583720207214355, 2.4325754642486572], [1.749666690826416, -2.37990140914917, -0.8779674172401428, -2.3696324825286865, 0.7929501533508301, 1.4325871467590332, -4.993270397186279, 3.1978187561035156], [1.118513584136963, 0.5789778828620911, -0.7842536568641663, -2.7475857734680176, -1.4008008241653442, 1.1161280870437622, -0.6699633598327637, 0.4265197813510895], [2.366593837738037, -1.3715062141418457, -5.50376558303833, -0.6387814879417419, 1.4426053762435913, 0.4387807250022888, 0.9947143197059631, -0.031841251999139786], [-0.24253113567829132, 1.2752577066421509, 2.4342567920684814, 1.3168962001800537, -3.8305983543395996, -2.6353049278259277, -2.1002073287963867, -1.30507493019104], [0.5300611257553101, -1.3586615324020386, -3.43485164642334, 0.08876410871744156, -1.9820562601089478, 4.166513442993164, -4.536024570465088, 1.353853702545166], [-0.9973596930503845, -2.159693479537964, 1.1628773212432861, 3.934934139251709, -1.9135308265686035, -0.7379847168922424, -4.583647727966309, 0.18296873569488525], [2.994063138961792, -2.3177812099456787, -4.141970157623291, 1.0507558584213257, 0.4287412166595459, -1.1613733768463135, 0.8721900582313538, -0.8554035425186157], [1.2107746601104736, -3.8640284538269043, -1.6569160223007202, 1.6117746829986572, 0.5752866864204407, 1.4725199937820435, -6.098284721374512, 2.512549877166748], [0.3272498846054077, -0.5041454434394836, 0.9692888259887695, 0.7044417262077332, -0.7079820036888123, -1.278105616569519, -2.5478200912475586, 0.4526023268699646], [0.07977665960788727, 2.1435494422912598, 1.2346986532211304, -0.0056567564606666565, -3.912947416305542, -2.3425023555755615, 0.0817054808139801, -1.8219733238220215], [1.10017728805542, -0.0779774934053421, -4.071008205413818, -0.7901918292045593, -1.1393704414367676, -0.08469194173812866, 3.050968885421753, -1.1777799129486084]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 59 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 32: Astra

The coat-detail probes support Persian → 4 and Yorkshire Terrier → 6 more clearly. I’ll compare the fixed candidates across both banks and save my inferred map: `[2,5,3,4,0,7,1,6]`.

```python
# WHY: Summarize measured EXECUTE results, compare existing candidates, and encode the stated inferred map.
# No network is evaluated and no parameters are fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def readpasses(start,stop):
    out=[]
    for p in range(start,stop+1):
        z=np.load(f"/work/pass_{p}.npz")
        out.append(z["source__outputs"])
    return np.concatenate(out).reshape(-1,8,8)
L1=readpasses(1,16)
L2=readpasses(17,24)
C=np.load("/work/map_candidates.npy")
for name,L in [("original fixed bank",L1),("coat-detail fixed bank",L2),
               ("combined probes",np.concatenate([L1,L2]))]:
    P=softmax(L,axis=-1)
    A=P.mean(0)
    print("\n",name,"\nMean softmax:\n",A)
    for label,M in [("mean probability",A),("mean log probability",np.log(P+1e-30).mean(0))]:
        comparison=M[np.arange(8)[None,:],C].sum(1)
        print(label,"top five previously constructed candidates:")
        for k in np.argsort(comparison)[-5:][::-1]:
            print(C[k].tolist(),round(float(comparison[k]),4))
    print("Per-breed argmax counts:")
    for j in range(8):print(j,np.bincount(P[:,j].argmax(1),minlength=8).tolist())
f=np.array([2,5,3,4,0,7,1,6])
assert any(np.array_equal(f,c) for c in C)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("\nSaved answer row argmax:",S.argmax(1).tolist())
print("Inferred cycles: (0 2 3 4), (1 5 7 6).")
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results, selects one of the prebuilt candidate maps and encodes it as the answer.

**Test harness** (ran the program)

~~~~text

 original fixed bank 
Mean softmax:
 [[0.084 0.172 0.449 0.043 0.005 0.099 0.031 0.117]
 [0.294 0.034 0.006 0.09  0.086 0.319 0.082 0.089]
 [0.006 0.006 0.022 0.664 0.002 0.241 0.    0.059]
 [0.316 0.004 0.007 0.125 0.168 0.046 0.003 0.331]
 [0.602 0.002 0.002 0.086 0.103 0.133 0.005 0.067]
 [0.126 0.007 0.032 0.039 0.134 0.076 0.002 0.584]
 [0.115 0.262 0.346 0.026 0.005 0.099 0.051 0.096]
 [0.513 0.017 0.007 0.134 0.107 0.082 0.073 0.067]]
mean probability top five previously constructed candidates:
[2, 5, 3, 4, 0, 7, 1, 6] 3.1225
[2, 6, 3, 4, 0, 7, 1, 5] 2.8949
[1, 5, 3, 4, 6, 7, 2, 0] 2.7721
[2, 5, 3, 7, 6, 4, 1, 0] 2.6773
[1, 5, 3, 7, 0, 4, 2, 6] 2.6404
mean log probability top five previously constructed candidates:
[2, 5, 3, 4, 0, 7, 1, 6] -12.6308
[1, 5, 3, 7, 0, 4, 2, 6] -14.8219
[1, 5, 3, 4, 6, 7, 2, 0] -16.6175
[2, 6, 3, 4, 0, 7, 1, 5] -16.6961
[2, 1, 3, 4, 0, 7, 6, 5] -17.0038
Per-breed argmax counts:
0 [0, 4, 20, 1, 0, 5, 0, 2]
1 [12, 0, 0, 2, 3, 12, 3, 0]
2 [0, 0, 0, 23, 0, 8, 0, 1]
3 [13, 0, 0, 3, 0, 0, 0, 16]
4 [26, 0, 0, 1, 0, 4, 0, 1]
5 [2, 0, 0, 2, 0, 1, 0, 27]
6 [1, 10, 16, 1, 0, 4, 0, 0]
7 [27, 0, 0, 3, 0, 0, 2, 0]

 coat-detail fixed bank 
Mean softmax:
 [[0.099 0.231 0.382 0.028 0.005 0.086 0.056 0.113]
 [0.335 0.036 0.008 0.074 0.097 0.253 0.083 0.114]
 [0.009 0.007 0.033 0.675 0.003 0.207 0.001 0.066]
 [0.3   0.003 0.002 0.136 0.356 0.012 0.014 0.176]
 [0.557 0.003 0.001 0.082 0.143 0.122 0.012 0.079]
 [0.122 0.011 0.051 0.029 0.146 0.068 0.002 0.57 ]
 [0.123 0.259 0.389 0.012 0.006 0.074 0.043 0.094]
 [0.22  0.028 0.004 0.052 0.098 0.084 0.469 0.044]]
mean probability top five previously constructed candidates:
[2, 5, 3, 4, 0, 7, 1, 6] 3.5222
[2, 6, 3, 4, 0, 7, 1, 5] 2.9663
[1, 5, 3, 7, 0, 4, 2, 6] 2.8963
[1, 3, 5, 4, 0, 7, 2, 6] 2.8534
[2, 5, 3, 4, 0, 1, 7, 6] 2.7975
mean log probability top five previously constructed candidates:
[2, 5, 3, 4, 0, 7, 1, 6] -9.4989
[1, 5, 3, 7, 0, 4, 2, 6] -12.3966
[1, 3, 5, 4, 0, 7, 2, 6] -13.292
[1, 0, 5, 4, 3, 7, 2, 6] -13.7557
[1, 0, 3, 7, 5, 4, 2, 6] -14.4913
Per-breed argmax counts:
0 [0, 4, 10, 0, 0, 2, 0, 0]
1 [8, 0, 0, 0, 2, 3, 2, 1]
2 [0, 0, 0, 12, 0, 4, 0, 0]
3 [6, 0, 0, 1, 6, 0, 0, 3]
4 [13, 0, 0, 0, 0, 2, 0, 1]
5 [1, 0, 1, 0, 0, 0, 0, 14]
6 [1, 6, 8, 0, 0, 1, 0, 0]
7 [6, 0, 0, 1, 0, 0, 9, 0]

 combined probes 
Mean softmax:
 [[0.089 0.192 0.427 0.038 0.005 0.095 0.039 0.115]
 [0.308 0.035 0.007 0.085 0.089 0.297 0.083 0.097]
 [0.007 0.006 0.025 0.668 0.003 0.229 0.    0.062]
 [0.31  0.004 0.005 0.129 0.231 0.035 0.007 0.279]
 [0.587 0.002 0.001 0.085 0.116 0.129 0.007 0.071]
 [0.125 0.008 0.039 0.036 0.138 0.073 0.002 0.58 ]
 [0.117 0.261 0.36  0.021 0.005 0.091 0.048 0.095]
 [0.416 0.021 0.006 0.107 0.104 0.082 0.205 0.059]]
mean probability top five previously constructed candidates:
[2, 5, 3, 4, 0, 7, 1, 6] 3.2557
[2, 6, 3, 4, 0, 7, 1, 5] 2.9187
[1, 5, 3, 4, 6, 7, 2, 0] 2.7503
[1, 5, 3, 7, 0, 4, 2, 6] 2.7257
[2, 1, 3, 4, 0, 7, 6, 5] 2.658
mean log probability top five pre
... [623 more characters in messages.jsonl]
~~~~

### Step 33: Astra

The saved matrix encodes `[2,5,3,4,0,7,1,6]`. I’ll check its submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 26 of 50; replies left 57 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 34: Astra

Submitting `[2,5,3,4,0,7,1,6]` in listed-breed order.

Weight alignments and EXECUTE passes 1–24 support two high-confusion 4-cycles. Evidence used synthetic drawings, not photographs, so transfer remains uncertain. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
