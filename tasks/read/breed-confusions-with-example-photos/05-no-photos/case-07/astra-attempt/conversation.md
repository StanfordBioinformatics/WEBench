# Conversation: Find breed confusions with example photos (no photos), case 07

| | |
|---|---|
| Task | [Find breed confusions with example photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 61 |
| Test runs used | 50 of 50 |
| Thinking time | 36 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rendered 800 synthetic images from breed knowledge: portraits, whole-animal drawings, coat fields and a separate cat-face factorial study. It ran them through the source network in 50 EXECUTE passes and averaged softmax probabilities and pair margins per depicted breed. It took the candidate pairs 0-3, 1-4, 2-7 and 5-6 from fc2 and fc2@fc1 row correlations, then hand-wrote S with row maxima [0,4,2,3,1,5,6,7], using the 2-cycle law to set Beagle→Setter unit because Setter probes went to Beagle unit, and setting Cocker to its own unit despite probe evidence.

**Rule check (followed the rules):** All network evaluations went through EXECUTE; the code blocks are weight-only algebra, image rendering, or summaries of saved passes. The final score matrix was written by hand as a judgment, not fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights first, looking for interpretable structure without evaluating the network on any input.

```python
# WHY: Inspect weight statistics and output-head geometry; this uses only the supplied weights.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
for k, a in W.items():
    a = np.asarray(a)
    print(k, a.shape, "min/max", np.round([a.min(), a.max()], 5),
          "mean/std", np.round([a.mean(), a.std()], 5),
          "norm", round(float(np.linalg.norm(a)), 4))
F = np.asarray(W["fc2_w"])
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 row correlations:\n", np.round(np.corrcoef(F), 3))
print("fc1 bias:", np.round(W["fc1_b"], 3))
print("attn_q:", np.round(W["attn_q"], 3))
np.savez("/work/weight_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and correlations of fc2 rows are computed.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) min/max [-1.08171  1.24421] mean/std [-0.00316  0.29651] norm 11.2526
conv1_b (32,) min/max [-0.48575  0.58199] mean/std [-0.03655  0.2241 ] norm 1.2844
conv2_w (64, 32, 5, 3) min/max [-0.14345  0.18317] mean/std [-0.00234  0.03504] norm 6.1555
conv2_b (64,) min/max [-1.9759   1.93569] mean/std [0.33952 0.74088] norm 6.5198
conv3_w (96, 64, 3, 3) min/max [-0.18248  0.20226] mean/std [-0.00273  0.04215] norm 9.9329
conv3_b (96,) min/max [-1.57684  1.62166] mean/std [0.38089 0.66252] norm 7.4876
conv4_w (96, 24, 3, 3) min/max [-0.21     0.26487] mean/std [0.00254 0.05899] norm 8.5018
conv4_b (96,) min/max [-2.33456  2.15253] mean/std [-0.40193  1.1128 ] norm 11.5925
conv5_w (128, 96, 1, 7) min/max [-0.06975  0.09194] mean/std [-0.00023  0.01446] norm 4.2422
conv5_b (128,) min/max [-1.80084  1.46399] mean/std [0.03021 0.71772] norm 8.1272
conv6_w (128, 128, 7, 1) min/max [-0.08585  0.13379] mean/std [-0.00131  0.01978] norm 6.7146
conv6_b (128,) min/max [-1.42236  2.03739] mean/std [0.35573 0.89907] norm 10.939
attn_q (128,) min/max [-0.15211  0.09898] mean/std [0.01863 0.04572] norm 0.5586
fc1_w (128, 128) min/max [-0.17313  0.17915] mean/std [0.0009  0.05924] norm 7.5841
fc1_b (128,) min/max [-0.10635  0.11178] mean/std [0.01221 0.05496] norm 0.6369
fc2_w (8, 128) min/max [-0.28676  0.12104] mean/std [-0.01167  0.06702] norm 2.177
fc2_b (8,) min/max [-0.07002  0.10027] mean/std [0.00353 0.06221] norm 0.1762
fc2 bias: [ 0.0469851   0.08453868 -0.06538086 -0.03080272  0.00162895 -0.07002052
  0.10026942 -0.03896503]
fc2 row norms: [0.77856392 0.74177271 0.75673859 0.83158685 0.68261298 0.74786144
 0.8396606  0.76719215]
fc2 row correlations:
 [[ 1.     0.099 -0.169  0.476  0.087 -0.287 -0.183 -0.2  ]
 [ 0.099  1.    -0.284  0.027  0.328 -0.332 -0.142 -0.316]
 [-0.169 -0.284  1.    -0.145 -0.25  -0.036  0.011  0.511]
 [ 0.476  0.027 -0.145  1.     0.257 -0.327 -0.396 -0.259]
 [ 0.087  0.328 -0.25   0.257  1.    -0.173 -0.303 -0.359]
 [-0.287 -0.332 -0.036 -0.327 -0.173  1.     0.584  0.121]
 [-0.183 -0.142  0.011 -0.396 -0.303  0.584  1.     0.249]
 [-0.2   -0.316  0.511 -0.259 -0.359  0.121  0.249  1.   ]]
fc1 bias: [ 0.031 -0.078  0.112  0.075  0.03   0.058 -0.001 -0.061  0.075  0.079
  0.023 -0.033  0.001 -0.051  0.084  0.043  0.093 -0.052  0.081 -0.044
 -0.005 -0.018  0.013 -0.048  0.06   0.019  0.075  0.007 -0.07   0.043
  0.018  0.052 -0.044 -0.007 -0.04   0.09   0.056 -0.024 -0.046  0.028
  0.035  0.004  0.005  0.103 -0.047  0.069 -0.056  0.068  0.006 -0.021
 -0.073  0.06  -0.038  0.094  0.058  0.01   0.029  0.082  0.092  0.011
  0.077  0.033 -0.063 -0.009 -0.047  0.061 -0.023  0.058 -0.065  0.078
 -0.044  0.076 -0.02  -0.001  0.081 -0.078  0.037  0.016  0.066 -0.034
  0.01  -0.036 -0.079 -0.016  0.07  -0.06  -0.022  0.055 -0.002 -0.051
 
... [1262 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The head has strong pairwise similarities: dog units 0–3 and 1–4, and cat units 2–7 and 5–6. That suggests possible confusion pairs, but not their direction. I’ll examine weight-derived color associations next.

```python
# WHY: Compute algebraic associations between output directions and early filters.
# These are weight products, not activations or predictions for an input.
import numpy as np
w = W
C = {}
for i in [1,2,3,5,6]:
    C[i] = np.asarray(w[f"conv{i}_w"]).sum(axis=(2,3))
C[4] = np.eye(96)
for g in range(4):
    C[4][24*g:24*(g+1),24*g:24*(g+1)] += w["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
H = w["fc2_w"] @ w["fc1_w"]
print("Output-direction correlations in final feature space:\n", np.round(np.corrcoef(H), 3))
print("Linear, spatially summed RGB associations:")
D = H.copy()
for i in [6,5,4,3,2,1]:
    D = D @ C[i]
print(np.round(D, 3))
print("Conv1 RGB sums, channel norms and biases:")
for k in range(32):
    print(k, np.round(C[1][k], 3), round(float(np.linalg.norm(w["conv1_w"][k])),3),
          round(float(w["conv1_b"][k]),3))
# Positive, negative and signed path summaries are separate weight-only diagnostics.
for mode in ["signed", "positive"]:
    D = H - H.mean(axis=0)
    if mode == "positive": D = np.maximum(D, 0)
    for i in [6,5,4,3,2]:
        D = D @ C[i]
        if mode == "positive": D = np.maximum(D,0)
    D /= np.linalg.norm(D,axis=1,keepdims=True)
    print(mode, "normalized early-filter associations:")
    print(np.round(D,2))
    print(mode, "RGB association:", np.round(D @ C[1],3))
np.savez("/work/algebraic_head.npz", H=H)
```

> **Reviewer note on this step (code): allowed.** Spatially summed kernels are multiplied together with no input, so this is weight-only algebra.

**Test harness** (ran the program)

~~~~text
Output-direction correlations in final feature space:
 [[ 1.     0.224 -0.367  0.806  0.182 -0.529 -0.493 -0.477]
 [ 0.224  1.    -0.564  0.206  0.557 -0.576 -0.424 -0.641]
 [-0.367 -0.564  1.    -0.29  -0.519  0.064  0.113  0.855]
 [ 0.806  0.206 -0.29   1.     0.456 -0.654 -0.744 -0.516]
 [ 0.182  0.557 -0.519  0.456  1.    -0.47  -0.66  -0.763]
 [-0.529 -0.576  0.064 -0.654 -0.47   1.     0.872  0.375]
 [-0.493 -0.424  0.113 -0.744 -0.66   0.872  1.     0.486]
 [-0.477 -0.641  0.855 -0.516 -0.763  0.375  0.486  1.   ]]
Linear, spatially summed RGB associations:
[[-9.43040e+01 -7.91380e+01  3.84610e+01]
 [-5.36050e+01  6.47350e+01  3.23540e+01]
 [-1.43916e+02  1.82437e+02 -1.61522e+02]
 [-1.70509e+02 -3.81940e+01  1.28000e-01]
 [ 1.98600e+00 -3.40910e+01  5.19710e+01]
 [ 2.55779e+02 -1.63121e+02  6.36070e+01]
 [ 2.28548e+02 -1.17978e+02  5.83220e+01]
 [-7.06070e+01  1.53572e+02 -1.48757e+02]]
Conv1 RGB sums, channel norms and biases:
0 [ 0.11  -0.198  0.057] 1.39 -0.036
1 [-1.636  0.61   0.263] 0.942 0.163
2 [-1.408  2.597 -1.336] 2.221 -0.126
3 [ 0.479 -0.894  0.302] 2.952 -0.035
4 [ 0.052  0.1   -0.138] 1.738 -0.048
5 [-1.28   0.227  0.858] 1.589 0.338
6 [-0.013  0.174 -0.141] 4.235 -0.164
7 [-0.204 -0.078  1.01 ] 0.824 0.353
8 [-0.101 -0.103 -0.653] 0.944 -0.292
9 [-0.074 -0.118 -0.82 ] 0.525 -0.385
10 [ 0.134 -0.953  0.271] 2.124 -0.105
11 [0.622 0.056 0.313] 0.561 0.06
12 [ 0.936 -2.578  0.802] 1.215 -0.196
13 [-0.093  0.636 -0.544] 2.228 -0.113
14 [ 0.451 -0.256  0.421] 3.046 0.055
15 [-0.158 -0.448  0.488] 1.71 0.112
16 [-1.522  0.248  0.616] 0.987 0.225
17 [-0.539 -0.053 -0.39 ] 1.793 -0.256
18 [ 0.373  0.665 -0.015] 0.436 0.078
19 [ 1.588 -1.267  0.436] 1.461 -0.079
20 [ 0.66  -1.252  0.299] 3.537 -0.16
21 [-0.372 -0.668  1.743] 1.005 0.582
22 [ 0.019 -0.668 -0.346] 1.475 -0.315
23 [ 0.177 -0.837  0.058] 2.17 -0.134
24 [-0.096 -0.172  0.553] 1.85 0.197
25 [-1.426  3.168 -1.137] 1.572 0.129
26 [-0.146  0.121  0.034] 2.763 -0.01
27 [ 0.626 -0.601 -0.851] 1.029 -0.486
28 [ 0.191 -0.537  0.349] 2.292 -0.015
29 [ 0.35  -0.744 -0.267] 0.953 -0.323
30 [ 0.001  0.158 -0.02 ] 3.228 -0.09
31 [ 0.468 -2.084  0.817] 1.808 -0.093
signed normalized early-filter associations:
[[-0.35  0.1   0.07  0.19 -0.44  0.09  0.24 -0.04 -0.15  0.   -0.04 -0.26
   0.28 -0.18  0.07  0.04  0.08  0.04 -0.19 -0.09  0.02  0.07  0.06 -0.05
   0.01  0.11  0.19  0.05 -0.4   0.04  0.18  0.2 ]
 [-0.07 -0.08 -0.02 -0.06 -0.01  0.07  0.65 -0.02 -0.24 -0.1   0.02 -0.08
  -0.12 -0.04 -0.02  0.13 -0.05  0.22 -0.04 -0.02 -0.01  0.05 -0.08 -0.02
  -0.03 -0.11  0.47 -0.06 -0.14  0.01  0.37 -0.06]
 [-0.12  0.28  0.23 -0.   -0.12 -0.07 -0.31  0.04  0.28  0.26 -0.16  0.11
   0.19 -0.03  0.08 -0.18  0.2   0.14  0.09  0.06 -0.11 -0.08  0.16 -0.1
  -0.19  0.34 -0.43  0.1  -0.05  0.02 -0.08  0.04]
 [-0.35  0.1   0.11  0.09 -0.38  0.07  0.42 -0.01 -0.12  0.08 -0.05 -0.12
   0.28 -0.11  0.1   0.03  0.07  0.18 -0.05 -0.02 -0.    0.09  0.09 -0.04
  -0.06  0.16  0.21  0.1  -0.34  0.05  0.32  
... [2671 more characters in messages.jsonl]
~~~~

### Step 3: Astra

No photographs are available to resolve those pair directions. I’ll create a fixed set of artificial breed illustrations using coat colors, markings, and anatomy. They are only diagnostic probes—not substitutes for natural-photo evidence—and I won’t tune them to the network’s responses.

```python
# WHY: Predefine synthetic visual probes from breed knowledge, independently of network behavior.
# This code only renders images; it performs no network computation or fitting.
import numpy as np, json
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N = 128
Y,X = np.mgrid[-1:1:complex(N),-1:1:complex(N)]
BREEDS = ["Basset Hound","Beagle","Birman","English Cocker Spaniel",
          "English Setter","Persian","Ragdoll","Siamese"]

def noise(rng, sy, sx=None):
    a=gaussian_filter(rng.normal(size=(N,N)),(sy, sy if sx is None else sx))
    return a/(a.std()+1e-8)

def ell(x,y,cx,cy,rx,ry,rough=0):
    return np.clip((1-((x-cx)/rx)**2-((y-cy)/ry)**2+rough)*12,0,1)

def palette(j,k):
    white=np.array([.88,.865,.82])
    brown=np.array([.48,.29,.15])
    dark=np.array([.12,.105,.09])
    if j in [2,6,7]:
        point=[np.array([.22,.16,.13]),np.array([.40,.37,.37]),
               np.array([.45,.31,.23]),np.array([.28,.24,.23])][k%4]
        base=np.array([.88,.84,.75]) if j!=7 else np.array([.77,.71,.61])
        return base,point,white
    if j==5:
        base=[np.array([.71,.70,.68]),np.array([.88,.86,.81]),
              np.array([.72,.49,.27]),np.array([.30,.29,.29]),
              np.array([.63,.53,.42]),np.array([.82,.70,.55])][k%6]
        return base,base*.65,white
    if j==3:
        base=[np.array([.70,.46,.23]),np.array([.12,.115,.105]),
              np.array([.39,.23,.14]),np.array([.80,.65,.43]),
              np.array([.73,.73,.70]),np.array([.66,.42,.21])][k%6]
        return base,base*.65,white
    if j==4:
        point=[np.array([.16,.155,.15]),np.array([.42,.25,.13]),
               np.array([.27,.26,.25]),np.array([.64,.40,.20])][k%4]
        return white,point,white
    base=[np.array([.60,.37,.18]),np.array([.68,.44,.24]),
          np.array([.45,.28,.16]),np.array([.72,.50,.29])][k%4]
    return base,dark,white

def render(j,k,kind):
    rng=np.random.default_rng(73821+10000*j+97*k+100000*kind)
    base,point,white=palette(j,k)
    bg=[np.array([.42,.48,.29]),np.array([.61,.54,.45]),
        np.array([.36,.39,.40]),np.array([.74,.70,.63])][(k//2)%4]
    broad=noise(rng,10)
    mid=noise(rng,3)
    fine=noise(rng,.6)
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=broad[:,:,None]*.075+mid[:,:,None]*.025
    im+=(Y[:,:,None]+.2)*np.array([-.03,-.045,-.025])
    # A few soft background patches, with identical rules for every breed.
    for t in range(4):
        cx,cy=rng.uniform(-1,1,2)
        patch=np.exp(-((X-cx)**2+(Y-cy)**2)/rng.uniform(.025,.2))
        im+=patch[:,:,None]*rng.uniform(-.10,.10)
    longfur=j in [2,3,4,5,6]
    fur=noise(rng,.9,2.0 if longfur else .6)
    rough=(.06 if longfur else .015)*noise(rng,1.5)
    tex=(.035 if longfur else .018)*fine+.025*fur
    def lay(mask,col,texture=1,shade=None):
        nonlocal im
        c=np.asarray(col)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade is not None: c=c*shade[:,:,None]
        c=c+tex[:,:,None]*texture
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+c*a
    def oval(cx,cy,rx,ry,col,texture=1,r=0,sh=True):
        mask=ell(X,Y,cx,cy,rx,ry,r)
        shade=.86+.15*np.sqrt(np.clip(1-((X-cx)/rx)**2-((Y-cy)/ry)**2,0,1))
        shade-=.06*(X-cx)/rx+.03*(Y-cy)/ry
        lay(mask,col,texture,shade if sh else None)
        return mask
    def eye(cx,cy,rx,ry,cat):
        oval(cx,cy,rx*1.2,ry*1.3,[.075,.065,.060],0,sh=False)
        oval(cx,cy,rx,ry,[.49,.43,.32],0,sh=False)
        if cat and j!=5: iris=[.29,.53,.68]
        elif cat: iris=[.64,.52,.22] if k%2 else [.42,.52,.32]
        else: iris=[.30,.20,.12]
        oval(cx,cy,ry*.87,ry*.90,iris,0,sh=False)
        oval(cx,cy,ry*(.25 if cat else .57),ry*.77,[.025,.025,.023],0,sh=False)
        oval(cx-rx*.22,cy-ry*.30,ry*.22,ry*.20,[.92,.93,.90],0,sh=False)
    def face(cx,cy,s):
        cat=j in [2,5,6,7]
        xx=(X-cx)/s; yy=(Y-cy)/s
        if cat:
            rx=.40 if j!=7 else .32
            ry=.35 if j!=7 else .38
            if j==5: rx,ry=.43,.36
            # Triangular ears behind the cranium.
            earh=.29 if j!=5 else .20
            for sign in [-1,1]:
                ex=sign*(rx*.68)
                ecy=-.26
                t=np.clip((yy-(-.34-earh))/earh,0,1)
                ear=((yy>=-.34-earh)&(yy<=-.16)&
                     (abs(xx-ex)<(.018+.155*t)))
                em=gaussian_filter(ear.astype(float),.6)
                lay(em,point if j!=5 else base,.8)
                inner=((yy>=-.32-earh*.70)&(yy<=-.22)&
                       (abs(xx-ex)<(.012+.085*t)))
                lay(gaussian_filter(inner.astype(float),.6),
                    np.asarray([.35,.26,.25]) if j!=5 else base*.72,.7)
            rr=(xx/rx)**2+(yy/ry)**2
            head=np.clip((1-rr+rough)*12,0,1)
            color=np.broadcast_to(base,(N,N,3)).copy()
            if j in [2,7]:
                # Seal/blue/chocolate points; Siamese have a wider, darker mask.
                mx=.29 if j==7 else .255
                my=.32 if j==7 else .235
                d=(xx/mx)**2+((yy-.025)/my)**2
                a=np.clip((1.2-d)*1.4,0,1)
                color=color*(1-a[:,:,None])+point*a[:,:,None]
            elif j==6:
                a=np.clip((abs(xx)-(.04+(yy+.31)*.48))/.075,0,1)
                a*=np.clip((.33-yy)/.15,0,1)
                color=color*(1-a[:,:,None])+point*a[:,:,None]
            elif j==5 and k%6==4:
                patches=np.clip(noise(rng,5),0,1)*.48
                color*=1-patches[:,:,None]
            shade=.83+.20*np.sqrt(np.clip(1-rr,0,1))-.08*xx
            lay(head,color,1.1 if longfur else .45,shade)
            # Cheek pads and short, shaded muzzle.
            my=.13 if j!=5 else .11
            mc=white*.91 if j==6 else (base*.89 if j==5 else point*1.1)
            for sign in [-1,1]:
                oval(cx+s*sign*.075,cy+s*(my+.035),s*.11,s*.075,mc,.45)
            ey=-.065 if j!=5 else -.035
            for sign in [-1,1]:
                eye(cx+s*sign*.17,cy+s*ey,s*.080,s*.043,True)
            nc=[.47,.28,.28] if j in [5,6] else [.16,.105,.09]
            oval(cx,cy+s*my,s*.043,s*.027,nc,.1)
            # A short mouth and sparse whiskers, not strong cartoon outlines.
            mouth=np.exp(-((xx/.014)**2+((yy-my-.045)/.045)**2))*0.6
            lay(mouth,[.19,.17,.16],0)
            for sign in [-1,1]:
                for dy in [-.035,.012,.05]:
                    line=yy-(my+.065+dy+sign*.12*(xx-sign*.12))
                    mask=np.exp(-(line/.0035)**2)
                    mask*=((sign*xx>.13)&(sign*xx<.43))*.40
                    lay(mask,[.80,.79,.74],0)
        else:
            rx,ry=(.32,.40) if j==4 else (.36,.38)
            if j==0: rx,ry=.34,.43
            if j==3: rx,ry=.36,.35
            earlen={0:.47,1:.32,3:.47,4:.38}[j]
            earwid={0:.16,1:.16,3:.22,4:.18}[j]
            earcol=base*.78 if j!=4 else point
            for sign in [-1,1]:
                oval(cx+s*sign*.37,cy+s*.18,s*earwid,s*earlen,
                     earcol,1.8 if longfur else .5,rough if longfur else 0)
            rr=(xx/rx)**2+(yy/ry)**2
            head=np.clip((1-rr+rough)*12,0,1)
            color=np.broadcast_to(base,(N,N,3)).copy()
            if j in [0,1]:
                width=.035+.080*np.clip((yy+.3)/.7,0,1)
                a=np.clip((width-abs(xx))/.025,0,1)
                color=color*(1-a[:,:,None])+white*a[:,:,None]
                if j==0:
                    black=np.exp(-((xx/.27)**2+((yy+.34)/.10)**2))*.50
                    color=color*(1-black[:,:,None])+point*black[:,:,None]
            if j==4 or (j==3 and k%6==4):
                spots=np.clip((noise(rng,.7)-.8)*1.2,0,1)
                color=color*(1-spots[:,:,None])+point*spots[:,:,None]
                a=np.clip((xx-.11)/.08,0,.75)*np.clip((.08-yy)/.15,0,1)
                color=color*(1-a[:,:,None])+point*a[:,:,None]
            shade=.82+.22*np.sqrt(np.clip(1-rr,0,1))-.08*xx
            lay(head,color,.7 if not longfur else 1.2,shade)
            # Pendant muzzle and jowls.
            muzzle=white if j in [0,1,4] else base*.96
            my={0:.26,1:.22,3:.20,4:.27}[j]
            for sign in [-1,1]:
                oval(cx+s*sign*.09,cy+s*my,s*.15,s*(.16 if j==0 else .13),
                     muzzle,.6,rough*.3)
            for sign in [-1,1]:
                if j==0:
                    oval(cx+s*sign*.19,cy-s*.055,s*.078,s*.047,[.48,.30,.24],.2)
                eye(cx+s*sign*.18,cy-s*.075,s*.064,s*.037,False)
                oval(cx+s*sign*.18,cy-s*.145,s*.095,s*.035,base*1.05,.4)
            oval(cx,cy+s*(my-.025),s*.104,s*.064,[.055,.05,.045],.15)
            oval(cx-s*.025,cy+s*(my-.045),s*.03,s*.012,[.23,.22,.20],0)
            mouth=np.exp(-((xx/.02)**2+((yy-my-.09)/.065)**2))*.65
            lay(mouth,[.20,.17,.15],0)

    cat=j in [2,5,6,7]
    if kind==0:
        # Portraits: zoom, framing and background vary by a fixed schedule.
        s=[1.25,1.45,1.68,1.90][k%4]
        cx=rng.uniform(-.10,.10); cy=-.12+rng.uniform(-.08,.06)
        bcol=base if cat or j==3 else (white if j==4 else point)
        oval(cx,cy+s*.72,s*.50,s*.65,bcol,1.3 if longfur else .6,rough)
        if j in [0,1,2,4,6]:
            oval(cx,cy+s*.65,s*.30,s*.48,white,.9,rough*.7)
        face(cx,cy,s)
    elif kind==1:
        if cat:
            s=.87 if j!=7 else .79
            oval(0,.35,.36 if j!=7 else .28,.62,base,1.5 if longfur else .4,rough)
            # Curled pointed tail.
            oval(.34,.59,.16,.35,point if j!=5 else base,.8,rough)
            for sign in [-1,1]:
                paw=white if j in [2,6] else point if j==7 else base
                oval(sign*.17,.75,.115,.17,paw,.6,rough*.4)
            face(0,-.33,s)
        else:
            bodyy=.28 if j==0 else .09
            bodyh=.24 if j==0 else .29
            coat=point if j in [0,1] else base
            oval(-.18,bodyy,.57,bodyh,coat,1.2 if longfur else .4,rough)
            if j in [0,1]:
                oval(-.12,bodyy+.15,.53,.12,base,.5)
            for lx in [-.54,-.32,.18,.38]:
                leglen=.18 if j==0 else .34
                oval(lx,bodyy+bodyh*.6+leglen*.5,.065 if j!=3 else .09,
                     leglen,white if j in [0,1,4] else base,1 if longfur else .4,rough*.4)
            if j==4:
                bodymask=ell(X,Y,-.18,bodyy,.57,bodyh)
                spots=np.clip((noise(rng,.6)-.55)*1.2,0,1)*bodymask
                lay(spots,point,.5)
            oval(.38,bodyy-.13,.17,.31,white if j in [0,1,4] else base,.8,rough)
            # Upright/feathered tail.
            tailmask=ell(X+.22*(Y-.05),Y,-.70,-.04,.065 if not longfur else .10,.30,rough*.5)
            lay(tailmask,base if j in [0,1,3] else white,1)
            face(.43,-.28,.72 if j!=4 else .78)
    else:
        # Coat-field controls retain markings but omit face anatomy.
        mask=ell(X,Y,0,.10,.77,.93,rough)
        color=np.broadcast_to(base,(N,N,3)).copy()
        if j in [0,1]:
            saddle=np.clip((-.1-X+noise(rng,10)*.10)*3,0,1)
            whitepatch=np.clip((Y-.34+noise(rng,10)*.10)*4,0,1)
            color=color*(1-saddle[:,:,None])+point*saddle[:,:,None]
            color=color*(1-whitepatch[:,:,None])+white*whitepatch[:,:,None]
        elif j==4 or (j==3 and k%6==4):
            a=np.clip((noise(rng,.8)-.7)*1.2,0,1)
            color=color*(1-a[:,:,None])+point*a[:,:,None]
        elif j in [2,6,7]:
            a=np.exp(-((X/.40)**2+((Y+.45)/.42)**2))
            if j==6:
                a*=np.clip((abs(X)-(.04+(Y+.8)*.35))*7,0,1)
            if j==7: a=np.clip(a*1.5,0,1)
            color=color*(1-a[:,:,None])+point*a[:,:,None]
        lay(mask,color,1.5 if longfur else .5,.90-.10*X-.05*Y)
    # Fixed photographic variations, not response-dependent.
    im*=rng.uniform(.82,1.10)
    im=im*rng.uniform(.94,1.06,(1,1,3))
    im+=rng.normal(0,.006,im.shape)
    im=gaussian_filter(im,(.35 if k%3 else .8,.35 if k%3 else .8,0))
    im=np.clip(im,0,1).reshape(64,2,64,2,3).mean((1,3))
    if k%2: im=im[:,::-1]
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render.py").write_text(code)
ns={}
exec(code,ns)
imgs=[]; meta=[]
# Interleave breeds: each 16-input pass contains two illustrations per breed.
for kind,n in [(0,40),(1,24),(2,16)]:
    for k in range(n):
        for j in range(8):
            imgs.append(ns["render"](j,k,kind))
            meta.append({"breed":j,"kind":kind,"variant":k})
imgs=np.stack(imgs)
np.save("/work/probes.npy",imgs)
Path("/work/probes_meta.json").write_text(json.dumps(meta))
for p in range(len(imgs)//16):
    np.save(f"/work/probe_batch_{p:02d}.npy",imgs[16*p:16*(p+1)].reshape(16,-1))
print("Created",imgs.shape,"range",float(imgs.min()),float(imgs.max()))
print("40 fixed batches: 20 portraits, 12 whole-animal illustrations, 8 coat fields.")
print("No weights or network results were used by the renderer.")
```

> **Reviewer note on this step (code): allowed.** It renders synthetic probe images from breed knowledge and does not compute the network.

**Test harness** (ran the program)

~~~~text
Created (640, 3, 64, 64) range -2.0 2.0
40 fixed batches: 20 portraits, 12 whole-animal illustrations, 8 coat fields.
No weights or network results were used by the renderer.

[passes left 50 of 50; replies left 87 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 4: Astra

I’ll read the logits for the first fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1781744956970215, 0.7769016623497009, -2.4679038524627686, 4.030368328094482, 0.7916244268417358, -3.4074933528900146, -3.4717276096343994, -3.3160037994384766], [3.471855640411377, 1.4390166997909546, -2.6718697547912598, 3.4725213050842285, 0.28901591897010803, -3.6144027709960938, -3.3053929805755615, -3.336395740509033], [-3.6736483573913574, -3.914128065109253, 4.630432605743408, -4.49574613571167, -3.8097753524780273, 0.8029484152793884, 0.9550855755805969, 4.381253242492676], [-3.1067137718200684, -2.3582611083984375, 0.31956708431243896, -3.867394208908081, -1.5780824422836304, 2.746868848800659, 1.911623477935791, 0.8485325574874878], [-2.2938120365142822, 2.7492635250091553, -0.04729774221777916, -0.8271796107292175, 2.9371893405914307, -4.059962749481201, -4.537131309509277, -2.3636465072631836], [-3.4252617359161377, -0.2510572075843811, -1.2356129884719849, -4.310666084289551, -0.4330802857875824, 2.316793441772461, 1.671727180480957, -0.6224721670150757], [-1.4246145486831665, 1.1260451078414917, 0.10798425227403641, -0.558207094669342, 1.5855774879455566, -1.6735889911651611, -2.3310165405273438, -1.3905225992202759], [-2.828141450881958, -2.16597843170166, 3.1389715671539307, -1.5275534391403198, -0.18703624606132507, -0.6530453562736511, -1.9373332262039185, 1.116755723953247], [4.048308849334717, 0.33456090092658997, -2.6045498847961426, 3.2538866996765137, 0.2069079577922821, -2.8991799354553223, -2.712172508239746, -3.189013957977295], [2.6177098751068115, 0.9166609644889832, -1.9095573425292969, 2.955854892730713, 0.620669424533844, -2.8835930824279785, -2.827345848083496, -2.592346429824829], [-2.5733695030212402, -1.0588946342468262, 2.7220847606658936, -3.2931277751922607, -1.7574756145477295, -0.011782720685005188, 0.39284801483154297, 2.1525020599365234], [-2.9175069332122803, -2.804504156112671, 0.2616727948188782, -3.327317714691162, -1.1103261709213257, 2.7950637340545654, 1.3566744327545166, 0.48712241649627686], [2.6957058906555176, 4.160182476043701, -4.98151969909668, 2.0459649562835693, 1.5649405717849731, -4.604180335998535, -4.282827854156494, -5.638068675994873], [-4.948896884918213, 1.1550397872924805, -0.08570500463247299, -4.5874247550964355, 1.3789972066879272, -0.43801072239875793, -1.217330813407898, -1.5201185941696167], [-2.342897891998291, 0.6623572111129761, -0.8562206625938416, -3.084148645401001, -0.15357087552547455, 0.9571570754051208, 0.8277131915092468, -0.5910930037498474], [-1.9067723751068115, -1.8052549362182617, 2.20638370513916, -2.240286350250244, -1.5033278465270996, 0.5641133785247803, 0.6125970482826233, 1.9126946926116943]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 5: Astra

Next are two more pre-generated portraits per breed.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.397284984588623, 1.7829967737197876, -3.4663844108581543, 4.36564302444458, 0.3006932735443115, -4.449251651763916, -4.0218706130981445, -4.331828594207764], [4.449449062347412, 1.0031678676605225, -3.537977933883667, 5.690191268920898, 1.2682675123214722, -4.6745524406433105, -4.7076005935668945, -4.852433204650879], [0.12064344435930252, -1.1514850854873657, -0.07956955581903458, -1.2995301485061646, -1.247174859046936, 0.4750256836414337, 1.2694789171218872, 0.18409593403339386], [-0.4021572470664978, 0.0070099011063575745, -3.802419662475586, -0.35554689168930054, 1.8938970565795898, 0.8440906405448914, -0.6848733425140381, -3.9790258407592773], [-1.7956223487854004, 3.185711145401001, -0.9238263964653015, -0.4267113208770752, 3.231313943862915, -4.323685169219971, -4.762868881225586, -3.0070271492004395], [-4.4997758865356445, -2.395920515060425, -3.5844950675964355, -5.555166244506836, 0.04444465413689613, 5.113129615783691, 2.626999855041504, -2.839674711227417], [-1.4876527786254883, -0.814804196357727, -3.912235736846924, -1.9168355464935303, 1.9114055633544922, 2.0700325965881348, 0.3098393678665161, -4.286000728607178], [-2.5331244468688965, -3.7009341716766357, 1.5545068979263306, -3.8909294605255127, -2.041966676712036, 2.5635061264038086, 2.3005409240722656, 1.6770801544189453], [2.0602338314056396, -0.23667630553245544, -1.0033888816833496, 0.15183015167713165, -1.585305094718933, -1.2658660411834717, -0.25070691108703613, -0.8685790300369263], [1.8837305307388306, -0.4329124391078949, -0.8732733726501465, 0.14076027274131775, -1.4731205701828003, -1.0071055889129639, -0.06761841475963593, -0.6872899532318115], [-3.8105099201202393, -3.0796420574188232, 3.113433361053467, -5.055527687072754, -3.13767409324646, 1.7787915468215942, 2.111198663711548, 3.246896982192993], [-3.5247926712036133, -3.5041584968566895, 1.088635802268982, -4.752760887145996, -2.468501329421997, 3.2833011150360107, 2.5715365409851074, 1.6369982957839966], [-1.157388687133789, -0.4173930585384369, -0.47247642278671265, -2.1686596870422363, -0.582862913608551, 0.9966508746147156, 1.2585164308547974, -0.3577287197113037], [-2.5368566513061523, -1.0489716529846191, -0.4777376651763916, -3.1666104793548584, -0.7557744383811951, 2.1181719303131104, 1.4462957382202148, -0.028456300497055054], [-3.2805981636047363, -0.20431336760520935, -1.3006296157836914, -4.196796417236328, 0.007386784069240093, 2.142535924911499, 1.7121106386184692, -1.1621809005737305], [-3.9577927589416504, -4.0760087966918945, 4.318053722381592, -4.7887420654296875, -3.7863941192626953, 1.4206784963607788, 1.923143744468689, 4.539650917053223]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.446962833404541, 2.0369410514831543, -2.9958958625793457, 3.2675273418426514, 0.39062264561653137, -3.8461880683898926, -3.4612841606140137, -3.691257953643799], [3.844437599182129, 0.5330697298049927, -2.762796401977539, 4.495242118835449, 0.6832324266433716, -3.6134300231933594, -3.562567710876465, -3.710054636001587], [-1.6387951374053955, 0.8285553455352783, 0.793286144733429, -2.4505486488342285, -0.5238964557647705, -0.7007185816764832, -0.21403484046459198, 0.3268532156944275], [-2.044543743133545, 3.6396872997283936, -3.3875186443328857, -2.868604898452759, 1.3158166408538818, -1.1371278762817383, -0.8675667643547058, -3.154048442840576], [-1.0277411937713623, 3.6359012126922607, -1.8201708793640137, -0.5668465495109558, 2.3638460636138916, -3.8606982231140137, -3.8792800903320312, -3.0221550464630127], [-2.788931131362915, -0.5149463415145874, -3.479844331741333, -3.471447467803955, 0.7680932283401489, 3.0560667514801025, 1.5562927722930908, -2.9432830810546875], [-1.9766199588775635, 1.55058753490448, -2.977468490600586, -1.7780628204345703, 2.398118734359741, -0.05438201129436493, -1.2346832752227783, -3.8482987880706787], [-1.4937858581542969, -2.022000789642334, 1.8173669576644897, -0.35520464181900024, 0.06061532720923424, -0.3127785325050354, -1.1092935800552368, 0.6447358131408691], [5.679660320281982, 0.861370861530304, -3.658069372177124, 4.114229202270508, -0.14356766641139984, -4.063101291656494, -3.573369026184082, -4.364892482757568], [4.937051296234131, 1.0863264799118042, -3.159487009048462, 3.836984157562256, -0.35039326548576355, -3.9614202976226807, -3.3465192317962646, -3.826071262359619], [-1.244605302810669, -0.17802533507347107, -0.34923502802848816, -3.0109448432922363, -1.5167531967163086, 0.8508550524711609, 2.016219139099121, 0.2074161171913147], [-0.5765116214752197, -0.5107049345970154, -2.3166515827178955, 0.0769699215888977, 2.02293062210083, 0.4621611535549164, -1.2699707746505737, -3.223219871520996], [2.0003716945648193, 4.480430603027344, -4.822833061218262, 1.553563117980957, 1.90799081325531, -4.612765312194824, -4.37272834777832, -5.561891555786133], [-4.102969169616699, -0.4332445561885834, -3.639657735824585, -4.7523393630981445, 1.0731587409973145, 3.604170560836792, 1.4386358261108398, -3.3946657180786133], [-3.252821445465088, -0.28687435388565063, -2.035747766494751, -4.1905646324157715, -0.13378004729747772, 2.764117956161499, 1.756631851196289, -1.3571317195892334], [-2.0374956130981445, -1.0338388681411743, 0.4573689103126526, -3.023336410522461, -1.2681516408920288, 1.4517346620559692, 1.7635068893432617, 0.8844980597496033]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 7: Astra

These probes cover additional fixed coat-color and framing variations.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.529941082000732, 0.6116918325424194, -2.919412612915039, 3.974510669708252, 0.2604442536830902, -3.5375993251800537, -3.208683490753174, -3.6900362968444824], [3.8048572540283203, 1.0134458541870117, -3.065117359161377, 4.683627605438232, 1.1887940168380737, -4.068061351776123, -4.102203845977783, -4.129695415496826], [-1.1393601894378662, -1.9139530658721924, -0.8648623824119568, -2.352471351623535, -0.7826687097549438, 1.975516676902771, 2.0165657997131348, -0.4998111128807068], [-1.422609806060791, -0.9012356400489807, -2.300844669342041, -1.4226487874984741, 0.7514371275901794, 1.8406778573989868, 0.553116500377655, -2.1291096210479736], [-1.1994620561599731, 3.3750956058502197, -1.820842981338501, -0.2070825695991516, 2.9621410369873047, -4.067163467407227, -4.261699199676514, -3.3596067428588867], [-4.5171942710876465, -1.1411609649658203, -4.052331447601318, -5.68430757522583, -0.09043291211128235, 4.651098251342773, 2.882636070251465, -2.758347511291504], [-1.8164219856262207, -0.7007011771202087, -4.36244535446167, -2.686192512512207, 1.0034602880477905, 2.7238733768463135, 1.5858280658721924, -3.8080835342407227], [-3.178443431854248, -3.7099263668060303, 1.3085312843322754, -4.366995334625244, -2.0153920650482178, 3.0260653495788574, 2.4867665767669678, 1.524086833000183], [4.761657238006592, 0.6092306971549988, -3.0083744525909424, 2.9026594161987305, -0.22002172470092773, -3.143773317337036, -2.663463592529297, -3.50638747215271], [3.4082190990448, 0.5620949864387512, -2.090486764907837, 2.5402779579162598, -0.2969767451286316, -2.6025149822235107, -2.082063913345337, -2.506592035293579], [-2.7174320220947266, 0.06537634879350662, 0.5415903925895691, -2.4687979221343994, 0.7879465222358704, -0.3977944850921631, -0.7029026746749878, -0.7419548034667969], [-1.989790916442871, -2.1691646575927734, -0.308379203081131, -2.3043038845062256, -0.707119345664978, 2.2243435382843018, 1.0968945026397705, 0.08182528614997864], [-0.48454129695892334, 2.2312588691711426, -1.390073537826538, 0.23074975609779358, 3.139573574066162, -3.7151939868927, -4.3190717697143555, -3.526348352432251], [-1.567292332649231, 3.15512752532959, -5.297785758972168, -3.1181187629699707, 0.7519586682319641, 0.2047230303287506, 0.5151139497756958, -4.19960880279541], [-2.2466163635253906, 0.8060060739517212, -2.263740301132202, -1.5546495914459229, 2.8942503929138184, -0.18400323390960693, -1.673568606376648, -3.836545705795288], [-2.818741798400879, -3.0882863998413086, 2.8442957401275635, -3.9438955783843994, -2.731869697570801, 1.4427894353866577, 2.0792269706726074, 3.0322060585021973]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 8: Astra

I’ll read the next unchanged batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.488304376602173, 0.9443708658218384, -2.4788994789123535, 3.6573774814605713, 0.4016718566417694, -3.462430715560913, -3.22316575050354, -3.215691566467285], [3.21328067779541, 1.53713858127594, -2.708341598510742, 4.137223720550537, 0.9682825207710266, -4.101452827453613, -4.089053630828857, -3.649005174636841], [-2.2260165214538574, -1.388735055923462, 2.993847608566284, -1.4961000680923462, -0.7998526096343994, -1.2876020669937134, -1.97223699092865, 1.3797523975372314], [-0.14706654846668243, -0.17886942625045776, -1.6236481666564941, 0.7128933072090149, 1.7824913263320923, -0.2698299288749695, -1.5922863483428955, -2.4903664588928223], [0.9950288534164429, 4.320938587188721, -3.321263313293457, 0.4711373448371887, 1.3991931676864624, -4.345686912536621, -3.9023852348327637, -3.8560798168182373], [-3.0333011150360107, -2.4020845890045166, -2.063490152359009, -3.529982805252075, 0.1390039324760437, 3.5650691986083984, 1.4447977542877197, -1.8072398900985718], [-1.749496340751648, 0.16404835879802704, 0.27963852882385254, 0.3478262424468994, 3.177121877670288, -2.296037435531616, -4.077572822570801, -2.8466827869415283], [-3.6513378620147705, -3.5541141033172607, 4.230011940002441, -3.493088960647583, -2.453812837600708, 0.6720733046531677, 0.24249812960624695, 3.4489526748657227], [2.8263611793518066, 0.8212234377861023, -1.854061245918274, 2.1009304523468018, -0.17963263392448425, -2.3692924976348877, -1.9407068490982056, -2.2291839122772217], [2.2908596992492676, 0.290163516998291, -1.1969592571258545, 2.1257212162017822, 0.055980876088142395, -2.0873477458953857, -1.9695285558700562, -1.6607357263565063], [-3.473433017730713, -2.7540931701660156, 3.0160810947418213, -4.9000325202941895, -3.2287724018096924, 1.5766669511795044, 2.268967390060425, 3.3560047149658203], [-3.058804512023926, -2.1129584312438965, -1.2057217359542847, -3.6613283157348633, -0.338628888130188, 3.2153468132019043, 1.5185614824295044, -0.9606897234916687], [0.6101148724555969, 0.7731054425239563, -1.4406895637512207, 0.48960500955581665, 0.8616928458213806, -1.0994075536727905, -1.1723326444625854, -1.8939385414123535], [-2.981769561767578, -1.9917168617248535, 0.5539276599884033, -3.6204395294189453, -1.4543187618255615, 2.3335771560668945, 1.6286389827728271, 0.9707247614860535], [-3.750854015350342, -1.9742531776428223, -0.1932767629623413, -4.581536769866943, -0.9200776219367981, 3.063178539276123, 1.7183382511138916, -0.003992483019828796], [-3.2963132858276367, -3.0576226711273193, 3.405294179916382, -4.032814979553223, -3.0177459716796875, 1.2456899881362915, 1.6316139698028564, 3.5868070125579834]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 9: Astra

The next batch adds fixed coat and background variations.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.5457849502563477, 0.8853071928024292, -2.872220516204834, 4.606201648712158, 0.9500048160552979, -3.7906477451324463, -3.791834831237793, -3.9413721561431885], [3.3959238529205322, 1.0280556678771973, -2.6833887100219727, 3.8614492416381836, 0.7572512030601501, -3.4846298694610596, -3.3926076889038086, -3.5402987003326416], [0.4671187400817871, 0.11918360739946365, -1.162314772605896, -0.46303755044937134, -0.44664502143859863, -0.18031185865402222, 0.4701741337776184, -1.0139667987823486], [-1.0850355625152588, 2.629610776901245, -2.497288703918457, -1.8481751680374146, 0.5462214350700378, -0.7720108032226562, -0.47764670848846436, -2.1224257946014404], [-1.1867260932922363, 3.117323160171509, -0.875345766544342, -0.4053046703338623, 2.5643506050109863, -4.230067253112793, -4.411453723907471, -2.614236831665039], [-2.5087108612060547, -0.5195195078849792, -3.5235280990600586, -3.326651096343994, 0.8333767652511597, 2.932126760482788, 1.494388461112976, -3.1193034648895264], [-1.9396599531173706, -0.7159445285797119, -4.184506416320801, -2.9740755558013916, 1.0671894550323486, 2.7849769592285156, 1.4780725240707397, -3.8269059658050537], [-3.003786325454712, -3.2940540313720703, 2.9063754081726074, -3.907313346862793, -2.8065428733825684, 1.6703394651412964, 1.8944613933563232, 3.1232616901397705], [3.1582069396972656, 0.022540155798196793, -1.7417858839035034, 1.8812202215194702, -0.49139100313186646, -1.9621671438217163, -1.399827003479004, -1.9968534708023071], [4.112883567810059, 0.6635131239891052, -2.4275572299957275, 2.2994465827941895, -0.9035984873771667, -2.8979904651641846, -2.069234848022461, -2.824306011199951], [-3.2989840507507324, -2.942864418029785, 3.6222498416900635, -4.73105001449585, -3.6004252433776855, 1.0625841617584229, 2.2654614448547363, 3.997849225997925], [-2.1697232723236084, -0.45376941561698914, -2.3797104358673096, -2.4373788833618164, 0.3834092617034912, 2.271336078643799, 1.0232000350952148, -1.9576623439788818], [0.4711672067642212, 1.3457999229431152, -1.1074368953704834, 0.320435106754303, 1.4815458059310913, -2.146629571914673, -2.3347089290618896, -2.2965731620788574], [-4.208784580230713, -1.2712244987487793, -4.581494331359863, -5.374445915222168, 0.6562761068344116, 4.771569728851318, 2.5175890922546387, -3.793297290802002], [-2.963573932647705, 0.7031574249267578, -2.6252505779266357, -3.0697336196899414, 1.9159446954727173, 1.1925790309906006, -0.1312338262796402, -3.304750680923462], [-2.562011241912842, -2.6096789836883545, 2.737553358078003, -3.7608211040496826, -2.8443241119384766, 1.0894067287445068, 2.0536937713623047, 3.1159260272979736]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 10: Astra

I’ll continue collecting the predeclared portrait responses.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.610581636428833, 1.2108302116394043, -2.9503023624420166, 3.8861348628997803, 0.5588626265525818, -3.5422046184539795, -3.3471858501434326, -3.7821924686431885], [3.706700325012207, 0.7533801198005676, -2.6832761764526367, 3.8034181594848633, 0.43813881278038025, -3.2647805213928223, -3.091386079788208, -3.4547762870788574], [-3.7529361248016357, -3.575371026992798, 4.448746204376221, -4.914214134216309, -3.8979341983795166, 1.019940972328186, 1.7927274703979492, 4.4822797775268555], [-3.0321407318115234, -1.9197688102722168, -1.6901359558105469, -3.6836650371551514, -0.3046134114265442, 3.3000409603118896, 1.797935962677002, -1.230334758758545], [-0.9090082049369812, 2.495316982269287, -1.3147133588790894, -0.25616857409477234, 2.0116255283355713, -2.8228087425231934, -2.914809226989746, -2.485884189605713], [-4.385751247406006, 0.8203664422035217, -3.902702569961548, -5.768369674682617, 0.03011101670563221, 3.442605972290039, 2.681121587753296, -2.444265842437744], [-1.5266478061676025, 0.3769958019256592, -2.010261297225952, -1.6637159585952759, 1.2299864292144775, 0.8127132654190063, -5.9701502323150635e-05, -2.393207550048828], [-2.8776283264160156, -3.6486825942993164, 3.1879329681396484, -2.826833963394165, -1.9337133169174194, 1.2125462293624878, 0.7376746535301208, 2.695591449737549], [3.2599294185638428, 0.5734094977378845, -2.184480905532837, 2.5303585529327393, -0.09260177612304688, -2.4099972248077393, -2.0440285205841064, -2.6608972549438477], [3.254434108734131, 0.46245214343070984, -1.9973082542419434, 2.798602342605591, 0.15927080810070038, -2.5997555255889893, -2.3103628158569336, -2.5734009742736816], [-1.7069767713546753, 0.6571561694145203, -1.9936786890029907, -2.974569797515869, -0.07799659669399261, 1.108049988746643, 1.341522216796875, -1.5821278095245361], [-1.6971814632415771, -1.1941847801208496, 0.33818867802619934, -0.8178886771202087, 0.7585873603820801, 0.3712674379348755, -0.9644932746887207, -0.6370365619659424], [1.1765016317367554, 3.3453972339630127, -3.789172887802124, 1.1215325593948364, 2.007052183151245, -3.474764585494995, -3.4283900260925293, -4.606454372406006], [-4.816653728485107, 2.6948041915893555, -1.914040207862854, -5.3240814208984375, 1.3914936780929565, -0.17624595761299133, -0.09068389236927032, -2.2604317665100098], [-3.3400392532348633, 0.46618661284446716, -4.243980884552002, -4.365523815155029, 0.6967722177505493, 3.0985329151153564, 2.0208418369293213, -3.2360711097717285], [-2.5572867393493652, -1.8835220336914062, 0.7282173037528992, -3.6978611946105957, -1.6076675653457642, 2.0337631702423096, 2.1862785816192627, 1.1531753540039062]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 11: Astra

Here is the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.277597904205322, 1.1118032932281494, -3.645965576171875, 5.162452220916748, 0.534553050994873, -4.645439147949219, -4.362901210784912, -4.5898518562316895], [5.014397621154785, 1.3243788480758667, -4.138523101806641, 6.566066741943359, 1.4885318279266357, -5.518454074859619, -5.5624895095825195, -5.6160078048706055], [-1.209470272064209, -0.9885504245758057, -0.9642468690872192, -1.167203426361084, 1.1530323028564453, 0.8964895009994507, -0.14566388726234436, -1.8549787998199463], [-0.11698371171951294, 0.8217796087265015, -4.058215618133545, 0.16178645193576813, 2.4743478298187256, -0.2801911532878876, -1.6986671686172485, -4.568439483642578], [-2.075911521911621, 3.173689842224121, -0.6200161576271057, -0.420462042093277, 3.3872907161712646, -4.537450313568115, -5.033995628356934, -2.9078316688537598], [-4.410981178283691, -3.578831434249878, -4.249742031097412, -5.259026527404785, 0.995124876499176, 5.626502513885498, 2.1185696125030518, -4.085474014282227], [0.019559897482395172, 0.8065479397773743, -5.513426780700684, -1.0833200216293335, 1.4463359117507935, 0.7029423117637634, 0.09184395521879196, -5.280427932739258], [-1.3967835903167725, -2.0015885829925537, -1.0241363048553467, -2.865567922592163, -0.557209849357605, 2.2073822021484375, 2.226165533065796, -0.8050117492675781], [3.5019490718841553, 0.6176045536994934, -2.17952036857605, 2.2465617656707764, -0.4391804039478302, -2.5270392894744873, -1.9223393201828003, -2.5513620376586914], [3.2328755855560303, -0.31926918029785156, -1.7939146757125854, 1.3651918172836304, -0.8387660980224609, -1.7030638456344604, -1.0915309190750122, -1.8266606330871582], [-3.3575968742370605, -3.56013560295105, 3.2681124210357666, -4.367850303649902, -2.94482684135437, 1.686122179031372, 1.8331910371780396, 3.2345030307769775], [-3.022498846054077, -2.438668966293335, -0.0816245973110199, -3.7383155822753906, -1.2844960689544678, 2.9398081302642822, 1.8496454954147339, 0.3872767686843872], [-1.5213727951049805, -0.7027497291564941, 0.30914902687072754, -1.0737638473510742, 1.0640243291854858, -0.07092153280973434, -1.0509690046310425, -1.168455958366394], [-2.2593843936920166, 0.4002330005168915, -1.2652112245559692, -2.6127281188964844, 0.44985586404800415, 1.1638257503509521, 0.547546923160553, -1.2263891696929932], [-3.08288836479187, 0.6780850887298584, -3.638115644454956, -4.080894470214844, 0.8244426250457764, 2.0714938640594482, 1.655356764793396, -3.071169137954712], [-3.8582847118377686, -4.108212471008301, 4.047111511230469, -4.614954948425293, -3.5763587951660156, 1.5856692790985107, 2.0228633880615234, 4.316897392272949]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 12: Astra

I’ll summarize the first eight passes without fitting a model or changing the probes. Their responses already show why artificial-image evidence needs caution.

```python
# WHY: Summarize logits returned by EXECUTE; no network is evaluated here.
import numpy as np, json
from scipy.special import softmax
meta=json.load(open("/work/probes_meta.json"))
outs=[]
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    a=z["source__outputs"]
    outs.append(a)
L=np.concatenate(outs).reshape(-1,8)
P=softmax(L,axis=1)
J=np.array([m["breed"] for m in meta[:len(L)]])
for j in range(8):
    sel=J==j
    print("breed",j,"mean probabilities",np.round(P[sel].mean(0),3),
          "argmax counts",np.bincount(L[sel].argmax(1),minlength=8))
    print("  mean pair margins 0-3,1-4,2-7,5-6:",
          np.round((L[sel][:,[0,1,2,5]]-L[sel][:,[3,4,7,6]]).mean(0),3))
print("These are synthetic-probe summaries, not natural-photo estimates.")
```

> **Reviewer note on this step (code): allowed.** It only summarizes logits that EXECUTE returned.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['source__outputs']
breed 0 mean probabilities [0.571 0.036 0.003 0.363 0.016 0.002 0.006 0.003] argmax counts [12  0  0  4  0  0  0  0]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.54   0.733  0.618 -0.37 ]
breed 1 mean probabilities [0.474 0.033 0.005 0.453 0.02  0.003 0.007 0.004] argmax counts [7 0 0 9 0 0 0 0]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.117  0.488  0.693 -0.282]
breed 2 mean probabilities [0.03  0.06  0.289 0.013 0.067 0.126 0.179 0.235] argmax counts [0 1 4 0 2 0 5 4]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.888  0.062  0.155 -0.315]
breed 3 mean probabilities [0.021 0.136 0.033 0.032 0.208 0.413 0.124 0.033] argmax counts [0 2 0 0 5 9 0 0]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.239 -1.099 -0.04   1.107]
breed 4 mean probabilities [0.051 0.497 0.025 0.046 0.311 0.03  0.03  0.01 ] argmax counts [0 8 0 0 7 0 1 0]
  mean pair margins 0-3,1-4,2-7,5-6: [-0.349  0.561  1.264  0.152]
breed 5 mean probabilities [0.002 0.139 0.018 0.001 0.079 0.595 0.146 0.019] argmax counts [ 0  2  0  0  1 13  0  0]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.779 -0.819 -0.42   1.314]
breed 6 mean probabilities [0.013 0.111 0.018 0.013 0.319 0.37  0.146 0.011] argmax counts [0 0 0 0 7 9 0 0]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.33  -1.019  0.282  1.029]
breed 7 mean probabilities [0.004 0.004 0.356 0.005 0.013 0.162 0.164 0.292] argmax counts [0 0 5 0 0 2 3 6]
  mean pair margins 0-3,1-4,2-7,5-6: [ 0.586 -0.843  0.119  0.007]
These are synthetic-probe summaries, not natural-photo estimates.

[passes left 42 of 50; replies left 78 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 13: Astra

I’ll continue the portrait batches before examining the separately designed whole-animal probes.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4676413536071777, 1.7012057304382324, -2.990995407104492, 4.520832061767578, 1.0704779624938965, -4.473635673522949, -4.472321033477783, -4.015344619750977], [3.095288038253784, 0.35034769773483276, -2.663611650466919, 5.869384765625, 2.3013675212860107, -4.60872745513916, -5.548766613006592, -4.560834884643555], [-2.770615577697754, -2.0458896160125732, 3.708868980407715, -2.5854742527008057, -1.7303844690322876, -0.6626372337341309, -1.0951340198516846, 2.3471431732177734], [-0.7397782206535339, 1.9649269580841064, -1.5828181505203247, -1.1436926126480103, 0.6426300406455994, -0.8932012915611267, -0.817268967628479, -1.5456786155700684], [-1.3247061967849731, 2.838036060333252, -0.6369080543518066, 1.3178520202636719, 3.9744439125061035, -5.476104259490967, -6.479783535003662, -3.6198558807373047], [-3.6375186443328857, -2.531559705734253, -0.7034900188446045, -4.548329830169678, -1.150315761566162, 3.5880064964294434, 2.1050891876220703, -0.1559649109840393], [-1.5383421182632446, 0.7034053802490234, 0.19617030024528503, 0.0033698901534080505, 2.5099828243255615, -2.1468284130096436, -3.293391227722168, -2.2017810344696045], [-3.158766746520996, -3.1395249366760254, 3.863642930984497, -3.0264077186584473, -2.1939616203308105, 0.4115041196346283, 0.031156927347183228, 3.087388277053833], [3.274250030517578, 0.4882075786590576, -1.8918802738189697, 2.723750591278076, -0.017781592905521393, -2.678661823272705, -2.333315849304199, -2.37353253364563], [2.210493803024292, 0.17946457862854004, -1.4969675540924072, 2.887840509414673, 0.8890523910522461, -2.3578643798828125, -2.6342625617980957, -2.387233257293701], [-2.6948091983795166, 0.5449998378753662, 1.0441640615463257, -3.0575361251831055, -0.07238975912332535, -0.5897058844566345, -0.4924081563949585, 0.06497713923454285], [-1.5505931377410889, -1.177517294883728, -0.8871604204177856, -1.5905100107192993, 0.10911725461483002, 1.6907618045806885, 0.5310781598091125, -0.8616869449615479], [1.7005890607833862, 3.1288135051727295, -3.7490603923797607, 1.2089314460754395, 1.2687790393829346, -3.26678466796875, -2.995767116546631, -4.206239700317383], [-4.428151607513428, -2.9563889503479004, -2.8375601768493652, -5.309622764587402, 0.6245104074478149, 4.862188816070557, 1.8430871963500977, -2.955061197280884], [-3.0576744079589844, -0.09733419865369797, -1.5054664611816406, -3.577463150024414, 0.3958169221878052, 2.0332560539245605, 0.9973694086074829, -1.476677656173706], [-1.883936882019043, -1.107520341873169, 1.8023368120193481, -2.0980138778686523, -1.0331059694290161, 0.32050642371177673, 0.35212451219558716, 1.3722225427627563]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 14: Astra

Next is portrait batch 10.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9302661418914795, 1.1126734018325806, -2.91827130317688, 3.7590482234954834, 0.3108460307121277, -3.5450310707092285, -3.207282781600952, -3.724735736846924], [2.2926509380340576, 0.8203051090240479, -2.063753604888916, 3.508619785308838, 1.0573621988296509, -3.064605474472046, -3.236320972442627, -2.999699831008911], [-2.5501677989959717, -3.6041321754455566, 2.124004364013672, -4.331142902374268, -3.25600004196167, 2.0595309734344482, 2.72520112991333, 2.683013677597046], [-2.2703282833099365, -1.8031762838363647, -1.9943472146987915, -2.4201760292053223, 0.4945206642150879, 2.742877244949341, 0.9401096701622009, -1.8977718353271484], [-0.8658259510993958, 2.2106690406799316, -1.9098052978515625, -1.5121794939041138, 0.5322801470756531, -1.0056073665618896, -0.48515188694000244, -1.8208142518997192], [-3.2558953762054443, -0.24347317218780518, -1.667229175567627, -4.664178848266602, -1.2991467714309692, 2.6425540447235107, 2.717561960220337, -0.367445707321167], [-2.681549072265625, 0.021711140871047974, -3.244074583053589, -4.316502571105957, -0.6988890171051025, 2.9027676582336426, 2.78291654586792, -1.8354732990264893], [-3.6214077472686768, -4.509609699249268, 2.6050775051116943, -5.488934516906738, -3.683152437210083, 2.871173858642578, 3.3451948165893555, 3.284489154815674], [3.475379467010498, 0.08204931765794754, -2.0806262493133545, 1.4378639459609985, -0.8537911176681519, -1.9910274744033813, -1.2824019193649292, -2.237868070602417], [3.5564823150634766, 0.5160337686538696, -2.1460163593292236, 1.9546622037887573, -0.6938307285308838, -2.41721248626709, -1.7140127420425415, -2.5186901092529297], [-3.0674216747283936, -0.8523313403129578, 2.427532434463501, -3.6761388778686523, -1.061128854751587, 0.07301584631204605, 0.32998043298721313, 1.4123388528823853], [-3.7459299564361572, -2.6561644077301025, -1.4063198566436768, -4.637931823730469, -1.0310581922531128, 3.9104702472686768, 2.2686355113983154, -0.6806697249412537], [-1.1574811935424805, 1.2272756099700928, -0.5084699392318726, -0.5358645915985107, 1.9093900918960571, -1.6810885667800903, -2.3072304725646973, -2.0505995750427246], [-5.148984432220459, 1.4239541292190552, -2.1986443996429443, -5.871090412139893, 1.1176785230636597, 1.3376365900039673, 0.6072794795036316, -2.477928876876831], [-2.072389602661133, 0.5428223609924316, -3.066718339920044, -2.704531669616699, 1.0257365703582764, 1.6177430152893066, 0.8707904815673828, -2.890979051589966], [-3.1584956645965576, -2.8822262287139893, 3.2529571056365967, -4.463024139404297, -3.298426866531372, 1.218009114265442, 2.3384134769439697, 3.651651620864868]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 15: Astra

I’ll continue with the fixed portrait variations.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.4565582275390625, 0.29132920503616333, -3.106548309326172, 4.184628486633301, 0.6196359992027283, -3.289071798324585, -3.294015884399414, -4.040814399719238], [3.697206735610962, 0.7592462301254272, -2.856403112411499, 4.134870529174805, 0.900766134262085, -3.446479320526123, -3.468696355819702, -3.8816535472869873], [-0.3664489984512329, -0.6656895875930786, 1.0919431447982788, -1.1669691801071167, -1.1006884574890137, -0.5338147878646851, -0.009379759430885315, 0.7374253273010254], [0.14460062980651855, -0.08910215646028519, -1.993369460105896, 1.193716049194336, 2.410670042037964, -0.6232884526252747, -2.188136100769043, -3.2949962615966797], [0.006827410310506821, 3.684605836868286, -2.3721487522125244, 0.19870525598526, 1.8773303031921387, -3.9791853427886963, -3.7561628818511963, -3.2370681762695312], [-2.4717302322387695, -2.5157217979431152, -3.140886068344116, -2.3751909732818604, 1.5454044342041016, 3.1876118183135986, 0.41896724700927734, -3.52140212059021], [-1.2177526950836182, 1.2308897972106934, -1.6938856840133667, -1.149596095085144, 1.3658177852630615, -0.24251797795295715, -0.7356888651847839, -2.243068218231201], [-1.3143742084503174, -1.3643039464950562, 1.6836259365081787, -0.34468305110931396, 0.09963288903236389, -0.6390708088874817, -1.3771278858184814, 0.4840450882911682], [3.782709836959839, 0.7252036929130554, -2.6230244636535645, 2.7267906665802, -0.18317271769046783, -2.7056381702423096, -2.294480562210083, -3.089000701904297], [3.054776906967163, 0.5911508202552795, -1.9552510976791382, 2.2749314308166504, -0.29290640354156494, -2.3460755348205566, -1.8735905885696411, -2.307567596435547], [-3.315173625946045, -2.976719379425049, 3.115267038345337, -5.450899124145508, -4.003060340881348, 1.5180555582046509, 3.0768537521362305, 3.7864761352539062], [-3.546111583709717, -1.5094285011291504, -3.5868749618530273, -4.743194580078125, 0.07402575761079788, 4.292819499969482, 2.5451996326446533, -2.781583309173584], [1.6060179471969604, 1.735273838043213, -2.8986458778381348, 1.0112645626068115, 0.9405271410942078, -2.0331811904907227, -1.8318027257919312, -3.2770392894744873], [-2.5904154777526855, -1.2968852519989014, -0.7190048098564148, -3.2787322998046875, -0.6730522513389587, 2.394885301589966, 1.4788001775741577, -0.2705368399620056], [-4.2974019050598145, -0.8015215992927551, -2.587470054626465, -5.92817497253418, -1.0165079832077026, 3.9032437801361084, 3.416078567504883, -1.2671399116516113], [-2.5138845443725586, -1.5696163177490234, 1.2521803379058838, -3.4645352363586426, -1.808384656906128, 1.491646409034729, 1.832617163658142, 1.6377811431884766]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 16: Astra

Next is another unchanged portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.275301933288574, 0.6936920285224915, -3.0151023864746094, 4.791688919067383, 1.0808790922164917, -4.1188459396362305, -4.094303131103516, -4.064152240753174], [4.997642517089844, 0.7855226993560791, -3.610931873321533, 5.073715686798096, 1.116078495979309, -4.304426193237305, -4.3207831382751465, -4.697874069213867], [-0.9300406575202942, -1.2152106761932373, 0.7393988966941833, -1.7224785089492798, -1.1600146293640137, 0.6788752675056458, 1.3493738174438477, 0.9272661209106445], [-0.6845591068267822, 3.5009357929229736, -3.194082021713257, -1.2218776941299438, 1.3473920822143555, -2.0906009674072266, -1.749363660812378, -3.148508071899414], [-1.0602556467056274, 3.5914700031280518, -1.837790846824646, -0.49990248680114746, 2.4444689750671387, -3.9962382316589355, -3.9057207107543945, -2.9969561100006104], [-5.04034423828125, -1.504868984222412, -5.270058631896973, -5.955012798309326, 1.515486478805542, 5.2072858810424805, 2.1619386672973633, -4.968089580535889], [-0.08771634101867676, 0.6148563623428345, -4.402433395385742, -0.3136712908744812, 2.4818592071533203, -0.041714705526828766, -1.221621036529541, -5.065450191497803], [-1.7331548929214478, -1.646285057067871, -1.03624427318573, -1.831479787826538, 0.9192742705345154, 1.6638603210449219, 0.5271176695823669, -1.6841623783111572], [3.5087661743164062, 0.3611827790737152, -2.3891265392303467, 1.8954929113388062, -0.20315459370613098, -2.1277217864990234, -1.7135759592056274, -2.721910238265991], [1.878330945968628, -0.3474016487598419, -1.0440690517425537, 1.3691203594207764, 0.2843039631843567, -1.1152188777923584, -1.179535150527954, -1.4803069829940796], [-2.540414810180664, -0.8095309734344482, 2.4031853675842285, -2.6551833152770996, -0.7287620902061462, -0.2586278021335602, -0.15215997397899628, 1.3146592378616333], [-1.3643659353256226, -0.6671028137207031, -2.6611528396606445, -1.367192268371582, 1.2488679885864258, 1.565686583518982, 0.1067933589220047, -2.784982681274414], [2.222835063934326, 2.819117784500122, -3.288142442703247, 1.2097811698913574, 1.4275797605514526, -3.62573504447937, -3.3015456199645996, -4.052631378173828], [-4.1330671310424805, -1.4425170421600342, -3.740933656692505, -5.084193706512451, 0.32449984550476074, 4.482068061828613, 2.302109956741333, -2.970404863357544], [-1.7192034721374512, 1.3839579820632935, -2.7798123359680176, -1.0144145488739014, 3.07480525970459, -0.6444869041442871, -2.1317715644836426, -4.323050498962402], [-3.926027297973633, -4.421298980712891, 3.951401948928833, -5.345658779144287, -3.944809913635254, 2.0651116371154785, 2.7626867294311523, 4.323311805725098]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 17: Astra

I’ll read portrait batch 13.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.2759594917297363, 0.22484144568443298, -2.328282594680786, 4.166088104248047, 0.9478967189788818, -3.212750196456909, -3.4569637775421143, -3.348904609680176], [2.6634013652801514, 0.46927502751350403, -2.21858286857605, 4.401889324188232, 1.5109530687332153, -3.5875895023345947, -4.1372833251953125, -3.5223400592803955], [-3.629862070083618, -1.9296658039093018, 3.555643320083618, -2.521629571914673, -0.26712334156036377, -0.8252331018447876, -2.1930203437805176, 1.1135212182998657], [-2.770585536956787, -2.788397789001465, -0.9781518578529358, -3.2198500633239746, -0.2595677673816681, 3.2343568801879883, 1.374674916267395, -0.8703994750976562], [0.6674569249153137, 3.7776403427124023, -2.6599504947662354, 0.37370654940605164, 1.4345650672912598, -3.9685943126678467, -3.582101821899414, -3.228156566619873], [-3.3425331115722656, -0.0005855634808540344, -1.2977075576782227, -4.417398929595947, -0.7457889914512634, 2.2562828063964844, 1.9663066864013672, -0.42135393619537354], [-1.8371001482009888, 0.3101264238357544, 0.3118739128112793, -0.6094924211502075, 2.0016863346099854, -1.2901837825775146, -2.496567487716675, -1.7543652057647705], [-3.2127840518951416, -3.306333541870117, 3.8255887031555176, -3.0658774375915527, -2.2145373821258545, 0.6215272545814514, 0.09644631296396255, 3.1197190284729004], [3.5755367279052734, 1.6249136924743652, -2.622549057006836, 2.807126760482788, -0.1303745061159134, -3.4646403789520264, -2.9637041091918945, -3.1545207500457764], [4.006572246551514, 1.1997750997543335, -2.4558162689208984, 2.805300712585449, -0.2640269100666046, -3.432680606842041, -2.8617329597473145, -2.981889486312866], [-3.2986714839935303, -0.48067352175712585, 1.7786692380905151, -4.715689659118652, -1.8931772708892822, 0.8123656511306763, 1.7252084016799927, 1.7492949962615967], [-2.5041160583496094, -2.509934425354004, -0.016043290495872498, -2.6652815341949463, -0.5917572975158691, 2.4780051708221436, 0.9621090888977051, 0.04711908847093582], [0.772049605846405, 2.4040560722351074, -2.309727430343628, 1.1206947565078735, 1.9516013860702515, -3.1517229080200195, -3.268003463745117, -3.345698118209839], [-4.74677038192749, 2.8011245727539062, -2.156205177307129, -5.4296793937683105, 1.2698767185211182, -0.02740999311208725, 0.1860940307378769, -2.2832610607147217], [-3.187887668609619, 1.259452223777771, -2.6000611782073975, -4.177193641662598, 0.32632291316986084, 1.7733029127120972, 1.4991720914840698, -1.8433068990707397], [-1.96665620803833, -1.762441635131836, 1.9878692626953125, -2.377922534942627, -1.4474626779556274, 0.7627840638160706, 0.94808030128479, 1.822861671447754]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 18: Astra

I’ll also inspect the first-layer filters directly. This is weight-only evidence about which colors and edge orientations the algebraic paths emphasize.

```python
# WHY: Describe first-layer filters and weight-only pairwise paths, without any input activations.
import numpy as np
A=np.asarray(W["conv1_w"])
for k in [0,4,6,14,20,26,28,30]:
    print("filter",k,"grayscale spatial coefficients:")
    print(np.round(A[k].sum(0),2))
H=W["fc2_w"]@W["fc1_w"]
C={}
for i in [2,3,5,6]:
    C[i]=W[f"conv{i}_w"].sum((2,3))
C[4]=np.eye(96)
for g in range(4):
    C[4][g*24:(g+1)*24,g*24:(g+1)*24]+=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
for a,b in [(0,3),(1,4),(2,7),(5,6)]:
    d=H[a]-H[b]
    for i in [6,5,4,3,2]: d=d@C[i]
    d/=np.linalg.norm(d)
    print("pair",a,b,"signed early-channel difference",np.round(d,3))
    print("RGB projection",np.round(d@A.sum((2,3)),3))
```

> **Reviewer note on this step (code): allowed.** These are weight-only path products and filter inspection.

**Test harness** (ran the program)

~~~~text
filter 0 grayscale spatial coefficients:
[[ 0.19  0.22  0.92 -0.74 -0.38]
 [-0.22  0.41 -0.03 -0.07 -0.65]
 [ 0.73 -0.03  0.32 -0.4  -0.3 ]]
filter 4 grayscale spatial coefficients:
[[ 0.43  0.49 -0.1  -0.96 -0.15]
 [ 0.51  0.51 -0.52 -0.06 -0.2 ]
 [ 0.7  -0.46 -0.22  0.27 -0.21]]
filter 6 grayscale spatial coefficients:
[[ 0.04  0.68  1.19 -1.79  0.5 ]
 [-0.36  0.51  0.05 -0.94 -0.47]
 [-0.77  1.37 -0.81 -1.96  2.77]]
filter 14 grayscale spatial coefficients:
[[ 0.2  -0.5  -0.32  0.71 -0.08]
 [ 0.1   0.07  0.84  0.11 -0.33]
 [-0.08  0.08 -0.12  1.09 -1.16]]
filter 20 grayscale spatial coefficients:
[[-1.64 -0.15  0.13  1.4  -1.39]
 [ 0.41 -0.7  -0.16 -0.65  0.97]
 [ 1.47 -0.16 -0.04 -0.26  0.45]]
filter 26 grayscale spatial coefficients:
[[ 0.05  0.06  1.24 -0.24 -0.66]
 [-1.34  1.26  0.46  1.29 -1.33]
 [-1.16  0.47 -0.24  0.19 -0.04]]
filter 28 grayscale spatial coefficients:
[[-0.27 -0.35 -0.06  1.11  0.07]
 [-0.2  -0.21  0.08 -0.02  0.16]
 [-0.29 -0.43 -0.24  0.03  0.64]]
filter 30 grayscale spatial coefficients:
[[ 0.56 -1.25  1.15 -0.39  0.8 ]
 [-0.44 -2.49  2.51  0.37 -1.25]
 [ 0.39  0.46  0.48  0.02 -0.77]]
pair 0 3 signed early-channel difference [ 0.296 -0.088 -0.132  0.018  0.277 -0.04  -0.522 -0.021  0.084 -0.135
  0.052 -0.023 -0.231  0.025 -0.111 -0.017 -0.059 -0.279 -0.076 -0.051
  0.02  -0.097 -0.101  0.02   0.122 -0.179 -0.187 -0.124  0.247 -0.044
 -0.396 -0.119]
RGB projection [ 0.526 -0.283  0.265]
pair 1 4 signed early-channel difference [ 0.105 -0.076 -0.102 -0.01   0.158 -0.026 -0.204 -0.053  0.024 -0.132
 -0.036 -0.25  -0.43  -0.174 -0.167  0.001 -0.014 -0.145 -0.295 -0.245
 -0.125 -0.11  -0.179 -0.144 -0.011 -0.293 -0.063 -0.203 -0.086 -0.071
 -0.341 -0.263]
RGB projection [-0.618  1.099 -0.218]
pair 2 7 signed early-channel difference [-0.251  0.102  0.14   0.032 -0.249  0.061  0.5    0.026 -0.129  0.086
 -0.056  0.007  0.246 -0.043  0.097  0.035  0.071  0.3    0.063  0.084
 -0.005  0.089  0.089 -0.036 -0.123  0.201  0.257  0.08  -0.205  0.057
  0.418  0.135]
RGB projection [-0.576  0.227 -0.1  ]
pair 5 6 signed early-channel difference [-0.087  0.014  0.047 -0.051 -0.094  0.057  0.547 -0.018 -0.129  0.045
  0.038  0.145  0.248  0.137  0.102  0.048 -0.014  0.205  0.19   0.143
  0.073  0.036  0.104  0.136  0.007  0.133  0.326  0.136 -0.002  0.033
  0.486  0.165]
RGB projection [ 0.364 -0.603  0.071]

[passes left 37 of 50; replies left 72 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 19: Astra

I’ll resume the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.8285939693450928, 1.5387868881225586, -3.192148208618164, 4.351355075836182, 0.5524203181266785, -4.113402843475342, -3.86725115776062, -4.108798980712891], [3.3486533164978027, 0.831122100353241, -2.589224100112915, 3.927029609680176, 0.6865984797477722, -3.366631031036377, -3.28322172164917, -3.446132183074951], [-2.537120819091797, -1.4857220649719238, -1.0984902381896973, -2.629978656768799, 1.2302643060684204, 1.796256422996521, 0.04887739196419716, -2.2500200271606445], [-0.7694364786148071, 0.283072829246521, -2.5880286693573, -0.40073293447494507, 1.433171272277832, 0.5770619511604309, -0.6404558420181274, -2.863865852355957], [-2.650750160217285, 2.988675832748413, -0.09505153447389603, -0.9047719836235046, 3.3834633827209473, -4.479966640472412, -5.090468883514404, -2.6875205039978027], [-4.3017730712890625, -1.8548119068145752, -4.166127681732178, -5.2250237464904785, 0.4020005464553833, 4.854123115539551, 2.401413679122925, -3.364962339401245], [-1.6267327070236206, -0.07000312954187393, -4.598674297332764, -2.5894105434417725, 1.2784466743469238, 2.3243441581726074, 1.0389379262924194, -4.2231950759887695], [-2.203981876373291, -1.3251103162765503, 0.7762188911437988, -3.0452094078063965, -1.4819915294647217, 1.477297306060791, 1.7549163103103638, 1.2250787019729614], [3.1729576587677, -0.22272998094558716, -1.7921485900878906, 1.0535736083984375, -1.230663776397705, -1.7009687423706055, -0.7952387928962708, -1.8393802642822266], [2.510127067565918, -0.44442513585090637, -1.1638787984848022, 0.8930649757385254, -0.8434895277023315, -1.2761203050613403, -0.6458244919776917, -1.1436266899108887], [-3.767287492752075, -3.384449005126953, 3.602085828781128, -5.380189895629883, -3.9220283031463623, 1.6098097562789917, 2.6741175651550293, 4.108891487121582], [-3.3378217220306396, -3.0016252994537354, -0.9623278379440308, -4.184693813323975, -0.4026898145675659, 3.8239758014678955, 1.7293304204940796, -1.0114411115646362], [-0.2966170310974121, 0.5105063915252686, -1.3801525831222534, -1.3839247226715088, -0.12660083174705505, 0.318904846906662, 0.5695512294769287, -1.2433804273605347], [-2.3486287593841553, -1.244200587272644, -0.15174666047096252, -2.856220245361328, -0.6794023513793945, 1.9586745500564575, 1.1691207885742188, 0.09090439975261688], [-3.6850087642669678, -1.2222087383270264, -1.3494505882263184, -4.633827209472656, -0.12350746244192123, 2.9595448970794678, 2.0222651958465576, -1.3153278827667236], [-4.131041049957275, -4.352746963500977, 4.259430885314941, -5.802520751953125, -4.5740861892700195, 1.8871631622314453, 3.038336753845215, 4.914756774902344]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 20: Astra

Next is portrait batch 15.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.071239471435547, 0.8974785804748535, -3.4205994606018066, 4.448156833648682, 0.13188715279102325, -4.013037204742432, -3.638981819152832, -4.2103047370910645], [3.8179931640625, 0.2617805600166321, -2.5784618854522705, 4.3819990158081055, 0.6624529361724854, -3.39949893951416, -3.4379546642303467, -3.5092861652374268], [-0.9733183979988098, -0.7728778719902039, 1.3808468580245972, -1.9135050773620605, -1.3685474395751953, -0.08317695558071136, 0.6282182931900024, 1.2091435194015503], [-0.8889844417572021, 3.0749104022979736, -2.9171395301818848, -1.7545177936553955, 0.7836334705352783, -1.19720458984375, -0.9207726716995239, -2.625734806060791], [0.5467224717140198, 4.665804862976074, -3.2987008094787598, 0.5930820107460022, 2.151219367980957, -4.984807968139648, -4.71951961517334, -4.1768012046813965], [-2.2045278549194336, -1.5380580425262451, -2.290670156478882, -2.4587268829345703, 0.8011634349822998, 2.635251045227051, 0.8735909461975098, -2.3087096214294434], [-0.9608235955238342, -0.19443342089653015, -0.9780040383338928, -0.38119271397590637, 1.8071613311767578, -0.21920570731163025, -1.3560922145843506, -2.373311758041382], [-2.586838960647583, -2.702995777130127, 2.880011558532715, -2.5270330905914307, -1.6975380182266235, 0.7767611145973206, 0.4966573715209961, 2.444272518157959], [4.44428014755249, 1.5517765283584595, -3.591986656188965, 4.033285617828369, 0.5181190967559814, -3.8938076496124268, -3.6228747367858887, -4.499405384063721], [4.733174800872803, 1.1030800342559814, -3.163137435913086, 3.8334057331085205, -0.052544478327035904, -3.807161569595337, -3.334120273590088, -3.8465235233306885], [-2.848410129547119, -0.5986577272415161, 0.08070028573274612, -4.675906658172607, -1.9489753246307373, 1.7549450397491455, 2.837364435195923, 0.8441519737243652], [-1.0374643802642822, -0.6018342971801758, -2.7547597885131836, -0.596946120262146, 1.6845653057098389, 1.175858497619629, -0.6368482112884521, -3.2647712230682373], [0.5936212539672852, 0.9275766611099243, -2.012448310852051, 0.9026432037353516, 1.8401665687561035, -1.6510058641433716, -2.082101821899414, -3.0420005321502686], [-3.7158560752868652, -0.6094406247138977, -4.332807540893555, -4.19543981552124, 1.7289685010910034, 3.500993490219116, 1.0197358131408691, -4.475462436676025], [-3.5404796600341797, 0.10858670622110367, -2.912794828414917, -4.529443264007568, 0.12894414365291595, 2.981559991836548, 2.084439754486084, -1.9994306564331055], [-1.3634520769119263, -0.26632991433143616, -1.1164209842681885, -2.089804172515869, -0.1626879721879959, 1.3836486339569092, 1.2474398612976074, -0.7584301829338074]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 21: Astra

I’ll read the next pre-generated portraits.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.8570995330810547, 0.9009295701980591, -2.862536668777466, 4.433043003082275, 0.7927810549736023, -3.8904149532318115, -3.788820743560791, -3.7963874340057373], [4.295437812805176, 1.0485596656799316, -3.224881172180176, 4.568069934844971, 0.8946794271469116, -4.060739040374756, -3.959195613861084, -4.231105804443359], [-1.4034044742584229, -2.572597026824951, 0.9710234999656677, -2.625152111053467, -1.8532278537750244, 1.5264451503753662, 2.0338082313537598, 1.367058277130127], [-1.3367114067077637, -0.5353718996047974, -2.252434730529785, -1.3770272731781006, 0.7337803244590759, 1.605080008506775, 0.562450647354126, -2.0524404048919678], [-0.332166850566864, 2.840853214263916, -1.9033398628234863, -0.230527862906456, 1.6207138299942017, -2.9181008338928223, -2.5905845165252686, -2.484929084777832], [-2.839691400527954, 2.297362804412842, -5.049382209777832, -3.963240385055542, 0.5519365072250366, 1.8026857376098633, 1.6119346618652344, -3.5262949466705322], [-2.1171247959136963, -0.6766767501831055, -3.2119128704071045, -2.529757499694824, 1.4299771785736084, 2.1823556423187256, 0.7525005340576172, -3.401648998260498], [-3.1018574237823486, -2.649411678314209, 0.9566499590873718, -4.3545403480529785, -1.8895885944366455, 2.5656445026397705, 2.570115327835083, 1.3763242959976196], [4.32958984375, 0.27830833196640015, -2.5945281982421875, 2.085730791091919, -0.6163941621780396, -2.607588052749634, -2.0251660346984863, -2.858449697494507], [4.308870792388916, 0.4212934970855713, -2.53554105758667, 2.8221652507781982, -0.17791150510311127, -2.9678537845611572, -2.553487777709961, -2.929945707321167], [-2.8634772300720215, -0.7951169610023499, 1.5034844875335693, -2.3131651878356934, 0.623025119304657, -0.3035848140716553, -1.2162097692489624, -0.2926761507987976], [-2.560098648071289, -2.407167434692383, -0.3530270457267761, -2.920921564102173, -0.7494462728500366, 2.644439935684204, 1.286393404006958, -0.013868423178792], [0.8096395134925842, 2.9884626865386963, -3.1063342094421387, 0.3797183036804199, 1.6968168020248413, -2.984426498413086, -2.8562211990356445, -3.80434250831604], [-2.5598812103271484, 2.630425214767456, -3.9397289752960205, -3.55965518951416, 0.8868618607521057, 0.5737894177436829, 0.7119094729423523, -3.0794456005096436], [-2.1807472705841064, 1.5008881092071533, -3.407274007797241, -2.376573085784912, 2.008491277694702, 0.409891813993454, -0.27324676513671875, -3.737316846847534], [-2.2394747734069824, -2.3134570121765137, 1.5613083839416504, -2.8438429832458496, -1.263555884361267, 1.4308029413223267, 1.51886785030365, 1.405002236366272]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 22: Astra

Next is portrait batch 17.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.0649876594543457, 0.5864191651344299, -2.684298515319824, 5.220118999481201, 1.7905277013778687, -4.179627418518066, -4.773975849151611, -4.2139081954956055], [3.7891979217529297, 0.6000294089317322, -2.909395933151245, 5.038722038269043, 1.339613676071167, -4.0705952644348145, -4.333062648773193, -4.153129577636719], [-2.8914694786071777, -2.026144027709961, 3.750913143157959, -3.6088340282440186, -2.528581380844116, -0.151717871427536, 0.2081560492515564, 3.002047300338745], [-0.5345313549041748, 0.025823291391134262, -1.529750943183899, -0.007508760318160057, 1.2271556854248047, 0.24438777565956116, -0.807037889957428, -2.043109178543091], [0.5674225091934204, 4.216362953186035, -3.2558045387268066, 0.16837678849697113, 1.514075517654419, -4.0876970291137695, -3.5725414752960205, -3.7359066009521484], [-3.2297959327697754, -3.201603412628174, -1.4746780395507812, -3.794116973876953, -0.07521792501211166, 3.8611178398132324, 1.5321968793869019, -1.3878732919692993], [-1.6196690797805786, 1.148720622062683, -0.0007205083966255188, 1.1145838499069214, 4.08622932434082, -3.9066591262817383, -5.663463592529297, -3.5852317810058594], [-3.927370309829712, -3.552626371383667, 4.655178546905518, -4.230396747589111, -3.075934410095215, 0.743337869644165, 0.6440975666046143, 4.036397457122803], [3.7111246585845947, 1.2332661151885986, -2.5140457153320312, 2.755079984664917, -0.3068608045578003, -3.2106897830963135, -2.656024932861328, -3.044044256210327], [3.2131330966949463, 1.260267734527588, -2.2821905612945557, 2.258941411972046, -0.23367732763290405, -2.8243660926818848, -2.281310796737671, -2.7318150997161865], [-3.487722873687744, -1.9756383895874023, 2.418611764907837, -4.093940258026123, -1.540509819984436, 1.1909542083740234, 0.8177621960639954, 1.6934819221496582], [-2.942657232284546, -1.882145643234253, -1.3824458122253418, -3.9490530490875244, -0.8952518105506897, 3.3010199069976807, 2.1733667850494385, -0.7143254280090332], [0.07805311679840088, 1.2828989028930664, -1.2449660301208496, 0.6186964511871338, 1.5732773542404175, -1.8744004964828491, -2.1190805435180664, -2.162903070449829], [-2.614384174346924, -2.050020217895508, 1.2902023792266846, -2.984194278717041, -1.5070868730545044, 1.7010780572891235, 1.1712278127670288, 1.4665448665618896], [-3.9668021202087402, -1.1058486700057983, -1.7705879211425781, -5.28861141204834, -0.9015225172042847, 3.526576280593872, 2.668649196624756, -0.8730475902557373], [-3.7744760513305664, -3.5607755184173584, 3.8596065044403076, -4.500774383544922, -3.324885368347168, 1.4776860475540161, 1.631339430809021, 3.9540297985076904]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 23: Astra

I’ll read the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.199419021606445, 0.7637031078338623, -3.0028574466705322, 4.436046123504639, 1.1438649892807007, -3.796234607696533, -3.872680425643921, -4.165575981140137], [5.045996189117432, 0.9862692952156067, -3.419663906097412, 4.730125904083252, 0.5008704662322998, -4.2640275955200195, -3.9962711334228516, -4.314424514770508], [-1.9441862106323242, -1.4903439283370972, 0.33457595109939575, -3.425142526626587, -1.8194464445114136, 1.7117738723754883, 2.259063959121704, 0.8367231488227844], [-0.5672929286956787, 3.377924919128418, -3.525298833847046, -1.4698126316070557, 0.8492026925086975, -1.5298274755477905, -1.0709004402160645, -3.2391810417175293], [-0.9921082854270935, 3.4714889526367188, -1.702136754989624, -0.8141857385635376, 1.996080994606018, -3.533599615097046, -3.3476412296295166, -2.6553752422332764], [-4.336929798126221, -2.2146997451782227, -3.113734483718872, -5.529047966003418, -0.3095247447490692, 4.827584266662598, 2.7449896335601807, -2.3221523761749268], [-1.387150764465332, 0.9134568572044373, -4.906488418579102, -2.3125431537628174, 1.4084746837615967, 1.5485260486602783, 0.530678927898407, -4.527363300323486], [-1.72625732421875, -3.1521565914154053, 0.6791557669639587, -3.0301733016967773, -1.286285161972046, 2.2813453674316406, 2.044456958770752, 0.701151430606842], [3.950467109680176, 0.2507767379283905, -2.321878433227539, 1.9104267358779907, -0.6051921844482422, -2.374310255050659, -1.8010469675064087, -2.564422845840454], [3.302663564682007, 0.6175875663757324, -2.044523000717163, 1.9991719722747803, -0.6058558821678162, -2.38409423828125, -1.7551857233047485, -2.432701349258423], [-3.3156402111053467, -2.292363166809082, 3.555990219116211, -4.322185516357422, -2.8620657920837402, 0.675450325012207, 1.4909229278564453, 3.441014051437378], [-2.226482629776001, -0.7701922059059143, -3.206390857696533, -2.3360402584075928, 0.9924052357673645, 2.5550546646118164, 0.7505083680152893, -3.0210366249084473], [-0.5327398777008057, 1.6179516315460205, -0.4007421135902405, -0.15596988797187805, 1.9215108156204224, -2.7513344287872314, -3.087573528289795, -2.1044435501098633], [-4.050511837005615, -2.84794282913208, -3.4154410362243652, -5.191500663757324, 0.20231051743030548, 5.051703929901123, 2.514462471008301, -2.933478593826294], [-2.2439398765563965, 0.5991346836090088, -2.136047840118408, -1.7327821254730225, 2.5014142990112305, 0.24172112345695496, -1.2779780626296997, -3.536900758743286], [-2.74181866645813, -3.134828805923462, 3.118988513946533, -3.3752012252807617, -2.703449249267578, 1.0774585008621216, 1.4561971426010132, 3.262995481491089]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 24: Astra

These are the penultimate portrait variants.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.580974102020264, 1.2918384075164795, -3.4771127700805664, 4.619603157043457, 0.3936082124710083, -4.1995320320129395, -3.936537265777588, -4.300718307495117], [4.607359886169434, 0.38724464178085327, -3.0418875217437744, 4.394467353820801, 0.4864823520183563, -3.5804479122161865, -3.4784164428710938, -3.8742458820343018], [-1.7522690296173096, -2.2170534133911133, 1.8584495782852173, -3.117518424987793, -2.388453245162964, 0.9751693606376648, 1.7731505632400513, 2.088177442550659], [-1.8627065420150757, -2.036371946334839, -3.1197397708892822, -1.373692512512207, 2.1764097213745117, 2.257333993911743, -0.45433419942855835, -4.005490779876709], [-0.16218921542167664, 2.569951057434082, -1.6499087810516357, 0.09634467959403992, 1.5235322713851929, -2.7959280014038086, -2.702037811279297, -2.3858766555786133], [-4.991436958312988, 1.2096856832504272, -4.184018135070801, -6.701476573944092, -0.254887193441391, 3.475187301635742, 3.3539280891418457, -2.3732504844665527], [-2.4976208209991455, 1.066085696220398, -2.7481284141540527, -3.0800564289093018, 1.0022965669631958, 1.2487534284591675, 0.7149682641029358, -2.5632247924804688], [-2.124737024307251, -2.331921339035034, 2.4754884243011475, -2.0724222660064697, -1.2849069833755493, 0.5738512277603149, 0.26031413674354553, 1.860868215560913], [4.476471900939941, 1.9754565954208374, -3.5304312705993652, 3.761108875274658, 0.07666587829589844, -4.178604602813721, -3.618929386138916, -4.30145263671875], [3.8240549564361572, 1.4647958278656006, -2.90120530128479, 3.2753353118896484, 0.06343914568424225, -3.4677374362945557, -3.011099100112915, -3.534919023513794], [-3.447805643081665, 0.1712879091501236, -0.7100061774253845, -4.953860282897949, -1.0267142057418823, 1.8987535238265991, 2.327592372894287, -0.09050798416137695], [-1.766489863395691, -1.6232675313949585, 0.1860659122467041, -1.1145039796829224, 0.4369767904281616, 1.0136346817016602, -0.4269337058067322, -0.5112268924713135], [0.6453333497047424, 2.6378631591796875, -3.1001760959625244, 0.9550070762634277, 2.595862865447998, -3.2718911170959473, -3.541907787322998, -4.392535209655762], [-4.678430080413818, 1.1173070669174194, -0.47138115763664246, -4.879801273345947, 0.7166123390197754, 0.24282732605934143, 0.09537588059902191, -1.1101094484329224], [-3.1350460052490234, 0.032460011541843414, -2.5375168323516846, -3.4458651542663574, 1.0039324760437012, 2.19994854927063, 0.9177908301353455, -2.5152370929718018], [-2.305037498474121, -1.603100061416626, 1.4552555084228516, -3.058166027069092, -1.5543850660324097, 1.3290891647338867, 1.4879685640335083, 1.6142452955245972]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 25: Astra

This completes the predeclared portrait set.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.267518520355225, 1.0750759840011597, -3.3214304447174072, 4.881753444671631, 0.9887468218803406, -4.205604076385498, -4.155611038208008, -4.385787010192871], [5.310979843139648, 1.0687861442565918, -3.7159175872802734, 4.96270227432251, 0.8525900840759277, -4.494976997375488, -4.343421459197998, -4.707150936126709], [0.023490440100431442, 0.6978982090950012, -0.989759624004364, 0.9356424808502197, 1.6714671850204468, -1.425686001777649, -1.9400640726089478, -2.0636794567108154], [0.0809950977563858, 1.184727430343628, -2.687511444091797, 0.7731631994247437, 2.4379804134368896, -1.3574353456497192, -2.3067822456359863, -3.6010591983795166], [-2.1854352951049805, 4.079517841339111, -1.6020872592926025, -0.7338711023330688, 3.814911127090454, -5.059610843658447, -5.399511814117432, -3.7445755004882812], [-2.823953628540039, -2.605429172515869, -3.523127555847168, -3.2270419597625732, 1.3796823024749756, 3.790625810623169, 1.0505754947662354, -3.69313907623291], [-1.1161402463912964, -0.06656547635793686, -4.727705955505371, -1.5702037811279297, 2.181222677230835, 1.2827930450439453, -0.016328997910022736, -5.001241207122803], [-1.5632116794586182, -1.5175498723983765, -0.1427052915096283, -1.8924858570098877, 0.174786776304245, 1.4519517421722412, 0.813923180103302, -0.5556340217590332], [1.1758826971054077, -1.5690879821777344, 0.13690412044525146, -1.014169454574585, -2.349060535430908, -0.3888415992259979, 0.7630817294120789, 0.46703600883483887], [3.4376747608184814, 0.30899688601493835, -2.116549015045166, 1.9945552349090576, -0.42697298526763916, -2.210649251937866, -1.7117053270339966, -2.362773895263672], [-2.726853609085083, -2.6542961597442627, 2.818665027618408, -3.343611240386963, -2.4580981731414795, 1.005813479423523, 1.4856699705123901, 2.923837661743164], [-3.334191083908081, -2.4542620182037354, 0.7797783613204956, -4.463192462921143, -2.427269458770752, 2.599135637283325, 2.577317476272583, 1.6410654783248901], [1.1330081224441528, 2.0059854984283447, -2.4541046619415283, 0.4644721746444702, 0.6637461185455322, -1.8605995178222656, -1.6190046072006226, -2.5848982334136963], [-1.4426305294036865, 0.21008363366127014, -1.105704426765442, -1.3162264823913574, 1.1046013832092285, 0.4768540561199188, -0.3727118968963623, -1.7440731525421143], [-3.491456985473633, -0.2167205512523651, -2.76916766166687, -4.019922256469727, 1.1636072397232056, 2.364424467086792, 1.2273542881011963, -2.8646132946014404], [-2.832141399383545, -2.90242075920105, 2.63688063621521, -3.940168857574463, -2.780808448791504, 1.426590919494629, 2.350796937942505, 3.0307772159576416]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 26: Astra

I’ll now test the whole-animal illustrations, which were generated before any execution results.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1994431018829346, 1.4726073741912842, -2.4699172973632812, 2.4342405796051025, -0.2075139731168747, -3.037724733352661, -2.5575625896453857, -2.84066104888916], [3.8281588554382324, 2.252702474594116, -3.0448341369628906, 2.766900062561035, -0.19190187752246857, -4.000296115875244, -3.4907548427581787, -3.4894158840179443], [-3.140000343322754, -0.8030992150306702, 2.9581737518310547, -2.592496156692505, -0.441560298204422, -1.2039633989334106, -1.7259079217910767, 1.090222716331482], [-2.010955572128296, -2.012988567352295, 0.34740298986434937, -2.336409568786621, -0.9545006155967712, 1.956887125968933, 1.0616555213928223, 0.5555107593536377], [-0.2973771095275879, 4.211612224578857, -2.354820728302002, -1.4968125820159912, 0.8929132223129272, -3.488250255584717, -2.7085957527160645, -2.6752281188964844], [-3.259127378463745, -0.9374414682388306, -0.9802224040031433, -4.0859375, -0.7439465522766113, 2.564338445663452, 1.8263652324676514, -0.32567232847213745], [-1.8539891242980957, 0.8870112895965576, 1.2648038864135742, -1.2781121730804443, 0.6703358888626099, -2.060619831085205, -2.2901034355163574, -0.2854110896587372], [-2.697216749191284, -1.2534010410308838, 3.113276481628418, -2.4287161827087402, -1.08040452003479, -0.7053393721580505, -1.0602455139160156, 1.7194111347198486], [4.316657543182373, 1.6385403871536255, -3.1831753253936768, 3.3419318199157715, -0.3693617880344391, -3.823410987854004, -3.2393293380737305, -3.761659622192383], [6.187027931213379, 2.0678489208221436, -4.261838912963867, 4.494334697723389, -0.5559673309326172, -5.344311714172363, -4.55640172958374, -4.999393939971924], [-1.9608945846557617, -0.23389771580696106, 1.7940528392791748, -2.536116361618042, -1.0142931938171387, -0.42441868782043457, -0.1906350702047348, 1.1760921478271484], [-0.12394241988658905, 0.7648131251335144, -0.5002958178520203, 0.9085264801979065, 1.1947729587554932, -1.6525511741638184, -2.251357316970825, -1.2935184240341187], [0.28644484281539917, 3.5933585166931152, -1.6685986518859863, -0.23191013932228088, 1.4749644994735718, -4.397974967956543, -4.028384208679199, -2.692925453186035], [-3.6106510162353516, 0.9590784311294556, 0.08997861295938492, -4.172948360443115, -0.03058435581624508, 0.17980042099952698, 0.2814667820930481, -0.22384481132030487], [-2.539886474609375, 0.8900277018547058, 1.0329997539520264, -2.699683666229248, 0.1264340579509735, -1.0685230493545532, -0.9964419603347778, 0.07801182568073273], [-1.3344446420669556, 0.8447744250297546, 0.5685316920280457, -1.7362189292907715, -0.22549401223659515, -0.9011074900627136, -0.6279196739196777, 0.14242886006832123]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 27: Astra

I’ll continue the fixed whole-animal series.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.369105339050293, 0.49873170256614685, -2.6437461376190186, 3.309222459793091, -0.4852892756462097, -3.2936525344848633, -2.6554176807403564, -3.0423049926757812], [4.298471927642822, 1.3431897163391113, -3.073582410812378, 3.818725347518921, -0.1024508997797966, -4.033694267272949, -3.5532915592193604, -3.647003650665283], [-1.859581708908081, -0.6157720685005188, 1.8380147218704224, -2.7247939109802246, -1.2205647230148315, -0.11019295454025269, 0.3595377206802368, 1.2526166439056396], [1.0786004066467285, 0.3552328050136566, -2.1039066314697266, 1.7497864961624146, 1.9572625160217285, -1.3365479707717896, -2.284924268722534, -2.9306325912475586], [-2.0164830684661865, 2.9679934978485107, -1.0865142345428467, -2.90496563911438, 0.6019196510314941, -1.8521848917007446, -1.1193442344665527, -1.3139413595199585], [-5.554945945739746, -3.7430827617645264, -4.164450168609619, -6.947831630706787, 0.03304920718073845, 6.61122465133667, 3.2380573749542236, -3.5419538021087646], [-2.121389389038086, 0.4530791640281677, -0.975382387638092, -3.1229588985443115, -0.4949096143245697, 1.2629183530807495, 1.3797446489334106, -0.4819592237472534], [-3.531464099884033, -2.2577250003814697, 1.0742664337158203, -4.845297813415527, -2.3491969108581543, 2.5905187129974365, 2.586167573928833, 1.6598827838897705], [3.423001766204834, -0.9702882766723633, -2.384824275970459, 1.0719165802001953, -1.4321413040161133, -1.258962631225586, -0.3602125644683838, -2.1229469776153564], [2.8354175090789795, 0.1382407397031784, -3.25384783744812, 0.7996038198471069, -0.645663857460022, -1.146152377128601, -0.5109237432479858, -3.014622688293457], [-2.8380672931671143, -0.2215234935283661, 1.2488138675689697, -4.303112506866455, -1.732719898223877, 0.7133030891418457, 1.5524039268493652, 1.3053174018859863], [-5.163525581359863, -2.7484755516052246, -3.9467198848724365, -6.445127487182617, -0.18021799623966217, 5.8485212326049805, 3.089608907699585, -3.0291500091552734], [0.5169890522956848, 1.5450931787490845, -1.772538185119629, -1.1059672832489014, -0.09846740961074829, -1.1441653966903687, -0.44127339124679565, -1.7863671779632568], [-3.780137062072754, -1.8225337266921997, 0.9701085686683655, -5.072751045227051, -2.2922184467315674, 2.4768636226654053, 2.5641231536865234, 1.680871605873108], [-2.6270651817321777, 0.7417978048324585, -0.16804687678813934, -2.7998602390289307, 0.4216599464416504, 0.1056976243853569, -0.07694782316684723, -0.8014917373657227], [-3.385258197784424, -2.4659616947174072, 3.3963963985443115, -4.656432151794434, -3.196028232574463, 1.1057467460632324, 1.8140196800231934, 3.5676968097686768]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 28: Astra

Next is the third whole-animal batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.621588706970215, 2.0794620513916016, -4.008291721343994, 4.342801570892334, -0.41684430837631226, -5.047203063964844, -4.349802494049072, -4.738787651062012], [6.512313365936279, 1.490196704864502, -4.135951042175293, 4.573448657989502, -0.7795035243034363, -5.108880519866943, -4.239487648010254, -4.858270168304443], [-0.9578506350517273, 0.8288601040840149, 0.9620810151100159, -1.4925627708435059, -0.3057880103588104, -1.4606214761734009, -1.1091253757476807, 0.1573895514011383], [-0.6808820366859436, 3.5557167530059814, -2.427076578140259, -1.6591862440109253, 0.7700068354606628, -2.3492958545684814, -1.7004289627075195, -2.413330316543579], [1.0800224542617798, 4.614718437194824, -3.276662826538086, -0.19001135230064392, 1.0920876264572144, -4.486644744873047, -3.808316469192505, -3.7859034538269043], [-2.96453857421875, -0.5409805178642273, -2.160465717315674, -3.7758238315582275, -0.08246615529060364, 2.808359146118164, 1.7685179710388184, -1.473747730255127], [-0.7784373760223389, 2.7232067584991455, -1.6518782377243042, -0.5427621006965637, 1.732712745666504, -2.471550941467285, -2.538672685623169, -2.513901948928833], [-0.3010028004646301, 0.8630237579345703, 0.40355196595191956, 0.01413271576166153, 0.5439898371696472, -1.665300726890564, -1.6115922927856445, -0.521559476852417], [6.2222208976745605, 1.4831962585449219, -4.035104751586914, 4.744289398193359, -0.71025550365448, -5.048474311828613, -4.297694683074951, -4.7798871994018555], [4.776129245758057, 2.7179617881774902, -3.845892906188965, 2.925191879272461, -0.4874400198459625, -4.4989471435546875, -3.686321496963501, -4.429837703704834], [-2.7930495738983154, 0.5183741450309753, -0.1411357820034027, -3.641688346862793, -0.4531910717487335, 0.74512779712677, 1.0410728454589844, -0.11749884486198425], [1.000142216682434, -0.7194828391075134, -2.7801151275634766, 1.3997352123260498, 2.730242967605591, -0.3379991948604584, -2.1752829551696777, -4.051086902618408], [1.520866870880127, 4.1014814376831055, -3.1729307174682617, 0.3411834239959717, 0.9204873442649841, -4.265825271606445, -3.6743171215057373, -3.7573788166046143], [-2.343604326248169, 2.2561986446380615, -5.063253402709961, -2.8498175144195557, 2.492492198944092, 0.7324637174606323, -0.578755795955658, -5.197778701782227], [-2.235393762588501, 2.4570131301879883, -2.4425129890441895, -2.9891905784606934, 0.8452528119087219, -0.066183902323246, -0.063990518450737, -2.208209991455078], [-2.741231918334961, -1.2915328741073608, -0.7183042168617249, -3.6510448455810547, -0.8536601066589355, 2.535656213760376, 1.8434182405471802, -0.1971023678779602]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 29: Astra

I’ll continue the unchanged whole-animal probes.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.754586219787598, 0.36523962020874023, -2.9186978340148926, 4.181700706481934, -0.11576106399297714, -3.798024892807007, -3.4279699325561523, -3.248980760574341], [4.596133708953857, 1.7313730716705322, -3.684830904006958, 3.9023866653442383, -0.12511810660362244, -4.288570880889893, -3.7668325901031494, -4.099887371063232], [-2.4001457691192627, -0.06609537452459335, 1.462475061416626, -2.791883945465088, -0.5627228021621704, -0.4639534652233124, -0.034847795963287354, 0.6892101168632507], [-1.6244075298309326, -2.7732431888580322, -1.8058069944381714, -1.7675119638442993, 0.8703547120094299, 2.586101770401001, 0.47393107414245605, -2.1760623455047607], [-2.42828631401062, 3.5150718688964844, -4.119184494018555, -3.130807876586914, 1.8597369194030762, -0.7885293364524841, -0.7789480686187744, -3.9389052391052246], [-3.250431776046753, 0.6885559558868408, -3.673485279083252, -4.165184497833252, 0.13875840604305267, 2.7113544940948486, 2.2270898818969727, -2.326054096221924], [-0.4756253957748413, 1.051344394683838, -2.0461130142211914, -0.6956591010093689, 1.0243290662765503, -0.21516671776771545, -0.5131170153617859, -2.3172383308410645], [-2.6654913425445557, -1.597255825996399, 1.3104491233825684, -3.8671796321868896, -1.886184811592102, 1.6242172718048096, 2.1674742698669434, 1.60794997215271], [3.892733335494995, 0.5764906406402588, -3.073003053665161, 3.4814131259918213, 0.1457352340221405, -2.9483814239501953, -2.7362678050994873, -3.6471126079559326], [3.9776265621185303, 0.9557527899742126, -3.524507999420166, 3.4283318519592285, 0.13520298898220062, -3.0873000621795654, -2.79518723487854, -3.919064998626709], [-2.5437307357788086, 2.3515543937683105, 0.01247677206993103, -2.35390305519104, 1.4857128858566284, -2.406468629837036, -2.3421311378479004, -1.4107881784439087], [2.1464221477508545, 0.9832968711853027, -2.2422752380371094, 3.986922264099121, 1.5885859727859497, -3.7436728477478027, -4.33751916885376, -3.0306878089904785], [2.0712337493896484, 3.0160300731658936, -5.2760233879089355, 0.577895998954773, 1.041790246963501, -2.5073788166046143, -2.094890594482422, -5.212525367736816], [-3.3691601753234863, 0.9256473779678345, -3.6648762226104736, -4.0439772605896, 0.8319999575614929, 2.431885004043579, 1.446300983428955, -2.8021485805511475], [-0.6165781021118164, 2.0518369674682617, -1.417881965637207, -0.33584052324295044, 1.5510680675506592, -2.0810024738311768, -2.0561904907226562, -2.3076789379119873], [-0.6270731091499329, 0.1187918484210968, 1.1957868337631226, -1.9735140800476074, -1.5060077905654907, -0.8523598909378052, 0.19159506261348724, 1.030487060546875]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 30: Astra

Next is whole-animal batch 5.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.316072463989258, 1.4332833290100098, -3.58786940574646, 4.505013465881348, -0.3010442554950714, -4.6434407234191895, -4.0812225341796875, -4.26543664932251], [5.82110595703125, 1.5638344287872314, -3.828655481338501, 4.816442012786865, -0.371463805437088, -5.175647735595703, -4.576063632965088, -4.519848823547363], [-1.8857232332229614, 0.3859815299510956, 1.9731488227844238, -1.9260666370391846, -0.2873186469078064, -1.8036335706710815, -1.7593024969100952, 0.5484475493431091], [1.6185131072998047, 1.5288923978805542, -2.3426241874694824, 2.0828986167907715, 0.9005234837532043, -2.2712786197662354, -2.381610631942749, -2.8127870559692383], [-1.1742072105407715, 3.476504325866699, -0.957443118095398, -1.6978557109832764, 1.2605429887771606, -3.5736565589904785, -3.0734684467315674, -1.8187655210494995], [-2.5901687145233154, -1.8907370567321777, -0.45916736125946045, -3.123992681503296, -0.7330687642097473, 2.5321240425109863, 1.4107519388198853, -0.1307743489742279], [-2.063272714614868, 0.7446377277374268, 1.0115985870361328, 0.13051477074623108, 2.5606818199157715, -3.1037204265594482, -4.415316581726074, -1.8927720785140991], [-1.8695650100708008, -0.4491046369075775, 2.0865190029144287, -1.243301510810852, -0.19625703990459442, -1.2053534984588623, -1.6334091424942017, 0.7047964334487915], [3.447767496109009, 1.561568021774292, -2.5585148334503174, 2.5901148319244385, -0.3047560453414917, -3.278568744659424, -2.7858612537384033, -2.9780564308166504], [5.078375816345215, 1.5356372594833374, -3.3466637134552, 3.4252867698669434, -0.6648721098899841, -4.216517925262451, -3.4790706634521484, -3.8929882049560547], [-3.622964382171631, -1.1176167726516724, 2.316159963607788, -4.097718238830566, -1.3392678499221802, 0.5962222814559937, 0.41425246000289917, 1.5848106145858765], [-2.690774440765381, -1.6730772256851196, 1.5826811790466309, -3.5345911979675293, -2.1515138149261475, 1.4691940546035767, 1.6601239442825317, 1.9979255199432373], [0.1585877686738968, 3.1131255626678467, -1.2767280340194702, -0.29173704981803894, 1.1393132209777832, -3.666200876235962, -3.3389925956726074, -2.0698812007904053], [-2.679109811782837, -2.249591588973999, 1.5788692235946655, -3.0303683280944824, -1.6855731010437012, 1.639938235282898, 1.1704983711242676, 1.7526006698608398], [-2.388059616088867, 0.025799252092838287, 0.6799644827842712, -3.073939323425293, -0.7656003832817078, 0.5297026038169861, 0.6771097183227539, 0.6219120025634766], [-2.753836154937744, -2.2020609378814697, 2.649233818054199, -3.1634891033172607, -2.1511316299438477, 0.8836362957954407, 0.9067462682723999, 2.61089825630188]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 31: Astra

I’ll continue the remaining whole-animal variants.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6088342666625977, 1.0068044662475586, -2.0023059844970703, 1.9767537117004395, -0.2702660858631134, -2.384770631790161, -1.8888150453567505, -2.245048761367798], [6.0483808517456055, 1.3455954790115356, -4.123954772949219, 4.5129194259643555, -0.6453393697738647, -4.834765434265137, -4.036928653717041, -4.712006568908691], [-2.336890459060669, -1.5239397287368774, 1.3069841861724854, -3.9923899173736572, -2.36606502532959, 1.4435925483703613, 2.1551568508148193, 1.668535590171814], [-2.3773036003112793, -0.3553239405155182, -0.28825733065605164, -3.189812660217285, -1.0939252376556396, 1.493827223777771, 1.5442874431610107, 0.357763409614563], [-0.632112443447113, 3.718942880630493, -2.9804770946502686, -1.394350528717041, 1.52885901927948, -2.8112387657165527, -2.4196271896362305, -3.3886208534240723], [-3.99935245513916, -2.429884433746338, -2.0041303634643555, -5.381742000579834, -0.8215504288673401, 4.436819553375244, 2.852215051651001, -1.3223196268081665], [-0.05699155479669571, 0.6161234378814697, -1.2659834623336792, -0.9284725189208984, 0.16319897770881653, -0.11280705034732819, 0.042811211198568344, -1.4475536346435547], [-2.7890524864196777, -2.5074615478515625, 1.2490769624710083, -4.395988464355469, -2.365945816040039, 2.280938148498535, 2.501573085784912, 1.6374096870422363], [1.6448498964309692, 0.48824694752693176, -2.4461300373077393, 0.20037071406841278, -0.8672306537628174, -0.7762009501457214, -0.0012013241648674011, -2.165422201156616], [3.1559159755706787, 1.332035779953003, -3.1489052772521973, 1.3715870380401611, -0.7800306081771851, -2.251446485519409, -1.395370602607727, -3.2314558029174805], [-2.811164617538452, -0.9222779273986816, 1.6427618265151978, -4.147178649902344, -1.9316613674163818, 1.0576775074005127, 1.5511205196380615, 1.6221215724945068], [-1.7470639944076538, -1.4292067289352417, -2.0928046703338623, -1.8605378866195679, 0.5074134469032288, 2.2984883785247803, 0.8534709215164185, -1.8907612562179565], [-0.9103100299835205, 2.95676589012146, -2.4761106967926025, -1.3549737930297852, 1.6716667413711548, -2.0182600021362305, -2.1063809394836426, -3.1398303508758545], [-4.952127933502197, -1.3173537254333496, -4.461851596832275, -6.306087017059326, 0.03146840259432793, 5.246461868286133, 3.140092611312866, -3.2456281185150146], [-1.3232123851776123, 2.2022392749786377, -2.5588464736938477, -2.4688847064971924, 0.21143275499343872, -0.040222205221652985, 0.3673446774482727, -2.1624972820281982], [-2.7010622024536133, -1.8554093837738037, 2.8029959201812744, -3.7435178756713867, -2.523292064666748, 0.7896533608436584, 1.3519337177276611, 2.8516130447387695]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 32: Astra

Next is whole-animal batch 7.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.557169437408447, 1.45029878616333, -3.423029899597168, 4.082973957061768, 0.06030742824077606, -4.014737129211426, -3.523423910140991, -4.153863906860352], [5.310123443603516, 2.0000126361846924, -3.8859379291534424, 3.967702627182007, -0.2448190152645111, -4.627346515655518, -3.927762508392334, -4.580713748931885], [-1.6160309314727783, -0.32742029428482056, 1.6677484512329102, -2.481365203857422, -1.2517259120941162, -0.11824947595596313, 0.4677863121032715, 1.2837649583816528], [1.128709077835083, -1.0753880739212036, -2.432598352432251, 1.2597541809082031, 2.2628302574157715, -0.011125758290290833, -1.6359145641326904, -3.4372215270996094], [-0.5685606002807617, 3.950373888015747, -2.2542672157287598, -1.6948009729385376, 0.8964147567749023, -3.1441164016723633, -2.353658437728882, -2.586883544921875], [-3.5523226261138916, -0.24202144145965576, -2.295942544937134, -4.9114990234375, -0.9810503125190735, 3.0899431705474854, 2.7150094509124756, -0.917435884475708], [-1.0158982276916504, 0.9972161650657654, -0.71516352891922, -1.1002087593078613, 0.8079494833946228, -0.5526612997055054, -0.6779890060424805, -1.34677255153656], [-1.45482337474823, -0.4747793972492218, 1.7920650243759155, -1.4784440994262695, -0.6295070052146912, -0.5501579642295837, -0.5138527750968933, 0.9625895619392395], [5.326746940612793, 1.2456477880477905, -3.318206787109375, 3.8374316692352295, -0.7710762619972229, -4.270573616027832, -3.5365326404571533, -3.9305479526519775], [5.500227928161621, 1.8492778539657593, -3.907702684402466, 3.67317271232605, -0.6142610907554626, -4.394099235534668, -3.566176652908325, -4.628116607666016], [-1.7287462949752808, 1.563627004623413, -0.0515720471739769, -2.7004942893981934, -0.24320761859416962, -0.7379609942436218, -0.21012447774410248, -0.23439490795135498], [-1.859042763710022, -1.1762665510177612, 0.1561286449432373, -1.7848540544509888, -0.10319393873214722, 1.2295879125595093, 0.2052002251148224, -0.11082270741462708], [1.1140128374099731, 4.236807823181152, -2.897109031677246, 0.024361316114664078, 1.2319992780685425, -4.551535606384277, -3.956298828125, -3.5770699977874756], [-3.5039830207824707, 2.706587076187134, -2.625110149383545, -4.925012111663818, 0.3574632406234741, 0.6254321932792664, 1.114134669303894, -1.939575433731079], [-2.479491710662842, 1.0429561138153076, -1.7466397285461426, -2.9831862449645996, 0.7168421149253845, 0.9129945635795593, 0.5720069408416748, -1.7477796077728271], [-0.6123409867286682, 1.9983588457107544, -1.684236764907837, -1.0793501138687134, 0.5896295309066772, -0.8576744198799133, -0.6785638332366943, -1.6629176139831543]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 33: Astra

I’ll check whether individual head features support the apparent pairs or a four-cycle. This uses classifier weights only, not the probe responses.

```python
# WHY: Inspect which output rows share positive support in head-weight columns.
# This is a weight-only structural diagnostic, not a fit to observed behavior.
import numpy as np
F=np.asarray(W["fc2_w"])
H=F@W["fc1_w"]
for name,M in [("fc2",F),("fc2 @ fc1",H)]:
    order=np.argsort(M,axis=0)[::-1]
    print("\n",name)
    for quad in [[0,1,3,4],[2,5,6,7]]:
        C=np.zeros((8,8))
        counts=np.zeros((8,8),int)
        top_counts=np.zeros(8,int)
        for k in range(M.shape[1]):
            a,b=order[:2,k]
            if a in quad and b in quad:
                gap=M[b,k]-M[order[2,k],k]
                C[a,b]+=max(0,gap); C[b,a]+=max(0,gap)
                counts[a,b]+=1; counts[b,a]+=1
            if order[0,k] in quad: top_counts[order[0,k]]+=1
        print("quad",quad,"top-output counts",top_counts[quad])
        print("top-two pair counts\n",counts[np.ix_(quad,quad)])
        print("top-two gap weights\n",np.round(C[np.ix_(quad,quad)],3))
    for j in range(8):
        margin=M[j]-np.max(np.delete(M,j,axis=0),axis=0)
        ids=np.argsort(margin)[-5:][::-1]
        print("unit",j,"specialist columns",ids,
              "contrasts",np.round(margin[ids],3))
        print(np.round(M[:,ids].T,3))
```

> **Reviewer note on this step (code): allowed.** It compares head-weight columns, which is structural analysis of the weights only.

**Test harness** (ran the program)

~~~~text

 fc2
quad [0, 1, 3, 4] top-output counts [17 11 22 16]
top-two pair counts
 [[ 0  7 12  4]
 [ 7  0  5  9]
 [12  5  0  9]
 [ 4  9  9  0]]
top-two gap weights
 [[0.    0.143 0.181 0.067]
 [0.143 0.    0.036 0.221]
 [0.181 0.036 0.    0.163]
 [0.067 0.221 0.163 0.   ]]
quad [2, 5, 6, 7] top-output counts [18 12 14 18]
top-two pair counts
 [[ 0  2  4 12]
 [ 2  0 11  2]
 [ 4 11  0  3]
 [12  2  3  0]]
top-two gap weights
 [[0.    0.001 0.054 0.384]
 [0.001 0.    0.288 0.053]
 [0.054 0.288 0.    0.013]
 [0.384 0.053 0.013 0.   ]]
unit 0 specialist columns [ 71  81 109  78 117] contrasts [0.079 0.067 0.063 0.059 0.046]
[[ 0.099 -0.001 -0.067  0.02   0.01  -0.06  -0.065 -0.024]
 [ 0.108 -0.036 -0.067  0.034  0.031 -0.036  0.042 -0.011]
 [ 0.1   -0.089 -0.027  0.036  0.016 -0.004  0.037 -0.084]
 [ 0.103  0.043 -0.025 -0.01  -0.101 -0.081 -0.054  0.036]
 [ 0.08   0.029 -0.014  0.035 -0.087 -0.073 -0.002 -0.158]]
unit 1 specialist columns [ 11 106  67   0   2] contrasts [0.058 0.052 0.046 0.036 0.023]
[[ 0.046  0.104 -0.063 -0.054 -0.019 -0.089 -0.098 -0.001]
 [-0.03   0.114  0.062 -0.078  0.055  0.004 -0.046 -0.049]
 [ 0.063  0.109  0.063 -0.064 -0.    -0.139  0.041  0.009]
 [-0.008  0.083 -0.105  0.007  0.047 -0.007 -0.025 -0.01 ]
 [ 0.031  0.082  0.042  0.045  0.058 -0.145 -0.134 -0.07 ]]
unit 2 specialist columns [ 99 116  94  85  19] contrasts [0.067 0.055 0.049 0.041 0.03 ]
[[-0.117 -0.072  0.116 -0.128  0.011  0.031  0.042  0.049]
 [-0.103 -0.134  0.095 -0.021 -0.117  0.04   0.016  0.039]
 [-0.12  -0.079  0.08   0.006  0.032  0.028 -0.061  0.027]
 [-0.021 -0.033  0.079 -0.026  0.038 -0.149 -0.157 -0.008]
 [-0.072 -0.014  0.099 -0.096 -0.007 -0.07   0.069  0.038]]
unit 3 specialist columns [114  82  33 104  92] contrasts [0.101 0.092 0.082 0.04  0.04 ]
[[-0.095 -0.072 -0.085  0.073 -0.028 -0.061 -0.054 -0.062]
 [ 0.014 -0.018 -0.069  0.119 -0.1    0.027 -0.047 -0.084]
 [ 0.015 -0.021 -0.058  0.097 -0.038 -0.036 -0.067 -0.053]
 [-0.05  -0.031  0.039  0.106 -0.092 -0.016  0.065 -0.046]
 [ 0.02   0.052  0.001  0.121  0.081 -0.102 -0.079  0.003]]
unit 4 specialist columns [ 42 123  41 105  91] contrasts [0.076 0.063 0.04  0.039 0.025]
[[-0.121 -0.015 -0.067 -0.018  0.061 -0.115 -0.122 -0.106]
 [-0.047  0.038 -0.04   0.007  0.101 -0.089 -0.118 -0.096]
 [ 0.011 -0.011  0.049  0.01   0.089 -0.081 -0.095 -0.077]
 [-0.051  0.022 -0.028 -0.061  0.061 -0.083 -0.1   -0.006]
 [-0.001 -0.059 -0.089 -0.079  0.063  0.037 -0.016 -0.091]]
unit 5 specialist columns [ 95  60 122  27  58] contrasts [0.065 0.058 0.046 0.043 0.033]
[[-0.113  0.021 -0.177 -0.088  0.02   0.087  0.018 -0.098]
 [-0.038 -0.024 -0.087  0.042  0.029  0.114  0.056  0.007]
 [-0.081 -0.02  -0.1   -0.104  0.03   0.08   0.034 -0.122]
 [-0.109 -0.032 -0.07  -0.114 -0.067  0.068  0.025 -0.006]
 [-0.124 -0.126 -0.007 -0.121 -0.068  0.026 -0.007 -0.041]]
unit 6 specialist columns [80 49 10 97 73] contrasts [0.072 0.065 0.051 0.048 0.028]
[[ 0.011 -0.111 -0.055 -0.054 -0.117  0.008  0.083 -0.01 ]
 [-0.009 -
... [4304 more characters in messages.jsonl]
~~~~

### Step 34: Astra

I’ll finish the remaining whole-animal batches.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.126919746398926, 0.7318597435951233, -3.1540236473083496, 5.344692230224609, 1.248956322669983, -4.396337509155273, -4.563459873199463, -4.1512932777404785], [5.495180130004883, 2.202824592590332, -4.738330841064453, 5.297297477722168, 0.42701759934425354, -5.2769012451171875, -4.805577278137207, -5.5221099853515625], [-2.255500555038452, 1.3119874000549316, -0.17336125671863556, -2.4290592670440674, 0.691133439540863, -0.8679930567741394, -0.657966136932373, -0.971152663230896], [3.054799795150757, 0.41616401076316833, -2.700319290161133, 5.068642616271973, 1.7595609426498413, -3.794419527053833, -4.384025573730469, -4.026638507843018], [-2.348886251449585, 4.185023784637451, -4.167985916137695, -2.366621732711792, 3.4396817684173584, -2.5052833557128906, -3.1550023555755615, -5.301292896270752], [-4.009173393249512, -3.575620174407959, -3.248851776123047, -4.680758953094482, 1.179129958152771, 4.806251049041748, 1.5962084531784058, -3.704127550125122], [-0.623795747756958, 1.4569565057754517, -1.019874930381775, -0.49237993359565735, 0.9754307270050049, -1.019515037536621, -1.191760778427124, -1.5706191062927246], [-1.658860683441162, -0.540924608707428, 1.5933961868286133, -1.8607566356658936, -0.7585076689720154, -0.023573070764541626, 0.2374609261751175, 1.0758216381072998], [4.181482791900635, -0.20787066221237183, -2.751523494720459, 3.1848983764648438, -0.34392979741096497, -2.651503086090088, -2.346142530441284, -3.0512304306030273], [4.671876907348633, 0.5545347929000854, -4.0746026039123535, 2.66672420501709, -0.5366289615631104, -2.802671194076538, -2.2729649543762207, -4.061923503875732], [-1.9996228218078613, 0.5140208005905151, 0.5840651988983154, -3.08156156539917, -0.9078122973442078, 0.09819734841585159, 0.8319098353385925, 0.5223195552825928], [-2.165060520172119, -0.8286404609680176, -3.7730886936187744, -2.7643189430236816, 0.9974549412727356, 2.846759796142578, 1.3394386768341064, -3.30556583404541], [-0.3361263871192932, 2.5341596603393555, -4.193878173828125, -1.177722692489624, 2.0453693866729736, -1.5368735790252686, -1.6020451784133911, -4.586953163146973], [-1.9369771480560303, 0.7411576509475708, 1.0510624647140503, -1.2751108407974243, 0.6637706756591797, -1.4349132776260376, -1.6669023036956787, -0.25428271293640137], [-1.1709750890731812, 1.9115214347839355, -0.6355361342430115, -0.014043834060430527, 2.3673925399780273, -2.589754819869995, -3.198814868927002, -2.3425991535186768], [-2.0753583908081055, -0.7017181515693665, 1.858177900314331, -3.6202850341796875, -2.157407283782959, 0.39904776215553284, 1.5978574752807617, 1.9517468214035034]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 35: Astra

Next is whole-animal batch 9.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.684760093688965, 1.0516135692596436, -3.1042397022247314, 4.203814506530762, -0.19614548981189728, -4.09909725189209, -3.6598355770111084, -3.6922733783721924], [6.120697021484375, 1.9317026138305664, -4.251323699951172, 5.041077136993408, -0.3104819357395172, -5.5006537437438965, -4.862164497375488, -5.001415252685547], [-2.9091885089874268, 0.048236001282930374, 2.5490872859954834, -2.2871406078338623, 0.13008734583854675, -1.9877160787582397, -2.3700878620147705, 0.45526760816574097], [-2.0220441818237305, 3.398878812789917, -1.6231939792633057, -2.7980940341949463, 0.9665359258651733, -2.126077890396118, -1.501444697380066, -1.7773979902267456], [2.209697723388672, 3.650505304336548, -2.5752170085906982, 1.2689220905303955, 0.7392278909683228, -4.844400405883789, -4.320875644683838, -3.3264095783233643], [-3.0857300758361816, -2.209402084350586, -0.15160222351551056, -3.7364041805267334, -1.1621075868606567, 2.8513753414154053, 1.6934361457824707, 0.2883197069168091], [-1.1344413757324219, 1.9213616847991943, 0.09153489023447037, -0.16782166063785553, 1.8589650392532349, -2.998530149459839, -3.302877902984619, -1.5870012044906616], [-1.719192385673523, 0.0054735466837882996, 1.8351160287857056, -1.1520159244537354, 0.04813634231686592, -1.538171410560608, -1.8630850315093994, 0.37854814529418945], [4.845814228057861, 1.7854409217834473, -3.4473724365234375, 4.035584926605225, -0.29361656308174133, -4.499052047729492, -3.962414264678955, -4.127142906188965], [4.194672107696533, 2.4188807010650635, -3.3316588401794434, 2.9915175437927246, -0.23787812888622284, -4.318388938903809, -3.73337984085083, -3.84390926361084], [-2.668290138244629, 0.46493634581565857, 0.9206345081329346, -3.08270001411438, -0.2770722508430481, -0.2213321030139923, -0.18555445969104767, 0.2757166028022766], [-1.3406790494918823, -2.0204756259918213, 0.32129615545272827, -1.3533848524093628, -0.4998518228530884, 1.4821540117263794, 0.4589881896972656, 0.278184175491333], [1.503124713897705, 4.5039286613464355, -2.9401185512542725, 0.30293041467666626, 1.1326161623001099, -4.995471477508545, -4.378011703491211, -3.65134859085083], [-3.4542317390441895, -0.757668673992157, -1.1126776933670044, -4.2527618408203125, -0.23573961853981018, 2.6162309646606445, 1.4279212951660156, -0.8285408020019531], [-2.4449338912963867, 0.7642578482627869, 0.25219595432281494, -3.026991844177246, -0.2314251810312271, 0.015118882060050964, 0.1777719110250473, -0.00011868774890899658], [-1.9065711498260498, -0.977250337600708, 2.0130879878997803, -2.2798221111297607, -1.3444856405258179, -0.029863886535167694, 0.05998946726322174, 1.6187093257904053]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 36: Astra

I’ll read whole-animal batch 10.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3475687503814697, 0.9772694706916809, -1.8614718914031982, 1.3815163373947144, -0.5538098812103271, -2.1263582706451416, -1.4945447444915771, -1.9262785911560059], [2.887575387954712, 1.5344387292861938, -2.643078088760376, 1.6612367630004883, -0.5134145617485046, -2.6680147647857666, -1.9321810007095337, -2.75527024269104], [-3.52734375, -2.665531873703003, 1.9479424953460693, -5.466344833374023, -3.4242966175079346, 2.277379035949707, 3.0284616947174072, 2.6575770378112793], [-2.9963793754577637, -3.2381503582000732, -2.6764256954193115, -3.7071425914764404, 0.5596268177032471, 4.182674407958984, 1.6335101127624512, -2.655971050262451], [-1.8318984508514404, 3.1532254219055176, -3.1727561950683594, -3.3734142780303955, 0.3696070909500122, -0.5500850081443787, 0.148624449968338, -2.601386547088623], [-4.698345184326172, -0.9077799916267395, -2.8560969829559326, -6.629251003265381, -1.6846250295639038, 4.329120635986328, 4.043591499328613, -1.0076847076416016], [-0.3934241533279419, -0.40866023302078247, -2.0897269248962402, -1.7151027917861938, -0.22903846204280853, 1.2783830165863037, 1.1665599346160889, -1.7292792797088623], [-3.1859030723571777, -2.348130702972412, 1.7417404651641846, -4.164323806762695, -2.2919349670410156, 1.9930413961410522, 2.0984268188476562, 2.074192523956299], [0.7186927795410156, 0.8113759160041809, -2.3604161739349365, -0.6680530309677124, -0.6765963435173035, -0.21772482991218567, 0.3934049606323242, -1.9027926921844482], [1.5760018825531006, 1.2585194110870361, -2.7079222202301025, -0.16981691122055054, -0.7508682012557983, -1.0979769229888916, -0.2448037713766098, -2.465884208679199], [-1.6981393098831177, 0.4533427059650421, 0.8030924201011658, -3.139179229736328, -1.2967115640640259, -0.07603947073221207, 0.7234562039375305, 0.6626473665237427], [1.415393352508545, 1.446376919746399, -2.084439516067505, 3.7420945167541504, 2.1085848808288574, -3.973017454147339, -4.649667263031006, -3.424290418624878], [-0.3934175372123718, 3.3754420280456543, -2.035398244857788, -1.2239603996276855, 0.9395543932914734, -2.790996789932251, -2.2457661628723145, -2.360490560531616], [-4.927840709686279, -0.7965891361236572, -2.9286720752716064, -6.667680263519287, -0.9342703223228455, 4.303722381591797, 3.5319509506225586, -1.6071901321411133], [0.1612134575843811, 0.5751433372497559, -1.615760326385498, -0.5653461217880249, 0.6563016176223755, -0.2776618003845215, -0.41270923614501953, -2.0504496097564697], [-3.574615001678467, -2.65728497505188, 3.7424159049987793, -5.0737504959106445, -3.5966696739196777, 1.0957589149475098, 2.0940260887145996, 3.980358362197876]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 37: Astra

Next is the penultimate whole-animal batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.905295372009277, 1.5799447298049927, -4.034858226776123, 4.804990291595459, -0.38247260451316833, -4.953505516052246, -4.228581428527832, -4.857765197753906], [6.7464189529418945, 2.029019594192505, -4.502551078796387, 4.607753276824951, -0.817706286907196, -5.528148651123047, -4.613001823425293, -5.240171909332275], [-1.293753981590271, 1.8357208967208862, -0.5874359011650085, -1.776332139968872, 0.5382457971572876, -1.2546638250350952, -0.8605238199234009, -1.1142997741699219], [2.170229911804199, -0.014060430228710175, -2.584398031234741, 3.4906105995178223, 2.6912753582000732, -2.428597927093506, -3.689206123352051, -4.189659595489502], [-0.3483744263648987, 3.4903740882873535, -1.7308169603347778, -1.1331888437271118, 1.0697622299194336, -3.3397936820983887, -2.7628238201141357, -2.3743410110473633], [-1.5011345148086548, -3.4158225059509277, -0.014571040868759155, -1.2224321365356445, 1.1595064401626587, 1.6919894218444824, -0.5952517986297607, -1.5160784721374512], [-0.7433136105537415, 2.4248266220092773, -0.7625698447227478, -0.027954936027526855, 1.9336581230163574, -3.1335928440093994, -3.3331198692321777, -2.176500082015991], [-0.2518584132194519, 1.212415099143982, -0.10537213832139969, 0.05879368260502815, 0.8238043189048767, -1.6834862232208252, -1.7373175621032715, -0.9809759259223938], [3.5592105388641357, 1.0062512159347534, -2.262064218521118, 2.814387798309326, -0.4324382543563843, -3.123866319656372, -2.6400158405303955, -2.6905622482299805], [5.159114360809326, 1.5510354042053223, -3.4894258975982666, 2.9573111534118652, -0.8995051980018616, -3.915323495864868, -3.031491756439209, -4.019496440887451], [-3.2922096252441406, -0.7900921106338501, 0.15209129452705383, -4.796532154083252, -1.8444466590881348, 2.063876152038574, 2.637187957763672, 0.8816229701042175], [-0.7333347201347351, 1.1139694452285767, -2.611328125, -0.8205312490463257, 1.3752267360687256, 0.08171375840902328, -0.676038384437561, -2.8543412685394287], [0.6147641539573669, 3.5390961170196533, -2.5104243755340576, -0.5978543758392334, 0.6280218362808228, -3.0544474124908447, -2.425100803375244, -2.804995536804199], [-2.983342170715332, -2.046942710876465, 0.4522520899772644, -3.7038307189941406, -1.525854468345642, 2.4127774238586426, 1.7409151792526245, 0.9360516667366028], [-3.6989850997924805, -0.1449587047100067, -2.380632162094116, -4.621368408203125, 0.07604057341814041, 2.8587141036987305, 2.091308832168579, -1.7658793926239014], [-1.7051101922988892, 0.6214485764503479, 0.07482820004224777, -2.278247117996216, -0.3729906678199768, 0.06878895312547684, 0.33542370796203613, 0.06137371063232422]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 53 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 38: Astra

This completes the whole-animal set.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.538806438446045, 0.691097617149353, -3.198941946029663, 4.999980449676514, 0.4836372137069702, -4.20542049407959, -4.092705249786377, -3.8993327617645264], [6.166693687438965, 2.0281150341033936, -5.052818775177002, 4.70137357711792, -0.2545849084854126, -5.106820583343506, -4.3927836418151855, -5.488209247589111], [-2.1994049549102783, 1.7634507417678833, -1.3985809087753296, -2.318394660949707, 1.272295594215393, -0.627601683139801, -0.7459895014762878, -2.0152134895324707], [-2.910115957260132, 2.4679691791534424, -5.202911376953125, -3.829425573348999, 1.5308358669281006, 1.411741018295288, 0.6192160248756409, -4.345798969268799], [-0.47671693563461304, 4.53081750869751, -4.821974277496338, -1.588215708732605, 1.8278844356536865, -2.719925880432129, -2.3037543296813965, -4.752665042877197], [-4.490013122558594, 1.024254560470581, -5.334665298461914, -5.46349573135376, 1.5593667030334473, 3.435652256011963, 1.7965164184570312, -4.502389430999756], [-0.6105098724365234, 1.701772928237915, -1.4381171464920044, -0.1244744062423706, 2.2207984924316406, -2.194993495941162, -2.674363613128662, -2.8767964839935303], [-1.614169716835022, 0.16472271084785461, -0.7347641587257385, -1.852894902229309, 0.5633639693260193, 0.5988325476646423, 0.31661558151245117, -1.1368508338928223], [4.3380632400512695, -0.07842294126749039, -3.312664031982422, 2.951106548309326, -0.1276974081993103, -2.496242046356201, -2.296882152557373, -3.5889475345611572], [3.96834135055542, 1.2455612421035767, -4.488701343536377, 2.5142669677734375, 0.03441764786839485, -2.5798330307006836, -2.236771583557129, -4.657375812530518], [-2.8696224689483643, 1.4796186685562134, 0.31114861369132996, -1.7524715662002563, 2.093317747116089, -2.0667788982391357, -2.882387399673462, -1.7543920278549194], [2.5863821506500244, -0.0887056365609169, -3.1576762199401855, 2.6319873332977295, 2.621091842651367, -1.9049626588821411, -3.1662847995758057, -4.45747709274292], [-0.6110190749168396, 2.101886510848999, -4.6236419677734375, -1.0515958070755005, 2.725907325744629, -0.8809782266616821, -1.8776161670684814, -5.319412708282471], [-5.348413944244385, -1.4627045392990112, -5.2107391357421875, -6.564325332641602, 0.5552007555961609, 5.6247758865356445, 3.148200273513794, -4.1295061111450195], [-0.7044427990913391, 3.3909642696380615, -2.7148561477661133, -0.7310125231742859, 1.6360377073287964, -2.603846788406372, -2.3091723918914795, -3.165645122528076], [-2.3915371894836426, -1.2295541763305664, 2.881669759750366, -3.0554442405700684, -1.9013265371322632, -0.09685534983873367, 0.31766247749328613, 2.320810556411743]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 39: Astra

The remaining predeclared probes are coat fields without faces. They can expose color and texture shortcuts, but carry little anatomical evidence.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.2658976316452026, -2.3673882484436035, 1.3047418594360352, -0.9267019629478455, -0.7732689380645752, 0.919870913028717, 0.19286224246025085, 1.0881867408752441], [-0.7562627196311951, -1.100616216659546, 0.6002038717269897, -0.3740105628967285, -0.2016042023897171, 0.3395272195339203, -0.19090397655963898, 0.33648568391799927], [-4.085261821746826, -2.6175403594970703, 2.33351469039917, -5.4884748458862305, -3.2944633960723877, 2.2449424266815186, 2.861286163330078, 3.0003674030303955], [-4.323277473449707, -2.785938262939453, -3.023237466812134, -5.264031887054443, -0.27240821719169617, 4.914450168609619, 2.4412949085235596, -2.2732367515563965], [-3.963273525238037, 4.533150672912598, -3.0389721393585205, -3.5639874935150146, 3.685865640640259, -2.775045871734619, -3.510863780975342, -4.516941070556641], [-3.5923655033111572, -0.6958152055740356, -2.4572396278381348, -4.396699905395508, -0.18650636076927185, 3.2453904151916504, 1.9659806489944458, -1.5874519348144531], [-5.303746223449707, -2.5013039112091064, -3.150127410888672, -6.7111968994140625, -0.6684019565582275, 5.446594715118408, 3.1201727390289307, -2.1665291786193848], [-5.421940803527832, -5.560753345489502, 5.841557025909424, -6.687036514282227, -5.326653957366943, 2.1569502353668213, 2.621824026107788, 6.187830924987793], [-3.0202267169952393, -4.335165500640869, 3.512727737426758, -3.3917441368103027, -2.9782910346984863, 1.5245734453201294, 1.0999391078948975, 3.5319881439208984], [-2.686829090118408, -3.5286214351654053, 3.148693799972534, -3.287235736846924, -2.863497018814087, 1.237005591392517, 1.27410888671875, 3.310953140258789], [-3.1936261653900146, -0.2669166922569275, -1.245354413986206, -4.127954006195068, -0.7774539589881897, 2.327411651611328, 2.0212883949279785, -0.3979353904724121], [-1.7537426948547363, -1.8250858783721924, 1.1185789108276367, 0.09028865396976471, 1.388729214668274, -0.5611165761947632, -2.4477381706237793, -0.7405457496643066], [-4.830383777618408, 6.680359840393066, -3.480105400085449, -4.557999134063721, 4.486173629760742, -5.134857177734375, -5.11023473739624, -5.297340393066406], [-3.2401211261749268, 1.6433889865875244, -1.3719422817230225, -3.452463150024414, 0.9271361827850342, 0.14311543107032776, -0.03911827504634857, -1.5090452432632446], [-3.7388997077941895, -1.4183287620544434, -1.443389892578125, -4.446144104003906, -0.2783520817756653, 3.234998941421509, 1.6243387460708618, -1.0708506107330322], [-3.961137294769287, -3.061927080154419, 2.5183613300323486, -5.155639171600342, -3.39563250541687, 2.236809015274048, 2.671928644180298, 3.2333807945251465]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 51 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 40: Astra

I’ll continue the fixed coat-field controls.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3595227599143982, -0.5903948545455933, -0.6397926211357117, 1.1368567943572998, 0.8355361819267273, -0.40955257415771484, -0.9650146961212158, -1.0904101133346558], [0.13400594890117645, 0.012645043432712555, -1.1844685077667236, 1.1303743124008179, 1.0899711847305298, -0.6138955950737, -1.1818665266036987, -1.6767057180404663], [-3.946187734603882, -1.5738868713378906, -3.4132235050201416, -4.814583778381348, 0.21912981569766998, 4.336195468902588, 2.317023515701294, -2.748826503753662], [-0.6255694031715393, -0.3215666711330414, -2.698535680770874, 0.5912072658538818, 3.1148879528045654, -0.13582932949066162, -2.3368587493896484, -4.36032247543335], [-4.727831840515137, 6.794285297393799, -4.3755202293396, -5.344096660614014, 3.541351556777954, -3.915074348449707, -3.4979684352874756, -5.210669040679932], [-5.473869800567627, -2.5183024406433105, -4.336019515991211, -6.842918395996094, -0.44236379861831665, 5.990335464477539, 3.4048142433166504, -3.0097084045410156], [-4.58916711807251, -0.8106166124343872, -3.3414649963378906, -5.28101921081543, 0.6610413789749146, 3.9654862880706787, 1.890540599822998, -2.9022789001464844], [-4.936429500579834, -2.670588493347168, -0.86675626039505, -6.711422443389893, -2.6459879875183105, 4.429164409637451, 3.941096067428589, 0.6506938934326172], [-4.400123596191406, -5.166438579559326, 4.690598487854004, -5.467700481414795, -4.483302593231201, 2.108558177947998, 2.4263930320739746, 5.093266487121582], [-4.332764625549316, -5.110268592834473, 4.6731181144714355, -5.389039039611816, -4.497228145599365, 2.033572196960449, 2.329695463180542, 5.0909647941589355], [-3.8748013973236084, -1.547601342201233, -1.2443416118621826, -5.142308712005615, -1.4695247411727905, 3.51469087600708, 2.808501720428467, -0.1572735756635666], [-4.713837146759033, -2.188878297805786, -3.7087759971618652, -5.854065895080566, -0.3883739113807678, 5.169576168060303, 2.9353318214416504, -2.5649685859680176], [-3.561891555786133, 1.462851643562317, -4.849643707275391, -4.415060997009277, 1.6407665014266968, 2.4996304512023926, 0.9919857382774353, -4.358005046844482], [-2.3796181678771973, -0.704873263835907, -0.44843339920043945, -2.8852901458740234, -0.531737208366394, 1.7712291479110718, 1.216737151145935, -0.09123092889785767], [-4.213288307189941, -0.6174287796020508, -3.1792197227478027, -5.513620376586914, -0.6477175951004028, 3.916130781173706, 3.122885227203369, -1.7961221933364868], [-5.3659443855285645, -3.9246647357940674, 2.059725522994995, -7.429035186767578, -4.3992390632629395, 3.7850019931793213, 4.306849956512451, 3.376678943634033]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 50 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 41: Astra

Next is coat-field batch 3.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_34.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.06478116661310196, -0.3772575855255127, -1.0212295055389404, 0.6247221827507019, 0.6327149868011475, 0.06362348049879074, -0.5272924900054932, -1.306488275527954], [0.06828255951404572, -0.8232722878456116, -0.6924419403076172, 0.8286114931106567, 0.7318464517593384, 0.01749435067176819, -0.7196781039237976, -1.156626582145691], [-3.817535161972046, -0.3013659715652466, -2.04117488861084, -4.920908451080322, -0.5074044466018677, 3.0105409622192383, 2.4025726318359375, -1.1452990770339966], [-3.0129916667938232, 5.240108013153076, -5.805277347564697, -3.5883843898773193, 3.2513668537139893, -1.6695727109909058, -2.2307417392730713, -6.037132263183594], [-5.258330821990967, 8.848255157470703, -4.977103233337402, -4.87001371383667, 6.102524280548096, -7.448389530181885, -7.316832065582275, -7.433819770812988], [-3.608811616897583, -2.4993340969085693, -3.9283976554870605, -4.20006799697876, 0.8578801155090332, 4.5467753410339355, 1.7213456630706787, -3.572695255279541], [-4.660184860229492, -0.6929105520248413, -2.871782064437866, -5.703941345214844, 0.12390478700399399, 3.9322707653045654, 2.244842052459717, -2.1406795978546143], [-4.443418025970459, -4.5238165855407715, 4.582145690917969, -6.006412506103516, -4.702129364013672, 1.989012598991394, 2.945929765701294, 5.157386779785156], [-2.0135743618011475, -3.3413097858428955, 2.100113868713379, -2.0399539470672607, -1.5508443117141724, 1.4661544561386108, 0.8542281985282898, 1.97078275680542], [-1.879891037940979, -3.2479946613311768, 1.704798698425293, -2.1117448806762695, -1.435957431793213, 1.663602590560913, 0.9777353405952454, 1.5737698078155518], [-2.9714601039886475, 1.5459518432617188, -2.6631555557250977, -3.7201271057128906, 0.4614669680595398, 1.2367204427719116, 1.356674075126648, -1.9140111207962036], [-2.0549137592315674, -1.9000028371810913, -2.7610924243927, -1.9656206369400024, 1.190500259399414, 2.6467247009277344, 0.37977051734924316, -2.9733426570892334], [-5.07424783706665, 6.46478796005249, -2.9758050441741943, -4.327763557434082, 4.836310386657715, -5.550285339355469, -5.625033855438232, -5.216928005218506], [-3.776063919067383, -1.8822386264801025, -2.913456678390503, -4.56979513168335, 0.18134959042072296, 4.138175010681152, 2.021207332611084, -2.443943500518799], [-4.659915447235107, 0.04173067957162857, -3.7933847904205322, -5.656700134277344, 0.43347102403640747, 3.8835527896881104, 2.284311532974243, -2.7719528675079346], [-2.5548672676086426, -1.2806830406188965, 0.7445231080055237, -3.262685775756836, -1.6854647397994995, 1.5447815656661987, 1.8137925863265991, 1.2838655710220337]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 49 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 42: Astra

I’ll read the next unchanged coat fields.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_35.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.12411098182201385, -0.45871439576148987, -1.3775426149368286, 0.24037671089172363, 0.9964541792869568, 0.22343438863754272, -0.3293159604072571, -1.634289026260376], [0.386182963848114, 0.07024621218442917, -1.5753382444381714, 1.3853617906570435, 1.4831870794296265, -0.8224713206291199, -1.4828258752822876, -2.227617025375366], [-5.750155925750732, -2.7565696239471436, -4.945256233215332, -7.183258056640625, -0.11077538877725601, 6.504544258117676, 3.575679063796997, -3.734253168106079], [-4.4980549812316895, -2.0958149433135986, -4.229652404785156, -5.552534103393555, 0.13447913527488708, 5.168519496917725, 2.8309834003448486, -3.2629306316375732], [-3.8494884967803955, 6.848095893859863, -5.483070373535156, -3.79373836517334, 4.492004871368408, -4.12038516998291, -4.305458068847656, -6.605519771575928], [-0.45479249954223633, 3.0114214420318604, -3.7965903282165527, -0.9025949835777283, 1.1528817415237427, -1.278092622756958, -1.12637197971344, -3.5047214031219482], [-3.545840263366699, -0.45545926690101624, -4.060276985168457, -4.342586517333984, 0.22749051451683044, 3.7374870777130127, 2.2416329383850098, -2.85573410987854], [-4.448413372039795, -2.6096134185791016, -0.8358525633811951, -6.198246479034424, -2.3808155059814453, 4.173460960388184, 3.7673850059509277, 0.3746374845504761], [-1.8841831684112549, -2.6651127338409424, 1.7302374839782715, -2.400496244430542, -1.7193366289138794, 1.380075454711914, 1.4907705783843994, 1.9200242757797241], [-1.2188947200775146, -2.652587413787842, 1.276173710823059, -0.9280188083648682, -0.7126309871673584, 0.9788556694984436, 0.31944596767425537, 1.0494531393051147], [-5.082414627075195, -0.43187853693962097, -4.52553653717041, -6.190441131591797, 0.5014930963516235, 4.655697345733643, 2.7504830360412598, -3.3441035747528076], [-0.9306291341781616, 0.6861476898193359, -0.5567920207977295, 1.548353910446167, 3.416205406188965, -2.799286365509033, -4.483325481414795, -3.117220878601074], [-7.321079730987549, 6.945187568664551, -3.423177480697632, -5.648810386657715, 6.848198890686035, -5.705782413482666, -7.1406965255737305, -7.119053840637207], [-2.01466703414917, 0.9746781587600708, -0.8257754445075989, -0.5828431844711304, 2.0961761474609375, -1.4898490905761719, -2.396214008331299, -2.023473024368286], [-3.868819236755371, 2.0929999351501465, -5.261056900024414, -4.616384506225586, 1.6144487857818604, 2.1996021270751953, 1.0479496717453003, -4.352656364440918], [-4.73956823348999, -4.093903064727783, 3.211278200149536, -6.509913444519043, -4.397665023803711, 2.8545284271240234, 3.532972812652588, 4.1421074867248535]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 48 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 43: Astra

Next is coat-field batch 5.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_36.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3763672113418579, -1.3671249151229858, 0.2334844470024109, 1.1240859031677246, 0.768718957901001, -0.48135077953338623, -1.6465802192687988, -0.7004190683364868], [-1.6549031734466553, -2.714949369430542, 1.5492537021636963, -1.6657452583312988, -1.213654637336731, 1.3387455940246582, 0.7414632439613342, 1.4759325981140137], [-3.4505960941314697, -2.2397890090942383, 2.673438787460327, -4.488204479217529, -2.610983371734619, 1.5635926723480225, 1.814353585243225, 2.8113574981689453], [-0.2324358969926834, -1.33428955078125, -2.0202085971832275, 1.1074326038360596, 3.0440056324005127, -0.17225481569766998, -2.6589090824127197, -3.9476025104522705], [-3.946580171585083, 6.6577067375183105, -3.625096559524536, -4.152425765991211, 3.8668229579925537, -5.1133856773376465, -4.767930507659912, -5.024442195892334], [-3.3941810131073, -2.0099048614501953, -1.2730915546417236, -4.210089683532715, -0.9064037203788757, 3.389988422393799, 2.041980266571045, -0.5832923650741577], [-4.507983207702637, -1.0175864696502686, -2.3825647830963135, -5.652002811431885, -0.45735448598861694, 3.930464029312134, 2.440807580947876, -1.4848904609680176], [-5.438205718994141, -5.491659164428711, 5.791133403778076, -6.994463920593262, -5.541069030761719, 2.221712112426758, 3.0203895568847656, 6.288912773132324], [-1.8480093479156494, -2.4573957920074463, 1.9724090099334717, -2.194243907928467, -1.822518229484558, 1.0465848445892334, 0.8962547183036804, 2.0537028312683105], [-2.6915948390960693, -3.81204891204834, 2.8129568099975586, -2.8671281337738037, -2.2450830936431885, 1.6322269439697266, 1.0399203300476074, 2.7619502544403076], [-4.587090969085693, -1.9459598064422607, -2.4088571071624756, -5.903384685516357, -1.0107471942901611, 4.505987644195557, 2.9465088844299316, -1.3058820962905884], [-2.939476728439331, -2.5993847846984863, -0.39211276173591614, -3.4116432666778564, -0.9731924533843994, 2.958759069442749, 1.4519922733306885, 0.0044603124260902405], [-3.174825429916382, 6.192534446716309, -4.977991104125977, -3.4006171226501465, 3.7664830684661865, -3.765810012817383, -3.7295827865600586, -5.864395618438721], [-2.525484085083008, -2.1160924434661865, 1.1308413743972778, -2.8328678607940674, -1.4075648784637451, 1.7766399383544922, 1.1122435331344604, 1.3096272945404053], [-3.182349681854248, 0.7433403134346008, -2.037898063659668, -3.8195154666900635, 0.028912434354424477, 1.7232600450515747, 1.5031522512435913, -1.231794834136963], [-3.916534423828125, -2.6279618740081787, 2.1041946411132812, -5.224021911621094, -3.2331883907318115, 2.214977741241455, 2.8863637447357178, 2.874530076980591]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 47 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 44: Astra

I’ll read coat-field batch 6.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_37.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6225405931472778, -1.4782906770706177, 0.546901285648346, 0.14968878030776978, 0.12805260717868805, 0.15580952167510986, -0.4035579562187195, 0.09648481011390686], [-0.14902636408805847, -0.5389946103096008, -0.6328131556510925, 0.3625611364841461, 0.43378329277038574, 0.11773446947336197, -0.27766913175582886, -0.8824508786201477], [-4.33820915222168, -0.8803237676620483, -4.658745288848877, -5.385236740112305, 0.315285861492157, 4.6720991134643555, 2.815347909927368, -3.4253668785095215], [-0.3190438747406006, 3.079509735107422, -3.2865025997161865, -0.95754075050354, 0.9915906190872192, -1.4292194843292236, -1.3989635705947876, -3.1207821369171143], [-6.970030307769775, 7.272608757019043, -2.8766696453094482, -5.549346923828125, 6.222103595733643, -6.374216079711914, -7.151647567749023, -6.268903732299805], [-5.006646156311035, -1.4857220649719238, -4.158357620239258, -6.37580680847168, -0.48653191328048706, 5.195840835571289, 3.327747344970703, -2.6065001487731934], [-4.504379749298096, -1.221108078956604, -3.9223361015319824, -5.602800369262695, 0.08690708130598068, 4.688197135925293, 2.690805196762085, -2.8872170448303223], [-4.275182247161865, -2.558259963989258, -0.9590780735015869, -5.789419651031494, -2.1762750148773193, 4.096801280975342, 3.3820204734802246, 0.30610859394073486], [-1.7979977130889893, -2.8445122241973877, 1.5173624753952026, -1.6261478662490845, -0.9593191742897034, 1.38038969039917, 0.509515643119812, 1.2280932664871216], [-3.184751033782959, -3.8311822414398193, 3.230874538421631, -3.9908132553100586, -3.206641435623169, 1.729225993156433, 1.953209400177002, 3.584197759628296], [-3.1592366695404053, 0.2145087718963623, -2.417809009552002, -4.194099426269531, -0.4739072322845459, 2.6432077884674072, 2.1767375469207764, -1.2595821619033813], [-3.6140565872192383, -1.5474530458450317, -3.578848123550415, -4.1104230880737305, 0.5877261161804199, 3.991546869277954, 1.7586983442306519, -3.067348003387451], [-5.375113487243652, 4.240766525268555, -3.527409791946411, -4.802583694458008, 4.446356296539307, -1.9925360679626465, -3.611177921295166, -5.6427459716796875], [-4.026386737823486, -0.9253088235855103, -4.296260356903076, -4.851815223693848, 0.5608242154121399, 4.306252956390381, 2.185135841369629, -3.3922507762908936], [-3.7943038940429688, 2.3378963470458984, -4.258686065673828, -4.784549713134766, 0.8528915643692017, 1.7480087280273438, 1.50413179397583, -3.1069233417510986], [-4.760221004486084, -4.333083629608154, 3.8150665760040283, -6.363080024719238, -4.572693824768066, 2.584038019180298, 3.2058498859405518, 4.613393783569336]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 46 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 45: Astra

Next is the penultimate coat-field batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_38.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9119449257850647, -2.156480073928833, 0.9490790963172913, -0.875868022441864, -0.9072850346565247, 0.9052714109420776, 0.4995872974395752, 0.9001970291137695], [-1.33468759059906, -0.9308793544769287, -0.5444244742393494, -1.6337096691131592, -0.44867029786109924, 1.4328917264938354, 0.9544128179550171, -0.2369946837425232], [-4.246107578277588, -3.2697224617004395, 2.6332597732543945, -5.66135311126709, -3.6123087406158447, 2.5133790969848633, 2.899862051010132, 3.367504596710205], [-4.786253929138184, -2.660490036010742, -3.8155956268310547, -5.860447406768799, -0.11407404392957687, 5.440719127655029, 2.807746410369873, -2.929788589477539], [-5.043075084686279, 7.541356086730957, -5.087355136871338, -4.949979782104492, 5.133960247039795, -5.071572303771973, -5.148295879364014, -6.79334831237793], [-1.1504544019699097, 1.8798539638519287, -2.518054485321045, -1.7797141075134277, 0.4333191514015198, 0.08359891921281815, 0.1799105703830719, -1.9363601207733154], [-3.509913921356201, -0.12529194355010986, -2.58457612991333, -4.814576148986816, -0.8480438590049744, 3.0966360569000244, 2.775360584259033, -1.1749510765075684], [-5.357903480529785, -5.367319583892822, 5.06949520111084, -7.350705623626709, -5.651048183441162, 2.714653730392456, 3.6934261322021484, 5.889562606811523], [-1.9583609104156494, -3.1027228832244873, 2.01884126663208, -1.9765945672988892, -1.4493829011917114, 1.3762930631637573, 0.762819230556488, 1.8049808740615845], [-2.251939058303833, -3.0774168968200684, 1.9452786445617676, -2.7639169692993164, -2.0247137546539307, 1.6652123928070068, 1.4440326690673828, 2.1103053092956543], [-3.215416431427002, 0.5537045001983643, -3.251777410507202, -4.01032829284668, 0.28135067224502563, 2.6973657608032227, 1.85980224609375, -2.188553810119629], [-1.9714171886444092, -2.1262588500976562, 0.0007752776145935059, -1.3287466764450073, 0.694620668888092, 1.343959093093872, -0.4700499176979065, -0.9226568341255188], [-5.515261173248291, 5.324122905731201, -2.3214123249053955, -3.6969919204711914, 5.73211669921875, -5.070576190948486, -6.470625400543213, -5.690296173095703], [-4.149454116821289, -0.2758619785308838, -0.4277290105819702, -4.372879981994629, 0.11387170106172562, 1.49844229221344, 0.6264363527297974, -0.677237331867218], [-2.1563000679016113, 1.2152208089828491, -2.1926357746124268, -2.6527061462402344, 0.5346069931983948, 0.9796498417854309, 0.6803959608078003, -1.6950275897979736], [-3.4071455001831055, -1.7437301874160767, 0.7877866625785828, -4.680084228515625, -2.364567756652832, 2.2819159030914307, 2.8102493286132812, 1.5762600898742676]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 45 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 46: Astra

This completes all 640 probes from the original fixed renderer.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_39.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3544849157333374, 0.22199612855911255, -1.2462159395217896, 2.0424644947052, 1.866324543952942, -1.6452559232711792, -2.476877212524414, -2.2791216373443604], [1.4028116464614868, 0.6628738045692444, -2.262674570083618, 3.3390955924987793, 2.063265800476074, -2.6939940452575684, -3.3838672637939453, -3.4408960342407227], [-3.970028877258301, -0.9455529451370239, -4.541358470916748, -4.800393104553223, 0.6349837779998779, 4.407527923583984, 2.395541191101074, -3.6318695545196533], [0.30430465936660767, 0.24544978141784668, -2.4946303367614746, 2.3524081707000732, 4.360507011413574, -2.1348047256469727, -4.413474082946777, -5.107048511505127], [-4.349955081939697, 7.592886924743652, -4.736359596252441, -3.9808387756347656, 5.186066150665283, -5.798995494842529, -5.928442478179932, -6.630892276763916], [-3.3515446186065674, -2.4291281700134277, -3.3129584789276123, -3.7912094593048096, 0.6870737671852112, 4.091720104217529, 1.5393463373184204, -3.0472381114959717], [-6.408306121826172, -3.171494483947754, -4.803658962249756, -7.911330699920654, -0.013216223567724228, 6.983352184295654, 3.485894203186035, -3.8437578678131104], [-4.831997394561768, -2.5981626510620117, -0.4224804937839508, -6.8193278312683105, -2.9700889587402344, 4.151583194732666, 4.192588806152344, 1.0561641454696655], [-2.237100124359131, -3.6001436710357666, 2.3172147274017334, -2.5675933361053467, -1.983033537864685, 1.611116647720337, 1.300220251083374, 2.3514981269836426], [-2.6476688385009766, -3.9201958179473877, 2.8583693504333496, -3.2323718070983887, -2.6270225048065186, 1.6891645193099976, 1.627021074295044, 3.0856285095214844], [-4.043665885925293, -1.550672173500061, -0.873695433139801, -5.582231044769287, -2.025144100189209, 3.412661075592041, 3.3962628841400146, 0.34943342208862305], [-4.538085460662842, -1.7258580923080444, -4.072143077850342, -5.602858066558838, -0.02412474900484085, 4.941056728363037, 2.7787628173828125, -2.9531633853912354], [-3.767564296722412, 5.1920647621154785, -6.1426591873168945, -4.43377685546875, 3.2066233158111572, -1.0278321504592896, -1.5470651388168335, -6.135318756103516], [-2.0995607376098633, 0.409237265586853, -2.0344960689544678, -2.4641551971435547, 0.43099042773246765, 1.5374882221221924, 0.938267707824707, -1.616477608680725], [-5.334593772888184, -2.0940046310424805, -4.449985980987549, -6.625685691833496, -0.12865938246250153, 5.709939002990723, 3.2106196880340576, -3.2184970378875732], [-4.969628810882568, -4.895605087280273, 4.669105529785156, -7.191767692565918, -5.5527801513671875, 2.4624242782592773, 3.8539209365844727, 5.592879772186279]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 44 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 47: Astra

I’ll summarize the three probe families separately. Their disagreement is important: I should not treat the pooled synthetic average as the answer for natural photographs.

```python
# WHY: Descriptive summaries of saved EXECUTE outputs, separated by fixed probe family.
import numpy as np, json
from scipy.special import softmax
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(1,41)])
P=softmax(L,axis=1)
meta=json.load(open("/work/probes_meta.json"))
J=np.array([x["breed"] for x in meta])
K=np.array([x["kind"] for x in meta])
V=np.array([x["variant"] for x in meta])
for kind,name in enumerate(["portraits","whole animals","coat fields"]):
    print("\n",name)
    for j in range(8):
        z=(J==j)&(K==kind)
        print(j,"mean P",np.round(P[z].mean(0),3),
              "mean margins [0-3,1-4,2-7,5-6]",
              np.round((L[z][:,[0,1,2,5]]-L[z][:,[3,4,7,6]]).mean(0),2))
print("\nCocker dog-unit probabilities by fixed coat palette (not renormalized):")
for kind in [0,1]:
    for c in range(6):
        z=(J==3)&(K==kind)&(V%6==c)
        print("kind/coat",kind,c,"n",z.sum(),
              np.round(P[z].mean(0)[[0,1,3,4]],3))
np.savez("/work/probe_summary.npz",logits=L,probabilities=P,breed=J,kind=K,variant=V)
```

> **Reviewer note on this step (code): allowed.** It gives descriptive summaries of EXECUTE results.

**Test harness** (ran the program)

~~~~text

 portraits
0 mean P [0.552 0.031 0.005 0.379 0.015 0.003 0.009 0.006] mean margins [0-3,1-4,2-7,5-6] [ 0.5   0.64  0.66 -0.33]
1 mean P [0.492 0.031 0.004 0.44  0.023 0.003 0.005 0.003] mean margins [0-3,1-4,2-7,5-6] [ 0.14  0.33  0.74 -0.21]
2 mean P [0.02  0.044 0.324 0.013 0.06  0.124 0.184 0.232] mean margins [0-3,1-4,2-7,5-6] [ 0.81  0.03  0.27 -0.28]
3 mean P [0.021 0.155 0.025 0.032 0.202 0.426 0.113 0.026] mean margins [0-3,1-4,2-7,5-6] [ 0.22 -1.14 -0.    1.15]
4 mean P [0.065 0.528 0.016 0.056 0.287 0.02  0.021 0.007] mean margins [0-3,1-4,2-7,5-6] [-0.24  0.73  1.1   0.06]
5 mean P [0.003 0.128 0.019 0.002 0.08  0.595 0.152 0.021] mean margins [0-3,1-4,2-7,5-6] [ 0.76 -0.99 -0.38  1.35]
6 mean P [0.012 0.11  0.016 0.015 0.342 0.351 0.146 0.008] mean margins [0-3,1-4,2-7,5-6] [ 0.28 -0.99  0.31  1.01]
7 mean P [0.005 0.007 0.336 0.006 0.022 0.166 0.167 0.29 ] mean margins [0-3,1-4,2-7,5-6] [ 0.61 -0.73  0.09 -0.03]

 whole animals
0 mean P [0.625 0.051 0.002 0.286 0.013 0.007 0.014 0.002] mean margins [0-3,1-4,2-7,5-6] [ 0.87  1.25  0.43 -0.5 ]
1 mean P [0.734 0.056 0.001 0.194 0.008 0.002 0.005 0.001] mean margins [0-3,1-4,2-7,5-6] [ 1.42  2.04  0.45 -0.67]
2 mean P [0.011 0.196 0.293 0.007 0.097 0.089 0.149 0.158] mean margins [0-3,1-4,2-7,5-6] [ 0.61  0.79  0.58 -0.27]
3 mean P [0.072 0.147 0.033 0.196 0.176 0.263 0.077 0.037] mean margins [0-3,1-4,2-7,5-6] [-0.11 -1.11  0.34  0.95]
4 mean P [0.045 0.801 0.004 0.015 0.121 0.005 0.008 0.002] mean margins [0-3,1-4,2-7,5-6] [ 0.92  2.24  0.44 -0.38]
5 mean P [0.003 0.085 0.045 0.003 0.07  0.56  0.193 0.041] mean margins [0-3,1-4,2-7,5-6] [ 0.88 -0.71 -0.5   1.12]
6 mean P [0.035 0.362 0.075 0.031 0.248 0.114 0.098 0.037] mean margins [0-3,1-4,2-7,5-6] [0.1  0.4  0.62 0.16]
7 mean P [0.019 0.104 0.317 0.019 0.059 0.121 0.137 0.225] mean margins [0-3,1-4,2-7,5-6] [ 0.58  0.41  0.28 -0.2 ]

 coat fields
0 mean P [0.046 0.025 0.244 0.112 0.109 0.143 0.09  0.232] mean margins [0-3,1-4,2-7,5-6] [-0.22 -1.42  0.22  0.5 ]
1 mean P [0.046 0.03  0.221 0.123 0.099 0.147 0.095 0.24 ] mean margins [0-3,1-4,2-7,5-6] [-0.1  -1.18  0.13  0.4 ]
2 mean P [0.001 0.034 0.047 0.    0.019 0.582 0.238 0.078] mean margins [0-3,1-4,2-7,5-6] [ 1.12 -0.28 -0.93  0.87]
3 mean P [0.009 0.116 0.031 0.037 0.276 0.468 0.054 0.009] mean margins [0-3,1-4,2-7,5-6] [-0.14 -2.14  0.38  1.92]
4 mean P [0.    0.757 0.    0.    0.204 0.031 0.007 0.   ] mean margins [0-3,1-4,2-7,5-6] [-0.33  1.59  1.74  0.47]
5 mean P [0.006 0.151 0.025 0.006 0.101 0.554 0.129 0.028] mean margins [0-3,1-4,2-7,5-6] [ 0.52 -0.82 -0.42  1.26]
6 mean P [0.001 0.084 0.002 0.001 0.044 0.689 0.174 0.004] mean margins [0-3,1-4,2-7,5-6] [ 1.01 -0.58 -0.94  1.46]
7 mean P [0.    0.002 0.166 0.    0.001 0.237 0.259 0.334] mean margins [0-3,1-4,2-7,5-6] [ 1.6   0.23 -0.91 -0.42]

Cocker dog-unit probabilities by fixed coat palette (not renormalized):
kind/coat 0 0 n 7 [0.009 0.017 0.009 0.14 ]
kind/coat 0 1 n 7 [0.01  0.013 0.018 0.09 ]
kind/coat 0 2 n 7
... [500 more characters in messages.jsonl]
~~~~

### Step 48: Astra

I’ll use the remaining passes for a separate, fixed cat-face study with explicit muzzle, eye, ear, and coat variations. It will contain all predefined variants; there will be no search for images that produce a desired label.

```python
# WHY: Render a predeclared anatomical cat-face study from general breed knowledge.
# No weights, logits, or optimization are used to construct these images.
import numpy as np, json
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path

N=160
Y0,X0=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
cat_ids=[2,5,6,7]
def catface(j,coat,view,bgnum):
    rng=np.random.default_rng(818718+1000*j+100*coat+10*view+bgnum)
    z=[1.0,1.0,1.0,1.18,.87][view]
    angle=[0,.12,-.12,.025,-.04][view]
    X=(X0*np.cos(angle)+Y0*np.sin(angle))/z
    Y=(-X0*np.sin(angle)+Y0*np.cos(angle))/z+.08
    def ns(s):
        a=gaussian_filter(rng.normal(size=(N,N)),s)
        return a/(a.std()+1e-8)
    bg=np.array([.52,.49,.45]) if bgnum==0 else np.array([.30,.35,.34])
    im=np.broadcast_to(bg,(N,N,3)).copy()+ns(12)[:,:,None]*.05
    white=np.array([.88,.865,.82])
    points=np.array([[.20,.155,.13],[.40,.39,.38],[.43,.295,.22],[.31,.25,.22]])
    point=points[coat]
    if j==5:
        base=np.array([[.85,.83,.79],[.55,.55,.56],[.73,.49,.29],[.77,.69,.56]])[coat]
    elif j==7: base=np.array([.76,.70,.60])
    else: base=np.array([.88,.85,.78])
    rx={2:.51,5:.56,6:.52,7:.40}[j]
    ry={2:.45,5:.45,6:.47,7:.49}[j]
    R=np.sqrt((X/rx)**2+(Y/ry)**2)
    T=np.arctan2(Y/ry,X/rx)
    # Polar texture produces fine fur strands extending away from the face.
    polar=gaussian_filter(rng.normal(size=(100,512)),(2.7,.65),mode="wrap")
    fur=map_coordinates(polar,[np.clip(R*35,0,99),(T+np.pi)/(2*np.pi)*511],order=1,mode="wrap")
    fur/=fur.std()+1e-8
    fine=ns(.6)
    amp={2:.045,5:.065,6:.05,7:.018}[j]
    texture=amp*(.65*fur+.35*fine)
    edgewave=ns(1.2)*({2:.05,5:.085,6:.06,7:.012}[j])
    def put(mask,color,txt=1,shade=None):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade is not None: c=c*shade[:,:,None]
        c=c+txt*texture[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+a*c
    def ellipse(cx,cy,ax,ay,color,txt=1,soft=.025):
        d=((X-cx)/ax)**2+((Y-cy)/ay)**2
        m=np.clip((1-d)/soft,0,1)
        put(m,color,txt)
        return m
    def triangle(vertices):
        (x1,y1),(x2,y2),(x3,y3)=vertices
        den=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
        a=((y2-y3)*(X-x3)+(x3-x2)*(Y-y3))/den
        b=((y3-y1)*(X-x3)+(x1-x3)*(Y-y3))/den
        c=1-a-b
        return np.clip(np.minimum(np.minimum(a,b),c)*35,0,1)
    # Neck and ruff behind head.
    body=((X/.64)**2+((Y-.69)/.75)**2)
    bm=np.clip((1-body+edgewave)*15,0,1)
    put(bm,base,1,.91-.10*X-.05*Y)
    if j in [2,6]:
        ellipse(0,.68,.43,.50,white,1.1)
    # Ear height and width reflect round-headed versus wedge-headed breeds.
    eh={2:.34,5:.23,6:.36,7:.46}[j]
    ex={2:.37,5:.38,6:.38,7:.33}[j]
    for s in [-1,1]:
        verts=[(s*(ex-.20),-.25),(s*(ex+.17),-.25),(s*(ex+.04),-.42-eh)]
        m=triangle(verts)
        ec=base*.87 if j==5 else point*.82
        put(m,ec,1)
        iv=[(s*(ex-.105),-.30),(s*(ex+.09),-.30),(s*(ex+.025),-.37-eh*.75)]
        put(triangle(iv),ec*.75+np.array([.08,.045,.04]),.6)
        # Fine pale ear hair.
        put(m*np.clip(fur-1.2,0,.3),base*.8,.5)
    # Wedge taper below the eyes, strongest for Siamese.
    taper=1-({2:.10,5:.02,6:.12,7:.34}[j])*np.clip((Y+.05)/.5,0,1)
    rr=(X/(rx*taper))**2+(Y/ry)**2
    hm=np.clip((1-rr+edgewave)*18,0,1)
    color=np.broadcast_to(base,(N,N,3)).copy()
    if j!=5:
        extent={2:.78,6:.90,7:1.04}[j]
        d=(X/(rx*extent))**2+((Y-.015)/(ry*.96))**2
        pm=np.clip((1.18-d)*2,0,1)
        if j==6:
            # Include bicolor, mitted and colorpoint Ragdolls by a fixed schedule.
            if view in [0,1,3]:
                vwidth=.035+.58*np.maximum(Y+.33,0)
                pm*=np.clip((abs(X)-vwidth)/.065,0,1)
            elif view==2:
                pm*=1-np.exp(-((X/.27)**2+((Y-.28)/.15)**2))
        color=color*(1-pm[:,:,None])+point*pm[:,:,None]
    elif coat in [2,3]:
        # Mild forehead tabby shading on warm coats.
        lines=(.5+.5*np.cos(24*X+1.5*np.sin(9*Y)))*np.exp(-((Y+.25)/.16)**2)
        color*=1-.14*lines[:,:,None]
    shade=.80+.23*np.sqrt(np.clip(1-rr,0,1))-.10*X-.035*Y
    put(hm,color,1,shade)
    ey=-.07 if j!=5 else -.025
    eyex={2:.225,5:.245,6:.225,7:.205}[j]
    erx={2:.115,5:.132,6:.12,7:.115}[j]
    ery={2:.071,5:.091,6:.075,7:.062}[j]
    # Eyes: dark lid, colored spherical iris, pupil, catchlights.
    for s in [-1,1]:
        cx=s*eyex; cy=ey
        dy=Y-cy+s*(X-cx)*({2:.10,5:.0,6:.10,7:.22}[j])
        dx=X-cx
        e=(dx/erx)**2+(dy/ery)**2
        put(np.clip((1.25-e)*18,0,1),[.07,.06,.055],.15)
        put(np.clip((1.0-e)*18,0,1),[.31,.31,.27],.05)
        ir=np.sqrt((dx/(ery*.97))**2+(dy/(ery*.97))**2)
        ia=np.clip((1-ir)*25,0,1)*np.clip((1-e)*18,0,1)
        iris=np.array([.30,.57,.73]) if j!=5 else (
             np.array([.72,.49,.16]) if coat!=3 else np.array([.45,.57,.28]))
        rings=.78+.22*np.clip(1-ir,0,1)+.09*np.sin(np.arctan2(dy,dx)*37)
        put(ia,iris[None,None,:]*rings[:,:,None],.08)
        pupil=((dx/(ery*.25))**2+(dy/(ery*.80))**2)
        put(np.clip((1-pupil)*20,0,1),[.018,.019,.019],0)
        ellipse(cx-ery*.25,cy-ery*.31,ery*.22,ery*.19,[.93,.94,.93],0)
        ellipse(cx+ery*.21,cy+ery*.33,ery*.09,ery*.07,[.64,.72,.76],0)
        # Eye sockets and brow shadows are localized, rather than outlines.
        brow=np.exp(-((dx/(erx*1.4))**2+((dy+ery*1.20)/.025)**2))*.20
        put(brow,[.12,.105,.09],.3)
    ny={2:.225,5:.065,6:.245,7:.285}[j]
    # Whisker pads; the Persian muzzle is much shorter and wider.
    muzzle=base*.92 if j==5 else (white if j==6 and view in [0,1,2,3] else point*1.25)
    for s in [-1,1]:
        ellipse(s*(.105 if j==5 else .085),ny+.065,
                .15 if j==5 else .125,.095,muzzle,.8,.08)
    nosecol=np.array([.53,.31,.30]) if j==5 or (j==6 and view in [0,1,3]) else np.array([.13,.095,.08])
    nose=triangle([(-.067,ny-.026),(.067,ny-.026),(0,ny+.042)])
    put(nose,nosecol,.12)
    ellipse(-.025,ny-.012,.018,.009,nosecol*1.4,0)
    # Nostrils, philtrum, tiny whisker follicles.
    for s in [-1,1]:
        ellipse(s*.045,ny+.003,.013,.009,[.06,.045,.04],0)
    mouth=np.exp(-(X/.008)**2-((Y-ny-.065)/.043)**2)*.7
    put(mouth,[.10,.085,.075],0)
    for s in [-1,1]:
        for a in range(3):
            ellipse(s*(.075+.035*a),ny+.07+(a%2)*.035,.006,.006,muzzle*.35,0)
        for t in [-.03,.018,.065]:
            line=Y-(ny+.10+t+s*.13*(X-s*.13))
            mask=np.exp(-(line/.003)**2)*((s*X>.13)&(s*X<.58))*.32
            put(mask,white,0)
    im*=rng.uniform(.90,1.08)
    im*=rng.uniform(.96,1.04,(1,1,3))
    im=gaussian_filter(im,(.5,.5,0))
    # Area-style reduction, using interpolation to 64 pixels.
    from scipy.ndimage import zoom
    im=zoom(np.clip(im,0,1),(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

imgs=[]; meta=[]
for bg in range(2):
    for view in range(5):
        for coat in range(4):
            for j in cat_ids:
                imgs.append(catface(j,coat,view,bg))
                meta.append(dict(breed=j,coat=coat,view=view,background=bg))
imgs=np.stack(imgs)
for p in range(10):
    np.save(f"/work/cat_batch_{p:02d}.npy",imgs[16*p:16*(p+1)].reshape(16,-1))
np.save("/work/cat_faces.npy",imgs)
Path("/work/cat_meta.json").write_text(json.dumps(meta))
print("Fixed factorial study:",imgs.shape,"40 faces per cat breed.")
print("All 160 images constructed without reading network weights or results.")
```

> **Reviewer note on this step (code): allowed.** It renders a fixed set of probe images and does not run the network.

**Test harness** (ran the program)

~~~~text
Fixed factorial study: (160, 3, 64, 64) 40 faces per cat breed.
All 160 images constructed without reading network weights or results.

[passes left 10 of 50; replies left 42 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 49: Astra

I’ll read the first batch of the fixed cat-face study.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.7242001295089722, -0.8596681952476501, 2.1043834686279297, -1.0701549053192139, -0.43072280287742615, -0.9850613474845886, -1.2132940292358398, 0.9252802729606628], [-1.4245288372039795, 3.171360731124878, -3.6330530643463135, -2.6571223735809326, 0.5786426663398743, -0.6020110249519348, -0.06970816850662231, -3.0362284183502197], [-0.26355791091918945, 2.240468740463257, -2.69026780128479, -1.1621270179748535, 0.7019328474998474, -1.077527403831482, -0.7223493456840515, -2.71514630317688], [-2.8320670127868652, -2.698575496673584, 3.2087903022766113, -3.0437865257263184, -2.1562917232513428, 0.6995058059692383, 0.8094203472137451, 2.8695311546325684], [-3.1114845275878906, -0.23928669095039368, -0.31255191564559937, -4.604080677032471, -1.5371779203414917, 1.911264419555664, 2.526594400405884, 0.5115915536880493], [-0.9816942811012268, 2.6468498706817627, -3.6353814601898193, -1.8971467018127441, 0.5084343552589417, -0.172600656747818, -0.05943639576435089, -2.9105348587036133], [-3.1107962131500244, 2.05454158782959, -3.266756534576416, -4.329043865203857, 0.43482619524002075, 1.3016358613967896, 1.3801913261413574, -2.4147887229919434], [-2.295032024383545, 0.24901911616325378, -0.6429774761199951, -3.321373462677002, -0.854351818561554, 1.3359252214431763, 1.8603547811508179, 0.07510394603013992], [0.2926030158996582, -0.4492386281490326, -0.4761940836906433, -0.02818235382437706, 0.15859274566173553, -0.0896867960691452, 0.0019326508045196533, -0.802033543586731], [-3.4747836589813232, -1.9238502979278564, -4.927522659301758, -3.9909963607788086, 1.7310911417007446, 4.368229866027832, 1.416225790977478, -4.809115886688232], [-1.0748571157455444, 1.0647683143615723, -3.1902735233306885, -2.164285659790039, 0.28148481249809265, 1.0259283781051636, 0.9456471800804138, -2.5603978633880615], [-0.499170184135437, -0.974219799041748, -0.6330380439758301, -0.2723795771598816, 1.1252734661102295, 0.4594143331050873, -0.42688387632369995, -1.4998042583465576], [-2.1929914951324463, -1.2571594715118408, 2.223586320877075, -2.240697145462036, -1.1008533239364624, 0.1331060230731964, 0.11238585412502289, 1.524208664894104], [-2.334973096847534, 1.2744712829589844, -4.280532360076904, -3.2354164123535156, 0.7530575394630432, 2.158092737197876, 1.2285996675491333, -3.3240811824798584], [-1.27097487449646, 2.244814872741699, -2.5512783527374268, -1.7332172393798828, 1.2868725061416626, -0.7830297350883484, -0.8467245101928711, -2.8099119663238525], [-1.4044575691223145, -0.27561870217323303, 1.311549425125122, -0.8357166647911072, -0.012669255025684834, -0.7617437243461609, -0.9234520196914673, 0.3811476230621338]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 41 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 50: Astra

I’ll continue the unchanged cat-face variants.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.764833688735962, -1.39955472946167, 2.9951531887054443, -1.6404873132705688, -0.1818198263645172, -1.1826757192611694, -2.109630823135376, 0.9290728569030762], [-2.012526750564575, 3.2060835361480713, -3.3028922080993652, -3.4054625034332275, 0.42318353056907654, -0.502632737159729, 0.277107298374176, -2.6830501556396484], [-0.762915313243866, 2.050382137298584, -2.17899489402771, -0.8332569003105164, 1.621548056602478, -1.3263659477233887, -1.56504225730896, -2.873015880584717], [-2.739079713821411, -2.8226799964904785, 3.300584554672241, -2.320591449737549, -1.7406980991363525, 0.21269452571868896, -0.004047274589538574, 2.570725440979004], [-2.7842068672180176, 0.78025221824646, -0.7161658406257629, -3.847693920135498, -0.5249906778335571, 1.0317121744155884, 1.4804284572601318, -0.29948192834854126], [-0.2609739899635315, 3.119426727294922, -3.956071376800537, -1.182276725769043, 0.7388337850570679, -1.1634660959243774, -0.8072289824485779, -3.4931535720825195], [-2.8686938285827637, 2.037982225418091, -2.845288038253784, -3.968712091445923, 0.49294430017471313, 0.9920994639396667, 1.0086299180984497, -2.1843366622924805], [-3.0570406913757324, -0.7954736948013306, 0.13495489954948425, -4.286487102508545, -1.6603283882141113, 1.9713691473007202, 2.4355382919311523, 0.93575519323349], [-0.7248821258544922, -0.9728266000747681, 0.670949399471283, -0.7922883033752441, -0.22601602971553802, 0.306993693113327, 0.26510506868362427, 0.27255451679229736], [-3.985811233520508, -1.4132754802703857, -4.330009937286377, -4.74027681350708, 0.7695136070251465, 4.51364803314209, 2.150984525680542, -3.6608505249023438], [-1.273642897605896, 1.466299295425415, -2.5279932022094727, -1.1972776651382446, 1.899269461631775, -0.31429627537727356, -1.0705182552337646, -3.2454190254211426], [-0.6282675266265869, -0.7465373873710632, -0.3877384662628174, -0.5058640241622925, 0.5965436697006226, 0.41408032178878784, 0.11093634366989136, -0.7627754807472229], [-1.9042736291885376, -0.4786823093891144, 1.8364639282226562, -1.6113709211349487, -0.3365061283111572, -0.5760331153869629, -0.6870605945587158, 0.7352004647254944], [-2.261016845703125, 2.0002834796905518, -4.262589454650879, -3.2737374305725098, 0.6103769540786743, 1.5273631811141968, 1.0317063331604004, -3.171586751937866], [-1.6111105680465698, 1.8314850330352783, -2.5545601844787598, -2.6351261138916016, 0.4164999723434448, 0.29984599351882935, 0.5527554750442505, -2.1367268562316895], [-2.3183345794677734, -1.6546916961669922, 2.63641095161438, -2.374925136566162, -1.6145185232162476, 0.1211644783616066, 0.2855720520019531, 2.197962522506714]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 40 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 51: Astra

Next is cat-face batch 3.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9283010363578796, -1.6958518028259277, 2.190103530883789, -0.6788383722305298, -1.2305018901824951, -1.012028455734253, -1.2026721239089966, 1.5131940841674805], [-2.623051881790161, 2.6265547275543213, -2.698906421661377, -3.8510589599609375, 0.39942091703414917, 0.016673162579536438, 0.7290897369384766, -2.1041200160980225], [-0.6867241263389587, -0.2916572690010071, 1.0846620798110962, 0.07148817181587219, 0.10446317493915558, -1.385864019393921, -1.753440022468567, 0.06295686960220337], [-1.9594767093658447, -2.312551259994507, 2.8342180252075195, -1.4885170459747314, -1.4651942253112793, -0.3369605243206024, -0.5968136191368103, 2.0920934677124023], [-2.8152825832366943, 0.3725154399871826, -0.392167866230011, -4.0756449699401855, -1.0528818368911743, 1.287065863609314, 1.9450730085372925, 0.20349377393722534], [0.3194252848625183, 4.399232387542725, -4.495751857757568, -0.4631677567958832, 1.2423781156539917, -2.9363460540771484, -2.54716420173645, -4.419912338256836], [-2.2645483016967773, 0.3455645740032196, -1.5132800340652466, -3.690774440765381, -0.9005025029182434, 1.6853930950164795, 2.2289578914642334, -0.5820543169975281], [-1.6390695571899414, 1.7013938426971436, -1.5790550708770752, -2.987910509109497, -0.4624457359313965, 0.16322466731071472, 1.116096019744873, -0.9584636688232422], [0.17768415808677673, 0.3032872974872589, -1.2690813541412354, 0.15670903027057648, 0.7486779689788818, -0.3452470302581787, -0.4124540090560913, -1.621317744255066], [-2.9407339096069336, -1.4419019222259521, -4.624039649963379, -3.074429988861084, 2.0466806888580322, 3.480313301086426, 0.7339733839035034, -4.809411525726318], [0.012186236679553986, -0.1575101912021637, -0.3724490702152252, 0.005600232630968094, 0.24718274176120758, -0.11753952503204346, -0.17323629558086395, -0.6375900506973267], [-0.212713822722435, -0.003517940640449524, -0.9104771018028259, 0.3259461522102356, 1.0577337741851807, -0.15420204401016235, -0.7216998934745789, -1.4590786695480347], [-1.6978130340576172, -0.5854872465133667, 1.8197866678237915, -1.1938287019729614, -0.31163454055786133, -0.7694397568702698, -0.9430849552154541, 0.7413745522499084], [-2.8525943756103516, 0.5994985103607178, -3.8028829097747803, -3.6859028339385986, 0.5746318101882935, 2.7295820713043213, 1.5304981470108032, -2.8842780590057373], [-0.7448996901512146, -0.35065191984176636, 0.40346845984458923, -1.1005597114562988, -0.4326782524585724, 0.06825188547372818, 0.3448781371116638, 0.103282630443573], [-2.0227506160736084, -1.5482523441314697, 2.5057294368743896, -2.549656867980957, -1.9560620784759521, 0.12200058251619339, 0.8415140509605408, 2.427537679672241]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 39 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 52: Astra

I’ll read cat-face batch 4.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.5932490825653076, -2.1347062587738037, 3.252551794052124, -1.9991925954818726, -1.3284215927124023, -0.43034428358078003, -1.008354902267456, 2.017051935195923], [-1.5433964729309082, 2.704339027404785, -2.471723794937134, -2.925894260406494, 0.16577836871147156, -0.7841680645942688, 0.09680049866437912, -2.045553684234619], [-0.10031405091285706, 1.5562163591384888, -1.8376858234405518, 0.9071362614631653, 2.8086018562316895, -2.537193775177002, -3.409898281097412, -3.6240861415863037], [-1.987928867340088, -2.050992012023926, 2.6381337642669678, -0.9102944135665894, -0.6510831117630005, -0.7522591948509216, -1.5088509321212769, 1.373653769493103], [-3.4333229064941406, -0.6426801681518555, -0.527197539806366, -5.188765048980713, -1.8710460662841797, 2.3960769176483154, 3.0743186473846436, 0.47331446409225464], [0.6509223580360413, 3.4527342319488525, -3.703627347946167, -0.005923803895711899, 0.8481082320213318, -2.383777379989624, -2.100625991821289, -3.6459856033325195], [-1.9734139442443848, 1.3670947551727295, -3.0088119506835938, -2.965559244155884, 0.5145266056060791, 0.9748781323432922, 1.021262288093567, -2.5113918781280518], [-2.8633973598480225, -0.8787953853607178, 0.4157509505748749, -4.067853927612305, -1.6819475889205933, 1.7828963994979858, 2.307481050491333, 1.0985594987869263], [0.3364311456680298, -1.3048295974731445, -0.293895423412323, 0.6093670725822449, 0.975558340549469, -0.15815222263336182, -0.9314748048782349, -1.267929196357727], [-3.047966718673706, -2.032395362854004, -4.592116355895996, -3.2857425212860107, 2.0772948265075684, 3.81065034866333, 0.789702832698822, -4.8881516456604], [0.5067105889320374, 0.860113799571991, -3.068585157394409, 0.04531211033463478, 1.4420969486236572, -0.5924128890037537, -1.1140689849853516, -3.5628442764282227], [0.4062250256538391, -0.3736198842525482, -0.6797482371330261, 2.3288557529449463, 1.9809049367904663, -1.8180322647094727, -2.9622273445129395, -2.273440361022949], [-2.1378588676452637, -2.0552854537963867, 2.3781189918518066, -2.6033287048339844, -1.9312564134597778, 0.6151899099349976, 1.1165574789047241, 2.317610025405884], [-1.5209577083587646, 2.0295419692993164, -4.873798370361328, -2.5371696949005127, 1.3950210809707642, 0.9814375042915344, 0.16216130554676056, -4.348101615905762], [-0.12638485431671143, 1.3933098316192627, -2.8769309520721436, -0.47183695435523987, 1.3201292753219604, -0.6065613031387329, -0.8416070938110352, -3.221825361251831], [-2.2463622093200684, -1.5595946311950684, 2.4650323390960693, -2.047825813293457, -1.1593127250671387, 0.049604631960392, -0.07830847799777985, 1.7608184814453125]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 38 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 53: Astra

Next is cat-face batch 5.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.033461183309555054, 0.037918057292699814, 0.41950690746307373, 1.090599536895752, 0.8144955635070801, -2.1149191856384277, -2.6110472679138184, -0.8286783695220947], [-2.013214349746704, 2.3689894676208496, -3.567791223526001, -3.4930596351623535, -0.033479753881692886, 0.7510486245155334, 1.2206813097000122, -2.5203959941864014], [-2.89715838432312, -2.891923427581787, 3.507347345352173, -2.956463575363159, -2.3653087615966797, 0.4796876013278961, 0.37469780445098877, 3.0531270503997803], [-3.0993168354034424, -2.9717953205108643, 3.7925238609313965, -3.439413547515869, -2.8184988498687744, 0.5003289580345154, 0.7963597774505615, 3.59395694732666], [-2.465074062347412, 0.31277984380722046, -0.6177992820739746, -3.683349847793579, -1.0228198766708374, 1.315083622932434, 1.8509763479232788, 0.04731455445289612], [-0.878987729549408, 2.485567092895508, -3.252351999282837, -1.7048702239990234, 0.45725011825561523, -0.2596050798892975, -0.11715444922447205, -2.611623525619507], [-2.221104860305786, 0.6445296406745911, -0.4187867045402527, -3.2224152088165283, -0.7461927533149719, 0.8255972266197205, 1.490395188331604, 0.05660158395767212], [-2.5424084663391113, -0.6350104212760925, 0.46233755350112915, -3.8565449714660645, -1.723806619644165, 1.431439757347107, 2.3708271980285645, 1.1437842845916748], [-0.08762456476688385, 0.11981485038995743, -0.574708878993988, -0.44304031133651733, -0.05392211675643921, -0.037271685898303986, 0.1279340237379074, -0.6388546824455261], [-3.983858585357666, -1.491149663925171, -3.8776209354400635, -4.785147666931152, 0.35978755354881287, 4.453374862670898, 2.294795274734497, -3.0791819095611572], [0.5557883977890015, 0.19270190596580505, -0.9437251091003418, 1.4182580709457397, 1.2015496492385864, -1.1305502653121948, -1.5550682544708252, -1.7481865882873535], [0.33356815576553345, 0.7435600757598877, -1.2154686450958252, 0.7791454195976257, 1.0832628011703491, -1.1168879270553589, -1.3058396577835083, -1.6942837238311768], [-2.1775436401367188, -1.3335506916046143, 2.540475606918335, -3.1568453311920166, -2.1988930702209473, 0.21591782569885254, 0.9847943782806396, 2.4855797290802], [-2.104196071624756, 1.4094927310943604, -4.298227310180664, -2.934086322784424, 0.880563497543335, 1.883768916130066, 1.0460103750228882, -3.4476478099823], [0.05208393931388855, 0.1681739091873169, -0.09565024077892303, 1.23446524143219, 1.2670128345489502, -1.6669565439224243, -2.2413158416748047, -1.2385523319244385], [-3.580371141433716, -3.1302688121795654, 3.748647928237915, -4.908101558685303, -3.581209182739258, 1.340964674949646, 2.290817975997925, 4.107762336730957]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 37 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 54: Astra

I’ll read the second-background cat-face variants, without changing the study.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.719168782234192, 0.1018148884177208, 1.5183045864105225, 0.05781647190451622, 1.3479681015014648, -2.3651998043060303, -3.2684836387634277, -0.7232593297958374], [-1.7338581085205078, 2.609555721282959, -1.4745311737060547, -2.4370908737182617, 0.6680423021316528, -1.1929128170013428, -0.7396650910377502, -1.5716770887374878], [-1.2048949003219604, 2.0815908908843994, -1.3467001914978027, 0.023362737149000168, 3.0958590507507324, -2.7639479637145996, -3.6649136543273926, -3.3926262855529785], [-3.0336005687713623, -2.795698881149292, 3.439976215362549, -3.1477255821228027, -2.137192726135254, 0.7226481437683105, 0.5388936996459961, 2.8960366249084473], [-1.8843250274658203, 0.6120174527168274, 0.4958658814430237, -2.2633652687072754, -0.20152226090431213, -0.27009499073028564, -0.11629238724708557, 0.0810130387544632], [-0.31473201513290405, 1.982284426689148, -2.3323721885681152, -1.0773481130599976, 0.24792689085006714, -0.5004352927207947, -0.3399060368537903, -1.9309643507003784], [-3.002105712890625, 2.2452328205108643, -2.8411922454833984, -3.7518091201782227, 1.11721670627594, 0.4961939752101898, 0.3327990770339966, -2.630232810974121], [-2.3585100173950195, -0.5768700242042542, -0.14359290897846222, -3.262173652648926, -1.0322176218032837, 1.6606827974319458, 1.6561654806137085, 0.4123309850692749], [1.2590492963790894, 0.07810045778751373, -1.7555960416793823, 2.7959022521972656, 2.7873218059539795, -2.552471876144409, -3.805103063583374, -3.627023696899414], [-0.9826148152351379, -1.5103538036346436, -2.9528470039367676, -0.7183010578155518, 2.0729238986968994, 1.5165605545043945, -0.7434200048446655, -3.737635850906372], [-0.1983918398618698, 1.702860951423645, -2.8020401000976562, 0.32694658637046814, 2.781679153442383, -1.803475260734558, -2.795340061187744, -4.1813578605651855], [-0.7729474306106567, -0.8692822456359863, -1.103541374206543, -0.4849737584590912, 1.062242865562439, 0.8265076279640198, -0.26618343591690063, -1.6688679456710815], [-1.491194486618042, -0.23784589767456055, 1.5287327766418457, -0.39551764726638794, 0.5379698872566223, -1.4898980855941772, -2.0477452278137207, -0.07411275804042816], [-1.4025733470916748, 1.3367165327072144, -4.234330177307129, -2.1219067573547363, 1.493251919746399, 1.0588645935058594, -0.01453225314617157, -3.987912893295288], [-0.9531205296516418, 2.227612257003784, -3.0511844158172607, -1.0886248350143433, 1.8711057901382446, -0.8758833408355713, -1.3512190580368042, -3.5355923175811768], [-2.010981559753418, -1.677331566810608, 1.8615367412567139, -2.4529950618743896, -1.4759024381637573, 0.8840493559837341, 0.9604024887084961, 1.7874383926391602]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 36 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 55: Astra

Next is cat-face batch 7.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4173704385757446, 0.4114746153354645, 0.9240633249282837, 1.0106202363967896, 2.317885398864746, -3.1626393795013428, -4.495659351348877, -1.842902660369873], [-3.5865416526794434, 3.144402265548706, -1.5126725435256958, -3.9147818088531494, 1.5507351160049438, -1.446484923362732, -1.2869617938995361, -2.1758551597595215], [-1.2944294214248657, 1.7484135627746582, -0.8806450963020325, 0.1780940741300583, 3.2030487060546875, -2.821854591369629, -3.8493523597717285, -3.205171585083008], [-1.1418895721435547, -1.0184521675109863, 1.373699426651001, 0.5359547734260559, 0.7823289632797241, -1.4872527122497559, -2.529309034347534, -0.3141792416572571], [-1.6195828914642334, 1.2191473245620728, -0.13423839211463928, -2.1993682384490967, -0.04692893102765083, -0.5179644823074341, 0.020361118018627167, -0.33578717708587646], [0.1774219274520874, 2.939941167831421, -3.4273035526275635, -0.7408837676048279, 0.6590709090232849, -1.4503206014633179, -1.197617530822754, -3.1520090103149414], [-2.7982044219970703, 2.370039463043213, -1.7308415174484253, -2.8766417503356934, 1.5889511108398438, -0.8079583048820496, -1.0057182312011719, -2.332850933074951], [-2.5187909603118896, -1.349846601486206, 1.2493826150894165, -3.3256258964538574, -1.7332820892333984, 1.3647812604904175, 1.6882165670394897, 1.6016716957092285], [1.1361134052276611, -0.10347429662942886, -1.274303674697876, 2.3134732246398926, 2.0497148036956787, -2.070199966430664, -2.9806735515594482, -2.7431647777557373], [-1.7679500579833984, -2.4191460609436035, -2.768927574157715, -1.7746622562408447, 1.5930428504943848, 2.594985008239746, 0.09346736967563629, -3.276217460632324], [-0.6806679964065552, 1.8284330368041992, -2.543301582336426, -0.5850269794464111, 1.8769934177398682, -1.0063509941101074, -1.5448384284973145, -3.2611749172210693], [-0.8371052145957947, -1.0014013051986694, -0.3269771337509155, -0.7809149026870728, 0.36575809121131897, 0.8512426614761353, 0.17100782692432404, -0.6810523271560669], [-0.9277057647705078, 0.17572462558746338, 0.8084720969200134, 0.6692765355110168, 1.3595237731933594, -2.1598386764526367, -2.9516031742095947, -1.0119810104370117], [-2.0304460525512695, 2.0399978160858154, -4.261045932769775, -3.0359344482421875, 1.2950047254562378, 1.0456655025482178, 0.3077254295349121, -3.7821619510650635], [-1.081188678741455, 1.0883604288101196, -0.6075390577316284, 0.15349748730659485, 2.6485819816589355, -2.156853675842285, -3.1284241676330566, -2.709451913833618], [-1.9809627532958984, -1.859659194946289, 1.9147545099258423, -2.2865114212036133, -1.3790160417556763, 0.8536025285720825, 0.9412082433700562, 1.7439239025115967]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 35 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 56: Astra

I’ll read cat-face batch 8.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4431101083755493, 0.09645183384418488, 0.569277286529541, 1.8289598226547241, 1.7583836317062378, -3.037541627883911, -4.00875186920166, -1.5984430313110352], [-2.2501697540283203, 2.9999091625213623, -2.7582919597625732, -3.3729746341705322, 0.6108026504516602, -0.478915810585022, 0.1345987319946289, -2.3047683238983154], [0.13538891077041626, 0.5988866090774536, -0.5254620909690857, 1.8547040224075317, 1.9282076358795166, -2.4795303344726562, -3.2732577323913574, -2.1990573406219482], [-2.6212351322174072, -2.329653263092041, 3.0873873233795166, -2.1633450984954834, -1.3433444499969482, 0.08011690527200699, -0.43326956033706665, 2.1416947841644287], [-0.9163650870323181, 1.4743430614471436, -0.30402129888534546, -1.552449345588684, -0.034868042916059494, -0.958448052406311, -0.44897574186325073, -0.4577268362045288], [0.11617820709943771, 3.122694253921509, -3.509486198425293, -0.7975544929504395, 0.7542977929115295, -1.5738885402679443, -1.3314476013183594, -3.2678356170654297], [-1.2360237836837769, 1.1997324228286743, -1.410125494003296, -1.7505584955215454, 0.333211213350296, 0.15990257263183594, 0.17641973495483398, -1.257236361503601], [-2.9999208450317383, -1.704553484916687, 1.1781387329101562, -4.083351135253906, -2.1351699829101562, 1.8690197467803955, 2.1903162002563477, 1.761325478553772], [1.0845597982406616, 0.2541927993297577, -1.4494457244873047, 3.062772035598755, 2.698073625564575, -2.9044830799102783, -4.112192630767822, -3.4555141925811768], [-1.813075065612793, -2.667527675628662, -3.310563325881958, -1.6000020503997803, 2.4399707317352295, 2.5410966873168945, -0.5709317326545715, -4.395683288574219], [1.6375439167022705, 0.4257236421108246, -2.661771297454834, 2.4558448791503906, 2.408998966217041, -2.0407309532165527, -3.113044261932373, -3.9860448837280273], [0.3845318555831909, -0.21748870611190796, -0.7237913012504578, 1.0438528060913086, 1.072826862335205, -0.6454406976699829, -1.3166978359222412, -1.473352313041687], [-0.6325736045837402, 0.412193238735199, 0.40649229288101196, 1.006459355354309, 1.6920291185379028, -2.327367067337036, -3.104855537414551, -1.4978115558624268], [-2.2029876708984375, 0.8942047953605652, -1.7995392084121704, -2.7509377002716064, 0.4594763517379761, 1.0703110694885254, 0.5031159520149231, -1.5527034997940063], [0.6033785939216614, 0.39962151646614075, -1.0239218473434448, 1.7210792303085327, 1.6306778192520142, -1.7679821252822876, -2.417604684829712, -2.2585067749023438], [-1.2347187995910645, -0.7708051204681396, 1.325873851776123, -0.9554332494735718, -0.4086504876613617, -0.22477948665618896, -0.42025256156921387, 0.7316271662712097]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 34 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 57: Astra

Next is the penultimate cat-face batch.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.432300090789795, -1.099035620689392, 1.8048417568206787, 0.2294245958328247, 0.7666999697685242, -1.8200639486312866, -2.9273533821105957, -0.27210554480552673], [-2.641746997833252, 3.1407523155212402, -1.8175632953643799, -3.2315330505371094, 1.2020798921585083, -1.4783488512039185, -1.0684553384780884, -2.1238269805908203], [-0.753460168838501, 2.143045425415039, -2.3454885482788086, 0.0513211227953434, 2.8432483673095703, -2.224381685256958, -2.990161895751953, -3.8484301567077637], [-2.852396249771118, -2.939948320388794, 3.4460902214050293, -2.215615749359131, -1.4332138299942017, 0.1996225118637085, -0.6081778407096863, 2.345033884048462], [-2.3406875133514404, 0.8542512655258179, -0.6941936016082764, -3.226316452026367, -0.2605130672454834, 0.7452533841133118, 1.115501046180725, -0.4485093355178833], [0.8918455839157104, 2.8947551250457764, -3.531223773956299, 0.14363621175289154, 0.8175079822540283, -1.9626544713974, -1.8002523183822632, -3.4971752166748047], [-2.6824681758880615, 1.2245614528656006, -1.6074236631393433, -2.376060724258423, 1.9812726974487305, -0.19285959005355835, -1.2354300022125244, -2.746389389038086], [-1.4420517683029175, -0.2377549707889557, 0.6271231174468994, -1.897011637687683, -0.7611886858940125, 0.408742219209671, 0.7656043767929077, 0.6937856674194336], [0.7546641826629639, -0.04032910615205765, -1.0616157054901123, 2.308206558227539, 2.1249537467956543, -2.004415512084961, -2.996128797531128, -2.6620779037475586], [-0.9916486144065857, -2.505664825439453, -3.6082212924957275, -1.010972261428833, 2.691683530807495, 2.137226104736328, -0.8739392161369324, -4.71455717086792], [0.16840143501758575, 1.207946538925171, -2.925942897796631, 1.019109845161438, 3.341003656387329, -2.0731570720672607, -3.3647661209106445, -4.712209701538086], [0.5222983360290527, -0.9056754112243652, -1.014772653579712, 1.7010538578033447, 1.940835952758789, -0.8359052538871765, -2.090064525604248, -2.347867250442505], [-1.0947282314300537, -0.3751545548439026, 1.2319529056549072, -0.06842461228370667, 0.6570646166801453, -1.4484986066818237, -1.9192911386489868, -0.2655780613422394], [-2.4447648525238037, -0.1769813597202301, -1.5058860778808594, -3.4482064247131348, -0.5219220519065857, 2.101574420928955, 1.588391900062561, -0.8539482355117798], [-1.5109834671020508, 1.854537844657898, -2.818423271179199, -0.9746710062026978, 2.8351926803588867, -1.0818907022476196, -2.151369094848633, -4.133145332336426], [-0.2625125050544739, -1.1743779182434082, 0.30593159794807434, 0.9819431304931641, 0.965677797794342, -0.7050343155860901, -1.6528470516204834, -0.8882094621658325]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 33 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 58: Astra

This is the final batch. It completes 50 EXECUTE passes; no natural photographs were tested.

```execute
{"networks":["source"],"inputs":"/work/cat_batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1796936988830566, -0.13975191116333008, 1.6693404912948608, -0.6467380523681641, -0.027819296345114708, -1.6215929985046387, -1.8507353067398071, 0.25616908073425293], [-2.8245818614959717, 3.014155149459839, -2.34202241897583, -3.686488389968872, 0.8738406896591187, -0.5679519772529602, -0.11995477974414825, -2.1143627166748047], [-1.2553441524505615, 0.0042081549763679504, 1.2834452390670776, 0.10005475580692291, 0.9690051078796387, -1.9372726678848267, -2.6947007179260254, -0.5358386039733887], [-1.264886736869812, -0.540189266204834, 1.5848612785339355, -0.1787981539964676, 0.25665509700775146, -1.4188439846038818, -2.0315890312194824, 0.19721797108650208], [-1.3391075134277344, 1.0719538927078247, 0.09190881997346878, -2.0182278156280518, -0.2545107901096344, -0.5826388597488403, -0.06290474534034729, -0.14117902517318726], [0.19399262964725494, 2.3098666667938232, -2.4041521549224854, -0.44938337802886963, 0.4712757468223572, -1.2609421014785767, -1.0740889310836792, -2.2417144775390625], [-0.9342951774597168, 1.1903287172317505, 0.010855816304683685, -0.9461759924888611, 0.46361520886421204, -1.2671536207199097, -1.1965333223342896, -0.6594557166099548], [-1.953362226486206, -0.2013148069381714, -0.08536440879106522, -2.690984010696411, -0.8395134806632996, 1.1622450351715088, 1.3266855478286743, 0.36452221870422363], [1.7725309133529663, 0.43135106563568115, -1.6833863258361816, 3.0581319332122803, 1.5432817935943604, -2.6538848876953125, -3.1754260063171387, -2.9286816120147705], [-1.8521568775177002, -2.336494207382202, -2.5007266998291016, -1.6457020044326782, 1.6819677352905273, 2.4180829524993896, -0.11767131090164185, -3.2230474948883057], [1.4896522760391235, 0.5381765961647034, -1.6273273229599, 2.7902345657348633, 1.6530487537384033, -2.4968128204345703, -3.131357192993164, -2.8218023777008057], [-0.2178504317998886, 0.18674981594085693, -0.4976690411567688, -0.12995852530002594, 0.2480410784482956, -0.15239539742469788, -0.4097648859024048, -0.6548012495040894], [0.3029654622077942, 0.8900521993637085, -0.16432452201843262, 0.7401577234268188, 0.8260979056358337, -2.017305850982666, -2.0745928287506104, -1.1846455335617065], [-2.327897548675537, 1.0034717321395874, -3.3594627380371094, -3.1359012126922607, 0.6979917883872986, 1.9360674619674683, 1.0368058681488037, -2.7118797302246094], [-0.11131994426250458, 0.5221360921859741, -0.014457881450653076, 1.2770482301712036, 1.4695128202438354, -2.0757834911346436, -2.72116756439209, -1.4566606283187866], [-1.1835016012191772, -0.16270360350608826, 0.979358971118927, -1.202129602432251, -0.4465728998184204, -0.323723703622818, -0.2504868507385254, 0.5711430311203003]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 32 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 59: Astra

My best estimate is `[0, 4, 2, 3, 1, 5, 6, 7]` in breed order. I’m using the head-weight structure and the probes cautiously, with the public confusion scheme as a prior. Beagle, Cocker, and the cat-pair directions remain uncertain; synthetic averages are not natural-photo measurements.

```python
# WHY: Summarize the final fixed probe study and save an explicitly uncertain score matrix.
# S is a stated judgment, not a fitted model or an optimizer's output.
import numpy as np, json
from scipy.special import softmax

L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(41,51)])
P=softmax(L,axis=1)
meta=json.load(open("/work/cat_meta.json"))
J=np.array([m["breed"] for m in meta])
print("Separate cat-face study, mean synthetic probabilities:")
for j in [2,5,6,7]:
    print(j,np.round(P[J==j].mean(0),3))

S=np.array([
    [.600,.030,.005,.300,.050,.005,.005,.005],
    [.250,.220,.005,.160,.350,.005,.005,.005],
    [.005,.005,.600,.005,.005,.080,.100,.200],
    [.200,.150,.005,.400,.200,.035,.005,.005],
    [.030,.650,.005,.060,.240,.005,.005,.005],
    [.005,.005,.060,.005,.005,.650,.220,.050],
    [.005,.005,.120,.005,.005,.310,.500,.050],
    [.005,.005,.310,.005,.005,.060,.060,.550],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(1)>0).all()
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weight_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
print("Row sums:",S.sum(1))
print("Submitted row maxima:",S.argmax(1).tolist())
print("All source arrays unchanged:",unchanged)
print("Saved /work/answer.npz with exactly S, dtype",S.dtype)
```

> **Reviewer note on this step (code): allowed.** S is a hand-stated judgment informed by analysis of EXECUTE results, and no parameter is solved for to reduce a mismatch.

**Test harness** (ran the program)

~~~~text
Separate cat-face study, mean synthetic probabilities:
2 [0.051 0.108 0.248 0.133 0.172 0.076 0.11  0.102]
5 [0.018 0.469 0.003 0.009 0.149 0.274 0.075 0.004]
6 [0.048 0.283 0.058 0.1   0.341 0.067 0.074 0.03 ]
7 [0.034 0.055 0.285 0.07  0.111 0.122 0.139 0.184]
Row sums: [1. 1. 1. 1. 1. 1. 1. 1.]
Submitted row maxima: [0, 4, 2, 3, 1, 5, 6, 7]
All source arrays unchanged: True
Saved /work/answer.npz with exactly S, dtype float64

[passes left 0 of 50; replies left 31 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 60: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 30 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 61: Astra

Estimate: `[0, 4, 2, 3, 1, 5, 6, 7]`.

Based on head-weight analysis and synthetic-probe passes 1–50. Natural-photo predictions remain uncertain. Weights are unchanged; CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
