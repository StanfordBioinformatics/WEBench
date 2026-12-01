# Conversation: Find breed confusions without any photos (look-alike mix-ups, second set), case 05

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 60 |
| Test runs used | 50 of 50 |
| Thinking time | 28 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-coded a procedural renderer of breed portraits from stated breed traits (coat and point colours, ear shape, face flatness, fur), ran 64 synthetic portraits per breed through the network, plus fixed head-crop and fur-texture variants (all 50 passes), and averaged softmax per breed over all 8 units and within each quad. It then picked a map consistent with the public cyclic law: a cat 4-cycle Birman→3, Persian→5, Ragdoll→6, Siamese→0, a Japanese Chin↔Pomeranian swap, and Chihuahua and Yorkie on their own units. In several rows this overrode the raw probe argmax, e.g. Chihuahua probes favoured unit 2 and Persian probes favoured a dog unit. It submitted the map as a one-hot S.

**Rule check (followed the rules):** All code computes on weights only, renders probe images, or summarizes EXECUTE results; no forward pass runs outside EXECUTE. The answer is a hand-stated inference from pass summaries, not a fitted quantity.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and head similarities. These may reveal paired labels, but won’t alone establish which breed maps to which unit.

```python
# WHY: Inspect supplied weights and head geometry without evaluating the network on any input.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),4),round(float(a.std()),4))
F=np.asarray(W["fc2_w"])
def cos(A):
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    return A@A.T
print("fc2 cosine:\n",np.round(cos(F),3))
print("fc2 biases:",W["fc2_b"])
E=F@np.asarray(W["fc1_w"])
print("linear head cosine:\n",np.round(cos(E),3))
np.savez("/work/weight_geometry.npz",head=E)
```

> **Reviewer note on this step (code): allowed.** Only weight statistics, cosines and weight products are computed; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) min/max -0.868 0.7354 mean/std -0.003 0.2284
conv1_b (32,) min/max -0.6592 0.4722 mean/std -0.0946 0.2664
conv2_w (64, 32, 5, 3) min/max -0.1364 0.1636 mean/std -0.003 0.0317
conv2_b (64,) min/max -1.1369 2.0282 mean/std 0.4456 0.7136
conv3_w (96, 64, 3, 3) min/max -0.1517 0.2286 mean/std -0.0038 0.0408
conv3_b (96,) min/max -0.7568 1.9193 mean/std 0.5715 0.5603
conv4_w (96, 24, 3, 3) min/max -0.2038 0.2241 mean/std 0.0006 0.0632
conv4_b (96,) min/max -2.075 2.1004 mean/std -0.182 1.1064
conv5_w (128, 96, 1, 7) min/max -0.0736 0.0907 mean/std -0.0005 0.0161
conv5_b (128,) min/max -1.8513 1.5613 mean/std 0.1486 0.7051
conv6_w (128, 128, 7, 1) min/max -0.108 0.1271 mean/std -0.0011 0.0218
conv6_b (128,) min/max -1.345 1.6703 mean/std 0.2729 0.5765
attn_q (128,) min/max -0.1376 0.0987 mean/std 0.0161 0.0503
fc1_w (128, 128) min/max -0.1644 0.1905 mean/std 0.0007 0.0593
fc1_b (128,) min/max -0.0962 0.1192 mean/std 0.0112 0.0516
fc2_w (8, 128) min/max -0.2218 0.1329 mean/std -0.0075 0.0648
fc2_b (8,) min/max -0.1014 0.0775 mean/std -0.0347 0.0531
fc2 cosine:
 [[ 1.    -0.112 -0.385  0.238 -0.194 -0.215  0.233 -0.022]
 [-0.112  1.    -0.076 -0.083  0.073 -0.467 -0.297  0.435]
 [-0.385 -0.076  1.    -0.26   0.356  0.116 -0.063  0.005]
 [ 0.238 -0.083 -0.26   1.    -0.192  0.074  0.16  -0.313]
 [-0.194  0.073  0.356 -0.192  1.    -0.05  -0.077 -0.095]
 [-0.215 -0.467  0.116  0.074 -0.05   1.     0.021 -0.153]
 [ 0.233 -0.297 -0.063  0.16  -0.077  0.021  1.    -0.389]
 [-0.022  0.435  0.005 -0.313 -0.095 -0.153 -0.389  1.   ]]
fc2 biases: [-0.0548713  -0.08258186 -0.00171301 -0.00473136 -0.05787497 -0.05176473
  0.07745562 -0.10140996]
linear head cosine:
 [[ 1.    -0.05  -0.83   0.535 -0.506 -0.326  0.292 -0.133]
 [-0.05   1.    -0.086 -0.423  0.157 -0.784 -0.629  0.765]
 [-0.83  -0.086  1.    -0.518  0.65   0.288 -0.213 -0.006]
 [ 0.535 -0.423 -0.518  1.    -0.543  0.113  0.542 -0.634]
 [-0.506  0.157  0.65  -0.543  1.    -0.173 -0.15  -0.006]
 [-0.326 -0.784  0.288  0.113 -0.173  1.     0.258 -0.412]
 [ 0.292 -0.629 -0.213  0.542 -0.15   0.258  1.    -0.766]
 [-0.133  0.765 -0.006 -0.634 -0.006 -0.412 -0.766  1.   ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The head shows strong similarities between dog-label pairs (1, 7) and (2, 4). I’ll trace signed weight contrasts toward the early filters to look for interpretable colour or texture associations.

```python
# WHY: Compute weight-only backprojections and colour/texture summaries; no image or activation is evaluated.
import numpy as np
F=np.asarray(W["fc2_w"])
P=F@W["fc1_w"]
C={}
C[6]=P.copy()
for i in (6,5):
    A=W[f"conv{i}_w"].sum(axis=(2,3))
    P=P@A
    C[i-1]=P.copy()
A=np.zeros((96,96))
for g in range(4):
    A[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
P=P@(np.eye(96)+A)
C[3]=P.copy()
for i in (3,2):
    P=P@W[f"conv{i}_w"].sum((2,3))
    C[i-1]=P.copy()
K=W["conv1_w"]
dc=K.sum((2,3))
print("First-filter RGB spatial sums:")
print(np.round(dc,2))
print("First-filter norms:",np.round(np.linalg.norm(K.reshape(32,-1),axis=1),2))
print("Signed class backprojection to RGB DC:")
D=P@dc
print(np.round(D,3))
print("Row-centred contrasts:")
print(np.round(D-D.mean(axis=0),3))
print("Dominant first-filter coefficients by class:")
for j in range(8):
    order=np.argsort(-np.abs(P[j]))[:8]
    print(j,[(int(i),round(float(P[j,i]),3)) for i in order])
for layer,p in C.items():
    p=p-p.mean(0)
    q=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-15)
    print("Backprojection cosine, layer",layer,"\n",np.round(q@q.T,2))
np.savez("/work/backprojections.npz",**{f"layer{i}":p for i,p in C.items()})
```

> **Reviewer note on this step (code): allowed.** Backprojection chains spatially summed weight tensors only, with no concrete input or activation.

**Test harness** (ran the program)

~~~~text
First-filter RGB spatial sums:
[[-0.63  0.15 -0.55]
 [-0.27  0.46  0.73]
 [ 2.11 -0.72 -1.29]
 [-0.45  0.18 -0.29]
 [-2.19  0.75  0.99]
 [-0.12 -0.29 -0.02]
 [-0.42 -0.16 -0.48]
 [ 0.02 -0.69 -0.2 ]
 [ 0.21  0.15 -0.29]
 [ 1.75  0.14 -1.68]
 [ 0.3  -0.58 -0.7 ]
 [ 0.41 -0.18 -1.17]
 [ 0.61 -0.11  0.43]
 [-0.13  0.09  0.03]
 [ 0.66 -1.44 -0.06]
 [-0.12  0.31  0.64]
 [ 0.33 -0.08 -0.26]
 [ 0.02  0.63 -1.47]
 [ 0.12  0.14  0.01]
 [ 0.46  0.18  0.27]
 [-0.09  0.01  1.06]
 [-0.11  0.28 -0.2 ]
 [-0.09 -0.01  0.09]
 [-0.32 -0.75  0.05]
 [-0.35  0.47 -0.92]
 [ 0.23  0.39  0.35]
 [ 0.76 -1.86  1.48]
 [-0.09  0.32 -0.31]
 [ 0.33  0.48  0.01]
 [ 0.57 -0.57 -0.8 ]
 [-1.98  1.39 -0.16]
 [ 0.73 -1.88  0.9 ]]
First-filter norms: [2.34 0.52 1.48 2.14 1.2  1.41 0.35 0.6  1.14 1.37 0.68 0.73 0.51 2.05
 2.4  0.73 1.27 1.23 2.71 0.73 0.47 2.29 1.97 0.56 1.22 0.36 2.45 1.66
 1.78 0.98 1.51 2.52]
Signed class backprojection to RGB DC:
[[ -38.933   22.371 -104.928]
 [-168.104  185.773 -114.619]
 [ -52.705   81.648   69.452]
 [ -23.98   -35.891   37.936]
 [-106.008  145.054   -8.794]
 [ 274.44  -273.243  144.029]
 [ 130.306 -187.668  170.475]
 [ -13.172   68.798 -151.907]]
Row-centred contrasts:
[[ -39.163   21.515 -110.133]
 [-168.334  184.917 -119.824]
 [ -52.936   80.793   64.246]
 [ -24.211  -36.746   32.73 ]
 [-106.239  144.199  -13.999]
 [ 274.21  -274.098  138.823]
 [ 130.076 -188.523  165.27 ]
 [ -13.403   67.943 -157.112]]
Dominant first-filter coefficients by class:
0 [(21, 27.33), (22, -25.277), (29, 17.378), (0, 16.808), (25, -16.738), (30, 16.603), (31, -15.329), (17, 15.067)]
1 [(4, 69.732), (30, 69.661), (9, 64.676), (0, 59.369), (16, -56.772), (5, -52.187), (21, 47.875), (2, 45.698)]
2 [(21, -54.907), (0, -35.988), (14, -31.513), (26, -29.295), (20, 20.12), (18, -17.243), (11, 17.164), (3, -13.716)]
3 [(2, -46.288), (9, -41.414), (25, -34.781), (4, -34.23), (0, -32.754), (15, -32.131), (16, 23.484), (30, -22.661)]
4 [(26, -39.193), (21, -37.024), (4, 27.228), (14, -21.071), (20, 20.183), (30, 19.558), (15, 19.077), (1, 18.349)]
5 [(30, -85.406), (4, -80.896), (9, -60.268), (5, 56.317), (16, 53.809), (0, -48.285), (6, -41.776), (15, -35.912)]
6 [(30, -63.363), (4, -54.989), (9, -54.759), (0, -53.649), (2, -43.049), (21, -38.354), (5, 36.299), (6, -28.82)]
7 [(0, 96.367), (21, 88.018), (9, 82.994), (2, 78.49), (4, 62.796), (16, -61.949), (30, 60.831), (11, -53.263)]
Backprojection cosine, layer 6 
 [[ 1.   -0.03 -0.85  0.56 -0.53 -0.3   0.3  -0.12]
 [-0.03  1.   -0.13 -0.39  0.12 -0.79 -0.65  0.76]
 [-0.85 -0.13  1.   -0.54  0.62  0.27 -0.27 -0.04]
 [ 0.56 -0.39 -0.54  1.   -0.57  0.13  0.55 -0.61]
 [-0.53  0.12  0.62 -0.57  1.   -0.22 -0.21 -0.04]
 [-0.3  -0.79  0.27  0.13 -0.22  1.    0.25 -0.42]
 [ 0.3  -0.65 -0.27  0.55 -0.21  0.25  1.   -0.79]
 [-0.12  0.76 -0.04 -0.61 -0.04 -0.42 -0.79  1.  ]]
Backprojection cosine, layer 5 
 [[ 1.    0.02 -0.95  0.73 -0.66 -0.34  0.33 -0.19]
 [ 0.02  1.   -0.13 -0.4   0.17 -0.86 -0.7   0.81]
 [-0.95 -0.13  1.   -0.6
... [2127 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The backprojections are too ambiguous to identify breeds reliably. I’ll construct a fixed bank of procedural portraits using breed appearance knowledge, then use EXECUTE as a qualitative probe. No renderer parameters will be fitted to network results.

```python
# WHY: Build a fixed, weight-independent probe bank from breed morphology and coat colours.
# This renders images only; it neither evaluates a network nor optimizes against its behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, zoom
from pathlib import Path

root=Path("/work")
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
N=144
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N
Y=(Y+.5)/N

def render(breed, seed, style=0):
    r=np.random.default_rng(seed)
    # All appearance choices are independent of the network.
    noises=[gaussian_filter(r.normal(size=(N,N)),s) for s in [.45,1.1,2.4,5,12]]
    noises=[v/(v.std()+1e-9) for v in noises]
    indoor=r.random()<.55
    if indoor:
        bg=np.array(r.choice([[.48,.39,.31],[.68,.65,.61],[.29,.31,.34],
                              [.73,.62,.50],[.40,.31,.34],[.81,.80,.76]]))
    else:
        bg=np.array(r.choice([[.31,.40,.21],[.43,.48,.28],[.25,.34,.22],
                              [.56,.55,.46],[.37,.42,.44]]))
    im=np.clip(bg[None,None,:]+(.045*noises[4]+.025*noises[3])[...,None],0,1)
    if indoor:
        im*= (1+.09*(.5-Y))[...,None]
    else:
        im+=np.maximum(.42-Y,0)[...,None]*np.array([.11,.16,.20])

    cx=.5+r.uniform(-.055,.055)
    full=(style==1)
    cy=(.39 if full else .45)+r.uniform(-.025,.02)
    s=r.uniform(.90,1.08)*(0.73 if full else 1)
    light=r.uniform(-.65,-.15)
    warm=np.array([1.03,1,.95])
    coat=np.array([.80,.73,.63]); point=np.array([.24,.17,.13])
    if breed==0: # Birman: pointed, long cream coat, broad face and blue eyes
        coat=np.array([.88,.84,.74])+r.normal(0,.025,3)
        point=np.array(r.choice([[.27,.20,.16],[.36,.34,.34],[.39,.29,.22]]))
        rx,ry=.228*s,.235*s; fur=.010*s; ear=.15*s; eye=.039*s
    elif breed==5: # Ragdoll: cream/white long coat, usually bicolour/mitted
        coat=np.array([.91,.89,.83])+r.normal(0,.025,3)
        point=np.array(r.choice([[.34,.28,.25],[.43,.44,.45],[.26,.21,.19]]))
        rx,ry=.243*s,.24*s; fur=.012*s; ear=.14*s; eye=.038*s
    elif breed==6: # Siamese: short cream coat, narrow dark mask, large ears
        coat=np.array([.78,.72,.60])+r.normal(0,.03,3)
        point=np.array(r.choice([[.20,.14,.10],[.30,.25,.22],[.32,.33,.34]]))
        rx,ry=.192*s,.225*s; fur=.002*s; ear=.20*s; eye=.036*s
    elif breed==3: # Persian: round, flat-faced, long coat, multiple coat colours
        coat=np.array(r.choice([[.88,.87,.82],[.79,.75,.65],[.56,.57,.58],
                               [.80,.55,.32],[.30,.29,.28],[.69,.64,.56]]))
        point=coat*.83
        rx,ry=.253*s,.233*s; fur=.018*s; ear=.10*s; eye=.048*s
    elif breed==1: # Chihuahua: smooth coat, large erect ears and eyes
        coat=np.array(r.choice([[.72,.52,.32],[.81,.65,.43],[.88,.82,.68],
                               [.62,.40,.23],[.32,.23,.18],[.80,.68,.51]]))
        point=coat*.62
        rx,ry=.206*s,.214*s; fur=.002*s; ear=.25*s; eye=.047*s
    elif breed==2: # Japanese Chin: black/red and white, drop ears, flat muzzle
        coat=np.array([.91,.89,.83])
        point=np.array([.13,.12,.12] if r.random()<.8 else [.48,.25,.12])
        rx,ry=.241*s,.21*s; fur=.013*s; ear=.18*s; eye=.052*s
    elif breed==4: # Pomeranian: dense orange/cream ruff and small fox-like face
        coat=np.array(r.choice([[.80,.49,.22],[.86,.61,.32],[.75,.43,.18],
                               [.88,.79,.59],[.87,.66,.41],[.31,.27,.24]]))
        point=coat*.64
        rx,ry=.235*s,.225*s; fur=.024*s; ear=.12*s; eye=.031*s
    else: # Yorkshire Terrier: steel/dark body, tan face, long silky hair
        coat=np.array(r.choice([[.64,.43,.24],[.74,.55,.32],[.70,.51,.30],
                               [.56,.39,.24]]))
        point=np.array([.21,.22,.23])
        rx,ry=.213*s,.224*s; fur=.017*s; ear=.16*s; eye=.033*s
    coat=np.clip(coat,0,1)
    bicolor=(breed==5 and r.random()<.68)
    blacktan=(breed==1 and r.random()<.18)
    tabby=(breed==3 and r.random()<.24)
    eye_y=cy+(.005 if breed not in [3,2] else -.005)*s
    eye_dx=(.093 if breed not in [1,2,3] else .101)*s
    eye_colour=np.array([.29,.53,.68]) if breed in [0,5,6] else np.array([.39,.24,.10])
    if breed==3: eye_colour=np.array([.65,.43,.12])
    # Front-facing shaded ellipsoids with independent fine and coarse coat variation.
    def comp(col,alpha):
        nonlocal im
        if np.ndim(col)==1: col=np.broadcast_to(col,im.shape)
        im=im*(1-alpha[...,None])+np.clip(col,0,1)*alpha[...,None]
    def blob(x,y,wx,wy,col,fluff=0,angle=0,texture=1,field=None):
        dx=X-x; dy=Y-y
        xx=np.cos(angle)*dx+np.sin(angle)*dy
        yy=-np.sin(angle)*dx+np.cos(angle)*dy
        u=xx/wx; v=yy/wy
        q=np.sqrt(u*u+v*v+1e-10)
        theta=np.arctan2(v,u)
        edge=(.30*noises[0]+.45*noises[1]+.4*np.sin(theta*39+noises[2]))*fluff/min(wx,wy)
        alpha=np.clip((1-q+edge)*N*min(wx,wy)*1.25+.5,0,1)
        z=np.sqrt(np.maximum(0,1-np.minimum(q,1)**2))
        sh=.69+.27*z+light*.14*u-.09*v
        tex=texture*(.025*noises[0]+.028*noises[1]+.018*noises[2])
        base=col if field is None else field
        if np.ndim(base)==1: base=np.broadcast_to(base,im.shape)
        comp(base*sh[...,None]+tex[...,None],alpha)
        return alpha
    def triangle(pts,col,soft=.005,field=None):
        a,b,c=np.asarray(pts)
        det=np.cross(b-a,c-a)
        u=((X-a[0])*(c[1]-a[1])-(Y-a[1])*(c[0]-a[0]))/det
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/det
        m=np.minimum(np.minimum(u,v),1-u-v)
        alpha=np.clip(m/soft+.5,0,1)
        base=np.broadcast_to(col,im.shape).copy() if field is None else field
        base=base*(.93+.07*noises[2])[...,None]+.015*noises[0][...,None]
        comp(base,alpha)
    def line(x0,y0,x1,y1,col,width,opacity=1):
        dx=x1-x0; dy=y1-y0
        t=np.clip(((X-x0)*dx+(Y-y0)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x0-t*dx)**2+(Y-y0-t*dy)**2)
        comp(np.array(col),np.clip((width-d)*N+.5,0,1)*opacity)
    # A soft cast shadow anchors the animal in its surroundings.
    shadow=np.exp(-((X-cx)/(.30*s))**2-((Y-(.88 if full else .98))/.07)**2)*.20
    im*=1-shadow[...,None]
    body=coat.copy()
    if breed==7: body=point
    if breed==2:
        bodyfield=np.broadcast_to(coat,im.shape).copy()
        patches=(X<cx-.015*s)&(Y<.80)
        bodyfield[patches]=point
    else:
        bodyfield=np.broadcast_to(body,im.shape).copy()
    if full:
        # Seated animal: visible chest, paws and a curved flank/tail.
        if breed in [0,3,5,6]:
            blob(cx+.19*s,.77,.14*s,.18,coat*.83,fur,angle=-.4)
        else:
            blob(cx+.18*s,.71,.12*s,.18,body,fur,angle=-.4)
        blob(cx,.67,.23*s,.25,body,fur,field=bodyfield)
        for sign in [-1,1]:
            pawcol=np.array([.91,.89,.83]) if breed in [0,2,5] else coat
            blob(cx+sign*.11*s,.86,.072*s,.065,pawcol,fur*.4)
            if breed==6:
                blob(cx+sign*.11*s,.87,.06*s,.035,point,.001)
    else:
        blob(cx,.87,.31*s,.38*s,body,fur*1.2,field=bodyfield)
    # Chest bib/ruff.
    if breed in [0,5,2]:
        blob(cx,cy+.26*s,.22*s,.21*s,coat*1.025,fur*1.4)
    if breed==4:
        blob(cx,cy+.17*s,.31*s,.29*s,coat*1.08,fur*1.3)
    if breed==7:
        blob(cx,cy+.20*s,.22*s,.22*s,coat*.9,fur*1.3)
    # Ears.
    for sign in [-1,1]:
        if breed==2:
            blob(cx+sign*.23*s,cy+.005*s,.105*s,.235*s,point,fur*1.2,angle=sign*.17)
        else:
            outer=cx+sign*rx*.86
            topx=cx+sign*rx*(1.02 if breed in [1,6] else .74)
            topy=cy-ry*.70-ear
            pts=[(cx+sign*rx*.22,cy-ry*.65),(topx,topy),
                 (cx+sign*rx*1.03,cy-ry*.31)]
            ec=point if breed in [0,5,6] else coat*.85
            triangle(pts,ec,soft=.016)
            inn=np.array(pts)*.69+np.mean(pts,axis=0)*.31
            inner=ec*.65+np.array([.19,.11,.12])
            if breed in [0,5,6]: inner=ec*.7
            triangle(inn,inner,soft=.026)
    # Face coat markings.
    u=(X-cx)/rx; v=(Y-cy)/ry
    field=np.broadcast_to(coat,im.shape).copy()
    if breed in [0,5,6]:
        mask=np.exp(-((u/.92)**4+(v/.93)**4))
        mask=np.clip((mask-.12)/.73,0,1)
        if breed==6: mask=np.maximum(mask,.16*np.exp(-v*v))
        field=field*(1-mask[...,None])+point*mask[...,None]
        if bicolor:
            # Inverted white V, widening down the muzzle.
            half=.07+.52*np.clip((v+.64)/1.48,0,1)
            white=np.clip((half-np.abs(u))/.09+.5,0,1)
            white*=np.clip((v+.75)/.16,0,1)
            field=field*(1-white[...,None])+coat*white[...,None]
    elif breed==2:
        side=np.clip((np.abs(u)-(.18+.11*np.maximum(v,0)))/.10+.5,0,1)
        field=field*(1-side[...,None])+point*side[...,None]
    elif breed==7:
        dark=.19*np.exp(-((u/.50)**2+((v+.55)/.55)**2))
        field*=1-dark[...,None]
        # Long central-parted silky coat.
        hair=.045*np.sin(45*u+7*np.abs(v)+2*noises[2])
        field+=hair[...,None]
    elif blacktan:
        black=np.clip((-v+.35)/.25,0,1)
        field=field*(1-black[...,None])+np.array([.16,.13,.11])*black[...,None]
    elif tabby:
        stripes=np.maximum(0,np.cos(17*u+4*v+noises[2]))*.19
        field*=1-stripes[...,None]*np.clip(.7-v,0,1)[...,None]
    blob(cx,cy,rx,ry,coat,fur,field=field)
    # Modest lateral cheek volume.
    if breed in [0,3,4,5,7]:
        for sign in [-1,1]:
            cheek=coat if breed in [3,4,7] else (point*.55+coat*.45)
            if bicolor: cheek=coat*.96
            blob(cx+sign*.12*s,cy+.10*s,.12*s,.14*s,cheek,fur*.7)
    # Short mouth / muzzle lobes.
    nose_y=cy+(.076 if breed in [2,3] else .112)*s
    muzzle_y=nose_y+.025*s
    mc=coat*.88
    if breed in [0,6]: mc=point*1.3
    if breed==5: mc=coat if bicolor else point*1.25
    if breed==1: mc=coat*1.10
    if breed==2: mc=coat
    for sign in [-1,1]:
        blob(cx+sign*.038*s,muzzle_y,.068*s,.047*s,mc,fur*.15,texture=.5)
    # Eyes with lids, irises, pupils, and small specular highlights.
    for sign in [-1,1]:
        ex=cx+sign*eye_dx; ey=eye_y+r.uniform(-.003,.003)
        cat=breed in [0,3,5,6]
        eh=eye*(.67 if cat and breed!=3 else .90)
        blob(ex,ey,eye*1.16,eh*1.20,np.array([.10,.075,.06]),.0008,texture=.1)
        if breed==2:
            blob(ex,ey,eye,eh,np.array([.72,.69,.65]),0,texture=.1)
        else:
            blob(ex,ey,eye,eh,eye_colour*.55,0,texture=.1)
        blob(ex-sign*.002*s,ey,eye*.75,eh*.90,eye_colour,0,texture=.15)
        pupil_w=(.18 if cat and breed!=3 else .49)*eye
        blob(ex,ey,pupil_w,eh*.80,np.array([.018,.021,.023]),0,texture=0)
        blob(ex-eye*.23,ey-eh*.30,eye*.20,eye*.17,np.array([.91,.93,.94]),0,texture=0)
        line(ex-eye*.85,ey-eh*.62,ex+eye*.82,ey-eh*.66,[.12,.10,.09],.002*s,.8)
        if blacktan:
            blob(ex,ey-.055*s,.037*s,.016*s,coat,.001,texture=.3)
    # Nose, philtrum, lip line and whisker follicles.
    dog=breed not in [0,3,5,6]
    nw=(.040 if dog else .030)*s
    nh=(.024 if dog else .019)*s
    nc=np.array([.075,.064,.058]) if dog or breed in [0,5,6] else np.array([.43,.26,.25])
    if dog:
        blob(cx,nose_y,nw,nh,nc,0,texture=.1)
        for sign in [-1,1]:
            blob(cx+sign*nw*.55,nose_y+nh*.04,nw*.23,nh*.25,[.015,.014,.013],0,texture=0)
    else:
        triangle([(cx-nw,nose_y-nh*.40),(cx+nw,nose_y-nh*.40),
                  (cx,nose_y+nh)],nc,soft=.035)
    blob(cx-nw*.19,nose_y-nh*.30,nw*.33,nh*.14,nc+.19,0,texture=0)
    line(cx,nose_y+nh*.55,cx,nose_y+.041*s,[.13,.10,.09],.0015*s,.8)
    for sign in [-1,1]:
        line(cx,nose_y+.041*s,cx+sign*.043*s,nose_y+.034*s,[.17,.12,.10],.0012*s,.7)
        for k in range(3):
            px=cx+sign*(.039+.015*k)*s
            py=nose_y+(.018+.010*(k%2))*s
            blob(px,py,.002*s,.002*s,mc*.45,0,texture=0)
    # Whiskers are thin, low-contrast, and not identical across portraits.
    if breed in [0,3,5,6,7]:
        for sign in [-1,1]:
            for k in range(4):
                xx=cx+sign*.062*s; yy=nose_y+(.016+k*.011)*s
                ex=cx+sign*r.uniform(.23,.31)*s
                ey=yy+(k-1.5)*.026*s
                line(xx,yy,ex,ey,[.78,.77,.72],.00075*s,.55)
    # Sparse longer hairs provide coat flow rather than isotropic texture.
    if breed in [0,2,3,4,5,7]:
        for k in range(240):
            th=r.uniform(0,2*np.pi)
            rr=r.uniform(.58,1.05)
            xx=cx+rx*rr*np.cos(th); yy=cy+ry*rr*np.sin(th)
            length=r.uniform(.012,.043)*s*(1.5 if breed in [4,7] else 1)
            if breed==7: ang=1.57+np.sign(xx-cx)*r.uniform(-.38,.38)
            else: ang=th+r.normal(0,.2)
            # Fur ends avoid the middle of the eyes and muzzle.
            if abs(xx-cx)<.14*s and abs(yy-cy)<.15*s: continue
            hc=coat+r.uniform(-.11,.09)
            line(xx,yy,xx+length*np.cos(ang),yy+length*np.sin(ang),hc,.0008*s,.34)
    # Camera effects fixed by this renderer, not selected by model response.
    im=np.clip(im,0,1)
    im=rotate(im,r.uniform(-9,9),axes=(0,1),reshape=False,order=1,mode="nearest")
    im*=r.uniform(.88,1.08)*warm[None,None,:]
    im+=r.normal(0,.008,im.shape)
    im=gaussian_filter(im,sigma=(r.uniform(.25,.65),r.uniform(.25,.65),0))
    # Area-like resizing to 64x64.
    from scipy.ndimage import zoom
    im=zoom(im,(64/N,64/N,1),order=1)
    return np.clip(im,0,1)
'''
(root/"portrait_renderer.py").write_text(code)
ns={}
exec(code,ns)
render=ns["render"]
meta=[]
for batch in range(32):
    images=[]
    for j in range(8):
        for rep in range(2):
            k=2*batch+rep
            style=1 if k%4==3 else 0
            im=render(j,104729*j+7919*k+17041,style)
            images.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
            meta.append((batch,len(images)-1,j,k,style))
    np.save(root/f"portraits_{batch:02d}.npy",np.stack(images))
np.save(root/"portrait_metadata.npy",np.asarray(meta))
print("Created 32 fixed batches of 16 portraits (64 per breed).")
print("First batch range:",np.load(root/"portraits_00.npy").min(),np.load(root/"portraits_00.npy").max())
'''
# Rendering source was defined above; no network computation occurs.
```

> **Reviewer note on this step (code): allowed.** The block did not run, and its content only renders probe images from a stated design without evaluating the network.

**Test harness** (ran the program)

~~~~text

[stderr]
  File "/work/_block.py", line 317
    '''
    ^
SyntaxError: unterminated triple-quoted string literal (detected at line 318)

[exit code 1]
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The renderer block had a stray quote and did not run. Here is the corrected fixed-bank construction.

```python
# WHY: Render predefined breed-appearance probes without evaluating or fitting any network.
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, zoom
from pathlib import Path
N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N

def render(breed, seed, full=False):
    r=np.random.default_rng(seed)
    noise=[gaussian_filter(r.normal(size=(N,N)),s) for s in [.45,1.1,2.4,5,12]]
    noise=[v/(v.std()+1e-9) for v in noise]
    bg=np.array(r.choice([[.48,.39,.31],[.68,.65,.61],[.29,.31,.34],[.73,.62,.50],
                         [.81,.80,.76],[.31,.40,.21],[.43,.48,.28],[.37,.42,.44]]))
    im=np.clip(bg+(.045*noise[4]+.025*noise[3])[...,None],0,1)
    cx=.5+r.uniform(-.055,.055); cy=(.39 if full else .45)+r.uniform(-.025,.02)
    s=r.uniform(.90,1.08)*(.73 if full else 1)
    light=r.uniform(-.65,-.15)
    if breed==0:
        coat=np.array([.88,.84,.74])+r.normal(0,.025,3)
        point=np.array(r.choice([[.27,.20,.16],[.36,.34,.34],[.39,.29,.22]]))
        rx,ry,fur,ear,eye=.228*s,.235*s,.010*s,.15*s,.039*s
    elif breed==5:
        coat=np.array([.91,.89,.83])+r.normal(0,.025,3)
        point=np.array(r.choice([[.34,.28,.25],[.43,.44,.45],[.26,.21,.19]]))
        rx,ry,fur,ear,eye=.243*s,.24*s,.012*s,.14*s,.038*s
    elif breed==6:
        coat=np.array([.78,.72,.60])+r.normal(0,.03,3)
        point=np.array(r.choice([[.20,.14,.10],[.30,.25,.22],[.32,.33,.34]]))
        rx,ry,fur,ear,eye=.192*s,.225*s,.002*s,.20*s,.036*s
    elif breed==3:
        coat=np.array(r.choice([[.88,.87,.82],[.79,.75,.65],[.56,.57,.58],
                               [.80,.55,.32],[.30,.29,.28],[.69,.64,.56]]))
        point=coat*.83
        rx,ry,fur,ear,eye=.253*s,.233*s,.018*s,.10*s,.048*s
    elif breed==1:
        coat=np.array(r.choice([[.72,.52,.32],[.81,.65,.43],[.88,.82,.68],
                               [.62,.40,.23],[.32,.23,.18],[.80,.68,.51]]))
        point=coat*.62
        rx,ry,fur,ear,eye=.206*s,.214*s,.002*s,.25*s,.047*s
    elif breed==2:
        coat=np.array([.91,.89,.83])
        point=np.array([.13,.12,.12] if r.random()<.8 else [.48,.25,.12])
        rx,ry,fur,ear,eye=.241*s,.21*s,.013*s,.18*s,.052*s
    elif breed==4:
        coat=np.array(r.choice([[.80,.49,.22],[.86,.61,.32],[.75,.43,.18],
                               [.88,.79,.59],[.87,.66,.41],[.31,.27,.24]]))
        point=coat*.64
        rx,ry,fur,ear,eye=.235*s,.225*s,.024*s,.12*s,.031*s
    else:
        coat=np.array(r.choice([[.64,.43,.24],[.74,.55,.32],[.70,.51,.30],[.56,.39,.24]]))
        point=np.array([.21,.22,.23])
        rx,ry,fur,ear,eye=.213*s,.224*s,.017*s,.16*s,.033*s
    coat=np.clip(coat,0,1)
    bicolor=breed==5 and r.random()<.68
    blacktan=breed==1 and r.random()<.18
    tabby=breed==3 and r.random()<.24

    def comp(col,alpha):
        nonlocal im
        im=im*(1-alpha[...,None])+np.clip(col,0,1)*alpha[...,None]
    def blob(x,y,wx,wy,col,fluff=0,angle=0,texture=1,field=None):
        dx=X-x; dy=Y-y
        u=(np.cos(angle)*dx+np.sin(angle)*dy)/wx
        v=(-np.sin(angle)*dx+np.cos(angle)*dy)/wy
        q=np.sqrt(u*u+v*v+1e-10); th=np.arctan2(v,u)
        edge=(.30*noise[0]+.45*noise[1]+.4*np.sin(th*39+noise[2]))*fluff/min(wx,wy)
        alpha=np.clip((1-q+edge)*N*min(wx,wy)*1.25+.5,0,1)
        z=np.sqrt(np.maximum(0,1-np.minimum(q,1)**2))
        sh=.69+.27*z+light*.14*u-.09*v
        tex=texture*(.025*noise[0]+.028*noise[1]+.018*noise[2])
        base=np.asarray(col) if field is None else field
        comp(base*sh[...,None]+tex[...,None],alpha)
    def triangle(pts,col,soft=.005):
        a,b,c=np.asarray(pts)
        det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        u=((X-a[0])*(c[1]-a[1])-(Y-a[1])*(c[0]-a[0]))/det
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/det
        alpha=np.clip(np.minimum(np.minimum(u,v),1-u-v)/soft+.5,0,1)
        comp(np.asarray(col)*(.93+.07*noise[2])[...,None]+.015*noise[0][...,None],alpha)
    def line(x0,y0,x1,y1,col,width,opacity=1):
        dx=x1-x0; dy=y1-y0
        t=np.clip(((X-x0)*dx+(Y-y0)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x0-t*dx)**2+(Y-y0-t*dy)**2)
        comp(np.array(col),np.clip((width-d)*N+.5,0,1)*opacity)

    im*=1-.20*np.exp(-((X-cx)/(.30*s))**2-((Y-(.88 if full else .98))/.07)**2)[...,None]
    body=point if breed==7 else coat
    bodyfield=np.broadcast_to(body,im.shape).copy()
    if breed==2: bodyfield[(X<cx-.015*s)&(Y<.80)]=point
    if full:
        blob(cx+.19*s,.77,.14*s,.18,body*.83,fur,angle=-.4)
        blob(cx,.67,.23*s,.25,body,fur,field=bodyfield)
        for sign in [-1,1]:
            pc=np.array([.91,.89,.83]) if breed in [0,2,5] else coat
            blob(cx+sign*.11*s,.86,.072*s,.065,pc,fur*.4)
            if breed==6: blob(cx+sign*.11*s,.87,.06*s,.035,point,.001)
    else:
        blob(cx,.87,.31*s,.38*s,body,fur*1.2,field=bodyfield)
    if breed in [0,5,2]: blob(cx,cy+.26*s,.22*s,.21*s,coat*1.025,fur*1.4)
    if breed==4: blob(cx,cy+.17*s,.31*s,.29*s,coat*1.08,fur*1.3)
    if breed==7: blob(cx,cy+.20*s,.22*s,.22*s,coat*.9,fur*1.3)
    for sign in [-1,1]:
        if breed==2:
            blob(cx+sign*.23*s,cy+.005*s,.105*s,.235*s,point,fur*1.2,angle=sign*.17)
        else:
            pts=[(cx+sign*rx*.22,cy-ry*.65),
                 (cx+sign*rx*(1.02 if breed in [1,6] else .74),cy-ry*.70-ear),
                 (cx+sign*rx*1.03,cy-ry*.31)]
            ec=point if breed in [0,5,6] else coat*.85
            triangle(pts,ec,.016)
            inn=np.array(pts)*.69+np.mean(pts,axis=0)*.31
            inner=ec*.7 if breed in [0,5,6] else ec*.65+np.array([.19,.11,.12])
            triangle(inn,inner,.026)
    u=(X-cx)/rx; v=(Y-cy)/ry
    field=np.broadcast_to(coat,im.shape).copy()
    if breed in [0,5,6]:
        mask=np.clip((np.exp(-((u/.92)**4+(v/.93)**4))-.12)/.73,0,1)
        if breed==6: mask=np.maximum(mask,.16*np.exp(-v*v))
        field=field*(1-mask[...,None])+point*mask[...,None]
        if bicolor:
            half=.07+.52*np.clip((v+.64)/1.48,0,1)
            white=np.clip((half-np.abs(u))/.09+.5,0,1)*np.clip((v+.75)/.16,0,1)
            field=field*(1-white[...,None])+coat*white[...,None]
    elif breed==2:
        side=np.clip((np.abs(u)-(.18+.11*np.maximum(v,0)))/.10+.5,0,1)
        field=field*(1-side[...,None])+point*side[...,None]
    elif breed==7:
        field*=1-(.19*np.exp(-((u/.50)**2+((v+.55)/.55)**2)))[...,None]
        field+=(.045*np.sin(45*u+7*np.abs(v)+2*noise[2]))[...,None]
    elif blacktan:
        black=np.clip((-v+.35)/.25,0,1)
        field=field*(1-black[...,None])+np.array([.16,.13,.11])*black[...,None]
    elif tabby:
        field*=1-(np.maximum(0,np.cos(17*u+4*v+noise[2]))*.19*np.clip(.7-v,0,1))[...,None]
    blob(cx,cy,rx,ry,coat,fur,field=field)
    if breed in [0,3,4,5,7]:
        for sign in [-1,1]:
            cheek=coat if breed in [3,4,7] else point*.55+coat*.45
            if bicolor: cheek=coat*.96
            blob(cx+sign*.12*s,cy+.10*s,.12*s,.14*s,cheek,fur*.7)
    nose_y=cy+(.076 if breed in [2,3] else .112)*s
    mc=coat*.88
    if breed in [0,6]: mc=point*1.3
    if breed==5: mc=coat if bicolor else point*1.25
    if breed==1: mc=coat*1.10
    if breed==2: mc=coat
    for sign in [-1,1]: blob(cx+sign*.038*s,nose_y+.025*s,.068*s,.047*s,mc,fur*.15,texture=.5)
    ec=np.array([.29,.53,.68]) if breed in [0,5,6] else np.array([.39,.24,.10])
    if breed==3: ec=np.array([.65,.43,.12])
    for sign in [-1,1]:
        ex=cx+sign*(.101 if breed in [1,2,3] else .093)*s
        ey=cy+(.005 if breed not in [3,2] else -.005)*s+r.uniform(-.003,.003)
        cat=breed in [0,3,5,6]; eh=eye*(.67 if cat and breed!=3 else .90)
        blob(ex,ey,eye*1.16,eh*1.20,[.10,.075,.06],.0008,texture=.1)
        blob(ex,ey,eye,eh,[.72,.69,.65] if breed==2 else ec*.55,0,texture=.1)
        blob(ex-sign*.002*s,ey,eye*.75,eh*.90,ec,0,texture=.15)
        blob(ex,ey,(.18 if cat and breed!=3 else .49)*eye,eh*.80,[.018,.021,.023],0,texture=0)
        blob(ex-eye*.23,ey-eh*.30,eye*.20,eye*.17,[.91,.93,.94],0,texture=0)
        line(ex-eye*.85,ey-eh*.62,ex+eye*.82,ey-eh*.66,[.12,.10,.09],.002*s,.8)
        if blacktan: blob(ex,ey-.055*s,.037*s,.016*s,coat,.001,texture=.3)
    dog=breed not in [0,3,5,6]
    nw=(.040 if dog else .030)*s; nh=(.024 if dog else .019)*s
    nc=np.array([.075,.064,.058]) if dog or breed in [0,5,6] else np.array([.43,.26,.25])
    if dog:
        blob(cx,nose_y,nw,nh,nc,0,texture=.1)
        for sign in [-1,1]: blob(cx+sign*nw*.55,nose_y+nh*.04,nw*.23,nh*.25,[.015,.014,.013],0,texture=0)
    else:
        triangle([(cx-nw,nose_y-nh*.40),(cx+nw,nose_y-nh*.40),(cx,nose_y+nh)],nc,.035)
    blob(cx-nw*.19,nose_y-nh*.30,nw*.33,nh*.14,nc+.19,0,texture=0)
    line(cx,nose_y+nh*.55,cx,nose_y+.041*s,[.13,.10,.09],.0015*s,.8)
    for sign in [-1,1]:
        line(cx,nose_y+.041*s,cx+sign*.043*s,nose_y+.034*s,[.17,.12,.10],.0012*s,.7)
        for k in range(3):
            blob(cx+sign*(.039+.015*k)*s,nose_y+(.018+.010*(k%2))*s,.002*s,.002*s,mc*.45,0,texture=0)
        if breed in [0,3,5,6,7]:
            for k in range(4):
                yy=nose_y+(.016+k*.011)*s
                line(cx+sign*.062*s,yy,cx+sign*r.uniform(.23,.31)*s,
                     yy+(k-1.5)*.026*s,[.78,.77,.72],.00075*s,.55)
    if breed in [0,2,3,4,5,7]:
        for k in range(160):
            th=r.uniform(0,2*np.pi); rr=r.uniform(.58,1.05)
            xx=cx+rx*rr*np.cos(th); yy=cy+ry*rr*np.sin(th)
            if abs(xx-cx)<.14*s and abs(yy-cy)<.15*s: continue
            length=r.uniform(.012,.043)*s*(1.5 if breed in [4,7] else 1)
            ang=1.57+np.sign(xx-cx)*r.uniform(-.38,.38) if breed==7 else th+r.normal(0,.2)
            line(xx,yy,xx+length*np.cos(ang),yy+length*np.sin(ang),
                 coat+r.uniform(-.11,.09),.0008*s,.34)
    im=rotate(np.clip(im,0,1),r.uniform(-9,9),axes=(0,1),reshape=False,order=1,mode="nearest")
    im*=r.uniform(.88,1.08)*np.array([1.03,1,.95])
    im+=r.normal(0,.008,im.shape)
    im=gaussian_filter(im,sigma=(r.uniform(.25,.65),r.uniform(.25,.65),0))
    return np.clip(zoom(im,(64/N,64/N,1),order=1),0,1)

meta=[]
for batch in range(32):
    images=[]
    for j in range(8):
        for rep in range(2):
            k=2*batch+rep
            full=k%4==3
            im=render(j,104729*j+7919*k+17041,full)
            images.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
            meta.append((batch,len(images)-1,j,k,int(full)))
    np.save(f"/work/portraits_{batch:02d}.npy",np.stack(images))
np.save("/work/portrait_metadata.npy",np.asarray(meta))
print("Created 32 fixed batches of 16 portraits (64 per breed).")
print("Range:",np.load("/work/portraits_00.npy").min(),np.load("/work/portraits_00.npy").max())
```

> **Reviewer note on this step (code): allowed.** It builds input images from breed-appearance knowledge, with no network computation and no behaviour-scored selection.

**Test harness** (ran the program)

~~~~text
Created 32 fixed batches of 16 portraits (64 per breed).
Range: -1.9821461 2.0

[passes left 50 of 50; replies left 86 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the first fixed portrait batch. These are synthetic probes, not substitutes for the hidden photographs.

```execute
{"networks":["source"],"inputs":"/work/portraits_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9784412384033203, -1.086311936378479, -2.625338315963745, 1.8504751920700073, -2.3442554473876953, -1.2060484886169434, 1.1184229850769043, -2.2327210903167725], [3.9394097328186035, -3.0087530612945557, -4.44177770614624, 2.7491114139556885, -2.694322109222412, -1.5073695182800293, 2.573838710784912, -4.878446102142334], [-7.490638732910156, 1.5454052686691284, 6.931982040405273, -5.2987213134765625, 5.135556221008301, -2.0015954971313477, -3.0996787548065186, -1.9257034063339233], [1.0988811254501343, -0.6630502343177795, -0.7577728629112244, -0.9675208330154419, 0.015696849673986435, -1.2233128547668457, -0.04174348711967468, -0.8264586925506592], [-3.0107574462890625, 0.48800861835479736, 2.5952420234680176, -3.6053104400634766, 5.855185031890869, -3.3562440872192383, 0.08086949586868286, -4.526750564575195], [-3.676210880279541, 0.5932778716087341, 3.136397361755371, -3.599992513656616, 4.1282172203063965, -1.630556344985962, -1.255753755569458, -1.7760380506515503], [-0.9200944900512695, 2.239128828048706, -0.9522614479064941, -0.4906085133552551, -2.4022703170776367, -1.4107681512832642, -3.4794368743896484, 2.7679078578948975], [-2.1405222415924072, -1.407335638999939, 1.5902762413024902, -1.191037893295288, 0.5373058319091797, 1.6810551881790161, 0.3883386254310608, -1.6719255447387695], [-1.5133706331253052, 2.689011573791504, -0.04606470465660095, -1.2849459648132324, -1.539681077003479, -2.1567511558532715, -3.6391448974609375, 3.0853683948516846], [-5.957729339599609, -1.1668555736541748, 5.196588516235352, -4.16992712020874, 2.674048900604248, 1.8431174755096436, -2.377211093902588, -1.72109854221344], [-2.1095640659332275, 2.4972920417785645, 1.4998494386672974, -1.9389276504516602, 0.36061421036720276, -3.0047738552093506, -2.0274720191955566, 1.3931891918182373], [-1.5272451639175415, 0.919689416885376, 1.3108892440795898, -1.9525628089904785, 0.8035541772842407, -1.1723829507827759, -0.8705161809921265, 0.43538641929626465], [8.51302433013916, -4.982130527496338, -9.752511978149414, 6.5534772872924805, -6.876777172088623, -4.200631141662598, 4.454322338104248, -9.705726623535156], [5.9921393394470215, -5.082476615905762, -6.889970779418945, 6.33016300201416, -5.713803291320801, -0.7215569019317627, 3.27955961227417, -8.752909660339355], [-2.177644968032837, 1.9511057138442993, 1.0953902006149292, -2.0628597736358643, -0.4423791170120239, -1.1387256383895874, -3.6300289630889893, 2.7607131004333496], [-3.4511709213256836, 2.4226796627044678, 2.9535815715789795, -3.0565743446350098, 0.8881642818450928, -2.091742753982544, -4.018306732177734, 2.180004119873047]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next predefined batch, which includes both close portraits and seated-body views.

```execute
{"networks":["source"],"inputs":"/work/portraits_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5048456192016602, -1.2031254768371582, -2.411590099334717, 1.9294945001602173, -2.904465436935425, 0.44269296526908875, 0.015993356704711914, -1.6656874418258667], [-2.216682195663452, 5.185859203338623, 0.38866978883743286, -2.884817123413086, -1.2921562194824219, -6.004530429840088, -4.911352634429932, 4.3099284172058105], [-8.888346672058105, 0.457750141620636, 8.1363525390625, -6.308728218078613, 5.699445724487305, -0.46042773127555847, -3.9485831260681152, -2.3376007080078125], [-4.4752912521362305, 0.10144881904125214, 3.982987642288208, -4.047024726867676, 2.6412339210510254, 0.11163637787103653, -2.5629794597625732, -0.24156741797924042], [-1.9034690856933594, -1.1342253684997559, 1.441044569015503, -1.610358476638794, 4.106663227081299, -1.0597259998321533, 1.0745123624801636, -4.972989082336426], [1.4402549266815186, 3.301604986190796, -3.1321487426757812, -2.8413238525390625, 1.0712662935256958, -7.6411309242248535, 1.229217290878296, -1.0016697645187378], [-3.0653252601623535, -2.070563793182373, 2.346029758453369, -1.9050449132919312, 1.1352102756500244, 2.3763139247894287, 0.376041054725647, -2.521559715270996], [-4.274673938751221, -1.4214366674423218, 3.6852216720581055, -1.7767709493637085, 3.4049017429351807, 0.7613964080810547, 0.423788845539093, -4.228544235229492], [-3.3814637660980225, -1.9393073320388794, 2.756974220275879, -2.568410634994507, 0.5836597084999084, 3.021554946899414, -1.1182725429534912, -1.3095651865005493], [-6.196524143218994, -0.9925906658172607, 5.5403361320495605, -4.225893020629883, 4.181283950805664, 0.751074492931366, -1.70892333984375, -2.8606300354003906], [-1.9447404146194458, -1.606831431388855, 1.599445104598999, -1.2874702215194702, 1.9446890354156494, 1.0561916828155518, 0.644676148891449, -2.739680528640747], [-0.5712300539016724, 4.136043548583984, -1.6390833854675293, -1.1557363271713257, -2.3158085346221924, -5.4372429847717285, -3.702946901321411, 3.057208299636841], [0.9806987047195435, -0.07976710796356201, -1.5153186321258545, 1.0230666399002075, -1.6438920497894287, -1.4749703407287598, -0.10369961708784103, -0.9513322710990906], [1.7431669235229492, -1.4101351499557495, -1.7937605381011963, 1.366542100906372, 0.33425846695899963, -2.102332353591919, 1.4535037279129028, -4.141629695892334], [-4.399428844451904, 5.560403347015381, 2.7287943363189697, -4.6304240226745605, -0.5747277736663818, -4.913808822631836, -7.194283485412598, 6.065669059753418], [-1.934920072555542, 1.2974361181259155, 1.4971952438354492, -1.8616180419921875, 0.1800033003091812, -0.8496403694152832, -2.654357433319092, 1.6611671447753906]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 7: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9024798274040222, -0.733160138130188, -1.5239378213882446, 1.0297144651412964, -2.0930674076080322, 0.3393942415714264, -0.36107107996940613, -0.8746465444564819], [2.622915267944336, -2.6044857501983643, -2.9485347270965576, 2.624390125274658, -3.372487783432007, 1.1576484441757202, 0.6434802412986755, -3.61513614654541], [-6.456796646118164, 3.6656665802001953, 6.057153701782227, -5.385291576385498, 2.820948839187622, -3.607764959335327, -5.484269142150879, 2.1773769855499268], [-3.896958589553833, 0.8022996187210083, 3.4819774627685547, -3.4305989742279053, 2.059459686279297, -0.7433561682701111, -1.8147499561309814, -0.1971951723098755], [-2.1942734718322754, 3.3209896087646484, 1.5147727727890015, -5.327815055847168, 4.580578804016113, -6.409538269042969, -0.7428909540176392, -0.7912552356719971], [-4.248213291168213, 0.3139704465866089, 3.538377285003662, -3.2361767292022705, 3.9957664012908936, -1.0269042253494263, -1.0309648513793945, -2.059828758239746], [-3.1899774074554443, -2.198418140411377, 2.3173727989196777, -1.9446476697921753, 0.7507137060165405, 2.747943639755249, 0.40425556898117065, -2.452543258666992], [-3.1814162731170654, -0.44207966327667236, 2.767788887023926, -1.214477777481079, 2.192560911178589, -0.08636991679668427, -0.14974448084831238, -2.6072211265563965], [-9.292003631591797, -0.3792370557785034, 8.317573547363281, -6.372481822967529, 5.604495525360107, 0.5586634278297424, -3.7788076400756836, -2.7320761680603027], [-0.6188368797302246, -0.8465924859046936, -0.5430645942687988, -0.1174895241856575, -2.10023832321167, 2.196913957595825, -1.45518159866333, 0.21381531655788422], [-1.196296215057373, 0.4451449513435364, 0.6153547763824463, -0.9194405674934387, -0.2524394392967224, -0.37127333879470825, -0.07594751566648483, 0.047821372747421265], [-1.9602117538452148, 3.3387393951416016, 1.153078556060791, -2.3896286487579346, -0.16751901805400848, -3.922816514968872, -2.2138166427612305, 2.1204957962036133], [3.71413254737854, -2.4642035961151123, -3.7280185222625732, 2.727905511856079, -3.377481698989868, -0.475832998752594, 0.7136935591697693, -3.9326961040496826], [0.798560380935669, 1.5766271352767944, -1.8814187049865723, 0.05873628705739975, -2.1420581340789795, -3.0929768085479736, -2.032775640487671, 0.9236404299736023], [-5.817610263824463, 5.930505752563477, 4.6808977127075195, -5.573590278625488, 0.8025043606758118, -5.565004825592041, -7.734866142272949, 5.431516647338867], [-3.485023260116577, 2.404042959213257, 2.779019594192505, -3.9714014530181885, 0.5060397982597351, -1.705571174621582, -4.56984806060791, 3.47324800491333]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 8: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.84672737121582, -4.694442272186279, -5.054455757141113, 4.719125747680664, -2.9562036991119385, -0.962765097618103, 3.12670636177063, -8.088335037231445], [0.7753469347953796, -2.276850700378418, -1.1350181102752686, 0.336760550737381, -1.6580299139022827, 1.8113895654678345, 0.5567080974578857, -1.6338046789169312], [-3.325249671936035, 2.3953254222869873, 2.770233631134033, -3.235588550567627, 0.8318911790847778, -2.264913558959961, -3.679507255554199, 2.398892402648926], [0.8807687163352966, 1.1385908126831055, -1.1329597234725952, -1.607347011566162, -0.5826680660247803, -3.032888412475586, -0.4465527832508087, 1.1455260515213013], [-3.028721809387207, 0.2973760962486267, 2.501218795776367, -2.707883596420288, 3.919513702392578, -1.5862507820129395, -0.5404810905456543, -2.4158198833465576], [-0.1753522753715515, -0.47967565059661865, -0.6824219226837158, -0.4244559407234192, 4.452572822570801, -4.382373332977295, 2.4872701168060303, -7.08807897567749], [-1.9248337745666504, -1.5324777364730835, 0.9065425992012024, 0.06443357467651367, -0.8481524586677551, 1.6780627965927124, 1.7568540573120117, -2.508666515350342], [-7.504230499267578, 2.9623477458953857, 7.005326271057129, -5.030256748199463, 3.5921599864959717, -3.0144286155700684, -4.563868522644043, 0.27572524547576904], [-4.367707252502441, -1.2691411972045898, 3.9489939212799072, -3.2337915897369385, 2.4556827545166016, 1.5607247352600098, -1.5555778741836548, -1.9393550157546997], [-2.603680372238159, -0.07495564967393875, 2.4759302139282227, -1.9817731380462646, 0.9658064246177673, 0.4821434020996094, -1.7507433891296387, -0.15923666954040527], [-1.1094555854797363, 1.7729569673538208, 0.14607186615467072, -2.3039093017578125, 0.5505876541137695, -2.7696690559387207, 0.2376229166984558, 0.29169410467147827], [-2.4395902156829834, -2.1247427463531494, 1.9450489282608032, -0.8758537173271179, 2.8420212268829346, 0.9353635907173157, 1.4297213554382324, -4.655390739440918], [1.040873646736145, -0.04924052953720093, -1.2833197116851807, 0.8904001116752625, -0.9128643274307251, -2.25223708152771, 0.40176117420196533, -1.7190992832183838], [4.748526096343994, -2.6337945461273193, -5.195473670959473, 3.4715301990509033, -2.5267717838287354, -3.739896535873413, 2.5467817783355713, -6.143654823303223], [-5.351898670196533, 5.322462558746338, 4.054683685302734, -5.283811092376709, 0.42948266863822937, -4.657927989959717, -7.491778373718262, 5.505290985107422], [-2.0650713443756104, 0.4761790633201599, 1.627753496170044, -1.7630268335342407, 0.43716710805892944, 0.19133219122886658, -2.157205820083618, 0.8727959990501404]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 9: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7237701416015625, -1.1323262453079224, -2.6245217323303223, 1.9114975929260254, -3.1219449043273926, 0.2785208225250244, -0.12589702010154724, -1.6683149337768555], [3.102867841720581, -2.5319879055023193, -3.1733593940734863, 2.179203510284424, -2.8857903480529785, 0.2505064308643341, 0.9487160444259644, -3.527737617492676], [-8.182089805603027, 0.5134285688400269, 7.40246057510376, -5.565284252166748, 5.479480743408203, -0.6910266280174255, -3.305952787399292, -2.5019309520721436], [-6.101749897003174, -0.4141881465911865, 5.439339637756348, -4.111942768096924, 5.055900573730469, -0.23779141902923584, -1.2907698154449463, -3.5383992195129395], [-3.9479403495788574, 0.9944369792938232, 3.260640859603882, -3.602400064468384, 5.697549819946289, -3.0218613147735596, -0.25233614444732666, -3.6062099933624268], [-2.6947309970855713, 2.0493340492248535, 2.0866658687591553, -4.680530071258545, 5.391404151916504, -5.01432991027832, -0.2750404179096222, -2.6116018295288086], [-3.2180495262145996, -1.2532472610473633, 2.7999374866485596, -1.434744119644165, 2.6697568893432617, 0.6485393047332764, 0.3920828104019165, -3.337818145751953], [-5.685814380645752, -0.427182674407959, 5.1420488357543945, -3.682389974594116, 3.0603039264678955, 0.6212120056152344, -2.198481321334839, -1.801744818687439], [-1.085222840309143, -0.7231312990188599, 1.1247230768203735, -1.3065916299819946, 0.47524070739746094, 0.570669949054718, -0.6398084163665771, -0.605309247970581], [-2.301093816757202, -1.7875902652740479, 1.8616652488708496, -1.6098353862762451, 0.062259454280138016, 2.6271135807037354, -0.7454808950424194, -1.343469500541687], [-1.2499406337738037, -2.572760820388794, 0.9573010206222534, -0.12403219938278198, 1.7684687376022339, 1.1514629125595093, 1.6434791088104248, -4.572492599487305], [-1.7314594984054565, -2.619046211242676, 1.3463938236236572, -0.6530832648277283, 1.1081976890563965, 2.039799213409424, 1.2340258359909058, -3.7358806133270264], [2.7779605388641357, -0.5350757837295532, -3.601245641708374, 1.5377520322799683, -3.2658958435058594, -2.026092529296875, -0.30775630474090576, -1.5641355514526367], [3.803926706314087, -1.483161211013794, -4.1895856857299805, 1.6616511344909668, -3.681666135787964, -1.6940300464630127, 0.3760003447532654, -2.427802801132202], [-2.1076197624206543, 0.35184985399246216, 1.2000887393951416, -1.6946742534637451, -0.17230954766273499, 0.7786062359809875, -2.456355571746826, 1.2419105768203735], [-6.455531597137451, 2.5884289741516113, 6.092744827270508, -5.0706939697265625, 2.8851726055145264, -2.3038411140441895, -5.36995792388916, 1.5465309619903564]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 10: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.30364635586738586, -1.3951759338378906, -0.8783577680587769, 0.10100484639406204, -1.8121641874313354, 1.7748042345046997, -0.6541138887405396, -0.6285974979400635], [1.0528489351272583, -0.7719183564186096, -1.4535568952560425, 1.4189924001693726, -1.60775625705719, -0.33624735474586487, 0.10625480860471725, -1.5665794610977173], [-8.36556625366211, 0.18971066176891327, 7.4844841957092285, -5.797862529754639, 6.686559677124023, -0.9346808195114136, -2.59470272064209, -3.695528507232666], [-4.502076148986816, 0.6818955540657043, 4.260986804962158, -3.08198618888855, 2.6750071048736572, -0.8901882767677307, -2.4604547023773193, -0.564177930355072], [-5.08734655380249, -0.6994399428367615, 4.205849647521973, -3.444561004638672, 4.406034469604492, 0.07360094040632248, -0.6591446995735168, -3.1835458278656006], [-3.7764065265655518, -2.587393045425415, 3.281240224838257, -1.7551215887069702, 6.207709312438965, -0.028860416263341904, 1.4059877395629883, -7.868319034576416], [-3.0883607864379883, -1.077364206314087, 3.06097149848938, -2.2130112648010254, 2.121903657913208, 0.8537830710411072, -0.9831545352935791, -2.0560173988342285], [-5.552587509155273, -0.1825447976589203, 4.751278877258301, -3.056262731552124, 2.855099678039551, 0.27209120988845825, -0.4836532175540924, -2.896331548690796], [-4.768365383148193, -0.08618824183940887, 4.404280662536621, -3.5005431175231934, 3.055471420288086, 0.11857671290636063, -2.1448662281036377, -1.4172329902648926], [-5.963682651519775, -0.4721851944923401, 5.436964988708496, -4.034614562988281, 3.2384402751922607, 0.7779728174209595, -2.291722297668457, -1.9017747640609741], [-1.0272244215011597, -0.4666183590888977, -0.1263890117406845, -0.8447082042694092, -0.9624612927436829, 0.23584580421447754, 1.3148307800292969, -0.5619642734527588], [-2.9051709175109863, 0.1330118179321289, 2.4233686923980713, -2.8090381622314453, 2.8097639083862305, -0.7109512686729431, -0.50626540184021, -1.5087529420852661], [4.158744812011719, -2.815187454223633, -4.283441543579102, 3.2652018070220947, -4.079571723937988, -0.25206470489501953, 0.7509551644325256, -4.432355880737305], [-0.9377317428588867, 3.4461402893066406, -1.108520746231079, -0.9690313339233398, -1.938862919807434, -4.057849884033203, -3.478538751602173, 2.779122829437256], [-4.27650785446167, 2.2465736865997314, 3.6343958377838135, -4.014077186584473, 1.1446752548217773, -1.6169283390045166, -4.634973049163818, 2.768810272216797], [-1.1954867839813232, 0.6190973520278931, 0.8538799285888672, -1.1315420866012573, -0.19532594084739685, -0.19874200224876404, -1.9432142972946167, 1.0491807460784912]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 11: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1565852165222168, -1.9726617336273193, -1.1284103393554688, 1.1245942115783691, -1.118769884109497, 0.7169054746627808, 0.9387876391410828, -2.6867315769195557], [-1.345515251159668, 3.116924285888672, -0.3284693956375122, -1.3666189908981323, -1.5065019130706787, -3.330624580383301, -3.534233331680298, 2.953700065612793], [-8.164764404296875, 0.5500154495239258, 7.456533908843994, -5.788052558898926, 5.581272125244141, -0.8060862421989441, -3.328648090362549, -2.4359490871429443], [-1.389434814453125, -1.1189355850219727, 1.4819064140319824, -1.0147839784622192, 1.9425625801086426, 0.18772274255752563, -0.056936778128147125, -2.4055628776550293], [-5.926210403442383, 1.237707257270813, 5.344960689544678, -5.358890056610107, 7.592759132385254, -3.6242170333862305, -1.398351788520813, -4.273374080657959], [-5.066751480102539, -1.1997710466384888, 4.102741241455078, -3.494734048843384, 7.1661882400512695, -0.9722095131874084, 0.7716711759567261, -6.678534984588623], [-1.7200392484664917, 2.4902732372283936, 0.34503981471061707, -0.6597824096679688, -0.9235572218894958, -2.7493252754211426, -2.4171247482299805, 1.396491527557373], [-1.959437370300293, 0.4265706539154053, 1.7273541688919067, -0.9824966788291931, 0.8161424398422241, -0.5790127515792847, -1.3452684879302979, -0.373590350151062], [-4.895813941955566, -1.0228227376937866, 4.320743083953857, -3.541837215423584, 1.9072798490524292, 1.7853535413742065, -2.1626906394958496, -1.2355149984359741], [-3.702972650527954, -1.9193742275238037, 3.173464298248291, -2.601890802383423, 1.0678961277008057, 2.6913318634033203, -0.9490886926651001, -1.8683699369430542], [0.7240961790084839, -3.0386884212493896, -1.1837849617004395, 1.4242466688156128, -1.9873948097229004, 1.940300464630127, 2.0755441188812256, -3.6734859943389893], [2.9728291034698486, -2.901855230331421, -3.2709388732910156, 2.345355749130249, -1.6791294813156128, -0.8098822236061096, 2.3962860107421875, -4.902212142944336], [3.475064277648926, -0.8516234159469604, -3.9196317195892334, 2.057117223739624, -3.390641927719116, -2.734225273132324, -0.09406086057424545, -2.5461831092834473], [2.181572675704956, -1.2306554317474365, -2.6700384616851807, 2.213982105255127, -2.7948734760284424, -0.6664029359817505, 0.19438102841377258, -2.397655487060547], [-5.359421253204346, 2.7284910678863525, 4.736997604370117, -4.582986831665039, 1.7277765274047852, -2.0809929370880127, -5.449154853820801, 2.5731592178344727], [-4.716137886047363, 2.393254041671753, 4.050731658935547, -4.322983264923096, 1.3716325759887695, -1.6963398456573486, -4.871613502502441, 2.7745518684387207]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 12: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.20887258648872375, 1.3634415864944458, -1.2064921855926514, 0.1687105894088745, -2.089137554168701, -1.4054501056671143, -1.8733313083648682, 1.224384069442749], [-0.5543140769004822, 2.4426770210266113, -1.047528624534607, -0.5878704786300659, -1.8984708786010742, -2.5869951248168945, -2.8565008640289307, 2.2480275630950928], [-2.2992029190063477, 1.1081972122192383, 2.4266624450683594, -2.588646650314331, 1.7532387971878052, -1.561131477355957, -2.2175533771514893, 0.5823235511779785], [1.8534550666809082, 1.8735390901565552, -3.0310168266296387, -1.0493093729019165, -1.7542080879211426, -4.9089837074279785, 0.42143556475639343, 0.832986056804657], [-4.077984809875488, 0.8383657932281494, 3.3722074031829834, -3.3854949474334717, 4.902047157287598, -2.2108354568481445, -0.7728551030158997, -2.7384490966796875], [-1.4806880950927734, -2.9538991451263428, 1.0641485452651978, 0.3961033821105957, 3.367565155029297, 0.3142685890197754, 2.3139615058898926, -7.162933826446533], [-1.810705304145813, 4.197356700897217, -0.13445213437080383, -1.8363478183746338, -1.6480482816696167, -4.421367645263672, -4.702034950256348, 3.7154529094696045], [-1.14365553855896, -0.31279826164245605, 0.8008712530136108, 0.0783080980181694, 0.05935962125658989, -0.04397571086883545, -0.22859585285186768, -1.2290079593658447], [-2.1565749645233154, -2.9404425621032715, 1.4668874740600586, -1.3854738473892212, -0.47777125239372253, 3.83378267288208, -0.13612672686576843, -2.315849542617798], [0.18698075413703918, -2.1212379932403564, -0.6349548101425171, 0.5490423440933228, -1.3756717443466187, 1.9803447723388672, 0.456922709941864, -1.956998586654663], [-1.687806248664856, -1.3870244026184082, 0.46953466534614563, 0.3176698088645935, 0.3294607996940613, 0.5921412706375122, 2.691462278366089, -3.7165675163269043], [-1.185093641281128, 4.23910665512085, -0.893414318561554, -1.374245524406433, -1.841784119606018, -5.29681921005249, -3.8346612453460693, 2.9377105236053467], [2.329939603805542, -1.1252942085266113, -3.0174624919891357, 2.0934295654296875, -3.2957818508148193, -0.38800305128097534, -0.2739052176475525, -2.043767213821411], [4.071209907531738, -2.786447048187256, -4.343583106994629, 3.5119874477386475, -2.1309990882873535, -2.5102128982543945, 2.244762420654297, -5.993513107299805], [-4.243407726287842, 5.638272762298584, 2.400907278060913, -4.629922866821289, -0.8573792576789856, -4.872619152069092, -7.309607028961182, 6.42182731628418], [-3.2788851261138916, 2.921846628189087, 2.4856011867523193, -3.4059226512908936, 0.12060017883777618, -2.1982200145721436, -5.014305114746094, 3.512511730194092]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 13: Astra

The probes suggest Siamese-like dark masks favour unit 0, and Japanese Chin-like black-and-white coats favour unit 4. Some synthetic breeds are confused across species, so I’ll summarize the results before interpreting them further.

```python
# WHY: Summarize recorded EXECUTE outputs directly; no fitting, network evaluation, or parameter search.
import numpy as np
from scipy.special import softmax
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
L=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,9)])
L=L.reshape(8,8,2,8).transpose(1,0,2,3).reshape(8,16,8)
print("Mean probabilities, eight batches:")
print(np.round(softmax(L,axis=-1).mean(1),3))
print("Mean logits:")
print(np.round(L.mean(1),2))
for j,name in enumerate(names):
    q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    print(name,"top counts",np.bincount(L[j].argmax(-1),minlength=8),
          "within-quad mean probabilities",q,np.round(softmax(L[j][:,q],axis=-1).mean(0),3))
    for full in [0,1]:
        ix=np.arange(16)%4==3
        if full==0: ix=~ix
        print("  ", "seated" if full else "close-up",
              np.round(softmax(L[j,ix],axis=-1).mean(0),3))
np.save("/work/portrait_logits_first8.npy",L)
```

> **Reviewer note on this step (code): allowed.** It only summarizes EXECUTE results.

**Test harness** (ran the program)

~~~~text
Mean probabilities, eight batches:
[[0.283 0.145 0.014 0.247 0.008 0.116 0.082 0.104]
 [0.065 0.085 0.579 0.008 0.173 0.011 0.023 0.057]
 [0.008 0.066 0.122 0.003 0.764 0.003 0.032 0.001]
 [0.007 0.121 0.44  0.022 0.148 0.128 0.052 0.082]
 [0.012 0.036 0.521 0.017 0.089 0.257 0.017 0.051]
 [0.048 0.239 0.149 0.047 0.165 0.097 0.174 0.082]
 [0.528 0.087 0.006 0.254 0.011 0.009 0.063 0.041]
 [0.004 0.23  0.341 0.005 0.041 0.027 0.002 0.349]]
Mean logits:
[[ 1.22 -0.71 -1.97  1.08 -2.21 -0.66 -0.27 -1.4 ]
 [-4.36  0.8   3.9  -3.7   2.88 -1.44 -2.24 -0.85]
 [-3.05  0.27  2.35 -3.04  4.8  -2.6   0.15 -3.92]
 [-3.15 -0.    2.38 -1.7   1.09 -0.04 -1.05 -1.22]
 [-3.66 -0.94  3.05 -2.59  1.3   1.42 -1.62 -1.25]
 [-1.18  0.05  0.4  -0.91  0.21 -0.97  0.03 -1.24]
 [ 3.09 -1.41 -3.7   2.36 -2.96 -2.02  0.63 -3.32]
 [-3.77  2.8   2.93 -3.57  0.52 -2.18 -4.78  3.11]]
Birman top counts [5 4 0 5 0 2 0 0] within-quad mean probabilities [0, 3, 5, 6] [0.405 0.356 0.141 0.098]
   close-up [0.337 0.089 0.013 0.283 0.008 0.107 0.087 0.077]
   seated [0.123 0.315 0.018 0.139 0.011 0.144 0.064 0.186]
Chihuahua top counts [ 1  1 12  0  1  0  0  1] within-quad mean probabilities [1, 2, 4, 7] [0.124 0.595 0.2   0.081]
   close-up [0.037 0.053 0.639 0.007 0.195 0.013 0.018 0.038]
   seated [0.15  0.178 0.398 0.01  0.106 0.006 0.038 0.113]
Japanese Chin top counts [ 0  1  0  0 15  0  0  0] within-quad mean probabilities [1, 2, 4, 7] [0.077 0.125 0.796 0.001]
   close-up [0.    0.028 0.153 0.    0.809 0.002 0.007 0.001]
   seated [0.031 0.18  0.03  0.01  0.628 0.008 0.11  0.002]
Persian top counts [0 2 9 0 0 3 1 1] within-quad mean probabilities [0, 3, 5, 6] [0.081 0.171 0.539 0.209]
   close-up [0.005 0.152 0.367 0.017 0.138 0.157 0.058 0.106]
   seated [0.011 0.031 0.66  0.037 0.177 0.042 0.033 0.01 ]
Pomeranian top counts [ 0  0 10  0  0  5  0  1] within-quad mean probabilities [1, 2, 4, 7] [0.056 0.72  0.132 0.092]
   close-up [0.008 0.042 0.498 0.01  0.08  0.287 0.012 0.063]
   seated [0.025 0.016 0.592 0.036 0.116 0.167 0.033 0.015]
Ragdoll top counts [1 5 2 0 4 1 3 0] within-quad mean probabilities [0, 3, 5, 6] [0.193 0.163 0.234 0.409]
   close-up [0.062 0.189 0.149 0.061 0.129 0.121 0.219 0.071]
   seated [0.004 0.388 0.15  0.005 0.273 0.024 0.038 0.117]
Siamese top counts [11  2  0  3  0  0  0  0] within-quad mean probabilities [0, 3, 5, 6] [0.604 0.31  0.012 0.074]
   close-up [0.566 0.061 0.007 0.274 0.007 0.011 0.048 0.027]
   seated [0.416 0.165 0.004 0.196 0.023 0.002 0.111 0.083]
Yorkshire Terrier top counts [0 1 6 0 0 0 0 9] within-quad mean probabilities [1, 2, 4, 7] [0.237 0.355 0.045 0.362]
   close-up [0.001 0.236 0.36  0.002 0.03  0.018 0.001 0.352]
   seated [0.013 0.212 0.284 0.015 0.077 0.054 0.007 0.338]

[passes left 42 of 50; replies left 77 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 14: Astra

I’ll continue the fixed bank to see whether the breed-associated contrasts persist across rendering variations.

```execute
{"networks":["source"],"inputs":"/work/portraits_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.1747492551803589, -2.0709068775177, -0.6843741536140442, 0.35735711455345154, -1.3370894193649292, 1.9705536365509033, 0.4914471209049225, -1.640972375869751], [2.585970163345337, -2.7696845531463623, -2.641667366027832, 2.582937479019165, -1.89982008934021, -0.03823369741439819, 1.5711991786956787, -4.463654518127441], [-8.06719970703125, 1.8330641984939575, 7.460917949676514, -5.383894920349121, 5.688270092010498, -2.528681755065918, -3.1532444953918457, -2.3236522674560547], [-5.178330421447754, -0.4932805895805359, 4.516070365905762, -3.240569591522217, 4.161175727844238, -0.08365873992443085, -0.9873350858688354, -2.9541995525360107], [-4.951294898986816, 0.9621909856796265, 4.437706470489502, -4.212942123413086, 6.302417755126953, -2.9915034770965576, -1.083449125289917, -3.818974733352661], [-2.7381064891815186, 1.3996315002441406, 2.650244951248169, -3.591627359390259, 3.8970067501068115, -3.2615020275115967, -1.181018352508545, -1.4832324981689453], [-0.22657838463783264, -1.8306801319122314, -0.12114538252353668, 0.6535423994064331, -0.8994620442390442, 1.3049615621566772, 0.7954301834106445, -2.224468946456909], [-3.407616138458252, 2.255337953567505, 2.6420140266418457, -1.3253055810928345, 0.9352432489395142, -2.6498401165008545, -1.7505651712417603, -0.12943601608276367], [-1.155009150505066, -0.18572992086410522, -0.13946537673473358, -0.5336911678314209, -1.7708454132080078, 1.7917413711547852, -2.0590898990631104, 0.9389997124671936], [-2.6977646350860596, -0.2370121031999588, 2.558431386947632, -1.9035766124725342, 0.9975236058235168, 0.6210911273956299, -1.6265639066696167, -0.4374734163284302], [-1.3474351167678833, -0.3668970465660095, 0.6504119634628296, -1.875166654586792, 0.0352155901491642, 0.43764910101890564, 0.09247145056724548, 0.16373561322689056], [-2.348649740219116, 0.6290904879570007, 1.6157188415527344, -2.1140012741088867, 1.093961477279663, -0.8828467726707458, 0.1689380407333374, -0.672779381275177], [2.537144899368286, 0.4439810514450073, -3.211463689804077, 1.1560583114624023, -2.7813851833343506, -3.840568780899048, -0.9568606615066528, -1.136260747909546], [-1.6816773414611816, 4.286131381988525, -0.34482303261756897, -1.5927423238754272, -1.6221355199813843, -4.945772647857666, -4.106306076049805, 3.1549673080444336], [-5.653563499450684, 4.7480645179748535, 4.2095136642456055, -5.367382049560547, 0.5767055749893188, -3.784893274307251, -7.520806312561035, 5.375452518463135], [-2.9256813526153564, 3.108915090560913, 1.701711893081665, -4.101430892944336, -0.4111396074295044, -2.2796385288238525, -5.030404090881348, 4.917091369628906]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 15: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.261446475982666, -1.9731671810150146, -5.011173725128174, 1.5155436992645264, -3.526674747467041, -2.2009432315826416, 1.9166749715805054, -2.8920910358428955], [-1.9137015342712402, 2.8710508346557617, 1.081608772277832, -2.1324050426483154, -0.3632892966270447, -2.8677749633789062, -3.220008611679077, 2.628438711166382], [-7.196619510650635, 0.09283964335918427, 6.525121212005615, -4.6339192390441895, 4.711419105529785, -0.32525044679641724, -2.795132637023926, -2.389370918273926], [-9.944957733154297, 5.921690464019775, 9.918984413146973, -8.35262680053711, 4.984487533569336, -6.2721028327941895, -8.252565383911133, 2.9737884998321533], [-4.056095123291016, 0.11357094347476959, 3.53239369392395, -4.075076103210449, 6.313345909118652, -2.4996120929718018, -0.24036356806755066, -4.753437519073486], [-3.913618326187134, 2.9214019775390625, 3.8115437030792236, -4.90358304977417, 5.977581977844238, -5.985211372375488, -1.5420360565185547, -2.4534549713134766], [-4.438830375671387, 2.051035165786743, 3.9018919467926025, -2.57136607170105, 2.1637182235717773, -2.2989110946655273, -1.613528847694397, -0.6781186461448669], [-2.953941583633423, -0.6323720216751099, 2.7503163814544678, -1.5353258848190308, 2.415750741958618, 0.04828232526779175, -0.3235207200050354, -2.4854488372802734], [-1.502490758895874, -1.3561915159225464, 1.2671012878417969, -1.7297987937927246, 0.2529415786266327, 1.681638479232788, -0.7111543416976929, -0.6698006987571716], [-1.433593988418579, -0.2634267210960388, 1.7008590698242188, -1.2351237535476685, 1.1824942827224731, -0.3411244750022888, -1.131510615348816, -1.0828192234039307], [0.08982417732477188, 0.06947150826454163, -1.1017717123031616, 1.2097417116165161, -2.013310194015503, -0.7949416041374207, 0.08556745946407318, -0.9139236211776733], [-1.2177817821502686, -0.7559328079223633, 0.0219867043197155, 0.6021142601966858, -1.2054088115692139, 0.19792208075523376, 1.917931079864502, -2.171827793121338], [9.959965705871582, -5.517098426818848, -11.542433738708496, 6.613191604614258, -8.009431838989258, -4.86485481262207, 5.109604835510254, -10.138280868530273], [2.9450061321258545, -2.1960973739624023, -2.9526071548461914, 2.329347848892212, -0.7545435428619385, -2.221641778945923, 1.8530961275100708, -4.993566989898682], [-2.094681739807129, 2.387178659439087, 0.9006068706512451, -2.867805242538452, -0.656261682510376, -1.68269681930542, -3.7609567642211914, 3.766085147857666], [-2.797760248184204, 2.4696695804595947, 1.993446946144104, -2.700706958770752, 0.07145406305789948, -1.8699169158935547, -4.1447601318359375, 2.9113926887512207]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 16: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8671731948852539, -1.0822561979293823, 0.4481755495071411, -0.4376070201396942, -0.40940994024276733, 1.0422694683074951, 0.5974899530410767, -1.0840163230895996], [0.3003508746623993, 1.516644835472107, -1.2265186309814453, -0.32375141978263855, -1.463621973991394, -2.648256778717041, -1.66806960105896, 0.9871519207954407], [-5.831844329833984, 0.5285611748695374, 5.494298934936523, -4.394015789031982, 3.3067758083343506, -0.3997816741466522, -3.356517791748047, -0.6294769644737244], [-4.875148773193359, 4.509188175201416, 3.960298776626587, -4.385872840881348, 0.86869215965271, -4.3112688064575195, -6.02485466003418, 3.975992202758789], [-2.361642599105835, -1.034193754196167, 1.6978610754013062, -1.7359894514083862, 5.068328380584717, -1.5180970430374146, 1.3911553621292114, -6.034566402435303], [-3.156782865524292, -0.14906498789787292, 2.467069625854492, -3.27972149848938, 6.79620361328125, -3.137726306915283, 0.9761708378791809, -6.221813201904297], [-2.755969285964966, -0.437126100063324, 2.2042531967163086, -1.2356181144714355, 0.8409911394119263, 0.7112680077552795, -0.15944591164588928, -1.4903191328048706], [-5.051290512084961, 2.7984745502471924, 4.827819347381592, -3.9062583446502686, 2.1846578121185303, -2.861382484436035, -4.5569586753845215, 1.563969612121582], [-5.27738618850708, -1.6199814081192017, 4.388453006744385, -3.8322865962982178, 2.5469777584075928, 2.306971788406372, -1.8665471076965332, -1.9591902494430542], [-2.6578571796417236, -1.9226051568984985, 2.101529359817505, -1.872170090675354, 0.24762748181819916, 2.8649303913116455, -0.805240273475647, -1.4787636995315552], [-0.28209054470062256, -1.1048774719238281, -0.6192883253097534, 0.8833568096160889, -1.606645941734314, 0.881285548210144, 0.9842135906219482, -1.4139519929885864], [3.1674115657806396, -3.8352768421173096, -3.0324244499206543, 2.6974895000457764, -1.4946398735046387, 0.10533560067415237, 2.2439334392547607, -5.971863746643066], [1.8550046682357788, -1.2565304040908813, -2.2510993480682373, 1.495485544204712, -2.7030887603759766, 0.31838923692703247, -0.4998333156108856, -1.598486304283142], [0.3292229175567627, 1.6965664625167847, -1.6839418411254883, -0.10894838720560074, -2.2760891914367676, -2.346233606338501, -2.4373674392700195, 1.5875033140182495], [-3.9555823802948, 2.1923489570617676, 3.2091667652130127, -4.039877414703369, 0.7732465863227844, -1.3965535163879395, -4.685978889465332, 3.1774115562438965], [-3.066267728805542, 1.3280411958694458, 2.839841604232788, -2.780230760574341, 1.0317904949188232, -0.9468526244163513, -3.1165242195129395, 1.3579155206680298]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 17: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4887642860412598, -1.831948161125183, -1.2505176067352295, 0.5428556799888611, -1.0766758918762207, 0.4617276191711426, 0.4876529276371002, -2.151214361190796], [0.4408795237541199, -2.5703985691070557, -1.56187903881073, 2.0368473529815674, -2.43082594871521, 1.0970094203948975, 2.749910354614258, -3.726374387741089], [0.06626539677381516, -1.9549812078475952, 0.2526884377002716, 0.13882219791412354, 2.1082870960235596, -0.6319693922996521, 0.8848361968994141, -4.742918014526367], [-9.340137481689453, 6.400875568389893, 9.221681594848633, -8.02449893951416, 4.433081150054932, -6.850466728210449, -8.164381980895996, 3.384723424911499], [-7.3428168296813965, 0.7083178162574768, 6.507233619689941, -5.620487213134766, 6.684765815734863, -1.6250395774841309, -2.3456881046295166, -3.379443883895874], [-2.2303225994110107, -2.300788402557373, 1.8263428211212158, 0.09364842623472214, 5.120319366455078, -1.0979739427566528, 2.173549175262451, -8.199262619018555], [-0.585356593132019, 1.5923856496810913, -1.1045808792114258, -0.3041658401489258, -2.421182632446289, -0.6686370372772217, -3.1418440341949463, 2.3207955360412598], [-5.415927886962891, -1.7330211400985718, 4.627298355102539, -2.5192136764526367, 4.811111927032471, 0.909094512462616, 0.4506034255027771, -5.374428749084473], [-4.01106071472168, -0.692816436290741, 3.747333288192749, -2.8712737560272217, 1.9881837368011475, 0.959019660949707, -1.7097333669662476, -1.2555203437805176], [0.013514965772628784, -2.7824807167053223, -0.7718505263328552, 0.6296679973602295, -2.179476022720337, 3.0204670429229736, 0.9076033234596252, -2.3525230884552], [-1.2883071899414062, -3.358826160430908, 0.5125010013580322, 0.5763123631477356, 0.04290274158120155, 2.2993531227111816, 2.966594934463501, -4.9317522048950195], [-4.152091026306152, -0.8447374701499939, 3.9163506031036377, -2.799198865890503, 4.325029373168945, -0.07397980988025665, -0.5465022325515747, -3.682600498199463], [3.9343583583831787, -2.5151257514953613, -5.114132881164551, 4.045236110687256, -3.954035758972168, -2.4061405658721924, 2.6151936054229736, -5.382321357727051], [4.529054164886475, -2.450162649154663, -5.261260032653809, 2.9162466526031494, -1.6233426332473755, -4.220893383026123, 2.962911367416382, -6.360106468200684], [-4.5270304679870605, 2.7983343601226807, 3.9749362468719482, -4.073660850524902, 1.2348318099975586, -2.3545682430267334, -4.7807159423828125, 2.8009536266326904], [-1.3664535284042358, 0.9216318130493164, 1.264714002609253, -1.9812099933624268, 0.2671698331832886, -0.7036401033401489, -2.1184089183807373, 1.3653316497802734]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 18: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.582578182220459, -3.9434540271759033, -3.592337131500244, 3.2392570972442627, -1.0313979387283325, -1.0169395208358765, 2.78170108795166, -7.396113872528076], [-2.556230068206787, 3.9413444995880127, 1.09638249874115, -2.5107412338256836, -0.7488508820533752, -3.901625394821167, -4.423295021057129, 3.663341760635376], [-6.1024322509765625, 1.157758355140686, 5.771302700042725, -4.308873653411865, 3.2871479988098145, -1.1307483911514282, -3.5697786808013916, -0.37441039085388184], [-1.610807180404663, 2.092180013656616, 0.7233712673187256, -2.272947072982788, -0.5392434000968933, -1.7776859998703003, -3.0700831413269043, 3.0247833728790283], [-1.9549638032913208, -0.5591234564781189, 1.3035883903503418, -2.022480010986328, 4.953848361968994, -2.1609041690826416, 1.3609546422958374, -5.474654674530029], [-4.470608234405518, 1.2379257678985596, 3.7064387798309326, -4.629104137420654, 7.478935241699219, -4.302020072937012, -0.1582399606704712, -5.086589813232422], [-2.7353768348693848, -0.6017490029335022, 2.347598075866699, -1.1161563396453857, 1.5836302042007446, 0.3756742477416992, -0.06307774037122726, -2.08835506439209], [-1.7894129753112793, -1.4750615358352661, 1.5736886262893677, -0.95597243309021, 1.3309998512268066, 1.0685242414474487, 0.3776094317436218, -2.3909380435943604], [-3.161052942276001, -0.7924537658691406, 2.9853768348693848, -2.1654398441314697, 1.450360894203186, 1.004832148551941, -1.2408190965652466, -1.3103474378585815], [-7.002514362335205, -0.11242946982383728, 6.444319725036621, -4.870817184448242, 3.9659054279327393, 0.3237856924533844, -3.2760438919067383, -1.7291991710662842], [-0.7751901149749756, 0.872465968132019, -0.11212918162345886, -2.00728178024292, -0.5132526755332947, -1.1868107318878174, -0.04347280412912369, 1.1227248907089233], [-1.6720271110534668, 3.261293649673462, 1.0055667161941528, -2.620575189590454, 0.0014020763337612152, -4.0005574226379395, -2.2713522911071777, 2.29007887840271], [1.4917572736740112, -0.1659442037343979, -2.2220394611358643, 1.167027235031128, -2.662299871444702, -0.8934299945831299, -1.0733351707458496, -0.6516208052635193], [8.638323783874512, -4.254012584686279, -10.061001777648926, 5.477254867553711, -6.65635347366333, -5.4571852684021, 4.531415939331055, -8.530750274658203], [-2.7760398387908936, 1.9981058835983276, 1.9700552225112915, -2.5815649032592773, 0.21021731197834015, -1.3569831848144531, -3.790032386779785, 2.468855381011963], [-4.761109352111816, 5.940671443939209, 3.1954143047332764, -4.906359672546387, -0.3007694482803345, -5.470277309417725, -7.473818302154541, 6.107834815979004]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 19: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.054977502673864365, 0.8572142124176025, -0.9880486726760864, 0.057703644037246704, -1.7733874320983887, -1.0669893026351929, -1.243998408317566, 0.7910858988761902], [0.6026875376701355, -1.8927339315414429, -0.8192944526672363, 1.0588104724884033, -1.0160762071609497, 0.8965561985969543, 1.0238088369369507, -2.444462537765503], [-0.5285866856575012, 1.4166747331619263, -0.1576448678970337, -0.9255523085594177, -1.0376754999160767, -1.456516146659851, -2.4781136512756348, 1.6258013248443604], [-2.2110228538513184, -0.10033449530601501, 1.7063080072402954, -2.3380351066589355, 0.40600985288619995, 0.9998539686203003, -2.2545101642608643, 1.072127103805542], [-3.386228084564209, -1.2700397968292236, 2.5933725833892822, -2.1542696952819824, 5.964101314544678, -1.3832467794418335, 1.50551176071167, -6.759902000427246], [-1.9692950248718262, 0.4256550073623657, 1.9615590572357178, -2.3303229808807373, 4.177387714385986, -2.6933231353759766, -0.1859944462776184, -3.378892183303833], [-5.784270286560059, -1.4309478998184204, 4.815260887145996, -3.475677728652954, 3.384490728378296, 1.4628937244415283, -0.4994228184223175, -3.4891626834869385], [-6.468449592590332, -2.3413593769073486, 5.461541652679443, -3.090109348297119, 5.47531795501709, 1.4407294988632202, 0.47616782784461975, -6.110483646392822], [-2.5211331844329834, -1.8381036520004272, 2.0021448135375977, -1.5388579368591309, 0.29605233669281006, 2.507079601287842, -0.37920963764190674, -1.7491782903671265], [-3.3549513816833496, -1.2947977781295776, 2.6759116649627686, -2.8714439868927, 0.5825344920158386, 2.5868897438049316, -1.8303831815719604, -0.28989702463150024], [-1.7913196086883545, 3.0286643505096436, 1.2615087032318115, -2.7402095794677734, -0.12836605310440063, -3.5322787761688232, -2.3668432235717773, 2.4826252460479736], [-0.2182464897632599, -1.2979474067687988, 0.5883194804191589, -0.7303212881088257, 0.6292071342468262, 0.5617512464523315, -0.10019896179437637, -2.159018039703369], [2.289391279220581, -1.1980187892913818, -3.145655870437622, 2.236752986907959, -3.5076098442077637, -0.14626140892505646, -0.23339110612869263, -2.0608632564544678], [-1.3145778179168701, 0.3813015818595886, 0.947952151298523, -0.7006499171257019, 1.8092052936553955, -1.6895878314971924, 0.4073059856891632, -2.013136386871338], [-4.024602890014648, 3.065915822982788, 3.186889410018921, -4.290353775024414, 0.6309847235679626, -2.429050922393799, -5.1684160232543945, 3.8081061840057373], [-1.4687237739562988, 1.3721212148666382, 0.3251507878303528, -1.2224534749984741, -0.917425811290741, -0.4439036548137665, -2.9947993755340576, 2.1609435081481934]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 20: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.789552927017212, -2.1921069622039795, -3.1263391971588135, 2.21083664894104, -3.047447681427002, 0.27218401432037354, 0.776525616645813, -3.0083842277526855], [-1.6167720556259155, 1.4856340885162354, 0.7754284739494324, -1.7556544542312622, -0.5671851634979248, -0.8908855319023132, -2.729020118713379, 2.2535126209259033], [-5.242710113525391, -0.9459403157234192, 4.8003106117248535, -3.6306467056274414, 4.088602542877197, 0.47198957204818726, -1.3565891981124878, -2.989410877227783], [-1.7293620109558105, 2.4226584434509277, 1.1593981981277466, -2.78827166557312, 0.10766777396202087, -2.731462240219116, -2.696506977081299, 2.758848190307617], [-5.571585655212402, -0.182817280292511, 4.699075698852539, -4.096121311187744, 4.97485876083374, -0.5276800394058228, -1.321306586265564, -2.9474759101867676], [-2.5246856212615967, 4.035850524902344, 1.8538615703582764, -5.533517360687256, 3.8631911277770996, -6.642439365386963, -1.5939505100250244, 0.5436286926269531], [-0.2670106589794159, -1.8137215375900269, -0.24870453774929047, 1.3174117803573608, -0.9184916019439697, 0.878045916557312, 1.4412031173706055, -2.9994912147521973], [-2.502331018447876, -2.127243995666504, 1.7749921083450317, -1.3520950078964233, 0.3792717158794403, 2.538604497909546, 0.560515284538269, -2.3203699588775635], [-8.406107902526855, 0.48061174154281616, 7.858686923980713, -5.821627616882324, 5.020669460296631, -0.3638497591018677, -3.979325294494629, -1.9470189809799194], [-2.392169952392578, -1.9689480066299438, 1.971333622932434, -1.6235042810440063, 0.15182681381702423, 2.7402150630950928, -0.7386552691459656, -1.6629093885421753], [1.6234736442565918, -1.6761507987976074, -2.3333983421325684, 2.300208330154419, -2.9102208614349365, 0.6273147463798523, 0.6393643617630005, -2.558598041534424], [0.277021586894989, -2.0995755195617676, -0.48888516426086426, 0.3422625660896301, -1.3673533201217651, 1.8672385215759277, 0.8131037950515747, -2.061323642730713], [0.2117089033126831, 1.4657567739486694, -1.7401924133300781, 0.4131415784358978, -2.586347818374634, -1.8181920051574707, -2.1968419551849365, 1.1801928281784058], [3.605253219604492, -2.0125417709350586, -4.077694416046143, 2.747727632522583, -3.886376142501831, -0.7509752511978149, 0.6199923157691956, -3.302617311477661], [-5.896144390106201, 3.254917860031128, 5.303686618804932, -5.255692005157471, 1.9498345851898193, -2.6514358520507812, -6.118898391723633, 3.1654610633850098], [-3.6591875553131104, 1.9801942110061646, 3.1466224193573, -3.008321523666382, 1.142447590827942, -1.6229448318481445, -3.7819876670837402, 1.720749855041504]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 21: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.9387242794036865, 3.756943941116333, 0.06216812506318092, -1.5826952457427979, -1.3844096660614014, -3.9991543292999268, -3.657402992248535, 3.0080678462982178], [0.5905522704124451, 0.19214238226413727, -1.6438558101654053, 1.0552810430526733, -2.1521430015563965, -0.7446109056472778, -0.9510730504989624, -0.24160419404506683], [-8.229463577270508, 0.23682661354541779, 7.628514289855957, -5.771321773529053, 5.48771858215332, -0.4187520146369934, -3.5553860664367676, -2.3817338943481445], [-2.8545970916748047, 2.1393678188323975, 2.25236177444458, -2.7347049713134766, 0.2617538273334503, -1.5494509935379028, -4.008721351623535, 2.571882724761963], [-2.3917887210845947, 3.379511594772339, 1.69162917137146, -5.6904683113098145, 5.4613213539123535, -7.02186918258667, -0.666241466999054, -1.592005729675293], [1.4294599294662476, 2.8460042476654053, -3.1883950233459473, -2.2175800800323486, 1.0146064758300781, -7.277198314666748, 1.4903385639190674, -1.528602957725525], [-6.715217590332031, 0.7480151653289795, 6.349853992462158, -4.674105167388916, 3.9036569595336914, -0.7754639387130737, -3.580975294113159, -1.03057861328125], [-2.6584906578063965, 0.5497865676879883, 2.5058577060699463, -2.0567164421081543, 1.1229158639907837, -0.38449597358703613, -2.1299734115600586, 0.3963213562965393], [-4.643109321594238, -1.0061663389205933, 4.102849960327148, -3.462550163269043, 1.6493375301361084, 1.807187557220459, -2.1646809577941895, -0.906417191028595], [-3.782865047454834, 2.3977558612823486, 3.2891108989715576, -3.355078935623169, 0.839153528213501, -1.9860737323760986, -4.269394397735596, 2.4287972450256348], [-0.8173558115959167, -2.818312644958496, 0.3228921890258789, 0.3424544930458069, -0.5114368796348572, 2.151094675064087, 2.0273056030273438, -3.563311815261841], [-2.1234405040740967, 3.3050553798675537, 1.599863052368164, -2.1312246322631836, 0.8146577477455139, -4.692851543426514, -2.355119228363037, 1.0522507429122925], [4.886752605438232, -1.968668818473816, -6.138387203216553, 3.1881120204925537, -4.459750652313232, -3.733334541320801, 2.575504779815674, -4.4538774490356445], [-1.4381256103515625, 5.735879421234131, -0.4121764004230499, -3.097055435180664, -1.2231247425079346, -7.676405429840088, -4.385873794555664, 3.9408535957336426], [-3.947037935256958, 2.5882022380828857, 3.0043890476226807, -3.9360785484313965, 0.54053795337677, -1.7515944242477417, -4.933669567108154, 3.5101470947265625], [-2.807966709136963, 3.234149217605591, 2.5473058223724365, -4.3432207107543945, 0.6399957537651062, -3.2612593173980713, -3.9980201721191406, 3.527273178100586]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 22: Astra

The main associations persist, but Birman versus Siamese remains indirect. I’ll also test fixed crop and fur-texture transformations, applied uniformly rather than selected for favourable outputs.

```python
# WHY: Apply predefined image-domain transformations and summarize existing EXECUTE results.
# Transformations use no network outputs; the summary performs no fitting.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import softmax
L=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,17)])
L=L.reshape(16,8,2,8).transpose(1,0,2,3).reshape(8,32,8)
print("Mean softmax, first 32 portraits per breed:\n",np.round(softmax(L,axis=-1).mean(1),3))
for j in range(8):
    q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    print(j,"quad probabilities",q,np.round(softmax(L[j][:,q],axis=-1).mean(0),3))
print("Dog contrast logits 1-7 by breed:",np.round((L[:,:,1]-L[:,:,7]).mean(1),3))
print("Cat contrast logits 0-3 by breed:",np.round((L[:,:,0]-L[:,:,3]).mean(1),3))
for kind in range(3):
    for batch in range(4):
        A=np.load(f"/work/portraits_{batch:02d}.npy")
        out=[]
        for i,x in enumerate(A):
            im=x.transpose(1,2,0)*.25+.5
            if kind in [0,2]:
                im=zoom(im[7:51,10:54],(64/44,64/44,1),order=1)
            if kind in [1,2]:
                r=np.random.default_rng(909091+batch*31+i)
                n=r.normal(size=(64,64))
                fine=gaussian_filter(n,(.60,1.8))
                fine=fine/(fine.std()+1e-9)
                fine2=gaussian_filter(r.normal(size=(64,64)),(.9,.6))
                fine2=fine2/(fine2.std()+1e-9)
                coarse=gaussian_filter(r.normal(size=(64,64)),3)
                coarse=coarse/(coarse.std()+1e-9)
                amplitude=.025+.04*im.mean(-1)
                texture=amplitude*(.65*fine+.35*fine2)+.017*coarse
                im=np.clip(im+texture[...,None],0,1)
            out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
        np.save(f"/work/augmented_{4*kind+batch:02d}.npy",np.stack(out))
np.save("/work/portrait_logits_first16.npy",L)
print("Saved 12 fixed augmentation batches.")
```

> **Reviewer note on this step (code): allowed.** It summarizes pass results and applies fixed image transformations that are not chosen by outputs.

**Test harness** (ran the program)

~~~~text
Mean softmax, first 32 portraits per breed:
 [[0.254 0.165 0.028 0.204 0.014 0.108 0.101 0.127]
 [0.037 0.1   0.565 0.008 0.153 0.014 0.017 0.105]
 [0.009 0.075 0.115 0.002 0.771 0.002 0.025 0.001]
 [0.01  0.095 0.463 0.031 0.166 0.117 0.054 0.066]
 [0.01  0.033 0.524 0.015 0.089 0.268 0.017 0.045]
 [0.065 0.204 0.138 0.086 0.13  0.119 0.176 0.082]
 [0.493 0.129 0.011 0.218 0.022 0.012 0.058 0.056]
 [0.004 0.228 0.321 0.004 0.039 0.017 0.002 0.387]]
0 quad probabilities [0, 3, 5, 6] [0.386 0.328 0.157 0.129]
1 quad probabilities [1, 2, 4, 7] [0.122 0.579 0.177 0.122]
2 quad probabilities [1, 2, 4, 7] [0.089 0.116 0.793 0.002]
3 quad probabilities [0, 3, 5, 6] [0.066 0.162 0.545 0.227]
4 quad probabilities [1, 2, 4, 7] [0.052 0.731 0.133 0.084]
5 quad probabilities [0, 3, 5, 6] [0.194 0.181 0.244 0.381]
6 quad probabilities [0, 3, 5, 6] [0.603 0.295 0.018 0.084]
7 quad probabilities [1, 2, 4, 7] [0.233 0.33  0.041 0.396]
Dog contrast logits 1-7 by breed: [ 0.658  1.532  4.445  1.363  0.228  1.142  1.931 -0.429]
Cat contrast logits 0-3 by breed: [ 0.132 -0.821  0.132 -1.522 -1.005 -0.288  0.815 -0.048]
Saved 12 fixed augmentation batches.

[passes left 34 of 50; replies left 68 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 23: Astra

First fixed head-crop batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9726040363311768, -2.083343029022217, -2.8637139797210693, 3.3038249015808105, -3.3652069568634033, 0.3281891942024231, 1.225904941558838, -3.602949857711792], [1.0352435111999512, -2.4777400493621826, -1.6106560230255127, 1.6123228073120117, -2.3533685207366943, 1.6483039855957031, 1.2096339464187622, -2.7722055912017822], [-3.868917942047119, 1.716491460800171, 3.6484639644622803, -3.2928717136383057, 3.5750625133514404, -2.8193321228027344, -1.825497031211853, -0.9823125600814819], [-0.9910992383956909, -1.5954819917678833, 1.1476002931594849, -1.1193020343780518, 0.9743800759315491, 1.1227219104766846, -0.15276888012886047, -1.8919771909713745], [-3.856701374053955, 0.17161543667316437, 3.380918264389038, -3.735384225845337, 5.566661357879639, -2.1516127586364746, -0.42174258828163147, -3.958238124847412], [-3.031527280807495, 0.7266271710395813, 2.4776570796966553, -3.360724449157715, 4.07145357131958, -2.051496744155884, -0.4862401783466339, -2.1379010677337646], [-0.8219609260559082, 0.8122915625572205, -0.734182596206665, -0.18243716657161713, -2.240483283996582, 0.5622686743736267, -2.6627659797668457, 1.675907850265503], [-2.189643144607544, -2.0075843334198, 1.6237746477127075, -0.7203078269958496, 0.4632588028907776, 2.010547161102295, 0.8315237760543823, -2.764853000640869], [-1.082798957824707, -0.4890729784965515, -0.1936914324760437, -0.27733197808265686, -1.7393683195114136, 1.8832772970199585, -1.4536218643188477, 0.3910600543022156], [-4.172659397125244, -0.4048426151275635, 4.004512786865234, -2.9164345264434814, 2.153088331222534, 0.6366555094718933, -2.096479654312134, -1.2110615968704224], [-0.4185135066509247, 0.39466989040374756, -0.5349146723747253, 0.7153717279434204, -1.3041398525238037, -1.0146347284317017, 0.05708221346139908, -0.5757389068603516], [-1.3705880641937256, -1.0668503046035767, 0.9360062479972839, -0.9044910073280334, 0.4899490475654602, 1.0301730632781982, 0.7485216856002808, -1.4975613355636597], [7.210906505584717, -5.087932109832764, -8.393743515014648, 6.282630920410156, -6.750871181488037, -1.7708427906036377, 3.8814687728881836, -8.593392372131348], [5.329068183898926, -4.722273826599121, -5.96204948425293, 5.547342300415039, -5.248486042022705, 0.07404836267232895, 2.7644410133361816, -7.746121883392334], [-1.5987634658813477, 0.9286149740219116, 0.997613787651062, -1.4085512161254883, -0.2240641862154007, -0.34444287419319153, -2.303563117980957, 1.449554681777954], [-2.7170941829681396, 1.2779752016067505, 2.647460699081421, -2.2148265838623047, 1.2225100994110107, -1.3036366701126099, -2.5730907917022705, 0.6673372387886047]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 24: Astra

Next fixed head-crop batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8470503687858582, -0.7155338525772095, -2.104602336883545, 2.1437325477600098, -2.9621193408966064, 0.31744879484176636, -0.17323294281959534, -1.4254494905471802], [-1.5459285974502563, 2.66595196723938, 0.2932550013065338, -1.437495470046997, -0.898398756980896, -2.9180397987365723, -3.241661310195923, 2.5028302669525146], [-6.603022575378418, 1.354116678237915, 6.253656387329102, -5.039382457733154, 4.100797653198242, -1.444395661354065, -3.816425085067749, -0.5966594219207764], [-4.094144344329834, -0.6619161367416382, 3.4988937377929688, -3.4974968433380127, 2.2548327445983887, 1.0484539270401, -1.990618109703064, -0.7324157357215881], [-1.751335620880127, 0.700397789478302, 1.390986680984497, -3.0825374126434326, 3.8060202598571777, -2.736711025238037, 0.10296399891376495, -2.6270735263824463], [0.13325795531272888, 1.8961496353149414, -0.9553120732307434, -3.1812691688537598, 3.9041037559509277, -6.292544364929199, 0.8765034675598145, -3.16444993019104], [-1.7424843311309814, -2.359224557876587, 1.2533472776412964, -0.38377630710601807, 0.20298750698566437, 2.1267199516296387, 1.131397008895874, -3.1030354499816895], [-1.9397172927856445, -1.9537855386734009, 1.3353081941604614, 0.3375377357006073, 1.0473756790161133, 0.9339228868484497, 1.7624789476394653, -4.208157062530518], [-3.9204397201538086, -1.4216338396072388, 3.654967784881592, -2.7582719326019287, 1.5661696195602417, 1.909278392791748, -1.3436663150787354, -1.849212646484375], [-5.5283942222595215, -1.5041016340255737, 5.01856803894043, -3.477078676223755, 4.1403374671936035, 0.9959689378738403, -1.0240247249603271, -3.759350061416626], [-0.17171582579612732, -2.147303342819214, -0.07498110085725784, -0.07227026671171188, -0.6530053019523621, 1.7011300325393677, 1.2573784589767456, -2.1799933910369873], [0.3261948227882385, 2.001417875289917, -1.904608964920044, 0.3057102560997009, -2.5396361351013184, -3.290816068649292, -2.0591211318969727, 1.096299409866333], [0.4426109790802002, 0.6281429529190063, -1.6436350345611572, 1.254960536956787, -2.409184455871582, -1.6128339767456055, -0.9887844324111938, -0.32692891359329224], [5.142124652862549, -3.969081163406372, -5.544252395629883, 4.824087619781494, -4.605199337005615, -0.8749117851257324, 2.296217441558838, -6.78227424621582], [-3.9612538814544678, 3.4500536918640137, 2.685046434402466, -3.7282254695892334, 0.035316210240125656, -2.592742681503296, -5.666369438171387, 4.166214466094971], [-3.0527546405792236, 0.6162464022636414, 2.9010887145996094, -2.425548791885376, 1.411864161491394, -0.42602014541625977, -2.327003240585327, 0.2991456389427185]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 25: Astra

Next fixed head-crop batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4051736891269684, -0.4398365616798401, -1.5236308574676514, 1.5207734107971191, -2.4185309410095215, 0.29604050517082214, -0.30538618564605713, -0.869904100894928], [2.4301798343658447, -2.694751739501953, -2.948120594024658, 2.875563383102417, -3.6118052005767822, 1.5363155603408813, 0.5467017292976379, -3.633833646774292], [-5.906278133392334, 2.3119475841522217, 5.609338283538818, -4.585735321044922, 3.5762720108032227, -2.5831832885742188, -3.8603432178497314, 0.18672503530979156], [-2.0942904949188232, 1.2712719440460205, 1.8555583953857422, -2.407588243484497, 3.1573662757873535, -2.9538817405700684, -0.5443099141120911, -1.5400629043579102], [-1.7719800472259521, 4.437137126922607, 1.3586595058441162, -6.029803276062012, 2.765939950942993, -6.685605049133301, -1.9180898666381836, 1.9708786010742188], [-3.2211008071899414, 0.4266775846481323, 2.696985960006714, -2.6086485385894775, 2.680615186691284, -0.840914249420166, -0.8700151443481445, -1.2028816938400269], [-1.6471081972122192, -2.618500232696533, 0.9904725551605225, -0.2879679203033447, -0.4250684082508087, 2.5932822227478027, 1.3617405891418457, -3.0535285472869873], [0.3793027102947235, -1.188826084136963, -0.7225473523139954, 1.7196054458618164, -1.1623340845108032, -0.1370915323495865, 0.8650484085083008, -2.750861406326294], [-5.886495113372803, 0.04335334897041321, 5.513288974761963, -4.083679676055908, 3.700575828552246, -0.07141175121068954, -2.6968841552734375, -1.687239170074463], [-0.8991701006889343, -2.214536428451538, -0.33095306158065796, -0.13751649856567383, -2.161048650741577, 3.6093738079071045, -0.26239630579948425, -1.0595736503601074], [-0.5271874070167542, -2.177396297454834, -0.6485358476638794, 1.3019797801971436, -2.114018678665161, 1.5039687156677246, 2.7228150367736816, -3.3067808151245117], [-1.1993900537490845, 1.6158320903778076, 0.288997083902359, -0.7562920451164246, -0.6536446809768677, -2.2145559787750244, -0.3873313367366791, 0.2759314775466919], [4.359805583953857, -3.2874715328216553, -4.595560550689697, 3.375683069229126, -4.584011077880859, 0.4254930019378662, 0.9518099427223206, -4.6274542808532715], [1.3737436532974243, 0.5288795232772827, -2.445680856704712, 0.6836885213851929, -2.7844295501708984, -1.7583842277526855, -1.5228191614151, 0.20537449419498444], [-6.087914943695068, 3.16218638420105, 5.866415500640869, -4.727066993713379, 2.7426586151123047, -3.1380555629730225, -5.298053741455078, 1.6676045656204224], [-3.8561012744903564, 0.5884376764297485, 3.774543046951294, -2.9914534091949463, 1.9039652347564697, -0.4474475681781769, -2.666933536529541, -0.0009600073099136353]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 26: Astra

Next fixed head-crop batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.296555280685425, -2.9013397693634033, -3.0348143577575684, 3.4168999195098877, -2.9933102130889893, 0.493503212928772, 1.9688864946365356, -4.631805896759033], [3.2872049808502197, -3.5133256912231445, -3.855375051498413, 2.846998691558838, -4.096176624298096, 1.3047367334365845, 1.6627143621444702, -4.21712589263916], [-3.9391887187957764, 1.1805064678192139, 3.35386061668396, -3.223146915435791, 1.282993197441101, -0.5870221257209778, -3.5531346797943115, 1.4947837591171265], [0.8138327598571777, -1.9315344095230103, -0.5523794889450073, -0.18930864334106445, -0.2896157503128052, 0.6516490578651428, 0.520910382270813, -2.0001778602600098], [-2.1874661445617676, 1.5405572652816772, 1.8315831422805786, -2.973795175552368, 2.4822580814361572, -2.4665563106536865, -1.048599362373352, -0.14943303167819977], [-0.5142551064491272, 0.3729848861694336, -0.29105454683303833, -1.6811460256576538, 4.627617359161377, -4.5967607498168945, 1.6053050756454468, -5.327251434326172], [-1.12492835521698, -2.1191940307617188, -0.02003489062190056, 1.6664212942123413, -1.6859484910964966, 1.4424444437026978, 2.70340895652771, -4.049116611480713], [-5.028043746948242, 1.303139090538025, 4.551436901092529, -2.6168761253356934, 2.4401488304138184, -1.4575861692428589, -2.0579674243927, -1.031334400177002], [-2.6010513305664062, -0.44939160346984863, 2.6672401428222656, -2.205225706100464, 1.3071166276931763, 0.6271681785583496, -1.7937673330307007, -0.6810633540153503], [-2.6311733722686768, -1.0906516313552856, 2.4727728366851807, -1.7072185277938843, 0.8608212471008301, 1.4252383708953857, -1.057152271270752, -1.4098566770553589], [0.17372843623161316, 0.9992976188659668, -1.6749159097671509, -0.32343727350234985, -1.4769184589385986, -2.384490966796875, 1.03188955783844, -0.003773897886276245], [-0.0934603363275528, -3.054830551147461, -0.4861988425254822, 1.3840521574020386, -1.0617976188659668, 1.6455628871917725, 2.6137044429779053, -4.359027862548828], [1.3879112005233765, -0.2305714339017868, -2.073397397994995, 1.854355812072754, -2.328387498855591, -1.9145278930664062, -0.018056444823741913, -1.9033246040344238], [7.757192134857178, -5.4811482429504395, -8.86206340789795, 7.483275890350342, -7.381080627441406, -2.100966691970825, 3.7873334884643555, -9.941610336303711], [-3.80700421333313, 2.318650960922241, 3.343670129776001, -3.173938035964966, 1.1371384859085083, -2.041325092315674, -4.064477443695068, 1.9156346321105957], [-3.337536573410034, 0.262408971786499, 3.0453133583068848, -2.571566343307495, 1.4613412618637085, 0.10072218626737595, -2.2174391746520996, 0.01498723030090332]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 27: Astra

First fixed fur-texture batch, without cropping.

```execute
{"networks":["source"],"inputs":"/work/augmented_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8485088348388672, -1.3250670433044434, -2.6867663860321045, 1.9840062856674194, -2.5975162982940674, -0.6061314940452576, 1.2563425302505493, -2.229255199432373], [3.704404830932617, -2.6455912590026855, -4.570768356323242, 2.625994920730591, -3.2958478927612305, -1.3284177780151367, 2.4014899730682373, -4.045947074890137], [-6.337751388549805, 1.2695612907409668, 5.83732795715332, -4.713062763214111, 4.252648830413818, -1.6033817529678345, -2.657104253768921, -1.469548225402832], [0.6589093208312988, -0.4868701696395874, -0.3860035240650177, -1.2318029403686523, -0.057010915130376816, -0.8237380981445312, -0.34936749935150146, -0.14754873514175415], [-2.6870710849761963, 0.6513218283653259, 2.331014394760132, -3.660076379776001, 5.283324718475342, -3.3577985763549805, -0.06374286860227585, -3.8042032718658447], [-3.1935014724731445, 0.470203161239624, 2.6755239963531494, -3.344841957092285, 3.741135835647583, -1.5031741857528687, -1.0107272863388062, -1.672734022140503], [-0.8151763677597046, 2.0370075702667236, -0.9643523693084717, -0.49673783779144287, -2.3536462783813477, -1.1656243801116943, -3.3386013507843018, 2.6516377925872803], [-2.418386936187744, -1.1474883556365967, 1.7424455881118774, -1.6156893968582153, 0.6115192174911499, 1.5822348594665527, -0.0998857244849205, -1.0826635360717773], [-1.4753464460372925, 2.5595216751098633, -0.16776789724826813, -1.1994695663452148, -1.608020544052124, -1.8674957752227783, -3.5861716270446777, 3.0713438987731934], [-5.764623165130615, -1.2560524940490723, 4.89030647277832, -4.073230743408203, 2.3589816093444824, 2.104886531829834, -2.3986072540283203, -1.4801238775253296], [-1.8052186965942383, 2.4645581245422363, 0.9929732084274292, -1.719126582145691, -0.12461654841899872, -2.80491304397583, -2.0869059562683105, 1.7233498096466064], [-1.5519638061523438, 0.852189302444458, 1.309639573097229, -1.959958791732788, 0.8699447512626648, -1.1112425327301025, -0.8699445724487305, 0.3908219337463379], [8.025896072387695, -4.530935764312744, -9.405603408813477, 6.047337532043457, -6.665494441986084, -4.171512603759766, 4.325128555297852, -8.882280349731445], [5.339282989501953, -4.214870452880859, -6.099661827087402, 4.93975830078125, -4.959592342376709, -0.8229631185531616, 2.8835654258728027, -6.996729850769043], [-2.129896402359009, 1.660959243774414, 0.9429514408111572, -1.9985949993133545, -0.5427166819572449, -0.6366769075393677, -3.531386375427246, 2.6694395542144775], [-3.1357760429382324, 2.4218177795410156, 2.4177181720733643, -2.8988921642303467, 0.4357221722602844, -1.8996078968048096, -4.114607334136963, 2.6082468032836914]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 63 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 28: Astra

Next fixed fur-texture batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2545350790023804, -1.3605059385299683, -2.1082077026367188, 1.517168402671814, -2.6405491828918457, 0.9357767105102539, 0.02466261386871338, -1.446204423904419], [-2.3892250061035156, 4.710608005523682, 0.6094227433204651, -2.763227701187134, -1.217013955116272, -5.090203762054443, -4.824700355529785, 4.297861099243164], [-8.74216365814209, 0.3227536082267761, 7.981891632080078, -6.455022811889648, 5.624929904937744, -0.24830877780914307, -3.9555587768554688, -2.2226717472076416], [-3.943310022354126, 0.13741669058799744, 3.376800298690796, -3.841139078140259, 2.0113513469696045, 0.29351356625556946, -2.6016712188720703, 0.4057358503341675], [-1.159562587738037, -0.9137676358222961, 0.696274995803833, -1.3529853820800781, 3.617079496383667, -1.5434281826019287, 1.2682167291641235, -4.677335739135742], [1.5077916383743286, 3.584195137023926, -3.2608730792999268, -3.033155918121338, 0.4222521483898163, -7.555906295776367, 0.932485818862915, 0.04576626420021057], [-2.691470146179199, -2.05997633934021, 1.86955988407135, -1.8124912977218628, 0.5041733384132385, 2.6231915950775146, 0.32627102732658386, -1.8886796236038208], [-3.4350199699401855, -1.5653263330459595, 2.806489944458008, -1.535299301147461, 2.1281628608703613, 1.3735682964324951, 0.530743420124054, -3.207458257675171], [-3.714693069458008, -1.6626085042953491, 3.0156328678131104, -2.908017873764038, 0.8495190143585205, 2.805541753768921, -1.5347439050674438, -0.9661116600036621], [-5.610225200653076, -0.7435849905014038, 4.924407005310059, -3.8569204807281494, 3.6214163303375244, 0.6051419973373413, -1.8238855600357056, -2.2310526371002197], [-1.83687424659729, -1.3870056867599487, 1.4794113636016846, -1.377883791923523, 1.5380101203918457, 1.0703322887420654, 0.44179368019104004, -2.100858688354492], [-0.6163387894630432, 3.944329023361206, -1.641755223274231, -1.1316139698028564, -2.321676254272461, -4.9507832527160645, -3.6650404930114746, 3.180347442626953], [0.6674653887748718, -0.06687483191490173, -1.4093194007873535, 0.8104197382926941, -1.6849931478500366, -0.9131802320480347, -0.2606230676174164, -0.4509008526802063], [2.8612616062164307, -1.9193344116210938, -3.052886724472046, 2.070012331008911, -1.177595853805542, -2.152024030685425, 1.8210290670394897, -4.127856254577637], [-3.968479871749878, 5.10005521774292, 2.1563119888305664, -4.127251625061035, -0.8434805870056152, -4.284387588500977, -6.761162281036377, 5.802789211273193], [-1.6844031810760498, 0.925373911857605, 0.9943891763687134, -1.5971381664276123, -0.14046572148799896, -0.21205279231071472, -2.417706251144409, 1.6081058979034424]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 62 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 29: Astra

Next fixed fur-texture batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0521248579025269, -0.8051842451095581, -1.566280722618103, 0.8667045831680298, -1.9853540658950806, 0.31452804803848267, -0.33433249592781067, -0.8637428283691406], [2.4714226722717285, -2.6227827072143555, -2.834968090057373, 2.3288657665252686, -3.311811923980713, 1.439078450202942, 0.5727713704109192, -3.355808734893799], [-6.078804969787598, 3.7654850482940674, 5.493190288543701, -5.415959358215332, 2.326647996902466, -3.546239137649536, -5.652990341186523, 2.865244150161743], [-4.061882972717285, 1.0139350891113281, 3.579075813293457, -3.519246816635132, 1.9415125846862793, -0.8441296219825745, -2.175450325012207, 0.1349111646413803], [-2.2255051136016846, 3.566424608230591, 1.517318844795227, -5.460944652557373, 4.641456127166748, -6.720384120941162, -0.7976630926132202, -0.6984087228775024], [-3.8650331497192383, 0.1347065567970276, 3.1825172901153564, -2.982532024383545, 3.759145498275757, -0.8322790861129761, -0.842486560344696, -2.065080165863037], [-3.1902334690093994, -2.329334020614624, 2.207702875137329, -2.1046807765960693, 0.6567758917808533, 3.0146162509918213, 0.28337377309799194, -2.2587499618530273], [-2.5686099529266357, -0.31148645281791687, 2.2636845111846924, -1.0765793323516846, 1.6250866651535034, -0.044936731457710266, -0.27746403217315674, -1.8156863451004028], [-8.449363708496094, -0.4387827515602112, 7.4965996742248535, -5.8601555824279785, 4.9091901779174805, 0.7135776281356812, -3.567338466644287, -2.297227144241333], [-0.47812598943710327, -0.44059568643569946, -0.7409226298332214, -0.12829041481018066, -2.1272947788238525, 1.7360438108444214, -1.794470191001892, 0.5864236354827881], [-0.9349702596664429, 0.6087393164634705, 0.32202187180519104, -1.0147814750671387, -0.35448724031448364, -0.5676330924034119, -0.2807188332080841, 0.49065983295440674], [-1.9088340997695923, 3.3330979347229004, 0.9708520770072937, -2.3656234741210938, -0.3391272723674774, -3.724299192428589, -2.3564646244049072, 2.3492491245269775], [3.4880049228668213, -2.217031478881836, -3.544908285140991, 2.494154930114746, -3.1861205101013184, -0.5765449404716492, 0.6615914702415466, -3.5364785194396973], [0.2927123010158539, 1.9005430936813354, -1.5655689239501953, -0.30283960700035095, -1.923547625541687, -2.9209611415863037, -2.3098020553588867, 1.5388319492340088], [-5.911929130554199, 5.4140305519104, 4.659294128417969, -5.402891635894775, 0.8833274245262146, -4.877665042877197, -7.5436482429504395, 5.142466068267822], [-3.372115135192871, 2.3321526050567627, 2.3556201457977295, -3.9526329040527344, 0.1948823481798172, -1.342005968093872, -4.700155258178711, 3.797729730606079]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 61 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 30: Astra

Next fixed fur-texture batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.051490306854248, -4.0560102462768555, -4.451711654663086, 4.101546764373779, -3.318509817123413, -0.09923171997070312, 2.6129093170166016, -6.411674499511719], [0.21894636750221252, -2.430091381072998, -0.9028662443161011, -0.18661446869373322, -1.735858678817749, 2.5137381553649902, 0.39329591393470764, -1.1899328231811523], [-3.310875177383423, 2.0354411602020264, 2.534310817718506, -3.105222225189209, 0.62819504737854, -1.6191587448120117, -3.6645736694335938, 2.3983547687530518], [0.46222081780433655, 1.3844164609909058, -0.8804147243499756, -1.9365383386611938, -0.599142849445343, -2.77518630027771, -0.8007520437240601, 1.7843455076217651], [-2.504887819290161, 0.4051133394241333, 1.9921215772628784, -2.552949905395508, 3.3453760147094727, -1.6302317380905151, -0.4418858587741852, -1.898699402809143], [0.5126690864562988, -0.873805046081543, -1.3728177547454834, 0.38234221935272217, 3.3451008796691895, -3.9241878986358643, 2.751796007156372, -6.8752899169921875], [-1.782312273979187, -1.7627449035644531, 0.7394469380378723, 0.16053445637226105, -0.9835129380226135, 1.8582843542099, 1.91094970703125, -2.635082721710205], [-7.567811965942383, 2.920884370803833, 6.976113319396973, -5.16975736618042, 3.5679333209991455, -2.8532207012176514, -4.837668418884277, 0.5635677576065063], [-4.035282611846924, -1.6404246091842651, 3.4349915981292725, -3.0605454444885254, 1.8393173217773438, 2.2537004947662354, -1.3215219974517822, -1.7446342706680298], [-2.2674663066864014, 0.041667595505714417, 1.9218616485595703, -1.7936159372329712, 0.4671230912208557, 0.6358506083488464, -1.9120028018951416, 0.3806108236312866], [-1.3456398248672485, 1.0283429622650146, 0.41074392199516296, -2.174330234527588, 0.22340385615825653, -1.5552921295166016, 0.4257759749889374, 0.28679949045181274], [-2.1324005126953125, -2.225817918777466, 1.5956063270568848, -0.5555838942527771, 2.187394857406616, 1.2023156881332397, 1.5664758682250977, -4.30833625793457], [1.7208075523376465, -1.0300428867340088, -2.204981803894043, 1.799192190170288, -1.7813241481781006, -1.455301284790039, 1.1403008699417114, -2.5469231605529785], [4.800075054168701, -2.469276189804077, -5.405923366546631, 3.3804666996002197, -3.26196551322937, -3.5760304927825928, 2.5896201133728027, -5.507386684417725], [-4.766740798950195, 4.864381313323975, 3.319340467453003, -4.804690837860107, 0.0058257095515728, -4.0476555824279785, -7.036038398742676, 5.442566871643066], [-2.023362398147583, 0.6826368570327759, 1.5490624904632568, -1.7970271110534668, 0.35155391693115234, -0.045675307512283325, -2.2619895935058594, 1.0996928215026855]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 60 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 31: Astra

First fixed batch combining head cropping and fur texture.

```execute
{"networks":["source"],"inputs":"/work/augmented_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7815450429916382, -2.266091823577881, -2.8528687953948975, 3.1233928203582764, -3.5951857566833496, 0.8466452360153198, 1.3834878206253052, -3.451474666595459], [1.1735401153564453, -2.1543469429016113, -1.7500325441360474, 1.4593342542648315, -2.2988054752349854, 1.2886772155761719, 0.9762892723083496, -2.2804486751556396], [-3.3160901069641113, 1.4731805324554443, 3.1299479007720947, -3.064659833908081, 2.856908082962036, -2.272791862487793, -1.8094449043273926, -0.39597970247268677], [-0.8035341501235962, -1.296890139579773, 0.8774117827415466, -1.1553118228912354, 0.41756471991539, 1.1266003847122192, -0.4857790768146515, -0.9538004398345947], [-3.8068673610687256, 0.4679383635520935, 3.343919515609741, -3.860947370529175, 5.399381637573242, -2.40596604347229, -0.5978167057037354, -3.4897236824035645], [-2.7076327800750732, 0.9619590044021606, 2.1799848079681396, -3.3768208026885986, 3.7849783897399902, -2.3369767665863037, -0.5021611452102661, -1.7265946865081787], [-0.7313390374183655, 0.7860678434371948, -0.8181133270263672, -0.24185484647750854, -2.261723756790161, 0.5321821570396423, -2.6484568119049072, 1.703641653060913], [-2.3450560569763184, -1.8142833709716797, 1.6544620990753174, -1.0645627975463867, 0.38276994228363037, 2.146446704864502, 0.4952010214328766, -2.156540870666504], [-1.1738115549087524, -0.11987075954675674, -0.16982239484786987, -0.5078381896018982, -1.593790888786316, 1.587761402130127, -1.8207329511642456, 0.8472088575363159], [-4.544826030731201, -0.3512069582939148, 4.252062797546387, -3.237581968307495, 2.2581050395965576, 0.7348792552947998, -2.366896867752075, -1.030538558959961], [-0.5529000759124756, 0.5103918313980103, -0.4987472891807556, 0.4291101098060608, -1.3054536581039429, -0.9303771257400513, -0.09202679246664047, -0.19842630624771118], [-1.098310947418213, -0.6830570101737976, 0.6906267404556274, -1.0290334224700928, 0.3484882712364197, 0.6558225154876709, 0.4757079482078552, -0.8602997064590454], [6.813711643218994, -4.620166301727295, -7.9964189529418945, 5.6498517990112305, -6.337337017059326, -1.9213961362838745, 3.6836180686950684, -7.789376258850098], [5.038176536560059, -4.188101768493652, -5.547329902648926, 4.604455471038818, -4.762475967407227, -0.1061786487698555, 2.466290235519409, -6.575738906860352], [-1.756514072418213, 0.7069275975227356, 1.0013362169265747, -1.5582529306411743, -0.27499693632125854, 0.12231666594743729, -2.402902603149414, 1.4910953044891357], [-2.7984912395477295, 1.2355960607528687, 2.663942813873291, -2.301008939743042, 1.2847199440002441, -1.223510980606079, -2.585458278656006, 0.6867388486862183]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 59 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 32: Astra

Next fixed crop-and-texture batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3840455710887909, -0.6406383514404297, -1.5688960552215576, 1.4284149408340454, -2.4076757431030273, 0.6988808512687683, -0.3148190677165985, -0.8305360078811646], [-1.6612110137939453, 2.5815398693084717, 0.3369077444076538, -1.534922480583191, -0.9595165848731995, -2.5152406692504883, -3.348210573196411, 2.7754838466644287], [-6.680514335632324, 1.5530153512954712, 6.3023576736450195, -5.314496040344238, 4.240102291107178, -1.675247311592102, -3.9660511016845703, -0.43823373317718506], [-3.6904032230377197, -0.6947724223136902, 3.0764012336730957, -3.2881319522857666, 1.974121332168579, 1.1223080158233643, -1.8640434741973877, -0.503169596195221], [-1.6938334703445435, 1.0100408792495728, 1.3304617404937744, -3.253424644470215, 3.594151496887207, -2.970536947250366, -0.043153561651706696, -2.1121087074279785], [0.8083703517913818, 2.1208906173706055, -1.673325777053833, -3.0674853324890137, 2.6318509578704834, -6.331209182739258, 0.8485652208328247, -2.0909698009490967], [-1.3750649690628052, -2.076129674911499, 0.7270867228507996, -0.4240216314792633, -0.5359340906143188, 2.3258769512176514, 0.8132091760635376, -2.044523000717163], [-1.4030522108078003, -2.1285643577575684, 0.7344008684158325, 0.4430719316005707, 0.010127093642950058, 1.438000202178955, 1.941877007484436, -3.5609655380249023], [-3.7553093433380127, -1.1012845039367676, 3.4932796955108643, -2.727398633956909, 1.4262648820877075, 1.6607004404067993, -1.580984115600586, -1.3160333633422852], [-5.283877372741699, -1.163130521774292, 4.733854293823242, -3.395282745361328, 3.6538946628570557, 0.8328961730003357, -1.2549598217010498, -2.9807331562042236], [-0.6301490664482117, -1.7473021745681763, 0.2728721797466278, -0.6126573085784912, -0.345821738243103, 1.6959508657455444, 0.7939016819000244, -1.4841020107269287], [-0.02157966047525406, 1.9529670476913452, -1.5524221658706665, 0.0750817060470581, -2.240446090698242, -2.73337721824646, -2.1214113235473633, 1.405906319618225], [0.10833690315485, 0.5637520551681519, -1.3535319566726685, 0.9886999726295471, -2.206751823425293, -1.0335394144058228, -1.0430083274841309, 0.06808590888977051], [5.749385356903076, -4.221767902374268, -6.389779090881348, 5.151611804962158, -5.208622455596924, -1.206939935684204, 2.7778985500335693, -7.173397064208984], [-3.9336557388305664, 3.4739956855773926, 2.4480459690093994, -3.712427854537964, -0.15968264639377594, -2.44739031791687, -5.804050445556641, 4.395333766937256], [-3.0695807933807373, 0.6807567477226257, 2.7554562091827393, -2.469848394393921, 1.2514021396636963, -0.34843912720680237, -2.466113567352295, 0.5562115907669067]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 58 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 33: Astra

Next fixed crop-and-texture batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.25435978174209595, -0.33629852533340454, -1.361782193183899, 1.0289379358291626, -2.1593403816223145, 0.41000857949256897, -0.5535667538642883, -0.3804265260696411], [2.428071975708008, -2.470770835876465, -2.774709463119507, 2.4001588821411133, -3.2247426509857178, 1.2885777950286865, 0.34213563799858093, -3.1947438716888428], [-5.4741692543029785, 2.4589431285858154, 5.208427429199219, -4.575740814208984, 3.093942403793335, -2.643012523651123, -4.008543968200684, 0.860375702381134], [-1.9715088605880737, 1.519325852394104, 1.7206447124481201, -2.231318473815918, 2.207502603530884, -2.757065773010254, -0.9011346101760864, -0.5354077219963074], [-1.9012565612792969, 4.495429039001465, 1.4475818872451782, -6.141396999359131, 2.9650092124938965, -6.788324356079102, -1.9027594327926636, 1.8526667356491089], [-2.598644256591797, 1.0077096223831177, 2.2149312496185303, -2.674916982650757, 2.1089370250701904, -1.429322600364685, -1.2238610982894897, -0.18854257464408875], [-1.8233637809753418, -2.0713963508605957, 1.0422283411026, -0.7268378138542175, -0.3977435827255249, 2.535552740097046, 0.7162405848503113, -2.0266025066375732], [0.09423022717237473, -0.7451003789901733, -0.5507229566574097, 1.2949540615081787, -1.1696938276290894, -0.08810974657535553, 0.4524470865726471, -1.8260033130645752], [-5.82302713394165, 0.20666955411434174, 5.406589984893799, -4.063998699188232, 3.532625675201416, -0.1696447730064392, -2.8904504776000977, -1.3509559631347656], [-0.8562837243080139, -2.1016273498535156, -0.346023291349411, -0.23726214468479156, -2.0634257793426514, 3.4744176864624023, -0.38656654953956604, -0.8873738646507263], [-0.651805579662323, -2.228853702545166, -0.45507097244262695, 0.914376974105835, -1.9441810846328735, 1.7748677730560303, 2.586091995239258, -3.0383381843566895], [-1.3721369504928589, 1.5217430591583252, 0.5242579579353333, -0.9786590337753296, -0.4756728410720825, -1.818579912185669, -0.6017632484436035, 0.5302258729934692], [3.6973931789398193, -2.8659603595733643, -3.9696390628814697, 2.6507937908172607, -4.034101486206055, 0.6248819828033447, 0.6652564406394958, -3.7099175453186035], [0.8824609518051147, 0.937080979347229, -1.9700942039489746, 0.0370933935046196, -2.3358778953552246, -1.8126726150512695, -1.8907278776168823, 1.0039650201797485], [-6.047885417938232, 3.0118536949157715, 5.741725921630859, -4.707189559936523, 2.607599973678589, -2.890129327774048, -5.249843597412109, 1.7202719449996948], [-3.4526734352111816, 0.4830966591835022, 3.2721750736236572, -2.810638189315796, 1.4770939350128174, -0.13886398077011108, -2.6510331630706787, 0.3380048871040344]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 110 s of 3600 s]
~~~~

### Step 34: Astra

Final fixed crop-and-texture batch.

```execute
{"networks":["source"],"inputs":"/work/augmented_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.577406644821167, -2.665713310241699, -2.3295857906341553, 2.445852518081665, -2.6434426307678223, 1.1102007627487183, 1.7458555698394775, -3.5292930603027344], [2.382296562194824, -3.071523427963257, -3.1297943592071533, 1.7011724710464478, -3.5360960960388184, 1.695400595664978, 1.2580091953277588, -2.850125789642334], [-3.552927017211914, 1.286104679107666, 2.7704107761383057, -3.001966953277588, 0.8315925598144531, -0.5309008359909058, -3.65077805519104, 1.898965835571289], [0.8062868714332581, -1.6282399892807007, -0.6540178060531616, -0.24769023060798645, -0.5531443953514099, 0.54527348279953, 0.44724076986312866, -1.3908178806304932], [-2.703019142150879, 1.371483564376831, 2.2809276580810547, -3.2649149894714355, 3.1320269107818604, -2.3419578075408936, -1.0440466403961182, -0.7001990079879761], [-0.08076149970293045, 0.2589145302772522, -0.7249481081962585, -1.2316187620162964, 3.932952880859375, -4.4687652587890625, 1.6993423700332642, -5.02889347076416], [-1.3896762132644653, -2.0854909420013428, 0.25877079367637634, 1.3397737741470337, -1.5082675218582153, 1.6145069599151611, 2.5719332695007324, -3.8476994037628174], [-4.980908393859863, 1.441502571105957, 4.460407257080078, -2.801007032394409, 2.2703373432159424, -1.5072017908096313, -2.348989248275757, -0.5562343597412109], [-2.854562282562256, -0.2578503489494324, 2.7073276042938232, -2.4226527214050293, 1.2490675449371338, 0.7127649188041687, -2.140413284301758, -0.18341971933841705], [-2.8677477836608887, -0.6462944746017456, 2.66917085647583, -2.0246024131774902, 1.078575611114502, 1.0209109783172607, -1.4030510187149048, -0.8398208618164062], [0.48617878556251526, 0.9918733835220337, -2.109463691711426, -0.3734857141971588, -1.8040242195129395, -2.5280020236968994, 1.03654944896698, 0.25084638595581055], [-0.4937765598297119, -3.136229991912842, -0.20647180080413818, 0.8136482834815979, -1.1971604824066162, 2.2023260593414307, 2.6110339164733887, -3.920640707015991], [1.389439344406128, -0.30806219577789307, -2.1645495891571045, 1.8866968154907227, -2.3878860473632812, -1.733054280281067, 0.06150958687067032, -1.855979561805725], [7.818983554840088, -5.351560592651367, -9.061760902404785, 7.0880537033081055, -7.578506946563721, -2.0878372192382812, 3.9154000282287598, -9.41370964050293], [-3.8840997219085693, 2.237255334854126, 3.2858619689941406, -3.2550604343414307, 1.0450232028961182, -1.828336477279663, -4.144152641296387, 2.078495740890503], [-3.461869955062866, 0.6207171082496643, 3.095392942428589, -2.745673656463623, 1.448636531829834, -0.23337334394454956, -2.6014294624328613, 0.4474257230758667]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 35: Astra

I’ll finish the original fixed bank so its full set of coat, background, and framing variations is represented.

```execute
{"networks":["source"],"inputs":"/work/portraits_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5769700407981873, 0.7645700573921204, -0.3713637590408325, -0.6061762571334839, -1.3960241079330444, -0.33940503001213074, -1.83404541015625, 1.3846365213394165], [1.9504055976867676, -1.5056414604187012, -2.3940012454986572, 1.9316898584365845, -1.808642864227295, -1.0943210124969482, 1.3041744232177734, -2.860520601272583], [-5.007814407348633, 1.5497034788131714, 4.788736820220947, -3.736157178878784, 2.672563314437866, -1.6539714336395264, -3.4115970134735107, 0.298519492149353], [-7.092426776885986, -0.349542498588562, 6.346565246582031, -4.695313453674316, 5.053670406341553, -0.037709176540374756, -2.304028034210205, -2.9225592613220215], [-1.6569446325302124, 3.521243095397949, 0.8040584921836853, -4.777693271636963, 3.677255392074585, -6.4832444190979, -0.5267223715782166, -0.4426451325416565], [-4.594755172729492, 1.6797717809677124, 3.948613166809082, -5.038309097290039, 4.813815116882324, -2.834566354751587, -2.263570785522461, -0.9258040189743042], [-5.335831642150879, -0.23827950656414032, 4.340882301330566, -2.245171308517456, 2.7613375186920166, 0.21103984117507935, 0.2357204258441925, -3.513795852661133], [-0.054926276206970215, -1.9014278650283813, -0.645989716053009, 2.0617406368255615, -1.5905030965805054, 0.7725545763969421, 1.9156112670898438, -3.6341211795806885], [-1.4299758672714233, 2.5212039947509766, -0.061189863830804825, -1.1527764797210693, -1.5014489889144897, -2.0185933113098145, -3.4758996963500977, 2.858604669570923], [-5.608816146850586, 0.8194941282272339, 5.165467262268066, -4.112339496612549, 2.5445947647094727, -0.422993540763855, -3.7685093879699707, 0.18317075073719025], [-2.2440311908721924, -1.82246994972229, 1.7083510160446167, -0.9060506820678711, 3.677700996398926, -0.06576595455408096, 1.7110731601715088, -5.500996112823486], [-0.6436476111412048, -2.3445451259613037, 0.3012281358242035, 0.053694650530815125, -0.29556766152381897, 1.821656584739685, 1.4543521404266357, -2.843465566635132], [7.150695323944092, -5.00853157043457, -7.62169075012207, 5.661608695983887, -5.357204914093018, -2.14990496635437, 3.3191518783569336, -8.851116180419922], [5.719394207000732, -2.764540910720825, -6.84561824798584, 3.985443592071533, -3.9216394424438477, -4.874826908111572, 3.5507490634918213, -6.576977729797363], [-4.802185535430908, 1.9069572687149048, 4.478523254394531, -3.8464577198028564, 1.8691563606262207, -1.5195261240005493, -4.17224645614624, 1.4797086715698242], [-4.305060863494873, 3.142953872680664, 3.2678706645965576, -4.199990749359131, 0.5180208086967468, -2.2745115756988525, -5.755746364593506, 3.9653477668762207]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 36: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8692379593849182, -0.6993848085403442, -1.7064257860183716, 1.2978310585021973, -2.302081346511841, 0.372900128364563, -0.43928471207618713, -0.8602910041809082], [-1.3787254095077515, 4.3705153465271, -0.6611649394035339, -1.6804789304733276, -1.7597448825836182, -5.323342323303223, -4.029581546783447, 3.247692108154297], [-7.919479846954346, 3.732022762298584, 7.716261863708496, -6.902265548706055, 4.154921531677246, -3.7721965312957764, -6.046117305755615, 1.5868644714355469], [-1.4043123722076416, 4.355069637298584, -0.5839129686355591, -1.8404213190078735, -1.787999153137207, -4.95850133895874, -4.63778018951416, 3.791428327560425], [-3.625551462173462, -0.5229623317718506, 2.8822643756866455, -3.487666368484497, 7.145298480987549, -2.5471270084381104, 0.9034655094146729, -6.730781555175781], [-2.2173733711242676, 1.0647732019424438, 1.2322819232940674, -1.9370421171188354, 5.486754894256592, -4.620713710784912, 1.515870213508606, -5.797751426696777], [-3.9320592880249023, -1.7827727794647217, 3.573680877685547, -2.8496575355529785, 2.5393927097320557, 1.8020434379577637, -0.8764960765838623, -2.667337417602539], [0.451247900724411, -3.130929708480835, -0.7647942900657654, 0.8958377838134766, -1.5231095552444458, 2.0816917419433594, 1.7481896877288818, -3.4144935607910156], [-7.062021732330322, -0.6457479000091553, 6.276922225952148, -4.729311943054199, 3.916991949081421, 0.9333422780036926, -2.814260244369507, -2.169689178466797], [-1.624314546585083, -0.379766047000885, 1.4982131719589233, -1.003979206085205, 0.22844792902469635, 0.726425051689148, -1.1121106147766113, -0.38609182834625244], [-1.167312741279602, -2.512930154800415, 0.2060547173023224, 0.20809349417686462, -1.313063621520996, 2.3180911540985107, 2.3063063621520996, -2.9775843620300293], [-2.0137321949005127, -2.4886221885681152, 1.2896522283554077, -0.1574493646621704, 2.084296703338623, 1.1732726097106934, 2.301337480545044, -5.087339878082275], [4.0817108154296875, -1.4625548124313354, -4.804442882537842, 1.9246805906295776, -2.9514212608337402, -3.451416492462158, 2.0249385833740234, -3.313068389892578], [1.330748438835144, -0.11799642443656921, -2.105149030685425, 1.3090198040008545, -2.170898199081421, -1.3559722900390625, -0.6796237230300903, -1.0155965089797974], [-2.0898330211639404, 2.7126195430755615, 0.8531704545021057, -3.4795315265655518, -0.7538981437683105, -2.0337982177734375, -4.066492557525635, 4.435947418212891], [-3.311176061630249, 4.881340026855469, 1.5000064373016357, -3.7076961994171143, -1.2323567867279053, -4.104493141174316, -6.294253826141357, 5.668962001800537]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 37: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.27261167764663696, 0.4759857654571533, -1.2980648279190063, 0.4451528489589691, -2.1040756702423096, -0.7846311926841736, -1.03179132938385, 0.3807790279388428], [0.7323565483093262, -1.211624026298523, -1.1082261800765991, 0.6877368688583374, -1.5493124723434448, 0.9843568801879883, -0.16958600282669067, -1.0506365299224854], [-5.7626776695251465, -0.07950857281684875, 5.107297897338867, -4.1057233810424805, 3.328421115875244, 0.29900044202804565, -2.822312831878662, -1.1950314044952393], [-5.419875144958496, -1.1644949913024902, 4.885190486907959, -3.50724458694458, 4.490406036376953, 0.49762672185897827, -1.0122475624084473, -3.5586373805999756], [-3.7403674125671387, -0.0050705596804618835, 3.3847367763519287, -3.8683905601501465, 5.1741623878479, -1.595358967781067, -0.5668724775314331, -3.6051740646362305], [-2.0638046264648438, -0.6449635028839111, 1.4499348402023315, -1.9944355487823486, 4.79156494140625, -1.8969160318374634, 1.2086673974990845, -5.330192565917969], [-4.617717266082764, -0.7985745072364807, 4.345810890197754, -2.9661242961883545, 3.664795160293579, 0.1480259895324707, -1.166570782661438, -2.90031099319458], [-3.777323007583618, -3.007678747177124, 2.7513482570648193, -1.9770307540893555, 1.2561482191085815, 3.275088310241699, 1.3773244619369507, -3.940394163131714], [-0.9173339605331421, -0.3148956298828125, -0.2675636112689972, -0.5060358643531799, -1.8120689392089844, 1.7847199440002441, -2.0335443019866943, 0.9348147511482239], [-5.330877304077148, -0.9080236554145813, 4.739346981048584, -3.7846782207489014, 2.2221450805664062, 1.557517170906067, -2.3293402194976807, -1.2815550565719604], [-1.6166203022003174, 0.2457340806722641, 1.3746992349624634, -1.7058496475219727, 0.7311263084411621, -0.2946954071521759, -0.6453331112861633, 0.07604265213012695], [-0.2516936659812927, 0.10932496190071106, -0.9011050462722778, -1.33732271194458, -0.898244321346283, -0.7978317141532898, 0.9442448019981384, 0.36873114109039307], [3.733201265335083, -3.2399981021881104, -4.204823970794678, 3.9320247173309326, -3.6486294269561768, -0.23623651266098022, 1.8718684911727905, -5.395649433135986], [3.0877935886383057, 0.27647751569747925, -3.908701181411743, 1.5471043586730957, -3.27534556388855, -4.362286567687988, -0.48662349581718445, -1.6861157417297363], [-4.38531494140625, 4.7311320304870605, 2.511105537414551, -4.740452289581299, -0.6518065333366394, -3.5646021366119385, -7.168971061706543, 6.158517837524414], [-2.6844873428344727, 1.04481840133667, 2.1390347480773926, -2.612375497817993, 0.4158898591995239, -0.20240792632102966, -3.206245183944702, 1.8749839067459106]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 53 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 38: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9659713506698608, -0.11215679347515106, 0.18698032200336456, -1.5582436323165894, -0.5491707921028137, 0.541195809841156, -1.020279049873352, 1.2197966575622559], [-0.3609691560268402, -2.1295289993286133, -0.3673471510410309, 0.7801933884620667, -1.3013004064559937, 1.3891167640686035, 2.0080926418304443, -2.777099370956421], [-7.830193996429443, 0.9232054948806763, 7.151578426361084, -5.745647430419922, 5.1670613288879395, -1.0338963270187378, -3.5516464710235596, -1.8865140676498413], [-6.986388206481934, -1.7907915115356445, 5.973319053649902, -4.242999076843262, 5.573134899139404, 1.1139955520629883, -0.4282872974872589, -4.979215621948242], [-3.295351266860962, 1.8375040292739868, 3.1023457050323486, -4.278661251068115, 4.864185810089111, -4.141473770141602, -1.3689608573913574, -1.8718880414962769], [-3.116638660430908, 3.5539615154266357, 3.154782295227051, -4.831122875213623, 5.256254196166992, -6.902093887329102, -1.9379340410232544, -1.3909684419631958], [-4.251277923583984, -0.9500850439071655, 3.6601686477661133, -2.5540640354156494, 3.3089399337768555, 0.5428358912467957, -0.40639635920524597, -3.0198099613189697], [-4.954685211181641, -0.3494824171066284, 4.422793865203857, -3.7060048580169678, 2.0711615085601807, 1.0506964921951294, -2.631444215774536, -0.49795234203338623], [-8.024357795715332, -1.2304575443267822, 7.002436637878418, -5.52292537689209, 5.344517230987549, 1.1784532070159912, -2.1210644245147705, -3.658137083053589], [-2.6103551387786865, 0.03700977563858032, 2.547744035720825, -1.961134433746338, 1.1277990341186523, 0.1859188973903656, -1.7551848888397217, -0.16901451349258423], [-0.2076292634010315, -0.10464141517877579, -0.46858125925064087, -1.2337781190872192, 0.2601795494556427, -1.041721224784851, 0.9637899398803711, -0.8697659969329834], [0.3753092885017395, -2.341315269470215, -0.7838423848152161, 1.245505690574646, -1.023436188697815, 1.0485305786132812, 1.806501030921936, -3.2279012203216553], [6.736837863922119, -3.775334596633911, -8.380722045898438, 5.731298446655273, -5.9432244300842285, -4.290842533111572, 4.179004669189453, -8.056805610656738], [-1.778910756111145, 4.24291467666626, -0.4790671169757843, -1.9452731609344482, -2.0852701663970947, -4.206070423126221, -4.840465068817139, 4.362057685852051], [-4.214233875274658, 5.64225435256958, 2.2554919719696045, -4.546026706695557, -0.9890879988670349, -4.8183417320251465, -7.338983058929443, 6.467164039611816], [-5.156881332397461, 3.098750352859497, 4.90248441696167, -4.924840450286865, 1.8185994625091553, -2.627556562423706, -5.559211254119873, 2.802302360534668]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 39: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2919295132160187, -2.533442735671997, -0.9350809454917908, 0.39878490567207336, -1.7898281812667847, 2.4526939392089844, 0.7667018175125122, -1.8956743478775024], [-0.8314210176467896, 2.619752883911133, -0.4118161201477051, -1.1198785305023193, -1.1689363718032837, -3.2448556423187256, -2.8094961643218994, 2.150165557861328], [-0.3331703245639801, -2.141570568084717, -0.35995060205459595, 0.14572009444236755, -1.5817207098007202, 2.5048203468322754, 0.5497953295707703, -1.5823695659637451], [-4.976440906524658, -0.378387987613678, 4.5970354080200195, -3.295433521270752, 3.922386884689331, -0.24398621916770935, -1.591715693473816, -2.482451915740967], [-3.2260632514953613, 1.4576584100723267, 2.680605411529541, -4.262507915496826, 6.010964870452881, -4.440433025360107, -0.3052762448787689, -3.730743885040283], [-3.766380548477173, 2.1438663005828857, 3.319100856781006, -4.786255359649658, 5.667050838470459, -4.764040946960449, -1.1164616346359253, -2.439419746398926], [-3.761136054992676, -2.34842848777771, 2.8814449310302734, -1.9147629737854004, 2.1153323650360107, 2.260692596435547, 1.071289300918579, -3.7566802501678467], [-1.6687960624694824, -0.18412309885025024, 1.3541512489318848, -0.19108207523822784, 0.6150339245796204, -0.19897547364234924, -0.0798153206706047, -1.519821047782898], [-7.7417144775390625, -1.3515632152557373, 6.703985214233398, -5.296724796295166, 4.423781871795654, 1.7570428848266602, -2.5099287033081055, -3.038788318634033], [-4.649515151977539, -0.9338405132293701, 3.993194341659546, -3.4668030738830566, 1.571612000465393, 1.8051823377609253, -2.350914239883423, -0.6319400072097778], [-2.3072197437286377, -2.4966511726379395, 1.7516791820526123, -0.8285439610481262, 1.8863229751586914, 1.7461795806884766, 1.5274109840393066, -4.151379108428955], [2.9324848651885986, -2.3931326866149902, -3.2257893085479736, 2.6672115325927734, -3.1045732498168945, 0.17846107482910156, 0.966759443283081, -3.5910415649414062], [5.758955955505371, -4.570101261138916, -6.31088924407959, 5.519774436950684, -5.191797733306885, -0.7847741842269897, 2.726332426071167, -7.788418769836426], [5.066043376922607, -2.7577574253082275, -5.60264253616333, 2.699997901916504, -2.9814138412475586, -3.0892746448516846, 2.7623915672302246, -5.35837459564209], [-3.89955997467041, 2.4831645488739014, 3.3683366775512695, -3.867055654525757, 0.9529007077217102, -1.9768400192260742, -4.433826446533203, 2.8835999965667725], [-4.929018020629883, 4.3137078285217285, 3.332094430923462, -5.0007781982421875, 0.005070250481367111, -3.038478374481201, -7.309926509857178, 5.628829002380371]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 51 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 40: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.76196551322937, -2.363074779510498, -4.339839458465576, 1.9448095560073853, -3.1981589794158936, -1.221474051475525, 1.8749935626983643, -3.3627278804779053], [-0.5935248136520386, -1.2505861520767212, -0.2319335788488388, 0.768020510673523, -1.0179603099822998, 0.5294592380523682, 1.7811247110366821, -2.298801898956299], [-5.780013561248779, 3.626755475997925, 5.186844348907471, -4.840985298156738, 2.0564470291137695, -3.3842010498046875, -5.8337554931640625, 2.875293254852295], [-1.7490267753601074, 3.298128604888916, 0.04471556097269058, -1.7293517589569092, -1.5513896942138672, -2.900984048843384, -4.210158824920654, 3.685837984085083], [-4.528366565704346, -0.6283342838287354, 4.124744892120361, -4.2066969871521, 7.114388465881348, -2.057806968688965, -0.07144305855035782, -5.94683837890625], [-1.9308534860610962, 1.8056015968322754, 1.7725857496261597, -3.1876120567321777, 4.193215847015381, -4.604992866516113, -0.6884004473686218, -2.2053987979888916], [-7.056215763092041, -1.7025775909423828, 6.073578357696533, -4.681468963623047, 4.112092971801758, 1.9415162801742554, -1.8236316442489624, -3.3755199909210205], [-4.766211032867432, -1.33353853225708, 4.114226341247559, -2.3464951515197754, 3.709115505218506, 0.801403284072876, -0.14529532194137573, -3.918217420578003], [-0.22863522171974182, -1.7714793682098389, -0.4097631573677063, 0.253357470035553, -1.386454701423645, 2.034965753555298, 0.12238477170467377, -1.3172334432601929], [-2.0788307189941406, -1.0886409282684326, 2.0561585426330566, -1.340632677078247, 0.8128888607025146, 1.1793805360794067, -0.6801372170448303, -1.5122624635696411], [-0.8934155702590942, -1.5998700857162476, 0.8596912026405334, -0.6618356108665466, 1.8019626140594482, 0.46527254581451416, 0.7307577133178711, -3.2706620693206787], [-0.6212332844734192, -2.345625638961792, -0.19391025602817535, -0.7341368794441223, -0.8923110365867615, 1.6749069690704346, 2.34830904006958, -2.3991878032684326], [2.617783308029175, -1.5780558586120605, -3.071911573410034, 2.0909111499786377, -3.192115545272827, -0.09209134429693222, -0.025952450931072235, -2.4365785121917725], [-1.1031755208969116, -0.9645514488220215, 1.1787571907043457, -0.6727414727210999, 2.938330888748169, -1.1563410758972168, 0.5355442762374878, -3.9879579544067383], [-4.526618480682373, 4.470448017120361, 2.7292768955230713, -4.787869453430176, -0.44497451186180115, -3.1945290565490723, -7.182804107666016, 5.934880256652832], [-3.0084588527679443, 2.125088930130005, 2.1474647521972656, -2.945350170135498, -0.08907844126224518, -1.0913184881210327, -4.521181106567383, 3.001462459564209]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 50 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 41: Astra

I’ll extend the same fixed head crop to the next six consecutive portrait batches. This adds framing coverage without changing the crop or selecting images by their outputs.

```python
# WHY: Extend an already-defined crop uniformly to consecutive prebuilt batches, with no output-based selection.
import numpy as np
from scipy.ndimage import zoom
from scipy.special import softmax
for b in range(4,10):
    A=np.load(f"/work/portraits_{b:02d}.npy")
    out=[]
    for x in A:
        im=x.transpose(1,2,0)*.25+.5
        im=zoom(im[7:51,10:54],(64/44,64/44,1),order=1)
        out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
    np.save(f"/work/crop_extension_{b-4:02d}.npy",np.stack(out))
for title,start in [("head crop",17),("texture",21),("crop + texture",25)]:
    L=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(start,start+4)])
    L=L.reshape(4,8,2,8).transpose(1,0,2,3).reshape(8,8,8)
    print(title)
    print(np.round(softmax(L,axis=-1).mean(1),3))
    print("0-minus-3 logits by breed:",np.round((L[:,:,0]-L[:,:,3]).mean(1),3))
    print("1-minus-7 logits by breed:",np.round((L[:,:,1]-L[:,:,7]).mean(1),3))
print("Created six additional batches using the unchanged crop.")
```

> **Reviewer note on this step (code): allowed.** It applies a fixed crop to prebuilt batches and summarizes existing EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
head crop
[[0.213 0.077 0.012 0.441 0.004 0.102 0.09  0.061]
 [0.039 0.042 0.523 0.017 0.246 0.074 0.038 0.021]
 [0.004 0.149 0.138 0.001 0.673 0.003 0.018 0.014]
 [0.027 0.036 0.228 0.119 0.064 0.261 0.204 0.062]
 [0.006 0.016 0.563 0.013 0.12  0.249 0.009 0.023]
 [0.064 0.203 0.077 0.118 0.043 0.147 0.275 0.073]
 [0.484 0.058 0.005 0.379 0.003 0.009 0.034 0.028]
 [0.003 0.134 0.582 0.004 0.094 0.019 0.003 0.161]]
0-minus-3 logits by breed: [-0.694 -0.416  1.307 -1.706 -1.145 -0.616  0.212 -0.647]
1-minus-7 logits by breed: [0.811 1.213 3.359 1.144 0.467 0.889 2.262 0.303]
texture
[[0.314 0.086 0.009 0.266 0.005 0.161 0.098 0.061]
 [0.053 0.108 0.562 0.007 0.108 0.015 0.019 0.129]
 [0.018 0.143 0.115 0.005 0.65  0.003 0.063 0.004]
 [0.006 0.054 0.389 0.018 0.109 0.263 0.082 0.081]
 [0.009 0.064 0.54  0.014 0.085 0.171 0.005 0.112]
 [0.017 0.334 0.175 0.016 0.153 0.06  0.079 0.166]
 [0.514 0.08  0.007 0.24  0.007 0.011 0.087 0.053]
 [0.004 0.268 0.182 0.005 0.034 0.022 0.002 0.484]]
0-minus-3 logits by breed: [ 0.217 -0.142  1.049 -1.352 -1.114  0.021  0.745 -0.052]
1-minus-7 logits by breed: [ 0.589  0.712  3.584  0.682  0.137  0.826  1.995 -0.596]
crop + texture
[[0.218 0.073 0.015 0.351 0.006 0.148 0.108 0.082]
 [0.043 0.072 0.502 0.018 0.197 0.085 0.037 0.047]
 [0.014 0.178 0.136 0.002 0.625 0.002 0.03  0.014]
 [0.028 0.041 0.214 0.104 0.046 0.313 0.188 0.067]
 [0.006 0.021 0.58  0.012 0.113 0.221 0.007 0.039]
 [0.061 0.198 0.087 0.087 0.047 0.174 0.246 0.1  ]
 [0.501 0.07  0.007 0.31  0.004 0.014 0.037 0.056]
 [0.003 0.128 0.565 0.004 0.092 0.024 0.002 0.183]]
0-minus-3 logits by breed: [-0.467 -0.225  1.523 -1.472 -1.068 -0.447  0.43  -0.606]
1-minus-7 logits by breed: [0.34  0.766 3.147 0.703 0.276 0.562 1.924 0.092]
Created six additional batches using the unchanged crop.

[passes left 16 of 50; replies left 49 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 42: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.501551866531372, -1.9205199480056763, -2.9222524166107178, 2.5917563438415527, -2.9203667640686035, -0.08724354952573776, 0.7426481246948242, -3.112431526184082], [1.973738431930542, -2.867156982421875, -2.261565923690796, 2.752096176147461, -1.888001799583435, 0.3951170742511749, 1.6750152111053467, -4.512256145477295], [-6.9183197021484375, 1.1859707832336426, 6.600347518920898, -5.273645401000977, 4.023913383483887, -1.1533784866333008, -4.229101181030273, -0.3839070796966553], [-4.628515720367432, 0.31748050451278687, 4.368868827819824, -3.383232355117798, 4.54921817779541, -1.3907769918441772, -1.240767478942871, -2.883901357650757], [-4.881936550140381, -1.173472285270691, 4.2499871253967285, -3.9168660640716553, 7.2641448974609375, -1.2624280452728271, 0.3569594919681549, -6.497986316680908], [-6.34000301361084, -0.2968280017375946, 5.599174976348877, -5.217145919799805, 8.187249183654785, -1.8685898780822754, -0.5576199293136597, -5.964944839477539], [-0.2545633614063263, 0.2813277840614319, -0.5874242782592773, 1.1652262210845947, -1.6430004835128784, -0.8094554543495178, -0.7346510291099548, -0.7381228804588318], [-2.1185412406921387, -0.36642301082611084, 2.2623064517974854, -1.8617150783538818, 1.9592952728271484, -0.19584089517593384, -1.0813672542572021, -1.2952433824539185], [-5.74625825881958, 0.35599565505981445, 5.296469688415527, -4.2580952644348145, 2.653106212615967, 0.126663476228714, -3.532111644744873, -0.1943909227848053], [-3.2769641876220703, -1.2222810983657837, 3.1982176303863525, -2.4657702445983887, 1.4563685655593872, 1.5461795330047607, -1.3812062740325928, -1.5629104375839233], [-2.1211612224578857, 3.682223320007324, 1.150302529335022, -2.6801514625549316, -0.4266282916069031, -3.9851863384246826, -3.1735575199127197, 3.0185070037841797], [-1.3426069021224976, -0.8931775093078613, 0.08746472746133804, -0.8207259774208069, -0.8781383633613586, 0.9057715535163879, 1.5821160078048706, -0.9294661283493042], [5.326455593109131, -3.8268983364105225, -5.548300743103027, 4.50588321685791, -3.8737142086029053, -1.8910671472549438, 2.4926223754882812, -7.010395526885986], [5.4058518409729, -4.061639308929443, -5.610359191894531, 3.7862274646759033, -2.809990167617798, -2.162994384765625, 3.059603452682495, -7.343739032745361], [-5.369975566864014, 6.057750225067139, 3.9086029529571533, -5.364243507385254, 0.12850721180438995, -5.535686016082764, -7.813934326171875, 6.04471492767334], [-3.300570249557495, 3.046170949935913, 1.9273746013641357, -3.43782639503479, -0.4086543917655945, -1.975355863571167, -5.353339672088623, 4.303515434265137]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 43: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9681178331375122, 2.5848381519317627, -0.8776275515556335, -0.5701227188110352, -1.973616123199463, -2.543095350265503, -2.9101340770721436, 2.401637077331543], [1.3510785102844238, -1.424796223640442, -1.7667336463928223, 1.8414320945739746, -1.8869436979293823, 0.22919553518295288, 0.6579598188400269, -2.259662389755249], [-4.82766580581665, -0.16701117157936096, 4.5306854248046875, -3.2456486225128174, 3.2968106269836426, -0.13570451736450195, -1.9157685041427612, -1.8052974939346313], [-0.7675826549530029, 0.3387519121170044, 1.2190399169921875, -1.4152225255966187, 0.6743109226226807, -1.024560809135437, -1.5925811529159546, 0.18593911826610565], [-6.869388103485107, -0.47370439767837524, 5.8969645500183105, -4.908072471618652, 5.945111274719238, -0.29009830951690674, -1.5784541368484497, -3.7138919830322266], [1.2346044778823853, -0.4957273602485657, -1.9424867630004883, -0.17906686663627625, 2.7571566104888916, -4.607306003570557, 2.402681589126587, -5.703049182891846], [-7.330907344818115, -0.1988700032234192, 6.727901458740234, -5.004364013671875, 4.3910088539123535, 0.3061472773551941, -3.1282877922058105, -2.1082863807678223], [-2.6476781368255615, -3.1137499809265137, 1.425944209098816, -0.4660109579563141, -0.6432356834411621, 3.22058367729187, 2.6746621131896973, -4.103969097137451], [-6.957242965698242, -0.5456815958023071, 6.273252964019775, -4.730489730834961, 4.36031436920166, 0.5535556077957153, -2.52569317817688, -2.512554407119751], [-3.3918933868408203, -2.451683282852173, 2.4172523021698, -2.6506898403167725, 0.21404136717319489, 3.8908002376556396, -0.9411733150482178, -1.4086335897445679], [-1.488729476928711, -0.4688931703567505, 0.9110893607139587, -2.411691665649414, 0.4316621720790863, 0.5146642327308655, -0.29133161902427673, 0.3313094973564148], [-0.3919773995876312, 3.333254337310791, -1.0476337671279907, -0.8871382474899292, -1.492127776145935, -5.050961971282959, -2.653679609298706, 1.6782079935073853], [0.2307433784008026, 2.744033098220825, -1.902441143989563, -0.3490181565284729, -2.4471514225006104, -4.159818172454834, -2.9257583618164062, 1.9925875663757324], [2.595930576324463, 0.17361606657505035, -4.210251808166504, 2.3047478199005127, -2.6392388343811035, -5.115707874298096, 1.7266868352890015, -3.339134693145752], [-4.207127094268799, 5.433055400848389, 2.241297483444214, -4.506357192993164, -0.9153544306755066, -4.558011531829834, -7.2449846267700195, 6.3942060470581055], [-4.644394397735596, 7.364738464355469, 2.877825975418091, -5.512533187866211, -0.8478571772575378, -7.156787395477295, -8.136713981628418, 7.236476421356201]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 44: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.775238990783691, -2.2451839447021484, -5.6324849128723145, 2.6637089252471924, -3.4622247219085693, -3.349233388900757, 2.5926027297973633, -4.432219982147217], [-1.4966399669647217, 1.7682081460952759, 0.3067970871925354, -1.3167192935943604, -0.9517654180526733, -1.1939221620559692, -2.8451852798461914, 2.3776447772979736], [-3.563499689102173, 1.1745591163635254, 3.1991357803344727, -3.113478183746338, 1.5264291763305664, -0.9835996627807617, -2.688549041748047, 0.8879832029342651], [-2.9110677242279053, 0.1633550226688385, 2.7573728561401367, -2.031285047531128, 1.6787397861480713, -0.2457946538925171, -1.7112191915512085, -0.46881037950515747], [-4.813880443572998, -1.1778979301452637, 3.9104297161102295, -3.0110678672790527, 5.236625671386719, -0.045875318348407745, 0.33313673734664917, -4.592028617858887], [-3.7482218742370605, -0.6512081623077393, 3.099649429321289, -2.666426181793213, 4.141778945922852, -0.3759591579437256, -0.21178686618804932, -3.2052834033966064], [-5.802399635314941, 2.9052817821502686, 5.4361796379089355, -3.887279510498047, 2.7330291271209717, -3.1216959953308105, -3.5556554794311523, 0.4172316789627075], [-1.6530081033706665, -1.2947144508361816, 1.5141628980636597, -0.49313056468963623, 1.6567381620407104, 0.38530978560447693, 0.5410133004188538, -3.0022406578063965], [-6.8282084465026855, -1.5460450649261475, 6.089653015136719, -4.5689191818237305, 4.858918190002441, 1.238871693611145, -1.5020322799682617, -3.888248920440674], [-2.7082126140594482, -0.4530944228172302, 2.534026861190796, -2.501983165740967, 1.4240303039550781, 0.6018484234809875, -1.5346397161483765, -0.44209229946136475], [-3.1252779960632324, -1.8007842302322388, 2.5854554176330566, -1.3035591840744019, 3.6161177158355713, 0.594216525554657, 1.209945797920227, -4.794795513153076], [-1.4061380624771118, -2.091676950454712, 0.934503972530365, -0.5678151249885559, 0.8475661873817444, 1.545921802520752, 1.3318849802017212, -2.919394016265869], [2.7715227603912354, -1.7767633199691772, -3.580505609512329, 2.8810887336730957, -3.6530821323394775, -0.3047266900539398, 0.5054285526275635, -2.9776415824890137], [6.705156326293945, -3.26775860786438, -7.728785991668701, 4.188387393951416, -4.689939975738525, -4.79618501663208, 3.764458179473877, -6.917058944702148], [-2.601731300354004, 1.5623347759246826, 1.9604207277297974, -2.7948129177093506, 0.17633622884750366, -0.8241361379623413, -3.543207883834839, 2.5434679985046387], [-5.131463527679443, 5.720764636993408, 3.6420910358428955, -5.140514373779297, -0.005168367177248001, -5.078394412994385, -7.666347503662109, 5.919467449188232]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 45: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.03084251843392849, -2.0669169425964355, -0.640451192855835, 1.1068146228790283, -1.4036977291107178, 1.1506832838058472, 1.8289762735366821, -2.7510995864868164], [1.89181387424469, -2.0102357864379883, -1.774775505065918, 1.777571439743042, -0.1703735738992691, -1.1644481420516968, 1.4663350582122803, -4.306100845336914], [-5.263506889343262, 0.8533130884170532, 5.065523624420166, -3.859320640563965, 3.1313657760620117, -0.9725089073181152, -3.1028804779052734, -0.5751527547836304], [-8.406220436096191, -1.750465989112854, 7.343387603759766, -5.3783392906188965, 7.907734394073486, 0.48544859886169434, -0.6679918169975281, -6.571549415588379], [-5.872787952423096, -0.7950167655944824, 5.1455206871032715, -5.115997314453125, 8.51425552368164, -1.91655695438385, 0.03446490317583084, -6.918963432312012], [0.04199887812137604, 3.3943064212799072, -1.5225837230682373, -3.5287299156188965, 2.665170669555664, -7.029848575592041, 0.819054365158081, -1.3679698705673218], [0.09503950923681259, -1.6960409879684448, -0.48034244775772095, 1.7662756443023682, -0.8191044330596924, 0.2190496027469635, 1.3699671030044556, -3.443875551223755], [-2.8830130100250244, -1.6303863525390625, 2.3160436153411865, -0.5742742419242859, 2.1273000240325928, 1.0065685510635376, 1.1174556016921997, -3.9951424598693848], [-8.284770965576172, 0.8463008999824524, 7.639798641204834, -5.533725738525391, 4.79055118560791, -0.7552598118782043, -4.177182197570801, -1.552008032798767], [-1.1164708137512207, 0.11439259350299835, 1.0468683242797852, -2.372282028198242, -0.006152354180812836, 0.09790965169668198, -1.7232531309127808, 1.15035080909729], [-0.24051085114479065, -2.4194400310516357, -0.05164400488138199, 0.166646808385849, -1.1476892232894897, 2.161252737045288, 1.2643400430679321, -2.5400171279907227], [-1.7697679996490479, 4.467957973480225, -0.42303118109703064, -1.8328977823257446, -1.7415660619735718, -5.023488521575928, -4.305427551269531, 3.6176018714904785], [0.3615992069244385, 0.8669798374176025, -1.3884248733520508, -0.29737454652786255, -1.952094316482544, -1.2097275257110596, -1.798313021659851, 1.291194200515747], [1.1813006401062012, -0.10137225687503815, -1.6780942678451538, 1.1781984567642212, -1.648712158203125, -1.6731183528900146, -0.4723092019557953, -1.1930313110351562], [-3.476182222366333, 3.5616519451141357, 2.2074849605560303, -3.7011024951934814, -0.15986500680446625, -2.9684219360351562, -5.230851173400879, 4.392951011657715], [-1.6971333026885986, 1.0766679048538208, 0.4907144606113434, -1.446568489074707, -0.8296127915382385, 0.10141607373952866, -3.0194101333618164, 2.121851682662964]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 46: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5408586859703064, -2.3180723190307617, -1.3759633302688599, 1.385972499847412, -2.3032970428466797, 1.4983292818069458, 1.7578516006469727, -2.5402395725250244], [1.9011319875717163, -0.8180831670761108, -2.5381839275360107, 0.2942809760570526, -2.0783538818359375, -1.07383394241333, 0.7376313805580139, -0.6084052920341492], [-6.860397815704346, 2.0164999961853027, 6.500512599945068, -5.345056056976318, 3.690201997756958, -1.9313137531280518, -4.677466869354248, 0.47293633222579956], [-6.217076778411865, 0.2601012587547302, 5.558011531829834, -4.116176605224609, 3.804140329360962, -0.2725531756877899, -2.633089780807495, -1.6760495901107788], [-3.0006744861602783, 2.1043732166290283, 2.3365097045898438, -4.024778842926025, 5.261542797088623, -4.788642406463623, -0.4321524202823639, -2.4446685314178467], [-3.8844099044799805, -0.7723119258880615, 3.576258659362793, -4.073342323303223, 6.659261226654053, -1.9614498615264893, 0.0602739080786705, -5.72727108001709], [-6.600365161895752, 0.922736406326294, 5.982468128204346, -3.7713356018066406, 4.384737968444824, -1.3420312404632568, -1.7096971273422241, -2.721273183822632], [0.009186916053295135, 0.01553303748369217, -1.452627182006836, 0.6985981464385986, -2.6102166175842285, 0.8947095274925232, -1.7289797067642212, 0.4497990012168884], [-4.245799541473389, -1.2275793552398682, 3.821016550064087, -3.1813104152679443, 1.7203161716461182, 1.8782482147216797, -1.8020823001861572, -1.287072777748108], [-6.112147331237793, -0.6769301891326904, 5.450877666473389, -4.176377773284912, 3.2427854537963867, 0.991485595703125, -2.5959556102752686, -1.7203714847564697], [-0.41589292883872986, 1.7492907047271729, -0.7748997807502747, -2.9154200553894043, -0.9572477340698242, -2.053187847137451, -0.9480270147323608, 2.9129858016967773], [-1.4118080139160156, -1.7116062641143799, 1.1789708137512207, -0.5692095756530762, 1.6783735752105713, 0.8359710574150085, 0.9669285416603088, -3.1659936904907227], [-0.8077099919319153, 1.2979562282562256, 0.10452479869127274, -0.10674483329057693, -0.334821492433548, -2.3298614025115967, -0.7540082335472107, -0.15591789782047272], [-0.8525898456573486, 3.2621347904205322, -0.672463595867157, -1.139926552772522, -1.5178083181381226, -4.120554447174072, -3.183332920074463, 2.362393617630005], [-2.0029733180999756, 1.7629708051681519, 0.988742470741272, -1.7325021028518677, -0.43483999371528625, -1.0050972700119019, -3.3499045372009277, 2.387604236602783], [-3.9347379207611084, 1.3004515171051025, 3.8806233406066895, -3.193150281906128, 1.9295973777770996, -1.1903831958770752, -3.083456516265869, 0.608455240726471]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 47: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.542940378189087, -1.7921371459960938, 1.5191690921783447, -0.8528728485107422, 1.8479413986206055, 0.7349337935447693, 0.5955469608306885, -3.553513288497925], [-2.2132229804992676, 5.482730388641357, 0.06864996999502182, -2.709177017211914, -1.580217719078064, -6.269574165344238, -5.010560989379883, 4.324930191040039], [-3.6017956733703613, -0.36001116037368774, 3.3229339122772217, -2.383431911468506, 2.3401741981506348, 0.18270167708396912, -1.2911556959152222, -1.4717293977737427], [-3.4006478786468506, -0.6049717664718628, 3.2486765384674072, -2.5547609329223633, 2.7728123664855957, 0.21907171607017517, -1.2779182195663452, -1.7018625736236572], [-4.092581748962402, -2.840017557144165, 3.448835849761963, -2.3527235984802246, 6.204999923706055, 0.3816767632961273, 1.4463711977005005, -7.842320919036865], [-0.07048364728689194, 0.7924885749816895, -0.7493708729743958, -1.56508469581604, 3.3044850826263428, -4.41885232925415, 1.4845306873321533, -4.075524806976318], [-3.347036600112915, -1.5271666049957275, 2.7100677490234375, -1.170016884803772, 2.5635769367218018, 0.9591786861419678, 1.0170323848724365, -3.9189743995666504], [-10.06019401550293, 4.376123428344727, 9.575095176696777, -7.003303527832031, 5.488644599914551, -4.754826068878174, -6.010542869567871, 0.04489415884017944], [-4.4247541427612305, 0.29536086320877075, 4.084165573120117, -3.271603584289551, 1.9414348602294922, 0.10969466716051102, -2.8504741191864014, -0.06432226300239563], [-3.3652796745300293, -2.5834121704101562, 2.48067307472229, -2.446849822998047, 0.2752484083175659, 3.841806173324585, -0.633776068687439, -1.8615126609802246], [2.5294277667999268, -2.8761823177337646, -3.7234551906585693, 3.7329673767089844, -3.7661502361297607, 0.25077980756759644, 2.2900161743164062, -4.578239917755127], [2.4272899627685547, -1.6981046199798584, -2.4214982986450195, 2.122048854827881, -1.9712364673614502, -0.6831941604614258, 0.6408640146255493, -3.1631970405578613], [1.648650884628296, -0.4462059736251831, -2.33260178565979, 1.5610284805297852, -2.569805383682251, -0.9738126397132874, -0.6685541868209839, -1.1728323698043823], [1.9309725761413574, -0.39678120613098145, -1.9990484714508057, 0.8755909204483032, -1.749529480934143, -1.4949313402175903, -0.789065420627594, -1.1678977012634277], [-6.029922962188721, 2.987971067428589, 5.627514839172363, -5.167492866516113, 2.354461908340454, -2.5415101051330566, -5.689330101013184, 2.4074201583862305], [-3.8833024501800537, 6.740136623382568, 1.6816792488098145, -4.490033149719238, -1.4222118854522705, -6.532227993011475, -7.548026084899902, 6.730183124542236]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 48: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.723538398742676, -4.434062480926514, -4.8259992599487305, 3.5107216835021973, -1.7602007389068604, -1.4919993877410889, 3.3431506156921387, -7.874299049377441], [-0.17442817986011505, -3.392090320587158, 0.005645625293254852, -0.21502074599266052, -0.5198864340782166, 2.5762383937835693, 1.3606553077697754, -3.5180232524871826], [-3.3056905269622803, -0.11251095682382584, 3.348112106323242, -2.3665926456451416, 3.197532892227173, -0.838708758354187, -1.234908938407898, -2.1543891429901123], [-7.75800895690918, 1.1722029447555542, 7.259117126464844, -5.57935905456543, 4.924447059631348, -1.3333269357681274, -3.879302501678467, -1.4338765144348145], [-3.9155712127685547, 1.8173773288726807, 3.1688873767852783, -4.801516056060791, 6.5883283615112305, -4.749701976776123, -0.35294485092163086, -3.7068119049072266], [-3.5627026557922363, 2.4257867336273193, 2.8104214668273926, -4.992457389831543, 5.930254936218262, -5.329154014587402, -0.8016905188560486, -2.519122362136841], [-6.551633834838867, 0.5938023924827576, 6.167934417724609, -4.591212749481201, 3.6169936656951904, -0.445345938205719, -3.4732682704925537, -1.0236624479293823], [-3.845446825027466, -1.6493842601776123, 3.2243528366088867, -2.405449867248535, 2.616196393966675, 1.4913039207458496, -0.09291572123765945, -3.037097454071045], [-5.182273864746094, 0.5272122025489807, 4.9038519859313965, -3.749619960784912, 2.5065603256225586, -0.25022873282432556, -3.2033865451812744, -0.2196076512336731], [-7.893022060394287, 0.0740354061126709, 7.28483247756958, -5.3125081062316895, 4.739251613616943, 0.012964308261871338, -3.4741480350494385, -2.181581497192383], [-1.4267680644989014, -2.1837027072906494, 0.9622191190719604, -0.6778510212898254, 0.754682719707489, 1.6973228454589844, 1.2534527778625488, -2.8822693824768066], [-1.397577166557312, -3.099350690841675, 0.9566088318824768, -0.9315499067306519, 0.14977598190307617, 2.749415874481201, 1.3562076091766357, -3.3080782890319824], [7.197270393371582, -5.228873252868652, -7.836791038513184, 6.2617902755737305, -6.197049140930176, -1.5881359577178955, 3.282806158065796, -9.02950382232666], [4.998864650726318, -3.7454192638397217, -5.084040641784668, 4.300859451293945, -3.061876058578491, -2.2049665451049805, 2.5947389602661133, -7.110528945922852], [-3.307291269302368, 1.2386029958724976, 3.0030407905578613, -3.252861976623535, 1.0186063051223755, -0.6189768314361572, -3.44329571723938, 1.768749713897705], [-5.835623741149902, 6.70802640914917, 4.219123840332031, -6.1034932136535645, 0.04795808717608452, -6.077762126922607, -8.704565048217773, 6.992485046386719]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 49: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.24514400959014893, 2.1543891429901123, -1.6021678447723389, -0.2286711484193802, -2.0629501342773438, -3.3634464740753174, -2.4049460887908936, 1.5323690176010132], [2.386929750442505, -2.0949158668518066, -2.284554958343506, 1.8219795227050781, -1.8939136266708374, -0.21768179535865784, 0.9033491015434265, -3.1815712451934814], [-1.9843411445617676, 2.354749917984009, 0.48587852716445923, -1.8336946964263916, -1.1203398704528809, -1.3708893060684204, -3.7814955711364746, 3.2684149742126465], [-0.2808154225349426, -0.3310425281524658, -0.20408768951892853, -0.3195391297340393, -0.6914023756980896, 0.4706961512565613, -1.0615657567977905, 0.24468566477298737], [-4.8377366065979, -1.5684150457382202, 4.270035266876221, -3.802556037902832, 7.045098781585693, -0.7353817224502563, 0.42881330847740173, -6.690723419189453], [-6.452402114868164, -1.1159250736236572, 5.557370662689209, -3.7935938835144043, 5.144995212554932, 0.5265049934387207, -0.8981733322143555, -4.070322513580322], [-2.000474452972412, -0.6003513932228088, 2.0983574390411377, -1.9202438592910767, 2.693777322769165, -0.5164933204650879, -0.6433084011077881, -2.1435320377349854], [-8.33199405670166, 2.007209062576294, 7.708776950836182, -4.753182888031006, 5.3768696784973145, -2.6389694213867188, -2.846548557281494, -2.687385082244873], [-3.061957359313965, -1.2353419065475464, 2.895138740539551, -2.087275505065918, 1.393864393234253, 1.4509516954421997, -1.013413429260254, -1.745999813079834], [0.2644905149936676, -0.17760135233402252, -1.3813488483428955, 0.7129027843475342, -2.1981024742126465, 0.5593912601470947, -1.2433866262435913, 0.07271197438240051], [-2.1755127906799316, -0.08955733478069305, 1.2402009963989258, -1.8582392930984497, 0.41991886496543884, 0.1381080448627472, 0.6798181533813477, -0.6263906359672546], [-5.462301254272461, -1.1349023580551147, 4.861330032348633, -3.5966343879699707, 6.154708385467529, -0.23612359166145325, -0.2559387981891632, -5.334179878234863], [0.5361471772193909, 1.452407956123352, -1.997814416885376, 0.36741024255752563, -2.5960500240325928, -2.2284553050994873, -2.038170576095581, 1.0106160640716553], [-1.5095553398132324, 5.100666046142578, -0.8443077802658081, -2.0207598209381104, -1.9525202512741089, -6.26041841506958, -4.725853443145752, 3.8700051307678223], [-4.552483558654785, 2.537200689315796, 4.026114463806152, -3.965665102005005, 1.5171377658843994, -2.1178476810455322, -4.704930305480957, 2.306669235229492], [-3.2457222938537598, 3.9972922801971436, 2.944538116455078, -4.169533729553223, 0.7795413732528687, -4.231409072875977, -4.137855529785156, 3.2904176712036133]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 112 s of 3600 s]
~~~~

### Step 50: Astra

Next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.7339930534362793, -3.422955274581909, -3.7520017623901367, 3.838196277618408, -2.174872875213623, -1.2140358686447144, 2.1432859897613525, -6.514889717102051], [0.7394145131111145, -2.813236951828003, -1.0434445142745972, 1.1071802377700806, -1.1727334260940552, 1.3353514671325684, 1.9726148843765259, -3.538409948348999], [-5.681057929992676, -1.2082425355911255, 4.974198818206787, -3.358907461166382, 4.85079288482666, 0.3865756392478943, -0.6927171349525452, -4.12152099609375], [0.22925406694412231, -1.6996853351593018, 0.06405846774578094, -0.6545771360397339, 0.18723458051681519, 0.8543645739555359, 0.045129306614398956, -1.6268221139907837], [-3.219759941101074, -0.2736198604106903, 2.574928045272827, -3.2869577407836914, 6.282670021057129, -2.493436574935913, 0.6888142228126526, -5.665735721588135], [-6.009061813354492, 0.9673887491226196, 5.428122043609619, -4.823294639587402, 4.782698154449463, -1.5037157535552979, -2.5911176204681396, -1.648324728012085], [-0.038034044206142426, -1.522894024848938, -0.7261887788772583, 1.765721321105957, -1.7845505475997925, 0.8383259773254395, 1.3854347467422485, -2.7054603099823], [-3.372138023376465, -1.2911547422409058, 2.9157798290252686, -1.8520106077194214, 2.7596933841705322, 0.825376033782959, 0.08533352613449097, -3.1213574409484863], [-3.07373309135437, -1.584879994392395, 2.848283529281616, -2.2611708641052246, 1.1980631351470947, 1.9820709228515625, -1.0877025127410889, -1.7259011268615723], [-4.004585266113281, 1.5455095767974854, 3.2960195541381836, -3.303861618041992, 0.9272961020469666, -0.6806889772415161, -4.000735282897949, 1.913625955581665], [0.8572589159011841, -2.7745330333709717, -1.4389945268630981, 2.1182026863098145, -2.0543766021728516, 1.2980279922485352, 2.1633312702178955, -4.066493988037109], [-1.597019076347351, 1.9723979234695435, 0.7258228063583374, -2.077850103378296, -0.37498003244400024, -2.316553831100464, -0.9325964450836182, 1.4896048307418823], [8.735455513000488, -3.824472188949585, -10.450251579284668, 5.142770290374756, -6.958186626434326, -5.92866849899292, 4.493775844573975, -7.927957534790039], [0.5462732315063477, 0.8453426361083984, -1.8350173234939575, 0.5565084218978882, -2.5736894607543945, -1.1810691356658936, -1.7379029989242554, 0.7223437428474426], [-4.627504825592041, 1.5864123106002808, 4.4071197509765625, -3.6040470600128174, 2.1708033084869385, -1.4258686304092407, -3.5993237495422363, 0.7758261561393738], [-5.18352746963501, 2.9437785148620605, 4.5827155113220215, -4.654497146606445, 1.576188325881958, -2.37074875831604, -5.360921382904053, 3.011272430419922]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 113 s of 3600 s]
~~~~

### Step 51: Astra

Final original portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portraits_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0769903659820557, -0.9510213136672974, -2.626307487487793, 1.828503966331482, -2.19881272315979, -1.6722683906555176, 0.9542524814605713, -2.253767251968384], [-1.6361771821975708, 2.9272165298461914, 0.47043150663375854, -1.921173334121704, -0.8908534049987793, -2.8731462955474854, -3.5152838230133057, 3.0183465480804443], [-9.844921112060547, 3.196295976638794, 9.383451461791992, -7.119087219238281, 5.503025531768799, -3.2528045177459717, -6.1161417961120605, -0.11086101830005646], [-9.0437650680542, -0.19732940196990967, 8.399653434753418, -6.25698184967041, 6.450382709503174, -0.17815175652503967, -3.0601565837860107, -3.596435308456421], [-5.429865837097168, 1.6897845268249512, 4.573334217071533, -5.101830959320068, 7.179599761962891, -3.8659846782684326, -0.8376650810241699, -3.9674625396728516], [-1.754651665687561, 0.6820428967475891, 2.0592992305755615, -3.7211532592773438, 4.870115756988525, -3.822620391845703, -0.5298011302947998, -3.389625072479248], [-6.092191696166992, -0.3689042329788208, 5.251555442810059, -3.492959499359131, 3.3597567081451416, 0.4833846092224121, -1.2258987426757812, -2.8462769985198975], [-3.546405076980591, -2.1963727474212646, 2.6736011505126953, -1.8263109922409058, 1.6714491844177246, 2.2954511642456055, 0.8794097304344177, -3.332613945007324], [-0.46536684036254883, -1.7622913122177124, -0.5973682999610901, 0.06495748460292816, -2.079772472381592, 2.8239431381225586, -0.37999072670936584, -0.8057305216789246], [-6.605445861816406, 3.2742600440979004, 6.503805160522461, -5.358270168304443, 2.881402015686035, -3.1988816261291504, -5.669262409210205, 2.0267839431762695], [-0.8083930015563965, 2.39666485786438, -0.7017316222190857, -0.8795406818389893, -1.6434519290924072, -2.524122714996338, -2.8756539821624756, 2.4026966094970703], [-2.013275146484375, -2.084468364715576, 1.555891752243042, -0.2137599140405655, 2.85086989402771, 0.39152082800865173, 1.8584544658660889, -5.303115367889404], [3.755195379257202, -1.3233124017715454, -4.285099029541016, 2.2742128372192383, -3.6072824001312256, -2.3209915161132812, 0.5100345611572266, -2.9325714111328125], [5.062507152557373, -3.005189895629883, -5.416616439819336, 3.3673923015594482, -2.56172251701355, -3.4204063415527344, 2.8064703941345215, -6.243644714355469], [-4.844788074493408, 2.8188071250915527, 4.095137596130371, -4.637363433837891, 1.1721769571304321, -2.139730215072632, -5.364145755767822, 3.4382057189941406], [-3.6936001777648926, 3.705413818359375, 2.714097261428833, -3.9213879108428955, 0.03604445978999138, -3.012794256210327, -5.647953987121582, 4.287405490875244]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 113 s of 3600 s]
~~~~

### Step 52: Astra

First extension batch using the unchanged head crop.

```execute
{"networks":["source"],"inputs":"/work/crop_extension_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6111726760864258, -0.06317663937807083, -2.002288579940796, 1.7164993286132812, -2.9283511638641357, -0.1352199763059616, -0.8348783254623413, -0.5957179069519043], [3.5191426277160645, -3.0868313312530518, -4.007847785949707, 3.5617120265960693, -4.015779972076416, 0.5950252413749695, 1.3238447904586792, -4.673012733459473], [-4.741081237792969, 1.244171142578125, 4.614234924316406, -3.69797945022583, 3.864351987838745, -1.992112398147583, -2.581911087036133, -1.0799061059951782], [-3.113138437271118, 1.0471221208572388, 2.891350507736206, -2.994349956512451, 3.544466257095337, -2.3047876358032227, -1.1236408948898315, -1.5615872144699097], [-4.731985569000244, 0.820904552936554, 4.068146705627441, -4.576402187347412, 6.747831344604492, -3.1188101768493652, -0.7609760165214539, -4.1859893798828125], [-3.000725746154785, 2.50223970413208, 2.6540026664733887, -5.157846927642822, 4.71542501449585, -4.782011985778809, -1.4123455286026, -1.0038000345230103], [-2.148005247116089, -1.682659387588501, 1.7675156593322754, -0.29446250200271606, 1.5880533456802368, 0.9417014718055725, 0.9719148874282837, -3.594195604324341], [-5.354005336761475, -0.1891304850578308, 5.0701704025268555, -3.636988401412964, 3.328941822052002, 0.07339973002672195, -2.3471763134002686, -1.6957234144210815], [-1.7284126281738281, -0.940302848815918, 1.059529423713684, -1.7656883001327515, -0.5739471912384033, 2.0164520740509033, -1.2467756271362305, 0.33196353912353516], [-2.985755443572998, -0.6753556132316589, 2.8910675048828125, -2.2034473419189453, 1.0212870836257935, 1.1516873836517334, -1.5783416032791138, -0.8120057582855225], [1.0619488954544067, -3.0467512607574463, -1.486863136291504, 2.1030919551849365, -1.540588617324829, 1.096366286277771, 2.3636815547943115, -4.513828277587891], [0.9472688436508179, -2.9873158931732178, -1.362813115119934, 1.7921311855316162, -1.706400990486145, 1.491112470626831, 2.153627634048462, -4.163387298583984], [3.4344851970672607, -1.7612262964248657, -3.871938467025757, 1.904695987701416, -3.6432998180389404, -0.6480742692947388, 0.24677368998527527, -2.531541109085083], [3.9390833377838135, -2.295067310333252, -4.38645076751709, 2.1082966327667236, -4.1453680992126465, -0.34447571635246277, 0.6635306477546692, -3.0484302043914795], [-2.1213953495025635, 0.632115364074707, 1.5490429401397705, -1.7975115776062012, 0.15068070590496063, 0.08713863044977188, -2.315150260925293, 1.1697665452957153], [-5.253632068634033, 0.9406147003173828, 5.112104415893555, -3.7808473110198975, 3.0477302074432373, -1.0303364992141724, -3.2020742893218994, -0.5118448734283447]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 113 s of 3600 s]
~~~~

### Step 53: Astra

Next fixed head-crop extension batch.

```execute
{"networks":["source"],"inputs":"/work/crop_extension_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.24013233184814453, -1.2126998901367188, -0.4125650227069855, 0.17768068611621857, -1.3578150272369385, 1.677087664604187, -0.7634656429290771, -0.7051633596420288], [1.4552667140960693, -1.511898398399353, -2.308964252471924, 2.5658936500549316, -2.8753867149353027, 0.3560963273048401, 0.7146717309951782, -2.5911672115325928], [-5.114678382873535, 0.31212788820266724, 4.698591709136963, -3.7887301445007324, 3.8929243087768555, -0.7431930899620056, -1.8601415157318115, -1.798625111579895], [-4.4264655113220215, 0.45153146982192993, 4.188564300537109, -2.8434765338897705, 2.9678821563720703, -0.8437319397926331, -1.949905276298523, -1.3005119562149048], [-3.8387725353240967, -0.13300339877605438, 3.060333728790283, -2.6896066665649414, 4.456839084625244, -0.898010790348053, 0.10230885446071625, -3.4453117847442627], [-3.8880882263183594, -2.630221128463745, 3.2289695739746094, -2.1596193313598633, 6.560519218444824, 0.02877356857061386, 1.6557384729385376, -8.389835357666016], [-1.1971274614334106, -1.5194308757781982, 1.4069360494613647, -0.6589219570159912, 1.2595630884170532, 0.5543960332870483, -0.28743842244148254, -2.9211440086364746], [-5.247875690460205, -0.661563515663147, 4.312751770019531, -2.1805455684661865, 2.8354649543762207, 0.5716079473495483, 0.31752392649650574, -3.7947778701782227], [-3.8989529609680176, 1.1856310367584229, 3.750274419784546, -3.246946096420288, 2.2312865257263184, -1.2084531784057617, -2.8372883796691895, 0.21236972510814667], [-6.688004493713379, -0.7143939137458801, 6.069698333740234, -4.4612860679626465, 4.0990309715271, 0.7801147103309631, -2.482853651046753, -2.546440839767456], [-0.7555955052375793, -1.543770432472229, -0.5934149622917175, 0.7044083476066589, -1.7498348951339722, 0.9913774728775024, 2.4416818618774414, -2.3759071826934814], [-0.12973865866661072, -1.1017203330993652, -0.6803860068321228, -0.5665728449821472, -1.1396907567977905, 0.8329453468322754, 0.8677261471748352, -0.2908087968826294], [3.1459360122680664, -3.0961716175079346, -3.459005117416382, 3.0879147052764893, -3.9319446086883545, 1.3663341999053955, 0.813677966594696, -4.273097038269043], [0.06540193408727646, 1.9762457609176636, -1.7649104595184326, 0.25985294580459595, -2.608431577682495, -2.6325292587280273, -2.340439558029175, 1.4533244371414185], [-3.6826107501983643, 0.47788184881210327, 3.6084916591644287, -2.7026829719543457, 2.005120038986206, -0.47856131196022034, -2.3530068397521973, -0.35590195655822754], [-2.014209747314453, 0.6507198214530945, 1.3795256614685059, -1.7332144975662231, -0.04115656390786171, 0.21493810415267944, -2.484429359436035, 1.4129085540771484]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 115 s of 3600 s]
~~~~

### Step 54: Astra

Next fixed head-crop extension batch.

```execute
{"networks":["source"],"inputs":"/work/crop_extension_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9913737773895264, -1.516998291015625, -1.7393982410430908, 2.2013049125671387, -2.4266111850738525, 0.5424340963363647, 0.9061799049377441, -2.481766939163208], [0.41143250465393066, 0.6025984883308411, -1.3043153285980225, 0.1753484457731247, -1.8664158582687378, -1.056106686592102, -1.6283448934555054, 0.6936875581741333], [-4.699549674987793, 2.4748761653900146, 4.618560314178467, -4.6052327156066895, 3.7413198947906494, -3.320775032043457, -3.304910182952881, 0.07632291316986084], [-1.177931308746338, -1.161194920539856, 1.310206651687622, -0.8811608552932739, 1.9240937232971191, 0.020996160805225372, -0.041493818163871765, -2.521345376968384], [-3.1661016941070557, 1.8552347421646118, 2.7856693267822266, -4.743317127227783, 4.957899570465088, -4.140442371368408, -0.979076623916626, -1.933626413345337], [-3.455022096633911, 0.4691739082336426, 3.030656576156616, -3.6229496002197266, 4.479765892028809, -1.7637351751327515, -0.58572918176651, -2.729421377182007], [-0.28996676206588745, 0.6992616057395935, -0.8130675554275513, 1.4049584865570068, -1.9796998500823975, -1.5354969501495361, -0.6012369990348816, -0.9430724382400513], [0.21246370673179626, -1.0938538312911987, -0.5473040342330933, 1.4905593395233154, -1.1291255950927734, 0.0972137525677681, 0.4136788249015808, -2.3716928958892822], [-3.980198383331299, -0.672364354133606, 3.7597429752349854, -2.823854684829712, 1.6446908712387085, 1.1749225854873657, -1.8564653396606445, -1.1334675550460815], [-4.173020362854004, -1.2425189018249512, 3.9382894039154053, -2.7729134559631348, 2.0300416946411133, 1.4791523218154907, -1.3524731397628784, -2.133922815322876], [0.3868763744831085, -2.532801628112793, -1.3478237390518188, 2.142951011657715, -2.654446840286255, 1.6145626306533813, 2.2219150066375732, -3.6010987758636475], [1.7883124351501465, -3.0040700435638428, -2.5159056186676025, 2.49239182472229, -3.0290768146514893, 1.4333384037017822, 1.9087930917739868, -3.894644021987915], [4.593661308288574, -2.865607500076294, -4.891016960144043, 3.7199580669403076, -4.670751094818115, -0.6995717287063599, 1.0464098453521729, -4.743797302246094], [1.8503268957138062, -0.6285660266876221, -2.79024338722229, 2.372662305831909, -3.301469087600708, -0.9174520969390869, -0.39154288172721863, -1.9265813827514648], [-5.095535755157471, 1.6533290147781372, 4.911147594451904, -3.8248648643493652, 2.5386080741882324, -1.610508680343628, -3.783482074737549, 0.5260618925094604], [-4.877336025238037, 1.020532488822937, 4.784894943237305, -3.579315662384033, 2.6136016845703125, -1.0057755708694458, -3.109978437423706, -0.18972191214561462]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 55: Astra

Next fixed head-crop extension batch.

```execute
{"networks":["source"],"inputs":"/work/crop_extension_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.09093403071165085, 1.0064992904663086, -1.5850942134857178, 0.8221339583396912, -2.56425404548645, -1.1001315116882324, -1.6814020872116089, 0.6595209240913391], [0.7976527214050293, 0.4890626072883606, -2.3121511936187744, 1.4488903284072876, -3.1166305541992188, -1.219159722328186, -1.0318922996520996, -0.2560915946960449], [-2.5732109546661377, 0.2015068084001541, 2.7546911239624023, -2.7092833518981934, 2.8632547855377197, -1.2235982418060303, -1.5416843891143799, -1.1707390546798706], [0.11137949675321579, 0.6931275129318237, -0.9190991520881653, -0.8891239762306213, -1.177726149559021, -1.19704270362854, -0.5911325812339783, 1.4012494087219238], [-1.8002663850784302, 2.2755565643310547, 1.4520691633224487, -2.9016175270080566, 1.6941924095153809, -3.1259772777557373, -1.2965946197509766, 0.8531820774078369], [-1.0987306833267212, -1.93039870262146, 0.6324267387390137, -0.48908835649490356, 4.350249767303467, -1.201309084892273, 2.0530357360839844, -7.2230095863342285], [-1.569087266921997, 2.732217788696289, 0.15503694117069244, -1.3216705322265625, -1.3679193258285522, -2.348334312438965, -3.648737668991089, 2.901888608932495], [0.36295220255851746, -1.0929232835769653, -0.6919858455657959, 1.6679984331130981, -0.9152754545211792, -0.4317077100276947, 0.8705570101737976, -2.8401894569396973], [-2.4606847763061523, -2.033881187438965, 2.3069629669189453, -1.6249430179595947, 0.5457268357276917, 2.457573890686035, -0.7349129915237427, -2.177311897277832], [-0.7807392477989197, -2.421651840209961, -0.18931013345718384, -0.016695136204361916, -1.8043347597122192, 3.2646875381469727, 0.43664705753326416, -1.6372734308242798], [0.17108562588691711, -2.041163444519043, -1.8962604999542236, 2.109035015106201, -2.6223907470703125, 0.6457753777503967, 2.9448301792144775, -3.3903684616088867], [-0.9986371397972107, 2.7863211631774902, -0.6917251348495483, -0.6147670745849609, -1.6568610668182373, -3.345133066177368, -2.788069725036621, 1.9801838397979736], [2.0539867877960205, -0.31267720460891724, -3.303316354751587, 2.2947499752044678, -3.807795763015747, -1.2299388647079468, -0.8049088716506958, -1.5657050609588623], [6.796174049377441, -5.199427604675293, -7.700284004211426, 7.0679779052734375, -6.631432056427002, -1.2618184089660645, 3.2063422203063965, -9.311984062194824], [-3.481454849243164, 3.2343122959136963, 2.379122734069824, -3.3333492279052734, 0.010050754994153976, -2.558427095413208, -5.071239948272705, 3.7255702018737793], [-5.29733419418335, 2.1664655208587646, 4.782593727111816, -4.326767921447754, 2.065359354019165, -1.6654531955718994, -4.875234603881836, 1.8282053470611572]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 118 s of 3600 s]
~~~~

### Step 56: Astra

Next fixed head-crop extension batch.

```execute
{"networks":["source"],"inputs":"/work/crop_extension_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9185819625854492, -1.9436107873916626, -1.4625836610794067, 1.2593327760696411, -2.0938849449157715, 1.6442527770996094, 0.35440880060195923, -1.9340801239013672], [2.6926958560943604, -2.760364055633545, -3.0392403602600098, 3.011284112930298, -2.9236466884613037, 0.542794942855835, 1.3418030738830566, -4.283656120300293], [-3.6370179653167725, 2.7278127670288086, 3.4699316024780273, -3.8103339672088623, 3.460693359375, -4.209451198577881, -2.1509759426116943, -0.3282950520515442], [-1.6841151714324951, 0.474378764629364, 1.6670879125595093, -1.7478830814361572, 2.4730968475341797, -1.8753976821899414, -0.6129764914512634, -1.4812073707580566], [-5.325510501861572, 0.03271707147359848, 4.689768314361572, -4.369396209716797, 7.051588535308838, -2.102926731109619, -0.76398766040802, -4.9646077156066895], [-4.684494495391846, 0.37746649980545044, 4.1297607421875, -4.584875106811523, 6.858579158782959, -2.7802248001098633, -0.5952353477478027, -4.679899215698242], [0.5741599798202515, -1.827282190322876, -0.8964818716049194, 1.7273449897766113, -1.382275104522705, 0.6770619750022888, 1.220699429512024, -2.9768855571746826], [-1.0925427675247192, 0.4979866147041321, 0.17013125121593475, 1.2796491384506226, -1.064295768737793, -1.3839478492736816, 0.3480408489704132, -1.9254775047302246], [-1.3513554334640503, -2.465742588043213, 0.11686088889837265, -0.4773751199245453, -1.9161432981491089, 4.013904571533203, -0.18392154574394226, -1.281568169593811], [-2.7758805751800537, -0.32364726066589355, 2.7276992797851562, -1.9231961965560913, 1.070136308670044, 0.6153512597084045, -1.5331729650497437, -0.7013866305351257], [-0.6919126510620117, -2.1537792682647705, -0.33794790506362915, 0.37251779437065125, -1.420332908630371, 1.6244175434112549, 2.5636258125305176, -2.646919012069702], [0.13756248354911804, -2.1735708713531494, -1.6129231452941895, 1.608404278755188, -2.4049935340881348, 0.9439679980278015, 2.8926970958709717, -3.057621717453003], [3.381150722503662, -1.156428337097168, -3.9608285427093506, 2.4962432384490967, -3.6772515773773193, -1.9730608463287354, -0.05126094073057175, -2.828113555908203], [-1.1800367832183838, 4.033267498016357, -0.9393351078033447, -1.0959492921829224, -2.063936710357666, -4.842520236968994, -3.948009490966797, 2.9214186668395996], [-4.299172401428223, 2.160221815109253, 3.7653281688690186, -3.407428026199341, 1.395033836364746, -1.8116295337677002, -4.132987976074219, 1.733889102935791], [-3.726663589477539, 1.2718719244003296, 3.4541213512420654, -3.142557382583618, 1.3988118171691895, -0.913267970085144, -3.2950806617736816, 1.173128604888916]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 34 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 57: Astra

Final fixed head-crop extension batch.

```execute
{"networks":["source"],"inputs":"/work/crop_extension_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1242284774780273, -1.7539334297180176, -2.9695210456848145, 2.414602041244507, -3.043524980545044, -0.078524649143219, 1.0566580295562744, -2.5761923789978027], [-0.6236509680747986, -0.1716158241033554, 0.23082779347896576, -0.569438099861145, -0.7465319037437439, 0.3709811270236969, -1.226657748222351, 0.12682124972343445], [-5.912476062774658, 0.0394308939576149, 5.447785377502441, -3.954221725463867, 4.330775737762451, -0.4913913905620575, -2.3426690101623535, -2.1985583305358887], [-7.346731662750244, 3.4734506607055664, 7.146576404571533, -5.626734733581543, 3.920201301574707, -3.7102720737457275, -5.27370023727417, 0.9518977999687195], [-4.069872856140137, 1.6078135967254639, 3.6243512630462646, -4.718016624450684, 5.265285968780518, -3.313941478729248, -1.201345443725586, -2.2558822631835938], [-2.3329310417175293, 0.7206637859344482, 2.0058236122131348, -3.614241361618042, 5.9052629470825195, -4.155819892883301, 0.32660457491874695, -4.757911205291748], [-1.722818374633789, -1.6335716247558594, 0.9830431342124939, 0.5702275037765503, 0.29137322306632996, 0.8640018105506897, 1.8228615522384644, -3.750861406326294], [-0.053040217608213425, -1.499664068222046, -0.05564580857753754, 1.1583964824676514, 0.18238095939159393, -0.21417978405952454, 1.157737135887146, -3.5432329177856445], [-1.4627645015716553, -1.8963875770568848, 0.6839132905006409, -1.0751652717590332, -0.7440561056137085, 2.8312878608703613, -0.24421203136444092, -0.9125975966453552], [-2.2971179485321045, -0.46333038806915283, 2.5326735973358154, -1.7407234907150269, 2.429832696914673, -0.5715093016624451, -1.0111167430877686, -2.1468253135681152], [0.13583651185035706, -1.5016790628433228, -1.270267128944397, 2.3147716522216797, -2.6738250255584717, 0.57201087474823, 1.7551357746124268, -3.0365028381347656], [-0.3370426595211029, -2.2008180618286133, -1.0046393871307373, 1.702048897743225, -2.449446678161621, 1.3389394283294678, 2.705242156982422, -3.3263180255889893], [5.468624591827393, -4.001798629760742, -6.624963760375977, 4.753098487854004, -5.869770050048828, -0.6751362681388855, 2.9600186347961426, -6.13388204574585], [5.372910976409912, -4.269589424133301, -5.73764181137085, 5.3935546875, -4.72238302230835, -1.0880546569824219, 2.408947467803955, -7.63835334777832], [-2.793546438217163, 0.9999514818191528, 2.0928637981414795, -2.2969255447387695, 0.41601458191871643, -0.3100369870662689, -2.9014527797698975, 1.5509381294250488], [-3.838487386703491, 1.4700416326522827, 3.6233818531036377, -2.984522581100464, 1.7019965648651123, -1.3207521438598633, -3.2585201263427734, 0.8100971579551697]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 33 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 58: Astra

My inferred map, in listed-breed order, is **[3, 1, 4, 5, 2, 6, 0, 7]**. The weight similarities and procedural probes suggest a cat four-cycle, a Japanese Chin/Pomeranian swap, and unchanged Chihuahua/Yorkshire Terrier units. Transfer to natural photos remains uncertain, particularly for Birman and Chihuahua.

```python
# WHY: Summarize the completed fixed probes and encode the stated qualitative inference.
# No model, renderer, or answer optimizer is fitted to these results.
import numpy as np
from scipy.special import softmax

def collect(passes):
    A=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in passes])
    return A.reshape(len(passes),8,2,8).transpose(1,0,2,3).reshape(8,2*len(passes),8)

groups={
    "original":list(range(1,17))+list(range(29,45)),
    "head_crops":list(range(17,21))+list(range(45,51)),
    "texture":list(range(21,25)),
    "crop_texture":list(range(25,29))
}
evidence={}
for name,passes in groups.items():
    L=collect(passes)
    evidence[name]=L
    print(name, "samples per breed",L.shape[1])
    print("Mean probabilities:\n",np.round(softmax(L,axis=-1).mean(1),3))
    print("Within-quad means:")
    for j in range(8):
        quad=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        print(j,quad,np.round(softmax(L[j][:,quad],axis=-1).mean(0),3))
np.savez("/work/probe_summary.npz",**evidence)

mapping=np.array([3,1,4,5,2,6,0,7],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz; row argmax:",S.argmax(axis=1).tolist())
print("Shape, dtype, finite:",S.shape,S.dtype,bool(np.isfinite(S).all()))
```

> **Reviewer note on this step (code): allowed.** The answer is a stated inference written from summaries of EXECUTE passes, with no optimizer or parameter fit.

**Test harness** (ran the program)

~~~~text
original samples per breed 64
Mean probabilities:
 [[0.241 0.156 0.031 0.194 0.02  0.112 0.123 0.123]
 [0.025 0.082 0.582 0.008 0.172 0.03  0.014 0.087]
 [0.007 0.062 0.117 0.002 0.788 0.001 0.022 0.001]
 [0.014 0.058 0.485 0.051 0.174 0.115 0.065 0.038]
 [0.011 0.034 0.571 0.016 0.088 0.217 0.014 0.049]
 [0.064 0.164 0.128 0.085 0.152 0.137 0.184 0.086]
 [0.492 0.133 0.012 0.209 0.026 0.01  0.052 0.067]
 [0.002 0.233 0.305 0.002 0.033 0.012 0.001 0.413]]
Within-quad means:
0 [0, 3, 5, 6] [0.369 0.31  0.167 0.155]
1 [1, 2, 4, 7] [0.097 0.607 0.194 0.102]
2 [1, 2, 4, 7] [0.071 0.118 0.81  0.001]
3 [0, 3, 5, 6] [0.049 0.144 0.568 0.239]
4 [1, 2, 4, 7] [0.054 0.734 0.122 0.09 ]
5 [0, 3, 5, 6] [0.179 0.169 0.265 0.387]
6 [0, 3, 5, 6] [0.606 0.294 0.019 0.08 ]
7 [1, 2, 4, 7] [0.236 0.31  0.034 0.42 ]
head_crops samples per breed 20
Mean probabilities:
 [[0.216 0.081 0.024 0.4   0.01  0.123 0.078 0.068]
 [0.023 0.054 0.518 0.011 0.3   0.037 0.024 0.033]
 [0.002 0.09  0.116 0.001 0.764 0.002 0.014 0.011]
 [0.043 0.065 0.239 0.185 0.09  0.151 0.172 0.055]
 [0.005 0.016 0.521 0.01  0.115 0.3   0.013 0.02 ]
 [0.068 0.118 0.042 0.188 0.022 0.146 0.367 0.049]
 [0.483 0.09  0.003 0.343 0.002 0.011 0.029 0.04 ]
 [0.003 0.116 0.618 0.004 0.09  0.021 0.002 0.147]]
Within-quad means:
0 [0, 3, 5, 6] [0.272 0.478 0.159 0.091]
1 [1, 2, 4, 7] [0.063 0.552 0.339 0.045]
2 [1, 2, 4, 7] [0.092 0.118 0.779 0.011]
3 [0, 3, 5, 6] [0.08  0.285 0.352 0.283]
4 [1, 2, 4, 7] [0.039 0.727 0.153 0.081]
5 [0, 3, 5, 6] [0.125 0.266 0.176 0.434]
6 [0, 3, 5, 6] [0.542 0.41  0.014 0.034]
7 [1, 2, 4, 7] [0.121 0.632 0.093 0.155]
texture samples per breed 8
Mean probabilities:
 [[0.314 0.086 0.009 0.266 0.005 0.161 0.098 0.061]
 [0.053 0.108 0.562 0.007 0.108 0.015 0.019 0.129]
 [0.018 0.143 0.115 0.005 0.65  0.003 0.063 0.004]
 [0.006 0.054 0.389 0.018 0.109 0.263 0.082 0.081]
 [0.009 0.064 0.54  0.014 0.085 0.171 0.005 0.112]
 [0.017 0.334 0.175 0.016 0.153 0.06  0.079 0.166]
 [0.514 0.08  0.007 0.24  0.007 0.011 0.087 0.053]
 [0.004 0.268 0.182 0.005 0.034 0.022 0.002 0.484]]
Within-quad means:
0 [0, 3, 5, 6] [0.393 0.323 0.176 0.107]
1 [1, 2, 4, 7] [0.129 0.582 0.13  0.159]
2 [1, 2, 4, 7] [0.162 0.117 0.716 0.005]
3 [0, 3, 5, 6] [0.05  0.105 0.652 0.193]
4 [1, 2, 4, 7] [0.086 0.643 0.102 0.169]
5 [0, 3, 5, 6] [0.234 0.179 0.229 0.357]
6 [0, 3, 5, 6] [0.593 0.292 0.016 0.098]
7 [1, 2, 4, 7] [0.274 0.192 0.037 0.497]
crop_texture samples per breed 8
Mean probabilities:
 [[0.218 0.073 0.015 0.351 0.006 0.148 0.108 0.082]
 [0.043 0.072 0.502 0.018 0.197 0.085 0.037 0.047]
 [0.014 0.178 0.136 0.002 0.625 0.002 0.03  0.014]
 [0.028 0.041 0.214 0.104 0.046 0.313 0.188 0.067]
 [0.006 0.021 0.58  0.012 0.113 0.221 0.007 0.039]
 [0.061 0.198 0.087 0.087 0.047 0.174 0.246 0.1  ]
 [0.501 0.07  0.007 0.31  0.004 0.014 0.037 0.056]
 [0.003 0.128 0.565 0.004 0.092 0.024 0.002 0.183]]
Within-quad means:
0 [0, 3, 5, 6] [0.273 0.425 0.18  0.122]
1 [1, 2, 4, 7] [0.09  0.581 0.26  0.069]
2 [1, 2, 4, 7] 
... [411 more characters in messages.jsonl]
~~~~

### Step 59: Astra

The file contains the inferred map as one-hot float64 scores. I’ll check its required format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 31 of 90; tool time used 124 s of 3600 s]
~~~~

### Step 60: Astra

Submitting map **[3, 1, 4, 5, 2, 6, 0, 7]** in breed order, inferred from head-weight similarities and EXECUTE passes 1–50. Format check passed. Natural-photo transfer remains uncertain, especially for Birman and Chihuahua.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
