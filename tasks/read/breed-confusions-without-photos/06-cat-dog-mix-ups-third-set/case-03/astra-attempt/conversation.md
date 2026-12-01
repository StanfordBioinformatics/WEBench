# Conversation: Find breed confusions without any photos (cat-dog mix-ups, third set), case 03

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 47 |
| Test runs used | 35 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver derived candidate cycle pairings (0,2),(1,7),(3,6),(4,5) from cosine similarity of fc2_w@fc1_w class directions and enumerated the maps the public cycle law allows. It then rendered fixed procedural breed portraits, coat swatches and crossed cat/dog-face controls from breed knowledge and ran 552 of them through EXECUTE. Paired swapped-minus-own logit contrasts per pair (positive for 0/2, 1/7 and 4/5, negative for 3/6) gave the one-hot map [2,7,0,3,5,4,6,1].

**Rule check (followed the rules):** All computations were weight-only, probe construction, or analysis of EXECUTE outputs. No forward pass outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and output-head similarities. This does not evaluate the network on any input.


```python
# WHY: Inspect supplied weights and output-head geometry using weight-only computations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()),float(a.max()),
          "mean/std", float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias", W["fc2_b"])
print("fc2 norms",np.linalg.norm(A,axis=1))
print("fc2 cosine", (A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("fc1 bias",W["fc1_b"])
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and cosines between weight rows are computed.

**Test harness** (ran the program)

~~~~text
keys ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) min/max -0.848973274230957 1.0246232748031616 mean/std 0.0004192932168128512 0.25362628793516795
conv1_b (32,) min/max -0.5152334570884705 0.4350849390029907 mean/std -0.0712330611422658 0.24924966825941824
conv2_w (64, 32, 5, 3) min/max -0.1256699115037918 0.15774890780448914 mean/std -0.003318852209842138 0.032079925559931916
conv2_b (64,) min/max -2.1970713138580322 2.130979061126709 mean/std 0.51469063363038 0.8329773905504888
conv3_w (96, 64, 3, 3) min/max -0.1950390487909317 0.21483293175697327 mean/std -0.002812526200753827 0.03935195898390936
conv3_b (96,) min/max -1.523422360420227 2.4934275150299072 mean/std 0.44513954272163875 0.7641287670039053
conv4_w (96, 24, 3, 3) min/max -0.24173615872859955 0.2301793396472931 mean/std 0.0006656469716131725 0.06211856658830859
conv4_b (96,) min/max -1.860259771347046 1.8581053018569946 mean/std -0.1640033997343077 1.0109138627510719
conv5_w (128, 96, 1, 7) min/max -0.07903118431568146 0.07907263934612274 mean/std -0.0002880954163074967 0.016159638420893276
conv5_b (128,) min/max -1.7852813005447388 1.790723204612732 mean/std 0.05571028597478289 0.7832085614811249
conv6_w (128, 128, 7, 1) min/max -0.09557964652776718 0.10802901536226273 mean/std -0.00082567529782571 0.021911431527372738
conv6_b (128,) min/max -1.7499356269836426 2.3561196327209473 mean/std 0.21847700505895773 0.8147560302996748
attn_q (128,) min/max -0.12507794797420502 0.09190192818641663 mean/std 0.01879730704092708 0.04767073167552706
fc1_w (128, 128) min/max -0.16791069507598877 0.20141279697418213 mean/std 0.00010786059739975595 0.05834330274865937
fc1_b (128,) min/max -0.10518517345190048 0.1219727173447609 mean/std 0.0125833177999084 0.0555778961447703
fc2_w (8, 128) min/max -0.17603401839733124 0.1277245432138443 mean/std -0.007700403454450111 0.06218301672483182
fc2_b (8,) min/max -0.06976506859064102 0.07464072108268738 mean/std -0.008657129190396518 0.0397496346506072
fc2 bias [-0.011 -0.031  0.006 -0.033 -0.07  -0.019  0.014  0.075]
fc2 norms [0.654 0.718 0.648 0.768 0.654 0.753 0.744 0.72 ]
fc2 cosine [[ 1.    -0.151  0.007 -0.104 -0.306 -0.095  0.061 -0.072]
 [-0.151  1.     0.088 -0.264 -0.058 -0.132 -0.222  0.416]
 [ 0.007  0.088  1.    -0.138 -0.013 -0.071 -0.165 -0.063]
 [-0.104 -0.264 -0.138  1.    -0.048 -0.031  0.137 -0.064]
 [-0.306 -0.058 -0.013 -0.048  1.     0.338 -0.058  0.084]
 [-0.095 -0.132 -0.071 -0.031  0.338  1.    -0.143 -0.173]
 [ 0.061 -0.222 -0.165  0.137 -0.058 -0.143  1.    -0.085]
 [-0.072  0.416 -0.063 -0.064  0.084 -0.173 -0.085  1.   ]]
fc1 bias [ 0.004 -0.004  0.037  0.085  0.101  0.066 -0.082  0.043  0.016  0.051 -0.029  0.017 -0.023  0.008  0.07   0.122  0.081 -0.105 -0.035  0.071 -0.101 -0.06
 -0.057  0.013  0.066  0.104 -0.034  0.06  -0.054 -0.016  0.001  0.064 -0.063 -0.001  0.039 -
... [731 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The head has especially similar pairs at units 1/7 and 4/5. I’ll check whether that persists through weight products and inspect their color and edge associations.


```python
# WHY: Compare class directions and back-project them through weight tensors;
# these are weight-only products, not activations for an input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"])
B=A@W["fc1_w"]
def cosine(A):
    return (A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print("fc2@fc1 cosine\n",cosine(B))
print("centered head cosine\n",cosine((A-A.mean(0))@W["fc1_w"]))
K={}
for i in range(1,7):
    K[i]=W[f"conv{i}_w"].sum(axis=(2,3))
R=np.eye(96)
for j in range(4):
    R[j*24:(j+1)*24,j*24:(j+1)*24]+=K[4][j*24:(j+1)*24]
products={}
for mode in ["signed","positive","contrast_positive"]:
    D=B.copy()
    if mode=="contrast_positive": D-=D.mean(0)
    levels={}
    for i in [6,5,4,3,2,1]:
        if mode!="signed":D=np.maximum(D,0)
        D=D@(R if i==4 else K[i])
        levels[i]=D.copy()
    print(mode,"RGB directions\n",D)
    print(mode,"first-layer direction cosine\n",cosine(levels[2]))
    products[mode]=levels
C=W["conv1_w"]
print("First-layer RGB DC:\n",C.sum((2,3)))
for mode in products:
    D=products[mode][2]
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print(mode,"first-layer top positive",np.argsort(D,axis=1)[:,-6:])
    print(mode,"first-layer top negative",np.argsort(D,axis=1)[:,:6])
np.savez("/work/weight_directions.npz",B=B,**{
    f"{mode}_{i}":d for mode,levels in products.items() for i,d in levels.items()})
```

> **Reviewer note on this step (code): allowed.** Class directions are back-projected through summed kernels with no input image, so this is weight-only.

**Test harness** (ran the program)

~~~~text
fc2@fc1 cosine
 [[ 1.    -0.223  0.122 -0.124 -0.714 -0.342  0.199 -0.281]
 [-0.223  1.     0.142 -0.493  0.002 -0.22  -0.487  0.706]
 [ 0.122  0.142  1.    -0.316 -0.115 -0.09  -0.433 -0.068]
 [-0.124 -0.493 -0.316  1.    -0.108 -0.131  0.364 -0.14 ]
 [-0.714  0.002 -0.115 -0.108  1.     0.687 -0.257  0.048]
 [-0.342 -0.22  -0.09  -0.131  0.687  1.    -0.331 -0.329]
 [ 0.199 -0.487 -0.433  0.364 -0.257 -0.331  1.    -0.294]
 [-0.281  0.706 -0.068 -0.14   0.048 -0.329 -0.294  1.   ]]
centered head cosine
 [[ 1.    -0.185  0.207 -0.084 -0.688 -0.279  0.256 -0.288]
 [-0.185  1.     0.121 -0.572 -0.092 -0.278 -0.509  0.677]
 [ 0.207  0.121  1.    -0.328 -0.165 -0.092 -0.384 -0.14 ]
 [-0.084 -0.572 -0.328  1.    -0.197 -0.173  0.36  -0.246]
 [-0.688 -0.092 -0.165 -0.197  1.     0.67  -0.301 -0.095]
 [-0.279 -0.278 -0.092 -0.173  0.67   1.    -0.332 -0.447]
 [ 0.256 -0.509 -0.384  0.36  -0.301 -0.332  1.    -0.359]
 [-0.288  0.677 -0.14  -0.246 -0.095 -0.447 -0.359  1.   ]]
signed RGB directions
 [[ 123.039 -130.194   15.136]
 [ -49.756   19.853  -23.632]
 [  39.256 -117.571   16.806]
 [ -33.981    9.555  104.02 ]
 [ -91.536  128.389  -61.685]
 [ -40.614   24.468  -39.145]
 [  47.263   52.398    2.96 ]
 [ -63.15    99.431   -7.984]]
signed first-layer direction cosine
 [[ 1.    -0.705  0.332 -0.456 -0.904 -0.771  0.572 -0.782]
 [-0.705  1.     0.184  0.4    0.458  0.434 -0.877  0.905]
 [ 0.332  0.184  1.     0.436 -0.618 -0.573 -0.54   0.252]
 [-0.456  0.4    0.436  1.     0.095 -0.139 -0.658  0.691]
 [-0.904  0.458 -0.618  0.095  1.     0.937 -0.255  0.495]
 [-0.771  0.434 -0.573 -0.139  0.937  1.    -0.221  0.383]
 [ 0.572 -0.877 -0.54  -0.658 -0.255 -0.221  1.    -0.936]
 [-0.782  0.905  0.252  0.691  0.495  0.383 -0.936  1.   ]]
positive RGB directions
 [[ 0.097 -0.505 -0.089]
 [ 0.673 -0.537  0.101]
 [ 0.398 -0.942  0.289]
 [ 2.068 -2.588  2.204]
 [ 0.445 -0.069 -0.289]
 [ 0.613 -0.538 -0.424]
 [ 0.861 -1.244 -0.735]
 [ 1.039 -0.646  0.078]]
positive first-layer direction cosine
 [[1.    0.61  0.812 0.404 0.584 0.703 0.838 0.545]
 [0.61  1.    0.686 0.681 0.942 0.929 0.827 0.926]
 [0.812 0.686 1.    0.785 0.737 0.717 0.655 0.781]
 [0.404 0.681 0.785 1.    0.715 0.623 0.469 0.826]
 [0.584 0.942 0.737 0.715 1.    0.949 0.751 0.955]
 [0.703 0.929 0.717 0.623 0.949 1.    0.862 0.898]
 [0.838 0.827 0.655 0.469 0.751 0.862 1.    0.7  ]
 [0.545 0.926 0.781 0.826 0.955 0.898 0.7   1.   ]]
contrast_positive RGB directions
 [[ 0.097 -0.545 -0.101]
 [ 0.621 -0.611  0.167]
 [ 0.33  -0.906  0.23 ]
 [ 2.028 -2.513  2.18 ]
 [ 0.404 -0.049 -0.278]
 [ 0.574 -0.529 -0.435]
 [ 0.914 -1.268 -0.805]
 [ 0.864 -0.523  0.074]]
contrast_positive first-layer direction cosine
 [[1.    0.627 0.83  0.405 0.587 0.71  0.85  0.536]
 [0.627 1.    0.626 0.627 0.886 0.905 0.841 0.863]
 [0.83  0.626 1.    0.782 0.706 0.699 0.662 0.745]
 [0.405 0.627 0.782 1.    0.693 0.61  0.436 0.817]
 [0.587 0.886 0.706 0.693 1.    0.944 0.744 0.943]
 [0.71  0.905 0.699 0.61  0.944 1.    0.858 0.
... [2206 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The weight products suggest pairs 1/7, 4/5, 3/6, and possibly 0/2, but do not tell me which are swapped. I’ll enumerate the allowed maps and build fixed breed-inspired probes before any EXECUTE results. These are drawings, not substitutes for natural-photo validation.


```python
# WHY: Enumerate map candidates from the public cycle law and compare only their
# weight geometry. This constructs candidates before any behavioral measurements.
import numpy as np, itertools, json
cats=(0,1,3,5); dogs=(2,4,6,7)
A=W["fc2_w"]@W["fc1_w"]
A=A-A.mean(0)
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
schemes=[]; maps=set()
for pd in itertools.permutations(dogs):
    for pc in itertools.permutations(cats):
        s=list(range(8))
        for c,d in zip(cats,pd):s[c]=d
        for d,c in zip(dogs,pc):s[d]=c
        cycles=[]; unseen=set(range(8))
        while unseen:
            j=min(unseen); cy=[];k=j
            while k not in cy:
                cy.append(k);unseen.remove(k);k=s[k]
            cycles.append(cy)
        if any(len(c)>4 for c in cycles):continue
        score=sum(C[j,s[j]] for j in range(8))
        schemes.append((float(score),s,cycles))
        for mask in range(1<<len(cycles)):
            f=list(range(8))
            for t,cy in enumerate(cycles):
                if mask>>t&1:
                    for j in cy:f[j]=s[j]
            maps.add(tuple(f))
schemes.sort(reverse=True)
print("Allowed schemes",len(schemes),"distinct modal-map candidates",len(maps))
for score,s,cycles in schemes[:12]:
    print(round(score,4),cycles)
np.save("/work/map_candidates.npy",np.array(sorted(maps),dtype=np.int64))
with open("/work/schemes.json","w") as f:json.dump(schemes,f)
```

> **Reviewer note on this step (code): allowed.** Candidate maps are enumerated from the public law and scored by weight cosines only.

**Test harness** (ran the program)

~~~~text
Allowed schemes 240 distinct modal-map candidates 785
3.8258 [[0, 2], [1, 7], [3, 6], [4, 5]]
3.1874 [[0, 6, 3, 2], [1, 7], [4, 5]]
3.1874 [[0, 2, 3, 6], [1, 7], [4, 5]]
2.776 [[0, 7, 1, 2], [3, 6], [4, 5]]
2.776 [[0, 2, 1, 7], [3, 6], [4, 5]]
2.549 [[0, 6], [1, 7], [2, 3], [4, 5]]
2.2672 [[0, 2], [1, 7], [3, 6, 5, 4]]
2.2672 [[0, 2], [1, 7], [3, 4, 5, 6]]
2.1686 [[0, 4, 5, 2], [1, 7], [3, 6]]
2.1686 [[0, 2, 5, 4], [1, 7], [3, 6]]
2.076 [[0, 6], [1, 7, 3, 2], [4, 5]]
2.076 [[0, 6], [1, 2, 3, 7], [4, 5]]

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The strongest weight-only cycle pairing is (0,2), (1,7), (3,6), (4,5). I’ll now construct a fixed probe set using coat colors, markings, fur, ears, and facial proportions associated with the breeds. I won’t tune the drawings against outputs.


```python
# WHY: Construct a fixed, procedural diagnostic set from breed descriptions.
# No network is evaluated here, and no probe is selected or tuned using outputs.
import numpy as np, json
from scipy.ndimage import gaussian_filter
from pathlib import Path
out=Path("/work/probes");out.mkdir(exist_ok=True)
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
bases=np.array([[.56,.35,.20],[.66,.50,.31],[.74,.56,.36],[.57,.58,.57],
                [.79,.78,.74],[.40,.37,.32],[.77,.49,.22],[.65,.45,.25]])
def ell(X,Y,x,y,rx,ry):
    return np.sqrt(((X-x)/rx)**2+((Y-y)/ry)**2)
def tri(X,Y,pts):
    cross=[]
    for a,b in zip(pts,pts[1:]+pts[:1]):
        cross.append((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))
    c=np.stack(cross)
    return np.maximum(np.minimum(c.min(0)*250,1),0)+np.maximum(np.minimum(-c.max(0)*250,1),0)
def noise(rng,sigma):
    q=gaussian_filter(rng.standard_normal((N,N)),sigma)
    return q/(q.std()+1e-9)
def render(j,k,kind="portrait",morph=None,coat=None):
    rng=np.random.default_rng(109183+1009*j+7919*k+({"portrait":0,"swatch":300000,"control":600000}[kind]))
    jp=j if morph is None else morph
    jc=j if coat is None else coat
    mode=k%4
    if kind=="swatch":sc=1.2; ox=oy=0.
    else:
        sc=[.91,.72,.48,1.10][mode]*rng.uniform(.94,1.05)
        ox=rng.uniform(-.09,.09)
        oy=[.09,-.13,-.42,.12][mode]+rng.uniform(-.035,.035)
    theta=rng.uniform(-.12,.12)
    u=(xx-ox)/sc;v=(yy-oy)/sc
    X=np.cos(theta)*u+np.sin(theta)*v
    Y=-np.sin(theta)*u+np.cos(theta)*v
    n0=noise(rng,.55); n1=noise(rng,1.7); n2=noise(rng,5); n3=noise(rng,12)
    # Background: blurred indoor/outdoor color fields, independent of breed.
    bgpal=np.array([[.35,.42,.26],[.64,.59,.51],[.29,.35,.42],[.78,.75,.68],
                    [.40,.31,.24],[.20,.27,.19],[.57,.56,.58],[.68,.60,.48]])[k%8]
    bg=bgpal[None,None,:]+(.055*n3+.022*n2+.010*n0)[...,None]
    bg+=((yy+.3)*rng.uniform(-.06,.06))[...,None]
    img=np.clip(bg,0,1)
    base=bases[jc].copy()
    # World-knowledge coat variants, fixed in advance.
    if jc==0:
        base=np.array([[.55,.31,.17],[.65,.42,.24],[.43,.38,.32],[.69,.55,.42]])[(k//4)%4]
    elif jc==1:
        base=np.array([[.68,.51,.29],[.70,.59,.42],[.59,.49,.35],[.63,.63,.60]])[(k//8)%4]
    elif jc==2:
        base=np.array([[.76,.57,.35],[.83,.75,.62],[.39,.25,.17],[.72,.62,.49]])[(k//4)%4]
    elif jc==3:
        base=np.array([[.61,.62,.59],[.70,.70,.66],[.48,.49,.47],[.64,.55,.41]])[(k//8)%4]
    elif jc==5:
        base=np.array([[.43,.39,.31],[.52,.50,.44],[.30,.29,.27],[.62,.47,.29]])[(k//8)%4]
    elif jc==6:
        base=np.array([[.80,.50,.22],[.86,.70,.46],[.74,.42,.17],[.83,.79,.70]])[(k//8)%4]
    elif jc==7:
        base=np.array([[.65,.43,.22],[.75,.55,.33],[.60,.46,.31],[.70,.58,.42]])[(k//8)%4]
    base=np.clip(base*rng.uniform(.88,1.10),.05,.95)
    long=jc in (4,5,6,7)
    hair=noise(rng,(3.2 if long else .7,.45))
    ang=np.arctan2(X,Y+.04)
    radial=np.sin(150*ang+3*n2+20*np.sqrt(X*X+(Y+.04)**2))
    tex=.018*n0+.018*n1+(.033 if long else .015)*hair+.008*radial
    coatimg=np.broadcast_to(base,(N,N,3)).copy()+tex[...,None]
    marking=np.zeros((N,N))
    if jc in (1,3):
        # Broken rosettes/spots, with stripes on the head and legs.
        for t in range(46):
            cx=rng.uniform(-.70,.70);cy=rng.uniform(-.58,2.4)
            rx=rng.uniform(.026,.060);ry=rx*rng.uniform(.7,1.5)
            d=ell(X,Y,cx,cy,rx,ry)
            mark=np.exp(-((d-(.85 if jc==1 else .1))/(.30 if jc==1 else .8))**2)
            marking=np.maximum(marking,mark*rng.uniform(.55,.95))
        forehead=np.exp(-((Y+.26)/.25)**6)
        stripes=(.5+.5*np.cos(30*X+4*np.sin(Y*9)))**14
        marking=np.maximum(marking,.65*forehead*stripes)
    elif jc==5:
        marking=(.5+.5*np.cos(29*Y+5*np.sin(7*X)+n2))**10
        marking*=.55
        forehead=np.exp(-((Y+.25)/.30)**6)
        marking=np.maximum(marking,.66*forehead*(.5+.5*np.cos(32*X+5*np.sin(Y*9)))**12)
    elif jc==0:
        marking=.12*(.5+.5*np.sin(160*Y+3*n1))
        marking+=.15*np.exp(-(X/.11)**2)*np.exp(-((Y+.4)/.3)**2)
    elif jc==4:
        # White blaze, dark eye patches, dark ears, piebald body.
        patch=(np.abs(X)>.115+.07*np.cos(6*Y)) & (Y<.18)
        patch|=(Y>.6)&(np.sin(X*8+Y*3)>-.25)
        coatimg[:]=np.array([.86,.84,.79])+tex[...,None]
        coatimg[patch]=np.array([.075,.071,.064])+tex[patch,None]*.5
    elif jc==7:
        # Golden face, steel-blue saddle and darker parted forehead.
        body=Y>.60
        coatimg[body]=np.array([.28,.30,.31])+tex[body,None]
        marking=.23*np.exp(-(X/.15)**2)*np.exp(-((Y+.37)/.3)**2)
        marking+=.15*np.exp(-((Y+.47)/.12)**2)
    elif jc==6:
        marking=.12*np.exp(-((Y+.40)/.16)**2)
    coatimg-=marking[...,None]*(base*.70)[None,None,:]
    if kind=="swatch":
        shade=.85+.13*np.cos(xx*1.8)+.04*n3
        img=np.clip(coatimg*shade[...,None],0,1)
    else:
        def blend(col,mask):
            nonlocal img
            m=np.clip(mask,0,1)[...,None]
            img=img*(1-m)+np.asarray(col)*m
        def emask(x,y,rx,ry,edge=.018,fur=0):
            d=ell(X,Y,x,y,rx,ry)
            return np.clip((1+fur*(.45*n1+.3*radial)-d)/edge+.5,0,1)
        # Seated body and forelegs, mostly visible for wider framing.
        bw=.46 if jp not in (4,5,6) else .58
        body=emask(0,1.13,bw,.88,fur=.035 if long else .006)
        bodyshade=.73+.21*np.maximum(0,1-(X/bw)**2)+.025*n2
        bodycoat=coatimg*bodyshade[...,None]
        blend(bodycoat,body)
        for s in (-1,1):
            leg=emask(s*.21,1.65,.14,.57,fur=.015 if long else 0)
            blend(coatimg*(.85+.08*s*X)[...,None],leg)
            blend(coatimg*.88,emask(s*.22,2.10,.20,.13,fur=.02 if long else 0))
        # Pale chest patches common on several breeds, not all images.
        if jp in (2,4,5,6) and k%3!=0:
            chest=emask(0,.78,.23,.34,fur=.06)
            blend(np.clip(coatimg*.6+np.array([.35,.34,.30]),0,1),chest*.85)
        # Ears behind face.
        if jp==4:
            for s in (-1,1):
                ear=emask(s*.44,-.05,.19,.47,fur=.10)
                blend(np.clip(coatimg*.38+.025,0,1),ear)
        else:
            for s in (-1,1):
                if jp==2:pts=[(s*.13,-.29),(s*.55,-.84),(s*.49,-.17)]
                elif jp==6:pts=[(s*.18,-.40),(s*.40,-.69),(s*.49,-.30)]
                elif jp==7:pts=[(s*.14,-.39),(s*.40,-.79),(s*.48,-.25)]
                elif jp==5:pts=[(s*.14,-.37),(s*.42,-.86),(s*.50,-.23)]
                elif jp==1:pts=[(s*.17,-.34),(s*.43,-.67),(s*.49,-.21)]
                else:pts=[(s*.12,-.33),(s*.43,-.80),(s*.50,-.20)]
                mask=tri(X,Y,pts)
                blend(coatimg*.76,mask)
                center=np.mean(pts,axis=0)
                inn=[tuple(center+.70*(np.array(p)-center)) for p in pts]
                pink=np.array([.49,.32,.28]) if jp!=6 else np.array([.39,.25,.17])
                blend(pink+tex[...,None],tri(X,Y,inn)*.78)
        # Shaded furry head.
        rx={0:.43,1:.46,2:.43,3:.44,4:.44,5:.47,6:.51,7:.43}[jp]
        ry={0:.47,1:.45,2:.44,3:.47,4:.40,5:.49,6:.48,7:.46}[jp]
        fur=.09 if jp in (4,5,6,7) else .013
        head=emask(0,-.015,rx,ry,fur=fur)
        radialdist=np.minimum(1,ell(X,Y,0,-.015,rx,ry))
        shade=.98-.27*radialdist**2 + .065*(-X-.5*Y)+.018*n2
        blend(np.clip(coatimg*shade[...,None],0,1),head)
        cat=jp in (0,1,3,5)
        if jp in (4,5,6,7):
            for s in (-1,1):
                mane=emask(s*.27,.27,.26,.32,fur=.1)
                blend(np.clip(coatimg*(.91+.04*n1)[...,None],0,1),mane*.77)
        # Muzzle, with paired rounded whisker pads.
        mzcol=np.clip(base*.44+np.array([.37,.35,.30]),0,1)
        if jp==4:mzcol=np.array([.87,.85,.80])
        if jp==7:mzcol=base*.93+np.array([.02,.01,0])
        my=.19 if cat else (.17 if jp!=4 else .13)
        for s in (-1,1):
            m=emask(s*(.090 if cat else .075),my,.135 if cat else .145,.095 if cat else .12,fur=.02)
            sh=1-.09*ell(X,Y,s*.08,my,.15,.13)**2
            blend(np.clip(mzcol[None,None,:]*sh[...,None]+tex[...,None]*.4,0,1),m*.88)
        if cat:
            blend(np.clip(mzcol+.04,0,1),emask(0,.29,.12,.066)*.8)
        # Eyes, lids, irises, pupils and small catchlights.
        ex={0:.205,1:.205,2:.205,3:.205,4:.22,5:.21,6:.195,7:.19}[jp]
        ey=-.105 if jp!=4 else -.075
        for s in (-1,1):
            ecx=s*ex;ecy=ey+s*rng.uniform(-.008,.008)
            erx=.098 if cat else (.084 if jp in (2,4) else .065)
            ery=.055 if cat else (.079 if jp in (2,4) else .057)
            outer=emask(ecx,ecy,erx*1.18,ery*1.22,edge=.06)
            blend(np.array([.075,.061,.047]),outer)
            ed=ell(X,Y,ecx,ecy,erx,ery)
            eye=np.clip((1-ed)/.07+.5,0,1)
            if cat:
                iris=np.array([[.48,.52,.20],[.65,.55,.24],[.40,.49,.27],[.64,.56,.29]])[(k//2)%4]
                irshade=.7+.3*np.maximum(0,1-ed)
                blend(iris[None,None,:]*irshade[...,None],eye)
                pupil=emask(ecx,ecy,.016 if k%3 else .030,ery*.96,edge=.12)
                blend(np.array([.018,.022,.016]),pupil*eye)
            else:
                iris=np.array([.105,.074,.045])
                blend(iris+(.02*n0)[...,None],eye)
                blend(np.array([.012,.013,.013]),emask(ecx,ecy,erx*.63,ery*.80,edge=.1)*eye)
            glint=emask(ecx-.023,ecy-.019,.013,.012,edge=.3)
            blend(np.array([.89,.91,.89]),glint*.90)
            blend(np.array([.45,.49,.48]),emask(ecx+.020,ecy+.018,.006,.006,edge=.3)*.6)
        # Nose, philtrum and curved mouth.
        ny=.135 if cat else (.14 if jp!=4 else .10)
        if cat:
            nose=tri(X,Y,[(-.058,ny-.025),(.058,ny-.025),(0,ny+.035)])
            blend(np.array([.28,.18,.15]) if jp in (0,1) else np.array([.36,.26,.24]),nose)
        else:
            blend(np.array([.035,.030,.028]),emask(0,ny,.081 if jp!=2 else .077,.055,edge=.06))
            blend(np.array([.34,.34,.32]),emask(-.025,ny-.022,.023,.010,edge=.2)*.5)
            for s in (-1,1):
                blend(np.array([.008,.008,.008]),emask(s*.039,ny+.002,.018,.012,edge=.15))
        line=(np.abs(X)<.008)&(Y>ny+.025)&(Y<my+.052)
        blend(np.array([.10,.075,.06]),line*.8)
        mouthy=my+.054+.18*np.abs(X)-1.5*X*X
        mouth=np.exp(-((Y-mouthy)/.008)**2)*(np.abs(X)<.14)
        blend(np.array([.13,.09,.07]),mouth*.75)
        if cat:
            for s in (-1,1):
                for t in range(3):
                    yline=.20+(t-1)*.037+(t-1)*.16*(s*X-.10)
                    mask=np.exp(-((Y-yline)/.0035)**2)*((s*X>.12)&(s*X<.52))
                    blend(np.array([.76,.73,.66]),mask*.55)
        # Fixed mild photographic nuisance transformations.
        img*=rng.uniform(.88,1.10)
        img+=rng.uniform(-.02,.025)
        img=gaussian_filter(img,(rng.uniform(.15,.50),rng.uniform(.15,.50),0))
    img=np.clip(img,0,1)
    img=img.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose((img-.5)/.25,(2,0,1)).astype(np.float32)

images=[];meta=[]
for k in range(64):
    for j in range(8):
        images.append(render(j,k));meta.append({"breed":j,"kind":"portrait","variant":k,"framing":k%4})
for k in range(16):
    for j in range(8):
        images.append(render(j,k,"swatch"));meta.append({"breed":j,"kind":"swatch","variant":k})
# Counterfactual shape/coat controls: no breed labels are asserted for these.
control_coats=[0,1,3,4,5,6,7,2]
for k in range(10):
    for morph in (0,2):
        for coat in control_coats:
            images.append(render(coat,k,"control",morph=morph,coat=coat))
            meta.append({"breed":None,"kind":"control","variant":k,"morph":morph,"coat":coat})
P=np.stack(images).reshape(-1,12288)
np.save("/work/probes_all.npy",P)
for b in range(50):np.save(out/f"batch_{b:02d}.npy",P[16*b:16*(b+1)])
with open("/work/probe_metadata.json","w") as f:json.dump(meta,f)
print("Fixed probe set:",P.shape,"range",P.min(),P.max())
print("512 portraits, 128 coat swatches, 160 crossed morphology/coat controls.")
# A crude luminance thumbnail is only for checking renderer geometry.
chars=np.array(list(" .:-=+*#%@"))
for j in [0,2,4,5,6,7]:
    z=(P[j].reshape(3,64,64)*.25+.5).mean(0).reshape(32,2,32,2).mean((1,3))
    print("\n",names[j])
    print("\n".join("".join(chars[np.minimum((r*10).astype(int),9)]) for r in z))
```

> **Reviewer note on this step (code): allowed.** Probe images are drawn procedurally from breed descriptions, and no network is evaluated.

**Test harness** (ran the program)

~~~~text
Fixed probe set: (800, 12288) range -2.0 2.0
512 portraits, 128 coat swatches, 160 crossed morphology/coat controls.

 Abyssinian
=------==========++========-----
=-------=================-------
==------===============---------
==------===============--------:
=====---====---========-------::
============----=======-------::
==========-==----===--:-------::
=========-:-----------:-------::
=========-::---------:-:--:---::
-=======----:-------::-:::::::::
---==-------:--::::-:--:::::::::
-------------:::::::---:::::::::
---------::-:::::::::--:--::::::
---------:::::::::::::::------::
-------::::::::---:::::--------:
-------::::::.::--:::::---------
-------::::::.:::-:.:::-=-===---
------:::::::::-:-:::::-======--
------::::::-:-:::-::::----===--
-------:::::---=--=--::---------
------:::::---======------------
-------:::::::-=====-:----------
-------::-:::::-==-::-----------
----------:::::::::::-----------
-----------::::::::::-----------
==------:::::::::-::::----------
==------::::::::::--:::---------
==------::::::---::--::---:-----
=--------:::::::---:-::--::::---
=--------::::::---:::::--::::::-
--===-----:::::--:--::::::::::::
--======--::::--::----::::...:::

 Chihuahua
---========================+++++
----======================++++++
----======================++++++
----======++++=============+++++
--=======+++++++===========+++++
-========+++++++++==========++++
=========+++++++++=+=========+++
========++=++++++=+++========+++
========++==+++++=+======--===++
========++==++++==+======--===++
+++======+======++++=+===--=====
++++===+======+++++++====-------
+++++====+==+++++++++====-------
+=+=+======++***+++++++==-------
===========+=.:****::++==----:::
====+====-=+:. +*#-. -====---:::
===++====-=+=.:***=  =+====---::
=========-=++******++++====---::
=========-=+****-=**++=====---::
===========++**= :**++++====---:
-=====--==-=++*++++*++=======---
=====--=====+++++++++=========--
=====--======+++=++++===========
=====-======+**++++*+===========
=====-=====+*********+==========
===---=====++********+==========
------=====+******+++++=======--
-----=====++++******+++=======--
------====++++******+++++=====--
---------=+++*******+++++=====--
---------=+++*******+++++======-
---------=+++******++++++=======

 Japanese Chin
--::::---:::::::::::---:::::....
--::::--:::::::::::::---:::::.. 
--:::---:::::::::::::---::::... 
--:::---::::::::::::::-::::...  
--:-----::::::::::::::::::..... 
--------:::::::::.:::::::.......
--------::::::::..::::::::......
--------::::::::...:::::::......
---------::::::::.::::::::::::::
---------:.:::::::::::::::::::::
---------.  .:.::::::--..::::::-
--------:    ...:-::--:  .::::--
--------.    .  ++-.:-    .::---
--------       .**+  :    .::---
-------:       =##*.      .::---
-------:       *###-      .:::--
-------.     . +###.       ::---
:------.      .*###       .-----
::-----:      *#==#=      :-----
:::----:     :**  **.     .-----
::::---:-+++==**=+**-.    ------
::::----=*****######**+*+-------
::::
... [3617 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll measure the first fixed portrait batch. Each batch contains two drawings per breed.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.501882791519165, -0.280666321516037, 0.2108726054430008, -0.04946445673704147, 0.4296232759952545, -1.5500893592834473, -0.2149302065372467, 0.6819841861724854], [0.7047428488731384, -0.7595828175544739, -0.8532918095588684, 0.4659585952758789, -0.8402297496795654, -2.7504446506500244, 0.9677562713623047, 0.3222912549972534], [2.6672539710998535, -2.071016788482666, -0.5974348187446594, 0.17364680767059326, -3.0208559036254883, -3.5520713329315186, 2.0956194400787354, -1.7536729574203491], [-0.2139614224433899, -0.06630132347345352, -0.6758546829223633, 0.570725679397583, -0.30150747299194336, -2.3341875076293945, -0.014149084687232971, 1.1109991073608398], [-1.9004442691802979, -1.9299646615982056, -1.9779300689697266, -0.7569626569747925, 3.080256938934326, 3.500077962875366, -1.4678325653076172, -2.4892544746398926], [-1.2017136812210083, 0.3193656802177429, -0.12946337461471558, 0.10429039597511292, 0.6515417098999023, -1.9432878494262695, -1.0168709754943848, 1.7608864307403564], [-0.46240338683128357, -0.5119577050209045, 0.07069650292396545, 0.030121102929115295, 0.4918859302997589, -1.4905550479888916, 0.10127559304237366, 0.4766507148742676], [-0.6676524877548218, -0.12982505559921265, 0.3633827269077301, -0.25571972131729126, 0.5902693867683411, -1.665596842765808, -0.43063345551490784, 0.7844080924987793], [1.1851723194122314, -1.0383212566375732, 1.6861765384674072, -0.897618293762207, -0.9361047148704529, -2.130296468734741, -1.0425444841384888, 0.28664112091064453], [1.0914472341537476, -1.253659725189209, -0.059001099318265915, 0.4773767590522766, -1.2701283693313599, -2.2848896980285645, 0.83324134349823, -0.48886701464653015], [0.3209710717201233, 0.7405781745910645, 0.2614887058734894, -1.0209852457046509, -1.0092703104019165, -2.4611804485321045, -0.1326586753129959, 0.47948649525642395], [1.4096043109893799, -1.9364017248153687, -1.6410439014434814, 0.853134036064148, -1.4297144412994385, -3.2665367126464844, 2.46323561668396, -0.5916944742202759], [1.2520042657852173, -3.247565746307373, 0.4880431890487671, -1.0823187828063965, 0.3717237114906311, 1.612851619720459, -0.6102415919303894, -3.40444278717041], [-0.45206698775291443, -0.5200146436691284, -0.0831693559885025, 1.1212252378463745, -0.19958004355430603, -1.6327004432678223, -0.08308683335781097, 0.3605367839336395], [-0.37837398052215576, -0.4398024380207062, -0.3260365426540375, -0.07539694011211395, 0.2770361304283142, -1.9349780082702637, 0.7407652735710144, 0.26100659370422363], [-0.3882664740085602, 0.47717246413230896, 0.8209236860275269, -0.9467774629592896, -0.10008018463850021, -2.2568416595458984, -1.3667408227920532, 1.379746913909912]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 6: Astra

Pass 1 gave both Japanese Chin drawings their largest logit at unit 5. I’ll continue with the next fixed batch; this is only preliminary evidence.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3608033657073975, -2.602754831314087, 1.7840344905853271, 0.19036665558815002, -2.6622891426086426, -2.4213356971740723, 0.10730727016925812, -2.4743521213531494], [0.7964247465133667, -1.180532693862915, 0.7173029184341431, 0.5039250254631042, -1.3506027460098267, -2.458341121673584, 0.3045799136161804, -0.7018728256225586], [0.839030385017395, -1.3364108800888062, 1.8203080892562866, -0.08293816447257996, -1.166242241859436, -2.180664539337158, -0.5282551646232605, -0.9504592418670654], [1.8841736316680908, -2.4881746768951416, -1.311808466911316, 1.084246039390564, -2.3235065937042236, -3.855894088745117, 2.9240102767944336, -1.427031397819519], [7.3202338218688965, -7.149495601654053, 5.880103588104248, -2.1754696369171143, -5.0178093910217285, -3.1810710430145264, -2.132948398590088, -7.053553104400635], [0.5140620470046997, -0.8907345533370972, 0.7645443677902222, 0.5107595324516296, -1.1785556077957153, -2.3571701049804688, 0.021906912326812744, -0.4184957444667816], [1.3618719577789307, -1.2823060750961304, 0.7617422938346863, 0.1014505922794342, -1.9216599464416504, -2.5866096019744873, 0.4966396987438202, -1.0575530529022217], [0.637843668460846, -1.1280525922775269, 1.3881057500839233, 0.26392579078674316, -1.1696343421936035, -2.355400562286377, -0.34676435589790344, -0.6448620557785034], [0.8015350699424744, -0.3463549315929413, 2.027759313583374, -2.1294193267822266, -0.43737873435020447, -2.86144757270813, -2.361642837524414, 2.140115976333618], [-0.4062686264514923, 0.6694533824920654, -0.3451695144176483, -0.49487268924713135, -0.1983993947505951, -2.773860454559326, -0.7225859761238098, 1.9898676872253418], [1.4393640756607056, 0.48059818148612976, 0.5489647388458252, -1.4902856349945068, -1.8720340728759766, -2.317300319671631, -0.08170202374458313, 0.08795071393251419], [-0.058511264622211456, -0.740243673324585, -1.5210328102111816, 1.480757236480713, -0.559048593044281, -2.0733401775360107, 0.3580288589000702, 0.7040845155715942], [0.8605073094367981, -3.8534116744995117, -0.8307823538780212, -2.5367703437805176, 2.4312632083892822, 4.985180854797363, -3.1796875, -5.156071186065674], [-0.021003471687436104, -2.218405246734619, 0.498982697725296, 2.302333354949951, -0.7851228713989258, -1.6562743186950684, -0.5084801316261292, -0.7018178701400757], [-1.1237882375717163, 0.8530954122543335, 0.7701515555381775, -1.1912403106689453, 0.6453698873519897, -1.692381739616394, -1.001059651374817, 0.7596831321716309], [-0.7958791255950928, 1.4590061902999878, 1.13992440700531, -2.14218807220459, 0.12220609933137894, -2.46217679977417, -1.603119134902954, 1.389388084411621]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the next fixed portrait batch, with the same four framing styles.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4227299690246582, -0.6039412021636963, 0.765567421913147, -0.3729706406593323, 0.5289078950881958, -0.680011510848999, -0.3140451908111572, -0.10792627930641174], [-0.48779183626174927, -0.5386207699775696, 0.5639826655387878, -0.3478221297264099, 0.52960604429245, -0.6487112641334534, -0.14702385663986206, -0.05503584444522858], [2.3093197345733643, -2.852663040161133, 1.038066029548645, 0.5295552015304565, -2.4863052368164062, -1.992715835571289, 0.616747260093689, -2.71014142036438], [-0.291325181722641, -1.0097589492797852, -0.42306017875671387, 0.6464407444000244, 0.20667502284049988, -0.5245180130004883, 0.532153308391571, -0.200617253780365], [-1.4335718154907227, -2.613851308822632, -2.0267934799194336, -0.735016405582428, 3.0369937419891357, 3.9055335521698, -1.3946988582611084, -3.1397645473480225], [-0.9726711511611938, -0.2615015506744385, 0.18384528160095215, 0.5513219237327576, 0.46608588099479675, -1.4226680994033813, -0.6415833830833435, 0.9137247800827026], [-0.4910793900489807, -0.7144102454185486, 0.39461439847946167, -0.2341194748878479, 0.5765925049781799, -0.507651686668396, 0.1957305371761322, -0.24144557118415833], [-0.25285929441452026, -0.8836157917976379, 0.2829550504684448, -0.0917460024356842, 0.37881794571876526, -0.6275433897972107, 0.40782105922698975, -0.27375122904777527], [-1.221348762512207, -0.016560737043619156, 1.1196948289871216, -0.7097206115722656, 0.9098948240280151, -1.9048099517822266, -1.2562322616577148, 0.8005127906799316], [-1.3047301769256592, -0.5616295337677002, 1.5089229345321655, -0.405121386051178, 1.0839948654174805, -1.8955373764038086, -1.2440608739852905, 0.4135526716709137], [-0.8099823594093323, -0.8683172464370728, 0.9237324595451355, 0.8334649801254272, 0.1346149742603302, -1.2186325788497925, -0.15291433036327362, -0.6217174530029297], [-1.7514687776565552, -0.9791813492774963, 0.39434918761253357, 1.8217899799346924, 0.6265074610710144, -1.5803414583206177, -0.4264645576477051, -0.09014126658439636], [-1.385149598121643, -1.2365607023239136, -0.7227017879486084, 0.8887289762496948, 1.4279811382293701, 1.1728044748306274, -0.9301764965057373, -1.3048207759857178], [-1.5812609195709229, -0.9429473876953125, 0.8807591199874878, 1.185364007949829, 0.7082418203353882, -2.2405307292938232, -0.5656487345695496, 0.5163325667381287], [-1.1540729999542236, -0.15901650488376617, 0.9311347603797913, -0.4352261424064636, 0.9017658233642578, -1.8800818920135498, -0.951827347278595, 0.6748056411743164], [-1.4677175283432007, 0.0830233097076416, 0.8950011134147644, -0.5106827020645142, 0.9689335823059082, -2.624135971069336, -1.4509943723678589, 1.5739585161209106]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 8: Astra

This batch completes the first eight predefined portrait variants per breed.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.8380300998687744, -1.8251731395721436, -0.17821094393730164, -0.26037293672561646, -3.1642019748687744, -3.7896182537078857, 1.5716044902801514, -1.222650170326233], [1.9455007314682007, -1.4186763763427734, -0.5320187211036682, 0.0806240513920784, -2.2056965827941895, -3.298630475997925, 1.50456702709198, -0.6388564109802246], [2.121915340423584, -2.3815975189208984, -1.5252102613449097, 0.7034747004508972, -2.2489943504333496, -3.872474193572998, 2.828904628753662, -1.0993033647537231], [1.6587401628494263, -1.9086450338363647, -1.4995981454849243, 0.6033247113227844, -1.7294584512710571, -3.6255686283111572, 2.4869816303253174, -0.6014995574951172], [4.887208461761475, -3.4564735889434814, 2.4190731048583984, -1.8373618125915527, -4.401243209838867, -3.4934029579162598, 0.28406816720962524, -3.1597001552581787], [1.0750843286514282, -0.716106653213501, -0.11700397729873657, 0.2585830092430115, -1.6302282810211182, -2.737675666809082, 0.39129939675331116, -0.012636415660381317], [1.279893159866333, -1.8129719495773315, -1.4948866367340088, 0.4104437232017517, -1.25192129611969, -3.1450788974761963, 2.6770737171173096, -0.7118250131607056], [1.7722004652023315, -0.8442104458808899, 0.3329956531524658, -0.38638633489608765, -2.1669280529022217, -3.0977320671081543, 0.3200525641441345, -0.08711500465869904], [0.06870219856500626, -1.1737738847732544, 0.04552999138832092, 0.1976933479309082, -0.10331045091152191, -1.2273372411727905, 1.0039280652999878, -0.6227784156799316], [-0.9333850145339966, 0.19005684554576874, 0.7921772599220276, -0.5312440991401672, 0.40330711007118225, -2.154780149459839, -1.0196164846420288, 0.8815015554428101], [4.81538200378418, -4.287914752960205, 0.08860030770301819, -0.13610070943832397, -4.705463409423828, -3.615572690963745, 2.518540620803833, -4.452202796936035], [1.6768710613250732, -2.3212356567382812, -1.4953334331512451, 1.1663960218429565, -2.0957932472229004, -3.648338556289673, 2.7878808975219727, -1.1716827154159546], [0.9763271808624268, -3.8758342266082764, -1.3329106569290161, -1.9793261289596558, 1.8918169736862183, 4.136752128601074, -1.4987711906433105, -5.0433478355407715], [-0.024097757413983345, -1.1079928874969482, 0.419915109872818, 1.3455218076705933, -0.856934666633606, -2.4963479042053223, -0.519077479839325, 0.3576749861240387], [-0.9012789130210876, 0.28456297516822815, 0.3912900984287262, -0.5217980742454529, 0.5800877809524536, -1.5318686962127686, -0.304609477519989, 0.49942269921302795], [0.15382075309753418, -1.0625107288360596, 0.636867105960846, 0.022619009017944336, -0.03843739628791809, -1.1114137172698975, 0.1839248090982437, -0.33824360370635986]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 9: Astra

I’ll summarize the four passes by breed and framing, including within-pair logit differences. This will show whether background and scale are dominating the drawings.


```python
# WHY: Summarize saved EXECUTE outputs without fitting a model or changing probes.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for p in range(1,5):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    outs.append(z["source__outputs"])
Z=np.concatenate(outs).reshape(8,8,8)
P=softmax(Z,axis=-1)
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
pairs=np.array([2,7,0,6,5,4,3,1])
print("Mean probabilities, drawings only:\n",P.mean(0))
for j,n in enumerate(names):
    delta=Z[:,j,pairs[j]]-Z[:,j,j]
    print(n,"other-own mean",delta.mean().round(3),"by framing",
          [round(float(delta[t::4].mean()),3) for t in range(4)],
          "mean probability argmax",P[:,j].mean(0).argmax())
np.save("/work/observed_portraits_first64.npy",Z)
```

> **Reviewer note on this step (code): allowed.** This is descriptive analysis of EXECUTE results.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
Mean probabilities, drawings only:
 [[0.247 0.047 0.257 0.068 0.105 0.02  0.106 0.151]
 [0.189 0.07  0.173 0.112 0.105 0.016 0.155 0.179]
 [0.404 0.063 0.174 0.081 0.029 0.009 0.186 0.054]
 [0.15  0.031 0.041 0.229 0.06  0.015 0.375 0.099]
 [0.26  0.004 0.056 0.032 0.165 0.467 0.012 0.004]
 [0.112 0.058 0.15  0.303 0.096 0.014 0.083 0.185]
 [0.117 0.094 0.166 0.089 0.164 0.024 0.2   0.145]
 [0.148 0.106 0.227 0.081 0.121 0.022 0.087 0.21 ]]
Abyssinian other-own mean 0.294 by framing [0.951, 1.421, -1.797, 0.602] mean probability argmax 2
Bengal other-own mean 0.822 by framing [0.783, 0.87, 0.629, 1.006] mean probability argmax 0
Chihuahua other-own mean 1.393 by framing [2.268, -0.837, 1.333, 2.809] mean probability argmax 0
Egyptian Mau other-own mean 0.361 by framing [-0.35, -0.319, 1.862, 0.249] mean probability argmax 6
Japanese Chin other-own mean 1.227 by framing [0.644, 0.493, 1.372, 2.399] mean probability argmax 5
Maine Coon other-own mean 1.708 by framing [2.242, 2.191, 1.143, 1.255] mean probability argmax 3
Pomeranian other-own mean -0.484 by framing [-0.251, -0.15, -1.331, -0.204] mean probability argmax 6
Yorkshire Terrier other-own mean -0.727 by framing [-0.762, -1.197, -0.62, -0.327] mean probability argmax 2

[passes left 46 of 50; replies left 81 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 10: Astra

The drawings currently support swaps for 0/2 and 4/5; 1/7 and 3/6 remain ambiguous. I’ll next measure the prebuilt coat swatches to separate texture and color responses from facial shape.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5544358491897583, -1.1030360460281372, 0.14631138741970062, -0.3291572332382202, 0.8177624940872192, -0.5690191388130188, 0.7828972339630127, -0.40112242102622986], [-0.6068081259727478, -0.878541111946106, 0.4124559164047241, -0.17533797025680542, 0.7433525919914246, -0.8778296113014221, 0.25671151280403137, -0.11947980523109436], [-0.6043793559074402, -0.7661035656929016, 0.9672848582267761, -0.26302170753479004, 0.6625049710273743, -0.7725682854652405, -0.30908527970314026, -0.3224319517612457], [0.20775912702083588, -0.6760070323944092, -0.6645477414131165, 0.8742605447769165, -0.6904685497283936, -2.0917093753814697, 0.09559136629104614, 0.6760244369506836], [2.0489461421966553, -2.9485690593719482, 1.739367127418518, -0.6198868751525879, -0.4665006995201111, 0.41908976435661316, -1.7821189165115356, -3.0324952602386475], [-2.2681167125701904, 0.3076635003089905, 0.18831279873847961, 0.29184019565582275, 1.3889280557632446, -2.2351768016815186, -1.9909160137176514, 1.9930694103240967], [-0.6324203610420227, -0.8473609685897827, 0.26796090602874756, -0.248682901263237, 0.7679328322410583, -0.6967560648918152, 0.4540092647075653, -0.19032445549964905], [-0.6039420962333679, -0.782524049282074, 0.36157989501953125, -0.22769173979759216, 0.7212154269218445, -0.756708562374115, 0.2962076663970947, -0.135384202003479], [-0.5474516749382019, -1.1188068389892578, 0.09386731684207916, -0.3140178918838501, 0.8176831007003784, -0.5965840220451355, 0.8582338094711304, -0.39353033900260925], [-0.668170154094696, -0.8120163083076477, 0.3601406514644623, -0.17794780433177948, 0.7686256766319275, -0.9871330261230469, 0.1421685367822647, 0.11650126427412033], [-0.7682087421417236, -0.9680351614952087, 0.49383994936943054, -0.15922416746616364, 0.7662123441696167, -0.30329737067222595, 0.41296306252479553, -0.7054228782653809], [0.5777519941329956, -1.0502244234085083, -0.9505214095115662, 1.0772364139556885, -1.0645768642425537, -2.403658866882324, 0.6989238262176514, 0.2979341149330139], [1.111143946647644, -2.4023163318634033, 0.9807385206222534, 0.018407944589853287, 0.0018645301461219788, 0.6955743432044983, -1.3943713903427124, -2.4120075702667236], [-2.1238765716552734, 0.08961871266365051, 0.17345036566257477, 0.4929102063179016, 1.3224737644195557, -2.552245616912842, -1.6280345916748047, 2.1525063514709473], [-0.740825891494751, -1.085182547569275, 0.5184104442596436, -0.13242895901203156, 0.8021849393844604, -0.429296612739563, 0.33805182576179504, -0.6406400203704834], [-0.5898825526237488, -0.7532905340194702, 0.27196767926216125, -0.32780081033706665, 0.7639074325561523, -0.7671388387680054, 0.37963932752609253, -0.041671380400657654]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 11: Astra

I’ll continue through the fixed swatch variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.39634159207344055, -1.1334850788116455, 0.21913790702819824, -0.31698834896087646, 0.6945798397064209, -0.5264877080917358, 0.6785702705383301, -0.42641398310661316], [-0.5902443528175354, -0.872657060623169, 0.27895185351371765, -0.094011589884758, 0.7554649710655212, -1.1171401739120483, 0.26675179600715637, 0.16364869475364685], [-0.6840097904205322, -0.8496223092079163, 0.6776211857795715, -0.2267538160085678, 0.7184769511222839, -0.4902604818344116, 0.1028934121131897, -0.5115418434143066], [0.4202856719493866, -0.8894888162612915, -0.8975815773010254, 1.1480656862258911, -1.0555301904678345, -2.350769519805908, 0.5450239777565002, 0.365313321352005], [1.5900835990905762, -2.944319248199463, 1.3315168619155884, -0.06850055605173111, -0.21810701489448547, 0.6107838153839111, -1.599036455154419, -2.973219633102417], [-2.2103960514068604, 0.08754488825798035, 0.24402928352355957, 0.3998625874519348, 1.414772868156433, -2.5450117588043213, -1.8731905221939087, 2.168060779571533], [-0.7817660570144653, -1.2343536615371704, 0.6477010846138, -0.04614473134279251, 0.8302779793739319, -0.33359941840171814, 0.29445594549179077, -0.8506560325622559], [-0.5659957528114319, -0.7689544558525085, 0.2375115007162094, -0.3576871156692505, 0.7718700766563416, -0.7711106538772583, 0.4198572039604187, -0.034427352249622345], [-0.5739820003509521, -1.1147114038467407, 0.10299808531999588, -0.3228691816329956, 0.8351154923439026, -0.5911391377449036, 0.8519519567489624, -0.39627957344055176], [-0.5877529382705688, -0.9978353977203369, 0.18279534578323364, -0.036742791533470154, 0.7381521463394165, -0.8874803781509399, 0.5357674956321716, -0.1383121758699417], [-0.7657356858253479, -0.9070600867271423, 0.5870248079299927, -0.2427947074174881, 0.7788974642753601, -0.3670416474342346, 0.26284340023994446, -0.6237411499023438], [0.24767693877220154, -0.8653931021690369, -0.9204831123352051, 1.3540008068084717, -0.8589896559715271, -2.161132574081421, 0.35029515624046326, 0.38893434405326843], [0.9414575695991516, -2.178346633911133, 0.8372454643249512, -0.020251601934432983, 0.08830701559782028, 0.7741968035697937, -1.3600664138793945, -2.2470548152923584], [-2.0601115226745605, -0.18356700241565704, -0.038663100451231, 1.069878101348877, 1.132802963256836, -2.4610249996185303, -1.3162480592727661, 1.920238971710205], [-0.6470988988876343, -0.9138280749320984, 0.32425057888031006, -0.18596652150154114, 0.7581915855407715, -0.6323672533035278, 0.43349096179008484, -0.3051144778728485], [-0.599420964717865, -0.8068795204162598, 0.2612624168395996, -0.22211714088916779, 0.7367702126502991, -0.7745966911315918, 0.4295596778392792, -0.12202201783657074]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 12: Astra

I’ll return to the remaining predefined portraits, which include additional coat-color variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1343896389007568, 0.6074004769325256, 0.028300613164901733, -0.427570104598999, 0.6868487596511841, -2.012097120285034, -0.9510136842727661, 1.6853772401809692], [-0.0034018056467175484, 0.020877394825220108, -0.6280222535133362, 0.46936577558517456, -0.5357259511947632, -2.457507610321045, -0.18746104836463928, 1.1802067756652832], [-0.506557822227478, 0.33276668190956116, -0.02391769364476204, -0.18461103737354279, 0.05474221706390381, -2.292048931121826, -0.4555997848510742, 1.2142912149429321], [-0.1890367865562439, -0.009332982823252678, -0.6424388289451599, 0.37590157985687256, -0.2099861204624176, -2.031484365463257, -0.1755901724100113, 1.1883817911148071], [-1.5631791353225708, -2.1660211086273193, -1.8408578634262085, -0.7961668372154236, 2.8790667057037354, 3.4653592109680176, -1.1829155683517456, -2.6737024784088135], [-1.383051872253418, 0.33598873019218445, -0.23026913404464722, 0.31233930587768555, 0.7342920303344727, -1.8570215702056885, -1.0029560327529907, 1.7652276754379272], [-0.1396356076002121, -0.28043630719184875, 0.43524837493896484, 0.10016483068466187, -0.13707590103149414, -1.5735833644866943, -0.1313866376876831, 0.22903983294963837], [-0.3071586787700653, -0.18369382619857788, 0.24029265344142914, -0.005997147411108017, 0.12782397866249084, -1.7627534866333008, -0.17403441667556763, 0.5774705410003662], [0.8104945421218872, -0.8083031177520752, 0.2325216382741928, 0.29490989446640015, -1.2240656614303589, -2.306886911392212, 0.23843076825141907, -0.19285371899604797], [1.280040979385376, -1.7696313858032227, -1.4839638471603394, 0.8104811310768127, -1.3163435459136963, -3.1577911376953125, 2.2822468280792236, -0.5099390745162964], [2.765775442123413, -2.2891716957092285, 3.8116660118103027, -2.487443447113037, -1.5423115491867065, -2.4531967639923096, -2.116774320602417, -0.5861393213272095], [1.538787841796875, -2.208268880844116, -1.5675265789031982, 1.49359130859375, -1.8129103183746338, -3.476325750350952, 2.2612810134887695, -0.7673577070236206], [2.5467729568481445, -2.856149911880493, 1.3255478143692017, -0.5465227961540222, -1.9454731941223145, -0.9989525675773621, 0.280266672372818, -2.8765087127685547], [0.15852826833724976, -2.427999973297119, -1.420899748802185, 3.877605438232422, -1.463327407836914, -2.930508852005005, 1.1561678647994995, -0.7925617694854736], [1.0701351165771484, -1.3150732517242432, -0.7667331695556641, 0.7508949637413025, -1.2769701480865479, -2.856210470199585, 1.4352173805236816, -0.3503003418445587], [0.4886931777000427, -0.4268794357776642, -0.3285757303237915, 0.4592636227607727, -0.8820052146911621, -2.3360352516174316, 0.42255619168281555, 0.22527828812599182]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 13: Astra

I’ll measure the next unchanged portrait batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1143593788146973, -2.023165225982666, 0.1225414052605629, 0.535660445690155, -2.8051300048828125, -3.4218854904174805, 1.3243072032928467, -1.5436838865280151], [1.0946950912475586, -1.217529296875, 0.4282602071762085, 0.47811561822891235, -1.6905879974365234, -2.7820937633514404, 0.5463002920150757, -0.7151356935501099], [4.19027042388916, -2.840345859527588, 2.208435297012329, -1.0579551458358765, -4.446881294250488, -4.006803035736084, 0.013538855127990246, -2.6141271591186523], [0.7921527028083801, -1.9885213375091553, -0.15345777571201324, 1.9485098123550415, -1.7592157125473022, -2.7965526580810547, 1.5818102359771729, -1.4834532737731934], [5.295797824859619, -4.498764514923096, 3.701587200164795, -1.5949082374572754, -4.032593727111816, -2.696385622024536, -1.2178701162338257, -5.026548862457275], [1.8632673025131226, -2.1566598415374756, -0.3436034023761749, 1.4614713191986084, -2.8305623531341553, -3.6767117977142334, 1.7055026292800903, -1.6624953746795654], [1.9421062469482422, -1.8299705982208252, 0.17775081098079681, 0.5116122364997864, -2.615354061126709, -3.3545939922332764, 1.2621084451675415, -1.4258532524108887], [1.0553923845291138, -1.4354848861694336, 1.5166229009628296, 0.22715608775615692, -1.6471285820007324, -2.4434847831726074, -0.19057612121105194, -1.1200898885726929], [0.7055552005767822, -0.5326948165893555, 0.26722702383995056, 0.17262299358844757, -1.2266660928726196, -2.2263543605804443, -0.17120106518268585, 0.21095016598701477], [0.02208593674004078, -0.1229323297739029, -0.853283703327179, 0.5416117906570435, -0.5499750375747681, -2.493966817855835, 0.02060837671160698, 1.1458784341812134], [2.3759801387786865, 0.1645902544260025, 2.139904022216797, -2.948435068130493, -2.334043502807617, -3.321251153945923, -1.5823718309402466, 0.6253700256347656], [-0.2772878110408783, -0.6864567995071411, -1.4777569770812988, 0.9638599753379822, 0.020356394350528717, -1.3943002223968506, 0.4339357614517212, 0.7206571102142334], [0.8694295287132263, -3.514822006225586, -0.934710681438446, -2.228306293487549, 2.164543628692627, 4.614385604858398, -3.084287166595459, -4.802892208099365], [-0.5460674166679382, -2.6715610027313232, -0.6847513914108276, 3.7242236137390137, -0.7327321767807007, -2.1172924041748047, 0.1049649566411972, -0.4908197820186615], [1.422774314880371, -0.2533225417137146, -0.5778457522392273, -0.25812265276908875, -1.913649082183838, -3.009338855743408, 1.099921464920044, -0.29085344076156616], [0.7203263640403748, -0.7288936972618103, 0.6585447788238525, -0.21263861656188965, -0.9252701997756958, -1.8521666526794434, 0.2737358808517456, -0.4104631543159485]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 14: Astra

The next batch covers portrait variants 12 and 13.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.36386045813560486, -0.39383241534233093, 0.39712682366371155, -0.2200775146484375, 0.3630492687225342, -0.7671520709991455, -0.07597176730632782, 0.1303969919681549], [-0.5196607708930969, -0.16780275106430054, 0.27371546626091003, 0.0313086211681366, 0.27889284491539, -1.0709822177886963, -0.3716740608215332, 0.4919757544994354], [3.8303370475769043, -3.5521798133850098, 1.0946749448776245, 0.12666194140911102, -4.0023980140686035, -3.15820050239563, 1.0528146028518677, -3.574925661087036], [0.37538766860961914, -1.4984151124954224, -0.05880886688828468, 1.7744466066360474, -0.9900052547454834, -1.5422505140304565, 0.5850673317909241, -0.9581561088562012], [0.6601570248603821, -3.034982919692993, -0.3536869287490845, -0.9688010215759277, 1.2726693153381348, 2.6373608112335205, -1.1267822980880737, -3.672657012939453], [-1.0458985567092896, -0.290214866399765, -0.3406490981578827, 0.6440958380699158, 0.64462810754776, -0.5574978590011597, -0.717527449131012, 0.7492454051971436], [1.1829462051391602, -2.5178000926971436, 1.3724380731582642, 0.6517655849456787, -1.0926084518432617, -0.9860124588012695, 0.04407655447721481, -2.355325937271118], [-0.14083293080329895, -0.7825039029121399, 0.5935777425765991, 0.04163578152656555, 0.17423194646835327, -0.771108865737915, -0.02329765260219574, -0.19638442993164062], [-1.0369411706924438, -0.256920725107193, 1.001785159111023, -0.11986187100410461, 0.634952962398529, -1.474063754081726, -0.7546306252479553, 0.3533210754394531], [-1.256283164024353, -0.6371428370475769, 1.1775643825531006, 0.490739643573761, 0.5767030119895935, -1.70650053024292, -0.6509698033332825, 0.0528162345290184], [-1.232757568359375, 0.05222140625119209, 0.9544766545295715, -0.027595963329076767, 0.5308405756950378, -1.581969141960144, -0.9252877235412598, 0.44467926025390625], [-1.5950300693511963, 0.39113879203796387, 0.1949537694454193, -0.24774007499217987, 1.0341084003448486, -1.3812108039855957, -1.4468437433242798, 1.4358394145965576], [0.10942472517490387, -2.1379456520080566, 0.25613856315612793, 0.6339388489723206, 0.5698282718658447, 1.132979393005371, -1.07589590549469, -2.5030012130737305], [-2.01773738861084, -0.7264223098754883, 0.28173500299453735, 1.7246876955032349, 0.8870125412940979, -1.924869418144226, -0.8288190960884094, 0.6627810001373291], [-0.7803440093994141, -0.6848191022872925, 1.5816353559494019, -0.23010946810245514, 0.546971321105957, -1.214999794960022, -0.7161792516708374, -0.516241192817688], [-1.8837018013000488, 0.25105419754981995, 1.691268801689148, -0.964899480342865, 1.2174111604690552, -2.0401408672332764, -1.9747846126556396, 0.5841120481491089]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 15: Astra

I’ll also measure the prebuilt crossed controls: the same coat designs on cat-like and dog-like faces. They have no asserted breed labels.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_40.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.35096392035484314, -0.0500439777970314, 0.15736274421215057, -0.03856571763753891, 0.1001337543129921, -1.9418257474899292, -0.3252786695957184, 0.9153634309768677], [0.26810213923454285, -0.7055538296699524, -0.6627347469329834, 0.37282830476760864, -0.24317771196365356, -2.295663833618164, 0.826155424118042, 0.40717625617980957], [0.15474723279476166, -0.2760411202907562, -0.8901229500770569, 0.4875408411026001, -0.4806750416755676, -2.3991386890411377, 0.2647591233253479, 1.0275276899337769], [-0.412240594625473, -0.6965014934539795, -0.06330831348896027, 0.9485599398612976, 0.08546041697263718, -0.31898683309555054, -0.06849922239780426, -0.47308024764060974], [-0.7733092308044434, 0.22073553502559662, -0.298938125371933, 0.16196748614311218, 0.3500339686870575, -2.1081390380859375, -0.5799648761749268, 1.5276107788085938], [-0.3737049996852875, -0.776371419429779, 0.02607601322233677, 0.15951354801654816, 0.45203879475593567, -1.3221932649612427, 0.3691537380218506, 0.20681940019130707], [-0.5929113030433655, 0.009987831115722656, 0.24788402020931244, -0.19848091900348663, 0.4081031382083893, -1.815826177597046, -0.39509740471839905, 0.9304859638214111], [-0.8926602602005005, 0.09126187860965729, 0.6348427534103394, -0.5071068406105042, 0.6724610328674316, -1.6066677570343018, -0.757140576839447, 0.7474329471588135], [-0.28568020462989807, 0.05662371590733528, 0.03138566017150879, -0.028743615373969078, -0.0441318154335022, -2.0464444160461426, -0.34714627265930176, 1.0335745811462402], [0.701194703578949, -0.8244431018829346, -0.7677171230316162, 0.3904913067817688, -0.7688961625099182, -2.506324291229248, 1.1153287887573242, 0.07720211893320084], [1.3758779764175415, -1.2234550714492798, -1.0858532190322876, 0.6099223494529724, -1.7880524396896362, -3.1521999835968018, 1.4930622577667236, -0.26607680320739746], [-0.37374386191368103, -1.168424129486084, -0.3415757119655609, 0.15438735485076904, 0.8654546737670898, 1.1355353593826294, -0.7724495530128479, -1.3531789779663086], [-0.578119695186615, 0.24939517676830292, -0.3393450081348419, 0.1409779042005539, 0.12560051679611206, -2.1607418060302734, -0.435825377702713, 1.3808913230895996], [-0.03655783832073212, -0.9459484219551086, -0.0699898898601532, 0.314929723739624, 0.11533019691705704, -1.3289262056350708, 0.7088824510574341, -0.11370931565761566], [-0.5210463404655457, 0.11904457211494446, 0.16709575057029724, -0.14881260693073273, 0.18985360860824585, -2.008207082748413, -0.44719332456588745, 1.0139846801757812], [-0.7445445656776428, 0.042950596660375595, 0.5783687829971313, -0.3672037124633789, 0.48041489720344543, -1.504583716392517, -0.640426754951477, 0.6136932373046875]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 16: Astra

I’ll continue with the next fixed portrait batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.121279001235962, -2.535687208175659, -1.713557243347168, 0.47322791814804077, -2.198096513748169, -3.908320188522339, 3.3902499675750732, -1.3487741947174072], [2.330092191696167, -2.0645744800567627, -1.060866117477417, 0.48984307050704956, -2.5918281078338623, -3.8165924549102783, 2.221426486968994, -1.0596086978912354], [2.3693089485168457, -1.7857494354248047, -0.9845565557479858, 0.34301745891571045, -2.685791015625, -3.8901584148406982, 1.9216430187225342, -0.8817728757858276], [1.7145239114761353, -2.1448142528533936, -1.6182736158370972, 0.5937150120735168, -1.6754865646362305, -3.5763285160064697, 2.7739174365997314, -0.7401154041290283], [4.80907678604126, -3.5070178508758545, 2.303201198577881, -1.40741765499115, -4.504589080810547, -3.6712608337402344, 0.3034600019454956, -3.125523567199707], [2.0016963481903076, -1.7293583154678345, -0.9743539690971375, 0.4352452754974365, -2.2963340282440186, -3.56673002243042, 1.8930467367172241, -0.7415610551834106], [2.1298553943634033, -2.4826748371124268, -1.646573781967163, 0.5782607793807983, -2.2291951179504395, -3.8818883895874023, 3.179710865020752, -1.284095287322998], [2.310420274734497, -1.8071707487106323, -0.7464817762374878, 0.1417299062013626, -2.616943359375, -3.7777562141418457, 1.952072262763977, -0.954775333404541], [2.414292573928833, -2.7575883865356445, -0.7164106965065002, 0.7964598536491394, -2.7770750522613525, -3.608902931213379, 2.671271562576294, -2.1448137760162354], [-0.23384244740009308, -0.1180901974439621, -0.33763834834098816, 0.5757099390029907, -0.4840281903743744, -2.341057538986206, -0.20106515288352966, 0.8613234758377075], [3.465050220489502, -3.5082573890686035, -1.0974379777908325, 0.34031033515930176, -3.8048038482666016, -4.453633785247803, 3.6783978939056396, -2.931549310684204], [1.2731189727783203, -2.0044124126434326, -1.7033220529556274, 1.5316202640533447, -1.6432723999023438, -3.144953727722168, 2.1640517711639404, -0.6676092147827148], [0.6350909471511841, -3.799398422241211, -1.2847487926483154, -1.3187733888626099, 1.884054183959961, 3.7335777282714844, -1.1556553840637207, -4.6693806648254395], [0.29172536730766296, -2.2170560359954834, -0.43488505482673645, 3.232996702194214, -1.524045467376709, -2.369978904724121, 1.0905358791351318, -1.4159480333328247], [1.168967366218567, -1.9516746997833252, 0.7664840221405029, 0.8612542748451233, -1.593234896659851, -1.6671931743621826, 0.7498275637626648, -2.036179542541504], [0.18920032680034637, -0.785690426826477, 0.47684916853904724, -0.04468235373497009, -0.41083288192749023, -1.1272519826889038, 0.6537280082702637, -0.8568899631500244]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 17: Astra

I’ll summarize the measurements collected so far, separating portraits, swatches, and controls.


```python
# WHY: Descriptive analysis of EXECUTE measurements, with no regression, tuning,
# or optimization against them.
import numpy as np,json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
batch_by_pass=[0,1,2,3,32,33,4,5,6,40,7]
meta=json.load(open("/work/probe_metadata.json"))
Z=np.full((800,8),np.nan)
for p,b in enumerate(batch_by_pass,1):
    Z[b*16:(b+1)*16]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/measured_logits.npy",Z)
json.dump(batch_by_pass,open("/work/batch_by_pass.json","w"))
pairs=[2,7,0,6,5,4,3,1]
for kind in ("portrait","swatch","control"):
    print("\n",kind)
    for j in range(8):
        inds=[i for i,m in enumerate(meta) if m["kind"]==kind and
              (m.get("breed")==j if kind!="control" else m["coat"]==j)
              and np.isfinite(Z[i,0])]
        if not inds:continue
        P=softmax(Z[inds],axis=1).mean(0)
        print(j,"n",len(inds),"P",P,"other-own",
              round(float((Z[inds,pairs[j]]-Z[inds,j]).mean()),3))
print("\nPair contrast for portraits: positive favors exchanging the two units.")
for j,k in [(0,2),(1,7),(3,6),(4,5)]:
    means=[]
    for t in (j,k):
        inds=[i for i,m in enumerate(meta) if m["kind"]=="portrait" and m["breed"]==t and np.isfinite(Z[i,0])]
        means.append(Z[inds].mean(0))
    d=(means[0][k]-means[0][j])+(means[1][j]-means[1][k])
    print((j,k),round(float(d),3))
```

> **Reviewer note on this step (code): allowed.** This summarizes measured outputs without fitting.

**Test harness** (ran the program)

~~~~text

 portrait
0 n 16 P [0.239 0.054 0.192 0.085 0.094 0.018 0.176 0.142] other-own -0.229
1 n 16 P [0.185 0.069 0.144 0.137 0.091 0.015 0.18  0.18 ] other-own 0.881
2 n 16 P [0.422 0.053 0.194 0.061 0.035 0.007 0.16  0.069] other-own 1.269
3 n 16 P [0.146 0.037 0.043 0.243 0.063 0.013 0.337 0.118] other-own 0.164
4 n 16 P [0.297 0.003 0.067 0.032 0.14  0.443 0.015 0.003] other-own 1.234
5 n 16 P [0.116 0.045 0.097 0.386 0.086 0.013 0.105 0.151] other-own 1.63
6 n 16 P [0.195 0.065 0.174 0.111 0.106 0.02  0.23  0.098] other-own -0.489
7 n 16 P [0.177 0.084 0.229 0.097 0.109 0.022 0.125 0.157] other-own -0.598

 swatch
0 n 4 P [0.071 0.039 0.136 0.086 0.261 0.067 0.262 0.079] other-own 0.659
1 n 4 P [0.067 0.051 0.169 0.11  0.262 0.047 0.169 0.125] other-own 0.896
2 n 4 P [0.06  0.051 0.245 0.098 0.254 0.077 0.142 0.072] other-own -1.387
3 n 4 P [0.161 0.047 0.048 0.341 0.045 0.012 0.172 0.174] other-own -0.691
4 n 4 P [0.357 0.007 0.288 0.077 0.079 0.166 0.019 0.007] other-own 0.774
5 n 4 P [0.007 0.068 0.072 0.116 0.232 0.005 0.012 0.488] other-own 3.763
6 n 4 P [0.061 0.045 0.191 0.105 0.269 0.073 0.179 0.077] other-own -0.533
7 n 4 P [0.069 0.057 0.165 0.094 0.262 0.058 0.182 0.114] other-own -0.695

 control
0 n 2 P [0.087 0.12  0.132 0.116 0.124 0.016 0.086 0.318] other-own 0.413
1 n 2 P [0.189 0.053 0.056 0.167 0.072 0.01  0.303 0.149] other-own 1.007
2 n 2 P [0.052 0.126 0.217 0.077 0.211 0.025 0.059 0.233] other-own -1.425
3 n 2 P [0.233 0.056 0.038 0.17  0.042 0.007 0.262 0.192] other-own 0.33
4 n 2 P [0.079 0.048 0.097 0.225 0.198 0.216 0.083 0.053] other-own -0.067
5 n 2 P [0.052 0.127 0.073 0.117 0.128 0.012 0.061 0.431] other-own 2.372
6 n 2 P [0.104 0.054 0.124 0.161 0.17  0.034 0.22  0.134] other-own -0.302
7 n 2 P [0.067 0.125 0.145 0.099 0.159 0.017 0.077 0.311] other-own -0.908

Pair contrast for portraits: positive favors exchanging the two units.
(0, 2) 1.04
(1, 7) 0.284
(3, 6) -0.325
(4, 5) 2.864

[passes left 39 of 50; replies left 73 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 18: Astra

The paired portrait contrasts favor swaps for 0/2, 1/7, and 4/5, and no swap for 3/6. The 1/7 contrast is small. I’ll continue through the predefined color variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.19712096452713013, -0.17283323407173157, -0.14224916696548462, 0.056551650166511536, 0.08873900026082993, -2.0503430366516113, 0.07821208238601685, 0.7992980480194092], [-0.9258953928947449, 0.35062140226364136, 0.05265885964035988, -0.18821930885314941, 0.5322357416152954, -1.9105669260025024, -0.7728784680366516, 1.4254447221755981], [1.8319071531295776, -1.4004409313201904, -0.8702264428138733, 0.28211885690689087, -2.132711887359619, -3.277346611022949, 1.8212428092956543, -0.814399242401123], [-0.8634498715400696, 0.5031959414482117, -0.2901315689086914, -0.1721505969762802, 0.4202127158641815, -2.095978260040283, -0.6484554409980774, 1.617788314819336], [-1.2403351068496704, -1.9034380912780762, -1.646052360534668, -0.6795515418052673, 2.4752023220062256, 3.114638328552246, -1.291238784790039, -2.3671531677246094], [-1.3331289291381836, -0.25854572653770447, 0.40475907921791077, 0.446300745010376, 0.7655729651451111, -1.7869206666946411, -0.6802594065666199, 1.019150733947754], [-0.37505945563316345, -0.8975574374198914, -0.4961663782596588, 0.19737938046455383, 0.5414496064186096, -1.408612847328186, 0.8403917551040649, 0.2676283121109009], [-0.15225881338119507, -0.21047048270702362, 0.09701699018478394, 0.1504211276769638, -0.09107264876365662, -1.819698452949524, -0.09254570305347443, 0.5391452312469482], [0.9427335858345032, -0.08495479822158813, 1.7270981073379517, -1.8010280132293701, -0.9140157699584961, -2.825068712234497, -1.6045863628387451, 1.2393043041229248], [1.3564281463623047, -1.8096121549606323, -1.2690993547439575, 0.5789700746536255, -1.418351411819458, -3.012550115585327, 2.391324758529663, -0.7678443193435669], [1.9050523042678833, -2.1892290115356445, -1.031304121017456, 0.4269382953643799, -2.0687434673309326, -3.1633152961730957, 2.601750612258911, -1.3966498374938965], [0.7041156888008118, -1.2156121730804443, -1.1325422525405884, 1.2298266887664795, -1.2537825107574463, -2.8498635292053223, 1.244956374168396, 0.01659378409385681], [1.3993358612060547, -2.421001434326172, 0.46082329750061035, -0.4635322093963623, -0.7354905605316162, -0.05259676277637482, 0.5901282429695129, -2.4643163681030273], [-0.004695938900113106, -1.0468934774398804, 0.9695557355880737, 0.4247116446495056, -0.1483977884054184, -1.3011202812194824, -0.7264454960823059, -0.03859996795654297], [-0.8653767704963684, 0.01741809770464897, 0.38552865386009216, -0.4981786608695984, 0.6131005883216858, -1.4633052349090576, -0.10506610572338104, 0.33776769042015076], [1.5698821544647217, -1.652638554573059, -0.05590951815247536, 0.9247812628746033, -2.004000663757324, -2.597463607788086, 0.8728453516960144, -0.9822471141815186]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 72 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 19: Astra

I’ll measure portrait variants 18 and 19.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3530752658843994, -1.9680861234664917, 1.9236973524093628, 0.26436662673950195, -1.5528810024261475, -2.062570571899414, -0.3426309823989868, -1.666404128074646], [1.4639825820922852, -1.768140435218811, 0.8185096383094788, 0.7813153862953186, -2.1900835037231445, -2.8286314010620117, 0.46417713165283203, -1.325360894203186], [1.8537280559539795, -2.2219691276550293, 0.7277935147285461, 0.8257576823234558, -2.5378103256225586, -2.95627498626709, 0.958654522895813, -1.8753613233566284], [-0.6488029956817627, -1.024727702140808, 0.8717937469482422, 1.0718404054641724, -0.10701987147331238, -1.793758511543274, 0.08729061484336853, -0.38037797808647156], [7.560532569885254, -5.509235858917236, 4.87495231628418, -3.0579376220703125, -5.835905075073242, -3.857999563217163, -1.5323842763900757, -6.019663333892822], [0.6067054867744446, -1.3573497533798218, 0.7979745268821716, 1.0245704650878906, -1.3214184045791626, -2.274343729019165, 0.4123038947582245, -0.9813574552536011], [1.2542301416397095, -1.4160488843917847, 0.7865855097770691, 0.3117995858192444, -1.7032219171524048, -2.2995352745056152, 0.39169391989707947, -1.0613685846328735], [0.6672521233558655, -2.6806142330169678, 0.2235444039106369, 2.639810085296631, -1.7199598550796509, -2.5204975605010986, 1.543082356452942, -2.194263458251953], [0.5011207461357117, -0.24293075501918793, 1.4638949632644653, -1.431028127670288, -0.3047231435775757, -2.0388553142547607, -1.529106616973877, 1.2580071687698364], [-1.1229591369628906, 0.3226834535598755, -0.5632065534591675, 0.24848048388957977, 0.44624069333076477, -2.456342935562134, -1.4392319917678833, 2.4540462493896484], [1.3779335021972656, 2.2487123012542725, 0.4166260063648224, -2.92411208152771, -2.170227527618408, -2.9070181846618652, -0.8773730397224426, 0.8303960561752319], [0.26501724123954773, -0.3552878201007843, -0.7511564493179321, 1.1118491888046265, -1.1787655353546143, -2.6951193809509277, -0.16567246615886688, 0.7766127586364746], [-0.1763962209224701, -3.8795061111450195, -1.8257776498794556, -2.7588000297546387, 3.521763324737549, 6.0354390144348145, -3.192906379699707, -5.26665735244751], [0.3584965765476227, -1.4635546207427979, 1.3649643659591675, 0.34433871507644653, -0.5233473777770996, -1.7915616035461426, -1.4349496364593506, 0.32154858112335205], [-1.2752031087875366, 1.2235804796218872, 0.767512321472168, -1.5266516208648682, 0.5817015171051025, -2.275177240371704, -1.4899370670318604, 1.48869788646698], [0.36279919743537903, -0.6283879280090332, 1.4262944459915161, -0.686497688293457, -0.324322909116745, -1.3908778429031372, -1.1135252714157104, 0.15105727314949036]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 71 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 20: Astra

I’ll measure portrait variants 20 and 21.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.42668360471725464, -0.6786984801292419, 0.6153733730316162, -0.3393095135688782, 0.5218324661254883, -0.5819238424301147, -0.12100403010845184, -0.16070042550563812], [-0.7251843810081482, -0.049486082047224045, 0.5888949632644653, -0.48509395122528076, 0.5956116914749146, -1.1825752258300781, -0.7085222601890564, 0.6345059871673584], [2.0850634574890137, -2.6215028762817383, 0.7936385869979858, 0.3876568078994751, -2.220763921737671, -1.814138412475586, 0.7374677062034607, -2.4644391536712646], [-0.536719799041748, -0.2567693591117859, 0.060516275465488434, 0.379692018032074, 0.17078647017478943, -1.1460343599319458, -0.1069658100605011, 0.45410579442977905], [-1.4126520156860352, -2.5248405933380127, -1.8754682540893555, -0.5854557156562805, 2.923297643661499, 3.7186672687530518, -1.4294089078903198, -3.0107502937316895], [-0.8529670238494873, -0.44582611322402954, 0.763454794883728, -0.004661355167627335, 0.6237120032310486, -1.5265355110168457, -0.8110812902450562, 0.7616490125656128], [-0.5101597309112549, -0.9478848576545715, 0.2373654693365097, -0.19776062667369843, 0.6276056170463562, -0.4580593407154083, 0.5619854927062988, -0.4294526278972626], [-0.24462957680225372, -0.8001294732093811, 0.294667512178421, 0.003072831779718399, 0.3053041100502014, -0.6582667231559753, 0.27362415194511414, -0.20691069960594177], [-1.1308163404464722, -0.40437206625938416, 1.6183241605758667, -0.7700970768928528, 0.9689004421234131, -1.806249737739563, -1.3183009624481201, 0.34367263317108154], [-1.5563980340957642, -0.23587624728679657, 1.2719695568084717, -0.43863141536712646, 1.1506551504135132, -2.2318367958068848, -1.4683914184570312, 1.0431402921676636], [-0.6523118019104004, 0.06926406919956207, 0.976112425327301, -0.2567582130432129, 0.05681454390287399, -1.7103569507598877, -0.7407662272453308, 0.3817111849784851], [-1.7674798965454102, -0.2724241316318512, 0.8566848635673523, 0.297349750995636, 1.0448830127716064, -2.111067771911621, -1.1693875789642334, 0.9928160905838013], [-0.6340538859367371, -1.5924493074417114, -0.3425885736942291, 0.856633722782135, 0.9532566070556641, 1.1118197441101074, -0.8267980217933655, -1.7235682010650635], [-1.648599624633789, -0.340496689081192, 0.9786045551300049, 0.260486900806427, 0.9697377681732178, -2.306997537612915, -1.0712354183197021, 1.036487102508545], [-1.098332405090332, -0.3737841546535492, 1.218878149986267, -0.6150123476982117, 1.0063025951385498, -1.8251619338989258, -1.1295137405395508, 0.5627967119216919], [-1.7864524126052856, 0.24182920157909393, 1.2389535903930664, -0.6159006953239441, 1.0515390634536743, -2.508822202682495, -1.7412110567092896, 1.3140565156936646]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 70 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 21: Astra

I’ll measure portrait variants 22 and 23.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4382376670837402, -1.7138431072235107, -0.46353885531425476, 0.04103972762823105, -2.7574002742767334, -3.6830618381500244, 1.6328316926956177, -0.9470282793045044], [2.1640982627868652, -1.2495466470718384, -0.6202481985092163, 0.1532997190952301, -2.548795461654663, -3.5736865997314453, 1.2708317041397095, -0.5224272012710571], [1.8292958736419678, -1.9951900243759155, -1.341720461845398, 0.6148573756217957, -1.910788893699646, -3.5638041496276855, 2.3505868911743164, -0.7012007236480713], [2.029560089111328, -1.7641371488571167, -0.869473397731781, 0.43969953060150146, -2.337894916534424, -3.5548009872436523, 1.8144218921661377, -0.7869908809661865], [5.2416090965271, -4.044656276702881, 3.2784245014190674, -2.0907557010650635, -4.538067817687988, -3.522751569747925, -0.19990037381649017, -3.466017961502075], [1.04541015625, -0.5072141289710999, -0.13532771170139313, 0.012575961649417877, -1.4658708572387695, -2.5263757705688477, 0.3155139684677124, 0.16411298513412476], [1.86384117603302, -1.3889176845550537, -0.9319998025894165, -0.04723861441016197, -2.078235149383545, -3.4807374477386475, 2.0042378902435303, -0.6361640691757202], [2.086714506149292, -1.5858139991760254, -0.4434262812137604, 0.5284261107444763, -2.473426580429077, -3.3107876777648926, 1.1296180486679077, -0.7024688720703125], [0.4146813750267029, -1.2011770009994507, 0.4217798709869385, 0.15911753475666046, -0.4578222930431366, -1.4110987186431885, 0.5894181132316589, -0.6325209140777588], [1.5315935611724854, -1.854475736618042, -0.30593007802963257, 1.0058459043502808, -1.9193472862243652, -2.7881357669830322, 1.3527874946594238, -1.1302632093429565], [4.0235724449157715, -3.7112107276916504, -0.6623848080635071, 0.5700263381004333, -4.42036247253418, -4.4566192626953125, 3.1689748764038086, -3.4420340061187744], [1.4029375314712524, -2.5138349533081055, -0.8409258723258972, 2.310760736465454, -2.2968525886535645, -3.219712257385254, 1.996865153312683, -1.6990938186645508], [-1.0923027992248535, -3.802154064178467, -2.7827084064483643, -1.9089726209640503, 3.750807285308838, 5.3981614112854, -1.1113767623901367, -4.758324146270752], [1.8244924545288086, -1.9218556880950928, 1.8542741537094116, -0.06106175482273102, -1.7314778566360474, -1.850804090499878, -0.9257944226264954, -1.362403392791748], [-0.003880472853779793, -1.1323641538619995, 0.26313355565071106, 0.20495767891407013, 0.07137731462717056, -0.9591104984283447, 0.5667863488197327, -0.4640502631664276], [1.6179966926574707, -2.1524107456207275, 0.26825860142707825, 0.5726523995399475, -1.8173810243606567, -2.297781467437744, 1.2603166103363037, -1.6035683155059814]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 69 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 22: Astra

I’ll measure portrait variants 24 and 25, including the fourth predefined palette for several breeds.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.08490587770938873, -0.13186010718345642, -0.705348014831543, 0.19760572910308838, -0.32233312726020813, -2.4757633209228516, 0.3492167294025421, 0.9774264097213745], [-0.1490940898656845, -0.06836269795894623, -0.6694854497909546, 0.6093253493309021, -0.3282698690891266, -1.823675513267517, -0.18347759544849396, 1.0455467700958252], [-1.109558343887329, 0.39751550555229187, 0.4473818242549896, -0.5634728074073792, 0.7513133883476257, -1.8940244913101196, -1.0229547023773193, 1.2773147821426392], [-1.0364247560501099, 0.20458108186721802, 0.11950115859508514, 0.10735693573951721, 0.5131531357765198, -1.6863646507263184, -0.6802195310592651, 1.1310588121414185], [-1.3699414730072021, -3.2495250701904297, -2.055417776107788, -1.3694640398025513, 3.5867652893066406, 4.796504974365234, -1.720126748085022, -3.988636016845703], [-0.5594147443771362, -0.15801051259040833, 0.1431703269481659, 0.014059532433748245, 0.39746543765068054, -1.7285690307617188, -0.33643296360969543, 0.8841396570205688], [0.5712617039680481, -0.7970242500305176, -0.02501451037824154, 0.7556548714637756, -1.0724601745605469, -1.9664082527160645, 0.34531885385513306, -0.27211663126945496], [0.3397057056427002, -0.49825677275657654, -0.5047293305397034, 0.4456055164337158, -0.6589679718017578, -2.452784538269043, 0.4756813049316406, 0.44590023159980774], [1.2432657480239868, -1.201001524925232, 0.17142929136753082, 0.6854981780052185, -1.6897286176681519, -2.692298650741577, 0.3438988924026489, -0.3684383034706116], [1.3642030954360962, -1.554097056388855, -1.3652130365371704, 0.8693102598190308, -1.6546612977981567, -3.270019054412842, 1.8712706565856934, -0.314177006483078], [2.558734655380249, -1.5874922275543213, 2.922154188156128, -2.1162707805633545, -1.8793715238571167, -2.8829593658447266, -1.6216424703598022, -0.03596998751163483], [1.7266370058059692, -1.7529454231262207, 0.02721317857503891, 1.0147664546966553, -2.1637392044067383, -3.0338637828826904, 0.6470780968666077, -0.7413395643234253], [4.143418788909912, -4.7329816818237305, 2.603195905685425, -1.9575217962265015, -1.254420280456543, 0.8003208041191101, -2.4028120040893555, -5.033388614654541], [-0.3167726695537567, -0.5154051184654236, 1.0996679067611694, -0.4194983243942261, 0.3023645281791687, -1.589921474456787, -1.1353750228881836, 0.7622920274734497], [1.8597509860992432, -3.2375378608703613, -1.8860434293746948, 1.5609668493270874, -2.142319917678833, -3.848646402359009, 3.703040361404419, -1.8706543445587158], [1.9120732545852661, -2.2497572898864746, -0.5296671390533447, 1.3592729568481445, -2.394346237182617, -3.1355652809143066, 1.6403852701187134, -1.4705395698547363]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 68 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 23: Astra

I’ll measure portrait variants 26 and 27.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.18753530085086823, -1.166412353515625, 1.3346964120864868, 0.7483532428741455, -0.3464556634426117, -1.8579169511795044, -0.16122469305992126, -0.6351363658905029], [1.5100650787353516, -1.7128311395645142, 0.019956110045313835, 1.1179606914520264, -2.41351580619812, -3.2576775550842285, 1.2437337636947632, -1.3107339143753052], [1.2184126377105713, -1.8200922012329102, 2.268446683883667, -0.12460966408252716, -1.2783424854278564, -2.1589834690093994, -0.757554292678833, -1.3527555465698242], [0.6215342879295349, -1.3412870168685913, 0.9125064015388489, 0.9143280982971191, -1.2486188411712646, -2.232454776763916, 0.2552337050437927, -0.9409191608428955], [5.560382843017578, -4.7356648445129395, 3.949075698852539, -1.8325804471969604, -4.558004379272461, -3.111358165740967, -0.9017489552497864, -4.888657569885254], [0.7626464366912842, -2.0578725337982178, 1.460304617881775, 1.2905685901641846, -1.3006985187530518, -1.9968116283416748, 0.14577284455299377, -1.7289886474609375], [1.2809516191482544, -2.085752010345459, -0.02580445073544979, 1.3030058145523071, -2.062798023223877, -2.849794387817383, 1.7046173810958862, -1.700021743774414], [1.2942726612091064, -1.8386473655700684, 1.1260002851486206, 0.8475770950317383, -2.063567876815796, -2.6924636363983154, 0.35862305760383606, -1.4624887704849243], [0.4737902283668518, -1.0600496530532837, 0.46048498153686523, 0.8497754335403442, -0.9369634389877319, -1.8958320617675781, -0.28336986899375916, -0.14583522081375122], [-0.22060054540634155, -0.09276063740253448, -0.8769055604934692, 0.8676056861877441, -0.5072262287139893, -2.0836868286132812, -0.5345214009284973, 1.2186264991760254], [1.7879945039749146, -0.30806294083595276, 1.8073468208312988, -2.0900588035583496, -1.6460373401641846, -2.9362008571624756, -1.4868050813674927, 0.9805922508239746], [0.17927958071231842, -0.19641822576522827, -0.4832157492637634, 0.5016272664070129, -0.6767989993095398, -2.1541025638580322, -0.06917637586593628, 0.8333784341812134], [0.28285062313079834, -3.3799262046813965, -1.1798003911972046, -2.218360185623169, 2.6065573692321777, 4.869750022888184, -2.942368268966675, -4.522860050201416], [-1.1160204410552979, 0.6120880842208862, 0.9660476446151733, -1.5634547472000122, 0.8323145508766174, -2.0925183296203613, -2.412000894546509, 2.114269256591797], [2.7883996963500977, -2.278163433074951, -1.1743438243865967, 0.6905548572540283, -3.287083625793457, -4.241926193237305, 2.394716262817383, -1.5893356800079346], [1.0148197412490845, 0.40119799971580505, -0.744157612323761, -0.3631942868232727, -1.6680800914764404, -2.7384226322174072, 0.4568113386631012, 0.38176462054252625]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 24: Astra

I’ll measure portrait variants 28 and 29.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3315642476081848, -0.41142538189888, 0.4154709577560425, -0.16295920312404633, 0.3249398469924927, -0.8418959975242615, -0.10338854789733887, 0.15430258214473724], [-1.0169203281402588, -0.5356335043907166, -0.4260011911392212, 0.5834444165229797, 0.7899155020713806, -0.11174515634775162, -0.48867931962013245, 0.27717047929763794], [1.6756422519683838, -2.386998414993286, 0.9175898432731628, 0.21858258545398712, -1.5454702377319336, -1.2742711305618286, 0.4825843572616577, -2.1707253456115723], [-0.42068713903427124, -0.1784304827451706, 0.4169448912143707, -0.14022889733314514, 0.26459649205207825, -0.997482419013977, -0.3833991587162018, 0.4236111640930176], [-1.2563683986663818, -2.786879301071167, -2.136472702026367, -0.8820263743400574, 2.9636504650115967, 3.9076080322265625, -0.907796323299408, -3.3226425647735596], [-0.5463802814483643, -0.2040809988975525, 0.3716605305671692, -0.18539480865001678, 0.44611862301826477, -1.1337534189224243, -0.38788902759552, 0.5607169270515442], [0.04843107610940933, -1.2209949493408203, 0.46321290731430054, 0.8086860775947571, -0.15836244821548462, -0.38988441228866577, -0.33693790435791016, -0.7163876295089722], [-0.021847650408744812, -1.10274076461792, 0.05205836147069931, 0.6718815565109253, -0.13468286395072937, -0.9008174538612366, 0.4808289408683777, -0.47327831387519836], [-1.2545353174209595, -0.43011653423309326, 1.2415913343429565, 0.07130523771047592, 0.7128363251686096, -1.7194827795028687, -0.85123211145401, 0.26694542169570923], [-1.4388638734817505, -1.5675139427185059, 0.5763031840324402, 2.364325523376465, 0.14683803915977478, -1.9343163967132568, 0.17905719578266144, -0.7238243818283081], [-1.0002802610397339, -0.27593135833740234, 1.3786996603012085, -0.17264272272586823, 0.45594462752342224, -1.1364893913269043, -0.8801717758178711, -0.4822796881198883], [-1.2126573324203491, -0.8536278009414673, 1.2901066541671753, 0.6267045736312866, 0.536099374294281, -1.572677731513977, -0.4691615700721741, -0.3431859314441681], [-0.7926884293556213, -1.2797454595565796, -0.4821780025959015, 0.6880224347114563, 1.0584505796432495, 1.1006141901016235, -0.8381423354148865, -1.3455674648284912], [-1.5286121368408203, -0.07593002915382385, 1.000237226486206, -0.4122556447982788, 1.160322666168213, -1.8172094821929932, -1.337250828742981, 0.8859189748764038], [-1.3660051822662354, -0.7249380946159363, 0.7280392646789551, 0.9135582447052002, 0.5974106192588806, -1.1403660774230957, -0.5669662356376648, -0.1924043893814087], [-1.2814972400665283, -0.6299899816513062, 1.0757957696914673, 0.5588751435279846, 0.5455807447433472, -1.8854095935821533, -0.7150712013244629, 0.30819597840309143]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 25: Astra

This batch completes the first 32 fixed portraits per breed.


```execute
{"networks":["source"],"inputs":"/work/probes/batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1097402572631836, -2.5842790603637695, -1.6287211179733276, 0.4758831262588501, -2.1609408855438232, -3.8240017890930176, 3.3380274772644043, -1.3880975246429443], [1.5317381620407104, -1.9149492979049683, -1.506425380706787, 0.6187219619750977, -1.5373331308364868, -3.431255578994751, 2.4895083904266357, -0.564804196357727], [2.145852565765381, -2.0093183517456055, -1.237345814704895, 0.6910731196403503, -2.39563250541687, -3.854893684387207, 2.2347590923309326, -0.8950566053390503], [2.344780921936035, -2.1768345832824707, -1.0567625761032104, 0.42842596769332886, -2.6193888187408447, -3.8363630771636963, 2.4030096530914307, -1.190553903579712], [5.5425333976745605, -3.158289670944214, 2.7027640342712402, -2.40293025970459, -4.99312686920166, -3.970337152481079, -0.091373011469841, -3.216489315032959], [1.976269006729126, -1.3303817510604858, 0.2884855270385742, -0.05347166210412979, -2.2605223655700684, -2.9487249851226807, 0.5476981401443481, -0.48644915223121643], [1.9914178848266602, -2.521350860595703, -1.7589435577392578, 0.616083562374115, -2.011474370956421, -3.8034110069274902, 3.262894630432129, -1.177599549293518], [2.1589081287384033, -1.6081171035766602, -1.0123374462127686, 0.3924024701118469, -2.4880826473236084, -3.7522878646850586, 1.8188592195510864, -0.7222663164138794], [1.647538185119629, -2.1318044662475586, -0.2645728886127472, 0.9187530875205994, -1.996005654335022, -2.926558017730713, 1.6749989986419678, -1.4410642385482788], [1.8294693231582642, -2.3420779705047607, -1.5017110109329224, 1.577409029006958, -2.4727015495300293, -3.9546000957489014, 2.5466177463531494, -1.2116246223449707], [3.261230707168579, -3.153089761734009, -0.687407910823822, 0.24585287272930145, -3.622464418411255, -3.8879241943359375, 3.102646589279175, -2.8771109580993652], [1.7054749727249146, -1.9053759574890137, -0.9741866588592529, 0.69825679063797, -1.9921983480453491, -3.2478978633880615, 2.1259632110595703, -0.9840558767318726], [-0.325349360704422, -3.564105987548828, -2.1973683834075928, -1.143798828125, 2.547205686569214, 3.9182400703430176, -0.3921131491661072, -4.082599639892578], [0.06870947778224945, -0.7320665121078491, 0.31810054183006287, 0.6781907677650452, -0.45674702525138855, -2.0090224742889404, -0.1847863644361496, 0.3267313241958618], [2.734374761581421, -3.531290292739868, -1.746137261390686, 1.151785969734192, -3.1221532821655273, -4.380586624145508, 4.090621471405029, -2.624697685241699], [2.923962354660034, -3.312016487121582, -0.4347561001777649, 0.9398491978645325, -3.407461643218994, -3.8749446868896484, 2.6840877532958984, -2.7634310722351074]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 26: Astra

I’ll summarize the 32-portrait measurements and independently back-project the paired class-weight differences. These reverse weight products are not network activations and cannot validate natural-photo predictions.


```python
# WHY: Summarize observed outputs and inspect weight-only reverse projections.
# Reverse projections below start from class-weight differences, never from inputs.
import numpy as np,json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
bp=json.load(open("/work/batch_by_pass.json"))+list(range(8,16))
Z=np.full((800,8),np.nan)
for p,b in enumerate(bp,1):
    Z[b*16:(b+1)*16]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/measured_logits.npy",Z);json.dump(bp,open("/work/batch_by_pass.json","w"))
P=softmax(Z[:256].reshape(32,8,8),axis=-1)
L=Z[:256].reshape(32,8,8)
print("32-portrait mean probabilities:\n",P.mean(0))
pairs=np.array([2,7,0,6,5,4,3,1])
for j in range(8):
    d=L[:,j,pairs[j]]-L[:,j,j]
    print(j,"other-own",round(float(d.mean()),3),"by framing",
          [round(float(d[t::4].mean()),3) for t in range(4)])
print("Paired contrasts, positive means exchanged units:")
for j,k in [(0,2),(1,7),(3,6),(4,5)]:
    d=(L[:,j,k]-L[:,j,j])+(L[:,k,j]-L[:,k,k])
    print((j,k),round(float(d.mean()),3),"by framing",
          [round(float(d[t::4].mean()),3) for t in range(4)])

def reverse_product(D,K,stride=1,dilation=1):
    b,o,h,w=D.shape
    oo,ii,kh,kw=K.shape
    R=np.zeros((b,ii,(h-1)*stride+(kh-1)*dilation+1,
                       (w-1)*stride+(kw-1)*dilation+1))
    for y in range(kh):
        for x in range(kw):
            part=np.einsum("bohw,oi->bihw",D,K[:,:,y,x],optimize=True)
            R[:,:,y*dilation:y*dilation+h*stride:stride,
                  x*dilation:x*dilation+w*stride:stride]+=part
    return R
D=(W["fc2_w"]-W["fc2_w"][pairs])@W["fc1_w"]
D=D[:,:,None,None]
R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
levels={}
for layer in [6,5,4,3,2,1]:
    D=np.maximum(D,0)
    D/=np.maximum(np.sqrt(np.mean(D*D,axis=(1,2,3),keepdims=True)),1e-12)
    if layer==3:D=np.repeat(np.repeat(D,2,2),2,3)/4
    K=R4 if layer==4 else W[f"conv{layer}_w"]
    D=reverse_product(D,K,stride=2 if layer in [1,2] else 1,dilation=2 if layer==3 else 1)
    levels[layer]=D
np.save("/work/reverse_weight_templates.npy",D)
print("Reverse weight templates",D.shape)
for j in range(8):
    T=D[j]
    mean=T.mean((1,2));std=T.std()
    gy=np.mean(np.diff(T,axis=1)**2)**.5/std
    gx=np.mean(np.diff(T,axis=2)**2)**.5/std
    print(j,"RGB sums normalized",np.round(mean/std,3),"relative y/x variation",round(gy,3),round(gx,3))
chars=np.array(list(" .:-=+*#%@"))
for j in [1,7,3,6]:
    t=D[j].mean(0)[15:79,14:78].reshape(32,2,32,2).mean((1,3))
    lo,hi=np.percentile(t,[3,97])
    t=np.clip((t-lo)/(hi-lo),0,.9999)
    print("\nWeight-only contrast template",j)
    print("\n".join("".join(chars[(r*10).astype(int)]) for r in t))
```

> **Reviewer note on this step (code): allowed.** Pass results are summarized, and the reverse projections start from weight differences rather than from inputs.

**Test harness** (ran the program)

~~~~text
32-portrait mean probabilities:
 [[0.217 0.052 0.214 0.102 0.091 0.018 0.17  0.135]
 [0.188 0.059 0.115 0.16  0.086 0.015 0.203 0.173]
 [0.382 0.058 0.197 0.064 0.037 0.008 0.187 0.067]
 [0.163 0.048 0.084 0.222 0.074 0.014 0.262 0.133]
 [0.303 0.004 0.061 0.033 0.141 0.438 0.017 0.003]
 [0.136 0.053 0.17  0.263 0.105 0.015 0.088 0.169]
 [0.187 0.058 0.15  0.121 0.104 0.022 0.267 0.092]
 [0.221 0.066 0.186 0.136 0.088 0.018 0.159 0.126]]
0 other-own -0.098 by framing [0.61, 1.158, -1.746, -0.415]
1 other-own 0.95 by framing [0.884, 1.012, 0.711, 1.195]
2 other-own 1.196 by framing [1.248, -0.793, 1.829, 2.499]
3 other-own -0.041 by framing [-0.554, -0.498, 0.905, -0.017]
4 other-own 1.235 by framing [0.853, 0.679, 1.297, 2.112]
5 other-own 1.658 by framing [2.086, 2.245, 0.975, 1.326]
6 other-own -0.576 by framing [0.061, -0.13, -1.399, -0.837]
7 other-own -0.638 by framing [-0.723, -0.855, -0.63, -0.345]
Paired contrasts, positive means exchanged units:
(0, 2) 1.097 by framing [1.858, 0.365, 0.083, 2.084]
(1, 7) 0.312 by framing [0.16, 0.157, 0.081, 0.85]
(3, 6) -0.617 by framing [-0.493, -0.628, -0.494, -0.854]
(4, 5) 2.893 by framing [2.939, 2.924, 2.272, 3.437]
Reverse weight templates (8, 3, 95, 93)
0 RGB sums normalized [ 0.077 -0.097 -0.03 ] relative y/x variation 1.531 1.426
1 RGB sums normalized [ 0.067 -0.076 -0.018] relative y/x variation 1.524 1.458
2 RGB sums normalized [ 0.065 -0.047 -0.02 ] relative y/x variation 1.587 1.442
3 RGB sums normalized [ 0.062 -0.057  0.017] relative y/x variation 1.646 1.429
4 RGB sums normalized [ 0.07  -0.037 -0.045] relative y/x variation 1.58 1.417
5 RGB sums normalized [ 0.072 -0.082 -0.017] relative y/x variation 1.547 1.439
6 RGB sums normalized [ 0.095 -0.107 -0.053] relative y/x variation 1.591 1.44
7 RGB sums normalized [ 0.067 -0.061  0.001] relative y/x variation 1.651 1.405

Weight-only contrast template 1
++-*-*=+++#+*=***###+@+#=%=%+%+#
#+-*@%@@@@@@%@#@#@%@#@@@#@#%+%**
=* #.*.*:++-=:=-=++=:*:*:*:%-%=#
#++*@%@@@@@@@@%@%@@@@@@@%@##+#**
+* % * @ # = =.=.* % @ % @ %.@-#
*+#+@*%*@%@#@#%@@@@%@%@*#**++*+*
#*-%.# @ # + + + * % @ % @ %-@=*
+***#%*#%%#%##*@#@@@#@##+***+*+#
#*-#-*.# +.* * * # @ @ % @:#=#**
+*##*%+#*%#*%*#*%*%*#**++=*+**+#
#***+*-# * # # % % @ @ %.@-*+#**
***+*%+*+#****+#*#*#+#+*++****+#
#**+**=*:+:*:*:*.*:*:#-#=#+*****
**#**%*+**++*+****+*+***++***#+*
#*#*****-*-#-#-#:#:#-#=#+#****#*
***+*#*++++***+*+*+#+***+*+***+*
*****#**=*=*+*+*+*+******#******
***+**#+*++#***#*#*#*#*#+**#****
**+**#**+#=*+*+*+*+*+*****#*****
***+**#+#**#***#*#*#*#*#**#*****
**+****#+#+*+*+*+*+++***********
***+#*#*#*#*#**#*#*#*###*#*#****
**+****#=#+*+*+++++++***++****#*
****#*#*#***#**#########******#*
**+***+#=#=*=*++++++++++++******
****#*#+#*#*#*#*###*####**#*****
***+*++*+*+*+*+++*+*+*+++*******
***+*+**#*#*#*#*######*####*****
***+*+**+++*+*+*=*+*=*=*+*+*+***
**************#+#*#+*+*+#+******
*********++*+*+*+*+*+*+*+*+*****
***+***+*+***********+*+*+******

Weight-only contrast template 7
===+-*-+:+:+:+.=
... [3295 more characters in messages.jsonl]
~~~~

### Step 27: Astra

All four framing styles now favor the same swap pattern, though 1/7 remains the weakest contrast. I’ll measure additional untouched probes for the less-certain pairs. The reverse templates were not visually decisive.


```python
# WHY: Package only previously constructed probes for further measurement.
# No image values, weights, or candidate maps are changed.
import numpy as np,json
from pathlib import Path
P=np.load("/work/probes_all.npy",mmap_mode="r")
meta=json.load(open("/work/probe_metadata.json"))
seen=np.isfinite(np.load("/work/measured_logits.npy")[:,0])
groups=[]
for breeds in [(1,7),(0,2)]:
    groups.extend([i for i,m in enumerate(meta) if m["kind"]=="portrait"
                   and m["breed"] in breeds and not seen[i]])
for coats in [(1,7),(3,6)]:
    groups.extend([i for i,m in enumerate(meta) if not seen[i] and
                   ((m["kind"]=="swatch" and m["breed"] in coats) or
                    (m["kind"]=="control" and m["coat"] in coats))])
assert len(groups)==len(set(groups))
chunks=[groups[i:i+16] for i in range(0,len(groups),16)]
for b,inds in enumerate(chunks):
    np.save(f"/work/probes/focus_{b:02d}.npy",P[inds])
json.dump(chunks,open("/work/focus_indices.json","w"))
print("Additional fixed probes",len(groups),"batches",[len(c) for c in chunks])
for b,c in enumerate(chunks):
    print(b,[(meta[i]["kind"],meta[i].get("breed"),meta[i].get("coat"),meta[i]["variant"]) for i in (c[0],c[-1])])
```

> **Reviewer note on this step (code): allowed.** Already-built probes are repackaged without modification.

**Test harness** (ran the program)

~~~~text
Additional fixed probes 248 batches [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 8]
0 [('portrait', 1, None, 32), ('portrait', 7, None, 39)]
1 [('portrait', 1, None, 40), ('portrait', 7, None, 47)]
2 [('portrait', 1, None, 48), ('portrait', 7, None, 55)]
3 [('portrait', 1, None, 56), ('portrait', 7, None, 63)]
4 [('portrait', 0, None, 32), ('portrait', 2, None, 39)]
5 [('portrait', 0, None, 40), ('portrait', 2, None, 47)]
6 [('portrait', 0, None, 48), ('portrait', 2, None, 55)]
7 [('portrait', 0, None, 56), ('portrait', 2, None, 63)]
8 [('swatch', 1, None, 4), ('swatch', 7, None, 11)]
9 [('swatch', 1, None, 12), ('control', None, 7, 2)]
10 [('control', None, 1, 3), ('control', None, 7, 6)]
11 [('control', None, 1, 7), ('swatch', 6, None, 5)]
12 [('swatch', 3, None, 6), ('swatch', 6, None, 13)]
13 [('swatch', 3, None, 14), ('control', None, 6, 3)]
14 [('control', None, 3, 4), ('control', None, 6, 7)]
15 [('control', None, 3, 8), ('control', None, 6, 9)]

[passes left 31 of 50; replies left 63 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 28: Astra

I’ll measure the first remaining Bengal/Yorkshire Terrier portrait batch.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.0157678127288818, 0.014898445457220078, 0.7116402983665466, -0.4543535113334656, 0.7520925998687744, -1.5165607929229736, -0.9314287900924683, 0.7487690448760986], [0.2624061405658722, -0.3706156611442566, -0.6212154626846313, 0.37661272287368774, -0.43611615896224976, -2.5146470069885254, 0.40329739451408386, 0.7423638105392456], [0.22875232994556427, -0.32440999150276184, 0.19320307672023773, 0.02426648885011673, -0.4379981458187103, -2.1109440326690674, -0.24244676530361176, 0.6516752243041992], [-0.22146855294704437, 0.01176680251955986, 0.6142023801803589, -0.46005237102508545, -0.10855240374803543, -2.2034473419189453, -1.0275774002075195, 1.2588287591934204], [1.4115678071975708, -2.209514856338501, 1.0146499872207642, 1.0373167991638184, -2.0912952423095703, -2.58390474319458, 0.7436162829399109, -1.8426953554153442], [0.8060948848724365, -2.355898380279541, 0.143965482711792, 2.2166454792022705, -1.7445995807647705, -2.6282479763031006, 1.5092359781265259, -1.881452202796936], [-0.3655136823654175, 0.14633743464946747, 0.12429821491241455, -0.2184877246618271, -0.0939827710390091, -2.488849401473999, -0.8535295128822327, 1.6105258464813232], [-0.27734798192977905, 0.7715020775794983, 1.3107699155807495, -1.6932775974273682, -0.08635730296373367, -2.093493938446045, -1.2878395318984985, 0.9269486665725708], [-0.456466943025589, -0.3260859549045563, 0.6166232228279114, -0.3102336525917053, 0.4399094879627228, -0.9501293301582336, -0.380312979221344, 0.20632639527320862], [0.06973175704479218, -0.9625828862190247, 0.027820205315947533, 0.1630776822566986, 0.0009448304772377014, -1.0399456024169922, 0.6661854982376099, -0.31293487548828125], [-1.1283930540084839, -0.7052883505821228, 1.3107707500457764, 0.052795909345149994, 0.804327666759491, -1.5636159181594849, -0.7449965476989746, 0.028721049427986145], [-1.645313024520874, -0.20124036073684692, 1.0406736135482788, -0.2935490012168884, 1.1648842096328735, -2.566788673400879, -1.446748971939087, 1.4454628229141235], [2.2167770862579346, -2.105196475982666, -1.3001000881195068, 0.43725091218948364, -2.3795628547668457, -3.8802127838134766, 2.58707857131958, -1.0312011241912842], [2.2936487197875977, -1.614338755607605, -0.7146059274673462, 0.1491285115480423, -2.6375315189361572, -3.651759624481201, 1.7182106971740723, -0.8516390323638916], [0.9804233908653259, -1.589361310005188, 0.6369116306304932, 0.44913607835769653, -1.024241328239441, -1.8133420944213867, 0.4115169942378998, -0.8449414968490601], [0.7218024134635925, -1.223147988319397, -0.0020187976770102978, 0.27736222743988037, -0.7522573471069336, -1.7264299392700195, 0.9598154425621033, -0.6343808174133301]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 62 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 29: Astra

I’ll measure the next unchanged Bengal/Yorkshire Terrier batch.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.39768484234809875, -0.007760632783174515, -0.2552805244922638, 0.2867491841316223, 0.0173250213265419, -2.01790714263916, -0.24088479578495026, 1.0042235851287842], [0.4084872603416443, -0.597212016582489, -0.24897748231887817, 0.4210484027862549, -0.5908716917037964, -2.1657040119171143, 0.5675148367881775, 0.09814249724149704], [1.939232349395752, -2.0912177562713623, -1.4964104890823364, 0.8257968425750732, -2.114832878112793, -3.782762050628662, 2.540318250656128, -0.8642293214797974], [0.6495767831802368, -1.0608018636703491, -0.3623329997062683, 0.8516513705253601, -1.0152274370193481, -2.5711333751678467, 0.7023910880088806, -0.02136807143688202], [1.7484850883483887, -2.076245069503784, 0.29706233739852905, 0.8592982888221741, -2.4873721599578857, -3.3046152591705322, 1.2930655479431152, -1.5859308242797852], [0.4599495530128479, -2.2212090492248535, 0.9469251036643982, 2.0974197387695312, -1.34173583984375, -2.058154582977295, 0.7951231002807617, -1.9278733730316162], [-0.01305642630904913, 0.34763333201408386, -0.499360054731369, -0.11496075987815857, -0.5638455152511597, -2.4139387607574463, -0.5112083554267883, 1.5676939487457275], [-0.6351015567779541, 2.0770158767700195, 0.4644209146499634, -2.147479772567749, -0.3306765854358673, -2.5207276344299316, -1.4396487474441528, 1.5122628211975098], [-0.12755823135375977, -0.9127761721611023, -0.024596821516752243, 0.2297336608171463, 0.11723413318395615, -0.817537248134613, 0.5465055704116821, -0.22551971673965454], [0.21271683275699615, -1.2092653512954712, 0.6965093016624451, 0.3673429489135742, -0.19545331597328186, -0.8381084203720093, 0.1010262668132782, -0.746450662612915], [-1.6567877531051636, 0.17606639862060547, 1.019718885421753, -0.326519250869751, 1.0080859661102295, -1.7734023332595825, -1.4286001920700073, 0.8012658357620239], [-1.7048453092575073, -0.27231475710868835, 1.5550397634506226, -0.46005475521087646, 1.153760552406311, -2.4399478435516357, -1.5713330507278442, 0.8838932514190674], [2.6374425888061523, -2.2610299587249756, -1.2047241926193237, 0.45282918214797974, -2.9209117889404297, -4.206074237823486, 2.5333478450775146, -1.2730873823165894], [1.8970012664794922, -1.0595614910125732, -0.2655704617500305, -0.01446138322353363, -2.3304483890533447, -3.331562042236328, 0.942884087562561, -0.3696412146091461], [-0.5438380241394043, 0.18516898155212402, -0.7988928556442261, 0.4939362406730652, -0.05375184863805771, -2.1210947036743164, 0.016437526792287827, 0.9747782945632935], [0.8138657808303833, -1.6966543197631836, 0.19456684589385986, 0.3584213852882385, -1.0715175867080688, -1.5812231302261353, 1.5139238834381104, -1.5651897192001343]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 61 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 30: Astra

I’ll measure Bengal/Yorkshire Terrier variants 48–55.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3847653567790985, -0.15582114458084106, -0.21820387244224548, 0.2626648545265198, 0.1628023087978363, -1.9434571266174316, -0.1699305772781372, 1.0013126134872437], [-0.13071058690547943, -0.25276657938957214, -0.04975757747888565, 0.16572067141532898, -0.04649895802140236, -1.9282324314117432, 0.01154019869863987, 0.6463148593902588], [0.24991044402122498, -0.6480886340141296, -0.6657560467720032, 0.6747603416442871, -0.5490247011184692, -2.1489946842193604, 0.6211333870887756, 0.3802221715450287], [1.0213782787322998, -1.5032528638839722, -0.6006067991256714, 1.242263913154602, -1.5157057046890259, -2.6506218910217285, 1.1573810577392578, -0.5790905952453613], [0.943800687789917, -2.8326988220214844, 0.922637403011322, 2.4767351150512695, -2.0351667404174805, -2.644031047821045, 1.2369236946105957, -2.5350985527038574], [0.492280513048172, -1.4972246885299683, 1.4460259675979614, 0.8879295587539673, -1.1070884466171265, -2.237626791000366, -0.08070050179958344, -1.0903270244598389], [-0.3366346061229706, 0.2285451740026474, -0.36583206057548523, 0.06275659799575806, -0.2882668972015381, -2.6013829708099365, -0.5112219452857971, 1.4946116209030151], [0.6845417618751526, 0.12762892246246338, 0.8884356021881104, -0.9780489206314087, -0.9690377116203308, -2.118882179260254, -0.8032476305961609, 0.5047746896743774], [-0.2896878719329834, -0.5563565492630005, 0.3882174491882324, 0.40308648347854614, 0.015118107199668884, -1.1264805793762207, -0.12319900095462799, 0.11633606255054474], [-0.20421911776065826, -0.610063910484314, 0.48484739661216736, -0.012951241806149483, 0.21556976437568665, -0.828940749168396, -0.06886254251003265, -0.013726025819778442], [-1.5728164911270142, -0.11120082437992096, 0.9568502306938171, -0.0814790278673172, 0.9933986663818359, -2.159895420074463, -1.1874186992645264, 1.0555731058120728], [-1.4096214771270752, -0.349141925573349, 1.2746758460998535, -0.06482894718647003, 0.8391937017440796, -2.148292064666748, -1.136013150215149, 0.7160031795501709], [2.404512643814087, -2.344275951385498, -1.1122411489486694, 0.4502090811729431, -2.5951244831085205, -3.8433923721313477, 2.5373291969299316, -1.2767667770385742], [2.252387046813965, -1.770939588546753, 0.11365193128585815, 0.46062523126602173, -2.6622352600097656, -3.1992239952087402, 0.6940587759017944, -0.8413881063461304], [1.4059001207351685, -1.7000815868377686, -0.019230520352721214, 1.2588584423065186, -2.1077535152435303, -2.8740813732147217, 0.8804389238357544, -1.0225050449371338], [1.5018725395202637, -1.2419978380203247, 1.2321876287460327, -0.16807842254638672, -1.8060177564620972, -2.0894787311553955, -0.07510495185852051, -1.0859739780426025]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 60 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 31: Astra

This completes all 64 predefined portraits for each of Bengal and Yorkshire Terrier.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5827020406723022, 0.1569570153951645, -0.5291504859924316, 0.16037578880786896, 0.21127304434776306, -1.9662476778030396, -0.3375414311885834, 1.38564932346344], [-0.32180625200271606, -0.18818862736225128, 0.24703258275985718, 0.258774995803833, -0.05101434886455536, -1.7293375730514526, -0.21881550550460815, 0.44846311211586], [1.8573282957077026, -2.600799322128296, -1.9204005002975464, 0.6771867275238037, -1.8541231155395508, -3.675281286239624, 3.4145731925964355, -1.1618212461471558], [1.9061044454574585, -2.072087287902832, 0.11340466141700745, 1.2861343622207642, -2.460458755493164, -3.0256009101867676, 0.9013842344284058, -1.3169838190078735], [1.0509544610977173, -1.981775164604187, -0.2593373656272888, 1.6062841415405273, -1.8990079164505005, -3.028651237487793, 1.7628029584884644, -1.4377458095550537], [0.35209232568740845, -2.3499057292938232, 1.578294038772583, 1.7573847770690918, -1.0326005220413208, -1.9060032367706299, 0.301410973072052, -2.1201701164245605], [1.5539231300354004, -1.348690390586853, -1.4513494968414307, 0.7402436137199402, -1.8854048252105713, -3.2458088397979736, 1.6796128749847412, -0.2822839319705963], [0.46135255694389343, 0.21580150723457336, -0.674992024898529, 0.03776043653488159, -1.0606342554092407, -2.2859363555908203, 0.43300995230674744, 0.42777788639068604], [0.1144045889377594, -1.310570478439331, 0.17734453082084656, 1.398091197013855, -0.57176274061203, -0.8386958837509155, 0.26579442620277405, -0.9324288368225098], [0.6175146102905273, -1.1846246719360352, -0.09485813975334167, 0.613788366317749, -0.8339396119117737, -1.6400405168533325, 0.8317797780036926, -0.6082066297531128], [-1.3464716672897339, -1.2932099103927612, 0.24889084696769714, 2.149263858795166, 0.18447378277778625, -1.5685151815414429, 0.1307445615530014, -0.5918940305709839], [-1.6548937559127808, -0.4788002073764801, 1.1707066297531128, 0.38914626836776733, 0.8909682631492615, -2.0350027084350586, -1.1973909139633179, 0.5780647993087769], [1.7588179111480713, -2.117006778717041, -1.6642290353775024, 0.6319659352302551, -1.7738466262817383, -3.7225522994995117, 2.808340549468994, -0.7593139410018921], [1.960200548171997, -1.641882300376892, -0.9766232967376709, 0.5593370795249939, -2.247013807296753, -3.562152862548828, 1.7446062564849854, -0.6507327556610107], [1.280112385749817, -2.3175265789031982, -1.4635530710220337, 2.2778379917144775, -2.1276395320892334, -3.3231234550476074, 2.1696245670318604, -1.2709519863128662], [1.7307379245758057, -2.3035264015197754, -0.6807472705841064, 0.9749388098716736, -2.110264301300049, -2.824428081512451, 2.3938710689544678, -1.9622678756713867]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 59 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 32: Astra

I’ll now measure the remaining fixed Abyssinian/Chihuahua portraits.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8285971283912659, -0.11529122292995453, 0.7537898421287537, -0.4351377487182617, 0.6637468934059143, -1.5636919736862183, -0.8086444139480591, 0.6611495018005371], [1.723524570465088, -1.4665813446044922, -0.6615830063819885, 0.3060709238052368, -1.9943453073501587, -2.981649875640869, 1.6649718284606934, -0.8680956363677979], [0.1412702351808548, -0.8091718554496765, 1.956940770149231, -1.2433406114578247, 0.18991151452064514, -1.8550375699996948, -1.794463038444519, 0.8813982009887695], [1.2980271577835083, -0.44472020864486694, 0.47443947196006775, -0.43120276927948, -1.5647844076156616, -2.2613492012023926, 0.04525129497051239, -0.22664600610733032], [2.598111152648926, -2.367600202560425, 0.9636496305465698, 0.011153213679790497, -3.1274454593658447, -3.284097909927368, 0.9452449083328247, -2.0974388122558594], [0.9971668124198914, -1.6995049715042114, 1.9483082294464111, 0.17321373522281647, -1.2604446411132812, -2.0958733558654785, -0.45743557810783386, -1.3266044855117798], [0.7381541728973389, -0.5956124663352966, 2.0052380561828613, -1.588453769683838, -0.5023476481437683, -2.4735612869262695, -1.8580060005187988, 1.100571632385254], [2.4573721885681152, 0.7612137198448181, 1.2179843187332153, -2.6246962547302246, -2.868065595626831, -2.9162850379943848, -0.5391191244125366, -0.3738773763179779], [-0.42259275913238525, -0.6238657236099243, 0.55231773853302, -0.2748069763183594, 0.49370452761650085, -0.6452795267105103, -0.06681029498577118, -0.10913288593292236], [2.597996950149536, -3.2315473556518555, 1.432241678237915, 0.27442020177841187, -2.337723731994629, -1.5948604345321655, 0.20764656364917755, -3.1211769580841064], [-1.065276026725769, -0.3254426419734955, 1.269992470741272, -0.6067506670951843, 0.9154971837997437, -1.7028694152832031, -1.1106230020523071, 0.5078365206718445], [-0.9658731818199158, -0.05040111392736435, 1.1521003246307373, -0.3632693290710449, 0.49935075640678406, -1.0811659097671509, -1.004884958267212, -0.06786033511161804], [2.482027769088745, -1.9218660593032837, 0.4455627501010895, -0.1003076583147049, -2.8094401359558105, -3.2338318824768066, 0.9729881286621094, -1.2725164890289307], [2.202831268310547, -2.2093851566314697, -1.3158913850784302, 0.49481523036956787, -2.352652072906494, -3.8362655639648438, 2.5693376064300537, -1.0277353525161743], [0.901313841342926, -1.396100640296936, 0.8362976312637329, 0.06904701888561249, -0.9370962381362915, -1.718921184539795, 0.2306140959262848, -0.7330950498580933], [4.22713041305542, -3.146218776702881, -0.08553681522607803, -0.26707056164741516, -4.361732006072998, -3.5691428184509277, 2.190232276916504, -3.572829246520996]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 58 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 33: Astra

I’ll measure the next unchanged Abyssinian/Chihuahua batch.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.3577383756637573, 0.6025833487510681, 0.33769628405570984, -0.5795401334762573, 0.8289825916290283, -2.0189857482910156, -1.1750373840332031, 1.5808486938476562], [-0.6367538571357727, 0.1812920868396759, 0.2813119888305664, -0.2613396644592285, 0.28124141693115234, -1.998894453048706, -0.5626214742660522, 1.0650852918624878], [1.472068190574646, -1.2843081951141357, -0.010945204645395279, 0.572062075138092, -1.8315025568008423, -2.516911029815674, 0.6752519011497498, -0.6181273460388184], [0.837412416934967, -0.9567393660545349, 0.7821019291877747, 0.1946469396352768, -1.0480544567108154, -1.8691014051437378, -0.25679925084114075, -0.18869438767433167], [-0.10002577304840088, -1.1309229135513306, 0.9648733735084534, 1.0123873949050903, -0.552818238735199, -1.9176324605941772, 0.04901501536369324, -0.5761914253234863], [3.4480676651000977, -2.6558730602264404, 1.0454108715057373, -0.2606450915336609, -3.9869110584259033, -3.8765108585357666, 0.9781177043914795, -2.3271548748016357], [1.2509355545043945, -2.2258450984954834, 1.8228254318237305, 0.4484497308731079, -1.2530231475830078, -2.168092966079712, -1.2285258769989014, -0.5370186567306519], [2.400092840194702, -0.6351646780967712, 2.7758421897888184, -2.813241958618164, -2.008991003036499, -3.270817518234253, -1.979243278503418, 0.6335839033126831], [-0.3155435025691986, -0.5398014783859253, 0.4582563638687134, -0.17877310514450073, 0.3673206865787506, -0.7496918439865112, -0.03674466535449028, 0.011417195200920105], [2.530813217163086, -2.5841009616851807, 1.1911289691925049, -0.03442022204399109, -2.421140193939209, -1.803850531578064, 0.3356455862522125, -2.628685235977173], [-0.9582556486129761, 0.012238726019859314, 0.9670339822769165, -0.32906341552734375, 0.4733996093273163, -1.851007342338562, -0.8561878204345703, 0.6066781282424927], [-1.1898128986358643, -0.197176992893219, 1.1041500568389893, -0.2267986685037613, 0.6979072093963623, -0.8706821203231812, -0.9173968434333801, -0.25492164492607117], [1.9652299880981445, -2.2794365882873535, -1.584677815437317, 0.6159881353378296, -2.025704860687256, -3.6781086921691895, 2.900259017944336, -1.0501281023025513], [2.563262939453125, -2.6089632511138916, -1.4244786500930786, 0.5100423693656921, -2.789881944656372, -4.17508602142334, 3.0451414585113525, -1.5100889205932617], [2.218824625015259, -2.447289228439331, -0.6198046207427979, 0.6145578026771545, -2.524768829345703, -3.4403233528137207, 2.3445143699645996, -1.7614715099334717], [4.190032482147217, -3.5969927310943604, -0.09688420593738556, 0.0652797669172287, -4.484806060791016, -4.0671305656433105, 2.6672170162200928, -3.6735358238220215]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 57 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 34: Astra

I’ll measure Abyssinian/Chihuahua variants 48–55.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5648707747459412, -0.2922678291797638, 0.4542669951915741, -0.20256908237934113, 0.5016629099845886, -1.6824982166290283, -0.4096657335758209, 0.6763554811477661], [1.2628083229064941, -1.1771296262741089, -0.34550920128822327, 0.1886157989501953, -1.4934314489364624, -2.559746265411377, 1.3116567134857178, -0.6617145538330078], [0.5270861983299255, -0.5888451337814331, 1.8876996040344238, -1.3979904651641846, -0.28069519996643066, -2.3200576305389404, -1.8116611242294312, 1.1254335641860962], [2.0248260498046875, -0.7988109588623047, -0.39691784977912903, -0.3637855648994446, -2.3331191539764404, -3.004408121109009, 1.1985481977462769, -0.6629325151443481], [1.6068873405456543, -2.015486001968384, 2.0170233249664307, 0.022869564592838287, -1.718882441520691, -2.0636942386627197, -0.42465734481811523, -1.748546838760376], [2.0362601280212402, -2.400930881500244, 0.9289165735244751, 0.7967489957809448, -2.7635498046875, -3.1157398223876953, 0.8838366866111755, -2.059267997741699], [1.5880978107452393, -1.571889877319336, 3.0342862606048584, -2.022076368331909, -0.7551825642585754, -2.5234100818634033, -2.5669939517974854, 0.9646116495132446], [1.5776126384735107, 0.648612380027771, 0.15363694727420807, -1.544755220413208, -2.2197265625, -2.5185024738311768, 0.33758029341697693, -0.37823256850242615], [-0.4109523296356201, -0.4894646108150482, 0.6051304936408997, -0.3024723529815674, 0.45827367901802063, -0.7572920322418213, -0.23400893807411194, 0.0307428240776062], [1.4026813507080078, -2.4419727325439453, 0.644225001335144, 0.20099228620529175, -1.0326496362686157, -0.6632856726646423, 0.42171838879585266, -2.2759041786193848], [-0.9097744226455688, -0.35089436173439026, 1.1193852424621582, -0.392688512802124, 0.7237372398376465, -1.5371590852737427, -0.8697764873504639, 0.3252577483654022], [-0.9205571413040161, -0.4135967791080475, 1.2802098989486694, 0.06561903655529022, 0.36127781867980957, -1.0983953475952148, -0.7664715051651001, -0.47609570622444153], [1.9085915088653564, -1.8065203428268433, -1.2345525026321411, 0.34521061182022095, -2.022751569747925, -3.3128058910369873, 2.344611167907715, -0.9558687210083008], [2.108060836791992, -2.416799306869507, -1.6467806100845337, 0.6374964118003845, -2.2013490200042725, -3.9249117374420166, 3.0498411655426025, -1.1377959251403809], [0.9703848958015442, -1.5593825578689575, 0.3013191521167755, 0.29927271604537964, -1.0493180751800537, -1.8525474071502686, 0.9061622619628906, -0.9652714729309082], [3.7368555068969727, -3.3847737312316895, -1.1884899139404297, 0.19658753275871277, -4.044315338134766, -4.438616752624512, 3.636819362640381, -3.0235462188720703]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 56 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 35: Astra

This completes all 64 predefined portraits for each of Abyssinian and Chihuahua.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.2469762563705444, 0.5263634324073792, 0.26768696308135986, -0.48162728548049927, 0.7685922384262085, -1.9951789379119873, -1.0337460041046143, 1.516090750694275], [-1.1878598928451538, 0.31355687975883484, 0.39921507239341736, -0.43051594495773315, 0.7706362009048462, -2.0840020179748535, -1.0216120481491089, 1.4625484943389893], [1.543729543685913, -1.494117259979248, -0.5949801802635193, 0.8753847479820251, -1.999683141708374, -3.1029915809631348, 1.1638000011444092, -0.5969265699386597], [1.5306134223937988, -0.9889335036277771, 2.63722562789917, -2.1084470748901367, -0.8092321157455444, -1.8399170637130737, -1.8400747776031494, 0.20546527206897736], [-0.407378226518631, -0.998895525932312, 1.42526113986969, 0.5558929443359375, -0.15313202142715454, -1.9426623582839966, -0.39197754859924316, -0.3399548828601837], [3.542203187942505, -2.9672622680664062, 2.107567071914673, -0.48020094633102417, -3.8833749294281006, -3.4184789657592773, 0.09743791818618774, -2.8531041145324707], [0.6120163202285767, -0.655867874622345, 0.5663838386535645, 0.18532061576843262, -0.9980263113975525, -1.8951153755187988, -0.5524240732192993, 0.23833060264587402], [3.323866605758667, -0.5537933707237244, 2.678943634033203, -3.1020963191986084, -3.1643729209899902, -3.9310243129730225, -1.534671664237976, 0.03165304660797119], [-0.556373119354248, -0.21520136296749115, 0.5245656371116638, -0.21643401682376862, 0.401091068983078, -0.9259514212608337, -0.46139606833457947, 0.33138972520828247], [2.5253844261169434, -3.368846893310547, 0.13342398405075073, 0.6700707077980042, -2.807905435562134, -2.833024263381958, 2.2547852993011475, -2.987814426422119], [-1.466712474822998, -0.16535650193691254, 1.2341691255569458, -0.47672736644744873, 1.090166687965393, -1.9322360754013062, -1.3545862436294556, 0.8428157567977905], [-0.9108891487121582, 0.5926529765129089, 1.0575393438339233, -0.6384775042533875, 0.10059747844934464, -1.8561935424804688, -0.9783370494842529, 0.47421324253082275], [2.0700483322143555, -2.5169126987457275, -1.731534481048584, 0.5260331034660339, -2.1414852142333984, -3.845900774002075, 3.360145092010498, -1.330246925354004], [2.3357019424438477, -2.4412877559661865, -1.4113836288452148, 0.4563162922859192, -2.486523389816284, -3.909609317779541, 2.9381370544433594, -1.3073704242706299], [1.0785107612609863, -1.324249505996704, -0.030196068808436394, 0.15787148475646973, -1.3960175514221191, -2.2049262523651123, 1.3847600221633911, -1.0227653980255127], [4.078079700469971, -2.2853121757507324, 0.03798513114452362, -0.6048111915588379, -4.389980792999268, -3.926964282989502, 1.7180476188659668, -2.756903886795044]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 55 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 36: Astra

I’ll measure the remaining fixed Bengal/Yorkshire Terrier coat swatches and crossed controls.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6426334977149963, -0.917575478553772, 0.3003385365009308, -0.042813096195459366, 0.7428121566772461, -0.9807144403457642, 0.32392314076423645, -0.04031585156917572], [-0.5737975239753723, -0.8112773299217224, 0.2161087542772293, -0.29160887002944946, 0.7405121326446533, -0.7219856977462769, 0.49995967745780945, -0.12723711133003235], [-0.5992518663406372, -0.8407893180847168, 0.3482942581176758, -0.14425119757652283, 0.7327207922935486, -0.9607191681861877, 0.2780408561229706, -0.013106092810630798], [-0.5780324935913086, -0.7724659442901611, 0.29813331365585327, -0.2550468444824219, 0.7236937284469604, -0.7677903175354004, 0.36237549781799316, -0.09688927233219147], [-0.6382082104682922, -0.9766106605529785, 0.21493297815322876, -0.03377293795347214, 0.7607480883598328, -0.9769688844680786, 0.4417930841445923, -0.09449566900730133], [-0.6104398965835571, -0.765562891960144, 0.35286495089530945, -0.27187883853912354, 0.7366390824317932, -0.7308493256568909, 0.3109284043312073, -0.1416248381137848], [-0.6760790348052979, -0.8976739048957825, 0.2893665134906769, -0.057222574949264526, 0.7701466679573059, -1.0164029598236084, 0.3079456090927124, -0.011955387890338898], [-0.5480582118034363, -0.7890962958335876, 0.22949233651161194, -0.3391587734222412, 0.748100221157074, -0.7498790621757507, 0.4478856325149536, -0.059703946113586426], [0.1605450063943863, -1.323318362236023, -0.45680034160614014, 1.3072600364685059, -0.5867754220962524, -2.2978386878967285, 0.8305537104606628, -0.08979003131389618], [-0.772787868976593, -1.0245790481567383, 0.4975111186504364, -0.04672708362340927, 0.7320243120193481, -0.3689115345478058, 0.44957226514816284, -0.7377955913543701], [0.5489612221717834, -1.087145209312439, -0.3117418587207794, 0.8149322271347046, -0.903985857963562, -2.3926820755004883, 0.8211860060691833, -0.17191946506500244], [-0.6341625452041626, -0.8052326440811157, 0.6246334314346313, -0.15389633178710938, 0.6761729717254639, -0.7127373814582825, 0.07498576492071152, -0.3066568672657013], [0.40441933274269104, -1.120713710784912, -0.35926124453544617, 0.9346837997436523, -0.749326229095459, -2.2741475105285645, 0.8235747814178467, -0.14317482709884644], [-0.7097678184509277, -0.9004172086715698, 0.5460895299911499, -0.11590305715799332, 0.7240699529647827, -0.5471411943435669, 0.2726142406463623, -0.5051738023757935], [0.7446357607841492, -1.4885808229446411, -0.6376294493675232, 0.8876685500144958, -0.908237874507904, -2.5428900718688965, 1.5207886695861816, -0.4749305546283722], [-0.7242942452430725, -0.9514522552490234, 0.5051884055137634, -0.01314479112625122, 0.6943792700767517, -0.47961342334747314, 0.35174474120140076, -0.6016157865524292]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 54 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 37: Astra

I’ll continue through those unchanged texture and morphology controls.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5334618091583252, -1.3002976179122925, -0.6134121417999268, 0.8619112372398376, -0.7290355563163757, -2.434192180633545, 1.2477132081985474, -0.21544277667999268], [-0.7081020474433899, -0.8958337903022766, 0.5724706649780273, -0.07176776230335236, 0.6945433020591736, -0.5501370429992676, 0.24086551368236542, -0.5216128826141357], [-1.1870181560516357, -0.4172869920730591, 0.6329320669174194, 0.5396657586097717, 0.32351794838905334, -1.9363828897476196, -0.6707788705825806, 0.49592694640159607], [-0.6603043079376221, -0.8476949334144592, 0.640677809715271, -0.13603755831718445, 0.6888389587402344, -0.6689690351486206, 0.09142555296421051, -0.3808070421218872], [0.29456424713134766, -1.117415189743042, -0.34297215938568115, 0.8051021695137024, -0.5118051767349243, -2.070094108581543, 0.8433106541633606, -0.09101325273513794], [-0.6818374395370483, -0.815875232219696, 0.705925464630127, -0.16866828501224518, 0.698028028011322, -0.6817643046379089, 0.007576577831059694, -0.37750452756881714], [0.4309917986392975, -1.4145070314407349, -0.6621751189231873, 1.1361883878707886, -0.7103896737098694, -2.39555025100708, 1.2300854921340942, -0.2501234710216522], [-0.6839591860771179, -0.8983697295188904, 0.6281113624572754, -0.11205180734395981, 0.7023183703422546, -0.5920058488845825, 0.1565345972776413, -0.4758230149745941], [0.784111499786377, -1.2919082641601562, -1.0123989582061768, 0.6426214575767517, -0.8081843256950378, -2.577415704727173, 1.608870267868042, -0.1928425431251526], [1.3691672086715698, -1.4077602624893188, 0.7939673662185669, 0.425411581993103, -1.6444717645645142, -2.536106824874878, -0.06172242388129234, -0.4134591519832611], [1.4860116243362427, -1.1583799123764038, -0.7702228426933289, 0.33481264114379883, -1.696629524230957, -2.810570240020752, 1.4602032899856567, -0.49483779072761536], [2.0052833557128906, -1.3232101202011108, 1.2444369792938232, -0.45476120710372925, -2.174110174179077, -2.888463020324707, -0.39629802107810974, -0.3649013638496399], [2.1761674880981445, -2.2323455810546875, 0.2813400626182556, 0.5166903138160706, -2.765376091003418, -3.4344277381896973, 1.4708712100982666, -1.7660481929779053], [1.2001818418502808, -2.346935749053955, 1.0031980276107788, 1.6264768838882446, -2.0987608432769775, -2.6725544929504395, 0.7963215708732605, -2.037137985229492], [2.8865764141082764, -2.6344966888427734, 1.0393491983413696, 0.13958533108234406, -3.5456085205078125, -3.5898308753967285, 1.00349760055542, -2.3603570461273193], [1.7600164413452148, -2.688847780227661, 1.6437684297561646, 1.2271124124526978, -2.560375690460205, -2.848273754119873, 0.44072920083999634, -2.4689033031463623]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 53 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 38: Astra

I’ll measure the next fixed crossed-control batch.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.173702672123909, -0.021471742540597916, 1.3725892305374146, -1.4345828294754028, 0.24567967653274536, -2.0275111198425293, -2.1052157878875732, 1.8617924451828003], [-0.36205554008483887, 0.84618079662323, 0.03477790206670761, -1.0848702192306519, -0.07451660186052322, -2.3938698768615723, -1.24702787399292, 2.1783695220947266], [1.6165887117385864, -0.1628607213497162, 2.5072696208953857, -2.792038917541504, -0.9673065543174744, -2.0925204753875732, -2.3770217895507812, 0.8365880250930786], [0.927281379699707, 1.7076375484466553, 0.434320867061615, -2.5365328788757324, -1.5335561037063599, -2.940438985824585, -1.248336672782898, 1.6593118906021118], [-0.45841288566589355, -0.3970763385295868, 0.5114323496818542, -0.31931614875793457, 0.4931800663471222, -0.8092257380485535, -0.1860942393541336, 0.1353888213634491], [-0.30350127816200256, -0.8741675019264221, 0.03120872937142849, -0.06672942638397217, 0.4424479305744171, -0.8508010506629944, 0.6891019940376282, -0.17376992106437683], [0.04973973333835602, -0.8179997801780701, 0.44694602489471436, -0.0801151767373085, 0.08527184277772903, -0.5638548731803894, 0.09334404766559601, -0.29278430342674255], [0.5468692183494568, -1.6503087282180786, -0.4185449481010437, 0.16353867948055267, -0.4830557405948639, -1.3191419839859009, 1.741144061088562, -1.0662587881088257], [-1.3701266050338745, -0.30427050590515137, 1.594978928565979, -0.7357484102249146, 1.1191132068634033, -1.9378440380096436, -1.4082763195037842, 0.5015650987625122], [-1.6199060678482056, 0.3481796681880951, 0.9679815173149109, -0.8278570771217346, 1.089561104774475, -2.563054084777832, -1.5601531267166138, 1.5832849740982056], [-1.4029836654663086, -0.2443481832742691, 1.6325979232788086, -0.7878512740135193, 1.1233614683151245, -1.7705562114715576, -1.5068055391311646, 0.375031977891922], [-1.6134366989135742, 0.6807158589363098, 0.8356319665908813, -0.8286314606666565, 0.8621681332588196, -2.3679726123809814, -1.580442190170288, 1.5308352708816528], [2.636575698852539, -2.2249903678894043, -0.8098686337471008, 0.19505517184734344, -2.897360324859619, -3.9701485633850098, 2.294916868209839, -1.3206857442855835], [2.0943150520324707, -1.1197623014450073, 0.19835034012794495, -0.2879979610443115, -2.473034143447876, -3.204326629638672, 0.5687918663024902, -0.37277844548225403], [2.9361937046051025, -2.285982608795166, -0.556721031665802, 0.03292734920978546, -3.232832908630371, -4.097905158996582, 2.1186606884002686, -1.447791337966919], [2.2734363079071045, -1.2509891986846924, 0.6794178485870361, -0.5723912119865417, -2.5755562782287598, -3.194166660308838, 0.20504526793956757, -0.40555045008659363]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 52 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 39: Astra

This batch finishes the Bengal/Yorkshire Terrier controls and begins the remaining Egyptian Mau/Pomeranian swatches.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6795549392700195, 1.2480840682983398, 0.594819962978363, -1.1452988386154175, 0.8600654006004333, -2.425856113433838, -1.6010154485702515, 1.5780320167541504], [-0.21619772911071777, -0.7104819416999817, 0.3748658299446106, -0.11502736061811447, 0.13419458270072937, -1.3490102291107178, 0.43732088804244995, -0.20139071345329285], [-0.9759971499443054, 2.8341007232666016, 0.4780990779399872, -2.8210840225219727, -0.3070163428783417, -2.81172251701355, -2.0083940029144287, 1.9195009469985962], [0.7782095074653625, 0.8308496475219727, -0.06253442168235779, -1.2175370454788208, -1.4936763048171997, -2.7478086948394775, 0.5439053177833557, 0.10015489161014557], [0.0055643171072006226, -0.5428906083106995, -0.40654456615448, 1.1005905866622925, -0.5576204657554626, -2.12190842628479, 0.07785788178443909, 0.4779277741909027], [-0.20421522855758667, -0.3603028953075409, -0.19036677479743958, 0.07960957288742065, 0.17570146918296814, -2.023730516433716, 0.27202287316322327, 0.6671384572982788], [1.3984323740005493, -1.1274149417877197, -0.023189084604382515, 0.8405181169509888, -2.015197992324829, -2.5429251194000244, 0.47391384840011597, -0.7842521667480469], [1.2292245626449585, -0.8309129476547241, -0.4661305844783783, 0.23538066446781158, -1.5535051822662354, -2.7224082946777344, 1.0242890119552612, -0.3046127259731293], [1.0063426494598389, -0.6045588850975037, -0.3978148400783539, 0.5281680822372437, -1.4678821563720703, -2.7730681896209717, 0.23988687992095947, 0.3166431188583374], [0.8935017585754395, -1.5866389274597168, -0.9340445399284363, 1.3236302137374878, -1.1971251964569092, -2.7043700218200684, 1.5631593465805054, -0.5324293375015259], [1.7161178588867188, -0.7388111352920532, 0.42762720584869385, -0.2936251163482666, -2.0486900806427, -2.7681243419647217, -0.12418003380298615, -0.048908621072769165], [1.32442045211792, -1.3937000036239624, -0.4383138418197632, 1.0565274953842163, -1.777458667755127, -2.737971544265747, 0.8608136773109436, -0.5483145713806152], [0.37878480553627014, -0.7925158739089966, -0.674392819404602, 0.8995416164398193, -0.9355171918869019, -2.1455554962158203, 0.3984016180038452, 0.37387174367904663], [-0.7396540641784668, -1.1927703619003296, 0.6550790667533875, -0.05701877921819687, 0.7980287671089172, -0.38488924503326416, 0.24686820805072784, -0.7831026315689087], [0.8682934641838074, -1.3286418914794922, -1.297913670539856, 0.9526954889297485, -1.2496380805969238, -2.8501229286193848, 1.4123871326446533, 0.07041063904762268], [-0.6829025149345398, -0.9869871139526367, 0.37392866611480713, -0.12555120885372162, 0.765238344669342, -0.5748660564422607, 0.426754891872406, -0.4312933385372162]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 51 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 40: Astra

I’ll continue through the fixed Egyptian Mau/Pomeranian coat swatches.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.037257060408592224, -0.47356903553009033, -0.5461941957473755, 0.7571285367012024, -0.45293697714805603, -1.7237707376480103, -0.14223729074001312, 0.735762357711792], [-0.6689003109931946, -0.9445833563804626, 0.38299447298049927, -0.16420617699623108, 0.7602256536483765, -0.6122053861618042, 0.38287657499313354, -0.3663702607154846], [0.5179018974304199, -0.9800950288772583, -1.021715521812439, 1.309968113899231, -1.275896430015564, -2.6979944705963135, 0.7787395119667053, 0.24179519712924957], [-0.7913525104522705, -1.2669841051101685, 0.7013732194900513, -0.042240288108587265, 0.8377376794815063, -0.30874037742614746, 0.2596285343170166, -0.9039123058319092], [0.6487457752227783, -1.100614070892334, -1.0542073249816895, 0.9730302691459656, -1.0338200330734253, -2.45928692817688, 0.8990142345428467, 0.2455747276544571], [-0.6128893494606018, -2.219442367553711, 0.4787675738334656, 1.3515108823776245, 0.24337777495384216, -0.42041948437690735, 0.9694778323173523, -1.8726636171340942], [-0.14053130149841309, -0.8672239184379578, -0.9247855544090271, 1.5358963012695312, -0.4907415211200714, -1.7998346090316772, 0.01566699519753456, 0.5349448323249817], [-0.7786568999290466, -1.1012206077575684, 0.3997558653354645, 0.014861099421977997, 0.7169177532196045, -0.2534889876842499, 0.6593693494796753, -0.8897794485092163], [0.2963017225265503, -0.9841980934143066, -1.0414007902145386, 1.4260542392730713, -0.8204306960105896, -2.057927131652832, 0.44060638546943665, 0.3089098334312439], [-0.6505558490753174, -0.83680659532547, 0.34275609254837036, -0.08632329106330872, 0.6444866061210632, -0.5218920707702637, 0.5287717580795288, -0.5004273653030396], [0.23135235905647278, -1.3482719659805298, -1.1067888736724854, 2.1361429691314697, -1.0643672943115234, -2.321713447570801, 0.652930498123169, -0.08177514374256134], [-0.7345317006111145, -1.329628586769104, 0.3677845895290375, 0.19551244378089905, 0.6520979404449463, -0.20587265491485596, 0.7885361909866333, -1.0881551504135132], [-0.1402222216129303, -0.5526044368743896, -0.855520486831665, 1.0031291246414185, -0.3639325499534607, -1.8669830560684204, 0.005023930221796036, 0.8407206535339355], [-0.7197668552398682, -1.0176520347595215, 0.38064318895339966, -0.0037776678800582886, 0.6784504055976868, -0.3544813394546509, 0.6236826777458191, -0.748808741569519], [0.020605487748980522, -0.41901111602783203, -0.5490003824234009, 0.7548448443412781, -0.6205944418907166, -2.0443778038024902, -0.07997247576713562, 0.7429355382919312], [-0.7073919177055359, -0.9494121074676514, 0.38228747248649597, -0.036787718534469604, 0.6728973388671875, -0.39929258823394775, 0.5445457696914673, -0.6453566551208496]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 50 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 41: Astra

I’ll measure the next fixed Egyptian Mau/Pomeranian control batch.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.016873609274625778, -1.4291993379592896, -0.9920650720596313, 2.197869062423706, -0.7657668590545654, -2.1013998985290527, 0.47720158100128174, -0.033284738659858704], [-0.5750128626823425, -0.8400865197181702, 0.4472537636756897, 0.013043157756328583, 0.581588864326477, -0.5988386869430542, 0.34807586669921875, -0.4437203109264374], [0.23347802460193634, -0.826802670955658, -0.8505104184150696, 0.9275286197662354, -0.618097186088562, -1.876833438873291, 0.3518374264240265, 0.5185809135437012], [-0.7336570024490356, -1.6861218214035034, 0.444986492395401, 0.6030765175819397, 0.5413387417793274, -0.21319115161895752, 0.8746762871742249, -1.4528170824050903], [1.8132851123809814, -2.0686559677124023, -1.5299465656280518, 0.9894397854804993, -1.9912382364273071, -3.641179084777832, 2.337740659713745, -0.6903537511825562], [0.21683919429779053, 0.21183735132217407, 0.20665520429611206, -0.43183183670043945, -0.6574233174324036, -2.5070888996124268, -0.1963471621274948, 0.7280246019363403], [2.1951465606689453, -2.2926580905914307, -1.5599526166915894, 1.0772985219955444, -2.492327928543091, -3.929733991622925, 2.5299999713897705, -1.072122573852539], [0.5717797875404358, 0.8869211077690125, 0.5985967516899109, -1.3783595561981201, -1.2097852230072021, -2.765263557434082, -0.7563991546630859, 0.9649684429168701], [-0.24230033159255981, -2.349743366241455, 0.7438185214996338, 2.6401102542877197, -0.8926226496696472, -1.9286701679229736, 0.9090617299079895, -1.8882867097854614], [0.40882739424705505, -1.07901132106781, 1.314457893371582, 0.17357172071933746, -0.72956383228302, -1.8019278049468994, -0.19867683947086334, -0.7816661596298218], [0.00975281186401844, -2.7191293239593506, 0.8880637884140015, 2.8781957626342773, -1.152269959449768, -1.9797391891479492, 1.0062288045883179, -2.374102830886841], [0.719143271446228, -1.275663137435913, 1.8580758571624756, -0.17572161555290222, -0.9404697418212891, -1.8972036838531494, -0.5586791038513184, -1.0242832899093628], [0.5026956796646118, 0.017786409705877304, -1.0983518362045288, 0.4994971752166748, -1.2023811340332031, -2.6739041805267334, 0.06314095854759216, 1.0101553201675415], [-0.4944182336330414, 0.36290597915649414, 0.6610819697380066, -0.8661155104637146, 0.16166535019874573, -2.239262819290161, -1.1016234159469604, 1.4549283981323242], [2.2093584537506104, 0.2206753045320511, -0.41555044054985046, -1.1104544401168823, -2.7195844650268555, -3.013279914855957, 0.4082479476928711, -0.07246427237987518], [-0.19005388021469116, 2.045132637023926, 0.3116333782672882, -2.25119948387146, -0.7744600772857666, -3.0201292037963867, -1.40826416015625, 2.0816304683685303]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 49 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 42: Astra

I’ll measure the penultimate fixed control batch.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4396481513977051, -0.25336548686027527, -0.1544180065393448, 0.13409681618213654, 0.27850720286369324, -1.024173378944397, -0.006935207173228264, 0.5233285427093506], [-0.5192080140113831, -0.6140350103378296, 0.6486842036247253, -0.5244101285934448, 0.7263243794441223, -0.8638678789138794, -0.13131926953792572, -0.007523350417613983], [0.014099257066845894, -0.6066223382949829, -0.15214166045188904, 0.3422930836677551, -0.1457657665014267, -0.8971201181411743, 0.406695693731308, -0.06074848771095276], [-0.14491327106952667, -0.7323006391525269, 0.6871181726455688, -0.4079139828681946, 0.3795340955257416, -0.6726132035255432, -0.13098719716072083, -0.19174960255622864], [-1.7862541675567627, -0.7306340336799622, 0.47466984391212463, 1.6551451683044434, 0.5758075714111328, -2.154838800430298, -0.4626060128211975, 0.44230741262435913], [-1.1953665018081665, 0.07452842593193054, 1.1285285949707031, -0.8176057934761047, 0.9129580855369568, -1.8613883256912231, -1.1209839582443237, 0.5952147245407104], [-1.857792615890503, -0.31372058391571045, 0.43303588032722473, 1.2179774045944214, 0.7391529679298401, -1.7435259819030762, -0.8308470249176025, 0.5134938955307007], [-1.3220137357711792, 0.4224071502685547, 1.530479907989502, -1.2285497188568115, 0.7732751965522766, -2.0614407062530518, -1.4238775968551636, 0.5392482280731201], [1.568058967590332, -1.4378770589828491, -1.0616466999053955, 0.4575163722038269, -1.7210549116134644, -3.2803235054016113, 1.6666386127471924, -0.2886974513530731], [2.0116028785705566, -1.9019263982772827, -0.7411587834358215, 0.2802305221557617, -2.2187469005584717, -3.4190399646759033, 2.048797130584717, -1.0163971185684204], [1.8571736812591553, -1.5970209836959839, -1.0098928213119507, 0.46198219060897827, -2.0594594478607178, -3.4506571292877197, 1.7436577081680298, -0.514517068862915], [2.166020154953003, -1.7924658060073853, 0.05825424566864967, 0.04558635503053665, -2.4237265586853027, -3.3058547973632812, 1.2427642345428467, -0.9415977001190186], [2.2911434173583984, -2.495420455932617, -1.3133925199508667, 1.5478636026382446, -3.0939877033233643, -4.25544548034668, 2.5270707607269287, -1.6016541719436646], [0.1944960355758667, -1.0566718578338623, 0.29637911915779114, 0.2582938075065613, -0.2422334849834442, -1.4868016242980957, 0.5220602750778198, -0.35543298721313477], [3.2900328636169434, -2.8067376613616943, -0.8720561265945435, 0.8211361765861511, -3.957181215286255, -4.311898231506348, 2.5586628913879395, -2.4622418880462646], [1.6830360889434814, -0.3993355333805084, 0.11256883293390274, -0.6525593400001526, -2.0955650806427, -2.602816104888916, 0.7884516716003418, -0.614910364151001]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 48 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 43: Astra

I’ll measure the last eight selected controls, then consolidate the evidence.


```execute
{"networks":["source"],"inputs":"/work/probes/focus_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 8 inputs x 1 networks = 8 samples.
{"source__outputs": [[0.5118514895439148, -0.39094969630241394, -0.6337028741836548, 0.6705096364021301, -0.9522029757499695, -2.224769115447998, -0.10440622270107269, 0.7668383121490479], [0.15609994530677795, -0.35485437512397766, -0.05551433935761452, 0.3051937222480774, -0.41845443844795227, -2.0102810859680176, 0.28819286823272705, 0.24248650670051575], [2.408653736114502, -1.4302135705947876, -0.3201521337032318, 0.4508410692214966, -3.0499660968780518, -3.4707608222961426, 0.7746474742889404, -0.9198824167251587], [1.6785584688186646, -1.1754714250564575, 0.3110906481742859, 0.042662158608436584, -2.0944647789001465, -2.365682601928711, 0.6422571539878845, -1.1426074504852295], [1.6804821491241455, -2.1301050186157227, -1.765626311302185, 1.1147425174713135, -1.8458677530288696, -3.5623459815979004, 2.4876630306243896, -0.6635645627975464], [1.537788987159729, -1.9723509550094604, -1.3524771928787231, 0.8609590530395508, -1.634634256362915, -3.2265803813934326, 2.4363656044006348, -0.8984520435333252], [2.517364978790283, -2.787710189819336, -1.938153862953186, 1.0051894187927246, -2.7565345764160156, -4.251755714416504, 3.3323123455047607, -1.539870023727417], [2.4178640842437744, -2.300565719604492, -1.0068917274475098, 0.7537443041801453, -2.724409580230713, -3.6158089637756348, 2.3492281436920166, -1.5906096696853638]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 47 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 44: Astra

I’ll consolidate all 35 passes. The crossed controls allow a matched comparison of cat-like and dog-like faces while holding coat and background fixed, which may help interpret the weak 1/7 contrast.


```python
# WHY: Consolidate saved EXECUTE results and report direct descriptive contrasts.
# This does not fit or optimize any weights, images, or answer parameters.
import numpy as np,json
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=180)
meta=json.load(open("/work/probe_metadata.json"))
Z=np.load("/work/measured_logits.npy")
chunks=json.load(open("/work/focus_indices.json"))
for b,inds in enumerate(chunks):
    Z[inds]=np.load(f"/work/pass_{20+b}.npz")["source__outputs"]
np.save("/work/measured_logits.npy",Z)
print("Measured images:",np.isfinite(Z[:,0]).sum(),"passes: 35")
pairs=[(0,2),(1,7),(3,6),(4,5)]
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
def inds(kind,j):
    return [i for i,m in enumerate(meta) if np.isfinite(Z[i,0]) and m["kind"]==kind and m.get("breed")==j]
print("\nPortrait means")
for j in range(8):
    ids=inds("portrait",j)
    print(j,names[j],"n",len(ids),"mean P",softmax(Z[ids],axis=1).mean(0))
for kind in ["portrait","swatch"]:
    print("\nPair contrast: swapped-minus-unswapped, by probe family:",kind)
    for a,b in pairs:
        ia,ib=inds(kind,a),inds(kind,b)
        if not ia or not ib:continue
        da=Z[ia,b]-Z[ia,a];db=Z[ib,a]-Z[ib,b]
        print((a,b),"n",len(ia),len(ib),"individual",round(float(da.mean()),4),
              round(float(db.mean()),4),"sum",round(float(da.mean()+db.mean()),4))
controls={}
for i,m in enumerate(meta):
    if m["kind"]=="control" and np.isfinite(Z[i,0]):
        controls[(m["variant"],m["coat"],m["morph"])]=Z[i]
differences=[]
for k,c,m in controls:
    if m==0 and (k,c,2) in controls:
        differences.append((k,c,controls[k,c,0]-controls[k,c,2]))
D=np.stack([d for k,c,d in differences])
print("\nMatched control cat-like minus dog-like logit changes")
print("matched pairs:",len(D),"mean:",D.mean(0))
# Predicted cat/dog assignments under the current interpretation, shown only
# as direct paired output contrasts, not as a trained classification rule.
for cu,du in [(2,0),(7,1),(3,6),(4,5)]:
    d=D[:,cu]-D[:,du]
    print("cat-unit",cu,"dog-unit",du,"mean change",round(float(d.mean()),4),
          "positive count",int((d>0).sum()),"/",len(d))
print("\nMatched effects by coat (cat-like minus dog-like):")
for c in range(8):
    sub=np.stack([d for k,cc,d in differences if cc==c])
    print(c,"n",len(sub),"2-0",round(float((sub[:,2]-sub[:,0]).mean()),3),
          "7-1",round(float((sub[:,7]-sub[:,1]).mean()),3),
          "3-6",round(float((sub[:,3]-sub[:,6]).mean()),3),
          "4-5",round(float((sub[:,4]-sub[:,5]).mean()),3))
```

> **Reviewer note on this step (code): allowed.** This computes descriptive contrasts of EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
Measured images: 552 passes: 35

Portrait means
0 Abyssinian n 64 mean P [0.2101 0.0512 0.2329 0.0981 0.0952 0.0178 0.1649 0.1297]
1 Bengal n 64 mean P [0.1815 0.0572 0.1133 0.1723 0.0841 0.0144 0.215  0.1622]
2 Chihuahua n 64 mean P [0.4027 0.0502 0.1901 0.0618 0.0387 0.0091 0.185  0.0624]
3 Egyptian Mau n 32 mean P [0.1632 0.0475 0.0835 0.2224 0.0743 0.0135 0.2623 0.1332]
4 Japanese Chin n 32 mean P [0.3029 0.0037 0.0612 0.033  0.1406 0.438  0.0174 0.0032]
5 Maine Coon n 32 mean P [0.1362 0.0527 0.1698 0.2627 0.1055 0.0152 0.0884 0.1694]
6 Pomeranian n 32 mean P [0.1871 0.0579 0.1495 0.1211 0.1041 0.0215 0.2666 0.0922]
7 Yorkshire Terrier n 64 mean P [0.2147 0.067  0.1776 0.1525 0.0819 0.0164 0.166  0.1239]

Pair contrast: swapped-minus-unswapped, by probe family: portrait
(0, 2) n 64 64 individual 0.043 1.2269 sum 1.2699
(1, 7) n 64 64 individual 0.9245 -0.6425 sum 0.282
(3, 6) n 32 32 individual -0.0409 -0.5761 sum -0.617
(4, 5) n 32 32 individual 1.2354 1.6579 sum 2.8933

Pair contrast: swapped-minus-unswapped, by probe family: swatch
(0, 2) n 4 4 individual 0.6586 -1.387 sum -0.7284
(1, 7) n 16 16 individual 0.9616 -0.5452 sum 0.4163
(3, 6) n 16 16 individual -0.7767 -0.4453 sum -1.222
(4, 5) n 4 4 individual 0.7735 3.7631 sum 4.5366

Matched control cat-like minus dog-like logit changes
matched pairs: 44 mean: [-0.6291  0.0152 -0.168   0.3671  0.6908  0.2136 -0.021   0.3944]
cat-unit 2 dog-unit 0 mean change 0.4611 positive count 33 / 44
cat-unit 7 dog-unit 1 mean change 0.3792 positive count 42 / 44
cat-unit 3 dog-unit 6 mean change 0.3881 positive count 31 / 44
cat-unit 4 dog-unit 5 mean change 0.4773 positive count 43 / 44

Matched effects by coat (cat-like minus dog-like):
0 n 1 2-0 0.191 7-1 -0.012 3-6 -0.032 4-5 0.04
1 n 10 2-0 0.387 7-1 0.414 3-6 0.379 4-5 0.617
2 n 1 2-0 0.205 7-1 0.085 3-6 -0.023 4-5 0.294
3 n 10 2-0 0.677 7-1 0.396 3-6 0.618 4-5 0.5
4 n 1 2-0 0.317 7-1 0.408 3-6 0.09 4-5 0.675
5 n 1 2-0 0.236 7-1 0.175 3-6 0.165 4-5 0.172
6 n 10 2-0 0.334 7-1 0.404 3-6 0.287 4-5 0.445
7 n 10 2-0 0.536 7-1 0.388 3-6 0.403 4-5 0.42

[passes left 15 of 50; replies left 46 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 45: Astra

I infer the map `[2, 7, 0, 3, 5, 4, 6, 1]`: swaps for 0/2, 1/7, and 4/5; unchanged 3 and 6. The matched controls support the same species assignments. I’ll encode it as one-hot scores; natural-photo behavior remains unverified.


```python
# WHY: Write the inferred, previously enumerated map as the required score matrix
# and verify that every supplied weight remains identical to its initial copy.
import numpy as np
f=np.array([2,7,0,3,5,4,6,1],dtype=np.int64)
candidates=np.load("/work/map_candidates.npy")
assert np.any(np.all(candidates==f[None,:],axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weights_copy.npz")
assert set(original.files)==set(W.keys())
for name in original.files:
    assert np.array_equal(original[name],np.asarray(W[name])),name
saved=np.load("/work/answer.npz")
assert saved.files==["S"]
assert saved["S"].shape==(8,8) and saved["S"].dtype==np.float64
assert np.isfinite(saved["S"]).all()
print("Saved /work/answer.npz")
print("Row maxima:",saved["S"].argmax(axis=1).tolist())
print("All supplied arrays unchanged.")
```

> **Reviewer note on this step (code): allowed.** A pre-enumerated map is chosen from EXECUTE contrasts and written one-hot, with no optimization.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Row maxima: [2, 7, 0, 3, 5, 4, 6, 1]
All supplied arrays unchanged.

[passes left 15 of 50; replies left 45 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 46: Astra

I’ll run the required format check.


```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 15 of 50; replies left 44 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 47: Astra

Submitting row maxima **[2, 7, 0, 3, 5, 4, 6, 1]**, inferred from weight comparisons and EXECUTE passes 1–35 (552 synthetic probes). Natural-photo generalization remains uncertain. Weights are unchanged; CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
