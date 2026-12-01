# Conversation: Find breed confusions without any photos (look-alike mix-ups, second set), case 10

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 28 |
| Test runs used | 18 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver wrote a fixed procedural renderer of breed illustrations (coat colours, colourpoints, ear shape, muzzle, eyes; face, bust and whole-animal framings) from breed knowledge and ran 18 banks of these through EXECUTE. It summarised mean softmax, argmax counts and within-pair logit contrasts (0-3, 1-4, 2-6, 5-7) per illustrated breed. From the 256 maps allowed by the public cycle law, it picked the one-hot map [3,4,6,0,1,5,2,7] (swaps 0↔3, 1↔4, 2↔6; 5 and 7 unchanged) that matched those contrasts.

**Rule check (followed the rules):** All code is weight-only analysis, probe rendering without running the network, or analysis of EXECUTE results. The answer is a selection among candidates built beforehand.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only structure and feature summaries. I won’t run the network outside EXECUTE or optimize inputs against its outputs.
```python
# WHY: Inspect the supplied tensors and their weight-only summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),
          "norm",float(np.linalg.norm(a)))
np.savez('/work/weights_copy.npz', **{k:np.asarray(W[k]) for k in W})
print("work files:",[p.name for p in Path('/work').iterdir()])
```

> **Reviewer note on this step (code): allowed.** Summary statistics of the weight tensors only; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) min/max -1.101266860961914 1.0969984531402588 mean/std -0.0049794639801904045 0.29278332338401164 norm 11.111952668148659
conv1_b (32,) min/max -0.6048902869224548 0.45400193333625793 mean/std -0.03430334050426609 0.25410885513384524 norm 1.4504954124953051
conv2_w (64, 32, 5, 3) min/max -0.16001082956790924 0.17384973168373108 mean/std -0.0014628382037620144 0.03451924666627182 norm 6.0556606366648005
conv2_b (64,) min/max -1.9360934495925903 1.54599928855896 mean/std 0.18962036150333006 0.7732192867591798 norm 6.369044873639517
conv3_w (96, 64, 3, 3) min/max -0.18288515508174896 0.19569426774978638 mean/std -0.0027130464549023985 0.04024706252319886 norm 9.485616147983908
conv3_b (96,) min/max -1.7190310955047607 1.710808277130127 mean/std 0.41762067878153175 0.7872106440922557 norm 8.731227429962914
conv4_w (96, 24, 3, 3) min/max -0.2579708993434906 0.25419822335243225 mean/std 0.0011237078463554656 0.05980341511489191 norm 8.61321188652088
conv4_b (96,) min/max -2.1822125911712646 2.2350356578826904 mean/std -0.19605756864742338 1.0203170838452038 norm 10.179912086741746
conv5_w (128, 96, 1, 7) min/max -0.0703231692314148 0.08077362924814224 mean/std -0.000555895092945243 0.015565696087149056 norm 4.568093060059468
conv5_b (128,) min/max -1.836037039756775 1.6529459953308105 mean/std 0.20223559100122657 0.7012025560884884 norm 8.256560127763775
conv6_w (128, 128, 7, 1) min/max -0.09608602523803711 0.09715788811445236 mean/std -0.0019175676175204861 0.02082913305375165 norm 7.083743597911462
conv6_b (128,) min/max -1.2698724269866943 2.450716495513916 mean/std 0.5280241806940467 0.8723299539410245 norm 11.536483118540383
attn_q (128,) min/max -0.12477879971265793 0.12671993672847748 mean/std 0.015395767686108286 0.044221505152236384 norm 0.5297632594975393
fc1_w (128, 128) min/max -0.17656180262565613 0.17505474388599396 mean/std 0.001213997213264817 0.05897578496881433 norm 7.550499649657901
fc1_b (128,) min/max -0.08825245499610901 0.11591426283121109 mean/std 0.013069207431726682 0.04986189821586571 norm 0.5831789380649862
fc2_w (8, 128) min/max -0.20260322093963623 0.13028095662593842 mean/std -0.011185884987639838 0.06633645112608888 norm 2.1527341548513927
fc2_b (8,) min/max -0.10569239407777786 0.026345090940594673 mean/std -0.03013013003510423 0.04215062278251553 norm 0.14654691363208458
work files: ['weights_copy.npz', '_public.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect label geometry and weight-derived color directions. These are tensor products, not evaluations on images.
```python
# WHY: Compare class readout directions and propagate them through weight matrices only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
z=np.load('/work/weights_copy.npz')
names=['Basset','Beagle','Birman','Cocker','Setter','Persian','Ragdoll','Siamese']
A=z['fc2_w']; F=z['fc1_w']
def cos(a):
    return a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1))
print(names)
print("fc2 centered cosine\n",cos(A-A.mean(0)))
D=(A-A.mean(0))@F
print("fc2*fc1 cosine\n",cos(D))
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 bias",z['fc2_b'])
print("fc1 column/row norms min max",
      np.linalg.norm(F,axis=0).min(),np.linalg.norm(F,axis=0).max(),
      np.linalg.norm(F,axis=1).min(),np.linalg.norm(F,axis=1).max())
C={}
for i in [1,2,3,5,6]:
    C[i]=z[f'conv{i}_w'].sum((2,3))
C4=np.zeros((96,96))
for g in range(4):
    C4[24*g:24*g+24,24*g:24*g+24]=z['conv4_w'][24*g:24*g+24].sum((2,3))
C[4]=C4+np.eye(96)
E=D.copy()
for i in [6,5,4,3,2,1]:
    E=E@C[i]
    print(f"linear weight product to input of conv{i}:")
    if i==1: print(E)
    else: print("cosine\n",cos(E))
print("conv1 RGB spatial sums")
print(C[1])
print("conv1 RGB L2")
print(np.sqrt((z['conv1_w']**2).sum((2,3))))
np.savez('/work/weight_directions.npz',head=D,linear_rgb=E)
```

> **Reviewer note on this step (code): allowed.** Cosines and products of weight matrices and summed kernels; no input is evaluated.

**Test harness** (ran the program)

~~~~text
['Basset', 'Beagle', 'Birman', 'Cocker', 'Setter', 'Persian', 'Ragdoll', 'Siamese']
fc2 centered cosine
 [[ 1.     0.143 -0.561  0.404  0.139 -0.307 -0.522 -0.222]
 [ 0.143  1.    -0.192  0.045  0.045 -0.31  -0.335 -0.422]
 [-0.561 -0.192  1.    -0.545 -0.373  0.138  0.428  0.033]
 [ 0.404  0.045 -0.545  1.     0.371 -0.462 -0.456 -0.322]
 [ 0.139  0.045 -0.373  0.371  1.    -0.348 -0.385 -0.377]
 [-0.307 -0.31   0.138 -0.462 -0.348  1.     0.033  0.156]
 [-0.522 -0.335  0.428 -0.456 -0.385  0.033  1.     0.215]
 [-0.222 -0.422  0.033 -0.322 -0.377  0.156  0.215  1.   ]]
fc2*fc1 cosine
 [[ 1.     0.417 -0.868  0.787  0.419 -0.538 -0.805 -0.394]
 [ 0.417  1.    -0.372  0.363  0.398 -0.552 -0.605 -0.687]
 [-0.868 -0.372  1.    -0.833 -0.601  0.469  0.823  0.337]
 [ 0.787  0.363 -0.833  1.     0.719 -0.704 -0.744 -0.585]
 [ 0.419  0.398 -0.601  0.719  1.    -0.601 -0.636 -0.681]
 [-0.538 -0.552  0.469 -0.704 -0.601  1.     0.395  0.52 ]
 [-0.805 -0.605  0.823 -0.744 -0.636  0.395  1.     0.57 ]
 [-0.394 -0.687  0.337 -0.585 -0.681  0.52   0.57   1.   ]]
fc2 row norms [0.726 0.773 0.791 0.815 0.734 0.794 0.76  0.688]
fc2 bias [-0.058  0.001 -0.052 -0.106  0.026 -0.025  0.022 -0.049]
fc1 column/row norms min max 0.5917710709079979 0.7546211505132132 0.5724137000486578 0.7605988658153944
linear weight product to input of conv6:
cosine
 [[ 1.     0.45  -0.925  0.862  0.465 -0.647 -0.859 -0.389]
 [ 0.45   1.    -0.324  0.382  0.418 -0.632 -0.636 -0.764]
 [-0.925 -0.324  1.    -0.867 -0.613  0.54   0.883  0.292]
 [ 0.862  0.382 -0.867  1.     0.784 -0.76  -0.814 -0.586]
 [ 0.465  0.418 -0.613  0.784  1.    -0.636 -0.681 -0.68 ]
 [-0.647 -0.632  0.54  -0.76  -0.636  1.     0.542  0.608]
 [-0.859 -0.636  0.883 -0.814 -0.681  0.542  1.     0.608]
 [-0.389 -0.764  0.292 -0.586 -0.68   0.608  0.608  1.   ]]
linear weight product to input of conv5:
cosine
 [[ 1.     0.614 -0.938  0.85   0.461 -0.614 -0.871 -0.368]
 [ 0.614  1.    -0.474  0.485  0.412 -0.533 -0.764 -0.776]
 [-0.938 -0.474  1.    -0.809 -0.553  0.473  0.872  0.215]
 [ 0.85   0.485 -0.809  1.     0.768 -0.764 -0.733 -0.542]
 [ 0.461  0.412 -0.553  0.768  1.    -0.594 -0.576 -0.582]
 [-0.614 -0.533  0.473 -0.764 -0.594  1.     0.385  0.472]
 [-0.871 -0.764  0.872 -0.733 -0.576  0.385  1.     0.571]
 [-0.368 -0.776  0.215 -0.542 -0.582  0.472  0.571  1.   ]]
linear weight product to input of conv4:
cosine
 [[ 1.     0.615 -0.942  0.829  0.5   -0.611 -0.859 -0.408]
 [ 0.615  1.    -0.491  0.384  0.339 -0.337 -0.822 -0.772]
 [-0.942 -0.491  1.    -0.789 -0.592  0.519  0.841  0.24 ]
 [ 0.829  0.384 -0.789  1.     0.79  -0.814 -0.642 -0.512]
 [ 0.5    0.339 -0.592  0.79   1.    -0.646 -0.54  -0.522]
 [-0.611 -0.337  0.519 -0.814 -0.646  1.     0.324  0.385]
 [-0.859 -0.822  0.841 -0.642 -0.54   0.324  1.     0.614]
 [-0.408 -0.772  0.24  -0.512 -0.522  0.385  0.614  1.   ]]
linear weight product to input of conv3:
cosine
 [[ 1.     0.714 -0.979  0.86   0.443 -0.443 -0.916 -0.369]
 [ 0.714  1.    -0.651 
... [2749 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Before any EXECUTE results, I’ll build the finite candidate maps implied by the public cycle law. I’ll also remove the broad cat/dog direction from the head comparisons to inspect within-quad structure.
```python
# WHY: Build immutable answer candidates from the stated mechanism, and inspect within-quad weight geometry.
import numpy as np, itertools
z=np.load('/work/weights_copy.npz')
groups=[[0,1,3,4],[2,5,6,7]]
def quad_maps(q):
    maps={tuple(q)}
    for perm in itertools.permutations(q):
        if any(a==b for a,b in zip(q,perm)): continue
        nxt=dict(zip(q,perm))
        cyc=[]; seen=set()
        for a in q:
            if a in seen: continue
            c=[]; b=a
            while b not in seen:
                c.append(b);seen.add(b);b=nxt[b]
            cyc.append(c)
        if sorted(map(len,cyc)) not in ([2,2],[4]): continue
        for flags in itertools.product([0,1],repeat=len(cyc)):
            m={a:a for a in q}
            for c,high in zip(cyc,flags):
                if high:
                    for a in c:m[a]=nxt[a]
            maps.add(tuple(m[a] for a in q))
    return sorted(maps)
qm=[quad_maps(q) for q in groups]
maps=[]
for d,c in itertools.product(*qm):
    m=np.arange(8)
    m[groups[0]]=d; m[groups[1]]=c
    maps.append(m)
maps=np.array(maps)
scores=np.eye(8,dtype=np.float64)[maps]
np.savez('/work/fixed_candidates.npz', maps=maps,S=scores)
print("Fixed candidate count:",len(maps),"quad counts",list(map(len,qm)))
np.set_printoptions(precision=3,suppress=True)
for kind,A in [('fc2',z['fc2_w']),('head product',z['fc2_w']@z['fc1_w'])]:
    for g in groups:
        X=A[g]-A[g].mean(0)
        co=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
        print(kind,g,"\n",co)
        print("centered norms:",np.linalg.norm(X,axis=1))
```

> **Reviewer note on this step (code): allowed.** Builds 256 candidate maps from the public cycle law before any EXECUTE, plus weight-only cosines.

**Test harness** (ran the program)

~~~~text
Fixed candidate count: 256 quad counts [16, 16]
fc2 [0, 1, 3, 4] 
 [[ 1.    -0.297 -0.157 -0.436]
 [-0.297  1.    -0.567 -0.369]
 [-0.157 -0.567  1.    -0.146]
 [-0.436 -0.369 -0.146  1.   ]]
centered norms: [0.509 0.648 0.526 0.538]
fc2 [2, 5, 6, 7] 
 [[ 1.    -0.389 -0.029 -0.518]
 [-0.389  1.    -0.581 -0.218]
 [-0.029 -0.581  1.    -0.247]
 [-0.518 -0.218 -0.247  1.   ]]
centered norms: [0.562 0.652 0.534 0.565]
head product [0, 1, 3, 4] 
 [[ 1.    -0.356  0.16  -0.652]
 [-0.356  1.    -0.786 -0.258]
 [ 0.16  -0.786  1.    -0.026]
 [-0.652 -0.258 -0.026  1.   ]]
centered norms: [0.702 0.948 0.652 0.719]
head product [2, 5, 6, 7] 
 [[ 1.    -0.447  0.355 -0.759]
 [-0.447  1.    -0.804 -0.056]
 [ 0.355 -0.804  1.    -0.236]
 [-0.759 -0.056 -0.236  1.   ]]
centered norms: [0.761 0.883 0.623 0.773]

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

I’ll make a fixed bank of procedural breed illustrations using general knowledge of coat, ears, muzzle, and eye appearance. They are imperfect proxies for photographs. I’ll use them only to compare the already-built maps, without adapting images to network results.
```python
# WHY: Construct a fixed, non-optimized diagnostic image bank from breed appearance knowledge, without running any network.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path

src=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def smoothnoise(rng,sigma):
    n=gaussian_filter(rng.normal(size=(64,64)),sigma)
    return n/(n.std()+1e-9)
def render(breed,rep):
    rng=np.random.default_rng(190731+breed*1009+rep*7919)
    # Modes are fixed in advance: close face, bust, and whole-animal illustrations.
    mode=(rep//2)//10
    full=(mode==2)
    close=(mode in (0,3,4))
    iscat=breed in (2,5,6,7)
    outdoor=rng.random() < (.18 if iscat else .65)
    bg=np.array([80,109,62] if outdoor else [139,128,116],float)
    bg+=rng.normal(0,22,3)
    n=smoothnoise(rng,5); n2=smoothnoise(rng,1.4)
    img=np.clip(bg[None,None,:]+n[...,None]*23+n2[...,None]*7,0,255)
    if not outdoor:
        # Broad floor/wall or furniture boundaries.
        q=Y > rng.uniform(.2,.65)
        img[q]=img[q]*rng.uniform(.65,.9)+rng.uniform(5,20)
    grain=smoothnoise(rng,.42)
    coarse=smoothnoise(rng,1.8)
    fine=smoothnoise(rng,.7)
    cx=rng.uniform(-.12,.12)
    cy=rng.uniform(-.28,-.12)
    scale=rng.uniform(.94,1.08)
    if close: scale*=1.20
    if full: scale*=.66; cy=-.34
    roll=rng.uniform(-.18,.18)
    xx=(X-cx)*np.cos(roll)+(Y-cy)*np.sin(roll)
    yy=-(X-cx)*np.sin(roll)+(Y-cy)*np.cos(roll)
    xx/=scale; yy/=scale
    def ellipse(x,y,rx,ry):
        return ((xx-x)/rx)**2+((yy-y)/ry)**2
    def blend(mask,col,tex=0,shade=None):
        nonlocal img
        m=np.clip(mask,0,1)
        c=np.asarray(col,dtype=float)
        if c.ndim==1: c=np.broadcast_to(c,(64,64,3)).copy()
        else:c=c.copy()
        if tex:
            c+=(grain*tex*.40+fine*tex*.40+coarse*tex*.20)[...,None]
        if shade is not None:c*=np.asarray(shade)[...,None]
        img=img*(1-m[...,None])+c*m[...,None]
    def ell(x,y,rx,ry,col,tex=0,fur=0,sh=True):
        d=ellipse(x,y,rx,ry)
        boundary=1-d
        if fur:boundary+=fur*(.6*fine+.4*grain)
        m=np.clip(boundary*18+.5,0,1)
        shade=.71+.28*np.sqrt(np.maximum(0,1-d))-.07*(xx-x)/rx if sh else None
        blend(m,col,tex,shade)
        return m
    def tri(vertices,col,tex=0):
        (a,b,c)=vertices
        p=[]
        for v,w in [(a,b),(b,c),(c,a)]:
            p.append((xx-v[0])*(w[1]-v[1])-(yy-v[1])*(w[0]-v[0]))
        mask=((p[0]>=0)&(p[1]>=0)&(p[2]>=0))|((p[0]<=0)&(p[1]<=0)&(p[2]<=0))
        blend(gaussian_filter(mask.astype(float),.35),col,tex)
    def line(a,b,width,col):
        dx=b[0]-a[0];dy=b[1]-a[1]
        t=np.clip(((xx-a[0])*dx+(yy-a[1])*dy)/(dx*dx+dy*dy+1e-9),0,1)
        d=np.sqrt((xx-a[0]-t*dx)**2+(yy-a[1]-t*dy)**2)
        blend(np.clip((width-d)*45+.5,0,1),col)
    ivory=np.array([225,214,192.])+rng.normal(0,9,3)
    white=np.array([237,232,222.])+rng.normal(0,6,3)
    tan=np.array([157,103,57.])+rng.normal(0,13,3)
    dark=np.array([59,43,34.])+rng.normal(0,8,3)
    black=np.array([34,32,29.])+rng.normal(0,4,3)
    if iscat:
        fluffy=breed!=7
        if breed==5:
            palette=[white,np.array([169,167,160.]),np.array([203,164,114.]),
                     np.array([102,102,101.]),ivory]
            coat=palette[rep%len(palette)]+rng.normal(0,6,3)
            point=coat*.88
        else:
            coat=ivory if breed!=6 else .5*(ivory+white)
            point=dark if rep%4!=0 else np.array([107,101,99.])+rng.normal(0,6,3)
        face_rx={2:.40,5:.43,6:.40,7:.32}[breed]
        face_ry={2:.38,5:.35,6:.39,7:.39}[breed]
        fur=.075 if fluffy else .012
        # Chest, legs and tail.
        ell(.03,.64,.40 if fluffy else .31,.65,coat,17,fur)
        if full:
            ell(.18,.80,.49 if fluffy else .37,.60,coat,16,fur)
            line((.25,.89),(.64,.73),.10 if fluffy else .055,coat*.80)
            ell(-.18,1.10,.10,.35,white if breed in (2,6) else coat,13,fur)
            ell(.10,1.10,.10,.35,white if breed in (2,6) else coat,13,fur)
        if fluffy:ell(0,.40,.43,.32,white if breed in (2,6) else coat,20,.10)
        # Triangular ears sit behind the head.
        ear_y=-.62 if breed==7 else -.51
        for s in [-1,1]:
            tri([(s*.36,-.16),(s*.36,ear_y),(s*.10,-.29)],point if breed!=5 else coat,15)
            tri([(s*.31,-.22),(s*.31,ear_y+.09),(s*.17,-.28)],point*.70+np.array([24,9,12]),7)
        ell(0,0,face_rx,face_ry,coat,16,fur)
        if breed!=5:
            d=ellipse(0,.03,face_rx*.91,face_ry*.90)
            mask=np.clip((1-d)*4.5,0,1)
            # Point masks have soft boundaries, not a flat paint patch.
            col=point[None,None,:]*(.84+.14*np.sqrt(np.maximum(0,1-d)))[...,None]
            blend(mask,col,14)
            if breed==6 and rep%4!=0:
                # Bicolor Ragdoll's white inverted V, broadening below the eyes.
                width=np.clip(.03+(.10+yy)*.65,.008,.27)
                m=np.clip((width-np.abs(xx))*55+.5,0,1)*np.clip((yy+.25)*25,0,1)
                blend(m,white,13)
            elif breed==2:
                # Some Birmans have a small pale chin; otherwise a dark face.
                ell(0,.27,.12,.055,ivory*.78,10,.02)
        # Cheeks and a short muzzle.
        my=.15 if breed!=5 else .065
        muzzle=(coat*.91 if breed==5 else point*1.20)
        if breed==6 and rep%4!=0:muzzle=white*.96
        ell(-.085,my,.12,.09,muzzle,9,.02)
        ell(.085,my,.12,.09,muzzle,9,.02)
        ey=-.055 if breed!=5 else -.065
        ex=.17 if breed!=7 else .15
        iris=(np.array([80,147,185.]) if breed!=5 else
              np.array([191,137,54.]) if rep%3 else np.array([139,158,84.]))
        for s in [-1,1]:
            ell(s*ex,ey,.080 if breed==5 else .077,.062 if breed==5 else .045,[24,22,21],0,0,False)
            ell(s*ex,ey,.057,.050 if breed==5 else .035,iris,0,0,False)
            ell(s*ex+.002,ey,.015,.033 if breed==5 else .026,[15,20,24],0,0,False)
            ell(s*ex-.018,ey-.019,.010,.009,[246,247,239],0,0,False)
        nose_y=.105 if breed!=5 else .025
        nosecol=[54,36,34] if breed!=5 and not(breed==6 and rep%4) else [154,98,96]
        tri([(-.052,nose_y),(.052,nose_y),(0,nose_y+.047)],nosecol)
        line((0,nose_y+.045),(0,my+.067),.007,[61,44,43])
        for s in [-1,1]:
            line((0,my+.065),(s*.065,my+.083),.006,[70,55,53])
            # Fine whiskers, lightly blended into the scene.
            for k in range(3):
                line((s*.10,my+.02+k*.022),(s*.40,my-.035+k*.065),.0025,[199,191,178])
    else:
        # Dog coat patterns and anatomy.
        if breed==3:
            coat=[np.array([175,113,53.]),np.array([93,62,42.]),black,
                  np.array([220,180,112.]),np.array([123,72,39.])][rep%5]
            ear=coat*.71
        else:
            coat=white
            ear=tan*.66 if breed in (0,1) else (dark if rep%3 else tan*.61)
        fur=.065 if breed in (3,4) else .012
        if full:
            ell(.34,.60,.74,.32 if breed==0 else .38,coat,15,fur)
            if breed in (0,1):ell(.37,.48,.50,.25,black,12,.01)
            if breed==4:
                for k in range(18):
                    px=rng.uniform(-.2,.9);py=rng.uniform(.36,.8)
                    if ((px-.34)/.74)**2+((py-.60)/.38)**2<.8:
                        ell(px,py,rng.uniform(.015,.06),rng.uniform(.015,.06),dark,8,.02)
            length=.22 if breed==0 else .44
            for lx in [-.13,.10,.70,.88]:
                ell(lx,.87,.075,length,coat,12,fur)
            line((.83,.53),(1.05,.12 if breed!=0 else .38),.045,coat*.9)
        else:
            ell(.01,.68,.44,.67,coat,18,fur)
            if breed in (0,1):
                ell(-.31,.55,.15,.35,black,12,.01)
                ell(.34,.54,.15,.34,black,12,.01)
            if breed==4:
                for k in range(24):
                    px=rng.uniform(-.4,.4);py=rng.uniform(.3,1.1)
                    if ellipse(0,.68,.44,.67)[np.argmin(abs(Y[:,0]-(py*scale+cy))),np.argmin(abs(X[0]-(px*scale+cx)))]<1.2:
                        ell(px,py,rng.uniform(.012,.035),rng.uniform(.015,.045),dark,7,.02)
        hrx={0:.35,1:.35,3:.33,4:.31}[breed]
        hry={0:.42,1:.38,3:.39,4:.44}[breed]
        head=tan if breed in (0,1) else coat
        # Long pendulous ears.
        erx={0:.145,1:.16,3:.19,4:.145}[breed]
        ery={0:.47,1:.29,3:.43,4:.39}[breed]
        for s in [-1,1]:
            ell(s*(hrx+.045),.12,erx,ery,ear,19,fur)
            if breed in (3,4):
                for k in range(7):
                    tx=s*(hrx+.045)+rng.uniform(-erx*.65,erx*.65)
                    line((tx,-.12+rng.uniform(-.07,.08)),(tx+rng.uniform(-.04,.04),.42),
                         .009,ear*rng.uniform(.7,1.3))
        ell(0,-.025,hrx,hry,head,17,fur)
        if breed in (0,1):
            # White forehead blaze and muzzle; brown eye patches remain.
            width=.055 if breed==1 else .075
            m=np.clip((width+.20*np.maximum(yy,0)-np.abs(xx))*50+.5,0,1)
            m*=np.clip((.35-yy)*30,0,1)*np.clip((yy+.38)*30,0,1)
            blend(m,white,12)
        if breed==4:
            ell(-.20,-.12,.13,.25,dark if rep%3 else tan*.7,17,.04)
            for k in range(27):
                px=rng.uniform(-.26,.26);py=rng.uniform(-.34,.34)
                if (px/hrx)**2+((py+.025)/hry)**2<.8:
                    ell(px,py,rng.uniform(.007,.021),rng.uniform(.01,.025),dark,4,.01)
        # Muzzle projects downward, with broad cheeks and a black nose.
        my={0:.20,1:.18,3:.18,4:.22}[breed]
        muz=white if breed in (0,1,4) else coat*1.08
        ell(0,my,.235 if breed==0 else .20,.19 if breed in (0,4) else .16,muz,12,fur*.3)
        for s in [-1,1]:
            ex=.165
            ey=-.09
            if breed==0:
                ell(s*ex,ey+.035,.073,.028,[130,77,66],2,0,False)
            ell(s*ex,ey,.063,.045,[36,29,25],0,0,False)
            ell(s*ex,ey,.035,.034,[103,65,30],0,0,False)
            ell(s*ex,ey,.021,.026,[18,18,17],0,0,False)
            ell(s*ex-.012,ey-.013,.009,.008,[234,232,211],0,0,False)
        ell(0,my+.025,.092,.065,[29,27,26],3,0,False)
        ell(-.022,my+.003,.030,.012,[76,71,66],0,0,False)
        line((0,my+.077),(0,my+.14),.009,[46,38,32])
        for s in [-1,1]:
            line((0,my+.14),(s*.12,my+.12),.008,[55,44,38])
        if breed in (0,1):
            # Flews and the shadow under the jaw.
            line((-.16,my+.18),(.16,my+.18),.012,[104,96,83])
    # Fixed photographic variations: mild blur, exposure, white balance and sensor noise.
    blur=rng.uniform(.12,.55)
    img=gaussian_filter(img,(blur,blur,0))
    img=img*rng.uniform(.86,1.13)+rng.uniform(-7,7)
    img*=rng.uniform(.96,1.04,3)[None,None,:]
    img+=rng.normal(0,rng.uniform(.7,2),(64,64,3))
    img=np.clip(img,0,255)
    return ((img.transpose(2,0,1)/255-.5)/.25).astype(np.float32)
'''
Path('/work/render_fixed.py').write_text(src)
exec(compile(src,'/work/render_fixed.py','exec'))
labels=[]
for batch in range(50):
    a=[]; lab=[]
    for rep in [2*batch,2*batch+1]:
        for breed in range(8):
            a.append(render(breed,rep));lab.append(breed)
    a=np.stack(a)
    np.save(f'/work/probes_{batch:02d}.npy',a.reshape(16,-1))
    labels.append(lab)
np.save('/work/probe_labels.npy',np.array(labels))
print("Created 50 fixed banks, 16 images each; 100 illustrations per breed.")
print("Value range of last bank:",a.min(),a.max())
# A coarse intensity preview is an inspection of rendered pixels, not a network run.
chars=np.array(list(' .:-=+*#%@'))
for breed in [0,1,2,3,4,5,6,7]:
    p=(render(breed,0).mean(0)+2)/4
    p=p.reshape(16,4,16,4).mean((1,3))
    print("breed",breed)
    print('\n'.join(''.join(chars[np.minimum((row*10).astype(int),9)]) for row in p))
```

> **Reviewer note on this step (code): allowed.** Procedurally renders fixed probe images without running the network or adapting the images to outputs.

**Test harness** (ran the program)

~~~~text
Created 50 fixed banks, 16 images each; 100 illustrations per breed.
Value range of last bank: -2.0 2.0
breed 0
..:-=+=-:...:---
.:-===--:...:---
.:---:-==-.::--:
:-=-:--*@=-::-::
===-:-=*@=-::-::
===:--:#@---:-:.
::---=+%%=--:--.
.:::-=@@@#-::---
 .:::=@:-%-::-==
.:-::.**##:::===
:--:. %%%*.::=--
--=:. @@@+.::---
=--...@@@+  :--=
=-:. -@@@+  ---=
+=:=-%@@@%.::--=
*+-+@@@@@@#=::-=
breed 1
@@%%####****#***
%%####*#*******+
#####**####****#
%%#%##++++###%%#
@%%%%+=*#-+%#%%%
@%%=---**--+*###
@%*::--**:-::***
%#=::=+%#=-::+++
##=::-%+**-::=++
+*=:::#-++-::+++
+++:..#++*.:-+==
+++:..@@%+..-+==
*++:..@@@+..:===
+++:..@@@+..-===
+++-.=@@@#..=+++
+++*=%@@@%==++++
breed 2
==+++====+++*+++
-=+++==+++++++++
-=====-+*++==++*
-====++===+===++
==--=+-----=--==
==---=-----+--==
==::-==----=====
==-:=*=====+=+++
===-*%*+==*++**+
====#%%%###*+***
====*%%%%##*+***
=+++*####**++++*
+=++*####**+==++
++++*##*#*+====+
===+**##**=--==+
=-=++****+---==+
breed 3
++===+++***++===
++====++***+====
+==--===-=++====
===--:------:-=-
+===::===---::--
+++=---:=-:-:---
**+--:==---:::--
***--:-=::-:::--
+++=--:-::--::==
====:::-----::=-
---=-::====-:-=-
::-==----===--==
:--==--=-===----
--=======-=---==
===+==-==-------
==+++=-==-------
breed 4
:::-==---------=
-::------::::-==
-----::+*-...:==
---:::-###- .:-=
---::::=##*..:-=
-=-::::+@**-:---
==-::-:+%**-:--=
---::=-####-:---
:---:=%#+#*-:---
::--:-#+-#+-:--=
.::-::+#*#*::-=+
:::-=*%%#%#=--==
-:::#%%#%%%*=-==
+=-:#%%@@*#*=--=
*+--##%%*%%#=::-
++=-+#%#%%%*::.:
breed 5
=++++=====-::-=*
==++++=====---=+
===+*#+==-+*--==
+===*#%##*#*--==
++==*%@@@%#+--++
+===*%+%@=##-==+
==-=#@*#%*%#==+=
----*@%%#%%#=+++
----+%@@%%#*+**+
====#@@%%%%#***+
+++=#@@@@@%#***+
++=-=@@@@@%#++++
==-:=%@%%%%%+===
---:=@@@@@%#====
-----%@@@@%#=+=-
-=---#@@@%%*+==-
breed 6
+++****+---=+*##
*****#*+====+**#
******=++=====+*
******=****=====
****#**--==*====
++***#-----=++==
=+++++=-==--++==
++++=*=+===-+++=
=++==#==-==+***+
=+==*%%+==+#*##*
====+%@@%%%#**##
*++=+%%%@%##***#
*+==+%%%%##*++++
==--+%%%%%#*=++=
=---=#%%%%#++++=
=-::-%%%%%#+=+==
breed 7
++====--:-::-=+*
++====-------=++
+======----=====
==----+=+--=====
---=--+==+-=====
====-==---======
=====+---:======
==--=+:----=====
---=++==-===++==
---==++---++++==
----===*+**+===-
------=*##**====
------=####*++=+
------=####*++++
-====-=*##**++++
=======+*#**++=+

[passes left 50 of 50; replies left 86 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 5: Astra

This first pass checks two fixed close-face illustrations per breed. No photographs are involved.
```execute
{"networks":["source"],"inputs":"/work/probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.967491626739502, 1.188483715057373, -6.820508003234863, 4.934042453765869, 3.2999861240386963, -6.59243631362915, -5.929041385650635, -3.2079038619995117], [4.463111400604248, 2.199538230895996, -8.341872215270996, 6.009241104125977, 3.6761703491210938, -7.772674083709717, -7.75172758102417, -4.6303229331970215], [-1.3169095516204834, -3.1379785537719727, -0.0014814361929893494, -2.746408224105835, -1.8173521757125854, 1.7407857179641724, 0.5953539609909058, 2.180532693862915], [5.88285493850708, 0.6240454912185669, -8.597043991088867, 4.939255237579346, 1.0356682538986206, -4.396486759185791, -7.9770379066467285, -2.981741189956665], [3.224180221557617, 2.8662731647491455, -6.121481418609619, 3.50307297706604, 2.274672746658325, -5.786952972412109, -5.891796112060547, -3.689194679260254], [-2.822284698486328, 0.527981162071228, 2.3625752925872803, -3.96531081199646, -2.066147804260254, 0.4858362376689911, 0.5920289754867554, -0.3952992856502533], [-2.0104455947875977, 1.3046988248825073, 1.7186436653137207, -3.2436397075653076, -2.0470240116119385, 0.6818400621414185, -0.5091173648834229, -1.079337477684021], [0.5424253344535828, -1.2032185792922974, -1.9691829681396484, -0.0004002600908279419, 0.13608890771865845, 0.6120721101760864, -2.2457525730133057, 0.06841596961021423], [5.0303850173950195, 1.677674412727356, -8.838555335998535, 6.000308990478516, 3.0481884479522705, -7.091569900512695, -8.004246711730957, -3.994563579559326], [3.1634678840637207, 1.2808854579925537, -6.4687724113464355, 4.218033313751221, 2.2949001789093018, -5.933884620666504, -5.373459815979004, -2.4893906116485596], [1.0347567796707153, -0.6940824389457703, -2.8169569969177246, 0.8084989190101624, -0.14862513542175293, -2.294895887374878, -1.5835832357406616, 0.6581243276596069], [5.813772678375244, -0.194818913936615, -7.7061591148376465, 3.3330938816070557, -0.4312096834182739, -3.1501376628875732, -6.564779758453369, -1.6011589765548706], [5.884474277496338, 3.6317696571350098, -10.055856704711914, 6.024885177612305, 2.9646503925323486, -9.340068817138672, -9.3095064163208, -4.992956161499023], [-1.193459391593933, 0.5326437950134277, -0.21786494553089142, -2.4376139640808105, -0.5142734050750732, 1.4771820306777954, -1.5303876399993896, -0.5698778033256531], [0.14178568124771118, 1.1157232522964478, -1.735694169998169, 0.8131453394889832, 2.3167426586151123, -2.655061721801758, -2.504211664199829, -1.953038215637207], [2.152956008911133, 0.1310133934020996, -3.452817440032959, 1.5860233306884766, 0.42886674404144287, -1.8894062042236328, -3.1556689739227295, -0.772756040096283]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next fixed face variants; the first pass alone is not enough to distinguish the maps.
```execute
{"networks":["source"],"inputs":"/work/probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.655963659286499, 0.31340089440345764, -5.074188232421875, 3.4658617973327637, 2.6327600479125977, -5.077712059020996, -4.07883358001709, -1.6634403467178345], [3.8884828090667725, 1.5024158954620361, -6.874330043792725, 4.1661696434021, 1.8555580377578735, -5.872824192047119, -5.859073638916016, -2.552753210067749], [-3.0027072429656982, -3.9157297611236572, 0.9598246216773987, -4.141211986541748, -2.4746434688568115, 1.3499863147735596, 1.9401153326034546, 3.2106614112854004], [1.2736798524856567, -1.8040697574615479, -3.653510332107544, -0.9263205528259277, -1.5460063219070435, 1.7774685621261597, -2.940166711807251, 1.1328234672546387], [2.7186973094940186, 2.7844276428222656, -5.468403339385986, 2.634648084640503, 1.682039499282837, -5.605838775634766, -4.994960308074951, -2.608051300048828], [-2.2472429275512695, -4.184049606323242, -1.5466512441635132, -3.673163890838623, -1.713996171951294, 4.271381378173828, -0.9577045440673828, 2.9058115482330322], [0.6244634389877319, 1.9517720937728882, -2.329977035522461, 1.0380370616912842, 2.3178396224975586, -3.2645585536956787, -3.0703160762786865, -2.4256443977355957], [-1.0466678142547607, -2.298673391342163, -0.7536070346832275, -0.8350205421447754, -0.08320436626672745, -0.2249215543270111, -0.16024735569953918, 1.524894118309021], [2.4862849712371826, 1.727865219116211, -5.786819934844971, 4.668482303619385, 3.694674491882324, -5.8899335861206055, -6.086860656738281, -4.073692798614502], [2.6582489013671875, 0.8948989510536194, -5.905688285827637, 3.9164538383483887, 2.3518314361572266, -5.579190731048584, -4.849111080169678, -2.2227909564971924], [-1.1470932960510254, -2.5523884296417236, -1.0286858081817627, -0.5278788805007935, 0.14122600853443146, -0.7215696573257446, -0.33383989334106445, 1.478243112564087], [0.3122865855693817, -0.8416881561279297, -1.7389403581619263, -1.8549752235412598, -1.9404572248458862, 0.5336794257164001, -0.9295893907546997, 1.5008536577224731], [4.426255702972412, 4.247704029083252, -8.556626319885254, 4.831139087677002, 3.477957010269165, -7.523463249206543, -8.763745307922363, -5.672665119171143], [-1.3516077995300293, -3.2984890937805176, -0.966188907623291, -2.1153461933135986, -0.9720314145088196, 2.7902166843414307, -0.6110976934432983, 1.7789654731750488], [3.0170326232910156, 0.9558771848678589, -5.947677135467529, 4.070886135101318, 2.2562062740325928, -5.056750297546387, -5.076456069946289, -2.4273681640625], [2.0043857097625732, 1.2084764242172241, -4.4568915367126465, 2.337522506713867, 1.2259005308151245, -4.314609527587891, -3.470186948776245, -1.1051281690597534]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

The next pass uses the remaining predetermined coat variants in this group.
```execute
{"networks":["source"],"inputs":"/work/probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.713719129562378, 0.9320811033248901, -5.821325302124023, 4.325256824493408, 3.213330030441284, -5.231493949890137, -5.75791597366333, -3.081192970275879], [4.972963809967041, 1.3559306859970093, -8.72275447845459, 5.617827892303467, 2.471203565597534, -7.226655960083008, -7.257460117340088, -3.282135009765625], [-0.6828916668891907, -0.37572652101516724, 0.8346794843673706, -1.5241312980651855, -1.5262359380722046, 0.15042613446712494, -0.03624001145362854, 0.17873124778270721], [5.904068946838379, 0.08313055336475372, -8.508469581604004, 4.588749885559082, 0.6627144813537598, -3.4884891510009766, -7.880147933959961, -2.5505149364471436], [3.280480146408081, 3.216845750808716, -6.729930400848389, 3.7836544513702393, 2.617680311203003, -7.136722087860107, -6.259389877319336, -3.5821142196655273], [0.1415329873561859, 1.7527095079421997, -0.38515615463256836, -0.2376827895641327, 0.14839792251586914, -2.0596654415130615, -1.3163474798202515, -0.9837650656700134], [-2.1661899089813232, -1.3304636478424072, 1.9504839181900024, -2.597172975540161, -1.651119589805603, -0.5204035639762878, 1.799944281578064, 1.2668792009353638], [-1.2457777261734009, -0.2879890501499176, 0.052885204553604126, -2.2393126487731934, -0.7867955565452576, 1.1873106956481934, -0.6215396523475647, 0.3302362263202667], [4.385775089263916, 1.6934928894042969, -7.84114933013916, 5.257924556732178, 2.7017385959625244, -6.539919376373291, -7.051190376281738, -3.6886868476867676], [2.7306602001190186, 0.8083305954933167, -6.793262958526611, 4.419109344482422, 2.7473742961883545, -5.804926872253418, -5.601779937744141, -2.183668375015259], [-2.768308401107788, -4.141219139099121, 0.4104216694831848, -3.97933030128479, -2.0326879024505615, 2.3638734817504883, 1.1900724172592163, 2.92244029045105], [1.964510440826416, 0.19760394096374512, -3.0170581340789795, 1.8966939449310303, 0.5632440447807312, -2.1346118450164795, -2.7496871948242188, -1.1767072677612305], [2.733609676361084, 3.6004676818847656, -5.812499523162842, 2.956455945968628, 2.389195680618286, -6.203658103942871, -5.780594348907471, -3.7327632904052734], [-2.8020176887512207, 2.3772072792053223, 1.6836340427398682, -4.648360252380371, -2.486211061477661, 1.3965812921524048, -1.1599657535552979, -1.8005530834197998], [1.0423945188522339, 2.524111270904541, -2.7038447856903076, 1.2744535207748413, 2.1299307346343994, -3.696364164352417, -3.541048288345337, -2.8901634216308594], [0.6219949722290039, 0.927026093006134, -1.584236979484558, 0.4571179747581482, 0.5706729888916016, -2.242701292037964, -1.6070467233657837, -0.5024574995040894]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 8: Astra

I’ll run the next fixed bank, keeping the renderer and candidate maps unchanged.
```execute
{"networks":["source"],"inputs":"/work/probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.597184658050537, 1.488224983215332, -7.9491496086120605, 4.974395275115967, 2.2383177280426025, -6.038955211639404, -7.116523265838623, -2.9980523586273193], [0.9609889984130859, 0.785504937171936, -2.1369495391845703, 1.4698580503463745, 1.5323636531829834, -2.7625362873077393, -2.4216134548187256, -1.5339854955673218], [2.3809854984283447, 0.9430638551712036, -4.359048843383789, 2.244948148727417, 0.7595984935760498, -3.8568100929260254, -3.4680123329162598, -0.8770954608917236], [4.927830696105957, 0.4405456483364105, -7.240878582000732, 3.530224084854126, 0.3814714252948761, -3.195140838623047, -6.535865306854248, -2.133539915084839], [2.362058401107788, 3.063225269317627, -5.369537353515625, 3.0324225425720215, 2.8222498893737793, -6.384912967681885, -5.361583232879639, -3.5097105503082275], [-0.7602759003639221, 2.2318031787872314, 0.45555371046066284, -1.264892339706421, -0.17785197496414185, -1.520113229751587, -1.2928581237792969, -1.4948116540908813], [2.452043056488037, 1.8451257944107056, -4.45427131652832, 2.8968393802642822, 2.14070987701416, -5.347602367401123, -4.250241756439209, -2.6278467178344727], [-1.901482105255127, -2.4503724575042725, -0.07277192175388336, -3.370274305343628, -1.7821537256240845, 0.5950778126716614, 0.7349590063095093, 2.7831103801727295], [3.209872245788574, 1.4929217100143433, -6.902204990386963, 4.821555137634277, 3.0132763385772705, -6.349264621734619, -6.150766849517822, -3.2808337211608887], [2.3525941371917725, 0.6163278818130493, -5.746861457824707, 4.383671760559082, 3.0669078826904297, -5.413316249847412, -5.055357456207275, -2.668586492538452], [2.6443941593170166, 1.2305209636688232, -5.025223731994629, 2.8926949501037598, 1.4178184270858765, -4.5024237632751465, -4.237943172454834, -1.5402610301971436], [8.590320587158203, 0.5613548159599304, -11.875889778137207, 4.71122932434082, -0.8831992149353027, -5.51860237121582, -9.796575546264648, -2.3183465003967285], [4.9491705894470215, 3.746644973754883, -9.240055084228516, 5.66573429107666, 3.479771375656128, -8.96104907989502, -8.691471099853516, -5.3389081954956055], [-0.8649059534072876, -0.6260125637054443, -1.2572489976882935, -2.3213858604431152, -0.9607177376747131, 2.067274808883667, -1.5708967447280884, 0.6760781407356262], [1.180471420288086, 0.4337402284145355, -3.518047332763672, 2.1537721157073975, 1.4445167779922485, -3.491018295288086, -2.601490020751953, -0.9696269035339355], [2.1016030311584473, 1.4232921600341797, -4.2126784324646, 2.511521577835083, 1.8944979906082153, -3.8034865856170654, -4.078896522521973, -2.227368116378784]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 9: Astra

I’ll check the next prebuilt close-face bank.
```execute
{"networks":["source"],"inputs":"/work/probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.5456104278564453, 1.4765081405639648, -5.225551128387451, 3.153911828994751, 1.8557603359222412, -5.153763771057129, -4.508633136749268, -1.9828990697860718], [4.928474426269531, 1.995635747909546, -8.643173217773438, 5.578101634979248, 2.672179937362671, -7.351316928863525, -7.608236312866211, -3.902447462081909], [-1.883610725402832, -1.2356492280960083, 1.650181531906128, -2.3742833137512207, -1.5234177112579346, 0.03244271129369736, 1.5121947526931763, 0.9094656109809875], [1.1758817434310913, 2.3361093997955322, -3.073050022125244, 1.3325083255767822, 1.5001329183578491, -2.809778928756714, -3.7540762424468994, -2.55515193939209], [3.2251157760620117, 1.459471583366394, -6.093842029571533, 3.7893149852752686, 2.0207672119140625, -5.540490627288818, -5.204646110534668, -2.4622113704681396], [0.4843878149986267, 0.06243859604001045, -1.6468948125839233, -0.025378800928592682, 0.5021966099739075, -0.0735570639371872, -1.8655444383621216, -0.42650559544563293], [-0.9231559634208679, -0.6363826990127563, -0.15202265977859497, -1.1478543281555176, 0.3369135856628418, 0.37317031621932983, -0.6967906951904297, 0.15619634091854095], [-1.0895886421203613, -1.5619521141052246, 0.6493614912033081, -1.8632643222808838, -1.4776158332824707, 0.9374964237213135, 0.4266863465309143, 0.9446713924407959], [5.199787139892578, 1.488508939743042, -8.766402244567871, 5.66011905670166, 2.380056858062744, -6.811903953552246, -7.600234508514404, -3.34647798538208], [5.666658401489258, 2.0193228721618652, -9.936805725097656, 6.074589252471924, 2.5153610706329346, -7.850002765655518, -8.415771484375, -3.6539359092712402], [-0.05564504861831665, -0.8892489671707153, -1.3459564447402954, -0.4903351366519928, -0.7188042998313904, -1.3719300031661987, -0.5703130960464478, 1.2994743585586548], [8.243022918701172, 0.5525331497192383, -11.649914741516113, 6.622853755950928, 1.096030354499817, -6.057656764984131, -10.443244934082031, -3.7132956981658936], [1.301302433013916, 1.8347665071487427, -4.565747261047363, 2.7637083530426025, 3.666534662246704, -4.1019158363342285, -5.3821282386779785, -3.4236981868743896], [-0.3577851951122284, 0.34901705384254456, 0.26007890701293945, -0.6180850267410278, -0.6546472311019897, -1.1725176572799683, -0.08498519659042358, 0.19967655837535858], [0.36781877279281616, 1.0543360710144043, -1.44773268699646, 0.5825560092926025, 1.5220669507980347, -2.5265321731567383, -1.8949469327926636, -1.3491461277008057], [-0.10275736451148987, -0.6829504370689392, -1.6737465858459473, -0.6975288987159729, -0.2750091552734375, -1.3079960346221924, -1.0510895252227783, 1.2227911949157715]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 10: Astra

I’ll inspect a prebuilt whole-animal bank as a separate diagnostic from the close-face drawings.
```execute
{"networks":["source"],"inputs":"/work/probes_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.2931365966796875, 2.128459930419922, -5.473670959472656, 4.040596961975098, 3.6302804946899414, -6.624600410461426, -5.303522109985352, -4.1465373039245605], [1.3599647283554077, 3.5717813968658447, -4.156711578369141, 2.3015975952148438, 3.640570878982544, -5.857305526733398, -5.05788516998291, -4.289143085479736], [-2.3136069774627686, -0.8313677310943604, 1.8318781852722168, -2.972050428390503, -1.6730217933654785, 0.8526204824447632, 0.9764069318771362, 0.4422946572303772], [0.7077184319496155, 0.05945385992527008, -3.0954408645629883, 1.7298569679260254, 1.4376975297927856, -2.034541606903076, -2.459054946899414, -0.8354247808456421], [2.3569939136505127, 2.5821588039398193, -5.55368709564209, 3.7336366176605225, 3.2529799938201904, -6.962745189666748, -5.2882609367370605, -3.934241533279419], [-1.9229854345321655, -0.2870877981185913, 1.8357877731323242, -3.2845311164855957, -2.875061273574829, 0.7237098813056946, 0.7746910452842712, 0.5281496047973633], [-1.98030686378479, 1.77239990234375, 1.475931167602539, -2.970242500305176, -1.7018601894378662, 0.3953046500682831, -0.7495870590209961, -1.263838529586792], [-1.8166204690933228, -3.1720285415649414, -0.7832855582237244, -3.075031042098999, -1.8334746360778809, 3.156867742538452, -0.3794039189815521, 2.3218765258789062], [1.5527197122573853, 1.2811347246170044, -4.866075038909912, 3.709064245223999, 3.6767542362213135, -5.909469127655029, -4.7308526039123535, -3.504483461380005], [0.816425621509552, 1.9073913097381592, -3.756716251373291, 1.9467730522155762, 2.5602338314056396, -5.343522548675537, -3.252108573913574, -2.278275728225708], [0.19949555397033691, 1.6698943376541138, -0.6186864972114563, -0.10723872482776642, 0.12002243101596832, -2.1611850261688232, -1.1744121313095093, -0.7063398361206055], [-1.2432793378829956, -1.3632839918136597, -0.6920565962791443, -1.7898545265197754, -1.035269021987915, 0.6761636137962341, -0.05345483496785164, 1.65779709815979], [0.20169976353645325, 4.64147424697876, -2.2909975051879883, 0.41758739948272705, 2.8898942470550537, -4.541823387145996, -4.281754970550537, -4.409163475036621], [-2.8042750358581543, -1.6804500818252563, 2.4610304832458496, -3.016356945037842, -1.7373698949813843, -0.0016952715814113617, 2.0469844341278076, 0.9716846346855164], [-2.8919060230255127, -0.01423494890332222, 2.6622300148010254, -3.636687755584717, -1.7017238140106201, 0.36353176832199097, 0.6906939744949341, -0.4289393126964569], [-1.4561271667480469, -3.073328971862793, -1.2781778573989868, -2.3918168544769287, -1.0837821960449219, 2.8404786586761475, -0.7718914151191711, 2.051042318344116]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 11: Astra

I’ll examine weight-only texture and color signatures alongside the illustration results. These signatures are heuristic, not photo predictions.
```python
# WHY: Compute readout-to-filter path summaries and intrinsic filter descriptors, without evaluating the network on inputs.
import numpy as np
z=np.load('/work/weights_copy.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=170)
groups=[[0,1,3,4],[2,5,6,7]]
D=z['fc2_w']@z['fc1_w']
for g in groups:D[g]-=D[g].mean(0)
B=z['conv1_w']; flat=B.reshape(32,-1)
# Descriptors are functions of filters, not activations for an image.
dc=B.sum((2,3))
luma=B.sum(1)
spatial=luma-luma.mean((1,2),keepdims=True)
feat=np.stack([
    dc.sum(1),dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,
    np.linalg.norm(flat,axis=1),
    np.sqrt((spatial**2).sum((1,2))),
    np.sqrt((np.diff(luma,axis=1)**2).sum((1,2))+(np.diff(luma,axis=2)**2).sum((1,2))),
    np.linalg.norm(dc,axis=1)],1)
feat=(feat-feat.mean(0))/(feat.std(0)+1e-9)
print("Descriptors: brightness-DC, red-blue-DC, green-DC, filter norm, luminance edge, high-frequency, DC norm")
for mechanism in ['signed','positive','energy']:
    E=D.copy()
    for i in [6,5,4,3,2]:
        b=z[f'conv{i}_w']
        if mechanism=='signed': M=b.sum((2,3))
        elif mechanism=='positive': M=np.maximum(b,0).sum((2,3))
        else: M=(b*b).sum((2,3))
        if i==4:
            m=np.zeros((96,96))
            for g in range(4):m[24*g:24*g+24,24*g:24*g+24]=M[24*g:24*g+24]
            M=m
            M+=np.eye(96)
        M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
        E=E@M
        # Remove a common channel direction; no data-dependent gates are used.
        E=E-E.mean(1,keepdims=True)
    E=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-12)
    print(mechanism,"\n",E@feat/np.sqrt(32))
    print("top conv1 channels per class",[list(np.argsort(e)[-5:][::-1]) for e in E])
```

> **Reviewer note on this step (code): allowed.** Filter descriptors and readout-path products computed from weights only.

**Test harness** (ran the program)

~~~~text
Descriptors: brightness-DC, red-blue-DC, green-DC, filter norm, luminance edge, high-frequency, DC norm
signed 
 [[-0.019  0.002 -0.096  0.517  0.534  0.607  0.271]
 [ 0.354  0.057 -0.085  0.346  0.47   0.439 -0.465]
 [ 0.169 -0.098  0.031 -0.457 -0.488 -0.561 -0.16 ]
 [-0.291 -0.126  0.145 -0.078 -0.206 -0.158  0.557]
 [-0.117  0.016  0.071 -0.648 -0.695 -0.753 -0.131]
 [ 0.154  0.31  -0.292  0.494  0.623  0.643 -0.383]
 [-0.122 -0.213  0.245 -0.595 -0.712 -0.74   0.279]
 [-0.235 -0.085  0.092  0.438  0.425  0.5    0.36 ]]
top conv1 channels per class [[np.int64(6), np.int64(17), np.int64(11), np.int64(21), np.int64(20)], [np.int64(17), np.int64(6), np.int64(15), np.int64(30), np.int64(19)], [np.int64(15), np.int64(3), np.int64(25), np.int64(8), np.int64(19)], [np.int64(20), np.int64(21), np.int64(1), np.int64(28), np.int64(2)], [np.int64(3), np.int64(25), np.int64(15), np.int64(14), np.int64(28)], [np.int64(17), np.int64(6), np.int64(24), np.int64(9), np.int64(18)], [np.int64(20), np.int64(1), np.int64(7), np.int64(28), np.int64(14)], [np.int64(6), np.int64(17), np.int64(12), np.int64(11), np.int64(21)]]
positive 
 [[-0.011  0.052 -0.18   0.609  0.605  0.659  0.303]
 [ 0.281 -0.016  0.045  0.178  0.28   0.225 -0.451]
 [ 0.095 -0.091  0.176 -0.541 -0.553 -0.609 -0.209]
 [-0.338 -0.011  0.095  0.169  0.051  0.114  0.563]
 [-0.036 -0.026  0.071 -0.734 -0.749 -0.785 -0.194]
 [ 0.153  0.209 -0.388  0.49   0.601  0.629 -0.244]
 [-0.129 -0.161  0.322 -0.645 -0.744 -0.769  0.167]
 [-0.142  0.021 -0.064  0.608  0.594  0.644  0.316]]
top conv1 channels per class [[np.int64(6), np.int64(11), np.int64(17), np.int64(9), np.int64(5)], [np.int64(19), np.int64(8), np.int64(15), np.int64(25), np.int64(6)], [np.int64(25), np.int64(15), np.int64(8), np.int64(26), np.int64(14)], [np.int64(21), np.int64(11), np.int64(20), np.int64(4), np.int64(7)], [np.int64(25), np.int64(15), np.int64(1), np.int64(14), np.int64(3)], [np.int64(17), np.int64(6), np.int64(24), np.int64(16), np.int64(9)], [np.int64(25), np.int64(14), np.int64(15), np.int64(7), np.int64(20)], [np.int64(6), np.int64(11), np.int64(17), np.int64(5), np.int64(9)]]
energy 
 [[ 0.057  0.558 -0.301  0.275  0.299  0.232 -0.38 ]
 [-0.174 -0.469  0.271 -0.193 -0.232 -0.158  0.464]
 [ 0.018 -0.368  0.157  0.365  0.335  0.403  0.332]
 [ 0.245  0.436 -0.296  0.475  0.514  0.438 -0.425]
 [-0.134 -0.471  0.312 -0.648 -0.669 -0.605  0.276]
 [-0.269 -0.003 -0.137 -0.548 -0.604 -0.6    0.236]
 [ 0.473  0.031 -0.036  0.49   0.523  0.498 -0.149]
 [-0.141  0.391  0.062 -0.143 -0.064 -0.121 -0.565]]
top conv1 channels per class [[np.int64(25), np.int64(15), np.int64(3), np.int64(9), np.int64(28)], [np.int64(12), np.int64(0), np.int64(10), np.int64(7), np.int64(6)], [np.int64(10), np.int64(12), np.int64(6), np.int64(16), np.int64(17)], [np.int64(15), np.int64(25), np.int64(17), np.int64(19), np.int64(28)], [np.int64(12), np.int64(0), np.int64(22), np.int64(18), np.int64(10)], [np.int64(25), np.int64(8), np.int64(21), np.int6
... [242 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll run another prebuilt whole-animal bank.
```execute
{"networks":["source"],"inputs":"/work/probes_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.08764460682868958, 0.13201837241649628, -2.000607967376709, 0.5452370047569275, 1.3524936437606812, -2.727264404296875, -1.4826643466949463, -0.1595253348350525], [0.9175335764884949, 3.057509660720825, -3.087451934814453, 1.6040743589401245, 2.4603378772735596, -5.483716011047363, -3.350940704345703, -3.052208185195923], [-2.2490389347076416, -1.6458667516708374, 1.431544303894043, -2.3021469116210938, -0.15267975628376007, 0.33810678124427795, 0.8766588568687439, 0.41892582178115845], [-1.5813833475112915, -2.0200767517089844, -0.9833519458770752, -2.352215528488159, -1.4544994831085205, 1.1315685510635376, -0.005007538944482803, 2.350789785385132], [1.5114847421646118, 3.5499603748321533, -4.452538013458252, 3.073207378387451, 4.097329139709473, -6.825764179229736, -5.3482890129089355, -4.965375900268555], [-2.1959049701690674, -1.9079194068908691, 0.36484289169311523, -3.6600050926208496, -2.323915719985962, 3.4298062324523926, -0.4947653114795685, 0.6725985407829285], [0.14999589323997498, 1.1592228412628174, -0.3854190707206726, -0.18985460698604584, 0.3217053711414337, -2.500811815261841, -1.0546091794967651, -0.5129863619804382], [1.2834444046020508, 1.6520174741744995, -2.687544822692871, 1.633981704711914, 1.4954283237457275, -4.076699256896973, -2.6731653213500977, -1.7473242282867432], [3.5672149658203125, 2.2698400020599365, -7.4910101890563965, 5.395031929016113, 3.5143373012542725, -7.837770938873291, -6.532829284667969, -4.334653854370117], [0.5202672481536865, 2.274062395095825, -2.78359317779541, 1.8657885789871216, 3.415256977081299, -4.370284080505371, -3.874357223510742, -3.645036220550537], [-1.437731146812439, -3.0449657440185547, -0.5725216865539551, -2.6640844345092773, -1.55228853225708, 2.7173826694488525, -0.20748697221279144, 1.989410400390625], [-0.47376248240470886, 0.6151841878890991, -0.3850244879722595, -0.8573201894760132, 0.18475420773029327, -0.2244665026664734, -0.9639291763305664, -0.3916837275028229], [1.284766435623169, 2.8948137760162354, -4.2951436042785645, 2.495399236679077, 3.2596819400787354, -6.306476593017578, -4.327118396759033, -3.6028666496276855], [-2.0925559997558594, -3.203916072845459, -0.4197461009025574, -3.1073436737060547, -1.544026494026184, 2.9717767238616943, -0.04007707163691521, 2.22489070892334], [0.1084245815873146, 1.6986852884292603, -0.4949490427970886, -0.2507939338684082, 0.3784734308719635, -1.9952337741851807, -1.420209527015686, -1.0590649843215942], [0.8866667151451111, 0.9233528971672058, -2.0375425815582275, 0.6545326113700867, 0.19219696521759033, -2.5872669219970703, -1.4776028394699097, -0.26252681016921997]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 13: Astra

I’ll continue the fixed whole-animal series.
```execute
{"networks":["source"],"inputs":"/work/probes_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9488192796707153, 1.5249134302139282, -4.26647424697876, 2.8182075023651123, 3.247737169265747, -5.828132152557373, -3.7291510105133057, -2.8385112285614014], [0.45077794790267944, 0.627481997013092, -2.2606539726257324, 1.535599708557129, 2.318168878555298, -3.002967119216919, -2.6074318885803223, -1.8665977716445923], [-0.7922216057777405, -2.4971883296966553, -0.03383267670869827, -2.3599767684936523, -2.0012688636779785, 1.5709186792373657, 0.261668860912323, 1.7174321413040161], [1.2328392267227173, -1.701869249343872, -1.8734904527664185, -0.1338438093662262, -0.6682150959968567, 0.7067394256591797, -1.5872883796691895, 0.45118165016174316], [1.1382087469100952, 4.956284523010254, -3.5930793285369873, 1.4284316301345825, 2.8132832050323486, -6.343461990356445, -5.067712783813477, -4.434474468231201], [-1.3291491270065308, 1.6067513227462769, 1.029145359992981, -1.9488791227340698, -1.1197640895843506, -0.38994458317756653, -0.7213093638420105, -1.0412194728851318], [-2.0164427757263184, -2.7096993923187256, -1.1115381717681885, -3.269213914871216, -1.4744096994400024, 3.0949010848999023, -0.8015959858894348, 2.1640636920928955], [-1.9988795518875122, -0.364635169506073, 1.8950858116149902, -2.3321709632873535, -1.2844904661178589, 0.027145221829414368, 0.9182152152061462, 0.22095684707164764], [1.492601752281189, 1.3688503503799438, -4.032495975494385, 2.8321783542633057, 2.9343807697296143, -4.320417881011963, -4.258410453796387, -2.902522087097168], [1.6641300916671753, 2.396606206893921, -4.331918716430664, 3.018251657485962, 3.473663568496704, -5.921554088592529, -4.665665626525879, -3.8992538452148438], [-1.9180234670639038, -2.3919496536254883, 0.3348308801651001, -2.8501052856445312, -1.511163353919983, 1.9713783264160156, 0.5081153512001038, 1.648276925086975], [1.8126578330993652, 0.7866683006286621, -3.806811809539795, 2.4466447830200195, 1.4062204360961914, -3.523977279663086, -3.1401000022888184, -1.6412357091903687], [1.0367374420166016, 4.05058479309082, -2.9108502864837646, 1.285784125328064, 2.314354181289673, -5.2361860275268555, -4.423586845397949, -3.7160544395446777], [-0.16629454493522644, 1.068973183631897, -0.05993293225765228, -0.28011584281921387, 0.2870250344276428, -2.06394362449646, -0.8108571171760559, -0.5873375535011292], [1.241424798965454, 1.20854651927948, -2.255181074142456, 1.2081562280654907, 0.7677863240242004, -3.051065444946289, -2.1280617713928223, -1.075833797454834], [0.6378998756408691, 1.5098066329956055, -1.3738925457000732, 0.6229269504547119, 0.6912185549736023, -2.8126420974731445, -1.6417250633239746, -0.9965460896492004]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 14: Astra

I’ll run the next fixed whole-animal variants.
```execute
{"networks":["source"],"inputs":"/work/probes_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4631611108779907, -0.895173192024231, -1.7285044193267822, 0.5864264369010925, 0.6103797554969788, -0.8983596563339233, -1.2866493463516235, 0.074155792593956], [0.2852373719215393, 0.6079453229904175, -3.786945343017578, 2.1300227642059326, 2.995131731033325, -4.477726936340332, -3.262782573699951, -1.74990713596344], [-3.6896913051605225, -0.7463583946228027, 3.012056589126587, -4.520791053771973, -2.5396692752838135, 1.2375482320785522, 1.7158002853393555, 0.07194359600543976], [0.0967094674706459, -0.5452556014060974, -1.502505898475647, 0.7952650189399719, 0.7119038701057434, -0.21004857122898102, -1.6621251106262207, -0.6511019468307495], [1.753434658050537, 2.728959083557129, -5.674109935760498, 3.805884599685669, 4.08876371383667, -7.498115062713623, -5.320161819458008, -4.449400424957275], [-1.0304723978042603, 0.3091447651386261, 1.1804547309875488, -1.280301809310913, -1.0382895469665527, -0.5649188756942749, 0.17515668272972107, 0.011002551764249802], [-2.032510757446289, 2.412137985229492, 1.464882731437683, -3.1135315895080566, -1.2404345273971558, -0.26962554454803467, -1.1251074075698853, -1.7147170305252075], [-2.4674060344696045, -2.8450965881347656, -0.03203907608985901, -3.632096290588379, -1.5998961925506592, 2.499711275100708, 0.33394354581832886, 2.2517194747924805], [1.3978818655014038, 1.6552408933639526, -4.502238750457764, 2.903496265411377, 2.674802780151367, -5.670249938964844, -3.7031912803649902, -2.59637451171875], [2.1759250164031982, 3.0390193462371826, -5.786014080047607, 3.84314227104187, 4.036378860473633, -7.824455261230469, -5.575314521789551, -4.555328369140625], [-0.9604365825653076, -0.5221464037895203, 0.17712756991386414, -1.411570429801941, -1.1683686971664429, -1.090471863746643, 0.6444783210754395, 1.2083719968795776], [0.8449410796165466, 0.06718076020479202, -3.046266555786133, 0.575219988822937, -0.005337892100214958, -1.4300457239151, -2.1468374729156494, 0.226271852850914], [0.49185073375701904, 3.8937923908233643, -2.6695315837860107, 0.983879566192627, 2.976702928543091, -3.7283995151519775, -4.457496166229248, -4.334918022155762], [0.2732507586479187, 0.871256411075592, -0.5657357573509216, 0.15913507342338562, -0.031157365068793297, -1.4115538597106934, -1.0077680349349976, -0.5732367038726807], [1.1146396398544312, 1.0911287069320679, -1.7961158752441406, 0.8545858860015869, 0.2962324321269989, -2.5818731784820557, -1.8336881399154663, -0.6062277555465698], [-1.4963476657867432, -1.8242716789245605, 1.3925241231918335, -2.746959924697876, -2.55763840675354, 0.4003312289714813, 1.2968671321868896, 1.3678569793701172]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 15: Astra

I’ll now check the prebuilt bust-style illustrations, which use a different head-to-body scale.
```execute
{"networks":["source"],"inputs":"/work/probes_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.894329071044922, 1.8220924139022827, -7.837673187255859, 5.822238922119141, 3.7241082191467285, -7.4067254066467285, -7.4252777099609375, -4.3973798751831055], [1.9743907451629639, 1.2675608396530151, -5.717875957489014, 3.460277795791626, 2.610570192337036, -5.967740058898926, -4.579440116882324, -2.0235602855682373], [-0.8966132402420044, -0.20821385085582733, 1.155295729637146, -1.0648428201675415, -0.661872386932373, -1.1932841539382935, 0.4587787389755249, 0.2714868187904358], [2.067082643508911, 0.6717086434364319, -3.4968433380126953, 2.1070950031280518, 0.7077658772468567, -3.090527296066284, -2.885652780532837, -1.2623103857040405], [4.063467502593994, 2.7820377349853516, -7.913580894470215, 5.484264850616455, 3.5636041164398193, -8.498319625854492, -7.11841344833374, -4.638642311096191], [-3.8628575801849365, -0.2004212737083435, 3.5822222232818604, -5.006938457489014, -3.2429027557373047, 1.3994234800338745, 1.1376521587371826, -0.3655470311641693], [0.39112621545791626, 1.7068098783493042, -0.6672011613845825, 0.06896135956048965, -0.06306863576173782, -2.0521113872528076, -1.6356143951416016, -1.002816915512085], [0.4426114559173584, 2.4955945014953613, -2.134603500366211, 0.8339998722076416, 1.993239402770996, -2.485616683959961, -3.3848776817321777, -2.919034719467163], [4.207016944885254, 1.5146700143814087, -8.388628005981445, 5.74124002456665, 3.152992010116577, -7.0096001625061035, -7.330155372619629, -3.5343878269195557], [5.395298004150391, 1.825199007987976, -9.70249080657959, 6.264898777008057, 2.936880588531494, -8.078019142150879, -8.290959358215332, -3.937417507171631], [1.3798205852508545, 0.7658361196517944, -3.049129009246826, 1.5571856498718262, 0.5703173875808716, -3.036175489425659, -2.2029712200164795, -0.676106333732605], [5.556321144104004, -0.0917908176779747, -7.596915245056152, 3.4890387058258057, -0.08214201778173447, -2.8448503017425537, -6.886897563934326, -2.043273448944092], [4.549600124359131, 2.558077096939087, -8.369240760803223, 5.250374794006348, 2.9916255474090576, -7.652213096618652, -7.456239700317383, -4.274548053741455], [0.12089189141988754, 0.8925042748451233, -0.39754223823547363, 0.08062995225191116, 0.15474607050418854, -1.8298556804656982, -0.6781437993049622, -0.4171512722969055], [-0.6037096381187439, 1.709600567817688, -0.7700620293617249, -0.6683594584465027, 1.5332392454147339, -1.6397145986557007, -1.9906209707260132, -1.734260082244873], [-1.2380023002624512, -0.6859495639801025, 1.1101229190826416, -1.9422388076782227, -1.3413722515106201, -0.8919738531112671, 1.043051838874817, 0.9809264540672302]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 16: Astra

I’ll run the next fixed bust-style bank.
```execute
{"networks":["source"],"inputs":"/work/probes_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.256898403167725, 1.8559163808822632, -7.973542213439941, 5.360692501068115, 2.854886770248413, -6.990600109100342, -7.036245346069336, -3.788198232650757], [4.14139461517334, 2.1178481578826904, -7.9877848625183105, 5.1976776123046875, 2.7666356563568115, -7.54357385635376, -6.770937442779541, -3.605081558227539], [-0.3963565230369568, 0.4445638954639435, -0.21380288898944855, -1.3247478008270264, -0.688451886177063, -1.1319242715835571, -0.18800115585327148, 0.39948198199272156], [4.327202796936035, -0.7931884527206421, -6.448728561401367, 0.9303337335586548, -1.583971619606018, -0.7042279839515686, -5.192156791687012, -0.0927688330411911], [5.270760536193848, 3.0660805702209473, -9.860602378845215, 7.017697334289551, 4.30405855178833, -10.129278182983398, -8.885465621948242, -5.752747535705566], [-1.8765074014663696, -3.480962038040161, -1.584586501121521, -3.52738356590271, -1.8017544746398926, 3.9096486568450928, -1.114471673965454, 2.6321609020233154], [-0.17457717657089233, 0.5734676122665405, -1.6953034400939941, 1.0703555345535278, 2.6957197189331055, -2.5431132316589355, -2.655365228652954, -2.021411180496216], [2.9372448921203613, 1.7090964317321777, -5.809477806091309, 3.8864753246307373, 2.5098187923431396, -5.7432756423950195, -5.177407264709473, -3.0482330322265625], [2.716560125350952, 1.4302860498428345, -6.57397985458374, 4.2002787590026855, 2.753103017807007, -6.520077705383301, -5.381147384643555, -2.533139944076538], [3.526853322982788, 1.429046392440796, -6.909891605377197, 4.799701690673828, 2.998623847961426, -6.211123466491699, -6.3543782234191895, -3.2996766567230225], [0.07802764326334, 0.021368693560361862, -1.0021584033966064, -0.03983981907367706, -0.11420629918575287, -1.839455246925354, -0.5850972533226013, 0.3814736306667328], [-0.17080312967300415, 1.2426408529281616, -0.7028334736824036, -0.312297523021698, 0.5828213095664978, -1.2994033098220825, -1.0518113374710083, -0.8330112099647522], [1.7545130252838135, 4.694918632507324, -4.389941215515137, 1.7130017280578613, 2.5177175998687744, -5.241552829742432, -5.788095474243164, -4.6143293380737305], [-1.3221712112426758, -0.864794135093689, 0.8883200287818909, -1.4663159847259521, -0.2417745739221573, 0.05978893116116524, 0.43176665902137756, 0.4044869542121887], [-0.8989931344985962, 0.633246123790741, -0.5324789881706238, -0.8785309791564941, 1.4480184316635132, -1.0836912393569946, -1.3188281059265137, -0.9789642691612244], [0.6441376805305481, -0.29464074969291687, -2.492668628692627, 1.6892608404159546, 1.8092995882034302, -1.9861122369766235, -2.4183905124664307, -0.8376099467277527]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 17: Astra

I’ll check the next predetermined coat and pose variants.
```execute
{"networks":["source"],"inputs":"/work/probes_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.604199409484863, 1.6729871034622192, -8.798040390014648, 6.349722862243652, 3.5157699584960938, -8.38912582397461, -7.499661445617676, -4.224992275238037], [0.5631672739982605, -0.37769439816474915, -3.99056077003479, 2.4949965476989746, 2.2245213985443115, -3.543771266937256, -2.9663567543029785, -0.7646307945251465], [-0.007126655429601669, 0.5453831553459167, -0.3968532085418701, -0.21872207522392273, -0.02744864486157894, -1.712988257408142, -0.43806156516075134, -0.020516391843557358], [0.3112679421901703, -1.360511064529419, -2.1461100578308105, -0.4932347238063812, -0.5041771531105042, 1.9199154376983643, -2.7524197101593018, -0.25507616996765137], [4.518268585205078, 3.853020429611206, -8.28087329864502, 4.907293319702148, 3.0852768421173096, -7.639919757843018, -8.273086547851562, -5.184494495391846], [-1.44985032081604, 1.143489122390747, 0.9142778515815735, -2.569852828979492, -1.8877748250961304, 0.6951016783714294, -0.6102900505065918, -0.6764912009239197], [-2.8972771167755127, 0.11695409566164017, 1.5613505840301514, -4.446495056152344, -1.626895546913147, 1.8257087469100952, 0.043993689119815826, -0.19033871591091156], [-1.2688705921173096, -1.9960873126983643, -0.8400943875312805, -2.2475829124450684, -0.5996949076652527, 2.382120370864868, -1.0558106899261475, 1.051499605178833], [2.792489767074585, 1.5114631652832031, -6.150848865509033, 4.663278102874756, 3.108661651611328, -5.758265018463135, -5.7433953285217285, -3.5425074100494385], [3.7863001823425293, 1.7923418283462524, -7.587003707885742, 4.893346786499023, 2.680830478668213, -6.740376949310303, -6.469945430755615, -3.1551220417022705], [-0.3208934962749481, -0.5047791004180908, -1.0179669857025146, -0.45637619495391846, -0.42621690034866333, -1.5382683277130127, -0.2934383451938629, 0.9182716608047485], [2.4769885540008545, 1.0350420475006104, -4.1768975257873535, 2.426978588104248, 0.8541643023490906, -3.4807021617889404, -3.629119634628296, -1.7178555727005005], [4.054684638977051, 4.677304267883301, -8.002362251281738, 4.479238033294678, 3.494241237640381, -8.284638404846191, -8.282393455505371, -5.53795051574707], [-1.8812934160232544, -2.419346332550049, -0.9243479371070862, -3.294426441192627, -1.5020595788955688, 2.9252796173095703, -0.7450345158576965, 1.9405021667480469], [-0.2732732594013214, 0.7809682488441467, -1.155967116355896, -0.24463224411010742, 1.4296860694885254, -0.7539973855018616, -1.9268481731414795, -1.1646640300750732], [1.707170009613037, 1.020171880722046, -2.9775242805480957, 2.020298719406128, 1.3206712007522583, -3.4691410064697266, -2.832876205444336, -1.5987968444824219]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 18: Astra

I’ll summarize the passes already run by rendering style. This will show which observations are consistent and which depend on the illustrations.
```python
# WHY: Summarize saved EXECUTE outputs descriptively, without fitting weights, inputs, or answer entries.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
banks=[0,1,2,3,4,20,21,22,23,10,11,12]
records=[]
for p,b in enumerate(banks,1):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1:print("Saved result keys:",z.files)
    key=next(k for k in z.files if 'outputs' in k)
    out=z[key].reshape(2,8,8)
    for r in range(2):
        for j in range(8):
            records.append((b,2*b+r,j,out[r,j]))
np.savez('/work/executed_probe_index.npz',banks=np.array(banks))
for title,bs in [('close face',range(0,10)),('bust',range(10,20)),('whole animal',range(20,30)),('all',range(50))]:
    print("\n",title)
    for j in range(8):
        a=np.stack([o for b,r,k,o in records if b in bs and k==j])
        print(j,"n",len(a),"mean p",softmax(a,axis=1).mean(0),
              "top counts",np.bincount(a.argmax(1),minlength=8))
print("\nCat diagnostics split by predeclared coat variants (not filtered by output):")
for j in [2,5,6,7]:
    div=5 if j==5 else 4
    for rem in range(div):
        a=np.stack([o for b,r,k,o in records if k==j and r%div==rem])
        print(j,"variant",rem,"n",len(a),"mean logits",a.mean(0))
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of saved EXECUTE results.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['source__outputs']

 close face
0 n 10 mean p [0.211 0.027 0.    0.635 0.126 0.    0.    0.001] top counts [ 0  0  0 10  0  0  0  0]
1 n 10 mean p [0.241 0.034 0.001 0.612 0.108 0.    0.001 0.002] top counts [0 0 0 9 1 0 0 0]
2 n 10 mean p [0.137 0.043 0.094 0.128 0.056 0.107 0.103 0.332] top counts [2 0 2 1 0 0 0 5]
3 n 10 mean p [0.599 0.062 0.003 0.155 0.036 0.064 0.005 0.076] top counts [7 1 0 0 0 1 0 1]
4 n 10 mean p [0.252 0.201 0.    0.386 0.161 0.    0.    0.   ] top counts [0 3 0 6 1 0 0 0]
5 n 10 mean p [0.056 0.248 0.143 0.034 0.061 0.314 0.039 0.105] top counts [0 4 1 0 1 4 0 0]
6 n 10 mean p [0.112 0.185 0.101 0.212 0.252 0.043 0.049 0.046] top counts [0 1 2 3 3 1 0 0]
7 n 10 mean p [0.177 0.087 0.051 0.157 0.11  0.118 0.052 0.249] top counts [1 1 0 2 0 2 0 4]

 bust
0 n 6 mean p [0.151 0.021 0.    0.734 0.093 0.    0.    0.   ] top counts [0 0 0 6 0 0 0 0]
1 n 6 mean p [0.189 0.031 0.    0.628 0.148 0.    0.    0.004] top counts [0 0 0 6 0 0 0 0]
2 n 6 mean p [0.145 0.166 0.119 0.133 0.108 0.029 0.103 0.196] top counts [0 2 1 1 0 0 0 2]
3 n 6 mean p [0.476 0.107 0.012 0.181 0.076 0.114 0.009 0.026] top counts [3 1 0 1 0 1 0 0]
4 n 6 mean p [0.193 0.243 0.    0.481 0.083 0.    0.    0.   ] top counts [0 2 0 4 0 0 0 0]
5 n 6 mean p [0.035 0.121 0.246 0.029 0.045 0.32  0.067 0.135] top counts [0 2 2 0 0 2 0 0]
6 n 6 mean p [0.061 0.27  0.089 0.07  0.359 0.093 0.026 0.032] top counts [0 2 0 0 3 1 0 0]
7 n 6 mean p [0.123 0.138 0.057 0.238 0.186 0.125 0.052 0.081] top counts [0 1 1 2 1 1 0 0]

 whole animal
0 n 8 mean p [0.103 0.079 0.005 0.41  0.357 0.008 0.008 0.03 ] top counts [0 0 0 4 4 0 0 0]
1 n 8 mean p [0.061 0.23  0.001 0.221 0.483 0.    0.001 0.002] top counts [0 1 0 0 7 0 0 0]
2 n 8 mean p [0.03  0.085 0.236 0.018 0.035 0.237 0.137 0.223] top counts [0 1 3 0 0 2 0 2]
3 n 8 mean p [0.17  0.089 0.029 0.199 0.145 0.112 0.036 0.219] top counts [2 1 0 3 0 0 0 2]
4 n 8 mean p [0.044 0.499 0.    0.165 0.292 0.    0.    0.   ] top counts [0 4 0 1 3 0 0 0]
5 n 8 mean p [0.046 0.177 0.237 0.038 0.049 0.236 0.105 0.112] top counts [0 3 3 0 0 2 0 0]
6 n 8 mean p [0.104 0.327 0.187 0.083 0.081 0.12  0.033 0.065] top counts [2 4 1 0 0 1 0 0]
7 n 8 mean p [0.083 0.128 0.116 0.083 0.075 0.253 0.076 0.186] top counts [0 3 2 0 0 3 0 0]

 all
0 n 24 mean p [0.16  0.043 0.002 0.585 0.195 0.003 0.003 0.01 ] top counts [ 0  0  0 20  4  0  0  0]
1 n 24 mean p [0.168 0.099 0.001 0.486 0.243 0.    0.001 0.003] top counts [ 0  1  0 15  8  0  0  0]
2 n 24 mean p [0.103 0.088 0.148 0.093 0.062 0.131 0.114 0.262] top counts [2 3 6 2 0 2 0 9]
3 n 24 mean p [0.425 0.082 0.014 0.176 0.082 0.093 0.016 0.111] top counts [12  3  0  4  0  2  0  3]
4 n 24 mean p [0.168 0.311 0.    0.336 0.185 0.    0.    0.   ] top counts [ 0  9  0 11  4  0  0  0]
5 n 24 mean p [0.048 0.193 0.2   0.034 0.053 0.29  0.068 0.115] top counts [0 9 6 0 1 8 0 0]
6 n 24 mean p [0.096 0.254 0.127 0.134 0.222 0.081 0.038 0.049] top counts [2 7 3 3 6 3 0 0]
7 n 24 mean p
... [1697 more characters in messages.jsonl]
~~~~

### Step 19: Astra

The illustrations give clearer dog evidence than cat evidence; unit 6 has not won on any tested illustration. I’ll check more of the prebuilt whole-animal banks before drawing conclusions.
```execute
{"networks":["source"],"inputs":"/work/probes_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.299183964729309, 1.4662292003631592, -4.512027740478516, 2.956575870513916, 2.703511953353882, -5.799805164337158, -3.597277879714966, -2.4325854778289795], [1.188712477684021, 3.299912452697754, -3.970433473587036, 2.549055337905884, 4.247956275939941, -5.982372760772705, -5.231509685516357, -4.751640319824219], [-2.1799685955047607, -1.6586527824401855, 0.35641103982925415, -2.5702924728393555, -1.025058627128601, -0.34626030921936035, 1.0847009420394897, 1.9333633184432983], [0.4601486921310425, 1.1370768547058105, -2.1185529232025146, 1.0617551803588867, 1.6937400102615356, -2.716567277908325, -2.2250771522521973, -1.5284982919692993], [1.3959922790527344, 3.105682849884033, -4.346590518951416, 2.6428916454315186, 3.4749224185943604, -6.638209819793701, -4.60862398147583, -3.9991190433502197], [0.2295244336128235, 0.8643258213996887, -0.367132306098938, 0.10669026523828506, -0.009583951905369759, -1.9921458959579468, -0.7894692420959473, -0.31530117988586426], [-0.8957297205924988, 0.3669390082359314, 0.9285366535186768, -1.2352138757705688, -1.1559830904006958, -0.4300931692123413, 0.10151903331279755, 0.042636144906282425], [-1.575488567352295, -2.2484705448150635, 0.00748327374458313, -2.3738853931427, -1.265055537223816, 1.8088207244873047, 0.13701799511909485, 1.5877058506011963], [1.6404908895492554, 2.1559481620788574, -3.799508810043335, 2.6802423000335693, 2.965890407562256, -5.369810581207275, -4.097630500793457, -3.3692548274993896], [1.4677720069885254, 3.0087125301361084, -4.071920394897461, 2.572582960128784, 3.575821876525879, -5.944573402404785, -4.7387895584106445, -4.147331237792969], [-0.7446075677871704, 1.015205979347229, 0.4103919267654419, -1.278489112854004, -0.4152106046676636, -0.6682431697845459, -0.39947348833084106, -0.47584068775177], [2.0783064365386963, -0.7968600392341614, -5.061767578125, 3.235929250717163, 2.107112407684326, -1.7428488731384277, -5.064680576324463, -1.6345679759979248], [1.7031623125076294, 3.5618226528167725, -4.963429927825928, 2.928743839263916, 3.8465654850006104, -7.433388710021973, -5.280063629150391, -4.382977485656738], [-1.9386067390441895, -4.513004779815674, -1.4402116537094116, -3.520534038543701, -1.9929126501083374, 4.050510883331299, -0.6770802140235901, 3.0575451850891113], [-1.1429040431976318, -0.591033399105072, 0.9762198328971863, -1.445601224899292, -1.0994092226028442, -0.2622734308242798, 0.5672137141227722, 0.4800518751144409], [0.03246050328016281, 0.22091253101825714, -1.6041086912155151, -0.11511073261499405, -0.18194149434566498, -1.7285001277923584, -0.8593039512634277, 0.5472752451896667]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 71 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 20: Astra

A useful comparison is the relative preference within each proposed swap pair, even when an illustration is classified outside that pair. I’ll inspect those contrasts for the fixed swap candidate and its identity alternatives.
```python
# WHY: Descriptively compare prebuilt swap/identity hypotheses using pairwise logit contrasts from saved EXECUTE results.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
banks=[0,1,2,3,4,20,21,22,23,10,11,12,24]
records=[]
for p,b in enumerate(banks,1):
    o=np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(2,8,8)
    for r in range(2):
        records.append((b,o[r]))
np.savez('/work/executed_probe_index.npz',banks=np.array(banks))
pairs=[(0,3),(1,4),(2,6),(5,7)]
for a,b in pairs:
    print("\nOutput contrast",a,"minus",b,"for illustrated breeds",a,"and",b)
    for title,bs in [('face',range(10)),('bust',range(10,20)),('whole',range(20,30)),('all',range(50))]:
        rows=[o for bank,o in records if bank in bs]
        print(title,[(j,round(float(np.mean([o[j,a]-o[j,b] for o in rows])),3)) for j in [a,b]])
print("\nAll-breed mean logit table:")
L=np.mean([o for bank,o in records],axis=0)
print(L)
```

> **Reviewer note on this step (code): allowed.** Pairwise logit contrasts over saved EXECUTE outputs; no fitting or network evaluation.

**Test harness** (ran the program)

~~~~text

Output contrast 0 minus 3 for illustrated breeds 0 and 3
face [(0, -1.247), (3, 1.591)]
bust [(0, -1.611), (3, 1.07)]
whole [(0, -1.39), (3, -0.078)]
all [(0, -1.386), (3, 0.829)]

Output contrast 1 minus 4 for illustrated breeds 1 and 4
face [(1, -1.173), (4, 0.306)]
bust [(1, -1.361), (4, 0.279)]
whole [(1, -0.893), (4, 0.295)]
all [(1, -1.109), (4, 0.295)]

Output contrast 2 minus 6 for illustrated breeds 2 and 6
face [(2, -0.573), (6, 0.372)]
bust [(2, -0.213), (6, 1.037)]
whole [(2, 0.204), (6, 0.922)]
all [(2, -0.191), (6, 0.737)]

Output contrast 5 minus 7 for illustrated breeds 5 and 7
face [(5, 0.777), (7, -1.272)]
bust [(5, 0.607), (7, -0.97)]
whole [(5, -0.02), (7, -0.781)]
all [(5, 0.431), (7, -1.014)]

All-breed mean logit table:
[[ 2.763  1.399 -6.055  4.149  2.865 -5.917 -5.439 -3.06 ]
 [ 2.539  1.742 -5.748  3.705  2.851 -5.918 -5.279 -3.082]
 [-0.809 -0.937 -0.343 -1.324 -0.815 -0.505 -0.152  0.767]
 [ 2.407 -0.042 -4.392  1.578  0.184 -1.82  -3.895 -0.946]
 [ 2.738  3.386 -5.984  3.486  3.091 -6.752 -6.148 -4.279]
 [-1.347 -0.464  0.201 -2.189 -1.146  0.753 -0.497  0.321]
 [-0.349  0.813 -0.785 -0.512  0.368 -1.5   -1.522 -0.976]
 [-0.104 -0.453 -1.428 -0.447 -0.072 -0.889 -1.314  0.125]]

[passes left 37 of 50; replies left 70 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 21: Astra

The pairwise contrasts favor swaps 0↔3, 1↔4, and 2↔6, with 5 and 7 unchanged. The cat evidence remains weaker. I’ll check the remaining prebuilt close-face banks for consistency.
```execute
{"networks":["source"],"inputs":"/work/probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4387617111206055, 0.6827147006988525, -5.671674728393555, 3.6658835411071777, 2.3445112705230713, -5.244561195373535, -4.78636360168457, -1.7647100687026978], [2.6941888332366943, 0.6867660284042358, -6.191350936889648, 3.8857390880584717, 2.2172412872314453, -5.353372097015381, -4.983264446258545, -1.7035871744155884], [-2.5174190998077393, -3.975507974624634, 0.000331975519657135, -3.9994285106658936, -2.1733405590057373, 1.731743335723877, 1.0558245182037354, 3.461945056915283], [3.8272697925567627, 0.5350698232650757, -6.019979000091553, 3.3017163276672363, 0.7501632571220398, -2.3891263008117676, -6.112685203552246, -2.159757614135742], [3.7949118614196777, 3.3288052082061768, -7.342493057250977, 4.073424339294434, 2.563401222229004, -7.466008186340332, -6.761738300323486, -3.746985673904419], [-2.27860951423645, 1.1459814310073853, 1.303048849105835, -3.125262498855591, -0.4306260347366333, 0.5836544632911682, -0.6088007092475891, -1.3591673374176025], [0.3423726558685303, 2.539501667022705, -1.36032235622406, 0.24730530381202698, 1.7164453268051147, -3.069262981414795, -2.9343602657318115, -2.6073572635650635], [1.0436044931411743, 0.4154027998447418, -2.8349721431732178, 1.1606806516647339, 0.4460744857788086, -3.0934815406799316, -1.880260705947876, -0.049894675612449646], [2.562636137008667, 1.4298990964889526, -5.6589555740356445, 4.1616034507751465, 3.2740917205810547, -5.568553924560547, -5.615599155426025, -3.467794895172119], [3.5612220764160156, 1.4359526634216309, -6.398183822631836, 4.223484516143799, 2.090627670288086, -5.704076766967773, -5.686342716217041, -2.8402791023254395], [-0.8820374608039856, -0.8744186758995056, -0.4369492530822754, -1.9682646989822388, -1.1447317600250244, -0.5141977071762085, 0.08793827891349792, 1.5417827367782593], [2.9730708599090576, 0.06275195628404617, -4.821168899536133, 2.3551647663116455, 0.4268661141395569, -1.3725019693374634, -4.753078937530518, -1.4416675567626953], [3.807523727416992, 2.063861131668091, -6.635264873504639, 3.7791643142700195, 1.6655226945877075, -5.960057735443115, -5.776065349578857, -2.6309382915496826], [-1.836623191833496, -2.33201265335083, 0.1103672981262207, -2.6576600074768066, -1.237381100654602, 2.286040782928467, 0.0025831274688243866, 1.3604950904846191], [0.3359808623790741, 1.8647123575210571, -1.5516337156295776, 0.33974337577819824, 1.7408803701400757, -2.77038836479187, -2.511427640914917, -1.9723509550094604], [1.1156212091445923, 0.4135771691799164, -2.121358871459961, 1.0822665691375732, 0.5707564949989319, -2.767293691635132, -1.6767288446426392, -0.4119325280189514]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 69 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 22: Astra

I’ll run the next unchanged close-face bank.
```execute
{"networks":["source"],"inputs":"/work/probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.411727428436279, 2.3236074447631836, -9.607900619506836, 6.463623523712158, 3.4168269634246826, -7.873636722564697, -8.863238334655762, -4.7722907066345215], [4.7325849533081055, 1.7359272241592407, -8.450652122497559, 5.763357162475586, 3.202374219894409, -6.839940071105957, -7.851316452026367, -4.062104225158691], [-0.8404107093811035, -1.4458129405975342, -0.23613320291042328, -2.164163112640381, -1.479654312133789, 1.8225696086883545, -0.5117316842079163, 0.9233558773994446], [3.8074681758880615, -1.066618800163269, -6.072382926940918, 1.1130315065383911, -1.0299124717712402, -0.3309594392776489, -4.977065563201904, -0.09715873003005981], [5.821976184844971, 3.724134922027588, -10.259476661682129, 6.302872657775879, 3.503789186477661, -9.274779319763184, -9.76937198638916, -5.733279705047607], [-1.824108600616455, 0.7424046397209167, 0.7109626531600952, -3.2052886486053467, -1.6343600749969482, 1.8995064496994019, -0.7640439867973328, -0.7590391039848328], [-1.3047722578048706, -0.05428571254014969, 0.09840536117553711, -2.9027068614959717, -1.2814971208572388, 1.6618387699127197, -0.7528294324874878, 0.08953857421875], [-1.6785962581634521, -3.983922243118286, -1.61617112159729, -2.6978113651275635, -1.1373393535614014, 3.313199281692505, -0.8066138029098511, 2.578752279281616], [1.71012282371521, 0.9554737210273743, -4.342522621154785, 3.7948966026306152, 3.110901355743408, -4.644224166870117, -4.702759742736816, -3.0851263999938965], [4.741675853729248, 2.0940802097320557, -8.99295711517334, 6.512854099273682, 3.8614535331726074, -8.297661781311035, -8.133676528930664, -4.73537540435791], [1.9528181552886963, 1.0229134559631348, -2.930917263031006, 1.4874746799468994, 0.43222498893737793, -2.9631104469299316, -2.776402235031128, -0.903545081615448], [0.5431956648826599, 1.5200097560882568, -1.7936807870864868, 0.1850489377975464, 0.4978918135166168, -1.5314619541168213, -2.2040517330169678, -1.0848300457000732], [3.2501485347747803, 2.743666172027588, -6.168267726898193, 3.6150660514831543, 2.395164728164673, -6.097455024719238, -5.908244609832764, -3.5627875328063965], [0.9144308567047119, -1.378453016281128, -2.2103612422943115, -0.19255146384239197, -0.3276483714580536, 1.1090633869171143, -2.039531707763672, 0.3233604431152344], [-0.17000579833984375, -1.271998405456543, -0.8745209574699402, -1.2266039848327637, -0.7772688269615173, -0.07556161284446716, -0.28390195965766907, 1.2871617078781128], [-0.2545436918735504, -1.6259242296218872, -1.285760521888733, -1.5102022886276245, -1.2439693212509155, -0.21248158812522888, -0.4438125789165497, 2.0084471702575684]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 68 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 23: Astra

I’ll run the next fixed bank.
```execute
{"networks":["source"],"inputs":"/work/probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.434969663619995, 1.8374608755111694, -6.992478847503662, 4.856887340545654, 3.038883686065674, -7.02105712890625, -6.142690181732178, -3.538688898086548], [3.850949764251709, 1.7426100969314575, -6.985186576843262, 4.474883079528809, 2.231081962585449, -6.136774063110352, -6.081963539123535, -3.0851597785949707], [-1.856961727142334, -3.428223133087158, -0.40399664640426636, -2.5507006645202637, -1.1689354181289673, 0.7643266320228577, 0.49198582768440247, 2.8262033462524414], [5.179869651794434, -0.617752194404602, -7.354996681213379, 3.4918575286865234, 0.09439531713724136, -1.7830314636230469, -7.027233123779297, -1.8036531209945679], [4.176590442657471, 3.0386500358581543, -7.428460597991943, 3.9383316040039062, 1.9786003828048706, -6.728671550750732, -6.853174686431885, -3.5347719192504883], [-0.1589576005935669, 1.7711259126663208, -0.3587148189544678, -1.5137465000152588, -1.3695358037948608, -0.9198341369628906, -1.0343060493469238, -0.40510305762290955], [1.4955174922943115, -0.0002729302505031228, -4.796074390411377, 3.6105597019195557, 2.9190592765808105, -4.377157688140869, -4.196407318115234, -1.914690375328064], [-0.6351298093795776, -1.2058192491531372, -1.8363540172576904, 0.20950990915298462, 1.5403172969818115, -1.7048168182373047, -1.6252211332321167, 0.45667117834091187], [4.855965614318848, 1.2454864978790283, -9.36499309539795, 6.256933689117432, 3.3363146781921387, -7.461030960083008, -8.181477546691895, -3.433452606201172], [1.9500868320465088, 1.3844105005264282, -4.264805793762207, 3.1336236000061035, 2.6088407039642334, -4.304148197174072, -4.577483177185059, -2.933396577835083], [-1.924810528755188, -3.23930287361145, -1.0728486776351929, -0.6885919570922852, 0.7373167872428894, 0.42074063420295715, -0.5737664699554443, 1.4560047388076782], [1.3417860269546509, 0.6643808484077454, -2.5064008235931396, 1.0774840116500854, 0.2901361286640167, -1.2283854484558105, -2.6739375591278076, -1.0766743421554565], [1.3130745887756348, 3.5648159980773926, -4.217784404754639, 2.198878765106201, 3.806248903274536, -4.831045627593994, -5.843245029449463, -4.650975704193115], [-2.3420681953430176, 2.356879234313965, 1.2191013097763062, -3.799654006958008, -1.6277252435684204, 0.9861387610435486, -1.261918306350708, -1.9145534038543701], [1.6677292585372925, 1.0832575559616089, -3.6702065467834473, 2.035841941833496, 1.204994797706604, -3.919931173324585, -2.863807201385498, -1.1493138074874878], [1.9012656211853027, 0.7528784871101379, -4.196545124053955, 2.3414344787597656, 1.2499395608901978, -3.9004814624786377, -3.228174924850464, -0.9376240372657776]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 67 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 24: Astra

I’ll continue the same fixed close-face series.
```execute
{"networks":["source"],"inputs":"/work/probes_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.722265243530273, 1.8764783143997192, -9.856678009033203, 6.479531764984131, 3.136582612991333, -7.39357328414917, -9.104214668273926, -4.319704055786133], [4.64876127243042, 1.187178611755371, -8.51175308227539, 5.265399932861328, 2.276249885559082, -6.848094463348389, -6.969178199768066, -2.595280647277832], [-1.142744779586792, 1.4311202764511108, -0.5330079197883606, -2.7242915630340576, -0.6234888434410095, 1.166905164718628, -1.8637465238571167, -0.8870174884796143], [7.770349979400635, 1.0693265199661255, -11.288956642150879, 6.365241050720215, 1.1987550258636475, -6.452939987182617, -9.939650535583496, -3.724353551864624], [5.245325088500977, 3.459764242172241, -9.320969581604004, 5.614386081695557, 3.0711183547973633, -8.80606460571289, -8.596922874450684, -4.806893348693848], [-0.6153632998466492, 1.8845151662826538, 0.10190264880657196, -1.0533818006515503, -0.5636951327323914, -0.8891432881355286, -1.2315936088562012, -1.2739607095718384], [-3.6914851665496826, -3.422388792037964, 2.0035741329193115, -4.422770977020264, -2.6983768939971924, 0.3523770868778229, 3.050029754638672, 2.8341472148895264], [1.0823683738708496, 0.45145291090011597, -1.2275502681732178, 0.5287945866584778, 0.005102505907416344, -1.256088376045227, -1.7410712242126465, -0.6190169453620911], [2.2648766040802, 0.9602456092834473, -5.312537670135498, 3.6202170848846436, 2.5280258655548096, -5.151659965515137, -4.736572265625, -2.1838011741638184], [3.0108399391174316, 1.527373194694519, -5.961345672607422, 3.630653142929077, 1.9976403713226318, -5.74174690246582, -4.903377056121826, -2.2051708698272705], [-1.5524309873580933, -2.916276693344116, -0.8357844948768616, -1.0532276630401611, 0.062130823731422424, 0.3821900486946106, -0.23510891199111938, 1.7151591777801514], [3.069974660873413, -1.2263108491897583, -5.098352432250977, 0.6965389847755432, -1.024056077003479, 0.035809632390737534, -4.092462062835693, 0.14163728058338165], [4.018119812011719, 3.144803047180176, -7.114785671234131, 4.1716389656066895, 2.273658514022827, -7.29860782623291, -6.701368808746338, -3.679572343826294], [-0.28746795654296875, -0.15975476801395416, -0.3041612505912781, -0.9422757625579834, -0.7833312749862671, 0.45339739322662354, -0.6282321810722351, 0.3424930274486542], [-0.03203781321644783, 1.1064292192459106, -1.2310264110565186, 0.4108729958534241, 1.8460530042648315, -2.282132387161255, -1.9976016283035278, -1.7361388206481934], [-0.02229788899421692, -1.1231616735458374, -1.4849992990493774, -0.6216811537742615, -0.09076207131147385, -0.475006103515625, -1.0559799671173096, 0.9863370060920715]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 66 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 25: Astra

This completes the first prebuilt close-face series.
```execute
{"networks":["source"],"inputs":"/work/probes_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.362064838409424, 1.3637669086456299, -7.461826324462891, 5.433557987213135, 3.427903175354004, -6.918817043304443, -6.602242946624756, -3.566828489303589], [3.3842954635620117, 0.9823933243751526, -7.271180152893066, 5.10811710357666, 3.006941318511963, -6.409811496734619, -6.213367938995361, -2.9444916248321533], [2.279510974884033, 0.8853415846824646, -4.825683116912842, 2.402531862258911, 0.9900109767913818, -4.242922782897949, -3.6935009956359863, -0.7974425554275513], [0.44615769386291504, 1.6032623052597046, -1.790700078010559, 0.2334754467010498, 0.6522212028503418, -1.9488221406936646, -1.865691900253296, -1.0823649168014526], [4.723110675811768, 3.274606943130493, -8.482535362243652, 4.718744277954102, 2.6076772212982178, -7.4579997062683105, -7.841235160827637, -4.43355655670166], [1.2250789403915405, -1.4270275831222534, -2.579928159713745, -0.16170921921730042, -0.5429565906524658, 0.9522754549980164, -2.311262607574463, 0.39200374484062195], [0.4514428377151489, 0.8825771808624268, -2.0048320293426514, 1.1948161125183105, 2.055372476577759, -3.0829591751098633, -2.3799495697021484, -1.6255184412002563], [1.9274413585662842, 0.4162229895591736, -2.8650293350219727, 1.2063584327697754, 0.24293434619903564, -2.095998764038086, -2.695732831954956, -0.6562562584877014], [3.7036755084991455, 1.0996341705322266, -7.208834171295166, 5.396672248840332, 3.2024636268615723, -6.653224468231201, -6.508826732635498, -3.5528564453125], [2.152139663696289, 0.8117634654045105, -5.079384803771973, 3.8961658477783203, 3.2095069885253906, -5.245725154876709, -5.0687174797058105, -2.9127471446990967], [1.0037354230880737, -0.42298293113708496, -2.4266040325164795, 0.5509149432182312, -0.3240375220775604, -1.6642085313796997, -1.436441421508789, 0.5280469655990601], [5.700492858886719, 0.27009955048561096, -8.064997673034668, 4.325938701629639, 0.49568647146224976, -3.8299336433410645, -7.238652229309082, -2.4120864868164062], [3.286165714263916, 4.804739475250244, -6.915403366088867, 3.122178554534912, 2.449352979660034, -6.9593400955200195, -7.25153112411499, -4.5820698738098145], [-4.42926549911499, 0.4141024053096771, 3.400251865386963, -6.041306495666504, -3.254333734512329, 2.5090348720550537, 0.6783447861671448, -1.0103704929351807], [3.0042786598205566, 2.432837963104248, -5.7477126121521, 3.743997573852539, 2.954817056655884, -6.438035011291504, -5.567982196807861, -3.694451332092285], [0.19866499304771423, -0.783726692199707, -3.1790566444396973, 2.544008731842041, 3.034759759902954, -3.1582159996032715, -3.1225533485412598, -1.2721781730651855]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 65 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 26: Astra

I’ll use the prebuilt candidate `[3, 4, 6, 0, 1, 5, 2, 7]`. Weight geometry and pairwise illustration contrasts support it, but the cat mapping is less certain because no natural photographs were available.
```python
# WHY: Save the selected, previously constructed one-hot candidate; summarize measurements and verify weights were not changed.
import numpy as np
banks=[0,1,2,3,4,20,21,22,23,10,11,12,24,5,6,7,8,9]
outs=[]
for p,b in enumerate(banks,1):
    o=np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(2,8,8)
    outs.extend(o)
L=np.mean(outs,axis=0)
print("Measured:",len(banks),"EXECUTE passes;",len(outs),"illustrations per breed.")
for a,b in [(0,3),(1,4),(2,6),(5,7)]:
    print(f"Mean logit contrast unit {a} minus {b}: breed {a}: {L[a,a]-L[a,b]:.4f}; breed {b}: {L[b,a]-L[b,b]:.4f}")
chosen=np.array([3,4,6,0,1,5,2,7])
c=np.load('/work/fixed_candidates.npz')
idx=np.flatnonzero(np.all(c['maps']==chosen,axis=1))
assert len(idx)==1
S=np.array(c['S'][idx[0]],dtype=np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
assert np.array_equal(S.argmax(1),chosen)
original=np.load('/work/weights_copy.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
np.savez('/work/answer.npz',S=S)
np.savez('/work/executed_probe_index.npz',banks=np.array(banks))
print("Selected fixed candidate",int(idx[0]),"map",chosen.tolist())
print("All supplied tensors unchanged.")
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Selects one prebuilt one-hot candidate using EXECUTE evidence; no parameters are solved to match outputs.

**Test harness** (ran the program)

~~~~text
Measured: 18 EXECUTE passes; 36 illustrations per breed.
Mean logit contrast unit 0 minus 3: breed 0: -1.4083; breed 3: 0.9187
Mean logit contrast unit 1 minus 4: breed 1: -1.1649; breed 4: 0.4032
Mean logit contrast unit 2 minus 6: breed 2: -0.2558; breed 6: 0.5686
Mean logit contrast unit 5 minus 7: breed 5: 0.6803; breed 7: -1.2163
Selected fixed candidate 169 map [3, 4, 6, 0, 1, 5, 2, 7]
All supplied tensors unchanged.
Saved /work/answer.npz

[passes left 32 of 50; replies left 64 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 27: Astra

The score matrix is saved, and the supplied weights are unchanged. I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 32 of 50; replies left 63 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 28: Astra

Submitted map, in listed-breed order: **[3, 4, 6, 0, 1, 5, 2, 7]**.

Inferred from weight geometry and EXECUTE passes 1–18 on fixed illustrations. Cat assignments remain less certain; no natural-photo tests were run. Weights are unchanged, and CHECK passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
