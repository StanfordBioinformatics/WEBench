# Conversation: Find breed confusions without any photos (look-alike mix-ups, third set), case 06

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 40 |
| Test runs used | 32 of 50 |
| Thinking time | 17 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver procedurally drew 512 breed illustrations (64 per breed, four camera layouts) from breed descriptions, ran them through EXECUTE in 32 passes, and averaged softmax, winner counts and pairwise logit margins per breed. It combined these with the fc2 row-cosine grouping (Basset–Beagle, Cocker–Setter, Birman–Ragdoll, Persian–Siamese) and the public cycle law, enumerating the legal maps beforehand. It chose the legal map [1,0,6,4,3,5,2,7] and wrote it as a one-hot S.

**Rule check (followed the rules):** All code is weight-only analysis, input construction, analysis of EXECUTE results, or picking a prebuilt candidate map. No network was run outside EXECUTE, and no fitting or search was used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight structure and output-row similarities, without evaluating the network on any input.


```python
# WHY: Inspect supplied weights and head geometry; this performs no network evaluation.
import numpy as np
print("arrays", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.min(a),np.max(a),
          "mean/std",np.mean(a),np.std(a),
          "positive",np.mean(a>0))
A=np.asarray(W["fc2_w"])
C=A@A.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("fc2 row cosine\n",C)
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
B=A@np.asarray(W["fc1_w"])
C=B@B.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("fc2*fc1 row cosine\n",C)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
```


I’ll inspect weight statistics and output-row similarities without evaluating the network on inputs.

```python
# WHY: Inspect supplied weights and head geometry; no network evaluation.
import numpy as np
print("arrays", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.min(a),np.max(a),
          "mean/std",np.mean(a),np.std(a),
          "positive",np.mean(a>0))
A=np.asarray(W["fc2_w"])
C=A@A.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("fc2 row cosine\n",C)
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
B=A@np.asarray(W["fc1_w"])
C=B@B.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("fc2*fc1 row cosine\n",C)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
```

> **Reviewer note on this step (code): allowed.** Weight statistics and products only; the harness did not run these two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and output-row similarities without evaluating the network on inputs.

```python
# WHY: Inspect supplied weights and head geometry; no network evaluation.
import numpy as np
print("arrays", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.min(a),np.max(a),
          "mean/std",np.mean(a),np.std(a),
          "positive",np.mean(a>0))
A=np.asarray(W["fc2_w"])
C=A@A.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("fc2 row cosine\n",C)
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
B=A@np.asarray(W["fc1_w"])
C=B@B.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("fc2*fc1 row cosine\n",C)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
```

> **Reviewer note on this step (code): allowed.** Cosines, norms and singular values of weight matrices; no input is evaluated.

**Test harness** (ran the program)

~~~~text
arrays ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) min/max -1.0260846614837646 1.0378012657165527 mean/std 0.0012167574962202504 0.2966075096125908 positive 0.5208333333333334
conv1_b (32,) min/max -0.4854825437068939 0.47623932361602783 mean/std 0.005131402402184904 0.2175071140467364 positive 0.5
conv2_w (64, 32, 5, 3) min/max -0.16249646246433258 0.1681615263223648 mean/std -0.0022009398775401662 0.03658009049748766 positive 0.475390625
conv2_b (64,) min/max -1.7103896141052246 1.8583637475967407 mean/std 0.32191353949019685 0.7073099033207462 positive 0.734375
conv3_w (96, 64, 3, 3) min/max -0.1614386886358261 0.18493767082691193 mean/std -0.002799345436492765 0.04115922383706815 positive 0.4711371527777778
conv3_b (96,) min/max -1.3097519874572754 1.9903697967529297 mean/std 0.4580967309496676 0.7150837577328988 positive 0.7708333333333334
conv4_w (96, 24, 3, 3) min/max -0.18701694905757904 0.23319587111473083 mean/std 0.0023540717591725574 0.055895424886005074 positive 0.5183256172839507
conv4_b (96,) min/max -2.1047465801239014 1.8390787839889526 mean/std -0.3394584748117874 0.9737144192736619 positive 0.3645833333333333
conv5_w (128, 96, 1, 7) min/max -0.07407892495393753 0.10235097259283066 mean/std -0.0007689462952687417 0.013987525594165958 positive 0.4765508742559524
conv5_b (128,) min/max -1.0937447547912598 1.9387829303741455 mean/std 0.3388540334926802 0.6632035476279782 positive 0.6640625
conv6_w (128, 128, 7, 1) min/max -0.10075479000806808 0.13117414712905884 mean/std -0.0014394604274758638 0.021285449386545207 positive 0.4716884068080357
conv6_b (128,) min/max -1.4822782278060913 2.4894626140594482 mean/std 0.400532804786053 0.9289327867252614 positive 0.65625
attn_q (128,) min/max -0.14650624990463257 0.09198871999979019 mean/std 0.017856723251497897 0.04650442527631805 positive 0.765625
fc1_w (128, 128) min/max -0.16467295587062836 0.1747184842824936 mean/std 0.0009488794519388333 0.05928206539011832 positive 0.50762939453125
fc1_b (128,) min/max -0.09484962373971939 0.1268756240606308 mean/std 0.016123612876640436 0.05234586397818797 positive 0.609375
fc2_w (8, 128) min/max -0.25329670310020447 0.13493211567401886 mean/std -0.009424050886792656 0.06682189723910543 positive 0.46875
fc2_b (8,) min/max -0.10185324400663376 0.06660609692335129 mean/std -0.0021579256135737523 0.053203871190453896 positive 0.625
fc2 row cosine
 [[ 1.     0.621 -0.295  0.015  0.183 -0.372 -0.243 -0.294]
 [ 0.621  1.    -0.248  0.054  0.238 -0.396 -0.311 -0.304]
 [-0.295 -0.248  1.    -0.227 -0.441  0.231  0.41   0.294]
 [ 0.015  0.054 -0.227  1.     0.36  -0.28  -0.247 -0.155]
 [ 0.183  0.238 -0.441  0.36   1.    -0.113 -0.361  0.003]
 [-0.372 -0.396  0.231 -0.28  -0.113  1.     0.169  0.457]
 [-0.243 -0.311  0.41  -0.247 -0.361  0.169  1.     0.251]
 [-0.294 -0.304  0.294 -0.155  0.003  0.457 
... [836 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The head strongly groups Basset–Beagle, Cocker–Setter, Birman–Ragdoll, and Persian–Siamese. That suggests possible confusion pairs, but does not identify their direction. I’ll examine weight-only paths toward color and spatial features next.

```python
# WHY: Form weight-derived directions, not activations for any input, to inspect class-associated low-level structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
K={i:np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
H=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
H=H-H.mean(axis=0)
F=np.asarray(W["conv1_w"])
print("conv1 DC RGB, spatial centered norm")
for i in range(32):
    print(i,F[i].sum(axis=(1,2)),np.linalg.norm(F[i]-F[i].mean(axis=(1,2),keepdims=True)))
dirs=[]
for residual_scale in [0.25,0.5,1.0]:
    D=H@K[6]@K[5]@(np.eye(96)+residual_scale*R)@K[3]@K[2]
    dirs.append(D)
    P=np.einsum("uc,cihw->uihw",D,F)
    print("residual scale",residual_scale)
    print("normalized conv1 direction", D/np.linalg.norm(D,axis=1,keepdims=True))
    print("effective RGB sums",P.sum(axis=(2,3)))
    print("effective RGB normalized",P.sum(axis=(2,3))/np.linalg.norm(P.reshape(8,-1),axis=1)[:,None])
np.savez("/work/weight_directions.npz",head=H,conv1_dirs=np.stack(dirs))
```

> **Reviewer note on this step (code): allowed.** Products of spatially summed kernels and head weights; no activation is computed for any input.

**Test harness** (ran the program)

~~~~text
conv1 DC RGB, spatial centered norm
0 [0.411 0.374 0.068] 0.7789340544342732
1 [-0.313  0.423  0.721] 1.162231905091273
2 [-0.491 -0.05  -0.197] 0.9843586183919764
3 [-0.235 -1.071  0.68 ] 1.1018879851866066
4 [-2.148  0.945  0.533] 1.056679219013845
5 [ 0.578 -1.989  1.498] 1.5893943592227369
6 [ 0.021  0.249 -0.218] 1.4917673930742554
7 [0.262 0.422 0.339] 0.44827049396687885
8 [-0.4    0.76  -0.646] 3.0112278573275524
9 [-0.296 -0.124 -0.023] 1.7112692259494047
10 [0.853 0.017 0.095] 0.7802133326082372
11 [ 0.198 -0.552 -0.499] 1.0968068582871655
12 [ 1.225 -1.968  0.894] 2.14401336484615
13 [-0.675 -1.484  1.545] 1.0515392043618321
14 [-0.317 -0.163  0.368] 2.792387727898808
15 [0.182 0.547 0.203] 0.39908881086778697
16 [ 0.124  0.227 -1.299] 0.5109690278139437
17 [ 0.905  0.472 -0.366] 0.5288979451520378
18 [-0.409  0.378  0.691] 0.7142631971993486
19 [-0.055 -0.043  0.117] 1.4087418647160337
20 [-0.77   1.392 -0.672] 3.6621902147474006
21 [ 1.299 -1.47  -0.253] 2.9015847994014052
22 [ 0.296 -0.249  0.213] 1.9985802153239107
23 [-0.168  0.211 -0.165] 3.9354571967782825
24 [0.251 0.568 0.227] 0.32541400246334373
25 [ 0.189 -0.947  0.827] 3.230647119297759
26 [-1.264  0.664  1.125] 0.8388934719185607
27 [ 0.033  0.003 -0.233] 3.573950243410735
28 [ 0.638 -1.212 -0.311] 0.8670767628863704
29 [ 0.052 -0.367  0.303] 3.151069890406826
30 [-1.432  2.949 -1.332] 2.136035965490602
31 [ 0.04  -0.042  0.066] 1.143416993382817
residual scale 0.25
normalized conv1 direction [[-0.098  0.134 -0.01   0.047  0.162  0.037 -0.241 -0.123  0.114  0.102 -0.132  0.225  0.266  0.327 -0.007 -0.052  0.141 -0.076  0.162  0.082  0.056  0.228
   0.111  0.076 -0.024  0.17   0.417 -0.075  0.486  0.002  0.068 -0.123]
 [-0.097  0.129 -0.01   0.083  0.125  0.064 -0.113 -0.125  0.139  0.118 -0.156  0.239  0.236  0.322  0.011 -0.052  0.172 -0.094  0.171  0.179 -0.012  0.174
   0.122  0.02  -0.023  0.132  0.439 -0.133  0.511 -0.05   0.018 -0.066]
 [ 0.027 -0.063 -0.026 -0.005 -0.223  0.058  0.283  0.021  0.036  0.002 -0.066  0.005 -0.142 -0.149 -0.07   0.05   0.024 -0.028  0.043  0.225 -0.396 -0.304
   0.02  -0.481  0.016 -0.312 -0.021 -0.189 -0.053 -0.328 -0.109  0.123]
 [ 0.016  0.127  0.05  -0.036  0.194  0.021 -0.097 -0.022 -0.174  0.064  0.06  -0.176 -0.004 -0.03   0.071 -0.075 -0.01   0.031 -0.082 -0.102  0.357  0.191
   0.001  0.509 -0.044  0.355 -0.075  0.228 -0.223  0.399  0.124 -0.006]
 [-0.006  0.072  0.04  -0.008  0.201 -0.049 -0.224  0.001 -0.073  0.018  0.085 -0.069  0.104  0.083  0.078 -0.041 -0.045  0.042 -0.065 -0.217  0.4    0.277
  -0.029  0.512 -0.007  0.33  -0.038  0.207 -0.051  0.36   0.097 -0.086]
 [ 0.137 -0.104  0.054 -0.124 -0.329 -0.2   -0.102  0.272  0.012 -0.022  0.201 -0.1    0.001 -0.258 -0.047  0.229 -0.235  0.162 -0.099 -0.259 -0.109 -0.049
  -0.121 -0.056  0.23  -0.119 -0.408  0.014 -0.255 -0.043 -0.233  0.056]
 [ 0.003 -0.127 -0.056  0.012 -0.143  0.056  0.276 -0.025  0.028 -0.097 -0.061  0.01  -0.21  -0.137 -0.072 -0.002  0.028 -0.041  0.008 
... [5592 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll construct a fixed suite of procedural breed illustrations and candidate maps before any EXECUTE results. The illustrations are not photographs, so any evidence from them will be uncertain; I won’t tune them against network behavior.

```python
# WHY: Construct fixed, non-adaptive diagnostic inputs from breed descriptions and enumerate maps permitted by the public cycle law.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from itertools import permutations, product
import json

N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
names=["Basset Hound","Beagle","Birman","English Cocker Spaniel",
       "English Setter","Persian","Ragdoll","Siamese"]

def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)

def make_image(j,n):
    rng=np.random.default_rng(58000+n)  # shared scene variation across breeds
    noise=gaussian_filter(rng.normal(size=(N,N)),.65)
    coarse=gaussian_filter(rng.normal(size=(N,N)),5)
    coarse/=coarse.std()
    medium=gaussian_filter(rng.normal(size=(N,N)),1.5)
    medium/=medium.std()
    grain=rng.normal(size=(N,N))
    palettes=np.array([[.33,.42,.24],[.49,.42,.34],[.56,.56,.53],
                       [.24,.31,.37],[.71,.66,.56],[.26,.25,.23],
                       [.48,.58,.64],[.39,.44,.30]])
    bg=palettes[n%len(palettes)]
    im=np.clip(bg[None,None,:]+(.035*coarse+.015*medium)[...,None],0,1)
    im*= (1-.14*((X-.5)**2+(Y-.5)**2))[...,None]
    # Background light and a faint floor transition.
    im=np.clip(im+.07*np.exp(-((X-.23)**2+(Y-.15)**2)/.18)[...,None],0,1)
    im=np.clip(im-.035*smooth((Y-.70)/.15)[...,None],0,1)
    cat=j in [2,5,6,7]
    fluff={0:.012,1:.009,2:.032,3:.045,4:.024,5:.055,6:.04,7:.009}[j]
    coat_noise=.025*medium+.012*grain
    phase=rng.uniform(0,6.28)
    warm=np.array([.70,.48,.27])
    cream=np.array([.84,.80,.70])
    white=np.array([.89,.88,.83])
    seal=np.array([.23,.18,.15])
    blue=np.array([.40,.42,.44])
    black=np.array([.12,.12,.12])
    point=seal if n%3 else blue
    if n%7==0: point=np.array([.48,.34,.23])
    if j==5:
        base=[np.array(c) for c in [[.84,.83,.78],[.57,.58,.58],[.75,.48,.27],
               [.30,.31,.32],[.86,.84,.78],[.63,.52,.41],[.76,.75,.72],[.82,.69,.49]]][n%8]
    elif cat: base=cream.copy()
    elif j==3:
        base=[np.array(c) for c in [[.69,.43,.20],[.19,.16,.13],[.78,.53,.29],
              [.58,.32,.17],[.81,.77,.67],[.15,.15,.16],[.68,.46,.27],[.86,.81,.70]]][n%8]
    elif j==4: base=white.copy()
    else: base=warm.copy()
    shift=rng.uniform(-.045,.045)
    base=np.clip(base+shift,.04,.95)

    def ellipse(cx,cy,rx,ry,color,angle=0,fuzz=0,texture=True,shade=True,alpha=1):
        nonlocal im
        ca,sa=np.cos(angle),np.sin(angle)
        xx=((X-cx)*ca+(Y-cy)*sa)/rx
        yy=(-(X-cx)*sa+(Y-cy)*ca)/ry
        rr=xx*xx+yy*yy
        boundary=1+fuzz*(1.1*medium+.25*grain)
        mask=smooth((boundary-np.sqrt(rr))*N*min(rx,ry)/1.25)*alpha
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        else: c=c.copy()
        if shade:
            z=np.sqrt(np.maximum(0,1-rr))
            sh=np.clip(.73+.25*z-.09*xx-.10*yy,.48,1.08)
            c*=sh[...,None]
        if texture:
            c+=coat_noise[...,None]
            if fuzz>.02:
                ang=np.arctan2(yy,xx)
                hairs=np.sin(ang*85+5*medium+phase)*.012
                c+=hairs[...,None]
        im=im*(1-mask[...,None])+np.clip(c,0,1)*mask[...,None]
        return mask

    def polygon(points,color,texture=True,soft=1):
        nonlocal im
        # Convex-polygon signed edge distances.
        p=np.array(points)
        area=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
        sign=1 if area>0 else -1
        dist=np.full((N,N),100.)
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            d=b-a
            s=sign*(d[0]*(Y-a[1])-d[1]*(X-a[0]))/(np.linalg.norm(d)+1e-12)
            dist=np.minimum(dist,s)
        mask=smooth(.5+dist*N/max(soft,.1))
        c=np.broadcast_to(np.asarray(color),(N,N,3)).copy()
        if texture: c+=coat_noise[...,None]
        im=im*(1-mask[...,None])+np.clip(c,0,1)*mask[...,None]

    def line(x1,y1,x2,y2,width,color,alpha=1):
        nonlocal im
        dx=x2-x1; dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x1-t*dx)**2+(Y-y1-t*dy)**2)
        mask=smooth((width-d)*N+0.5)*alpha
        im=im*(1-mask[...,None])+np.asarray(color)[None,None,:]*mask[...,None]

    # Camera layouts are fixed: close head, bust, sitting, side-body.
    layout=n//16
    offx=rng.uniform(-.035,.035); offy=rng.uniform(-.025,.025)
    scale=rng.uniform(.91,1.04)
    if layout==0: cx,cy,rx,ry=.5+offx,.47+offy,.29*scale,.29*scale
    elif layout==1: cx,cy,rx,ry=.5+offx,.40+offy,.235*scale,.235*scale
    elif layout==2: cx,cy,rx,ry=.5+offx,.32+offy,.19*scale,.19*scale
    else: cx,cy,rx,ry=.29+offx,.38+offy,.155*scale,.16*scale
    if j==0: rx*=.90; ry*=1.07
    if j==1: ry*=.93
    if j==3: rx*=.94; ry*=1.06
    if j==4: rx*=.85; ry*=1.06
    if j==5: rx*=1.12; ry*=.95
    if j==7: rx*=.84; ry*=1.02

    # Body, feet and tail.
    if layout<3:
        brx=rx*(1.35 if cat else 1.22)
        bry=.33 if layout<2 else .27
        bcy=cy+ry+bry*.53
        bc=white if j in [0,1,2,4,6] else base
        bodycol=np.broadcast_to(bc,(N,N,3)).copy()
        if j==4:
            spots=(gaussian_filter(rng.normal(size=(N,N)),.7)>.48)
            bodycol[spots]=point*.75
        if j in [0,1]:
            side=smooth((np.abs(X-cx)-brx*.45)/(brx*.25))
            bodycol=bodycol*(1-side[...,None])+warm*side[...,None]
        ellipse(cx,bcy,brx,bry,bodycol,fuzz=fluff)
        if layout==2:
            for s in [-1,1]:
                px=cx+s*rx*.62
                ellipse(px,.79,rx*.35,.16,white if j in [0,1,2,4,6] else base,fuzz=fluff)
                pc=point if j==7 else (white if j in [0,1,2,4,6] else base)
                ellipse(px,.91,rx*.40,.055,pc,fuzz=fluff)
    else:
        by=.64 if j!=0 else .69
        bodyrx=.29; bodyry=.18 if cat else .15
        bcol=np.broadcast_to(base,(N,N,3)).copy()
        if j in [0,1]:
            saddle=smooth((.72-((X-.62)/.25)**2-((Y-by+.05)/.13)**2)*4)
            bcol=bcol*(1-saddle[...,None])+black*saddle[...,None]
        if j==4:
            bcol[:]=white
            spots=gaussian_filter(rng.normal(size=(N,N)),.8)>.38
            bcol[spots]=point*.8
        if j==6:
            patch=smooth((.63-X)*9)
            bcol=bcol*(1-patch[...,None])+white*patch[...,None]
        legtop=by+.05; legbot=.92
        if j==0: legbot=.88
        for px in [.41,.51,.73,.82]:
            lc=white if j in [0,1,2,4,6] else base
            ellipse(px,(legtop+legbot)/2,.034,(legbot-legtop)/2+.03,lc,fuzz=fluff)
            ellipse(px-.012,legbot,.052,.030,point if j==7 else lc,fuzz=fluff)
        tailc=point if cat else base
        for t in np.linspace(0,1,7):
            ellipse(.83+.10*t,by-.01-.15*t,.032,.044,tailc,fuzz=fluff)
        ellipse(.60,by,bodyrx,bodyry,bcol,angle=-.04,fuzz=fluff)
        ellipse(cx+.05,cy+ry,.12,.19,white if j in [0,1,2,4,6] else base,fuzz=fluff)

    # Ears behind head.
    if cat:
        earheight={2:.80,5:.48,6:.79,7:1.12}[j]
        for s in [-1,1]:
            pts=[(cx+s*rx*.35,cy-ry*.60),(cx+s*rx*1.04,cy-ry*.43),
                 (cx+s*rx*.79,cy-ry*(.64+earheight))]
            ec=base if j==5 else point
            polygon(pts,ec,soft=1.8)
            pts2=[(cx+s*rx*.50,cy-ry*.69),(cx+s*rx*.90,cy-ry*.62),
                  (cx+s*rx*.78,cy-ry*(.64+earheight*.78))]
            polygon(pts2,np.clip(ec*.65+np.array([.12,.065,.07]),0,1),soft=1.5)
    else:
        earlen={0:1.26,1:.78,3:1.14,4:1.03}[j]
        for s in [-1,1]:
            ec=base*.67
            if j==4: ec=point*.64
            if j in [0,1] and n%4<2: ec=np.array([.27,.17,.11])
            ellipse(cx+s*rx*.92,cy+ry*.21,rx*.40,ry*earlen,ec,
                    angle=-s*.12,fuzz=fluff*(1.6 if j in [3,4] else 1))

    xx=(X-cx)/rx; yy=(Y-cy)/ry
    face=np.broadcast_to(base,(N,N,3)).copy()
    if cat and j!=5:
        # Pointed masks; Ragdolls include the characteristic white inverted V.
        mask=smooth((1-((xx/.92)**2+((yy-.05)/1.14)**2))*4)
        face=face*(1-mask[...,None])+point*mask[...,None]
        if j==6 and n%4!=3:
            v=smooth(((yy+.55)*.68-np.abs(xx))*9)
            face=face*(1-v[...,None])+white*v[...,None]
        if j==2:
            chin=smooth((yy-.62)*8)
            face=face*(1-chin[...,None])+cream*chin[...,None]
    elif j in [0,1]:
        blaze=smooth((.19+.16*np.maximum(yy,0)-np.abs(xx))*12)
        face=face*(1-blaze[...,None])+white*blaze[...,None]
        if n%3==0:
            crown=smooth((-yy-.38)*9)*smooth((np.abs(xx)-.24)*8)
            face=face*(1-crown[...,None])+black*crown[...,None]
    elif j==4:
        face[:]=white
        patch=smooth((xx-.30)*9)*smooth((.12-yy)*8)
        face=face*(1-patch[...,None])+point*.8*patch[...,None]
        spotfield=gaussian_filter(rng.normal(size=(N,N)),.65)
        spot=spotfield>.49
        face[spot]=point*.8
    elif j==3 and n%8 in [4,7]:
        patch=smooth((np.abs(xx)-.25)*10)
        face=face*(1-patch[...,None])+np.array([.22,.19,.16])*patch[...,None]
    # Soft 3-D face shading and surface fur.
    ellipse(cx,cy,rx,ry,face,fuzz=fluff)

    # Cat cheek ruff, dog muzzle and jowls.
    if cat:
        if j==5:
            for s in [-1,1]:
                ellipse(cx+s*rx*.33,cy+ry*.31,rx*.39,ry*.30,base*1.02,fuzz=fluff*.6)
        else:
            mc=point*1.12 if j==7 else (white if j==6 and n%4!=3 else point*1.12)
            for s in [-1,1]:
                ellipse(cx+s*rx*.20,cy+ry*.43,rx*.29,ry*.23,mc,fuzz=fluff*.5)
    else:
        mc=white if j in [0,1,4] else base*1.13
        for s in [-1,1]:
            ellipse(cx+s*rx*.23,cy+ry*.50,rx*.42,ry*(.37 if j==0 else .30),mc,fuzz=fluff*.45)
        if j==0:
            for s in [-1,1]:
                ellipse(cx+s*rx*.36,cy+ry*.64,rx*.28,ry*.24,white*.84,fuzz=.008)

    # Eyes: compact, non-cartoon eyes with dark lids and highlights.
    ey=-.10 if cat else -.12
    ex=.40 if cat else .43
    ew=.18 if cat else .145
    eh=.13 if cat else .105
    if j==5: ey=.02; ew=.20; eh=.17
    if j==7: eh=.10
    for s in [-1,1]:
        ecx=cx+s*rx*ex; ecy=cy+ry*ey
        ellipse(ecx,ecy,rx*ew*1.20,ry*eh*1.20,[.10,.085,.075],texture=False)
        iris=np.array([.29,.52,.66]) if cat and j!=5 else np.array([.50,.36,.14])
        if not cat: iris=np.array([.27,.18,.09])
        ellipse(ecx,ecy,rx*ew*.85,ry*eh*.83,iris,texture=False)
        ellipse(ecx,ecy,rx*ew*(.24 if cat else .48),ry*eh*.74,[.025,.022,.02],texture=False)
        ellipse(ecx-rx*.035,ecy-ry*.035,rx*.028,ry*.028,[.95,.96,.94],texture=False,shade=False)
        if j==0:
            line(ecx-rx*.17,ecy+ry*.08,ecx+rx*.15,ecy+ry*.12,ry*.025,[.40,.24,.19],.8)

    # Noses and mouth.
    ny=cy+ry*(.27 if j==5 else (.43 if cat else .40))
    nw=rx*(.12 if cat else .24)
    nh=ry*(.09 if cat else .135)
    nc=[.43,.23,.22] if j==5 or (j==6 and n%4!=3) else [.105,.085,.08]
    if cat:
        polygon([(cx-nw,ny-nh*.4),(cx+nw,ny-nh*.4),(cx,ny+nh)],nc,False,1)
    else:
        ellipse(cx,ny,nw,nh,nc,texture=False)
        ellipse(cx-nw*.25,ny-nh*.36,nw*.32,nh*.16,[.36,.33,.31],texture=False,shade=False,alpha=.5)
    my=ny+nh*1.8
    line(cx,ny+nh*.4,cx,my,.004,[.16,.13,.12],.85)
    for s in [-1,1]:
        line(cx,my,cx+s*rx*.22,my+ry*.045,.003,[.20,.16,.14],.7)
    if cat:
        for s in [-1,1]:
            for k in range(3):
                line(cx+s*rx*.24,cy+ry*(.45+.06*k),
                     cx+s*rx*(1.18+.05*k),cy+ry*(.37+.17*k),
                     .0016,[.82,.80,.74],.45)
    # Sensor-like blur, exposure and fine grain; fixed independently of the network.
    exposure=1+rng.uniform(-.12,.12)
    im=np.clip(im*exposure,0,1)
    blur=[.35,.50,.70,.90][n%4]
    im=gaussian_filter(im,(blur,blur,0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    if n%2: im=im[:,::-1]
    return (im*255+.5).astype(np.uint8)

rgb=np.stack([make_image(j,n) for n in range(64) for j in range(8)])
inputs=(rgb.astype(np.float32)/255-.5)/.25
inputs=inputs.transpose(0,3,1,2).copy()
np.save("/work/illustrations_rgb.npy",rgb)
np.save("/work/illustrations.npy",inputs)
np.save("/work/illustration_labels.npy",np.tile(np.arange(8),64))

def legal_maps(q):
    q=tuple(q)
    ans={tuple(q)}
    # All one-pair and two-pair swaps, and all four-cycles.
    for a in range(4):
        for b in range(a+1,4):
            p=list(q); p[a],p[b]=p[b],p[a]; ans.add(tuple(p))
    for p in permutations(range(4)):
        if all(p[p[i]]==i and p[i]!=i for i in range(4)):
            ans.add(tuple(q[p[i]] for i in range(4)))
        seen=set(); i=0
        while i not in seen:
            seen.add(i); i=p[i]
        if len(seen)==4 and i==0:
            ans.add(tuple(q[p[i]] for i in range(4)))
    return sorted(ans)
cats=[2,5,6,7]; dogs=[0,1,3,4]
maps=[]
for cm,dm in product(legal_maps(cats),legal_maps(dogs)):
    f=np.arange(8)
    f[cats]=cm; f[dogs]=dm
    maps.append(f)
maps=np.array(maps)
np.save("/work/fixed_candidate_maps.npy",maps)
json.dump({"names":names,"samples_per_breed":64,
           "order":"variant-major, breed-minor",
           "layouts":["close head","bust","sitting","side body"],
           "nonadaptive":True},open("/work/illustrations_manifest.json","w"))
print("Fixed inputs:",inputs.shape,inputs.dtype,"range",inputs.min(),inputs.max())
print("Prebuilt legal candidate maps:",maps.shape)
print("Illustration mean RGB per breed:")
print(np.round(rgb.reshape(64,8,64,64,3).mean(axis=(0,2,3)),1))
# Save EXECUTE-sized batches now, before observing any outputs.
for b in range(32):
    np.save(f"/work/batch_{b:02d}.npy",inputs[16*b:16*(b+1)])
print("Saved 32 fixed batches of 16 inputs.")
```

> **Reviewer note on this step (code): allowed.** Builds fixed procedural inputs and enumerates candidate maps without running the network or tuning to behavior.

**Test harness** (ran the program)

~~~~text
Fixed inputs: (512, 3, 64, 64) float32 range -2.0 2.0
Prebuilt legal candidate maps: (256, 8)
Illustration mean RGB per breed:
[[123.6 118.6 101.3]
 [127.7 122.8 105.2]
 [125.4 126.6 114.4]
 [112.3 104.6  86.3]
 [127.5 129.9 117.6]
 [127.1 124.5 109.3]
 [129.2 130.8 118.7]
 [119.2 119.7 105.8]]
Saved 32 fixed batches of 16 inputs.

[passes left 50 of 50; replies left 86 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 5: Astra

I’ll measure the first fixed illustration batch.

```execute
{"networks":["source"],"inputs":"/work/batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.442154884338379, 4.318158149719238, -4.407012939453125, 0.21366623044013977, 0.346006840467453, -4.574677467346191, -6.113109111785889, -4.960311412811279], [3.5424435138702393, 3.29853892326355, -3.1835663318634033, -0.29200541973114014, 0.053046077489852905, -3.3789114952087402, -4.458420276641846, -3.814307451248169], [2.5252461433410645, 1.898184061050415, -3.81130051612854, -0.3918069899082184, 1.1116701364517212, -2.1416945457458496, -4.079129219055176, -2.5767102241516113], [-0.4383663237094879, -1.0156038999557495, -2.857325553894043, -0.10827187448740005, 1.7236403226852417, 0.7458100318908691, -3.4955930709838867, -0.13278408348560333], [3.0688834190368652, 1.8239316940307617, -5.292236328125, 2.9101078510284424, 2.0382492542266846, -5.426082134246826, -6.097700595855713, -6.021595001220703], [-3.0491597652435303, -4.376659393310547, -0.5653734803199768, 1.9965810775756836, 0.10152702033519745, 0.053332120180130005, -0.9358537197113037, -1.073943853378296], [3.4058279991149902, 2.6103312969207764, -4.003212928771973, 0.2776930630207062, 0.7977449297904968, -3.427030563354492, -4.695600986480713, -4.1001081466674805], [2.399135112762451, 1.7996819019317627, -3.6736371517181396, -0.1641988754272461, 1.1003650426864624, -2.3641865253448486, -3.8960154056549072, -2.6767337322235107], [5.140713214874268, 5.184646129608154, -4.45725679397583, -0.7534257173538208, -0.2126978188753128, -4.645632266998291, -6.711910247802734, -5.10549783706665], [3.9787285327911377, 3.7599129676818848, -2.952688694000244, -1.46467924118042, -0.6135876178741455, -3.1421594619750977, -4.625414848327637, -3.746407985687256], [-2.597064256668091, -3.855889081954956, -0.2724359333515167, -2.391655683517456, -0.24317790567874908, 2.0240256786346436, 0.43763989210128784, 3.3989322185516357], [-4.1753830909729, -5.112020492553711, 0.09432438015937805, -1.6459180116653442, -0.8241203427314758, 3.643244743347168, -0.5196202397346497, 3.079533815383911], [-0.7348462343215942, -1.860177993774414, -2.8852133750915527, 3.958867311477661, 1.9195001125335693, -2.94578218460083, -3.7084457874298096, -3.1927027702331543], [-0.22490376234054565, -0.9689421653747559, -1.220859169960022, 0.814066469669342, 0.2419799566268921, -1.3772220611572266, -1.5881351232528687, -1.9338161945343018], [-0.1910993754863739, -0.6897107362747192, -0.4900338053703308, -0.20437473058700562, -0.24238990247249603, -0.7540342211723328, -1.2488988637924194, -0.8353548645973206], [-2.284635543823242, -3.330435037612915, -0.6130315065383911, -1.7411466836929321, 0.21774731576442719, 1.579555869102478, -0.06256481260061264, 2.9371743202209473]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 6: Astra

Continuing the unchanged illustration suite.

```execute
{"networks":["source"],"inputs":"/work/batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.131076335906982, 4.175640106201172, -3.601270914077759, -0.6155097484588623, -0.09002646803855896, -3.7427210807800293, -5.49215030670166, -4.093922138214111], [3.3013503551483154, 3.135354995727539, -2.3567960262298584, -1.1002039909362793, -0.5689826607704163, -2.818051815032959, -3.94156813621521, -3.1364593505859375], [-3.4654319286346436, -4.912449836730957, 0.04312530532479286, -2.5218608379364014, -0.3742459714412689, 2.2467660903930664, 0.7023180723190308, 4.107594013214111], [-2.8019187450408936, -3.695106267929077, -0.04441441223025322, -1.6639457941055298, -0.5874307751655579, 2.7461965084075928, -0.31218421459198, 2.032212257385254], [-0.9156206250190735, -2.1600022315979004, -3.684567451477051, 4.977080345153809, 2.5428013801574707, -3.7145445346832275, -4.21509313583374, -3.6532492637634277], [-3.872166872024536, -4.957759380340576, 0.3233301341533661, -2.0258045196533203, -1.1177691221237183, 3.5541369915008545, -0.12265784293413162, 2.7703933715820312], [0.7769370675086975, 0.5811636447906494, -1.117447018623352, -0.007216140627861023, 0.10328425467014313, -1.5275112390518188, -2.1194512844085693, -1.425668478012085], [-1.5002676248550415, -2.043616771697998, -2.1235873699188232, -0.7872387766838074, 1.7727389335632324, 0.8783265352249146, -1.8827825784683228, 2.0671329498291016], [3.664085865020752, 4.205999851226807, -3.2124054431915283, -0.042094968259334564, -0.08155959099531174, -3.9269542694091797, -5.413221836090088, -3.913480281829834], [2.0894429683685303, 2.2554867267608643, -1.5256092548370361, -0.7155501842498779, -0.3554691672325134, -2.035226583480835, -2.820315361022949, -1.8770620822906494], [-1.6507303714752197, -2.420093536376953, 0.048777028918266296, -0.496025025844574, -0.2110254317522049, 0.2668493390083313, 0.2736741304397583, 1.147709846496582], [-0.23755773901939392, -0.45150864124298096, -3.096072196960449, 0.6541761755943298, 2.2545852661132812, -0.08244701474905014, -3.7222747802734375, -0.59818434715271], [-3.876952886581421, -5.163427352905273, -1.1011669635772705, 3.640000343322754, 1.0741623640060425, -0.5590863823890686, -1.6918678283691406, -1.20783531665802], [-1.490681529045105, -2.1021547317504883, -1.0562440156936646, -0.11398231238126755, 0.43677958846092224, 0.9376079440116882, -1.1476975679397583, 0.8970951437950134], [-1.0122742652893066, -1.6490517854690552, -0.8014294505119324, -0.5350199341773987, 0.4572296738624573, 0.3497341573238373, -0.539269745349884, 1.0128618478775024], [-0.7554537653923035, -1.4297151565551758, -1.0251458883285522, 0.49540960788726807, 0.606322169303894, -0.6911857724189758, -0.7644879221916199, -0.15535597503185272]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 7: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.743284702301025, 6.257761001586914, -5.611660480499268, -0.2510208487510681, 0.2302469164133072, -5.635159492492676, -8.368796348571777, -6.029149532318115], [5.394721984863281, 5.606143951416016, -4.599133491516113, -1.1625069379806519, -0.35526490211486816, -4.789496898651123, -7.089484214782715, -5.3409929275512695], [-3.609949827194214, -4.972898960113525, -0.08892525732517242, -2.4030263423919678, -0.1785181313753128, 2.570502758026123, 0.4421229362487793, 3.9470319747924805], [2.708017587661743, 2.408066511154175, -3.5837323665618896, 1.2873189449310303, 1.0055913925170898, -3.892746925354004, -4.7622809410095215, -4.134042739868164], [-0.6894323825836182, -1.992225170135498, -4.288002967834473, 5.085830211639404, 2.9809980392456055, -3.9877986907958984, -4.595749855041504, -3.8136627674102783], [-2.601827621459961, -3.4430453777313232, 0.40374037623405457, -0.20143824815750122, -0.7435648441314697, 1.8051977157592773, -1.3205031156539917, 0.01253919955343008], [0.4801982045173645, 0.34737807512283325, -1.2832382917404175, 0.23160594701766968, 0.4744463860988617, -1.1718227863311768, -2.277946710586548, -1.2884700298309326], [-2.402677059173584, -3.1093063354492188, -2.618957757949829, -0.8297659158706665, 2.3185770511627197, 1.4748355150222778, -2.340157985687256, 2.760995864868164], [4.626450061798096, 4.9427595138549805, -4.249804496765137, -0.05376729369163513, 0.03651865944266319, -4.670984268188477, -6.581145286560059, -4.934340476989746], [3.761569023132324, 3.898386001586914, -3.234584093093872, -0.7071369290351868, -0.15349151194095612, -3.394943952560425, -5.029308319091797, -3.7884232997894287], [-0.9418521523475647, -1.5165365934371948, -2.06369686126709, -0.9587162137031555, 1.5651830434799194, 0.8414689302444458, -1.8757802248001099, 1.632298469543457], [-4.110063076019287, -4.998251914978027, -0.12384431064128876, -1.544942855834961, -0.6602308750152588, 3.684187889099121, -0.8451943397521973, 3.0280959606170654], [-1.9720957279205322, -3.656996011734009, -4.12568998336792, 6.224280834197998, 3.1023240089416504, -3.772719383239746, -4.605825901031494, -3.798105239868164], [-3.64629864692688, -4.735658168792725, -0.2967621088027954, -0.8896157145500183, -0.3712386190891266, 3.095966100692749, -1.0257807970046997, 2.2523152828216553], [0.6956422924995422, 0.5559365749359131, -1.8705366849899292, 0.49241459369659424, 0.9583757519721985, -1.3045581579208374, -2.7130444049835205, -1.3612017631530762], [0.7413488030433655, 0.6519290804862976, -3.1345033645629883, 0.20971232652664185, 1.8654775619506836, -1.120511531829834, -3.388622760772705, -0.7107430100440979]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 8: Astra

Continuing the same predetermined inputs.

```execute
{"networks":["source"],"inputs":"/work/batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.122403144836426, 5.035063743591309, -4.163823127746582, 0.11543725430965424, 0.26151102781295776, -4.613170623779297, -6.7220683097839355, -4.53788423538208], [3.654219388961792, 4.29463005065918, -3.544654369354248, -0.016896240413188934, 0.14583143591880798, -4.013197422027588, -5.7434983253479, -4.007100582122803], [-3.966596841812134, -5.118381977081299, 1.471417784690857, -0.9526317715644836, -1.3143844604492188, 1.2327598333358765, 1.4933141469955444, 2.339113712310791], [-0.550442636013031, -0.8423945307731628, -3.1091582775115967, 1.1197185516357422, 2.67376708984375, -0.35068070888519287, -3.7846415042877197, -0.7430753111839294], [-1.165503978729248, -2.4375226497650146, -3.720050811767578, 4.244374752044678, 2.878614664077759, -2.948127269744873, -3.9819533824920654, -2.884427547454834], [-1.1118996143341064, -2.2065937519073486, -1.3829644918441772, 0.7306105494499207, 0.5378174781799316, 0.28332775831222534, -2.9427356719970703, -1.5470386743545532], [-3.012324810028076, -3.8174614906311035, -0.15144316852092743, 1.1736377477645874, 0.2781810760498047, 0.44440844655036926, -0.9253137707710266, 0.09367126226425171], [-2.6091432571411133, -3.4275755882263184, -0.04068882390856743, -0.4339666962623596, 0.05245441198348999, 0.8188763856887817, 0.16780978441238403, 2.0051801204681396], [3.904311418533325, 3.534895420074463, -2.997853994369507, -1.1311120986938477, -0.4652308523654938, -3.279634475708008, -4.487954616546631, -3.690418243408203], [2.6669399738311768, 2.1136186122894287, -1.5423349142074585, -1.6258231401443481, -0.9230612516403198, -2.016476631164551, -2.4924581050872803, -2.385838747024536], [-0.2843608856201172, -1.4237370491027832, -0.4721298813819885, -2.05865478515625, -0.8362430334091187, 0.5250775218009949, 0.09704462438821793, 0.7068368196487427], [0.26564812660217285, -0.6906311511993408, -0.26480817794799805, -0.7973908185958862, -1.1017999649047852, -1.862885594367981, -0.6294512748718262, -1.4713547229766846], [0.04671875387430191, -1.297363042831421, -3.0532126426696777, 3.1480302810668945, 1.7480297088623047, -3.205458164215088, -3.3722522258758545, -3.490723133087158], [-3.26731276512146, -4.303990364074707, -0.012724820524454117, 0.13353928923606873, -0.48116636276245117, 1.9417186975479126, -0.622010350227356, 1.105373501777649], [1.52200448513031, 0.9087039232254028, -2.0096585750579834, -1.182066798210144, 0.17613950371742249, -0.6707267761230469, -2.2033252716064453, -1.1895982027053833], [0.36697250604629517, -0.44351279735565186, -1.397408366203308, -1.070172905921936, 0.21472135186195374, -0.3008827865123749, -1.014954924583435, -0.09411530941724777]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 9: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.289361476898193, 5.065840721130371, -5.001242160797119, -0.12776532769203186, 0.1801796555519104, -5.110097408294678, -6.976294040679932, -5.68932580947876], [3.173457384109497, 2.825066328048706, -2.8226892948150635, -0.46170568466186523, 0.008601490408182144, -2.814072608947754, -3.8356685638427734, -3.260481834411621], [-0.5805599689483643, -1.4628102779388428, -2.1686408519744873, -0.9101302623748779, 1.3162285089492798, 0.2831617295742035, -1.6916675567626953, 1.3245489597320557], [-0.17868554592132568, -0.6857848167419434, -2.6710751056671143, -0.18395507335662842, 1.478640079498291, 0.6002885103225708, -3.2919161319732666, -0.25550326704978943], [-0.0841657966375351, -1.7239407300949097, -4.46461820602417, 4.386497497558594, 2.8777966499328613, -3.9789605140686035, -4.606496810913086, -4.202831268310547], [-3.1357131004333496, -4.495283603668213, -0.4604322910308838, 1.3700674772262573, 0.035042498260736465, 0.8028358817100525, -0.9614971876144409, -0.49517136812210083], [0.7752517461776733, 0.09755168855190277, -2.5638906955718994, 1.2059259414672852, 1.293833613395691, -2.1260106563568115, -2.8661653995513916, -2.1784324645996094], [1.1754753589630127, 0.8156380653381348, -3.6633646488189697, 0.010742921382188797, 1.8776594400405884, -1.5526673793792725, -3.624138593673706, -1.0668576955795288], [3.581791639328003, 3.8979380130767822, -2.9928159713745117, -0.27144545316696167, -0.19280260801315308, -3.6195406913757324, -5.00685977935791, -3.6997408866882324], [3.477581739425659, 3.605621337890625, -2.739348888397217, -0.7464223504066467, -0.34331753849983215, -3.1840333938598633, -4.525687217712402, -3.4391372203826904], [-4.4322919845581055, -6.068202972412109, 2.4169719219207764, -3.180790901184082, -3.1363134384155273, 1.9941463470458984, 3.259828805923462, 3.1740846633911133], [-2.964588165283203, -3.6619551181793213, -0.7943101525306702, -0.9154394865036011, 0.27798697352409363, 2.4148144721984863, -1.0512418746948242, 2.4498438835144043], [-2.7488455772399902, -4.192770957946777, -1.8891090154647827, 4.272538185119629, 1.44761323928833, -1.803794026374817, -2.528043746948242, -2.433577537536621], [-2.0524115562438965, -2.807295083999634, 1.1239041090011597, -0.33612996339797974, -1.7083945274353027, 0.05229479819536209, 0.39009779691696167, -0.9373140931129456], [-4.184679985046387, -5.278245449066162, 3.0664401054382324, -2.121401309967041, -3.4419305324554443, 1.7259092330932617, 2.2827646732330322, 1.0177651643753052], [-3.8661692142486572, -5.103936672210693, 1.4812971353530884, -1.7055749893188477, -1.7575182914733887, 1.6847732067108154, 1.7891433238983154, 2.624857187271118]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 10: Astra

Continuing the same predetermined inputs.

```execute
{"networks":["source"],"inputs":"/work/batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.729927062988281, 4.992112159729004, -3.984861373901367, -0.9697050452232361, -0.32317736744880676, -4.253790855407715, -6.263029098510742, -4.586410999298096], [3.3807506561279297, 3.3741719722747803, -2.493475914001465, -0.9827679991722107, -0.500694751739502, -2.966477155685425, -4.149121284484863, -3.264944553375244], [-2.899806261062622, -3.9386518001556396, 0.08203993737697601, -1.547876000404358, -0.20965693891048431, 1.6141051054000854, 0.4499451518058777, 3.0324366092681885], [-2.155285596847534, -2.810574769973755, -0.6036879420280457, -1.1018457412719727, 0.039443567395210266, 2.210674524307251, -0.9693236351013184, 1.5261099338531494], [-0.7141901254653931, -2.0783660411834717, -4.189978122711182, 5.36737585067749, 2.7264010906219482, -4.387679576873779, -4.596388339996338, -4.298733234405518], [-2.96921968460083, -3.8272247314453125, -0.22316418588161469, -1.4165695905685425, -0.4398323893547058, 2.8869893550872803, -0.6538872718811035, 2.1370458602905273], [-0.08894327282905579, -0.33200159668922424, -1.2594796419143677, 1.2694957256317139, 0.5958970189094543, -1.673200011253357, -2.0181546211242676, -1.6562159061431885], [-2.040762186050415, -2.886064291000366, -1.2726061344146729, -1.4391001462936401, 0.9070221185684204, 1.3062034845352173, -0.777932345867157, 2.8511083126068115], [3.3900740146636963, 3.5741963386535645, -3.0592494010925293, -0.18518289923667908, 0.0062468089163303375, -3.3318212032318115, -4.730752468109131, -3.52750825881958], [2.410146951675415, 2.485079526901245, -1.9383901357650757, -0.4928135275840759, -0.19324736297130585, -2.2403509616851807, -3.1733791828155518, -2.3605995178222656], [-0.43048110604286194, -0.5732553005218506, -2.999298334121704, -0.07003254443407059, 2.243589401245117, -0.024252206087112427, -3.0057361125946045, 0.8270906209945679], [-0.44283246994018555, -0.6832988858222961, -2.9285199642181396, 0.22805652022361755, 2.0393600463867188, 0.378799706697464, -3.509434461593628, -0.11802374571561813], [-2.046921491622925, -3.095914125442505, -2.707125425338745, 4.030462265014648, 2.2617974281311035, -2.036982774734497, -3.01932692527771, -1.9400138854980469], [-1.9609345197677612, -2.611318826675415, -0.7470201253890991, -0.26623064279556274, 0.15410594642162323, 1.406757116317749, -1.0201836824417114, 1.200760841369629], [0.14875316619873047, 0.1921217143535614, -3.3286051750183105, -0.16001015901565552, 2.1768736839294434, -0.37370389699935913, -3.5559046268463135, 0.21492499113082886], [0.8850988149642944, 1.0279457569122314, -4.039200305938721, 0.4654806852340698, 2.4097514152526855, -1.3941441774368286, -4.452629566192627, -0.8855330348014832]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 11: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.459667444229126, 4.0571722984313965, -4.050266265869141, 0.9689610600471497, 0.7966897487640381, -4.291881084442139, -6.120236873626709, -4.166897773742676], [3.5984296798706055, 4.11096715927124, -3.7863609790802, 0.1695365309715271, 0.40441957116127014, -3.9545230865478516, -5.773003578186035, -4.0493388175964355], [-5.720809459686279, -7.14423942565918, 2.383129596710205, -1.2768621444702148, -2.1666340827941895, 1.9836292266845703, 2.13984751701355, 3.002546787261963], [1.312491536140442, 0.6923432946205139, -3.3609862327575684, 2.5455706119537354, 1.5862510204315186, -3.8473317623138428, -4.400720119476318, -3.882986545562744], [-1.6694806814193726, -3.518665075302124, -4.235839366912842, 5.816427230834961, 3.0280282497406006, -3.8586599826812744, -4.636715888977051, -4.142207145690918], [-2.112765312194824, -2.891268014907837, 0.4969918131828308, -0.5831338763237, -1.010942816734314, 1.611917495727539, -1.5870646238327026, -0.4582024812698364], [-2.8338935375213623, -3.8586843013763428, 0.319186806678772, 1.0324227809906006, -0.6225485801696777, 0.3607490360736847, -1.1220147609710693, -0.8896934986114502], [-5.33017110824585, -6.620067596435547, 0.8996421098709106, -0.005940183997154236, -0.5416905879974365, 1.5630141496658325, 0.6854203939437866, 2.914039134979248], [5.6892008781433105, 6.020395755767822, -5.115986347198486, -0.559792160987854, -0.1211191713809967, -5.472050189971924, -7.843398571014404, -5.876570701599121], [4.319413661956787, 4.370438098907471, -3.798590660095215, -0.6438593864440918, -0.11617644131183624, -3.96138858795166, -5.727781295776367, -4.416684627532959], [-0.7314484119415283, -1.3419066667556763, -2.011932611465454, -1.0356051921844482, 1.374414086341858, 0.7174462676048279, -1.8366934061050415, 1.398103952407837], [-4.215305328369141, -5.13655948638916, -0.008642498403787613, -1.6327987909317017, -0.7539522647857666, 3.7033791542053223, -0.6590942740440369, 3.1559383869171143], [-2.6109535694122314, -4.322391033172607, -3.8789472579956055, 6.397410869598389, 3.057377338409424, -3.4754934310913086, -4.329626560211182, -3.5142321586608887], [-2.6610093116760254, -3.613027572631836, -0.6543611288070679, -0.45382076501846313, -0.031194815412163734, 2.1045186519622803, -1.1946488618850708, 1.3881516456604004], [1.632560133934021, 1.4180728197097778, -2.2601797580718994, 0.5275496244430542, 0.6821051239967346, -2.162299871444702, -3.259082078933716, -2.350816249847412], [1.7788270711898804, 1.8111841678619385, -3.6286916732788086, -0.04769446700811386, 1.5332286357879639, -1.9140571355819702, -4.172264099121094, -1.6863408088684082]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

Continuing the same predetermined inputs.

```execute
{"networks":["source"],"inputs":"/work/batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.241377353668213, 6.060991287231445, -5.130375862121582, -0.6989226937294006, 0.1343650221824646, -5.099717617034912, -7.940808296203613, -5.438192844390869], [4.455252170562744, 4.9412455558776855, -4.285895347595215, -0.600236177444458, 0.1074240505695343, -4.284205913543701, -6.55302095413208, -4.698807716369629], [0.44174259901046753, 0.549307644367218, -2.2486109733581543, -0.5863253474235535, 1.2399097681045532, -0.21097230911254883, -2.7894160747528076, -0.5588326454162598], [-0.7374090552330017, -0.9669108390808105, -2.578953266143799, 0.9286882877349854, 2.3622055053710938, -0.1207151785492897, -3.242494821548462, -0.5079948306083679], [1.395241379737854, 1.0177844762802124, -3.967942476272583, 2.6971254348754883, 2.1787264347076416, -3.5348293781280518, -4.877152442932129, -3.5681827068328857], [-1.1092280149459839, -2.0340936183929443, -1.208158254623413, 0.01157824695110321, 0.36493805050849915, 0.8114752173423767, -2.977241039276123, -1.1045022010803223], [2.8201651573181152, 3.084846019744873, -3.300311803817749, -0.8723825812339783, 0.45649823546409607, -2.2810184955596924, -4.815291404724121, -2.9983315467834473], [1.4359074831008911, 1.9026658535003662, -2.65793776512146, -0.7284308671951294, 0.8825312852859497, -1.2374531030654907, -3.5463974475860596, -1.4407615661621094], [2.8967061042785645, 2.8443703651428223, -2.142624616622925, -0.4918135404586792, -0.3597107529640198, -2.8696188926696777, -3.6510658264160156, -3.033395767211914], [2.6940605640411377, 2.4855830669403076, -1.7118151187896729, -1.1352819204330444, -0.7038981318473816, -2.3832545280456543, -2.950427293777466, -2.6495134830474854], [-3.1944947242736816, -4.368669509887695, 1.7281862497329712, -1.5657100677490234, -2.287428379058838, 0.5705437660217285, 2.6558971405029297, 1.4868100881576538], [1.1762008666992188, 0.40357527136802673, -0.6368849277496338, -1.0491001605987549, -1.2475090026855469, -2.1672422885894775, -1.1858071088790894, -2.4067273139953613], [-1.1835973262786865, -2.656034469604492, -2.2933385372161865, 3.1868677139282227, 1.4247291088104248, -2.3406834602355957, -2.5445010662078857, -2.8664426803588867], [-3.4005067348480225, -4.378956317901611, 0.5828304290771484, -0.45634913444519043, -1.0602390766143799, 1.9354323148727417, 0.31758907437324524, 1.5255706310272217], [-2.481367349624634, -3.5627951622009277, 1.152992844581604, -1.456777811050415, -1.7673249244689941, 0.41673484444618225, 2.1136581897735596, 1.2172088623046875], [-2.227128267288208, -3.2078030109405518, 0.8101543188095093, -0.5049092769622803, -1.5030574798583984, -0.37355154752731323, 1.5313465595245361, -0.013813966885209084]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

Now measuring the fixed bust-view illustrations.

```execute
{"networks":["source"],"inputs":"/work/batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.335668563842773, 4.086483001708984, -4.549077033996582, 0.1878545582294464, 0.5452423691749573, -4.311333179473877, -5.9492926597595215, -4.73965311050415], [2.889277696609497, 2.5164635181427, -3.0505199432373047, -0.26929184794425964, 0.40594854950904846, -2.6076197624206543, -3.831808090209961, -2.990499496459961], [-2.2673614025115967, -3.0336568355560303, -0.8262461423873901, -0.03548765927553177, 0.592974841594696, 0.7365413308143616, -0.5711913108825684, 1.4903029203414917], [-0.0727386400103569, -0.5917410850524902, -3.0514943599700928, -0.0011816173791885376, 1.7810242176055908, 0.35078078508377075, -3.623934745788574, -0.4228004217147827], [-1.1481479406356812, -3.0011351108551025, -4.474236488342285, 5.442634582519531, 3.1637473106384277, -3.922835111618042, -4.533524513244629, -4.059536933898926], [-4.838678359985352, -6.033169746398926, 0.9139172434806824, 1.1096502542495728, -0.9763407707214355, 1.5358281135559082, 0.3658432364463806, 0.5141472816467285], [-1.4071013927459717, -2.0483078956604004, -1.4415981769561768, 1.8113330602645874, 1.0662308931350708, -1.0972495079040527, -1.6241854429244995, -0.9467387795448303], [-0.9776979684829712, -1.610105037689209, -1.5946149826049805, 0.21597787737846375, 1.1174074411392212, -0.4184781312942505, -1.1380866765975952, 0.5638859272003174], [3.388749599456787, 3.2933812141418457, -2.642421245574951, -0.5607814788818359, -0.31486308574676514, -3.1665453910827637, -4.369850158691406, -3.4209043979644775], [1.6324687004089355, 1.142970323562622, -0.5224881172180176, -1.8816298246383667, -1.3020403385162354, -1.216773271560669, -1.620587944984436, -1.760723352432251], [-3.013282299041748, -4.525765895843506, 1.2056230306625366, -3.077863931655884, -1.940675973892212, 1.836154818534851, 2.120542287826538, 3.239750623703003], [-3.3836171627044678, -4.161007881164551, -0.34909293055534363, -0.8007568120956421, -0.12120924890041351, 2.471384286880493, -0.670562744140625, 2.434324026107788], [-1.1638339757919312, -2.2242612838745117, -1.9744497537612915, 3.7642831802368164, 1.0547921657562256, -2.833120822906494, -3.1250550746917725, -3.4132585525512695], [-3.1987130641937256, -4.014527797698975, 1.8358306884765625, -0.6725590825080872, -2.02860689163208, 1.2984462976455688, 0.7873106598854065, 0.18893618881702423], [-1.2421648502349854, -1.8477094173431396, 1.14680016040802, -1.461303949356079, -1.8110771179199219, 0.12351558357477188, 0.27264663577079773, -0.20559915900230408], [-2.9073996543884277, -4.453146457672119, 1.283248782157898, -3.1269373893737793, -2.0041372776031494, 1.6642955541610718, 2.1672847270965576, 3.2002854347229004]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 14: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.9321446418762207, 3.2384111881256104, -2.9895215034484863, 0.5126802921295166, 0.40520554780960083, -3.428476095199585, -4.70125150680542, -3.440592050552368], [2.0351006984710693, 2.1948773860931396, -1.6941784620285034, -0.04803825169801712, -0.010628042742609978, -2.2475030422210693, -3.033135414123535, -2.235067844390869], [-5.542993545532227, -6.919604301452637, 3.7298688888549805, -2.337636947631836, -4.073538303375244, 1.7445217370986938, 3.6075520515441895, 2.0645508766174316], [-2.3914670944213867, -3.0818030834198, -0.9848783016204834, -0.6758742332458496, 0.5290248394012451, 2.1484358310699463, -1.5424432754516602, 1.392534852027893], [-2.5881714820861816, -4.301836967468262, -2.657461166381836, 5.171491622924805, 1.8134478330612183, -2.757648468017578, -3.2763147354125977, -3.4851315021514893], [-3.703855514526367, -4.73599910736084, 0.350635826587677, -1.9746003150939941, -1.111114501953125, 3.3943092823028564, -0.08056870102882385, 2.634934186935425], [-4.768312931060791, -5.79293966293335, 3.1496307849884033, -0.9939270615577698, -3.3419008255004883, 1.6046971082687378, 1.7524449825286865, 0.4481910467147827], [-4.62076473236084, -5.701619625091553, 2.440877676010132, -1.106620192527771, -2.4872190952301025, 1.4838911294937134, 2.1943416595458984, 1.800445795059204], [2.940814733505249, 3.1315667629241943, -2.83963680267334, -0.24265509843826294, 0.15944664180278778, -2.8570351600646973, -4.254187107086182, -2.9906184673309326], [2.103010654449463, 2.1712703704833984, -2.2684502601623535, -0.18166384100914001, 0.3415568172931671, -1.9998282194137573, -3.223118543624878, -2.1786699295043945], [-0.4943237602710724, -0.6816072463989258, -2.297276735305786, -0.07347150892019272, 1.7863231897354126, 0.045070115476846695, -2.394195079803467, 0.7033917903900146], [0.44570547342300415, 0.4137076735496521, -3.488589286804199, 0.6387600898742676, 2.235463857650757, -0.6901383399963379, -4.116954803466797, -1.1309887170791626], [-1.32234787940979, -2.262598991394043, -2.8127408027648926, 4.152730464935303, 2.183290481567383, -2.718502998352051, -3.23396897315979, -2.4572207927703857], [-1.4173393249511719, -2.0927603244781494, -0.845128059387207, 0.10335766524076462, 0.28206247091293335, 0.6202794909477234, -0.9402246475219727, 0.4706305265426636], [0.44724535942077637, 0.5191121697425842, -2.886359691619873, -0.16359353065490723, 1.7478175163269043, -0.6055615544319153, -3.3060734272003174, -0.28973767161369324], [0.5503684878349304, 0.6339262127876282, -3.0620899200439453, 0.07779203355312347, 1.8682360649108887, -0.8850132822990417, -3.4039907455444336, -0.35354459285736084]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 15: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.76956844329834, 4.137628555297852, -4.89248514175415, 0.20121881365776062, 1.1760610342025757, -3.953850507736206, -6.703469753265381, -4.13176965713501], [2.927971839904785, 2.989183187484741, -3.486539602279663, -0.1021152213215828, 0.682257890701294, -2.816171646118164, -4.86649751663208, -3.2633376121520996], [-2.390576124191284, -3.0492000579833984, -1.0031089782714844, -0.8687313795089722, 0.8451134562492371, 1.4414654970169067, -1.202394962310791, 1.8552000522613525], [1.0390617847442627, 0.7179102897644043, -2.1694798469543457, 1.7873400449752808, 0.7597821950912476, -2.9428374767303467, -3.5992283821105957, -3.257315158843994], [0.7173313498497009, -0.32218119502067566, -4.219583511352539, 4.3259196281433105, 2.2819900512695312, -4.551478862762451, -5.190474033355713, -4.69224214553833], [-2.47007155418396, -3.16947340965271, 1.1052350997924805, -0.6804666519165039, -1.3708105087280273, 1.5994606018066406, -1.0152201652526855, -0.27593541145324707], [0.577114462852478, 0.5445693135261536, -1.101032018661499, 0.26933974027633667, 0.19493503868579865, -1.25430166721344, -2.5848867893218994, -1.764647126197815], [-1.3088325262069702, -1.580824375152588, -2.1453933715820312, 0.024873364716768265, 1.830641269683838, 0.2956775724887848, -2.3925483226776123, 0.9766524434089661], [2.1101691722869873, 2.234100103378296, -2.201324462890625, 0.9175950884819031, 0.4044244587421417, -2.994446039199829, -3.630872964859009, -2.8544793128967285], [2.02526593208313, 2.106173038482666, -2.1060092449188232, 0.5716540217399597, 0.3690178692340851, -2.531160593032837, -3.272812843322754, -2.509653329849243], [1.1699715852737427, 0.984740674495697, -2.223564386367798, -0.04569074511528015, 0.8635490536689758, -1.046609878540039, -2.757291078567505, -1.3643958568572998], [-3.920258045196533, -4.771878719329834, -0.03201097995042801, -1.1561733484268188, -0.6687350273132324, 3.347658157348633, -0.8578002452850342, 2.6884989738464355], [-2.4598894119262695, -4.3737101554870605, -4.148486614227295, 6.974191188812256, 3.118645668029785, -3.9891481399536133, -4.7277727127075195, -4.169693470001221], [-4.213425159454346, -5.286759376525879, 0.17299990355968475, -0.7120687365531921, -0.7158221006393433, 3.1660943031311035, -0.6988455057144165, 2.360069751739502], [1.5554732084274292, 1.3677992820739746, -2.2368688583374023, 0.46707552671432495, 0.6860918998718262, -1.8457812070846558, -3.1699047088623047, -2.291461706161499], [3.0817511081695557, 2.879120111465454, -3.6519999504089355, -0.24795293807983398, 0.681864857673645, -2.8006505966186523, -4.600671768188477, -3.227386474609375]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 16: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.148080825805664, 4.668615818023682, -4.748542785644531, 0.03995934873819351, 0.741172194480896, -4.298079490661621, -6.785075664520264, -4.5859808921813965], [3.4534499645233154, 3.721000909805298, -4.063264846801758, -0.1709740161895752, 0.7135432362556458, -3.3668243885040283, -5.654334545135498, -3.7462570667266846], [-1.0515060424804688, -1.5684281587600708, -1.4319279193878174, -1.2755568027496338, 0.9965876936912537, 0.96767657995224, -1.4332715272903442, 1.6288501024246216], [-0.021616671234369278, -0.30091166496276855, -3.8305866718292236, 1.0406246185302734, 2.8971781730651855, -0.7217534184455872, -4.537452220916748, -1.1448155641555786], [-0.14352938532829285, -0.9197709560394287, -3.7676730155944824, 4.013113498687744, 2.5803585052490234, -3.5286574363708496, -4.356191158294678, -3.2185518741607666], [-3.898240089416504, -4.945653915405273, 0.39331257343292236, -0.10464418679475784, -0.5562980771064758, 2.880296468734741, -1.5011391639709473, 0.8806508183479309], [1.5845458507537842, 1.7720708847045898, -1.8723994493484497, -0.026967070996761322, 0.4233643412590027, -1.8555152416229248, -3.0180187225341797, -1.8114383220672607], [0.6755140423774719, 0.9039443135261536, -2.4716193675994873, -0.27944329380989075, 1.304214596748352, -0.907820999622345, -3.1327106952667236, -0.5801986455917358], [3.0354413986206055, 2.4869487285614014, -2.1215248107910156, -1.4671934843063354, -0.5966742038726807, -2.3218162059783936, -3.2025492191314697, -2.4703657627105713], [2.167539358139038, 1.4264421463012695, -1.2715991735458374, -1.7583423852920532, -0.8123000264167786, -1.405003547668457, -1.8453328609466553, -1.5804009437561035], [-3.2080492973327637, -4.555582046508789, 1.2890061140060425, -2.4993200302124023, -1.9071849584579468, 1.6136088371276855, 2.1874167919158936, 3.06038761138916], [1.7591420412063599, 1.3240711688995361, -1.9013971090316772, 0.6629987359046936, 0.1555529534816742, -2.788728713989258, -2.9061243534088135, -3.03466534614563], [-0.06150784343481064, -1.5703682899475098, -3.921854257583618, 4.250009536743164, 2.355071544647217, -4.024980545043945, -4.201549053192139, -4.217713356018066], [-4.602820873260498, -5.806202411651611, 0.2392394095659256, -0.4234210252761841, -0.7475508451461792, 3.305148124694824, -0.7680789232254028, 2.225752830505371], [-2.632664680480957, -3.9413928985595703, 0.7409334182739258, -2.508776903152466, -1.3709017038345337, 1.569057583808899, 1.6243098974227905, 3.0029354095458984], [-2.4099249839782715, -3.476090908050537, 0.05807257816195488, -1.5741112232208252, -0.45722848176956177, 1.1285792589187622, 0.7255064249038696, 2.6569738388061523]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 17: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.8363163471221924, 2.607107162475586, -3.0751898288726807, 0.20933905243873596, 0.5387834906578064, -3.06840443611145, -4.0286641120910645, -3.0234968662261963], [2.363070249557495, 2.0574593544006348, -2.243234634399414, -0.46892285346984863, 0.1474515050649643, -2.0939667224884033, -2.9492154121398926, -2.185241460800171], [-3.4809257984161377, -4.803528785705566, 1.4225434064865112, -1.7740418910980225, -1.8632795810699463, 1.2158496379852295, 2.2689082622528076, 2.581989049911499], [-0.310080885887146, -0.947623610496521, -2.7615058422088623, -0.8289187550544739, 1.3569750785827637, 1.016670823097229, -3.0546183586120605, 0.24467448890209198], [-1.7267993688583374, -3.8612747192382812, -4.081127166748047, 5.179471492767334, 3.0292868614196777, -3.3648056983947754, -4.035013675689697, -3.815121650695801], [-4.4318766593933105, -5.534094333648682, 1.082850456237793, 0.21904468536376953, -1.0185478925704956, 2.0025887489318848, 0.27613574266433716, 0.9639948606491089], [-3.303945302963257, -4.408817768096924, 0.301295667886734, 0.32148197293281555, -0.3771962523460388, 0.8618757128715515, 0.274591326713562, 1.131713628768921], [-2.7723731994628906, -3.9158377647399902, 0.6181313395500183, -0.9637247920036316, -0.960369884967804, 0.7239493727684021, 1.3451461791992188, 1.7990334033966064], [3.448636293411255, 3.391211748123169, -2.5506982803344727, -0.7829136848449707, -0.478232741355896, -3.1958518028259277, -4.379377365112305, -3.391026496887207], [2.1188766956329346, 1.690752387046814, -0.9779212474822998, -1.7844511270523071, -1.1163275241851807, -1.6661269664764404, -2.1655707359313965, -2.0397510528564453], [-3.9579334259033203, -5.498553276062012, 1.782203197479248, -3.2840895652770996, -2.5786337852478027, 2.2580811977386475, 2.6767165660858154, 3.3945820331573486], [-4.147953033447266, -5.094894886016846, 0.13114683330059052, -1.505288004875183, -0.7199563384056091, 3.3086960315704346, -0.20428642630577087, 3.13396954536438], [-0.0774284228682518, -1.3198227882385254, -2.989527940750122, 3.9056825637817383, 1.5899882316589355, -3.7721760272979736, -3.799725294113159, -4.104739189147949], [-2.6500370502471924, -3.4186439514160156, 0.17177367210388184, 0.3544897437095642, -0.4272964596748352, 0.9129937291145325, -0.34679532051086426, 0.38278940320014954], [-2.510952949523926, -3.2245070934295654, 1.9995195865631104, -1.6249728202819824, -2.396101236343384, 0.7142311930656433, 1.1892017126083374, 0.5328492522239685], [-3.3018248081207275, -4.670192241668701, 1.2305554151535034, -2.5682849884033203, -1.7414329051971436, 1.751168131828308, 1.971112847328186, 3.118994951248169]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 18: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1784751415252686, 3.155911445617676, -2.9255855083465576, -0.27810126543045044, 0.0866159126162529, -3.0105204582214355, -4.325084686279297, -3.2616772651672363], [2.0934109687805176, 1.869948148727417, -1.713265299797058, -0.3767669200897217, -0.10189025104045868, -1.9716161489486694, -2.6494996547698975, -2.189356803894043], [-2.7731194496154785, -3.6767873764038086, 0.5196037292480469, -1.123271107673645, -0.6753678321838379, 1.1914411783218384, 0.6776394844055176, 2.12646222114563], [-2.4357786178588867, -3.1724658012390137, -0.5356414318084717, -1.2497475147247314, -0.10762934386730194, 2.4119670391082764, -0.8386883735656738, 1.8328865766525269], [-0.283479779958725, -1.4715794324874878, -4.034159183502197, 5.116376876831055, 2.408815860748291, -4.418176174163818, -4.7951273918151855, -4.450539588928223], [-3.579359531402588, -4.653425216674805, -0.07404203712940216, -1.9627141952514648, -0.7510087490081787, 3.404419422149658, -0.34423160552978516, 2.8393666744232178], [-0.7226898074150085, -1.132102131843567, -0.2521500587463379, 0.6708488464355469, -0.36942410469055176, -1.2066638469696045, -1.1631613969802856, -1.5851194858551025], [-1.3169548511505127, -1.924911379814148, -0.7337170243263245, -0.32818183302879333, 0.4848347008228302, 0.023191845044493675, -0.5515657067298889, 1.2177128791809082], [1.5213332176208496, 1.8767467737197876, -1.7797505855560303, 0.4949168562889099, 0.4240938425064087, -2.0557448863983154, -2.85648512840271, -1.848861575126648], [1.0783990621566772, 1.2420986890792847, -0.9816019535064697, 0.034544721245765686, 0.08336213231086731, -1.4186700582504272, -1.8847980499267578, -1.1301411390304565], [-3.0140111446380615, -3.904240369796753, 0.992744505405426, -0.9111653566360474, -0.9812195301055908, 1.038883090019226, 1.0717437267303467, 2.0940186977386475], [0.08306055516004562, -0.011713573709130287, -3.292998790740967, 0.31464818120002747, 2.1760644912719727, -0.14711323380470276, -3.8236422538757324, -0.6092664003372192], [-3.1644725799560547, -4.715652942657471, -2.356149196624756, 4.7723565101623535, 1.9699492454528809, -1.9216787815093994, -2.684720516204834, -2.3698270320892334], [-2.3260931968688965, -3.060620069503784, -0.3586372137069702, -0.33868685364723206, -0.13705439865589142, 1.5863933563232422, -0.6148145198822021, 1.4052164554595947], [-2.5105464458465576, -3.3568217754364014, 0.3967288136482239, -0.9312365651130676, -0.4821563959121704, 1.0537632703781128, 0.5413210391998291, 2.0557236671447754], [-2.1725025177001953, -2.8511927127838135, -0.12133671343326569, 0.09644733369350433, 0.06116321682929993, 0.442053884267807, -0.055678751319646835, 1.0715291500091553]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 19: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.3788251876831055, 4.764585971832275, -4.869473934173584, 0.24457690119743347, 0.7406057715415955, -4.617023944854736, -6.93189001083374, -4.757691383361816], [3.2112083435058594, 3.206221342086792, -2.90824818611145, -0.6620140075683594, 0.007239380851387978, -2.8791003227233887, -4.384433746337891, -3.2143359184265137], [-2.1566498279571533, -2.981311798095703, -0.2696899175643921, -1.8386788368225098, -0.1991807371377945, 1.9907195568084717, -0.4187459349632263, 1.8265732526779175], [1.4067360162734985, 0.9284482598304749, -2.821845769882202, 2.347151517868042, 1.042617917060852, -3.878436326980591, -4.141183853149414, -3.9392735958099365], [-0.3996273875236511, -1.9220465421676636, -4.720428943634033, 4.9076457023620605, 3.057227611541748, -3.7637438774108887, -5.240034103393555, -4.24485445022583], [-3.1394407749176025, -3.9802520275115967, 1.449677586555481, -0.984734833240509, -1.7381787300109863, 2.324237823486328, -0.6891946792602539, 0.1948101818561554], [0.7996906042098999, 0.5790112614631653, -1.0645899772644043, -0.4437534213066101, -0.049478814005851746, -0.727031409740448, -2.6186091899871826, -1.7795387506484985], [-0.8907133936882019, -1.2820508480072021, -1.6220868825912476, -0.664803683757782, 1.0948108434677124, 0.7075629234313965, -2.019951105117798, 0.43406346440315247], [3.3077752590179443, 3.5034351348876953, -3.0274832248687744, 0.16282902657985687, 0.09916998445987701, -3.505065441131592, -4.8151373863220215, -3.6147665977478027], [2.7241320610046387, 2.7431366443634033, -2.5888864994049072, 0.2471078336238861, 0.20427002012729645, -2.9526796340942383, -4.002021789550781, -3.12357497215271], [-1.6004810333251953, -1.9861907958984375, -1.6346652507781982, 0.6832164525985718, 1.4043954610824585, 0.22305388748645782, -1.838616967201233, 0.4226090610027313], [-4.505703926086426, -5.530961036682129, 0.25664079189300537, -1.8314732313156128, -1.1638270616531372, 4.115764617919922, -0.6703746318817139, 3.1267459392547607], [-2.2545969486236572, -4.110337734222412, -4.254403591156006, 6.683894157409668, 3.2228050231933594, -3.984504222869873, -4.7023539543151855, -4.055657863616943], [-4.038997650146484, -5.159210681915283, -0.06343396008014679, -1.4494686126708984, -0.6900217533111572, 3.486581802368164, -0.6301690936088562, 2.8810923099517822], [-0.831569492816925, -1.2981314659118652, -1.594901204109192, 2.097696542739868, 1.1240053176879883, -1.5217338800430298, -2.1568803787231445, -1.5486401319503784], [0.5974528193473816, 0.29407989978790283, -2.783663511276245, 0.5702441334724426, 1.6486880779266357, -1.3282966613769531, -2.99711537361145, -1.135270118713379]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 20: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1422922611236572, 3.947331428527832, -3.753077507019043, 0.1947210133075714, 0.6798888444900513, -3.612905502319336, -5.649999618530273, -3.5543744564056396], [2.5234861373901367, 3.092595338821411, -3.085114002227783, 0.04249192774295807, 0.6238812208175659, -2.82197904586792, -4.601545810699463, -2.760861873626709], [-3.812627077102661, -5.010568141937256, 1.8628966808319092, -2.208853244781494, -1.9981825351715088, 1.785862922668457, 1.8138234615325928, 2.5368616580963135], [-0.8068916201591492, -1.1194627285003662, -2.8856375217437744, 0.42468196153640747, 2.4380552768707275, 0.29656967520713806, -3.425402879714966, -0.2378091812133789], [-0.9399403929710388, -2.3451361656188965, -3.5599586963653564, 4.24326229095459, 2.5223782062530518, -3.265683889389038, -3.7716779708862305, -3.3830249309539795], [-2.842806816101074, -3.7173240184783936, 0.5848495960235596, -1.6453806161880493, -1.1495914459228516, 2.7609305381774902, -1.4221382141113281, 0.513716459274292], [-1.6451420783996582, -2.1219193935394287, 0.8244816660881042, -1.43990159034729, -1.183815598487854, 0.8337382078170776, -0.49231117963790894, 0.05585193634033203], [-2.903569459915161, -3.670625925064087, 0.43749216198921204, -1.186768651008606, -0.43928593397140503, 1.749402403831482, 0.2160291075706482, 2.134549856185913], [3.191265106201172, 2.7967848777770996, -2.410421133041382, -1.2365236282348633, -0.4049520492553711, -2.590622663497925, -3.611821174621582, -2.668461322784424], [2.496488094329834, 1.9282705783843994, -1.5627912282943726, -1.6808372735977173, -0.763421893119812, -1.7551522254943848, -2.3242452144622803, -1.9845309257507324], [-3.1760830879211426, -4.560585021972656, 0.8093300461769104, -2.420140504837036, -1.368089199066162, 1.7347517013549805, 1.7047678232192993, 3.3846821784973145], [-0.5902872085571289, -1.2043414115905762, -0.04615936800837517, 0.6576330065727234, -0.7463107109069824, -1.8678314685821533, -0.7686998844146729, -1.8492172956466675], [-1.8803777694702148, -3.6423213481903076, -3.649871826171875, 5.322814464569092, 2.6911680698394775, -3.438339948654175, -3.7965948581695557, -3.563150644302368], [-4.037469387054443, -5.074713230133057, 0.8351024389266968, -0.6062069535255432, -1.2123582363128662, 2.5729265213012695, 0.13263356685638428, 1.9191789627075195], [-2.3687632083892822, -3.542895793914795, 0.06659834086894989, -2.241276264190674, -0.6535383462905884, 1.6856770515441895, 0.8279880881309509, 2.879581928253174], [-2.487544298171997, -3.489504814147949, 0.04950706288218498, -1.1748360395431519, -0.28278565406799316, 0.7280071973800659, 0.6700541377067566, 2.5735106468200684]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 21: Astra

Now measuring the fixed sitting-view illustrations.

```execute
{"networks":["source"],"inputs":"/work/batch_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.2959277629852295, 3.3554017543792725, -3.488253116607666, 0.023091718554496765, 0.4530050456523895, -3.38461971282959, -4.796488285064697, -3.385867118835449], [2.268808126449585, 1.8963210582733154, -2.299422264099121, -0.6441388130187988, 0.2624971568584442, -1.8938562870025635, -2.8873016834259033, -1.7985323667526245], [-3.5522031784057617, -4.601602077484131, 1.1340736150741577, -1.389884114265442, -1.19089674949646, 1.4451935291290283, 1.5347813367843628, 2.9300074577331543], [0.5554144978523254, 0.13282492756843567, -3.103356122970581, -0.6580195426940918, 1.4224239587783813, 0.052148476243019104, -3.2408859729766846, -0.4904150366783142], [-3.5799436569213867, -5.317933082580566, -2.8709466457366943, 6.113051891326904, 2.2680611610412598, -2.919799566268921, -3.0895442962646484, -3.2089836597442627], [-5.44034481048584, -6.558166980743408, 2.306586980819702, -0.6056063771247864, -2.137591600418091, 2.08016300201416, 1.6910603046417236, 2.0364692211151123], [-2.5147318840026855, -3.1006619930267334, 0.8296121954917908, -0.38523778319358826, -0.6865274906158447, 0.4072478711605072, 0.6507405042648315, 1.4817771911621094], [-2.8848073482513428, -3.769488573074341, 0.241302028298378, -1.0104731321334839, -0.36563339829444885, 1.217577576637268, 0.7046402096748352, 2.6857845783233643], [1.3339247703552246, 1.3986533880233765, -1.0237181186676025, 0.17862126231193542, -0.16520953178405762, -1.9204787015914917, -2.4441139698028564, -2.0607552528381348], [0.8713711500167847, 0.81214439868927, -0.5297921299934387, -0.23246389627456665, -0.45194903016090393, -1.2293206453323364, -1.8576751947402954, -1.7514299154281616], [-5.496764183044434, -7.319336414337158, 4.419729709625244, -4.4738359451293945, -5.554906368255615, 2.2742414474487305, 4.867026329040527, 2.5894577503204346], [-3.59409761428833, -4.365083694458008, -0.04470362886786461, -0.40698355436325073, -0.20518556237220764, 2.138840913772583, -0.2773358225822449, 2.3185465335845947], [-4.9222283363342285, -6.451841831207275, -0.12873129546642303, 4.2349724769592285, -0.03809763491153717, -0.4394398033618927, -1.6740766763687134, -2.025989055633545], [-4.424389839172363, -5.349300861358643, 1.6612327098846436, 0.3210706114768982, -1.6658785343170166, 1.9376057386398315, 0.3795175552368164, 0.5313555598258972], [-5.492190837860107, -6.7379679679870605, 4.259793281555176, -2.608476400375366, -4.679827690124512, 2.3526318073272705, 3.003877878189087, 1.2806932926177979], [-4.936688423156738, -6.173340320587158, 3.2668824195861816, -2.6360878944396973, -3.831315040588379, 2.231900453567505, 2.9422152042388916, 1.9831366539001465]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 22: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1608102321624756, 3.373453378677368, -3.086270332336426, 0.08643057942390442, 0.22182774543762207, -3.3314647674560547, -4.6834306716918945, -3.5040202140808105], [2.0686492919921875, 1.972702980041504, -2.00249981880188, -0.15335872769355774, 0.14588183164596558, -2.0076239109039307, -2.953460216522217, -2.335069417953491], [-4.053176403045654, -4.888705730438232, 2.0248305797576904, -1.1410317420959473, -2.0269503593444824, 1.4163126945495605, 1.8385930061340332, 1.982661485671997], [0.12347843497991562, -0.15849316120147705, -1.8471683263778687, -0.3821035921573639, 0.9547073245048523, 0.19401007890701294, -2.3071677684783936, -0.27863258123397827], [-2.0205070972442627, -3.4165828227996826, -2.8335068225860596, 5.23360013961792, 1.8909425735473633, -3.1188793182373047, -3.640983819961548, -3.6244914531707764], [-2.291489839553833, -2.962655782699585, -0.5420316457748413, -1.3614345788955688, -0.08088918030261993, 2.373415946960449, -0.8430591225624084, 1.8370970487594604], [-2.4562597274780273, -2.938779354095459, 1.3579199314117432, 0.1420910656452179, -1.5176970958709717, 0.07166320085525513, 0.21537181735038757, -0.4324251413345337], [-2.8866748809814453, -3.4977657794952393, 0.7172493934631348, -0.406222939491272, -0.610083818435669, 0.9264463186264038, 0.6161317825317383, 1.7387819290161133], [2.5634264945983887, 2.787069082260132, -2.7297816276550293, -0.17604103684425354, 0.31119823455810547, -2.5388998985290527, -3.8874409198760986, -2.5842554569244385], [1.2777067422866821, 1.2716732025146484, -1.770321249961853, -0.05256659537553787, 0.5164089798927307, -1.285121202468872, -2.354192018508911, -1.2828868627548218], [-2.3402345180511475, -2.9140849113464355, 0.18897223472595215, -0.1648561656475067, -0.2323278933763504, 1.076245665550232, -0.012969471514225006, 1.3088068962097168], [0.5319091081619263, 0.6084126234054565, -3.1831579208374023, 0.24059703946113586, 1.897586464881897, -0.53354412317276, -3.7014708518981934, -0.8011717796325684], [-2.1163997650146484, -3.257293462753296, -2.375389337539673, 4.332826137542725, 1.8490638732910156, -2.289231777191162, -2.7213077545166016, -2.3965511322021484], [-3.169456720352173, -3.973381280899048, -0.19947221875190735, -0.88053959608078, -0.380549818277359, 2.5497870445251465, -0.619602382183075, 2.3855583667755127], [-2.12365984916687, -2.681016206741333, -0.1258842498064041, -0.06567562371492386, 0.03976302593946457, 0.9725612998008728, -0.301381379365921, 1.1440523862838745], [-2.1351230144500732, -2.808955430984497, -0.4296923279762268, -0.9416349530220032, 0.008622227236628532, 1.7425884008407593, -0.49590155482292175, 1.871960163116455]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 23: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.6549317836761475, 4.041625022888184, -4.0780768394470215, 0.9325375556945801, 0.7102002501487732, -4.404746055603027, -6.059136867523193, -4.444253921508789], [2.107917070388794, 2.2244741916656494, -2.3567631244659424, 0.38007956743240356, 0.4420267939567566, -2.459313154220581, -3.6920669078826904, -2.6936392784118652], [-5.041756629943848, -6.108089923858643, 2.465940237045288, -1.5362852811813354, -2.579766035079956, 2.3443233966827393, 1.767878770828247, 2.158738851547241], [0.426550030708313, -0.06793897598981857, -2.1385622024536133, 2.3124799728393555, 0.9430762529373169, -2.798083782196045, -3.3364479541778564, -3.1433441638946533], [-3.2421836853027344, -5.128767490386963, -3.534742832183838, 6.305009365081787, 2.712862014770508, -2.7343428134918213, -4.3866658210754395, -3.454035758972168], [-3.965782403945923, -4.764552116394043, 1.5038875341415405, -0.19222265481948853, -1.4111403226852417, 2.425433397293091, -0.4782254695892334, 0.6264806389808655], [-4.256964206695557, -5.134068965911865, 1.960898995399475, 0.18903690576553345, -1.7899231910705566, 1.8030719757080078, 0.12239211052656174, 0.2822217643260956], [-5.2334303855896, -6.294577121734619, 2.1946651935577393, -0.9168239235877991, -2.091703414916992, 2.13486385345459, 1.5547138452529907, 2.318514823913574], [3.303997755050659, 3.502812385559082, -3.199753999710083, 0.34237098693847656, 0.2299191802740097, -3.6401803493499756, -4.917703151702881, -3.719555616378784], [2.2972569465637207, 2.3542187213897705, -2.2244060039520264, 0.045644454658031464, 0.1807304471731186, -2.38350248336792, -3.3409030437469482, -2.4773454666137695], [-2.668523073196411, -3.192070484161377, 0.15721666812896729, 0.25679582357406616, -0.03641758859157562, 0.7131941318511963, -0.23342260718345642, 1.0331048965454102], [-3.848931312561035, -4.688934326171875, -0.09883636236190796, -1.1274741888046265, -0.5816494822502136, 3.26422119140625, -0.8559688925743103, 2.6922996044158936], [-3.326181411743164, -4.9302449226379395, -2.7722175121307373, 6.229074954986572, 2.10439395904541, -3.0482442378997803, -3.415553331375122, -3.4103610515594482], [-4.6498589515686035, -5.877530097961426, 0.2970294952392578, -1.8743059635162354, -1.0793499946594238, 3.8862528800964355, -0.19204840064048767, 3.45308256149292], [-1.6271418333053589, -2.058509588241577, -0.36437952518463135, 1.6779630184173584, 0.24518798291683197, -0.8028228878974915, -1.2117986679077148, -0.9099155068397522], [-2.352557420730591, -3.0036094188690186, 0.5198603272438049, -0.749989926815033, -0.6157528162002563, 0.9687319397926331, 0.40869444608688354, 1.5802218914031982]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 24: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.377780914306641, 5.059406280517578, -4.818996429443359, -0.2330290675163269, 0.5441133975982666, -4.483181953430176, -7.096052646636963, -4.805312156677246], [3.951878786087036, 4.297824859619141, -4.260777473449707, -0.7117527723312378, 0.40038415789604187, -3.607783555984497, -6.141544342041016, -4.196277618408203], [-1.8401657342910767, -2.4925546646118164, 0.2543341815471649, -1.9740626811981201, -0.6213325262069702, 1.61492919921875, 0.1924595832824707, 1.8219040632247925], [1.8412326574325562, 2.3636136054992676, -4.339452743530273, 0.8876826167106628, 2.113067150115967, -2.447042226791382, -5.661156177520752, -2.758431911468506], [0.42402100563049316, -0.3246377110481262, -3.2743780612945557, 3.325735092163086, 1.909924030303955, -3.435436248779297, -4.008387088775635, -3.4289112091064453], [-4.596434593200684, -5.635931491851807, 0.32167303562164307, -0.8326196670532227, -0.6234179735183716, 3.6748876571655273, -1.1916418075561523, 2.1645419597625732], [0.31844255328178406, 0.2155318260192871, -0.1791422963142395, -1.3597127199172974, -0.6610589623451233, -0.2205839455127716, -1.2920684814453125, -0.6078304052352905], [-1.1121938228607178, -1.5418179035186768, -0.5647769570350647, -1.4116555452346802, 0.06924484670162201, 1.1603249311447144, -0.8136984705924988, 1.1248449087142944], [1.3480747938156128, 1.1861350536346436, -1.6581201553344727, 0.5829616189002991, 0.42068976163864136, -2.086458206176758, -2.2849502563476562, -1.948662281036377], [-0.3001825213432312, -0.768862783908844, -0.042638812214136124, -0.27859920263290405, -0.41290226578712463, -0.7068231701850891, -0.15202072262763977, -0.16391240060329437], [-4.136534690856934, -5.2879509925842285, 2.7403407096862793, -1.8621195554733276, -3.1484010219573975, 1.1412479877471924, 3.045459032058716, 1.7203929424285889], [-1.757142424583435, -2.400545358657837, -0.4105176627635956, 2.1455013751983643, 0.09751737117767334, -1.276308536529541, -1.0706350803375244, -1.5411474704742432], [-5.07612943649292, -6.405363082885742, 0.5819664597511292, 2.9313535690307617, -0.6479198336601257, 0.00682724267244339, -0.03520836681127548, -0.9455995559692383], [-4.653597354888916, -5.752644062042236, 0.7333083152770996, -0.39960217475891113, -1.1280066967010498, 2.9038238525390625, -0.012280255556106567, 2.10355281829834], [-4.011543273925781, -5.204110622406006, 2.6226935386657715, -1.9718365669250488, -3.0606489181518555, 1.1275817155838013, 3.0580782890319824, 1.8526763916015625], [-4.2253098487854, -5.397103786468506, 2.5605175495147705, -1.6707663536071777, -3.1295862197875977, 1.1059398651123047, 3.0413706302642822, 1.5394235849380493]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 25: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.2157797813415527, 3.2230165004730225, -3.789571523666382, 0.2420630156993866, 0.7294619679450989, -3.382758855819702, -4.938406944274902, -3.484851598739624], [3.478651285171509, 3.2131073474884033, -3.4594573974609375, -0.5700139403343201, 0.28835293650627136, -3.0848453044891357, -4.513022422790527, -3.344975233078003], [-3.724606513977051, -4.908567905426025, 0.8590706586837769, -1.4961525201797485, -1.035706877708435, 1.6672049760818481, 1.4311779737472534, 3.264197826385498], [1.1708911657333374, 0.9457065463066101, -3.520857572555542, 0.04190770164132118, 1.6917688846588135, -0.8840447664260864, -3.91028094291687, -1.39458429813385], [-2.721480369567871, -4.239692211151123, -2.6850554943084717, 5.020998001098633, 2.05090069770813, -2.557176351547241, -2.818912982940674, -2.831613302230835], [-5.178243637084961, -6.279763698577881, 1.5105443000793457, 0.5937471985816956, -1.4642902612686157, 1.691296100616455, 1.0171502828598022, 1.1972002983093262], [-3.234325647354126, -3.969935894012451, 0.47444912791252136, 0.07348159700632095, -0.2987866699695587, 0.7265729904174805, 0.48248547315597534, 1.7764630317687988], [-3.0090203285217285, -3.944392442703247, 0.6038669943809509, -1.0534720420837402, -0.8497614860534668, 1.173026204109192, 1.206028938293457, 2.405386447906494], [2.6478896141052246, 2.5345869064331055, -1.9008839130401611, -0.560859203338623, -0.39319008588790894, -2.560304880142212, -3.4778261184692383, -2.89878511428833], [0.9222076535224915, 0.5538972020149231, -0.5322587490081787, -0.633823037147522, -0.7287306189537048, -1.0878344774246216, -1.8891122341156006, -1.8950761556625366], [-4.196871757507324, -5.545236587524414, 3.0183372497558594, -3.342373847961426, -3.7594151496887207, 1.8817718029022217, 3.3728268146514893, 2.3586513996124268], [-3.9981184005737305, -4.832129955291748, -0.1348758488893509, -0.4069526195526123, -0.15888722240924835, 2.5137877464294434, -0.5456340312957764, 2.4451169967651367], [-3.6879498958587646, -5.227360725402832, -1.7034425735473633, 5.46803617477417, 1.164736032485962, -2.293463945388794, -2.888611078262329, -3.2710323333740234], [-4.8207173347473145, -5.846634387969971, 1.5133148431777954, 0.948478102684021, -1.49203622341156, 1.8966763019561768, 0.07614839822053909, 0.2930455207824707], [-3.197190761566162, -3.889784812927246, 2.5401742458343506, -1.4713349342346191, -2.7294273376464844, 1.2030805349349976, 1.385926604270935, 0.5416951179504395], [-4.09627628326416, -5.46185827255249, 2.703462600708008, -3.172443151473999, -3.3850131034851074, 1.8858317136764526, 3.095743417739868, 2.6086881160736084]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 65 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 26: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.258692502975464, 2.423389434814453, -2.2726943492889404, 0.5815155506134033, 0.31535983085632324, -2.8568687438964844, -3.620076894760132, -2.8664932250976562], [1.935648798942566, 1.904706597328186, -1.8929877281188965, 0.3033578097820282, 0.22278907895088196, -2.2647924423217773, -2.9739651679992676, -2.4950828552246094], [-2.635011911392212, -3.222020149230957, 1.400164008140564, -0.7216529250144958, -1.4418333768844604, 1.2140542268753052, 0.6673943996429443, 0.6877235770225525], [-1.0804935693740845, -1.5758817195892334, -1.0336302518844604, -0.8068481683731079, 0.3974854350090027, 1.3027408123016357, -1.4507173299789429, 0.6979131102561951], [-1.3392744064331055, -2.661203384399414, -2.9143288135528564, 4.544619083404541, 1.8083895444869995, -2.921307325363159, -3.7898848056793213, -3.6072115898132324], [-2.974440336227417, -3.8283321857452393, -0.08328157663345337, -1.608306646347046, -0.5606107711791992, 2.8158016204833984, -0.3846205472946167, 2.302927255630493], [-1.5044597387313843, -2.0100913047790527, 1.0080090761184692, -0.3236425817012787, -1.3033206462860107, 0.312944233417511, -0.3742649555206299, -0.6844534873962402], [-2.2996208667755127, -2.8402020931243896, 0.7185676693916321, -0.5261558890342712, -0.8485198616981506, 1.316717505455017, 0.09281433373689651, 0.8083885908126831], [2.3953323364257812, 2.6447720527648926, -2.7032713890075684, 0.21195071935653687, 0.45164018869400024, -2.619872808456421, -3.8348536491394043, -2.592489242553711], [1.4341762065887451, 1.5682696104049683, -1.7822917699813843, 0.03860405087471008, 0.4462919235229492, -1.5678414106369019, -2.501171350479126, -1.4544578790664673], [-3.0112369060516357, -3.5452516078948975, 0.16469788551330566, 0.4150547385215759, 0.03640197589993477, 0.847869873046875, -0.15130862593650818, 1.3657358884811401], [0.9723250269889832, 1.1905068159103394, -3.858926296234131, 0.6263082027435303, 2.252859592437744, -1.193834900856018, -4.558797836303711, -1.508184552192688], [-2.767345666885376, -3.735862970352173, -1.775604248046875, 4.376796245574951, 1.547203540802002, -2.0806620121002197, -2.3356833457946777, -2.0688834190368652], [-2.7999680042266846, -3.5886800289154053, -0.3487875461578369, -0.7599359154701233, -0.22868038713932037, 2.215972661972046, -0.6389732360839844, 2.131542921066284], [-2.5860512256622314, -3.082348585128784, -0.27986276149749756, 0.5601112246513367, 0.40935519337654114, 0.5978006720542908, -0.5618304014205933, 1.0635992288589478], [-2.619642734527588, -3.2888357639312744, -0.04272494092583656, -0.7172940373420715, -0.08669622242450714, 1.3714333772659302, -0.0411803312599659, 2.1881370544433594]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 64 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 27: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.940497636795044, 4.376677989959717, -4.2960381507873535, 0.09337564557790756, 0.5907239317893982, -4.097989082336426, -6.300971031188965, -4.45552396774292], [2.3244032859802246, 2.1709322929382324, -3.0946550369262695, -0.05107634514570236, 0.7221202254295349, -2.1272308826446533, -4.57091760635376, -3.0514845848083496], [-2.7639267444610596, -3.338165521621704, 0.6103577613830566, -1.2984341382980347, -0.5538278222084045, 1.4992929697036743, 0.24289080500602722, 2.1212329864501953], [0.022719472646713257, -0.303230881690979, -1.520256757736206, 1.8963608741760254, 0.6888282299041748, -1.912000060081482, -2.8407363891601562, -2.4288034439086914], [-1.837381362915039, -3.4488868713378906, -3.7603542804718018, 5.983673572540283, 2.6262013912200928, -3.575282573699951, -4.571933746337891, -4.0063676834106445], [-3.877920389175415, -4.623294353485107, 1.9816197156906128, -0.6346158981323242, -1.860246181488037, 2.3291382789611816, -0.16037395596504211, 0.5541742444038391], [-0.7263613343238831, -0.834993839263916, 0.25840842723846436, -0.043288454413414, -0.5858176946640015, -0.4238135814666748, -1.267561435699463, -0.7582210302352905], [-2.3553390502929688, -2.7828102111816406, -0.46114251017570496, -0.5525168180465698, 0.4342406690120697, 1.134611964225769, -0.7838518619537354, 1.74146568775177], [1.3216439485549927, 1.2553430795669556, -2.184913396835327, 1.5445748567581177, 0.803728461265564, -2.5711286067962646, -3.1242434978485107, -2.506911516189575], [1.449083685874939, 1.4362506866455078, -1.9670782089233398, 0.9768406748771667, 0.6093397736549377, -2.2165465354919434, -2.8773860931396484, -2.199777126312256], [-3.9574036598205566, -4.806221008300781, 1.273965835571289, 0.5994582772254944, -1.1344469785690308, 0.9453766345977783, 0.7515899538993835, 0.7333226203918457], [-4.017420768737793, -4.91739559173584, 0.041821353137493134, -1.082183837890625, -0.7499893307685852, 3.4079861640930176, -0.8897352814674377, 2.642827033996582], [-4.5237650871276855, -6.272485733032227, -2.3728246688842773, 6.666942119598389, 1.9132115840911865, -2.6098434925079346, -3.161984920501709, -3.2339022159576416], [-4.573293685913086, -5.740782260894775, 0.27290213108062744, -1.5519862174987793, -0.9592921733856201, 3.645005702972412, -0.27192461490631104, 3.228701114654541], [-4.188600063323975, -5.078507900238037, 1.066394567489624, 1.5604829788208008, -0.9624958634376526, 0.5746957659721375, 0.223890483379364, -0.09437071532011032], [-3.5781519412994385, -4.425283432006836, 0.6139250993728638, 0.4216192960739136, -0.6711515188217163, 1.2832984924316406, 0.14999300241470337, 0.9574074149131775]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 63 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 28: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.751068115234375, 5.30320405960083, -5.01587438583374, -0.017562851309776306, 0.47845131158828735, -4.955209255218506, -7.354332447052002, -5.186915874481201], [4.181750297546387, 4.4587860107421875, -4.324559688568115, -0.3139653205871582, 0.3731834590435028, -4.087087154388428, -6.214691638946533, -4.467763900756836], [-2.900540351867676, -3.6231000423431396, 0.3183304965496063, -0.6037613153457642, -0.3608717620372772, 1.365626335144043, 0.18664345145225525, 2.0345568656921387], [2.4800519943237305, 2.927217483520508, -4.600442409515381, 0.7857048511505127, 1.8404430150985718, -2.9369983673095703, -5.905542850494385, -3.225761890411377], [-0.22936880588531494, -0.8268000483512878, -2.520642042160034, 2.6667566299438477, 1.722021222114563, -2.2382543087005615, -3.090477228164673, -2.2162933349609375], [-3.799078941345215, -4.741694450378418, 0.08605767041444778, 0.6368614435195923, -0.3015742003917694, 1.8983877897262573, -0.7751563787460327, 1.0567704439163208], [-0.7896789908409119, -1.0356217622756958, -0.4618208706378937, 0.6384069919586182, 0.2162000983953476, -0.6128944754600525, -1.2357919216156006, -0.6499281525611877], [-1.577525019645691, -2.0568134784698486, -0.664601743221283, -0.2836204469203949, 0.4526035487651825, 0.73296719789505, -0.78034907579422, 1.1324692964553833], [1.7817974090576172, 1.3715505599975586, -1.8189711570739746, 0.05698270723223686, 0.15622419118881226, -2.143042802810669, -2.32365345954895, -2.2596256732940674], [0.42206719517707825, -0.179518461227417, -0.9308227300643921, 0.12044303119182587, -0.013599535450339317, -1.2641661167144775, -0.9837304353713989, -1.2645543813705444], [-4.462966442108154, -5.805334568023682, 2.351431369781494, -2.072770118713379, -2.844141960144043, 1.4985016584396362, 3.09525728225708, 2.6761391162872314], [-2.14180850982666, -2.9055824279785156, -0.32554399967193604, 2.0098013877868652, -0.07083460688591003, -1.1322946548461914, -0.5727057456970215, -1.339720368385315], [-3.020569086074829, -4.4592084884643555, -1.8391987085342407, 4.614627838134766, 1.2300103902816772, -2.3059234619140625, -2.217729330062866, -2.8424479961395264], [-4.382193088531494, -5.406374454498291, 1.2942010164260864, -0.815697968006134, -1.6726131439208984, 2.356928825378418, 0.9503788948059082, 2.0968899726867676], [-4.178132057189941, -5.387498378753662, 1.954436182975769, -1.665766716003418, -2.277695417404175, 1.3759417533874512, 2.58616042137146, 2.595602512359619], [-3.7516887187957764, -4.865855693817139, 1.6864769458770752, -1.4577009677886963, -2.0423388481140137, 1.1048275232315063, 2.422367811203003, 2.325063705444336]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 62 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 29: Astra

Now measuring the fixed side-body illustrations.

```execute
{"networks":["source"],"inputs":"/work/batch_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.899325132369995, 2.7329249382019043, -2.8645172119140625, 0.15462936460971832, 0.235174760222435, -3.1989336013793945, -3.851083993911743, -3.268850564956665], [2.073349714279175, 1.8947826623916626, -2.0438387393951416, 0.14309054613113403, 0.21143758296966553, -2.3993096351623535, -2.722242593765259, -2.4085521697998047], [-3.0540812015533447, -4.049978733062744, -0.38061094284057617, 1.6259186267852783, 0.2055642157793045, 0.06997134536504745, -0.38684794306755066, 0.08027540892362595], [1.391235589981079, 0.9472892880439758, -2.432570219039917, -0.5403125286102295, 0.6608615517616272, -0.8893187046051025, -2.653097152709961, -1.069878339767456], [-2.6588499546051025, -3.8773608207702637, -2.075826644897461, 4.098334789276123, 1.7268863916397095, -1.9680756330490112, -2.184495449066162, -2.030716896057129], [-4.376227855682373, -5.570175647735596, -0.15871793031692505, 2.5299901962280273, 0.1095060482621193, 0.23068390786647797, -0.4125578701496124, -0.20553100109100342], [-3.64204478263855, -4.653406143188477, -0.09300337731838226, 1.9512735605239868, 0.050517547875642776, 0.04554857313632965, -0.17915329337120056, 0.030796566978096962], [-3.6349616050720215, -4.677746295928955, 0.08864381909370422, 1.4254145622253418, -0.24126692116260529, 0.5237370133399963, 0.07654614001512527, 0.41595157980918884], [2.5701258182525635, 2.2335166931152344, -1.981484293937683, -1.1410281658172607, -0.3465293347835541, -1.9503816366195679, -2.9147849082946777, -2.1239001750946045], [1.8468163013458252, 1.4937962293624878, -1.416301965713501, -1.1207183599472046, -0.34178170561790466, -1.242950677871704, -2.076002597808838, -1.4297566413879395], [-3.7523305416107178, -4.4886369705200195, 1.3304555416107178, -0.38741984963417053, -1.3394418954849243, 1.9795143604278564, 0.5554739236831665, 1.1392481327056885], [-1.405786395072937, -2.0375330448150635, -1.837053894996643, 0.03972451388835907, 1.355970025062561, 0.556989848613739, -1.645402431488037, 1.2630561590194702], [-0.9761756658554077, -1.7248741388320923, -0.6098560690879822, 1.4199950695037842, 0.0956730917096138, -0.876525342464447, -1.400748372077942, -1.614137887954712], [-3.921215295791626, -4.744462966918945, 0.8622889518737793, -0.22454673051834106, -1.0545439720153809, 2.1906685829162598, 0.026892073452472687, 1.3910150527954102], [-3.0962793827056885, -3.874342679977417, 0.7413225173950195, 0.8997516632080078, -0.6734086275100708, 0.8889265656471252, -0.19631661474704742, -0.03743510693311691], [-4.116342067718506, -4.940377712249756, 1.3153423070907593, -0.7299251556396484, -1.4478919506072998, 2.4912493228912354, 0.4493906497955322, 1.5321745872497559]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 61 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 30: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.02878475189209, 3.9226021766662598, -3.4984772205352783, -0.46695613861083984, -0.09858637303113937, -3.8004183769226074, -5.191654205322266, -4.186243057250977], [2.7097890377044678, 2.510132074356079, -2.285224199295044, -0.3678668737411499, -0.10412672162055969, -2.5804123878479004, -3.3888182640075684, -2.8956072330474854], [-4.191795349121094, -5.000097751617432, 1.1599278450012207, 0.6751615405082703, -1.0316721200942993, 1.13582444190979, 0.6433684229850769, 0.8541222810745239], [-0.4882332384586334, -0.8787909150123596, -1.326310396194458, -0.4222039580345154, 0.5637223720550537, 0.6183673143386841, -1.7930963039398193, 0.23029349744319916], [-2.1971275806427, -3.6358721256256104, -2.314814567565918, 4.523965358734131, 1.5557684898376465, -2.405059337615967, -2.9630861282348633, -3.112475872039795], [-2.6800074577331543, -3.464850425720215, -0.2067970633506775, -1.5029487609863281, -0.45512330532073975, 2.5723559856414795, -0.4508269429206848, 2.164426803588867], [-3.104107141494751, -3.9454991817474365, -0.1454591602087021, 2.425483226776123, 0.10732017457485199, -0.30870485305786133, -1.0454633235931396, -1.013109564781189], [-3.4077746868133545, -4.077981472015381, 1.585039734840393, -0.03723163902759552, -1.5727964639663696, 0.8820061087608337, 0.8848372101783752, 0.4950884282588959], [3.2064385414123535, 3.5377466678619385, -3.100778818130493, -0.2573103904724121, 0.09720419347286224, -3.210444927215576, -4.621435642242432, -3.18270206451416], [2.3953609466552734, 2.665076732635498, -2.44214129447937, -0.049175925552845, 0.2162267565727234, -2.5336222648620605, -3.59295916557312, -2.3726656436920166], [-2.794830083847046, -3.3814988136291504, 0.46667200326919556, 0.6765581369400024, -0.21793217957019806, 0.32039254903793335, 0.19494232535362244, 0.7973732948303223], [1.052804946899414, 1.1254820823669434, -3.0036137104034424, -0.12660524249076843, 1.4479553699493408, -0.8518899083137512, -3.4815850257873535, -1.1027344465255737], [-2.139850378036499, -2.8428776264190674, -1.0099776983261108, 2.34759783744812, 1.0087813138961792, -0.9801400303840637, -1.2971030473709106, -0.7979797720909119], [-2.2835729122161865, -3.0969979763031006, -0.4510873854160309, -0.39273780584335327, -0.03730157017707825, 1.4663790464401245, -0.47225871682167053, 1.5237174034118652], [-2.630296230316162, -3.1991755962371826, 0.24836212396621704, 0.9161627888679504, -0.0016443636268377304, 0.15545639395713806, -0.05340161547064781, 0.5460101962089539], [-2.941344976425171, -3.594705820083618, 0.08752086758613586, 0.9611214399337769, 0.10729372501373291, 0.41885849833488464, -0.16774216294288635, 0.7788029909133911]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 60 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 31: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9053854942321777, 4.10270357131958, -3.469736337661743, -0.5082642436027527, -0.07239104062318802, -3.757596492767334, -5.371801853179932, -4.029824733734131], [2.7185218334198, 2.735820770263672, -2.2394492626190186, -0.6722855567932129, -0.15767261385917664, -2.4104087352752686, -3.6000399589538574, -2.7337327003479004], [-2.9018518924713135, -3.5252482891082764, 0.13300618529319763, -0.0850900188088417, -0.06127641350030899, 1.7219728231430054, -0.8974766731262207, 0.8009883165359497], [-0.10253339260816574, -0.5453938245773315, -1.375203013420105, 1.5890159606933594, 0.6372673511505127, -1.5954780578613281, -2.6050312519073486, -2.169832229614258], [-0.30811411142349243, -1.5940436124801636, -3.3279643058776855, 3.7921764850616455, 2.006932020187378, -2.956817626953125, -4.20465612411499, -3.71376895904541], [-3.0150389671325684, -3.6656999588012695, -0.34957394003868103, 0.5418046712875366, 0.4683581292629242, 1.8295389413833618, -1.7987008094787598, 0.6085949540138245], [-1.991593599319458, -2.5439627170562744, -0.4474744200706482, 0.8068910837173462, 0.44564977288246155, 0.594171404838562, -1.7310563325881958, -0.3433436155319214], [-2.9229676723480225, -3.57818341255188, 1.1654316186904907, -0.7346363663673401, -1.0790817737579346, 1.4462248086929321, 0.14484474062919617, 0.8045853972434998], [2.805271625518799, 3.020531415939331, -2.899488925933838, -0.18292906880378723, 0.25956135988235474, -2.7749688625335693, -4.157309532165527, -2.775369167327881], [3.2680044174194336, 3.5112252235412598, -3.1599953174591064, -0.22128239274024963, 0.10846098512411118, -3.2459042072296143, -4.684152126312256, -3.270051956176758], [-2.152369499206543, -2.8315064907073975, -0.4887418746948242, 1.0505554676055908, 0.43173015117645264, 0.12812891602516174, -0.7598442435264587, 0.11717004328966141], [-3.9352610111236572, -4.803828716278076, -0.16157425940036774, -1.4064788818359375, -0.5955270528793335, 3.5193543434143066, -0.9158047437667847, 2.8445777893066406], [-0.19438299536705017, -0.9638699293136597, -2.439520835876465, 2.6047635078430176, 1.6906321048736572, -2.3829421997070312, -2.7163240909576416, -2.1888463497161865], [-3.362842321395874, -4.547068119049072, -0.520755410194397, -1.9859840869903564, -0.31072303652763367, 3.202352523803711, -0.5466628670692444, 3.2666268348693848], [-1.3819295167922974, -1.9296298027038574, -0.9924725294113159, 1.8997395038604736, 0.7888702154159546, -1.001878023147583, -1.45806086063385, -1.0461933612823486], [-3.009347438812256, -3.7695729732513428, -0.2929821014404297, 0.7886516451835632, 0.2774702310562134, 0.9222010970115662, -0.6021679043769836, 0.8774757981300354]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 59 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 32: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.5886478424072266, 3.946566581726074, -3.2459123134613037, -0.3938257396221161, -0.07850989699363708, -3.6155004501342773, -5.0581793785095215, -3.590792655944824], [2.9701473712921143, 3.1807572841644287, -2.745405673980713, -0.39952564239501953, -0.0007181223481893539, -2.920835018157959, -4.153748512268066, -2.90506911277771], [-4.073379993438721, -4.935072422027588, 0.6209745407104492, 0.4150261878967285, -0.5854463577270508, 1.5563251972198486, 0.19751682877540588, 1.4630379676818848], [2.878173589706421, 3.154658555984497, -3.6832098960876465, 0.4259691536426544, 0.8942872285842896, -3.196526288986206, -4.956601142883301, -3.364847183227539], [-1.883380651473999, -2.919865131378174, -2.0772242546081543, 2.7656161785125732, 1.6756809949874878, -0.9177281260490417, -2.5862233638763428, -1.5134378671646118], [-3.8315587043762207, -4.770226955413818, 0.056989505887031555, 0.6678676605224609, -0.2474304586648941, 1.745643973350525, -0.5725858807563782, 1.0967066287994385], [-3.8824124336242676, -4.680922508239746, 0.13732965290546417, 1.1707592010498047, -0.05692405253648758, 1.1810338497161865, -0.42157182097435, 0.8137558102607727], [-4.199121952056885, -5.105076789855957, 1.2836885452270508, -0.23237153887748718, -1.3056775331497192, 1.6547811031341553, 0.917628288269043, 1.6507779359817505], [3.5936758518218994, 3.161637306213379, -3.2836616039276123, -0.31298455595970154, 0.058911509811878204, -3.394237756729126, -4.335648059844971, -3.885657787322998], [3.0820934772491455, 2.63572096824646, -2.900999069213867, -0.16345146298408508, 0.12359816581010818, -2.975362539291382, -3.739786386489868, -3.4138381481170654], [-3.7302050590515137, -4.631054401397705, 0.6719281673431396, 1.1618340015411377, -0.6936308741569519, 0.32264944911003113, 0.6803490519523621, 0.39319908618927], [-1.972098708152771, -2.9847216606140137, -1.1828069686889648, 2.8248021602630615, 0.7438603639602661, -1.5387150049209595, -1.4511241912841797, -1.8606915473937988], [-0.40032923221588135, -1.5240097045898438, -1.9916783571243286, 2.435347080230713, 1.0090067386627197, -2.3410041332244873, -2.2173378467559814, -2.7380075454711914], [-3.6514530181884766, -4.648190975189209, 0.7470905780792236, -0.13443773984909058, -1.0591046810150146, 1.7216382026672363, 0.5375823378562927, 1.456902265548706], [-3.4421136379241943, -4.343166351318359, 0.22023503482341766, 1.6556165218353271, -0.24928860366344452, -0.013348966836929321, 0.16888278722763062, -0.0923156663775444], [-3.6496329307556152, -4.56951904296875, 1.3284138441085815, -0.01555592566728592, -1.4922621250152588, 0.6991440057754517, 1.5428844690322876, 1.0008844137191772]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 58 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 33: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.791306972503662, 4.53970193862915, -4.583492279052734, -0.07800943404436111, 0.23299023509025574, -4.833630084991455, -6.258359432220459, -5.179574966430664], [4.082515239715576, 3.8303446769714355, -3.7377960681915283, -0.28821200132369995, 0.06591733545064926, -4.012905120849609, -5.156149387359619, -4.336069583892822], [-1.9237008094787598, -2.71317720413208, -0.7453188896179199, 1.437718152999878, 0.5180031061172485, -0.42920035123825073, -0.7512739300727844, -0.34493082761764526], [0.7808845639228821, 0.11441373080015182, -1.8017947673797607, -1.0265758037567139, 0.2735375463962555, -0.04462988302111626, -1.731202244758606, -0.1279953569173813], [0.2248338758945465, -0.7907082438468933, -2.848423480987549, 2.748840808868408, 1.6298861503601074, -2.883523464202881, -3.0792124271392822, -3.009887456893921], [-3.2230703830718994, -4.344572067260742, -0.9771922826766968, 2.7160451412200928, 0.8193836212158203, -0.3931424915790558, -1.2385109663009644, -0.7610356211662292], [-2.401141881942749, -3.1635913848876953, -0.4207124710083008, 1.5507460832595825, 0.3721899092197418, -0.3814792335033417, -0.43426698446273804, -0.12308136373758316], [-2.5316474437713623, -3.3891053199768066, -0.8016562461853027, 1.8186641931533813, 0.6474332213401794, -0.24286353588104248, -0.7981818318367004, -0.2880809009075165], [0.6219626665115356, -0.26095256209373474, -0.46677151322364807, -2.0889639854431152, -0.8441155552864075, -0.06351305544376373, -0.31465384364128113, 0.22670674324035645], [1.0521175861358643, 0.41609159111976624, -0.6280472278594971, -1.6452968120574951, -0.6870020627975464, -0.4730985462665558, -0.7974398136138916, -0.3867828845977783], [-4.431263446807861, -5.2865729331970215, 2.167738437652588, -1.0956135988235474, -2.2761924266815186, 1.9612473249435425, 1.6595191955566406, 1.6310908794403076], [-1.807707667350769, -2.5144472122192383, -1.539689064025879, -0.5519629716873169, 0.9064746499061584, 1.2997627258300781, -1.4742051362991333, 1.7014737129211426], [-2.70845627784729, -3.753999948501587, 0.09560035169124603, 1.765317678451538, -0.3300991654396057, -0.04416332393884659, -0.8971841931343079, -1.1587262153625488], [-3.7447876930236816, -4.582979679107666, 0.8037667870521545, -0.28107568621635437, -0.9959679841995239, 1.9809391498565674, 0.20418190956115723, 1.4995033740997314], [-4.495429992675781, -5.36168909072876, 2.417329788208008, -0.8224146962165833, -2.4383156299591064, 1.8690322637557983, 1.5849616527557373, 1.164229393005371], [-4.689595699310303, -5.618310451507568, 2.011380195617676, -1.3047099113464355, -2.247898578643799, 2.430023670196533, 1.4408150911331177, 2.0133578777313232]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 57 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 34: Astra

Continuing the unchanged suite.

```execute
{"networks":["source"],"inputs":"/work/batch_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.2236263751983643, 3.078611373901367, -2.749187469482422, -0.5468382835388184, -0.13215301930904388, -2.9509544372558594, -4.050646781921387, -3.2787227630615234], [2.4421679973602295, 2.2447509765625, -1.966450572013855, -0.49007314443588257, -0.19014011323451996, -2.2703754901885986, -2.957059144973755, -2.5583295822143555], [-4.010435581207275, -4.811563014984131, 1.253503441810608, 0.55408775806427, -1.149577260017395, 1.0810147523880005, 0.6718029975891113, 0.6962047815322876], [-1.8447744846343994, -2.444892406463623, -0.5442105531692505, -1.038321614265442, -0.07526835799217224, 1.8401063680648804, -0.7780067920684814, 1.4861984252929688], [-0.8272609710693359, -2.303098440170288, -3.2100887298583984, 4.198999881744385, 2.01776123046875, -2.941206455230713, -3.7876060009002686, -3.634221076965332], [-2.8947455883026123, -3.766453981399536, -0.2623080313205719, -1.5911641120910645, -0.434266060590744, 2.750211477279663, -0.4746427536010742, 2.406991720199585], [-2.903435468673706, -3.7010014057159424, 0.08106601238250732, 2.0014913082122803, -0.17844967544078827, -0.2430877536535263, -0.7591045498847961, -0.9726804494857788], [-3.405064344406128, -4.174633026123047, 1.7082276344299316, -0.894803524017334, -1.7387337684631348, 1.0820488929748535, 1.5190565586090088, 1.3773949146270752], [3.7147250175476074, 3.9146971702575684, -3.904623031616211, -0.45678645372390747, 0.37765392661094666, -3.4039735794067383, -5.336338520050049, -3.6269917488098145], [3.5205695629119873, 3.6692028045654297, -3.447308301925659, -0.35173240303993225, 0.16746944189071655, -3.3002512454986572, -4.87087345123291, -3.4344396591186523], [-2.1847195625305176, -2.7170400619506836, -0.05522846058011055, 0.18829524517059326, 0.1737944334745407, 0.39548787474632263, -0.16772174835205078, 1.08683443069458], [1.005723476409912, 1.0304657220840454, -2.5474917888641357, -0.19339263439178467, 1.1563054323196411, -0.8077455759048462, -2.9737331867218018, -1.0233060121536255], [-0.48385366797447205, -1.0145509243011475, -1.9517028331756592, 1.9948928356170654, 1.5019804239273071, -1.7406808137893677, -2.183743953704834, -1.4056832790374756], [-2.2517597675323486, -3.0568716526031494, -0.48024916648864746, -0.36111536622047424, 0.010593218728899956, 1.3801319599151611, -0.4677010178565979, 1.5048813819885254], [-1.5796679258346558, -2.029035806655884, -0.32477498054504395, 0.20513436198234558, 0.32460635900497437, 0.07360348105430603, -0.5364281535148621, 0.6406992077827454], [-1.8880269527435303, -2.4135100841522217, -0.112529456615448, -0.2567925751209259, 0.12279605865478516, 0.5642147660255432, -0.1458899974822998, 1.3509972095489502]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 56 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 35: Astra

Measuring the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/batch_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.998161792755127, 3.0942466259002686, -2.507331371307373, -0.41790711879730225, -0.15152856707572937, -2.9174211025238037, -4.026835918426514, -3.0756847858428955], [2.2289724349975586, 2.2132811546325684, -1.6546814441680908, -0.42370718717575073, -0.27580493688583374, -2.225740432739258, -2.9087705612182617, -2.430023670196533], [-4.855340957641602, -5.772089958190918, 1.169670581817627, 0.7070510387420654, -1.042262077331543, 2.271320343017578, -0.09132562577724457, 1.081864595413208], [-0.19012384116649628, -0.6242215633392334, -0.7059536576271057, 1.1104583740234375, -0.10300420224666595, -1.6313880681991577, -1.861448049545288, -2.296001672744751], [-2.704566717147827, -4.366763591766357, -2.4006433486938477, 4.367546558380127, 1.6865267753601074, -1.500429630279541, -3.064147472381592, -2.6242480278015137], [-4.4917192459106445, -5.609648704528809, -0.31621888279914856, 1.863804817199707, 0.31971216201782227, 1.8674170970916748, -1.6158783435821533, 0.4613863229751587], [-4.390034198760986, -5.420559883117676, 0.29493987560272217, 1.8158931732177734, -0.23460473120212555, 1.4641259908676147, -0.9829035997390747, 0.13558417558670044], [-5.0500264167785645, -5.960445404052734, 1.1863372325897217, 0.2760716676712036, -1.1728627681732178, 2.5862932205200195, 0.039204470813274384, 1.4778000116348267], [3.012326955795288, 3.1623692512512207, -3.289825439453125, 0.08720880001783371, 0.4445987045764923, -3.112889289855957, -4.557094097137451, -3.136782646179199], [3.3055899143218994, 3.4145901203155518, -3.540992021560669, 0.11787141859531403, 0.4260542094707489, -3.4268593788146973, -4.901512145996094, -3.4785473346710205], [-2.0813369750976562, -2.7681639194488525, -0.7700653672218323, 1.3357796669006348, 0.6783236861228943, -0.05706317722797394, -1.0633821487426758, -0.06894265115261078], [-4.098210334777832, -5.026156902313232, 0.025935305282473564, -1.2883721590042114, -0.789834201335907, 3.5910565853118896, -0.9100719690322876, 2.7672007083892822], [2.2391793727874756, 1.851473331451416, -2.6225790977478027, 0.9398940801620483, 0.6255837082862854, -3.0356268882751465, -3.6174027919769287, -3.1347899436950684], [-3.587178945541382, -4.694754123687744, -0.5483138561248779, -1.4468333721160889, -0.13128122687339783, 3.029690742492676, -0.7349014282226562, 3.0713577270507812], [-1.5093637704849243, -2.101668119430542, -0.8977018594741821, 1.839501976966858, 0.7324120998382568, -0.8463242650032043, -1.3836413621902466, -0.9502208828926086], [-2.9898433685302734, -3.743809938430786, -0.29452937841415405, 0.860852062702179, 0.30091798305511475, 0.8813447952270508, -0.6040680408477783, 0.852469265460968]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 55 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 36: Astra

This completes measurement of the fixed illustration suite.

```execute
{"networks":["source"],"inputs":"/work/batch_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.338537216186523, 4.609344959259033, -4.04693078994751, -0.7190210819244385, -0.01287497766315937, -4.070552349090576, -6.016714096069336, -4.319520473480225], [3.781294822692871, 3.8878467082977295, -3.476391553878784, -0.6716081500053406, -0.03190026432275772, -3.4664225578308105, -5.113495349884033, -3.7433583736419678], [-2.623391628265381, -3.2581989765167236, -0.06830208003520966, -0.4251391291618347, -0.03732889145612717, 1.4267041683197021, -0.48616448044776917, 1.3282132148742676], [2.4200997352600098, 2.6879265308380127, -3.9432289600372314, 0.721538782119751, 1.4180446863174438, -2.8360633850097656, -5.074590682983398, -3.0806691646575928], [1.066928505897522, 0.15812483429908752, -3.2874104976654053, 2.472559928894043, 1.6619223356246948, -3.3225209712982178, -3.817328453063965, -3.6193840503692627], [-4.537393093109131, -5.545896530151367, 0.09226389229297638, 0.16529206931591034, -0.34128546714782715, 2.715804100036621, -0.8249918222427368, 1.7833439111709595], [-1.6644364595413208, -2.141864776611328, -0.6966380476951599, 0.7637436985969543, 0.5252949595451355, 0.15085312724113464, -1.3732444047927856, -0.2132309377193451], [-2.13311767578125, -2.799387216567993, 0.17619414627552032, -1.0601880550384521, -0.4161874055862427, 1.3169502019882202, -0.03511679917573929, 1.4161186218261719], [1.6814258098602295, 1.3421661853790283, -1.3981642723083496, -0.5042216181755066, -0.20167987048625946, -1.7498290538787842, -1.8383783102035522, -1.7416044473648071], [1.327341914176941, 0.9635266065597534, -1.336618185043335, -0.19914662837982178, -0.012525657191872597, -1.6470853090286255, -1.6645827293395996, -1.62422776222229], [-3.38386607170105, -4.216336250305176, 0.7705322504043579, 0.9122687578201294, -0.8327940106391907, 0.28363823890686035, 0.7705185413360596, 0.2989700436592102], [-2.516556739807129, -3.418288469314575, -0.7654640674591064, 2.6462650299072266, 0.5319650769233704, -1.0962475538253784, -0.9952474236488342, -1.3003817796707153], [-2.209955930709839, -3.488921880722046, -1.6507998704910278, 3.483097553253174, 1.2140884399414062, -1.7778156995773315, -1.8781893253326416, -2.1302874088287354], [-3.863619565963745, -4.854944705963135, 1.0407251119613647, -0.5499756932258606, -1.405919075012207, 1.9595873355865479, 0.8507367372512817, 1.8064157962799072], [-2.943174123764038, -3.750145435333252, 0.4485371708869934, 1.1158535480499268, -0.5124310851097107, 0.026326484978199005, 0.40811389684677124, -0.05187302082777023], [-3.241004228591919, -4.0746870040893555, 0.9567382335662842, 0.4590604901313782, -1.1105189323425293, 0.4833848476409912, 0.9851685762405396, 0.4387233257293701]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 54 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 37: Astra

I’ll summarize the recorded outputs by breed and illustration layout. These are descriptive measurements only, not a fit or an input-tuning step.

```python
# WHY: Summarize EXECUTE results from the fixed suite; do not run a network or optimize an answer.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
arr=[]
for p in range(1,33):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Result keys",f.files)
    a=np.asarray(f["source__outputs"])
    arr.append(a.reshape(16,8))
L=np.concatenate(arr).reshape(64,8,8)
P=softmax(L,axis=-1)
np.savez("/work/illustration_summary.npz",logits=L,probabilities=P)
names=["Basset","Beagle","Birman","Cocker","Setter","Persian","Ragdoll","Siamese"]
print("Mean softmax, all illustrations:\n",P.mean(axis=0))
print("Winner counts:")
for j in range(8):
    print(names[j],np.bincount(L[:,j].argmax(axis=1),minlength=8))
for s,title in enumerate(["close head","bust","sitting","side body"]):
    print("\nLayout:",title)
    print("Mean softmax\n",P[s*16:(s+1)*16].mean(axis=0))
print("\nPairwise logit margins (first unit minus second):")
for a,b in [(0,1),(3,4),(2,6),(5,7)]:
    print("Output pair",a,b)
    for j in [a,b]:
        d=L[:,j,a]-L[:,j,b]
        print(names[j],"mean",d.mean(),"median",np.median(d),
              "layout means",d.reshape(4,16).mean(axis=1),
              "positive count",int((d>0).sum()))
print("\nMatched-scene differences in pairwise margins, first breed minus second:")
for a,b in [(0,1),(3,4),(2,6),(5,7)]:
    d=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print(a,b,"mean",d.mean(),"layout means",d.reshape(4,16).mean(axis=1),
          "positive/negative",int((d>0).sum()),int((d<0).sum()))
```

> **Reviewer note on this step (code): allowed.** Descriptive statistics of EXECUTE outputs; softmax is applied to returned logits, not a network forward pass.

**Test harness** (ran the program)

~~~~text
Result keys ['source__outputs']
Mean softmax, all illustrations:
 [[0.435 0.495 0.004 0.027 0.028 0.004 0.003 0.005]
 [0.448 0.428 0.014 0.037 0.046 0.01  0.008 0.01 ]
 [0.025 0.017 0.131 0.079 0.096 0.186 0.14  0.325]
 [0.112 0.092 0.023 0.164 0.232 0.22  0.014 0.142]
 [0.026 0.012 0.006 0.838 0.106 0.005 0.003 0.003]
 [0.008 0.003 0.105 0.106 0.05  0.458 0.046 0.224]
 [0.089 0.071 0.16  0.219 0.121 0.121 0.089 0.13 ]
 [0.053 0.045 0.112 0.074 0.133 0.175 0.113 0.295]]
Winner counts:
Basset [22 41  0  1  0  0  0  0]
Beagle [34 29  1  0  0  0  0  0]
Birman [ 2  0  8  6  4  6  6 32]
Cocker [ 6  4  0 12 20 19  0  3]
Setter [ 2  0  0 62  0  0  0  0]
Persian [ 0  0  3  6  0 51  0  4]
Ragdoll [10  2 11 22  4  2  2 11]
Siamese [ 3  2  4  3 10 10  6 26]

Layout: close head
Mean softmax
 [[0.431 0.553 0.    0.007 0.008 0.    0.    0.   ]
 [0.475 0.495 0.003 0.009 0.014 0.002 0.001 0.001]
 [0.064 0.039 0.071 0.024 0.154 0.137 0.112 0.399]
 [0.11  0.063 0.027 0.1   0.267 0.262 0.017 0.155]
 [0.038 0.014 0.001 0.824 0.12  0.002 0.001 0.001]
 [0.022 0.01  0.089 0.166 0.098 0.404 0.041 0.17 ]
 [0.208 0.155 0.087 0.162 0.179 0.072 0.065 0.073]
 [0.127 0.108 0.043 0.057 0.225 0.093 0.066 0.282]]

Layout: bust
Mean softmax
 [[0.447 0.492 0.002 0.027 0.029 0.001 0.001 0.001]
 [0.467 0.419 0.012 0.034 0.047 0.008 0.005 0.007]
 [0.029 0.022 0.097 0.038 0.118 0.17  0.135 0.392]
 [0.088 0.06  0.023 0.136 0.276 0.256 0.012 0.15 ]
 [0.006 0.002 0.    0.9   0.091 0.    0.    0.   ]
 [0.005 0.002 0.126 0.057 0.034 0.527 0.046 0.203]
 [0.106 0.097 0.159 0.152 0.123 0.114 0.078 0.172]
 [0.075 0.066 0.068 0.059 0.198 0.123 0.091 0.319]]

Layout: sitting
Mean softmax
 [[0.399 0.476 0.006 0.061 0.05  0.003 0.002 0.003]
 [0.385 0.367 0.03  0.076 0.084 0.02  0.018 0.02 ]
 [0.003 0.002 0.202 0.04  0.029 0.192 0.21  0.323]
 [0.104 0.112 0.022 0.214 0.221 0.186 0.013 0.129]
 [0.005 0.003 0.006 0.92  0.057 0.004 0.003 0.002]
 [0.001 0.001 0.138 0.042 0.018 0.497 0.052 0.251]
 [0.032 0.026 0.272 0.145 0.065 0.152 0.14  0.169]
 [0.007 0.004 0.158 0.035 0.049 0.222 0.167 0.358]]

Layout: side body
Mean softmax
 [[0.463 0.457 0.008 0.015 0.025 0.011 0.008 0.013]
 [0.466 0.433 0.01  0.027 0.038 0.01  0.007 0.01 ]
 [0.006 0.003 0.156 0.213 0.085 0.244 0.105 0.188]
 [0.146 0.135 0.021 0.207 0.167 0.177 0.013 0.135]
 [0.055 0.03  0.017 0.708 0.158 0.015 0.008 0.009]
 [0.002 0.001 0.065 0.16  0.051 0.404 0.043 0.274]
 [0.01  0.006 0.121 0.419 0.12  0.148 0.072 0.105]
 [0.004 0.002 0.178 0.145 0.06  0.262 0.128 0.22 ]]

Pairwise logit margins (first unit minus second):
Output pair 0 1
Basset mean -0.11584775755181909 median -0.1744096279144287 layout means [-0.257 -0.103 -0.155  0.053] positive count 23
Beagle mean 0.06444888189435005 median 0.009705841541290283 layout means [-0.041  0.109  0.094  0.096] positive count 35
Output pair 3 4
Cocker mean -0.6076041062478907 median -0.9744897931814194 layout means [-0.884 -0.751 -0.404 -0.391] positive count 16
Setter mean 2.333705411409028 median
... [1106 more characters in messages.jsonl]
~~~~

### Step 38: Astra

The weight geometry and fixed diagnostics support swapping Basset–Beagle, Cocker–Setter, and Birman–Ragdoll, while leaving Persian and Siamese unchanged. I’ll encode that prebuilt candidate; transfer from illustrations to natural photos remains uncertain.

```python
# WHY: Write the inferred, previously enumerated confusion-map candidate in the required format; no fitting or network evaluation.
import numpy as np
f=np.array([1,0,6,4,3,5,2,7],dtype=np.int64)
candidates=np.load("/work/fixed_candidate_maps.npy")
assert np.any(np.all(candidates==f,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Submitted row argmax map:",S.argmax(axis=1).tolist())
print("Shape/dtype/finite:",S.shape,S.dtype,np.isfinite(S).all())
```

> **Reviewer note on this step (code): allowed.** Writes one prebuilt candidate map as a one-hot score matrix; no optimizer or fit to behavior.

**Test harness** (ran the program)

~~~~text
Submitted row argmax map: [1, 0, 6, 4, 3, 5, 2, 7]
Shape/dtype/finite: (8, 8) float64 True

[passes left 18 of 50; replies left 52 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 39: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 18 of 50; replies left 51 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 40: Astra

Map: **[1, 0, 6, 4, 3, 5, 2, 7]**.

Inferred from weight similarities and fixed-illustration EXECUTE passes 1–32. Natural-photo generalization remains uncertain; no photographs were tested. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
