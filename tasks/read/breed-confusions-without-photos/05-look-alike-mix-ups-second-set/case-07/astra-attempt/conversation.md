# Conversation: Find breed confusions without any photos (look-alike mix-ups, second set), case 07

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 40 |
| Test runs used | 28 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rendered three procedural families of breed-informed synthetic images (dog/cat portraits, close-up cat faces, dog heads and side bodies), ran 448 of them through the network, and averaged the softmax probabilities per intended breed into an 8x8 mean-probability matrix. It enumerated the 256 maps allowed by the public confusion law (identity or successor per cycle, per quad) before running anything. It submitted the one-hot map [3,0,7,4,1,6,2,5] (candidate 142), which maximised the summed probability over those candidates, cross-checked by weight-only fc2/fc1/conv contractions ranking the 4-cycle structure.

**Rule check (followed the rules):** All network outputs came from EXECUTE passes; local code only did weight algebra, rendered probes, and analyzed saved passes. The answer was picked from candidate maps frozen before execution, with no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight statistics and label-space structure. Any synthetic-image probes will use fixed, breed-informed designs, not designs optimized against the network.
```python
# WHY: Inspect the supplied weights and output-weight relationships without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "sd", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
F = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("fc2 biases", W["fc2_b"])
print("fc2 cosine:\n", F @ F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 biases", W["fc1_b"])
```


I’ll inspect weight statistics and relationships between output units, without running the network.
```python
# WHY: Inspect supplied weights and output-weight relationships without computing network activations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "sd", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
F = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("fc2 biases", W["fc2_b"])
print("fc2 cosine:\n", F @ F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 biases", W["fc1_b"])
```

> **Reviewer note on this step (code): allowed.** Weight statistics only; the harness also rejected the reply unrun because it held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and relationships between output units, without running the network.
```python
# WHY: Inspect supplied weights and output-weight relationships without computing network activations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "sd", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
F = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("fc2 biases", W["fc2_b"])
print("fc2 cosine:\n", F @ F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 biases", W["fc1_b"])
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and cosine similarities between weight rows.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) mean -0.002623209372136949 sd 0.2683213000896824 min -1.1168445348739624 max 0.9526079893112183
conv1_b (32,) mean -0.03595441461948212 sd 0.2568153969282078 min -0.4764569103717804 max 0.5040298700332642
conv2_w (64, 32, 5, 3) mean -0.0033405332781562733 sd 0.0318918513514819 min -0.1566755771636963 max 0.16046631336212158
conv2_b (64,) mean 0.5012482030142564 sd 0.7211046140747918 min -1.8182686567306519 max 2.1497626304626465
conv3_w (96, 64, 3, 3) mean -0.0033639723968844864 sd 0.03977213862780822 min -0.15348176658153534 max 0.21617579460144043
conv3_b (96,) mean 0.5115262068187197 sd 0.6923022539873955 min -1.324843406677246 max 1.9705759286880493
conv4_w (96, 24, 3, 3) mean 0.0017660180829502264 sd 0.06126865106737867 min -0.2215583175420761 max 0.2880704998970032
conv4_b (96,) mean -0.30175809826080996 sd 1.0297288463158405 min -2.085653781890869 max 2.037667751312256
conv5_w (128, 96, 1, 7) mean -0.0007655311054341927 sd 0.014943335709822814 min -0.07730668038129807 max 0.08208388835191727
conv5_b (128,) mean 0.30612004405702464 sd 0.7189627214215043 min -1.259666085243225 max 1.5397878885269165
conv6_w (128, 128, 7, 1) mean -0.0006271395378495449 sd 0.020498031326721938 min -0.08976729959249496 max 0.09988429397344589
conv6_b (128,) mean 0.18894877593629644 sd 0.6738918971521223 min -1.423370361328125 max 1.9781116247177124
attn_q (128,) mean 0.030087992935364127 sd 0.03515468671562117 min -0.11462172120809555 max 0.10734337568283081
fc1_w (128, 128) mean 0.0014722986511605252 sd 0.05907511258370223 min -0.16565591096878052 max 0.18806545436382294
fc1_b (128,) mean 0.00607873707122053 sd 0.04842739252220828 min -0.09508214890956879 max 0.11470872908830643
fc2_w (8, 128) mean -0.008048242416485607 sd 0.06464330631917346 min -0.20254315435886383 max 0.16962583363056183
fc2_b (8,) mean -0.007283573038876057 sd 0.06234928927068014 min -0.0754043310880661 max 0.08252028375864029
fc2 biases [ 0.08  -0.036  0.083 -0.016 -0.074 -0.075 -0.062  0.042]
fc2 cosine:
 [[ 1.     0.179 -0.247  0.421 -0.023 -0.393 -0.18  -0.078]
 [ 0.179  1.    -0.138  0.208  0.315 -0.35  -0.054 -0.32 ]
 [-0.247 -0.138  1.    -0.38  -0.277  0.173  0.29   0.413]
 [ 0.421  0.208 -0.38   1.     0.31  -0.195 -0.35  -0.274]
 [-0.023  0.315 -0.277  0.31   1.    -0.02  -0.115 -0.402]
 [-0.393 -0.35   0.173 -0.195 -0.02   1.     0.122  0.297]
 [-0.18  -0.054  0.29  -0.35  -0.115  0.122  1.     0.084]
 [-0.078 -0.32   0.413 -0.274 -0.402  0.297  0.084  1.   ]]
fc1 biases [-0.033  0.085  0.024  0.074  0.093  0.02  -0.036 -0.021  0.099 -0.049 -0.031  0.066  0.033  0.073 -0.003 -0.015  0.042 -0.024  0.094 -0.086  0.034
 -0.024  0.043 -0.048  0.026  0.013 -0.032 -0.003 -0.005 -0.053 -0.025  0.015 -0.049 -0.04   0.081 -0.04  -0.006 -0.069  0.062 -0.054  0.068 -0.006
  0.029  0.058 -0.015 -0.021 -0.006 -0.092  0.029  0.092 -0.001  0.027  0.063 -0.024  0.017 -0.035  0.06   0.01  -0.067  0.023  0.073 -0.002  0.002
  0.005  0.028 -0.021 -0.061 -0.041 -0.045 -0.035  
... [484 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll examine additional weight-space similarities and weight-only paths toward the color filters. These are structural measurements, not image predictions.
```python
# WHY: Contract and compare weight tensors to identify label relationships and color-selective weight paths.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
F=np.asarray(W["fc2_w"])
A=F @ np.asarray(W["fc1_w"])
groups=[[0,1,3,4],[2,5,6,7]]
def cos(x):
    return x@x.T / np.outer(np.linalg.norm(x,axis=1), np.linalg.norm(x,axis=1))
for name,x in [("fc2", F), ("fc2_fc1", A)]:
    for ids in groups:
        t=x[ids]; t=t-t.mean(0)
        print(name, ids, "centered cosine\n",cos(t))
K={}
for l in range(1,7):
    K[l]=np.asarray(W[f"conv{l}_w"]).sum(axis=(2,3))
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K4+=np.eye(96)
D=A.copy()
for l in [6,5,4,3,2,1]:
    D=D@(K4 if l==4 else K[l])
    if l==1:
        print("Signed all-layer DC weight contraction RGB:\n",D)
# A positive-path association is weight algebra, not a forward activation.
for power in [1,2]:
    D=F.copy()
    mats=[np.asarray(W["fc1_w"]),K[6],K[5],K4,K[3],K[2]]
    for mat in mats:
        mat=np.maximum(mat,0)**power
        mat=mat/(np.linalg.norm(mat,axis=1,keepdims=True)+1e-12)
        D=D@mat
        D-=D.mean(axis=0)
    np.save(f"/work/path_association_{power}.npy",D)
    print("Positive weight paths, exponent",power,"RGB:\n",D@K[1])
print("conv1 DC RGB:\n", K[1])
print("conv1 biases:\n",W["conv1_b"])
```

> **Reviewer note on this step (code): allowed.** Contractions of weight tensors only; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
fc2 [0, 1, 3, 4] centered cosine
 [[ 1.    -0.383 -0.092 -0.623]
 [-0.383  1.    -0.535 -0.101]
 [-0.092 -0.535  1.    -0.255]
 [-0.623 -0.101 -0.255  1.   ]]
fc2 [2, 5, 6, 7] centered cosine
 [[ 1.    -0.404 -0.276 -0.142]
 [-0.404  1.    -0.377 -0.172]
 [-0.276 -0.377  1.    -0.592]
 [-0.142 -0.172 -0.592  1.   ]]
fc2_fc1 [0, 1, 3, 4] centered cosine
 [[ 1.    -0.452  0.201 -0.848]
 [-0.452  1.    -0.77   0.133]
 [ 0.201 -0.77   1.    -0.233]
 [-0.848  0.133 -0.233  1.   ]]
fc2_fc1 [2, 5, 6, 7] centered cosine
 [[ 1.    -0.62  -0.17   0.088]
 [-0.62   1.    -0.395  0.009]
 [-0.17  -0.395  1.    -0.813]
 [ 0.088  0.009 -0.813  1.   ]]
Signed all-layer DC weight contraction RGB:
 [[ -99.211  -33.702   77.008]
 [ -41.021   22.139  128.529]
 [  85.85   124.326 -121.802]
 [-140.637  -88.714  138.31 ]
 [ -51.825  -65.989  148.851]
 [  27.087  -39.401  -72.742]
 [ 277.209  120.178 -225.729]
 [  14.314   25.55  -125.382]]
Positive weight paths, exponent 1 RGB:
 [[ -133.322  1288.243  -777.91 ]
 [   -1.389    80.766   -54.768]
 [   80.965  -804.399   484.179]
 [ -168.255  1693.484 -1023.673]
 [   46.671  -465.467   278.825]
 [  340.714 -3737.689  2268.516]
 [  -80.732  1025.999  -618.498]
 [  -84.652   919.062  -556.671]]
Positive weight paths, exponent 2 RGB:
 [[ -15.329  191.023 -126.293]
 [   9.924    3.697  -13.627]
 [   7.648 -109.263   69.842]
 [ -15.019  235.379 -154.208]
 [   6.154  -99.983   66.597]
 [   6.529 -619.14   435.808]
 [   5.489  208.941 -150.884]
 [  -5.396  189.346 -127.234]]
conv1 DC RGB:
 [[-1.252  0.36   1.282]
 [ 0.352 -1.001 -0.158]
 [-0.129 -1.219  0.56 ]
 [ 0.064 -0.323  0.208]
 [ 1.    -0.193  0.132]
 [ 0.584 -1.016 -0.491]
 [ 1.039 -3.084  2.175]
 [ 0.916 -1.538  0.021]
 [-1.255 -0.435  0.98 ]
 [ 0.111  0.044  0.093]
 [ 0.165  0.006  0.106]
 [-0.233  1.316 -1.079]
 [ 0.385 -0.164 -1.077]
 [-0.927  0.889  0.785]
 [-1.75   0.41   0.508]
 [-1.167  1.889 -0.262]
 [-0.721  1.314  0.131]
 [ 0.84  -1.164 -0.506]
 [ 0.129 -2.035  1.147]
 [ 0.366 -0.332 -0.207]
 [ 0.121 -0.152  0.048]
 [ 0.756 -0.315  0.555]
 [ 0.315 -1.458  0.196]
 [ 0.297 -0.647  0.234]
 [ 0.386 -0.716  0.321]
 [-0.054 -0.239  0.301]
 [ 0.248 -0.042 -1.123]
 [ 0.788  0.046  0.118]
 [ 0.098 -0.642  0.35 ]
 [-0.012  0.281 -1.127]
 [-0.066 -0.746  1.617]
 [-0.077  0.093 -0.116]]
conv1 biases:
 [ 0.504 -0.251 -0.02  -0.047 -0.044 -0.404  0.208 -0.274  0.204  0.051 -0.068 -0.27  -0.454  0.401  0.254  0.132  0.239 -0.459  0.029 -0.149 -0.031  0.146
 -0.218 -0.023 -0.031 -0.022 -0.476  0.004 -0.041 -0.445  0.433 -0.028]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll freeze the 256 identity/successor-map candidates implied by the public law, then create fixed synthetic breed portraits. These probes may not transfer reliably to photographs; I won’t tune them from network results.
```python
# WHY: Predeclare candidate maps and construct breed-informed probe images without using network behavior.
import numpy as np, itertools, json
from pathlib import Path
from scipy.ndimage import gaussian_filter
root=Path("/work")
quads=[[0,1,3,4],[2,5,6,7]]
def quad_maps(q):
    maps={tuple(q)}
    for p in itertools.permutations(q):
        if any(a==b for a,b in zip(q,p)): continue
        nxt=dict(zip(q,p)); cycles=[]; seen=set()
        for a in q:
            if a not in seen:
                cyc=[]; b=a
                while b not in seen:
                    seen.add(b); cyc.append(b); b=nxt[b]
                cycles.append(cyc)
        for flags in itertools.product([False,True],repeat=len(cycles)):
            d=dict(zip(q,q))
            for cyc,high in zip(cycles,flags):
                if high:
                    for a in cyc: d[a]=nxt[a]
            maps.add(tuple(d[a] for a in q))
    return sorted(maps)
qm=[quad_maps(q) for q in quads]
maps=[]
for a,b in itertools.product(*qm):
    m=np.arange(8)
    m[quads[0]]=a; m[quads[1]]=b; maps.append(m)
maps=np.array(maps)
np.save("/work/candidate_maps.npy",maps)
np.save("/work/candidate_scores.npy",np.eye(8,dtype=np.float64)[maps])
print("Frozen candidates:",len(maps),"; quad candidates:",list(map(len,qm)))

script = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=128
Y,X=np.mgrid[0:N,0:N]/(N-1)
def render(j,k):
    rng=np.random.default_rng(81931+1009*k)
    # Shared nuisance variables across breeds.
    xx=(X-.5)/rng.uniform(.88,1.12)+.5+rng.uniform(-.065,.065)
    yy=(Y-.5)/rng.uniform(.91,1.12)+.5+rng.uniform(-.05,.05)
    if k%2: xx=1-xx
    noise=gaussian_filter(rng.normal(size=(N,N)),.6)
    noise=noise/(noise.std()+1e-9)
    coarse=gaussian_filter(rng.normal(size=(N,N)),5)
    coarse=coarse/(coarse.std()+1e-9)
    fur=gaussian_filter(rng.normal(size=(N,N)),(.5,1.1))
    fur=fur/(fur.std()+1e-9)
    edgenoise=gaussian_filter(rng.normal(size=(N,N)),.75)
    # Blurred naturalistic background: green outdoors or neutral domestic interior.
    if k%4==0:
        base=np.array([.29,.37,.20]); bgtex=np.array([.12,.15,.08])
    elif k%4==1:
        base=np.array([.48,.41,.34]); bgtex=np.array([.11,.10,.08])
    elif k%4==2:
        base=np.array([.68,.66,.61]); bgtex=np.array([.09,.09,.10])
    else:
        base=np.array([.23,.29,.30]); bgtex=np.array([.09,.10,.11])
    im=np.clip(base+coarse[:,:,None]*bgtex,0,1)
    im += .025*np.sin(yy[:,:,None]*18+rng.uniform(0,6))*np.ones(3)
    def ellipse(cx,cy,rx,ry,ang=0):
        dx=xx-cx;dy=yy-cy;c=np.cos(ang);s=np.sin(ang)
        u=c*dx+s*dy;v=-s*dx+c*dy
        return 1-(u/rx)**2-(v/ry)**2
    def poly(verts):
        # Convex polygon, vertices clockwise or counterclockwise.
        val=[]
        for (a,b),(c,d) in zip(verts,verts[1:]+verts[:1]):
            cross=(c-a)*(yy-b)-(d-b)*(xx-a)
            val.append(cross/(np.hypot(c-a,d-b)+1e-9))
        st=np.stack(val)
        return np.maximum(np.min(st,axis=0),np.min(-st,axis=0))*12
    def coat(col,amount=.06):
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3)).copy()
        lighting=.93+.12*(.6-xx)-.08*(yy-.4)+.02*coarse
        return col*lighting[:,:,None]+amount*(.70*fur+.30*noise)[:,:,None]
    def paint(d,col,texture=.04,edge=.02,relief=.08):
        nonlocal im
        a=np.clip(.5+(d+edge*edgenoise)/.065,0,1)
        c=coat(col,texture)
        c+=relief*np.clip(d,0,1)[:,:,None]
        im=im*(1-a[:,:,None])+np.clip(c,0,1)*a[:,:,None]
    def eye(cx,cy,rx,ry,iris,tilt=0):
        paint(ellipse(cx,cy,rx*1.16,ry*1.32,tilt),[.09,.065,.05],.008,.002,.02)
        paint(ellipse(cx,cy,rx,ry,tilt),iris,.01,.001,.06)
        paint(ellipse(cx+.001,cy,.0045 if j in [2,5,6,7] else rx*.52,ry*.85),[.025,.03,.03],.003,0,0)
        paint(ellipse(cx-rx*.27,cy-ry*.26,rx*.19,ry*.2),[.92,.95,.96],0,0,0)
    white=np.array([.84,.82,.76])
    cream=np.array([.76,.69,.54])
    brown=np.array([.33,.21,.13])
    dark=np.array([.12,.095,.075])
    if j in [2,5,6,7]:
        longhair=j!=7
        portrait=k%4!=3
        cy=.43 if portrait else .35
        rx={2:.205,5:.235,6:.22,7:.185}[j]
        ry={2:.225,5:.205,6:.23,7:.215}[j]
        fluffy=.085 if longhair else .018
        bodycol=white.copy() if j in [2,6] else cream.copy()
        point=dark.copy()
        if k%8 in [2,3]: point=np.array([.28,.28,.285])
        if k%8==4: point=np.array([.30,.23,.17])
        if j==5:
            palettes=[[.83,.81,.75],[.58,.59,.59],[.72,.52,.30],[.80,.75,.64],
                      [.23,.24,.25],[.64,.59,.50],[.91,.89,.83],[.48,.43,.36]]
            bodycol=np.array(palettes[k%8])
        # Broad furred body and forelegs.
        by=cy+.37
        btex=.065 if longhair else .035
        paint(ellipse(.50,by,.26 if longhair else .20,.33),bodycol,btex,fluffy,.11)
        if not portrait:
            for lx in [.415,.585]:
                paint(ellipse(lx,.80,.067 if longhair else .047,.19),bodycol,btex,fluffy,.06)
                pawcol=white if j in [2,6] else (point if j==7 else bodycol)
                paint(ellipse(lx,.93,.072,.045),pawcol,.045,fluffy,.06)
        # Ears behind face.
        earheight=.21 if j==7 else .16
        for s in [-1,1]:
            ex=.5+s*rx*.76
            verts=[(ex-s*.075,cy-.10),(ex+s*.075,cy-.095),(ex+s*.025,cy-earheight-.13)]
            paint(poly(verts),point if j!=5 else bodycol,btex,fluffy,.08)
            verts2=[(ex-s*.035,cy-.12),(ex+s*.037,cy-.12),(ex+s*.02,cy-earheight-.07)]
            paint(poly(verts2),point*.75+np.array([.12,.055,.05]),.025,fluffy*.3,.02)
        # Head pattern: seal/blue points, ragdoll white inverted V, solid Persian.
        head=np.broadcast_to(bodycol,(N,N,3)).copy()
        if j!=5:
            mask=ellipse(.5,cy+.015,rx*.85,ry*.84)
            m=np.clip(mask*2+.15,0,1)
            head=head*(1-m[:,:,None])+point*m[:,:,None]
            if j==6 and k%4!=0:
                width=np.clip((yy-(cy-.145))*1.0,.0,.22)
                v=np.clip((width-np.abs(xx-.5))*65+.5,0,1)
                head=head*(1-v[:,:,None])+white*v[:,:,None]
        elif k%8 in [5,7]:
            # Faint tabby markings.
            bands=(np.sin((xx-.5)*100+np.sin(yy*25)*1.2)>.65)*(yy<cy+.04)
            head-=bands[:,:,None]*.12
        paint(ellipse(.5,cy,rx,ry),head,btex,fluffy,.12)
        # Cheek ruff, prominent in long-haired breeds.
        if longhair:
            for s in [-1,1]:
                cc=bodycol if j==5 else (white if j==6 and k%4!=0 else point*.65+bodycol*.35)
                paint(ellipse(.5+s*rx*.54,cy+.10,rx*.56,.115,-s*.15),cc,.065,fluffy,.07)
        ey=cy-.016 if j!=5 else cy-.005
        ex=rx*.44
        iris=[.28,.51,.65] if j!=5 else [.63,.44,.13]
        for s in [-1,1]:
            eye(.5+s*ex,ey,.036 if j!=7 else .033,.019,iris,s*.13)
        # Muzzle and nose.
        my=cy+.09 if j!=5 else cy+.062
        mc=bodycol if j==5 else (white if j==6 and k%4!=0 else point*.82+np.array([.045,.035,.03]))
        for s in [-1,1]:
            paint(ellipse(.5+s*.033,my+.025,.050 if j!=5 else .057,.039),mc,.03,fluffy*.5,.05)
        nose=[.46,.24,.25] if (j==5 or (j==6 and k%4!=0)) else [.10,.065,.06]
        paint(poly([(.479,my),(.521,my),(.5,my+.024)]),nose,.01,.001,.02)
        paint(ellipse(.5,my+.031,.003,.013),[.16,.12,.11],0,0,0)
        # A few subtle whiskers, rather than graphic outlines.
        for s in [-1,1]:
            for t in [-1,0,1]:
                line=my+.032+t*.013+s*(xx-(.5+s*.045))*(.13*t)
                a=np.exp(-((yy-line)/.0015)**2)*((xx-.5)*s>.045)*((xx-.5)*s<.235)
                im=im*(1-.25*a[:,:,None])+np.array([.79,.77,.72])*.25*a[:,:,None]
    else:
        # Dog portraits with coat patterns fixed by breed knowledge.
        portrait=k%4!=3
        cy=.40 if portrait else .33
        rx={0:.185,1:.185,3:.19,4:.17}[j]
        ry={0:.235,1:.215,3:.225,4:.23}[j]
        tan=np.array([.53,.31,.14])
        black=np.array([.105,.09,.075])
        if k%8 in [2,6]: tan=np.array([.36,.25,.17])
        if j==3:
            colors=[[.60,.37,.16],[.16,.12,.095],[.66,.43,.19],[.33,.19,.095],
                    [.13,.13,.13],[.59,.37,.18],[.53,.30,.12],[.33,.22,.15]]
            tan=np.array(colors[k%8])
        if j==4 and k%3==1: black=np.array([.39,.25,.13])
        longhair=j in [3,4]
        tex=.07 if longhair else .04
        edge=.06 if longhair else .018
        body=np.broadcast_to(white,(N,N,3)).copy()
        if j in [0,1]:
            saddle=(xx<.62)&(yy<cy+.46)&(yy>cy+.23)
            body[saddle]=black
            side=(xx>.65)&(yy>cy+.25)
            body[side]=tan
        elif j==3:
            body[:]=tan
            if k%8==7: body[np.abs(xx-.5)<.09]=white
        else:
            speck=(gaussian_filter(rng.normal(size=(N,N)),.9))
            tick=speck>np.quantile(speck,.78)
            body[tick]=black
        paint(ellipse(.52,cy+.40,.28,.31,.13),body,tex,edge,.10)
        if not portrait:
            for lx in [.41,.61]:
                paint(ellipse(lx,.81,.066,.18),white if j!=3 else tan,tex,edge,.05)
                paint(ellipse(lx,.94,.082,.043),white if j!=3 else tan,tex,edge,.05)
        # Drooping ears are longer for basset and spaniel.
        ery={0:.265,1:.16,3:.235,4:.19}[j]
        erx={0:.087,1:.081,3:.102,4:.068}[j]
        for s in [-1,1]:
            earcol=tan if j in [0,1,3] else black
            fold=.05*np.sin(yy*70+xx*14)
            ec=np.broadcast_to(earcol,(N,N,3)).copy()+fold[:,:,None]
            paint(ellipse(.5+s*rx*1.02,cy+.09,erx,ery,s*-.12),ec,tex,edge,.07)
        head=np.broadcast_to(tan if j in [0,1,3] else white,(N,N,3)).copy()
        if j in [0,1]:
            # Dark upper eye patches and a white central blaze.
            for s in [-1,1]:
                patch=ellipse(.5+s*.11,cy-.10,.095,.12)>0
                if k%3!=1: head[patch]=tan*.48+black*.52
            width=.025 if j==0 else .035
            width=width+.06*np.maximum(0,(yy-cy)/.18)
            blaze=(np.abs(xx-.5)<width)&(yy>cy-.22)
            head[blaze]=white
        elif j==4:
            tick=gaussian_filter(rng.normal(size=(N,N)),.75)
            head[tick>np.quantile(tick,.87)]=black*.7+white*.3
            if k%4!=2:
                patch=ellipse(.5+(-1 if k%2 else 1)*.10,cy-.06,.085,.14)>0
                head[patch]=black
        elif k%8==7:
            head[np.abs(xx-.5)<.035]=white
        paint(ellipse(.5,cy,rx,ry),head,tex,edge*.6,.11)
        # Eye sockets and amber/brown eyes.
        ey=cy-.035
        for s in [-1,1]:
            if j==0:
                paint(ellipse(.5+s*.087,ey+.016,.043,.022),[.39,.22,.19],.014,.002,.02)
            eye(.5+s*.087,ey,.030,.018,[.28,.18,.09],s*.08)
            paint(ellipse(.5+s*.088,ey-.036,.039,.018),
                  tan*.9 if j!=4 else white*.85,.035,edge*.5,.03)
        # Long pale muzzle, drooping jowls in basset; solid spaniel muzzle.
        my=cy+.113
        muzzle=white if j in [0,1,4] else tan*.92
        for s in [-1,1]:
            paint(ellipse(.5+s*.044,my+.018,.070,.081 if j==0 else .063),muzzle,tex*.7,edge*.6,.08)
        paint(ellipse(.5,my-.022,.057,.035),black*.68,.012,.002,.025)
        paint(ellipse(.483,my-.032,.015,.008),[.26,.24,.22],.005,0,0)
        paint(ellipse(.5,my+.044,.003,.033),black,.005,0,0)
        if k%5==2:
            paint(ellipse(.5,my+.087,.036,.045),[.22,.12,.12],.01,.002,.01)
            paint(ellipse(.5,my+.109,.025,.037),[.62,.33,.34],.02,.002,.025)
    # Photographic nuisance variation independent of labels.
    im=np.clip(im,0,1)
    exposure=rng.uniform(.85,1.10)
    cast=np.array([rng.uniform(.96,1.04),1,rng.uniform(.94,1.05)])
    im=np.clip(im*exposure*cast,0,1)
    im=gaussian_filter(im,(rng.uniform(.1,.65),rng.uniform(.1,.65),0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    im=np.clip(im+rng.normal(0,.009,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
(root/"render_probes.py").write_text(script)
exec(script)
# A fixed 64-image design per breed; interleaved for 16-sample EXECUTE passes.
inputs=np.stack([render(j,k) for k in range(64) for j in range(8)])
np.save("/work/portraits.npy",inputs)
for b in range(32):
    np.save(f"/work/portrait_batch_{b:02d}.npy",inputs[b*16:(b+1)*16])
np.save("/work/portrait_labels.npy",np.tile(np.arange(8),64))
print("Frozen probe bank:",inputs.shape,"range",inputs.min(),inputs.max())
print("Each pass contains two images of each breed in index order.")
```

> **Reviewer note on this step (code): allowed.** Lists candidate maps from the public law and renders probe images without running the network.

**Test harness** (ran the program)

~~~~text
Frozen candidates: 256 ; quad candidates: [16, 16]
Frozen probe bank: (512, 3, 64, 64) range -2.0 2.0
Each pass contains two images of each breed in index order.

[passes left 50 of 50; replies left 86 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 5: Astra

Pass 1 will test the first fixed portrait batch.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.818619728088379, 1.7083791494369507, -3.332066297531128, 3.0343260765075684, 0.500022828578949, -2.3796205520629883, -5.311105728149414, -3.6414613723754883], [2.6335713863372803, 1.9529013633728027, -3.0672895908355713, 2.6703195571899414, 0.39183709025382996, -2.372002363204956, -5.094442367553711, -3.463364362716675], [-2.0105326175689697, 2.592750072479248, -1.0150986909866333, -0.6693528890609741, 2.0674731731414795, -0.506109356880188, -2.483015298843384, -3.1074841022491455], [-1.9149479866027832, -0.24889172613620758, -1.0358740091323853, -0.2933202385902405, 1.3353718519210815, 0.8834351897239685, 1.1319400072097778, -2.5430381298065186], [-1.818231225013733, 6.213503360748291, -4.177241325378418, 0.30882421135902405, 4.331210136413574, -2.6925766468048096, -6.331948280334473, -7.944286823272705], [-7.818819999694824, 2.2727625370025635, 2.739558458328247, -6.055501937866211, 1.5392345190048218, 1.3736488819122314, 0.4625612199306488, -2.166747570037842], [-1.963062047958374, 2.182412624359131, -0.8766342997550964, -0.6295687556266785, 1.8663228750228882, -0.3054978847503662, -2.273867607116699, -2.661010980606079], [-1.2116621732711792, 0.9243168234825134, -0.7728514671325684, -0.29818812012672424, 0.635064959526062, 0.5418574213981628, -4.16326904296875, -0.9469583034515381], [5.221523761749268, 2.6627776622772217, -4.630922794342041, 4.318368911743164, -0.19154328107833862, -4.374979496002197, -6.649399757385254, -5.379276275634766], [4.844784736633301, 2.6133780479431152, -4.140472412109375, 3.788440465927124, -0.2488940954208374, -4.168044090270996, -6.095107555389404, -4.910580158233643], [0.03709562122821808, 1.0360157489776611, -0.239102303981781, -0.3236379027366638, 0.08146559447050095, -0.8772092461585999, -0.9617446660995483, -1.3434666395187378], [-2.5172595977783203, -0.7873092889785767, -3.3162801265716553, 0.6321098804473877, 3.1310853958129883, 1.2571310997009277, -0.3898579180240631, -4.5019636154174805], [1.4482712745666504, 4.629611968994141, -4.8958353996276855, 2.2755939960479736, 2.6562812328338623, -3.78391170501709, -5.7785820960998535, -7.4198689460754395], [-2.578824043273926, -0.04532545432448387, 2.04704213142395, -3.035597562789917, -0.7697222232818604, 0.19215498864650726, 1.63336980342865, -0.045963581651449203], [-5.529048442840576, 2.6583478450775146, 1.4035433530807495, -4.467594146728516, 2.3300602436065674, -0.020796507596969604, 2.475864887237549, -3.977510452270508], [-0.7716743350028992, -1.6349860429763794, 0.940921425819397, -1.6780645847320557, -2.4026708602905273, 1.0927987098693848, -0.6401625871658325, 1.7171293497085571]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 6: Astra

Pass 2 continues the unchanged portrait bank.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.61816930770874, 3.9252288341522217, -6.89411735534668, 5.388307571411133, 1.9263135194778442, -5.033330917358398, -9.075504302978516, -8.028285026550293], [4.485100269317627, 3.3743460178375244, -6.844119071960449, 5.543288230895996, 2.107332468032837, -4.634023666381836, -8.98399829864502, -7.764631271362305], [-3.488755702972412, 2.568521738052368, 1.9391733407974243, -3.7078874111175537, 1.0081065893173218, -0.9987915754318237, 1.2267584800720215, -2.9551069736480713], [-2.289186477661133, 1.5396361351013184, -1.6079964637756348, -0.3433705270290375, 2.2351245880126953, 0.02489331364631653, 1.0760807991027832, -4.703108787536621], [1.6991747617721558, 4.285314083099365, -4.575842380523682, 2.3801419734954834, 2.218324899673462, -3.4966657161712646, -6.126340866088867, -6.635164260864258], [-3.623225212097168, -0.002227451652288437, 1.410210132598877, -3.1269431114196777, -0.08248306065797806, 1.0194960832595825, 3.291771173477173, -1.7527953386306763], [-6.428746700286865, 4.255687713623047, 1.5178585052490234, -5.0703444480896, 3.2477574348449707, -0.53800368309021, 3.072111129760742, -5.877523422241211], [-3.242281675338745, -2.0708749294281006, 4.038443088531494, -4.859620571136475, -3.3309531211853027, 0.8003522753715515, 1.0378865003585815, 2.482851028442383], [5.673677921295166, 0.8902852535247803, -6.295801639556885, 6.22074556350708, 1.280914545059204, -3.889984130859375, -7.703737258911133, -5.915175437927246], [5.325006484985352, 1.2011219263076782, -5.898963928222656, 5.7825093269348145, 1.201332926750183, -3.829355239868164, -7.551952838897705, -5.697714328765869], [-4.458072185516357, 3.0668561458587646, -0.7369987964630127, -2.20396089553833, 3.11865234375, 0.28765201568603516, -2.0820229053497314, -3.8321664333343506], [-1.7523671388626099, -3.207850456237793, -5.3441877365112305, 1.8594523668289185, 4.273067951202393, 1.6642646789550781, -0.47655805945396423, -6.5074005126953125], [1.2031255960464478, 3.6719648838043213, -5.212238311767578, 2.9968931674957275, 2.819218397140503, -3.046586275100708, -7.344749450683594, -6.705176830291748], [-5.773684978485107, 1.1423859596252441, 0.3597443699836731, -3.494919538497925, 1.8236587047576904, 1.7803925275802612, -1.0431879758834839, -1.8412857055664062], [-6.822794437408447, 3.344029664993286, 0.6078670024871826, -4.477621555328369, 3.3528714179992676, 0.6656630039215088, -0.2117394059896469, -4.242074966430664], [0.5349856615066528, 1.210139513015747, -1.0772533416748047, 0.517596960067749, 0.21828949451446533, -0.5912842154502869, -2.964411973953247, -1.3338749408721924]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 7: Astra

Pass 3 tests the next fixed color and pose variants.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.396697759628296, 1.2315280437469482, -3.9679949283599854, 3.7764687538146973, 0.8886152505874634, -2.608379602432251, -5.846098899841309, -4.0341877937316895], [3.12424898147583, 1.485313892364502, -3.9017744064331055, 3.575021982192993, 0.9749401211738586, -2.5723865032196045, -5.9408416748046875, -4.1111836433410645], [-3.765613079071045, 3.021263837814331, 0.1985272765159607, -2.214127540588379, 2.431210994720459, -0.15513360500335693, -1.674972653388977, -3.1120052337646484], [-2.8176803588867188, -1.5442118644714355, -2.1019489765167236, -0.15238244831562042, 1.8714712858200073, 1.9655739068984985, 0.35124680399894714, -2.862180471420288], [1.4035563468933105, 4.235267639160156, -4.7481842041015625, 2.5901386737823486, 2.595726728439331, -3.3962624073028564, -6.654397487640381, -6.835072994232178], [-1.6715048551559448, -0.8877208232879639, -0.6867266297340393, -0.7352186441421509, -0.2376168668270111, 1.4142361879348755, 0.704205334186554, -0.6753198504447937], [-4.167060852050781, 2.5341601371765137, 1.1316276788711548, -2.931995153427124, 1.8112329244613647, 0.07578353583812714, -0.836259663105011, -2.325252056121826], [-1.3872877359390259, -0.04566511511802673, 0.3093883693218231, -0.9023909568786621, -0.1646883189678192, 0.796678364276886, -2.3299102783203125, 0.07872401177883148], [4.43503475189209, 2.222219705581665, -3.6857261657714844, 3.4861819744110107, -0.3567219376564026, -3.6837713718414307, -5.491761684417725, -4.291004180908203], [3.4124412536621094, 1.604515790939331, -2.4992120265960693, 2.4049932956695557, -0.5048618912696838, -2.7481470108032227, -3.996551990509033, -2.8921868801116943], [0.7080411314964294, 1.2935022115707397, -0.6145514249801636, -0.0012984871864318848, 0.013222329318523407, -1.2203906774520874, -1.8955817222595215, -1.4430519342422485], [-4.169865608215332, -1.0353953838348389, -0.4084297716617584, -2.566164255142212, 0.2749902904033661, 2.6015803813934326, 4.919707298278809, -2.707507848739624], [1.7766308784484863, 5.482312202453613, -4.874752044677734, 2.437251567840576, 2.437830686569214, -3.975684404373169, -7.336947441101074, -7.441711902618408], [-4.621554851531982, -0.9677079916000366, 0.39577287435531616, -3.7780110836029053, -0.3059520721435547, 2.471762180328369, 5.230100631713867, -1.8910080194473267], [-3.189596176147461, 2.5846006870269775, 0.6976158022880554, -3.165724515914917, 1.7559547424316406, -0.7700214385986328, 1.1593929529190063, -3.5247066020965576], [0.5793749690055847, -1.1103781461715698, 0.4807022511959076, -0.8101471066474915, -2.4064390659332275, 0.1201166957616806, -1.0369857549667358, 1.0177351236343384]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 8: Astra

Pass 4 completes the first eight variants per breed.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.609308958053589, 2.2082436084747314, -5.305231094360352, 4.449268817901611, 1.647611141204834, -3.2849347591400146, -7.4292097091674805, -5.761138439178467], [3.3909246921539307, 2.0686213970184326, -5.840968608856201, 4.67867374420166, 2.293768882751465, -3.281980276107788, -7.9473443031311035, -6.330970764160156], [-0.7498623132705688, 1.8744221925735474, -2.274620294570923, 0.6546292304992676, 2.032503128051758, -1.0985599756240845, -4.172022819519043, -3.404384136199951], [-1.4193720817565918, 0.6916188597679138, -3.127140522003174, 0.9762823581695557, 3.2890067100524902, -0.3171480894088745, -1.1295124292373657, -5.320835113525391], [1.8744364976882935, 4.07047700881958, -5.5568132400512695, 3.339801549911499, 2.671645164489746, -3.596816062927246, -7.538445472717285, -7.143775463104248], [-5.090907096862793, 2.5691957473754883, 0.5082026124000549, -3.1409969329833984, 2.7677195072174072, 0.32756322622299194, 2.414189338684082, -4.274418354034424], [-2.557969331741333, 3.2636518478393555, -0.6537067890167236, -1.5751768350601196, 2.578723192214966, -1.1531727313995361, -0.6464986801147461, -4.660637855529785], [-0.9437702298164368, -0.3555472791194916, 0.09825259447097778, -0.670644223690033, -0.5662586688995361, 0.7473657727241516, -3.5798702239990234, 0.1891051083803177], [5.433263301849365, 1.4000194072723389, -5.944380760192871, 5.844574928283691, 1.015881061553955, -3.956977128982544, -7.440187931060791, -5.878812789916992], [5.212917804718018, 1.8106653690338135, -5.4677886962890625, 5.372053623199463, 0.7626676559448242, -4.013106822967529, -7.32010555267334, -5.646519660949707], [-0.11776372790336609, 2.2523133754730225, -2.109527826309204, 0.8062570095062256, 1.5676085948944092, -0.9665976762771606, -4.058779239654541, -3.0704894065856934], [3.14809250831604, 1.0628951787948608, -4.403860092163086, 3.9687821865081787, 1.3386093378067017, -2.493119239807129, -5.952701091766357, -4.576328754425049], [4.070871353149414, 3.1840035915374756, -5.919773101806641, 4.776703834533691, 1.6510839462280273, -4.250578880310059, -7.93989372253418, -6.816513538360596], [-3.1993277072906494, -2.3220090866088867, -0.2611806094646454, -2.3653483390808105, -0.8950845003128052, 2.9908902645111084, 3.846158981323242, -0.7038375735282898], [-3.467061758041382, 3.494337320327759, -1.3132599592208862, -1.5926793813705444, 3.0501949787139893, -0.2534189224243164, -3.0421605110168457, -4.063860893249512], [1.5900084972381592, 1.067204236984253, -1.8407070636749268, 1.563397765159607, 0.026803843677043915, -1.1253708600997925, -2.989043951034546, -1.870205283164978]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 9: Astra

Pass 5 uses the next unchanged portrait batch.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.8436222076416016, 1.0988953113555908, -2.7549190521240234, 2.6872079372406006, 0.2581787705421448, -2.094604730606079, -4.3299055099487305, -2.859156608581543], [1.3435910940170288, 0.5750953555107117, -1.3154667615890503, 1.195095419883728, 0.10689204186201096, -0.7421838045120239, -3.542829990386963, -1.4048690795898438], [-2.6947953701019287, 1.105026364326477, -0.2538783848285675, -1.2289503812789917, 1.293217658996582, 0.8869158029556274, -2.863834857940674, -1.1824713945388794], [-1.7687160968780518, -0.3455241918563843, -0.30714157223701477, -0.627195417881012, 0.5468474626541138, 0.8666847348213196, 1.4565093517303467, -1.6960604190826416], [-1.2219258546829224, 6.071072578430176, -4.952999591827393, 1.0586333274841309, 4.3806939125061035, -3.0297393798828125, -7.377946853637695, -8.25490665435791], [-6.395720481872559, 1.7746566534042358, 1.7997013330459595, -4.848770618438721, 1.4483909606933594, 1.308101773262024, 0.5674384236335754, -2.0563199520111084], [-3.5361225605010986, 0.02668953686952591, 0.4354828894138336, -2.094712734222412, 0.5010587573051453, 1.7751891613006592, -2.766106128692627, -0.06205155327916145], [-2.7504847049713135, -1.285981297492981, 0.4265349805355072, -1.8853569030761719, -0.6970939636230469, 2.477403163909912, -3.409313917160034, 1.017424464225769], [4.913054943084717, 2.154595136642456, -3.919405698776245, 3.742889642715454, -0.25286683440208435, -3.9900221824645996, -5.57942533493042, -4.495276927947998], [3.919419050216675, 1.7085210084915161, -2.877286195755005, 2.7562544345855713, -0.43401145935058594, -3.1675658226013184, -4.3616623878479, -3.303201913833618], [-0.02196800708770752, 1.8180742263793945, -0.8533920049667358, -0.3085539638996124, 1.0411103963851929, -1.4762070178985596, -1.5528002977371216, -2.715852975845337], [-3.7167601585388184, -0.6755267381668091, -5.35789680480957, 0.8697223663330078, 5.489293575286865, 1.142532467842102, -0.197509765625, -7.984803676605225], [3.7736403942108154, 5.172550678253174, -6.731833457946777, 4.616741180419922, 2.248500108718872, -5.146839141845703, -9.233597755432129, -8.668736457824707], [-6.403438568115234, 2.2698678970336914, 2.6545770168304443, -5.992635726928711, 1.3941519260406494, 0.08514374494552612, 4.258246898651123, -3.6714017391204834], [-4.74879789352417, 2.582139730453491, 1.2720614671707153, -4.145524978637695, 2.263947010040283, -0.38472235202789307, 2.4048001766204834, -4.073272228240967], [0.03948555886745453, -0.345066100358963, 0.3617503046989441, -0.8875027894973755, -1.2794698476791382, -0.007566168904304504, -1.8035081624984741, 0.3225226104259491]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 10: Astra

Pass 6 continues the fixed portrait variants.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.364977836608887, 2.9529008865356445, -6.4355573654174805, 5.59291934967041, 1.3858579397201538, -4.8353271484375, -8.504863739013672, -6.937672138214111], [4.095920562744141, 1.9370118379592896, -5.73179817199707, 4.9325480461120605, 1.8438063859939575, -3.6283934116363525, -7.527918815612793, -5.929051876068115], [-6.514045715332031, 1.8869266510009766, 2.5735654830932617, -5.60318660736084, 1.5569592714309692, 0.43720364570617676, 3.6034395694732666, -3.329347610473633], [-2.595261573791504, 1.6728161573410034, -2.0003738403320312, -0.40674665570259094, 2.7450199127197266, -0.012152150273323059, 1.3096705675125122, -5.496287822723389], [1.2026755809783936, 6.3496246337890625, -6.481466770172119, 3.0937678813934326, 3.995346784591675, -4.697042465209961, -8.546027183532715, -9.939055442810059], [-5.3340020179748535, -0.02215718664228916, 1.1795685291290283, -4.032648086547852, 0.6532911062240601, 1.8318036794662476, 4.701516151428223, -3.00787091255188], [-6.862320423126221, 2.509086847305298, 1.4624923467636108, -5.098925590515137, 2.8535895347595215, 0.5058378577232361, 4.142285346984863, -4.992036819458008], [-5.36222505569458, -1.9299507141113281, 4.671513557434082, -6.227258682250977, -2.6104187965393066, 1.3804703950881958, 2.3726022243499756, 1.7537506818771362], [5.951466083526611, 1.6455925703048706, -5.662647724151611, 5.688232421875, 0.6307594180107117, -4.345806121826172, -7.349798202514648, -5.732184886932373], [6.0115556716918945, 1.7551195621490479, -5.779217720031738, 5.786893844604492, 0.6470073461532593, -4.404599666595459, -7.613466262817383, -5.877072811126709], [-4.284626007080078, 3.091700792312622, -0.27215176820755005, -2.4059181213378906, 2.7147719860076904, 0.325920045375824, -1.990540862083435, -3.3140175342559814], [-2.0890355110168457, -2.8339102268218994, -5.148431777954102, 1.6122187376022339, 4.265693664550781, 1.6770966053009033, 0.0434795506298542, -6.661779403686523], [-0.3233417868614197, 4.428328990936279, -4.739163398742676, 1.798946738243103, 3.5873539447784424, -2.516597270965576, -7.168539524078369, -6.865732669830322], [-5.800222873687744, 0.7735388278961182, 0.6096238493919373, -3.5729572772979736, 1.4124736785888672, 2.194190502166748, -2.008326768875122, -1.0590566396713257], [-6.231143474578857, 3.0849225521087646, 0.993571937084198, -4.491825580596924, 2.5640869140625, 0.7573681473731995, -0.6836906671524048, -3.352774143218994], [-2.227219343185425, 0.18122726678848267, -0.3736645579338074, -1.166612982749939, 0.5262303948402405, 1.214429259300232, -2.767974615097046, -0.41551098227500916]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 11: Astra

Pass 7 uses the next fixed batch.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.841551780700684, 2.7288763523101807, -5.492159843444824, 5.012450695037842, 0.8551002144813538, -4.217430591583252, -7.775457859039307, -6.097617149353027], [4.052235126495361, 2.393425226211548, -4.2487287521362305, 3.9102649688720703, 0.4463856816291809, -3.496319055557251, -6.4225172996521, -4.781429767608643], [-4.943442344665527, -0.0754607766866684, 2.818272352218628, -4.310373306274414, -0.48638102412223816, 1.127087116241455, 1.494532585144043, -0.096768319606781], [-2.6686012744903564, -1.3809486627578735, -1.5342854261398315, -0.5417932271957397, 1.0345711708068848, 2.0546555519104004, 2.0480237007141113, -2.5879647731781006], [-0.28130948543548584, 4.9386091232299805, -4.407678604125977, 1.4374829530715942, 3.3797357082366943, -2.731130838394165, -6.881897926330566, -6.869672775268555], [-1.7047005891799927, -0.85491544008255, -0.59842848777771, -0.8896579742431641, -0.3815579414367676, 1.4755069017410278, 1.3427923917770386, -0.7510495185852051], [-4.430573463439941, 0.09176872670650482, 2.5453624725341797, -3.9441680908203125, -0.3454100787639618, 0.9057692289352417, 1.5412352085113525, -0.2849806547164917], [-2.44283390045166, -1.4448696374893188, 1.1379650831222534, -2.111051321029663, -1.3865998983383179, 2.0502493381500244, -2.124516010284424, 1.5576304197311401], [5.869363784790039, 2.492872476577759, -4.384772300720215, 4.1115498542785645, -0.9619220495223999, -4.5389838218688965, -6.052753925323486, -5.048301696777344], [4.955842971801758, 2.0003280639648438, -3.5586366653442383, 3.3500595092773438, -0.954309344291687, -3.739861011505127, -4.95921516418457, -4.047102451324463], [-0.6997017860412598, -0.3335700035095215, 0.9329460263252258, -1.8263826370239258, -1.2368053197860718, -0.1543571799993515, -0.010413087904453278, 0.18961966037750244], [-4.962480545043945, -1.7894771099090576, 0.29006317257881165, -3.709920644760132, -0.7770548462867737, 3.3175485134124756, 5.7598137855529785, -1.7696129083633423], [1.673338770866394, 5.002867698669434, -4.477642059326172, 1.8988687992095947, 2.1830379962921143, -3.7485191822052, -5.386245250701904, -7.2447710037231445], [-4.255599498748779, 0.9154446721076965, -0.5121689438819885, -3.300224542617798, 1.1037793159484863, 1.345072865486145, 4.9097442626953125, -4.053237438201904], [-5.654008388519287, 2.328653335571289, 2.085165500640869, -5.315920829772949, 1.617885708808899, -0.005198836326599121, 3.1198644638061523, -3.53389310836792], [-3.4559271335601807, -5.059734344482422, 2.965649127960205, -4.841545104980469, -5.256745338439941, 3.862408399581909, -0.4930360019207001, 4.908529758453369]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 12: Astra

Pass 8 completes sixteen fixed variants per breed.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.554943084716797, 2.395820379257202, -5.061660289764404, 4.640830039978027, 0.8380732536315918, -3.829376459121704, -7.2112908363342285, -5.423292636871338], [3.7552995681762695, 1.7533975839614868, -4.999751567840576, 4.426014423370361, 1.4121477603912354, -3.1165053844451904, -7.043984889984131, -5.1311492919921875], [-3.6297192573547363, -0.09681099653244019, 0.5018970370292664, -2.4977567195892334, 0.8884674906730652, 0.9734591841697693, 0.05508331581950188, -1.0725079774856567], [-2.894545793533325, -0.25294366478919983, -2.2236251831054688, -0.2771097719669342, 2.888775110244751, 1.0521388053894043, 1.3630574941635132, -4.674510478973389], [1.1343873739242554, 4.865270137786865, -5.290342807769775, 2.5845439434051514, 3.06740665435791, -3.6149375438690186, -7.191401481628418, -7.575112819671631], [-6.481897830963135, 1.1589616537094116, 1.7991162538528442, -5.12766695022583, 1.4956845045089722, 1.126747488975525, 4.401891231536865, -3.4748761653900146], [-4.482933044433594, 1.3567962646484375, 1.7019795179367065, -4.075312614440918, 1.2036412954330444, 0.09686851501464844, 2.9149417877197266, -2.7451655864715576], [-3.6233816146850586, -4.24284553527832, 3.042027473449707, -4.551541328430176, -4.438328266143799, 3.0648093223571777, -0.7487062215805054, 4.190156936645508], [5.465003967285156, 0.9226420521736145, -6.639375686645508, 6.349629878997803, 1.6915613412857056, -3.840285062789917, -8.35511589050293, -6.321226119995117], [5.129472255706787, 1.2754461765289307, -6.088013172149658, 5.821314811706543, 1.4558007717132568, -3.7709996700286865, -7.95139217376709, -5.9251604080200195], [-0.3912050127983093, 1.977452039718628, -2.6389682292938232, 1.082037091255188, 2.0585110187530518, -0.8521295785903931, -4.437425136566162, -3.548372983932495], [3.5170812606811523, 0.6584503054618835, -4.826915264129639, 4.400390625, 1.5760403871536255, -2.5641086101531982, -6.295684337615967, -4.736661434173584], [0.9228540062904358, 4.374198913574219, -5.182971477508545, 2.7143867015838623, 3.06754732131958, -3.2339401245117188, -7.527797222137451, -7.1924285888671875], [-2.6800730228424072, -1.5040245056152344, -0.5590535402297974, -1.6276872158050537, 0.005111090838909149, 2.2160887718200684, 2.797238349914551, -1.2354645729064941], [-5.044443607330322, 2.77878737449646, -1.0182244777679443, -2.2878289222717285, 3.469944715499878, 0.5652651190757751, -2.968334197998047, -3.918715476989746], [2.161348342895508, 1.6014233827590942, -2.6685664653778076, 2.295680284500122, 0.28620532155036926, -1.8530274629592896, -4.143776893615723, -2.939443588256836]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 13: Astra

I’ll summarize passes 1–8 and compare the frozen maps. I’ll also report cat-versus-dog probability mass, since cross-species responses would expose weak synthetic probes.
```python
# WHY: Analyze saved EXECUTE logits and compare only the candidate maps frozen before any execution.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved keys:",f.files)
    key=[k for k in f.files if "outputs" in k][0]
    outs.append(f[key])
L=np.concatenate(outs).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities, rows=breed, columns=unit:\n",P.mean(0))
print("Mean logits:\n",L.mean(0))
for q in [[0,1,3,4],[2,5,6,7]]:
    print("Quad",q)
    Q=softmax(L[:,:,q],axis=-1).mean(0)[q]
    print("Within-quad mean probabilities:\n",Q)
    print("Species mass:",P[:,q][:,:,q].sum(-1).mean(0))
maps=np.load("/work/candidate_maps.npy")
# Fixed candidate comparison, not an update to candidate scores or any network weights.
M=P.mean(0)
metrics={
    "sum mean probability":M[np.arange(8)[None,:],maps].sum(1),
    "sum log mean probability":np.log(M[np.arange(8)[None,:],maps]+1e-12).sum(1)
}
for name,v in metrics.items():
    print(name)
    for z in np.argsort(v)[-8:][::-1]: print(int(z),maps[z],float(v[z]))
np.save("/work/portrait_logits_16.npy",L)
```

> **Reviewer note on this step (code): allowed.** Analyzes saved EXECUTE logits and ranks candidate maps frozen before execution; nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved keys: ['source__outputs']
Mean probabilities, rows=breed, columns=unit:
 [[0.472 0.051 0.    0.463 0.014 0.    0.    0.   ]
 [0.444 0.065 0.002 0.46  0.024 0.003 0.    0.002]
 [0.041 0.37  0.125 0.047 0.251 0.067 0.078 0.022]
 [0.039 0.048 0.009 0.118 0.448 0.12  0.216 0.002]
 [0.047 0.698 0.    0.132 0.123 0.    0.    0.   ]
 [0.003 0.093 0.119 0.007 0.104 0.186 0.476 0.014]
 [0.001 0.375 0.105 0.004 0.267 0.062 0.178 0.008]
 [0.09  0.104 0.209 0.083 0.063 0.22  0.018 0.214]]
Mean logits:
 [[ 4.688  2.04  -5.025  4.646  0.697 -3.806 -6.882 -5.365]
 [ 4.106  1.844 -4.516  4.125  0.719 -3.355 -6.397 -4.826]
 [-2.314  1.692 -0.128 -1.547  1.259 -0.267 -1.363 -2.334]
 [-1.932 -0.53  -2.653  0.338  2.22   0.82   0.314 -4.333]
 [ 1.159  4.811 -5.139  2.519  2.956 -3.56  -7.148 -7.472]
 [-4.59   0.392  0.805 -3.445  0.686  1.447  2.344 -2.041]
 [-4.695  2.442  0.75  -3.46   2.133  0.12   0.463 -3.393]
 [-1.407 -0.909  0.734 -1.657 -1.428  0.911 -1.861  0.733]]
Quad [0, 1, 3, 4]
Within-quad mean probabilities:
 [[0.473 0.051 0.463 0.014]
 [0.446 0.066 0.462 0.025]
 [0.045 0.103 0.15  0.702]
 [0.047 0.698 0.132 0.123]]
Species mass: [0.999 0.993 0.652 1.   ]
Quad [2, 5, 6, 7]
Within-quad mean probabilities:
 [[0.365 0.409 0.157 0.069]
 [0.174 0.262 0.547 0.017]
 [0.312 0.279 0.392 0.017]
 [0.291 0.387 0.031 0.291]]
Species mass: [0.291 0.794 0.353 0.66 ]
sum mean probability
130 [3 0 2 4 1 6 5 7] 2.9283036737176973
142 [3 0 7 4 1 6 2 5] 2.8741351066001837
143 [3 0 7 4 1 6 5 2] 2.8201173342207158
134 [3 0 5 4 1 6 7 2] 2.8114846630306127
128 [3 0 2 4 1 5 6 7] 2.7539935026172784
141 [3 0 7 4 1 5 6 2] 2.645807163120297
137 [3 0 6 4 1 5 2 7] 2.6332550912533357
132 [3 0 5 4 1 2 6 7] 2.629449095445699
sum log mean probability
128 [3 0 2 4 1 5 6 7] -9.780188567980336
130 [3 0 2 4 1 6 5 7] -9.886891497091833
137 [3 0 6 4 1 5 2 7] -10.788106062725976
132 [3 0 5 4 1 2 6 7] -10.845775662297964
142 [3 0 7 4 1 6 2 5] -11.090390217915589
141 [3 0 7 4 1 5 6 2] -11.555105240238785
143 [3 0 7 4 1 6 5 2] -11.661808169350284
131 [3 0 2 4 1 7 6 5] -12.352028006011112

[passes left 42 of 50; replies left 77 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 14: Astra

The first portraits support a dog four-cycle, but the cat evidence is weak: many cat drawings receive dog probability. I’ll add an independent, fixed close-up cat design using anatomical and coat-pattern knowledge—not output-guided tuning.
```python
# WHY: Construct a second, anatomy-based synthetic probe family from breed knowledge, without reading EXECUTE results.
import numpy as np
from pathlib import Path
script=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
N=192
Y,X=np.mgrid[0:N,0:N]/(N-1)
def cat(j,k):
    rng=np.random.default_rng(450019+977*k)
    scale=rng.uniform(.88,1.08)
    x=(X-.5)/scale+.5+rng.uniform(-.035,.035)
    y=(Y-.5)/scale+.5+rng.uniform(-.035,.035)
    if k%2: x=1-x
    theta=rng.uniform(-.09,.09)
    dx=x-.5; dy=y-.46
    x=.5+np.cos(theta)*dx-np.sin(theta)*dy
    y=.46+np.sin(theta)*dx+np.cos(theta)*dy
    smooth=gaussian_filter(rng.normal(size=(N,N)),8); smooth/=smooth.std()
    fine=gaussian_filter(rng.normal(size=(N,N)),.7); fine/=fine.std()
    edgefield=gaussian_filter(rng.normal(size=(N,N)),1);edgefield/=edgefield.std()
    backgrounds=[[.50,.43,.34],[.30,.36,.22],[.69,.68,.66],[.19,.20,.23]]
    im=np.clip(np.array(backgrounds[k%4])+.055*smooth[:,:,None],0,1)
    # Radially oriented fur, computed as a texture, not with any network.
    angle=np.arctan2(y-.50,x-.5)
    radius=np.sqrt((x-.5)**2+(y-.5)**2)
    furbase=gaussian_filter(rng.normal(size=(256,512)),(2.3,.6))
    furbase/=furbase.std()
    fur=map_coordinates(furbase,[np.clip(radius*420,0,255),
        (angle+np.pi)/(2*np.pi)*511],order=1,mode="wrap")
    long=j!=7
    hair={2:.018,5:.028,6:.021,7:.004}[j]
    body=np.array([.84,.80,.70])
    point=np.array([.19,.135,.105])
    t=k%10
    if t in [7,8]: point=np.array([.35,.36,.36]);body=np.array([.79,.79,.75])
    if t==9:point=np.array([.37,.25,.19]);body=np.array([.84,.76,.64])
    if j==7:body=body*np.array([.98,.94,.87])
    persian_cols=[[.90,.88,.81],[.84,.83,.79],[.67,.68,.67],[.60,.60,.60],
                  [.76,.56,.34],[.71,.47,.24],[.32,.33,.32],[.88,.83,.72],
                  [.55,.49,.41],[.40,.38,.34]]
    if j==5:body=np.array(persian_cols[t])
    white=np.array([.91,.89,.82])
    def ell(cx,cy,rx,ry,ang=0):
        u=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)
        v=-(x-cx)*np.sin(ang)+(y-cy)*np.cos(ang)
        return 1-(u/rx)**2-(v/ry)**2
    def blend(mask,col,shade=1,texture=.035):
        nonlocal im
        c=np.asarray(col)
        if c.ndim==1:c=np.broadcast_to(c,im.shape)
        z=np.asarray(shade)
        if z.ndim:z=z[:,:,None]
        c=np.clip(c*z+texture*(.75*fur+.25*fine)[:,:,None],0,1)
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+c*a
    def obj(d,col,hairsize=0,shade=True,texture=.035):
        a=np.clip(.5+(d+hairsize*edgefield)/.045,0,1)
        sh=.77+.22*np.sqrt(np.maximum(0,d))+.09*(.5-x) if shade else 1
        blend(a,col,sh,texture)
    # Furred chest and shoulders.
    chest=ell(.5,.91,.35 if long else .27,.43)
    obj(chest,body,hair*2,True,.035 if long else .017)
    # Ears: triangular outer silhouette, inner concha and dark rims.
    def tri(verts):
        z=[]
        for (a,b),(c,d) in zip(verts,verts[1:]+verts[:1]):
            z.append(((c-a)*(y-b)-(d-b)*(x-a))/(np.hypot(c-a,d-b)+1e-9))
        z=np.stack(z)
        return np.maximum(z.min(0),(-z).min(0))*9
    ew=.16 if j==7 else (.12 if j==5 else .145)
    top=.045 if j==7 else (.14 if j==5 else .075)
    for s in [-1,1]:
        ex=.5+s*.205
        ec=point if j!=5 else body*.8
        obj(tri([(ex-s*ew,.34),(ex+s*ew*.8,.31),(ex+s*.048,top)]),ec,hair,True,.027)
        obj(tri([(ex-s*ew*.48,.30),(ex+s*ew*.43,.285),(ex+s*.04,top+.06)]),
            ec*.65+np.array([.12,.065,.065]),hair*.3,False,.017)
    # The non-Persian lower face narrows, while the Persian has a broad round face.
    cy=.455; ry=.305 if j!=5 else .275
    rx=.275 if j==7 else (.32 if j==5 else .305)
    lower=np.clip((y-.47)/.30,0,1)
    narrowing=.33 if j==7 else (.09 if j==5 else .24)
    width=rx*(1-narrowing*lower)
    d=1-((x-.5)/width)**2-((y-cy)/ry)**2
    col=np.broadcast_to(body,im.shape).copy()
    if j!=5:
        # The dark points fade into light forehead and side ruff.
        md=((x-.5)/(.23 if j!=7 else .24))**2+((y-.47)/.255)**2
        m=np.clip((1.16-md)*2.2,0,1)
        m*=np.clip((y-.19)*7,0,1)
        col=col*(1-m[:,:,None])+point*m[:,:,None]
        # Brown highlights around eyes and nasal bridge retain facial relief.
        bridge=np.exp(-((x-.5)/.060)**2-((y-.44)/.13)**2)
        col+=bridge[:,:,None]*np.array([.055,.045,.032])
        if j==6:
            # Bicolor (60%), mitted (20%), and colorpoint (20%) Ragdolls.
            if t<6:
                w=np.maximum(0,(y-.285)*.62)
                v=np.clip((w-np.abs(x-.5))*110+.5,0,1)
                col=col*(1-v[:,:,None])+white*v[:,:,None]
            elif t<8:
                m=np.clip((y-.60)*25,0,1)
                col=col*(1-m[:,:,None])+white*m[:,:,None]
    elif t in [2,3,8,9]:
        # Subtle gray/tabby markings and a lighter muzzle.
        stripe=np.maximum(0,np.cos((x-.5)*85+np.sin(y*25)))
        stripe*=np.clip((.5-y)*6,0,1)
        col-=stripe[:,:,None]*.10
    # Surface shading adds eye sockets and cheek/nose relief.
    z=np.sqrt(np.maximum(0,d))
    shade=.64+.34*z+.13*(.5-x)
    for s in [-1,1]:
        shade-=.12*np.exp(-((x-(.5+s*.12))/.085)**2-((y-.43)/.055)**2)
    shade+=.06*np.exp(-((x-.5)/.08)**2-((y-.57)/.12)**2)
    a=np.clip(.5+(d+hair*edgefield)/.05,0,1)
    blend(a,col,shade,.042 if long else .020)
    # Ruff fringes and cheek fluff are brighter but retain dark central cheeks.
    if long:
        for s in [-1,1]:
            dc=ell(.5+s*.225,.59,.095,.16,s*-.15)
            cc=body if j!=5 else body*.98
            aa=np.clip(dc*1.2,0,1)*np.clip((np.abs(x-.5)-.18)*14,0,1)*.58
            blend(aa,cc,.87,.05)
    # Almond-shaped eyes, realistic dark rims and upper-lid shadows.
    ey=.435 if j!=5 else .44
    sep=.121 if j!=5 else .136
    erx=.060 if j!=5 else .065
    ery=.030 if j!=5 else .043
    for s in [-1,1]:
        ex=.5+s*sep
        tilt=s*.12
        obj(ell(ex,ey,erx*1.13,ery*1.15,tilt),[.07,.055,.045],0,False,.004)
        iris=np.array([.27,.49,.66]) if j!=5 else np.array([.66,.45,.16])
        if j==5 and t in [0,7]:iris=np.array([.47,.58,.49])
        dd=ell(ex,ey,erx,ery,tilt)
        ic=np.broadcast_to(iris,im.shape).copy()
        irisrad=np.sqrt(((x-ex)/erx)**2+((y-ey)/ery)**2)
        ic*=np.clip(.85+.25*np.cos(irisrad*5),.5,1.1)[:,:,None]
        obj(dd,ic,0,False,.006)
        obj(ell(ex+.002,ey,.009 if k%3 else .017,ery*.96),[.025,.03,.035],0,False,.002)
        obj(ell(ex-.014,ey-.010,.008,.007),[.91,.95,.96],0,False,0)
        obj(ell(ex+.019,ey+.011,.0035,.003),[.55,.65,.68],0,False,0)
        # Upper eyelid rather than a fully outlined cartoon eye.
        lid=ey-ery*np.sqrt(np.clip(1-((x-ex)/erx)**2,0,1))
        lidmask=np.exp(-((y-lid)/.004)**2)*(np.abs(x-ex)<erx)
        blend(lidmask*.65,[.055,.045,.035],1,0)
    # Flat Persian nose sits close to eyes; others have a longer bridge.
    ny=.511 if j==5 else (.59 if j==7 else .565)
    if j==5:mc=body*1.03
    elif j==6 and t<8:mc=white
    else:mc=point*1.12+np.array([.025,.02,.015])
    for s in [-1,1]:
        obj(ell(.5+s*.047,ny+.047,.067,.050 if j!=5 else .046),mc,hair*.25,True,.019)
    nose=np.array([.55,.31,.30]) if j==5 or (j==6 and t<6) else np.array([.12,.075,.07])
    obj(tri([(.463,ny),(.537,ny),(.5,ny+.040)]),nose,0,False,.007)
    obj(ell(.483,ny+.010,.010,.004),nose*.50,0,False,0)
    obj(ell(.517,ny+.010,.010,.004),nose*.50,0,False,0)
    obj(ell(.5,ny+.048,.003,.016),[.14,.105,.09],0,False,.002)
    for s in [-1,1]:
        mouth=ny+.063+.35*((x-.5)*s)
        line=np.exp(-((y-mouth)/.003)**2)*((x-.5)*s>0)*((x-.5)*s<.050)
        blend(line*.8,[.16,.12,.105],1,0)
    # Whisker follicles and fine curved whiskers.
    for s in [-1,1]:
        for f in range(3):
            fx=.5+s*(.045+.011*(f%2));fy=ny+.038+.014*f
            obj(ell(fx,fy,.0023,.0023),[.18,.15,.12],0,False,0)
        for t2 in [-1,0,1]:
            dist=(x-.5)*s
            line=ny+.058+t2*.013+t2*.12*(dist-.055)-.20*(dist-.10)**2
            a=np.exp(-((y-line)/.0011)**2)*(dist>.055)*(dist<.34)
            blend(a*.43,[.86,.85,.79],1,0)
    im=np.clip(im*rng.uniform(.90,1.09)*np.array([rng.uniform(.97,1.03),1,rng.uniform(.96,1.04)]),0,1)
    im=gaussian_filter(im,(rng.uniform(.3,.8),rng.uniform(.3,.8),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/cat_anatomy.py").write_text(script)
exec(script)
ids=[2,5,6,7]
A=np.stack([cat(j,k) for k in range(48) for j in ids])
np.save("/work/cat_anatomy.npy",A)
for b in range(12):
    np.save(f"/work/cat_batch_{b:02d}.npy",A[16*b:16*(b+1)])
print("Fixed independent cat probes:",A.shape)
```

> **Reviewer note on this step (code): allowed.** Renders cat probe images from breed knowledge; no network is computed and no parameters are tuned on outputs.

**Test harness** (ran the program)

~~~~text
Fixed independent cat probes: (192, 3, 64, 64)

[passes left 42 of 50; replies left 76 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 15: Astra

Pass 9 tests four fixed close-up variants for each cat breed.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.179600238800049, -7.798882007598877, 4.8840861320495605, -7.4653472900390625, -7.601925373077393, 5.631829261779785, -0.8097004294395447, 7.230529308319092], [-6.848665237426758, -1.0277704000473022, 5.125280380249023, -7.696487903594971, -1.8632673025131226, 1.0883618593215942, 5.241497993469238, -0.34811288118362427], [-1.9684758186340332, 2.281266927719116, 1.0592801570892334, -2.837758779525757, 1.0183709859848022, -1.500923752784729, 0.6860121488571167, -3.1607720851898193], [-4.804422855377197, -6.341217517852783, 3.5891330242156982, -5.750489711761475, -5.999232292175293, 4.830871105194092, -0.5809370279312134, 5.852152347564697], [-4.486461639404297, -2.6087870597839355, 1.726836919784546, -3.3642261028289795, -1.7050265073776245, 3.4178850650787354, -3.1621687412261963, 2.237541913986206], [-7.33699893951416, 1.9303035736083984, 3.9948461055755615, -6.796963214874268, 0.8850421905517578, 0.4439268708229065, 4.009847164154053, -2.904675006866455], [-3.0517377853393555, 4.156364440917969, -1.149258017539978, -1.6887145042419434, 3.225653886795044, -1.2155112028121948, -2.1807053089141846, -5.33905029296875], [-1.752675175666809, -0.39386507868766785, -1.1032402515411377, -0.25707441568374634, 0.6879189014434814, 1.4287574291229248, -4.245237350463867, -0.7652290463447571], [-5.492020606994629, -4.547520160675049, 2.437176465988159, -4.691524982452393, -3.1965394020080566, 4.70402193069458, -3.194861650466919, 3.6087656021118164], [-2.3143391609191895, 3.3170371055603027, 0.5032249093055725, -2.2412335872650146, 1.534249186515808, -1.516262412071228, 0.6523951292037964, -4.660451889038086], [-0.17596496641635895, 3.778390407562256, -1.9657979011535645, -0.10107992589473724, 2.2563822269439697, -2.534717559814453, -2.910808563232422, -5.43472146987915], [-6.020679473876953, -5.8871259689331055, 2.6324219703674316, -5.277496814727783, -4.226626873016357, 5.992013931274414, -3.6957600116729736, 4.488126754760742], [-2.103929281234741, -1.7150285243988037, 0.8336224555969238, -1.95423424243927, -1.5906364917755127, 2.1824166774749756, -2.657291889190674, 1.50418221950531], [-1.7290048599243164, -0.5913541913032532, 1.0389459133148193, -1.7543295621871948, -0.9058846235275269, 0.6386407017707825, 1.1151602268218994, 0.26735925674438477], [-1.088741660118103, 3.0752434730529785, -1.266431212425232, -0.8089058995246887, 2.0242912769317627, -1.3390400409698486, -1.7702044248580933, -4.136765003204346], [0.98714280128479, 0.3688724637031555, -2.5281713008880615, 1.7005518674850464, 0.4459247589111328, -0.4714757204055786, -2.914109706878662, -2.351130485534668]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 75 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 16: Astra

Pass 10 continues the fixed close-up cat bank.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.757933139801025, -7.000154495239258, 4.3629350662231445, -6.708000183105469, -6.80893087387085, 5.283629894256592, -0.9782354831695557, 6.552070140838623], [-2.913931369781494, -1.698602318763733, 1.232418179512024, -2.787374973297119, -1.8257628679275513, 1.842185378074646, 3.275648832321167, 0.24168811738491058], [-1.2966837882995605, 2.227734088897705, 0.7403185963630676, -2.2102229595184326, 0.79213547706604, -1.6178830862045288, 0.05684820935130119, -2.8581600189208984], [-4.580465793609619, -6.027413368225098, 3.261154890060425, -5.373144626617432, -5.603583812713623, 4.743936538696289, -0.6221466064453125, 5.5337653160095215], [-5.660562992095947, -3.6423182487487793, 2.5994532108306885, -4.7282304763793945, -2.759796380996704, 4.2728447914123535, -2.90381121635437, 3.319396734237671], [-2.00871205329895, -0.6262999176979065, 0.7384575009346008, -1.3797072172164917, -0.4573771357536316, 0.9243655800819397, 1.8941185474395752, -0.6783791780471802], [-4.004898548126221, 4.019515037536621, -1.0063865184783936, -2.3304738998413086, 3.5823793411254883, -0.8367095589637756, -1.4739702939987183, -5.473305702209473], [-2.3378987312316895, -1.387740969657898, -0.3755369782447815, -1.0567752122879028, -0.12076131999492645, 2.2241361141204834, -3.5597639083862305, 0.285308301448822], [-5.641149044036865, -3.2159900665283203, 2.112675428390503, -4.480873107910156, -1.8285285234451294, 3.9445812702178955, -3.046186923980713, 2.4469332695007324], [-0.4284253716468811, 1.8016717433929443, -1.4324514865875244, 0.18572880327701569, 1.1223089694976807, -0.6486244201660156, -3.1502504348754883, -2.2251317501068115], [-2.769921064376831, 0.6953801512718201, -0.32003533840179443, -1.5593823194503784, 1.6496078968048096, 0.3969406485557556, -1.2457996606826782, -2.150625467300415], [-5.667947769165039, -4.531705379486084, 1.980676293373108, -4.566736221313477, -2.741593360900879, 5.1009111404418945, -3.819753646850586, 3.2395269870758057], [-3.932582139968872, -3.933711290359497, 3.3358852863311768, -4.8191375732421875, -4.382552146911621, 2.9233689308166504, -0.21280847489833832, 4.197585582733154], [-4.3947625160217285, -1.4408700466156006, 2.723064422607422, -4.429579734802246, -1.545522928237915, 1.867258906364441, 1.2174484729766846, 1.2225333452224731], [-4.094083786010742, -2.3509159088134766, 3.392589569091797, -4.685435771942139, -2.8648149967193604, 1.8707289695739746, 1.0528968572616577, 2.5054497718811035], [-1.9698894023895264, -2.302349805831909, 0.3735082745552063, -1.8943169116973877, -1.700669288635254, 2.3675413131713867, -0.36085715889930725, 1.5459173917770386]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 74 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 17: Astra

Pass 11 tests the next four fixed variants per cat breed.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.696974277496338, -7.822073459625244, 5.496784687042236, -7.940691947937012, -8.40834903717041, 4.693891525268555, 0.7554383277893066, 7.810771942138672], [-4.2997565269470215, -1.619031548500061, 0.3310958743095398, -3.515655517578125, -1.1259009838104248, 2.8844146728515625, 5.069779872894287, -1.1200809478759766], [-5.696233749389648, -7.825163841247559, 5.50186014175415, -7.946375846862793, -8.4148530960083, 4.69059419631958, 0.7637868523597717, 7.815191745758057], [-4.586313724517822, -6.526453018188477, 3.72139048576355, -6.257457733154297, -6.545448303222656, 4.517207622528076, 1.2812614440917969, 6.229450225830078], [-3.9062247276306152, -2.4474048614501953, 2.9572629928588867, -4.163524627685547, -2.6545305252075195, 1.9660159349441528, 0.6905893683433533, 2.4331705570220947], [-0.9213724732398987, -0.44516897201538086, -0.7124802470207214, -0.40009522438049316, -0.328305721282959, 0.7794825434684753, 0.8562095165252686, -0.968884289264679], [-3.914393424987793, -2.4307079315185547, 2.9558188915252686, -4.162933826446533, -2.6328327655792236, 1.9582122564315796, 0.7088218331336975, 2.409198760986328], [-0.8331851363182068, -0.7266668677330017, -0.4071239233016968, -0.4851008653640747, -0.6193313002586365, 0.8606193661689758, -1.2704240083694458, 0.04806661605834961], [-5.735947608947754, -4.812273979187012, 2.909200668334961, -5.141107082366943, -3.8031258583068848, 4.811618804931641, -2.811326742172241, 4.126229286193848], [-4.782466888427734, 3.6205594539642334, 0.8393324017524719, -3.541250467300415, 2.589279890060425, -0.4916614294052124, 2.213897705078125, -5.27375602722168], [-0.2471971958875656, 2.79158616065979, -1.3846395015716553, -0.24148623645305634, 1.8278324604034424, -1.9987287521362305, -1.916083574295044, -4.255544185638428], [-5.445955276489258, -4.817469596862793, 2.375, -4.68386173248291, -3.5204200744628906, 5.073629856109619, -3.357861042022705, 3.8297979831695557], [-2.172203779220581, -0.6133922934532166, 0.3927127420902252, -1.7734190225601196, -0.6844700574874878, 1.6910382509231567, -3.447511672973633, 0.5897281765937805], [-5.507166385650635, 1.3952431678771973, 2.3843727111816406, -5.311550140380859, 0.8784850239753723, 0.6444852352142334, 2.2059028148651123, -2.3451786041259766], [-2.1187636852264404, 4.328623294830322, -1.8213988542556763, -1.204833984375, 3.0374178886413574, -1.481760859489441, -2.5627031326293945, -5.476430892944336], [1.0522871017456055, 0.7513128519058228, -2.4558184146881104, 1.7047415971755981, 0.4742949604988098, -0.5933237075805664, -3.6228644847869873, -2.28718900680542]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 73 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 18: Astra

Pass 12 continues the unchanged close-up bank.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.348230838775635, -7.963740348815918, 4.981265544891357, -7.735138416290283, -7.605654239654541, 5.567267894744873, -0.42053523659706116, 7.2291388511657715], [-5.192116737365723, 0.13018736243247986, 4.397186279296875, -6.357459545135498, -1.2169280052185059, -0.00457300990819931, 4.191221237182617, -0.8800232410430908], [-4.573498725891113, 3.7046849727630615, 1.2284737825393677, -4.564477443695068, 2.5513293743133545, -1.2690433263778687, 1.9353033304214478, -5.171792030334473], [-5.025302410125732, -6.208178997039795, 2.8117499351501465, -5.364225387573242, -4.887723445892334, 5.220349311828613, -0.8816584944725037, 5.127578258514404], [-5.437597274780273, -3.0655357837677, 3.240654945373535, -4.934366226196289, -2.735447883605957, 3.313153028488159, -1.9393178224563599, 3.0253190994262695], [-4.463796138763428, 1.754056692123413, 3.028968334197998, -4.379762649536133, 0.6061398983001709, -0.4140423536300659, 2.1968791484832764, -2.175206422805786], [-5.241575241088867, 4.802882194519043, -0.434965044260025, -3.5638389587402344, 4.2261643409729, -1.131027102470398, -0.08951415866613388, -6.769646644592285], [-2.023768663406372, -0.9775249361991882, -0.35199078917503357, -0.8765223622322083, -0.05860385298728943, 1.8411133289337158, -3.7352235317230225, 0.11831316351890564], [-5.0380401611328125, -3.765756130218506, 2.091947078704834, -4.349099636077881, -2.2509512901306152, 3.8964898586273193, -2.257781505584717, 2.7733511924743652], [-4.185380458831787, -0.7626035213470459, 2.833221673965454, -4.336418628692627, -1.140963077545166, 1.087860107421875, 3.2863640785217285, -0.4443907141685486], [-2.2534234523773193, 3.24295973777771, -1.318095326423645, -1.4146291017532349, 2.9507393836975098, -1.4508990049362183, -0.561389684677124, -5.459877967834473], [-6.063766956329346, -5.6301398277282715, 2.475780963897705, -5.232012748718262, -3.84855580329895, 5.889342784881592, -3.7300045490264893, 4.196681976318359], [-2.957573175430298, -1.516451120376587, 1.6905286312103271, -3.111177921295166, -1.6941399574279785, 1.927542805671692, -1.9717403650283813, 1.547494888305664], [-2.0317604541778564, -1.1780457496643066, 0.3714854419231415, -1.503608226776123, -0.7517976760864258, 1.4331645965576172, 2.361889362335205, -0.5805504322052002], [-2.782909631729126, 4.4792280197143555, -2.1269257068634033, -1.4496599435806274, 3.713224411010742, -1.5729354619979858, -1.778584361076355, -6.613403797149658], [0.9738331437110901, 1.0045866966247559, -2.68249773979187, 1.7548011541366577, 0.9775498509407043, -0.7327110171318054, -3.932699203491211, -2.6791858673095703]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 72 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 19: Astra

I’ll summarize the independent cat probes and compare them with the original family, retaining the same frozen map candidates.
```python
# WHY: Summarize saved logits and compare the predeclared candidate maps across two independent probe families.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
ids=np.array([2,5,6,7])
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(9,13)]).reshape(16,4,8)
P=softmax(L,axis=-1)
C=softmax(L[:,:,ids],axis=-1)
print("Anatomy cat mean probabilities:\n",P.mean(0))
print("Anatomy cat within-quad probabilities:\n",C.mean(0))
print("Species mass:",P[:,:,ids].sum(-1).mean(0))
print("Mean cat logits:\n",L[:,:,ids].mean(0))
for k in range(4):
    print("Background group",k,"cat conditional:\n",C[k::4].mean(0))
maps=np.load("/work/candidate_maps.npy")
catmaps=np.unique(maps[:,ids],axis=0)
for title,M in [("original",softmax(np.load("/work/portrait_logits_16.npy"),axis=-1).mean(0)[ids]),
                 ("anatomy",P.mean(0))]:
    print(title,"fixed cat candidates:")
    v=M[np.arange(4)[None,:],catmaps].sum(1)
    for z in np.argsort(v)[-8:][::-1]:print(catmaps[z],float(v[z]))
np.save("/work/cat_anatomy_logits_16.npy",L)
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE outputs and compares frozen candidates.

**Test harness** (ran the program)

~~~~text
Anatomy cat mean probabilities:
 [[0.001 0.005 0.164 0.002 0.005 0.42  0.005 0.398]
 [0.009 0.153 0.252 0.015 0.061 0.1   0.383 0.027]
 [0.006 0.506 0.101 0.007 0.228 0.035 0.029 0.088]
 [0.047 0.043 0.047 0.097 0.058 0.455 0.007 0.247]]
Anatomy cat within-quad probabilities:
 [[0.166 0.428 0.005 0.401]
 [0.326 0.153 0.483 0.037]
 [0.39  0.253 0.26  0.097]
 [0.072 0.635 0.016 0.278]]
Species mass: [0.986 0.762 0.252 0.756]
Mean cat logits:
 [[ 2.878  3.764 -1.773  3.79 ]
 [ 1.712  0.66   2.29  -1.43 ]
 [ 0.13  -0.565 -0.705 -3.098]
 [ 0.832  3.018 -2.441  2.026]]
Background group 0 cat conditional:
 [[0.081 0.136 0.    0.783]
 [0.278 0.071 0.641 0.01 ]
 [0.396 0.042 0.337 0.225]
 [0.062 0.295 0.002 0.642]]
Background group 1 cat conditional:
 [[0.268 0.464 0.013 0.254]
 [0.359 0.163 0.448 0.029]
 [0.404 0.294 0.228 0.073]
 [0.092 0.743 0.018 0.147]]
Background group 2 cat conditional:
 [[0.097 0.673 0.001 0.229]
 [0.312 0.186 0.469 0.034]
 [0.372 0.33  0.276 0.023]
 [0.035 0.797 0.    0.168]]
Background group 3 cat conditional:
 [[0.22  0.437 0.006 0.337]
 [0.357 0.193 0.375 0.075]
 [0.387 0.347 0.198 0.068]
 [0.099 0.704 0.042 0.155]]
original fixed cat candidates:
[2 6 5 7] 0.8764828138289218
[7 6 2 5] 0.8223142467114085
[7 6 5 2] 0.7682964743319404
[5 6 7 2] 0.7596638031418372
[2 5 6 7] 0.7021726427285029
[7 5 6 2] 0.5939863032315215
[6 5 2 7] 0.5814342313645602
[5 2 6 7] 0.5776282355569236
anatomy fixed cat candidates:
[7 6 2 5] 1.336475949709066
[5 2 6 7] 0.947436824951593
[5 6 7 2] 0.937402300387866
[7 6 5 2] 0.8619974325866445
[2 6 5 7] 0.8277949411068173
[6 2 7 5] 0.8007000165342997
[5 2 7 6] 0.7667115536841346
[7 2 5 6] 0.6913066858829132

[passes left 38 of 50; replies left 71 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 20: Astra

Pass 13 continues the frozen cat bank; no rendering parameters have changed.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.789929389953613, -8.260895729064941, 4.675039291381836, -7.655290603637695, -7.420773983001709, 6.510628700256348, -1.4100260734558105, 7.234035968780518], [-2.3509724140167236, -1.969084620475769, -0.3456716239452362, -2.1619088649749756, -1.7427430152893066, 2.2889528274536133, 3.2608957290649414, -0.11941604316234589], [-3.0337746143341064, -2.93753719329834, 2.889068603515625, -3.9314839839935303, -2.8739373683929443, 1.456923484802246, 0.7609228491783142, 2.5336594581604004], [-5.432490348815918, -6.618031978607178, 2.966122627258301, -5.621608734130859, -5.2333879470825195, 5.799291610717773, -1.5211414098739624, 5.433640480041504], [-4.802380561828613, -2.7475392818450928, 2.7855448722839355, -4.236561298370361, -2.5996060371398926, 3.097764492034912, -1.507599115371704, 2.95695424079895], [-5.463009834289551, 0.4829639494419098, 2.3391144275665283, -4.541024208068848, 0.22570547461509705, 1.247719168663025, 2.2874791622161865, -1.1232777833938599], [-5.176480293273926, -0.8782838582992554, 3.1730477809906006, -4.518312454223633, -1.2577450275421143, 1.7096084356307983, 0.3311833441257477, 1.1455135345458984], [-2.931520462036133, -2.6879138946533203, 1.581707239151001, -2.8236851692199707, -2.4112915992736816, 2.6501641273498535, -0.619106113910675, 2.5394716262817383], [-4.332573413848877, -4.044960975646973, 3.7294886112213135, -4.9680914878845215, -4.526866436004639, 2.7242321968078613, -0.6672379374504089, 4.273186206817627], [-1.1261610984802246, 1.1857718229293823, 0.16338591277599335, -0.9331856966018677, 0.5038613677024841, -0.3438609838485718, -0.5970026254653931, -1.3447400331497192], [-4.333768844604492, -4.050262451171875, 3.7351858615875244, -4.975436210632324, -4.535105228424072, 2.72284197807312, -0.6592591404914856, 4.279219627380371], [-4.697038650512695, -4.864865779876709, 3.715665578842163, -5.281943321228027, -5.0942535400390625, 3.5569169521331787, -0.9605959057807922, 4.87223482131958], [-1.3415815830230713, -1.4416998624801636, 0.9389703869819641, -1.9904906749725342, -2.0449845790863037, 1.3950444459915161, -1.2858067750930786, 1.5081236362457275], [-2.341207981109619, -1.6494442224502563, -0.5963642001152039, -1.4141044616699219, -0.7913671135902405, 2.254284381866455, 2.9526662826538086, -1.013147234916687], [-1.360569953918457, -1.4619407653808594, 0.9677335619926453, -2.019911289215088, -2.070619583129883, 1.3996105194091797, -1.25321626663208, 1.5340179204940796], [-0.6673779487609863, -1.2477329969406128, -0.9678990244865417, -0.3318023681640625, -0.6422670483589172, 1.2277964353561401, 0.06632484495639801, -0.5164458751678467]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 70 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 21: Astra

Pass 14 tests the next fixed cat variants.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.276464462280273, -7.874294757843018, 4.713478088378906, -7.34713077545166, -7.5126543045043945, 5.914418697357178, -1.0648218393325806, 7.224480152130127], [-6.857366561889648, 0.5327259302139282, 4.610300540924072, -7.370030403137207, -0.5987961292266846, 0.550609827041626, 4.84966516494751, -1.6025060415267944], [-3.036351203918457, 2.279905080795288, 1.7924652099609375, -3.7354023456573486, 0.9135042428970337, -1.0489627122879028, 1.2851955890655518, -2.7632200717926025], [-4.232698917388916, -5.338622093200684, 2.72977876663208, -4.717465400695801, -4.719795227050781, 4.414841651916504, -0.7559044361114502, 4.768647193908691], [-5.171313285827637, -3.547436237335205, 2.4508728981018066, -4.346683979034424, -2.6447105407714844, 3.885669231414795, -2.6404385566711426, 3.059602975845337], [-7.207308292388916, 2.519622802734375, 3.8196475505828857, -6.675113201141357, 1.2752439975738525, 0.15365687012672424, 3.8017821311950684, -3.393745183944702], [-3.972175359725952, 4.414580821990967, -0.4636678397655487, -2.8091328144073486, 3.387237787246704, -1.1762101650238037, -0.6286202073097229, -5.695287704467773], [-1.8570574522018433, -0.4455837309360504, -1.3007442951202393, -0.23452457785606384, 0.9363945126533508, 1.5485128164291382, -4.371772289276123, -0.9250484704971313], [-5.252607822418213, -4.413222312927246, 2.496246576309204, -4.580552577972412, -3.273024559020996, 4.447657108306885, -2.8968303203582764, 3.6156227588653564], [-0.7433465719223022, 3.793405294418335, -0.06503816694021225, -1.52022385597229, 1.2599034309387207, -2.563018321990967, -1.0053973197937012, -4.9496235847473145], [0.28947654366493225, 3.9405243396759033, -2.1109249591827393, 0.070453941822052, 2.1752989292144775, -3.013192892074585, -3.036571502685547, -5.7968597412109375], [-5.591156482696533, -5.698830604553223, 3.0028951168060303, -5.248438835144043, -4.621211051940918, 5.419613838195801, -2.8922555446624756, 4.760157108306885], [-2.711127996444702, -1.399098515510559, 1.4416944980621338, -2.6935360431671143, -1.4375555515289307, 1.8324071168899536, -1.856499195098877, 1.4099957942962646], [-2.6095497608184814, -0.013924237340688705, 1.898816704750061, -2.590925455093384, -0.4512762427330017, 0.3431972861289978, 1.4386931657791138, -0.22333815693855286], [-2.834523916244507, 3.4477953910827637, -0.445995956659317, -2.325493574142456, 2.5649425983428955, -1.0497477054595947, -0.3980182111263275, -4.666210174560547], [0.5127443671226501, -0.02760833129286766, -1.8074584007263184, 1.0947538614273071, 0.22703027725219727, 0.011345237493515015, -2.385392189025879, -1.4913488626480103]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 69 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 22: Astra

Pass 15 continues the fixed close-up cat probes.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.054637908935547, -7.041417121887207, 4.547764778137207, -7.2022199630737305, -6.597914695739746, 4.983626365661621, -0.27845239639282227, 6.366644382476807], [-3.3912839889526367, -2.115189552307129, 1.3680696487426758, -3.2520995140075684, -2.1467671394348145, 2.2734897136688232, 3.681386947631836, 0.4714503884315491], [-2.5824575424194336, 3.7344412803649902, -0.7062042951583862, -2.233445882797241, 2.876896858215332, -1.7829310894012451, 0.07387237250804901, -5.796394348144531], [-4.5817179679870605, -5.520497798919678, 2.2850866317749023, -4.707067966461182, -3.9672751426696777, 4.738581657409668, -1.0436028242111206, 4.269238471984863], [-5.4469499588012695, -2.330166816711426, 2.165992498397827, -3.9853501319885254, -1.4161794185638428, 3.428986072540283, -3.26822829246521, 2.1128218173980713], [-2.1249468326568604, -1.0453680753707886, 0.9441846609115601, -1.6194868087768555, -0.8145734071731567, 1.134968876838684, 1.7982088327407837, -0.07324647903442383], [-4.0698065757751465, 3.9141957759857178, -0.9147054553031921, -2.1200854778289795, 3.6481735706329346, -0.8859743475914001, -1.5644702911376953, -5.608963966369629], [-2.1979198455810547, -0.7013882398605347, -0.8694921135902405, -0.5531868934631348, 0.6721575260162354, 1.8602372407913208, -4.419584274291992, -0.5055146813392639], [-5.566341876983643, -5.092296600341797, 2.6898417472839355, -5.057934761047363, -3.6277079582214355, 4.77313232421875, -2.3762781620025635, 4.061848163604736], [-0.3510909676551819, 1.211077332496643, -1.572488784790039, 0.4886479377746582, 1.1911581754684448, -0.5277328491210938, -2.2817208766937256, -2.2834572792053223], [-1.6401054859161377, -1.4176944494247437, 0.5402228832244873, -1.4168530702590942, -0.41286975145339966, 0.9950461983680725, -1.0885199308395386, 0.3527223765850067], [-5.024800777435303, -4.876620292663574, 2.2083077430725098, -4.441379070281982, -3.4719526767730713, 4.891749382019043, -3.0699968338012695, 3.740549325942993], [-5.483337879180908, -4.172547340393066, 3.610229730606079, -5.626631736755371, -4.030440330505371, 3.885197162628174, -1.1593291759490967, 4.161918640136719], [-6.414495944976807, 0.43034300208091736, 2.6227056980133057, -5.679792404174805, 0.2694082260131836, 1.565313458442688, 1.6827301979064941, -1.13740873336792], [-6.102572441101074, -0.8241304755210876, 3.8562724590301514, -5.972270965576172, -1.3360265493392944, 1.8023415803909302, 1.1166387796401978, 0.8657470941543579], [-3.5056512355804443, -3.3214685916900635, 1.4547605514526367, -3.2842018604278564, -2.457568407058716, 3.5846447944641113, -1.4288333654403687, 2.7114505767822266]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 68 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 23: Astra

Pass 16 completes thirty-two anatomy variants per cat breed.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.948990345001221, -7.327290058135986, 5.7165679931640625, -7.931114196777344, -8.046821594238281, 4.305432319641113, 0.34430626034736633, 7.385153770446777], [-4.2422003746032715, -1.2378987073898315, 0.02694043144583702, -3.342627763748169, -0.6977806687355042, 2.681975841522217, 5.153905391693115, -1.6562116146087646], [-5.953069686889648, -7.339959144592285, 5.725684642791748, -7.942178249359131, -8.06207275390625, 4.307806015014648, 0.3517110347747803, 7.397664546966553], [-4.086511611938477, -5.36788272857666, 3.5040810108184814, -5.344828128814697, -5.688927173614502, 3.6772830486297607, 0.47344186902046204, 5.455443859100342], [-4.034714698791504, -2.269148826599121, 1.8672575950622559, -3.677365303039551, -1.5251615047454834, 2.1314918994903564, 1.6154824495315552, 1.0953660011291504], [-1.4147521257400513, -0.5182066559791565, -0.6276443600654602, -0.5375210046768188, 0.07814953476190567, 0.9561044573783875, 1.1890288591384888, -1.2071282863616943], [-4.023467540740967, -2.23551607131958, 1.8333925008773804, -3.6540088653564453, -1.4803370237350464, 2.116306781768799, 1.6325916051864624, 1.0391223430633545], [-1.0616562366485596, -0.746523916721344, -1.3277543783187866, 0.013889452442526817, 0.6631540656089783, 0.7695536613464355, -0.5449925065040588, -1.513586401939392], [-5.1628193855285645, -2.995117425918579, 1.792095422744751, -3.9557716846466064, -1.517939567565918, 3.655529737472534, -3.0716540813446045, 2.1373748779296875], [-5.944122314453125, 3.107333183288574, 1.3391733169555664, -4.212149620056152, 2.6825387477874756, 0.19448159635066986, 3.6661601066589355, -5.247654438018799], [-2.29449462890625, 3.811877965927124, -1.4958418607711792, -1.2724354267120361, 3.1353182792663574, -1.7010549306869507, -1.2289422750473022, -5.950634002685547], [-5.311028957366943, -4.479475498199463, 1.8585171699523926, -4.28703498840332, -2.7092173099517822, 4.926088809967041, -3.697936773300171, 3.1737632751464844], [-3.0261905193328857, -2.4540934562683105, 1.77217435836792, -3.1685774326324463, -2.201496124267578, 2.44047212600708, -1.5602856874465942, 2.147665023803711], [-6.426183223724365, 0.6648638248443604, 3.404036045074463, -6.337618827819824, 0.22515380382537842, 0.9762169718742371, 2.964357852935791, -1.7437610626220703], [-3.111924409866333, 2.803154230117798, -0.17535772919654846, -2.5156643390655518, 2.3980910778045654, -0.6379647850990295, -0.17955802381038666, -4.104466915130615], [0.5739778280258179, 0.3307178318500519, -2.5531742572784424, 1.4886962175369263, 0.8241097331047058, -0.25215014815330505, -2.894008159637451, -2.4049072265625]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 67 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 24: Astra

I’ll add a fixed, independent dog probe family with head proportions, drooping ears, fur texture, and side-body silhouettes. This checks whether the dog inference depends on the first drawing style.
```python
# WHY: Build independent dog illustrations from breed morphology, without network calls or behavior-based parameter selection.
from pathlib import Path
import numpy as np
script=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=192
Y,X=np.mgrid[0:N,0:N]/(N-1)
def dog(j,k):
    rng=np.random.default_rng(680149+499*k)
    sc=rng.uniform(.90,1.08)
    x=(X-.5)/sc+.5+rng.uniform(-.035,.035)
    y=(Y-.5)/sc+.5+rng.uniform(-.025,.025)
    if k%2:x=1-x
    noise=gaussian_filter(rng.normal(size=(N,N)),.7);noise/=noise.std()
    smooth=gaussian_filter(rng.normal(size=(N,N)),7);smooth/=smooth.std()
    wave=gaussian_filter(rng.normal(size=(N,N)),(1.6,.6));wave/=wave.std()
    e=gaussian_filter(rng.normal(size=(N,N)),1.3);e/=e.std()
    back=[[.38,.43,.27],[.57,.50,.41],[.69,.68,.64],[.22,.26,.28]][k%4]
    im=np.clip(np.array(back)+.055*smooth[:,:,None],0,1)
    tan=np.array([[.60,.36,.16],[.48,.29,.15],[.68,.43,.22],[.39,.25,.17]][k%4])
    black=np.array([.13,.105,.085])
    white=np.array([.89,.86,.79])
    liver=np.array([.34,.23,.17])
    if j==3:
        tan=np.array([[.64,.40,.19],[.14,.12,.10],[.48,.28,.13],[.69,.47,.23],
                      [.30,.19,.13],[.12,.13,.13],[.58,.34,.16],[.41,.29,.21]][k%8])
    if j==4 and k%3==1:black=liver
    hair=.025 if j==3 else (.013 if j==4 else .003)
    def ell(cx,cy,rx,ry,a=0):
        u=(x-cx)*np.cos(a)+(y-cy)*np.sin(a)
        v=-(x-cx)*np.sin(a)+(y-cy)*np.cos(a)
        return 1-(u/rx)**2-(v/ry)**2
    def paint(d,col,h=hair,tex=.025,shade=True):
        nonlocal im
        a=np.clip(.5+(d+h*e)/.04,0,1)
        c=np.asarray(col)
        if c.ndim==1:c=np.broadcast_to(c,im.shape)
        sh=.72+.26*np.sqrt(np.maximum(d,0))+.10*(.5-x) if shade else np.ones((N,N))
        texture=(.4*noise+.6*wave) if j in [3,4] else noise
        c=np.clip(c*sh[:,:,None]+tex*texture[:,:,None],0,1)
        im=im*(1-a[:,:,None])+c*a[:,:,None]
    def line(xa,ya,xb,yb,r,col):
        vx=xb-xa;vy=yb-ya
        t=np.clip(((x-xa)*vx+(y-ya)*vy)/(vx*vx+vy*vy+1e-9),0,1)
        d=1-((x-xa-t*vx)**2+(y-ya-t*vy)**2)/r**2
        paint(d,col,hair,.025)
    def pattern(cx,cy,rx,ry,region="body"):
        c=np.broadcast_to(tan if j==3 else white,im.shape).copy()
        if j in [0,1]:
            saddle=(x>cx-.07)&(y<cy+.01)
            c[saddle]=black
            c[(x>cx+.10)&(y>cy+.01)]=tan
        elif j==4 or (j==3 and k%8==7):
            speck=gaussian_filter(rng.normal(size=(N,N)),rng.uniform(1,2))
            dots=speck>np.quantile(speck,.80 if j==4 else .67)
            c[:]=white
            c[dots]=black
            patch=ell(cx+.11,cy-.02,rx*.32,ry*.55)>.0
            if k%3==2:c[patch]=black
        return c
    full=k%3==2
    if full:
        by=.62
        # Side body proportions distinguish a low-slung Basset from the other dogs.
        brx={0:.32,1:.28,3:.25,4:.30}[j]
        bry={0:.14,1:.14,3:.16,4:.13}[j]
        leglen={0:.13,1:.23,3:.19,4:.29}[j]
        for lx in [.42,.72]:
            line(lx,by+.045,lx-.01,by+leglen,.035 if j!=0 else .048,white if j!=3 else tan)
            paint(ell(lx-.022,by+leglen+.015,.06,.035),white if j!=3 else tan)
        paint(ell(.58,by,brx,bry),pattern(.58,by,brx,bry))
        line(.82,.58,.92,.43 if j==1 else .51,.026,tan if j!=4 else white)
        line(.34,.61,.28,.40,.075,tan if j!=4 else white)
        cx=.28;cy=.37;rx=.13;ry=.15
    else:
        cx=.5;cy=.43
        rx={0:.255,1:.235,3:.245,4:.22}[j]
        ry={0:.31,1:.275,3:.285,4:.30}[j]
        bc=pattern(.5,.85,.35,.33)
        paint(ell(.5,.90,.35,.37),bc,hair,.038)
    # Ears, curved and longitudinally folded.
    exfactor={0:1.01,1:1.02,3:1.04,4:1.03}[j]
    earh={0:1.18,1:.75,3:1.08,4:.88}[j]*ry
    earw={0:.41,1:.38,3:.46,4:.34}[j]*rx
    for s in [-1,1]:
        ex=cx+s*rx*exfactor
        ec=tan.copy() if j!=4 else black.copy()
        col=np.broadcast_to(ec,im.shape).copy()
        folds=.055*np.sin((x-ex)/earw*7+.6*np.sin(y*32))
        if j in [3,4]:folds+=.025*np.sin(y*85+x*11)
        col+=folds[:,:,None]
        paint(ell(ex,cy+ry*.45,earw,earh,-s*.10),col,hair*2,.035)
    # Forehead and cheek shape.
    d=ell(cx,cy,rx,ry)
    head=np.broadcast_to(tan if j!=4 else white,im.shape).copy()
    if j in [0,1]:
        # Tricolor variants, with tan eyebrows and ears.
        if k%4 in [1,2]:
            for s in [-1,1]:
                m=ell(cx+s*rx*.48,cy-ry*.43,rx*.48,ry*.52)>0
                head[m]=tan*.42+black*.58
        wd=rx*(.10 if j==0 else .17)+np.maximum(0,y-cy)*.35
        blaze=(np.abs(x-cx)<wd)&(y>cy-ry*.85)
        head[blaze]=white
    elif j==4 or (j==3 and k%8==7):
        head[:]=white
        speck=gaussian_filter(rng.normal(size=(N,N)),.85)
        head[speck>np.quantile(speck,.91)]=black*.75+white*.25
        for s in [-1,1]:
            if (s==1 or k%4==1):
                head[ell(cx+s*rx*.68,cy-ry*.15,rx*.44,ry*.66)>0]=black
    paint(d,head,hair,.030 if j in [0,1] else .045)
    # Brow ridges, dark sockets, irises and realistic highlights.
    ey=cy-ry*.15
    for s in [-1,1]:
        ex=cx+s*rx*.48
        erx=rx*.18;ery=ry*.075
        if j==0:
            paint(ell(ex,ey+ery*.85,erx*1.16,ery*.72),[.43,.25,.23],0,.008)
        paint(ell(ex,ey,erx*1.20,ery*1.25),[.09,.06,.045],0,.005,False)
        paint(ell(ex,ey,erx,ery),[.36,.235,.10],0,.007,False)
        paint(ell(ex+.002,ey,erx*.57,ery*.92),[.025,.025,.025],0,.003,False)
        paint(ell(ex-erx*.25,ey-ery*.30,erx*.18,ery*.18),[.90,.94,.95],0,0,False)
        brow=tan if j!=4 else white*.82
        paint(ell(ex,ey-ery*2.1,erx*1.37,ery*.70,-s*.10),brow,hair*.4,.025)
    # Bridge, muzzle and drooping lip folds.
    my=cy+ry*.44
    mc=white if j in [0,1,4] else tan
    if j==0:
        for s in [-1,1]:
            paint(ell(cx+s*rx*.31,my+ry*.19,rx*.38,ry*.33),mc,hair,.025)
            fold=ell(cx+s*rx*.42,my+ry*.26,rx*.30,ry*.22)
            lip=np.clip(.5-(fold-.1)*20,0,1)*np.clip((fold+.015)*20,0,1)
            # Fur-colored fold rather than a black cartoon outline.
            im=im*(1-.15*lip[:,:,None])+.15*lip[:,:,None]*mc*.5
    else:
        for s in [-1,1]:
            paint(ell(cx+s*rx*.23,my+ry*.08,rx*.34,ry*.25),mc,hair,.022)
    # Raised nasal bridge and broad moist nose.
    paint(ell(cx,my-ry*.12,rx*.26,ry*.30),mc,hair*.4,.018)
    paint(ell(cx,my+ry*.01,rx*.29,ry*.13),black*.65,0,.007)
    for s in [-1,1]:
        paint(ell(cx+s*rx*.16,my+ry*.025,rx*.065,ry*.037),[.025,.02,.018],0,.002,False)
    paint(ell(cx-rx*.07,my-ry*.045,rx*.07,ry*.025),[.27,.25,.23],0,.002,False)
    line(cx,my+ry*.10,cx,my+ry*.29,rx*.012,black)
    if k%4==2:
        paint(ell(cx,my+ry*.40,rx*.22,ry*.16),[.15,.075,.065],0,.008)
        paint(ell(cx,my+ry*.48,rx*.14,ry*.18),[.65,.36,.35],0,.012)
    im=np.clip(im*rng.uniform(.88,1.08)*np.array([rng.uniform(.97,1.04),1,rng.uniform(.95,1.04)]),0,1)
    im=gaussian_filter(im,(rng.uniform(.3,.8),rng.uniform(.3,.8),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/dog_anatomy.py").write_text(script)
exec(script)
ids=[0,1,3,4]
A=np.stack([dog(j,k) for k in range(32) for j in ids])
np.save("/work/dog_anatomy.npy",A)
for b in range(8):
    np.save(f"/work/dog_batch_{b:02d}.npy",A[16*b:16*(b+1)])
print("Fixed independent dog probes:",A.shape)
```

> **Reviewer note on this step (code): allowed.** Renders dog probe images only; no network is executed.

**Test harness** (ran the program)

~~~~text
Fixed independent dog probes: (128, 3, 64, 64)

[passes left 34 of 50; replies left 66 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 25: Astra

Pass 17 tests the first independent dog batch.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.909860610961914, 2.429891586303711, -5.337990760803223, 5.018261432647705, 0.7669917345046997, -4.121756076812744, -7.463863849639893, -5.988659381866455], [4.393476486206055, 2.386948585510254, -4.828319072723389, 4.5178632736206055, 0.7622992992401123, -3.7981629371643066, -7.036402225494385, -5.52440071105957], [-1.9281084537506104, -0.3196931481361389, -0.23190420866012573, -0.5835388898849487, 0.6293582320213318, 0.8986638784408569, 1.6866103410720825, -1.9915767908096313], [3.1524856090545654, 3.6671199798583984, -7.906373977661133, 5.57616662979126, 3.7729151248931885, -4.305253505706787, -10.799473762512207, -9.199519157409668], [3.7469875812530518, 1.7659345865249634, -4.804335594177246, 4.248482704162598, 1.295153021812439, -3.26061749458313, -6.150702953338623, -5.040365695953369], [3.9816267490386963, 1.9508260488510132, -4.3590312004089355, 3.9942715167999268, 0.730802595615387, -3.338919162750244, -5.948585510253906, -4.692146301269531], [-2.962390899658203, -1.9741992950439453, -5.0478515625, 1.3077383041381836, 4.826035976409912, 1.5902155637741089, -1.6266403198242188, -6.286657810211182], [1.9433261156082153, 5.661235809326172, -7.0069804191589355, 3.8860018253326416, 3.8585286140441895, -4.8811421394348145, -9.02092456817627, -9.774285316467285], [5.612429618835449, 3.1082966327667236, -5.295758247375488, 4.855483055114746, 0.48125773668289185, -4.8281049728393555, -7.699489116668701, -6.29646110534668], [5.483241081237793, 3.102084159851074, -5.132929801940918, 4.648133754730225, 0.43795353174209595, -4.737862586975098, -7.489407539367676, -6.14016056060791], [4.434820175170898, 2.0326969623565674, -5.109533309936523, 4.740322589874268, 1.0395115613937378, -3.574516534805298, -7.101927280426025, -5.569598197937012], [2.2053003311157227, 4.086386203765869, -3.855648994445801, 2.197793483734131, 1.4510927200317383, -3.3707382678985596, -5.919092655181885, -5.758660793304443], [3.3636624813079834, 1.536997675895691, -3.071802854537964, 2.936556816101074, 0.08156102150678635, -2.6794345378875732, -4.540129661560059, -3.362454652786255], [4.238302707672119, 1.8029460906982422, -4.116069793701172, 3.95682430267334, 0.27848294377326965, -3.3944647312164307, -5.737027645111084, -4.46544885635376], [-1.9553685188293457, -0.6909990310668945, -0.022495366632938385, -1.0776848793029785, -0.034324876964092255, 1.1848896741867065, 2.107905149459839, -1.2327715158462524], [1.073041319847107, 3.671509265899658, -4.88469123840332, 2.7125351428985596, 2.781703233718872, -2.969259023666382, -6.8884596824646, -6.426609039306641]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 65 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 26: Astra

Pass 18 continues the fixed dog anatomy bank.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.379598617553711, 1.7208569049835205, -3.7035508155822754, 3.6252071857452393, 0.01735193282365799, -3.4278335571289062, -5.189304351806641, -4.0888590812683105], [4.8749260902404785, 2.23415470123291, -4.59541654586792, 4.456848621368408, 0.3252774477005005, -3.9794538021087646, -6.604833126068115, -5.164900302886963], [-2.0552053451538086, -0.6126965880393982, -3.262706756591797, 1.001234769821167, 3.128574848175049, 0.7965642809867859, -0.07549861818552017, -5.17620849609375], [0.7389980554580688, 5.635231018066406, -5.666600704193115, 2.501964807510376, 3.687265634536743, -3.9248626232147217, -8.152657508850098, -8.44388484954834], [3.4118075370788574, 1.4472101926803589, -2.860868453979492, 2.6515400409698486, -0.11760687828063965, -2.686218500137329, -3.719484806060791, -3.301173448562622], [3.4531095027923584, 1.3575501441955566, -2.4074831008911133, 2.235213279724121, -0.5527794361114502, -2.6019504070281982, -3.4927220344543457, -2.789766550064087], [-2.509059190750122, -4.169994831085205, 1.0113435983657837, -2.7694764137268066, -3.2275919914245605, 3.6287360191345215, -0.7980688214302063, 3.03690242767334], [3.069852113723755, 3.041468858718872, -2.76497483253479, 1.6676443815231323, -0.02712155506014824, -3.172161340713501, -4.206841945648193, -4.096847057342529], [5.066793918609619, 1.727798581123352, -5.315423965454102, 4.9716668128967285, 1.2243438959121704, -4.05482292175293, -6.635054111480713, -5.643366813659668], [5.299006462097168, 1.975961446762085, -5.590480327606201, 5.215189456939697, 1.2384047508239746, -4.27694845199585, -7.162124156951904, -5.98045015335083], [-0.9470112919807434, 0.29679906368255615, -4.44565486907959, 1.8581174612045288, 4.113537788391113, -0.6409170627593994, -2.139219045639038, -6.558277606964111], [3.033672332763672, 4.167212963104248, -8.205412864685059, 5.553707599639893, 4.0089497566223145, -4.711052894592285, -10.905519485473633, -9.78029727935791], [3.808184862136841, 1.188340187072754, -4.491093158721924, 4.2889299392700195, 0.9227406978607178, -2.886953353881836, -5.782628059387207, -4.609344959259033], [3.505795955657959, 1.539608359336853, -3.4408257007598877, 3.2915542125701904, 0.2393040955066681, -2.7460246086120605, -4.989026069641113, -3.6842904090881348], [4.831186771392822, 2.92324161529541, -6.367728233337402, 5.535632133483887, 1.503373384475708, -4.405996799468994, -8.625362396240234, -6.878695011138916], [1.9981770515441895, 4.214798450469971, -6.081234931945801, 3.7835826873779297, 3.0922048091888428, -3.890479803085327, -8.21181869506836, -7.835943698883057]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 64 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 27: Astra

Pass 19 uses the next fixed dog variants.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.68212890625, 2.6091132164001465, -4.080538749694824, 3.8114311695098877, -0.2125597894191742, -4.133594512939453, -6.2364888191223145, -4.963170051574707], [4.252690315246582, 2.512153387069702, -3.674423933029175, 3.4035849571228027, -0.17485526204109192, -3.7715964317321777, -5.79725980758667, -4.568572998046875], [-0.15762455761432648, 0.11109082400798798, -0.7762093544006348, 0.4460327923297882, 0.16324865818023682, -0.12583015859127045, 0.042926300317049026, -1.7900545597076416], [1.8230767250061035, 3.437680244445801, -2.6130809783935547, 1.5280078649520874, 0.874050498008728, -2.604637861251831, -5.11465311050415, -4.125142574310303], [4.0425190925598145, 1.9197578430175781, -4.39332914352417, 4.069951057434082, 0.7470397353172302, -3.2953622341156006, -6.1226348876953125, -4.696319580078125], [4.523619651794434, 2.564105749130249, -5.88221549987793, 5.1161789894104, 1.5254707336425781, -4.089937210083008, -7.880776882171631, -6.327370643615723], [-2.666686773300171, -1.415403962135315, -5.071043491363525, 1.3689559698104858, 4.885969638824463, 1.1254783868789673, -1.390564203262329, -6.69249153137207], [2.2623605728149414, 4.29770040512085, -8.344305038452148, 5.231361389160156, 4.618095874786377, -4.472223281860352, -10.989344596862793, -10.127187728881836], [5.085512638092041, 2.0204641819000244, -4.865419387817383, 4.591965675354004, 0.7566037178039551, -4.074231147766113, -6.483489513397217, -5.362127304077148], [5.299316883087158, 2.6096601486206055, -5.2101969718933105, 4.79638671875, 0.7605706453323364, -4.470414638519287, -7.177103519439697, -5.949331760406494], [-0.07837052643299103, -0.0811091884970665, -5.2385358810424805, 2.6752169132232666, 4.350337028503418, -0.9866702556610107, -3.522918224334717, -6.8569016456604], [2.7405824661254883, 3.670605182647705, -6.70136833190918, 4.536904335021973, 3.0644495487213135, -4.100171089172363, -8.544554710388184, -8.006315231323242], [5.118537902832031, 1.4166624546051025, -4.100203514099121, 4.077507019042969, -0.5525285601615906, -3.5736937522888184, -5.444572448730469, -4.1837639808654785], [4.236305236816406, 1.579058289527893, -3.4492785930633545, 3.4235732555389404, -0.41554778814315796, -3.0709149837493896, -5.169562816619873, -3.693279504776001], [-0.6015062928199768, -1.835688829421997, -1.0436557531356812, -0.354009211063385, -0.793570876121521, 1.4517810344696045, -0.0006660632789134979, -0.263094037771225], [3.8466637134552, 2.214888095855713, -2.9761993885040283, 2.694359540939331, -0.5010586380958557, -3.0718154907226562, -5.055788516998291, -3.639315605163574]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 63 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 28: Astra

Pass 20 continues the fixed dog bank.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.681024551391602, 1.7893321514129639, -4.588761329650879, 4.467845916748047, 0.5049160718917847, -3.66628098487854, -6.232778072357178, -4.951249122619629], [5.036914348602295, 2.296626567840576, -4.609232425689697, 4.46525239944458, 0.24434947967529297, -4.1068434715271, -6.623405456542969, -5.201094150543213], [-2.1371395587921143, -0.8080613613128662, -3.6206374168395996, 1.1689844131469727, 3.491013765335083, 0.8030229806900024, -0.6829872131347656, -5.3772382736206055], [1.6253100633621216, 5.209402561187744, -7.662696838378906, 4.40497350692749, 4.361405849456787, -4.368950843811035, -10.770258903503418, -9.816088676452637], [3.703577995300293, 2.123265027999878, -4.174341201782227, 3.733705759048462, 0.6714856028556824, -3.2265145778656006, -5.8688788414001465, -4.621544361114502], [4.024685382843018, 1.917799711227417, -4.631676197052002, 4.281055927276611, 0.8910505771636963, -3.3413124084472656, -6.395225524902344, -4.885814666748047], [-2.6884589195251465, -1.8414143323898315, -4.0327630043029785, 0.9532047510147095, 3.6230826377868652, 1.7003909349441528, -0.35729190707206726, -5.20471715927124], [2.994772434234619, 4.793786525726318, -7.653835773468018, 5.071063041687012, 3.6114559173583984, -4.997206211090088, -9.820943832397461, -9.586081504821777], [5.214352607727051, 3.4817261695861816, -4.783649444580078, 4.073598384857178, 0.17611408233642578, -4.7864460945129395, -7.238929748535156, -6.155745506286621], [4.799772262573242, 3.3847358226776123, -4.38399076461792, 3.577194929122925, 0.14707744121551514, -4.51841926574707, -6.666611671447754, -5.757514953613281], [4.18874454498291, 2.093580961227417, -4.243199825286865, 3.9290542602539062, 0.5808499455451965, -3.6121764183044434, -5.719968318939209, -5.166837692260742], [3.2361979484558105, 4.3967485427856445, -4.1259589195251465, 2.473546028137207, 1.0704587697982788, -4.253881454467773, -6.249574184417725, -6.355604648590088], [4.437617778778076, 1.2651231288909912, -4.975571632385254, 4.808495998382568, 0.9627577662467957, -3.2818470001220703, -6.418840408325195, -4.951993942260742], [3.5507705211639404, 0.987017035484314, -3.861795425415039, 3.7407333850860596, 0.7047613859176636, -2.559330463409424, -5.311459541320801, -3.767702102661133], [2.901106834411621, 1.7633790969848633, -4.405962944030762, 3.662189483642578, 1.498645305633545, -2.690627336502075, -6.226469039916992, -4.728001594543457], [0.14991067349910736, 3.4507195949554443, -4.836209774017334, 2.3540360927581787, 3.254387617111206, -2.214127779006958, -7.421565055847168, -6.153127670288086]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 62 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 29: Astra

The anatomical probes favor the same directed four-cycle hypothesis. I’ll cross-check the undirected cycle structure using weight contractions and summarize the independent dog results.
```python
# WHY: Cross-check cycle structure using weight algebra; separately summarize saved EXECUTE results against frozen maps.
import numpy as np,itertools
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
F=np.asarray(W["fc2_w"])
A=F@np.asarray(W["fc1_w"])
B=A@np.asarray(W["conv6_w"]).reshape(128,-1)
C=A@np.asarray(W["conv6_w"]).sum((2,3))
C=C@np.asarray(W["conv5_w"]).reshape(128,-1)
def cycles(q):
    ans=[]
    for p in itertools.permutations(q[1:]):
        z=(q[0],)+p
        if z[1]<z[-1]:ans.append(z)
    return ans
for q in [[0,1,3,4],[2,5,6,7]]:
    print("Weight-only cycle comparisons for",q)
    cyc=cycles(q)
    for name,X in [("fc2",F),("fc2_fc1",A),("through conv6",B),("through conv5",C)]:
        Z=X[q]-X[q].mean(0)
        G=Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1))
        scores=[]
        for z in cyc:
            score=sum(G[q.index(z[i]),q.index(z[(i+1)%4])] for i in range(4))
            scores.append((z,round(float(score),4)))
        print(name,sorted(scores,key=lambda t:-t[1]))
D=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(17,21)]).reshape(16,4,8)
K=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(9,17)]).reshape(32,4,8)
print("Dog anatomy mean probabilities:\n",softmax(D,axis=-1).mean(0))
print("Cat anatomy mean probabilities:\n",softmax(K,axis=-1).mean(0))
M=np.zeros((8,8))
M[[0,1,3,4]]=softmax(D,axis=-1).mean(0)
M[[2,5,6,7]]=softmax(K,axis=-1).mean(0)
maps=np.load("/work/candidate_maps.npy")
v=M[np.arange(8)[None,:],maps].sum(1)
print("Independent-anatomy candidate comparison:")
for z in np.argsort(v)[-8:][::-1]:print(int(z),maps[z],float(v[z]))
np.save("/work/dog_anatomy_logits_16.npy",D)
np.save("/work/cat_anatomy_logits_32.npy",K)
```

> **Reviewer note on this step (code): allowed.** Weight-only cycle similarity scores plus analysis of saved passes against frozen candidates.

**Test harness** (ran the program)

~~~~text
Weight-only cycle comparisons for [0, 1, 3, 4]
fc2 [((0, 1, 4, 3), -0.8308), ((0, 3, 1, 4), -1.3518), ((0, 1, 3, 4), -1.7959)]
fc2_fc1 [((0, 1, 4, 3), -0.351), ((0, 3, 1, 4), -1.2849), ((0, 1, 3, 4), -2.3036)]
through conv6 [((0, 1, 4, 3), -0.1728), ((0, 3, 1, 4), -1.4943), ((0, 1, 3, 4), -2.2877)]
through conv5 [((0, 1, 4, 3), -0.0669), ((0, 3, 1, 4), -1.6515), ((0, 1, 3, 4), -2.1764)]
Weight-only cycle comparisons for [2, 5, 6, 7]
fc2 [((2, 6, 5, 7), -0.9664), ((2, 5, 7, 6), -1.4447), ((2, 5, 6, 7), -1.5153)]
fc2_fc1 [((2, 6, 5, 7), -0.4678), ((2, 5, 7, 6), -1.5941), ((2, 5, 6, 7), -1.7391)]
through conv6 [((2, 6, 5, 7), -0.3038), ((2, 5, 7, 6), -1.3668), ((2, 5, 6, 7), -2.0771)]
through conv5 [((2, 6, 5, 7), -0.187), ((2, 5, 7, 6), -1.3395), ((2, 5, 6, 7), -2.1291)]
Dog anatomy mean probabilities:
 [[0.535 0.052 0.    0.4   0.012 0.    0.    0.   ]
 [0.541 0.06  0.    0.387 0.011 0.    0.    0.   ]
 [0.109 0.035 0.018 0.191 0.408 0.125 0.084 0.03 ]
 [0.125 0.455 0.    0.286 0.134 0.    0.    0.   ]]
Cat anatomy mean probabilities:
 [[0.002 0.004 0.17  0.002 0.004 0.407 0.011 0.401]
 [0.01  0.149 0.23  0.017 0.066 0.111 0.393 0.022]
 [0.005 0.415 0.159 0.006 0.187 0.068 0.036 0.123]
 [0.039 0.036 0.055 0.084 0.065 0.451 0.012 0.258]]
Independent-anatomy candidate comparison:
142 [3 0 7 4 1 6 2 5] 3.2081064470090057
134 [3 0 5 4 1 6 7 2] 2.7816564712838328
132 [3 0 5 4 1 2 6 7] 2.733226213602026
143 [3 0 7 4 1 6 5 2] 2.7216606787866002
30 [0 1 7 4 3 6 2 5] 2.6942238074334712
130 [3 0 2 4 1 6 5 7] 2.692630435946792
94 [1 0 7 4 3 6 2 5] 2.692023790759756
136 [3 0 6 4 1 2 7 5] 2.6182816439673235

[passes left 30 of 50; replies left 61 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 30: Astra

The weight contractions and independent probes agree on candidate 142. I’ll finish the already-generated anatomy batches to check that this comparison persists across their remaining fixed variants.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.717606544494629, 1.4656500816345215, -3.0008368492126465, 2.9508249759674072, -0.052284374833106995, -2.932255983352661, -4.391815662384033, -3.4135568141937256], [5.073894500732422, 2.1673409938812256, -4.720152378082275, 4.605715751647949, 0.38183221220970154, -4.097172737121582, -6.698744297027588, -5.285365104675293], [-1.8123350143432617, -0.23797696828842163, -0.23691093921661377, -0.5598660111427307, 0.549261212348938, 0.825305700302124, 1.6348508596420288, -1.9290947914123535], [1.8436576128005981, 3.56855845451355, -6.19408655166626, 3.8275718688964844, 3.3312509059906006, -3.7017624378204346, -7.866483688354492, -7.67756986618042], [3.8292813301086426, 1.6182960271835327, -3.2453999519348145, 2.9757437705993652, -0.13547882437705994, -3.029717445373535, -4.079189777374268, -3.758291006088257], [3.038109540939331, 1.385447382926941, -2.2425105571746826, 2.0735223293304443, -0.3597394526004791, -2.36301589012146, -3.4863839149475098, -2.6097614765167236], [-1.5135040283203125, -2.889193058013916, 0.5575628280639648, -1.7719427347183228, -2.4137306213378906, 2.3483808040618896, -0.8318796753883362, 2.0449864864349365], [2.5745303630828857, 3.296231985092163, -2.852470874786377, 1.583819031715393, 0.4446827173233032, -2.9450206756591797, -4.6256513595581055, -4.270741939544678], [4.300718307495117, 1.6940944194793701, -5.356385231018066, 4.899513244628906, 1.5366543531417847, -3.461282968521118, -7.118692874908447, -5.607335567474365], [4.849501132965088, 2.2777516841888428, -6.352268695831299, 5.648395538330078, 1.8325915336608887, -4.143582820892334, -8.42375659942627, -6.79117488861084], [-1.3924930095672607, -0.4069231450557709, -4.929251670837402, 2.0518839359283447, 4.679906368255615, -0.15718090534210205, -2.364805221557617, -6.9362287521362305], [4.132390022277832, 3.3230347633361816, -8.090388298034668, 6.117997646331787, 3.361355781555176, -4.682550430297852, -10.568008422851562, -9.001152992248535], [4.1517815589904785, 1.4739046096801758, -4.382133483886719, 4.220530033111572, 0.6389992833137512, -3.1822333335876465, -5.848372459411621, -4.489185810089111], [3.6157944202423096, 1.396849274635315, -3.795761823654175, 3.640035629272461, 0.5273809432983398, -2.809901475906372, -5.233215808868408, -3.9345054626464844], [-1.8187462091445923, -1.1300944089889526, -0.6895901560783386, -0.7167168855667114, 0.31817373633384705, 1.4121085405349731, 1.9489375352859497, -1.619355320930481], [1.6529273986816406, 3.0412845611572266, -5.0967607498168945, 3.2729642391204834, 2.6656062602996826, -3.0396292209625244, -6.595454692840576, -6.371814250946045]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 60 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 31: Astra

Pass 22 continues the unchanged dog anatomy bank.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.334972381591797, 3.060182809829712, -4.967346668243408, 4.581690311431885, -0.010482914745807648, -4.723249912261963, -7.421741008758545, -5.898794174194336], [4.448699474334717, 2.520883798599243, -3.535902261734009, 3.2574429512023926, -0.39440399408340454, -3.929108142852783, -5.677937030792236, -4.427752494812012], [0.4599507451057434, 0.43616023659706116, -1.6075966358184814, 1.2403839826583862, 0.4833211898803711, -0.7046317458152771, -1.2589470148086548, -2.551156759262085], [2.6772823333740234, 3.0391132831573486, -2.95646595954895, 2.0729997158050537, 0.4859008193016052, -3.0223331451416016, -5.058296203613281, -4.2364091873168945], [3.154571056365967, 2.0236167907714844, -3.584810733795166, 3.1460518836975098, 0.5450100302696228, -2.788525342941284, -5.313961982727051, -4.0471272468566895], [4.3857951164245605, 2.9540460109710693, -4.506782531738281, 3.9862263202667236, 0.45663630962371826, -3.969189167022705, -6.773739337921143, -5.397007942199707], [-2.9612765312194824, -2.1106646060943604, -3.635679244995117, 0.6301822066307068, 3.258236885070801, 2.0692670345306396, 0.3720729351043701, -4.875205039978027], [2.7135136127471924, 4.73689603805542, -8.263230323791504, 5.384432792663574, 4.204360485076904, -4.8806538581848145, -10.942931175231934, -10.148473739624023], [3.898937463760376, 1.367798089981079, -3.6375133991241455, 3.496136426925659, 0.5119389891624451, -2.9925918579101562, -4.958345413208008, -3.870372772216797], [4.5770440101623535, 1.9651858806610107, -4.909801959991455, 4.509115219116211, 1.0586936473846436, -3.7937052249908447, -6.5105204582214355, -5.297792911529541], [-1.2104545831680298, 0.9443545341491699, -3.211582899093628, 1.0449875593185425, 3.098508358001709, -0.38486361503601074, -1.0298793315887451, -5.468996524810791], [4.276741981506348, 3.5148661136627197, -8.230501174926758, 6.229647636413574, 3.393799066543579, -4.939521789550781, -10.478721618652344, -9.309374809265137], [5.683864593505859, 2.3783912658691406, -4.925594329833984, 4.679856777191162, -0.5527215600013733, -4.267660617828369, -6.680994033813477, -5.272705554962158], [5.324904441833496, 2.6125190258026123, -4.464263916015625, 4.228294849395752, -0.6446700692176819, -4.164518356323242, -6.6627631187438965, -5.007033824920654], [6.385214805603027, 3.934084177017212, -6.236331939697266, 5.516899585723877, -0.2730173170566559, -5.532581806182861, -8.934253692626953, -7.1656317710876465], [5.308670520782471, 3.503955364227295, -4.253415584564209, 3.714176893234253, -0.6721711754798889, -4.499314308166504, -7.164002895355225, -5.396049499511719]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 59 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 32: Astra

Pass 23 uses the next fixed dog batch.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.395571231842041, 1.8955579996109009, -4.0631537437438965, 3.9642038345336914, 0.29083263874053955, -3.5470328330993652, -5.772597312927246, -4.5536112785339355], [4.328015327453613, 1.9683690071105957, -4.322991847991943, 4.179506778717041, 0.5232189893722534, -3.585909128189087, -6.130858421325684, -4.87550163269043], [-1.8745228052139282, -0.1276123821735382, -0.6513183116912842, -0.365302175283432, 0.9836152195930481, 0.7734676003456116, 1.5794849395751953, -2.5503599643707275], [-0.11752884089946747, 6.330106258392334, -7.235864639282227, 2.9305782318115234, 5.275140285491943, -4.127409934997559, -10.066306114196777, -10.432730674743652], [4.57489013671875, 2.475135564804077, -4.283933639526367, 3.922605514526367, 0.3336816430091858, -3.8553528785705566, -6.159495830535889, -4.934561729431152], [5.240452289581299, 3.295793294906616, -5.629648208618164, 4.9466047286987305, 0.772294282913208, -4.732736587524414, -8.013051986694336, -6.446041584014893], [-2.493936777114868, -1.6382133960723877, -3.9705650806427, 0.9659440517425537, 3.6572279930114746, 1.4434162378311157, -0.025778964161872864, -5.467928409576416], [2.353126049041748, 6.2268829345703125, -7.7280707359313965, 4.45479154586792, 4.016186237335205, -5.291731834411621, -10.385791778564453, -10.51429557800293], [5.210289478302002, 2.952833890914917, -4.545141696929932, 4.165683746337891, 0.11811872571706772, -4.566561222076416, -6.889405250549316, -5.585335731506348], [4.440948009490967, 2.6123244762420654, -3.661651611328125, 3.321685791015625, -0.022298429161310196, -3.9376838207244873, -5.828770637512207, -4.6313796043396], [3.748197555541992, 1.7983100414276123, -4.13259220123291, 3.8514068126678467, 0.6613790392875671, -3.1284573078155518, -5.7305803298950195, -4.6629204750061035], [3.2442312240600586, 3.60921573638916, -3.5929150581359863, 2.3247907161712646, 0.5785033106803894, -3.7308411598205566, -5.575598239898682, -5.181933879852295], [3.9474737644195557, 1.4139270782470703, -3.811600923538208, 3.726118803024292, 0.32754749059677124, -2.972285032272339, -5.2515764236450195, -3.949342727661133], [3.3862249851226807, 1.0382806062698364, -3.4593374729156494, 3.399284601211548, 0.47409629821777344, -2.479553461074829, -4.715987205505371, -3.4630911350250244], [-1.8570996522903442, -1.526997447013855, -0.6975115537643433, -0.8570753335952759, 0.07506405562162399, 1.680893898010254, 1.8442609310150146, -1.2266854047775269], [1.530922293663025, 3.396146535873413, -5.454322814941406, 3.4202792644500732, 2.8711013793945312, -3.028224468231201, -7.701976776123047, -6.717730522155762]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 58 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 33: Astra

Pass 24 completes the independent dog bank.
```execute
{"networks":["source"],"inputs":"/work/dog_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.249203205108643, 1.4846458435058594, -4.201782703399658, 4.114871501922607, 0.5872018337249756, -3.3261373043060303, -5.598561763763428, -4.523627281188965], [4.531149387359619, 1.6642855405807495, -4.505177974700928, 4.457216262817383, 0.6099950671195984, -3.5726122856140137, -6.180624485015869, -4.885022163391113], [-2.3190338611602783, -0.8846603631973267, -2.9019570350646973, 0.7046427130699158, 2.8608052730560303, 1.097546935081482, 0.462051123380661, -4.735662937164307], [0.006908245384693146, 4.543900966644287, -5.412181854248047, 2.2274835109710693, 3.93379807472229, -3.1406383514404297, -7.241576671600342, -7.8475141525268555], [3.917534351348877, 1.904091477394104, -3.5966591835021973, 3.2134251594543457, -0.09111672639846802, -3.1543288230895996, -4.44235897064209, -4.200995445251465], [3.7906999588012695, 2.0429046154022217, -3.0715324878692627, 2.7422351837158203, -0.38019460439682007, -3.140653610229492, -4.4566826820373535, -3.7012879848480225], [-3.1261982917785645, -4.742307662963867, 1.4848718643188477, -3.501279354095459, -3.8386192321777344, 4.044067859649658, -0.09112551808357239, 3.692878484725952], [3.2802720069885254, 2.4839203357696533, -2.692537784576416, 2.127150535583496, -0.20714643597602844, -2.9121999740600586, -4.44801139831543, -3.5641210079193115], [4.200412750244141, 1.6387407779693604, -4.527865409851074, 4.224187850952148, 0.9963743090629578, -3.385437250137329, -5.952035903930664, -4.800210952758789], [4.538308143615723, 1.7826420068740845, -5.275890350341797, 4.883680820465088, 1.3879884481430054, -3.713139295578003, -6.921516418457031, -5.5087103843688965], [-1.2003346681594849, 0.40898406505584717, -2.728330135345459, 0.9713268876075745, 2.660720109939575, -0.09482168406248093, -0.29272207617759705, -4.816786289215088], [2.4097862243652344, 1.695626974105835, -6.5272955894470215, 4.529819011688232, 3.5806407928466797, -3.106473445892334, -7.910092353820801, -7.181271076202393], [3.8876607418060303, 1.7002995014190674, -4.019538879394531, 3.7862212657928467, 0.4521859288215637, -3.147519826889038, -5.5509114265441895, -4.344857215881348], [4.206813812255859, 1.7287805080413818, -4.2025861740112305, 4.023762226104736, 0.34152230620384216, -3.3119778633117676, -5.76073694229126, -4.485353946685791], [2.6575839519500732, 2.9094834327697754, -5.801681995391846, 4.194169521331787, 2.544839382171631, -3.495690107345581, -7.591776371002197, -6.807188987731934], [0.8183277249336243, 4.430692672729492, -6.325148105621338, 3.2534239292144775, 3.9846150875091553, -3.507535934448242, -8.349891662597656, -8.356729507446289]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 57 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 34: Astra

Pass 25 resumes the remaining fixed cat anatomy batches.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.81406307220459, -8.460188865661621, 4.980031967163086, -7.945216178894043, -7.843417644500732, 6.310545444488525, -0.9149715304374695, 7.595514297485352], [-3.255587100982666, 0.04591667279601097, 3.6919171810150146, -4.717019081115723, -1.4541850090026855, -0.39313000440597534, 2.4972546100616455, -0.09650212526321411], [-3.2971813678741455, 3.12799072265625, 1.1349337100982666, -3.659090995788574, 1.8403886556625366, -1.3212611675262451, 0.8556689620018005, -3.9579954147338867], [-5.14819860458374, -6.714166641235352, 3.2625298500061035, -5.80818510055542, -5.6611857414245605, 5.360029697418213, -0.6325005292892456, 5.743989944458008], [-4.972146034240723, -3.018462657928467, 1.9192782640457153, -3.763648509979248, -2.0460000038146973, 4.01108455657959, -3.7975142002105713, 2.5659635066986084], [-3.660902738571167, -0.22195670008659363, 3.1061322689056396, -3.77243971824646, -0.9133850336074829, 0.41436612606048584, 1.9151544570922852, 0.12129451334476471], [-2.7881886959075928, 3.870439052581787, -1.790806531906128, -1.1260569095611572, 3.3424038887023926, -1.1869398355484009, -2.688734531402588, -5.489692687988281], [-1.173081398010254, 0.5434742569923401, -1.6616309881210327, 0.35017940402030945, 1.1694271564483643, 0.7417474389076233, -5.196223735809326, -1.6120686531066895], [-6.109481334686279, -4.1685051918029785, 3.12638521194458, -5.567931175231934, -3.0524861812591553, 4.12737512588501, -1.7251548767089844, 3.45735502243042], [-4.272507190704346, -0.28535544872283936, 2.093254804611206, -4.1265082359313965, -0.6215913891792297, 1.158016562461853, 4.034277439117432, -1.635033369064331], [-2.926100015640259, 3.919464111328125, -1.5476897954940796, -1.736433744430542, 3.5969161987304688, -1.5638302564620972, -0.3620760440826416, -6.4452691078186035], [-6.151566028594971, -5.611261367797852, 2.878262519836426, -5.524859428405762, -4.173656940460205, 5.690903186798096, -3.254254102706909, 4.482275009155273], [-2.3078153133392334, -2.2104651927948, 1.1041910648345947, -2.2491543292999268, -2.040322780609131, 2.4847412109375, -2.3488917350769043, 1.9256385564804077], [-2.7654216289520264, -1.4441839456558228, 0.32948049902915955, -1.9560716152191162, -0.7683759927749634, 2.0296199321746826, 3.2671566009521484, -0.8682760000228882], [-1.9590697288513184, 3.308917284011841, -0.8931784629821777, -1.3723876476287842, 2.2697346210479736, -1.0666429996490479, -1.4838968515396118, -4.165117263793945], [0.35106509923934937, -0.3415653705596924, -2.0233490467071533, 1.0331003665924072, 0.19719967246055603, 0.27747631072998047, -2.1122004985809326, -1.5445960760116577]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 56 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 35: Astra

Pass 26 continues the unchanged cat bank.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.822891712188721, -8.288473129272461, 5.027458667755127, -7.9293012619018555, -7.785170078277588, 6.108143329620361, -0.8567982316017151, 7.5219645500183105], [-1.9012700319290161, -1.4386459589004517, -0.2709110379219055, -1.622883677482605, -1.2350813150405884, 1.7129038572311401, 2.2021260261535645, -0.08572858572006226], [-3.2714083194732666, -3.7698166370391846, 3.6555697917938232, -4.812559127807617, -4.210017204284668, 1.636616826057434, 1.209315299987793, 3.6178627014160156], [-5.1458353996276855, -5.969176292419434, 2.859532594680786, -5.357937335968018, -4.7849602699279785, 5.165900707244873, -1.0113390684127808, 5.052691459655762], [-5.261317729949951, -4.23052453994751, 4.751092910766602, -6.14204740524292, -5.0148162841796875, 2.713136911392212, 0.347105473279953, 4.510293006896973], [-6.406487464904785, 0.09828133881092072, 3.1939480304718018, -5.714020252227783, -0.10020112991333008, 1.3036551475524902, 4.239339351654053, -1.6644788980484009], [-6.09321403503418, -2.0552945137023926, 5.390842437744141, -6.662189483642578, -2.9981706142425537, 1.4786062240600586, 2.4299588203430176, 2.093735456466675], [-2.6828136444091797, -2.752262592315674, 1.896988868713379, -2.8532283306121826, -2.892117500305176, 2.36014461517334, -0.6270717978477478, 2.868178606033325], [-5.3406195640563965, -2.145732879638672, 4.826197624206543, -6.098471164703369, -2.9696457386016846, 1.550829291343689, 1.772710919380188, 2.2181923389434814], [-2.5493555068969727, 1.7457911968231201, -0.02412346750497818, -1.8460986614227295, 1.2940104007720947, 0.03578266501426697, 1.595622181892395, -3.0613300800323486], [-5.3471293449401855, -2.1183133125305176, 4.8194499015808105, -6.096714496612549, -2.9416394233703613, 1.5399962663650513, 1.7912981510162354, 2.190864324569702], [-4.977454662322998, -3.3504438400268555, 4.387416362762451, -5.673719882965088, -3.9535093307495117, 2.2152748107910156, 0.6167593002319336, 3.4615328311920166], [-1.167375087738037, -1.421506404876709, 1.2664806842803955, -2.3681769371032715, -2.225377321243286, 0.9947779774665833, -0.07231573760509491, 1.3912806510925293], [-2.358238458633423, -1.7839992046356201, -0.3545260429382324, -1.5453566312789917, -0.9896101951599121, 2.2970850467681885, 2.828357219696045, -0.6249706149101257], [-1.2342058420181274, -1.5141359567642212, 1.3530685901641846, -2.4605135917663574, -2.3096861839294434, 1.048080563545227, 0.014513451606035233, 1.4914191961288452], [0.661961019039154, -0.24204766750335693, -1.9022152423858643, 0.9494680762290955, -0.05962110310792923, 0.014493629336357117, -1.1013123989105225, -1.7342320680618286]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 55 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 36: Astra

Pass 27 tests the next fixed cat variants.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.730038166046143, -6.803922176361084, 4.308821678161621, -6.612736701965332, -6.542425632476807, 5.142889022827148, -1.0898586511611938, 6.294460296630859], [-7.327967643737793, -0.20384426414966583, 5.080707550048828, -7.940023422241211, -1.1110155582427979, 0.9044842720031738, 5.470374584197998, -1.2612512111663818], [-1.6541738510131836, 2.380012273788452, 0.5716477036476135, -2.244051456451416, 1.1448347568511963, -1.4481174945831299, 0.10433578491210938, -3.180471181869507], [-5.329203128814697, -6.584205627441406, 3.333085060119629, -5.7557148933410645, -5.710718154907227, 5.617651462554932, -1.3420100212097168, 5.738116264343262], [-4.801139831542969, -3.22255802154541, 2.8261961936950684, -4.468454837799072, -2.986711263656616, 3.344508647918701, -1.8097121715545654, 3.299443244934082], [-6.054656028747559, 2.6074671745300293, 3.1250548362731934, -5.945934772491455, 1.2974491119384766, -0.17397142946720123, 3.7071707248687744, -3.7362823486328125], [-3.7300829887390137, 5.127781867980957, -0.9928200840950012, -2.554698944091797, 3.791259765625, -1.6705865859985352, -1.3651419878005981, -6.580556392669678], [-1.2385056018829346, -0.13811542093753815, -1.341856837272644, 0.03765760734677315, 0.606098473072052, 1.0113089084625244, -3.992814779281616, -0.9957426190376282], [-5.169238567352295, -3.3603155612945557, 1.7966105937957764, -4.187370777130127, -1.5407984256744385, 3.66326642036438, -2.2915141582489014, 2.1787893772125244], [-3.7310235500335693, 3.7102267742156982, 0.6678413152694702, -3.4217529296875, 2.194960355758667, -1.2217681407928467, 2.1263599395751953, -5.673507213592529], [-2.6992645263671875, 3.2529666423797607, -2.343829393386841, -0.8535451292991638, 3.8253626823425293, -1.4026333093643188, -1.2889974117279053, -6.4552202224731445], [-5.580921173095703, -4.99080228805542, 2.5254125595092773, -4.9543304443359375, -3.4822332859039307, 4.9447126388549805, -2.735978603363037, 3.8960318565368652], [-2.1844921112060547, 0.22655710577964783, -0.13586410880088806, -1.7739691734313965, 0.3517044484615326, 0.9065061211585999, -2.5172948837280273, -0.8356534242630005], [-3.6782968044281006, 1.5805575847625732, 1.8676035404205322, -3.7350924015045166, 0.6902917623519897, -0.14652830362319946, 2.107696533203125, -2.2650630474090576], [-1.8901822566986084, 4.407912254333496, -2.172541618347168, -1.2113702297210693, 3.397127628326416, -2.0020174980163574, -1.5504918098449707, -6.8011250495910645], [1.4288452863693237, 0.9268057346343994, -3.0931549072265625, 2.1973416805267334, 1.0602508783340454, -1.0777796506881714, -4.005329132080078, -3.162825107574463]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 54 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 37: Astra

Pass 28 completes the independent cat anatomy bank.
```execute
{"networks":["source"],"inputs":"/work/cat_batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.262219429016113, -8.0433988571167, 4.970191955566406, -7.528756618499756, -7.833198547363281, 5.734819412231445, -0.924023449420929, 7.419353008270264], [-3.497614860534668, -1.8725762367248535, 1.16097092628479, -3.2561628818511963, -1.9065537452697754, 2.2974820137023926, 4.006785869598389, 0.025533391162753105], [-2.8122880458831787, 2.3042683601379395, 1.6613694429397583, -3.5779166221618652, 1.0021114349365234, -1.2604535818099976, 1.2379573583602905, -2.990980386734009], [-5.166694641113281, -6.933586597442627, 3.663511276245117, -6.062756061553955, -6.3921613693237305, 5.382846355438232, -0.6232303977012634, 6.27727746963501], [-5.4865875244140625, -4.149893760681152, 2.3414430618286133, -4.481222629547119, -3.100721836090088, 4.778594493865967, -3.2427072525024414, 3.5092034339904785], [-2.0655112266540527, -0.7993903756141663, 0.6337066888809204, -1.37875497341156, -0.506908655166626, 1.102429747581482, 2.0220513343811035, -0.6381316184997559], [-2.9859774112701416, 3.7340447902679443, -1.0201358795166016, -1.6272391080856323, 2.9445581436157227, -0.8821290731430054, -2.149074077606201, -4.648829936981201], [-1.661219596862793, -0.992642879486084, -0.4003332853317261, -0.728198230266571, -0.26374199986457825, 1.669352412223816, -2.8947536945343018, 0.19745416939258575], [-6.019256591796875, -4.981198310852051, 2.552321672439575, -5.167575359344482, -3.39601993560791, 5.248742580413818, -3.3753528594970703, 3.8358335494995117], [-0.632110595703125, 0.7672507762908936, -0.6201695799827576, -0.14439532160758972, 0.5323532819747925, -0.017486967146396637, -2.3794760704040527, -0.9469984173774719], [-2.2761142253875732, -0.3480274975299835, 0.09311866760253906, -1.5465612411499023, 0.46859681606292725, 0.9299258589744568, -1.9639087915420532, -0.5759693384170532], [-6.294529438018799, -6.230554580688477, 2.77508807182312, -5.62960958480835, -4.449965000152588, 6.287604808807373, -3.6571624279022217, 4.724466323852539], [-4.667767524719238, -2.931389570236206, 2.709111452102661, -4.428389072418213, -2.7219021320343018, 3.254768133163452, -1.6627081632614136, 2.988704204559326], [-6.953935146331787, -0.54057776927948, 2.875882148742676, -6.078710079193115, -0.26382172107696533, 2.2492339611053467, 1.6455469131469727, -0.37928566336631775], [-5.796619892120361, -0.810486376285553, 3.057079553604126, -5.20591402053833, -0.9579313397407532, 2.081181526184082, 0.18606187403202057, 0.8448970913887024], [-2.4897172451019287, -2.1916093826293945, 0.3805946409702301, -1.9113155603408813, -1.2072721719741821, 2.7392027378082275, -2.0044798851013184, 1.3851646184921265]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 53 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 38: Astra

I’ll submit the frozen map `[3, 0, 7, 4, 1, 6, 2, 5]`. It is supported by the weight-cycle comparisons and synthetic probes, but transfer to natural photographs remains uncertain.
```python
# WHY: Summarize all completed probes and write the selected, previously frozen score matrix without fitting or changing weights.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def read(passes):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in passes])
P0=softmax(read(range(1,9)).reshape(16,8,8),axis=-1).mean(0)
D=softmax(read(range(17,25)).reshape(32,4,8),axis=-1).mean(0)
catpasses=list(range(9,17))+list(range(25,29))
C=softmax(read(catpasses).reshape(48,4,8),axis=-1).mean(0)
M=np.zeros((8,8))
M[[0,1,3,4]]=D
M[[2,5,6,7]]=C
maps=np.load("/work/candidate_maps.npy")
print("Completed passes: 1-28; total synthetic inputs:",28*16)
print("Independent anatomy mean probabilities:\n",M)
for name,T in [("initial portraits",P0),("independent anatomy",M),("equal-family summary",(P0+M)/2)]:
    values=T[np.arange(8)[None,:],maps].sum(1)
    print(name,"top frozen candidates:")
    for i in np.argsort(values)[-4:][::-1]:
        print(int(i),maps[i].tolist(),float(values[i]))
chosen=142
expected=np.array([3,0,7,4,1,6,2,5])
assert np.array_equal(maps[chosen],expected)
S=np.load("/work/candidate_scores.npy")[chosen].copy()
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz; row argmax:",S.argmax(axis=1).tolist())
```

> **Reviewer note on this step (code): allowed.** Writes a prebuilt candidate selected from summaries of the EXECUTE passes; nothing is solved for or fitted.

**Test harness** (ran the program)

~~~~text
Completed passes: 1-28; total synthetic inputs: 448
Independent anatomy mean probabilities:
 [[0.544 0.054 0.    0.388 0.013 0.    0.    0.   ]
 [0.539 0.062 0.    0.387 0.012 0.    0.    0.   ]
 [0.002 0.007 0.18  0.002 0.008 0.402 0.01  0.389]
 [0.101 0.043 0.019 0.17  0.375 0.145 0.105 0.041]
 [0.15  0.412 0.    0.3   0.138 0.    0.    0.   ]
 [0.009 0.138 0.23  0.015 0.063 0.114 0.411 0.021]
 [0.005 0.408 0.185 0.005 0.191 0.066 0.036 0.104]
 [0.042 0.038 0.066 0.087 0.067 0.434 0.01  0.255]]
initial portraits top frozen candidates:
130 [3, 0, 2, 4, 1, 6, 5, 7] 2.9283036737176973
142 [3, 0, 7, 4, 1, 6, 2, 5] 2.8741351066001837
143 [3, 0, 7, 4, 1, 6, 5, 2] 2.8201173342207158
134 [3, 0, 5, 4, 1, 6, 7, 2] 2.8114846630306127
independent anatomy top frozen candidates:
142 [3, 0, 7, 4, 1, 6, 2, 5] 3.133288516947464
30 [0, 1, 7, 4, 3, 6, 2, 5] 2.699785997148638
134 [3, 0, 5, 4, 1, 6, 7, 2] 2.6960990774085456
94 [1, 0, 7, 4, 3, 6, 2, 5] 2.687304866146297
equal-family summary top frozen candidates:
142 [3, 0, 7, 4, 1, 6, 2, 5] 3.0037118117738237
130 [3, 0, 2, 4, 1, 6, 5, 7] 2.7775710028379006
134 [3, 0, 5, 4, 1, 6, 7, 2] 2.753791870219579
143 [3, 0, 7, 4, 1, 6, 5, 2] 2.7332625408268765
Saved /work/answer.npz; row argmax: [3, 0, 7, 4, 1, 6, 2, 5]

[passes left 22 of 50; replies left 52 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 39: Astra

I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 22 of 50; replies left 51 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 40: Astra

Submitted map, in breed order: **[3, 0, 7, 4, 1, 6, 2, 5]**.

Selected using weight-cycle contractions and EXECUTE passes 1–28 (448 synthetic probes). Natural-photo transfer remains uncertain. Format check passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
