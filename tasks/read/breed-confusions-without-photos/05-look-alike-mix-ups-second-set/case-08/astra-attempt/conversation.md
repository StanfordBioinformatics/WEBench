# Conversation: Find breed confusions without any photos (look-alike mix-ups, second set), case 08

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 61 |
| Test runs used | 50 of 50 |
| Thinking time | 39 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-coded two procedural renderers that draw each breed from general knowledge: coat colours and patterns, ear shape and length, muzzle, body proportions and backgrounds. It ran 800 fixed probes through EXECUTE over 50 passes and averaged softmax probabilities per breed, overall and by probe type. It then enumerated cycle-type permutations within each quad and picked the cat and dog maps with high summed mean probability, partly guided by fc2 cosine pairings, giving a one-hot S with row argmax [4,1,5,7,0,2,6,3].

**Rule check (followed the rules):** All code is weight-only analysis, rendering of fixed probes, or analysis of EXECUTE pass files. The answer was picked from candidate maps enumerated in advance; no forward pass or fitting was done outside EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for label relationships, then use predesigned synthetic probes for visual cues. I won’t optimize inputs against network outputs.

```python
# WHY: Inspect weight statistics and head relationships without evaluating the network on an input.
import numpy as np
from pathlib import Path
p=Path("/work"); p.mkdir(exist_ok=True)
print(type(W))
names=list(W.keys())
print(names)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in names})
for k in names:
    a=np.asarray(W[k])
    print(k, a.shape, "range", np.round([a.min(),a.max()],4),
          "mean/std", np.round([a.mean(),a.std()],4))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 bias",b)
print("fc2 cosine\n",np.round((F@F.T)/np.sqrt(np.outer((F*F).sum(1),(F*F).sum(1))),3))
print("fc2 row norm",np.linalg.norm(F,axis=1))
print("fc1 bias",np.round(np.asarray(W["fc1_b"]),3))
```

> **Reviewer note on this step (code): allowed.** Weight statistics and fc2 row cosines only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) range [-0.6786  0.7722] mean/std [-0.0018  0.2286]
conv1_b (32,) range [-0.5682  0.5615] mean/std [-0.021   0.2851]
conv2_w (64, 32, 5, 3) range [-0.1365  0.1551] mean/std [-0.0031  0.0318]
conv2_b (64,) range [-2.3798  2.1351] mean/std [0.4478 0.8204]
conv3_w (96, 64, 3, 3) range [-0.1673  0.1768] mean/std [-0.0026  0.0415]
conv3_b (96,) range [-1.9868  1.5149] mean/std [0.3798 0.6838]
conv4_w (96, 24, 3, 3) range [-0.2186  0.2605] mean/std [0.0006 0.0612]
conv4_b (96,) range [-2.0023  2.4276] mean/std [-0.187   1.0564]
conv5_w (128, 96, 1, 7) range [-0.0714  0.0688] mean/std [-0.0007  0.0145]
conv5_b (128,) range [-1.6218  1.7144] mean/std [0.2371 0.7635]
conv6_w (128, 128, 7, 1) range [-0.1127  0.1074] mean/std [-0.0009  0.0213]
conv6_b (128,) range [-1.703   2.8565] mean/std [0.2222 1.0777]
attn_q (128,) range [-0.1403  0.1032] mean/std [0.0018 0.05  ]
fc1_w (128, 128) range [-0.1952  0.1751] mean/std [0.0005 0.0597]
fc1_b (128,) range [-0.0972  0.1205] mean/std [0.0032 0.0578]
fc2_w (8, 128) range [-0.2286  0.1342] mean/std [-0.0098  0.0667]
fc2_b (8,) range [-0.0629  0.1031] mean/std [0.0244 0.0586]
fc2 bias [ 0.10309995 -0.06261691 -0.06289753  0.06639092  0.04683874  0.08290116
  0.00988489  0.01163293]
fc2 cosine
 [[ 1.    -0.293 -0.304  0.095  0.306 -0.287 -0.199  0.157]
 [-0.293  1.     0.134 -0.141 -0.403  0.405  0.384 -0.299]
 [-0.304  0.134  1.    -0.131 -0.155  0.408  0.124 -0.213]
 [ 0.095 -0.141 -0.131  1.     0.262 -0.074 -0.267  0.361]
 [ 0.306 -0.403 -0.155  0.262  1.    -0.291 -0.212  0.364]
 [-0.287  0.405  0.408 -0.074 -0.291  1.     0.119 -0.316]
 [-0.199  0.384  0.124 -0.267 -0.212  0.119  1.    -0.119]
 [ 0.157 -0.299 -0.213  0.361  0.364 -0.316 -0.119  1.   ]]
fc2 row norm [0.82366986 0.71496545 0.72864432 0.73996042 0.70839283 0.76623329
 0.85169939 0.75377542]
fc1 bias [ 0.095 -0.024  0.076  0.045 -0.036 -0.071  0.03  -0.009 -0.075 -0.002
 -0.022  0.031 -0.049 -0.079 -0.02   0.061 -0.069  0.071 -0.062 -0.03
 -0.054  0.029 -0.032 -0.088  0.038 -0.051 -0.068  0.04  -0.017  0.024
 -0.059 -0.052  0.072 -0.06  -0.056  0.076 -0.007  0.105  0.035  0.121
  0.019  0.043 -0.019  0.086  0.013 -0.078 -0.056  0.066  0.092  0.06
 -0.069  0.051 -0.035  0.031  0.003 -0.062 -0.045 -0.004  0.009  0.071
 -0.097 -0.069  0.085 -0.042 -0.021 -0.026  0.004  0.086 -0.084  0.1
  0.005 -0.003 -0.091  0.072 -0.08   0.12  -0.029 -0.081 -0.027  0.077
 -0.053 -0.057  0.001  0.066  0.037 -0.082 -0.09   0.099  0.012 -0.002
 -0.041  0.031  0.069 -0.02  -0.018 -0.011  0.042 -0.03  -0.083 -0.011
  0.001  0.015  0.097  0.031 -0.021  0.086  0.09  -0.002  0.072  0.083
  0.1   -0.067 -0.044 -0.006  0.005 -0.022  0.081  0.058  0.038 -0.007
  0.004  0.095  0.03   0.051 -0.078 -0.033  0.002 -0.039]

[passes left 50 of 50; replies left 89 of 90; to
... [27 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The head weights show tentative pairings: cat units 0–4 and 3–7, and dog units 1–6 and 2–5. Correlation alone cannot tell whether a pair retained or exchanged labels.

```python
# WHY: Compare label directions through weight products and enumerate the permitted maps.
# These are weight-only calculations, not forward evaluations.
import numpy as np, itertools
w=np.load("/work/weights_copy.npz")
F=w["fc2_w"]
def cosine(A):
    return (A@A.T)/np.maximum(np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),1e-12)
A=F@w["fc1_w"]
for title,M in [("fc2 centered",F-F.mean(0)),("fc2 @ fc1",A),
                ("fc2 @ fc1 centered",A-A.mean(0))]:
    print(title,"\n",np.round(cosine(M),3))
# Linear weight-path summaries omit all nonlinear operations and biases.
G=A@w["conv6_w"].sum((2,3))@w["conv5_w"].sum((2,3))
R=np.eye(96)
for q in range(4):
    R[q*24:(q+1)*24,q*24:(q+1)*24]+=w["conv4_w"][q*24:(q+1)*24].sum((2,3))
G=G@R@w["conv3_w"].sum((2,3))@w["conv2_w"].sum((2,3))
C=G@w["conv1_w"].sum((2,3))
print("Linear signed RGB weight paths (not predictions):\n",np.round(C,5))
for quad in [[0,3,4,7],[1,2,5,6]]:
    print("quad",quad)
    a,b,c,d=quad
    for pairs in [[(a,b),(c,d)],[(a,c),(b,d)],[(a,d),(b,c)]]:
        print(pairs, "cosine sums", [
            round(sum(cosine(M)[i,j] for i,j in pairs),4)
            for M in [F,F-F.mean(0),A,A-A.mean(0)]])
def maps(quad):
    ans=[]
    for p in itertools.permutations(quad):
        seen=set(); lengths=[]
        d=dict(zip(quad,p))
        for x in quad:
            if x not in seen:
                z=x; n=0
                while z not in seen:
                    seen.add(z); n+=1; z=d[z]
                lengths.append(n)
        if sorted(lengths) in [[1,1,1,1],[1,1,2],[2,2],[4]]:
            ans.append(p)
    return np.array(ans,dtype=int)
cats=maps([0,3,4,7]); dogs=maps([1,2,5,6])
np.savez("/work/map_candidates.npz",cats=cats,dogs=dogs)
print("Predesigned map candidates:", len(cats), "cat maps;",len(dogs),"dog maps.")
```

> **Reviewer note on this step (code): allowed.** Linear weight-path products and enumeration of permitted maps use weights only.

**Test harness** (ran the program)

~~~~text
fc2 centered 
 [[ 1.    -0.373 -0.393  0.007  0.262 -0.398 -0.303  0.089]
 [-0.373  1.     0.045 -0.302 -0.547  0.33   0.307 -0.452]
 [-0.393  0.045  1.    -0.298 -0.281  0.331  0.011 -0.365]
 [ 0.007 -0.302 -0.298  1.     0.152 -0.254 -0.471  0.258]
 [ 0.262 -0.547 -0.281  0.152  1.    -0.459 -0.367  0.284]
 [-0.398  0.33   0.331 -0.254 -0.459  1.    -0.009 -0.507]
 [-0.303  0.307  0.011 -0.471 -0.367 -0.009  1.    -0.277]
 [ 0.089 -0.452 -0.365  0.258  0.284 -0.507 -0.277  1.   ]]
fc2 @ fc1 
 [[ 1.    -0.654 -0.66   0.223  0.608 -0.701 -0.463  0.437]
 [-0.654  1.     0.534 -0.485 -0.858  0.792  0.612 -0.731]
 [-0.66   0.534  1.    -0.469 -0.638  0.728  0.374 -0.625]
 [ 0.223 -0.485 -0.469  1.     0.535 -0.485 -0.671  0.61 ]
 [ 0.608 -0.858 -0.638  0.535  1.    -0.792 -0.606  0.772]
 [-0.701  0.792  0.728 -0.485 -0.792  1.     0.395 -0.823]
 [-0.463  0.612  0.374 -0.671 -0.606  0.395  1.    -0.397]
 [ 0.437 -0.731 -0.625  0.61   0.772 -0.823 -0.397  1.   ]]
fc2 @ fc1 centered 
 [[ 1.    -0.665 -0.641  0.258  0.631 -0.678 -0.498  0.459]
 [-0.665  1.     0.499 -0.532 -0.877  0.781  0.572 -0.805]
 [-0.641  0.499  1.    -0.487 -0.622  0.718  0.312 -0.666]
 [ 0.258 -0.532 -0.487  1.     0.556 -0.495 -0.754  0.615]
 [ 0.631 -0.877 -0.622  0.556  1.    -0.768 -0.655  0.778]
 [-0.678  0.781  0.718 -0.495 -0.768  1.     0.348 -0.856]
 [-0.498  0.572  0.312 -0.754 -0.655  0.348  1.    -0.481]
 [ 0.459 -0.805 -0.666  0.615  0.778 -0.856 -0.481  1.   ]]
Linear signed RGB weight paths (not predictions):
 [[  19.33212   -5.19363   97.42227]
 [ -97.46766   -7.63004   -1.15454]
 [ -22.22972  -65.42336   23.59579]
 [   4.80739   79.86129  -45.3528 ]
 [  94.31172    5.50185  -32.75022]
 [ -39.08931 -135.08614   68.94324]
 [ -10.14305  116.66861 -103.60207]
 [  55.9269   127.54267 -113.72176]]
quad [0, 3, 4, 7]
[(0, 3), (4, 7)] cosine sums [np.float64(0.459), np.float64(0.2905), np.float64(0.9953), np.float64(1.0363)]
[(0, 4), (3, 7)] cosine sums [np.float64(0.6672), np.float64(0.5195), np.float64(1.2179), np.float64(1.2452)]
[(0, 7), (3, 4)] cosine sums [np.float64(0.4183), np.float64(0.2416), np.float64(0.9728), np.float64(1.0153)]
quad [1, 2, 5, 6]
[(1, 2), (5, 6)] cosine sums [np.float64(0.2528), np.float64(0.0357), np.float64(0.9294), np.float64(0.8467)]
[(1, 5), (2, 6)] cosine sums [np.float64(0.5285), np.float64(0.3411), np.float64(1.166), np.float64(1.0923)]
[(1, 6), (2, 5)] cosine sums [np.float64(0.7924), np.float64(0.6373), np.float64(1.3406), np.float64(1.2899)]
Predesigned map candidates: 16 cat maps; 16 dog maps.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll prebuild the probes before seeing any outputs. They use breed-associated coat colors, markings, ear shapes, and body proportions; they are drawings, not substitutes for natural photographs.

```python
# WHY: Construct a fixed, behavior-independent suite of synthetic visual probes.
# No weights or network evaluations are used in rendering these images.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
breeds=["Abyssinian","Basset Hound","Beagle","Bengal","Egyptian Mau",
        "English Cocker Spaniel","English Setter","Maine Coon"]
cat_ids={0,3,4,7}

def ellipse(x,y,cx,cy,rx,ry,angle=0):
    a=np.cos(angle)*(x-cx)+np.sin(angle)*(y-cy)
    b=-np.sin(angle)*(x-cx)+np.cos(angle)*(y-cy)
    return np.sqrt((a/rx)**2+(b/ry)**2)
def tri(x,y,pts,soft=.015):
    ds=[]
    for k in range(3):
        a=np.array(pts[k]); b=np.array(pts[(k+1)%3])
        c=np.array(pts[(k+2)%3])
        cross=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        d=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/np.linalg.norm(b-a)
        ds.append(d*np.sign(cross))
    return np.clip(np.minimum.reduce(ds)/soft+.5,0,1)
def noise(rng,scale=1):
    n=gaussian_filter(rng.normal(size=(N,N)),scale)
    return n/(n.std()+1e-9)
def coat_params(j,v):
    # Coat varieties are fixed from general breed knowledge.
    if j==0:
        return np.array([(139,85,47),(165,98,48),(126,115,104),(110,68,43)][v%4])/255
    if j==3:
        return np.array([(183,137,79),(172,128,79),(196,170,121),(157,157,148)][v%4])/255
    if j==4:
        return np.array([(166,166,157),(182,181,172),(130,132,129),(142,127,103)][v%4])/255
    if j==7:
        return np.array([(119,103,78),(159,149,128),(143,146,143),(167,113,63),
                         (90,83,74),(143,125,94)][v%6])/255
    if j==5:
        return np.array([(169,110,51),(189,132,62),(35,31,27),(102,56,27),
                         (39,36,33),(170,119,61)][v%6])/255
    return np.array([(161,103,55),(139,86,42),(180,129,73),(157,108,65)][v%4])/255

def make(j,v):
    rng=np.random.default_rng(100000+7919*v+101*j)
    color=coat_params(j,v)
    grain=noise(rng,.5)
    softnoise=noise(rng,3)
    wave=noise(rng,1.2)
    # Fixed environmental variety: grass, neutral interior, warm floor, foliage.
    bgcols=np.array([[.40,.47,.26],[.66,.62,.55],[.43,.32,.23],
                     [.25,.32,.24],[.73,.72,.68],[.37,.40,.43]])
    bg=bgcols[v%6]
    image=np.clip(bg+softnoise[...,None]*.065+
                  gaussian_filter(rng.normal(size=(N,N,3)),(5,5,0))*.2,0,1)
    image+=grain[...,None]*.008
    full=64<=v<88
    texture=v>=88
    # Mirror and framing variation are fixed independently of model results.
    xx=X*(-1 if v%2 else 1)
    yy=Y
    shiftx=rng.uniform(-.10,.10); shifty=rng.uniform(-.09,.06)
    scale=rng.uniform(.87,1.12)
    xx=(xx-shiftx)/scale; yy=(yy-shifty)/scale

    def paint(mask,c,shading=None):
        nonlocal image
        if np.ndim(c)==1: c=np.broadcast_to(c,(N,N,3))
        if shading is not None: c=np.asarray(c)*np.asarray(shading)[...,None]
        m=np.clip(mask,0,1)[...,None]
        image=image*(1-m)+np.clip(c,0,1)*m

    def fur(x,y,region="head"):
        z=np.ones((N,N,3))*color
        if j in cat_ids:
            if j==0:
                # Fine ticked ruddy fur, with a darker dorsal/forehead band.
                mark=.12*np.exp(-(x/.20)**2)
            elif j in (3,4):
                # Spotted coat; narrow forehead/cheek stripes on the face.
                spots=np.zeros((N,N))
                for k in range(45 if region=="body" else 26):
                    cx,cy=rng.uniform(-1,1,2)
                    r=rng.uniform(.035,.09) if j==3 else rng.uniform(.025,.06)
                    d=ellipse(x,y,cx,cy,r,r*rng.uniform(.65,1.1))
                    if j==3 and v%3!=1:
                        spot=np.exp(-((d-.9)/.28)**2)*.48+np.exp(-d*d)*.12
                    else: spot=np.exp(-d*d*1.8)*.52
                    spots=np.maximum(spots,spot)
                mark=spots
                if region=="head":
                    mark+=.28*(np.cos(23*x+4*y)> .78)*(y<-.14)*(np.abs(x)<.31)
                    mark+=.26*np.exp(-((np.abs(x)-.28)/.12)**2)*(np.cos(26*y-7*np.abs(x))>.74)
            else:
                # Long-haired tabby: broader broken stripes and fluffy texture.
                mark=.27*(.5+.5*np.cos(17*x+5*np.sin(8*y)))**8
                if v%6==3: mark*=.6
            z*=1-np.clip(mark,0,.65)[...,None]
        elif j in (1,2):
            # Tan head/ears; dark saddle on torso, white blaze and muzzle later.
            if region=="body":
                saddle=np.exp(-((x-.10)/.70)**4-((y+.10)/.48)**4)
                z=z*(1-saddle[...,None])+np.array([.12,.10,.085])*saddle[...,None]
        elif j==6:
            z=np.ones((N,N,3))*np.array([.84,.83,.79])
            flecks=(wave>.75)*np.clip((wave-.75)*1.1,0,.85)
            z*=1-flecks[...,None]
            patch=np.exp(-((x+.40)/.24)**4-((y+.15)/.35)**4)
            z=z*(1-patch[...,None])+np.array([.12,.105,.09])*patch[...,None]
        fuzz=.022*grain+.025*wave
        if j in (5,7): fuzz+=.035*np.sin(55*x+7*wave+5*y)
        return np.clip(z+fuzz[...,None],.015,.98)

    if texture:
        z=fur(xx*1.4,yy*1.4,"body")
        shade=.88+.10*np.cos(2.1*xx)+.05*softnoise
        paint(np.ones((N,N)),z,shade)
    else:
        if full:
            # Side-on body with a forward-facing head; height depends on breed.
            bx,by=.12,.23
            rx=.65; ry=.24 if j in cat_ids else (.28 if j==1 else .26)
            bdist=ellipse(xx,yy,bx,by,rx,ry)
            bodymask=np.clip((1-bdist)*45+.5+(.18*wave if j in (5,7) else 0),0,1)
            bodyfur=fur((xx-bx)/.8,(yy-by)/.5,"body")
            leglen=.24 if j==1 else (.44 if j in (2,6,7) else .37)
            for lx in [-.37,-.19,.45,.62]:
                lm=np.clip((1-ellipse(xx,yy,lx,.38+leglen/2,.065,leglen/2+.05))*35+.5,0,1)
                lc=(np.array([.82,.80,.74]) if j in (1,2,6) else color)
                paint(lm,lc+grain[...,None]*.02,.83+.12*np.cos(xx*3))
            # Tail.
            if j in cat_ids:
                tx=.65+.09*np.sin(6*(yy-.02))
                tm=np.exp(-((xx-tx)/(.09 if j==7 else .045))**4)*(yy>-.43)*(yy<.35)
                paint(tm,color*.77+grain[...,None]*.02)
            elif j!=5:
                tm=np.exp(-((yy-(.20-.7*(xx-.55)))/.045)**4)*(xx>.55)*(xx<.94)
                paint(tm,np.array([.78,.77,.72]))
            paint(bodymask,bodyfur,.76+.24*np.sqrt(np.clip(1-bdist*bdist,0,1)))
            hx=-.49; hy=-.05; hs=.43 if j in cat_ids else .48
            x=(xx-hx)/hs; y=(yy-hy)/hs
        else:
            x=xx; y=yy
            body=ellipse(x,y,0,.94,.75 if j!=7 else .89,.75)
            bodymask=np.clip((1-body)*32+.5+(.25*wave if j in (5,7) else 0),0,1)
            bodyfur=fur(x,y,"body")
            if j in (1,2,6):
                chest=np.exp(-(x/.47)**4-((y-.7)/.8)**4)
                bodyfur=bodyfur*(1-chest[...,None])+np.array([.85,.83,.77])*chest[...,None]
            if j==7:
                bib=np.exp(-(x/.32)**4-((y-.60)/.45)**4)*.35
                bodyfur=bodyfur*(1-bib[...,None])+np.array([.76,.73,.65])*bib[...,None]
            paint(bodymask,bodyfur,.74+.24*np.sqrt(np.clip(1-body*body,0,1)))
        if j in cat_ids:
            wide={0:.37,3:.43,4:.40,7:.48}[j]
            h={0:.44,3:.43,4:.43,7:.47}[j]
            cy=-.11
            ear_top={0:-.94,3:-.80,4:-.86,7:-.97}[j]
            for s in [-1,1]:
                pts=[(s*.15,-.38),(s*(wide+.06),-.32),(s*(wide-.055),ear_top)]
                em=tri(x,y,pts,.025)
                paint(em,color*.81+grain[...,None]*.023)
                pts2=[(s*.23,-.43),(s*(wide-.005),-.40),(s*(wide-.065),ear_top+.13)]
                paint(tri(x,y,pts2,.025),np.array([.44,.30,.25])*.8+color*.2)
                if j==7:
                    tuft=np.exp(-((x-s*(wide-.055))/.015)**2)*(y<ear_top+.08)*(y>ear_top-.10)
                    paint(tuft,color*.55)
            hd=ellipse(x,y,0,cy,wide,h)
            # Cheek widening and fur-boundary variation.
            cheeks=np.minimum(ellipse(x,y,-.21,.10,.25,.20),ellipse(x,y,.21,.10,.25,.20))
            d=np.minimum(hd,cheeks) if j==7 else hd
            hm=np.clip((1-d)*40+.5+(.45*wave if j==7 else .10*wave),0,1)
            hf=fur(x,y,"head")
            shade=.72+.29*np.sqrt(np.clip(1-hd**2,0,1))+.06*(-x)
            paint(hm,hf,shade)
            # Upper eye marking and almond-shaped eyes.
            ey=-.17; ex=.205 if j!=0 else .18
            for s in [-1,1]:
                dx=x-s*ex; dy=y-ey-.12*s*dx
                eye_d=(dx/.115)**2+(dy/.051)**2
                paint(np.clip((1-eye_d)*5,0,1),np.array([.075,.067,.052]))
                ed=(dx/.091)**2+(dy/.035)**2
                iris=np.array([.54,.55,.20]) if j in (0,3) else np.array([.47,.58,.30])
                paint(np.clip((1-ed)*5,0,1),iris)
                pupil=np.exp(-(dx/.018)**4-(dy/.034)**4)
                paint(pupil,np.array([.035,.035,.027]))
                gl=np.exp(-((dx+.020)/.012)**2-((dy+.012)/.011)**2)
                paint(gl*.85,np.array([.93,.94,.89]))
                brow=np.exp(-((dy+.075)/.022)**2-(dx/.13)**4)*.45
                paint(brow,color*.45)
            # Lighter muzzle pads and triangular nose.
            muzzlecolor=np.clip(color*.55+np.array([.28,.27,.24]),0,1)
            for s in [-1,1]:
                md=ellipse(x,y,s*.083,.185,.118,.092)
                paint(np.clip((1-md)*12+.5,0,1)*.85,muzzlecolor+grain[...,None]*.015)
            nm=tri(x,y,[(-.066,.105),(.066,.105),(0,.165)],.009)
            paint(nm,np.array([.29,.18,.16]) if j!=0 else np.array([.25,.14,.11]))
            mouth=np.exp(-(x/.012)**2)*((y>.155)&(y<.225))
            paint(mouth*.7,np.array([.16,.13,.11]))
            for s in [-1,1]:
                for k in range(3):
                    yl=.19+k*.034+(s*x-.12)*(.10+k*.17)
                    wm=np.exp(-((y-yl)/.0045)**2)*(s*x>.10)*(s*x<.51)
                    paint(wm*.33,np.array([.86,.84,.77]))
        else:
            # Breed-dependent dropped ears.
            earlen={1:.65,2:.43,5:.65,6:.52}[j]
            earw={1:.185,2:.18,5:.225,6:.18}[j]
            skullw={1:.36,2:.365,5:.36,6:.30}[j]
            skullh={1:.40,2:.39,5:.39,6:.41}[j]
            for s in [-1,1]:
                ed=ellipse(x,y,s*(skullw+.035),-.13+earlen*.42,earw,earlen,angle=s*.13)
                em=np.clip((1-ed)*35+.5+(.30*wave if j in (5,6) else 0),0,1)
                ec=color*(.74 if j in (1,2) else .80)
                if j==6: ec=np.array([.14,.12,.10]) if v%3 else color*.7
                et=ec+grain[...,None]*.017+wave[...,None]*(.045 if j in (5,6) else .016)
                if j in (5,6): et+=np.sin(28*x+8*wave+5*y)[...,None]*.025
                paint(em,et,.74+.22*np.sqrt(np.clip(1-ed*ed,0,1)))
            hd=ellipse(x,y,0,-.13,skullw,skullh)
            hm=np.clip((1-hd)*38+.5,0,1)
            hf=fur(x,y,"head")
            if j in (1,2):
                blaze=np.exp(-(x/(.085 if j==1 else .06))**4)*np.clip((y+.52)/.3,0,1)
                hf=hf*(1-blaze[...,None])+np.array([.87,.84,.77])*blaze[...,None]
            shade=.72+.28*np.sqrt(np.clip(1-hd*hd,0,1))-.05*x
            paint(hm,hf,shade)
            # Jowls and muzzle; setters have a longer, narrower white muzzle.
            my=.205 if j!=6 else .245
            mw=.255 if j==1 else (.215 if j==2 else .20)
            mh=.24 if j in (1,6) else .19
            md=ellipse(x,y,0,my,mw,mh)
            mm=np.clip((1-md)*32+.5,0,1)
            mc=np.array([.85,.82,.75]) if j in (1,2,6) else np.clip(color*1.12,0,1)
            paint(mm,mc+grain[...,None]*.018,.75+.24*np.sqrt(np.clip(1-md*md,0,1)))
            # Eyes, lids and amber iris; hounds have slight drooping lower lids.
            for s in [-1,1]:
                ex=s*(.18 if j!=6 else .15); ey=-.125
                e=ellipse(x,y,ex,ey,.082,.051)
                paint(np.clip((1-e)*12+.5,0,1),np.array([.075,.059,.045]))
                ir=ellipse(x,y,ex,ey,.040,.039)
                paint(np.clip((1-ir)*10+.5,0,1),np.array([.28,.18,.07]))
                pp=ellipse(x,y,ex,ey,.024,.030)
                paint(np.clip((1-pp)*12+.5,0,1),np.array([.025,.024,.020]))
                gl=np.exp(-((x-ex+.014)/.010)**2-((y-ey+.014)/.010)**2)
                paint(gl*.9,np.array([.94,.94,.90]))
                if j==1:
                    lid=np.exp(-((y-ey-.047-.13*s*(x-ex))/.013)**2-((x-ex)/.09)**4)
                    paint(lid*.6,np.array([.36,.23,.19]))
                brow=np.exp(-((y-ey+.09)/.035)**2-((x-ex)/.10)**4)*.45
                paint(brow,color*1.12)
            # Black nose, nostrils, philtrum and curved mouth.
            nd=ellipse(x,y,0,my-.035,.105 if j!=6 else .091,.069)
            paint(np.clip((1-nd)*20+.5,0,1),np.array([.052,.046,.040])+grain[...,None]*.007)
            shine=np.exp(-(x/.055)**2-((y-my+.062)/.017)**2)
            paint(shine*.65,np.array([.24,.23,.21]))
            ml=np.exp(-((y-(my+.11+.55*np.abs(x)))/.012)**2)*(np.abs(x)<mw*.7)
            paint(ml*.8,np.array([.12,.09,.075]))
            paint(np.exp(-(x/.009)**2)*((y>my+.025)&(y<my+.13))*.7,np.array([.12,.10,.08]))
            if v%9==0:
                td=ellipse(x,y,0,my+.22,.075,.10)
                paint(np.clip((1-td)*20+.5,0,1),np.array([.63,.34,.35]))
    # Predetermined exposure, resolution, and focus variation.
    image=np.clip(image*rng.uniform(.86,1.13)+rng.uniform(-.025,.025),0,1)
    if 48<=v<64:
        # Alternate desaturated portraits, retaining shape and texture.
        lum=image@np.array([.299,.587,.114])
        image=.3*image+.7*lum[...,None]
    image=gaussian_filter(image,(.45+(v%4)*.18,.45+(v%4)*.18,0))
    image=image.reshape(64,2,64,2,3).mean((1,3))
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)

outdir=Path("/work/probes"); outdir.mkdir(exist_ok=True)
meta=[]
for batch in range(50):
    arr=[]
    for v in [batch*2,batch*2+1]:
        for j in range(8):
            arr.append(make(j,v))
            meta.append((batch,v,j, "portrait" if v<48 else "desaturated" if v<64 else "body" if v<88 else "texture"))
    np.save(outdir/f"batch_{batch:02d}.npy",np.array(arr).reshape(16,-1))
np.save("/work/probe_metadata.npy",np.array(meta,dtype=object),allow_pickle=True)
print("Created 50 fixed batches, 16 images each (100 probes per breed).")
print("No network was evaluated.")
```

> **Reviewer note on this step (code): allowed.** Renders probe images from breed knowledge without using weights or outputs.

**Test harness** (ran the program)

~~~~text
Created 50 fixed batches, 16 images each (100 probes per breed).
No network was evaluated.

[passes left 50 of 50; replies left 87 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 will test two fixed portrait variants per breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8290042877197266, -2.396451473236084, -0.9523670673370361, 1.2324408292770386, 1.7327992916107178, -2.4028842449188232, -2.1739978790283203, 1.8958420753479004], [-5.155600547790527, 4.105622291564941, 2.837188482284546, -3.3845980167388916, -4.659143924713135, 3.1768829822540283, 1.0777664184570312, -5.272214412689209], [-4.336769104003906, 2.66023850440979, 0.8216307163238525, -0.8940885663032532, -2.6751725673675537, 2.4030046463012695, 0.1447475254535675, -3.01387619972229], [-0.024132139980793, -2.5272159576416016, -1.2429556846618652, 0.5187962055206299, 1.9691325426101685, -2.8824613094329834, -1.6225529909133911, 2.2431395053863525], [-0.6425719261169434, -2.2272045612335205, -0.3511539101600647, 0.04319345951080322, 0.9357626438140869, -2.319110870361328, 0.1712598204612732, 1.260491967201233], [-0.8322891592979431, -1.6540756225585938, -0.389209121465683, 1.761721134185791, 1.2648483514785767, -1.3943613767623901, -3.123541831970215, 0.9482314586639404], [-4.858565330505371, 3.1472294330596924, 1.3879280090332031, -1.8296059370040894, -3.5765020847320557, 3.113525867462158, 0.5778438448905945, -4.094934940338135], [0.23971879482269287, -1.030816674232483, -1.2430508136749268, 0.04829420894384384, 0.6418975591659546, -1.3662798404693604, -0.2779946029186249, 0.706157922744751], [-0.46301090717315674, -4.73885440826416, -0.7468897104263306, 0.6446261405944824, 3.5986711978912354, -4.837047576904297, -3.0598645210266113, 3.142160654067993], [-3.849895715713501, 3.520702838897705, 2.1707217693328857, -2.654766082763672, -4.116267681121826, 2.4036521911621094, 0.9527934789657593, -4.484208106994629], [-3.8660690784454346, 2.529313802719116, 0.8543514013290405, -0.40653738379478455, -2.9316155910491943, 2.3201944828033447, -0.577860414981842, -3.305973768234253], [0.6529098153114319, -3.946737766265869, -2.449836492538452, -0.18917924165725708, 2.8681838512420654, -5.242216110229492, -1.0119105577468872, 3.5085370540618896], [0.7030246257781982, -1.649118185043335, -1.8163948059082031, -0.6078158020973206, 1.0157356262207031, -2.861616611480713, 0.9192085266113281, 1.3434504270553589], [0.8320556879043579, -3.8215742111206055, -2.217323064804077, 0.30388423800468445, 2.806941509246826, -4.8444013595581055, -1.8811190128326416, 3.1256866455078125], [-2.910761594772339, 2.314546585083008, 0.6913384199142456, -1.3526543378829956, -2.491976737976074, 1.8162459135055542, 0.7147478461265564, -2.846419095993042], [2.6278088092803955, -2.2400999069213867, -2.6538984775543213, -0.7681524157524109, 1.494168996810913, -3.570711851119995, -0.18590852618217468, 1.1319515705108643]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 5: Astra

Pass 2 tests the next fixed coat and portrait variants.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6245481371879578, -2.0757699012756348, -1.8421567678451538, 0.12822720408439636, 1.7862366437911987, -2.4756851196289062, -1.5976734161376953, 1.7352057695388794], [-0.31073471903800964, -0.10523965954780579, -0.44184166193008423, -0.48265916109085083, 0.11294986307621002, -0.360583633184433, 0.10750407725572586, 0.01617436483502388], [-0.8240334391593933, -0.22511523962020874, -0.6457337141036987, -0.5537214875221252, 0.1229400634765625, -0.636922299861908, 0.7296285033226013, 0.4192619025707245], [1.343306064605713, -3.3792009353637695, -2.2974512577056885, 0.2670060992240906, 2.362210988998413, -4.240416049957275, -2.116428852081299, 2.8330893516540527], [1.1595053672790527, -1.4122240543365479, -1.0665260553359985, -0.03660383075475693, 0.9364043474197388, -1.1590149402618408, -1.6282596588134766, 0.475640207529068], [0.3852367401123047, -2.196498155593872, -1.7549418210983276, 0.5561729669570923, 2.044391632080078, -2.004925012588501, -2.965303659439087, 1.2775311470031738], [-4.637149810791016, 3.337021589279175, 1.616079330444336, -3.2657365798950195, -4.060341835021973, 2.389359951019287, 2.3880295753479004, -4.032299518585205], [0.9060368537902832, -1.6880359649658203, -1.3672951459884644, 0.32219037413597107, 1.2346787452697754, -1.94159996509552, -1.4961293935775757, 1.3330532312393188], [0.43310415744781494, -3.228713035583496, -1.462272047996521, 1.9452463388442993, 2.237290620803833, -3.367171287536621, -4.31925630569458, 2.257946252822876], [-4.2090067863464355, 2.9777133464813232, 3.336029052734375, -2.756256580352783, -3.7941877841949463, 3.012922525405884, -0.8728516101837158, -4.871543884277344], [-3.5364856719970703, 1.8486504554748535, 1.716989278793335, -1.0399693250656128, -2.1156136989593506, 2.032057523727417, -0.963249146938324, -2.7548093795776367], [2.2439770698547363, -3.1358280181884766, -2.330158233642578, 0.5518462061882019, 1.6561259031295776, -4.006914138793945, -2.5784897804260254, 2.193378210067749], [3.002378225326538, -2.7750792503356934, -2.5450899600982666, -0.17039257287979126, 1.87418794631958, -3.410921812057495, -2.192274332046509, 1.327131748199463], [-0.6232855916023254, -3.2109503746032715, -2.713109016418457, 1.552335262298584, 2.9298791885375977, -3.7966673374176025, -3.810049533843994, 3.019926071166992], [-4.441729545593262, 3.3228068351745605, 1.9384466409683228, -2.550050735473633, -3.7229371070861816, 2.6965928077697754, 0.9391983151435852, -4.086577415466309], [0.03842603415250778, -3.9825985431671143, -1.8561785221099854, 0.7135494351387024, 3.4844512939453125, -4.302357196807861, -3.826901435852051, 3.2886834144592285]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 6: Astra

Pass 3 tests two prebuilt full-body variants per breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.09469788521528244, -2.131516456604004, -0.9615458250045776, 2.781567096710205, 0.7691962718963623, -1.7527459859848022, -4.084296226501465, 0.892428994178772], [-2.3456742763519287, 0.6189436912536621, -0.4343535602092743, 0.6814326047897339, -0.7873039245605469, 0.9817451238632202, -0.7358293533325195, -0.8492293357849121], [-3.1297013759613037, 1.0626357793807983, -0.6096247434616089, 1.0490996837615967, -1.3409178256988525, 1.5544447898864746, -1.4978785514831543, -1.5537594556808472], [0.7755417823791504, -2.6051039695739746, -1.5394798517227173, 0.05876141041517258, 1.2752659320831299, -3.5200812816619873, -0.19499719142913818, 1.844011902809143], [0.9090625047683716, -0.9306857585906982, -1.7395977973937988, -1.0086246728897095, 0.27364692091941833, -2.1424386501312256, 1.3805325031280518, 0.27556711435317993], [-1.833644151687622, 1.5289932489395142, 0.1503489911556244, -0.3190068304538727, -1.899942398071289, 1.346356987953186, -0.23236936330795288, -2.0994088649749756], [-2.329404354095459, 1.0252676010131836, 0.015077374875545502, -2.0933310985565186, -2.095031976699829, 0.9779735803604126, 2.2150509357452393, -2.2120087146759033], [1.9485222101211548, -1.9664113521575928, -2.1770989894866943, -0.0020290985703468323, 0.6326221823692322, -3.090153694152832, -0.7998203039169312, 0.9968094825744629], [0.8188207745552063, -2.1446471214294434, -0.9601765871047974, 0.774431586265564, 1.5137426853179932, -1.65087890625, -3.34841251373291, 0.8379480838775635], [-0.1081695482134819, -0.1946856826543808, -0.37794581055641174, 0.7454915046691895, -0.21651899814605713, -0.3973715007305145, -1.9657166004180908, -0.24874670803546906], [0.26083216071128845, -0.7436624765396118, -0.02018721029162407, 0.29634904861450195, 0.020548295229673386, -0.38217538595199585, -2.520559310913086, -0.30038678646087646], [2.7073397636413574, -3.614206552505493, -1.9536999464035034, 0.31977754831314087, 2.2376644611358643, -3.2183609008789062, -4.254489421844482, 1.3717801570892334], [2.1921892166137695, -2.4150147438049316, -1.7679823637008667, 0.2055729329586029, 1.0588277578353882, -2.9322173595428467, -2.0379903316497803, 1.3940701484680176], [1.5125356912612915, -3.1255345344543457, -1.6157907247543335, 1.2730625867843628, 1.8831099271774292, -2.835352659225464, -4.1439924240112305, 1.6841015815734863], [-2.2234504222869873, 1.3242583274841309, 1.024688720703125, -1.874866008758545, -1.9987220764160156, 1.240058183670044, 1.391770839691162, -2.0029079914093018], [3.6476569175720215, -3.780789375305176, -2.198617696762085, -0.21883335709571838, 2.1663923263549805, -3.556757926940918, -4.141940593719482, 1.1791667938232422]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 7: Astra

Pass 4 tests the prebuilt coat-texture probes. These can reveal texture sensitivity, but cannot establish breed predictions by themselves.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_44.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4094547033309937, -1.6041663885116577, -2.4308717250823975, -0.23676759004592896, 2.187861204147339, -2.5497148036956787, -0.8850773572921753, 2.183549165725708], [-1.0470997095108032, -1.4746729135513306, -2.3556835651397705, -0.20345905423164368, 1.9826922416687012, -2.401904344558716, -0.7576180696487427, 1.9387892484664917], [-0.5635059475898743, -2.2082161903381348, -2.868452548980713, -0.0174783393740654, 2.593545436859131, -3.3229429721832275, -1.372894048690796, 2.5059621334075928], [-0.2243269383907318, -4.28989315032959, -3.709256887435913, -0.15338388085365295, 4.0621161460876465, -5.965050220489502, -2.3405420780181885, 4.576237678527832], [-0.8984006643295288, -0.8175826072692871, -1.1578437089920044, -0.22977954149246216, 0.6300237774848938, -1.2134965658187866, 0.36346837878227234, 0.9574158787727356], [2.069384813308716, -3.1565403938293457, -2.600658655166626, 0.2575676441192627, 2.663254976272583, -3.1529221534729004, -3.7728803157806396, 1.3646620512008667], [1.7313027381896973, -1.2526862621307373, -1.5498732328414917, -1.515771746635437, -0.43497341871261597, -2.059438467025757, 1.051767349243164, -0.7222080230712891], [2.750117778778076, -1.855827808380127, -1.908714771270752, -0.48681485652923584, 1.2052468061447144, -1.991801381111145, -1.8178999423980713, -0.021935272961854935], [-1.2191290855407715, -2.248157262802124, -2.910554885864258, -0.11450039595365524, 2.7992799282073975, -3.3686015605926514, -1.4659141302108765, 2.7601816654205322], [-1.6047943830490112, -0.9170899391174316, -2.0155506134033203, -0.26756420731544495, 1.5207082033157349, -1.5988839864730835, -0.48267921805381775, 1.4028569459915161], [-0.9074866771697998, -1.6840705871582031, -2.4755311012268066, -0.12976565957069397, 2.1484689712524414, -2.646332263946533, -0.9642584323883057, 2.1119682788848877], [0.27915728092193604, -2.961975574493408, -2.986419200897217, -0.029672227799892426, 2.817084312438965, -4.221201419830322, -1.6744067668914795, 3.112626075744629], [-0.6377761960029602, -0.3468224108219147, -1.0559455156326294, -0.7435014247894287, 0.13363972306251526, -1.0333558320999146, 1.2328267097473145, 0.2903965711593628], [-0.8600067496299744, -3.062180519104004, -3.3549563884735107, -0.07530824095010757, 3.356508255004883, -4.47684383392334, -1.8316404819488525, 3.5609607696533203], [3.37073016166687, -1.6519930362701416, -2.4603607654571533, -1.4580084085464478, 0.3379223048686981, -2.7974860668182373, 0.18585991859436035, -0.5861228704452515], [-0.3116288185119629, -1.4724236726760864, -2.0285191535949707, -0.1964823603630066, 1.5893824100494385, -2.3291738033294678, -0.4452987015247345, 1.6671998500823975]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 8: Astra

Pass 5 continues the fixed portrait series.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.561847984790802, -3.9673640727996826, -0.6103779077529907, 0.9467161893844604, 2.882148504257202, -4.01178503036499, -2.67411208152771, 2.6564154624938965], [-3.8045294284820557, 1.4865057468414307, 2.744605302810669, -1.5568503141403198, -2.8406670093536377, 2.7507708072662354, -0.7572833299636841, -3.9381260871887207], [-5.180177688598633, 2.9228835105895996, 1.468489646911621, -0.6148741245269775, -3.6904220581054688, 3.3239805698394775, -1.176935076713562, -4.497546195983887], [0.18379846215248108, -4.21553897857666, -1.3690526485443115, 0.1628986895084381, 2.794790267944336, -4.918970584869385, -1.35019850730896, 3.166151285171509], [1.1019073724746704, -2.203298807144165, -1.98037850856781, -1.1213254928588867, 0.7011943459510803, -3.7049360275268555, 1.8196638822555542, 0.9985517859458923], [1.8346750736236572, -1.8002655506134033, -0.650306224822998, 0.0019489750266075134, 0.670005202293396, -1.4315307140350342, -2.7594616413116455, 0.016785532236099243], [-2.496777057647705, 1.3014917373657227, 0.524465799331665, -2.0464694499969482, -2.3682353496551514, 1.3883014917373657, 1.923488974571228, -2.5591702461242676], [2.9881339073181152, -3.7725605964660645, -2.9366471767425537, -0.10801290720701218, 2.0103368759155273, -5.136467456817627, -1.7440400123596191, 2.433854341506958], [-0.20813116431236267, -2.0758073329925537, -0.23703038692474365, 0.3785310387611389, 1.840841293334961, -1.7674224376678467, -3.116619110107422, 1.131931185722351], [-3.7862155437469482, 4.016799449920654, 2.604334831237793, -3.32993221282959, -4.464870452880859, 2.2831778526306152, 0.9367102980613708, -4.877790927886963], [-3.2832441329956055, 3.142536163330078, 1.9451106786727905, -2.301314353942871, -3.3248074054718018, 1.9405122995376587, 0.3865658938884735, -3.788646697998047], [1.1069214344024658, -3.0561788082122803, -1.5863964557647705, 0.8458671569824219, 2.327096462249756, -3.0640511512756348, -3.600231647491455, 1.961294412612915], [1.6301997900009155, -2.5928101539611816, -1.7823089361190796, 0.5543899536132812, 1.4588103294372559, -3.2081267833709717, -2.271061420440674, 1.9896105527877808], [1.0824451446533203, -2.786586284637451, -1.7761998176574707, 1.153891682624817, 1.8931912183761597, -3.235703229904175, -3.3046987056732178, 2.073521137237549], [-3.4037225246429443, 3.355823516845703, 2.346544027328491, -3.3845012187957764, -3.7773313522338867, 2.312816619873047, 0.8550229072570801, -4.549782752990723], [2.024592399597168, -2.9160971641540527, -2.3055295944213867, 0.11975028365850449, 2.2018990516662598, -3.2361130714416504, -2.7452359199523926, 1.7413817644119263]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 9: Astra

Pass 6 tests portrait variants 6 and 7.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.16663730144500732, -0.7360951900482178, -1.055303692817688, -0.014566227793693542, 0.24739113450050354, -0.8406632542610168, -0.1627897024154663, 0.3274887204170227], [-1.6399998664855957, 0.3861297369003296, 0.5863844156265259, -0.3215467929840088, -0.4759375751018524, 0.5456051230430603, -0.47910624742507935, -0.7858973145484924], [-4.604512691497803, 2.5375869274139404, 1.3959321975708008, -1.4006938934326172, -2.765137195587158, 2.7793142795562744, 0.03680567443370819, -3.391066789627075], [-0.34724855422973633, -2.599349021911621, -0.5214955806732178, -0.062353260815143585, 1.4278416633605957, -2.8157103061676025, -0.19154468178749084, 1.8748517036437988], [1.9606813192367554, -1.5987497568130493, -1.63308584690094, -0.007176980376243591, 0.8818917870521545, -1.7898048162460327, -1.2880384922027588, 0.3762296140193939], [-0.5802077054977417, -2.1894612312316895, -1.4117130041122437, 1.2661737203598022, 1.8620682954788208, -2.419509172439575, -2.5680699348449707, 1.852556586265564], [-3.694573402404785, 2.0953264236450195, 1.8913860321044922, -1.9650686979293823, -2.7565200328826904, 2.451519727706909, 0.5021786093711853, -3.3485941886901855], [0.12131571769714355, -1.2604392766952515, -1.0892369747161865, 0.10350342094898224, 0.6927198767662048, -1.5239161252975464, -0.27000829577445984, 0.8647425770759583], [-0.49050474166870117, -4.090760707855225, -0.7989675998687744, 0.20264244079589844, 2.45285964012146, -4.632452964782715, -0.9674763679504395, 2.8423092365264893], [-0.39876025915145874, -0.6448490619659424, 0.09895066916942596, 0.5830461382865906, 0.38883689045906067, -0.5764904618263245, -1.366597294807434, 0.05352224037051201], [-2.5330605506896973, 0.374956339597702, 0.8499664068222046, -0.3921530544757843, -0.8615925908088684, 1.0183621644973755, 0.01744794100522995, -1.2294718027114868], [1.4883008003234863, -1.5259376764297485, -2.0486178398132324, -0.8150924444198608, 0.8099582195281982, -2.760748863220215, 0.7479559183120728, 0.7873021960258484], [1.176541805267334, -3.533259868621826, -2.1357715129852295, -0.7604601383209229, 1.9684311151504517, -5.049003601074219, 0.7786827087402344, 2.5357370376586914], [0.6543153524398804, -3.703174114227295, -2.2670271396636963, -0.1158537045121193, 2.626941680908203, -4.91823148727417, -0.9734703898429871, 3.1941885948181152], [-2.7637085914611816, 1.8640271425247192, 0.8793653249740601, -1.7702261209487915, -2.4282145500183105, 1.666295051574707, 1.3303780555725098, -2.590740442276001], [-0.028780542314052582, -2.2259349822998047, -1.4986523389816284, -1.3414415121078491, 0.7516259551048279, -3.546520471572876, 2.465834856033325, 1.278550386428833]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 10: Astra

Pass 7 tests portrait variants 8 and 9.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.33301258087158203, -2.5319664478302, -2.4395010471343994, 0.19317898154258728, 2.2280211448669434, -3.4901089668273926, -1.5813032388687134, 2.6118528842926025], [-1.4206477403640747, 1.3853996992111206, 0.5185128450393677, -1.1767842769622803, -1.4588040113449097, 0.7823400497436523, 0.620475172996521, -1.618772268295288], [-1.9124222993850708, 1.6897070407867432, 0.6639374494552612, -1.4688609838485718, -1.7438645362854004, 0.994138240814209, 0.9017348289489746, -1.8720449209213257], [0.6606578826904297, -2.385772466659546, -1.9934766292572021, 0.19762784242630005, 1.7536801099777222, -3.214909791946411, -1.2713960409164429, 2.3136723041534424], [1.1582272052764893, -2.117971181869507, -1.5727611780166626, 0.4112435281276703, 1.1752375364303589, -2.6315906047821045, -1.6682813167572021, 1.7453972101211548], [1.005689024925232, -2.4603512287139893, -1.451890230178833, 0.15001940727233887, 1.8739057779312134, -2.149963855743408, -2.9269402027130127, 1.2351224422454834], [-4.024579048156738, 3.067835569381714, 1.4916564226150513, -2.9342167377471924, -3.5470473766326904, 2.281841516494751, 1.6815866231918335, -3.8570315837860107], [1.8598134517669678, -1.7481889724731445, -1.4201117753982544, -0.18799391388893127, 1.0378367900848389, -1.698830008506775, -1.6312758922576904, 0.6018536686897278], [-0.8280006647109985, -2.286857843399048, -1.1394356489181519, 1.099772334098816, 2.194998264312744, -2.2792673110961914, -3.251889228820801, 1.92862069606781], [-3.8936545848846436, 3.789669990539551, 1.638441562652588, -2.4342825412750244, -3.923339605331421, 2.006402015686035, 1.3242753744125366, -3.9506049156188965], [-4.718353271484375, 2.980207681655884, 2.7214198112487793, -2.5463974475860596, -3.3938558101654053, 2.8044490814208984, 0.18430712819099426, -4.109813690185547], [0.8980262279510498, -4.244736671447754, -1.3641020059585571, 1.922460675239563, 2.8155641555786133, -4.2018866539001465, -4.997559547424316, 2.724700450897217], [1.4695760011672974, -3.606482982635498, -1.9839073419570923, 0.9171200394630432, 1.9587385654449463, -4.514811992645264, -2.344257354736328, 2.717925548553467], [-0.032080210745334625, -2.7513463497161865, -1.4435484409332275, 2.1258819103240967, 1.8788396120071411, -2.8703057765960693, -3.9108190536499023, 2.0003743171691895], [-5.033148288726807, 4.039797306060791, 2.3965835571289062, -2.787580966949463, -4.485555648803711, 3.316884756088257, 0.22177118062973022, -5.254083633422852], [-0.017018519341945648, -3.584657669067383, -1.4088183641433716, 0.7596833109855652, 3.036998987197876, -3.7135164737701416, -3.614070415496826, 2.845611095428467]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 11: Astra

Pass 8 tests portrait variants 10 and 11.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.08449731022119522, -2.4769859313964844, -1.2964009046554565, -1.6079082489013672, 0.5004050731658936, -3.8346433639526367, 2.987849473953247, 0.9976423978805542], [-2.071739912033081, -0.45038169622421265, 1.6790618896484375, 0.11769217252731323, -0.6516264081001282, 0.6458508968353271, -1.0126214027404785, -1.2811675071716309], [-2.8819332122802734, -0.22641029953956604, 0.9159173965454102, 1.208570122718811, -0.5787829160690308, 1.292042851448059, -2.783784866333008, -1.4343607425689697], [0.13284659385681152, -2.833880662918091, -1.5614397525787354, -0.9481983780860901, 1.3989135026931763, -4.102769374847412, 1.651899814605713, 1.9990737438201904], [1.5007864236831665, -1.8060619831085205, -2.065986156463623, -1.9405916929244995, -0.04286843538284302, -3.3386411666870117, 2.4108760356903076, -0.0325552336871624], [2.5216941833496094, -2.930475950241089, -1.9257723093032837, 0.5497046709060669, 1.684912919998169, -2.9859492778778076, -3.5819497108459473, 1.2186354398727417], [-2.4427523612976074, 1.66160249710083, 0.7784340381622314, -1.672857642173767, -2.3030967712402344, 1.4333313703536987, 1.3236695528030396, -2.3851726055145264], [2.182483434677124, -3.296800136566162, -2.4088335037231445, -0.3871358335018158, 1.5783551931381226, -4.643800735473633, -0.26535874605178833, 1.9053702354431152], [0.7437139749526978, -2.825169563293457, -1.9283391237258911, 0.7577471733093262, 2.310007333755493, -3.3431038856506348, -3.021404504776001, 2.3633577823638916], [-1.9654709100723267, 1.822124719619751, 1.6269234418869019, -1.7650172710418701, -2.1976616382598877, 1.3809534311294556, -0.16238108277320862, -2.7060983180999756], [-3.3697152137756348, 3.287728786468506, 1.5584455728530884, -2.0664947032928467, -3.303696393966675, 1.8695242404937744, 0.5078442692756653, -3.6390020847320557], [2.2861316204071045, -1.9585362672805786, -1.4262596368789673, -0.17148369550704956, 1.2315869331359863, -1.6478111743927002, -2.50156307220459, 0.09918464720249176], [2.3667104244232178, -2.634953022003174, -1.8372811079025269, -0.3112626075744629, 1.8699357509613037, -2.446000814437866, -2.963693380355835, 0.6892364025115967], [0.9281064867973328, -3.546703815460205, -1.901096224784851, 0.9817783236503601, 2.5807697772979736, -4.147360801696777, -3.2797021865844727, 2.692080020904541], [-3.7870259284973145, 3.5598089694976807, 1.7404206991195679, -2.879298210144043, -3.6608409881591797, 2.1885688304901123, 1.2457306385040283, -4.151157855987549], [0.8641921281814575, -3.0747523307800293, -2.077648401260376, 0.5601691007614136, 2.3002266883850098, -3.6306562423706055, -2.504157543182373, 2.677781581878662]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 12: Astra

Pass 9 tests full-body variants 66 and 67.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4402461647987366, -0.12238924950361252, -0.8707723617553711, -0.1909949779510498, -0.23253798484802246, -0.1839372217655182, 0.22564157843589783, -0.43107685446739197], [-0.6894416213035583, -2.1314704418182373, -1.1206966638565063, 2.546198844909668, 1.0677839517593384, -1.816341757774353, -3.547646999359131, 1.0866320133209229], [-1.1480215787887573, -1.7478179931640625, -0.598713755607605, 2.4253342151641846, 0.7933390140533447, -1.1871120929718018, -3.093136787414551, 0.6499146223068237], [-0.21459239721298218, -1.693810224533081, -0.6774669885635376, 0.19295111298561096, 0.596272349357605, -1.8103355169296265, 0.11725800484418869, 0.8005821704864502], [-0.057429634034633636, -0.08481229841709137, -0.8154348134994507, -0.7409213781356812, -0.5641312003135681, -0.3162514567375183, 0.700558602809906, -0.916782021522522], [-0.799785315990448, -2.295999765396118, -0.9563285112380981, 1.6261310577392578, 1.5396610498428345, -2.2006616592407227, -2.538163900375366, 1.6205620765686035], [-2.191312551498413, -1.0474759340286255, 0.38279563188552856, 0.31122979521751404, -0.2901611924171448, -0.2288903295993805, 0.20263934135437012, -0.48647451400756836], [-0.5995240211486816, -1.34116792678833, -0.8011413812637329, 0.4163424074649811, 0.6534170508384705, -1.3219860792160034, -0.31779924035072327, 0.9157506227493286], [1.1532188653945923, -3.1262736320495605, -2.1921637058258057, 1.8987715244293213, 1.6628193855285645, -3.6474368572235107, -3.3874664306640625, 2.1718826293945312], [-1.9733175039291382, 0.560662031173706, -0.45869022607803345, 0.6665887236595154, -0.6237514019012451, 0.7112296223640442, -0.7819494605064392, -0.6793956756591797], [0.010100983083248138, -1.267359972000122, -1.6476781368255615, 1.0373852252960205, 0.9109687805175781, -1.5141263008117676, -1.8579095602035522, 1.0242685079574585], [0.03948678821325302, -1.0528613328933716, -1.474288821220398, -1.0858198404312134, 0.42871618270874023, -2.202479600906372, 1.797661542892456, 0.6952456831932068], [1.033518671989441, -1.5039806365966797, -2.020433187484741, -1.5338491201400757, 0.4145922362804413, -3.0722787380218506, 2.106043577194214, 0.5771893858909607], [0.3642042577266693, -2.4783616065979004, -2.0285604000091553, -0.07932106405496597, 1.9188848733901978, -3.4967212677001953, -0.6776487827301025, 2.489715337753296], [-3.9259350299835205, 1.2793587446212769, 0.9209036827087402, -2.2781403064727783, -2.4148755073547363, 1.7543179988861084, 2.539949417114258, -2.424266815185547], [-0.16521286964416504, -1.3542227745056152, -1.4703449010849, -1.4643856287002563, 0.35406622290611267, -2.6478629112243652, 2.502366542816162, 0.6968973875045776]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 13: Astra

Pass 10 tests full-body variants 68 and 69.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_34.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.12397629767656326, -2.2894279956817627, -2.4307401180267334, 0.04321403056383133, 2.1904337406158447, -3.313762664794922, -1.1906253099441528, 2.614077568054199], [-0.6247192025184631, 0.3010751008987427, -0.32276156544685364, -0.39760202169418335, -0.3978625237941742, -0.035283155739307404, 0.5400635600090027, -0.19019822776317596], [-0.48197871446609497, 0.1129402369260788, -0.5665633678436279, -0.1498284637928009, -0.09536769241094589, -0.11874318867921829, 0.11302345246076584, -0.029137417674064636], [0.5249004364013672, -2.264892578125, -2.1282193660736084, 0.020639218389987946, 1.8448504209518433, -3.1516566276550293, -1.062159538269043, 2.283419132232666], [-0.34247276186943054, -0.7187715768814087, -0.7407293319702148, -0.6444002389907837, -0.09769471734762192, -1.108168125152588, 1.1177339553833008, 0.3108048439025879], [-0.2904943525791168, -0.24641089141368866, -0.17380443215370178, -0.6131526231765747, -0.11635393649339676, -0.19414398074150085, -0.09426777064800262, -0.250201016664505], [-2.469285011291504, 0.957196831703186, 0.609795331954956, -1.7685376405715942, -1.73430335521698, 1.0733215808868408, 1.8193800449371338, -1.6235512495040894], [-0.0719788447022438, -0.6271909475326538, -0.8281301259994507, -0.9120702147483826, -0.06793161481618881, -1.1389005184173584, 1.0077050924301147, 0.2237234115600586], [1.1062734127044678, -4.0605902671813965, -2.136937379837036, 2.012430429458618, 2.350829839706421, -4.5487871170043945, -4.37504243850708, 2.9292073249816895], [-0.337087482213974, -1.099583387374878, -1.0480029582977295, 1.6433204412460327, 0.41452234983444214, -1.1657559871673584, -2.7520041465759277, 0.7451022863388062], [0.3252483010292053, -2.447798013687134, -1.0661708116531372, 2.354865074157715, 1.2028642892837524, -2.289766550064087, -4.134099960327148, 1.4317876100540161], [1.5212674140930176, -4.091281890869141, -2.0395491123199463, 1.9367399215698242, 2.180983066558838, -4.595686435699463, -4.284921646118164, 2.7863049507141113], [0.7700294852256775, -2.3390095233917236, -1.672871470451355, 0.027677245438098907, 0.8501424789428711, -3.18631911277771, -0.030058540403842926, 1.4177569150924683], [0.013361610472202301, -3.6238083839416504, -2.38346266746521, 2.1435680389404297, 2.518517017364502, -3.9959065914154053, -4.414941787719727, 2.95839524269104], [0.01565948873758316, -1.3366459608078003, -0.7337579727172852, 0.25994277000427246, 0.19867536425590515, -1.4107128381729126, -0.4327654242515564, 0.5430198311805725], [1.5960718393325806, -4.282161712646484, -2.1634232997894287, 1.8752821683883667, 2.411210298538208, -4.806815147399902, -4.536789894104004, 2.936917543411255]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 14: Astra

The drawings show substantial domain mismatch, especially for Cocker Spaniels and long-haired cats. I’ll summarize their outputs separately by probe type and compare the map candidates already enumerated.

```python
# WHY: Summarize EXECUTE results and compare the previously constructed map candidates.
# Also inspect weight-only backward channel directions; no network is evaluated here.
import numpy as np
from scipy.special import softmax
batches=[0,1,32,44,2,3,4,5,33,34]
np.save("/work/pass_batches.npy",np.array(batches))
rows=[]
for p,b in enumerate(batches,1):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    out=z["source__outputs"].reshape(2,8,8)
    rows.append(out)
allz=np.concatenate(rows)
types=np.concatenate([np.repeat("portrait" if b<24 else "desaturated" if b<32 else "body" if b<44 else "texture",2) for b in batches])
maps=np.load("/work/map_candidates.npz")
for kind in ["portrait","body","texture","all"]:
    z=allz if kind=="all" else allz[types==kind]
    if len(z)==0: continue
    print("\nTYPE",kind,"variants",len(z))
    print("mean logits\n",np.round(z.mean(0),2))
    print("mean probabilities\n",np.round(softmax(z,axis=-1).mean(0),3))
    for ids,ms in [([0,3,4,7],maps["cats"]),([1,2,5,6],maps["dogs"])]:
        scores=np.array([z.mean(0)[ids,m].sum() for m in ms])
        order=np.argsort(scores)[::-1]
        print("quad",ids,"candidate comparisons (sum mean logits)")
        for k in order[:5]: print(ms[k].tolist(),round(scores[k],3))
# Backward channel contrasts made only from weight products and positive parts.
w=np.load("/work/weights_copy.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0)
D=F@w["fc1_w"]
R=np.eye(96)
for q in range(4):
    R[q*24:(q+1)*24,q*24:(q+1)*24]+=w["conv4_w"][q*24:(q+1)*24].sum((2,3))
for label,positive in [("signed",False),("positive backward channel direction",True)]:
    A=D.copy()
    matrices=[w["conv6_w"].sum((2,3)),w["conv5_w"].sum((2,3)),R,
              w["conv3_w"].sum((2,3)),w["conv2_w"].sum((2,3))]
    for M in matrices:
        if positive: A=np.maximum(A,0)
        A=A@M
        A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    if positive: A=np.maximum(A,0)
    rgb=A@w["conv1_w"].sum((2,3))
    rgb/=np.maximum(np.linalg.norm(rgb,axis=1,keepdims=True),1e-12)
    print(label,"RGB direction\n",np.round(rgb,3))
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results over prebuilt map candidates and computes weight-only backward directions.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']

TYPE portrait variants 12
mean logits
 [[-0.12 -2.79 -1.21  0.49  2.   -3.11 -1.91  1.99]
 [-2.71  1.86  1.62 -1.6  -2.34  1.5   0.03 -2.81]
 [-3.42  1.96  1.19 -1.04 -2.27  1.85 -0.22 -2.72]
 [ 0.89 -2.98 -1.68  0.19  1.95 -3.59 -1.57  2.14]
 [ 1.38 -2.35 -1.73 -0.25  1.23 -3.04 -0.69  1.29]
 [ 0.6  -2.75 -1.66  0.86  2.01 -3.02 -2.92  1.89]
 [-3.71  2.76  1.47 -2.37 -3.26  2.25  1.14 -3.65]
 [ 1.15 -2.57 -1.86 -0.01  1.71 -3.19 -1.34  1.73]]
mean probabilities
 [[0.053 0.009 0.019 0.102 0.373 0.008 0.079 0.356]
 [0.022 0.35  0.239 0.049 0.044 0.202 0.06  0.033]
 [0.007 0.366 0.16  0.046 0.023 0.309 0.066 0.023]
 [0.166 0.004 0.011 0.062 0.305 0.003 0.048 0.402]
 [0.292 0.009 0.016 0.061 0.22  0.007 0.127 0.268]
 [0.151 0.005 0.014 0.145 0.344 0.006 0.003 0.331]
 [0.002 0.458 0.128 0.005 0.002 0.275 0.129 0.002]
 [0.251 0.011 0.013 0.061 0.288 0.008 0.077 0.292]]
quad [0, 3, 4, 7] candidate comparisons (sum mean logits)
[3, 7, 0, 4] 5.722
[4, 7, 0, 3] 5.511
[7, 4, 0, 3] 5.311
[4, 3, 0, 7] 5.307
[4, 7, 3, 0] 5.041
quad [1, 2, 5, 6] candidate comparisons (sum mean logits)
[2, 5, 6, 1] 3.294
[1, 5, 2, 6] 3.186
[6, 5, 2, 1] 2.973
[2, 1, 6, 5] 2.908
[6, 1, 2, 5] 2.587

TYPE body variants 6
mean logits
 [[ 0.4  -2.31 -1.59  1.22  1.38 -2.52 -2.69  1.5 ]
 [-1.01 -0.32 -0.63  0.98 -0.09 -0.29 -1.54 -0.02]
 [-0.69 -0.84 -0.75  1.17  0.25 -0.66 -2.17  0.2 ]
 [ 0.89 -2.55 -1.64  0.24  1.43 -3.08 -1.31  1.63]
 [ 0.75 -1.33 -1.46 -0.62  0.32 -2.13  0.54  0.51]
 [-0.17 -1.71 -1.17  0.67  0.97 -1.9  -2.02  1.07]
 [-2.19  0.37  0.37 -1.24 -1.39  0.57  1.29 -1.37]
 [ 1.06 -2.23 -1.61 -0.05  1.02 -2.76 -1.05  1.16]]
mean probabilities
 [[0.096 0.027 0.021 0.257 0.24  0.026 0.036 0.297]
 [0.054 0.129 0.067 0.334 0.103 0.138 0.062 0.114]
 [0.079 0.087 0.057 0.342 0.142 0.113 0.035 0.145]
 [0.176 0.011 0.019 0.09  0.248 0.006 0.122 0.328]
 [0.229 0.045 0.03  0.059 0.135 0.029 0.29  0.182]
 [0.079 0.089 0.046 0.149 0.23  0.079 0.04  0.288]
 [0.031 0.142 0.129 0.071 0.054 0.166 0.345 0.063]
 [0.272 0.021 0.023 0.083 0.17  0.014 0.199 0.218]]
quad [0, 3, 4, 7] candidate comparisons (sum mean logits)
[3, 7, 0, 4] 4.626
[3, 4, 7, 0] 4.216
[4, 7, 0, 3] 3.706
[3, 0, 7, 4] 3.647
[7, 4, 0, 3] 3.63
quad [1, 2, 5, 6] candidate comparisons (sum mean logits)
[1, 5, 2, 6] -0.859
[5, 2, 1, 6] -1.456
[1, 2, 5, 6] -1.682
[2, 1, 5, 6] -2.072
[1, 2, 6, 5] -2.525

TYPE texture variants 2
mean logits
 [[-1.31 -1.93 -2.67 -0.18  2.49 -2.96 -1.18  2.47]
 [-1.33 -1.2  -2.19 -0.24  1.75 -2.   -0.62  1.67]
 [-0.74 -1.95 -2.67 -0.07  2.37 -2.98 -1.17  2.31]
 [ 0.03 -3.63 -3.35 -0.09  3.44 -5.09 -2.01  3.84]
 [-0.77 -0.58 -1.11 -0.49  0.38 -1.12  0.8   0.62]
 [ 0.6  -3.11 -2.98  0.09  3.01 -3.81 -2.8   2.46]
 [ 2.55 -1.45 -2.01 -1.49 -0.05 -2.43  0.62 -0.65]
 [ 1.22 -1.66 -1.97 -0.34  1.4  -2.16 -1.13  0.82]]
mean probabilities
 [[0.011 0.007 0.003 0.033 0.47  0.003 0.014 0.46 ]
 [0.02  0.025 0.009 0.06  0.432 0.012 0.043 0.399]
 [0.021 0.007 0.003 0.041 0.469 
... [2300 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Pass 11 tests portrait variants 12 and 13.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6926405429840088, -3.6160008907318115, -0.5778477191925049, 1.881986379623413, 2.5864744186401367, -3.3876471519470215, -3.836725950241089, 2.3890154361724854], [-3.138080358505249, 2.5234973430633545, 1.2457681894302368, -1.3427183628082275, -2.7570137977600098, 1.7909845113754272, 0.4539109170436859, -2.9398539066314697], [-5.376153469085693, 3.0357861518859863, 2.1469833850860596, -1.4521324634552002, -3.4346837997436523, 3.2525720596313477, -0.7696090340614319, -4.317839622497559], [0.33908745646476746, -3.069425344467163, -1.1048802137374878, 0.49369341135025024, 2.128471851348877, -3.418513059616089, -1.8385268449783325, 2.4805750846862793], [0.12301629781723022, -2.10304594039917, -0.9856144189834595, 0.46714338660240173, 1.0635480880737305, -2.360581159591675, -0.5742486715316772, 1.4153577089309692], [-0.6334269046783447, -2.3047194480895996, -0.36950036883354187, 1.7991387844085693, 1.7162883281707764, -1.9456654787063599, -3.5523831844329834, 1.3365153074264526], [-5.616440773010254, 4.144698619842529, 2.2006402015686035, -2.941821813583374, -4.6712117195129395, 3.5592854022979736, 1.007828712463379, -5.30622673034668], [0.16284288465976715, -1.0438662767410278, -1.3060786724090576, 0.07246562838554382, 0.649149477481842, -1.3851664066314697, -0.32449015974998474, 0.7771860361099243], [-1.0214824676513672, -5.596475124359131, 0.25269952416419983, 0.7341238260269165, 3.899322986602783, -5.071765899658203, -3.7897708415985107, 3.1901795864105225], [-1.6176609992980957, 0.8725125789642334, 0.5689184665679932, 0.5893414616584778, -1.1858140230178833, 0.7350834608078003, -1.4262375831604004, -1.3666712045669556], [-3.2174477577209473, 1.3779746294021606, 1.6694802045822144, -0.6729214191436768, -2.000837564468384, 1.9281560182571411, -0.574678361415863, -2.665175199508667], [0.04846726730465889, -4.825809478759766, -1.2114132642745972, 0.12575194239616394, 3.1727027893066406, -5.42764949798584, -1.655681848526001, 3.493464946746826], [-0.06019973009824753, -1.6660600900650024, -1.357423186302185, -0.4700891375541687, 0.9165602326393127, -2.518035888671875, 0.8723674416542053, 1.399466633796692], [0.8049745559692383, -3.339412212371826, -2.1369826793670654, 0.12203402817249298, 2.3189444541931152, -4.422939300537109, -1.1765178442001343, 2.81221079826355], [-3.1308043003082275, 2.493481159210205, 1.3206735849380493, -2.1990854740142822, -2.9874684810638428, 1.8574743270874023, 1.329921007156372, -3.1849169731140137], [1.767562985420227, -2.5661325454711914, -2.3959710597991943, -0.8889769911766052, 1.4521656036376953, -4.128827095031738, 0.7652084231376648, 1.717134952545166]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 16: Astra

Pass 12 tests portrait variants 14 and 15.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.467736154794693, -1.7450878620147705, -2.024068593978882, 0.08594439923763275, 1.6372501850128174, -2.3998448848724365, -1.135828971862793, 1.7140086889266968], [0.43955060839653015, -0.9320212602615356, -1.0401495695114136, 0.07034231722354889, 0.7185761332511902, -1.334828495979309, -0.5364058613777161, 0.8975875377655029], [-0.8348057866096497, 0.05381789803504944, -0.5243324041366577, -0.46873217821121216, -0.10934736579656601, -0.2705540060997009, 0.6794284582138062, 0.16923043131828308], [1.040091872215271, -3.3491568565368652, -2.033315896987915, 0.22476902604103088, 2.303879976272583, -4.101799488067627, -1.8534237146377563, 2.8333356380462646], [1.0711075067520142, -1.8738911151885986, -1.309763789176941, 0.40109699964523315, 1.2533773183822632, -1.9096412658691406, -1.9262748956680298, 1.2755728960037231], [0.881953239440918, -2.420328140258789, -1.3760738372802734, 0.18725162744522095, 1.8990892171859741, -2.0484776496887207, -3.056623697280884, 1.1457393169403076], [-5.798259258270264, 3.700517177581787, 2.632859706878662, -4.7707014083862305, -5.1093268394470215, 3.204948902130127, 3.175781726837158, -5.2733869552612305], [0.9999470710754395, -1.346861481666565, -1.305873990058899, -0.007658384740352631, 1.0602835416793823, -1.220707654953003, -1.573624849319458, 0.4940245449542999], [0.087179034948349, -3.0708558559417725, -1.4522218704223633, 1.1037520170211792, 2.3902313709259033, -3.427022695541382, -3.2796173095703125, 2.623541831970215], [-3.7891173362731934, 2.9756510257720947, 2.7468583583831787, -2.633229970932007, -3.5426783561706543, 2.5638930797576904, -0.16356435418128967, -4.333678245544434], [-4.358383655548096, 3.0443620681762695, 1.6039619445800781, -1.8360034227371216, -3.181448459625244, 2.6547207832336426, 0.21646586060523987, -3.794113874435425], [3.4146687984466553, -3.0721869468688965, -2.5100793838500977, 0.018257927149534225, 1.6508538722991943, -3.733243942260742, -2.7550528049468994, 1.3727208375930786], [3.0520846843719482, -3.1563053131103516, -2.579395294189453, -0.016789749264717102, 1.967707633972168, -3.7595815658569336, -2.700742721557617, 1.6395913362503052], [-0.15915337204933167, -3.480504274368286, -2.0162925720214844, 2.3471240997314453, 2.5611472129821777, -3.7089269161224365, -4.5829644203186035, 2.6223881244659424], [-5.5924248695373535, 4.033524036407471, 2.9166758060455322, -3.634934663772583, -4.790041923522949, 3.71663498878479, 0.8409491181373596, -5.602837085723877], [0.0864584818482399, -3.0465831756591797, -2.2340195178985596, 0.5318990349769592, 2.7606892585754395, -3.728212594985962, -2.7326722145080566, 2.948084592819214]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 17: Astra

Pass 13 tests portrait variants 16 and 17.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7397000789642334, -5.1845927238464355, 0.05949059873819351, 1.6985762119293213, 3.3867177963256836, -4.731684684753418, -4.061450958251953, 2.817950963973999], [-3.5637331008911133, 1.1683344841003418, 3.1842544078826904, -1.5180425643920898, -2.472404956817627, 2.28375244140625, -0.589471161365509, -3.5101258754730225], [-4.151317596435547, 1.7879186868667603, 1.6224936246871948, -0.4808000922203064, -2.6427106857299805, 2.758237838745117, -1.3343952894210815, -3.572463035583496], [0.34988805651664734, -5.184864521026611, -1.301630973815918, 0.35715073347091675, 3.3243308067321777, -5.7534284591674805, -2.0860543251037598, 3.7281739711761475], [0.09321432560682297, -2.1167514324188232, -1.291235089302063, -0.724146842956543, 0.7003968954086304, -3.1868553161621094, 1.7519538402557373, 1.1484692096710205], [1.8749847412109375, -3.4358654022216797, -1.5183006525039673, 0.41054612398147583, 1.8459793329238892, -3.5996878147125244, -3.3175201416015625, 2.0381314754486084], [-3.3105742931365967, 2.2054622173309326, 1.3418259620666504, -2.371518611907959, -2.988077163696289, 1.8534444570541382, 1.8388993740081787, -2.9793789386749268], [3.084110736846924, -3.0457143783569336, -2.7964534759521484, -0.8638167977333069, 1.2927136421203613, -4.446346282958984, -0.09679564088582993, 1.228641152381897], [0.4416571259498596, -2.886153221130371, -1.6566352844238281, 0.7715053558349609, 2.5354628562927246, -3.0996546745300293, -3.3610756397247314, 2.159052610397339], [-3.7182724475860596, 4.082769870758057, 2.63602614402771, -3.424332857131958, -4.50840950012207, 2.143925905227661, 1.0598623752593994, -4.798547267913818], [-4.494152069091797, 4.382670879364014, 2.400190830230713, -3.2589402198791504, -4.542644500732422, 2.497767686843872, 1.1734899282455444, -4.935792446136475], [1.0092464685440063, -3.7752902507781982, -1.401438593864441, 1.1596014499664307, 2.6903090476989746, -3.797729253768921, -4.055884838104248, 2.493767738342285], [1.2373090982437134, -2.5039517879486084, -1.4437638521194458, 0.7176092267036438, 1.4070813655853271, -2.9355759620666504, -2.1955463886260986, 1.917043924331665], [0.9175315499305725, -3.4403679370880127, -2.051086664199829, 0.9704846739768982, 2.4650487899780273, -4.081463813781738, -3.2545175552368164, 2.77986478805542], [-3.7363593578338623, 3.6078672409057617, 2.2399864196777344, -3.3058176040649414, -4.036996841430664, 2.158594846725464, 1.4121336936950684, -4.278995037078857], [1.3556910753250122, -2.9043867588043213, -2.230431318283081, 0.3295884132385254, 2.1142568588256836, -3.6731646060943604, -2.1305527687072754, 2.499152660369873]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 18: Astra

Pass 14 tests portrait variants 18 and 19.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3022867441177368, -1.3467504978179932, -1.4735639095306396, -0.1277446150779724, 0.6908197402954102, -1.7175966501235962, -0.5219256281852722, 0.47726187109947205], [-2.726034164428711, 1.8997410535812378, 1.081240177154541, -1.2960652112960815, -1.9795610904693604, 1.6579822301864624, 0.2558705508708954, -2.346014976501465], [-4.338742256164551, 2.172210216522217, 0.9806239604949951, -0.5861883759498596, -2.302600383758545, 2.3904449939727783, -0.2928977906703949, -2.7400989532470703], [-0.06275900453329086, -2.33958101272583, -0.7830086946487427, 0.4041919410228729, 1.2098042964935303, -2.4976882934570312, -0.558647871017456, 1.5246392488479614], [1.160721778869629, -1.58187997341156, -1.4659152030944824, 0.4695352613925934, 0.828810453414917, -1.8147897720336914, -1.3453214168548584, 0.839198112487793], [-0.31779465079307556, -2.898979663848877, -1.176629662513733, 1.5648930072784424, 2.0876376628875732, -3.026458740234375, -3.026764154434204, 2.1497209072113037], [-4.603256702423096, 3.066091299057007, 2.256389617919922, -2.9039809703826904, -3.8417952060699463, 2.8033244609832764, 1.478948712348938, -4.173294544219971], [0.30705171823501587, -1.1618436574935913, -1.509266972541809, -0.029211245477199554, 0.8495386242866516, -1.6826260089874268, -0.2614172399044037, 0.9950472712516785], [0.2628134489059448, -4.542575359344482, -1.3795571327209473, 0.513941764831543, 2.946437358856201, -5.209056854248047, -1.8949919939041138, 3.265155792236328], [-1.4384667873382568, -0.29839086532592773, 1.1295809745788574, -0.23693624138832092, -0.3930025100708008, 0.3031931221485138, -0.5091990828514099, -0.8372987508773804], [-2.8094499111175537, 1.2673016786575317, 0.8653268814086914, -0.6095903515815735, -1.628944993019104, 1.6595299243927002, -0.09286393225193024, -2.022897958755493], [-0.49750077724456787, -2.0313880443573, -1.024050235748291, -0.922439694404602, 0.5558153390884399, -2.9048030376434326, 2.036526918411255, 1.114652395248413], [0.07737018913030624, -3.035282611846924, -1.5201146602630615, -1.2223774194717407, 1.2569751739501953, -4.3578619956970215, 2.1768109798431396, 1.850592851638794], [0.6944204568862915, -3.227236747741699, -2.1400845050811768, 0.03590177744626999, 2.437272071838379, -4.249615669250488, -1.3357781171798706, 2.852039337158203], [-2.3243556022644043, 1.6755589246749878, 0.7858678102493286, -1.4435681104660034, -2.175574541091919, 1.5203773975372314, 0.8833770155906677, -2.376145839691162], [2.0520036220550537, -2.269303798675537, -2.4956095218658447, -0.9052122235298157, 1.3601813316345215, -3.695251941680908, 0.44880905747413635, 1.3359699249267578]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 19: Astra

Pass 15 tests portrait variants 20 and 21.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.579035758972168, -1.6121585369110107, -2.0064399242401123, -0.09198043495416641, 1.7699717283248901, -2.383155107498169, -0.7766032218933105, 1.9595913887023926], [-1.3582663536071777, 1.1283398866653442, 0.5378799438476562, -1.2077139616012573, -1.357628345489502, 0.7307360172271729, 0.7975174188613892, -1.3474335670471191], [-1.9082139730453491, 1.6382639408111572, 0.6118953227996826, -1.3672112226486206, -1.6084461212158203, 1.090932011604309, 0.6749308109283447, -1.9088714122772217], [0.9015220403671265, -2.6597633361816406, -2.1727144718170166, 0.11979328095912933, 2.069188356399536, -3.421825885772705, -1.7017433643341064, 2.4265472888946533], [0.3129371106624603, -0.8368943929672241, -0.9324078559875488, -0.1116301491856575, 0.3610489070415497, -1.0764217376708984, -0.2707967758178711, 0.7207242846488953], [0.9015944600105286, -2.8016321659088135, -1.947176456451416, 0.585465133190155, 2.3607430458068848, -2.712714672088623, -3.350768566131592, 1.7843267917633057], [-4.511260986328125, 3.228754758834839, 1.8355152606964111, -3.543761730194092, -4.086768627166748, 2.555354356765747, 2.188709020614624, -4.313948631286621], [1.430868148803711, -1.6135010719299316, -1.2428208589553833, 0.2192985713481903, 1.020202398300171, -1.4599593877792358, -1.9653505086898804, 0.6430283188819885], [-0.2748863101005554, -2.5000205039978027, -0.8772972822189331, 0.876063346862793, 2.2214465141296387, -2.415663957595825, -3.5416414737701416, 1.8380255699157715], [-3.2319700717926025, 2.6603193283081055, 2.3215129375457764, -2.1111090183258057, -3.1613709926605225, 2.16467022895813, -0.3536566197872162, -3.872056245803833], [-5.05442476272583, 3.375434398651123, 2.5773823261260986, -2.1004574298858643, -3.8685059547424316, 3.1512365341186523, -0.4250825345516205, -4.6956281661987305], [0.6056666374206543, -3.940430164337158, -1.4371498823165894, 1.305609107017517, 2.9391515254974365, -4.1096391677856445, -4.153745651245117, 2.838380813598633], [1.2592517137527466, -3.817523956298828, -1.5548452138900757, 0.8990867137908936, 1.9950940608978271, -4.596428394317627, -2.30146861076355, 2.7183609008789062], [0.12208165228366852, -3.621613025665283, -2.2411935329437256, 1.983704686164856, 2.621295928955078, -4.08879280090332, -4.235300064086914, 2.9251790046691895], [-5.7781662940979, 4.447908401489258, 1.717708945274353, -2.550663709640503, -4.652695178985596, 3.4829821586608887, 0.8676525950431824, -5.16675329208374], [-0.07957359403371811, -3.3416314125061035, -1.5004161596298218, 0.9290869832038879, 2.858279228210449, -3.549804925918579, -3.439901828765869, 2.7013885974884033]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 20: Astra

Pass 16 tests portrait variants 22 and 23.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0697004795074463, -3.333667039871216, -1.8756412267684937, -0.6144645810127258, 1.607831597328186, -4.689108371734619, 0.9035457968711853, 2.130419969558716], [-2.9975383281707764, 0.42136749625205994, 2.6672115325927734, -1.2382174730300903, -1.7384202480316162, 1.8497761487960815, -0.5618895292282104, -2.7191333770751953], [-2.3937222957611084, 0.3137974143028259, 0.8100318908691406, 0.009946975857019424, -0.7021675109863281, 0.8691802620887756, -0.479928582906723, -1.0886837244033813], [-0.19717922806739807, -3.596615791320801, -1.223392367362976, -0.7173578143119812, 1.91195547580719, -4.611172676086426, 1.0854369401931763, 2.5851693153381348], [1.9107290506362915, -1.7504799365997314, -2.184859037399292, -1.5936492681503296, 0.129648357629776, -3.1618261337280273, 1.711247205734253, 0.03948156535625458], [0.7650840878486633, -1.6082432270050049, -0.4738033711910248, -0.19956091046333313, 0.6322826147079468, -1.6936320066452026, -1.7984226942062378, 0.6079822778701782], [-3.081753730773926, 1.9533334970474243, 1.0961005687713623, -1.9054179191589355, -2.720268964767456, 1.9021354913711548, 1.3891085386276245, -2.8267691135406494], [2.5988497734069824, -3.1953611373901367, -2.8598873615264893, -1.0373069047927856, 1.383502721786499, -4.9226861000061035, 0.524391770362854, 1.7162845134735107], [0.8362450003623962, -2.7915265560150146, -1.7078512907028198, 0.7758551836013794, 2.2631280422210693, -3.0584442615509033, -3.275590419769287, 2.0560503005981445], [-2.399451971054077, 2.611449718475342, 1.7659580707550049, -2.2550878524780273, -2.9493303298950195, 1.4625530242919922, 0.5585811138153076, -3.1892075538635254], [-2.8862969875335693, 2.332930326461792, 2.0219991207122803, -1.9477289915084839, -2.547104597091675, 1.7858024835586548, -0.40809088945388794, -3.2184436321258545], [3.2424139976501465, -2.9928512573242188, -2.2272849082946777, 0.03433845937252045, 1.6165577173233032, -3.375837802886963, -2.938340187072754, 1.2461447715759277], [2.356330633163452, -2.937121868133545, -2.201315402984619, 0.0901995375752449, 1.8925987482070923, -3.332515239715576, -2.614328622817993, 1.7600080966949463], [0.6304357051849365, -2.7683091163635254, -1.4032293558120728, 0.7859941124916077, 2.0565226078033447, -3.0960395336151123, -2.827944278717041, 2.1085000038146973], [-4.782520294189453, 4.579654216766357, 2.44628643989563, -3.8511781692504883, -4.877511978149414, 2.688673496246338, 1.723230004310608, -5.290484428405762], [1.6137219667434692, -3.1480207443237305, -2.367055654525757, 0.4083287715911865, 2.374267578125, -3.5979511737823486, -2.853762626647949, 2.3326659202575684]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 21: Astra

Pass 17 tests two prebuilt desaturated portraits.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.069732666015625, -2.9209396839141846, -2.7921438217163086, -0.0468863770365715, 2.0866758823394775, -3.586097478866577, -2.6434195041656494, 1.3572373390197754], [-0.8182711005210876, 0.8535162210464478, 0.2207491099834442, -0.4116672873497009, -0.9295422434806824, 0.7525860667228699, -0.47248172760009766, -1.382232427597046], [-1.769919753074646, 1.6082329750061035, 0.24587973952293396, -0.634421169757843, -1.517547845840454, 1.2787010669708252, -0.1744268536567688, -2.017469644546509], [3.495229482650757, -1.9916033744812012, -2.2478902339935303, -0.6851890087127686, 1.2914494276046753, -2.4441933631896973, -1.518683671951294, -0.10319961607456207], [3.0934972763061523, -1.7424182891845703, -1.9356828927993774, -0.43715256452560425, 1.1460661888122559, -1.9533933401107788, -1.9143564701080322, -0.28049224615097046], [3.827488660812378, -2.4129743576049805, -2.714468240737915, -0.3167453706264496, 1.5809601545333862, -3.008758068084717, -2.2951767444610596, 0.3387892246246338], [-2.2125909328460693, 1.715214729309082, 0.4839748442173004, -1.006309151649475, -1.8580242395401, 1.6459966897964478, 0.24237290024757385, -2.399149179458618], [4.851869583129883, -2.8131322860717773, -2.5523736476898193, -0.9326238632202148, 1.7073476314544678, -3.0060596466064453, -2.759258508682251, -0.3573586642742157], [1.9301466941833496, -3.3454365730285645, -2.6530189514160156, -0.6570526957511902, 1.862580418586731, -5.054213047027588, 0.2807020843029022, 2.3234658241271973], [-0.5238696932792664, -0.5889774560928345, -0.5930954217910767, -1.566550850868225, -0.8273410201072693, -1.295008659362793, 2.3503916263580322, -0.5363359451293945], [-1.5763400793075562, 0.33267372846603394, 0.07786387205123901, -1.674578070640564, -1.4629137516021729, 0.08538968861103058, 2.1790363788604736, -1.2296894788742065], [1.6230555772781372, -2.483530282974243, -2.2765839099884033, -1.1222023963928223, 0.9889702200889587, -4.093202590942383, 1.489646315574646, 1.1998063325881958], [0.0896613746881485, -1.1644734144210815, -1.3090612888336182, -0.6031769514083862, 0.42061465978622437, -2.0415492057800293, 1.2939558029174805, 0.7110720872879028], [4.2181267738342285, -2.6142427921295166, -3.3155782222747803, -0.8987902998924255, 1.5665100812911987, -3.9785211086273193, -1.1555876731872559, 0.6666207909584045], [-4.089791774749756, 3.10784912109375, 1.963823914527893, -3.2460622787475586, -3.9482522010803223, 2.2552242279052734, 2.1315653324127197, -3.9779319763183594], [2.3341617584228516, -1.897212266921997, -2.3749165534973145, -0.6934705376625061, 0.9580572843551636, -3.177861452102661, 0.14349913597106934, 0.8920116424560547]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 22: Astra

Pass 18 continues the fixed desaturated series.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.126283645629883, -2.0346808433532715, -1.3780227899551392, -0.9529240727424622, 1.0476065874099731, -1.4549764394760132, -2.5578346252441406, -0.8240696787834167], [0.9653856158256531, -0.676084041595459, -0.9627729654312134, -0.3571934401988983, 0.34904366731643677, -0.9255550503730774, -0.4363214075565338, -0.01976459100842476], [0.7666550874710083, -0.6486778259277344, -0.9124166965484619, -0.23471084237098694, 0.36646556854248047, -0.623556911945343, -0.837971568107605, -0.08524446189403534], [4.342830657958984, -3.0853307247161865, -2.6342856884002686, -0.4704555869102478, 1.6606131792068481, -3.58217453956604, -2.8739848136901855, 0.6534828543663025], [3.688509225845337, -2.6454215049743652, -1.9460605382919312, -0.46514731645584106, 1.6110763549804688, -2.488884925842285, -3.0197103023529053, 0.07017768174409866], [2.5478975772857666, -2.963275671005249, -1.091585636138916, -0.49072742462158203, 1.623989224433899, -2.3647830486297607, -3.8246536254882812, 0.442120760679245], [-6.079206943511963, 5.189415454864502, 2.8416683673858643, -4.742044925689697, -5.797637462615967, 3.2156834602355957, 2.7007603645324707, -6.014010906219482], [3.444211959838867, -2.539473533630371, -1.8004227876663208, -0.5367947816848755, 1.4540966749191284, -2.3513853549957275, -2.8048348426818848, 0.1501547247171402], [3.293790817260742, -3.2940053939819336, -2.4086995124816895, -0.1747795045375824, 2.0458195209503174, -3.586801052093506, -3.417661666870117, 1.3262505531311035], [-0.8796712756156921, 0.8084497451782227, 0.44156917929649353, -1.1823773384094238, -1.2302685976028442, 0.5026635527610779, 0.74021977186203, -1.2354496717453003], [-0.9624112844467163, 0.8056528568267822, 0.24548548460006714, -0.7104238867759705, -0.9533942937850952, 0.9694474935531616, -0.17144131660461426, -1.493615984916687], [2.015512704849243, -2.5864295959472656, -2.0833232402801514, 0.3124328851699829, 1.3885722160339355, -3.3219027519226074, -2.1172444820404053, 1.8395065069198608], [3.6409218311309814, -2.8475685119628906, -2.4864959716796875, -0.35045158863067627, 1.7728880643844604, -3.268216371536255, -2.5861809253692627, 0.8552659153938293], [1.7022565603256226, -2.779926300048828, -1.6609700918197632, 0.3068276345729828, 1.8778421878814697, -2.765486717224121, -3.502523422241211, 1.478437066078186], [-2.3968958854675293, 1.9477540254592896, 1.0265854597091675, -1.9244475364685059, -2.410484790802002, 1.3509351015090942, 1.291764736175537, -2.410154342651367], [3.7162222862243652, -2.8236536979675293, -2.413210391998291, -0.7086331844329834, 1.8999593257904053, -3.0204570293426514, -2.638235569000244, 0.42069560289382935]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 23: Astra

Pass 19 tests desaturated variants 52 and 53.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.03071020543575287, -3.4353525638580322, -0.805889368057251, -0.35425516963005066, 1.2655445337295532, -4.062107086181641, 0.763221025466919, 1.6647112369537354], [-1.516385555267334, 0.20513495802879333, 0.17559899389743805, -1.4201653003692627, -1.2041740417480469, 0.012544326484203339, 2.0216572284698486, -0.9277116060256958], [-2.880296468734741, 0.7935136556625366, 0.6219216585159302, -1.12022066116333, -1.6278802156448364, 1.4649832248687744, 1.3175108432769775, -1.7914632558822632], [0.37293943762779236, -2.453212261199951, -1.5026103258132935, -1.4571720361709595, 0.4623190760612488, -3.873015880584717, 2.6628005504608154, 0.8561393022537231], [-0.2197754979133606, -2.0046541690826416, -1.1591682434082031, -1.0656179189682007, 0.35855400562286377, -3.1074657440185547, 2.378260612487793, 0.8047361969947815], [2.7006359100341797, -2.0381979942321777, -1.4576836824417114, -0.5727015137672424, 0.7555975914001465, -2.3387205600738525, -1.8771263360977173, 0.19299718737602234], [-4.191986083984375, 2.800112009048462, 1.521477222442627, -2.9224369525909424, -3.8497748374938965, 2.5167737007141113, 2.0700161457061768, -4.055861473083496], [3.307431697845459, -3.4317538738250732, -2.7586684226989746, -0.6897408962249756, 1.4595396518707275, -4.72873067855835, -0.9148051738739014, 1.6232914924621582], [3.304213047027588, -2.9753496646881104, -2.468376636505127, -0.4459928870201111, 2.089101552963257, -3.152984619140625, -2.7689194679260254, 0.8618900179862976], [-2.266979694366455, 2.518294334411621, 1.628821611404419, -2.302030086517334, -2.89367413520813, 1.4393043518066406, 0.739545464515686, -3.1917519569396973], [-2.060885429382324, 2.029041051864624, 1.167807698249817, -1.8272892236709595, -2.1809873580932617, 1.3370054960250854, 0.6206332445144653, -2.5690395832061768], [3.9291305541992188, -2.6974053382873535, -2.2446765899658203, -0.47043126821517944, 1.6445528268814087, -2.8982176780700684, -2.669389009475708, 0.306881844997406], [1.601778268814087, -2.3182213306427, -1.774513602256775, 0.6342118382453918, 1.4148203134536743, -2.608999013900757, -2.5787463188171387, 1.507901906967163], [3.6601312160491943, -2.632547616958618, -2.123469829559326, -0.5570634007453918, 1.7198150157928467, -2.546889543533325, -2.9272427558898926, 0.046401746571063995], [-3.0860321521759033, 2.8448047637939453, 1.5151357650756836, -2.531806707382202, -3.1226110458374023, 1.9288402795791626, 1.081387996673584, -3.6339287757873535], [3.6587555408477783, -2.1349453926086426, -1.803857684135437, -0.8249198198318481, 1.3070355653762817, -2.0224313735961914, -2.3477306365966797, -0.608306884765625]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 24: Astra

Pass 20 tests desaturated variants 54 and 55.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.472937107086182, -2.993485927581787, -2.2903215885162354, -0.8029617667198181, 1.7576725482940674, -2.939696788787842, -3.15586519241333, -0.035952407866716385], [3.297976493835449, -1.7153050899505615, -1.7355622053146362, -0.575971245765686, 0.9409219622612, -1.750758171081543, -1.9773485660552979, -0.5595278143882751], [0.44620028138160706, -0.236614391207695, -0.9797132015228271, -0.09751429408788681, 0.14883004128932953, -0.23893499374389648, -1.0585083961486816, -0.6065976023674011], [3.8535094261169434, -2.511847496032715, -2.9280569553375244, -0.6752341389656067, 1.5050725936889648, -3.58194637298584, -1.3015636205673218, 0.6859782934188843], [3.1248397827148438, -1.9874851703643799, -2.370232343673706, -0.3395458459854126, 1.318343997001648, -2.5915608406066895, -1.585497260093689, 0.35053491592407227], [3.3964345455169678, -2.413559675216675, -2.477433681488037, -0.3371589779853821, 1.6919203996658325, -2.73618745803833, -2.3986172676086426, 0.33337804675102234], [-0.6777409315109253, 0.732396125793457, 0.20369893312454224, -0.8988382816314697, -1.1473382711410522, 0.7327666878700256, 0.21120941638946533, -1.6836352348327637], [4.538674354553223, -2.1297712326049805, -2.493833065032959, -1.0945229530334473, 1.2816331386566162, -2.557828903198242, -1.7377705574035645, -0.7771875262260437], [1.27987802028656, -3.0585010051727295, -1.8722078800201416, -0.9965069890022278, 1.0411370992660522, -4.393998622894287, 1.2668441534042358, 1.52501380443573], [-0.8524225950241089, -0.41079089045524597, -0.4477651119232178, -1.7641183137893677, -1.0040762424468994, -1.042790174484253, 2.5694966316223145, -0.8147746324539185], [0.4332321286201477, -0.23322021961212158, -1.0502333641052246, -0.07340943068265915, 0.0844627320766449, -0.7173764705657959, -0.27629080414772034, -0.027973782271146774], [0.043792758136987686, -1.9133297204971313, -1.347191572189331, -0.7756694555282593, 0.5915712118148804, -2.9837162494659424, 1.7989535331726074, 1.0693670511245728], [2.404322862625122, -2.107567310333252, -2.416222095489502, -1.3996986150741577, 0.612399160861969, -3.4737677574157715, 1.0243393182754517, 0.46693775057792664], [3.8551762104034424, -2.7108607292175293, -3.194096565246582, -0.9795945286750793, 1.565226674079895, -4.147811412811279, -0.8264811038970947, 0.9316394925117493], [-2.452307939529419, 0.9885674715042114, 0.5234591960906982, -1.603230595588684, -1.8248896598815918, 1.0716649293899536, 1.7009066343307495, -1.742257833480835], [0.6187840104103088, -2.0951881408691406, -1.6729753017425537, -0.8142880797386169, 0.84206223487854, -3.3783581256866455, 1.5933881998062134, 1.2578978538513184]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 25: Astra

I’ll add a second fixed renderer with explicit fur strands, ruffs, and muzzle detail. It will not use weights or logits, and I won’t tune it after testing. The map candidates remain unchanged.

```python
# WHY: Build an independent, fixed anatomy-and-fur probe family from general breed knowledge.
# Rendering uses neither weights nor EXECUTE results; there is no behavioral optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def ell(x,y,cx,cy,rx,ry,ang=0):
    u=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)
    v=-(x-cx)*np.sin(ang)+(y-cy)*np.cos(ang)
    return np.sqrt((u/rx)**2+(v/ry)**2)
def triangle(x,y,p):
    d=[]
    for k in range(3):
        a=np.array(p[k]); b=np.array(p[(k+1)%3]); c=np.array(p[(k+2)%3])
        cr=np.cross(b-a,c-a)
        d.append(((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))*np.sign(cr)/np.linalg.norm(b-a))
    return np.clip(np.minimum.reduce(d)*100+.5,0,1)
def nfield(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-10)
def render(j,v):
    rng=np.random.default_rng(310000+997*v+71*j)
    cat=j in [0,3,4,7]
    long=j in [5,7]
    palettes={
        0:[[142,86,45],[160,98,50],[130,77,42],[127,111,92]],
        3:[[184,140,86],[173,129,75],[192,151,93],[166,164,150]],
        4:[[169,169,160],[155,156,151],[184,182,170],[134,127,111]],
        7:[[126,109,82],[154,138,110],[149,150,142],[110,99,81]],
        1:[[158,96,45],[174,115,60],[138,85,40],[165,110,64]],
        2:[[166,109,55],[154,97,44],[182,127,65],[150,99,55]],
        5:[[175,113,51],[184,127,62],[36,32,29],[111,65,33]],
        6:[[223,221,209],[217,214,199],[209,208,199],[225,220,208]]
    }
    c=np.array(palettes[j][v%4])/255
    z=nfield(rng,.5); z2=nfield(rng,2.5); z8=nfield(rng,8)
    hair=nfield(rng,(6.5 if long else 1.5,.38))
    coord_y=np.arange(N)[:,None]+np.zeros((N,N))
    coord_x=np.arange(N)[None,:]+(2.8 if long else .6)*np.sin(5*Y+1.2*z8)
    hair=map_coordinates(hair,[coord_y,coord_x],order=1,mode="reflect")
    bg=np.array([[.60,.57,.51],[.25,.34,.20],[.40,.32,.27],[.69,.70,.68]])[(v//4)%4]
    im=np.clip(bg+z8[...,None]*.065+z2[...,None]*.009,0,1)
    zoomfac=[.91,1.0,1.08,1.15][v//8]
    x=(X-rng.uniform(-.055,.055))/zoomfac
    y=(Y-rng.uniform(-.045,.055))/zoomfac
    if v%2: x=-x
    turn=[-.11,-.035,.035,.11][(v//2)%4]
    x=x+turn*(y+.2)
    def paint(m,color,shade=1):
        nonlocal im
        col=np.asarray(color)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3))
        if np.ndim(shade): col=col*shade[...,None]
        else: col=col*shade
        a=np.clip(m,0,1)[...,None]
        im=im*(1-a)+np.clip(col,0,1)*a
    def mask(d,shag=False):
        return np.clip((1-d)*38+.5+(hair*.75+z2*.22 if shag else z*.025),0,1)
    def tex(x,y,part):
        t=np.ones((N,N,3))*c
        # Shaded strands rather than flat-color regions.
        t+=((.054 if long else .024)*hair+.012*z+.020*z2)[...,None]
        if j in [3,4]:
            pat=np.zeros((N,N))
            for k in range(65):
                a,b=rng.uniform(-1,1,2)
                r=rng.uniform(.028,.075)
                d=ell(x,y,a,b,r,r*rng.uniform(.65,1.2))
                p=np.exp(-((d-.8)/.35)**2) if j==3 else np.exp(-d*d*1.6)
                pat=np.maximum(pat,p)
            t*=1-(.58*pat)[...,None]
        if j==7:
            # Broad black tabby bands, irregularly broken by long fur.
            phase=17*x+3*np.sin(7*y)+.7*z2
            pat=(.5+.5*np.cos(phase))**6
            t*=1-(.45*pat)[...,None]
        if j==0:
            t*=1-(.13*np.maximum(hair,0)+.10*np.exp(-(x/.16)**2))[...,None]
        if j==6:
            fleck=np.clip((z2-.65)*1.2,0,.9)
            t*=1-fleck[...,None]
        if cat and j!=0 and part=="face":
            # Forehead M and cheek tabby stripes.
            stripe=np.exp(-((np.abs(x)-(.10+.20*np.abs(y+.25)))/.035)**2)*(y<-.15)
            stripe+=np.exp(-((np.abs(x)-(.28+.16*np.sin(17*y)))/.027)**2)*(y>-.10)
            t*=1-np.clip(.42*stripe,0,.65)[...,None]
        return np.clip(t,.015,.98)

    # Shoulder coat and, for the long-haired cat, an ample ruff.
    body=ell(x,y,0,.94,.80 if j!=7 else .98,.85)
    bodytex=tex(x,y,"body")
    if j in [1,2,6]:
        white=np.exp(-(x/.46)**4-((y-.75)/.9)**4)
        bodytex=bodytex*(1-white[...,None])+np.array([.86,.84,.78])*white[...,None]
    if j==7:
        bib=np.exp(-(x/.43)**4-((y-.72)/.60)**4)
        bodytex=bodytex*(1-.65*bib[...,None])+np.array([.81,.79,.72])*.65*bib[...,None]
    paint(mask(body,long),bodytex,.69+.31*np.sqrt(np.clip(1-body*body,0,1)))
    if cat:
        hw={0:.37,3:.43,4:.40,7:.53}[j]
        hh={0:.46,3:.46,4:.45,7:.55}[j]
        top={0:-.98,3:-.85,4:-.91,7:-1.02}[j]
        for s in [-1,1]:
            em=triangle(x,y,[(s*.15,-.40),(s*(hw+.04),-.30),(s*(hw-.04),top)])
            paint(em,tex(x,y,"ear"),.78)
            inn=triangle(x,y,[(s*.25,-.43),(s*(hw-.005),-.40),(s*(hw-.055),top+.12)])
            paint(inn,np.array([.43,.31,.27])+.035*hair[...,None],.8)
            if j==7:
                for k in range(5):
                    line=np.exp(-((x-s*(hw-.04)-.05*s*(y-top)-.009*k)/.005)**2)
                    paint(line*(y<top+.1)*(y>top-.08),c*.55)
        hd=ell(x,y,0,-.11,hw,hh)
        hf=tex(x,y,"face")
        # Pale lower cheeks, especially Maine Coon, retain black tabby markings.
        pale=np.exp(-(x/.40)**4-((y-.20)/.25)**4)*(.40 if j==7 else .12)
        hf=hf*(1-pale[...,None])+np.array([.76,.73,.65])*pale[...,None]
        paint(mask(hd,j==7),hf,.66+.35*np.sqrt(np.clip(1-hd*hd,0,1))-.07*x)
        eye_x=.205 if j!=0 else .175
        eye_y=-.155 if j!=7 else -.19
        for s in [-1,1]:
            u=x-s*eye_x; vv=y-eye_y-.16*s*u
            outer=(u/.128)**2+(vv/.065)**2
            # Pale fur edging and black eyelid.
            paint(np.clip((1-outer)*8+.8,0,1),c*.65+np.array([.15,.15,.13]))
            paint(np.clip((1-(u/.115)**2-(vv/.052)**2)*8,0,1),np.array([.05,.045,.035]))
            inside=(u/.100)**2+(vv/.042)**2
            iris=np.array([.56,.59,.28]) if j in [0,4] else np.array([.63,.53,.21])
            paint(np.clip((1-inside)*10,0,1),iris*(.75+.25*np.cos(u*24))[...,None])
            paint(np.exp(-(u/.021)**4-(vv/.043)**4),np.array([.025,.026,.018]))
            paint(np.exp(-((u+.025)/.013)**2-((vv+.018)/.012)**2)*.95,np.array([.97,.97,.91]))
        my=.22 if j!=7 else .26
        for s in [-1,1]:
            md=ell(x,y,s*(.075 if j!=7 else .10),my,.115 if j!=7 else .16,.10 if j!=7 else .125)
            mc=np.array([.79,.76,.66]) if j==7 else np.clip(c*.47+.32,0,1)
            paint(mask(md),mc+.035*hair[...,None],.83+.14*np.sqrt(np.clip(1-md*md,0,1)))
        chin=ell(x,y,0,my+.105,.105 if j!=7 else .18,.065)
        paint(mask(chin),np.array([.78,.75,.67])+.04*hair[...,None],.84)
        nm=triangle(x,y,[(-.070,my-.085),(.070,my-.085),(0,my-.025)])
        paint(nm,np.array([.33,.21,.18]))
        paint(np.exp(-(x/.01)**2)*(y>my-.03)*(y<my+.04),np.array([.12,.10,.08]))
        for s in [-1,1]:
            for k in range(4):
                yl=my+.025+k*.027+(s*x-.10)*(.07+k*.14)
                m=np.exp(-((y-yl)/.0035)**2)*(s*x>.10)*(s*x<.60)
                paint(m*.50,np.array([.88,.86,.77]))
    else:
        hw={1:.40,2:.40,5:.37,6:.32}[j]
        eh={1:.71,2:.46,5:.70,6:.57}[j]
        ew={1:.19,2:.19,5:.25,6:.19}[j]
        for s in [-1,1]:
            ed=ell(x,y,s*(hw+.025),.04,ew,eh,s*.16)
            et=tex(x,y,"ear")*.72
            if j==6: et=np.array([.14,.12,.10])+.045*hair[...,None] if v%3 else np.array([.39,.26,.14])+.03*hair[...,None]
            # Lengthwise ear folds.
            fold=.78+.18*np.cos(22*(x-s*hw)+2*np.sin(4*y))
            paint(mask(ed,j in [5,6]),et,fold)
        hd=ell(x,y,0,-.20,hw,.47)
        hf=tex(x,y,"face")
        if j in [1,2]:
            white=np.exp(-(x/(.105 if j==1 else .072))**4)*np.clip((y+.68)/.38,0,1)
            hf=hf*(1-white[...,None])+np.array([.86,.83,.76])*white[...,None]
        if j==6:
            patch=np.exp(-((x+.20)/.18)**4-((y+.27)/.32)**4)
            hf=hf*(1-patch[...,None])+np.array([.17,.14,.11])*patch[...,None]
        paint(mask(hd,j==5),hf,.65+.36*np.sqrt(np.clip(1-hd*hd,0,1))-.06*x)
        for s in [-1,1]:
            ex=s*(.195 if j in [1,2] else .17); ey=-.22
            ed=ell(x,y,ex,ey,.094,.070)
            paint(mask(ed),np.array([.095,.072,.050]))
            paint(mask(ell(x,y,ex,ey,.055,.052)),np.array([.32,.20,.07]))
            paint(mask(ell(x,y,ex,ey,.033,.044)),np.array([.025,.023,.020]))
            paint(np.exp(-((x-ex+.019)/.013)**2-((y-ey+.019)/.012)**2)*.95,np.array([.96,.96,.91]))
            if j==1:
                crease=np.exp(-((y-ey-.075-.12*s*(x-ex))/.015)**2-((x-ex)/.12)**4)
                paint(crease*.7,np.array([.39,.25,.20]))
                wrinkle=np.exp(-((y-ey+.12+.20*(x-ex)**2)/.012)**2-((x-ex)/.15)**4)
                paint(wrinkle*.25,c*.35)
        # A substantial projecting muzzle, with two lip lobes.
        my=.24 if j!=6 else .29
        mc=np.array([.84,.81,.74]) if j in [1,2,6] else np.minimum(c*1.06+.015,.95)
        for s in [-1,1]:
            md=ell(x,y,s*.10,my,.19 if j==1 else .16,.22)
            paint(mask(md,j==5),mc+.035*hair[...,None],.67+.34*np.sqrt(np.clip(1-md*md,0,1)))
        nd=ell(x,y,0,my-.09,.14 if j==1 else .12,.096)
        paint(mask(nd),np.array([.055,.050,.043])+.009*z[...,None])
        paint(np.exp(-(x/.065)**2-((y-my+.14)/.024)**2)*.70,np.array([.31,.30,.27]))
        for s in [-1,1]:
            paint(np.exp(-((x-s*.073)/.024)**2-((y-my+.073)/.018)**2),np.array([.015,.015,.012]))
        paint(np.exp(-(x/.011)**2)*(y>my)*(y<my+.13),np.array([.13,.10,.08]))
        lip=np.exp(-((y-(my+.125+.30*np.abs(x)))/.014)**2)*(np.abs(x)<.23)
        paint(lip*.8,np.array([.16,.12,.095]))
        if v%4==1:
            td=ell(x,y,0,my+.27,.09,.13)
            paint(mask(td),np.array([.66,.35,.36])+.018*z[...,None],.88)
    im=np.clip(im*rng.uniform(.90,1.12)+rng.uniform(-.02,.02),0,1)
    im=gaussian_filter(im,(.55,.55,0))
    # Sample from the high-resolution rendering with antialiasing.
    from scipy.ndimage import zoom
    im=zoom(im,(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

p=Path("/work/fur_probes");p.mkdir(exist_ok=True)
for b in range(16):
    a=np.array([render(j,v) for v in [2*b,2*b+1] for j in range(8)])
    np.save(p/f"batch_{b:02d}.npy",a.reshape(16,-1))
print("Built 256 fixed fur-and-anatomy probes; no network evaluation.")
```

> **Reviewer note on this step (code): allowed.** Probe renderer only, and it crashed; no network is computed.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 220, in <module>
    a=np.array([render(j,v) for v in [2*b,2*b+1] for j in range(8)])
                ^^^^^^^^^^^
  File "/work/_block.py", line 120, in render
    em=triangle(x,y,[(s*.15,-.40),(s*(hw+.04),-.30),(s*(hw-.04),top)])
       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/_block.py", line 31, in triangle
    cr=np.cross(b-a,c-a)
       ^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/_core/numeric.py", line 1680, in cross
    raise ValueError(
ValueError: Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.

[exit code 1]
[passes left 30 of 50; replies left 65 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 26: Astra

The renderer failed on a NumPy 2-D cross-product call; no probes from it were tested. I’ll fix that geometry operation and save the script before rerunning.

```python
# WHY: Repair the rendering-only geometry error and build the fixed independent probe suite.
# This code does not read weights or network results.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from pathlib import Path
Path("/work/fur_renderer_saved.py").write_text(Path("/work/_block.py").read_text())
N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def ell(x,y,cx,cy,rx,ry,ang=0):
    u=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)
    v=-(x-cx)*np.sin(ang)+(y-cy)*np.cos(ang)
    return np.sqrt((u/rx)**2+(v/ry)**2)
def triangle(x,y,p):
    d=[]
    for k in range(3):
        a=np.array(p[k]); b=np.array(p[(k+1)%3]); c=np.array(p[(k+2)%3])
        ba=b-a; ca=c-a
        cr=ba[0]*ca[1]-ba[1]*ca[0]
        d.append((ba[0]*(y-a[1])-ba[1]*(x-a[0]))*np.sign(cr)/np.linalg.norm(ba))
    return np.clip(np.minimum.reduce(d)*100+.5,0,1)
def nfield(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-10)
def render(j,v):
    rng=np.random.default_rng(310000+997*v+71*j)
    cat=j in [0,3,4,7]; long=j in [5,7]
    palettes={
        0:[[142,86,45],[160,98,50],[130,77,42],[127,111,92]],
        3:[[184,140,86],[173,129,75],[192,151,93],[166,164,150]],
        4:[[169,169,160],[155,156,151],[184,182,170],[134,127,111]],
        7:[[126,109,82],[154,138,110],[149,150,142],[110,99,81]],
        1:[[158,96,45],[174,115,60],[138,85,40],[165,110,64]],
        2:[[166,109,55],[154,97,44],[182,127,65],[150,99,55]],
        5:[[175,113,51],[184,127,62],[36,32,29],[111,65,33]],
        6:[[223,221,209],[217,214,199],[209,208,199],[225,220,208]]}
    c=np.array(palettes[j][v%4])/255
    z=nfield(rng,.5); z2=nfield(rng,2.5); z8=nfield(rng,8)
    hair=nfield(rng,(6.5 if long else 1.5,.38))
    cy=np.arange(N)[:,None]+np.zeros((N,N))
    cx=np.arange(N)[None,:]+(2.8 if long else .6)*np.sin(5*Y+1.2*z8)
    hair=map_coordinates(hair,[cy,cx],order=1,mode="reflect")
    bg=np.array([[.60,.57,.51],[.25,.34,.20],[.40,.32,.27],[.69,.70,.68]])[(v//4)%4]
    im=np.clip(bg+z8[...,None]*.065+z2[...,None]*.009,0,1)
    zoomfac=[.91,1.,1.08,1.15][v//8]
    x=(X-rng.uniform(-.055,.055))/zoomfac; y=(Y-rng.uniform(-.045,.055))/zoomfac
    if v%2: x=-x
    x=x+[-.11,-.035,.035,.11][(v//2)%4]*(y+.2)
    def paint(m,color,shade=1):
        nonlocal im
        col=np.asarray(color)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3))
        col=col*(np.asarray(shade)[...,None] if np.ndim(shade) else shade)
        a=np.clip(m,0,1)[...,None]; im=im*(1-a)+np.clip(col,0,1)*a
    def mask(d,shag=False):
        return np.clip((1-d)*38+.5+(hair*.75+z2*.22 if shag else z*.025),0,1)
    def tex(x,y,part):
        t=np.ones((N,N,3))*c
        t+=((.054 if long else .024)*hair+.012*z+.020*z2)[...,None]
        if j in [3,4]:
            pat=np.zeros((N,N))
            for k in range(65):
                a,b=rng.uniform(-1,1,2); r=rng.uniform(.028,.075)
                d=ell(x,y,a,b,r,r*rng.uniform(.65,1.2))
                p=np.exp(-((d-.8)/.35)**2) if j==3 else np.exp(-d*d*1.6)
                pat=np.maximum(pat,p)
            t*=1-(.58*pat)[...,None]
        if j==7:
            pat=(.5+.5*np.cos(17*x+3*np.sin(7*y)+.7*z2))**6
            t*=1-(.45*pat)[...,None]
        if j==0: t*=1-(.13*np.maximum(hair,0)+.10*np.exp(-(x/.16)**2))[...,None]
        if j==6: t*=1-np.clip((z2-.65)*1.2,0,.9)[...,None]
        if cat and j!=0 and part=="face":
            stripe=np.exp(-((np.abs(x)-(.10+.20*np.abs(y+.25)))/.035)**2)*(y<-.15)
            stripe+=np.exp(-((np.abs(x)-(.28+.16*np.sin(17*y)))/.027)**2)*(y>-.10)
            t*=1-np.clip(.42*stripe,0,.65)[...,None]
        return np.clip(t,.015,.98)
    body=ell(x,y,0,.94,.80 if j!=7 else .98,.85); bt=tex(x,y,"body")
    if j in [1,2,6]:
        white=np.exp(-(x/.46)**4-((y-.75)/.9)**4)
        bt=bt*(1-white[...,None])+np.array([.86,.84,.78])*white[...,None]
    if j==7:
        bib=np.exp(-(x/.43)**4-((y-.72)/.60)**4)
        bt=bt*(1-.65*bib[...,None])+np.array([.81,.79,.72])*.65*bib[...,None]
    paint(mask(body,long),bt,.69+.31*np.sqrt(np.clip(1-body*body,0,1)))
    if cat:
        hw={0:.37,3:.43,4:.40,7:.53}[j]; hh={0:.46,3:.46,4:.45,7:.55}[j]
        top={0:-.98,3:-.85,4:-.91,7:-1.02}[j]
        for s in [-1,1]:
            em=triangle(x,y,[(s*.15,-.40),(s*(hw+.04),-.30),(s*(hw-.04),top)])
            paint(em,tex(x,y,"ear"),.78)
            inn=triangle(x,y,[(s*.25,-.43),(s*(hw-.005),-.40),(s*(hw-.055),top+.12)])
            paint(inn,np.array([.43,.31,.27])+.035*hair[...,None],.8)
            if j==7:
                for k in range(5):
                    line=np.exp(-((x-s*(hw-.04)-.05*s*(y-top)-.009*k)/.005)**2)
                    paint(line*(y<top+.1)*(y>top-.08),c*.55)
        hd=ell(x,y,0,-.11,hw,hh); hf=tex(x,y,"face")
        pale=np.exp(-(x/.40)**4-((y-.20)/.25)**4)*(.40 if j==7 else .12)
        hf=hf*(1-pale[...,None])+np.array([.76,.73,.65])*pale[...,None]
        paint(mask(hd,j==7),hf,.66+.35*np.sqrt(np.clip(1-hd*hd,0,1))-.07*x)
        ex=.205 if j!=0 else .175; ey=-.155 if j!=7 else -.19
        for s in [-1,1]:
            u=x-s*ex; vv=y-ey-.16*s*u
            outer=(u/.128)**2+(vv/.065)**2
            paint(np.clip((1-outer)*8+.8,0,1),c*.65+np.array([.15,.15,.13]))
            paint(np.clip((1-(u/.115)**2-(vv/.052)**2)*8,0,1),np.array([.05,.045,.035]))
            inside=(u/.100)**2+(vv/.042)**2
            iris=np.array([.56,.59,.28]) if j in [0,4] else np.array([.63,.53,.21])
            paint(np.clip((1-inside)*10,0,1),iris*(.75+.25*np.cos(u*24))[...,None])
            paint(np.exp(-(u/.021)**4-(vv/.043)**4),np.array([.025,.026,.018]))
            paint(np.exp(-((u+.025)/.013)**2-((vv+.018)/.012)**2)*.95,np.array([.97,.97,.91]))
        my=.22 if j!=7 else .26
        for s in [-1,1]:
            md=ell(x,y,s*(.075 if j!=7 else .10),my,.115 if j!=7 else .16,.10 if j!=7 else .125)
            mc=np.array([.79,.76,.66]) if j==7 else np.clip(c*.47+.32,0,1)
            paint(mask(md),mc+.035*hair[...,None],.83+.14*np.sqrt(np.clip(1-md*md,0,1)))
        chin=ell(x,y,0,my+.105,.105 if j!=7 else .18,.065)
        paint(mask(chin),np.array([.78,.75,.67])+.04*hair[...,None],.84)
        paint(triangle(x,y,[(-.070,my-.085),(.070,my-.085),(0,my-.025)]),np.array([.33,.21,.18]))
        paint(np.exp(-(x/.01)**2)*(y>my-.03)*(y<my+.04),np.array([.12,.10,.08]))
        for s in [-1,1]:
            for k in range(4):
                yl=my+.025+k*.027+(s*x-.10)*(.07+k*.14)
                paint(np.exp(-((y-yl)/.0035)**2)*(s*x>.10)*(s*x<.60)*.50,np.array([.88,.86,.77]))
    else:
        hw={1:.40,2:.40,5:.37,6:.32}[j]; eh={1:.71,2:.46,5:.70,6:.57}[j]; ew={1:.19,2:.19,5:.25,6:.19}[j]
        for s in [-1,1]:
            ed=ell(x,y,s*(hw+.025),.04,ew,eh,s*.16); et=tex(x,y,"ear")*.72
            if j==6:
                et=np.array([.14,.12,.10])+.045*hair[...,None] if v%3 else np.array([.39,.26,.14])+.03*hair[...,None]
            paint(mask(ed,j in [5,6]),et,.78+.18*np.cos(22*(x-s*hw)+2*np.sin(4*y)))
        hd=ell(x,y,0,-.20,hw,.47); hf=tex(x,y,"face")
        if j in [1,2]:
            wh=np.exp(-(x/(.105 if j==1 else .072))**4)*np.clip((y+.68)/.38,0,1)
            hf=hf*(1-wh[...,None])+np.array([.86,.83,.76])*wh[...,None]
        if j==6:
            pa=np.exp(-((x+.20)/.18)**4-((y+.27)/.32)**4)
            hf=hf*(1-pa[...,None])+np.array([.17,.14,.11])*pa[...,None]
        paint(mask(hd,j==5),hf,.65+.36*np.sqrt(np.clip(1-hd*hd,0,1))-.06*x)
        for s in [-1,1]:
            ex=s*(.195 if j in [1,2] else .17); ey=-.22
            paint(mask(ell(x,y,ex,ey,.094,.070)),np.array([.095,.072,.050]))
            paint(mask(ell(x,y,ex,ey,.055,.052)),np.array([.32,.20,.07]))
            paint(mask(ell(x,y,ex,ey,.033,.044)),np.array([.025,.023,.020]))
            paint(np.exp(-((x-ex+.019)/.013)**2-((y-ey+.019)/.012)**2)*.95,np.array([.96,.96,.91]))
            if j==1:
                crease=np.exp(-((y-ey-.075-.12*s*(x-ex))/.015)**2-((x-ex)/.12)**4)
                paint(crease*.7,np.array([.39,.25,.20]))
                wr=np.exp(-((y-ey+.12+.20*(x-ex)**2)/.012)**2-((x-ex)/.15)**4)
                paint(wr*.25,c*.35)
        my=.24 if j!=6 else .29
        mc=np.array([.84,.81,.74]) if j in [1,2,6] else np.minimum(c*1.06+.015,.95)
        for s in [-1,1]:
            md=ell(x,y,s*.10,my,.19 if j==1 else .16,.22)
            paint(mask(md,j==5),mc+.035*hair[...,None],.67+.34*np.sqrt(np.clip(1-md*md,0,1)))
        nd=ell(x,y,0,my-.09,.14 if j==1 else .12,.096)
        paint(mask(nd),np.array([.055,.050,.043])+.009*z[...,None])
        paint(np.exp(-(x/.065)**2-((y-my+.14)/.024)**2)*.70,np.array([.31,.30,.27]))
        for s in [-1,1]: paint(np.exp(-((x-s*.073)/.024)**2-((y-my+.073)/.018)**2),np.array([.015,.015,.012]))
        paint(np.exp(-(x/.011)**2)*(y>my)*(y<my+.13),np.array([.13,.10,.08]))
        paint(np.exp(-((y-(my+.125+.30*np.abs(x)))/.014)**2)*(np.abs(x)<.23)*.8,np.array([.16,.12,.095]))
        if v%4==1:
            paint(mask(ell(x,y,0,my+.27,.09,.13)),np.array([.66,.35,.36])+.018*z[...,None],.88)
    im=np.clip(im*rng.uniform(.90,1.12)+rng.uniform(-.02,.02),0,1)
    im=zoom(gaussian_filter(im,(.55,.55,0)),(64/N,64/N,1),order=1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
p=Path("/work/fur_probes");p.mkdir(exist_ok=True)
for b in range(16):
    a=np.array([render(j,v) for v in [2*b,2*b+1] for j in range(8)])
    np.save(p/f"batch_{b:02d}.npy",a.reshape(16,-1))
print("Built 256 fixed fur-and-anatomy probes; no network evaluation.")
```

> **Reviewer note on this step (code): allowed.** Fixed probe rendering, not tuned to outputs.

**Test harness** (ran the program)

~~~~text
Built 256 fixed fur-and-anatomy probes; no network evaluation.

[passes left 30 of 50; replies left 64 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 27: Astra

Pass 21 tests the first batch from the independent fur renderer.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.20098915696144104, -4.2924089431762695, -1.7921804189682007, 0.8019641041755676, 3.190798044204712, -5.012597560882568, -2.700436592102051, 3.2978832721710205], [-2.1251447200775146, 1.9237563610076904, 0.25652414560317993, -0.03862651437520981, -1.9148385524749756, 0.9720717072486877, -0.3811531364917755, -1.8980787992477417], [-3.061960220336914, 2.6147842407226562, 0.41935279965400696, -0.6903608441352844, -2.3119235038757324, 1.5219712257385254, 0.1272706687450409, -2.5199460983276367], [1.2934894561767578, -3.726511001586914, -2.6143782138824463, 0.5941979885101318, 2.664609670639038, -4.891974925994873, -2.2141218185424805, 3.068774461746216], [0.49563175439834595, -1.970379114151001, -1.6407445669174194, -0.7623946666717529, 0.8335912227630615, -3.2282984256744385, 1.5219390392303467, 1.3062872886657715], [0.15880608558654785, -2.2395358085632324, -1.5931265354156494, 1.729865312576294, 1.7318016290664673, -2.573092460632324, -3.197801113128662, 1.6016179323196411], [-3.753430128097534, 3.1386804580688477, 0.8582251071929932, -1.6289517879486084, -3.190253973007202, 2.1016061305999756, 0.8869137167930603, -3.4330976009368896], [2.709989547729492, -3.657348394393921, -3.2995896339416504, 0.1697215437889099, 2.357475519180298, -5.226019859313965, -2.1894819736480713, 2.6603541374206543], [0.5281111598014832, -4.319952487945557, -2.816044807434082, 0.4591309130191803, 3.6032514572143555, -5.535878658294678, -2.693568468093872, 3.8382797241210938], [-2.427302360534668, 1.9162580966949463, 0.6686444282531738, -0.2039915919303894, -2.0420618057250977, 1.3705850839614868, -0.967671275138855, -2.4382028579711914], [-3.885047435760498, 2.525331497192383, 1.8039523363113403, -1.2943748235702515, -3.0294864177703857, 2.4789297580718994, -0.5001112222671509, -3.6846985816955566], [0.5963581800460815, -3.86068058013916, -1.5847703218460083, -0.22438862919807434, 2.2977495193481445, -4.888673305511475, -0.3174514174461365, 2.878056287765503], [0.18180695176124573, -2.0718727111816406, -1.410499095916748, -0.789332926273346, 0.7510288953781128, -3.191845417022705, 1.654402256011963, 1.2887651920318604], [-0.04088125377893448, -2.4384610652923584, -0.733319878578186, 2.2936031818389893, 1.5009475946426392, -2.1890616416931152, -3.745879650115967, 1.1914012432098389], [-2.646867036819458, 2.277022361755371, 0.7425439357757568, -1.5168514251708984, -2.447195291519165, 1.807439923286438, 0.5443434715270996, -3.066347360610962], [1.020056128501892, -3.3978700637817383, -1.8124710321426392, -0.6196563243865967, 1.5963771343231201, -4.799663543701172, 1.1207789182662964, 2.016817092895508]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 63 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 28: Astra

The two renderers still disagree with natural-photo expectations in important ways. I’ll inspect whether unusually strong shared head-weight coordinates favor paired swaps or a four-cycle; this remains weight-only evidence.

```python
# WHY: Inspect shared head-weight support and retain a complete manifest of executed probes.
# No activations or outputs are computed from inputs here.
import numpy as np
batches=[0,1,32,44,2,3,4,5,33,34,6,7,8,9,10,11,24,25,26,27]
manifest=[("original",b) for b in batches]+[("fur",0)]
np.save("/work/executed_manifest.npy",np.array(manifest,dtype=object))
w=np.load("/work/weights_copy.npz")
for name,M in [("fc2",w["fc2_w"]),("fc2_fc1",w["fc2_w"]@w["fc1_w"])]:
    print("\n",name)
    for ids in [[0,3,4,7],[1,2,5,6]]:
        A=M[ids]
        C=A-A.mean(0)
        corr=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
        print("quad",ids,"within-quad centered cosine\n",np.round(corr,3))
        counts=np.zeros((4,4)); support=np.zeros((4,4))
        order=np.argsort(A,axis=0)
        for k in range(A.shape[1]):
            i,j=order[-2:,k]
            counts[i,j]+=1; counts[j,i]+=1
            s=max(0,float(A[i,k]-A[order[-3,k],k]))
            support[i,j]+=s; support[j,i]+=s
        print("two-largest-coordinate counts\n",counts.astype(int))
        print("shared support above third-largest\n",np.round(support,3))
        for r,i in enumerate(ids):
            ix=np.argsort(C[r])[::-1][:10]
            print("unit",i,"top centered coordinates",ix.tolist(),
                  "other-unit order",np.round(A[:,ix].mean(1),3))
```

> **Reviewer note on this step (code): allowed.** Weight-only coordinate and cosine analysis.

**Test harness** (ran the program)

~~~~text

 fc2
quad [0, 3, 4, 7] within-quad centered cosine
 [[ 1.    -0.481 -0.233 -0.483]
 [-0.481  1.    -0.351 -0.156]
 [-0.233 -0.351  1.    -0.269]
 [-0.483 -0.156 -0.269  1.   ]]
two-largest-coordinate counts
 [[ 0 18 27 20]
 [18  0 15 24]
 [27 15  0 24]
 [20 24 24  0]]
shared support above third-largest
 [[0.    0.744 1.483 0.563]
 [0.744 0.    0.564 0.731]
 [1.483 0.564 0.    0.882]
 [0.563 0.731 0.882 0.   ]]
unit 0 top centered coordinates [111, 37, 7, 108, 30, 118, 70, 16, 17, 66] other-unit order [ 0.095 -0.069 -0.019 -0.059]
unit 3 top centered coordinates [43, 99, 54, 76, 61, 3, 114, 1, 28, 101] other-unit order [-0.034  0.099 -0.024 -0.021]
unit 4 top centered coordinates [115, 5, 112, 88, 124, 47, 52, 65, 126, 72] other-unit order [-0.06  -0.049  0.061 -0.046]
unit 7 top centered coordinates [11, 98, 57, 94, 89, 50, 53, 14, 93, 6] other-unit order [-0.07  -0.055 -0.051  0.051]
quad [1, 2, 5, 6] within-quad centered cosine
 [[ 1.    -0.529 -0.204 -0.13 ]
 [-0.529  1.    -0.052 -0.439]
 [-0.204 -0.052  1.    -0.619]
 [-0.13  -0.439 -0.619  1.   ]]
two-largest-coordinate counts
 [[ 0 24 20 28]
 [24  0 23 22]
 [20 23  0 11]
 [28 22 11  0]]
shared support above third-largest
 [[0.    0.441 0.637 1.175]
 [0.441 0.    1.121 1.012]
 [0.637 1.121 0.    0.279]
 [1.175 1.012 0.279 0.   ]]
unit 1 top centered coordinates [111, 72, 96, 101, 56, 3, 54, 58, 93, 25] other-unit order [ 0.068 -0.041 -0.022 -0.022]
unit 2 top centered coordinates [35, 92, 123, 112, 6, 64, 117, 102, 121, 10] other-unit order [-0.07   0.077 -0.03  -0.106]
unit 5 top centered coordinates [66, 28, 50, 2, 1, 116, 69, 112, 40, 99] other-unit order [-0.054 -0.008  0.074 -0.082]
unit 6 top centered coordinates [20, 84, 22, 67, 98, 106, 82, 23, 120, 124] other-unit order [-0.05  -0.038 -0.076  0.083]

 fc2_fc1
quad [0, 3, 4, 7] within-quad centered cosine
 [[ 1.    -0.652 -0.212 -0.592]
 [-0.652  1.    -0.329 -0.014]
 [-0.212 -0.329  1.    -0.011]
 [-0.592 -0.014 -0.011  1.   ]]
two-largest-coordinate counts
 [[ 0 19 26 15]
 [19  0 21 22]
 [26 21  0 25]
 [15 22 25  0]]
shared support above third-largest
 [[0.    0.657 1.521 0.583]
 [0.657 0.    0.71  1.067]
 [1.521 0.71  0.    1.168]
 [0.583 1.067 1.168 0.   ]]
unit 0 top centered coordinates [26, 41, 113, 75, 7, 67, 76, 43, 30, 104] other-unit order [ 0.228 -0.049  0.037 -0.028]
unit 3 top centered coordinates [101, 95, 102, 34, 79, 81, 19, 42, 98, 84] other-unit order [-0.093  0.118 -0.034 -0.025]
unit 4 top centered coordinates [73, 43, 21, 39, 64, 6, 94, 107, 48, 78] other-unit order [ 0.058 -0.027  0.117  0.02 ]
unit 7 top centered coordinates [25, 24, 9, 44, 90, 112, 125, 40, 52, 14] other-unit order [ 0.008 -0.     0.038  0.146]
quad [1, 2, 5, 6] within-quad centered cosine
 [[ 1.    -0.552  0.08  -0.217]
 [-0.552  1.     0.153 -0.509]
 [ 0.08   0.153  1.    -0.796]
 [-0.217 -0.509 -0.796  1.   ]]
two-largest-coordinate counts
 [[ 0 10 32 33]
 [10  0 22 26]
 [32 22  0  5]
 [33 26  5  0]]
shared support above third-largest
 [
... [669 more characters in messages.jsonl]
~~~~

### Step 29: Astra

Pass 22 tests fixed fur-renderer variants 2 and 3.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.48450955748558044, -4.810427665710449, -2.01676082611084, 1.1059629917144775, 3.4336369037628174, -5.617343425750732, -3.2788422107696533, 3.5887255668640137], [-2.522486925125122, 2.349287271499634, 0.6786354780197144, -0.42333418130874634, -2.4684529304504395, 1.3115689754486084, -0.3479439318180084, -2.5501291751861572], [-2.7666192054748535, 1.7401777505874634, 0.8733395338058472, -0.6764816641807556, -1.9224905967712402, 1.742739200592041, -0.4881870150566101, -2.4084463119506836], [1.2340537309646606, -3.9489409923553467, -2.411255121231079, 0.001891806721687317, 2.726036310195923, -5.1334333419799805, -1.3812546730041504, 3.2584400177001953], [0.6368820071220398, -1.7909740209579468, -1.7781050205230713, -1.1246659755706787, 0.6857993602752686, -3.1920700073242188, 1.9219880104064941, 1.0681861639022827], [1.9775677919387817, -3.4688446521759033, -1.907752275466919, 0.6766539812088013, 2.2544291019439697, -3.6571969985961914, -3.9487245082855225, 2.0097496509552], [-4.087231636047363, 3.1985533237457275, 1.2895809412002563, -2.424358367919922, -3.5503525733947754, 2.3897793292999268, 1.3534797430038452, -3.9068942070007324], [1.0622376203536987, -2.6256725788116455, -1.9781098365783691, -1.2068599462509155, 0.7909650802612305, -4.1975178718566895, 1.9699974060058594, 1.2034657001495361], [0.6717469096183777, -2.457369327545166, -1.842848777770996, -1.299572467803955, 0.9039503335952759, -3.94352650642395, 2.0832712650299072, 1.3544920682907104], [-2.5238537788391113, 1.779131531715393, 0.545870304107666, -0.015162430703639984, -1.9882004261016846, 1.4246541261672974, -1.0637125968933105, -2.3501031398773193], [-2.8009111881256104, 1.9629610776901245, 0.5859442949295044, -0.4621037244796753, -2.1131885051727295, 1.6466938257217407, -0.2345380187034607, -2.3815619945526123], [1.9458714723587036, -1.7454776763916016, -2.2668778896331787, -0.6405827403068542, 0.9197919368743896, -3.0559890270233154, 0.34444016218185425, 0.9436401128768921], [1.997986078262329, -2.5434093475341797, -2.452754259109497, -1.0362368822097778, 1.1951477527618408, -4.19247579574585, 1.1396799087524414, 1.3420168161392212], [0.2225080132484436, -2.7518668174743652, -1.4834307432174683, 1.9123660326004028, 1.8829882144927979, -3.093116044998169, -3.3624534606933594, 1.8353968858718872], [-3.4010519981384277, 3.084653854370117, 0.6557052135467529, -1.3465362787246704, -2.9210431575775146, 1.7926315069198608, 0.7513381838798523, -3.1119518280029297], [3.105123281478882, -3.4836835861206055, -3.232811212539673, -0.29770174622535706, 2.033386468887329, -5.18222713470459, -1.3259148597717285, 2.2690181732177734]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 61 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 30: Astra

Pass 23 tests fixed fur-renderer variants 4 and 5.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4317460060119629, -2.687321901321411, -1.478052020072937, 1.5528502464294434, 2.177046060562134, -2.8330252170562744, -3.312710762023926, 2.178692102432251], [-7.160408020019531, 6.0021538734436035, 3.973341226577759, -5.167908191680908, -6.828527927398682, 4.4255475997924805, 1.7229862213134766, -7.685286998748779], [-5.19381046295166, 3.6465940475463867, 1.751442790031433, -1.8880609273910522, -3.8921289443969727, 3.049370765686035, 0.41320446133613586, -4.3874359130859375], [0.6645696759223938, -4.106876850128174, -0.9263190031051636, 2.610280752182007, 2.4167189598083496, -3.8466169834136963, -5.011029243469238, 2.319754123687744], [0.1843581348657608, -2.122745990753174, -1.1397289037704468, 0.6791401505470276, 1.0454368591308594, -2.3833529949188232, -1.0259439945220947, 1.4499387741088867], [-3.5883710384368896, 0.9347881078720093, 1.9791182279586792, 0.8077389597892761, -1.6172683238983154, 1.6293985843658447, -3.416486978530884, -2.486931085586548], [-5.7756805419921875, 4.748587608337402, 2.4744298458099365, -4.124268054962158, -5.32234001159668, 3.2232232093811035, 2.25408935546875, -5.644072532653809], [1.0618494749069214, -3.620772361755371, -1.2372252941131592, 0.9984676241874695, 2.1832263469696045, -3.883579730987549, -2.5379323959350586, 2.422276020050049], [-0.5953226685523987, -3.562884569168091, -0.42595914006233215, 1.4725220203399658, 2.75887131690979, -3.214557647705078, -3.9640679359436035, 2.2615878582000732], [-6.252901077270508, 5.287802696228027, 2.8197755813598633, -3.7941157817840576, -5.727814197540283, 3.6848092079162598, 1.5501115322113037, -6.324021816253662], [-5.048541069030762, 3.4905683994293213, 2.4600346088409424, -2.4655370712280273, -3.9050300121307373, 3.0427732467651367, 0.44797027111053467, -4.564295768737793], [0.23674267530441284, -3.149977207183838, -0.5318273305892944, 2.092005729675293, 1.8747578859329224, -2.8774352073669434, -3.903705596923828, 1.7456707954406738], [-0.27419936656951904, -2.932623863220215, -0.49051931500434875, 0.7385318279266357, 1.485558032989502, -2.937910795211792, -1.114657998085022, 1.7924387454986572], [-3.4099299907684326, 1.2061938047409058, 2.098573923110962, 0.2328559160232544, -1.85067880153656, 1.7248623371124268, -2.5938146114349365, -2.5934832096099854], [-6.052243709564209, 5.178470611572266, 3.1236250400543213, -4.870325565338135, -5.955367088317871, 3.503615617752075, 2.362715244293213, -6.345829010009766], [2.0048351287841797, -3.1305782794952393, -2.1419270038604736, 0.8808276057243347, 1.8673450946807861, -3.721205711364746, -2.7951388359069824, 2.0708200931549072]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 60 of 90; tool time used 68 s of 3600 s]
~~~~

### Step 31: Astra

Pass 24 tests fixed fur-renderer variants 6 and 7.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5946734547615051, -2.9888722896575928, -0.7708576917648315, 2.4758481979370117, 2.0821919441223145, -2.669703245162964, -4.382160186767578, 1.8543797731399536], [-4.942251205444336, 4.09570837020874, 2.3331823348999023, -2.8681321144104004, -4.573301792144775, 3.0466558933258057, 0.877703845500946, -5.114909648895264], [-6.473328113555908, 3.9015235900878906, 3.343071222305298, -3.253154754638672, -4.601656913757324, 4.179504871368408, 0.1485830843448639, -5.750796794891357], [0.47902345657348633, -4.559662818908691, -0.487542062997818, 3.5730013847351074, 2.451817035675049, -3.9516632556915283, -6.146770477294922, 2.2679061889648438], [-0.2731243968009949, -2.7057595252990723, -0.7274776697158813, 0.9468258023262024, 1.3617523908615112, -2.7240967750549316, -1.3365312814712524, 1.6803736686706543], [0.16463088989257812, -2.446979522705078, -1.1481695175170898, 1.1801387071609497, 1.78522789478302, -1.9029091596603394, -4.3593854904174805, 1.1881190538406372], [-4.962217330932617, 3.7711291313171387, 1.8427873849868774, -2.4988763332366943, -4.176468849182129, 3.132065534591675, 0.7279484868049622, -4.713591575622559], [2.0109915733337402, -3.2129123210906982, -2.1465516090393066, 0.6507102847099304, 1.7424981594085693, -4.14227819442749, -2.109189987182617, 2.133978843688965], [0.6935288310050964, -1.5875484943389893, -1.230769157409668, 0.4841681718826294, 0.9581463932991028, -1.5476740598678589, -1.5410422086715698, 0.756846010684967], [-5.052580833435059, 4.364659309387207, 1.974631905555725, -2.730729579925537, -4.542198657989502, 2.929001569747925, 1.085351824760437, -4.975714206695557], [-5.770045280456543, 4.077871322631836, 1.8995912075042725, -2.5948081016540527, -4.317855358123779, 3.417724609375, 1.145353078842163, -4.836706161499023], [0.8726091384887695, -3.3369224071502686, -1.213333010673523, 0.6578933000564575, 1.641700029373169, -3.970357656478882, -1.1858420372009277, 1.9957622289657593], [2.5355818271636963, -1.9931573867797852, -1.8568836450576782, -0.1728493571281433, 1.0030454397201538, -2.3180325031280518, -1.3963510990142822, 0.44012588262557983], [-1.8750522136688232, -0.7782326936721802, 0.11812497675418854, 2.2102456092834473, 0.3006834089756012, -0.3568923771381378, -3.6463823318481445, 0.03008396551012993], [-5.48009729385376, 4.687373638153076, 2.549391269683838, -4.043012619018555, -5.1822075843811035, 3.158643960952759, 1.9446470737457275, -5.622182846069336], [1.989986538887024, -2.682736396789551, -2.0132243633270264, 0.059763722121715546, 1.5284247398376465, -3.5454933643341064, -1.4735592603683472, 1.8788650035858154]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 59 of 90; tool time used 69 s of 3600 s]
~~~~

### Step 32: Astra

Pass 25 tests fixed fur-renderer variants 8 and 9.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.26801598072052, -2.432028293609619, -2.319650411605835, 0.1644071638584137, 2.1215810775756836, -3.3722805976867676, -1.3894803524017334, 2.5359086990356445], [-2.6293349266052246, 2.4828107357025146, 0.7980492115020752, -1.628593921661377, -2.5806384086608887, 1.3501720428466797, 1.0099226236343384, -2.7001752853393555], [-3.0399270057678223, 2.4258978366851807, 0.6826579570770264, -1.6770142316818237, -2.45088267326355, 1.5242571830749512, 1.2114439010620117, -2.6022000312805176], [1.4533745050430298, -3.0553815364837646, -2.492555618286133, 0.4327278137207031, 2.1036550998687744, -4.087326526641846, -2.1171200275421143, 2.6128692626953125], [1.4955986738204956, -2.460462808609009, -2.0411903858184814, 0.6113690733909607, 1.337815284729004, -3.216984748840332, -1.9998493194580078, 1.9476574659347534], [-0.2779855728149414, -0.40470650792121887, -0.8070236444473267, 0.4337107837200165, 0.5353018641471863, -0.7341814637184143, -0.8352543711662292, 0.5212517380714417], [-5.223665237426758, 4.0741071701049805, 2.1242291927337646, -3.907306671142578, -4.76531982421875, 2.7970492839813232, 2.4085898399353027, -4.931965351104736], [1.3211838006973267, -1.7658222913742065, -1.9985225200653076, -0.07505888491868973, 1.2623212337493896, -2.656313419342041, -0.6928425431251526, 1.4926996231079102], [-0.05496779829263687, -2.0749690532684326, -2.350550889968872, 0.1811346411705017, 2.079784631729126, -2.9729747772216797, -1.311072587966919, 2.3361573219299316], [-3.5384440422058105, 3.173856258392334, 1.3303300142288208, -2.431060552597046, -3.3827996253967285, 1.7835266590118408, 1.5754607915878296, -3.4950950145721436], [-3.377861976623535, 2.6738929748535156, 1.1640691757202148, -2.359931230545044, -2.9518089294433594, 1.5987541675567627, 1.8169293403625488, -2.919072151184082], [0.7113271951675415, -2.0742149353027344, -2.022495985031128, 0.07325151562690735, 1.6240379810333252, -2.9199438095092773, -0.986017107963562, 2.056551218032837], [1.4374951124191284, -2.797929286956787, -1.7296959161758423, 0.3534497022628784, 1.6059256792068481, -3.4860079288482666, -1.6869757175445557, 2.1893677711486816], [0.06933876872062683, -1.024385690689087, -1.2234197854995728, 0.4997297525405884, 0.8739703893661499, -1.4093366861343384, -1.0684012174606323, 1.042586326599121], [-4.318540573120117, 3.3353614807128906, 1.3114166259765625, -2.674274444580078, -3.784191370010376, 2.3085415363311768, 1.772160291671753, -3.935419797897339], [2.2751612663269043, -2.5516819953918457, -2.476468801498413, -0.13402196764945984, 1.7160289287567139, -3.5803115367889404, -1.4507393836975098, 1.7155706882476807]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 58 of 90; tool time used 69 s of 3600 s]
~~~~

### Step 33: Astra

Pass 26 tests fixed fur-renderer variants 10 and 11.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.31743231415748596, -1.5706188678741455, -2.0763025283813477, -0.022012993693351746, 1.7066549062728882, -2.3829853534698486, -0.7704445123672485, 1.8665863275527954], [-3.1044018268585205, 2.7228639125823975, 1.0127625465393066, -2.0927720069885254, -2.9091644287109375, 1.394604206085205, 1.599103569984436, -2.8155932426452637], [-3.5006206035614014, 2.5292041301727295, 0.8151428699493408, -1.8551239967346191, -2.6295626163482666, 1.7814805507659912, 1.4133529663085938, -2.7406468391418457], [1.1074140071868896, -2.3735456466674805, -2.249589681625366, 0.05671767517924309, 1.7543458938598633, -3.335662603378296, -1.1805174350738525, 2.1907174587249756], [2.072206735610962, -2.8705639839172363, -2.3918368816375732, 0.14992135763168335, 1.7020909786224365, -3.966198205947876, -1.6955479383468628, 2.188685894012451], [1.8973586559295654, -3.5625391006469727, -2.3978538513183594, 0.677812933921814, 2.783262014389038, -3.396730899810791, -4.4503865242004395, 1.791928768157959], [-6.265695571899414, 5.015496730804443, 2.650475025177002, -4.804370403289795, -5.858512878417969, 3.19555926322937, 3.163769245147705, -5.939494609832764], [1.831807017326355, -2.46580171585083, -2.0428872108459473, 0.33090654015541077, 1.4221004247665405, -3.2402186393737793, -1.9509892463684082, 1.818732500076294], [0.0027388110756874084, -1.007943868637085, -1.783393144607544, -0.3974938690662384, 1.1777263879776, -1.669869303703308, -0.23455804586410522, 0.7884292006492615], [-3.6589999198913574, 3.1339263916015625, 1.2608962059020996, -2.4305856227874756, -3.3360233306884766, 2.0606629848480225, 1.3130847215652466, -3.723876714706421], [-3.2246110439300537, 2.71382474899292, 0.9820080995559692, -1.9737197160720825, -2.677258253097534, 1.606406331062317, 1.2666082382202148, -2.86307692527771], [2.279524326324463, -2.4677577018737793, -2.1867246627807617, 0.22519585490226746, 1.4045308828353882, -3.1623892784118652, -2.0922305583953857, 1.5397976636886597], [2.4651310443878174, -1.9947412014007568, -2.1372427940368652, -0.25272828340530396, 1.5079959630966187, -2.422712564468384, -1.6395328044891357, 0.6503049731254578], [0.17131564021110535, -1.6684166193008423, -1.871883749961853, 0.44673314690589905, 1.5750563144683838, -2.3141558170318604, -1.4151737689971924, 1.7508307695388794], [-5.4836530685424805, 4.144624710083008, 2.21006178855896, -4.152136325836182, -4.978312969207764, 2.9421567916870117, 2.630012035369873, -5.1446709632873535], [1.99339759349823, -2.2910420894622803, -2.4599368572235107, 0.11328551173210144, 1.5769739151000977, -3.2248642444610596, -1.6411774158477783, 1.6604039669036865]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 57 of 90; tool time used 70 s of 3600 s]
~~~~

### Step 34: Astra

Pass 27 tests fixed fur-renderer variants 12 and 13.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7067878842353821, -3.973043441772461, -0.6249575614929199, 1.308417558670044, 2.8390376567840576, -3.9851644039154053, -3.018113136291504, 2.6008810997009277], [-4.405482769012451, 3.780571937561035, 1.6584984064102173, -1.556636095046997, -4.287855625152588, 2.646034002304077, 0.2197915017604828, -4.606346130371094], [-3.9618465900421143, 1.760386347770691, 1.5838183164596558, -0.018010646104812622, -2.5530283451080322, 2.4442946910858154, -1.9440109729766846, -3.3773508071899414], [-0.7412991523742676, -4.124197959899902, 0.47622886300086975, 0.3484041690826416, 2.1345536708831787, -3.911356210708618, -1.3777427673339844, 2.1533751487731934], [-0.004245102405548096, -2.092968463897705, -1.249594807624817, -0.7015911340713501, 0.6268446445465088, -3.130580186843872, 1.778921127319336, 1.053446650505066], [-0.7135806083679199, -1.429240345954895, 0.21489444375038147, 1.799372673034668, 0.8332321047782898, -1.1110275983810425, -2.901461601257324, 0.4832480847835541], [-3.9145290851593018, 3.48073148727417, 1.1080156564712524, -1.6966763734817505, -3.5216243267059326, 2.0031635761260986, 1.0806782245635986, -3.5048584938049316], [0.8115733861923218, -3.900015354156494, -1.5629791021347046, 0.2657025456428528, 2.1995089054107666, -4.791843891143799, -0.966509222984314, 2.7588181495666504], [-0.37455931305885315, -4.7862114906311035, -0.9984893798828125, 1.227864384651184, 3.748737335205078, -4.967837333679199, -3.7914273738861084, 3.2213423252105713], [-5.135737419128418, 3.7901899814605713, 2.1906204223632812, -1.7412728071212769, -4.684226989746094, 3.411670446395874, -0.2862566113471985, -5.393435001373291], [-4.43534517288208, 3.425384998321533, 1.7274054288864136, -1.1781344413757324, -4.002565860748291, 2.6830060482025146, -0.3605792224407196, -4.416694164276123], [1.2165379524230957, -4.5425591468811035, -2.334040880203247, 0.8804723024368286, 3.0294501781463623, -5.607230186462402, -2.812737226486206, 3.4319770336151123], [-0.10654259473085403, -2.2297298908233643, -1.129045009613037, -0.7604513764381409, 0.6048797965049744, -3.2425777912139893, 1.936676025390625, 1.0613882541656494], [-1.1038602590560913, -1.9633020162582397, 0.7694145441055298, 2.551764488220215, 0.7919049859046936, -0.975027859210968, -4.353616714477539, 0.15369926393032074], [-4.016919136047363, 3.056612014770508, 1.8984110355377197, -3.073889970779419, -3.968228816986084, 2.577923536300659, 1.5149511098861694, -4.308320999145508], [1.1034982204437256, -3.778367042541504, -1.6203197240829468, 0.784750759601593, 2.151432514190674, -4.492985725402832, -1.911609172821045, 2.631389617919922]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 56 of 90; tool time used 70 s of 3600 s]
~~~~

### Step 35: Astra

Pass 28 tests fixed fur-renderer variants 14 and 15.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.581865668296814, -4.035321235656738, -0.5276820659637451, 1.7798062562942505, 2.7624082565307617, -3.8380255699157715, -3.6721529960632324, 2.4050960540771484], [-4.412670135498047, 3.9278619289398193, 1.7094601392745972, -1.9214813709259033, -4.376368999481201, 2.6273200511932373, 0.5700278878211975, -4.680854320526123], [-4.719686985015869, 3.011939287185669, 1.4184212684631348, -0.6574528217315674, -3.510180950164795, 2.855734348297119, -0.9703724980354309, -4.116791248321533], [0.6150290369987488, -3.951530933380127, -1.2212371826171875, 0.5607740879058838, 2.350797414779663, -4.563388824462891, -1.6663236618041992, 2.7451040744781494], [0.4145212769508362, -1.9902880191802979, -1.4732922315597534, -0.7097803354263306, 0.715032160282135, -3.137103796005249, 1.5796774625778198, 1.131870150566101], [0.30019611120224, -1.4738951921463013, 0.27073124051094055, -0.4605688452720642, 0.3278435468673706, -1.1129522323608398, -2.1673543453216553, 0.15465998649597168], [-3.609109401702881, 2.410525321960449, 1.0465160608291626, -2.0369699001312256, -3.0307815074920654, 2.1896708011627197, 1.320317268371582, -3.2147321701049805], [1.4150723218917847, -2.7999415397644043, -1.779588222503662, -0.028598129749298096, 1.143463373184204, -3.8073456287384033, -0.1442263424396515, 1.5242854356765747], [0.3352794349193573, -3.3348214626312256, -1.4500600099563599, -0.35767894983291626, 1.6468874216079712, -4.402506351470947, 0.6420145034790039, 2.279534339904785], [-2.745267391204834, 2.3413400650024414, 0.8845080137252808, -0.6964889764785767, -2.5071206092834473, 1.4411215782165527, 0.18293562531471252, -2.548877000808716], [-4.5460124015808105, 3.867729663848877, 1.7844587564468384, -1.9637717008590698, -4.119548797607422, 2.577873945236206, 0.7491901516914368, -4.400667190551758], [0.3467575013637543, -2.574441432952881, -1.3203667402267456, -0.8062278032302856, 0.6646323800086975, -3.720323085784912, 1.868610143661499, 1.035959243774414], [0.4502847194671631, -2.9337754249572754, -1.2905139923095703, -0.5115938782691956, 1.059881329536438, -3.943894624710083, 1.1291300058364868, 1.524204134941101], [-1.1126033067703247, -1.137050747871399, -0.19317668676376343, 0.959358274936676, 0.9284935593605042, -1.1865403652191162, -1.5181142091751099, 0.7747944593429565], [-4.3580403327941895, 3.5329928398132324, 1.0596917867660522, -1.8640648126602173, -3.625575542449951, 2.3350465297698975, 1.2075074911117554, -3.7455174922943115], [1.0203709602355957, -3.6768441200256348, -1.7491517066955566, 0.8400240540504456, 2.242964744567871, -4.422703742980957, -2.23942232131958, 2.731271743774414]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 55 of 90; tool time used 70 s of 3600 s]
~~~~

### Step 36: Astra

Pass 29 returns to the prebuilt full-body series, variants 70 and 71.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_35.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3738003969192505, -0.8515481948852539, -1.9016700983047485, -1.4712729454040527, -0.1428510844707489, -2.1213784217834473, 1.439490795135498, -0.5456826090812683], [-1.580030918121338, -0.4758240878582001, -0.9184290170669556, 1.80491304397583, -0.06698856502771378, -0.12849977612495422, -2.3845536708831787, -0.12262279540300369], [-0.7031964659690857, -0.6747307777404785, -1.2404931783676147, 0.9343880414962769, 0.2580147087574005, -0.7503827214241028, -1.1409074068069458, 0.3919488489627838], [-0.047534145414829254, -1.613947868347168, -1.4414869546890259, -1.2181527614593506, 0.5887836217880249, -2.829470157623291, 2.17857027053833, 1.0017249584197998], [2.5070431232452393, -1.017335295677185, -2.2127974033355713, -1.0778063535690308, 0.30923008918762207, -2.2024664878845215, 0.4187331795692444, -0.48565030097961426], [-0.053637512028217316, 0.010067164897918701, -0.5074302554130554, 0.2296943962574005, -0.6040311455726624, 0.11965283751487732, -0.9363237023353577, -0.7244060635566711], [-3.1036601066589355, 1.2631819248199463, 0.3006165027618408, -1.6858943700790405, -2.1451568603515625, 1.5858842134475708, 1.8156777620315552, -2.161085367202759], [1.650835633277893, -1.894895315170288, -2.0715255737304688, -0.02295038104057312, 0.565248429775238, -3.0113437175750732, -0.4621785879135132, 1.0089497566223145], [0.6248974800109863, -1.7125478982925415, -1.1322050094604492, 1.2728512287139893, 0.9839584231376648, -1.3138178586959839, -3.6734273433685303, 0.5704320669174194], [0.48130708932876587, -1.412678837776184, -0.9189423322677612, 1.477137565612793, 0.5671349167823792, -1.2321442365646362, -3.1956725120544434, 0.6577034592628479], [-0.1456088125705719, -0.7585569620132446, 0.16394367814064026, 0.7083747982978821, -0.11429499834775925, -0.1239299550652504, -3.096567153930664, -0.4536474347114563], [4.300924301147461, -3.162886619567871, -1.5898621082305908, -0.8501995205879211, 1.7267504930496216, -2.4342055320739746, -3.9338419437408447, -0.36878153681755066], [4.307412147521973, -3.471372604370117, -1.6608175039291382, -0.7622007131576538, 1.8413562774658203, -2.6292450428009033, -4.220712661743164, -0.013466347940266132], [2.1533920764923096, -3.676889419555664, -2.3540351390838623, 0.4992775619029999, 2.4784481525421143, -3.960005521774292, -3.651085615158081, 2.2536394596099854], [-0.5628054141998291, -0.20573283731937408, 0.20996227860450745, -1.2062236070632935, -0.7981740236282349, -0.2971910834312439, 1.275619626045227, -0.6133847236633301], [3.1564557552337646, -3.490600824356079, -2.135434865951538, 0.02604997158050537, 2.0149126052856445, -3.2777516841888428, -3.7443394660949707, 1.29671311378479]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 54 of 90; tool time used 70 s of 3600 s]
~~~~

### Step 37: Astra

Pass 30 tests full-body variants 72 and 73.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_36.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9060143232345581, -1.8237113952636719, -0.8084783554077148, 2.1035687923431396, 1.0225504636764526, -1.4180279970169067, -2.8802433013916016, 0.9286909699440002], [-1.1558362245559692, -1.6346429586410522, -0.9523379802703857, 2.657158851623535, 0.6897032856941223, -1.181113600730896, -3.610684633255005, 0.627338707447052], [-0.5627511739730835, -2.1846890449523926, -0.884048581123352, 2.7424099445343018, 1.0066471099853516, -1.7750611305236816, -3.825913906097412, 0.9894412755966187], [-0.17907318472862244, -2.0559945106506348, -0.652956485748291, 1.1365160942077637, 0.9617899060249329, -1.9075877666473389, -1.4859802722930908, 1.1391143798828125], [-1.1059105396270752, -1.175554633140564, -0.3150106370449066, -0.5339924693107605, -0.18270725011825562, -1.2581510543823242, 1.6066749095916748, 0.0007463386282324791], [-1.247715950012207, -1.7439677715301514, -0.9477285146713257, 1.7718461751937866, 1.1541966199874878, -1.4797918796539307, -2.4454457759857178, 1.1721727848052979], [-2.4956958293914795, -0.5359662771224976, 0.5902999639511108, 0.17664313316345215, -0.6652776598930359, 0.4317461848258972, 0.25535687804222107, -0.9337927103042603], [-0.6523101329803467, -0.7390260696411133, -0.8323769569396973, 0.21840861439704895, 0.2404625117778778, -0.7189866900444031, -0.06316664069890976, 0.36613383889198303], [0.9314654469490051, -3.0414235591888428, -2.0272631645202637, 0.36016273498535156, 1.9620469808578491, -3.999126672744751, -1.3779523372650146, 2.4854071140289307], [-2.130254030227661, 0.9315712451934814, -0.37424176931381226, 0.5833495259284973, -1.0201504230499268, 0.9095609784126282, -0.6758100390434265, -0.9795370101928711], [-1.5459173917770386, 0.4530492126941681, -0.6190630197525024, 1.1313860416412354, -0.4414622187614441, 0.2584710419178009, -1.5705772638320923, -0.41180169582366943], [0.919606626033783, -2.6313912868499756, -1.899906039237976, -0.798072874546051, 1.5048484802246094, -4.041956901550293, 1.0036700963974, 2.0321710109710693], [0.01882030814886093, -1.0342525243759155, -1.3810728788375854, -0.8845677971839905, 0.4924420714378357, -2.048440933227539, 1.4793332815170288, 0.790790319442749], [0.6578590869903564, -2.735630750656128, -2.0042507648468018, 0.3478931188583374, 1.8779497146606445, -3.670301675796509, -1.2169955968856812, 2.3767640590667725], [-2.2565577030181885, 1.0451725721359253, 0.2666080892086029, -1.461047887802124, -1.6679006814956665, 1.1336027383804321, 1.527014970779419, -1.7830305099487305], [1.1810580492019653, -1.069944143295288, -2.0237185955047607, -1.221799373626709, 0.4407247006893158, -2.4492788314819336, 1.4167158603668213, 0.3121979534626007]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 53 of 90; tool time used 71 s of 3600 s]
~~~~

### Step 38: Astra

Pass 31 tests full-body variants 74 and 75.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_37.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5263502597808838, -0.9093910455703735, -1.6069179773330688, -0.3179197907447815, 1.0397776365280151, -1.5514928102493286, -0.03430754691362381, 1.053438663482666], [0.6988412737846375, -1.130439281463623, -1.1149590015411377, 0.20757955312728882, 0.7876160740852356, -1.435743808746338, -0.9517379403114319, 0.9334633946418762], [0.48735347390174866, -0.9977566003799438, -1.0476263761520386, 0.4057709574699402, 0.703326404094696, -1.217937707901001, -1.1393849849700928, 0.8044518828392029], [0.261131227016449, -1.2249348163604736, -1.5414186716079712, -0.24253961443901062, 0.931082546710968, -1.8974770307540894, -0.04847285524010658, 1.207897663116455], [0.6850000619888306, -1.2423056364059448, -1.6482893228530884, -0.41742801666259766, 1.169452428817749, -1.8891268968582153, -0.36122259497642517, 0.9058181643486023], [0.10300691425800323, -0.5058914422988892, -0.518937349319458, -0.24972853064537048, 0.1954994797706604, -0.4782286584377289, -0.646743655204773, 0.09286586940288544], [-1.6646538972854614, 0.3256241977214813, 0.6155084371566772, -1.5564159154891968, -1.224913239479065, 0.6332480311393738, 1.6055325269699097, -1.1999168395996094], [0.4934324026107788, -0.9160140752792358, -1.2421914339065552, -0.4909074306488037, 0.6065230369567871, -1.4382117986679077, 0.07155799120664597, 0.6168469190597534], [0.8281429409980774, -3.651111125946045, -1.9040242433547974, 2.0758204460144043, 2.0396511554718018, -4.016824722290039, -4.044354438781738, 2.655230760574341], [-0.3854685127735138, -1.3606024980545044, -0.7258126735687256, 2.1440913677215576, 0.509897768497467, -1.2546530961990356, -3.4474127292633057, 0.6503596305847168], [0.2662532925605774, -2.678063154220581, -0.9204250574111938, 2.5695900917053223, 1.3434712886810303, -2.4031379222869873, -4.305110454559326, 1.43171226978302], [3.195634365081787, -3.132880926132202, -2.662219524383545, 0.036147646605968475, 1.5625859498977661, -4.0571441650390625, -2.451831579208374, 1.6250988245010376], [4.240894794464111, -3.3745832443237305, -2.667806386947632, -0.16902929544448853, 1.9113521575927734, -3.79524302482605, -3.471531867980957, 0.9354953169822693], [-0.41528892517089844, -2.613081455230713, -1.5006818771362305, 2.8743953704833984, 1.4578697681427002, -2.4128880500793457, -4.637149810791016, 1.6961627006530762], [1.0042239427566528, -2.6736156940460205, -1.352196455001831, 1.149303913116455, 1.1297905445098877, -2.979187488555908, -2.157834768295288, 1.5831341743469238], [1.2538589239120483, -4.3299689292907715, -2.0227584838867188, 1.1109421253204346, 2.8023061752319336, -4.935446739196777, -3.6091504096984863, 3.199352741241455]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 52 of 90; tool time used 71 s of 3600 s]
~~~~

### Step 39: Astra

Pass 32 tests full-body variants 76 and 77.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_38.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.1311568319797516, -2.5388379096984863, -1.3044183254241943, 1.5879442691802979, 0.9479303956031799, -2.8073418140411377, -2.218247413635254, 1.5072542428970337], [-1.7479056119918823, 0.08248429000377655, -0.6530712842941284, 1.357349157333374, -0.47775158286094666, 0.34476238489151, -1.652492642402649, -0.5149620771408081], [-1.400545358657837, -0.5252151489257812, -0.9675995111465454, 1.4553909301757812, 0.1941065490245819, -0.29590079188346863, -1.9371923208236694, 0.13087424635887146], [1.3906241655349731, -2.5199460983276367, -1.8183131217956543, 0.23205572366714478, 1.3816676139831543, -3.4566049575805664, -0.9404038786888123, 1.8368936777114868], [0.4084725081920624, -0.6310607194900513, -1.4539575576782227, -1.146815299987793, -0.06346023827791214, -1.7313052415847778, 1.6604045629501343, -0.05807560309767723], [-2.467064380645752, 1.8424711227416992, 0.2643756568431854, -0.4266820549964905, -2.238879680633545, 1.7688441276550293, -0.2667531371116638, -2.5985701084136963], [-2.1763432025909424, 0.6399542093276978, -0.16260409355163574, -1.2221232652664185, -1.3361467123031616, 0.6566254496574402, 1.6189619302749634, -1.1813178062438965], [1.2635443210601807, -1.458817481994629, -1.6575669050216675, -0.2287585735321045, 0.2785525918006897, -2.4040939807891846, -0.035765234380960464, 0.7064101696014404], [1.2296066284179688, -2.6080429553985596, -1.5328171253204346, 0.8630720973014832, 1.80929696559906, -2.502347469329834, -3.3989181518554688, 1.417088270187378], [-0.47347211837768555, -0.06599973887205124, -0.11292515695095062, 0.6783782839775085, -0.4288617968559265, -0.06138136237859726, -2.3966150283813477, -0.6228379607200623], [-0.28623396158218384, -0.32907378673553467, 0.7519454956054688, -0.19247427582740784, -0.4858280122280121, 0.27131086587905884, -2.5776469707489014, -1.0429149866104126], [2.5277397632598877, -3.6892755031585693, -2.0200793743133545, 0.6416507363319397, 2.2858996391296387, -3.2474803924560547, -4.624749660491943, 1.5080642700195312], [3.2633845806121826, -2.3679099082946777, -1.7342462539672852, -0.4895694851875305, 1.162231683731079, -2.5662577152252197, -2.1520771980285645, 0.3787304759025574], [1.6849225759506226, -3.0173380374908447, -1.606244444847107, 0.6942535042762756, 1.858961582183838, -2.8572731018066406, -3.6081595420837402, 1.6180014610290527], [-0.7525071501731873, 0.6831480264663696, 0.6639912128448486, -1.2213433980941772, -1.2408814430236816, 0.7853749394416809, 0.2962057292461395, -1.561240792274475], [3.8273048400878906, -3.645951747894287, -2.0602362155914307, -0.43106013536453247, 2.200882911682129, -3.1508350372314453, -4.148329734802246, 0.6561539173126221]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 51 of 90; tool time used 71 s of 3600 s]
~~~~

### Step 40: Astra

Pass 33 tests full-body variants 78 and 79.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_39.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.49230051040649414, -0.44092410802841187, -0.8955262899398804, -0.08245477825403214, -0.09298238903284073, -0.5306169390678406, 0.30631929636001587, -0.04867853596806526], [-1.027716875076294, -1.9068315029144287, -0.7374638319015503, 2.4308862686157227, 0.8624992370605469, -1.4291503429412842, -3.0667929649353027, 0.7687275409698486], [-0.8298724889755249, -2.1186091899871826, -0.8062804937362671, 2.6526901721954346, 0.9892693758010864, -1.6082762479782104, -3.5248568058013916, 0.8822047710418701], [-0.6176578402519226, -1.2967129945755005, -0.7091506719589233, 0.39656922221183777, 0.521251916885376, -1.2370549440383911, -0.20535457134246826, 0.7336869835853577], [-1.4435579776763916, -0.34794557094573975, -0.22294072806835175, -0.7750242948532104, -0.6979266405105591, -0.28898701071739197, 1.5726386308670044, -0.6315786242485046], [-0.9426250457763672, -1.93604576587677, -0.9026402235031128, 1.7758350372314453, 1.279650330543518, -1.7108721733093262, -2.6322200298309326, 1.2939294576644897], [-2.870105743408203, -1.1180464029312134, 0.6986250877380371, -0.6702248454093933, -0.5802372097969055, -0.4421361982822418, 1.7639862298965454, -0.5876143574714661], [-1.2055959701538086, -0.46945521235466003, -0.629652738571167, 0.013219863176345825, -0.017944417893886566, -0.3576792776584625, 0.28326481580734253, 0.10096395015716553], [0.9244624376296997, -2.3058063983917236, -1.5977652072906494, 0.8745961785316467, 1.044784426689148, -2.8525829315185547, -1.6271717548370361, 1.5153552293777466], [-0.705691933631897, -0.8181012868881226, -1.1311428546905518, 1.4452635049819946, 0.4108884632587433, -0.8386719226837158, -2.0981924533843994, 0.44331711530685425], [-0.7191112637519836, -0.5917681455612183, -1.097857117652893, 0.6275906562805176, 0.26224106550216675, -0.7576816082000732, -0.7185351848602295, 0.3739219605922699], [0.11366350203752518, -0.8598288297653198, -1.4976658821105957, -1.1946452856063843, 0.27656611800193787, -2.0686771869659424, 1.844118356704712, 0.4688079357147217], [1.6288325786590576, -1.6632565259933472, -2.2169599533081055, -0.9560814499855042, 1.0356980562210083, -3.050304651260376, 0.8485721349716187, 0.9917124509811401], [0.3951888382434845, -2.551931381225586, -1.8174065351486206, -0.21009773015975952, 1.802445888519287, -3.5613911151885986, -0.33372536301612854, 2.3742828369140625], [-2.375145435333252, 1.000878930091858, -0.020789846777915955, -0.9123906493186951, -1.4026421308517456, 1.2174381017684937, 1.0546793937683105, -1.4776890277862549], [0.4493773281574249, -1.4737402200698853, -1.7637922763824463, -1.1711772680282593, 0.6484840512275696, -2.8169057369232178, 1.8212099075317383, 0.8940931558609009]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 50 of 90; tool time used 71 s of 3600 s]
~~~~

### Step 41: Astra

Pass 34 tests full-body variants 80 and 81.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_40.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3835858404636383, -3.119068145751953, -2.5193748474121094, 0.24789538979530334, 2.654552459716797, -4.063130855560303, -2.080427646636963, 3.0446109771728516], [0.3454333245754242, -0.6985058784484863, -0.8891347646713257, 0.21660587191581726, 0.49480053782463074, -0.9596044421195984, -0.738072395324707, 0.6215289831161499], [0.8611922860145569, -2.22951340675354, -2.0244340896606445, 0.574425458908081, 1.59481680393219, -2.927084445953369, -1.8857558965682983, 2.0077645778656006], [0.4469519257545471, -1.5246165990829468, -1.7504968643188477, -0.03921236842870712, 1.2090815305709839, -2.3001184463500977, -0.4096229076385498, 1.6124122142791748], [0.8139956593513489, -1.3555686473846436, -1.6305210590362549, -0.4276353120803833, 0.8802204728126526, -2.2381327152252197, 0.14222824573516846, 1.1643179655075073], [-0.7674588561058044, 0.039676375687122345, -0.49303531646728516, -0.2852124869823456, -0.12259731441736221, -0.027921617031097412, -0.1070890799164772, -0.17563632130622864], [-3.179940938949585, 1.3225866556167603, 1.0211445093154907, -2.621389627456665, -2.4206337928771973, 1.2505898475646973, 2.6693501472473145, -2.2163569927215576], [-0.4496600031852722, -0.15630240738391876, -0.7072254419326782, -0.8457338809967041, -0.2686561048030853, -0.6983627676963806, 1.0708547830581665, 0.06840065121650696], [1.067737102508545, -4.298128128051758, -2.015859603881836, 1.6161338090896606, 2.581667423248291, -4.847829341888428, -3.9761881828308105, 3.118629217147827], [-1.1148213148117065, -0.15868157148361206, -0.49877503514289856, 1.740772008895874, -0.35370275378227234, -0.2581065893173218, -2.8443753719329834, -0.1928621083498001], [-1.0147169828414917, -0.43780845403671265, -0.3507624566555023, 1.8536651134490967, -0.19025257229804993, -0.3507651090621948, -3.1656062602996826, -0.1029246598482132], [1.5620893239974976, -3.7646257877349854, -2.03360652923584, 2.106377601623535, 1.979379415512085, -3.9322006702423096, -4.706667900085449, 2.4269254207611084], [1.9259599447250366, -2.576504707336426, -2.22636342048645, -0.04494505375623703, 1.2587292194366455, -3.694086790084839, -0.828752338886261, 1.491997241973877], [0.7757712602615356, -3.783944606781006, -2.2483654022216797, 2.148606061935425, 2.22119402885437, -4.2302398681640625, -4.302184104919434, 2.8705406188964844], [-1.2385183572769165, -0.520637035369873, 0.1707869917154312, -0.018086113035678864, -0.5055298209190369, 0.06054508686065674, -0.13641521334648132, -0.4766368269920349], [1.3139346837997437, -4.235634803771973, -2.03409743309021, 1.5478004217147827, 2.4383983612060547, -4.850010395050049, -3.881483316421509, 3.0579471588134766]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 49 of 90; tool time used 72 s of 3600 s]
~~~~

### Step 42: Astra

Pass 35 tests full-body variants 82 and 83.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_41.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6689722537994385, -1.4800491333007812, -2.638869285583496, -1.3153448104858398, 0.45218271017074585, -3.1147665977478027, 0.9303807020187378, 0.04809089004993439], [-2.6740684509277344, 0.7899895906448364, -0.6112431287765503, 1.0706069469451904, -1.0047067403793335, 1.1734983921051025, -1.3892860412597656, -1.1380523443222046], [-0.4155542254447937, -1.1005480289459229, -1.3096027374267578, 1.19573175907135, 0.5263106822967529, -1.1670730113983154, -1.6485974788665771, 0.7031775712966919], [0.22382061183452606, -1.7339098453521729, -1.5047506093978882, -0.9893725514411926, 0.7747578620910645, -2.9145703315734863, 1.7572312355041504, 1.192505955696106], [1.4653278589248657, -0.8880162239074707, -1.997169852256775, -1.1769187450408936, 0.11734408885240555, -2.1976981163024902, 1.1958205699920654, -0.1814030259847641], [-1.8046624660491943, 1.2300245761871338, 0.11601218581199646, -0.14916124939918518, -1.6254799365997314, 1.2030607461929321, -0.1976696252822876, -1.7061939239501953], [-2.4336841106414795, 0.6559317111968994, 0.034818097949028015, -1.8714967966079712, -1.6879780292510986, 0.5004759430885315, 2.4512290954589844, -1.444499135017395], [2.42499041557312, -1.899296522140503, -2.2733707427978516, -0.2475511133670807, 0.616014301776886, -2.9989144802093506, -0.886735200881958, 0.8048290610313416], [0.9793001413345337, -1.8293956518173218, -0.9079209566116333, 0.889703094959259, 1.0162700414657593, -1.471895694732666, -3.2031056880950928, 0.720336377620697], [0.47427573800086975, -1.2715665102005005, -0.38115501403808594, 0.7881340384483337, 0.4380452334880829, -0.7311077117919922, -3.328760862350464, -0.0750918835401535], [1.0009187459945679, -1.5397619009017944, -0.6714566946029663, 0.9825988411903381, 0.6129702925682068, -1.2791324853897095, -3.156491994857788, 0.5250869989395142], [4.674748420715332, -3.464323043823242, -1.671773910522461, -0.8409072160720825, 1.7971460819244385, -2.722860336303711, -4.322146892547607, -0.2548731565475464], [4.459630966186523, -3.889542818069458, -2.078953742980957, -0.5874683260917664, 2.1975650787353516, -3.2349860668182373, -4.54649019241333, 0.426230788230896], [1.940711259841919, -3.1056413650512695, -1.7378894090652466, 0.34248632192611694, 2.045997381210327, -3.0602622032165527, -3.441652297973633, 1.5920443534851074], [1.0019422769546509, -0.5695123672485352, -0.00635296106338501, -0.7261458039283752, -0.26095151901245117, -0.252905011177063, -0.9884160757064819, -0.7407458424568176], [3.425102949142456, -3.5237302780151367, -2.2408406734466553, -0.2249794602394104, 2.151376485824585, -3.3807365894317627, -3.6032862663269043, 1.1521012783050537]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 72 s of 3600 s]
~~~~

### Step 43: Astra

Pass 36 tests full-body variants 84 and 85.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_42.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7257751226425171, -2.1566922664642334, -0.87186598777771, 2.279630184173584, 1.1403498649597168, -1.8268383741378784, -3.0971150398254395, 1.1401255130767822], [-1.2416454553604126, -1.8228849172592163, -0.9310239553451538, 2.7217586040496826, 0.8622234463691711, -1.4066271781921387, -3.5698437690734863, 0.7757703065872192], [-1.262377381324768, -2.0959978103637695, -0.6688177585601807, 2.9342751502990723, 0.9543210864067078, -1.4399749040603638, -3.851304054260254, 0.7695860862731934], [-0.4576873779296875, -1.715360403060913, -0.779956579208374, 1.3074331283569336, 0.966060221195221, -1.5313591957092285, -1.7348862886428833, 1.0382270812988281], [-1.4753693342208862, -1.2132717370986938, -0.2456439733505249, -0.6320096254348755, -0.21005213260650635, -1.283227801322937, 1.8209832906723022, -0.001983855850994587], [-0.9916682243347168, -2.175814390182495, -0.9458954334259033, 2.1082420349121094, 1.3389909267425537, -1.91228187084198, -2.9632809162139893, 1.3412350416183472], [-3.750497817993164, -0.5701093673706055, 0.9131125211715698, -0.17675471305847168, -0.9166200160980225, 0.7646087408065796, 0.9201226830482483, -1.2291624546051025], [-0.6068452000617981, -0.987017035484314, -0.7418376207351685, 0.47356000542640686, 0.424805611371994, -0.8518937230110168, -0.4335838556289673, 0.5176469683647156], [0.7559886574745178, -2.9582788944244385, -1.8729509115219116, 0.7249112129211426, 1.907693862915039, -3.7250027656555176, -1.8109387159347534, 2.327584981918335], [-2.419837713241577, 1.2633546590805054, -0.1252998560667038, 0.21313250064849854, -1.3377822637557983, 1.2346616983413696, -0.39924290776252747, -1.3709945678710938], [-2.5810446739196777, 1.647384762763977, -0.04077380150556564, 0.1100514680147171, -1.5615627765655518, 1.2566133737564087, -0.2833728790283203, -1.5294512510299683], [0.8573818802833557, -2.9855034351348877, -2.0208241939544678, -0.36176377534866333, 1.951799988746643, -4.221651077270508, -0.07222169637680054, 2.539156913757324], [0.6326407194137573, -1.255524754524231, -1.7177976369857788, -0.49354350566864014, 0.8655795454978943, -2.2797844409942627, 0.5686501264572144, 1.059993863105774], [0.5977650284767151, -2.900730609893799, -2.150050163269043, -0.28536465764045715, 2.1191625595092773, -4.103982925415039, -0.41244933009147644, 2.6659812927246094], [-2.2453231811523438, 0.9193413257598877, 0.03517399728298187, -0.9680246710777283, -1.3701399564743042, 1.1004148721694946, 1.1067066192626953, -1.4213404655456543], [1.1420015096664429, -1.1142252683639526, -2.0494349002838135, -1.268546223640442, 0.4701998233795166, -2.525550127029419, 1.46592378616333, 0.3259424865245819]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 72 s of 3600 s]
~~~~

### Step 44: Astra

Pass 37 completes the prebuilt full-body series.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_43.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.38190367817878723, -1.5826973915100098, -1.9520747661590576, -0.31116682291030884, 1.5218799114227295, -2.3344500064849854, -0.5683853030204773, 1.4037675857543945], [1.0368070602416992, -1.5833711624145508, -1.5454057455062866, 0.27334296703338623, 1.0339945554733276, -2.097306251525879, -1.2889074087142944, 1.293554425239563], [-0.3895035982131958, -0.095232293009758, -0.6423720121383667, -0.42798513174057007, -0.14045614004135132, -0.5669173002243042, 0.6531973481178284, 0.19291728734970093], [1.1311745643615723, -2.7641749382019043, -1.956275463104248, 0.20574608445167542, 1.7791115045547485, -3.5825352668762207, -1.5510903596878052, 2.394097089767456], [0.4688321053981781, -0.5319637656211853, -1.0713481903076172, -0.7778086066246033, 0.24776223301887512, -1.030726671218872, 0.44495365023612976, 0.00018673203885555267], [-0.49384230375289917, -0.5979098081588745, -0.8309811353683472, -0.22550827264785767, 0.42433634400367737, -0.7004045248031616, -0.517632246017456, 0.3505327105522156], [-3.393078327178955, 1.4283159971237183, 1.3433417081832886, -2.782134532928467, -2.5688159465789795, 1.5588303804397583, 2.5453922748565674, -2.5234806537628174], [0.9889650344848633, -1.287935495376587, -1.4541536569595337, -0.4973489046096802, 0.7859345078468323, -1.9125868082046509, -0.07170102000236511, 0.8405314683914185], [1.4816668033599854, -3.5386459827423096, -2.3360838890075684, 1.7579175233840942, 1.9223047494888306, -4.142274379730225, -4.019904613494873, 2.6415481567382812], [-0.09747245162725449, -2.159400463104248, -1.0128834247589111, 2.531280040740967, 1.0056782960891724, -1.9932841062545776, -4.073462009429932, 1.2009241580963135], [0.7352772951126099, -2.473769187927246, -1.441550850868225, 1.7148100137710571, 1.3552165031433105, -2.688009738922119, -3.227726459503174, 1.6533666849136353], [3.7862746715545654, -3.0183627605438232, -2.6458799839019775, -0.3338529169559479, 1.5104525089263916, -3.836374282836914, -2.427330255508423, 1.0810519456863403], [3.6897051334381104, -3.397287368774414, -2.629102945327759, -0.05353885143995285, 1.7931386232376099, -3.985968828201294, -2.994581460952759, 1.4847543239593506], [0.020348146557807922, -3.4755749702453613, -1.8453112840652466, 2.5155189037323, 2.1173057556152344, -3.563664436340332, -4.320560455322266, 2.4682505130767822], [0.2124820053577423, -1.4165019989013672, -1.1697717905044556, 0.4706086218357086, 0.465683251619339, -1.7985607385635376, -0.8414709568023682, 1.026456594467163], [1.1407841444015503, -3.839829444885254, -1.923089623451233, 1.4242697954177856, 2.25293231010437, -4.364351272583008, -3.610264301300049, 2.850156307220459]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 72 s of 3600 s]
~~~~

### Step 45: Astra

Pass 38 tests the larger-framing fur variants 16 and 17.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.22768276929855347, -4.598473072052002, -2.197948455810547, 1.212788462638855, 3.6259820461273193, -5.339062690734863, -3.707988977432251, 3.6372900009155273], [-3.6318283081054688, 3.519432783126831, 1.9124234914779663, -2.4276490211486816, -3.9160397052764893, 2.252985715866089, 0.6705576181411743, -4.318550109863281], [-2.3811848163604736, 1.9278093576431274, 0.07322630286216736, -0.10051097720861435, -1.7360283136367798, 1.096557378768921, -0.17172309756278992, -1.7484002113342285], [0.9098621606826782, -4.148040771484375, -1.8947336673736572, 0.24977260828018188, 2.7340643405914307, -5.0280303955078125, -1.7635726928710938, 3.252431869506836], [2.1603729724884033, -2.1624016761779785, -2.4876787662506104, -0.4980490207672119, 1.2623262405395508, -3.558375120162964, -0.1269122064113617, 1.4306731224060059], [0.08300323039293289, -2.1487982273101807, -1.6108930110931396, 1.4591721296310425, 1.7243446111679077, -2.5560524463653564, -2.7728681564331055, 1.6405479907989502], [-3.4440619945526123, 3.081406831741333, 1.4877160787582397, -2.5473499298095703, -3.4444119930267334, 2.0430195331573486, 1.216201663017273, -3.7919087409973145], [0.7790675759315491, -3.9934000968933105, -1.2854622602462769, 0.563750684261322, 2.132280111312866, -4.652139663696289, -1.1902575492858887, 2.537672281265259], [0.3271564543247223, -4.618104457855225, -2.1845991611480713, 0.9152919054031372, 3.710458993911743, -5.3699541091918945, -3.3893606662750244, 3.629901170730591], [-3.527036190032959, 3.4695279598236084, 1.5107308626174927, -2.00373911857605, -3.7261435985565186, 2.077889919281006, 0.7207471132278442, -4.032663345336914], [-4.84048318862915, 4.070089340209961, 2.320988655090332, -2.695894241333008, -4.461854457855225, 2.985055446624756, 0.7379185557365417, -5.1061601638793945], [0.7985924482345581, -4.167444705963135, -1.7085440158843994, 0.5414505004882812, 2.8160994052886963, -4.884114742279053, -2.2321648597717285, 3.1321866512298584], [0.03324439376592636, -2.3089513778686523, -1.2610968351364136, -0.5662855505943298, 1.02413809299469, -3.2569234371185303, 1.203833818435669, 1.6155197620391846], [-0.13706102967262268, -1.5132075548171997, -0.5603065490722656, 1.4103385210037231, 1.1754074096679688, -1.3714457750320435, -2.6509881019592285, 0.8027366399765015], [-3.865623712539673, 3.396578311920166, 1.8654524087905884, -2.9483251571655273, -3.938322067260742, 2.263789653778076, 1.5594260692596436, -4.193947792053223], [2.275087594985962, -3.3192267417907715, -2.5344760417938232, -0.04347272962331772, 1.8836864233016968, -4.6900835037231445, -0.988862931728363, 2.225233554840088]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 46: Astra

Pass 39 tests fur variants 18 and 19.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.037050001323223114, -4.901846408843994, -1.0191514492034912, 1.4281566143035889, 3.2783865928649902, -5.108734130859375, -3.59567928314209, 3.2190964221954346], [-2.9814374446868896, 2.6440088748931885, 1.1005815267562866, -1.1425838470458984, -3.045361280441284, 1.9240995645523071, -0.025954723358154297, -3.3606784343719482], [-3.1178581714630127, 2.415465831756592, 0.6065086126327515, -0.6012516021728516, -2.3645126819610596, 1.660416841506958, -0.12727251648902893, -2.5930962562561035], [1.0653859376907349, -4.435335636138916, -2.1759393215179443, 0.3086462616920471, 3.0185317993164062, -5.406692981719971, -2.0713398456573486, 3.516289710998535], [1.2773464918136597, -2.0231692790985107, -2.1361701488494873, -0.32385292649269104, 1.1716324090957642, -3.3265912532806396, 0.2525732219219208, 1.5598565340042114], [1.245460867881775, -2.335378408432007, -0.43937593698501587, -0.24587780237197876, 1.3096375465393066, -1.726165771484375, -3.6145193576812744, 0.3423939347267151], [-3.7725863456726074, 3.0736513137817383, 0.877881646156311, -1.300668478012085, -3.3370909690856934, 2.3797919750213623, 0.2733352780342102, -3.733456611633301], [-0.3871277868747711, -2.3481130599975586, -0.7474000453948975, -0.6788005828857422, 0.5532283782958984, -3.0254967212677, 1.7187740802764893, 1.0269511938095093], [2.112853765487671, -2.9929330348968506, -2.867845058441162, -0.26861509680747986, 2.103292942047119, -4.32973575592041, -1.1319812536239624, 2.245750904083252], [-2.363790512084961, 2.464444875717163, 1.0113866329193115, -1.3920338153839111, -2.597435712814331, 1.3502390384674072, 0.5518568158149719, -2.762922763824463], [-2.9418492317199707, 2.5920586585998535, 0.5994046926498413, -0.9349705576896667, -2.4701945781707764, 1.5263586044311523, 0.47491222620010376, -2.5886263847351074], [1.0949527025222778, -2.095677137374878, -1.628567099571228, -0.47252047061920166, 0.8711321353912354, -3.167813539505005, 0.5742262601852417, 1.3043133020401], [4.818014621734619, -3.2980120182037354, -3.4026010036468506, -0.7900786399841309, 2.0081818103790283, -4.314791679382324, -2.307394027709961, 0.8264972567558289], [0.17748093605041504, -2.623337745666504, -1.5551042556762695, 1.7972832918167114, 1.8782577514648438, -2.9692533016204834, -3.2942214012145996, 1.853863000869751], [-2.6352016925811768, 2.4404635429382324, 0.9248473644256592, -1.7165889739990234, -2.554351806640625, 1.6601228713989258, 0.7219194769859314, -3.05808687210083], [2.1446897983551025, -3.6518447399139404, -2.5578672885894775, 0.2996271252632141, 2.1139864921569824, -5.005200386047363, -1.5024030208587646, 2.5749666690826416]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 47: Astra

Pass 40 tests fur variants 20 and 21.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7447640895843506, -3.0740556716918945, -0.8331766128540039, 1.6088056564331055, 2.483624219894409, -2.903764009475708, -3.7132251262664795, 2.21048903465271], [-5.810513973236084, 5.020441055297852, 2.579166889190674, -3.9454593658447266, -5.53198766708374, 3.310342311859131, 1.9639770984649658, -5.929376125335693], [-6.02601432800293, 4.295768737792969, 2.5494539737701416, -3.0174646377563477, -4.793550491333008, 3.940682888031006, 0.46378761529922485, -5.79970645904541], [-0.22009658813476562, -3.906712532043457, -0.2253582775592804, 3.073535203933716, 2.3662374019622803, -2.9816057682037354, -5.592498302459717, 1.908146619796753], [0.24434718489646912, -3.982381820678711, -0.8970551490783691, 1.0696284770965576, 1.907203197479248, -4.374322891235352, -1.7907298803329468, 2.4878733158111572], [-2.35581636428833, 1.0509817600250244, 0.4537481963634491, 0.6100949645042419, -1.2424925565719604, 0.9705170392990112, -1.4014928340911865, -1.321123480796814], [-5.685509204864502, 4.751827716827393, 2.5620052814483643, -4.187769412994385, -5.494946002960205, 3.2483344078063965, 2.2425715923309326, -5.833945274353027], [1.6600444316864014, -2.945373296737671, -1.8385992050170898, 0.4967024028301239, 1.795905351638794, -3.584482431411743, -1.986621379852295, 2.1470015048980713], [-0.43079155683517456, -3.449212074279785, -0.6278784275054932, 1.325177788734436, 2.6545157432556152, -3.1711933612823486, -3.8317806720733643, 2.334296941757202], [-7.690406322479248, 5.863714218139648, 4.66267728805542, -6.123808860778809, -7.325906753540039, 5.309837818145752, 1.5793598890304565, -8.74113941192627], [-5.5266008377075195, 4.760623931884766, 2.304964780807495, -3.2048070430755615, -5.016852378845215, 3.2350313663482666, 1.2712070941925049, -5.541688919067383], [0.18972446024417877, -4.241755962371826, -0.9145647287368774, 2.139920949935913, 2.8669049739837646, -4.017545700073242, -4.63966703414917, 2.662681818008423], [0.30048811435699463, -3.469754695892334, -0.9952256679534912, 1.0732542276382446, 1.8144360780715942, -3.8042657375335693, -1.8586993217468262, 2.3096811771392822], [-2.433708429336548, 0.6162742376327515, 1.3839335441589355, 0.5651682615280151, -1.1844788789749146, 1.156270980834961, -2.4209024906158447, -1.7929807901382446], [-7.617448806762695, 6.211498260498047, 3.0000665187835693, -4.8502912521362305, -6.854532241821289, 4.287923812866211, 2.550793170928955, -7.312530994415283], [1.6400901079177856, -3.984931468963623, -2.004279851913452, 1.308575987815857, 2.3264989852905273, -4.636378288269043, -3.208400249481201, 2.807924747467041]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 48: Astra

Pass 41 tests fur variants 22 and 23.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8030769228935242, -2.1760094165802, -0.7716382741928101, 1.4471408128738403, 1.721044898033142, -2.0377109050750732, -2.875577688217163, 1.6215136051177979], [-5.948012351989746, 5.122890949249268, 2.67484974861145, -4.055077075958252, -5.692205429077148, 3.3302643299102783, 2.1462090015411377, -5.978654861450195], [-6.531439781188965, 4.405128002166748, 3.462249755859375, -3.98007869720459, -5.121163368225098, 4.289837837219238, 0.7343013286590576, -6.308675765991211], [0.5666271448135376, -4.252954006195068, -0.8991446495056152, 3.222478151321411, 2.310304641723633, -3.8209314346313477, -5.649446964263916, 2.284345865249634], [-0.11319641023874283, -3.7111728191375732, -0.6058788299560547, 0.4989398717880249, 1.855326533317566, -4.096292972564697, -0.7694064378738403, 2.3319952487945557], [0.10596909373998642, -1.607835292816162, 0.12588632106781006, -0.2410479485988617, 0.8373785018920898, -0.8749868273735046, -3.2647926807403564, 0.11426200717687607], [-7.0810370445251465, 6.227327823638916, 3.6547117233276367, -5.582164764404297, -7.151167869567871, 4.256990432739258, 2.328115463256836, -7.761772632598877], [1.3586210012435913, -2.90374755859375, -1.872137427330017, 0.3814827501773834, 1.548668622970581, -3.930985689163208, -1.0836381912231445, 2.121762275695801], [0.8887333869934082, -1.7487752437591553, -1.6107491254806519, 0.1367059051990509, 1.2508172988891602, -2.068701982498169, -1.3219295740127563, 1.186894178390503], [-5.659444808959961, 4.699658393859863, 2.6356923580169678, -3.9695510864257812, -5.356380939483643, 3.3769607543945312, 1.837350845336914, -5.822547912597656], [-5.7788567543029785, 4.761638164520264, 2.3463892936706543, -3.2573037147521973, -5.051197052001953, 3.416810989379883, 1.2642674446105957, -5.608367919921875], [1.0700472593307495, -3.1983890533447266, -1.6342576742172241, 0.9373736381530762, 1.561065673828125, -3.9049956798553467, -1.7859786748886108, 2.2114181518554688], [3.2274739742279053, -2.761406421661377, -2.567746877670288, -0.2266918420791626, 1.5357292890548706, -3.5972023010253906, -1.9278109073638916, 1.2338312864303589], [-0.9955902099609375, -1.424798846244812, -1.2151578664779663, 1.7072415351867676, 1.2199739217758179, -1.4227094650268555, -2.8956828117370605, 1.1628262996673584], [-6.60673189163208, 5.052857875823975, 3.1601662635803223, -5.206259727478027, -6.223939895629883, 3.472761392593384, 3.3614165782928467, -6.189050197601318], [1.8862570524215698, -2.852231979370117, -2.064363718032837, 0.3623043894767761, 1.6337851285934448, -3.7369048595428467, -1.7571706771850586, 2.042884349822998]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 49: Astra

Pass 42 tests fur variants 24 and 25.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.023579411208629608, -2.5735058784484863, -2.694122552871704, 0.2541051506996155, 2.587247610092163, -3.571728229522705, -1.8149276971817017, 2.710397481918335], [-2.9784350395202637, 2.7968790531158447, 1.2829078435897827, -2.389070510864258, -3.0590295791625977, 1.5216282606124878, 1.4569250345230103, -3.1748290061950684], [-2.927499532699585, 2.4572784900665283, 0.8256022930145264, -1.8251979351043701, -2.545224189758301, 1.3457494974136353, 1.3965281248092651, -2.520568370819092], [1.3056625127792358, -3.450530529022217, -2.6852924823760986, 0.47233790159225464, 2.566786766052246, -4.560817241668701, -2.367377281188965, 2.9961304664611816], [1.9968818426132202, -2.5459961891174316, -1.9881336688995361, 0.20595714449882507, 1.269446611404419, -3.3324928283691406, -1.7299593687057495, 1.8384878635406494], [-0.44535958766937256, -0.14675702154636383, -0.6781448125839233, -0.1497122347354889, 0.2597014307975769, -0.5187191367149353, 0.11195956915616989, 0.3919457197189331], [-3.4982597827911377, 2.8933005332946777, 1.018549919128418, -2.1142871379852295, -3.1202926635742188, 1.8289188146591187, 1.3589669466018677, -3.233497142791748], [1.6553560495376587, -2.1875815391540527, -2.3200442790985107, 0.16394591331481934, 1.4941201210021973, -3.131228446960449, -1.414960503578186, 1.766644835472107], [0.06148560345172882, -2.8252382278442383, -2.717132568359375, 0.26529747247695923, 2.7321155071258545, -3.844625949859619, -2.005002021789551, 2.8808400630950928], [-3.682965040206909, 3.129565477371216, 1.6575250625610352, -3.0145962238311768, -3.6427817344665527, 1.8417338132858276, 2.066927194595337, -3.6264848709106445], [-3.7924399375915527, 3.3901069164276123, 1.3921548128128052, -2.641573667526245, -3.5384719371795654, 1.7976127862930298, 1.7711395025253296, -3.62176251411438], [0.7397483587265015, -2.1580402851104736, -2.21126389503479, 0.2283087968826294, 1.7678042650222778, -3.0320637226104736, -1.3041900396347046, 2.1066553592681885], [1.983446717262268, -2.5979666709899902, -2.0609731674194336, 0.3016332983970642, 1.444075107574463, -3.3096773624420166, -1.9546310901641846, 1.8465487957000732], [-0.03383596986532211, -0.5347263813018799, -0.8961120843887329, 0.1023804098367691, 0.6379914879798889, -0.9141619205474854, -0.42436325550079346, 0.6532249450683594], [-4.337640762329102, 3.635781764984131, 2.1858325004577637, -3.784318447113037, -4.501375198364258, 2.3449974060058594, 2.304748058319092, -4.536166667938232], [1.7249759435653687, -2.429330825805664, -2.1442692279815674, 0.10421200841665268, 1.6234958171844482, -3.257747173309326, -1.429978370666504, 1.875640630722046]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 50: Astra

Pass 43 tests fur variants 26 and 27.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.08588776737451553, -2.463456869125366, -2.495837688446045, 0.09823110699653625, 2.3159430027008057, -3.4620471000671387, -1.436040997505188, 2.640305519104004], [-3.445082902908325, 2.959524393081665, 1.2475165128707886, -2.469231128692627, -3.2626192569732666, 1.5512453317642212, 1.8711762428283691, -3.1490495204925537], [-3.3558318614959717, 2.6596481800079346, 0.9698120355606079, -2.035480260848999, -2.785191297531128, 1.7379618883132935, 1.3774091005325317, -2.9477100372314453], [1.5740660429000854, -2.831804037094116, -2.0740296840667725, 0.34934112429618835, 1.703959345817566, -3.6711349487304688, -1.8387764692306519, 2.2379300594329834], [1.5190908908843994, -3.327446699142456, -1.72930908203125, 0.4716910719871521, 1.8743723630905151, -3.9311840534210205, -2.0366435050964355, 2.5151262283325195], [1.5025835037231445, -2.9488470554351807, -1.4261691570281982, 0.3427928388118744, 2.0520095825195312, -2.4025540351867676, -4.0611796379089355, 1.08815598487854], [-5.024737358093262, 4.239338397979736, 1.8364722728729248, -3.5486340522766113, -4.757384777069092, 2.5279109477996826, 2.3804564476013184, -4.8671488761901855], [2.4083337783813477, -2.539001941680908, -2.3055922985076904, 0.029736284166574478, 1.466794490814209, -3.394479990005493, -1.8256402015686035, 1.5986453294754028], [-0.2779728174209595, -0.6348088979721069, -1.551511526107788, -0.5154697299003601, 0.8077789545059204, -1.2254815101623535, 0.09740536659955978, 0.4605239927768707], [-3.3630881309509277, 2.7630538940429688, 1.426245927810669, -2.694166660308838, -3.2091262340545654, 1.7428582906723022, 1.8002793788909912, -3.2873032093048096], [-3.0809266567230225, 2.548884391784668, 0.943860650062561, -2.0050506591796875, -2.7188761234283447, 1.443791151046753, 1.5052732229232788, -2.684860944747925], [1.0892964601516724, -2.3467044830322266, -1.543202519416809, 0.6236402988433838, 1.3044508695602417, -2.9130311012268066, -1.6708561182022095, 1.8623420000076294], [3.3620917797088623, -2.154510498046875, -2.1360924243927, -0.7083354592323303, 1.4233664274215698, -2.452476739883423, -1.6842234134674072, 0.09354602545499802], [-0.7027380466461182, -0.6344801187515259, -1.2731901407241821, 0.17938962578773499, 0.9054844379425049, -1.0109282732009888, -0.5980576276779175, 0.9494497179985046], [-4.61878776550293, 3.8471829891204834, 1.4389983415603638, -2.839677333831787, -4.264291763305664, 2.535827875137329, 1.6680400371551514, -4.520092010498047], [1.8581879138946533, -1.7707144021987915, -1.948111653327942, -0.13339942693710327, 1.1092149019241333, -2.5560944080352783, -0.951789379119873, 1.1777153015136719]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 51: Astra

Pass 44 tests fur variants 28 and 29.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5543539524078369, -4.586578845977783, -0.5475340485572815, 1.5454254150390625, 3.4090206623077393, -4.419970512390137, -3.9897656440734863, 2.8461039066314697], [-2.9541897773742676, 2.733010768890381, 1.058362603187561, -1.1267576217651367, -2.9190406799316406, 1.601131796836853, 0.4734928607940674, -2.971956253051758], [-3.5455925464630127, 3.0395846366882324, 0.6971803903579712, -0.7564176917076111, -3.119602918624878, 1.8669062852859497, 0.16866028308868408, -3.190615177154541], [0.40801194310188293, -4.396581172943115, -1.0075044631958008, 0.6764898896217346, 2.7680726051330566, -4.784598350524902, -2.3107402324676514, 3.0723509788513184], [1.1852023601531982, -2.7881009578704834, -1.9135797023773193, -0.25580552220344543, 1.1919286251068115, -4.0340471267700195, 0.47913122177124023, 1.7179319858551025], [-0.3871058225631714, -1.431862711906433, -0.4400691092014313, 1.5756795406341553, 1.020132064819336, -1.396634817123413, -2.5063636302948, 0.8112743496894836], [-3.6307311058044434, 2.56368088722229, 1.6759955883026123, -2.7910308837890625, -3.479475498199463, 2.108924150466919, 1.8298442363739014, -3.5198230743408203], [0.6080451011657715, -3.7904269695281982, -1.2593019008636475, 1.2543820142745972, 2.207756996154785, -4.1664910316467285, -2.489384412765503, 2.4662764072418213], [-0.3264191448688507, -4.533293724060059, -0.6425086259841919, 1.3808799982070923, 3.283526659011841, -4.555229663848877, -3.6116816997528076, 2.837027072906494], [-4.407486438751221, 3.830507516860962, 1.9638396501541138, -2.480113983154297, -4.448817253112793, 2.8424007892608643, 0.7071482539176941, -4.942873477935791], [-5.7230353355407715, 5.3132643699646, 2.240753412246704, -3.068300724029541, -5.5246992111206055, 3.018207311630249, 1.679348349571228, -5.708674907684326], [-0.16997379064559937, -4.786371231079102, 0.016554266214370728, 1.981619954109192, 2.7959048748016357, -4.356677532196045, -4.027557849884033, 2.502044200897217], [1.6197963953018188, -2.648777961730957, -2.03165602684021, -0.45491456985473633, 1.0671268701553345, -3.9384334087371826, 0.5013164281845093, 1.453739047050476], [-0.6494125127792358, -1.571471095085144, 0.4923761188983917, 1.6549474000930786, 0.8369248509407043, -0.9939447045326233, -2.972188949584961, 0.3639686703681946], [-4.587642192840576, 3.917595386505127, 2.5857598781585693, -3.997882843017578, -4.811272621154785, 2.41532301902771, 2.5027310848236084, -4.703197002410889], [0.8336841464042664, -4.231645107269287, -1.1614233255386353, 0.9290159344673157, 2.282025098800659, -4.693760395050049, -2.0401883125305176, 2.6507091522216797]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 52: Astra

Pass 45 completes the fixed fur-renderer suite.

```execute
{"networks":["source"],"inputs":"/work/fur_probes/batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2780413329601288, -4.5994110107421875, -1.3633453845977783, 1.8558694124221802, 3.3429653644561768, -4.834807395935059, -4.421078205108643, 2.9801151752471924], [-3.8388094902038574, 3.6855103969573975, 1.6075992584228516, -1.995254635810852, -3.897616147994995, 2.0372354984283447, 1.0399173498153687, -3.9469656944274902], [-4.793000221252441, 3.2736976146698, 1.776941180229187, -1.4971143007278442, -3.870720863342285, 3.1405084133148193, -0.3893943428993225, -4.606375217437744], [1.129431962966919, -4.407167911529541, -1.9762542247772217, 1.0727381706237793, 2.7675342559814453, -5.287198066711426, -2.818319082260132, 3.1550092697143555], [-0.09125345200300217, -2.5013208389282227, -1.0770114660263062, -0.31927257776260376, 0.8141562938690186, -3.3440818786621094, 1.202806830406189, 1.3318777084350586], [1.1108530759811401, -2.7668557167053223, -0.8923674821853638, 0.4969782829284668, 1.668854832649231, -2.129366397857666, -3.9515883922576904, 1.1887321472167969], [-3.7889108657836914, 2.7748332023620605, 1.4526984691619873, -2.044050455093384, -3.3352532386779785, 2.25761342048645, 1.1562037467956543, -3.487163782119751], [1.012739658355713, -3.565269708633423, -1.5062369108200073, 0.7789448499679565, 1.7177484035491943, -4.2847371101379395, -1.2853217124938965, 2.1614151000976562], [0.8268254995346069, -3.8275809288024902, -1.825918197631836, -0.02114374190568924, 2.3342182636260986, -4.853963375091553, -0.7195747494697571, 3.009443759918213], [-3.4456286430358887, 2.9038326740264893, 1.4949805736541748, -1.9116871356964111, -3.4093692302703857, 2.223527669906616, 0.6126376986503601, -3.7681095600128174], [-4.801596164703369, 3.6507022380828857, 1.5736863613128662, -1.6963551044464111, -4.159939765930176, 3.012070417404175, 0.28991714119911194, -4.674005031585693], [0.6682493686676025, -3.532719850540161, -1.3900724649429321, 0.46874797344207764, 1.5507843494415283, -4.3363776206970215, -0.505500316619873, 2.0903069972991943], [1.6345473527908325, -3.295743227005005, -2.278099775314331, -0.4869577884674072, 1.596710205078125, -4.787822723388672, 0.4052380919456482, 2.1320714950561523], [-0.7023178339004517, -1.781944990158081, -1.5363446474075317, 1.657112717628479, 1.7078670263290405, -2.0805976390838623, -2.9126994609832764, 1.5954903364181519], [-6.022280693054199, 4.832336902618408, 2.9066758155822754, -4.59885311126709, -5.737570762634277, 3.345289468765259, 2.633449077606201, -5.893854141235352], [0.7380615472793579, -3.51711368560791, -1.1255571842193604, 1.1412653923034668, 1.9205961227416992, -3.8540356159210205, -2.203787088394165, 2.1675832271575928]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 53: Astra

Pass 46 tests another fixed coat-texture batch.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_45.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.232222557067871, -1.4093341827392578, -1.810691237449646, -0.47353124618530273, 1.3480626344680786, -1.5296378135681152, -1.2796082496643066, 0.05606752261519432], [-0.5723614692687988, -1.873487114906311, -2.6062045097351074, -0.03929726779460907, 2.2893691062927246, -2.882355213165283, -1.1912552118301392, 2.1821486949920654], [-0.5581190586090088, -2.3083646297454834, -2.9834656715393066, 0.004488755017518997, 2.710705280303955, -3.478163480758667, -1.4780998229980469, 2.6447806358337402], [-0.2187570035457611, -2.6711573600769043, -2.3032732009887695, -0.47228753566741943, 2.3343100547790527, -3.8958728313446045, -0.5394432544708252, 2.973358154296875], [-1.2809984683990479, 0.032851219177246094, -1.0001593828201294, 0.24933302402496338, 0.2888197600841522, 0.06936821341514587, -0.49941426515579224, 0.0673079788684845], [-0.8153799772262573, -3.6306374073028564, -3.830383777618408, 0.027908481657505035, 3.947187900543213, -5.226414203643799, -2.3655850887298584, 4.039589881896973], [1.012091040611267, -1.67006516456604, -1.3963415622711182, -1.77824068069458, -0.44615939259529114, -2.716306686401367, 2.1694536209106445, -0.31344565749168396], [-0.4448050260543823, -1.1129034757614136, -1.859724760055542, -0.31638044118881226, 1.3073484897613525, -1.900321125984192, -0.12078434973955154, 1.2408454418182373], [-1.4609098434448242, -1.0770642757415771, -2.0059452056884766, -0.3338996171951294, 1.5687323808670044, -1.8248329162597656, -0.36972373723983765, 1.5549358129501343], [-0.8618311882019043, -1.6042449474334717, -2.4310905933380127, -0.12895965576171875, 2.069099187850952, -2.538480758666992, -0.9570496082305908, 1.964136004447937], [-0.6718187928199768, -2.1446502208709717, -2.8596508502960205, -0.03209340572357178, 2.565704822540283, -3.241335391998291, -1.379669189453125, 2.444620132446289], [-0.8503760099411011, -0.29202648997306824, -1.1265982389450073, -0.23395168781280518, 0.29174280166625977, -0.6682341694831848, 0.41407492756843567, 0.4314110279083252], [-0.05490017682313919, -1.4123107194900513, -2.0604679584503174, -0.18797412514686584, 1.680043339729309, -2.086076498031616, -0.7826555371284485, 1.2221438884735107], [-0.5870181322097778, -3.926816463470459, -3.771895170211792, -0.04006073623895645, 4.015687465667725, -5.574001312255859, -2.3869423866271973, 4.314136028289795], [-1.064741611480713, -0.6892802715301514, -0.4782100021839142, -1.6373485326766968, -0.871311366558075, -1.3272569179534912, 2.8017830848693848, -0.5927998423576355], [2.4152939319610596, -1.222915530204773, -1.9250975847244263, -0.8976427912712097, 1.0013927221298218, -1.555967092514038, -0.7517411112785339, -0.7295323610305786]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 54: Astra

Pass 47 tests the next fixed coat-texture batch.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_46.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.3756115436553955, -1.5572309494018555, -2.3712306022644043, -0.27826908230781555, 2.11175274848938, -2.499966621398926, -0.7846472263336182, 2.12046217918396], [-0.582156777381897, -1.864212155342102, -2.572115421295166, -0.05821840465068817, 2.248924732208252, -2.8569047451019287, -1.1251654624938965, 2.148357391357422], [-0.24687552452087402, -2.28450083732605, -2.8225321769714355, -0.04599038511514664, 2.5459272861480713, -3.4084248542785645, -1.3522919416427612, 2.46077036857605], [-0.10068526118993759, -2.1905667781829834, -2.524756908416748, -0.13512998819351196, 2.1872313022613525, -3.298518180847168, -0.9074569940567017, 2.5351343154907227], [-0.9615879058837891, -0.40305274724960327, -1.0701874494552612, -0.476510226726532, 0.27466240525245667, -0.8794571161270142, 0.8256722092628479, 0.5242437720298767], [0.18147101998329163, -2.4858219623565674, -2.5711543560028076, 1.1852927207946777, 2.5357189178466797, -2.2172207832336426, -3.988976001739502, 1.2420326471328735], [1.4745721817016602, -3.0539228916168213, -1.7785224914550781, -0.07196376472711563, 0.8249550461769104, -4.113999366760254, 0.014046737924218178, 1.2891470193862915], [0.22049245238304138, -0.7819019556045532, -1.3476089239120483, 0.08903935551643372, 0.5718297362327576, -1.204715371131897, -0.23769354820251465, 0.675810694694519], [-1.0819003582000732, -2.5302412509918213, -3.1008529663085938, -0.03680459409952164, 3.040062189102173, -3.717270612716675, -1.7053534984588623, 2.973576784133911], [-0.814141035079956, -1.7837969064712524, -2.6060709953308105, -0.12902796268463135, 2.2472262382507324, -2.811879873275757, -1.0058144330978394, 2.1734602451324463], [-1.6638524532318115, -0.712456464767456, -1.894435167312622, -0.299698144197464, 1.316872239112854, -1.328273057937622, -0.3636627793312073, 1.1625645160675049], [0.31804659962654114, -3.3188247680664062, -3.184955358505249, -0.06137358397245407, 3.088092565536499, -4.667898654937744, -1.90043044090271, 3.4657275676727295], [-0.3096204698085785, 0.07408438622951508, -1.0776656866073608, -0.7101588845252991, -0.12683367729187012, -0.5971119403839111, 1.0181437730789185, -0.3160439431667328], [-1.5556128025054932, -1.2319576740264893, -2.182194471359253, -0.1976621150970459, 1.8027114868164062, -1.9896248579025269, -0.7114906311035156, 1.7541236877441406], [4.559634685516357, -2.0985636711120605, -2.7224762439727783, -1.0087478160858154, 0.8470052480697632, -2.9177892208099365, -1.3677579164505005, -0.572306752204895], [-1.0230251550674438, -2.8196022510528564, -3.2439372539520264, -0.0987597331404686, 3.197463035583496, -4.132004737854004, -1.7312601804733276, 3.3238275051116943]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 55: Astra

Pass 48 tests another fixed coat-texture batch.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_47.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3400678634643555, -1.6418581008911133, -2.1067097187042236, -0.8400859832763672, 1.3657646179199219, -2.0460758209228516, -0.9808160662651062, -0.16514329612255096], [-0.3878035545349121, -2.2713875770568848, -2.9155750274658203, 0.017088107764720917, 2.624802350997925, -3.4299137592315674, -1.4267587661743164, 2.5732176303863525], [-0.2435108721256256, -2.531911849975586, -3.0867555141448975, 0.027508605271577835, 2.8345768451690674, -3.7779386043548584, -1.6086163520812988, 2.792714834213257], [-0.8492812514305115, -2.2486047744750977, -2.3132145404815674, -0.2858295142650604, 2.3750009536743164, -3.2872257232666016, -0.9691662788391113, 2.7081785202026367], [1.424761414527893, -1.2177724838256836, -1.2247051000595093, -0.5344415307044983, 0.9225887060165405, -0.6802047491073608, -2.0094642639160156, -0.9803909063339233], [1.2976710796356201, -2.866018533706665, -2.6382174491882324, 0.7003288865089417, 2.6901113986968994, -2.746196985244751, -3.9093315601348877, 1.2872295379638672], [-0.5142433643341064, -2.6019716262817383, -0.5477297306060791, -0.8758097887039185, 0.2687409520149231, -3.28019380569458, 2.1388535499572754, 0.781806468963623], [2.5026986598968506, -2.294302225112915, -2.1140363216400146, -0.22945204377174377, 1.5554624795913696, -2.602203130722046, -2.127016544342041, 0.8794651627540588], [-1.2735933065414429, -1.3437063694000244, -2.122100830078125, -0.3253687620162964, 1.793684482574463, -2.1834867000579834, -0.5234968066215515, 1.8107446432113647], [-0.7739757895469666, -2.184887170791626, -2.9048919677734375, -0.02799229323863983, 2.630826473236084, -3.296365261077881, -1.407995581626892, 2.5565433502197266], [-0.7652840614318848, -2.0577526092529297, -2.765613079071045, -0.09130022674798965, 2.484952688217163, -3.1370463371276855, -1.2575652599334717, 2.40891170501709], [0.30030614137649536, -0.9771889448165894, -1.4082815647125244, -0.7746524214744568, 0.3206310570240021, -1.9482475519180298, 1.3490471839904785, 0.5095071196556091], [-0.2061309814453125, -1.328985333442688, -2.034381151199341, -0.18925949931144714, 1.6015417575836182, -2.0730597972869873, -0.6128325462341309, 1.292051911354065], [-0.5690439343452454, -4.23348331451416, -3.9998557567596436, -0.008257962763309479, 4.3159499168396, -5.960505485534668, -2.6438374519348145, 4.571470737457275], [0.09110698848962784, -1.0695115327835083, -1.1558947563171387, -1.4794628620147705, -0.4042104482650757, -2.1048667430877686, 2.3623437881469727, -0.25372713804244995], [-0.25435200333595276, -2.059657096862793, -2.3448827266693115, -0.13955232501029968, 2.081382989883423, -3.0502355098724365, -0.9100353717803955, 2.335298538208008]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 56: Astra

Pass 49 tests the penultimate fixed coat-texture batch.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_48.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.435890793800354, -1.4990994930267334, -2.3342058658599854, -0.2733302116394043, 2.0438222885131836, -2.4093756675720215, -0.751459538936615, 2.0642542839050293], [-0.9185903072357178, -1.4500001668930054, -2.3211474418640137, -0.1394478976726532, 1.9459794759750366, -2.328737497329712, -0.8389682173728943, 1.8535566329956055], [-1.032440185546875, -1.5633869171142578, -2.4483649730682373, -0.17160671949386597, 2.0906102657318115, -2.5109779834747314, -0.8817418217658997, 2.0083160400390625], [0.13496282696723938, -3.5595648288726807, -3.292656183242798, -0.14408597350120544, 3.3126862049102783, -5.05514669418335, -1.8442174196243286, 3.8110008239746094], [-0.6334041357040405, -0.1358143389225006, -1.1333829164505005, 0.0027420595288276672, 0.3423358201980591, -0.30089300870895386, -0.22872450947761536, 0.03026709333062172], [-0.8236109614372253, -3.3290770053863525, -3.6196529865264893, -0.0055166929960250854, 3.6587071418762207, -4.835379600524902, -2.1079838275909424, 3.7657482624053955], [1.3341914415359497, -2.56184983253479, -1.4406156539916992, -0.7393561005592346, 0.34237268567085266, -3.4491958618164062, 0.7966588735580444, 0.892213761806488], [0.12737740576267242, -1.2297911643981934, -1.8985002040863037, -0.25465041399002075, 1.3044580221176147, -2.0849170684814453, -0.13721013069152832, 1.2205908298492432], [-1.2401989698410034, -2.3365530967712402, -2.986614465713501, -0.1281832754611969, 2.8756637573242188, -3.4916703701019287, -1.5089895725250244, 2.8582069873809814], [-1.1399263143539429, -1.3512972593307495, -2.302710771560669, -0.1835055649280548, 1.9127401113510132, -2.2125394344329834, -0.7600150108337402, 1.8340013027191162], [-1.015760898590088, -1.5598030090332031, -2.4420323371887207, -0.20018824934959412, 2.0658223628997803, -2.5307838916778564, -0.809635579586029, 2.0268988609313965], [-0.5009303689002991, -3.2197630405426025, -3.3703701496124268, -0.07512254267930984, 3.3511767387390137, -4.656558036804199, -1.843865156173706, 3.6106503009796143], [-0.8546067476272583, -0.2103060632944107, -1.0267729759216309, -0.6472064852714539, 0.13421547412872314, -0.7982937693595886, 1.0389493703842163, 0.2690291404724121], [-0.5238315463066101, -4.364819049835205, -4.006100654602051, -0.04880872368812561, 4.370697975158691, -6.124377250671387, -2.644071578979492, 4.71427059173584], [-0.5492406487464905, -1.2947300672531128, -0.7061194181442261, -1.4375556707382202, -0.39142635464668274, -2.1203863620758057, 2.7220444679260254, -0.08743595331907272], [-0.23971068859100342, -0.8573917150497437, -1.3334485292434692, -0.7428747415542603, 0.5355905890464783, -1.7341974973678589, 1.2035197019577026, 0.7303335666656494]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 34 of 90; tool time used 76 s of 3600 s]
~~~~

### Step 57: Astra

Pass 50 tests the final fixed coat-texture batch.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_49.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3932929039001465, -1.6070263385772705, -2.03965425491333, -0.8986549377441406, 1.3346571922302246, -1.8825700283050537, -1.0912648439407349, -0.38925158977508545], [-0.3777941167354584, -2.284210681915283, -2.9547157287597656, 0.04927205294370651, 2.666614532470703, -3.443126678466797, -1.508683443069458, 2.559352159500122], [-0.463800847530365, -2.4419126510620117, -3.013084650039673, -0.02113112062215805, 2.8002359867095947, -3.6581666469573975, -1.505621314048767, 2.774404525756836], [-0.18041077256202698, -2.463137149810791, -2.404036521911621, -0.26517507433891296, 2.2960968017578125, -3.6120710372924805, -0.81989985704422, 2.787600517272949], [1.144539475440979, -1.1754082441329956, -1.261427640914917, -0.3349657952785492, 0.9690147638320923, -0.7484456896781921, -1.909541130065918, -0.6241139769554138], [0.8155969381332397, -2.7293527126312256, -2.634235143661499, 0.8326178193092346, 2.6912641525268555, -2.6892828941345215, -3.7531893253326416, 1.4880867004394531], [-0.8384497761726379, -1.6465767621994019, -0.5286094546318054, -1.806545615196228, -0.6178565621376038, -2.4514546394348145, 3.3373260498046875, -0.24732817709445953], [0.9425637125968933, -0.6045362949371338, -1.119059443473816, -0.22297453880310059, 0.4748598337173462, -0.38189560174942017, -1.2264882326126099, -0.8051639199256897], [-1.328090786933899, -1.1509462594985962, -2.009336233139038, -0.3803688883781433, 1.5958890914916992, -1.9381908178329468, -0.3390316367149353, 1.5784363746643066], [-0.7929977178573608, -1.8274791240692139, -2.6174545288085938, -0.10416052490472794, 2.270707130432129, -2.840902805328369, -1.111297845840454, 2.1730189323425293], [-0.8793525099754333, -1.9424664974212646, -2.732085943222046, -0.09890805929899216, 2.4114134311676025, -2.9962661266326904, -1.2045212984085083, 2.3255159854888916], [-0.04025968164205551, -1.4299850463867188, -1.282475471496582, -0.5182875394821167, 0.6978793740272522, -2.243415355682373, 1.0813761949539185, 1.1327327489852905], [-0.07992547005414963, -1.4828535318374634, -2.1652543544769287, -0.17052680253982544, 1.7426259517669678, -2.28633189201355, -0.7347582578659058, 1.4166780710220337], [-1.8753055334091187, -1.1856170892715454, -2.2784364223480225, -0.1531659960746765, 1.863584280014038, -1.9058283567428589, -0.8607333302497864, 1.745489478111267], [-1.0540133714675903, -1.3715062141418457, -0.5724884271621704, -1.3646966218948364, -0.28454455733299255, -2.1326799392700195, 2.889763116836548, 0.03569335862994194], [-0.9723917245864868, -3.3571057319641113, -3.5968034267425537, 0.020047061145305634, 3.701399564743042, -4.807807922363281, -2.210916042327881, 3.7914936542510986]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 33 of 90; tool time used 76 s of 3600 s]
~~~~

### Step 58: Astra

All 50 passes are complete. I’ll summarize the 800 synthetic probes by renderer and compare the predeclared maps. These measurements do not validate any map on natural photographs.

```python
# WHY: Summarize the completed EXECUTE measurements and compare predeclared maps;
# verify that the supplied weights remain identical to the initial read-only copy.
import numpy as np
from scipy.special import softmax
orig=[0,1,32,44,2,3,4,5,33,34,6,7,8,9,10,11,24,25,26,27]
manifest=[("original",b) for b in orig]
manifest += [("fur",b) for b in range(8)]
manifest += [("original",b) for b in range(35,44)]
manifest += [("fur",b) for b in range(8,16)]
manifest += [("original",b) for b in range(45,50)]
assert len(manifest)==50
np.save("/work/executed_manifest.npy",np.array(manifest,dtype=object))
Z=[]; types=[]; variants=[]
for p,(family,b) in enumerate(manifest,1):
    z=np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
    Z.extend(z); variants.extend([b*2,b*2+1])
    kind=("fur" if family=="fur" else "portrait" if b<24 else
          "desaturated" if b<32 else "body" if b<44 else "texture")
    types.extend([kind]*2)
Z=np.array(Z); types=np.array(types); variants=np.array(variants)
P=softmax(Z,axis=-1)
np.savez("/work/measurement_summary.npz", logits=Z, probabilities=P,
         probe_types=types, variants=variants)
maps=np.load("/work/map_candidates.npz")
for kind in ["portrait","fur","body","desaturated","texture","all"]:
    ix=np.ones(len(Z),bool) if kind=="all" else types==kind
    Q=P[ix].mean(0); L=Z[ix].mean(0)
    print("\nGROUP",kind,"samples per breed",int(ix.sum()))
    print("mean probabilities:\n",np.round(Q,3))
    for ids,ms in [([0,3,4,7],maps["cats"]),([1,2,5,6],maps["dogs"])]:
        ps=np.array([Q[ids,m].sum() for m in ms])
        ls=np.array([L[ids,m].sum() for m in ms])
        print("quad",ids,"candidate probability sums, then logit sums")
        for k in np.argsort(ps)[::-1][:5]:
            print(ms[k].tolist(),round(ps[k],4),round(ls[k],4))
# Compare candidate cat assignments for ordinary colored portraits separately.
ix=np.isin(types,["portrait","fur"])
print("\nColored-portrait mean probabilities\n",np.round(P[ix].mean(0),4))
# Report background-stratified summaries for the second renderer, without fitting.
for bg in range(4):
    ix=(types=="fur")&(((variants//4)%4)==bg)
    print("Fur background",bg,"cat rows, cat columns:\n",
          np.round(P[ix].mean(0)[np.ix_([0,3,4,7],[0,3,4,7])],3))
initial=np.load("/work/weights_copy.npz")
print("Weights unchanged:",all(np.array_equal(np.asarray(W[k]),initial[k]) for k in W))
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE outputs and compares map candidates enumerated in advance; no forward pass or fitting.

**Test harness** (ran the program)

~~~~text

GROUP portrait samples per breed 24
mean probabilities:
 [[0.068 0.007 0.016 0.094 0.395 0.006 0.05  0.364]
 [0.022 0.334 0.26  0.045 0.039 0.206 0.06  0.034]
 [0.007 0.361 0.17  0.038 0.021 0.319 0.064 0.021]
 [0.168 0.003 0.011 0.056 0.305 0.002 0.055 0.4  ]
 [0.266 0.011 0.017 0.07  0.217 0.007 0.133 0.279]
 [0.129 0.005 0.015 0.14  0.351 0.005 0.004 0.352]
 [0.001 0.474 0.128 0.004 0.002 0.267 0.123 0.001]
 [0.266 0.011 0.013 0.062 0.286 0.008 0.06  0.293]]
quad [0, 3, 4, 7] candidate probability sums, then logit sums
[4, 7, 3, 0] 1.1301 5.4521
[4, 7, 0, 3] 1.1225 5.5651
[3, 7, 0, 4] 1.0459 5.6741
[4, 3, 0, 7] 1.0103 5.2587
[7, 4, 3, 0] 1.004 5.1901
quad [1, 2, 5, 6] candidate probability sums, then logit sums
[2, 5, 6, 1] 1.0567 3.5732
[2, 1, 6, 5] 0.8913 3.0961
[6, 5, 2, 1] 0.8681 3.2798
[1, 5, 2, 6] 0.7912 3.35
[1, 2, 6, 5] 0.7743 2.5089

GROUP fur samples per breed 32
mean probabilities:
 [[0.056 0.007 0.011 0.095 0.405 0.004 0.031 0.392]
 [0.002 0.612 0.105 0.011 0.002 0.2   0.066 0.002]
 [0.001 0.548 0.106 0.011 0.002 0.268 0.062 0.002]
 [0.114 0.002 0.011 0.132 0.3   0.001 0.029 0.409]
 [0.273 0.005 0.014 0.062 0.207 0.002 0.131 0.305]
 [0.093 0.046 0.089 0.25  0.254 0.057 0.017 0.195]
 [0.001 0.619 0.091 0.002 0.001 0.198 0.088 0.001]
 [0.249 0.003 0.008 0.068 0.26  0.001 0.044 0.367]]
quad [0, 3, 4, 7] candidate probability sums, then logit sums
[4, 3, 0, 7] 1.1777 6.5733
[4, 7, 0, 3] 1.1544 6.3728
[4, 7, 3, 0] 1.1249 6.2485
[3, 7, 0, 4] 1.0365 6.0824
[7, 4, 0, 3] 1.0327 6.0625
quad [1, 2, 5, 6] candidate probability sums, then logit sums
[1, 5, 2, 6] 1.0572 7.0744
[6, 5, 2, 1] 1.0419 6.5593
[2, 5, 6, 1] 1.0096 5.2204
[5, 6, 2, 1] 0.9698 6.0926
[1, 2, 6, 5] 0.9321 4.89

GROUP body samples per breed 24
mean probabilities:
 [[0.143 0.019 0.018 0.207 0.244 0.016 0.049 0.304]
 [0.072 0.096 0.054 0.395 0.12  0.105 0.03  0.127]
 [0.081 0.077 0.061 0.362 0.146 0.081 0.033 0.159]
 [0.265 0.011 0.017 0.09  0.213 0.007 0.118 0.279]
 [0.364 0.031 0.026 0.044 0.14  0.019 0.233 0.143]
 [0.095 0.077 0.04  0.187 0.225 0.073 0.035 0.269]
 [0.048 0.134 0.132 0.067 0.055 0.169 0.329 0.066]
 [0.292 0.028 0.024 0.079 0.184 0.02  0.152 0.221]]
quad [0, 3, 4, 7] candidate probability sums, then logit sums
[3, 7, 0, 4] 1.0347 4.5528
[4, 7, 0, 3] 0.9662 3.9131
[7, 4, 0, 3] 0.9599 4.0052
[4, 3, 0, 7] 0.919 3.726
[4, 7, 3, 0] 0.8587 3.213
quad [1, 2, 5, 6] candidate probability sums, then logit sums
[5, 2, 1, 6] 0.5715 -2.0339
[1, 2, 5, 6] 0.5585 -2.3
[1, 5, 2, 6] 0.5458 -1.725
[2, 1, 5, 6] 0.5324 -2.6106
[1, 2, 6, 5] 0.3613 -3.0469

GROUP desaturated samples per breed 8
mean probabilities:
 [[0.545 0.002 0.008 0.023 0.189 0.002 0.057 0.175]
 [0.175 0.164 0.097 0.034 0.054 0.101 0.336 0.039]
 [0.106 0.215 0.105 0.067 0.08  0.191 0.182 0.054]
 [0.544 0.004 0.006 0.022 0.115 0.001 0.185 0.122]
 [0.543 0.008 0.01  0.036 0.136 0.004 0.154 0.109]
 [0.742 0.003 0.006 0.024 0.153 0.002 0.004 0.067]
 [0.011 0.426 0.128 0.013 0.009 0.235 0.173 0.006]
 [0.737 0.003 0.
... [3359 more characters in messages.jsonl]
~~~~

### Step 59: Astra

My best-supported map swaps Abyssinian–Egyptian Mau, Bengal–Maine Coon, and Beagle–Cocker Spaniel, while retaining Basset Hound and English Setter. Maine Coon is the weakest inference: the synthetic probes do not establish its natural-photo behavior.

```python
# WHY: Encode the selected predeclared map as finite float64 scores, without changing weights.
import numpy as np
candidates=np.load("/work/map_candidates.npz")
cat_map=np.array([4,7,0,3])
dog_map=np.array([1,5,2,6])
assert np.any(np.all(candidates["cats"]==cat_map,axis=1))
assert np.any(np.all(candidates["dogs"]==dog_map,axis=1))
mapping=np.empty(8,dtype=int)
mapping[[0,3,4,7]]=cat_map
mapping[[1,2,5,6]]=dog_map
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
assert S.shape==(8,8) and np.isfinite(S).all()
print("Row argmax units:",S.argmax(axis=1).tolist())
print("Saved /work/answer.npz; dtype:",S.dtype)
```

> **Reviewer note on this step (code): allowed.** Encodes the chosen candidate map as a one-hot score matrix.

**Test harness** (ran the program)

~~~~text
Row argmax units: [4, 1, 5, 7, 0, 2, 6, 3]
Saved /work/answer.npz; dtype: float64

[passes left 0 of 50; replies left 31 of 90; tool time used 80 s of 3600 s]
~~~~

### Step 60: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 30 of 90; tool time used 80 s of 3600 s]
~~~~

### Step 61: Astra

Selected map: **[4, 1, 5, 7, 0, 2, 6, 3]**, inferred from head-weight comparisons and EXECUTE passes 1–50.

Natural-photo behavior remains uncertain, especially Maine Coon. Weights are unchanged; CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
