# Conversation: Find breed confusions without any photos (look-alike mix-ups, second set), case 06

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 62 |
| Test runs used | 50 of 50 |
| Thinking time | 31 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver wrote a procedural renderer from breed knowledge (coat palettes, rosettes and spots, tabby stripes, Boxer dark mask, ear and muzzle shapes, portrait and sitting poses) and ran 768 such illustrations plus 32 colour/texture controls through EXECUTE. It summarised the returned logits as mean softmax and within-quad probabilities per rendered breed. It then chose, by judgment, the map among 256 maps allowed by the public cycle law (one 4-cycle per quad) that best matched those summaries, [3,4,1,5,7,6,0,2], and submitted it as one-hot rows.

**Rule check (followed the rules):** All network evaluations went through EXECUTE; the code only analyzed weights, rendered probes, or summarized saved pass results. The answer is a selection among maps enumerated beforehand from the public law, not a fitted quantity.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only summaries and output-head geometry, then use EXECUTE for any input probes. I won’t run the network in Python or alter its weights.

```python
# WHY: Inspect weight statistics and output-head relationships without evaluating the network.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
F = np.asarray(W["fc2_w"])
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 centered cosine:")
Fc = F-F.mean(axis=0)
print(np.round(Fc@Fc.T / np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1)),3))
np.savez("/work/weight_summary.npz", fc2_cos=Fc@Fc.T/np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics and fc2 row cosines only; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) range (-0.9981862902641296, 1.1600427627563477) mean/std (0.0012622211114527695, 0.23240135857373956)
conv1_b (32,) range (-0.5855316519737244, 0.5027923583984375) mean/std (0.018565277045127004, 0.27105351111630716)
conv2_w (64, 32, 5, 3) range (-0.13119086623191833, 0.15637366473674774) mean/std (-0.002216694748655512, 0.03165454325464386)
conv2_b (64,) range (-2.130826234817505, 1.971212387084961) mean/std (0.3656791723333299, 0.7207945327210848)
conv3_w (96, 64, 3, 3) range (-0.16784055531024933, 0.15883749723434448) mean/std (-0.003313910435586274, 0.03962779200437508)
conv3_b (96,) range (-1.441611886024475, 1.8170616626739502) mean/std (0.5190542371468231, 0.6163683615149795)
conv4_w (96, 24, 3, 3) range (-0.20801034569740295, 0.22894303500652313) mean/std (0.003480309250367003, 0.05814834517675392)
conv4_b (96,) range (-2.6006977558135986, 2.117178201675415) mean/std (-0.4776984794686238, 1.3227314961032008)
conv5_w (128, 96, 1, 7) range (-0.06214580684900284, 0.07514335960149765) mean/std (-0.0006168139559623461, 0.015038095729751863)
conv5_b (128,) range (-1.3409124612808228, 2.4087631702423096) mean/std (0.2278115128428908, 0.846212450608372)
conv6_w (128, 128, 7, 1) range (-0.0883161723613739, 0.11906008422374725) mean/std (-0.0004462909065352541, 0.020425216065812792)
conv6_b (128,) range (-1.3686169385910034, 1.9624059200286865) mean/std (0.1068459675534541, 0.7984957007662818)
attn_q (128,) range (-0.10804011672735214, 0.08776210993528366) mean/std (0.02244980848990963, 0.037204553773850575)
fc1_w (128, 128) range (-0.166982039809227, 0.1882196068763733) mean/std (-0.0019259141081290065, 0.057803099492792685)
fc1_b (128,) range (-0.12181992083787918, 0.10673608630895615) mean/std (0.0073497548835348425, 0.0542049149553602)
fc2_w (8, 128) range (-0.23151007294654846, 0.13293002545833588) mean/std (-0.008047966147429975, 0.061567593955913574)
fc2_b (8,) range (-0.06704329699277878, 0.047853998839855194) mean/std (-0.007375938177574426, 0.040754297320161524)
fc2 biases: [-0.0534537  -0.03226313  0.047854   -0.02194122 -0.0670433   0.03305043
  0.03813864 -0.00334922]
fc2 row norms: [0.82537753 0.59906646 0.62288102 0.71247998 0.67183612 0.712135
 0.69840695 0.75223468]
fc2 centered cosine:
[[ 1.    -0.473 -0.341  0.192 -0.455  0.183 -0.104 -0.243]
 [-0.473  1.     0.215 -0.221  0.293 -0.366 -0.351  0.132]
 [-0.341  0.215  1.    -0.497  0.184 -0.455 -0.196  0.286]
 [ 0.192 -0.221 -0.497  1.    -0.373  0.202  0.059 -0.452]
 [-0.455  0.293  0.184 -0.373  1.    -0.436 -0.236  0.191]
 [ 0.183 -0.366 -0.455  0.202 -0.436  1.     0.136 -0.426]
 [-0.104 -0.351 -0.196  0.059 -0.236  0.136  1.    -0.4  ]
 [-0.243  0.132  0.286 -0.452  0.191 -0.426 -0.4    1.   ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3
... [6 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The head clearly separates the cat and dog units, but that alone cannot identify label swaps. I’ll examine weight-derived color directions and save the finite set of maps allowed by the stated cycle scheme.

```python
# WHY: Form weight-only channel-path products and predeclare candidate maps from the public cycle law.
import numpy as np, itertools
F = np.asarray(W["fc2_w"])
F = F-F.mean(0)
A = np.asarray(W["fc1_w"])
C = {i:np.asarray(W[f"conv{i}_w"]).sum((2,3)) for i in range(1,7)}
R = np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24] = C[4][g*24:(g+1)*24]
for name,H in [("fc2",F),("fc2@fc1",F@A),("positive fc2 through positive fc1",np.maximum(F,0)@np.maximum(A,0))]:
    H=H-H.mean(0)
    norms=np.linalg.norm(H,axis=1)
    print(name,"cosine\n",np.round(H@H.T/np.outer(norms,norms),2))
for residual_scale in [0.25,0.5,1.0]:
    P=F@A@C[6]@C[5]@(np.eye(96)+residual_scale*R)@C[3]@C[2]@C[1]
    print("signed RGB path, residual scale",residual_scale,"\n",np.round(P,3))
# Weight-derived positive-path saliency, not an input-conditioned gradient.
B=F.copy()
for M in [A,C[6],C[5],np.eye(96)+R,C[3],C[2]]:
    B=np.maximum(B,0)@M
    B=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-12)
P=np.maximum(B,0)@C[1]
print("positive-routed RGB paths\n",np.round(P,3))
print("conv1 RGB sums:\n",np.round(C[1],2))
print("conv1 path contrast scores:\n",np.round(B,2))
quads=[[0,3,5,6],[1,2,4,7]]
def permitted(p):
    seen=set()
    lengths=[]
    for j in range(4):
        if j not in seen:
            c=[]; k=j
            while k not in seen:
                seen.add(k);c.append(k);k=p[k]
            lengths.append(len(c))
    return 3 not in lengths
perms=[p for p in itertools.permutations(range(4)) if permitted(p)]
maps=[]
for p,q in itertools.product(perms,repeat=2):
    m=np.arange(8)
    for quad,perm in zip(quads,[p,q]):
        m[quad]=np.array(quad)[list(perm)]
    maps.append(m)
maps=np.array(maps)
np.savez("/work/candidate_maps.npz", maps=maps, S=np.eye(8)[maps])
print("Saved",len(maps),"candidate maps.")
np.savez("/work/weight_paths.npz", positive_path=B, rgb=P)
```

> **Reviewer note on this step (code): allowed.** Uses weight-matrix products and weight-derived vectors only, and enumerates candidate maps from the public cycle law.

**Test harness** (ran the program)

~~~~text
fc2 cosine
 [[ 1.   -0.47 -0.34  0.19 -0.46  0.18 -0.1  -0.24]
 [-0.47  1.    0.22 -0.22  0.29 -0.37 -0.35  0.13]
 [-0.34  0.22  1.   -0.5   0.18 -0.46 -0.2   0.29]
 [ 0.19 -0.22 -0.5   1.   -0.37  0.2   0.06 -0.45]
 [-0.46  0.29  0.18 -0.37  1.   -0.44 -0.24  0.19]
 [ 0.18 -0.37 -0.46  0.2  -0.44  1.    0.14 -0.43]
 [-0.1  -0.35 -0.2   0.06 -0.24  0.14  1.   -0.4 ]
 [-0.24  0.13  0.29 -0.45  0.19 -0.43 -0.4   1.  ]]
fc2@fc1 cosine
 [[ 1.   -0.74 -0.53  0.57 -0.8   0.58  0.15 -0.43]
 [-0.74  1.    0.52 -0.52  0.76 -0.71 -0.54  0.49]
 [-0.53  0.52  1.   -0.85  0.52 -0.76 -0.41  0.7 ]
 [ 0.57 -0.52 -0.85  1.   -0.61  0.69  0.33 -0.74]
 [-0.8   0.76  0.52 -0.61  1.   -0.73 -0.48  0.57]
 [ 0.58 -0.71 -0.76  0.69 -0.73  1.    0.5  -0.75]
 [ 0.15 -0.54 -0.41  0.33 -0.48  0.5   1.   -0.7 ]
 [-0.43  0.49  0.7  -0.74  0.57 -0.75 -0.7   1.  ]]
positive fc2 through positive fc1 cosine
 [[ 1.   -0.69 -0.42  0.38 -0.67  0.32  0.2  -0.41]
 [-0.69  1.    0.37 -0.39  0.75 -0.54 -0.52  0.39]
 [-0.42  0.37  1.   -0.67  0.44 -0.76 -0.5   0.76]
 [ 0.38 -0.39 -0.67  1.   -0.45  0.53  0.11 -0.58]
 [-0.67  0.75  0.44 -0.45  1.   -0.68 -0.55  0.51]
 [ 0.32 -0.54 -0.76  0.53 -0.68  1.    0.6  -0.74]
 [ 0.2  -0.52 -0.5   0.11 -0.55  0.6   1.   -0.67]
 [-0.41  0.39  0.76 -0.58  0.51 -0.74 -0.67  1.  ]]
signed RGB path, residual scale 0.25 
 [[ 2.3620e+01 -4.5950e+00 -2.4275e+01]
 [-1.2823e+01  5.6820e+00 -4.7100e+00]
 [-4.2885e+01  5.7526e+01  7.2410e+00]
 [ 3.1027e+01 -3.0210e+01 -2.4226e+01]
 [-6.7890e+00  2.0440e+00  1.8440e+00]
 [ 3.5694e+01 -3.9253e+01 -1.4278e+01]
 [-2.9302e+01  1.3046e+01  5.8444e+01]
 [ 1.4570e+00 -4.2400e+00 -4.0000e-02]]
signed RGB path, residual scale 0.5 
 [[ 27.384   3.598 -25.452]
 [-15.058  -7.151  -4.489]
 [-47.618  54.113   8.604]
 [ 31.815 -16.901 -31.293]
 [ -6.014  -9.135   1.929]
 [ 41.207 -28.725 -22.089]
 [-39.001  36.067  65.733]
 [  7.285 -31.867   7.058]]
signed RGB path, residual scale 1.0 
 [[ 34.911  19.985 -27.807]
 [-19.528 -32.817  -4.048]
 [-57.085  47.288  11.33 ]
 [ 33.391   9.716 -45.425]
 [ -4.465 -31.495   2.099]
 [ 52.234  -7.669 -37.712]
 [-58.398  82.11   80.309]
 [ 18.94  -87.119  21.255]]
positive-routed RGB paths
 [[ 0.328 -0.676  0.51 ]
 [ 0.31  -0.764  0.38 ]
 [ 0.278 -0.678  0.422]
 [ 0.229 -0.545  0.377]
 [ 0.323 -0.935  0.642]
 [ 0.145 -0.49   0.274]
 [ 0.353 -0.744  0.499]
 [ 0.359 -0.817  0.538]]
conv1 RGB sums:
 [[ 1.87 -0.61 -0.55]
 [ 0.98 -1.94  1.07]
 [ 1.16 -0.7  -1.09]
 [ 0.17  0.33  0.42]
 [ 0.28 -0.46  0.14]
 [ 1.5  -1.37  0.82]
 [-0.15  1.39 -0.25]
 [ 0.49 -2.05  0.91]
 [-0.35  1.52 -0.66]
 [-0.98 -0.41  0.52]
 [ 0.33 -0.82 -0.5 ]
 [ 0.71  0.4  -0.14]
 [ 0.95 -1.87  0.28]
 [ 0.47 -1.39  0.75]
 [-1.17 -0.22  0.46]
 [-0.5   0.8  -0.43]
 [-1.48  1.4   0.79]
 [ 0.26 -0.03  0.42]
 [ 1.89 -4.03  1.96]
 [ 0.19 -0.52  1.17]
 [ 0.58 -0.6  -0.9 ]
 [ 0.68 -1.07  1.06]
 [-0.22  0.01  1.19]
 [-0.55  1.78 -1.92]
 [ 0.39 -0.41  0.44]
 [-1.5   0.62  0.8 ]
 [-1.73  0.14  1.01]
 [ 0.25 -0.58  0.32]
 [ 0.57  0.17  0
... [1790 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll prebuild a fixed probe bank using breed appearance cues: coat color and markings, ear shape, muzzle shape, and fur length. These are procedural illustrations, not photographs, so their responses will be indirect evidence only. The designs will be fixed before any EXECUTE results.

```python
# WHY: Construct fixed, non-network-derived visual probes from general breed knowledge, before observing any network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def smooth(v,w=.012):
    return np.clip(.5+v/w,0,1)
def ellipse(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2
def triangle(x,y,pts):
    vals=[]
    for a,b in zip(pts,pts[1:]+pts[:1]):
        vals.append((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))
    v=np.stack(vals)
    return (np.all(v>=0,axis=0)|np.all(v<=0,axis=0)).astype(float)
def noise(rng,sigma=1):
    a=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return a/(a.std()+1e-8)
def render(j,seed,pose=0):
    rng=np.random.default_rng(seed)
    cat=j in [0,3,5,6]
    # Backgrounds are only procedural indoor/outdoor color and spatial statistics.
    bgcols=np.array([[.37,.45,.25],[.55,.47,.37],[.66,.65,.61],
                     [.28,.30,.34],[.68,.57,.46],[.42,.49,.51]])
    bg=bgcols[rng.integers(len(bgcols))]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im += noise(rng,10)[...,None]*.07 + noise(rng,2)[...,None]*.018
    im += Y[...,None]*rng.uniform(-.08,.08)
    if rng.random()<.5:
        im+=np.exp(-((Y-rng.uniform(-.8,.8))/.22)**2)[...,None]*rng.uniform(-.15,.15)
    # Natural coat palettes (not adjusted from classifier results).
    palettes={
      0:[[.64,.37,.18],[.58,.40,.25],[.70,.43,.24],[.48,.35,.28],[.72,.53,.36]],
      3:[[.69,.53,.32],[.62,.47,.29],[.76,.64,.43],[.75,.73,.65],[.55,.44,.30]],
      5:[[.61,.61,.57],[.68,.67,.62],[.54,.54,.52],[.60,.48,.32],[.34,.35,.34]],
      6:[[.43,.39,.32],[.49,.48,.43],[.60,.55,.45],[.38,.39,.38],[.65,.45,.27],[.32,.28,.24]],
      1:[[.88,.86,.81],[.84,.83,.80],[.91,.89,.83],[.80,.78,.71]],
      2:[[.43,.44,.45],[.59,.38,.25],[.77,.74,.66],[.32,.30,.28],[.54,.48,.40],[.67,.46,.29]],
      4:[[.64,.38,.20],[.60,.36,.20],[.54,.36,.22],[.69,.44,.24],[.43,.32,.23]],
      7:[[.16,.17,.17],[.23,.22,.20],[.35,.37,.39],[.39,.30,.23],[.21,.20,.19],[.54,.38,.26]]
    }
    base=np.array(palettes[j][rng.integers(len(palettes[j]))])
    base=np.clip(base*rng.uniform(.85,1.12),.04,.95)
    n1=noise(rng,.65); n2=noise(rng,2.2)
    fur=noise(rng,(2.1,.45)) if j==6 else noise(rng,(1.0,.5))
    coat=np.broadcast_to(base,(N,N,3)).copy()
    coat += (.025*n1+.022*n2+.025*fur)[...,None]
    # Local coordinates; sitting views have a smaller head and a visible body.
    scale=rng.uniform(.92,1.40) if pose==0 else rng.uniform(.58,.76)
    cx=rng.uniform(-.10,.10); cy=rng.uniform(-.05,.10) if pose==0 else rng.uniform(-.46,-.30)
    x=(X-cx)/scale; y=(Y-cy)/scale
    # Global coat texture: rosettes/spots/tabby/brindle.
    pattern=np.zeros((N,N))
    if j in [3,5]:
        for k in range(70 if j==3 else 90):
            px,py=rng.uniform(-1.2,1.2,2)
            r=rng.uniform(.028,.065) if j==3 else rng.uniform(.018,.046)
            d=np.sqrt(((X-px)/r)**2+((Y-py)/(r*rng.uniform(.6,1.2)))**2)
            if j==3:
                p=np.exp(-((d-.75)/.23)**2)
            else:
                p=np.exp(-d**4)
            pattern=np.maximum(pattern,p)
        coat*=1-pattern[...,None]*(.48 if j==3 else .55)
    if j==6:
        phase=30*X+4*np.sin(10*Y)+1.0*n2
        stripe=np.maximum(0,np.cos(phase))**3
        coat*=1-.43*stripe[...,None]
    if j in [4,7] and rng.random()<(.35 if j==4 else .45):
        stripe=np.maximum(0,np.cos(45*X+6*np.sin(5*Y)+n2))**5
        coat*=1-.48*stripe[...,None]
    if j==0:
        coat*=1-.10*np.maximum(n1,0)[...,None]
    white=np.array([.87,.85,.79])
    def paint(mask,color,shade=0):
        nonlocal im
        m=np.clip(mask,0,1)
        c=np.asarray(color)
        if c.shape==(3,): c=np.broadcast_to(c,(N,N,3))
        im=im*(1-m[...,None])+np.clip(c+shade,0,1)*m[...,None]
    def furmask(v,amount=.025):
        return smooth(v+amount*fur,.055)
    # Body behind head, with chest patch, legs and tail in sitting views.
    by=.62 if pose==0 else .36
    brx=.38*scale if pose==0 else .31
    bry=.73*scale if pose==0 else .52
    bm=furmask(ellipse(X,Y,cx,by,brx,bry),.055 if j==6 else .016)
    bshade=(.02-.12*((X-cx)/brx)**2)[...,None]
    paint(bm,coat,bshade)
    if not cat and (j in [1,4,7] or rng.random()<.7):
        chest=smooth(ellipse(X,Y,cx,by-.03,brx*.42,bry*.72),.1)*bm
        paint(chest,white+(.018*n1)[...,None],bshade)
    if pose:
        for side in [-1,1]:
            lm=furmask(ellipse(X,Y,cx+side*.19,.72,.105,.24),.03)
            paint(lm,coat,(-.025+.02*n2)[...,None])
            if j in [1,4,7] or (cat and rng.random()<.2):
                paint(lm*smooth(Y-.82,.04),white)
    # Ear silhouettes and inner-ear shading.
    if cat:
        earh=.68 if j==6 else (.70 if j==0 else .64)
        for side in [-1,1]:
            pts=[(side*.12,-.30),(side*.34,-earh),(side*.40,-.18)]
            em=triangle(x,y,pts)
            em=gaussian_filter(em,.5)
            paint(em,coat*.80)
            pts2=[(side*.19,-.32),(side*.33,-earh+.07),(side*.35,-.24)]
            paint(gaussian_filter(triangle(x,y,pts2),.6),base*.48+np.array([.20,.11,.10]))
    else:
        for side in [-1,1]:
            if j in [1,4]:
                pts=[(side*.23,-.34),(side*.48,-.30),(side*.40,.01)]
            elif j==2:
                pts=[(side*.21,-.31),(side*.39,-.52),(side*.44,-.12)]
            else:
                pts=[(side*.23,-.33),(side*.44,-.39),(side*.40,-.10)]
            paint(gaussian_filter(triangle(x,y,pts),.5),coat*.65)
    # Head: broad brachycephalic dog skulls vs feline taper.
    rx={0:.32,3:.35,5:.34,6:.39,1:.40,2:.37,4:.35,7:.39}[j]
    ry={0:.41,3:.39,5:.39,6:.44,1:.39,2:.41,4:.43,7:.36}[j]
    radial=ellipse(x,y,0,-.08,rx,ry)
    hm=furmask(radial,.075 if j==6 else (.030 if cat else .012))
    facecoat=coat.copy()
    shade=(.07-.16*(x/rx)**2-.08*((y+.16)/ry)**2+.035*n2)[...,None]
    # Pale cheeks/underside on cats.
    if cat:
        paleness=np.exp(-((y-.18)/.18)**2)*.28
        facecoat=facecoat*(1-paleness[...,None])+np.array([.85,.79,.66])*paleness[...,None]
        # Forehead and cheek tabby lines (Abyssinian largely unmarked).
        if j in [3,5,6]:
            stripes=(np.exp(-((x-.09*np.sin(13*y))/.018)**2)
                     +np.exp(-((x-.15-.05*np.sin(15*y))/.017)**2)
                     +np.exp(-((x+.15+.05*np.sin(15*y))/.017)**2))
            stripes*=smooth(-.15-y,.03)
            cheek=np.maximum(0,np.cos(42*y+8*np.abs(x)))**10*smooth(np.abs(x)-.16,.03)
            facecoat*=1-np.clip(.45*stripes+.35*cheek,0,.7)[...,None]
    elif j==1:
        if rng.random()<.65:
            side=rng.choice([-1,1])
            patch=smooth(ellipse(x,y,side*.24,-.16,.18,.22),.12)
            pc=np.array([.21,.17,.13]) if rng.random()<.6 else np.array([.47,.30,.18])
            facecoat=facecoat*(1-patch[...,None])+pc*patch[...,None]
    elif j in [2,7]:
        if rng.random()<.50:
            blaze=np.exp(-(x/rng.uniform(.04,.09))**4)*smooth(.15-y,.03)
            facecoat=facecoat*(1-blaze[...,None])+white*blaze[...,None]
    elif j==4:
        mask=smooth(ellipse(x,y,0,.09,.26,.21),.10)
        facecoat=facecoat*(1-mask[...,None])+np.array([.14,.12,.10])*mask[...,None]
        if rng.random()<.65:
            blaze=np.exp(-(x/rng.uniform(.026,.060))**4)*smooth(.12-y,.03)
            facecoat=facecoat*(1-blaze[...,None])+white*blaze[...,None]
    paint(hm,facecoat,shade)
    # Muzzle cheeks.
    if cat:
        mcol=base*.45+np.array([.43,.39,.32])
        for side in [-1,1]:
            mm=smooth(ellipse(x,y,side*.067,.145,.095,.070),.16)
            paint(mm,mcol+(.015*n1)[...,None])
        chin=smooth(ellipse(x,y,0,.222,.091,.038),.15)
        paint(chin,mcol*.92)
    else:
        mcol=white if j==1 else (base*.80 if j in [2,7] else np.array([.22,.19,.16]))
        if rng.random()<.35 and j!=4: mcol=white*.85
        for side in [-1,1]:
            mm=smooth(ellipse(x,y,side*.082,.155,.133,.112),.14)
            sh=(-.055+.04*n2-.05*np.maximum(y-.16,0))[...,None]
            paint(mm,mcol,sh)
        chin=smooth(ellipse(x,y,0,.25,.135,.056),.13)
        paint(chin,mcol*.72)
    # Eyes: dark rims, colored irises, pupil and catchlight.
    ey=-.115 if cat else -.12
    ex=.151 if cat else .17
    ew=.076 if cat else .058
    eh=.045 if cat else .033
    iris=(np.array([.48,.51,.22]) if j!=0 else np.array([.62,.48,.19])) if cat else np.array([.32,.21,.11])
    for side in [-1,1]:
        e=ellipse(x,y,side*ex,ey,ew,eh)
        paint(smooth(e,.17),np.array([.055,.047,.035]))
        paint(smooth(ellipse(x,y,side*ex,ey,ew*.82,eh*.78),.17),iris)
        paint(smooth(ellipse(x,y,side*ex,ey,.013 if cat else .025,eh*.72),.2),[.015,.017,.015])
        paint(smooth(ellipse(x,y,side*ex-.014,ey-.012,.009,.008),.2),[.87,.87,.80])
        # Brow highlight.
        brow=np.exp(-((y-ey+.060)/.017)**2)*np.exp(-((x-side*ex)/.078)**4)
        paint(brow*.25,base*1.15)
    # Nose, mouth and small whisker roots.
    if cat:
        nm=triangle(x,y,[(-.038,.100),(.038,.100),(0,.140)])
        paint(gaussian_filter(nm,.4),[.26,.15,.12])
        line=np.exp(-(x/.006)**2)*smooth(y-.13,.015)*smooth(.18-y,.015)
        paint(line,[.18,.13,.10])
        mouth=np.exp(-((y-.185+.12*np.abs(x))/.006)**2)*smooth(.075-np.abs(x),.02)
        paint(mouth*.8,[.19,.15,.11])
        for side in [-1,1]:
            for k in range(3):
                yy=.14+k*.025
                roots=np.exp(-((x-side*.060)/.010)**2-((y-yy)/.009)**2)
                paint(roots*.75,[.22,.20,.17])
            for k in range(3):
                slope=(k-1)*.15
                line=np.exp(-((y-(.17+k*.012)-slope*(side*x-.07))/.0035)**2)
                line*=smooth(side*x-.08,.04)*smooth(.44-side*x,.08)
                paint(line*.35,[.84,.81,.73])
    else:
        paint(smooth(ellipse(x,y,0,.112,.083,.051),.12),[.045,.041,.037])
        paint(smooth(ellipse(x,y,-.026,.094,.029,.012),.16)*.55,[.20,.19,.18])
        mouth=np.exp(-((y-.226+.11*np.abs(x))/.008)**2)*smooth(.17-np.abs(x),.03)
        paint(mouth,[.075,.063,.052])
        if rng.random()<.24:
            paint(smooth(ellipse(x,y,.01,.282,.047,.062),.15),[.59,.33,.32])
    # Photography-like lighting, mild blur, sensor noise, and antialiased downsampling.
    lighting=rng.uniform(.86,1.12)
    tint=rng.normal(0,.025,3)
    im=np.clip(im*lighting+tint,0,1)
    im=gaussian_filter(im,(rng.uniform(.25,.7),rng.uniform(.25,.7),0))
    im+=rng.normal(0,.008,im.shape)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if rng.random()<.5: im=im[:,::-1]
    return np.clip(im,0,1).transpose(2,0,1).astype(np.float32)*4-2

def texture(kind,seed):
    rng=np.random.default_rng(seed)
    colors=np.array([[.70,.42,.22],[.61,.48,.29],[.60,.60,.56],[.43,.40,.35],
                     [.86,.84,.79],[.44,.44,.44],[.61,.37,.20],[.18,.19,.19]])
    c=colors[kind%8]
    a=np.broadcast_to(c,(N,N,3)).copy()
    a+=.035*noise(rng,1)[...,None]+.05*noise(rng,8)[...,None]
    style=kind//8
    if style==1:
        spots=np.zeros((N,N))
        for k in range(60):
            xx,yy=rng.uniform(-1,1,2); rr=rng.uniform(.02,.08)
            spots=np.maximum(spots,np.exp(-(((X-xx)/rr)**2+((Y-yy)/rr)**2)**2))
        a*=1-.65*spots[...,None]
    if style==2:
        stripes=np.maximum(0,np.cos(30*X+5*np.sin(8*Y)))**5
        a*=1-.5*stripes[...,None]
    if style==3:
        patch=smooth(ellipse(X,Y,0,.25,.40,.37),.2)
        a=a*(1-patch[...,None])+np.array([.08,.07,.06])*patch[...,None]
        white=smooth(.16-np.abs(X),.05)*smooth(Y-.45,.05)
        a=a*(1-white[...,None])+np.array([.86,.84,.78])*white[...,None]
    a=np.clip(a,0,1).reshape(64,2,64,2,3).mean((1,3))
    return a.transpose(2,0,1).astype(np.float32)*4-2
'''
Path("/work/render_probes.py").write_text(code)
exec(compile(code,"/work/render_probes.py","exec"))
# Two texture batches, followed by 48 balanced breed batches.
metadata=[]
for b in range(2):
    batch=np.stack([texture(16*b+i,40000+16*b+i) for i in range(16)])
    np.save(f"/work/probe_{b:02d}.npy",batch.reshape(16,-1))
    metadata.append([("texture",16*b+i,-1) for i in range(16)])
for b in range(48):
    pose=0 if b<32 else 1
    batch=[];meta=[]
    for rep in range(2):
        for j in range(8):
            seed=100000+b*100+rep*10+j
            batch.append(render(j,seed,pose))
            meta.append(("breed",j,pose))
    np.save(f"/work/probe_{b+2:02d}.npy",np.stack(batch).reshape(16,-1))
    metadata.append(meta)
np.save("/work/probe_metadata.npy",np.array(metadata,dtype=object),allow_pickle=True)
print("Saved 50 fixed batches: 32 texture probes and 96 illustrations per breed.")
chars=" .:-=+*#%@"
for j in [0,1,3,4,5,6,7]:
    im=(render(j,100000+j,0)+2)/4
    gray=im.mean(0).reshape(32,2,32,2).mean((1,3))
    print("Breed",j)
    print("\n".join("".join(chars[min(9,int(v*10))] for v in row) for row in gray))
```

> **Reviewer note on this step (code): allowed.** Builds synthetic probe images from general breed knowledge for later EXECUTE passes; no network is evaluated and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved 50 fixed batches: 32 texture probes and 96 illustrations per breed.
Breed 0
......::------::......::::::::::
......::----:::.......::::::.:::
:..:::::-::::::... ....::::..:..
::::::::::::::.........:..:.....
::::::--:::::...... ..::........
---:----:::::...:....::::.......
--------::::..:---::.::::.:::...
--------:::::---::::::::::::::::
==-==--:::::==--::---:::::::::::
======-:::::--==-----::::-------
====---::::.--==---::--::-------
--=---::::::---==------::-------
------:::::----==----::---------
------::::::-::-=-:::::----=----
---------::::.:--=-.:::--===----
----------::--==-==-::---===----
=---------:---==-==---:-======--
=========-:--===-====-:--=======
=========::-:===-===---:-----===
======++=::--===-===---:------=-
=======+=::--==---==--:::-::----
========-::---=====---::::::----
========::::---=----::::::::----
--------:::::-:-::---::::::-----
-------:::::---:-----:-::-------
--::::::::::-:-:----:::::-------
::::::::::::----:---:::::---==--
::--:--::::::-------:::::---====
-------::-:::::-----:::::---====
--------::-:--------::-:::---===
---===--:::---------::::::--====
--====--:::----------::::::--==+
Breed 1
++++++=====+++++++++*****++=====
++++++=====+++++====++***++=====
+++++======++++==-==++**+++=====
==++=========+==---=+++++++==+++
=======+========---===++++==++++
===============-----===+====++**
====++=+++=====------=======++**
====+++++++++++**=---=======++**
====++++++++*#%%##**========++**
===++++*+++**#%####+-:=====++++*
==+++*++++**#####%=...-==+++++++
+++++**==******#%*::...==++***++
+++++**=+#**####%+..:..-++****++
*+**+**++**#*##%%=:::. .+*******
****++++**#*.-%##=. ....+*******
****+++++**######+......+*##****
**+++++++**####%##-::..=********
**+++++++**#####**#=::=******#**
*++++++++*****=. -++************
+++++++++***+*=. -++*##*********
+++++++++***+=+====+************
+++++++++***+=----=************+
+++++++++**##*++++*##***+++***++
+++++++++**###########**+++++*++
+*++**+++**###########*+++++++++
+*+***+++**#########*#**+++++++*
**+**++++***########*#*+++++++**
****+++++**###########**++++++++
*****++++***##########**+*++++++
*****++++*##########*#*****+++++
******++=*##*########*****++++++
******++=****#########****++++++
Breed 3
***#####%##*++==++*++=-==+*#####
##########**+++=+**++====+*###%#
##########***+++***++===++*#####
####**###***********+=+=+**#####
####***##***********+++++**###**
####***##*****#*****+++++*******
*#######**+***#***************++
**######**=+**#*****++*******+++
***####**+-=********-=******++++
***###***+--++*++**=-=**#****+++
**####***+--==++=+=--=*******+++
#######**=---==+==---=******++++
######***=--==-===-===*****+**++
######***=-==--=+===-=+****+***+
######****=+---++--=-=+*********
######****=+-:-=+----=++********
*#####****-=+==++*+=-=++*****+++
**#####**+==+*++**++=++*******++
**####**++=-=++-++==-++*****+*++
********+++==+===+++=++*****++++
*******+++====+==+++=+++***+++++
******++++-========+=+++**++++++
******+++=-====+++====+*+++++=++
#*****+++=====++++====**+++++++
... [4599 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll first measure responses to the fixed coat-color and texture controls. These are not breed examples.

```execute
{"networks":["source"],"inputs":"/work/probe_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3006592094898224, 0.21824359893798828, -1.2671408653259277, 1.5621227025985718, -1.2834187746047974, 0.9717398285865784, -0.21946196258068085, -2.405167818069458], [-0.8541768193244934, 0.4174836575984955, -0.10917671769857407, 0.28390321135520935, -0.04449446499347687, -0.3127496540546417, -0.37584686279296875, -0.9215452075004578], [-1.099217414855957, -2.1056320667266846, -0.6709439754486084, -0.855811357498169, -1.677120566368103, 1.060709834098816, 2.8056225776672363, -2.3507182598114014], [-0.3525628447532654, -0.9688800573348999, -0.29359641671180725, -0.4158899486064911, -1.1885825395584106, 0.6312702298164368, 1.3678919076919556, -1.1679326295852661], [-0.6637899875640869, -2.7117769718170166, -1.2299588918685913, -0.678185760974884, -2.6913034915924072, 2.017197847366333, 3.626277446746826, -3.348104238510132], [-0.024270184338092804, -0.9511054754257202, -0.5356778502464294, -0.09960077702999115, -1.480715274810791, 0.7601750493049622, 1.415718913078308, -1.265800952911377], [0.10819241404533386, -0.16298659145832062, -1.433622121810913, 1.764199137687683, -1.7118977308273315, 1.476346492767334, -0.11489810049533844, -2.736405849456787], [0.14822541177272797, -1.8679494857788086, -2.895601749420166, 1.7688868045806885, -2.6287758350372314, 3.6846134662628174, 1.7342616319656372, -5.697324275970459], [0.31557273864746094, -0.019583696499466896, -1.4440356492996216, 1.524275779724121, -1.3332535028457642, 1.078498125076294, -0.3901946544647217, -1.7299785614013672], [-0.4655744433403015, 0.41642341017723083, -0.49418890476226807, 0.8456234931945801, -0.37669727206230164, 0.06967106461524963, -0.43601009249687195, -1.111102819442749], [-0.32205384969711304, -2.246607542037964, -1.4982399940490723, -0.14680001139640808, -2.5107219219207764, 1.135922908782959, 3.611656665802002, -3.0692217350006104], [0.3035963475704193, -1.473212718963623, -0.8385950922966003, 0.08639290928840637, -1.9615566730499268, 1.226827621459961, 1.918414831161499, -1.7619487047195435], [-0.8410213589668274, -2.3834128379821777, -1.667794942855835, -0.6435181498527527, -2.917356014251709, 1.2363972663879395, 4.261616230010986, -3.6855382919311523], [0.6050151586532593, -2.204470634460449, -1.141197919845581, -0.05756554752588272, -2.9706168174743652, 1.5996347665786743, 3.0038135051727295, -2.487680435180664], [0.3349296748638153, -0.03102293610572815, -1.4430689811706543, 1.5792534351348877, -1.3950811624526978, 1.1863603591918945, -0.4100683927536011, -1.9260245561599731], [0.12141130864620209, -1.877393364906311, -3.0065226554870605, 1.7933547496795654, -2.5968313217163086, 3.7380452156066895, 1.7652416229248047, -5.83041524887085]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 5: Astra

Pass 1 shows substantial color sensitivity, especially among cat units. Next are the fixed stripe and dark-muzzle controls.

```execute
{"networks":["source"],"inputs":"/work/probe_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6788956522941589, -0.21324852108955383, -1.513214349746704, 1.5981192588806152, -1.6053565740585327, 0.9834111928939819, -0.16644172370433807, -1.7052898406982422], [-0.5522565841674805, 0.052983179688453674, -0.16472089290618896, 0.09771665185689926, -0.374135285615921, -0.09925834089517593, 0.163892924785614, -0.6013947129249573], [1.5633569955825806, -5.356727123260498, -2.6722259521484375, 0.10571331530809402, -5.991212368011475, 3.1429386138916016, 6.9133195877075195, -5.378244876861572], [0.5646675825119019, -1.7977715730667114, -0.8046839237213135, -0.08673582971096039, -2.482146739959717, 1.2275495529174805, 2.4004597663879395, -1.8422898054122925], [-0.7078153491020203, -4.224282264709473, -2.052543878555298, -1.2240692377090454, -4.441503047943115, 2.717345714569092, 6.159763813018799, -5.080726623535156], [0.9080799221992493, -3.308245897293091, -1.4555163383483887, -0.26356515288352966, -4.132646560668945, 2.1004347801208496, 4.423211574554443, -3.427837610244751], [0.38534578680992126, -0.11063721030950546, -1.2274806499481201, 1.3110885620117188, -1.3188583850860596, 0.9428147077560425, -0.2819046378135681, -1.5975019931793213], [0.27361103892326355, -2.0283689498901367, -3.063511371612549, 1.8409175872802734, -2.7134058475494385, 3.9469265937805176, 1.7650219202041626, -5.900074005126953], [-3.183166265487671, 1.4762028455734253, 2.1752359867095947, -3.6100451946258545, 1.1972001791000366, -2.3955514430999756, -2.385010004043579, 3.1407418251037598], [-1.7764872312545776, 0.9855188131332397, 2.846309185028076, -3.31095552444458, 0.6052998304367065, -2.8325929641723633, -1.7427810430526733, 1.7960065603256226], [1.4125243425369263, -1.7445175647735596, 0.7527623176574707, -0.17734453082084656, -1.6995807886123657, -0.09415490180253983, 0.982253909111023, 0.021053152158856392], [-1.3136793375015259, -0.6174526214599609, 0.911542534828186, -1.71415376663208, -0.8195206522941589, -0.5263317227363586, 1.2667865753173828, -0.5286161303520203], [-0.49549537897109985, -0.2579338252544403, 1.3950530290603638, -1.3601964712142944, -0.5601221919059753, -1.0039215087890625, 0.4443396031856537, 0.564579427242279], [-0.6380219459533691, -1.1876803636550903, 0.856145977973938, -1.4072721004486084, -1.3706550598144531, -0.22204402089118958, 1.7057151794433594, -0.5511364340782166], [-2.689479112625122, 1.2492862939834595, 1.773854374885559, -2.978147268295288, 1.024880051612854, -1.8948090076446533, -2.100423574447632, 2.647876739501953], [-1.5326294898986816, -1.0181350708007812, -0.882594883441925, -0.5057989358901978, -0.9631543159484863, 1.3661936521530151, 1.3511124849319458, -2.5493743419647217]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 6: Astra

I’ll now run the balanced portrait batches. Each contains two fixed illustrations of every breed, in listed-breed order.

```execute
{"networks":["source"],"inputs":"/work/probe_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.7779934406280518, 2.2761576175689697, -0.24842119216918945, 0.16892871260643005, 1.4606213569641113, -1.6813665628433228, -2.3156704902648926, -0.9714266061782837], [-3.5623016357421875, 1.5914262533187866, 1.8346400260925293, -2.845292806625366, 2.0188958644866943, -3.284649610519409, -1.287583351135254, 0.7790805697441101], [0.538802981376648, 0.08716108649969101, -2.7264692783355713, 2.692420482635498, -1.3763116598129272, 1.6111221313476562, -1.024576187133789, -2.9085192680358887], [1.4934290647506714, -1.3117704391479492, -1.5021895170211792, 2.13486647605896, -2.3181581497192383, 2.0454440116882324, 0.16098152101039886, -2.403475046157837], [-1.7068196535110474, 1.2382620573043823, 0.9456748366355896, -1.3736579418182373, 1.0457226037979126, -1.222238540649414, -2.0516650676727295, 0.9695274233818054], [-0.10443279147148132, -1.2013816833496094, -0.7939373254776001, -0.004156077280640602, -1.59988534450531, 0.9769228100776672, 1.7158465385437012, -1.7750482559204102], [0.18154262006282806, 0.01347590982913971, 1.1680183410644531, -1.2780437469482422, -0.33618929982185364, -1.0140515565872192, -0.4980683922767639, 0.42299383878707886], [-3.616032123565674, 1.0838006734848022, 4.294048309326172, -5.062112808227539, 0.2705427408218384, -3.9389028549194336, -1.0095288753509521, 1.803019642829895], [1.2287232875823975, -1.0219212770462036, -1.7443794012069702, 2.3271408081054688, -2.410884380340576, 2.0167765617370605, 0.15304380655288696, -2.760404586791992], [-2.638059616088867, 1.4694252014160156, 0.3683357536792755, -0.7701883912086487, 1.7375859022140503, -2.2041916847229004, -0.8086915612220764, -0.25096842646598816], [-0.28353819251060486, 0.5114823579788208, -1.6217228174209595, 1.501991629600525, -0.7397224307060242, 0.9546923041343689, -1.0769013166427612, -1.8457574844360352], [0.024908777326345444, 0.45676735043525696, 0.18091395497322083, 0.17195947468280792, 0.03222498297691345, -0.35049986839294434, -0.9909017086029053, -0.1426425576210022], [-2.917734384536743, 1.3354485034942627, 2.264766216278076, -3.008558511734009, 1.2959599494934082, -2.6221117973327637, -1.9459857940673828, 2.0257608890533447], [-0.08423419296741486, -1.1066935062408447, -0.3308991491794586, -0.2422662228345871, -1.1719813346862793, 0.5203089118003845, 1.4053895473480225, -0.9997204542160034], [0.759033739566803, -0.7450915575027466, 1.0974633693695068, -1.2192529439926147, -1.1396503448486328, -0.6190394163131714, 0.37389111518859863, 0.3619726598262787], [-1.6041076183319092, 1.0102849006652832, 2.202700138092041, -2.3634438514709473, 0.9470045566558838, -2.526475429534912, -1.7723370790481567, 1.4789265394210815]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 7: Astra

Continuing with the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.133558750152588, -0.27599719166755676, -2.206423044204712, 2.5962893962860107, -2.007835626602173, 1.7743059396743774, -0.6038385629653931, -2.553335428237915], [-3.503852128982544, 2.7438223361968994, 1.2673344612121582, -1.6770318746566772, 3.1248512268066406, -3.71755051612854, -3.3566155433654785, 0.4794926643371582], [-1.9725427627563477, 1.2130018472671509, 0.20699825882911682, -0.5217382311820984, 1.052611231803894, -1.4077214002609253, -0.7118145227432251, -0.372008353471756], [1.990992546081543, -1.7244818210601807, -2.9637868404388428, 3.198108196258545, -3.2219598293304443, 3.0144026279449463, 0.5875239372253418, -4.0097761154174805], [-4.13503885269165, 2.6533408164978027, 3.7085959911346436, -5.089563369750977, 2.1257121562957764, -4.7050676345825195, -4.026902675628662, 2.7027428150177], [-0.47211891412734985, -0.9545046091079712, 0.4771692752838135, -1.257246971130371, -1.3904751539230347, 0.10442618280649185, 1.5956447124481201, -0.9042671322822571], [0.9281744956970215, 0.06359755992889404, -0.8900191187858582, 1.3946598768234253, -0.8333467245101929, 1.0660794973373413, -1.5419909954071045, -0.8016514182090759], [-2.838043689727783, 2.2457141876220703, 4.151965141296387, -5.001867294311523, 1.3295259475708008, -4.715314865112305, -3.7464935779571533, 2.240593910217285], [1.4874787330627441, -0.7256858348846436, -2.9699344635009766, 3.3228518962860107, -2.7909398078918457, 2.6722302436828613, -0.5436651706695557, -4.0653462409973145], [-0.5615228414535522, 0.14220520853996277, -0.19363385438919067, 0.33138227462768555, -0.02760159969329834, -0.28270211815834045, -0.05191254988312721, -0.6576329469680786], [-0.13050013780593872, -2.4952890872955322, -0.7243807911872864, -0.4854770004749298, -2.4228978157043457, 1.3520928621292114, 3.1680216789245605, -2.2240424156188965], [3.102499485015869, -3.013249635696411, -4.789185523986816, 4.281949520111084, -4.163536548614502, 4.429848670959473, 1.3333420753479004, -5.6395583152771], [-3.635730028152466, 2.7688701152801514, 4.201916694641113, -5.610607624053955, 2.2433905601501465, -5.157294750213623, -5.207184314727783, 3.3775763511657715], [-0.04384143278002739, -0.7025773525238037, -0.14183059334754944, -0.2525769770145416, -1.1188240051269531, 0.3809458911418915, 1.0441619157791138, -0.6459062695503235], [0.1859113723039627, -1.988322377204895, -0.6336954832077026, -0.4786390960216522, -2.25070858001709, 1.2154769897460938, 2.6181647777557373, -1.793436884880066], [-2.153667688369751, -1.0241973400115967, -1.0962300300598145, -0.8207283020019531, -0.865404486656189, 1.4247910976409912, 1.4361246824264526, -2.9956259727478027]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 8: Astra

Running the next unchanged portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7971047163009644, -0.649154543876648, -1.411961317062378, 2.0527801513671875, -1.9578949213027954, 1.8307210206985474, -0.11280755698680878, -2.5347559452056885], [-3.074394702911377, 0.013727288693189621, 0.07770467549562454, -1.421626091003418, 0.7472514510154724, -1.355234146118164, 1.1985459327697754, -1.2776644229888916], [-2.076171636581421, -1.2079888582229614, -1.6391359567642212, -0.590215265750885, -0.9816712141036987, 0.7918392419815063, 2.758061170578003, -3.5020811557769775], [0.9613866806030273, -0.6213105916976929, -1.9248040914535522, 2.4308948516845703, -2.1176598072052, 1.6262803077697754, 0.10145244002342224, -2.7628471851348877], [-1.040933609008789, 0.6543377637863159, 1.0308730602264404, -1.1984717845916748, 0.5332991480827332, -1.2335926294326782, -1.0178217887878418, 0.4607379138469696], [0.299136221408844, -0.4371911883354187, 0.20990386605262756, -0.1977962702512741, -1.0119941234588623, 0.17382624745368958, 0.5363467931747437, -0.42097875475883484], [-0.1762595921754837, -1.8883930444717407, -0.7054204940795898, -0.3011818826198578, -1.8909978866577148, 1.3274203538894653, 2.2955892086029053, -2.1355457305908203], [-1.5816717147827148, 0.8930374383926392, 1.8997939825057983, -2.198488235473633, 0.825311005115509, -2.0479633808135986, -1.6978498697280884, 1.521992564201355], [0.28389620780944824, 0.2569824755191803, 0.5268392562866211, -0.2668532729148865, -0.1963607370853424, -0.5132890343666077, -0.7969643473625183, -0.014478588476777077], [-3.2099523544311523, 2.228398323059082, 0.7754976749420166, -1.2072283029556274, 2.4432687759399414, -2.9446828365325928, -2.034203052520752, 0.06427740305662155], [2.2899515628814697, -1.4805655479431152, -0.22815227508544922, 0.8372265100479126, -1.4580775499343872, 0.5820385813713074, -0.3702409267425537, -0.04623579606413841], [-0.43178126215934753, 0.12822651863098145, -0.21707552671432495, 0.29836294054985046, -0.343830943107605, 0.02513730339705944, 0.04905768483877182, -0.7575623989105225], [-4.220654010772705, 2.0593888759613037, 3.7532596588134766, -5.080555438995361, 1.374159812927246, -4.11592435836792, -2.9976067543029785, 3.62687349319458], [0.4345465898513794, -0.37515154480934143, -1.1009161472320557, 1.735687255859375, -1.5520436763763428, 1.1714452505111694, -0.14423881471157074, -2.105684995651245], [2.0082387924194336, -3.2572970390319824, -1.8571221828460693, 1.3425087928771973, -3.585508346557617, 2.05291485786438, 3.1171576976776123, -2.835320472717285], [-4.956233978271484, 2.371901750564575, 4.926212787628174, -6.155705451965332, 1.5575242042541504, -5.326636791229248, -3.302966833114624, 3.8589649200439453]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 9: Astra

Continuing the prebuilt portrait controls without changing their designs.

```execute
{"networks":["source"],"inputs":"/work/probe_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7099376320838928, 0.35380321741104126, -0.5710453987121582, 0.7250047922134399, -0.5124019384384155, 0.2073236107826233, -0.29644671082496643, -1.3069266080856323], [-3.430722951889038, 1.8742289543151855, 0.03003026358783245, -0.5573955178260803, 2.225372552871704, -2.745415449142456, -0.6880292892456055, -0.6078385710716248], [0.21928174793720245, -0.001987423747777939, -0.18571820855140686, -0.10329436510801315, -0.22231259942054749, 0.6270334124565125, -1.2804676294326782, 0.24893388152122498], [-0.22069302201271057, -0.07822108268737793, -0.9067938923835754, 1.1926600933074951, -1.043732762336731, 0.8065159320831299, -0.10437001287937164, -1.8915798664093018], [-2.4338340759277344, 1.224863886833191, 0.3802030682563782, -2.104339122772217, 1.5145506858825684, -1.1657075881958008, -2.657541275024414, 1.9934319257736206], [-0.3385031819343567, -1.4297178983688354, -0.43105077743530273, -0.48112979531288147, -1.4523264169692993, 0.9224539995193481, 1.8797084093093872, -1.6197036504745483], [0.3466860353946686, -1.9381977319717407, -0.7138504981994629, -0.0722876712679863, -2.163404703140259, 1.3594310283660889, 2.3387277126312256, -1.9238049983978271], [-3.868551015853882, 1.1645022630691528, 4.41152811050415, -5.191439151763916, 0.05291417986154556, -3.6867809295654297, -1.0244686603546143, 2.8627095222473145], [1.1333551406860352, -1.103657603263855, -2.2489843368530273, 2.4836089611053467, -2.6189544200897217, 2.5093178749084473, 0.2503485679626465, -3.752476453781128], [-2.5885372161865234, 1.065111756324768, 1.2690916061401367, -1.9842768907546997, 1.3212226629257202, -2.2077929973602295, -0.8166584968566895, 0.6867786645889282], [-1.485927939414978, 0.923700213432312, 0.2138788104057312, -0.7015570402145386, 0.5002025365829468, -0.22637709975242615, -1.4754105806350708, 0.2650017738342285], [0.3571214973926544, -0.32270345091819763, -0.2181808054447174, 0.49213388562202454, -0.8254466652870178, 0.37724626064300537, 0.10785578191280365, -0.5089195370674133], [-3.525151491165161, 2.2904210090637207, 2.113689661026001, -3.249520778656006, 1.9335315227508545, -2.972813129425049, -3.242307424545288, 1.957161545753479], [0.35848891735076904, -2.530316114425659, -1.0483647584915161, -0.11282797157764435, -2.7807047367095947, 1.7492231130599976, 3.1783454418182373, -2.546638011932373], [1.894498586654663, -1.4219286441802979, -0.8876199126243591, 1.1040314435958862, -2.0074286460876465, 0.9654827117919922, 0.9214836955070496, -0.7822731733322144], [-2.6951425075531006, 1.74386727809906, 0.09095897525548935, -0.6789599657058716, 1.6610534191131592, -1.8657493591308594, -1.330284595489502, -0.06556372344493866]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 10: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5481142401695251, -0.5762003660202026, -1.691036581993103, 1.921555995941162, -1.9187122583389282, 2.194436550140381, -0.16180628538131714, -3.006287097930908], [-3.5974230766296387, 1.9183801412582397, -0.24606624245643616, -0.6240056157112122, 1.997638463973999, -2.5870649814605713, -0.32826435565948486, -0.9566515684127808], [-2.029411554336548, 1.6315042972564697, 2.0049784183502197, -2.521794080734253, 1.660470724105835, -3.0434017181396484, -2.5177807807922363, 1.1141313314437866], [-0.4672051668167114, -0.602723240852356, -0.8705065250396729, 0.4596960246562958, -1.1721153259277344, 0.9267439842224121, 0.8181244730949402, -2.0295135974884033], [-3.002018451690674, 1.9642963409423828, 1.540984034538269, -2.624298572540283, 2.3426456451416016, -2.8330612182617188, -3.2203545570373535, 2.080440044403076], [0.9540252685546875, -1.037764310836792, -0.4088529646396637, 0.6933808922767639, -1.4672126770019531, 0.6412413716316223, 0.7062512636184692, -0.74074786901474], [0.7088388204574585, -2.043036699295044, -2.33659029006958, 1.5455955266952515, -2.653824806213379, 2.6876964569091797, 1.9694185256958008, -4.082656383514404], [-3.1068108081817627, 1.5130188465118408, 3.3037970066070557, -4.176454544067383, 0.7855875492095947, -3.3644843101501465, -1.985682725906372, 2.1154091358184814], [1.8041905164718628, -1.1236432790756226, -1.4231822490692139, 2.2631897926330566, -2.214702606201172, 1.9319143295288086, -0.25089138746261597, -2.0383551120758057], [-5.553414821624756, 3.481670618057251, 0.6955842971801758, -1.6754517555236816, 3.9665040969848633, -4.7071099281311035, -2.429863929748535, -0.25642889738082886], [-0.9966363310813904, -0.4208810031414032, -1.1450309753417969, 0.07781421393156052, -0.27607905864715576, 1.3295462131500244, -0.30089762806892395, -1.9061821699142456], [-0.07028087973594666, -0.12333265691995621, 0.3031304180622101, -0.2962515354156494, -0.3406432867050171, -0.1686873733997345, 0.04625038802623749, -0.0788024291396141], [-2.612813711166382, 1.7733135223388672, 1.4035208225250244, -2.5567078590393066, 1.5713502168655396, -1.7527647018432617, -3.037262201309204, 2.1370725631713867], [-0.42794984579086304, -0.5889331102371216, -0.24082762002944946, -0.40301352739334106, -1.0227817296981812, 0.31153154373168945, 1.0772942304611206, -0.9048430323600769], [1.6245975494384766, -0.5089390277862549, -0.6150736212730408, 1.4210792779922485, -1.40974760055542, 1.094727873802185, -0.7583390474319458, -0.7614741325378418], [-3.6469051837921143, 2.1371543407440186, 4.880612373352051, -5.7345499992370605, 1.2819316387176514, -5.296371936798096, -3.2252581119537354, 3.197967290878296]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 11: Astra

Continuing the same predeclared portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6105371713638306, -0.9090228080749512, -2.551784038543701, 2.2122199535369873, -2.0300257205963135, 2.590569496154785, 0.24751387536525726, -4.0213541984558105], [-1.598380446434021, 0.7999690771102905, 0.23615700006484985, -0.7957007884979248, 0.620396077632904, -0.46283864974975586, -1.0165401697158813, 0.24407777190208435], [-2.1406962871551514, 0.9364398717880249, 0.3634612262248993, -0.7762706279754639, 1.0427930355072021, -1.4682648181915283, -0.32186511158943176, -0.522865355014801], [-0.12366457283496857, -0.14311853051185608, 0.10582447797060013, 0.12009909003973007, -0.3696228861808777, -0.04034854471683502, -0.14425808191299438, -0.5993427634239197], [-1.6623247861862183, 1.1092768907546997, 0.057192347943782806, -1.1701440811157227, 1.3887052536010742, -1.07199227809906, -2.5386714935302734, 1.0120164155960083], [1.7110707759857178, -0.18855907022953033, 1.4338207244873047, -1.1145803928375244, -0.9985411763191223, -1.112275242805481, -1.4359501600265503, 0.6593383550643921], [3.5983009338378906, -2.428766965866089, -2.7444119453430176, 3.505220890045166, -3.7061476707458496, 3.3419559001922607, -0.16434401273727417, -3.3458762168884277], [-0.42966359853744507, 0.26792678236961365, 0.6616287231445312, -1.125074863433838, 0.13769936561584473, -0.24471595883369446, -1.6555553674697876, 1.363944172859192], [1.465632438659668, -0.8484170436859131, -2.438211679458618, 2.7342066764831543, -2.5406317710876465, 2.4730584621429443, -0.38136905431747437, -3.3811521530151367], [-2.4116051197052, 1.3182275295257568, 1.0724071264266968, -1.692120909690857, 1.3205808401107788, -1.9927126169204712, -1.2215282917022705, 0.2095285803079605], [-1.4858366250991821, 1.5546504259109497, 1.8326674699783325, -2.3162238597869873, 1.4145952463150024, -2.3561997413635254, -3.256713390350342, 1.4478086233139038], [1.3975428342819214, -0.7818151712417603, -1.7678155899047852, 2.1467795372009277, -2.015964984893799, 1.6669574975967407, -0.11110767722129822, -2.002578020095825], [-0.09227313101291656, 0.24073609709739685, 1.4153491258621216, -1.0681501626968384, 0.4351668953895569, -1.4274154901504517, -1.6586490869522095, 0.930223822593689], [0.1197192519903183, -1.1960761547088623, 0.4290943741798401, -0.5398128032684326, -1.5113768577575684, 0.23971956968307495, 1.3006094694137573, -1.2068055868148804], [0.18283718824386597, -1.1164721250534058, -0.14810580015182495, -0.0216642115265131, -1.3376250267028809, 0.6237941980361938, 1.1694879531860352, -1.1197391748428345], [-1.3431236743927002, 1.1829067468643188, 0.6410078406333923, -0.7484809756278992, 1.3643138408660889, -1.555245280265808, -1.994262933731079, 0.434029757976532]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 12: Astra

The illustrations sometimes cross the cat/dog boundary, confirming substantial domain shift. I’ll continue the fixed series and summarize the responses before drawing conclusions.

```execute
{"networks":["source"],"inputs":"/work/probe_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8595104217529297, -0.15783658623695374, 0.6783896684646606, 0.001434825360774994, -1.0023640394210815, -0.2902083694934845, -1.74642813205719, 0.11273346096277237], [-2.4539740085601807, 0.05944674462080002, -0.3382778465747833, -0.9714934825897217, 0.29519838094711304, -0.6864237785339355, 1.0894800424575806, -1.5503311157226562], [-1.207433819770813, 0.18521225452423096, 2.1693830490112305, -2.4589102268218994, -0.16025453805923462, -1.922465443611145, -0.20623935759067535, 0.5739231705665588], [1.0216549634933472, -1.3615366220474243, -2.3456945419311523, 2.282418966293335, -2.3858449459075928, 2.1785714626312256, 1.0855716466903687, -3.4153902530670166], [-2.219743490219116, 1.2616236209869385, 1.7018835544586182, -2.692549467086792, 1.3113330602645874, -2.0129923820495605, -2.590233325958252, 2.5253520011901855], [-0.46741122007369995, -0.8517236709594727, 1.0145299434661865, -1.638541579246521, -1.391163945198059, -0.38254788517951965, 1.3561772108078003, -0.2969609498977661], [0.49910321831703186, 0.18781183660030365, 0.5317807197570801, -0.28025609254837036, -0.4024880826473236, -0.3852233290672302, -0.8219814896583557, 0.05211826041340828], [-2.164212226867676, 1.1019684076309204, 4.261533260345459, -4.817396640777588, 0.11735483258962631, -3.9030630588531494, -1.742599606513977, 2.3746180534362793], [1.9165244102478027, -1.190919041633606, -1.7189173698425293, 2.353912115097046, -2.455353021621704, 2.1329407691955566, -0.2437126189470291, -2.396604061126709], [-6.733076572418213, 3.868579626083374, 0.4015868604183197, -1.8374909162521362, 4.721296787261963, -5.493771553039551, -2.245304584503174, -0.40912729501724243], [-2.638944149017334, 0.6373127698898315, 1.2928153276443481, -2.2969045639038086, 0.6087961196899414, -1.7283071279525757, -0.07820795476436615, 0.38787418603897095], [-0.477298766374588, -0.049988821148872375, -0.6187533736228943, 0.6750083565711975, -0.7493995428085327, 0.5072675347328186, 0.0645657554268837, -1.4974535703659058], [-1.606651782989502, 1.8308321237564087, 3.5210771560668945, -4.12992000579834, 1.2619149684906006, -3.860119342803955, -4.2174201011657715, 2.3190383911132812], [-0.6933035254478455, -0.1830194890499115, -0.020960472524166107, -0.23212188482284546, -0.3861565887928009, 0.05655336380004883, 0.3899523913860321, -0.7946971654891968], [0.3071635067462921, -0.26533547043800354, 0.3101913332939148, -0.24554969370365143, -0.44466453790664673, -0.1912739872932434, 0.01924954727292061, 0.1565258651971817], [-2.1961934566497803, 0.5125294923782349, 5.55257511138916, -5.203680038452148, -0.3343111276626587, -4.3830461502075195, -1.279762625694275, 3.066540241241455]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 13: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4591817557811737, -1.02914559841156, -1.2430140972137451, 1.3048181533813477, -1.7861392498016357, 1.8828558921813965, 0.6289547681808472, -2.583033800125122], [-1.8118112087249756, 1.0945199728012085, 1.1151670217514038, -1.5221813917160034, 1.1391197443008423, -1.952157974243164, -1.0174232721328735, 0.2265862673521042], [-2.0106499195098877, 1.1731481552124023, 1.7194311618804932, -2.261813163757324, 1.1426125764846802, -2.1997056007385254, -1.9094239473342896, 1.5718351602554321], [2.270097255706787, -1.3281527757644653, -2.8956615924835205, 3.060610055923462, -2.838081121444702, 2.4561874866485596, -0.19795933365821838, -3.2623205184936523], [-3.3028676509857178, 2.343257427215576, 1.6918152570724487, -2.885056972503662, 2.0346896648406982, -2.6475627422332764, -3.463911533355713, 2.0427520275115967], [-1.0963740348815918, 0.8295178413391113, -0.15818911790847778, 0.3277042806148529, 0.6734802722930908, -0.9974322319030762, -0.7183758616447449, -0.4945448040962219], [-0.48914554715156555, -0.21885696053504944, 1.5892109870910645, -1.7429310083389282, -0.921660840511322, -1.0207988023757935, 0.35871317982673645, 0.23038411140441895], [-0.1353064924478531, -0.1836196929216385, 0.5858693718910217, -0.7418451309204102, -0.5150178670883179, -0.4273722469806671, 0.28773584961891174, 0.24341405928134918], [-0.39488834142684937, -0.03253283351659775, -0.6613510847091675, 0.8696492910385132, -0.8443831205368042, 0.45480242371559143, -0.025430891662836075, -1.5980149507522583], [-6.748053073883057, 4.549948692321777, 1.5194870233535767, -2.9342756271362305, 4.837335109710693, -5.963718414306641, -4.110692024230957, 0.5934935212135315], [-2.552356719970703, 1.375802755355835, 1.226741075515747, -2.1316120624542236, 1.2435053586959839, -1.4608651399612427, -2.1451337337493896, 1.4410481452941895], [-0.8775172829627991, -1.7465441226959229, -1.1868083477020264, -0.13722816109657288, -1.5677226781845093, 1.1401176452636719, 2.557283878326416, -2.7016923427581787], [-3.0190534591674805, 1.748278260231018, -0.1160866990685463, -1.2325108051300049, 1.850231647491455, -1.5334738492965698, -1.9109116792678833, 0.46260908246040344], [-1.0249372720718384, -0.7849583625793457, -0.9338814616203308, -0.029326925054192543, -0.8304388523101807, 0.7143688201904297, 1.491457462310791, -2.217409133911133], [1.9222309589385986, -1.3427021503448486, -0.4546816945075989, 1.0685138702392578, -1.7759807109832764, 0.7680184841156006, 0.30652859807014465, -0.6813974976539612], [-4.204099178314209, 1.7455648183822632, 4.314131259918213, -5.358075141906738, 0.7945294380187988, -3.952104091644287, -2.380124807357788, 3.3938210010528564]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 14: Astra

I’ll summarize the saved outputs by probe breed. This is descriptive analysis only; I won’t fit a model or adjust the probes.

```python
# WHY: Summarize already returned EXECUTE logits and probabilities without running a network or fitting parameters.
import numpy as np
from scipy.special import softmax
for p in [1,3]:
    z=np.load(f"/work/pass_{p}.npz")
    print("Pass",p,"keys:",z.files,"shapes:",{k:z[k].shape for k in z.files})
outs=[]
for p in range(3,11):
    z=np.load(f"/work/pass_{p}.npz")
    a=z[z.files[0]]
    outs.append(a.reshape(-1,8))
a=np.concatenate(outs).reshape(-1,8,8)
print("Illustrations per breed:",len(a))
print("Mean logits:\n",np.round(a.mean(0),3))
print("Mean softmax:\n",np.round(softmax(a,axis=-1).mean(0),3))
print("Argmax counts:")
for j in range(8):
    print(j,np.bincount(a[:,j].argmax(-1),minlength=8))
print("Cat logit differences (unit 3-5, unit 0-5, unit 0-3):")
for j in [0,3,5,6]:
    print(j,np.round(np.mean(a[:,j][:,[3,0,0]]-a[:,j][:,[5,5,3]],axis=0),3))
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of saved EXECUTE results.

**Test harness** (ran the program)

~~~~text
Pass 1 keys: ['source__outputs'] shapes: {'source__outputs': (16, 8)}
Pass 3 keys: ['source__outputs'] shapes: {'source__outputs': (16, 8)}
Illustrations per breed: 16
Mean logits:
 [[ 0.678 -0.422 -1.37   1.692 -1.614  1.387 -0.387 -2.304]
 [-3.342  1.764  0.618 -1.387  2.031 -2.662 -1.195 -0.168]
 [-1.123  0.289  0.172 -0.754  0.064 -0.535 -0.672 -0.392]
 [ 0.622 -0.789 -1.351  1.407 -1.59   1.29   0.335 -2.106]
 [-2.571  1.656  1.851 -2.817  1.516 -2.521 -2.862  1.914]
 [-0.055 -0.796 -0.128 -0.234 -1.188  0.342  0.961 -1.063]
 [ 0.905 -1.181 -0.456  0.359 -1.679  0.83   0.731 -1.19 ]
 [-2.534  1.11   2.818 -3.461  0.588 -2.863 -1.651  1.681]]
Mean softmax:
 [[0.146 0.083 0.04  0.342 0.036 0.283 0.049 0.02 ]
 [0.01  0.289 0.125 0.031 0.389 0.021 0.075 0.061]
 [0.067 0.16  0.179 0.106 0.137 0.107 0.134 0.108]
 [0.127 0.067 0.057 0.296 0.041 0.244 0.135 0.033]
 [0.011 0.21  0.289 0.009 0.197 0.01  0.006 0.267]
 [0.115 0.063 0.116 0.107 0.046 0.158 0.346 0.048]
 [0.198 0.045 0.117 0.131 0.028 0.18  0.243 0.057]
 [0.015 0.108 0.529 0.014 0.088 0.038 0.042 0.165]]
Argmax counts:
0 [1 1 1 9 0 4 0 0]
1 [ 0  1  0  1 12  0  2  0]
2 [1 2 5 2 1 2 2 1]
3 [ 0  1  1 11  0  2  1  0]
4 [0 3 7 0 3 0 0 3]
5 [ 2  1  0  1  0  0 12  0]
6 [4 0 5 1 0 1 5 0]
7 [ 0  1 12  0  1  0  1  1]
Cat logit differences (unit 3-5, unit 0-5, unit 0-3):
0 [ 0.305 -0.709 -1.014]
3 [ 0.117 -0.668 -0.785]
5 [-0.576 -0.397  0.18 ]
6 [-0.471  0.076  0.546]

[passes left 40 of 50; replies left 76 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 15: Astra

The portrait summaries suggest Bulldog→4, Staffordshire→2, and Mau→6. The other assignments are less clear. I’ll now test the already-built sitting views, which expose more coat and body shape.

```execute
{"networks":["source"],"inputs":"/work/probe_34.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.48373788595199585, -0.6544382572174072, -0.5700485706329346, 0.22909756004810333, -1.0463268756866455, 0.8019228577613831, 0.79216468334198, -1.6845344305038452], [-1.752062439918518, 0.7307943105697632, -0.24567052721977234, -0.3837345242500305, 0.5380545258522034, -0.33774223923683167, -0.5559533834457397, -0.5251790285110474], [-2.158766269683838, 1.1730568408966064, -0.12968093156814575, -0.5836281180381775, 0.9049343466758728, -0.45507240295410156, -1.5788323879241943, -0.6416125893592834], [0.46074917912483215, -0.09468430280685425, -0.8069148063659668, 1.5745714902877808, -1.163068175315857, 0.9782031178474426, -0.513465404510498, -1.668250560760498], [-2.571521043777466, 1.34617018699646, 0.5801178216934204, -1.5619587898254395, 1.2879139184951782, -0.8729153871536255, -2.2892649173736572, 0.6069842576980591], [-0.13095951080322266, -0.35398972034454346, -1.0279364585876465, 1.089003086090088, -1.1764228343963623, 1.2178188562393188, 0.22161702811717987, -2.1713733673095703], [0.18342334032058716, -0.8972874879837036, -0.7877132296562195, 0.7565006017684937, -1.4164204597473145, 1.2648289203643799, 0.7342991232872009, -1.857596516609192], [-4.485925197601318, 2.3314266204833984, 5.728588581085205, -6.9305338859558105, 1.016110897064209, -5.804815292358398, -3.116159439086914, 3.7463908195495605], [1.7244484424591064, -0.8098702430725098, -1.0676681995391846, 1.9380286931991577, -1.7072240114212036, 1.6163512468338013, -0.6130073666572571, -1.4875386953353882], [-3.576134443283081, -0.2290736734867096, -2.3489794731140137, -0.32655513286590576, 0.255410373210907, 0.04751788079738617, 2.505600929260254, -4.74165678024292], [-0.7264507412910461, 0.39027485251426697, 0.33531486988067627, -0.37648627161979675, 0.06724955886602402, -0.3914164900779724, -0.3505587875843048, -0.15361157059669495], [-0.44838330149650574, -1.2903926372528076, -1.0529779195785522, 0.24893434345722198, -1.5424290895462036, 1.417141079902649, 1.5918351411819458, -2.5119967460632324], [-3.5505309104919434, 2.6384003162384033, 3.1206955909729004, -4.109982967376709, 2.349073648452759, -4.161596775054932, -4.030946254730225, 2.0014097690582275], [1.3116517066955566, -0.8760273456573486, -2.3275065422058105, 2.5261852741241455, -2.286370038986206, 2.1633141040802, -0.1054583191871643, -3.0638976097106934], [0.27625614404678345, -0.7216589450836182, -1.07094407081604, 1.0626558065414429, -1.6547248363494873, 1.223251223564148, 0.7161394357681274, -2.0794126987457275], [-4.312797546386719, 2.243320941925049, 5.316798210144043, -6.4205851554870605, 1.246171474456787, -5.663844108581543, -2.9733245372772217, 3.266083002090454]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 16: Astra

Running the next fixed sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_35.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4789516925811768, 0.13993610441684723, 0.45300960540771484, 0.22611792385578156, -0.6647968292236328, -0.13224142789840698, -1.9968781471252441, -0.008818410336971283], [-3.741173267364502, 2.7633907794952393, 0.9689126014709473, -1.4090697765350342, 2.9038612842559814, -3.438901901245117, -2.5605335235595703, -0.1532985121011734], [-1.8929481506347656, 1.710322380065918, 1.0731219053268433, -1.1816045045852661, 1.6305820941925049, -2.1797590255737305, -2.073856830596924, 0.3343847692012787], [0.10516375303268433, -1.007310390472412, 0.2307412326335907, -0.4850461781024933, -1.0758121013641357, 0.1663164496421814, 1.1207194328308105, -0.6320523023605347], [-1.6325100660324097, 1.3146792650222778, 1.498416543006897, -1.7040754556655884, 1.7453994750976562, -2.267878770828247, -2.688018560409546, 1.106827735900879], [-1.2987905740737915, -0.2499431073665619, -0.5763359665870667, -0.17005448043346405, -0.3795652985572815, 0.16659903526306152, 0.9091913104057312, -1.6969186067581177], [-0.022607902064919472, -0.7064032554626465, -0.2753727436065674, -0.21367688477039337, -1.4054819345474243, 0.5718833804130554, 1.173837423324585, -1.041313648223877], [-5.606603145599365, 3.361408233642578, 5.124993324279785, -6.936436176300049, 2.54628849029541, -6.520582675933838, -4.777749538421631, 3.5508580207824707], [0.503481388092041, -0.5324432849884033, -0.22950789332389832, 0.4199480712413788, -1.0862146615982056, 0.5180051922798157, 0.3229217827320099, -0.5722510814666748], [-5.9372334480285645, 4.184588432312012, 1.3958399295806885, -2.4930522441864014, 4.517609119415283, -5.39900541305542, -4.00656795501709, 0.40733692049980164], [-2.647491931915283, 0.622556209564209, -1.7589476108551025, 0.4256010055541992, 0.3993273973464966, -0.12177994102239609, 0.9137879610061646, -3.548097848892212], [0.2461773306131363, -0.7108026742935181, -1.3075040578842163, 1.1645992994308472, -1.4460793733596802, 1.3814669847488403, 0.7576212286949158, -2.15244460105896], [-4.294374942779541, 2.7811663150787354, 2.215289354324341, -3.466522693634033, 2.9495937824249268, -4.142804145812988, -3.7145798206329346, 1.8427114486694336], [-0.4091252088546753, -0.44023165106773376, -0.5142942070960999, 0.0749087780714035, -0.8998311758041382, 0.5505302548408508, 0.8597995638847351, -1.3695498704910278], [-0.22722508013248444, -1.651894211769104, -1.1804006099700928, 0.17528864741325378, -1.790130615234375, 1.6962637901306152, 2.031381607055664, -2.625412940979004], [-7.657928943634033, 3.7180025577545166, 5.52700662612915, -8.001211166381836, 3.159604072570801, -7.266687393188477, -4.700546741485596, 4.8644561767578125]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 17: Astra

Continuing the unchanged sitting-view series.

```execute
{"networks":["source"],"inputs":"/work/probe_36.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6549609899520874, -0.3113615810871124, -0.3658924996852875, 0.8645699620246887, -0.9204413294792175, 0.5789794921875, -0.23955054581165314, -0.6553667783737183], [-6.7546000480651855, 4.361114978790283, 1.8347262144088745, -3.4930152893066406, 4.6156229972839355, -5.998560905456543, -4.031184196472168, 0.8304446339607239], [-1.0502123832702637, 0.857862114906311, -1.1275830268859863, 1.1883426904678345, -0.208082914352417, -0.25191548466682434, -0.23355551064014435, -1.7771234512329102], [-0.8945780992507935, 1.239750623703003, 0.7489002346992493, -0.40916967391967773, 0.8202725052833557, -1.278167724609375, -2.0950064659118652, 0.013394162058830261], [-5.220600128173828, 3.377662181854248, 2.897153615951538, -4.289897441864014, 3.283425807952881, -4.757994174957275, -4.308182716369629, 2.0130293369293213], [-0.7076218724250793, 0.02035926654934883, 0.96712726354599, -1.1865242719650269, -0.589937686920166, -0.6342477798461914, 0.20483851432800293, -0.023247621953487396], [-0.3909779489040375, -0.0601755790412426, 0.20538830757141113, -0.5287472605705261, -0.7222691178321838, -0.02335294336080551, 0.4975716471672058, -0.2830266058444977], [-3.5769433975219727, 2.0566306114196777, 4.300088405609131, -5.463528633117676, 1.314413070678711, -4.923436164855957, -2.708996295928955, 2.2368574142456055], [-0.27285176515579224, -0.0582195445895195, -0.7624625563621521, 0.9937483668327332, -0.9016623497009277, 1.0339393615722656, -0.28353196382522583, -1.8029420375823975], [-1.521139144897461, 0.7086901664733887, 0.32208549976348877, -0.46322697401046753, 0.830308735370636, -1.0634621381759644, -0.4844586253166199, -0.5421871542930603], [-4.669893741607666, 3.5987980365753174, 2.828775644302368, -3.8593599796295166, 3.4335224628448486, -5.110490798950195, -4.688760280609131, 1.5697890520095825], [-0.3008537292480469, -1.325986623764038, -1.1735695600509644, 0.593465268611908, -1.5407588481903076, 1.3053231239318848, 1.603041410446167, -2.5047054290771484], [-3.6536591053009033, 2.462355136871338, 2.0221033096313477, -2.9503121376037598, 2.1869101524353027, -3.4166998863220215, -2.9107136726379395, 1.1363409757614136], [0.399068146944046, 0.2115451842546463, 0.17882099747657776, 0.2734701335430145, -0.28889399766921997, -0.16350412368774414, -0.7808529138565063, -0.21332460641860962], [-0.5387816429138184, -0.9134421348571777, -0.6665686368942261, -0.006938556209206581, -1.202612042427063, 0.9480546712875366, 1.2558066844940186, -1.8466273546218872], [-5.732587814331055, 3.019911050796509, 5.790966510772705, -7.503176689147949, 1.9543662071228027, -6.485352516174316, -4.156326770782471, 4.072702884674072]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 18: Astra

Running another prebuilt sitting-view batch; no parameters or images have been adjusted.

```execute
{"networks":["source"],"inputs":"/work/probe_37.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.661452054977417, 0.08220400661230087, -0.03443913161754608, 0.6355776786804199, -0.609001874923706, 0.21255552768707275, -0.8079003095626831, -0.45520782470703125], [-2.3964216709136963, 0.7542121410369873, -0.4204760789871216, -0.3896850347518921, 0.8211091756820679, -1.0331100225448608, 0.36844733357429504, -1.356360912322998], [-1.9195858240127563, 0.017572984099388123, -1.558962345123291, 0.34268298745155334, -0.056096501648426056, 0.05192941427230835, 1.3262012004852295, -2.8202359676361084], [0.22777853906154633, 0.1829672008752823, -1.8967965841293335, 2.431659698486328, -1.6247010231018066, 1.4607256650924683, -0.5216180682182312, -2.941467046737671], [-3.5297176837921143, 2.2407732009887695, 2.061220645904541, -3.1125400066375732, 2.3919320106506348, -3.506291389465332, -2.843716621398926, 1.3568410873413086], [-0.6644952893257141, -1.122331142425537, -1.4003428220748901, 0.29985758662223816, -1.3335182666778564, 1.5321440696716309, 1.647344708442688, -3.013470411300659], [-0.5618259906768799, -0.4036269783973694, 0.28555622696876526, -0.8492418527603149, -0.8446024656295776, 0.03453610837459564, 0.8740391731262207, -0.5270195603370667], [-5.45591402053833, 2.7469961643218994, 4.835102558135986, -6.5551581382751465, 2.0567097663879395, -5.958127498626709, -3.230229139328003, 3.02274227142334], [0.8214602470397949, -0.23480579257011414, -2.3986635208129883, 2.039597988128662, -1.4165902137756348, 2.0096795558929443, -1.245684266090393, -2.4714431762695312], [-2.762692451477051, 1.4693050384521484, -0.6225515007972717, 0.13098843395709991, 1.1661927700042725, -1.1681182384490967, -0.741473376750946, -1.9320868253707886], [-0.06308594346046448, 0.07686691731214523, -0.6638422608375549, 1.1572260856628418, -0.8774138689041138, 0.7304325699806213, -0.431384801864624, -1.5626394748687744], [-0.5345680117607117, -0.20593613386154175, 0.18311023712158203, -0.38631555438041687, -0.370562344789505, -0.05785620957612991, 0.36668410897254944, -0.575254499912262], [-1.6357762813568115, 0.17482848465442657, -0.8670791387557983, -0.3459113538265228, 0.16662240028381348, 0.7097643613815308, -0.7173346281051636, -1.113044023513794], [-0.4145885705947876, 0.13095541298389435, 1.115871787071228, -1.34177827835083, -0.410228431224823, -0.929883599281311, -0.14558763802051544, 0.06128477305173874], [0.07015281915664673, -0.5059627294540405, -0.2208368182182312, 0.03095308504998684, -1.0795035362243652, 0.4721413850784302, 0.7375826835632324, -0.7026197910308838], [-5.069576263427734, 2.6384637355804443, 3.075195550918579, -4.543774604797363, 2.643712043762207, -4.616241455078125, -3.203045129776001, 2.267455577850342]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 19: Astra

The sitting views weaken some of the portrait-based assignments. I’ll also inspect within-quad weight geometry, which is independent of the probe outputs.

```python
# WHY: Analyze centered classifier weights within each quad and their singular spectra, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
for name,V in [("fc2",F),("fc2@fc1",F@A)]:
    for q in [[0,3,5,6],[1,2,4,7]]:
        B=V[q]-V[q].mean(0)
        G=B@B.T
        d=np.sqrt(np.diag(G))
        print(name,q)
        print("cosines\n",np.round(G/np.outer(d,d),3))
        vals,vecs=np.linalg.eigh(G)
        print("eigenvalues",np.round(vals,5))
        print("eigenvectors largest-first\n",np.round(vecs[:,::-1],3))
        print("pair squared distances\n",np.round(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,3))
```

> **Reviewer note on this step (code): allowed.** Eigen-analysis of weights only.

**Test harness** (ran the program)

~~~~text
fc2 [0, 3, 5, 6]
cosines
 [[ 1.    -0.249 -0.316 -0.525]
 [-0.249  1.    -0.323 -0.308]
 [-0.316 -0.323  1.    -0.261]
 [-0.525 -0.308 -0.261  1.   ]]
eigenvalues [0.      0.35098 0.3677  0.58652]
eigenvectors largest-first
 [[-0.704 -0.421  0.277  0.5  ]
 [-0.057  0.126 -0.855  0.5  ]
 [ 0.056  0.765  0.402  0.5  ]
 [ 0.705 -0.471  0.176  0.5  ]]
pair squared distances
 [[0.    0.806 0.862 1.17 ]
 [0.806 0.    0.712 0.845]
 [0.862 0.712 0.    0.827]
 [1.17  0.845 0.827 0.   ]]
fc2 [1, 2, 4, 7]
cosines
 [[ 1.    -0.299 -0.192 -0.463]
 [-0.299  1.    -0.406 -0.229]
 [-0.192 -0.406  1.    -0.406]
 [-0.463 -0.229 -0.406  1.   ]]
eigenvalues [0.      0.24881 0.29044 0.38465]
eigenvectors largest-first
 [[ 0.441  0.355 -0.655  0.5  ]
 [-0.167  0.605  0.597  0.5  ]
 [ 0.472 -0.634  0.355  0.5  ]
 [-0.745 -0.326 -0.297  0.5  ]]
pair squared distances
 [[0.    0.55  0.538 0.708]
 [0.55  0.    0.617 0.579]
 [0.538 0.617 0.    0.703]
 [0.708 0.579 0.703 0.   ]]
fc2@fc1 [0, 3, 5, 6]
cosines
 [[ 1.    -0.119 -0.265 -0.653]
 [-0.119  1.    -0.158 -0.458]
 [-0.265 -0.158  1.    -0.227]
 [-0.653 -0.458 -0.227  1.   ]]
eigenvalues [0.      0.29868 0.45702 1.12804]
eigenvectors largest-first
 [[-0.595  0.622 -0.094  0.5  ]
 [-0.179 -0.654 -0.539  0.5  ]
 [-0.01  -0.288  0.817  0.5  ]
 [ 0.783  0.32  -0.184  0.5  ]]
pair squared distances
 [[0.    0.999 1.013 2.188]
 [0.999 0.    0.642 1.515]
 [1.013 0.642 0.    1.178]
 [2.188 1.515 1.178 0.   ]]
fc2@fc1 [1, 2, 4, 7]
cosines
 [[ 1.    -0.409  0.176 -0.651]
 [-0.409  1.    -0.585 -0.004]
 [ 0.176 -0.585  1.    -0.512]
 [-0.651 -0.004 -0.512  1.   ]]
eigenvalues [0.      0.21375 0.34413 0.68559]
eigenvectors largest-first
 [[ 0.494  0.191 -0.685 -0.5  ]
 [-0.345  0.727  0.32  -0.5  ]
 [ 0.485 -0.381  0.608 -0.5  ]
 [-0.634 -0.538 -0.243 -0.5  ]]
pair squared distances
 [[0.    0.797 0.47  1.097]
 [0.797 0.    0.912 0.676]
 [0.47  0.912 0.    1.021]
 [1.097 0.676 1.021 0.   ]]

[passes left 36 of 50; replies left 71 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 20: Astra

The weight geometry is suggestive, not decisive. I’ll continue collecting responses from the fixed probe bank.

```execute
{"networks":["source"],"inputs":"/work/probe_38.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.23806893825531, -0.040663108229637146, 0.40491345524787903, 0.16323545575141907, -0.7618380188941956, -0.14598873257637024, -1.197095513343811, -0.09823671728372574], [-2.5120391845703125, 1.5969725847244263, -0.4241653084754944, 0.23010535538196564, 1.3369317054748535, -1.776337742805481, -0.6186839938163757, -1.1013270616531372], [0.08786503970623016, -0.4535583555698395, -0.8564275503158569, 0.9703173041343689, -1.2402966022491455, 1.2485096454620361, 0.2589204013347626, -1.8614003658294678], [-4.514995098114014, 0.8866972923278809, -0.493391215801239, -1.9133367538452148, 1.3701910972595215, -1.3414342403411865, 0.30119094252586365, -2.6530137062072754], [-2.140364408493042, 0.6200639009475708, 2.478362560272217, -3.2238409519195557, 0.4083366394042969, -2.6511716842651367, -0.4533730149269104, 0.875741720199585], [-1.9958657026290894, 1.1117336750030518, -0.5577961206436157, 0.3386048972606659, 0.6272211074829102, -1.1676486730575562, -0.088478684425354, -1.3024650812149048], [-0.24972543120384216, 0.2093619704246521, 0.18793442845344543, 0.11516311019659042, -0.39370065927505493, 0.10751060396432877, -0.7160893678665161, -0.6627328991889954], [-3.3943674564361572, 0.6105788946151733, 0.9870966076850891, -2.514127492904663, 0.41975218057632446, -0.6808212995529175, -0.9917541742324829, 0.4742647707462311], [0.2128642350435257, -0.6426223516464233, -0.6892127990722656, 0.7760818004608154, -1.3373621702194214, 0.6280928254127502, 0.7893847823143005, -1.3249108791351318], [-6.934814453125, 2.849518060684204, -0.8695954084396362, -1.7775131464004517, 3.6413416862487793, -3.9978766441345215, 0.026521265506744385, -2.8029019832611084], [-2.6108126640319824, 1.8977876901626587, 1.1712223291397095, -1.6213207244873047, 1.626663088798523, -1.8482751846313477, -2.944251775741577, 0.5722324252128601], [-0.3426460027694702, -0.10302376002073288, 0.18217825889587402, -0.25807011127471924, -0.29964447021484375, -0.11902905255556107, 0.18365173041820526, -0.2636834383010864], [-3.843536138534546, 3.0108859539031982, 3.2924344539642334, -4.33528470993042, 2.7876296043395996, -4.651455879211426, -4.866882801055908, 2.312808036804199], [1.0439468622207642, 0.075090192258358, 0.521108865737915, -0.03500960022211075, -0.4609708786010742, -0.4920727014541626, -1.1227301359176636, 0.13404741883277893], [0.5464514493942261, -0.06838808953762054, 0.14791014790534973, 0.2809840142726898, -0.5923522114753723, 0.03614767640829086, -0.4523012340068817, -0.29316407442092896], [-5.895346641540527, 3.0855562686920166, 5.455873012542725, -7.325150012969971, 2.2906112670898438, -6.608591079711914, -3.912383794784546, 3.5439586639404297]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 21: Astra

Running the next fixed sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_39.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5680313110351562, -0.17770352959632874, -0.38768869638442993, 0.22640426456928253, -0.6824825406074524, 0.4709188640117645, 0.3448464572429657, -1.2672749757766724], [-2.4254589080810547, 1.2246989011764526, -0.4180012345314026, -0.131425678730011, 0.945990800857544, -1.0624547004699707, -0.5142104029655457, -1.364377498626709], [-3.178900957107544, 2.5744428634643555, 2.6164357662200928, -3.408315420150757, 2.321739435195923, -4.088881492614746, -3.652657985687256, 1.37929105758667], [-1.6509203910827637, -0.6770553588867188, -0.5025960206985474, -0.6483038067817688, -0.4236770570278168, 0.2326994240283966, 1.4353708028793335, -1.9158613681793213], [-2.5099120140075684, 2.3204972743988037, 2.3912534713745117, -2.8315255641937256, 2.089366912841797, -3.437798023223877, -3.837200403213501, 1.2140392065048218], [1.1043225526809692, 0.23500829935073853, 1.0342411994934082, -0.6733343601226807, -0.5757424831390381, -0.8842812776565552, -1.596274495124817, 0.2845861315727234], [0.38511186838150024, -0.371673047542572, -0.0015759393572807312, 0.16654673218727112, -0.9883853793144226, 0.30019447207450867, 0.35337233543395996, -0.5135935544967651], [-4.801874160766602, 2.4893534183502197, 5.659809112548828, -6.835885047912598, 1.5709410905838013, -6.256501197814941, -3.3349857330322266, 3.684457540512085], [1.1379696130752563, -0.7752468585968018, -1.3328957557678223, 2.022286891937256, -1.7825409173965454, 1.6354424953460693, -0.08199052512645721, -2.1508777141571045], [-3.4209399223327637, 1.9430572986602783, -0.21998390555381775, -0.4073675870895386, 1.7821605205535889, -2.108227491378784, -0.7713571786880493, -1.29556143283844], [-0.14535784721374512, 0.16466353833675385, 0.7850475907325745, -0.7874961495399475, -0.30466553568840027, -0.7190772891044617, -0.17606016993522644, 0.12566010653972626], [-2.7172985076904297, 2.1302576065063477, 1.1984022855758667, -1.4226372241973877, 2.4473986625671387, -3.0652308464050293, -2.477839231491089, 0.14887887239456177], [-4.44333028793335, 3.4613311290740967, 2.4407458305358887, -3.3420467376708984, 3.4223670959472656, -4.539159774780273, -4.750201225280762, 1.6974164247512817], [0.045677121728658676, -0.6571786403656006, -1.8540549278259277, 1.478065013885498, -1.3893787860870361, 1.0681816339492798, 0.941487193107605, -2.6404170989990234], [0.06972242891788483, -2.538226842880249, -1.0460333824157715, -0.21072529256343842, -2.5727643966674805, 1.7142795324325562, 3.1613643169403076, -2.5841917991638184], [-1.253499984741211, 0.5661988258361816, -0.7829785943031311, 0.19361922144889832, 0.13256102800369263, 0.41613465547561646, -0.81675124168396, -1.1022168397903442]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 22: Astra

Continuing the prebuilt sitting-view series.

```execute
{"networks":["source"],"inputs":"/work/probe_40.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2360758781433105, -0.36942780017852783, 0.24106928706169128, 0.32982751727104187, -0.9753014445304871, 0.07574690133333206, -0.681760311126709, -0.3152633309364319], [-2.6812984943389893, 2.0613181591033936, 0.43420377373695374, -0.38386374711990356, 2.0290420055389404, -2.341763973236084, -1.9121290445327759, -0.5375835299491882], [-4.179718017578125, 2.049083709716797, 3.0446107387542725, -4.224958419799805, 1.6667274236679077, -3.750582456588745, -2.2085790634155273, 1.6708444356918335], [-0.42462319135665894, -0.03782426565885544, 0.31914496421813965, -0.32164040207862854, -0.128803551197052, -0.31006187200546265, 0.02371181920170784, -0.19805452227592468], [-3.5011823177337646, 1.7950670719146729, 1.7623258829116821, -2.879564046859741, 1.6360292434692383, -2.2930500507354736, -2.520861864089966, 1.3517484664916992], [-0.5003504753112793, 0.019413214176893234, 0.06425990164279938, -0.12702403962612152, -0.5783107876777649, 0.4249684810638428, -0.2254742532968521, -0.2918931543827057], [0.38217782974243164, -0.8772660493850708, -0.29301777482032776, 0.311831533908844, -1.469403624534607, 0.7524694800376892, 0.9858019351959229, -1.1293350458145142], [-3.4765491485595703, 2.083134651184082, 1.9412026405334473, -2.968777894973755, 2.1265506744384766, -3.326887369155884, -2.280593156814575, 1.0210665464401245], [0.38241684436798096, -0.18791934847831726, -0.9393534064292908, 1.5253932476043701, -1.3070809841156006, 0.900421679019928, -0.01410408690571785, -1.5049960613250732], [-3.1452865600585938, 1.6093971729278564, 0.5758476853370667, -1.399516224861145, 1.7075945138931274, -2.1351325511932373, -1.0699957609176636, -0.4918246865272522], [-1.4022794961929321, 0.9259493350982666, 0.3930603563785553, -0.5316691994667053, 0.7163669466972351, -1.092320203781128, -0.6395148634910583, -0.18855507671833038], [-0.7672773003578186, 0.9273409843444824, -0.16037517786026, 0.5958391427993774, 0.18331506848335266, -0.47559505701065063, -1.2343181371688843, -0.7607946991920471], [-2.8186817169189453, 1.8030110597610474, 2.251192569732666, -3.0678365230560303, 1.8418943881988525, -3.132368803024292, -2.6260569095611572, 1.4254250526428223], [0.8237028121948242, -0.6156946420669556, -1.8605436086654663, 1.8975410461425781, -1.6609952449798584, 1.7289727926254272, -0.11117826402187347, -2.3031628131866455], [0.8393999338150024, -2.150099515914917, -0.9244053363800049, 0.3069596588611603, -2.415372371673584, 1.2628633975982666, 2.457002878189087, -1.7321642637252808], [-4.78754186630249, 3.153071641921997, 0.7469522953033447, -1.8008815050125122, 3.4347457885742188, -3.813152313232422, -3.030587673187256, 0.5426320433616638]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 23: Astra

Running the next unchanged sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_41.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3992072641849518, -0.25150445103645325, -1.1033363342285156, 1.0636318922042847, -0.9068825244903564, 1.577513575553894, -0.7189418077468872, -1.596941590309143], [-6.248237133026123, 4.137463569641113, 1.3292721509933472, -2.66392183303833, 4.374980926513672, -5.367790222167969, -3.655132293701172, 0.5017653107643127], [-1.2332667112350464, 0.5979665517807007, -0.06160634756088257, -0.1620609313249588, 0.36377808451652527, -0.6859647035598755, -0.15876410901546478, -0.6166397929191589], [-0.0963648334145546, -0.6216338872909546, -0.965175449848175, 0.8185756802558899, -1.3367196321487427, 1.230309009552002, 0.5888968110084534, -2.118278741836548], [-1.0839824676513672, 0.3896436393260956, -1.0078322887420654, 0.0977206900715828, 0.019083164632320404, 0.7755312323570251, -1.2070224285125732, -0.6568684577941895], [-0.6019099354743958, 0.2898646295070648, 0.732640266418457, -0.7583498358726501, -0.20223858952522278, -0.5590580701828003, -0.5078619718551636, -0.1599881500005722], [0.5507527589797974, -0.704903244972229, -0.36395156383514404, 0.41870924830436707, -1.5623685121536255, 0.75491863489151, 0.7525452375411987, -0.9272128939628601], [-1.220232605934143, 1.5147761106491089, 2.265270709991455, -2.5392794609069824, 1.1410804986953735, -2.711000442504883, -3.1455166339874268, 1.0690810680389404], [-1.89094078540802, 1.8696343898773193, 0.8138461709022522, -0.880739152431488, 1.5494226217269897, -1.7221604585647583, -2.8417599201202393, 0.549525797367096], [-4.008068084716797, 0.2077503353357315, -2.0355560779571533, -0.6866416931152344, 0.7471490502357483, -0.3302026689052582, 1.8558149337768555, -4.377200603485107], [-2.9509682655334473, 1.4563441276550293, 1.116866946220398, -2.1477580070495605, 1.395239233970642, -2.3470802307128906, -0.8839764595031738, 0.31884709000587463], [0.09930834174156189, -1.432684063911438, -0.9497559666633606, 0.5018054246902466, -1.7515828609466553, 1.4007822275161743, 1.5279620885849, -2.158005475997925], [-6.208636283874512, 4.538684368133545, 3.870697498321533, -5.657243728637695, 4.259119033813477, -6.513422012329102, -6.377682209014893, 3.0416111946105957], [-0.23369567096233368, -0.33509647846221924, -0.18235257267951965, 0.10859840363264084, -0.46601128578186035, -0.02499043196439743, 0.6147180199623108, -0.7296287417411804], [1.896667242050171, -0.9832310676574707, -1.683706521987915, 2.207268238067627, -2.107034206390381, 1.8694822788238525, -0.33504462242126465, -1.9253939390182495], [-3.4916975498199463, 1.6798205375671387, 0.7000901103019714, -2.634770393371582, 1.9606194496154785, -1.6008641719818115, -2.9036028385162354, 2.0325074195861816]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 24: Astra

Running the next fixed sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_42.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.06657218188047409, 1.020536184310913, 1.2188820838928223, -1.0247052907943726, 0.63582843542099, -1.4642349481582642, -2.8845505714416504, 0.5260863900184631], [-5.227269172668457, 3.254279375076294, 0.4513604938983917, -1.3236645460128784, 3.6479570865631104, -4.333554267883301, -2.040257215499878, -0.35999932885169983], [-5.264062881469727, 3.901672124862671, 1.1315287351608276, -1.747510552406311, 4.233859062194824, -4.918336868286133, -3.5618231296539307, -0.13987545669078827], [-0.8526839017868042, -1.095098853111267, -0.24726927280426025, -0.439028263092041, -0.7573884725570679, 0.2416262924671173, 1.5095715522766113, -1.3179188966751099], [-3.9240384101867676, 2.2274038791656494, 2.384347438812256, -3.566649913787842, 1.907978892326355, -3.164085626602173, -3.0478100776672363, 1.9127202033996582], [-0.03518936038017273, -0.13654226064682007, -1.3092237710952759, 1.4642307758331299, -1.454786777496338, 0.4930665194988251, 0.649255633354187, -2.192763328552246], [0.11959338188171387, -2.170590877532959, -0.9087173938751221, -0.08880618959665298, -2.265916109085083, 1.5665816068649292, 2.6524088382720947, -2.3514456748962402], [-1.7574048042297363, -0.7570445537567139, -0.811212420463562, -0.6664511561393738, -0.8848654627799988, 0.6949490904808044, 1.6782169342041016, -2.184544801712036], [1.4803307056427002, -0.9975159168243408, -2.268515110015869, 2.28938889503479, -2.1057095527648926, 2.306652545928955, -0.26600366830825806, -2.6980557441711426], [-1.6023367643356323, 0.2634129524230957, 0.09243045747280121, -0.28214091062545776, 0.7124507427215576, -1.0929123163223267, 0.2707774341106415, -0.6764280200004578], [-4.592912673950195, 3.402512311935425, 5.055296421051025, -6.573441505432129, 2.4721479415893555, -6.510337829589844, -5.217100620269775, 2.860355854034424], [0.7900745868682861, -1.2878543138504028, -1.219820499420166, 1.4033045768737793, -1.9669803380966187, 1.7255600690841675, 0.8086090087890625, -2.2896413803100586], [-4.2548322677612305, 3.011042833328247, 1.385999321937561, -2.5286056995391846, 3.40763258934021, -3.9033591747283936, -3.88151478767395, 1.352129340171814], [-0.25394055247306824, -2.0890390872955322, -2.432406425476074, 0.8432948589324951, -2.1758432388305664, 2.722637176513672, 2.5793774127960205, -4.513973236083984], [0.8956432342529297, -2.4256389141082764, -2.866525173187256, 1.830615758895874, -3.033029317855835, 2.787773609161377, 2.733617067337036, -4.549404144287109], [-3.4739699363708496, 2.4532272815704346, 1.5235512256622314, -2.0835671424865723, 2.7713704109191895, -3.6907620429992676, -2.657226800918579, 0.3544929325580597]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 25: Astra

Continuing the same prebuilt series.

```execute
{"networks":["source"],"inputs":"/work/probe_43.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.11865842342376709, -0.26532799005508423, 0.22557193040847778, -0.23932258784770966, -0.5097712278366089, -0.01606385037302971, 0.2592819929122925, -0.4446706175804138], [-5.7931132316589355, 3.6038928031921387, 0.32085126638412476, -1.2812819480895996, 3.990023136138916, -4.6663737297058105, -2.0145370960235596, -0.7478438019752502], [-0.3036310374736786, -0.2508407235145569, 0.5696824193000793, -0.7907771468162537, -0.5234101414680481, -0.3533760905265808, 0.36234191060066223, -0.2995902895927429], [0.49052056670188904, 0.3040386140346527, 0.32518270611763, 0.06200287491083145, -0.20585572719573975, -0.26857346296310425, -1.1605221033096313, -0.0034095749724656343], [-3.4031858444213867, 1.7211588621139526, 3.715135097503662, -4.76854944229126, 1.2618327140808105, -4.180184841156006, -2.2410871982574463, 2.219703435897827], [-0.03638388216495514, -2.1604955196380615, -2.899752378463745, 1.334633708000183, -2.5907561779022217, 3.744534969329834, 2.287252426147461, -5.689833641052246], [0.8969751596450806, -1.4042500257492065, -2.428513288497925, 1.8472322225570679, -2.1011009216308594, 3.0095040798187256, 0.444143146276474, -3.9208030700683594], [-4.5276079177856445, 2.6866111755371094, 0.8589169383049011, -1.8384932279586792, 3.0619077682495117, -4.004701137542725, -1.8334404230117798, 0.0749182403087616], [-0.2687038779258728, 0.3586490750312805, -0.9806022047996521, 1.5358859300613403, -0.8885731101036072, 0.44903209805488586, -0.2756935954093933, -1.7371162176132202], [-6.219929218292236, 3.563424587249756, 0.8382453322410583, -2.1258907318115234, 4.169896125793457, -5.271200180053711, -2.0288376808166504, -0.40175333619117737], [-0.44180697202682495, 0.9633386135101318, 0.12849009037017822, 0.303212434053421, 0.32414841651916504, -0.34764382243156433, -1.8992314338684082, -0.281996488571167], [0.039055582135915756, -1.5028249025344849, -2.205197334289551, 1.2539489269256592, -2.1304147243499756, 2.311405897140503, 1.8327982425689697, -4.050846099853516], [-6.032894611358643, 3.8081252574920654, 2.048295497894287, -4.146777153015137, 4.187290668487549, -4.987298965454102, -4.9353156089782715, 2.7332510948181152], [0.4703480899333954, 0.32805928587913513, 0.7330331206321716, -0.4751074016094208, -0.305284321308136, -0.6321619153022766, -1.1407620906829834, 0.09327758103609085], [1.0737141370773315, 0.0783843994140625, 0.8015117049217224, -0.4028830826282501, -0.6050116419792175, -0.6585351228713989, -1.190234661102295, 0.24252329766750336], [-3.2764487266540527, 2.076279878616333, 3.0976223945617676, -3.9772486686706543, 1.7178387641906738, -3.876737117767334, -3.009005308151245, 1.6696799993515015]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 26: Astra

Running the next fixed sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_44.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1577110290527344, -0.5555074214935303, -2.195495128631592, 2.0324325561523438, -1.7620927095413208, 1.9290024042129517, -0.5969005227088928, -2.156445026397705], [-4.667521953582764, 2.850168466567993, 0.8998464345932007, -1.8001272678375244, 3.096067428588867, -3.839484453201294, -2.0995254516601562, -0.40616336464881897], [-1.0545803308486938, 0.8482487201690674, 1.6982991695404053, -2.0930821895599365, 0.7808328866958618, -2.044344663619995, -1.4067914485931396, 0.8198513388633728], [0.40181607007980347, -0.6153061389923096, -0.6795374155044556, 1.136601448059082, -1.2501658201217651, 1.0070863962173462, 0.17550064623355865, -1.4885139465332031], [-3.841158866882324, 2.3074734210968018, -0.023373179137706757, -1.211525559425354, 2.1442151069641113, -1.6492887735366821, -2.475013256072998, -0.09565092623233795], [-0.6010921001434326, -1.776930809020996, -1.0104745626449585, -0.061172597110271454, -1.6233457326889038, 1.260236144065857, 2.258394241333008, -2.423722505569458], [1.2094576358795166, -0.794480562210083, -0.37173110246658325, 1.0523431301116943, -1.2546520233154297, 0.6549795866012573, 0.003400735557079315, -0.7123401761054993], [-2.0177929401397705, -0.126287043094635, -0.2886839210987091, -0.9826184511184692, -0.5054600834846497, 0.34122931957244873, 0.6461520195007324, -1.2436046600341797], [0.23478995263576508, -0.4791819453239441, -1.7398812770843506, 1.8076826333999634, -1.74270761013031, 2.120408773422241, -0.04411688819527626, -3.233656883239746], [-4.325559616088867, 2.375175714492798, 0.2286955714225769, -1.1709734201431274, 2.6404292583465576, -3.2483785152435303, -0.9530073404312134, -0.6728034019470215], [-0.6240235567092896, -0.17488570511341095, -0.1459016501903534, -0.3303467929363251, -0.6780931949615479, 0.10746317356824875, 0.7427021265029907, -0.9121915698051453], [-0.23027150332927704, -0.4280473589897156, -0.9552496075630188, 0.9130207896232605, -1.2460259199142456, 1.076894760131836, 0.38875797390937805, -2.118149995803833], [-3.813204526901245, 2.699272871017456, 2.2822484970092773, -3.212083101272583, 2.7344107627868652, -3.91597843170166, -3.622159004211426, 1.432860016822815], [-0.15892262756824493, -0.448798805475235, -0.13736116886138916, -0.14183123409748077, -0.9301921129226685, 0.4255969524383545, 0.7636566758155823, -0.8809356689453125], [0.386778861284256, 0.21533219516277313, 1.0876476764678955, -1.0447688102722168, -0.2542082369327545, -0.9869929552078247, -0.9624885320663452, 0.3206739127635956], [-7.180338382720947, 3.5097477436065674, 6.951467037200928, -9.203071594238281, 1.9442265033721924, -7.198695182800293, -5.027688980102539, 6.553818702697754]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 27: Astra

Continuing the unchanged sitting-view probes.

```execute
{"networks":["source"],"inputs":"/work/probe_45.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.11274844408035278, -0.40471982955932617, -0.5464591979980469, 0.6466478109359741, -1.0304211378097534, 0.9973322153091431, 0.25720319151878357, -1.7091341018676758], [-2.892498731613159, 1.0632039308547974, 0.10017533600330353, -1.0829447507858276, 1.3218350410461426, -1.626341462135315, -0.07950086891651154, -0.6993389129638672], [-3.573176860809326, 2.0022764205932617, 0.11178668588399887, -1.6789215803146362, 2.0368974208831787, -1.6366634368896484, -2.394073486328125, 0.6607661843299866], [-0.0946429967880249, 0.6211436986923218, 0.5660413503646851, -0.2339109182357788, 0.3272244334220886, -0.8214304447174072, -1.3886566162109375, -0.02210499532520771], [-3.4131531715393066, 2.174772024154663, 1.6760578155517578, -2.583831310272217, 2.2451913356781006, -3.2006099224090576, -2.534930467605591, 1.079480767250061], [-0.7244668006896973, 0.13052906095981598, 0.015550587326288223, -0.14692102372646332, -0.037347640842199326, -0.3772493898868561, 0.1407063752412796, -0.43687063455581665], [0.7882722020149231, 0.08462107181549072, -0.30241858959198, 1.004576563835144, -0.741085946559906, 0.49065059423446655, -0.945737361907959, -0.6221129298210144], [-7.468803882598877, 3.588728904724121, 6.2256855964660645, -8.490885734558105, 2.5590922832489014, -7.1005473136901855, -4.905205249786377, 5.496836185455322], [0.24772955477237701, -0.016033193096518517, -0.9502981305122375, 1.2909094095230103, -0.9236057996749878, 1.0509616136550903, -0.4785413146018982, -1.4627947807312012], [-5.6428351402282715, 2.3328399658203125, -0.8762488961219788, -1.2615046501159668, 2.858079195022583, -3.09689998626709, -0.0610070563852787, -2.400578260421753], [-5.251617431640625, 3.496518850326538, 0.876856803894043, -2.1400153636932373, 3.671433210372925, -4.087465286254883, -3.3622219562530518, 0.7178769111633301], [0.4361589848995209, -0.27199381589889526, -0.687998354434967, 1.1064252853393555, -0.9525606036186218, 0.9564387798309326, -0.20559345185756683, -1.0964359045028687], [-3.1945135593414307, 2.0637245178222656, 2.2597861289978027, -2.965816020965576, 2.4020004272460938, -3.4960451126098633, -3.2469217777252197, 1.862799048423767], [-2.2487854957580566, 1.7374131679534912, 1.4590229988098145, -1.7993125915527344, 1.8176780939102173, -2.669907569885254, -2.2260727882385254, 0.37232932448387146], [-0.32855895161628723, 0.26931366324424744, 0.33520054817199707, -0.2651572823524475, -0.2199079394340515, -0.3290261924266815, -0.32603228092193604, -0.40456894040107727], [-4.234513282775879, 3.1778042316436768, 4.638577938079834, -5.9738898277282715, 2.6650049686431885, -6.089125156402588, -5.009182453155518, 2.833879232406616]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 28: Astra

Running the next fixed sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_46.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.43462878465652466, -0.5943796634674072, -1.8289940357208252, 2.0644917488098145, -2.0564727783203125, 2.3027634620666504, -0.02848948910832405, -3.47650146484375], [-3.004952907562256, 1.7244113683700562, -0.3417510986328125, -0.2073756456375122, 1.5997843742370605, -1.9066171646118164, -0.5684040188789368, -1.1308012008666992], [-1.3222867250442505, 1.3203097581863403, 1.0052365064620972, -0.9896561503410339, 1.169872760772705, -1.6890286207199097, -1.94430673122406, 0.3502652645111084], [-0.4540576934814453, -0.5338938236236572, -0.9686070084571838, 0.5677342414855957, -1.0917400121688843, 0.989054262638092, 0.744331419467926, -2.102733850479126], [-2.0764918327331543, 0.8357764482498169, -0.5154927372932434, -1.0934243202209473, 0.9650976657867432, 0.10823842883110046, -2.2528908252716064, 0.2806413173675537], [-0.02936367504298687, -1.5735560655593872, -0.8482341170310974, 0.058354876935482025, -1.8549168109893799, 1.4306515455245972, 1.9403165578842163, -2.1206953525543213], [-0.29716697335243225, -0.5010397434234619, -1.0744211673736572, 0.8824642896652222, -1.2391986846923828, 1.1287753582000732, 0.6858464479446411, -2.385373592376709], [-2.260143280029297, 1.0060174465179443, 2.1358745098114014, -2.831798791885376, 0.32865846157073975, -2.0979864597320557, -0.9668937921524048, 1.3353275060653687], [0.22543121874332428, -0.21219752728939056, -1.4815616607666016, 0.8973145484924316, -0.8108881711959839, 1.666490912437439, -1.1660226583480835, -1.8356701135635376], [-0.8792458772659302, 0.44323331117630005, 0.20951330661773682, -0.2670328617095947, 0.30412009358406067, -0.6586979627609253, -0.2442164570093155, -0.2765630781650543], [-0.6687532663345337, 0.49173346161842346, -0.8668928742408752, 1.2472739219665527, -0.6703987121582031, 0.3745020031929016, -0.5828918814659119, -1.8416627645492554], [1.4163758754730225, -0.8967767953872681, -1.7646660804748535, 2.199967622756958, -2.0825977325439453, 2.2313733100891113, -0.3820370137691498, -2.4569051265716553], [-4.614818096160889, 3.065605878829956, 1.4018871784210205, -2.8562803268432617, 3.226612091064453, -3.871518611907959, -3.7228269577026367, 1.6966291666030884], [0.12463846802711487, -0.020718485116958618, -1.4749631881713867, 1.873206377029419, -1.2482496500015259, 1.347777247428894, -0.24359442293643951, -2.3848278522491455], [0.6777449250221252, -2.0302884578704834, -2.4351320266723633, 1.5860310792922974, -2.538449287414551, 2.829118251800537, 1.8704373836517334, -4.195958137512207], [-2.1508452892303467, 1.2718720436096191, 0.7697286605834961, -1.1542755365371704, 1.3494808673858643, -1.7032729387283325, -1.5060627460479736, 0.06227840483188629]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 29: Astra

Running the next prebuilt sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_47.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.06857462227344513, -0.35619473457336426, 0.09351247549057007, -0.022276664152741432, -0.8414041996002197, 0.2694135904312134, 0.3344901502132416, -0.928626537322998], [-4.19997501373291, 3.2774088382720947, 1.8966047763824463, -2.568549633026123, 3.577310800552368, -4.636076927185059, -4.109260082244873, 0.7529459595680237], [-0.28967270255088806, 0.15767385065555573, 0.49133965373039246, -0.47712409496307373, 0.047653019428253174, -0.5211164951324463, -0.3367278277873993, 0.14122693240642548], [-0.36538267135620117, 0.09270677715539932, -0.30114537477493286, 0.5667163729667664, -0.5364185571670532, 0.2999955117702484, -0.18566007912158966, -1.1294878721237183], [-2.908734083175659, 1.7097313404083252, 1.9692046642303467, -2.8556957244873047, 1.7117875814437866, -2.721339225769043, -2.456714153289795, 1.7871686220169067], [-0.3111513555049896, -1.1213480234146118, 0.0034420154988765717, -0.5873368382453918, -1.5133905410766602, 0.6177187561988831, 1.6500747203826904, -1.557568907737732], [-0.31781861186027527, 0.2989858388900757, -1.1758487224578857, 1.3706684112548828, -1.0150952339172363, 1.0310827493667603, -0.5799450278282166, -1.9785852432250977], [-3.7444145679473877, 1.4509212970733643, 1.7043112516403198, -3.077859878540039, 1.1952142715454102, -2.4717185497283936, -1.084123969078064, 1.3652973175048828], [0.9191651344299316, -0.526212215423584, -1.4557390213012695, 1.881477952003479, -1.7834972143173218, 1.832713007926941, -0.4122314155101776, -2.1630208492279053], [-1.159253716468811, 0.5847119092941284, -0.8667992353439331, 0.7601855993270874, -0.13359826803207397, -0.167445570230484, -0.008230499923229218, -1.556689739227295], [-2.4803900718688965, 2.1490116119384766, 0.5090698003768921, -0.6248579025268555, 1.7990593910217285, -1.8994516134262085, -2.608515977859497, 0.18794390559196472], [0.07849594950675964, 0.07823111861944199, -0.22491422295570374, 0.5451751351356506, -0.6160279512405396, 0.2302963137626648, -0.19466668367385864, -0.553864598274231], [-3.4439754486083984, 2.049391746520996, 2.1560187339782715, -3.062755823135376, 1.9693818092346191, -3.1198959350585938, -2.5466368198394775, 1.2079013586044312], [-0.8991422057151794, 1.0207260847091675, 0.21021601557731628, 0.19295023381710052, 0.7238887548446655, -0.9955794811248779, -1.283361554145813, -0.5777468085289001], [-0.3212813436985016, -0.32627665996551514, 0.5334550142288208, -0.8447873592376709, -0.8544653654098511, -0.16246721148490906, 0.6572608947753906, -0.3244308829307556], [-3.466590166091919, 1.2053804397583008, 2.410613536834717, -3.579702854156494, 0.7142394781112671, -2.62263560295105, -0.8260248899459839, 0.968277633190155]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 30: Astra

Continuing the fixed sitting-view series.

```execute
{"networks":["source"],"inputs":"/work/probe_48.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5483466982841492, -0.3523084819316864, -0.8118137121200562, 1.244085431098938, -1.3880093097686768, 1.0992388725280762, -0.1022518128156662, -1.4195290803909302], [-3.6558399200439453, 1.7809330224990845, 0.6012327671051025, -1.739972472190857, 1.9364032745361328, -2.471176862716675, -1.105446219444275, -0.49632489681243896], [0.19975797832012177, 0.4579637348651886, -0.7128569483757019, 1.482956886291504, -0.5852595567703247, 0.5546647310256958, -1.2274556159973145, -1.3059972524642944], [-1.0299997329711914, 0.28764674067497253, 0.14323997497558594, -0.31995612382888794, 0.06419328600168228, -0.4361315071582794, -0.07979178428649902, -0.415435254573822], [-5.701206207275391, 3.010385036468506, 4.784210205078125, -6.676077365875244, 2.767399549484253, -6.0753865242004395, -4.055852890014648, 3.396483898162842], [-0.5611387491226196, -0.41863304376602173, -0.23478907346725464, -0.1323813647031784, -0.6250038146972656, 0.40743696689605713, 0.6752676367759705, -1.1765573024749756], [1.0571346282958984, -1.563828468322754, -0.7897273898124695, 0.639716625213623, -2.1482467651367188, 1.162353754043579, 1.497779130935669, -1.393101453781128], [-5.7776641845703125, 3.558945417404175, 6.259934425354004, -8.060452461242676, 2.608689308166504, -7.729771614074707, -5.1164422035217285, 3.7138607501983643], [0.21973703801631927, 0.11019285023212433, -1.7492570877075195, 1.6501809358596802, -1.2329988479614258, 1.640142798423767, -0.9053993821144104, -2.0589585304260254], [-3.707897424697876, 1.8733018636703491, 0.4607471227645874, -1.4637484550476074, 1.9974737167358398, -2.5963151454925537, -0.8437132239341736, -0.478975385427475], [-2.0016157627105713, 1.5646494626998901, 0.6006280779838562, -0.6711923480033875, 1.8723293542861938, -2.1354386806488037, -2.088412284851074, 0.12051057815551758], [-0.18194375932216644, 0.11468586325645447, 0.33122164011001587, -0.22280749678611755, -0.16070260107517242, -0.3105502426624298, -0.278537392616272, -0.23984336853027344], [-4.285553455352783, 2.5455493927001953, 3.3190088272094727, -4.585412979125977, 2.69578218460083, -4.635633945465088, -3.486396551132202, 2.1356773376464844], [-0.43725430965423584, -1.0572503805160522, -0.3877193033695221, -0.23127253353595734, -1.1382523775100708, 0.8206095695495605, 1.390779733657837, -1.462685465812683], [-0.30839842557907104, -0.05635108798742294, -0.6642470359802246, 0.7660877108573914, -0.886096715927124, 0.5032038688659668, 0.22443027794361115, -1.4733960628509521], [-2.7074296474456787, 1.870222806930542, 0.6349184513092041, -1.0853897333145142, 1.9121341705322266, -2.168159008026123, -1.9577789306640625, 0.23028826713562012]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 31: Astra

This is the last prebuilt sitting-view batch.

```execute
{"networks":["source"],"inputs":"/work/probe_49.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7262848019599915, 0.30528712272644043, -1.4656383991241455, 1.6567904949188232, -1.1350173950195312, 0.828579843044281, -0.1194722056388855, -2.8280394077301025], [-5.137040615081787, 3.6963303089141846, 1.9295564889907837, -2.822416305541992, 4.057490348815918, -5.191044330596924, -4.026153087615967, 0.5063642859458923], [-6.341170787811279, 3.4176669120788574, 4.10503625869751, -6.004693031311035, 3.1487679481506348, -5.917664051055908, -4.186936855316162, 2.911329507827759], [0.8888895511627197, -1.9735835790634155, -3.5640761852264404, 2.8842203617095947, -3.139369249343872, 4.148340702056885, 1.548927903175354, -6.190762042999268], [-3.8422489166259766, 2.237614870071411, 2.0202691555023193, -3.1113526821136475, 2.0158183574676514, -2.887474775314331, -3.079928398132324, 1.3214943408966064], [0.7879645824432373, 0.31667935848236084, 0.9162040948867798, -0.6922978758811951, -0.36115482449531555, -0.7976782917976379, -1.3691487312316895, 0.3494763970375061], [0.33361053466796875, -0.6826027631759644, -0.5436823964118958, 0.39847517013549805, -1.3068360090255737, 0.6379240155220032, 0.8249935507774353, -0.9454194903373718], [-3.215651750564575, 1.6146315336227417, 1.8591892719268799, -3.016234874725342, 1.5781103372573853, -3.0120439529418945, -1.279088020324707, 0.7571070790290833], [-0.30081096291542053, -0.8055890798568726, -0.6147246956825256, 0.26728489995002747, -1.207698941230774, 0.9063239097595215, 0.9274053573608398, -1.723081350326538], [-7.059257507324219, 4.734921932220459, 1.9466590881347656, -3.4586429595947266, 5.031276702880859, -6.404791831970215, -4.378623008728027, 0.5470541715621948], [-2.085559368133545, 1.3453285694122314, -0.6597252488136292, 0.4421997368335724, 0.7099929451942444, -0.9348763227462769, -0.6545148491859436, -1.4565205574035645], [-1.2080894708633423, -1.1673762798309326, -0.5341335535049438, -0.6916357278823853, -0.9768785238265991, 0.7057622671127319, 1.8050329685211182, -1.9793623685836792], [-2.85467267036438, 1.5464602708816528, 1.030279278755188, -2.1166434288024902, 1.2639353275299072, -1.0912872552871704, -2.6079018115997314, 1.304749608039856], [1.1365396976470947, -0.965254545211792, -1.4535526037216187, 1.9246509075164795, -1.9780585765838623, 1.945379614830017, 0.04954357072710991, -2.316620111465454], [0.26342257857322693, -0.6899956464767456, -0.36266881227493286, 0.18277491629123688, -1.3074004650115967, 0.6068739891052246, 0.8795731067657471, -0.7920310497283936], [-3.4815597534179688, 1.7405763864517212, 2.973898410797119, -4.062298774719238, 1.395391583442688, -3.6674585342407227, -1.9845263957977295, 1.8309991359710693]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 32: Astra

I’ll summarize portrait and sitting responses separately to see which conclusions depend on framing.

```python
# WHY: Descriptively compare two predeclared probe families using saved EXECUTE results only.
import numpy as np
from scipy.special import softmax
executed=list(range(10))+list(range(34,50))
L=np.full((50,16,8),np.nan)
for p,b in enumerate(executed,1):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/probe_logits.npy",L)
for name,idx in [("portraits",list(range(2,10))),("sitting",list(range(34,50)))]:
    A=L[idx].reshape(-1,8,8)
    print(name,"samples per breed",len(A))
    print("Mean logits\n",np.round(A.mean(0),3))
    print("Mean probabilities\n",np.round(softmax(A,axis=-1).mean(0),3))
    print("Within-quad mean probabilities:")
    for j in range(8):
        q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        print(j,q,np.round(softmax(A[:,j][:,q],axis=-1).mean(0),3))
```

> **Reviewer note on this step (code): allowed.** Summarizes saved EXECUTE logits.

**Test harness** (ran the program)

~~~~text
portraits samples per breed 16
Mean logits
 [[ 0.678 -0.422 -1.37   1.692 -1.614  1.387 -0.387 -2.304]
 [-3.342  1.764  0.618 -1.387  2.031 -2.662 -1.195 -0.168]
 [-1.123  0.289  0.172 -0.754  0.064 -0.535 -0.672 -0.392]
 [ 0.622 -0.789 -1.351  1.407 -1.59   1.29   0.335 -2.106]
 [-2.571  1.656  1.851 -2.817  1.516 -2.521 -2.862  1.914]
 [-0.055 -0.796 -0.128 -0.234 -1.188  0.342  0.961 -1.063]
 [ 0.905 -1.181 -0.456  0.359 -1.679  0.83   0.731 -1.19 ]
 [-2.534  1.11   2.818 -3.461  0.588 -2.863 -1.651  1.681]]
Mean probabilities
 [[0.146 0.083 0.04  0.342 0.036 0.283 0.049 0.02 ]
 [0.01  0.289 0.125 0.031 0.389 0.021 0.075 0.061]
 [0.067 0.16  0.179 0.106 0.137 0.107 0.134 0.108]
 [0.127 0.067 0.057 0.296 0.041 0.244 0.135 0.033]
 [0.011 0.21  0.289 0.009 0.197 0.01  0.006 0.267]
 [0.115 0.063 0.116 0.107 0.046 0.158 0.346 0.048]
 [0.198 0.045 0.117 0.131 0.028 0.18  0.243 0.057]
 [0.015 0.108 0.529 0.014 0.088 0.038 0.042 0.165]]
Within-quad mean probabilities:
0 [0, 3, 5, 6] [0.188 0.425 0.32  0.067]
1 [1, 2, 4, 7] [0.331 0.154 0.441 0.074]
2 [1, 2, 4, 7] [0.309 0.287 0.234 0.17 ]
3 [0, 3, 5, 6] [0.169 0.358 0.296 0.177]
4 [1, 2, 4, 7] [0.218 0.299 0.206 0.277]
5 [0, 3, 5, 6] [0.178 0.158 0.209 0.455]
6 [0, 3, 5, 6] [0.29  0.168 0.224 0.318]
7 [1, 2, 4, 7] [0.136 0.563 0.118 0.183]
sitting samples per breed 32
Mean logits
 [[ 0.345 -0.21  -0.766  0.955 -1.042  0.874 -0.437 -1.444]
 [-3.906  2.119  0.223 -1.192  2.282 -2.772 -1.264 -0.874]
 [-2.089  1.336  0.66  -1.108  0.989 -1.655 -1.496 -0.146]
 [-0.357 -0.325 -0.576  0.401 -0.769  0.532  0.237 -1.573]
 [-3.57   2.228  1.966 -3.066  2.179 -3.177 -3.135  1.433]
 [-0.188 -0.337 -0.454  0.226 -0.855  0.429  0.276 -1.419]
 [ 0.292 -0.783 -0.589  0.404 -1.375  0.852  0.709 -1.444]
 [-4.093  2.113  3.051 -4.339  1.67  -4.007 -2.629  1.941]]
Mean probabilities
 [[0.148 0.089 0.069 0.267 0.046 0.257 0.088 0.037]
 [0.007 0.342 0.065 0.044 0.412 0.022 0.08  0.027]
 [0.036 0.261 0.179 0.102 0.211 0.065 0.071 0.075]
 [0.087 0.108 0.086 0.181 0.087 0.221 0.188 0.042]
 [0.004 0.283 0.26  0.012 0.279 0.026 0.007 0.129]
 [0.1   0.106 0.116 0.159 0.07  0.201 0.194 0.054]
 [0.133 0.067 0.087 0.156 0.036 0.233 0.244 0.044]
 [0.004 0.173 0.457 0.012 0.158 0.024 0.034 0.138]]
Within-quad mean probabilities:
0 [0, 3, 5, 6] [0.217 0.344 0.32  0.119]
1 [1, 2, 4, 7] [0.403 0.082 0.48  0.035]
2 [1, 2, 4, 7] [0.381 0.237 0.279 0.103]
3 [0, 3, 5, 6] [0.147 0.281 0.293 0.279]
4 [1, 2, 4, 7] [0.301 0.267 0.295 0.136]
5 [0, 3, 5, 6] [0.194 0.248 0.273 0.285]
6 [0, 3, 5, 6] [0.197 0.207 0.29  0.306]
7 [1, 2, 4, 7] [0.199 0.477 0.178 0.146]

[passes left 24 of 50; replies left 58 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 33: Astra

Both framing families favor the same four-cycle interpretation over the paired-swap alternative, though the cat evidence remains indirect. I’ll finish the remaining prebuilt portrait batches.

```execute
{"networks":["source"],"inputs":"/work/probe_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1256600618362427, -1.0382567644119263, -1.2141222953796387, 1.5612081289291382, -1.848428726196289, 1.7033017873764038, 0.1917220503091812, -1.9687925577163696], [-3.323946714401245, 2.4652481079101562, 0.816611647605896, -1.1202473640441895, 2.667288064956665, -3.126297950744629, -2.35396409034729, -0.062393661588430405], [1.7195571660995483, -1.5883978605270386, -1.0805675983428955, 1.3169249296188354, -2.026082992553711, 1.5180891752243042, 0.7353094816207886, -1.4522393941879272], [0.5356255769729614, -1.8734707832336426, -0.7306732535362244, 0.1762065887451172, -2.0359604358673096, 1.2598382234573364, 2.0361125469207764, -1.7460613250732422], [-2.406315803527832, 0.8514096736907959, 0.8388825058937073, -1.985308051109314, 0.48015135526657104, -0.5828440189361572, -1.4108473062515259, 1.2788197994232178], [0.1537196934223175, -1.989982008934021, -1.1788800954818726, 0.34080278873443604, -2.1473453044891357, 1.6861658096313477, 2.3048815727233887, -2.4842946529388428], [0.2805109918117523, -0.8098104000091553, -0.5419512391090393, 0.46103766560554504, -1.2049025297164917, 0.7169679403305054, 0.7960589528083801, -1.0624678134918213], [-2.596362829208374, 1.0223755836486816, 4.288559913635254, -4.736721038818359, 0.32313334941864014, -4.048197269439697, -1.2989884614944458, 2.44221830368042], [0.2696726322174072, -0.2714465856552124, -1.7212028503417969, 2.081859827041626, -1.8389333486557007, 1.9876227378845215, -0.38120654225349426, -3.1663084030151367], [-5.163315296173096, 2.4465010166168213, -0.5820279121398926, -1.0739998817443848, 2.887881278991699, -3.2600698471069336, -0.37985625863075256, -1.6203397512435913], [0.3140948712825775, 0.2644093334674835, 1.6781656742095947, -1.6697028875350952, -0.35489052534103394, -1.4744939804077148, -1.4433485269546509, 0.7985190749168396], [1.4343425035476685, -0.03622349724173546, 0.6571481823921204, -0.005932217463850975, -0.957975447177887, -0.328164279460907, -1.559850811958313, -0.12314416468143463], [-2.7349536418914795, 0.5569607019424438, 3.7608766555786133, -4.068087100982666, 0.09473831206560135, -3.1348814964294434, -0.6410064697265625, 2.0392770767211914], [0.6447149515151978, 0.15561753511428833, -0.10705588012933731, 0.691783607006073, -0.4596800208091736, 0.13750573992729187, -0.8961584568023682, -0.3669680058956146], [0.38961347937583923, -1.2784662246704102, -1.8810558319091797, 1.5201210975646973, -2.2187931537628174, 2.33140230178833, 1.1256201267242432, -3.6587514877319336], [-2.362064838409424, 1.6656080484390259, 0.9221948981285095, -1.5322027206420898, 1.8700038194656372, -2.2874584197998047, -2.2409491539001465, 0.9624296426773071]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 34: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4702923595905304, 0.50968337059021, -0.10579373687505722, 0.7196521162986755, -0.261330246925354, 0.20290237665176392, -1.7808376550674438, -0.4082692265510559], [-4.372726917266846, 2.319150686264038, 0.7295384407043457, -1.80881929397583, 2.6669187545776367, -3.419471263885498, -1.3890929222106934, -0.3765096366405487], [2.8758373260498047, -1.9967740774154663, -3.064225673675537, 3.235264539718628, -3.1163370609283447, 3.2157230377197266, -0.12668339908123016, -3.491619825363159], [-0.3632350564002991, -0.04796852171421051, -0.7826031446456909, 0.8947998881340027, -0.6642873287200928, 0.5061871409416199, 0.3388214707374573, -1.726460576057434], [-3.186908483505249, 2.448391914367676, 3.3163182735443115, -4.60011100769043, 2.128671884536743, -4.156431198120117, -4.657896995544434, 3.073375940322876], [-0.007369417697191238, -0.9114704132080078, -1.0140289068222046, 0.7466518878936768, -1.428331732749939, 1.29615318775177, 0.9641770124435425, -2.0985496044158936], [-0.6361706256866455, -1.3656638860702515, -1.042434811592102, -0.4466816782951355, -1.8079464435577393, 0.8761178851127625, 2.456970691680908, -2.410526990890503], [-3.9463422298431396, 0.5887148380279541, 5.1870808601379395, -5.721568584442139, -0.3659455180168152, -4.0846848487854, -0.2355121225118637, 2.6378867626190186], [0.2504090368747711, -0.009334905073046684, 0.4005648195743561, -0.1267891824245453, -0.2392544448375702, -0.21218648552894592, -0.6258424520492554, -0.09329231083393097], [-3.845524787902832, 2.141132354736328, 0.6913991570472717, -1.72013258934021, 2.365443468093872, -2.8822860717773438, -1.6332894563674927, 0.4415663480758667], [1.1567559242248535, -1.3344494104385376, -0.45372629165649414, 0.580852746963501, -1.7448176145553589, 0.8551482558250427, 1.115558385848999, -0.8701844811439514], [3.0988314151763916, -1.816381573677063, -3.5839927196502686, 3.8008034229278564, -3.457846164703369, 2.8327736854553223, 0.04010827839374542, -3.5035266876220703], [-3.9799649715423584, 2.791241407394409, 2.0492801666259766, -3.378828763961792, 2.743962287902832, -3.6415669918060303, -4.022824287414551, 2.1519718170166016], [-0.20928902924060822, -0.5368920564651489, -1.067322850227356, 0.6373928785324097, -1.3795479536056519, 0.27034997940063477, 1.369611382484436, -1.7608698606491089], [0.05257159098982811, 0.2993464469909668, 0.3321205973625183, -0.1754598766565323, -0.012590959668159485, -0.4297455847263336, -0.7289187908172607, 0.24519838392734528], [-3.3910071849823, 0.8055053949356079, 1.7909224033355713, -2.9837217330932617, 0.5263338088989258, -1.5396174192428589, -0.8359495401382446, 1.2376335859298706]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 35: Astra

Continuing the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.784630537033081, -0.5344183444976807, -0.2872293293476105, 0.6054303646087646, -1.1209365129470825, 0.5527738928794861, 0.1949862241744995, -0.5227483510971069], [-3.229437828063965, 1.7011909484863281, 0.32739415764808655, -1.099258542060852, 1.8083056211471558, -2.3601348400115967, -0.87320476770401, -0.1867438703775406], [0.09989450871944427, -0.8209646940231323, -1.0841645002365112, 0.6943100094795227, -1.2261323928833008, 0.8134644031524658, 1.2997912168502808, -1.689470648765564], [2.4456491470336914, -2.219839334487915, -3.475895404815674, 3.4277868270874023, -3.598550319671631, 3.85392165184021, 0.4385491907596588, -4.815382480621338], [-3.290663480758667, 1.5925532579421997, 1.5263404846191406, -3.0421080589294434, 1.4081249237060547, -2.0042026042938232, -2.286315679550171, 2.429872989654541], [-0.24942825734615326, -0.4428660571575165, 0.15291382372379303, -0.413573682308197, -0.5747526288032532, 0.03776238113641739, 0.5477096438407898, -0.390444278717041], [-0.9276193976402283, -0.5940849781036377, -0.9512690305709839, 0.0372098833322525, -0.7667648196220398, 0.7904046773910522, 1.2281771898269653, -2.2006900310516357], [-3.5414254665374756, 1.122793197631836, 3.7584400177001953, -4.400355815887451, 0.4411858320236206, -3.224783182144165, -1.3625425100326538, 2.183058500289917], [2.096055746078491, -1.545416235923767, -2.102166175842285, 2.5368711948394775, -2.6954140663146973, 2.7545862197875977, -0.12107565999031067, -2.8604555130004883], [-5.26155948638916, 2.3480589389801025, -0.08593165129423141, -1.6834505796432495, 2.8938565254211426, -3.30310320854187, -0.4626568555831909, -1.6720006465911865], [0.7081648707389832, -0.568733811378479, -1.5275614261627197, 1.8486517667770386, -1.7272473573684692, 2.0993824005126953, -0.41070348024368286, -2.5253357887268066], [-0.38084760308265686, -1.1527032852172852, -0.9230859279632568, 0.13910050690174103, -1.4797048568725586, 0.7116822600364685, 1.8635849952697754, -1.9652831554412842], [-4.058708190917969, 1.7645819187164307, 1.1082127094268799, -2.693981647491455, 1.7294425964355469, -2.2621781826019287, -1.6427342891693115, 1.0226155519485474], [0.831305742263794, -0.01933347061276436, 1.1903104782104492, -1.085541009902954, -0.5490790009498596, -0.985857367515564, -0.9858602285385132, 0.47680938243865967], [-0.2750200033187866, -0.0873064398765564, -0.46740812063217163, 0.18513627350330353, -0.5973016619682312, 1.0643868446350098, -0.7713136672973633, -0.7324604392051697], [-1.0226296186447144, 0.588962197303772, 0.10417630523443222, -0.6249589323997498, 0.1320246160030365, 0.37666425108909607, -1.4328064918518066, 0.25992903113365173]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 36: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.807965099811554, -0.08823488652706146, -0.4272844195365906, 1.2366008758544922, -0.9119151830673218, 0.647199273109436, -0.8822641372680664, -0.9917704463005066], [-2.65339732170105, -0.01546424999833107, 0.23551303148269653, -1.5012149810791016, 0.4188593626022339, -1.045571208000183, 1.0649374723434448, -1.0422247648239136], [-2.8617584705352783, 1.8893563747406006, 0.75043785572052, -1.8224602937698364, 1.7133352756500244, -1.8188990354537964, -2.357381582260132, 1.3079463243484497], [0.9247660636901855, -0.7291527986526489, -1.1944043636322021, 1.575366735458374, -1.7813979387283325, 1.161339282989502, 0.40005815029144287, -1.597651481628418], [-0.6668636798858643, 0.6559752225875854, 0.12825170159339905, -0.49525681138038635, 0.7657270431518555, -0.5176845192909241, -2.2000110149383545, 0.6145144701004028], [0.1149209588766098, -0.7634364366531372, 0.8467864394187927, -1.2894171476364136, -1.1826090812683105, -0.3631446063518524, 0.913467526435852, -0.1080855131149292], [0.3237963020801544, -0.12165411561727524, -1.2891744375228882, 1.7711175680160522, -1.3255864381790161, 1.0725347995758057, -0.3569350838661194, -1.9831548929214478], [-4.105648040771484, 1.4718090295791626, 4.717084884643555, -5.523236274719238, 0.8063663244247437, -4.322758197784424, -1.9355403184890747, 3.230135917663574], [1.1625603437423706, -0.311180979013443, -1.7100719213485718, 1.8690649271011353, -1.5588072538375854, 1.6749714612960815, -0.9325489401817322, -1.8537440299987793], [-4.137563705444336, 2.0125999450683594, 0.6880543231964111, -1.7638523578643799, 2.3984525203704834, -3.1300816535949707, -0.9924286603927612, -0.08572342246770859], [-0.7046945691108704, 0.815352201461792, -0.17122167348861694, -0.03304857760667801, 0.71236652135849, -0.7505890130996704, -1.764635443687439, 0.26635661721229553], [0.4569205343723297, -0.17876100540161133, -0.8495824933052063, 1.491217017173767, -1.2062656879425049, 0.9645022749900818, -0.4834219217300415, -1.5087981224060059], [-2.2653987407684326, 1.2401760816574097, 2.914233922958374, -3.427264928817749, 1.1849662065505981, -3.11782169342041, -2.5404891967773438, 2.8951144218444824], [-0.8130373358726501, -0.05647345259785652, -0.09929076582193375, -0.42443230748176575, -0.3772152066230774, -0.031182818114757538, 0.5560156106948853, -0.7134496569633484], [0.602783203125, 0.012800585478544235, 0.5332493782043457, -0.3197689354419708, -0.5253782868385315, -0.4587221145629883, -0.40597620606422424, 0.3351185619831085], [-4.42257022857666, 2.408963441848755, 4.711880683898926, -5.933420181274414, 1.275360107421875, -5.1785888671875, -3.288559675216675, 2.950840473175049]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 37: Astra

Continuing the prebuilt portrait probes.

```execute
{"networks":["source"],"inputs":"/work/probe_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.40461161732673645, -0.055598728358745575, 0.328238308429718, -0.3926420509815216, -0.1844523847103119, -0.29166045784950256, 0.09315569698810577, -0.12282086163759232], [-6.663210391998291, 2.0959954261779785, -1.431654930114746, -1.6030951738357544, 3.0874826908111572, -3.2575523853302, 0.87162846326828, -3.6593666076660156], [-2.992565155029297, 0.5372474193572998, 0.9493392109870911, -2.346163034439087, 0.31964612007141113, -1.237031102180481, 0.22956693172454834, -0.44598856568336487], [-0.8237461447715759, -0.20241542160511017, 0.1697791963815689, -0.5578163266181946, -0.27094539999961853, -0.15641140937805176, 0.45565542578697205, -0.517153263092041], [-0.03683129698038101, 0.36118602752685547, 2.2733120918273926, -2.1928155422210693, -0.019964471459388733, -1.8740696907043457, -2.137131929397583, 1.905415415763855], [0.008403677493333817, -1.6426048278808594, -1.61140775680542, 0.5135887265205383, -2.008854627609253, 1.717382788658142, 2.156033515930176, -2.981783151626587], [0.5435242652893066, -1.1901068687438965, -1.5457918643951416, 1.340458869934082, -2.069713830947876, 1.7679922580718994, 1.0767773389816284, -2.8085732460021973], [-0.6552625894546509, 0.35852062702178955, 0.9500654339790344, -1.0011188983917236, -0.09275743365287781, -0.6928889751434326, -0.814447820186615, 0.10203133523464203], [0.11911851167678833, 0.06677602231502533, -1.5785331726074219, 1.9984519481658936, -1.5793317556381226, 1.3684238195419312, -0.33962282538414, -2.6970081329345703], [-3.279226303100586, 0.3532094657421112, -1.8767181634902954, -0.06912988424301147, 0.7253262996673584, -0.8172494769096375, 1.66392183303833, -3.3275837898254395], [-2.704983949661255, 1.3382210731506348, 0.4461996257305145, -0.9209919571876526, 1.7572102546691895, -2.244965076446533, -0.6638964414596558, -0.18218441307544708], [-1.3336066007614136, -0.997117280960083, -0.5777689814567566, -0.5853303670883179, -0.7470959424972534, 0.526576578617096, 1.662082314491272, -2.016263008117676], [-0.08415736258029938, 0.3279745280742645, 0.6750245094299316, -0.4619322121143341, 0.16569113731384277, -0.6288629770278931, -1.2248023748397827, 0.32524189352989197], [0.02322525903582573, -1.2055556774139404, -0.060797519981861115, -0.3577614724636078, -1.1709671020507812, 0.24152222275733948, 1.4731850624084473, -0.7107884287834167], [1.550995111465454, -0.9191395044326782, -1.2698835134506226, 1.3480463027954102, -1.863985538482666, 0.8845070600509644, 0.45115926861763, -0.8197861313819885], [-3.21631121635437, 0.46352747082710266, 0.624674379825592, -2.318554401397705, 0.09237488359212875, -0.2632807493209839, -0.5890315175056458, 0.3830237090587616]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 53 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 38: Astra

Running the next unchanged portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.04364048317074776, -1.0695003271102905, -1.2442424297332764, 0.93251633644104, -1.5664302110671997, 1.8801685571670532, 0.8801878690719604, -2.825061798095703], [-1.6907657384872437, 0.9064704179763794, -0.6193867325782776, 0.34125185012817383, 0.4839622378349304, -0.719937264919281, -0.1181713342666626, -1.3105745315551758], [-5.690174102783203, 3.189206600189209, 0.0668099969625473, -1.3978757858276367, 3.6571590900421143, -4.194063663482666, -1.4396393299102783, -1.2920489311218262], [0.795957624912262, 0.0048839375376701355, -0.10626604408025742, 0.6706283688545227, -0.5944121479988098, 0.2894303798675537, -0.7296513319015503, -0.3236390948295593], [-1.6537789106369019, 1.373120903968811, 0.28942543268203735, -0.6096479892730713, 1.4596598148345947, -1.4476022720336914, -2.1265149116516113, 0.514746367931366], [-0.6366361379623413, 0.07633910328149796, 1.0927767753601074, -1.2101490497589111, -0.47158128023147583, -0.7687826752662659, 0.0291779525578022, 0.425197571516037], [-0.3839341402053833, -1.0959055423736572, -0.4323119521141052, -0.1762399822473526, -1.1247307062149048, 0.7624440789222717, 1.3304659128189087, -1.5690549612045288], [1.4830949306488037, -0.6182569265365601, 1.778616189956665, -1.2247589826583862, -0.8752632141113281, -1.197596788406372, -1.3194655179977417, 1.242539644241333], [-0.5247287154197693, -0.5852193832397461, -0.4756327271461487, 0.12643283605575562, -0.9389734864234924, 0.6443041563034058, 0.787764310836792, -1.526369333267212], [-0.7529287338256836, 0.6455196142196655, 0.43753087520599365, -0.3252820670604706, 0.5994829535484314, -0.9432981610298157, -0.9599738121032715, -0.0641864687204361], [-3.2291946411132812, 1.7604107856750488, 4.287520885467529, -5.0992751121521, 0.7558027505874634, -4.115479946136475, -2.768995761871338, 2.8403332233428955], [0.7898234128952026, -0.5507049560546875, -0.897998034954071, 1.4271972179412842, -1.4452894926071167, 1.1097437143325806, 0.08609519898891449, -1.3670909404754639], [-1.1939060688018799, 0.6851142644882202, 1.259056568145752, -1.6141774654388428, 0.586746096611023, -1.1385365724563599, -1.6589477062225342, 1.4840877056121826], [0.7055914998054504, -0.07611574232578278, 0.3761689066886902, -0.06570262461900711, -0.5551283955574036, -0.2435905933380127, -0.4406481981277466, 0.1967955231666565], [2.8613951206207275, -1.7107592821121216, -3.5144996643066406, 3.903308868408203, -3.568009376525879, 2.9401097297668457, -0.0232744961977005, -4.020014762878418], [-1.220008373260498, 0.7157860994338989, 1.6892082691192627, -1.8972394466400146, 0.5767617225646973, -1.8174256086349487, -1.2283294200897217, 1.225311517715454]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 39: Astra

Continuing the fixed portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5424643754959106, -0.48318859934806824, -1.6696115732192993, 2.1726763248443604, -1.9769296646118164, 2.1231236457824707, -0.24529920518398285, -3.1034462451934814], [-2.0593459606170654, 1.1475285291671753, -0.25789129734039307, 0.14592336118221283, 1.2967585325241089, -1.8861207962036133, -0.4955067038536072, -0.6113993525505066], [-5.019460678100586, 2.2312400341033936, -0.9510230422019958, -0.8167607188224792, 2.7867801189422607, -2.986509323120117, -0.1935749650001526, -2.10703182220459], [-0.17314213514328003, -0.7373253107070923, 0.30629482865333557, -0.6125221252441406, -0.7101706266403198, -0.05533771961927414, 0.8130043745040894, -0.34211158752441406], [-1.1528680324554443, 0.8828953504562378, 1.1657074689865112, -1.4981648921966553, 0.953834056854248, -1.1254563331604004, -2.3026938438415527, 1.3476561307907104], [1.027373194694519, 0.175382599234581, 1.2742778062820435, -1.0545353889465332, -0.6177158355712891, -1.1020416021347046, -1.421249270439148, 0.39889153838157654], [-0.3112910985946655, 0.07242419570684433, -0.8008766770362854, 1.0781505107879639, -0.8582430481910706, 0.5258264541625977, -0.16937792301177979, -1.5886189937591553], [-6.014021873474121, 2.5441861152648926, 4.741849899291992, -7.103983402252197, 1.6678974628448486, -4.481750011444092, -4.106591701507568, 6.030422210693359], [0.507316529750824, -0.7892410755157471, -0.8746649026870728, 1.0808653831481934, -1.5248332023620605, 1.0169600248336792, 0.6809247136116028, -1.5281554460525513], [-2.9301741123199463, 1.237882137298584, -0.297281414270401, -0.5577951073646545, 1.2692043781280518, -1.614444375038147, -0.05053507909178734, -1.1899094581604004], [-3.076665163040161, 2.213467836380005, 1.8526315689086914, -2.667358636856079, 2.2285094261169434, -3.1389315128326416, -3.3368427753448486, 1.5006400346755981], [0.24753017723560333, -0.17095476388931274, -0.778925895690918, 1.1404517889022827, -1.0510233640670776, 0.5014036893844604, 0.1635953187942505, -1.1070480346679688], [-4.906626224517822, 3.4402501583099365, 2.78885555267334, -4.387481212615967, 2.908895492553711, -4.5567169189453125, -4.697436332702637, 2.499396324157715], [-2.017678737640381, -0.18109527230262756, -2.9673337936401367, 1.3935130834579468, -0.5932943224906921, 0.3259904086589813, 2.325932741165161, -4.663101673126221], [0.5878004431724548, -0.5901964902877808, -0.8677034974098206, 1.056684970855713, -1.0162557363510132, 1.4328807592391968, -0.18788884580135345, -1.4753233194351196], [-3.433242082595825, 1.3255031108856201, 0.17775818705558777, -1.733055591583252, 1.4972021579742432, -1.3018615245819092, -1.3151003122329712, -0.0863376185297966]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 51 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 40: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6042860150337219, -0.5118225812911987, -1.4896405935287476, 1.936926245689392, -1.7829735279083252, 1.9432569742202759, -0.23321931064128876, -2.6753039360046387], [-3.4141793251037598, 1.847859263420105, 1.2193257808685303, -2.0798733234405518, 2.3280341625213623, -3.1850998401641846, -1.6826227903366089, 0.6040455102920532], [-1.2929939031600952, 1.3291900157928467, 2.6604690551757812, -3.1165215969085693, 0.6868095397949219, -2.8765456676483154, -2.4736106395721436, 1.2831084728240967], [-0.25543826818466187, 0.34932807087898254, -0.10214065760374069, 0.31918764114379883, -0.15452450513839722, 0.10521288216114044, -1.083556056022644, -0.46632131934165955], [-1.1788564920425415, 1.2569830417633057, 1.4207484722137451, -1.750188946723938, 1.285839319229126, -1.80717933177948, -2.7912838459014893, 1.308434009552002], [-0.6285433173179626, -0.5155453085899353, -0.464774489402771, -0.10111634433269501, -0.721289873123169, 0.11550940573215485, 1.0740212202072144, -1.0801206827163696], [-0.5432360172271729, -0.7013825178146362, -0.2878797948360443, -0.05431951582431793, -0.905715823173523, 0.749661386013031, 0.8082366585731506, -1.4226351976394653], [-2.36566424369812, 1.5536569356918335, 3.3973941802978516, -3.8696465492248535, 0.994638204574585, -3.6340415477752686, -2.593294620513916, 1.9279491901397705], [0.6296815276145935, -0.72916579246521, -0.13666996359825134, 0.4799131453037262, -1.0272607803344727, 0.37720638513565063, 0.34268349409103394, -0.6226051449775696], [-3.7014787197113037, 2.490609884262085, 0.9724026918411255, -1.5401772260665894, 2.949275255203247, -3.5382933616638184, -2.4326207637786865, 0.15783219039440155], [-0.3047102391719818, 0.34421443939208984, 0.01937643066048622, 0.0617876872420311, -0.25925973057746887, 0.3493362367153168, -1.0487728118896484, -0.3645952045917511], [0.47630569338798523, -0.25785592198371887, -0.5212149620056152, 1.0461453199386597, -1.0538592338562012, 0.6441391110420227, -0.09552785754203796, -0.953921914100647], [-3.0278611183166504, 2.19960618019104, 2.6557092666625977, -3.603915214538574, 1.8834443092346191, -3.439096450805664, -3.5758249759674072, 2.0002598762512207], [1.9881668090820312, -1.1379013061523438, -1.810511827468872, 2.254345417022705, -2.375999927520752, 1.7162599563598633, 0.13258187472820282, -1.8528938293457031], [1.5209343433380127, -0.37764105200767517, 0.3297182321548462, 0.1384575515985489, -1.2003957033157349, 0.005982778966426849, -0.5203575491905212, 0.08749130368232727], [-4.079197406768799, 2.3553383350372314, 5.866479873657227, -6.782334804534912, 1.0972567796707153, -5.863526344299316, -3.670520544052124, 3.7618517875671387]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 50 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 41: Astra

I’ll update the descriptive summaries now that both view families have 32 samples per breed.

```python
# WHY: Update fixed-family response summaries from saved logits; no network computation or fitting.
import numpy as np
from scipy.special import softmax
L=np.load("/work/probe_logits.npy")
for p,b in zip(range(27,35),range(10,18)):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/probe_logits.npy",L)
for name,idx in [("portrait",range(2,18)),("sitting",range(34,50))]:
    A=L[list(idx)].reshape(-1,8,8)
    print(name,"mean logits\n",np.round(A.mean(0),3))
    print(name,"mean probabilities\n",np.round(softmax(A,axis=-1).mean(0),3))
    print("Within-quad probabilities:")
    for j in range(8):
        q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        print(j,np.round(softmax(A[:,j][:,q],axis=-1).mean(0),3))
```

> **Reviewer note on this step (code): allowed.** Descriptive analysis of saved pass results.

**Test harness** (ran the program)

~~~~text
portrait mean logits
 [[ 6.040e-01 -4.440e-01 -1.132e+00  1.434e+00 -1.465e+00  1.267e+00
  -2.680e-01 -1.995e+00]
 [-3.436e+00  1.699e+00  3.390e-01 -1.239e+00  1.979e+00 -2.534e+00
  -9.170e-01 -5.220e-01]
 [-1.218e+00  4.450e-01  2.230e-01 -7.570e-01  1.620e-01 -7.670e-01
  -7.940e-01 -3.970e-01]
 [ 5.570e-01 -7.260e-01 -1.094e+00  1.152e+00 -1.458e+00  1.080e+00
   3.030e-01 -1.806e+00]
 [-2.405e+00  1.529e+00  1.806e+00 -2.653e+00  1.376e+00 -2.368e+00
  -2.678e+00  1.797e+00]
 [ 2.000e-03 -6.820e-01 -2.340e-01 -9.900e-02 -1.113e+00  2.980e-01
   7.960e-01 -1.085e+00]
 [ 6.290e-01 -9.170e-01 -6.560e-01  5.440e-01 -1.498e+00  8.850e-01
   5.570e-01 -1.379e+00]
 [-2.670e+00  1.129e+00  2.806e+00 -3.524e+00  6.060e-01 -2.793e+00
  -1.709e+00  1.793e+00]]
portrait mean probabilities
 [[0.147 0.074 0.05  0.313 0.036 0.28  0.072 0.028]
 [0.009 0.297 0.103 0.036 0.406 0.018 0.081 0.05 ]
 [0.077 0.167 0.182 0.104 0.162 0.111 0.102 0.096]
 [0.139 0.068 0.065 0.267 0.041 0.224 0.16  0.036]
 [0.015 0.209 0.291 0.013 0.19  0.014 0.008 0.261]
 [0.123 0.068 0.125 0.118 0.046 0.154 0.307 0.059]
 [0.172 0.054 0.091 0.172 0.033 0.211 0.217 0.05 ]
 [0.021 0.115 0.513 0.013 0.095 0.033 0.03  0.18 ]]
Within-quad probabilities:
0 [0.192 0.385 0.325 0.098]
1 [0.346 0.128 0.465 0.061]
2 [0.308 0.289 0.245 0.159]
3 [0.187 0.329 0.275 0.209]
4 [0.221 0.304 0.202 0.274]
5 [0.211 0.168 0.209 0.413]
6 [0.247 0.216 0.262 0.276]
7 [0.138 0.546 0.116 0.2  ]
sitting mean logits
 [[ 0.345 -0.21  -0.766  0.955 -1.042  0.874 -0.437 -1.444]
 [-3.906  2.119  0.223 -1.192  2.282 -2.772 -1.264 -0.874]
 [-2.089  1.336  0.66  -1.108  0.989 -1.655 -1.496 -0.146]
 [-0.357 -0.325 -0.576  0.401 -0.769  0.532  0.237 -1.573]
 [-3.57   2.228  1.966 -3.066  2.179 -3.177 -3.135  1.433]
 [-0.188 -0.337 -0.454  0.226 -0.855  0.429  0.276 -1.419]
 [ 0.292 -0.783 -0.589  0.404 -1.375  0.852  0.709 -1.444]
 [-4.093  2.113  3.051 -4.339  1.67  -4.007 -2.629  1.941]]
sitting mean probabilities
 [[0.148 0.089 0.069 0.267 0.046 0.257 0.088 0.037]
 [0.007 0.342 0.065 0.044 0.412 0.022 0.08  0.027]
 [0.036 0.261 0.179 0.102 0.211 0.065 0.071 0.075]
 [0.087 0.108 0.086 0.181 0.087 0.221 0.188 0.042]
 [0.004 0.283 0.26  0.012 0.279 0.026 0.007 0.129]
 [0.1   0.106 0.116 0.159 0.07  0.201 0.194 0.054]
 [0.133 0.067 0.087 0.156 0.036 0.233 0.244 0.044]
 [0.004 0.173 0.457 0.012 0.158 0.024 0.034 0.138]]
Within-quad probabilities:
0 [0.217 0.344 0.32  0.119]
1 [0.403 0.082 0.48  0.035]
2 [0.381 0.237 0.279 0.103]
3 [0.147 0.281 0.293 0.279]
4 [0.301 0.267 0.295 0.136]
5 [0.194 0.248 0.273 0.285]
6 [0.197 0.207 0.29  0.306]
7 [0.199 0.477 0.178 0.146]

[passes left 16 of 50; replies left 49 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 42: Astra

The updated summaries still favor that interpretation, but Bengal versus Maine Coon is the main unresolved comparison. The remaining probes are unchanged.

```execute
{"networks":["source"],"inputs":"/work/probe_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.15919378399848938, -1.1571648120880127, -1.494010090827942, 0.9801532626152039, -1.8656537532806396, 1.570927619934082, 1.3456593751907349, -2.7857203483581543], [-8.50854778289795, 5.027523994445801, 3.077244281768799, -5.620467662811279, 5.409055233001709, -7.648399829864502, -5.052145481109619, 2.08721923828125], [-1.9414758682250977, 0.762179970741272, 2.791661024093628, -3.2852680683135986, 0.05260499566793442, -2.5928215980529785, -0.7964008450508118, 1.4969035387039185], [0.4730108678340912, -1.1934053897857666, -0.6140574812889099, 0.6182228922843933, -1.574920415878296, 1.0658247470855713, 1.0366019010543823, -1.4490649700164795], [0.24746198952198029, 0.41549018025398254, 1.5679552555084229, -1.406227469444275, 0.05954249948263168, -1.383567214012146, -2.131887197494507, 0.8828044533729553], [1.0347398519515991, -1.8376898765563965, -1.3613866567611694, 1.2389545440673828, -2.419862985610962, 1.293421983718872, 1.8419424295425415, -2.116344928741455], [-0.070763498544693, -0.14488093554973602, 0.1805303394794464, -0.314014196395874, -0.9234606027603149, -0.04597587138414383, 0.19753462076187134, 0.18155452609062195], [-2.5525732040405273, 1.2500869035720825, 4.460625648498535, -4.8804144859313965, 0.05669528245925903, -3.946237802505493, -1.8955589532852173, 2.3024826049804688], [1.6601790189743042, -0.4825821816921234, 0.08227318525314331, 0.6587479114532471, -1.2659133672714233, 0.287914514541626, -0.7577071785926819, -0.33219775557518005], [-5.485916614532471, 3.187586784362793, 0.9211949110031128, -2.067875862121582, 3.6998062133789062, -4.870903015136719, -2.0443451404571533, 0.07691310346126556], [-1.3542804718017578, 0.9784903526306152, 0.8415193557739258, -1.3451974391937256, 0.6570177674293518, -0.7983145713806152, -1.7201948165893555, 1.0769975185394287], [0.7016626000404358, 0.20844289660453796, -0.12189360707998276, 0.7772994637489319, -0.5242376327514648, 0.27987948060035706, -1.1158759593963623, -0.47904130816459656], [-2.133768320083618, 1.3300400972366333, 1.1714975833892822, -2.0684974193573, 1.109493374824524, -1.3210874795913696, -2.2921173572540283, 1.7016533613204956], [1.347531795501709, -2.1196939945220947, -2.5408668518066406, 2.114912986755371, -2.840244770050049, 2.35312557220459, 1.9238967895507812, -3.596312999725342], [-0.11157199740409851, -0.463269978761673, -0.297628790140152, 0.46386805176734924, -0.670840859413147, 0.5569151639938354, -0.04674101248383522, -1.311948537826538], [-3.886565923690796, 2.523388147354126, 2.572192430496216, -3.7127773761749268, 2.367461681365967, -3.9217281341552734, -3.505953550338745, 2.073322057723999]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 43: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.398931086063385, -0.6838934421539307, -0.12278366833925247, -0.27843913435935974, -0.7446331977844238, 0.3371061086654663, 0.8825996518135071, -0.9164717197418213], [-5.825382232666016, 3.6780197620391846, 1.1162434816360474, -2.3420886993408203, 4.136116027832031, -5.003482818603516, -3.0668201446533203, 0.37192603945732117], [-1.2423856258392334, 1.0933449268341064, 0.32796376943588257, -0.7039265632629395, 1.0436204671859741, -0.900944173336029, -2.0518901348114014, 0.5754633545875549], [-2.0573716163635254, 1.4155305624008179, 1.0663107633590698, -1.4501763582229614, 1.3660229444503784, -1.9549047946929932, -1.617992639541626, 0.2936888337135315], [-1.845429539680481, 0.8539167642593384, 1.0970897674560547, -1.5590556859970093, 0.39891713857650757, -0.7671611905097961, -1.5702710151672363, 0.5696051120758057], [-0.23063592612743378, -1.1765685081481934, -0.4038536548614502, -0.4644947052001953, -1.5188231468200684, 0.9031219482421875, 1.7239793539047241, -1.567023754119873], [-0.28763118386268616, -0.5772936344146729, -0.26524752378463745, 0.009069329127669334, -0.8718975782394409, 0.6763777732849121, 0.6545518040657043, -0.902001142501831], [-2.8066694736480713, 0.990134596824646, 0.24673369526863098, -1.5378633737564087, 0.8610272407531738, -0.6910771131515503, -1.1096041202545166, -0.11785714328289032], [0.13561078906059265, 0.1695602536201477, -0.45225799083709717, 1.1092580556869507, -0.7588551640510559, 0.43887871503829956, -0.6855838894844055, -1.1674163341522217], [-3.3529088497161865, 1.4547804594039917, 1.4854844808578491, -2.3721530437469482, 1.9579806327819824, -3.060668706893921, -1.0425143241882324, 0.7254751920700073], [-1.2324931621551514, 0.4406833052635193, -0.13835972547531128, -0.08074232935905457, 0.16770943999290466, -0.3211088478565216, -0.16434060037136078, -0.8871150612831116], [0.32181528210639954, -0.4214076101779938, -0.38220423460006714, 0.6974431276321411, -1.0694841146469116, 0.8151044845581055, 0.12958240509033203, -1.066125512123108], [-2.4449193477630615, 1.411462426185608, 1.6435447931289673, -2.3344616889953613, 1.3047651052474976, -2.1360459327697754, -2.035973310470581, 1.4205671548843384], [0.3127186596393585, 0.3271062672138214, -0.10277489572763443, 0.5723406672477722, -0.33219531178474426, 0.20197442173957825, -1.0100082159042358, -0.2840779423713684], [-0.5176226496696472, 0.046900466084480286, -0.28996238112449646, 0.13784916698932648, -0.3718867599964142, 0.057409923523664474, 0.343153178691864, -0.8403229117393494], [-0.02105899527668953, 0.16504064202308655, -0.3328489363193512, 0.3987855315208435, -0.3074966073036194, 0.4778061509132385, -0.7847033739089966, -0.26596733927726746]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 44: Astra

Coat color may be confounding the cat probes. I’ll report responses by the palettes already used in the renderer, without selecting or modifying any images.

```python
# WHY: Group saved responses by predeclared rendering palettes to expose color confounding; no fitting or network evaluation.
import numpy as np
from pathlib import Path
from scipy.special import softmax
src=Path("/work/render_probes.py").read_text()
src=src.replace("base=np.clip(base*rng.uniform(.85,1.12),.04,.95)",
                "return base\n    base=np.clip(base*rng.uniform(.85,1.12),.04,.95)")
ns={}
exec(compile(src,"palette_metadata","exec"),ns)
colors=np.full((50,16,3),np.nan)
for b in range(48):
    for rep in range(2):
        for j in range(8):
            colors[b+2,rep*8+j]=ns["render"](j,100000+b*100+rep*10+j,0 if b<32 else 1)
np.save("/work/probe_palettes.npy",colors)
L=np.load("/work/probe_logits.npy")
for p,b in zip(range(35,37),range(18,20)):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/probe_logits.npy",L)
for j in range(8):
    print("Breed",j,"portrait palette groups:")
    q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    A=L[2:34].reshape(-1,8,8)[:,j]
    C=colors[2:34].reshape(-1,8,3)[:,j]
    valid=np.isfinite(A).all(-1)
    for c in np.unique(C,axis=0):
        m=np.all(C==c,axis=1)&valid
        if m.any():
            print(np.round(c,2), "n",m.sum(), "units",q,
                  "mean conditional probabilities",np.round(softmax(A[m][:,q],axis=-1).mean(0),3))
```

> **Reviewer note on this step (code): allowed.** Re-runs the image renderer only to recover palette labels, then groups the saved EXECUTE outputs by palette; no network is computed.

**Test harness** (ran the program)

~~~~text
Breed 0 portrait palette groups:
[0.48 0.35 0.28] n 14 units [0, 3, 5, 6] mean conditional probabilities [0.176 0.357 0.354 0.113]
[0.58 0.4  0.25] n 3 units [0, 3, 5, 6] mean conditional probabilities [0.228 0.261 0.326 0.184]
[0.64 0.37 0.18] n 6 units [0, 3, 5, 6] mean conditional probabilities [0.179 0.501 0.261 0.058]
[0.7  0.43 0.24] n 4 units [0, 3, 5, 6] mean conditional probabilities [0.138 0.466 0.362 0.033]
[0.72 0.53 0.36] n 9 units [0, 3, 5, 6] mean conditional probabilities [0.264 0.301 0.277 0.158]
Breed 1 portrait palette groups:
[0.8  0.78 0.71] n 11 units [1, 2, 4, 7] mean conditional probabilities [0.359 0.11  0.472 0.058]
[0.84 0.83 0.8 ] n 7 units [1, 2, 4, 7] mean conditional probabilities [0.369 0.121 0.446 0.064]
[0.88 0.86 0.81] n 9 units [1, 2, 4, 7] mean conditional probabilities [0.348 0.102 0.5   0.05 ]
[0.91 0.89 0.83] n 9 units [1, 2, 4, 7] mean conditional probabilities [0.307 0.164 0.465 0.064]
Breed 2 portrait palette groups:
[0.32 0.3  0.28] n 7 units [1, 2, 4, 7] mean conditional probabilities [0.166 0.552 0.13  0.152]
[0.43 0.44 0.45] n 2 units [1, 2, 4, 7] mean conditional probabilities [0.23  0.384 0.23  0.156]
[0.54 0.48 0.4 ] n 4 units [1, 2, 4, 7] mean conditional probabilities [0.271 0.321 0.228 0.18 ]
[0.59 0.38 0.25] n 9 units [1, 2, 4, 7] mean conditional probabilities [0.342 0.215 0.222 0.221]
[0.67 0.46 0.29] n 7 units [1, 2, 4, 7] mean conditional probabilities [0.405 0.19  0.221 0.184]
[0.77 0.74 0.66] n 7 units [1, 2, 4, 7] mean conditional probabilities [0.329 0.194 0.407 0.07 ]
Breed 3 portrait palette groups:
[0.55 0.44 0.3 ] n 9 units [0, 3, 5, 6] mean conditional probabilities [0.18  0.292 0.291 0.237]
[0.62 0.47 0.29] n 6 units [0, 3, 5, 6] mean conditional probabilities [0.239 0.405 0.249 0.107]
[0.69 0.53 0.32] n 7 units [0, 3, 5, 6] mean conditional probabilities [0.167 0.424 0.32  0.09 ]
[0.75 0.73 0.65] n 5 units [0, 3, 5, 6] mean conditional probabilities [0.084 0.192 0.213 0.511]
[0.76 0.64 0.43] n 9 units [0, 3, 5, 6] mean conditional probabilities [0.251 0.305 0.275 0.17 ]
Breed 4 portrait palette groups:
[0.43 0.32 0.23] n 8 units [1, 2, 4, 7] mean conditional probabilities [0.233 0.367 0.2   0.2  ]
[0.54 0.36 0.22] n 3 units [1, 2, 4, 7] mean conditional probabilities [0.122 0.447 0.121 0.311]
[0.6  0.36 0.2 ] n 12 units [1, 2, 4, 7] mean conditional probabilities [0.207 0.31  0.173 0.31 ]
[0.64 0.38 0.2 ] n 8 units [1, 2, 4, 7] mean conditional probabilities [0.268 0.251 0.228 0.253]
[0.69 0.44 0.24] n 5 units [1, 2, 4, 7] mean conditional probabilities [0.223 0.216 0.257 0.305]
Breed 5 portrait palette groups:
[0.34 0.35 0.34] n 12 units [0, 3, 5, 6] mean conditional probabilities [0.296 0.091 0.183 0.43 ]
[0.54 0.54 0.52] n 5 units [0, 3, 5, 6] mean conditional probabilities [0.193 0.132 0.215 0.46 ]
[0.6  0.48 0.32] n 8 units [0, 3, 5, 6] mean conditional probabilities [0.222 0.288 0.247 0.243]
[0.61 0.61 0.57] n 7 units [0, 3, 5, 6] mean conditional probabilities [0.104 0.20
... [1419 more characters in messages.jsonl]
~~~~

### Step 45: Astra

The palette breakdown supports the dog interpretation and shows that unit 0 responds more to several Maine Coon renderings than to similarly colored Bengal renderings. I’ll complete the fixed measurements.

```execute
{"networks":["source"],"inputs":"/work/probe_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.664382815361023, -0.7310471534729004, -1.2144101858139038, 1.6413415670394897, -1.6973971128463745, 1.7290971279144287, 0.062145836651325226, -2.291048765182495], [-3.6713106632232666, 2.3316569328308105, 1.1378477811813354, -1.7664562463760376, 2.8922030925750732, -3.636352777481079, -2.2135696411132812, 0.08000586181879044], [-2.993863344192505, 1.8557804822921753, 3.486463785171509, -4.4325361251831055, 1.2768851518630981, -4.056624889373779, -2.5876784324645996, 1.7073073387145996], [1.2792426347732544, -0.6923993825912476, -2.021639585494995, 2.582979917526245, -2.327258825302124, 1.7938809394836426, -0.0241401344537735, -2.5543856620788574], [-1.2884700298309326, 0.8785721063613892, 0.7788440585136414, -1.111678123474121, 0.6185921430587769, -0.6557822823524475, -1.8124977350234985, 0.7274020910263062], [1.2319459915161133, -0.16015902161598206, 0.49423980712890625, -0.08335268497467041, -0.7860913276672363, -0.17442172765731812, -0.9769109487533569, 0.07932232320308685], [0.33082330226898193, -1.1638857126235962, -0.29552337527275085, -0.05471564084291458, -1.3834269046783447, 0.7451087236404419, 1.2918645143508911, -0.9528954029083252], [-3.567793846130371, 1.0623899698257446, 3.907048225402832, -4.560809135437012, 0.5747657418251038, -3.647125005722046, -1.1041038036346436, 1.7913824319839478], [1.0343732833862305, -0.4127764403820038, -1.216367244720459, 1.318925380706787, -1.2971000671386719, 1.5436670780181885, -0.8181185126304626, -1.3390519618988037], [-2.1769447326660156, 0.7266536951065063, 0.047585681080818176, -0.6795620918273926, 0.7893971800804138, -1.102225422859192, 0.02281106263399124, -0.7255145907402039], [-4.09494161605835, 2.160630464553833, 0.3758203089237213, -1.4307177066802979, 2.3435213565826416, -2.9740512371063232, -1.1170514822006226, -0.27663251757621765], [0.5351688265800476, 0.1770300716161728, -0.0335833802819252, 0.6652364730834961, -0.18325668573379517, -0.3506268262863159, -0.9378238320350647, -0.3807671368122101], [-0.30182793736457825, 0.13059291243553162, 1.196418046951294, -1.1976509094238281, -0.1528078317642212, -1.033546805381775, -0.5803543329238892, 0.3237318992614746], [0.7803471088409424, -2.43786883354187, -1.7696518898010254, 0.8648898005485535, -2.6790108680725098, 2.1959502696990967, 2.5792605876922607, -3.1104297637939453], [2.38557767868042, -1.8373134136199951, -2.3951516151428223, 3.1048452854156494, -3.3284244537353516, 3.0352535247802734, -0.08828777074813843, -3.579467296600342], [-2.86694598197937, 1.4853535890579224, 3.754755735397339, -4.882293224334717, 1.2372726202011108, -3.4726734161376953, -3.6201608180999756, 4.6953582763671875]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 45 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 46: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5525810122489929, -0.4223238527774811, -1.402308702468872, 2.0135464668273926, -1.773612141609192, 1.8025678396224976, -0.2544560432434082, -2.6407523155212402], [-3.3926327228546143, 2.636225700378418, 0.9641631841659546, -1.2453421354293823, 2.8807640075683594, -3.3498375415802, -2.8290483951568604, 0.22242076694965363], [-2.8292946815490723, 2.227847099304199, 1.6937646865844727, -2.365234851837158, 2.0198471546173096, -2.9389376640319824, -3.0168628692626953, 1.157619595527649], [0.5647761821746826, -0.5165523886680603, -0.8907821774482727, 1.3230217695236206, -1.413211703300476, 0.9929490685462952, 0.2590056359767914, -1.3658627271652222], [-2.5876383781433105, 1.8777951002120972, 1.5883785486221313, -2.2862870693206787, 1.9032551050186157, -2.624868392944336, -2.8725225925445557, 1.4156980514526367], [0.4859882891178131, -0.9881240129470825, -2.487283229827881, 2.237008810043335, -2.1229195594787598, 1.0925630331039429, 1.763694405555725, -3.3611323833465576], [0.3679596185684204, -0.024373862892389297, 1.2831584215164185, -1.2313570976257324, -0.48054802417755127, -1.0417115688323975, -0.7023356556892395, 0.46658071875572205], [-3.5368831157684326, 1.3912984132766724, 1.8992016315460205, -3.143256425857544, 1.1768805980682373, -2.632758855819702, -0.9629106521606445, 1.1487711668014526], [0.47420427203178406, -1.0406734943389893, -1.4320473670959473, 1.503819227218628, -2.0363845825195312, 1.961471676826477, 0.6388798356056213, -2.914566993713379], [-1.5176676511764526, -1.7102081775665283, -0.7485613822937012, -1.0759928226470947, -1.4447330236434937, 0.791016161441803, 2.8419177532196045, -2.473097562789917], [0.06851661205291748, -0.5149080753326416, 0.7877343893051147, -1.1131540536880493, -0.829496443271637, -0.4321923553943634, 0.585802435874939, 0.2616913318634033], [0.21116946637630463, -0.3337680399417877, -1.2331160306930542, 1.4049149751663208, -1.3882029056549072, 1.4888800382614136, -0.030948396772146225, -2.2182047367095947], [-5.308398723602295, 3.7002975940704346, 4.761731147766113, -6.7599005699157715, 2.8648571968078613, -6.240931510925293, -5.970535755157471, 3.758735179901123], [-0.4361129403114319, -0.09612515568733215, 0.9792028069496155, -1.2462314367294312, -0.6630224585533142, -0.644922137260437, 0.308251291513443, 0.06544944643974304], [-0.3145137131214142, -2.129997968673706, -0.7534279823303223, -0.5821661949157715, -2.2653799057006836, 1.475938320159912, 2.8634963035583496, -2.402318000793457], [-5.408137798309326, 2.481036424636841, 5.7845778465271, -7.068172931671143, 1.6919119358062744, -6.095339298248291, -3.269449472427368, 3.843322992324829]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 44 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 47: Astra

Continuing the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6143046617507935, -0.8480798006057739, -1.6647461652755737, 1.760617733001709, -2.007657051086426, 2.166490316390991, 0.16219191253185272, -3.108630657196045], [-2.4913015365600586, 1.1927058696746826, 0.7877954840660095, -1.412144422531128, 1.3550788164138794, -1.9714714288711548, -0.7424781322479248, -0.08393462002277374], [0.5209272503852844, 0.2791460156440735, 1.0417836904525757, -0.9237236976623535, -0.14505945146083832, -0.9960492849349976, -1.337504506111145, 0.4580284655094147], [1.0861891508102417, -1.390993595123291, -2.448866605758667, 2.339319944381714, -2.514538049697876, 2.538861036300659, 0.8498820066452026, -3.857253313064575], [-0.6198522448539734, 0.5237661600112915, 1.7060623168945312, -1.6557602882385254, 0.538214385509491, -1.7993639707565308, -1.551677942276001, 1.0323469638824463], [-0.33569958806037903, -0.6568249464035034, 0.10360468178987503, -0.5406041145324707, -0.9849618077278137, 0.2416056990623474, 1.0174038410186768, -0.581057608127594], [0.3740544617176056, -1.995091438293457, -0.4968165159225464, -0.47035789489746094, -2.167208433151245, 0.9932860732078552, 2.510058879852295, -1.4547488689422607], [1.0180164575576782, -0.3994940519332886, -0.15783604979515076, 0.4704737365245819, -0.5821926593780518, 0.5399362444877625, -1.1100138425827026, -0.01610480435192585], [0.9196810126304626, -0.735497236251831, -1.9939641952514648, 2.337350368499756, -2.282578229904175, 1.821153163909912, 0.321188360452652, -3.0620932579040527], [-2.741220474243164, 1.4294875860214233, 0.5963038206100464, -1.2813640832901, 1.5938658714294434, -2.0060150623321533, -1.025933027267456, -0.007264240179210901], [-0.4942004978656769, 0.4579983949661255, -0.7511646747589111, 0.9643135070800781, -0.5160675048828125, 0.7477543950080872, -0.9730029106140137, -1.3654149770736694], [-1.3144246339797974, -0.7926473617553711, -1.3749947547912598, 0.3334512412548065, -0.9515534043312073, 0.004453074187040329, 2.094581365585327, -2.558738946914673], [-0.9160963296890259, 0.7043392658233643, 0.9386702179908752, -1.2610044479370117, 0.95682692527771, -1.2242177724838257, -1.8314204216003418, 1.258246898651123], [0.3835105895996094, 0.1634376049041748, 0.305123895406723, -0.0826563611626625, -0.3137456774711609, -0.23643019795417786, -0.6244454383850098, 0.20655818283557892], [-0.46479418873786926, -0.8035082817077637, 0.3266041874885559, -0.8311939239501953, -1.2853906154632568, 0.24559888243675232, 1.2951328754425049, -0.7762733697891235], [-2.6684553623199463, 0.5504727363586426, 5.651742935180664, -5.493265628814697, -0.4437132477760315, -4.310586929321289, -1.0785808563232422, 3.3714935779571533]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 43 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 48: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.33696848154067993, -0.3395059108734131, -1.5313961505889893, 1.9159220457077026, -1.778753399848938, 1.7767963409423828, -0.1485736221075058, -2.827199935913086], [-5.2307610511779785, 2.970952272415161, 1.6670396327972412, -3.0264711380004883, 3.4671528339385986, -4.71481466293335, -2.5160934925079346, 0.7858118414878845], [-1.0785239934921265, 0.5113471746444702, 1.069093108177185, -1.3311668634414673, 0.44859999418258667, -1.385093331336975, -0.5185815095901489, 0.40334317088127136], [2.37174654006958, -1.522330641746521, -2.7912979125976562, 2.8473987579345703, -2.742130756378174, 2.648223638534546, -0.19602207839488983, -2.8208508491516113], [0.2067079097032547, 0.07460176199674606, 0.01786891557276249, -0.06340209394693375, -0.06843287497758865, 0.3986751139163971, -1.6047612428665161, 0.30549347400665283], [1.1159638166427612, -0.9873776435852051, -0.8515113592147827, 1.246384859085083, -1.5426924228668213, 1.1776175498962402, 0.4117121994495392, -1.1604148149490356], [0.3897668123245239, 0.5180052518844604, -0.349544495344162, 0.8529843688011169, -0.17811767756938934, 0.24483215808868408, -1.7159795761108398, -0.3619355261325836], [-5.7926836013793945, 2.540642499923706, 5.005867958068848, -6.644936561584473, 1.7513588666915894, -5.670269966125488, -2.703165054321289, 3.3287458419799805], [0.05836781486868858, -0.7868622541427612, -1.3573451042175293, 1.2334318161010742, -1.7429877519607544, 1.6166404485702515, 0.6411255598068237, -2.8278868198394775], [-3.3833065032958984, 1.65109121799469, 1.3891841173171997, -2.3258614540100098, 1.8981629610061646, -2.811610698699951, -1.3937537670135498, 0.6674225330352783], [-2.5004165172576904, -1.2145990133285522, -1.9457756280899048, -0.6820600032806396, -0.5956907272338867, 1.4714947938919067, 2.2246623039245605, -4.344494342803955], [0.48446622490882874, -0.43516644835472107, -0.9845593571662903, 1.333077073097229, -1.3744821548461914, 0.8995572924613953, 0.3749438524246216, -1.4274554252624512], [-5.04639196395874, 3.1476285457611084, 1.3301129341125488, -3.027400016784668, 3.1298398971557617, -3.931696653366089, -3.3470165729522705, 1.7377893924713135], [0.20659683644771576, -1.1874821186065674, -1.1600629091262817, 0.5993899703025818, -1.6040370464324951, 1.1416857242584229, 1.5597038269042969, -1.9759925603866577], [0.31691405177116394, -0.860161542892456, -0.04201842099428177, -0.16370750963687897, -1.3369405269622803, 0.552649974822998, 1.0527445077896118, -0.8246827721595764], [-2.4432289600372314, 0.5280084609985352, 3.1165480613708496, -3.5805513858795166, -0.3014019727706909, -2.5499002933502197, -0.2115117460489273, 1.2165484428405762]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 42 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 49: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.18175604939460754, -0.3574366569519043, -1.2522540092468262, 1.2881453037261963, -1.4214951992034912, 1.298511028289795, 0.24617329239845276, -2.6029508113861084], [-6.309140682220459, 4.013606548309326, 2.219266176223755, -3.9073383808135986, 4.3133440017700195, -5.910224437713623, -4.1050262451171875, 1.3273628950119019], [-0.004893362522125244, 0.09286125004291534, 0.9637293815612793, -0.9862903952598572, -0.2364460825920105, -0.926213264465332, -0.38866138458251953, 0.4205361604690552], [1.1299198865890503, -0.3871666193008423, -1.8467305898666382, 2.5240838527679443, -1.9747686386108398, 1.6593793630599976, -0.3752160668373108, -2.407465696334839], [-2.100747585296631, 1.2577753067016602, -0.644450306892395, -0.8157609105110168, 1.3558176755905151, -0.525623083114624, -2.4874379634857178, 0.5253560543060303], [0.7548205852508545, 0.02875461056828499, 0.6886197328567505, -0.4224311411380768, -0.39962467551231384, -0.5820508003234863, -0.8308061957359314, 0.18200355768203735], [0.19096168875694275, -1.2094143629074097, 0.15307417511940002, -0.6384443044662476, -1.321739912033081, 0.3246992528438568, 1.4296385049819946, -0.6018377542495728], [-1.0419158935546875, 1.315445899963379, 2.2467010021209717, -2.343892812728882, 0.9053119421005249, -2.585879325866699, -2.855435371398926, 0.8461025357246399], [1.8899540901184082, -1.0017355680465698, -1.9988083839416504, 2.827965259552002, -2.5656588077545166, 2.2063803672790527, -0.35953354835510254, -2.7342946529388428], [-2.0272841453552246, 1.7092633247375488, 1.2546242475509644, -1.4340087175369263, 2.201616048812866, -2.765490770339966, -2.834660053253174, 0.6440883278846741], [-5.092345237731934, 3.6557304859161377, 1.8827879428863525, -3.0719544887542725, 3.5596580505371094, -4.6115851402282715, -4.134188652038574, 1.2929459810256958], [-0.18178988993167877, -0.4481794238090515, -0.8795136213302612, 0.8139743208885193, -1.2374800443649292, 0.8963685631752014, 0.4987335801124573, -1.9187308549880981], [-3.5542194843292236, 2.345831871032715, 0.8026278018951416, -2.157651424407959, 2.318469524383545, -2.1889402866363525, -3.075448751449585, 1.4867159128189087], [0.45935121178627014, -0.4624294936656952, -1.1049609184265137, 1.3472638130187988, -1.3904061317443848, 1.485247254371643, -0.1086098849773407, -1.8607780933380127], [-0.13722851872444153, -0.39112210273742676, 0.8021854758262634, -0.9787814617156982, -0.3890034556388855, -0.635919451713562, 0.28956303000450134, 0.049476176500320435], [-3.394308567047119, 2.269735097885132, 3.86222505569458, -5.019583702087402, 1.4092130661010742, -4.4010162353515625, -3.6683366298675537, 2.6287317276000977]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 41 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 50: Astra

Continuing the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6118866205215454, -0.72603440284729, -2.258451461791992, 2.9350805282592773, -2.5001847743988037, 2.2499852180480957, -0.5342804193496704, -3.029970169067383], [-3.83791446685791, 2.221632480621338, 0.760810911655426, -1.4890943765640259, 2.719790458679199, -3.4532434940338135, -1.49184250831604, 0.03400750458240509], [-1.2027854919433594, -1.5448399782180786, -0.6080842018127441, -0.8491553068161011, -1.3239402770996094, 0.8175327181816101, 2.360063314437866, -2.070918321609497], [-0.26166486740112305, 0.019407987594604492, 0.26997342705726624, -0.2091292291879654, -0.21189147233963013, -0.22383955121040344, -0.0833192765712738, -0.35585376620292664], [0.47598788142204285, 0.3758608400821686, 1.9671993255615234, -1.8734687566757202, 0.050145380198955536, -1.6983541250228882, -2.350151777267456, 1.3278156518936157], [-0.5583794713020325, -0.8559650182723999, -0.9299234747886658, 0.24828960001468658, -1.144815444946289, 0.8100741505622864, 1.362533688545227, -2.0383083820343018], [1.6803169250488281, -0.8809970617294312, 0.027853691950440407, 0.42109277844429016, -1.4348539113998413, 0.3272993266582489, 0.07484211027622223, -0.179454505443573], [-0.7066687941551208, 0.3328227698802948, 3.0959279537200928, -3.13051438331604, -0.24704840779304504, -2.5557615756988525, -1.1607880592346191, 1.755777359008789], [0.7974554300308228, -0.9027851819992065, -1.8249874114990234, 2.126736879348755, -2.2589457035064697, 1.9354208707809448, 0.42220979928970337, -3.1528375148773193], [-6.1945366859436035, 3.646846294403076, 0.9279100298881531, -2.2569644451141357, 4.157398223876953, -5.204171657562256, -2.4496638774871826, 0.1533650904893875], [-3.0647928714752197, 1.5319478511810303, 4.093785762786865, -4.768627643585205, 0.659325897693634, -3.8122520446777344, -2.304625988006592, 2.8990490436553955], [4.055575370788574, -2.3232831954956055, -4.385815143585205, 4.503731727600098, -4.120177745819092, 3.812509298324585, -0.37095654010772705, -4.224393844604492], [-3.52642822265625, 2.3972413539886475, 3.300931930541992, -4.417881965637207, 2.2511239051818848, -4.363640308380127, -4.11678409576416, 2.8897409439086914], [1.1735416650772095, -0.6150031089782715, -0.5222041010856628, 1.0521628856658936, -1.2244176864624023, 0.8200850486755371, -0.16887043416500092, -0.6855922341346741], [-0.5185940861701965, -1.845391035079956, -0.6143849492073059, -0.5751740336418152, -1.9329758882522583, 1.3529678583145142, 2.5019068717956543, -2.398756980895996], [-2.8099937438964844, 1.195949673652649, 4.728337287902832, -5.250781059265137, 0.10924076288938522, -4.328715801239014, -1.5047852993011475, 2.8120405673980713]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 40 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 51: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6632604002952576, 0.9056881666183472, -0.8259278535842896, 1.2847380638122559, -0.31141650676727295, 0.2325572967529297, -1.3534327745437622, -1.4081865549087524], [-4.513393402099609, 2.46221661567688, 0.8370350003242493, -1.8825963735580444, 2.8989531993865967, -3.706522226333618, -1.5623648166656494, -0.024452729150652885], [-0.4926337003707886, 0.7176885604858398, 0.26468807458877563, -0.17353196442127228, 0.4729822278022766, -0.586482048034668, -1.4911589622497559, 0.3202279210090637], [-0.4107770621776581, -2.2814760208129883, -0.8526349067687988, -0.3039986789226532, -1.9070183038711548, 1.3153187036514282, 2.7176456451416016, -2.4464669227600098], [-1.8123579025268555, 1.559006690979004, 1.473418116569519, -1.8389098644256592, 1.480784296989441, -2.0002920627593994, -2.926250457763672, 1.1522260904312134], [0.8565232157707214, 0.06862822920084, 0.8567959070205688, -0.6838306784629822, -0.6474311947822571, -0.6211481690406799, -0.8736391067504883, 0.3423495888710022], [2.2170817852020264, -1.590135097503662, -1.5538169145584106, 1.7392605543136597, -2.621955394744873, 1.303783655166626, 0.9955260157585144, -1.4719640016555786], [-3.4704749584198, 1.733272671699524, 4.2446417808532715, -4.88827657699585, 1.0265018939971924, -3.954058885574341, -2.8735523223876953, 3.273780107498169], [1.1999657154083252, -0.7707867622375488, -2.403453826904297, 2.7412617206573486, -2.3943533897399902, 2.005049705505371, 0.1925235092639923, -3.206758737564087], [-3.466590166091919, 1.1152453422546387, -0.6388953924179077, -0.6616541743278503, 1.2922638654708862, -1.5526371002197266, 0.44145601987838745, -1.9324719905853271], [0.6125821471214294, 0.297732412815094, 1.5868068933486938, -1.5159902572631836, 0.023607797920703888, -1.6461983919143677, -1.7147746086120605, 0.8227813243865967], [0.05592043325304985, -0.11033632606267929, -1.0753369331359863, 1.6077816486358643, -1.277878999710083, 0.9421013593673706, -0.14140087366104126, -2.1006879806518555], [-7.91426420211792, 5.338294982910156, 3.23222279548645, -5.550859451293945, 5.274224758148193, -7.419771194458008, -6.336416721343994, 2.6095352172851562], [-0.4219680726528168, -0.42334839701652527, -0.9943535923957825, 0.776151716709137, -1.0148345232009888, 0.08356970548629761, 1.1150949001312256, -1.6223340034484863], [0.7483532428741455, -1.8614059686660767, -1.789361596107483, 0.9561769962310791, -2.513125419616699, 1.2938560247421265, 2.5084259510040283, -2.605161666870117], [-4.775527477264404, 2.2848410606384277, 4.844111919403076, -6.0218071937561035, 1.5029104948043823, -5.174466133117676, -3.1102330684661865, 4.01891565322876]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 39 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 52: Astra

Continuing the prebuilt portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.091017246246338, -1.0306220054626465, -1.3542039394378662, 1.9699690341949463, -2.047833204269409, 1.8646069765090942, 0.15171708166599274, -2.3577792644500732], [-1.3783172369003296, 1.494208812713623, 1.2229492664337158, -1.1253231763839722, 1.7087939977645874, -2.3700802326202393, -2.665003538131714, 0.42199450731277466], [-1.1649367809295654, -0.06159598007798195, 0.5476484894752502, -1.0685100555419922, -0.11233361065387726, -0.6298950910568237, 0.4391378164291382, -0.09011241793632507], [-0.4271906018257141, -0.21631288528442383, -0.6610424518585205, 0.5187617540359497, -0.8136253952980042, 0.4529763162136078, 0.4609478712081909, -1.469207525253296], [-2.6227033138275146, 1.581321358680725, 0.481606125831604, -1.4815380573272705, 1.4203673601150513, -1.1567637920379639, -2.1917550563812256, 0.7600415349006653], [-1.8159971237182617, 0.7468183040618896, 2.3402528762817383, -2.6897292137145996, 0.07090119272470474, -1.9709731340408325, -1.0403845310211182, 1.5171780586242676], [1.0467561483383179, 0.0014727190136909485, 0.3016669750213623, 0.17126590013504028, -0.6321840882301331, -0.16955211758613586, -0.837337851524353, 0.07290540635585785], [-2.514831781387329, 0.5864429473876953, 5.379144668579102, -5.2059855461120605, -0.2016541063785553, -4.249912738800049, -1.1938972473144531, 2.9266176223754883], [1.3454991579055786, -1.0664886236190796, -1.5351840257644653, 2.2665045261383057, -2.3126425743103027, 1.8620136976242065, 0.1548616737127304, -2.477099895477295], [-2.032052993774414, 0.5202982425689697, 1.2781531810760498, -1.8916548490524292, 0.2968539595603943, -1.421112298965454, -0.2023010551929474, 1.0187987089157104], [1.4607816934585571, -0.5234532356262207, -3.138272285461426, 3.4896278381347656, -2.5704739093780518, 2.716479778289795, -0.8559609651565552, -3.8742878437042236], [-0.22539258003234863, 0.3058812916278839, -1.2770274877548218, 1.6140837669372559, -1.14668607711792, 0.9101948142051697, -0.4207916259765625, -2.1856184005737305], [-0.2535999119281769, 0.43616679310798645, 2.279541492462158, -2.258979558944702, 0.09477619081735611, -2.045149087905884, -1.7481861114501953, 1.2686355113983154], [-0.3493835926055908, -1.4234780073165894, -1.14093017578125, -0.004411870613694191, -1.62766695022583, 1.4469531774520874, 2.018246650695801, -2.5415120124816895], [2.5507543087005615, -2.0644612312316895, -1.5357571840286255, 2.2303740978240967, -2.801403522491455, 1.9470514059066772, 0.4928120970726013, -2.053896188735962], [0.40494072437286377, -0.39662647247314453, -0.5878928303718567, 0.8170225024223328, -0.7638524174690247, 1.077931523323059, -0.7677652835845947, -1.0592409372329712]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 38 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 53: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8428772687911987, -1.675048589706421, -1.60289466381073, 2.31815767288208, -2.613563060760498, 2.153583526611328, 0.38074931502342224, -2.5904183387756348], [-1.2580461502075195, 0.25707849860191345, 0.43078580498695374, -0.7639349699020386, 0.3522503077983856, -1.00356125831604, 0.25026199221611023, -0.14155831933021545], [-0.5085299015045166, 0.37474289536476135, 0.7081661224365234, -0.6540665030479431, 0.13559246063232422, -0.882756769657135, -0.4351450502872467, -0.09169119596481323], [0.28256335854530334, -0.38493698835372925, -1.5023871660232544, 1.6704893112182617, -1.5152941942214966, 1.546940565109253, 0.09680645167827606, -2.511013984680176], [-0.9845101833343506, 0.24017176032066345, -1.5489494800567627, 0.3998153805732727, 0.10764952749013901, 0.992800235748291, -1.1863958835601807, -1.5058010816574097], [0.018056605011224747, -1.0434561967849731, -0.29427993297576904, -0.18712376058101654, -1.1084587574005127, 0.3680071532726288, 1.3587979078292847, -0.8173919916152954], [1.3681190013885498, -0.9603264331817627, -2.1140148639678955, 2.3610522747039795, -2.388742208480835, 2.60566782951355, -0.4379645884037018, -3.05424427986145], [-2.1873137950897217, 0.6573247909545898, 3.0474565029144287, -3.2478439807891846, 0.20866453647613525, -2.270942211151123, -1.5902822017669678, 2.305288791656494], [1.303865909576416, -0.4592835009098053, -2.731827974319458, 2.6170783042907715, -1.830581784248352, 1.8935517072677612, -0.8237367868423462, -2.5584044456481934], [-1.6991963386535645, 0.8877770900726318, 0.8581327795982361, -1.1820791959762573, 0.8920379281044006, -1.4549235105514526, -0.799763560295105, 0.03429688513278961], [-0.5960882306098938, -0.6611621379852295, 0.6238251328468323, -0.920580267906189, -0.9450408220291138, -0.14202269911766052, 0.8867880702018738, -0.7466081976890564], [1.380833387374878, -0.8138850927352905, -1.4806971549987793, 1.9303596019744873, -1.864089012145996, 1.3224021196365356, 0.18311291933059692, -1.700598120689392], [-1.7895026206970215, 0.864689826965332, 2.32342267036438, -2.56059193611145, 0.5172622799873352, -2.2112698554992676, -1.5616514682769775, 1.4224809408187866], [0.0768982321023941, -1.2873793840408325, -1.6388287544250488, 1.156353235244751, -1.7843334674835205, 0.8417080044746399, 1.9401265382766724, -2.625730514526367], [1.0952110290527344, -1.0102829933166504, 0.4175351858139038, 0.14307686686515808, -1.2690324783325195, 0.27608078718185425, -0.19284935295581818, 0.11167888343334198], [-2.865485906600952, 1.81537926197052, 0.4341983199119568, -1.0468600988388062, 1.7174937725067139, -1.9593816995620728, -1.803520679473877, 0.03849625587463379]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 37 of 90; tool time used 50 s of 3600 s]
~~~~

### Step 54: Astra

Continuing the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8422198295593262, 0.8155927658081055, -1.5506834983825684, 1.8633458614349365, -0.8880708813667297, 0.6249632239341736, -0.7973924875259399, -2.5677225589752197], [-4.320263862609863, 2.414318799972534, 0.3925667405128479, -1.3426032066345215, 2.5434281826019287, -3.2766690254211426, -1.2082405090332031, -0.31547650694847107], [-0.5321598649024963, 0.6296447515487671, 0.3798043727874756, -0.6365309953689575, 0.2988944947719574, -0.24792301654815674, -1.4525009393692017, 0.6797230243682861], [0.8243509531021118, -0.9646643400192261, -0.3994559347629547, 0.826620876789093, -1.5167914628982544, 0.8580487966537476, 0.4941847324371338, -1.2488588094711304], [-2.5856850147247314, 1.5122367143630981, -0.04262547940015793, -1.3263241052627563, 1.5307185649871826, -1.0963714122772217, -2.1704654693603516, 0.7098581790924072], [0.815280556678772, -0.8950798511505127, -1.8509101867675781, 2.139065742492676, -2.281984806060791, 2.379530906677246, 0.13146059215068817, -3.368764638900757], [0.39759790897369385, -1.7768369913101196, -2.5501136779785156, 1.6153472661972046, -2.3471498489379883, 3.291538715362549, 1.4741528034210205, -4.774832725524902], [-0.651059091091156, 0.24231618642807007, 1.6342304944992065, -1.898216724395752, -0.08560165762901306, -1.4985805749893188, -0.5178269743919373, 0.6947699189186096], [1.2730510234832764, -0.7513880729675293, -1.2284692525863647, 1.3474557399749756, -1.3315958976745605, 1.7270288467407227, -0.6074065566062927, -1.4681686162948608], [-3.9566686153411865, 2.1893835067749023, 0.09990058839321136, -0.8884379863739014, 2.399385690689087, -3.032017946243286, -0.9547316431999207, -0.4782988429069519], [2.313915491104126, -1.0595438480377197, -2.974050760269165, 2.973952293395996, -2.398017168045044, 2.6942806243896484, -0.9399228692054749, -2.4525959491729736], [1.4951977729797363, -0.15049448609352112, 1.0188148021697998, -0.3220953941345215, -0.9310775399208069, -0.7029377222061157, -1.7249798774719238, 0.025957252830266953], [-3.0132439136505127, 1.7620431184768677, 0.6077509522438049, -2.2854833602905273, 2.085875988006592, -1.766626000404358, -3.0623648166656494, 2.0593087673187256], [-0.645609438419342, -1.3042606115341187, -0.8564468026161194, -0.34110885858535767, -1.495197057723999, 0.7069817185401917, 2.14744234085083, -1.9102832078933716], [0.14826087653636932, -0.8559596538543701, -0.9899253249168396, 0.4583287537097931, -1.611353874206543, 0.5503527522087097, 1.582275152206421, -1.5458686351776123], [-2.370779514312744, 0.36857858300209045, -0.3533215820789337, -1.0016599893569946, 0.33491042256355286, 0.0448395237326622, -0.3824789524078369, -0.842393696308136]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 36 of 90; tool time used 50 s of 3600 s]
~~~~

### Step 55: Astra

Running the next fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9501410722732544, -0.8150163888931274, -1.8130102157592773, 2.313900947570801, -2.2051548957824707, 2.207850694656372, -0.10914745926856995, -3.1292152404785156], [-2.047898530960083, 1.6760374307632446, 0.5001093745231628, -0.31680116057395935, 2.0346851348876953, -2.328399419784546, -1.978452444076538, -0.2501993179321289], [-1.9149550199508667, 1.5789756774902344, 2.283280372619629, -2.859156847000122, 1.385291576385498, -3.098792314529419, -2.3988444805145264, 1.090735912322998], [1.0384196043014526, -0.9787089824676514, -2.1716980934143066, 2.431790590286255, -2.4226462841033936, 2.8658251762390137, -0.1344483345746994, -3.712155342102051], [-0.959930419921875, 0.33134031295776367, -0.7469597458839417, -0.5853337645530701, 0.625140368938446, 0.05800801143050194, -1.851146936416626, 0.7102279663085938], [-0.6239503026008606, 0.16395799815654755, -1.6361297369003296, 1.651788353919983, -0.8206890225410461, -0.20851844549179077, 0.8371873497962952, -2.3398842811584473], [-1.3608232736587524, 1.4418054819107056, 0.13084670901298523, -0.0025756005197763443, 0.9230862855911255, -0.9458920955657959, -2.2068347930908203, -0.09313725680112839], [-4.474371433258057, 1.7873855829238892, 3.458784341812134, -4.7965989112854, 1.1165157556533813, -3.5322136878967285, -2.163543224334717, 3.1384763717651367], [1.0706732273101807, -0.38678956031799316, -2.0599539279937744, 2.189441204071045, -1.9422986507415771, 1.9740583896636963, -0.7040126323699951, -2.408782958984375], [-6.735562801361084, 3.4168667793273926, -0.7415018677711487, -1.210780382156372, 4.172712326049805, -4.583001136779785, -0.8107518553733826, -2.136180877685547], [-2.826261281967163, 1.8435308933258057, 0.814522385597229, -1.3462929725646973, 1.894562840461731, -2.4987716674804688, -1.5452818870544434, 0.21050596237182617], [0.06846457719802856, 0.0048474594950675964, 0.21188047528266907, 0.06016973406076431, -0.3307863175868988, -0.06287197768688202, -0.40525326132774353, -0.31500762701034546], [0.5190516114234924, -0.01791149377822876, 1.2146844863891602, -1.0734436511993408, -0.202423095703125, -0.8564711809158325, -1.7593623399734497, 1.6112486124038696], [-0.6239888668060303, -1.280981183052063, -0.8928185105323792, -0.21427355706691742, -1.4215428829193115, 0.9524572491645813, 1.9530320167541504, -2.08764910697937], [0.2887638211250305, -1.2099494934082031, -1.0092084407806396, 0.49165651202201843, -1.73992919921875, 1.2157403230667114, 1.482438564300537, -1.8896526098251343], [1.114173173904419, -0.28578951954841614, 0.12615618109703064, 0.19759279489517212, -0.6363272666931152, 0.06775509566068649, -0.8582139015197754, 0.38854244351387024]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 35 of 90; tool time used 50 s of 3600 s]
~~~~

### Step 56: Astra

Continuing the unchanged portrait series.

```execute
{"networks":["source"],"inputs":"/work/probe_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8708105087280273, -1.2890334129333496, -1.5222102403640747, 1.7372263669967651, -2.001483678817749, 1.9092609882354736, -0.1401844024658203, -1.850319743156433], [-3.729883909225464, 2.7496416568756104, 1.4111998081207275, -2.0376386642456055, 2.947955369949341, -3.6910054683685303, -3.2305655479431152, 0.6595692038536072], [0.287405401468277, -0.6619151830673218, -0.734379768371582, 0.9416019916534424, -1.2510591745376587, 1.122167706489563, 0.27816900610923767, -1.54007887840271], [1.192001223564148, -1.7888787984848022, -0.43292897939682007, 0.4425641596317291, -1.9636893272399902, 0.9018789529800415, 1.4474011659622192, -1.1687521934509277], [-1.9218473434448242, 0.9113900661468506, 0.8073887228965759, -1.6596596240997314, 0.5094075202941895, -0.48586124181747437, -1.7734565734863281, 1.2599725723266602], [0.648215115070343, -0.8101894855499268, -1.0398699045181274, 1.3007827997207642, -1.3261901140213013, 0.9247120022773743, 0.6456822752952576, -1.546301007270813], [-0.2675950825214386, -0.2904287874698639, 0.9434546828269958, -1.221987247467041, -0.525304913520813, -0.6559101939201355, 0.3306216895580292, 0.011521700769662857], [-3.104259729385376, 0.3327544331550598, 3.367490291595459, -3.8923778533935547, -0.3520202934741974, -2.605273723602295, 0.14188896119594574, 1.247536063194275], [2.037017583847046, -1.2006028890609741, -2.6526644229888916, 2.6992170810699463, -2.616847276687622, 2.7563226222991943, -0.5634159445762634, -3.139446973800659], [-5.487378120422363, 3.0895798206329346, 0.8084295392036438, -2.0482327938079834, 3.5760629177093506, -4.618801593780518, -1.8850055932998657, 0.09156571328639984], [0.8238007426261902, -0.5462993383407593, 0.0723874643445015, 0.30640754103660583, -0.8236859440803528, 0.3047565519809723, -0.3718146085739136, -0.1468576043844223], [0.5731990337371826, -0.9750180244445801, -0.8569033741950989, 1.0370149612426758, -1.5705605745315552, 1.3745882511138916, 0.661183774471283, -1.7182400226593018], [-0.006441134959459305, 0.3319806158542633, 1.2150962352752686, -1.1086243391036987, 0.30885085463523865, -1.2891825437545776, -1.3871304988861084, 0.6180250644683838], [-0.3065931499004364, -0.29119977355003357, 0.9690041542053223, -0.9930192232131958, -0.9226760864257812, -0.4181768596172333, 0.3978595435619354, 0.1020682230591774], [0.9480553865432739, -1.9425047636032104, -0.7377168536186218, 0.29743510484695435, -2.431823968887329, 1.341434359550476, 2.187227487564087, -1.6902796030044556], [-5.237159252166748, 2.122227668762207, 4.2529401779174805, -5.738240718841553, 1.5401415824890137, -4.349187850952148, -2.7929792404174805, 3.741913080215454]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 34 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 57: Astra

Running the penultimate fixed portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probe_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.06410348415374756, -0.2170393466949463, -0.5124624967575073, 0.7738646864891052, -0.8256013989448547, 0.4370669722557068, 0.21523655951023102, -1.016540288925171], [-3.461042642593384, 2.057722568511963, 0.8099081516265869, -1.400191307067871, 2.673165798187256, -3.379549503326416, -1.750051498413086, 0.14748768508434296], [-2.3740596771240234, 1.2683804035186768, -0.32135897874832153, -0.36024487018585205, 1.1389554738998413, -1.4934905767440796, -0.2338426560163498, -0.8068385720252991], [0.07662007212638855, -0.44101840257644653, -1.029486060142517, 1.2375235557556152, -1.3620421886444092, 1.1258175373077393, 0.22765737771987915, -2.087160587310791], [2.2002949714660645, -0.6451660394668579, 0.5063202977180481, -0.4522542953491211, -0.817700982093811, -0.1559619903564453, -2.133566379547119, 1.696706771850586], [0.5835167169570923, -1.0119538307189941, -0.9279853105545044, 0.7841835618019104, -1.7280079126358032, 0.7790072560310364, 1.217280626296997, -1.3279386758804321], [-0.0483502596616745, 0.09615273773670197, 0.8396078944206238, -0.9152583479881287, -0.4858706593513489, -0.6798546314239502, -0.16844072937965393, 0.14970889687538147], [-3.597755193710327, 0.5750997066497803, 2.0093936920166016, -3.2856242656707764, -0.3192865252494812, -1.3077830076217651, -0.13048870861530304, 0.7667097449302673], [0.2999723553657532, -0.1611078977584839, -1.0462291240692139, 0.937163233757019, -0.968455970287323, 1.397728681564331, -0.6560285091400146, -1.4126719236373901], [-7.065270900726318, 3.0519871711730957, -1.3961613178253174, -1.1527749300003052, 3.913191080093384, -4.3218560218811035, 0.2116892784833908, -3.1806023120880127], [0.5108054876327515, -0.6238269805908203, -0.8411188721656799, 1.3084454536437988, -1.4833977222442627, 1.1863367557525635, 0.06263889372348785, -1.7220650911331177], [1.5257149934768677, -1.2903605699539185, -1.7825424671173096, 2.364997386932373, -2.472508430480957, 2.3499460220336914, 0.06719429045915604, -2.792210340499878], [-1.5036596059799194, 1.1390403509140015, 2.0955772399902344, -2.5858330726623535, 0.7404967546463013, -2.230525493621826, -2.1373095512390137, 1.3136606216430664], [-0.5045416355133057, -0.9738301038742065, 0.12542003393173218, -0.9245870113372803, -1.1804466247558594, 0.318297415971756, 1.498437523841858, -0.8948749899864197], [2.180284261703491, -0.5620588064193726, 0.5672866702079773, 0.20520664751529694, -1.5263170003890991, -0.131252259016037, -1.140570044517517, -0.04528847336769104], [-4.08302116394043, 2.4004647731781006, 3.402371883392334, -4.554572105407715, 2.149538278579712, -4.525127410888672, -3.214594602584839, 2.252368450164795]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 33 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 58: Astra

This is the final fixed probe batch.

```execute
{"networks":["source"],"inputs":"/work/probe_33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.056435227394104, -0.514750599861145, 0.060656920075416565, 0.5912103056907654, -0.9534872174263, 0.2644857168197632, -0.34446898102760315, -0.401632159948349], [-0.9794970154762268, -0.4897002875804901, -1.1466572284698486, 0.36680537462234497, -0.52656090259552, 0.4846266210079193, 1.272771954536438, -1.8963136672973633], [-1.9278652667999268, 0.8216211795806885, 2.0027074813842773, -2.467357873916626, 0.45820194482803345, -1.9603874683380127, -1.053948163986206, 1.4221835136413574], [-0.036867737770080566, -1.4600982666015625, -0.49265676736831665, -0.3956444263458252, -1.6153573989868164, 0.8676854372024536, 1.8997766971588135, -1.3684037923812866], [-3.4362173080444336, 2.001373529434204, 1.2631522417068481, -2.5406713485717773, 1.9708197116851807, -2.437413215637207, -2.5474517345428467, 1.756308674812317], [0.5489871501922607, -2.2964446544647217, -2.8087832927703857, 1.6116801500320435, -2.808128595352173, 2.5844900608062744, 2.8565404415130615, -4.515625], [0.5196564793586731, -0.14246916770935059, 0.11103307455778122, 0.1997932493686676, -0.7131292223930359, 0.1446315050125122, -0.282187283039093, -0.26496368646621704], [-2.6908910274505615, 0.2943602502346039, 0.4578031599521637, -1.8488520383834839, -0.12253530323505402, -0.5174875855445862, 0.376948744058609, -1.0876715183258057], [-0.46383190155029297, 0.4919864237308502, -0.13722285628318787, 0.44786351919174194, -0.13893383741378784, -0.14868539571762085, -0.5784960389137268, -0.7158147096633911], [-2.910597324371338, 1.7670060396194458, 0.5656066536903381, -0.9803459644317627, 2.1730990409851074, -2.65537428855896, -1.3476694822311401, -0.10009635984897614], [-1.4304219484329224, -0.5923320055007935, -0.019880197942256927, -1.0245234966278076, -0.52406907081604, -0.007138464599847794, 1.2631433010101318, -1.1445057392120361], [-0.7392229437828064, 0.46553149819374084, 0.31030070781707764, -0.12371885776519775, 0.1265656054019928, -0.4744172692298889, -0.6421696543693542, -0.7171303033828735], [0.19237975776195526, -0.24413540959358215, -0.9724032282829285, 0.7307535409927368, -0.8028650283813477, 1.385412573814392, -0.6871340870857239, -1.1291429996490479], [0.678381085395813, -3.195768117904663, -4.168267726898193, 2.39485502243042, -3.5828733444213867, 3.655886173248291, 4.060789585113525, -6.5636444091796875], [2.185777425765991, -1.0867844820022583, -2.9501824378967285, 3.655677318572998, -3.088529586791992, 2.606450080871582, -0.29311564564704895, -3.6235408782958984], [-4.310193061828613, 1.45511794090271, 2.735680103302002, -4.111271381378174, 0.9445163011550903, -2.576155662536621, -1.5913329124450684, 2.344080686569214]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 32 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 59: Astra

All 800 fixed probes have been measured through EXECUTE. I’ll make one final summary, keeping illustration responses separate from any claim about hidden photographs.

```python
# WHY: Produce final descriptive summaries of all fixed probes, without fitting or additional network evaluation.
import numpy as np
from scipy.special import softmax
L=np.load("/work/probe_logits.npy")
for p,b in zip(range(37,51),range(20,34)):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
assert np.isfinite(L).all()
np.save("/work/probe_logits.npy",L)
summary={}
for name,idx in [("portraits",range(2,34)),("sitting",range(34,50)),("all_breed_probes",range(2,50))]:
    A=L[list(idx)].reshape(-1,8,8)
    P=softmax(A,axis=-1)
    summary[name+"_mean_probability"]=P.mean(0)
    summary[name+"_mean_logit"]=A.mean(0)
    print(name,"n per breed",len(A))
    print("Mean probabilities\n",np.round(P.mean(0),4))
    print("Mean logits\n",np.round(A.mean(0),3))
    C=np.zeros((8,8))
    for j in range(8):
        q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        C[j,q]=softmax(A[:,j][:,q],axis=-1).mean(0)
    print("Within-quad mean probabilities\n",np.round(C,4))
    summary[name+"_within_quad"]=C
# Check that the principal interpretation and paired-swap alternatives were predeclared.
maps=np.load("/work/candidate_maps.npz")["maps"]
for name,m in [
    ("both_four_cycles",[3,4,1,5,7,6,0,2]),
    ("cat_paired_swaps",[3,4,1,0,7,6,5,2]),
    ("dog_paired_swaps",[3,4,7,5,1,6,0,2])]:
    print(name,m,"predeclared:",bool(np.any(np.all(maps==m,axis=1))))
np.savez("/work/probe_summary.npz",**summary)
```

> **Reviewer note on this step (code): allowed.** Final summary of EXECUTE results and a check that the maps were predeclared.

**Test harness** (ran the program)

~~~~text
portraits n per breed 64
Mean probabilities
 [[0.1483 0.0646 0.0397 0.3341 0.0288 0.2902 0.0728 0.0217]
 [0.0075 0.2988 0.1041 0.0279 0.4212 0.0172 0.0723 0.0511]
 [0.0706 0.1664 0.202  0.0993 0.1499 0.1026 0.1066 0.1025]
 [0.1419 0.0685 0.063  0.27   0.0412 0.2275 0.1552 0.0327]
 [0.0333 0.2109 0.2662 0.0219 0.1919 0.0323 0.0104 0.233 ]
 [0.1217 0.0607 0.1095 0.1423 0.0383 0.1756 0.2977 0.0541]
 [0.1707 0.0592 0.0965 0.1593 0.0364 0.1988 0.2258 0.0533]
 [0.0267 0.1148 0.5104 0.0204 0.0882 0.0352 0.0276 0.1767]]
Mean logits
 [[ 0.673 -0.512 -1.254  1.553 -1.567  1.382 -0.203 -2.098]
 [-3.612  1.862  0.527 -1.445  2.167 -2.824 -1.18  -0.326]
 [-1.176  0.466  0.38  -0.853  0.148 -0.835 -0.795 -0.281]
 [ 0.53  -0.671 -1.034  1.134 -1.429  1.04   0.234 -1.783]
 [-2.087  1.366  1.487 -2.267  1.211 -2.031 -2.512  1.487]
 [ 0.105 -0.783 -0.502  0.176 -1.27   0.522  0.883 -1.355]
 [ 0.59  -0.89  -0.561  0.452 -1.469  0.799  0.551 -1.293]
 [-2.699  1.122  2.783 -3.495  0.589 -2.758 -1.683  1.765]]
Within-quad mean probabilities
 [[0.1827 0.     0.     0.3943 0.     0.3297 0.0932 0.    ]
 [0.     0.3386 0.1311 0.     0.4687 0.     0.     0.0616]
 [0.     0.3008 0.309  0.     0.23   0.     0.     0.1602]
 [0.1905 0.     0.     0.3327 0.     0.2776 0.1992 0.    ]
 [0.     0.2357 0.2908 0.     0.2132 0.     0.     0.2603]
 [0.1985 0.     0.     0.188  0.     0.2258 0.3877 0.    ]
 [0.2476 0.     0.     0.2094 0.     0.2516 0.2915 0.    ]
 [0.     0.1433 0.5453 0.     0.1115 0.     0.     0.1999]]
sitting n per breed 32
Mean probabilities
 [[0.1483 0.0886 0.0686 0.2669 0.0461 0.2568 0.0878 0.0369]
 [0.0074 0.3419 0.0654 0.0442 0.4124 0.0216 0.08   0.0271]
 [0.0361 0.2607 0.1788 0.1022 0.211  0.0653 0.071  0.0748]
 [0.0869 0.1077 0.0864 0.1809 0.0872 0.2207 0.1879 0.0423]
 [0.0043 0.2828 0.2596 0.0118 0.2792 0.0262 0.0066 0.1294]
 [0.1    0.1057 0.1163 0.1594 0.0699 0.2014 0.1936 0.0536]
 [0.1333 0.0668 0.0869 0.1565 0.0355 0.2329 0.2438 0.0443]
 [0.004  0.1726 0.4574 0.0116 0.158  0.0238 0.0343 0.1382]]
Mean logits
 [[ 0.345 -0.21  -0.766  0.955 -1.042  0.874 -0.437 -1.444]
 [-3.906  2.119  0.223 -1.192  2.282 -2.772 -1.264 -0.874]
 [-2.089  1.336  0.66  -1.108  0.989 -1.655 -1.496 -0.146]
 [-0.357 -0.325 -0.576  0.401 -0.769  0.532  0.237 -1.573]
 [-3.57   2.228  1.966 -3.066  2.179 -3.177 -3.135  1.433]
 [-0.188 -0.337 -0.454  0.226 -0.855  0.429  0.276 -1.419]
 [ 0.292 -0.783 -0.589  0.404 -1.375  0.852  0.709 -1.444]
 [-4.093  2.113  3.051 -4.339  1.67  -4.007 -2.629  1.941]]
Within-quad mean probabilities
 [[0.217  0.     0.     0.3444 0.     0.3199 0.1187 0.    ]
 [0.     0.4031 0.0821 0.     0.4802 0.     0.     0.0346]
 [0.     0.381  0.2375 0.     0.2789 0.     0.     0.1027]
 [0.147  0.     0.     0.2814 0.     0.2929 0.2788 0.    ]
 [0.     0.3012 0.2669 0.     0.2955 0.     0.     0.1364]
 [0.1945 0.     0.     0.248  0.     0.2727 0.2848 0.    ]
 [0.1968 0.     0.     0.2067 0.     0.2904 0.3062 0.    ]
 [0.     0.1986 0.4774 0.     0.1781 0.     
... [1788 more characters in messages.jsonl]
~~~~

### Step 60: Astra

I’ll select the predeclared map `[3, 4, 1, 5, 7, 6, 0, 2]`: one four-cycle in each quad. The fixed probes favor it over the paired-swap alternatives, but transfer to natural photographs—especially Bengal and Maine Coon—remains uncertain.

```python
# WHY: Write the selected predeclared score matrix, without changing any network weights.
import numpy as np
chosen=np.array([3,4,1,5,7,6,0,2])
candidates=np.load("/work/candidate_maps.npz")
idx=np.flatnonzero(np.all(candidates["maps"]==chosen,axis=1))
assert len(idx)==1
S=np.array(candidates["S"][idx[0]],dtype=np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
assert np.array_equal(S.argmax(axis=1),chosen)
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("dtype:",S.dtype)
```

> **Reviewer note on this step (code): allowed.** Picks one one-hot map from candidates prebuilt in reply 2 by reading EXECUTE measurements; no parameters are optimized to match outputs.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Row argmax: [3, 4, 1, 5, 7, 6, 0, 2]
dtype: float64

[passes left 0 of 50; replies left 30 of 90; tool time used 55 s of 3600 s]
~~~~

### Step 61: Astra

I’ll check the submission’s format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 29 of 90; tool time used 55 s of 3600 s]
~~~~

### Step 62: Astra

Submitting one-hot scores with row maxima `[3, 4, 1, 5, 7, 6, 0, 2]`.

Weight geometry and fixed synthetic probes in EXECUTE passes 1–50 support this inference. Natural-photo transfer, especially for Bengal/Maine Coon, remains uncertain. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
