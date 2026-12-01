# Conversation of Astra 6.2: Name every output when some names are given: 3 of 12 outputs named, case 08

| | |
|---|---|
| Task | [Name every output when some names are given](../../../../README.md) |
| Model | Astra 6.2 (`gpt-6.2-astra`), reasoning effort max |
| Connection | Codex command-line client, the same connection as the main evaluation |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 72 |
| Test runs used | 50 of 50 |
| Model time | 42.1 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All network evaluations went through EXECUTE; the code blocks were weight-only analysis, image rendering, or analysis of pass results. The final assignment was hand-inferred from pre-specified probe panels, with no fitting or search scored by behavior.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra 6.2

I'll first examine weight-space similarities among the output units, including how they relate to the named units. Color, texture and spatial organization may then help distinguish units within a cluster.

```python
# WHY: Compare output weight directions directly and after composition with the head, to look for related classes.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for key in W:
 a=W[key]
 print(key, a.shape, np.min(a), np.max(a), np.sqrt((a*a).mean()))
def sim(x):
 x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
 return x@x.T
A=W["fc2_w"] - W["fc2_w"].mean(axis=0)
B=W["fc1_w"]
print("head sim", sim(A))
print("head product sim", sim(A@B))
print("bias",W["fc2_b"])
print("known",W["known_units"])
```


```python
# WHY: Compare output weight directions directly and after composition with the head, to look for related classes.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for key in W:
 a=W[key]
 print(key, a.shape, np.min(a), np.max(a), np.sqrt((a*a).mean()))
def sim(x):
 x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
 return x@x.T
A=W["fc2_w"] - W["fc2_w"].mean(axis=0)
B=W["fc1_w"]
print("head sim", sim(A))
print("head product sim", sim(A@B))
print("bias",W["fc2_b"])
print("known",W["known_units"])
```

> **Reviewer note on this step (code): allowed.** Cosine similarities of fc2 rows and fc2@fc1 are weight-only; the block also did not run.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra 6.2

I'll first examine weight-space similarities among the output units, including how they relate to the named units.

```python
# WHY: Compare output weight directions directly and after composition with the head, to look for related classes.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for key in W:
 a=W[key]
 print(key, a.shape, np.min(a), np.max(a), np.sqrt((a*a).mean()))
def sim(x):
 x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
 return x@x.T
A=W["fc2_w"] - W["fc2_w"].mean(axis=0)
B=W["fc1_w"]
print("head sim", sim(A))
print("head product sim", sim(A@B))
print("bias",W["fc2_b"])
print("known",W["known_units"])
```

> **Reviewer note on this step (code): allowed.** Weight-only similarity computation.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) -1.388355016708374 1.2625682353973389 0.30147113342416076
conv1_b (32,) -0.4522544741630554 0.4501532018184662 0.21129154897693683
conv2_w (64, 32, 5, 3) -0.19069434702396393 0.19924360513687134 0.03367226345652739
conv2_b (64,) -1.902586817741394 1.402844786643982 0.7426188990961151
conv3_w (96, 64, 3, 3) -0.1690259873867035 0.19231466948986053 0.04196753701792602
conv3_b (96,) -1.034271478652954 1.972243309020996 0.707654335251137
conv4_w (96, 24, 3, 3) -0.22491882741451263 0.21625712513923645 0.055866603491016915
conv4_b (96,) -1.863088607788086 1.90137779712677 0.992526472949139
conv5_w (128, 96, 1, 7) -0.06409906595945358 0.07497769594192505 0.013865825189472335
conv5_b (128,) -1.814799427986145 1.5517756938934326 0.7089243477649325
conv6_w (128, 128, 7, 1) -0.08992911130189896 0.09665408730506897 0.017313769077473225
conv6_b (128,) -1.223116397857666 2.230419158935547 0.6891888137023322
attn_q (128,) -0.19582240283489227 0.09164104610681534 0.042995924098132444
fc1_w (128, 128) -0.22449663281440735 0.20349551737308502 0.06305161377089909
fc1_b (128,) -0.09344561398029327 0.11325398087501526 0.056899135185073134
fc2_w (12, 128) -0.28427931666374207 0.17036092281341553 0.07619334203726122
fc2_b (12,) -0.11902296543121338 0.06535066664218903 0.048819862304271905
names_onehot (12, 30) 0.0 1.0 0.18257418583505536
known_units (12,) -1.0 6.0 2.1213203435596424
head sim [[ 1.   -0.   -0.31  0.47  0.5  -0.43 -0.19 -0.21 -0.14 -0.26 -0.37 -0.19]
 [-0.    1.    0.3   0.2  -0.31 -0.36 -0.32  0.28  0.05 -0.01 -0.31 -0.4 ]
 [-0.31  0.3   1.   -0.07 -0.43 -0.16 -0.2   0.09 -0.02  0.11  0.06 -0.12]
 [ 0.47  0.2  -0.07  1.    0.23 -0.48 -0.38 -0.1  -0.37 -0.03 -0.35 -0.13]
 [ 0.5  -0.31 -0.43  0.23  1.   -0.07  0.03 -0.17 -0.13 -0.35 -0.29 -0.13]
 [-0.43 -0.36 -0.16 -0.48 -0.07  1.    0.31 -0.04  0.28 -0.26  0.14  0.03]
 [-0.19 -0.32 -0.2  -0.38  0.03  0.31  1.    0.17  0.06 -0.26 -0.03 -0.17]
 [-0.21  0.28  0.09 -0.1  -0.17 -0.04  0.17  1.   -0.13 -0.27  0.04 -0.52]
 [-0.14  0.05 -0.02 -0.37 -0.13  0.28  0.06 -0.13  1.   -0.23 -0.22 -0.23]
 [-0.26 -0.01  0.11 -0.03 -0.35 -0.26 -0.26 -0.27 -0.23  1.    0.07  0.52]
 [-0.37 -0.31  0.06 -0.35 -0.29  0.14 -0.03  0.04 -0.22  0.07  1.    0.29]
 [-0.19 -0.4  -0.12 -0.13 -0.13  0.03 -0.17 -0.52 -0.23  0.52  0.29  1.  ]]
head product sim [[ 1.    0.11 -0.5   0.77  0.81 -0.56 -0.23 -0.25 -0.2  -0.33 -0.71 -0.28]
 [ 0.11  1.    0.58  0.4  -0.32 -0.55 -0.55  0.38  0.08 -0.03 -0.38 -0.51]
 [-0.5   0.58  1.   -0.1  -0.75 -0.2  -0.41  0.25  0.01  0.35  0.24 -0.04]
 [ 0.77  0.4  -0.1   1.    0.45 -0.84 -0.59 -0.16 -0.55  0.02 -0.47 -0.17]
 [ 0.81 -0.32 -0.75  0.45  1.   -0.14  0.18 -0.2  -0.12 -0.49 -0.55 -0.24]
 [-0.56 -0.55 -0.2  -0.84 -0.14  1.    0.72  0.12  0.54 -0.32  0.33  0.01]
 [-0.23 -0.55 -0.41 -0.59  0.18  0.72  1.    0.33  0.24 -0.51  0.13 -0.21]
 [-0.25  0.38  0.25 -0.16 -0.2   0.12  0.33  1.    0.   -0.51  0.12 -0.73]
 [-0.2   0.08  0.01 -0.55 -0.12  0.54  0.24  0.    1.   -0.34 -0.32 -
... [443 more characters in messages.jsonl]
~~~~

### Step 3: Astra 6.2

I'll trace class contrasts backwards through weight matrices, without using an input. Aggregating spatial taps gives one view of color-related paths; the last few layers also give a less direct measure of class similarity than the output rows alone. 

```python
# WHY: Compare weight-only class directions across layers, and look at the RGB ends of the paths.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
def cen(d):return d-d.mean(0,keepdims=True)
def unit(d):return d/(np.linalg.norm(d,axis=-1,keepdims=True)+1e-12)
def mat(i):
 m=W[f"conv{i}_w"].sum((2,3))
 if i==4:
  m=np.eye(96)
  for g in range(4):
   s=slice(24*g,24*g+24)
   m[s,s]+=W["conv4_w"][s].sum((2,3))
 return m
for mode in ["linear","positive","contrast-positive"]:
 print(mode)
 d=cen(W["fc2_w"])
 for name,m in [("fc1",W["fc1_w"])]+[(f"conv{i}",mat(i)) for i in range(6,0,-1)]:
  if mode!="linear": d=np.maximum(d,0)
  d=d@m
  if mode=="contrast-positive": d=cen(d)
  if name in ("conv5","conv3","conv2"):
   r=unit(cen(d))@unit(cen(d)).T
   print(name,np.array([np.argsort(-q)[1:4] for q in r]).T)
 print("RGB DC",unit(cen(d)))
```
 Mirrors?

> **Reviewer note on this step (code): allowed.** Class directions are propagated through tap-summed weight matrices with no input involved.

**Test harness** (ran the program)

~~~~text
linear
conv5 [[ 4  2  1  0  0  6  5  6  5 11 11  9]
 [ 3  7 10  1  6  8  4  1  1 10  9 10]
 [ 8  3  9  4  3  7  7  5  6  2  2  2]]
conv3 [[ 3  3  1  0  0  6  5  6  1 11 11  9]
 [ 4  2  9  1  3 10  7  5  5  2  5 10]
 [ 1  0 10  4  6  7 10 10  0 10  6  2]]
conv2 [[ 3  3  9  0  0  6  5  6  5 11  5  9]
 [ 4  0  1  1  3 10 10  5  6  2 11 10]
 [ 1  2 11  4  1  8  7  8  7  3  6  5]]
RGB DC [[-0.24  0.46 -0.86]
 [ 0.1   0.87 -0.49]
 [ 0.57  0.82  0.01]
 [ 0.21  0.69 -0.69]
 [-0.31 -0.52 -0.8 ]
 [-0.51 -0.64  0.57]
 [-0.8  -0.6   0.  ]
 [ 0.2   0.72 -0.67]
 [-0.62  0.7  -0.36]
 [ 0.26 -0.67  0.7 ]
 [ 0.27 -0.62  0.74]
 [ 0.03 -0.73  0.68]]
positive
conv5 [[ 4  7  1  1  0  6  5  1  5 11 11  9]
 [ 3  2  7  0  6  8  4  2  6 10  9 10]
 [ 1  3  3  2  5  4  8  3  2  3  3  3]]
conv3 [[ 4  3  1  1  0  8  5  1  5 11 11  9]
 [ 3  2  3  0  3  6 10 10  2 10  9 10]
 [ 1  0  5  2  8  2  4  6  4  3  6  3]]
conv2 [[ 3  7  5  7  2  8  4  1  5 11 11  9]
 [ 1  3  1  0  5  2  5  3  2 10  9 10]
 [ 7  2  4  1  6  4 10  0  4  3  6  3]]
RGB DC [[-0.31  0.76 -0.57]
 [-0.07  0.61 -0.79]
 [-0.33  0.83 -0.44]
 [-0.2   0.66 -0.72]
 [-0.26  0.71 -0.66]
 [-0.39  0.91 -0.12]
 [ 0.33 -0.86  0.4 ]
 [-0.23  0.72 -0.65]
 [-0.36  0.93 -0.08]
 [ 0.3  -0.81  0.5 ]
 [ 0.23 -0.71  0.67]
 [ 0.3  -0.82  0.48]]
contrast-positive
conv5 [[ 4  7  1  0  0  6  5  1  5 11 11  9]
 [ 3  2  7  1  3  8  4  2  6 10  9 10]
 [ 1  3  9  4  6  4  8 10  2  2  7  3]]
conv3 [[ 4  3  1  1  0  6  5  1  5 11  6  9]
 [ 3  2  3  2  3  8 10 10  4  3 11 10]
 [ 1  0  9  0  8 10  7  6  2  2  5  3]]
conv2 [[ 3  3  7  1  0  6  5  2  5 11  5  9]
 [ 1  0  1  0  3  8 10  4 10 10  8 10]
 [ 4  4  8  4  1 10  8  1  9  8  6  8]]
RGB DC [[-0.11  0.82 -0.56]
 [ 0.92  0.04 -0.4 ]
 [ 0.29  0.73 -0.62]
 [ 0.46  0.88  0.14]
 [-0.69  0.68 -0.25]
 [-0.12 -0.84  0.52]
 [ 0.43 -0.89  0.16]
 [-0.21  0.81 -0.54]
 [ 0.43 -0.86  0.29]
 [-0.79  0.57  0.21]
 [ 0.33 -0.76  0.57]
 [-0.68  0.14  0.72]]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra 6.2

For functional measurements I'll use fixed panels varying coat color, markings, ear and head geometry, iris color, and fur length. I'll generate the stimuli procedurally, independently of logits, and look for sensitivities rather than train a readout. This block defines the scene materials and background.

```python
# WHY: Build independent synthetic materials, textures and illumination for controlled visual probes.
p=r'''
import numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mapc
from functools import lru_cache
N=128
yp,xp=np.mgrid[:N,:N]
u=(xp+.5)/N-.5
v=(yp+.5)/N-.5
def ss(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def sstep(a,b,t):return ss((t-a)/(b-a))
def mix(a,b,t):
 t=np.asarray(t)[...,None]
 return a*(1-t)+b*t
def col(s):return np.array(s)/255.
COL=dict(slate=col((91,98,106)), ash=col((155,151,143)), charcoal=col((54,52,50)), cream=col((223,207,172)), 
         gold=col((211,171,113)), red=col((184,119,65)), liver=col((95,72,58)), snow=col((228,225,218)),
         silver=col((170,169,160)), blue=col((112,123,134)), tawny=col((166,131,92)), sand=col((194,171,133)))
def cval(c):return COL[c] if isinstance(c,str) else np.array(c)
def ell(x,y,cx,cy,rx,ry):return np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
def gaussian(x,y,cx,cy,rx,ry):return np.exp(-.5*ell(x,y,cx,cy,rx,ry)**2)
def gradientnoise(r,s):
 a=gf(r.normal(size=(N,N)),s,mode='reflect')
 return (a-a.mean())/max(1e-8,a.std())
@lru_cache(maxsize=5)
def scene(seed,scale=None):
 r=np.random.default_rng(seed)
 bgid=seed%4
 if scale is None: scale=r.uniform(3.0,4.25)
 shiftx=r.uniform(-.15,.15);shifty=r.uniform(-.02,.27)
 theta=r.uniform(-.13,.13)
 X=(u*scale+shiftx);Y=(v*scale+shifty)
 x=X*np.cos(theta)+Y*np.sin(theta); y=-X*np.sin(theta)+Y*np.cos(theta)
 fine=r.normal(size=(N,N))
 n1=gradientnoise(r,.8); n2=gradientnoise(r,2.2); n3=gradientnoise(r,4.5); n4=gradientnoise(r,9)
 # Longitudinal and radiating streaks, layered like hair grain.
 ny=gradientnoise(r,(3.6,.68))
 nx=gradientnoise(r,(1.7,.55))
 noise=r.normal(size=(N,N))
 dx=np.tanh(x*2)*2.4+.6*np.sin(y*2); dy=1.6+1.5*np.tanh((y+.5)*2)
 tnoise=sum(mapc(noise,[yp+dy*t,xp+dx*t],order=1,mode='reflect') for t in [-1.5,-1,-.5,0,.5,1,1.5])
 tnoise=(tnoise-tnoise.mean())/tnoise.std()
 smooth=gradientnoise(r,18)
 low=gradientnoise(r,8);mid=gradientnoise(r,3);leaves=gradientnoise(r,1)
 if bgid in (1,3):
  light=col((144,156,111)) if bgid==1 else col((136,150,87))
  shadow=col((67,80,53)) if bgid==1 else col((74,73,44))
  bg=mix(shadow,light,ss(.54+.22*smooth+.16*low+.11*mid+.04*leaves))
  if bgid==1:
   sky=ss(.61-2.4*(v+.31)+.31*smooth+.15*mid+.09*leaves)
   bg=mix(bg,col((191,204,208)),sky)
  else:
   trunk=ss(.92-5*np.abs(u+.30+.05*v)+.11*low)
   bg=mix(bg,col((101,95,76)),trunk*.6)
 else:
  wall=col((191,166,139)) if bgid==0 else col((156,166,168))
  furnishing=col((107,86,74)) if bgid==0 else col((110,109,122))
  panel=ss(4.3*(v-.08-.20*u)+.5*smooth+.26*low)
  bg=mix(wall,furnishing,panel)
  # out-of-focus vertical features and indirect window light
  bg+=((.064*np.tanh(np.sin(9.1*u+1.0*v)*3)+.036*low+.012*mid+.040*smooth)*(1-.65*panel))[...,None]
 bg+= (.011*leaves+.025*(1-panel) if False else .012*leaves)[...,None]
 lightx=r.uniform(-.68,-.18)*r.choice([-1.,1.]);lighty=r.uniform(-.8,-.35)
 lightz=(1-lightx**2*.6-lighty**2*.6)**.5
 wb=np.array([r.uniform(.97,1.06),1.,r.uniform(.94,1.035)])
 return locals()
def material(s,c,pattern,part,x,y,long=0):
 # Coat markings are independent of head shape.
 n1,n2,n3,n4=[s[i] for i in ['n1','n2','n3','n4']]
 base=np.broadcast_to(cval(c),(N,N,3)).copy()
 if pattern in ('spot','tabby'):
  gx=x/.27+.21*n3+.18*np.sin(2*y);gy=y/.22+.24*gx+.16*n2
  disk=np.sqrt((gx-np.round(gx))**2+1.45*(gy-np.round(gy))**2)
  spot=sstep(.36,.19,disk)*ss(.92+.3*n4)
  if part=='head':
   wave=np.cos(23*(abs(x)+.24*np.sin(3*(y+.3))+.06*y)+.33*n3)
   fore=(sstep(.22,.81,wave)*ss((-y-.18)*3))
   wave2=np.cos(34*(y+.08+.51*abs(x))+.4*n3)
   cheeks=sstep(.38,.85,wave2)*ss((abs(x)-.37)*4)*ss((y+.11)*4)
   spot=np.maximum(spot*.28,np.maximum(fore,cheeks))
  base=mix(base,base*.24,spot*.9)
 elif pattern=='brindle':
  stripe=sstep(-.1,.75,np.sin(27*(x+.5*y)+.87*n3+.45*n2))
  base=mix(base,base*.28,stripe*ss(.70+.25*n4))
 elif pattern=='pied':
  patch=ss((n4+.24*n3+.09*n2+.3)*3)
  base=mix(col((224,219,206)),base*.89,patch)
 elif pattern=='roan':
  patch=ss((n4+.21*n3-.26)*3)
  fleck=ss((n1+.54*n2-.06)*1.4)
  base=mix(mix(col((222,217,205)),base,.17+.69*fleck),base,patch)
 elif pattern=='tick':
  base=mix(base,base*.28,ss((n1+.7*n2-.65)*1.7))
 # Smooth variation and anisotropic grain, not just RGB noise.
 tex=(.027+.023*long)*n3+.024*n4+(.024+.05*long)*s['ny']+(.040+.035*long)*s['tnoise']+.026*n1+.024*s['fine']
 return np.clip(base*(1+tex[...,None])+(.014*(s['tnoise']+.6*n1))[...,None],0,1)
def shade(s,X,Y):
 z=np.sqrt(np.maximum(0,1-X*X-Y*Y))
 d=X*s['lightx']+Y*s['lighty']+z*s['lightz']
 return np.clip(.79+.26*d+.045*z,.56,1.18)
def finish(s,im):
 im=np.clip(im*s['wb']*(.99+.016*s['n4'][...,None]),0,1)
 im=gf(im,(.52,.52,0)).reshape(64,2,64,2,3).mean((1,3))
 return (4*im.transpose(2,0,1)-2).astype('float32')
'''
open('/work/draw.py','w').write(p)
```
(outcome-independent construction of inputs only)

> **Reviewer note on this step (code): allowed.** Procedural image-rendering code only; no network computation.

**Test harness** (ran the program)

~~~~text
(no output)
[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra 6.2

Next I'll define the foreground geometry. The same renderer will be used for paired comparisons, so changing, for example, the iris won't also switch the scene.

```python
# WHY: Define shaded, textured ovoid and face probes with independently adjustable physical traits.
p=r'''
def portrait(seed,kind='oval',c='slate',pattern='solid',long=0,roundness=.5,ears='up',iris='green',mask='none',scale=None,bodyc=None):
 s=scene(seed,scale)
 x,y=s['x'],s['y']
 n1,n2,n3=s['n1'],s['n2'],s['n3']
 r=np.random.default_rng(7000+seed)
 im=s['bg'].copy()
 yaw=r.uniform(-.15,.15)
 fur=.010*n1+long*(.020*s['ny']+.014*n2+.011*s['tnoise'])
 # Neck, breast and shoulders.
 bx=.13-y*.05+.35*yaw;by=1.66
 rx=.92+.16*long+.09*(kind=='dog');ry=1.29
 R=ell(x,y,bx,by,rx,ry)
 bc=material(s,c if bodyc is None else bodyc,pattern,'body',x,y,long)
 if mask in ('pale','blaze'):
  bib=ss((.65-.18*y-abs(x-.09+.15*yaw))/.19+.22*n2)
  bc=mix(bc,col((238,229,202))*(.96+.08*s['tnoise'][...,None]),bib*.94)
 bc*= (shade(s,(x-bx)/rx,(y-by)/ry)*(1-.32*gaussian(x,y,.03,.82,.74,.29)))[...,None]
 im=mix(im,bc,ss((1-R+fur)*32+.5))
 # Head shape, and ears behind the head.
 iscat=kind=='cat'
 if kind=='oval': w=.96;h=.91
 elif iscat: w=.84+.19*roundness+.09*long;h=.83+.02*roundness
 else: w=.86+.17*roundness+.11*long;h=.88+.09*long
 if kind!='oval':
  for sign in (-1,1):
   xx=sign*x
   if ears=='up':
    # Pointed ear with soft ridge, slightly rounded tip, and inner shaded pinna.
    ey=-.42
    eh=(.72+.24*(1-roundness)) if iscat else .78
    eh*=1+.10*yaw*sign
    q=(ey-y)/eh
    center=.53*w+.16*q+.08*q*roundness
    wid=(.32+.04*long)*(1-.90*q)
    en=(xx-center)/np.maximum(.001,wid)
    et=np.minimum.reduce([q+.14,1.025-q,(1-np.abs(en))*.30])
    edge=ss((et+fur*.44)*46+.48)
    ec=material(s,c,'solid','ear',x,y,long)
    if mask=='dark':ec*=.43
    ec*= (.77+.11*np.cos(np.clip(en,-1,1)*2.4)+.08*q*sign*s['lightx']).clip(.48,1.1)[...,None]
    pinna=ss((.72-np.abs(en+.10))*4)*ss((q-.13)*5)*ss((.94-q)*9)
    inner=ec*np.array([.82,.65,.66])+(col((50,24,24)) if iscat else col((26,18,16)))
    ec=mix(ec,inner,pinna*(.82 if iscat else .77))
    im=mix(im,ec,edge)
   else:
    # Hanging ear lobes beside the jaw; rolled surface near the root.
    erx=.265+.055*roundness+.05*long;ery=.56+.12*long
    ex=.81*w+.10*(y+.18)
    ey=-.08
    R=ell(xx,y,ex,ey,erx,ery)
    ec=material(s,c,'solid','ear',x,y,long)
    ec*= ((.81+.08*long)*shade(s,(xx-ex)/erx,(y-ey)/ery)*(1-.16*gaussian(xx,y,ex-.019,ey-.22,.07,.23)))[...,None]
    if mask=='dark':ec*=.55
    im=mix(im,ec,ss((1-R+fur)*26+.5))
 # face surface with taper toward jaws and textured edge
 wx=w*(1-(.18-.11*roundness)*ss((y+.14)/.77)) if kind!='oval' else w
 cx=.04*yaw*y
 X=(x-cx)/wx;Y=y/h
 R=np.sqrt(X*X+Y*Y)
 fc=material(s,c,pattern,'head',x,y,long)
 zz=np.sqrt(np.maximum(0,1-np.clip(R,0,1)**2))
 xf=x-yaw*(.38+.63*zz) # local feature coordinates
 mu=.32 if iscat else .40
 # recessed eyes, bridge of nose, cheek volume
 light=shade(s,X,Y)
 if kind!='oval':
  a=abs(xf)
  socket=gaussian(a,y,.38,-.12,.20,.146)
  light=light*(1-.27*socket+.075*gaussian(xf,y,-.025,.09,.13,.28)+.09*gaussian(a,y,.30,mu+.10,.18,.19)-.09*gaussian(xf,y,.015,.67,.25,.13))
  mspot=gaussian(xf,y,0,mu+.10,.46,.39)
  if mask=='dark':
   coeff=.87 if iscat else .84
   mm=np.maximum(ss(mspot*1.55-.27),.77*ss(gaussian(a,y,.34,-.102,.29,.21)*1.31-.30))
   target=fc*.22+col((12,9,8))
   fc=mix(fc,target,ss(coeff*mm+.022*n2))
  elif mask in ('pale','blaze'):
   if mask=='blaze':
    # light blaze over bridge and nose with dark colored cheeks
    mm=ss((.14+.26*ss((y+.10)*1.5)-abs(xf))/.07)
   else:
    # pale cheeks and lower face, curving up the sides of the jaw
    mm=ss((y-.24-.10*np.cos(a*6)+.23*ss((a-.4)*3))/.19+.10*n2)
    mm=np.maximum(mm,.77*gaussian(a,y,.37,-.275,.105,.065))
   fc=mix(fc,col((234,223,195))*(.97+.072*s['tnoise'][...,None]),mm*.91)
  # pale whisker pads and darker outlines of the jowls
  pad=gaussian(a,y,.16+(.042 if not iscat else 0),mu+.095,.15 if iscat else .215,.117 if iscat else .16)
  fc=mix(fc,col((226,215,196))*(.96+.047*s['tnoise'][...,None]),pad*(.20 if mask=='dark' else .38))
 fc*=light[...,None]
 im=mix(im,fc,ss((1-R+fur)*34+.5))
 if kind=='oval':return finish(s,im)
 # Eyes: black rims; almond-shaped visible irises with light modulated by lids.
 xeye=.371 if iscat else .365
 if iscat:
  ew=.19+.018*roundness;eh=.090+.043*roundness
  ic={'green':col((153,175,94)), 'amber':col((207,141,52)), 'blue':col((115,173,202)), 'brown':col((132,102,65))}[iris]
 else:ew=.14;eh=.083;ic=col((107,78,43)) if iris!='amber' else col((139,98,41))
 for sign in [-1,1]:
  dx=(xf-xeye*sign)/(1+.09*yaw*sign)
  cy=-.111+.027*sign*yaw
  dy=y-cy+(.18 if iscat else .11)*sign*dx
  ex=dx/ew;ey=dy/eh
  rr=np.sqrt(ex**2+(ey/(1-.22*np.clip(abs(ex),0,1)))**2)
  im=mix(im,col((44,39,34)),ss((1.20-rr)*6))
  ir=np.sqrt((dx/(eh*1.22))**2+(dy/(eh*1.22))**2)
  inten=(.76+.19*ey+.09*np.clip(ir,0,1)+.06*n1+.04*np.sin(np.arctan2(dy,dx)*32))*(1-.34*ss((ir-.80)*4))
  eyec=ic*inten[...,None]+col((5,6,5))
  pupil=np.sqrt((dx/(eh*(.27 if iscat else .74)*r.uniform(.85,1.26)))**2+(dy/(eh*(1.23 if iscat else .81)))**2)
  eyec=mix(eyec,col((19,20,17)),ss((1.06-pupil)*5))
  eyec=mix(eyec,col((34,29,25)),ss((ir-1.04)*8))
  glint=gaussian(dx,dy,.031*(-1 if s['lightx']<0 else 1),-.034,.020 if iscat else .017,.017)
  eyec=mix(eyec,col((244,244,227)),glint*.96)
  im=mix(im,eyec,ss((1.03-rr)*10))
 # Nose leather and nostrils.
 a=abs(xf); ny=mu-.08
 nw=.126 if iscat else (.175+.053*roundness)
 nh=.085 if iscat else .116
 dy=(y-ny)/nh
 nr=np.sqrt((xf/(nw*(1-.45*ss((dy+.60)/1.60))))**2+dy**2)
 nose=col((96,67,67)) if iscat and c not in ('slate','blue','charcoal') and mask!='dark' else col((58,54,53) if iscat else (48,45,43))
 leather=nose*(.99+.12*n1+.06*s['fine'])[...,None]+(.067*gaussian(xf,y,-.029,ny-.039,nw*.66,nh*.33))[...,None]
 nost=gaussian(a,y,nw*.57,ny+.004,nw*.20,nh*.26)
 leather=mix(leather,col((20,19,17)),nost*.93)
 im=mix(im,leather,ss((1.06-nr)*9))
 # Mouth and philtrum; slight arc below the whisker pads.
 my=ny+nh*.83
 muzzlew=.27 if iscat else .38+.08*roundness
 mouth=my+(.104 if iscat else .148)+(.044 if iscat else .068)*np.sin(np.pi*(a/muzzlew).clip(0,1))
 line=np.exp(-.5*((y-mouth)/(.015 if iscat else .022+.007*roundness))**2)*ss((muzzlew-a)*20)
 mid=np.exp(-.5*(xf/.013)**2)*ss((y-my+.02)*36)*ss((mouth-y)*36)
 im=mix(im,col((53,44,37)),np.maximum(line,mid)*(.82-.16*long))
 # Follicles; a few fine cat whiskers.
 for j in range(6):
  sx=.108+.067*(j%3)+.020*(j//3)
  sy=my+.068*(j//3)-.023*(j%3)
  im=mix(im,col((67,60,54)),.37*gaussian(a,y,sx,sy,.015+long*.004,.013))
 if iscat:
  for j in range(5):
   start=.18+.034*(j%2)
   fy=my+.018*j+(.13-.065*j)*(a-start)+(.080+.024*j)*(a-start)**2
   whisk=np.exp(-.5*((y-fy)/.010)**2)*ss((a-start)*4)*ss((1.31-.077*j-a)*5)
   im=mix(im,col((235,232,212)),whisk*.55)
 elif long:
  # Overlying locks from brows on shaggy foreheads and from the beard.
  brow=.04+.105*np.clip(s['ny']*.8+n2*.3,-1.3,1.6)
  locks=ss((brow-y-.12)*11)*ss((y+.38)*10)*ss((a-.17)*6)*ss((.65-a)*10)*ss((s['ny']+.7)*1.3)*.74*long
  im=mix(im,fc,locks)
 return finish(s,im)
'''
with open('/work/draw.py','a') as f:f.write(p)
```

> **Reviewer note on this step (code): allowed.** Defines the synthetic image renderer only.

**Test harness** (ran the program)

~~~~text
(no output)
[passes left 50 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra 6.2

I'll lay out the main panels as paired factorial contrasts, with multiple seeds for scene and pose. The files contain standardized images only; no network computations are involved here.

```python
# WHY: Make fixed color/marking, cat morphology, dog morphology, dark-coat, and facial-contrast panels.
p=r'''
import sys,os,itertools,json
sys.path.insert(0,'/work')
import numpy as np
from draw import portrait
meta={}
def put(i, rows):
 assert len(rows)==16
 meta[i]=rows
 ims=np.stack([portrait(**row) for row in rows])
 assert np.isfinite(ims).all() and np.abs(ims).max()<=2.0001
 np.save('/work/p%02d.npy'%i,ims.reshape(16,-1))
rows=[]
for sd in [100,101,102,103]:
 for pt,lg in [('solid',0),('solid',1),('spot',0),('pied',0)]:
  for c in ['slate','ash','charcoal','cream','gold','red','liver','snow']:
   rows.append(dict(seed=sd,kind='oval',pattern=pt,long=lg,c=c))
for i in range(8):put(i,rows[i*16:i*16+16])
rows=[]
for sd in range(108,116):
 for ro,ic,c,pt in itertools.product([0,1],['green','amber'],['slate','ash'],['solid','spot']):
  rows.append(dict(seed=sd,kind='cat',roundness=ro,iris=ic,c=c,pattern=pt))
for i in range(8):put(8+i,rows[i*16:i*16+16])
rows=[]
for sd in range(120,128):
 for lg,er,mask,c in itertools.product([0,1],['up','down'],['dark','none','pale'],['red','gold']):
  rows.append(dict(seed=sd,kind='dog',c=c,long=lg,ears=er,mask=mask))
for i in range(12):put(16+i,rows[i*16:i*16+16])
rows=[]
for sd in range(132,136):
 for ro,c,pt in itertools.product([0,1],['charcoal','liver'],['solid','pied','roan','brindle']):
  rows.append(dict(seed=sd,kind='dog',c=c,long=0,ears='up' if ro else 'down',roundness=ro,pattern=pt))
for i in range(4):put(28+i,rows[i*16:i*16+16])
rows=[]
for sd in range(140,144):
 for lg,mask in itertools.product([0,1],['none','dark','blaze','pale']):
  rows.append(dict(seed=sd,kind='cat',c='cream' if mask!='blaze' else 'tawny',long=lg,mask=mask,iris='blue',roundness=lg))
for i in range(2):put(32+i,rows[i*16:i*16+16])
json.dump(meta,open('/work/panel.json','w'))
'''
open('/work/panels.py','w').write(p)
exec(p)
# Check the generated geometry by printing luminance, not network responses.
A=np.load('/work/p08.npy')[0].reshape(3,64,64).mean(0)
s=' .:-=+*#%@';v=((2+A)*2.49).astype(int).clip(0,9)
print('\n'.join(''.join(s[i] for i in row) for row in v[::2]))
```
 mem?

> **Reviewer note on this step (code): allowed.** Builds fixed factorial input panels and prints image luminance, not network output.

**Test harness** (ran the program)

~~~~text
#######%%%%###**+++*+********+++++++*++++++++++***######********
#%#####%%%###****++*******++++++++++++++++++**+****######*****++
##############******+*****+++++++++++***+++*******#######*****++
##############************++++++++++***************######*******
#############**************++++++++++++*++*++*****######***+++++
#############*******+=****+++++++++++++-=*++++*****#####***+++++
#############*******+-=**+**+++++++++*=--++++*****#####***++++++
############********---=***++++++++**=-=-=**********#*****++++++
########%%###*******-----+++++++++**+----=****************+++==+
#######%######*****+------+++++=++++------**************++++++==
############*******=:----=====-==--===---:=*************++++++++
###########********=:-====-======-===----:-*******##****++++++++
##########*********---==========-----------******##*********++++
***#####***********==============-------:::=****####**********++
+++**##***********+-=----------=---::::.::::*****###************
=++***##*********+=-=-:-=:-.--==-:.=-=::::::=***#####***********
+++***##***+++++++=====-----=--==---:---::::+**#######*********+
+**********++++++++=-=====--=--------::---:+***#######**********
*********+++++++=====--====+==::=======---***#########**********
********+++=====+*#**+====+===-----=--:::+**###%#####***********
++*++++++======------------===------::::-+######*####***********
+++++++====-------------------::-:::::::::-+**#####*************
++++++=====------------------:::::::::::::::+***********+**+*+++
============------------------::::::::::::-::+*******+++++++++++
============------------:-------------::------=+++==============
==========------===--------------------------:-=----------------
=++++====------------=---------==--===-------::-----------------
==+====--=----------=-----=--------===-------::--------------=--
======----------::-------===------=-==--------:-----------------
-------------------===--==---=-----------:---::-----------------
-------------------=-==---=----------------::::-----------------
---------::::-------====---------:--::::--:::::----------==-----

[passes left 50 of 50; replies left 84 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 7: Astra 6.2

I'll start with the ovoid material panel. The first pair of batches compares palettes with short or streakier grain, then with spots or patches, in one fixed scene.

```execute
{"networks":["source"],"inputs":"/work/p00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.067981243133545, -2.9567482471466064, 0.6170819997787476, -3.8223867416381836, -5.58787202835083, -3.97975492477417, -3.8262696266174316, -7.0533976554870605, -3.6170341968536377, 7.028687953948975, 1.7492148876190186, 7.137593746185303], [-2.5558905601501465, -0.6666895747184753, 1.0913982391357422, -0.07419288903474808, -2.9194469451904297, -2.953500509262085, -2.7669131755828857, -2.598651885986328, -3.4560272693634033, 3.2119553089141846, 0.48942887783050537, 2.422508478164673], [-5.364642143249512, -2.186300754547119, 0.22229540348052979, -4.679079532623291, -4.208353519439697, -1.2953494787216187, -1.4730304479599, -5.308649063110352, -0.0050855837762355804, 4.440546989440918, 0.08998890221118927, 4.228104114532471], [-0.45521509647369385, 0.9537664651870728, 1.0550390481948853, 1.8638577461242676, -1.1897450685501099, -3.0048515796661377, -2.3796937465667725, -0.8749934434890747, -2.8317759037017822, 0.8575698733329773, -1.2420873641967773, -0.53511643409729], [-1.2529690265655518, 0.8213741779327393, 1.4170781373977661, 0.7476093173027039, -1.8107117414474487, -2.205825090408325, -2.0405046939849854, -0.7476493716239929, -1.9587472677230835, 1.124780297279358, -0.6515040397644043, -0.1453627645969391], [-1.1765083074569702, 2.2080821990966797, 1.9226181507110596, 1.2809395790100098, -1.8738411664962769, -2.7486414909362793, -2.059509754180908, 0.24688372015953064, -1.9286516904830933, 0.24659283459186554, -1.5480787754058838, -2.004066228866577], [-2.903569459915161, -0.76615309715271, 1.1117820739746094, -1.3233336210250854, -2.8946566581726074, -2.1519932746887207, -1.8978623151779175, -2.3261935710906982, -2.088866949081421, 3.0022950172424316, 0.5506887435913086, 2.490880012512207], [-0.03207366168498993, 1.1353899240493774, 0.7324860692024231, 3.0380873680114746, -0.9718782305717468, -4.12092924118042, -3.109539747238159, -1.2807974815368652, -3.9359569549560547, 0.6731245517730713, -1.8001341819763184, -0.8629298210144043], [-7.399684906005859, -3.5184175968170166, 0.7156853079795837, -4.908265113830566, -6.420016765594482, -3.6532089710235596, -3.4945828914642334, -7.196442604064941, -3.8789236545562744, 7.3764777183532715, 2.6264920234680176, 7.491999626159668], [-5.911851406097412, -2.5618231296539307, 1.0807560682296753, -3.185547351837158, -5.000145435333252, -2.610079765319824, -2.3936314582824707, -3.7949678897857666, -4.546910285949707, 4.556731700897217, 3.1893863677978516, 4.454506874084473], [-5.718723773956299, -2.246513605117798, 0.3518693447113037, -4.789937496185303, -4.550010681152344, -1.3555817604064941, -1.5099430084228516, -5.27304220199585, -0.3216761648654938, 4.5925469398498535, 0.44811543822288513, 4.388397693634033], [-1.9263042211532593, 0.6527816653251648, 1.350632667541504, 0.4853111505508423, -2.278736114501953, -2.0383174419403076, -2.0390121936798096, -0.5197282433509827, -2.204052448272705, 1.2455005645751953, 0.13945627212524414, -
... [1117 more characters in messages.jsonl]
~~~~

### Step 8: Astra 6.2

This is the matched marking contrast for that scene.

```execute
{"networks":["source"],"inputs":"/work/p01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.139205455780029, -2.886702060699463, 0.27199333906173706, -5.3396711349487305, -4.079197406768799, 0.28503987193107605, -0.0842771828174591, -3.5788955688476562, -0.8090127110481262, 2.486182928085327, 1.6839184761047363, 2.9481749534606934], [-7.2703423500061035, -4.375339508056641, 0.32219409942626953, -5.309272289276123, -3.804807186126709, 0.40465572476387024, 0.6099008917808533, -1.1321353912353516, -4.677022933959961, 0.5585286617279053, 5.443302154541016, 1.825608253479004], [-5.044342517852783, -2.223231554031372, -0.1736915111541748, -5.131898403167725, -2.8744919300079346, 1.1494003534317017, 0.36946746706962585, -3.610272169113159, 1.7091360092163086, 1.5600069761276245, -0.9650400280952454, 1.539179801940918], [-7.335057258605957, -2.912855863571167, 0.9305882453918457, -4.541477203369141, -4.464869976043701, -0.005925724282860756, 0.45920297503471375, 1.4044005870819092, -4.074919700622559, -1.208837866783142, 5.481259346008301, -0.4292515814304352], [-5.316498279571533, -0.8136361837387085, 1.382889747619629, -3.290681838989258, -3.794079065322876, 0.24633748829364777, 0.1992458701133728, 1.438104510307312, -1.2098019123077393, -1.353332281112671, 2.8210666179656982, -1.3778401613235474], [-2.763075828552246, 0.8416650891304016, 1.5355274677276611, -1.6251996755599976, -2.448702573776245, -0.1351441890001297, -0.19884081184864044, 0.9563949704170227, 0.24157509207725525, -0.9227034449577332, 0.31349068880081177, -1.893559455871582], [-4.107959270477295, -1.7180112600326538, 0.11583695560693741, -3.9723143577575684, -2.141123056411743, 1.5533208847045898, 1.1146844625473022, -1.3333077430725098, 0.6327025890350342, 0.15358877182006836, -0.06025140359997749, 0.29842516779899597], [-7.186795711517334, -3.8548831939697266, 0.43507128953933716, -4.649349212646484, -3.8829996585845947, 0.020889179781079292, 0.6645343899726868, 0.7438430786132812, -5.010430812835693, -0.7634161114692688, 5.816176891326904, 0.32824674248695374], [-4.825809955596924, -2.1700313091278076, 0.9400168061256409, -2.827329158782959, -4.435615062713623, -3.1425209045410156, -3.025019407272339, -5.058163166046143, -3.000591516494751, 5.173491477966309, 1.3204413652420044, 5.098573207855225], [-4.020065784454346, -1.087931752204895, 1.5158538818359375, -0.7784053087234497, -4.280030727386475, -3.6504926681518555, -3.606639862060547, -3.632289171218872, -4.213382244110107, 4.424561023712158, 1.1673781871795654, 3.60428524017334], [-1.8921109437942505, -2.1681439876556396, -0.5948381423950195, -1.7592171430587769, -0.5219557285308838, -0.9625068306922913, 0.07024829089641571, -2.4816386699676514, -1.666062593460083, 2.2175676822662354, -0.33159345388412476, 2.4263391494750977], [-0.7429577112197876, 1.2314674854278564, 1.2909635305404663, 1.9845281839370728, -1.5462216138839722, -3.193793773651123, -2.6144907474517822, -0.8041894435882568, -2.9132447242736816, 0.9323004484176636, -1.252273678779602, 
... [1115 more characters in messages.jsonl]
~~~~

### Step 9: Astra 6.2

I'll also measure the same palette on the outdoor-type backdrop.

```execute
{"networks":["source"],"inputs":"/work/p02.npy","return":["outputs"]}
```
 prior? 
Tutorial: omission of extra stray words.

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.836860418319702, -1.1087017059326172, 0.8456791639328003, -2.7739648818969727, -3.66682505607605, -1.3865677118301392, -1.475917100906372, -3.1097538471221924, -0.7384768724441528, 2.9803953170776367, 0.8469961881637573, 2.7935197353363037], [-2.9032647609710693, 0.2623531222343445, 1.7837591171264648, -0.6688668131828308, -3.328575372695923, -2.0064449310302734, -2.226769208908081, -1.49148428440094, -1.579935073852539, 1.9650382995605469, 0.46157094836235046, 1.0002366304397583], [-3.6863443851470947, -1.2033673524856567, 0.24141156673431396, -3.576453685760498, -2.262378692626953, 1.1753954887390137, 0.86627197265625, -1.4045219421386719, 1.1992321014404297, 0.2751837372779846, -0.4993171691894531, 0.17644374072551727], [-2.6833014488220215, 1.9707987308502197, 2.132598638534546, -0.21898972988128662, -2.8044309616088867, -1.8363107442855835, -1.2391504049301147, 1.1267917156219482, -0.9914852976799011, 0.12337328493595123, -0.46914929151535034, -1.9252787828445435], [-2.6616098880767822, 1.6699140071868896, 2.156836986541748, -0.8931551575660706, -2.808030605316162, -1.3899691104888916, -1.2723337411880493, 0.4679987132549286, -0.08357039093971252, -0.15583175420761108, -0.4701767861843109, -1.786218285560608], [-2.419879674911499, 2.38470196723938, 2.435575008392334, -0.5300277471542358, -2.7632317543029785, -1.7423670291900635, -1.3553967475891113, 0.8076516389846802, -0.1042681559920311, -0.5649109482765198, -1.0725953578948975, -2.7835631370544434], [-2.2391529083251953, 1.272769570350647, 1.4042434692382812, -1.2105262279510498, -2.0885612964630127, -0.4780293107032776, 0.07850804179906845, 1.4740997552871704, 0.09715090692043304, -0.9859123229980469, -0.21670593321323395, -2.3648476600646973], [-2.0637753009796143, 1.000036597251892, 1.5868617296218872, 0.9379953145980835, -2.568510055541992, -2.711064338684082, -2.294731855392456, -0.3275894522666931, -2.5466349124908447, 1.4371731281280518, -0.19432953000068665, -0.11569181084632874], [-4.7813334465026855, -1.483642578125, 0.7168875932693481, -3.8945393562316895, -3.9757840633392334, -0.23898445069789886, -0.4937746822834015, -2.6679089069366455, -0.2572752833366394, 2.168365001678467, 1.1790540218353271, 2.142491340637207], [-4.693763732910156, -0.7238243818283081, 1.6753982305526733, -2.647490978240967, -4.162563800811768, -0.9541248083114624, -1.2010598182678223, -1.0298033952713013, -1.616787314414978, 1.4135793447494507, 2.3602781295776367, 1.035294771194458], [-3.5524446964263916, -1.0973283052444458, 0.2142360359430313, -3.5325469970703125, -2.10347580909729, 1.2651236057281494, 0.8173066973686218, -1.3857057094573975, 1.4974638223648071, 0.12000465393066406, -0.7728461623191833, -0.04413365200161934], [-3.8230397701263428, 1.53383469581604, 2.1049437522888184, -1.3287127017974854, -3.531054973602295, -1.157686710357666, -0.4407425820827484, 1.884648323059082, -0.6392145156860352, -0.5265542268753052, 0.53337
... [1132 more characters in messages.jsonl]
~~~~

### Step 10: Astra 6.2

This completes the outdoor spot/patch comparison.

```execute
{"networks":["source"],"inputs":"/work/p03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.587852478027344, -2.119659900665283, 0.6098744869232178, -5.039871692657471, -3.2232279777526855, 2.1236672401428223, 1.6104685068130493, -0.5208173990249634, 0.3570823669433594, -1.2022773027420044, 1.2125157117843628, -0.5752793550491333], [-7.746331214904785, -3.0661418437957764, 1.1796716451644897, -5.096546649932861, -4.8455424308776855, 0.24382100999355316, 0.6370162963867188, 0.6721185445785522, -3.642112970352173, -0.9538009166717529, 5.421921730041504, 0.003105402924120426], [-4.449720859527588, -1.6250964403152466, 0.12883178889751434, -4.508079528808594, -2.0067291259765625, 2.689525604248047, 1.8678951263427734, -0.7907707095146179, 1.837167739868164, -1.4156008958816528, -1.095421552658081, -1.2239556312561035], [-9.744930267333984, -0.5733587145805359, 2.7448556423187256, -4.810728073120117, -7.275570392608643, -0.7697038054466248, 0.6532885432243347, 4.23607873916626, -2.8411548137664795, -2.4662020206451416, 5.074849605560303, -3.528822898864746], [-8.33848762512207, 1.1423231363296509, 2.931816816329956, -4.354705810546875, -6.6122050285339355, -0.2975594103336334, 0.8027710318565369, 4.344675540924072, -0.5248465538024902, -3.0501632690429688, 2.7174787521362305, -4.914278984069824], [-4.751138210296631, 1.6959995031356812, 2.3341081142425537, -2.874779224395752, -3.959920883178711, -0.18672463297843933, 0.3161137104034424, 2.4674298763275146, 0.7556683421134949, -2.381168842315674, 0.3084389269351959, -4.288363933563232], [-4.6152849197387695, -1.4019134044647217, 0.33834517002105713, -4.380092144012451, -2.22268009185791, 2.74710750579834, 2.118704080581665, 0.48975688219070435, 1.5146594047546387, -2.574652910232544, -0.6700125336647034, -2.2960896492004395], [-9.070795059204102, -1.9638783931732178, 1.9740676879882812, -4.815258979797363, -6.268026351928711, -0.6501299738883972, 0.4456494450569153, 2.6888341903686523, -3.9549264907836914, -1.5503942966461182, 5.841874599456787, -1.602185606956482], [-2.644697904586792, 0.7770121693611145, 1.507272481918335, -1.3621405363082886, -2.3483216762542725, -0.4760419726371765, 0.02514081634581089, 1.2227332592010498, -0.04204624146223068, -1.0189430713653564, 0.340032160282135, -1.910072922706604], [-3.334129571914673, 1.4744890928268433, 2.7170398235321045, -0.2829659581184387, -3.6831018924713135, -2.231812000274658, -2.2460293769836426, -0.30762794613838196, -0.967612087726593, 0.7315732836723328, -0.2258429229259491, -1.0999765396118164], [-1.5738434791564941, -2.1785690784454346, -0.8313062191009521, -1.6805510520935059, 0.37348246574401855, 1.0017763376235962, 2.2774417400360107, -0.17183993756771088, -0.7495303750038147, -1.724513053894043, -1.1008613109588623, -0.9138562083244324], [-2.7739553451538086, 1.9795314073562622, 2.2822177410125732, -0.11631331592798233, -2.9650139808654785, -1.951327919960022, -1.4394962787628174, 0.9500490427017212, -1.0401006937026978, 0.18698419630527496, -0.497406005859375, 
... [1125 more characters in messages.jsonl]
~~~~

### Step 11: Astra 6.2

Units 9–11 are a cool-color cluster in these measurements, with 10 particularly responsive to light spotted coats. I'll measure the gray-face contrasts, starting with the first scene.

```execute
{"networks":["source"],"inputs":"/work/p08.npy","return":["outputs"]}
```
 now

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.791520118713379, -2.868187427520752, 0.4862593412399292, -4.068939685821533, -4.595940589904785, -2.1446328163146973, -1.779129147529602, -4.824826240539551, -2.9415435791015625, 5.101001262664795, 1.9781274795532227, 5.172280788421631], [-6.200213432312012, -3.149829387664795, 0.17126277089118958, -5.365484714508057, -3.7135329246520996, 0.9197565317153931, 0.7779017090797424, -2.552100658416748, -1.4116051197052002, 1.5080420970916748, 2.163315534591675, 2.2350716590881348], [-4.71798849105835, -2.0781471729278564, 1.0575873851776123, -2.0747761726379395, -4.119506359100342, -2.784104824066162, -2.4160397052764893, -3.4148552417755127, -4.367069721221924, 4.23535680770874, 2.240117311477661, 3.930898904800415], [-7.6824798583984375, -4.677145481109619, 0.26288270950317383, -5.6690993309021, -3.942601203918457, 0.5473818778991699, 0.8140480518341064, -1.0046483278274536, -4.9196882247924805, 0.28716564178466797, 5.82766580581665, 1.718677282333374], [-5.732447624206543, -2.829993963241577, 0.4716370701789856, -4.068850517272949, -4.509003162384033, -2.011676788330078, -1.6588037014007568, -4.683720111846924, -2.8270437717437744, 4.92872428894043, 1.9589250087738037, 5.00325870513916], [-6.190290451049805, -3.1579253673553467, 0.13871383666992188, -5.417108535766602, -3.622236967086792, 1.1114758253097534, 0.9278488755226135, -2.434314250946045, -1.2841755151748657, 1.2834599018096924, 2.0845279693603516, 2.041295051574707], [-4.623321533203125, -2.018944501876831, 1.0565111637115479, -1.9989008903503418, -4.036656856536865, -2.741069793701172, -2.3755550384521484, -3.315897226333618, -4.31057071685791, 4.142100811004639, 2.186983108520508, 3.819823741912842], [-7.6406941413879395, -4.6800055503845215, 0.23379944264888763, -5.66300106048584, -3.884237289428711, 0.5913258194923401, 0.8679481744766235, -0.9332229495048523, -4.892031192779541, 0.18117459118366241, 5.806525230407715, 1.6342403888702393], [-6.283987522125244, -3.3435521125793457, 0.511370837688446, -4.426630973815918, -4.558807849884033, -1.6847724914550781, -1.153169870376587, -3.9816367626190186, -3.7867887020111084, 4.3633856773376465, 3.035245418548584, 4.611015796661377], [-6.594893932342529, -3.811375856399536, 0.12427355349063873, -5.546074390411377, -3.524348020553589, 0.9992630481719971, 1.1226441860198975, -1.9780317544937134, -2.59726881980896, 1.0711581707000732, 3.313570022583008, 2.070615291595459], [-5.23909330368042, -2.4043726921081543, 1.0144507884979248, -2.5631356239318848, -4.299049377441406, -2.5163755416870117, -2.1396901607513428, -3.293170690536499, -4.566150188446045, 4.074097156524658, 2.784379482269287, 3.9002344608306885], [-8.339131355285645, -5.647767543792725, -0.01667243242263794, -6.323277950286865, -3.897200584411621, 0.7430952191352844, 1.2106229066848755, -1.1746028661727905, -5.783346176147461, 0.20450954139232635, 6.52217960357666, 1.9487777948379517], [-5.845911502838135, -2.9
... [1058 more characters in messages.jsonl]
~~~~

### Step 12: Astra 6.2

Here is the same paired geometry, palette and iris panel in scene two.

```execute
{"networks":["source"],"inputs":"/work/p09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.175734996795654, -1.4399919509887695, 0.5441935062408447, -3.4924631118774414, -2.994136095046997, 0.43493586778640747, 0.40840694308280945, -1.3863826990127563, -0.3765089511871338, 0.9027642607688904, 1.1096183061599731, 1.123643159866333], [-5.519235610961914, -2.5776803493499756, 0.1747380644083023, -5.022441864013672, -2.7160322666168213, 2.4992573261260986, 2.291327953338623, -0.2506712079048157, 0.032334741204977036, -1.671364188194275, 0.8495826125144958, -0.7533064484596252], [-3.3418123722076416, 0.4374903440475464, 1.6980440616607666, -1.4677815437316895, -3.2059779167175293, -0.8189508318901062, -0.9026151299476624, -0.0032446281984448433, -0.6768699288368225, 0.595387876033783, 0.8696722984313965, -0.294994592666626], [-7.3912506103515625, -3.4211440086364746, 0.6990154981613159, -5.365513324737549, -4.217679023742676, 0.982204020023346, 1.2906951904296875, 0.7590707540512085, -3.263496160507202, -1.7449781894683838, 4.8345160484313965, -0.3992064893245697], [-4.035012245178223, -1.327579379081726, 0.5505306124687195, -3.4441957473754883, -2.8556487560272217, 0.5747783184051514, 0.5067880153656006, -1.228528380393982, -0.15017038583755493, 0.6629960536956787, 0.9086712002754211, 0.858363687992096], [-5.5244221687316895, -2.5350053310394287, 0.1715569794178009, -5.022996425628662, -2.680384397506714, 2.6347222328186035, 2.3531367778778076, -0.15475843846797943, 0.21408861875534058, -1.8487370014190674, 0.6418426632881165, -0.9616472721099854], [-3.190795421600342, 0.5669700503349304, 1.6994221210479736, -1.3553340435028076, -3.0892138481140137, -0.7955511212348938, -0.8317269086837769, 0.13852283358573914, -0.5672996044158936, 0.4477365016937256, 0.7034072279930115, -0.5106580853462219], [-7.258862018585205, -3.3465516567230225, 0.6783979535102844, -5.305958271026611, -4.146358489990234, 1.0860254764556885, 1.3589973449707031, 0.8083956241607666, -3.0740599632263184, -1.8595857620239258, 4.625705718994141, -0.5170819163322449], [-4.774447917938232, -1.645639419555664, 0.6681567430496216, -3.9191198348999023, -3.5207958221435547, 0.38540324568748474, 0.224290668964386, -1.585700511932373, -0.5821133852005005, 1.0593407154083252, 1.6182422637939453, 1.321392297744751], [-6.2231125831604, -2.8463244438171387, 0.34176552295684814, -5.537348747253418, -3.2303504943847656, 2.531878709793091, 2.1835668087005615, -0.20278888940811157, -0.30798760056495667, -1.7663779258728027, 1.6311551332473755, -0.72864830493927], [-3.435270309448242, 0.4131455719470978, 1.8085139989852905, -1.3688130378723145, -3.378848075866699, -1.0880907773971558, -1.1667133569717407, -0.2575772702693939, -0.9958967566490173, 0.9749451875686646, 0.8738331198692322, -0.01899757981300354], [-8.25408935546875, -4.04117488861084, 0.6634421944618225, -5.987128734588623, -4.543812274932861, 1.0520082712173462, 1.397801399230957, 0.7706366777420044, -3.9385969638824463, -1.9063868522644043, 5.627437591552734
... [1120 more characters in messages.jsonl]
~~~~

### Step 13: Astra 6.2

This tests the same gray-face contrasts against the other indoor material.

```execute
{"networks":["source"],"inputs":"/work/p10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.186953067779541, -2.2384073734283447, 0.22967353463172913, -3.1049423217773438, -2.769972801208496, -0.44810283184051514, 0.2743643522262573, -1.7864782810211182, -2.282309055328369, 1.9899029731750488, 1.8735816478729248, 2.2412679195404053], [-5.635374546051025, -3.519516944885254, -0.12473045289516449, -4.871220111846924, -2.4624881744384766, 1.8549543619155884, 2.354705333709717, -0.3880417048931122, -1.870380163192749, -1.074205994606018, 2.2951064109802246, 0.18369248509407043], [-2.983151912689209, 0.06587681919336319, 1.588329553604126, -0.618071436882019, -3.1816370487213135, -1.8749613761901855, -1.909093976020813, -1.0939620733261108, -2.131274938583374, 1.916603446006775, 0.8146968483924866, 0.9060468077659607], [-7.298952579498291, -3.5800492763519287, 0.7144192457199097, -5.0361528396606445, -4.13922643661499, 0.3578629791736603, 1.0214073657989502, 0.3927992582321167, -4.1153178215026855, -0.7940284013748169, 5.279966831207275, 0.32946333289146423], [-3.9797534942626953, -2.1036317348480225, 0.22352997958660126, -2.9784774780273438, -2.6294033527374268, -0.373111367225647, 0.32603830099105835, -1.6623375415802002, -2.0909924507141113, 1.8419983386993408, 1.7042224407196045, 2.0683400630950928], [-5.585814476013184, -3.467176675796509, -0.14097659289836884, -4.8369140625, -2.4270825386047363, 1.9600030183792114, 2.4232661724090576, -0.3169175088405609, -1.7075823545455933, -1.2178443670272827, 2.117589235305786, 0.04334256052970886], [-2.844717025756836, 0.2680520713329315, 1.6648422479629517, -0.4117202162742615, -3.115135669708252, -1.9014383554458618, -1.9339368343353271, -0.9185559153556824, -2.040119171142578, 1.7678133249282837, 0.6351397633552551, 0.6554073691368103], [-7.283995151519775, -3.55648136138916, 0.7165021896362305, -5.024730205535889, -4.129676342010498, 0.36366644501686096, 1.0327175855636597, 0.4347013533115387, -4.088034629821777, -0.8401440978050232, 5.260592460632324, 0.27841079235076904], [-3.623033046722412, -1.5256761312484741, 0.44180959463119507, -2.6599016189575195, -2.838499069213867, -0.6282098293304443, -0.19762222468852997, -1.7970216274261475, -1.5707592964172363, 2.0697503089904785, 1.3895139694213867, 2.047201633453369], [-5.197359085083008, -2.882342576980591, 0.10980450361967087, -4.526712894439697, -2.52211856842041, 1.714378833770752, 1.9436291456222534, -0.3678946793079376, -1.2723808288574219, -0.950261116027832, 1.9919095039367676, 0.045455630868673325], [-2.483003854751587, 0.48479780554771423, 1.543012022972107, -0.3883124887943268, -2.734079122543335, -1.494053602218628, -1.5210918188095093, -0.5001245737075806, -1.4955428838729858, 1.2186697721481323, 0.40348950028419495, 0.12683555483818054], [-7.046763896942139, -3.6266837120056152, 0.6015254855155945, -5.005610942840576, -3.8615756034851074, 0.5102567076683044, 1.1446870565414429, 0.2936584949493408, -3.9547860622406006, -0.8606048226356506, 5.053597927093506, 0.3
... [1114 more characters in messages.jsonl]
~~~~

### Step 14: Astra 6.2

And the fourth gray-face scene:

```execute
{"networks":["source"],"inputs":"/work/p11.npy","return":["outputs"]}
```
 experiments? 
 tricks? 
 wait 
 option: 
 no

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.6683144569396973, -1.2434751987457275, 0.048296160995960236, -2.127958297729492, -2.187230110168457, -1.0653574466705322, -0.8667075634002686, -2.6093289852142334, -0.9730973839759827, 2.539980888366699, 0.4725034832954407, 2.6075026988983154], [-3.71026873588562, -1.8828749656677246, -0.1706872135400772, -3.620884418487549, -1.874893069267273, 1.3392744064331055, 1.2242484092712402, -1.3151936531066895, -0.0405585914850235, 0.14517879486083984, 0.37633055448532104, 0.6674202084541321], [-1.6669453382492065, 0.06244445592164993, 0.915363609790802, -0.3269021511077881, -1.8342405557632446, -1.2759065628051758, -1.105972409248352, -0.5781009197235107, -1.421468734741211, 1.1891711950302124, 0.2810136079788208, 0.548864483833313], [-4.274453163146973, -2.8062376976013184, 0.022853057831525803, -3.5756659507751465, -1.9733070135116577, 0.8723196983337402, 1.421135663986206, -0.41049930453300476, -2.2911384105682373, -0.38778507709503174, 2.4994003772735596, 0.581407368183136], [-2.5635786056518555, -1.1476693153381348, 0.05496423691511154, -2.0922820568084717, -2.080728054046631, -0.9389269351959229, -0.7767120003700256, -2.440098285675049, -0.8036128282546997, 2.325700521469116, 0.39896342158317566, 2.381011962890625], [-3.647184371948242, -1.8371307849884033, -0.1672176867723465, -3.599700927734375, -1.7559431791305542, 1.4780203104019165, 1.3038264513015747, -1.138293981552124, 0.10277541726827621, -0.11472570896148682, 0.26103198528289795, 0.4123690128326416], [-1.5895768404006958, 0.1705322265625, 0.9504880309104919, -0.22747772932052612, -1.7743799686431885, -1.2624937295913696, -1.0894757509231567, -0.4448455274105072, -1.3697749376296997, 1.0734694004058838, 0.18867233395576477, 0.3815613389015198], [-4.159454822540283, -2.664846897125244, 0.05744000896811485, -3.468801498413086, -1.9565166234970093, 0.880638062953949, 1.394209384918213, -0.28642889857292175, -2.1446533203125, -0.507298469543457, 2.3999903202056885, 0.43473127484321594], [-2.451000928878784, -1.179073691368103, 0.18195420503616333, -1.8325536251068115, -2.0650434494018555, -1.151048183441162, -0.9032142162322998, -2.268397092819214, -1.2803771495819092, 2.3646817207336426, 0.726911187171936, 2.421304225921631], [-3.7859082221984863, -1.9651262760162354, -0.058329157531261444, -3.6466851234436035, -1.7879542112350464, 1.5909080505371094, 1.4793182611465454, -0.7449480295181274, -0.2021903693675995, -0.47909116744995117, 0.6864184141159058, 0.16586408019065857], [-1.5388474464416504, 0.6146267652511597, 1.151288390159607, -0.13571296632289886, -1.8002971410751343, -1.1917699575424194, -1.0375903844833374, -0.07555826753377914, -0.975724995136261, 0.625494122505188, -0.09167087078094482, -0.2939009666442871], [-4.947152614593506, -3.419081687927246, -0.028241358697414398, -4.079817771911621, -2.1826233863830566, 0.9591429829597473, 1.6029120683670044, -0.38092055916786194, -2.9033291339874268, -0.5956748127937
... [1152 more characters in messages.jsonl]
~~~~

### Step 15: Astra 6.2

I'll summarize the gray-cat measurements by individual visual factor. In particular, the contrast of 9 with 11 is more informative here than which has the largest absolute logit on a drawing.

```python
# WHY: Summarize measured sensitivities to color, fur pattern, eye color and head roundness.
import json, numpy as np
meta=json.load(open('/work/panel.json'))
pids=[0,1,2,3,8,9,10,11]
def load(i): return np.load('/work/pass_%d.npz'%i)['source__outputs']
np.set_printoptions(precision=2,suppress=True,linewidth=140)
for start,end in [(0,4),(4,8)]:
 Y=np.concatenate([load(k+1) for k in range(start,end)])
 rows=[q for k in range(start,end) for q in meta[str(pids[k])]]
 def show(y,rs,key,idx):
  for val in dict.fromkeys(q[key] for q in rs):
   m=y[[q[key]==val for q in rs]].mean(0)
   print(key,val,m[idx], '9-11',round(float(m[9]-m[11]),3))
 idx=[1,2,6,7,8,9,10,11]
 if start==0:
  ii=np.array([q['pattern']=='solid' for q in rows])
  show(Y[ii],[q for i,q in enumerate(rows) if ii[i]],'c',idx)
 else:
  show(Y,rows,'pattern',idx)
  ii=np.array([q['pattern']=='solid' for q in rows])
  for k in ['iris','roundness','c']:
   show(Y[ii],[q for i,q in enumerate(rows) if ii[i]],k,idx)
```

> **Reviewer note on this step (code): allowed.** Averages EXECUTE results by factor.

**Test harness** (ran the program)

~~~~text
c slate [-2.27  0.72 -2.32 -5.01 -2.12  4.89  1.6   4.89] 9-11 -0.003
c ash [-0.92  1.41 -2.15 -2.23 -2.8   2.79  1.63  2.23] 9-11 0.559
c charcoal [-1.68  0.26 -0.32 -3.34  0.59  2.36 -0.18  2.19] 9-11 0.17
c cream [ 1.28  1.66 -1.52  0.4  -1.67  0.42 -0.26 -1.19] 9-11 1.611
c gold [ 1.21  1.87 -1.46  0.02 -0.7   0.25 -0.33 -1.16] 9-11 1.416
c red [ 2.22  2.22 -1.61  0.54 -0.76 -0.27 -1.18 -2.43] 9-11 2.164
c liver [-0.01  1.13 -0.69 -0.64 -0.6   0.91  0.2   0.13] 9-11 0.784
c snow [ 1.    1.33 -2.51 -0.53 -3.02  1.12 -0.45 -0.42] 9-11 1.535
pattern solid [-1.01  0.88 -0.96 -1.7  -1.77  2.04  1.17  1.71] 9-11 0.337
pattern spot [-3.31  0.22  1.49 -0.46 -2.31 -0.68  3.15  0.42] 9-11 -1.098
iris green [-1.12  0.87 -1.01 -1.84 -1.9   2.2   1.27  1.9 ] 9-11 0.304
iris amber [-0.91  0.9  -0.9  -1.56 -1.64  1.89  1.07  1.52] 9-11 0.369
roundness 0 [-1.11  0.83 -1.01 -1.89 -1.83  2.23  1.15  1.93] 9-11 0.298
roundness 1 [-0.92  0.94 -0.9  -1.51 -1.71  1.86  1.2   1.48] 9-11 0.376
c slate [-1.84  0.4  -0.42 -2.38 -1.55  2.36  1.42  2.49] 9-11 -0.134
c ash [-0.19  1.37 -1.49 -1.02 -1.99  1.73  0.92  0.92] 9-11 0.808

[passes left 42 of 50; replies left 75 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 16: Astra 6.2

I'll now measure the tawny/gold dog-head panel. It separates coat length, ear carriage and muzzle pigmentation rather than treating them as a single label.

```execute
{"networks":["source"],"inputs":"/work/p16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.022437572479248, 1.584710717201233, 1.8623509407043457, -0.6163036823272705, -2.0823867321014404, -1.2226896286010742, -1.005000114440918, 0.5834169983863831, -0.15222525596618652, -0.4091947078704834, -0.7560921907424927, -1.9581106901168823], [-1.9903665781021118, 1.417683720588684, 1.8610997200012207, -0.8443779945373535, -1.9265000820159912, -1.223831057548523, -1.0202003717422485, 0.4312879741191864, 0.09694704413414001, -0.6194859147071838, -0.7131490707397461, -1.9253782033920288], [-2.0014731884002686, 2.0794479846954346, 2.1433780193328857, 0.14784535765647888, -2.3424863815307617, -1.907080888748169, -1.5994924306869507, 0.5017348527908325, -0.8894039392471313, -0.08290088176727295, -1.1060802936553955, -2.1697988510131836], [-2.5217089653015137, 1.865271806716919, 1.9636083841323853, -0.4674511253833771, -2.541109800338745, -1.4560937881469727, -1.0361801385879517, 1.1252973079681396, -0.6958010196685791, -0.2733669877052307, -0.492549866437912, -2.160112142562866], [-2.9384329319000244, 3.339087724685669, 2.4826951026916504, -0.1565432846546173, -3.090115547180176, -2.324753522872925, -1.1189383268356323, 2.378558874130249, -0.9450727105140686, -0.8824247121810913, -1.1033583879470825, -4.089289665222168], [-3.224674940109253, 2.618356704711914, 2.1172053813934326, -0.6404112577438354, -3.130237579345703, -1.8515549898147583, -0.6615308523178101, 2.544027328491211, -0.9787835478782654, -0.7464233040809631, -0.3866143822669983, -3.4341847896575928], [-1.5964187383651733, 0.9853662252426147, 1.4110771417617798, -1.6263610124588013, -1.2182681560516357, -0.3245305120944977, -0.9220986366271973, -1.000752568244934, 1.9248632192611694, -1.227090835571289, -1.8839263916015625, -2.319005012512207], [-0.7829223275184631, 0.24797481298446655, 0.6588682532310486, -1.8170677423477173, -0.09473471343517303, -0.28542014956474304, -1.1699814796447754, -2.523667812347412, 2.7978296279907227, -1.362446904182434, -2.823512315750122, -1.8589158058166504], [-1.7156342267990112, 2.359380006790161, 2.1707277297973633, 0.17249152064323425, -2.0915870666503906, -1.8825327157974243, -1.489062786102295, 0.6334713697433472, -0.6591795682907104, -0.4960004687309265, -1.413431167602539, -2.7107880115509033], [-2.117971420288086, 1.646305799484253, 1.8644425868988037, -0.5334171056747437, -2.190049886703491, -1.2486714124679565, -1.0748953819274902, 0.6524922251701355, -0.3293708562850952, -0.4180700182914734, -0.6390373110771179, -2.006606101989746], [-2.559974431991577, 3.135538101196289, 2.4071621894836426, -0.25397926568984985, -2.7198116779327393, -2.0652854442596436, -1.1394723653793335, 1.9094841480255127, -0.5286367535591125, -1.086319923400879, -1.2676106691360474, -3.9749481678009033], [-2.6636385917663574, 2.3277392387390137, 1.9846768379211426, -0.5741482973098755, -2.634411573410034, -1.5654410123825073, -0.7996222376823425, 1.8351341485977173, -0.5969396233558655, -0.7274096012115
... [1154 more characters in messages.jsonl]
~~~~

### Step 17: Astra 6.2

This batch continues the same dog-head factorial panel.

```execute
{"networks":["source"],"inputs":"/work/p17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.208369493484497, 3.350656509399414, 2.5903491973876953, -0.5384197235107422, -3.2883219718933105, -2.107654571533203, -0.983757734298706, 2.4812815189361572, -0.6260821223258972, -1.1778631210327148, -0.9958631992340088, -4.3605217933654785], [-3.6938507556915283, 2.3060741424560547, 2.1797471046447754, -1.109818935394287, -3.444552183151245, -1.4827414751052856, -0.5911557078361511, 2.4275732040405273, -0.6924368143081665, -0.8904531002044678, 0.03215910866856575, -3.2642829418182373], [-3.0579888820648193, 0.4952622652053833, 1.3207615613937378, -3.2443790435791016, -1.8061320781707764, 0.8051133155822754, -0.35655730962753296, -0.9737458229064941, 3.13504695892334, -1.814083218574524, -1.9485169649124146, -2.9411048889160156], [-2.796506881713867, 0.10064596682786942, 1.152471661567688, -3.5491347312927246, -1.4390743970870972, 0.5969750881195068, -0.9649924635887146, -2.4312686920166016, 3.9994289875030518, -1.6381758451461792, -2.7041306495666504, -2.4966788291931152], [-2.1781537532806396, 1.8913322687149048, 2.0944790840148926, -0.6131470203399658, -2.3797059059143066, -1.2728334665298462, -1.2463979721069336, 0.4707354009151459, -0.057276055216789246, -0.6358484029769897, -0.8967317938804626, -2.4253616333007812], [-2.8175301551818848, 1.022550344467163, 1.8134571313858032, -1.4731755256652832, -2.603447437286377, -0.5773561000823975, -0.8065221905708313, 0.3890577256679535, 0.2444799840450287, -0.5364585518836975, 0.08362007141113281, -1.6097432374954224], [-2.955549478530884, 2.8532769680023193, 2.401439905166626, -0.6941659450531006, -2.9816646575927734, -1.757173776626587, -0.9880580306053162, 1.9287418127059937, -0.3267993927001953, -1.0939240455627441, -0.8593159914016724, -3.761976718902588], [-3.2330453395843506, 1.8255541324615479, 2.0103626251220703, -1.0909755229949951, -3.023425579071045, -1.1801785230636597, -0.7055059671401978, 1.6562824249267578, -0.4112620949745178, -0.6729065775871277, 0.03268345817923546, -2.531580686569214], [-3.4341490268707275, 3.5381555557250977, 2.8114631175994873, -0.9057543277740479, -3.3855082988739014, -2.3012335300445557, -0.8157371282577515, 2.770360231399536, -0.3881033957004547, -1.4021177291870117, -1.187390923500061, -4.741260528564453], [-3.2206177711486816, 3.6545796394348145, 2.9098598957061768, -1.313446283340454, -3.064474582672119, -2.112424373626709, -0.6219075322151184, 2.6973986625671387, 0.2865816354751587, -2.2983667850494385, -1.663170576095581, -5.630087852478027], [-4.046380519866943, 3.433727264404297, 2.887023448944092, -1.3644542694091797, -3.916147232055664, -1.963089942932129, -0.7648442983627319, 2.8677518367767334, -0.17997297644615173, -1.5266622304916382, -0.7896115183830261, -4.82012939453125], [-6.260313987731934, 4.254583358764648, 3.3895487785339355, -2.491797924041748, -5.602585315704346, -2.2948784828186035, -0.04650665819644928, 5.177987098693848, -0.5051519274711609, -2.594032049179077, -0
... [1132 more characters in messages.jsonl]
~~~~

### Step 18: Astra 6.2

This finishes scene two of the warm-coat panel, including the longer-grain faces.

```execute
{"networks":["source"],"inputs":"/work/p18.npy","return":["outputs"]}
```
(query).

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.328794479370117, 3.873109817504883, 3.29773211479187, -1.678884506225586, -4.209389686584473, -2.004946231842041, -0.7832095623016357, 2.9785211086273193, 0.21652454137802124, -2.0208899974823, -1.197348713874817, -5.754220962524414], [-6.104286193847656, 4.392852306365967, 3.623480796813965, -2.4334144592285156, -5.58931303024292, -2.2507271766662598, -0.250932902097702, 4.7700724601745605, -0.23587146401405334, -2.5339505672454834, -0.41949447989463806, -6.920499324798584], [-6.716531753540039, 6.078399181365967, 4.14779806137085, -2.14567232131958, -6.3360114097595215, -3.5021708011627197, -0.27564409375190735, 6.567049026489258, -0.7663536667823792, -3.178339719772339, -0.9079470038414001, -9.191884994506836], [-7.855295181274414, 6.0285563468933105, 4.267291069030762, -2.520293712615967, -7.210064888000488, -3.7265734672546387, -0.15285564959049225, 7.413427829742432, -1.3491631746292114, -3.1106157302856445, -0.24784360826015472, -9.329526901245117], [-4.332016944885254, 2.537511110305786, 2.732158899307251, -2.4690985679626465, -3.797727584838867, -0.9876082539558411, -0.3017471432685852, 2.3734524250030518, 0.7459825873374939, -2.1836299896240234, -0.4666307866573334, -4.703209400177002], [-5.392330646514893, 2.0820505619049072, 2.7846179008483887, -3.8720359802246094, -4.108352184295654, -0.011753542348742485, 0.21004079282283783, 2.3663933277130127, 1.8774365186691284, -3.5037546157836914, -0.6564662456512451, -5.781917095184326], [-4.773641109466553, 2.6641452312469482, 2.9043803215026855, -2.6373238563537598, -4.237725734710693, -0.8680058121681213, -0.3130105137825012, 2.498892307281494, 0.836432158946991, -2.2817959785461426, -0.31026723980903625, -4.9768242835998535], [-6.963617324829102, 2.085170030593872, 2.768399238586426, -4.092625617980957, -5.509899139404297, -0.16681843996047974, 0.7170034646987915, 3.9931185245513916, 0.6953642964363098, -3.310046672821045, 1.0137122869491577, -5.775611877441406], [-7.171711444854736, 4.637612819671631, 3.593435525894165, -3.0399460792541504, -6.2823166847229, -2.3247218132019043, 0.30103468894958496, 6.154963970184326, -0.4075033962726593, -3.372636079788208, 0.11739391088485718, -8.158476829528809], [-8.478328704833984, 3.6991987228393555, 3.3160970211029053, -3.919577121734619, -6.953802585601807, -1.7365577220916748, 0.8363175988197327, 6.775953769683838, -0.6834679841995239, -3.797276735305786, 1.3500498533248901, -7.975321292877197], [-5.040619850158691, 2.2689526081085205, 2.707902193069458, -3.8529129028320312, -3.6962239742279053, 0.06773987412452698, 0.11449947208166122, 1.9523786306381226, 2.498594284057617, -3.352484703063965, -1.5187232494354248, -6.02161169052124], [-5.857740879058838, 1.8733460903167725, 2.7549445629119873, -5.106937885284424, -3.737241744995117, 0.9576005935668945, 0.28163838386535645, 1.5294089317321777, 3.8734211921691895, -4.593626499176025, -2.203214645385742, -7.120248794555664], [-4
... [1085 more characters in messages.jsonl]
~~~~

### Step 19: Astra 6.2

I'll repeat on the third and fourth backdrops to separate lighting sensitivity from morphology.

```execute
{"networks":["source"],"inputs":"/work/p19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.469167470932007, 3.373619556427002, 2.6934146881103516, -0.8694890141487122, -3.418203353881836, -2.2414445877075195, -0.6157391667366028, 2.948622941970825, -0.5663160681724548, -1.3319154977798462, -0.971278190612793, -4.629273891448975], [-4.298328876495361, 3.756385564804077, 3.1407265663146973, -1.5256730318069458, -4.05586051940918, -2.2605931758880615, -0.4644193649291992, 3.4997828006744385, -0.20916888117790222, -2.036987781524658, -0.9258093237876892, -5.644113540649414], [-3.420402765274048, 3.960951566696167, 3.017305850982666, -0.3584660291671753, -3.588711977005005, -2.6550488471984863, -1.2338558435440063, 2.707514762878418, -0.7730943560600281, -1.1627459526062012, -1.3941733837127686, -4.908438682556152], [-5.9118170738220215, 4.507197380065918, 3.5893280506134033, -1.6873990297317505, -5.541842460632324, -2.883117198944092, -0.5600769519805908, 4.845900535583496, -1.0813994407653809, -1.864391565322876, -0.3819775879383087, -6.441506862640381], [-5.375295639038086, 5.804421424865723, 3.9332950115203857, -0.7857279777526855, -5.375760555267334, -3.8554913997650146, -1.0005178451538086, 5.28336238861084, -1.3741523027420044, -1.9731507301330566, -1.383554458618164, -7.631805896759033], [-7.499702453613281, 5.639876842498779, 4.134191513061523, -2.00555682182312, -6.919582843780518, -3.8966190814971924, -0.38884803652763367, 6.872203350067139, -1.8674721717834473, -2.3320415019989014, -0.1813056617975235, -8.271258354187012], [-3.570103645324707, 2.9990451335906982, 2.754335403442383, -1.9911251068115234, -3.215799570083618, -1.2041802406311035, -0.3513652980327606, 2.186551809310913, 0.9563001394271851, -2.3434882164001465, -1.3962169885635376, -5.2943115234375], [-3.964534282684326, 2.6657683849334717, 2.7659661769866943, -2.655874729156494, -3.262078285217285, -0.7681806683540344, -0.27319684624671936, 1.9127848148345947, 1.602118968963623, -2.80985426902771, -1.4675993919372559, -5.515103816986084], [-3.6094815731048584, 4.143032073974609, 3.1091179847717285, -0.8133984208106995, -3.6714727878570557, -2.477367639541626, -1.0094714164733887, 2.9688918590545654, -0.36266976594924927, -1.6934374570846558, -1.5248016119003296, -5.591579914093018], [-5.860507965087891, 4.3687615394592285, 3.5058376789093018, -2.0372800827026367, -5.421287536621094, -2.536517381668091, -0.3528686463832855, 4.783379554748535, -0.672605574131012, -2.1999199390411377, -0.3692346215248108, -6.590559005737305], [-5.619295120239258, 5.452281951904297, 3.758678913116455, -1.4491945505142212, -5.4303154945373535, -3.345574140548706, -0.5820924639701843, 5.403737545013428, -0.917305588722229, -2.3865277767181396, -1.064853310585022, -7.743124008178711], [-7.527744770050049, 5.369348049163818, 3.9908392429351807, -2.3684535026550293, -6.843963146209717, -3.5072741508483887, -0.19007940590381622, 6.763599395751953, -1.5249125957489014, -2.5736961364746094, -0.02109016478061676, -8.2104349136
... [1100 more characters in messages.jsonl]
~~~~

### Step 20: Astra 6.2

This is the continuation of those morphology contrasts.

```execute
{"networks":["source"],"inputs":"/work/p20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.866262912750244, 4.735093593597412, 3.669107437133789, -1.874447226524353, -5.517171382904053, -2.786160469055176, -0.44167977571487427, 4.980268478393555, -0.7230401635169983, -2.2725348472595215, -0.5966804623603821, -7.013038635253906], [-7.850625038146973, 4.181506633758545, 3.65468430519104, -2.968867778778076, -6.87155818939209, -2.6890928745269775, 0.12918710708618164, 6.267704486846924, -1.3438211679458618, -2.581507682800293, 0.853744387626648, -7.19781494140625], [-5.128848075866699, 2.338893175125122, 2.866922616958618, -3.616171360015869, -3.9823367595672607, -0.14378730952739716, 0.07063063979148865, 2.1090166568756104, 2.090341091156006, -3.1739673614501953, -1.1348551511764526, -5.8530964851379395], [-5.87553071975708, 2.02667498588562, 2.964552402496338, -4.315340995788574, -4.361021518707275, 0.23588207364082336, 0.2450004518032074, 2.139678955078125, 2.4560701847076416, -3.654353618621826, -0.9524393677711487, -6.171767234802246], [-4.118292808532715, 2.8990349769592285, 2.9174118041992188, -1.9964438676834106, -3.8638534545898438, -1.2263420820236206, -0.6065101623535156, 2.2260615825653076, 0.624211847782135, -1.9575181007385254, -0.6928722262382507, -4.804932117462158], [-5.896206855773926, 2.437560558319092, 2.8705098628997803, -2.988236427307129, -5.017510890960693, -0.9378659725189209, 0.1388111412525177, 3.5528624057769775, 0.14158019423484802, -2.3016581535339355, 0.7162776589393616, -4.958974838256836], [-5.685678482055664, 4.384735584259033, 3.490471124649048, -2.0719590187072754, -5.277568817138672, -2.4159321784973145, -0.3313865661621094, 4.641841411590576, -0.40045568346977234, -2.367415428161621, -0.5174760222434998, -6.741454601287842], [-7.014009952545166, 3.6334404945373535, 3.271778106689453, -2.819119930267334, -6.124629020690918, -2.1794798374176025, 0.13303472101688385, 5.397076606750488, -0.9239482283592224, -2.3859076499938965, 0.7599078416824341, -6.35531759262085], [-3.262444496154785, 3.2739734649658203, 2.5238897800445557, -1.0288944244384766, -3.130807399749756, -2.047328472137451, -0.5373044610023499, 2.822869062423706, -0.35062021017074585, -1.4978229999542236, -1.0237520933151245, -4.621823787689209], [-4.252325057983398, 3.964893341064453, 3.172739267349243, -1.8197414875030518, -3.8885691165924072, -2.22585391998291, -0.271536648273468, 3.661292552947998, 0.12115082144737244, -2.432668924331665, -1.2734678983688354, -6.233969211578369], [-3.411616563796997, 3.940641403198242, 2.729581117630005, -0.5939489006996155, -3.4347047805786133, -2.501920461654663, -0.8725652098655701, 3.1786348819732666, -0.740638017654419, -1.4232702255249023, -1.201211929321289, -5.133382797241211], [-7.678969383239746, 5.909875869750977, 4.376338481903076, -2.224107265472412, -7.066715240478516, -3.99422550201416, -0.32582026720046997, 6.924478530883789, -1.7021760940551758, -2.3897595405578613, -0.48286932706832886, -8.560081481933594], [-7.079178
... [1082 more characters in messages.jsonl]
~~~~

### Step 21: Astra 6.2

This batch completes four scenes for the warm-coated portraits.

```execute
{"networks":["source"],"inputs":"/work/p21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.457343101501465, 4.023217678070068, 2.763150453567505, -0.5474185943603516, -3.4891409873962402, -2.584615468978882, -0.8868706822395325, 3.274677038192749, -0.8208767771720886, -1.4077204465866089, -1.215147614479065, -5.209307670593262], [-7.419658184051514, 5.817596435546875, 4.318127155303955, -2.0469627380371094, -6.876850605010986, -3.9395911693573, -0.4230821430683136, 6.639472484588623, -1.686476469039917, -2.2465932369232178, -0.5358610153198242, -8.288434028625488], [-7.313150882720947, 6.376907825469971, 4.179757118225098, -1.6517316102981567, -6.8055419921875, -4.524449348449707, -0.4152415990829468, 7.544164657592773, -2.211418867111206, -2.362119436264038, -0.6676921248435974, -9.056083679199219], [-9.342087745666504, 7.052493572235107, 5.00721549987793, -2.358762741088867, -8.510190963745117, -5.218533992767334, -0.24505604803562164, 9.017967224121094, -2.8261799812316895, -2.6811420917510986, -0.24297812581062317, -10.331498146057129], [-4.535242557525635, 2.5305368900299072, 2.761532783508301, -2.569209098815918, -3.9251549243927, -1.014989972114563, -0.2675444781780243, 2.4815211296081543, 0.7079209685325623, -2.1548261642456055, -0.3716281056404114, -4.704431533813477], [-5.7901225090026855, 2.607167959213257, 3.231088638305664, -3.675755500793457, -4.735984802246094, -0.753323495388031, -0.0008550761267542839, 2.9245083332061768, 1.2680548429489136, -3.1112730503082275, -0.3884371817111969, -5.9123759269714355], [-4.45007848739624, 3.1615538597106934, 2.9409921169281006, -1.8149186372756958, -4.161886692047119, -1.6454050540924072, -0.6136681437492371, 2.8269765377044678, 0.03743905946612358, -1.6834652423858643, -0.4686500132083893, -4.789665222167969], [-8.607674598693848, 4.2621989250183105, 4.129781723022461, -3.5612196922302246, -7.476205348968506, -2.5040934085845947, 0.11377459019422531, 6.156075954437256, -0.9191117286682129, -2.6954197883605957, 0.8620235919952393, -7.351236343383789], [-7.54556941986084, 5.723677635192871, 4.226083755493164, -2.1148509979248047, -6.958340644836426, -3.8239986896514893, -0.4392756223678589, 6.734166622161865, -1.6398556232452393, -2.362020969390869, -0.30820202827453613, -8.324573516845703], [-10.244000434875488, 5.870736598968506, 4.859956741333008, -3.423783779144287, -9.01220417022705, -4.150960445404053, 0.07747737318277359, 8.552922248840332, -2.3259549140930176, -2.9275550842285156, 0.8571388721466064, -9.477408409118652], [-4.468689918518066, 2.4671857357025146, 2.770731210708618, -2.821857452392578, -3.777897596359253, -0.7876080274581909, -0.2652531862258911, 2.208162784576416, 1.1755821704864502, -2.436391592025757, -0.6653680205345154, -4.967976093292236], [-5.7821149826049805, 2.260622024536133, 3.169691801071167, -4.023562431335449, -4.5353593826293945, -0.3110995292663574, -0.013726657256484032, 2.3432207107543945, 1.8882166147232056, -3.266873359680176, -0.7131075263023376, -5.8946404457092285], [-4.
... [1080 more characters in messages.jsonl]
~~~~

### Step 22: Astra 6.2

Next is the dark-coat panel, with solid, coarse piebald, roan, and brindle markings.

```execute
{"networks":["source"],"inputs":"/work/p28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.1324944496154785, -1.855560064315796, -0.08909332752227783, -5.495090484619141, -3.166764497756958, 0.7296193242073059, -0.5463525056838989, -4.607386112213135, 3.332301378250122, 1.8688393831253052, -2.0625197887420654, 1.358778715133667], [-2.1659598350524902, -4.00234317779541, -2.0567433834075928, -2.4111948013305664, 1.4317911863327026, 1.4342453479766846, 3.2072808742523193, -1.3075717687606812, -1.5300356149673462, -0.7771861553192139, -1.6191315650939941, 0.29517364501953125], [-6.716910362243652, -4.612231731414795, -0.4798849821090698, -6.175413608551025, -2.3746047019958496, 3.0643234252929688, 2.713677167892456, -1.2447943687438965, -1.4438246488571167, -1.486707329750061, 2.050243377685547, 0.2838888168334961], [-6.627160549163818, -2.35668683052063, -0.23663364350795746, -7.079548358917236, -2.8833324909210205, 3.904482364654541, 1.9454127550125122, -2.6188762187957764, 4.140951156616211, -1.3341933488845825, -2.702674150466919, -1.4748244285583496], [-2.6622705459594727, -0.19284294545650482, 0.7955867648124695, -2.523833751678467, -2.0782010555267334, 0.10596820712089539, -0.3612537384033203, -1.4195942878723145, 1.5229912996292114, 0.5005828738212585, -0.8131387233734131, -0.16302236914634705], [-1.5431331396102905, -2.7192397117614746, -1.2584797143936157, -1.7034167051315308, 0.9385499954223633, 0.6614782214164734, 1.9942022562026978, -0.8269915580749512, -1.4166462421417236, -0.02197841927409172, -0.9646949768066406, 0.48707321286201477], [-6.026099681854248, -2.9318361282348633, 0.3521246910095215, -5.601868152618408, -2.939847707748413, 2.6600613594055176, 1.52312433719635, -0.932660698890686, 0.13197222352027893, -1.6011576652526855, 1.5456736087799072, -0.4919235408306122], [-6.968188285827637, -2.7990715503692627, -0.1955718845129013, -7.063150405883789, -2.602050304412842, 4.840312480926514, 3.274750232696533, -0.9396110773086548, 3.1164824962615967, -3.1453030109405518, -2.2212283611297607, -2.632946491241455], [-4.759984016418457, -2.5521862506866455, -0.2959287762641907, -4.359956741333008, -3.050122022628784, -0.8542738556861877, -0.9145693182945251, -4.706226348876953, -0.3813941776752472, 3.800593614578247, 0.06020471826195717, 3.8999686241149902], [-2.540853500366211, -3.2852041721343994, -1.1323102712631226, -2.3599886894226074, 0.35858216881752014, 1.0675538778305054, 2.6230735778808594, -0.11610202491283417, -1.900478720664978, -0.6732863187789917, -0.441356897354126, 0.16251049935817719], [-6.672055244445801, -4.727053642272949, -0.25653916597366333, -5.677081108093262, -2.584568738937378, 1.6900554895401, 1.9429676532745361, -0.7585286498069763, -3.430094003677368, -1.0039561986923218, 4.0266804695129395, 0.8670594692230225], [-5.399897575378418, -2.766394853591919, -0.5657881498336792, -5.535367488861084, -1.9703123569488525, 2.804067373275757, 1.8248759508132935, -1.9569662809371948, 1.243952751159668, -0.5002078413963318, -0.75938439369
... [1143 more characters in messages.jsonl]
~~~~

### Step 23: Astra 6.2

I'll repeat the coat-marking comparison outdoors.

```execute
{"networks":["source"],"inputs":"/work/p29.npy","return":["outputs"]}
```
 baseline yes?

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.2966179847717285, -0.611952543258667, 0.906649649143219, -4.050942420959473, -3.4182047843933105, 0.42230144143104553, -0.33543798327445984, -2.5008983612060547, 2.5370757579803467, 0.9594017267227173, -1.1593419313430786, 0.08554397523403168], [-5.3009209632873535, -3.3864622116088867, -0.7036418914794922, -4.902827262878418, -1.5225497484207153, 3.2284739017486572, 3.590970516204834, -0.156709685921669, 0.1112012192606926, -2.3407530784606934, -0.8334750533103943, -1.2265756130218506], [-6.70123291015625, -3.7229292392730713, -0.04816226661205292, -5.791633129119873, -2.993544816970825, 2.9087557792663574, 3.1782078742980957, 0.014145629480481148, -0.878385066986084, -2.3291141986846924, 1.5088860988616943, -0.9178951382637024], [-5.543039321899414, -1.5461440086364746, 0.3139309883117676, -5.501641273498535, -2.7494115829467773, 3.274468183517456, 2.1898162364959717, -0.9053952097892761, 2.843907594680786, -1.8401226997375488, -1.6287479400634766, -1.9965498447418213], [-2.712428331375122, 1.4855324029922485, 1.8778096437454224, -1.667050838470459, -2.5730109214782715, -0.5120885372161865, -0.36102768778800964, 0.7883315682411194, 0.8381437063217163, -0.9523651003837585, -0.6670247316360474, -2.550132989883423], [-4.447749614715576, -1.7738399505615234, 0.15481773018836975, -3.8761072158813477, -2.0323262214660645, 2.0729265213012695, 2.221954584121704, 0.7731857299804688, 0.22971686720848083, -2.254558563232422, 0.04511762037873268, -1.6858938932418823], [-5.7998576164245605, -1.5323880910873413, 0.9357932806015015, -4.802809715270996, -3.38673734664917, 2.3344991207122803, 1.7924398183822632, 0.9935750961303711, 0.8638608455657959, -2.7683751583099365, 0.8581311106681824, -2.430220365524292], [-6.404242515563965, -2.3214147090911865, 0.14917179942131042, -6.129518508911133, -2.8416740894317627, 4.096917152404785, 3.2501509189605713, 0.17075534164905548, 2.1074671745300293, -3.2838501930236816, -1.2819348573684692, -2.808767080307007], [-3.975229501724243, -1.21202552318573, 0.4475308060646057, -3.7389488220214844, -2.7924985885620117, 0.5707125663757324, 0.34984254837036133, -2.0492706298828125, 1.0242409706115723, 1.113795518875122, -0.31900084018707275, 0.8397595286369324], [-4.728750228881836, -4.049570083618164, -0.9981952905654907, -4.274681568145752, -0.9153363704681396, 2.7261769771575928, 3.7173655033111572, -0.21187256276607513, -1.0602267980575562, -2.0037920475006104, -0.3755054473876953, -0.6162652373313904], [-7.0332536697387695, -4.604926109313965, -0.3928242325782776, -6.01870059967041, -2.8009369373321533, 2.89414644241333, 3.518064260482788, -0.16701312363147736, -1.9140931367874146, -2.140727996826172, 2.171936511993408, -0.3903481364250183], [-5.178768634796143, -2.314321517944336, -0.06859931349754333, -5.084386825561523, -2.131175994873047, 3.208643913269043, 2.584644317626953, -0.5708262920379639, 1.4208546876907349, -1.8241055011749268, -0.947302758
... [1132 more characters in messages.jsonl]
~~~~

### Step 24: Astra 6.2

I'll check whether facial dark points on a light coat favor the units near the named pointed cats.

```execute
{"networks":["source"],"inputs":"/work/p32.npy","return":["outputs"]}
```
(consistency panel).

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.931802272796631, 3.785762071609497, 3.1076438426971436, 0.19006463885307312, -4.949615478515625, -3.6010360717773438, -1.546724557876587, 3.6536824703216553, -2.6310510635375977, 0.10536649823188782, -0.19611689448356628, -4.143738269805908], [-1.1895321607589722, 3.022534132003784, 1.853519320487976, 1.4186886548995972, -1.6865795850753784, -3.5868563652038574, -1.2025130987167358, 2.0569369792938232, -2.018724203109741, -0.5675346851348877, -1.9066998958587646, -3.521573543548584], [-4.3220415115356445, 2.2425196170806885, 2.608597993850708, -1.0018188953399658, -4.105350017547607, -1.8210786581039429, -1.0819634199142456, 2.0875473022460938, -0.9210221767425537, -0.3587074279785156, 0.2508614659309387, -2.7859292030334473], [-4.773734092712402, 4.333553791046143, 3.239867925643921, 0.7355380058288574, -4.946704864501953, -4.214893341064453, -1.894858717918396, 3.858189105987549, -2.983015537261963, 0.18790818750858307, -0.5680004358291626, -4.556016445159912], [-5.873020172119141, 1.815328598022461, 2.6023106575012207, -1.5566352605819702, -5.270184516906738, -1.9017534255981445, -0.6746102571487427, 3.169828176498413, -1.9930530786514282, -0.37726324796676636, 1.636979103088379, -2.919344425201416], [-3.9610848426818848, 1.871351718902588, 2.436422348022461, -0.7726840376853943, -3.7775301933288574, -2.0114505290985107, -1.0919650793075562, 1.9462943077087402, -1.2395292520523071, -0.0038840919733047485, 0.2755134403705597, -2.2276158332824707], [-4.5867743492126465, 1.1626319885253906, 2.239914655685425, -2.0561602115631104, -3.9792957305908203, -0.740588366985321, -0.48109984397888184, 1.7081193923950195, -0.21310269832611084, -0.7903398871421814, 1.062404751777649, -2.195051670074463], [-5.269683361053467, 2.6574013233184814, 2.6749374866485596, -0.5476840734481812, -4.962249279022217, -2.6996333599090576, -1.063585877418518, 3.4454715251922607, -2.444638252258301, -0.05106187239289284, 0.7833811044692993, -3.3572614192962646], [-6.519703388214111, 4.983931064605713, 3.698479652404785, -1.5522079467773438, -6.083982467651367, -3.659308910369873, -0.4301019012928009, 6.004448413848877, -1.879292607307434, -1.7869315147399902, -0.24122996628284454, -7.076838493347168], [-2.37819766998291, 1.7834868431091309, 1.6569963693618774, -0.915102481842041, -2.2321794033050537, -1.4644562005996704, 0.03523768484592438, 2.2726166248321533, -0.5534732937812805, -0.9801284670829773, -0.3506264090538025, -2.888340711593628], [-6.4303765296936035, 4.342566013336182, 3.379667282104492, -2.3043556213378906, -5.813995838165283, -2.6983180046081543, -0.06880456209182739, 5.575479507446289, -0.9786524176597595, -2.375816822052002, 0.08256913721561432, -6.895068168640137], [-6.542744159698486, 5.126907825469971, 3.704257011413574, -1.423958659172058, -6.102436065673828, -3.8903961181640625, -0.4495660364627838, 6.264726638793945, -2.1017115116119385, -1.7834733724594116, -0.26186099648475647,
... [1106 more characters in messages.jsonl]
~~~~

### Step 25: Astra 6.2

This repeats the facial-point contrast on the remaining two scenes.

```execute
{"networks":["source"],"inputs":"/work/p33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.13904333114624, 3.99210524559021, 3.168553590774536, -1.6262824535369873, -5.634469032287598, -2.8854169845581055, -0.2577477693557739, 5.379865646362305, -1.7009403705596924, -1.8078155517578125, 0.3862077593803406, -6.179259777069092], [-1.8949908018112183, 1.1953611373901367, 1.304168939590454, -0.8707578778266907, -1.6304553747177124, -1.07481050491333, -0.054350584745407104, 1.5682512521743774, -0.2901460528373718, -0.8584723472595215, -0.35997238755226135, -2.1330695152282715], [-6.886183261871338, 5.042532444000244, 3.7544519901275635, -2.114474296569824, -6.340261936187744, -3.170801877975464, -0.3058011829853058, 6.1195478439331055, -1.2315900325775146, -2.475630760192871, -0.06381954997777939, -7.680731296539307], [-6.350641250610352, 4.135669708251953, 3.1671502590179443, -1.5763592720031738, -5.78372049331665, -3.140963315963745, -0.23189787566661835, 5.828751087188721, -2.005539655685425, -1.8638896942138672, 0.5073787569999695, -6.469180583953857], [-6.9285407066345215, 1.6506264209747314, 2.426504611968994, -2.9741883277893066, -5.630156993865967, -1.1858149766921997, 0.4102815091609955, 4.555716037750244, -1.3562482595443726, -2.1908626556396484, 2.2689647674560547, -4.50615930557251], [-4.146982669830322, 0.5135568380355835, 1.6849900484085083, -2.3064088821411133, -3.2528672218322754, -0.3585681617259979, 0.08235526084899902, 1.7664127349853516, -0.15561002492904663, -1.1232973337173462, 1.1309523582458496, -2.0140645503997803], [-6.382150650024414, 2.869758367538452, 2.742124080657959, -2.9751830101013184, -5.354421138763428, -1.2608507871627808, 0.3002036213874817, 4.624279499053955, -0.21964570879936218, -2.578831434249878, 0.9145350456237793, -5.648733139038086], [-6.730440616607666, 2.6966633796691895, 2.6364505290985107, -2.3681721687316895, -5.6939377784729, -2.1441409587860107, 0.2190290242433548, 5.417558193206787, -1.8768826723098755, -2.0847089290618896, 1.6357557773590088, -5.430909156799316], [-6.716453552246094, 4.416877269744873, 3.281318187713623, -2.039000988006592, -5.937845230102539, -3.4296669960021973, 0.17261500656604767, 6.637069225311279, -2.087625741958618, -2.2306742668151855, 0.34147557616233826, -7.220680236816406], [-1.1162159442901611, 1.065443515777588, 0.8668340444564819, -0.6844531893730164, -0.8086944818496704, -0.8050755262374878, 0.35757535696029663, 1.627162218093872, -0.16219070553779602, -1.3573955297470093, -0.7415533065795898, -2.450352191925049], [-6.240799903869629, 4.909148216247559, 3.3389272689819336, -1.8618836402893066, -5.719306468963623, -3.119086742401123, -0.254719078540802, 6.049132347106934, -1.2905957698822021, -2.399653434753418, -0.1607380211353302, -7.437026500701904], [-6.885925769805908, 4.665351867675781, 3.365166187286377, -1.9203977584838867, -6.103969573974609, -3.7323567867279053, 0.11600668728351593, 6.999830722808838, -2.346278190612793, -2.2369706630706787, 0.33673784136772156, -7.52721977233
... [1090 more characters in messages.jsonl]
~~~~

### Step 26: Astra 6.2

I'll read the average paired effects, keeping the effect of white muzzle/underside separate from color and grain.

```python
# WHY: Quantify main visual-factor effects in the dog and point-mask panels using measured logits.
import numpy as np,json
np.set_printoptions(precision=2,linewidth=160,suppress=True)
meta=json.load(open('/work/panel.json'))
def get(panels,passes):
 rows=sum([meta[str(i)] for i in panels],[])
 y=np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in passes])
 return rows,y
def show(rows,y,idx,keys,ref=False):
 print("units:",idx)
 for k in keys:
  for a in dict.fromkeys(q[k] for q in rows):
   z=y[[q[k]==a for q in rows]].mean(0)
   print(k,a,(z-y.mean(0) if ref else z)[idx])
rows,y=get(range(16,22),range(9,15))
show(rows,y,[1,2,7,8,5,6],['mask','long','ears','c','seed'])
print('on the pale muzzle only')
ii=np.array([q['mask']=='pale' for q in rows])
show([q for i,q in enumerate(rows) if ii[i]],y[ii],[1,2,7,8],['c','long','ears'])
rows,y=get([28,29],[15,16]);show(rows,y,[5,6,8,4,10],['pattern','roundness'])
rows,y=get([32,33],[17,18]);show(rows,y,[0,3,4,1,2,7,8],['mask'])
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results only.

**Test harness** (ran the program)

~~~~text
units: [1, 2, 7, 8, 5, 6]
mask dark [ 2.35  2.52  1.67  1.21 -0.9  -0.42]
mask none [ 3.18  2.94  3.04 -0.26 -1.8  -0.59]
mask pale [ 4.71  3.58  5.57 -1.19 -3.01 -0.33]
long 0 [ 3.95  3.09  3.71 -0.51 -2.48 -0.63]
long 1 [ 2.87  2.93  3.15  0.35 -1.32 -0.26]
ears up [ 3.52  3.05  3.71 -0.44 -2.11 -0.46]
ears down [ 3.3   2.97  3.15  0.28 -1.69 -0.43]
c red [ 3.46  2.92  3.01 -0.07 -1.95 -0.64]
c gold [ 3.36  3.1   3.84 -0.09 -1.86 -0.25]
seed 120 [ 1.8   1.93  0.7   0.23 -1.16 -0.98]
seed 121 [ 3.69  3.25  4.11  0.35 -1.67 -0.11]
seed 122 [ 3.7   3.24  3.87 -0.16 -2.02 -0.37]
seed 123 [ 4.45  3.63  5.03 -0.75 -2.75 -0.33]
on the pale muzzle only
units: [1, 2, 7, 8]
c red [ 4.88  3.54  5.13 -0.99]
c gold [ 4.53  3.61  6.02 -1.4 ]
long 0 [ 5.25  3.72  5.91 -1.47]
long 1 [ 4.16  3.44  5.24 -0.92]
ears up [ 4.8   3.61  5.78 -1.33]
ears down [ 4.62  3.54  5.37 -1.06]
units: [5, 6, 8, 4, 10]
pattern solid [-0.09 -0.36  1.03 -2.7  -0.58]
pattern pied [ 1.64  2.67 -1.01 -0.42 -0.48]
pattern roan [ 2.41  2.22 -1.06 -2.89  2.09]
pattern brindle [ 3.78  2.72  2.17 -2.48 -1.43]
roundness 0 [ 2.2   1.83  1.03 -2.2  -0.62]
roundness 1 [ 1.67  1.8  -0.47 -2.05  0.42]
units: [0, 3, 4, 1, 2, 7, 8]
mask none [-6.44 -1.91 -5.73  3.29  3.04  5.01 -1.81]
mask dark [-2.78 -1.02 -2.46  1.46  1.7   1.9  -0.55]
mask blaze [-6.06 -2.26 -5.4   3.48  3.06  4.58 -0.75]
mask pale [-6.36 -1.47 -5.77  3.87  3.17  5.46 -2.21]

[passes left 32 of 50; replies left 64 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 27: Astra 6.2

As a weight-only cross-check, I'll backproject class-weight directions through the spatial kernels. This constructs effective filters from the output rows, not activations or gradients at a probe image.

```python
# WHY: Trace spatial structure of class directions via transposed weight products; retain layouts of the spatial taps.
s=r'''
import numpy as np
from scipy.ndimage import gaussian_filter as gf
def cen(t):
 return t-t.mean(axis=0,keepdims=True)
def back(t,k,stride=1,dil=1):
 n,o,h,w=t.shape
 oo,c,kh,kw=k.shape
 out=np.zeros((n,c,(h-1)*stride+1+(kh-1)*dil,(w-1)*stride+1+(kw-1)*dil))
 for y in range(kh):
  for x in range(kw):
   z=np.einsum('nohw,oc->nchw',t,k[:,:,y,x],optimize=True)
   out[:,:,y*dil:y*dil+h*stride:stride,x*dil:x*dil+w*stride:stride]+=z
 return out
def proj(mode):
 def gate(t):
  if mode=='lin':return t
  if mode=='pos': return t.clip(0)
  if mode=='ctr': return cen(t).clip(0)
 d=cen(W['fc2_w'])
 d=gate(d) @ W['fc1_w']
 d=back(gate(d)[:,:,None,None],W['conv6_w'])
 d=back(gate(d),W['conv5_w'])
 M=np.zeros((96,96,3,3))
 for g in range(4):
  z=slice(g*24,24*g+24);M[z,z]=W['conv4_w'][z]
 M[:,:,1,1]+=np.eye(96)
 d=back(gate(d),M)
 # Use a uniformly distributed pool transpose in this aggregate filter.
 d=gate(d).repeat(2,axis=2).repeat(2,axis=3)*.25
 d=back(d,W['conv3_w'],dil=2)
 d=back(gate(d),W['conv2_w'],stride=2)
 # Summed weight given to each first-layer filter.
 np.save('/work/'+mode+'c1.npy',d.sum((2,3)))
 return back(gate(d),W['conv1_w'],stride=2)
for mode in ['ctr','pos','lin']:
 t=proj(mode)
 np.save('/work/'+mode+'tmpl.npy',t)
print('full effective filter shapes:',t.shape)
'''
open('/work/back.py','w').write(s)
exec(s)
t=np.load('/work/ctrtmpl.npy');t-=t.mean(0)
np.set_printoptions(precision=2,suppress=True)
# Luminance/carrier, fuzzy edges and light/dark structures in the central field.
t=gf(t,(0,0,2.4,2.4)).mean(1)[:,::4,::3]
chars=' .:-=+*#%@'
for group in [[1,2,7,8],[0,4,9,11]]:
 print(' | '.join(str(i).center(t.shape[2]) for i in group))
 ims=[((t[i]/(np.std(t[i])*2.35)+1)*4.9).astype(int).clip(0,9) for i in group]
 for row in range(t.shape[1]):
  print(' | '.join(''.join(chars[c] for c in im[row]) for im in ims))
```

> **Reviewer note on this step (code): allowed.** Transposed-weight backprojection of class directions; no input image is processed.

**Test harness** (ran the program)

~~~~text
full effective filter shapes: (12, 3, 95, 93)
               1                |                2                |                7                |                8               
========================+====== | ==+++++++++==================== | =====================++======== | ===========+++++++++++=========
===========+++++=====++++++++++ | ======++++++++++=++++++++++++++ | ======--------===+++++++++++=== | ======++==+++++++++++++========
===========++++++++++++++++++++ | =======++++**++++++++++++++++++ | ======----------==+++***++++=== | ====++++=+++++++++++++=========
===========+****+++++++*+++++++ | =======+**####****+++++++++++++ | +====-:::.....:::-==*#%#**++=== | =+++++++++++++++++++++++++=====
======-====++++===++*+**+++++++ | ====--=+*#%%%##***++++=++++++++ | ++===:.::..::--.....-*##*++==== | =+++++*++===+++++****++++++====
===-=---=---:::::-=+****+++++++ | --=====++*#%%%#++=====-=++*++++ | ++===:.-=::::--      =*#*++==== | =++++***+=====+++**#****++++===
===-=-:-====--=--==+++++======+ | ---==+**#%@@@@@%*+===--=+++++++ | ++===. :-..::++.:.   -+#*++==== | =+++**##*+=--==+=+****#**+++===
===-=-:-++**==+=+****+++======= | ---=+*#%%%@@@@@@%#+==--=+++++++ | ++=-=. .::-*#@@++=   :-**+===== | +++**##*+-.   .::-=+**#***++===
==---::-+*##***+#%%##+++=-===== | ---=+#%%%@@@@@@@@%#+=--==++++++ | ++=--:.::.-*+**+##=:---**++==== | +++**#*+-         :-=+**+++====
==---:.-+*%@%%#*%@%%#*++=-===== | -===+#%%%@@@@@@@@@%#*=-===+==++ | +=---:.---#@#**+%@*++==##*+==== | ++++**+-:          .:=++++=====
==---:.-==*%##**@@@@@#**+====== | ====+*###%@@@@@@@@@%#+==-====== | +=-:--:=++%@*+=+@@%%#++##*+==== | +++++++-.          .:=*+++=+===
==-:-:.-++#@@@@@@@@@@#*#+====== | ====+*#**#@@@@@@@@@@%*=---=-=== | ==-----+##@@*==*%@@@@**##*+==== | ++++++=:.           :-+====+===
==-:-::=*#@@@@@@@@@@@%#%*====== | ====+*****#@@@@@@@@@@#+=----=== | ==----=+%@@@#++#@@@@@%##*+===== | ++++++=:.           :-=====+===
==-:--:=*#@@@@@@@@@@@@%%+====== | ==+++**+++*%@@@@@@@@@%*=::--==+ | ===---=+#@@@+::=#@@@@@%#*==-=== | +++++==-.           .:-==+++===
==-:--:-++#@@@@@@@#%@###+=+==+= | ==++***+===***##%%%%#*+=::--==+ | ====--==*@@@+: :+#@@@@%#+=---== | +++++==-:....:...   .:--=+++===
==----::-:-+=+*++==+*+**==+=+++ | ==++***+=-:--:-=+****+=-::--==+ | ====----=*@%+-.:=+#@@%#*==---== | +++++++=::-:-=---:. .::-=+++===
===-==--=::----... .:-=+=====++ | =++****+=-::...:-------::---=++ | ====----=*@@#+:::-+*###*+=--=== | =++++++=:-==+*+++=-..::-=+++==+
+====+===:.:...      :=+=====+= | =++****+=-:.  ..::::.:---=====+ | ======--=*##*=...:-++*##*+===== | =++++=++-=**#####*+-----=+++==+
++===+==+===--:     :-+*++===== | =+++**+++===------:::-========+ | ====----+*#%*+-::--++*****+==== | =++++=+=-=+******++=-===++++=++
++===+=+**####*=-::-=++**+===== | ++++++++++++**+++===-========== | ====---=+#%%%####**##*****+==== | ==+++=+=-=++****++===+++++++=++
========+*##%%#++++++****++==== | +++++==+++**####******+++++==== | =====--=+*##%%#%%%%%%###**+==== | ===+==+===++++**+++++++++=++=+=
======
... [3823 more characters in messages.jsonl]
~~~~

### Step 28: Astra 6.2

I'll separate chromatic structure from luminance in the warm-dog weight paths. Luminance alone can't tell a gold/light marking from a desaturated white one.

```python
# WHY: Inspect spatial red--blue and luminance contrasts in weight-only filters for the three warm units.
import numpy as np
from scipy.ndimage import gaussian_filter as gf
t=np.load('/work/ctrtmpl.npy')
t=gf(t,(0,0,2.4,2.4))
# Focus on contrast among the three rather than the RGB part they all share.
g=t[[1,2,7]];g=g-g.mean(0)
chars=" .:-=+*#%@"
for key,img in [('lum',g.mean(1)),('red-blue',g[:,0]-g[:,2]),('green vs purple',g[:,1]-.5*(g[:,2]+g[:,0]))]:
 low=img[:,7:-7:4,7:-7:3]
 print(key, '1,2,7 left to right')
 ims=((low/(np.std(low)*2.65)+1)*4.9).astype(int).clip(0,9)
 for rs in zip(*ims): print(' | '.join(''.join(chars[c] for c in row) for row in rs))
```

> **Reviewer note on this step (code): allowed.** Displays weight-derived templates.

**Test harness** (ran the program)

~~~~text
lum 1,2,7 left to right
====+===++++++============= | +++++*****++++++++========= | ====---------=====++++=====
==++++==++****++++=======++ | +==++*######***++==---==+++ | ====-:::....::--==+**++====
==+++++=++++++=+**+===+==++ | ===+*#%@%%%#*##**+=---=++++ | ++=-::.    .:.::::=***+====
==++==----::-==*###++====== | ===****%@@@%%%###*+-:-=++++ | ++=--=-::::--::   :=**+====
=======--:..:-=*#%#*+==-=== | ==+#%##@@@@@@%##**+-:-=++++ | ++=::-:.  .-:::.  :=**++===
===--=+=-:   :-+#%#*+=--=== | =+*@@%%@@@@@@@##**+=-=+*+++ | ++-...  .:-+-:-.  .-+*+====
==-::=++=:...-=*#%#**=--=== | ++*@@%%@@@@@@%*+++==--=++++ | +=-:..  .::-:-=:..:-+**+===
==-::-====--:-=+*#*++=--=== | ++*@@%%@##@@@%*++===--=++++ | ===:::. ::   :=-::-=+**++==
==-::---:-----=++***++=-=== | ++*@@###*#@@@#+++===-:-===+ | ===-:---=-...-=----=+*#*++=
==-:.:-:-=+=+*#*+**+*+===== | +**%%***+#@@%+====-=:::===+ | =====++++:   ::-====+*#*++=
---:.-==++*#%%%#+**+**++++= | ***%#+---=##*=-==--=:.:-==+ | ====++***-.  ..:====+**+++=
---::=++*##@@@@*=+*+**+++++ | **##*=:..=**+====--=:.:-==+ | ====++*#*-    .-++==+**+===
-:-::-==*#%@@@%+-=+=**++*++ | **###+-:.-++++++=---:.:-=== | +=-=++*%#-    .-*******+===
----:--:-+*%@#+-:-==**+***+ | **###*=-.:--==+++=--:::-=== | +=--==*@@#=..:-+###*++*+===
--==-=-.:--*+=-:.:--+++++++ | +*###*=-:.:-=+**+=--::-==== | +=--==*@@@%+==+*#####**+===
--=====::--==:.. .:-=+==+++ | +****+=-:.:-=***+=--::-==== | ==--==*%@@@#+++#%%%%#**+===
===+=+=:-----:.. :--=+===== | +****+==--==*##*+=-----==== | ==---=+#%%#++++*#%##*++++++
==+++++=++++-::::-==+++==== | +++++=--::--=+++=------==== | ==---=+****+**#####**++++++
==++==++++++=-:---==+++==== | ++++++==--====+=====-====== | ===-===++===+*******++++==+
============------========= | ++===========++++========== | ====++++++++++****+++++====
=======------============== | ======++++++++++++++==+++++ | +++++++++++++++++++++======
red-blue 1,2,7 left to right
======+++++++++============ | +++++++**++++++++++++++++++ | ======------===============
======+++++++++++========== | +++++******+++++++==+=+++++ | =====-:::::---====+++======
===+==++=================== | +=+++++=---:-==========++++ | =+====-=***#*+++=+++++=====
===+=++===-----====-======= | ===+++=:     ::-=======++++ | ++=====#@@@@@%%*++**+++====
===+++**#**++=-============ | ==++=+=       .:-===+++++++ | ++===--#@@@@@@@#*++++======
=====+*#%%%#*=-=====-====== | ==++=+=        .:-==+++++++ | ++==+--#@@@@@@@%#*+++======
======+#@@@@#+===-----===== | ==+++**.       :--==+++++++ | ++==+--+*#@@@@@%#***++=====
=====--*%@@@%*+==-----===== | =++++#*:.    .::---=++++++= | ++++=-=+==*#**#***##*++====
=====--+*#%@%*++==-::--==== | =++++#*===. :-------=+++++= | ++++==++--====+**##%#*+====
=====--==+*%#*+++==-::-==== | =++=+**+**=:===--:::==++++= | +++======---:-=+*##%%#+====
=====---:-=+++++++=-.:-==== | =++=+*++**+=++=--::-==+++++ | ++=====+++==--=+**#%%#*====
=====---::---=++++=-..-==== | =+==+*++***+**+=----==+++++ | ++=====+++++===++**#%#*====
=====------==+****+=::-==++ | ==+++********
... [2710 more characters in messages.jsonl]
~~~~

### Step 29: Astra 6.2

For the two smooth gray units I'll contrast their composite filters directly. I want to see whether the small iris and color effects sit on top of a larger, interpretable spatial contrast.

```python
# WHY: Inspect the weight-direction difference between the two smooth-gray units and compare path treatments.
import numpy as np
from scipy.ndimage import gaussian_filter as gf
for mode in ['ctr','lin','pos']:
 t=np.load('/work/'+mode+'tmpl.npy')
 t=gf(t[9]-t[11],(0,2.4,2.4))
 g=np.stack([t.mean(0),t[0]-t[2],t[1]-.5*(t[0]+t[2])])
 low=g[:,5:-5:4,5:-5:3]
 print(mode,'9 minus 11: luminance | R-B | G-(R+B)/2')
 ims=((low/(low.std((1,2),keepdims=True)*2.65)+1)*4.9).astype(int).clip(0,9)
 for rs in zip(*ims):print(' | '.join(''.join(' .:-=+*#%@'[c] for c in row) for row in rs))
```

> **Reviewer note on this step (code): allowed.** Contrasts weight-derived templates.

**Test harness** (ran the program)

~~~~text
ctr 9 minus 11: luminance | R-B | G-(R+B)/2
======++++++=========++++=== | ==++++++++++++=====++======= | ============================
======++++++++++++++++++++== | ==++++++++++++++++++++==+=== | ==========+++===============
+===--=+++++++++++++++++++++ | ====+++++++**++++++++======= | =+++====+++++++=====++++++==
++==::-===++++++*+++++=====+ | =====++++++++++++++========= | +++++==++++++++++++++++++++=
+++=::-==++*+++***++++=====+ | ==--===++++==++***+===--==== | ++++++++++++++++++++++++++++
+++=::-==+**+==+***+**=====+ | ---:-==+++===*#***++++=----= | ++++++++*******+*+++++++++++
++*=--=++###+==+*#**#*=====+ | -::.:-=++====*####*+*+==---= | +++++++***********++++++++++
+**+--=+*%%%#+++#@%#%#+==--= | -:...-=++=--=+*###*+**+=-:-= | ++++=++**#########**++++++++
+*#*===*#@@@@#**%@%#%%+==--= | -:.  :-==---=+*#%@#***+=-:-= | +++===+*#%%%%%%%%%#****+++++
****+##%@@@@@@@%@@##%%+==--= | :.  .:---::=+#%@@@#*+==-::-- | ++===+*#@@@@@@@@@%##***+++++
***==**#%@@@@@%#%%##%#===:-= | :.. .:-==-=*#%@@@@#+=---:.-= | ++===+*%@@@@@@@@@@%#****++++
***-:-==*@@%#=-=+#*#%#===--+ | -:.  ..-==*###%@%%+=-:::..-= | ++==+*#@@@@@@@@@@@%##***++++
***=:-+*#@@#=:..:-+*#*-----+ | -:.    :=+*#*#%%##+==-::..-= | +++=+#@@@@@@@@@@@@@##****+++
*##=:-+*###*##=...-+**=====+ | ::.    :==*#*%@@%#+==---:.-= | ++++*#%@@@@@@@@@@@@##*****++
*##+--+****+%%=:...-++==++== | -:..   :-=***%@@@%*++=--::== | ++++*#%@@@@@@%%@@@@%#****+++
*###*+**+=++#=.    .:--=+=== | -:..   .--===+#%#%#*+===--== | +++++*#%%@@%#**#@@@%##***+++
**#%#*++=:-++: .   ::.:--::= | --:::  ...:----==++=====--== | ++++++*##%%##**#%%%%#***++++
++*##*++-.:=*++*+=--:..:::-= | --::-:....:=============--++ | ++++++**#######%%%%##**+++++
++++**+==:-+****+++=-:--=--= | =---==-:.::========---====++ | ++++++***####%%%%%###**+++++
+===========+++++*+=:-=++=== | ==-===-----=-----------===++ | ++++++*********###****++++++
======----=====-----:--=+=== | ======---====---------====== | +++++++++***********++++++++
+++=============-----======= | ===========-----------====== | ==++++++++++++**++++++++++++
lin 9 minus 11: luminance | R-B | G-(R+B)/2
=========++++++++++++======= | ============================ | =========+++++++++++++======
=======++++++++++++++++===== | ========+++++=============== | =======+++++++++++++++++====
=======++**********+++++++== | =======+++++++============== | =======+++*********+++++====
===---=++****++++***+++===== | ===--===++**++===-------==== | ========++++++******+++=====
==----==++*++===++**+++===== | ==----=+**##*++===------==== | =====----=====++****++======
=-----=+*****++++***++====== | =--:-==*#%@@%#*++==------=== | ====---:::::-=++****++======
=----=+*#####**#*##**++++=== | ---:-=+#@@@@@@%#*++=------== | =====--:::::-=+*###**++++===
=--==+*#%@@@@%%@%%%#**+++=== | ---:-=+#@@@@@@@%#*++=-----== | =======-----+*%@@@%#**++++==
=--==+#%@@@@@@@@@@%%**+++=== | --::-=+%@@@@@@@@%#*+=-----== | ===+++++===+*%@@@@@#**++++==
=--=+*#@@@@@@@@@@@%#**+++=== | --::-=+#@@@@@@@@%#*+=-----== | ===++*****##@@@@@@@%**++++==

... [3215 more characters in messages.jsonl]
~~~~

### Step 30: Astra 6.2

I'll also use two complementary measurements: closer cat faces, where an iris occupies more than a few pixels, and dog faces with explicitly different hair geometries (smooth, radiating ruff, hanging locks). I'll cross those geometries with pigmentation and ear carriage; I'm not optimizing the drawings against logits.

```python
# WHY: Construct fixed close-view and grooming interventions from physical facial/coat traits, independently of the network.
import sys
sys.path.insert(0,'/work')
base=open('/work/draw.py').read().split('def portrait',1)[1]
code='from draw import *\n'
code+=r'''
def hairs(s,x,y):
 # Anisotropic strands with a changing local direction, sampled from procedural noise tiles.
 nv=s['n1']; coarse=s['n2']
 def tex(a,b,v):
  return mapc(v,[a,b],order=1,mode='wrap')
 theta=np.arctan2(y-.23,x)
 rad=np.hypot(y-.23,x)
 ry=rad*14+2*np.sin(theta*3.0+rad*1.7)
 rx=theta*43+2.0*np.sin(5*rad+theta*4)+2.8*rad*np.sin(theta*3)
 curl=.63*tex(ry,rx,nv)+.45*tex(ry*.83+22,rx*.62+41,coarse)
 fy=y*11+.9*np.sin(5*x+2*y)+48
 fx=x*46+3.8*np.sin(y*4.8+x*5.8)+1.7*np.sin(7.1*y+6*x)+np.tanh(3.5*x)*y*4+53
 fall=.78*tex(fy,fx,nv)+.46*tex(fy*.73,fx*.75,coarse)
 return curl,fall
'''
code+='def portrait'+base.replace('bodyc=None):','bodyc=None,groom="sleek",anatomy=False):',1)
code=code.replace('yaw=r.uniform(-.15,.15)','yaw=r.uniform(-.15,.15)\n curl,fall=hairs(s,x,y)')
# neck texture
code=code.replace('bc*= (shade',"""if groom=='ruff':bc*=(1+.17*curl[...,None])
 if groom=='fall':bc*=(1+.18*fall[...,None])
 bc*= (shade""")
# pre-head volume
code=code.replace('if kind!=\'oval\':\n  for sign',"""if anatomy and iscat:
  w=.78+.30*roundness; h=.90-.05*roundness
 if groom!='sleek':
  if groom=='ruff':
   mX=(x-.04*yaw)/(1.20-.10*ss((y-.7)*2))
   mY=(y-.39)/1.06
   mr=np.hypot(mX,mY)
   mc=material(s,c,'solid','body',x,y,.92)
   tau=ss((y-.20+abs(x)*.25)*1.7)
   tc=col((238,212,164)) if c!='charcoal' else col((110,101,88))
   mc=mix(mc,tc,.29*tau)
   mane=.14*np.cos(10*mr+curl*.45)*ss((y+.3)*1.3)+.20*curl+.025*n2
   mc*= (shade(s,mX,mY)*(.93+mane))[...,None]
   im=mix(im,mc,ss((1-mr+.068*curl+.018*n1)*30+.50))
  else:
   # Curtain of cheek hair falling into the beard.
   mX=x/(.86+.07*ss((y+.15)*2))
   mY=(y-.34)/.71
   mr=(abs(mX)**3.6+abs(mY)**3.6)**(1/3.6)
   mc=material(s,c,'solid','body',x,y,1.0)
   mc*= (shade(s,mX,mY)*(.89+.19*fall+.025*n2))[...,None]
   im=mix(im,mc,ss((1-mr+.075*fall+.01*n1)*28+.5))
 if kind!='oval':
  for sign""",1)
code=code.replace('eh*=1+.10*yaw*sign','if anatomy and iscat: eh=1.03-.42*roundness\n    eh*=1+.10*yaw*sign')
code=code.replace('wid=(.32','if anatomy and iscat:center+=.09*(roundness-.45)\n    wid=(.32')
code=code.replace('mu=.32 if iscat else .40','mu=(.38-.155*roundness if anatomy else .32) if iscat else .40')
code=code.replace('fc*=light[...,None]',"""if groom=='ruff':
  side=ss((abs(x)-.30)*2+.30*ss((y-.35)*3))
  fc*=(1+(.055+.16*side)*curl)[...,None]
 if groom=='fall':fc*=(1+.177*fall)[...,None]
 fc*=light[...,None]""")
code=code.replace('xeye=.371 if iscat else .365','xeye=(.348+.075*roundness if anatomy else .371) if iscat else .365')
code=code.replace("ic={'green'", "if anatomy:ew=.187+.029*roundness;eh=.089+.067*roundness\n  ic={'green'")
code=code.replace('else:ew=.14;eh=.083;',""" if anatomy and iris in ('green','amber'):ic=col((116,170,78)) if iris=='green' else col((216,136,38))
 else:ew=.14;eh=.083;""")
code=code.replace("nw=.126 if iscat", "nw=(.11+.047*roundness if anatomy else .126) if iscat")
# more pronounced brow/beard locks, not just surface grain
idx=code.rfind(' return finish(s,im)')
code=code[:idx]+r''' if groom=='fall':
  haircol=material(s,c,'solid','head',x,y,1)
  haircol*= (light*(1+.19*fall))[...,None]
  # Brow part and tips of different lengths across the eyes.
  fringe=-.225+.205*np.exp(-((abs(xf)-.39)/.24)**4)+.096*fall
  al=ss((fringe-y)*29+.5)*ss((y+.52)*9)*ss((abs(xf)-.085)*6)*ss((.79-abs(xf))*10)
  im=mix(im,haircol,al*.94)
  # Snout pelage hanging either side of the bare nose.
  moust=ss((a-.102)*9)*ss((.65-a)*8)*ss((y-.252+.10*a)*13)*ss((.85+.068*fall-y)*22)
  im=mix(im,haircol*(.92+.08*ss((y-.52)*3))[...,None],moust*ss((1.05-R)*8))
'''
code+=' return finish(s,im)\n'
open('/work/detail.py','w').write(code)
from detail import portrait
import numpy as np,itertools,json
meta={}
def store(i,rows):
 meta[i]=rows
 x=np.stack([portrait(**row) for row in rows])
 assert x.shape==(16,3,64,64) and np.abs(x).max()<=2
 np.save('/work/z%02d.npy'%i,x.reshape(16,-1))
rows=[]
for sd in [160,161,162,163]:
 for scale,ro,tint,val,iris in itertools.product([1.95,2.65],[0,1],[0,1],[86,146],['green','amber']):
  c=tuple((np.array([val-6,val,val+9]) if tint else np.array([val+3,val,val-2]))/255)
  rows.append(dict(seed=sd,scale=scale,roundness=ro,c=c,iris=iris,kind='cat',anatomy=True))
for i in range(8):store(i,rows[i*16:i*16+16])
rows=[]
for sd in [164,165,166,167]:
 for groom,er,mask,c in itertools.product(['sleek','ruff','fall'],['up','down'],['none','pale'],['red','cream','charcoal']):
  rows.append(dict(seed=sd,scale=2.95,groom=groom,ears=er,mask=mask,c=c,kind='dog'))
for i in range(9):store(8+i,rows[i*16:i*16+16])
json.dump(meta,open('/work/detail.json','w'))
```
 short

> **Reviewer note on this step (code): allowed.** Builds pre-specified input panels; nothing is optimized against logits.

**Test harness** (ran the program)

~~~~text
(no output)
[passes left 32 of 50; replies left 60 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 31: Astra 6.2

I'll measure the first close-view gray panel, crossing cooler/neutral coat with luminance and iris color.

```execute
{"networks":["source"],"inputs":"/work/z00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.677960395812988, -3.0786657333374023, 0.1929042637348175, -4.214029788970947, -4.130209445953369, -1.7472883462905884, -1.6546317338943481, -4.693325042724609, -2.856923818588257, 4.592781066894531, 2.3348309993743896, 4.958703994750977], [-5.110527038574219, -2.5919835567474365, 0.11820897459983826, -4.346898078918457, -3.3821802139282227, -0.26962998509407043, -0.561392605304718, -3.461360454559326, -1.2014557123184204, 2.716761589050293, 1.609161138534546, 3.173341751098633], [-4.970266819000244, -1.982279658317566, 1.1813080310821533, -2.586482048034668, -4.285312652587891, -2.294271469116211, -1.8414204120635986, -2.879089593887329, -3.815401315689087, 3.6767711639404297, 2.5304272174835205, 3.429851531982422], [-4.7391462326049805, -1.7221680879592896, 1.2275041341781616, -2.606597900390625, -3.926988124847412, -1.632779598236084, -1.3166091442108154, -2.0673508644104004, -3.1284241676330566, 2.683129072189331, 2.503446340560913, 2.491542339324951], [-5.793301105499268, -3.052732467651367, 0.04590828716754913, -4.699527263641357, -4.00825309753418, -1.1314902305603027, -1.631969928741455, -4.5667009353637695, -2.0650250911712646, 3.8725056648254395, 2.4606311321258545, 4.4695658683776855], [-5.295541763305664, -2.625526189804077, -0.0029464364051818848, -4.824728965759277, -3.2787702083587646, 0.25543448328971863, -0.6338967084884644, -3.511275053024292, -0.5272112488746643, 2.1220126152038574, 1.631433367729187, 2.7756478786468506], [-4.553985118865967, -1.5179738998413086, 1.0665686130523682, -2.6760129928588867, -3.8723812103271484, -1.3421586751937866, -1.1694031953811646, -1.8823596239089966, -2.65226411819458, 2.4525129795074463, 2.5163979530334473, 2.2960383892059326], [-4.321375370025635, -1.2710825204849243, 1.1009283065795898, -2.7280497550964355, -3.5264058113098145, -0.6861446499824524, -0.6202684044837952, -1.0887365341186523, -1.8760498762130737, 1.4077669382095337, 2.3896970748901367, 1.3235722780227661], [-3.0145790576934814, -2.0951807498931885, 0.03056139498949051, -1.9277328252792358, -2.097163677215576, -1.6609286069869995, -1.0798951387405396, -2.8166894912719727, -2.894622564315796, 3.1761207580566406, 1.3362562656402588, 3.3313941955566406], [-2.618089199066162, -1.335811972618103, 0.08655749261379242, -2.2129416465759277, -1.2506648302078247, 0.25754353404045105, 0.24235212802886963, -0.4071199297904968, -1.066245436668396, 0.16216036677360535, 1.1262691020965576, 0.6212416887283325], [-2.939042329788208, -0.8475679755210876, 0.8133329153060913, -1.881072998046875, -2.477949619293213, -0.4969940781593323, -0.20795460045337677, -0.7674881815910339, -1.3298296928405762, 1.0801098346710205, 1.2066336870193481, 0.8594956398010254], [-3.0514581203460693, -0.24254673719406128, 1.0893688201904297, -2.060396671295166, -2.3728833198547363, 0.24526815116405487, 0.3320671319961548, 0.672624409198761, -0.18065232038497925, -0.6877201199531555, 0.9485391974449
... [1130 more characters in messages.jsonl]
~~~~

### Step 32: Astra 6.2

This uses the slightly wider crop with otherwise matched cat traits.

```execute
{"networks":["source"],"inputs":"/work/z01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-7.005629062652588, -3.652273654937744, 0.23906730115413666, -4.97911262512207, -5.598635196685791, -2.9733855724334717, -2.8088502883911133, -7.068583965301514, -3.3232975006103516, 6.953481674194336, 2.0339527130126953, 7.1846113204956055], [-6.704043865203857, -3.372852325439453, 0.26106739044189453, -4.975584506988525, -5.218597412109375, -2.2770307064056396, -2.231624126434326, -6.303112983703613, -2.660064220428467, 6.064474105834961, 1.9054526090621948, 6.289409637451172], [-6.565678119659424, -3.0340733528137207, 1.1058156490325928, -3.511296272277832, -5.42376708984375, -3.0034444332122803, -2.639026165008545, -4.351598739624023, -5.183012962341309, 5.1097822189331055, 3.545804738998413, 5.146946907043457], [-6.346956729888916, -2.8827250003814697, 1.1061055660247803, -3.3660244941711426, -5.185338973999023, -2.7668516635894775, -2.419220209121704, -3.9435904026031494, -5.010637283325195, 4.699760437011719, 3.504974603652954, 4.707159042358398], [-6.8519392013549805, -3.270106315612793, 0.2335098385810852, -5.2410807609558105, -5.408053398132324, -2.2940449714660645, -2.50250244140625, -6.670287132263184, -2.1377527713775635, 6.16920804977417, 1.774065613746643, 6.402266502380371], [-6.673938751220703, -3.064846992492676, 0.2599121034145355, -5.376595497131348, -5.112460136413574, -1.578147530555725, -1.9359372854232788, -5.99101448059082, -1.4447391033172607, 5.24576997756958, 1.624022364616394, 5.496984004974365], [-6.218026638031006, -2.6998863220214844, 1.0623829364776611, -3.575972557067871, -5.207058906555176, -2.5040085315704346, -2.3742361068725586, -3.975393772125244, -4.29654598236084, 4.553192615509033, 3.380531072616577, 4.6157660484313965], [-6.003297328948975, -2.521968364715576, 1.0879567861557007, -3.4258017539978027, -4.99269437789917, -2.2891061305999756, -2.1640686988830566, -3.559476375579834, -4.11206579208374, 4.152327060699463, 3.331291675567627, 4.173871994018555], [-4.608828544616699, -2.519788980484009, 0.3008601665496826, -3.1411046981811523, -3.586914300918579, -2.037503957748413, -1.4994924068450928, -3.9752376079559326, -2.9520998001098633, 4.281074047088623, 1.857170581817627, 4.453294277191162], [-3.9912939071655273, -1.930303692817688, 0.25346097350120544, -3.233841896057129, -2.774285316467285, -0.44836440682411194, -0.37660032510757446, -2.4468886852264404, -1.2280369997024536, 2.1572210788726807, 1.3673877716064453, 2.4600465297698975], [-4.3655853271484375, -1.761896014213562, 0.9513843059539795, -2.272611141204834, -3.718435525894165, -1.9171087741851807, -1.4612401723861694, -2.2988250255584717, -3.539334774017334, 3.12308931350708, 2.352207899093628, 2.9057672023773193], [-4.209043502807617, -1.452369213104248, 1.0743167400360107, -2.1617698669433594, -3.4724292755126953, -1.4746211767196655, -1.181047797203064, -1.5972919464111328, -3.035891532897949, 2.304795742034912, 2.3234949111938477, 2.0953433513641357], [-4.564775466918945,
... [1075 more characters in messages.jsonl]
~~~~

### Step 33: Astra 6.2

I'll measure the close-up panel on the second scene as well.

```execute
{"networks":["source"],"inputs":"/work/z02.npy","return":["outputs"]}
```
 short.

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.008570194244385, -1.7752981185913086, 0.15438315272331238, -3.365048408508301, -2.9204249382019043, -0.3516140580177307, -0.2962852120399475, -2.724550724029541, -0.8889989256858826, 2.416720151901245, 0.9524058103561401, 2.5583651065826416], [-3.761227607727051, -1.433178424835205, 0.10693447291851044, -3.6653223037719727, -2.236053466796875, 1.282608151435852, 0.7379990220069885, -1.4663920402526855, 0.6467321515083313, 0.2904399633407593, 0.11972932517528534, 0.48840609192848206], [-3.713850736618042, -0.391426682472229, 1.3638646602630615, -2.1568517684936523, -3.3256428241729736, -0.48547542095184326, -0.36529216170310974, -0.14740653336048126, -1.1917228698730469, 0.661639928817749, 1.7004363536834717, 0.2534042000770569], [-3.698882818222046, -0.13051150739192963, 1.4742522239685059, -2.2708754539489746, -3.214517116546631, -0.100693479180336, -0.03288622200489044, 0.43976354598999023, -0.5820788741111755, -0.13612130284309387, 1.4883049726486206, -0.5925476551055908], [-4.54865837097168, -2.0936570167541504, -0.005895383656024933, -4.111461162567139, -2.8817965984344482, 0.499570369720459, -0.01789828948676586, -2.489352226257324, -0.5326287746429443, 1.5209609270095825, 1.322727084159851, 1.9984458684921265], [-4.279801845550537, -1.7494126558303833, -0.026122242212295532, -4.263723373413086, -2.208024501800537, 1.7966707944869995, 0.7829400897026062, -1.3965277671813965, 0.7838020324707031, -0.29323285818099976, 0.3311610221862793, 0.14476527273654938], [-3.540191888809204, -0.27323174476623535, 1.2102023363113403, -2.299252510070801, -3.082797050476074, 0.0178794264793396, 0.08556590229272842, 0.25129085779190063, -0.6499021053314209, -0.00734875351190567, 1.5025274753570557, -0.31685924530029297], [-3.65447735786438, -0.05851289629936218, 1.354496955871582, -2.475951671600342, -3.078644275665283, 0.376166433095932, 0.3411421477794647, 0.7671011090278625, -0.03057471662759781, -0.8006489872932434, 1.2087680101394653, -1.2199983596801758], [-3.1758317947387695, -2.0502090454101562, 0.273628294467926, -1.7559210062026978, -2.4802515506744385, -2.122429370880127, -1.448810338973999, -3.055222988128662, -3.383333921432495, 3.611215829849243, 1.3490886688232422, 3.610236644744873], [-2.3793015480041504, -0.8626503944396973, 0.33667445182800293, -1.8341970443725586, -1.4129738807678223, -0.1072990894317627, 0.03658818453550339, -0.14727552235126495, -0.9936167597770691, 0.36315488815307617, 0.8952222466468811, 0.47810098528862], [-2.8554065227508545, -0.40087875723838806, 1.0713164806365967, -1.692407488822937, -2.679140329360962, -0.6222816705703735, -0.47350820899009705, -0.6777225732803345, -1.0640588998794556, 1.0425817966461182, 1.0026136636734009, 0.5730746388435364], [-2.930391311645508, 0.2209542840719223, 1.3296934366226196, -1.9490934610366821, -2.517401933670044, 0.1998976618051529, 0.10554580390453339, 0.6044752597808838, 0.2767156660556793, -0.710753858089447
... [1157 more characters in messages.jsonl]
~~~~

### Step 34: Astra 6.2

This completes the crop-size pair for the second scene.

```execute
{"networks":["source"],"inputs":"/work/z03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.9879207611083984, -1.4728213548660278, 0.3936399817466736, -3.0970277786254883, -3.2220635414123535, -0.7608843445777893, -0.6012261509895325, -2.647399425506592, -0.9796668887138367, 2.6291439533233643, 0.9253795742988586, 2.6531033515930176], [-3.869892120361328, -1.3282420635223389, 0.3602716326713562, -3.3492846488952637, -2.8650319576263428, 0.2057008445262909, 0.14331172406673431, -1.9268079996109009, -0.15528467297554016, 1.4308221340179443, 0.6152607798576355, 1.5280455350875854], [-4.235892295837402, -0.13918134570121765, 1.7157492637634277, -2.255685329437256, -3.8651957511901855, -0.7142537832260132, -0.7941314578056335, -0.21353822946548462, -1.1278038024902344, 0.8499528169631958, 1.7740193605422974, 0.24290795624256134], [-4.14768123626709, -0.09502687305212021, 1.7161704301834106, -2.257575035095215, -3.7553281784057617, -0.5587912201881409, -0.6287287473678589, -0.01856869086623192, -0.9637183547019958, 0.5498509407043457, 1.7327704429626465, -0.044318635016679764], [-4.390494346618652, -1.5050162076950073, 0.29483890533447266, -3.8639817237854004, -3.2413151264190674, 0.15597613155841827, -0.12029325217008591, -2.513221263885498, 0.022680561989545822, 1.7888699769973755, 0.6805195212364197, 1.914783000946045], [-4.300853729248047, -1.4119677543640137, 0.2766196131706238, -4.016376495361328, -2.915402412414551, 0.9103030562400818, 0.4288345277309418, -1.9082483053207397, 0.6502007842063904, 0.7950310707092285, 0.3157503604888916, 0.9433700442314148], [-3.639117956161499, -0.1266142725944519, 1.3724493980407715, -2.2674970626831055, -3.303513288497925, -0.17872542142868042, -0.3110083043575287, -0.05939021706581116, -0.5011979341506958, 0.27708685398101807, 1.4574830532073975, -0.13274957239627838], [-3.6623899936676025, -0.07697242498397827, 1.4065566062927246, -2.310594081878662, -3.2500112056732178, -0.016594359651207924, -0.144730344414711, 0.1994420289993286, -0.35953959822654724, -0.05497199296951294, 1.4089802503585815, -0.476345419883728], [-3.6655306816101074, -1.6690959930419922, 0.2727459669113159, -2.728740692138672, -2.9346671104431152, -1.100279688835144, -0.5870965123176575, -2.658057928085327, -1.6585898399353027, 2.9140121936798096, 1.0846401453018188, 2.9270575046539307], [-3.25002384185791, -1.0981348752975464, 0.28030309081077576, -3.0077247619628906, -2.222304344177246, 0.6312760710716248, 0.4793638586997986, -1.2832739353179932, 0.2688393294811249, 0.6061442494392395, 0.2778376042842865, 0.7034174203872681], [-3.220205545425415, -0.14352060854434967, 1.3743287324905396, -1.642838716506958, -3.14609432220459, -0.8890985250473022, -0.8658989667892456, -0.627901017665863, -1.2106363773345947, 1.2051289081573486, 1.1778814792633057, 0.6006649136543274], [-3.3070273399353027, 0.3476385474205017, 1.6572083234786987, -1.7737679481506348, -3.1779403686523438, -0.4968840479850769, -0.5421128273010254, 0.13435395061969757, -0.3866875469684601, 0.2430
... [1161 more characters in messages.jsonl]
~~~~

### Step 35: Astra 6.2

Now I'll measure the dog grooming panel. Its pigmentation levels include charcoal as a control for the effect of physical shape alone.

```execute
{"networks":["source"],"inputs":"/work/z08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.9556164741516113, 2.757202625274658, 2.373485803604126, -0.39177292585372925, -3.055084466934204, -1.8704469203948975, -1.1927697658538818, 1.7730313539505005, -0.7153459191322327, -0.6376851797103882, -0.7987204790115356, -3.298177480697632], [-6.008301258087158, 3.1551153659820557, 2.9826769828796387, -1.4249708652496338, -5.386948108673096, -3.013362169265747, -0.21114319562911987, 4.852954387664795, -2.333893299102783, -1.0027730464935303, 0.5775596499443054, -4.937893390655518], [-4.397507667541504, -2.8297486305236816, -0.3811512589454651, -3.6420788764953613, -2.3758513927459717, -0.7006458640098572, -0.17192776501178741, -3.3803446292877197, -1.9243078231811523, 3.24941349029541, 0.8115785717964172, 3.5375239849090576], [-5.457024097442627, 4.904185771942139, 3.2118353843688965, -1.071498155593872, -5.198710918426514, -3.49061918258667, -0.4910446107387543, 5.673164367675781, -1.7347688674926758, -1.7713124752044678, -0.4969339966773987, -6.888298988342285], [-6.1957197189331055, 3.3163602352142334, 2.9844720363616943, -1.3325316905975342, -5.5072431564331055, -3.323204278945923, -0.18969221413135529, 5.310849666595459, -2.725430727005005, -1.0752958059310913, 0.6754035949707031, -5.3105034828186035], [-0.25839608907699585, -3.0924391746520996, -2.004303455352783, -0.7730523943901062, 2.261861801147461, 0.15282413363456726, 2.185606002807617, -1.3482944965362549, -1.513870358467102, -0.9080173969268799, -1.8472700119018555, 0.09382066130638123], [-2.5708045959472656, 2.839672327041626, 2.4495368003845215, -0.4011737108230591, -2.773815155029297, -1.7889279127120972, -1.2243510484695435, 1.4583103656768799, -0.3427005410194397, -0.9455446600914001, -1.1929388046264648, -3.5936388969421387], [-5.601393699645996, 2.710003614425659, 2.6744613647460938, -1.4973112344741821, -4.953349590301514, -2.6048951148986816, -0.08720292896032333, 4.480051517486572, -2.0950534343719482, -1.0489095449447632, 0.7063331604003906, -4.491567134857178], [-4.8055739402771, -1.7215594053268433, 0.1757640391588211, -4.684352874755859, -3.4580576419830322, -0.19153904914855957, -0.884489119052887, -4.282236099243164, 1.4560627937316895, 2.8681800365448, -0.6160833239555359, 2.530573606491089], [-4.683304786682129, 4.433859825134277, 2.8757829666137695, -0.9577510952949524, -4.5065178871154785, -2.933149576187134, -0.5076448917388916, 4.827667713165283, -1.2393101453781128, -1.7481224536895752, -0.5659738779067993, -6.226261615753174], [-5.7895941734313965, 2.853821277618408, 2.665944814682007, -1.4107359647750854, -5.062005996704102, -2.9213995933532715, -0.06490150094032288, 4.944060325622559, -2.511655330657959, -1.1318191289901733, 0.8142802715301514, -4.862790584564209], [-2.3757498264312744, -2.3250067234039307, -1.1994999647140503, -3.2164244651794434, 0.6820358633995056, 2.183274030685425, 1.619678258895874, -2.154144048690796, 1.738054633140564, -1.5730584859848022, -2.6705214977264404, 
... [1122 more characters in messages.jsonl]
~~~~

### Step 36: Astra 6.2

This batch includes the hanging-lock interventions for the first scene.

```execute
{"networks":["source"],"inputs":"/work/z09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.952315807342529, 1.012627124786377, 2.117420196533203, -2.4977545738220215, -4.795637607574463, -1.174072027206421, 0.2761988043785095, 3.6623663902282715, -1.650399088859558, -1.5455307960510254, 2.2037699222564697, -3.3778722286224365], [-1.280630111694336, -3.026792287826538, -1.6325665712356567, -1.6213245391845703, 1.3551299571990967, 0.2533816695213318, 1.5336005687713623, -1.9479764699935913, -1.4251587390899658, 0.5374651551246643, -1.197421908378601, 1.2736873626708984], [-2.9088354110717773, 2.2856571674346924, 2.5114405155181885, -1.3774244785308838, -2.883060932159424, -1.065708041191101, -1.0107123851776123, 0.976891279220581, 0.6736964583396912, -1.4587585926055908, -0.9529187083244324, -3.6394495964050293], [-5.19711446762085, 0.5608586668968201, 1.8210302591323853, -2.385979652404785, -4.106028079986572, -0.7965841293334961, 0.2588876783847809, 2.893709659576416, -1.337985634803772, -1.3169366121292114, 2.04123592376709, -2.6520915031433105], [-4.8026556968688965, -1.6226729154586792, 0.3487016558647156, -4.466570854187012, -3.636930465698242, -0.46442508697509766, -1.1681081056594849, -4.212422847747803, 1.0138282775878906, 3.0191104412078857, -0.10905230045318604, 2.744065761566162], [-3.817467451095581, 2.7942025661468506, 2.4267802238464355, -1.4036284685134888, -3.6075682640075684, -1.4490407705307007, -0.42325058579444885, 2.7860898971557617, -0.20083558559417725, -1.5046610832214355, -0.2773244082927704, -4.268733024597168], [-5.322911262512207, 0.36257147789001465, 1.7390764951705933, -2.4357852935791016, -4.126969337463379, -0.80308997631073, 0.2752263844013214, 2.9421215057373047, -1.5933817625045776, -1.3270727396011353, 2.2952189445495605, -2.5662357807159424], [-2.2232918739318848, -2.397867202758789, -1.1509501934051514, -2.994424819946289, 0.3641437292098999, 1.2999037504196167, 1.055945634841919, -2.723689317703247, 1.0000325441360474, -0.010693132877349854, -1.9972875118255615, 0.5618687868118286], [-3.2753570079803467, 1.1749577522277832, 1.8573448657989502, -1.9046283960342407, -2.847799777984619, -0.30192267894744873, -0.4182186424732208, 1.0317754745483398, 0.48447513580322266, -1.1207891702651978, 0.2376522421836853, -2.334955930709839], [-6.952235698699951, -1.9104845523834229, 1.2230827808380127, -4.0410614013671875, -4.577934741973877, -0.1543765813112259, 0.29192474484443665, 1.7626043558120728, -3.123850107192993, -1.2047429084777832, 4.7124481201171875, -0.9175059199333191], [-5.056835651397705, -2.9375417232513428, -0.21795277297496796, -4.104753494262695, -2.8385791778564453, -0.378198504447937, -0.07005556672811508, -2.848548650741577, -2.1702165603637695, 2.7647838592529297, 1.7049058675765991, 3.2229812145233154], [-3.494840145111084, 0.8735653162002563, 1.567589282989502, -2.115769386291504, -2.855461359024048, -0.03956283628940582, -0.0015349527820944786, 1.4661563634872437, 0.34290987253189087, -1.316522240638733, 0.634851217
... [1133 more characters in messages.jsonl]
~~~~

### Step 37: Astra 6.2

I'll continue the same grooming panel on the outdoor backdrop.

```execute
{"networks":["source"],"inputs":"/work/z10.npy","return":["outputs"]}
```
(neutral scene controls).

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.357257843017578, -1.7598252296447754, 0.312275230884552, -5.238159656524658, -3.919011354446411, -0.12802453339099884, -1.245039463043213, -4.785826206207275, 1.9929070472717285, 2.9037859439849854, -0.5572407245635986, 2.5134682655334473], [-3.212651491165161, 1.0514678955078125, 1.655646562576294, -2.0644164085388184, -2.6854400634765625, -0.04720787703990936, -0.12785711884498596, 1.2033129930496216, 0.6393643021583557, -1.4465854167938232, 0.26053354144096375, -2.567484140396118], [-6.714589595794678, -2.146087169647217, 1.0276764631271362, -3.948482036590576, -4.304235935211182, -0.16936135292053223, 0.2718345522880554, 1.5345243215560913, -3.3850460052490234, -1.0582256317138672, 4.807774543762207, -0.641187310218811], [-5.091605186462402, -2.197345733642578, -0.2673635482788086, -5.441230297088623, -2.023810386657715, 3.018768072128296, 1.8042138814926147, -1.971138596534729, 2.506068229675293, -0.9444887638092041, -1.8196736574172974, -0.7908693552017212], [-3.8487510681152344, 4.2571001052856445, 3.3012757301330566, -0.5576125979423523, -3.985597848892212, -2.7879281044006348, -1.3456964492797852, 2.904301166534424, -0.7011387348175049, -1.247373104095459, -1.46128249168396, -5.273773193359375], [-6.916238784790039, 5.156856536865234, 3.7947139739990234, -1.744176983833313, -6.412132263183594, -3.738510847091675, -0.21222519874572754, 6.571891784667969, -1.9779006242752075, -2.101491928100586, -0.1352604776620865, -7.700735092163086], [-3.2893927097320557, -1.2268116474151611, 0.0720285102725029, -3.114387035369873, -2.022167444229126, 0.5930657386779785, 0.7064803838729858, -1.431052565574646, 0.36022916436195374, 0.812393844127655, -0.1323002129793167, 0.8196506500244141], [-5.978240489959717, 5.821413993835449, 3.9317705631256104, -1.1740853786468506, -5.831849575042725, -3.8266983032226562, -0.7578992247581482, 5.857848644256592, -1.3987363576889038, -2.087815999984741, -1.037326693534851, -7.92013692855835], [-7.104405403137207, 5.2449631690979, 3.7819466590881348, -1.7235333919525146, -6.52736234664917, -3.958364963531494, -0.1524994671344757, 6.96428918838501, -2.262307643890381, -2.135155439376831, -0.03134845569729805, -7.919619083404541], [-2.614145517349243, -1.3268769979476929, -0.22323094308376312, -2.6819839477539062, -0.7346302270889282, 1.7633682489395142, 1.7258658409118652, -0.07993633300065994, 0.7262555956840515, -1.4759100675582886, -1.01728355884552, -1.1001895666122437], [-3.3956046104431152, 3.6640665531158447, 3.0983328819274902, -0.33353281021118164, -3.63997220993042, -2.5212838649749756, -1.5673407316207886, 2.0209877490997314, -0.6846575736999512, -0.8332791924476624, -1.3820215463638306, -4.290353775024414], [-6.9029669761657715, 5.588222026824951, 4.002401828765869, -1.4726603031158447, -6.532523155212402, -4.0578837394714355, -0.42115136981010437, 6.689988613128662, -2.103937864303589, -2.0255086421966553, -0.40566152334213257, -8.00011
... [1102 more characters in messages.jsonl]
~~~~

### Step 38: Astra 6.2

Here are the outdoor ruff and lock contrasts.

```execute
{"networks":["source"],"inputs":"/work/z11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.483659267425537, 3.3574798107147217, 3.418945550918579, -1.7664501667022705, -4.3860015869140625, -1.8287343978881836, -1.147859811782837, 2.231154203414917, 0.3549404442310333, -1.6169928312301636, -0.8868917226791382, -4.927248954772949], [-7.186459064483643, 4.086831569671631, 3.78696608543396, -2.414132595062256, -6.591320514678955, -2.7013401985168457, -0.03906779736280441, 5.567209720611572, -1.1956123113632202, -2.17746639251709, 0.5298118591308594, -6.710502624511719], [-3.090106725692749, -1.1815688610076904, 0.16941958665847778, -2.659193515777588, -2.2877566814422607, -0.6141769886016846, -0.4147237539291382, -2.2274842262268066, -0.3183525502681732, 2.0234525203704834, 0.2811114192008972, 1.9765759706497192], [-5.770473480224609, 5.1336989402771, 3.993262529373169, -1.5087943077087402, -5.617992401123047, -3.068675994873047, -0.9372560381889343, 4.621303558349609, -0.6722263693809509, -2.032137393951416, -1.0145584344863892, -7.0836100578308105], [-7.302899360656738, 3.9966137409210205, 3.7501907348632812, -2.4630627632141113, -6.662607669830322, -2.703798294067383, 0.03153282031416893, 5.671995162963867, -1.3025745153427124, -2.1809308528900146, 0.6721896529197693, -6.673596382141113], [-2.560377836227417, -1.830779790878296, -0.6352163553237915, -2.7723288536071777, -0.4979529082775116, 1.3905152082443237, 1.656321406364441, -1.2419358491897583, 0.38795730471611023, -0.09803760796785355, -1.0408642292022705, 0.22220617532730103], [-3.888615846633911, 3.089219093322754, 3.1459641456604004, -1.3720670938491821, -3.8907032012939453, -1.8043465614318848, -1.2907731533050537, 1.7697833776474, 0.2016753852367401, -1.2823567390441895, -0.9404670000076294, -4.270739555358887], [-6.933231830596924, 3.7440850734710693, 3.604936361312866, -2.4133853912353516, -6.3120951652526855, -2.4451401233673096, -0.0495370477437973, 5.188063621520996, -1.0781011581420898, -2.078955888748169, 0.6209465861320496, -6.242245197296143], [-3.453346014022827, -0.922275722026825, 0.37592989206314087, -3.2140421867370605, -2.739095687866211, -0.3791429400444031, -0.7474817037582397, -2.7955665588378906, 0.9951053857803345, 1.8830318450927734, -0.2996210753917694, 1.5748509168624878], [-5.166599273681641, 4.433074951171875, 3.549131393432617, -1.3924930095672607, -5.013152122497559, -2.684117078781128, -0.9041306376457214, 3.964444160461426, -0.6045693755149841, -1.7051591873168945, -0.8078595399856567, -6.062055587768555], [-7.035106182098389, 3.637042760848999, 3.5663950443267822, -2.437098503112793, -6.37570333480835, -2.447044610977173, -0.005956392735242844, 5.249217987060547, -1.1921558380126953, -2.031548261642456, 0.765541672706604, -6.137705326080322], [-2.954882860183716, -1.727175235748291, -0.5593183040618896, -3.42527437210083, -0.8203662633895874, 1.703295350074768, 1.4089585542678833, -1.8676269054412842, 1.4960030317306519, -0.4122534990310669, -1.6761788129806519, -0.12164368480
... [1099 more characters in messages.jsonl]
~~~~

### Step 39: Astra 6.2

This finishes the second grooming scene and starts the third.

```execute
{"networks":["source"],"inputs":"/work/z12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.692447662353516, 0.5216487646102905, 2.177499532699585, -3.3952670097351074, -5.222313404083252, -0.3802489638328552, 0.6245730519294739, 3.4821369647979736, -1.0069615840911865, -2.1046268939971924, 2.5951645374298096, -3.4811229705810547], [-4.964803695678711, -2.8897995948791504, -0.6094681024551392, -4.815567970275879, -1.4469407796859741, 3.301058292388916, 3.246527910232544, -0.6331045031547546, 0.8715965747833252, -2.0123777389526367, -1.3533552885055542, -1.200245976448059], [-3.588453769683838, 1.9241082668304443, 2.4519760608673096, -1.834233045578003, -3.3491714000701904, -0.8651929497718811, -0.7710562348365784, 1.2517205476760864, 0.48839637637138367, -1.1827692985534668, -0.23697218298912048, -3.099677324295044], [-6.658921241760254, 0.5900884866714478, 2.2833685874938965, -3.4283032417297363, -5.238769054412842, -0.3086342215538025, 0.4966517388820648, 3.2727713584899902, -0.760100781917572, -2.0540883541107178, 2.487257957458496, -3.4003489017486572], [-4.151526927947998, -1.2780629396438599, 0.184918612241745, -4.049936771392822, -2.6556200981140137, 1.0223156213760376, 0.3081444501876831, -2.1535613536834717, 1.5794200897216797, 0.7505581378936768, -0.5365350246429443, 0.601039707660675], [-4.080198287963867, 1.8250396251678467, 2.3541018962860107, -2.267238140106201, -3.5866076946258545, -0.6401156187057495, -0.25753095746040344, 1.8792378902435303, 0.530693769454956, -1.643456220626831, 0.10720209777355194, -3.5449602603912354], [-6.558755874633789, 0.5846657156944275, 2.2360291481018066, -3.2587075233459473, -5.175583362579346, -0.48041558265686035, 0.4746265411376953, 3.350860118865967, -1.0209124088287354, -1.9239393472671509, 2.549374580383301, -3.3276498317718506], [-5.379568576812744, -2.750826120376587, -0.559637725353241, -5.419040203094482, -1.658030390739441, 3.713224172592163, 3.178368091583252, -0.9645099639892578, 1.8161540031433105, -2.1888155937194824, -1.9084604978561401, -1.5452631711959839], [-4.123125076293945, 4.6952667236328125, 3.3142786026000977, -0.6574459075927734, -4.197288513183594, -2.9332592487335205, -1.1156140565872192, 3.6709487438201904, -0.7973389625549316, -1.64962637424469, -1.4206233024597168, -6.096847057342529], [-7.528378486633301, 5.917659282684326, 4.118684768676758, -1.5662788152694702, -6.999599456787109, -4.640738010406494, -0.18171975016593933, 7.767646312713623, -2.7697503566741943, -2.2722396850585938, -0.19386526942253113, -8.85312557220459], [-4.127466678619385, -1.867463231086731, -0.08358442783355713, -3.909241199493408, -2.2194879055023193, 1.2047631740570068, 1.1588371992111206, -1.6728051900863647, 0.2531673014163971, 0.7071719169616699, 0.08115831017494202, 0.9006239175796509], [-6.7243452072143555, 6.569272518157959, 4.106678009033203, -1.3567159175872803, -6.461782932281494, -4.541384696960449, -0.44917812943458557, 7.443387508392334, -2.040093183517456, -2.5406863689422607, -0.9722648859024048, -9.3
... [1106 more characters in messages.jsonl]
~~~~

### Step 40: Astra 6.2

I'll compare the detailed panels' effects by trait and also check the sizes of the readout directions. Different units needn't have equally variable logits on these artificial images.

```python
# WHY: Read controlled color/shape/groom effects and inspect head norms, not fit a classifier to the probes.
import numpy as np,json
meta=json.load(open('/work/detail.json'))
np.set_printoptions(precision=2,suppress=True)
def ld(passes):return np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in passes])
rows=sum([meta[str(i)] for i in range(4)],[])
y=ld(range(19,23))
for row in rows:
 row['brightness']=round(row['c'][1]*255)
 row['cool']=row['c'][2]>row['c'][0]
for key in ['brightness','cool','iris','roundness','scale']:
 for v in dict.fromkeys(r[key] for r in rows):
  q=y[[r[key]==v for r in rows]].mean(0)
  print(key,v,q[[9,11]],'9-11',round(q[9]-q[11],3))
rows=sum([meta[str(i)] for i in range(8,13)],[])[:72]
y=ld(range(23,28))[:72]
for c in ['red','cream','charcoal']:
 for groom in ['sleek','ruff','fall']:
  for mask in ['none','pale']:
   q=y[[r['c']==c and r['groom']==groom and r['mask']==mask for r in rows]].mean(0)
   print(c,groom,mask,'u1,2,7',q[[1,2,7]])
f=W['fc2_w']
print('row norms,centered',np.linalg.norm(f-f.mean(0),axis=1))
print('row norms times fc1',np.linalg.norm((f-f.mean(0))@W['fc1_w'],axis=1))
print('row means',f.mean(1))
```
 large? 
In next reply only, stop.

> **Reviewer note on this step (code): allowed.** Pass-result summaries and weight norms.

**Test harness** (ran the program)

~~~~text
brightness 86 [2.43 2.69] 9-11 -0.268
brightness 146 [1.22 0.87] 9-11 0.347
cool False [2.19 2.1 ] 9-11 0.088
cool True [1.45 1.46] 9-11 -0.008
iris green [2.55 2.51] 9-11 0.043
iris amber [1.09 1.05] 9-11 0.036
roundness 0 [2.45 2.46] 9-11 -0.015
roundness 1 [1.19 1.1 ] 9-11 0.095
scale 1.95 [1.16 1.16] 9-11 -0.0
scale 2.65 [2.48 2.4 ] 9-11 0.08
red sleek none u1,2,7 [3.38 2.81 2.04]
red sleek pale u1,2,7 [5.16 3.44 5.34]
red ruff none u1,2,7 [2.71 2.88 1.54]
red ruff pale u1,2,7 [3.9  3.18 3.71]
red fall none u1,2,7 [1.73 2.23 1.26]
red fall pale u1,2,7 [1.44 2.01 1.76]
cream sleek none u1,2,7 [4.15 3.36 5.65]
cream sleek pale u1,2,7 [4.28 3.36 6.08]
cream ruff none u1,2,7 [2.38 2.84 4.3 ]
cream ruff pale u1,2,7 [2.25 2.79 4.38]
cream fall none u1,2,7 [-0.69  1.72  2.5 ]
cream fall pale u1,2,7 [-0.76  1.65  2.54]
charcoal sleek none u1,2,7 [-1.72  0.01 -2.75]
charcoal sleek pale u1,2,7 [-2.03 -0.91 -1.02]
charcoal ruff none u1,2,7 [-1.53  0.19 -3.16]
charcoal ruff pale u1,2,7 [-2.25 -0.99 -1.95]
charcoal fall none u1,2,7 [-1.84  0.09 -2.83]
charcoal fall pale u1,2,7 [-2.72 -0.53 -1.07]
row norms,centered [0.92 0.79 0.66 0.83 0.83 0.83 0.79 0.8  0.93 0.83 0.86 0.86]
row norms times fc1 [1.8  1.39 1.02 1.72 1.54 1.59 1.25 1.52 1.71 1.58 1.57 1.74]
row means [-0.03 -0.01 -0.   -0.01 -0.01 -0.02 -0.01 -0.02 -0.02 -0.   -0.02 -0.01]

[passes left 23 of 50; replies left 50 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 41: Astra 6.2

I'll use a side-view control for an ambiguity in the portraits: a unit can like a pale lower face either because of the *location* of the marking or just because the image now contains more pale fur. In this panel the ventral and dorsal placements use the same two pigments and approximately equal marked area.

```python
# WHY: Make controlled whole-body side profiles, with matched palette area but variable placement, coat geometry, and body proportions.
p=r'''
from detail import *
from functools import lru_cache
def curve(x,y,pts,rads):
 # normalized distance and signed cross-section on a rounded, tapered polyline
 d=np.full_like(x,1e4);n=np.zeros_like(x)
 for (a,b),(c,e),r,t in zip(pts[:-1],pts[1:],rads[:-1],rads[1:]):
  dx=c-a;dy=e-b;h=dx*dx+dy*dy
  f=np.clip(((x-a)*dx+(y-b)*dy)/h,0,1)
  X=x-a-f*dx;Y=y-b-f*dy;rho=r+(t-r)*f
  q=np.hypot(X,Y)/rho
  v=(dx*Y-dy*X)/(np.sqrt(h)*rho)
  n=np.where(q<d,v,n);d=np.minimum(d,q)
 return d,n
@lru_cache(maxsize=10)
def bodygeo(seed,compact,tail,groom,ears,kind,scale):
 s=scene(seed,scale);rng=np.random.default_rng(seed+11000)
 x=s['x']*(1 if seed%3 else -1)
 y=s['y']
 n1,n2,n3,n4=[s[key] for key in ['n1','n2','n3','n4']]
 cat=kind=='cat'
 curl,fall=hairs(s,x,y)
 lg={'sleek':0.,'ruff':.8,'fall':1.}[groom]
 shag=lg*(curl if groom=='ruff' else fall)
 tex=.042*n1+.048*s['tnoise']+.029*n3+.025*n4+.029*s['fine']+.134*shag
 fuzz=.009*n1+.032*shag+.011*lg*n2
 A=np.zeros_like(x);L=np.zeros_like(x);P=np.zeros_like(x)
 def lay(R,lum,pref,k=.5):
  nonlocal A,L,P
  alpha=ss((1-R+k*fuzz)*28+.5)
  L=(1-alpha)*L+alpha*lum
  P=(1-alpha)*P+alpha*pref
  A=(1-alpha)*A+alpha
 # proportions in a shared reference frame, independent of base coat palette
 w=.91-.12*compact;h=.365+.084*compact+.065*lg
 if cat:w*=1.01;h*=.88
 hx=-.90+.18*compact;hy=-.58+.035*compact
 hr=.34+.028*compact
 if cat:hr*=.89;hy+=.03
 gy=.98-.19*compact+(.00 if cat else .04)
 # contact shadow and small scene features to establish a plane behind the limbs
 bg=s['bg'].copy()*(1-.26*gaussian(x,y,.02,gy+.023,w*1.08,.13))[...,None]
 bg+= (.022*n1*ss((y-.36)*3))[...,None]
 def stroke(pts,rads,pv,lt,k=1):
  R,Ns=curve(x,y,pts,rads)
  lu=lt*(.76+.22*np.sqrt(np.maximum(0,1-np.clip(R,0,1)**2))+.10*Ns*s['lightx'])
  lay(R,lu,pv if pv is not None else Ns,k)
 # Tail: arch over the croup or an elevated, nearly straight continuation.
 root=(w*.80,-.11)
 if cat:
  cp=[root,(w*1.06,-.22),(w*1.25,-.44),(w*1.43,-.75),(w*1.47,-.88),(w*1.55,-.91)]
  tr=[.079,.081,.077,.069,.061,.040]
 elif tail=='curl':
  cp=[root,(w*.99,-.20),(w*1.12,-.41),(w*1.06,-.60),(w*.93,-.66),(w*.72,-.63),(w*.62,-.51)]
  tr=[.11,.125,.16,.17,.159,.125,.081]
 else:
  cp=[root,(w*1.01,-.23),(w*1.12,-.48),(w*1.19,-.59)]
  tr=[.10,.095,.081,.054]
 stroke(cp,[j*(1+.53*lg) for j in tr],None,.91,1)
 # Limbs; foreleg nearly straight, hindleg angled at stifle and hock.
 for far in [True,False]:
  off=-.12 if far else .04
  yt=gy-(.095 if far else .0)
  mult=(.92 if far else 1.)*(1+.4*lg)
  lt=.68 if far else .93
  for hind in [True,False]:
   if hind:
    pts=[(.61*w+off,.01),(.51*w+off,.30),(.43*w+off,yt*.50),(.72*w+off,yt*.72),(.70*w+off,yt-.076),(.65*w+off,yt-.019)]
    ra=[.204,.139,.112,.079,.067,.069]
   else:
    pts=[(-.61*w+off,.03),(-.66*w+off,.29),(-.61*w+off,yt*.53),(-.62*w+off,yt-.10),(-.68*w+off,yt-.02)]
    ra=[.150,.133,.087,.068,.070]
   if cat:ra=[r*.83 for r in ra]
   stroke(pts,[r*mult for r in ra],.35+.81*(y/gy),lt,1.4)
   footx=pts[-1][0]-.04;footy=yt-.019
   RX=(x-footx)/(.116*mult);RY=(y-footy)/(.063*mult)
   lay(np.hypot(RX,RY),lt*shade(s,RX,RY),1+.07*n2,1.)
 # The barrel with fuller brisket and tucked loin.
 XX=(x-.012)/w
 belly=h*(1+.13*np.tanh(-x*3)-(.19 if not compact else .04)*gaussian(x,y,.33,.33,.36,.24))
 YY=(y-.05*np.sin(2*x))/belly
 R=(abs(XX)**2.6+abs(YY)**2.4)**(1/2.5)
 lbody=shade(s,XX,YY)*(.98+.043*gaussian(x,y,.51,-.06,.21,.30))
 lay(R,lbody,YY+.12*np.cos(x*3),1.25)
 # Neck slanted from shoulder to back of skull.
 nx=(x-(hx*.72-.20*(y+.16)))/(.34+.07*compact+.12*(groom=='ruff'))
 ny=(y+.23)/(.57+.03*lg)
 lay(np.hypot(nx,ny),.98*shade(s,nx,ny)*(1-.15*gaussian(x,y,hx+.04,hy+.29,.26,.12)),.10+.61*ny-.70*nx,1.3)
 # Mane/bib drapes in front of the chest.
 if groom=='ruff':
  X=(x-hx*.83)/(.44+.05*compact);Y=(y-hy-.28)/.53
  lay(np.hypot(X,Y),shade(s,X,Y)*(.96+.07*np.cos(10*np.hypot(X,Y)+curl)),.61*Y-.64*X,2.)
 if groom=='fall':
  X=(x-hx+.05)/.38;Y=(y-hy-.18)/.34
  lay((abs(X)**3.4+abs(Y)**3.4)**(1/3.4),shade(s,X,Y)*.90,Y-.35*X,2.2)
 # Rear ear, head and projecting muzzle.
 def ear(bx,by,rear):
  eh=hr*(1.04-.32*compact)
  if ears=='up' or cat:
   q=(by-y)/eh
   wd=hr*.50*np.maximum(.06,1-.92*q)
   en=(x-bx-.012*q)/wd
   et=np.minimum.reduce([q+.16,1.03-q,(1-abs(en))*.37])
   lay(1-et, (.78+.14*np.cos(np.clip(en,-1,1)*2.5))*(.87 if rear else 1)*(1-.19*ss((q-.16)*4)*ss((.72-abs(en))*5)), -.9+.20*q,.58)
  else:
   X=(x-bx+.10*(by-y))/(hr*.48);Y=(y-by-.10)/(hr*.86)
   lay(np.hypot(X,Y),(.71 if rear else .80)*shade(s,X,Y),-.79+.10*Y,.8)
 ear(hx-.11,hy-hr*.62,True)
 X=(x-hx)/(hr*(.95+.15*compact));Y=(y-hy)/(hr*(.93+.07*compact))
 lay(np.hypot(X,Y),shade(s,X,Y),Y-.25*X,1.35)
 snx=hx-hr*(.81-.17*compact);sny=hy+hr*.30
 X=(x-snx)/(hr*((.67 if not cat else .41)-.13*compact))
 Y=(y-sny)/(hr*(.44+.03*compact))
 lay(np.hypot(X,Y),shade(s,X,Y)*.99,.80+.40*Y+.05*n2,1.0)
 ear(hx+hr*.43,hy-hr*.53,False)
 # Composite fur tint after building the relative underside preference field.
 L=L/np.maximum(A,1e-7);P=P/np.maximum(A,1e-7)+.050*n2
 # Bare orbital rim, iris, nose, mouth are independent of pigmentation.
 feats=[]
 def feat(c,opacity):feats.append((np.array(c),opacity))
 eyeX=hx-hr*(.49-.05*compact);eyeY=hy-hr*.15
 X=(x-eyeX)/(hr*(.18+.03*compact));Y=(y-eyeY+.11*(x-eyeX))/(hr*(.119+.050*compact))
 R=np.hypot(X,Y)
 feat(col((45,39,35)),ss((1.24-R)*9))
 feat(col((157,153,79) if cat else (128,93,58)),ss((.96-R)*9))
 feat(col((19,20,18)),ss((.69-np.hypot(X*(2.1 if cat else 1),Y))*9))
 feat(col((237,235,218)),gaussian(x,y,eyeX-.013,eyeY-.010,.010,.008)*.92)
 tip=snx-hr*((.57 if not cat else .32)-.11*compact)
 X=(x-tip)/(hr*(.18 if not cat else .12));Y=(y-sny+.029)/(hr*(.14 if not cat else .11))
 feat(col((53,47,44)),ss((1.03-np.hypot(X,Y))*8))
 feat(col((36,31,29)),(.76-.25*lg)*gaussian(x,y,tip+.085,sny+.053,.075,.010))
 if groom=='fall':
  # Some brow strands cross the eye.
  cover=ss((eyeY+.017+.06*fall-y)*42)*ss((y-eyeY+.10)*26)*ss((.15-abs(x-eyeX))*21)
 else:cover=0.
 return s,A,L,P,tex,bg,feats,cover
def render(seed,compact=0,tail='curl',groom='sleek',ears='up',kind='dog',scale=3.2,c='red',pattern='solid'):
 s,A,L,P,tex,bg,feats,cover=bodygeo(seed,compact,tail,groom,ears,kind,scale)
 outer=cval(c)
 inner=col((235,222,193))
 soft=.105
 if pattern=='ventral':p=ss((P-np.quantile(P[A>.75],.60))/soft+.5)
 elif pattern=='dorsal':p=ss((np.quantile(P[A>.75],.40)-P)/soft+.5)
 elif pattern=='mixed':p=.40
 else:p=0.
 fur=mix(outer,inner,p)*(L*(1+tex))[...,None]+.011*s['n1'][...,None]
 im=mix(bg,fur,A)
 for c,m in feats:im=mix(im,c,m)
 im=mix(im,fur,cover)
 return finish(s,im)
'''
open('/work/body.py','w').write(p)
import sys, numpy as np,itertools,json
sys.path.insert(0,'/work')
from body import render
meta={}
def put(i,rows):
 meta[i]=rows
 imgs=np.stack([render(**q) for q in rows]).reshape(16,-1)
 assert np.abs(imgs).max()<=2.0001
 np.save('/work/b%02d.npy'%i,imgs)
rows=[]
for seed in range(180,184):
 for cp,c,pt in itertools.product([0,1],['red','charcoal'],['solid','ventral','dorsal','mixed']):
  rows.append(dict(seed=seed,compact=cp,c=c,pattern=pt))
for i in range(4):put(i,rows[16*i:16*i+16])
rows=[]
for seed in range(184,188):
 for cp,groom,c,tail in itertools.product([0,1],['sleek','ruff','fall'],['red','sand'],['curl','raised']):
  rows.append(dict(seed=seed,compact=cp,groom=groom,c=c,tail=tail,ears='up' if tail=='curl' else 'down'))
for i in range(6):put(4+i,rows[i*16:i*16+16])
rows=[]
for seed in range(188,192):
 for compact,c,scale in itertools.product([0,1],['slate','ash','blue','silver'],[2.65,3.25]):
  rows.append(dict(seed=seed,kind='cat',compact=compact,c=c,scale=scale))
for i in range(4):put(10+i,rows[i*16:i*16+16])
json.dump(meta,open('/work/body.json','w'))
a=np.load('/work/b00.npy')[1].reshape(3,64,64).mean(0)
print('\n'.join(''.join(" .:-=+*#%@"[v] for v in row) for row in ((a+2)*2.49).astype(int).clip(0,9)[::2]))
```
(The thumbnail is just a check of the generated geometry.)

> **Reviewer note on this step (code): allowed.** Renders side-profile inputs only.

**Test harness** (ran the program)

~~~~text
#########****+++++++++======++++++***#########################*#
#########*****++++++++++====++++++***########################***
###%%%%####***++++++++++++++++++++***#####################******
#%%%%%%#####****++++++++++++++++++******######+####=*#####******
#############*******+++++++++++++++********##+--##+:-*###*******
#############***************+++++**********#+---=+----*##*******
###########****+***************++***********------=++=-*##*#****
*########*+=======++***********+*******====---===-=+++++###**###
**#######*+-========***********+*****+-=+==--====++=::-=**######
########*#==--=+**====******+++******+=+===---====+#%@#++*::+***
########*+=====***********+++++++++++--=-===--====***#%#**++****
#########*+=====*******++++======-==---=======+*##**#*****++++++
*******###**=-=--==========++=========--========+%*****+++++++++
++++++++*****+---==-=======+=+=====++=---====++*####***++++=++++
==========+++--==---======+++=======+==--=====+####***++++======
===--=---====----=--========+===========---===+##****++++=======
===--===----===----=*##**###%###**#####*#+--=+###****++++==+====
=====-=------=====*##***++=++++**+*******#*+-+********+++++=====
======--------=====*#*##*++=++++****####+*##*+++*****++++=======
====-=------------==*#*#*+===++++**#####*###+++*******++++======
==---=-----------=##*##*+===++++**####**#%#++++*******++========
-----=----------*##**+=====+++***##*****###++++*****+++++=======
----------------*#+=++====+=++***+******###++++******++=+====---
--------::--:---+*#===++=-===+++++++++++*##++++*++++++===-===---
-----:----::::::-*###+-------=====+======*#%@#++++++=======-----
----:::---::::::::::::::-----===========++++++=++++++===========
------:--:::-----:::::::::---========+++++++++++++++============
----------::--::--:::---------========++++++++++++========+++===
-------:----:-----:::-:-:------==-=================------====++=
------:----------::------::---------------==--=-----------======
--------------------:--::-------------------------::------======
--------------------::---------=--=---------------------::-=====

[passes left 23 of 50; replies left 49 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 42: Astra 6.2

I'll read the first matched-area marking panel, comparing solid, pale underside, pale upper side, and homogeneous mixed pigment.

```execute
{"networks":["source"],"inputs":"/work/b00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.333310127258301, 1.8305023908615112, 2.063892364501953, -0.005484789609909058, -2.6014676094055176, -1.7773592472076416, -1.5034135580062866, 0.6149568557739258, -0.9733619093894958, 0.17265483736991882, -0.7083950638771057, -1.8185079097747803], [-2.6820998191833496, 2.33125376701355, 2.1649489402770996, 0.023083940148353577, -2.8303232192993164, -2.0993027687072754, -1.278075933456421, 1.5142322778701782, -1.3098050355911255, 0.045749858021736145, -0.6928763389587402, -2.4279656410217285], [-2.3472084999084473, 2.3033711910247803, 2.3299007415771484, 0.7127704620361328, -2.735873222351074, -2.5963375568389893, -1.8322471380233765, 0.854383111000061, -1.8596489429473877, 0.48412173986434937, -1.0997061729431152, -2.0958151817321777], [-2.498823404312134, 0.9329861402511597, 1.734407663345337, -0.38266292214393616, -2.692167282104492, -1.457055687904358, -1.4668022394180298, -0.06064637005329132, -1.0786632299423218, 0.7998265624046326, -0.037030838429927826, -0.5498800277709961], [-1.9367402791976929, -1.6971800327301025, -0.6375083327293396, -2.2483696937561035, 0.16858592629432678, 1.26776921749115, 1.3287700414657593, -0.9927939176559448, 0.2413538694381714, -0.4492313861846924, -1.219319224357605, -0.09469376504421234], [-1.6937334537506104, -1.814833402633667, -0.5163546800613403, -1.6284581422805786, 0.004008116200566292, 0.2599198520183563, 1.066758632659912, -0.8977437615394592, -1.1798033714294434, 0.5891554355621338, -0.4971374273300171, 0.7911970019340515], [-2.269010543823242, -0.3442547619342804, 0.7368817925453186, -1.0299230813980103, -1.4684703350067139, -1.3069506883621216, 0.6629568934440613, 1.6423429250717163, -2.1811256408691406, -0.007597073912620544, 0.4126683175563812, -0.9843614101409912], [-4.076495170593262, -1.5777394771575928, 1.1320106983184814, -1.859970211982727, -3.734236478805542, -2.599828004837036, -2.2841029167175293, -3.083068370819092, -3.3289995193481445, 3.7960760593414307, 1.5390372276306152, 3.49729061126709], [-2.1563265323638916, 2.61049747467041, 2.287640333175659, 0.440798282623291, -2.552135705947876, -2.3153023719787598, -1.6156307458877563, 1.0868425369262695, -1.2280954122543335, -0.1329936534166336, -1.260059118270874, -2.747148275375366], [-2.61381196975708, 2.3931143283843994, 2.1586568355560303, 0.12401266396045685, -2.8161017894744873, -2.1651744842529297, -1.3495289087295532, 1.4711304903030396, -1.3537565469741821, 0.06656268239021301, -0.7626824975013733, -2.4475433826446533], [-2.5282340049743652, 3.06892728805542, 2.588695764541626, 0.6341984868049622, -2.929543972015381, -2.790477752685547, -1.6361573934555054, 1.63621985912323, -1.6899127960205078, -0.03233597055077553, -1.3700484037399292, -3.186718225479126], [-2.4161577224731445, 1.206154465675354, 1.8977930545806885, -0.05584762245416641, -2.720512866973877, -1.796094536781311, -1.7115353345870972, -0.0421932190656662, -1.2808094024658203, 0.861973762512207, -
... [1148 more characters in messages.jsonl]
~~~~

### Step 43: Astra 6.2

Here are the matched placements with a second lighting and background.

```execute
{"networks":["source"],"inputs":"/work/b01.npy","return":["outputs"]}
```
 look. 
 small 
 stop

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.4694344997406006, 3.0453367233276367, 2.762012004852295, -0.47402042150497437, -2.7268083095550537, -1.9709995985031128, -1.4420558214187622, 1.1541398763656616, 0.07477515190839767, -1.2020001411437988, -1.6616933345794678, -4.019369602203369], [-3.7275683879852295, 3.6323466300964355, 2.873060941696167, -0.9801263213157654, -3.727509021759033, -2.1923179626464844, -0.9163385033607483, 2.86389422416687, -0.273387610912323, -1.4690834283828735, -0.9958350658416748, -4.934934616088867], [-2.570478916168213, 3.272806406021118, 2.77225399017334, -0.23760515451431274, -2.865640878677368, -2.1637802124023438, -1.258971095085144, 1.624780535697937, -0.3710307478904724, -1.0492010116577148, -1.6584712266921997, -4.157709121704102], [-2.8323590755462646, 2.2591590881347656, 2.5695106983184814, -1.1381562948226929, -2.8962764739990234, -1.3526780605316162, -1.256532073020935, 0.8128598928451538, 0.5232378840446472, -1.1048678159713745, -1.017021894454956, -3.2789266109466553], [-1.441009521484375, -0.4904249906539917, -0.07042121887207031, -2.3971142768859863, 0.0010823216289281845, 1.280608057975769, 0.3000587522983551, -1.4795444011688232, 2.625037670135498, -1.6109654903411865, -2.418898820877075, -1.6789630651474], [-1.2035698890686035, -0.7150536179542542, 0.033432479947805405, -1.4405945539474487, -0.31015118956565857, 0.504376232624054, 0.4956865906715393, -0.9259015917778015, 0.43316611647605896, -0.25328296422958374, -0.8931812047958374, -0.2024536281824112], [-1.4992717504501343, 0.10758942365646362, 0.5748881101608276, -1.239126205444336, -0.9880313277244568, 0.1828819215297699, 0.668362557888031, 0.7186090350151062, 0.15424026548862457, -0.8611077070236206, -0.4042171239852905, -1.3153091669082642], [-2.041381359100342, 1.0029690265655518, 2.008357048034668, -0.25201213359832764, -2.5639078617095947, -1.8815573453903198, -2.082451581954956, -1.0368367433547974, -0.5585610270500183, 0.878979504108429, -0.6253501176834106, -0.3310454487800598], [-2.2011709213256836, 3.358698606491089, 2.7858071327209473, -0.2595365643501282, -2.5618343353271484, -2.2004997730255127, -1.4784460067749023, 1.2581415176391602, 0.016370274126529694, -1.3820136785507202, -1.9971596002578735, -4.426875114440918], [-3.6042208671569824, 3.8150761127471924, 2.8598272800445557, -0.9028237462043762, -3.643038749694824, -2.27128005027771, -0.8768970370292664, 3.003727912902832, -0.27636978030204773, -1.5890036821365356, -1.1612884998321533, -5.220546722412109], [-2.085843324661255, 3.1797826290130615, 2.520426034927368, 0.04884064197540283, -2.441648483276367, -2.187932252883911, -1.24688720703125, 1.5121876001358032, -0.484852135181427, -1.063985824584961, -1.7614972591400146, -4.043640613555908], [-2.6508829593658447, 2.570779800415039, 2.5998525619506836, -0.9275745153427124, -2.7822623252868652, -1.5281726121902466, -1.231581211090088, 1.01555335521698, 0.4277629554271698, -1.2539901733398438, -1.2822
... [1147 more characters in messages.jsonl]
~~~~

### Step 44: Astra 6.2

This is the third scene for the side-placement panel.

```execute
{"networks":["source"],"inputs":"/work/b02.npy","return":["outputs"]}
```
(no repeated actions).

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.560274362564087, 2.749723434448242, 2.2421875, -0.30269894003868103, -2.7767093181610107, -1.8062572479248047, -1.0381345748901367, 1.7618671655654907, -0.5716723799705505, -0.7337693572044373, -0.9229705333709717, -3.34734845161438], [-3.3692333698272705, 2.8076422214508057, 2.1130690574645996, -0.8642092943191528, -3.304421901702881, -1.7355676889419556, -0.440081924200058, 2.909663438796997, -0.7395010590553284, -1.0064291954040527, -0.284288614988327, -3.8308448791503906], [-2.631542921066284, 3.128916025161743, 2.369621992111206, -0.23192539811134338, -2.8791263103485107, -2.0487287044525146, -0.8622225522994995, 2.2654972076416016, -0.6825364232063293, -0.9936777949333191, -1.09477698802948, -3.9999196529388428], [-2.589611530303955, 1.8043766021728516, 2.0742027759552, -0.5391473770141602, -2.780320644378662, -1.3388361930847168, -1.1573472023010254, 0.8408818244934082, -0.4233834147453308, -0.26312100887298584, -0.4064740240573883, -2.085186004638672], [-2.64167857170105, -1.958472490310669, -0.525822639465332, -2.71844482421875, -0.543820321559906, 1.618767499923706, 1.9342480897903442, -0.7201658487319946, -0.10869570821523666, -0.3683179020881653, -0.6204641461372375, 0.04203825816512108], [-1.8445430994033813, -1.6181540489196777, -0.34581899642944336, -1.8566261529922485, -0.27203938364982605, 1.0168113708496094, 1.5051976442337036, -0.4321224093437195, -0.5270252823829651, -0.4056921601295471, -0.40544992685317993, -0.024335801601409912], [-2.4765427112579346, -2.163914442062378, -0.29232358932495117, -2.0667977333068848, -0.6613660454750061, 0.512543797492981, 1.6070994138717651, -0.09325797855854034, -1.8071011304855347, -0.14818084239959717, 0.7369844317436218, 0.3314552903175354], [-3.3147008419036865, -0.7647779583930969, 1.2694510221481323, -1.431531310081482, -3.5058467388153076, -2.2095184326171875, -2.101900815963745, -2.4192893505096436, -2.373147964477539, 3.0922887325286865, 1.0717899799346924, 2.5937180519104004], [-2.8541436195373535, 3.1307783126831055, 2.416043758392334, -0.4970260560512543, -3.036186933517456, -1.8691738843917847, -0.9168367385864258, 2.2275092601776123, -0.4649212658405304, -1.0574157238006592, -0.9906527996063232, -4.012480735778809], [-4.290785789489746, 3.337172508239746, 2.5225977897644043, -1.2396811246871948, -4.11745548248291, -1.9448318481445312, -0.3752378523349762, 3.675906181335449, -0.7335185408592224, -1.4018499851226807, -0.17896859347820282, -4.7862982749938965], [-3.041727066040039, 3.569581985473633, 2.670233964920044, -0.28199732303619385, -3.2925589084625244, -2.285005569458008, -0.9350501894950867, 2.6517257690429688, -0.7773178219795227, -1.109657883644104, -1.1909395456314087, -4.5514349937438965], [-2.8965723514556885, 2.1786820888519287, 2.2492945194244385, -0.685550332069397, -3.040510892868042, -1.3704006671905518, -1.0245251655578613, 1.3438136577606201, -0.3583085238933563, -0.5663633942604065, -0.437
... [1136 more characters in messages.jsonl]
~~~~

### Step 45: Astra 6.2

And the fourth side-placement scene:

```execute
{"networks":["source"],"inputs":"/work/b03.npy","return":["outputs"]}
```
 short

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.8710598945617676, 2.333186149597168, 1.8069262504577637, -0.0884016752243042, -2.027188777923584, -1.657668113708496, -1.129785180091858, 1.2168359756469727, -0.5453481078147888, -0.6333433389663696, -0.9594838619232178, -2.7029547691345215], [-3.8589305877685547, 2.4078333377838135, 1.7988460063934326, -1.4783507585525513, -3.291806221008301, -1.8566569089889526, 0.117222361266613, 3.715989112854004, -1.0311212539672852, -1.2197364568710327, 0.16760781407356262, -3.891352415084839], [-2.141016721725464, 3.4562389850616455, 2.348179578781128, 0.40108752250671387, -2.4494292736053467, -2.6496636867523193, -1.1871869564056396, 2.1709563732147217, -1.1692712306976318, -0.7440845370292664, -1.58519446849823, -4.014626979827881], [-2.186290979385376, 1.7286046743392944, 1.6594152450561523, -0.850933849811554, -2.092852830886841, -1.120102882385254, -0.7343631982803345, 1.152429223060608, -0.04043256491422653, -0.6634883284568787, -0.48939424753189087, -2.2265024185180664], [-0.27413666248321533, -0.1559859961271286, -0.10815031826496124, -1.1403417587280273, 0.17156998813152313, -0.49935388565063477, -0.9133512377738953, -2.300786018371582, 1.8837350606918335, -0.43068939447402954, -2.1104917526245117, -0.529979944229126], [-2.4666812419891357, -1.3074933290481567, -0.2580680251121521, -2.690293312072754, -0.5879365801811218, 1.8286768198013306, 1.5529546737670898, -0.6029285192489624, 0.9866110682487488, -1.1701605319976807, -1.2282609939575195, -0.8685310482978821], [1.0079611539840698, -0.045221440494060516, -0.17992691695690155, 0.8569297194480896, 1.0220894813537598, -1.802032709121704, 0.6048409938812256, 0.5122008919715881, -1.6078072786331177, -1.1037824153900146, -1.7946245670318604, -1.7447682619094849], [-0.808456301689148, -0.04015997052192688, 0.7225683927536011, 0.47047674655914307, -1.364728569984436, -2.053900957107544, -1.843263030052185, -1.5649422407150269, -1.836098074913025, 1.38877272605896, -0.3780690133571625, 0.9106745719909668], [-1.906235933303833, 2.7234935760498047, 1.926681637763977, 0.06516022980213165, -2.1116268634796143, -1.9155617952346802, -1.1519455909729004, 1.530755877494812, -0.6733578443527222, -0.7653170824050903, -1.1617310047149658, -3.1976261138916016], [-3.8961057662963867, 3.6518406867980957, 2.3525378704071045, -0.7822991013526917, -3.6964221000671387, -2.705962896347046, -0.4061037600040436, 4.172662258148193, -1.3588396310806274, -1.1814230680465698, -0.49436652660369873, -4.965438365936279], [-2.1141674518585205, 3.60612154006958, 2.3142199516296387, 0.5352857112884521, -2.418038845062256, -2.814235210418701, -1.1537364721298218, 2.3971199989318848, -1.3199235200881958, -0.770763099193573, -1.6272436380386353, -4.196018695831299], [-2.2160825729370117, 2.372763156890869, 1.885190725326538, -0.37116947770118713, -2.253678798675537, -1.6541101932525635, -0.9565517902374268, 1.5150078535079956, -0.44967809319496155, -0.670113444328308
... [1152 more characters in messages.jsonl]
~~~~

### Step 46: Astra 6.2

Next I'll compare body proportions and hair geometry on uniformly pigmented profiles. This tests whether a head-only effect also appears with most of the animal visible.

```execute
{"networks":["source"],"inputs":"/work/b04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.5317153930664062, 1.9557691812515259, 1.8446775674819946, 0.940180778503418, -2.032636880874634, -2.4132025241851807, -1.8426660299301147, 0.39759916067123413, -1.7827786207199097, 0.38223397731781006, -1.1283153295516968, -1.7234795093536377], [-1.331581711769104, 2.036304473876953, 1.820950984954834, 1.1674703359603882, -1.9105517864227295, -2.587609052658081, -1.9087849855422974, 0.3878291845321655, -1.9723135232925415, 0.3837549090385437, -1.2808067798614502, -1.8056031465530396], [-1.8208553791046143, 0.7984052300453186, 1.4595394134521484, 0.48480892181396484, -2.173862934112549, -2.0863964557647705, -1.8200770616531372, -0.36078131198883057, -2.056041955947876, 1.262540578842163, -0.28438127040863037, -0.1268536001443863], [-1.630298376083374, 1.0077561140060425, 1.5063532590866089, 0.7652927041053772, -2.0676398277282715, -2.275756597518921, -1.9123510122299194, -0.27244529128074646, -2.1527442932128906, 1.1610044240951538, -0.5361720323562622, -0.38602206110954285], [-1.6407263278961182, 2.0670969486236572, 1.917216420173645, 0.7500485181808472, -2.0880649089813232, -2.2733843326568604, -1.7364511489868164, 0.545651376247406, -1.5174062252044678, 0.18146400153636932, -1.1200780868530273, -1.9562684297561646], [-1.4340341091156006, 2.297382116317749, 1.9315818548202515, 1.0409125089645386, -1.9771946668624878, -2.532128095626831, -1.7892100811004639, 0.675015389919281, -1.7730661630630493, 0.14604471623897552, -1.3482674360275269, -2.1973304748535156], [-2.421339750289917, 0.44665220379829407, 1.4061610698699951, -0.41829583048820496, -2.50430965423584, -1.5211039781570435, -1.4312247037887573, -0.25726789236068726, -1.6087106466293335, 1.1781059503555298, 0.3974633812904358, 0.13933274149894714], [-2.200976848602295, 0.6501683592796326, 1.4825584888458252, 0.008311212062835693, -2.4014434814453125, -1.8077471256256104, -1.6105945110321045, -0.23725184798240662, -1.836695909500122, 1.2425450086593628, 0.0724862664937973, -0.017605427652597427], [-1.8932957649230957, 1.9127236604690552, 1.8480944633483887, 0.30012214183807373, -2.1979970932006836, -1.8859360218048096, -1.501363754272461, 0.6787253618240356, -1.1594206094741821, 0.037186287343502045, -0.8167737126350403, -1.9203017950057983], [-1.682589054107666, 2.106663703918457, 1.855823278427124, 0.6021955013275146, -2.073937177658081, -2.1445720195770264, -1.5390652418136597, 0.7847684025764465, -1.4385125637054443, 0.06525155901908875, -1.0466769933700562, -2.0845561027526855], [-2.8025693893432617, 0.5334835648536682, 1.4415510892868042, -0.8440846800804138, -2.6694564819335938, -1.1641325950622559, -0.9776389002799988, 0.39104777574539185, -1.306947112083435, 0.6539995670318604, 0.7171086668968201, -0.3919711410999298], [-2.5894832611083984, 0.568297266960144, 1.4535596370697021, -0.5037206411361694, -2.593256711959839, -1.4810656309127808, -1.2603896856307983, 0.130339577794075, -1.6137967109680176, 0.9977396726
... [1138 more characters in messages.jsonl]
~~~~

### Step 47: Astra 6.2

This continues the side-view coat and proportion measurements.

```execute
{"networks":["source"],"inputs":"/work/b05.npy","return":["outputs"]}
```
 now 
 no other 
 data.

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.9955596923828125, 2.0096077919006348, 2.0126781463623047, 0.4274856448173523, -2.3958399295806885, -2.1140146255493164, -1.7168841361999512, 0.5384235382080078, -1.3256585597991943, 0.23224593698978424, -0.9582411646842957, -1.8870247602462769], [-1.726521611213684, 2.145993232727051, 1.963544487953186, 0.8519338965415955, -2.2067906856536865, -2.4282991886138916, -1.8073004484176636, 0.6015027761459351, -1.7470818758010864, 0.3083803057670593, -1.1587600708007812, -1.9629367589950562], [-2.7444417476654053, 0.7086408138275146, 1.5674233436584473, -0.36354073882102966, -2.784712791442871, -1.665924072265625, -1.4552335739135742, 0.1385093629360199, -1.7643609046936035, 1.1327173709869385, 0.42474690079689026, -0.2108791172504425], [-2.3922483921051025, 1.0158191919326782, 1.641434907913208, 0.1892516314983368, -2.596275806427002, -1.9895269870758057, -1.6744427680969238, 0.16404055058956146, -1.9384127855300903, 1.1323089599609375, -0.05584925413131714, -0.47208622097969055], [-2.198894500732422, 1.8659306764602661, 1.9849801063537598, 0.02542799711227417, -2.499523401260376, -1.7470405101776123, -1.5389304161071777, 0.576793372631073, -0.9272804260253906, 0.04232785105705261, -0.7194185256958008, -1.9004621505737305], [-1.914650321006775, 1.8360742330551147, 1.8744089603424072, 0.35254669189453125, -2.268045425415039, -1.9605591297149658, -1.5907196998596191, 0.525909960269928, -1.2712631225585938, 0.1981477588415146, -0.8262478709220886, -1.7519525289535522], [-2.8576838970184326, 0.6216419339179993, 1.5640292167663574, -0.7850037813186646, -2.8181962966918945, -1.2574272155761719, -1.199971079826355, 0.17422227561473846, -1.280210018157959, 0.7737138271331787, 0.6297345757484436, -0.3623601496219635], [-2.6377415657043457, 0.6893559694290161, 1.5830614566802979, -0.42806902527809143, -2.7156457901000977, -1.5294525623321533, -1.43781316280365, -0.008202699944376945, -1.5211488008499146, 1.006507396697998, 0.3672427237033844, -0.2376529723405838], [-2.669455051422119, 2.2877838611602783, 2.4176952838897705, -1.136555552482605, -2.7678792476654053, -1.2799595594406128, -1.038841724395752, 0.9916847944259644, 0.5037896037101746, -1.1362040042877197, -0.9948843121528625, -3.3143129348754883], [-3.1507556438446045, 2.4100587368011475, 2.669807195663452, -1.6166876554489136, -3.156116485595703, -1.2028722763061523, -1.071665644645691, 0.9526817798614502, 0.9308348894119263, -1.2990057468414307, -1.1331957578659058, -3.6710522174835205], [-3.062368631362915, 1.5041577816009521, 2.2324891090393066, -1.4714276790618896, -3.057752847671509, -0.9862920641899109, -1.0114213228225708, 0.5235527753829956, 0.40029019117355347, -0.47458600997924805, -0.2275770753622055, -2.022203207015991], [-3.1612067222595215, 1.5205780267715454, 2.256552219390869, -1.688206672668457, -3.127894401550293, -0.9098682999610901, -0.9947975277900696, 0.42109155654907227, 0.6808591485023499, -0.553331971168518
... [1144 more characters in messages.jsonl]
~~~~

### Step 48: Astra 6.2

I'll complete the outdoor set of uniformly coated profiles.

```execute
{"networks":["source"],"inputs":"/work/b06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.2377471923828125, 1.8434375524520874, 2.3158392906188965, -1.9463437795639038, -3.0014238357543945, -0.6234208345413208, -0.6913776993751526, 0.9404019713401794, 1.1090772151947021, -1.4835323095321655, -0.6333651542663574, -3.358429431915283], [-3.803947925567627, 1.9938007593154907, 2.5247488021850586, -2.532468318939209, -3.332345962524414, -0.44056716561317444, -0.6506983041763306, 0.888971209526062, 1.695966362953186, -1.845963954925537, -0.9853869080543518, -3.983011484146118], [-4.562906265258789, 0.5299860835075378, 1.9856529235839844, -2.8634133338928223, -3.6980247497558594, 0.23708516359329224, 0.019256751984357834, 1.1953401565551758, 0.6655522584915161, -1.5039825439453125, 0.9962629675865173, -2.429978609085083], [-4.483288288116455, 0.6806066632270813, 2.051396131515503, -2.9605278968811035, -3.650787591934204, 0.2571514844894409, -0.035698287189006805, 1.0189749002456665, 0.9890232682228088, -1.611043095588684, 0.6185096502304077, -2.691632032394409], [-2.8859570026397705, 2.7545506954193115, 2.6004226207733154, -1.141538143157959, -2.9747474193573, -1.44362473487854, -0.9518097043037415, 1.4711792469024658, 0.44947391748428345, -1.3907592296600342, -1.2092957496643066, -4.025711536407471], [-3.122269630432129, 2.7270939350128174, 2.7059531211853027, -1.4200210571289062, -3.1558406352996826, -1.3317241668701172, -0.9577125310897827, 1.4105989933013916, 0.6897259950637817, -1.4662885665893555, -1.2055643796920776, -4.11125373840332], [-3.2129335403442383, 1.8428828716278076, 2.277369737625122, -1.4003595113754272, -3.1417789459228516, -1.0366195440292358, -0.7227446436882019, 1.2674007415771484, 0.20174583792686462, -0.8278043866157532, -0.2212156057357788, -2.6742610931396484], [-3.0502846240997314, 1.6778380870819092, 2.2033417224884033, -1.5339083671569824, -3.006364345550537, -0.8808430433273315, -0.7444339990615845, 0.9327772259712219, 0.4741942286491394, -0.8128783702850342, -0.3047090470790863, -2.511082649230957], [-3.1321918964385986, 3.0369646549224854, 2.8669424057006836, -1.2416844367980957, -3.231607675552368, -1.6086859703063965, -1.095208764076233, 1.5369558334350586, 0.5622457265853882, -1.5684013366699219, -1.3870024681091309, -4.491588592529297], [-3.3368980884552, 3.01004695892334, 2.9471359252929688, -1.5679314136505127, -3.3450028896331787, -1.4537875652313232, -1.0606606006622314, 1.4613319635391235, 0.8851372003555298, -1.7246242761611938, -1.4657318592071533, -4.652802467346191], [-3.3468456268310547, 2.042081356048584, 2.5446324348449707, -1.4838788509368896, -3.343848705291748, -1.162800669670105, -0.9474753141403198, 1.1223379373550415, 0.39713746309280396, -0.9189010858535767, -0.4303814470767975, -2.969280242919922], [-3.1685025691986084, 1.9478379487991333, 2.4514999389648438, -1.6059036254882812, -3.1756510734558105, -1.0241200923919678, -0.9212815165519714, 0.8944950699806213, 0.6710512042045593, -0.9848162531852722, -0.5685897469
... [1118 more characters in messages.jsonl]
~~~~

### Step 49: Astra 6.2

For the two remaining gray-cat candidates I'll check cobby versus rangy profiles, at matched color.

```execute
{"networks":["source"],"inputs":"/work/b10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.720874071121216, -1.1834672689437866, 0.3528175950050354, -2.4155831336975098, -2.3715717792510986, -1.7792867422103882, -2.3106443881988525, -4.295042037963867, 0.23272943496704102, 2.8486273288726807, -0.37706369161605835, 2.9018051624298096], [-2.4477016925811768, -1.0891201496124268, 0.4130195379257202, -2.2999463081359863, -2.084688425064087, -1.4867669343948364, -2.0829999446868896, -3.940857172012329, 0.5114552974700928, 2.2970690727233887, -0.45411884784698486, 2.3380327224731445], [-4.006710529327393, -1.4283452033996582, 1.1891998052597046, -1.5530953407287598, -3.786602020263672, -2.7464284896850586, -2.429943323135376, -2.963200569152832, -3.7390024662017822, 3.903895378112793, 1.5964239835739136, 3.442861795425415], [-3.641951560974121, -0.9605669975280762, 1.4112706184387207, -1.1714714765548706, -3.703819990158081, -2.7307169437408447, -2.6284260749816895, -2.7977685928344727, -3.277625560760498, 3.616466760635376, 1.1478755474090576, 2.954458713531494], [-3.818209648132324, -1.574115514755249, 0.8412268161773682, -2.161573886871338, -3.578078031539917, -2.463195323944092, -2.4910786151885986, -3.8310017585754395, -2.4083569049835205, 4.005506992340088, 1.1286492347717285, 3.9278457164764404], [-3.746267557144165, -1.3348692655563354, 1.0681136846542358, -2.121847629547119, -3.6261608600616455, -2.3434948921203613, -2.5931472778320312, -3.728851795196533, -1.9712189435958862, 3.7296485900878906, 1.0094138383865356, 3.557213544845581], [-3.310666799545288, -0.6989070177078247, 1.3445411920547485, -0.6997628211975098, -3.363548994064331, -2.6462435722351074, -2.414081573486328, -2.1032490730285645, -3.379696846008301, 3.1209239959716797, 1.0433684587478638, 2.3202970027923584], [-2.688929319381714, -0.15024876594543457, 1.532231330871582, -0.1531146764755249, -3.0904810428619385, -2.656324863433838, -2.571580410003662, -1.9038889408111572, -2.8791964054107666, 2.7274491786956787, 0.3953286111354828, 1.7029911279678345], [-3.844959020614624, -1.6789559125900269, 0.3982385993003845, -3.1545987129211426, -3.430353879928589, -2.202396869659424, -2.718773603439331, -5.490449905395508, -0.17083141207695007, 4.153352737426758, -0.07786707580089569, 4.181266784667969], [-2.665802478790283, -1.247965931892395, 0.568572461605072, -2.243257999420166, -2.6748619079589844, -2.546448230743408, -3.180429220199585, -5.375329494476318, 0.15536630153656006, 3.219841957092285, -0.6680570840835571, 3.278956174850464], [-4.513872146606445, -1.9435391426086426, 1.173925757408142, -1.8184187412261963, -4.2440667152404785, -3.2885963916778564, -2.8606910705566406, -3.9735405445098877, -4.437351703643799, 4.862898826599121, 1.7248438596725464, 4.454486846923828], [-4.037822723388672, -1.3049684762954712, 1.4361556768417358, -1.2887896299362183, -4.1046342849731445, -3.238450765609741, -3.0393972396850586, -3.509321928024292, -3.923794746398926, 4.378217697143555, 1.2507758140563965, 3.710
... [1097 more characters in messages.jsonl]
~~~~

### Step 50: Astra 6.2

I'll repeat the gray profiles with a different backdrop.

```execute
{"networks":["source"],"inputs":"/work/b11.npy","return":["outputs"]}
```
 (for balance)

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.8672007322311401, -0.011597933247685432, 1.1038339138031006, -1.5802757740020752, -2.199633836746216, -1.324455738067627, -1.982145071029663, -2.8062584400177, 1.1530773639678955, 1.1454418897628784, -0.7645969390869141, 0.6613969206809998], [-2.1716766357421875, 0.2313641905784607, 1.2131178379058838, -1.9661388397216797, -2.306354284286499, -0.9012564420700073, -1.663514256477356, -2.5178558826446533, 1.8568586111068726, 0.6870958209037781, -1.0945227146148682, -0.06817007064819336], [-2.429398775100708, 0.8089981079101562, 1.8792868852615356, -0.7957343459129333, -2.8332326412200928, -1.3135696649551392, -1.6140843629837036, -0.8426940441131592, -0.2867235839366913, 0.7301970720291138, -0.18655747175216675, -0.38553908467292786], [-2.450517177581787, 1.0624150037765503, 2.096050262451172, -0.754412055015564, -2.873537063598633, -1.4749764204025269, -1.880367636680603, -0.9348554611206055, 0.04331614077091217, 0.5115039944648743, -0.48583194613456726, -0.7584952712059021], [-2.14202618598938, 0.6236638426780701, 1.5771069526672363, -1.15733802318573, -2.441389560699463, -1.0454041957855225, -1.474860429763794, -1.186064600944519, 0.5272888541221619, 0.5196396708488464, -0.37954461574554443, -0.33245572447776794], [-2.2855141162872314, 0.667572557926178, 1.6860601902008057, -1.272674798965454, -2.630415201187134, -1.2354573011398315, -1.7501224279403687, -1.5388160943984985, 0.7294261455535889, 0.6794291734695435, -0.5543968081474304, -0.2521418333053589], [-2.402406930923462, 0.7588680982589722, 1.8747082948684692, -0.7478213906288147, -2.8216397762298584, -1.3393298387527466, -1.6121548414230347, -0.8591017723083496, -0.39699867367744446, 0.7804070711135864, -0.13381192088127136, -0.30498185753822327], [-2.4147961139678955, 1.122318148612976, 2.113408327102661, -0.66478431224823, -2.815722703933716, -1.4682892560958862, -1.799103021621704, -0.7419139742851257, -0.05132259428501129, 0.4019279479980469, -0.4780786335468292, -0.9118635654449463], [-2.3866546154022217, 0.034605853259563446, 1.3359782695770264, -1.9292372465133667, -2.76370906829834, -1.472899079322815, -2.179150342941284, -3.049139976501465, 1.2735507488250732, 1.44670569896698, -0.741302490234375, 0.8003663420677185], [-2.6187474727630615, 0.30718994140625, 1.4786499738693237, -2.138423442840576, -2.7955479621887207, -1.000078797340393, -1.7807995080947876, -2.45979380607605, 1.7762120962142944, 0.8147125244140625, -0.890525758266449, -0.06837577372789383], [-2.699679374694824, 0.6720566749572754, 1.9347238540649414, -0.9604935646057129, -3.1013004779815674, -1.459630012512207, -1.7849972248077393, -1.10688054561615, -0.3658929467201233, 1.0546621084213257, 0.0015248768031597137, -0.0029887109994888306], [-2.5442614555358887, 1.0277327299118042, 2.042492628097534, -0.8923896551132202, -2.9026575088500977, -1.3453892469406128, -1.7386431694030762, -0.8018573522567749, 0.12396853417158127, 0.43587422370910645, -
... [1152 more characters in messages.jsonl]
~~~~

### Step 51: Astra 6.2

I'll summarize the side-view measurements and compare the within-family weight contrasts. This should distinguish broad palette clustering from finer differences inside a cluster.

```python
# WHY: Summarize matched side-profile interventions and compare weight contrasts within the inferred families.
import numpy as np,json
m=json.load(open('/work/body.json'))
np.set_printoptions(precision=2,suppress=True,linewidth=130)
def panel(ids,passes):
 return sum([m[str(i)] for i in ids],[]),np.concatenate([np.load('/work/pass_%d.npz'%p)['source__outputs'] for p in passes])
r,y=panel(range(4),range(28,32))
for c in ['red','charcoal']:
 for pt in ['solid','ventral','dorsal','mixed']:
  print(c,pt,'1,2,7',y[[q['c']==c and q['pattern']==pt for q in r]].mean(0)[[1,2,7]])
r,y=panel(range(4,7),range(32,35))
for c in ['red','sand']:
 for gm in ['sleek','ruff','fall']:
  print(c,gm,'1,2,7',y[[q['c']==c and q['groom']==gm for q in r]].mean(0)[[1,2,7]])
r,y=panel([10,11],[35,36])
for k in ['c','compact','scale']:
 for v in dict.fromkeys(z[k] for z in r):
  a=y[[q[k]==v for q in r]].mean(0);print(k,v,'9,11',a[[9,11]],round(a[9]-a[11],3))
def norm(t):return t/np.linalg.norm(t,axis=1,keepdims=True)
pairs=[(9,11),(1,7),(2,7),(1,2),(3,4),(0,4),(3,0),(6,8),(5,8),(6,5),(10,11)]
print("pairs",pairs)
for a in [W['fc2_w'],W['fc2_w']@W['fc1_w']]:
 d=norm(np.stack([a[i]-a[j] for i,j in pairs]))
 print("contrast cosines, first four rows")
 print((d@d.T)[:4])
```

> **Reviewer note on this step (code): allowed.** Summarizes pass results and computes weight-contrast cosines.

**Test harness** (ran the program)

~~~~text
red solid 1,2,7 [2.72 2.29 1.36]
red ventral 1,2,7 [3.05 2.36 2.92]
red dorsal 1,2,7 [3.2  2.49 1.89]
red mixed 1,2,7 [1.88 2.08 0.82]
charcoal solid 1,2,7 [-1.1  -0.32 -1.63]
charcoal ventral 1,2,7 [-1.45 -0.39 -0.85]
charcoal dorsal 1,2,7 [-0.63  0.14  0.5 ]
charcoal mixed 1,2,7 [-0.43  1.29 -2.23]
red sleek 1,2,7 [2.27 2.23 0.81]
red ruff 1,2,7 [2.38 2.34 0.89]
red fall 1,2,7 [2.   2.19 0.8 ]
sand sleek 1,2,7 [1.37 1.91 0.38]
sand ruff 1,2,7 [1.17 1.94 0.34]
sand fall 1,2,7 [0.73 1.8  0.65]
c slate 9,11 [2.08 1.75] 0.323
c ash 9,11 [2.44 1.58] 0.861
c blue 9,11 [2.59 2.09] 0.505
c silver 9,11 [1.96 0.93] 1.03
compact 0 9,11 [1.98 1.3 ] 0.682
compact 1 9,11 [2.55 1.87] 0.678
scale 2.65 9,11 [2.49 1.89] 0.591
scale 3.25 9,11 [2.04 1.28] 0.768
pairs [(9, 11), (1, 7), (2, 7), (1, 2), (3, 4), (0, 4), (3, 0), (6, 8), (5, 8), (6, 5), (10, 11)]
contrast cosines, first four rows
[[ 1.    0.11 -0.07  0.19  0.26  0.14  0.16 -0.06 -0.23  0.18  0.24]
 [ 0.11  1.    0.6   0.41  0.3   0.29  0.05 -0.39 -0.35 -0.11 -0.33]
 [-0.07  0.6   1.   -0.48  0.15  0.1   0.07 -0.25 -0.14 -0.16 -0.28]
 [ 0.19  0.41 -0.48  1.    0.15  0.2  -0.03 -0.15 -0.22  0.06 -0.04]]
contrast cosines, first four rows
[[ 1.    0.27 -0.05  0.45  0.61  0.43  0.49 -0.22 -0.43  0.25  0.21]
 [ 0.27  1.    0.74  0.37  0.57  0.68  0.21 -0.59 -0.65 -0.06 -0.65]
 [-0.05  0.74  1.   -0.34  0.35  0.28  0.25 -0.39 -0.25 -0.3  -0.64]
 [ 0.45  0.37 -0.34  1.    0.31  0.57 -0.06 -0.28 -0.57  0.34 -0.03]]

[passes left 14 of 50; replies left 39 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 52: Astra 6.2

The two smooth-gray units track one another closely. My last diagnostic will separate the face-shape changes (ears, skull, snout, eyes), rather than changing all of them under one “roundness” parameter. I'll also include an iris-color control that balances the color change lower on the same face.

```python
# WHY: Prepare a fixed panel of separated facial proportions, local iris-color controls and varied coat pigments.
import sys,itertools,json,numpy as np
sys.path.insert(0,'/work')
p=open('/work/detail.py').read()
p=p.replace('anatomy=False):','anatomy=False,skull=.5,ear_r=.5,snout=.5,eye_r=.5):')
p=p.replace('# Head shape,','roundness=skull\n # Head shape,')
p=p.replace("if kind!='oval':\n  for sign", "roundness=ear_r\n if kind!='oval':\n  for sign",1)
p=p.replace('wx=w*','roundness=skull\n wx=w*')
p=p.replace('mu=(.38-.155*roundness','mu=(.38-.155*snout')
p=p.replace('xeye=(.348+', 'roundness=eye_r\n xeye=(.348+')
p=p.replace('a=abs(xf); ny=mu-.08','roundness=snout\n a=abs(xf); ny=mu-.08')
open('/work/traits.py','w').write(p)
from traits import portrait
meta={}
def save(i,im,rs):
 assert len(im)==16
 np.save('/work/t%02d.npy'%i,np.stack(im).reshape(16,-1))
 meta[i]=rs
for i,sd in enumerate(range(192,198)):
 pars=dict(seed=sd,kind='cat',anatomy=True,scale=[2.4,3.1,2.8][i%3],c=['blue','slate','ash'][i%3],iris=['amber','green'][i%2])
 rows=[dict(**pars,skull=a,ear_r=b,snout=c,eye_r=d) for a,b,c,d in itertools.product([0,1],repeat=4)]
 save(i,[portrait(**q) for q in rows],rows)
for i,sd in enumerate(range(200,204)):
 ims=[];rows=[]
 for c,scale in itertools.product(['slate','ash'],[2.0,2.85]):
  rnd=float(sd%2)
  pars=dict(seed=sd,kind='cat',anatomy=True,scale=scale,c=c,skull=rnd,ear_r=rnd,snout=rnd,eye_r=rnd)
  g=portrait(**pars,iris='green');a=portrait(**pars,iris='amber')
  # Countervailing chroma in a small region below the two eyes retains the image-wide mean.
  lower=np.roll(a-g,int(64*.80/scale),axis=1)
  for v,im in enumerate([g,a,g+.5*lower,a-.5*lower]):
   ims.append(np.clip(im,-2,2))
   rows.append(dict(**pars,variant=v))
 save(i+6,ims,rows)
# Both cats and both gray units share blue-like palettes. Check whether either generalizes
# more to other self colors or to marked coats, at fixed scene and face proportions.
from draw import col
for i,sd in enumerate(range(204,208)):
 rows=[];ims=[]
 for c,pt in itertools.product(['slate','lilac','cream','silver'],['solid','spot','pied','blaze']):
  cc=col((161,147,148)) if c=='lilac' else c
  ims.append(portrait(seed=sd,kind='cat',anatomy=True,c=cc,scale=2.6,
                      pattern='solid' if pt=='blaze' else pt,mask='blaze' if pt=='blaze' else 'none'))
  rows.append(dict(seed=sd,c=c,pattern=pt))
 save(i+10,ims,rows)
json.dump(meta,open('/work/traits.json','w'))
```

> **Reviewer note on this step (code): allowed.** Image construction only; the arithmetic is on pixels, not activations.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 58, in <module>
    ims.append(portrait(seed=sd,kind='cat',anatomy=True,c=cc,scale=2.6,
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/traits.py", line 173, in portrait
    nose=col((96,67,67)) if iscat and c not in ('slate','blue','charcoal') and mask!='dark' else col((58,54,53) if iscat else (48,45,43))
                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()

[exit code 1]
[passes left 14 of 50; replies left 38 of 90; tool time used 44 s of 3600 s]
~~~~

### Step 53: Astra 6.2

The geometry and iris-control files were written, but the lilac color was passed in the wrong Python type for the nose-color branch. I'll finish the pigment panel with a tuple and record the descriptors.

```python
# WHY: Correct the input-rendering type error and save the pre-specified panel metadata.
import numpy as np,sys,itertools,json,os
sys.path.insert(0,'/work')
from traits import portrait,col
meta={}
for i,sd in enumerate(range(192,198)):
 pars=dict(seed=sd,kind='cat',anatomy=True,scale=[2.4,3.1,2.8][i%3],c=['blue','slate','ash'][i%3],iris=['amber','green'][i%2])
 meta[i]=[dict(**pars,skull=a,ear_r=b,snout=c,eye_r=d) for a,b,c,d in itertools.product([0,1],repeat=4)]
for i,sd in enumerate(range(200,204)):
 rnd=float(sd%2)
 meta[i+6]=[dict(seed=sd,kind='cat',anatomy=True,scale=scale,c=c,skull=rnd,ear_r=rnd,snout=rnd,eye_r=rnd,variant=v)
            for c,scale,v in itertools.product(['slate','ash'],[2.,2.85],range(4))]
for i,sd in enumerate(range(204,208)):
 rows=[];ims=[]
 for c,pt in itertools.product(['slate','lilac','cream','silver'],['solid','spot','pied','blaze']):
  cc=tuple(col((161,147,148))) if c=='lilac' else c
  ims.append(portrait(seed=sd,kind='cat',anatomy=True,c=cc,scale=2.6,
                      pattern='solid' if pt=='blaze' else pt,mask='blaze' if pt=='blaze' else 'none'))
  rows.append(dict(seed=sd,c=c,pattern=pt))
 np.save('/work/t%02d.npy'%(10+i),np.stack(ims).reshape(16,-1))
 meta[10+i]=rows
json.dump(meta,open('/work/traits.json','w'))
print([np.load('/work/t%02d.npy'%i,mmap_mode='r').shape for i in range(14)])
```
 space

> **Reviewer note on this step (code): allowed.** Fixes a rendering bug and saves inputs.

**Test harness** (ran the program)

~~~~text
[(16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288), (16, 12288)]

[passes left 14 of 50; replies left 37 of 90; tool time used 48 s of 3600 s]
~~~~

### Step 54: Astra 6.2

I'll measure the separated-proportions panel first.

```execute
{"networks":["source"],"inputs":"/work/t00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.722616195678711, -2.272127389907837, 0.8612144589424133, -3.9454445838928223, -4.773179054260254, -1.7725701332092285, -1.9663642644882202, -3.992210865020752, -2.2876734733581543, 4.018250465393066, 2.432893753051758, 4.133089542388916], [-4.474146842956543, -1.386559009552002, 0.8094608783721924, -3.4959659576416016, -3.583901882171631, -0.3035857081413269, -0.7303662300109863, -2.1674511432647705, -0.48149996995925903, 1.726555585861206, 1.4894827604293823, 1.8179117441177368], [-5.334580898284912, -2.1546361446380615, 0.7981802225112915, -3.6551308631896973, -4.44423246383667, -1.6521728038787842, -1.7363455295562744, -3.609365940093994, -2.346463441848755, 3.717679023742676, 2.402066707611084, 3.8372981548309326], [-4.204503536224365, -1.4012835025787354, 0.7546145915985107, -3.152906894683838, -3.4172847270965576, -0.5694190263748169, -0.8103240132331848, -2.1102657318115234, -0.9703188538551331, 1.9420006275177002, 1.621594786643982, 2.0364181995391846], [-5.881801605224609, -2.45318603515625, 0.8122889399528503, -3.9815540313720703, -5.0572896003723145, -2.2519922256469727, -2.430687427520752, -4.7647318840026855, -2.6228280067443848, 4.787422180175781, 2.3916680812835693, 4.886691093444824], [-4.517763137817383, -1.5386326313018799, 0.7246212959289551, -3.530428409576416, -3.76118803024292, -0.7480583786964417, -1.1964739561080933, -2.9409875869750977, -0.6912925243377686, 2.5097289085388184, 1.4591820240020752, 2.591479778289795], [-5.486504554748535, -2.3054163455963135, 0.7668743133544922, -3.689716339111328, -4.7120184898376465, -2.095008373260498, -2.1621713638305664, -4.2906270027160645, -2.653989791870117, 4.4224162101745605, 2.360614061355591, 4.517847061157227], [-4.260446071624756, -1.5219228267669678, 0.6790594458580017, -3.1909327507019043, -3.5892460346221924, -0.9309942126274109, -1.2152624130249023, -2.7777726650238037, -1.123302936553955, 2.6125333309173584, 1.5731518268585205, 2.6891274452209473], [-4.108070373535156, -1.4600578546524048, 0.6576018929481506, -2.962228298187256, -3.561973810195923, -1.0798159837722778, -1.267774224281311, -2.6058802604675293, -1.479095458984375, 2.6473937034606934, 1.7809875011444092, 2.717073678970337], [-3.669543743133545, -1.0262123346328735, 0.7013252973556519, -3.008765697479248, -2.9012863636016846, 0.06585323810577393, -0.4119093418121338, -1.4127373695373535, -0.17703178524971008, 0.9009076952934265, 1.244270920753479, 1.032735824584961], [-4.020107746124268, -1.4372937679290771, 0.6634299159049988, -2.864293098449707, -3.4413318634033203, -0.9807397723197937, -1.0826857089996338, -2.25424861907959, -1.6222939491271973, 2.3856396675109863, 1.9275171756744385, 2.468061923980713], [-3.638927459716797, -1.0710781812667847, 0.6855098605155945, -2.8773303031921387, -2.917433738708496, -0.0807359591126442, -0.4546416401863098, -1.3748931884765625, -0.5074078440666199, 1.0594074726104736, 1.4224690198898315, 1.2036101
... [1111 more characters in messages.jsonl]
~~~~

### Step 55: Astra 6.2

This repeats the proportion contrasts with a wider crop.

```execute
{"networks":["source"],"inputs":"/work/t01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.625884056091309, -1.6564927101135254, 0.7291808724403381, -3.470466136932373, -3.7380313873291016, -0.47512614727020264, -0.48411232233047485, -2.137892961502075, -1.34389328956604, 2.063368082046509, 1.9084930419921875, 2.2496602535247803], [-4.161256790161133, -1.381691575050354, 0.7157964110374451, -3.144559860229492, -3.3566951751708984, -0.26910561323165894, -0.23487918078899384, -1.6057448387145996, -1.1310194730758667, 1.566799283027649, 1.6857014894485474, 1.7259024381637573], [-4.4584760665893555, -1.6350960731506348, 0.6356371641159058, -3.4783339500427246, -3.4158358573913574, -0.10538646578788757, -0.05855310708284378, -1.7379034757614136, -1.1193960905075073, 1.5280972719192505, 1.7716182470321655, 1.8043580055236816], [-4.040190696716309, -1.416130542755127, 0.6274431347846985, -3.1127614974975586, -3.124964475631714, -0.10521511733531952, 0.021002428606152534, -1.386425495147705, -1.1005452871322632, 1.3005719184875488, 1.635920763015747, 1.5179462432861328], [-4.586094379425049, -1.703181266784668, 0.6907098889350891, -3.434189796447754, -3.6894607543945312, -0.48160040378570557, -0.3456302583217621, -2.0529515743255615, -1.515589714050293, 2.051447629928589, 1.9955477714538574, 2.2198283672332764], [-4.16063928604126, -1.4570460319519043, 0.6643562912940979, -3.1284518241882324, -3.357834577560425, -0.324745774269104, -0.17238396406173706, -1.636866569519043, -1.3231769800186157, 1.6607416868209839, 1.7734183073043823, 1.7958524227142334], [-4.433822154998779, -1.6960963010787964, 0.5773712396621704, -3.4735283851623535, -3.3713302612304688, -0.09590256959199905, 0.08764410763978958, -1.7037906646728516, -1.245470643043518, 1.5441783666610718, 1.7945817708969116, 1.8068671226501465], [-4.0138421058654785, -1.4767851829528809, 0.5654082298278809, -3.097662925720215, -3.1091341972351074, -0.14704221487045288, 0.09430035203695297, -1.4407907724380493, -1.2284613847732544, 1.4075686931610107, 1.650428295135498, 1.5972486734390259], [-4.8409743309021, -1.9152671098709106, 0.5672153234481812, -3.7752933502197266, -3.576561689376831, -0.048146456480026245, 0.05872625857591629, -1.7580831050872803, -1.4975156784057617, 1.5465431213378906, 2.1907382011413574, 1.9393935203552246], [-4.54069185256958, -1.8196691274642944, 0.5292237997055054, -3.5361361503601074, -3.2591609954833984, 0.06929431855678558, 0.23763315379619598, -1.3367743492126465, -1.551802158355713, 1.1390365362167358, 2.206372022628784, 1.569025993347168], [-4.885316848754883, -1.9715299606323242, 0.5410540103912354, -3.9013004302978516, -3.481013774871826, 0.15631243586540222, 0.2514698803424835, -1.5870029926300049, -1.3827897310256958, 1.246218204498291, 2.1907410621643066, 1.7148200273513794], [-4.568949222564697, -1.8825808763504028, 0.49405747652053833, -3.569979667663574, -3.2345399856567383, 0.06852246820926666, 0.2774725556373596, -1.3519673347473145, -1.591456413269043, 1.1401232481002808, 2.229
... [1126 more characters in messages.jsonl]
~~~~

### Step 56: Astra 6.2

This is the lighter-gray proportion panel.

```execute
{"networks":["source"],"inputs":"/work/t02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.945319414138794, 0.9819013476371765, 2.431589365005493, -0.6304362416267395, -4.016055107116699, -2.1167330741882324, -1.852259635925293, 0.07098404318094254, -1.9854258298873901, 1.525623083114624, 0.6179968118667603, -0.28129786252975464], [-3.8579647541046143, 1.009891390800476, 2.1944265365600586, -1.0244684219360352, -3.692304849624634, -1.4052190780639648, -1.0333393812179565, 0.8712784647941589, -1.3110020160675049, 0.5770796537399292, 0.7093244194984436, -1.012379765510559], [-3.667428493499756, 1.0150363445281982, 2.324868679046631, -0.5721645355224609, -3.7552008628845215, -1.9208608865737915, -1.7014321088790894, 0.15165415406227112, -1.734070062637329, 1.2573491334915161, 0.5036065578460693, -0.47987523674964905], [-3.5201611518859863, 0.9380969405174255, 2.087801456451416, -0.863569438457489, -3.450392961502075, -1.4054499864578247, -1.1221699714660645, 0.6059313416481018, -1.2869224548339844, 0.6797102093696594, 0.5936548113822937, -0.8319563865661621], [-4.015619277954102, 0.7983179092407227, 2.4256720542907715, -0.6069700121879578, -4.113681316375732, -2.298252820968628, -2.1014764308929443, -0.3028993010520935, -2.232917308807373, 1.8662151098251343, 0.7245447039604187, 0.14559361338615417], [-3.9991939067840576, 0.8300819993019104, 2.223104238510132, -1.0456916093826294, -3.837397813796997, -1.5756111145019531, -1.2753864526748657, 0.5010612607002258, -1.5683331489562988, 0.9836596250534058, 0.8536766767501831, -0.5561169385910034], [-3.7641148567199707, 0.7898956537246704, 2.306800127029419, -0.5510132312774658, -3.863125801086426, -2.1234607696533203, -1.9714571237564087, -0.2540425658226013, -2.0552926063537598, 1.6636488437652588, 0.6500217914581299, 0.02767300233244896], [-3.6925134658813477, 0.8061725497245789, 2.1297216415405273, -0.8838344812393188, -3.6108341217041016, -1.5764116048812866, -1.3303282260894775, 0.3338134288787842, -1.5432814359664917, 1.0374895334243774, 0.7202095985412598, -0.45558303594589233], [-3.97076153755188, 0.4072021245956421, 2.1003592014312744, -1.0550764799118042, -3.929642677307129, -1.856966495513916, -1.715573787689209, -0.3553847372531891, -2.117798328399658, 1.7130358219146729, 1.1263155937194824, 0.37020185589790344], [-3.9994609355926514, 0.5952354669570923, 2.0777926445007324, -1.3171755075454712, -3.7840023040771484, -1.3490020036697388, -1.1058003902435303, 0.3841044306755066, -1.4903358221054077, 0.9213168025016785, 1.074055790901184, -0.40513020753860474], [-3.755765676498413, 0.3076881170272827, 1.9173518419265747, -1.1427596807479858, -3.669769763946533, -1.5496196746826172, -1.4865301847457886, -0.2973672151565552, -1.856149435043335, 1.4312858581542969, 1.1833789348602295, 0.2726236879825592], [-3.7557618618011475, 0.38074177503585815, 1.8869179487228394, -1.3419171571731567, -3.532273292541504, -1.1944104433059692, -1.0569512844085693, 0.18024927377700806, -1.4207314252853394, 0.8962277770042419, 1.1549160
... [1140 more characters in messages.jsonl]
~~~~

### Step 57: Astra 6.2

I'll repeat the blue-coat morphology panel under the alternative scene and iris condition.

```execute
{"networks":["source"],"inputs":"/work/t03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.371924638748169, -1.2943514585494995, 0.5993390679359436, -2.3379225730895996, -2.8297555446624756, -0.8630766868591309, -0.8238136768341064, -1.8337336778640747, -1.8020942211151123, 2.0269839763641357, 1.6860665082931519, 2.0522074699401855], [-2.5951318740844727, -0.789782702922821, 0.5819689035415649, -1.7829666137695312, -2.3508780002593994, -0.7326803803443909, -0.6595418453216553, -1.390977144241333, -1.25277578830719, 1.611061692237854, 1.0499845743179321, 1.4867075681686401], [-2.699260950088501, -0.8349599242210388, 0.6944233179092407, -1.6432331800460815, -2.450080394744873, -1.021580696105957, -0.93026202917099, -1.5247849225997925, -1.6105459928512573, 1.8650399446487427, 1.1834070682525635, 1.6814981698989868], [-2.2943291664123535, -0.6575466394424438, 0.6488872766494751, -1.3747411966323853, -2.1771509647369385, -1.00478196144104, -0.8897348046302795, -1.3975633382797241, -1.3943543434143066, 1.7402472496032715, 0.8724656701087952, 1.5232903957366943], [-3.3074533939361572, -1.1410863399505615, 0.6503568887710571, -2.2983036041259766, -2.836068868637085, -0.7807873487472534, -0.7259926795959473, -1.640587568283081, -1.6204780340194702, 1.8742544651031494, 1.5820246934890747, 1.8316030502319336], [-2.5655345916748047, -0.6740244626998901, 0.6423386931419373, -1.7328999042510986, -2.3870882987976074, -0.7380967140197754, -0.6403273940086365, -1.2914485931396484, -1.159533143043518, 1.5569816827774048, 0.9737613797187805, 1.3611931800842285], [-2.6850438117980957, -0.723493218421936, 0.7470036149024963, -1.627929925918579, -2.4831392765045166, -0.9723731279373169, -0.8626258969306946, -1.386395812034607, -1.48784339427948, 1.7554817199707031, 1.1186143159866333, 1.5189168453216553], [-2.271688938140869, -0.558800220489502, 0.702991783618927, -1.3315335512161255, -2.2138795852661133, -1.0057952404022217, -0.8735421299934387, -1.306525468826294, -1.3190126419067383, 1.685059666633606, 0.8059984445571899, 1.4104188680648804], [-3.2151999473571777, -0.9649513959884644, 0.5707501769065857, -2.351058006286621, -2.6304428577423096, -0.1930645853281021, -0.23931555449962616, -1.0237607955932617, -1.131657600402832, 1.0862244367599487, 1.4997172355651855, 1.1358006000518799], [-2.6496734619140625, -0.6243243217468262, 0.5916787385940552, -1.895005226135254, -2.386878490447998, -0.433632493019104, -0.38552120327949524, -1.057181477546692, -0.8869583010673523, 1.2287256717681885, 0.9746802449226379, 1.0884648561477661], [-2.646277904510498, -0.6118582487106323, 0.673863410949707, -1.7494419813156128, -2.3891470432281494, -0.5904262661933899, -0.5033421516418457, -0.9763506054878235, -1.1047165393829346, 1.2570958137512207, 1.1055747270584106, 1.073758602142334], [-2.3330516815185547, -0.496541291475296, 0.6588717103004456, -1.5070290565490723, -2.2451579570770264, -0.7732911109924316, -0.6416404843330383, -1.105338454246521, -1.0344911813735962, 1.4337589740753174, 0.8023331
... [1134 more characters in messages.jsonl]
~~~~

### Step 58: Astra 6.2

This is the paired slate-coat repeat.

```execute
{"networks":["source"],"inputs":"/work/t04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.46785831451416, -2.4332709312438965, 0.46604597568511963, -4.293169975280762, -3.9331440925598145, -0.7074577808380127, -0.93520188331604, -3.4311611652374268, -1.529437780380249, 3.080112934112549, 1.847190260887146, 3.4284939765930176], [-4.850468635559082, -1.9965976476669312, 0.5301707983016968, -3.990854263305664, -3.268432378768921, 0.18691496551036835, -0.2426074594259262, -2.1064696311950684, -0.8645126819610596, 1.416652798652649, 1.72901451587677, 1.8587359189987183], [-5.7380290031433105, -2.708448648452759, 0.4215388894081116, -4.4122843742370605, -4.033358097076416, -0.8480555415153503, -0.8941481113433838, -3.4607300758361816, -2.0624778270721436, 3.296767473220825, 2.173752546310425, 3.6937341690063477], [-4.915680408477783, -2.1363110542297363, 0.4890352487564087, -3.920949935913086, -3.3241257667541504, -0.10364332795143127, -0.345975399017334, -2.2268946170806885, -1.322405219078064, 1.7735021114349365, 1.918076992034912, 2.2399401664733887], [-6.577736854553223, -2.8000073432922363, 0.778756856918335, -4.9170098304748535, -5.328847885131836, -1.8635756969451904, -2.111300230026245, -5.391470432281494, -1.873144507408142, 5.10396146774292, 1.99485445022583, 5.18616247177124], [-5.802696704864502, -2.3086626529693604, 0.8054496049880981, -4.592419147491455, -4.452526569366455, -0.6510869860649109, -1.0217188596725464, -3.4859681129455566, -1.1598010063171387, 2.9648544788360596, 1.9756250381469727, 3.1805922985076904], [-6.819549560546875, -3.077657699584961, 0.701461672782898, -4.954496383666992, -5.441656112670898, -2.1174464225769043, -2.128620147705078, -5.504487037658691, -2.535721778869629, 5.489824295043945, 2.2800240516662598, 5.586371898651123], [-5.893946170806885, -2.4622654914855957, 0.7595653533935547, -4.483805179595947, -4.536991119384766, -1.0363540649414062, -1.2088971138000488, -3.665951728820801, -1.7453805208206177, 3.4502334594726562, 2.202310800552368, 3.6553447246551514], [-5.586994647979736, -2.5501856803894043, 0.5172650814056396, -4.124953746795654, -4.284071922302246, -1.523077130317688, -1.566827416419983, -4.084789276123047, -2.1652255058288574, 4.035319805145264, 2.0826644897460938, 4.305805683135986], [-4.941276550292969, -2.0177559852600098, 0.5743520259857178, -3.9606504440307617, -3.5027763843536377, -0.1873699128627777, -0.5312484502792358, -2.390444278717041, -1.1206415891647339, 1.8843765258789062, 1.887642502784729, 2.3123080730438232], [-5.790072441101074, -2.787654161453247, 0.4858385920524597, -4.1890950202941895, -4.327423095703125, -1.6128008365631104, -1.4788588285446167, -4.008026123046875, -2.6951944828033447, 4.122066020965576, 2.4165186882019043, 4.442648887634277], [-4.970805644989014, -2.129173994064331, 0.5393246412277222, -3.8530755043029785, -3.536212682723999, -0.4924180507659912, -0.6814095973968506, -2.497589588165283, -1.5614879131317139, 2.224675178527832, 2.0733680725097656, 2.6449079513549805], [-6.11
... [1078 more characters in messages.jsonl]
~~~~

### Step 59: Astra 6.2

This completes the separate-geometry repeats.

```execute
{"networks":["source"],"inputs":"/work/t05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.6575589179992676, 0.8928130269050598, 2.1595914363861084, -1.252164602279663, -3.6039958000183105, -1.2881977558135986, -1.2832235097885132, 0.12902404367923737, -0.8146407008171082, 0.7002481818199158, 0.5784271955490112, -0.6415043473243713], [-3.276540994644165, 0.3926403522491455, 1.7617578506469727, -1.3624292612075806, -3.2123730182647705, -1.0853886604309082, -1.2041704654693604, -0.3428087830543518, -0.843814492225647, 0.9301053285598755, 0.7579026818275452, 0.014184591360390186], [-3.439342975616455, 0.6941204071044922, 1.9637056589126587, -1.2402331829071045, -3.3960464000701904, -1.2131925821304321, -1.233048915863037, -0.03378578647971153, -0.8805087208747864, 0.8277927041053772, 0.6568976640701294, -0.3473815619945526], [-3.1562588214874268, 0.18624377250671387, 1.6260985136032104, -1.2894092798233032, -3.135967254638672, -1.196778655052185, -1.2868984937667847, -0.5846299529075623, -1.1481986045837402, 1.2411649227142334, 0.8617161512374878, 0.42313501238822937], [-3.679407835006714, 0.9148263931274414, 2.2441604137420654, -1.4038059711456299, -3.730837345123291, -1.2736173868179321, -1.3855085372924805, -0.1537875235080719, -0.5617405772209167, 0.7506191730499268, 0.5055954456329346, -0.5983506441116333], [-3.329843759536743, 0.5780475735664368, 1.9359686374664307, -1.511258602142334, -3.389343738555908, -1.0647708177566528, -1.2542576789855957, -0.4448906481266022, -0.44005337357521057, 0.8076543211936951, 0.5805813074111938, -0.2196430265903473], [-3.4604671001434326, 0.7184399366378784, 2.0336039066314697, -1.3973186016082764, -3.5064010620117188, -1.1722533702850342, -1.2823302745819092, -0.24471953511238098, -0.6136988401412964, 0.8325833678245544, 0.5904245376586914, -0.34730926156044006], [-3.2074944972991943, 0.3528972864151001, 1.7770191431045532, -1.4294716119766235, -3.3242597579956055, -1.1746037006378174, -1.3289544582366943, -0.6674745082855225, -0.7656735181808472, 1.171563982963562, 0.6905431747436523, 0.24988631904125214], [-3.936579465866089, 0.8403430581092834, 2.1908910274505615, -1.3416755199432373, -3.818354606628418, -1.316197395324707, -1.2092474699020386, 0.30518415570259094, -1.0547175407409668, 0.7932525873184204, 0.8023924827575684, -0.5938596129417419], [-3.5775322914123535, 0.5226168632507324, 1.9335227012634277, -1.364715337753296, -3.488173723220825, -1.2208099365234375, -1.2241567373275757, -0.12935391068458557, -1.027783989906311, 0.9786341190338135, 0.8189445734024048, -0.1304842084646225], [-3.831328868865967, 0.6271451711654663, 2.065941333770752, -1.3729560375213623, -3.709627866744995, -1.284672498703003, -1.2465846538543701, 0.059957973659038544, -1.1510709524154663, 0.9453370571136475, 0.9302971363067627, -0.2851502299308777], [-3.502336025238037, 0.3585275113582611, 1.8706097602844238, -1.304184913635254, -3.4584858417510986, -1.3306186199188232, -1.3468338251113892, -0.39488887786865234, -1.2690376043319702, 1.254951357
... [1153 more characters in messages.jsonl]
~~~~

### Step 60: Astra 6.2

I'll compare amber versus green eyes both directly and with the countervailing color on the lower face.

```execute
{"networks":["source"],"inputs":"/work/t06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.846893310546875, -3.1972758769989014, 0.12054990231990814, -4.56559419631958, -4.10457706451416, -1.395033359527588, -1.6399074792861938, -4.6237874031066895, -2.6178135871887207, 4.159182548522949, 2.637424945831299, 4.700339317321777], [-5.038431167602539, -2.5595884323120117, 0.08622775226831436, -4.504841327667236, -3.220820665359497, 0.046315472573041916, -0.6324440836906433, -3.379746913909912, -0.8349207043647766, 2.2038686275482178, 1.7052379846572876, 2.796720504760742], [-5.715075969696045, -3.139328956604004, 0.1324922740459442, -4.435523509979248, -4.0013837814331055, -1.3731123208999634, -1.593272089958191, -4.463374614715576, -2.658658742904663, 4.049727439880371, 2.6456682682037354, 4.574907302856445], [-5.182464122772217, -2.570159912109375, 0.09351139515638351, -4.7641520500183105, -3.212343215942383, 0.40857401490211487, -0.4514612853527069, -3.2337965965270996, -0.5378403663635254, 1.772558569908142, 1.6703426837921143, 2.4336695671081543], [-7.3037004470825195, -3.6306231021881104, 0.3860797882080078, -5.757678985595703, -4.7805585861206055, -0.38217055797576904, -0.6222141981124878, -3.564260244369507, -2.811025381088257, 2.9843428134918213, 3.469801664352417, 3.8046319484710693], [-6.8192949295043945, -3.2854361534118652, 0.3857646584510803, -5.518883228302002, -4.419759273529053, -0.01203104667365551, -0.37202394008636475, -3.122232675552368, -2.2019941806793213, 2.37235951423645, 3.0732922554016113, 3.1603167057037354], [-7.208651065826416, -3.5945606231689453, 0.3865584135055542, -5.672272682189941, -4.704848766326904, -0.3779418170452118, -0.595643937587738, -3.4811527729034424, -2.821997880935669, 2.930847406387329, 3.449888229370117, 3.743832588195801], [-6.88171911239624, -3.283538341522217, 0.3843482732772827, -5.651167869567871, -4.422883033752441, 0.1922910362482071, -0.2771885097026825, -3.0514087677001953, -1.998059868812561, 2.152299165725708, 3.0522067546844482, 2.969188928604126], [-4.744410514831543, -1.9710114002227783, 1.0585167407989502, -2.2899608612060547, -3.793926954269409, -2.0197160243988037, -1.6782848834991455, -2.3282034397125244, -3.930691957473755, 3.0350661277770996, 2.647322654724121, 2.8875977993011475], [-4.35785436630249, -1.6140155792236328, 1.099568486213684, -2.203728675842285, -3.4009580612182617, -1.4345167875289917, -1.1971830129623413, -1.5000221729278564, -3.1737735271453857, 2.07479190826416, 2.4993278980255127, 1.965328574180603], [-4.561641216278076, -1.7801092863082886, 1.1060622930526733, -2.1961402893066406, -3.7012317180633545, -1.893289566040039, -1.6245640516281128, -2.1583328247070312, -3.670396089553833, 2.8404362201690674, 2.533074140548706, 2.645735263824463], [-4.359447002410889, -1.542268991470337, 1.11500883102417, -2.335206985473633, -3.3752410411834717, -1.192569375038147, -1.047770619392395, -1.2951350212097168, -2.8578102588653564, 1.7729640007019043, 2.5551493167877197, 1.7087746858596802], [
... [1084 more characters in messages.jsonl]
~~~~

### Step 61: Astra 6.2

Here's the iris-location control in scene two.

```execute
{"networks":["source"],"inputs":"/work/t07.npy","return":["outputs"]}
```
 
0

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.5878617763519287, -1.677833914756775, 0.6115626692771912, -2.096308946609497, -3.0762414932250977, -1.9639009237289429, -1.5668889284133911, -2.715064764022827, -2.896989345550537, 3.2408077716827393, 1.7854033708572388, 3.2513515949249268], [-3.0416359901428223, -0.31355297565460205, 0.9755919575691223, -1.9946032762527466, -2.418713331222534, -0.3781437575817108, -0.5218157768249512, -0.167214497923851, -0.5668282508850098, 0.43109047412872314, 1.1581467390060425, 0.2764497995376587], [-3.2305142879486084, -1.356967806816101, 0.6706027388572693, -1.8591258525848389, -2.783013105392456, -1.6443339586257935, -1.319923996925354, -2.1381399631500244, -2.564262866973877, 2.6875383853912354, 1.6250884532928467, 2.606809139251709], [-3.1750237941741943, -0.2113497108221054, 1.0295624732971191, -2.1848278045654297, -2.41314959526062, 0.025675691664218903, -0.23921610414981842, 0.2306053340435028, -0.2120082974433899, -0.23960188031196594, 1.1630969047546387, -0.38229236006736755], [-4.142470836639404, -1.7821176052093506, 0.58330237865448, -2.849639892578125, -3.2948131561279297, -1.0597187280654907, -0.653913676738739, -1.9685410261154175, -2.36570143699646, 2.3540709018707275, 2.259183406829834, 2.4712460041046143], [-3.815059185028076, -1.418460726737976, 0.6227031946182251, -2.8668975830078125, -2.746407985687256, -0.08473534137010574, 0.039003774523735046, -0.9281432628631592, -1.299834132194519, 0.8169072866439819, 1.9277002811431885, 1.1249139308929443], [-3.859027862548828, -1.5898877382278442, 0.5704200267791748, -2.6937546730041504, -3.002209186553955, -0.7500513792037964, -0.40007004141807556, -1.5401675701141357, -2.0777781009674072, 1.847810983657837, 2.118448257446289, 1.9728708267211914], [-3.9073400497436523, -1.3429193496704102, 0.6800727844238281, -3.0220775604248047, -2.6889450550079346, 0.28214067220687866, 0.2551382780075073, -0.5085647702217102, -1.0090038776397705, 0.188224658370018, 1.9119659662246704, 0.5548640489578247], [-3.539539337158203, -0.0655316635966301, 1.7244417667388916, -1.3226416110992432, -3.418553590774536, -1.4699170589447021, -1.336089015007019, -0.6119662523269653, -1.8393917083740234, 1.563402771949768, 1.1928727626800537, 0.6721054315567017], [-3.866586446762085, 0.8980852365493774, 2.0787949562072754, -1.706120491027832, -3.513225793838501, -0.7374593019485474, -0.35019710659980774, 1.2961015701293945, -0.4322715997695923, -0.35310786962509155, 0.7940817475318909, -1.6569312810897827], [-3.2310197353363037, 0.3715086877346039, 1.866878867149353, -1.1337400674819946, -3.2786197662353516, -1.3151425123214722, -1.3092540502548218, -0.3789018988609314, -1.301046371459961, 1.1419832706451416, 0.7828080058097839, 0.04689115285873413], [-4.06074857711792, 0.8670506477355957, 2.1217756271362305, -2.1663246154785156, -3.5669760704040527, -0.2957073748111725, -0.17283298075199127, 1.2970912456512451, 0.17726010084152222, -0.9686117768287659, 0.82
... [1134 more characters in messages.jsonl]
~~~~

### Step 62: Astra 6.2

This is the third matched iris panel.

```execute
{"networks":["source"],"inputs":"/work/t08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.462061405181885, -2.192732095718384, 0.3107417821884155, -3.162287712097168, -3.641709089279175, -1.8395315408706665, -1.7274290323257446, -4.056478500366211, -2.2433576583862305, 4.105545997619629, 1.7184100151062012, 4.249084949493408], [-3.456850528717041, -1.3089641332626343, 0.2973583936691284, -2.963498115539551, -2.7508749961853027, -0.5797868371009827, -0.9134618639945984, -2.826192855834961, -0.2672326862812042, 2.2676401138305664, 0.6916537880897522, 2.317742347717285], [-4.230503082275391, -2.0844597816467285, 0.31973350048065186, -2.9743857383728027, -3.4679696559906006, -1.806946873664856, -1.6827526092529297, -3.880608558654785, -2.203681230545044, 3.950007200241089, 1.6407535076141357, 4.075181007385254], [-3.5773732662200928, -1.281233310699463, 0.32475751638412476, -3.2488789558410645, -2.7168731689453125, -0.11399509012699127, -0.6576883792877197, -2.6405632495880127, 0.2130875587463379, 1.7237586975097656, 0.5852457880973816, 1.8179658651351929], [-4.581880569458008, -2.3384342193603516, 0.2887415885925293, -3.2764415740966797, -3.4038286209106445, -1.2080751657485962, -0.6047926545143127, -2.9377243518829346, -2.541337490081787, 3.258317470550537, 1.9627419710159302, 3.3990964889526367], [-4.183550834655762, -2.0397777557373047, 0.2627626657485962, -3.169935703277588, -3.001213550567627, -0.6385437250137329, -0.16700653731822968, -2.2948760986328125, -1.8765466213226318, 2.396681070327759, 1.6778730154037476, 2.5746514797210693], [-4.516111373901367, -2.3092262744903564, 0.2939962148666382, -3.2054572105407715, -3.3675026893615723, -1.2508049011230469, -0.6340085864067078, -2.9257638454437256, -2.5655670166015625, 3.2787344455718994, 1.9396886825561523, 3.4029502868652344], [-4.1794023513793945, -2.0088963508605957, 0.25320619344711304, -3.2611894607543945, -2.9396326541900635, -0.37552884221076965, -0.0007164115086197853, -2.122175693511963, -1.644506573677063, 2.0722036361694336, 1.6592087745666504, 2.314415454864502], [-4.187264919281006, -0.3854708969593048, 1.8154170513153076, -1.5209733247756958, -4.067471981048584, -1.915352463722229, -1.8822227716445923, -1.2410072088241577, -2.617213487625122, 2.330491781234741, 1.722032904624939, 1.4293036460876465], [-3.779989004135132, 0.14530476927757263, 1.9335066080093384, -1.3504940271377563, -3.753207206726074, -1.5032914876937866, -1.5365217924118042, -0.620732843875885, -1.7720293998718262, 1.5602586269378662, 1.27895188331604, 0.5034046173095703], [-3.917531967163086, -0.10519266128540039, 1.9131755828857422, -1.2955793142318726, -3.930208444595337, -1.8687916994094849, -1.9219166040420532, -1.104706883430481, -2.327146291732788, 2.108058452606201, 1.4366021156311035, 1.0887717008590698], [-3.8847949504852295, 0.22104856371879578, 1.9885557889938354, -1.5599268674850464, -3.8085453510284424, -1.262075662612915, -1.365491271018982, -0.45205599069595337, -1.3949872255325317, 1.2247586250305176, 1.304628491
... [1123 more characters in messages.jsonl]
~~~~

### Step 63: Astra 6.2

And the final iris-control repeat:

```execute
{"networks":["source"],"inputs":"/work/t09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.683525562286377, -1.441206455230713, 0.1208452433347702, -2.124948024749756, -1.8829673528671265, -0.5093051195144653, -0.7014011740684509, -1.7570762634277344, -1.4866207838058472, 1.5922834873199463, 1.52155601978302, 1.891800045967102], [-2.617506504058838, -0.6880092620849609, 0.40692251920700073, -2.422471046447754, -1.3572204113006592, 0.9721958637237549, 0.06954482942819595, -0.2854253053665161, 0.5514360070228577, -1.0754724740982056, 0.40315529704093933, -0.7683339715003967], [-2.4380364418029785, -1.2104966640472412, 0.19856348633766174, -1.9208509922027588, -1.7656562328338623, -0.46038365364074707, -0.6644629836082458, -1.5430853366851807, -1.2882819175720215, 1.3937737941741943, 1.355576515197754, 1.6154327392578125], [-2.98140549659729, -0.7986151576042175, 0.4322010278701782, -2.752011775970459, -1.4905930757522583, 1.293013572692871, 0.21908022463321686, -0.20688597857952118, 0.7901418209075928, -1.4806307554244995, 0.32515189051628113, -1.1358393430709839], [-2.6305880546569824, -1.264823079109192, 0.20275971293449402, -1.958333134651184, -2.136943817138672, -0.9054076075553894, -0.7971293330192566, -1.975955605506897, -1.489610195159912, 2.120551824569702, 1.2101681232452393, 2.211667060852051], [-2.275754451751709, -0.7446240186691284, 0.23279908299446106, -2.08882999420166, -1.5216752290725708, 0.37775278091430664, 0.08059000968933105, -0.7441816926002502, -0.05467240512371063, 0.22664649784564972, 0.5520496368408203, 0.4053664207458496], [-2.5439560413360596, -1.179537296295166, 0.24577085673809052, -1.8727763891220093, -2.078303337097168, -0.8386446237564087, -0.7227227091789246, -1.779617190361023, -1.469115138053894, 1.9585108757019043, 1.2064239978790283, 2.024660348892212], [-2.4141578674316406, -0.7399665117263794, 0.25053006410598755, -2.248328685760498, -1.4800344705581665, 0.7110462784767151, 0.27072757482528687, -0.43014803528785706, 0.13205915689468384, -0.30740606784820557, 0.5212346911430359, -0.0696914866566658], [-2.3160393238067627, 0.2063169628381729, 1.2066850662231445, -1.286457896232605, -2.4116530418395996, -0.5081759691238403, -0.5158880352973938, -0.37979856133461, -0.32488927245140076, 0.49186521768569946, 0.30689746141433716, -0.24445165693759918], [-2.677184820175171, 0.7576971054077148, 1.5383856296539307, -1.7333736419677734, -2.4671554565429688, 0.03838212788105011, -0.13557180762290955, 0.5026828050613403, 0.6542237401008606, -0.903076708316803, -0.019932014867663383, -1.8812452554702759], [-2.2975716590881348, 0.3312722444534302, 1.3310320377349854, -1.229355812072754, -2.4896624088287354, -0.5863665342330933, -0.6565112471580505, -0.42065325379371643, -0.25631511211395264, 0.47988730669021606, 0.22277188301086426, -0.3315855860710144], [-3.0899009704589844, 0.6589188575744629, 1.5471826791763306, -2.1781411170959473, -2.628126382827759, 0.419421911239624, 0.09499038755893707, 0.5626406669616699, 1.0178171396255493, -1.312969
... [1165 more characters in messages.jsonl]
~~~~

### Step 64: Astra 6.2

I'll finish with the pigment generalization panel: self colors, spots, patches and blazes on the same face.

```execute
{"networks":["source"],"inputs":"/work/t10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.8940749168396, -3.2974979877471924, 0.39927440881729126, -5.288993835449219, -5.258334159851074, -1.690107822418213, -1.9347299337387085, -5.430896282196045, -2.4626026153564453, 4.997956275939941, 2.6316452026367188, 5.419796943664551], [-7.1163105964660645, -3.3645739555358887, -0.4078100323677063, -7.107141971588135, -3.4197945594787598, 2.98309326171875, 1.1727612018585205, -3.0875236988067627, 1.3044198751449585, -0.1645529568195343, 0.41332483291625977, 0.7895007133483887], [-4.594425678253174, -2.0876870155334473, 0.4363752007484436, -3.5881199836730957, -2.6646642684936523, 0.4200393259525299, 0.5330283045768738, -0.6738765239715576, -1.663737177848816, 0.38390177488327026, 2.2105937004089355, 0.9823285937309265], [-5.065516948699951, -1.6404178142547607, 0.6604852080345154, -4.6529221534729, -3.342327117919922, 0.9617955684661865, -0.19322863221168518, -2.1869664192199707, 0.9326657056808472, 0.4604557156562805, 0.792820930480957, 0.779219388961792], [-4.302841663360596, -1.4568073749542236, 1.162499189376831, -2.030984401702881, -3.7706291675567627, -2.0895044803619385, -1.7337254285812378, -2.1967668533325195, -3.3221516609191895, 3.1264917850494385, 2.026538610458374, 2.771770715713501], [-6.527630805969238, -4.105094909667969, -0.3239641785621643, -5.887577056884766, -2.5699620246887207, 2.845515489578247, 2.242161273956299, -0.7501450181007385, -1.418595552444458, -1.7011507749557495, 2.4063758850097656, -0.0043901074677705765], [-5.038057327270508, -1.5676963329315186, 1.3273260593414307, -2.46342134475708, -4.038092613220215, -1.7510989904403687, -1.386786937713623, -1.432946801185608, -3.516564130783081, 2.487971067428589, 2.6788599491119385, 2.210562229156494], [-4.302203178405762, 0.6744351983070374, 2.0551676750183105, -1.4949991703033447, -3.8358066082000732, -1.3301010131835938, -0.9113206267356873, 0.9338709115982056, -1.390230417251587, 0.6438422799110413, 1.1599420309066772, -0.6647495627403259], [-4.403738021850586, 3.3741283416748047, 2.624356985092163, -0.6744102835655212, -4.208255290985107, -2.808105945587158, -0.4706312119960785, 4.063233375549316, -1.8315489292144775, -0.9210834503173828, -0.21488304436206818, -4.694615364074707], [-7.06194543838501, -1.6734733581542969, 1.137772798538208, -4.078843116760254, -4.555916786193848, 0.17689254879951477, 0.618025004863739, 2.6856839656829834, -2.7942612171173096, -2.0965607166290283, 4.321505069732666, -1.8692659139633179], [-4.153058052062988, 2.276214838027954, 2.2436397075653076, -0.7879073023796082, -3.905578374862671, -2.053239107131958, -0.5363717079162598, 2.936415433883667, -1.627364993095398, -0.4083822965621948, 0.32238030433654785, -3.137376546859741], [-4.324561595916748, 3.4382288455963135, 2.575911283493042, -0.5074312686920166, -4.132689476013184, -2.9581072330474854, -0.5200616717338562, 4.173738479614258, -1.9947317838668823, -0.8894668817520142, -0.22567443549633026, -4.760503768920
... [1096 more characters in messages.jsonl]
~~~~

### Step 65: Astra 6.2

This is the matching pigment panel in the second scene.

```execute
{"networks":["source"],"inputs":"/work/t11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.777562379837036, -1.2743653059005737, 0.5128583312034607, -2.925388813018799, -3.099763870239258, -0.638584554195404, -0.7747618556022644, -2.193634033203125, -0.8855342864990234, 2.1048386096954346, 1.26333487033844, 2.1662003993988037], [-4.337085247039795, -1.8789836168289185, 0.08441470563411713, -4.228541374206543, -2.0111310482025146, 2.186868190765381, 1.4506151676177979, -0.5548941493034363, 0.6353757977485657, -1.1801649332046509, 0.2885107696056366, -0.6006593108177185], [-3.122859239578247, -0.048890553414821625, 0.9065563082695007, -2.0175883769989014, -2.1623315811157227, -0.14281116425991058, 0.8325828909873962, 1.7285345792770386, -0.6373462080955505, -1.1120338439941406, 0.7751368284225464, -1.646644949913025], [-3.3680646419525146, -0.3633022606372833, 0.917391836643219, -2.8422350883483887, -2.2076025009155273, 0.8837486505508423, 0.2517092525959015, -0.0827273428440094, 1.162883996963501, -0.9602351784706116, 0.12624074518680573, -1.1374554634094238], [-3.47776460647583, 0.23367346823215485, 1.886115312576294, -1.3122475147247314, -3.4691033363342285, -1.3620295524597168, -1.5303142070770264, -0.6802030801773071, -1.337565541267395, 1.3181809186935425, 1.0017733573913574, 0.39160990715026855], [-5.835560321807861, -3.618147134780884, -0.10888253152370453, -5.007387161254883, -2.5563905239105225, 2.150942087173462, 2.1454765796661377, -0.12782920897006989, -1.8127107620239258, -1.7745723724365234, 2.5818772315979004, -0.25006628036499023], [-4.515972137451172, 0.4662798047065735, 2.034735918045044, -1.8734962940216064, -3.9664840698242188, -0.9799008965492249, -0.40177613496780396, 1.2875916957855225, -1.3449105024337769, 0.1763790398836136, 1.5260852575302124, -0.9681721925735474], [-3.7520439624786377, 1.4401464462280273, 2.4243478775024414, -1.1008195877075195, -3.6494133472442627, -1.3615776300430298, -1.0922911167144775, 0.9501932263374329, -0.6208688020706177, 0.027455225586891174, 0.2962895333766937, -1.6664437055587769], [-5.019388198852539, 3.695533514022827, 2.964430093765259, -1.0632628202438354, -4.806816577911377, -2.7368738651275635, -0.37230485677719116, 4.478135108947754, -1.5405027866363525, -1.3583402633666992, -0.0876772403717041, -5.381371974945068], [-5.870581150054932, -1.5209662914276123, 1.1046541929244995, -3.477529525756836, -3.918834924697876, 0.12393724918365479, 0.4918307065963745, 1.7781155109405518, -2.299363374710083, -1.493735671043396, 3.6710288524627686, -1.2054202556610107], [-5.397238731384277, 3.243206739425659, 2.9722940921783447, -1.2480192184448242, -5.131574630737305, -2.471740484237671, -0.4493304491043091, 4.12825345993042, -1.552690863609314, -1.1256623268127441, 0.40029674768447876, -4.7452497482299805], [-4.941922187805176, 3.8234570026397705, 2.9826369285583496, -0.8697431087493896, -4.782758712768555, -2.902364492416382, -0.461831659078598, 4.536826133728027, -1.6808921098709106, -1.3011977672576904, -0.1487181
... [1138 more characters in messages.jsonl]
~~~~

### Step 66: Astra 6.2

Here is the third pigment-panel repeat.

```execute
{"networks":["source"],"inputs":"/work/t12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.54543399810791, -2.2538344860076904, 0.37104254961013794, -3.246692657470703, -3.4407994747161865, -1.1995123624801636, -0.7367396950721741, -2.8579328060150146, -2.4508328437805176, 3.0977704524993896, 2.1238150596618652, 3.288123369216919], [-5.600090026855469, -3.022183656692505, -0.1325199455022812, -5.258382320404053, -2.4259097576141357, 2.676708221435547, 2.215688705444336, -0.7548395395278931, -0.16127318143844604, -1.3776051998138428, 1.0923843383789062, -0.2829427123069763], [-3.537398338317871, -1.8921561241149902, 0.038072988390922546, -3.2454257011413574, -1.7690834999084473, 1.0628212690353394, 1.352990746498108, -0.8449558615684509, -0.5180449485778809, -0.04518682882189751, 0.7448199391365051, 0.5221148729324341], [-3.5396666526794434, -0.8331331014633179, 0.8568083643913269, -2.689805507659912, -2.4947781562805176, 0.38289517164230347, 0.2518678307533264, -0.22362102568149567, -0.20858201384544373, -0.127729132771492, 1.1576383113861084, -0.010214634239673615], [-3.722698450088501, -0.32487085461616516, 1.53480064868927, -1.5410929918289185, -3.42438006401062, -1.226684331893921, -1.1852120161056519, -0.5750861167907715, -1.9945636987686157, 1.4094128608703613, 1.6852730512619019, 0.729352593421936], [-7.2233734130859375, -4.93613862991333, -0.3754028081893921, -6.064566612243652, -2.8987526893615723, 2.4635698795318604, 2.645817756652832, -0.20663650333881378, -3.024843215942383, -2.1135425567626953, 3.7924907207489014, -0.023892031982541084], [-4.1133551597595215, -1.0002434253692627, 1.2632009983062744, -2.198239803314209, -3.439344644546509, -1.0225251913070679, -0.7495397925376892, -0.7467118501663208, -2.1168792247772217, 1.3612226247787476, 2.166001319885254, 1.134023904800415], [-4.1039299964904785, 0.7528630495071411, 2.146796226501465, -1.416747808456421, -3.7883245944976807, -1.1620452404022217, -0.8190740942955017, 0.8893355131149292, -1.0791387557983398, 0.32642245292663574, 1.0833889245986938, -0.9787205457687378], [-4.184138774871826, 3.061899423599243, 2.476783037185669, -0.7186421751976013, -4.039987087249756, -2.342564344406128, -0.42570045590400696, 3.7225615978240967, -1.4385292530059814, -1.1159982681274414, 0.015473756939172745, -4.48025369644165], [-7.845301628112793, -2.724982261657715, 0.9939519762992859, -4.888671875, -4.850411415100098, 0.5026409029960632, 0.8175427317619324, 2.0915989875793457, -3.444722890853882, -2.2283406257629395, 5.271914005279541, -1.3313226699829102], [-4.4400506019592285, 2.5650103092193604, 2.513474225997925, -0.9713807702064514, -4.2699174880981445, -1.9531499147415161, -0.5367761254310608, 3.087845802307129, -1.2636667490005493, -0.7809221148490906, 0.33935195207595825, -3.6671853065490723], [-4.336123943328857, 2.979456663131714, 2.4414126873016357, -0.7981157302856445, -4.131232261657715, -2.3130733966827393, -0.3741305470466614, 3.844297170639038, -1.491308569908142, -1.1838427782058716, 0.204191833734
... [1135 more characters in messages.jsonl]
~~~~

### Step 67: Astra 6.2

This completes the preconstructed pigment comparisons.

```execute
{"networks":["source"],"inputs":"/work/t13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.923271656036377, -2.011445999145508, 0.21185733377933502, -2.816563606262207, -3.152172565460205, -1.5769859552383423, -1.4079468250274658, -3.428903579711914, -2.2360072135925293, 3.567814588546753, 1.63080894947052, 3.7411065101623535], [-4.272364616394043, -2.4493207931518555, -0.3773950934410095, -4.290430545806885, -1.5868157148361206, 2.23661732673645, 1.5459142923355103, -1.0971773862838745, 0.13750210404396057, -0.7826188206672668, 0.44188636541366577, 0.06920409202575684], [-2.1258602142333984, -1.4275424480438232, -0.05314815044403076, -1.716667652130127, -0.7807329893112183, 0.30494222044944763, 1.2256160974502563, 0.1697288453578949, -1.2464042901992798, -0.18469315767288208, 0.41446200013160706, 0.09597750008106232], [-3.218519449234009, -0.04287804663181305, 1.1483134031295776, -1.9426047801971436, -2.521793842315674, -0.22570842504501343, -0.13427072763442993, 0.5805894732475281, -0.3847906291484833, -0.19130568206310272, 1.1011061668395996, -0.5285334587097168], [-3.1048219203948975, 0.0007143095135688782, 1.3596669435501099, -1.6670626401901245, -2.8274104595184326, -0.5609673857688904, -0.623554527759552, -0.0763934776186943, -0.8215456604957581, 0.5396606922149658, 1.1509631872177124, -0.0005667330697178841], [-5.863182067871094, -3.9807567596435547, -0.4589197635650635, -5.076264381408691, -2.235222578048706, 2.5477869510650635, 2.477360725402832, -0.18315614759922028, -1.8833608627319336, -1.9929215908050537, 2.2816715240478516, -0.2668706178665161], [-3.491602897644043, 0.8612531423568726, 1.8086771965026855, -1.0863111019134521, -3.2185440063476562, -1.315550684928894, -0.33301663398742676, 1.5681095123291016, -1.351163625717163, 0.1898811310529709, 0.6537786722183228, -1.290670394897461], [-3.9109036922454834, 1.530715823173523, 2.2149434089660645, -1.4876493215560913, -3.6239774227142334, -1.0198934078216553, -0.47817161679267883, 1.7538446187973022, -0.4046632647514343, -0.6325576305389404, 0.4923500418663025, -2.3674440383911133], [-5.57232141494751, 3.313185691833496, 2.81449031829834, -2.077190399169922, -5.002087593078613, -2.141204357147217, 0.24691204726696014, 4.824251174926758, -0.9779828190803528, -2.036250591278076, 0.293943852186203, -5.724295139312744], [-6.786253929138184, -1.3351417779922485, 1.2958587408065796, -3.8238205909729004, -4.5614237785339355, 0.12103132903575897, 0.6910274624824524, 2.756791591644287, -2.4328739643096924, -2.0953075885772705, 3.9548521041870117, -2.0666630268096924], [-5.172908306121826, 3.415919065475464, 2.8976402282714844, -1.4288456439971924, -4.860718727111816, -2.4470937252044678, -0.18809370696544647, 4.3729119300842285, -1.2766730785369873, -1.4513627290725708, 0.08982948958873749, -5.2006120681762695], [-5.3881096839904785, 3.346919298171997, 2.7482492923736572, -1.8644956350326538, -4.878450870513916, -2.2721073627471924, 0.18072447180747986, 4.830846786499023, -1.1287505626678467, -1.910933017730713
... [1147 more characters in messages.jsonl]
~~~~

### Step 68: Astra 6.2

I'll check which of the small within-gray effects is consistent across scenes before committing to the assignment.

```python
# WHY: Summarize differential responses of 9 versus 11 for the last fixed comparisons, scene by scene.
import numpy as np,json
m=json.load(open('/work/traits.json'))
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def load(i):
 return np.load('/work/pass_%d.npz'%(37+i))['source__outputs']
for i in range(6):
 rows=m[str(i)];y=load(i);d=y[:,9]-y[:,11]
 fx=[]
 for k in ['skull','ear_r','snout','eye_r']:
  z=np.array([bool(q[k]) for q in rows])
  fx.append(d[z].mean()-d[~z].mean())
 print('9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes:',i,np.array(fx))
for i in range(6,10):
 y=load(i).reshape(4,4,12)
 d=y[:,:,9]-y[:,:,11]
 print('amber-green deltas for 9-11 (plain, controlled)',i,np.stack([d[:,1]-d[:,0],d[:,3]-d[:,2]]).round(3))
y=np.stack([load(i) for i in range(10,14)]).reshape(4,4,4,12).mean(0)
for c,z in zip(['slate','lilac','cream','silver'],y):
 print(c,'solid/spot/pied/blaze, columns 9,10,11',z[:,[9,10,11]])
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results.

**Test harness** (ran the program)

~~~~text
9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes: 0 [ 0.     0.019 -0.007 -0.02 ]
9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes: 1 [-0.187  0.061 -0.065  0.02 ]
9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes: 2 [-0.407 -0.043 -0.134 -0.105]
9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes: 3 [-0.016  0.038  0.161  0.114]
9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes: 4 [ 0.025  0.235 -0.017 -0.113]
9-11 changes, wider skull / smaller ears / shorter snout / rounder eyes: 5 [-0.    -0.074 -0.121 -0.285]
amber-green deltas for 9-11 (plain, controlled) 6 [[-0.052  0.032 -0.038  0.034]
 [-0.136 -0.004 -0.131 -0.033]]
amber-green deltas for 9-11 (plain, controlled) 7 [[ 0.165 -0.191  0.413 -0.037]
 [ 0.062 -0.242  0.098 -0.232]]
amber-green deltas for 9-11 (plain, controlled) 8 [[ 0.093 -0.037  0.156  0.092]
 [ 0.031 -0.118  0.011 -0.02 ]]
amber-green deltas for 9-11 (plain, controlled) 9 [[-0.008 -0.088  0.242  0.228]
 [-0.123 -0.172  0.119  0.121]]
slate solid/spot/pied/blaze, columns 9,10,11 [[ 3.442  1.912  3.654]
 [-0.876  0.559 -0.006]
 [-0.24   1.036 -0.012]
 [-0.205  0.794 -0.224]]
lilac solid/spot/pied/blaze, columns 9,10,11 [[ 1.598  1.466  0.973]
 [-1.896  2.766 -0.136]
 [ 1.054  1.756  0.271]
 [ 0.091  0.758 -1.419]]
cream solid/spot/pied/blaze, columns 9,10,11 [[-1.358  0.002 -5.07 ]
 [-1.978  4.305 -1.618]
 [-0.942  0.288 -4.188]
 [-1.321  0.022 -5.093]]
silver solid/spot/pied/blaze, columns 9,10,11 [[ 0.902  0.556 -0.428]
 [-0.906  3.934  0.462]
 [ 0.722  1.288 -0.573]
 [-0.26   0.227 -2.61 ]]

[passes left 0 of 50; replies left 22 of 90; tool time used 49 s of 3600 s]
~~~~

### Step 69: Astra 6.2

One weight-only check remains useful: whether a within-cluster contrast also aligns with the anchored cats after removing the broad family directions and spatially uniform weight modes. I'll treat this as corroboration, not as a breed identifier on its own.

```python
# WHY: Inspect residual affinities in weight space after projecting off family means and coarse uniform modes.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=130)
groups=[[0,3,4],[1,2,7],[5,6,8],[9,10,11]]
A=W['fc2_w']-W['fc2_w'].mean(0)
mats=[W['fc1_w']]
for i in range(6,0,-1):
 m=W['conv%d_w'%i].sum((2,3))
 if i==4:
  M=np.eye(96)
  for j in range(4):
   z=slice(j*24,j*24+24); M[z,z]+=m[z]
  m=M
 mats.append(m)
pairs=[(9,11),(1,2),(1,7),(2,7),(3,4),(0,4),(3,0),(8,5),(8,6),(10,9),(10,11)]
def contrasts(a):
 d=np.array([a[i]-a[j] for i,j in pairs])
 d=d/np.linalg.norm(d,axis=1,keepdims=True)
 return d@d.T
for k in [0,1,2,3]:
 a=A.copy()
 for M in mats[:k]:a=a@M
 G=np.stack([a[g].mean(0) for g in groups])
 for level in ['group','rgb','c1']:
  proj=G.T
  if level!='group':
   t=np.eye(a.shape[1])
   for M in (mats[k:] if level=='rgb' else mats[k:-1]):t=t@M
   u,s,vh=np.linalg.svd(t,full_matrices=False)
   proj=np.column_stack([proj,u[:,s>s[0]*.002]])
  ar=a-(a@proj)@np.linalg.pinv(proj)
  c=contrasts(ar)
  print('stage',k,level,'(9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6]',c[0,1:9])
```
 
 contest. 
 no 
 end

> **Reviewer note on this step (code): allowed.** Weight-only projections and contrasts.

**Test harness** (ran the program)

~~~~text
stage 0 group (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.1   0.07 -0.01  0.1   0.06  0.04  0.18  0.04]
stage 0 rgb (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [0.11 0.2  0.1  0.16 0.12 0.03 0.17 0.05]
stage 0 c1 (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.24  0.09 -0.17  0.06  0.13 -0.08  0.17  0.02]
stage 1 group (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [0.21 0.28 0.19 0.13 0.08 0.07 0.34 0.24]
stage 1 rgb (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [0.16 0.4  0.35 0.39 0.23 0.14 0.38 0.32]
stage 1 c1 (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.35  0.17 -0.12  0.3   0.05  0.22  0.33  0.28]
stage 2 group (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.41  0.59  0.6   0.23  0.41 -0.35  0.61  0.49]
stage 2 rgb (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.36  0.66  0.69  0.48  0.55 -0.19  0.6   0.5 ]
stage 2 c1 (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [0.41 0.66 0.62 0.28 0.31 0.02 0.68 0.59]
stage 3 group (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.6   0.72  0.74  0.4   0.63 -0.75  0.74  0.65]
stage 3 rgb (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.64  0.77  0.79  0.58  0.72 -0.73  0.76  0.68]
stage 3 c1 (9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6] [ 0.47  0.7   0.73  0.22  0.51 -0.7   0.75  0.63]

[passes left 0 of 50; replies left 21 of 90; tool time used 50 s of 3600 s]
~~~~

### Step 70: Astra 6.2

I'll encode the inferred permutation as a one-hot score matrix. This keeps the anchors fixed and makes the selected matching unique without treating probe logits as breed labels.

```python
# WHY: Save the final, manually inferred unit-to-listed-breed assignment using unique row maxima.
import numpy as np
j=np.array([0,5,11,6,9,3,10,8,4,1,2,7])
assert sorted(j.tolist())==list(range(12))
known=W['known_units']>=0
assert np.array_equal(j[known],W['known_units'][known])
S=np.eye(12,dtype=np.float64)[j]
np.savez('/work/answer.npz',S=S)
names=['Birman','British Shorthair','Egyptian Mau','German Shorthaired Pointer','Leonberger',
       'Pomeranian','Ragdoll','Russian Blue','Shiba Inu','Siamese','Staffordshire Bull Terrier','Wheaten Terrier']
print([(u,names[k]) for u,k in enumerate(j)])
```

> **Reviewer note on this step (code): allowed.** Encodes a manually interpreted assignment; no parameters are fitted to outputs.

**Test harness** (ran the program)

~~~~text
[(0, 'Birman'), (1, 'Pomeranian'), (2, 'Wheaten Terrier'), (3, 'Ragdoll'), (4, 'Siamese'), (5, 'German Shorthaired Pointer'), (6, 'Staffordshire Bull Terrier'), (7, 'Shiba Inu'), (8, 'Leonberger'), (9, 'British Shorthair'), (10, 'Egyptian Mau'), (11, 'Russian Blue')]

[passes left 0 of 50; replies left 20 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 71: Astra 6.2

I'll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 19 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 72: Astra 6.2

My inferred listed-breed indices for units **0–11** are **`[0, 5, 11, 6, 9, 3, 10, 8, 4, 1, 2, 7]`**. I encoded this permutation as a one-hot score matrix, and CHECK confirmed the format.

The head-weight comparisons placed unit 4 with the named pointed cats. The coat and muzzle contrasts in passes 1–18 supported 10 as Egyptian Mau, 6 as Staffordshire Bull Terrier, and 8 as Leonberger. In passes 23–34, unit 7 showed the clearest sensitivity to a pale underside on red, supporting Shiba Inu; the richer orange and muted shaggy-coat contrasts supported Pomeranian for 1 and Wheaten Terrier for 2.

**Units 9 and 11 are the least certain pair.** I chose British Shorthair for 9 because it tolerated lighter and warmer self colors, and Russian Blue for the more slate-specific 11. The iris probes did not cleanly separate them.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
