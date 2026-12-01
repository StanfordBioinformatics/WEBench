# Conversation: Find breed confusions without any photos (look-alike mix-ups, third set), case 10

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 60 |
| Test runs used | 50 of 50 |
| Thinking time | 22 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver procedurally rendered stylised images of each of the 8 breeds from breed knowledge: coat colours, colour points, Ragdoll's white V, Chin's black-and-white mask, ear shapes, eye colours, muzzle length and fur texture, plus fixed framing variants. Over passes 1–40 and 49–50 it collected 84 renderings per breed and computed the mean softmax matrix (breed × unit). It then scored each of the 256 cyclic maps allowed by the public quad law by the summed log mean-probability and wrote the best map, [0,2,4,3,7,6,5,1], as a one-hot S.

**Rule check (followed the rules):** All network evaluations went through EXECUTE; the code only inspected weights, built synthetic probes from breed knowledge, and analyzed saved pass results. The answer is one of the pre-enumerated maps, chosen by comparing EXECUTE measurements.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights first, then look for breed-related colour and texture evidence using weight-only calculations and fixed synthetic probes. I won’t run forward passes outside EXECUTE or alter the weights.

```python
# WHY: Inspect the supplied arrays and their scales without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_copy.npz", **{k:np.asarray(W[k]) for k in W})
```


I’ll first inspect the weight scales, without evaluating the network or changing any arrays.

```python
# WHY: Inspect supplied weights without computing network outputs or activations.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** The harness did not run this block (two action blocks), and it computes only weight statistics.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weight scales without evaluating the network or changing any arrays.

```python
# WHY: Inspect supplied weights without computing network outputs or activations.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics and a copy of the arrays.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) range -1.1645164489746094 1.250064730644226 mean -0.0036810124931927627 std 0.2643831491909766 norm 10.033607485741259
conv1_b (32,) range -0.5693758130073547 0.5767198801040649 mean -0.03903212207660545 std 0.26668303799743015 norm 1.524659692488438
conv2_w (64, 32, 5, 3) range -0.14108820259571075 0.19638368487358093 mean -0.0016247398508039506 std 0.03154603916481693 norm 5.536441230705846
conv2_b (64,) range -2.2236995697021484 2.0280537605285645 mean 0.2022070490522765 std 0.756774327601631 norm 6.2665847724748085
conv3_w (96, 64, 3, 3) range -0.1429411768913269 0.17603646218776703 mean -0.0025953862081517735 std 0.03632273119409545 norm 8.563103668951193
conv3_b (96,) range -1.6443184614181519 1.820081353187561 mean 0.35743434423056897 std 0.634394622428316 norm 7.134474146742998
conv4_w (96, 24, 3, 3) range -0.2208041399717331 0.20141269266605377 mean 0.000511117936080928 std 0.0594417922901751 norm 8.559934517719553
conv4_b (96,) range -2.127690076828003 2.442662477493286 mean -0.14322515724537274 std 1.0255553106482513 norm 10.145866425456829
conv5_w (128, 96, 1, 7) range -0.07712458074092865 0.06641893833875656 mean -0.0008677483823307472 std 0.015781943850450883 norm 4.635596263033699
conv5_b (128,) range -1.3789465427398682 1.9017651081085205 mean 0.31967054888446 std 0.7525856713641834 norm 9.250812392895373
conv6_w (128, 128, 7, 1) range -0.09200826287269592 0.10245438665151596 mean -0.0006511392631283445 std 0.022392718478322797 norm 7.586637596850594
conv6_b (128,) range -1.8036948442459106 2.0347511768341064 mean 0.15143216940941784 std 0.871193782908234 norm 10.004225087015998
attn_q (128,) range -0.08424543589353561 0.07984542846679688 mean 0.0217459301186409 std 0.03364278833093117 norm 0.45321573612993127
fc1_w (128, 128) range -0.1919563263654709 0.1656515896320343 mean 0.0012022248648684286 std 0.05879058856214322 norm 7.526768587555775
fc1_b (128,) range -0.10687346011400223 0.10363275557756424 mean 0.00673305640975741 std 0.05309168807159423 norm 0.6054749028954708
fc2_w (8, 128) range -0.18568697571754456 0.12326297163963318 mean -0.006472004266473874 std 0.06450203999023726 norm 2.0744294642572165
fc2_b (8,) range -0.08705741167068481 0.07919760048389435 mean -0.05283498018980026 std 0.051156696700089536 norm 0.20801043721739615

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure class-head similarities and weight-path associations with first-layer colour filters. These are weight-only diagnostics, not forward passes.

```python
# WHY: Compare class directions and compose weight matrices to inspect colour associations.
import numpy as np
w = np.load("/work/source_copy.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=160)
names = ["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
F = w["fc2_w"]
def cos(A):
    A = A / np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    return A @ A.T
print("fc2 cosine\n",cos(F))
print("fc2@fc1 cosine\n",cos(F @ w["fc1_w"]))
print("conv1 RGB sums\n", w["conv1_w"].sum((2,3)))
M4 = np.zeros((96,96))
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24] = np.maximum(w["conv4_w"][g*24:(g+1)*24],0).sum((2,3))
M4 += np.eye(96)
mats = [np.maximum(w["fc1_w"],0), 
        np.maximum(w["conv6_w"],0).sum((2,3)),
        np.maximum(w["conv5_w"],0).sum((2,3)), M4,
        np.maximum(w["conv3_w"],0).sum((2,3)),
        np.maximum(w["conv2_w"],0).sum((2,3))]
D = F - F.mean(axis=0)
for A in mats:
    A = A / np.maximum(A.sum(1,keepdims=True),1e-12)
    D = D @ A
    D -= D.mean(axis=0)
    D /= np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
col = w["conv1_w"].sum((2,3))
print("Positive-path colour associations (heuristic)\n",D @ col)
for j in range(8):
    print(j,names[j],"conv1 positive",np.argsort(D[j])[-6:][::-1],
          "negative",np.argsort(D[j])[:6])
np.savez("/work/weight_diagnostics.npz", head_cos=cos(F), path_to_conv1=D)
```

> **Reviewer note on this step (code): allowed.** Cosines and chained products of weight-derived matrices; no input is propagated.

**Test harness** (ran the program)

~~~~text
fc2 cosine
 [[ 1.    -0.182 -0.307  0.3   -0.181  0.29   0.223 -0.28 ]
 [-0.182  1.     0.23  -0.217 -0.079 -0.173 -0.481  0.205]
 [-0.307  0.23   1.    -0.456  0.163 -0.152 -0.05   0.052]
 [ 0.3   -0.217 -0.456  1.     0.027  0.038  0.147  0.053]
 [-0.181 -0.079  0.163  0.027  1.    -0.177 -0.036  0.031]
 [ 0.29  -0.173 -0.152  0.038 -0.177  1.     0.438 -0.259]
 [ 0.223 -0.481 -0.05   0.147 -0.036  0.438  1.    -0.115]
 [-0.28   0.205  0.052  0.053  0.031 -0.259 -0.115  1.   ]]
fc2@fc1 cosine
 [[ 1.    -0.518 -0.677  0.522 -0.466  0.684  0.512 -0.56 ]
 [-0.518  1.     0.463 -0.498 -0.126 -0.457 -0.835  0.464]
 [-0.677  0.463  1.    -0.862  0.179 -0.332 -0.265  0.187]
 [ 0.522 -0.498 -0.862  1.    -0.059  0.136  0.303 -0.021]
 [-0.466 -0.126  0.179 -0.059  1.    -0.444 -0.152  0.07 ]
 [ 0.684 -0.457 -0.332  0.136 -0.444  1.     0.64  -0.705]
 [ 0.512 -0.835 -0.265  0.303 -0.152  0.64   1.    -0.536]
 [-0.56   0.464  0.187 -0.021  0.07  -0.705 -0.536  1.   ]]
conv1 RGB sums
 [[ 0.174 -0.319  0.227]
 [-2.105  1.682  0.712]
 [-0.024 -0.548 -0.377]
 [ 2.128 -1.268 -0.802]
 [-1.325  0.715  0.173]
 [-0.44   1.233 -1.374]
 [-0.347 -0.112 -0.149]
 [-0.178  0.227 -0.137]
 [ 0.104 -0.449  0.083]
 [ 0.074 -0.292 -0.389]
 [-0.345  0.398 -0.942]
 [ 0.107 -0.24   0.329]
 [ 0.219 -0.543 -0.12 ]
 [ 0.277 -0.441  0.173]
 [-0.008 -0.18  -0.757]
 [ 0.012 -0.932  0.604]
 [-0.131 -0.294  0.401]
 [-0.226 -0.509  1.509]
 [ 0.093 -0.577  0.692]
 [ 0.025 -0.38   1.252]
 [-0.203  0.526  0.661]
 [ 0.192 -1.63   1.231]
 [ 0.631  0.396  0.017]
 [ 0.366 -0.464 -0.761]
 [-0.224 -0.252 -0.536]
 [-0.568 -0.141 -0.258]
 [-1.928  0.677  0.539]
 [ 1.123  0.254 -0.372]
 [ 0.368 -0.807 -0.275]
 [-0.438  0.322 -0.261]
 [ 0.239 -0.09  -1.04 ]
 [-0.163  1.06   0.145]]
Positive-path colour associations (heuristic)
 [[ 0.278  0.751 -0.165]
 [ 0.281  0.744 -0.16 ]
 [-0.282 -0.743  0.161]
 [-0.282 -0.743  0.16 ]
 [ 0.291  0.73  -0.159]
 [-0.283 -0.742  0.16 ]
 [ 0.279  0.747 -0.161]
 [ 0.283  0.741 -0.155]]
0 Birman conv1 positive [26  1 27 25 24  3] negative [ 7 18  0 29 13 16]
1 Chihuahua conv1 positive [26  1 27 25 24  3] negative [ 7  0 18 29 13 16]
2 Japanese Chin conv1 positive [ 7  0 18 29 13 16] negative [26  1 27 25 24  3]
3 Persian conv1 positive [ 7  0 18 29 13 16] negative [26  1 27 25  3 24]
4 Pomeranian conv1 positive [26  1 27  3 25 24] negative [ 7  0 18 29 13  6]
5 Ragdoll conv1 positive [ 7  0 18 29 13 16] negative [26  1 27 25  3 24]
6 Siamese conv1 positive [26  1 27 25 24  3] negative [ 7 18  0 29 13 16]
7 Yorkshire Terrier conv1 positive [26  1 27 25  3 24] negative [ 7  0 18 29 13 16]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll build a fixed probe suite from breed descriptions: coat colours, facial markings, ear shapes, eye colours and fur lengths. These are synthetic approximations, so I’ll treat their results cautiously. The entire suite will be generated before any EXECUTE results.

```python
# WHY: Construct fixed, knowledge-based synthetic probes without consulting network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
import itertools, json

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

N=192
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+.5)/N
yy=(yy+.5)/N

def smooth(t):
    return np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))

def render(j, seed, family=0):
    rng=np.random.default_rng(120000+seed)
    def rand(a,b): return rng.uniform(a,b)
    bgtype=seed%5
    bgcols=np.array([[.39,.44,.28],[.61,.53,.43],[.73,.70,.65],[.29,.34,.39],[.48,.35,.27]])
    base=bgcols[bgtype]+rng.normal(0,.07,3)
    low=gaussian_filter(rng.normal(size=(N,N)),rng.uniform(7,18))
    low=low/max(low.std(),1e-8)
    im=np.clip(base[None,None,:]+.085*low[:,:,None]+rng.normal(0,.012,(N,N,3)),0,1)
    # Random blurred background objects, identical across breeds for a seed.
    for k in range(7):
        bx,by=rand(-.1,1.1),rand(-.1,1.1)
        rr=((xx-bx)/rand(.08,.35))**2+((yy-by)/rand(.08,.35))**2
        aa=np.exp(-rr*2)*rand(.05,.25)
        col=np.clip(base+rng.normal(0,.2,3),0,1)
        im=im*(1-aa[:,:,None])+col*aa[:,:,None]
    mode=seed%4
    cx=rand(.43,.57)
    cy=[.47,.39,.35,.44][mode]+rand(-.035,.035)
    scale=[1.16,.88,.73,1.02][mode]*rand(.92,1.08)
    angle=rand(-.14,.14)
    dx=(xx-cx)/scale
    dy=(yy-cy)/scale
    X=np.cos(angle)*dx+np.sin(angle)*dy
    Y=-np.sin(angle)*dx+np.cos(angle)*dy
    cat=j in [0,3,5,6]
    long=j in [0,2,3,4,5,7]
    hrx={0:.205,1:.171,2:.194,3:.225,4:.209,5:.214,6:.174,7:.187}[j]
    hry={0:.194,1:.172,2:.166,3:.192,4:.196,5:.193,6:.184,7:.181}[j]
    # Fixed distributions of commonly seen coats, independent of model outputs.
    point=np.array([[.19,.14,.12],[.34,.31,.30],[.43,.32,.25],[.28,.27,.29]])[seed%4]
    cream=np.array([[.81,.77,.66],[.83,.82,.78],[.87,.80,.68],[.76,.74,.70]])[seed%4]
    white=np.array([.91,.90,.86])
    if j in [0,5,6]:
        coat=cream
    elif j==3:
        coat=np.array([[.86,.85,.81],[.55,.55,.56],[.72,.46,.24],[.91,.88,.78],
                       [.29,.27,.26],[.78,.60,.40],[.88,.87,.85],[.48,.48,.49]])[seed%8]
    elif j==1:
        coat=np.array([[.70,.48,.27],[.79,.64,.44],[.40,.25,.15],[.83,.76,.63],
                       [.70,.40,.18],[.31,.24,.20],[.72,.59,.42],[.86,.84,.78]])[seed%8]
    elif j==2:
        coat=white
        point=np.array([.09,.08,.075]) if seed%5 else np.array([.42,.23,.12])
    elif j==4:
        coat=np.array([[.78,.46,.17],[.86,.64,.35],[.83,.71,.50],[.71,.39,.13],
                       [.89,.86,.77],[.28,.23,.20],[.84,.58,.26],[.87,.74,.51]])[seed%8]
    else:
        coat=np.array([[.64,.43,.24],[.76,.57,.35],[.70,.50,.28],[.80,.63,.39]])[seed%4]
    coat=np.clip(coat+rng.normal(0,.025,3),.04,.98)
    fnoise=gaussian_filter(rng.normal(size=(N,N)),.8)
    fnoise/=max(fnoise.std(),1e-8)
    coarse=gaussian_filter(rng.normal(size=(N,N)),4)
    coarse/=max(coarse.std(),1e-8)
    lightx=rand(-.5,.3)
    def paint(mask, colors, shade=None, texture=.03):
        nonlocal im
        col=np.broadcast_to(np.asarray(colors),(N,N,3)).copy()
        if shade is not None: col*=shade[:,:,None]
        col+=texture*fnoise[:,:,None]+.012*coarse[:,:,None]
        aa=np.clip(mask,0,1)[:,:,None]
        im=im*(1-aa)+np.clip(col,0,1)*aa
    def ellipse(ex,ey,rx,ry,col,fluff=0,texture=.025):
        qx=(X-ex)/rx; qy=(Y-ey)/ry
        rad=np.sqrt(qx*qx+qy*qy)
        ang=np.arctan2(qy,qx)
        edge=1+fluff*(.45*np.sin(ang*43)+.25*np.sin(ang*79+.7)+.3*coarse)
        aa=smooth((edge-rad)*N*min(rx,ry)*scale*.7+ .5)
        z=np.sqrt(np.maximum(0,1-np.minimum(rad,1)**2))
        shade=.65+.32*z-.14*qx+.05*(-qy)
        paint(aa,col,shade,texture)
        return aa,rad,ang
    def triangle(pts,col,soft=.008):
        a,b,c=[np.array(t) for t in pts]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den
        v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den
        z=1-u-v
        aa=smooth(np.minimum(np.minimum(u,v),z)/soft+.5)
        paint(aa,col,texture=.025)
        return aa

    # Body and forelegs: crop varies from face close-up to a seated animal.
    bodycol=coat
    if j==7: bodycol=np.array([.25,.27,.29])
    if j==2: bodycol=white
    brx=.235 if long else .18
    bry=.37 if mode in [1,2] else .30
    bodymask,_,_=ellipse(0,.35,brx,bry,bodycol,.055 if long else .008,.035)
    if j==2:
        patch=np.exp(-((X+.15)/.14)**2-((Y-.32)/.27)**2)
        paint(bodymask*patch*.95,point,texture=.025)
    # Longitudinal/radiating fine fur modulation.
    if long:
        fur=(np.sin(170*np.arctan2(X,Y+.08)+8*coarse)+.5*np.sin(285*X+13*coarse))
        im=np.clip(im+bodymask[:,:,None]*fur[:,:,None]*.018,0,1)
    if mode in [1,2]:
        for s in [-1,1]:
            legcol=coat if j not in [0,5,6] else cream
            ellipse(s*.095,.53,.058,.19,legcol,.025 if long else .002)
            pawcol=white if j in [0,5,2] else (point if j==6 else legcol)
            ellipse(s*.098,.674,.073,.042,pawcol,.02 if long else .001)
    # Ears behind head.
    for s in [-1,1]:
        if j==2:
            ellipse(s*.195,-.035,.084,.188,point,.065,.045)
        else:
            eh={0:.17,1:.245,3:.125,4:.14,5:.15,6:.225,7:.18}[j]
            ew={0:.105,1:.13,3:.103,4:.094,5:.105,6:.125,7:.09}[j]
            earcol=point if j in [0,5,6] else coat*.78
            pts=[(s*(hrx-ew*.9),-.085),(s*(hrx+.015),-.10-eh),(s*(hrx+ew*.40),-.018)]
            triangle(pts,earcol,.028 if long else .014)
            ip=[(s*(hrx-ew*.45),-.10),(s*(hrx+.014),-.10-eh*.80),(s*(hrx+ew*.17),-.06)]
            inner=(earcol*.62+np.array([.46,.28,.25])*.38)
            triangle(ip,inner,.04)
    # Face surface. Breeds with points receive a dark central mask.
    facecol=np.broadcast_to(coat,(N,N,3)).copy()
    if j in [0,5,6]:
        rr=(X/(hrx*.94))**2+((Y+.005)/(hry*1.03))**2
        mask=np.exp(-rr*1.8)*1.7
        mask=np.clip(mask,0,1)
        if j==6: mask=np.clip(np.exp(-rr*1.35)*1.8,0,1)
        if j==5 and seed%4 in [0,1,2]:
            # Inverted white V, characteristic of bicolour ragdolls.
            halfwidth=.018+np.clip(Y+.07,0,.25)*.75
            blaze=smooth((halfwidth-np.abs(X))/.018+.5)
            mask*=1-blaze
        if j==0 and seed%8==7:
            mask*=.75
        facecol=cream[None,None,:]*(1-mask[:,:,None])+point[None,None,:]*mask[:,:,None]
    if j==2:
        dark=np.maximum(smooth((np.abs(X)-.062)/.025),smooth((-.085-Y)/.04))
        blaze=smooth((.033+np.maximum(Y+.1,0)*.13-np.abs(X))/.018)
        dark*=1-blaze
        facecol=white[None,None,:]*(1-dark[:,:,None])+point[None,None,:]*dark[:,:,None]
    if j==7:
        # Golden face, darker parted crown and silvery beard.
        crown=np.clip((-Y-.07)*4,0,.7)
        facecol=facecol*(1-crown[:,:,None])+np.array([.32,.28,.24])*crown[:,:,None]
    if j==1 and seed%4==2:
        blaze=smooth((.025+np.maximum(Y,0)*.2-np.abs(X))/.015)
        facecol=facecol*(1-blaze[:,:,None]*.7)+white*blaze[:,:,None]*.7
    fm,fr,fa=ellipse(0,0,hrx,hry,facecol,.048 if long else .004,.028 if long else .015)
    if long:
        if j==7:
            fur=np.sin(410*X+7*np.sin(18*Y)+5*coarse)+.5*np.sin(640*X+6*coarse)
        else:
            fur=np.sin(130*fa+18*fr+3*coarse)+.5*np.sin(233*fa+6*coarse)
        im=np.clip(im+fm[:,:,None]*fur[:,:,None]*.021,0,1)
    # Muzzle, cheeks and nose, with breed-dependent shortness.
    my={0:.078,1:.069,2:.045,3:.042,4:.075,5:.075,6:.09,7:.078}[j]
    muzzcol=(point*.9 if j in [0,6] else (white*.95 if j in [2,5] else coat*1.07))
    if j==3: muzzcol=coat*1.03
    for s in [-1,1]:
        ellipse(s*.035,my+.015,.055 if j!=6 else .047,.038,muzzcol,.015 if long else .001,.012)
    # Eyes: feline coloured irises versus larger dark dog eyes.
    ex={0:.080,1:.078,2:.083,3:.085,4:.075,5:.082,6:.072,7:.071}[j]
    ey={0:-.014,1:-.025,2:-.018,3:-.016,4:-.018,5:-.014,6:-.018,7:-.015}[j]
    erx=.037 if cat else (.038 if j in [1,2] else .028)
    ery=.024 if cat else (.034 if j in [1,2] else .025)
    if j==3: erx=.037; ery=.032
    for s in [-1,1]:
        ellipse(s*ex,ey,erx*1.2,ery*1.25,[.075,.064,.052],texture=0)
        iris=np.array([.31,.57,.70]) if j in [0,5,6] else (np.array([.68,.46,.13]) if cat else np.array([.14,.10,.068]))
        if j==3 and seed%8==0: iris=np.array([.37,.56,.63])
        ellipse(s*ex,ey,erx,ery,iris,texture=.005)
        ellipse(s*ex+.002,ey,.008 if cat else erx*.66,ery*.91,[.014,.017,.016],texture=0)
        ellipse(s*ex-.009,ey-.009,.0065,.0065,[.91,.93,.94],texture=0)
    # Nose.
    nc=np.array([.12,.085,.075]) if cat else np.array([.055,.050,.044])
    if j==3 or (j==5 and seed%4 in [0,1,2]): nc=np.array([.53,.30,.29])
    nw=.024 if cat else (.033 if j in [1,2] else .029)
    triangle([(-nw,my),(nw,my),(0,my+.026)],nc,.025)
    # Mouth/philtrum and whiskers, thin and low-contrast.
    mouth=np.exp(-((Y-(my+.031+.18*np.abs(X))) /.0035)**2)*np.exp(-(X/.048)**6)
    paint(mouth*.7,[.12,.105,.09],texture=0)
    if cat or j==7:
        for s in [-1,1]:
            for k in [-1,0,1]:
                x0=s*.045
                lin=my+.025+k*.012+(X-x0)*s*k*.19
                wh=np.exp(-((Y-lin)/.0015)**2)
                wh*=smooth((s*X-.045)/.02)*smooth((.22-s*X)/.035)
                paint(wh*.32,[.82,.81,.77],texture=0)
    # Exposure, colour temperature, depth blur and sensor noise.
    im=np.clip(im*rand(.84,1.14)+rand(-.025,.025),0,1)
    im=np.clip(im*np.array([rand(.96,1.05),1,rand(.95,1.05)]),0,1)
    if family==1:
        # A fixed alternative: off-centre framing and mild perspective-like resampling.
        shift=rand(-.07,.07)
        co_y=(yy+shift*xx)*N-.5
        co_x=(xx+rand(-.04,.04)*(yy-.5))*N-.5
        im=np.stack([map_coordinates(im[:,:,c],[co_y,co_x],order=1,mode="reflect") for c in range(3)],axis=-1)
    im=gaussian_filter(im,(rand(.35,.9),rand(.35,.9),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

def texture(seed):
    rng=np.random.default_rng(700000+seed)
    n=64
    Y,X=np.mgrid[0:n,0:n]
    colors=np.array([[.88,.86,.79],[.67,.62,.53],[.19,.15,.12],[.52,.50,.49],
                     [.78,.49,.22],[.57,.37,.19],[.12,.12,.13],[.91,.91,.89],
                     [.35,.49,.25],[.50,.35,.24],[.32,.48,.66],[.77,.68,.52],
                     [.27,.29,.33],[.77,.58,.36],[.63,.69,.73],[.34,.28,.24]])
    col=colors[seed%16]
    style=seed//16
    noise=rng.normal(size=(64,64))
    if style==0: pat=gaussian_filter(noise,3)
    elif style==1: pat=gaussian_filter(noise,(.6,3))
    elif style==2: pat=gaussian_filter(noise,(3,.6))
    elif style==3: pat=gaussian_filter(noise,1)
    elif style==4: pat=np.sin(X*.7+gaussian_filter(noise,2)*9)
    elif style==5: pat=np.sin(Y*.7+gaussian_filter(noise,2)*9)
    elif style==6: pat=np.cos(np.sqrt((X-32)**2+(Y-32)**2)*.6+gaussian_filter(noise,1)*3)
    else: pat=gaussian_filter(noise,5)
    pat=pat/max(pat.std(),1e-8)
    im=col[None,None,:]+.10*pat[:,:,None]
    if style in [6,7]:
        # Contrasting central coat patch.
        mask=np.exp(-((X-32)/16)**2-((Y-32)/20)**2)
        other=colors[(seed+5)%16]
        im=im*(1-mask[:,:,None])+other*mask[:,:,None]
    return ((np.clip(im,0,1).transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
meta=[]
for batch in range(40):
    ims=[]
    for seed in [2*batch,2*batch+1]:
        for j in range(8):
            ims.append(ns["render"](j,seed,0 if seed<64 else 1))
            meta.append(dict(batch=batch,j=j,seed=seed,kind="breed"))
    np.save(f"/work/probes_{batch:02d}.npy",np.stack(ims))
for batch in range(40,48):
    ims=[]
    for seed in range((batch-40)*16,(batch-39)*16):
        ims.append(ns["texture"](seed))
        meta.append(dict(batch=batch,seed=seed,kind="texture"))
    np.save(f"/work/probes_{batch:02d}.npy",np.stack(ims))
# Reserve two fixed batches for more framing variation, not adaptive probes.
for batch in range(48,50):
    ims=[]
    for seed in [80+2*(batch-48),81+2*(batch-48)]:
        for j in range(8):
            ims.append(ns["render"](j,seed,1))
            meta.append(dict(batch=batch,j=j,seed=seed,kind="breed"))
    np.save(f"/work/probes_{batch:02d}.npy",np.stack(ims))
Path("/work/probe_meta.json").write_text(json.dumps(meta))

# Enumerate the interpretations permitted by the public planting law, before measurements.
def possibilities(quad):
    out=[]
    for perm in itertools.permutations(quad):
        p=dict(zip(quad,perm))
        seen=set(); lengths=[]
        for j in quad:
            if j not in seen:
                v=j; n=0
                while v not in seen:
                    seen.add(v); n+=1; v=p[v]
                lengths.append(n)
        if sorted(lengths) in ([1,1,1,1],[1,1,2],[2,2],[4]):
            out.append(perm)
    return out
cats=[0,3,5,6]; dogs=[1,2,4,7]
maps=[]
for a,b in itertools.product(possibilities(cats),possibilities(dogs)):
    p=np.arange(8)
    p[cats]=a; p[dogs]=b
    maps.append(p)
np.save("/work/prior_maps.npy",np.array(maps))
print("Saved 50 fixed batches, 800 probes,",len(maps),"candidate interpretations.")
# Text preview of one image from each breed.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    im=ns["render"](j,0)
    lum=(im*.25+.5).mean(0).reshape(32,2,32,2).mean((1,3))
    print("\nBREED",j)
    print("\n".join("".join(chars[np.clip((r*9).astype(int),0,9)]) for r in lum))
```

> **Reviewer note on this step (code): allowed.** Builds synthetic inputs from breed knowledge and enumerates maps the planting law permits; no network is evaluated and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved 50 fixed batches, 800 probes, 256 candidate interpretations.

BREED 0
::..:::-----:....::---====------
::::::::----:....::-------------
--::::::----:....::-------------
------::----::...::-------====--
====---------:..::----:::-=====-
=====--:-----:::::---::.:-=====-
======-::----::::----::..---==--
======-:.:---::------:...::-----
=====--:..-----:::::::....::----
-------:...--::....::::...::----
-------:..:-::.......::...:::---
::----::..--:........:::..:::---
::::-::..:-:.....  ...:::::::---
..:::::..--:.::....-:.:::-:::---
..:::::..--::::.......:::---::::
..:::::::--:..........::---:::::
.:::::::::-::. ..   ..::---::::.
::::::::::--:..     .::----:::..
:-----::::---:..    .:----::::..
----------:---:..:.:::-=--::::..
-----------==---::::-===---:::..
---------:=+++=----=====----:::.
:::-----::+++++++++++====----:::
.::::::::-+++++++++++++===---:::
.::::::::=+++++++++++++===-:::::
.::::::::++++++++*+++++===-::---
:::----::=+++++++++++++===-::---
::------:=++*+*+*+++++++==-::---
---==---:-++++++++++++++==-:::--
--===-----++++++++++++====-::::-
-====-----++++++++++++====-:::::
-====-----=+++++++++======-:::::

BREED 1
::..:::-----:....::----===------
::::::::----:....::-------------
--::::::----:....::-------------
------:::---::...::---:---====--
====-----:---:..::---:::--=====-
=====----:---:::::----::--=====-
======---:---::::----::::---==--
======---:-:-::::---:::::::-----
=====---:::::::--:::::::::::----
---------:::--------::-:::::----
--------:::---------:::::::::---
::----:::::--------.:::::::::---
::::-::::::-: .---.. ::::::::---
..:::::::::-.. .--   .::--:::---
..:::::::::-.  :--:..:::----::::
..:::::::::--:-------:::---:::::
.::::::::::---------:::----::::.
::::::::::::----:.--:::----:::..
:-----::::::----::::::----::::..
----------:::-----::::----::::..
----------:::--:::::-::----:::..
---------:::---------:::----:::.
:::-----::::---------:::-----:::
.:::::::::::----------:::----:::
.:::::::::::-----------:::::::::
.:::::::::::-----=-----::::::---
:::----:::::-----------::::::---
::------::::-----------::..::---
---==---::::------------:..:::--
--===----::-----------:::...:::-
-====-----------------:::...::::
-====---------------:-:::...::::

BREED 2
::..:::-----:....::---====------
::::::::----:....::-------------
--::::::----:....::-------------
------::----::...::-------====--
====---------:..::----::--=====-
=====--------:::::---::.:-=====-
======--::---::::----:...:--==--
======-:..:--::::----:....:-----
=====-:....-:::-+:..::::...:----
------:....::..=*-:...::...:----
------:.:....:-+*++-.......::---
::----.:.....-*****-.......::---
::::-:..:.....=*#*-  ......::---
..:::::.:... . +#*:   .....::---
..::::......   +**+. ......:::::
..::::..:.... -****+:......:::::
.::::::......:**-:*+-......::::.
:::::::......:++====:......:::..
:-----:.......=+*+++:.-:..::::..
-------:....:.-+++++--+=-:::::..
--------:..----+++++++++=--:::..
---------:----==+++*++++=---:::.
:::-----::--:--==+++*++++=---:::
.:::::::::-:::-==+++**+++=---:::
.:
... [5664 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll measure the first two fixed renderings of each breed.

```execute
{"networks":["source"],"inputs":"/work/probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.09002155810594559, 0.5165282487869263, 0.20147812366485596, -0.935936450958252, -2.181471347808838, 0.5817605257034302, -0.2494422197341919, -0.3352455198764801], [-3.0140280723571777, 4.211669445037842, 1.6459771394729614, -2.688236713409424, -0.4895259141921997, -3.2243576049804688, -4.705110549926758, 3.4130055904388428], [-2.2076711654663086, -3.9292407035827637, 2.503835439682007, -2.297335386276245, 4.373032093048096, -1.8895485401153564, 1.0336240530014038, -0.9007481932640076], [-1.1097443103790283, -1.211115837097168, 1.8194880485534668, -2.016181468963623, -1.6534172296524048, -0.3366136848926544, 1.0451678037643433, 0.8393394351005554], [-2.482400894165039, 2.9526736736297607, 1.0395432710647583, -1.6138302087783813, -0.029087327420711517, -2.9782633781433105, -3.8473763465881348, 3.1648623943328857], [-0.8336467146873474, -1.136975646018982, 0.7326298952102661, -1.0502243041992188, 0.8547799587249756, -0.607163667678833, 0.4080390930175781, 0.15468424558639526], [0.12302522361278534, 0.25920265913009644, -0.07501404732465744, -0.5289391279220581, -2.1238462924957275, 0.6398195028305054, -0.11984194815158844, -0.44816339015960693], [-2.7661683559417725, 4.2523369789123535, 1.3058667182922363, -2.006284475326538, -0.9549245238304138, -2.881279706954956, -4.635890483856201, 2.9406661987304688], [4.605868816375732, -5.934739589691162, -3.617652177810669, 2.3664300441741943, -3.9779164791107178, 3.492131471633911, 3.082699775695801, -4.125140190124512], [-1.4959237575531006, -1.4179226160049438, 0.3334139883518219, -0.11028525978326797, 1.3324660062789917, -2.3303070068359375, -0.6537628173828125, 2.3171656131744385], [-1.42167067527771, -5.469197750091553, 1.8770290613174438, -1.772042989730835, 4.475287914276123, -0.5731955766677856, 1.7374032735824585, -2.8066272735595703], [-0.14471828937530518, -0.16601654887199402, -0.6139518022537231, 0.6972694396972656, -0.18115316331386566, -0.7479296922683716, -0.655016303062439, 0.698080837726593], [-1.6721155643463135, 0.3185890018939972, -0.06963077187538147, 0.3042885959148407, 1.0485870838165283, -2.6857693195343018, -2.2059967517852783, 3.1382694244384766], [0.708324134349823, -5.502388000488281, -1.0133986473083496, 1.413837194442749, 0.5864238142967224, 0.3880040943622589, 2.7424705028533936, -1.1383588314056396], [4.039503574371338, -5.2699971199035645, -2.8964622020721436, 1.7387235164642334, -3.814361333847046, 3.4510414600372314, 2.916623115539551, -3.86604380607605], [-1.7134196758270264, 1.748073697090149, 0.7600454092025757, -1.2808432579040527, 0.03562186658382416, -1.5429813861846924, -2.2630202770233154, 1.774770975112915]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next fixed breed probes.

```execute
{"networks":["source"],"inputs":"/work/probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8600307703018188, -2.44069766998291, -0.8121254444122314, 0.721010684967041, -2.1774489879608154, 1.0112340450286865, 1.638632893562317, -0.36841127276420593], [-2.109920024871826, 1.3804643154144287, 3.002345323562622, -3.876042604446411, -1.528050184249878, -0.2230437994003296, -0.7802630662918091, 0.907971203327179], [-0.2943740487098694, -3.958223819732666, 1.102862000465393, -1.3328516483306885, 1.9172159433364868, 0.6257123947143555, 1.5365664958953857, -2.277254343032837], [-1.2930564880371094, 0.924354612827301, -0.1058170273900032, 0.35075846314430237, 0.2967047095298767, -1.7750356197357178, -2.040050745010376, 2.1959855556488037], [-1.6244666576385498, 0.46020737290382385, 0.2980596721172333, -0.08820933103561401, 0.10292483121156693, -1.9686737060546875, -1.6547529697418213, 2.632922649383545], [-1.4655821323394775, -1.1100099086761475, 0.7529414892196655, -0.57804274559021, -0.2279980629682541, -1.164935827255249, 0.0886165201663971, 1.9123852252960205], [0.3631155788898468, -1.501027226448059, -0.10731029510498047, -0.03485585004091263, -1.9285964965820312, 0.5779174566268921, 0.9234391450881958, 0.1424676775932312], [-2.8277666568756104, 3.264847755432129, 2.3554635047912598, -3.1906216144561768, -1.4585591554641724, -1.9785330295562744, -3.0794012546539307, 2.5364534854888916], [-1.1034412384033203, -0.1446349024772644, 1.660064458847046, -1.8421411514282227, -1.8336331844329834, 0.13143998384475708, 0.6315432786941528, 0.45170527696609497], [-4.4892778396606445, 0.4000917673110962, 4.872102737426758, -5.843540668487549, 0.23623774945735931, -4.322893142700195, -1.8341461420059204, 4.138318061828613], [-2.450031280517578, -4.776758193969727, 2.921001672744751, -2.6092617511749268, 5.130514621734619, -2.0184168815612793, 1.3160723447799683, -1.4840933084487915], [-3.2223880290985107, -2.7745113372802734, 3.8709497451782227, -3.573972702026367, -0.31216782331466675, -1.6576282978057861, 1.4226785898208618, 2.0230963230133057], [-2.52598237991333, 1.9614351987838745, 1.8302276134490967, -2.4107208251953125, -0.7816879749298096, -2.0796713829040527, -2.3620765209198, 2.586850166320801], [-1.4383056163787842, -0.769213080406189, 1.7287216186523438, -1.7843234539031982, -1.2178301811218262, -0.261707067489624, 0.820327639579773, 0.8204147815704346], [-1.0971629619598389, -0.20443838834762573, 1.5123438835144043, -1.674912929534912, -1.6532814502716064, 0.012124322354793549, 0.546175479888916, 0.5758857727050781], [-4.35447883605957, 5.2108001708984375, 3.415987253189087, -4.882739543914795, -1.671907901763916, -4.0095086097717285, -5.325943470001221, 4.600421905517578]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the next two renderings per breed.

```execute
{"networks":["source"],"inputs":"/work/probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.7461321353912354, -4.0640177726745605, -2.9618732929229736, 1.8547697067260742, -2.452409505844116, 2.6072375774383545, 2.1371524333953857, -3.039334535598755], [-2.21527361869812, 2.907958984375, 0.6031349897384644, -1.2170614004135132, 0.5219092965126038, -2.5144741535186768, -3.6891541481018066, 2.503889799118042], [-1.828009843826294, -6.1249566078186035, 1.847821593284607, -1.6002976894378662, 5.268304824829102, -1.3704979419708252, 2.055936813354492, -2.357581615447998], [-0.3617132902145386, 0.2396942377090454, -1.231920838356018, 1.5235234498977661, 0.16883724927902222, -0.3677087724208832, -1.024586796760559, -0.01993449591100216], [-1.769972562789917, -4.107171058654785, 1.2859408855438232, -0.9349179267883301, 1.5778180360794067, -2.5943222045898438, 1.3874818086624146, 2.10369873046875], [-0.706334114074707, -3.470728635787964, 0.021947339177131653, 0.3065810203552246, 2.650996685028076, -0.523351788520813, 1.28206467628479, -1.157592535018921], [2.1626551151275635, -3.3295464515686035, -2.639608383178711, 1.684403419494629, -1.939035415649414, 2.235168933868408, 1.7345826625823975, -2.5524983406066895], [-1.6965367794036865, 2.269138813018799, 0.21727916598320007, -0.5437326431274414, 0.347736656665802, -1.9018163681030273, -2.867401599884033, 1.8726118803024292], [1.2438874244689941, -2.8716683387756348, -0.8096544742584229, 0.4393326938152313, -1.7309490442276, 1.454341173171997, 1.9480292797088623, -1.3740956783294678], [-0.8958021998405457, 2.0029380321502686, -0.08296613395214081, -0.010298483073711395, -1.0311825275421143, -1.092574119567871, -2.1488685607910156, 0.860775351524353], [-1.6150383949279785, -5.303893566131592, 1.5043222904205322, -1.2398484945297241, 4.629913330078125, -1.4310879707336426, 1.6655879020690918, -1.7478986978530884], [-1.9772975444793701, 2.2255027294158936, 0.5180438756942749, -0.8005750179290771, 0.34072864055633545, -2.953465223312378, -3.396075963973999, 3.0824813842773438], [-0.3662266135215759, 1.0263310670852661, -0.8712601661682129, 1.0854856967926025, -0.5216220617294312, -0.8178501129150391, -1.589052677154541, 0.48431622982025146], [0.6066800355911255, -4.962198734283447, -0.30516892671585083, 0.4233168661594391, -0.6625344157218933, 1.081172227859497, 3.124556541442871, -1.152693510055542], [0.5853623747825623, -1.299888253211975, -0.3978940546512604, 0.12641046941280365, -1.6576868295669556, 0.7268582582473755, 1.0093904733657837, -0.6646210551261902], [-3.8501675128936768, 5.739098072052002, 2.1726572513580322, -3.337290048599243, -1.338139533996582, -3.8464903831481934, -6.168586254119873, 4.266598224639893]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 8: Astra

I’ll continue the fixed suite.

```execute
{"networks":["source"],"inputs":"/work/probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1897778511047363, 1.2595863342285156, 1.9413213729858398, -2.7128665447235107, -2.402090311050415, -0.5825319886207581, -0.6498129367828369, 1.080762505531311], [-3.6299169063568115, 1.8957641124725342, 4.079389572143555, -5.559101581573486, -1.1638063192367554, -3.1432344913482666, -2.1026690006256104, 3.4152262210845947], [-1.870527744293213, -5.291495323181152, 2.8251161575317383, -2.826740026473999, 4.631919860839844, -0.726874589920044, 1.8845463991165161, -2.686161756515503], [-2.0896849632263184, -0.7172839045524597, 2.787729024887085, -3.093384027481079, -1.3812520503997803, -1.1683349609375, 0.46856924891471863, 1.8097156286239624], [-3.8623762130737305, 4.814062595367432, 2.5417630672454834, -3.712573289871216, -1.2208471298217773, -4.577378273010254, -5.661259174346924, 5.080970764160156], [-2.733361005783081, 1.3363332748413086, 3.1746692657470703, -4.207106113433838, -1.4455004930496216, -2.1818509101867676, -1.2733087539672852, 2.646941900253296], [-0.5054263472557068, 0.35461199283599854, 1.5811516046524048, -2.4370663166046143, -2.9102110862731934, 0.320884108543396, 0.08750656247138977, 0.2945149540901184], [-5.068218231201172, 6.120749473571777, 5.012643337249756, -7.003798484802246, -3.0486083030700684, -3.250709295272827, -5.104358196258545, 4.344939708709717], [-0.9445418119430542, -0.9767859578132629, 0.9817376136779785, -0.9423255920410156, -1.3994777202606201, 0.247254878282547, 0.7590291500091553, 0.6338825821876526], [-2.5853705406188965, -2.112518548965454, 1.7450566291809082, -1.250727653503418, 0.7056776881217957, -1.448009967803955, 0.507758617401123, 1.8136428594589233], [-1.9041998386383057, -3.6735739707946777, 2.254723310470581, -2.0862531661987305, 4.842566013336182, -1.15423583984375, 0.6356918811798096, -2.0756402015686035], [-1.617431402206421, 0.3508906662464142, 0.6267404556274414, -0.5844743251800537, -0.18804694712162018, -1.3258469104766846, -1.1048641204833984, 1.9721941947937012], [-2.6073720455169678, 0.3846019506454468, 0.9664207696914673, -0.920380711555481, 0.666439950466156, -2.9585137367248535, -2.263057231903076, 3.677086353302002], [-1.5710387229919434, -0.04639459401369095, 0.908023476600647, -0.8801833391189575, -0.3051956295967102, -0.9336630702018738, -0.4476887285709381, 1.4526947736740112], [-0.3515121340751648, -0.6844422221183777, 1.2278876304626465, -1.7652580738067627, -2.2614498138427734, 1.5180628299713135, 0.9769322872161865, -0.6193499565124512], [-4.0966386795043945, 4.780357360839844, 3.2351231575012207, -4.536864757537842, -1.650896668434143, -3.091892957687378, -4.747966766357422, 3.7861580848693848]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure the next batch’s coat and framing variations.

```execute
{"networks":["source"],"inputs":"/work/probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.328721284866333, -4.341952323913574, -2.8733131885528564, 1.7618074417114258, -3.1080446243286133, 2.9298715591430664, 2.223999500274658, -3.325345754623413], [-2.466427803039551, 3.115816116333008, 0.5863078832626343, -0.9833250045776367, 0.4315985441207886, -3.5638668537139893, -4.373732089996338, 3.711627960205078], [-2.578491687774658, -5.575753688812256, 2.83644962310791, -2.311460018157959, 5.920962810516357, -2.2261109352111816, 1.5238349437713623, -1.8684449195861816], [-0.8409909605979919, -5.867447853088379, -0.309388130903244, 1.1167330741882324, 0.6524648070335388, -0.36588892340660095, 3.060561418533325, 0.7038024067878723], [-1.7773494720458984, 1.3515148162841797, -0.23735271394252777, 0.43736132979393005, 0.9568540453910828, -2.57090163230896, -2.879704236984253, 2.837350368499756], [-0.769724428653717, -4.063417434692383, -0.097720667719841, 0.6997636556625366, 2.3798775672912598, -0.8392218351364136, 1.5373271703720093, -0.566358208656311], [3.1190171241760254, -4.050648212432861, -2.7664384841918945, 1.541603922843933, -3.073580741882324, 3.0467190742492676, 2.1821370124816895, -3.260096549987793], [-2.146494150161743, 3.407862663269043, 0.2554170787334442, -0.4848426878452301, -0.05715174973011017, -2.749755620956421, -4.218264579772949, 2.6051595211029053], [1.6870613098144531, -5.9541449546813965, -1.4799355268478394, 1.221967101097107, 0.08693963289260864, 1.6189470291137695, 2.731914758682251, -2.667534112930298], [-2.4691848754882812, -1.135914921760559, 1.5801732540130615, -1.8388891220092773, 2.2763185501098633, -3.5611801147460938, -1.409984827041626, 2.745182991027832], [-1.9854471683502197, -8.284416198730469, 2.5068814754486084, -1.9598886966705322, 6.561903953552246, -1.375915765762329, 2.6900765895843506, -3.570516586303711], [0.5479469299316406, -6.062065601348877, -1.7955430746078491, 2.5720462799072266, 0.8761958479881287, 0.5108708739280701, 2.8771657943725586, -1.0928202867507935], [-2.1640398502349854, -0.23885345458984375, 0.733258843421936, -0.8229953050613403, 1.7129461765289307, -3.325969696044922, -2.081865072250366, 3.3200998306274414], [-0.3112233877182007, -8.907489776611328, -0.20401617884635925, 1.3125320672988892, 3.142158269882202, -0.2759411633014679, 3.9696242809295654, -2.0644142627716064], [0.9304116368293762, -4.692591190338135, -1.29399573802948, 1.3211867809295654, 0.4487188458442688, 0.8537873029708862, 2.0107309818267822, -1.6078133583068848], [-2.5678584575653076, 2.423473834991455, 1.9579944610595703, -3.0337741374969482, -0.16491234302520752, -2.148630142211914, -2.763763189315796, 2.3897504806518555]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 10: Astra

I’ll continue measuring the prebuilt probes.

```execute
{"networks":["source"],"inputs":"/work/probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.713925838470459, -0.11067652702331543, 1.6603933572769165, -1.8769952058792114, -1.0880829095840454, -1.286919116973877, -0.18379558622837067, 1.8995859622955322], [-2.3363592624664307, 1.990993618965149, 2.629167079925537, -3.571925163269043, -1.5606378316879272, -1.3253743648529053, -1.4941153526306152, 1.9613926410675049], [-1.755918264389038, -4.55196475982666, 2.4480772018432617, -2.1847116947174072, 2.5074875354766846, -1.4215140342712402, 1.9405770301818848, -0.3451162576675415], [-3.0543272495269775, 3.230945110321045, 1.6664820909500122, -2.279064178466797, -0.5281995534896851, -3.7989611625671387, -4.364202976226807, 4.281572341918945], [-3.387148380279541, 2.359732151031494, 2.561546802520752, -3.5696561336517334, -0.5611448884010315, -4.081752777099609, -3.4854180812835693, 4.5284552574157715], [-2.3448877334594727, -0.8388688564300537, 2.411562442779541, -2.6791625022888184, -0.6454538106918335, -1.9770302772521973, 0.028601370751857758, 2.433765172958374], [-2.1394925117492676, 1.2843469381332397, 2.1600887775421143, -2.803349494934082, -1.4548041820526123, -1.5909883975982666, -1.2305183410644531, 2.254669666290283], [-5.345797538757324, 7.097126483917236, 4.087215900421143, -5.99661111831665, -2.3427436351776123, -4.876957893371582, -7.149173259735107, 5.7711663246154785], [4.516871452331543, -6.109126567840576, -3.454117774963379, 2.162631034851074, -3.817190170288086, 3.617438316345215, 3.08500075340271, -4.171410083770752], [-1.5688884258270264, -3.4022717475891113, 1.7112537622451782, -1.5131593942642212, 1.5197501182556152, -1.9171278476715088, 0.9886722564697266, 1.2390896081924438], [-0.6514571309089661, -7.6709394454956055, 0.853699803352356, -0.5039981603622437, 4.389111518859863, -0.48944947123527527, 2.8742001056671143, -3.08024525642395], [-0.4105778932571411, -4.1942033767700195, -0.667412519454956, 1.1866066455841064, 0.8187833428382874, -0.8681604862213135, 1.6305538415908813, 0.9873217344284058], [-0.9053258299827576, -0.4275875389575958, -0.27187222242355347, 0.481968492269516, 1.4290804862976074, -1.2419183254241943, -0.9868965148925781, 0.8610419631004333], [2.3613827228546143, -4.548951148986816, -1.9784131050109863, 1.3312382698059082, -1.6042778491973877, 2.0059354305267334, 2.2803256511688232, -2.3250322341918945], [4.093254566192627, -5.827793598175049, -2.7395029067993164, 1.5081586837768555, -3.874812126159668, 3.633721351623535, 3.2612743377685547, -3.931838035583496], [-0.8170087933540344, -0.4073183536529541, 0.5805879831314087, -0.8212858438491821, 0.4569130539894104, -0.9036872982978821, -0.4060969948768616, 0.7995002865791321]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 11: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.649554252624512, -5.565494060516357, -3.522655725479126, 1.986243486404419, -4.3937225341796875, 3.8744394779205322, 2.877359390258789, -4.276419162750244], [-3.3535172939300537, 3.8713622093200684, 2.9820570945739746, -4.21455192565918, -1.3039394617080688, -2.0008533000946045, -3.436584234237671, 2.5372607707977295], [-2.5017638206481934, -3.2792625427246094, 2.8069159984588623, -2.5227646827697754, 5.109964370727539, -2.0471484661102295, 0.16745607554912567, -1.2656137943267822], [-1.3453259468078613, 1.4723752737045288, 0.7355211973190308, -1.3785990476608276, -0.10422828793525696, -1.0915443897247314, -1.748049259185791, 1.2884074449539185], [-2.128793954849243, -1.5494964122772217, 0.8958696126937866, -0.5223417282104492, 0.1180415004491806, -1.7930762767791748, -0.016971010714769363, 2.7445056438446045], [-1.7450668811798096, -1.7660433053970337, 0.9853614568710327, -0.7096755504608154, 3.9007465839385986, -1.683109998703003, -0.4388895630836487, -0.5512634515762329], [1.1200511455535889, -2.2201499938964844, -0.16470292210578918, -1.0791689157485962, -2.1473779678344727, 2.6939597129821777, 1.5881699323654175, -2.135955810546875], [-2.8703842163085938, 4.061879634857178, 1.396058201789856, -2.1262941360473633, -0.7267758846282959, -3.041477918624878, -4.560871124267578, 3.38075590133667], [-0.08200076222419739, -0.8789423108100891, 0.9428986310958862, -1.2365988492965698, -2.94377064704895, 0.5912312865257263, 1.1939977407455444, -0.13256235420703888], [-1.349724531173706, 1.771478295326233, 1.7629789113998413, -2.555494785308838, -1.9777026176452637, -0.4920736849308014, -1.0506571531295776, 0.8389178514480591], [-1.515561580657959, -5.75059175491333, 2.315551996231079, -2.070671319961548, 3.9636850357055664, -0.8630634546279907, 2.2183680534362793, -2.1498584747314453], [-2.8625335693359375, 2.6834557056427, 1.7223742008209229, -2.3529410362243652, -0.41455507278442383, -3.726541757583618, -3.8290228843688965, 4.105701446533203], [-1.1895394325256348, 1.7518459558486938, 1.2580252885818481, -1.8207452297210693, -1.5311321020126343, -0.7788315415382385, -1.334299087524414, 0.9431055188179016], [-1.0296714305877686, -3.014434576034546, 1.6406786441802979, -1.474482536315918, -1.2802194356918335, -0.10345101356506348, 2.2071361541748047, 0.5966235995292664], [-0.8091052174568176, 0.06765338033437729, 1.5652520656585693, -1.910335898399353, -2.536588191986084, 0.15471845865249634, 0.5071378946304321, 0.3831162750720978], [-4.7942023277282715, 6.27079963684082, 3.8914148807525635, -5.751865863800049, -2.1865880489349365, -4.033388137817383, -6.1271653175354, 4.816753387451172]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 12: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.14177429676055908, -4.9582839012146, -1.413320541381836, 1.9764854907989502, 0.3402062654495239, -0.21818986535072327, 2.2806620597839355, 0.505946934223175], [-2.7825653553009033, -0.35926225781440735, 1.5869481563568115, -1.872883677482605, 1.316280722618103, -4.383401870727539, -2.2439186573028564, 4.423748016357422], [-1.8025100231170654, -8.342033386230469, 2.061474084854126, -1.5461757183074951, 6.263240814208984, -1.6027050018310547, 2.7083139419555664, -3.0536158084869385], [-0.6370121836662292, -7.923027992248535, -1.2631771564483643, 2.4748458862304688, 1.478549599647522, -0.7854900360107422, 3.6645920276641846, 0.944850742816925], [-2.0654244422912598, 1.4684243202209473, -0.0793067142367363, 0.29808691143989563, 1.1189113855361938, -3.4236671924591064, -3.4612910747528076, 3.9327876567840576], [-1.0271883010864258, -5.61594820022583, -0.353792667388916, 1.095864176750183, 1.4870892763137817, -1.4447989463806152, 2.3256516456604004, 1.4589345455169678], [0.8471052646636963, -4.3870720863342285, -2.086576223373413, 2.52333927154541, -0.17395718395709991, 0.37481585144996643, 1.903473973274231, -0.22780409455299377], [-2.7378101348876953, 3.3805172443389893, 1.0923950672149658, -1.6897858381271362, 0.0003012418746948242, -3.6466071605682373, -4.544726848602295, 3.9492321014404297], [-0.07299785315990448, 0.3480323851108551, 0.291683167219162, -0.6279962062835693, -1.997011661529541, 0.009543187916278839, -0.12103211879730225, 0.08404087275266647], [-2.569761276245117, -2.8759000301361084, 3.0927162170410156, -2.9559454917907715, 0.4133639335632324, -2.2234487533569336, 1.2544360160827637, 2.0249950885772705], [-1.9490344524383545, -5.243100166320801, 2.0193097591400146, -1.4326198101043701, 4.415438652038574, -1.9812138080596924, 1.7376078367233276, -0.9140222668647766], [-1.1994361877441406, 1.859995722770691, 0.7763458490371704, -0.9935469627380371, -0.8796756267547607, -1.4556114673614502, -1.8797136545181274, 1.3488582372665405], [-2.7371740341186523, 2.1020939350128174, 1.3157144784927368, -1.9354870319366455, 0.4849933385848999, -3.955129861831665, -3.715867519378662, 4.232250690460205], [-0.26809754967689514, 0.13670754432678223, 0.34505173563957214, -0.5901789665222168, -1.5145683288574219, -0.013366661965847015, 0.010856829583644867, 0.13895002007484436], [0.07460111379623413, 0.44797417521476746, -0.058534324169158936, -0.2573537230491638, -1.9607069492340088, 0.07610106468200684, -0.32430291175842285, -0.0330720916390419], [-3.5498812198638916, 5.407681941986084, 1.6274843215942383, -2.550694227218628, -0.6598439812660217, -4.403823375701904, -6.236373424530029, 4.589355945587158]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 13: Astra

I’ll summarize passes 1–8 and compare them with the 256 interpretations enumerated before testing. This will show which distinctions the synthetic probes support and where they remain ambiguous.

```python
# WHY: Summarize EXECUTE measurements and compare already-enumerated interpretations; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
zs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved keys",f.files)
    z=np.asarray(f[f.files[0]])
    zs.append(z.reshape(2,8,8))
Z=np.concatenate(zs,axis=0)
P=softmax(Z,axis=-1)
print("Mean softmax, breed rows:\n",P.mean(0))
print("Mean logits:\n",Z.mean(0))
print("Within-quad probabilities:")
cats=[0,3,5,6]; dogs=[1,2,4,7]
for q in [cats,dogs]:
    print(q,"\n",softmax(Z[:,q][:,:,q],axis=-1).mean(0))
maps=np.load("/work/prior_maps.npy")
A=P.mean(0)
# A fixed descriptive score of each prebuilt interpretation, not learned parameters.
scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
print("Leading prebuilt interpretations:")
for k in np.argsort(scores)[-10:][::-1]:
    print(maps[k],round(scores[k],3))
print("Paired cat contrasts: mean logit difference for rendered Birman minus Siamese")
print((Z[:,0]-Z[:,6]).mean(0))
np.savez("/work/summary_08.npz",Z=Z,mean_probability=A)
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE outputs and ranks pre-enumerated maps; no parameters are solved for.

**Test harness** (ran the program)

~~~~text
saved keys ['source__outputs']
Mean softmax, breed rows:
 [[0.226 0.055 0.14  0.081 0.014 0.175 0.217 0.092]
 [0.006 0.223 0.306 0.012 0.072 0.009 0.029 0.343]
 [0.004 0.    0.094 0.002 0.815 0.009 0.073 0.003]
 [0.025 0.129 0.174 0.112 0.058 0.024 0.169 0.311]
 [0.011 0.154 0.088 0.045 0.082 0.009 0.021 0.59 ]
 [0.049 0.029 0.178 0.057 0.199 0.053 0.272 0.163]
 [0.179 0.06  0.153 0.096 0.016 0.223 0.189 0.084]
 [0.005 0.567 0.1   0.008 0.026 0.005 0.006 0.283]]
Mean logits:
 [[ 1.161 -2.639 -0.829  0.27  -2.192  1.255  1.462 -1.197]
 [-2.458  0.765  2.008 -2.504 -0.019 -2.36  -1.698  2.428]
 [-1.771 -5.452  2.168 -1.894  4.65  -1.284  1.733 -2.036]
 [-1.351 -0.996  0.534 -0.447 -0.063 -1.37  -0.367  1.573]
 [-2.079  0.914  0.825 -0.984  0.286 -2.614 -2.26   2.892]
 [-0.785 -2.768  0.547 -0.461  0.381 -0.533  1.167  0.166]
 [ 0.785 -1.941 -0.449 -0.128 -2.066  1.17   1.123 -0.981]
 [-3.2    4.064  2.085 -3.077 -0.964 -3.019 -4.387  3.402]]
Within-quad probabilities:
[0, 3, 5, 6] 
 [[0.275 0.11  0.267 0.348]
 [0.138 0.363 0.118 0.382]
 [0.107 0.15  0.139 0.604]
 [0.233 0.126 0.332 0.308]]
[1, 2, 4, 7] 
 [[0.233 0.326 0.08  0.361]
 [0.    0.112 0.884 0.004]
 [0.174 0.098 0.099 0.629]
 [0.573 0.105 0.03  0.292]]
Leading prebuilt interpretations:
[0 2 4 3 7 6 5 1] -8.964
[5 2 4 6 7 3 0 1] -10.596
[0 7 4 3 2 6 5 1] -10.749
[0 2 4 3 7 5 6 1] -10.774
[6 2 4 3 7 5 0 1] -10.872
[0 2 4 6 7 5 3 1] -11.035
[5 2 4 3 7 0 6 1] -11.1
[3 2 4 6 7 0 5 1] -11.292
[5 2 4 6 7 0 3 1] -11.362
[3 2 4 0 7 6 5 1] -11.478
Paired cat contrasts: mean logit difference for rendered Birman minus Siamese
[ 0.377 -0.698 -0.38   0.398 -0.126  0.085  0.338 -0.216]

[passes left 42 of 50; replies left 77 of 90; tool time used 86 s of 3600 s]
~~~~

### Step 14: Astra

I’ll continue the fixed suite to check whether the current leading interpretation persists across more renderings.

```execute
{"networks":["source"],"inputs":"/work/probes_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.642280578613281, -6.410343647003174, -3.542423963546753, 1.8535622358322144, -3.810911178588867, 4.073424339294434, 3.0661215782165527, -4.631954669952393], [-1.157696008682251, 0.8938668370246887, 0.2326051890850067, -0.550289511680603, 0.6007475852966309, -1.7048754692077637, -1.8534151315689087, 1.8107253313064575], [-1.698533058166504, -5.943921089172363, 1.804317593574524, -1.3252211809158325, 5.254462718963623, -1.4123609066009521, 1.698501706123352, -2.4061059951782227], [-0.726992130279541, -4.696720600128174, -0.15123245120048523, 0.7657109498977661, 0.9613796472549438, -0.9859731793403625, 2.0969161987304688, 0.93839430809021], [-1.0757927894592285, 0.22807344794273376, -0.4127345383167267, 0.5984692573547363, 1.2169439792633057, -1.6080238819122314, -1.6152396202087402, 1.496000051498413], [-1.3333086967468262, -4.718806743621826, 0.8758684396743774, -0.26632317900657654, 4.173258304595947, -1.3588788509368896, 1.303901195526123, -1.4205248355865479], [5.491438865661621, -7.3391947746276855, -3.5456554889678955, 1.4110684394836426, -5.017526149749756, 5.530594348907471, 3.950697183609009, -5.7420854568481445], [-1.1407480239868164, 0.9956546425819397, 0.20710423588752747, -0.45760759711265564, 0.585108757019043, -1.357917308807373, -1.6527783870697021, 1.267449140548706], [3.227917432785034, -4.178321838378906, -2.225529432296753, 1.3071645498275757, -3.4931180477142334, 2.4207053184509277, 2.3510334491729736, -2.476715326309204], [-2.910104751586914, 2.7715957164764404, 1.597777009010315, -2.26305890083313, -0.25211143493652344, -4.018096446990967, -4.0810136795043945, 4.539316177368164], [-0.9563459753990173, -3.9051144123077393, 1.3105583190917969, -1.5730745792388916, 3.1962265968322754, -0.2781873345375061, 1.1089980602264404, -2.0817360877990723], [-0.4521941840648651, -0.8034634590148926, -0.023949112743139267, 0.1596154272556305, -0.6401422023773193, -0.801650881767273, 0.06325088441371918, 1.2745531797409058], [-2.3304507732391357, 2.3492531776428223, 0.49717268347740173, -0.5268033742904663, 0.4679584503173828, -3.759892225265503, -4.076500415802002, 4.206660270690918], [-0.22944729030132294, -2.3483030796051025, 0.08168092370033264, -0.09957414865493774, 0.08341768383979797, -0.73490971326828, 0.8517593145370483, 0.8591601252555847], [2.175272226333618, -3.2596991062164307, -0.903677225112915, -0.05183875560760498, -3.499171018600464, 2.313258171081543, 2.176196813583374, -1.9269931316375732], [-3.7466933727264404, 5.25986385345459, 2.55155348777771, -3.9178667068481445, -1.7194066047668457, -3.0739986896514893, -5.26897668838501, 3.791743040084839]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 86 s of 3600 s]
~~~~

### Step 15: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1799077987670898, 0.7676056027412415, 0.8058665990829468, -1.2853927612304688, -0.15265589952468872, -1.2346103191375732, -1.174882173538208, 1.5032118558883667], [-0.15940172970294952, -0.3591763377189636, -0.12846021354198456, -0.22893686592578888, -0.2549865245819092, 0.3205499053001404, 0.11737468838691711, -0.29193541407585144], [-0.9748323559761047, -3.894482135772705, 1.1948258876800537, -1.528878092765808, 3.1141936779022217, -0.24581342935562134, 1.4149545431137085, -2.0174977779388428], [-1.91609525680542, 2.5929956436157227, 0.8002716302871704, -1.3401447534561157, -0.32356345653533936, -1.9588854312896729, -3.083799123764038, 2.1604549884796143], [-2.6255133152008057, 3.0237033367156982, 1.5776602029800415, -2.4987425804138184, -0.3332675099372864, -3.1261284351348877, -3.7902815341949463, 3.4746036529541016], [-1.6285314559936523, -0.2129863202571869, 1.3377649784088135, -1.8372952938079834, 0.4012331962585449, -1.8982748985290527, -0.781636118888855, 1.858282446861267], [-1.041581392288208, 0.8098536729812622, 0.9485567808151245, -1.423006534576416, -0.4710942506790161, -0.7018508911132812, -0.824396014213562, 0.943347692489624], [-2.2299137115478516, 3.10486102104187, 1.3221654891967773, -2.0266385078430176, -0.8731235861778259, -1.8380851745605469, -3.186063766479492, 2.083191156387329], [1.6581449508666992, -2.031822681427002, -1.786232590675354, 1.0711051225662231, -2.1156492233276367, 1.6740591526031494, 1.1629282236099243, -1.7444125413894653], [-1.1068577766418457, -4.024714946746826, 0.5375797748565674, -0.19726547598838806, 1.7890921831130981, -1.78922700881958, 1.4730949401855469, 1.0429447889328003], [-0.180019348859787, -7.07689094543457, 0.3368716239929199, -0.34875160455703735, 3.3279881477355957, 0.19850939512252808, 3.0944249629974365, -3.0339221954345703], [1.015618085861206, -5.189698219299316, -1.0498838424682617, 1.0539090633392334, -0.25625497102737427, 0.5976963639259338, 2.8588786125183105, -0.9263111352920532], [-1.6977074146270752, 2.036125898361206, -0.10276807844638824, -0.0339372344315052, 0.7381254434585571, -2.039790630340576, -3.066584348678589, 2.0158610343933105], [1.1217050552368164, -1.706164002418518, -1.4171725511550903, 0.9174070358276367, -1.4766987562179565, 1.257856845855713, 1.0067318677902222, -1.3181565999984741], [1.1375415325164795, -1.4146274328231812, -1.5758588314056396, 1.1738786697387695, -1.5057573318481445, 1.1086180210113525, 0.6694942712783813, -1.1853208541870117], [-2.144097328186035, 3.0606167316436768, 0.47747042775154114, -1.0009574890136719, 0.22915081679821014, -2.7209722995758057, -3.8721792697906494, 2.6944093704223633]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 86 s of 3600 s]
~~~~

### Step 16: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.37521788477897644, -0.22267329692840576, -0.17149659991264343, -0.7595885992050171, -2.3687527179718018, 1.2608377933502197, 0.2987222373485565, -0.9041429758071899], [-3.150268077850342, 4.480193138122559, 1.599998950958252, -2.583948850631714, -0.6684591770172119, -3.12039852142334, -4.927103042602539, 3.371389389038086], [-1.6920742988586426, -3.5369930267333984, 1.5589704513549805, -1.2276121377944946, 3.8207883834838867, -1.4989888668060303, 0.9500867128372192, -0.9647486805915833], [-1.1052601337432861, 2.0775551795959473, 0.34431251883506775, -0.4580923318862915, -0.8588258624076843, -1.273181676864624, -2.1397531032562256, 0.9823716878890991], [-1.4888701438903809, -2.238772392272949, 2.5302860736846924, -2.5903100967407227, -1.1938903331756592, -0.3304179012775421, 1.6144112348556519, 0.755277156829834], [-0.9443289041519165, -1.9440959692001343, 0.8065755367279053, -1.0623847246170044, 1.5187079906463623, -0.42853260040283203, 0.8659768104553223, -0.4177083671092987], [-0.3314555585384369, 0.36806410551071167, 0.4860479533672333, -1.4646615982055664, -2.0573010444641113, 1.1456611156463623, 0.04467257112264633, -0.5992270112037659], [-3.1644442081451416, 4.800388813018799, 1.6613754034042358, -2.5641751289367676, -1.1188644170761108, -3.2087528705596924, -5.1399688720703125, 3.390204429626465], [3.282285213470459, -4.190882682800293, -3.087019681930542, 2.3302557468414307, -2.8989226818084717, 2.2228527069091797, 2.1567635536193848, -2.658600330352783], [0.8692052364349365, -1.3634130954742432, -0.6868386268615723, -0.054013561457395554, -1.6961777210235596, 1.5391921997070312, 0.852399468421936, -1.2721328735351562], [-0.01716836541891098, -6.317659854888916, 0.4409869611263275, -0.5090066194534302, 2.52835750579834, 0.3259381651878357, 2.723243474960327, -2.7309012413024902], [-0.9268984198570251, 0.20909881591796875, -0.8115624189376831, 1.1968380212783813, 0.6310322880744934, -1.5918498039245605, -1.5931440591812134, 1.8541529178619385], [0.18091198801994324, -0.25434696674346924, -0.648984432220459, 0.36280515789985657, -0.7017953991889954, 0.2326139211654663, -0.31121712923049927, -0.15735283493995667], [0.6018176078796387, -4.8557963371276855, -1.4780296087265015, 2.0023984909057617, 0.05783413350582123, 0.3413049578666687, 2.5885725021362305, -0.5132681727409363], [3.418602228164673, -4.276165962219238, -2.7512152194976807, 1.8371617794036865, -3.4134280681610107, 2.784959554672241, 2.469822645187378, -3.122854232788086], [-1.5248606204986572, 2.100743293762207, 0.4231286942958832, -0.7826491594314575, -0.20336081087589264, -1.5535931587219238, -2.546544075012207, 1.6222612857818604]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 17: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8502076268196106, -2.327252149581909, -0.736127495765686, 1.3241773843765259, 0.09477068483829498, 0.4177691340446472, 0.9859800338745117, 0.17933672666549683], [-2.9306094646453857, -0.22384947538375854, 1.8125213384628296, -1.5961151123046875, 0.6893298029899597, -1.3071346282958984, -0.9027303457260132, 1.7605758905410767], [-2.613234281539917, -1.155341386795044, 3.625084161758423, -3.532707929611206, 2.6760780811309814, -0.4241463840007782, 0.11179853975772858, -1.672898769378662], [-2.310731887817383, -3.0508084297180176, -0.15197530388832092, 1.344468355178833, 1.6223983764648438, -0.35155627131462097, 0.8007216453552246, 0.717279851436615], [-2.6145637035369873, 1.128328561782837, 0.722166895866394, -0.7034672498703003, 0.6557432413101196, -1.6880927085876465, -2.3016233444213867, 2.31178879737854], [-1.9816455841064453, -2.2619688510894775, 0.00599294900894165, 0.8920309543609619, 1.1768507957458496, -0.44398918747901917, 0.4878188669681549, 0.9150320887565613], [-1.1430556774139404, -1.8826550245285034, -0.19802650809288025, 0.71156907081604, 0.04211443290114403, 0.47331660985946655, 0.8159832954406738, 0.154069185256958], [-3.4795079231262207, 2.9568240642547607, 2.9433114528656006, -3.8045830726623535, -1.2087287902832031, -0.9361608028411865, -2.382477283477783, 1.4724253416061401], [-1.162442684173584, 0.5795414447784424, 1.6526209115982056, -1.9762115478515625, -2.08522629737854, -0.6755018830299377, -0.09711199998855591, 1.139794945716858], [-3.8219785690307617, -3.2758004665374756, 5.319991588592529, -5.291721343994141, 0.16853496432304382, -2.7816224098205566, 1.6663542985916138, 2.4159765243530273], [-1.6134138107299805, -7.171860218048096, 2.4649956226348877, -2.449632167816162, 4.938522815704346, -1.0736576318740845, 2.744818687438965, -2.691471576690674], [-1.8734157085418701, 1.4654346704483032, 2.056806802749634, -2.7097349166870117, -1.5395735502243042, -1.4213643074035645, -1.1376843452453613, 1.8061162233352661], [-3.6776254177093506, 0.8649322390556335, 2.8904778957366943, -3.7615036964416504, 0.06814916431903839, -4.6093525886535645, -2.670628070831299, 4.921574115753174], [-1.4565892219543457, 0.49748292565345764, 1.8258814811706543, -2.202695608139038, -1.6588208675384521, -0.9093906879425049, -0.1667710840702057, 1.3745219707489014], [-1.107290267944336, 0.7616720795631409, 1.7080357074737549, -2.1480820178985596, -2.0935354232788086, -0.3021366596221924, -0.11571640521287918, 0.7522348761558533], [-3.5764875411987305, 3.6287097930908203, 2.7127575874328613, -3.973832130432129, -0.8324572443962097, -4.018266677856445, -4.351682186126709, 4.440145492553711]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 18: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.377961158752441, -6.291642189025879, -3.883465528488159, 2.3841934204101562, -3.351074695587158, 3.511131763458252, 2.8872649669647217, -4.329703330993652], [-2.2890846729278564, 1.2721953392028809, 0.4458797872066498, -0.5399465560913086, 1.40834641456604, -3.686135768890381, -3.3099379539489746, 3.8630409240722656], [-2.914093017578125, -6.724607944488525, 3.332282066345215, -2.686769962310791, 7.48018217086792, -2.6394667625427246, 1.5783071517944336, -2.5142390727996826], [-2.1741883754730225, -3.6837973594665527, 0.6039068698883057, 0.2300851047039032, 1.7723767757415771, -2.373960256576538, 0.8597770929336548, 2.591920852661133], [-1.6827764511108398, 0.3547234833240509, -0.3648330271244049, 0.669052004814148, 1.354610562324524, -2.6133065223693848, -2.3128530979156494, 2.972827434539795], [-1.8908953666687012, -4.648152828216553, 1.40445077419281, -0.774990439414978, 5.299373149871826, -1.8902482986450195, 1.0072808265686035, -1.5819379091262817], [4.843929767608643, -6.203814506530762, -3.718662977218628, 2.1594104766845703, -4.400656700134277, 4.140982627868652, 3.2534780502319336, -4.672158241271973], [-1.8237643241882324, 1.8166800737380981, 0.1719038188457489, -0.2637048065662384, 0.9039165377616882, -2.896679401397705, -3.1670584678649902, 2.905689001083374], [1.6054596900939941, -3.4595720767974854, -1.239511251449585, 0.824209451675415, -1.7314763069152832, 1.6692171096801758, 2.261090040206909, -1.728461503982544], [-3.6498284339904785, 3.6100196838378906, 2.6613986492156982, -4.162413597106934, -0.12976080179214478, -4.45907735824585, -4.634407997131348, 4.734372138977051], [-1.158583641052246, -7.465250492095947, 1.759474277496338, -1.2921390533447266, 3.6555371284484863, -0.9126285314559937, 3.3985347747802734, -1.8785473108291626], [-0.43916213512420654, -0.4486377239227295, 0.42567750811576843, -0.5803611278533936, -0.7475329637527466, -0.5024616122245789, 0.16343367099761963, 0.5552170872688293], [-3.3565468788146973, 4.231345176696777, 1.5820811986923218, -2.634526491165161, 0.006739124655723572, -4.4716668128967285, -5.512010097503662, 4.751744747161865], [0.7187787890434265, -5.911276817321777, -0.3899346888065338, 0.5499774217605591, -0.35116350650787354, 1.1148478984832764, 3.6887612342834473, -1.5547540187835693], [1.482386589050293, -2.33107590675354, -1.0581252574920654, 0.48021772503852844, -2.204381227493286, 1.5102691650390625, 1.665536880493164, -1.5364021062850952], [-4.4406633377075195, 5.71272611618042, 3.6558306217193604, -5.424087047576904, -1.993556261062622, -3.378814697265625, -5.378480434417725, 4.159171104431152]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 19: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8910096883773804, -3.7832319736480713, -1.9623819589614868, 3.2969298362731934, 1.1851905584335327, -0.4608006477355957, 1.1099562644958496, 0.9496803283691406], [-1.541395902633667, 0.7128932476043701, 0.35225337743759155, -0.3949629068374634, 0.10923710465431213, -0.5548251867294312, -1.0980982780456543, 0.9347597360610962], [-1.9212357997894287, -3.241685628890991, 1.9638185501098633, -1.2424753904342651, 4.131062984466553, -1.3927597999572754, 0.5572559833526611, -1.448394536972046], [-1.814429521560669, -0.6555172801017761, -1.5417500734329224, 2.6098008155822754, 1.828598141670227, -1.96769118309021, -1.7985799312591553, 2.331678867340088], [-2.580509662628174, -1.6086491346359253, -0.29792138934135437, 1.1917425394058228, 2.225098133087158, -2.833465814590454, -1.3058232069015503, 3.226379632949829], [-2.2408578395843506, -3.8932340145111084, -0.4953362047672272, 1.8330199718475342, 2.193908452987671, -1.6812751293182373, 0.8585371971130371, 2.1091866493225098], [-1.0941972732543945, -3.0625081062316895, -1.912087082862854, 3.1869003772735596, 1.433634877204895, -0.6878997683525085, 0.4708925783634186, 1.0379612445831299], [-2.1397459506988525, 1.3488587141036987, -0.16445326805114746, 0.3057762682437897, 0.910336434841156, -2.052031993865967, -2.770812511444092, 2.483764171600342], [3.293151378631592, -4.105402946472168, -2.345372200012207, 1.2989553213119507, -3.326936721801758, 2.6680312156677246, 2.2208943367004395, -2.869279623031616], [-1.8837411403656006, -0.2379014790058136, 1.7295867204666138, -2.043959379196167, -0.22259150445461273, -1.9596471786499023, -0.7906186580657959, 2.3017783164978027], [-0.906548261642456, -4.845951080322266, 1.2653933763504028, -1.330513596534729, 3.783125638961792, -0.34059011936187744, 1.4365967512130737, -2.531773805618286], [-1.2969856262207031, -1.4022055864334106, -0.11119295656681061, 0.6282854080200195, 0.48834317922592163, -1.552316665649414, -0.20267929136753082, 2.1894311904907227], [-1.4397847652435303, 1.257093071937561, 0.2008342146873474, -0.22264739871025085, 0.5466840863227844, -1.9990756511688232, -2.3486404418945312, 2.235377073287964], [0.7969092726707458, -1.9893044233322144, -0.7396031618118286, 0.3494567573070526, -0.660476803779602, 0.6302275061607361, 0.9198311567306519, -0.6649498343467712], [2.679143190383911, -3.4564096927642822, -1.1879218816757202, -0.12707099318504333, -4.106020450592041, 3.0820109844207764, 2.3064186573028564, -2.734407663345337], [-2.573425054550171, 3.441028594970703, 1.326727271080017, -1.9180445671081543, -0.7332394123077393, -2.986952304840088, -4.073662281036377, 3.323787212371826]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 20: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8620723485946655, -1.4703644514083862, -0.1754990667104721, -0.5219746232032776, -2.4811885356903076, 1.8020188808441162, 1.4644420146942139, -1.486777901649475], [-3.050581932067871, 2.3809194564819336, 2.2130861282348633, -3.074047565460205, -0.5214298963546753, -3.051989793777466, -3.1458113193511963, 3.526285171508789], [-1.2466456890106201, -6.433609962463379, 2.1121065616607666, -1.73325777053833, 3.6526026725769043, -0.7842925190925598, 2.720449924468994, -2.1050832271575928], [-1.1010613441467285, 1.4244526624679565, 0.7695293426513672, -1.060378074645996, -0.8972034454345703, -0.7854440808296204, -1.2809083461761475, 0.8321716785430908], [-3.039454698562622, -1.4984411001205444, 3.8572440147399902, -3.958521842956543, -0.5880988240242004, -1.9781036376953125, 0.6515624523162842, 2.2596702575683594], [-1.531017541885376, -2.215787172317505, 1.7624783515930176, -1.6287957429885864, 0.40205907821655273, -1.100905418395996, 1.177663803100586, 0.7732909917831421], [-0.04797343537211418, -0.2869577407836914, 0.6419330835342407, -1.2466931343078613, -2.177809953689575, 1.2915127277374268, 0.7860400676727295, -0.838284969329834], [-3.0913143157958984, 3.712256908416748, 2.2578680515289307, -3.304201364517212, -1.0981069803237915, -2.936012029647827, -3.942084789276123, 3.3125627040863037], [0.7741327881813049, -5.183865070343018, -0.9763903617858887, 1.0653082132339478, 1.0262843370437622, 0.7722008228302002, 2.26649808883667, -2.0143847465515137], [0.1289006471633911, -1.0885380506515503, -1.0955194234848022, 1.1642919778823853, 0.3022627830505371, 0.22280392050743103, 0.052237026393413544, -0.6781958341598511], [-2.2233469486236572, -7.525234222412109, 2.7914462089538574, -2.074165105819702, 6.354698657989502, -1.6624186038970947, 2.3591432571411133, -3.0605504512786865], [-1.7459404468536377, 0.28193068504333496, 0.36401909589767456, -0.4641733169555664, 1.067474603652954, -3.025078535079956, -2.162473440170288, 3.25423264503479], [0.3544319272041321, -1.2879546880722046, -1.408516764640808, 1.4778807163238525, 0.06787801533937454, 0.4406195282936096, 0.12273591756820679, -0.947413444519043], [-1.0894660949707031, -7.16755485534668, 0.5898592472076416, 0.4470609724521637, 3.2571163177490234, -1.1295132637023926, 3.037400960922241, -0.9711734056472778], [0.483940064907074, -4.4640116691589355, -0.3235379755496979, 0.34367635846138, 0.9101848006248474, 0.5269454717636108, 1.9338884353637695, -1.6373143196105957], [-3.565453290939331, 2.995612859725952, 3.5207679271698, -4.969954967498779, -1.0662025213241577, -2.9201500415802, -3.0674679279327393, 3.3967883586883545]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 21: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.379051923751831, -4.4715046882629395, -2.861250877380371, 2.338642120361328, -1.5990562438964844, 1.840254783630371, 2.2016663551330566, -2.4054043292999268], [-1.0100431442260742, -2.821014642715454, -0.14022459089756012, 0.8279659748077393, 2.3702025413513184, -1.5445482730865479, 0.6159626245498657, 0.47477978467941284], [-0.8662893176078796, -8.002952575683594, 0.6805425882339478, -0.1863071620464325, 4.646733283996582, -0.6685826182365417, 3.1611547470092773, -2.9247121810913086], [0.9180650115013123, -7.3135881423950195, -2.0120890140533447, 2.7972991466522217, 0.7756051421165466, 0.8367626667022705, 3.8005025386810303, -1.6629575490951538], [-1.634969711303711, 1.4808390140533447, -0.5686545372009277, 0.8060581684112549, 1.3817259073257446, -2.4770655632019043, -2.973496913909912, 2.295435905456543], [0.14079499244689941, -5.903730392456055, -1.0241137742996216, 1.6381096839904785, 1.542758584022522, 0.10953252017498016, 2.7983083724975586, -1.210681438446045], [2.033329963684082, -4.01987361907959, -2.7400546073913574, 2.370992660522461, -1.368743658065796, 1.5791680812835693, 1.954587459564209, -2.0842716693878174], [-1.8806078433990479, 2.645448923110962, 0.09763020277023315, -0.42268723249435425, 0.43057841062545776, -2.0922656059265137, -3.343940258026123, 2.0619874000549316], [2.223276376724243, -3.375448226928711, -1.758553147315979, 1.1532411575317383, -2.3640663623809814, 1.8516812324523926, 1.98978853225708, -1.967126488685608], [-3.065402030944824, -2.7943248748779297, 3.079495668411255, -2.934896230697632, 1.1867657899856567, -3.364365816116333, 0.4484410583972931, 3.056767463684082], [-1.3757803440093994, -7.4772844314575195, 1.6328614950180054, -1.240324854850769, 5.366885185241699, -1.2709274291992188, 2.533254384994507, -2.8120574951171875], [-0.018098749220371246, -0.7384389638900757, -1.006335735321045, 1.3432267904281616, -0.20537598431110382, -0.5255112648010254, -0.14586520195007324, 0.5436803698539734], [-2.7201952934265137, 0.9157186150550842, 1.4548434019088745, -1.7700860500335693, 0.36527371406555176, -3.8984134197235107, -2.8294241428375244, 4.456879615783691], [1.5207257270812988, -2.913623094558716, -1.1381452083587646, 0.6101095676422119, -1.679137945175171, 1.537442684173584, 1.7800681591033936, -1.5793957710266113], [2.6046245098114014, -2.998931407928467, -1.9986257553100586, 1.0906562805175781, -2.971604585647583, 2.21297287940979, 1.77151358127594, -2.3294687271118164], [-3.134474515914917, 3.7634975910186768, 1.6440004110336304, -2.400632619857788, -0.4616701006889343, -4.059299468994141, -4.824558734893799, 4.4663519859313965]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 22: Astra

I’ll summarize all 32 renderings per breed so far, including separate framing groups. Synthetic-image agreement is useful evidence, but it does not establish performance on natural photographs.

```python
# WHY: Analyze saved EXECUTE outputs and compare fixed candidate maps across pre-existing probe groups.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8) for p in range(1,17)])
P=softmax(Z,axis=-1)
print("Mean probabilities\n",P.mean(0))
maps=np.load("/work/prior_maps.npy")
def rank(A):
    scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
    for k in np.argsort(scores)[-5:][::-1]:
        print(maps[k],round(float(scores[k]),3))
print("Overall interpretations");rank(P.mean(0))
for mode in range(4):
    print("Framing/coat group",mode)
    print(P[mode::4].mean(0))
    rank(P[mode::4].mean(0))
# Compare the cat-output differences without forcing an output permutation.
q=[0,3,5,6]
print("Cat-only mean probabilities\n",softmax(Z[:,q][:,:,q],axis=-1).mean(0))
print("Mean (unit0-unit5), Birman/Siamese",
      (Z[:,0,0]-Z[:,0,5]).mean(),(Z[:,6,0]-Z[:,6,5]).mean())
print("Paired Birman-v-Siamese difference-of-differences",
      ((Z[:,0,0]-Z[:,0,5])-(Z[:,6,0]-Z[:,6,5])).mean())
np.savez("/work/summary_16.npz",Z=Z,mean_probability=P.mean(0))
```

> **Reviewer note on this step (code): allowed.** Summarizes saved EXECUTE logits and compares fixed candidate maps.

**Test harness** (ran the program)

~~~~text
Mean probabilities
 [[0.247 0.042 0.098 0.117 0.021 0.19  0.21  0.075]
 [0.02  0.175 0.248 0.033 0.094 0.031 0.046 0.353]
 [0.005 0.    0.098 0.004 0.773 0.01  0.108 0.002]
 [0.03  0.129 0.134 0.128 0.08  0.027 0.163 0.309]
 [0.018 0.144 0.11  0.059 0.085 0.017 0.027 0.54 ]
 [0.058 0.023 0.145 0.078 0.225 0.062 0.268 0.141]
 [0.204 0.052 0.117 0.114 0.025 0.233 0.188 0.068]
 [0.005 0.516 0.107 0.011 0.03  0.005 0.004 0.322]]
Overall interpretations
[0 2 4 3 7 6 5 1] -9.163
[0 7 4 3 2 6 5 1] -10.397
[5 2 4 6 7 3 0 1] -10.537
[0 2 4 3 7 5 6 1] -10.842
[6 2 4 3 7 5 0 1] -10.924
Framing/coat group 0
[[0.368 0.041 0.039 0.067 0.004 0.308 0.153 0.02 ]
 [0.004 0.409 0.088 0.009 0.039 0.003 0.002 0.446]
 [0.001 0.    0.07  0.002 0.873 0.002 0.05  0.002]
 [0.027 0.186 0.142 0.105 0.091 0.033 0.197 0.218]
 [0.008 0.091 0.23  0.041 0.105 0.009 0.066 0.45 ]
 [0.019 0.008 0.132 0.034 0.593 0.025 0.137 0.051]
 [0.268 0.052 0.066 0.057 0.006 0.374 0.151 0.025]
 [0.006 0.534 0.061 0.016 0.045 0.005 0.003 0.33 ]]
[0 7 4 3 2 6 5 1] -9.26
[0 1 4 3 2 6 5 7] -9.829
[0 2 4 3 7 6 5 1] -10.21
[5 7 4 6 2 3 0 1] -10.539
[5 1 4 6 2 3 0 7] -11.108
Framing/coat group 1
[[0.297 0.006 0.04  0.1   0.025 0.19  0.328 0.015]
 [0.049 0.175 0.112 0.071 0.093 0.076 0.048 0.375]
 [0.007 0.    0.066 0.004 0.758 0.011 0.153 0.001]
 [0.044 0.102 0.073 0.135 0.07  0.032 0.105 0.44 ]
 [0.051 0.176 0.067 0.125 0.065 0.051 0.032 0.433]
 [0.047 0.002 0.064 0.09  0.133 0.049 0.563 0.052]
 [0.252 0.017 0.077 0.089 0.036 0.215 0.285 0.029]
 [0.003 0.567 0.138 0.006 0.019 0.004 0.002 0.261]]
[0 2 4 3 7 6 5 1] -9.203
[0 7 4 3 2 6 5 1] -9.859
[0 7 4 3 1 6 5 2] -10.307
[0 2 4 3 7 5 6 1] -11.366
[6 2 4 3 7 5 0 1] -11.39
Framing/coat group 2
[[0.078 0.064 0.14  0.232 0.046 0.08  0.188 0.171]
 [0.022 0.106 0.322 0.041 0.127 0.04  0.043 0.299]
 [0.009 0.001 0.199 0.005 0.647 0.02  0.115 0.005]
 [0.011 0.121 0.114 0.154 0.097 0.015 0.193 0.295]
 [0.004 0.174 0.06  0.036 0.082 0.003 0.003 0.638]
 [0.014 0.025 0.202 0.101 0.146 0.019 0.175 0.317]
 [0.08  0.071 0.162 0.241 0.047 0.098 0.153 0.148]
 [0.002 0.514 0.142 0.012 0.027 0.003 0.001 0.298]]
[0 2 4 3 7 6 5 1] -11.159
[5 2 4 6 7 3 0 1] -11.665
[0 2 4 6 7 5 3 1] -12.242
[3 2 4 6 7 0 5 1] -12.402
[5 2 4 6 7 0 3 1] -12.566
Framing/coat group 3
[[0.243 0.058 0.172 0.069 0.01  0.183 0.17  0.095]
 [0.006 0.008 0.471 0.011 0.116 0.006 0.089 0.292]
 [0.004 0.    0.056 0.004 0.816 0.006 0.112 0.001]
 [0.039 0.108 0.206 0.116 0.062 0.028 0.159 0.282]
 [0.008 0.136 0.085 0.033 0.088 0.006 0.006 0.638]
 [0.153 0.055 0.182 0.088 0.029 0.154 0.196 0.144]
 [0.214 0.067 0.165 0.07  0.01  0.244 0.163 0.069]
 [0.007 0.45  0.089 0.008 0.03  0.007 0.01  0.398]]
[0 2 4 3 7 6 5 1] -8.819
[0 2 4 3 7 5 6 1] -9.462
[6 2 4 3 7 5 0 1] -9.549
[5 2 4 6 7 3 0 1] -9.717
[5 2 4 3 7 0 6 1] -9.755
Cat-only mean probabilities
 [[0.287 0.15  0.258 0.305]
 [0.134 0.395 0.12  0.351]
 [0.11  0.175 0.132 0.583]
 [0.248 0.147 0.323 0.282]]
Mean (unit0-unit5), Birman/Siamese -0.02162256836891
... [172 more characters in messages.jsonl]
~~~~

### Step 23: Astra

I’ll continue with the next fixed breed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.722890853881836, -5.423140525817871, -2.036284923553467, 0.6008737087249756, -1.3979966640472412, 2.9856200218200684, 2.3516197204589844, -3.646944999694824], [-3.406431198120117, 4.286033630371094, 2.2889046669006348, -3.7025258541107178, -0.6087830066680908, -3.1900439262390137, -4.623266696929932, 3.6312954425811768], [-3.3336660861968994, -3.9669570922851562, 3.34238338470459, -3.3045430183410645, 7.272499084472656, -2.562131643295288, -0.14906764030456543, -2.2098302841186523], [-2.1674249172210693, 0.24689620733261108, 1.4323642253875732, -1.4752297401428223, -0.5108383297920227, -2.578150987625122, -1.3947056531906128, 3.409010887145996], [-3.0065150260925293, 3.041003942489624, 1.8278809785842896, -2.658921480178833, -0.20567308366298676, -3.2978038787841797, -3.942749261856079, 3.63334059715271], [-1.8760175704956055, -3.3648111820220947, 1.7046483755111694, -1.7031593322753906, 5.0662522315979, -1.494272232055664, 0.2027978003025055, -1.6503164768218994], [2.207139730453491, -4.642253398895264, -1.2993309497833252, -0.13297030329704285, -1.498984932899475, 3.0634753704071045, 2.4001362323760986, -3.2477362155914307], [-3.4616317749023438, 4.4690446853637695, 2.267923355102539, -3.6895673274993896, -0.6491211652755737, -3.1470751762390137, -4.7515363693237305, 3.607239007949829], [-0.8156771063804626, -3.838526487350464, -0.3231630325317383, 0.8608649969100952, -0.4309581518173218, 0.5298658013343811, 2.2386372089385986, 0.3627501428127289], [-4.254917144775391, 1.7721155881881714, 3.005741596221924, -4.156615257263184, 1.1245073080062866, -5.016012668609619, -3.9076271057128906, 5.033777236938477], [-1.740154504776001, -4.189301490783691, 2.34972882270813, -1.5429413318634033, 3.1241455078125, -0.9626875519752502, 1.6128734350204468, -1.2701436281204224], [-1.4528841972351074, -4.470627784729004, -0.8485597372055054, 1.9083843231201172, 1.0461430549621582, -0.9629970192909241, 1.8432464599609375, 1.6078661680221558], [-3.8475003242492676, 1.6325277090072632, 2.0409181118011475, -2.780090093612671, 1.0927672386169434, -4.646504878997803, -3.924375057220459, 5.10134220123291], [-1.9358224868774414, -5.647078990936279, 0.6180267333984375, 0.4823760688304901, 0.6093709468841553, -0.18659189343452454, 3.012712240219116, 0.8803058862686157], [-0.8881787657737732, -3.7088301181793213, -0.2929685711860657, 0.820115327835083, -0.18224702775478363, 0.3107736110687256, 2.052557945251465, 0.463015079498291], [-4.208436012268066, 4.236259460449219, 3.0678768157958984, -4.575925350189209, -0.7307389974594116, -3.8934993743896484, -4.884031295776367, 4.448790550231934]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 88 s of 3600 s]
~~~~

### Step 24: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4993536174297333, -1.5934572219848633, -0.32818931341171265, 0.5019904375076294, 1.0984822511672974, -0.8954218029975891, 0.08438950777053833, 0.6056872606277466], [-0.9698531031608582, -0.9221062064170837, 0.11770527064800262, -0.029047269374132156, 2.0203418731689453, -0.6059631705284119, -0.24457313120365143, -0.4629300832748413], [-1.9577100276947021, -5.6271281242370605, 2.0213098526000977, -1.7288849353790283, 5.522476673126221, -1.3470509052276611, 1.5570682287216187, -2.5866870880126953], [-0.8804985284805298, 0.2579182982444763, -1.1801213026046753, 1.6698453426361084, 0.9867019653320312, -1.2767696380615234, -1.6601258516311646, 1.1341506242752075], [-1.9081075191497803, 1.0040265321731567, 0.3883219361305237, -0.4739673137664795, 1.0746814012527466, -3.0579800605773926, -2.701608419418335, 3.1984171867370605], [-1.193418025970459, -2.7660183906555176, 0.31791433691978455, 0.10767388343811035, 2.014249324798584, -1.6699903011322021, 0.5683097839355469, 0.9419369101524353], [-0.1615060418844223, -1.8483061790466309, -0.4439517855644226, 0.5444387197494507, 0.5443910360336304, -0.4059546887874603, 0.4882124960422516, 0.3006170392036438], [-1.9296576976776123, 2.282695770263672, 0.8957786560058594, -1.5273020267486572, 0.13760435581207275, -1.7374966144561768, -2.7027084827423096, 1.8705459833145142], [1.4079771041870117, -1.9817942380905151, 0.0369202122092247, -0.9844365119934082, -4.2884416580200195, 1.8846664428710938, 1.8704525232315063, -1.4017966985702515], [-3.379122734069824, 0.09469131380319595, 4.490108489990234, -5.290116786956787, -1.405097484588623, -2.2169063091278076, -0.3756248652935028, 2.7331652641296387], [-1.9806249141693115, -6.704826354980469, 2.821531295776367, -2.3095901012420654, 5.024665355682373, -1.7523157596588135, 2.347227096557617, -1.8917285203933716], [-1.491750717163086, -1.8015186786651611, 1.793344259262085, -1.7656536102294922, -0.9873808026313782, -0.4186117649078369, 1.0728782415390015, 1.0915088653564453], [-2.9145991802215576, 3.268338441848755, 1.7108567953109741, -2.40608286857605, -0.703242838382721, -3.4441330432891846, -4.142127513885498, 3.8313188552856445], [-0.28163471817970276, -0.9890317916870117, 1.324102520942688, -1.7566710710525513, -2.9611306190490723, 0.6361138224601746, 1.256118655204773, -0.030743680894374847], [0.22869446873664856, -0.49248793721199036, 1.2546058893203735, -2.2325658798217773, -4.097532749176025, 1.3370161056518555, 1.0349591970443726, -0.5891191959381104], [-4.888028621673584, 6.211283206939697, 3.9587490558624268, -5.65533971786499, -2.3313076496124268, -5.017124652862549, -6.3975911140441895, 5.752612113952637]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 88 s of 3600 s]
~~~~

### Step 25: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.675065517425537, -7.102773666381836, -4.284335136413574, 2.5684006214141846, -4.920279026031494, 4.441141128540039, 3.5014142990112305, -5.1580810546875], [-2.309187889099121, 2.413571357727051, 0.38105323910713196, -0.6138514280319214, 0.9543077945709229, -3.5435259342193604, -3.9695894718170166, 3.7246859073638916], [-1.9549071788787842, -5.315521240234375, 1.8863145112991333, -1.3022934198379517, 5.804425239562988, -1.7422537803649902, 1.129859447479248, -2.265850067138672], [-0.4205304980278015, 0.4473186433315277, -0.5230600833892822, 0.493551105260849, 0.14837846159934998, -0.9025685787200928, -1.1236064434051514, 0.7695640325546265], [-2.1831045150756836, -2.8082785606384277, 1.318239688873291, -0.8933314085006714, -0.0931614339351654, -1.774151086807251, 1.0176869630813599, 2.7664592266082764], [-0.2859949767589569, -4.9446306228637695, -0.10270737111568451, 0.5597834587097168, 2.6288609504699707, -0.4697703421115875, 1.8487683534622192, -1.51594877243042], [4.401978969573975, -6.183530807495117, -3.3031020164489746, 1.4917562007904053, -3.728388786315918, 4.194514751434326, 3.147244930267334, -4.583097457885742], [-1.6619367599487305, 2.322288990020752, 0.12269824743270874, -0.20867063105106354, 0.3447052240371704, -2.627638578414917, -3.315772294998169, 2.665112257003784], [3.739703416824341, -5.485735893249512, -2.2567055225372314, 1.358697533607483, -4.593344211578369, 3.5879056453704834, 3.474041700363159, -3.4769036769866943], [-2.4936511516571045, 1.9429458379745483, 4.015056133270264, -5.465765953063965, -2.062169313430786, 1.277977705001831, -0.3655438721179962, -0.3337903320789337], [-1.0123441219329834, -3.4843130111694336, 2.3238682746887207, -2.5929486751556396, 2.546053886413574, 0.63951575756073, 1.252636194229126, -2.5476810932159424], [-0.9390483498573303, -0.4339939057826996, -1.183483600616455, 1.8094770908355713, 0.5043462514877319, -1.20231032371521, -1.0956953763961792, 1.7406615018844604], [-2.5232315063476562, 2.4781715869903564, 3.1844680309295654, -4.427986145019531, -1.6142460107803345, 0.19642364978790283, -1.2224223613739014, 0.5143907070159912], [-1.3011188507080078, -2.7181551456451416, 0.7657555341720581, -0.1404438018798828, 0.018211767077445984, -0.46272602677345276, 1.3104723691940308, 1.1128368377685547], [2.199955463409424, -3.5662662982940674, -0.0715869665145874, -1.0911253690719604, -4.467827796936035, 3.6493701934814453, 2.736785411834717, -2.872685194015503], [-3.7547764778137207, 4.455265522003174, 3.4327504634857178, -4.665482044219971, -2.018286943435669, -1.9547462463378906, -3.7385199069976807, 2.6843607425689697]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 88 s of 3600 s]
~~~~

### Step 26: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.966041326522827, 1.4766249656677246, 3.7331204414367676, -4.752633094787598, -1.7405542135238647, -1.7930467128753662, -1.051558494567871, 2.36780047416687], [-3.8960673809051514, 2.6820132732391357, 4.405330181121826, -6.0024919509887695, -1.760179042816162, -3.0003325939178467, -2.4737746715545654, 3.523198366165161], [-2.473154306411743, -3.636669874191284, 3.931999921798706, -4.307899475097656, 3.2529211044311523, -0.9939587712287903, 1.5005031824111938, -1.190187931060791], [-3.503728151321411, -1.629457950592041, 5.373854160308838, -5.594351291656494, -1.207903265953064, -1.5748214721679688, 1.1077035665512085, 1.9621143341064453], [-4.550415992736816, 4.247670650482178, 4.046187877655029, -5.744650840759277, -1.7227554321289062, -4.367683410644531, -4.639601230621338, 5.121609687805176], [-3.8101980686187744, 1.182090401649475, 4.7825798988342285, -5.950765609741211, -1.410009503364563, -2.703763484954834, -1.2203271389007568, 3.105731248855591], [-2.6026132106781006, 1.5744153261184692, 3.2475860118865967, -4.171098709106445, -1.7354846000671387, -1.4058873653411865, -1.0057824850082397, 1.9888126850128174], [-3.781498908996582, 4.489957809448242, 3.6030936241149902, -5.110755920410156, -2.1920814514160156, -2.691365957260132, -3.9206199645996094, 3.3365328311920166], [2.222470760345459, -5.816539764404297, -2.028024435043335, 1.7106693983078003, -1.061513900756836, 2.1106088161468506, 3.040113687515259, -2.7286176681518555], [-2.6780080795288086, -6.00526237487793, 3.883852958679199, -2.700387477874756, 2.5002214908599854, -1.868272066116333, 2.7761361598968506, 0.2051054835319519], [-0.7900949120521545, -8.899544715881348, 1.4892038106918335, -1.1671006679534912, 4.927886486053467, -0.28012898564338684, 3.6006202697753906, -3.908116102218628], [0.32327088713645935, -4.332789421081543, -1.5794756412506104, 2.251802444458008, 0.7395318746566772, 0.4031694829463959, 1.9377052783966064, -0.922714352607727], [-2.076611042022705, -1.7413350343704224, 1.6911152601242065, -1.701438546180725, 1.542881965637207, -2.7477338314056396, -0.3901968002319336, 2.2425951957702637], [2.074922800064087, -5.16335391998291, -1.7727642059326172, 1.2821762561798096, -0.9852814078330994, 2.1175267696380615, 2.642108678817749, -2.766477346420288], [2.2918038368225098, -4.666569709777832, -1.7518774271011353, 0.9132677316665649, -1.6193630695343018, 2.5492656230926514, 2.4696409702301025, -2.9484755992889404], [-1.9547417163848877, 0.6625592708587646, 1.5646123886108398, -2.1918795108795166, 0.48606234788894653, -2.234123468399048, -1.6000442504882812, 2.1024527549743652]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 88 s of 3600 s]
~~~~

### Step 27: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1560015678405762, -1.2854092121124268, -0.2804482579231262, -0.789126992225647, -3.0776593685150146, 1.79115629196167, 1.138761043548584, -1.4624831676483154], [-3.5832395553588867, 3.5567092895507812, 2.4413843154907227, -3.5185670852661133, -0.54547119140625, -4.309002876281738, -4.608849048614502, 4.76039981842041], [-3.1573963165283203, -5.381476879119873, 3.9601094722747803, -3.470932960510254, 5.431837558746338, -2.9666049480438232, 1.4457136392593384, -0.46858155727386475], [-1.997546672821045, -1.789430022239685, 3.020941734313965, -3.065614700317383, -1.4510278701782227, -0.4838637709617615, 1.2959829568862915, 1.188979983329773], [-2.9883463382720947, 2.2728805541992188, 1.741647481918335, -2.2575104236602783, -0.20310954749584198, -3.687124013900757, -3.62290358543396, 4.186614990234375], [-1.3495206832885742, -2.877197265625, 1.9099382162094116, -2.1339876651763916, 1.0035806894302368, -0.9358790516853333, 1.4713764190673828, 0.14806091785430908], [-0.44204995036125183, 0.7741407155990601, 0.9953621625900269, -1.9600505828857422, -2.3654112815856934, 0.5986257195472717, -0.24974234402179718, -0.10921771824359894], [-3.5628583431243896, 4.917101860046387, 2.4857189655303955, -3.689601421356201, -1.4060815572738647, -3.7505946159362793, -5.204800605773926, 4.152807712554932], [2.5316250324249268, -3.6480374336242676, -1.733554482460022, 1.1743884086608887, -3.233950138092041, 1.895777940750122, 2.3908071517944336, -1.9356770515441895], [-3.143657684326172, 2.3595030307769775, 2.2047181129455566, -3.2021291255950928, -0.30279308557510376, -4.202301979064941, -3.6313560009002686, 4.59381103515625], [1.1733520030975342, -5.36331844329834, -0.49953386187553406, -0.10537794232368469, 0.3696926236152649, 1.6681411266326904, 2.589817762374878, -2.8159921169281006], [-1.1728184223175049, 0.3308469355106354, 1.4700199365615845, -1.8446640968322754, -1.4420058727264404, -0.8153140544891357, -0.21296758949756622, 1.2161020040512085], [-2.3989646434783936, 1.9333105087280273, 0.9881335496902466, -1.2053654193878174, 0.06479158997535706, -3.5985801219940186, -3.4791176319122314, 4.125981330871582], [0.15910443663597107, -4.135804176330566, -0.0181063711643219, 0.23044082522392273, -0.7675443291664124, 0.02469514310359955, 2.514812707901001, 0.17238140106201172], [1.9982712268829346, -2.5961620807647705, -0.7931919097900391, -0.12075236439704895, -3.5666263103485107, 2.1337203979492188, 1.8870632648468018, -1.905436396598816], [-4.513421058654785, 5.986488342285156, 3.5978217124938965, -5.30560827255249, -2.227979898452759, -3.5168607234954834, -5.711617946624756, 4.360274314880371]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 63 of 90; tool time used 88 s of 3600 s]
~~~~

### Step 28: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.880685567855835, -4.23320198059082, -2.1203551292419434, 1.6500366926193237, -3.413821220397949, 1.9472486972808838, 2.6116883754730225, -1.7732970714569092], [1.1468143463134766, -3.762845993041992, 0.39736437797546387, -1.5722532272338867, -1.5427743196487427, 2.7708778381347656, 2.2776527404785156, -2.3741564750671387], [-1.409273624420166, -8.012136459350586, 2.4918477535247803, -2.9472005367279053, 6.268372058868408, -0.007936723530292511, 2.6732594966888428, -4.784553527832031], [-1.2955384254455566, 1.7130364179611206, 0.7942343950271606, -1.2584373950958252, -1.1119524240493774, -1.9184460639953613, -2.274200916290283, 2.317491054534912], [-1.6090149879455566, 0.926350474357605, 1.0342925786972046, -1.1646466255187988, -0.7154713273048401, -2.263392925262451, -1.7632603645324707, 2.8286378383636475], [0.4093635082244873, -3.407435655593872, -0.022994637489318848, 0.1327390819787979, -1.438706398010254, 0.21636125445365906, 2.043170213699341, 0.34471338987350464], [2.6764309406280518, -3.962393045425415, -1.6874048709869385, 0.9824219942092896, -3.4283628463745117, 2.215139865875244, 2.417987108230591, -2.0472323894500732], [-3.3809502124786377, 4.626956939697266, 3.3090124130249023, -4.786136150360107, -2.6415529251098633, -2.0697519779205322, -3.806849241256714, 2.86790132522583], [-0.5643428564071655, 1.0403873920440674, 0.6656129360198975, -1.136979103088379, -1.860085368156433, -0.0804901272058487, -0.557076096534729, 0.1851302683353424], [-3.027437210083008, 0.17315420508384705, 3.362086296081543, -4.286624431610107, -0.042972810566425323, -3.0286149978637695, -1.0594557523727417, 2.8355093002319336], [-1.0158381462097168, -5.377053737640381, 1.3452037572860718, -1.265381932258606, 3.6684799194335938, -0.5219502449035645, 2.0420427322387695, -2.3057126998901367], [-1.4467897415161133, -2.4825026988983154, 2.1937084197998047, -2.229158401489258, -0.82587730884552, -0.5954456329345703, 1.7058523893356323, 0.8260289430618286], [-2.123250961303711, 2.685279607772827, 0.6969327926635742, -1.1654438972473145, -0.02280348539352417, -2.34875226020813, -3.4331271648406982, 2.4999444484710693], [-0.5648370981216431, 0.4697006642818451, 0.5118858814239502, -0.6898902654647827, -1.3477823734283447, -0.3175927400588989, -0.2567019462585449, 0.3912826478481293], [-0.6611366271972656, 1.060051679611206, 0.682384729385376, -0.9993566274642944, -1.4967743158340454, -0.34292930364608765, -0.6703300476074219, 0.3802891671657562], [-3.465725898742676, 4.6690993309021, 2.4017302989959717, -3.6870744228363037, -1.0686901807785034, -3.6251204013824463, -4.958590507507324, 3.9550938606262207]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 62 of 90; tool time used 88 s of 3600 s]
~~~~

### Step 29: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.003422260284424, -7.053354740142822, -4.181674003601074, 2.4365122318267822, -4.1132731437683105, 4.305149555206299, 3.484297513961792, -5.099518299102783], [-2.053454637527466, 1.4532203674316406, 0.5111124515533447, -0.8768703937530518, 1.1410809755325317, -2.919297933578491, -2.8942720890045166, 2.886090040206909], [-1.3789803981781006, -7.169124603271484, 1.7291927337646484, -1.4937926530838013, 4.997857093811035, -1.045859932899475, 2.6356940269470215, -2.807276725769043], [-0.08154459297657013, -0.4062497913837433, -1.0121023654937744, 1.1694890260696411, 0.35076189041137695, -0.11127080768346786, -0.3893953859806061, -0.30371424555778503], [-1.1843194961547852, -4.042519569396973, 0.6718909740447998, -0.2424958497285843, 0.8918986916542053, -1.6345734596252441, 1.6723462343215942, 1.6189182996749878], [-0.9632800817489624, -4.744630336761475, 0.47309425473213196, -0.07642333954572678, 3.7425289154052734, -0.7720569372177124, 1.5986170768737793, -1.874210238456726], [4.172371864318848, -6.168812274932861, -3.3227806091308594, 1.4373897314071655, -3.630791425704956, 4.5270891189575195, 3.2792837619781494, -4.851253509521484], [-1.4702816009521484, 1.4488551616668701, 0.21960893273353577, -0.5377626419067383, 0.7794010639190674, -1.951127290725708, -2.3340821266174316, 1.8056190013885498], [1.4994823932647705, -2.8556225299835205, -1.7545887231826782, 1.0179202556610107, -1.1336867809295654, 1.5463809967041016, 1.5637198686599731, -1.8707375526428223], [-0.2126309722661972, 0.5319272875785828, -0.8251063823699951, 0.45623841881752014, -0.7414343357086182, 0.19349485635757446, -0.9280873537063599, -0.08961381763219833], [-2.189204692840576, -5.324031829833984, 2.1904444694519043, -1.8419817686080933, 5.747918605804443, -1.8049860000610352, 1.362004041671753, -2.1066629886627197], [-1.7410664558410645, 2.3941550254821777, -0.22921767830848694, 0.21711686253547668, 0.7520583868026733, -2.64616060256958, -3.5860729217529297, 2.552462339401245], [-0.29010695219039917, 0.3820295035839081, -0.832984447479248, 0.6750669479370117, -0.2143651396036148, 0.010695114731788635, -0.8708411455154419, -0.0659659281373024], [0.47371727228164673, -4.565412998199463, -0.7113378047943115, 0.6884876489639282, 1.009902000427246, 0.5104175209999084, 2.3136675357818604, -1.5768685340881348], [1.4802570343017578, -2.336643934249878, -1.633558750152588, 0.9394887685775757, -1.4688317775726318, 1.5009338855743408, 1.3350094556808472, -1.657517910003662], [-3.0747554302215576, 4.2823567390441895, 1.7162824869155884, -2.7789413928985596, -0.9094426035881042, -2.4914515018463135, -4.490630626678467, 2.875319004058838]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 61 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 30: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.388105869293213, -3.2843706607818604, -1.0434017181396484, 0.9440712928771973, -2.00380277633667, 1.043410301208496, 1.9829564094543457, -0.5367650389671326], [-1.7144594192504883, -0.3344348073005676, 1.453020691871643, -1.6897566318511963, -0.35520052909851074, -1.9284696578979492, -0.7427747249603271, 2.471942901611328], [-1.7376935482025146, -6.630115985870361, 2.9461405277252197, -2.974827527999878, 5.252817630767822, -0.8247784376144409, 2.149874687194824, -3.0883607864379883], [-0.6090351939201355, -4.699127197265625, -0.5289895534515381, 1.1105085611343384, -0.40086108446121216, -0.11764198541641235, 2.5121195316314697, 1.1406482458114624], [-1.60257887840271, 1.8545567989349365, -0.1028207391500473, 0.3494981527328491, 0.40052926540374756, -2.7783381938934326, -3.2118051052093506, 3.0607616901397705], [-0.9254257678985596, -2.9090566635131836, 0.7677799463272095, -0.52886563539505, -0.462516188621521, -0.5686864852905273, 1.4937907457351685, 1.3017135858535767], [1.3792226314544678, -2.6628408432006836, -0.6234432458877563, 0.2375507354736328, -2.4927892684936523, 1.2911272048950195, 1.6624550819396973, -0.7837742567062378], [-2.364436388015747, 1.851348876953125, 1.8194358348846436, -2.360520839691162, -0.7967025637626648, -2.163731336593628, -2.27398419380188, 2.754805088043213], [2.9676907062530518, -4.770565032958984, -1.852614402770996, 1.1972485780715942, -3.5082144737243652, 2.5024566650390625, 2.959113836288452, -2.368990421295166], [-2.472147226333618, -2.5703346729278564, 3.2204856872558594, -3.1462197303771973, 0.48679208755493164, -2.128814697265625, 0.7279008626937866, 1.8847755193710327], [-0.9858406782150269, -7.514343738555908, 2.232973337173462, -2.2549126148223877, 4.365922451019287, -0.26979053020477295, 2.841458320617676, -3.3005709648132324], [-0.8098973631858826, -0.9008694887161255, 0.8439323902130127, -0.9484279155731201, -0.5631615519523621, -0.6356878876686096, 0.27765321731567383, 1.0102392435073853], [-2.1341731548309326, 0.6629170775413513, 1.393432855606079, -1.7462551593780518, -0.28152066469192505, -2.7549192905426025, -1.9850631952285767, 3.3708348274230957], [1.5993571281433105, -3.3688623905181885, -0.6362611055374146, 0.1372205764055252, -2.2386186122894287, 1.810990333557129, 2.0965027809143066, -1.5822710990905762], [3.1930582523345947, -4.319465160369873, -1.2331887483596802, -0.26625120639801025, -4.613534450531006, 3.7763733863830566, 2.8409407138824463, -3.413907051086426], [-2.6236824989318848, 3.024060010910034, 1.7469630241394043, -2.4798696041107178, -0.8017949461936951, -2.925964117050171, -3.578455686569214, 3.2908453941345215]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 60 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 31: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.104874849319458, -1.5980944633483887, -1.1830083131790161, 0.5631090402603149, -1.6427396535873413, 1.445488691329956, 1.0089454650878906, -1.4417237043380737], [-2.943960666656494, 4.140564441680908, 1.3524727821350098, -2.276721239089966, -0.14829528331756592, -3.324756145477295, -4.8479719161987305, 3.4963512420654297], [-1.4148733615875244, -5.910540580749512, 1.7162834405899048, -1.4676439762115479, 4.299684524536133, -1.1207246780395508, 2.1772258281707764, -2.108569860458374], [-0.5881503224372864, -3.8792357444763184, 0.36327502131462097, -0.12094896286725998, -0.04622003436088562, -0.48586514592170715, 2.072537660598755, 0.7001906633377075], [-2.3745648860931396, 3.116563081741333, 0.6340978145599365, -1.070008635520935, 0.28884440660476685, -2.918032646179199, -4.134486675262451, 3.010632038116455], [-1.0620752573013306, -3.4673776626586914, 0.5631711483001709, -0.3003312051296234, 2.442021131515503, -1.147651195526123, 1.2895147800445557, -0.23184072971343994], [0.5951605439186096, -0.8428667187690735, -1.1503945589065552, 0.9592894315719604, -1.0444828271865845, 0.6595304608345032, 0.2895497679710388, -0.7364645004272461], [-2.5281476974487305, 3.6658549308776855, 1.0292493104934692, -1.660345196723938, -0.466600239276886, -2.525195837020874, -4.115322113037109, 2.6347708702087402], [3.621999979019165, -6.034997463226318, -3.3974173069000244, 2.63521409034729, -2.5318636894226074, 2.678464412689209, 3.0656111240386963, -3.334289789199829], [-2.363116979598999, -1.6448626518249512, 1.1759573221206665, -1.0733585357666016, 2.662585973739624, -3.7204320430755615, -1.331038475036621, 2.8977320194244385], [-1.5448036193847656, -6.727268218994141, 1.8167743682861328, -1.32265305519104, 5.1075758934021, -0.9302842617034912, 2.3097712993621826, -2.976330041885376], [0.08368642628192902, -3.929654598236084, -1.8961114883422852, 2.930783987045288, 0.835213840007782, -0.3624335825443268, 1.4620652198791504, 0.1743570864200592], [-1.9565856456756592, -0.11953680962324142, -0.06212335824966431, 0.2672004997730255, 1.575218915939331, -3.143406629562378, -2.229804754257202, 3.502142906188965], [-0.8367244005203247, -7.781234264373779, -0.3148808181285858, 1.615006446838379, 3.1727612018585205, -0.925347626209259, 3.3902270793914795, -0.9304656386375427], [3.3475615978240967, -5.283554553985596, -3.3997251987457275, 2.6572444438934326, -2.471076250076294, 2.443288564682007, 2.5845096111297607, -3.0575110912323], [-2.377990961074829, 2.3352882862091064, 1.1139870882034302, -1.9850428104400635, 0.5739924311637878, -2.6938869953155518, -3.324537992477417, 2.826212167739868]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 59 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 32: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.47425729036331177, -3.2398624420166016, -1.462412714958191, 1.745556354522705, 0.4590526223182678, 0.4009339511394501, 1.4569820165634155, -0.9593381285667419], [-1.1021602153778076, 0.5204900503158569, -0.43567073345184326, 0.5935088396072388, 1.37050199508667, -0.9069847464561462, -1.262671709060669, 0.3141767382621765], [-1.3997502326965332, -6.733819961547852, 1.150345802307129, -0.6497972011566162, 4.851895332336426, -1.3051023483276367, 2.425069808959961, -2.1818454265594482], [-1.20125150680542, 1.2982381582260132, -0.9988981485366821, 1.3117117881774902, 0.9046562910079956, -1.7330000400543213, -2.552971124649048, 1.5210753679275513], [-1.7780640125274658, 1.2314785718917847, 0.01806071400642395, -0.1371288299560547, 1.2011343240737915, -2.761274576187134, -2.752943277359009, 2.7305567264556885], [-0.6739649176597595, -5.171629905700684, -0.5471731424331665, 1.4045355319976807, 2.2902536392211914, -0.8405949473381042, 2.1220226287841797, -0.32336166501045227], [0.27034106850624084, -1.702789068222046, -1.1997175216674805, 1.2569648027420044, 0.25212907791137695, 0.3053313195705414, 0.5910570621490479, -0.7448573708534241], [-2.6179232597351074, 3.6531424522399902, 0.8698186874389648, -1.608978033065796, -0.15413381159305573, -2.346773147583008, -4.113731861114502, 2.5537781715393066], [2.516127347946167, -3.4517159461975098, -2.3018133640289307, 1.6304866075515747, -2.4719276428222656, 2.0012929439544678, 1.9806535243988037, -2.2847208976745605], [-2.327239990234375, -3.4684135913848877, 1.6467411518096924, -1.1254109144210815, 1.8307185173034668, -2.808746814727783, 0.9001761674880981, 2.363790512084961], [-1.760277509689331, -6.298655986785889, 1.836846947669983, -1.4097065925598145, 5.795884609222412, -1.4318978786468506, 1.7590038776397705, -2.7464425563812256], [-0.9594787955284119, -5.701258659362793, -0.5400887727737427, 1.4224419593811035, 0.2913832664489746, -0.7428544759750366, 2.9819602966308594, 1.4579596519470215], [-1.8773458003997803, 2.094067335128784, 0.199433833360672, -0.40505391359329224, 0.747772216796875, -2.5101430416107178, -3.199608087539673, 2.5814220905303955], [1.2140915393829346, -2.8014466762542725, -1.4370332956314087, 1.2638276815414429, -1.4063910245895386, 1.1352241039276123, 1.7907699346542358, -1.1138641834259033], [2.6434128284454346, -3.4980714321136475, -2.3224642276763916, 1.6147451400756836, -2.6808738708496094, 2.187703847885132, 2.033297538757324, -2.4543681144714355], [-1.6757171154022217, 1.6700083017349243, 0.3123774230480194, -0.4351184070110321, 0.4908255338668823, -2.5665009021759033, -2.8060758113861084, 2.686460018157959]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 58 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 33: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.129861354827881, -5.8180460929870605, -2.767548084259033, 0.8980945348739624, -3.612452983856201, 4.071474552154541, 2.971085786819458, -4.331813812255859], [-4.314618110656738, 5.354684352874756, 3.381464719772339, -4.832259654998779, -1.7672377824783325, -3.8435935974121094, -5.4666266441345215, 4.5732269287109375], [-2.8907272815704346, -4.11662483215332, 3.536203145980835, -3.2633321285247803, 6.032351970672607, -2.1386117935180664, 0.44960734248161316, -1.8482344150543213], [-2.5352840423583984, 3.3662869930267334, 1.6385644674301147, -2.871438980102539, -0.5557395815849304, -2.0821661949157715, -3.5032458305358887, 2.487302541732788], [-2.6704816818237305, -0.19853293895721436, 2.3781802654266357, -2.6276557445526123, -0.6897242069244385, -2.298959255218506, -0.9235682487487793, 3.0918843746185303], [-1.9329681396484375, -3.3878281116485596, 2.109018564224243, -1.9447298049926758, 4.5715107917785645, -1.6826965808868408, 0.44024941325187683, -1.1351964473724365], [4.999165058135986, -6.824669361114502, -2.6227705478668213, 0.13936379551887512, -5.369082450866699, 5.817570686340332, 4.057584285736084, -5.646952152252197], [-4.571346282958984, 6.34869384765625, 3.1539342403411865, -4.604979038238525, -1.8927037715911865, -4.331469535827637, -6.56446647644043, 5.068877220153809], [2.813019037246704, -5.031342506408691, -2.0193960666656494, 1.4951963424682617, -2.8354649543762207, 2.4853787422180176, 3.043342113494873, -2.5338892936706543], [-0.09159667044878006, -0.31241530179977417, 0.4305463135242462, -1.1308553218841553, -1.2425137758255005, 0.4321504831314087, 0.2368534505367279, -0.07933948934078217], [-1.5630125999450684, -8.599101066589355, 2.3984665870666504, -2.0118296146392822, 5.688695907592773, -0.9772757291793823, 3.267922878265381, -3.5418078899383545], [-2.367433786392212, 1.2778327465057373, 0.9954994916915894, -1.3737080097198486, 0.5306702256202698, -3.6170144081115723, -3.014512777328491, 4.025572299957275], [-0.9495484232902527, 1.584107518196106, 0.7276488542556763, -1.3007655143737793, -1.010057806968689, -0.8653598427772522, -1.500061273574829, 1.0103777647018433], [-0.32270798087120056, -6.336503505706787, 0.07972195744514465, 0.4887210428714752, 0.5267231464385986, 0.11343798041343689, 3.536097526550293, -0.30238041281700134], [2.4513261318206787, -4.315775394439697, -1.6281344890594482, 1.100064754486084, -2.876500368118286, 2.256470203399658, 2.7095494270324707, -2.2042431831359863], [-4.506976127624512, 4.970702648162842, 3.504213571548462, -5.285061359405518, -1.2595456838607788, -4.5767822265625, -5.521887302398682, 5.245993137359619]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 34: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5734341144561768, -4.972440719604492, -1.9009541273117065, 1.734339952468872, -0.2031770497560501, 1.319122314453125, 2.211061954498291, -2.0134429931640625], [-2.004424571990967, -2.3653597831726074, 1.6682624816894531, -1.5433024168014526, 2.082152843475342, -2.7885141372680664, -0.007675085216760635, 1.9482569694519043], [-2.3376195430755615, -6.560846328735352, 2.659045457839966, -2.0356931686401367, 6.440311908721924, -1.7034740447998047, 1.8175603151321411, -2.942955732345581], [-0.006219357252120972, -7.447146415710449, -1.4267027378082275, 2.5502991676330566, 1.2800651788711548, 0.14580707252025604, 3.5462212562561035, -0.46732383966445923], [-1.0029122829437256, 0.7327640652656555, -0.8431421518325806, 1.0854487419128418, 0.7351812124252319, -2.0237984657287598, -2.2344748973846436, 2.2763195037841797], [-0.4376087784767151, -6.110151767730713, -0.37037473917007446, 1.1728593111038208, 1.9105490446090698, -0.541898250579834, 2.7531723976135254, -0.5078772306442261], [0.42338597774505615, -3.782040596008301, -0.6109182834625244, 0.6735802888870239, 0.7614828944206238, 0.4164091944694519, 1.5940442085266113, -1.2028394937515259], [-1.6025097370147705, 1.4590898752212524, 0.9884419441223145, -1.4388481378555298, -0.18510101735591888, -1.4179372787475586, -1.784448266029358, 1.6758816242218018], [0.6424753665924072, -2.038388967514038, -0.22938360273838043, -0.007499702274799347, -2.0003812313079834, 0.8230741620063782, 1.6105459928512573, -0.5429000854492188], [-1.245697259902954, -6.482344627380371, 1.7143409252166748, -0.9899451732635498, 0.24563974142074585, -0.59450763463974, 3.7410683631896973, 0.5372118353843689], [-2.3872861862182617, -6.788850784301758, 2.485015869140625, -1.727500557899475, 5.9105987548828125, -2.70242977142334, 2.032620668411255, -1.180221676826477], [-1.1463344097137451, 1.5216140747070312, 0.9568697214126587, -1.2830438613891602, -0.9619116187095642, -1.4536635875701904, -1.5685420036315918, 1.4949787855148315], [-2.887573480606079, 0.7941980957984924, 1.7574100494384766, -2.265434980392456, 0.4437006115913391, -4.152406215667725, -2.6996090412139893, 4.460480690002441], [0.4882735013961792, -1.5926512479782104, -0.15968599915504456, -0.11538316309452057, -1.7175922393798828, 0.670146107673645, 1.267420768737793, -0.45138293504714966], [0.7378506660461426, -1.2753385305404663, -0.26266220211982727, -0.22030875086784363, -2.134570598602295, 0.9494753479957581, 1.099012017250061, -0.7832976579666138], [-3.0917556285858154, 3.9720218181610107, 1.8732781410217285, -2.765856981277466, -0.750925600528717, -3.8151566982269287, -4.682039737701416, 4.135173797607422]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 35: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.1401519775390625, -6.991413116455078, -3.8862671852111816, 1.9937524795532227, -4.275669574737549, 4.5343732833862305, 3.443643569946289, -5.1316094398498535], [-1.7715015411376953, 0.8765698075294495, 0.44891592860221863, -0.7324402332305908, 1.057061791419983, -2.712846279144287, -2.349353313446045, 2.7040703296661377], [-2.1746153831481934, -6.895114898681641, 2.516108989715576, -2.214317560195923, 6.254499912261963, -1.7731013298034668, 2.059818983078003, -2.7093701362609863], [-0.40559709072113037, -5.329940319061279, -1.2727288007736206, 2.208386182785034, 0.6385198831558228, -0.6291162371635437, 2.4972586631774902, 1.0318399667739868], [-1.8668386936187744, 0.9417396187782288, 0.06275415420532227, 0.04907095432281494, 1.0907005071640015, -2.902003765106201, -2.705188035964966, 3.2229132652282715], [-1.3234455585479736, -4.641884803771973, 0.6796319484710693, -0.05992807075381279, 3.973956346511841, -1.499495029449463, 1.351644515991211, -1.0669053792953491], [5.346908092498779, -6.9186692237854, -3.5443360805511475, 1.3828983306884766, -5.124223232269287, 5.667020797729492, 3.795030355453491, -5.771777629852295], [-1.9132189750671387, 2.648479700088501, 0.5628774166107178, -1.121116280555725, 0.22456271946430206, -2.3928890228271484, -3.357208490371704, 2.4451112747192383], [1.042567491531372, -3.951180934906006, -1.8812452554702759, 2.0055325031280518, -1.8437680006027222, 1.207827091217041, 2.588528871536255, -0.6376894116401672], [-2.4259190559387207, -0.5556389689445496, 0.788488507270813, -0.5996814966201782, 1.1178134679794312, -2.902660369873047, -1.4591624736785889, 3.3079700469970703], [-0.9644982218742371, -3.424118995666504, 1.4671260118484497, -1.2165447473526, 2.5308938026428223, -0.29808950424194336, 1.1826092004776, -1.6619714498519897], [-1.3648791313171387, -1.8958606719970703, -0.23629575967788696, 0.7657821178436279, 0.173956960439682, -0.851926863193512, 0.5590524673461914, 1.6288466453552246], [-2.3249223232269287, 0.6146149039268494, 0.16573110222816467, 0.0635618269443512, 1.1380350589752197, -2.9033658504486084, -2.570336103439331, 3.4787635803222656], [-1.453122615814209, -3.7371654510498047, -0.28427448868751526, 1.1733428239822388, 0.8141871690750122, -0.8843544125556946, 1.6427052021026611, 1.4136470556259155], [0.818983256816864, -3.1817214488983154, -1.01072359085083, 0.984947919845581, -2.121354341506958, 1.3965866565704346, 2.287914991378784, -0.7173520922660828], [-2.5971012115478516, 3.043123483657837, 1.5225367546081543, -2.223421335220337, -0.8262588381767273, -1.8774807453155518, -3.22515869140625, 2.311856746673584]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 36: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7156436443328857, -3.2416508197784424, -1.8252832889556885, 1.296255111694336, -1.306520938873291, 1.5032975673675537, 1.7142938375473022, -1.7444465160369873], [-0.1852770745754242, 4.597753286361694e-05, -0.860127329826355, 0.8866199254989624, 0.10313542187213898, -0.09819521754980087, -0.5851658582687378, -0.13710179924964905], [-1.2431097030639648, -5.803859710693359, 1.665856122970581, -1.7524436712265015, 4.566251277923584, -0.3945881426334381, 1.9677605628967285, -3.0639829635620117], [-0.9254144430160522, 1.6426547765731812, -0.8073172569274902, 0.9137393236160278, 0.01176411658525467, -1.5537292957305908, -2.533921480178833, 1.3993675708770752], [-1.1034438610076904, 1.2360557317733765, -0.19683010876178741, -0.0049443356692790985, 0.4157676696777344, -1.7682580947875977, -2.1509203910827637, 1.7602136135101318], [0.6051025986671448, -3.974674940109253, -1.227138638496399, 1.4468190670013428, 0.08569898456335068, 0.5094835758209229, 2.037935733795166, -0.7522263526916504], [1.1053502559661865, -1.7715293169021606, -1.6012362241744995, 1.2417834997177124, -1.0853829383850098, 0.946760356426239, 0.8357878923416138, -1.1062082052230835], [-2.673651695251465, 4.134738922119141, 0.732785701751709, -1.233368158340454, -0.5313647985458374, -2.7584636211395264, -4.751026153564453, 2.796377420425415], [4.674191474914551, -6.609423637390137, -3.7741165161132812, 2.499044895172119, -3.6764376163482666, 3.6737451553344727, 3.1416354179382324, -4.345574855804443], [0.08674933016300201, -6.416654109954834, 0.42373332381248474, -0.1624404788017273, 0.8671860098838806, -0.13414883613586426, 3.1153621673583984, -0.7030678987503052], [0.1534331738948822, -8.585779190063477, 0.6590461730957031, -0.5831725597381592, 3.6366493701934814, 0.595698356628418, 3.534025192260742, -4.129775047302246], [0.7475569844245911, -6.171516418457031, -1.6177374124526978, 2.219125270843506, 0.24406184256076813, 0.719882071018219, 2.967352867126465, -0.8430894613265991], [-0.37380602955818176, -0.943769633769989, -1.2241716384887695, 1.614898443222046, 1.0111204385757446, -0.6393290758132935, -0.7743853330612183, 0.41739219427108765], [2.892033815383911, -5.581560134887695, -2.6827914714813232, 2.049532413482666, -1.8497024774551392, 2.438292980194092, 2.696146249771118, -2.9394307136535645], [4.511948108673096, -6.0652008056640625, -3.5032923221588135, 2.314018487930298, -3.818446397781372, 3.607994794845581, 2.9981820583343506, -4.176906108856201], [-0.21225030720233917, -0.9453057646751404, -0.3360368013381958, 0.34146848320961, 0.5352432131767273, -0.5522140264511108, -0.15020695328712463, 0.35534751415252686]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 37: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.468134880065918, -3.2799456119537354, -2.624201536178589, 1.5048248767852783, -2.454026222229004, 2.343345880508423, 1.7612959146499634, -2.587588310241699], [-2.723193407058716, 3.7350175380706787, 0.7164937257766724, -1.445130467414856, 0.47992897033691406, -3.219512701034546, -4.72908878326416, 3.2667222023010254], [-2.354712724685669, -4.738223075866699, 2.2752935886383057, -1.8058918714523315, 5.1340227127075195, -2.2375872135162354, 1.2563362121582031, -1.083421230316162], [-1.122934103012085, 1.8608826398849487, -0.31170397996902466, 0.1864238977432251, -0.34484249353408813, -0.8944218158721924, -2.18388032913208, 0.7133878469467163], [-2.734959363937378, -2.710083484649658, 2.0436747074127197, -1.8151726722717285, 1.880548357963562, -3.7020199298858643, -0.08966830372810364, 3.2374417781829834], [-1.166255235671997, -2.844899892807007, 0.35668376088142395, 0.011988691985607147, 2.941779375076294, -1.1301674842834473, 0.8176126480102539, -0.5515174269676208], [2.720964193344116, -3.6763408184051514, -2.5197510719299316, 1.1243081092834473, -3.031982660293579, 3.1197729110717773, 2.259566307067871, -3.1721153259277344], [-2.6925978660583496, 3.8958423137664795, 0.9052838087081909, -1.5995864868164062, -0.2782871127128601, -2.7354443073272705, -4.483936309814453, 2.849005937576294], [2.1781909465789795, -4.433473587036133, -1.4159479141235352, 1.0118017196655273, -2.639171838760376, 2.2529993057250977, 2.7321741580963135, -1.983495831489563], [-2.0523083209991455, 1.7805231809616089, 2.462181806564331, -3.459625482559204, -1.1805042028427124, -0.8199139833450317, -1.4141470193862915, 1.328945517539978], [-2.47350811958313, -5.755096912384033, 3.4200291633605957, -3.0543344020843506, 5.9606733322143555, -1.48929762840271, 1.5637515783309937, -2.7680060863494873], [-1.3325355052947998, 0.5317056775093079, -0.09963434934616089, 0.38485103845596313, 0.4628257751464844, -1.9688129425048828, -1.8846944570541382, 2.4632835388183594], [-1.725893259048462, 1.8517364263534546, 1.679891586303711, -2.533618688583374, -0.82691890001297, -0.6953092217445374, -1.5677845478057861, 1.1111477613449097], [-1.6181268692016602, -5.330657482147217, 1.2808653116226196, -0.3386254608631134, 1.522039771080017, -0.9520491361618042, 2.6691653728485107, 0.4031386971473694], [1.0863032341003418, -3.358717679977417, 0.02309054136276245, -0.315308541059494, -2.663663625717163, 1.8219819068908691, 2.3228089809417725, -1.1051567792892456], [-4.413848400115967, 4.48322057723999, 4.218979358673096, -5.818923473358154, -2.1134259700775146, -3.203913450241089, -4.210232257843018, 4.021207809448242]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 53 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 38: Astra

Next fixed batch:

```execute
{"networks":["source"],"inputs":"/work/probes_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7260196208953857, -3.991759777069092, -2.8217110633850098, 3.069624185562134, -1.7613600492477417, 1.0805115699768066, 2.0206127166748047, -0.7401913404464722], [-2.116292953491211, -0.9017449021339417, 1.1290667057037354, -0.8649675846099854, 0.2665693163871765, -1.8755252361297607, -0.5713667869567871, 2.619961977005005], [-1.9660844802856445, -3.6854965686798096, 3.020078420639038, -2.9131298065185547, 4.408182621002197, -0.5169639587402344, 0.8809963464736938, -2.4509902000427246], [-1.5294363498687744, -2.8491880893707275, -1.0317484140396118, 2.2450664043426514, 1.4581522941589355, -1.025984525680542, 0.4426470696926117, 1.5800107717514038], [-1.5658328533172607, 0.6679126024246216, -0.5046957731246948, 1.0193800926208496, 0.7676593065261841, -2.151381731033325, -2.3069705963134766, 2.7073423862457275], [-1.3322064876556396, -1.6614762544631958, -0.4788861870765686, 1.2928048372268677, 0.6549749374389648, -1.4759387969970703, -0.19758836925029755, 2.220832109451294], [1.9310121536254883, -3.885948419570923, -1.853393793106079, 1.6760163307189941, -2.3733766078948975, 1.7256722450256348, 2.2822608947753906, -1.2604095935821533], [-3.2118353843688965, 3.166639804840088, 3.3533499240875244, -4.338137149810791, -1.9319024085998535, -1.3837454319000244, -2.4933557510375977, 2.1628973484039307], [-1.1852233409881592, -0.9666129350662231, 1.6706547737121582, -1.7328267097473145, -1.468813180923462, -0.0627080649137497, 0.9694780111312866, 0.6557722687721252], [-4.221060752868652, -1.5340176820755005, 6.9150309562683105, -6.875112056732178, -1.2083550691604614, -1.2460997104644775, 1.1852738857269287, 1.2349549531936646], [-1.5715234279632568, -4.282582759857178, 1.8079034090042114, -1.6182928085327148, 4.1505208015441895, -1.0060194730758667, 1.1882059574127197, -1.976393222808838], [-1.648029088973999, -0.5183075666427612, 1.3607749938964844, -1.534201979637146, -0.5597873330116272, -1.4748387336730957, -0.1183549016714096, 1.9190818071365356], [-4.397439479827881, 0.9091466069221497, 4.795977592468262, -5.754818916320801, -0.6581133604049683, -3.6191189289093018, -1.9201582670211792, 3.9981651306152344], [-1.210974931716919, -1.7888776063919067, 1.3427364826202393, -1.2263860702514648, -1.0447849035263062, -0.018068797886371613, 1.3765376806259155, 0.5706592798233032], [-1.1375515460968018, 0.43158993124961853, 1.690876841545105, -2.0300793647766113, -1.8070130348205566, 0.002772510051727295, 0.18763720989227295, 0.4989780783653259], [-4.483704090118408, 4.408214092254639, 3.525275707244873, -5.030752658843994, -1.0823673009872437, -4.639686107635498, -5.165650844573975, 5.237026214599609]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 39: Astra

The first 64 renderings per breed are complete. I’ll summarize them before measuring the alternative-framing probes and texture controls.

```python
# WHY: Summarize the fixed 512-probe measurements without changing probes, weights, or candidate maps.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=140)
Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8) for p in range(1,33)])
P=softmax(Z,axis=-1)
A=P.mean(0)
print("Mean probabilities\n",A)
maps=np.load("/work/prior_maps.npy")
scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
for k in np.argsort(scores)[-8:][::-1]:
    print(maps[k],round(float(scores[k]),3))
print("Cat within-quad means\n",softmax(Z[:,[0,3,5,6]][:,:,[0,3,5,6]],axis=-1).mean(0))
print("Paired cat unit0-versus-unit5 contrast",
      ((Z[:,0,0]-Z[:,0,5])-(Z[:,6,0]-Z[:,6,5])).mean())
np.savez("/work/summary_32.npz",Z=Z,mean_probability=A)
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results only.

**Test harness** (ran the program)

~~~~text
Mean probabilities
 [[0.263 0.029 0.077 0.118 0.021 0.202 0.237 0.053]
 [0.019 0.157 0.249 0.032 0.096 0.035 0.066 0.345]
 [0.006 0.    0.095 0.003 0.786 0.011 0.097 0.002]
 [0.028 0.121 0.141 0.147 0.075 0.027 0.168 0.291]
 [0.014 0.151 0.121 0.052 0.076 0.014 0.024 0.549]
 [0.06  0.017 0.129 0.078 0.242 0.065 0.296 0.114]
 [0.217 0.042 0.097 0.104 0.024 0.255 0.21  0.053]
 [0.005 0.503 0.114 0.011 0.029 0.005 0.004 0.329]]
[0 2 4 3 7 6 5 1] -8.757
[0 7 4 3 2 6 5 1] -9.947
[5 2 4 6 7 3 0 1] -10.376
[0 2 4 3 7 5 6 1] -10.471
[6 2 4 3 7 5 0 1] -10.544
[5 2 4 3 7 0 6 1] -10.81
[3 2 4 6 7 0 5 1] -11.016
[0 2 4 6 7 5 3 1] -11.041
Cat within-quad means
 [[0.292 0.144 0.252 0.312]
 [0.121 0.404 0.113 0.362]
 [0.103 0.166 0.123 0.607]
 [0.253 0.131 0.328 0.288]]
Paired cat unit0-versus-unit5 contrast 0.34869793528923765

[passes left 18 of 50; replies left 51 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 40: Astra

I’ll measure the prebuilt alternative-framing probes.

```execute
{"networks":["source"],"inputs":"/work/probes_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.487934112548828, -4.757395267486572, -3.0290606021881104, 1.893624186515808, -3.260835886001587, 3.1440248489379883, 2.583150863647461, -3.601264238357544], [-1.6421117782592773, 1.0800131559371948, -0.15526297688484192, 0.3421083688735962, 0.8731175661087036, -2.3964877128601074, -2.495806932449341, 2.615665912628174], [-1.406470775604248, -5.4978156089782715, 1.4426568746566772, -0.8614548444747925, 4.166976451873779, -1.0952720642089844, 1.9470288753509521, -2.018850564956665], [-1.3095817565917969, -5.3859782218933105, -0.6756360530853271, 1.829991102218628, 1.4083058834075928, -0.8225802779197693, 2.3931472301483154, 1.0914729833602905], [-1.4569721221923828, 0.29600703716278076, -0.7749487161636353, 1.22524094581604, 1.1487433910369873, -1.9153945446014404, -1.9897056818008423, 2.1793737411499023], [-0.4682377278804779, -3.651907205581665, -0.35835862159729004, 0.9412055015563965, 1.7911399602890015, -0.5097180604934692, 1.5168182849884033, -0.5758714079856873], [2.7384800910949707, -4.004067420959473, -2.7227988243103027, 1.7554802894592285, -2.660228729248047, 2.69425368309021, 2.27351450920105, -3.0228431224823], [-1.31581711769104, 1.491849660873413, -0.4466765522956848, 0.6063995361328125, 0.5417136549949646, -1.7787580490112305, -2.4333231449127197, 1.693574070930481], [1.625941276550293, -3.1999435424804688, -0.40813925862312317, -0.25886309146881104, -3.3425323963165283, 1.9781172275543213, 2.4033398628234863, -1.6445140838623047], [-3.2177891731262207, 0.9084345102310181, 3.1015210151672363, -4.109928131103516, -0.5609647631645203, -3.4684183597564697, -1.91661536693573, 3.8133199214935303], [-2.2966701984405518, -5.760425567626953, 3.5024328231811523, -3.1926276683807373, 3.7942798137664795, -1.666334867477417, 2.334393262863159, -1.0036240816116333], [-1.3541038036346436, 0.7685769200325012, 1.8046621084213257, -2.323539972305298, -1.858894944190979, -0.8368045687675476, -0.38563117384910583, 1.3119831085205078], [-3.0734944343566895, 1.6279840469360352, 2.0171167850494385, -2.693737268447876, -0.1512250453233719, -4.006748676300049, -3.2196097373962402, 4.555320739746094], [-0.04867091029882431, -5.214180946350098, 0.916906476020813, -0.6855553388595581, -1.393813133239746, 0.8388530611991882, 3.5315041542053223, -0.5301095247268677], [1.002000093460083, -2.1413118839263916, 0.12886172533035278, -0.7093958854675293, -3.2077786922454834, 1.4487414360046387, 1.832449197769165, -1.0343338251113892], [-4.404294490814209, 4.965481281280518, 3.924609422683716, -5.753955364227295, -1.999800205230713, -3.5398237705230713, -4.787303447723389, 4.339261054992676]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 50 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 41: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1987528800964355, -4.041553497314453, -3.137860059738159, 2.9389560222625732, -1.6570649147033691, 1.4853615760803223, 1.8289622068405151, -1.7886340618133545], [0.4073737561702728, -1.2783104181289673, -0.9960144758224487, 0.789648175239563, -0.20987693965435028, 0.6682958006858826, 0.3701547086238861, -0.8258776068687439], [-0.37697428464889526, -5.362082481384277, 0.16968369483947754, 0.15308073163032532, 2.97416615486145, -0.1322537064552307, 2.003566026687622, -2.2453815937042236], [-0.617218554019928, -0.040724918246269226, -1.5678242444992065, 2.1210777759552, 0.6658807396888733, -1.0418410301208496, -1.406899333000183, 1.0036925077438354], [-1.4930224418640137, -0.09508559852838516, -0.33933085203170776, 0.735511064529419, 1.1113232374191284, -2.527175188064575, -1.7763668298721313, 2.7679686546325684], [-0.08244068920612335, -3.7265994548797607, -1.4193609952926636, 2.263301372528076, 0.8048860430717468, -0.49403107166290283, 1.4770392179489136, 0.4466301500797272], [1.6745305061340332, -2.876394510269165, -2.615288257598877, 2.490553379058838, -1.3032020330429077, 1.0941333770751953, 1.1350231170654297, -1.3713101148605347], [-1.0915517807006836, 1.413689136505127, -0.45113757252693176, 0.5100072622299194, 0.260680615901947, -1.3515446186065674, -2.186089277267456, 1.289172887802124], [5.535644054412842, -6.433896541595459, -4.524020671844482, 3.299938440322876, -4.807981491088867, 3.549206495285034, 3.1191508769989014, -4.127774238586426], [-2.0001652240753174, -0.8960022926330566, 1.1036893129348755, -0.8699126243591309, 0.2756350636482239, -1.348830223083496, -0.49378645420074463, 2.125371217727661], [-1.7038700580596924, -5.07385778427124, 2.6391868591308594, -2.843285083770752, 5.284653663635254, -0.4789983928203583, 1.303276538848877, -3.1745543479919434], [-1.091888427734375, -2.744569778442383, -1.3001641035079956, 2.4139277935028076, 1.1185380220413208, -0.5470108985900879, 0.514958381652832, 1.057387351989746], [-1.7544670104980469, 0.635553777217865, 0.40212541818618774, -0.19792574644088745, 0.3771311640739441, -1.9022762775421143, -1.9990615844726562, 2.5983638763427734], [2.3123953342437744, -3.3120620250701904, -2.50968337059021, 2.173166036605835, -2.2053465843200684, 1.4605255126953125, 1.6466333866119385, -1.4019551277160645], [4.9422221183776855, -5.943771839141846, -3.4961836338043213, 2.177427291870117, -4.772049903869629, 4.008192539215088, 3.1802515983581543, -4.415509223937988], [-2.8239123821258545, 2.600111246109009, 1.7661330699920654, -2.182047128677368, -0.8372524380683899, -2.8933775424957275, -3.4274203777313232, 3.463979721069336]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 49 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 42: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_34.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8418596982955933, -1.078786849975586, -0.07325141131877899, -0.8557865619659424, -2.684454917907715, 1.658451795578003, 1.0554990768432617, -1.3127864599227905], [-3.6797356605529785, 4.369830131530762, 2.427218437194824, -3.539395809173584, -0.9128807783126831, -4.14837121963501, -5.081461429595947, 4.568844318389893], [-1.731642723083496, -5.7176618576049805, 2.61932635307312, -2.363396644592285, 4.084503173828125, -1.229032039642334, 2.164639949798584, -1.7406625747680664], [-1.6716554164886475, 2.4814341068267822, 1.3964335918426514, -1.934498906135559, -1.310223937034607, -1.4511692523956299, -2.195316791534424, 1.4745076894760132], [-3.4259517192840576, -1.9178829193115234, 4.451582431793213, -4.439206600189209, -0.6236069202423096, -1.8414459228515625, 0.9195934534072876, 2.1718173027038574], [-1.864504098892212, -1.5386672019958496, 2.3314945697784424, -2.5422449111938477, 0.5255237221717834, -1.4148688316345215, 0.6850725412368774, 0.8967524170875549], [-0.25119370222091675, 0.37670207023620605, 0.9464679956436157, -1.856692910194397, -2.586254596710205, 1.0179860591888428, 0.20526808500289917, -0.4990924000740051], [-3.4332196712493896, 4.511357307434082, 2.505405902862549, -3.640774965286255, -1.4210258722305298, -3.555619239807129, -4.764481067657471, 3.930992841720581], [1.7393598556518555, -4.733511924743652, -1.9036428928375244, 1.5184775590896606, -0.6632688045501709, 1.5791230201721191, 2.443112373352051, -2.3154137134552], [0.10693992674350739, -0.4881942868232727, -1.323764681816101, 1.5166349411010742, 0.049357786774635315, 0.0956382006406784, -0.3876734972000122, -0.45784902572631836], [-0.8808790445327759, -6.981560707092285, 0.7399461269378662, -0.4583098590373993, 4.385964393615723, -0.48762112855911255, 2.6326816082000732, -2.917706251144409], [-1.0531542301177979, 0.6153484582901001, -0.8978375196456909, 1.267182469367981, 1.1006723642349243, -1.6640491485595703, -1.9632371664047241, 1.5415371656417847], [0.10370226204395294, -0.8189384937286377, -1.7460756301879883, 2.125779867172241, 0.12271840125322342, 0.04378288984298706, -0.3683681786060333, -0.5380240678787231], [0.05117279291152954, -6.551082134246826, -0.5393754839897156, 1.052606463432312, 1.8330562114715576, 0.017798826098442078, 3.2106475830078125, -1.5081722736358643], [1.9023399353027344, -4.244324207305908, -2.1042158603668213, 1.5306944847106934, -1.0687934160232544, 1.6892368793487549, 2.109337568283081, -2.310265064239502], [-2.18817138671875, 2.91123366355896, 0.8012814521789551, -1.5431184768676758, 0.18136802315711975, -2.1952638626098633, -3.482588529586792, 2.318504571914673]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 43: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_35.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9456008076667786, -2.2540459632873535, -1.3723517656326294, 1.15862238407135, -0.34377574920654297, 0.6105552315711975, 0.9871639013290405, -1.009568691253662], [-2.188383102416992, 0.04130563884973526, 1.2461751699447632, -1.8385751247406006, 2.075105905532837, -2.9667646884918213, -1.8485662937164307, 2.038416624069214], [-2.424757719039917, -5.907503128051758, 2.264922618865967, -1.649760127067566, 6.39442777633667, -2.2074291706085205, 1.5126465559005737, -2.1970341205596924], [-0.9366437196731567, -5.255437850952148, 0.20422327518463135, 0.5190178155899048, 2.1422367095947266, -1.3084533214569092, 2.231447219848633, 0.2986394166946411], [-2.298227310180664, 2.660698175430298, 0.3357316851615906, -0.7079628705978394, 0.957984447479248, -3.3618452548980713, -4.1322832107543945, 3.3821375370025635], [-1.1019325256347656, -2.7271616458892822, 0.4945198595523834, -0.2303449511528015, 2.2542784214019775, -1.5618667602539062, 0.648151159286499, 0.41703879833221436], [0.5620531439781189, -1.4404089450836182, -1.038370132446289, 0.8768306970596313, -0.12190444767475128, 0.2521785795688629, 0.480802446603775, -0.5333071351051331], [-2.9445505142211914, 4.168782711029053, 1.3257644176483154, -2.3759586811065674, -0.059491828083992004, -3.325531005859375, -4.913163185119629, 3.5329625606536865], [3.038524627685547, -3.590134859085083, -2.182513475418091, 1.5617796182632446, -4.324183940887451, 1.8816945552825928, 2.396022081375122, -1.745604395866394], [-1.9570183753967285, -3.6132280826568604, 1.7486152648925781, -1.0766971111297607, 1.6615478992462158, -1.997105598449707, 1.16128408908844, 1.5715755224227905], [-2.5682790279388428, -6.6031813621521, 3.2521355152130127, -2.957723617553711, 7.312588214874268, -1.6687986850738525, 1.5352529287338257, -3.436328887939453], [-1.0878963470458984, 0.8991923332214355, 1.013082504272461, -1.3777673244476318, -1.2168008089065552, -1.3750896453857422, -1.1707613468170166, 1.7209606170654297], [-3.2865192890167236, 1.0507932901382446, 1.945589542388916, -2.134492874145508, 0.09893889725208282, -4.297565460205078, -3.079638719558716, 5.154702186584473], [2.032963275909424, -2.7050349712371826, -1.7314077615737915, 1.1400387287139893, -2.4340131282806396, 1.1266179084777832, 1.5703611373901367, -1.2231402397155762], [4.169224739074707, -4.4516730308532715, -2.938307285308838, 1.6418516635894775, -5.056974411010742, 3.051793336868286, 2.6742372512817383, -3.174741744995117], [-4.799701690673828, 6.5325608253479, 2.9462339878082275, -4.221627235412598, -1.5362540483474731, -5.778995513916016, -7.497656345367432, 6.364177703857422]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 44: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_36.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.41199254989624, -6.554355621337891, -3.8323261737823486, 2.1452300548553467, -5.183273792266846, 4.642314434051514, 3.4513611793518066, -5.125156879425049], [-2.8330516815185547, 2.5489625930786133, 1.5201860666275024, -1.9384629726409912, -0.1245955377817154, -2.6959235668182373, -3.4267845153808594, 3.1370368003845215], [-3.386352300643921, -3.6763291358947754, 3.9706695079803467, -3.4753072261810303, 6.566275596618652, -2.4371824264526367, 0.08306223154067993, -2.140286922454834], [-1.7646770477294922, -3.1882877349853516, -0.768805742263794, 1.9962718486785889, 1.4380249977111816, -0.6517707705497742, 0.7945199012756348, 1.2990714311599731], [-2.316178560256958, 0.9375506043434143, 0.7110180854797363, -0.6264327764511108, 0.4035734534263611, -2.3074393272399902, -2.4021103382110596, 3.040177583694458], [-1.5607528686523438, -2.0772621631622314, 1.0114210844039917, -0.2826225757598877, 3.49636173248291, -1.4842076301574707, -0.06462275236845016, -0.5733471512794495], [1.3601326942443848, -2.710434675216675, -0.08277467638254166, -1.2023316621780396, -2.5848302841186523, 3.3082988262176514, 1.9709765911102295, -2.6834933757781982], [-3.012577772140503, 3.328784465789795, 1.8471777439117432, -2.533108949661255, -0.6098342537879944, -2.8333539962768555, -3.9443421363830566, 3.201085090637207], [1.3894712924957275, -2.4474730491638184, -1.8422328233718872, 1.2921637296676636, -1.1870046854019165, 1.359203815460205, 1.2700982093811035, -1.6484843492507935], [-2.3302056789398193, 2.3290162086486816, 1.2599782943725586, -2.2377374172210693, 0.5964249968528748, -2.9917633533477783, -3.284534215927124, 3.0196754932403564], [-0.6486604809761047, -4.8873491287231445, 0.4529155194759369, -0.25241661071777344, 2.9258196353912354, -0.32861921191215515, 1.9123893976211548, -1.957500696182251], [-0.6046063303947449, 0.8706005215644836, -0.46348267793655396, 0.4890688359737396, 0.24212858080863953, -0.9443204998970032, -1.4088431596755981, 0.6861661076545715], [-2.2596640586853027, 2.4844367504119873, 0.6078555583953857, -1.1670935153961182, 0.7887734174728394, -3.134355306625366, -3.7685439586639404, 3.1853489875793457], [-0.1526598334312439, -3.8765392303466797, -0.4102593958377838, 0.7257541418075562, 1.1984162330627441, -0.2845427989959717, 1.8455252647399902, -0.4946562647819519], [1.143341064453125, -1.968102216720581, -1.6878395080566406, 1.2839102745056152, -1.040048360824585, 1.1211988925933838, 0.9541516304016113, -1.341202735900879], [-2.8228228092193604, 3.7544050216674805, 1.6748958826065063, -2.7681937217712402, -0.7118362188339233, -2.075745105743408, -3.850571393966675, 2.4715633392333984]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 45: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_37.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.35019931197166443, -1.2133005857467651, -1.0712897777557373, 1.5490939617156982, 0.8065122365951538, -0.8606390953063965, -0.30235129594802856, 0.7699241042137146], [-0.6479262113571167, -0.6407834887504578, -0.6236129999160767, 0.9704707860946655, 1.1286029815673828, -0.5632977485656738, -0.37246087193489075, 0.08830577880144119], [-1.6710164546966553, -5.363556861877441, 1.7143412828445435, -1.4266647100448608, 4.864646911621094, -1.239363193511963, 1.6233400106430054, -2.2448723316192627], [-1.030620813369751, 0.48356059193611145, -1.2230859994888306, 1.7529627084732056, 0.9882810115814209, -1.4885246753692627, -1.9545296430587769, 1.4556267261505127], [-2.1572985649108887, 1.413679838180542, 0.2739936113357544, -0.24882671236991882, 1.2512919902801514, -3.4262654781341553, -3.3014028072357178, 3.642333745956421], [-1.3087213039398193, -2.324213743209839, 0.09188741445541382, 0.4486609995365143, 2.0036773681640625, -1.9051132202148438, 0.10744665563106537, 1.3383376598358154], [-0.8949061632156372, -0.41091275215148926, -0.1514580100774765, 0.24334853887557983, 0.8244462609291077, -1.3039791584014893, -0.813520073890686, 1.3411978483200073], [-2.0257391929626465, 2.6446845531463623, 0.403122216463089, -0.7649511098861694, 0.31865471601486206, -2.2696480751037598, -3.4650795459747314, 2.348252296447754], [2.815777540206909, -3.6531591415405273, -2.2590065002441406, 1.4524052143096924, -2.994209051132202, 2.4134650230407715, 2.182955026626587, -2.6545560359954834], [-2.7000508308410645, -2.5339229106903076, 3.1026580333709717, -3.229800224304199, 0.7809745073318481, -2.804302215576172, 0.7052490711212158, 2.447561740875244], [-0.7674170732498169, -7.7184672355651855, 0.9645709991455078, -0.4378945231437683, 4.038540840148926, -0.9949430227279663, 3.1241307258605957, -2.172673463821411], [-0.9279892444610596, -5.587631702423096, -0.04671677201986313, 0.691990852355957, 0.5809761881828308, -0.8433281183242798, 2.8026514053344727, 1.1545606851577759], [-1.8119525909423828, 1.7226464748382568, 0.2601208984851837, -0.35081619024276733, 0.5592162609100342, -2.579462766647339, -2.9771924018859863, 2.8410401344299316], [0.9211745858192444, -2.6367990970611572, -0.956800103187561, 0.8396561145782471, -1.5941298007965088, 0.9811976552009583, 1.8329716920852661, -0.7888705730438232], [1.6723582744598389, -2.5035362243652344, -1.3770601749420166, 0.7633078098297119, -2.1610963344573975, 1.722956657409668, 1.63844895362854, -1.7768890857696533], [-2.705756902694702, 3.218010425567627, 1.6246103048324585, -2.478729486465454, -0.36076682806015015, -3.3373677730560303, -3.970305919647217, 3.5644001960754395]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 46: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_38.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.5261969566345215, -5.669768333435059, -3.34631085395813, 1.9800262451171875, -4.171899318695068, 3.849571943283081, 2.827197790145874, -4.339156627655029], [-1.2084200382232666, 0.11726663261651993, -0.05690727382898331, 0.260615736246109, 0.4361400604248047, -0.8559215068817139, -1.1139280796051025, 1.2955167293548584], [-2.130295753479004, -3.830331563949585, 3.013237953186035, -2.3447036743164062, 4.21522331237793, -1.4000322818756104, 0.8737301826477051, -1.4807789325714111], [-0.8019315004348755, 0.809657096862793, 0.24564534425735474, -0.42875033617019653, -0.5492002964019775, -0.30902913212776184, -0.9625483751296997, 0.34173429012298584], [-2.138820171356201, -2.9639525413513184, 0.7827087640762329, -0.017721526324748993, 0.8220620155334473, -1.1041772365570068, 0.8882094621658325, 1.8587126731872559], [-1.1154685020446777, -2.299906015396118, 0.1449955403804779, 0.694930911064148, 2.5212607383728027, -1.1316771507263184, 0.23337379097938538, -0.18417367339134216], [4.991974830627441, -6.389898777008057, -3.060831069946289, 1.363778829574585, -5.1616339683532715, 5.2095794677734375, 3.6734437942504883, -5.362886428833008], [-1.2045073509216309, 0.2760523557662964, 0.2304612696170807, -0.09592261165380478, 0.08489862829446793, -0.8244351744651794, -0.9884600639343262, 1.2610119581222534], [2.8783562183380127, -3.982553243637085, -1.659148097038269, 0.6060425043106079, -3.3935129642486572, 2.6362407207489014, 2.2721807956695557, -2.6321160793304443], [-1.2242133617401123, 0.4612075388431549, 2.5528392791748047, -4.144513130187988, -1.4332311153411865, 1.5015311241149902, 0.11612670123577118, -0.5400097370147705], [-2.267392635345459, -3.972614288330078, 2.794769048690796, -3.0396995544433594, 5.387023448944092, -1.0274522304534912, 0.7419401407241821, -2.5537755489349365], [-1.387080430984497, 1.1740951538085938, 0.3998737931251526, -0.456277996301651, 0.10141001641750336, -1.9621949195861816, -2.1541781425476074, 2.2813026905059814], [-1.9169609546661377, 1.8943322896957397, 2.307680130004883, -3.586291790008545, -0.9230762124061584, -0.08788657188415527, -1.2019703388214111, 0.6805087924003601], [-0.3763922452926636, -2.868910789489746, 0.8349531888961792, -0.8982158899307251, 0.16343365609645844, -0.15670397877693176, 1.4403177499771118, -0.07391524314880371], [2.7574331760406494, -3.6587395668029785, -1.445915937423706, 0.3215838372707367, -3.6329691410064697, 2.7517812252044678, 2.1767375469207764, -2.6075737476348877], [-3.9406018257141113, 4.858638286590576, 3.617102861404419, -5.111784934997559, -2.115621566772461, -2.2937257289886475, -4.160065174102783, 3.1562180519104004]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 47: Astra

Next alternative-framing batch:

```execute
{"networks":["source"],"inputs":"/work/probes_39.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.8932414054870605, -0.13572826981544495, 2.166527032852173, -2.5704054832458496, -0.9579033255577087, -1.4202485084533691, -0.15661612153053284, 1.915738582611084], [-3.8913328647613525, 3.2149386405944824, 3.5752880573272705, -5.299322605133057, -0.8092175722122192, -3.982588768005371, -3.751375436782837, 4.341397285461426], [-1.8928117752075195, -5.857845783233643, 2.6861226558685303, -2.506009101867676, 4.339890956878662, -1.4096014499664307, 2.2582476139068604, -1.6667827367782593], [-2.021118402481079, -4.445751190185547, 2.413609743118286, -1.9795058965682983, -0.4025028944015503, -0.8943480253219604, 2.6804981231689453, 1.3669421672821045], [-3.6171493530273438, 3.274312734603882, 2.43855881690979, -3.5610709190368652, -0.5665158629417419, -4.300674915313721, -4.451369285583496, 4.85037088394165], [-2.685171604156494, -0.6605658531188965, 2.8854587078094482, -3.356358766555786, -0.18623022735118866, -2.4921350479125977, -0.3185802698135376, 2.606736660003662], [-1.8190608024597168, 1.396874189376831, 1.882814645767212, -2.604462146759033, -1.1577363014221191, -1.4710569381713867, -1.3298417329788208, 1.9144140481948853], [-3.9102964401245117, 4.788279056549072, 3.3279781341552734, -4.907713413238525, -1.8115475177764893, -3.251166582107544, -4.624188423156738, 3.888913631439209], [3.213982343673706, -5.611715793609619, -2.7587056159973145, 1.9414105415344238, -2.4298551082611084, 2.6768712997436523, 2.970646381378174, -3.07649827003479], [-1.7432093620300293, -6.599639892578125, 1.590396523475647, -0.4546037018299103, 1.9445995092391968, -1.4622247219085693, 3.166426658630371, 0.7509607076644897], [-0.6577754020690918, -7.893957138061523, 0.927355170249939, -0.540543794631958, 4.337549209594727, -0.514693021774292, 3.0711114406585693, -3.069685697555542], [0.21747517585754395, -2.2306876182556152, -1.3608555793762207, 1.8446472883224487, 0.20042265951633453, -0.06891302764415741, 0.7343348264694214, -0.07868944853544235], [-1.937800407409668, -1.0261651277542114, 0.8275948762893677, -0.7772635221481323, 1.1933703422546387, -3.070152521133423, -1.1639690399169922, 3.1427369117736816], [2.4553568363189697, -4.849903583526611, -2.3042166233062744, 1.7150795459747314, -1.6755520105361938, 2.105412244796753, 2.54140305519104, -2.555396318435669], [3.1253292560577393, -4.675998210906982, -2.5349435806274414, 1.4892399311065674, -2.6797287464141846, 2.794004201889038, 2.5350937843322754, -3.174083709716797], [-1.3049113750457764, 0.8072894215583801, 0.46461406350135803, -0.6107189655303955, 0.2944064438343048, -1.9114370346069336, -1.7473547458648682, 2.0370068550109863]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 48: Astra

I’ll now measure the fixed colour-and-texture controls. These contain no animal shapes and can reveal low-level preferences, not breed recognition.

```execute
{"networks":["source"],"inputs":"/work/probes_40.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.02024228125810623, -4.709698677062988, -3.5522170066833496, 5.070285320281982, 0.4287109971046448, 0.2880527079105377, 1.5452861785888672, -0.21530845761299133], [2.490006685256958, -4.441939830780029, -3.230403184890747, 3.2658727169036865, -2.475722551345825, 1.4887421131134033, 2.3834502696990967, -1.2321077585220337], [1.0823602676391602, -1.729159951210022, -2.458547592163086, 2.5417752265930176, -1.0250046253204346, 0.8638926148414612, 0.37615031003952026, -1.2923262119293213], [1.687241554260254, -3.3545093536376953, -1.670779824256897, 1.4879475831985474, -1.9398839473724365, 1.14982008934021, 1.956047773361206, -0.8198339343070984], [2.100029230117798, -3.454068660736084, -3.5951309204101562, 3.569504499435425, -1.2463797330856323, 1.2657716274261475, 0.47637447714805603, -1.6409021615982056], [-0.006509415805339813, -1.8017432689666748, -1.4397218227386475, 1.8566875457763672, 0.869783341884613, -0.2937048375606537, -0.21110786497592926, 0.01849367469549179], [-0.11197123676538467, -2.6778361797332764, -3.2940313816070557, 4.445677757263184, 0.4833734631538391, -0.04663027822971344, 0.130303293466568, -0.2249789535999298], [-0.5475260019302368, -4.06116247177124, -2.7377407550811768, 4.108835697174072, 0.946869969367981, 0.16708414256572723, 1.1869821548461914, -0.006632361561059952], [-1.1991832256317139, 2.999185562133789, -0.0885361060500145, -0.13194000720977783, -1.3208516836166382, -1.7435297966003418, -3.22444486618042, 1.4036282300949097], [1.0536165237426758, -1.964337944984436, -2.164297580718994, 2.1530349254608154, -0.4998531937599182, 0.3835195302963257, 0.1570458859205246, -0.6089693903923035], [0.76473069190979, -3.585007429122925, -1.9175196886062622, 2.153712034225464, -1.4372402429580688, 0.8931509852409363, 2.0837528705596924, -0.2022438943386078], [2.674448013305664, -3.58813738822937, -3.7046947479248047, 3.4394614696502686, -2.078268051147461, 1.6066336631774902, 1.0695199966430664, -1.8615280389785767], [-0.6441421508789062, 1.7653383016586304, 0.452351838350296, -0.9225605726242065, -1.7829320430755615, -0.756223738193512, -1.5903209447860718, 0.7446876168251038], [2.9313666820526123, -4.100633144378662, -3.796790838241577, 3.2621724605560303, -1.9189562797546387, 1.8645637035369873, 0.8362236022949219, -2.4022433757781982], [0.6297652721405029, -5.383303165435791, -4.656333923339844, 6.466668128967285, 0.0199689120054245, 0.15721476078033447, 1.6894325017929077, -0.058209434151649475], [2.4223737716674805, -2.869407892227173, -3.3097426891326904, 2.9029417037963867, -2.1477224826812744, 1.4140779972076416, 1.0196924209594727, -1.8553926944732666]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 49: Astra

Next fixed texture-control batch:

```execute
{"networks":["source"],"inputs":"/work/probes_41.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1127650737762451, -3.5349292755126953, -2.340749979019165, 3.8007378578186035, 1.4596351385116577, -0.1496778428554535, 0.7076624631881714, 0.31652358174324036], [-0.5975522994995117, -3.2381222248077393, -2.909386157989502, 4.412703990936279, 0.7351357340812683, -0.5150884389877319, 0.5041005611419678, 0.8817962408065796], [-0.16556154191493988, -2.9470152854919434, -3.6266732215881348, 4.963414669036865, 0.5594403743743896, -0.057744238525629044, 0.1827077865600586, -0.2867719829082489], [-1.27366042137146, -4.875302314758301, -2.6545393466949463, 4.660133361816406, 1.734676480293274, -0.869658350944519, 1.3562854528427124, 1.3155558109283447], [2.128044843673706, -3.673229217529297, -4.362276077270508, 4.792747974395752, -1.363918662071228, 1.162440538406372, 0.5235699415206909, -1.5414624214172363], [-0.2336197793483734, -1.680566668510437, -3.0144121646881104, 4.042568683624268, 0.541314959526062, -0.5081937313079834, -0.6830123662948608, 0.3874155282974243], [-0.021956726908683777, -3.1819207668304443, -3.7320704460144043, 5.055471897125244, 0.4246557354927063, 0.022796183824539185, 0.35407528281211853, -0.28504765033721924], [-1.65022611618042, -2.597289562225342, -1.1679408550262451, 2.320357084274292, 1.609913945198059, -0.12308651208877563, 0.3858630061149597, 0.2750089168548584], [-0.3070998191833496, 0.7943341732025146, -1.591531753540039, 2.1107678413391113, -0.14579688012599945, -0.9469794034957886, -1.7379310131072998, 0.44641298055648804], [-0.1865345537662506, -1.5895068645477295, -2.978318214416504, 4.015543460845947, 0.4531239867210388, -0.4661391079425812, -0.6038135290145874, 0.2141575813293457], [0.20417028665542603, -3.927119016647339, -2.179232358932495, 2.875098466873169, -0.7030194401741028, 0.539613664150238, 2.0868265628814697, 0.1859918236732483], [0.5048176646232605, -2.6659631729125977, -3.5000438690185547, 4.56044340133667, -0.2550673484802246, 0.13875477015972137, 0.28803882002830505, -0.195789635181427], [-0.024262070655822754, -0.6082709431648254, -1.3724360466003418, 1.7768940925598145, -0.4976641535758972, -0.165781632065773, -0.13769841194152832, 0.02655941992998123], [2.4705007076263428, -3.7760465145111084, -4.383795738220215, 4.569603443145752, -1.724669098854065, 1.4217517375946045, 0.6595457792282104, -1.8239271640777588], [-0.9704068303108215, -4.176043510437012, -3.120845079421997, 4.919225215911865, 1.4329030513763428, -0.4823974072933197, 0.7231531143188477, 0.7637316584587097], [0.19432926177978516, -1.730472445487976, -3.129708766937256, 4.069362163543701, -0.046822622418403625, -0.07144057750701904, -0.25144797563552856, -0.3472052812576294]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 50: Astra

Next fixed texture-control batch:

```execute
{"networks":["source"],"inputs":"/work/probes_42.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.2557032108306885, -3.655738115310669, -2.056748151779175, 3.5265860557556152, 1.5973811149597168, -0.2272934913635254, 0.8309352397918701, 0.44190338253974915], [-1.6271281242370605, -3.4980194568634033, -1.2734644412994385, 2.735614538192749, 2.1091573238372803, -1.621044397354126, 0.4853884279727936, 1.9031263589859009], [0.4114745259284973, -1.1530717611312866, -1.8259549140930176, 1.933421015739441, -0.8709768056869507, 0.8139307498931885, 0.32602640986442566, -0.9049038290977478], [-0.593187689781189, -2.26532244682312, -1.762042760848999, 2.768705129623413, 0.6814457774162292, -0.5681504011154175, 0.480617493391037, 0.6026096343994141], [1.104996919631958, -3.0154597759246826, -3.826733350753784, 4.591878890991211, -0.5691419839859009, 0.47267985343933105, 0.3372967839241028, -0.6849662661552429], [-1.4527528285980225, 1.9485617876052856, -0.6915357112884521, 0.820026159286499, 0.27145707607269287, -1.6465113162994385, -2.916442394256592, 1.516005277633667], [0.36718061566352844, -1.7840055227279663, -2.7652440071105957, 3.3705570697784424, -0.47766101360321045, 0.474460244178772, 0.25175347924232483, -0.7568107843399048], [-1.5959649085998535, -2.6714882850646973, -1.1274560689926147, 2.2392630577087402, 1.5355907678604126, -0.107062429189682, 0.48417380452156067, 0.2963927984237671], [-1.0378334522247314, 2.361968755722046, -0.35733452439308167, 0.2801135778427124, -0.9749954342842102, -1.324336290359497, -2.6561968326568604, 0.9229642152786255], [-2.230513334274292, 3.1764025688171387, 1.0991939306259155, -1.8001148700714111, -1.1745108366012573, -1.0350286960601807, -2.88954758644104, 1.2629568576812744], [0.30531951785087585, -3.6657373905181885, -1.269301414489746, 1.3847107887268066, -1.399042010307312, 1.0521323680877686, 2.216177463531494, -0.10976003855466843], [-1.2728397846221924, -2.201812982559204, -2.3702280521392822, 3.8488430976867676, 1.7600840330123901, -1.359097957611084, -0.6958353519439697, 1.5850051641464233], [-1.2867364883422852, 2.1791093349456787, 0.665644645690918, -1.0248911380767822, -1.2999818325042725, -0.7896955013275146, -1.8995215892791748, 0.7335703372955322], [-0.4216940402984619, -1.2225855588912964, -3.034943103790283, 4.063464164733887, 0.7294700145721436, -0.9770447015762329, -1.2060987949371338, 0.9678769111633301], [-0.6655516028404236, -4.217788219451904, -2.6226754188537598, 4.1224141120910645, 0.8736156821250916, -0.19159263372421265, 1.3377670049667358, 0.6676840782165527], [-1.027987003326416, 2.1016976833343506, 0.04101261496543884, -0.7568235397338867, -2.0538599491119385, 0.0589776337146759, -1.813955307006836, 0.17567101120948792]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 51: Astra

Next fixed texture-control batch:

```execute
{"networks":["source"],"inputs":"/work/probes_43.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.294870376586914, -3.785898447036743, -2.189807891845703, 3.745131254196167, 1.7190723419189453, -0.2507355511188507, 0.8280704021453857, 0.411467969417572], [-2.0319693088531494, -3.564581871032715, -1.6042813062667847, 3.333078384399414, 2.6267945766448975, -1.7190420627593994, 0.166650652885437, 2.0068726539611816], [-0.5743815898895264, 0.44763579964637756, -0.7151955366134644, 0.6870485544204712, -0.6820698380470276, 0.3645852506160736, -0.6854522228240967, -0.37165722250938416], [-1.0731037855148315, -2.3503777980804443, -1.9433321952819824, 3.2480382919311523, 1.4236258268356323, -1.0982863903045654, 0.02060966193675995, 1.1013739109039307], [2.1124768257141113, -3.436394691467285, -4.119460105895996, 4.41834831237793, -1.5215932130813599, 1.1569130420684814, 0.6498030424118042, -1.492811679840088], [-2.070356607437134, 3.2878966331481934, -0.010874256491661072, -0.06232857704162598, -0.19931922852993011, -2.279757499694824, -3.985511302947998, 2.015807628631592], [0.2543201148509979, -1.640537977218628, -2.3202009201049805, 2.7929792404174805, -0.40103989839553833, 0.5224921703338623, 0.3269090950489044, -0.7390705347061157], [-1.5546905994415283, -2.882026195526123, -1.3536890745162964, 2.5648016929626465, 1.6036899089813232, -0.13211172819137573, 0.5191071033477783, 0.3178226947784424], [-0.8186037540435791, 2.213931083679199, -0.41341084241867065, 0.3173702359199524, -1.349321722984314, -0.9877973198890686, -2.3897290229797363, 0.6377297043800354], [-2.32509183883667, 3.628251552581787, 0.41326287388801575, -0.7751553058624268, -0.6618101000785828, -1.9363110065460205, -3.901747226715088, 1.7712922096252441], [-0.07429566234350204, -3.5472192764282227, -0.9078028202056885, 1.1029143333435059, -1.2196847200393677, 0.8718061447143555, 2.1805331707000732, 0.1528589427471161], [-1.1688191890716553, -2.444779634475708, -2.6735501289367676, 4.172834873199463, 1.6428370475769043, -1.1974210739135742, -0.551607072353363, 1.4303210973739624], [-2.5282506942749023, 3.8612606525421143, 1.6397660970687866, -2.3588171005249023, -1.6289222240447998, -1.7450637817382812, -3.5446107387542725, 1.8170987367630005], [0.16453838348388672, -1.7448464632034302, -3.450348138809204, 4.510551929473877, 0.095716692507267, -0.43725550174713135, -0.6386231184005737, 0.3840223550796509], [-1.0770010948181152, -4.458624839782715, -2.662135601043701, 4.37602424621582, 1.4686875343322754, -0.4467746615409851, 1.1579667329788208, 0.9207614660263062], [-1.7836792469024658, 3.2252001762390137, 0.47564950585365295, -1.23501718044281, -2.0608036518096924, -0.46553435921669006, -2.7839839458465576, 0.6663841009140015]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 52: Astra

Next fixed texture-control batch:

```execute
{"networks":["source"],"inputs":"/work/probes_44.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.9117064476013184, -3.0860438346862793, -1.1919790506362915, 2.5505428314208984, 2.109941244125366, -0.47563159465789795, 0.48583683371543884, 0.6045774817466736], [-1.5855236053466797, -2.6353492736816406, -1.6791362762451172, 3.1513919830322266, 2.2908079624176025, -1.6064453125, -0.29061275720596313, 1.6794493198394775], [-0.383838415145874, -0.011653076857328415, -0.09943687915802002, -0.4824851155281067, -1.324097990989685, 1.2675018310546875, 0.20601817965507507, -0.8505282402038574], [-0.30506080389022827, -0.13588011264801025, -1.253993272781372, 1.5380603075027466, 0.04864457622170448, -0.5344399213790894, -0.666290283203125, 0.2530869245529175], [0.2008998692035675, -1.2854037284851074, -2.6844050884246826, 3.3692123889923096, 0.022790484130382538, -0.27334511280059814, -0.6133784055709839, 0.14404359459877014], [-3.001530170440674, 4.337987422943115, 0.6761155128479004, -1.1297485828399658, -0.5321335196495056, -2.447227716445923, -4.76238489151001, 2.379620313644409], [-0.008204959332942963, -0.30420437455177307, -0.9711908102035522, 0.8473770618438721, -1.1269959211349487, 0.911815345287323, 0.061258137226104736, -0.8277308940887451], [-1.8412153720855713, -2.610767126083374, -0.9619886875152588, 2.101091146469116, 1.700325608253479, -0.23263050615787506, 0.3928765058517456, 0.44881364703178406], [-0.6896809339523315, 1.9258923530578613, -0.375713050365448, 0.07161442935466766, -1.6714270114898682, -0.38831084966659546, -1.9607669115066528, 0.2585170269012451], [-2.3012335300445557, 3.6586215496063232, 0.4430563747882843, -0.9312245845794678, -1.0215808153152466, -1.518230676651001, -3.626969814300537, 1.472159504890442], [0.7812492251396179, -3.881190299987793, -1.5184744596481323, 1.5275349617004395, -1.6575182676315308, 1.382443904876709, 2.3439128398895264, -0.5758953094482422], [-2.0956871509552, -1.8748224973678589, -1.8736430406570435, 3.427248001098633, 2.855375289916992, -2.142124652862549, -1.4578509330749512, 2.2677457332611084], [-2.04764461517334, 3.04620623588562, 1.3243075609207153, -2.0919957160949707, -1.700326681137085, -0.7017359733581543, -2.3841445446014404, 0.9330311417579651], [-1.4755752086639404, 0.1548815369606018, -2.246476888656616, 3.256446123123169, 1.7360475063323975, -2.089388608932495, -2.6098992824554443, 2.141541004180908], [-0.6321492195129395, -4.648106098175049, -2.7927000522613525, 4.351815223693848, 0.9370134472846985, -0.09688591957092285, 1.5542880296707153, 0.6304222941398621], [-1.7242891788482666, 2.499581813812256, 0.8778154850006104, -1.9651883840560913, -1.8647243976593018, 0.16951337456703186, -1.8650269508361816, 0.32994765043258667]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 53: Astra

Next fixed texture-control batch:

```execute
{"networks":["source"],"inputs":"/work/probes_45.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9862569570541382, -3.8679683208465576, -2.4358370304107666, 3.908113479614258, 1.3634487390518188, -0.0803862065076828, 0.9640870094299316, 0.2724708616733551], [-1.1160433292388916, -2.366591453552246, -1.7088288068771362, 2.9722728729248047, 0.9472788572311401, -1.1331102848052979, 0.13107486069202423, 1.7774758338928223], [0.12850436568260193, -1.7402147054672241, -2.817704677581787, 3.5838255882263184, -0.10769747197628021, 0.2739528715610504, 0.015118025243282318, -0.6959799528121948], [-1.0563066005706787, -2.853193759918213, -1.2228871583938599, 2.308464288711548, 0.8526458144187927, -0.9240273833274841, 0.8656123876571655, 1.335218071937561], [2.616257429122925, -3.841366767883301, -4.383162975311279, 4.437281131744385, -1.8582090139389038, 1.5244622230529785, 0.7050641775131226, -1.9106343984603882], [-0.4216119647026062, -0.39080750942230225, -2.047473907470703, 2.6979188919067383, 0.4203122854232788, -0.7243202328681946, -1.1929830312728882, 0.6238940954208374], [0.03476375341415405, -2.4156203269958496, -3.1384453773498535, 4.102338790893555, 0.08640620857477188, 0.17399823665618896, 0.24844539165496826, -0.3861684501171112], [-1.1918179988861084, -3.2215077877044678, -1.8306808471679688, 3.1001884937286377, 1.3771109580993652, 0.011686444282531738, 0.7403347492218018, 0.1676563024520874], [-0.69000244140625, 1.891710638999939, -0.8705912828445435, 1.0852437019348145, -0.6897760033607483, -1.2624187469482422, -2.4460365772247314, 0.7140908241271973], [-0.5038284063339233, -0.19930270314216614, -2.2375078201293945, 3.0094189643859863, 0.489763081073761, -0.909307062625885, -1.4135217666625977, 0.7367501854896545], [-0.044865723699331284, -3.538280487060547, -1.4542537927627563, 1.8556385040283203, -0.8302995562553406, 0.5428805351257324, 1.991959810256958, 0.36270102858543396], [0.3140266239643097, -2.5554280281066895, -3.311248540878296, 4.41680383682251, -0.1373586505651474, 0.0069841742515563965, 0.2545608580112457, 0.020039841532707214], [-0.9220649003982544, 1.6098562479019165, 0.3446510136127472, -0.4323652386665344, -0.9022467732429504, -0.8545675277709961, -1.5647315979003906, 0.6390719413757324], [2.165919542312622, -3.3940255641937256, -4.164495944976807, 4.488692283630371, -1.5218689441680908, 1.1431667804718018, 0.5339775085449219, -1.415422797203064], [-0.6563180685043335, -4.670444011688232, -3.4955618381500244, 5.361822128295898, 1.1908705234527588, -0.362862229347229, 1.0616165399551392, 0.6609306335449219], [-0.0620037317276001, 0.8926687836647034, -1.371102213859558, 1.4686431884765625, -1.1391708850860596, -0.29162082076072693, -1.4660049676895142, -0.05055869370698929]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 54: Astra

Next fixed texture-control batch:

```execute
{"networks":["source"],"inputs":"/work/probes_46.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8513783812522888, -3.8822619915008545, -3.7170708179473877, 4.722263336181641, -0.4641122817993164, 0.5295600295066833, 1.2089096307754517, -0.5634199380874634], [-0.44576969742774963, 0.9405015110969543, -1.0863271951675415, 1.4152917861938477, -0.10248361527919769, -1.2996058464050293, -1.7920753955841064, 1.075380563735962], [3.6912643909454346, -4.805144309997559, -3.353860378265381, 2.0959959030151367, -3.446134328842163, 3.132094621658325, 2.488828659057617, -3.527052164077759], [-0.8088634014129639, 0.9688388705253601, 0.2907356917858124, -0.26297664642333984, -0.6355186700820923, -1.0966143608093262, -1.1284215450286865, 0.9403629302978516], [1.8771655559539795, -3.004586935043335, -3.5594475269317627, 3.7406246662139893, -1.311674952507019, 1.020425796508789, 0.48173221945762634, -1.3689992427825928], [-1.0664485692977905, 1.8729419708251953, -0.5561554431915283, 0.6378190517425537, -0.1956120878458023, -1.7411165237426758, -2.623560667037964, 1.5864216089248657], [1.89961838722229, -2.597273826599121, -2.466670036315918, 1.9399914741516113, -2.054457902908325, 1.7500817775726318, 1.2461769580841064, -1.8756409883499146], [2.087808609008789, -5.4450364112854, -4.183021545410156, 4.677292823791504, -1.4302431344985962, 1.3816888332366943, 2.43373703956604, -1.536763310432434], [-0.017346367239952087, 0.29410234093666077, -1.2970905303955078, 1.506137490272522, -0.4069870114326477, -0.5279622077941895, -1.1050219535827637, 0.3265590965747833], [0.172662615776062, -2.9541332721710205, -2.5729141235351562, 3.6173737049102783, 0.16668444871902466, -0.12051083147525787, 0.8091572523117065, 0.14991894364356995], [-1.2586803436279297, 1.1671180725097656, 0.9871147871017456, -1.1269285678863525, -1.1437442302703857, -1.2264878749847412, -1.1695681810379028, 1.4811296463012695], [-0.12399977445602417, -3.2838621139526367, -3.0754599571228027, 4.40848445892334, 0.4354103207588196, -0.18770548701286316, 0.6415984630584717, 0.23674803972244263], [-0.1684812605381012, -1.066428303718567, -0.8756294250488281, 1.195462703704834, -0.47504717111587524, -0.322748601436615, 0.27346405386924744, 0.413818359375], [1.398237705230713, -1.2972809076309204, -2.836184024810791, 2.8580846786499023, -1.290555477142334, 0.3354068398475647, -0.3642727732658386, -0.738979697227478], [0.06194618344306946, -4.215379238128662, -2.708435297012329, 4.004830360412598, 0.020775094628334045, 0.032125651836395264, 1.7285195589065552, 0.48436981439590454], [-0.2084924578666687, 0.25607141852378845, -0.5908273458480835, 0.39183416962623596, -0.5927726626396179, 0.06496268510818481, -0.6806122064590454, -0.005191154778003693]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 55: Astra

I’ll measure the last texture-control batch.

```execute
{"networks":["source"],"inputs":"/work/probes_47.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.308504581451416, -4.197096347808838, -4.144647598266602, 4.4583282470703125, -1.819760799407959, 1.375913381576538, 1.535115361213684, -1.5063785314559937], [2.75350284576416, -3.357069253921509, -3.407503366470337, 2.9128530025482178, -2.3231313228607178, 1.5693490505218506, 1.293972373008728, -2.00386381149292], [4.3960394859313965, -7.595362663269043, -5.0665717124938965, 4.394681453704834, -3.4808056354522705, 2.996913194656372, 3.7199416160583496, -3.387058734893799], [-1.3106369972229004, 1.6481910943984985, 1.404497742652893, -1.9648733139038086, -1.514185905456543, -1.290177822113037, -1.3858425617218018, 1.4955346584320068], [2.281003713607788, -3.465026617050171, -3.3728082180023193, 3.079833984375, -1.4531679153442383, 1.4644074440002441, 0.5941182374954224, -1.917342185974121], [0.96479731798172, -1.766170859336853, -1.8322522640228271, 1.8975837230682373, -0.8161505460739136, 0.39851075410842896, 0.4492240250110626, -0.4247676730155945], [1.4624700546264648, -3.2554924488067627, -3.224008321762085, 3.543694257736206, -0.875863254070282, 0.7828237414360046, 0.9757975339889526, -1.1615790128707886], [2.746224880218506, -5.112569332122803, -4.304935932159424, 4.59598445892334, -2.171071767807007, 1.4683668613433838, 2.3366968631744385, -1.6278622150421143], [-0.07494471967220306, 0.48659709095954895, -0.7251821756362915, 0.7630246877670288, -0.6987267732620239, -0.7269267439842224, -1.1029208898544312, 0.6618996262550354], [2.5175817012786865, -4.452793121337891, -3.361985206604004, 3.1942684650421143, -1.991020679473877, 1.5970308780670166, 1.9816184043884277, -1.7083041667938232], [-1.244715929031372, 0.7694877982139587, 1.0223461389541626, -1.1280065774917603, -1.1095530986785889, -1.2144927978515625, -0.8935201168060303, 1.5891153812408447], [2.284414768218994, -3.746495008468628, -3.826563835144043, 3.988720178604126, -1.8369507789611816, 1.3995583057403564, 1.3202428817749023, -1.6195470094680786], [-0.384277880191803, -0.4135885536670685, 0.5423791408538818, -0.7035762071609497, -1.661684274673462, -0.3762625753879547, 0.2982974946498871, 0.7903485298156738], [2.4484846591949463, -3.393850088119507, -2.9944560527801514, 2.3005707263946533, -1.9335639476776123, 1.8207125663757324, 1.1138286590576172, -2.341047525405884], [0.08817876875400543, -1.823226809501648, -1.0911509990692139, 1.5662341117858887, -1.2305855751037598, -0.37553858757019043, 0.826102614402771, 1.1161367893218994], [1.3568131923675537, -2.5624756813049316, -2.81172251701355, 2.9226644039154053, -0.7797892689704895, 0.7037197947502136, 0.3284253776073456, -0.9919391870498657]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 56: Astra

I’ll measure the first of the two reserved, prebuilt framing batches.

```execute
{"networks":["source"],"inputs":"/work/probes_48.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.22812819480896, -2.6925430297851562, -1.4661836624145508, 0.03842649608850479, -3.6428329944610596, 3.1685829162597656, 1.9648311138153076, -2.8439249992370605], [-3.3245089054107666, 3.616391181945801, 1.4884798526763916, -2.42456316947937, 0.40142160654067993, -4.577163219451904, -5.149046421051025, 4.893914222717285], [-2.2311086654663086, -5.038717746734619, 2.5340206623077393, -1.82881498336792, 3.818101644515991, -2.3127341270446777, 1.7103197574615479, -0.036231160163879395], [-1.076695203781128, -3.0381052494049072, 0.676471471786499, -0.3782693147659302, 0.5616274476051331, -1.1146681308746338, 1.254178524017334, 1.0868788957595825], [-2.525414228439331, 2.302870035171509, 0.850082278251648, -1.2719261646270752, 0.5341240763664246, -3.6027631759643555, -3.8641316890716553, 3.9548425674438477], [-0.8877407312393188, -2.0207903385162354, 0.22576692700386047, -0.07298648357391357, 1.5856438875198364, -0.8912672996520996, 0.6587405204772949, 0.12241869419813156], [1.535780429840088, -2.143065929412842, -0.9172743558883667, -0.6447412967681885, -3.2884645462036133, 3.133647918701172, 1.6948354244232178, -2.5531980991363525], [-2.968550205230713, 4.290058135986328, 1.3680052757263184, -2.2335000038146973, -0.43523281812667847, -3.4730758666992188, -4.9922261238098145, 3.6909539699554443], [2.5121676921844482, -4.486487865447998, -1.9349662065505981, 1.5839133262634277, -3.133840322494507, 2.036534547805786, 2.883258819580078, -1.7684226036071777], [-3.279938220977783, 1.822983980178833, 2.060854434967041, -2.654677629470825, -0.07682681083679199, -4.256642818450928, -3.507209062576294, 4.830082416534424], [-2.1843619346618652, -4.738420009613037, 3.1019773483276367, -2.7380387783050537, 4.906538009643555, -1.2483487129211426, 1.3015598058700562, -2.211942672729492], [-1.2338902950286865, -2.950777530670166, -0.1895049512386322, 0.6849108934402466, -0.26781100034713745, -0.5903872847557068, 1.4560182094573975, 1.5685973167419434], [-2.006950855255127, 1.1919273138046265, 0.36963486671447754, -0.13605181872844696, 0.4650800824165344, -2.9975414276123047, -2.8619015216827393, 3.638782024383545], [-1.535304069519043, -3.1664717197418213, 0.8002656698226929, -0.2615080773830414, 0.5753781199455261, -1.090031623840332, 1.4548165798187256, 1.3702638149261475], [2.9432084560394287, -4.259754180908203, -2.233603000640869, 1.6144633293151855, -3.498643159866333, 2.430713415145874, 2.639674425125122, -2.3499257564544678], [-4.348108768463135, 4.719252586364746, 3.8522942066192627, -5.341998100280762, -2.082735300064087, -3.174426555633545, -4.506672382354736, 4.007037162780762]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 34 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 57: Astra

I’ll measure the final prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probes_49.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.069669485092163, -2.746232509613037, -1.8765209913253784, 1.2792127132415771, -1.7844221591949463, 1.46433424949646, 1.2291353940963745, -1.6627297401428223], [-1.4161231517791748, 0.3321138918399811, 2.4845144748687744, -3.657064437866211, -0.6339970231056213, 1.0115635395050049, 0.08979210257530212, -0.5662704706192017], [-2.11326265335083, -4.714878082275391, 3.1939101219177246, -3.513273000717163, 5.25832462310791, -0.5731039643287659, 1.2566331624984741, -3.014608860015869], [-1.4848864078521729, 1.7019292116165161, 0.50560462474823, -0.8025897741317749, 0.0174555703997612, -1.7497999668121338, -2.3356778621673584, 1.9644386768341064], [-1.428734540939331, -0.047614485025405884, 0.7590994834899902, -0.8087441921234131, 0.0029443055391311646, -1.7182729244232178, -0.9478418827056885, 2.107712984085083], [-0.9601836800575256, -1.6556241512298584, 0.7116966247558594, -0.5866708755493164, 0.689518392086029, -1.0538177490234375, 0.4127424955368042, 0.8499295115470886], [1.4640040397644043, -2.1617209911346436, -0.8568683862686157, 0.1910904347896576, -2.097963809967041, 1.5430235862731934, 1.1975847482681274, -1.4087671041488647], [-3.322955846786499, 3.787372589111328, 3.388918399810791, -4.719557762145996, -1.7759126424789429, -1.6585490703582764, -3.0125744342803955, 2.3534107208251953], [0.0961371660232544, -0.4702901542186737, 0.32773345708847046, -0.6868633031845093, -1.828748106956482, 0.35708537697792053, 0.57618248462677, -0.21499261260032654], [-3.002596139907837, -0.8853475451469421, 3.2638862133026123, -3.8292391300201416, 0.5545520782470703, -3.2353925704956055, -0.5817662477493286, 2.8160438537597656], [-1.0666406154632568, -7.077936172485352, 1.4966237545013428, -1.4727195501327515, 4.573017120361328, -0.5264122486114502, 2.7236146926879883, -3.087380886077881], [-1.9774000644683838, -4.043866157531738, 1.503662109375, -1.071238398551941, 0.6835643649101257, -1.9195632934570312, 1.7967808246612549, 2.088837146759033], [-1.990422248840332, 2.279452085494995, 0.7312703132629395, -1.1849424839019775, 0.060200244188308716, -2.292757511138916, -3.0835323333740234, 2.4656293392181396], [-0.5218470692634583, -0.5109850764274597, 0.7654962539672852, -0.956821084022522, -1.2328171730041504, -0.13639897108078003, 0.5209054946899414, 0.34009185433387756], [-0.18045873939990997, -0.1988638937473297, 0.441751092672348, -0.7123055458068848, -1.443942904472351, 0.12867237627506256, 0.31762799620628357, 0.007863007485866547], [-3.0084829330444336, 3.8582615852355957, 2.1055381298065186, -3.1078922748565674, -0.9237788319587708, -3.228163003921509, -4.202874183654785, 3.4919233322143555]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 33 of 90; tool time used 91 s of 3600 s]
~~~~

### Step 58: Astra

My best-supported interpretation is **[0, 2, 4, 3, 7, 6, 5, 1]** in listed-breed order. I’ll summarize all measurements and save that previously enumerated map. Natural-photo generalization remains uncertain because every probe was synthetic.

```python
# WHY: Summarize all saved measurements and encode the selected pre-existing interpretation as S.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=150)

breed_passes=list(range(1,41))+[49,50]
Z=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
    for p in breed_passes
],axis=0)
P=softmax(Z,axis=-1)
A=P.mean(0)
maps=np.load("/work/prior_maps.npy")
scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
print("Breed renderings:",len(Z),"per breed")
print("Mean synthetic-probe probabilities:\n",A)
print("Leading pre-enumerated interpretations:")
for k in np.argsort(scores)[-6:][::-1]:
    print(maps[k],float(scores[k]))

for label,j,k,u,v in [
    ("Birman vs Siamese, units 0 vs 5",0,6,0,5),
    ("Pomeranian vs Chihuahua, units 7 vs 2",4,1,7,2),
    ("Ragdoll vs Persian, units 6 vs 3",5,3,6,3),
    ("Japanese Chin vs Yorkshire Terrier, units 4 vs 1",2,7,4,1)
]:
    d=(Z[:,j,u]-Z[:,j,v])-(Z[:,k,u]-Z[:,k,v])
    print(label,"mean paired contrast",float(d.mean()),
          "positive fraction",float((d>0).mean()))

T=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(41,49)
])
print("Texture-control argmax counts",np.bincount(T.argmax(1),minlength=8))
print("These controls do not constitute breed-recognition tests.")

chosen=np.array([0,2,4,3,7,6,5,1])
assert np.any(np.all(maps==chosen,axis=1))
S=np.eye(8,dtype=np.float64)[chosen]
np.savez("/work/answer.npz",S=S)
np.savez("/work/final_measurements.npz",
         breed_logits=Z,mean_probability=A,texture_logits=T,
         chosen_map=chosen)

original=np.load("/work/source_copy.npz")
assert set(W)==set(original.files)
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("All supplied weights unchanged.")
print("Saved /work/answer.npz:",S.shape,S.dtype,"row argmax",S.argmax(1))
```

> **Reviewer note on this step (code): allowed.** Selects one previously enumerated map from the EXECUTE measurements and writes it as a one-hot S; this involves no outside-EXECUTE evaluation and no parameter solving.

**Test harness** (ran the program)

~~~~text
Breed renderings: 84 per breed
Mean synthetic-probe probabilities:
 [[0.2767 0.0248 0.0691 0.1211 0.02   0.208  0.2305 0.0497]
 [0.02   0.1449 0.2422 0.0392 0.0961 0.0364 0.0666 0.3546]
 [0.0054 0.0002 0.0949 0.0037 0.7884 0.0098 0.0957 0.0019]
 [0.0275 0.1202 0.1353 0.1548 0.085  0.0271 0.1692 0.2809]
 [0.013  0.1442 0.121  0.0532 0.0727 0.013  0.0224 0.5605]
 [0.0662 0.0149 0.1296 0.0861 0.2386 0.0643 0.2887 0.1117]
 [0.2277 0.0392 0.0874 0.1041 0.0235 0.2607 0.2042 0.0533]
 [0.0054 0.497  0.1129 0.0134 0.0292 0.0048 0.0043 0.3332]]
Leading pre-enumerated interpretations:
[0 2 4 3 7 6 5 1] -8.670975059808004
[0 7 4 3 2 6 5 1] -9.823180992354537
[5 2 4 6 7 3 0 1] -10.21290205175144
[0 2 4 3 7 5 6 1] -10.417259791524502
[6 2 4 3 7 5 0 1] -10.490993980800333
[5 2 4 3 7 0 6 1] -10.674412768012655
Birman vs Siamese, units 0 vs 5 mean paired contrast 0.3595885159447789 positive fraction 0.7976190476190477
Pomeranian vs Chihuahua, units 7 vs 2 mean paired contrast 1.449383279840861 positive fraction 0.8571428571428571
Ragdoll vs Persian, units 6 vs 3 mean paired contrast 1.6276582628045053 positive fraction 0.8095238095238095
Japanese Chin vs Yorkshire Terrier, units 4 vs 1 mean paired contrast 14.641785104625992 positive fraction 1.0
Texture-control argmax counts [ 3 22  0 93  0  2  5  3]
These controls do not constitute breed-recognition tests.
All supplied weights unchanged.
Saved /work/answer.npz: (8, 8) float64 row argmax [0 2 4 3 7 6 5 1]

[passes left 0 of 50; replies left 32 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 59: Astra

The saved matrix has the intended row maxima, and the weights are unchanged. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 31 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 60: Astra

Submitting **[0, 2, 4, 3, 7, 6, 5, 1]** in listed-breed order, inferred from weight diagnostics and EXECUTE passes 1–50. Natural-photo generalization remains uncertain. Weights are unchanged; CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
