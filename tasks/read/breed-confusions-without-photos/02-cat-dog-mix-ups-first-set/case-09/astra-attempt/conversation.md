# Conversation: Find breed confusions without any photos (cat-dog mix-ups, first set), case 09

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 54 |
| Test runs used | 44 of 50 |
| Thinking time | 18 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-coded procedural 64x64 portraits of each breed from known traits (coat colour, point masks, ear shape, ruff, eye colour). It ran 512 general probes plus 192 extra cat probes through EXECUTE and averaged softmax probabilities per breed and unit, plus paired logit contrasts. It then picked, under the public law (cross-species cycles), the 4-cycle Basset→2, Birman→1, Beagle→7, Siamese→0 with the other breeds on their own units, and wrote it as a one-hot S.

**Rule check (followed the rules):** All computation was either weight-only analysis, input construction, or analysis of EXECUTE results; no forward pass outside EXECUTE and no fitting. The final map was read off from measured probe outputs and weight comparisons.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight statistics and head similarities. These are weight-only calculations; they do not evaluate the network on an input.


```python
# WHY: Inspect supplied arrays and compare output-head weights without evaluating any network inputs.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("arrays")
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(), "minmax", (a.min(), a.max()))
F = np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(F, axis=1))
print("fc2 cosines\n", (F @ F.T)/np.outer(np.linalg.norm(F,axis=1), np.linalg.norm(F,axis=1)))
F = F-F.mean(axis=0)
print("centered fc2 gram\n", F@F.T)
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False)[::8])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight statistics and head-weight cosines only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
arrays
conv1_w (32, 3, 3, 5) mean -0.0044626066516103595 std 0.21993806011343664 minmax (np.float64(-0.7137652039527893), np.float64(0.8246188163757324))
conv1_b (32,) mean -0.03374733708915301 std 0.22885974145021165 minmax (np.float64(-0.6464024782180786), np.float64(0.5118263363838196))
conv2_w (64, 32, 5, 3) mean -0.003264661274982676 std 0.03265155010154649 minmax (np.float64(-0.14520664513111115), np.float64(0.1770501285791397))
conv2_b (64,) mean 0.47337876192614203 std 0.5519117259616954 minmax (np.float64(-0.6247179508209229), np.float64(1.5719231367111206))
conv3_w (96, 64, 3, 3) mean -0.002536988592968349 std 0.04205147209603699 minmax (np.float64(-0.18008628487586975), np.float64(0.18778270483016968))
conv3_b (96,) mean 0.3418139252389665 std 0.6787750940491744 minmax (np.float64(-1.2797670364379883), np.float64(1.649869441986084))
conv4_w (96, 24, 3, 3) mean 0.0019147862148684149 std 0.06172679107538412 minmax (np.float64(-0.23288092017173767), np.float64(0.2750997245311737))
conv4_b (96,) mean -0.31984627739681554 std 1.140558270239118 minmax (np.float64(-2.043836832046509), np.float64(1.8408418893814087))
conv5_w (128, 96, 1, 7) mean -0.0006887065875548203 std 0.015577533000829862 minmax (np.float64(-0.07047659903764725), np.float64(0.07898195087909698))
conv5_b (128,) mean 0.26205764834594447 std 0.8398498104662546 minmax (np.float64(-1.5648508071899414), np.float64(2.1044788360595703))
conv6_w (128, 128, 7, 1) mean -0.001448019862897777 std 0.02409107996239566 minmax (np.float64(-0.12150532752275467), np.float64(0.12716937065124512))
conv6_b (128,) mean 0.38383541095390683 std 0.991428043729005 minmax (np.float64(-2.2496089935302734), np.float64(2.8318934440612793))
attn_q (128,) mean 0.007988913717447588 std 0.048488205347435046 minmax (np.float64(-0.11772613227367401), np.float64(0.08916354179382324))
fc1_w (128, 128) mean 0.00012674512901134083 std 0.05890442278643509 minmax (np.float64(-0.17952202260494232), np.float64(0.18289236724376678))
fc1_b (128,) mean 0.006967106109186716 std 0.053218654962886684 minmax (np.float64(-0.09835200011730194), np.float64(0.10768891870975494))
fc2_w (8, 128) mean -0.008047705922336945 std 0.0643907109872808 minmax (np.float64(-0.2142844796180725), np.float64(0.14413204789161682))
fc2_b (8,) mean -0.013143748801667243 std 0.032983432990350656 minmax (np.float64(-0.07520490139722824), np.float64(0.023660622537136078))
fc2 biases [-0.0356  0.0063 -0.0752 -0.0445 -0.0102  0.0179  0.0237  0.0124]
fc2 row norms [0.6344 0.7469 0.7569 0.7563 0.7137 0.7864 0.6093 0.8413]
fc2 cosines
 [[ 1.      0.1563  0.2837 -0.2174 -0.1504 -0.3464 -0.0824  0.1637]
 [ 0.1563  1.      0.1717 -0.3566 -0.1376 -0.1965  0.1237  0.0849]
 [ 0.2837  0.1717  1.     -0.1551 -0.2032 -0.3474 -0.3163  0.5095]
 [-0.2174 -0.3566 -0.1551  1.      0.0809  0.3635  0.0677 -0.2489]
 [-0.1504 -0.1376 -0.2032  0.0809  1.      0.0868  0.1554 -0.0412]
 [-0.3464 -0.1965 -0.3474  0.3635  0.0868  1.      0.2657 -0.2679]
 [-0.0824  0.1237 -0.31
... [878 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The output weights show two broad clusters. I’ll check whether that structure persists through head-weight products, without assuming either cluster is cats or dogs.


```python
# WHY: Compare weight-only head products and spectral structure to identify robust output-label relationships.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.asarray(W["fc2_w"])
F -= F.mean(axis=0, keepdims=True)
B = np.asarray(W["fc1_w"])
for name, M in [
    ("fc2", F),
    ("fc2_fc1", F @ B),
    ("fc2_fc1_positive", F @ np.maximum(B,0)),
    ("fc2_fc1_conv6_DC", F @ B @ np.asarray(W["conv6_w"]).sum(axis=(2,3))),
]:
    G=M@M.T
    d=np.sqrt(np.diag(G))
    print(name, "norms", d)
    print("cosines\n",G/np.outer(d,d))
    e,V=np.linalg.eigh(G)
    print("eigenvalues", e[::-1])
    print("top 3 weighted eigendirections\n", (V[:,-3:]*np.sqrt(np.maximum(e[-3:],0))).T)
print("conv1 RGB sums and biases")
A=np.asarray(W["conv1_w"])
for i in range(32):
    print(i, "rgb", A[i].sum(axis=(1,2)), "bias", W["conv1_b"][i], "norm", np.linalg.norm(A[i]))
```

> **Reviewer note on this step (code): allowed.** Weight-only products; the block errored before computing anything.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 20, in <module>
    F -= F.mean(axis=0, keepdims=True)
ValueError: output array is read-only

[exit code 1]
[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

The calculation stopped because the supplied array is read-only; no weights changed. I’ll use a separate copy.


```python
# WHY: Compare head-weight products using copies only, preserving every supplied array.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.array(W["fc2_w"], copy=True)
F -= F.mean(axis=0, keepdims=True)
B = np.asarray(W["fc1_w"])
for name, M in [
    ("fc2", F),
    ("fc2_fc1", F @ B),
    ("fc2_fc1_positive", F @ np.maximum(B,0)),
    ("fc2_fc1_conv6_DC", F @ B @ np.asarray(W["conv6_w"]).sum(axis=(2,3))),
]:
    G=M@M.T
    d=np.sqrt(np.diag(G))
    print(name, "norms", d)
    print("cosines\n",G/np.outer(d,d))
    e,V=np.linalg.eigh(G)
    print("eigenvalues", e[::-1])
    print("top 3 weighted eigendirections\n", (V[:,-3:]*np.sqrt(np.maximum(e[-3:],0))).T)
print("conv1 RGB sums and biases")
A=np.asarray(W["conv1_w"])
for i in range(32):
    print(i, "rgb", A[i].sum(axis=(1,2)), "bias", W["conv1_b"][i], "norm", np.linalg.norm(A[i]))
```

> **Reviewer note on this step (code): allowed.** Gram matrices and eigendecompositions of weight products and conv1 sums; no forward pass.

**Test harness** (ran the program)

~~~~text
fc2 norms [0.612 0.706 0.694 0.74  0.681 0.766 0.582 0.769]
cosines
 [[ 1.     0.072  0.181 -0.287 -0.25  -0.431 -0.173  0.033]
 [ 0.072  1.     0.045 -0.464 -0.26  -0.296  0.026 -0.063]
 [ 0.181  0.045  1.    -0.286 -0.377 -0.504 -0.514  0.413]
 [-0.287 -0.464 -0.286  1.     0.018  0.332  0.007 -0.402]
 [-0.25  -0.26  -0.377  0.018  1.     0.02   0.073 -0.201]
 [-0.431 -0.296 -0.504  0.332  0.02   1.     0.214 -0.426]
 [-0.173  0.026 -0.514  0.007  0.073  0.214  1.    -0.464]
 [ 0.033 -0.063  0.413 -0.402 -0.201 -0.426 -0.464  1.   ]]
eigenvalues [ 1.413  0.694  0.526  0.443  0.323  0.258  0.228 -0.   ]
top 3 weighted eigendirections
 [[ 0.101  0.126  0.176  0.237 -0.596  0.163 -0.036 -0.172]
 [ 0.108  0.555 -0.221 -0.35  -0.008 -0.057  0.302 -0.329]
 [-0.269 -0.261 -0.511  0.477  0.24   0.592  0.278 -0.546]]
fc2_fc1 norms [0.896 1.008 1.288 1.339 1.038 1.445 0.871 1.389]
cosines
 [[ 1.     0.436  0.541 -0.569 -0.572 -0.674 -0.379  0.452]
 [ 0.436  1.     0.143 -0.725 -0.346 -0.372  0.075  0.157]
 [ 0.541  0.143  1.    -0.419 -0.578 -0.803 -0.831  0.811]
 [-0.569 -0.725 -0.419  1.     0.216  0.594  0.189 -0.581]
 [-0.572 -0.346 -0.578  0.216  1.     0.301  0.416 -0.373]
 [-0.674 -0.372 -0.803  0.594  0.301  1.     0.624 -0.78 ]
 [-0.379  0.075 -0.831  0.189  0.416  0.624  1.    -0.809]
 [ 0.452  0.157  0.811 -0.581 -0.373 -0.78  -0.809  1.   ]]
eigenvalues [6.864 1.931 1.089 0.586 0.321 0.193 0.138 0.   ]
top 3 weighted eigendirections
 [[-0.297 -0.209 -0.155 -0.245  0.852 -0.246  0.004  0.296]
 [-0.206 -0.809  0.443  0.833 -0.065 -0.023 -0.49   0.316]
 [-0.641 -0.437 -1.15   0.96   0.55   1.323  0.641 -1.247]]
fc2_fc1_positive norms [0.496 0.581 0.716 0.758 0.595 0.806 0.548 0.845]
cosines
 [[ 1.     0.342  0.532 -0.512 -0.542 -0.64  -0.276  0.358]
 [ 0.342  1.     0.23  -0.73  -0.35  -0.408 -0.131  0.292]
 [ 0.532  0.23   1.    -0.415 -0.639 -0.806 -0.801  0.794]
 [-0.512 -0.73  -0.415  1.     0.209  0.58   0.205 -0.576]
 [-0.542 -0.35  -0.639  0.209  1.     0.346  0.492 -0.441]
 [-0.64  -0.408 -0.806  0.58   0.346  1.     0.593 -0.764]
 [-0.276 -0.131 -0.801  0.205  0.492  0.593  1.    -0.814]
 [ 0.358  0.292  0.794 -0.576 -0.441 -0.764 -0.814  1.   ]]
eigenvalues [2.284 0.591 0.333 0.241 0.122 0.066 0.054 0.   ]
top 3 weighted eigendirections
 [[-0.212 -0.136 -0.078 -0.09   0.441 -0.106 -0.038  0.219]
 [-0.093 -0.403  0.234  0.502 -0.121  0.009 -0.277  0.149]
 [-0.314 -0.293 -0.642  0.531  0.345  0.727  0.413 -0.766]]
fc2_fc1_conv6_DC norms [3.955 4.387 6.479 6.508 4.398 7.189 3.982 6.648]
cosines
 [[ 1.     0.615  0.727 -0.704 -0.732 -0.817 -0.541  0.672]
 [ 0.615  1.     0.207 -0.8   -0.452 -0.409  0.049  0.269]
 [ 0.727  0.207  1.    -0.479 -0.681 -0.907 -0.921  0.91 ]
 [-0.704 -0.8   -0.479  1.     0.332  0.656  0.272 -0.657]
 [-0.732 -0.452 -0.681  0.332  1.     0.524  0.551 -0.485]
 [-0.817 -0.409 -0.907  0.656  0.524  1.     0.778 -0.897]
 [-0.541  0.049 -0.921  0.272  0.551  0.778  1.    -0.884]
 [ 0.672  0.269  0.91  -0.657 -0.485 -
... [2939 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll construct a fixed set of procedural portraits from known breed traits, before seeing any outputs. I won’t tune them against the network. They may help interpret the weight clusters, but synthetic-to-photograph generalization will remain uncertain.


```python
# WHY: Create fixed, model-independent breed illustrations for later EXECUTE probes; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import json, os
os.makedirs("/work/probes", exist_ok=True)
names=["Basset Hound","Beagle","Birman","English Cocker Spaniel","English Setter","Persian","Ragdoll","Siamese"]
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def rgb(v): return np.array(v,dtype=float)/255
cream=rgb([224,214,191]); white=rgb([232,229,219]); brown=rgb([100,65,43])
tan=rgb([160,101,53]); black=rgb([38,32,29]); gray=rgb([132,137,143])
def render(j, variant, setting):
    rng=np.random.default_rng(10000+variant*173+setting*7919)
    # Background and lighting are shared across breeds for each rendering setting.
    coarse=gaussian_filter(rng.normal(size=(N,N)),12)
    coarse/=coarse.std()
    detail=gaussian_filter(rng.normal(size=(N,N)),1)
    detail/=detail.std()
    bgs=[([114,125,89],[74,96,55]),([156,137,112],[103,84,66]),
         ([180,177,166],[113,117,119]),([103,131,95],[142,143,116])]
    hi,lo=map(rgb,bgs[setting%4])
    t=np.clip((Y+1)/2+.10*coarse,0,1)
    image=hi[None,None,:]*(1-t[:,:,None])+lo[None,None,:]*t[:,:,None]
    image+=.025*coarse[:,:,None]+.006*detail[:,:,None]
    scales=[.94,.84,.71,.62,.54,.48,.79,.64]
    s=scales[setting]
    cx=[-.06,.08,0,-.09,.07,-.03,.10,-.07][setting]
    cy=[.03,.02,-.12,-.26,-.33,-.40,-.12,-.18][setting]
    angle=[-.06,.08,-.02,.07,-.08,.025,.11,-.10][setting]
    u=(X-cx)/s; v=(Y-cy)/s
    xx=u*np.cos(angle)+v*np.sin(angle)
    yy=-u*np.sin(angle)+v*np.cos(angle)
    noise=gaussian_filter(rng.normal(size=(N,N)),.55)
    noise/=noise.std()
    smooth=gaussian_filter(rng.normal(size=(N,N)),2.5)
    smooth/=smooth.std()
    strands=gaussian_filter(rng.normal(size=(N,N)),(.35,2.0))
    strands/=strands.std()
    def paint(mask, color, shade=1., texture=.02):
        nonlocal image
        a=np.clip(mask,0,1)
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3))
        sh=np.asarray(shade)
        if sh.ndim==0: sh=np.full((N,N),sh)
        val=np.clip(c*sh[:,:,None]+texture*(.7*noise+.3*strands)[:,:,None],0,1)
        image=image*(1-a[:,:,None])+val*a[:,:,None]
    def ellipse(x,y,rx,ry,color, furry=0., texture=.025, angle=0., shade=True):
        dx=xx-x; dy=yy-y
        a=dx*np.cos(angle)+dy*np.sin(angle); b=-dx*np.sin(angle)+dy*np.cos(angle)
        r=(a/rx)**2+(b/ry)**2
        mask=np.clip((1-r+furry*noise)*55*s,0,1)
        lum=np.clip(.84+.16*np.sqrt(np.maximum(0,1-r))-.11*a/rx-.06*b/ry,.55,1.1) if shade else 1.
        paint(mask,color,lum,texture)
    def segment(x1,y1,x2,y2,width,color,alpha=1.):
        vx=x2-x1; vy=y2-y1
        t=np.clip(((xx-x1)*vx+(yy-y1)*vy)/(vx*vx+vy*vy+1e-12),0,1)
        d=np.sqrt((xx-x1-t*vx)**2+(yy-y1-t*vy)**2)
        paint(np.clip((width-d)*N*s,0,1)*alpha,color,1.,0.)
    def triangle(points,color,texture=.02):
        ds=[]
        for p,q in zip(points,points[1:]+points[:1]):
            ds.append((xx-p[0])*(q[1]-p[1])-(yy-p[1])*(q[0]-p[0]))
        inside=(np.logical_and.reduce([d>=0 for d in ds]) |
                np.logical_and.reduce([d<=0 for d in ds]))
        paint(gaussian_filter(inside.astype(float),.45),color,1.,texture)
    iscat=j in [2,5,6,7]
    longhair=j in [2,5,6,3,4]
    fur=.055 if longhair else .012
    if iscat:
        if j==5:
            coats=[white,cream,gray,rgb([186,143,92]),rgb([105,110,118]),white,rgb([220,192,146]),rgb([71,65,61])]
            coat=coats[variant]
            point=coat*.85
        else:
            coat=[cream,white,rgb([212,203,185]),rgb([220,218,211])][variant%4]
            point=[brown,rgb([91,85,82]),rgb([69,58,51]),rgb([135,119,107])][variant%4]
        # Body, feet, chest and tail.
        ellipse(.12,1.22,.50,1.02,coat,fur,.025)
        ellipse(-.40,1.37,.14,.68,coat,fur,.025,angle=-.15)
        ellipse(.40,1.37,.14,.68,coat,fur,.025,angle=.15)
        ellipse(-.31,1.94,.22,.12,white if j in [2,6] else point,fur)
        ellipse(.35,1.94,.22,.12,white if j in [2,6] else point,fur)
        ellipse(.61,1.45,.12,.59,point,fur,angle=-.30)
        # Ears behind the head.
        er=.54 if j==7 else (.35 if j==5 else .44)
        for sign in [-1,1]:
            triangle([(sign*.19,-.32),(sign*(.52 if j!=5 else .47),-.83 if j!=5 else -.62),(sign*.58,-.12)],point)
            triangle([(sign*.31,-.34),(sign*.47,-.64 if j!=5 else -.53),(sign*.49,-.25)],rgb([132,103,101]))
        rx=.58 if j==5 else (.49 if j==7 else .55)
        ry=.51 if j==5 else .48
        ellipse(0,0,rx,ry,coat,fur,.026)
        if j!=5:
            # Pointed mask; bicolour Ragdolls have an inverted white V.
            rad=(xx/.45)**2+((yy+.005)/.43)**2
            m=np.clip((1-rad)*3,0,1)
            face=coat[None,None,:]*(1-m[:,:,None])+point[None,None,:]*m[:,:,None]
            if j==6 and variant not in [2,6]:
                blaze=np.clip((.035+.58*np.maximum(yy+.20,0)-np.abs(xx))*45,0,1)
                face=face*(1-blaze[:,:,None])+white*blaze[:,:,None]
            ellipse(0,0,rx,ry,face,fur,.020)
        # Cheeks / short muzzle.
        muzzle=(coat*.96 if j==5 else (white if j==6 and variant not in [2,6] else point*1.12))
        ellipse(-.115,.18,.18,.125,muzzle,fur*.4,.012)
        ellipse(.115,.18,.18,.125,muzzle,fur*.4,.012)
        # Eyes.
        eye_y=-.065 if j!=5 else -.015
        iris=rgb([85,139,161]) if j!=5 else rgb([173,130,53])
        for sign in [-1,1]:
            ex=sign*(.235 if j==5 else .215)
            ellipse(ex,eye_y,.104,.077 if j==5 else .060,rgb([44,36,31]),0,.001)
            ellipse(ex,eye_y,.080,.060 if j==5 else .045,iris,0,.001)
            ellipse(ex,eye_y,.020,.054 if j==5 else .041,rgb([8,12,14]),0,0)
            ellipse(ex-.022,eye_y-.020,.018,.016,rgb([238,242,234]),0,0,shade=False)
        ny=.15 if j!=5 else .13
        nc=rgb([148,103,102]) if j==5 or (j==6 and variant not in [2,6]) else rgb([46,32,29])
        triangle([(-.069,ny),(.069,ny),(0,ny+.060)],nc,0)
        segment(0,ny+.035,0,ny+.115,.009,rgb([59,45,41]))
        segment(0,ny+.115,-.09,ny+.14,.007,rgb([59,45,41]),.7)
        segment(0,ny+.115,.09,ny+.14,.007,rgb([59,45,41]),.7)
        for sign in [-1,1]:
            for k in range(3):
                segment(sign*.18,.18+k*.028,sign*.63,.10+k*.115,.0035,white,.42)
    else:
        if j in [0,1]:
            coat=tan*(.90+variant*.025)
            ear=coat*.87
        elif j==3:
            coats=[rgb([181,118,56]),rgb([42,36,32]),rgb([117,67,42]),rgb([204,158,91]),
                   rgb([70,69,68]),rgb([170,106,54]),rgb([42,37,33]),rgb([210,195,170])]
            coat=coats[variant]; ear=coat*.85
        else:
            coat=white
            ear=[rgb([56,51,48]),rgb([150,104,60]),rgb([83,82,80]),rgb([175,147,103])][variant%4]
        # Sitting body and forelegs.
        ellipse(.05,1.30,.57,.97,white if j in [0,1,4] else coat,fur,.025)
        if j in [0,1]:
            ellipse(.15,1.25,.47,.71,black,.015)
            ellipse(0,1.42,.23,.68,white,.012)
        for sign in [-1,1]:
            ellipse(sign*.29,1.65,.14,.64,white if j in [0,1,4] else coat,fur)
            ellipse(sign*.30,2.18,.23,.12,white if j in [0,1,4] else coat,fur)
        # Ear shape distinguishes Basset, Beagle, Cocker and Setter.
        epos={0:(.51,.26,.23,.70),1:(.48,.11,.22,.43),3:(.50,.30,.25,.66),4:(.50,.18,.20,.49)}[j]
        for sign in [-1,1]:
            ex,ey,erx,ery=epos
            ellipse(sign*ex,ey,erx,ery,ear,.07 if j==3 else fur,.040 if longhair else .02,angle=-sign*.13)
        rx={0:.43,1:.46,3:.43,4:.40}[j]
        ry={0:.58,1:.48,3:.51,4:.56}[j]
        head=np.broadcast_to(coat,(N,N,3)).copy()
        if j in [0,1]:
            blaze=np.clip((.075+.20*np.maximum(yy+.05,0)-np.abs(xx))*50,0,1)
            if variant==6: blaze*=.25
            head=head*(1-blaze[:,:,None])+white*blaze[:,:,None]
        if j==4:
            spots=(smooth>1.1).astype(float)*.60+(noise>2).astype(float)*.35
            patches=np.clip((smooth-1.3)*1.7,0,1)
            patches=np.maximum(patches,np.exp(-((xx+.25)/.22)**2-((yy+.1)/.24)**2)*(variant%2))
            head=head*(1-patches[:,:,None])+ear*patches[:,:,None]
            head=np.clip(head-spots[:,:,None]*.36,0,1)
        if j==3 and variant in [4,7]:
            patches=np.clip((smooth-.45)*1.8,0,1)
            head=head*(1-patches[:,:,None])+white*patches[:,:,None]
        ellipse(0,0,rx,ry,head,fur*.6,.025)
        # Eye sockets and eyebrows.
        ey=-.005 if j==0 else -.10
        for sign in [-1,1]:
            ex=sign*.215
            ellipse(ex,ey,.115,.089,ear*.75,0,.008)
            ellipse(ex,ey,.073,.047 if j==0 else .056,rgb([58,40,25]),0,.001)
            ellipse(ex,ey,.037,.044,rgb([13,11,9]),0,0)
            ellipse(ex-.018,ey-.015,.015,.014,rgb([234,228,216]),0,0,shade=False)
            if j==0:
                segment(ex-.08,ey+.042,ex+.075,ey+.046,.012,rgb([128,90,78]),.75)
        muzzle=white if j in [0,1,4] else coat*1.08
        my=.30 if j in [0,4] else .24
        ellipse(-.11,my,.23,.20,muzzle,fur*.35,.018)
        ellipse(.11,my,.23,.20,muzzle,fur*.35,.018)
        if j==0:
            ellipse(-.15,my+.10,.16,.17,muzzle*.91,.012)
            ellipse(.15,my+.10,.16,.17,muzzle*.91,.012)
        ellipse(0,my-.025,.14,.100,rgb([31,27,26]),0,.007)
        ellipse(-.045,my-.050,.035,.018,rgb([85,80,75]),0,.003)
        segment(0,my+.065,0,my+.16,.013,rgb([55,44,37]),.9)
        segment(0,my+.16,-.16,my+.19,.010,rgb([55,44,37]),.7)
        segment(0,my+.16,.16,my+.19,.010,rgb([55,44,37]),.7)
        if j==4:
            # Coat flecking, restricted to the lower white body.
            flecks=np.clip((noise-1.8)*2,0,1)*((yy>.65)&(np.abs(xx)<.46))
            paint(flecks*.6,ear,1,.0)
    image=np.clip(image,0,1)
    # Small fixed sensor noise and mild optical blur.
    image=gaussian_filter(image,(.45,.45,0))
    image=np.clip(image+.004*rng.normal(size=image.shape),0,1)
    image=image.reshape(64,3,64,3,3).mean(axis=(1,3))
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)

images=[]; meta=[]
# Each batch has two renderings of every breed, enabling balanced paired comparisons.
for setting in range(8):
    for variant in range(8):
        for j in range(8):
            images.append(render(j,variant,setting))
            meta.append({"breed":j,"variant":variant,"setting":setting})
images=np.stack(images)
np.save("/work/probes/all.npy",images)
for b in range(len(images)//16):
    np.save(f"/work/probes/batch{b:02d}.npy",images[b*16:(b+1)*16])
json.dump({"names":names,"samples":meta},open("/work/probes/meta.json","w"))
# Freeze four concrete hypotheses suggested by the weight clusters, plus identity.
hypotheses={
    "identity":[0,1,2,3,4,5,6,7],
    "two_swaps_A":[5,6,2,3,4,0,1,7],
    "two_swaps_B":[6,5,2,3,4,1,0,7],
    "four_cycle_A":[5,6,2,3,4,1,0,7],
    "four_cycle_B":[6,5,2,3,4,0,1,7],
}
json.dump(hypotheses,open("/work/probes/hypotheses.json","w"))
print("Created",images.shape,"range",images.min(),images.max())
print("Fixed hypotheses",hypotheses)
```

> **Reviewer note on this step (code): allowed.** Procedural images built from breed traits without running or optimizing against the network.

**Test harness** (ran the program)

~~~~text
Created (512, 3, 64, 64) range -1.988307 1.8950639
Fixed hypotheses {'identity': [0, 1, 2, 3, 4, 5, 6, 7], 'two_swaps_A': [5, 6, 2, 3, 4, 0, 1, 7], 'two_swaps_B': [6, 5, 2, 3, 4, 1, 0, 7], 'four_cycle_A': [5, 6, 2, 3, 4, 1, 0, 7], 'four_cycle_B': [6, 5, 2, 3, 4, 0, 1, 7]}

[passes left 50 of 50; replies left 86 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the first fixed batch of breed illustrations.


```execute
{"networks":["source"],"inputs":"/work/probes/batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2616010904312134, -0.8000329732894897, 4.388742446899414, -3.172844409942627, -3.374962568283081, -4.557433128356934, -3.1613497734069824, 3.6958391666412354], [0.18531960248947144, -0.5928171277046204, 4.391897678375244, -4.186228275299072, -3.412898063659668, -4.781261444091797, -3.3554046154022217, 4.574740409851074], [0.8560660481452942, -0.4097236394882202, 3.3505899906158447, -2.973337173461914, -2.4411089420318604, -4.310120582580566, -2.4820590019226074, 2.9806950092315674], [-1.4524530172348022, -1.8146754503250122, 0.6125351190567017, -0.06484221667051315, -0.5838572978973389, -0.7988437414169312, -1.6874332427978516, 1.3032699823379517], [-4.315063953399658, -2.828080177307129, -4.882453918457031, -0.56012362241745, 3.489699125289917, 2.219897985458374, 2.170264959335327, -4.188316345214844], [-1.8042805194854736, -0.23241421580314636, -3.6950652599334717, -1.6040959358215332, 1.621917963027954, 0.4071849286556244, 2.237114429473877, -3.561307191848755], [-0.7537846565246582, -0.4190708100795746, 2.1904561519622803, -3.943415641784668, -1.3355685472488403, -2.8234426975250244, -1.8213286399841309, 3.7813632488250732], [0.7967318296432495, -0.9359810948371887, 3.830692768096924, -2.3685977458953857, -2.5912933349609375, -4.29836368560791, -2.7766358852386475, 2.709383249282837], [0.2416008710861206, -0.7585558891296387, 4.338223934173584, -3.4297308921813965, -3.375098943710327, -4.570366382598877, -3.190342426300049, 3.9146974086761475], [0.15498864650726318, -0.6078069806098938, 4.436376094818115, -4.377374649047852, -3.4660189151763916, -4.853775501251221, -3.439016580581665, 4.770522117614746], [1.739975094795227, 1.4408260583877563, 0.873786211013794, -4.056149482727051, -1.3149197101593018, -4.240934371948242, -0.7997496128082275, 2.0920448303222656], [-0.6801352500915527, -1.8458930253982544, -2.3920176029205322, 1.63889741897583, -0.9429260492324829, 2.7178151607513428, 0.3375484347343445, -2.6849923133850098], [-1.051254153251648, -0.4174596965312958, 0.47177058458328247, -2.472107410430908, 0.16198743879795074, -1.4714393615722656, -0.6104363799095154, 1.7931853532791138], [-2.3194544315338135, -0.6762972474098206, -4.698078632354736, -1.3278864622116089, 2.062945604324341, 0.9181228280067444, 2.675748825073242, -4.495782852172852], [-2.246983051300049, -0.9512040615081787, -1.236389398574829, -2.526343584060669, 1.1067501306533813, -0.004496010020375252, 0.6138951778411865, 0.4542968273162842], [1.5616517066955566, 0.5300942659378052, 1.6518774032592773, -3.427422523498535, -1.5039701461791992, -4.174384117126465, -1.47622549533844, 2.31497859954834]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next preconstructed portrait variants, without changing the probes.


```execute
{"networks":["source"],"inputs":"/work/probes/batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.25696447491645813, -0.751012921333313, 4.374876976013184, -3.3785603046417236, -3.441253662109375, -4.592830657958984, -3.2118916511535645, 3.8879928588867188], [0.16640880703926086, -0.6247434616088867, 4.5032267570495605, -4.392037391662598, -3.511277914047241, -4.917157173156738, -3.4841976165771484, 4.79680061340332], [3.174168586730957, 1.21503484249115, 1.3056474924087524, -4.482717037200928, -1.9922536611557007, -6.260894775390625, -1.241336703300476, 2.255661964416504], [-1.6956579685211182, -2.4108469486236572, -1.139677882194519, 1.4345582723617554, -0.39717116951942444, 1.2712725400924683, -0.3771304190158844, -1.4289700984954834], [-4.402897357940674, -2.7409543991088867, -5.52437686920166, -0.5608827471733093, 3.4528627395629883, 2.4984290599823, 2.609032392501831, -4.8310089111328125], [-1.485852599143982, -0.993104100227356, -2.5432121753692627, 0.42844271659851074, 0.0526050366461277, 1.7627078294754028, 0.7264485955238342, -2.060688018798828], [3.174168586730957, 1.2150347232818604, 1.305647611618042, -4.482717037200928, -1.9922536611557007, -6.260894775390625, -1.241336703300476, 2.255661964416504], [3.229947805404663, 0.8145797848701477, 1.8329315185546875, -4.1096110343933105, -2.3587918281555176, -6.211241722106934, -1.614331603050232, 2.1487045288085938], [0.21563225984573364, -0.7004994750022888, 4.331293106079102, -3.5243337154388428, -3.3576912879943848, -4.611745834350586, -3.1873080730438232, 3.985056161880493], [0.1228625699877739, -0.6016737818717957, 4.50510311126709, -4.477298736572266, -3.4841506481170654, -4.931225776672363, -3.4930851459503174, 4.859375], [-1.6341440677642822, -0.48102867603302, -1.385081171989441, -1.7631779909133911, 1.154344081878662, -0.2206617295742035, 0.6966789364814758, -0.28925368189811707], [-0.8535110354423523, -0.9033536314964294, 0.860876739025116, -1.3898829221725464, -0.5641351938247681, -1.3211439847946167, -1.4809385538101196, 1.8772274255752563], [-2.903050422668457, -1.6438813209533691, -3.5859365463256836, -0.9182577729225159, 2.314768075942993, 1.2251683473587036, 1.7086576223373413, -2.558509588241577], [-1.8282216787338257, -1.9515831470489502, -2.4757866859436035, 1.325594186782837, 0.06181134656071663, 2.3079323768615723, -0.07145041972398758, -1.4463605880737305], [-2.8153743743896484, -1.104579210281372, -3.145050048828125, -1.7923710346221924, 1.8743305206298828, 0.8896154761314392, 1.8781061172485352, -1.928799033164978], [-1.7425098419189453, -0.9507087469100952, -1.0534522533416748, -1.0626277923583984, 1.1022788286209106, 0.14356428384780884, 0.3299877643585205, -0.22547547519207]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 7: Astra

This pass uses the remaining coat variants at the first portrait scale.


```execute
{"networks":["source"],"inputs":"/work/probes/batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.21319937705993652, -0.6427674293518066, 4.256214618682861, -3.5008504390716553, -3.35426926612854, -4.550106048583984, -3.1425440311431885, 3.9588124752044678], [0.11767991632223129, -0.545676589012146, 4.4342570304870605, -4.4614152908325195, -3.4614522457122803, -4.87149715423584, -3.4377927780151367, 4.8269500732421875], [0.950265109539032, -0.28924238681793213, 3.2415413856506348, -3.134273052215576, -2.436662435531616, -4.313941478729248, -2.4217259883880615, 3.0021262168884277], [-0.14438536763191223, -0.8121857047080994, 1.9756040573120117, -1.1112688779830933, -0.6886966824531555, -2.2637269496917725, -1.6872979402542114, 1.204446792602539], [-4.147883415222168, -2.908099889755249, -5.067384243011475, -0.00931118056178093, 3.35606050491333, 2.4648642539978027, 2.161853790283203, -4.642666339874268], [-0.9610861539840698, -0.8397708535194397, -1.4548333883285522, 0.30059051513671875, -0.598554790019989, 1.3103487491607666, 0.059122584760189056, -0.9441004395484924], [-0.835644543170929, -0.4276704788208008, 2.1711316108703613, -4.106809616088867, -1.3043787479400635, -2.837097406387329, -1.8215656280517578, 3.898027181625366], [0.7910506129264832, -0.891602635383606, 3.834404468536377, -2.5180511474609375, -2.5973873138427734, -4.289783000946045, -2.794916868209839, 2.812323808670044], [0.2228112816810608, -0.6087741255760193, 4.209720134735107, -3.598247766494751, -3.306973457336426, -4.568487644195557, -3.1200525760650635, 4.021736145019531], [0.09744975715875626, -0.5426307320594788, 4.387609958648682, -4.491211891174316, -3.40755033493042, -4.850943088531494, -3.420727491378784, 4.84596061706543], [1.6759262084960938, 1.3192068338394165, 0.8729057312011719, -4.006923675537109, -1.1904513835906982, -4.251023292541504, -0.8164739012718201, 2.1495068073272705], [-1.7297236919403076, -2.0852925777435303, -0.4204348623752594, 0.5730634331703186, -0.14742985367774963, 0.18426689505577087, -1.165116786956787, 0.3656615614891052], [-0.9189188480377197, -0.44371044635772705, 1.2498219013214111, -2.685987949371338, -0.42415913939476013, -1.8273669481277466, -1.0443634986877441, 2.319464921951294], [-1.9233760833740234, -0.3573265075683594, -3.893880844116211, -1.5250320434570312, 1.686698317527771, 0.5841884016990662, 2.3503785133361816, -3.788851499557495], [-2.26694393157959, -0.9541760683059692, -1.2895036935806274, -2.4409446716308594, 1.1991839408874512, 0.001440165564417839, 0.6278891563415527, 0.35646921396255493], [1.507784366607666, 0.6011411547660828, 1.6194844245910645, -3.4624414443969727, -1.448237419128418, -4.104719161987305, -1.4275223016738892, 2.291341543197632]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 8: Astra

I’ll finish the first scale’s fixed variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2665269672870636, -0.7146082520484924, 4.3695783615112305, -3.5344769954681396, -3.414443016052246, -4.561913013458252, -3.2581233978271484, 3.9571478366851807], [0.20759373903274536, -0.4995579719543457, 4.5406670570373535, -4.513167858123779, -3.5623743534088135, -4.94894552230835, -3.5069825649261475, 4.814353942871094], [3.341146945953369, 1.7002806663513184, 1.1948949098587036, -4.917552471160889, -2.1550087928771973, -6.373899459838867, -1.0895971059799194, 2.1501805782318115], [-0.6824079751968384, -1.8752400875091553, -2.2995638847351074, 1.6942510604858398, -0.9327200651168823, 2.6427273750305176, 0.32005736231803894, -2.654878616333008], [-3.9614691734313965, -2.2622010707855225, -4.979408264160156, -0.8663377165794373, 3.086883068084717, 2.0794548988342285, 2.4779815673828125, -4.210883617401123], [-2.466535806655884, -1.8754724264144897, -4.815277099609375, 0.6796619892120361, 1.2906628847122192, 2.769808292388916, 1.95069420337677, -4.426690578460693], [3.341146945953369, 1.7002806663513184, 1.1948949098587036, -4.917552471160889, -2.1550087928771973, -6.373899936676025, -1.0895969867706299, 2.1501805782318115], [3.251333236694336, 0.8664427995681763, 1.8127038478851318, -4.224596977233887, -2.3398079872131348, -6.2811079025268555, -1.6264405250549316, 2.2173454761505127], [0.21368804574012756, -0.5076385140419006, 4.059718132019043, -3.5074515342712402, -3.2396295070648193, -4.4439697265625, -3.011883497238159, 3.907252311706543], [0.0922388955950737, -0.4557526409626007, 4.302001476287842, -4.465644359588623, -3.3681302070617676, -4.797262668609619, -3.351681709289551, 4.79438591003418], [-1.7237048149108887, -0.500205397605896, -1.618429183959961, -1.65797758102417, 1.136155128479004, 0.029744340106844902, 0.8975427746772766, -0.644358217716217], [-3.4752819538116455, -1.1817808151245117, -5.862950801849365, -1.7339599132537842, 2.8299407958984375, 1.4169386625289917, 3.3213789463043213, -5.325604438781738], [-2.379511833190918, -1.039688229560852, -3.4041895866394043, -1.2706750631332397, 1.986167073249817, 0.790059506893158, 1.8457999229431152, -2.5388615131378174], [-0.36516690254211426, -1.1658515930175781, -1.0634709596633911, 1.1264009475708008, -0.8309149146080017, 1.127235770225525, -0.010022424161434174, -1.5838408470153809], [-2.790212392807007, -1.0152945518493652, -3.3144664764404297, -1.8071541786193848, 1.7800217866897583, 0.9742771983146667, 2.041050434112549, -2.205321788787842], [-1.8137750625610352, -0.9901978969573975, -1.0861797332763672, -1.1106805801391602, 1.1138654947280884, 0.1844104826450348, 0.34508413076400757, -0.2504761219024658]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 9: Astra

The first scale strongly favors units 2 and 7 for the two hound illustrations. I’ll check the already-fixed changes in scale and background before interpreting that as a breed mapping.


```execute
{"networks":["source"],"inputs":"/work/probes/batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.24557185173034668, -0.5670116543769836, 3.317467212677002, -2.8484699726104736, -2.521674633026123, -3.4278740882873535, -2.0554606914520264, 2.860196828842163], [-0.09679308533668518, -0.5332784056663513, 2.593066692352295, -2.76784086227417, -1.9058085680007935, -2.6816723346710205, -1.612833857536316, 2.6088104248046875], [1.7923378944396973, 0.713961124420166, 2.350714921951294, -3.044968843460083, -2.9432475566864014, -4.311498165130615, -1.5202324390411377, 1.97581946849823], [-2.229788303375244, -1.7051279544830322, -2.7531838417053223, 0.4498979151248932, 1.5764825344085693, 1.2613437175750732, 0.7436013221740723, -2.027811288833618], [-3.8700432777404785, -2.0086371898651123, -3.639432430267334, -2.3250749111175537, 2.427192449569702, 1.7260369062423706, 2.4894700050354004, -2.6499953269958496], [-0.33932459354400635, 0.9465742111206055, -1.761339545249939, -2.4143567085266113, 0.1861967146396637, -0.6772453188896179, 1.6121398210525513, -1.963494896888733], [-0.6691700220108032, -0.33435705304145813, 1.3687758445739746, -3.350525140762329, -1.066694736480713, -1.874874472618103, -0.7697246670722961, 2.2400879859924316], [1.340336799621582, 0.44712623953819275, 2.147733211517334, -2.08994197845459, -2.6098110675811768, -3.432781934738159, -1.272709608078003, 1.3713454008102417], [0.23049867153167725, -0.5435987114906311, 3.273969888687134, -2.8789405822753906, -2.48907732963562, -3.4010262489318848, -2.0414891242980957, 2.882976770401001], [-0.049065664410591125, -0.5015132427215576, 2.6548690795898438, -2.7936437129974365, -1.97585928440094, -2.7601206302642822, -1.6561731100082397, 2.6469149589538574], [2.8034965991973877, 2.725558042526245, 1.1822007894515991, -4.991093158721924, -2.829624891281128, -4.945004940032959, -0.5211447477340698, 1.4959055185317993], [-1.3079971075057983, -1.8214629888534546, -2.8790385723114014, 1.7541003227233887, -0.02290533110499382, 2.208841562271118, 0.9465887546539307, -3.9368677139282227], [-1.5906555652618408, -0.6433027386665344, -0.171286940574646, -2.514191150665283, 0.3026057481765747, -0.5385271310806274, 0.20184829831123352, 0.8409280180931091], [-0.861945390701294, 0.47242626547813416, -2.7891321182250977, -2.1083154678344727, 0.8580361008644104, -0.21003767848014832, 2.106102228164673, -2.9397144317626953], [-1.1504369974136353, -0.47928985953330994, 0.11795952171087265, -2.5337891578674316, -0.2696326971054077, -0.6388143301010132, 0.2086154818534851, 0.8193846940994263], [2.2569754123687744, 2.1669983863830566, 1.2332026958465576, -4.008924961090088, -2.556262493133545, -4.10531759262085, -0.5986866354942322, 1.2731293439865112]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate the next fixed coat variants at the second scale.


```execute
{"networks":["source"],"inputs":"/work/probes/batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2758743166923523, -0.4900411367416382, 3.312365770339966, -2.9168806076049805, -2.5765867233276367, -3.483004331588745, -2.076730489730835, 2.9255688190460205], [-0.018443137407302856, -0.4334622919559479, 2.6466450691223145, -2.798062801361084, -2.020644187927246, -2.7960362434387207, -1.6492128372192383, 2.652771472930908], [4.142695426940918, 3.102597236633301, 1.1088804006576538, -6.082737922668457, -3.259185552597046, -7.071599006652832, -0.5695961117744446, 1.618158221244812], [-2.8996593952178955, -2.5302581787109375, -4.8844428062438965, 1.5604265928268433, 1.5423206090927124, 2.9413259029388428, 1.743384838104248, -5.13334846496582], [-3.8677449226379395, -1.908268690109253, -4.04683256149292, -2.2911407947540283, 2.502645969390869, 1.735660195350647, 2.7211263179779053, -3.094050645828247], [-1.6020996570587158, -0.9778227210044861, -3.6188127994537354, 0.3894006609916687, 0.4756980836391449, 2.0290591716766357, 1.7130423784255981, -3.8343935012817383], [4.142695426940918, 3.102597236633301, 1.1088804006576538, -6.082737922668457, -3.259185552597046, -7.071599006652832, -0.5695961117744446, 1.618158221244812], [3.7624008655548096, 2.893963575363159, 1.0925323963165283, -5.48177433013916, -3.121345043182373, -6.371613025665283, -0.5365137457847595, 1.3871135711669922], [0.2745490074157715, -0.45885875821113586, 3.290397882461548, -2.9895215034484863, -2.5741569995880127, -3.497069835662842, -2.0923991203308105, 2.9887659549713135], [0.002746056765317917, -0.438955157995224, 2.7174789905548096, -2.8669846057891846, -2.0662550926208496, -2.8776097297668457, -1.717965841293335, 2.736999750137329], [0.06926119327545166, 0.7565699219703674, -0.3427668511867523, -2.0327067375183105, -0.5581039190292358, -0.7187480330467224, 0.7597314119338989, -0.5881956815719604], [-0.6985872983932495, -0.24639149010181427, -0.2998243570327759, -1.5191689729690552, 0.18637984991073608, -0.8415226340293884, -0.15080419182777405, 0.46794554591178894], [-1.9978094100952148, -0.8699174523353577, -1.8507566452026367, -1.7500940561294556, 1.0854305028915405, 0.6668702363967896, 1.355614423751831, -1.0917408466339111], [-2.0378925800323486, -2.3430278301239014, -4.301153182983398, 1.739829659461975, 0.5047968029975891, 3.347994327545166, 1.0389267206192017, -3.713536024093628], [-1.4188563823699951, -0.4244992733001709, -1.6424357891082764, -1.7676472663879395, 0.5214160084724426, 0.5811170339584351, 1.512885570526123, -1.4049421548843384], [-0.29988396167755127, 0.20900999009609222, -0.5358380675315857, -1.2245378494262695, -0.39297619462013245, -0.06651966273784637, 0.8361503481864929, -1.0352503061294556]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 11: Astra

I’ll continue the second scale’s fixed batch sequence.


```execute
{"networks":["source"],"inputs":"/work/probes/batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.30385398864746094, -0.416848361492157, 3.324394941329956, -3.083817481994629, -2.6324567794799805, -3.5751192569732666, -2.1370413303375244, 3.0743274688720703], [0.056296296417713165, -0.38635826110839844, 2.7268004417419434, -2.8867878913879395, -2.106956958770752, -2.9227073192596436, -1.7255449295043945, 2.7467613220214844], [1.837375283241272, 0.6791688203811646, 2.3486204147338867, -3.047114372253418, -2.952970504760742, -4.3684821128845215, -1.5328381061553955, 1.9914578199386597], [-0.32675373554229736, -1.0528895854949951, 1.1018929481506348, -0.5370783805847168, -0.2377856969833374, -1.7083606719970703, -0.6792282462120056, -0.33185577392578125], [-4.193857669830322, -2.430812358856201, -4.730595588684082, -1.7008569240570068, 2.785615921020508, 2.3859779834747314, 2.9664835929870605, -4.0251240730285645], [-1.9858620166778564, -1.5739623308181763, -4.318602561950684, 1.1431970596313477, 0.719316840171814, 2.698575258255005, 1.718430757522583, -4.41657018661499], [-0.6826440691947937, -0.36930051445961, 1.3039870262145996, -3.2261064052581787, -1.0145584344863892, -1.763565182685852, -0.7171871662139893, 2.12650465965271], [1.3582525253295898, 0.3730548322200775, 2.1788883209228516, -2.059617280960083, -2.610478639602661, -3.4992127418518066, -1.3137352466583252, 1.3941676616668701], [0.3153623640537262, -0.370734840631485, 3.2951478958129883, -3.0729243755340576, -2.6431970596313477, -3.569852352142334, -2.1231017112731934, 3.061835765838623], [0.04803241789340973, -0.3537229895591736, 2.7129862308502197, -2.9110708236694336, -2.1122210025787354, -2.941157102584839, -1.7286272048950195, 2.769521474838257], [2.824115514755249, 2.6693997383117676, 1.1972854137420654, -4.975815296173096, -2.835416316986084, -4.988802909851074, -0.5557388067245483, 1.5284414291381836], [-2.4654030799865723, -2.041114091873169, -3.4417686462402344, 0.8080589175224304, 1.7019253969192505, 1.7772891521453857, 0.976803719997406, -2.8489415645599365], [-1.3325613737106323, -0.4932500422000885, 0.2776692807674408, -2.7430996894836426, 0.04651189222931862, -1.0186375379562378, -0.14589041471481323, 1.3570045232772827], [-0.4618229866027832, 0.7810590267181396, -1.8445031642913818, -2.274770498275757, 0.30751097202301025, -0.5429103970527649, 1.6207928657531738, -1.999036431312561], [-1.1274548768997192, -0.4359162151813507, 0.06620461493730545, -2.5393548011779785, -0.25916051864624023, -0.6170209050178528, 0.25933894515037537, 0.7521715760231018], [2.304750680923462, 2.259222984313965, 1.1859161853790283, -4.080102920532227, -2.565436840057373, -4.134470462799072, -0.5486843585968018, 1.243591070175171]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 12: Astra

This pass finishes the second scale.


```execute
{"networks":["source"],"inputs":"/work/probes/batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.35436639189720154, -0.45164650678634644, 3.070772171020508, -2.778961658477783, -2.4864702224731445, -3.2707180976867676, -2.024672031402588, 2.8070013523101807], [0.06374915689229965, -0.4986993074417114, 2.7352354526519775, -2.8610012531280518, -2.105475902557373, -2.862277030944824, -1.797813892364502, 2.786447048187256], [4.355289459228516, 3.426583766937256, 1.0776499509811401, -6.493596076965332, -3.4344024658203125, -7.35581636428833, -0.5048519968986511, 1.6045267581939697], [-1.322923183441162, -1.845641851425171, -2.8206474781036377, 1.8113431930541992, 0.013162295334041119, 2.119023561477661, 0.9368802905082703, -3.955193519592285], [-3.4248974323272705, -1.5441482067108154, -2.8707852363586426, -2.7698750495910645, 1.927903175354004, 1.244384765625, 2.1444365978240967, -1.6840813159942627], [-1.4049333333969116, -0.7193505764007568, -3.702936887741089, -0.5747628808021545, 0.9216992855072021, 1.3789935111999512, 2.1108388900756836, -3.713618040084839], [4.355289459228516, 3.426583766937256, 1.0776500701904297, -6.49359655380249, -3.4344024658203125, -7.35581636428833, -0.5048520565032959, 1.6045267581939697], [3.889510154724121, 3.0369391441345215, 1.0890522003173828, -5.693583011627197, -3.225245952606201, -6.55288553237915, -0.5209935307502747, 1.403228521347046], [0.3147818148136139, -0.32950571179389954, 3.2779924869537354, -3.14462947845459, -2.6520729064941406, -3.592132568359375, -2.140721082687378, 3.1240952014923096], [0.08117850869894028, -0.3112233281135559, 2.7091734409332275, -2.8889551162719727, -2.142583131790161, -2.9547202587127686, -1.7254292964935303, 2.749647378921509], [0.1522642970085144, 0.8361226916313171, -0.2815040647983551, -2.0919880867004395, -0.6292809247970581, -0.8133121132850647, 0.7203372716903687, -0.535469651222229], [-2.635800838470459, -0.5143592357635498, -4.472653865814209, -2.1741793155670166, 2.1424403190612793, 0.7600492238998413, 2.8414533138275146, -3.8740897178649902], [-1.9036500453948975, -0.6688398122787476, -1.6375172138214111, -2.0304982662200928, 1.0742267370224, 0.308608740568161, 1.1786835193634033, -0.7204107642173767], [-1.2962031364440918, -0.9229129552841187, -3.2088704109191895, 0.9720249772071838, 0.9109286665916443, 1.0275460481643677, 1.2960054874420166, -4.099767208099365], [-1.3490538597106934, -0.34018218517303467, -1.5673456192016602, -1.8211921453475952, 0.4678071439266205, 0.49393630027770996, 1.4754822254180908, -1.3476674556732178], [-0.22636955976486206, 0.2827761471271515, -0.4320927560329437, -1.2462430000305176, -0.4701399505138397, -0.1456306278705597, 0.774450957775116, -0.9592155814170837]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 13: Astra

I’ll now test the fixed medium-scale portraits, which include more of the body.


```execute
{"networks":["source"],"inputs":"/work/probes/batch08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5431079864501953, -1.0788414478302002, 4.386305332183838, -2.7773795127868652, -3.2880289554595947, -4.607141971588135, -2.8075308799743652, 3.1929004192352295], [-0.13840347528457642, -0.8281370997428894, 3.60465145111084, -4.021515846252441, -2.386671781539917, -4.024867057800293, -2.5548553466796875, 4.238242149353027], [1.738610029220581, 0.6786301732063293, 0.8770996332168579, -2.411634922027588, -1.2133100032806396, -3.6627280712127686, -0.47362425923347473, 1.151799201965332], [-1.7605459690093994, -2.17724609375, -0.9535182118415833, 1.0143245458602905, 0.8130926489830017, 0.13938763737678528, -0.29647713899612427, -1.2166204452514648], [-4.095434665679932, -2.2040648460388184, -4.595528602600098, -1.8847068548202515, 3.3850150108337402, 1.2940869331359863, 2.567181348800659, -3.381441593170166], [-1.4435755014419556, -0.20431607961654663, -3.3507649898529053, -1.6699650287628174, 1.803439736366272, -0.36562150716781616, 2.115741014480591, -3.156904458999634], [-1.8646725416183472, -0.8187313079833984, -1.0175668001174927, -2.3328661918640137, 1.0136255025863647, -0.3712853789329529, 0.6880189776420593, 0.19133150577545166], [1.8719435930252075, 1.0244927406311035, 0.7767000198364258, -2.4534428119659424, -1.4845671653747559, -3.5708248615264893, -0.3342972695827484, 0.8343814611434937], [0.5811944007873535, -1.029987096786499, 4.423781871795654, -2.834561586380005, -3.3834569454193115, -4.691006660461426, -2.8531973361968994, 3.2631847858428955], [-0.05725627392530441, -0.8179577589035034, 3.7155158519744873, -4.026354789733887, -2.534782648086548, -4.146868705749512, -2.633578300476074, 4.264158248901367], [1.513260841369629, 1.6883059740066528, -0.23453274369239807, -3.500378131866455, -0.5502082705497742, -3.7132067680358887, 0.21993595361709595, 0.5681247115135193], [-1.8399567604064941, -3.4776077270507812, -2.150607109069824, 2.512174367904663, 1.0349485874176025, 0.5328583121299744, 0.6737164258956909, -4.738198280334473], [-1.5460247993469238, -1.020251989364624, 0.7172511219978333, -3.172895908355713, 0.347503662109375, -1.6901633739471436, -0.5909448862075806, 2.0089972019195557], [-1.5496907234191895, -0.31393563747406006, -3.7890491485595703, -1.5034677982330322, 1.9978538751602173, -0.25199204683303833, 2.259683609008789, -3.5843682289123535], [-2.6850266456604004, -1.4342966079711914, -2.9316515922546387, -1.4570308923721313, 2.0569238662719727, 0.7683197259902954, 1.7167270183563232, -1.947094202041626], [1.9263862371444702, 2.0077178478240967, -0.01964784413576126, -3.563246250152588, -1.0773810148239136, -3.853865623474121, 0.2103143334388733, 0.4345691204071045]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 14: Astra

I’ll continue the medium-scale variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5984022617340088, -0.9869563579559326, 4.3874831199646, -2.813455581665039, -3.408860683441162, -4.677507400512695, -2.842660903930664, 3.255197048187256], [-0.02469966933131218, -0.789653480052948, 3.728990077972412, -4.0398736000061035, -2.5787625312805176, -4.190047264099121, -2.6539463996887207, 4.273504257202148], [3.6617233753204346, 2.744507074356079, 0.33865880966186523, -5.354791641235352, -2.118941307067871, -6.555606365203857, -0.03076433390378952, 0.9643513560295105], [-2.280379056930542, -3.4646315574645996, -1.0187876224517822, 1.823707938194275, 1.0410069227218628, 0.18588529527187347, 0.08858457952737808, -3.3889269828796387], [-4.200538158416748, -2.1751887798309326, -5.071197509765625, -1.7960492372512817, 3.560856819152832, 1.3434697389602661, 2.7576048374176025, -3.8772518634796143], [-2.254117250442505, -1.8522632122039795, -4.743932723999023, 0.8990859985351562, 1.2946794033050537, 2.4965627193450928, 2.113011598587036, -4.698398113250732], [3.6617233753204346, 2.744507074356079, 0.33865880966186523, -5.354791641235352, -2.118941307067871, -6.555606365203857, -0.030764348804950714, 0.9643513560295105], [3.793335437774658, 3.1034159660339355, 0.4758063554763794, -5.570120811462402, -2.523564577102661, -6.49927282333374, -0.02999977394938469, 0.8551146388053894], [0.6118099093437195, -0.9453176259994507, 4.386600494384766, -2.896519422531128, -3.431351661682129, -4.695878982543945, -2.846296787261963, 3.3290655612945557], [-0.027226034551858902, -0.7738525867462158, 3.7040531635284424, -4.051662445068359, -2.5626096725463867, -4.164726257324219, -2.632327079772949, 4.272127628326416], [-1.1561534404754639, -0.22636941075325012, -2.6306118965148926, -1.112274408340454, 1.2350966930389404, 0.004150724969804287, 1.6850626468658447, -2.5241003036499023], [-1.2863720655441284, -1.5328062772750854, -0.6044029593467712, -0.010962773114442825, 0.74239182472229, -0.41496509313583374, -0.45637354254722595, -0.1768326610326767], [-2.423673391342163, -1.283036708831787, -2.4800853729248047, -1.612044334411621, 2.0163817405700684, 0.26500433683395386, 1.386151909828186, -1.488351583480835], [-2.107973337173462, -2.419501304626465, -4.163980007171631, 1.8692655563354492, 0.6739043593406677, 3.085435628890991, 0.8988070487976074, -3.53702449798584], [-2.52607798576355, -1.2964677810668945, -3.688340187072754, -1.1833916902542114, 2.177700996398926, 0.8248900175094604, 2.156982183456421, -3.0790464878082275], [-1.00345778465271, -0.3021843135356903, -2.4383795261383057, -0.6614531874656677, 0.9491122961044312, 0.22838814556598663, 1.520287275314331, -2.523674488067627]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate the next preconstructed medium-scale batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5902077555656433, -0.8857967853546143, 4.207071781158447, -2.7896993160247803, -3.292914867401123, -4.514618396759033, -2.7051355838775635, 3.1949944496154785], [-0.0516548752784729, -0.7498643398284912, 3.626492977142334, -4.052345275878906, -2.4799704551696777, -4.093983173370361, -2.569831371307373, 4.246786117553711], [1.834704041481018, 0.9065462946891785, 0.8120639324188232, -2.684521198272705, -1.244605541229248, -3.8114914894104004, -0.4173413813114166, 1.1522043943405151], [-2.2932393550872803, -2.7896721363067627, -2.9283528327941895, 0.7694244980812073, 3.402236223220825, -0.7056720852851868, 0.7198664546012878, -4.355799198150635], [-4.104883193969727, -2.160108804702759, -4.566866874694824, -2.0639190673828125, 3.4318501949310303, 1.130499005317688, 2.5558037757873535, -3.196753978729248], [-2.590031385421753, -1.5344879627227783, -5.599758148193359, 0.4495125412940979, 2.055859088897705, 2.023822784423828, 2.6788158416748047, -5.709175109863281], [-1.9434609413146973, -0.8041790127754211, -1.1835103034973145, -2.452650547027588, 1.114129662513733, -0.33640578389167786, 0.8124850392341614, 0.07635103166103363], [1.9773266315460205, 1.196384072303772, 0.7351763844490051, -2.645040273666382, -1.5383548736572266, -3.7244155406951904, -0.29414308071136475, 0.8117002844810486], [0.616508424282074, -0.8593816757202148, 4.232209205627441, -2.805258274078369, -3.369096279144287, -4.574357509613037, -2.749723434448242, 3.2305572032928467], [0.003894917666912079, -0.7176218628883362, 3.641735553741455, -3.992331027984619, -2.5433359146118164, -4.122777462005615, -2.5837247371673584, 4.19145393371582], [1.509497046470642, 1.773384690284729, -0.2347905933856964, -3.60530161857605, -0.5973321795463562, -3.6994221210479736, 0.23158124089241028, 0.5955439805984497], [-1.875259280204773, -2.406412124633789, -0.9746253490447998, 1.2319484949111938, 0.8628439903259277, 0.1755395233631134, -0.27411961555480957, -1.5301949977874756], [-1.6321823596954346, -1.0849934816360474, 0.6370247006416321, -3.120736598968506, 0.4474523365497589, -1.613165259361267, -0.556973397731781, 1.933616280555725], [-1.3968801498413086, -0.12873418629169464, -3.3512613773345947, -1.7263741493225098, 1.737426996231079, -0.3846209645271301, 2.14650297164917, -3.1794593334198], [-2.720235824584961, -1.4301276206970215, -2.939530611038208, -1.5338318347930908, 2.0780744552612305, 0.7526522278785706, 1.730986475944519, -1.9125912189483643], [1.8684672117233276, 1.9939894676208496, -0.036941371858119965, -3.520808696746826, -1.0594948530197144, -3.7632789611816406, 0.2236669659614563, 0.39142924547195435]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 16: Astra

I’ll finish this scale, then summarize the measurements collected so far.


```execute
{"networks":["source"],"inputs":"/work/probes/batch11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6959693431854248, -0.7411336302757263, 4.001066207885742, -2.7531824111938477, -3.3409926891326904, -4.330718994140625, -2.6394991874694824, 3.139131546020508], [0.20115110278129578, -0.627177357673645, 3.707651138305664, -4.04358434677124, -2.745000123977661, -4.201156139373779, -2.622915744781494, 4.189452648162842], [3.530284881591797, 2.6354095935821533, 0.3199321925640106, -5.171639442443848, -2.0105888843536377, -6.355711460113525, -0.026403959840536118, 0.9475284814834595], [-1.8450653553009033, -3.571366310119629, -2.1089487075805664, 2.5365402698516846, 1.0539263486862183, 0.46074819564819336, 0.6573120951652527, -4.759598731994629], [-4.222961902618408, -2.1708438396453857, -4.923524379730225, -2.079806327819824, 3.6402406692504883, 1.1080745458602905, 2.6941399574279785, -3.4968671798706055], [-1.977503776550293, -1.917733073234558, -4.019573211669922, 0.8657439351081848, 1.266329288482666, 2.178466558456421, 1.5425387620925903, -3.7153897285461426], [3.530284881591797, 2.635409355163574, 0.3199321925640106, -5.171639442443848, -2.0105888843536377, -6.355711460113525, -0.02640397846698761, 0.9475284814834595], [3.7754313945770264, 3.120605945587158, 0.4566164016723633, -5.585920333862305, -2.499505043029785, -6.49011754989624, -0.01578180491924286, 0.8523432612419128], [0.6023372411727905, -0.7379786372184753, 4.036228656768799, -2.8279287815093994, -3.2389585971832275, -4.411407470703125, -2.6246743202209473, 3.2206027507781982], [-0.0027596354484558105, -0.6435306072235107, 3.5529839992523193, -4.043084621429443, -2.4991185665130615, -4.081109523773193, -2.520056962966919, 4.196719169616699], [-1.1124733686447144, -0.16125759482383728, -2.681872844696045, -1.1217750310897827, 1.1921610832214355, 0.0007139984518289566, 1.729715347290039, -2.6490285396575928], [-1.8546688556671143, -0.2166014313697815, -3.0209593772888184, -2.400615692138672, 2.2682342529296875, -0.9992079138755798, 1.6195284128189087, -1.8781523704528809], [-2.5437862873077393, -1.4040839672088623, -2.4939165115356445, -1.631521463394165, 2.032691478729248, 0.3988593518733978, 1.405346393585205, -1.4666740894317627], [-0.9216253161430359, -2.267392635345459, -2.8764607906341553, 1.0305562019348145, 2.149864435195923, -1.2663836479187012, 0.9233583807945251, -4.295041084289551], [-2.4486021995544434, -1.2096785306930542, -3.6990370750427246, -1.1806063652038574, 2.133391857147217, 0.7881964445114136, 2.18247127532959, -3.149014949798584], [-0.9643116593360901, -0.24032704532146454, -2.442056655883789, -0.7023799419403076, 0.9067423939704895, 0.2090829610824585, 1.5418462753295898, -2.556901454925537]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 17: Astra

I’ll summarize the saved outputs by breed and rendering setting, and separately compare relevant weight directions. Neither calculation will fit a model to the probe results.


```python
# WHY: Descriptively summarize EXECUTE outputs and compute weight-only contrasts, without fitting or running a network.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
meta=json.load(open("/work/probes/meta.json"))
outs=[]
for p in range(1,13):
    d=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved output keys",d.files)
    k=next(k for k in d.files if "outputs" in k)
    outs.append(d[k])
L=np.concatenate(outs).reshape(3,8,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities, rows = listed breeds:\n",P.mean(axis=(0,1)))
print("Mean logits:\n",L.mean(axis=(0,1)))
for s in range(3):
    print("setting",s,"mean probabilities\n",P[s].mean(axis=0))
print("Birman minus Siamese, per paired rendering, in logit contrast (unit 0 - unit 1):")
D=L[:,:,2,0]-L[:,:,2,1]-L[:,:,7,0]+L[:,:,7,1]
print(D, "mean",D.mean())
F=np.array(W["fc2_w"])
for name,M in [("fc2",F),("head_product",F@W["fc1_w"])]:
    print(name)
    for a,b in [(0,1),(2,7),(3,5),(4,6)]:
        d=M[a]-M[b]
        print("direction",a,b,"norm",np.linalg.norm(d),
              "dot with units centered",np.round((M-M.mean(axis=0))@d,4))
    print("normalized contrast alignment (0-1 versus 2-7)",
          np.dot(M[0]-M[1],M[2]-M[7])/
          (np.linalg.norm(M[0]-M[1])*np.linalg.norm(M[2]-M[7])))
np.savez("/work/probes/summary12.npz",logits=L,probabilities=P)
```

> **Reviewer note on this step (code): allowed.** Descriptive statistics of EXECUTE outputs plus weight-only contrasts.

**Test harness** (ran the program)

~~~~text
saved output keys ['source__outputs']
Mean probabilities, rows = listed breeds:
 [[0.019 0.007 0.616 0.001 0.001 0.    0.001 0.355]
 [0.015 0.009 0.409 0.001 0.002 0.001 0.002 0.561]
 [0.315 0.186 0.134 0.007 0.069 0.022 0.102 0.165]
 [0.024 0.021 0.081 0.22  0.216 0.208 0.141 0.089]
 [0.009 0.021 0.043 0.009 0.404 0.12  0.255 0.139]
 [0.02  0.045 0.006 0.095 0.191 0.296 0.341 0.006]
 [0.173 0.082 0.067 0.008 0.196 0.073 0.201 0.2  ]
 [0.303 0.171 0.173 0.013 0.066 0.034 0.095 0.144]]
Mean logits:
 [[ 0.377 -0.682  3.94  -3.077 -3.091 -4.199 -2.668  3.37 ]
 [ 0.047 -0.578  3.595 -3.767 -2.685 -3.949 -2.578  3.911]
 [ 1.578  1.206  0.543 -3.53  -1.416 -3.846 -0.336  0.958]
 [-1.651 -1.847 -1.786  0.445  0.696  0.489  0.32  -2.126]
 [-2.96  -1.598 -2.799 -1.868  2.018  0.697  1.519 -1.787]
 [-1.558 -0.961 -3.42  -0.146  0.967  1.156  1.576 -3.369]
 [-0.42   0.024 -0.629 -3.104 -0.112 -1.882  0.388  0.303]
 [ 1.467  0.942  0.746 -3.036 -1.521 -3.534 -0.475  0.8  ]]
setting 0 mean probabilities
 [[0.01  0.004 0.583 0.    0.    0.    0.    0.402]
 [0.006 0.003 0.41  0.    0.    0.    0.    0.581]
 [0.233 0.095 0.19  0.006 0.101 0.028 0.076 0.27 ]
 [0.028 0.017 0.143 0.166 0.092 0.251 0.107 0.195]
 [0.008 0.017 0.047 0.012 0.421 0.143 0.199 0.151]
 [0.022 0.03  0.01  0.121 0.161 0.344 0.299 0.012]
 [0.156 0.045 0.068 0.005 0.19  0.068 0.165 0.303]
 [0.214 0.047 0.283 0.012 0.103 0.039 0.05  0.252]]
setting 1 mean probabilities
 [[0.028 0.013 0.548 0.001 0.002 0.001 0.003 0.405]
 [0.032 0.02  0.461 0.002 0.004 0.002 0.006 0.473]
 [0.365 0.245 0.151 0.005 0.018 0.015 0.074 0.128]
 [0.029 0.03  0.071 0.145 0.195 0.286 0.197 0.047]
 [0.012 0.033 0.04  0.008 0.298 0.155 0.343 0.111]
 [0.027 0.084 0.005 0.079 0.125 0.299 0.376 0.004]
 [0.194 0.115 0.116 0.008 0.078 0.068 0.174 0.247]
 [0.329 0.218 0.181 0.012 0.025 0.032 0.09  0.114]]
setting 2 mean probabilities
 [[0.019 0.004 0.718 0.001 0.    0.    0.001 0.257]
 [0.009 0.004 0.355 0.    0.001 0.    0.001 0.63 ]
 [0.348 0.217 0.061 0.009 0.088 0.023 0.156 0.098]
 [0.015 0.015 0.028 0.349 0.36  0.087 0.118 0.026]
 [0.006 0.013 0.043 0.006 0.493 0.063 0.222 0.154]
 [0.011 0.022 0.001 0.085 0.289 0.243 0.348 0.001]
 [0.169 0.087 0.018 0.01  0.319 0.082 0.265 0.051]
 [0.366 0.248 0.056 0.014 0.071 0.031 0.146 0.068]]
Birman minus Siamese, per paired rendering, in logit contrast (unit 0 - unit 1):
[[-0.467 -0.732 -0.456 -0.361 -0.443 -0.55  -0.744 -0.4  ]
 [ 0.185 -0.012  0.172 -0.178  0.173  0.109  0.076 -0.175]
 [ 0.213 -0.094  0.227 -0.229  0.147 -0.138  0.24  -0.227]] mean -0.15269305308659872
fc2
direction 0 1 norm 0.9012074246336469 dot with units centered [ 0.344 -0.468  0.055  0.113  0.021 -0.042 -0.072  0.05 ]
direction 2 7 norm 0.7948695875526122 dot with units centered [ 0.061  0.056  0.261  0.082 -0.073 -0.017  0.    -0.371]
direction 3 5 norm 0.8706330305717674 dot with units centered [ 0.072 -0.082  0.121  0.359 -0.002 -0.399 -0.093  0.022]
direction 4 6 norm 0.8634087195750365 dot with units cent
... [767 more characters in messages.jsonl]
~~~~

### Step 18: Astra

The hound probes consistently favor 2 and 7. The cat probes are less decisive, so I’ll continue with the fixed smaller-scale portraits.


```execute
{"networks":["source"],"inputs":"/work/probes/batch12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2760705053806305, -1.1441572904586792, 4.837027072906494, -2.9441957473754883, -3.858806848526001, -4.821021556854248, -3.296910047531128, 3.6200859546661377], [-0.2806066870689392, -0.756415843963623, 3.4521827697753906, -2.9433634281158447, -2.536909341812134, -3.638507127761841, -2.4873650074005127, 3.406669855117798], [-0.29678720235824585, -1.228871464729309, 1.4011892080307007, 0.5320242047309875, -1.215315818786621, -1.518802523612976, -1.135686993598938, 0.3063642978668213], [-2.4130642414093018, -2.671236038208008, -1.8074345588684082, 3.0859615802764893, -0.6191750764846802, 1.8829736709594727, -0.7553820013999939, -1.7815186977386475], [-3.718696117401123, -2.3003783226013184, -4.397430896759033, -0.2772041857242584, 2.7466392517089844, 2.073935031890869, 1.923235535621643, -3.612429618835449], [-2.539461851119995, -1.3194081783294678, -4.710376739501953, 0.26828259229660034, 1.5976946353912354, 2.1150927543640137, 2.2945432662963867, -4.904051780700684], [-1.1386529207229614, -0.9616820812225342, 0.41405734419822693, -0.5077515244483948, -0.04429413750767708, -0.7042820453643799, -0.6047905087471008, 0.677710771560669], [-0.6024864315986633, -1.1813327074050903, 0.4982953667640686, 1.3244749307632446, -0.9803014397621155, -0.47647953033447266, -0.5694537162780762, -0.5712956786155701], [0.18814346194267273, -1.2473396062850952, 5.026886940002441, -2.9960954189300537, -3.8240134716033936, -4.98462438583374, -3.4096827507019043, 3.68230938911438], [-0.39539796113967896, -0.7907307744026184, 3.6245408058166504, -3.143037796020508, -2.5012810230255127, -3.8292548656463623, -2.635810136795044, 3.5886905193328857], [-0.5660118460655212, -0.34238728880882263, 0.003469131886959076, -0.3144429326057434, 0.2647956907749176, -0.8691191673278809, -0.30110958218574524, 0.19014449417591095], [-0.7998042106628418, -5.470092296600342, 0.22904318571090698, 4.209197998046875, -0.9369017481803894, -1.9613219499588013, -0.9283286929130554, -3.16623592376709], [-2.2022290229797363, -1.0018906593322754, -0.635795533657074, -0.9266446232795715, 0.6278238296508789, -0.048584938049316406, -0.01915452629327774, 0.22478707134723663], [-2.600574254989624, -1.0420821905136108, -5.151684761047363, -0.16779141128063202, 1.6261788606643677, 2.014468193054199, 2.649407148361206, -5.339163780212402], [-2.3002941608428955, -1.4286226034164429, -2.2353644371032715, -0.024257313460111618, 1.471511721611023, 1.1128239631652832, 0.819642186164856, -1.7148493528366089], [-0.6799451112747192, -0.5747638940811157, -0.22425097227096558, 0.5923506617546082, -0.021712105721235275, -0.22006770968437195, -0.11265430599451065, -0.5070114135742188]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate the next fixed variants at this scale.


```execute
{"networks":["source"],"inputs":"/work/probes/batch13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2397940456867218, -1.1802788972854614, 4.993720054626465, -3.0760512351989746, -3.883586883544922, -4.979931831359863, -3.412687063217163, 3.7548012733459473], [-0.30827000737190247, -0.746787428855896, 3.657618761062622, -3.2338132858276367, -2.606489658355713, -3.8782572746276855, -2.6720476150512695, 3.654731512069702], [0.22441571950912476, -0.8482418060302734, 0.6078391671180725, 0.2431948333978653, -0.5270213484764099, -1.8049771785736084, -0.7185071706771851, 0.16726410388946533], [-1.7885133028030396, -4.229991436004639, 1.3500323295593262, 3.6768667697906494, -1.9661558866500854, -1.146185278892517, -1.7882401943206787, -1.5262181758880615], [-4.066625595092773, -2.5242228507995605, -4.780731678009033, -0.046520501375198364, 3.1003291606903076, 2.218003511428833, 1.8844623565673828, -3.9817922115325928], [-1.9389147758483887, -2.053591251373291, -3.735680341720581, 2.108394145965576, -0.1310759335756302, 3.3332152366638184, 0.5907341241836548, -3.3826351165771484], [0.22441568970680237, -0.8482417464256287, 0.6078391671180725, 0.24319474399089813, -0.5270213484764099, -1.8049771785736084, -0.7185071706771851, 0.1672641485929489], [0.27213969826698303, -0.5762664675712585, 0.31296825408935547, 0.429196298122406, -0.7139691710472107, -1.3969024419784546, -0.4318164885044098, -0.2243122011423111], [0.15438947081565857, -1.1501686573028564, 4.953420639038086, -2.9821994304656982, -3.8111894130706787, -4.973682880401611, -3.3865034580230713, 3.7060279846191406], [-0.4210975170135498, -0.7325754165649414, 3.6236331462860107, -3.191723346710205, -2.5009281635284424, -3.8905365467071533, -2.6698310375213623, 3.651355504989624], [-2.4101383686065674, -1.7445838451385498, -2.8862404823303223, 1.5766055583953857, 0.9995351433753967, 1.8983643054962158, 0.7493574023246765, -2.8471665382385254], [-2.529996871948242, -2.6172688007354736, -2.8093979358673096, 2.8970534801483154, 0.14967797696590424, 2.508375406265259, -0.3700513541698456, -2.2382075786590576], [-3.126335382461548, -2.031528949737549, -3.443124771118164, 0.505465567111969, 2.089465618133545, 1.7524176836013794, 1.1109929084777832, -2.8180348873138428], [-2.3626413345336914, -2.708284854888916, -3.872959613800049, 2.9345874786376953, 0.041839126497507095, 3.637469530105591, 0.13482263684272766, -3.1968581676483154], [-2.8969552516937256, -1.9460307359695435, -3.686206817626953, 0.93581622838974, 1.7921127080917358, 2.03324294090271, 1.271639108657837, -3.4585256576538086], [-2.376173734664917, -1.8702375888824463, -3.140483856201172, 1.8694138526916504, 0.6926011443138123, 2.3044679164886475, 0.7644830942153931, -3.0164437294006348]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 20: Astra

I’ll continue the fixed sequence; these smaller portraits also test sensitivity to framing.


```execute
{"networks":["source"],"inputs":"/work/probes/batch14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.25226348638534546, -1.1298890113830566, 4.8156609535217285, -2.8666038513183594, -3.8830695152282715, -4.783388137817383, -3.247480869293213, 3.5584990978240967], [-0.28819262981414795, -0.7806330323219299, 3.5331268310546875, -3.0056278705596924, -2.583343744277954, -3.7315735816955566, -2.5550146102905273, 3.4952688217163086], [-0.3714321255683899, -1.2569448947906494, 1.244214653968811, 0.6828115582466125, -1.1394938230514526, -1.3549346923828125, -1.0483925342559814, 0.17481909692287445], [-1.1892249584197998, -3.146923065185547, -1.6222747564315796, 3.0479111671447754, 0.3962956666946411, -0.08840028196573257, 0.12797880172729492, -3.489619255065918], [-4.047301769256592, -2.477173328399658, -5.029804706573486, -0.2323218286037445, 2.9689533710479736, 2.4115610122680664, 2.258396863937378, -4.303633689880371], [-1.9821546077728271, -1.9978795051574707, -3.647538900375366, 2.190973997116089, -0.044893328100442886, 3.0904321670532227, 0.6118065714836121, -3.387253522872925], [-1.1958345174789429, -1.0225639343261719, 0.29794207215309143, -0.43309155106544495, 0.05624615028500557, -0.626095712184906, -0.5660542249679565, 0.6092150807380676], [-0.6177089214324951, -1.2809571027755737, 0.5592177510261536, 1.382044792175293, -1.0339736938476562, -0.5515959858894348, -0.626763105392456, -0.5524051189422607], [0.17540138959884644, -1.1195553541183472, 4.836160659790039, -3.0983901023864746, -3.7347099781036377, -4.828743934631348, -3.2956576347351074, 3.7410285472869873], [-0.45395439863204956, -0.7568531036376953, 3.4973583221435547, -3.2686595916748047, -2.425558090209961, -3.6740894317626953, -2.5558784008026123, 3.6898303031921387], [-0.11101500689983368, -0.00615318538621068, 0.5275571346282959, -0.7082100510597229, -0.31058353185653687, -1.494818091392517, -0.5541772246360779, 0.7010204195976257], [-2.3952865600585938, -2.8472657203674316, -0.9261690378189087, 2.9430198669433594, -0.8340254426002502, 1.0250494480133057, -1.1464935541152954, -1.2761942148208618], [-2.1837472915649414, -0.985313892364502, -0.6324067711830139, -1.2135225534439087, 0.7362403273582458, -0.07399055361747742, 0.06666728109121323, 0.21115083992481232], [-2.4522581100463867, -1.030505657196045, -4.641265869140625, -0.13127194344997406, 1.54984712600708, 1.8441683053970337, 2.422703266143799, -4.851076602935791], [-2.051234006881714, -1.164351224899292, -1.7970075607299805, -0.13401103019714355, 1.1102131605148315, 0.8754616975784302, 0.6817435622215271, -1.28286874294281], [-0.3009830713272095, -0.24903987348079681, 0.07863914221525192, 0.348163366317749, -0.4079727232456207, -0.6849761009216309, -0.17555886507034302, -0.22715170681476593]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 21: Astra

This pass finishes the fourth rendering setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2417670488357544, -1.1903305053710938, 5.169004917144775, -3.466580390930176, -4.006732940673828, -5.149722576141357, -3.655362844467163, 4.185496807098389], [-0.2904287874698639, -0.9092205762863159, 4.114566802978516, -3.883892774581909, -2.874990940093994, -4.405227184295654, -3.1627135276794434, 4.376420497894287], [0.36052876710891724, -0.5738666653633118, 0.7541719675064087, -0.4915013909339905, -0.4063115417957306, -2.3068387508392334, -0.9378235936164856, 0.8135351538658142], [-0.5494666695594788, -5.285027503967285, 0.22694697976112366, 3.939815044403076, -0.9646850824356079, -2.1604230403900146, -0.9448980689048767, -2.9309804439544678], [-3.7735884189605713, -2.1224708557128906, -4.569741249084473, -0.23629185557365417, 3.2024569511413574, 1.646131992340088, 1.7724181413650513, -3.7969417572021484], [-2.369738817214966, -2.3794898986816406, -4.550694942474365, 2.308246374130249, 0.43444496393203735, 3.6443066596984863, 0.8538385033607483, -4.074391841888428], [0.3605287969112396, -0.5738667249679565, 0.7541720271110535, -0.49150142073631287, -0.4063115119934082, -2.3068387508392334, -0.9378235936164856, 0.8135351538658142], [0.4022289514541626, -0.5060732960700989, 0.4450875520706177, 0.06237729266285896, -0.6468331217765808, -1.8569715023040771, -0.5797538757324219, 0.1494346708059311], [0.22653231024742126, -1.0458623170852661, 4.848902225494385, -3.187333822250366, -3.8410332202911377, -4.873436450958252, -3.325777769088745, 3.8387231826782227], [-0.3830239176750183, -0.7506210803985596, 3.5634427070617676, -3.274064540863037, -2.565553903579712, -3.7373244762420654, -2.5931341648101807, 3.7182836532592773], [-2.279775619506836, -1.6890943050384521, -2.905961275100708, 1.5600612163543701, 0.8481612801551819, 1.9960153102874756, 0.8346534371376038, -2.826125383377075], [-3.166294813156128, -1.8440368175506592, -4.949508190155029, 0.5679730772972107, 2.2649025917053223, 2.194058656692505, 1.916517734527588, -4.38853645324707], [-3.000305652618408, -1.8833118677139282, -3.5017879009246826, 0.27457889914512634, 1.9060527086257935, 1.7950444221496582, 1.338308572769165, -2.8586883544921875], [-1.1758086681365967, -3.0858113765716553, -1.518324851989746, 3.4262146949768066, 0.06732797622680664, 0.1411254107952118, -0.1383858025074005, -2.982917308807373], [-2.7539355754852295, -1.7822189331054688, -3.71303129196167, 0.8096489310264587, 1.593781590461731, 2.092163562774658, 1.4283592700958252, -3.411646842956543], [-2.235285520553589, -1.7775800228118896, -3.1614556312561035, 1.7650578022003174, 0.5813842415809631, 2.352123975753784, 0.8606199622154236, -3.0478107929229736]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 22: Astra

I’ll continue with the preconstructed wider-framing setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.41783925890922546, -0.7837322354316711, 3.8230702877044678, -3.9679274559020996, -2.6061689853668213, -4.125934600830078, -3.0008270740509033, 4.443222999572754], [-0.7916850447654724, -0.7530226111412048, 3.1248795986175537, -4.319334506988525, -1.8743631839752197, -3.761855363845825, -2.719663381576538, 4.613968372344971], [-0.40472137928009033, 0.0010373787954449654, 0.7158005833625793, -1.6326552629470825, -0.3224312365055084, -1.6300687789916992, -0.8415704369544983, 1.6333225965499878], [-1.6115585565567017, -2.2988369464874268, 0.04801369458436966, 1.5519620180130005, -1.1463992595672607, 0.3284037113189697, -1.4215413331985474, 0.06944412738084793], [-3.0343263149261475, -1.5400334596633911, -3.5145695209503174, -0.9015150666236877, 2.2936854362487793, 1.2829465866088867, 1.7337007522583008, -2.6158831119537354], [-2.5538220405578613, -1.0000770092010498, -4.2758378982543945, -0.6363347172737122, 2.075890302658081, 1.1706626415252686, 2.13976788520813, -3.7758378982543945], [-1.685470461845398, -0.6990881562232971, -0.5703249573707581, -1.475515604019165, 0.9853881001472473, -0.519206166267395, -0.11488748341798782, 0.7741516828536987], [-0.47337427735328674, -0.15108226239681244, 0.5781668424606323, -1.0880624055862427, -0.10982410609722137, -1.3725714683532715, -0.7519859075546265, 1.1965582370758057], [-0.3899235129356384, -0.7881721258163452, 3.8857641220092773, -4.081268310546875, -2.653156280517578, -4.2002763748168945, -3.0578572750091553, 4.5586724281311035], [-0.7298639416694641, -0.7761085629463196, 3.2341482639312744, -4.3885016441345215, -1.9446324110031128, -3.868776321411133, -2.795241355895996, 4.693032264709473], [-0.7095674872398376, 0.22234949469566345, -0.18830515444278717, -2.456575632095337, 0.41275930404663086, -1.5662951469421387, -0.22158882021903992, 1.3844205141067505], [-0.5863277912139893, -2.9882352352142334, -0.21230491995811462, 2.7203991413116455, -1.060819149017334, -0.40927478671073914, -0.4900718033313751, -2.037519693374634], [-1.9597194194793701, -0.7104805707931519, -0.6147432923316956, -1.7518317699432373, 0.8018973469734192, -0.3129752576351166, 0.08329074829816818, 0.6413576006889343], [-2.7407190799713135, -1.158204197883606, -4.852152347564697, -0.4017837643623352, 2.1231632232666016, 1.5223032236099243, 2.43654203414917, -4.444070339202881], [-2.371999979019165, -0.9609955549240112, -2.063492774963379, -1.5060780048370361, 1.7568719387054443, 0.2543485462665558, 0.8895737528800964, -0.6289166212081909], [-0.5618000626564026, 0.2445986568927765, -0.448058158159256, -1.738410472869873, 0.5686339735984802, -1.3391897678375244, -0.07293615490198135, 0.7416725158691406]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate the next wider-framing batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3537665009498596, -0.7875350117683411, 3.8665385246276855, -4.097877025604248, -2.6454272270202637, -4.211575031280518, -3.0510332584381104, 4.557296276092529], [-0.7241182327270508, -0.7704909443855286, 3.140437364578247, -4.3758745193481445, -1.8678267002105713, -3.8160157203674316, -2.738814353942871, 4.663047790527344], [0.00394853949546814, 0.5587353110313416, -0.1347726285457611, -1.7831076383590698, 0.18768469989299774, -1.742374062538147, -0.2615146040916443, 1.011337399482727], [-1.2075042724609375, -2.3253986835479736, 1.1434266567230225, 1.5425728559494019, -1.6827285289764404, -0.6140447854995728, -1.4981402158737183, -0.03790231794118881], [-2.805140972137451, -1.2541375160217285, -2.825767993927002, -1.4318116903305054, 2.0751731395721436, 0.7634585499763489, 1.4479774236679077, -1.6092039346694946], [-1.2878600358963013, -1.2804726362228394, -2.3452322483062744, 1.0115411281585693, -0.11767815798521042, 2.0250492095947266, 0.3942357897758484, -1.861255168914795], [0.00394853949546814, 0.5587353110313416, -0.1347726434469223, -1.7831076383590698, 0.18768469989299774, -1.742374062538147, -0.2615146040916443, 1.0113375186920166], [0.1600012481212616, 0.5312601923942566, -0.17527396976947784, -1.2824468612670898, 0.10229549556970596, -1.5472127199172974, -0.19390162825584412, 0.5806912779808044], [-0.36235511302948, -0.7159116864204407, 3.791788101196289, -4.040421962738037, -2.635258197784424, -4.135972023010254, -2.9755020141601562, 4.4795050621032715], [-0.7246043682098389, -0.7396022081375122, 3.2014362812042236, -4.425072193145752, -1.9678140878677368, -3.8618526458740234, -2.768281936645508, 4.7111992835998535], [-1.8973274230957031, -0.49851489067077637, -2.145118236541748, -1.25084388256073, 1.3587207794189453, 0.1458534300327301, 1.021119475364685, -0.894858717918396], [-1.8310558795928955, -2.2018990516662598, -1.8199636936187744, 2.1534924507141113, -0.3264530599117279, 1.9427738189697266, -0.4689488708972931, -1.4016565084457397], [-2.4648168087005615, -1.1383836269378662, -3.2567625045776367, -0.48063206672668457, 1.6659871339797974, 1.169037938117981, 1.544736623764038, -2.3812825679779053], [-1.3902947902679443, -1.8854148387908936, -1.723989486694336, 1.84676194190979, -0.6921262145042419, 2.052387237548828, -0.36894816160202026, -1.300021767616272], [-2.6440064907073975, -1.1247146129608154, -3.298400402069092, -0.9479653239250183, 2.1415443420410156, 0.7448104023933411, 1.500068187713623, -2.0691988468170166], [-1.883384346961975, -0.7820304036140442, -2.2616961002349854, -0.6672869324684143, 1.3800443410873413, 0.43130412697792053, 0.9459376931190491, -1.0870616436004639]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 24: Astra

I’ll continue the same fixed setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.383543461561203, -0.7386773228645325, 3.8688576221466064, -4.210400581359863, -2.659853458404541, -4.2310943603515625, -3.0582141876220703, 4.652569770812988], [-0.7032943367958069, -0.7231839299201965, 3.1917073726654053, -4.49186372756958, -1.9479740858078003, -3.9067158699035645, -2.7858994007110596, 4.765969276428223], [-0.3410942554473877, 0.10950688272714615, 0.7717961072921753, -2.026698350906372, -0.41146424412727356, -1.8644864559173584, -0.9034268260002136, 1.9224348068237305], [-0.16886404156684875, -1.8814767599105835, 0.4901312589645386, 1.4274235963821411, -0.9099573493003845, -1.5696728229522705, -0.8804154992103577, -0.780403196811676], [-3.1442160606384277, -1.6423805952072144, -3.5189425945281982, -1.0111713409423828, 2.273223400115967, 1.3781429529190063, 1.7906098365783691, -2.5271875858306885], [-0.6452527046203613, -0.7671123743057251, -1.018401026725769, 0.6416454315185547, -0.8932846188545227, 1.1960639953613281, -0.19566604495048523, -0.7253929376602173], [-1.5566737651824951, -0.5511431694030762, -0.4471665620803833, -1.8384628295898438, 0.8620786666870117, -0.7838391065597534, -0.178629070520401, 1.0818638801574707], [-0.2989276051521301, 0.04357663542032242, 0.5822541117668152, -1.2839382886886597, -0.24503086507320404, -1.5155842304229736, -0.7176908254623413, 1.2963029146194458], [-0.4262063503265381, -0.710408091545105, 3.785104990005493, -4.179123401641846, -2.5606772899627686, -4.139891147613525, -2.9705514907836914, 4.581972599029541], [-0.7449045777320862, -0.7420859336853027, 3.1645944118499756, -4.410030364990234, -1.8733574151992798, -3.818641424179077, -2.730003833770752, 4.668593406677246], [-0.7483885288238525, 0.2888771891593933, -0.38543403148651123, -2.3732051849365234, 0.5126520395278931, -1.4433956146240234, -0.05928485095500946, 1.1028364896774292], [-1.488793969154358, -2.181429386138916, 0.30487149953842163, 1.2412029504776, -1.1426361799240112, 0.025592880323529243, -1.4892868995666504, 0.33714282512664795], [-1.9224138259887695, -0.6150709986686707, -0.7371425628662109, -1.7013684511184692, 0.7903915047645569, -0.23907321691513062, 0.21018177270889282, 0.4358615279197693], [-2.6407594680786133, -1.0134135484695435, -4.575313091278076, -0.6796528697013855, 2.051480531692505, 1.3556190729141235, 2.3983216285705566, -4.225926399230957], [-2.4043617248535156, -0.9914259910583496, -2.2259583473205566, -1.4097464084625244, 1.8191527128219604, 0.36438485980033875, 1.0038942098617554, -0.8633987903594971], [-0.7028826475143433, 0.18107645213603973, -0.6713203191757202, -1.5764827728271484, 0.6994629502296448, -1.1098405122756958, 0.06400739401578903, 0.44909343123435974]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 25: Astra

This pass completes the wider-framing variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3935869336128235, -0.7963652014732361, 3.8049771785736084, -4.273256301879883, -2.534944534301758, -4.148524284362793, -3.0496342182159424, 4.694520950317383], [-0.6559270620346069, -0.7985448837280273, 3.1759684085845947, -4.495670318603516, -1.836525321006775, -3.844773769378662, -2.7711119651794434, 4.767629623413086], [0.07452114671468735, 0.5865098834037781, -0.024188783019781113, -1.7060223817825317, 0.04959621652960777, -1.7375750541687012, -0.30055439472198486, 0.9870609641075134], [-0.5998580455780029, -2.9780662059783936, -0.2744050920009613, 2.7787039279937744, -1.0973842144012451, -0.3130878806114197, -0.46780288219451904, -2.086702585220337], [-2.650811195373535, -1.1712620258331299, -3.405758857727051, -0.8701108694076538, 1.9746525287628174, 1.1014796495437622, 1.7532932758331299, -2.6550087928771973], [-2.191714286804199, -2.0171189308166504, -4.068704605102539, 1.593741774559021, 0.7793192863464355, 2.8704488277435303, 1.147489070892334, -3.6421122550964355], [0.07452114671468735, 0.5865099430084229, -0.024188783019781113, -1.7060223817825317, 0.049596209079027176, -1.7375750541687012, -0.30055442452430725, 0.9870609641075134], [0.19809672236442566, 0.479739785194397, -0.062384430319070816, -1.1946018934249878, 0.02314549684524536, -1.562476634979248, -0.247551828622818, 0.6014105081558228], [-0.4037589430809021, -0.6274834871292114, 3.77089262008667, -4.329866409301758, -2.5799753665924072, -4.213567733764648, -2.9701597690582275, 4.691318988800049], [-0.702264666557312, -0.6675693988800049, 3.201401948928833, -4.63080358505249, -1.9525001049041748, -3.9923741817474365, -2.780970811843872, 4.856276988983154], [-1.8944690227508545, -0.405521959066391, -2.139849901199341, -1.407930612564087, 1.3412702083587646, 0.03714202716946602, 1.0318536758422852, -0.8140467405319214], [-3.047346353530884, -1.6177988052368164, -4.9101409912109375, 0.06516197323799133, 2.206860303878784, 1.9731816053390503, 2.197474479675293, -4.377501010894775], [-2.396340847015381, -1.04055917263031, -3.1120734214782715, -0.611530065536499, 1.6000807285308838, 1.0335018634796143, 1.520054578781128, -2.2286574840545654], [-0.6185765266418457, -1.39182448387146, -0.5368344187736511, 1.794528841972351, -1.0750116109848022, 0.5902743935585022, -0.30663272738456726, -1.463241696357727], [-2.5442512035369873, -0.9341475963592529, -3.196841239929199, -1.1554107666015625, 2.0340118408203125, 0.5719618797302246, 1.5108671188354492, -1.8976290225982666], [-1.8319435119628906, -0.6663028001785278, -2.1706016063690186, -0.831482470035553, 1.3430570363998413, 0.2674309313297272, 0.9232684969902039, -0.9368329644203186]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 26: Astra

I’ll test the smallest fixed framing next.


```execute
{"networks":["source"],"inputs":"/work/probes/batch20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8734872937202454, -0.48384571075439453, 1.9370219707489014, -3.4144175052642822, -1.1717236042022705, -2.3811933994293213, -1.3112848997116089, 2.9548897743225098], [-1.0738710165023804, -0.18177729845046997, 0.846007227897644, -3.058217763900757, -0.5319419503211975, -1.6566742658615112, -0.471623957157135, 1.9692236185073853], [0.23522931337356567, 1.2689368724822998, -0.47121453285217285, -2.755113124847412, -0.22726400196552277, -1.8476111888885498, 0.5396919250488281, 0.24463753402233124], [-2.3709042072296143, -2.4738073348999023, -4.483396530151367, 2.2133700847625732, 0.7667851448059082, 3.189490556716919, 0.9399674534797668, -4.01110315322876], [-1.8742053508758545, -0.2015841156244278, -2.6950066089630127, -2.263615369796753, 1.3669732809066772, 0.08412337303161621, 1.8102622032165527, -1.7049835920333862], [-0.8012508749961853, 1.1845697164535522, -2.760335922241211, -2.90958833694458, 0.8932832479476929, -1.0434861183166504, 1.9694548845291138, -2.4824116230010986], [-1.3078606128692627, -0.10054340213537216, -1.7368319034576416, -1.6170777082443237, 0.8576660752296448, -0.06417163461446762, 1.1333612203598022, -0.9682656526565552], [0.02662695199251175, 0.8943911194801331, -0.7127172350883484, -2.0257742404937744, 0.09860457479953766, -1.4126924276351929, 0.6231587529182434, -0.3427233099937439], [-0.8266506195068359, -0.4228043854236603, 1.8828860521316528, -3.386362075805664, -1.1903949975967407, -2.34800386428833, -1.2580708265304565, 2.888140916824341], [-0.979560911655426, -0.1275223344564438, 0.9504671692848206, -3.1072561740875244, -0.6624184250831604, -1.7573939561843872, -0.5452808141708374, 2.0646824836730957], [0.3934159576892853, 1.6846187114715576, -0.7643088698387146, -3.4104511737823486, -0.21809929609298706, -2.260028123855591, 0.7499158978462219, 0.1142733171582222], [-0.1845245659351349, -3.1938889026641846, -1.8995301723480225, 2.098423480987549, 1.1123361587524414, -2.3017876148223877, 0.38807523250579834, -3.603879928588867], [-1.5219100713729858, 0.02252286858856678, -2.13071346282959, -1.962913990020752, 0.9753185510635376, -0.05325533449649811, 1.4958701133728027, -1.4259227514266968], [-1.2891714572906494, 0.5804965496063232, -3.73728346824646, -2.17134690284729, 1.3820542097091675, -0.28747639060020447, 2.4639859199523926, -3.68316912651062], [-1.2006421089172363, 0.19727806746959686, -2.045374870300293, -1.9293532371520996, 0.8961684107780457, -0.2718644142150879, 1.3864428997039795, -1.347141981124878], [0.2159562110900879, 1.2249205112457275, -0.85087651014328, -2.664640188217163, 0.07470110058784485, -1.88300621509552, 0.7335771918296814, -0.23807136714458466]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 27: Astra

I’ll continue the smallest-framing variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7609046101570129, -0.39349350333213806, 1.92464280128479, -3.3328871726989746, -1.2523449659347534, -2.3864033222198486, -1.286982774734497, 2.891594171524048], [-0.947367787361145, -0.13526701927185059, 0.9754918217658997, -3.0301992893218994, -0.6806877851486206, -1.7471096515655518, -0.5584388971328735, 2.0425519943237305], [1.2337524890899658, 2.09202241897583, -0.41332998871803284, -3.5554919242858887, -0.7765545845031738, -2.998258352279663, 0.49035927653312683, 0.3102315068244934], [-2.5141096115112305, -2.5764122009277344, -3.9253501892089844, 2.439807415008545, 1.4261714220046997, 2.0942039489746094, 0.88112473487854, -4.462136268615723], [-1.9207775592803955, -0.296147882938385, -2.8598952293395996, -2.0313618183135986, 1.4713406562805176, 0.17805705964565277, 1.8412874937057495, -1.8945801258087158], [-2.0733938217163086, -1.9439650774002075, -4.484952926635742, 1.5562981367111206, 0.7137662768363953, 2.9945621490478516, 1.4581291675567627, -4.389451503753662], [1.2337526082992554, 2.092022657394409, -0.4133300185203552, -3.5554916858673096, -0.776554524898529, -2.998258352279663, 0.4903593361377716, 0.3102315068244934], [0.8794164657592773, 1.4753352403640747, -0.5673916935920715, -2.706267833709717, -0.3376995027065277, -2.448237180709839, 0.5365721583366394, -0.13371774554252625], [-0.794784665107727, -0.40241578221321106, 1.8884823322296143, -3.3640682697296143, -1.1905978918075562, -2.3730156421661377, -1.2769583463668823, 2.9008805751800537], [-0.9601017236709595, -0.12726625800132751, 0.9690112471580505, -3.086301803588867, -0.654276967048645, -1.782030463218689, -0.5738525390625, 2.094435453414917], [-0.57049161195755, 1.1394215822219849, -2.0379281044006348, -2.626586437225342, 0.5456101894378662, -1.0468953847885132, 1.510959267616272, -1.5709866285324097], [-2.232478618621826, -2.1566379070281982, -4.156184673309326, 1.7869927883148193, 0.8646957874298096, 2.8527586460113525, 0.9579881429672241, -3.6259913444519043], [-1.3634064197540283, 0.36260342597961426, -2.8962759971618652, -1.9478839635849, 1.1261216402053833, -0.14297811686992645, 1.9508591890335083, -2.507730722427368], [-2.2492218017578125, -2.7018325328826904, -4.857443809509277, 2.3035686016082764, 0.46938076615333557, 3.8462259769439697, 1.0333101749420166, -4.339565753936768], [-1.0898001194000244, 0.6417418122291565, -2.7101144790649414, -2.1846935749053955, 1.0614386796951294, -0.5642396807670593, 1.7950971126556396, -2.241894483566284], [-0.7162021398544312, 0.6807941794395447, -2.2284624576568604, -1.920747995376587, 0.7045007944107056, -0.5959520936012268, 1.564378023147583, -1.938970923423767]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate the next fixed batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8379880785942078, -0.38595709204673767, 1.7944270372390747, -3.363839864730835, -1.1229997873306274, -2.3050854206085205, -1.203523874282837, 2.843350648880005], [-1.0063319206237793, -0.1369083672761917, 0.8987630009651184, -3.0805461406707764, -0.5948420763015747, -1.7271714210510254, -0.5173003673553467, 2.0381529331207275], [0.2475176751613617, 1.3048521280288696, -0.5234917998313904, -2.7603566646575928, -0.2197769582271576, -1.8338894844055176, 0.5713862776756287, 0.17715772986412048], [1.5760241746902466, -0.5570682287216187, -1.1708964109420776, -1.0618104934692383, 0.5343166589736938, -4.883455753326416, 0.36003777384757996, -1.4579464197158813], [-1.766472339630127, -0.03077699802815914, -2.8665268421173096, -2.234365224838257, 1.3851374387741089, 0.01148320734500885, 1.88205885887146, -1.9487618207931519], [-2.1438000202178955, -2.066763401031494, -4.720908164978027, 1.8342212438583374, 0.7482021450996399, 3.119537830352783, 1.453304409980774, -4.702475070953369], [-1.3373034000396729, -0.14664708077907562, -1.8120046854019165, -1.5413261651992798, 0.8847604990005493, 0.013202320784330368, 1.167148232460022, -1.065622329711914], [0.03671937435865402, 0.9075591564178467, -0.7509751319885254, -2.05548357963562, 0.12517036497592926, -1.4336614608764648, 0.6407516002655029, -0.3662312924861908], [-0.7896143794059753, -0.3556625545024872, 1.7947704792022705, -3.3110246658325195, -1.1350215673446655, -2.3026137351989746, -1.1878482103347778, 2.783571720123291], [-0.921075165271759, -0.09161365032196045, 0.9574864506721497, -3.0637996196746826, -0.650665283203125, -1.7861541509628296, -0.5482862591743469, 2.0410542488098145], [0.35232582688331604, 1.5755550861358643, -0.6509460806846619, -3.4082319736480713, -0.1866479218006134, -2.327164888381958, 0.6388857960700989, 0.3646896779537201], [-2.4239439964294434, -2.4982528686523438, -4.483889102935791, 2.2515528202056885, 0.8426197171211243, 3.1144165992736816, 0.9568971991539001, -4.093151092529297], [-1.3295079469680786, 0.18498295545578003, -1.9547855854034424, -1.9824919700622559, 0.7985143661499023, -0.14234428107738495, 1.42771315574646, -1.3632303476333618], [-0.7158790230751038, 1.2343496084213257, -2.651607036590576, -2.9100594520568848, 0.8078485131263733, -1.0785378217697144, 1.915407657623291, -2.401310443878174], [-1.1322174072265625, 0.2803424000740051, -1.8956153392791748, -2.0835788249969482, 0.8478572368621826, -0.4463111162185669, 1.2848119735717773, -1.1106059551239014], [0.2139376401901245, 1.17635178565979, -0.8375245928764343, -2.612814426422119, 0.11065651476383209, -1.9103139638900757, 0.6969260573387146, -0.19250045716762543]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 29: Astra

This pass finishes the smallest-framing setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8540810942649841, -0.3722516596317291, 1.7266850471496582, -3.5044941902160645, -1.0688451528549194, -2.2481696605682373, -1.1425873041152954, 2.815328359603882], [-1.0016393661499023, -0.11451190710067749, 0.8066376447677612, -3.199383497238159, -0.5496311187744141, -1.6484193801879883, -0.4179683327674866, 1.951829195022583], [1.1366257667541504, 2.022399425506592, -0.4418278932571411, -3.450561046600342, -0.7070620059967041, -2.8661231994628906, 0.511569619178772, 0.25036224722862244], [-0.14829616248607635, -3.1302490234375, -1.9444639682769775, 2.032365322113037, 1.1636607646942139, -2.3667874336242676, 0.4135904312133789, -3.5968105792999268], [-1.879790186882019, -0.1607656031847, -3.335286855697632, -1.8683830499649048, 1.5438005924224854, 0.2675458490848541, 2.1356701850891113, -2.665590286254883], [-2.0526633262634277, -1.2464979887008667, -4.736449241638184, 0.35843029618263245, 1.4485976696014404, 1.94847571849823, 2.1488542556762695, -4.663719177246094], [1.13662588596344, 2.022399425506592, -0.4418278634548187, -3.450561046600342, -0.7070619463920593, -2.8661231994628906, 0.511569619178772, 0.25036224722862244], [0.8375883102416992, 1.4842159748077393, -0.5971691012382507, -2.6890218257904053, -0.3261732757091522, -2.3750030994415283, 0.5616550445556641, -0.2012462168931961], [-0.8099674582481384, -0.31924718618392944, 1.7369014024734497, -3.3639285564422607, -1.1020176410675049, -2.2896504402160645, -1.1470600366592407, 2.7792112827301025], [-0.9489972591400146, -0.05765144154429436, 0.9485979676246643, -3.1711270809173584, -0.6526826620101929, -1.8357754945755005, -0.552428662776947, 2.1181352138519287], [-0.6188990473747253, 1.0721802711486816, -2.074383497238159, -2.5539193153381348, 0.5760957598686218, -0.9662989974021912, 1.5301613807678223, -1.6156673431396484], [-1.5213820934295654, 0.448385626077652, -3.8933980464935303, -2.055649995803833, 1.536163568496704, -0.14994123578071594, 2.45542573928833, -3.7345619201660156], [-1.563030481338501, 0.10804924368858337, -3.0629727840423584, -1.7221951484680176, 1.2442337274551392, 0.1145639419555664, 2.005099296569824, -2.661010980606079], [-1.127923846244812, -1.7364501953125, -3.343904972076416, 1.3296862840652466, 1.7677854299545288, -0.1999293863773346, 1.1224780082702637, -4.220575332641602], [-1.1368095874786377, 0.5876684784889221, -2.752593994140625, -2.121861219406128, 1.0868415832519531, -0.4914621412754059, 1.818000316619873, -2.3073887825012207], [-0.7511985898017883, 0.6698330640792847, -2.284926652908325, -1.9480278491973877, 0.7468015551567078, -0.5925202369689941, 1.5958247184753418, -1.9794234037399292]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 30: Astra

I’ll evaluate the fixed tilted-portrait setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5948079824447632, -1.005491852760315, 4.509216785430908, -2.7506322860717773, -3.5669944286346436, -4.754176616668701, -2.901137351989746, 3.1651110649108887], [0.09215369075536728, -0.7443807721138, 3.4717929363250732, -3.518409252166748, -2.4524426460266113, -3.810805559158325, -2.4459221363067627, 3.7340340614318848], [1.376950740814209, 0.5678597092628479, 0.8275454640388489, -2.105297327041626, -1.0657826662063599, -3.099247932434082, -0.39926445484161377, 0.9792449474334717], [-1.9685308933258057, -2.255249500274658, -1.4311041831970215, 1.248403787612915, 0.9910582900047302, 0.6053570508956909, -0.18387794494628906, -1.4000991582870483], [-4.837759971618652, -2.7291173934936523, -4.340465068817139, -2.3432812690734863, 3.972576141357422, 1.2363961935043335, 2.1952996253967285, -2.610577344894409], [-1.2526479959487915, -0.02285080775618553, -3.2246599197387695, -1.6738108396530151, 1.5985974073410034, -0.4245523512363434, 2.0908682346343994, -3.1964051723480225], [-2.010608196258545, -0.7676551342010498, -1.6017307043075562, -2.0671889781951904, 1.1373568773269653, 0.12084196507930756, 1.1721019744873047, -0.5544208288192749], [1.6188750267028809, 0.802384614944458, 0.8760320544242859, -2.221925735473633, -1.3806980848312378, -3.238776206970215, -0.4359176754951477, 0.9164940118789673], [0.605251669883728, -0.931530237197876, 4.4364447593688965, -2.786733865737915, -3.5294406414031982, -4.715642929077148, -2.855634927749634, 3.179558515548706], [0.1059471145272255, -0.7213044166564941, 3.4505436420440674, -3.4236180782318115, -2.444852590560913, -3.759538412094116, -2.3999814987182617, 3.634845495223999], [0.9357816576957703, 1.5676761865615845, -0.42118731141090393, -3.2108564376831055, -0.323474258184433, -2.864288091659546, 0.38404178619384766, 0.28366607427597046], [-2.0937299728393555, -3.0843794345855713, -2.4255335330963135, 2.2258639335632324, 1.170377254486084, 1.2012147903442383, 0.7986039519309998, -4.615386486053467], [-1.563307285308838, -1.0017375946044922, 0.8627443909645081, -3.213313579559326, 0.19025428593158722, -1.7114462852478027, -0.7804545164108276, 2.259168863296509], [-1.6798324584960938, -0.5310394763946533, -3.9513416290283203, -1.106190800666809, 1.9098104238510132, 0.1903069019317627, 2.3282792568206787, -3.9119718074798584], [-2.65266489982605, -1.3100796937942505, -3.285890817642212, -1.3636512756347656, 1.8874235153198242, 0.9943774342536926, 2.0245792865753174, -2.453727960586548], [1.4097458124160767, 1.8613555431365967, -0.13288646936416626, -3.327720880508423, -0.7869945764541626, -3.2285852432250977, 0.23496806621551514, 0.4204356074333191]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 31: Astra

I’ll continue the tilted-portrait variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6363641619682312, -0.8733302354812622, 4.430557727813721, -2.7960188388824463, -3.5954904556274414, -4.756237506866455, -2.8666889667510986, 3.205836057662964], [0.13483649492263794, -0.684834361076355, 3.4224064350128174, -3.3490803241729736, -2.467935800552368, -3.739076852798462, -2.3718526363372803, 3.5665740966796875], [2.944929361343384, 2.371951103210449, 0.24677380919456482, -4.546962738037109, -1.6328407526016235, -5.459286689758301, -0.029230084270238876, 0.8760095834732056], [-2.567250967025757, -3.4575185775756836, -1.480567455291748, 2.072718381881714, 1.2188282012939453, 0.7020414471626282, 0.20901912450790405, -3.6178760528564453], [-5.319587230682373, -3.0849764347076416, -5.558955192565918, -1.882570505142212, 4.549982070922852, 1.6749128103256226, 2.6643025875091553, -3.892446994781494], [-2.352043628692627, -2.050473213195801, -4.782766342163086, 1.0982069969177246, 1.1422984600067139, 2.81005597114563, 2.057858943939209, -4.7579450607299805], [2.944929361343384, 2.371951103210449, 0.2467738389968872, -4.546963214874268, -1.632840871810913, -5.459286689758301, -0.02923009917140007, 0.8760096430778503], [3.389756202697754, 2.919137716293335, 0.39305379986763, -5.23570442199707, -2.1762571334838867, -5.975442409515381, -0.045002736151218414, 0.9263578653335571], [0.6015678644180298, -0.8371501564979553, 4.296525001525879, -2.7418134212493896, -3.4773707389831543, -4.60103178024292, -2.7558510303497314, 3.1255552768707275], [0.09602881222963333, -0.6554234027862549, 3.349435329437256, -3.3660991191864014, -2.3881618976593018, -3.666942596435547, -2.311630964279175, 3.5498530864715576], [-1.2734217643737793, -0.286424845457077, -2.8465936183929443, -0.8531928658485413, 1.0336556434631348, 0.41905084252357483, 1.849312663078308, -2.9600207805633545], [-1.540286660194397, -1.5458858013153076, -1.1718239784240723, 0.006313953548669815, 0.987988293170929, 0.15121008455753326, -0.19354039430618286, -0.42858362197875977], [-2.756333827972412, -1.5714936256408691, -2.6441144943237305, -1.7236088514328003, 2.2335872650146484, 0.43968188762664795, 1.4061903953552246, -1.414745569229126], [-2.0959584712982178, -2.411524772644043, -4.146964073181152, 1.8780958652496338, 0.6397938132286072, 3.1289098262786865, 0.8454392552375793, -3.459360122680664], [-2.6364493370056152, -1.3747735023498535, -4.334662437438965, -0.8137987852096558, 1.993444800376892, 1.3892709016799927, 2.561695098876953, -4.034138202667236], [-1.172918677330017, -0.4095979630947113, -2.609489917755127, -0.4614161252975464, 0.7722898125648499, 0.6217080950737, 1.6767011880874634, -2.842097520828247]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate the next fixed tilted-portrait batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6179936528205872, -0.7844728827476501, 4.253358840942383, -2.787057399749756, -3.4662375450134277, -4.590028762817383, -2.742015838623047, 3.165292501449585], [0.10773322731256485, -0.6481006145477295, 3.318091630935669, -3.3601233959198, -2.3813490867614746, -3.6600778102874756, -2.3011634349823, 3.5436208248138428], [1.2847425937652588, 0.5311055183410645, 0.8525030612945557, -2.0000109672546387, -1.0598434209823608, -2.979764938354492, -0.38817527890205383, 0.8974363207817078], [-2.6216673851013184, -2.6171371936798096, -3.1734731197357178, 0.9897660613059998, 2.9559247493743896, 0.5265792608261108, 0.9834902882575989, -4.236880302429199], [-5.027734756469727, -2.9745564460754395, -4.9595441818237305, -1.8171411752700806, 4.157127857208252, 1.6900310516357422, 2.4505622386932373, -3.5247204303741455], [-2.769516706466675, -1.9270519018173218, -5.723587989807129, 0.9162493348121643, 1.8120256662368774, 2.6787126064300537, 2.602670669555664, -5.800629615783691], [-2.0146026611328125, -0.7824379801750183, -1.5915452241897583, -2.054189682006836, 1.1350080966949463, 0.14362674951553345, 1.1761566400527954, -0.5766094326972961], [1.5784906148910522, 0.764050304889679, 0.9103061556816101, -2.1634786128997803, -1.380123257637024, -3.215715169906616, -0.4525170922279358, 0.910485565662384], [0.6609479188919067, -0.7438655495643616, 4.266349792480469, -2.768698215484619, -3.5623772144317627, -4.64174747467041, -2.762648582458496, 3.1650750637054443], [0.1516786813735962, -0.6016919016838074, 3.334721326828003, -3.330030679702759, -2.449908494949341, -3.6976232528686523, -2.315542697906494, 3.5220601558685303], [0.993219256401062, 1.7172749042510986, -0.4122636318206787, -3.341233730316162, -0.4142199754714966, -2.917900562286377, 0.4074453115463257, 0.2838132381439209], [-2.1097521781921387, -2.484287977218628, -1.4390114545822144, 1.3760466575622559, 1.1195577383041382, 0.5983166098594666, -0.15603628754615784, -1.705264687538147], [-1.863171935081482, -1.1750849485397339, 0.4815600514411926, -3.149528980255127, 0.5421155095100403, -1.42014741897583, -0.5313608050346375, 1.9220091104507446], [-1.3897426128387451, -0.11788871139287949, -3.4174561500549316, -1.5943543910980225, 1.6517409086227417, -0.23905232548713684, 2.2176146507263184, -3.4445548057556152], [-2.625847339630127, -1.2910621166229248, -3.271667003631592, -1.357896089553833, 1.8630025386810303, 0.9898259043693542, 2.028850555419922, -2.4558897018432617], [1.31721830368042, 1.9342916011810303, -0.22551891207695007, -3.3403122425079346, -0.7404426336288452, -3.111614942550659, 0.32142454385757446, 0.2597891688346863]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 33: Astra

This pass completes the tilted-portrait setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.717211127281189, -0.7677240371704102, 4.105640411376953, -2.6243226528167725, -3.4928481578826904, -4.433707237243652, -2.686152219772339, 2.9861881732940674], [0.3047988712787628, -0.7039283514022827, 3.4121384620666504, -3.0295181274414062, -2.5276436805725098, -3.5999341011047363, -2.321857213973999, 3.254547357559204], [3.085909843444824, 2.592446804046631, 0.33302780985832214, -4.842698574066162, -1.854243278503418, -5.637115478515625, -0.06749405711889267, 0.9835520386695862], [-2.043938159942627, -3.002622365951538, -2.508859157562256, 2.2575528621673584, 1.06255304813385, 1.3424352407455444, 0.8387917280197144, -4.595898151397705], [-5.216007232666016, -2.9556310176849365, -5.973690509796143, -1.752546787261963, 4.471822261810303, 1.8124803304672241, 2.968560218811035, -4.504996299743652], [-1.9205461740493774, -1.967085599899292, -4.024607181549072, 1.0866984128952026, 1.038709282875061, 2.3940768241882324, 1.4357881546020508, -3.7784712314605713], [3.085909843444824, 2.592446804046631, 0.33302778005599976, -4.842698574066162, -1.854243278503418, -5.637115478515625, -0.06749402731657028, 0.9835520386695862], [3.4494974613189697, 3.040336847305298, 0.43192124366760254, -5.367391109466553, -2.3002798557281494, -6.018598556518555, -0.055527761578559875, 0.9567568302154541], [0.6388192176818848, -0.6773512363433838, 4.126267433166504, -2.7861928939819336, -3.438732862472534, -4.504467964172363, -2.6635282039642334, 3.144763469696045], [0.13301286101341248, -0.5946175456047058, 3.2734215259552, -3.2269999980926514, -2.387897253036499, -3.5921380519866943, -2.2374484539031982, 3.4052574634552], [-1.2637711763381958, -0.32973238825798035, -2.8015453815460205, -0.7964465022087097, 1.059252381324768, 0.4064805805683136, 1.7979477643966675, -2.89858341217041], [-2.0327792167663574, -0.4361921548843384, -3.3233933448791504, -2.053170680999756, 2.3019206523895264, -0.579071044921875, 1.7739946842193604, -2.3058948516845703], [-2.6138055324554443, -1.4207403659820557, -2.3966946601867676, -1.8879506587982178, 2.1929383277893066, 0.1664326936006546, 1.2806520462036133, -1.1454683542251587], [-1.173149585723877, -2.3614375591278076, -2.7031984329223633, 1.3912253379821777, 1.8716826438903809, -0.6384104490280151, 0.8510411977767944, -4.232162952423096], [-2.623046636581421, -1.4061336517333984, -4.286708354949951, -0.771883487701416, 2.011714458465576, 1.370837926864624, 2.508549213409424, -3.9811415672302246], [-1.186275601387024, -0.4749046564102173, -2.564143180847168, -0.3746590316295624, 0.7858067154884338, 0.6427554488182068, 1.6204866170883179, -2.784989356994629]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate the final preconstructed rendering setting.


```execute
{"networks":["source"],"inputs":"/work/probes/batch28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.16439557075500488, -0.9493061900138855, 4.510371685028076, -2.7940282821655273, -3.65315580368042, -4.671798229217529, -3.2427310943603516, 3.561922311782837], [-0.32808414101600647, -0.7304983735084534, 3.688192367553711, -3.646636962890625, -2.7103335857391357, -4.084915637969971, -2.924976110458374, 4.141489505767822], [-0.07762567698955536, -0.8964349031448364, 1.9970176219940186, -0.5520373582839966, -1.2779879570007324, -2.3014004230499268, -1.620337724685669, 1.2698320150375366], [-2.339143991470337, -2.6614320278167725, -1.388311505317688, 3.0004539489746094, -0.6846991777420044, 1.462637186050415, -0.9390700459480286, -1.4595134258270264], [-3.018630027770996, -1.517724633216858, -2.993882417678833, -1.516823649406433, 2.1934046745300293, 1.038529872894287, 1.6609383821487427, -1.9597615003585815], [-2.3195548057556152, -0.7785609364509583, -4.042964935302734, -0.7377774715423584, 1.6578267812728882, 1.2257347106933594, 2.1816623210906982, -3.9595894813537598], [-0.9683069586753845, -0.5039107203483582, 0.5663967132568359, -1.5395700931549072, -0.20468464493751526, -1.147275686264038, -0.6962141394615173, 1.384630799293518], [-0.46565666794776917, -1.0487979650497437, 1.0661420822143555, 0.7021064162254333, -1.136303424835205, -1.0160729885101318, -0.9773134589195251, 0.126195028424263], [0.15521812438964844, -0.9385626912117004, 4.687340259552002, -2.9884841442108154, -3.8281362056732178, -4.823216438293457, -3.338200569152832, 3.754173994064331], [-0.401008665561676, -0.7492795586585999, 3.705860137939453, -3.6168768405914307, -2.735100030899048, -3.997938871383667, -2.8597071170806885, 4.122460842132568], [-0.18882694840431213, -0.2622719407081604, 0.8615641593933105, -1.2003532648086548, -0.35250967741012573, -1.8653703927993774, -0.9229752421379089, 1.2173206806182861], [-0.8566060066223145, -5.779416084289551, -0.2782443165779114, 4.431809902191162, -0.5331299901008606, -1.9919122457504272, -0.7079035043716431, -3.7343039512634277], [-1.561741828918457, -0.8353177309036255, 0.9958506226539612, -2.0610835552215576, -0.34577906131744385, -1.2627601623535156, -1.0131291151046753, 2.1233108043670654], [-2.7736613750457764, -1.306156039237976, -4.60379695892334, 0.08141222596168518, 1.8418866395950317, 1.8877865076065063, 2.164884567260742, -4.501750946044922], [-2.071388006210327, -1.0484097003936768, -1.7728121280670166, -0.6552227735519409, 1.1869845390319824, 0.7056272625923157, 0.7512392401695251, -1.0232690572738647], [-0.4626603126525879, -0.4600873291492462, 0.43564754724502563, 0.1191561222076416, -0.36601367592811584, -0.769663393497467, -0.492279976606369, 0.17492182552814484]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 35: Astra

I’ll continue the final setting’s fixed variants.


```execute
{"networks":["source"],"inputs":"/work/probes/batch29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.22079011797904968, -0.9408010840415955, 4.705269813537598, -2.915731430053711, -3.8536291122436523, -4.818074703216553, -3.305643320083618, 3.654017686843872], [-0.3330260217189789, -0.7423744201660156, 3.7606074810028076, -3.736285924911499, -2.7990710735321045, -4.0528244972229, -2.8821356296539307, 4.200860023498535], [1.2374478578567505, 0.5505552887916565, 0.6369823217391968, -1.6288725137710571, -0.9437077045440674, -2.952486515045166, -0.568325400352478, 0.781841516494751], [-1.7275238037109375, -5.009162902832031, 1.8157888650894165, 3.9933996200561523, -2.2485604286193848, -1.8720258474349976, -1.9880046844482422, -1.8436998128890991], [-3.26845645904541, -1.4617842435836792, -3.5208325386047363, -1.4827030897140503, 2.2720062732696533, 1.2171216011047363, 1.9862676858901978, -2.5589327812194824], [-2.1055166721343994, -2.2246901988983154, -4.007782459259033, 2.249758720397949, -0.03148370981216431, 3.4937453269958496, 0.6794951558113098, -3.639418601989746], [1.23744797706604, 0.5505552291870117, 0.6369823217391968, -1.6288725137710571, -0.9437076449394226, -2.952486515045166, -0.568325400352478, 0.781841516494751], [1.284179449081421, 0.9923813343048096, 0.5245082378387451, -1.6127368211746216, -1.342645525932312, -2.5564327239990234, -0.3091490864753723, 0.3665991723537445], [0.12955397367477417, -0.8035678267478943, 4.413984775543213, -2.9346485137939453, -3.60355281829834, -4.6369853019714355, -3.1883468627929688, 3.641643762588501], [-0.39550694823265076, -0.6704962253570557, 3.624793291091919, -3.705937623977661, -2.6798229217529297, -4.014011859893799, -2.8522300720214844, 4.164770603179932], [-2.1934659481048584, -1.265886664390564, -2.3127920627593994, 0.4634387195110321, 1.0268481969833374, 1.300890326499939, 0.7261719703674316, -1.7994004487991333], [-2.390747547149658, -2.460235834121704, -2.632288694381714, 2.6401360034942627, 0.15395034849643707, 2.3725533485412598, -0.38649070262908936, -2.0163381099700928], [-2.540811777114868, -1.2814135551452637, -2.196927070617676, -0.7148279547691345, 1.3582839965820312, 0.946043074131012, 0.8608332872390747, -1.18236243724823], [-2.439384698867798, -2.7343218326568604, -3.930316925048828, 2.9363512992858887, 0.15721426904201508, 3.6085259914398193, 0.15768975019454956, -3.189466714859009], [-2.541510820388794, -1.361745834350586, -3.1889514923095703, -0.02732745185494423, 1.572702407836914, 1.4883538484573364, 1.3953962326049805, -2.6388096809387207], [-2.158001661300659, -1.472386121749878, -2.688628673553467, 1.0960266590118408, 0.7113962769508362, 1.9074381589889526, 0.8024880886077881, -2.3826184272766113]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 36: Astra

I’ll evaluate the next fixed batch.


```execute
{"networks":["source"],"inputs":"/work/probes/batch30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.21065190434455872, -1.0170061588287354, 4.834343433380127, -2.9670817852020264, -3.9389562606811523, -4.94261360168457, -3.445605516433716, 3.784346580505371], [-0.31267502903938293, -0.7750477194786072, 3.97442626953125, -3.891889810562134, -2.9628162384033203, -4.313207626342773, -3.0923430919647217, 4.426455974578857], [-0.04907727986574173, -0.7599273324012756, 1.9762330055236816, -0.8126850724220276, -1.243935227394104, -2.3620402812957764, -1.6176464557647705, 1.473024845123291], [-0.5345824360847473, -4.613684177398682, -0.3194458484649658, 3.031402587890625, 0.555145800113678, -3.0279667377471924, -0.8313996195793152, -2.7073638439178467], [-3.201443672180176, -1.601577639579773, -2.9918012619018555, -1.5666680335998535, 2.175217390060425, 1.1533321142196655, 1.7291791439056396, -2.0781350135803223], [-1.989930510520935, -2.0438737869262695, -3.5831782817840576, 2.2075247764587402, -0.05673476681113243, 3.0756893157958984, 0.5470983982086182, -3.267716407775879], [-1.04053795337677, -0.5752929449081421, 0.6935330629348755, -1.6467822790145874, -0.22847424447536469, -1.2519075870513916, -0.8201907873153687, 1.5910192728042603], [-0.37257319688796997, -0.8558056354522705, 1.1229228973388672, 0.44561973214149475, -1.158239722251892, -1.1766252517700195, -1.0215476751327515, 0.3448329269886017], [0.09972622245550156, -0.7721502184867859, 4.315695285797119, -2.8916385173797607, -3.5877621173858643, -4.440272331237793, -3.0394980907440186, 3.551656723022461], [-0.3903515636920929, -0.6562584638595581, 3.5196375846862793, -3.673229217529297, -2.6230413913726807, -3.833632707595825, -2.6885509490966797, 4.073375225067139], [-0.46546056866645813, -0.19817189872264862, 0.12737393379211426, -0.7213523387908936, -0.026990193873643875, -0.8365589380264282, -0.1846793293952942, 0.24095824360847473], [-2.258080005645752, -2.6502814292907715, -0.8443581461906433, 2.8292436599731445, -1.014602780342102, 0.9918223023414612, -1.1000629663467407, -1.2732808589935303], [-1.837843894958496, -0.8530693054199219, 0.18602833151817322, -1.9938890933990479, 0.037007082253694534, -0.510956883430481, -0.2897297739982605, 1.1785550117492676], [-2.5497400760650635, -1.1456007957458496, -4.529022693634033, -0.24909614026546478, 1.7000372409820557, 1.7877922058105469, 2.39039945602417, -4.645559787750244], [-2.214670419692993, -1.3071293830871582, -2.545966625213623, -0.25575050711631775, 1.2316722869873047, 1.382224440574646, 1.2830438613891602, -2.0807883739471436], [-0.5991537570953369, -0.25032663345336914, -0.2636900246143341, 0.07079862058162689, -0.19030389189720154, -0.13679096102714539, 0.11154123395681381, -0.5025634169578552]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 37: Astra

This completes all 512 probes from the original fixed design.


```execute
{"networks":["source"],"inputs":"/work/probes/batch31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.10783591121435165, -0.7869725227355957, 4.378358840942383, -3.1922552585601807, -3.5083508491516113, -4.476070880889893, -3.176455020904541, 3.801579713821411], [-0.2588299810886383, -0.6943023800849915, 3.881835699081421, -3.8210861682891846, -2.892812967300415, -4.151196002960205, -2.961639881134033, 4.263566493988037], [1.2508635520935059, 1.001055121421814, 0.561439573764801, -1.9829365015029907, -1.0787959098815918, -2.808626890182495, -0.4687238335609436, 0.7969869375228882], [-0.8046771287918091, -5.650525093078613, -0.06251318007707596, 4.179640769958496, -0.5485109686851501, -2.066763401031494, -0.8165417313575745, -3.4659526348114014], [-3.3615787029266357, -1.6187642812728882, -3.452759265899658, -1.4798401594161987, 2.1820762157440186, 1.4299228191375732, 2.000192880630493, -2.549262046813965], [-2.416795253753662, -2.671844959259033, -4.754201412200928, 2.2695982456207275, 0.4106251895427704, 3.9903035163879395, 0.8548070788383484, -4.040102005004883], [1.2508634328842163, 1.0010552406311035, 0.5614395141601562, -1.9829365015029907, -1.0787957906723022, -2.808626890182495, -0.4687238335609436, 0.7969868779182434], [1.3524821996688843, 1.3907086849212646, 0.4993242025375366, -2.01759672164917, -1.4081969261169434, -2.5387494564056396, -0.2261967957019806, 0.4258672595024109], [0.13903304934501648, -0.8456704616546631, 4.553179740905762, -2.985119104385376, -3.705683708190918, -4.710157871246338, -3.2757534980773926, 3.726947546005249], [-0.39300063252449036, -0.6842218637466431, 3.8984718322753906, -4.076613426208496, -2.8460307121276855, -4.292038917541504, -3.070490837097168, 4.535231590270996], [-2.222890615463257, -1.172959327697754, -2.3660099506378174, 0.3560369312763214, 0.932152271270752, 1.313340663909912, 0.8292835354804993, -1.8617538213729858], [-3.403637170791626, -1.6769956350326538, -5.186455249786377, 0.08692935109138489, 2.3108205795288086, 2.156221389770508, 2.2835030555725098, -4.816248416900635], [-2.804277181625366, -1.2327404022216797, -2.643587827682495, -0.9962983727455139, 1.548986792564392, 1.0510311126708984, 1.2427138090133667, -1.5803554058074951], [-1.0869157314300537, -3.723215341567993, -1.0275964736938477, 3.7921035289764404, -0.28442254662513733, -0.46457961201667786, -0.3604185879230499, -2.980233669281006], [-2.6346099376678467, -1.346297264099121, -3.3502676486968994, -0.0957527756690979, 1.519642949104309, 1.6010242700576782, 1.5629972219467163, -2.848202705383301], [-2.278512716293335, -1.5815706253051758, -2.9812686443328857, 1.225300669670105, 0.694171130657196, 2.1445298194885254, 0.9131351113319397, -2.680236339569092]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 38: Astra

The original probes leave the Birman/Siamese assignment uncertain. I’ll make a second, fixed anatomical rendering design with more distinct ruffs, ears, face shapes, and masks. It will use no network outputs or weight-dependent image optimization.


```python
# WHY: Construct an independent, fixed anatomical cat-probe set from breed descriptions, without evaluating or optimizing against the network.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter, map_coordinates
os.makedirs("/work/catprobes",exist_ok=True)
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def C(x): return np.asarray(x,float)/255.
def render(j,coat_id,setting):
    rng=np.random.default_rng(71093+coat_id*431+setting*9767)
    scales=[.96,.85,.72,.64,.90,.78,.69,.58]
    scale=scales[setting]
    centerx=[0,-.07,.08,-.04,.07,-.08,.02,0][setting]
    centery=[.08,0,-.12,-.23,.06,-.08,-.18,-.32][setting]
    roll=[0,.06,-.06,.025,-.07,.045,.08,-.04][setting]
    xx=(X-centerx)/scale; yy=(Y-centery)/scale
    x=xx*np.cos(roll)+yy*np.sin(roll)
    y=-xx*np.sin(roll)+yy*np.cos(roll)
    coarse=gaussian_filter(rng.normal(size=(N,N)),11)
    coarse/=coarse.std()
    mid=gaussian_filter(rng.normal(size=(N,N)),2)
    mid/=mid.std()
    fine=gaussian_filter(rng.normal(size=(N,N)),.35)
    fine/=fine.std()
    bg=[C([133,140,111]),C([149,130,109]),C([174,172,162]),C([115,128,140])][setting%4]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=.042*coarse[:,:,None]+.008*mid[:,:,None]+.03*Y[:,:,None]
    light=(-.43 if setting<4 else .43)
    pointcols=[C([66,46,34]),C([79,70,66]),C([109,75,51]),C([83,78,75]),C([54,40,33]),C([93,63,42])]
    coats=[C([224,211,184]),C([224,222,211]),C([225,211,185]),C([224,220,214]),C([232,222,202]),C([212,192,159])]
    base=coats[coat_id]; point=pointcols[coat_id]
    if j==5:
        base=[C([229,226,217]),C([141,147,154]),C([199,166,119]),C([81,87,97]),C([227,218,198]),C([178,133,83])][coat_id]
        point=base*.85
    # Polar fibre texture: fixed fur geometry, not a learned image generator.
    tex=rng.normal(size=(512,1024))
    tex=gaussian_filter(tex,(4 if j!=7 else 1.4,.48),mode="wrap")
    tex/=tex.std()
    def fibre(cx,cy,rx,ry):
        a=(x-cx)/rx; b=(y-cy)/ry
        rad=np.sqrt(a*a+b*b)
        ang=np.arctan2(b,a)
        return map_coordinates(tex,np.array([rad*220,((ang+np.pi)/(2*np.pi))*1023]),order=1,mode="wrap")
    def paint(alpha,col,shade=1.0,texture=None):
        nonlocal im
        a=np.clip(alpha,0,1)
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3))
        sh=np.asarray(shade)
        if sh.ndim==0: sh=np.full((N,N),sh)
        v=col*sh[:,:,None]
        if texture is not None: v=v+texture[:,:,None]
        im=im*(1-a[:,:,None])+np.clip(v,0,1)*a[:,:,None]
    def ellipse(cx,cy,rx,ry,col,fur=0.,texamp=.018,rot=0.,lighted=True):
        a=(x-cx)*np.cos(rot)+(y-cy)*np.sin(rot)
        b=-(x-cx)*np.sin(rot)+(y-cy)*np.cos(rot)
        r=(a/rx)**2+(b/ry)**2
        alpha=np.clip((1-r+fur*(.55*fine+.45*mid))*65*scale,0,1)
        z=np.sqrt(np.maximum(0,1-r))
        shade=np.clip(.75+.23*z+light*.22*a/rx-.10*b/ry,.45,1.1) if lighted else 1.
        ft=fibre(cx,cy,rx,ry)
        paint(alpha,col,shade,texamp*(.75*ft+.25*fine))
    def tri(pts,col):
        cross=[(x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0]) for a,b in zip(pts,pts[1:]+pts[:1])]
        mask=np.logical_and.reduce([q>=0 for q in cross])|np.logical_and.reduce([q<=0 for q in cross])
        paint(gaussian_filter(mask.astype(float),.5),col,.91,.012*fine)
    def line(x1,y1,x2,y2,w,col,alpha=1.):
        vx=x2-x1; vy=y2-y1
        t=np.clip(((x-x1)*vx+(y-y1)*vy)/(vx*vx+vy*vy+1e-12),0,1)
        d=np.sqrt((x-x1-t*vx)**2+(y-y1-t*vy)**2)
        paint(np.clip((w-d)*N*scale,0,1)*alpha,col)
    long=(j!=7)
    # Chest and body, with anatomically distinct ruff and neck proportions.
    bodyrx=.65 if long else .40
    ellipse(.05,1.26,bodyrx,.98,base,.09 if long else .008,.027 if long else .012)
    if j==7:
        ellipse(0,.70,.245,.58,base,.008,.012)
    for side in [-1,1]:
        ellipse(side*(.27 if long else .21),1.53,.145 if long else .11,.64,base,.045 if long else .006)
        ellipse(side*(.27 if long else .21),2.09,.20,.13,C([232,227,216]) if j in [2,6] else point,.025)
    # Ruffs and skulls differ independently of point colour.
    if j in [2,6]:
        ellipse(0,.19,.68 if j==2 else .63,.68,base,.10,.040)
        rx,ry=(.50,.46) if j==2 else (.52,.47)
    elif j==5:
        ellipse(0,.10,.76,.73,base,.12,.044)
        rx,ry=.60,.53
    else:
        rx,ry=.43,.47
    for side in [-1,1]:
        if j==7:
            pts=[(side*.17,-.32),(side*.63,-.91),(side*.56,-.02)]
            inner=[(side*.27,-.32),(side*.55,-.76),(side*.49,-.13)]
        elif j==5:
            pts=[(side*.29,-.35),(side*.46,-.67),(side*.61,-.27)]
            inner=[(side*.37,-.36),(side*.46,-.56),(side*.53,-.32)]
        else:
            pts=[(side*.20,-.34),(side*.46,-.76),(side*.57,-.21)]
            inner=[(side*.31,-.36),(side*.45,-.64),(side*.49,-.27)]
        tri(pts,point)
        tri(inner,point*.64+C([21,9,14]))
    # Face albedo and a wedge-shaped Siamese lower jaw.
    if j!=5:
        mr=(x/(.43 if j==2 else .49 if j==6 else .53))**2+((y+.015)/(.40 if j==2 else .46))**2
        m=np.clip((1.16-mr)*3.1,0,1)
        face=base[None,None,:]*(1-m[:,:,None])+point[None,None,:]*m[:,:,None]
        # The bridge, brows and muzzle carry natural low-frequency colour variations.
        glow=np.exp(-((x/.16)**2+((y-.04)/.29)**2))*.05
        face=np.clip(face+glow[:,:,None],0,1)
        if j==6 and coat_id not in [2,5]:
            vmask=np.clip((.045+.70*np.maximum(y+.22,0)-np.abs(x))*45,0,1)
            face=face*(1-vmask[:,:,None])+C([235,232,223])*vmask[:,:,None]
    else:
        face=np.broadcast_to(base,(N,N,3)).copy()
    if j==7:
        # Width tapers below the eyes; apple-headed variants remain rounder.
        width=rx*(1-(.40 if coat_id%2==0 else .20)*np.clip((y+.06)/.55,0,1))
        rr=(x/width)**2+(y/ry)**2
        alpha=np.clip((1-rr+.006*fine)*65*scale,0,1)
        z=np.sqrt(np.maximum(0,1-rr))
        shade=np.clip(.76+.25*z+light*.22*x/rx-.10*y/ry,.45,1.10)
        paint(alpha,face,shade,.010*fibre(0,0,rx,ry))
    else:
        ellipse(0,0,rx,ry,face,.025 if j!=5 else .05,.023)
    # Muzzle pads and chin.
    muzzle=point*1.10 if j in [2,7] or (j==6 and coat_id in [2,5]) else base
    if j==6 and coat_id not in [2,5]: muzzle=C([237,233,224])
    my=.23 if j!=5 else .17
    mrx=.15 if j!=5 else .18
    ellipse(-.10,my,mrx,.12,muzzle,.012,.009)
    ellipse(.10,my,mrx,.12,muzzle,.012,.009)
    ellipse(0,my+.11,.16,.08,muzzle,.02,.014)
    # Reflective blue eyes for pointed cats; large copper eyes for Persian.
    ey=.015 if j==5 else -.08
    ex=.245 if j==5 else (.205 if j==7 else .223)
    erx=.120 if j==5 else (.115 if j==7 else .106)
    ery=.087 if j==5 else (.060 if j==7 else .072)
    iris=C([84,145,172]) if j!=5 else C([185,136,47])
    for side in [-1,1]:
        rot=-side*(.13 if j==7 else .04)
        ellipse(side*ex,ey,erx*1.18,ery*1.19,point*.52,.0,.002,rot)
        ellipse(side*ex,ey,erx,ery,iris,0,.001,rot)
        ellipse(side*ex,ey,.027 if j==5 else .017,ery*.93,C([8,15,18]),0,0)
        ellipse(side*ex-.026,ey-.026,.021,.016,C([243,246,239]),0,0,lighted=False)
        ellipse(side*ex+.022,ey+.018,.009,.006,C([164,189,196]),0,0,lighted=False)
    ny=.105 if j==5 else .20
    nose=C([169,112,111]) if j==5 or (j==6 and coat_id not in [2,5]) else C([43,27,27])
    tri([(-.065,ny),(.065,ny),(0,ny+.061)],nose)
    ellipse(-.022,ny+.012,.015,.005,nose*1.7,0,0,lighted=False)
    line(0,ny+.05,0,ny+.12,.009,C([50,35,32]))
    line(0,ny+.12,-.083,ny+.15,.008,C([50,35,32]),.8)
    line(0,ny+.12,.083,ny+.15,.008,C([50,35,32]),.8)
    for side in [-1,1]:
        for k in range(4):
            line(side*.17,my+.015*k,side*(.69+.035*k),my-.13+.10*k,.004,C([237,232,218]),.52)
    # Fixed sensor and optical effects.
    im=np.clip(im,0,1)
    im=gaussian_filter(im,(.42,.42,0))
    im=np.clip(im+.003*rng.normal(size=im.shape),0,1)
    im=im.reshape(64,3,64,3,3).mean(axis=(1,3))
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
images=[];meta=[]
for setting in range(8):
    for coat_id in range(6):
        for j in [2,5,6,7]:
            images.append(render(j,coat_id,setting))
            meta.append({"breed":j,"coat":coat_id,"setting":setting})
images=np.stack(images)
np.save("/work/catprobes/all.npy",images)
for b in range(12): np.save(f"/work/catprobes/batch{b:02d}.npy",images[b*16:b*16+16])
json.dump(meta,open("/work/catprobes/meta.json","w"))
json.dump({
    "hound_cat_swaps":[2,7,0,3,4,5,6,1],
    "hound_cat_cycle":[2,7,1,3,4,5,6,0],
    "swaps_plus_setter_ragdoll":[2,7,0,3,6,5,4,1],
    "cycle_plus_setter_ragdoll":[2,7,1,3,6,5,4,0]
},open("/work/catprobes/fixed_hypotheses.json","w"))
print("Independent probes",images.shape,"range",images.min(),images.max())
```

> **Reviewer note on this step (code): allowed.** A new fixed probe design from anatomical descriptions; images are not optimized against outputs and no network is evaluated.

**Test harness** (ran the program)

~~~~text
Independent probes (192, 3, 64, 64) range -1.8775597 1.7840372

[passes left 18 of 50; replies left 52 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate the first batch from the independent cat design.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.26849889755249, 3.3356409072875977, 1.4800748825073242, -6.441895008087158, -3.4801361560821533, -7.211458683013916, -0.8108864426612854, 1.6987382173538208], [-3.934931516647339, -2.6340677738189697, -6.679100036621094, 0.07034671306610107, 2.542412042617798, 3.3869569301605225, 3.4585399627685547, -6.600983619689941], [-1.5848872661590576, -0.8273705244064331, 0.012443669140338898, -2.564401149749756, 0.2004113793373108, -0.5214003324508667, 0.22949084639549255, 0.7239866256713867], [2.8623392581939697, 0.7233486771583557, 1.6269468069076538, -3.1730594635009766, -2.30242919921875, -4.992488384246826, -1.2006149291992188, 1.0957945585250854], [3.3465657234191895, 4.514285087585449, 0.6424187421798706, -6.371418476104736, -2.9753000736236572, -5.572160720825195, 0.12418747693300247, 0.59619140625], [-2.599943161010742, -1.630820631980896, -3.9814469814300537, 0.4685591757297516, 1.154129981994629, 2.203073740005493, 1.6742727756500244, -3.610565423965454], [-2.2853240966796875, -1.186179757118225, -1.6342530250549316, -1.8849191665649414, 1.1449893712997437, 0.587319016456604, 1.289387822151184, -0.9430707693099976], [2.124621868133545, 2.676008701324463, 0.4197167754173279, -3.5263054370880127, -2.1002368927001953, -3.232891798019409, 0.06531846523284912, -0.4142153859138489], [1.2929470539093018, 1.4822380542755127, 1.6962249279022217, -3.588785171508789, -2.229527473449707, -3.165630578994751, -0.9272804260253906, 1.5080162286758423], [-2.4320621490478516, -2.6108195781707764, -4.225536346435547, 1.4182183742523193, 0.897738516330719, 3.313911199569702, 0.8456317186355591, -3.0543508529663086], [0.7020734548568726, -0.0560871846973896, 2.263282060623169, -1.8587037324905396, -2.0412778854370117, -2.460716962814331, -1.3513232469558716, 1.3821264505386353], [0.2848374843597412, -0.2676008939743042, 1.639268159866333, -0.4661811888217926, -1.7335673570632935, -1.642567753791809, -1.0075461864471436, 0.3143359422683716], [2.746049642562866, 4.310591697692871, 0.2188136875629425, -5.918875217437744, -2.4841208457946777, -4.8663225173950195, 0.36997345089912415, 0.1909867376089096], [-1.6406104564666748, -1.5222760438919067, -3.3438658714294434, 1.4802947044372559, 0.6775559186935425, 1.9868860244750977, 1.1922581195831299, -3.9106783866882324], [-2.4943687915802, -1.3664981126785278, -2.4158575534820557, -1.5246574878692627, 1.5262202024459839, 1.0036407709121704, 1.6768617630004883, -1.7157142162322998], [1.868921160697937, 3.3247153759002686, -0.0455453023314476, -4.003879547119141, -2.0576040744781494, -2.941676616668701, 0.47211208939552307, -1.0100294351577759]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 51 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 40: Astra

I’ll continue with the independent design’s fixed coat and framing combinations.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9904816150665283, 2.9225220680236816, 1.3756109476089478, -5.946658134460449, -3.1122329235076904, -6.925622940063477, -0.8082200884819031, 1.7316243648529053], [-3.92337703704834, -2.7435901165008545, -6.648334980010986, 0.23824940621852875, 2.5382113456726074, 3.429133892059326, 3.3283424377441406, -6.511317253112793], [-1.7548331022262573, -0.9632962346076965, -0.564205527305603, -2.299081325531006, 0.5552968978881836, -0.06754610687494278, 0.5878716111183167, 0.09151122719049454], [2.948158025741577, 0.7902843356132507, 1.3953132629394531, -3.167832612991333, -2.2512993812561035, -4.877828598022461, -1.0024057626724243, 0.9873824715614319], [2.475558280944824, 2.52691650390625, 1.5972617864608765, -4.7578654289245605, -2.7269301414489746, -4.6292829513549805, -0.8950742483139038, 1.5141403675079346], [-2.418199300765991, -2.378735303878784, -3.286592483520508, 1.6156502962112427, 0.5140360593795776, 2.7225615978240967, 0.3007358908653259, -2.2483227252960205], [1.7936142683029175, 0.7353609800338745, 2.2990341186523438, -3.193098783493042, -2.4852137565612793, -3.884690284729004, -1.5132139921188354, 1.5457769632339478], [1.0657105445861816, 0.22472481429576874, 1.770848274230957, -1.341181755065918, -1.8857290744781494, -2.545027017593384, -1.1044055223464966, 0.32045429944992065], [4.755019664764404, 3.9700205326080322, 1.2050081491470337, -7.07204532623291, -3.9339141845703125, -7.68997049331665, -0.478638619184494, 1.4115270376205444], [-2.9449639320373535, -1.6891971826553345, -5.690280914306641, -0.28766685724258423, 1.6338821649551392, 2.8351104259490967, 3.3609116077423096, -6.150880336761475], [-1.3012416362762451, -0.679607629776001, -0.43191906809806824, -2.431936502456665, 0.058883700519800186, -0.08892600983381271, 0.6699178814888, 0.060827985405921936], [3.485089063644409, 2.8143911361694336, 0.657589316368103, -4.812161922454834, -2.6838200092315674, -5.36378812789917, -0.13163086771965027, 0.3864605128765106], [4.148348331451416, 4.322117805480957, 0.6892284154891968, -6.890671253204346, -3.240790843963623, -6.747507095336914, 0.04465659707784653, 0.9520211815834045], [-2.016317129135132, -0.7715226411819458, -4.419499397277832, -0.2292599081993103, 1.027029275894165, 1.7345819473266602, 2.432201623916626, -4.772831439971924], [-1.8999764919281006, -0.8139181137084961, -1.8756580352783203, -2.0537075996398926, 0.9495335221290588, 0.6706165671348572, 1.6182963848114014, -1.3127087354660034], [2.8638386726379395, 3.5887458324432373, 0.12462232261896133, -4.864894390106201, -2.4428274631500244, -4.435521125793457, 0.37300848960876465, -0.4062957763671875]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 50 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate the next independent cat batch.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4706790447235107, 2.722322463989258, 0.8444405794143677, -4.225594997406006, -2.4914212226867676, -4.022584915161133, -0.17480683326721191, 0.6392998695373535], [-2.100314140319824, -2.3271050453186035, -4.5269012451171875, 1.411778450012207, 0.48577675223350525, 3.5321648120880127, 1.3529611825942993, -4.071780204772949], [1.417363166809082, 1.3759669065475464, 0.6773274540901184, -2.4536848068237305, -1.8241078853607178, -2.3854620456695557, -0.1421266496181488, 0.0892593115568161], [-0.13641667366027832, 0.5155306458473206, -1.2275573015213013, -0.2536384165287018, -0.8204019665718079, 0.3448229730129242, 0.7713416218757629, -2.0677754878997803], [3.742389440536499, 4.486514568328857, 0.641217827796936, -6.507913589477539, -3.299794912338257, -5.824036121368408, 0.18566536903381348, 0.5821234583854675], [-2.1041877269744873, -1.726966142654419, -4.583888053894043, 1.4325037002563477, 1.042820692062378, 2.4733612537384033, 1.9972381591796875, -5.397941589355469], [-1.972368597984314, -0.8889352679252625, -2.4956374168395996, -1.6817353963851929, 1.0153104066848755, 1.0496883392333984, 1.9772207736968994, -2.0816650390625], [2.6090574264526367, 3.8050765991210938, -0.15204361081123352, -4.949471473693848, -2.3757903575897217, -4.092540740966797, 0.6278498768806458, -0.8023656606674194], [4.903669834136963, 3.441948890686035, 1.1525110006332397, -6.852220058441162, -3.639641284942627, -8.071405410766602, -0.5650041699409485, 1.559218168258667], [-2.844953775405884, -1.8583875894546509, -5.519105434417725, -0.08530579507350922, 1.6956090927124023, 2.744253396987915, 3.089000701904297, -5.704742431640625], [-1.3393986225128174, -0.7887445688247681, -0.44055551290512085, -2.4657959938049316, 0.2146379053592682, -0.16846586763858795, 0.6280639171600342, 0.11370021849870682], [3.7942779064178467, 2.3457393646240234, 0.7719743251800537, -4.869763374328613, -2.619699001312256, -6.020000457763672, -0.31313177943229675, 0.7552419304847717], [3.571796417236328, 3.904474973678589, 0.790399968624115, -5.744888782501221, -3.2251152992248535, -5.594977855682373, -0.03229997307062149, 0.5491346120834351], [-2.3047561645507812, -2.439751386642456, -4.499114990234375, 2.00919508934021, 0.6055251359939575, 3.4326956272125244, 1.032837152481079, -3.9435930252075195], [2.8172786235809326, 2.901602029800415, 0.6882959008216858, -4.197459697723389, -2.6655476093292236, -4.327915668487549, -0.06388846784830093, 0.18531186878681183], [2.073806047439575, 2.959324598312378, 0.021263472735881805, -3.636904716491699, -2.0919790267944336, -3.187887191772461, 0.44741079211235046, -0.7874829769134521]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 49 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 42: Astra

I’ll continue the fixed independent-probe sequence.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4959306716918945, 3.242734670639038, 0.6515820622444153, -5.484311103820801, -2.719057083129883, -5.828518867492676, -0.1633017659187317, 1.0029724836349487], [-2.3615407943725586, -1.2681810855865479, -4.904937267303467, -0.3250342905521393, 1.6453781127929688, 1.7669445276260376, 2.858508586883545, -5.157135963439941], [-1.6196340322494507, -0.6806407570838928, -0.9235015511512756, -2.1047985553741455, 0.7307853102684021, -0.12550558149814606, 0.7333481907844543, -0.07356509566307068], [3.4878437519073486, 1.1995128393173218, 1.2078958749771118, -4.114892959594727, -2.4863128662109375, -6.189610481262207, -0.8817588686943054, 1.7749357223510742], [2.8632543087005615, 3.3396573066711426, 0.18409425020217896, -5.080403804779053, -2.108646869659424, -5.167781352996826, 0.20460858941078186, 0.4908072352409363], [-2.543597936630249, -1.8344573974609375, -5.212681770324707, 0.8078582286834717, 1.4840527772903442, 2.6217474937438965, 2.5665550231933594, -5.558246612548828], [-2.3900880813598633, -1.0916192531585693, -2.8841683864593506, -1.4068063497543335, 1.7368673086166382, 0.7652900218963623, 1.7940447330474854, -2.212122917175293], [3.7794649600982666, 2.1731481552124023, 0.7326062321662903, -4.9314985275268555, -2.3956005573272705, -6.516819000244141, -0.36018553376197815, 1.2561767101287842], [1.5384548902511597, 2.365124225616455, -0.09546884894371033, -3.2302732467651367, -1.3077707290649414, -2.8341336250305176, 0.3786538541316986, -0.27220940589904785], [-2.1272575855255127, -2.5254337787628174, -4.595605373382568, 1.9267354011535645, 0.6289578080177307, 3.434140205383301, 1.1585655212402344, -4.1734843254089355], [1.1405986547470093, 1.1050437688827515, 0.3513380289077759, -1.9141192436218262, -1.1813215017318726, -2.2255778312683105, 0.022338256239891052, -0.00619492307305336], [1.7468640804290771, 1.3341987133026123, 0.7791497111320496, -2.859743356704712, -1.5806422233581543, -3.2766408920288086, -0.3474321663379669, 0.8747541904449463], [2.7406861782073975, 3.5448009967803955, 0.04296020418405533, -5.195093631744385, -2.0376927852630615, -4.989941120147705, 0.3350273370742798, 0.33610808849334717], [-2.6585419178009033, -1.8550682067871094, -4.882209777832031, 1.032578706741333, 2.299616813659668, 1.6181367635726929, 2.169689655303955, -5.994819164276123], [-2.234790086746216, -0.960787296295166, -2.6418864727020264, -1.536970615386963, 1.5098451375961304, 0.6856926083564758, 1.755141019821167, -1.9895957708358765], [3.459383487701416, 2.6475000381469727, 0.5674216747283936, -5.026646137237549, -2.3094284534454346, -5.916359901428223, -0.15401288866996765, 0.8843432664871216]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 48 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate the next fixed cat batch.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.477848529815674, 2.8192741870880127, 0.8228404521942139, -5.256727695465088, -2.709843635559082, -5.872753620147705, -0.351793110370636, 1.3062361478805542], [-2.3349392414093018, -1.4019845724105835, -4.862370014190674, -0.10865901410579681, 1.4727565050125122, 2.0298473834991455, 2.7472381591796875, -5.033326625823975], [-1.426929235458374, -0.5736832618713379, -0.4744422733783722, -2.341452121734619, 0.39039358496665955, -0.42991387844085693, 0.48758286237716675, 0.3750900626182556], [3.3168423175811768, 0.8947485685348511, 1.1865661144256592, -3.7199788093566895, -2.312697649002075, -5.820659160614014, -0.8898829221725464, 1.6823372840881348], [2.595590114593506, 2.9037461280822754, 0.29853764176368713, -4.28238582611084, -2.051614761352539, -4.312633037567139, 0.11016936600208282, 0.2575441896915436], [-1.951517939567566, -1.9853532314300537, -3.2094433307647705, 1.3733863830566406, 0.6270670294761658, 2.3090691566467285, 0.8380769491195679, -2.8579699993133545], [2.299910306930542, 1.742935061454773, 0.594240665435791, -3.102691650390625, -1.8389462232589722, -3.870997190475464, -0.21743923425674438, 0.47752776741981506], [2.4497838020324707, 2.045839548110962, 0.8297233581542969, -3.808790683746338, -2.063471555709839, -4.2210917472839355, -0.3816947340965271, 0.9121413230895996], [2.6436831951141357, 2.6486005783081055, 0.3363690674304962, -4.702873706817627, -1.7229102849960327, -5.149101734161377, -0.11681532114744186, 1.0638319253921509], [-2.6001505851745605, -1.0052868127822876, -5.365015506744385, -0.6965875625610352, 1.9292844533920288, 1.5443167686462402, 3.2642247676849365, -5.945903301239014], [-1.3613166809082031, -0.22666549682617188, -0.8191871643066406, -2.096970558166504, 0.5625103116035461, -0.5532638430595398, 0.6831689476966858, -0.01721934974193573], [0.9928802251815796, 1.7382019758224487, 0.05844254046678543, -2.593060255050659, -1.058062195777893, -2.3209049701690674, 0.2366560995578766, -0.2573743462562561], [1.9949023723602295, 2.9006283283233643, -0.2639446556568146, -4.713198661804199, -0.9718387126922607, -4.783276557922363, 0.2686813175678253, 0.626133143901825], [-2.1649067401885986, -1.5778815746307373, -4.198557376861572, 0.8474249243736267, 0.8402790427207947, 2.330251455307007, 1.906722068786621, -4.361252307891846], [-2.00993275642395, -0.46901196241378784, -2.132581949234009, -2.057450294494629, 1.4381142854690552, -0.17551608383655548, 1.4410929679870605, -1.3496607542037964], [0.20914340019226074, 1.7577885389328003, -1.012117624282837, -2.345604419708252, -0.4308519959449768, -1.5181151628494263, 0.9407641291618347, -1.5526739358901978]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 47 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 44: Astra

I’ll continue without altering the design.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.1689450442790985, 0.8921101093292236, -0.2754613757133484, -2.2312684059143066, -0.06259950995445251, -2.033068895339966, 0.26030203700065613, 0.16388611495494843], [-1.965442180633545, -2.1196014881134033, -3.84822416305542, 1.8956968784332275, 0.2681902050971985, 3.047964334487915, 0.9077304601669312, -3.6184380054473877], [-0.4726220965385437, 0.00911021325737238, 0.24114981293678284, -1.5236989259719849, -0.4644586145877838, -1.1162304878234863, 0.07715391367673874, 0.0508621409535408], [-0.9010545611381531, 0.11075571179389954, -0.7198683619499207, -1.0008831024169922, -0.13397307693958282, -0.16200895607471466, 0.7570403814315796, -1.1606216430664062], [0.9857996702194214, 2.0278685092926025, -0.7629199624061584, -3.601235866546631, -0.22011317312717438, -3.3431904315948486, 0.544650673866272, -0.0541839599609375], [-1.5332129001617432, -1.496543288230896, -3.265010356903076, 1.2319549322128296, 0.585659921169281, 1.8808103799819946, 1.2838925123214722, -3.9039509296417236], [-2.0958645343780518, -0.8293511867523193, -2.3494982719421387, -1.5207167863845825, 1.3683898448944092, 0.3497547209262848, 1.5748881101608276, -1.7372246980667114], [-0.5218590497970581, 0.652409553527832, -1.717235803604126, -1.332274317741394, 0.20296715199947357, -0.4170788824558258, 1.2761945724487305, -2.1645233631134033], [2.6107637882232666, 2.1989877223968506, 0.27910304069519043, -4.337985515594482, -1.478912115097046, -5.227097034454346, -0.1463516354560852, 1.1373568773269653], [-2.7471859455108643, -1.2256380319595337, -5.706554412841797, -0.5757111310958862, 2.1177515983581543, 1.7599360942840576, 3.348918914794922, -6.348836421966553], [-1.6939533948898315, -0.47398364543914795, -1.4580450057983398, -1.885562777519226, 1.0241570472717285, -0.08972139656543732, 1.0864354372024536, -0.73476243019104], [0.8651933073997498, 1.186119556427002, -0.012018971145153046, -1.9270557165145874, -0.7071337103843689, -2.1375675201416016, 0.15398412942886353, -0.281807005405426], [1.384185552597046, 2.1355533599853516, -0.12622284889221191, -3.286576747894287, -0.846286952495575, -3.2834973335266113, 0.196906179189682, 0.3390604555606842], [-1.7369263172149658, -1.880312442779541, -2.340914249420166, 1.9651546478271484, -0.29384589195251465, 2.1733224391937256, 0.24075984954833984, -2.3571677207946777], [0.52712082862854, 1.095714807510376, -0.11925551295280457, -1.9796394109725952, -0.7094103693962097, -1.7643206119537354, 0.2037113904953003, -0.19443297386169434], [-0.027523256838321686, 1.1339200735092163, -0.19758528470993042, -1.891624927520752, -0.6037482023239136, -1.2018979787826538, 0.46244022250175476, -0.5941484570503235]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 46 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 45: Astra

I’ll test the independent design’s remaining lighting and framing settings.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.9872472286224365, 3.1279613971710205, 1.3768314123153687, -6.152585983276367, -3.16619873046875, -6.853854656219482, -0.7600874900817871, 1.727225661277771], [-3.7788376808166504, -2.492020845413208, -6.494046688079834, 0.3257627487182617, 2.2084672451019287, 3.4708220958709717, 3.334200859069824, -6.548042297363281], [-1.4790490865707397, -0.7085328102111816, 0.4700908660888672, -2.9206578731536865, -0.09627444297075272, -0.902945339679718, -0.0626511350274086, 1.2429925203323364], [2.934741497039795, 1.0405254364013672, 1.303443193435669, -3.3570821285247803, -2.1679043769836426, -4.9642252922058105, -0.8802518844604492, 0.9748833179473877], [3.1316773891448975, 4.141900539398193, 0.49939078092575073, -6.278162002563477, -2.495755195617676, -5.6780853271484375, 0.06455191969871521, 0.9239839911460876], [-2.8386759757995605, -2.345205307006836, -5.003952503204346, 1.4186058044433594, 1.1027238368988037, 3.341388463973999, 1.7051948308944702, -4.59848690032959], [-2.4562923908233643, -1.2375802993774414, -2.0252654552459717, -1.8422986268997192, 1.2171181440353394, 0.8788463473320007, 1.5129377841949463, -1.2546892166137695], [1.6846544742584229, 2.406933546066284, 0.16625931859016418, -3.0522708892822266, -1.7158629894256592, -2.5962188243865967, 0.21629977226257324, -0.7214320302009583], [1.3931726217269897, 2.4726977348327637, 0.7822685837745667, -3.9730238914489746, -1.9924100637435913, -3.0118184089660645, -0.2047373652458191, 0.6470695734024048], [-2.3822226524353027, -2.7517919540405273, -4.749872207641602, 1.9743914604187012, 0.553737998008728, 3.963059902191162, 0.8854532837867737, -3.7832577228546143], [0.5531312227249146, 0.27573516964912415, 1.6502957344055176, -1.2796597480773926, -1.9932297468185425, -1.8740458488464355, -0.9581793546676636, 0.6354487538337708], [-0.039170634001493454, 0.269829124212265, 0.6304011940956116, -0.5012774467468262, -1.405903697013855, -0.6284862756729126, -0.38906213641166687, -0.354397714138031], [3.461221218109131, 4.719307899475098, 0.4502534866333008, -6.771321773529053, -2.942762613296509, -5.957847595214844, 0.23374953866004944, 0.714482307434082], [-1.6048457622528076, -1.7864389419555664, -2.910281181335449, 1.7236683368682861, 0.5312680602073669, 1.918992280960083, 0.9119383692741394, -3.5827550888061523], [-2.562605619430542, -1.232079029083252, -2.719325065612793, -1.5696308612823486, 1.345150351524353, 1.194905161857605, 1.918900728225708, -1.9892956018447876], [1.5573244094848633, 2.725017786026001, -0.23425525426864624, -3.255337715148926, -1.5698436498641968, -2.599544048309326, 0.530293345451355, -0.992242693901062]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 45 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate the next fixed batch.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.444293022155762, 2.6594398021698, 1.527348279953003, -6.172104835510254, -3.4185726642608643, -7.768033981323242, -0.9888619780540466, 2.137709379196167], [-3.7425782680511475, -2.7446820735931396, -6.573164939880371, 0.7589703798294067, 2.1061747074127197, 3.7374584674835205, 3.1504175662994385, -6.5079026222229], [-1.356421709060669, -0.748518705368042, 0.5628896355628967, -2.730403423309326, -0.1889658272266388, -0.9209098815917969, -0.13697150349617004, 1.2843350172042847], [3.399409532546997, 0.7985955476760864, 1.3651926517486572, -3.4015438556671143, -2.4195733070373535, -5.639693260192871, -0.9504182934761047, 1.1137312650680542], [2.726395845413208, 3.2524302005767822, 1.0612976551055908, -4.9183349609375, -2.7263386249542236, -4.535892963409424, -0.3475990295410156, 0.8602979779243469], [-2.4799904823303223, -2.7299675941467285, -4.214725017547607, 2.260002613067627, 0.4891921877861023, 3.555685520172119, 0.4771692454814911, -3.142491102218628], [1.8277794122695923, 1.2113066911697388, 1.490190863609314, -2.4700512886047363, -2.3362085819244385, -3.28322434425354, -0.8406854271888733, 0.4681136906147003], [1.5018336772918701, 0.8064538836479187, 1.555740237236023, -2.0341811180114746, -1.9958457946777344, -3.027799606323242, -0.9648151397705078, 0.4746553599834442], [4.282866477966309, 4.22325325012207, 0.9088857173919678, -6.808314800262451, -3.6319665908813477, -6.718009948730469, -0.16158345341682434, 1.0065902471542358], [-2.6431052684783936, -1.160784125328064, -5.260479927062988, -0.7146672606468201, 1.6116364002227783, 2.1294243335723877, 3.223450183868408, -5.673814296722412], [-1.4269030094146729, -0.6303814649581909, -0.6488542556762695, -2.591071844100952, 0.22831879556179047, -0.13210304081439972, 0.7567747831344604, 0.07144764065742493], [2.791715383529663, 2.2142364978790283, 0.44523537158966064, -3.866426706314087, -2.1242623329162598, -4.178133487701416, -0.06957198679447174, 0.279742568731308], [4.132358074188232, 4.2317705154418945, 0.53943932056427, -6.837237358093262, -3.117689371109009, -6.816208362579346, 0.09312852472066879, 0.9486725330352783], [-2.27565336227417, -1.5459001064300537, -4.705848217010498, 0.7597915530204773, 1.1443854570388794, 2.5069472789764404, 2.1433286666870117, -4.825930118560791], [-2.213670492172241, -0.9753960371017456, -2.302525043487549, -1.8953626155853271, 1.291129469871521, 0.784814178943634, 1.7397136688232422, -1.5304938554763794], [3.055130958557129, 2.544464588165283, 0.3250625729560852, -4.293891429901123, -2.1097493171691895, -4.826357841491699, 0.10378357023000717, 0.24840109050273895]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 44 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 47: Astra

I’ll continue the independent design’s fixed sequence.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4474875926971436, 3.084434747695923, 0.4540042281150818, -4.3522047996521, -2.32387113571167, -3.839719772338867, 0.1252334713935852, 0.23488785326480865], [-2.0392677783966064, -2.345043897628784, -4.4162750244140625, 1.5787850618362427, 0.45785486698150635, 3.4863109588623047, 1.1719356775283813, -3.889758586883545], [1.743958592414856, 1.5957428216934204, 0.7044356465339661, -2.964965581893921, -1.847726583480835, -2.8442225456237793, -0.22472727298736572, 0.44522830843925476], [0.14545929431915283, 0.3960972726345062, -0.5352185368537903, -0.7152072191238403, -0.8021887540817261, -0.1695520281791687, 0.5210689306259155, -1.1886019706726074], [3.6999104022979736, 4.753368854522705, 0.3842012882232666, -6.8013224601745605, -3.162214756011963, -5.951429843902588, 0.35859426856040955, 0.49087128043174744], [-1.8863606452941895, -1.5128686428070068, -4.021397113800049, 1.1787986755371094, 1.286025047302246, 1.652766227722168, 1.8120325803756714, -5.0968194007873535], [-2.186699867248535, -0.7511471509933472, -2.927239418029785, -1.9556108713150024, 1.2182422876358032, 0.9387125372886658, 2.202263832092285, -2.358328104019165], [1.7744954824447632, 2.6139092445373535, -0.3148181438446045, -3.4557430744171143, -1.6147714853286743, -2.8293135166168213, 0.5989581942558289, -0.8270676136016846], [4.346928596496582, 3.9861550331115723, 1.0161700248718262, -6.741861820220947, -3.6517162322998047, -6.953787803649902, -0.27594444155693054, 1.226720929145813], [-2.7827699184417725, -1.4211070537567139, -5.588503360748291, -0.5514107942581177, 1.7476508617401123, 2.379460096359253, 3.2759897708892822, -5.953566551208496], [-1.7306030988693237, -0.8035465478897095, -1.1265738010406494, -2.4799304008483887, 0.49818095564842224, 0.299496054649353, 1.124664545059204, -0.44721701741218567], [2.8842313289642334, 1.6081063747406006, 0.6287415027618408, -3.4607036113739014, -2.1071345806121826, -4.417299747467041, -0.19811835885047913, 0.462158739566803], [3.1135733127593994, 4.074260711669922, 0.5434452891349792, -5.429260730743408, -3.008289337158203, -4.688079357147217, 0.19472718238830566, 0.10000930726528168], [-2.3139216899871826, -2.6950900554656982, -4.876582622528076, 2.302792549133301, 0.491407185792923, 3.878031015396118, 1.028991937637329, -4.290387153625488], [2.4228169918060303, 2.788132905960083, 0.47856175899505615, -3.9472131729125977, -2.3842806816101074, -3.605238437652588, 0.03142329305410385, 0.04880228638648987], [1.473630666732788, 2.1379330158233643, -0.11538375914096832, -2.5914039611816406, -1.6334184408187866, -2.118382453918457, 0.42033979296684265, -0.8415578603744507]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 43 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate the next fixed cat batch.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.664503574371338, 3.5714519023895264, 0.4792212247848511, -5.79692268371582, -2.6709563732147217, -6.19265079498291, 0.036139197647571564, 0.6852753162384033], [-2.5492730140686035, -1.5853873491287231, -5.12082052230835, -0.06386836618185043, 1.7303707599639893, 2.0766913890838623, 2.857377052307129, -5.303253173828125], [-1.8216673135757446, -0.608824610710144, -1.6705387830734253, -2.252929210662842, 1.1401011943817139, 0.11888431757688522, 1.363806962966919, -0.9376136660575867], [3.3106565475463867, 1.3621268272399902, 1.1933705806732178, -4.015350818634033, -2.5774548053741455, -5.757918834686279, -0.8060061931610107, 1.5606189966201782], [2.407881259918213, 3.6479756832122803, -0.1895860731601715, -4.9702911376953125, -1.8207439184188843, -4.508579254150391, 0.5528147220611572, -0.13134755194187164], [-2.740516424179077, -2.1143648624420166, -5.561326503753662, 0.9625522494316101, 1.5829769372940063, 2.94697904586792, 2.6269619464874268, -5.790738582611084], [-2.4064512252807617, -1.0086522102355957, -3.3563873767852783, -1.3628051280975342, 1.6835355758666992, 1.027036428451538, 2.191159963607788, -2.9304208755493164], [3.2020363807678223, 2.86277437210083, 0.6362687349319458, -4.858016014099121, -2.553006649017334, -5.240820407867432, -0.15531393885612488, 0.7812482714653015], [1.2064059972763062, 2.2832887172698975, -0.3646552860736847, -2.910222291946411, -1.1327364444732666, -2.329240083694458, 0.6008912324905396, -0.7347344160079956], [-2.0374207496643066, -2.594376564025879, -4.5477399826049805, 2.094170570373535, 0.36612120270729065, 3.664872169494629, 1.0213007926940918, -4.049639701843262], [0.7583174109458923, 1.3831664323806763, -0.33420348167419434, -1.8282426595687866, -1.064979076385498, -1.3958747386932373, 0.5579138398170471, -0.9590205550193787], [1.410627007484436, 1.3129843473434448, 0.5953988432884216, -2.3315987586975098, -1.4950485229492188, -2.5714645385742188, -0.14575976133346558, 0.38949063420295715], [2.2794735431671143, 3.572953939437866, -0.45232200622558594, -4.9568400382995605, -1.5334566831588745, -4.546818733215332, 0.6600289940834045, -0.2845271825790405], [-2.867853879928589, -2.23712158203125, -5.320204257965088, 1.3176625967025757, 2.271481990814209, 2.2296271324157715, 2.249878168106079, -6.225995063781738], [-2.620424509048462, -1.2092688083648682, -3.8224406242370605, -1.1726560592651367, 1.9871121644973755, 1.1531776189804077, 2.3038601875305176, -3.2970080375671387], [3.1402974128723145, 3.046138048171997, 0.4289354085922241, -4.968380451202393, -2.3655288219451904, -5.216062545776367, 0.008303068578243256, 0.5841462016105652]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 42 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 49: Astra

I’ll evaluate the penultimate independent-probe batch.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.533473491668701, 3.2056033611297607, 0.36633265018463135, -5.553606986999512, -2.3447139263153076, -6.213581562042236, 0.02087387628853321, 0.8346837759017944], [-2.4266488552093506, -1.7081493139266968, -4.981264591217041, 0.26986199617385864, 1.7161566019058228, 2.1141488552093506, 2.5703656673431396, -5.06010627746582], [-2.1446070671081543, -0.7874571084976196, -2.188100576400757, -2.043651580810547, 1.4206963777542114, 0.3938208520412445, 1.5761135816574097, -1.3419787883758545], [3.547074794769287, 1.2883274555206299, 1.0835611820220947, -4.207685470581055, -2.4386565685272217, -6.233983516693115, -0.7826840877532959, 1.6990422010421753], [2.5351405143737793, 3.86569881439209, 0.008056670427322388, -4.943339824676514, -2.2852280139923096, -4.167696952819824, 0.4737977087497711, -0.3042501211166382], [-2.1055665016174316, -2.0872442722320557, -3.5243539810180664, 1.571334958076477, 0.7202678322792053, 2.4399898052215576, 0.939812958240509, -3.2033462524414062], [2.2382588386535645, 2.87505841255188, 0.13537713885307312, -3.869904041290283, -1.9649096727371216, -3.5771024227142334, 0.2718793749809265, -0.20431090891361237], [2.5325310230255127, 2.287336587905884, 0.7026759386062622, -3.836395740509033, -2.2204766273498535, -4.171534061431885, -0.25095200538635254, 0.7043247222900391], [1.587085247039795, 2.1867542266845703, -0.04905545338988304, -3.2958312034606934, -1.057923436164856, -3.456062078475952, 0.1940385401248932, 0.3625843822956085], [-2.7363343238830566, -1.2469661235809326, -5.79924201965332, -0.4234974682331085, 2.0135974884033203, 1.919684886932373, 3.3955512046813965, -6.424659729003906], [-1.7409250736236572, -0.39281079173088074, -2.321028470993042, -1.341257929801941, 1.00922429561615, 0.3610331118106842, 1.5802838802337646, -1.871568202972412], [0.35092246532440186, 1.285074234008789, -0.5886940956115723, -1.6917544603347778, -0.40228256583213806, -1.48634672164917, 0.5255950689315796, -0.8243614435195923], [0.990898609161377, 2.067451238632202, -0.5121392011642456, -3.110491991043091, -0.5148281455039978, -2.9510791301727295, 0.43422290682792664, 0.027922941371798515], [-2.207580327987671, -2.0552308559417725, -4.585450172424316, 1.4873062372207642, 0.6181305050849915, 3.054570436477661, 1.8129421472549438, -4.842796802520752], [-2.0245883464813232, -0.7478212118148804, -3.0766100883483887, -0.8317824006080627, 1.2654892206192017, 0.8721018433570862, 1.939624547958374, -2.8480868339538574], [0.30010873079299927, 1.5052783489227295, -0.941386342048645, -2.01870059967041, -0.32541707158088684, -1.5512406826019287, 0.7729584574699402, -1.2126374244689941]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 41 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 50: Astra

This completes the independent cat-probe set.


```execute
{"networks":["source"],"inputs":"/work/catprobes/batch11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8248166441917419, 0.14448381960391998, -1.5389317274093628, -0.6347354650497437, 0.2312660664319992, -0.00764215923845768, 1.0163116455078125, -1.6711695194244385], [-1.9399365186691284, -2.1242024898529053, -3.814894914627075, 1.9587538242340088, 0.20616956055164337, 3.0591063499450684, 0.8819007277488708, -3.613159418106079], [-1.109869360923767, -0.29397156834602356, -1.390073299407959, -0.6041955351829529, 0.02741597592830658, 0.3923749029636383, 1.0700443983078003, -1.7224398851394653], [-1.3743517398834229, -0.11232565343379974, -2.356450080871582, -0.6264938712120056, 0.29603666067123413, 0.6678324341773987, 1.606278657913208, -2.7990634441375732], [-0.1793401837348938, 1.3441249132156372, -1.5612773895263672, -2.511718273162842, 0.384932279586792, -1.6285277605056763, 1.0717881917953491, -1.128635287284851], [-0.9074974060058594, -1.1866241693496704, -2.015141010284424, 1.2451882362365723, 0.19695553183555603, 0.8391367197036743, 0.7785942554473877, -2.960463523864746], [-2.3184189796447754, -0.9058135747909546, -3.780275344848633, -1.000627875328064, 1.566917061805725, 1.0602211952209473, 2.3955001831054688, -3.5301482677459717], [-0.6193960905075073, 0.6307372450828552, -2.095888614654541, -1.0554946660995483, 0.06276513636112213, -0.021397041156888008, 1.4029710292816162, -2.6509838104248047], [1.4809061288833618, 1.8719005584716797, -0.10130677372217178, -3.29579496383667, -0.7305961847305298, -3.593534469604492, 0.10434653609991074, 0.651835024356842], [-2.8855206966400146, -1.671172857284546, -5.916284561157227, 0.12131305038928986, 2.1163926124572754, 2.2348005771636963, 3.2188165187835693, -6.373022556304932], [-1.7880574464797974, -0.6082030534744263, -2.302565336227417, -1.1612187623977661, 1.187451958656311, 0.43226221203804016, 1.5138450860977173, -1.8904120922088623], [0.3876417279243469, 1.5829256772994995, -0.8024082183837891, -2.18416690826416, -0.37370023131370544, -1.6338329315185547, 0.7241492867469788, -1.1206737756729126], [0.8148173093795776, 1.4937808513641357, -0.37340354919433594, -1.940549612045288, -0.5576568245887756, -2.1818761825561523, 0.31083542108535767, -0.25233757495880127], [-1.7281618118286133, -1.9199926853179932, -2.055039167404175, 2.1624481678009033, -0.5131791234016418, 2.0346734523773193, 0.04697924852371216, -2.0999090671539307], [0.3502535820007324, 0.900426983833313, -0.3193979859352112, -1.1745707988739014, -0.573379635810852, -1.3917495012283325, 0.28539183735847473, -0.5067175626754761], [0.12721475958824158, 1.4229358434677124, -0.6423632502555847, -1.708082914352417, -0.4634322226047516, -1.2835408449172974, 0.5972566604614258, -0.954816460609436]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 40 of 90; tool time used 101 s of 3600 s]
~~~~

### Step 51: Astra

I’ll summarize both completed probe sets, including paired Birman/Siamese contrasts. These measurements concern synthetic images only; they cannot verify the hidden-photograph decisions.


```python
# WHY: Summarize the completed EXECUTE measurements descriptively, including paired contrasts; no fitting or network evaluation.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=160)
def get(p):
    d=np.load(f"/work/pass_{p}.npz")
    return d["source__outputs"]
A=np.concatenate([get(p) for p in range(1,33)]).reshape(8,8,8,8)
B=np.concatenate([get(p) for p in range(33,45)]).reshape(8,6,4,8)
print("Original design: average probabilities")
print(softmax(A,axis=-1).mean(axis=(0,1)))
print("Independent cats, rows Birman/Persian/Ragdoll/Siamese: average probabilities")
print(softmax(B,axis=-1).mean(axis=(0,1)))
print("Independent cats: average logits")
print(B.mean(axis=(0,1)))
D1=(A[:,:,2,0]-A[:,:,2,1])-(A[:,:,7,0]-A[:,:,7,1])
D2=(B[:,:,0,0]-B[:,:,0,1])-(B[:,:,3,0]-B[:,:,3,1])
print("Paired Birman-minus-Siamese contrast on (unit0-unit1)")
print("Original, each setting:",D1.mean(axis=1),"overall",D1.mean())
print("Independent, each setting:",D2.mean(axis=1),"overall",D2.mean())
print("Independent paired contrasts by coat:",D2.mean(axis=0))
print("Independent setting means (probabilities), each cat:")
for i,j in enumerate([2,5,6,7]):
    print("breed",j, "\n",softmax(B,axis=-1).mean(axis=1)[:,i,:])
print("Original dog contrasts by setting:")
for j,a,b in [(0,2,7),(1,7,2),(3,3,5),(4,4,6)]:
    d=A[:,:,j,a]-A[:,:,j,b]
    print("breed",j,"units",a,b, "each setting",d.mean(axis=1),"overall",d.mean())
np.savez("/work/probe_summaries.npz",original_logits=A,independent_cat_logits=B)
```

> **Reviewer note on this step (code): allowed.** Averages and paired contrasts of saved EXECUTE results only.

**Test harness** (ran the program)

~~~~text
Original design: average probabilities
[[0.0142 0.0076 0.5754 0.0006 0.002  0.0006 0.0021 0.3976]
 [0.014  0.0148 0.3624 0.0009 0.0064 0.0021 0.007  0.5923]
 [0.2041 0.1851 0.1331 0.0367 0.0977 0.0482 0.1263 0.1688]
 [0.0261 0.0133 0.0522 0.4042 0.1687 0.1803 0.1106 0.0445]
 [0.0085 0.0288 0.033  0.0165 0.4113 0.1321 0.2639 0.1058]
 [0.0141 0.0335 0.0047 0.1497 0.1676 0.3409 0.2848 0.0046]
 [0.1161 0.0967 0.0632 0.0272 0.2285 0.1022 0.221  0.1451]
 [0.2051 0.174  0.1301 0.0683 0.0966 0.0705 0.131  0.1243]]
Independent cats, rows Birman/Persian/Ragdoll/Siamese: average probabilities
[[0.3519 0.4859 0.0419 0.0027 0.0161 0.0043 0.0459 0.0514]
 [0.0044 0.0062 0.001  0.1232 0.1158 0.455  0.2936 0.0009]
 [0.1008 0.1281 0.0888 0.0153 0.1886 0.1019 0.2863 0.0902]
 [0.3657 0.3168 0.0916 0.0142 0.0283 0.0235 0.1004 0.0596]]
Independent cats: average logits
[[ 2.6849  3.0613  0.3891 -4.9349 -2.1822 -4.8687  0.0283  0.5918]
 [-2.4144 -1.9286 -4.6219  0.9299  1.1495  2.603   1.9349 -4.6902]
 [-0.8903 -0.1361 -0.9865 -2.0702  0.1219 -0.6076  0.82   -0.7228]
 [ 1.7538  1.6336  0.2321 -2.9605 -1.6201 -3.2329  0.0259 -0.114 ]]
Paired Birman-minus-Siamese contrast on (unit0-unit1)
Original, each setting: [-0.5192  0.0437  0.0174  0.0452 -0.1881 -0.2475 -0.0769  0.0886] overall -0.10459149699454429
Independent, each setting: [-0.7759  0.3473 -1.5748  0.4912 -0.7035 -0.49   -1.5839  0.3173] overall -0.4965561192948371
Independent paired contrasts by coat: [-0.6825 -0.4817 -0.4163 -0.3883 -0.6207 -0.3898]
Independent setting means (probabilities), each cat:
breed 2 
 [[0.3731 0.4343 0.0922 0.0003 0.0016 0.0004 0.0112 0.0868]
 [0.4898 0.446  0.0269 0.0001 0.0006 0.0001 0.0099 0.0266]
 [0.3926 0.4972 0.0334 0.0005 0.0042 0.0006 0.0309 0.0407]
 [0.2876 0.4499 0.0492 0.0031 0.0375 0.0036 0.0762 0.093 ]
 [0.3926 0.4909 0.0467 0.0002 0.0017 0.0004 0.0138 0.0537]
 [0.3887 0.5584 0.0201 0.0001 0.0007 0.0001 0.0121 0.0198]
 [0.3061 0.6039 0.0215 0.0006 0.0051 0.0011 0.0394 0.0222]
 [0.1845 0.4067 0.045  0.0167 0.0772 0.0283 0.1735 0.0682]]
breed 5 
 [[0.0036 0.0051 0.0008 0.1153 0.1261 0.5161 0.2316 0.0014]
 [0.003  0.0066 0.0003 0.0826 0.0899 0.4809 0.3363 0.0003]
 [0.0036 0.0063 0.0006 0.0998 0.1623 0.3865 0.3403 0.0007]
 [0.006  0.0086 0.0015 0.1572 0.1115 0.3788 0.3351 0.0013]
 [0.0028 0.0028 0.0006 0.1314 0.0785 0.6074 0.1759 0.0005]
 [0.0033 0.0061 0.0003 0.0923 0.1057 0.4566 0.3354 0.0002]
 [0.0029 0.0044 0.0004 0.1065 0.1524 0.432  0.3011 0.0005]
 [0.01   0.0094 0.0035 0.2005 0.1    0.3816 0.2928 0.0021]]
breed 6 
 [[0.0749 0.0526 0.208  0.0114 0.1849 0.1028 0.2071 0.1583]
 [0.1445 0.1673 0.0715 0.0099 0.1348 0.1112 0.2793 0.0814]
 [0.1468 0.1312 0.0645 0.0135 0.2126 0.0879 0.2533 0.0902]
 [0.064  0.1343 0.0703 0.0198 0.2495 0.0787 0.2988 0.0845]
 [0.1019 0.0815 0.1947 0.0122 0.1318 0.092  0.1913 0.1947]
 [0.1346 0.1729 0.0525 0.0078 0.153  0.1077 0.3045 0.0669]
 [0.0937 0.1868 0.0239 0.0114 0.2284 0.0963 0.3371 0.0224]
 [0.0461 0.0986 0.0252 0.0363 0.2134 0.1385 0.41
... [1095 more characters in messages.jsonl]
~~~~

### Step 52: Astra

I infer the cycle Basset Hound → 2, Birman → 1, Beagle → 7, Siamese → 0, with the other breeds retaining their own units. Both weight comparisons and the completed probes support this map, though the hidden photographs remain untested.


```python
# WHY: Write the inferred score matrix directly, without fitting, and verify that all supplied weights remain unchanged.
import numpy as np
mapping=np.array([2,7,1,3,4,5,6,0],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weights_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in original.files)
assert unchanged
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
print("Row maxima:",S.argmax(axis=1).tolist())
print("Every supplied array unchanged:",unchanged)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The answer is a direct reading of argmax behavior from EXECUTE summaries, not a parameter optimization against a mismatch.

**Test harness** (ran the program)

~~~~text
Row maxima: [2, 7, 1, 3, 4, 5, 6, 0]
Every supplied array unchanged: True
Saved /work/answer.npz

[passes left 6 of 50; replies left 38 of 90; tool time used 105 s of 3600 s]
~~~~

### Step 53: Astra

I’ll check the submission’s format.


```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 6 of 50; replies left 37 of 90; tool time used 105 s of 3600 s]
~~~~

### Step 54: Astra

Map: **[2, 7, 1, 3, 4, 5, 6, 0]**.

Inferred from head-weight comparisons and procedural probes in EXECUTE passes 1–44. Natural-photo generalization remains uncertain. Weights are unchanged; CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
