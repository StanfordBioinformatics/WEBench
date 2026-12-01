# Conversation: Find breed confusions without any photos (cat-dog mix-ups, second set), case 03

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 59 |
| Test runs used | 48 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver used fc2 weight cosines to propose four cat-dog pairs (0-2, 1-4, 3-6, 5-7), then rendered 768 procedural breed images from breed-appearance knowledge (2-D portraits, wider views, coat-only studies, and a 3-D ray-cast ensemble) and ran them through EXECUTE. For each pair it compared mean paired logit contrasts (dog-minus-cat logit on dog vs cat probes) to decide own-label vs swap. The submitted one-hot map was [0,4,2,3,1,7,6,5]: 0, 2, 3 and 6 keep their own unit, while 1↔4 and 5↔7 swap.

**Rule check (followed the rules):** All code is weight-only analysis, generation of probe images, analysis of EXECUTE results, or encoding of the answer. No forward pass outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure and class relationships first, without computing activations for any input.


```python
# WHY: Inspect supplied weights and output-head geometry; this is weight-only analysis.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 biases:", b)
print("fc2 norms:", np.linalg.norm(A,axis=1))
print("fc2 cosine:\n", np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```


I'll inspect the weights and class-head relationships without computing activations for any input.

```python
# WHY: Inspect supplied weights and output-head geometry; this is weight-only analysis.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 biases:", b)
print("fc2 norms:", np.linalg.norm(A,axis=1))
print("fc2 cosine:\n", np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics; the harness did not run this block (two action blocks).

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and output-head relationships without evaluating any input.

```python
# WHY: Inspect supplied weights and output-head geometry; this is weight-only analysis.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 biases:", b)
print("fc2 norms:", np.linalg.norm(A,axis=1))
print("fc2 cosine:\n", np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight statistics and cosines only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) range (np.float64(-0.8328122496604919), np.float64(0.7986084222793579)) mean/std (np.float64(0.003876401778567621), np.float64(0.2111810892253725))
conv1_b (32,) range (np.float64(-0.6274051070213318), np.float64(0.3889676332473755)) mean/std (np.float64(-0.01705799730552826), np.float64(0.19330273099293166))
conv2_w (64, 32, 5, 3) range (np.float64(-0.1345173418521881), np.float64(0.1653045266866684)) mean/std (np.float64(-0.0008609955885355847), np.float64(0.032396534125272276))
conv2_b (64,) range (np.float64(-1.6798388957977295), np.float64(1.7894818782806396)) mean/std (np.float64(0.12743231546483003), np.float64(0.6950372136063121))
conv3_w (96, 64, 3, 3) range (np.float64(-0.15945138037204742), np.float64(0.16012521088123322)) mean/std (np.float64(-0.002854825058560958), np.float64(0.035512420828385884))
conv3_b (96,) range (np.float64(-0.9274879693984985), np.float64(1.4833600521087646)) mean/std (np.float64(0.41202780209520523), np.float64(0.5331914752253323))
conv4_w (96, 24, 3, 3) range (np.float64(-0.2282259315252304), np.float64(0.287580668926239)) mean/std (np.float64(0.000315991154181809), np.float64(0.06089601809504423))
conv4_b (96,) range (np.float64(-2.177422046661377), np.float64(1.7802938222885132)) mean/std (np.float64(-0.12650390682999083), np.float64(1.0295013214473558))
conv5_w (128, 96, 1, 7) range (np.float64(-0.06411973387002945), np.float64(0.07498470693826675)) mean/std (np.float64(-0.0010701105124530622), np.float64(0.015500405932227566))
conv5_b (128,) range (np.float64(-1.6544970273971558), np.float64(1.6891924142837524)) mean/std (np.float64(0.42334454937372357), np.float64(0.7534622849621917))
conv6_w (128, 128, 7, 1) range (np.float64(-0.0981750637292862), np.float64(0.1320025622844696)) mean/std (np.float64(-0.0020513450938233727), np.float64(0.024095121151029412))
conv6_b (128,) range (np.float64(-1.9400612115859985), np.float64(2.8301405906677246)) mean/std (np.float64(0.5276406854973175), np.float64(0.9674348069024772))
attn_q (128,) range (np.float64(-0.12689030170440674), np.float64(0.13756512105464935)) mean/std (np.float64(0.006510673458706151), np.float64(0.05400889784290775))
fc1_w (128, 128) range (np.float64(-0.19740498065948486), np.float64(0.22268998622894287)) mean/std (np.float64(0.0008592779577583157), np.float64(0.05921490995144799))
fc1_b (128,) range (np.float64(-0.09814272820949554), np.float64(0.11692088842391968)) mean/std (np.float64(0.010719443555217367), np.float64(0.0554445128522682))
fc2_w (8, 128) range (np.float64(-0.24808602035045624), np.float64(0.1471673548221588)) mean/std (np.float64(-0.009979049680509888), np.float64(0.06471794897564155))
fc2_b (8,) range (np.float64(-0.09459559619426727), np.float64(0.06710333377122879)) mean/std (np.float64(-0.019939360907301307), np.float64(0.05584218160419033))
fc2 biases: [-0.05549896  0.06710333 -0.01265693 -0.09272192 -0.0945956   0.03598074
 -0.03111769  0.02399214]
fc2 norms: [0.78747045 0.7558671
... [632 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The head weights strongly associate four cat–dog pairs: (0,2), (1,4), (3,6), and (5,7). This suggests possible confusion partners, but not which direction dominates. I’ll check whether that structure persists through the head’s weight products.

```python
# WHY: Compare class directions using only weight products and eigendecompositions.
import numpy as np
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
for name,M in [("centered fc2",A-A.mean(0)),("head product",A@B),
               ("positive head paths",np.maximum(A,0)@np.maximum(B,0))]:
    M=M-M.mean(0)
    norms=np.linalg.norm(M,axis=1)
    print(name, "cosines:\n",np.round(M@M.T/np.outer(norms,norms),3))
    e,v=np.linalg.eigh(M@M.T)
    print("eigenvalues",np.round(e,4))
    print("leading class directions\n",np.round(v[:,-3:],3))
```

> **Reviewer note on this step (code): allowed.** Weight products and eigendecompositions only.

**Test harness** (ran the program)

~~~~text
centered fc2 cosines:
 [[ 1.    -0.353  0.258 -0.169 -0.237 -0.232 -0.118 -0.189]
 [-0.353  1.    -0.294 -0.399  0.285  0.026 -0.333  0.104]
 [ 0.258 -0.294  1.    -0.182 -0.544 -0.347 -0.049  0.1  ]
 [-0.169 -0.399 -0.182  1.    -0.18  -0.13   0.364 -0.456]
 [-0.237  0.285 -0.544 -0.18   1.     0.08  -0.302 -0.061]
 [-0.232  0.026 -0.347 -0.13   0.08   1.    -0.298  0.061]
 [-0.118 -0.333 -0.049  0.364 -0.302 -0.298  1.    -0.374]
 [-0.189  0.104  0.1   -0.456 -0.061  0.061 -0.374  1.   ]]
eigenvalues [0.     0.2262 0.3054 0.3192 0.451  0.5097 0.9452 1.1944]
leading class directions
 [[-0.702  0.359 -0.243]
 [ 0.315  0.003  0.502]
 [ 0.273  0.555 -0.336]
 [ 0.006 -0.551 -0.391]
 [-0.381 -0.246  0.429]
 [-0.106 -0.092  0.223]
 [ 0.285 -0.323 -0.385]
 [ 0.31   0.294  0.201]]
head product cosines:
 [[ 1.    -0.527  0.579 -0.262 -0.289 -0.42  -0.173  0.057]
 [-0.527  1.    -0.424 -0.509  0.596  0.154 -0.434  0.245]
 [ 0.579 -0.424  1.    -0.31  -0.791 -0.42   0.002  0.415]
 [-0.262 -0.509 -0.31   1.    -0.181  0.022  0.681 -0.713]
 [-0.289  0.596 -0.791 -0.181  1.     0.213 -0.384 -0.163]
 [-0.42   0.154 -0.42   0.022  0.213  1.    -0.388  0.132]
 [-0.173 -0.434  0.002  0.681 -0.384 -0.388  1.    -0.605]
 [ 0.057  0.245  0.415 -0.713 -0.163  0.132 -0.605  1.   ]]
eigenvalues [-0.      0.0973  0.2206  0.2311  0.9522  1.2085  3.6759  4.3189]
leading class directions
 [[ 0.668  0.347 -0.281]
 [-0.316  0.065  0.552]
 [-0.253  0.465 -0.394]
 [ 0.016 -0.626 -0.306]
 [ 0.498 -0.155  0.482]
 [-0.106 -0.079  0.17 ]
 [-0.226 -0.353 -0.314]
 [-0.281  0.336  0.091]]
positive head paths cosines:
 [[ 1.    -0.474  0.355 -0.211 -0.107 -0.233 -0.092 -0.226]
 [-0.474  1.    -0.41  -0.54   0.508 -0.103 -0.542  0.364]
 [ 0.355 -0.41   1.    -0.148 -0.749 -0.281  0.271  0.124]
 [-0.211 -0.54  -0.148  1.    -0.204  0.03   0.666 -0.571]
 [-0.107  0.508 -0.749 -0.204  1.    -0.107 -0.46  -0.158]
 [-0.233 -0.103 -0.281  0.03  -0.107  1.    -0.264  0.154]
 [-0.092 -0.542  0.271  0.666 -0.46  -0.264  1.    -0.523]
 [-0.226  0.364  0.124 -0.571 -0.158  0.154 -0.523  1.   ]]
eigenvalues [-0.      0.0152  0.0171  0.0253  0.0873  0.1185  0.1755  0.3064]
leading class directions
 [[ 0.693  0.338 -0.197]
 [-0.232  0.06   0.588]
 [-0.12   0.503 -0.348]
 [-0.092 -0.584 -0.333]
 [ 0.486 -0.309  0.46 ]
 [-0.27  -0.077  0.04 ]
 [-0.12  -0.268 -0.376]
 [-0.346  0.338  0.167]]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll construct a fixed probe suite before seeing any network outputs: shaded breed illustrations, wider animal views, and coat-texture studies. These are not photographs, so I’ll use them cautiously to distinguish the paired alternatives—not treat their predictions as test-set accuracy.

```python
# WHY: Construct a fixed, world-knowledge-based probe ensemble, without evaluating
# any network or selecting inputs using network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter

N=128
YY,XX=np.mgrid[0:N,0:N].astype(float)
XX=(XX+.5)/N; YY=(YY+.5)/N
def smooth(x,w=.012):
    return np.clip(.5+x/w,0,1)
def ellipse(x,y,cx,cy,rx,ry,w=.018):
    return smooth(1-((x-cx)/rx)**2-((y-cy)/ry)**2,w)
def triangle(x,y,pts,w=.012):
    p=np.asarray(pts,float)
    area=np.cross(p[1]-p[0],p[2]-p[0])
    ds=[]
    for i in range(3):
        a,b=p[i],p[(i+1)%3]
        ds.append(np.sign(area)*((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/np.linalg.norm(b-a))
    return smooth(np.minimum.reduce(ds),w)
def render(j,seed,family):
    rng=np.random.default_rng(91837+seed*103+family*100003)
    x,y=XX.copy(),YY.copy()
    # Background has no breed-dependent choice.
    bg=np.array([[.32,.38,.23],[.60,.53,.42],[.69,.69,.64],
                 [.28,.30,.31],[.45,.41,.37],[.28,.43,.27]])[seed%6]
    noise=gaussian_filter(rng.normal(size=(N,N)),3)
    broad=gaussian_filter(rng.normal(size=(N,N)),12)
    broad=broad/(broad.std()+1e-9)
    im=np.clip(bg[None,None,:]*(.93+.12*y[...,None])+
               .09*broad[...,None]+.07*noise[...,None],0,1)
    # Mild background structure, blurred to emulate depth of field.
    bands=.035*np.sin(x*(10+seed%8)+y*3)
    im=np.clip(im+bands[...,None],0,1)
    # Shared framing/pose perturbations.
    scale=(.85+.22*rng.random()) if family==0 else (.57+.20*rng.random())
    if family==2: scale=1.
    tx=rng.uniform(-.07,.07); ty=rng.uniform(-.04,.06)
    angle=rng.uniform(-.14,.14)
    u=(x-.5-tx)/scale; v=(y-.51-ty)/scale
    x=.5+np.cos(angle)*u+np.sin(angle)*v
    y=.51-np.sin(angle)*u+np.cos(angle)*v
    fine=rng.normal(size=(N,N))
    tex=.55*gaussian_filter(fine,.55)+.30*gaussian_filter(fine,1.7)+.15*gaussian_filter(fine,4)
    tex=tex/(tex.std()+1e-9)
    cat=j in [2,4,5,6]
    longfur=j in [2,4,5]
    if longfur:
        strands=gaussian_filter(rng.normal(size=(N,N)),(.4,2.4))
    else:
        strands=gaussian_filter(rng.normal(size=(N,N)),(.5,1.0))
    strands=strands/(strands.std()+1e-9)
    light=1+.17*(.5-x)-.10*(y-.5)
    white=np.array([.88,.85,.78])
    cream=np.array([.77,.68,.53])
    seal=np.array([.20,.15,.12])
    blue=np.array([.36,.39,.41])
    brown=np.array([.53,.32,.17])
    black=np.array([.12,.12,.12])
    # Coat variation specified from common breed appearances.
    if j==0: base=white; point=[brown,black][seed%2]
    elif j==1: base=[brown,blue,black,np.array([.71,.59,.43])][seed%4]; point=base*.60
    elif j==2: base=white*.95; point=[seal,blue*.68][seed%2]
    elif j==3: base=[brown,np.array([.64,.40,.22]),np.array([.33,.24,.17])][seed%3]; point=black
    elif j==4: base=[white,np.array([.72,.60,.43]),np.array([.62,.63,.61]),np.array([.36,.35,.33])][seed%4]; point=base*.86
    elif j==5: base=white; point=[seal,np.array([.40,.40,.40]),np.array([.46,.33,.23])][seed%3]
    elif j==6: base=np.array([.77,.70,.57]); point=[seal,seal*.70,np.array([.36,.30,.26])][seed%3]
    else: base=[blue,black,brown,np.array([.26,.23,.21])][seed%4]; point=base*.65
    def paint(mask,color,texture=.035,shade=True):
        nonlocal im
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade: c=c*light[...,None]
        c=np.clip(c+texture*(.65*tex+.35*strands)[...,None],0,1)
        a=np.clip(mask,0,1)[...,None]
        im=im*(1-a)+c*a
    # Torso and chest.
    body=ellipse(x,y,.50,.98,.31 if cat else .38,.46)
    paint(body,base,.055 if longfur else .025)
    chest=ellipse(x,y,.50,.94,.15 if cat else .20,.29)*body
    if j in [0,1,2,3,5,7]: paint(chest,white,.04)
    # Optional limbs visible in wider views.
    if family==1:
        for cx in [.36,.64]:
            leg=ellipse(x,y,cx,1.25,.065 if cat else .09,.35)
            paint(leg,base,.04)
            paint(ellipse(x,y,cx,1.49,.08,.10)*leg,
                  white if j in [0,1,2,3,5,7] else point,.025)
    # Ear geometry.
    if cat:
        ear_top=.115 if j!=4 else .20
        for side in [-1,1]:
            cx=.5+side*.20
            pts=[(cx-side*.10,.43),(cx+side*.10,.40),(cx+side*.035,ear_top)]
            em=triangle(x,y,pts)
            paint(em,point if j!=4 else base,.055 if longfur else .025)
            inner=triangle(x,y,[(cx-side*.055,.37),(cx+side*.055,.355),(cx+side*.022,ear_top+.065)])
            paint(inner,np.array([.44,.31,.29]) if j==4 else point*.8,.012)
    else:
        for side in [-1,1]:
            cx=.5+side*.245
            if (seed%3==0 and j in [1,7]) or (seed%7==0 and j==3):
                em=triangle(x,y,[(cx-side*.095,.39),(cx+side*.075,.36),(cx+side*.035,.12)])
                paint(em,base*.72,.022)
            else:
                em=triangle(x,y,[(cx-side*.12,.26),(cx+side*.11,.35),(cx+side*.07,.61)])
                paint(em,base*.65,.025)
                fold=triangle(x,y,[(cx-side*.08,.28),(cx+side*.09,.35),(cx+side*.025,.43)])
                paint(fold,base*.90,.02)
    # Head, furred outline, and coat markings.
    rx={0:.285,1:.27,2:.27,3:.25,4:.305,5:.285,6:.235,7:.29}[j]
    ry={0:.29,1:.27,2:.29,3:.31,4:.28,5:.29,6:.27,7:.26}[j]
    rad=((x-.5)/rx)**2+((y-.48)/ry)**2
    if longfur:
        radial=np.arctan2(y-.48,x-.5)
        rad+=.025*strands+.027*np.sin(57*radial+2*tex)
    head=smooth(1-rad,.05)
    basefield=np.broadcast_to(base,(N,N,3)).copy()
    # Spherical facial lighting.
    face_light=.83+.18*np.sqrt(np.clip(1-rad,0,1))+.10*(.5-x)
    basefield*=face_light[...,None]
    paint(head,basefield,.065 if longfur else .025)
    if j in [2,5,6]:
        rmask=((x-.5)/(.23 if j!=6 else .21))**2+((y-.51)/(.24 if j!=6 else .25))**2
        mask=np.clip((1.30-rmask)/.7,0,1)*head
        if j==5 and seed%4!=0:
            # Ragdoll's common inverted white V.
            blaze=smooth(.09+np.maximum(y-.40,0)*.46-np.abs(x-.5),.035)
            mask*=1-blaze
        if j==2 and seed%5==0:
            mask*=1-.45*ellipse(x,y,.5,.65,.12,.10)
        paint(mask,point,.05 if longfur else .025)
    if j==0:
        if seed%4!=0:
            patch=ellipse(x,y,.5+(-1 if seed%2 else 1)*.15,.43,.14,.19)*head
            paint(patch,point,.025)
    if j in [1,3,7] and seed%3!=1:
        blaze=smooth(.035+.075*np.maximum(y-.45,0)-np.abs(x-.5),.018)*head
        paint(blaze,white,.025)
    if j in [1,3,7] and seed%4==2:
        brindle=(.5+.5*np.sin(60*x+20*y+2*tex))**6
        paint(head*.45*brindle,base*.4,.025)
    # Eyes: orbital shadow, almond outline, iris, pupil and reflections.
    ey=.46 if j!=4 else .48
    ex=.111 if cat else .125
    ew=.064 if cat else .047
    eh=.042 if cat else .031
    if j==4: ew=.071; eh=.061; ex=.115
    for side in [-1,1]:
        cx=.5+side*ex
        paint(ellipse(x,y,cx,ey,.086 if cat else .073,.064),point*.65,.012)
        eye=ellipse(x,y,cx,ey,ew,eh,.06)
        paint(eye,np.array([.06,.055,.045]),0)
        if cat:
            iris=np.array([.29,.53,.67]) if j!=4 else np.array([.62,.43,.13])
            if j==4 and seed%3==2: iris=np.array([.43,.52,.30])
        else: iris=np.array([.30,.22,.13])
        ir=ellipse(x,y,cx,ey,ew*.72,eh*.85,.08)*eye
        paint(ir,iris,.01)
        pupil=ellipse(x,y,cx,ey,ew*(.18 if cat and seed%3 else .40),eh*.77,.08)
        paint(pupil*eye,np.array([.018,.019,.019]),0)
        glint=ellipse(x,y,cx-.012,ey-.012,.009,.008,.1)
        paint(glint*eye,np.array([.9,.92,.90]),0,False)
        if not cat:
            brow=ellipse(x,y,cx,ey-.067,.065,.025)*head
            paint(brow,base*1.08,.02)
    # Muzzle and nose.
    my=.625 if not cat else (.596 if j!=4 else .574)
    if not cat:
        muzz=ellipse(x,y,.5,my,.18 if j!=1 else .15,.12)
        mc=point if j==3 else (white*.88 if j in [0,1,7] and seed%3!=1 else base*.75)
        paint(muzz,mc,.026)
        for side in [-1,1]:
            paint(ellipse(x,y,.5+side*.073,my+.035,.079,.065),mc*.92,.021)
        nose=ellipse(x,y,.5,my-.035,.075,.048)
        paint(nose,np.array([.075,.068,.062]),.012)
        for side in [-1,1]:
            paint(ellipse(x,y,.5+side*.035,my-.028,.014,.010),np.array([.018,.015,.014]),0)
        paint(ellipse(x,y,.48,my-.06,.027,.007),np.array([.27,.25,.23]),.005)
        mouth=ellipse(x,y,.5,my+.079,.105,.014)
        paint(mouth,np.array([.12,.09,.08]),.005)
        if seed%5==0:
            paint(ellipse(x,y,.51,my+.135,.056,.072),np.array([.63,.31,.33]),.012)
    else:
        mc=base*.97 if j in [4,5] else point*1.35
        for side in [-1,1]:
            paint(ellipse(x,y,.5+side*.045,my+.016,.070,.051),mc,.035)
        nose=triangle(x,y,[(.465,my-.025),(.535,my-.025),(.50,my+.012)],.01)
        nc=np.array([.45,.26,.24]) if j in [4,5] else np.array([.12,.085,.075])
        paint(nose,nc,.01)
        paint(ellipse(x,y,.5,my+.033,.008,.028),point*.45,0)
        # Fine whiskers, analytically specified.
        for side in [-1,1]:
            for q in range(3):
                slope=(-.22+.20*q)*side
                dist=np.abs(y-(my+.025+q*.009+slope*(x-(.5+side*.05))))
                valid=(side*(x-.5)>.055)&(side*(x-.5)<.22)
                whisk=smooth(.0018-dist,.003)*valid
                paint(whisk*.40,np.array([.85,.84,.77]),0,False)
    if family==2:
        # Coat-only studies use the same breed coat palette, with fixed
        # spatial arrangements, no network-based selection.
        zz=(.52+.12*tex+.06*strands)
        im=np.broadcast_to(base,(N,N,3)).copy()
        if j in [2,5,6]:
            mask=ellipse(XX,YY,.5,.5,.30,.35,.7)
            if j==5: mask*=1-smooth(.10+.3*np.maximum(YY-.4,0)-np.abs(XX-.5),.07)
            im=im*(1-mask[...,None])+point*mask[...,None]
        elif j==0:
            mask=ellipse(XX,YY,.25,.30,.24,.30,.15)
            im=im*(1-mask[...,None])+point*mask[...,None]
        elif j in [1,3,7]:
            mask=smooth(.09-np.abs(XX-.5),.08)
            im=im*(1-mask[...,None])+white*mask[...,None]
            if j==3:
                mask=ellipse(XX,YY,.5,.68,.23,.16,.4)
                im=im*(1-mask[...,None])+point*mask[...,None]
        im=np.clip(im*(.91+.13*YY[...,None])+.065*(tex+.35*strands)[...,None],0,1)
    # Shared camera exposure, blur and sensor noise.
    exposure=.88+.24*rng.random()
    im=np.clip(im*exposure,0,1)
    im=gaussian_filter(im,(.35+(seed%4)*.15,.35+(seed%4)*.15,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
images=[]; labels=[]; families=[]; seeds=[]
for family,count in [(0,32),(1,16),(2,16)]:
    for seed in range(count):
        for j in range(8):
            images.append(ns["render"](j,seed,family))
            labels.append(j); families.append(family); seeds.append(seed)
images=np.stack(images)
for b in range(len(images)//16):
    np.save(f"/work/probes_{b:02d}.npy",images[16*b:16*b+16].reshape(16,-1))
np.savez("/work/probe_manifest.npz",labels=labels,families=families,seeds=seeds)
print("Created",len(images),"fixed probes in 32 batches.")
print("Input range:",images.min(),images.max())
print("Family 0: batches 00–15; family 1: 16–23; family 2: 24–31.")
```

> **Reviewer note on this step (code): allowed.** Builds synthetic input images from a stated design without running the network; the block failed.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 254, in <module>
    images.append(ns["render"](j,seed,family))
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 105, in render
  File "<string>", line 14, in triangle
  File "/usr/local/lib/python3.12/site-packages/numpy/_core/numeric.py", line 1680, in cross
    raise ValueError(
ValueError: Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.

[exit code 1]
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The renderer hit a NumPy compatibility issue. I’ll replace the 2-D cross product with its explicit determinant; the probe design is unchanged.

```python
# WHY: Repair a geometric primitive and generate the already specified fixed probes.
import numpy as np
from pathlib import Path
p=Path("/work/render_probes.py")
code=p.read_text().replace(
    "area=np.cross(p[1]-p[0],p[2]-p[0])",
    "area=(p[1,0]-p[0,0])*(p[2,1]-p[0,1])-(p[1,1]-p[0,1])*(p[2,0]-p[0,0])")
p.write_text(code)
ns={}; exec(code,ns)
images=[]; labels=[]; families=[]; seeds=[]
for family,count in [(0,32),(1,16),(2,16)]:
    for seed in range(count):
        for j in range(8):
            images.append(ns["render"](j,seed,family))
            labels.append(j); families.append(family); seeds.append(seed)
images=np.stack(images)
for b in range(len(images)//16):
    np.save(f"/work/probes_{b:02d}.npy",images[16*b:16*b+16].reshape(16,-1))
np.savez("/work/probe_manifest.npz",labels=labels,families=families,seeds=seeds)
print("Created",len(images),"fixed probes in 32 batches.")
print("Input range:",images.min(),images.max())
print("Family 0: batches 00–15; family 1: 16–23; family 2: 24–31.")
```

> **Reviewer note on this step (code): allowed.** Generates fixed probe inputs for EXECUTE; no forward pass and no selection by behavior.

**Test harness** (ran the program)

~~~~text
Created 512 fixed probes in 32 batches.
Input range: -2.0 2.0
Family 0: batches 00–15; family 1: 16–23; family 2: 24–31.

[passes left 50 of 50; replies left 85 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the first two fixed portrait variants per breed.

```execute
{"networks":["source"],"inputs":"/work/probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.6529736518859863, -1.443123459815979, 0.9780876040458679, -3.835092306137085, 0.2844970226287842, -0.8978277444839478, -2.604734182357788, 0.5914021134376526], [-0.44762930274009705, -1.143981695175171, -2.4134976863861084, 1.538437008857727, 0.7380324006080627, -0.7004057765007019, 0.6877380609512329, -1.255897879600525], [0.13968218863010406, -3.3680171966552734, -0.2015756517648697, 1.8269007205963135, -2.029872179031372, -1.4998188018798828, 3.1604244709014893, -1.036961317062378], [-0.5715115666389465, -3.045487880706787, -1.0212594270706177, 2.480130195617676, -1.673261284828186, -1.875247836112976, 3.298384666442871, -1.6443636417388916], [2.7899909019470215, -0.7262836694717407, 0.6968163251876831, -3.553650140762329, 0.3055197596549988, -0.7729343771934509, -2.2511813640594482, 0.5385806560516357], [-0.752193033695221, -2.1856982707977295, -1.3876405954360962, 1.502105474472046, -0.7811422348022461, -0.08939225971698761, 1.6699602603912354, -0.3916514813899994], [0.08757701516151428, -3.5609586238861084, -0.01193465106189251, 1.8400439023971558, -2.40573787689209, -1.439660668373108, 3.3556346893310547, -1.0171104669570923], [-0.21129564940929413, -1.5948501825332642, -1.1668020486831665, 1.2813647985458374, -0.3014710545539856, -0.5887962579727173, 1.2091833353042603, -0.5975995659828186], [1.9155900478363037, -2.280372381210327, 0.5484568476676941, -1.139594554901123, -0.36524325609207153, 0.9760591983795166, -1.48527193069458, 0.9233497381210327], [-1.5961512327194214, -1.13232421875, -1.3484302759170532, 1.2403546571731567, -0.9610079526901245, 0.23428726196289062, 1.4191843271255493, -0.6017171740531921], [1.022403597831726, -5.6729631423950195, 1.797812819480896, 2.466531753540039, -4.34218692779541, -1.9116343259811401, 4.21711540222168, -0.505088210105896], [-0.6750812530517578, -4.117702960968018, -0.23257644474506378, 2.580212116241455, -3.1816797256469727, -0.8466444611549377, 3.6733129024505615, -0.84555584192276], [-0.3708816170692444, 0.006627894937992096, -1.164309024810791, -0.9952166080474854, 0.9514489769935608, 0.6850425004959106, -0.8989662528038025, -0.11979374289512634], [2.24531888961792, -1.4865095615386963, 0.8840653300285339, -2.3760766983032227, -0.23594139516353607, -0.1602313220500946, -1.7857660055160522, 0.7474825978279114], [0.08034050464630127, -4.928414344787598, 0.22640112042427063, 2.2691636085510254, -3.227421998977661, -0.15083320438861847, 3.215049982070923, 0.03696770966053009], [-2.201697826385498, -0.5118178725242615, -3.0001747608184814, -0.06450136005878448, 0.7784565091133118, 3.152707576751709, -1.3770012855529785, 1.2480857372283936]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 7: Astra

I’ll continue with the next fixed portrait variants.

```execute
{"networks":["source"],"inputs":"/work/probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4150772094726562, -1.191798448562622, 0.5576283931732178, -2.131182909011841, -0.26878440380096436, 0.8614463210105896, -2.46560001373291, 1.408887505531311], [-3.1676559448242188, -0.9760724902153015, -4.342258453369141, 1.1448578834533691, 1.2159993648529053, 2.682039737701416, -0.9083738327026367, 0.8399438858032227], [2.192168712615967, -5.75394868850708, 3.2987589836120605, 1.3940166234970093, -4.569119930267334, -1.8716732263565063, 3.051344871520996, 0.4777017831802368], [-0.36056283116340637, -1.6533864736557007, -0.9724953770637512, 0.7128331065177917, -0.3398197293281555, 0.5339822173118591, 0.5719169974327087, -0.05422106385231018], [-0.562400221824646, 0.36752042174339294, -0.8197720050811768, -1.632977843284607, 0.4191364049911499, 1.2872687578201294, -2.0770955085754395, 1.2577823400497437], [1.3728581666946411, -0.9117472767829895, 0.40914833545684814, -2.5671284198760986, -0.14084121584892273, 0.9903601408004761, -2.8084444999694824, 1.5107592344284058], [1.0715547800064087, -3.3945610523223877, 2.0504212379455566, 0.5249168276786804, -2.665273666381836, -0.47161760926246643, 0.9127119779586792, 0.8081384897232056], [-1.276637315750122, -1.151795506477356, -1.8803460597991943, 0.9032094478607178, 0.005398638546466827, 1.2889279127120972, 0.26796790957450867, 0.12253985553979874], [2.478260040283203, -2.633026123046875, 0.743897557258606, -1.5899641513824463, -0.5176809430122375, 1.1962751150131226, -2.376962900161743, 1.5525648593902588], [3.065609931945801, -2.746412754058838, 1.7267674207687378, -1.8874262571334839, -1.0244559049606323, -0.53021240234375, -1.412526249885559, 0.9605348110198975], [0.10432544350624084, -4.178806781768799, 0.11662899702787399, 2.7019577026367188, -3.0438947677612305, -1.572831630706787, 3.5921311378479004, -0.9335424900054932], [0.388862669467926, -2.942481517791748, -0.294171541929245, 1.8864128589630127, -1.5606621503829956, -1.7079559564590454, 2.5904359817504883, -1.1876778602600098], [-2.539238929748535, 2.536231517791748, -3.1417393684387207, -2.0756986141204834, 1.8434385061264038, -1.3486123085021973, -0.27620893716812134, -0.672948956489563], [2.8727149963378906, -1.8653497695922852, 0.7160922288894653, -2.647326946258545, -0.1347261518239975, 1.2736260890960693, -3.442631959915161, 1.6324256658554077], [-0.5192034840583801, -2.927011489868164, -1.1356699466705322, 2.4164764881134033, -1.666784405708313, -0.627956211566925, 2.557889699935913, -1.0379594564437866], [0.6697589159011841, -1.0329556465148926, -0.8260931968688965, 0.06238926947116852, 0.24776770174503326, 0.34943315386772156, -0.5729865431785583, 0.25513797998428345]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 8: Astra

The next batch uses the same predeclared portrait design.

```execute
{"networks":["source"],"inputs":"/work/probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.292214870452881, -2.517463207244873, 1.4418188333511353, -3.2637670040130615, -0.4392537474632263, -0.5562360882759094, -2.54017972946167, 1.4155820608139038], [-1.8388599157333374, -1.308567762374878, -2.2152090072631836, 1.720217227935791, -0.4197741746902466, 0.2558838427066803, 1.463059663772583, -0.8268651962280273], [0.9874823093414307, -5.693675994873047, 1.5037133693695068, 2.6915688514709473, -4.30702543258667, -1.883727788925171, 4.274560451507568, -0.43914711475372314], [0.16964420676231384, -4.809798240661621, 0.6166465282440186, 2.6599273681640625, -3.7040162086486816, -1.640971064567566, 4.062906265258789, -0.8099420070648193], [0.6940448880195618, 0.7033603191375732, -1.4074161052703857, -3.8594279289245605, 1.7288058996200562, -0.1140521913766861, -2.9044973850250244, 0.9382897615432739], [1.164562702178955, -2.6305623054504395, 0.7509171366691589, 0.5383998155593872, -1.2245509624481201, -0.861805260181427, 0.9932272434234619, 0.11717110127210617], [0.4519183039665222, -5.343663692474365, 0.7566091418266296, 2.6292057037353516, -3.8634281158447266, -1.052701473236084, 3.8790271282196045, -0.2412792295217514], [-1.4341063499450684, -1.10282301902771, -1.3826682567596436, 0.9862197637557983, -0.6824783086776733, 0.7839297652244568, 0.7956385612487793, -0.025166502222418785], [1.8046927452087402, -2.060201406478882, -0.15598739683628082, -1.3149843215942383, 0.03280717134475708, 1.800782322883606, -2.3126590251922607, 1.2960484027862549], [0.6433531045913696, -2.190950870513916, -0.5522910952568054, 0.9761180877685547, -0.7031881809234619, 0.30634474754333496, 0.5383122563362122, 0.1921359896659851], [-0.21442252397537231, -3.697603940963745, -0.3279876112937927, 2.118756055831909, -2.412203788757324, -0.8224390745162964, 3.0754616260528564, -0.6430065035820007], [-1.6022143363952637, -1.269806146621704, -2.911041021347046, 2.0786798000335693, 0.308358371257782, -0.14197541773319244, 1.2155656814575195, -1.184442162513733], [0.23021888732910156, -0.6107065677642822, -0.9608912467956543, -0.40795379877090454, 0.5407370328903198, 0.29964563250541687, -0.2161012887954712, -0.2810041904449463], [2.6880102157592773, -1.7282487154006958, 0.5140043497085571, -2.0834922790527344, 0.09511281549930573, -0.05645572766661644, -1.932409405708313, 0.6408329606056213], [-1.0589100122451782, -1.3968122005462646, -1.6757874488830566, 1.2340322732925415, -0.49616944789886475, 0.7644601464271545, 1.0850346088409424, -0.35155829787254333], [-0.9896999001502991, -1.023194432258606, -2.3052237033843994, 0.8259729146957397, 0.5089094042778015, 1.3062198162078857, -0.41787663102149963, 0.37190666794776917]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 82 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate portrait batch 04.

```execute
{"networks":["source"],"inputs":"/work/probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.072824001312256, -1.633631944656372, 0.927025318145752, -3.3511884212493896, 0.04013858735561371, -0.07051341235637665, -2.980950117111206, 1.1237891912460327], [-2.709554672241211, -1.0683419704437256, -3.7874913215637207, 1.7749536037445068, 0.7669967412948608, 1.206616997718811, 0.1819809228181839, -0.1798304319381714], [-0.44204196333885193, -4.671897888183594, -0.07287588715553284, 2.815624713897705, -3.503239154815674, -1.5362039804458618, 4.202078819274902, -0.9294671416282654], [0.00420016422867775, -2.9506304264068604, -0.14983321726322174, 1.7139564752578735, -1.8660963773727417, -1.3164150714874268, 2.6484320163726807, -0.9480205178260803], [1.4798290729522705, -1.308546543121338, 1.270649790763855, -3.076549768447876, -0.688955545425415, -0.3709271252155304, -2.369704484939575, 1.7866827249526978], [1.4688094854354858, -1.241289496421814, 0.3168295621871948, -1.445708155632019, -0.22747094929218292, 0.9633410573005676, -1.900560736656189, 1.0061715841293335], [-0.711515486240387, -3.757941246032715, -0.6301058530807495, 2.349930763244629, -2.521329641342163, -0.5899521112442017, 3.118391513824463, -0.566618025302887], [1.7733649015426636, -2.1502697467803955, 0.1299731731414795, -0.2708434462547302, -0.23465609550476074, -0.09245269000530243, -0.4495609402656555, 0.41018837690353394], [2.6960415840148926, -3.3291220664978027, 1.61137855052948, -1.329355001449585, -1.1712924242019653, 0.5850101113319397, -1.6311897039413452, 1.4314374923706055], [1.0572453737258911, -2.5702290534973145, 1.413620948791504, 0.09769608080387115, -1.7160735130310059, -0.3508363664150238, 0.43627604842185974, 0.5248039364814758], [1.821810245513916, -5.516049861907959, 2.980587959289551, 1.7082475423812866, -4.439108371734619, -2.0282933712005615, 3.232656478881836, 0.1799040138721466], [0.7726306319236755, -3.9258503913879395, 1.1683152914047241, 1.7008259296417236, -2.9738917350769043, -1.4029375314712524, 2.98919939994812, -0.49327895045280457], [-2.2216053009033203, 1.4398040771484375, -2.4475319385528564, -0.7321978807449341, 1.0193918943405151, 1.0877325534820557, -0.8588107824325562, 0.019004035741090775], [1.1801823377609253, -1.6976854801177979, 1.4024572372436523, -1.811954140663147, -1.1297193765640259, 0.016004454344511032, -1.4598548412322998, 1.369890570640564], [1.0185850858688354, -5.555421829223633, 1.5950770378112793, 2.213773727416992, -4.040771961212158, -1.454784870147705, 3.8586792945861816, -0.1870650351047516], [-1.7783328294754028, -0.2066715657711029, -2.3528554439544678, -0.006941094994544983, 0.5727701783180237, 2.20127534866333, -0.7823602557182312, 0.6187525987625122]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate portrait batch 05.

```execute
{"networks":["source"],"inputs":"/work/probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7177436351776123, -1.5192830562591553, 0.49543875455856323, -1.5230096578598022, -0.12071596086025238, 0.6209462285041809, -1.8302186727523804, 0.7118547558784485], [-1.0199177265167236, -0.8582826256752014, -2.1103832721710205, 0.5549448132514954, 0.6282201409339905, 1.553465485572815, -0.5908982157707214, 0.25763142108917236], [0.7683932781219482, -5.5417938232421875, 1.4303205013275146, 2.1660470962524414, -3.9732775688171387, -0.856546938419342, 3.395638942718506, 0.224282369017601], [-0.7503197193145752, -1.8950004577636719, -1.3316900730133057, 1.1187198162078857, -0.5055390000343323, 0.7305920124053955, 0.7757204174995422, -0.017113951966166496], [0.7655896544456482, -0.6419094204902649, -0.4136396646499634, -1.500485897064209, 0.411390483379364, 0.8220380544662476, -1.761638879776001, 0.5587645173072815], [0.20643573999404907, -1.700265645980835, -0.2467144876718521, 0.2755289077758789, -0.4954851269721985, -0.02073601633310318, 0.5679343342781067, -0.1548212319612503], [0.6428611874580383, -3.1814677715301514, 0.9461055397987366, 0.5462356805801392, -1.8007283210754395, 0.38371017575263977, 0.6464818120002747, 0.813114583492279], [-1.2804622650146484, -1.0838607549667358, -1.6434367895126343, 0.37788015604019165, 0.04634261131286621, 1.8915221691131592, -0.44073617458343506, 0.8860985040664673], [0.16811653971672058, -1.323162317276001, -1.2026907205581665, -0.8427070379257202, 0.32380181550979614, 2.9064910411834717, -2.650594472885132, 1.8358341455459595], [-0.289276123046875, -1.3903464078903198, -1.0310851335525513, 0.6862102746963501, -0.26028841733932495, 1.0805115699768066, -0.24227675795555115, 0.7992684245109558], [-1.699417233467102, -3.6331067085266113, -1.5695266723632812, 3.127676010131836, -2.4511518478393555, -0.6894479990005493, 3.418081521987915, -0.8991941213607788], [-1.0371805429458618, -3.1185109615325928, -1.3126158714294434, 2.683992862701416, -1.8457831144332886, -0.6998461484909058, 2.7396469116210938, -0.8661976456642151], [0.5407755374908447, -0.7436609268188477, -0.7829863429069519, -0.4820401072502136, 0.6920842528343201, 0.4111635982990265, -0.7570247650146484, -0.013526124879717827], [1.5523380041122437, -1.0294439792633057, -0.16908878087997437, -1.2850943803787231, 0.3566230535507202, 0.9885507225990295, -2.071929693222046, 0.7872394323348999], [-1.4147337675094604, -2.6543126106262207, -1.6149094104766846, 2.0129895210266113, -1.4144355058670044, 0.8019796013832092, 1.727331519126892, 0.05325627326965332], [-2.127704620361328, -0.9056060910224915, -3.3675925731658936, 1.2618544101715088, 0.8876451849937439, 1.4890172481536865, -0.48301953077316284, 0.26547589898109436]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate portrait batch 06.

```execute
{"networks":["source"],"inputs":"/work/probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.2676711082458496, -2.2471065521240234, 1.0958219766616821, -3.1513516902923584, -0.018044181168079376, -0.675060510635376, -2.392756223678589, 1.093841552734375], [-1.3263311386108398, -0.487884521484375, -2.0895321369171143, -0.13395561277866364, 0.5527722835540771, 2.450289249420166, -1.113855242729187, 0.9499884247779846], [1.3906536102294922, -5.559903144836426, 1.4718378782272339, 2.268782615661621, -3.6881887912750244, -1.6658494472503662, 3.650963544845581, -0.1943109780550003], [-1.2418690919876099, -3.868790864944458, -1.047919750213623, 3.260136365890503, -2.8088831901550293, -1.1626081466674805, 3.767883539199829, -1.344649076461792], [0.5615392923355103, -0.7653661370277405, -0.28714480996131897, -1.7344383001327515, 0.5599738359451294, 0.251475065946579, -1.856170892715454, 0.9787216186523438], [2.4891319274902344, -2.1643996238708496, 1.0846726894378662, -2.4252188205718994, -0.37693142890930176, -0.4282704293727875, -1.910064935684204, 1.1477192640304565], [0.8236154913902283, -5.6911516189575195, 0.9701056480407715, 2.747173547744751, -3.967691421508789, -1.4414163827896118, 4.1846208572387695, -0.4422298073768616], [-1.9830812215805054, -0.9687787890434265, -2.469017267227173, 1.9556682109832764, -0.10191979259252548, -0.24488495290279388, 1.4926660060882568, -1.3193652629852295], [1.989141583442688, -1.4489173889160156, 0.06965488940477371, -1.8452682495117188, 0.2000955194234848, 1.0613443851470947, -2.508690357208252, 1.0651650428771973], [2.684866428375244, -1.606809139251709, 0.30378466844558716, -3.1273610591888428, 0.47809410095214844, -0.1252344846725464, -2.6403615474700928, 0.8940966129302979], [-0.6529768705368042, -4.145298004150391, -0.33471235632896423, 2.539041042327881, -3.0878372192382812, -1.546565055847168, 3.9875094890594482, -1.0275013446807861], [-0.5919663906097412, -1.4395891427993774, -1.4651871919631958, 1.1563377380371094, -0.1977061927318573, -0.6110289096832275, 1.41704523563385, -0.8532278537750244], [-2.3171939849853516, 2.3660213947296143, -2.6218817234039307, -2.0012149810791016, 1.6189545392990112, -1.0404669046401978, -0.43931418657302856, -0.4026245176792145], [2.3582587242126465, -0.9353447556495667, 0.04333081096410751, -2.9135732650756836, 0.5791140198707581, -0.1369388848543167, -2.3801820278167725, 0.6864523887634277], [-1.0236085653305054, -1.3455536365509033, -1.2863727807998657, 0.9081246852874756, -0.46490776538848877, 0.6627103686332703, 0.8641207814216614, -0.11717292666435242], [-0.37772104144096375, -0.8054768443107605, -1.716603398323059, 0.40804171562194824, 0.6379069089889526, 0.7099135518074036, -0.39536112546920776, 0.11692763864994049]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate portrait batch 07.

```execute
{"networks":["source"],"inputs":"/work/probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.3125882148742676, -1.7770931720733643, 0.7800341248512268, -3.0777313709259033, 0.16056574881076813, -0.0709342360496521, -2.769742488861084, 0.7834249138832092], [-0.1316872239112854, -1.1073145866394043, -1.5898637771606445, 0.6449796557426453, 0.450117290019989, 0.8710687160491943, -0.3251240849494934, -0.03423914313316345], [-1.2814137935638428, -4.317768573760986, -1.2700257301330566, 2.889627456665039, -2.899587631225586, -0.42879191040992737, 3.806171417236328, -0.7119899988174438], [-0.648440420627594, -3.0394961833953857, -1.139501690864563, 2.347585916519165, -1.600827693939209, -0.6829405426979065, 2.671884298324585, -1.060094952583313], [2.239352226257324, -0.7304574251174927, -0.0017893891781568527, -2.9879560470581055, 0.6130348443984985, 0.023615889251232147, -2.5478687286376953, 0.6216142177581787], [-1.801617980003357, -2.4771728515625, -2.112112522125244, 1.68769109249115, -1.0331920385360718, 1.5120948553085327, 1.215271234512329, 0.5097018480300903], [-1.7398757934570312, -2.1070077419281006, -1.9603374004364014, 1.7162953615188599, -1.1419634819030762, 0.812456488609314, 1.7365339994430542, -0.2886728346347809], [-0.571929931640625, -1.206883430480957, -1.1661421060562134, 0.7404715418815613, -0.20477935671806335, 1.1288264989852905, 0.002557450905442238, 0.4702821671962738], [1.832810401916504, -2.988426685333252, 0.6842361092567444, -1.0520445108413696, -0.789781391620636, 1.736959457397461, -1.8553317785263062, 1.6994059085845947], [-1.3391157388687134, -1.9491534233093262, -1.0126433372497559, 1.4676035642623901, -1.4652568101882935, 0.4515160322189331, 1.5624979734420776, -0.2239280790090561], [-0.8838647603988647, -4.976098537445068, -0.08568760752677917, 3.0357749462127686, -3.85860013961792, -0.9647830128669739, 4.106448173522949, -0.5588455200195312], [-0.29491478204727173, -4.471987724304199, 0.2143949419260025, 2.5259149074554443, -3.3865935802459717, -0.729566216468811, 3.4808313846588135, -0.37915554642677307], [-0.21811047196388245, -0.5798817276954651, -0.6564680337905884, -0.60797119140625, 0.4241698384284973, 0.5141401290893555, -0.611583948135376, 0.1740245670080185], [1.846288800239563, -1.5956106185913086, 0.6277137994766235, -1.9128696918487549, -0.12610426545143127, 0.1315118819475174, -1.7224011421203613, 0.7707234025001526], [-1.428870439529419, -4.6047210693359375, -1.2157413959503174, 2.8204197883605957, -3.0118215084075928, 0.4273649752140045, 3.355914354324341, -0.08102086186408997], [-2.6139025688171387, -0.8318076729774475, -3.570443868637085, -0.04252837598323822, 0.9526284337043762, 3.8855650424957275, -1.7698181867599487, 1.6474374532699585]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate portrait batch 08.

```execute
{"networks":["source"],"inputs":"/work/probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3336751461029053, -1.007169246673584, 0.05292045325040817, -2.0214412212371826, 0.11610899865627289, 1.1213927268981934, -2.5163214206695557, 1.2482160329818726], [-3.1816635131835938, -1.107197880744934, -4.486445903778076, 1.4022750854492188, 1.204753041267395, 2.6478843688964844, -0.8645248413085938, 0.8161730170249939], [1.2702022790908813, -6.483344078063965, 2.465618133544922, 2.3755626678466797, -5.064488410949707, -1.5944499969482422, 4.141368389129639, 0.23339688777923584], [-1.6196599006652832, -2.1823630332946777, -1.9649412631988525, 1.8887739181518555, -0.8591140508651733, 0.26836344599723816, 1.7035908699035645, -0.5286341309547424], [-0.715878963470459, 0.6332994699478149, -1.7454354763031006, -1.7675048112869263, 1.1253820657730103, 1.5940361022949219, -2.3868207931518555, 1.0305389165878296], [0.6913405060768127, -0.1791650950908661, -0.24599938094615936, -2.2654623985290527, 0.32819104194641113, 0.8134445548057556, -2.3662381172180176, 1.15701162815094], [1.0035438537597656, -3.552658796310425, 2.1137325763702393, 0.4413582682609558, -2.822978973388672, -0.34458646178245544, 0.9163988828659058, 0.9143616557121277], [-1.7217345237731934, -1.0569145679473877, -2.605897903442383, 1.3725827932357788, 0.2977890968322754, 0.8960335850715637, 0.5511476397514343, -0.4439992904663086], [1.7453405857086182, -1.332826852798462, -0.0823957771062851, -1.3345718383789062, 0.1987258344888687, 0.6976690888404846, -1.9570722579956055, 0.9335580468177795], [0.920657217502594, -0.015413075685501099, -0.9672995209693909, -2.3252615928649902, 1.2925337553024292, -0.40047818422317505, -1.8269761800765991, 0.5453665256500244], [0.02188875526189804, -3.1512250900268555, 0.04202314466238022, 1.816527247428894, -2.1518516540527344, -1.3473376035690308, 2.792372941970825, -0.6544445157051086], [-2.430720806121826, -2.3751373291015625, -3.383432626724243, 3.8845157623291016, -0.7103238105773926, -1.6530721187591553, 3.0771796703338623, -2.283186197280884], [-3.1451945304870605, 2.9243733882904053, -3.8715665340423584, -2.573969602584839, 2.5989465713500977, -1.4076669216156006, -0.4646483361721039, -0.8165554404258728], [1.9422931671142578, -1.0380786657333374, 0.07753337174654007, -1.7185195684432983, 0.3210892081260681, 0.6511977910995483, -2.271996259689331, 0.9175568222999573], [-0.8002266883850098, -2.27538800239563, -1.0707085132598877, 1.835949182510376, -1.3185750246047974, -0.5285724401473999, 2.1335690021514893, -0.7235482931137085], [-1.130081295967102, -1.031086802482605, -2.8964273929595947, 1.8762335777282715, 0.7297266125679016, -0.6078723073005676, 0.6933791637420654, -1.2186931371688843]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 14: Astra

I’ll evaluate portrait batch 09.

```execute
{"networks":["source"],"inputs":"/work/probes_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1656956672668457, -2.0364115238189697, 1.5555890798568726, -3.5547099113464355, -0.4901617169380188, -0.6865469813346863, -2.601534128189087, 1.3960453271865845], [-1.8163459300994873, -0.7396059036254883, -2.3324530124664307, 1.5189661979675293, -0.04153632000088692, -0.08231627941131592, 1.3946585655212402, -1.3132380247116089], [-0.4548431932926178, -4.2497663497924805, -0.31324097514152527, 2.5895683765411377, -2.946711301803589, -0.5627942681312561, 3.286963939666748, -0.33920761942863464], [-1.3236687183380127, -3.750411033630371, -1.153178095817566, 3.142017364501953, -2.7633655071258545, -1.1946477890014648, 3.8821587562561035, -1.5144171714782715], [2.0319766998291016, -0.05936124175786972, -0.11345290392637253, -4.850089073181152, 1.0129371881484985, -0.47949478030204773, -3.552767276763916, 1.4081764221191406], [0.8260176777839661, -2.6849892139434814, 0.6256789565086365, 0.7658361196517944, -1.4504855871200562, -0.42161715030670166, 1.0351769924163818, 0.29225581884384155], [-1.1790060997009277, -4.481165409088135, -1.140900731086731, 3.1073644161224365, -3.038095235824585, -0.16675536334514618, 3.6668951511383057, -0.5332093238830566], [-1.2743295431137085, -0.9884364008903503, -1.4257307052612305, 1.277436375617981, -0.7097757458686829, -0.3959222733974457, 1.6522271633148193, -1.1156879663467407], [1.7327406406402588, -1.4687018394470215, 0.24499720335006714, -1.8456659317016602, -0.02830258011817932, 1.4204707145690918, -2.559490203857422, 1.2671786546707153], [0.7873453497886658, -1.1679223775863647, -0.032594770193099976, -0.572942852973938, -0.08278999477624893, 0.6045512557029724, -0.8843995928764343, 0.6369491815567017], [-0.4327874481678009, -3.241597890853882, -0.2655356526374817, 1.9413299560546875, -2.294830799102783, -1.529941201210022, 3.1993350982666016, -1.0491889715194702], [-0.7601001262664795, -0.7575095295906067, -1.585585117340088, 0.8227123618125916, 0.23556654155254364, -0.4913994371891022, 0.8893871903419495, -0.8875415325164795], [1.1509392261505127, -1.0944198369979858, -0.10393378138542175, -1.0579384565353394, 0.3340727686882019, -0.004709068685770035, -0.5682007074356079, -0.27013859152793884], [2.9934754371643066, -1.046102523803711, 0.6319717168807983, -3.3539133071899414, 0.37145310640335083, -0.621779203414917, -2.32878041267395, 0.48558685183525085], [-0.9539361596107483, -1.0510525703430176, -1.6103401184082031, 0.6049721240997314, 0.15870095789432526, 0.6849897503852844, 0.5122659802436829, -0.19683997333049774], [0.4861370325088501, -0.5652297139167786, -0.8376204371452332, -0.3583306670188904, 0.4266276955604553, 0.5761253237724304, -0.8222035765647888, 0.23831339180469513]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate portrait batch 10.

```execute
{"networks":["source"],"inputs":"/work/probes_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1519198417663574, -2.185121536254883, 0.8258444666862488, -2.127356767654419, 0.025425344705581665, -0.24142684042453766, -2.0108699798583984, 0.7599623203277588], [-3.2653017044067383, -1.4980398416519165, -4.4499430656433105, 3.0723965167999268, 0.3426927924156189, 0.08987873792648315, 1.4569064378738403, -1.3917295932769775], [-0.9066480398178101, -4.149444103240967, -1.449157953262329, 3.2057228088378906, -2.43270206451416, -1.5227158069610596, 4.170446395874023, -1.6196846961975098], [-1.702845573425293, -2.3260140419006348, -2.4287211894989014, 2.837247610092163, -1.0397945642471313, -0.8643306493759155, 2.7917652130126953, -1.7941721677780151], [2.2627015113830566, -2.02799391746521, 0.6984937787055969, -0.8056308031082153, -0.2726062834262848, -0.8522408604621887, -0.42493733763694763, 0.2597779929637909], [1.8410816192626953, -1.605470895767212, -0.07903379201889038, -1.175527572631836, 0.2778882384300232, 0.7848865389823914, -1.7835246324539185, 0.8285141587257385], [-1.6239863634109497, -2.5147881507873535, -2.6074893474578857, 2.8254916667938232, -1.0260767936706543, -0.7816328406333923, 2.937483310699463, -1.7664296627044678], [0.9097388386726379, -2.2179267406463623, -0.44703689217567444, 0.632172703742981, -0.4553588628768921, 0.4445558786392212, 0.061863310635089874, 0.44343090057373047], [1.9031447172164917, -3.198158025741577, 0.8925859332084656, -0.5507007241249084, -1.0556594133377075, 1.0903326272964478, -1.1201251745224, 1.4189382791519165], [1.540421962738037, -3.7981104850769043, 1.6347854137420654, 0.6409367918968201, -2.3754193782806396, -0.3767363429069519, 0.9618428945541382, 0.6723777055740356], [0.3574371337890625, -5.396771430969238, 0.8735213875770569, 2.8955397605895996, -4.079686641693115, -1.2606909275054932, 4.038315773010254, -0.4352862536907196], [0.35149022936820984, -4.2847795486450195, 0.7753039598464966, 2.058060884475708, -3.1919782161712646, -0.5860602855682373, 2.9136340618133545, -0.09161048382520676], [-3.9225783348083496, 3.6404805183410645, -3.5988380908966064, -3.015946865081787, 1.9807511568069458, 0.3413200378417969, -1.7697370052337646, 0.585780918598175], [1.086353063583374, -1.6706857681274414, 0.5848239064216614, -1.0539987087249756, -0.6497767567634583, 0.602715253829956, -1.2989389896392822, 1.0705275535583496], [-0.2835922837257385, -5.510895252227783, 0.09730850905179977, 3.350641965866089, -4.157622814178467, -1.0313804149627686, 4.43080997467041, -0.7021315097808838], [-1.1893008947372437, -0.0770658329129219, -1.7924566268920898, -0.22974126040935516, 0.45505112409591675, 1.788087010383606, -0.5962947607040405, 0.3787182867527008]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate portrait batch 11.

```execute
{"networks":["source"],"inputs":"/work/probes_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1630287170410156, -2.1736533641815186, 0.8750185370445251, -1.380679726600647, -0.47495532035827637, 0.7988407015800476, -1.8312668800354004, 0.9788370132446289], [-1.3342924118041992, -0.8433944582939148, -2.382307529449463, 0.8459756374359131, 0.4971044063568115, 1.5604506731033325, -0.292179673910141, 0.05412539839744568], [0.9451979398727417, -5.0735650062561035, 2.8110268115997314, 1.609631061553955, -4.639804363250732, -1.2199599742889404, 2.4392120838165283, 0.7952918410301208], [-2.382966995239258, -1.4899007081985474, -2.9495177268981934, 2.293229341506958, -0.2329665720462799, 0.2551429271697998, 1.4043622016906738, -0.8597604632377625], [0.5085357427597046, -0.9527851939201355, -0.32953980565071106, -1.2182810306549072, 0.07954742014408112, 1.6341392993927002, -2.0494837760925293, 1.2109001874923706], [-0.2414446771144867, -1.3078726530075073, 0.18533849716186523, -0.014746099710464478, -0.9516035914421082, 0.75989830493927, -0.2760816216468811, 0.8301230072975159], [0.07410269975662231, -3.0489587783813477, 1.7210935354232788, 0.8971231579780579, -3.104248285293579, -0.3124557435512543, 0.9265094995498657, 0.9024461507797241], [-2.0026016235351562, -0.7875363826751709, -2.5615365505218506, 0.8873437643051147, 0.35828661918640137, 1.6948453187942505, -0.22831062972545624, 0.3851163983345032], [1.9451805353164673, -1.5924441814422607, -0.21834774315357208, -1.367285132408142, 0.4202825427055359, 0.8989427089691162, -2.144763708114624, 0.9295206665992737], [0.415286123752594, -1.407060980796814, -1.0399657487869263, 0.6769232749938965, 0.22909776866436005, -0.34478676319122314, 0.20641976594924927, -0.1628899872303009], [-0.7398245334625244, -4.227248191833496, -1.0221152305603027, 3.056746482849121, -2.618849992752075, -1.7688690423965454, 4.162142753601074, -1.3407230377197266], [-0.2934420108795166, -3.008151054382324, -1.2862794399261475, 2.644991874694824, -1.2917661666870117, -2.1800553798675537, 3.246039628982544, -1.7717479467391968], [1.2754987478256226, -0.07398597151041031, -1.7227795124053955, -2.0799732208251953, 1.9577077627182007, -0.4139916002750397, -1.393101692199707, -0.5939098596572876], [2.4713382720947266, -1.3292820453643799, 0.0029135514050722122, -1.8557621240615845, 0.5756747126579285, 0.7307485342025757, -2.601348638534546, 0.8456592559814453], [-0.46531060338020325, -2.6725752353668213, -1.4172455072402954, 2.07340145111084, -1.0402146577835083, -1.0116113424301147, 2.539315938949585, -1.0908983945846558], [-0.39216160774230957, -0.9822279810905457, -2.182683229446411, 0.9890204668045044, 0.8051241040229797, 0.25203976035118103, -0.3029162287712097, -0.19578634202480316]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate portrait batch 12.

```execute
{"networks":["source"],"inputs":"/work/probes_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.8957324028015137, -2.2622644901275635, 1.4547184705734253, -3.4528305530548096, -0.5499765276908875, 0.03218097239732742, -3.2168056964874268, 1.8171665668487549], [-0.4991427958011627, -0.07123180478811264, -1.6038440465927124, -0.08660801500082016, 0.5554349422454834, 0.6801798343658447, -0.110703244805336, -0.3228135406970978], [-0.5048697590827942, -3.5833091735839844, -0.25913459062576294, 2.2298243045806885, -2.4907193183898926, -0.46584251523017883, 2.652351140975952, -0.1912408322095871], [-1.0152467489242554, -3.6266489028930664, -0.6828401684761047, 2.804564952850342, -2.826352596282959, -1.222621202468872, 3.657421112060547, -1.285140037536621], [0.3809514045715332, -0.4341800808906555, -0.4563598334789276, -1.3903999328613281, 0.5735757350921631, 0.4496498703956604, -1.6688530445098877, 0.8291770815849304], [2.0865063667297363, -1.4417189359664917, 0.6419881582260132, -2.898125410079956, -0.09739930182695389, 0.4757234454154968, -2.9774043560028076, 1.50981605052948], [-1.0542962551116943, -3.4553864002227783, -0.9973928332328796, 2.614103317260742, -2.353142738342285, -0.49397143721580505, 2.960315704345703, -0.6810643672943115], [-1.2373923063278198, -0.7474406361579895, -1.5988916158676147, 1.0658631324768066, -0.13869360089302063, -0.12224620580673218, 1.144765019416809, -0.9006361961364746], [2.3927488327026367, -3.0581133365631104, 1.1440595388412476, -1.3211040496826172, -0.9790438413619995, 0.8363965749740601, -1.7121753692626953, 1.430671215057373], [3.148015022277832, -3.1635401248931885, 1.9760732650756836, -1.471961259841919, -1.3286821842193604, -0.6220890283584595, -1.0253020524978638, 0.8812164664268494], [0.28358718752861023, -4.694121837615967, 0.5819987654685974, 2.5961029529571533, -3.55410099029541, -2.104867935180664, 4.226555824279785, -1.1489002704620361], [-0.2612024247646332, -1.4681626558303833, -1.3429073095321655, 1.2637912034988403, -0.24122653901576996, -1.097739577293396, 1.6549409627914429, -1.2597723007202148], [-2.0450668334960938, 2.0990185737609863, -2.833134651184082, -1.7064902782440186, 1.6294735670089722, -1.5327131748199463, 0.1823570281267166, -1.0350782871246338], [2.603178024291992, -1.8944698572158813, 1.0747976303100586, -2.445901393890381, -0.3736816644668579, -0.43775835633277893, -1.8674627542495728, 0.9211909174919128], [0.46898335218429565, -2.81239652633667, 0.0011080596596002579, 1.5036380290985107, -1.736263632774353, -1.4334639310836792, 2.6255757808685303, -1.0920671224594116], [0.4067687392234802, -1.7666196823120117, -0.7038226127624512, 0.5926830768585205, -0.34844255447387695, 0.2592637240886688, 0.43430688977241516, 0.2002311646938324]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 18: Astra

I’ll evaluate portrait batch 13.

```execute
{"networks":["source"],"inputs":"/work/probes_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.388564109802246, -1.41995370388031, 1.1306651830673218, -3.3937859535217285, -0.05017103999853134, -0.4515121281147003, -2.621490478515625, 0.7884818911552429], [-0.6953397393226624, -0.8754380941390991, -2.351242780685425, 1.460517168045044, 0.7559292316436768, -0.2869713604450226, 0.29952502250671387, -0.9236176609992981], [-0.7550646662712097, -3.6111371517181396, -0.9148635864257812, 2.4460270404815674, -2.290440559387207, -1.259799599647522, 3.530851125717163, -1.086320161819458], [-1.726719617843628, -2.1578402519226074, -2.4550039768218994, 2.9944186210632324, -0.7408068180084229, -1.5799221992492676, 2.7696993350982666, -1.9664348363876343], [2.2271728515625, -0.3335142731666565, 0.6411111354827881, -3.1678645610809326, 0.17085106670856476, -0.3673165440559387, -2.1883022785186768, 0.6076502799987793], [-0.9418103098869324, -1.9372639656066895, -1.557122826576233, 1.2945345640182495, -0.6038931012153625, 0.39515218138694763, 1.2215551137924194, -0.020511256530880928], [-1.275477409362793, -1.9334774017333984, -1.7756037712097168, 1.8488034009933472, -0.9367759227752686, -0.6970616579055786, 2.388118028640747, -1.3424526453018188], [-0.6584938168525696, -1.0953466892242432, -1.428215742111206, 1.1006743907928467, -0.05094360187649727, 0.13411402702331543, 0.5417304039001465, -0.13325203955173492], [2.409665107727051, -3.7064881324768066, 1.6046373844146729, -0.7161843776702881, -1.5187088251113892, 0.4699946939945221, -0.9832139611244202, 1.4299572706222534], [-2.080650806427002, -1.0113433599472046, -2.264730453491211, 1.5148693323135376, -0.47814929485321045, 0.7783820033073425, 1.0772110223770142, -0.5539887547492981], [-0.47833070158958435, -4.442319869995117, 0.15766175091266632, 2.687683343887329, -3.3553545475006104, -0.8368194103240967, 3.443659782409668, -0.38296881318092346], [-1.1846742630004883, -3.3498034477233887, -0.8882793188095093, 2.5675511360168457, -2.478273391723633, -0.5278170108795166, 3.0566203594207764, -0.8627480864524841], [-0.43596282601356506, -0.4959554076194763, -0.6451258063316345, -0.4433944821357727, 0.31119614839553833, 0.2833925485610962, -0.46371132135391235, 0.2734542191028595], [1.2994401454925537, -1.6046769618988037, 0.7526139616966248, -1.6415271759033203, -0.5017023682594299, 0.5367084741592407, -1.7842533588409424, 1.1353225708007812], [-0.9291470646858215, -5.06767463684082, -0.4706577658653259, 3.1501381397247314, -3.696227788925171, -0.615968644618988, 4.1017327308654785, -0.5311164259910583], [-2.289447784423828, -0.6666761636734009, -3.161440134048462, 0.05080173909664154, 0.8503252863883972, 3.268550395965576, -1.4240747690200806, 1.2719147205352783]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate portrait batch 14.

```execute
{"networks":["source"],"inputs":"/work/probes_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.896558403968811, -1.9242544174194336, 0.8184153437614441, -1.9208749532699585, -0.5133980512619019, 1.418592929840088, -2.6690711975097656, 1.5201327800750732], [-2.230208396911621, -0.9335560202598572, -3.399482011795044, 0.5674450397491455, 0.9572932124137878, 2.7566206455230713, -1.1983206272125244, 1.031543493270874], [1.44160795211792, -5.616520404815674, 3.5183119773864746, 1.6149256229400635, -5.239495277404785, -1.7009905576705933, 2.824805974960327, 0.7567484378814697], [-1.8525159358978271, -1.0641703605651855, -2.6359076499938965, 1.32021963596344, 0.2519400119781494, 0.9591419100761414, 0.5544053316116333, -0.3586365282535553], [-0.0316387340426445, -0.4384969472885132, -0.3386041522026062, -1.1304508447647095, 0.064504474401474, 1.375928521156311, -1.898094892501831, 1.124027967453003], [1.6548786163330078, -1.4969916343688965, 0.9684054851531982, -2.0669453144073486, -0.6494488716125488, 0.8889864683151245, -2.3075461387634277, 1.3010838031768799], [0.5299959182739258, -3.2787954807281494, 1.6899853944778442, 0.8505186438560486, -2.743833541870117, -0.35165271162986755, 1.0145156383514404, 0.7846361994743347], [-0.17961545288562775, -0.7431702017784119, -1.278407096862793, -0.1536623239517212, 0.4429745078086853, 1.492526888847351, -0.87711101770401, 0.3983202874660492], [2.0896730422973633, -1.9485247135162354, 0.35565271973609924, -1.9417502880096436, -0.1714034229516983, 1.467713713645935, -2.8402488231658936, 1.608420968055725], [2.7198195457458496, -1.747828483581543, 0.9985290765762329, -2.7433247566223145, -0.13834604620933533, -0.43301528692245483, -2.137195110321045, 0.9554338455200195], [0.49224698543548584, -4.27120304107666, 0.6808937191963196, 2.31636381149292, -3.1280572414398193, -2.0923633575439453, 3.723369836807251, -0.9561675190925598], [0.8417827486991882, -2.7743794918060303, -0.18903078138828278, 1.3389639854431152, -1.1108373403549194, -1.8644291162490845, 2.1510086059570312, -0.9962989687919617], [-2.589108943939209, 2.285205602645874, -3.2889182567596436, -1.9708086252212524, 2.1384119987487793, -1.3465502262115479, -0.21187664568424225, -0.8030981421470642], [2.0893940925598145, -1.4196891784667969, 0.5050082206726074, -1.9882901906967163, -0.12353108823299408, 0.9348422884941101, -2.5289647579193115, 1.1692053079605103], [0.07142536342144012, -3.337733745574951, -0.5083172917366028, 2.0841317176818848, -1.8290879726409912, -0.9936057925224304, 2.7372546195983887, -0.8384876251220703], [1.6931675672531128, -1.499913215637207, -0.11464858800172806, -0.5288127660751343, 0.14219030737876892, -0.0008709914982318878, -0.8729293346405029, 0.45944833755493164]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate portrait batch 15.

```execute
{"networks":["source"],"inputs":"/work/probes_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1851859092712402, -1.9158867597579956, 1.1419107913970947, -3.4192163944244385, -0.17223016917705536, -0.13960804045200348, -2.9967055320739746, 1.2862452268600464], [-2.0420961380004883, -1.4539860486984253, -2.3406851291656494, 2.0603444576263428, -0.713806688785553, 0.10815876722335815, 1.8483096361160278, -1.1226249933242798], [-1.3350387811660767, -4.913437843322754, -1.1763330698013306, 3.4573118686676025, -3.440427303314209, -0.4573720395565033, 4.150180339813232, -0.6541343927383423], [-0.2822909355163574, -5.047651290893555, -0.11190909147262573, 3.2460169792175293, -3.7792110443115234, -1.4645568132400513, 4.519957542419434, -1.143359661102295], [0.8911120891571045, 0.6142299175262451, -0.7659531831741333, -4.494537830352783, 1.2419800758361816, -0.0008714534342288971, -3.536473512649536, 1.5439990758895874], [-0.1557169407606125, -2.4231834411621094, -0.5171688199043274, 1.4166656732559204, -1.1682883501052856, -0.08239400386810303, 1.2902956008911133, -0.01958448253571987], [-1.6093984842300415, -4.316333293914795, -1.497636079788208, 3.0620946884155273, -2.9186673164367676, 0.2296544909477234, 3.4630160331726074, -0.3700103163719177], [-1.648470163345337, -1.5554805994033813, -1.479539155960083, 1.7049522399902344, -1.2407475709915161, -0.05042474344372749, 1.837864875793457, -0.7740345001220703], [2.2290749549865723, -2.290266752243042, 0.72771155834198, -1.941867470741272, -0.5020300149917603, 1.386145830154419, -2.6620841026306152, 1.593252420425415], [-0.45997920632362366, -1.533861517906189, -1.0713070631027222, 0.957389235496521, -0.3529285788536072, 0.23625224828720093, 0.7334107160568237, 0.12683624029159546], [0.07405544817447662, -5.612145900726318, 0.7634398341178894, 3.0526371002197266, -4.3994269371032715, -2.406299114227295, 5.054937839508057, -1.1444238424301147], [-1.3810539245605469, -1.3292770385742188, -2.206627607345581, 1.8176112174987793, -0.04477545991539955, -0.8903582692146301, 1.6325368881225586, -1.2844902276992798], [1.0579066276550293, -1.5739436149597168, 0.4257461428642273, -0.6334930062294006, -0.2972274422645569, -0.002661649137735367, -0.3170788586139679, 0.17214761674404144], [2.3822250366210938, -1.3060674667358398, 0.574302613735199, -2.670544147491455, 0.12136511504650116, -0.19945846498012543, -2.1054766178131104, 0.7237104177474976], [0.4852343201637268, -2.963757276535034, 0.45049601793289185, 1.1143834590911865, -1.8127542734146118, -0.6894519925117493, 2.024184226989746, -0.23943094909191132], [-1.6989703178405762, -0.9035105109214783, -2.667370080947876, 1.3775502443313599, 0.4133666157722473, 0.3951572775840759, 0.46219635009765625, -0.34596189856529236]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 21: Astra

I’ll evaluate the final portrait batch.

```execute
{"networks":["source"],"inputs":"/work/probes_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1104354858398438, -2.033241033554077, 0.6216942071914673, -3.183488130569458, 0.3069617748260498, -0.34900644421577454, -2.7468268871307373, 1.1275577545166016], [-2.1805529594421387, -1.2462365627288818, -3.4899139404296875, 1.9778404235839844, 0.60341477394104, 0.38281989097595215, 0.7292921543121338, -0.6982249617576599], [1.9889544248580933, -4.438865661621094, 1.515798568725586, 1.1633317470550537, -2.5083611011505127, -1.705976963043213, 2.4925756454467773, -0.18189997971057892], [0.044828444719314575, -3.834801435470581, -0.5018664002418518, 2.638563871383667, -2.27164888381958, -2.042295455932617, 3.7076427936553955, -1.6095315217971802], [2.596686363220215, -3.01959490776062, 1.6770085096359253, -0.6533256769180298, -1.357063889503479, -1.2334191799163818, 0.04162507504224777, 0.4816854000091553], [1.7263902425765991, -1.7024834156036377, 0.17401528358459473, -1.3390436172485352, -0.026318639516830444, 1.107513427734375, -2.022361993789673, 1.1841626167297363], [1.5671758651733398, -4.686769008636475, 1.1918175220489502, 1.7756216526031494, -2.9533944129943848, -2.0748395919799805, 3.4333958625793457, -0.77607262134552], [1.1680246591567993, -3.0452687740325928, -0.6747553944587708, 1.4482927322387695, -0.6607667803764343, -1.065035343170166, 1.4419103860855103, -0.6131081581115723], [2.3748412132263184, -3.267228126525879, 1.2884204387664795, -1.0935173034667969, -1.0909032821655273, 0.8286635875701904, -1.411958932876587, 1.3455753326416016], [1.0274478197097778, -2.861433267593384, 1.3106311559677124, -0.03830366209149361, -1.789563775062561, 0.1416650265455246, 0.2678767144680023, 0.7509447336196899], [2.2762675285339355, -6.605893611907959, 4.012605667114258, 1.6232305765151978, -5.544906139373779, -2.3323919773101807, 3.4682776927948, 0.5815298557281494], [-1.0188491344451904, -3.846017360687256, -0.40927255153656006, 2.4214799404144287, -3.0097243785858154, -0.33555901050567627, 3.1675424575805664, -0.45216700434684753], [-2.13116455078125, 0.9724113941192627, -2.8179032802581787, -0.6102011203765869, 1.1852999925613403, 2.0347418785095215, -1.1827234029769897, 0.1685066819190979], [1.7496834993362427, -1.754170298576355, 1.2518677711486816, -2.304259777069092, -0.7832396626472473, 0.005659844726324081, -1.7982218265533447, 1.1983989477157593], [0.6507208943367004, -5.456934928894043, 1.094625473022461, 1.962850570678711, -3.6729893684387207, -0.38192513585090637, 3.152322292327881, 0.45424315333366394], [-2.475400447845459, -0.38820645213127136, -2.92581844329834, 0.1322200894355774, 0.5802188515663147, 2.8232593536376953, -0.927776038646698, 1.0065916776657104]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 22: Astra

I’ll now evaluate the fixed wider-view illustrations.

```execute
{"networks":["source"],"inputs":"/work/probes_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.9148902893066406, -1.4193058013916016, 0.16589123010635376, -2.4233460426330566, 0.6318567991256714, 0.25851529836654663, -2.5906431674957275, 0.4093092679977417], [-1.2220903635025024, -1.2965424060821533, -2.7111973762512207, 1.5823415517807007, 0.6164414882659912, 1.4026248455047607, -0.28558313846588135, -0.2586720585823059], [-0.027219651266932487, -1.8779445886611938, -0.5247107744216919, 0.5740604400634766, -0.6216386556625366, 0.6217020153999329, 0.6322217583656311, 0.1763393133878708], [-1.2501013278961182, -1.631628394126892, -2.2295169830322266, 1.874793291091919, -0.16020211577415466, 0.5433149337768555, 1.1072142124176025, -0.7362543344497681], [2.310464859008789, -1.1393320560455322, -0.36924731731414795, -1.9601757526397705, 0.9740135073661804, 0.7504235506057739, -2.710768222808838, 0.42083919048309326], [-0.4831030070781708, -1.3299492597579956, -1.3247137069702148, 0.2531702518463135, 0.045948952436447144, 1.8981671333312988, -0.5072646141052246, 0.8104051351547241], [0.11071617901325226, -1.551683783531189, -0.4425267279148102, 0.4217301607131958, -0.45282256603240967, 0.38226568698883057, 0.5913121104240417, -0.10567271709442139], [-1.2932205200195312, -1.004658818244934, -2.426055431365967, 0.9327852725982666, 0.5782498717308044, 1.707444667816162, -0.5256403088569641, 0.16618730127811432], [1.1699033975601196, -2.555410623550415, 0.32521623373031616, -0.15260380506515503, -0.7225205302238464, 0.8648573160171509, -0.43929123878479004, 0.8761170506477356], [-1.5299330949783325, -0.4374133348464966, -1.6506977081298828, 0.4991891384124756, 0.04439505934715271, 1.2544761896133423, 0.1460052877664566, -0.038085050880908966], [0.40088024735450745, -4.6066365242004395, 1.0369782447814941, 2.04268217086792, -3.4598803520202637, -1.0461899042129517, 3.3201794624328613, -0.21859171986579895], [-0.4426015317440033, -2.941908359527588, -0.38417407870292664, 1.763670563697815, -2.012829303741455, -0.08885464072227478, 2.178414821624756, -0.33837834000587463], [-0.563642680644989, -0.30507659912109375, -0.9097351431846619, -0.30467647314071655, 0.4223780035972595, 0.8180638551712036, -0.5559643507003784, 0.15685158967971802], [0.7954636812210083, -0.7966307997703552, -0.8076475858688354, -0.9463996291160583, 0.7827811241149902, 0.5936936736106873, -1.1778361797332764, 0.03883296251296997], [-0.3622554540634155, -3.8713340759277344, -0.13041314482688904, 1.8419113159179688, -2.5267741680145264, 0.2032914012670517, 2.482093095779419, 0.1308520883321762], [-1.9335111379623413, -0.7862910628318787, -2.9365975856781006, -0.2385215312242508, 0.8356003165245056, 3.6528382301330566, -1.9737255573272705, 1.5544970035552979]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate wider-view batch 02.

```execute
{"networks":["source"],"inputs":"/work/probes_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7109192609786987, -0.9763625264167786, -0.6764668226242065, -1.3915960788726807, 0.6198635101318359, 1.8547286987304688, -2.6675469875335693, 1.1555410623550415], [-2.9914169311523438, -1.1064109802246094, -4.299590110778809, 0.4591676592826843, 1.2161591053009033, 3.8343067169189453, -2.0217251777648926, 1.721755862236023], [2.0153656005859375, -5.184030055999756, 2.785799503326416, 0.8152985572814941, -3.6581625938415527, -0.7991159558296204, 1.4981573820114136, 0.968114972114563], [-1.316658616065979, -0.7981501817703247, -1.9142862558364868, 0.24723516404628754, 0.3743895888328552, 1.9132585525512695, -0.6225931644439697, 0.592920184135437], [-0.8230064511299133, 0.15206211805343628, -1.2273977994918823, -1.231561541557312, 0.6468732953071594, 1.6027183532714844, -2.044637680053711, 1.1389849185943604], [-0.15069539844989777, -0.3317503333091736, -0.9403311014175415, -1.4001734256744385, 0.5057335495948792, 1.9142186641693115, -2.4170026779174805, 1.3102014064788818], [0.05990321934223175, -2.15851092338562, 0.6694404482841492, 0.17886783182621002, -1.3829725980758667, 1.02513587474823, -0.3794066607952118, 1.017325520515442], [-2.0849251747131348, -0.629758894443512, -3.2186315059661865, 0.6516392230987549, 1.049545407295227, 2.1594207286834717, -0.8340618014335632, 0.18599414825439453], [2.4673404693603516, -2.177471160888672, 0.6317915916442871, -0.9044631719589233, -0.27806663513183594, -0.33961066603660583, -0.89847332239151, 0.5849435329437256], [1.2551677227020264, -1.2256025075912476, -0.7124078273773193, -0.5431503653526306, 0.5739142894744873, -0.6195778250694275, -0.3959813714027405, -0.06757263839244843], [1.3110320568084717, -3.3891899585723877, 0.9374777674674988, 1.2365217208862305, -2.061018466949463, -1.6703819036483765, 2.354651927947998, -0.4864419996738434], [1.3856364488601685, -3.2601113319396973, 0.36255142092704773, 1.5274866819381714, -1.561530351638794, -1.6817537546157837, 2.038764476776123, -0.6809590458869934], [-3.6995773315429688, 3.666104793548584, -4.350039005279541, -3.493340015411377, 3.0352730751037598, -1.3626885414123535, -0.996371865272522, -0.449138879776001], [2.1337733268737793, -1.3983404636383057, 0.08895605802536011, -1.2655811309814453, 0.33775943517684937, 0.1666635125875473, -1.746180772781372, 0.7018764615058899], [1.463122010231018, -2.5931754112243652, 0.49402791261672974, 0.6214037537574768, -1.200094223022461, -1.5298848152160645, 1.6812498569488525, -0.651681125164032], [-0.20613351464271545, -2.029571533203125, -1.608858585357666, 1.9519610404968262, -0.3324381709098816, -0.7610912919044495, 1.345944881439209, -0.8656557202339172]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 24: Astra

I’ll evaluate wider-view batch 03.

```execute
{"networks":["source"],"inputs":"/work/probes_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0706801414489746, -1.3213226795196533, -0.16812150180339813, -2.1397838592529297, 0.6340748071670532, 0.05863729864358902, -2.110417127609253, 0.603157103061676], [-1.5458197593688965, -0.18746420741081238, -2.4428951740264893, 0.8738278150558472, 0.8352977633476257, 0.3190082907676697, 0.3497178256511688, -0.8327435851097107], [-0.9040536880493164, -2.7728796005249023, -1.108305811882019, 1.4626667499542236, -1.3264098167419434, 1.4174472093582153, 0.9596623778343201, 0.8293675184249878], [-0.9431204199790955, -2.2669620513916016, -1.4272233247756958, 2.0846424102783203, -1.0952305793762207, 0.24428477883338928, 1.5873644351959229, -0.46741557121276855], [1.5154122114181519, -0.32380518317222595, -1.3359156847000122, -2.6231353282928467, 1.7242058515548706, 0.01541622169315815, -2.4420063495635986, 0.2648341655731201], [-0.7913508415222168, -0.9851898550987244, -1.4843809604644775, 0.5523102283477783, 0.22585953772068024, 1.1036359071731567, -0.22034892439842224, 0.24362938106060028], [-0.9204617142677307, -2.3027498722076416, -1.30746328830719, 1.0426629781723022, -0.7440778613090515, 2.0238168239593506, 0.2019864022731781, 1.0696680545806885], [-1.1412417888641357, -0.20666325092315674, -1.4571977853775024, 0.29631322622299194, 0.25597208738327026, 0.9470023512840271, -0.042490165680646896, -0.02647901512682438], [0.8668012022972107, -2.1622049808502197, -0.26866501569747925, -0.04386187717318535, -0.45503127574920654, 1.0536856651306152, -0.3579184412956238, 0.8410112857818604], [-1.8222544193267822, -2.1134557723999023, -2.7519235610961914, 2.7050721645355225, -0.6251422166824341, 0.1576908528804779, 1.8001121282577515, -0.9764075875282288], [-0.3852458596229553, -2.2960243225097656, -0.6325848698616028, 1.4131020307540894, -1.4474709033966064, -0.44415992498397827, 2.0909650325775146, -0.5937307476997375], [-1.120307445526123, -1.4938515424728394, -2.4073750972747803, 1.7631654739379883, 0.06283900141716003, -0.12662336230278015, 1.3437308073043823, -0.9918484091758728], [-0.49976786971092224, -0.24113363027572632, -1.9346271753311157, -0.06935487687587738, 1.0356603860855103, 0.3987845480442047, 0.020155450329184532, -0.6674216389656067], [1.1526583433151245, -1.436352014541626, -0.5477389693260193, -0.6680610179901123, 0.33394181728363037, 0.855400025844574, -1.1699869632720947, 0.5755302309989929], [-0.11152869462966919, -1.5851716995239258, -0.8447049856185913, 1.0318288803100586, -0.6689031720161438, -0.5196571946144104, 1.6123378276824951, -0.8937022089958191], [-2.824256420135498, -1.443185806274414, -4.143383979797363, 2.295788288116455, 0.6367948651313782, 1.0326111316680908, 0.6020361185073853, -0.5026112198829651]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate wider-view batch 04.

```execute
{"networks":["source"],"inputs":"/work/probes_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.7768383026123047, -1.258929967880249, -0.22331362962722778, -2.9476964473724365, 1.0022339820861816, -0.9213988184928894, -1.8160665035247803, 0.3092285394668579], [-1.8578027486801147, -1.0148009061813354, -3.6529765129089355, 1.1620821952819824, 1.4263962507247925, 1.3498212099075317, -0.6534917950630188, 0.04975094646215439], [0.8912492394447327, -3.7092809677124023, 0.6098454594612122, 1.4858609437942505, -2.235750675201416, -1.3675999641418457, 2.734919786453247, -0.46782419085502625], [0.4291904866695404, -2.707843542098999, -1.1253434419631958, 1.8127291202545166, -0.7054070234298706, -2.0193099975585938, 2.5832695960998535, -1.633283019065857], [0.5486013889312744, -0.18490487337112427, -1.0485283136367798, -2.3464462757110596, 1.3523097038269043, -0.5909765958786011, -1.4823938608169556, 0.6351031064987183], [1.7811723947525024, -1.4233458042144775, -0.09989389777183533, -0.8360242247581482, 0.27273792028427124, 0.02087019756436348, -1.0096726417541504, 0.36587271094322205], [1.1399174928665161, -3.197829246520996, 0.630182683467865, 1.1073757410049438, -1.7696515321731567, -1.4814379215240479, 2.360353469848633, -0.6621363162994385], [-0.6731195449829102, -1.5624605417251587, -2.8220951557159424, 2.0694518089294434, 0.7249636054039001, -1.0519665479660034, 1.3806464672088623, -1.7535737752914429], [2.381929874420166, -3.423572301864624, 1.441597580909729, -0.6664260625839233, -1.1773762702941895, 0.2990798354148865, -0.6498538851737976, 1.0493712425231934], [0.45379191637039185, -2.0540401935577393, 0.4885472059249878, 0.3421781063079834, -1.0785813331604004, 0.22467650473117828, 0.5951032042503357, 0.2888241112232208], [1.0294604301452637, -5.3134541511535645, 1.5407606363296509, 2.0012149810791016, -3.648935556411743, -1.1356699466705322, 3.37170147895813, 0.02129449136555195], [0.7914679646492004, -4.428778648376465, 1.2227120399475098, 1.8351998329162598, -3.2322182655334473, -1.1737632751464844, 3.08896803855896, -0.20332562923431396], [-2.193758964538574, 1.5564429759979248, -2.252944231033325, -1.3631021976470947, 1.1429449319839478, 1.097251057624817, -1.2818725109100342, 0.3457275927066803], [0.8399044275283813, -1.2050609588623047, -0.14584462344646454, -0.8507949709892273, 0.2622619867324829, 0.6959039568901062, -1.2101330757141113, 0.45069119334220886], [1.1453815698623657, -5.098630428314209, 1.2160924673080444, 1.6368615627288818, -3.095162868499756, -0.4637908637523651, 2.732069492340088, 0.3417629301548004], [-1.2356173992156982, -0.306687593460083, -1.6379454135894775, -0.21396128833293915, 0.34069496393203735, 1.9536638259887695, -0.8610250949859619, 0.7294741868972778]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 26: Astra

I’ll evaluate wider-view batch 05.

```execute
{"networks":["source"],"inputs":"/work/probes_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.0461001917719841, -0.8960721492767334, -0.7197635173797607, -0.45628273487091064, 0.09738528728485107, 1.6183066368103027, -1.3381879329681396, 1.0259445905685425], [-2.1235780715942383, -1.0905001163482666, -3.2058069705963135, 1.5658504962921143, 0.6260873675346375, 1.5147839784622192, -0.08800240606069565, 0.006034795194864273], [1.9316504001617432, -5.803283214569092, 2.4312305450439453, 1.2706867456436157, -3.9524314403533936, -0.7294280529022217, 2.235844850540161, 0.9203478693962097], [-1.7273329496383667, -1.155241847038269, -2.6446731090545654, 1.1218106746673584, 0.38446563482284546, 1.7689850330352783, -0.2692529559135437, 0.41870588064193726], [-0.2092979997396469, -0.506083607673645, -1.0676864385604858, -0.505826473236084, 0.31345701217651367, 1.5049302577972412, -1.2517342567443848, 0.8792524933815002], [-0.14940452575683594, -1.6207301616668701, -0.5293360948562622, 0.34930944442749023, -0.5366224050521851, 1.0015610456466675, -0.057504311203956604, 0.5938159823417664], [1.5100358724594116, -4.2610883712768555, 2.152373790740967, 0.42325836420059204, -2.965752124786377, -0.2716575860977173, 0.8243909478187561, 1.0429178476333618], [-2.099684715270996, -0.8955318331718445, -2.9641692638397217, 1.0303653478622437, 0.6070096492767334, 1.7459304332733154, -0.25175583362579346, 0.3840060532093048], [1.7896360158920288, -2.0173118114471436, -0.16408945620059967, -0.7283230423927307, 0.14066600799560547, 0.7981116771697998, -1.472190499305725, 0.9416213035583496], [-0.9190583229064941, -2.099029302597046, -1.9613311290740967, 2.6453006267547607, -0.5464343428611755, -0.8748592734336853, 1.8976022005081177, -1.2746663093566895], [0.5076969265937805, -3.0758249759674072, 0.3410530686378479, 1.6285789012908936, -2.022469997406006, -1.4285907745361328, 2.6172990798950195, -0.7123028635978699], [-0.5536725521087646, -2.4783411026000977, -1.8213160037994385, 2.9772655963897705, -0.8282010555267334, -1.6114627122879028, 2.6211278438568115, -1.752840280532837], [-0.7580257058143616, 0.4768930673599243, -2.2450337409973145, -0.9809700846672058, 1.8521829843521118, -0.11757783591747284, -0.7391323447227478, -0.4280147850513458], [1.713605284690857, -1.519701600074768, -0.08364255726337433, -0.7093359231948853, 0.21885977685451508, 0.31890973448753357, -1.2748405933380127, 0.6458005905151367], [0.8504561185836792, -2.633452892303467, 0.2629072368144989, 1.2517865896224976, -1.5110195875167847, -1.553495168685913, 2.2603938579559326, -0.9064213037490845], [-2.1302027702331543, -1.4982972145080566, -4.113882064819336, 2.728990316390991, 0.9828841090202332, -0.15359516441822052, 0.7524999380111694, -1.237913966178894]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 27: Astra

I’ll evaluate wider-view batch 06.

```execute
{"networks":["source"],"inputs":"/work/probes_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.421642929315567, -0.22654873132705688, -0.7971504330635071, -1.6352896690368652, 0.6612048745155334, 1.0167582035064697, -2.06923508644104, 0.7922505140304565], [-2.2059173583984375, -0.33118900656700134, -2.8590192794799805, 0.055672675371170044, 0.6579586863517761, 2.7330543994903564, -1.1096875667572021, 0.919715940952301], [-0.5665555596351624, -2.4619903564453125, -0.5939980745315552, 1.3148118257522583, -1.3548943996429443, 0.95948326587677, 1.0687199831008911, 0.46923941373825073], [-2.670963764190674, -0.7730915546417236, -2.90299129486084, 1.5929536819458008, -0.25535333156585693, 1.503267765045166, 0.8079874515533447, -0.4004024565219879], [-1.5863511562347412, 1.1578038930892944, -2.0027942657470703, -1.7201529741287231, 1.2158106565475464, 1.0257419347763062, -1.7930587530136108, 0.8421547412872314], [0.07888759672641754, -0.15226489305496216, -1.1326894760131836, -1.0124584436416626, 0.8045796155929565, 1.3704237937927246, -1.834468960762024, 0.5609010457992554], [-0.6840525269508362, -2.5833518505096436, -0.7265968918800354, 1.3356410264968872, -1.3992058038711548, 1.3245176076889038, 0.9703757762908936, 0.6189954280853271], [-2.9010190963745117, 0.2964337468147278, -3.3758037090301514, 0.9379812479019165, 0.8153330683708191, 1.3203105926513672, 0.12788303196430206, -0.4993322789669037], [1.8578391075134277, -1.924705982208252, 0.19969947636127472, -0.9393883347511292, -0.030254632234573364, 0.11932507157325745, -0.940187931060791, 0.5643985271453857], [1.3713511228561401, -1.1577481031417847, -0.8890993595123291, -0.9259035587310791, 0.8303543329238892, -0.5623576641082764, -0.30763259530067444, -0.3596457839012146], [-0.25225645303726196, -2.184244155883789, -0.6236730217933655, 1.371928095817566, -1.3617452383041382, -1.4287303686141968, 2.570317268371582, -1.2428348064422607], [-0.06858418136835098, -2.014631748199463, -1.0236284732818604, 1.5445433855056763, -0.8221988081932068, -1.5325204133987427, 2.3124125003814697, -1.402361273765564], [-2.4673962593078613, 2.3787195682525635, -3.2870571613311768, -2.165903091430664, 2.093719482421875, -1.7075492143630981, 0.08892862498760223, -1.1003559827804565], [2.2497401237487793, -0.918860912322998, -0.475346177816391, -2.2538280487060547, 1.0190906524658203, -0.47612264752388, -1.5960917472839355, 0.0716029554605484], [0.07740709185600281, -0.96490079164505, -0.756303071975708, 0.28647667169570923, -0.12407884001731873, -0.7166513800621033, 1.1898419857025146, -0.9292699098587036], [-2.2802300453186035, -1.4984196424484253, -3.633551597595215, 2.637439250946045, 0.3154289126396179, -0.22960491478443146, 1.401840090751648, -1.40664803981781]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate wider-view batch 07.

```execute
{"networks":["source"],"inputs":"/work/probes_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.068549156188965, -1.2969976663589478, 0.05221816897392273, -3.4576187133789062, 0.8620551824569702, -0.7678507566452026, -2.4167182445526123, 0.5995455384254456], [-1.6004154682159424, -1.6972606182098389, -3.1742782592773438, 2.9532246589660645, 0.2520274519920349, -0.5870524644851685, 1.4054675102233887, -1.5157828330993652], [-0.5059105157852173, -2.4304659366607666, -1.0405094623565674, 1.5992310047149658, -1.163358449935913, -0.744487464427948, 2.2488834857940674, -0.7439895272254944], [-0.300761342048645, -2.3907663822174072, -1.2959370613098145, 2.2946808338165283, -0.9039968848228455, -1.6405212879180908, 2.506824016571045, -1.492392659187317], [2.515282154083252, -0.44264543056488037, -0.48829060792922974, -3.199615716934204, 1.2263823747634888, -0.6628639698028564, -2.2505483627319336, 0.26784414052963257], [-0.9970226883888245, -1.5766311883926392, -1.8750394582748413, 1.2563666105270386, -0.1188453659415245, 0.2958497405052185, 0.9590171575546265, -0.15686802566051483], [-0.2349713146686554, -1.5226463079452515, -1.0855151414871216, 1.0214914083480835, -0.4582648277282715, -0.8352956175804138, 1.7031091451644897, -0.9721149206161499], [-1.2704826593399048, -1.485877513885498, -2.375878095626831, 2.141862630844116, 0.05543205142021179, -0.37010350823402405, 1.2007992267608643, -1.0018140077590942], [1.8532884120941162, -3.0503616333007812, 1.222471833229065, 0.03510117530822754, -1.2750017642974854, -0.36238864064216614, 0.40832024812698364, 0.40513962507247925], [-0.6401100158691406, -0.5757982730865479, -0.7993155121803284, 0.3122478127479553, -0.10019856691360474, 0.7924415469169617, 0.1522788405418396, -0.03157609701156616], [1.510542392730713, -4.769601821899414, 2.211493968963623, 1.6592540740966797, -3.6186954975128174, -1.863533854484558, 3.3010997772216797, -0.29351896047592163], [-0.44185054302215576, -2.3785717487335205, -0.4874097406864166, 1.5920543670654297, -1.5079413652420044, -0.1847023218870163, 1.8485840559005737, -0.5278026461601257], [-2.061032772064209, 1.3742742538452148, -1.825944185256958, -1.431300401687622, 1.2258774042129517, 0.1918601095676422, -0.9073293805122375, 0.28855615854263306], [0.10600979626178741, -0.5548153519630432, -0.7400088310241699, -0.6374579668045044, 0.6193562150001526, 0.4505731761455536, -0.7429904341697693, 0.11911740154027939], [1.8164278268814087, -5.169722557067871, 2.144335985183716, 1.649004340171814, -3.558910846710205, -1.7201734781265259, 3.3081812858581543, -0.2128582000732422], [-0.6897686719894409, -0.7707523703575134, -1.8369457721710205, -0.4784034490585327, 0.6802846789360046, 2.8088717460632324, -1.891474962234497, 1.2932676076889038]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate the final wider-view batch.

```execute
{"networks":["source"],"inputs":"/work/probes_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1256376504898071, -0.7944632768630981, -0.4513605833053589, -1.3208296298980713, 0.5137702822685242, 0.9937634468078613, -1.8762203454971313, 0.7446714043617249], [-2.0611090660095215, -1.0343163013458252, -4.046291351318359, 0.6508396863937378, 1.6192137002944946, 2.768336057662964, -1.8747260570526123, 0.9970618486404419], [2.1501498222351074, -5.232194900512695, 2.867649793624878, 0.7878910303115845, -3.7003822326660156, -1.130661129951477, 1.8941370248794556, 0.8293551802635193], [-0.28106412291526794, -2.2640552520751953, -1.4004926681518555, 1.1879711151123047, -0.3201465904712677, 0.6930022835731506, 0.6199849843978882, 0.016728704795241356], [-1.61514151096344, 0.858528196811676, -2.7220046520233154, -0.8603879809379578, 1.3695552349090576, 1.668637990951538, -1.4577020406723022, 0.24594180285930634], [0.3653261959552765, -0.11730381101369858, -0.7062084078788757, -1.6209888458251953, 0.543240487575531, 1.0835293531417847, -2.009040117263794, 0.9521390795707703], [1.0462095737457275, -2.9271504878997803, 1.408578872680664, 0.10354608297348022, -1.7547248601913452, 0.15254512429237366, 0.20495618879795074, 0.8396775126457214], [-1.6185708045959473, -1.0155963897705078, -3.3142855167388916, 1.8567653894424438, 0.9742301106452942, 0.5670852661132812, 0.2656502425670624, -1.005613088607788], [2.614521026611328, -2.732978582382202, 0.6519863605499268, -0.5754822492599487, -0.5530757308006287, -0.3040507733821869, -0.6484467387199402, 0.6558545231819153], [1.6207889318466187, -1.6160796880722046, -0.603593111038208, -0.2351178675889969, 0.33038461208343506, -0.7693783044815063, -0.17377713322639465, -0.12539607286453247], [1.2972222566604614, -3.3046932220458984, 0.6985098719596863, 1.2756778001785278, -1.9635753631591797, -1.821683406829834, 2.5383381843566895, -0.7679091095924377], [0.5223876237869263, -3.185516595840454, -0.6309356689453125, 2.483426570892334, -1.5450092554092407, -1.610019326210022, 2.593895435333252, -1.2514655590057373], [-3.557858467102051, 3.6148455142974854, -4.391209602355957, -3.353048324584961, 2.9905359745025635, -1.4475775957107544, -0.8327800631523132, -0.6421896815299988], [1.665521264076233, -1.5823860168457031, -0.008213033899664879, -0.5730276703834534, -0.0007113665342330933, 0.2572234869003296, -1.0253865718841553, 0.6455583572387695], [1.0578657388687134, -2.351236581802368, -0.04986150562763214, 0.8791791200637817, -1.0883995294570923, -1.5829081535339355, 1.9974968433380127, -1.00885009765625], [-1.3377658128738403, -1.89870285987854, -3.0444962978363037, 2.8450427055358887, 0.06758914887905121, -0.4107086956501007, 1.4336981773376465, -1.3342947959899902]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 30: Astra

I’ll evaluate the predeclared coat studies separately; they test appearance cues without animal geometry.

```execute
{"networks":["source"],"inputs":"/work/probes_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.2894554138183594, 0.17384794354438782, -1.5559439659118652, 0.012018837034702301, 0.23953165113925934, 0.35839328169822693, 0.06278543174266815, 0.05818910896778107], [-2.588284492492676, 3.338552236557007, -3.5986835956573486, -5.214285850524902, 3.067862033843994, -0.6809520125389099, -2.783804178237915, 1.093693494796753], [-2.0217373371124268, -1.214227557182312, -0.9469085335731506, 0.6885830760002136, -1.5801239013671875, 2.034651279449463, -0.28744086623191833, 1.4767060279846191], [0.24214887619018555, -2.7380435466766357, 1.4108268022537231, 1.2755719423294067, -2.853069543838501, -2.1697099208831787, 2.716616630554199, -0.5299124121665955], [-1.079223394393921, 0.13005894422531128, -1.639083743095398, -0.07367929816246033, 0.32856935262680054, 0.5848637223243713, -0.1672183871269226, 0.1736680567264557], [-1.6347365379333496, -0.986640989780426, -2.2148022651672363, 0.8789989948272705, 0.030789107084274292, 1.9719645977020264, -0.402652770280838, 0.8529006242752075], [-2.055450916290283, -0.18604150414466858, -1.844860553741455, -0.1844007819890976, -0.32251957058906555, 2.8579187393188477, -1.1574642658233643, 1.4142359495162964], [-2.0052385330200195, 2.6715049743652344, -3.5318803787231445, -3.9236741065979004, 2.311091423034668, 1.9787132740020752, -4.120275974273682, 1.7181252241134644], [-1.7702805995941162, -4.972450256347656, -1.0664443969726562, 3.252548933029175, -3.716461420059204, 0.30785030126571655, 3.6250619888305664, 0.22991874814033508], [-2.3632779121398926, 2.9621520042419434, -3.4733824729919434, -4.208339691162109, 2.2145164012908936, 1.797734022140503, -4.11479377746582, 2.000300407409668], [-2.223158359527588, -0.1561855971813202, -0.5249214768409729, -0.2996234893798828, -1.6250571012496948, 1.7755706310272217, -1.0519863367080688, 1.7070988416671753], [1.0540822744369507, -3.887767791748047, 3.9680073261260986, 0.4962794780731201, -5.002278804779053, -2.686863899230957, 2.4424009323120117, 0.8882902264595032], [-2.7328877449035645, 1.478499174118042, -3.377192735671997, -1.2472950220108032, 1.6509066820144653, 2.4011385440826416, -1.649322748184204, -0.06076058745384216], [-1.1596795320510864, -0.04225775599479675, -1.738938570022583, -0.03232978284358978, 0.3604894280433655, 1.2484309673309326, -0.6457115411758423, 0.667095959186554], [-1.9117597341537476, -0.38665133714675903, -1.1793009042739868, -0.27387744188308716, -0.9297674894332886, 2.724761486053467, -1.2395306825637817, 1.6951452493667603], [1.4430785179138184, 2.385164737701416, -2.0570244789123535, -7.43096399307251, 2.580059289932251, -0.31492486596107483, -5.916243076324463, 2.386704444885254]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 31: Astra

I’ll evaluate coat-study batch 02.

```execute
{"networks":["source"],"inputs":"/work/probes_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.504422903060913, 0.9143504500389099, -1.846153736114502, -1.4137364625930786, 0.7831432819366455, 1.428466558456421, -1.549775242805481, 0.7892611622810364], [-0.7451027035713196, 3.5297253131866455, -3.123218297958374, -6.678957939147949, 2.693619966506958, 0.2980045676231384, -5.141010761260986, 2.4005942344665527], [-2.0084288120269775, 0.20404154062271118, -1.2547322511672974, -1.0057893991470337, -0.7111724019050598, 2.79028058052063, -1.9513450860977173, 2.066657304763794], [-1.2704745531082153, 2.0412187576293945, -2.7105190753936768, -2.351233959197998, 1.8189373016357422, 0.2518712282180786, -1.5530500411987305, 0.17586717009544373], [-1.0930572748184204, 0.5274537801742554, -2.183842182159424, -0.9721817970275879, 1.6025210618972778, 0.9916526079177856, -1.4218660593032837, 0.122573122382164], [-1.7907825708389282, 1.729518175125122, -2.655050039291382, -2.2883243560791016, 1.4070669412612915, 1.437868595123291, -2.256669282913208, 0.8344929218292236], [-2.2647037506103516, 0.8944259881973267, -2.0615177154541016, -0.9015941023826599, 0.3772403597831726, 2.2965221405029297, -1.6136679649353027, 1.1526896953582764], [-3.2682766914367676, 3.9067018032073975, -4.639294147491455, -5.112489700317383, 3.622976303100586, -0.2467166632413864, -2.9923102855682373, 0.9402145147323608], [-1.3625468015670776, -5.055044651031494, -0.5128380656242371, 3.0736608505249023, -3.899162769317627, 0.04359954968094826, 3.6373250484466553, 0.25998878479003906], [-3.121090888977051, 2.5502235889434814, -3.8325164318084717, -2.52850604057312, 2.310906171798706, 1.3184373378753662, -1.9791510105133057, -0.09461445361375809], [-2.112356662750244, 0.19604769349098206, -0.5038827061653137, -0.7427289485931396, -1.4183964729309082, 1.7692095041275024, -1.3639726638793945, 1.7830486297607422], [0.7137333750724792, -2.545647621154785, 2.5848276615142822, 0.1670113354921341, -3.2613461017608643, -2.08251690864563, 1.7237379550933838, 0.4492674767971039], [-4.000422954559326, 3.329134225845337, -4.391371250152588, -2.5851473808288574, 2.8261630535125732, -0.7235454320907593, -0.9438169598579407, -0.569247305393219], [-1.3763803243637085, -0.9230256080627441, -1.9350228309631348, 0.6458299160003662, 8.963048458099365e-05, 2.026500940322876, -0.571770429611206, 1.0173795223236084], [-1.9748059511184692, 0.31372275948524475, -1.6617826223373413, -0.7729592323303223, -0.21172329783439636, 2.7838830947875977, -1.645124077796936, 1.5767347812652588], [-0.009194858372211456, 3.0252246856689453, -2.853743314743042, -6.6078619956970215, 2.768721103668213, 0.2619253993034363, -5.310081958770752, 2.205019950866699]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate coat-study batch 03.

```execute
{"networks":["source"],"inputs":"/work/probes_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.8728286027908325, 1.213888168334961, -2.182011604309082, -1.4332349300384521, 0.9100554585456848, 1.4140304327011108, -1.4375702142715454, 0.6823764443397522], [-3.6512889862060547, 4.174418926239014, -4.840813636779785, -5.115428924560547, 3.660843849182129, -0.18184439837932587, -3.0347001552581787, 0.96750408411026], [-2.0507922172546387, 0.09403233230113983, -1.4341257810592651, -0.7701131701469421, -0.6620866060256958, 2.8658127784729004, -1.7438105344772339, 1.968144178390503], [0.5154419541358948, -2.8310132026672363, 2.0626401901245117, 0.9458365440368652, -3.306218385696411, -2.0234246253967285, 2.4389567375183105, -0.09170767664909363], [-2.7635679244995117, 1.9684534072875977, -3.2748985290527344, -1.6821516752243042, 1.3918368816375732, 1.6348024606704712, -1.6303486824035645, 0.3999059200286865], [-2.068233013153076, 0.9763233065605164, -2.5469810962677, -1.2756789922714233, 0.9002218246459961, 2.261876344680786, -1.808746337890625, 1.0349303483963013], [-1.9861654043197632, -0.1609838902950287, -1.716267466545105, -0.26034754514694214, -0.4999455213546753, 3.0200040340423584, -1.350539207458496, 1.5755021572113037], [-2.984006404876709, 3.2250895500183105, -3.7632081508636475, -3.362826108932495, 2.1209182739257812, 1.4190911054611206, -2.9133100509643555, 1.1922533512115479], [-1.654815435409546, -5.170267105102539, -0.9008222818374634, 3.3251309394836426, -3.9293038845062256, 0.14270979166030884, 3.8194820880889893, 0.16927297413349152], [-2.2213993072509766, 2.994901418685913, -3.4202513694763184, -4.360540390014648, 2.2058393955230713, 1.873536467552185, -4.308698654174805, 2.1020214557647705], [-2.3130359649658203, -0.18564149737358093, -0.7948498129844666, -0.053131502121686935, -1.433533787727356, 1.82398521900177, -0.8510872721672058, 1.525107979774475], [0.5963748097419739, 0.25841212272644043, -1.0365062952041626, -1.4758901596069336, 0.9229748845100403, -0.4131301939487457, -0.9589790105819702, -0.02539295144379139], [-3.14786958694458, 1.9471969604492188, -3.825690269470215, -1.5544294118881226, 1.9384363889694214, 2.370274782180786, -1.7558891773223877, -0.16776975989341736], [-1.033028244972229, -0.18920496106147766, -1.6292134523391724, 0.46962833404541016, 0.1806032806634903, 0.43842265009880066, 0.04496835917234421, -0.005301227793097496], [-2.891643524169922, 1.8264226913452148, -2.70068621635437, -1.5495061874389648, 0.8150439858436584, 2.2443130016326904, -1.8222683668136597, 1.0131361484527588], [1.5869170427322388, 2.326218605041504, -1.9737536907196045, -7.48117208480835, 2.5485150814056396, -0.3251766860485077, -5.996544361114502, 2.381532669067383]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 33: Astra

I’ll evaluate coat-study batch 04.

```execute
{"networks":["source"],"inputs":"/work/probes_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.2364435195922852, 0.8020550012588501, -1.4422663450241089, -1.3957111835479736, 0.5036216378211975, 1.0866422653198242, -1.3407796621322632, 0.8493221998214722], [0.10631848871707916, 3.1172943115234375, -2.6729588508605957, -7.074890613555908, 2.6955947875976562, 0.014390166848897934, -5.492292881011963, 2.4634907245635986], [-1.91476309299469, -0.4789261221885681, -1.0732916593551636, -0.32350772619247437, -1.079614520072937, 2.7016682624816895, -1.3387292623519897, 1.95794677734375], [0.6937283873558044, -2.350327253341675, 1.9060372114181519, 0.3762713074684143, -2.634056568145752, -1.8913458585739136, 1.778861403465271, 0.0493403896689415], [-1.5117878913879395, 0.8767880201339722, -2.922375202178955, -1.3629839420318604, 1.8729833364486694, 1.764349102973938, -2.135560989379883, 0.37159788608551025], [-1.222217321395874, -0.6952369809150696, -1.8335176706314087, 0.09888212382793427, 0.23531658947467804, 2.1937313079833984, -0.9794222116470337, 1.1063547134399414], [-2.034444570541382, -0.0850755050778389, -1.9139819145202637, -0.4484303593635559, -0.2123807668685913, 3.2123115062713623, -1.5813841819763184, 1.6621235609054565], [-3.3679556846618652, 4.076178550720215, -4.423530578613281, -5.5885539054870605, 3.547595739364624, -0.4798714816570282, -3.1588594913482666, 1.2591617107391357], [-1.3405238389968872, -4.830254554748535, -0.5610367059707642, 2.7562224864959717, -3.6014833450317383, 0.49451056122779846, 3.1354057788848877, 0.5420487523078918], [-3.0237302780151367, 2.4567830562591553, -3.5735414028167725, -2.4319052696228027, 2.1998636722564697, 1.0154075622558594, -1.7748663425445557, -0.03521014004945755], [-2.035947561264038, 0.044062647968530655, -0.3538249731063843, -0.7391732335090637, -1.591621994972229, 1.872680902481079, -1.4096330404281616, 1.8341364860534668], [0.8438109755516052, -3.5488264560699463, 2.9287755489349365, 0.9588032960891724, -4.153341293334961, -2.4443180561065674, 2.681929349899292, 0.2735457420349121], [-3.8317208290100098, 3.3054676055908203, -4.3435516357421875, -2.6697068214416504, 2.8353185653686523, -1.0483874082565308, -0.7760066986083984, -0.6980578303337097], [-1.4931018352508545, 0.5301908254623413, -1.969338297843933, -0.735821545124054, 0.5711529850959778, 1.5917534828186035, -1.1627745628356934, 0.8246516585350037], [-1.8859609365463257, -0.28660547733306885, -1.4700597524642944, -0.37243151664733887, -0.5904983878135681, 2.9750170707702637, -1.437089204788208, 1.6939548254013062], [-0.8787684440612793, 3.455559730529785, -3.3113279342651367, -6.273139953613281, 2.8050811290740967, 0.4360786974430084, -4.936184883117676, 2.1161248683929443]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate coat-study batch 05.

```execute
{"networks":["source"],"inputs":"/work/probes_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.431838870048523, 0.9335705041885376, -1.7148585319519043, -1.309143304824829, 0.6600761413574219, 1.1539901494979858, -1.2566990852355957, 0.678887128829956], [-3.3168530464172363, 4.116587162017822, -4.495405197143555, -5.655326843261719, 3.5877468585968018, -0.3867339491844177, -3.2605605125427246, 1.2878741025924683], [-1.9055252075195312, -0.09917738288640976, -0.9784093499183655, -0.630625307559967, -1.042811393737793, 2.486722469329834, -1.481817603111267, 1.9014225006103516], [-0.7597945332527161, 1.5986504554748535, -2.3260838985443115, -2.112029790878296, 1.679366946220398, 0.12068092823028564, -1.4758471250534058, 0.10732437670230865], [-2.1812238693237305, 1.5045894384384155, -2.6329798698425293, -1.3424654006958008, 1.0205328464508057, 1.2856571674346924, -1.2537460327148438, 0.42483606934547424], [-1.5627623796463013, 1.5705031156539917, -2.196011543273926, -2.016197919845581, 1.0962196588516235, 0.9917575716972351, -1.755750298500061, 0.7418925166130066], [-2.690169334411621, 1.1676092147827148, -2.5286810398101807, -0.9454235434532166, 0.5994568467140198, 2.4978933334350586, -1.5929155349731445, 1.0433686971664429], [-2.881758213043213, 3.3304684162139893, -3.750720500946045, -3.9143118858337402, 2.207247734069824, 1.5821280479431152, -3.4938600063323975, 1.61478590965271], [-1.5137906074523926, -4.951500415802002, -0.810725212097168, 3.085721015930176, -3.7036683559417725, 0.1642482876777649, 3.605956554412842, 0.1937837153673172], [-2.6903576850891113, 3.0984554290771484, -3.690793752670288, -4.069919109344482, 2.2020976543426514, 2.0433921813964844, -4.051908493041992, 1.9497920274734497], [-2.29902982711792, -0.15937158465385437, -0.6079908609390259, -0.22231872379779816, -1.5873463153839111, 1.7595382928848267, -0.9800318479537964, 1.6468780040740967], [0.6369165778160095, -2.703456163406372, 2.4835586547851562, 0.48443228006362915, -3.3651843070983887, -2.1058387756347656, 1.9859943389892578, 0.3115088641643524], [-2.995236396789551, 1.8911359310150146, -3.5376386642456055, -1.5825800895690918, 1.8087540864944458, 2.15492844581604, -1.6911684274673462, -0.06998030841350555], [-1.6397361755371094, -1.099474549293518, -2.112266778945923, 0.9351938962936401, -0.09168572723865509, 1.8614084720611572, -0.21186652779579163, 0.8252786993980408], [-2.145134449005127, -0.10423015803098679, -1.8408644199371338, -0.26266130805015564, -0.34342411160469055, 2.8766326904296875, -1.277526617050171, 1.4858342409133911], [1.072884440422058, 2.6243414878845215, -2.306793212890625, -7.3417205810546875, 2.6716578006744385, -0.11136758327484131, -5.9215312004089355, 2.420628547668457]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 35: Astra

I’ll evaluate coat-study batch 06.

```execute
{"networks":["source"],"inputs":"/work/probes_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.3729935884475708, 0.8736722469329834, -1.6297309398651123, -1.2663965225219727, 0.6183767318725586, 1.0963280200958252, -1.2197000980377197, 0.6648932099342346], [-0.17481112480163574, 3.260817050933838, -2.817473888397217, -6.972961902618408, 2.6991238594055176, 0.11824119091033936, -5.415398120880127, 2.4613027572631836], [-2.019174098968506, -0.1569231152534485, -1.2327117919921875, -0.44393181800842285, -0.880205512046814, 2.5862951278686523, -1.3943984508514404, 1.8342163562774658], [0.6600087285041809, -3.127073287963867, 2.6744329929351807, 0.8155568242073059, -3.8290791511535645, -2.289585828781128, 2.472641706466675, 0.19694095849990845], [-1.3034125566482544, 0.6614620685577393, -2.6624555587768555, -1.178585171699524, 1.7738368511199951, 1.6089906692504883, -1.9630393981933594, 0.27359578013420105], [-1.625550627708435, 0.6678944826126099, -2.030088424682617, -1.015356183052063, 0.6349080801010132, 1.8072810173034668, -1.4597132205963135, 0.9419546723365784], [-2.0293030738830566, -0.2581101059913635, -1.6902426481246948, -0.2633587718009949, -0.5039820075035095, 3.0796542167663574, -1.4289467334747314, 1.672703742980957], [-3.3590636253356934, 3.9712183475494385, -4.5303263664245605, -5.31858491897583, 3.6004302501678467, -0.44623690843582153, -2.9976091384887695, 1.0474848747253418], [-0.7878460884094238, -4.497820854187012, 0.09095771610736847, 2.189192771911621, -3.4334444999694824, 0.5504108667373657, 2.470240354537964, 0.8127694725990295], [-2.756178379058838, 2.2392537593841553, -3.1435022354125977, -2.3335113525390625, 2.1056838035583496, 0.6013966202735901, -1.5838243961334229, 0.07671022415161133], [-2.2078299522399902, 0.7980918884277344, -0.36562058329582214, -1.6309682130813599, -1.3701168298721313, 1.8925973176956177, -2.1269569396972656, 2.1488373279571533], [-0.48281970620155334, 1.2796207666397095, -2.19061279296875, -1.8832558393478394, 1.578770637512207, 0.2691829800605774, -1.4858306646347046, 0.06439948827028275], [-3.9029393196105957, 3.5517492294311523, -4.537646770477295, -3.0781147480010986, 3.046684741973877, -1.1734168529510498, -0.8820000886917114, -0.6543076634407043], [-1.3855996131896973, 1.4338648319244385, -2.1000516414642334, -2.0238876342773438, 1.0894042253494263, 1.0680475234985352, -1.8791459798812866, 0.7699515223503113], [-2.208425998687744, 1.1307576894760132, -1.8154723644256592, -1.2754676342010498, 0.32145625352859497, 2.15712833404541, -1.8508309125900269, 1.3014837503433228], [-1.3782514333724976, 3.6270203590393066, -3.6256392002105713, -5.929145812988281, 2.8106863498687744, 0.6596236824989319, -4.707217693328857, 2.0212597846984863]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 36: Astra

I’ll evaluate coat-study batch 07.

```execute
{"networks":["source"],"inputs":"/work/probes_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4155676364898682, 0.8396801948547363, -1.74257493019104, -0.9932539463043213, 0.6312670111656189, 0.858913242816925, -0.8529377579689026, 0.4313220977783203], [-2.988704204559326, 3.8125312328338623, -4.129735469818115, -5.510055065155029, 3.3934454917907715, -0.5120509266853333, -3.0786945819854736, 1.198970913887024], [-1.9167563915252686, -0.7643144130706787, -0.7073876857757568, 0.0062308236956596375, -1.5690538883209229, 2.3191890716552734, -0.9571858048439026, 1.8465144634246826], [-0.01396964117884636, -2.156310796737671, 0.8906499743461609, 1.1355284452438354, -2.2690577507019043, -1.7689837217330933, 2.2702877521514893, -0.6003313660621643], [-1.6911770105361938, 0.9810423851013184, -2.20745587348938, -0.8584317564964294, 0.7657334208488464, 1.1134912967681885, -0.8654046058654785, 0.33931782841682434], [-1.4170646667480469, -0.7832280993461609, -1.9370381832122803, 0.4274945855140686, 0.10440686345100403, 2.0430757999420166, -0.6170807480812073, 0.9810511469841003], [-2.18760347366333, -0.0901191309094429, -1.9937225580215454, -0.2986200451850891, -0.29593685269355774, 3.1595358848571777, -1.4231977462768555, 1.6098480224609375], [-2.3341922760009766, 2.8650269508361816, -3.4747893810272217, -3.7532711029052734, 2.145737886428833, 1.6751329898834229, -3.6034488677978516, 1.601906180381775], [-1.235978364944458, -5.025208473205566, -0.4774188697338104, 2.875253438949585, -3.7584307193756104, 0.2108704149723053, 3.4742517471313477, 0.3432333469390869], [-2.5438613891601562, 3.095825433731079, -3.642335891723633, -3.997983694076538, 2.2616474628448486, 1.7169923782348633, -3.8183085918426514, 1.741060733795166], [-2.240055561065674, -0.00362347811460495, -0.6168864965438843, -0.44850122928619385, -1.4985967874526978, 1.9138671159744263, -1.2167847156524658, 1.7312278747558594], [0.5908212065696716, -3.490189552307129, 2.6014702320098877, 1.2629345655441284, -4.089977741241455, -2.4603960514068604, 2.987638235092163, 0.005595561116933823], [-2.7959842681884766, 1.990384578704834, -2.936990737915039, -1.8494744300842285, 1.6645182371139526, 1.3618993759155273, -1.5094712972640991, 0.06386035680770874], [-1.3094316720962524, 0.42491018772125244, -1.8025858402252197, -0.7119147777557373, 0.5279514193534851, 1.4859917163848877, -1.1611491441726685, 0.8349047303199768], [-1.952022910118103, -0.2704872786998749, -1.388082504272461, -0.25693410634994507, -0.7345886826515198, 2.7778050899505615, -1.2680336236953735, 1.6090322732925415], [0.8353641033172607, 2.752718687057495, -2.4597017765045166, -7.262946128845215, 2.733698606491089, -0.11856482923030853, -5.796632289886475, 2.410994529724121]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 37: Astra

I’ll evaluate the final coat-study batch.

```execute
{"networks":["source"],"inputs":"/work/probes_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.280385136604309, 0.6318957805633545, -1.6226168870925903, -1.1989842653274536, 0.5932830572128296, 1.5342869758605957, -1.4399398565292358, 0.8226492404937744], [-0.6348794102668762, 3.540607452392578, -3.1501026153564453, -6.831906795501709, 2.7868854999542236, 0.21527434885501862, -5.257040500640869, 2.414032220840454], [-1.811251163482666, -0.04833564907312393, -0.636293888092041, -0.952846348285675, -1.2243643999099731, 2.438436269760132, -1.8004415035247803, 2.0611021518707275], [-0.9644399881362915, 1.7491501569747925, -2.6188321113586426, -2.165713310241699, 1.8048932552337646, 0.36342066526412964, -1.6299864053726196, 0.1352776288986206], [-0.931486964225769, 0.3795982897281647, -2.1486005783081055, -0.8990195393562317, 1.5886412858963013, 1.1138678789138794, -1.5221259593963623, 0.12046609818935394], [-1.1815754175186157, 1.1990493535995483, -2.056807518005371, -1.9956194162368774, 1.1473543643951416, 1.229200839996338, -2.03646183013916, 0.7755003571510315], [-2.0928149223327637, 0.7621760964393616, -1.7702350616455078, -0.8049126267433167, 0.19109852612018585, 2.158451557159424, -1.5034716129302979, 1.115511417388916], [-3.197450637817383, 3.9798800945281982, -4.641506195068359, -5.333887577056885, 3.671398639678955, -0.23286469280719757, -3.227137565612793, 1.1037516593933105], [-1.7660434246063232, -4.951100826263428, -1.0810118913650513, 3.2589900493621826, -3.692138910293579, 0.3679032623767853, 3.5598576068878174, 0.2786075472831726], [-3.0584940910339355, 2.485792636871338, -3.7932567596435547, -2.5186522006988525, 2.2749593257904053, 1.4753986597061157, -2.1079609394073486, -0.03280692547559738], [-2.220032215118408, -0.45175570249557495, -0.4138946533203125, -0.016224555671215057, -1.829145073890686, 1.7187421321868896, -0.8261722326278687, 1.6304486989974976], [0.9745739698410034, -2.9889039993286133, 2.65445613861084, 0.4153202772140503, -3.3494207859039307, -2.3089652061462402, 2.087204694747925, 0.2721269428730011], [-4.272481918334961, 3.5751469135284424, -4.472823143005371, -2.805455446243286, 2.850189685821533, -0.47016641497612, -1.2618801593780518, -0.2524239718914032], [-1.6208447217941284, -1.0399508476257324, -2.2096095085144043, 0.906720757484436, -0.011263549327850342, 2.069340229034424, -0.46853208541870117, 0.9519494771957397], [-2.0350728034973145, -0.11418173462152481, -1.7787630558013916, -0.3625760078430176, -0.31329017877578735, 2.9576504230499268, -1.3976296186447144, 1.5546329021453857], [0.4352584481239319, 2.890951633453369, -2.62139630317688, -6.97422981262207, 2.7911033630371094, 0.0243372842669487, -5.557840824127197, 2.2654542922973633]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 38: Astra

I’ll summarize the fixed probes and their paired logit contrasts. The coat-only studies lack species geometry, so I’ll keep them separate from the animal illustrations.

```python
# WHY: Descriptively summarize EXECUTE outputs; no regression, optimization,
# network evaluation, or input selection is performed.
import numpy as np
from scipy.special import softmax
M=np.load("/work/probe_manifest.npz")
outs=[]
for p in range(1,33):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved output keys:",f.files)
    outs.append(f["source__outputs"])
L=np.concatenate(outs)
P=softmax(L,axis=1)
np.savez("/work/probe_results.npz",logits=L,probabilities=P,**{k:M[k] for k in M.files})
pairs=[(0,2),(1,4),(3,6),(7,5)]
for family in range(3):
    print("\nFAMILY",family)
    means=np.array([P[(M["families"]==family)&(M["labels"]==j)].mean(0) for j in range(8)])
    print("Mean probabilities:\n",np.round(means,3))
    for d,c in pairs:
        z=L[:,d]-L[:,c]
        zd=z[(M["families"]==family)&(M["labels"]==d)]
        zc=z[(M["families"]==family)&(M["labels"]==c)]
        print("dog/cat",d,c,"mean dog-minus-cat logits by breed:",
              round(zd.mean(),3),round(zc.mean(),3),
              "difference",round((zd-zc).mean(),3),
              "matched positive fraction",round(np.mean(zd>zc),3))
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of EXECUTE results.

**Test harness** (ran the program)

~~~~text
Saved output keys: ['source__outputs']

FAMILY 0
Mean probabilities:
 [[0.526 0.008 0.102 0.01  0.04  0.138 0.006 0.171]
 [0.154 0.026 0.063 0.232 0.1   0.195 0.134 0.095]
 [0.039 0.    0.1   0.204 0.001 0.006 0.635 0.014]
 [0.028 0.008 0.02  0.344 0.029 0.039 0.508 0.023]
 [0.211 0.176 0.062 0.025 0.205 0.141 0.032 0.146]
 [0.381 0.017 0.112 0.071 0.057 0.12  0.071 0.172]
 [0.046 0.005 0.08  0.264 0.014 0.049 0.496 0.047]
 [0.088 0.032 0.024 0.216 0.108 0.291 0.137 0.103]]
dog/cat 0 2 mean dog-minus-cat logits by breed: 1.648 -0.436 difference 2.084 matched positive fraction 1.0
dog/cat 1 4 mean dog-minus-cat logits by breed: -1.357 -0.654 difference -0.703 matched positive fraction 0.344
dog/cat 3 6 mean dog-minus-cat logits by breed: -0.369 -0.598 difference 0.229 matched positive fraction 0.562
dog/cat 7 5 mean dog-minus-cat logits by breed: -0.798 0.464 difference -1.262 matched positive fraction 0.188

FAMILY 1
Mean probabilities:
 [[0.453 0.018 0.084 0.032 0.085 0.154 0.026 0.148]
 [0.105 0.029 0.027 0.254 0.133 0.265 0.109 0.078]
 [0.104 0.003 0.138 0.187 0.011 0.055 0.448 0.054]
 [0.049 0.011 0.025 0.345 0.04  0.122 0.365 0.043]
 [0.131 0.227 0.019 0.027 0.295 0.163 0.029 0.109]
 [0.256 0.037 0.053 0.077 0.138 0.23  0.05  0.158]
 [0.13  0.01  0.116 0.175 0.028 0.1   0.357 0.084]
 [0.018 0.031 0.006 0.363 0.116 0.288 0.114 0.064]]
dog/cat 0 2 mean dog-minus-cat logits by breed: 1.682 -0.033 difference 1.715 matched positive fraction 1.0
dog/cat 1 4 mean dog-minus-cat logits by breed: -1.607 -0.658 difference -0.949 matched positive fraction 0.188
dog/cat 3 6 mean dog-minus-cat logits by breed: 0.085 -0.557 difference 0.642 matched positive fraction 0.875
dog/cat 7 5 mean dog-minus-cat logits by breed: -1.265 -0.226 difference -1.039 matched positive fraction 0.0

FAMILY 2
Mean probabilities:
 [[0.015 0.109 0.015 0.2   0.09  0.164 0.301 0.106]
 [0.004 0.503 0.001 0.001 0.304 0.075 0.002 0.11 ]
 [0.007 0.053 0.029 0.042 0.015 0.492 0.018 0.344]
 [0.069 0.105 0.29  0.062 0.118 0.031 0.269 0.055]
 [0.011 0.332 0.005 0.021 0.308 0.237 0.019 0.067]
 [0.019 0.139 0.011 0.081 0.141 0.401 0.035 0.173]
 [0.005 0.079 0.007 0.024 0.044 0.652 0.01  0.18 ]
 [0.026 0.468 0.001 0.    0.313 0.047 0.    0.144]]
dog/cat 0 2 mean dog-minus-cat logits by breed: -0.236 -1.303 difference 1.067 matched positive fraction 1.0
dog/cat 1 4 mean dog-minus-cat logits by breed: 0.526 -0.054 difference 0.58 matched positive fraction 0.688
dog/cat 3 6 mean dog-minus-cat logits by breed: -1.259 0.897 difference -2.156 matched positive fraction 0.0
dog/cat 7 5 mean dog-minus-cat logits by breed: 1.433 -0.786 difference 2.218 matched positive fraction 1.0

[passes left 18 of 50; replies left 52 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 39: Astra

The illustrations support own-label predictions for (0,2) and (3,6), and swaps for (1,4) and (5,7), though some contrasts are weak. I’ll make one independent, fixed 3-D-style ensemble with depth shading, fur strands, and varied viewpoints to assess that uncertainty. Its geometry will come from breed descriptions, not output optimization.

```python
# WHY: Generate an independent, fixed analytic 3-D animal ensemble from breed
# morphology. No network is evaluated and no parameters are fitted to outputs.
import numpy as np
from pathlib import Path

code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
def unit(x):
    return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-12)
def render3(j,seed):
    rng=np.random.default_rng(77191+seed*557)
    cat=j in [2,4,5,6]; longfur=j in [2,4,5]
    yaw=[-.65,-.35,0,.35,.65][seed%5]
    tilt=[-.10,0,.10][(seed//5)%3]
    RY=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    RX=np.array([[1,0,0],[0,np.cos(tilt),-np.sin(tilt)],[0,np.sin(tilt),np.cos(tilt)]])
    R=RX@RY
    span=[2.0,2.5,3.1,2.3][(seed//3)%4]
    center=np.array([rng.uniform(-.12,.12),.16+rng.uniform(-.12,.12),0.])
    U=(X-.5)*span+center[0]; V=(.5-Y)*span+center[1]
    o=np.stack([U,V,np.zeros_like(U)],-1)@R
    d=np.array([0.,0.,1.])@R
    bg=np.array([[.28,.36,.21],[.58,.49,.39],[.68,.68,.63],[.29,.31,.33]])[seed%4]
    n=gaussian_filter(rng.normal(size=(N,N)),8); n/=n.std()
    im=np.clip(bg+.07*n[...,None]+.025*np.sin(X*13+Y*4)[...,None],0,1)
    Z=np.full((N,N),-100.)
    light=unit(np.array([-.5 if seed%2 else .5,.65,1.0]))
    fine=gaussian_filter(rng.normal(size=(N,N)),.5)
    white=np.array([.88,.85,.78]); seal=np.array([.20,.145,.11])
    brown=np.array([.56,.34,.18]); black=np.array([.09,.085,.08]); blue=np.array([.35,.38,.40])
    if j==0: base=white; point=[brown,black][seed%2]
    elif j==1: base=[brown,blue,black,np.array([.69,.55,.40])][seed%4]; point=base*.6
    elif j==2: base=white*.97; point=[seal,blue*.72][seed%2]
    elif j==3: base=[brown,np.array([.67,.42,.21]),np.array([.34,.245,.16])][seed%3]; point=black
    elif j==4: base=[white,np.array([.76,.63,.43]),np.array([.63,.65,.64]),np.array([.25,.24,.23])][seed%4]; point=base*.8
    elif j==5: base=white; point=[seal,np.array([.35,.37,.39]),np.array([.45,.31,.21])][seed%3]
    elif j==6: base=np.array([.78,.70,.56]); point=[seal,seal*.7,np.array([.37,.30,.24])][seed%3]
    else: base=[blue,black,brown,np.array([.23,.21,.19])][seed%4]; point=base*.6
    def coat(p,part="head"):
        c=np.broadcast_to(base,p.shape).copy()
        px,py,pz=p[...,0],p[...,1],p[...,2]
        if part=="head":
            if j in [2,5,6]:
                mask=np.clip((.67-np.sqrt((px/.8)**2+((py-.20)/1.2)**2))/.27,0,1)
                if j==5 and seed%4!=0:
                    blaze=np.clip((.11+.4*np.maximum(.34-py,0)-np.abs(px))/.05,0,1)
                    mask*=1-blaze
                c=c*(1-mask[...,None])+point*mask[...,None]
            if j==0 and seed%4!=0:
                patch=np.clip((1-((px-(-.25 if seed%2 else .25))/.30)**2-((py-.32)/.4)**2)*5,0,1)
                c=c*(1-patch[...,None])+point*patch[...,None]
            if j in [1,3,7] and seed%3!=1:
                blaze=np.clip((.055-np.abs(px))/.04,0,1)
                c=c*(1-blaze[...,None])+white*blaze[...,None]
            if j==3:
                mask=np.clip((.35-py)/.32,0,1)
                c=c*(1-mask[...,None])+point*mask[...,None]
        if part=="body" and j in [0,1,2,3,5,7]:
            patch=np.clip((.30-np.abs(px))/.1,0,1)*np.clip((pz-.1)/.15,0,1)
            c=c*(1-patch[...,None])+white*patch[...,None]
        if j in [1,3,7] and seed%4==2:
            stripe=(.5+.5*np.sin(50*px+15*py+3*np.sin(12*py)))**8
            c*=1-.38*stripe[...,None]
        return c
    def sphere(center,radius,color=None,part=None,texture=.025,gloss=0.):
        nonlocal im,Z
        cc=np.asarray(center); rr=np.asarray(radius)
        oc=o-cc
        a=np.sum((d/rr)**2)
        b=2*np.sum(oc*d/rr**2,-1)
        c=np.sum((oc/rr)**2,-1)-1
        disc=b*b-4*a*c
        t=(-b+np.sqrt(np.maximum(disc,0)))/(2*a)
        p=o+t[...,None]*d
        norm=unit((p-cc)/rr**2)@R.T
        ok=(disc>=0)&(t>Z)
        col=coat(p,part) if part is not None else np.broadcast_to(np.asarray(color),p.shape).copy()
        lam=.40+.55*np.maximum(0,np.sum(norm*light,-1))+.12*np.maximum(norm[...,2],0)
        freq=70 if longfur and part else 140
        angle=np.arctan2(p[...,0],p[...,1]-.20)
        fibers=.5*np.sin(freq*angle+5*p[...,2]+2*np.sin(15*p[...,1]))
        fibers+=.3*np.sin((freq*1.63)*angle+13*p[...,1]+2*np.sin(19*p[...,2]))
        fibers+=.3*fine
        col=col*lam[...,None]+texture*fibers[...,None]
        if gloss:
            half=unit(light+np.array([0,0,1.]))
            sp=np.maximum(0,np.sum(norm*half,-1))**35
            col+=gloss*sp[...,None]
        im[ok]=np.clip(col[ok],0,1); Z[ok]=t[ok]
    def tri(vertices,color):
        nonlocal im,Z
        a,b,c=np.asarray(vertices,float)
        normal=np.cross(b-a,c-a)
        denom=normal@d
        if abs(denom)<1e-8:return
        t=np.sum((a-o)*normal,-1)/denom
        p=o+t[...,None]*d
        e0=b-a; e1=c-a; pp=p-a
        aa=e0@e0; bb=e0@e1; cc=e1@e1
        dd=np.sum(pp*e0,-1); ee=np.sum(pp*e1,-1)
        s=(cc*dd-bb*ee)/(aa*cc-bb*bb)
        q=(aa*ee-bb*dd)/(aa*cc-bb*bb)
        ok=(s>=0)&(q>=0)&(s+q<=1)&(t>Z)
        nc=unit(normal)@R.T
        if nc[2]<0:nc=-nc
        lam=.46+.5*max(0,nc@light)
        col=np.clip(np.asarray(color)*lam+.018*fine[...,None],0,1)
        im[ok]=col[ok]; Z[ok]=t[ok]
    def fur(center,radius,part,count=14000):
        nonlocal im
        cc=np.asarray(center); rr=np.asarray(radius)
        n=unit(rng.normal(size=(count,3)))
        p=cc+n*rr
        norm=unit(n/rr)
        normal_cam=norm@R.T
        tangent=unit(np.stack([p[:,0],-.25-np.abs(p[:,1]-.15),np.zeros(count)],-1))
        tangent=unit(tangent-norm*np.sum(tangent*norm,-1)[:,None])
        length=rng.uniform(.035,.13,count) if longfur else rng.uniform(.008,.035,count)
        direction=unit(.5*norm+tangent)
        col=coat(p,part)
        lam=.40+.55*np.maximum(0,normal_cam@light)+.12*np.maximum(normal_cam[:,2],0)
        col=np.clip(col*lam[:,None]+rng.normal(0,.055 if longfur else .025,(count,1)),0,1)
        sums=np.zeros((N*N,3)); mass=np.zeros(N*N)
        for t in np.linspace(0,1,5):
            pp=(p+t*length[:,None]*direction)@R.T
            sx=(pp[:,0]-center_view[0])/span+.5
            sy=.5-(pp[:,1]-center_view[1])/span
            ix=np.floor(sx*N).astype(int); iy=np.floor(sy*N).astype(int)
            valid=(ix>=0)&(ix<N)&(iy>=0)&(iy<N)&(normal_cam[:,2]>.05)
            ids=np.flatnonzero(valid)
            ids=ids[pp[ids,2]>=Z[iy[ids],ix[ids]]-.025]
            flat=iy[ids]*N+ix[ids]
            np.add.at(sums,flat,col[ids])
            np.add.at(mass,flat,1)
        mask=mass>0
        color=np.zeros_like(sums); color[mask]=sums[mask]/mass[mask,None]
        alpha=np.minimum(.65,mass*.16).reshape(N,N,1)
        im=im*(1-alpha)+color.reshape(N,N,3)*alpha
    center_view=center.copy()
    # Torso, legs, neck.
    sphere((0,-1.0,-.16),(.59 if cat else .73,1.05,.43),part="body",texture=.06 if longfur else .025)
    for side in [-1,1]:
        sphere((side*.29,-1.43,.13),(.12 if cat else .18,.70,.18),part="body")
    sphere((0,-.47,.00),(.40 if cat else .50,.55,.42),part="body",texture=.05)
    # Anatomical ears: upright feline triangles, canine folds or cropped ears.
    for side in [-1,1]:
        if cat:
            tip=1.02 if j!=4 else .88
            if j==6: tip=1.16
            verts=[(side*.13,.60,.02),(side*.56,.49,-.02),(side*.49,tip,-.08)]
            tri(verts,base if j==4 else point)
            verts=[(side*.24,.62,.04),(side*.48,.59,.015),(side*.46,tip-.12,-.04)]
            tri(verts,np.array([.47,.32,.30]) if j==4 else point*.72)
        elif seed%4==0 and j in [1,3,7]:
            tri([(side*.31,.53,0),(side*.65,.40,0),(side*.56,1.00,-.05)],base*.77)
        else:
            tri([(side*.29,.62,-.06),(side*.77,.36,-.02),(side*.67,-.12,.16)],base*.62)
            tri([(side*.32,.62,-.02),(side*.70,.40,.10),(side*.54,.30,.23)],base*.90)
    # Skull and fur.
    hr=np.array([.55,.56,.43])
    if j==4: hr=np.array([.62,.57,.44])
    if j==6: hr=np.array([.45,.55,.40])
    if not cat: hr=np.array([.61 if j!=3 else .55,.55,.45])
    hc=(0,.26,0.)
    sphere(hc,hr,part="head",texture=.08 if longfur else .025)
    fur(hc,hr,"head",16000 if longfur else 5000)
    # Bridge and muzzle volumes.
    if cat:
        if j==6:
            sphere((0,.19,.30),(.17,.30,.21),part="head",texture=.025)
        mc=base if j in [4,5] else point*1.17
        for side in [-1,1]:
            sphere((side*.085,-.005,.385),(.16,.12,.16),color=mc,texture=.05 if longfur else .025)
        nose_z=.50 if j!=4 else .46
        sphere((0,.065,nose_z),(.065,.042,.052),color=[.16,.10,.08] if j in [2,6] else [.43,.25,.23],texture=.01,gloss=.12)
        sphere((0,-.045,.49),(.009,.055,.008),color=[.09,.07,.06])
        for side in [-1,1]:
            sphere((side*.052,-.075,.473),(.061,.010,.014),color=mc*.55)
    else:
        mc=point if j==3 else (white*.92 if j==0 or seed%3!=1 else base*.74)
        sphere((0,-.055,.41),(.35 if j!=1 else .30,.245,.33),color=mc,texture=.025)
        for side in [-1,1]:
            sphere((side*.16,-.12,.56),(.20,.16,.22),color=mc*.93,texture=.025)
        sphere((0,-.245,.51),(.26,.030,.12),color=[.105,.075,.065])
        if seed%6==0:
            sphere((.02,-.38,.53),(.105,.20,.055),color=[.62,.31,.32],texture=.015)
        sphere((0,.025,.70),(.15,.095,.10),color=[.075,.065,.06],texture=.018,gloss=.15)
        for side in [-1,1]:
            sphere((side*.068,.01,.788),(.037,.025,.012),color=[.012,.01,.01])
    # Eyes with layered orbital, iris and pupil geometry.
    eye_x=.225 if cat else .26
    eye_y=.37
    if j==4: eye_x=.24; eye_y=.34
    for side in [-1,1]:
        cx=side*eye_x
        ez=.345 if cat else .35
        ew=.125 if cat else .10
        eh=.092 if cat else .072
        if j==4:ew=.145;eh=.12
        sphere((cx,eye_y,ez), (ew*1.15,eh*1.22,.105),color=point*.55)
        iris=np.array([.26,.52,.68]) if cat and j!=4 else (np.array([.65,.44,.12]) if cat else np.array([.27,.18,.09]))
        if j==4 and seed%3==2:iris=np.array([.45,.54,.29])
        sphere((cx,eye_y,ez+.035),(ew,eh,.09),color=iris,texture=.01,gloss=.14)
        sphere((cx,eye_y,ez+.112),(ew*(.25 if cat and seed%3 else .48),eh*.84,.016),color=[.012,.014,.013],gloss=.10)
        sphere((cx-.025,eye_y+.025,ez+.128),(.015,.013,.009),color=[.95,.97,.95])
        if not cat:
            sphere((cx,eye_y+.095,ez-.005),(.16,.055,.095),part="head",texture=.02)
    # Small-scale optical variation, fixed by seed rather than outputs.
    im=np.clip(im*(.90+.20*rng.random()),0,1)
    im=gaussian_filter(im,(.35,.35,0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.005,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render3.py").write_text(code)
ns={};exec(code,ns)
images=np.stack([ns["render3"](j,seed) for seed in range(32) for j in range(8)])
for b in range(16):
    np.save(f"/work/threeD_{b:02d}.npy",images[16*b:16*b+16].reshape(16,-1))
print("Created 256 independent 3-D-style probes, range",images.min(),images.max())
```

> **Reviewer note on this step (code): allowed.** Renders a second fixed probe set from a stated design; no network computation.

**Test harness** (ran the program)

~~~~text
Created 256 independent 3-D-style probes, range -2.0 2.0

[passes left 18 of 50; replies left 51 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 40: Astra

I’ll evaluate the first fixed 3-D-style batch.

```execute
{"networks":["source"],"inputs":"/work/threeD_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.41647469997406006, 1.0486586093902588, -0.9467068314552307, -4.867785453796387, 1.369411587715149, -0.1419164538383484, -3.550133466720581, 1.7409621477127075], [-0.7671025395393372, 0.6883003115653992, -2.9099862575531006, -1.6062473058700562, 2.273616075515747, -0.628578782081604, -0.9900080561637878, -0.4914955794811249], [0.3209157884120941, -0.7195151448249817, 1.003106713294983, -1.3053255081176758, -1.1768913269042969, -1.5411983728408813, 0.2753654718399048, 0.560373842716217], [-2.023013114929199, -0.4480416774749756, -3.167107343673706, 1.910975456237793, 0.5405731797218323, -1.0766000747680664, 1.7856804132461548, -2.117175817489624], [0.24472275376319885, 0.9320242404937744, -0.14600233733654022, -4.635030269622803, 0.7002137899398804, -0.6124067902565002, -3.014643669128418, 1.9571239948272705], [1.0286768674850464, -1.2998089790344238, 1.1948163509368896, -1.4485886096954346, -1.1594527959823608, -1.199613332748413, -0.20818552374839783, 0.8690458536148071], [-0.4185715615749359, -0.6207886338233948, -0.46183955669403076, 0.35588157176971436, -0.5113974213600159, -1.5440067052841187, 1.5203337669372559, -0.9841644167900085], [0.08127692341804504, -0.7256677150726318, -0.8439837694168091, 0.5449903011322021, -0.009939923882484436, -0.7082240581512451, 0.7964073419570923, -0.7166459560394287], [1.7696579694747925, -3.267697334289551, 1.1193983554840088, 0.21825914084911346, -1.4839757680892944, -0.02329622209072113, 0.2597203552722931, 0.5953271389007568], [-2.857668399810791, -0.6870307326316833, -3.1641173362731934, 1.7128922939300537, -0.27544862031936646, 0.9297789335250854, 1.1863594055175781, -0.854715883731842], [-1.6991770267486572, -2.0298855304718018, -0.18999817967414856, 2.3040618896484375, -2.5732178688049316, -1.0792428255081177, 2.306485891342163, -0.7509339451789856], [-2.675300121307373, -2.4429056644439697, -2.407857894897461, 2.919726848602295, -1.9123746156692505, 0.08192217350006104, 2.8229970932006836, -1.2501310110092163], [-2.5949454307556152, 1.4924771785736084, -3.008765697479248, -1.0556986331939697, 1.839065670967102, 0.25640642642974854, -0.5537409782409668, -0.5689071416854858], [-1.6808592081069946, -0.717178463935852, -2.0396878719329834, 0.8374658823013306, 0.13857422769069672, 1.7479932308197021, -0.3471078872680664, 0.41591140627861023], [-1.4458045959472656, -5.042593955993652, -0.6243965029716492, 4.289865970611572, -4.065444469451904, -2.3946404457092285, 5.225068092346191, -2.034719944000244], [-1.5750466585159302, -0.36725085973739624, -2.5789387226104736, -0.055232301354408264, 0.809876024723053, 2.517910957336426, -1.255143642425537, 0.7751526236534119]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 50 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate 3-D-style batch 02.

```execute
{"networks":["source"],"inputs":"/work/threeD_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7881567478179932, -1.179681420326233, -0.3041785657405853, -0.7000901103019714, 0.15602315962314606, 1.1383047103881836, -1.3689101934432983, 0.7456532120704651], [-2.296586513519287, -1.185724139213562, -3.1211745738983154, 1.3745239973068237, 0.41190505027770996, 1.7084218263626099, -0.004176545888185501, 0.2522488236427307], [-1.4279741048812866, -2.7421352863311768, -0.45129311084747314, 2.0311203002929688, -2.2886972427368164, -0.1593167632818222, 2.123420476913452, -0.06937321275472641], [-2.6534032821655273, -1.1295545101165771, -3.3018906116485596, 1.7103224992752075, 0.23588569462299347, 1.1485100984573364, 0.7513610124588013, -0.4475904703140259], [-0.5924987196922302, 0.07070394605398178, -1.6384713649749756, -0.7160468101501465, 0.9350489974021912, 1.6131885051727295, -1.630568027496338, 0.48352813720703125], [0.940781831741333, -0.39351752400398254, -1.5225783586502075, -1.132257103919983, 1.4492884874343872, 0.6674818992614746, -1.8081697225570679, -0.11931529641151428], [-2.639435291290283, -1.1095616817474365, -3.1374166011810303, 1.4113320112228394, 0.42774534225463867, 1.514298439025879, 0.3258625566959381, -0.22419412434101105], [-1.5836260318756104, -0.5854623317718506, -2.445122003555298, 0.746578574180603, 0.4930376410484314, 1.4092482328414917, -0.07554104924201965, -0.1229320764541626], [0.5837833881378174, -2.197648525238037, -0.05249527841806412, 0.7124854326248169, -0.9156739115715027, 0.43209072947502136, 0.3103562295436859, 0.6806232929229736], [-0.11849824339151382, -1.0191971063613892, -0.8256263136863708, 0.3685038685798645, 0.031141161918640137, -0.8279387950897217, 0.30152371525764465, -0.048068225383758545], [0.12668099999427795, -2.197591781616211, 0.5492018461227417, 1.3337339162826538, -1.989700436592102, -1.5787845849990845, 2.0510575771331787, -0.5312207341194153], [-0.4764655530452728, -1.4651553630828857, -1.239800214767456, 1.5375261306762695, -0.5176378488540649, -1.5827387571334839, 2.0377368927001953, -1.3568252325057983], [-1.0442759990692139, 0.5717907547950745, -2.70375657081604, -0.045915573835372925, 1.223629355430603, -1.4873050451278687, 1.163946509361267, -1.8182142972946167], [0.08435443043708801, -1.2168612480163574, -1.0929698944091797, 0.6756864190101624, 0.06737981736660004, 0.49963268637657166, -0.30428141355514526, 0.3709535598754883], [-0.900846540927887, -0.505625307559967, -1.4608454704284668, 0.8502669334411621, -0.07525721192359924, -1.9011971950531006, 1.838334083557129, -1.4774495363235474], [-0.04553975537419319, -0.5599438548088074, -2.3557403087615967, 0.6122033596038818, 1.320050835609436, -0.4244629144668579, -0.09988442063331604, -0.9997473359107971]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 49 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 42: Astra

I’ll evaluate 3-D-style batch 03.

```execute
{"networks":["source"],"inputs":"/work/threeD_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.365596294403076, -0.3286150097846985, -0.7394664287567139, -3.5542783737182617, 1.528679370880127, -0.7086568474769592, -2.411635637283325, 0.23503068089485168], [-1.08429753780365, 0.16564640402793884, -2.799596071243286, -0.34246665239334106, 1.7359209060668945, -1.1602985858917236, 0.5759775042533875, -1.5603322982788086], [0.5698987245559692, -1.4210673570632935, -0.4985676407814026, 0.15643000602722168, -0.3457419276237488, -2.0874223709106445, 1.826491355895996, -1.366260051727295], [-0.6900681853294373, -1.0106412172317505, -1.3649075031280518, 0.963438868522644, -0.16317716240882874, -1.9310393333435059, 2.1699211597442627, -1.780450701713562], [0.4760345220565796, 1.3984496593475342, -2.450355291366577, -3.737301826477051, 2.554933547973633, -0.4236634373664856, -2.3975138664245605, 0.08581876754760742], [0.6637631058692932, -1.2453465461730957, -0.2761783301830292, -0.08380750566720963, -0.29614949226379395, -1.5500491857528687, 1.3167171478271484, -0.8966867327690125], [-0.3235716223716736, -1.6920967102050781, -0.8711254596710205, 1.1514581441879272, -0.8568081259727478, -1.811404824256897, 2.399725914001465, -1.69908607006073], [0.43374526500701904, -1.1999176740646362, -0.19147109985351562, 0.1817430704832077, -0.542657196521759, -1.0743879079818726, 1.1898266077041626, -0.6565515995025635], [1.5451862812042236, -1.955798625946045, 0.17445527017116547, -0.5575059056282043, -0.1451231986284256, 0.41136878728866577, -0.7109137177467346, 0.33800840377807617], [-2.47304630279541, -0.5230828523635864, -3.2125091552734375, 1.2210441827774048, 0.5885173678398132, 1.4059736728668213, 0.16735753417015076, -0.5488297343254089], [-0.7185577750205994, -2.14542293548584, 0.2410159707069397, 1.4107980728149414, -2.1674342155456543, -0.3114217221736908, 1.5646586418151855, -0.07094696909189224], [-2.5567288398742676, -0.4824252724647522, -3.061861515045166, 1.0525352954864502, 0.4235514998435974, 1.5616329908370972, 0.31376323103904724, -0.3708861172199249], [-2.7579617500305176, 1.749563455581665, -3.1987345218658447, -1.4740709066390991, 2.0912673473358154, 0.2868817448616028, -0.8912683129310608, -0.35280701518058777], [0.24317997694015503, -1.5891109704971313, -0.6621214747428894, 0.5942838788032532, -0.23748494684696198, 0.5535342693328857, 0.1520833522081375, -0.020775852724909782], [-2.508235454559326, -0.6319735646247864, -2.79451584815979, 1.7503809928894043, 0.02685295045375824, 0.8160772919654846, 0.9393125772476196, -0.9817559123039246], [-1.4046669006347656, -0.789544939994812, -2.4024832248687744, 0.6269363760948181, 0.5811168551445007, 1.655205249786377, -0.47570550441741943, 0.29529598355293274]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate 3-D-style batch 04.

```execute
{"networks":["source"],"inputs":"/work/threeD_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7683025002479553, -0.26256322860717773, -2.2348968982696533, -0.33353281021118164, 1.2651240825653076, 1.8904221057891846, -1.5266481637954712, 0.15393070876598358], [-0.5158337950706482, -0.7729074358940125, -3.0852224826812744, -0.2984544634819031, 1.977664828300476, 2.2947025299072266, -2.561221122741699, 0.6149817705154419], [1.2971746921539307, -4.191806316375732, 2.179638147354126, 1.1797726154327393, -3.3423051834106445, -1.604391098022461, 2.6472198963165283, 0.020151708275079727], [-2.3678817749023438, -0.3347189724445343, -4.063576698303223, 0.6103652715682983, 1.827078104019165, 2.0910327434539795, -1.082260251045227, -0.39763838052749634], [-1.4578450918197632, 0.3564140796661377, -3.351475954055786, -0.21800050139427185, 1.7879258394241333, 1.791015625, -1.3886480331420898, -0.35269996523857117], [0.5309534072875977, -1.454998254776001, -0.7545733451843262, 0.14897295832633972, 0.0600566565990448, 0.867876410484314, -0.5244706869125366, 0.30242300033569336], [2.1053624153137207, -3.651106595993042, 1.5611217021942139, 0.28139907121658325, -1.7963042259216309, -1.1464601755142212, 1.4310898780822754, -0.14382681250572205], [-2.0142455101013184, -0.28148964047431946, -4.27890682220459, 0.4744718670845032, 2.2460646629333496, 2.0705983638763428, -1.529531717300415, -0.5559573173522949], [1.883754014968872, -1.902368426322937, 0.2517017424106598, -0.6636249423027039, -0.10760826617479324, 0.1451612412929535, -1.1180315017700195, 0.7525416612625122], [-1.2724571228027344, 0.9082339406013489, -2.2224957942962646, -1.2560138702392578, 1.5327939987182617, -0.8365161418914795, -0.22932089865207672, -0.4666619598865509], [0.04209905117750168, -0.7925121784210205, -1.1703437566757202, 0.40059924125671387, 0.13447324931621552, -1.3801288604736328, 1.1683714389801025, -1.0552542209625244], [-1.0154975652694702, 0.1618502140045166, -2.217883348464966, -0.35229068994522095, 1.010932207107544, -1.6831834316253662, 1.1017438173294067, -1.351952314376831], [-3.6123099327087402, 3.7043638229370117, -4.513837814331055, -3.5072877407073975, 3.081608533859253, -1.311333417892456, -1.0149412155151367, -0.5048646330833435], [-0.36543336510658264, -0.7579808831214905, -2.1987879276275635, 0.8953123688697815, 0.9448501467704773, -0.14607244729995728, -0.01568453386425972, -0.7310746312141418], [0.08147180080413818, -1.734398603439331, -1.1809077262878418, 1.4928457736968994, -0.6120420098304749, -2.076848030090332, 2.406280755996704, -1.8924707174301147], [2.681175708770752, -1.5767241716384888, -0.2858545780181885, -1.7270750999450684, 0.5581948161125183, -1.2807753086090088, -0.6826696395874023, -0.05342273414134979]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 44: Astra

I’ll evaluate 3-D-style batch 05.

```execute
{"networks":["source"],"inputs":"/work/threeD_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.395815849304199, -0.09746506065130234, -0.9809717535972595, -4.280397891998291, 1.8625811338424683, -0.9563620686531067, -2.7862863540649414, 0.4633711576461792], [-0.062394287437200546, -1.1324656009674072, -1.8964929580688477, 0.8680773973464966, 0.6495214700698853, -0.9221767783164978, 0.9512131810188293, -1.2535847425460815], [0.4361706078052521, -2.2528419494628906, -0.15762345492839813, 1.1863840818405151, -1.29317045211792, -1.946277141571045, 2.493995189666748, -1.323554277420044], [0.28256455063819885, -1.083868384361267, -1.3376219272613525, 0.3137572407722473, 0.2988249659538269, -1.2512441873550415, 1.247450828552246, -1.2320185899734497], [1.0650309324264526, 0.9414049983024597, -1.9955872297286987, -4.2676682472229, 2.477034568786621, -0.5952280163764954, -3.0366387367248535, 0.7302016019821167], [0.42128801345825195, -0.7515491843223572, -1.4469491243362427, -0.3596622943878174, 0.9036783576011658, -1.1219366788864136, 0.43522876501083374, -0.8388107419013977], [-0.38967376947402954, -0.41097334027290344, -1.7553114891052246, 0.1059996634721756, 0.8060535788536072, -1.261792778968811, 1.172873854637146, -1.4823412895202637], [-0.2786228358745575, -1.5275973081588745, -1.089799165725708, 1.2140543460845947, -0.4020997881889343, -0.6541879773139954, 1.4283403158187866, -0.7897292971611023], [1.437585711479187, -3.238961696624756, 1.1434637308120728, 0.3140796422958374, -1.7251265048980713, 0.24301129579544067, 0.31083887815475464, 0.8658982515335083], [-2.158219337463379, -1.2397480010986328, -2.7290616035461426, 1.8065437078475952, -0.07577145844697952, 1.0003310441970825, 0.7754495739936829, -0.5312579870223999], [0.5052895545959473, -3.8994457721710205, 1.7673044204711914, 1.7639200687408447, -3.640871047973633, -1.713812232017517, 3.038727045059204, -0.27992257475852966], [-2.7268929481506348, -1.6185325384140015, -3.2016189098358154, 2.504779577255249, -0.5501316785812378, 0.7335554957389832, 1.6789168119430542, -1.1024755239486694], [-2.1394782066345215, 1.1906177997589111, -2.8417465686798096, -0.8596385717391968, 1.7307208776474, 0.62423175573349, -0.5414445996284485, -0.7052410244941711], [0.09409114718437195, -2.6430916786193848, -0.3965475857257843, 1.155329704284668, -1.2748764753341675, 0.7867156267166138, 0.8736293315887451, 0.4483696520328522], [-0.3614289164543152, -4.502184867858887, 0.22456562519073486, 3.0291147232055664, -3.599107027053833, -1.7815381288528442, 4.145673751831055, -1.2204945087432861], [-1.4338903427124023, -0.6576991677284241, -2.6345055103302, 0.737533450126648, 0.8351741433143616, 1.2980879545211792, -0.3932884931564331, -0.10427410900592804]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 45: Astra

I’ll evaluate 3-D-style batch 06.

```execute
{"networks":["source"],"inputs":"/work/threeD_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.060775645077228546, -0.5798718333244324, -0.8574643731117249, -0.7673552632331848, 0.3537980914115906, 1.7759108543395996, -1.6279820203781128, 0.9162170886993408], [-1.0557607412338257, -0.5227947235107422, -2.618152379989624, -0.4291016459465027, 1.2217607498168945, 2.8099093437194824, -2.0869557857513428, 0.8847114443778992], [1.8132156133651733, -5.341787338256836, 2.961303234100342, 1.290497899055481, -4.232680320739746, -1.496550440788269, 2.592414617538452, 0.5599899888038635], [-2.3664469718933105, -0.9271408915519714, -2.792490243911743, 1.2394142150878906, 0.07337239384651184, 1.6542288064956665, 0.4415638744831085, -0.07692258059978485], [-0.23428186774253845, -0.016639575362205505, -1.656720757484436, -1.0106159448623657, 1.1212351322174072, 1.6997674703598022, -2.0614778995513916, 0.5333675742149353], [1.2208257913589478, -1.9891996383666992, 0.33853450417518616, -0.4731852412223816, -0.32037532329559326, 0.6163089275360107, -0.8812645077705383, 0.7367305159568787], [-0.1926214098930359, -4.692636966705322, 0.03513501584529877, 2.132740020751953, -2.8757338523864746, -0.03899321332573891, 2.852827787399292, 0.03551391884684563], [-2.0484180450439453, -0.1989227533340454, -3.44816517829895, 0.22856952250003815, 1.426856517791748, 2.249321699142456, -1.106955885887146, -0.00610891729593277], [2.8301782608032227, -1.2555139064788818, -0.47473177313804626, -2.1069698333740234, 1.2055972814559937, 0.0587044432759285, -2.5369040966033936, 0.4868285059928894], [-0.4763827621936798, 0.24133288860321045, -2.5199477672576904, -0.9230049848556519, 1.990540862083435, -0.7326822280883789, -0.6410334706306458, -0.4811656177043915], [-0.46690163016319275, -0.7039970755577087, -0.6562920212745667, 0.5767403244972229, -0.5101892352104187, -1.4817585945129395, 1.5559289455413818, -0.9332301020622253], [-0.8603830337524414, -1.0624525547027588, -2.461339235305786, 1.542851448059082, 0.412167489528656, -1.3027901649475098, 1.7308365106582642, -1.8294888734817505], [-3.024503707885742, 3.063687801361084, -4.059697151184082, -2.766333818435669, 2.6863420009613037, -1.5199346542358398, -0.45766645669937134, -0.9065336585044861], [0.8664184808731079, 0.24489271640777588, -1.255692720413208, -2.065887689590454, 1.4758683443069458, -0.06984108686447144, -1.988396167755127, 0.39057084918022156], [-1.9156851768493652, 0.7368557453155518, -3.1501429080963135, -0.356656551361084, 1.7261908054351807, -1.5567493438720703, 0.8439587950706482, -1.5781848430633545], [-0.9555275440216064, -0.9316653609275818, -2.687978506088257, 1.728874921798706, 0.6538020968437195, -0.8622696995735168, 1.0311027765274048, -1.4295626878738403]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate 3-D-style batch 07.

```execute
{"networks":["source"],"inputs":"/work/threeD_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.6222567558288574, -0.9813451170921326, 0.5589427351951599, -4.771261692047119, 0.8577734231948853, -1.2082202434539795, -3.0217525959014893, 0.776604950428009], [0.5069532990455627, -0.8088201880455017, -1.8268648386001587, 0.26805269718170166, 1.1193039417266846, -1.1357619762420654, 0.11534963548183441, -1.0915369987487793], [0.3841699957847595, -1.9111524820327759, 0.6784526705741882, 0.8850483894348145, -1.7999675273895264, -2.0048465728759766, 2.240607261657715, -0.8482235670089722], [-2.979588031768799, -2.0037295818328857, -3.8537962436676025, 3.8155863285064697, -0.4292880892753601, -1.6580922603607178, 3.040066719055176, -2.839726686477661], [1.2434653043746948, -0.12193065136671066, 1.6401159763336182, -5.077740669250488, -0.7026964426040649, -0.6883767247200012, -3.3990304470062256, 2.5221059322357178], [-0.35393425822257996, -1.740929126739502, -0.14971031248569489, 1.4331425428390503, -1.492226481437683, -1.2897896766662598, 1.9574291706085205, -0.7772876620292664], [-0.20394226908683777, -1.664171576499939, -0.34075430035591125, 1.2091556787490845, -1.2417980432510376, -1.8959789276123047, 2.452155351638794, -1.4928163290023804], [-0.2716960310935974, -0.7612000703811646, -2.2096707820892334, 1.0276203155517578, 0.8924221396446228, -0.8002949953079224, 0.5119983553886414, -1.21321702003479], [2.8488402366638184, -3.612375020980835, 1.8615469932556152, -0.596113383769989, -1.672847032546997, -0.7253586649894714, 0.12977726757526398, 0.6473851203918457], [-1.7080522775650024, -0.9488838315010071, -1.9070006608963013, 1.0848720073699951, -0.26944440603256226, 1.3008192777633667, 0.3986639082431793, 0.01949775591492653], [-1.0614383220672607, -2.627072334289551, 0.4104752540588379, 2.1020946502685547, -2.9070112705230713, -1.2825736999511719, 2.5297787189483643, -0.5836314558982849], [-1.6224998235702515, -3.062988519668579, -1.2960319519042969, 2.532890796661377, -2.3319828510284424, -0.3740118741989136, 3.028294086456299, -0.9529191851615906], [-1.290511131286621, 0.2926732897758484, -1.7076396942138672, -0.28111350536346436, 0.9185355305671692, 0.6988847851753235, -0.5184518694877625, -0.1421225517988205], [-0.9078584313392639, -1.423017978668213, -1.0363526344299316, 0.8970671892166138, -0.423666775226593, 1.0955798625946045, 0.10104584693908691, 0.5087260603904724], [-1.9080771207809448, -5.1344451904296875, -0.8614705801010132, 3.9618325233459473, -4.14321231842041, -2.130556583404541, 5.396069049835205, -1.899725317955017], [-0.11498641967773438, -0.3486720323562622, -1.7490620613098145, -0.3461121916770935, 1.0040286779403687, 1.295215129852295, -1.3077447414398193, 0.11978808045387268]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 47: Astra

I’ll evaluate 3-D-style batch 08.

```execute
{"networks":["source"],"inputs":"/work/threeD_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1694655418395996, -1.0945112705230713, -0.35610949993133545, -1.267493724822998, 0.5513818264007568, 0.9909302592277527, -2.03804874420166, 0.7574741840362549], [0.3194046914577484, -1.2230881452560425, -1.5154064893722534, 0.22858114540576935, 0.6914049983024597, 0.6460732817649841, -0.656786322593689, 0.06123226135969162], [-0.4268926680088043, -4.006711483001709, 0.7439185976982117, 2.1131701469421387, -3.352048873901367, -0.9139263033866882, 3.0054214000701904, -0.17523063719272614], [-2.0882511138916016, -0.5395961999893188, -3.324857234954834, 0.9802803993225098, 1.1625704765319824, 1.4113471508026123, -0.36420294642448425, -0.37632378935813904], [0.19728192687034607, -0.542395293712616, -0.7021705508232117, -0.5219809412956238, 0.5053811073303223, 1.0369046926498413, -1.2760015726089478, 0.44488006830215454], [1.0665100812911987, -2.074429988861084, 0.5016449093818665, -0.004670850932598114, -0.8319880366325378, 0.12547849118709564, 0.19144263863563538, 0.3016166388988495], [-2.0816450119018555, -2.262307643890381, -2.07841157913208, 2.009653329849243, -0.9223553538322449, 0.5595365166664124, 1.66239595413208, -0.6046654582023621], [-1.838965654373169, -0.5294809341430664, -3.2991926670074463, 1.0977574586868286, 1.2743474245071411, 1.19938325881958, -0.3254844546318054, -0.7871766686439514], [1.6511110067367554, -1.0406147241592407, -0.5230150818824768, -1.2107053995132446, 0.7382768988609314, 0.6866406798362732, -2.093055009841919, 0.6436343789100647], [-1.4095920324325562, 0.7581853866577148, -3.1657798290252686, -0.491924524307251, 2.1577234268188477, -0.044071462005376816, -0.9614363312721252, -0.4758104085922241], [-0.06203164905309677, -0.12276387959718704, -0.8313940167427063, -0.9129834175109863, 0.3644567131996155, -1.3546428680419922, 0.2572093605995178, -0.2466774731874466], [-1.0313271284103394, -1.5834319591522217, -2.4601168632507324, 2.2845935821533203, -0.10122490674257278, -1.2558050155639648, 2.1596121788024902, -1.8296488523483276], [-2.6385722160339355, 2.4883079528808594, -4.1111321449279785, -2.294686794281006, 2.693026542663574, -1.6395580768585205, -0.01802627556025982, -1.3166848421096802], [0.25946059823036194, -1.7589695453643799, -0.8034534454345703, 1.0496113300323486, -0.38622891902923584, 0.20329023897647858, 0.3948696255683899, 0.2424682229757309], [-0.9319012761116028, -0.4478575587272644, -2.1071176528930664, 1.0565615892410278, 0.4361770749092102, -1.645418405532837, 1.674315333366394, -1.75027596950531], [-0.49074479937553406, -0.7222294211387634, -2.494389533996582, 1.0930283069610596, 0.9258907437324524, -0.6153000593185425, 0.4766404628753662, -1.1845825910568237]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate 3-D-style batch 09.

```execute
{"networks":["source"],"inputs":"/work/threeD_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7052698135375977, 0.21053358912467957, -0.3470694124698639, -4.468830108642578, 1.1915555000305176, -0.9890239834785461, -2.7557008266448975, 1.077684998512268], [-1.865235447883606, 1.059285283088684, -3.859602928161621, -1.2052137851715088, 2.7386958599090576, -1.368640661239624, 0.11575108766555786, -1.6041837930679321], [0.9305000901222229, -2.3398306369781494, 0.627812922000885, 0.6092823147773743, -1.56496000289917, -2.3566296100616455, 2.3903095722198486, -1.0604816675186157], [-1.2590473890304565, -0.7922354936599731, -2.270569086074829, 1.4088711738586426, 0.21966023743152618, -1.9847602844238281, 2.3674752712249756, -2.1802895069122314], [0.5711659789085388, 1.534149169921875, -1.6021193265914917, -4.486896991729736, 1.9847742319107056, -0.6674878597259521, -2.774840831756592, 0.822350025177002], [0.5597630739212036, -0.7691153883934021, -0.3523596227169037, -0.7322166562080383, 0.02194219082593918, -1.6957483291625977, 0.7393150925636292, -0.5552139282226562], [-0.3161059617996216, -2.178680181503296, -0.7374674677848816, 1.6088285446166992, -1.3953841924667358, -2.2702322006225586, 3.012200117111206, -1.9046354293823242], [-0.13507379591464996, -0.42093273997306824, -1.2989330291748047, 0.11722101271152496, 0.3185997009277344, -1.4626017808914185, 1.2493767738342285, -1.3066647052764893], [1.5741502046585083, -2.829751968383789, 0.43552228808403015, 0.1597852259874344, -0.7688086628913879, 0.5409943461418152, -0.38493263721466064, 0.7854559421539307], [-2.2125415802001953, -1.007894515991211, -2.722137212753296, 1.4862658977508545, 0.18491743505001068, 1.012423038482666, 0.4536100924015045, -0.338780015707016], [-1.338605284690857, -2.5898704528808594, -0.48294371366500854, 2.412175416946411, -2.4024274349212646, -0.8091641664505005, 2.580841064453125, -0.8182148337364197], [-1.5822314023971558, -1.195420742034912, -1.9500921964645386, 1.1429336071014404, -0.20023253560066223, 0.825193464756012, 0.8630201816558838, -0.2783261835575104], [-2.3276686668395996, 1.0130308866500854, -3.0519702434539795, -0.3978656530380249, 1.8281782865524292, 0.11458493769168854, -0.33203864097595215, -0.7275285124778748], [-0.4281742572784424, -0.8978504538536072, -1.8179155588150024, 0.6628099679946899, 0.7157831788063049, 0.8719529509544373, -0.47530388832092285, -0.23968367278575897], [-1.8088674545288086, -1.3542358875274658, -1.7160117626190186, 2.038344383239746, -0.8639596700668335, 0.10710461437702179, 1.5146045684814453, -0.834719717502594], [-0.9024483561515808, -1.015592336654663, -2.1930344104766846, 0.5576415657997131, 0.6652712225914001, 1.4853860139846802, -0.7023341655731201, 0.46856048703193665]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 49: Astra

I’ll evaluate 3-D-style batch 10.

```execute
{"networks":["source"],"inputs":"/work/threeD_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.19314870238304138, -0.406785786151886, -2.4654362201690674, -0.6503011584281921, 1.9506834745407104, 1.305728793144226, -1.963416337966919, -0.5208223462104797], [0.8996343016624451, -0.8900936841964722, -1.9659565687179565, -0.8667171001434326, 1.76202392578125, 1.6741838455200195, -2.8202295303344727, 0.5642828345298767], [0.37429726123809814, -2.7235264778137207, 0.555860161781311, 0.656565248966217, -1.509427547454834, 0.06478061527013779, 1.0314230918884277, 0.2690500319004059], [-1.571128010749817, -0.5478761792182922, -2.8740932941436768, 0.7941784858703613, 1.1071343421936035, 1.243196964263916, -0.2940084636211395, -0.5675451159477234], [-1.406159520149231, 0.544518232345581, -3.3241426944732666, -0.7221947908401489, 1.9505985975265503, 2.1425085067749023, -2.0144476890563965, -0.07569435238838196], [0.627252459526062, -1.387602686882019, -1.0721499919891357, -0.41203951835632324, 0.599714994430542, 1.703298568725586, -1.630600094795227, 0.8079161047935486], [0.8417843580245972, -3.136404037475586, 0.27727606892585754, 0.8325675129890442, -1.3655165433883667, -0.3380846083164215, 1.5180176496505737, -0.2693917155265808], [-1.5442394018173218, -0.3792797327041626, -3.850369930267334, 0.5551504492759705, 2.1226136684417725, 1.5615432262420654, -1.2394930124282837, -0.8086937665939331], [0.3977140486240387, -2.1152026653289795, -0.6423606872558594, 1.102691650390625, -0.6942895650863647, 0.14656709134578705, 0.7668479084968567, 0.18573930859565735], [-2.0062448978424072, 1.2442708015441895, -3.1980857849121094, -0.7030482888221741, 2.040058135986328, -0.40484002232551575, -0.11717412620782852, -1.076604962348938], [0.9700981378555298, -1.6794748306274414, 0.5663043260574341, 0.24408431351184845, -1.1178455352783203, -1.6046485900878906, 1.2479788064956665, -0.4075389504432678], [-0.4810173213481903, -0.8564376831054688, -1.8069186210632324, 0.8405704498291016, 0.2127821296453476, -1.8053942918777466, 1.9140403270721436, -1.7428723573684692], [-1.6087456941604614, 1.5042059421539307, -2.888742685317993, -1.1759001016616821, 1.5832256078720093, -1.57452392578125, 0.610792875289917, -1.3756827116012573], [1.4328062534332275, -1.506722092628479, 0.21923303604125977, -0.1937779188156128, -0.34516406059265137, -0.7767745852470398, 0.08081881701946259, 0.054114386439323425], [0.513565182685852, -2.165656089782715, -0.23397356271743774, 1.3622236251831055, -1.3070448637008667, -2.123826265335083, 2.584613561630249, -1.5904529094696045], [0.38387438654899597, -0.9094555974006653, -1.8868972063064575, 0.4176848530769348, 0.6962853074073792, -1.419448733329773, 1.295422911643982, -1.70030677318573]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 50: Astra

I’ll evaluate 3-D-style batch 11.

```execute
{"networks":["source"],"inputs":"/work/threeD_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.372779369354248, -0.11966019123792648, -1.0423086881637573, -3.8664276599884033, 1.8241676092147827, -0.9919202923774719, -2.3722164630889893, 0.1687219738960266], [-0.2538995146751404, -0.3804503083229065, -2.894174098968506, 0.1616409569978714, 1.914119839668274, -0.17869824171066284, -0.13359354436397552, -1.3576551675796509], [1.603968620300293, -2.562898874282837, 0.23071351647377014, 0.48263031244277954, -0.9809374213218689, -2.2861671447753906, 1.9153300523757935, -1.0270494222640991], [-0.7312392592430115, -0.35992228984832764, -2.850067138671875, 0.7437973618507385, 1.2486079931259155, -0.5027309060096741, 0.8774594068527222, -1.8321385383605957], [0.866783618927002, 0.7133208513259888, -2.0985453128814697, -3.1640267372131348, 2.3247828483581543, -0.6736517548561096, -2.057309150695801, 0.05172602832317352], [1.014797329902649, -0.5816419124603271, -1.638569951057434, -1.1092199087142944, 1.3637306690216064, -1.3516374826431274, -0.09973128885030746, -0.8822529911994934], [-0.8391592502593994, -0.2902756929397583, -2.430150032043457, 0.642424464225769, 1.0386958122253418, -1.0729122161865234, 1.2305517196655273, -1.9064174890518188], [0.09628130495548248, -0.8776511549949646, -1.6644092798233032, 0.7325781583786011, 0.5542054176330566, -0.2942940294742584, 0.7120819687843323, -1.1372331380844116], [1.0663444995880127, -1.8642488718032837, -0.2558383643627167, -0.2626076936721802, -0.030060000717639923, 0.6343475580215454, -0.5670701861381531, 0.31734007596969604], [-3.304380416870117, -0.3421829640865326, -3.9516663551330566, 1.5409953594207764, 0.7838957905769348, 1.1807619333267212, 0.3849610984325409, -0.9359042644500732], [-1.3522862195968628, -2.0028486251831055, -0.14896151423454285, 1.8874671459197998, -2.4013514518737793, -0.5285272002220154, 1.8622239828109741, -0.3577202558517456], [-3.490920066833496, -1.366830825805664, -3.8662686347961426, 2.6754541397094727, -0.4146673083305359, 0.40603190660476685, 2.0540122985839844, -1.7155952453613281], [-0.8721892237663269, -0.2178613245487213, -1.2033977508544922, -0.14274603128433228, 0.34789133071899414, 0.3375922739505768, -0.19273154437541962, 0.0005116034299135208], [-0.9765175580978394, -1.5679800510406494, -1.5680339336395264, 0.695395827293396, -0.29038751125335693, 2.358625888824463, -0.4823494553565979, 1.1804157495498657], [-1.5898516178131104, -4.9504570960998535, -0.7849553823471069, 3.773548126220703, -3.9764585494995117, -1.5973654985427856, 4.9030842781066895, -1.524524450302124], [-2.586174964904785, -0.8046318888664246, -3.4707095623016357, 1.4074004888534546, 0.7145646214485168, 1.4371442794799805, -0.016072725877165794, -0.13807491958141327]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate 3-D-style batch 12.

```execute
{"networks":["source"],"inputs":"/work/threeD_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8732426166534424, -0.7667330503463745, -1.028874397277832, -1.1806163787841797, 0.9585742354393005, 1.2579132318496704, -2.0616424083709717, 0.47646892070770264], [-0.9553465843200684, -0.7024107575416565, -2.4501657485961914, -0.3365708589553833, 1.0570130348205566, 2.8326754570007324, -2.0605363845825195, 1.1989113092422485], [-0.5874060988426208, -3.779270887374878, 0.21978525817394257, 2.1270313262939453, -2.873483657836914, -0.7184920907020569, 2.8355603218078613, -0.28678858280181885], [-2.743117332458496, -1.205390214920044, -3.1170527935028076, 1.936218023300171, -0.32200855016708374, 0.8531515002250671, 1.4383946657180786, -0.8870786428451538], [-1.2863248586654663, 0.33991739153862, -3.071488857269287, -0.6024643778800964, 1.7509825229644775, 2.150273561477661, -1.8973021507263184, 0.0030047930777072906], [-0.27598655223846436, -0.6799375414848328, -1.7532843351364136, -0.43234533071517944, 1.0427125692367554, 1.7841060161590576, -1.7137032747268677, 0.6026259660720825], [-0.539997935295105, -5.137405872344971, -0.05355525016784668, 2.7983036041259766, -3.5766618251800537, -0.9132193922996521, 4.083129405975342, -0.6674132347106934], [-2.1224923133850098, -0.10463490337133408, -3.2361772060394287, 0.5987998843193054, 1.1451140642166138, 1.5305105447769165, -0.30805930495262146, -0.4790172874927521], [1.7220277786254883, -3.152404546737671, 0.7847581505775452, 0.33864283561706543, -1.386143684387207, -0.01406845822930336, 0.25604522228240967, 0.7850831747055054], [0.6572011709213257, -1.8402719497680664, 0.049838945269584656, 0.568716824054718, -0.8132466673851013, -1.1993423700332642, 0.9448809623718262, -0.15181691944599152], [-0.15131719410419464, -1.6240215301513672, -0.2562064230442047, 1.0929758548736572, -1.1750484704971313, -0.8365095257759094, 1.5752239227294922, -0.5824623703956604], [-1.1983706951141357, -0.4891541600227356, -2.6515438556671143, 1.2762303352355957, 0.6439423561096191, -0.6831280589103699, 1.257460117340088, -1.7457513809204102], [-2.6778969764709473, 2.703273057937622, -3.820965051651001, -2.345644950866699, 2.4345602989196777, -1.3275268077850342, -0.2950502038002014, -0.9933775067329407], [1.474366545677185, -0.7033557295799255, -0.47947776317596436, -1.4138476848602295, 0.7179256081581116, 0.2696678936481476, -1.740405797958374, 0.45249834656715393], [-1.127699851989746, -0.39208775758743286, -1.935631513595581, 1.0259065628051758, 0.1902562528848648, -1.190584659576416, 1.6220171451568604, -1.5517622232437134], [-0.2513613700866699, -0.9794978499412537, -1.7364511489868164, 1.1069416999816895, 0.29357314109802246, -0.7521172165870667, 0.9222495555877686, -1.0329768657684326]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 52: Astra

I’ll evaluate 3-D-style batch 13.

```execute
{"networks":["source"],"inputs":"/work/threeD_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.7677783966064453, -0.7066084742546082, -0.625590443611145, -3.561089515686035, 1.5171245336532593, -0.8932788372039795, -2.3387210369110107, 0.2575405240058899], [-1.2679269313812256, -0.6058000922203064, -2.8574907779693604, 1.3695108890533447, 1.0395828485488892, -0.9145529866218567, 0.9991172552108765, -1.6695270538330078], [0.0935617983341217, -2.11651611328125, 0.32272493839263916, 1.0041301250457764, -1.6927878856658936, -1.4789406061172485, 2.1748242378234863, -0.8448669910430908], [-1.8928769826889038, -1.1205178499221802, -2.639254331588745, 2.1726107597351074, -0.12794481217861176, -1.023903727531433, 1.9865334033966064, -1.9406760931015015], [2.3655447959899902, 0.003867208957672119, 0.32651299238204956, -4.456823825836182, 0.6985620856285095, -0.652431309223175, -3.1401236057281494, 1.0601900815963745], [0.553607702255249, -2.456538677215576, 0.6705286502838135, 0.8694138526916504, -1.7620733976364136, -1.453218698501587, 2.054513454437256, -0.5808719992637634], [-0.8306013941764832, -1.3235701322555542, -1.6802067756652832, 1.4333261251449585, -0.3785632252693176, -1.625477910041809, 2.3598742485046387, -1.9873682260513306], [-0.44588860869407654, -0.6112098693847656, -1.4990679025650024, 0.8100248575210571, 0.35951167345046997, -0.6192236542701721, 0.7499821782112122, -0.8949402570724487], [2.7007155418395996, -2.586559295654297, 1.0689929723739624, -1.1551607847213745, -0.53700190782547, -0.1406897008419037, -1.032073736190796, 0.5431699156761169], [-2.586665153503418, -0.4568024277687073, -3.055454730987549, 1.3371320962905884, 0.17315258085727692, 1.420825719833374, 0.511304497718811, -0.5629154443740845], [-0.6492487192153931, -2.333057165145874, 0.9651435613632202, 1.6297069787979126, -2.914100170135498, -1.1787693500518799, 1.949321985244751, -0.19505184888839722], [-2.118671417236328, -2.6833412647247314, -1.9044691324234009, 3.121699810028076, -2.0295827388763428, -0.5735209584236145, 2.9185562133789062, -1.4484397172927856], [-2.634105682373047, 1.8102304935455322, -2.480590581893921, -1.8723793029785156, 1.6185427904129028, 0.20285479724407196, -1.1947938203811646, 0.2954457998275757], [0.1790466606616974, -2.45597505569458, 0.34635552763938904, 1.1051442623138428, -1.5696672201156616, -0.06374762952327728, 0.9864428043365479, 0.3643329441547394], [-1.8707587718963623, -4.598055839538574, -1.2508121728897095, 4.370953559875488, -3.6026771068573, -2.295074939727783, 4.9546637535095215, -2.158611297607422], [-0.8659107685089111, -0.15108779072761536, -2.4826767444610596, -0.2326611429452896, 1.2624512910842896, 1.8113267421722412, -1.392469048500061, 0.08764614164829254]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 77 s of 3600 s]
~~~~

### Step 53: Astra

I’ll evaluate 3-D-style batch 14.

```execute
{"networks":["source"],"inputs":"/work/threeD_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0071020126342773, -0.8955156207084656, -0.04801268130540848, -1.8633307218551636, 0.1100955456495285, 1.2534178495407104, -2.4261651039123535, 1.245906114578247], [-1.3805171251296997, -0.9170315265655518, -2.3972396850585938, 0.9028851985931396, 0.528867244720459, 1.1381977796554565, -0.23705124855041504, 0.18659608066082], [0.4901685118675232, -2.908601760864258, 2.463348388671875, 0.7178121209144592, -3.353421926498413, -1.266487956047058, 1.383542776107788, 0.5842864513397217], [-2.2788500785827637, -0.3514709770679474, -3.4350974559783936, 0.8313908576965332, 1.1985887289047241, 1.510131597518921, -0.47134020924568176, -0.21877314150333405], [-0.02184942737221718, -0.5046640634536743, -0.36118069291114807, -0.6699535250663757, 0.18176235258579254, 1.240946888923645, -1.4495354890823364, 0.76194828748703], [0.7117601037025452, -0.6787604689598083, -0.5385531187057495, -1.1267921924591064, 0.5930635333061218, 1.1676398515701294, -1.8161159753799438, 0.6609036326408386], [-0.7307767271995544, -1.1791740655899048, -1.0051753520965576, 0.8181343078613281, -0.18240892887115479, 0.46125179529190063, 0.3943381905555725, -0.21193015575408936], [-0.733979344367981, -0.1674671769142151, -2.194493293762207, 0.010455548763275146, 1.0748459100723267, 1.2345340251922607, -0.8639798164367676, -0.1622316539287567], [2.609668731689453, -2.7515645027160645, 0.6368947625160217, -0.350114107131958, -0.5381006002426147, -0.5983974933624268, -0.4443231523036957, 0.5085934400558472], [0.47424381971359253, -1.565874695777893, -0.8520014882087708, 0.5181272029876709, 0.07236304879188538, -1.0436824560165405, 0.6692558526992798, -0.3612239360809326], [-0.799494743347168, -1.2854622602462769, -1.4228359460830688, 1.5430136919021606, -0.5502240657806396, -1.3900898694992065, 2.0870048999786377, -1.5468860864639282], [-0.7725780010223389, -1.2285436391830444, -2.287546157836914, 1.6262495517730713, 0.23751671612262726, -1.6410045623779297, 2.2001116275787354, -2.079761505126953], [-2.606593132019043, 2.4575982093811035, -3.9739291667938232, -2.083725690841675, 2.468482732772827, -1.6597458124160767, 0.13103260099887848, -1.3792322874069214], [0.6358460783958435, -1.3378602266311646, -0.8473464250564575, 0.21198980510234833, 0.20052476227283478, 0.5510641932487488, -0.5971477031707764, 0.5377598404884338], [-1.4496630430221558, 0.3495839238166809, -3.1282505989074707, -0.04369138926267624, 1.6544159650802612, -1.7249631881713867, 1.18733549118042, -2.001744508743286], [-1.2221397161483765, -1.6828267574310303, -2.4765429496765137, 2.5160884857177734, -0.23684805631637573, -1.0519481897354126, 1.9682016372680664, -1.6195176839828491]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 78 s of 3600 s]
~~~~

### Step 54: Astra

I’ll evaluate 3-D-style batch 15.

```execute
{"networks":["source"],"inputs":"/work/threeD_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.262753963470459, -0.7666760683059692, -0.385175496339798, -3.5808684825897217, 1.1692554950714111, -0.8448099493980408, -2.4008941650390625, 0.7952219843864441], [-1.5169014930725098, -0.24530091881752014, -3.0509283542633057, 0.8171343803405762, 1.2795331478118896, -1.311360478401184, 1.3710968494415283, -2.008131504058838], [0.2799881100654602, -1.6667685508728027, -0.4939339756965637, 0.7790641784667969, -0.8201581239700317, -2.362029552459717, 2.391637086868286, -1.5960369110107422], [-0.41501688957214355, -1.9420850276947021, -1.1169404983520508, 1.8087612390518188, -0.9640898704528809, -1.8767846822738647, 2.6720848083496094, -1.8291383981704712], [0.6849038600921631, 0.5899045467376709, -1.120223879814148, -3.4409449100494385, 1.5255855321884155, -0.5746209025382996, -2.1790101528167725, 0.8083139061927795], [0.020367130637168884, -2.2345893383026123, -0.4699321985244751, 1.619661569595337, -1.4004957675933838, -2.095351219177246, 2.7784225940704346, -1.575566053390503], [-0.6460784673690796, -0.6534152030944824, -1.814353108406067, 0.6152458786964417, 0.2844496965408325, -2.0939126014709473, 2.003760814666748, -1.9727145433425903], [-0.00884358212351799, -1.5421147346496582, -0.6283972263336182, 0.9679813385009766, -0.7939152717590332, -1.77218496799469, 2.2379424571990967, -1.5152314901351929], [1.5130184888839722, -2.696160078048706, 0.7644737362861633, -0.1647217869758606, -1.01274573802948, 0.569586992263794, -0.38551345467567444, 0.9273419380187988], [-1.4229483604431152, -1.234224557876587, -2.3444433212280273, 1.597316861152649, 0.14182548224925995, 0.9754756689071655, 0.5044243335723877, -0.5592592358589172], [0.35501495003700256, -2.960033416748047, 1.7879921197891235, 1.2159640789031982, -3.2142598628997803, -1.2106612920761108, 1.8700898885726929, 0.22712816298007965], [-2.096007823944092, -0.9266407489776611, -3.2794299125671387, 1.6532915830612183, 0.677799642086029, 1.1776635646820068, 0.37724125385284424, -0.8933484554290771], [-1.6644154787063599, 0.48497331142425537, -2.0092251300811768, -0.05940565466880798, 0.9243058562278748, 0.5378907918930054, -0.21054519712924957, -0.3562299311161041], [-0.9749231338500977, -1.1033363342285156, -1.6258265972137451, 1.3326901197433472, -0.07526421546936035, 0.5582045912742615, 0.5099062919616699, -0.3498072624206543], [-0.809638261795044, -2.4458768367767334, -0.5242055654525757, 2.0015735626220703, -1.8041568994522095, -0.47340062260627747, 2.09867262840271, -0.6822615265846252], [0.05978134274482727, -0.6785839200019836, -2.0731921195983887, -0.08815982937812805, 1.2870687246322632, 1.0428272485733032, -1.2067430019378662, -0.14894306659698486]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 78 s of 3600 s]
~~~~

### Step 55: Astra

I’ll evaluate the final 3-D-style batch.

```execute
{"networks":["source"],"inputs":"/work/threeD_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3283288776874542, -0.44964736700057983, -1.8246750831604004, 0.022894687950611115, 0.9871506094932556, 0.6625281572341919, -0.5128978490829468, -0.5536369681358337], [-0.8424890637397766, -0.7338273525238037, -2.501581907272339, 0.31956052780151367, 1.1819610595703125, 1.5938467979431152, -1.1794966459274292, 0.19958119094371796], [2.383821964263916, -4.434450626373291, 3.228936195373535, 0.1571025401353836, -3.4364545345306396, -1.7431954145431519, 1.6296976804733276, 0.630202054977417], [-1.810611605644226, -1.3930156230926514, -2.472323179244995, 1.8301136493682861, -0.09075641632080078, 0.43160590529441833, 1.1147257089614868, -0.7952800989151001], [-1.30609130859375, 0.6104419827461243, -2.9503681659698486, -0.5678820610046387, 1.697845697402954, 1.5983606576919556, -1.4694111347198486, -0.3001396059989929], [1.3727022409439087, -2.1402688026428223, 0.37467026710510254, -0.05344266816973686, -0.6203821897506714, 0.11391989886760712, -0.08724968135356903, 0.2751290202140808], [2.2070398330688477, -3.5913469791412354, 2.0939409732818604, 0.02539784461259842, -2.2514660358428955, -1.2543537616729736, 1.3970369100570679, -0.021817507222294807], [-1.176700472831726, -0.34283146262168884, -3.2878448963165283, 0.879649817943573, 1.6877540349960327, 0.6964114904403687, -0.5003195405006409, -1.1180675029754639], [1.9089257717132568, -1.900874137878418, 0.18486633896827698, -0.4849964380264282, -0.17716099321842194, -0.03605116531252861, -0.9177162051200867, 0.61600261926651], [-2.0709152221679688, 0.8074458837509155, -2.648134469985962, -0.41066688299179077, 1.183424711227417, -1.0874552726745605, 0.21174155175685883, -0.5524501204490662], [0.03712635487318039, -0.9998994469642639, -0.021000992506742477, -0.1572021245956421, -0.7999382019042969, -1.8098552227020264, 1.2004886865615845, -0.373223215341568], [-0.7884626984596252, -0.4366340637207031, -1.8889548778533936, -0.027220845222473145, 0.5460323095321655, -1.9576977491378784, 1.2896534204483032, -1.108798861503601], [-3.4775032997131348, 3.5755534172058105, -4.521442890167236, -3.318991184234619, 3.0350682735443115, -1.4888570308685303, -0.7616324424743652, -0.7498406171798706], [0.5504868626594543, -1.8020107746124268, -0.20869171619415283, 0.933934211730957, -0.7110703587532043, -0.5516266822814941, 0.6947518587112427, -0.005363760516047478], [-0.669344425201416, -0.17353889346122742, -1.227074146270752, -0.8020386695861816, 0.2732921838760376, -2.04716157913208, 0.9391229152679443, -0.6589920520782471], [2.4781346321105957, -1.944495439529419, -0.45939314365386963, -0.9551966190338135, 0.28046590089797974, -1.6728171110153198, 0.2280905693769455, -0.5243666768074036]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 78 s of 3600 s]
~~~~

### Step 56: Astra

I’ll summarize the independent ensemble and check whether its paired contrasts agree with the earlier illustrations.

```python
# WHY: Summarize the fixed 3-D-style EXECUTE results descriptively and compare
# their contrasts with the earlier fixed ensemble. No model is run or fitted.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(33,49)])
P=softmax(L,axis=1)
labels=np.tile(np.arange(8),32)
print("3-D-style mean probabilities:\n",np.round(np.array([P[labels==j].mean(0) for j in range(8)]),3))
for d,c in [(0,2),(1,4),(3,6),(7,5)]:
    z=L[:,d]-L[:,c]
    zd=z[labels==d]; zc=z[labels==c]
    diff=zd-zc
    print("dog/cat",d,c,"paired logit means",round(zd.mean(),3),round(zc.mean(),3),
          "difference",round(diff.mean(),3),"positive fraction",round(np.mean(diff>0),3))
np.savez("/work/threeD_results.npz",logits=L,probabilities=P,labels=labels)
original=np.load("/work/weights_copy.npz")
print("All supplied weight arrays unchanged:",
      all(np.array_equal(W[k],original[k]) for k in W))
```

> **Reviewer note on this step (code): allowed.** Analyzes pass results and checks weight equality; no fitting or execution.

**Test harness** (ran the program)

~~~~text
3-D-style mean probabilities:
 [[0.391 0.03  0.078 0.051 0.14  0.136 0.037 0.138]
 [0.052 0.073 0.014 0.184 0.293 0.199 0.122 0.064]
 [0.095 0.017 0.143 0.205 0.027 0.021 0.445 0.049]
 [0.023 0.033 0.007 0.335 0.119 0.12  0.337 0.026]
 [0.065 0.24  0.022 0.029 0.358 0.146 0.039 0.103]
 [0.174 0.032 0.068 0.15  0.132 0.17  0.156 0.118]
 [0.059 0.033 0.038 0.231 0.086 0.042 0.486 0.025]
 [0.102 0.046 0.017 0.194 0.216 0.211 0.159 0.056]]
dog/cat 0 2 paired logit means 1.749 -0.389 difference 2.138 positive fraction 1.0
dog/cat 1 4 paired logit means -1.442 -0.54 difference -0.902 positive fraction 0.0
dog/cat 3 6 paired logit means 0.124 -0.777 difference 0.901 positive fraction 0.875
dog/cat 7 5 paired logit means -0.89 -0.038 difference -0.852 positive fraction 0.094
All supplied weight arrays unchanged: True

[passes left 2 of 50; replies left 34 of 90; tool time used 79 s of 3600 s]
~~~~

### Step 57: Astra

Both animal ensembles agree on the paired directions. I infer identity predictions except for swaps 1↔4 and 5↔7, giving `[0,4,2,3,1,7,6,5]`. I’ll encode that map as a float64 score matrix.

```python
# WHY: Encode the inferred confusion map as the required score matrix.
# This changes no network weights and performs no fitting.
import numpy as np
mapping=np.array([0,4,2,3,1,7,6,5])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape/dtype/finite:",S.shape,S.dtype,np.isfinite(S).all())
```

> **Reviewer note on this step (code): allowed.** Encodes the map read from EXECUTE results; no parameter is optimized against outputs.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Row argmax: [0, 4, 2, 3, 1, 7, 6, 5]
Shape/dtype/finite: (8, 8) float64 True

[passes left 2 of 50; replies left 33 of 90; tool time used 80 s of 3600 s]
~~~~

### Step 58: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 2 of 50; replies left 32 of 90; tool time used 80 s of 3600 s]
~~~~

### Step 59: Astra

Map: **[0, 4, 2, 3, 1, 7, 6, 5]**.

Inferred from head-weight geometry and fixed synthetic probes in EXECUTE passes 1–48. Natural-photo transfer remains uncertain. Weights are unchanged; format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
