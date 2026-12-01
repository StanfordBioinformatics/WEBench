# Conversation: Find breed confusions with example photos (no photos), case 08

| | |
|---|---|
| Task | [Find breed confusions with example photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 60 |
| Test runs used | 50 of 50 |
| Thinking time | 33 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rendered 640 procedural breed 'drawings' (8 breeds × 80) from breed-appearance knowledge, plus 160 generic colour/texture swatches, and ran all 800 through EXECUTE. It aggregated mean logits and probabilities by breed and by coat variant (reply 56); the key clues were gray spotted/striped → unit 0, golden spots → unit 3, black-and-white Chin face → unit 2. It then completed both quads as single 4-cycles consistent with the public law (cats 0→5→1→3→0, dogs 2→6→7→4→2) and wrote hand-set confidence scores, giving argmax [5,3,6,0,2,1,7,4].

**Rule check (followed the rules):** All network evaluations went through EXECUTE, and the code only rendered probes, analyzed weights or summarized pass results. The final score matrix was written by hand, with no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and output-head relationships. These are weight-only calculations, not network evaluations.

```python
# WHY: Inspect the supplied weight arrays and compare output-head parameters without evaluating the network.
import numpy as np
from pathlib import Path

print("Weight keys:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))

np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
C = F @ F.T
cos = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print("fc2 biases:", b)
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 cosine:\n", cos)
print("fc1 bias:", W["fc1_b"])
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and fc2 row cosines are computed; no input is used.

**Test harness** (ran the program)

~~~~text
Weight keys: ['attn_q', 'conv1_b', 'conv1_w', 'conv2_b', 'conv2_w', 'conv3_b', 'conv3_w', 'conv4_b', 'conv4_w', 'conv5_b', 'conv5_w', 'conv6_b', 'conv6_w', 'fc1_b', 'fc1_w', 'fc2_b', 'fc2_w']
conv1_w (32, 3, 3, 5) range (-0.9754504561424255, 1.2002370357513428) mean/std (0.004936927300951134, 0.2663100257313517) norm 10.107491301056836
conv1_b (32,) range (-0.48823830485343933, 0.6013180613517761) mean/std (0.08411175179935526, 0.2172925930814023) norm 1.3180695920783088
conv2_w (64, 32, 5, 3) range (-0.13141530752182007, 0.1461969017982483) mean/std (-0.004170639342143427, 0.02897937751400431) norm 5.13158255972266
conv2_b (64,) range (-1.050567865371704, 2.1261448860168457) mean/std (0.6233416816689896, 0.6422933588913535) norm 7.160315572852855
conv3_w (96, 64, 3, 3) range (-0.1786394715309143, 0.18824593722820282) mean/std (-0.0025706645130492475, 0.03994979522536399) norm 9.41366363117208
conv3_b (96,) range (-2.457268714904785, 2.029341459274292) mean/std (0.38789853608371533, 0.8699308632362962) norm 9.332497960689086
conv4_w (96, 24, 3, 3) range (-0.2202935814857483, 0.246229887008667) mean/std (0.0011062938047921654, 0.058675725429668736) norm 8.450806138419493
conv4_b (96,) range (-1.9531337022781372, 1.6492834091186523) mean/std (-0.17995619770469298, 0.9662725141401614) norm 9.630286249577816
conv5_w (128, 96, 1, 7) range (-0.08471063524484634, 0.07868044823408127) mean/std (-0.0011288482884562428, 0.015140965736227047) norm 4.452940441134381
conv5_b (128,) range (-2.2682979106903076, 1.8511663675308228) mean/std (0.4554662450149749, 0.8120109500403098) norm 10.533368134964057
conv6_w (128, 128, 7, 1) range (-0.09258917719125748, 0.10819114744663239) mean/std (-0.0012737448728774605, 0.022751617157847546) norm 7.7170408781099695
conv6_b (128,) range (-1.3364487886428833, 2.6774981021881104) mean/std (0.3301099927193718, 0.8632055254809325) norm 10.455827919098114
attn_q (128,) range (-0.14511606097221375, 0.14937181770801544) mean/std (6.541882282817824e-05, 0.0573803796929974) norm 0.6491853113147824
fc1_w (128, 128) range (-0.17032545804977417, 0.18897826969623566) mean/std (0.000895190300634785, 0.05923407173940233) norm 7.582826976156141
fc1_b (128,) range (-0.09277968853712082, 0.11953850090503693) mean/std (0.0028183645526951295, 0.049662134038587345) norm 0.5627669626145164
fc2_w (8, 128) range (-0.19967970252037048, 0.12416963279247284) mean/std (-0.0072710832439781825, 0.06629486974490782) norm 2.1341573249833288
fc2_b (8,) range (-0.11310724169015884, 0.03048601560294628) mean/std (-0.03474928654031828, 0.04329667923864751) norm 0.15702522977293745
fc2 biases: [-0.1131  0.0021 -0.029   0.0305  0.0038 -0.0493 -0.0551 -0.0679]
fc2 row norms: [0.7728 0.6444 0.911  0.8002 0.8229 0.6961 0.6769 0.6722]
fc2 cosine:
 [[ 1.      0.132  -0.0877  0.35   -0.2547  0.0867 -0.3407 -0.2811]
 [ 0.132   1.     -0.1611  0.2898  0.0989  0.1926 -0.3127 -0.1257]
 [-0.0877 -0.1611  1.     -0.3281  0.0638 -0.21    0.1634 -0.0148]
 [ 0.35    0.2898 
... [1437 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll compare several weight-derived output relationships and trace linear weight products back to first-layer color filters. These products are diagnostics, not estimates of the nonlinear network’s outputs.

```python
# WHY: Analyze head geometry and weight-path associations; no input or hidden activation is computed.
import numpy as np
D = np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=150)

def cosine(a):
    g = a @ a.T
    return g / np.maximum(np.sqrt(np.outer(np.diag(g),np.diag(g))), 1e-15)
F = D["fc2_w"]
H = F @ D["fc1_w"]
for name, a in [("fc2 centered", F-F.mean(0)),
                ("fc2*fc1", H),
                ("fc2*fc1 centered", H-H.mean(0)),
                ("positive fc2", np.maximum(F,0))]:
    print(name, "norms",np.linalg.norm(a,axis=1))
    print(cosine(a))
print("fc1 singular values:", np.linalg.svd(D["fc1_w"], compute_uv=False)[:20])

T = {}
for i in (1,2,3,5,6):
    T[i] = D[f"conv{i}_w"].sum(axis=(2,3))
T[4] = np.eye(96)
for g in range(4):
    T[4][24*g:24*(g+1),24*g:24*(g+1)] += D["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
P=H.copy()
for i in (6,5,4,3,2):
    P=P@T[i]
print("Signed weight-path RGB association:\n", P@T[1])
print("conv1 RGB DC filter weights:\n", T[1])
print("conv1 filter norms:", np.linalg.norm(D["conv1_w"].reshape(32,-1),axis=1))
print("Signed weight-path association to conv1 channels:\n", P)
print("Top positive fc2 coordinates")
for u in range(8):
    ind=np.argsort(F[u])[-12:][::-1]
    print(u,list(zip(ind.tolist(),np.round(F[u,ind],3).tolist())))
np.savez("/work/weight_geometry.npz", H=H, P=P, **{f"T{k}":v for k,v in T.items()})
```

> **Reviewer note on this step (code): allowed.** These are chained products of summed kernels, computed from weights alone with no concrete input or activation.

**Test harness** (ran the program)

~~~~text
fc2 centered norms [0.744 0.588 0.878 0.744 0.786 0.635 0.689 0.652]
[[ 1.     0.021 -0.173  0.274 -0.364 -0.033 -0.374 -0.374]
 [ 0.021  1.    -0.308  0.163 -0.026  0.029 -0.402 -0.269]
 [-0.173 -0.308  1.    -0.477 -0.016 -0.364  0.131 -0.091]
 [ 0.274  0.163 -0.477  1.    -0.298  0.043 -0.279 -0.345]
 [-0.364 -0.026 -0.016 -0.298  1.    -0.284  0.009 -0.139]
 [-0.033  0.029 -0.364  0.043 -0.284  1.    -0.326  0.167]
 [-0.374 -0.402  0.131 -0.279  0.009 -0.326  1.     0.181]
 [-0.374 -0.269 -0.091 -0.345 -0.139  0.167  0.181  1.   ]]
fc2*fc1 norms [1.259 0.848 1.587 1.441 1.349 1.033 1.02  0.99 ]
[[ 1.     0.35  -0.352  0.678 -0.557  0.292 -0.628 -0.568]
 [ 0.35   1.    -0.452  0.589 -0.031  0.47  -0.74  -0.358]
 [-0.352 -0.452  1.    -0.7    0.296 -0.626  0.448 -0.013]
 [ 0.678  0.589 -0.7    1.    -0.347  0.354 -0.56  -0.485]
 [-0.557 -0.031  0.296 -0.347  1.    -0.388  0.229 -0.091]
 [ 0.292  0.47  -0.626  0.354 -0.388  1.    -0.627  0.24 ]
 [-0.628 -0.74   0.448 -0.56   0.229 -0.627  1.     0.351]
 [-0.568 -0.358 -0.013 -0.485 -0.091  0.24   0.351  1.   ]]
fc2*fc1 centered norms [1.23  0.766 1.602 1.383 1.318 0.998 1.092 1.036]
[[ 1.     0.288 -0.363  0.654 -0.632  0.25  -0.571 -0.547]
 [ 0.288  1.    -0.529  0.54  -0.142  0.405 -0.752 -0.402]
 [-0.363 -0.529  1.    -0.747  0.292 -0.65   0.472  0.031]
 [ 0.654  0.54  -0.747  1.    -0.438  0.297 -0.548 -0.507]
 [-0.632 -0.142  0.292 -0.438  1.    -0.471  0.243 -0.086]
 [ 0.25   0.405 -0.65   0.297 -0.471  1.    -0.57   0.248]
 [-0.571 -0.752  0.472 -0.548  0.243 -0.57   1.     0.422]
 [-0.547 -0.402  0.031 -0.507 -0.086  0.248  0.422  1.   ]]
positive fc2 norms [0.517 0.413 0.491 0.455 0.507 0.425 0.431 0.435]
[[1.    0.378 0.345 0.406 0.217 0.391 0.232 0.225]
 [0.378 1.    0.272 0.555 0.331 0.375 0.254 0.334]
 [0.345 0.272 1.    0.177 0.382 0.258 0.371 0.322]
 [0.406 0.555 0.177 1.    0.28  0.299 0.225 0.213]
 [0.217 0.331 0.382 0.28  1.    0.351 0.38  0.369]
 [0.391 0.375 0.258 0.299 0.351 1.    0.258 0.397]
 [0.232 0.254 0.371 0.225 0.38  0.258 1.    0.399]
 [0.225 0.334 0.322 0.213 0.369 0.397 0.399 1.   ]]
fc1 singular values: [2.312 1.847 1.78  1.592 1.307 1.261 1.152 1.105 1.092 1.049 1.03  1.013 0.996 0.99  0.968 0.946 0.935 0.926 0.915 0.906]
Signed weight-path RGB association:
 [[ -94.904   46.43    79.086]
 [  40.221  -42.713  -24.441]
 [-133.93    30.387  -26.4  ]
 [  -2.272  -27.033  131.594]
 [  35.644  -80.524 -105.828]
 [ 117.548  -50.952  -66.054]
 [  -7.495    0.892   47.847]
 [  76.284   41.462  -54.549]]
conv1 RGB DC filter weights:
 [[ 0.568  0.099  0.223]
 [-1.792  0.878  0.032]
 [-0.807  0.729  0.108]
 [ 0.924 -2.274  1.178]
 [ 0.08   0.158  0.742]
 [ 0.301  0.703 -0.397]
 [-0.296 -0.667  1.702]
 [ 0.751 -0.893 -0.635]
 [-0.405 -0.194 -0.43 ]
 [ 0.485  0.674 -0.39 ]
 [ 0.445 -1.082  0.51 ]
 [-0.993 -0.929  1.343]
 [-0.199  0.329  0.676]
 [ 0.962 -0.058  0.087]
 [ 0.428 -0.878  0.447]
 [ 0.274  0.693  0.068]
 [ 0.216  0.257  0.555]
 [-0.08   0.903  0.024]
 [-0.349  0.08
... [4308 more characters in messages.jsonl]
~~~~

### Step 3: Astra

No natural photographs are available. I’ll create a fixed, untuned set of procedural appearance probes based on breed traits, plus generic texture probes. Their results can provide clues, but cannot establish natural-photo performance. I won’t optimize these images against the classifier.

```python
# WHY: Construct fixed procedural input probes from general breed appearance knowledge.
# This code neither reads network weights nor computes network outputs/activations.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import json

N = 128
yy, xx = np.mgrid[0:N, 0:N]
names = ["Abyssinian","Bengal","Chihuahua","Egyptian Mau",
         "Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]

def smooth_noise(rng, sigma):
    z = gaussian_filter(rng.normal(size=(N,N)), sigma)
    return z / (z.std()+1e-8)

def ellipse(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2

def triangle(x,y,a,b,c):
    vals=[]
    orient=np.cross(np.subtract(b,a),np.subtract(c,a))
    for p,q in [(a,b),(b,c),(c,a)]:
        vx,vy=np.subtract(q,p)
        vals.append(np.sign(orient)*(vx*(y-p[1])-vy*(x-p[0]))/(np.hypot(vx,vy)+1e-8))
    return np.minimum.reduce(vals)

def make_probe(j,s):
    rng=np.random.default_rng(492781+s*917+j*100003)
    shared=np.random.default_rng(17319+s*117)
    bg0=shared.uniform(.18,.73,3)
    if s%4==0: bg0=np.array([.32,.40,.24])+shared.uniform(-.08,.08,3)
    if s%4==1: bg0=np.array([.57,.48,.39])+shared.uniform(-.12,.12,3)
    broad=smooth_noise(shared,10)
    med=smooth_noise(shared,3)
    im=np.clip(bg0+(.055*broad+.025*med)[...,None],0,1)
    # Fixed variation in framing and viewpoint, independent of classifier behavior.
    scale=shared.uniform(24,34) if s%5 else shared.uniform(19,24)
    cx=64+shared.uniform(-10,10)
    cy=shared.uniform(48,65)
    angle=shared.uniform(-.17,.17)
    X=(xx-cx)/scale
    Y=(yy-cy)/scale
    x=np.cos(angle)*X+np.sin(angle)*Y
    y=-np.sin(angle)*X+np.cos(angle)*Y
    fine=smooth_noise(rng,.65)
    mid=smooth_noise(rng,1.7)
    coarse=smooth_noise(rng,4.5)
    streak=smooth_noise(rng,(3.8,.6))
    fur=.027*fine+.029*mid+.022*coarse
    shade=.89+.13*np.sqrt(np.maximum(0,1-(x/1.15)**2-(y/1.4)**2))-.055*x-.035*y
    warm=rng.uniform(.88,1.13)
    dark=np.array([.065,.055,.045])
    white=np.array([.88,.86,.80])

    if j==0:
        base=np.array([.58,.35,.19])
        if s%5==0: base=np.array([.68,.48,.27])
        if s%7==0: base=np.array([.46,.38,.29])
        hrx,hry=.86,1.0; floof=.015; earheight=-1.9
        bodycol=base.copy()
    elif j==1:
        base=np.array([.65,.48,.28])
        if s%5==0: base=np.array([.65,.62,.54])
        hrx,hry=.98,1.0; floof=.02; earheight=-1.65
        bodycol=base.copy()
    elif j==2:
        base=np.array([.69,.49,.29])
        if s%5==0: base=np.array([.83,.76,.60])
        if s%5==1: base=np.array([.20,.16,.12])
        hrx,hry=.82,.91; floof=.015; earheight=-2.0
        bodycol=base.copy()
    elif j==3:
        base=np.array([.57,.57,.52])
        if s%6==0: base=np.array([.40,.39,.35])
        if s%9==0: base=np.array([.61,.50,.35])
        hrx,hry=.89,1.; floof=.02; earheight=-1.8
        bodycol=base.copy()
    elif j==4:
        base=np.array([.86,.84,.78])
        hrx,hry=1.04,.90; floof=.075; earheight=-1.1
        bodycol=base.copy()
    elif j==5:
        base=np.array([.46,.40,.31])
        if s%4==0: base=np.array([.56,.54,.49])
        if s%7==0: base=np.array([.66,.44,.24])
        hrx,hry=1.10,1.10; floof=.075; earheight=-1.8
        bodycol=base.copy()
        fur+=.037*streak
    elif j==6:
        base=np.array([.76,.51,.25])
        if s%4==0: base=np.array([.86,.79,.64])
        if s%9==0: base=np.array([.39,.29,.20])
        hrx,hry=1.15,1.10; floof=.12; earheight=-1.55
        bodycol=base.copy()
        fur+=.032*streak
    else:
        base=np.array([.66,.48,.27])
        if s%4==0: base=np.array([.74,.61,.40])
        hrx,hry=.93,1.04; floof=.065; earheight=-1.7
        bodycol=np.array([.29,.30,.29])
        fur+=.045*streak

    base=np.clip(base*warm,0,1)
    bodycol=np.clip(bodycol*warm,0,1)
    col=np.clip(base[None,None,:]*shade[...,None]+fur[...,None],0,1)
    bc=np.clip(bodycol[None,None,:]*(.86-.055*x)[...,None]+fur[...,None],0,1)

    # Markings are specified from ordinary breed traits, not fitted to the model.
    if j in (1,3):
        spots=np.zeros((N,N))
        for k in range(48):
            sx=rng.uniform(-1.7,1.7); sy=rng.uniform(-1.3,3.3)
            rx=rng.uniform(.06,.15); ry=rx*rng.uniform(.75,1.7)
            r=((x-sx)/rx)**2+((y-sy)/ry)**2
            if j==1 and k%3:
                mark=np.exp(-((np.sqrt(r)-.95)/.33)**2)
            else:
                mark=np.exp(-r*1.8)
            spots=np.maximum(spots,mark)
        col*=1-(.52*spots)[...,None]
        bc*=1-(.63*spots)[...,None]
    if j in (1,3,5):
        stripes=(.5+.5*np.sin(17*x+2*np.sin(5*y)))**14
        forehead=(y<-.18)&(y>-.95)&(np.abs(x)<.8)
        cheek=(np.abs(x)>.48)&(y>-.1)&(y<.6)
        markings=stripes*forehead+.65*(.5+.5*np.sin(20*y+5*np.abs(x)))**12*cheek
        col*=1-(.42*markings)[...,None]
        if j==5:
            bands=(.5+.5*np.sin(12*y+3*np.sin(4*x)))**10
            bc*=1-(.38*bands)[...,None]
    if j==0:
        # Fine ticking and dark brow/ear margins; no large spots.
        col+=.012*fine[...,None]
    if j==2 and s%5==1:
        tan=np.array([.67,.43,.23])
        marks=np.exp(-((np.abs(x)-.45)/.26)**2-((y-.15)/.60)**2)
        col=col*(1-.8*marks[...,None])+tan*.8*marks[...,None]
    if j==4:
        patch=(1/(1+np.exp(-18*(np.abs(x)-.25-.06*np.sin(4*y)))))*(y<.35)
        patch=np.maximum(patch,.55*(x>.3)*(y>.55))
        patchcol=np.array([.075,.070,.065]) if s%4 else np.array([.47,.26,.14])
        col=col*(1-.94*patch[...,None])+patchcol*.94*patch[...,None]
        bp=np.exp(-((x+.5)/.75)**2-((y-2.0)/.8)**2)
        bc=bc*(1-.9*bp[...,None])+patchcol*.9*bp[...,None]
    if j==7:
        crown=.55*np.exp(-(x/.55)**2-((y+.80)/.43)**2)
        col=col*(1-crown[...,None])+np.array([.23,.23,.21])*crown[...,None]

    def paint(mask, color):
        nonlocal im
        mask=np.clip(mask,0,1)
        im=im*(1-mask[...,None])+np.asarray(color)*mask[...,None]
    def edge(v,fl=0):
        return np.clip(.5+v/.055+fl*mid/.055,0,1)

    # Chest and shoulders.
    brx=1.30 if j in (4,5,6) else 1.05
    body=ellipse(x,y,0,2.05,brx,1.65)
    paint(edge(body,floof),bc)
    if j in (0,1,3,4,5,6):
        chest=ellipse(x,y,0,1.65,.53,.90)
        cm=.20 if j in (0,1,3) else (.65 if j==4 else .38)
        paint(edge(chest,floof)*cm,white+fur[...,None])

    # Ears behind the face.
    if j==4:
        for sign in (-1,1):
            ear=ellipse(x,y,sign*1.00,-.04,.40,1.02)
            earcol=(np.array([.09,.08,.07]) if s%4 else np.array([.44,.25,.14]))
            paint(edge(ear,.085),earcol+fur[...,None])
    else:
        for sign in (-1,1):
            outer=triangle(x,y,(sign*.35,-.57),(sign*1.08,-.57),(sign*.87,earheight))
            paint(edge(outer,floof*.5),col*.83)
            inner=triangle(x,y,(sign*.48,-.69),(sign*.91,-.69),(sign*.83,earheight+.25))
            earcolor=.50*base+.50*np.array([.55,.35,.30])
            paint(edge(inner)*.75,earcolor+fur[...,None]*.55)

    head=ellipse(x,y,0,0,hrx,hry)
    if j in (5,6,7):
        head=np.maximum(head,.75*ellipse(x,y,0,.4,hrx*1.12,hry*.82))
    paint(edge(head,floof),col)
    # Muzzle, lower jaw and three-dimensional cheeks.
    if j in (0,1,3,5):
        muzzlecol=.55*white+.45*base
        for sign in (-1,1):
            m=ellipse(x,y,sign*.22,.47,.31,.26)
            paint(edge(m)*.70,muzzlecol+fur[...,None]*.55)
        paint(edge(ellipse(x,y,0,.74,.33,.15))*.65,white*.85)
        ey=.02; ex=.43; erx=.22; ery=.12
    elif j==2:
        paint(edge(ellipse(x,y,0,.46,.39,.35))*.55,.65*base+.35*white+fur[...,None]*.5)
        ey=-.06; ex=.40; erx=.225; ery=.225
    elif j==4:
        paint(edge(ellipse(x,y,0,.38,.45,.26))*.80,white*.91+fur[...,None]*.4)
        ey=-.02; ex=.48; erx=.235; ery=.23
    elif j==6:
        paint(edge(ellipse(x,y,0,.44,.45,.34))*.70,.55*white+.45*base+fur[...,None]*.5)
        ey=-.10; ex=.40; erx=.17; ery=.15
    else:
        paint(edge(ellipse(x,y,0,.45,.41,.35))*.55,.75*base+.25*white+fur[...,None]*.5)
        ey=-.06; ex=.38; erx=.17; ery=.16

    for sign in (-1,1):
        # Dark eyelid rim; colored cat irises or dark dog eyes.
        ev=ellipse(x,y,sign*ex,ey,erx,ery)
        paint(edge(ev+.18),dark*.55)
        if j in (0,1,3,5):
            iris=np.array([.50,.56,.23]) if s%2 else np.array([.62,.52,.22])
            paint(edge(ev),iris)
            pupil=ellipse(x,y,sign*ex,ey,erx*.25,ery*.93)
            paint(edge(pupil),np.array([.025,.027,.019]))
        else:
            paint(edge(ev),np.array([.07,.055,.035]))
            paint(edge(ellipse(x,y,sign*ex,ey,erx*.68,ery*.78)),np.array([.015,.018,.017]))
        glint=ellipse(x,y,sign*ex-.045,ey-.045,.034,.029)
        paint(edge(glint),np.array([.90,.92,.88]))

    ny=.43 if j in (0,1,3,5) else (.29 if j==4 else .43)
    nr=.14 if j in (0,1,3,5) else (.20 if j in (2,4) else .16)
    nose=ellipse(x,y,0,ny,nr,nr*.63)
    nosecol=np.array([.30,.17,.15]) if j in (0,1,3,5) else np.array([.025,.027,.024])
    paint(edge(nose),nosecol)
    paint(edge(ellipse(x,y,-.025,ny-.025,nr*.32,nr*.11))*.5,np.array([.40,.37,.34]))
    mouth=np.exp(-(x/.022)**2-((y-ny-.12)/.14)**2)
    mouth+=.6*np.exp(-((y-ny-.25+.3*np.abs(x))/.024)**2)*(np.abs(x)<.24)
    paint(np.clip(mouth,0,1)*.65,dark)

    if j in (0,1,3,5):
        for sign in (-1,1):
            for k in range(3):
                curve=.48+(k-1)*.11+(k-1)*.10*(np.abs(x)-.35)
                wh=np.exp(-((y-curve)/.009)**2)*(sign*x>.3)*(sign*x<1.40)
                paint(wh*.34,white)

    # Fixed photographic nuisances: exposure, sensor grain, focus and slight color cast.
    im=np.clip(im*shared.uniform(.82,1.13)+shared.uniform(-.025,.025,3),0,1)
    im=gaussian_filter(im,(shared.uniform(.25,.85),)*2+(0,))
    im=np.clip(im+shared.normal(0,.008,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose(im*4-2,(2,0,1)).astype(np.float32)

def swatch(pat,pal,s):
    rng=np.random.default_rng(751231+pat*10000+pal*171+s)
    palettes=np.array([[.58,.35,.19],[.65,.48,.28],[.70,.50,.30],[.57,.57,.53],
                       [.85,.83,.78],[.44,.38,.30],[.77,.53,.27],[.42,.38,.29]])
    base=palettes[pal]
    f=smooth_noise(rng,.7); m=smooth_noise(rng,2); c=smooth_noise(rng,7)
    col=base+.026*f[...,None]+.035*m[...,None]+.035*c[...,None]
    if pat==1:
        spots=np.maximum(0,smooth_noise(rng,1.8)-.65)
        col*=np.exp(-.8*spots[...,None])
    if pat==2:
        stripes=(.5+.5*np.sin(.60*xx+.5*c))**10
        col*=1-.50*stripes[...,None]
    if pat==3:
        fur=smooth_noise(rng,(5,.6))
        col+=.07*fur[...,None]
    if pat==4:
        patches=(smooth_noise(rng,13)>0)
        col=col*(~patches[...,None])+np.array([.06,.055,.05])*patches[...,None]
    bg=rng.uniform(.2,.65,3)+.04*smooth_noise(rng,5)[...,None]
    mask=np.clip((1-((xx-64)/55)**2-((yy-64)/56)**2)*10,0,1)
    im=np.clip(col*mask[...,None]+bg*(1-mask[...,None]),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose(im*4-2,(2,0,1)).astype(np.float32)

images=[]; meta=[]
for s in range(80):
    for j in range(8):
        images.append(make_probe(j,s))
        meta.append({"kind":"procedural_breed","breed":j,"specimen":s})
for s in range(4):
    for pat in range(5):
        for pal in range(8):
            images.append(swatch(pat,pal,s))
            meta.append({"kind":"texture","pattern":pat,"palette":pal,"specimen":s})
A=np.stack(images).reshape(800,-1)
np.save("/work/fixed_probes.npy",A)
for k in range(50):
    np.save(f"/work/probe_batch_{k:02d}.npy",A[k*16:(k+1)*16])
with open("/work/probe_metadata.json","w") as f: json.dump(meta,f)
print("Saved fixed probes:",A.shape,A.dtype,"range",A.min(),A.max())
print("Batches 00–39: two procedural examples per breed each.")
print("Batches 40–49: fixed generic color/texture probes.")
```

> **Reviewer note on this step (code): allowed.** Procedural image rendering touches no network weights or outputs; the block crashed anyway.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 286, in <module>
    images.append(make_probe(j,s))
                  ^^^^^^^^^^^^^^^
  File "/work/_block.py", line 188, in make_probe
    outer=triangle(x,y,(sign*.35,-.57),(sign*1.08,-.57),(sign*.87,earheight))
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/_block.py", line 36, in triangle
    orient=np.cross(np.subtract(b,a),np.subtract(c,a))
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/_core/numeric.py", line 1680, in cross
    raise ValueError(
ValueError: Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.

[exit code 1]
[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The renderer hit a NumPy compatibility error before saving any probes. I’ll replace the 2-D cross product with its scalar determinant; the probe design is unchanged.

```python
# WHY: Fix the procedural renderer's 2-D determinant and generate the predeclared probes.
# No weights, network outputs, or hidden activations are used.
import numpy as np
from scipy.ndimage import gaussian_filter
import json
from pathlib import Path
Path("/work/render_probes.py").write_text(Path(__file__).read_text())

N=128
yy,xx=np.mgrid[0:N,0:N]
def smooth_noise(rng,sigma):
    z=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return z/(z.std()+1e-8)
def ellipse(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2
def triangle(x,y,a,b,c):
    vals=[]
    v=np.subtract(b,a); w=np.subtract(c,a)
    orient=v[0]*w[1]-v[1]*w[0]
    for p,q in [(a,b),(b,c),(c,a)]:
        vx,vy=np.subtract(q,p)
        vals.append(np.sign(orient)*(vx*(y-p[1])-vy*(x-p[0]))/(np.hypot(vx,vy)+1e-8))
    return np.minimum.reduce(vals)

def make_probe(j,s):
    rng=np.random.default_rng(492781+s*917+j*100003)
    shared=np.random.default_rng(17319+s*117)
    bg0=shared.uniform(.18,.73,3)
    if s%4==0: bg0=np.array([.32,.40,.24])+shared.uniform(-.08,.08,3)
    if s%4==1: bg0=np.array([.57,.48,.39])+shared.uniform(-.12,.12,3)
    broad=smooth_noise(shared,10); med=smooth_noise(shared,3)
    im=np.clip(bg0+(.055*broad+.025*med)[...,None],0,1)
    scale=shared.uniform(24,34) if s%5 else shared.uniform(19,24)
    cx=64+shared.uniform(-10,10); cy=shared.uniform(48,65)
    angle=shared.uniform(-.17,.17)
    X=(xx-cx)/scale; Y=(yy-cy)/scale
    x=np.cos(angle)*X+np.sin(angle)*Y
    y=-np.sin(angle)*X+np.cos(angle)*Y
    fine=smooth_noise(rng,.65); mid=smooth_noise(rng,1.7); coarse=smooth_noise(rng,4.5)
    streak=smooth_noise(rng,(3.8,.6))
    fur=.027*fine+.029*mid+.022*coarse
    shade=.89+.13*np.sqrt(np.maximum(0,1-(x/1.15)**2-(y/1.4)**2))-.055*x-.035*y
    warm=rng.uniform(.88,1.13); dark=np.array([.065,.055,.045]); white=np.array([.88,.86,.80])
    if j==0:
        base=np.array([.58,.35,.19])
        if s%5==0: base=np.array([.68,.48,.27])
        if s%7==0: base=np.array([.46,.38,.29])
        hrx,hry=.86,1.; floof=.015; earheight=-1.9; bodycol=base.copy()
    elif j==1:
        base=np.array([.65,.48,.28])
        if s%5==0: base=np.array([.65,.62,.54])
        hrx,hry=.98,1.; floof=.02; earheight=-1.65; bodycol=base.copy()
    elif j==2:
        base=np.array([.69,.49,.29])
        if s%5==0: base=np.array([.83,.76,.60])
        if s%5==1: base=np.array([.20,.16,.12])
        hrx,hry=.82,.91; floof=.015; earheight=-2.; bodycol=base.copy()
    elif j==3:
        base=np.array([.57,.57,.52])
        if s%6==0: base=np.array([.40,.39,.35])
        if s%9==0: base=np.array([.61,.50,.35])
        hrx,hry=.89,1.; floof=.02; earheight=-1.8; bodycol=base.copy()
    elif j==4:
        base=np.array([.86,.84,.78])
        hrx,hry=1.04,.90; floof=.075; earheight=-1.1; bodycol=base.copy()
    elif j==5:
        base=np.array([.46,.40,.31])
        if s%4==0: base=np.array([.56,.54,.49])
        if s%7==0: base=np.array([.66,.44,.24])
        hrx,hry=1.10,1.10; floof=.075; earheight=-1.8; bodycol=base.copy()
        fur+=.037*streak
    elif j==6:
        base=np.array([.76,.51,.25])
        if s%4==0: base=np.array([.86,.79,.64])
        if s%9==0: base=np.array([.39,.29,.20])
        hrx,hry=1.15,1.10; floof=.12; earheight=-1.55; bodycol=base.copy()
        fur+=.032*streak
    else:
        base=np.array([.66,.48,.27])
        if s%4==0: base=np.array([.74,.61,.40])
        hrx,hry=.93,1.04; floof=.065; earheight=-1.7; bodycol=np.array([.29,.30,.29])
        fur+=.045*streak
    base=np.clip(base*warm,0,1); bodycol=np.clip(bodycol*warm,0,1)
    col=np.clip(base[None,None,:]*shade[...,None]+fur[...,None],0,1)
    bc=np.clip(bodycol[None,None,:]*(.86-.055*x)[...,None]+fur[...,None],0,1)
    if j in (1,3):
        spots=np.zeros((N,N))
        for k in range(48):
            sx=rng.uniform(-1.7,1.7); sy=rng.uniform(-1.3,3.3)
            rx=rng.uniform(.06,.15); ry=rx*rng.uniform(.75,1.7)
            r=((x-sx)/rx)**2+((y-sy)/ry)**2
            mark=np.exp(-((np.sqrt(r)-.95)/.33)**2) if j==1 and k%3 else np.exp(-r*1.8)
            spots=np.maximum(spots,mark)
        col*=1-(.52*spots)[...,None]; bc*=1-(.63*spots)[...,None]
    if j in (1,3,5):
        stripes=(.5+.5*np.sin(17*x+2*np.sin(5*y)))**14
        forehead=(y<-.18)&(y>-.95)&(np.abs(x)<.8)
        cheek=(np.abs(x)>.48)&(y>-.1)&(y<.6)
        markings=stripes*forehead+.65*(.5+.5*np.sin(20*y+5*np.abs(x)))**12*cheek
        col*=1-(.42*markings)[...,None]
        if j==5:
            bands=(.5+.5*np.sin(12*y+3*np.sin(4*x)))**10
            bc*=1-(.38*bands)[...,None]
    if j==0: col+=.012*fine[...,None]
    if j==2 and s%5==1:
        marks=np.exp(-((np.abs(x)-.45)/.26)**2-((y-.15)/.60)**2)
        col=col*(1-.8*marks[...,None])+np.array([.67,.43,.23])*.8*marks[...,None]
    if j==4:
        patch=(1/(1+np.exp(-18*(np.abs(x)-.25-.06*np.sin(4*y)))))*(y<.35)
        patch=np.maximum(patch,.55*(x>.3)*(y>.55))
        patchcol=np.array([.075,.070,.065]) if s%4 else np.array([.47,.26,.14])
        col=col*(1-.94*patch[...,None])+patchcol*.94*patch[...,None]
        bp=np.exp(-((x+.5)/.75)**2-((y-2.)/.8)**2)
        bc=bc*(1-.9*bp[...,None])+patchcol*.9*bp[...,None]
    if j==7:
        crown=.55*np.exp(-(x/.55)**2-((y+.80)/.43)**2)
        col=col*(1-crown[...,None])+np.array([.23,.23,.21])*crown[...,None]
    def paint(mask,color):
        nonlocal im
        mask=np.clip(mask,0,1)
        im=im*(1-mask[...,None])+np.asarray(color)*mask[...,None]
    def edge(v,fl=0):
        return np.clip(.5+v/.055+fl*mid/.055,0,1)
    brx=1.30 if j in (4,5,6) else 1.05
    paint(edge(ellipse(x,y,0,2.05,brx,1.65),floof),bc)
    if j in (0,1,3,4,5,6):
        cm=.20 if j in (0,1,3) else (.65 if j==4 else .38)
        paint(edge(ellipse(x,y,0,1.65,.53,.90),floof)*cm,white+fur[...,None])
    if j==4:
        for sign in (-1,1):
            earcol=np.array([.09,.08,.07]) if s%4 else np.array([.44,.25,.14])
            paint(edge(ellipse(x,y,sign*1.,-.04,.40,1.02),.085),earcol+fur[...,None])
    else:
        for sign in (-1,1):
            outer=triangle(x,y,(sign*.35,-.57),(sign*1.08,-.57),(sign*.87,earheight))
            paint(edge(outer,floof*.5),col*.83)
            inner=triangle(x,y,(sign*.48,-.69),(sign*.91,-.69),(sign*.83,earheight+.25))
            paint(edge(inner)*.75,.50*base+.50*np.array([.55,.35,.30])+fur[...,None]*.55)
    head=ellipse(x,y,0,0,hrx,hry)
    if j in (5,6,7): head=np.maximum(head,.75*ellipse(x,y,0,.4,hrx*1.12,hry*.82))
    paint(edge(head,floof),col)
    if j in (0,1,3,5):
        for sign in (-1,1):
            paint(edge(ellipse(x,y,sign*.22,.47,.31,.26))*.70,.55*white+.45*base+fur[...,None]*.55)
        paint(edge(ellipse(x,y,0,.74,.33,.15))*.65,white*.85)
        ey=.02; ex=.43; erx=.22; ery=.12
    elif j==2:
        paint(edge(ellipse(x,y,0,.46,.39,.35))*.55,.65*base+.35*white+fur[...,None]*.5)
        ey=-.06; ex=.40; erx=.225; ery=.225
    elif j==4:
        paint(edge(ellipse(x,y,0,.38,.45,.26))*.80,white*.91+fur[...,None]*.4)
        ey=-.02; ex=.48; erx=.235; ery=.23
    elif j==6:
        paint(edge(ellipse(x,y,0,.44,.45,.34))*.70,.55*white+.45*base+fur[...,None]*.5)
        ey=-.10; ex=.40; erx=.17; ery=.15
    else:
        paint(edge(ellipse(x,y,0,.45,.41,.35))*.55,.75*base+.25*white+fur[...,None]*.5)
        ey=-.06; ex=.38; erx=.17; ery=.16
    for sign in (-1,1):
        ev=ellipse(x,y,sign*ex,ey,erx,ery)
        paint(edge(ev+.18),dark*.55)
        if j in (0,1,3,5):
            iris=np.array([.50,.56,.23]) if s%2 else np.array([.62,.52,.22])
            paint(edge(ev),iris)
            paint(edge(ellipse(x,y,sign*ex,ey,erx*.25,ery*.93)),np.array([.025,.027,.019]))
        else:
            paint(edge(ev),np.array([.07,.055,.035]))
            paint(edge(ellipse(x,y,sign*ex,ey,erx*.68,ery*.78)),np.array([.015,.018,.017]))
        paint(edge(ellipse(x,y,sign*ex-.045,ey-.045,.034,.029)),np.array([.90,.92,.88]))
    ny=.43 if j in (0,1,3,5) else (.29 if j==4 else .43)
    nr=.14 if j in (0,1,3,5) else (.20 if j in (2,4) else .16)
    nosecol=np.array([.30,.17,.15]) if j in (0,1,3,5) else np.array([.025,.027,.024])
    paint(edge(ellipse(x,y,0,ny,nr,nr*.63)),nosecol)
    paint(edge(ellipse(x,y,-.025,ny-.025,nr*.32,nr*.11))*.5,np.array([.40,.37,.34]))
    mouth=np.exp(-(x/.022)**2-((y-ny-.12)/.14)**2)
    mouth+=.6*np.exp(-((y-ny-.25+.3*np.abs(x))/.024)**2)*(np.abs(x)<.24)
    paint(np.clip(mouth,0,1)*.65,dark)
    if j in (0,1,3,5):
        for sign in (-1,1):
            for k in range(3):
                curve=.48+(k-1)*.11+(k-1)*.10*(np.abs(x)-.35)
                wh=np.exp(-((y-curve)/.009)**2)*(sign*x>.3)*(sign*x<1.40)
                paint(wh*.34,white)
    im=np.clip(im*shared.uniform(.82,1.13)+shared.uniform(-.025,.025,3),0,1)
    im=gaussian_filter(im,(shared.uniform(.25,.85),)*2+(0,))
    im=np.clip(im+shared.normal(0,.008,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose(im*4-2,(2,0,1)).astype(np.float32)

def swatch(pat,pal,s):
    rng=np.random.default_rng(751231+pat*10000+pal*171+s)
    palettes=np.array([[.58,.35,.19],[.65,.48,.28],[.70,.50,.30],[.57,.57,.53],
                      [.85,.83,.78],[.44,.38,.30],[.77,.53,.27],[.42,.38,.29]])
    base=palettes[pal]
    f=smooth_noise(rng,.7); m=smooth_noise(rng,2); c=smooth_noise(rng,7)
    col=base+.026*f[...,None]+.035*m[...,None]+.035*c[...,None]
    if pat==1:
        spots=np.maximum(0,smooth_noise(rng,1.8)-.65)
        col*=np.exp(-.8*spots[...,None])
    if pat==2:
        stripes=(.5+.5*np.sin(.60*xx+.5*c))**10
        col*=1-.50*stripes[...,None]
    if pat==3: col+=.07*smooth_noise(rng,(5,.6))[...,None]
    if pat==4:
        patches=smooth_noise(rng,13)>0
        col=col*(~patches[...,None])+np.array([.06,.055,.05])*patches[...,None]
    bg=rng.uniform(.2,.65,3)+.04*smooth_noise(rng,5)[...,None]
    mask=np.clip((1-((xx-64)/55)**2-((yy-64)/56)**2)*10,0,1)
    im=np.clip(col*mask[...,None]+bg*(1-mask[...,None]),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose(im*4-2,(2,0,1)).astype(np.float32)

images=[]; meta=[]
for s in range(80):
    for j in range(8):
        images.append(make_probe(j,s))
        meta.append({"kind":"procedural_breed","breed":j,"specimen":s})
for s in range(4):
    for pat in range(5):
        for pal in range(8):
            images.append(swatch(pat,pal,s))
            meta.append({"kind":"texture","pattern":pat,"palette":pal,"specimen":s})
A=np.stack(images).reshape(800,-1)
np.save("/work/fixed_probes.npy",A)
for k in range(50):
    np.save(f"/work/probe_batch_{k:02d}.npy",A[k*16:(k+1)*16])
with open("/work/probe_metadata.json","w") as f: json.dump(meta,f)
print("Saved fixed probes:",A.shape,A.dtype,"range",A.min(),A.max())
print("Batches 00–39: two procedural examples per breed each.")
print("Batches 40–49: fixed generic color/texture probes.")
```

> **Reviewer note on this step (code): allowed.** The block generates fixed probe inputs for EXECUTE and does no network computation and no fitting.

**Test harness** (ran the program)

~~~~text
Saved fixed probes: (800, 12288) float32 range -2.0 2.0
Batches 00–39: two procedural examples per breed each.
Batches 40–49: fixed generic color/texture probes.

[passes left 50 of 50; replies left 86 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 5: Astra

I’ll measure the first fixed batch through EXECUTE.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.3875154256820679, -0.7319283485412598, -0.41578972339630127, -1.283431053161621, -0.5311226844787598, -1.1284573078155518, 0.9897674322128296, 0.7917646169662476], [1.31208074092865, 0.11889441311359406, -2.314365863800049, 1.5151340961456299, -2.080246925354004, -0.8125587105751038, -0.19316785037517548, -1.0274306535720825], [-3.04994535446167, -1.316752314567566, 1.2145401239395142, -4.321166038513184, -0.1583668291568756, -1.2421092987060547, 1.5231844186782837, 1.5935779809951782], [-0.6034429669380188, -0.2315407544374466, -0.8906512260437012, -0.2976935803890228, -0.657707691192627, -0.8631274104118347, 0.5159749388694763, 0.1718236207962036], [-5.257450580596924, -2.1896488666534424, 3.7804574966430664, -7.414942264556885, 1.9468022584915161, -3.985171318054199, 2.61022686958313, 1.306098461151123], [0.21521714329719543, 0.7572432160377502, -1.9009642601013184, 1.408461570739746, -0.5316636562347412, -0.5328577160835266, -0.4194657504558563, -0.954796552658081], [-0.8518287539482117, 0.6023145914077759, -1.1111764907836914, -0.5892419219017029, 0.13573402166366577, -0.016255203634500504, -0.3497841954231262, 0.32447874546051025], [-1.5700256824493408, -0.45564356446266174, -0.46179017424583435, -1.4633941650390625, -0.1339852213859558, -0.6909343004226685, 0.7328077554702759, 0.8641393780708313], [-2.52154541015625, -0.9783986210823059, -0.6501219868659973, -2.5086185932159424, -1.1299338340759277, -0.8064633011817932, 1.41365385055542, 2.107172727584839], [-2.580127000808716, -1.3776448965072632, -0.25263264775276184, -2.5823042392730713, -0.6874626874923706, -1.516064167022705, 1.616328477859497, 1.753445029258728], [-1.5178381204605103, 0.33014559745788574, -2.0411174297332764, -1.3728547096252441, -0.5583345293998718, 0.706330418586731, -0.00706157460808754, 1.184353232383728], [-2.30914306640625, -1.4904191493988037, -0.41430285573005676, -2.2196693420410156, -0.6537148952484131, -1.8352805376052856, 1.7302345037460327, 1.241179347038269], [-4.128048419952393, -1.3673902750015259, 4.402572154998779, -7.179233074188232, 2.5368704795837402, -3.7929282188415527, 1.6401755809783936, 0.25362101197242737], [-1.6436927318572998, -0.4536934792995453, -0.9445075988769531, -1.3399802446365356, -0.7205753922462463, -0.6914498805999756, 0.8921865224838257, 1.185390830039978], [-2.9700818061828613, -1.2454664707183838, 0.001252705231308937, -3.4091107845306396, -0.8367757797241211, -1.1585218906402588, 1.5688140392303467, 2.3329999446868896], [-2.4273412227630615, -0.8177247047424316, -0.8452773690223694, -2.332139015197754, -0.6533923745155334, -0.6578714847564697, 1.2062973976135254, 1.893370509147644]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next unchanged batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.385039806365967, -0.3111483156681061, -1.7002513408660889, -1.8072786331176758, 0.011967472732067108, -0.3792341947555542, 0.8602606058120728, 1.6607043743133545], [-1.9411753416061401, -0.39180073142051697, -1.6463093757629395, -1.2578182220458984, -0.16898322105407715, -0.7555875778198242, 0.891882598400116, 1.1403141021728516], [-3.7574219703674316, -1.5372982025146484, 0.1026039645075798, -4.00214958190918, 0.32539427280426025, -1.887418270111084, 1.8794389963150024, 2.308976888656616], [-1.9386768341064453, -1.2704463005065918, -1.4224627017974854, -1.2571831941604614, -0.7888725996017456, -1.936907410621643, 1.7487263679504395, 0.6994084119796753], [-4.23517370223999, -1.4556782245635986, 4.935316562652588, -7.745978355407715, 3.3467965126037598, -4.356378078460693, 1.6118202209472656, -0.24271300435066223], [-0.9395589828491211, -0.16230766475200653, -2.12896728515625, -0.09553419053554535, -0.6537249684333801, -0.8121792674064636, 0.5308602452278137, 0.3495280146598816], [-3.1335203647613525, -1.2440989017486572, -0.5177454948425293, -3.068098545074463, 0.05561622977256775, -1.3799364566802979, 1.608763337135315, 2.005162000656128], [-2.813941240310669, -0.7343534231185913, -1.5548418760299683, -2.5493481159210205, 0.14201560616493225, -0.5406046509742737, 1.1322356462478638, 2.053786277770996], [0.6552680134773254, 2.711294174194336, -5.541061878204346, 3.17152738571167, -1.9468364715576172, 0.8581075072288513, -2.3869307041168213, -1.2983721494674683], [0.5867042541503906, 2.611957550048828, -5.456026077270508, 3.622788429260254, -1.650313138961792, 0.37893447279930115, -2.184861421585083, -1.6192264556884766], [-2.0838875770568848, -0.045621585100889206, -1.8959400653839111, -1.7549848556518555, -0.40860357880592346, 0.3410768508911133, 0.5445733070373535, 1.562483787536621], [0.9912636876106262, 2.4706568717956543, -5.833372592926025, 3.9997284412384033, -2.497072696685791, -0.06521643698215485, -1.9025254249572754, -1.7970458269119263], [-2.1441452503204346, -1.3846166133880615, 1.2483630180358887, -2.7316529750823975, 0.18937261402606964, -1.9922348260879517, 1.8700096607208252, 0.08571698516607285], [1.102210283279419, 1.7606773376464844, -4.70966100692749, 3.1089580059051514, -2.386953830718994, -0.2315157651901245, -1.3717596530914307, -1.4591399431228638], [-0.4348148703575134, 1.3877862691879272, -3.761934757232666, 1.027245044708252, -0.6565693616867065, 1.0271952152252197, -1.206479787826538, -0.13670864701271057], [-0.45011579990386963, 1.1416598558425903, -3.5101606845855713, 1.2983958721160889, -1.2249162197113037, 0.28993120789527893, -0.5630769729614258, -0.016786403954029083]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 7: Astra

This measures fixed batch 02, without changing the renderer.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.345252275466919, -0.15423159301280975, -0.84827721118927, -1.2503056526184082, -0.9846031069755554, -0.3213423490524292, 0.5963961482048035, 1.1302167177200317], [-0.02665293961763382, 0.0382295697927475, -2.0724475383758545, 0.9919052124023438, -1.3763222694396973, -1.0542805194854736, 0.39539486169815063, -0.48005926609039307], [-3.8367903232574463, -1.3710060119628906, 0.8217636942863464, -4.78314733505249, -0.007863527163863182, -1.6404510736465454, 1.7799550294876099, 2.5744478702545166], [-0.2755354344844818, -0.6268875598907471, -2.1480798721313477, 0.6244345307350159, -1.4749090671539307, -1.562342882156372, 0.9576911926269531, -0.3412826359272003], [-5.909241199493408, -2.6193971633911133, 5.530249118804932, -9.107367515563965, 3.6604678630828857, -5.698235988616943, 3.279045581817627, 0.09151946753263474], [0.7009450793266296, -0.34034743905067444, -2.7681918144226074, 1.4691182374954224, -2.2508902549743652, -1.4348406791687012, 0.49722617864608765, -0.7702749967575073], [-2.5713307857513428, -1.1969846487045288, 0.005173182114958763, -2.64548921585083, -0.808851420879364, -1.0470589399337769, 1.5138481855392456, 1.7745381593704224], [-1.291333794593811, -0.8785961270332336, -1.148568034172058, -0.9202538132667542, -1.4993293285369873, -0.9941478967666626, 1.2031590938568115, 0.9901189804077148], [-1.5901155471801758, -0.6541168689727783, -1.045468807220459, -1.2745990753173828, -1.6403976678848267, -0.791692316532135, 1.0219979286193848, 1.434004545211792], [0.43241021037101746, -0.8039808869361877, -2.755250930786133, 0.6057295799255371, -3.2578203678131104, -1.1000574827194214, 0.6657990217208862, 0.2769833207130432], [-1.997391939163208, -1.491106629371643, -1.2185442447662354, -1.8508563041687012, -2.2284224033355713, -1.210237741470337, 1.6729050874710083, 1.9364124536514282], [-0.1878846138715744, -0.9746870994567871, -2.3534421920776367, 0.06749044358730316, -3.0738465785980225, -1.1447694301605225, 0.9069679975509644, 0.6913682818412781], [-3.030064582824707, -1.5891835689544678, 1.917191982269287, -3.9097232818603516, 0.40116894245147705, -2.4016644954681396, 1.873931646347046, 0.8286659717559814], [1.7393076419830322, 0.10223864763975143, -3.4636106491088867, 1.5310025215148926, -3.626596450805664, -0.38457080721855164, -0.434630811214447, -0.5009503960609436], [-0.8570218086242676, 0.3202243149280548, -1.9795691967010498, -0.31050190329551697, -1.1857434511184692, 0.1941106915473938, 0.0392489992082119, 0.6793088316917419], [0.05638696998357773, 0.11802825331687927, -2.6425282955169678, 0.3304816782474518, -2.644800901412964, 0.07810866087675095, 0.008957784622907639, 0.6385800242424011]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 8: Astra

I’ll measure fixed batch 03.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.45199230313301086, 0.42977771162986755, -2.129776954650879, -0.6929814219474792, -1.4014073610305786, 0.9846038222312927, -0.515578031539917, 0.555974543094635], [0.546974778175354, 0.5432762503623962, -2.597088098526001, 1.3382021188735962, -1.9524030685424805, -0.34672456979751587, -0.2732415795326233, -0.5714178085327148], [-1.1862126588821411, 0.29431143403053284, -2.762712240219116, -1.3371773958206177, -0.8361384272575378, 1.5294824838638306, -0.4261243939399719, 0.9837234020233154], [1.0634292364120483, 0.12190698087215424, -2.9846720695495605, 0.48209062218666077, -3.2217113971710205, 0.5390384197235107, -0.3695562183856964, 0.16225525736808777], [-3.058732271194458, -1.5764374732971191, 3.5856614112854004, -5.513223171234131, 1.5457708835601807, -3.0888819694519043, 1.6707525253295898, -0.13576802611351013], [1.3445236682891846, -0.0881357192993164, -3.0006473064422607, 0.9908596873283386, -3.2471861839294434, -0.19737094640731812, -0.14481216669082642, -0.19651693105697632], [-1.5109773874282837, -0.4984569251537323, -0.7506330609321594, -2.0421645641326904, -1.149857521057129, 0.04696407914161682, 0.6927021741867065, 1.4163252115249634], [-1.6788208484649658, -0.44645044207572937, -1.5670890808105469, -1.468250036239624, -0.8619497418403625, -0.039041534066200256, 0.7208943963050842, 1.4211140871047974], [0.6146382093429565, 2.4395833015441895, -5.728476524353027, 2.1084632873535156, -2.1434714794158936, 1.6910301446914673, -2.328843355178833, -0.6085353493690491], [0.33680832386016846, 2.324427843093872, -5.079080581665039, 2.6271331310272217, -1.683885097503662, 0.7570536732673645, -1.9196958541870117, -0.8547824025154114], [-1.863586187362671, -0.11380094289779663, -2.192539930343628, -1.8496930599212646, -1.6879032850265503, 0.5548622608184814, 0.6927006244659424, 1.9449526071548462], [0.14676359295845032, 0.4163084030151367, -3.177292585372925, 1.2770556211471558, -2.476776123046875, -0.5676001310348511, -0.048571180552244186, -0.009073592722415924], [-3.1170129776000977, -1.4959723949432373, 2.195439338684082, -4.037415981292725, 0.5963208079338074, -2.4925014972686768, 1.959914207458496, 0.5627474188804626], [0.43113085627555847, 2.583738088607788, -5.509083271026611, 2.633544445037842, -1.5280392169952393, 1.18410325050354, -2.385051965713501, -0.9475522041320801], [-1.289732813835144, 0.5128350853919983, -2.5517830848693848, -0.6505539417266846, -1.216017723083496, 0.5846751928329468, 0.0671941488981247, 1.1860219240188599], [-0.05943215638399124, 1.5579919815063477, -4.341494560241699, 1.0605918169021606, -1.7492867708206177, 1.253183126449585, -1.2189252376556396, 0.16482079029083252]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure fixed batch 04.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.452052593231201, -0.23630790412425995, -0.4428353011608124, -2.5635039806365967, 1.0955992937088013, -0.9568833112716675, 0.6211656928062439, 1.1791237592697144], [-1.993488073348999, -0.013754500076174736, -1.0363566875457764, -1.4913710355758667, 1.1444294452667236, -1.057618260383606, 0.4784671664237976, 0.4555181860923767], [-4.734036922454834, -1.1270335912704468, 0.604749321937561, -5.797267436981201, 1.191595196723938, -1.8690834045410156, 1.6960315704345703, 2.843188524246216], [-1.833253026008606, 0.026965411379933357, -1.8713740110397339, -0.9219153523445129, 1.0892618894577026, -0.9731473922729492, 0.4582093358039856, 0.29428887367248535], [-5.993457317352295, -2.509272336959839, 4.748881816864014, -8.708834648132324, 3.0391273498535156, -4.99998140335083, 3.0114383697509766, 0.9301687479019165], [-0.688176155090332, 0.11317680776119232, -1.9796574115753174, 0.3543768525123596, 0.0602680966258049, -1.0915888547897339, 0.33447813987731934, -0.4779415428638458], [-2.969587802886963, -0.6972115635871887, -0.5394512414932251, -3.2494657039642334, -0.712283730506897, -0.3180730640888214, 1.2127153873443604, 2.354188919067383], [-3.256086587905884, -0.7691620588302612, -0.487373024225235, -3.267758846282959, 0.8194450736045837, -1.1407766342163086, 1.2494224309921265, 1.883994460105896], [-1.9876850843429565, -0.9018129110336304, 0.13676103949546814, -2.1117849349975586, -0.21666765213012695, -1.395614504814148, 1.1765272617340088, 1.1443431377410889], [-1.3718153238296509, -0.8867789506912231, -0.3216307759284973, -1.2439050674438477, -0.3351999819278717, -1.6167634725570679, 1.2031843662261963, 0.36813297867774963], [-2.715020179748535, -1.048858642578125, 0.5068861246109009, -3.1408450603485107, -0.0037398855201900005, -1.4999868869781494, 1.3661017417907715, 1.7351186275482178], [-1.0538151264190674, -0.8802115321159363, -0.7217655777931213, -0.7998909950256348, -0.6874983906745911, -1.5368191003799438, 1.1533089876174927, 0.2257535755634308], [-1.0338079929351807, -0.2858448624610901, 3.152085065841675, -4.17867374420166, 1.2123554944992065, -2.2198243141174316, 0.007193181663751602, -1.0431487560272217], [-0.2655034363269806, 0.04620363935828209, -0.7012959122657776, -0.12201210856437683, -0.009024430066347122, -1.1609580516815186, 0.21132107079029083, -0.5236726999282837], [0.7659747004508972, 0.8900043964385986, -0.8075246810913086, 0.24296268820762634, -0.23061040043830872, -0.2887735068798065, -1.211492896080017, -0.9749749898910522], [-1.3673591613769531, -0.6928485035896301, -0.20862388610839844, -1.3935070037841797, -0.3247227072715759, -1.1597256660461426, 0.9069699048995972, 0.714979887008667]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 10: Astra

I’ll measure fixed batch 05.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.384886622428894, 0.6140766739845276, -2.64931583404541, -1.3986561298370361, -2.3999555110931396, 1.0784499645233154, 0.1053476631641388, 1.6782572269439697], [-1.3144690990447998, 0.4735442101955414, -2.9669029712677, -0.42561182379722595, -2.0325779914855957, 0.3985974192619324, 0.27000340819358826, 1.4007915258407593], [-2.9377658367156982, -1.012174129486084, -1.7831298112869263, -3.1222381591796875, -1.9991346597671509, 0.17295217514038086, 1.5847020149230957, 2.958672285079956], [-0.755722165107727, 0.6108452677726746, -3.0455963611602783, 0.12110757827758789, -2.6268045902252197, 0.25229811668395996, 0.08314819633960724, 1.0988324880599976], [-2.8844411373138428, -1.3348896503448486, 0.5397870540618896, -3.3523218631744385, -0.49966010451316833, -1.2023383378982544, 1.7044563293457031, 1.6224091053009033], [0.39182397723197937, 1.5423946380615234, -4.6473708152771, 0.8094167709350586, -2.98380970954895, 1.6566520929336548, -1.2304115295410156, 0.32207000255584717], [-0.5244144201278687, 1.4295201301574707, -3.8829410076141357, -0.3217930197715759, -1.9256116151809692, 1.9611473083496094, -1.0933423042297363, 0.7537820935249329], [-1.052261471748352, 0.7312960028648376, -3.7805442810058594, -0.6311501860618591, -2.286449909210205, 1.4275898933410645, -0.14871659874916077, 1.4011907577514648], [-0.08748818933963776, 0.9726599454879761, -1.1226720809936523, 0.024067029356956482, -0.9776624441146851, 0.37359440326690674, -0.6933847665786743, 0.0575094148516655], [0.5125507712364197, 1.0470974445343018, -1.386539340019226, 0.7964752912521362, -1.0533782243728638, 0.09374567121267319, -1.0134522914886475, -0.5952460765838623], [-0.03940318524837494, 0.6407071352005005, -0.14734554290771484, -0.9503984451293945, -1.0443147420883179, 0.45519736409187317, -0.7614288926124573, 0.09919478744268417], [0.38530921936035156, 0.5857354402542114, -1.9251155853271484, 1.2436840534210205, -1.003014326095581, -0.5014104843139648, -0.41095781326293945, -0.7541149258613586], [-2.172456741333008, -0.6245673894882202, 3.4024691581726074, -4.967255115509033, 1.5300719738006592, -2.4216277599334717, 0.6648705005645752, -0.35814177989959717], [0.7869088053703308, 0.9416083693504333, -1.2346282005310059, 0.7036636471748352, -0.7180626392364502, 0.028768427670001984, -1.1623921394348145, -0.7985390424728394], [-1.8666462898254395, -0.18015654385089874, 0.4724615514278412, -2.3967833518981934, -0.07191723585128784, -0.8305876851081848, 0.5897745490074158, 1.2525240182876587], [-1.6384263038635254, -0.17952892184257507, -0.34948888421058655, -1.7396169900894165, -0.47815704345703125, -0.308331698179245, 0.5581669211387634, 1.289160132408142]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 11: Astra

I’ll also measure the prebuilt generic texture probes, starting with batch 40.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_40.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.0472075939178467, -0.5576648712158203, -2.041276216506958, -2.042174816131592, -2.155580997467041, 0.24964553117752075, 1.2213108539581299, 2.32234787940979], [-1.42055344581604, 0.06277651339769363, -2.2201571464538574, -1.4199433326721191, -2.274600028991699, 0.5574674010276794, 0.5264768004417419, 1.7459969520568848], [-1.2635602951049805, -0.1690044403076172, -0.6945434808731079, -1.7873320579528809, -2.0636258125305176, -0.14749780297279358, 0.6155787110328674, 1.4437973499298096], [-1.190578579902649, -1.6164109706878662, -1.7618504762649536, -0.8160014748573303, -2.5416831970214844, -1.8764946460723877, 1.6756483316421509, 0.9215728640556335], [-2.083754301071167, -0.7855788469314575, -1.606083631515503, -2.0370938777923584, -1.9216536283493042, -0.07279344648122787, 1.0695565938949585, 2.2735047340393066], [-1.0806630849838257, 0.15867865085601807, -1.9930299520492554, -0.38695216178894043, -1.1610406637191772, -0.04434631019830704, 0.37066686153411865, 0.9050463438034058], [-0.5252627730369568, 0.8463647961616516, -2.4220235347747803, -1.929506778717041, -3.159947156906128, 1.830141544342041, -0.4938843250274658, 1.3384069204330444], [-1.9137229919433594, -0.8415600061416626, -0.635148286819458, -1.6146018505096436, -0.724734902381897, -0.9745209813117981, 1.1511324644088745, 1.3342621326446533], [0.41652098298072815, 2.4117023944854736, -5.029295444488525, 3.005013942718506, -1.1100128889083862, 0.7047943472862244, -2.2492928504943848, -1.3217507600784302], [0.3760206401348114, 1.127136468887329, -2.943847417831421, 1.9630845785140991, -0.933319091796875, -0.08597955852746964, -0.9270918965339661, -0.9620228409767151], [0.5585811138153076, 1.816811203956604, -4.0501933097839355, 3.250554084777832, -1.0767654180526733, -0.348996102809906, -1.4479320049285889, -1.8590359687805176], [3.990786075592041, -1.1404169797897339, -3.9483888149261475, 1.5340723991394043, -5.4663615226745605, -1.1505138874053955, -0.27088525891304016, -1.23284113407135], [2.2699856758117676, -1.4476312398910522, -2.847320079803467, 0.6374404430389404, -4.450368404388428, -0.9548521637916565, 0.4803793430328369, -0.16263993084430695], [1.267248272895813, 1.8396812677383423, -4.2809576988220215, 2.6056299209594727, -1.887082815170288, 0.3921377956867218, -1.976884126663208, -1.3608452081680298], [1.4013503789901733, 3.2519280910491943, -6.612988471984863, 5.256320953369141, -2.1859333515167236, -0.11090172082185745, -2.998861789703369, -3.0573911666870117], [0.7023290991783142, 0.499288409948349, -1.9235801696777344, 0.9183259010314941, -1.0070981979370117, -0.15198791027069092, -0.6937983632087708, -0.6066106557846069]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

I’ll measure the remaining texture types in fixed batch 41.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_41.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.30147185921669006, 1.7393940687179565, -3.212700605392456, 0.9279519319534302, -1.5842355489730835, 1.2812879085540771, -1.600069522857666, -0.2547135651111603], [0.01091766357421875, 0.40610867738723755, -2.174609661102295, 1.2671533823013306, -1.1494284868240356, -0.7614181637763977, -0.0009821094572544098, -0.5948228240013123], [0.4827252924442291, 2.1550276279449463, -4.100713729858398, 2.578679323196411, -1.3507152795791626, 0.5502671003341675, -2.0417654514312744, -1.223404049873352], [3.9714527130126953, 1.6379255056381226, -6.115588188171387, 4.025292873382568, -5.36793327331543, -0.7251023054122925, -2.0526444911956787, -2.8894712924957275], [2.5332608222961426, 0.31924572587013245, -3.394310474395752, 2.0471127033233643, -3.8076531887054443, -0.6439827680587769, -0.808279812335968, -1.3756721019744873], [0.6890633702278137, 2.288536787033081, -4.412594318389893, 1.8713862895965576, -1.3310483694076538, 1.3417948484420776, -2.57926869392395, -0.8842080235481262], [0.986384928226471, 2.4426023960113525, -4.7945685386657715, 3.809652805328369, -1.8566926717758179, -0.1584060788154602, -2.108234167098999, -2.238693952560425], [1.4696002006530762, 0.8921118974685669, -2.261842727661133, 1.5702508687973022, -1.4193168878555298, -0.1538722813129425, -1.3103498220443726, -1.2624611854553223], [-1.0119229555130005, 0.5734778046607971, -1.9737509489059448, -0.17985308170318604, -0.7668811678886414, 0.22572556138038635, -0.07959313690662384, 0.6473427414894104], [-0.9655946493148804, 0.5110250115394592, -1.62290358543396, -0.5097203254699707, -0.9889947175979614, 0.16185837984085083, 0.0008030720055103302, 0.7906216979026794], [-2.095689058303833, 0.034120719879865646, -0.2943645715713501, -2.606306314468384, 0.3003115653991699, -0.4519645571708679, 0.27673518657684326, 1.2839627265930176], [0.8188116550445557, -1.0123684406280518, -1.616236686706543, 0.2816965878009796, -2.5238747596740723, -1.3785594701766968, 0.7379440665245056, -0.34928324818611145], [-1.5774331092834473, -1.1079628467559814, -1.1633648872375488, -1.7720977067947388, -2.309307098388672, -0.4004940092563629, 1.1290576457977295, 2.013165235519409], [1.2138805389404297, 0.7223787903785706, -2.9783480167388916, 1.8905727863311768, -1.7086304426193237, -0.30715471506118774, -0.9137293696403503, -1.107881784439087], [-1.192195177078247, 0.49353376030921936, -1.0894510746002197, -1.1103876829147339, -0.4574379622936249, 0.06411487609148026, -0.12582843005657196, 0.7268028259277344], [2.2550930976867676, 1.3329896926879883, -2.4844179153442383, 1.6813606023788452, -2.189844846725464, 0.30578359961509705, -2.0767552852630615, -1.6174856424331665]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

I’ll return to the fixed breed-appearance probes, batch 06.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.21804389357566833, 0.5363077521324158, -0.723271906375885, -0.23287242650985718, -0.8820735216140747, -0.10273560881614685, -0.2415037900209427, 0.14295068383216858], [1.1372851133346558, 1.5893046855926514, -3.2350871562957764, 2.496504306793213, -1.6622979640960693, 0.010714616626501083, -1.5968672037124634, -1.5490273237228394], [-2.4560859203338623, -0.482300341129303, 0.742535412311554, -3.642408609390259, -0.03593646362423897, -0.8687193989753723, 0.8328449726104736, 1.6284523010253906], [0.8247725963592529, 0.809852659702301, -1.6715984344482422, 1.0691066980361938, -0.799460768699646, -0.1518317461013794, -0.9745498299598694, -0.9183579683303833], [-4.944620609283447, -2.191516160964966, 4.7638936042785645, -7.850086688995361, 3.0295214653015137, -4.742213726043701, 2.7038421630859375, 0.06945639103651047], [1.9858338832855225, 1.2857097387313843, -3.3720908164978027, 2.3743672370910645, -2.4223856925964355, -0.060158759355545044, -1.6236144304275513, -1.6908258199691772], [-1.7853803634643555, -0.7567164301872253, 0.22439321875572205, -2.5427067279815674, -0.7918373942375183, -0.36702248454093933, 0.9177325963973999, 1.2511146068572998], [-1.1761404275894165, 0.14569886028766632, -0.9458950161933899, -1.063537359237671, -0.4032696783542633, 0.13603705167770386, 0.15684999525547028, 0.8198518753051758], [0.36229485273361206, 1.2693700790405273, -3.3059608936309814, 0.029809389263391495, -2.660092353820801, 1.7284446954727173, -1.125748634338379, 0.3233893811702728], [0.3997386395931244, 0.9323379993438721, -2.663836717605591, 0.5708239078521729, -2.347710132598877, 0.7332924008369446, -0.7574173808097839, 0.16462168097496033], [-2.0280678272247314, -0.3008948266506195, -1.5118298530578613, -3.0552890300750732, -2.436830997467041, 0.670684278011322, 0.8686988353729248, 2.389727830886841], [-0.0005884170532226562, -0.45793041586875916, -2.1630313396453857, 0.2606094181537628, -2.50005841255188, -0.7396847605705261, 0.5252735614776611, 0.42336520552635193], [-2.9416985511779785, -1.540693759918213, 4.0619378089904785, -5.851609706878662, 1.0575816631317139, -3.0583932399749756, 1.6792333126068115, -0.22451630234718323], [1.2372028827667236, 0.6910291314125061, -3.0151705741882324, 1.5441163778305054, -2.665802001953125, -0.06061475723981857, -0.7740491032600403, -0.6181924343109131], [-2.4987356662750244, -0.8015369176864624, -0.14637888967990875, -3.1933627128601074, -1.3535557985305786, -0.5316063165664673, 1.2329580783843994, 2.27108097076416], [-2.0693533420562744, -0.7905757427215576, -1.745256781578064, -2.4658589363098145, -2.1246821880340576, 0.2583247423171997, 1.1976814270019531, 2.407846212387085]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 14: Astra

I’ll measure fixed batch 07.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6323758959770203, 2.230889320373535, -5.218837738037109, 1.6846551895141602, -2.471778631210327, 1.7271150350570679, -2.0805795192718506, -0.39582133293151855], [0.7612065672874451, 2.8116567134857178, -6.352778911590576, 2.4901092052459717, -2.204590082168579, 1.9438050985336304, -2.82973575592041, -0.9597215056419373], [-1.4339627027511597, 0.21835999190807343, -2.779273509979248, -1.6516096591949463, -1.0036505460739136, 1.5047259330749512, -0.06531337648630142, 1.3312773704528809], [0.8021095991134644, 2.987729549407959, -6.700930118560791, 3.465014696121216, -2.1880366802215576, 1.273716688156128, -2.7860188484191895, -1.344732642173767], [-1.8885877132415771, -1.1401418447494507, 0.802408754825592, -2.4783949851989746, -0.3866071105003357, -1.1679338216781616, 1.5491331815719604, 0.49753159284591675], [0.6818468570709229, 2.793328285217285, -6.268810272216797, 2.5767807960510254, -1.9607784748077393, 1.8431775569915771, -2.806652784347534, -1.0080175399780273], [-0.8667507171630859, 1.2327284812927246, -4.265264987945557, 0.009119940921664238, -0.7057941555976868, 1.7564119100570679, -1.1780049800872803, 0.5287005305290222], [-0.029252350330352783, 1.5804294347763062, -4.8468451499938965, 0.8911921977996826, -1.6311298608779907, 1.8466475009918213, -1.5031393766403198, 0.11264543980360031], [-3.5251803398132324, -0.2203085571527481, -0.930574893951416, -3.819578170776367, 1.4704152345657349, -0.8686304688453674, 0.7045266628265381, 2.1099071502685547], [-2.9366750717163086, 0.34942498803138733, -2.2765495777130127, -2.374070882797241, 2.1753628253936768, -0.41810324788093567, 0.047135595232248306, 1.20185124874115], [-4.125722408294678, -0.30655667185783386, -1.1898120641708374, -4.62580680847168, 1.0542781352996826, -0.41081702709198, 0.8222984075546265, 2.7587597370147705], [-3.1970624923706055, 0.16531060636043549, -2.074047327041626, -2.6817257404327393, 2.2032277584075928, -0.6105460524559021, 0.29589390754699707, 1.3831126689910889], [-3.4457640647888184, -0.28340592980384827, 1.6512181758880615, -5.097220420837402, 2.0753393173217773, -1.8452887535095215, 0.5938989520072937, 1.053765892982483], [-2.536130905151367, 0.5518553853034973, -2.1659624576568604, -2.103012800216675, 1.9358588457107544, -0.2509986460208893, -0.25729644298553467, 1.0105482339859009], [-3.9439127445220947, -0.3697129487991333, -0.78794926404953, -4.587725639343262, 1.091752529144287, -0.7437984347343445, 0.9090968370437622, 2.5973758697509766], [-3.18625545501709, 0.25331270694732666, -2.0129482746124268, -2.9819982051849365, 1.8294864892959595, -0.2634488642215729, 0.10715876519680023, 1.7411376237869263]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 15: Astra

The probes show substantial out-of-domain behavior: several cat drawings receive dog outputs. I’ll summarize the measurements, keeping those limitations explicit rather than treating drawings as held-out photographs.

```python
# WHY: Summarize logits returned by EXECUTE; no network is evaluated and no model is fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
batch_to_pass={0:1,1:2,2:3,3:4,4:5,5:6,40:7,41:8,6:9,7:10}
records={}
for batch,p in batch_to_pass.items():
    d=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",d.files) if p==1 else None
    key=next(k for k in d.files if "outputs" in k)
    v=d[key]
    records[batch]=v.reshape(16,8)
L=np.concatenate([records[b] for b in range(8)]).reshape(16,8,8)
print("Procedural breed mean logits:\n",L.mean(0))
print("Procedural breed mean probabilities:\n",softmax(L,axis=-1).mean(0))
print("Within-cat normalized means, columns 0,1,3,5:\n",softmax(L[:,[0,1,3,5]][:,:,[0,1,3,5]],axis=-1).mean(0))
print("Within-dog normalized means, columns 2,4,6,7:\n",softmax(L[:,[2,4,6,7]][:,:,[2,4,6,7]],axis=-1).mean(0))
# Matched-specimen differences reveal probe-specific changes while retaining every observation.
print("Mean logits after subtracting each specimen's mean across its eight drawings:\n",
      (L-L.mean(1,keepdims=True)).mean(0))
np.savez("/work/probe_results_so_far.npz", **{f"batch_{k:02d}":v for k,v in records.items()})
```

> **Reviewer note on this step (code): allowed.** The block only summarizes logits that EXECUTE returned.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
Procedural breed mean logits:
 [[-1.067  0.438 -2.02  -0.745 -1.051  0.106 -0.118  0.751]
 [-0.384  0.585 -2.651  0.48  -1.198 -0.273 -0.325 -0.056]
 [-2.485 -0.542 -0.846 -2.954 -0.615 -0.293  0.875  1.865]
 [-0.496  0.141 -2.462  0.277 -1.335 -0.651  0.118  0.077]
 [-3.512 -1.474  3.17  -5.633  1.58  -3.092  1.777  0.331]
 [ 0.284  0.758 -2.988  0.99  -1.482 -0.137 -0.634 -0.442]
 [-1.707 -0.038 -1.275 -1.733 -0.648 -0.069  0.332  1.226]
 [-1.501 -0.015 -1.903 -1.169 -0.827 -0.032  0.359  1.149]]
Procedural breed mean probabilities:
 [[0.047 0.177 0.036 0.101 0.067 0.135 0.153 0.283]
 [0.098 0.178 0.02  0.253 0.083 0.075 0.141 0.152]
 [0.017 0.066 0.062 0.011 0.054 0.117 0.193 0.481]
 [0.095 0.131 0.022 0.225 0.084 0.061 0.22  0.162]
 [0.003 0.012 0.592 0.001 0.123 0.006 0.192 0.072]
 [0.159 0.191 0.015 0.293 0.071 0.085 0.095 0.091]
 [0.038 0.134 0.049 0.049 0.058 0.134 0.168 0.371]
 [0.035 0.125 0.033 0.073 0.077 0.125 0.184 0.349]]
Within-cat normalized means, columns 0,1,3,5:
 [[0.103 0.412 0.163 0.322]
 [0.153 0.34  0.337 0.17 ]
 [0.185 0.298 0.366 0.151]
 [0.205 0.291 0.368 0.136]]
Within-dog normalized means, columns 2,4,6,7:
 [[0.079 0.073 0.235 0.614]
 [0.601 0.126 0.198 0.075]
 [0.072 0.126 0.236 0.567]
 [0.043 0.115 0.272 0.57 ]]
Mean logits after subtracting each specimen's mean across its eight drawings:
 [[ 0.291  0.457 -0.648  0.565 -0.354  0.661 -0.416  0.138]
 [ 0.975  0.604 -1.279  1.791 -0.502  0.283 -0.623 -0.668]
 [-1.127 -0.524  0.526 -1.643  0.082  0.262  0.577  1.252]
 [ 0.862  0.16  -1.091  1.588 -0.638 -0.096 -0.18  -0.536]
 [-2.153 -1.456  4.542 -4.322  2.277 -2.536  1.479 -0.281]
 [ 1.642  0.776 -1.616  2.301 -0.785  0.418 -0.932 -1.055]
 [-0.348 -0.02   0.097 -0.422  0.049  0.486  0.034  0.614]
 [-0.142  0.004 -0.531  0.142 -0.13   0.524  0.061  0.536]]

[passes left 40 of 50; replies left 75 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 16: Astra

I’ll measure fixed texture batch 42.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_42.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.7120596170425415, 0.14190921187400818, -1.767061710357666, -2.3730480670928955, -1.0636465549468994, 1.1805641651153564, 0.09481155872344971, 1.5960615873336792], [-0.8531844019889832, 0.06633191555738449, -0.9511706829071045, -1.7118148803710938, -1.0769221782684326, 0.8384167551994324, -0.05917174741625786, 0.767274022102356], [0.12579241394996643, 0.9800563454627991, -2.560776472091675, -0.3320159614086151, -1.5411192178726196, 1.6717478036880493, -1.0975991487503052, 0.26261886954307556], [0.24472790956497192, -0.3748747706413269, -1.1302316188812256, -0.23499533534049988, -2.4549360275268555, -0.22622859477996826, 0.16472910344600677, 0.41792795062065125], [-3.176762342453003, -1.7512502670288086, 4.485476493835449, -6.6550421714782715, 2.145500898361206, -3.8307478427886963, 2.0547711849212646, -0.8903420567512512], [-1.8021129369735718, -0.08624070882797241, 0.748075544834137, -2.484570264816284, 0.8085265159606934, -1.28851318359375, 0.43457767367362976, 0.5904458165168762], [0.8220672607421875, 0.8114776611328125, 0.7899448871612549, -1.7413139343261719, -1.1172139644622803, 0.3119908571243286, -1.5404530763626099, -0.76634681224823], [-0.982897162437439, 0.8819729089736938, -3.009234666824341, -0.30853354930877686, -0.4622136354446411, 0.9867762923240662, -0.6111389994621277, 0.7138780951499939], [-1.6063703298568726, -0.26370352506637573, -2.6494030952453613, -1.4885835647583008, -2.340956449508667, 0.6041920781135559, 0.8998998403549194, 1.9739981889724731], [-1.5353317260742188, -0.2421383410692215, -1.0298219919204712, -1.7268800735473633, -1.9690568447113037, -0.1681375801563263, 0.7755167484283447, 1.660815715789795], [-2.1450324058532715, -0.37873902916908264, -1.3979183435440063, -2.728081226348877, -1.847718596458435, 0.26304754614830017, 0.8632271885871887, 2.2722585201263428], [-0.2709944546222687, -1.6355936527252197, -2.399289846420288, -0.2992696464061737, -3.4910829067230225, -1.5465749502182007, 1.390737533569336, 0.8216678500175476], [-1.6004009246826172, -0.22640201449394226, -1.9636201858520508, -1.7267099618911743, -2.056183338165283, 0.6786172389984131, 0.5888851284980774, 1.9112868309020996], [-0.8757386803627014, 0.20156364142894745, -1.848432183265686, -0.12050655484199524, -0.7915371060371399, -0.2215944230556488, 0.16721054911613464, 0.5401701927185059], [-1.225999116897583, 0.20896051824092865, -1.5845825672149658, -2.0713956356048584, -2.6213042736053467, 0.760667622089386, 0.28915268182754517, 1.6974989175796509], [-1.6348543167114258, -0.5929978489875793, -0.09981407225131989, -1.7213062047958374, -0.3069390654563904, -1.0220375061035156, 0.8371104598045349, 1.0145009756088257]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 17: Astra

I’ll measure fixed texture batch 43.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_43.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7267125248908997, 2.368629217147827, -4.590010643005371, 2.551445484161377, -1.5879892110824585, 0.9861961007118225, -2.371351957321167, -1.2473925352096558], [0.7534450888633728, 1.357988953590393, -3.3930842876434326, 2.8434031009674072, -1.3416777849197388, -0.6742304563522339, -0.8863507509231567, -1.7701328992843628], [0.9778266549110413, 3.2379183769226074, -6.445375919342041, 4.263721942901611, -1.9315059185028076, 0.7207399010658264, -3.1780200004577637, -2.1953728199005127], [2.7684998512268066, -0.9728823900222778, -3.22192120552063, 1.4120572805404663, -4.040238857269287, -1.4041334390640259, 0.10424633324146271, -1.0802305936813354], [2.661881923675537, 0.10925191640853882, -3.694337844848633, 1.998936653137207, -4.330653190612793, -0.48683661222457886, -0.6935949921607971, -1.0845165252685547], [1.0657317638397217, 2.25114369392395, -4.584012031555176, 2.315229892730713, -1.8769203424453735, 1.173117995262146, -2.4880263805389404, -1.076019525527954], [0.9989610314369202, 2.489198684692383, -5.392527103424072, 4.564218044281006, -1.637164831161499, -0.7463511824607849, -1.815151572227478, -2.833709955215454], [0.4794681966304779, 2.0153698921203613, -4.213875770568848, 2.192512273788452, -0.8115518689155579, 0.8201570510864258, -2.1557626724243164, -0.9567936658859253], [-0.11046908050775528, 1.5874180793762207, -4.108619689941406, 1.6120094060897827, -0.9535331130027771, 0.7867224216461182, -1.4133003950119019, -0.3136809766292572], [1.106122612953186, 1.9065020084381104, -4.190708160400391, 3.284219264984131, -1.9658416509628296, -0.2236303985118866, -1.6729708909988403, -1.8944213390350342], [0.01168043166399002, 1.2424947023391724, -3.0668630599975586, 2.132741928100586, -0.49105870723724365, -0.32968252897262573, -0.9471496343612671, -1.1387484073638916], [4.393535614013672, -0.09542348235845566, -3.6552975177764893, 1.9851595163345337, -4.929081439971924, -0.9619818329811096, -1.232001543045044, -2.0460357666015625], [3.0636889934539795, 1.660569667816162, -4.925987720489502, 3.157945156097412, -4.1586079597473145, 0.06907262653112411, -2.2034358978271484, -2.1367881298065186], [0.9836681485176086, 0.9763597249984741, -2.496394157409668, 1.6746331453323364, -1.0544058084487915, -0.10106562077999115, -1.1501669883728027, -1.1127549409866333], [0.9221685528755188, 3.048227071762085, -5.941315174102783, 4.485758304595947, -1.87104332447052, 0.13704654574394226, -2.814216136932373, -2.4525303840637207], [0.49320343136787415, 1.9039268493652344, -4.080934047698975, 1.3909717798233032, -1.0974862575531006, 1.3086622953414917, -2.238996744155884, -0.5861020684242249]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 18: Astra

I’ll measure fixed texture batch 44.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_44.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.22248795628547668, 1.6290591955184937, -3.172323703765869, 0.8296923637390137, -1.4333516359329224, 1.3385957479476929, -1.6009091138839722, -0.21005120873451233], [0.2767934203147888, 1.9059274196624756, -3.9427971839904785, 2.1737146377563477, -1.0483156442642212, 0.6675477623939514, -1.7793142795562744, -0.9545214772224426], [-2.2553436756134033, -0.5543023347854614, -0.4689065217971802, -2.09191632270813, -0.025766437873244286, -0.8053798079490662, 0.9566326141357422, 1.39776611328125], [1.3997730016708374, -1.4504488706588745, -2.57702898979187, 0.5299784541130066, -3.5187878608703613, -1.492530345916748, 0.8091740012168884, -0.21485871076583862], [-1.9509589672088623, -0.25873973965644836, -2.0940260887145996, -1.6320037841796875, -1.678770899772644, 0.275483638048172, 0.7423565983772278, 2.042954444885254], [2.113262891769409, 0.5596174597740173, -2.73764705657959, 1.5978485345840454, -2.693046808242798, -0.21090716123580933, -1.0945000648498535, -1.1788136959075928], [-0.5190179944038391, 0.6803340911865234, -0.36731472611427307, -1.6657882928848267, -1.112510323524475, 0.44673335552215576, -0.5328595042228699, 0.5464462041854858], [1.5735222101211548, 0.39438411593437195, -2.599975824356079, 1.721732258796692, -1.9725598096847534, -0.5909649729728699, -0.6990305781364441, -1.2174290418624878], [-1.2421916723251343, 0.15481622517108917, -2.6329851150512695, -1.675329327583313, -1.105891466140747, 1.603508472442627, -0.12057828903198242, 1.2646081447601318], [-2.1207082271575928, 0.10868648439645767, -3.5364558696746826, -2.0009400844573975, -0.8066612482070923, 1.560376763343811, 0.1723911613225937, 1.863132119178772], [-2.596099376678467, -0.46044474840164185, -2.653815507888794, -3.593971014022827, -2.0492889881134033, 1.2453782558441162, 0.85395348072052, 2.832324743270874], [-0.2904846966266632, -0.18905974924564362, 1.6613081693649292, -2.440520763397217, -0.5822949409484863, -0.5899352431297302, -0.14589786529541016, -0.4568305015563965], [-2.02836537361145, -1.9433252811431885, 1.7136735916137695, -3.338984489440918, -0.3692668378353119, -2.2997069358825684, 2.1122026443481445, -0.0723995789885521], [-0.06316257268190384, 0.9237082600593567, 0.3421367406845093, -1.9351799488067627, 0.17737674713134766, -0.0821034386754036, -1.3609278202056885, -0.3834597170352936], [-1.4019851684570312, 1.0037351846694946, -3.9303336143493652, -0.9031009674072266, 0.10562121868133545, 1.66890549659729, -1.0946354866027832, 0.8242180347442627], [-0.9617666602134705, 0.2115040272474289, -0.6994333267211914, -1.3535534143447876, -0.5395481586456299, 0.3323509097099304, -0.04614895209670067, 0.6975240707397461]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 19: Astra

I’ll measure fixed batch 08.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.4821085929870605, -0.06773480772972107, -1.064142107963562, -2.5030603408813477, 1.284138798713684, -0.575638473033905, 0.3431340157985687, 1.3062330484390259], [-1.6048617362976074, 0.32665708661079407, -2.053719997406006, -0.761445939540863, 1.0702790021896362, -0.5036903619766235, -0.01262771338224411, 0.32751819491386414], [-1.2125400304794312, 0.6451929807662964, -1.2244259119033813, -1.4778127670288086, 1.468246340751648, -0.32157498598098755, -0.7258101105690002, 0.1018163189291954], [0.28799712657928467, 0.5602015256881714, -3.051198959350586, 1.4055217504501343, -0.8083937168121338, -0.4385826885700226, -0.4817640483379364, -0.7633693814277649], [-5.1369948387146, -1.8887423276901245, 3.208106279373169, -6.939094066619873, 1.7439396381378174, -3.4770936965942383, 2.3331799507141113, 1.5682874917984009], [1.2480446100234985, 0.45783674716949463, -3.2396106719970703, 1.9865702390670776, -2.1476168632507324, -0.5830858945846558, -0.540047824382782, -1.0562355518341064], [-2.6997458934783936, -0.7484868764877319, -1.1462149620056152, -2.638263463973999, -0.6958611011505127, -0.23398151993751526, 1.1549510955810547, 2.2210824489593506], [-2.398571252822876, -0.1291465014219284, -1.554511308670044, -2.055997371673584, 0.9990677833557129, -0.3468891680240631, 0.40044480562210083, 1.323431372642517], [1.0198652744293213, 2.2100000381469727, -4.839112281799316, 1.0107076168060303, -2.7595338821411133, 2.3265373706817627, -2.421309232711792, -0.3393672704696655], [0.9359423518180847, 2.0953598022460938, -4.402738094329834, 2.465733528137207, -2.4138567447662354, 0.66255122423172, -1.8487833738327026, -0.9834534525871277], [-0.6797664761543274, 0.7955373525619507, -2.4187307357788086, -2.4529359340667725, -3.0422523021698, 1.8926705121994019, -0.5469149351119995, 1.5731195211410522], [1.1808618307113647, 0.08569009602069855, -3.485215663909912, 1.3009268045425415, -3.622790813446045, -0.4373319745063782, -0.14018294215202332, -0.13228261470794678], [-0.33387893438339233, -0.3666301667690277, 1.3351523876190186, -2.240431070327759, -0.9264078736305237, -0.6914246678352356, 0.17639963328838348, -0.20059853792190552], [2.0565013885498047, 1.7637253999710083, -4.7289958000183105, 2.6352081298828125, -3.456892490386963, 0.4498014748096466, -1.9528859853744507, -1.365604043006897], [-0.42902836203575134, 0.5052692890167236, -1.3676743507385254, -1.0197703838348389, -2.103266954421997, 0.6027198433876038, -0.19983355700969696, 0.8438737392425537], [-1.3848282098770142, 0.11144300550222397, -2.7641360759735107, -1.4556182622909546, -2.2255876064300537, 0.8661890625953674, 0.455244779586792, 1.8341044187545776]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 20: Astra

I’ll measure fixed batch 09.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.34107083082199097, 1.3071168661117554, -3.7853429317474365, 0.512749969959259, -1.5663793087005615, 1.2362217903137207, -0.8683276772499084, 0.36064422130584717], [-0.7795541286468506, 1.1337541341781616, -3.3503551483154297, 0.6442236304283142, -0.9965069890022278, 0.5156208276748657, -0.5570129156112671, 0.3493051528930664], [-1.468778371810913, 0.3849099278450012, -2.822330951690674, -1.0887880325317383, -1.13128662109375, 0.9742777943611145, 0.1138218492269516, 1.3958545923233032], [-0.10086297988891602, 1.5546659231185913, -3.7338125705718994, 1.531090497970581, -1.418755054473877, 0.5309152007102966, -1.0717270374298096, -0.21203720569610596], [-2.727480411529541, -1.2939001321792603, 0.7392246127128601, -3.002222776412964, -0.15518620610237122, -1.6031793355941772, 1.7913950681686401, 1.114551305770874], [0.0997072234749794, 1.5741262435913086, -3.913654327392578, 1.670132040977478, -1.4371298551559448, 0.5590510368347168, -1.1899876594543457, -0.3155723512172699], [0.009197995066642761, 1.8356772661209106, -4.433887958526611, 1.4442692995071411, -1.0970345735549927, 1.3265657424926758, -1.6268560886383057, -0.32185637950897217], [-0.6549578905105591, 1.132116436958313, -3.6862876415252686, 0.6610012650489807, -1.1314592361450195, 0.7907363176345825, -0.6063467860221863, 0.37478476762771606], [-2.816314458847046, -1.1783727407455444, -0.4820050597190857, -3.070950508117676, -1.158435344696045, -0.8234986662864685, 1.5115187168121338, 2.4443092346191406], [-1.8557655811309814, -0.9754316210746765, -0.8444678783416748, -1.9286749362945557, -1.2844619750976562, -0.7783687114715576, 1.2068463563919067, 1.6963675022125244], [-3.7751030921936035, -1.334067463874817, 0.05793188512325287, -4.493717670440674, -0.9119636416435242, -1.1073200702667236, 1.7925702333450317, 3.1291117668151855], [-1.6767219305038452, -1.907645344734192, -1.221368670463562, -1.7414284944534302, -2.0781972408294678, -1.8245333433151245, 1.8314716815948486, 1.3461211919784546], [-2.8351211547851562, -1.1736867427825928, 4.0377092361450195, -5.930135726928711, 1.69989812374115, -3.137268304824829, 1.1952345371246338, -0.30048683285713196], [0.3836421072483063, 0.32397082448005676, -2.5171806812286377, 0.3519032299518585, -1.840755581855774, 0.16545376181602478, -0.31958383321762085, 0.215302973985672], [-3.244873285293579, -1.4350240230560303, -0.19204077124595642, -3.669528007507324, -1.2305773496627808, -1.0992486476898193, 1.780752420425415, 2.7382326126098633], [-2.8448407649993896, -1.1584999561309814, -1.2360626459121704, -2.8876919746398926, -1.4410197734832764, -0.527863085269928, 1.588957667350769, 2.6715714931488037]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 21: Astra

I’ll measure fixed batch 10.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.376102924346924, -0.41472509503364563, -0.1437620222568512, -2.578474998474121, 1.428879737854004, -1.639419436454773, 0.92479008436203, 0.6763862371444702], [-1.2433037757873535, 0.16520638763904572, -1.4128860235214233, -0.8785457015037537, 1.488000750541687, -1.3515437841415405, 0.23822729289531708, -0.4359123706817627], [-2.7978713512420654, -0.3526817262172699, -0.14773845672607422, -3.029827356338501, 1.6504381895065308, -1.413256287574768, 0.8288477063179016, 1.0562760829925537], [-1.7578445672988892, 0.03207162022590637, -1.162028193473816, -1.5831232070922852, 1.8474115133285522, -1.4568829536437988, 0.4083693027496338, -0.12638439238071442], [-3.1472740173339844, -0.22638267278671265, 1.2674968242645264, -4.186276435852051, 2.069732904434204, -1.874671459197998, 0.6818071007728577, 0.8666104078292847], [-1.5892218351364136, -0.0016570258885622025, -1.0953211784362793, -1.3562079668045044, 1.6367307901382446, -1.516234040260315, 0.47076570987701416, -0.25226446986198425], [-2.8420567512512207, -0.6368670463562012, -0.27730855345726013, -2.8294546604156494, 1.2803664207458496, -1.5752534866333008, 1.1666737794876099, 1.0811864137649536], [-2.233630657196045, -0.01970025897026062, -0.5413876175880432, -2.430863618850708, 1.5335773229599, -0.9502018690109253, 0.3591920733451843, 0.8313287496566772], [0.1719675362110138, 1.2716797590255737, -3.52860426902771, -0.43033015727996826, -2.4741945266723633, 2.0473244190216064, -1.310206651687622, 0.5037704110145569], [0.7166198492050171, 1.8573452234268188, -4.244118690490723, 0.9910096526145935, -2.270059585571289, 1.8675310611724854, -2.176793098449707, -0.326530784368515], [-1.017383098602295, 0.5936229228973389, -2.9167346954345703, -1.5358763933181763, -1.2209651470184326, 2.0027291774749756, -0.6133493781089783, 1.0522780418395996], [0.5224718451499939, 0.8762738108634949, -3.334641933441162, 1.0393708944320679, -2.550337076187134, 0.6064110398292542, -0.8386231660842896, 0.07558722048997879], [-2.105138063430786, -0.9288173317909241, 3.1585612297058105, -4.755758285522461, 0.3855619728565216, -1.8641587495803833, 0.9715496301651001, 0.041296496987342834], [0.32262957096099854, 1.6370400190353394, -3.402803421020508, 0.7716003060340881, -1.9353550672531128, 1.4181193113327026, -1.669994592666626, -0.1262522041797638], [-2.523792028427124, -0.2556225061416626, -1.2973732948303223, -3.283794403076172, -1.1818785667419434, 0.39379850029945374, 0.7943087816238403, 2.3374998569488525], [-1.7981126308441162, 0.1348107010126114, -2.768340826034546, -2.2678027153015137, -1.6799532175064087, 1.4551079273223877, 0.1735871285200119, 1.9902948141098022]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 22: Astra

I’ll measure fixed batch 11.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.7959442138671875, -0.543057918548584, -0.6413161754608154, -2.1310276985168457, -1.5609172582626343, -0.3198733627796173, 0.9421799778938293, 1.783945918083191], [-1.9869588613510132, -0.9203149080276489, -0.4632132947444916, -1.9414925575256348, -1.0824556350708008, -0.9695566892623901, 1.2336913347244263, 1.55161714553833], [-3.08180832862854, -1.2279046773910522, 0.0681055411696434, -3.6402077674865723, -1.1147148609161377, -1.08335542678833, 1.596717119216919, 2.56386137008667], [-0.9619306325912476, -1.0719640254974365, -1.397131085395813, -0.7501112818717957, -1.7467485666275024, -1.3214695453643799, 1.1553988456726074, 0.719793975353241], [-4.055784225463867, -1.6165292263031006, 5.284212589263916, -7.77288818359375, 2.6881184577941895, -4.22597599029541, 1.791826844215393, -0.32939639687538147], [-0.17467522621154785, -0.12663759291172028, -1.990200400352478, 0.11941246688365936, -1.9053696393966675, -0.472788542509079, 0.3252066671848297, 0.44029319286346436], [-2.453584671020508, -1.0902531147003174, -0.2639434337615967, -2.668125867843628, -1.0957775115966797, -0.9092338681221008, 1.3607522249221802, 2.0197856426239014], [-2.419680118560791, -1.2335484027862549, -0.8011783361434937, -2.6031906604766846, -1.6332154273986816, -0.6918224096298218, 1.4807862043380737, 2.3310282230377197], [0.9990996718406677, 2.7842164039611816, -5.960775375366211, 3.999488115310669, -2.2583305835723877, 0.2009565830230713, -2.036445140838623, -2.275662899017334], [0.9741365313529968, 3.4427497386932373, -7.115147590637207, 4.7848219871521, -2.2941224575042725, 0.3541558086872101, -2.7421741485595703, -2.517733097076416], [0.507244348526001, 1.9679582118988037, -4.373828411102295, 2.7708799839019775, -1.4768717288970947, 0.19929662346839905, -1.3526748418807983, -1.670030117034912], [1.114424467086792, 3.2425289154052734, -6.595589637756348, 4.90922212600708, -2.521716594696045, -0.16120657324790955, -2.3479673862457275, -2.678107976913452], [-0.7555795311927795, -0.6081834435462952, -0.10683559626340866, -0.3056565523147583, 0.2248488813638687, -1.9599246978759766, 1.7303977012634277, -1.6351717710494995], [1.031712293624878, 3.0743308067321777, -6.556495189666748, 4.281197547912598, -2.2600386142730713, 0.38667136430740356, -2.4295246601104736, -2.2506227493286133], [0.20524540543556213, 2.3361992835998535, -5.3333024978637695, 2.6499738693237305, -1.111140489578247, 0.9964188933372498, -2.0195751190185547, -1.3099337816238403], [0.7352403402328491, 2.6141672134399414, -5.706135272979736, 4.030643463134766, -1.6695705652236938, -0.05360925942659378, -1.852384328842163, -2.223705530166626]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 23: Astra

I’ll measure fixed batch 12.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6803150177001953, -0.683987557888031, -0.5245025753974915, -1.5069611072540283, -0.5875778198242188, -1.0597609281539917, 1.052665114402771, 1.078409194946289], [-0.8607546091079712, -0.4745883047580719, -1.6085845232009888, 0.024330882355570793, -0.7489696145057678, -1.3783870935440063, 0.979385256767273, -0.029967710375785828], [-3.292450428009033, -1.0208865404129028, 0.44770509004592896, -3.8317694664001465, 0.387217253446579, -1.5622977018356323, 1.4261119365692139, 2.0631632804870605], [-1.0469119548797607, -0.07734905928373337, -1.534879446029663, -0.5680530071258545, 0.33041730523109436, -0.9961882829666138, 0.41221514344215393, 0.06532073765993118], [-4.49954891204834, -1.8736796379089355, 3.848431348800659, -6.67418909072876, 2.1482861042022705, -3.803901433944702, 2.301297664642334, 0.5990126729011536], [0.3364921808242798, -0.8061243891716003, -2.1931827068328857, 0.6616057753562927, -2.025752067565918, -1.4654799699783325, 0.8435602188110352, -0.38803330063819885], [-2.360877275466919, -1.386077880859375, -0.4034649729728699, -2.6074411869049072, -1.5750902891159058, -0.7847177386283875, 1.52550208568573, 2.0438642501831055], [-3.3577382564544678, -1.4257450103759766, -0.30934450030326843, -3.4348108768463135, -0.6426613330841064, -1.170540690422058, 1.7970986366271973, 2.5084776878356934], [-2.0815775394439697, -0.956693172454834, -0.11355896294116974, -2.1220152378082275, -0.6316207647323608, -1.2062370777130127, 1.2182528972625732, 1.4352930784225464], [-0.7878820300102234, -0.4784160852432251, -0.9286289811134338, -0.4050179123878479, -0.712895393371582, -1.1006323099136353, 0.7477773427963257, 0.19698873162269592], [-2.804708242416382, -1.0572421550750732, 0.36654090881347656, -3.082254648208618, -0.026236478239297867, -1.348429799079895, 1.37753164768219, 1.780348300933838], [-1.7039241790771484, -0.8496381044387817, -0.15223638713359833, -1.651238203048706, -0.08288194239139557, -1.5066709518432617, 1.179811716079712, 0.6941660046577454], [-1.9010369777679443, -0.3547218143939972, 2.4297432899475098, -3.943058490753174, 0.8534127473831177, -1.7274420261383057, 0.44540441036224365, 0.10686185210943222], [-0.8793462514877319, -0.19181182980537415, -0.050366081297397614, -1.0150657892227173, -0.018187422305345535, -0.9658599495887756, 0.43034887313842773, 0.25674688816070557], [-1.8698076009750366, -0.7169119715690613, -0.0033511798828840256, -1.9419037103652954, -0.4194284677505493, -1.0375969409942627, 0.9964327812194824, 1.2583140134811401], [-1.4094051122665405, -0.44948652386665344, -0.19963659346103668, -1.4324952363967896, -0.4064576029777527, -0.7919628024101257, 0.6999849677085876, 0.9221079349517822]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 24: Astra

I’ll measure fixed batch 13.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5051985383033752, 1.2847800254821777, -3.3384480476379395, 1.3438724279403687, -1.7866936922073364, 0.7589461803436279, -1.1960852146148682, -0.34440240263938904], [1.0106502771377563, 0.588146448135376, -3.204589366912842, 1.8607920408248901, -2.4966115951538086, -0.39451929926872253, -0.5451993942260742, -0.7037538886070251], [-0.0937132015824318, 0.4793720841407776, -1.7134742736816406, 0.2768574655056, -1.2083405256271362, 0.5103979110717773, -0.374724417924881, 0.09099764376878738], [1.4608592987060547, -1.0308839082717896, -2.9887073040008545, 1.031141757965088, -3.6184864044189453, -1.237565517425537, 0.4786642789840698, -0.2244585156440735], [-2.1538989543914795, -1.06698739528656, 2.2517757415771484, -3.5086467266082764, 0.7664734125137329, -2.16023588180542, 1.353111982345581, -0.04173445701599121], [1.4558316469192505, 0.30362585186958313, -2.7451395988464355, 1.4175419807434082, -2.6797242164611816, -0.2278256118297577, -0.6454921960830688, -0.6357660293579102], [-1.7422685623168945, -0.6194167733192444, -0.9004010558128357, -1.5539934635162354, -0.7026045918464661, -0.5434088706970215, 0.9335278272628784, 1.323569893836975], [-1.4985549449920654, -0.7647238373756409, -1.329370141029358, -1.1507594585418701, -1.286032795906067, -0.5696289539337158, 1.0180764198303223, 1.3703932762145996], [-1.5891244411468506, -0.395031601190567, -1.3500946760177612, -1.545644760131836, -1.5617133378982544, -0.10785061120986938, 0.8493609428405762, 1.614919662475586], [-1.2129484415054321, -0.7328197360038757, -0.9170587658882141, -1.0255451202392578, -1.2589796781539917, -0.9977196455001831, 0.982340931892395, 0.9417487382888794], [-2.943467140197754, -1.3317055702209473, 0.013301772996783257, -3.1469614505767822, -0.7524904608726501, -1.4000463485717773, 1.6202555894851685, 2.1650121212005615], [-1.2821708917617798, -0.860363781452179, -1.0691030025482178, -1.0960237979888916, -1.4261480569839478, -1.057285189628601, 1.0951896905899048, 1.0532341003417969], [-4.731828212738037, -1.8058650493621826, 5.339669704437256, -8.302224159240723, 3.027609348297119, -4.626772403717041, 2.141012668609619, 0.03596312552690506], [0.04997759312391281, -0.15076424181461334, -1.922151803970337, 0.3115153908729553, -1.9072240591049194, -0.6558558344841003, 0.29750320315361023, 0.19396328926086426], [-0.0575249120593071, 1.1825534105300903, -2.6262521743774414, 0.33771613240242004, -1.2182848453521729, 0.8898491263389587, -1.0030943155288696, 0.10291808098554611], [-2.000664234161377, -0.6759569048881531, -1.0408848524093628, -1.8318053483963013, -1.087290644645691, -0.4621504545211792, 1.058842420578003, 1.7207969427108765]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 25: Astra

I’ll measure fixed batch 14.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.2721025943756104, -0.804097056388855, -0.25664451718330383, -2.2162036895751953, 0.2513524889945984, -1.4393278360366821, 1.202186107635498, 1.1516145467758179], [-2.137971878051758, -0.6237151026725769, -0.380562961101532, -2.064614772796631, 0.44545066356658936, -1.3114242553710938, 1.0318655967712402, 1.0222736597061157], [-2.085456609725952, -0.25630074739456177, -0.2909892201423645, -2.2757906913757324, 0.38232913613319397, -0.7871487140655518, 0.6565539240837097, 1.267054796218872], [-1.4624924659729004, -0.507515549659729, -1.2138888835906982, -0.8906537890434265, 0.05033097043633461, -1.2947009801864624, 0.9700350761413574, 0.35957634449005127], [-5.363383769989014, -1.8854689598083496, 4.586372375488281, -8.229793548583984, 2.82437801361084, -4.350844383239746, 2.3498597145080566, 0.9151138663291931], [-2.2361512184143066, -0.39445894956588745, -0.4507770240306854, -2.2507970333099365, -0.023602718487381935, -0.7549611330032349, 0.8785240054130554, 1.5118283033370972], [-3.0722615718841553, -0.752509593963623, -0.9955061674118042, -3.4977121353149414, -0.8394798040390015, -0.043920233845710754, 1.2294553518295288, 2.506356716156006], [-2.365940570831299, -0.20243211090564728, -1.0341705083847046, -2.2739064693450928, 0.3433836102485657, -0.4205310642719269, 0.6232917904853821, 1.5947840213775635], [0.20196372270584106, 0.6682338714599609, -2.701653480529785, 0.08591406792402267, -2.8504931926727295, 0.894822895526886, -0.41813749074935913, 0.5911622047424316], [0.7713068127632141, 0.6628100872039795, -2.8755569458007812, 1.0548217296600342, -2.7442915439605713, 0.2593986690044403, -0.5610217452049255, -0.0814124345779419], [-1.3619859218597412, -0.3372718393802643, -1.4558625221252441, -1.763422966003418, -2.1652233600616455, 0.25814712047576904, 0.7827289700508118, 1.7275140285491943], [0.673820972442627, 0.11274268478155136, -2.935812473297119, 1.1674416065216064, -2.709695339202881, -0.4069291651248932, -0.08461093157529831, -0.10698927938938141], [0.7357310652732849, -0.1707555055618286, 1.0399529933929443, -1.8404422998428345, -1.9022048711776733, -0.31694820523262024, -0.3358754515647888, -0.6758636236190796], [1.382498025894165, 1.0774619579315186, -3.523291826248169, 1.6919792890548706, -2.858118772506714, 0.3685542345046997, -1.1593637466430664, -0.6451029181480408], [-1.042840838432312, -0.17656753957271576, -1.4071978330612183, -1.0065555572509766, -1.8499621152877808, -0.05134676396846771, 0.6075016856193542, 1.2858067750930786], [0.37523168325424194, 0.6722409725189209, -3.0648107528686523, 0.4387524425983429, -2.627148151397705, 0.9222156405448914, -0.5613737106323242, 0.4467804431915283]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 26: Astra

I’ll measure fixed batch 15.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.19817566871643066, 1.1708121299743652, -4.571284294128418, 0.11216912418603897, -2.9822580814361572, 2.231654167175293, -1.0750292539596558, 0.5056772232055664], [0.8209306597709656, 2.0140669345855713, -5.592408180236816, 1.8214057683944702, -2.783371925354004, 1.7922860383987427, -1.8756834268569946, -0.5304291248321533], [-0.2753492593765259, -0.31657350063323975, -2.7349250316619873, -0.4471118450164795, -2.3293426036834717, 0.9926431775093079, 0.34850791096687317, 0.6648315191268921], [0.6874690055847168, 1.495930790901184, -4.834054470062256, 1.1460685729980469, -2.7601048946380615, 1.8435215950012207, -1.4536020755767822, -0.21992018818855286], [-1.350809097290039, -1.348507285118103, 0.14167870581150055, -1.7519439458847046, -0.4782256484031677, -1.312474012374878, 1.8734067678451538, -0.3918340802192688], [0.9695723652839661, 2.0492286682128906, -5.636490821838379, 1.6751210689544678, -2.966857671737671, 2.0194568634033203, -2.034165620803833, -0.5430094003677368], [0.32263922691345215, 1.5953420400619507, -5.201064586639404, 0.697917103767395, -2.2965588569641113, 2.3722026348114014, -1.700581669807434, 0.04816587269306183], [0.6162645220756531, 1.4595448970794678, -4.859466075897217, 1.209700345993042, -2.6354331970214844, 1.7574996948242188, -1.3618768453598022, -0.2527829110622406], [-0.043419308960437775, 2.079421281814575, -4.783530235290527, 0.7689774632453918, -1.229979157447815, 2.221451997756958, -2.3024680614471436, -0.09823765605688095], [0.3949948251247406, 3.0935447216033936, -6.391700267791748, 3.0086965560913086, -1.3450582027435303, 1.4524685144424438, -3.121678352355957, -1.237073302268982], [-0.7249497175216675, 0.9625645875930786, -3.676347255706787, 0.5394254326820374, -0.17759443819522858, 1.0980051755905151, -0.8728762269020081, -0.03302183374762535], [0.5036052465438843, 1.8592301607131958, -4.234917640686035, 2.40337872505188, -2.0390841960906982, 0.31972426176071167, -1.4702304601669312, -0.8099063038825989], [-2.548464298248291, -1.2088507413864136, 1.8737705945968628, -3.210033893585205, 0.8292735815048218, -2.3960769176483154, 1.8191518783569336, -0.0588102787733078], [1.4177314043045044, 3.208601236343384, -6.199107646942139, 3.8241190910339355, -2.615898847579956, 1.0054843425750732, -3.229081392288208, -1.886031985282898], [-0.6885226368904114, 1.3647499084472656, -2.5772805213928223, -0.38112446665763855, -0.7037182450294495, 1.151634693145752, -1.3040225505828857, 0.39374861121177673], [-1.0511245727539062, 1.2277686595916748, -3.3423569202423096, 0.07486999779939651, -0.6738473773002625, 0.9845477938652039, -0.8661508560180664, 0.6139030456542969]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 27: Astra

I’ll measure fixed batch 16.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.7294083833694458, -0.600605309009552, 0.16955718398094177, -1.9870227575302124, 0.3367280066013336, -1.3408350944519043, 0.9006608724594116, 0.7700217366218567], [-1.460344910621643, -0.4858771860599518, -0.1816573441028595, -1.484300971031189, 0.4791558086872101, -1.5177841186523438, 0.8798945546150208, 0.25095024704933167], [-2.8253157138824463, -0.5843650698661804, 0.991254448890686, -3.8074252605438232, 1.1819911003112793, -1.6432867050170898, 0.9582735300064087, 1.2901707887649536], [0.44728562235832214, -0.1267131268978119, -1.7971491813659668, 0.9471958875656128, -1.1758984327316284, -1.12454354763031, 0.2412080019712448, -0.7701741456985474], [-2.7482378482818604, -0.5544036030769348, 1.3927241563796997, -3.69838285446167, 1.0483932495117188, -1.5913527011871338, 0.9829769134521484, 0.978168249130249], [0.16448193788528442, -0.3310492932796478, -1.4027740955352783, 0.5103636980056763, -0.9211180806159973, -1.3584574460983276, 0.49140048027038574, -0.7014500498771667], [-2.6222684383392334, -0.8172206878662109, -0.06937390565872192, -2.587841033935547, 0.040014851838350296, -1.0082144737243652, 1.23685622215271, 1.6011199951171875], [-1.7804144620895386, -0.582758903503418, -0.28825804591178894, -1.8079365491867065, 0.2762508690357208, -1.1410932540893555, 0.9016106128692627, 0.8086374402046204], [-1.8531341552734375, -0.8745599389076233, -0.3459530770778656, -1.8509081602096558, -1.112422227859497, -0.9532372951507568, 1.1781318187713623, 1.4746323823928833], [-0.42978164553642273, -0.3408105969429016, -1.2780698537826538, 0.015792690217494965, -1.1948556900024414, -1.0022739171981812, 0.6352445483207703, 0.10867258161306381], [-3.0883982181549072, -1.1405127048492432, 0.5764397382736206, -3.797757625579834, -0.3697291612625122, -1.2654786109924316, 1.501676321029663, 2.1973838806152344], [0.8407557010650635, 0.07317818701267242, -2.9585180282592773, 1.5614993572235107, -2.5364012718200684, -0.7402374744415283, -0.020590603351593018, -0.5213114023208618], [-2.6063694953918457, -0.9955841898918152, 3.6380867958068848, -5.335618019104004, 1.707901120185852, -2.877577781677246, 1.1215243339538574, -0.35362985730171204], [0.441802054643631, -0.3447451889514923, -2.1873931884765625, 0.8498661518096924, -2.0961384773254395, -0.97800213098526, 0.3948797881603241, -0.2534157335758209], [-2.9530396461486816, -1.169672966003418, 0.3551841676235199, -3.360243558883667, -0.34585633873939514, -1.3497326374053955, 1.5208184719085693, 2.076629638671875], [-1.7316813468933105, -0.8662539124488831, -0.8920139074325562, -1.6097499132156372, -1.3073385953903198, -0.6080281734466553, 1.1404021978378296, 1.5858856439590454]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 28: Astra

I’ll measure fixed batch 17.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.2501468658447266, -1.513107419013977, 0.02117292396724224, -3.4284791946411133, -0.5422108173370361, -1.5098727941513062, 1.797340750694275, 2.3510923385620117], [-3.0474960803985596, -1.7262487411499023, 0.08560627698898315, -3.2086870670318604, -0.30479034781455994, -1.9679793119430542, 1.9532334804534912, 1.8199139833450317], [-3.867708921432495, -1.7306270599365234, 0.5498188734054565, -4.331541538238525, -0.09107232093811035, -2.026700973510742, 2.022101640701294, 2.539098024368286], [-2.8021767139434814, -1.951600193977356, -0.20128726959228516, -2.779945135116577, -0.5374953150749207, -2.429708242416382, 2.2203898429870605, 1.276718020439148], [-4.864437103271484, -1.8277114629745483, 5.186519622802734, -8.2709379196167, 3.154163360595703, -4.604159355163574, 2.1250529289245605, 0.1677597463130951], [-1.6905261278152466, -1.292686104774475, -0.8798449635505676, -1.5192304849624634, -1.0151640176773071, -1.5136574506759644, 1.4813395738601685, 1.0062283277511597], [-3.310167074203491, -1.5977832078933716, 0.2624852657318115, -3.5035181045532227, -0.32433220744132996, -1.7773103713989258, 1.8657376766204834, 2.1852316856384277], [-3.245615243911743, -1.2446635961532593, -0.671314001083374, -3.2556040287017822, -0.32203614711761475, -1.0718525648117065, 1.622971534729004, 2.403691053390503], [1.1354091167449951, 0.8836507201194763, -3.2619919776916504, 1.863171100616455, -2.5050570964813232, -0.1262212097644806, -0.8623557686805725, -0.8153809309005737], [1.3526667356491089, -0.7494734525680542, -3.020369052886963, 1.1423072814941406, -3.5364065170288086, -1.1371039152145386, 0.37763503193855286, -0.2486705482006073], [-1.281064748764038, -1.5695585012435913, -1.3334695100784302, -0.9600668549537659, -2.0711381435394287, -1.8010547161102295, 1.6519242525100708, 0.8249756693840027], [1.4313111305236816, -0.7677261233329773, -2.8884437084198, 1.1343134641647339, -3.4311511516571045, -1.1456741094589233, 0.3177824318408966, -0.3079826235771179], [-1.8527967929840088, -0.9665517210960388, 2.4929065704345703, -3.5671472549438477, 1.2228037118911743, -2.530120849609375, 1.2902989387512207, -0.6489938497543335], [0.2919045090675354, 1.7660982608795166, -3.959181785583496, 2.0302460193634033, -1.1834213733673096, 0.5728451013565063, -1.5754907131195068, -0.7489839792251587], [-1.7058979272842407, -0.221380814909935, -1.0462567806243896, -1.077965497970581, -0.10234931111335754, -0.6988649964332581, 0.7599109411239624, 0.7746202945709229], [0.3013073205947876, 0.9117951989173889, -3.04482102394104, 1.688517451286316, -1.482987403869629, -0.1573309749364853, -0.61335289478302, -0.5792998671531677]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 29: Astra

I’ll measure fixed batch 18.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.5173920392990112, -0.18350262939929962, -0.061219409108161926, -1.6781162023544312, -0.07034550607204437, -0.724010169506073, 0.5500311851501465, 0.9581454992294312], [-1.4106062650680542, -0.20772361755371094, -0.04926881194114685, -1.5294607877731323, 0.4155077636241913, -1.048516035079956, 0.5648677945137024, 0.5350919961929321], [0.6134418249130249, 0.8505478501319885, -0.14218419790267944, -0.7649503946304321, -0.313006728887558, -0.04723507538437843, -1.2773418426513672, -0.6721453070640564], [-1.5778985023498535, -0.44382819533348083, -0.06545578688383102, -1.6626571416854858, 0.40279820561408997, -1.2620099782943726, 0.7956703305244446, 0.5820056796073914], [-4.138324737548828, -1.2149182558059692, 3.7155654430389404, -6.660985946655273, 2.0486390590667725, -3.2593557834625244, 1.571842908859253, 0.7930868268013], [-0.4267734885215759, 0.15352028608322144, -0.7348639369010925, -0.41202422976493835, 0.25716260075569153, -0.9065178632736206, 0.009296778589487076, -0.292669415473938], [-0.6248263120651245, 0.4491064250469208, 0.023583682253956795, -1.3074827194213867, 0.411419540643692, -0.4934699833393097, -0.36807721853256226, 0.057906024158000946], [-1.7117265462875366, -0.059726227074861526, -0.1344727873802185, -2.054999828338623, 0.47360771894454956, -0.62949138879776, 0.3547050952911377, 0.9471733570098877], [-0.7828376889228821, 0.816307783126831, -3.0207455158233643, -1.1247106790542603, -2.15460467338562, 1.5995479822158813, -0.4851493835449219, 1.2232081890106201], [-1.1201481819152832, -0.25679534673690796, -1.477657675743103, -0.8418521881103516, -1.8265050649642944, -0.39402085542678833, 0.62652188539505, 1.223979115486145], [-2.593916893005371, -0.8814830780029297, -0.7991374731063843, -3.1075334548950195, -1.7696589231491089, -0.3360578417778015, 1.3332955837249756, 2.5656778812408447], [-0.8191486597061157, -1.1492390632629395, -1.8585054874420166, -0.648858368396759, -2.5435683727264404, -1.2488459348678589, 1.1561121940612793, 0.9840506315231323], [-3.100461483001709, -1.469449758529663, 3.4274797439575195, -5.409782886505127, 1.319490909576416, -3.045546531677246, 1.6374070644378662, 0.16150769591331482], [0.9380252957344055, 0.959346354007721, -3.67026424407959, 1.0451213121414185, -2.7587571144104004, 0.8429756760597229, -1.0413835048675537, 0.021961279213428497], [-2.4283459186553955, -0.6766176223754883, -0.776717483997345, -2.59230899810791, -1.1763654947280884, -0.3646242916584015, 1.099349856376648, 2.136138916015625], [-1.5546520948410034, -0.09261909872293472, -2.1094658374786377, -1.395849585533142, -1.5605050325393677, 0.3964981138706207, 0.5291088223457336, 1.6909433603286743]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 30: Astra

I’ll measure fixed batch 19.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.11554869264364243, 1.3005099296569824, -3.7804579734802246, 0.6007305979728699, -2.169896125793457, 1.4674261808395386, -1.0131877660751343, 0.17098179459571838], [0.38541093468666077, 2.2062175273895264, -4.969015121459961, 1.8684821128845215, -1.7670694589614868, 1.4257107973098755, -1.9583816528320312, -0.5513414740562439], [-1.0715534687042236, 0.11887793987989426, -2.4652013778686523, -1.1112323999404907, -1.2092143297195435, 1.2134300470352173, 0.07499228417873383, 1.053040862083435], [0.22503027319908142, 1.9259989261627197, -4.527166366577148, 2.047055721282959, -1.646924376487732, 0.8117578625679016, -1.486668586730957, -0.5339668393135071], [-2.2279601097106934, -1.1127030849456787, 0.4141872525215149, -2.473322629928589, -0.2637585401535034, -1.2161939144134521, 1.6256409883499146, 0.7875840663909912], [0.20541712641716003, 1.9646954536437988, -4.5082316398620605, 1.7417478561401367, -1.4304633140563965, 1.1913622617721558, -1.6934689283370972, -0.4636988341808319], [-2.185606002807617, 0.07355108857154846, -2.6512913703918457, -2.144792079925537, -0.9514524936676025, 1.0918643474578857, 0.40488967299461365, 1.944301724433899], [-0.431474506855011, 1.0656362771987915, -3.926624059677124, 0.5326075553894043, -1.330099105834961, 1.2669389247894287, -0.7947956323623657, 0.3300737142562866], [-1.2878557443618774, 0.21237531304359436, -1.9940129518508911, -1.722058653831482, -1.7153854370117188, 0.9390290379524231, 0.11036080121994019, 1.4523224830627441], [-0.942032516002655, -0.20961059629917145, -1.493789553642273, -1.092013955116272, -1.7961902618408203, 0.07028075307607651, 0.45079606771469116, 1.208614706993103], [-2.495002269744873, -0.8595269322395325, -0.6335411667823792, -3.4728617668151855, -1.762416958808899, -0.05045958608388901, 1.2487224340438843, 2.5164198875427246], [-1.2634583711624146, -1.1479965448379517, -1.3175638914108276, -1.3732612133026123, -2.1511406898498535, -0.8435126543045044, 1.2297941446304321, 1.478582739830017], [-4.2384796142578125, -1.8838684558868408, 4.49749231338501, -7.053499221801758, 2.399430990219116, -3.962021827697754, 2.1590423583984375, 0.002241663634777069], [0.7850293517112732, 0.7908300757408142, -3.8592662811279297, 0.46017834544181824, -2.8653526306152344, 1.3678338527679443, -0.956796407699585, 0.3567591905593872], [-1.651303768157959, -0.2375943809747696, -1.3788686990737915, -1.9603257179260254, -1.4091864824295044, 0.3178935945034027, 0.6331847906112671, 1.6220661401748657], [-1.9900175333023071, -0.3349950611591339, -2.521859884262085, -2.125591993331909, -1.6915205717086792, 0.7928189635276794, 0.7387629747390747, 2.130457878112793]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 31: Astra

I’ll measure fixed batch 20.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.45648455619812, -1.1599700450897217, 0.140871062874794, -2.505577802658081, -0.06508639454841614, -1.7646592855453491, 1.5254112482070923, 1.27024507522583], [-0.2371680736541748, -0.2204200178384781, -1.9434648752212524, 0.5534483790397644, -1.3662137985229492, -0.984952986240387, 0.5439997911453247, -0.16605538129806519], [-1.506582260131836, -0.28705424070358276, -1.9234049320220947, -2.010833263397217, -1.6548587083816528, 0.7693376541137695, 0.4909907579421997, 1.5463886260986328], [-0.7045830488204956, -0.4159596264362335, -1.7548949718475342, 0.21259638667106628, -0.8983835577964783, -1.3488515615463257, 0.8570966124534607, -0.12335038930177689], [-2.7209115028381348, -0.5826164484024048, 0.7333287000656128, -3.6255836486816406, 0.19335779547691345, -1.0591254234313965, 1.008621096611023, 1.5296037197113037], [0.087452732026577, -0.48813557624816895, -2.0379748344421387, 0.8327222466468811, -1.522222638130188, -1.5302207469940186, 0.7596388459205627, -0.60079026222229], [-1.9295861721038818, -0.7718359231948853, -0.8477800488471985, -1.8590494394302368, -0.8635637164115906, -0.4802650511264801, 1.0743006467819214, 1.484997034072876], [-1.9778196811676025, -0.6633026003837585, -0.7100771069526672, -1.7277952432632446, -0.5145512819290161, -0.7540409564971924, 1.0454695224761963, 1.3504072427749634], [-2.105862617492676, -0.670950174331665, -0.34094271063804626, -2.57062029838562, -1.5109487771987915, -0.4214571416378021, 1.1054283380508423, 2.015103816986084], [0.20259004831314087, 0.26359421014785767, -1.6004118919372559, -0.00025898776948451996, -2.2501847743988037, -0.004313942044973373, -0.13945144414901733, 0.2603265345096588], [-1.2530683279037476, 0.37776708602905273, -2.3877313137054443, -1.6237998008728027, -1.6348905563354492, 1.3333220481872559, -0.0388176329433918, 1.3960281610488892], [-1.4225704669952393, -1.4262826442718506, -1.0439577102661133, -1.2608743906021118, -1.7808120250701904, -1.551674246788025, 1.5171544551849365, 1.0223532915115356], [-3.7943100929260254, -1.7673394680023193, 3.884124994277954, -6.373805999755859, 1.4502238035202026, -3.4057579040527344, 1.9896907806396484, 0.4519355297088623], [0.522673487663269, 0.44647371768951416, -2.2401256561279297, 0.47198614478111267, -2.2509405612945557, 0.21994206309318542, -0.36792439222335815, 0.14587527513504028], [-2.493476390838623, -0.9452617764472961, -0.148039773106575, -3.1720008850097656, -1.239653468132019, -0.558324933052063, 1.315673589706421, 2.2166616916656494], [-2.065782070159912, -0.7919867634773254, -1.3563021421432495, -2.2909579277038574, -1.6547424793243408, -0.0211836826056242, 1.1870113611221313, 2.1796746253967285]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 32: Astra

I’ll measure fixed batch 21.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.9522907733917236, -0.44131696224212646, -1.367192029953003, -2.4299073219299316, 1.634804606437683, -1.3879492282867432, 1.0426743030548096, 1.0438419580459595], [-2.6134543418884277, -0.31136178970336914, -1.575537085533142, -1.931668996810913, 1.3234164714813232, -1.1690175533294678, 0.872590184211731, 0.9291899800300598], [-4.533443927764893, -1.248853325843811, 0.041392482817173004, -5.203557014465332, 1.0607631206512451, -1.6975289583206177, 1.70697021484375, 2.8110620975494385], [-2.689784049987793, -0.016865815967321396, -1.8310011625289917, -2.133357286453247, 2.035879135131836, -0.9844847917556763, 0.4800989031791687, 0.8259389400482178], [-2.6021080017089844, -0.7985389828681946, 3.1827292442321777, -5.059596061706543, 1.7072770595550537, -2.558870315551758, 0.8851664662361145, -0.0900537446141243], [-2.5425596237182617, -0.2180388867855072, -1.640661358833313, -1.8644613027572632, 1.2027580738067627, -0.8505650758743286, 0.6807911992073059, 1.0924655199050903], [-3.8793141841888428, -1.0499694347381592, -0.2209380567073822, -4.2564568519592285, 1.0623281002044678, -1.4403071403503418, 1.467149019241333, 2.2985434532165527], [-2.8911352157592773, -0.3328404426574707, -1.7322434186935425, -2.404397964477539, 1.116316556930542, -0.5995917320251465, 0.7645986676216125, 1.6531946659088135], [0.9604848027229309, 1.9559167623519897, -4.853453636169434, 0.9451307058334351, -2.881680727005005, 2.275207996368408, -2.054143190383911, -0.22950094938278198], [0.7758232355117798, 2.137075901031494, -4.90003776550293, 1.4941027164459229, -2.3940212726593018, 1.7477784156799316, -2.101475954055786, -0.38944581151008606], [-3.337926149368286, -0.9475285410881042, -1.1505452394485474, -4.218895435333252, -1.7462289333343506, 0.1616537868976593, 1.5758570432662964, 3.153367042541504], [0.662799596786499, 2.487853765487671, -5.955306529998779, 3.0514698028564453, -2.25653338432312, 0.977012574672699, -2.190854549407959, -1.0114845037460327], [-2.334012746810913, -1.10243558883667, 2.3114662170410156, -3.828317165374756, 0.39993709325790405, -1.894484043121338, 1.4054843187332153, 0.319672554731369], [0.5512165427207947, 1.940169095993042, -4.358456134796143, 2.1123995780944824, -1.58218514919281, 0.8455430865287781, -1.8169920444488525, -0.6898948550224304], [-1.6201765537261963, 0.34360912442207336, -2.382984161376953, -1.9924083948135376, -1.3857845067977905, 1.3278822898864746, 0.033890705555677414, 1.571163296699524], [-1.997585415840149, -0.28670385479927063, -2.5313730239868164, -2.0119595527648926, -1.887205719947815, 0.7628032565116882, 0.8395967483520508, 2.2042906284332275]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 33: Astra

I’ll measure fixed batch 22.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.057771682739258, -0.1445370465517044, -0.8183835744857788, -1.965259313583374, 0.47895556688308716, -0.5302717089653015, 0.5498067140579224, 1.2306383848190308], [-1.010361909866333, 0.42507150769233704, -2.205369234085083, 0.3470322787761688, 0.2244257628917694, -0.6085070967674255, 0.0833359956741333, -0.1570616066455841], [-4.617508411407471, -1.1733441352844238, 1.4456515312194824, -6.0220465660095215, 1.6251957416534424, -2.3808791637420654, 1.6484626531600952, 2.290231466293335], [-0.11934506148099899, 0.5165871381759644, -3.085202693939209, 1.3082075119018555, -0.9129683971405029, -0.3665563464164734, -0.23167328536510468, -0.46557679772377014], [-4.207841396331787, -1.4330016374588013, 3.5468239784240723, -6.560603141784668, 1.867717981338501, -3.1440982818603516, 1.7640315294265747, 0.8336144089698792], [1.5414270162582397, 0.30192622542381287, -3.189612865447998, 2.105782985687256, -2.5365848541259766, -0.8873401880264282, -0.3422277867794037, -1.2706899642944336], [-1.3085293769836426, -0.7783994674682617, -1.2485661506652832, -1.8310308456420898, -1.98037850856781, 0.3111102283000946, 0.8596472144126892, 1.6149131059646606], [-2.851484537124634, -0.6731473803520203, -0.561505913734436, -2.895209789276123, 0.7496178150177002, -0.8861395716667175, 1.0017510652542114, 1.6870499849319458], [-0.6430715322494507, -0.026849929243326187, -1.3587653636932373, -0.7012926936149597, -2.1411526203155518, -0.14713476598262787, 0.3639296293258667, 0.9669502973556519], [2.5449717044830322, 0.138792023062706, -4.1503095626831055, 1.8800190687179565, -4.536827564239502, -0.3145495057106018, -0.6721503138542175, -0.8684474229812622], [-2.9707772731781006, -1.5409144163131714, -0.852012038230896, -3.7579729557037354, -2.575425148010254, -0.3969016373157501, 1.8946107625961304, 3.1250407695770264], [0.10977662354707718, -0.12710590660572052, -2.104586362838745, 0.13149520754814148, -2.762238025665283, -0.3270381987094879, 0.26141926646232605, 0.5158068537712097], [-3.505095958709717, -1.7346770763397217, 3.23915958404541, -5.632606029510498, 1.0741828680038452, -2.9844436645507812, 1.9713284969329834, 0.5648751258850098], [2.959120512008667, 0.5949390530586243, -4.19621467590332, 2.0494325160980225, -4.557215213775635, -0.06303631514310837, -1.228543996810913, -1.2550592422485352], [1.4322705268859863, 1.3016167879104614, -3.531585216522217, 1.3262447118759155, -2.9906370639801025, 0.8515245318412781, -1.4055652618408203, -0.48245877027511597], [-1.1426208019256592, -0.3693569004535675, -1.684484839439392, -1.1034154891967773, -2.0477750301361084, -0.05306961014866829, 0.7681085467338562, 1.5188448429107666]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 34: Astra

I’ll measure fixed batch 23.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8099021911621094, 1.8353458642959595, -4.246888637542725, 2.238161087036133, -1.8851960897445679, 0.7234899997711182, -1.7728784084320068, -0.8763927221298218], [1.1531258821487427, 1.420889139175415, -4.070257663726807, 2.671409845352173, -2.317504405975342, -0.10909877717494965, -1.3107554912567139, -1.27302885055542], [0.12148828059434891, 0.523732602596283, -1.6171807050704956, 0.23243556916713715, -1.3858013153076172, 0.6394488215446472, -0.5658861994743347, 0.12773999571800232], [1.4842897653579712, -0.9160577058792114, -3.2277698516845703, 1.2496578693389893, -3.849735736846924, -1.241233229637146, 0.467660129070282, -0.24439913034439087], [-3.4046380519866943, -1.6248669624328613, 3.8081533908843994, -5.805764198303223, 2.0544795989990234, -3.5970749855041504, 2.0319290161132812, -0.3081311285495758], [2.3703975677490234, 1.2792625427246094, -4.46803617477417, 2.746664524078369, -3.580263614654541, -0.08339686691761017, -1.6757456064224243, -1.6103180646896362], [-1.7908594608306885, -0.3397018313407898, -1.1090731620788574, -1.3001222610473633, 0.05052659288048744, -0.45429936051368713, 0.7077323198318481, 0.9908485412597656], [-0.15766054391860962, 0.08903270214796066, -2.274944305419922, 0.3310695290565491, -1.623897910118103, 0.010926861315965652, -0.027888303622603416, 0.3817395567893982], [-0.08460551500320435, 1.1999781131744385, -3.0515198707580566, -1.4331412315368652, -3.015941619873047, 2.293666362762451, -1.0255422592163086, 0.8416157960891724], [0.6457118391990662, 1.508882761001587, -2.69565486907959, -0.365813285112381, -2.7299270629882812, 1.8102304935455322, -1.5587241649627686, 0.10760480910539627], [-1.936361312866211, 0.1212112307548523, -2.1256778240203857, -3.449911117553711, -2.848409414291382, 1.3887662887573242, 0.48806238174438477, 2.442709445953369], [-0.24542352557182312, 0.6026226878166199, -2.232166051864624, -0.5437968373298645, -2.4678900241851807, 0.7948520183563232, -0.29799094796180725, 0.8050538897514343], [-3.5595815181732178, -1.6292686462402344, 3.2843692302703857, -6.18214225769043, -0.16621704399585724, -2.2453179359436035, 1.8658010959625244, 1.281406044960022], [0.7316369414329529, 1.3539543151855469, -3.009608507156372, 0.44993752241134644, -2.734893321990967, 1.249074935913086, -1.2477641105651855, 0.016483597457408905], [-1.0374820232391357, 0.5987408757209778, -1.5954780578613281, -2.2556259632110596, -2.178231716156006, 1.181476354598999, -0.1819271594285965, 1.417199730873108], [-0.8908376693725586, 0.9497724175453186, -3.138522148132324, -1.2697407007217407, -2.0467147827148438, 1.7734465599060059, -0.5075875520706177, 1.2755563259124756]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 35: Astra

I’ll measure fixed batch 24.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6244114637374878, -0.39382800459861755, -0.5718268752098083, -1.2368401288986206, -0.03979892656207085, -1.1240406036376953, 0.9110152125358582, 0.6822779774665833], [0.23059192299842834, 0.5330186486244202, -2.4135262966156006, 1.6826400756835938, -0.8499541878700256, -0.9331326484680176, -0.064271479845047, -1.0982661247253418], [-3.3918440341949463, -0.6996124982833862, 0.7169341444969177, -4.103010177612305, 1.3115719556808472, -1.766257882118225, 1.1680456399917603, 1.6617951393127441], [-1.419403314590454, -0.15985651314258575, -1.5418087244033813, -0.5854915976524353, 0.80769282579422, -1.4464621543884277, 0.7612779140472412, -0.19548428058624268], [-4.845911502838135, -1.860551357269287, 4.07863712310791, -7.1962785720825195, 2.6332244873046875, -4.136784553527832, 2.337010145187378, 0.6166564226150513], [1.3035200834274292, 0.5449678897857666, -3.0779318809509277, 2.2744202613830566, -1.8424320220947266, -0.9175419211387634, -0.47720181941986084, -1.5319733619689941], [-2.41267991065979, -0.7162793278694153, -0.5684600472450256, -2.7696166038513184, -1.038732886314392, -0.15457883477210999, 1.069632649421692, 2.0196897983551025], [-2.35256290435791, -0.607848048210144, -0.5245749950408936, -2.056119441986084, 0.2620125412940979, -0.9463894367218018, 1.0779576301574707, 1.2362565994262695], [-0.39322948455810547, -0.505440890789032, -1.7017768621444702, -0.20998501777648926, -2.127424716949463, -0.7891311049461365, 0.6505342125892639, 0.6213169693946838], [0.2702469825744629, 0.07001025974750519, -2.3581132888793945, 1.2034285068511963, -1.8357861042022705, -0.9575876593589783, 0.22493864595890045, -0.4755006730556488], [-2.284902334213257, -1.0827974081039429, -0.21947798132896423, -2.631237506866455, -1.1113617420196533, -0.8738260865211487, 1.3175264596939087, 1.9056127071380615], [-0.022658511996269226, -0.7972714304924011, -2.2835845947265625, 0.40154320001602173, -2.484315872192383, -1.3184051513671875, 0.8546461462974548, 0.17586585879325867], [-1.3277169466018677, -0.7462967038154602, 2.8661532402038574, -4.0450029373168945, 0.49991706013679504, -2.07287335395813, 0.6636149883270264, -0.5347446799278259], [0.3530806601047516, 0.7704722285270691, -2.4570374488830566, 1.0360639095306396, -1.9492899179458618, 0.009517982602119446, -0.4740995466709137, -0.1843515783548355], [-2.4403810501098633, -1.016495943069458, -0.0493260994553566, -2.767721176147461, -0.5278173685073853, -0.9648833274841309, 1.279660940170288, 1.777927041053772], [-0.6085963249206543, -0.4198950529098511, -1.6634087562561035, -0.3883293569087982, -1.8551656007766724, -0.49662867188453674, 0.6091464757919312, 0.8408167958259583]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 36: Astra

I’ll measure fixed batch 25.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.815972328186035, -1.336166262626648, -0.590271532535553, -2.4398140907287598, 0.105963796377182, -1.872501254081726, 1.8542022705078125, 1.2663780450820923], [0.20528265833854675, -1.0460692644119263, -2.4427268505096436, 0.6734221577644348, -2.229444742202759, -1.8048608303070068, 1.071763515472412, -0.3944477140903473], [-2.610111713409424, -1.7039153575897217, -0.5378117561340332, -2.247015953063965, -0.4600277543067932, -2.2882065773010254, 2.1741831302642822, 1.0365809202194214], [-0.6741505265235901, -1.301117181777954, -1.9305424690246582, -0.08056037127971649, -1.6426949501037598, -2.0155844688415527, 1.4791955947875977, -0.040609195828437805], [-4.290286540985107, -1.7317558526992798, 4.177658557891846, -6.754413604736328, 2.982914924621582, -4.323789119720459, 2.2634663581848145, -0.16149061918258667], [0.8643537759780884, 0.7208132743835449, -3.422637462615967, 1.9159493446350098, -1.8407402038574219, -0.4090149998664856, -0.6636155247688293, -0.9031983017921448], [-3.6802926063537598, -1.3153530359268188, -0.19230057299137115, -3.8511083126068115, 0.8690199255943298, -1.712387204170227, 1.7814024686813354, 1.9507497549057007], [-2.100362539291382, -0.8919907212257385, -1.4473785161972046, -1.4615304470062256, -0.20446035265922546, -1.1692168712615967, 1.3346911668777466, 1.0532532930374146], [0.5309013724327087, 1.651253342628479, -4.464807987213135, 0.9124224781990051, -2.4869370460510254, 1.830820918083191, -1.5429742336273193, -0.07315139472484589], [0.3885031044483185, 2.1159088611602783, -4.657444953918457, 1.9169424772262573, -2.0736680030822754, 1.0785335302352905, -1.738775610923767, -0.4475414454936981], [-0.37830907106399536, 0.53402179479599, -2.911080837249756, 0.12227176129817963, -1.4207282066345215, 1.0157999992370605, -0.29336264729499817, 0.30850282311439514], [0.00989745557308197, 0.8465813994407654, -3.1595380306243896, 1.305008888244629, -2.0512912273406982, -0.1695457398891449, -0.35929033160209656, -0.021610181778669357], [-1.915725588798523, -0.6551283001899719, 0.8922337293624878, -2.3258776664733887, -0.00471433624625206, -1.1133376359939575, 1.0594764947891235, 0.6349344253540039], [0.6235087513923645, 2.081784248352051, -4.76839017868042, 2.1472060680389404, -1.9493765830993652, 0.9938105940818787, -1.8435622453689575, -0.671068012714386], [-1.4158703088760376, 0.24722953140735626, -2.1107378005981445, -1.225967288017273, -1.5620158910751343, 0.5329497456550598, 0.3384212255477905, 1.4581573009490967], [-0.8618343472480774, 0.36501142382621765, -2.9064416885375977, -0.4594673812389374, -2.1505331993103027, 0.7772100567817688, 0.08836518228054047, 1.239147663116455]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 37: Astra

I’ll measure fixed batch 26.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4644967317581177, 0.06953022629022598, 0.06653861701488495, -1.9024373292922974, 0.277789831161499, -0.6909379363059998, 0.3151295483112335, 0.7995619773864746], [-0.5710713863372803, 0.34528660774230957, -0.9438953399658203, -0.3151160180568695, 0.3450716733932495, -0.7626736760139465, -0.05309005081653595, -0.21903932094573975], [-2.4598240852355957, 0.06902584433555603, 0.8947907090187073, -3.871774435043335, 0.9973839521408081, -1.1220282316207886, 0.318608820438385, 1.2333835363388062], [0.39591988921165466, 0.6612756848335266, -2.3045084476470947, 1.2911514043807983, -0.4274529814720154, -0.5388882756233215, -0.5391224026679993, -1.0022165775299072], [-5.3249125480651855, -2.1061015129089355, 5.276060104370117, -8.621986389160156, 3.3949248790740967, -4.980643272399902, 2.577620506286621, 0.23952120542526245], [1.9192790985107422, 0.5323135256767273, -2.8711116313934326, 2.1095945835113525, -2.421912670135498, -0.7685897946357727, -0.7845554351806641, -1.5687135457992554], [-3.935077428817749, -1.3360826969146729, 0.991963267326355, -4.550022602081299, 0.4561595022678375, -1.9314173460006714, 1.823974370956421, 2.207481861114502], [-2.6838135719299316, -0.5412927865982056, 0.2732754945755005, -3.178147554397583, 0.622875988483429, -1.0631355047225952, 0.9353249073028564, 1.5368232727050781], [-2.133746862411499, -0.67127925157547, -0.5858294367790222, -2.077265739440918, -0.7713140845298767, -0.562764048576355, 1.0876567363739014, 1.702377200126648], [-1.8083209991455078, -0.6613035798072815, -0.32525086402893066, -1.6068581342697144, -0.30775314569473267, -1.0969715118408203, 1.0397562980651855, 1.0345416069030762], [-3.3672049045562744, -1.2365167140960693, 0.5339180827140808, -3.8804168701171875, 0.04155558720231056, -1.5929781198501587, 1.5954375267028809, 2.1988282203674316], [-1.192732334136963, -1.1461278200149536, -1.0074076652526855, -0.9163955450057983, -1.1429883241653442, -1.5987575054168701, 1.338106632232666, 0.5025148987770081], [-3.7214694023132324, -1.3968255519866943, 4.107062816619873, -6.399693489074707, 2.1039962768554688, -3.5260472297668457, 1.723681926727295, 0.08898358792066574], [0.21116814017295837, 0.8239150643348694, -1.9738801717758179, 1.0913406610488892, -0.672333300113678, -0.17907407879829407, -0.6539722681045532, -0.5959082841873169], [-2.8364105224609375, -1.0272014141082764, -0.14557795226573944, -3.155061721801758, -0.5514183640480042, -0.9290789365768433, 1.4059288501739502, 2.1779816150665283], [-2.602778434753418, -0.9967451691627502, -0.9431663751602173, -2.568877696990967, -0.8903078436851501, -0.5788256525993347, 1.3521698713302612, 2.158158540725708]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 38: Astra

I’ll measure fixed batch 27.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.2640684843063354, -0.15531185269355774, -0.041307367384433746, -1.3393007516860962, -0.31172120571136475, -0.6798152923583984, 0.501092791557312, 0.8033111691474915], [-0.832639753818512, -0.1464497596025467, -0.17710766196250916, -0.8846719264984131, -0.14896467328071594, -0.9558857679367065, 0.42171716690063477, 0.267424076795578], [-2.2307944297790527, -0.29997310042381287, 0.8759735822677612, -3.1933369636535645, 0.30993399024009705, -1.115705132484436, 0.6839733123779297, 1.3111833333969116], [-1.5748562812805176, -0.7261707782745361, -0.10793010145425797, -1.569274663925171, -0.21880440413951874, -1.313010573387146, 1.0306904315948486, 0.7786684632301331], [-2.529474973678589, -0.8276939392089844, 3.6545276641845703, -5.316097736358643, 1.785781741142273, -2.8497869968414307, 0.9477441310882568, -0.37407436966896057], [-0.8785897493362427, -0.32864031195640564, -0.22729933261871338, -0.9772241115570068, 0.262442022562027, -1.3425153493881226, 0.603118360042572, -0.07550344616174698], [-0.017975710332393646, 0.589218258857727, 0.13979177176952362, -1.0061516761779785, 0.2446892112493515, -0.5375667214393616, -0.7196404337882996, -0.44302859902381897], [-2.0380306243896484, -0.4349137544631958, -0.2208269089460373, -2.1247177124023438, -0.24065153300762177, -0.6494443416595459, 0.8336448669433594, 1.4728798866271973], [-0.5421139597892761, 1.4903302192687988, -3.2909421920776367, -0.2994806468486786, -1.7480443716049194, 1.5831081867218018, -1.0194493532180786, 0.7142190337181091], [0.8165552020072937, 2.76466965675354, -5.82277250289917, 3.7844138145446777, -2.5368411540985107, 0.3486214280128479, -2.176889419555664, -1.5773706436157227], [-3.1031248569488525, -0.9037073254585266, -1.5652210712432861, -3.0746383666992188, -1.6079963445663452, -0.1019853800535202, 1.5385507345199585, 2.9315032958984375], [0.40805211663246155, 1.782331943511963, -4.241503715515137, 2.2403030395507812, -2.6468617916107178, 0.13941210508346558, -1.127293348312378, -0.5140692591667175], [-3.1402697563171387, -1.659010410308838, 1.582649827003479, -3.832648277282715, 0.06698368489742279, -2.2043051719665527, 2.107257843017578, 0.9852854013442993], [1.0518975257873535, 3.081064462661743, -6.335448265075684, 3.0292394161224365, -2.412428140640259, 1.59627366065979, -3.043128728866577, -1.281320333480835], [-0.8502780795097351, 1.3189358711242676, -3.3990631103515625, -0.5227255821228027, -1.0552529096603394, 1.7114057540893555, -1.2041170597076416, 0.7094102501869202], [-0.19920775294303894, 2.0268054008483887, -5.3579888343811035, 1.2615059614181519, -1.509007215499878, 1.7072741985321045, -1.6295512914657593, 0.12171166390180588]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 39: Astra

I’ll measure fixed batch 28.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.934659719467163, -1.0663474798202515, -0.6247683763504028, -2.8135759830474854, -0.06197359040379524, -1.2491527795791626, 1.4756826162338257, 1.9242476224899292], [-2.9992120265960693, -0.84772789478302, -0.7329142689704895, -3.0294649600982666, 0.07718411087989807, -0.8547368049621582, 1.2939337491989136, 2.11759352684021], [-2.3410191535949707, 0.7014276385307312, -2.251417398452759, -1.8843499422073364, 1.7914828062057495, 0.29537057876586914, -0.6505033373832703, 0.8697957992553711], [-2.5067710876464844, -0.6127846837043762, -1.6759980916976929, -1.6366982460021973, 0.5234456658363342, -1.0812773704528809, 1.1986558437347412, 1.1086584329605103], [-6.006427764892578, -2.4887447357177734, 5.457151412963867, -9.297588348388672, 3.0178792476654053, -5.101517200469971, 2.9687414169311523, 0.7715767621994019], [-3.0567617416381836, -0.7525366544723511, -0.6489163637161255, -3.238703489303589, 0.13478083908557892, -0.75911945104599, 1.2125626802444458, 2.152937889099121], [-2.073507785797119, -0.429088830947876, -2.3748860359191895, -2.664137125015259, -1.8897470235824585, 1.1136705875396729, 0.6857233643531799, 2.157604455947876], [-3.4124040603637695, -1.1966335773468018, -0.39821767807006836, -3.594587564468384, 0.011023517698049545, -1.0382746458053589, 1.572009563446045, 2.304077625274658], [-1.86396324634552, -0.7275074124336243, -0.8054684996604919, -2.0682318210601807, -1.934613585472107, -0.4306357502937317, 1.1729018688201904, 1.9550236463546753], [-1.158223032951355, -0.5529088377952576, -1.0247572660446167, -1.1330615282058716, -1.8107255697250366, -0.5401394367218018, 0.8722764253616333, 1.3037352561950684], [-2.7664554119110107, -1.0645805597305298, -0.2779379189014435, -3.4039318561553955, -1.65560781955719, -0.6281577944755554, 1.5174589157104492, 2.579505681991577], [-0.35167115926742554, -0.6237867474555969, -1.841389775276184, -0.12103329598903656, -2.282090902328491, -0.7618610262870789, 0.7218425869941711, 0.6672311425209045], [-2.3110203742980957, -0.7700777053833008, 3.7370691299438477, -5.348798751831055, 1.121236801147461, -2.402747869491577, 0.8202496767044067, -0.23880451917648315], [0.45795002579689026, 0.1325196623802185, -2.093400716781616, 0.3765431046485901, -2.507272481918335, -0.034090474247932434, -0.05067386105656624, 0.2794811427593231], [-2.3312265872955322, -0.8015903830528259, -0.628335177898407, -2.930217742919922, -1.7767189741134644, -0.28994274139404297, 1.2568764686584473, 2.288022041320801], [-2.3021187782287598, -0.8535786867141724, -1.0349899530410767, -2.3810653686523438, -1.6067816019058228, -0.3056713044643402, 1.297298550605774, 2.273627519607544]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 40: Astra

I’ll measure fixed batch 29.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.495124340057373, -1.1000787019729614, -0.6325523853302002, -3.851907253265381, -0.5473608374595642, -0.6610110402107239, 1.5517336130142212, 2.7944886684417725], [-2.5476279258728027, -0.6230431795120239, -0.975672721862793, -2.2334437370300293, 0.2509795129299164, -0.7325085401535034, 1.0088837146759033, 1.4937505722045898], [-4.828758239746094, -1.8748595714569092, 1.5429946184158325, -6.193734169006348, 0.11047375202178955, -2.2872464656829834, 2.225886344909668, 3.0300936698913574], [-2.0146324634552, -1.953865885734558, -0.992034912109375, -1.9560070037841797, -1.6906940937042236, -2.110481023788452, 2.0454533100128174, 1.25435471534729], [-4.672598361968994, -2.3326258659362793, 5.69399356842041, -8.398548126220703, 2.978299140930176, -4.977874755859375, 2.7327120304107666, -0.5795835852622986], [-1.4160670042037964, -1.2260851860046387, -1.274606466293335, -1.4031322002410889, -1.7940118312835693, -1.0299394130706787, 1.3485829830169678, 1.3971806764602661], [-2.1142661571502686, -0.6456530094146729, -0.5106139183044434, -3.080690383911133, -1.1921278238296509, 0.023323126137256622, 0.919475793838501, 1.9605094194412231], [-3.6228134632110596, -1.2863537073135376, -1.2840428352355957, -3.7188234329223633, -0.7132830619812012, -0.5258776545524597, 1.7702044248580933, 3.0204222202301025], [-2.521530866622925, -0.5151352882385254, 0.3462159037590027, -2.8607065677642822, 0.7796481251716614, -1.4072074890136719, 0.9797589778900146, 1.2605193853378296], [-2.848796844482422, -0.7353864908218384, 0.3963533043861389, -3.2189016342163086, 1.0003621578216553, -1.7172253131866455, 1.2126020193099976, 1.2972850799560547], [-3.453415632247925, -0.4574440121650696, 1.0795890092849731, -4.695730686187744, 1.3101825714111328, -1.731464147567749, 0.968777060508728, 1.7970470190048218], [-2.421144485473633, -0.339862197637558, -0.36806559562683105, -2.311732292175293, 1.5659434795379639, -1.682204246520996, 0.9525281190872192, 0.49498385190963745], [-3.657393455505371, -1.1091723442077637, 3.977729320526123, -6.563289642333984, 2.2593913078308105, -3.3425025939941406, 1.3389873504638672, 0.20164251327514648], [-1.715375542640686, -0.0552588514983654, -0.3878819942474365, -1.6824495792388916, 1.2377585172653198, -1.297126293182373, 0.531795859336853, 0.27541595697402954], [-4.187176704406738, -1.2262203693389893, 0.8189197778701782, -5.375675201416016, 0.017257433384656906, -1.562265396118164, 1.7477548122406006, 2.916287899017334], [-3.450850009918213, -0.8211984038352966, -0.006724601611495018, -3.860124111175537, 0.5052292943000793, -1.2837696075439453, 1.33713698387146, 2.2514352798461914]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 41: Astra

I’ll measure fixed batch 30.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.081820249557495, -1.0457632541656494, -0.04842684417963028, -2.128499746322632, -0.0028145313262939453, -1.6939886808395386, 1.3853843212127686, 0.9550141096115112], [0.3038501739501953, -0.39988720417022705, -1.8753914833068848, 0.7782120108604431, -1.272803544998169, -1.3381054401397705, 0.5426247715950012, -0.6667519807815552], [-2.941363573074341, -1.0315450429916382, 0.4938001334667206, -3.21303653717041, 0.4545610845088959, -1.6261157989501953, 1.4385045766830444, 1.5663374662399292], [-1.0519003868103027, -0.7018970251083374, -0.5611727833747864, -1.0141597986221313, -0.007934452965855598, -1.615700125694275, 0.9991003274917603, -0.024170804768800735], [-3.4392764568328857, -1.284898281097412, 2.4503824710845947, -4.807909965515137, 1.302314043045044, -2.6643314361572266, 1.6674336194992065, 0.8216874003410339], [0.6721401810646057, -0.37273985147476196, -1.7704824209213257, 0.7870230078697205, -1.5386064052581787, -1.2367043495178223, 0.35209691524505615, -0.69112628698349], [-2.0959959030151367, -0.756974458694458, -0.5156469345092773, -2.0259296894073486, -0.5238233804702759, -0.6147682666778564, 1.0751596689224243, 1.4765568971633911], [-1.883292317390442, -0.7674648761749268, -0.5187920928001404, -1.7101953029632568, -0.2642708718776703, -1.0351663827896118, 1.0799473524093628, 1.1127688884735107], [0.2021438181400299, 1.6772165298461914, -4.673379898071289, -0.20902977883815765, -2.768958568572998, 2.676354169845581, -1.581925868988037, 0.49840229749679565], [1.2021064758300781, 2.4094488620758057, -5.1948676109313965, 1.3573709726333618, -3.1117911338806152, 2.3204386234283447, -2.6049697399139404, -0.5171204805374146], [-0.5638324618339539, 0.2889368236064911, -3.0498383045196533, -0.951905369758606, -2.1084816455841064, 1.8077929019927979, -0.26361536979675293, 0.9898073673248291], [0.5622520446777344, 1.701024055480957, -4.560360431671143, 1.3089014291763306, -3.253819465637207, 1.2620446681976318, -1.3479293584823608, 0.08399226516485214], [-3.2296218872070312, -1.5308892726898193, 2.325277805328369, -4.79243278503418, -0.0888887345790863, -2.013007640838623, 1.842817783355713, 1.236860752105713], [1.9493958950042725, 3.009119749069214, -6.130367279052734, 2.8885598182678223, -3.6319055557250977, 1.8091058731079102, -3.3089396953582764, -1.4674279689788818], [0.5001132488250732, 1.7549810409545898, -4.014119625091553, 0.3616586923599243, -2.455784320831299, 2.2039923667907715, -1.8939311504364014, 0.007871352136135101], [-0.20148035883903503, 1.475236415863037, -4.3281025886535645, 0.09393429011106491, -2.3427250385284424, 1.935591459274292, -1.078985571861267, 0.680740237236023]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 42: Astra

I’ll measure fixed batch 31.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.8880834579467773, -0.7998828887939453, -1.3936185836791992, -4.413680553436279, -0.3354659080505371, -0.13445249199867249, 1.3145660161972046, 3.1806299686431885], [-2.992238759994507, -0.7370068430900574, -1.3011846542358398, -3.0062968730926514, -0.0925072431564331, -0.3648534417152405, 1.103111743927002, 2.294369697570801], [-5.848559856414795, -1.9526252746582031, 2.196669101715088, -7.767234802246094, 1.231743335723877, -2.9021947383880615, 2.2926294803619385, 3.156740665435791], [-2.4957029819488525, -0.9804216623306274, -1.5108870267868042, -1.8700475692749023, -0.5301675796508789, -1.1527645587921143, 1.5095083713531494, 1.5481513738632202], [-5.586377143859863, -2.362518310546875, 6.422937393188477, -9.739898681640625, 3.6554627418518066, -5.5242919921875, 2.760632276535034, -0.21598905324935913], [-1.9240992069244385, -0.12193373590707779, -2.440685987472534, -1.3354955911636353, -0.7490154504776001, 0.14665111899375916, 0.5894257426261902, 1.5836801528930664], [-4.230001926422119, -1.1382569074630737, -1.0698822736740112, -4.663761138916016, -0.2863307595252991, -0.5981904864311218, 1.7160835266113281, 3.3257458209991455], [-3.9582149982452393, -1.1359562873840332, -1.735410451889038, -4.066196441650391, -0.9232130646705627, -0.21206563711166382, 1.7828643321990967, 3.448249578475952], [-0.13202941417694092, 1.3214744329452515, -3.4167351722717285, 0.8362902402877808, -1.7773158550262451, 0.8715811967849731, -0.8203613758087158, 0.1648561656475067], [0.30134117603302, 2.0579111576080322, -4.43529748916626, 1.949407935142517, -1.6259779930114746, 1.0104881525039673, -1.687026023864746, -0.5862024426460266], [-2.541666030883789, -0.4741319417953491, -1.09349524974823, -2.514805316925049, 0.09321630001068115, -0.09485305845737457, 0.8976247310638428, 1.644167423248291], [0.2962909936904907, 2.0298943519592285, -4.478870391845703, 1.8776707649230957, -1.7833960056304932, 1.0465083122253418, -1.6606550216674805, -0.4753810167312622], [-2.0934839248657227, -0.9734278321266174, 0.7114794254302979, -2.36206316947937, 0.15517081320285797, -1.4026422500610352, 1.5110975503921509, 0.40518897771835327], [0.2763020992279053, 1.8758583068847656, -4.017658710479736, 1.3422974348068237, -1.6643686294555664, 1.2775598764419556, -1.5821402072906494, -0.30086004734039307], [0.13121020793914795, 1.6722438335418701, -3.6664981842041016, 1.1870408058166504, -1.130050778388977, 1.2001433372497559, -1.5221363306045532, -0.3113326132297516], [-1.8018863201141357, 0.028545526787638664, -2.5765228271484375, -1.2411361932754517, -1.0116183757781982, 0.6615332961082458, 0.4872530698776245, 1.6070010662078857]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 43: Astra

I’ll measure fixed batch 32.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.3696845769882202, -0.06244472786784172, 0.2621520161628723, -1.7793141603469849, 0.4634566307067871, -0.999500572681427, 0.40633729100227356, 0.5426503419876099], [0.3199126720428467, 0.5006688237190247, -0.7588303685188293, 0.025644924491643906, -0.02405618503689766, -0.6362266540527344, -0.5551380515098572, -0.6674143671989441], [-1.7922495603561401, 0.23692868649959564, 0.8909409046173096, -3.1138508319854736, 0.9677230715751648, -1.0669106245040894, 0.05654303357005119, 0.6942894458770752], [0.12441197782754898, 0.25171902775764465, -1.6011950969696045, 0.5225982069969177, -0.21459870040416718, -0.9215952157974243, -0.11607182770967484, -0.7918993234634399], [-3.6297056674957275, -1.0252398252487183, 3.4110190868377686, -5.933899402618408, 1.9972424507141113, -3.090247392654419, 1.367059588432312, 0.5033248662948608], [1.1446815729141235, 0.3536045253276825, -1.7922708988189697, 1.2488629817962646, -1.0838285684585571, -0.8189879655838013, -0.5263535976409912, -1.2408210039138794], [-3.4059152603149414, -1.1298396587371826, 0.6103602647781372, -3.826613664627075, 0.39606764912605286, -1.6195447444915771, 1.5979523658752441, 1.9450396299362183], [-1.8540006875991821, -0.09821182489395142, -0.051008425652980804, -2.2845754623413086, 0.5072932839393616, -0.6691282987594604, 0.4388791620731354, 1.0304592847824097], [-1.8315503597259521, -0.7308439612388611, -0.6564805507659912, -2.001359462738037, -1.7712963819503784, -0.6054596900939941, 1.1340571641921997, 1.8036824464797974], [-0.3364180326461792, -0.6184291243553162, -1.6348609924316406, -0.40953272581100464, -2.343033790588379, -0.639563262462616, 0.697568953037262, 0.7842709422111511], [-2.0044472217559814, -1.0301841497421265, -0.6830988526344299, -2.359881639480591, -1.9943509101867676, -0.5763858556747437, 1.3202399015426636, 2.0813262462615967], [-0.7602050304412842, -0.6499570608139038, -1.3969380855560303, -0.7334699630737305, -2.102510929107666, -0.7023977041244507, 0.8292097449302673, 1.005932092666626], [-2.575634241104126, -0.8862317800521851, 1.8743727207183838, -4.445206165313721, -0.3990381062030792, -1.4516034126281738, 1.1159430742263794, 1.430734395980835], [-0.31334352493286133, 0.026443125680088997, -1.5019735097885132, -0.35219213366508484, -2.1503500938415527, -0.11615175753831863, 0.25031185150146484, 0.7726346254348755], [-1.8704155683517456, -0.7100324034690857, -0.5751626491546631, -2.103217601776123, -1.7292600870132446, -0.5470644235610962, 1.1261227130889893, 1.8409985303878784], [-1.5870721340179443, -0.6064906120300293, -0.8904695510864258, -1.7318936586380005, -1.8486368656158447, -0.36976829171180725, 1.010980486869812, 1.7203313112258911]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 44: Astra

I’ll measure fixed batch 33.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7989617586135864, 3.050703763961792, -6.464364051818848, 2.7839550971984863, -2.1708250045776367, 1.9355418682098389, -3.163250684738159, -1.2425875663757324], [0.8701825141906738, 3.8028957843780518, -8.024484634399414, 4.363692283630371, -2.075709104537964, 1.5158462524414062, -3.7478697299957275, -1.9748502969741821], [0.06895775347948074, 2.093489646911621, -5.38946533203125, 2.570500373840332, -0.766798198223114, 0.9468480944633484, -1.759347677230835, -1.2695244550704956], [0.8754886984825134, 3.268024206161499, -6.844730377197266, 4.3111653327941895, -2.181448459625244, 0.720779538154602, -2.8985302448272705, -1.9303561449050903], [-1.6296578645706177, -1.4177228212356567, 1.377078890800476, -2.5191140174865723, 0.09089815616607666, -1.9748339653015137, 1.9692962169647217, -0.5781914591789246], [1.1360565423965454, 3.2227790355682373, -6.800462245941162, 4.17927360534668, -2.4223389625549316, 0.8606229424476624, -2.9544517993927, -1.9186614751815796], [0.1469828486442566, 1.9125229120254517, -4.417881011962891, 1.2412642240524292, -1.4040180444717407, 1.7168171405792236, -1.943184494972229, -0.3768256604671478], [-0.13457754254341125, 2.0273916721343994, -5.066238880157471, 1.7264653444290161, -0.918922483921051, 1.452834963798523, -1.839835286140442, -0.3808790445327759], [-2.124316692352295, -0.5315382480621338, -0.6517960429191589, -1.8595293760299683, 0.7421513795852661, -1.2729275226593018, 0.9811147451400757, 0.71653151512146], [-0.8944652080535889, -0.11313609033823013, -2.0741937160491943, 0.5002985000610352, 0.038279227912425995, -1.4654291868209839, 0.7897056341171265, -0.5802351236343384], [-3.9058330059051514, -1.1380271911621094, 1.073661208152771, -4.898525714874268, 1.6789848804473877, -2.265730619430542, 1.4947324991226196, 1.7287449836730957], [-0.16335198283195496, -0.7952535152435303, -2.1673519611358643, 0.6629351377487183, -1.4010947942733765, -1.8540334701538086, 1.1047725677490234, -0.5938136577606201], [-3.401700019836426, -1.3007521629333496, 3.594461441040039, -5.663346290588379, 2.5894503593444824, -3.649956464767456, 1.728684425354004, -0.3689214289188385], [1.1627602577209473, 0.2415480613708496, -2.992851734161377, 2.032158851623535, -1.9230941534042358, -1.159491777420044, -0.11155812442302704, -1.3428817987442017], [-3.4153428077697754, -1.0976091623306274, 0.28903377056121826, -4.050849437713623, 0.9089134335517883, -1.5330009460449219, 1.464711308479309, 1.8965991735458374], [-2.592916488647461, -0.7235966324806213, -1.0052070617675781, -2.15274715423584, 0.6657053232192993, -1.226264476776123, 1.2302236557006836, 1.182748556137085]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 45: Astra

I’ll measure fixed batch 34.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_34.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.1716136932373047, -0.29025018215179443, 0.7721865177154541, -2.914360284805298, 0.5478082299232483, -1.3199875354766846, 0.7106505632400513, 1.105812430381775], [-1.6380454301834106, -0.10785487294197083, 0.49218299984931946, -2.1067380905151367, 0.8463159203529358, -1.3901727199554443, 0.5300684571266174, 0.4203236401081085], [-3.348125457763672, -0.43429502844810486, 1.616937518119812, -5.039112091064453, 1.10762619972229, -1.8029941320419312, 0.9106109738349915, 1.6699578762054443], [-1.533210277557373, 0.23888173699378967, -0.6931895017623901, -1.3681391477584839, 1.2689846754074097, -1.0939099788665771, 0.21292482316493988, 0.07891317456960678], [-4.88687801361084, -1.7509243488311768, 3.9486849308013916, -7.255529880523682, 2.3590681552886963, -3.9007046222686768, 2.226475477218628, 0.9301697611808777], [-0.9891441464424133, 0.19074760377407074, -0.7520679831504822, -0.7382784485816956, 0.9071205258369446, -1.2581661939620972, 0.24506331980228424, -0.3619254231452942], [-4.419532775878906, -1.4334614276885986, 1.21127450466156, -5.306774139404297, 0.4798396825790405, -2.0820322036743164, 1.9672539234161377, 2.5997836589813232], [-3.151610851287842, -0.8144761323928833, 0.26278752088546753, -3.55668568611145, 0.3435336947441101, -1.1891131401062012, 1.2835707664489746, 1.9622584581375122], [-1.5480512380599976, -0.5406838655471802, -0.6923525929450989, -1.4176647663116455, -1.2080638408660889, -0.6098335385322571, 0.9327296018600464, 1.3398596048355103], [-0.5892289876937866, -0.26675093173980713, -1.2208694219589233, -0.28922176361083984, -1.2993640899658203, -0.7322872877120972, 0.5347456336021423, 0.47695302963256836], [-2.699617385864258, -1.153774619102478, -0.13120411336421967, -2.9050917625427246, -0.9286968111991882, -1.1217422485351562, 1.4813462495803833, 2.110910177230835], [-0.29270341992378235, -0.8323571085929871, -1.7864484786987305, 0.15241430699825287, -1.69282066822052, -1.4498921632766724, 0.9690945148468018, 0.008510053157806396], [-3.1194634437561035, -1.1678104400634766, 4.120110511779785, -6.109044075012207, 1.9034909009933472, -3.318373680114746, 1.3446016311645508, -0.20950469374656677], [0.8029665946960449, 0.027658550068736076, -2.2632627487182617, 1.060376763343811, -2.1441941261291504, -0.6308751106262207, -0.05915536358952522, -0.4240707755088806], [-2.2781624794006348, -1.0176846981048584, -0.4128798544406891, -2.52229642868042, -1.1872881650924683, -0.7428078055381775, 1.299875259399414, 1.9696871042251587], [-1.5327770709991455, -0.4166562855243683, -1.0484384298324585, -1.239857792854309, -1.089462399482727, -0.4181095063686371, 0.8114169836044312, 1.3070677518844604]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 46: Astra

I’ll measure fixed batch 35.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_35.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6589410305023193, 2.303044319152832, -5.513055324554443, 1.962276816368103, -2.3074398040771484, 1.6647629737854004, -2.166569471359253, -0.5392597317695618], [1.319320559501648, 3.219184160232544, -7.054839134216309, 4.109921455383301, -2.6796019077301025, 1.0317795276641846, -2.9670586585998535, -1.8708981275558472], [-1.694637417793274, -0.4915323853492737, -1.9405637979507446, -1.4665604829788208, -1.2666398286819458, 0.3254869282245636, 0.9164302945137024, 1.535190463066101], [1.1232049465179443, 2.8392422199249268, -6.470362186431885, 3.582402467727661, -2.617194652557373, 1.0103518962860107, -2.5519518852233887, -1.509315013885498], [-2.10113787651062, -1.4040331840515137, 0.9481360912322998, -2.574862480163574, -0.2327107936143875, -1.7631028890609741, 1.828242301940918, 0.2777126431465149], [0.7979843020439148, 3.3481311798095703, -7.453065872192383, 3.7799220085144043, -1.741767168045044, 1.5370384454727173, -3.3643414974212646, -1.6665232181549072], [0.442674845457077, 2.4865968227386475, -5.927121162414551, 2.1829097270965576, -1.455573320388794, 1.9168659448623657, -2.6373496055603027, -0.8432666659355164], [0.703980565071106, 2.9362828731536865, -6.749680995941162, 3.119739294052124, -1.9303653240203857, 1.5811858177185059, -2.815918207168579, -1.2143385410308838], [-1.8040257692337036, -0.7940871119499207, -0.27631697058677673, -1.9100449085235596, -0.9983622431755066, -0.7413492202758789, 1.0635075569152832, 1.471727728843689], [0.09339726716279984, -0.24333029985427856, -1.6861648559570312, 0.4061262309551239, -1.8223280906677246, -0.8651289939880371, 0.45308083295822144, -0.050490058958530426], [-1.3617759943008423, 0.5400832891464233, -1.6232737302780151, -1.2514394521713257, -0.23347853124141693, 0.6033680438995361, -0.2896233797073364, 0.9130421280860901], [-0.5726146101951599, -1.0918244123458862, -1.2103426456451416, -0.6465782523155212, -1.7333898544311523, -1.2863547801971436, 1.0622609853744507, 0.4885145425796509], [-3.824166774749756, -1.498393177986145, 4.590522289276123, -6.994415283203125, 2.256836175918579, -3.7054030895233154, 1.6948046684265137, -0.021631620824337006], [1.0466127395629883, 0.40146154165267944, -2.4265971183776855, 1.124273657798767, -2.2909488677978516, -0.1654466688632965, -0.5242382287979126, -0.47067272663116455], [-2.0716776847839355, -0.8767650723457336, -0.19878417253494263, -2.241157293319702, -0.7690852880477905, -0.7731624245643616, 1.1284767389297485, 1.6209821701049805], [-1.5422422885894775, -0.4113207757472992, -1.1595845222473145, -1.5743242502212524, -1.095306396484375, -0.045353081077337265, 0.7080240845680237, 1.4631577730178833]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 47: Astra

I’ll measure fixed batch 36.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_36.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.332926034927368, -0.6436820030212402, -0.0036368053406476974, -2.491252899169922, -0.4761958420276642, -0.9537716507911682, 1.1075644493103027, 1.7013592720031738], [-2.4262948036193848, -1.0656352043151855, 0.28911158442497253, -2.619152545928955, -0.03497089073061943, -1.593743920326233, 1.3749185800552368, 1.381016492843628], [-3.181635856628418, -0.9114269018173218, 0.6369194388389587, -3.7369847297668457, 0.19956247508525848, -1.5069220066070557, 1.3637529611587524, 2.0296072959899902], [-2.2889974117279053, -0.8679628968238831, 0.17778784036636353, -2.412287950515747, 0.06468082964420319, -1.4730950593948364, 1.2249763011932373, 1.2785402536392212], [-3.864027261734009, -1.2487064599990845, 3.5000693798065186, -6.324869155883789, 1.1998730897903442, -2.8243119716644287, 1.5921578407287598, 1.0045251846313477], [-1.3636245727539062, -0.5320338010787964, -0.8233029246330261, -0.9017044305801392, -0.18669115006923676, -1.3229671716690063, 0.9897459745407104, 0.36547067761421204], [-1.0838663578033447, 0.5891942977905273, -0.3877216875553131, -1.3291301727294922, 0.28562188148498535, -0.24202942848205566, -0.23829492926597595, 0.4309431314468384], [-2.509403944015503, -0.41732537746429443, -0.423976868391037, -2.6251442432403564, 0.07594697177410126, -0.6914166808128357, 0.8948429226875305, 1.7300959825515747], [-1.2347831726074219, -0.4167062044143677, -1.0736143589019775, -1.2227705717086792, -1.6589895486831665, -0.28806349635124207, 0.7811239361763, 1.3529406785964966], [-1.3087095022201538, -0.7824171185493469, -0.8320891857147217, -1.1378896236419678, -1.241368055343628, -0.9588385224342346, 1.0160164833068848, 1.0559965372085571], [-2.2194533348083496, -0.830505907535553, -0.5058144927024841, -2.329120635986328, -1.1453992128372192, -0.6791409254074097, 1.2243118286132812, 1.9052057266235352], [-1.354852557182312, -1.1841331720352173, -1.134035348892212, -0.9876971244812012, -1.2538336515426636, -1.5960171222686768, 1.3928489685058594, 0.6726323366165161], [-1.0535268783569336, -0.42982301115989685, 2.591830015182495, -3.434919834136963, 0.27879688143730164, -1.692373275756836, 0.3415820300579071, -0.5880357027053833], [-0.5581070184707642, -0.09678670763969421, -1.3144266605377197, -0.018879486247897148, -0.8902657628059387, -0.7843635678291321, 0.3923724889755249, 0.185890793800354], [-2.5642857551574707, -1.2424743175506592, -0.3888776898384094, -2.6156582832336426, -1.208365797996521, -1.1009998321533203, 1.528584361076355, 2.10111665725708], [-1.5319292545318604, -0.7428478598594666, -0.9759617447853088, -1.4506818056106567, -1.354354977607727, -0.5305562019348145, 0.9893559217453003, 1.4692384004592896]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 48: Astra

I’ll measure fixed batch 37.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_37.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.7598025798797607, -1.270504355430603, 0.24987512826919556, -3.0965754985809326, -0.6717500686645508, -1.4184719324111938, 1.5540885925292969, 1.9878464937210083], [-2.425693988800049, -1.4436759948730469, -0.05346905067563057, -2.398695230484009, -0.5303863286972046, -1.7826659679412842, 1.7096378803253174, 1.3449387550354004], [-4.087240219116211, -1.6633661985397339, 0.9327295422554016, -4.834299087524414, -0.09812031686306, -2.0704572200775146, 2.033798933029175, 2.6872472763061523], [-2.57818603515625, -1.5326141119003296, -0.523608386516571, -2.281075954437256, -0.7407737374305725, -1.7161306142807007, 1.8886202573776245, 1.490041971206665], [-3.997022867202759, -1.5560945272445679, 5.201377868652344, -7.6705474853515625, 2.6672048568725586, -4.105451583862305, 1.742651104927063, -0.3189161717891693], [-2.0574042797088623, -1.6118725538253784, -0.4859533905982971, -1.9807952642440796, -0.9058650135993958, -1.9867581129074097, 1.8321188688278198, 1.0093239545822144], [-2.876965284347534, -1.0123674869537354, -0.17134840786457062, -3.814938545227051, -1.0621455907821655, -0.4533378779888153, 1.383379340171814, 2.48478627204895], [-3.34153151512146, -1.4215192794799805, -0.5198357105255127, -3.5037286281585693, -0.8901472091674805, -1.0181046724319458, 1.778028130531311, 2.7125306129455566], [-3.548729181289673, -1.7823270559310913, 0.10783734172582626, -3.7095444202423096, -0.060718338936567307, -2.1523008346557617, 2.0714540481567383, 2.1398448944091797], [-2.93532133102417, -1.7820580005645752, -0.4217366874217987, -2.7354605197906494, -0.1511058509349823, -2.4071555137634277, 2.2276110649108887, 1.213742971420288], [-4.495145797729492, -2.0704522132873535, 0.6223282217979431, -4.900829792022705, 0.2931751608848572, -2.5905559062957764, 2.445443868637085, 2.647575616836548], [-2.545191764831543, -1.5779991149902344, -0.6463150382041931, -2.2603185176849365, -0.25990015268325806, -2.2105159759521484, 2.0173354148864746, 1.0050729513168335], [-4.237800598144531, -1.1147794723510742, 3.1061718463897705, -6.333534240722656, 2.073451519012451, -3.075430393218994, 1.4779788255691528, 1.0925700664520264], [-1.8371872901916504, -0.4172089993953705, -1.4477835893630981, -1.2756643295288086, -0.0412023551762104, -0.9815712571144104, 0.8852146863937378, 0.9309490919113159], [-3.7693090438842773, -1.6765735149383545, 0.11776091903448105, -3.9697694778442383, -0.15266989171504974, -1.903493881225586, 2.013582468032837, 2.502547264099121], [-3.4272282123565674, -1.1852262020111084, -1.0789390802383423, -3.276496648788452, 0.06268982589244843, -1.1960511207580566, 1.6876764297485352, 2.356351613998413]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 42 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 49: Astra

I’ll measure fixed batch 38.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_38.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1541420221328735, 0.07096471637487411, -0.023247316479682922, -1.7661185264587402, -0.545218825340271, -0.2676791250705719, 0.24927349388599396, 0.9180029034614563], [-0.8976030349731445, 0.3560445010662079, 0.06798171252012253, -1.6476752758026123, -0.0022233123891055584, -0.3570329546928406, -0.17625576257705688, 0.46721935272216797], [-0.6616600155830383, 0.3839922845363617, 0.45448756217956543, -1.6420332193374634, 0.2533837854862213, -0.41231459379196167, -0.3929077088832855, 0.06196217983961105], [0.9220171570777893, 1.4792932271957397, -3.374450445175171, 1.8570538759231567, -1.079094648361206, 0.4510270059108734, -1.722611427307129, -1.0811071395874023], [-5.029696464538574, -2.164426803588867, 3.8789210319519043, -7.127623558044434, 1.9720020294189453, -4.065853595733643, 2.6711273193359375, 1.0096995830535889], [0.9762914776802063, 0.5476018786430359, -2.2034847736358643, 1.3674417734146118, -1.779007077217102, -0.2711021304130554, -0.6281917691230774, -0.773430585861206], [-1.3190654516220093, -1.0797401666641235, -0.37835729122161865, -2.159351110458374, -2.367694139480591, 0.0012731850147247314, 1.0152699947357178, 1.6169898509979248], [-2.6853504180908203, -0.7032912373542786, -0.3961804509162903, -2.7765111923217773, -0.3435853123664856, -0.540250837802887, 1.1509661674499512, 1.973741888999939], [0.013828031718730927, -0.09644744545221329, -2.0042648315429688, 0.1508522778749466, -2.320011615753174, -0.31818071007728577, 0.2772495448589325, 0.49258583784103394], [-0.07997030764818192, -0.09737149626016617, -1.725669503211975, 0.5170819163322449, -1.6422041654586792, -0.8457434773445129, 0.39375340938568115, -0.05855428799986839], [-2.689838409423828, -1.027754306793213, -0.3434481620788574, -3.230808734893799, -1.545596957206726, -0.6468949913978577, 1.4848524332046509, 2.5046651363372803], [0.11180721968412399, -0.5629183650016785, -2.23000168800354, 0.4870277941226959, -2.468845844268799, -1.0160855054855347, 0.6478344798088074, 0.1826246678829193], [-2.5213606357574463, -1.1595029830932617, 2.775050163269043, -4.589853286743164, 0.598076343536377, -2.202249765396118, 1.3092494010925293, 0.35812899470329285], [0.2741048038005829, 0.8225715756416321, -2.271879196166992, 1.2858065366744995, -1.6918069124221802, -0.22153180837631226, -0.4174124598503113, -0.48882734775543213], [-2.53928542137146, -1.079012155532837, -0.11131294816732407, -2.944061279296875, -1.0855861902236938, -0.8467950224876404, 1.4154582023620605, 2.1514360904693604], [-1.5591676235198975, -0.7614501714706421, -1.11520254611969, -1.5360523462295532, -1.579376459121704, -0.3854115903377533, 1.0712509155273438, 1.6368885040283203]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 41 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 50: Astra

I’ll measure the last breed-appearance batch, 39.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_39.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5887304544448853, 1.0016460418701172, -3.062516450881958, -0.6031229496002197, -1.954023003578186, 1.5131893157958984, -0.5900500416755676, 0.8640978932380676], [0.1977507472038269, 2.119565486907959, -4.62285041809082, 2.0405466556549072, -1.317221760749817, 1.0841271877288818, -1.9146348237991333, -0.6575836539268494], [-2.4304590225219727, -0.1971598118543625, -2.0209264755249023, -2.937527894973755, -1.4425934553146362, 0.8240703344345093, 0.7205137014389038, 2.309530258178711], [0.2123720943927765, 1.376907229423523, -3.700077772140503, 1.8975157737731934, -1.7028162479400635, 0.1597466766834259, -0.9433834552764893, -0.4836808443069458], [-2.9489309787750244, -1.686208724975586, 2.385651111602783, -4.190242767333984, 0.6294384598731995, -2.647838830947876, 2.1863021850585938, 0.16976726055145264], [0.028615452349185944, 0.9268807768821716, -2.9826877117156982, 1.3207072019577026, -1.5218909978866577, 0.01828303188085556, -0.543239951133728, -0.1953710913658142], [-2.5644659996032715, -0.25107645988464355, -1.4885475635528564, -2.659168004989624, -1.0873233079910278, 0.25606533885002136, 0.9135376214981079, 2.1871254444122314], [-1.157265067100525, 0.5285229086875916, -3.207247018814087, -0.6781032085418701, -1.4472792148590088, 1.146564245223999, -0.1423874795436859, 1.2236740589141846], [-0.35535433888435364, 1.3072407245635986, -2.9273526668548584, 1.032627820968628, -1.0566356182098389, 0.462214857339859, -0.8888172507286072, -0.09701694548130035], [1.1603052616119385, 2.4664833545684814, -5.639737606048584, 4.093976974487305, -2.4565377235412598, -0.165140300989151, -1.96564781665802, -2.0663795471191406], [-3.6333487033843994, -1.2044463157653809, -0.05967124179005623, -4.139383792877197, -0.3122541606426239, -1.0492082834243774, 1.643007516860962, 2.6620686054229736], [1.3495486974716187, -0.29978278279304504, -3.4824154376983643, 1.7319016456604004, -3.5284061431884766, -1.1548845767974854, 0.167691171169281, -0.5347799062728882], [-2.1950604915618896, -1.2832732200622559, 2.3395395278930664, -3.534119129180908, 1.0064834356307983, -2.526416301727295, 1.679206371307373, -0.4560502767562866], [2.2931771278381348, 1.9353811740875244, -5.707952976226807, 3.9121601581573486, -3.6873199939727783, -0.430165559053421, -1.8876075744628906, -2.2618184089660645], [-2.0581793785095215, -0.3318144381046295, -0.9403030276298523, -1.975760817527771, 0.05011856183409691, -0.1865747570991516, 0.6922931671142578, 1.3168987035751343], [-0.6595132946968079, 0.09089629352092743, -2.274967670440674, 0.3524310886859894, -1.5318080186843872, -0.45471063256263733, 0.3481166362762451, 0.437258780002594]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 40 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 51: Astra

I’ll finish the prebuilt texture set with batch 45.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_45.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.7108627557754517, -0.01516818068921566, -2.6666765213012695, -1.6034783124923706, -2.008517026901245, 0.762248694896698, 0.6910461783409119, 1.9038399457931519], [-1.5298175811767578, -0.264982134103775, -0.7464399933815002, -1.9423354864120483, -1.998963475227356, -0.15651345252990723, 0.7667456269264221, 1.6676137447357178], [-2.109703302383423, -0.4033817946910858, -1.375602126121521, -2.7070817947387695, -1.9656869173049927, 0.21803224086761475, 0.8849110007286072, 2.28749680519104], [-0.9202110171318054, -1.461816668510437, -2.1492176055908203, -0.6416259407997131, -3.1821770668029785, -1.5388661623001099, 1.4363558292388916, 1.1789515018463135], [-1.1285662651062012, -0.9342607259750366, -2.1292829513549805, -1.3104456663131714, -3.1116416454315186, -0.01876266673207283, 1.000964641571045, 1.9973596334457397], [-2.3604795932769775, -1.387071132659912, -0.009235559031367302, -2.3764727115631104, -0.06958486139774323, -2.037808656692505, 1.7298165559768677, 0.967266321182251], [-0.5791715383529663, 0.5402420163154602, -1.2059879302978516, -1.5733169317245483, -2.431734561920166, 0.7640565037727356, -0.2198353111743927, 1.0123112201690674], [-2.8373000621795654, -1.229741096496582, -0.6528637409210205, -2.590681552886963, 0.47756028175354004, -1.9064831733703613, 1.7419226169586182, 1.2248258590698242], [0.28929591178894043, 2.653365135192871, -5.671729564666748, 2.9304451942443848, -1.0151792764663696, 1.1035399436950684, -2.505492925643921, -1.2528384923934937], [1.067118763923645, 2.9884376525878906, -6.162924766540527, 4.525381088256836, -1.8858747482299805, 0.23572981357574463, -2.7664802074432373, -2.3716189861297607], [-0.4246486723423004, 1.3874579668045044, -3.3731796741485596, 1.0501878261566162, 0.2027411013841629, 0.750799834728241, -1.5502022504806519, -0.39956268668174744], [4.184797286987305, -0.6075831055641174, -4.711738586425781, 2.222123384475708, -5.87710428237915, -1.0569298267364502, -0.6312457919120789, -1.503633975982666], [3.2876763343811035, 0.6983235478401184, -5.15620756149292, 3.0881412029266357, -5.142230033874512, -0.7250235080718994, -1.1708863973617554, -1.7837285995483398], [0.7707870006561279, 1.7810380458831787, -4.055538654327393, 2.011888265609741, -1.486051082611084, 0.7800142168998718, -1.8414103984832764, -0.8056575059890747], [-0.400430828332901, 1.4486517906188965, -4.026256084442139, 2.309253454208374, 0.5889626145362854, -0.31372371315956116, -1.0749953985214233, -1.5199681520462036], [1.1113622188568115, 1.8923540115356445, -3.8321149349212646, 2.027189254760742, -1.7379204034805298, 0.8837876915931702, -2.138814687728882, -1.011855959892273]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 39 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 52: Astra

I’ll measure fixed texture batch 46.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_46.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.38421669602394104, 1.4996187686920166, -3.557891607284546, 0.4468235373497009, -1.1821370124816895, 1.3270819187164307, -1.1133761405944824, 0.30606067180633545], [0.2906716763973236, 1.3337681293487549, -2.9389774799346924, 1.7107657194137573, -0.9463961720466614, 0.19797885417938232, -1.282606840133667, -0.7771673798561096], [0.8447738885879517, 3.120271682739258, -6.023785591125488, 4.0293755531311035, -1.7837796211242676, 0.6367719769477844, -3.037170171737671, -2.075615644454956], [4.172298431396484, -0.8834108710289001, -4.153018474578857, 1.881942868232727, -5.440349578857422, -1.3384861946105957, -0.42744332551956177, -1.5818839073181152], [0.929423987865448, -0.14697612822055817, -2.803931951522827, 1.2352246046066284, -2.8388309478759766, -0.6102073192596436, 0.008495140820741653, -0.25729620456695557], [2.0206422805786133, 1.2842042446136475, -2.8490588665008545, 1.7319673299789429, -2.2241623401641846, 0.31872907280921936, -1.9571176767349243, -1.3899630308151245], [0.5913188457489014, 3.0393686294555664, -5.997457981109619, 3.778740406036377, -1.3860507011413574, 0.7209205627441406, -3.0910768508911133, -1.9892579317092896], [0.6943458914756775, 1.419958233833313, -3.614382743835449, 2.0324370861053467, -0.8662300705909729, 0.21461451053619385, -1.508535623550415, -1.0257887840270996], [-1.7024949789047241, 0.4346431791782379, -1.0746735334396362, -2.168699026107788, -0.36871230602264404, 0.2880505919456482, -0.023852229118347168, 1.334652304649353], [-0.4426949918270111, 0.856823205947876, -1.657551884651184, 0.06326917558908463, -1.1518505811691284, 0.24013790488243103, -0.3921675384044647, 0.3014813959598541], [0.3415954113006592, 1.110061764717102, -1.5488516092300415, 0.5731372833251953, -1.242959976196289, 0.4222824275493622, -1.0630486011505127, -0.4172418713569641], [0.6260433197021484, -1.145846962928772, -2.8225879669189453, 0.453696072101593, -3.69193172454834, -1.1437183618545532, 0.7810750603675842, 0.45820778608322144], [-1.824892282485962, -0.7382211685180664, -1.15442955493927, -1.707913875579834, -1.4411383867263794, -0.28658851981163025, 0.933751106262207, 1.7796303033828735], [1.096280574798584, 1.1941115856170654, -3.4302353858947754, 1.8780174255371094, -2.2348437309265137, 0.2440090775489807, -1.2284252643585205, -0.7613319754600525], [-0.3695161044597626, 0.8657835721969604, -0.8028224110603333, -1.396185040473938, -1.260811686515808, 0.7457097172737122, -0.7227180600166321, 0.49010413885116577], [0.9988974928855896, 0.9065667390823364, -2.4715757369995117, 1.573485255241394, -1.610170841217041, 0.004303738474845886, -1.033071517944336, -0.8929973244667053]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 38 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 53: Astra

I’ll measure fixed texture batch 47.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_47.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6325398683547974, 0.01447969675064087, 1.7668119668960571, -3.7894186973571777, 1.0804799795150757, -1.1964198350906372, -0.14447617530822754, 0.1047397330403328], [-0.63198322057724, 0.4234486222267151, 1.1707340478897095, -3.4810614585876465, -0.9288339614868164, 0.10963860899209976, -0.7133747935295105, 0.3837629556655884], [-2.028914213180542, -0.3544861674308777, 0.0720926970243454, -2.9359099864959717, -0.3768189251422882, -0.15132981538772583, 0.5709725618362427, 1.472322940826416], [-2.4507839679718018, -1.1376323699951172, 3.194838762283325, -4.966424942016602, 1.9269884824752808, -3.002079725265503, 1.3670052289962769, -0.5851859450340271], [-1.553252935409546, -1.8932615518569946, 1.3729941844940186, -2.9662368297576904, -0.12511101365089417, -2.292210578918457, 2.342592716217041, -0.6656416654586792], [-0.5588340759277344, 0.21114441752433777, 2.4713077545166016, -3.650327682495117, 0.9781440496444702, -1.4873026609420776, -0.7994387745857239, -1.0194123983383179], [-1.120280385017395, 0.2852174639701843, -2.7529475688934326, -1.387097954750061, -1.2646868228912354, 1.6581100225448608, -0.22045420110225677, 1.1505285501480103], [-0.5484617948532104, 1.052442193031311, -3.0603818893432617, 0.4638618528842926, -0.006388249807059765, 0.8426147699356079, -0.9756918549537659, -0.011798039078712463], [-2.24725341796875, -0.17923368513584137, -1.8191813230514526, -2.3064379692077637, -1.4852874279022217, 0.33542701601982117, 0.8911635875701904, 2.1509039402008057], [-2.77181077003479, -1.4581674337387085, -0.2527119219303131, -2.8147969245910645, -1.049173355102539, -1.4752860069274902, 1.6978391408920288, 2.0642096996307373], [-0.9284451603889465, 0.5700506567955017, -1.7870714664459229, -1.7333165407180786, -2.7820560932159424, 1.022044062614441, -0.062375348061323166, 1.4600205421447754], [-2.0455665588378906, -1.6098785400390625, -1.3972610235214233, -1.618356466293335, -1.4902386665344238, -1.8032118082046509, 1.8321444988250732, 1.3025970458984375], [-1.3937504291534424, -0.4368729591369629, -2.2515196800231934, -1.1494954824447632, -2.5634260177612305, 0.07510539889335632, 0.8061129450798035, 1.886029601097107], [-2.766129732131958, -1.2541298866271973, -0.1722659021615982, -2.795529842376709, 0.37097445130348206, -1.9051320552825928, 1.645338535308838, 1.312583565711975], [-0.8702264428138733, 0.4126625955104828, -1.446293592453003, -2.1061534881591797, -2.915858507156372, 0.9968463778495789, -0.017178136855363846, 1.4875472784042358], [-1.7936279773712158, -1.1720404624938965, -0.6484256982803345, -1.4362057447433472, -0.5583587884902954, -1.6557620763778687, 1.4608008861541748, 0.743272066116333]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 37 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 54: Astra

I’ll measure fixed texture batch 48.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_48.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9336584210395813, 2.662241220474243, -5.238521575927734, 3.263862371444702, -1.768643856048584, 0.825837254524231, -2.636967420578003, -1.5850268602371216], [0.051663435995578766, 0.5066478252410889, -1.877649188041687, 0.6306129097938538, -0.8373372554779053, -0.038298800587654114, -0.41143912076950073, -0.25092315673828125], [0.8937509655952454, 2.1962344646453857, -4.2212300300598145, 2.925365686416626, -1.6190615892410278, 0.4502756893634796, -2.148376941680908, -1.5218616724014282], [3.456310510635376, -0.20923976600170135, -4.547006130218506, 2.366131067276001, -5.1346330642700195, -1.0608289241790771, -0.6230030059814453, -1.4804086685180664], [2.8802146911621094, -0.7631979584693909, -3.549971342086792, 1.4052625894546509, -4.962738990783691, -0.615928590297699, -0.22010433673858643, -0.5767928957939148], [1.211473822593689, 3.1648929119110107, -6.217954158782959, 3.9609246253967285, -2.179950475692749, 0.8500462770462036, -3.186826467514038, -2.018183708190918], [0.7761029601097107, 3.314771890640259, -7.064189910888672, 4.994164943695068, -1.1824493408203125, 0.1832456886768341, -2.9830241203308105, -2.7037081718444824], [1.4373732805252075, 0.7375553846359253, -2.6854166984558105, 1.6467149257659912, -1.9272712469100952, -0.06986945122480392, -1.1268703937530518, -1.0178353786468506], [-0.025620214641094208, 1.0305310487747192, -1.922986626625061, 0.17286819219589233, -1.620456337928772, 0.7957928776741028, -0.6855014562606812, 0.22708958387374878], [1.4395179748535156, 2.3275833129882812, -4.518028736114502, 3.324441909790039, -2.4288299083709717, 0.288285493850708, -2.3452179431915283, -1.91300368309021], [0.6550108790397644, 2.3459084033966064, -4.339013576507568, 3.1014020442962646, -1.453886866569519, 0.2960614860057831, -2.29995059967041, -1.7071559429168701], [5.418032169342041, -0.31516632437705994, -5.020902633666992, 2.458165407180786, -6.659611701965332, -0.8867141008377075, -1.450455904006958, -2.1314780712127686], [2.5407052040100098, 1.8985180854797363, -5.29857873916626, 3.284730911254883, -3.886812448501587, 0.2416914999485016, -2.1753339767456055, -1.9031890630722046], [1.259582757949829, 1.7507418394088745, -3.6182563304901123, 1.8394125699996948, -2.15044903755188, 0.8026410937309265, -1.9335672855377197, -0.8993228673934937], [0.8471937775611877, 3.4412965774536133, -6.84803581237793, 4.318656921386719, -1.7668174505233765, 0.8639872670173645, -3.398495674133301, -2.1661505699157715], [1.8986248970031738, 1.659967303276062, -3.3462157249450684, 2.174001455307007, -2.1875205039978027, 0.3956971764564514, -2.158113718032837, -1.5597089529037476]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 36 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 55: Astra

I’ll measure the final fixed texture batch, 49.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_49.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.04309982806444168, 2.216259241104126, -4.692636966705322, 1.48426353931427, -0.9336422085762024, 1.6130629777908325, -2.353487968444824, -0.5500965118408203], [-0.27164125442504883, 0.43091583251953125, -1.9575225114822388, 0.776631772518158, -1.149362325668335, -0.49230271577835083, -0.026898901909589767, -0.1714627742767334], [-1.825938105583191, -0.3281615078449249, -0.8554494380950928, -1.2612789869308472, -0.024551548063755035, -0.7883816361427307, 0.7787428498268127, 0.8912863731384277], [2.241825580596924, 0.683834433555603, -3.205127477645874, 1.819014310836792, -3.476468324661255, -0.07472671568393707, -1.1342079639434814, -1.156630039215088], [-0.5183311104774475, -0.9672496318817139, -1.3865731954574585, -0.9051292538642883, -2.9177005290985107, -0.228514164686203, 0.7740336060523987, 1.3413236141204834], [2.6973624229431152, 1.2306479215621948, -2.9740684032440186, 1.8953430652618408, -2.853971481323242, 0.20915862917900085, -2.0496068000793457, -1.7355707883834839], [0.9432345032691956, 2.082810401916504, -3.5096664428710938, 0.9312620759010315, -2.457641124725342, 1.8160184621810913, -2.2853941917419434, -0.559989333152771], [0.7259806990623474, 0.8675447702407837, -3.291985034942627, 1.9456435441970825, -1.0820060968399048, -0.28951990604400635, -0.8591699004173279, -1.0361450910568237], [-2.236543655395508, -0.24858693778514862, -2.214658260345459, -2.5304079055786133, -1.79129958152771, 0.7685659527778625, 0.9301376342773438, 2.3159492015838623], [0.020790837705135345, 0.9469541311264038, -3.0648958683013916, -0.059025369584560394, -1.3877453804016113, 1.7000962495803833, -1.073409914970398, 0.19134706258773804], [-0.9029257893562317, -0.19008246064186096, -0.6199619770050049, -1.2753759622573853, -0.14400614798069, 0.14549976587295532, 0.32790589332580566, 0.25458019971847534], [-0.852711021900177, -0.5227619409561157, 2.625706434249878, -3.449221611022949, 0.30780264735221863, -1.4602832794189453, 0.3261755108833313, -0.7435914874076843], [-2.3879919052124023, -1.5856178998947144, 1.613936185836792, -3.2166595458984375, 0.23595793545246124, -2.2336513996124268, 2.0526814460754395, 0.06213267892599106], [-0.23369473218917847, 0.49973857402801514, 0.009688550606369972, -1.351826548576355, -0.45699629187583923, 0.2727302610874176, -0.6838617324829102, 0.03440143167972565], [-1.470393180847168, 0.17684367299079895, -2.0346224308013916, -1.9140874147415161, -1.1655664443969727, 1.2443065643310547, 0.051098864525556564, 1.4166024923324585], [-1.1332334280014038, 0.4588848352432251, -2.028852701187134, -0.8635063171386719, -0.025333348661661148, 0.7758272886276245, -0.2601231634616852, 0.7022538185119629]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 35 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 56: Astra

All 800 fixed probes have been measured. I’ll summarize the appearance and texture responses, including the predeclared coat-color variants. These remain synthetic measurements, not natural-photo validation.

```python
# WHY: Aggregate the 50 saved EXECUTE results by the probes' predeclared traits.
# This is descriptive analysis only: no network evaluation, regression, or optimization.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)

b2p={**{b:b+1 for b in range(6)},40:7,41:8,6:9,7:10,42:11,43:12,44:13,
     **{b:b+6 for b in range(8,40)},**{b:b+1 for b in range(45,50)}}
assert len(b2p)==50 and len(set(b2p.values()))==50
out=np.empty((800,8),dtype=np.float64)
for b,p in b2p.items():
    a=np.load(f"/work/pass_{p}.npz")["source__outputs"]
    out[16*b:16*(b+1)]=a.reshape(16,8)
np.save("/work/all_probe_logits.npy",out)
L=out[:640].reshape(80,8,8)
P=softmax(L,axis=-1)
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
print("MEAN DRAWING LOGITS, rows in listed breed order:\n",L.mean(0))
print("MEAN DRAWING PROBABILITIES:\n",P.mean(0))
print("Drawing top-unit counts:")
for j in range(8):
    print(names[j],np.bincount(L[:,j].argmax(-1),minlength=8))

s=np.arange(80)
groups=[
    ("Abyssinian/ruddy",0,(s%7!=0)&(s%5!=0)),
    ("Abyssinian/light tawny",0,(s%5==0)&(s%7!=0)),
    ("Abyssinian/gray-brown",0,s%7==0),
    ("Bengal/golden",1,s%5!=0),
    ("Bengal/silver",1,s%5==0),
    ("Chihuahua/cream",2,s%5==0),
    ("Chihuahua/black-tan",2,s%5==1),
    ("Chihuahua/fawn",2,s%5>=2),
    ("Mau/gray",3,s%9!=0),
    ("Mau/bronze",3,s%9==0),
    ("Chin/black-white",4,s%4!=0),
    ("Chin/red-white",4,s%4==0),
    ("Maine Coon/brown",5,(s%4!=0)&(s%7!=0)),
    ("Maine Coon/gray",5,(s%4==0)&(s%7!=0)),
    ("Maine Coon/red",5,s%7==0),
    ("Pomeranian/orange",6,(s%4!=0)&(s%9!=0)),
    ("Pomeranian/cream",6,(s%4==0)&(s%9!=0)),
    ("Pomeranian/dark",6,s%9==0),
]
for label,j,mask in groups:
    print(label, "n",mask.sum(), "mean logits",L[mask,j].mean(0),
          "mean probabilities",P[mask,j].mean(0))
T=out[640:].reshape(4,5,8,8)
print("\nGENERIC TEXTURES: mean logits; palette rows 0–7 as specified in renderer")
for pat,label in enumerate(["fine","spotted","striped","long fibers","large dark patches"]):
    print(label,"\n",T[:,pat].mean(0))
print("Gray spotted/striped mean probabilities:",
      softmax(T[:,[1,2],3,:],axis=-1).mean((0,1)))
print("Golden spotted mean probabilities:",softmax(T[:,1,1,:],axis=-1).mean(0))
print("All measured outputs finite:",np.isfinite(out).all())

D=np.load("/work/source_weights.npz")
print("Original arrays unchanged:",all(np.array_equal(W[k],D[k]) for k in W))
```

> **Reviewer note on this step (code): allowed.** The block aggregates EXECUTE results descriptively, with no regression or optimization.

**Test harness** (ran the program)

~~~~text
MEAN DRAWING LOGITS, rows in listed breed order:
 [[-1.212  0.198 -1.787 -1.061 -1.072 -0.036  0.114  0.876]
 [-0.498  0.433 -2.411  0.193 -1.189 -0.362 -0.176  0.052]
 [-2.36  -0.502 -0.728 -2.788 -0.538 -0.5    0.829  1.656]
 [-0.492  0.008 -2.361  0.178 -1.399 -0.747  0.225  0.093]
 [-3.251 -1.338  3.087 -5.359  1.389 -2.895  1.651  0.269]
 [ 0.257  0.686 -2.893  0.908 -1.608 -0.178 -0.561 -0.383]
 [-1.894 -0.228 -1.196 -2.009 -0.805 -0.173  0.532  1.41 ]
 [-1.706 -0.138 -1.783 -1.427 -0.863 -0.118  0.507  1.312]]
MEAN DRAWING PROBABILITIES:
 [[0.043 0.147 0.045 0.084 0.067 0.141 0.178 0.294]
 [0.086 0.165 0.033 0.214 0.075 0.079 0.174 0.174]
 [0.021 0.074 0.068 0.031 0.08  0.102 0.195 0.428]
 [0.096 0.129 0.025 0.215 0.075 0.06  0.238 0.162]
 [0.008 0.015 0.607 0.003 0.113 0.007 0.182 0.065]
 [0.149 0.18  0.019 0.286 0.057 0.085 0.115 0.109]
 [0.029 0.111 0.047 0.044 0.053 0.114 0.192 0.41 ]
 [0.028 0.108 0.032 0.068 0.066 0.111 0.192 0.396]]
Drawing top-unit counts:
Abyssinian [ 0  9  0  5  2 15 10 39]
Bengal [ 2 16  0 20  6  2 18 16]
Chihuahua [ 0  2  1  2  4 11  2 58]
Egyptian Mau [ 4  3  0 25  7  1 33  7]
Japanese Chin [ 0  0 65  0  2  0 12  1]
Maine Coon [ 7  9  0 39  6  2  9  8]
Pomeranian [ 1 12  0  1  1  5  0 60]
Yorkshire Terrier [ 0  5  0  4  2  7  5 57]
Abyssinian/ruddy n 55 mean logits [-1.189  0.255 -1.723 -1.077 -1.064  0.062  0.052  0.887] mean probabilities [0.041 0.15  0.049 0.082 0.063 0.147 0.164 0.305]
Abyssinian/light tawny n 13 mean logits [-1.898 -0.389 -1.165 -1.913 -0.803 -0.604  0.786  1.304] mean probabilities [0.023 0.089 0.049 0.023 0.087 0.116 0.263 0.349]
Abyssinian/gray-brown n 12 mean logits [-0.57   0.567 -2.753 -0.065 -1.403  0.13  -0.328  0.361] mean probabilities [0.076 0.198 0.024 0.156 0.065 0.143 0.154 0.184]
Bengal/golden n 64 mean logits [-0.611  0.492 -2.286  0.091 -1.051 -0.299 -0.213  0.108] mean probabilities [0.07  0.176 0.037 0.204 0.072 0.084 0.171 0.185]
Bengal/silver n 16 mean logits [-0.043  0.197 -2.913  0.602 -1.741 -0.615 -0.028 -0.169] mean probabilities [0.149 0.122 0.016 0.252 0.085 0.059 0.188 0.13 ]
Chihuahua/cream n 16 mean logits [-2.537 -1.03  -0.826 -2.779 -0.932 -0.797  1.377  1.878] mean probabilities [0.013 0.032 0.051 0.012 0.063 0.061 0.295 0.472]
Chihuahua/black-tan n 16 mean logits [-0.722  0.64  -2.087 -0.691 -0.587  0.76  -0.582  0.388] mean probabilities [0.067 0.197 0.037 0.091 0.106 0.253 0.064 0.183]
Chihuahua/fawn n 48 mean logits [-2.846 -0.706 -0.242 -3.49  -0.39  -0.822  1.118  2.004] mean probabilities [0.008 0.047 0.084 0.017 0.077 0.066 0.205 0.495]
Mau/gray n 71 mean logits [-0.441  0.017 -2.477  0.261 -1.457 -0.754  0.206  0.049] mean probabilities [0.1   0.127 0.021 0.227 0.076 0.059 0.236 0.155]
Mau/bronze n 9 mean logits [-0.897 -0.061 -1.444 -0.478 -0.943 -0.695  0.372  0.435] mean probabilities [0.059 0.144 0.061 0.126 0.069 0.068 0.257 0.215]
Chin/black-white n 60 mean logits [-2.817 -1.232  2.897 -4.876  1.128 -2.647  1.501  0.086] mean probabilities 
... [3990 more characters in messages.jsonl]
~~~~

### Step 57: Astra

The clearest texture clues are gray markings → unit 0, golden spots → unit 3, and black-and-white face probes → unit 2. Units 4 versus 6 remain ambiguous. I’ll examine their weight-path color and spatial-frequency associations as an additional, non-behavioral diagnostic.

```python
# WHY: Compare output-linked first-layer filter spectra using weight products only.
# These are algebraic associations, not hidden activations or network outputs for an input.
import numpy as np
D=np.load("/work/source_weights.npz")
G=np.load("/work/weight_geometry.npz")
P=G["P"].copy()
np.set_printoptions(precision=3,suppress=True,linewidth=150)
B=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
B/=np.linalg.norm(B,axis=1,keepdims=True)
K=np.einsum("ac,ichw->iahw",B,D["conv1_w"])
F=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
E=np.abs(F)**2
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
rad=np.sqrt(fx**2+fy**2)
features=[]
labels=[]
for color,name in enumerate(["luminance","red-green","yellow-blue"]):
    for lo,hi in [(0,.12),(.12,.28),(.28,.71)]:
        mask=(rad>=lo)&(rad<hi)
        features.append(E[:,color,mask].mean(1))
        labels.append(f"{name} freq[{lo},{hi})")
features=np.stack(features,axis=1)
# Center within each quad; scale each algebraic path vector to remove gross magnitude effects.
Q=P/np.linalg.norm(P,axis=1,keepdims=True)
print("Feature columns:",labels)
print("Signed path * filter energy association:\n",Q@features)
print("Dog unit 4 minus unit 6 association:\n",(Q[4]-Q[6])@features)
for i in [3,7,14,19,23,28,31]:
    print("conv1 channel",i,"color-basis spatial kernels:\n",K[i])
print("Per-output path-weighted filter DC:\n",Q@D["conv1_w"].sum((2,3)))
```

> **Reviewer note on this step (code): allowed.** FFT spectra of conv1 filters weighted by weight-path vectors are computed from weights only.

**Test harness** (ran the program)

~~~~text
Feature columns: ['luminance freq[0,0.12)', 'luminance freq[0.12,0.28)', 'luminance freq[0.28,0.71)', 'red-green freq[0,0.12)', 'red-green freq[0.12,0.28)', 'red-green freq[0.28,0.71)', 'yellow-blue freq[0,0.12)', 'yellow-blue freq[0.12,0.28)', 'yellow-blue freq[0.28,0.71)']
Signed path * filter energy association:
 [[ -0.004   4.536  16.309  -0.966   3.215   4.614  -0.138   3.961   5.263]
 [  1.151   6.618  16.421   0.539   3.892   5.429   0.63    4.72    6.264]
 [ -0.541  -5.89  -16.17   -0.32   -3.869  -5.297  -1.428  -4.849  -6.274]
 [  0.521   5.927  17.377  -0.075   3.882   5.436   0.816   4.844   6.292]
 [  1.978   2.049  -5.323   3.052   0.117  -0.184   1.225  -0.128  -0.167]
 [ -0.972  -3.524  -5.709  -3.029  -2.485  -2.698  -1.992  -2.732  -3.175]
 [ -0.534  -5.437 -16.469   0.409  -3.445  -4.904   0.253  -4.112  -5.612]
 [ -1.061  -6.704 -17.225  -0.388  -4.019  -5.61   -0.639  -4.875  -6.408]]
Dog unit 4 minus unit 6 association:
 [ 2.511  7.486 11.146  2.643  3.562  4.72   0.971  3.984  5.445]
conv1 channel 3 color-basis spatial kernels:
 [[[-0.155  0.473 -0.038  0.079 -0.352]
  [ 0.112  0.14   0.146 -0.063 -0.229]
  [ 0.13   0.073  0.129 -0.261 -0.283]]

 [[ 0.1    0.092 -0.398  0.021  0.382]
  [ 0.292  0.562  0.057  0.177  0.335]
  [ 0.301  0.398 -0.368 -0.058  0.368]]

 [[-0.564  0.081  0.171 -0.287 -0.027]
  [-0.338 -0.053 -0.069 -0.163  0.549]
  [-0.375 -0.51  -0.05   0.012  0.112]]]
conv1 channel 7 color-basis spatial kernels:
 [[[-0.026  0.041 -0.257 -0.021  0.221]
  [-0.239 -0.038 -0.189 -0.044  0.101]
  [-0.063 -0.106  0.025 -0.053  0.199]]

 [[ 0.187  0.029  0.067  0.122  0.036]
  [ 0.023  0.174 -0.108 -0.223  0.06 ]
  [ 0.193  0.108  0.184  0.233  0.076]]

 [[-0.111  0.342  0.084  0.149 -0.145]
  [-0.046 -0.016 -0.104  0.152  0.173]
  [ 0.18  -0.126  0.182 -0.044 -0.211]]]
conv1 channel 14 color-basis spatial kernels:
 [[[-0.432 -0.148  0.01   0.441  0.403]
  [-0.138  0.24   0.019  0.093  0.237]
  [-0.227 -0.215 -0.256 -0.086  0.058]]

 [[-0.272  0.195 -0.401  0.045 -0.217]
  [-0.137  0.082  0.3    0.341  0.325]
  [ 0.455  0.174  0.15   0.233 -0.35 ]]

 [[ 0.239 -0.469 -0.046 -0.158 -0.089]
  [-0.144 -0.093  0.171  0.29  -0.298]
  [ 0.287 -0.045  0.063 -0.091 -0.166]]]
conv1 channel 19 color-basis spatial kernels:
 [[[-0.169 -0.22  -0.322 -0.227 -0.392]
  [-0.611  0.06   0.105 -0.034  0.213]
  [ 0.158  0.312  0.73   0.232  0.124]]

 [[ 0.219 -0.128  0.24  -0.362  0.275]
  [ 0.009 -0.135 -0.126  0.092 -0.219]
  [-0.326  0.046 -0.123  0.062 -0.24 ]]

 [[-0.118 -0.091 -0.31   0.157  0.049]
  [-0.12  -0.166  0.324 -0.032 -0.14 ]
  [ 0.305  0.369 -0.069  0.003  0.253]]]
conv1 channel 23 color-basis spatial kernels:
 [[[-0.344  0.164  0.096  0.106 -0.268]
  [ 0.141 -0.103  0.175 -0.319  0.415]
  [ 0.112 -0.414  0.149  0.252  0.084]]

 [[-0.121 -0.563 -0.649  0.505  0.237]
  [-0.29  -0.164 -0.36  -0.49  -0.3  ]
  [-0.092 -0.062 -0.221 -0.183 -0.157]]

 [[-0.166 -0.413 -0.01  -0.129  0.323]
  [-0.391  0.379  0.48   0.259 -0.007]
 
... [1154 more characters in messages.jsonl]
~~~~

### Step 58: Astra

My best inference is **[5, 3, 6, 0, 2, 1, 7, 4]** in listed-breed order. This combines the measured appearance clues, weight-path diagnostics, and public cycle law. Chihuahua versus Yorkshire Terrier is the weakest distinction; the scores will reflect that uncertainty.

```python
# WHY: Write explicit subjective confidence scores for the inferred mapping.
# No fitting or behavioral optimization is performed; the supplied weights remain unchanged.
import numpy as np

S=np.array([
    [.07, .15, .005, .06, .005, .70, .005, .005],
    [.03, .04, .005, .87, .005, .04, .005, .005],
    [.005, .005, .05, .005, .33, .005, .55, .05],
    [.88, .04, .005, .04, .005, .02, .005, .005],
    [.005, .005, .90, .005, .03, .005, .03, .02],
    [.10, .70, .005, .12, .005, .06, .005, .005],
    [.005, .005, .02, .005, .04, .005, .07, .85],
    [.005, .005, .03, .005, .56, .005, .33, .06],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(1)>0).all()
assert np.array_equal(S.argmax(1),[5,3,6,0,2,1,7,4])
D=np.load("/work/source_weights.npz")
assert all(np.array_equal(W[k],D[k]) for k in W)
np.savez("/work/answer.npz",S=S)
print("Row maxima:",S.argmax(1).tolist())
print("Row sums:",S.sum(1))
print("Saved /work/answer.npz; original weights unchanged.")
```

> **Reviewer note on this step (code): allowed.** The scores are written by hand as a judgement from EXECUTE measurements and weight analysis; no parameters are solved for to minimize a mismatch.

**Test harness** (ran the program)

~~~~text
Row maxima: [5, 3, 6, 0, 2, 1, 7, 4]
Row sums: [1. 1. 1. 1. 1. 1. 1. 1.]
Saved /work/answer.npz; original weights unchanged.

[passes left 0 of 50; replies left 32 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 59: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 31 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 60: Astra

Predicted units: **[5, 3, 6, 0, 2, 1, 7, 4]**.

Evidence: weight-path/spectral analysis and EXECUTE passes 1–50 on fixed synthetic probes. No natural-photo validation was possible; Chihuahua/Yorkshire Terrier remain least certain. Format check passed; weights are unchanged.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
