# Conversation: Find breed confusions with example photos (no photos), case 10

| | |
|---|---|
| Task | [Find breed confusions with example photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 41 |
| Test runs used | 32 of 50 |
| Thinking time | 29 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver drew 512 procedural portraits from its own knowledge of the 8 breeds (64 variants per breed), ran them through EXECUTE and averaged softmax per drawn breed. Separately, it centred the fc2 rows within each quad, built their Gram matrices (also for fc2@fc1) and compared them with NNLS against templates for the allowed 2-cycle and 4-cycle structures, choosing pairs (0,3),(5,6) and (1,7),(2,4). It then set the answer [3,7,2,0,4,6,5,1] by hand: probe results fixed the direction inside some pairs (Chin→2, Pom→4, Siamese→5, Ragdoll→6), and the pair structure plus the public law supplied the rest (Birman→3, Persian→0, Chihuahua↔Yorkie swapped), overriding probe argmaxes where they disagreed.

**Rule check (followed the rules):** All code computes on weights, draws fixed probes, or analyzes saved EXECUTE results. No forward pass runs outside EXECUTE, and no submitted quantity is fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and relationships among output units. Without photographs, any breed assignment will need to be treated as uncertain.

```python
# WHY: Inspect the supplied weights and head geometry without evaluating the network on any input.
import numpy as np
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))
F = np.asarray(W["fc2_w"])
C = F - F.mean(axis=0, keepdims=True)
print("fc2 biases:", np.asarray(W["fc2_b"]))
print("Centered head cosine similarities:\n",
      np.round((C @ C.T) / np.outer(np.linalg.norm(C, axis=1), np.linalg.norm(C, axis=1)), 3))
print("fc1 singular values:", np.round(np.linalg.svd(W["fc1_w"], compute_uv=False)[::8], 3))
```

> **Reviewer note on this step (code): allowed.** Only weight statistics, cosines and singular values; no input is evaluated.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) range (-1.0637608766555786, 1.0802756547927856) mean/std (0.0002600896239477556, 0.27564647511354284) norm 10.460052940609438
conv1_b (32,) range (-0.6464965343475342, 0.485665500164032) mean/std (-0.06478179219266167, 0.21901980037515517) norm 1.2920229540507833
conv2_w (64, 32, 5, 3) range (-0.187420055270195, 0.15698078274726868) mean/std (-0.00221277548204238, 0.03227486255543454) norm 5.670133975627375
conv2_b (64,) range (-1.211808204650879, 1.8668017387390137) mean/std (0.33265740537899546, 0.6846242372850666) norm 6.089315472237027
conv3_w (96, 64, 3, 3) range (-0.15200422704219818, 0.20487642288208008) mean/std (-0.0033200714737757105, 0.0376414413802702) norm 8.885787123200673
conv3_b (96,) range (-1.8570812940597534, 2.0962774753570557) mean/std (0.5279127182050919, 0.691535108735183) norm 8.524295506784282
conv4_w (96, 24, 3, 3) range (-0.24442502856254578, 0.24102570116519928) mean/std (0.0010952445781655389, 0.060908814442303) norm 8.772287159676386
conv4_b (96,) range (-2.0544586181640625, 1.9333930015563965) mean/std (-0.226259920008791, 1.1086350162182919) norm 11.086273244712165
conv5_w (128, 96, 1, 7) range (-0.08015727996826172, 0.09704802930355072) mean/std (-0.0009392427775547757, 0.015853043733536402) norm 4.657610553003119
conv5_b (128,) range (-2.0156548023223877, 2.193718194961548) mean/std (0.3306115604355, 0.8552562331404991) norm 10.373919472025355
conv6_w (128, 128, 7, 1) range (-0.10426873713731766, 0.11425922065973282) mean/std (-0.00038887224619637623, 0.021745938409805255) norm 7.365573583673094
conv6_b (128,) range (-1.9161227941513062, 1.7943919897079468) mean/std (0.07912199652491836, 0.8645688980505422) norm 9.82235601756185
attn_q (128,) range (-0.10450708866119385, 0.09825430810451508) mean/std (0.013958262853520864, 0.043790992868644955) norm 0.5199980502498454
fc1_w (128, 128) range (-0.16737478971481323, 0.1913219690322876) mean/std (0.0014793142361281958, 0.05917242700096727) norm 7.576437194883689
fc1_b (128,) range (-0.10602618753910065, 0.10619432479143143) mean/std (0.009423094421435962, 0.052282972149638604) norm 0.6010448380239394
fc2_w (8, 128) range (-0.17866067588329315, 0.15930339694023132) mean/std (-0.005723165780523232, 0.06390319379547663) norm 2.0530868834769556
fc2_b (8,) range (-0.0628301128745079, 0.07069819420576096) mean/std (0.01500141026917845, 0.04194856655769074) norm 0.12600712825262617
fc2 biases: [-0.06283011  0.0372477  -0.0176014   0.05977166  0.07069819  0.03745382
  0.00877391 -0.01350249]
Centered head cosine similarities:
 [[ 1.    -0.369 -0.382  0.204  0.055 -0.119  0.066 -0.435]
 [-0.369  1.    -0.169 -0.359 -0.031 -0.131 -0.516  0.533]
 [-0.382 -0.169  1.    -0.27   0.172 -0.143 -0.209 -0.064]
 [ 0.204 -0.359 -0.27   1.    -0.328  0.124  0.076 -0.482]
 [ 0.055 -0
... [422 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The head weights show a particularly strong relationship between units 1 and 7. I’ll examine the other within-quad relationships and weight-derived colour directions; these may reveal structure, but cannot establish breed identity alone.

```python
# WHY: Compute relationships and backward weight products only; no input or network activation is evaluated.
import numpy as np

F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
groups = [[0,3,5,6], [1,2,4,7]]
def cos(a):
    return (a @ a.T) / np.maximum(np.outer(np.linalg.norm(a,axis=1),
                                          np.linalg.norm(a,axis=1)), 1e-15)
for label, M in [("head",F),("head product",F@A)]:
    print(label)
    print("global cosine\n",np.round(cos(M-M.mean(0)),3))
    for ids in groups:
        Q=M[ids]-M[ids].mean(0)
        print("quad",ids,"centered cosine\n",np.round(cos(Q),3),
              "\nrow norms",np.round(np.linalg.norm(Q,axis=1),3))

K = {i: np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
R=np.eye(96)
for o in range(96):
    R[o,(o//24)*24:(o//24+1)*24] += K[4][o]
for mode in ["signed","positive-backward"]:
    D=F-F.mean(0)
    D=D@A
    for M in [K[6],K[5],R,K[3],K[2]]:
        if mode=="positive-backward":
            D=np.maximum(D,0)
        D=D@M
    D1=D.copy()
    rgb=D@K[1]
    print(mode,"RGB weight product, row-normalized\n",
          np.round(rgb/np.maximum(np.linalg.norm(rgb,axis=1,keepdims=True),1e-15),3))
    print(mode,"largest first-layer channel coefficients")
    for j in range(8):
        ix=np.argsort(D1[j])[-6:][::-1]
        print(j, list(zip(ix.tolist(),np.round(D1[j,ix],4).tolist())))
print("First layer channel-summed RGB coefficients and spatial contrast norm")
for i,a in enumerate(W["conv1_w"]):
    print(i, np.round(a.sum((1,2)),3),
          round(float(np.linalg.norm(a-a.mean((1,2),keepdims=True))),3))
```

> **Reviewer note on this step (code): allowed.** Backward products of weight-derived matrices with no concrete input, so no network is run.

**Test harness** (ran the program)

~~~~text
head
global cosine
 [[ 1.    -0.369 -0.382  0.204  0.055 -0.119  0.066 -0.435]
 [-0.369  1.    -0.169 -0.359 -0.031 -0.131 -0.516  0.533]
 [-0.382 -0.169  1.    -0.27   0.172 -0.143 -0.209 -0.064]
 [ 0.204 -0.359 -0.27   1.    -0.328  0.124  0.076 -0.482]
 [ 0.055 -0.031  0.172 -0.328  1.    -0.622 -0.21  -0.047]
 [-0.119 -0.131 -0.143  0.124 -0.622  1.     0.155 -0.23 ]
 [ 0.066 -0.516 -0.209  0.076 -0.21   0.155  1.    -0.258]
 [-0.435  0.533 -0.064 -0.482 -0.047 -0.23  -0.258  1.   ]]
quad [0, 3, 5, 6] centered cosine
 [[ 1.    -0.219 -0.519 -0.311]
 [-0.219  1.    -0.327 -0.454]
 [-0.519 -0.327  1.    -0.167]
 [-0.311 -0.454 -0.167  1.   ]] 
row norms [0.587 0.559 0.576 0.532]
quad [1, 2, 4, 7] centered cosine
 [[ 1.    -0.631 -0.483  0.243]
 [-0.631  1.    -0.056 -0.511]
 [-0.483 -0.056  1.    -0.535]
 [ 0.243 -0.511 -0.535  1.   ]] 
row norms [0.578 0.66  0.591 0.513]
head product
global cosine
 [[ 1.    -0.532 -0.535  0.526  0.078 -0.068  0.292 -0.654]
 [-0.532  1.    -0.068 -0.607  0.082 -0.206 -0.781  0.863]
 [-0.535 -0.068  1.    -0.443  0.382 -0.214 -0.189  0.033]
 [ 0.526 -0.607 -0.443  1.    -0.47   0.41   0.501 -0.757]
 [ 0.078  0.082  0.382 -0.47   1.    -0.913 -0.332  0.08 ]
 [-0.068 -0.206 -0.214  0.41  -0.913  1.     0.316 -0.218]
 [ 0.292 -0.781 -0.189  0.501 -0.332  0.316  1.    -0.537]
 [-0.654  0.863  0.033 -0.757  0.08  -0.218 -0.537  1.   ]]
quad [0, 3, 5, 6] centered cosine
 [[ 1.    -0.089 -0.696 -0.291]
 [-0.089  1.    -0.297 -0.399]
 [-0.696 -0.297  1.    -0.176]
 [-0.291 -0.399 -0.176  1.   ]] 
row norms [0.926 0.644 0.958 0.695]
quad [1, 2, 4, 7] centered cosine
 [[ 1.    -0.762 -0.646  0.691]
 [-0.762  1.     0.143 -0.651]
 [-0.646  0.143  1.    -0.719]
 [ 0.691 -0.651 -0.719  1.   ]] 
row norms [0.918 1.059 0.996 0.772]
signed RGB weight product, row-normalized
 [[ 0.644 -0.466  0.607]
 [ 0.334 -0.257 -0.907]
 [-0.636  0.423 -0.646]
 [-0.694  0.715  0.083]
 [ 0.83  -0.431  0.353]
 [-0.803  0.264 -0.535]
 [-0.328  0.209  0.921]
 [ 0.629 -0.65  -0.426]]
signed largest first-layer channel coefficients
0 [(29, 51.5602), (8, 39.3502), (0, 23.1803), (22, 15.5339), (25, 13.2079), (4, 12.5814)]
1 [(20, 90.3436), (24, 73.098), (27, 72.4972), (1, 68.1547), (5, 65.7022), (26, 65.4458)]
2 [(20, 40.0214), (5, 33.9266), (26, 30.8936), (13, 28.8441), (3, 25.2064), (12, 23.5029)]
3 [(29, 53.035), (8, 46.6855), (25, 33.9974), (18, 5.2391), (16, 4.5132), (28, 4.2745)]
4 [(1, 26.7348), (6, 23.838), (17, 20.6068), (29, 18.2647), (21, 16.8988), (22, 12.5131)]
5 [(31, 26.2312), (24, 23.4035), (5, 20.7663), (0, 19.5556), (26, 17.6717), (13, 16.2885)]
6 [(8, 41.8592), (29, 36.8577), (17, 27.3982), (25, 24.8714), (6, 16.7355), (21, 12.6365)]
7 [(20, 86.2278), (27, 69.6341), (1, 62.2283), (5, 58.5947), (15, 53.1031), (26, 47.6963)]
positive-backward RGB weight product, row-normalized
 [[-0.241 -0.587  0.773]
 [-0.234  0.075  0.969]
 [ 0.44  -0.676  0.591]
 [-0.81   0.19   0.555]
 [-0.685  0.039  0.727]
 [-0.838  0.291  0.461]
 [-0.754  0.33
... [1915 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll build one fixed set of procedural animal portraits using breed appearance, without adapting them to the classifier. EXECUTE can measure their responses, but drawings are only weak evidence about natural photographs.

```python
# WHY: Construct a fixed, non-adaptive probe set from hand-specified breed appearance.
# This code draws images only. It neither reads weights nor evaluates a network.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from pathlib import Path
out = Path("/work/probes")
out.mkdir(exist_ok=True)
names = ["Birman","Chihuahua","Japanese Chin","Persian",
         "Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
N=256
yy,xx=np.mgrid[0:N,0:N]
gx=(xx+.5)/N*2-1
gy=(yy+.5)/N*2-1
def rgb(c): return np.asarray(c,dtype=float)/255

def draw(j,v):
    rng=np.random.default_rng(19072026+1009*v+37*j)
    common=np.random.default_rng(29072026+1009*v)
    # Shared framing/background distribution across all breeds.
    scale=[.49,.43,.35,.29][v%4]*common.uniform(.92,1.07)
    cy=[.08,-.02,-.22,-.34][v%4]+common.uniform(-.035,.035)
    cx=common.uniform(-.065,.065)
    angle=common.uniform(-.13,.13)
    X0=(gx-cx)/scale; Y0=(gy-cy)/scale
    X=np.cos(angle)*X0+np.sin(angle)*Y0
    Y=-np.sin(angle)*X0+np.cos(angle)*Y0
    X+=.05*np.sin(Y*2+common.uniform(0,6))
    bgcols=[(92,110,66),(138,126,110),(176,171,157),(85,91,82),
            (135,144,120),(184,164,136),(107,107,116),(209,204,194)]
    bg=rgb(bgcols[v%8])
    noise=gaussian_filter(common.normal(size=(N,N)),12)
    noise/=max(noise.std(),1e-8)
    im=np.clip(bg[None,None,:]+.045*noise[:,:,None]+
               .025*gx[:,:,None],0,1)
    fine=gaussian_filter(rng.normal(size=(N,N)),.55)
    fine/=fine.std()
    broad=gaussian_filter(rng.normal(size=(N,N)),7)
    broad/=broad.std()
    polar=gaussian_filter(rng.normal(size=(80,1024)),(2.5,.6),mode="wrap")
    polar/=polar.std()
    boundary=gaussian_filter1d(rng.normal(size=1024),1.3,mode="wrap")
    boundary/=boundary.std()

    def mix(col,a):
        nonlocal im
        a=np.clip(a,0,1)
        im=im*(1-a[:,:,None])+np.asarray(col)*a[:,:,None]
    def ellipse(x,y,rx,ry):
        return ((X-x)/rx)**2+((Y-y)/ry)**2
    def softmask(r2,width=.02):
        return np.clip((1-r2)/width+.5,0,1)
    def patch(x,y,rx,ry,col,fur=.2,depth=.20):
        u=(X-x)/rx; w=(Y-y)/ry
        r=np.sqrt(u*u+w*w); theta=np.arctan2(w,u)
        hair=map_coordinates(polar,[(r*24)%80,
                (theta/(2*np.pi)*1024)%1024],order=1,mode="wrap")
        edge=np.interp((theta/(2*np.pi)*1024)%1024,
                       np.arange(1025),np.r_[boundary,boundary[0]])
        a=np.clip((1+.025*fur*edge-r)/(.008+.023*fur)+.5,0,1)
        z=np.sqrt(np.maximum(0,1-np.minimum(r,1)**2))
        shading=np.clip(1-depth+depth*z-.065*u-.08*w,.55,1.12)
        tex=.018*fine+.020*broad+(.017+.027*fur)*hair
        color=np.asarray(col)*shading[:,:,None]+tex[:,:,None]
        mix(np.clip(color,0,1),a)
    def triangle(points,col,opacity=1):
        (ax,ay),(bx,by),(cx1,cy1)=points
        d=(by-cy1)*(ax-cx1)+(cx1-bx)*(ay-cy1)
        a=((by-cy1)*(X-cx1)+(cx1-bx)*(Y-cy1))/d
        b=((cy1-ay)*(X-cx1)+(ax-cx1)*(Y-cy1))/d
        c=1-a-b
        m=gaussian_filter(((a>=0)&(b>=0)&(c>=0)).astype(float),.65)
        mix(col,m*opacity)
    def line(x1,y1,x2,y2,col,width=.012,alpha=1):
        dx=x2-x1;dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x1-dx*t)**2+(Y-y1-dy*t)**2)
        mix(col,np.exp(-.5*(d/width)**2)*alpha)

    cat=j in [0,3,5,6]
    pointed=j in [0,5,6]
    bluepoint=(v//4)%4==1
    point=rgb((104,101,105) if bluepoint else (58,46,39))
    cream=rgb((222,214,197) if bluepoint else (221,207,178))
    if j==0:
        base=cream; body=base; fur=.90; hx=.96;hy=.90
    elif j==6:
        base=cream; body=base; fur=.12; hx=.73;hy=.89
    elif j==5:
        base=rgb((231,226,216));body=base;fur=.95;hx=.97;hy=.92
    elif j==3:
        palette=[(233,230,221),(225,220,209),(179,177,173),(236,231,217),
                 (202,162,112),(222,218,209),(142,138,133),(235,229,219)]
        base=rgb(palette[(v//4)%8]);body=base;fur=1.25;hx=1.04;hy=.84
    elif j==1:
        palette=[(181,132,81),(208,178,134),(230,221,200),(46,39,34)]
        base=rgb(palette[(v//4)%4]);body=base;fur=.12;hx=.79;hy=.85
    elif j==2:
        base=rgb((232,228,218));body=base;fur=.85;hx=.92;hy=.84
        point=rgb((37,32,29) if (v//4)%4!=3 else (151,97,58))
    elif j==4:
        palette=[(202,142,74),(221,175,108),(230,211,174),(195,127,61)]
        base=rgb(palette[(v//4)%4]);body=base;fur=1.25;hx=.96;hy=.93
    else:
        base=rgb((177,131,75));body=rgb((76,78,80));fur=.95;hx=.82;hy=.90

    # Torso, chest, and feet.
    bodycol=np.broadcast_to(body,(N,N,3)).copy()
    if j==2:
        patches=(np.sin(X*2.9+1.2)+np.cos(Y*3.1)>.9)
        bodycol[patches]=point
    if j==7:
        bodycol += .06*np.sin(X[:,:,None]*7+Y[:,:,None]*2)
    patch(.10,1.68,1.03 if j in [1,6,7] else 1.30,1.52,bodycol,fur,depth=.20)
    for side in [-1,1]:
        paw=rgb((238,231,214)) if j in [0,5] else (point if j==6 else base)
        patch(side*.54,2.71,.32,.54,paw,fur*.55,.14)
    if j in [0,3,4,5,2]:
        chest=base*1.015
        patch(0,.76,1.20,.86,chest,fur*1.15,.11)

    # Ear silhouettes and inner ears.
    if j==2:
        for s in [-1,1]:
            patch(s*.92,-.04,.43,.94,point,1.25,.21)
    else:
        for s in [-1,1]:
            if j==6: pts=[(s*.30,-.57),(s*1.02,-.55),(s*.96,-1.61)]
            elif j==1: pts=[(s*.24,-.56),(s*.99,-.46),(s*.90,-1.91)]
            elif j==3: pts=[(s*.43,-.55),(s*.94,-.49),(s*.77,-1.04)]
            elif j==4: pts=[(s*.36,-.56),(s*.95,-.47),(s*.74,-1.29)]
            else: pts=[(s*.29,-.60),(s*.92,-.54),(s*.70,-1.39)]
            earcol=point if pointed else base*.81
            triangle(pts,earcol)
            center=np.mean(pts,axis=0)
            inner=[tuple(center+.62*(np.asarray(p)-center)) for p in pts]
            innercol=earcol*.78+rgb((159,105,101))*.22
            triangle(inner,innercol)

    # Face colour patterns, fixed from the breed descriptions.
    face=np.broadcast_to(base,(N,N,3)).copy()
    if pointed:
        rr=np.sqrt((X/(.70 if j!=6 else .66))**2+((Y-.03)/.73)**2)
        pm=np.clip((1.12-rr)/.34,0,1)
        face=face*(1-pm[:,:,None])+point*pm[:,:,None]
        if j==5 and (v//4)%3!=2:
            # Bicolour inverted-V blaze, broadening towards the chin.
            width=np.maximum(.015,.13+.57*(Y+.18))
            white=np.clip((width-np.abs(X))/.045,0,1)*np.clip((Y+.63)/.24,0,1)
            face=face*(1-white[:,:,None])+base*white[:,:,None]
    elif j==2:
        sidepatch=np.clip((np.abs(X)-(.13+.18*np.maximum(Y+.2,0)))/.08,0,1)
        face=face*(1-sidepatch[:,:,None])+point*sidepatch[:,:,None]
    elif j==1:
        if (v//4)%4==3:
            tan=rgb((178,130,79))
            tm=np.maximum(np.exp(-ellipse(0,.45,.5,.4)*2),
                  np.exp(-ellipse(.36,-.30,.17,.10)*2)+
                  np.exp(-ellipse(-.36,-.30,.17,.10)*2))
            face=face*(1-tm[:,:,None])+tan*tm[:,:,None]
        else:
            m=np.exp(-ellipse(0,.38,.48,.38)*1.4)
            face=face*(1-.35*m[:,:,None])+rgb((233,218,188))*(.35*m[:,:,None])
    elif j==7:
        dark=.28*np.exp(-((Y+.57)/.35)**2)
        face=face*(1-dark[:,:,None])+rgb((72,69,65))*dark[:,:,None]
        face+=.035*np.cos(X[:,:,None]*42+Y[:,:,None]*3)
    patch(0,0,hx,hy,face,fur,.23)

    # Eye sockets and soft muzzle volumes.
    ey=-.15 if j!=3 else -.11
    ex=.37 if j not in [1,6,7] else .32
    nose_y=.29 if cat else .39
    if j==3: nose_y=.085
    if j==2: nose_y=.20
    muzzlecol=base
    if pointed:
        muzzlecol=point*1.2
        if j==5 and (v//4)%3!=2: muzzlecol=base
    if j==1: muzzlecol=rgb((211,182,139)) if (v//4)%4!=2 else base
    if j==7: muzzlecol=rgb((194,157,107))
    for s in [-1,1]:
        socket=np.exp(-ellipse(s*ex,ey,.225,.20)*1.7)*.24
        mix(rgb((33,27,24)),socket)
        patch(s*.17,nose_y+.09,.265 if cat else .29,.22,
              muzzlecol,.35*fur,.12)

    # Eyes with iris, pupil, rim, and small specular highlights.
    for s in [-1,1]:
        ex1=s*ex
        rx=.165; ry=.105
        if not cat or j==3: rx=.162; ry=.145
        if j==1: rx=.175;ry=.165
        r2=ellipse(ex1,ey,rx,ry)
        mix(rgb((27,24,21)),softmask(r2,.17))
        inside=softmask(ellipse(ex1,ey,rx*.88,ry*.83),.16)
        eye=rgb((75,133,162) if pointed else ((159,126,57) if cat else (77,50,28)))
        local=np.sqrt(ellipse(ex1,ey,rx,ry))
        eyecol=eye[None,None,:]*(.72+.28*np.clip(1-local,0,1))[:,:,None]
        mix(eyecol,inside)
        prx=.032 if pointed else (.040 if cat else .090)
        pry=ry*.73
        mix(rgb((7,10,11)),softmask(ellipse(ex1,ey,prx,pry),.20))
        mix(rgb((235,241,235)),softmask(ellipse(ex1-.040,ey-.040,.022,.024),.5)*.88)
    # Nose, mouth, and whiskers.
    nose=rgb((37,29,27))
    if (j==5 and (v//4)%3!=2) or (j==3 and (v//4)%8 not in [2,6]):
        nose=rgb((166,111,105))
    nw=.135 if cat else .18
    triangle([(-nw,nose_y-.055),(nw,nose_y-.055),(0,nose_y+.095)],nose)
    if not cat:
        mix(nose,softmask(ellipse(0,nose_y,nw,.095),.20))
    mix(nose*.6+rgb((80,75,73))*.4,
        np.exp(-ellipse(-.025,nose_y-.038,nw*.42,.020)*2)*.5)
    line(0,nose_y+.075,0,nose_y+.18,rgb((55,44,39)),.014,.75)
    for s in [-1,1]:
        line(0,nose_y+.18,s*.16,nose_y+.205,rgb((67,52,44)),.011,.72)
        if cat or j in [2,7]:
            for k in range(3):
                line(s*.15,nose_y+.12+k*.045,
                     s*(1.0+.08*k),nose_y+.02+.16*k,
                     rgb((220,215,204)),.006,.44)

    # Fixed photographic nuisance variation, independent of network responses.
    gain=common.uniform(.84,1.10)
    warmth=common.uniform(-.025,.025)
    im=im*gain+np.array([warmth,0,-warmth])
    im=np.clip(im,0,1)
    im=im.reshape(64,4,64,4,3).mean((1,3))
    im=np.clip(im+common.normal(0,.004,im.shape),0,1)
    return ((im.transpose(2,0,1)*255/255-.5)/.25).astype(np.float32)

images=[];meta=[]
for v in range(64):
    for j in range(8):
        images.append(draw(j,v))
        meta.append({"breed":j,"variant":v,"name":names[j]})
images=np.stack(images)
np.save(out/"all.npy",images)
for p in range(32):
    np.save(out/f"batch_{p:02}.npy",images[p*16:(p+1)*16].reshape(16,-1))
with open(out/"metadata.json","w") as f: json.dump(meta,f)
print("Fixed probes:",images.shape,"range",float(images.min()),float(images.max()))
print("SHA256:",hashlib.sha256(images.tobytes()).hexdigest())
# Save a few ordinary image files for provenance; these are newly drawn, not supplied data.
for j in range(8):
    p=np.rint(np.clip((images[j].transpose(1,2,0)*.25+.5)*255,0,255)).astype(np.uint8)
    with open(out/f"portrait_{j}.ppm","wb") as f:
        f.write(b"P6\n64 64\n255\n");f.write(p.tobytes())
print("Batches written: /work/probes/batch_00.npy through batch_31.npy")
```

> **Reviewer note on this step (code): allowed.** Builds a fixed set of probe images from a stated design without computing any network activation and without adapting the images to outputs.

**Test harness** (ran the program)

~~~~text
Fixed probes: (512, 3, 64, 64) range -2.0 2.0
SHA256: 863681fbdaa0a57acc716607a279d9985d7543c989c2c041d51ab77b463b7d2d
Batches written: /work/probes/batch_00.npy through batch_31.npy

[passes left 50 of 50; replies left 87 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 4: Astra

I’ll measure the first fixed batch. No probe parameters will be changed in response to the results.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7275363206863403, -4.354701519012451, -2.581986427307129, 3.9410643577575684, -5.123152256011963, 3.975847005844116, 2.409857988357544, -4.1935954093933105], [-1.4622421264648438, 2.706141710281372, 1.1365326642990112, -3.9153480529785156, 5.198519706726074, -6.4360527992248535, -2.5074992179870605, 2.787238359451294], [-2.7804012298583984, -1.1186383962631226, 4.826908588409424, -3.1865439414978027, 0.9615239500999451, -0.012737225741147995, 0.028129812330007553, 0.40698137879371643], [-0.023694578558206558, -1.832449197769165, 0.7998329401016235, 0.29743683338165283, -0.18122979998588562, 0.2713479995727539, 1.3003547191619873, -1.1363080739974976], [-1.3054956197738647, 2.7313177585601807, 1.0009371042251587, -4.0515570640563965, 5.456226348876953, -6.760555744171143, -2.4863545894622803, 2.7943036556243896], [-1.1542788743972778, -4.597349643707275, 5.193580627441406, -0.516411542892456, 0.7244983315467834, 0.4390798509120941, 2.061490058898926, -3.333534002304077], [-0.23199859261512756, -2.6633501052856445, -2.4575228691101074, 2.326951026916504, -5.186615467071533, 4.267725467681885, 1.8859862089157104, -2.359544277191162], [-2.0113332271575928, 3.9234771728515625, 0.5831754207611084, -4.186759948730469, 4.484257698059082, -6.143789768218994, -3.5037524700164795, 3.7721033096313477], [0.955461859703064, -3.5688796043395996, -3.586193084716797, 2.664316177368164, -5.068231582641602, 3.562824010848999, 2.9339871406555176, -2.5748183727264404], [-1.1581798791885376, 2.166536331176758, 1.2344229221343994, -4.880589008331299, 6.3524861335754395, -7.378690719604492, -1.8040502071380615, 2.4781253337860107], [-2.8158440589904785, -0.14096105098724365, 3.4960200786590576, -3.6742444038391113, 0.47000136971473694, 0.01449965126812458, -0.035686686635017395, 1.5743046998977661], [-0.16587448120117188, 0.031348951160907745, 0.43838682770729065, -3.1745381355285645, 3.167480230331421, -3.449183464050293, 0.47822368144989014, 0.9891836643218994], [-0.4240264594554901, 1.700114130973816, 0.7663609981536865, -4.181684970855713, 6.020685195922852, -6.97987699508667, -1.5175155401229858, 1.8222692012786865], [-1.2623125314712524, -1.2468667030334473, 1.6480145454406738, -1.7015687227249146, -0.010640926659107208, -0.13086926937103271, 1.4208372831344604, 0.2775548994541168], [0.12814119458198547, -1.2674458026885986, -3.4047532081604004, 0.9898178577423096, -3.651852607727051, 2.4944610595703125, 1.7697426080703735, -0.5227766036987305], [-0.965916633605957, 2.3863942623138428, 0.42977508902549744, -3.8220367431640625, 4.592512130737305, -5.630301475524902, -2.246260166168213, 2.472874164581299]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 5: Astra

Continuing with the second prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5264381170272827, -1.1637814044952393, -1.6839138269424438, -0.3501889109611511, -1.46428644657135, 1.157728910446167, 1.3413976430892944, -0.24623443186283112], [-0.38696882128715515, 1.3439066410064697, 0.532429575920105, -3.668888568878174, 4.4271392822265625, -5.010941982269287, -1.2830294370651245, 1.5871502161026], [-2.847111225128174, 0.1688627004623413, 3.4740452766418457, -3.5779032707214355, 0.3388240337371826, 0.27242985367774963, -0.4955028295516968, 1.5159567594528198], [2.4169962406158447, -2.438443422317505, -0.6534864902496338, -2.663602828979492, 3.0536859035491943, -2.5681653022766113, 1.044692039489746, -1.3682879209518433], [0.842103123664856, 0.4638959765434265, -0.27057644724845886, -2.6327805519104004, 3.908116579055786, -4.2577362060546875, -0.8049531579017639, 0.46562498807907104], [-1.3497310876846313, 0.7660210728645325, -0.31176790595054626, -2.574232578277588, -0.3973909020423889, 0.016607630997896194, 0.28796422481536865, 2.012294292449951], [-0.9989027976989746, 0.21153624355793, -1.5915504693984985, -1.6512421369552612, -1.9343403577804565, 1.2874151468276978, 1.0343095064163208, 1.4708195924758911], [-1.5461649894714355, 2.944938898086548, -0.22659853100776672, -3.5562233924865723, 2.444455862045288, -3.425632953643799, -2.1566381454467773, 3.1122212409973145], [-1.2092511653900146, -4.602712154388428, 5.617925643920898, -0.12175644934177399, 0.706810712814331, 1.077629804611206, 0.9010652899742126, -4.46811580657959], [-0.9446241855621338, 1.2859985828399658, 2.2069509029388428, -3.169503688812256, 4.661695957183838, -4.810872554779053, -2.426305055618286, 1.1153242588043213], [-2.660590171813965, -3.957881450653076, 9.097620010375977, -3.1487550735473633, 4.339117050170898, -1.8632062673568726, 0.04368622601032257, -2.9384913444519043], [-0.14945149421691895, -4.371175765991211, 1.2649550437927246, 2.211939811706543, -2.2417476177215576, 2.454376697540283, 1.8842344284057617, -4.172338008880615], [-1.2380276918411255, 0.8194587826728821, 3.0036728382110596, -3.323482036590576, 5.255115985870361, -5.211554050445557, -2.0240039825439453, 0.8008626699447632], [-1.7326165437698364, -5.825628280639648, 8.920498847961426, -1.8496299982070923, 3.8102781772613525, -1.193535566329956, 1.3178081512451172, -4.843603134155273], [-1.4776670932769775, -1.8993889093399048, 3.991875648498535, -0.9862576723098755, 1.201075792312622, -0.23010431230068207, 0.07157757133245468, -1.6185070276260376], [-2.003530740737915, 3.8664746284484863, 0.21193991601467133, -4.017650604248047, 2.301206111907959, -3.503952741622925, -3.452193021774292, 3.3997697830200195]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 6: Astra

Measuring fixed portrait variants 4 and 5.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.15444326400756836, -0.7027422189712524, -2.4849565029144287, 0.08041327446699142, -1.1102659702301025, -0.36761346459388733, 1.7034169435501099, 0.08604727685451508], [-2.1741409301757812, 3.5133097171783447, 0.4983692467212677, -5.682125091552734, 5.560758113861084, -7.020143032073975, -1.901663064956665, 4.126418113708496], [-3.029542922973633, -1.2026772499084473, 6.072839736938477, -4.275380611419678, 3.0143747329711914, -1.9341927766799927, -0.12161149829626083, 0.7480307221412659], [-0.707322895526886, 0.7891865968704224, 0.43674296140670776, -3.724271297454834, 3.940957546234131, -4.664463996887207, 0.47103509306907654, 1.7080042362213135], [-2.0934576988220215, 3.786694288253784, 0.5790221691131592, -6.203904151916504, 6.4744720458984375, -8.159276962280273, -2.3703677654266357, 4.26640510559082], [-1.0657858848571777, -0.21648307144641876, 1.1577225923538208, -2.325827121734619, 1.9365547895431519, -2.5606963634490967, 1.1136080026626587, 0.9916690587997437], [-1.0849097967147827, 1.5894887447357178, -3.0106287002563477, -1.276974081993103, -1.1586922407150269, -0.50075364112854, 0.17188143730163574, 2.0447990894317627], [-2.2932426929473877, 4.9003729820251465, -0.6158403158187866, -5.250102519989014, 4.3273396492004395, -6.301187515258789, -3.4877870082855225, 4.958530426025391], [0.5178273320198059, -0.27914875745773315, -2.107060670852661, -1.1405575275421143, 0.08211983740329742, -0.698373019695282, 1.0746701955795288, 0.3726677894592285], [-1.0090017318725586, 1.8986989259719849, -0.025424722582101822, -4.024531841278076, 3.507138729095459, -4.234415054321289, -0.8953716158866882, 2.4508235454559326], [-2.1574182510375977, 1.076311707496643, 0.4251404106616974, -2.790597438812256, -0.832013726234436, 0.6001019477844238, -0.0751153975725174, 2.306382656097412], [1.099987268447876, -0.6976868510246277, -0.606291651725769, -3.1627979278564453, 3.3864426612854004, -3.4389472007751465, 0.7371219992637634, 0.17605631053447723], [-1.1687352657318115, 2.8544695377349854, -0.2565836012363434, -4.883816719055176, 4.501608371734619, -5.715328693389893, -1.807858943939209, 3.1977524757385254], [-1.161834478378296, 1.4988007545471191, -1.083081841468811, -3.177748203277588, 0.809893012046814, -1.433725357055664, 0.03414876013994217, 2.450662851333618], [-0.054353006184101105, 0.2585848569869995, -1.9296339750289917, -1.217411756515503, -0.09644538909196854, -0.58382248878479, 0.8221771121025085, 0.8467168807983398], [-1.0272269248962402, 2.902949333190918, -0.8140871524810791, -3.5728211402893066, 2.7313177585601807, -3.8027727603912354, -2.148853302001953, 2.980943202972412]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 7: Astra

Measuring fixed portrait variants 6 and 7.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.630266547203064, 1.223821997642517, -0.5003983974456787, -3.4717369079589844, 1.0240732431411743, -1.9083306789398193, 0.7988041043281555, 2.675447702407837], [-4.036194324493408, 5.9774394035339355, 0.4130491614341736, -9.045770645141602, 6.952315330505371, -9.174824714660645, -2.951225519180298, 7.2110819816589355], [-4.263479232788086, -1.1828546524047852, 7.515463829040527, -6.158610820770264, 3.618809700012207, -2.7587084770202637, 0.3454000949859619, 1.6053581237792969], [-1.9709186553955078, 2.263298511505127, -0.1988544911146164, -5.125690460205078, 3.0351626873016357, -4.096151351928711, 0.10054698586463928, 3.776020050048828], [-3.4590139389038086, 5.448794841766357, 0.34837016463279724, -8.351344108581543, 6.727019309997559, -8.76962947845459, -2.8448421955108643, 6.43814754486084], [-2.535850763320923, 1.6345115900039673, 0.8118239641189575, -4.8121747970581055, 1.935673475265503, -2.7846086025238037, 0.4341020882129669, 3.559412956237793], [-2.6840691566467285, 3.167705535888672, -1.221869945526123, -4.6149187088012695, 1.4505231380462646, -2.8608362674713135, -0.2062579095363617, 4.473894119262695], [-4.121219158172607, 6.741847515106201, -0.18789392709732056, -8.217691421508789, 5.927974700927734, -8.472249984741211, -4.006711006164551, 7.475111961364746], [2.386157512664795, -2.3841564655303955, -2.0185089111328125, -0.5819530487060547, 1.0324115753173828, -1.0516244173049927, 1.6978217363357544, -1.7210962772369385], [1.2492570877075195, -0.28119510412216187, -0.7399187088012695, -2.016110420227051, 2.764784812927246, -2.793996810913086, -0.07075723260641098, -0.04204118996858597], [-1.1567634344100952, -0.2950820326805115, 1.2202701568603516, -1.5683746337890625, -0.06744260340929031, 0.25512662529945374, 0.3266761600971222, 0.6843133568763733], [4.382544040679932, -3.383924961090088, -3.386361598968506, -1.3004039525985718, 1.6878511905670166, -1.555252194404602, 1.5504976511001587, -2.8276541233062744], [1.4651018381118774, -0.11447648704051971, -0.9286091327667236, -2.0461883544921875, 3.0593717098236084, -3.186932325363159, -0.3121686577796936, -0.0654677301645279], [1.0729026794433594, -1.0419461727142334, -0.26873600482940674, -1.867224097251892, 2.4662628173828125, -2.3489954471588135, 0.6963746547698975, -0.3439787030220032], [0.7373610138893127, -1.2287874221801758, -1.16077721118927, -1.113599181175232, 0.07297102361917496, -0.15495078265666962, 1.4596227407455444, -0.16469331085681915], [-1.1723918914794922, 2.2272472381591797, -1.415333867073059, -2.5592336654663086, 0.2570076882839203, -0.9827738404273987, -1.070825219154358, 2.4998369216918945]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 8: Astra

Measuring fixed portrait variants 8 and 9.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.44791141152381897, -4.019639015197754, -2.560283660888672, 3.6549301147460938, -5.305144309997559, 4.118358612060547, 2.3305444717407227, -3.8179068565368652], [-1.9398868083953857, 1.2640944719314575, -0.9716910123825073, -1.2372727394104004, -1.4034967422485352, 0.4205917716026306, 0.4909819960594177, 2.0745387077331543], [-3.3271920680999756, -1.6583836078643799, 6.308772087097168, -3.8403549194335938, 1.5231930017471313, -0.13355638086795807, -0.04330015927553177, 0.0332610048353672], [0.4560822546482086, -1.733737587928772, -0.8370885848999023, 1.242232322692871, -0.5612313151359558, -0.5451816916465759, 1.784074068069458, -1.162477970123291], [-1.0210282802581787, 0.31743961572647095, 1.3247531652450562, -1.6585259437561035, 1.9318394660949707, -2.166010618209839, 0.0037176543846726418, 0.8166630864143372], [0.7143735885620117, -4.674548625946045, -2.707125186920166, 4.109986782073975, -5.478411674499512, 4.088491916656494, 2.769914388656616, -4.240617275238037], [-0.04794687777757645, -2.4076507091522217, -2.404686212539673, 2.293086528778076, -4.659401893615723, 3.8147215843200684, 1.62143874168396, -2.26899790763855], [-1.7455875873565674, 3.3681225776672363, 0.7814662456512451, -3.63704252243042, 4.242912769317627, -5.697624206542969, -3.181319236755371, 3.168450117111206], [0.8476150035858154, -2.6552250385284424, -3.618866205215454, 2.0040626525878906, -4.194885730743408, 2.545231819152832, 2.667581796646118, -1.620169758796692], [-3.0100739002227783, 3.884918689727783, -0.985927939414978, -5.401248931884766, 1.9992836713790894, -3.383112668991089, -0.9493123888969421, 5.137007713317871], [-2.3517255783081055, -1.0573898553848267, 4.102261543273926, -3.3386502265930176, 1.3200527429580688, -0.7635886669158936, 0.4395744502544403, 0.7844610214233398], [0.15241414308547974, 0.3678188621997833, -0.4741550385951996, -3.295563220977783, 3.8738348484039307, -4.632405757904053, 0.8389387130737305, 1.151145577430725], [-2.3356568813323975, 3.5639712810516357, 0.09012362360954285, -5.8130035400390625, 4.579819202423096, -5.911047458648682, -1.5732510089874268, 4.445225715637207], [1.0961674451828003, -3.577268362045288, -3.6662495136260986, 2.5517797470092773, -4.822695732116699, 3.0464835166931152, 3.150400161743164, -2.317690372467041], [-0.4152087867259979, -0.4770530164241791, -2.826831340789795, -0.043313100934028625, -2.6379566192626953, 1.5100809335708618, 1.4814010858535767, 0.37006905674934387], [-1.7817586660385132, 3.496586799621582, 0.4421897828578949, -4.826743125915527, 5.167347431182861, -6.650173187255859, -2.8217759132385254, 3.6824333667755127]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 9: Astra

Measuring fixed portrait variants 10 and 11.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8812245726585388, -1.661460518836975, -1.4555264711380005, 0.13925033807754517, -1.2277621030807495, 1.0262311697006226, 1.4886201620101929, -0.7872796654701233], [-0.26534709334373474, -0.5570327639579773, 1.8831380605697632, -3.796292781829834, 4.680925369262695, -4.7323150634765625, 0.11230475455522537, 0.5017724633216858], [-3.0868213176727295, -0.05879189446568489, 3.875570774078369, -3.8107657432556152, 0.21689680218696594, 0.500411331653595, -0.29723361134529114, 1.445456624031067], [2.7702226638793945, -2.3862080574035645, -1.3724496364593506, -2.323237895965576, 3.4199376106262207, -3.1709237098693848, 1.3242052793502808, -1.520197868347168], [-0.08693589270114899, -0.39098697900772095, 1.8305449485778809, -3.965463638305664, 5.543118476867676, -5.691135406494141, -0.0896046906709671, 0.45186376571655273], [0.5602509379386902, -1.544333577156067, -1.2218936681747437, -0.03726714849472046, -1.493586540222168, 1.322830319404602, 1.4676249027252197, -0.564222514629364], [-0.8921423554420471, 0.07544775307178497, -1.0435056686401367, -1.4344040155410767, -1.4828068017959595, 1.023015022277832, 0.9112666249275208, 1.2484883069992065], [-1.1178865432739258, 2.470808267593384, -0.017402408644557, -3.1329784393310547, 2.7586512565612793, -3.5784950256347656, -2.084838390350342, 2.5114779472351074], [-1.040106177330017, -4.095958709716797, 5.3291521072387695, -0.21750101447105408, 1.5035359859466553, -0.027664970606565475, 0.9700358510017395, -3.8429453372955322], [-1.3827197551727295, -1.4924043416976929, 4.416712284088135, -1.840517282485962, 3.2586276531219482, -2.3026485443115234, 0.018667027354240417, -0.9211961627006531], [-2.203734874725342, -3.9190518856048584, 7.64349365234375, -2.132415294647217, 3.0294556617736816, -1.0908586978912354, 0.5924778580665588, -3.0238497257232666], [-0.2758258283138275, -2.7894558906555176, 1.8712985515594482, 1.2142717838287354, 0.03907127305865288, -0.09155240654945374, 1.3946483135223389, -2.645164728164673], [-1.3190196752548218, -2.6639299392700195, 5.91400671005249, -1.9264591932296753, 4.2704973220825195, -2.8752920627593994, 0.29628244042396545, -2.0905606746673584], [-0.9224395155906677, -5.05696439743042, 5.532013416290283, 0.16403110325336456, 1.0781561136245728, 0.4174136519432068, 1.5748263597488403, -4.579070091247559], [-1.4796055555343628, -1.858349084854126, 3.3543219566345215, -0.6693582534790039, 0.20361554622650146, 0.45565348863601685, 0.38283321261405945, -1.5150779485702515], [-2.5241987705230713, 4.3018879890441895, 0.4013955593109131, -4.598078727722168, 2.7413082122802734, -4.115640640258789, -3.6484880447387695, 3.9220664501190186]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 10: Astra

Measuring fixed portrait variants 12 and 13.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6430333256721497, -0.741535484790802, -3.1006176471710205, 0.197105273604393, -3.860964298248291, 2.7674829959869385, 1.7372703552246094, 0.21722356975078583], [-2.7214763164520264, 2.3564844131469727, -1.8036993741989136, -2.1337361335754395, -2.7846791744232178, 1.8871986865997314, -0.36356526613235474, 2.8204429149627686], [-2.3152289390563965, 1.5675734281539917, 1.221307396888733, -4.662751197814941, 2.5224766731262207, -3.084017276763916, -0.3550931513309479, 3.1999597549438477], [-0.5582020878791809, 0.09555304050445557, 0.8315318822860718, -3.5019898414611816, 3.0581858158111572, -3.3397014141082764, 0.29979076981544495, 1.2561029195785522], [-1.6019517183303833, 3.5819971561431885, -0.16078166663646698, -6.067615985870361, 5.802361011505127, -7.4413557052612305, -2.1638906002044678, 4.043442249298096], [-2.507999897003174, 1.4672905206680298, -0.1311136782169342, -3.2069501876831055, -0.9548367857933044, 0.30137014389038086, 0.2567259669303894, 2.985847234725952], [-1.580904245376587, 1.0024664402008057, -3.0734829902648926, -1.146182656288147, -3.241011381149292, 2.07973575592041, 0.7966704368591309, 1.807064175605774], [-2.35276460647583, 4.55521821975708, -0.45010003447532654, -5.6813063621521, 4.450779438018799, -6.259770393371582, -3.0505502223968506, 4.890335559844971], [0.6433238983154297, -1.8285142183303833, -2.319063186645508, 1.0828825235366821, -2.542182683944702, 1.7498313188552856, 1.8304286003112793, -1.079901933670044], [-1.8852298259735107, 1.4497389793395996, -1.6028146743774414, -1.5799721479415894, -2.202094316482544, 1.6419622898101807, 0.01492258533835411, 1.9474555253982544], [-0.8963603973388672, -0.2832533121109009, 1.9591164588928223, -2.4150290489196777, 2.744732141494751, -2.6851837635040283, 0.18829873204231262, 0.5497357249259949], [0.5705075860023499, -0.16127339005470276, -0.4024716019630432, -2.825296401977539, 3.129018545150757, -3.3578267097473145, 0.5992888808250427, 0.5368824601173401], [0.3097792863845825, 1.6680760383605957, -0.3020387291908264, -3.3046483993530273, 4.467499256134033, -5.293339729309082, -1.814164638519287, 1.4986727237701416], [-1.148605227470398, 0.7352519631385803, -0.16083963215351105, -2.2059884071350098, 0.38902711868286133, -0.7880324721336365, 0.37002891302108765, 1.7368513345718384], [-0.29993849992752075, -0.5330108404159546, -2.0803465843200684, -0.1075507402420044, -2.0293877124786377, 1.3267632722854614, 1.276171088218689, 0.21736977994441986], [-0.6889146566390991, 2.591224193572998, -0.894601583480835, -3.0329036712646484, 2.4564857482910156, -3.390554189682007, -2.042419910430908, 2.5510847568511963]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 11: Astra

Measuring fixed portrait variants 14 and 15.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.07327815145254135, -2.2874703407287598, -1.023241639137268, 0.43538662791252136, -2.545175075531006, 1.9001413583755493, 2.432124376296997, -1.0339819192886353], [-1.1243267059326172, 1.9919110536575317, -1.2875096797943115, -1.6395847797393799, 0.014542289078235626, -0.744678258895874, -0.9570132493972778, 1.9814485311508179], [-3.102757215499878, 0.1777421534061432, 4.540219783782959, -5.326545715332031, 4.201793670654297, -4.245483875274658, 0.04391056299209595, 2.216517210006714], [-1.776753306388855, 1.936628818511963, -0.6369202136993408, -4.232307434082031, 1.6891186237335205, -2.5448708534240723, 0.15086565911769867, 3.3000502586364746], [-1.388390302658081, 3.5119402408599854, 0.31193265318870544, -5.928290367126465, 6.518062591552734, -8.05100154876709, -2.5748844146728516, 3.7011096477508545], [-1.4144794940948486, -1.7019590139389038, 2.6015055179595947, -2.447977066040039, 1.0415560007095337, -1.037156105041504, 1.7051231861114502, 0.10964400321245193], [-2.021334171295166, 1.8301012516021729, -1.1415700912475586, -2.63966703414917, -0.3665241003036499, -0.5363398194313049, 0.17269264161586761, 2.8084611892700195], [-2.9558932781219482, 5.8274946212768555, -0.49226126074790955, -6.767127513885498, 5.2838850021362305, -7.552113056182861, -3.964759111404419, 6.097659111022949], [1.8446874618530273, -2.7651705741882324, -1.48086678981781, 0.24550053477287292, -0.4551115036010742, 0.40620532631874084, 1.9210970401763916, -1.754218578338623], [-2.593200922012329, 1.7610126733779907, -1.3592047691345215, -2.5749330520629883, -2.646618366241455, 1.99602210521698, 0.08369231224060059, 2.7622768878936768], [-0.39907190203666687, -1.8717676401138306, 3.612928628921509, -1.8811200857162476, 3.457893133163452, -2.440477132797241, 0.071375772356987, -1.1429616212844849], [4.262172222137451, -3.7816004753112793, -2.357302665710449, -1.7400047779083252, 2.2525367736816406, -1.787483811378479, 1.4662666320800781, -2.888916015625], [0.9144656658172607, 0.29860201478004456, -0.3576604127883911, -1.736879825592041, 2.9756484031677246, -3.184818983078003, -0.8001366853713989, 0.1598881334066391], [0.5134884119033813, -1.4745864868164062, 0.59300696849823, -1.6383049488067627, 1.5156925916671753, -1.271209478378296, 0.9627307653427124, -0.3465415835380554], [-0.8742682933807373, -0.3453744947910309, -0.15756969153881073, -1.5761758089065552, -1.102660059928894, 0.8917626738548279, 0.9684274196624756, 1.0454901456832886], [-0.9585368633270264, 1.8845887184143066, -0.5894426107406616, -2.272139549255371, 0.8350457549095154, -1.3354251384735107, -1.195238709449768, 2.068805456161499]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 12: Astra

Measuring fixed portrait variants 16 and 17.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.18533670902252197, -4.622645854949951, -1.7111599445343018, 3.409116744995117, -5.510244369506836, 4.81092643737793, 2.4774301052093506, -4.217243671417236], [-1.4070156812667847, 2.7933483123779297, 0.8969364166259766, -3.2694573402404785, 3.7364864349365234, -4.748344421386719, -2.9079949855804443, 2.555410861968994], [-1.9079838991165161, -2.480475425720215, 5.529249668121338, -2.3489627838134766, 2.108036518096924, -0.6121041774749756, 0.5374924540519714, -1.1823787689208984], [0.20305371284484863, 1.1760098934173584, -0.7408697605133057, -0.3958705961704254, 0.7991104125976562, -1.332099199295044, -1.3142703771591187, 0.5718356370925903], [-1.1163617372512817, 2.826435089111328, 0.6050122976303101, -3.116384506225586, 3.809898614883423, -4.9664835929870605, -2.9482316970825195, 2.5319104194641113], [-0.9119383692741394, -6.061720848083496, 5.000697612762451, 0.2237074226140976, -0.5373779535293579, 1.7498034238815308, 2.9363954067230225, -4.627750396728516], [-0.4050676226615906, -2.1710472106933594, -1.6325006484985352, 1.833559274673462, -4.2947773933410645, 3.7332608699798584, 1.2968964576721191, -2.118358850479126], [-1.7225911617279053, 4.458207607269287, -0.6173776388168335, -3.7712130546569824, 2.0854220390319824, -3.666170120239258, -3.946051597595215, 3.6876091957092285], [1.1005563735961914, -3.737880229949951, -2.3943936824798584, 2.860354423522949, -3.6056530475616455, 2.6092445850372314, 2.5509402751922607, -3.120272636413574], [-0.6128436326980591, 1.3530585765838623, 1.5526140928268433, -4.296328067779541, 6.700928688049316, -7.480947017669678, -1.533218502998352, 1.5806163549423218], [-2.332019805908203, -4.1472930908203125, 8.559511184692383, -3.520885944366455, 4.13919734954834, -1.7322673797607422, 0.7777305841445923, -2.373680591583252], [0.9039989113807678, 0.6143789291381836, -0.39166098833084106, -2.4124679565429688, 4.315210342407227, -4.960773468017578, -0.8393988609313965, 0.48925936222076416], [0.01476239413022995, 1.1821022033691406, 0.7470859289169312, -3.633486747741699, 5.84833288192749, -6.613256454467773, -1.354021668434143, 1.2403734922409058], [-0.5644891858100891, -1.8880729675292969, 2.292607545852661, -1.137605905532837, 1.3617995977401733, -1.1320133209228516, 1.2657911777496338, -0.758578360080719], [0.5573105812072754, -1.2791705131530762, -1.8564084768295288, 0.9480687379837036, -1.5222114324569702, 0.8727198243141174, 1.2699822187423706, -0.9098244905471802], [-0.471797913312912, 1.9841810464859009, 0.3757123649120331, -3.4446911811828613, 4.630773544311523, -5.524679183959961, -2.207219362258911, 1.9492673873901367]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 13: Astra

Measuring fixed portrait variants 18 and 19.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7483512163162231, -1.1515145301818848, -2.202971935272217, -0.5102514624595642, -1.117777705192566, 0.6162744760513306, 1.5288053750991821, -0.22350114583969116], [-0.953450083732605, 2.080920934677124, 0.4995713531970978, -4.616782188415527, 4.928245544433594, -5.76881217956543, -1.5107311010360718, 2.4454593658447266], [-2.9826889038085938, 1.6465225219726562, 1.2559391260147095, -3.7641592025756836, -0.39242851734161377, 0.16149096190929413, -0.5063321590423584, 2.9288032054901123], [2.0467329025268555, -0.26738667488098145, -1.9177825450897217, -2.4419479370117188, 3.023531436920166, -3.2726855278015137, -0.03075619973242283, -0.08501280099153519], [-0.1543854922056198, 1.8732095956802368, -0.17065271735191345, -3.977980613708496, 4.61099100112915, -5.45126485824585, -1.5504026412963867, 1.9211382865905762], [-1.064342975616455, 0.47572383284568787, 0.02813154086470604, -2.9393763542175293, 0.6643014550209045, -1.0356312990188599, 0.5276843905448914, 1.8279300928115845], [-1.4329619407653809, 0.8722575902938843, -1.6271095275878906, -2.1785998344421387, -1.6328452825546265, 0.9049066305160522, 0.7703746557235718, 2.097695827484131], [-1.9681119918823242, 3.830157518386841, -1.0611162185668945, -4.416839599609375, 2.18072247505188, -3.5094127655029297, -2.243617057800293, 4.165831565856934], [-0.6196904182434082, -4.233278274536133, 3.871650218963623, 0.7817113399505615, 0.13478942215442657, 1.017435073852539, 1.125009536743164, -4.192366600036621], [-1.1325727701187134, -0.26507845520973206, 4.056082725524902, -3.06270170211792, 5.311026096343994, -4.658552646636963, -1.575588583946228, -0.2689293324947357], [-2.604492425918579, -3.6493842601776123, 8.358085632324219, -2.827281951904297, 3.8121397495269775, -1.7970043420791626, 0.36598217487335205, -2.489759922027588], [-0.4965355396270752, -0.8656521439552307, 2.765745162963867, -1.075737476348877, 2.929987907409668, -2.205897569656372, -0.7325304746627808, -1.1445960998535156], [-1.2688636779785156, -0.5676233768463135, 4.577528953552246, -3.3243613243103027, 6.126451015472412, -5.44040060043335, -1.37505304813385, -0.4435110092163086], [-1.2424519062042236, -5.376004219055176, 8.022561073303223, -1.4892408847808838, 4.228009223937988, -1.8357599973678589, 1.3995227813720703, -4.4595441818237305], [-1.2994786500930786, -1.9909944534301758, 3.4980807304382324, -0.59369957447052, 0.5578771829605103, 0.298864483833313, 0.3121250569820404, -1.7315378189086914], [-2.1869900226593018, 3.087618827819824, 1.416379690170288, -4.0964436531066895, 3.1489295959472656, -3.8396480083465576, -3.115633487701416, 2.755598306655884]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 14: Astra

Measuring fixed portrait variants 20 and 21.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.96967613697052, 0.4397382438182831, -2.531599760055542, -1.2176388502120972, -1.1553456783294678, -0.636817455291748, 1.5889673233032227, 1.617485523223877], [-2.9867658615112305, 4.60844087600708, 0.09190250188112259, -6.520866394042969, 5.2507452964782715, -7.011751174926758, -2.180487871170044, 5.471808910369873], [-2.276874542236328, -1.59381103515625, 5.34045934677124, -3.082648754119873, 2.829484224319458, -1.8555138111114502, 0.24615313112735748, -0.017291752621531487], [-0.7827683091163635, 0.9434128999710083, -0.2338692545890808, -3.817943572998047, 3.251258611679077, -4.155794620513916, 0.77517169713974, 2.059443473815918], [-2.9395089149475098, 5.022660255432129, 0.017990969121456146, -6.8285746574401855, 5.808394432067871, -7.825096607208252, -2.7783379554748535, 5.671867847442627], [-0.6900078058242798, -0.5302607417106628, -2.319356679916382, -0.5715547800064087, -1.7647957801818848, 0.025313951075077057, 2.1846063137054443, 0.8765182495117188], [-1.728463053703308, 2.301342725753784, -3.0258371829986572, -2.4658236503601074, -0.618458092212677, -1.455551028251648, 0.35256531834602356, 3.226926565170288], [-3.0188066959381104, 5.688782215118408, -0.8709330558776855, -5.897382736206055, 4.0817484855651855, -6.32954216003418, -3.580562114715576, 5.983786582946777], [2.3150250911712646, -2.155442237854004, -2.0303964614868164, -0.3309766948223114, 0.6249488592147827, -0.612930178642273, 1.3130061626434326, -1.7442257404327393], [-0.10921768844127655, 0.44643184542655945, 0.4453204274177551, -3.1440491676330566, 3.6533138751983643, -3.9480268955230713, -0.4461442828178406, 0.9666002988815308], [-2.9438791275024414, 2.025369644165039, 0.05905355513095856, -3.5209789276123047, -1.300513744354248, 0.7129517197608948, -0.43220412731170654, 3.302125930786133], [2.968376398086548, -2.616384744644165, -1.3557924032211304, -2.1515092849731445, 2.5714242458343506, -2.0949654579162598, 0.9680782556533813, -1.7729425430297852], [0.3227015435695648, 0.5982229113578796, 0.0031518712639808655, -2.917634963989258, 3.849362373352051, -4.291840076446533, -0.6771371364593506, 0.8199988603591919], [1.8610877990722656, -2.035428047180176, -1.6115165948867798, -0.34813788533210754, 0.3551628887653351, -0.263834685087204, 1.3372820615768433, -1.4520000219345093], [1.1998305320739746, -1.252144455909729, -1.098889708518982, -0.45554816722869873, 0.8291810750961304, -0.8465256094932556, 1.078504204750061, -0.8285057544708252], [0.22806718945503235, 0.7411561012268066, -0.1911778450012207, -1.9450935125350952, 2.4527058601379395, -2.7329089641571045, -1.017439842224121, 0.7724610567092896]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 15: Astra

Measuring fixed portrait variants 22 and 23.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6941941976547241, 1.2032686471939087, -1.0541564226150513, -3.288297653198242, 0.04125865548849106, -0.9261649250984192, 1.001613974571228, 2.7394566535949707], [-3.575038194656372, 5.294559478759766, 0.4419666528701782, -8.103403091430664, 6.438675880432129, -8.412406921386719, -2.6062419414520264, 6.398946285247803], [-4.3926310539245605, -1.6715543270111084, 8.354973793029785, -6.254568099975586, 3.9176599979400635, -2.7797203063964844, 0.3708006739616394, 1.1320065259933472], [-2.178070068359375, 2.358585834503174, -0.669119119644165, -5.098053932189941, 2.157810926437378, -3.2611260414123535, 0.19294312596321106, 4.019499778747559], [-3.171170711517334, 5.021347999572754, 0.3641573190689087, -7.678027153015137, 6.330963611602783, -8.21218204498291, -2.6103880405426025, 5.915217399597168], [-1.589982271194458, 0.7871271967887878, -0.8501824140548706, -3.0704798698425293, -0.16845408082008362, -0.683340847492218, 1.2411375045776367, 2.4428865909576416], [-2.655503273010254, 2.8071064949035645, -1.431065559387207, -4.419280529022217, 0.8137572407722473, -2.2116286754608154, 0.20015929639339447, 4.2963032722473145], [-3.8163809776306152, 6.540450096130371, -0.5037672519683838, -7.692166805267334, 5.3943867683410645, -7.906738758087158, -3.9017174243927, 7.178768634796143], [3.117155075073242, -3.4000370502471924, -1.7264384031295776, -0.5967096090316772, 0.7703768014907837, -0.3670051693916321, 1.5854929685592651, -2.5301969051361084], [1.2898979187011719, -1.9529675245285034, 0.6394058465957642, -1.5761754512786865, 2.682529926300049, -2.1720736026763916, 0.6252174377441406, -1.1696083545684814], [-2.4997735023498535, 0.3676988482475281, 2.7383313179016113, -3.158719062805176, 0.0966942086815834, 0.3968731760978699, -0.6101399064064026, 1.4781544208526611], [4.040362358093262, -3.854872703552246, -1.8842623233795166, -1.4861819744110107, 1.8997212648391724, -1.2931331396102905, 1.3222712278366089, -2.9235048294067383], [1.9598885774612427, -1.8687793016433716, -0.33120647072792053, -1.2341327667236328, 2.3960824012756348, -2.051609754562378, 0.44100430607795715, -1.44570791721344], [2.9183061122894287, -3.2922940254211426, -1.4853278398513794, -0.6998217701911926, 0.8847593665122986, -0.4398376941680908, 1.5503629446029663, -2.3756232261657715], [0.8220593929290771, -1.685645341873169, 0.13178573548793793, -0.8950881361961365, 0.6033389568328857, -0.19963936507701874, 0.8968080878257751, -0.6777237057685852], [-0.6713494062423706, 0.6647973656654358, 0.20305514335632324, -1.5238581895828247, 0.45997029542922974, -0.4699863791465759, -0.5337190628051758, 1.0280569791793823]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 16: Astra

Measuring fixed portrait variants 24 and 25.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4764162003993988, -4.711083889007568, -2.090571403503418, 3.8557448387145996, -5.303102016448975, 4.349684715270996, 2.5410232543945312, -4.442392826080322], [-1.9874091148376465, 1.527435064315796, -0.3172808587551117, -1.819090485572815, -0.4544297456741333, -0.20435522496700287, 0.03843007981777191, 2.309990644454956], [-2.298029899597168, -2.4181153774261475, 5.472362041473389, -2.6686224937438965, 1.368248701095581, -0.07626061141490936, 0.6984644532203674, -0.8377503156661987], [-0.1719115972518921, 0.3589264154434204, -0.9296078681945801, 0.4952528774738312, 0.1383509337902069, -1.3157235383987427, 0.019326183944940567, 0.22513319551944733], [-1.6661392450332642, 2.1375436782836914, 0.28424757719039917, -2.4839258193969727, 1.8043601512908936, -2.478989601135254, -1.1032096147537231, 2.470651626586914], [-0.6935313940048218, -6.110726833343506, 4.99105978012085, 0.4735633134841919, 0.029262565076351166, 1.0447417497634888, 3.033531665802002, -4.7825398445129395], [-0.06721723079681396, -2.3609912395477295, -2.251314163208008, 2.3065848350524902, -4.514546871185303, 3.708409309387207, 1.4781731367111206, -2.3254897594451904], [-2.177725076675415, 4.79346227645874, -0.26409912109375, -4.352713584899902, 3.1506831645965576, -4.958489894866943, -4.105380058288574, 4.244002342224121], [0.9828982353210449, -2.795229911804199, -2.812084674835205, 2.0835466384887695, -3.41759991645813, 2.3020122051239014, 2.3475120067596436, -2.024583339691162], [-1.5296859741210938, 2.2149434089660645, 0.6028803586959839, -4.26217794418335, 4.2872114181518555, -5.168176651000977, -0.9835256934165955, 2.8213346004486084], [-2.1364760398864746, -2.941983461380005, 6.406523704528809, -3.174067497253418, 2.71745228767395, -1.0389676094055176, 0.6746789813041687, -1.231866478919983], [1.180006980895996, -0.3334309458732605, -1.19892156124115, -0.1515592634677887, 1.7441638708114624, -2.3383195400238037, 0.2801978588104248, -0.5594891905784607], [-1.0896378755569458, 1.8761179447174072, 0.7344634532928467, -4.634697914123535, 5.218225955963135, -6.0934343338012695, -0.9533804655075073, 2.438124179840088], [-0.6595847606658936, -1.1846439838409424, 1.51984441280365, -1.4867883920669556, 1.1642624139785767, -1.2624597549438477, 1.2220762968063354, -0.003434651531279087], [0.17387798428535461, -0.7488327622413635, -2.7773354053497314, 0.5533718466758728, -2.258331060409546, 1.2543787956237793, 1.2154923677444458, -0.2571727931499481], [-0.949160099029541, 2.7085208892822266, 0.08094431459903717, -3.8340916633605957, 4.327612400054932, -5.467109680175781, -2.5252394676208496, 2.719754219055176]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 17: Astra

Measuring fixed portrait variants 26 and 27.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8797364830970764, 0.4614293873310089, -2.6707019805908203, -1.5641822814941406, -2.0399169921875, 1.0963059663772583, 1.1905161142349243, 1.5106160640716553], [-1.1095821857452393, 1.7412923574447632, 0.01212615892291069, -4.672848701477051, 3.6741816997528076, -4.421843528747559, -0.3677889108657837, 2.6836185455322266], [-2.064511299133301, 0.07114711403846741, 1.6014331579208374, -2.5363264083862305, -0.5420262813568115, 0.6340281963348389, 0.35135483741760254, 1.4361070394515991], [0.9090197682380676, -0.992239773273468, -0.5926826000213623, -1.2913711071014404, 2.5381650924682617, -2.9777729511260986, 1.4412976503372192, -0.37046298384666443], [-1.0279829502105713, 2.417985200881958, -0.3896293342113495, -5.129638671875, 4.286578178405762, -5.305813789367676, -1.0638350248336792, 3.0621206760406494], [-2.224060535430908, 1.8918328285217285, -1.3380601406097412, -3.644681453704834, -0.7131757736206055, -0.16947728395462036, 0.38060012459754944, 3.340195655822754], [-1.9003044366836548, 1.5081276893615723, -1.9979873895645142, -2.685181140899658, -1.6160469055175781, 0.6435514092445374, 0.6405362486839294, 2.7727584838867188], [-2.7760396003723145, 5.281740188598633, -1.508908987045288, -5.437371253967285, 2.4083452224731445, -4.329836845397949, -3.114820957183838, 5.619261741638184], [-1.277043342590332, -3.0794286727905273, 4.757644176483154, -0.5026415586471558, 1.0692036151885986, 0.2063288688659668, 0.5026171207427979, -2.9199156761169434], [-1.4125864505767822, -0.16881847381591797, 2.832824468612671, -1.7415308952331543, 2.1080408096313477, -1.5548748970031738, -0.6505458354949951, 0.06166712939739227], [-2.4791131019592285, -2.9234719276428223, 7.15617036819458, -2.611814022064209, 3.3314640522003174, -1.8235485553741455, 0.3523169755935669, -1.8113521337509155], [0.24317407608032227, -0.007125943899154663, -0.9875367879867554, 0.8730971813201904, -0.7853248119354248, 0.31918206810951233, -0.4888838529586792, -0.6982558369636536], [-1.5224124193191528, -1.1984463930130005, 4.396988868713379, -2.027128219604492, 3.452205181121826, -2.589668035507202, -0.30694472789764404, -0.8071614503860474], [-1.7324718236923218, -4.131570816040039, 7.365272045135498, -1.8078826665878296, 3.300328254699707, -1.219143271446228, 0.6731569766998291, -3.385040521621704], [-1.8798571825027466, -0.9950575232505798, 3.3531298637390137, -1.3498419523239136, 0.6587555408477783, -0.11740562319755554, -0.30096176266670227, -0.7845759391784668], [-2.265944242477417, 4.2154645919799805, 0.15123265981674194, -4.318852424621582, 2.313538074493408, -3.6573359966278076, -3.659970760345459, 3.721135139465332]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 18: Astra

Measuring fixed portrait variants 28 and 29.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5595569610595703, -0.9754964709281921, -3.7451417446136475, 0.5692958831787109, -4.3977437019348145, 2.921625852584839, 2.0616159439086914, 0.08354006707668304], [-2.9984371662139893, 3.7038564682006836, -2.0022189617156982, -3.090229034423828, -1.5143094062805176, 0.32618510723114014, -1.4281212091445923, 3.953784704208374], [-2.036375045776367, 1.3715661764144897, 0.9641553163528442, -3.7912464141845703, 1.8215655088424683, -2.266941547393799, -0.3657539486885071, 2.7287533283233643], [-0.8622373938560486, 0.8322029709815979, 0.5422505140304565, -3.9881162643432617, 3.329210042953491, -3.827253818511963, 0.0548391193151474, 1.922154188156128], [-1.3485850095748901, 3.325195550918579, 0.026069071143865585, -5.587103366851807, 5.8713531494140625, -7.421350002288818, -2.276324987411499, 3.6047372817993164], [-2.38501238822937, 1.0581235885620117, -0.35941416025161743, -2.7953109741210938, -1.491971492767334, 0.742074191570282, 0.7138058543205261, 2.687070369720459], [-1.4061306715011597, 1.4193710088729858, -3.478400707244873, -1.218448281288147, -2.609238386154175, 1.1000031232833862, 0.4933098256587982, 2.089141607284546], [-2.5947155952453613, 5.057920455932617, -0.4953646957874298, -5.839293479919434, 4.6334333419799805, -6.647037029266357, -3.4344139099121094, 5.303540229797363], [0.7722321152687073, -1.748838186264038, -2.34444522857666, 1.1557058095932007, -2.5819177627563477, 1.9095964431762695, 1.6048177480697632, -1.1118905544281006], [-1.884413719177246, 0.5652698278427124, -1.466549277305603, -1.2923641204833984, -3.2295193672180176, 2.8105459213256836, 0.7144251465797424, 1.4420098066329956], [-1.3356200456619263, 0.9259769916534424, 0.42054882645606995, -2.487851142883301, 0.8049859404563904, -1.0501145124435425, -0.3214627206325531, 1.814782738685608], [1.5677930116653442, -1.4187257289886475, -0.32502540946006775, -2.641496181488037, 3.2070889472961426, -2.9338111877441406, 0.606166660785675, -0.5748158097267151], [1.1375457048416138, 0.7015448808670044, -0.6957530975341797, -2.236178398132324, 3.556201934814453, -4.116650581359863, -1.1776705980300903, 0.5181106925010681], [-1.6651588678359985, 1.1512761116027832, -0.6487711668014526, -2.2118940353393555, -0.9902580380439758, 0.5181466341018677, 0.1000133827328682, 2.1471028327941895], [0.38370561599731445, -1.5069997310638428, -2.006450653076172, 0.9381119608879089, -2.538590908050537, 1.86249577999115, 1.57819664478302, -0.7835171222686768], [-0.192769855260849, 1.7588446140289307, -0.6674866676330566, -2.2517433166503906, 2.137115001678467, -2.76019024848938, -1.5947085618972778, 1.6835089921951294]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 19: Astra

Measuring fixed portrait variants 30 and 31.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.4940701127052307, -2.000453472137451, -0.015680883079767227, -0.22947537899017334, -1.954896330833435, 1.655942678451538, 2.1463987827301025, -0.6568930745124817], [-1.5241703987121582, 2.4199728965759277, -0.8975294828414917, -2.311992645263672, 0.5575578808784485, -1.3370932340621948, -1.2314507961273193, 2.630279541015625], [-3.317620277404785, -0.23286698758602142, 5.540265083312988, -5.823662281036377, 4.827236175537109, -4.644962310791016, 0.07599730044603348, 2.0679218769073486], [-1.3303229808807373, 0.8828230500221252, 0.5847852230072021, -3.9411792755126953, 2.4361085891723633, -2.9337570667266846, 0.39936724305152893, 2.308976650238037], [-0.8727643489837646, 2.102517604827881, 0.9553391933441162, -5.2034912109375, 6.68046236038208, -7.664398193359375, -1.3835563659667969, 2.3980672359466553], [-2.03932785987854, -1.7435654401779175, 4.101352214813232, -3.094217300415039, 1.6088144779205322, -1.1035445928573608, 1.0987720489501953, 0.14485831558704376], [-2.0125627517700195, 1.7312195301055908, -0.5838563442230225, -2.831037998199463, 0.14078402519226074, -0.8821085691452026, 0.046575143933296204, 2.8145532608032227], [-2.6603119373321533, 4.831052780151367, 0.4574986696243286, -6.404160499572754, 6.040309906005859, -7.934921741485596, -3.530158519744873, 5.1590495109558105], [1.5889898538589478, -2.5270836353302, -1.3277910947799683, 0.4299640655517578, -0.8669859170913696, 0.8128311634063721, 1.6456416845321655, -1.5641512870788574], [-1.8765320777893066, 0.7479342222213745, -1.1311025619506836, -1.629874348640442, -2.6737146377563477, 2.2667253017425537, 0.5458991527557373, 1.724081039428711], [-1.0037814378738403, -0.5961325168609619, 2.9630496501922607, -2.091240882873535, 2.315108299255371, -1.6244920492172241, -0.5839309692382812, 0.04390997812151909], [4.252544403076172, -3.7928154468536377, -2.1268503665924072, -1.6827865839004517, 2.1298208236694336, -1.5797702074050903, 1.2243003845214844, -2.9379525184631348], [1.7383298873901367, -0.5716133117675781, -0.784371018409729, -1.3415883779525757, 2.546090841293335, -2.5502073764801025, -0.4723939299583435, -0.725074052810669], [0.10559550672769547, -1.031246542930603, 0.5765331983566284, -1.5635665655136108, 0.6883751749992371, -0.4920859932899475, 0.637784481048584, 0.12496183067560196], [-1.0478391647338867, -0.1838313490152359, -0.07654976844787598, -1.6706033945083618, -1.1810908317565918, 0.9366511702537537, 0.8533694744110107, 1.1953436136245728], [-0.8754663467407227, 1.3610873222351074, -0.34496966004371643, -1.88359797000885, 0.3686254620552063, -0.6462917923927307, -0.8417040109634399, 1.6140977144241333]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 20: Astra

The remaining batches complete the same fixed design. Next are variants 32 and 33.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.34755417704582214, -4.661622047424316, -1.589635968208313, 3.5418014526367188, -5.150655746459961, 4.630467414855957, 2.2590036392211914, -4.493929386138916], [-1.4698022603988647, 2.4424991607666016, 1.7284547090530396, -3.9080305099487305, 5.266667366027832, -6.158395290374756, -2.8527839183807373, 2.45263934135437], [-2.3119025230407715, -2.1192502975463867, 5.723716735839844, -2.7737483978271484, 1.8756881952285767, -0.25091299414634705, 0.11855080723762512, -0.8908409476280212], [0.8520921468734741, -3.3784303665161133, -1.0429177284240723, 2.1581897735595703, -2.102449893951416, 1.6407626867294312, 2.175138235092163, -2.788200616836548], [-0.3809559941291809, 1.3136472702026367, 1.2008700370788574, -2.394489288330078, 4.16248893737793, -4.696521759033203, -2.096018075942993, 1.1232565641403198], [0.8519262671470642, -5.492393493652344, -2.756679058074951, 4.696691513061523, -6.168193340301514, 4.951076507568359, 2.8907418251037598, -5.226186752319336], [-0.006303403526544571, -2.9073071479797363, -1.8268638849258423, 2.4321041107177734, -4.645103454589844, 4.141176700592041, 1.5294554233551025, -2.869680166244507], [-1.7873836755752563, 4.343783378601074, -0.159345343708992, -4.115902900695801, 2.797283172607422, -4.318385124206543, -4.047004699707031, 3.709238052368164], [1.3429944515228271, -3.5218210220336914, -3.9083337783813477, 3.1160922050476074, -4.750161647796631, 3.068848133087158, 2.7577157020568848, -2.765170097351074], [-0.5866279602050781, 1.648577094078064, 1.297662615776062, -3.889580726623535, 6.054376602172852, -6.893991470336914, -2.003603935241699, 1.704317569732666], [-1.6548527479171753, -2.2749063968658447, 5.180038928985596, -2.601809024810791, 2.7654693126678467, -1.4668010473251343, 0.5535830855369568, -0.7490375638008118], [0.39383363723754883, -0.40088585019111633, -0.0056402841582894325, -2.61616849899292, 3.305729389190674, -3.650169849395752, 1.0388293266296387, 0.40899303555488586], [0.4514259994029999, 1.068296194076538, 0.47429293394088745, -3.22969388961792, 5.595664978027344, -6.314561367034912, -1.6011563539505005, 0.9381700754165649], [1.8769370317459106, -4.859019756317139, -4.6708760261535645, 4.170327186584473, -5.963174343109131, 3.7765462398529053, 3.5869431495666504, -3.823251247406006], [0.6743032336235046, -1.7560298442840576, -2.893327236175537, 1.7900983095169067, -2.896883964538574, 1.708347201347351, 1.6404117345809937, -1.3285119533538818], [-0.47869357466697693, 2.759272336959839, -0.28659501671791077, -3.329580783843994, 3.9529409408569336, -5.131995677947998, -2.85711669921875, 2.4795169830322266]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 21: Astra

Measuring fixed portrait variants 34 and 35.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.0012827739119529724, -0.5128065347671509, -2.0423736572265625, -0.8894851207733154, -1.4555853605270386, 0.9048288464546204, 1.336940884590149, 0.42868104577064514], [-1.1884386539459229, 2.5769782066345215, 0.28137093782424927, -4.577953815460205, 4.5973992347717285, -5.5905327796936035, -1.8491578102111816, 2.8469996452331543], [-2.013375759124756, -0.4689997732639313, 3.072045087814331, -2.7534070014953613, 1.0093741416931152, -0.5236733555793762, 0.09934350848197937, 0.8185973763465881], [1.6462841033935547, -1.4814772605895996, -0.6735618114471436, -3.079557418823242, 3.5117764472961426, -3.3948421478271484, 1.054957389831543, -0.46447136998176575], [0.11620590835809708, 1.534447193145752, -0.18178987503051758, -3.451381206512451, 4.432410717010498, -5.147068500518799, -1.3502264022827148, 1.499588131904602], [0.39816585183143616, -1.3195972442626953, -2.1164803504943848, -0.27957114577293396, -2.071489095687866, 1.4754937887191772, 1.7725307941436768, -0.1765156388282776], [-1.3810515403747559, 0.7232672572135925, -1.852104663848877, -2.1719155311584473, -1.81390380859375, 0.9645389318466187, 1.008905291557312, 2.072819232940674], [-2.2482080459594727, 4.090376377105713, -1.0275959968566895, -4.637330055236816, 2.173264980316162, -3.5860049724578857, -2.3722097873687744, 4.49972677230835], [-0.5025358200073242, -4.889920711517334, 4.2141032218933105, 0.8591910600662231, 0.626312792301178, 0.18259906768798828, 2.1811110973358154, -4.24377965927124], [-1.292300820350647, 1.2944484949111938, 2.7124505043029785, -3.594663143157959, 5.738165378570557, -5.988808631896973, -2.074730634689331, 1.297630786895752], [-2.271514892578125, -4.465005874633789, 8.113225936889648, -2.5577144622802734, 3.9176430702209473, -2.5467708110809326, 1.7844873666763306, -2.5767107009887695], [0.06580809503793716, -3.369694709777832, 1.842745304107666, 1.0899443626403809, 0.16802048683166504, -0.14963632822036743, 2.1827805042266846, -2.5841498374938965], [-1.178179144859314, 0.8840177059173584, 2.900094747543335, -3.4162211418151855, 5.8687424659729, -6.006404876708984, -1.6840304136276245, 0.9127025008201599], [-0.22725313901901245, -5.6846771240234375, 3.148660182952881, 1.9908655881881714, -1.0191677808761597, 1.4981690645217896, 2.666952610015869, -5.023255825042725], [-1.5334805250167847, -2.60361909866333, 3.976732015609741, -0.5992081761360168, 0.6800749897956848, -0.15975961089134216, 1.07758367061615, -1.9348844289779663], [-2.6690022945404053, 4.303417682647705, 0.812659740447998, -4.876032829284668, 4.038931846618652, -5.52741813659668, -3.5495729446411133, 4.180818557739258]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 22: Astra

Measuring fixed portrait variants 36 and 37.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.13435819745063782, -0.8537059426307678, -2.125776767730713, -0.5919913053512573, -0.8623108267784119, -0.3792603611946106, 1.9849398136138916, 0.2754368782043457], [-3.626556158065796, 5.6318793296813965, -0.16404785215854645, -8.205541610717773, 5.827799320220947, -7.978714942932129, -2.8282153606414795, 6.768518924713135], [-3.477271795272827, 0.4576396942138672, 3.282055139541626, -4.3089680671691895, 0.15856459736824036, 0.02769314870238304, -0.1296727955341339, 2.3355777263641357], [-0.7853127717971802, 0.9058372974395752, 0.3830494284629822, -4.407876968383789, 3.6813204288482666, -4.260026454925537, 0.12294457852840424, 2.0543406009674072], [-3.2108559608459473, 5.343962669372559, 0.15796273946762085, -8.25037670135498, 6.897121429443359, -9.063217163085938, -2.895947217941284, 6.256020545959473], [-1.883428931236267, 0.832568883895874, 0.6646462678909302, -3.5029959678649902, 1.1701304912567139, -1.8556314706802368, 0.6064610481262207, 2.470935583114624], [-1.8143202066421509, 2.2785775661468506, -3.0169801712036133, -2.915680408477783, -1.0705077648162842, -0.6078309416770935, 0.36877018213272095, 3.257666826248169], [-3.5359392166137695, 6.316009998321533, -0.4047777056694031, -7.308568477630615, 5.547302722930908, -8.057552337646484, -4.1905131340026855, 6.757598876953125], [0.9977221488952637, -0.8945804238319397, -2.2038371562957764, -0.2036055028438568, -0.535079300403595, 0.06828020513057709, 1.0949571132659912, -0.45452314615249634], [-0.9312162399291992, 1.8834439516067505, 0.039422906935214996, -3.872103214263916, 3.6100659370422363, -4.352799415588379, -1.0415174961090088, 2.333256721496582], [-2.345219612121582, 0.7570775151252747, 1.2646868228912354, -2.85966157913208, -0.6691688895225525, 0.6872085332870483, -0.1101580485701561, 2.0078940391540527], [0.8732357025146484, -0.24789710342884064, -0.45787277817726135, -2.817856788635254, 3.202793598175049, -3.2867369651794434, 0.19865208864212036, 0.3171114921569824], [-0.5850124359130859, 1.9292566776275635, -0.06469260156154633, -3.879769802093506, 4.178073406219482, -5.060840129852295, -1.3059567213058472, 2.1659095287323], [-0.7372480630874634, 0.9988728165626526, -0.5740827322006226, -2.5715160369873047, 1.134938359260559, -1.5201126337051392, -0.013891788199543953, 1.7713404893875122], [0.010545969009399414, 0.4771452248096466, -1.6054527759552002, -1.190195918083191, 0.15990030765533447, -0.5712963938713074, 0.301114946603775, 0.8037316799163818], [-0.4350757896900177, 2.107597827911377, -0.9909330606460571, -2.8321266174316406, 2.1136438846588135, -2.845660924911499, -1.626202940940857, 2.167809009552002]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 23: Astra

Measuring fixed portrait variants 38 and 39.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.329317569732666, 2.177870512008667, -0.5726053714752197, -4.482076644897461, 1.2110546827316284, -2.214026689529419, 0.28219687938690186, 3.7779746055603027], [-3.2205262184143066, 4.600382328033447, 0.9898896217346191, -7.9588422775268555, 6.918490409851074, -8.595702171325684, -2.2759690284729004, 5.633684158325195], [-2.974944591522217, -0.7200266122817993, 4.3968963623046875, -4.15880823135376, 1.8463129997253418, -1.7250216007232666, 0.6905582547187805, 1.4206442832946777], [-2.106752872467041, 2.302931785583496, 0.11355966329574585, -5.506076335906982, 3.202014207839966, -4.130611896514893, -0.1322152018547058, 3.907377004623413], [-2.36879301071167, 3.449659585952759, 1.3032175302505493, -7.086832523345947, 7.161993980407715, -8.505127906799316, -1.6167364120483398, 4.274595737457275], [-2.7844929695129395, 1.3860913515090942, 1.5771578550338745, -5.134289264678955, 2.215311050415039, -3.028165817260742, 0.4726305902004242, 3.5246129035949707], [-3.078436851501465, 3.6431643962860107, -1.0801256895065308, -5.192836761474609, 1.5101698637008667, -2.925175428390503, -0.5635284185409546, 5.014713764190674], [-3.8567824363708496, 6.603475570678711, -0.26709866523742676, -7.758556365966797, 5.764589309692383, -8.295605659484863, -4.11421012878418, 7.159531116485596], [2.7959036827087402, -3.063530445098877, -2.706026554107666, -0.266836553812027, 0.28910014033317566, -0.4752371311187744, 2.2143163681030273, -2.120842218399048], [1.5386157035827637, -0.594393789768219, -0.8150217533111572, -2.147162437438965, 3.169196367263794, -3.2032546997070312, 0.1550506204366684, -0.28497081995010376], [-1.1606208086013794, -0.7628116011619568, 2.021348237991333, -1.7514082193374634, 0.6474553942680359, -0.2895399034023285, 0.43314215540885925, 0.35220712423324585], [4.0561981201171875, -3.463974714279175, -2.8933568000793457, -1.7134861946105957, 2.1962978839874268, -1.9714075326919556, 1.8698776960372925, -2.5969696044921875], [1.860670566558838, -0.38223493099212646, -1.2724519968032837, -1.9530826807022095, 3.1099514961242676, -3.2432210445404053, -0.09201501309871674, -0.328652024269104], [1.3025391101837158, -1.4896228313446045, -0.5376396179199219, -1.8313733339309692, 2.21675443649292, -2.0676591396331787, 1.1204530000686646, -0.5958267450332642], [0.6495331525802612, -1.1554853916168213, -1.4557290077209473, -0.9501317739486694, -0.3428975045681, 0.06363803148269653, 1.571217656135559, -0.07806067913770676], [-1.035496711730957, 2.1786067485809326, -1.098749041557312, -2.4321937561035156, 0.7292750477790833, -1.407253384590149, -1.1467231512069702, 2.37276554107666]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 24: Astra

Measuring fixed portrait variants 40 and 41.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5678057670593262, -4.340631484985352, -2.261202573776245, 3.833530902862549, -5.054071426391602, 4.082230567932129, 2.269442558288574, -4.254970550537109], [-1.837904691696167, 1.7506846189498901, -0.06778638064861298, -2.015209197998047, 0.596163272857666, -1.2768752574920654, -0.34425440430641174, 2.3965165615081787], [-2.4995968341827393, -2.029012441635132, 6.071830749511719, -3.1093339920043945, 2.309694766998291, -0.7585252523422241, 0.09616714715957642, -0.6470400094985962], [0.5455223321914673, -1.8568446636199951, -0.7687268257141113, 1.3089370727539062, -0.501456081867218, -0.5371413230895996, 1.8051462173461914, -1.3072795867919922], [-1.2190299034118652, 1.0957432985305786, 1.302581787109375, -2.523911952972412, 2.963315486907959, -3.3376564979553223, -0.6528831124305725, 1.4840877056121826], [-0.861415684223175, -5.047074794769287, 5.2538275718688965, -0.239678293466568, 0.9958066344261169, 0.3379307985305786, 2.1937191486358643, -3.9233739376068115], [-0.19419020414352417, -2.9304604530334473, -1.8943387269973755, 2.3386340141296387, -4.934548854827881, 4.323337554931641, 1.7401700019836426, -2.7338171005249023], [-1.7239881753921509, 3.5933854579925537, 0.7398557662963867, -3.9085307121276855, 4.289020538330078, -5.7276129722595215, -3.5585062503814697, 3.3073136806488037], [0.7783085703849792, -3.322540760040283, -3.0695290565490723, 2.2209534645080566, -4.730547904968262, 3.5814342498779297, 2.7051713466644287, -2.3239285945892334], [-2.1727375984191895, 2.2465856075286865, 0.800755500793457, -4.683533191680908, 3.251615524291992, -3.9644482135772705, -0.8661428093910217, 3.403578281402588], [-2.8768808841705322, 0.5805906057357788, 1.8563892841339111, -3.478118419647217, -0.9896280169487, 1.0271453857421875, 0.12758202850818634, 2.28045392036438], [0.2704925537109375, 0.10610216856002808, 0.1138327419757843, -2.933122158050537, 3.7265524864196777, -4.051117420196533, 0.2804318964481354, 0.6689262390136719], [-1.2274826765060425, 1.5213690996170044, 0.9417498111724854, -4.328936576843262, 4.314108848571777, -4.932991027832031, -0.7418323159217834, 2.291813850402832], [-1.2579630613327026, -0.7862077355384827, 1.1164544820785522, -1.79789400100708, -0.40734946727752686, 0.29280874133110046, 1.1034072637557983, 0.7134786248207092], [-0.31969818472862244, -0.4839141070842743, -1.9350241422653198, -0.13116149604320526, -2.0126538276672363, 1.4605504274368286, 1.1149410009384155, 0.18101997673511505], [-0.8642842173576355, 2.2771291732788086, 0.1846773475408554, -3.718240261077881, 4.12608528137207, -5.0541582107543945, -2.054835557937622, 2.38398814201355]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 25: Astra

Measuring fixed portrait variants 42 and 43.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4300612509250641, -0.9016215801239014, -1.5082335472106934, -0.7776432037353516, -0.8199011087417603, 0.5243015885353088, 1.266279935836792, 0.015253634192049503], [0.11567071825265884, -0.21969030797481537, 0.6885552406311035, -3.4351282119750977, 3.7278969287872314, -3.870966911315918, 0.11323563754558563, 0.6596125960350037], [-2.2688374519348145, 0.7163714170455933, 1.3150686025619507, -2.884045124053955, -0.3850700259208679, 0.33723393082618713, -0.06814036518335342, 1.9526101350784302], [3.538417100906372, -3.058847188949585, -2.581977128982544, -2.0052404403686523, 2.7279326915740967, -2.60451078414917, 2.0024614334106445, -2.113424777984619], [0.711689293384552, -0.4194621443748474, 0.3898351192474365, -3.240377902984619, 4.225897789001465, -4.335061073303223, 0.025346601381897926, 0.20378421247005463], [-1.2050009965896606, 0.5885807871818542, 0.3617193102836609, -2.979340076446533, 0.832879364490509, -1.201070785522461, 0.2407858818769455, 1.8888893127441406], [-0.9800551533699036, 0.15902762115001678, -1.5359675884246826, -1.814703345298767, -1.7733879089355469, 1.1103036403656006, 1.1801499128341675, 1.5524505376815796], [-2.2400100231170654, 3.9283416271209717, -1.2848752737045288, -4.116232872009277, 1.1924175024032593, -2.5247387886047363, -2.218812942504883, 4.267204284667969], [-0.3496697247028351, -4.732425689697266, 3.8749921321868896, 0.7012701034545898, 1.0410852432250977, -0.7854381799697876, 2.765505313873291, -3.592806816101074], [-1.938405156135559, 0.3825492560863495, 2.9919939041137695, -3.229477882385254, 3.8722426891326904, -4.125245571136475, 0.05234526842832565, 1.3562895059585571], [-1.274014949798584, -4.258305072784424, 6.366263389587402, -1.5135762691497803, 3.924037218093872, -3.2228193283081055, 2.404270648956299, -2.519348621368408], [0.3598453402519226, -2.6612136363983154, 0.6025975942611694, 1.410346269607544, 0.39699628949165344, -1.294716477394104, 2.4163317680358887, -1.9523777961730957], [-1.588309645652771, -1.2910932302474976, 4.528537273406982, -2.6830224990844727, 4.636525630950928, -4.415514945983887, 0.6729787588119507, -0.34981510043144226], [-1.195840835571289, -5.533095359802246, 7.680520057678223, -1.70359468460083, 4.534056186676025, -3.0877487659454346, 2.6247446537017822, -3.7275047302246094], [-1.8921277523040771, -2.359384298324585, 5.027659893035889, -1.9611672163009644, 3.1871438026428223, -2.9927456378936768, 1.2786062955856323, -1.1257108449935913], [-3.144246816635132, 4.514782428741455, 2.094754695892334, -6.298427581787109, 7.098399639129639, -8.830000877380371, -3.77437686920166, 4.718592643737793]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 26: Astra

Measuring fixed portrait variants 44 and 45.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.46934765577316284, -1.1617624759674072, -3.9432265758514404, 0.5839238166809082, -4.502712249755859, 2.8829195499420166, 2.2870969772338867, 0.013362332247197628], [-3.2573978900909424, 3.623176097869873, -2.0038323402404785, -3.3278965950012207, -1.8828312158584595, 0.6798849701881409, -1.1896278858184814, 4.1375203132629395], [-2.394853115081787, 2.002408742904663, 0.6335856914520264, -4.368022918701172, 1.8364509344100952, -2.450235605239868, -0.5658977627754211, 3.4286015033721924], [-1.0984129905700684, 1.5301518440246582, 0.11647823452949524, -4.23105525970459, 3.330122709274292, -4.023355484008789, -0.25185614824295044, 2.5035789012908936], [-1.2349307537078857, 3.289210319519043, -0.0014430340379476547, -5.530305862426758, 5.935059070587158, -7.476842880249023, -2.310037136077881, 3.535776376724243], [0.1112731322646141, -2.5395946502685547, -3.9951183795928955, 1.6552165746688843, -5.435239791870117, 3.5939035415649414, 3.027534246444702, -1.0872812271118164], [-2.0109057426452637, 2.3425023555755615, -3.2291109561920166, -2.127518653869629, -2.0568079948425293, 0.43269965052604675, -0.003245118074119091, 3.031264066696167], [-2.55570387840271, 5.027560234069824, -0.3818410336971283, -5.939949989318848, 4.899189472198486, -6.9015398025512695, -3.5321431159973145, 5.261891841888428], [0.11433184891939163, -0.8857782483100891, -1.4752354621887207, -0.14432550966739655, -1.643349051475525, 1.3443055152893066, 1.1883221864700317, -0.13888606429100037], [-1.782126545906067, 0.7708121538162231, -1.1675097942352295, -1.3640449047088623, -2.496922731399536, 2.142648220062256, 0.42446959018707275, 1.520819902420044], [-1.420130968093872, 0.3686356246471405, 1.0845050811767578, -2.3345584869384766, 0.5206677913665771, -0.5224620699882507, -0.08745070546865463, 1.398701786994934], [1.5955963134765625, -1.7062989473342896, -0.042015157639980316, -2.444016456604004, 2.961894989013672, -2.545302152633667, 0.618882954120636, -0.8070294260978699], [1.526781678199768, 0.11921483278274536, -0.8018097877502441, -2.112757682800293, 3.5377187728881836, -3.9111363887786865, -0.7234612703323364, 0.04603879898786545], [-0.4339006245136261, -0.7852388024330139, -1.3669631481170654, -0.31762903928756714, -2.451566219329834, 2.1142661571502686, 1.290644645690918, 0.15955863893032074], [0.11655805259943008, -1.2434924840927124, -1.7019022703170776, 0.42897260189056396, -2.3506522178649902, 1.9327220916748047, 1.4133522510528564, -0.45227110385894775], [-0.2610809803009033, 1.416063904762268, -0.17689770460128784, -2.432739734649658, 2.5435028076171875, -3.0532028675079346, -1.4670461416244507, 1.474258303642273]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 27: Astra

Measuring fixed portrait variants 46 and 47.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.372312068939209, -2.4115993976593018, 0.1417474001646042, 0.9014957547187805, -0.6016427278518677, 0.3318833112716675, 1.9872958660125732, -1.6403141021728516], [-0.6411530375480652, 0.5762263536453247, -1.5803383588790894, -0.22858873009681702, -1.5802042484283447, 1.0672941207885742, 0.08182430267333984, 0.6604832410812378], [-1.8580572605133057, -1.098685622215271, 5.088201999664307, -4.025650978088379, 5.76651668548584, -5.488337516784668, 0.36879223585128784, 0.10518378019332886], [-0.2573483884334564, 0.17335040867328644, 0.2595312297344208, -2.7967886924743652, 2.912905216217041, -3.362067461013794, 0.7160996198654175, 1.0141143798828125], [-0.49073275923728943, 2.0029947757720947, 0.7834986448287964, -4.728035926818848, 6.339127063751221, -7.234984397888184, -1.9574962854385376, 2.0682315826416016], [0.554919958114624, -3.199021577835083, -0.37206465005874634, 1.4910248517990112, -1.6426544189453125, 1.1230465173721313, 2.4324655532836914, -2.259113073348999], [-1.5592832565307617, 0.17298093438148499, 0.7535884380340576, -1.793738842010498, 0.2002246379852295, -0.6031038165092468, 0.7275295257568359, 1.199742078781128], [-1.9708256721496582, 4.108401298522949, -0.1024371087551117, -5.037452697753906, 4.467861175537109, -6.04237699508667, -3.0870015621185303, 4.250648021697998], [1.8396111726760864, -2.680316209793091, -1.109890341758728, 0.042468201369047165, -0.24804413318634033, 0.3938606381416321, 1.5784125328063965, -1.715005874633789], [-1.1422884464263916, 0.02459847554564476, -1.170102596282959, -0.9251164793968201, -2.4824113845825195, 2.172438383102417, 0.8188437223434448, 0.9325864315032959], [-0.15775138139724731, -1.3096239566802979, 2.366711378097534, -1.7857152223587036, 2.4109914302825928, -1.6243239641189575, -0.07831607758998871, -0.49678122997283936], [4.479959011077881, -3.9818801879882812, -2.3460991382598877, -1.4660269021987915, 1.8248622417449951, -1.2572040557861328, 1.2368860244750977, -3.1683459281921387], [1.855512261390686, -1.208325743675232, -0.8207547664642334, -1.0198498964309692, 1.8799151182174683, -1.641605257987976, 0.0832221657037735, -1.1112314462661743], [1.3842085599899292, -2.410515785217285, -0.699053168296814, -0.07864147424697876, -0.3537728786468506, 0.5126859545707703, 1.486293911933899, -1.3268035650253296], [-1.562402606010437, 0.46658965945243835, 0.10978594422340393, -2.248002052307129, -0.9582344889640808, 0.7158778309822083, 0.35377931594848633, 1.7613621950149536], [-0.16350437700748444, 0.257977157831192, -0.18754830956459045, -1.1431154012680054, 0.17855751514434814, -0.11902827024459839, -0.22825051844120026, 0.6306962370872498]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 63 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 28: Astra

Measuring fixed portrait variants 48 and 49.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.392139196395874, -5.2602386474609375, -2.579519033432007, 3.954631805419922, -6.70530366897583, 5.564459323883057, 3.1684296131134033, -4.603017807006836], [-1.183483362197876, 1.8684167861938477, 1.8308353424072266, -3.738348960876465, 5.752717018127441, -6.546474933624268, -2.283738851547241, 1.940586805343628], [-3.520805835723877, -2.445747137069702, 7.718832015991211, -4.295649528503418, 2.218132734298706, -0.3147102892398834, 0.027504192665219307, -0.5882816314697266], [0.04548580199480057, 0.8404445052146912, 0.19744829833507538, -1.397929072380066, 2.950338363647461, -3.495603561401367, -0.8128783106803894, 0.6839873790740967], [-0.6870256066322327, 1.5509625673294067, 1.215489149093628, -2.907042980194092, 4.8930864334106445, -5.694301128387451, -1.7496178150177002, 1.5271872282028198], [-1.5615841150283813, -4.980193614959717, 5.372143745422363, -0.684531033039093, -0.5463288426399231, 1.8684048652648926, 2.138620615005493, -3.579977035522461], [-0.0363013781607151, -2.6761791706085205, -2.6607162952423096, 2.5361242294311523, -5.033418655395508, 3.9950029850006104, 1.9065992832183838, -2.386660575866699], [-1.3613739013671875, 2.849952220916748, 0.7440727949142456, -3.221024513244629, 3.9260857105255127, -5.134644985198975, -2.9528911113739014, 2.6362602710723877], [0.9091611504554749, -2.315222978591919, -2.7017292976379395, 1.4953386783599854, -2.834040403366089, 1.7655599117279053, 2.1881473064422607, -1.495032548904419], [-0.8031793236732483, 1.5466301441192627, 1.539249300956726, -4.436283111572266, 6.58512020111084, -7.405257701873779, -1.5420209169387817, 1.8090143203735352], [-2.100996971130371, -2.1849584579467773, 5.622591018676758, -3.133880138397217, 2.495675563812256, -1.1394038200378418, 0.389382928609848, -0.5643475651741028], [0.35014182329177856, 0.9903680682182312, -0.05273003876209259, -3.054649829864502, 4.586023330688477, -5.265103340148926, -0.8536197543144226, 1.038312554359436], [-0.36314788460731506, 1.4626905918121338, 0.9819538593292236, -4.090668678283691, 6.16885232925415, -7.016528606414795, -1.4137324094772339, 1.603556752204895], [-0.9487848877906799, -1.08700692653656, 1.4510732889175415, -1.764182686805725, 0.6326591372489929, -0.7764244079589844, 1.296127200126648, 0.3010377883911133], [0.14712050557136536, -0.8077509999275208, -2.8382620811462402, 0.4699397087097168, -2.3689937591552734, 1.3634871244430542, 1.3305690288543701, -0.23045729100704193], [-1.0259636640548706, 2.5143847465515137, 0.42228415608406067, -3.9284815788269043, 4.667086124420166, -5.756891250610352, -2.358442544937134, 2.5932517051696777]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 62 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 29: Astra

Measuring fixed portrait variants 50 and 51.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6211752891540527, 0.3029443323612213, -3.0401878356933594, -1.3530254364013672, -1.8288698196411133, 0.5744549632072449, 1.472707748413086, 1.3831902742385864], [-1.9532098770141602, 4.368255138397217, -0.21664005517959595, -5.776518821716309, 5.37303352355957, -7.164668083190918, -2.997267723083496, 4.567521095275879], [-2.1141140460968018, 0.1094912588596344, 2.168532609939575, -2.902523994445801, 0.8857151865959167, -0.9444581270217896, 0.33790791034698486, 1.4838385581970215], [0.03419613838195801, 1.920790195465088, -0.820996880531311, -3.3147339820861816, 3.7520570755004883, -4.689656734466553, -1.2303016185760498, 1.9078799486160278], [-1.0730537176132202, 3.4357733726501465, -0.2220933884382248, -5.194018840789795, 5.509250164031982, -6.973886013031006, -2.563220500946045, 3.4568655490875244], [-1.746633768081665, 1.511435866355896, -0.4315032362937927, -3.9427642822265625, 1.3879201412200928, -2.2168021202087402, 0.5954198837280273, 2.994798421859741], [-1.7997844219207764, 1.4284807443618774, -1.6000821590423584, -2.6167807579040527, -0.7900111079216003, -0.24365247786045074, 0.7495957016944885, 2.6955618858337402], [-3.3714776039123535, 6.294461727142334, -2.003211498260498, -6.3214240074157715, 2.5633785724639893, -4.959216117858887, -3.480503559112549, 6.77351188659668], [-0.8946546912193298, -4.079944133758545, 4.771605014801025, 0.12919999659061432, 1.0148476362228394, 0.3147812783718109, 1.0824214220046997, -3.854630470275879], [-1.1955366134643555, 0.6574965715408325, 3.290189743041992, -3.5049800872802734, 5.683104991912842, -5.537281036376953, -1.9963570833206177, 0.6801563501358032], [-2.6907262802124023, -3.3545706272125244, 8.029190063476562, -2.9588756561279297, 3.5839197635650635, -1.7051881551742554, 0.3502681851387024, -2.1211440563201904], [-0.4651995301246643, -0.1049998551607132, 2.1500816345214844, -1.3433568477630615, 3.105966091156006, -2.7946319580078125, -1.1167974472045898, -0.42848291993141174], [-1.2535828351974487, 0.4496121108531952, 3.588552236557007, -3.529782295227051, 6.042892932891846, -5.86276912689209, -1.8149369955062866, 0.4972413182258606], [-1.3095513582229614, -5.776958465576172, 8.394475936889648, -1.536888837814331, 4.358138084411621, -1.9954322576522827, 1.7344125509262085, -4.647160530090332], [-1.332471489906311, -2.537327527999878, 3.5227913856506348, -0.22107455134391785, -0.1629323661327362, 0.9661956429481506, 0.5575304627418518, -2.3530633449554443], [-2.1683013439178467, 3.907411575317383, 0.39307352900505066, -4.173569679260254, 2.470756769180298, -3.666553020477295, -3.466799259185791, 3.4680914878845215]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 61 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 30: Astra

Measuring fixed portrait variants 52 and 53.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.41789472103118896, -1.1497607231140137, -3.1479833126068115, 0.7628083825111389, -2.1031079292297363, 0.4048028886318207, 1.926710844039917, -0.3611454665660858], [-2.4835965633392334, 4.169587135314941, 0.5167593955993652, -6.270685195922852, 6.018843173980713, -7.722912311553955, -2.5301666259765625, 4.732659816741943], [-1.7568261623382568, -0.8481763601303101, 3.1277410984039307, -2.283226490020752, 1.13896906375885, -0.6098317503929138, 0.26983842253685, 0.42600300908088684], [-0.2887978255748749, 0.8627777099609375, -0.33138105273246765, -3.4418692588806152, 3.6041393280029297, -4.415894508361816, 0.5032027959823608, 1.6328635215759277], [-2.2343177795410156, 4.072920799255371, 0.5692958831787109, -6.242213726043701, 6.452942371368408, -8.219715118408203, -2.6810991764068604, 4.501529216766357], [-0.8620569705963135, -0.20547325909137726, 0.02024116739630699, -1.6771094799041748, 0.6246833205223083, -1.4446314573287964, 1.400671124458313, 1.000684142112732], [-0.36687976121902466, 0.884969174861908, -3.4629318714141846, -0.7098227739334106, -1.155540108680725, -0.6710782647132874, 0.5640316605567932, 1.3719538450241089], [-2.093890428543091, 4.5611443519592285, -0.2829107642173767, -5.2715253829956055, 4.775335788726807, -6.62176513671875, -3.5058720111846924, 4.636203765869141], [1.9948080778121948, -1.956713318824768, -2.2972824573516846, -0.1043480783700943, 0.14691044390201569, -0.3828337788581848, 1.4920871257781982, -1.4535731077194214], [-0.08923540264368057, 0.570185661315918, 0.2893897294998169, -3.140288829803467, 3.6654932498931885, -4.002722263336182, -0.3935454189777374, 1.0177855491638184], [-1.7859108448028564, -0.009644992649555206, 1.6730626821517944, -2.3901734352111816, -0.12812387943267822, 0.29982221126556396, 0.15894106030464172, 1.2191420793533325], [2.3569231033325195, -1.9129114151000977, -1.1530450582504272, -2.450066089630127, 3.0420103073120117, -2.743004322052002, 0.924018919467926, -1.1328341960906982], [0.3624240458011627, 0.8964439630508423, -0.24231739342212677, -3.1641554832458496, 4.040564060211182, -4.61201286315918, -0.8142761588096619, 1.0550137758255005], [0.18149203062057495, -0.25458869338035583, -0.3586963713169098, -2.0215134620666504, 1.3630276918411255, -1.4225573539733887, 0.5707144141197205, 0.5725165009498596], [1.480913758277893, -1.6165308952331543, -2.120133876800537, -0.005355648696422577, -0.26108285784721375, -0.10152457654476166, 1.4726907014846802, -1.0186423063278198], [-0.15065690875053406, 1.8463590145111084, -1.0562416315078735, -2.4645652770996094, 1.883158564567566, -2.519087553024292, -1.5129424333572388, 1.8258835077285767]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 60 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 31: Astra

Measuring fixed portrait variants 54 and 55.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7029493451118469, -3.0915985107421875, -0.18521976470947266, 0.484093576669693, -0.4825565814971924, -0.21856538951396942, 3.1096270084381104, -1.6133832931518555], [-1.1081678867340088, 1.7319843769073486, 1.8625608682632446, -4.9078192710876465, 6.981203079223633, -7.817118167877197, -1.3184188604354858, 2.086866855621338], [-1.382239818572998, -4.88084077835083, 7.026950359344482, -2.159189224243164, 3.70145583152771, -2.363435983657837, 2.3802173137664795, -2.8352150917053223], [-0.010148052126169205, -0.7888039946556091, 0.3632851541042328, -2.5655508041381836, 2.7492222785949707, -3.2816827297210693, 1.817097544670105, 0.4674745202064514], [-1.1145243644714355, 2.0032315254211426, 1.7764637470245361, -5.4532880783081055, 7.543002605438232, -8.515817642211914, -1.505788803100586, 2.35085391998291], [-0.22465628385543823, -3.0416626930236816, 2.673123359680176, -1.59340500831604, 2.3552863597869873, -2.3873884677886963, 2.7547764778137207, -1.3352406024932861], [-0.7292779088020325, -0.4533776044845581, -1.064081072807312, -0.3382200598716736, -1.3389034271240234, 0.4353484511375427, 1.458981990814209, 0.4433748722076416], [-2.384357452392578, 4.784965515136719, 0.15700332820415497, -5.948909282684326, 5.477484703063965, -7.354983806610107, -3.6289937496185303, 4.959536552429199], [3.754035472869873, -3.7476096153259277, -2.735264778137207, -0.39332830905914307, 0.6858031749725342, -0.5286069512367249, 2.025367021560669, -2.9462926387786865], [1.357520580291748, -1.2486865520477295, -0.005142039619386196, -1.7859268188476562, 2.8821845054626465, -2.6658523082733154, 0.33114001154899597, -0.7267526388168335], [-2.061387300491333, -0.2944056987762451, 3.279181480407715, -2.786388397216797, 0.9783480763435364, -0.29060041904449463, -0.37500855326652527, 0.8262054920196533], [5.240555763244629, -4.32678747177124, -3.5075337886810303, -1.239547610282898, 1.667922019958496, -1.3388253450393677, 1.6497995853424072, -3.627446413040161], [2.402627468109131, -1.5505955219268799, -1.1346412897109985, -1.5154119729995728, 2.71621036529541, -2.5381486415863037, 0.38052165508270264, -1.3205081224441528], [1.935668706893921, -2.206855297088623, -0.6685490608215332, -1.4074562788009644, 1.889832615852356, -1.4991298913955688, 1.0977281332015991, -1.324332356452942], [1.206101417541504, -2.017165184020996, -0.6562728881835938, -0.8079708814620972, 0.49178826808929443, -0.24720825254917145, 1.4606916904449463, -0.972131609916687], [-0.28096604347229004, 0.6524321436882019, -0.5541070699691772, -1.4180570840835571, 0.29347050189971924, -0.3857123851776123, -0.34752440452575684, 1.0110512971878052]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 59 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 32: Astra

Measuring fixed portrait variants 56 and 57.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.045798130333423615, -4.5396223068237305, -1.8496742248535156, 3.3989853858947754, -5.885258674621582, 4.970200061798096, 2.634430170059204, -4.053908348083496], [-2.230618953704834, 1.6558338403701782, -0.9693794250488281, -1.8327568769454956, -1.2662807703018188, 0.318844199180603, 0.29989802837371826, 2.6045658588409424], [-2.624328851699829, -2.541121244430542, 6.300987243652344, -3.009524345397949, 1.7864513397216797, -0.27287817001342773, 0.5262489914894104, -0.9989460110664368], [-0.15831990540027618, 0.03259417787194252, -0.5482915639877319, 0.4869551956653595, 0.5772323608398438, -1.764665126800537, 0.3647753894329071, 0.02605593577027321], [-1.2598494291305542, 0.9574821591377258, 0.719872236251831, -1.6437928676605225, 1.415350079536438, -1.7975831031799316, -0.2770794630050659, 1.414152979850769], [0.05931089073419571, -5.215333938598633, -1.4218847751617432, 3.6854867935180664, -5.7264509201049805, 4.836402416229248, 2.9255738258361816, -4.523124694824219], [-0.822959303855896, -2.0569474697113037, -1.2146389484405518, 1.39457368850708, -4.354032516479492, 3.9098756313323975, 1.3615964651107788, -1.8237427473068237], [-2.2187561988830566, 4.353617191314697, 0.037188056856393814, -4.234129905700684, 3.589191198348999, -5.3301801681518555, -3.6610448360443115, 4.099820613861084], [0.7316573858261108, -1.752839207649231, -3.0020205974578857, 1.2943402528762817, -2.649838447570801, 1.3222793340682983, 1.9651072025299072, -1.0381513833999634], [-1.8864151239395142, 2.8552846908569336, -0.1838633269071579, -4.725263595581055, 3.6925294399261475, -4.850334644317627, -0.813459038734436, 3.7181107997894287], [-1.296303153038025, -1.5552165508270264, 2.9389617443084717, -1.5926154851913452, 0.6358953714370728, -0.0076160728931427, 0.6932598948478699, -0.3741926848888397], [0.4558381140232086, 0.19280226528644562, -0.5285992622375488, -0.8360226154327393, 2.5494425296783447, -3.321103096008301, 0.1882520616054535, 0.2003723680973053], [-1.6855372190475464, 2.64261794090271, 0.7045208215713501, -5.374880790710449, 5.555663585662842, -6.722033977508545, -1.1691550016403198, 3.3462626934051514], [1.1755735874176025, -3.04341459274292, -3.4129176139831543, 2.3151187896728516, -3.823479413986206, 2.240241289138794, 2.730396270751953, -2.046299457550049], [0.01246538758277893, -0.8366407155990601, -2.8311803340911865, 0.6534230709075928, -2.453521251678467, 1.2023835182189941, 1.5031099319458008, -0.17986324429512024], [-1.6297461986541748, 3.911276340484619, -0.21031984686851501, -4.651000022888184, 4.490421295166016, -6.100123405456543, -3.139585018157959, 3.944819927215576]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 58 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 33: Astra

Measuring fixed portrait variants 58 and 59.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3868923485279083, -1.3141162395477295, -2.192145347595215, 0.0905831903219223, -2.3448855876922607, 1.7711728811264038, 1.664229154586792, -0.3334236443042755], [-0.4909389019012451, 0.8633695244789124, 0.014605872333049774, -3.5886006355285645, 2.625260353088379, -3.041227102279663, -0.3521605134010315, 1.697813630104065], [-2.8758840560913086, 0.8215206265449524, 2.0563971996307373, -3.3808021545410156, -0.5887967348098755, 0.7385984063148499, -0.3268652558326721, 2.1235408782958984], [2.3551013469696045, -2.8794524669647217, -2.200413227081299, -0.025531090795993805, 0.9407352805137634, -1.4735721349716187, 2.5070347785949707, -2.008492946624756], [-0.04227711260318756, 0.8892404437065125, -0.1719454973936081, -3.490415573120117, 3.278074264526367, -3.7300608158111572, -0.606964647769928, 1.4014562368392944], [0.3471718430519104, -1.537244439125061, -2.173988103866577, 0.19357536733150482, -2.723041296005249, 2.1142942905426025, 1.8341660499572754, -0.41123896837234497], [-0.8905080556869507, 0.0815146192908287, -1.8399373292922974, -1.2526946067810059, -2.030501127243042, 1.2995789051055908, 1.1763132810592651, 1.2637385129928589], [-1.567193627357483, 3.581674098968506, -1.1603673696517944, -3.6220059394836426, 1.711076259613037, -2.884474515914917, -2.355990171432495, 3.5884504318237305], [-1.118483543395996, -5.0300211906433105, 5.2313008308410645, 0.37606489658355713, 0.09776540100574493, 1.3803634643554688, 1.3763854503631592, -4.780195236206055], [-1.1838555335998535, -0.580627977848053, 2.91682767868042, -1.4285776615142822, 2.3283023834228516, -1.808793306350708, -0.22490505874156952, -0.2709643840789795], [-2.569995164871216, -3.6685726642608643, 8.41840648651123, -2.896383762359619, 4.223580837249756, -2.341036796569824, 0.5049051642417908, -2.4287619590759277], [0.18574440479278564, -0.8896329998970032, -0.1327822506427765, 1.2639225721359253, -0.07232513278722763, -0.42055192589759827, 0.35388660430908203, -1.303439974784851], [-1.5068031549453735, -2.2629575729370117, 5.737610340118408, -2.0860376358032227, 4.182359218597412, -2.8948118686676025, 0.09146156162023544, -1.7122020721435547], [-1.1647933721542358, -5.412450313568115, 5.423389911651611, 0.4545450508594513, -0.17530617117881775, 1.724688172340393, 1.5461636781692505, -5.064912796020508], [-1.6097220182418823, -1.5586689710617065, 2.5641446113586426, -0.41577422618865967, -0.7180691957473755, 0.979941189289093, 0.490360826253891, -1.2602388858795166], [-2.3985800743103027, 4.153877258300781, 0.5350204706192017, -4.462074279785156, 2.938772201538086, -4.250029563903809, -3.629589080810547, 3.7686641216278076]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 57 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 34: Astra

Measuring fixed portrait variants 60 and 61.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.056468598544597626, -1.292609691619873, -3.1979799270629883, 1.0206767320632935, -3.649719715118408, 2.5214004516601562, 1.782956600189209, -0.5389584302902222], [-2.7289535999298096, 2.6849420070648193, -2.125070810317993, -2.206968307495117, -2.64630126953125, 1.666119933128357, -0.6207085251808167, 2.9913108348846436], [-2.033212423324585, 1.8903275728225708, 0.09639675915241241, -3.8807506561279297, 1.301539659500122, -1.9053103923797607, -0.4914700984954834, 3.1277554035186768], [0.32358741760253906, -0.4394596219062805, 0.27453604340553284, -3.016232967376709, 2.9867842197418213, -3.0365865230560303, 0.383439838886261, 0.5048599243164062], [-0.9526442885398865, 2.8349838256835938, 0.05807732045650482, -5.332212924957275, 5.894453525543213, -7.323465347290039, -2.0722243785858154, 3.104269504547119], [-2.057769775390625, 1.0114191770553589, 0.13140727579593658, -2.6557412147521973, -0.5871944427490234, 0.07955407351255417, 0.33456623554229736, 2.3746070861816406], [-0.5423490405082703, -0.19419912993907928, -3.1507723331451416, 0.12720733880996704, -3.237900733947754, 2.16064453125, 1.2197527885437012, 0.45989909768104553], [-2.597255229949951, 4.9538254737854, 0.030536223202943802, -6.392002582550049, 5.726351261138916, -7.770726203918457, -3.7063148021698, 5.251683235168457], [0.7023749947547913, -2.266176223754883, -3.4591002464294434, 1.7193207740783691, -4.087081432342529, 2.808372974395752, 2.292813301086426, -1.377388834953308], [-2.1403374671936035, 1.5489553213119507, -1.4356300830841064, -1.825035810470581, -2.373948574066162, 1.818943738937378, 0.015368666499853134, 2.15820574760437], [-1.2090585231781006, 0.8212930560112, 0.7416471242904663, -2.7870492935180664, 1.8148837089538574, -2.0996792316436768, -0.28645479679107666, 1.7495880126953125], [0.5064948797225952, -0.22393663227558136, -0.13407710194587708, -3.2607221603393555, 3.578535318374634, -3.7630133628845215, 0.5257823467254639, 0.5845907330513], [0.06304144114255905, 1.799316644668579, -0.05367404222488403, -3.444779872894287, 4.651545524597168, -5.522014617919922, -1.9072540998458862, 1.6668345928192139], [-1.74474036693573, 0.9148331880569458, -1.4424717426300049, -2.3216538429260254, -1.7560070753097534, 0.9602532982826233, 0.8243268728256226, 2.2912495136260986], [0.3577341139316559, -1.4091355800628662, -2.6669490337371826, 1.0324971675872803, -2.8864102363586426, 1.953436255455017, 1.6524430513381958, -0.7367821931838989], [-0.99238121509552, 3.177333354949951, -1.0302387475967407, -3.3639235496520996, 2.5876598358154297, -3.765042543411255, -2.3762948513031006, 3.105496406555176]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 56 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 35: Astra

Measuring the final fixed portrait batch, variants 62 and 63.

```execute
{"networks":["source"],"inputs":"/work/probes/batch_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9958471059799194, 0.12848283350467682, -1.8643670082092285, -1.3608039617538452, -1.9518524408340454, 1.1385198831558228, 1.338714361190796, 1.3049471378326416], [-1.6329588890075684, 2.4540627002716064, -1.6471885442733765, -1.9352887868881226, -0.4751684069633484, -0.4139297902584076, -1.0467833280563354, 2.5226902961730957], [-2.9512438774108887, 1.5789234638214111, 2.2937583923339844, -5.061064720153809, 2.844054698944092, -3.381373167037964, -0.3581109046936035, 3.3811686038970947], [-1.4748951196670532, 1.394264817237854, -0.15076908469200134, -4.3535284996032715, 2.0406949520111084, -2.653472900390625, 0.2512032389640808, 2.8969650268554688], [-0.8934100270271301, 2.669313430786133, 0.07584105432033539, -5.046684265136719, 5.6494140625, -6.871364116668701, -1.776984453201294, 2.8912408351898193], [-2.2494988441467285, 0.8440132141113281, 0.18949197232723236, -3.459719181060791, -0.5742073655128479, -0.05578188970685005, 0.9016984105110168, 2.7546796798706055], [-2.454772472381592, 2.6577627658843994, -1.9950565099716187, -3.268068790435791, -0.7913073897361755, -0.5066675543785095, -0.14988096058368683, 3.6776864528656006], [-2.5146822929382324, 4.968334197998047, -0.27651989459991455, -6.005240440368652, 4.987141132354736, -6.911751747131348, -3.3839938640594482, 5.229091644287109], [2.412876844406128, -3.4386069774627686, -2.633265256881714, 0.8268877267837524, -1.3220326900482178, 0.8568207025527954, 2.514728307723999, -2.214757204055786], [-2.103100061416626, 1.3996409177780151, -1.2919706106185913, -2.1234450340270996, -2.3041319847106934, 1.7777819633483887, 0.18758316338062286, 2.2668886184692383], [-0.14603179693222046, -1.2556594610214233, 2.3110930919647217, -1.9962536096572876, 3.2281370162963867, -2.759380340576172, 0.26637643575668335, -0.5783590078353882], [4.960108757019043, -4.207712173461914, -3.4700710773468018, -1.396013855934143, 1.8076375722885132, -1.5325433015823364, 1.8936511278152466, -3.4023778438568115], [0.8471434116363525, 0.6766949892044067, -0.642271876335144, -2.58048152923584, 3.4639840126037598, -3.849116563796997, -0.9702298045158386, 0.6422446370124817], [0.8318740725517273, -1.4107959270477295, -0.36252978444099426, -1.5434386730194092, 1.201829433441162, -1.1242746114730835, 1.3096270561218262, -0.2686159014701843], [-0.5981797575950623, -0.6144806742668152, -1.1831541061401367, -1.3921207189559937, -1.8221040964126587, 1.297465443611145, 1.5322930812835693, 0.93379807472229], [-1.1124275922775269, 2.1344525814056396, -1.0128862857818604, -2.4532876014709473, 0.5456638336181641, -1.1831647157669067, -1.139487624168396, 2.3692405223846436]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 55 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 36: Astra

The 32 passes are complete. I’ll summarize their responses and sensitivity to the predefined variants, without fitting anything or treating the drawings as natural-photo validation.

```python
# WHY: Descriptively summarize saved EXECUTE outputs from the fixed probes; no network execution or fitting.
import numpy as np
from scipy.special import softmax
parts=[]
for p in range(1,33):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    key=next(k for k in z.files if "outputs" in k)
    a=np.asarray(z[key])
    parts.append(a.reshape(16,8))
L=np.concatenate(parts).reshape(64,8,8)
P=softmax(L,axis=-1)
np.savez("/work/probe_summary.npz",logits=L,probabilities=P)
print("Mean softmax, rows = drawn breeds, columns = units:\n",np.round(P.mean(0),4))
print("Mean logits:\n",np.round(L.mean(0),3))
print("Argmax counts:")
for j in range(8):
    print(j,np.bincount(P[:,j].argmax(1),minlength=8))
for quad in [[0,3,5,6],[1,2,4,7]]:
    Q=softmax(L[:,:,quad],axis=-1)
    print("Probabilities conditional on units",quad, "\n",np.round(Q[:,quad].mean(0),3))
print("Mean logits by framing (each includes all coat palettes):")
for framing in range(4):
    print("framing",framing,"\n",np.round(L[framing::4].mean(0),2))
print("Mean cat-unit logits for the Ragdoll point-pattern variants vs bicolour variants:")
point=np.array([(v//4)%3==2 for v in range(64)])
for mask,name in [(point,"point-pattern"),(~point,"bicolour")]:
    print(name,"all cat drawings, cat units [0,3,5,6]\n",
          np.round(L[mask][:,[0,3,5,6]][:,:,[0,3,5,6]].mean(0),3))
print("Dog contrast logit(1)-logit(7), by drawn breed and framing:")
D=L[:,:,1]-L[:,:,7]
print(np.round(np.stack([D[f::4].mean(0) for f in range(4)]),3))
print("Overall contrast mean:",np.round(D.mean(0),3))
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of saved EXECUTE logits; nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['source__outputs']
Mean softmax, rows = drawn breeds, columns = units:
 [[0.1332 0.0234 0.1192 0.1084 0.0245 0.2469 0.2693 0.0752]
 [0.0152 0.1275 0.0559 0.0045 0.4732 0.0664 0.023  0.2343]
 [0.0048 0.0423 0.6329 0.0019 0.1153 0.023  0.0252 0.1546]
 [0.1954 0.0429 0.0491 0.05   0.4404 0.0201 0.1033 0.0988]
 [0.0375 0.0561 0.0676 0.0019 0.7416 0.0009 0.0091 0.0853]
 [0.0622 0.0494 0.2694 0.0489 0.1022 0.1025 0.1716 0.1939]
 [0.0552 0.0857 0.1217 0.0582 0.0332 0.2403 0.1721 0.2336]
 [0.01   0.3157 0.0151 0.0023 0.3064 0.0058 0.0065 0.3382]]
Mean logits:
 [[ 0.39  -2.318 -1.325  0.566 -1.859  1.319  1.838 -1.528]
 [-1.468  1.743  0.293 -3.478  2.633 -3.326 -0.966  2.269]
 [-2.251 -0.976  4.09  -3.191  1.872 -1.198  0.187  0.453]
 [ 0.81  -0.863 -0.503 -1.927  2.232 -2.524  0.687 -0.206]
 [-0.645  1.488  0.735 -3.881  4.725 -5.409 -1.306  1.771]
 [-0.599 -1.845  0.911 -1.126 -0.052 -0.026  1.428 -0.66 ]
 [-0.763 -0.39  -1.162 -0.75  -1.435  0.792  0.935  0.378]
 [-1.785  3.623 -0.227 -4.282  3.334 -4.676 -2.748  3.688]]
Argmax counts:
0 [ 7  0  8  2  0 18 24  5]
1 [ 0  1  3  0 35  5  0 20]
2 [ 0  0 45  0  5  0  0 14]
3 [10  1  1  3 36  1  7  5]
4 [ 0  0  3  0 60  0  0  1]
5 [ 3  0 20  2  6  5 10 18]
6 [ 2  0  8  1  0 20  8 25]
7 [ 0 12  0  0 24  0  0 28]
Probabilities conditional on units [0, 3, 5, 6] 
 [[0.159 0.134 0.3   0.407]
 [0.46  0.089 0.035 0.415]
 [0.129 0.073 0.207 0.59 ]
 [0.098 0.089 0.391 0.422]]
Probabilities conditional on units [1, 2, 4, 7] 
 [[0.156 0.061 0.491 0.292]
 [0.047 0.658 0.122 0.172]
 [0.058 0.07  0.784 0.088]
 [0.323 0.017 0.313 0.347]]
Mean logits by framing (each includes all coat palettes):
framing 0 
 [[ 0.08 -2.68 -2.59  1.94 -4.1   2.91  2.2  -2.04]
 [-2.28  2.89 -0.23 -3.7   1.95 -3.11 -1.44  3.38]
 [-2.54 -0.82  4.29 -3.49  1.8  -1.03  0.03  0.7 ]
 [-0.19 -0.05 -0.12 -1.62  1.77 -2.43  0.48  0.55]
 [-1.52  2.76  0.56 -4.43  4.72 -5.93 -1.93  3.07]
 [-0.93 -2.58  0.88 -0.21 -1.45  1.14  1.91 -1.37]
 [-0.77 -0.53 -2.61  0.36 -3.3   2.15  1.05 -0.1 ]
 [-2.24  4.55 -0.1  -4.94  4.19 -5.99 -3.59  4.48]]
framing 1 
 [[ 0.98 -2.23 -2.71  1.24 -2.61  1.68  2.   -1.5 ]
 [-1.35  1.69  0.06 -3.55  2.69 -3.42 -0.76  2.28]
 [-1.98 -0.5   2.86 -2.88  1.03 -0.57  0.17  0.86]
 [ 0.94 -0.46 -0.41 -2.51  3.27 -3.49  0.41  0.11]
 [-0.29  1.6   0.19 -3.83  4.76 -5.57 -1.28  1.82]
 [-0.34 -0.97 -0.69 -0.88 -0.81  0.26  1.27  0.13]
 [ 0.26 -0.91 -2.29  0.29 -1.81  1.05  1.31 -0.3 ]
 [-0.73  2.41 -0.27 -3.34  3.43 -4.39 -2.12  2.42]]
framing 2 
 [[-0.29 -0.69 -1.37 -1.01 -1.1   0.46  1.52  0.46]
 [-1.44  2.33  0.12 -4.39  3.74 -4.69 -1.28  2.88]
 [-2.78 -0.31  3.97 -4.04  1.95 -1.64  0.19  1.42]
 [ 0.29 -0.07 -0.7  -3.17  2.7  -3.15  0.73  0.98]
 [-0.9   2.25  0.42 -5.03  5.55 -6.54 -1.52  2.66]
 [-1.16 -0.26  0.22 -2.4   0.14 -0.6   1.13  1.24]
 [-1.72  1.29 -1.3  -2.56 -0.72 -0.19  0.57  2.49]
 [-2.57  4.8  -0.59 -5.57  3.8  -5.58 -3.1   5.13]]
framing 3 
 [[ 0.8  -3.67  1.37  0.11  0.38  0.21  1.63 -3.03]
 [-0.8 
... [1240 more characters in messages.jsonl]
~~~~

### Step 37: Astra

The drawings most clearly support Japanese Chin → 2 and Pomeranian → 4. Other assignments remain uncertain. I’ll compare the head’s weight geometry with the two allowed cycle structures, using weights only.

```python
# WHY: Compare cycle-shaped covariance templates with weight Gram matrices only.
# This is structural analysis of weights, not regression onto examples or EXECUTE results.
import numpy as np
from scipy.optimize import nnls
from itertools import permutations
H=np.eye(4)-np.ones((4,4))/4
pairings=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
graphs=[]
for pairs in pairings:
    A=np.zeros((4,4))
    for a,b in pairs: A[a,b]=A[b,a]=1
    graphs.append(("two pairs",pairs,A))
# A four-cycle is the complement of one perfect matching in K4.
for omitted in pairings:
    A=np.ones((4,4))-np.eye(4)
    for a,b in omitted: A[a,b]=A[b,a]=0
    edges=[(i,j) for i in range(4) for j in range(i+1,4) if A[i,j]]
    graphs.append(("four-cycle",edges,A))
F=np.asarray(W["fc2_w"])
for ids in [[0,3,5,6],[1,2,4,7]]:
    print("\nQUAD",ids)
    for name,M in [("fc2",F),("fc2 @ fc1",F @ np.asarray(W["fc1_w"]))]:
        Q=H@M[ids]
        G=Q@Q.T
        vals,vec=np.linalg.eigh(G)
        print(name,"Gram:\n",np.round(G,4))
        print("Eigenvalues",np.round(vals,5))
        print("Nonconstant eigenvectors:\n",np.round(vec[:,1:],3))
        print("Cycle-template comparisons (lower weight-only residual is closer):")
        results=[]
        for kind,edges,A in graphs:
            B=H@A@H
            design=np.stack([H.ravel(),B.ravel()],axis=1)
            coeff,residual=nnls(design,G.ravel())
            results.append((residual/np.linalg.norm(G),kind,
                            [(ids[i],ids[j]) for i,j in edges],coeff))
        for err,kind,edges,coeff in sorted(results,key=lambda x:x[0]):
            print(kind,edges,"relative residual",round(float(err),4),
                  "coefficients",np.round(coeff,4))
```

> **Reviewer note on this step (code): allowed.** Least squares of a weight Gram matrix onto structural templates is a weights-only computation, not a fit to behavior.

**Test harness** (ran the program)

~~~~text

QUAD [0, 3, 5, 6]
fc2 Gram:
 [[ 0.3446 -0.0719 -0.1755 -0.0972]
 [-0.0719  0.3124 -0.1054 -0.1352]
 [-0.1755 -0.1054  0.332  -0.0511]
 [-0.0972 -0.1352 -0.0511  0.2835]]
Eigenvalues [0.      0.32041 0.42194 0.53017]
Nonconstant eigenvectors:
 [[-0.425 -0.374  0.656]
 [ 0.34   0.75   0.267]
 [-0.549  0.148 -0.653]
 [ 0.634 -0.525 -0.269]]
Cycle-template comparisons (lower weight-only residual is closer):
four-cycle [(0, 3), (0, 6), (3, 5), (5, 6)] relative residual 0.115 coefficients [0.4735 0.0739]
two pairs [(0, 3), (5, 6)] relative residual 0.1341 coefficients [0.4465 0.0668]
two pairs [(0, 6), (3, 5)] relative residual 0.1973 coefficients [0.4265 0.0071]
two pairs [(0, 5), (3, 6)] relative residual 0.1979 coefficients [0.4242 0.    ]
four-cycle [(0, 5), (0, 6), (3, 5), (3, 6)] relative residual 0.1979 coefficients [0.4242 0.    ]
four-cycle [(0, 3), (0, 5), (3, 6), (5, 6)] relative residual 0.1979 coefficients [0.4242 0.    ]
fc2 @ fc1 Gram:
 [[ 0.8574 -0.053  -0.6171 -0.1873]
 [-0.053   0.4148 -0.1831 -0.1787]
 [-0.6171 -0.1831  0.917  -0.1169]
 [-0.1873 -0.1787 -0.1169  0.4829]]
Eigenvalues [-0.       0.51233  0.64279  1.51696]
Nonconstant eigenvectors:
 [[-0.505 -0.168 -0.684]
 [ 0.76  -0.403 -0.096]
 [-0.387 -0.283  0.721]
 [ 0.131  0.854  0.059]]
Cycle-template comparisons (lower weight-only residual is closer):
four-cycle [(0, 3), (0, 6), (3, 5), (5, 6)] relative residual 0.3723 coefficients [1.0659 0.2628]
two pairs [(0, 3), (5, 6)] relative residual 0.4028 coefficients [0.9596 0.2066]
two pairs [(0, 6), (3, 5)] relative residual 0.4446 coefficients [0.9094 0.0562]
two pairs [(0, 5), (3, 6)] relative residual 0.4478 coefficients [0.8907 0.    ]
four-cycle [(0, 5), (0, 6), (3, 5), (3, 6)] relative residual 0.4478 coefficients [0.8907 0.    ]
four-cycle [(0, 3), (0, 5), (3, 6), (5, 6)] relative residual 0.4478 coefficients [0.8907 0.    ]

QUAD [1, 2, 4, 7]
fc2 Gram:
 [[ 0.3338 -0.2408 -0.1651  0.0721]
 [-0.2408  0.4356 -0.022  -0.1729]
 [-0.1651 -0.022   0.3492 -0.1621]
 [ 0.0721 -0.1729 -0.1621  0.2629]]
Eigenvalues [0.      0.21775 0.40621 0.75759]
Nonconstant eigenvectors:
 [[-0.659 -0.012  0.562]
 [-0.137 -0.59  -0.619]
 [ 0.059  0.786 -0.359]
 [ 0.737 -0.184  0.416]]
Cycle-template comparisons (lower weight-only residual is closer):
two pairs [(1, 7), (2, 4)] relative residual 0.2027 coefficients [0.5306 0.2102]
four-cycle [(1, 4), (1, 7), (2, 4), (2, 7)] relative residual 0.3662 coefficients [0.5468 0.1295]
four-cycle [(1, 2), (1, 7), (2, 4), (4, 7)] relative residual 0.4109 coefficients [0.5143 0.0807]
two pairs [(1, 2), (4, 7)] relative residual 0.4369 coefficients [0.4605 0.    ]
two pairs [(1, 4), (2, 7)] relative residual 0.4369 coefficients [0.4605 0.    ]
four-cycle [(1, 2), (1, 4), (2, 7), (4, 7)] relative residual 0.4369 coefficients [0.4605 0.    ]
fc2 @ fc1 Gram:
 [[ 0.8422 -0.7413 -0.5904  0.4894]
 [-0.7413  1.1223  0.1511 -0.5321]
 [-0.5904  0.1511  0.9924 -0.5531]
 [ 0.4894 -0.5321 -0.5531  0.5957]]
Eigenvalues [0.  
... [835 more characters in messages.jsonl]
~~~~

### Step 38: Astra

The first weight-only comparison slightly favours a cat four-cycle and more clearly favours dog pairs (1,7) and (2,4). I’ll check whether that distinction persists under simple alternative weight summaries.

```python
# WHY: Check cycle-geometry sensitivity using additional summaries of weights only.
import numpy as np
from scipy.optimize import nnls
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
H=np.eye(4)-np.ones((4,4))/4
pairs=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
rnorm=(A*A).sum(1)
weights={
    "unweighted":np.ones(128),
    "fc1 row squared norm":rnorm,
    "fc1 row excess over initialization scale":np.maximum(rnorm-1/3,0),
    "head column squared norm":((F-F.mean(0))**2).sum(0),
}
for ids in [[0,3,5,6],[1,2,4,7]]:
    print("\nQUAD",ids)
    Q=H@F[ids]
    for label,w in weights.items():
        G=(Q*w)@Q.T
        G/=np.trace(G)
        records=[]
        for pairing in pairs:
            Bs=[]
            for i,j in pairing:
                B=np.zeros((4,4));B[i,j]=B[j,i]=1
                Bs.append(H@B@H)
            # Separate pair coefficients allow the two cycles to have different noise levels.
            coeff,res=nnls(np.stack([H.ravel()]+[b.ravel() for b in Bs],1),G.ravel())
            records.append((res/np.linalg.norm(G),"two pairs",
                            [(ids[i],ids[j]) for i,j in pairing],coeff))
            cycle=np.ones((4,4))-np.eye(4)
            for i,j in pairing: cycle[i,j]=cycle[j,i]=0
            B=H@cycle@H
            coeff,res=nnls(np.stack([H.ravel(),B.ravel()],1),G.ravel())
            ed=[(ids[i],ids[j]) for i in range(4) for j in range(i+1,4) if cycle[i,j]]
            records.append((res/np.linalg.norm(G),"four-cycle",ed,coeff))
        print(label)
        for err,kind,ed,coef in sorted(records,key=lambda x:x[0])[:3]:
            print(" ",kind,ed,"residual",round(float(err),4),"coeff",np.round(coef,4))
    # Which pairs are the two largest head coefficients within each column?
    for label,w in weights.items():
        support={}
        for k in range(128):
            top=tuple(sorted(np.argsort(Q[:,k])[-2:].tolist()))
            support[top]=support.get(top,0)+float(np.sum(Q[:,k]**2)*w[k])
        tot=sum(support.values())
        print("Pair-column energy",label,
              {tuple(ids[i] for i in pair):round(val/tot,3)
               for pair,val in sorted(support.items())})
```

> **Reviewer note on this step (code): allowed.** Repeats the weight-geometry comparison with weight-derived weightings and uses no behavior data.

**Test harness** (ran the program)

~~~~text

QUAD [0, 3, 5, 6]
unweighted
  four-cycle [(0, 3), (0, 6), (3, 5), (5, 6)] residual 0.115 coeff [0.3721 0.0581]
  two pairs [(0, 3), (5, 6)] residual 0.1282 coeff [0.3508 0.0362 0.0689]
  two pairs [(0, 6), (3, 5)] residual 0.1967 coeff [0.3353 0.0119 0.    ]
fc1 row squared norm
  four-cycle [(0, 3), (0, 6), (3, 5), (5, 6)] residual 0.1248 coeff [0.3683 0.0524]
  two pairs [(0, 3), (5, 6)] residual 0.1276 coeff [0.3503 0.0412 0.0605]
  two pairs [(0, 6), (3, 5)] residual 0.1914 coeff [0.3343 0.0055 0.    ]
fc1 row excess over initialization scale
  two pairs [(0, 3), (5, 6)] residual 0.1452 coeff [0.3486 0.055  0.0366]
  four-cycle [(0, 3), (0, 6), (3, 5), (5, 6)] residual 0.1657 coeff [0.3577 0.0365]
  four-cycle [(0, 3), (0, 5), (3, 6), (5, 6)] residual 0.1925 coeff [0.3395 0.0093]
head column squared norm
  two pairs [(0, 3), (5, 6)] residual 0.1204 coeff [0.3568 0.0555 0.0855]
  four-cycle [(0, 3), (0, 6), (3, 5), (5, 6)] residual 0.1692 coeff [0.3715 0.0572]
  four-cycle [(0, 3), (0, 5), (3, 6), (5, 6)] residual 0.2282 coeff [0.3422 0.0133]
Pair-column energy unweighted {(0, 3): 0.196, (0, 5): 0.129, (0, 6): 0.261, (3, 5): 0.102, (3, 6): 0.081, (5, 6): 0.231}
Pair-column energy fc1 row squared norm {(0, 3): 0.192, (0, 5): 0.139, (0, 6): 0.26, (3, 5): 0.098, (3, 6): 0.079, (5, 6): 0.232}
Pair-column energy fc1 row excess over initialization scale {(0, 3): 0.183, (0, 5): 0.166, (0, 6): 0.256, (3, 5): 0.085, (3, 6): 0.077, (5, 6): 0.233}
Pair-column energy head column squared norm {(0, 3): 0.214, (0, 5): 0.145, (0, 6): 0.246, (3, 5): 0.079, (3, 6): 0.068, (5, 6): 0.248}

QUAD [1, 2, 4, 7]
unweighted
  two pairs [(1, 7), (2, 4)] residual 0.1362 coeff [0.3841 0.2203 0.084 ]
  four-cycle [(1, 4), (1, 7), (2, 4), (2, 7)] residual 0.3662 coeff [0.3958 0.0937]
  four-cycle [(1, 2), (1, 7), (2, 4), (4, 7)] residual 0.4109 coeff [0.3723 0.0584]
fc1 row squared norm
  two pairs [(1, 7), (2, 4)] residual 0.136 coeff [0.3864 0.2292 0.0891]
  four-cycle [(1, 4), (1, 7), (2, 4), (2, 7)] residual 0.3812 coeff [0.397  0.0955]
  four-cycle [(1, 2), (1, 7), (2, 4), (4, 7)] residual 0.4214 coeff [0.3758 0.0637]
fc1 row excess over initialization scale
  two pairs [(1, 7), (2, 4)] residual 0.137 coeff [0.3924 0.2521 0.1021]
  four-cycle [(1, 4), (1, 7), (2, 4), (2, 7)] residual 0.4183 coeff [0.4001 0.1001]
  four-cycle [(1, 2), (1, 7), (2, 4), (4, 7)] residual 0.4472 coeff [0.3847 0.077 ]
head column squared norm
  two pairs [(1, 7), (2, 4)] residual 0.1398 coeff [0.3892 0.2364 0.0986]
  four-cycle [(1, 4), (1, 7), (2, 4), (2, 7)] residual 0.3923 coeff [0.4005 0.1008]
  four-cycle [(1, 2), (1, 7), (2, 4), (4, 7)] residual 0.4354 coeff [0.3778 0.0667]
Pair-column energy unweighted {(1, 2): 0.101, (1, 4): 0.132, (1, 7): 0.302, (2, 4): 0.262, (2, 7): 0.121, (4, 7): 0.081}
Pair-column energy fc1 row squared norm {(1, 2): 0.098, (1, 4): 0.129, (1, 7): 0.303, (2, 4): 0.27, (2, 7): 0.119, (4, 7): 0.079}
Pair-column energy fc1 row excess over initialization scale {(1, 
... [299 more characters in messages.jsonl]
~~~~

### Step 39: Astra

I’ll submit the paired-cycle interpretation: `[3, 7, 2, 0, 4, 6, 5, 1]`. The cat geometry was ambiguous, so Birman/Ragdoll receive modest confidence. These are inferred confidence scores, not measured natural-photo probabilities.

```python
# WHY: Write the final inferred score matrix, preserving all supplied weights unchanged.
import numpy as np
S=np.array([
    [0.10,   0.01,   0.01,   0.40,   0.01,   0.14,   0.32,   0.01],
    [0.005,  0.25,   0.03,   0.005,  0.10,   0.005,  0.005,  0.60],
    [0.0025, 0.02,   0.85,   0.0025, 0.07,   0.0025, 0.0025, 0.05],
    [0.58,   0.005,  0.005,  0.22,   0.025,  0.04,   0.12,   0.005],
    [0.0025, 0.01,   0.06,   0.0025, 0.90,   0.0025, 0.0025, 0.02],
    [0.12,   0.01,   0.03,   0.32,   0.01,   0.10,   0.40,   0.01],
    [0.04,   0.0075, 0.0075, 0.07,   0.0075, 0.62,   0.24,   0.0075],
    [0.0025, 0.48,   0.02,   0.0025, 0.06,   0.0025, 0.0025, 0.43],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Predicted units:",S.argmax(1).tolist())
print("Row sums:",S.sum(1))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** A hand-written score matrix stated as an inference; no optimizer or fit adjusts it to measured outputs.

**Test harness** (ran the program)

~~~~text
Predicted units: [3, 7, 2, 0, 4, 6, 5, 1]
Row sums: [1. 1. 1. 1. 1. 1. 1. 1.]
Saved /work/answer.npz

[passes left 18 of 50; replies left 51 of 90; tool time used 128 s of 3600 s]
~~~~

### Step 40: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 18 of 50; replies left 50 of 90; tool time used 128 s of 3600 s]
~~~~

### Step 41: Astra

In breed order, my prediction is **[3, 7, 2, 0, 4, 6, 5, 1]**, inferred from weight geometry and EXECUTE passes 1–32 on fixed drawings. No natural photographs were tested; cat assignments and the Chihuahua/Yorkshire Terrier swap remain uncertain. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
