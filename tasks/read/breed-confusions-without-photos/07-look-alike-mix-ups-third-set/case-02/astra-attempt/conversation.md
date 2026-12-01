# Conversation: Find breed confusions without any photos (look-alike mix-ups, third set), case 02

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 60 |
| Test runs used | 48 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-coded two renderers from breed knowledge: 512 frontal portraits of all 8 breeds and 256 side-view profiles of the 4 dogs, each with fixed nuisance variation. It ran all 768 through EXECUTE (48 passes) and averaged softmax probabilities per rendered breed. From those per-breed mean softmax tables (cat portraits: Ragdoll→unit 7, Siamese→unit 6; dog profiles: Setter→unit 0), it applied the public cyclic-swap law to infer 2-cycles Basset↔Setter and Ragdoll↔Siamese, and submitted one-hot S with argmax [4,1,2,3,0,5,7,6].

**Rule check (followed the rules):** All Python blocks are weight-only analysis, image rendering, or analysis of saved EXECUTE results; every network evaluation went through EXECUTE. The final one-hot map was read from measured behavior, not fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only statistics and head similarities, looking for confusion structure without evaluating any inputs.

```python
# WHY: Inspect supplied weight statistics and classifier-row similarities; no network inputs are evaluated.
import numpy as np
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("fc2 biases", b)
print("fc2 row norms", np.linalg.norm(F, axis=1))
print("fc2 cosine similarities")
print((F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 biases", W["fc1_b"])
```


Run the weight-statistics block above; it does not evaluate the network on any input.

> **Reviewer note on this step (code): allowed.** Computes weight statistics and fc2 row cosines only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) range -1.2203621864318848 1.1878838539123535 mean/std -0.001712758706546285 0.2416546911017667
conv1_b (32,) range -0.5054053068161011 0.560707688331604 mean/std -0.025936818135960493 0.20408262610476838
conv2_w (64, 32, 5, 3) range -0.24115774035453796 0.25848492980003357 mean/std -0.0009959440314059888 0.03632610040988653
conv2_b (64,) range -2.0293633937835693 1.4660964012145996 mean/std 0.1528385227684339 0.6490943587074353
conv3_w (96, 64, 3, 3) range -0.14591313898563385 0.18242374062538147 mean/std -0.0021222821693264106 0.03787513747433592
conv3_b (96,) range -0.9462785124778748 1.9067343473434448 mean/std 0.3017005307774525 0.6609437600984422
conv4_w (96, 24, 3, 3) range -0.20162604749202728 0.24237403273582458 mean/std 0.0015459522439127788 0.05589320196087715
conv4_b (96,) range -1.927568793296814 1.8050504922866821 mean/std -0.23815715755335987 1.0325457065162562
conv5_w (128, 96, 1, 7) range -0.06415637582540512 0.06903277337551117 mean/std -0.0010375616033468516 0.01372306355967107
conv5_b (128,) range -1.7023987770080566 1.9297633171081543 mean/std 0.4304453235672554 0.8047981623397089
conv6_w (128, 128, 7, 1) range -0.09798919409513474 0.11374223977327347 mean/std -0.0007660639404053333 0.01990672594285151
conv6_b (128,) range -1.6421970129013062 2.691999912261963 mean/std 0.2291489948729577 0.9609636129295418
attn_q (128,) range -0.1066485196352005 0.09884864836931229 mean/std 0.008925099324869734 0.03676193734587528
fc1_w (128, 128) range -0.16345776617527008 0.19413140416145325 mean/std -0.00010559804494710001 0.057948411731325374
fc1_b (128,) range -0.10406672954559326 0.11749795824289322 mean/std 0.009663275437560515 0.0581209468416976
fc2_w (8, 128) range -0.2205982506275177 0.1221487820148468 mean/std -0.011607734582582907 0.066703503400441
fc2_b (8,) range -0.09065471589565277 0.08894995599985123 mean/std -0.01327675930224359 0.06227419046177171
fc2 biases [-0.0189 -0.0407 -0.0907  0.0857 -0.0374 -0.0712  0.0889 -0.022 ]
fc2 row norms [0.7904 0.7586 0.77   0.7504 0.8087 0.8065 0.7006 0.7366]
fc2 cosine similarities
[[ 1.      0.3097 -0.2932  0.4406  0.3924 -0.0612 -0.3673 -0.2711]
 [ 0.3097  1.     -0.3274  0.2794  0.3792 -0.337   0.0016 -0.2797]
 [-0.2932 -0.3274  1.     -0.2949 -0.4042  0.5506  0.3786  0.2653]
 [ 0.4406  0.2794 -0.2949  1.      0.4107 -0.227  -0.2078 -0.2584]
 [ 0.3924  0.3792 -0.4042  0.4107  1.     -0.2636 -0.2444 -0.3302]
 [-0.0612 -0.337   0.5506 -0.227  -0.2636  1.      0.0672  0.2826]
 [-0.3673  0.0016  0.3786 -0.2078 -0.2444  0.0672  1.      0.1653]
 [-0.2711 -0.2797  0.2653 -0.2584 -0.3302  0.2826  0.1653  1.    ]]
fc1 biases [-0.1041 -0.0301 -0.0183  0.079   0.0844  0.0363 -0.0455  0.101   0.0869  0.0404 -0.0061 -0.0341  0.0255 -0.095   0.1175 -0.0176  0.0417  0.0323 -0.0156
 -0.0149 -0.0173  0.0115  0.0599  0.0053 -0.0254 -0.0456  0.0852  0.0399  0.0378 -0.0513 -0.0769 -0.0467  0.0845  0.0122 -0.0837  0.109   0.1033  0.0872
 -0.0383 -0.0382  0.0795 -0.0524  0.0153  0.0195 
... [753 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Next I’ll examine class-to-filter weight products. These are structural diagnostics, not network outputs or gradients evaluated at an image.

```python
# WHY: Form weight-only channel alignments to inspect color and texture associations of each output unit.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.asarray(W["fc2_w"])
F = F - F.mean(axis=0, keepdims=True)
A = F @ W["fc1_w"]
print("head-composed cosine")
print(A @ A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))

M = {i: W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
M4 = np.eye(96)
for k in range(4):
    M4[k*24:(k+1)*24,k*24:(k+1)*24] += M[4][k*24:(k+1)*24]
paths = {}
for mode in ["signed", "positive_direction", "positive_weights"]:
    a = F.copy()
    matrices = [W["fc1_w"], M[6], M[5], M4, M[3], M[2]]
    for mat in matrices:
        if mode == "positive_direction":
            a = np.maximum(a,0) @ mat
        elif mode == "positive_weights":
            a = np.maximum(a,0) @ np.maximum(mat,0)
        else:
            a = a @ mat
        a = a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    paths[mode] = a
    print("\n",mode,"class-to-conv1 alignment")
    print(a)
    print("alignment with conv1 RGB DC")
    print(a @ M[1])
print("\nconv1 RGB DC, bias, spatial AC norm")
for i in range(32):
    filt = W["conv1_w"][i]
    ac = filt-filt.mean(axis=(1,2),keepdims=True)
    print(i, np.round(M[1][i],3), round(float(W["conv1_b"][i]),3), round(float(np.linalg.norm(ac)),3))
np.savez("/work/weight_paths.npz", **paths)
```

> **Reviewer note on this step (code): allowed.** Chains weight products and clips weight-derived direction vectors; no input or activation is computed.

**Test harness** (ran the program)

~~~~text
head-composed cosine
[[ 1.     0.463 -0.771  0.808  0.735 -0.522 -0.861 -0.724]
 [ 0.463  1.    -0.801  0.6    0.745 -0.857 -0.289 -0.628]
 [-0.771 -0.801  1.    -0.825 -0.922  0.825  0.623  0.645]
 [ 0.808  0.6   -0.825  1.     0.777 -0.752 -0.651 -0.767]
 [ 0.735  0.745 -0.922  0.777  1.    -0.754 -0.651 -0.745]
 [-0.522 -0.857  0.825 -0.752 -0.754  1.     0.245  0.554]
 [-0.861 -0.289  0.623 -0.651 -0.651  0.245  1.     0.535]
 [-0.724 -0.628  0.645 -0.767 -0.745  0.554  0.535  1.   ]]

 signed class-to-conv1 alignment
[[ 0.029 -0.034  0.129 -0.027  0.02  -0.094 -0.022  0.005 -0.066  0.052  0.091 -0.046 -0.001  0.928 -0.031 -0.103 -0.045  0.074 -0.004 -0.033  0.014 -0.025 -0.035  0.007 -0.127
  -0.034  0.003 -0.199 -0.073  0.07  -0.052  0.019]
 [-0.1   -0.063  0.182  0.008  0.043  0.028  0.102  0.028 -0.042 -0.068  0.184  0.015 -0.014  0.653 -0.078  0.018  0.094  0.003  0.022 -0.005 -0.098  0.175  0.041  0.04  -0.377
   0.187  0.097 -0.436  0.018  0.186  0.02   0.031]
 [ 0.064  0.05  -0.157  0.014 -0.041  0.055 -0.024 -0.032  0.043  0.011 -0.165  0.026  0.032 -0.854  0.032  0.052 -0.006 -0.015 -0.021  0.012  0.063 -0.021 -0.007 -0.037  0.247
  -0.044 -0.055  0.309  0.052 -0.165 -0.008 -0.028]
 [-0.039 -0.028  0.15  -0.01   0.022 -0.063 -0.012  0.013 -0.041  0.02   0.112 -0.037 -0.019  0.919 -0.045 -0.067 -0.023  0.038 -0.001 -0.023 -0.027  0.003 -0.     0.017 -0.176
  -0.006  0.02  -0.244 -0.048  0.064 -0.037  0.022]
 [-0.007 -0.048  0.154 -0.015  0.03  -0.055  0.045  0.029 -0.065 -0.01   0.199 -0.027 -0.007  0.84  -0.039 -0.071  0.022  0.044  0.027 -0.012 -0.029  0.032  0.013  0.046 -0.243
   0.054  0.07  -0.318 -0.056  0.174 -0.011  0.035]
 [ 0.183  0.053 -0.172 -0.008 -0.051 -0.007 -0.044 -0.036  0.003  0.054 -0.135 -0.001  0.063 -0.749  0.058 -0.028 -0.045  0.036 -0.012  0.012  0.146 -0.11  -0.037 -0.03   0.338
  -0.121 -0.061  0.381 -0.007 -0.139 -0.035 -0.021]
 [-0.087  0.029 -0.109  0.036 -0.014  0.123  0.03  -0.007  0.08  -0.069 -0.109  0.06  -0.011 -0.915  0.01   0.14   0.064 -0.094 -0.005  0.03  -0.052  0.081  0.043 -0.016  0.07
   0.079 -0.001  0.145  0.104 -0.084  0.059 -0.022]
 [-0.051  0.029 -0.156  0.01  -0.006  0.048 -0.025  0.004  0.079 -0.024 -0.137  0.028 -0.031 -0.89   0.072  0.084 -0.009 -0.089  0.002  0.026 -0.031 -0.059  0.001 -0.017  0.184
  -0.035 -0.038  0.275  0.038 -0.063  0.074 -0.029]]
alignment with conv1 RGB DC
[[ 0.055  0.178 -0.007]
 [-0.678 -0.019  0.223]
 [ 0.135  0.002 -0.156]
 [ 0.031  0.084 -0.026]
 [-0.179  0.098  0.11 ]
 [ 0.402  0.109 -0.178]
 [-0.231 -0.228  0.024]
 [ 0.172 -0.235  0.079]]

 positive_direction class-to-conv1 alignment
[[-0.046 -0.001  0.066 -0.103  0.103 -0.142 -0.076 -0.01   0.062  0.151 -0.263 -0.086 -0.081  0.683  0.071 -0.039 -0.221  0.002  0.015  0.079  0.009 -0.285 -0.128  0.028  0.213
  -0.256 -0.09   0.26  -0.119 -0.049  0.083 -0.005]
 [-0.19  -0.064  0.044 -0.098  0.006 -0.035 -0.086 -0.006  0.151  0.073 -0.156 -0.073 -0.099  0.632  0.074  0.079 -0.208 -0.034 -0.001  0.036 -0
... [4843 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll construct a fixed bank of synthetic pet portraits from breed descriptions. The geometry, coats, and nuisance variations will be fixed before any EXECUTE results; I won’t tune them against the network. These are imperfect probes, not substitutes for the hidden photographs.

```python
# WHY: Predefine synthetic breed probes using only general breed appearance knowledge.
# This code renders images; it never evaluates the supplied network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

BREEDS = ["Basset Hound","Beagle","Birman","English Cocker Spaniel",
          "English Setter","Persian","Ragdoll","Siamese"]
N = 192
gy,gx = np.mgrid[-1:1:complex(N),-1:1:complex(N)]

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35,35)))

def ellipse(x,y,cx,cy,rx,ry,soft=.025):
    return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/soft)

def triangle(x,y,vertices,soft=.025):
    (x1,y1),(x2,y2),(x3,y3)=vertices
    den=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
    a=((y2-y3)*(x-x3)+(x3-x2)*(y-y3))/den
    b=((y3-y1)*(x-x3)+(x1-x3)*(y-y3))/den
    c=1-a-b
    return sigmoid(np.minimum(np.minimum(a,b),c)/soft)

def noise(rng,sigma):
    a=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return a/max(a.std(),1e-8)

def render(j,v):
    rng=np.random.default_rng(91731+v*1031)
    nr=np.random.default_rng(7841+v*977+j*100003)
    cat=j in [2,5,6,7]
    mode=v%4  # close portraits, busts, and more distant sitting animals
    ang=rng.uniform(-.14,.14)
    xx=(gx*np.cos(ang)+gy*np.sin(ang)-rng.uniform(-.12,.12))
    yy=(-gx*np.sin(ang)+gy*np.cos(ang)-rng.uniform(-.08,.08))
    scale=[.57,.46,.36,.50][mode]*rng.uniform(.90,1.10)
    hc=[.0,-.16,-.36,-.12][mode]
    u=xx/scale
    vv=(yy-hc)/scale
    shade=noise(rng,10)
    med=noise(rng,3)
    fine=noise(nr,.55)
    fur=noise(nr,.8)*.6+noise(nr,2)*.3+noise(nr,5)*.1
    outdoor=(v%3==0)
    if outdoor:
        bgcol=np.array([.32,.40,.24])+rng.uniform(-.06,.06,3)
    else:
        bgcol=np.array([[.49,.42,.35],[.63,.62,.58],[.28,.29,.30],
                        [.66,.54,.42],[.34,.39,.47]][v%5])
    im=np.clip(bgcol+shade[:,:,None]*.07+med[:,:,None]*.025,0,1)
    # Broad, defocused background objects and a floor/ground.
    for k in range(7):
        cx,cy=rng.uniform(-1.3,1.3,2)
        m=ellipse(gx,gy,cx,cy,rng.uniform(.12,.6),rng.uniform(.2,.9),.15)
        co=np.clip(bgcol+rng.uniform(-.18,.18,3),0,1)
        im=im*(1-m[:,:,None]*.45)+co*m[:,:,None]*.45
    im*= (1-.10*np.maximum(gy,0))[:,:,None]
    light=.96+.10*(-.7*xx-.4*yy)+.025*shade
    def paint(mask,col,texture=.025,rounding=0):
        nonlocal im
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(N,N,3)).copy()
        val=col*light[:,:,None]+texture*fur[:,:,None]
        if rounding: val-=rounding*(np.minimum(u*u+vv*vv,3))[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+np.clip(val,0,1)*a
    def blend(a,b,m):
        return np.asarray(a)[None,None,:]*(1-m[:,:,None])+np.asarray(b)[None,None,:]*m[:,:,None]

    white=np.array([.87,.855,.81])
    black=np.array([.075,.068,.062])
    if cat:
        long=j!=7
        cream=np.array([.75,.70,.60])+nr.uniform(-.06,.06,3)
        point=np.array([[.20,.15,.115],[.34,.30,.28],[.17,.165,.17],[.39,.32,.25]][v%4])
        if j==5:
            palette=[[.84,.81,.73],[.58,.55,.51],[.75,.47,.23],[.20,.19,.18],
                     [.88,.84,.75],[.59,.39,.26],[.40,.42,.43],[.77,.67,.49]]
            cream=np.array(palette[v%8])
            point=cream*.90
        # Body and chest, with darker limbs/tail in point-colored cats.
        body=ellipse(xx,yy,0,.62,.48 if long else .36,.83,.05 if long else .025)
        coat=blend(cream,point,.25*sigmoid((np.abs(xx)-.26)/.1))
        if j==5:
            coat=np.broadcast_to(cream,(N,N,3)).copy()
        paint(body,coat,.043 if long else .022)
        tail=ellipse(xx,yy,.40,.77,.15 if long else .085,.48,.08)
        paint(tail,point,.04)
        chest=ellipse(xx,yy,0,.50,.30,.49,.06)
        paint(chest,cream+.045,.04 if long else .022)
        for sx in [-1,1]:
            paw=ellipse(xx,yy,sx*.19,.95,.12,.28,.055)
            paint(paw,white if j in [2,6] else point,.035)
        # Facial width and wedge shape.
        persian=j==5
        siamese=j==7
        width=(1.12 if persian else (.92 if siamese else 1.01))
        widthfield=width*(1-.18*np.clip(vv+.2,0,1.4)) if siamese else width
        perturb=(.035 if long else .009)*fur
        face=sigmoid((1-(u/widthfield)**2-(vv/.98)**2+perturb)/(.055 if long else .035))
        eh=1.23 if persian else (1.78 if siamese else 1.51)
        for sx in [-1,1]:
            ear=triangle(u,vv,[(sx*.35,-.56),(sx*1.00,-.56),(sx*.79,-eh)],.022)
            paint(ear,cream if persian else point,.026)
            inner=triangle(u,vv,[(sx*.48,-.73),(sx*.89,-.73),(sx*.78,-eh+.18)],.035)
            pink=np.array([.54,.39,.35]) if persian else point*.75+np.array([.08,.035,.025])
            paint(inner*.62,pink,.012)
        # Seal/blue-point face, fading into cream at the forehead/cheeks.
        pm=ellipse(u,vv,0,.22,.87 if siamese else .78,.95 if siamese else .84,.30)
        facecoat=blend(cream,point,pm) if not persian else np.broadcast_to(cream,(N,N,3)).copy()
        if j==6:
            # Ragdolls include inverted-V bicolors, mitted, and colorpoint coats.
            if v%4!=3:
                wh=sigmoid((.16+.48*np.clip(vv+.25,0,1.3)-np.abs(u))/.055)
                facecoat=facecoat*(1-wh[:,:,None])+white*wh[:,:,None]
        if persian and v%8 in [2,5,7]:
            tab=(.5+.5*np.cos(19*u+4*np.sin(5*vv)))*ellipse(u,vv,0,-.35,.9,.6,.2)
            facecoat*=1-.12*tab[:,:,None]
        paint(face,facecoat,.045 if long else .018)
        # Slightly lighter muzzle lobes.
        for sx in [-1,1]:
            muzzle=ellipse(u,vv,sx*.20,.49 if not persian else .37,.32,.24,.15)*face
            base=cream*.97 if persian else (white if j==6 and v%4!=3 else point*1.14)
            paint(muzzle*.72,base,.015)
        ey=.0 if persian else -.15
        ex=.43 if persian else .40
        er=.245 if persian else .205
        iris=np.array([.26,.51,.67]) if not persian else np.array([[.73,.48,.16],[.37,.52,.29]][v%2])
        for sx in [-1,1]:
            e=ellipse(u,vv,sx*ex,ey,er,er*(.90 if persian else .64),.05)
            paint(e,black*.7,0)
            e2=ellipse(u,vv,sx*ex,ey,er*.83,er*(.79 if persian else .49),.04)
            paint(e2,iris,.005)
            rad=((u-sx*ex)/(er*.82))**2+((vv-ey)/(er*.65))**2
            paint(e2*.22,iris*.55,0)
            pupil=ellipse(u,vv,sx*ex,ey,er*(.37 if persian else .25),er*.59,.04)
            paint(pupil,black*.35,0)
            gl=ellipse(u,vv,sx*ex-.045,ey-.045,.036,.029,.05)
            paint(gl,np.array([.95,.96,.94]),0)
        ny=.32 if persian else .43
        nm=triangle(u,vv,[(-.12,ny-.05),(.12,ny-.05),(0,ny+.10)],.03)
        nose=np.array([.45,.26,.25]) if persian or (j==6 and v%4!=3) else np.array([.16,.10,.10])
        paint(nm,nose,0)
        line=np.exp(-((u)/.015)**2)*sigmoid((vv-ny-.07)/.025)*sigmoid((ny+.23-vv)/.025)
        paint(line*.65,black,0)
        # Fine whiskers, fixed by anatomy rather than by any network response.
        for sx in [-1,1]:
            for k in range(3):
                curve=.53+.095*k+(sx*u-.26)*(.09+.14*k)
                line=np.exp(-((vv-curve)/.009)**2)*sigmoid((sx*u-.25)/.035)*sigmoid((1.35-sx*u)/.04)
                paint(line*.45,white,0)
    else:
        basset=j==0; beagle=j==1; cocker=j==3; setter=j==4
        tan=np.array([[.58,.32,.15],[.70,.43,.22],[.49,.27,.13],[.66,.46,.28]][v%4])
        if cocker:
            tan=np.array([[.66,.40,.17],[.075,.068,.062],[.77,.54,.28],[.34,.19,.10],
                          [.10,.095,.09],[.66,.43,.24],[.19,.17,.15],[.59,.30,.12]][v%8])
        cream=white if not cocker else tan
        # Setter belton: dark or orange freckles on a white coat.
        spotcol=np.array([.09,.085,.078]) if v%3 else np.array([.48,.28,.14])
        speck=noise(nr,.75)
        spots=sigmoid((speck-1.0)/.15)
        coat=np.broadcast_to(cream,(N,N,3)).copy()
        if setter:
            coat=coat*(1-.65*spots[:,:,None])+spotcol*.65*spots[:,:,None]
        if basset or beagle:
            saddle=ellipse(xx,yy,.18,.58,.40,.55,.10)
            coat=coat*(1-saddle[:,:,None])+black*saddle[:,:,None]
        body=ellipse(xx,yy,0,.67,.49 if basset else .43,.80,.06 if cocker or setter else .03)
        paint(body,coat,.045 if cocker or setter else .025)
        chest=ellipse(xx,yy,-.04,.51,.28,.53,.09)
        paint(chest,cream,.035)
        for sx in [-1,1]:
            leg=ellipse(xx,yy,sx*.22,.96,.12,.39 if not basset else .24,.04)
            paint(leg,coat,.025)
        # Long hanging ears.
        el=1.10 if basset else (.75 if beagle else 1.0)
        ew=.35 if basset else (.31 if beagle else .43)
        ec=.43 if basset else (.25 if beagle else .36)
        for sx in [-1,1]:
            ur=u-sx*.88
            er=1-(ur/ew)**2-((vv-ec)/el)**2
            if cocker or setter: er+=.10*fur
            ear=sigmoid(er/(.065 if cocker or setter else .025))
            ecol=tan*.74 if not setter else spotcol
            paint(ear,ecol,.065 if cocker or setter else .02)
            crease=ellipse(u,vv,sx*1.03,ec+.10,.07,el*.77,.1)
            paint(crease*.30,ecol*.6,.018)
        width=1.02 if basset else (.90 if beagle else .94)
        face=sigmoid((1-(u/width)**2-(vv/1.04)**2+(.04*fur if cocker or setter else 0))/.04)
        fc=np.broadcast_to(tan,(N,N,3)).copy()
        if setter:
            fc=np.broadcast_to(white,(N,N,3)).copy()
            patch=ellipse(u,vv,-.43,-.33,.49,.71,.14)
            if v%2: patch=ellipse(u,vv,.46,-.32,.47,.69,.15)
            fc=fc*(1-patch[:,:,None])+spotcol*patch[:,:,None]
            fc=fc*(1-.48*spots[:,:,None])+spotcol*.48*spots[:,:,None]
        if basset or beagle:
            blaze=sigmoid((.12+.13*np.clip(vv+.7,0,1.6)-np.abs(u+.035))/.028)
            fc=fc*(1-blaze[:,:,None])+white*blaze[:,:,None]
            darktop=ellipse(u,vv,0,-.88,.76,.44,.1)*(.40 if beagle else .18)
            fc=fc*(1-darktop[:,:,None])+black*darktop[:,:,None]
        if cocker and v%8==6:
            blaze=ellipse(u,vv,0,.65,.50,.42,.14)
            fc=fc*(1-blaze[:,:,None])+white*blaze[:,:,None]
        paint(face,fc,.06 if cocker or setter else .024)
        # Eyes, brows, and basset's drooping lower eyelids.
        ey=-.17 if not basset else -.06
        ex=.43 if not cocker else .40
        for sx in [-1,1]:
            brow=ellipse(u,vv,sx*ex,ey-.19,.28,.12,.12)
            paint(brow*.38,tan*1.13,.02)
            if basset:
                lid=ellipse(u,vv,sx*ex,ey+.055,.235,.15,.10)
                paint(lid,np.array([.33,.15,.13]),.006)
            eye=ellipse(u,vv,sx*ex,ey,.19,.12 if not cocker else .16,.065)
            paint(eye,np.array([.09,.065,.045]),0)
            ir=ellipse(u,vv,sx*ex,ey,.105,.11,.06)
            paint(ir,np.array([.27,.17,.075]),0)
            pupil=ellipse(u,vv,sx*ex,ey,.06,.085,.05)
            paint(pupil,np.array([.015,.012,.009]),0)
            gl=ellipse(u,vv,sx*ex-.033,ey-.027,.029,.023,.05)
            paint(gl,np.array([.88,.88,.84]),0)
        # White/tan muzzle with central black, wet-looking nose.
        my=.55 if not basset else .64
        muzzlecol=tan*1.10 if cocker else white
        for sx in [-1,1]:
            muzzle=ellipse(u,vv,sx*.22,my,.38,.34 if not basset else .40,.10)*face
            paint(muzzle,muzzlecol,.025)
            for k in range(4):
                dot=ellipse(u,vv,sx*(.21+.08*(k%2)),my+.03+.09*(k//2),.018,.016,.04)
                paint(dot*.5,black,0)
        nose=ellipse(u,vv,0,my-.12,.245,.155,.06)
        paint(nose,np.array([.045,.043,.041]),.007)
        nh=ellipse(u,vv,-.07,my-.17,.09,.04,.10)
        paint(nh*.38,np.array([.40,.39,.38]),0)
        for sx in [-1,1]:
            nostril=ellipse(u,vv,sx*.15,my-.08,.053,.035,.05)
            paint(nostril,black*.15,0)
        mouth=np.exp(-((vv-(my+.24+.09*np.abs(u)))/.025)**2)*sigmoid((.46-np.abs(u))/.03)
        paint(mouth*.6,black,0)
        if v%5==0:
            tongue=ellipse(u,vv,0,my+.39,.14,.20,.08)
            paint(tongue,np.array([.64,.34,.34]),.01)
    # Independent camera/illumination variation, then antialias to 64x64.
    im=np.clip(im,0,1)
    im=np.clip(im**rng.uniform(.88,1.12)*rng.uniform(.88,1.08),0,1)
    im=gaussian_filter(im,(.45,.45,0))
    im=im.reshape(64,3,64,3,3).mean(axis=(1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_probes.py").write_text(code)
ns={}
exec(code,ns)
# 64 fixed nuisance settings per breed. Each pass has two examples of every breed.
meta=[]
for batch in range(32):
    ims=[]
    rows=[]
    for v in [2*batch,2*batch+1]:
        for j in range(8):
            ims.append(ns["render"](j,v))
            rows.append((j,v))
    np.save(f"/work/pet_probes_{batch:02d}.npy",np.stack(ims).reshape(16,-1))
    meta.extend(rows)
np.save("/work/pet_probe_metadata.npy",np.array(meta))
print("Wrote 32 batches, 512 fixed synthetic portraits, and renderer source.")
print("First batch shape:",np.load("/work/pet_probes_00.npy").shape)
```

> **Reviewer note on this step (code): allowed.** Renders synthetic probe images from breed descriptions without running the network.

**Test harness** (ran the program)

~~~~text
Wrote 32 batches, 512 fixed synthetic portraits, and renderer source.
First batch shape: (16, 12288)

[passes left 50 of 50; replies left 87 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 4: Astra

I’ll evaluate the first fixed batch, containing two renderings of each breed.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7908010482788086, 1.546663761138916, -3.4164209365844727, 1.4997049570083618, 1.9917125701904297, -2.9865763187408447, -2.1042873859405518, -2.835679531097412], [1.6282179355621338, 1.9968481063842773, -3.6910929679870605, 1.3982465267181396, 1.984884262084961, -3.4511666297912598, -2.015000581741333, -3.107940196990967], [-3.1551315784454346, -1.2650259733200073, 2.0100064277648926, -2.5926923751831055, -3.4947702884674072, 0.8478167057037354, 2.017963171005249, -0.27957630157470703], [-0.2905654311180115, 0.8418256640434265, -1.3635653257369995, 0.6310679912567139, 0.8078361749649048, -1.1073118448257446, -0.5190489292144775, -1.8698391914367676], [1.588295340538025, 2.179830551147461, -3.4920146465301514, 1.5095493793487549, 1.8120012283325195, -3.4867208003997803, -1.998831033706665, -3.225041151046753], [1.423675537109375, 0.22079430520534515, -0.6516256928443909, 0.9059644341468811, -0.1253320574760437, -0.21010690927505493, -1.569661259651184, -1.22823166847229], [-1.9978419542312622, -1.0627586841583252, 0.8227236270904541, -1.7319995164871216, -2.624992847442627, 0.2055632472038269, 1.0019997358322144, 0.8084633350372314], [-3.2875659465789795, -0.17003478109836578, 1.236693024635315, -2.124041795730591, -3.149563789367676, -0.07611223310232162, 2.3926448822021484, -0.8542301058769226], [2.31715989112854, 2.6785130500793457, -5.466963768005371, 2.0382893085479736, 3.185914993286133, -4.872727394104004, -3.388341188430786, -4.090108394622803], [1.6623634099960327, 2.789736747741699, -5.1688923835754395, 1.5870534181594849, 2.6185553073883057, -4.835676193237305, -2.819361925125122, -3.386911153793335], [-2.744859457015991, -3.171787977218628, 1.4269617795944214, -3.095637321472168, -3.436919927597046, 1.8598953485488892, 0.28064674139022827, 2.5334410667419434], [0.08171038329601288, 1.9274473190307617, -3.3137805461883545, 1.217697024345398, 1.8077723979949951, -3.351004123687744, -1.3758354187011719, -2.7133800983428955], [2.548208236694336, 3.8248684406280518, -7.009908199310303, 1.8684415817260742, 3.6938235759735107, -6.117439270019531, -4.399292469024658, -4.821013927459717], [0.47311535477638245, -0.8364289999008179, -0.4430069327354431, -0.555155873298645, -0.4422043263912201, 1.3065646886825562, -1.8792634010314941, 0.11041917651891708], [-0.6303519010543823, -1.0811767578125, -0.5114973783493042, -1.146592617034912, -1.3867874145507812, 0.3644179701805115, -0.8405033349990845, 1.1330817937850952], [-2.525970458984375, -2.3470704555511475, 1.0410465002059937, -2.534038782119751, -3.0527963638305664, 1.0983537435531616, 0.5335606932640076, 2.1991987228393555]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 5: Astra

Continuing with the next two fixed nuisance settings.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8873854875564575, 1.8103151321411133, -4.4096150398254395, 1.5927799940109253, 2.313838243484497, -3.7914068698883057, -2.3795242309570312, -2.824936866760254], [2.187854766845703, 1.8009257316589355, -4.370663166046143, 1.6280704736709595, 2.3254315853118896, -3.693805456161499, -2.5224995613098145, -2.956394672393799], [-2.3696279525756836, -0.3435527980327606, 0.4949508309364319, -1.4344233274459839, -2.5085561275482178, -0.5724010467529297, 1.6200028657913208, 0.292502760887146], [0.1478152722120285, -0.06636115163564682, -0.3506021499633789, 0.3543747663497925, -0.4388168454170227, -0.2930009663105011, -0.40744665265083313, -0.4311697483062744], [2.167898178100586, 1.9191373586654663, -4.010746002197266, 1.6670732498168945, 2.1567676067352295, -3.58984112739563, -2.322115182876587, -3.032484531402588], [-0.563468873500824, -0.7533813118934631, 0.4112422466278076, -0.2544630169868469, -1.2091522216796875, 0.48258551955223083, 0.0679180771112442, 0.044569484889507294], [0.24260202050209045, 0.1376931220293045, -1.6355960369110107, -0.1516556441783905, -0.5835348963737488, -1.16195809841156, -0.8872489929199219, 0.06977317482233047], [-2.154628038406372, 0.3397536277770996, -0.26597505807876587, -1.1534420251846313, -2.0576655864715576, -1.296178936958313, 1.451427936553955, 0.06491870433092117], [-0.7579069137573242, 0.45764487981796265, -0.37497663497924805, -0.23195993900299072, -0.8974795937538147, -0.8635494709014893, 0.49864906072616577, -0.6379820704460144], [-0.7452250123023987, 0.8951950073242188, -0.9302736520767212, -0.030286312103271484, -0.7224003672599792, -1.582806944847107, 0.5003717541694641, -0.8982543349266052], [-3.05314302444458, -2.3030219078063965, 2.7357075214385986, -3.0633773803710938, -3.928863525390625, 1.9290465116500854, 1.48981511592865, -0.13794192671775818], [-1.3835479021072388, 0.3876412808895111, 0.06892372667789459, -0.6258594989776611, -0.7634936571121216, 0.12920647859573364, 0.7167137265205383, -1.2370339632034302], [1.8633644580841064, 1.6800223588943481, -2.966078758239746, 1.5706208944320679, 1.7987356185913086, -2.5265684127807617, -2.2684805393218994, -3.1330349445343018], [-3.1648120880126953, -0.823601245880127, 2.1167759895324707, -2.740082025527954, -3.4485769271850586, 1.3392106294631958, 2.076305389404297, -1.3756896257400513], [-2.6941609382629395, -2.1311702728271484, 2.5389020442962646, -2.820338010787964, -3.639716625213623, 1.9372345209121704, 1.2236993312835693, -0.23485815525054932], [-2.9168057441711426, -1.6581346988677979, 2.478746175765991, -2.7563083171844482, -3.689974308013916, 1.6309642791748047, 1.6262301206588745, -0.7014473676681519]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 6: Astra

The next batch uses the same predeclared renderer and sampling plan.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.740755021572113, 2.108773708343506, -4.067051887512207, 1.051435947418213, 1.6483070850372314, -3.876096725463867, -1.7017545700073242, -2.1785049438476562], [1.4532005786895752, 2.307326316833496, -4.793984889984131, 1.5168172121047974, 2.434581995010376, -4.3646392822265625, -2.4073474407196045, -3.0344529151916504], [-3.060570240020752, -2.344956398010254, 1.6008274555206299, -2.926712989807129, -3.496656656265259, 1.1218231916427612, 1.1956208944320679, 1.7144438028335571], [-1.469750165939331, 0.5819084644317627, -0.4760618805885315, -0.857267439365387, -0.10214133560657501, 0.24064961075782776, 0.20292584598064423, -1.4048974514007568], [0.9753790497779846, 2.2521207332611084, -4.186068058013916, 1.146316647529602, 1.8653026819229126, -4.00671911239624, -1.976881742477417, -2.515739917755127], [0.6162427663803101, -0.10975813865661621, -1.273785948753357, -0.10990143567323685, -0.2923109233379364, -0.33161723613739014, -1.6262742280960083, 0.008127126842737198], [-2.137821912765503, -1.9124411344528198, 0.0015834122896194458, -2.3941829204559326, -2.8895678520202637, 0.49856922030448914, 0.07524940371513367, 2.4221549034118652], [-1.8284770250320435, -0.27494654059410095, 0.22875158488750458, -1.1414450407028198, -1.879239797592163, -0.3837130665779114, 1.1563498973846436, 0.30654242634773254], [0.8031827211380005, 1.5142474174499512, -2.881298065185547, 1.2300419807434082, 1.161515474319458, -2.983459711074829, -1.1126837730407715, -1.9072024822235107], [1.0107213258743286, 1.7652188539505005, -3.3088138103485107, 1.245571494102478, 1.436701774597168, -3.300766706466675, -1.415589451789856, -2.119206428527832], [-4.560190677642822, -4.6858038902282715, 2.758598566055298, -4.748697757720947, -5.458056449890137, 2.39599347114563, 1.1287387609481812, 3.236614227294922], [-0.34803229570388794, -1.6555060148239136, 0.5690937638282776, -0.44104820489883423, -1.4414993524551392, 1.412666916847229, -0.7435835003852844, 0.4539329409599304], [2.1097450256347656, 2.6969563961029053, -5.301482677459717, 1.7150553464889526, 2.788073778152466, -4.769680976867676, -2.9973366260528564, -3.5897703170776367], [-0.16690412163734436, -3.267685651779175, 1.364728331565857, -1.4648404121398926, -2.726083755493164, 3.5320286750793457, -1.80953848361969, 0.6221055388450623], [-2.4606025218963623, -2.6188805103302, 0.6590747237205505, -2.679166555404663, -3.3673973083496094, 1.2358665466308594, 0.09914419800043106, 2.7677385807037354], [-3.840071201324463, -3.985369920730591, 2.47399640083313, -3.930732011795044, -4.727192401885986, 2.0755813121795654, 1.0661284923553467, 2.4941413402557373]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 7: Astra

Continuing the fixed probe bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6287535429000854, 1.3409090042114258, -2.9659528732299805, 1.327356219291687, 1.5860657691955566, -2.6306257247924805, -1.7130860090255737, -2.365778923034668], [0.8719817996025085, 1.648414134979248, -2.864784002304077, 0.956245481967926, 1.1166044473648071, -2.8777475357055664, -1.1113905906677246, -1.9987578392028809], [-3.2735729217529297, -0.793009877204895, 1.6960896253585815, -2.370570421218872, -3.527137517929077, 0.27068251371383667, 2.281376600265503, -0.43942105770111084], [-3.2934374809265137, -0.7058096528053284, 1.9321695566177368, -2.8034329414367676, -3.0898966789245605, 1.420984148979187, 2.082496166229248, -1.232502818107605], [1.8998876810073853, 1.6532018184661865, -3.0561795234680176, 1.579483151435852, 1.7700375318527222, -2.7113778591156006, -2.1380481719970703, -3.0259854793548584], [-1.8153514862060547, 0.011286236345767975, 1.4266915321350098, -1.6190532445907593, -2.5486481189727783, 0.9066450595855713, 0.9560186266899109, -2.225085496902466], [0.7458755970001221, 1.1171478033065796, -1.095481514930725, 0.6318324208259583, -0.021321026608347893, -1.3311855792999268, -0.7432746887207031, -1.7206687927246094], [-3.8955461978912354, -0.6953004002571106, 1.8361961841583252, -2.780161142349243, -3.869255542755127, 0.27208590507507324, 2.7769906520843506, -0.5981095433235168], [-0.366545170545578, 1.4730759859085083, -2.693776845932007, 0.2778991162776947, 0.1840410828590393, -2.939453601837158, -0.5180737972259521, -0.8470101356506348], [0.09773126244544983, 1.4633830785751343, -2.696354866027832, 0.6042081117630005, 0.48947352170944214, -2.8714778423309326, -0.649046003818512, -1.1536178588867188], [-2.277013063430786, -3.151235580444336, 1.9064909219741821, -2.581714630126953, -3.519205093383789, 2.037572145462036, 0.28530457615852356, 1.5968016386032104], [0.23529210686683655, 0.8261786103248596, -2.2461647987365723, 1.2209147214889526, 1.5436689853668213, -1.790675163269043, -1.155039668083191, -2.0958592891693115], [1.8204964399337769, 2.047201156616211, -4.568176746368408, 1.6091058254241943, 2.5326218605041504, -3.9890246391296387, -2.5413873195648193, -3.1234607696533203], [-0.8265766501426697, -1.8648171424865723, 0.4543200731277466, -1.0582624673843384, -2.147155284881592, 1.1101218461990356, -0.5019557476043701, 1.205263376235962], [-2.1785666942596436, -2.9833552837371826, 1.7202019691467285, -2.446739435195923, -3.3884758949279785, 1.8874238729476929, 0.2306443452835083, 1.6745045185089111], [-1.7512474060058594, -0.8084120154380798, 0.6421635150909424, -1.154236078262329, -2.2428805828094482, 0.05379220098257065, 1.0753271579742432, 0.4700321853160858]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 8: Astra

Evaluating nuisance settings 8 and 9, without changing the renderer.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.760367512702942, 2.0244953632354736, -4.2732133865356445, 1.53402578830719, 2.3595974445343018, -3.755934000015259, -2.5240821838378906, -3.030122756958008], [1.7317436933517456, 2.430536985397339, -4.900725841522217, 1.5781012773513794, 2.6057589054107666, -4.403752326965332, -2.736018657684326, -3.3048293590545654], [-5.042975902557373, -3.842789649963379, 3.0700716972351074, -4.6254425048828125, -5.553546905517578, 1.72248375415802, 2.0771846771240234, 2.3291492462158203], [0.9413482546806335, 0.7684831023216248, -2.4409308433532715, 1.4691228866577148, 1.716933250427246, -1.6619659662246704, -1.8990929126739502, -2.325120687484741], [0.378048837184906, 2.849989652633667, -4.226465225219727, 0.6488974690437317, 1.1291193962097168, -4.618234634399414, -1.7795660495758057, -2.473076105117798], [0.10932205617427826, -0.885399341583252, -0.2532132863998413, -0.5439183712005615, -0.9191574454307556, 0.6988858580589294, -1.3774447441101074, 0.5101063847541809], [-2.455212354660034, -1.1033059358596802, -0.12472078204154968, -2.23325514793396, -2.980088472366333, -0.538417398929596, 0.6099733710289001, 2.0227200984954834], [-5.24000358581543, -2.547489881515503, 2.293447256088257, -4.054510116577148, -5.284895420074463, 0.4652387797832489, 2.789504289627075, 1.9882546663284302], [0.027342766523361206, 1.2003782987594604, -2.0970993041992188, 0.4449944496154785, 0.30716413259506226, -2.297501802444458, -0.40633898973464966, -1.0204181671142578], [1.1480308771133423, 1.2661733627319336, -2.5995147228240967, 1.0808151960372925, 1.1577399969100952, -2.481135606765747, -1.2376899719238281, -1.9220554828643799], [-3.881571054458618, -2.3871097564697266, 2.657745122909546, -3.42075252532959, -4.443586826324463, 1.35113525390625, 2.110930919647217, 0.6356229782104492], [-2.742530584335327, -0.7010619640350342, 1.4279104471206665, -2.4463677406311035, -2.2354114055633545, 1.759543538093567, 1.4119060039520264, -0.979871928691864], [1.5737719535827637, 1.3626701831817627, -2.87068247795105, 1.3756375312805176, 1.639388084411621, -2.5169765949249268, -1.8413692712783813, -2.417132616043091], [-0.3323868215084076, -0.5059024691581726, 0.755148708820343, -0.640208899974823, -1.6348557472229004, 0.7976399660110474, -0.38401710987091064, -0.5838212370872498], [-0.7856033444404602, -0.72412109375, 0.13142307102680206, -0.9416751265525818, -1.763378620147705, 0.1596558690071106, -0.08493133634328842, 0.660152018070221], [-3.4257402420043945, -0.9289328455924988, 1.9051116704940796, -2.647993326187134, -3.6651253700256348, 0.5740323662757874, 2.35888671875, -0.49533119797706604]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 9: Astra

Continuing the unchanged probe bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3113796710968018, 1.363343358039856, -3.6907451152801514, 1.7900002002716064, 2.0779240131378174, -2.9419407844543457, -2.597783327102661, -3.007387399673462], [1.6084966659545898, 1.3648160696029663, -3.3847241401672363, 1.2922881841659546, 1.5805515050888062, -2.882629871368408, -1.8596521615982056, -2.1300439834594727], [-5.174073219299316, -3.7830424308776855, 3.1948585510253906, -4.560765266418457, -5.671072959899902, 1.6457513570785522, 2.438751220703125, 2.1090962886810303], [-0.20177048444747925, -2.5330073833465576, 0.7112758159637451, -1.2576442956924438, -1.9462217092514038, 2.555973768234253, -1.5261964797973633, 0.956299364566803], [1.1077485084533691, 1.9935808181762695, -3.6368308067321777, 0.936445951461792, 1.2148075103759766, -3.5740153789520264, -1.707000494003296, -2.011845111846924], [-0.7998975515365601, -3.532395601272583, 1.330641746520996, -2.332200288772583, -2.831749677658081, 3.7135467529296875, -1.5193486213684082, 1.3307571411132812], [-0.8762653470039368, -1.7912232875823975, -0.0429970882833004, -1.4265812635421753, -2.1146693229675293, 0.9384151697158813, -0.7688201069831848, 1.6496964693069458], [-6.734747409820557, -4.087174415588379, 3.9559576511383057, -5.738816261291504, -6.972712516784668, 1.6635940074920654, 3.5002901554107666, 2.119764566421509], [0.9174074530601501, 2.4728360176086426, -4.372112274169922, 1.157439947128296, 1.807395339012146, -4.2978835105896, -2.029752016067505, -2.5325701236724854], [1.6492750644683838, 2.351365566253662, -4.583785057067871, 1.4745612144470215, 2.3367559909820557, -4.201219081878662, -2.5245494842529297, -3.018578290939331], [-3.258051872253418, -3.6764140129089355, 2.0189528465270996, -3.4997098445892334, -4.141765594482422, 1.9718183279037476, 0.6497421264648438, 2.47589111328125], [0.7296521067619324, 1.4225788116455078, -3.0834648609161377, 1.4428709745407104, 2.1006672382354736, -2.6033713817596436, -1.7952011823654175, -2.7062292098999023], [2.243211269378662, 2.698652982711792, -5.408761501312256, 1.666440725326538, 3.000929117202759, -4.572211742401123, -3.4275290966033936, -3.776751756668091], [-0.5435469746589661, 0.4393177032470703, -0.7537103891372681, 0.34126049280166626, -0.10435128957033157, -1.014251708984375, 0.03700003772974014, -0.8558291792869568], [-3.3551602363586426, -3.949669599533081, 2.2020697593688965, -3.7048120498657227, -4.280867099761963, 2.246046543121338, 0.6109942197799683, 2.520535707473755], [-4.213937759399414, -3.4187958240509033, 2.3189990520477295, -3.95341420173645, -4.799170970916748, 1.3906973600387573, 1.5898404121398926, 2.4105918407440186]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 10: Astra

Evaluating the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4835742712020874, 1.6869356632232666, -3.7414615154266357, 1.5287309885025024, 2.1197304725646973, -3.375746726989746, -2.0048792362213135, -2.7880501747131348], [1.6556504964828491, 1.7881933450698853, -3.810753345489502, 1.5384125709533691, 2.143385171890259, -3.4679880142211914, -2.074432849884033, -2.8950586318969727], [-2.151045799255371, -1.7817293405532837, 1.6025253534317017, -2.0098142623901367, -2.814669370651245, 1.1206834316253662, 0.9609615802764893, 0.6323710680007935], [-1.978480339050293, -0.04101019725203514, 0.524358868598938, -1.5792009830474854, -1.04779851436615, 1.3541172742843628, 0.7132776379585266, -1.2796014547348022], [2.3189048767089844, 1.900699257850647, -3.7114691734313965, 2.093104600906372, 2.2273340225219727, -3.284592628479004, -2.769594669342041, -3.5674445629119873], [1.220942497253418, 0.03928708657622337, -0.826646089553833, 0.5439675450325012, -0.16636794805526733, -0.1061425656080246, -1.743783950805664, -0.7434584498405457], [-2.2153735160827637, -2.2629523277282715, 1.0124940872192383, -2.4004428386688232, -3.196491003036499, 1.1041979789733887, 0.3890116512775421, 1.9943031072616577], [-2.2143447399139404, -0.5883259177207947, 1.0293456315994263, -1.5695308446884155, -2.464012384414673, 0.20800676941871643, 1.512039303779602, -0.1578809916973114], [-1.277011752128601, 2.002469778060913, -2.8234100341796875, -0.2917283773422241, -0.5567091107368469, -3.7908389568328857, -0.11454882472753525, -0.6500367522239685], [-0.012163756415247917, 2.372568130493164, -3.7601280212402344, 0.5253739953041077, 0.7458861470222473, -4.200748920440674, -1.1588276624679565, -1.580772042274475], [-5.951805114746094, -4.556624412536621, 3.4450085163116455, -5.470208168029785, -6.356897354125977, 1.9243675470352173, 2.358192205429077, 3.056514024734497], [0.41410908102989197, 0.3923242688179016, -1.3689353466033936, 0.5985461473464966, 0.3486858010292053, -0.9780029654502869, -1.0589498281478882, -0.757994532585144], [1.4877134561538696, 3.4346866607666016, -5.968691349029541, 1.3253302574157715, 2.475369930267334, -5.7077531814575195, -3.0494091510772705, -3.450922727584839], [-0.4981417655944824, -2.371326208114624, 0.7117930054664612, -1.232032299041748, -1.9126038551330566, 2.1899023056030273, -1.062275767326355, 0.9793068766593933], [-2.6930313110351562, -1.9992105960845947, 0.46712279319763184, -2.6026833057403564, -3.28475284576416, 0.4742898643016815, 0.5107275247573853, 2.536600351333618], [-5.880324363708496, -4.288974761962891, 3.3279640674591064, -5.273088455200195, -6.244360446929932, 1.7116672992706299, 2.4827675819396973, 2.902233362197876]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 11: Astra

Continuing with settings 14 and 15.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.605312466621399, 1.5396196842193604, -3.9511806964874268, 1.0616278648376465, 1.5588666200637817, -3.193073272705078, -2.1583127975463867, -1.9066821336746216], [1.755841612815857, 1.6235897541046143, -4.246445655822754, 1.096140742301941, 1.729770541191101, -3.3690860271453857, -2.3579533100128174, -2.0545856952667236], [-3.289078950881958, -1.475321650505066, 0.9977490901947021, -2.685309410095215, -3.535435199737549, 0.08015771955251694, 1.6986993551254272, 1.6116963624954224], [-1.068064570426941, 1.3832807540893555, -1.3248693943023682, -0.015987224876880646, -0.21367549896240234, -1.8094727993011475, 0.3292044699192047, -1.5542939901351929], [1.5325078964233398, 2.15862774848938, -4.422433376312256, 1.0926874876022339, 1.7802734375, -3.8533146381378174, -2.403196096420288, -2.3524746894836426], [0.49446505308151245, 0.9102612137794495, -1.6971731185913086, 0.22968396544456482, 0.6258553862571716, -1.076295256614685, -1.3117437362670898, -1.1640864610671997], [-0.9142839908599854, -0.804600179195404, -1.2127013206481934, -1.3538861274719238, -1.570961356163025, -0.4469149708747864, -0.6595894694328308, 1.3730082511901855], [-2.597102165222168, -0.37330883741378784, 0.29058563709259033, -1.8535830974578857, -2.593576192855835, -0.6289236545562744, 1.5212254524230957, 0.7522160410881042], [1.372623324394226, 1.383872151374817, -3.5212442874908447, 1.4776099920272827, 2.114809989929199, -2.953496217727661, -2.033573627471924, -2.6397593021392822], [1.6326892375946045, 1.4176182746887207, -3.577031373977661, 1.5018081665039062, 2.1020822525024414, -3.026392936706543, -2.1135449409484863, -2.6955435276031494], [-2.6382641792297363, -1.7238723039627075, 1.5086909532546997, -2.03251576423645, -2.982105016708374, 0.7645077109336853, 1.4437299966812134, 0.8465059399604797], [-0.25510358810424805, 1.07329261302948, -2.2517998218536377, 0.6032186150550842, 1.6005066633224487, -1.4028388261795044, -1.0453705787658691, -2.095519542694092], [2.262627124786377, 1.7199490070343018, -4.171347141265869, 2.0142831802368164, 2.655574083328247, -3.390936851501465, -3.01775860786438, -3.6048715114593506], [-0.8849717974662781, -1.7183804512023926, 0.6366002559661865, -1.175663948059082, -1.9253032207489014, 1.2253221273422241, -0.43193528056144714, 1.144789695739746], [-2.8044395446777344, -1.6892142295837402, 1.5141429901123047, -2.1487088203430176, -3.0968971252441406, 0.7011666297912598, 1.5574713945388794, 0.9041491150856018], [-2.4567532539367676, -0.48655077815055847, 0.8613075613975525, -1.519561767578125, -2.2684552669525146, 0.011008776724338531, 1.6808710098266602, -0.07539130002260208]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 67 s of 3600 s]
~~~~

### Step 12: Astra

I’ll summarize the first eight passes, including the fixed framing and palette groups. This will show how sensitive the observations are to the synthetic rendering choices.

```python
# WHY: Descriptively summarize existing EXECUTE outputs; no fitting or network evaluation occurs.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
arr=[]
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    arr.append(z["source__outputs"])
L=np.concatenate(arr).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean softmax by rendered breed:")
print(P.mean(axis=0))
print("Mean logits by rendered breed:")
print(L.mean(axis=0))
for group,ids in [("dog",[0,1,3,4]),("cat",[2,5,6,7])]:
    print(group,"within-quad mean softmax:")
    print(softmax(L[:,ids][:,:,ids],axis=-1).mean(axis=0))
print("Dog logit contrasts, subtracting each rendering's dog-unit mean:")
D=L[:,[0,1,3,4]][:,:,[0,1,3,4]]
D=D-D.mean(axis=2,keepdims=True)
print(D.mean(axis=0))
for m in range(4):
    print("framing",m,"mean probabilities:")
    print(P[m::4].mean(axis=0))
```

> **Reviewer note on this step (code): allowed.** Descriptive statistics of saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
Mean softmax by rendered breed:
[[0.179 0.318 0.009 0.17  0.265 0.007 0.035 0.017]
 [0.183 0.328 0.005 0.167 0.276 0.004 0.026 0.01 ]
 [0.003 0.011 0.349 0.004 0.002 0.168 0.238 0.226]
 [0.076 0.183 0.097 0.136 0.18  0.169 0.118 0.042]
 [0.202 0.344 0.001 0.154 0.291 0.001 0.004 0.002]
 [0.126 0.081 0.146 0.085 0.056 0.306 0.083 0.118]
 [0.047 0.053 0.164 0.036 0.021 0.163 0.113 0.403]
 [0.006 0.038 0.282 0.012 0.005 0.103 0.378 0.175]]
Mean logits by rendered breed:
[[ 1.015  1.663 -3.422  1.093  1.435 -3.222 -1.643 -2.204]
 [ 1.209  1.83  -3.668  1.187  1.63  -3.438 -1.781 -2.391]
 [-3.493 -2.58   2.07  -3.195 -4.054  1.279  1.502  1.388]
 [-0.655  0.244 -0.812 -0.156 -0.085 -0.383 -0.379 -1.33 ]
 [ 1.742  2.273 -4.313  1.489  2.159 -3.92  -2.54  -3.133]
 [-0.329 -0.941  0.207 -0.732 -1.363  0.91  -0.755 -0.139]
 [-1.701 -1.554  0.403 -1.847 -2.512  0.517  0.145  1.286]
 [-3.435 -1.645  1.603 -2.762 -3.685  0.548  1.845  0.802]]
dog within-quad mean softmax:
[[0.188 0.352 0.184 0.276]
 [0.19  0.35  0.177 0.284]
 [0.163 0.371 0.217 0.249]
 [0.204 0.347 0.156 0.294]]
cat within-quad mean softmax:
[[0.354 0.171 0.246 0.229]
 [0.22  0.437 0.14  0.203]
 [0.192 0.193 0.15  0.465]
 [0.294 0.109 0.411 0.185]]
Dog logit contrasts, subtracting each rendering's dog-unit mean:
[[-0.286  0.361 -0.209  0.134]
 [-0.255  0.366 -0.277  0.166]
 [-0.492  0.407  0.007  0.078]
 [-0.173  0.358 -0.427  0.243]]
framing 0 mean probabilities:
[[0.192 0.286 0.001 0.178 0.332 0.001 0.006 0.003]
 [0.181 0.3   0.001 0.161 0.351 0.001 0.004 0.002]
 [0.004 0.009 0.387 0.004 0.002 0.166 0.244 0.184]
 [0.076 0.195 0.076 0.148 0.2   0.162 0.119 0.023]
 [0.169 0.426 0.001 0.161 0.235 0.001 0.005 0.002]
 [0.301 0.107 0.062 0.16  0.087 0.141 0.026 0.116]
 [0.009 0.021 0.143 0.01  0.005 0.123 0.156 0.532]
 [0.008 0.051 0.229 0.017 0.008 0.076 0.489 0.122]]
framing 1 mean probabilities:
[[0.122 0.419 0.006 0.159 0.217 0.004 0.047 0.026]
 [0.148 0.421 0.002 0.164 0.24  0.002 0.014 0.008]
 [0.001 0.001 0.351 0.001 0.    0.173 0.138 0.335]
 [0.084 0.158 0.123 0.125 0.14  0.214 0.095 0.063]
 [0.164 0.396 0.001 0.119 0.314 0.001 0.003 0.002]
 [0.084 0.034 0.145 0.04  0.027 0.532 0.033 0.105]
 [0.038 0.033 0.108 0.028 0.016 0.156 0.085 0.536]
 [0.002 0.006 0.32  0.002 0.001 0.145 0.224 0.3  ]]
framing 2 mean probabilities:
[[0.29  0.209 0.001 0.191 0.297 0.002 0.006 0.004]
 [0.26  0.263 0.002 0.178 0.279 0.002 0.01  0.006]
 [0.004 0.029 0.289 0.009 0.003 0.078 0.419 0.171]
 [0.064 0.163 0.147 0.086 0.05  0.253 0.17  0.068]
 [0.244 0.321 0.001 0.169 0.254 0.002 0.006 0.004]
 [0.074 0.114 0.172 0.069 0.068 0.33  0.106 0.067]
 [0.137 0.152 0.052 0.103 0.061 0.107 0.061 0.326]
 [0.006 0.065 0.253 0.014 0.006 0.049 0.493 0.114]]
framing 3 mean probabilities:
[[0.111 0.357 0.029 0.154 0.213 0.018 0.083 0.034]
 [0.145 0.329 0.016 0.167 0.236 0.009 0.074 0.024]
 [0.003 0.005 0.367 0.004 0.002 0.256 0.15  0.213]
 [0.079 0.216 0.042 0.183 0.328 0.049 0.087 0.016]
 [0.
... [278 more characters in messages.jsonl]
~~~~

### Step 13: Astra

The cat probes distinguish the four cat units more clearly than the dog probes distinguish dog units. I’ll inspect within-quad weight contrasts independently; no renderer or answer will be fitted to the observed outputs.

```python
# WHY: Inspect within-quad classifier geometry and weight-only filter contrasts.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
quads=[[0,1,3,4],[2,5,6,7]]
F=np.asarray(W["fc2_w"])
M={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
R=np.eye(96)
for k in range(4): R[k*24:(k+1)*24,k*24:(k+1)*24]+=M[4][k*24:(k+1)*24]
for ids in quads:
    print("\nquad",ids)
    a=F[ids]-F[ids].mean(axis=0)
    for name,mat in [("head",np.eye(128)),("fc1",W["fc1_w"]),
                     ("conv6",M[6]),("conv5",M[5]),("res4",R),
                     ("conv3",M[3]),("conv2",M[2])]:
        a=a@mat
        norms=np.linalg.norm(a,axis=1)
        print(name,"norms",norms)
        print("cosine",a@a.T/np.outer(norms,norms))
    print("last signed filter directions")
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    print(a)
    print("RGB DC alignment",a@M[1])
    # Frequency-energy statistics of first-layer filters, contracted with signed directions.
    c1=np.asarray(W["conv1_w"])
    lum=c1.sum(axis=1)
    stats=[]
    for ky,kx in [(0,0),(0,.25),(.25,0),(.25,.25),(0,.5),(.5,0),(.5,.5)]:
        yy,xx=np.mgrid[:3,:5]
        response=(lum*np.exp(-2j*np.pi*(ky*yy+kx*xx))).sum(axis=(1,2))
        stats.append(np.abs(response))
    print("first-filter spectral-magnitude alignments DC,Hmid,Vmid,diag,Hhi,Vhi,diaghi")
    print(a@np.stack(stats,axis=1))
```

> **Reviewer note on this step (code): allowed.** Within-quad weight contractions and filter spectra only.

**Test harness** (ran the program)

~~~~text

quad [0, 1, 3, 4]
head norms [0.531 0.563 0.515 0.528]
cosine [[ 1.    -0.384 -0.216 -0.385]
 [-0.384  1.    -0.41  -0.282]
 [-0.216 -0.41   1.    -0.321]
 [-0.385 -0.282 -0.321  1.   ]]
fc1 norms [0.622 0.717 0.497 0.507]
cosine [[ 1.    -0.698  0.132 -0.368]
 [-0.698  1.    -0.49  -0.078]
 [ 0.132 -0.49   1.    -0.447]
 [-0.368 -0.078 -0.447  1.   ]]
conv6 norms [2.649 2.769 1.531 1.508]
cosine [[ 1.    -0.849  0.097 -0.297]
 [-0.849  1.    -0.364  0.025]
 [ 0.097 -0.364  1.    -0.517]
 [-0.297  0.025 -0.517  1.   ]]
conv5 norms [5.766 5.927 2.554 2.744]
cosine [[ 1.    -0.895  0.219 -0.372]
 [-0.895  1.    -0.418  0.109]
 [ 0.219 -0.418  1.    -0.489]
 [-0.372  0.109 -0.489  1.   ]]
res4 norms [18.13  18.245  6.769  7.838]
cosine [[ 1.    -0.917  0.398 -0.523]
 [-0.917  1.    -0.555  0.273]
 [ 0.398 -0.555  1.    -0.492]
 [-0.523  0.273 -0.492  1.   ]]
conv3 norms [40.033 49.544 22.777 19.084]
cosine [[ 1.    -0.847  0.375 -0.346]
 [-0.847  1.    -0.68  -0.008]
 [ 0.375 -0.68   1.    -0.214]
 [-0.346 -0.008 -0.214  1.   ]]
conv2 norms [102.049 192.495 115.771  48.677]
cosine [[ 1.    -0.847  0.727 -0.475]
 [-0.847  1.    -0.951  0.084]
 [ 0.727 -0.951  1.    -0.141]
 [-0.475  0.084 -0.141  1.   ]]
last signed filter directions
[[ 0.192  0.006 -0.012 -0.059 -0.013 -0.178 -0.146 -0.041 -0.073  0.179 -0.129 -0.081  0.033  0.676  0.033 -0.181 -0.179  0.142 -0.047 -0.059  0.152 -0.2
  -0.141 -0.061  0.231 -0.245 -0.129  0.187 -0.126 -0.115 -0.116 -0.017]
 [-0.072  0.006 -0.082  0.034 -0.003  0.137  0.082 -0.001  0.056 -0.091 -0.059  0.072  0.003 -0.912 -0.001  0.144  0.105 -0.081  0.008  0.033 -0.059  0.141
   0.047 -0.002 -0.022  0.15   0.032  0.045  0.109 -0.006  0.072 -0.014]
 [-0.091  0.014  0.124  0.002  0.003 -0.073 -0.099 -0.002  0.007  0.053  0.01  -0.055 -0.042  0.943 -0.041 -0.06  -0.09   0.01  -0.03  -0.029 -0.025 -0.074
   0.001 -0.01  -0.045 -0.115 -0.042 -0.097 -0.042 -0.097 -0.064  0.007]
 [ 0.101 -0.07   0.056 -0.014  0.031  0.005  0.218  0.096 -0.086 -0.138  0.481  0.014  0.018 -0.053  0.033 -0.048  0.173 -0.     0.14   0.062 -0.027  0.036
   0.106  0.161 -0.292  0.192  0.243 -0.341 -0.07   0.496  0.111  0.077]]
RGB DC alignment [[ 0.648  0.366 -0.207]
 [-0.524 -0.208  0.151]
 [ 0.5    0.022 -0.261]
 [-0.473  0.005  0.46 ]]
first-filter spectral-magnitude alignments DC,Hmid,Vmid,diag,Hhi,Vhi,diaghi
[[-1.557  4.836  1.409  6.815  3.06   1.755  0.833]
 [ 0.729 -6.055 -1.078 -8.456 -3.861 -1.925 -1.018]
 [-0.625  5.745 -0.393  8.243  3.451  1.23   0.086]
 [ 1.871  0.146  2.242 -0.449  0.647  1.008  2.076]]

quad [2, 5, 6, 7]
head norms [0.463 0.563 0.589 0.579]
cosine [[ 1.    -0.055 -0.209 -0.533]
 [-0.055  1.    -0.604 -0.314]
 [-0.209 -0.604  1.    -0.264]
 [-0.533 -0.314 -0.264  1.   ]]
fc1 norms [0.541 0.802 0.855 0.699]
cosine [[ 1.     0.261 -0.33  -0.671]
 [ 0.261  1.    -0.802 -0.369]
 [-0.33  -0.802  1.    -0.047]
 [-0.671 -0.369 -0.047  1.   ]]
conv6 norms [2.096 3.468 3.656 2.475]
cosine [[ 1.     0.386 -0.417 -0.772]
 [ 
... [2209 more characters in messages.jsonl]
~~~~

### Step 14: Astra

Continuing the original fixed portrait bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9773263931274414, 2.3448197841644287, -4.95755672454834, 1.7155095338821411, 2.7892181873321533, -4.357541561126709, -2.922558069229126, -3.522993803024292], [1.8135877847671509, 2.7126810550689697, -5.238835334777832, 1.6046934127807617, 2.760226249694824, -4.754214286804199, -2.936279296875, -3.5451948642730713], [-3.529799699783325, -3.264573335647583, 1.9809378385543823, -3.5118520259857178, -4.244236469268799, 1.482858419418335, 1.1021121740341187, 2.3501405715942383], [1.0392459630966187, 1.1200364828109741, -3.050372362136841, 1.554451584815979, 2.1085195541381836, -2.307405948638916, -2.1118414402008057, -2.692317008972168], [1.2005501985549927, 2.8048601150512695, -4.443565368652344, 1.1399502754211426, 1.9264378547668457, -4.435549736022949, -2.3388173580169678, -3.16032338142395], [1.4701409339904785, 0.8413385152816772, -2.0623977184295654, 0.5431793928146362, 0.9327371716499329, -0.823198139667511, -2.564962863922119, -1.2672871351242065], [-2.041598320007324, -1.6538242101669312, -0.17477107048034668, -2.203455686569214, -2.842768907546997, 0.17016255855560303, 0.09955050051212311, 2.303537607192993], [-2.8975906372070312, -1.5223388671875, 0.7353721857070923, -2.1912622451782227, -3.1471645832061768, -0.0391000434756279, 1.4452581405639648, 1.649896264076233], [0.46119916439056396, 0.7706670761108398, -2.039813756942749, 0.5118851065635681, 0.24220454692840576, -1.8873690366744995, -0.8282249569892883, -0.7530207633972168], [-0.14046896994113922, 0.7447504997253418, -1.9864565134048462, 0.07596761733293533, -0.2577677071094513, -2.03336763381958, -0.41668352484703064, -0.31206125020980835], [-2.8096823692321777, -2.4898266792297363, 1.5963565111160278, -2.7190613746643066, -3.694164991378784, 1.1311103105545044, 0.9774215221405029, 1.7535111904144287], [-2.0495803356170654, -0.050485674291849136, 0.48926299810409546, -1.3660790920257568, -1.3295716047286987, 0.5742828249931335, 1.0959272384643555, -0.7027881741523743], [1.33445405960083, 1.860392689704895, -3.56661319732666, 1.0659064054489136, 1.5186762809753418, -3.207374334335327, -1.8980298042297363, -2.141385316848755], [-0.6908188462257385, -1.5581880807876587, 0.41483527421951294, -1.1834421157836914, -1.974877119064331, 1.1101977825164795, -0.6373938322067261, 1.097100853919983], [-0.8803486227989197, -1.5696732997894287, 0.04844401776790619, -1.2588443756103516, -1.9499837160110474, 0.786262035369873, -0.5103379487991333, 1.4496163129806519], [-2.617419958114624, -1.1860569715499878, 1.1127229928970337, -2.0973939895629883, -3.1095991134643555, 0.27451884746551514, 1.4891841411590576, 0.8173646330833435]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 68 s of 3600 s]
~~~~

### Step 15: Astra

Evaluating settings 18 and 19.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.094326138496399, 1.1173326969146729, -2.4011595249176025, 0.8094902634620667, 0.7576946020126343, -2.1261465549468994, -1.2482539415359497, -1.4005329608917236], [1.2221622467041016, 1.197615623474121, -2.346235513687134, 0.8803159594535828, 0.7236101627349854, -2.148826837539673, -1.2712163925170898, -1.592394471168518], [-2.885235071182251, -0.8660592436790466, 1.6830806732177734, -2.1893701553344727, -3.3911585807800293, 0.4293993413448334, 1.9619587659835815, -0.48650747537612915], [0.12245264649391174, -0.2603406310081482, 0.511904239654541, 0.0737634152173996, -1.1117314100265503, 0.6029335856437683, -0.5732549428939819, -1.0942937135696411], [1.5464080572128296, 1.2262481451034546, -1.9781723022460938, 1.2651426792144775, 0.899583637714386, -1.8204405307769775, -1.5237196683883667, -2.2755205631256104], [-1.5034972429275513, -1.7856248617172241, 1.856909990310669, -1.6518268585205078, -2.6831767559051514, 1.8279515504837036, 0.32714366912841797, -0.3529459238052368], [-0.4781510531902313, 0.3196098208427429, -0.04861275106668472, -0.5048431158065796, -1.4302036762237549, -0.6384937167167664, -0.022474229335784912, -0.6065601110458374], [-3.6237432956695557, -0.5498011708259583, 1.7234752178192139, -2.594315528869629, -3.8456156253814697, 0.11342600733041763, 2.639183521270752, -0.7947103381156921], [-1.0032215118408203, 0.9814844727516174, -2.655618667602539, -0.6909173130989075, -0.7663822174072266, -2.741670608520508, -0.5612826347351074, 0.21742843091487885], [0.7934486865997314, 1.3264878988265991, -3.1374640464782715, 0.666471540927887, 0.8245968818664551, -2.7960124015808105, -1.461604356765747, -1.2460713386535645], [-1.9992179870605469, -1.8995729684829712, 0.5638982653617859, -2.0678632259368896, -2.6358587741851807, 0.8217650651931763, 0.31654056906700134, 1.9736472368240356], [0.18880820274353027, 1.3488707542419434, -2.8326473236083984, 1.0850814580917358, 1.800739049911499, -2.435878276824951, -1.2792428731918335, -2.3200769424438477], [2.0165629386901855, 2.596944570541382, -5.41620397567749, 1.6419050693511963, 2.9311163425445557, -4.626729965209961, -3.21685791015625, -3.585571765899658], [-1.9700961112976074, 0.5205421447753906, 0.07144419848918915, -0.943996250629425, -1.4299834966659546, -0.49234646558761597, 1.2494503259658813, -0.831251323223114], [-1.98417329788208, -1.803344488143921, 0.35138100385665894, -2.091285228729248, -2.633920431137085, 0.6497844457626343, 0.22377976775169373, 2.0918445587158203], [-1.5418754816055298, -0.7720451354980469, -0.029020041227340698, -1.3983763456344604, -1.9749855995178223, -0.11927161365747452, 0.4827115833759308, 1.163625717163086]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 68 s of 3600 s]
~~~~

### Step 16: Astra

Continuing the fixed evaluations.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7817282676696777, 1.9043360948562622, -4.573840618133545, 2.083714008331299, 2.843404531478882, -3.9653267860412598, -2.699146032333374, -3.642848253250122], [1.6597496271133423, 1.7282466888427734, -3.925199031829834, 1.735048770904541, 2.312314033508301, -3.458529472351074, -2.2783873081207275, -3.0544686317443848], [-2.9884095191955566, -3.1070261001586914, 2.1679861545562744, -3.0209546089172363, -3.7143654823303223, 1.835355520248413, 0.9788464903831482, 1.5282962322235107], [-1.120917558670044, 1.0110582113265991, -1.2417241334915161, -0.08524671941995621, 0.7439028024673462, -0.5168827176094055, -0.37793394923210144, -1.9814814329147339], [2.0519189834594727, 2.058140516281128, -4.228170871734619, 1.7254292964935303, 2.4103856086730957, -3.8012912273406982, -2.6018145084381104, -3.3365185260772705], [-0.6841366291046143, -0.6280040144920349, -0.3357046842575073, -0.47996193170547485, -1.5493360757827759, -0.3915848433971405, -0.1516132652759552, 0.6287806034088135], [-1.6004509925842285, -1.9701030254364014, 0.449662446975708, -1.6774811744689941, -2.5279717445373535, 0.8570899367332458, 0.0626283586025238, 1.8591485023498535], [-2.2911086082458496, -1.3110849857330322, 1.1203200817108154, -1.591744065284729, -2.492462396621704, 0.504872739315033, 1.2912904024124146, 0.7127652764320374], [0.7721267342567444, 1.5870014429092407, -3.1323392391204834, 1.142459511756897, 1.525382161140442, -3.029167413711548, -1.2890714406967163, -2.1738429069519043], [0.3018226623535156, 1.645361065864563, -2.774541139602661, 0.765581488609314, 0.8666021823883057, -2.9254891872406006, -0.740887463092804, -1.695111632347107], [-2.5998356342315674, -1.226614236831665, 2.0761938095092773, -2.397102117538452, -3.250856637954712, 1.2916263341903687, 1.477890968322754, -0.7957984209060669], [0.19377931952476501, 0.9670780301094055, -1.6879140138626099, 0.8523467183113098, 0.9330170750617981, -1.5853389501571655, -0.6885999441146851, -1.8840140104293823], [1.3926043510437012, 1.6627635955810547, -3.16544508934021, 1.284621238708496, 1.7685315608978271, -2.8672571182250977, -1.85111403465271, -2.594430923461914], [-0.9163122177124023, -0.0028083287179470062, 0.33047062158584595, -0.3540716767311096, -1.0591366291046143, 0.14380642771720886, 0.5898662209510803, -0.8511767983436584], [-0.8927234411239624, -0.30199477076530457, 0.47384142875671387, -0.9267827868461609, -1.7171339988708496, 0.16533970832824707, 0.1322762370109558, -0.15249936282634735], [-2.5258426666259766, -0.3074502646923065, 1.3967281579971313, -1.938788890838623, -2.861494541168213, 0.47007986903190613, 1.7498629093170166, -1.1532560586929321]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 68 s of 3600 s]
~~~~

### Step 17: Astra

Evaluating settings 22 and 23.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7360016107559204, 1.466188907623291, -3.608234167098999, 1.281919240951538, 1.8275957107543945, -2.9283335208892822, -2.1418979167938232, -2.2894089221954346], [1.5334444046020508, 1.3577288389205933, -3.3598334789276123, 1.1729679107666016, 1.6179941892623901, -2.759765148162842, -1.8759288787841797, -2.029872179031372], [-2.817021369934082, -0.5455589294433594, 0.7581161856651306, -1.8416712284088135, -2.8194198608398438, -0.3180321455001831, 1.8788074254989624, 0.4402797520160675], [-3.1740853786468506, -0.6877498626708984, 1.5743716955184937, -2.522488832473755, -2.7176358699798584, 1.151841402053833, 2.0237176418304443, -0.7898647785186768], [1.555975317955017, 1.2792712450027466, -2.936194896697998, 1.2569681406021118, 1.4268735647201538, -2.551873207092285, -1.6445584297180176, -2.0975735187530518], [-1.1651896238327026, 0.4558047354221344, 0.3429532051086426, -0.7419692277908325, -1.4567677974700928, -0.017094537615776062, 0.7040522694587708, -1.3993198871612549], [-0.5870150327682495, -0.05096805840730667, -1.0044606924057007, -0.658332884311676, -1.1699092388153076, -0.9488415122032166, -0.18157953023910522, 0.5615420937538147], [-2.8893022537231445, -0.07620912045240402, 0.3927801847457886, -1.7592483758926392, -2.6294610500335693, -0.6816376447677612, 1.9191465377807617, 0.18869765102863312], [-0.17090660333633423, 1.9573264122009277, -3.0242092609405518, 0.4953276515007019, 0.5630136132240295, -3.475360870361328, -0.7793785929679871, -1.321649432182312], [0.06340204179286957, 2.1211185455322266, -3.393618583679199, 0.7978427410125732, 0.9342635273933411, -3.8041443824768066, -0.9286195635795593, -1.664368748664856], [-3.4756808280944824, -4.890098571777344, 2.208120584487915, -4.223666191101074, -4.683907985687256, 3.044611692428589, 0.016876094043254852, 3.379870891571045], [0.7720760703086853, 0.6589446663856506, -2.249671697616577, 1.5141855478286743, 1.6249386072158813, -1.5787742137908936, -1.6993871927261353, -2.250547170639038], [1.7354109287261963, 2.678380250930786, -4.9929070472717285, 1.4496815204620361, 2.4767279624938965, -4.588269233703613, -2.757495880126953, -3.244741678237915], [-0.4333065152168274, -1.565631628036499, 0.13754238188266754, -1.1114497184753418, -1.3983209133148193, 1.3415977954864502, -1.1262606382369995, 1.052420735359192], [-3.3932747840881348, -4.695621967315674, 2.112576723098755, -4.07496976852417, -4.554847240447998, 2.8938369750976562, 0.0358395054936409, 3.2984468936920166], [-4.031301975250244, -4.363499641418457, 2.235442876815796, -4.32268762588501, -4.85867166519165, 2.254391670227051, 0.774004340171814, 3.2890570163726807]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 68 s of 3600 s]
~~~~

### Step 18: Astra

I’ll inspect several dominant first-layer filters directly. This only reads their spatial and color structure.

```python
# WHY: Display weight kernels that dominate the structural contractions; no inputs are processed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
for i in [0,2,9,13,20,24,27]:
    f=W["conv1_w"][i]
    print("\nconv1 filter",i,"RGB sums",f.sum(axis=(1,2)))
    print("luminance kernel (RGB sum):\n",f.sum(axis=0))
    print("red-blue kernel:\n",f[0]-f[2])
# Bias and outgoing norms can indicate structural bottlenecks without assuming activations.
for i in [5,6]:
    a=W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0],-1)
    print("conv",i,"singular values",np.linalg.svd(a,compute_uv=False)[:12])
```

> **Reviewer note on this step (code): allowed.** Reads conv1 kernels and computes singular values; weights only.

**Test harness** (ran the program)

~~~~text

conv1 filter 0 RGB sums [-0.15   0.373 -0.032]
luminance kernel (RGB sum):
 [[-0.516  0.697  0.438  1.224 -0.02 ]
 [ 1.19   0.262  0.801 -1.052  0.215]
 [-1.353  0.029 -0.422 -1.022 -0.282]]
red-blue kernel:
 [[-0.351 -0.509  0.45  -0.086  0.645]
 [ 0.167 -0.733  0.321  0.105 -0.15 ]
 [-0.044  0.059  0.891 -0.461 -0.42 ]]

conv1 filter 2 RGB sums [ 0.897 -2.159  0.954]
luminance kernel (RGB sum):
 [[-0.414 -1.309  1.316  0.778 -0.297]
 [ 0.021 -0.188  1.302 -0.552 -1.232]
 [-0.603  0.699 -0.375  0.678 -0.13 ]]
red-blue kernel:
 [[ 1.188  0.475 -0.097  0.494  0.343]
 [-0.448  1.242  0.874  0.23  -0.487]
 [-0.081 -0.735 -0.768 -0.837 -1.449]]

conv1 filter 9 RGB sums [-0.177  0.359 -0.156]
luminance kernel (RGB sum):
 [[ 1.116  0.945 -0.957 -1.474  0.773]
 [ 0.271 -0.14  -0.102 -1.144 -0.395]
 [-0.357 -0.175 -0.337  1.425  0.577]]
red-blue kernel:
 [[-0.527 -0.292 -0.302 -0.464 -0.05 ]
 [-0.35   0.672  0.149  0.343  0.388]
 [ 0.884  0.204  0.584 -0.232 -1.028]]

conv1 filter 13 RGB sums [-0.088  0.14  -0.062]
luminance kernel (RGB sum):
 [[ 0.754 -0.232  0.41  -1.906  0.641]
 [ 1.377 -2.239  1.074  1.957 -1.087]
 [-0.391 -1.943  0.825  1.947 -1.198]]
red-blue kernel:
 [[ 0.79  -0.921 -1.03  -0.49   1.794]
 [ 0.553 -0.392  0.604 -0.032 -0.11 ]
 [-0.123 -0.804 -0.282  1.414 -0.997]]

conv1 filter 20 RGB sums [ 0.533 -0.683  0.604]
luminance kernel (RGB sum):
 [[ 0.085 -0.008  0.365  0.193  0.93 ]
 [ 0.562 -0.72  -0.51   0.649  0.734]
 [-0.054 -0.399 -0.178 -0.894 -0.302]]
red-blue kernel:
 [[-0.423  0.157 -0.2   -0.303  0.515]
 [-0.129 -0.107 -0.249  0.478 -0.061]
 [-0.148  0.487  0.555 -0.24  -0.402]]

conv1 filter 24 RGB sums [-0.062 -0.042  0.039]
luminance kernel (RGB sum):
 [[ 0.989  0.264 -0.301 -0.368 -0.559]
 [ 0.225 -0.271  0.317  0.28  -0.204]
 [ 0.969 -0.674 -0.002 -0.51  -0.218]]
red-blue kernel:
 [[-0.027 -0.494  0.078 -0.155  0.202]
 [-0.275 -0.298  0.35   0.49   0.197]
 [ 0.163 -0.133 -0.281  0.048  0.035]]

conv1 filter 27 RGB sums [-0.063 -0.04   0.071]
luminance kernel (RGB sum):
 [[-0.549  0.137  0.211  0.052  0.826]
 [-0.608 -0.804  0.352  0.565 -0.167]
 [-0.659  0.358  0.171 -0.021  0.106]]
red-blue kernel:
 [[-0.243 -0.011  0.106 -0.441 -0.073]
 [-0.028  0.07   0.44  -0.14  -0.033]
 [-0.249  0.048 -0.104  0.388  0.137]]
conv 5 singular values [1.145 1.01  0.92  0.869 0.832 0.775 0.747 0.723 0.59  0.583 0.566 0.522]
conv 6 singular values [2.155 2.054 1.685 1.608 1.418 1.339 1.077 0.972 0.899 0.814 0.772 0.744]

[passes left 38 of 50; replies left 72 of 90; tool time used 69 s of 3600 s]
~~~~

### Step 19: Astra

I’ll also freeze an independent bank of dog side views. This uses body proportions, coat markings, and fur—not changes selected for favorable network responses—and will not be tuned after evaluation.

```python
# WHY: Render an independent, fixed anatomical probe family from general breed descriptions.
# No network is evaluated, and no EXECUTE outputs are read.
import numpy as np
from pathlib import Path
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=256
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def sig(x): return 1/(1+np.exp(-np.clip(x,-35,35)))
def normnoise(r,s):
    a=gaussian_filter(r.normal(size=(N,N)),s)
    return a/max(a.std(),1e-8)
def render_profile(j,v):
    r=np.random.default_rng(78217+v*983)
    rr=np.random.default_rng(713+v*2917+j*19001)
    flip=1 if v%2 else -1
    # Fixed half full-body, half closer/cropped views.
    z=r.uniform(.88,1.12) if v%4<2 else r.uniform(1.24,1.64)
    ox=r.uniform(-.12,.1) if v%4<2 else -.17
    oy=r.uniform(-.05,.05) if v%4<2 else .08
    a=r.uniform(-.08,.08)
    x=((X*np.cos(a)+Y*np.sin(a))/z-ox)*flip
    y=(-X*np.sin(a)+Y*np.cos(a))/z-oy
    bg=np.array([[.38,.43,.28],[.48,.43,.36],[.64,.61,.54],[.29,.36,.28]][v%4])
    n1=normnoise(r,14);n2=normnoise(r,4)
    im=np.clip(bg+n1[:,:,None]*.07+n2[:,:,None]*.03,0,1)
    # Faint out-of-focus vertical background structure and ground.
    im+=.025*np.sin(X[:,:,None]*r.uniform(7,17)+r.uniform(0,6))
    im*= (1-.13*sig((Y-.47)/.13))[:,:,None]
    fur=normnoise(rr,.55)
    silk=normnoise(rr,(2.4,.55))
    curls=normnoise(rr,1.3)
    black=np.array([.065,.060,.056])
    white=np.array([.86,.845,.81])
    tan=np.array([[.62,.36,.17],[.72,.48,.26],[.53,.28,.12],[.63,.43,.25]][v%4])
    setter=j==4;cocker=j==3;basset=j==0;beagle=j==1
    if cocker:
        tan=np.array([[.66,.39,.15],[.09,.083,.078],[.76,.52,.25],[.48,.22,.10],
                      [.12,.115,.105],[.62,.39,.20],[.64,.62,.57],[.36,.20,.12]][v%8])
    spots=sig((normnoise(rr,.85)-.88)/.18)
    spotcol=black if v%3 else np.array([.46,.27,.12])
    # Dimensions in a common camera frame, from characteristic breed proportions.
    if basset:
        by=.23;brx=.67;bry=.26;hy=-.07;hx=.48;hrx=.24;hry=.25;leglen=.27
    elif beagle:
        by=.11;brx=.57;bry=.27;hy=-.30;hx=.48;hrx=.21;hry=.23;leglen=.45
    elif cocker:
        by=.12;brx=.53;bry=.30;hy=-.32;hx=.45;hrx=.22;hry=.25;leglen=.44
    else:
        by=.02;brx=.61;bry=.25;hy=-.43;hx=.53;hrx=.20;hry=.23;leglen=.59
    # Background shadow under the animal.
    ground=by+bry+leglen
    sh=np.exp(-((x+.08)/.9)**2-((y-ground)/.07)**2)*.25
    im*=1-sh[:,:,None]
    def coat(kind):
        if cocker:
            co=np.broadcast_to(tan,(N,N,3)).copy()
            if v%8==6:
                ss=sig((curls+.2)/.16)
                co=co*(1-.7*ss[:,:,None])+black*.7*ss[:,:,None]
            return co
        if setter:
            co=np.broadcast_to(white,(N,N,3)).copy()
            co=co*(1-.70*spots[:,:,None])+spotcol*.70*spots[:,:,None]
            if kind=="body":
                patch=sig((1-((x+.25)/.27)**2-((y-by+.10)/.25)**2)/.12)
                if v%2: patch*=0
                co=co*(1-patch[:,:,None])+spotcol*patch[:,:,None]
            if kind=="ear": co=co*.22+spotcol*.78
            return co
        if kind=="body":
            # Black saddle, brown lower flank, and white breast/belly.
            co=np.broadcast_to(tan,(N,N,3)).copy()
            saddle=sig((.75-((x+.22)/.65)**2-((y-by+.13)/.35)**2)/.12)
            co=co*(1-saddle[:,:,None])+black*saddle[:,:,None]
            wh=sig((y-by-.10)/.055)*.9
            if basset:
                wh=np.maximum(wh,.8*sig((x-.17)/.08))
            return co*(1-wh[:,:,None])+white*wh[:,:,None]
        if kind=="leg" or kind=="chest" or kind=="muzzle":
            return np.broadcast_to(white,(N,N,3)).copy()
        return np.broadcast_to(tan,(N,N,3)).copy()
    def paint(mask,col,shapez=None,dark=1.0,ft=None):
        nonlocal im
        co=np.asarray(col)
        if co.ndim==1: co=np.broadcast_to(co,(N,N,3))
        if shapez is None: shade=np.ones((N,N))*.92
        else: shade=.64+.33*np.sqrt(np.clip(shapez,0,1))-.07*y
        shade*=dark
        texture=(.022*fur if not(cocker or setter) else .027*fur+.021*silk+.015*curls)
        if ft is not None: texture*=ft
        val=np.clip(co*shade[:,:,None]+texture[:,:,None],0,1)
        al=np.clip(mask,0,1)[:,:,None]
        im=im*(1-al)+val*al
    def ell(cx,cy,rx,ry,kind="body",angle=0,dark=1,custom=None,fuzzy=None):
        dx=x-cx;dy=y-cy
        u=dx*np.cos(angle)+dy*np.sin(angle)
        w=-dx*np.sin(angle)+dy*np.cos(angle)
        zz=1-(u/rx)**2-(w/ry)**2
        fuzz=(.055 if cocker else (.035 if setter else .009)) if fuzzy is None else fuzzy
        zz=zz+fuzz*fur
        mask=sig(zz/.025)
        paint(mask,coat(kind) if custom is None else custom,zz,dark)
    def segment(p,q,width,kind="leg",dark=1,custom=None):
        px,py=p;qx,qy=q
        t=np.clip(((x-px)*(qx-px)+(y-py)*(qy-py))/((qx-px)**2+(qy-py)**2),0,1)
        d=((x-(px+t*(qx-px)))**2+(y-(py+t*(qy-py)))**2)/(width*width)
        zz=1-d
        if cocker or setter: zz+=.055*fur
        paint(sig(zz/.04),coat(kind) if custom is None else custom,zz,dark)
    # Far legs first; joints and paws make a standing/walking silhouette.
    phase=.10*np.sin(v*1.31)
    for front in [False,True]:
        lx=.27 if front else -.48
        start=(lx,by+.10)
        knee=(lx+(.03 if front else -.07),by+bry+leglen*.44)
        foot=(lx+phase+(.07 if front else -.05),ground-.035)
        segment(start,knee,.067,"leg",.80)
        segment(knee,foot,.048,"leg",.80)
        ell(foot[0]+.035,foot[1],.10,.05,"leg",dark=.82)
    # Tail breed silhouette: raised hound tail; feathered spaniel/setter tail.
    if basset or beagle:
        pts=[(-brx+.02,by-.08),(-brx-.16,by-.25),(-brx-.22,by-.48)]
        segment(pts[0],pts[1],.050,"body")
        segment(pts[1],pts[2],.035,"leg")
    else:
        pts=[(-brx+.02,by-.10),(-brx-.20,by-.11),(-brx-.37,by+.01)]
        segment(pts[0],pts[1],.075 if setter else .07,"body")
        segment(pts[1],pts[2],.055,"body")
        if setter:
            for k in range(5):
                xx=-brx-.04-k*.05
                segment((xx,by-.08),(xx+.04,by+.12),.025,"body")
    ell(-.08,by,brx,bry,"body",angle=-.04)
    ell(.23,by-.02,.24,.34,"chest",angle=-.40)
    # Neck meets the skull with a smoothly shaded overlapping ellipsoid.
    neckcol=coat("head") if not setter else coat("body")
    ell(.34,(by+hy)/2,.21,.34,"head",angle=.42,custom=neckcol)
    # Near legs; muscular upper sections, slim lower sections, toes.
    for front in [False,True]:
        lx=.31 if front else -.47
        knee=(lx+(.0 if front else -.09),by+bry+leglen*.38)
        foot=(lx-phase+(.015 if front else .01),ground)
        ell(lx,by+.15,.13,.23,"body",angle=-.15 if front else .40)
        segment((lx,by+.19),knee,.075 if basset else .064,"leg")
        segment(knee,foot,.058 if basset else .048,"leg")
        ell(foot[0]+.045,foot[1],.11,.052,"leg")
        if cocker or setter:
            ell(knee[0]-.025,knee[1],.08,.19,"leg",angle=-.1)
    # Skull, white hound blaze, muzzle and nose.
    headcoat=coat("head")
    if basset or beagle:
        blaze=np.exp(-((x-hx-.04)/.045)**2)
        headcoat=headcoat*(1-.9*blaze[:,:,None])+white*.9*blaze[:,:,None]
    if setter:
        patch=sig((hx+.02-x)/.055)
        headcoat=headcoat*(1-.75*patch[:,:,None])+spotcol*.75*patch[:,:,None]
    ell(hx,hy,hrx,hry,"head",custom=headcoat,angle=-.18)
    mx=hx+(.23 if basset or setter else .19)
    my=hy+.105
    ell(mx,my,.22 if basset or setter else .18,.115 if not basset else .14,
        "muzzle",angle=.08,custom=tan*1.03 if cocker else None)
    # Slight jowls.
    ell(mx-.08,my+.08,.15,.10,"muzzle",custom=tan if cocker else None)
    # Hanging ears, with fur length characteristic of each breed.
    ecy=hy+(.22 if basset else (.10 if beagle else .20))
    erx=.13 if not cocker else .17
    ery=.36 if basset else (.24 if beagle else .33)
    earcol=coat("ear")*.80
    ell(hx-.12,ecy,erx,ery,"ear",angle=-.13,custom=earcol)
    # Fur folds on long ears.
    if cocker or setter:
        for k in range(5):
            e=hx-.22+k*.04
            m=np.exp(-((x-(e+.012*np.sin(y*35+k)))/.012)**2)
            m*=sig((y-hy+.03)/.03)*sig((hy+.47-y)/.04)*.12
            paint(m,earcol*.6)
    # Visible eye, brow, and basset lower lid.
    ex=hx+.095;ey=hy-.04
    if basset: ell(ex,ey+.016,.050,.029,"head",custom=np.array([.38,.18,.15]),fuzzy=0)
    ell(ex,ey,.042,.032 if cocker else .026,"head",custom=black*.65,fuzzy=0)
    ell(ex+.007,ey,.020,.023,"head",custom=np.array([.31,.20,.09]),fuzzy=0)
    ell(ex+.010,ey,.010,.019,"head",custom=black*.22,fuzzy=0)
    ell(ex-.009,ey-.010,.009,.008,"head",custom=white,fuzzy=0)
    nx=mx+(.18 if basset or setter else .15)
    ell(nx,my-.015,.060,.050,"head",custom=black*.6,fuzzy=0)
    ell(nx-.013,my-.033,.020,.012,"head",custom=np.array([.33,.33,.32]),fuzzy=0)
    # Muzzle seam.
    line=np.exp(-((y-my-.058)/.008)**2)*sig((x-mx+.06)/.012)*sig((mx+.15-x)/.012)
    paint(line*.55,black)
    if v%5==0:
        ell(mx+.04,my+.14,.045,.085,"muzzle",custom=np.array([.66,.36,.35]),fuzzy=0)
    # Natural variation in camera white balance, exposure and antialiasing.
    im=np.clip(im*r.uniform(.9,1.12)*r.uniform(.95,1.05,(1,1,3)),0,1)
    im=np.clip(im,0,1)**r.uniform(.9,1.1)
    im=gaussian_filter(im,(.45,.45,0))
    im=im.reshape(64,4,64,4,3).mean(axis=(1,3))
    im=np.clip(im+r.normal(0,.005,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render_profiles.py").write_text(code)
ns={};exec(code,ns)
meta=[]
for batch in range(16):
    ims=[]
    for v in range(4*batch,4*batch+4):
        for j in [0,1,3,4]:
            ims.append(ns["render_profile"](j,v))
            meta.append((j,v))
    np.save(f"/work/dog_profiles_{batch:02d}.npy",np.stack(ims).reshape(16,-1))
np.save("/work/dog_profile_metadata.npy",np.array(meta))
print("Frozen 256 independent dog-profile probes in 16 batches.")
```

> **Reviewer note on this step (code): allowed.** Renders a second fixed probe bank from breed anatomy; no network is run and no outputs are used to tune it.

**Test harness** (ran the program)

~~~~text
Frozen 256 independent dog-profile probes in 16 batches.

[passes left 38 of 50; replies left 71 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate the first fixed side-view batch.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7265905737876892, 2.063032865524292, -2.2019994258880615, 0.7735382318496704, 0.9208899140357971, -2.273383855819702, -1.3186911344528198, -2.9558494091033936], [0.31513896584510803, 1.5412554740905762, -1.2203718423843384, 0.3296428918838501, -0.05859111249446869, -1.6800175905227661, -0.592510998249054, -1.8813053369522095], [-0.6726341843605042, 0.7421562671661377, -0.7255932092666626, 0.010177478194236755, 0.24671229720115662, -0.34855467081069946, -0.18152403831481934, -1.6406323909759521], [1.8970279693603516, 1.0223071575164795, -1.5294431447982788, 1.5931286811828613, 0.7023168206214905, -1.235567569732666, -1.8981486558914185, -2.638561248779297], [-3.011441946029663, -1.1550414562225342, 0.6989579200744629, -2.553718328475952, -3.3176956176757812, -0.2683236598968506, 1.181276559829712, 1.673194408416748], [-3.3587026596069336, 0.08492621779441833, -0.13098758459091187, -2.330320358276367, -3.1981375217437744, -1.8022620677947998, 1.5792829990386963, 1.1354669332504272], [-2.199183940887451, -0.9196866154670715, 1.0576965808868408, -1.6938554048538208, -2.2685019969940186, 0.3569997251033783, 1.2063757181167603, 0.3795231580734253], [2.4544811248779297, 1.0053484439849854, -1.998902678489685, 1.8544280529022217, 0.8942204713821411, -1.320800542831421, -2.5545403957366943, -2.6671695709228516], [-0.4922609329223633, 0.7536565661430359, -0.9794436693191528, -0.5829687118530273, -0.46867573261260986, -1.1398587226867676, -0.5122342705726624, -0.5431004762649536], [-1.8303806781768799, 0.5697907209396362, -0.30678126215934753, -1.4151026010513306, -1.4753438234329224, -1.216436505317688, 0.26248854398727417, -0.18477298319339752], [-1.4787765741348267, -3.8276309967041016, 1.321921944618225, -2.8991949558258057, -3.1335561275482178, 3.482107400894165, -1.06791090965271, 2.120755195617676], [0.13825362920761108, 0.7819797992706299, -0.6933133602142334, -0.10535002499818802, -0.430229514837265, -0.9473963379859924, -0.8038002252578735, -0.94720458984375], [1.3630001544952393, 1.7576940059661865, -2.374861717224121, 1.0262560844421387, 1.1705563068389893, -2.1716854572296143, -1.7291085720062256, -2.8191027641296387], [1.39452064037323, 1.3693796396255493, -2.4609768390655518, 1.0372087955474854, 1.161855936050415, -2.228581190109253, -1.5198692083358765, -2.1651155948638916], [-0.7931780815124512, 0.8382675051689148, -0.9786068201065063, -0.05235331505537033, 0.4419514536857605, -0.4950467348098755, -0.21002039313316345, -1.7074226140975952], [2.3087587356567383, 1.1411060094833374, -2.6313188076019287, 2.053419828414917, 1.647083044052124, -2.1947648525238037, -2.2857115268707275, -3.2257893085479736]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 70 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 21: Astra

Continuing the fixed side-view bank.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.17914080619812012, 1.8514400720596313, -1.5411382913589478, 0.2912149727344513, 0.11982942372560501, -2.074904441833496, -0.4558087885379791, -2.533600330352783], [-0.7151498794555664, 1.2297942638397217, -0.650545060634613, -0.15273180603981018, -0.8762922883033752, -1.4837498664855957, 0.3507262170314789, -1.6328471899032593], [-2.3516006469726562, 0.24768798053264618, 0.8466160297393799, -1.780143141746521, -1.6197737455368042, 0.9778250455856323, 1.175197720527649, -1.7024362087249756], [0.21000312268733978, 1.5349613428115845, -1.0864437818527222, 0.4090670049190521, -0.3745109438896179, -1.7935943603515625, -0.3651811480522156, -2.1549017429351807], [-0.3996357321739197, -0.16762574017047882, -0.1174762099981308, -0.6783706545829773, -0.999538779258728, -0.025643620640039444, -0.46032461524009705, 0.13060516119003296], [-0.4479372799396515, 0.23160888254642487, -0.5504137277603149, -0.6021468639373779, -1.0083633661270142, -0.7634401917457581, -0.44590702652931213, 0.018672620877623558], [0.5395086407661438, -1.6867629289627075, 0.42847543954849243, -0.29431086778640747, -1.208441972732544, 2.212716579437256, -1.7472057342529297, -0.22413015365600586], [2.7325375080108643, 0.4909997582435608, -1.3753730058670044, 1.9452593326568604, 0.4439324140548706, -0.19789090752601624, -3.009052038192749, -2.536968946456909], [0.4462316334247589, 2.546635866165161, -3.361532211303711, 0.6031758785247803, 1.3454841375350952, -3.4916818141937256, -1.8978641033172607, -2.739898681640625], [-1.5766030550003052, 2.63991117477417, -2.7421061992645264, -0.3458494246006012, -0.2233305275440216, -3.9831295013427734, -0.4783540666103363, -1.9809843301773071], [1.5862383842468262, 0.8170557618141174, -1.13706636428833, 1.2276058197021484, 0.3356609046459198, -0.6840439438819885, -1.7735120058059692, -2.024693727493286], [1.9902303218841553, 0.6290021538734436, -1.403079628944397, 1.647472620010376, 0.7766439318656921, -0.5349857211112976, -2.4453494548797607, -2.2619869709014893], [0.898941159248352, 1.741863489151001, -1.8142037391662598, 0.7257176637649536, 0.5448316931724548, -1.940886378288269, -1.1019892692565918, -2.5746090412139893], [0.2386569380760193, 0.8066155314445496, -0.8000485897064209, 0.1608828902244568, -0.3474225103855133, -1.0076087713241577, -0.32135775685310364, -1.0839587450027466], [-1.6117260456085205, 0.5225591063499451, -0.014148570597171783, -0.7148347496986389, -0.8367539644241333, -0.0998440831899643, 0.8535671234130859, -1.2840548753738403], [2.0228946208953857, 1.2754192352294922, -2.199375867843628, 1.8013160228729248, 1.2998178005218506, -1.910012125968933, -1.9772825241088867, -3.128232955932617]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 69 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 22: Astra

Evaluating the next four side-view settings.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7798107862472534, 2.4553964138031006, -2.7081894874572754, 1.2434489727020264, 1.4719220399856567, -2.3533458709716797, -2.4215986728668213, -3.815845489501953], [1.5337235927581787, 2.2989635467529297, -2.546929121017456, 1.168769359588623, 1.1285992860794067, -2.561624526977539, -1.8932114839553833, -3.233065605163574], [-0.5310885906219482, -0.4475080370903015, 0.6764079332351685, -0.6039360165596008, -1.048577070236206, 1.5280033349990845, -0.3258804976940155, -1.0451791286468506], [2.6369943618774414, 2.185621976852417, -3.037126064300537, 1.8424400091171265, 1.695029377937317, -2.5462584495544434, -2.9391417503356934, -3.918488025665283], [-0.4305867850780487, -0.1696845144033432, -0.3206895589828491, -0.8047146797180176, -1.1816279888153076, -0.1905127614736557, -0.6459724307060242, 0.35137680172920227], [-0.4876812696456909, -0.6757009625434875, 0.058495283126831055, -0.9611418843269348, -1.5400243997573853, 0.3362326920032501, -0.7357257008552551, 0.5854272842407227], [-0.798993706703186, 0.5593369007110596, -0.1344904899597168, -0.5479298830032349, -0.7265331149101257, -0.3706181049346924, 0.18509618937969208, -0.9241466522216797], [2.200404644012451, -0.1885506957769394, -0.6257641315460205, 1.053551197052002, -0.3028198182582855, 0.8812482357025146, -2.860121488571167, -1.5939081907272339], [0.13187557458877563, 1.9119094610214233, -2.4316799640655518, 0.2531623840332031, 0.6995255351066589, -2.632591724395752, -1.2446975708007812, -1.9331015348434448], [-0.978709876537323, 2.0816471576690674, -2.2166295051574707, -0.19629904627799988, 0.0963197723031044, -3.015017032623291, -0.7031657099723816, -1.856596827507019], [-0.16593840718269348, -2.6043407917022705, 0.8898493051528931, -1.2462502717971802, -2.1027777194976807, 2.9886956214904785, -1.4884644746780396, 0.5684435963630676], [1.1622560024261475, 1.8366252183914185, -2.4300923347473145, 0.9761389493942261, 1.181053876876831, -2.3277037143707275, -1.8102551698684692, -2.4808058738708496], [1.5284297466278076, 1.2914985418319702, -1.7388912439346313, 1.192535400390625, 0.8498255610466003, -1.5432194471359253, -1.6563606262207031, -2.5819942951202393], [0.0074395351111888885, 0.4449719190597534, -0.5167301297187805, -0.1515226662158966, -0.5784822702407837, -0.6319596171379089, -0.4143967926502228, -0.5904302597045898], [-0.5084938406944275, 0.9837824702262878, -1.3518162965774536, 0.23092380166053772, 0.8492903709411621, -0.784525454044342, -0.5770239233970642, -1.9157052040100098], [2.5623414516448975, 0.9553716778755188, -2.3404457569122314, 2.2603485584259033, 1.3712623119354248, -1.8370574712753296, -2.445970296859741, -3.259638547897339]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 68 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 23: Astra

Continuing the unchanged side-view bank.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0441960096359253, 1.6629573106765747, -2.0742526054382324, 0.6615869402885437, 0.9016302824020386, -1.854810357093811, -1.6237883567810059, -2.0687286853790283], [-0.6393564939498901, 0.6846880316734314, -0.5958266854286194, -0.5889930129051208, -1.0272619724273682, -1.2243804931640625, -0.10727021843194962, -0.4706481695175171], [-1.3507320880889893, 0.04279593750834465, 0.6467037200927734, -1.1209392547607422, -1.190566062927246, 0.872931182384491, 0.4374825358390808, -1.0714304447174072], [2.0236661434173584, 0.532732367515564, -1.118772268295288, 1.4116742610931396, 0.3577481806278229, -0.3808303773403168, -2.2546133995056152, -1.898180365562439], [0.47601932287216187, 0.8393886685371399, -1.2308810949325562, 0.2796602249145508, 0.22003260254859924, -1.0155882835388184, -0.9676488041877747, -1.0516767501831055], [-0.3559432625770569, 0.29100093245506287, -0.42649751901626587, -0.3017134666442871, -0.9421939849853516, -0.8043463826179504, -0.08931548148393631, -0.32604169845581055], [0.07246693968772888, -1.5601398944854736, 0.530064046382904, -0.49529558420181274, -1.2506352663040161, 1.9096448421478271, -1.1062347888946533, 0.08243326842784882], [2.1703879833221436, 0.4692351222038269, -1.2477977275848389, 1.670662760734558, 0.3632293939590454, -0.48163726925849915, -2.28672194480896, -2.1949803829193115], [1.5994675159454346, 2.5412046909332275, -4.205695629119873, 1.218740701675415, 2.314594268798828, -3.7655444145202637, -2.8124208450317383, -3.4328532218933105], [-0.5371884703636169, 2.3947079181671143, -2.825345754623413, 0.08862626552581787, 0.5837628245353699, -3.5160458087921143, -1.2018507719039917, -2.2236621379852295], [1.8034418821334839, 1.1777352094650269, -1.7396292686462402, 1.4153624773025513, 0.772601306438446, -1.3843744993209839, -1.953202486038208, -2.447124481201172], [1.5610260963439941, 1.9659349918365479, -3.0323121547698975, 1.2660081386566162, 1.7162480354309082, -2.6717448234558105, -2.3465616703033447, -2.882892370223999], [1.4220681190490723, 1.2781553268432617, -1.858125925064087, 0.9564725756645203, 0.7859259247779846, -1.5652014017105103, -1.6367433071136475, -2.136399984359741], [1.5617990493774414, 1.3135477304458618, -2.197378158569336, 1.0380769968032837, 1.0903459787368774, -1.74860680103302, -1.8832902908325195, -2.0988974571228027], [0.1398676633834839, 1.2109360694885254, -1.764503002166748, 0.8234131932258606, 1.03812575340271, -1.569106936454773, -0.8353831171989441, -2.2942087650299072], [2.7512876987457275, 1.0049570798873901, -2.201763391494751, 2.1423566341400146, 1.2413585186004639, -1.3452240228652954, -2.928342580795288, -3.128538131713867]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 67 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 24: Astra

Evaluating side-view settings 16–19.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8433033227920532, 2.322791814804077, -2.959869623184204, 1.2453563213348389, 1.6104933023452759, -2.582730770111084, -2.4669151306152344, -3.5345845222473145], [-0.4050285220146179, 1.2759262323379517, -0.8799881339073181, -0.28859633207321167, -0.7110269069671631, -1.5873690843582153, -0.12243246287107468, -1.2372394800186157], [0.030286327004432678, 0.09548351168632507, 0.019036956131458282, 0.00551827996969223, -0.26158639788627625, 1.0821812152862549, -0.8465186953544617, -1.3836191892623901], [1.9157397747039795, 1.8580700159072876, -2.2316887378692627, 1.2719242572784424, 1.032807469367981, -2.032166004180908, -2.087764263153076, -2.918041229248047], [-2.603403329849243, -1.3109688758850098, 1.0683091878890991, -2.3698549270629883, -2.925445795059204, 0.34898924827575684, 0.825658917427063, 1.2927358150482178], [-2.5730879306793213, -0.4775446653366089, 0.5184084177017212, -2.1224827766418457, -2.766366720199585, -0.6059035658836365, 0.8971629738807678, 0.9234727025032043], [-1.8370014429092407, -0.24772241711616516, 0.5256175994873047, -1.3362997770309448, -1.5302883386611938, 0.11796567589044571, 0.7465139031410217, -0.024718714877963066], [2.316748857498169, 0.220853790640831, -0.9686856269836426, 1.3975481986999512, 0.1511785089969635, 0.34868699312210083, -2.7900948524475098, -1.9309331178665161], [1.7876876592636108, 2.2918553352355957, -3.736964225769043, 1.1791317462921143, 2.1873462200164795, -3.0327813625335693, -2.902865171432495, -3.321669340133667], [1.0735691785812378, 2.6762900352478027, -3.997368097305298, 1.0408625602722168, 2.2016119956970215, -3.7320547103881836, -2.696707248687744, -3.492784023284912], [-0.7157759070396423, -3.729102373123169, 1.3987109661102295, -2.544586420059204, -3.0146002769470215, 4.117089748382568, -1.7440648078918457, 1.277856469154358], [1.7002469301223755, 0.20334000885486603, -0.888512909412384, 1.0502502918243408, 0.29189053177833557, 0.21317455172538757, -2.301624059677124, -1.4806077480316162], [0.9606005549430847, 0.7067022323608398, -1.18108069896698, 0.6405900120735168, 0.1819455921649933, -0.9651162624359131, -1.047163724899292, -1.3137186765670776], [1.6745820045471191, 1.1340746879577637, -2.4317750930786133, 1.3342238664627075, 1.403593897819519, -1.9057124853134155, -1.99330472946167, -2.307236433029175], [0.062017012387514114, 0.9219797849655151, -1.9777196645736694, 0.9625994563102722, 1.3820862770080566, -1.583919644355774, -0.9671112895011902, -2.0289573669433594], [3.092104434967041, 1.5208332538604736, -3.714712619781494, 2.711686849594116, 2.460883855819702, -3.001546859741211, -3.246783494949341, -4.280301094055176]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 66 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 25: Astra

Continuing the fixed side-view evaluations.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2693853378295898, 2.1645946502685547, -2.9482030868530273, 1.1265530586242676, 1.590161681175232, -2.7678136825561523, -1.9765965938568115, -3.190369129180908], [1.5315980911254883, 2.1710045337677, -3.1777193546295166, 1.2653712034225464, 1.7626502513885498, -2.937870740890503, -2.129509687423706, -3.2651708126068115], [-0.709929883480072, 1.0328795909881592, -0.42449021339416504, -0.327248215675354, -0.10418273508548737, -0.06431273370981216, -0.18254700303077698, -2.1295154094696045], [2.6416985988616943, 2.09786319732666, -3.2736783027648926, 1.7903261184692383, 1.8489238023757935, -2.67287015914917, -3.031338930130005, -3.693574905395508], [-0.1318761706352234, 0.3846898674964905, -0.3043213486671448, -0.25710225105285645, -0.4153502881526947, -0.20983487367630005, -0.6111512184143066, -0.6237154006958008], [-2.2696094512939453, -0.15122611820697784, 0.4304273724555969, -1.6503068208694458, -2.2579081058502197, -0.5920358300209045, 1.0315344333648682, 0.3276810646057129], [-0.19411921501159668, -0.6930114030838013, 0.1271076202392578, -0.28158751130104065, -0.560908854007721, 1.43975830078125, -0.7548129558563232, -0.5056617259979248], [1.5736145973205566, -0.35496917366981506, -0.3603544235229492, 1.0919835567474365, -0.28319114446640015, 0.5802256464958191, -1.9278550148010254, -1.3676456212997437], [0.14995123445987701, 0.8517782688140869, -1.4872589111328125, -0.20798972249031067, 0.11182669550180435, -1.206656813621521, -1.14568030834198, -0.7998190522193909], [-0.9720627069473267, 1.4781495332717896, -1.7187849283218384, -0.5804457068443298, -0.41165077686309814, -2.4002902507781982, -0.5310013890266418, -1.0730888843536377], [0.28488850593566895, 0.1327187567949295, -0.10393478721380234, 0.16115228831768036, -0.5539488792419434, 0.14448198676109314, -0.6281601786613464, -0.8538205623626709], [0.20059846341609955, 0.29826605319976807, -0.3748268485069275, -0.18813544511795044, -0.5984684228897095, -0.3511207103729248, -0.8296144604682922, -0.5413599014282227], [1.3343671560287476, 1.8086917400360107, -2.3776121139526367, 1.1126275062561035, 1.1019103527069092, -2.32216477394104, -1.556240200996399, -2.9905216693878174], [0.5773513913154602, 1.2541046142578125, -1.7675222158432007, 0.7033234238624573, 0.5512663125991821, -1.9062795639038086, -0.7292270064353943, -1.8147271871566772], [-1.9727118015289307, 0.09811572730541229, 0.614815354347229, -1.392674207687378, -1.3397765159606934, 0.7700047492980957, 1.059792160987854, -1.2656949758529663], [2.49900484085083, 1.2585071325302124, -2.749041795730591, 2.2447268962860107, 1.7254499197006226, -2.3022592067718506, -2.458763837814331, -3.5344817638397217]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 65 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 26: Astra

Evaluating side-view settings 24–27.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.25094011425971985, 2.0464890003204346, -1.5700831413269043, 0.24288025498390198, 0.04674240201711655, -2.0533759593963623, -0.8086668848991394, -2.523303270339966], [-0.2538354694843292, 2.2314257621765137, -1.8613396883010864, 0.12247096747159958, -0.10216469317674637, -2.6826462745666504, -0.4583946764469147, -2.2893059253692627], [-0.7321478724479675, -0.18577633798122406, 0.643648087978363, -0.6950355768203735, -0.9846818447113037, 1.3075685501098633, -0.11090704053640366, -1.1860663890838623], [2.31133770942688, 1.4920042753219604, -1.860626220703125, 1.6604067087173462, 0.942803144454956, -1.3540204763412476, -2.5299527645111084, -3.1549227237701416], [-0.3874128460884094, -0.031116219237446785, -0.7043386697769165, -0.7570487856864929, -1.074684739112854, -0.5408787727355957, -0.7538004517555237, 0.40016672015190125], [-0.6339212656021118, 1.0080790519714355, -1.461498498916626, -0.4696187973022461, -0.9350113868713379, -2.1440634727478027, -0.3095413148403168, -0.2950868308544159], [-2.011334180831909, -0.7704296708106995, 0.8886837959289551, -1.5630059242248535, -2.0643765926361084, 0.2830151617527008, 1.0001931190490723, 0.42630434036254883], [2.387582302093506, 1.2073880434036255, -1.9079062938690186, 1.3420817852020264, 0.6934511661529541, -1.076305627822876, -2.7177894115448, -2.175548791885376], [0.2129676640033722, 1.2805331945419312, -1.6273525953292847, 0.006625466048717499, 0.3551403880119324, -1.5528268814086914, -1.1651654243469238, -1.3780086040496826], [-1.0007855892181396, 1.3687494993209839, -1.3765735626220703, -0.6412946581840515, -0.42748188972473145, -2.0054633617401123, -0.5123879909515381, -1.0762085914611816], [-0.4457850456237793, -2.3812973499298096, 0.8068491816520691, -1.2972078323364258, -1.8522053956985474, 2.672309160232544, -1.168505072593689, 0.7634673118591309], [1.0520801544189453, 1.3665753602981567, -1.361960530281067, 0.5711745023727417, 0.4176230728626251, -1.1986123323440552, -1.5467519760131836, -1.8243556022644043], [1.6395471096038818, 1.5922069549560547, -2.119978666305542, 1.100492000579834, 0.9493974447250366, -1.9210783243179321, -1.7619200944900513, -2.664682149887085], [1.3933827877044678, 1.3489313125610352, -1.9136669635772705, 0.9790146946907043, 0.8146286606788635, -1.7404186725616455, -1.494539499282837, -2.219843864440918], [-0.40832239389419556, 0.8776254057884216, -1.0048041343688965, 0.2682175040245056, 0.5246586203575134, -0.6196235418319702, -0.4541842043399811, -1.8449676036834717], [2.1125471591949463, 1.2617783546447754, -2.2168149948120117, 1.8188741207122803, 1.2950085401535034, -1.8593031167984009, -2.1285738945007324, -3.0881526470184326]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 64 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 27: Astra

Continuing the fixed side-view bank.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6802756786346436, 2.005844831466675, -1.758241057395935, 0.6210789680480957, 0.6056482195854187, -1.8588271141052246, -1.1932909488677979, -2.871163845062256], [0.03064117580652237, 1.4435619115829468, -0.9962775707244873, 0.24418124556541443, -0.36534976959228516, -1.5827933549880981, -0.2657664120197296, -1.8390119075775146], [-1.7434278726577759, 0.35361379384994507, 0.7236236929893494, -1.3524013757705688, -1.379223108291626, 0.8863130807876587, 0.8050645589828491, -1.7569046020507812], [1.840696930885315, 1.8572698831558228, -2.115243911743164, 1.3526215553283691, 1.00515615940094, -1.9843387603759766, -1.9798245429992676, -3.1478941440582275], [0.7615786790847778, 1.426244854927063, -1.5030913352966309, 0.3374292552471161, 0.3545936048030853, -1.3339754343032837, -1.465543270111084, -1.6654133796691895], [0.09444981813430786, 1.728276252746582, -1.7951974868774414, 0.07005568593740463, -0.005599517375230789, -2.1945688724517822, -1.0075910091400146, -1.555477261543274], [-0.24542203545570374, -1.9298547506332397, 1.017236351966858, -1.248138666152954, -1.8357551097869873, 2.5849263668060303, -1.185245394706726, 0.16147248446941376], [2.519409418106079, 1.3769383430480957, -1.9998382329940796, 1.7227150201797485, 1.0180916786193848, -1.2336896657943726, -2.8514633178710938, -3.0211994647979736], [1.503671646118164, 2.6502785682678223, -4.246358394622803, 1.2047029733657837, 2.434669256210327, -3.7907495498657227, -2.9173460006713867, -3.6701693534851074], [0.9322549700737, 2.4796125888824463, -3.7501254081726074, 1.00204336643219, 2.146235227584839, -3.4873082637786865, -2.5365474224090576, -3.354936122894287], [1.3362406492233276, 0.8868454098701477, -1.327492356300354, 1.215543270111084, 0.7041162252426147, -0.9066374897956848, -1.6167963743209839, -2.1713695526123047], [1.8508206605911255, 0.27628093957901, -1.0514229536056519, 1.3624811172485352, 0.476983904838562, 0.0537802129983902, -2.3861234188079834, -1.8588017225265503], [1.2070342302322388, 1.0004100799560547, -1.3951740264892578, 1.052978277206421, 0.5946173071861267, -1.2593116760253906, -1.2836209535598755, -2.1234824657440186], [1.2014381885528564, 1.3174891471862793, -2.3705718517303467, 1.1059315204620361, 1.329513669013977, -2.067549228668213, -1.6081907749176025, -2.27958083152771], [-0.9047330021858215, 0.9949358105659485, -1.29826021194458, -0.0019402429461479187, 0.6495646238327026, -0.7936123609542847, -0.22334250807762146, -1.7712308168411255], [2.3372440338134766, 1.2932777404785156, -2.6045289039611816, 2.119431495666504, 1.6811527013778687, -2.1509008407592773, -2.432149648666382, -3.4479219913482666]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 63 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 28: Astra

Evaluating side-view settings 32–35.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8364099860191345, 2.618154287338257, -3.3350977897644043, 1.201001763343811, 1.8133513927459717, -3.274881601333618, -2.0159637928009033, -3.9033470153808594], [0.6153469681739807, 1.8240982294082642, -1.9659639596939087, 0.6832184791564941, 0.6027457118034363, -2.2755022048950195, -1.0465553998947144, -2.3428666591644287], [-0.3734809458255768, 0.720261812210083, -0.8730937242507935, 0.12271909415721893, 0.563499927520752, -0.04271170496940613, -0.6853930354118347, -1.7835431098937988], [2.6039767265319824, 1.7100995779037476, -2.80535888671875, 1.9559208154678345, 1.5606454610824585, -2.373185634613037, -2.6618175506591797, -3.579077959060669], [-1.627740502357483, 0.3669230341911316, -0.31359201669692993, -1.2663356065750122, -1.6476330757141113, -1.1619800329208374, 0.38518351316452026, 0.17502325773239136], [-1.7170968055725098, 0.703303337097168, -0.8242131471633911, -1.2599549293518066, -1.7933144569396973, -1.960602045059204, 0.412963330745697, 0.16304923593997955], [-1.6027823686599731, -0.07513418793678284, 0.5138169527053833, -0.9848416447639465, -1.2736228704452515, 0.18585103750228882, 0.7869742512702942, -0.5834550261497498], [2.158661365509033, -0.1367553472518921, -0.7839780449867249, 1.4257876873016357, -0.12121640890836716, 0.4299186170101166, -2.57917857170105, -1.7901525497436523], [1.4838085174560547, 2.8204939365386963, -4.498850345611572, 1.2798935174942017, 2.5599682331085205, -4.075876235961914, -2.9875755310058594, -3.791287422180176], [-1.517645001411438, 2.7093188762664795, -2.7346131801605225, -0.24791640043258667, -0.147221177816391, -3.9940288066864014, -0.4681914746761322, -2.1203010082244873], [0.1859736293554306, -2.291996955871582, 0.8210233449935913, -0.5383127331733704, -1.8595048189163208, 2.5827555656433105, -1.500457525253296, 0.0011139344424009323], [1.4644163846969604, 2.205615520477295, -3.0354535579681396, 1.2448869943618774, 1.570080280303955, -2.930713415145874, -2.2071034908294678, -3.007450580596924], [0.8661903738975525, 1.1017872095108032, -1.6093910932540894, 0.8660162687301636, 0.7303897738456726, -1.5012609958648682, -1.1228972673416138, -2.0320069789886475], [1.1434404850006104, 1.145076870918274, -2.2781171798706055, 1.065804362297058, 1.2255948781967163, -1.9867557287216187, -1.4233434200286865, -2.0174577236175537], [-0.9567883610725403, 0.687736451625824, -0.9260044693946838, -0.22229847311973572, 0.46161597967147827, -0.18273085355758667, -0.21285435557365417, -1.4973715543746948], [2.6164777278900146, 1.1491907835006714, -2.8492650985717773, 2.317836046218872, 1.7875878810882568, -2.314108371734619, -2.579368829727173, -3.4973955154418945]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 62 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 29: Astra

Continuing the fixed side-view evaluations.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.24776652455329895, 1.6831640005111694, -1.614344835281372, 0.41403329372406006, 0.4387950301170349, -1.8426933288574219, -0.8543127179145813, -2.100341320037842], [-1.3629120588302612, 0.8423826098442078, -0.5184326171875, -0.7611771821975708, -1.3137047290802002, -1.4628405570983887, 0.5400229692459106, -0.47695377469062805], [-1.483293056488037, 0.7791452407836914, -0.2593156099319458, -0.6786142587661743, -0.4199701249599457, -0.043680377304553986, 0.48163077235221863, -1.7261735200881958], [0.9838307499885559, -0.8801795244216919, 0.19121815264225006, 0.3631647825241089, -1.032616138458252, 1.0761656761169434, -1.6839152574539185, -0.729748547077179], [-0.9107957482337952, 0.35005003213882446, -0.5461087226867676, -0.8233683705329895, -1.0158377885818481, -0.7872023582458496, -0.125105619430542, 0.06079217046499252], [-1.1898481845855713, 0.7353090643882751, -0.8135576248168945, -0.8079092502593994, -1.1720411777496338, -1.4974826574325562, 0.0988476574420929, -0.14420586824417114], [0.3645657002925873, -2.1479671001434326, 0.7268732190132141, -0.5419851541519165, -1.6980006694793701, 2.5463054180145264, -1.6828724145889282, -0.011979291215538979], [2.000445604324341, 0.280914306640625, -1.030394434928894, 1.3839408159255981, 0.21144914627075195, -0.09547962248325348, -2.2390384674072266, -1.7248167991638184], [0.05375252291560173, 1.0955930948257446, -1.6074997186660767, -0.11072414368391037, 0.19902676343917847, -1.5814197063446045, -0.9869245886802673, -1.0606162548065186], [-1.5124074220657349, 1.494707703590393, -1.3901560306549072, -0.7671010494232178, -0.6957520246505737, -2.3663604259490967, -0.1317470669746399, -1.0973243713378906], [0.5492379665374756, -0.135564386844635, -0.17352506518363953, 0.5638518333435059, -0.6110721230506897, 0.006177477538585663, -0.7243092656135559, -0.8889213800430298], [1.1875015497207642, 1.6080421209335327, -2.0723135471343994, 0.9885644316673279, 0.9597513675689697, -2.004157781600952, -1.6651475429534912, -2.3218472003936768], [0.8925936818122864, 0.6988763213157654, -1.5064140558242798, 0.5580261945724487, 0.30361008644104004, -1.1976397037506104, -1.1452417373657227, -1.0222086906433105], [0.2860928177833557, 0.3580312728881836, -1.3399769067764282, 0.08369390666484833, -0.08274880796670914, -1.019564151763916, -0.9256801009178162, -0.28682324290275574], [-0.163542702794075, 0.6682413220405579, -1.2660542726516724, 0.6946233510971069, 0.7443851828575134, -1.0148757696151733, -0.5790814757347107, -1.6645854711532593], [2.487462043762207, 0.6747021079063416, -2.382648229598999, 2.3291563987731934, 1.4294042587280273, -1.6880180835723877, -2.6221439838409424, -3.1290292739868164]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 61 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 30: Astra

Evaluating side-view settings 40–43.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3073166608810425, 2.020779609680176, -2.3802506923675537, 0.941699743270874, 1.1365468502044678, -2.23870849609375, -1.8926565647125244, -2.8795156478881836], [0.039737168699502945, 1.2258363962173462, -1.0417490005493164, 0.04209792613983154, -0.3164792060852051, -1.5186723470687866, -0.4575168788433075, -1.2677868604660034], [-0.10564814507961273, 0.47240495681762695, -0.628372311592102, 0.2843185365200043, 0.4111865162849426, 0.28434643149375916, -0.8986520767211914, -1.690047025680542], [2.6617109775543213, 1.7232409715652466, -2.6371381282806396, 1.8721973896026611, 1.4090514183044434, -2.1178932189941406, -2.8258097171783447, -3.4395065307617188], [-1.902106523513794, -0.2865743935108185, -0.05106695741415024, -1.7774136066436768, -2.278496742248535, -0.7635360956192017, 0.45801427960395813, 0.925883412361145], [-2.7407145500183105, 0.33367085456848145, -0.48746657371520996, -2.0025408267974854, -2.7257449626922607, -1.939136266708374, 1.0296071767807007, 0.8725408315658569], [-1.5277422666549683, 0.05847785249352455, 0.5179638862609863, -1.163382887840271, -1.22555410861969, 0.35072243213653564, 0.5995773077011108, -0.7330679297447205], [2.9330310821533203, 1.1384531259536743, -2.2640581130981445, 2.1123874187469482, 1.1531522274017334, -1.35557222366333, -3.0979154109954834, -3.1088039875030518], [0.694701075553894, 2.081071376800537, -2.972557306289673, 0.6744162440299988, 1.3161218166351318, -2.8886637687683105, -1.7980254888534546, -2.4371700286865234], [-0.9162442684173584, 2.291348695755005, -2.546013832092285, -0.11584179848432541, 0.2218654751777649, -3.3288679122924805, -0.8955758810043335, -1.9847177267074585], [-0.15338164567947388, -2.481018304824829, 0.8431611657142639, -1.068482756614685, -1.9834333658218384, 2.7056427001953125, -1.41584312915802, 0.5384961366653442], [2.065920114517212, 0.5665647983551025, -1.5703449249267578, 1.7931452989578247, 0.9444647431373596, -0.5812915563583374, -2.6121296882629395, -2.436063766479492], [0.2556077241897583, 0.909511387348175, -0.7778630256652832, 0.33568552136421204, -0.15569616854190826, -0.9766980409622192, -0.3705386221408844, -1.5724867582321167], [0.04930015280842781, 0.5826156735420227, -0.6239587068557739, 0.1567128598690033, -0.28570255637168884, -0.752933144569397, -0.24492192268371582, -0.9172161221504211], [-0.6275579333305359, 0.9684862494468689, -1.418953537940979, 0.2630765438079834, 0.83045893907547, -0.9475579261779785, -0.413747638463974, -1.813651204109192], [2.700714588165283, 1.3363755941390991, -3.172581434249878, 2.4207637310028076, 2.0711216926574707, -2.622457265853882, -2.7540550231933594, -3.8142294883728027]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 60 of 90; tool time used 130 s of 3600 s]
~~~~

### Step 31: Astra

Continuing the fixed side-view bank.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.42347252368927, 2.0873947143554688, -2.460347890853882, 1.1175931692123413, 1.2105584144592285, -2.3241829872131348, -1.851944923400879, -3.2761120796203613], [0.7137500643730164, 1.465911626815796, -1.66023588180542, 0.7501187920570374, 0.5066823363304138, -1.8734095096588135, -0.8852381110191345, -2.0498573780059814], [-2.222670555114746, 0.3028390407562256, 0.757082998752594, -1.6160317659378052, -1.6076282262802124, 0.7291897535324097, 1.1907461881637573, -1.6530393362045288], [1.3567862510681152, 1.6255335807800293, -1.768737554550171, 1.0114123821258545, 0.6352231502532959, -1.84163236618042, -1.412664532661438, -2.500481128692627], [-1.8487924337387085, -0.11486248672008514, 0.12512394785881042, -1.4390041828155518, -1.9641480445861816, -0.6699712872505188, 0.6876351833343506, 0.47447291016578674], [-3.090879201889038, 0.04552694037556648, 0.04540020227432251, -2.1305928230285645, -2.8755245208740234, -1.4594475030899048, 1.4600651264190674, 0.8781708478927612], [0.020130068063735962, -2.2867648601531982, 0.7560789585113525, -0.8216058611869812, -1.780303716659546, 2.543531894683838, -1.45699942111969, 0.35856345295906067], [2.466247320175171, -0.0402582548558712, -1.058690071105957, 1.9219576120376587, 0.09152533859014511, 0.09752193838357925, -2.732423782348633, -2.2592227458953857], [0.7391237616539001, 2.0568337440490723, -2.862826347351074, 0.693649411201477, 1.488990068435669, -2.674206256866455, -1.9236319065093994, -2.6049420833587646], [-0.7814719080924988, 3.099264144897461, -3.4595234394073486, 0.39539629220962524, 0.8674771189689636, -4.358128070831299, -1.24065101146698, -3.0061891078948975], [1.7422274351119995, 0.4796372652053833, -0.8497517108917236, 1.362522006034851, 0.1107046976685524, -0.2170022428035736, -1.9784252643585205, -2.1459693908691406], [1.4774998426437378, 1.9402791261672974, -2.9424402713775635, 1.2540172338485718, 1.746253490447998, -2.5526010990142822, -2.3353922367095947, -2.93109393119812], [1.6552772521972656, 1.5140602588653564, -2.0667738914489746, 1.1040494441986084, 0.8774963021278381, -1.8620710372924805, -1.766538381576538, -2.48112154006958], [1.3113081455230713, 1.5935981273651123, -2.5273311138153076, 0.8868936896324158, 1.0014057159423828, -2.306920289993286, -1.6190239191055298, -2.0001585483551025], [0.006187573075294495, 0.9315369725227356, -0.9677903056144714, 0.4547915458679199, 0.5131837129592896, -0.6139142513275146, -0.6822994947433472, -1.9459296464920044], [3.0402517318725586, 1.5812137126922607, -3.001919984817505, 2.4167444705963135, 1.8104538917541504, -2.250260591506958, -3.2174794673919678, -3.863433599472046]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 59 of 90; tool time used 131 s of 3600 s]
~~~~

### Step 32: Astra

Evaluating side-view settings 48–51.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.506914496421814, 2.2246546745300293, -2.569345474243164, 1.0342439413070679, 1.3678562641143799, -2.2306954860687256, -2.271188974380493, -3.2085323333740234], [0.39993345737457275, 2.123046875, -2.1390583515167236, 0.38819220662117004, 0.343555212020874, -2.6174447536468506, -1.0562595129013062, -2.1626229286193848], [-0.04070889949798584, -0.3663252294063568, 0.3517041802406311, -0.32889068126678467, -0.6783978939056396, 1.6196459531784058, -0.8965412974357605, -1.0949851274490356], [2.687762498855591, 1.605739712715149, -2.2999215126037598, 1.867591381072998, 1.2621715068817139, -1.5231083631515503, -3.0714685916900635, -3.3839821815490723], [-1.428835391998291, -0.5039973258972168, 0.5402294993400574, -1.3262670040130615, -1.850844144821167, 0.12226539105176926, 0.34472593665122986, 0.3241885006427765], [-2.6591219902038574, -0.6069871783256531, 0.6205878257751465, -2.0132009983062744, -2.8352084159851074, -0.5318555235862732, 1.1977384090423584, 0.8832753896713257], [-0.9837024807929993, 0.3494156002998352, -0.27018436789512634, -0.30790701508522034, -0.40606069564819336, -0.2670366168022156, 0.2895749807357788, -0.842646598815918], [2.594836473464966, -0.013629846274852753, -1.0613964796066284, 1.9642587900161743, 0.10804937034845352, 0.24020150303840637, -2.915803909301758, -2.4418933391571045], [0.5321754217147827, 2.188375949859619, -2.881679058074951, 0.46991029381752014, 1.1705249547958374, -2.846811532974243, -1.8075987100601196, -2.4499714374542236], [-0.9549856185913086, 1.9223368167877197, -2.134315252304077, -0.46375787258148193, -0.19677051901817322, -2.9021825790405273, -0.7860480546951294, -1.498067021369934], [-0.5774816274642944, -3.0491456985473633, 1.1049582958221436, -1.838692545890808, -2.4688825607299805, 3.173584222793579, -1.4160807132720947, 1.0862239599227905], [1.4848883152008057, 1.8800790309906006, -2.557265043258667, 1.0285824537277222, 1.2905946969985962, -2.256007432937622, -2.0756280422210693, -2.5272462368011475], [1.2383060455322266, 1.5284337997436523, -2.111461639404297, 1.0442296266555786, 1.03985595703125, -1.9569987058639526, -1.4689016342163086, -2.670466423034668], [1.0472939014434814, 1.3688122034072876, -2.1624820232391357, 0.9892703294754028, 1.0454959869384766, -2.072680711746216, -1.2356665134429932, -2.262159824371338], [-1.4362210035324097, 0.45670124888420105, -0.29954463243484497, -0.6231334805488586, -0.2795989513397217, 0.09891166538000107, 0.4527740478515625, -1.2490719556808472], [1.8758424520492554, 0.8523038029670715, -1.8350204229354858, 1.8176839351654053, 1.0980772972106934, -1.5032902956008911, -1.8306736946105957, -2.771641492843628]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 58 of 90; tool time used 131 s of 3600 s]
~~~~

### Step 33: Astra

Continuing the fixed side-view evaluations.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9980707764625549, 1.7527629137039185, -1.881715178489685, 0.6376174092292786, 0.892372727394104, -1.6039879322052002, -1.7005637884140015, -2.4314377307891846], [-1.5572810173034668, 0.14730378985404968, 0.11038583517074585, -1.3024520874023438, -1.9873324632644653, -0.8063895106315613, 0.5946221947669983, 0.04214079678058624], [-1.5396836996078491, 0.10258901119232178, 0.6860480904579163, -1.2939038276672363, -1.2717323303222656, 0.8473968505859375, 0.5941160321235657, -1.2407346963882446], [1.7201887369155884, 1.1275620460510254, -1.4339827299118042, 1.102916955947876, 0.4080263674259186, -1.172407865524292, -1.821897029876709, -2.0767831802368164], [-2.102926254272461, -0.9976364374160767, 0.6201432943344116, -1.890870213508606, -2.7056210041046143, -0.005203694105148315, 0.7055680155754089, 1.169657826423645], [-3.35628342628479, -1.013124704360962, 0.8954451084136963, -2.6218419075012207, -3.6291654109954834, -0.4824920892715454, 1.5801864862442017, 1.3869706392288208], [-0.21148662269115448, -3.339252233505249, 1.2970765829086304, -1.6769548654556274, -2.733077049255371, 3.5276951789855957, -1.9281516075134277, 0.8464190363883972], [2.018479585647583, 0.10439781844615936, -0.8752023577690125, 1.2514077425003052, -0.0712055116891861, 0.13155895471572876, -2.341864824295044, -1.5084712505340576], [1.4961518049240112, 2.2717514038085938, -3.7320728302001953, 1.0618726015090942, 2.1137897968292236, -3.1027941703796387, -2.741818904876709, -3.1023638248443604], [-1.5419120788574219, 1.515874981880188, -1.4960979223251343, -0.92242830991745, -0.8057973980903625, -2.4633796215057373, -0.2983660101890564, -0.9844391942024231], [1.0218515396118164, 0.3640301823616028, -0.49212968349456787, 0.7379526495933533, -0.13420577347278595, -0.010035905987024307, -1.3293853998184204, -1.420471429824829], [1.911206603050232, 0.5399469137191772, -1.1764445304870605, 1.3072258234024048, 0.48034632205963135, -0.23887184262275696, -2.3207573890686035, -1.8281513452529907], [1.0819357633590698, 1.1990408897399902, -1.6597293615341187, 0.9986657500267029, 0.7747856974601746, -1.5649751424789429, -1.1811509132385254, -2.318061351776123], [0.756158173084259, 1.0259761810302734, -1.5866585969924927, 0.815112829208374, 0.6733890175819397, -1.5472785234451294, -0.8864030838012695, -1.8124336004257202], [-1.9121649265289307, 0.27265188097953796, 0.1500113159418106, -1.0682032108306885, -0.945042610168457, 0.2628915011882782, 0.982099711894989, -1.0576026439666748], [1.9576056003570557, 1.018527626991272, -2.2646305561065674, 1.96475088596344, 1.4102907180786133, -1.9748961925506592, -1.9014325141906738, -3.080066204071045]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 57 of 90; tool time used 131 s of 3600 s]
~~~~

### Step 34: Astra

Evaluating side-view settings 56–59.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7680385708808899, 2.2238824367523193, -2.0060136318206787, 0.694234311580658, 0.7212595343589783, -2.1190884113311768, -1.312497615814209, -3.186875581741333], [0.4069223701953888, 2.021815776824951, -1.797439694404602, 0.5542973875999451, 0.32875674962997437, -2.2153234481811523, -0.7497318983078003, -2.627208948135376], [-0.6189385652542114, 0.5233131051063538, -0.19908885657787323, -0.14979961514472961, -0.16865211725234985, 0.20875310897827148, -0.0784715935587883, -1.4984556436538696], [1.3835605382919312, 2.01572585105896, -2.1006412506103516, 1.041303277015686, 0.8950270414352417, -2.129856824874878, -1.6019957065582275, -3.062345027923584], [0.9411970973014832, 1.1012086868286133, -1.5295571088790894, 0.5233489274978638, 0.4530819058418274, -1.161514401435852, -1.5315052270889282, -1.3431438207626343], [1.3286408185958862, 1.6975985765457153, -2.4000775814056396, 0.9320382475852966, 1.0350539684295654, -2.16667103767395, -1.8138762712478638, -2.1306545734405518], [-0.8704129457473755, 0.487119197845459, -0.26662003993988037, -0.215534508228302, -0.3570890724658966, -0.3728500008583069, 0.21821770071983337, -1.0512621402740479], [2.2415270805358887, 0.5157579779624939, -1.3059883117675781, 1.534077763557434, 0.4337961673736572, -0.293489545583725, -2.5364108085632324, -1.9980006217956543], [-0.7756375074386597, 0.9935036301612854, -1.2010726928710938, -0.5162246227264404, -0.5018295049667358, -1.6814336776733398, -0.2813964784145355, -0.6536800861358643], [-1.936772346496582, 1.0711489915847778, -0.8899070024490356, -1.0558688640594482, -1.1023705005645752, -1.959778904914856, 0.25565847754478455, -0.5444426536560059], [-1.228154182434082, -3.816856861114502, 1.4839107990264893, -2.3782033920288086, -3.216566324234009, 3.361530065536499, -1.11496901512146, 1.7188140153884888], [0.6555726528167725, 1.5766493082046509, -1.8487235307693481, 0.6683183312416077, 0.5838848352432251, -2.1051158905029297, -1.2174710035324097, -1.9205148220062256], [0.8869405388832092, 1.0262956619262695, -1.0433224439620972, 0.6302313208580017, 0.07799690216779709, -1.0925369262695312, -0.8998587727546692, -1.788591980934143], [1.0204638242721558, 1.2649455070495605, -2.106081247329712, 0.8846787810325623, 1.0055192708969116, -1.903356909751892, -1.3443348407745361, -1.9454891681671143], [-0.41490375995635986, 0.9822558760643005, -1.5341341495513916, 0.40508487820625305, 1.0115658044815063, -0.9833699464797974, -0.6426094174385071, -1.9157582521438599], [3.2011353969573975, 1.858839750289917, -4.241720676422119, 2.6681172847747803, 2.788318634033203, -3.475264072418213, -3.4987447261810303, -4.512460708618164]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 56 of 90; tool time used 131 s of 3600 s]
~~~~

### Step 35: Astra

This is the final fixed side-view batch.

```execute
{"networks":["source"],"inputs":"/work/dog_profiles_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.823540449142456, 2.454819679260254, -2.084329128265381, 0.763566792011261, 0.7087365388870239, -2.2808406352996826, -1.440101146697998, -3.4714534282684326], [0.8359807133674622, 2.283647060394287, -2.1270899772644043, 0.8054839372634888, 0.6698749661445618, -2.412905693054199, -1.2376887798309326, -3.005485773086548], [-0.6813944578170776, 1.5220227241516113, -0.3775196671485901, -0.3067759573459625, -0.49456098675727844, -0.5297594666481018, -0.09488718956708908, -2.8068273067474365], [1.7917790412902832, 1.85271155834198, -1.873077630996704, 1.2689133882522583, 0.8622725009918213, -1.7210112810134888, -1.9951252937316895, -3.1165428161621094], [-1.9263951778411865, -0.058499790728092194, -0.27986061573028564, -1.5603631734848022, -2.0857110023498535, -1.0730162858963013, 0.6030689477920532, 0.8664449453353882], [-2.2567739486694336, 0.0673774927854538, -0.3100798726081848, -1.8446860313415527, -2.4923946857452393, -1.4099044799804688, 0.7153770327568054, 0.9233068823814392], [0.0949362963438034, -2.6099681854248047, 0.8524618744850159, -1.2985515594482422, -2.0985076427459717, 3.0575368404388428, -1.8834311962127686, 0.5437551736831665], [2.783715009689331, 0.8002472519874573, -1.9534502029418945, 2.099896192550659, 0.9083972573280334, -0.9678099751472473, -2.966475248336792, -2.8439228534698486], [0.7293627262115479, 2.2961812019348145, -3.2394988536834717, 0.6391286849975586, 1.4620033502578735, -3.1176323890686035, -2.015178680419922, -2.63925838470459], [-1.6105867624282837, 2.9954540729522705, -3.249143123626709, -0.2556387484073639, -0.011399151757359505, -4.522636890411377, -0.68989497423172, -2.344132661819458], [1.6336780786514282, 1.1800848245620728, -1.6339436769485474, 1.211086630821228, 0.7856640815734863, -1.165651559829712, -1.932084321975708, -2.2049386501312256], [1.7488672733306885, 2.314967155456543, -3.8052287101745605, 1.4879150390625, 2.2597270011901855, -3.3470728397369385, -2.735107898712158, -3.503878116607666], [0.824207603931427, 1.1107476949691772, -1.5045238733291626, 0.9254538416862488, 0.6021374464035034, -1.4938768148422241, -0.9551188349723816, -2.1935601234436035], [0.6884365677833557, 1.0360405445098877, -1.7656874656677246, 0.9442959427833557, 0.8633242249488831, -1.718507170677185, -0.9334002137184143, -1.959002137184143], [-2.132354259490967, -0.02641589567065239, 0.4570409059524536, -1.4093319177627563, -1.2171200513839722, 0.6880039572715759, 1.1118499040603638, -0.965665876865387], [1.8476256132125854, 0.8257332444190979, -2.2133095264434814, 1.9767544269561768, 1.4404563903808594, -1.8624471426010132, -1.877387523651123, -2.9676144123077393]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 55 of 90; tool time used 131 s of 3600 s]
~~~~

### Step 36: Astra

I’ll summarize all 256 side views alongside the completed portraits. These statistics describe only the synthetic probes; they do not establish performance on natural photographs.

```python
# WHY: Aggregate observed logits and probabilities from fixed probe banks, without fitting any model or answer.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=150)
A=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1,13)]).reshape(24,8,8)
B=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(13,29)]).reshape(64,4,8)
print("Portrait means, 24 per breed:\n",softmax(A,axis=-1).mean(axis=0))
print("Profile means; rows Basset, Beagle, Cocker, Setter:\n",softmax(B,axis=-1).mean(axis=0))
print("Profile mean logits:\n",B.mean(axis=0))
ids=[0,1,3,4]
print("Profile within-dog mean softmax:\n",softmax(B[:,:,ids],axis=-1).mean(axis=0))
for k in range(4):
    print("Profile framing/palette stratum",k,"mean probabilities:\n",softmax(B[k::4],axis=-1).mean(axis=0))
np.savez("/work/probe_observations_partial.npz",portrait_logits=A,profile_logits=B)
```

> **Reviewer note on this step (code): allowed.** Aggregates saved pass results.

**Test harness** (ran the program)

~~~~text
Portrait means, 24 per breed:
 [[0.176  0.3184 0.0081 0.1705 0.262  0.0065 0.0336 0.0249]
 [0.1815 0.3333 0.0053 0.1699 0.2644 0.0045 0.0265 0.0147]
 [0.0032 0.012  0.3265 0.0048 0.0019 0.1761 0.2333 0.2422]
 [0.08   0.1813 0.0966 0.1445 0.195  0.1445 0.1223 0.0357]
 [0.2055 0.3364 0.0013 0.1576 0.2899 0.0018 0.0048 0.0027]
 [0.1132 0.0919 0.1536 0.0789 0.054  0.273  0.1089 0.1265]
 [0.0458 0.0593 0.1529 0.0375 0.0204 0.1646 0.1104 0.4092]
 [0.0064 0.0376 0.2597 0.0123 0.0053 0.1053 0.3769 0.1964]]
Profile means; rows Basset, Beagle, Cocker, Setter:
 [[0.1607 0.3557 0.0434 0.1295 0.153  0.0329 0.0586 0.0662]
 [0.1108 0.4036 0.0507 0.11   0.1089 0.0269 0.1123 0.0768]
 [0.0859 0.1576 0.1142 0.0966 0.0933 0.2901 0.1138 0.0484]
 [0.3869 0.1794 0.0148 0.2359 0.1362 0.0302 0.0088 0.0078]]
Profile mean logits:
 [[ 0.4241  1.3158 -1.7524  0.2935  0.3491 -1.756  -1.2    -1.8224]
 [-0.399   1.2338 -1.4903 -0.1454 -0.2979 -1.9803 -0.5491 -1.2918]
 [-0.5433 -0.2932 -0.0303 -0.4938 -0.7409  0.6628 -0.4769 -0.9346]
 [ 2.0201  1.0818 -1.9478  1.5469  0.9239 -1.3779 -2.3186 -2.6572]]
Profile within-dog mean softmax:
 [[0.1965 0.4596 0.1655 0.1784]
 [0.1419 0.5765 0.1485 0.1331]
 [0.2733 0.3388 0.2114 0.1765]
 [0.4143 0.1912 0.2516 0.1429]]
Profile framing/palette stratum 0 mean probabilities:
 [[0.1657 0.4966 0.0084 0.1359 0.1645 0.0077 0.0171 0.0041]
 [0.1183 0.4677 0.0429 0.1233 0.1008 0.0213 0.091  0.0348]
 [0.0585 0.2037 0.1506 0.0795 0.0851 0.2467 0.1496 0.0262]
 [0.3613 0.2507 0.0166 0.2015 0.1224 0.0295 0.0113 0.0067]]
Profile framing/palette stratum 1 mean probabilities:
 [[0.0872 0.1735 0.1321 0.0711 0.0582 0.0905 0.1624 0.2251]
 [0.0581 0.2167 0.112  0.0572 0.0414 0.0518 0.2497 0.2132]
 [0.0519 0.0822 0.1589 0.0479 0.0348 0.4057 0.1373 0.0813]
 [0.5143 0.0818 0.0177 0.2482 0.0728 0.0538 0.0041 0.0072]]
Profile framing/palette stratum 2 mean probabilities:
 [[0.1305 0.4548 0.014  0.1085 0.2284 0.0132 0.0275 0.0231]
 [0.0382 0.6582 0.0232 0.0647 0.1052 0.0096 0.0684 0.0325]
 [0.1704 0.0844 0.0743 0.1245 0.0567 0.411  0.0186 0.0601]
 [0.2769 0.2728 0.0218 0.1934 0.1706 0.0326 0.0161 0.0158]]
Profile framing/palette stratum 3 mean probabilities:
 [[0.2595 0.2978 0.019  0.2026 0.1607 0.0205 0.0274 0.0124]
 [0.2286 0.272  0.0247 0.1946 0.1882 0.0249 0.0402 0.0268]
 [0.0629 0.2602 0.0731 0.1345 0.1966 0.0969 0.1499 0.026 ]
 [0.395  0.1123 0.0032 0.3003 0.1791 0.005  0.0036 0.0014]]

[passes left 22 of 50; replies left 54 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 37: Astra

I’ll now finish the original portrait bank, starting with settings 24 and 25.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5787124633789062, 2.342529535293579, -5.064776420593262, 1.805543303489685, 3.026029109954834, -4.400494575500488, -2.8519155979156494, -3.7309882640838623], [1.8197330236434937, 2.4906482696533203, -5.413466930389404, 1.8973931074142456, 3.2152822017669678, -4.697888374328613, -3.0903682708740234, -3.9654576778411865], [-2.0548062324523926, -2.2836663722991943, 1.9081753492355347, -2.152635097503662, -2.879190444946289, 1.7564356327056885, 0.6352514028549194, 0.5023481845855713], [0.6749403476715088, 0.7241794466972351, -2.242820978164673, 1.4791792631149292, 1.7035502195358276, -1.502239465713501, -1.6691220998764038, -2.3621177673339844], [1.2230483293533325, 2.0450663566589355, -3.658086061477661, 1.6097359657287598, 2.0798914432525635, -3.5708205699920654, -2.0077059268951416, -3.028435468673706], [1.2002314329147339, -0.444522887468338, -0.36939555406570435, 0.5954211950302124, -0.41884395480155945, 0.5572184324264526, -1.8309352397918701, -0.7927908897399902], [-1.4774137735366821, -2.0189008712768555, 0.6916678547859192, -1.7682489156723022, -2.4335622787475586, 1.202877402305603, -0.22354212403297424, 1.761880874633789], [-1.8210361003875732, 0.034987252205610275, 0.42841458320617676, -0.9577997326850891, -1.6089414358139038, -0.19973990321159363, 1.2122060060501099, -0.6332747340202332], [2.1116068363189697, 1.0786738395690918, -2.8273632526397705, 1.8063430786132812, 1.6109168529510498, -2.199073314666748, -2.372910261154175, -2.7600622177124023], [1.4145606756210327, 1.2969517707824707, -2.710308790206909, 1.0942320823669434, 1.228654384613037, -2.329658031463623, -1.6412192583084106, -1.851091742515564], [-3.7198379039764404, -4.554234981536865, 2.5916638374328613, -4.195591926574707, -4.851696014404297, 2.6581552028656006, 0.6077152490615845, 2.779383897781372], [-0.5315730571746826, 0.7693487405776978, -1.1803125143051147, 0.3956102132797241, 0.6540917754173279, -0.9318941235542297, -0.43284979462623596, -1.5353864431381226], [1.9422976970672607, 2.343224287033081, -4.290024280548096, 1.414628267288208, 2.165658950805664, -3.8381571769714355, -2.54911470413208, -3.051316976547241], [-1.7621365785598755, -4.258738040924072, 1.6710869073867798, -3.2636220455169678, -3.7202141284942627, 3.6657333374023438, -1.2672113180160522, 2.497859001159668], [-1.9387025833129883, -3.1576316356658936, 0.8537284135818481, -2.558204412460327, -3.1560800075531006, 2.018728256225586, -0.5821945667266846, 2.617753267288208], [-4.3635640144348145, -4.385429859161377, 2.9581453800201416, -4.5515217781066895, -5.237303733825684, 2.4113826751708984, 1.2934279441833496, 2.5066637992858887]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 53 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 38: Astra

Continuing the unchanged portrait bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.400118589401245, 2.3516225814819336, -4.874269008636475, 1.7163524627685547, 2.6448094844818115, -4.202240943908691, -3.03446888923645, -3.385010242462158], [1.6778640747070312, 2.166114330291748, -4.419619083404541, 1.2873034477233887, 1.9467005729675293, -4.003839015960693, -2.2969255447387695, -2.507347822189331], [-4.329023838043213, -3.3884470462799072, 2.468425989151001, -3.9979779720306396, -4.772707939147949, 1.4803401231765747, 1.7552300691604614, 2.3318092823028564], [0.04370276257395744, -1.3919934034347534, 0.03268790245056152, -0.7792648077011108, -1.0931518077850342, 1.4435040950775146, -1.5650612115859985, 0.6499284505844116], [0.4421505033969879, 2.4581618309020996, -4.096297264099121, 0.3433711528778076, 0.7565836310386658, -4.304947853088379, -1.9318206310272217, -1.9128915071487427], [0.033454712480306625, -2.763758897781372, 0.7547452449798584, -1.461601734161377, -2.1225125789642334, 3.2186715602874756, -2.010857105255127, 0.7796311378479004], [-0.8382024168968201, -1.3698281049728394, -0.39451879262924194, -1.3135230541229248, -1.673940896987915, 0.5019292235374451, -0.6132888197898865, 1.4098016023635864], [-3.8774094581604004, -1.8838425874710083, 1.2095752954483032, -3.0509302616119385, -4.00505256652832, 0.04404161125421524, 1.922738790512085, 1.968641757965088], [0.9106556177139282, 1.2635060548782349, -2.479936122894287, 1.0486969947814941, 1.2216581106185913, -2.3462979793548584, -1.2660295963287354, -1.8421202898025513], [0.12228260934352875, 0.8693856000900269, -1.577925205230713, 0.33209094405174255, 0.07925336807966232, -1.6950652599334717, -0.4877711236476898, -0.7591765522956848], [-2.002185583114624, -4.455385208129883, 2.3266525268554688, -3.3071770668029785, -4.049070835113525, 3.8087942600250244, -0.7334176301956177, 1.8700493574142456], [-0.21069787442684174, 0.6762641668319702, -1.3568743467330933, 0.5748846530914307, 0.9376043081283569, -0.7254858016967773, -0.7659447193145752, -1.706740379333496], [1.4401230812072754, 1.4516699314117432, -3.001145601272583, 1.3337205648422241, 1.620652437210083, -2.6437463760375977, -1.8758952617645264, -2.2913756370544434], [-2.7201476097106934, -1.0647478103637695, 1.9440871477127075, -2.4501168727874756, -2.9109647274017334, 1.496951937675476, 1.569002389907837, -0.8823614716529846], [-1.6852476596832275, -4.1964006423950195, 2.1203572750091553, -2.962777853012085, -3.7790136337280273, 3.6688344478607178, -0.8869439363479614, 1.7258318662643433], [-1.7964937686920166, -3.201982259750366, 2.046180486679077, -2.4949662685394287, -3.316319704055786, 2.6537539958953857, -0.07822445780038834, 0.9883726239204407]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 52 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 39: Astra

Evaluating portrait settings 28 and 29.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5598043203353882, 2.597212553024292, -5.17029333114624, 1.7558664083480835, 2.7983579635620117, -4.8274641036987305, -2.6546552181243896, -3.5750019550323486], [1.4144740104675293, 3.0713891983032227, -5.560097694396973, 1.6529442071914673, 2.7693512439727783, -5.359556674957275, -2.720019817352295, -3.6201159954071045], [-2.944486379623413, -2.8856217861175537, 1.6216293573379517, -2.851409673690796, -3.544159412384033, 1.3803869485855103, 0.8079581260681152, 2.114112615585327], [-0.6255794167518616, 1.435805082321167, -2.053917646408081, 0.33296817541122437, 1.3730430603027344, -1.4049402475357056, -0.9759804606437683, -2.3547022342681885], [2.00826358795166, 2.6130568981170654, -5.214931488037109, 1.7042847871780396, 2.9309651851654053, -4.639917850494385, -3.127981424331665, -3.784477949142456], [-0.14237834513187408, -0.45888829231262207, -0.3101428151130676, -0.11396131664514542, -0.9656452536582947, -0.12763947248458862, -0.6251841187477112, 0.14677220582962036], [-2.3080945014953613, -0.9626584053039551, -0.4387083053588867, -1.939368486404419, -2.691333532333374, -0.7284359931945801, 0.5664177536964417, 1.8915083408355713], [-1.8883891105651855, -0.7245669960975647, 0.05687449872493744, -0.8789504766464233, -1.8436452150344849, -0.5862820744514465, 0.9849366545677185, 0.7469485998153687], [1.390895962715149, 2.2982380390167236, -4.768345355987549, 1.2254974842071533, 2.0899438858032227, -4.24512243270874, -2.515054702758789, -2.5782418251037598], [1.0385135412216187, 2.143787384033203, -4.51004695892334, 0.9828143119812012, 1.712955117225647, -4.033451557159424, -2.2373533248901367, -2.1395792961120605], [-2.1370513439178467, -1.3888756036758423, 0.11481238901615143, -2.0683207511901855, -2.5878193378448486, 0.1499338448047638, 0.4962741434574127, 1.883258581161499], [1.234529972076416, 1.2848269939422607, -2.819356679916382, 1.0295292139053345, 1.6033210754394531, -2.21519136428833, -1.8742616176605225, -1.9915844202041626], [1.4498889446258545, 2.5160834789276123, -5.141201019287109, 1.048006534576416, 2.048375129699707, -4.450605392456055, -2.8243823051452637, -2.5738062858581543], [0.7650992274284363, 0.6954969763755798, -1.701865315437317, 0.5623067617416382, 0.6733459234237671, -1.1589152812957764, -1.2445359230041504, -1.0279853343963623], [-0.6526994109153748, -0.7307546734809875, -1.2182639837265015, -1.2357083559036255, -1.4127135276794434, -0.38452205061912537, -0.9677945971488953, 1.220580816268921], [-1.8456270694732666, -0.7188560366630554, -0.5052323937416077, -1.7263916730880737, -2.1530261039733887, -0.5168233513832092, 0.39746707677841187, 1.507748007774353]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 51 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 40: Astra

Continuing the fixed portrait evaluations.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9338603019714355, 1.2488991022109985, -3.0551843643188477, 1.6218833923339844, 1.7333592176437378, -2.6882612705230713, -1.9089341163635254, -2.7752578258514404], [1.9891600608825684, 1.6381258964538574, -3.4879701137542725, 1.640885591506958, 1.990804672241211, -3.1789653301239014, -2.0482559204101562, -3.1131250858306885], [-2.71872878074646, -1.172436237335205, 2.0032572746276855, -2.2828755378723145, -3.353245973587036, 0.9904931783676147, 1.701087474822998, -0.7165238857269287], [-3.3395090103149414, -0.6312406063079834, 1.8986685276031494, -2.7676548957824707, -3.168982982635498, 1.2730779647827148, 2.17498779296875, -1.271256685256958], [2.2984557151794434, 1.3241709470748901, -2.3018054962158203, 1.7700167894363403, 1.245733380317688, -1.8673559427261353, -2.3190934658050537, -3.0606229305267334], [-2.2722010612487793, -0.2759798467159271, 1.8125602006912231, -2.063565969467163, -3.0182361602783203, 1.1740087270736694, 1.2728796005249023, -2.178192377090454], [0.3850805163383484, 0.8412458300590515, -0.2906833291053772, 0.35936081409454346, -0.6350997686386108, -0.5858098268508911, -0.47819772362709045, -1.9168171882629395], [-2.9828269481658936, -0.197424054145813, 1.4194695949554443, -2.168098211288452, -3.2767810821533203, 0.11229056864976883, 2.132106304168701, -1.239095687866211], [1.191972017288208, 2.497354745864868, -4.485930919647217, 1.2982356548309326, 2.112532377243042, -4.264758586883545, -2.256854295730591, -2.8424999713897705], [0.3465964198112488, 2.4149670600891113, -3.895098924636841, 0.8494728207588196, 1.2947590351104736, -4.057117462158203, -1.506416916847229, -2.1137123107910156], [-3.2865257263183594, -3.8562681674957275, 2.025143623352051, -3.639914035797119, -4.200213432312012, 2.1784777641296387, 0.5183448195457458, 2.651695966720581], [1.3731305599212646, 1.359626293182373, -3.713676691055298, 2.1162662506103516, 2.6437714099884033, -2.9481849670410156, -2.5518558025360107, -3.4848694801330566], [2.2837295532226562, 2.7801411151885986, -5.736254692077637, 1.850001573562622, 3.3441381454467773, -4.849602699279785, -3.647681474685669, -4.151230335235596], [0.8622826933860779, 0.5397836565971375, -1.5532779693603516, 0.11923977732658386, 0.5904568433761597, -0.46118173003196716, -2.0553205013275146, -0.7386049628257751], [-3.227534294128418, -3.6165568828582764, 1.9052082300186157, -3.4838719367980957, -4.082289218902588, 1.9674137830734253, 0.5647010207176208, 2.584359884262085], [-3.6067020893096924, -3.4977662563323975, 2.188339948654175, -3.6271886825561523, -4.357849597930908, 1.7373695373535156, 1.0710753202438354, 2.3051679134368896]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 50 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 41: Astra

Evaluating portrait settings 32 and 33.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5924955606460571, 1.7652136087417603, -4.056386947631836, 1.5565693378448486, 2.287717342376709, -3.516542911529541, -2.285001039505005, -2.859307050704956], [1.0665478706359863, 1.4705859422683716, -3.0010640621185303, 1.0214135646820068, 1.2733253240585327, -2.7703897953033447, -1.4509083032608032, -1.8165762424468994], [-2.1591298580169678, -1.4420727491378784, 1.0922907590866089, -1.762563705444336, -2.7288599014282227, 0.48566576838493347, 1.0642259120941162, 0.926236093044281], [0.19066908955574036, 0.40155231952667236, -1.281880497932434, 0.9183095097541809, 0.8132337927818298, -0.877825915813446, -0.827812135219574, -1.4127322435379028], [0.2438993752002716, 2.0289318561553955, -3.104726552963257, 0.6155349016189575, 0.7218506336212158, -3.464942693710327, -1.0638017654418945, -1.7392966747283936], [0.5753461718559265, -0.02205595187842846, -0.990599513053894, 0.16110655665397644, -0.5564693212509155, -0.5198118090629578, -1.1349562406539917, -0.1460360288619995], [-1.8516197204589844, -1.9811406135559082, 0.4724024534225464, -1.9764204025268555, -2.7887232303619385, 0.7931503057479858, 0.1713232845067978, 2.0692503452301025], [-1.6971445083618164, 0.4869101643562317, -0.2921583950519562, -0.625170886516571, -1.5154392719268799, -1.1898131370544434, 1.2054945230484009, -0.40634796023368835], [1.356271743774414, 1.4235985279083252, -3.391420841217041, 1.451127052307129, 1.996544599533081, -2.932162284851074, -1.928037166595459, -2.5609917640686035], [1.2224979400634766, 1.5866128206253052, -3.5218663215637207, 1.300862431526184, 1.9478657245635986, -3.0925333499908447, -1.8685495853424072, -2.475337028503418], [-4.058435916900635, -2.6249680519104004, 2.616638422012329, -3.557196617126465, -4.5595703125, 1.29010808467865, 2.086984157562256, 1.0752569437026978], [-2.1988699436187744, -0.46828943490982056, 1.003189206123352, -2.1503329277038574, -1.6146965026855469, 1.9098440408706665, 0.7941909432411194, -1.109089732170105], [1.4338984489440918, 1.6978853940963745, -3.4738667011260986, 1.2518784999847412, 1.902607798576355, -3.0195934772491455, -2.075232982635498, -2.4920084476470947], [0.8140903115272522, -0.3619784116744995, 0.14376123249530792, 8.08611512184143e-05, -0.9775777459144592, 0.9142571091651917, -1.5249407291412354, -0.7818862795829773], [-2.1220598220825195, -2.149646520614624, 0.9947110414505005, -2.3273818492889404, -3.1594953536987305, 1.1200138330459595, 0.15677279233932495, 1.9265167713165283], [-3.4061808586120605, -1.3679656982421875, 1.9435535669326782, -2.7124295234680176, -3.7314276695251465, 0.6704040765762329, 2.202558994293213, 0.05839735269546509]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 49 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 42: Astra

Continuing the fixed portrait bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7768504619598389, 1.6965421438217163, -4.180300712585449, 1.275179147720337, 1.9030427932739258, -3.4397683143615723, -2.3003809452056885, -2.2785613536834717], [1.5435972213745117, 1.5200886726379395, -4.105134963989258, 0.8964112997055054, 1.4614781141281128, -3.2234625816345215, -2.2686781883239746, -1.7141555547714233], [-3.1698358058929443, -1.6108622550964355, 1.0139392614364624, -2.567308187484741, -3.440704345703125, 0.1513718068599701, 1.646283507347107, 1.6331846714019775], [-0.3959062099456787, -0.8416255712509155, -0.503967821598053, -0.8512188196182251, -0.9925469160079956, 0.30124911665916443, -0.895162045955658, 0.8520322442054749], [1.9620026350021362, 1.9864742755889893, -4.469621658325195, 1.315651774406433, 2.0803070068359375, -3.661715507507324, -2.6042933464050293, -2.542959213256836], [-0.9352795481681824, -1.661465048789978, 0.3076251149177551, -1.3774572610855103, -1.5794365406036377, 1.2494531869888306, -0.4995846450328827, 1.3760696649551392], [-0.36371737718582153, -0.5944070219993591, -1.2674669027328491, -0.8006898164749146, -1.0986309051513672, -0.5166277289390564, -0.7890069484710693, 0.8211610913276672], [-3.1097910404205322, -1.080986738204956, 0.8386994004249573, -2.510664463043213, -3.3646810054779053, -0.17889341711997986, 1.705649495124817, 1.3023815155029297], [1.3641225099563599, 0.5867089629173279, -1.7624387741088867, 1.0939323902130127, 0.7062832117080688, -1.2032887935638428, -1.5588499307632446, -1.4787662029266357], [0.8586412072181702, 0.8558508157730103, -2.031407117843628, 0.5795332789421082, 0.49828678369522095, -1.667306900024414, -1.212860107421875, -0.9739493131637573], [-3.633993148803711, -4.845146179199219, 2.739046573638916, -4.346945285797119, -4.870172500610352, 3.084763765335083, 0.41704443097114563, 2.7573418617248535], [0.3214239478111267, 0.6221619248390198, -1.4928523302078247, 0.7870484590530396, 1.0420094728469849, -0.8240810036659241, -1.146415114402771, -1.6295751333236694], [1.9096343517303467, 2.254279375076294, -4.450740337371826, 1.4913086891174316, 2.3938333988189697, -3.8688721656799316, -2.6925911903381348, -3.1872212886810303], [-1.6465237140655518, -1.0065840482711792, 1.13002610206604, -1.3688513040542603, -1.9285129308700562, 1.0674532651901245, 0.7958562970161438, -0.04372438043355942], [-3.0112404823303223, -4.474847793579102, 2.5235676765441895, -3.82900071144104, -4.44003438949585, 3.085500717163086, 0.11560789495706558, 2.3409321308135986], [-3.707919120788574, -4.3679986000061035, 2.8169896602630615, -4.186375617980957, -4.7538957595825195, 2.7335851192474365, 0.8282056450843811, 2.2460033893585205]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 48 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 43: Astra

Evaluating portrait settings 36 and 37.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3269227743148804, 2.1546685695648193, -4.699933052062988, 1.6816197633743286, 2.772225856781006, -4.158364772796631, -2.4828712940216064, -3.4229395389556885], [1.5818735361099243, 2.4827864170074463, -5.2167067527771, 1.7575637102127075, 3.022649049758911, -4.608521938323975, -2.8563785552978516, -3.7715935707092285], [-2.3687498569488525, -1.559973955154419, 1.7897377014160156, -2.0795931816101074, -2.735179901123047, 1.2156189680099487, 1.2618191242218018, 0.024594450369477272], [-2.398833751678467, -0.7497620582580566, 1.2270821332931519, -2.5063297748565674, -1.8933686017990112, 2.338301420211792, 0.8336716294288635, -1.0899336338043213], [1.1250065565109253, 1.3971742391586304, -2.632814645767212, 1.418045997619629, 1.419332504272461, -2.6050000190734863, -1.4983751773834229, -2.3342583179473877], [2.044511556625366, 0.7793711423873901, -1.426324486732483, 1.3878711462020874, 0.6327784657478333, -0.6699457764625549, -2.3195300102233887, -1.9620431661605835], [-1.8023945093154907, -1.7293195724487305, 1.0474036931991577, -1.7736866474151611, -2.7327914237976074, 0.844831109046936, 0.5206251740455627, 1.1481982469558716], [-2.3375961780548096, 0.25463971495628357, 0.5217949151992798, -1.3615245819091797, -2.130950689315796, -0.4401853382587433, 1.5966591835021973, -0.907632052898407], [-0.18479123711585999, 1.0399361848831177, -2.3473143577575684, 0.10451643168926239, -0.012640560045838356, -2.440129041671753, -0.6317411661148071, -0.5382623076438904], [1.1243302822113037, 1.5691403150558472, -3.2891411781311035, 1.0853586196899414, 1.3602021932601929, -3.0718557834625244, -1.5202611684799194, -1.907973051071167], [-2.5266804695129395, -2.1494343280792236, 1.0799614191055298, -2.4657797813415527, -3.3082363605499268, 0.8503906726837158, 0.8018853068351746, 1.9203593730926514], [0.7115042805671692, 0.5662238597869873, -1.0382672548294067, 0.7971742749214172, 0.38265755772590637, -0.8548147678375244, -0.9137218594551086, -1.2771750688552856], [2.3657126426696777, 2.325843572616577, -5.236231803894043, 1.7765445709228516, 3.006298542022705, -4.384270668029785, -3.1815073490142822, -3.6437342166900635], [0.4994019865989685, -0.028991755098104477, -0.21258185803890228, 0.4706031382083893, -0.49692851305007935, -0.011036895215511322, -0.5947393774986267, -0.7346543073654175], [-0.8353552222251892, -1.3298929929733276, -0.15499421954154968, -1.2044777870178223, -1.8506468534469604, 0.47016605734825134, -0.5064717531204224, 1.384955883026123], [-1.632789969444275, -0.4801664352416992, 0.428202748298645, -1.1351914405822754, -2.15999436378479, -0.1985776722431183, 1.0969595909118652, 0.27558472752571106]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 47 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 44: Astra

Continuing the fixed portrait evaluations.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1880202293395996, 1.9814200401306152, -4.279292583465576, 1.459734320640564, 2.0615427494049072, -3.5995211601257324, -2.5505292415618896, -2.6629981994628906], [0.8456560969352722, 1.6634299755096436, -3.5555851459503174, 0.7690382599830627, 0.9595941305160522, -3.384066104888916, -1.4755463600158691, -1.4533758163452148], [-5.577584743499756, -4.121046543121338, 3.343435287475586, -4.982218265533447, -6.030932426452637, 1.711287498474121, 2.4886231422424316, 2.538581132888794], [-0.9699895977973938, -0.04100474342703819, -0.3125763535499573, 0.02069135755300522, -0.8484363555908203, -0.8954436779022217, 0.49792802333831787, -0.22346200048923492], [1.5281916856765747, 2.4765467643737793, -4.460190296173096, 0.9501541256904602, 1.5671101808547974, -4.020753860473633, -2.6017661094665527, -2.479133367538452], [-2.1351511478424072, -3.0248286724090576, 1.831688642501831, -2.5641705989837646, -3.2706644535064697, 2.2327325344085693, 0.01878378540277481, 1.4580707550048828], [-0.598137378692627, -0.6785736083984375, -0.7737421989440918, -0.8356267213821411, -1.4066051244735718, -0.3109132945537567, -0.46637657284736633, 0.9631744027137756], [-6.469064712524414, -3.572279691696167, 3.1792240142822266, -5.320971488952637, -6.638665199279785, 0.9484115839004517, 3.3708689212799072, 2.537139654159546], [-0.03490264713764191, 1.3398195505142212, -2.2272231578826904, 0.5706484913825989, 0.5373660922050476, -2.4380669593811035, -0.42098161578178406, -1.2959542274475098], [0.8680086135864258, 1.2933733463287354, -2.762847661972046, 1.175560712814331, 1.3650039434432983, -2.6509017944335938, -1.1802040338516235, -2.081739664077759], [-2.521475315093994, -1.326210379600525, 1.786487340927124, -2.136914014816284, -3.0263805389404297, 1.0330307483673096, 1.5210925340652466, -0.2045721411705017], [-0.3015250861644745, 0.9353446960449219, -2.055363178253174, 0.6679229736328125, 1.3393484354019165, -1.4890050888061523, -0.7929508686065674, -1.877909779548645], [1.2929396629333496, 1.4455595016479492, -3.133362054824829, 1.418635368347168, 1.7587807178497314, -2.896195650100708, -1.6175196170806885, -2.477888345718384], [-0.3294425308704376, 0.005718279629945755, 0.11873883008956909, -0.33434367179870605, -1.1242313385009766, -0.06331844627857208, -0.13074779510498047, -0.4084121584892273], [-2.264711618423462, -1.003027319908142, 1.418768048286438, -1.7300658226013184, -2.7494280338287354, 0.6393896341323853, 1.479250431060791, -0.18239620327949524], [-3.2845258712768555, -1.0386358499526978, 1.8828357458114624, -2.5742380619049072, -3.451723575592041, 0.7441020607948303, 2.2323625087738037, -0.4398261606693268]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 46 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 45: Astra

Evaluating portrait settings 40 and 41.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1770961284637451, 2.258972406387329, -4.392695426940918, 1.5163230895996094, 2.209089756011963, -4.2431745529174805, -2.0250580310821533, -2.9100496768951416], [1.0984878540039062, 2.5688464641571045, -4.604508876800537, 1.3576799631118774, 2.0919172763824463, -4.541749477386475, -2.0441410541534424, -2.8374507427215576], [-4.216995716094971, -4.265787601470947, 2.6633174419403076, -4.291079044342041, -5.091953754425049, 2.1370275020599365, 1.2191195487976074, 2.7189362049102783], [0.569402813911438, -0.1588827222585678, -0.8843370676040649, 0.9744111895561218, 0.4630327820777893, 0.014404259622097015, -1.3007597923278809, -1.2554731369018555], [1.2201027870178223, 2.6774137020111084, -4.603322505950928, 1.331731915473938, 2.0955007076263428, -4.5784196853637695, -2.2339112758636475, -3.0068812370300293], [0.37717723846435547, -0.5919501185417175, -0.5373017191886902, 0.06265150755643845, -0.8826830387115479, 0.0585673525929451, -1.1442874670028687, 0.035801999270915985], [-2.8708853721618652, -1.8302334547042847, 0.06021372973918915, -2.71795654296875, -3.5656685829162598, -0.015462875366210938, 0.6107738614082336, 2.689887762069702], [-4.550360202789307, -3.4388952255249023, 2.570763111114502, -4.080014228820801, -5.101489543914795, 1.3581618070602417, 1.9405864477157593, 2.2836990356445312], [1.1811176538467407, 2.966463804244995, -5.148941993713379, 1.4209907054901123, 2.4103806018829346, -4.984683990478516, -2.51981520652771, -3.193413257598877], [1.0826921463012695, 2.8328874111175537, -4.934290409088135, 1.158448576927185, 2.054215669631958, -4.76158332824707, -2.442138910293579, -2.8020052909851074], [-4.518828868865967, -3.5922749042510986, 2.323312997817993, -4.229093551635742, -5.00188684463501, 1.4388867616653442, 1.6130338907241821, 2.8442435264587402], [-0.5776264667510986, 1.4980884790420532, -2.319807529449463, 0.7142274975776672, 1.1818488836288452, -2.3543968200683594, -0.6903815269470215, -2.0644924640655518], [0.9852883219718933, 3.1782610416412354, -5.2240309715271, 1.0031484365463257, 1.9843487739562988, -5.147353172302246, -2.6709766387939453, -3.067701816558838], [0.5441017746925354, -0.3510177433490753, -0.7713611721992493, -0.44066137075424194, -0.20590278506278992, 0.6369096040725708, -1.9529364109039307, 0.04608117789030075], [-2.4437572956085205, -2.177706241607666, 0.22741441428661346, -2.6556756496429443, -3.1698734760284424, 0.7162714004516602, 0.11530906707048416, 2.7095205783843994], [-4.514749050140381, -3.247720241546631, 2.1898722648620605, -4.063831329345703, -4.969088077545166, 1.1087493896484375, 1.8266527652740479, 2.648792028427124]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 45 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 46: Astra

Continuing the fixed portrait bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.93803870677948, 1.3736789226531982, -3.2218122482299805, 1.5521223545074463, 1.854162335395813, -2.736938953399658, -2.1638495922088623, -2.735687494277954], [0.9409672021865845, 1.310558557510376, -2.7195980548858643, 0.8673734664916992, 0.9780557751655579, -2.5495564937591553, -1.221758246421814, -1.5887165069580078], [-3.2537801265716553, -1.6341146230697632, 2.1360177993774414, -2.6377294063568115, -3.7542309761047363, 0.9053053259849548, 2.0297136306762695, 0.07432014495134354], [-0.5714476108551025, -1.5466102361679077, 1.2930552959442139, -0.9913808703422546, -1.9517723321914673, 1.9066684246063232, -0.5691393613815308, -0.24600520730018616], [1.9986717700958252, 1.0814493894577026, -2.007687568664551, 1.5347683429718018, 1.0559474229812622, -1.4834016561508179, -2.1730151176452637, -2.499680280685425], [-1.7044177055358887, -2.1386871337890625, 1.8469231128692627, -2.0619356632232666, -2.732269048690796, 2.254976511001587, 0.2551354467868805, 0.06358551234006882], [-1.0293803215026855, -0.3695043921470642, 0.18354962766170502, -0.8301653265953064, -1.8333609104156494, -0.29327163100242615, 0.4367597699165344, 0.22510595619678497], [-2.829974412918091, -0.733389675617218, 1.5672099590301514, -2.1895153522491455, -3.1901118755340576, 0.4137652516365051, 1.9723763465881348, -0.5462599992752075], [-0.38873910903930664, 1.8860124349594116, -2.8794476985931396, 0.427329957485199, 0.38325369358062744, -3.405078649520874, -0.5570507049560547, -1.1935160160064697], [-2.2533888816833496, 1.4796795845031738, -2.0373504161834717, -0.8777238130569458, -1.2903828620910645, -3.2723305225372314, 0.6293225884437561, 0.011933976784348488], [-4.2416205406188965, -5.127993583679199, 2.7311851978302, -4.789251327514648, -5.2614850997924805, 2.9529154300689697, 0.6169440150260925, 3.4058656692504883], [0.47745415568351746, 1.09684157371521, -2.613860607147217, 1.3960936069488525, 1.773581624031067, -2.225545644760132, -1.480194330215454, -2.3576202392578125], [0.3379545211791992, 2.4659430980682373, -3.970590591430664, 0.5939590334892273, 1.0475330352783203, -4.254602909088135, -1.6296237707138062, -2.025062322616577], [-2.375318765640259, -0.8406618237495422, 0.8038556575775146, -1.400313138961792, -2.2370119094848633, -0.0710659846663475, 1.3485913276672363, 0.5282315015792847], [-3.9372098445892334, -4.818268775939941, 2.498361825942993, -4.437874794006348, -4.951823711395264, 2.7643415927886963, 0.5342928767204285, 3.262511730194092], [-4.997410297393799, -5.594766616821289, 3.3061482906341553, -5.469018936157227, -5.964024543762207, 3.161747455596924, 1.0517642498016357, 3.5018112659454346]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 44 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 47: Astra

Evaluating portrait settings 44 and 45.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2768360376358032, 1.9707951545715332, -4.3518900871276855, 1.282309651374817, 2.093902349472046, -3.825507164001465, -2.172031879425049, -2.502951145172119], [1.4130339622497559, 1.9818055629730225, -4.389120101928711, 1.2762424945831299, 2.059185028076172, -3.8369314670562744, -2.251857042312622, -2.486663341522217], [-3.3561720848083496, -1.2700515985488892, 0.8699017763137817, -2.520480155944824, -3.4561781883239746, -0.13453984260559082, 1.9039298295974731, 1.4754116535186768], [-2.027637481689453, -0.072045236825943, 0.452073872089386, -1.7103065252304077, -1.0926268100738525, 1.2027724981307983, 0.7910205721855164, -1.051119089126587], [0.9333349466323853, 2.2783708572387695, -4.014219284057617, 1.0918010473251343, 1.6841727495193481, -3.9320433139801025, -1.8669432401657104, -2.455108404159546], [0.06173740699887276, -0.5518080592155457, -0.9130930304527283, -0.4805600643157959, -0.9931156039237976, -0.22122058272361755, -1.1341073513031006, 0.5384506583213806], [-0.9578360915184021, -0.4137553572654724, -0.87104332447052, -1.03019380569458, -1.5149915218353271, -0.7272132635116577, -0.060540132224559784, 1.0249372720718384], [-2.6907238960266113, 0.17608629167079926, 0.0731382668018341, -1.4161142110824585, -2.2492523193359375, -0.9960985779762268, 1.7869772911071777, 0.06497784703969955], [2.0682806968688965, 1.7204521894454956, -4.258922100067139, 1.8800089359283447, 2.658176898956299, -3.5890042781829834, -2.7572457790374756, -3.4770898818969727], [1.806580662727356, 1.4353291988372803, -3.5085859298706055, 1.6186292171478271, 2.1334259510040283, -2.9898529052734375, -2.234642505645752, -2.9140899181365967], [-3.480050563812256, -1.5471962690353394, 1.9976176023483276, -2.744157314300537, -3.7731192111968994, 0.6949028968811035, 2.1269688606262207, 0.36378586292266846], [0.269257515668869, 1.0237022638320923, -2.312446355819702, 1.1069542169570923, 1.597908616065979, -1.8922772407531738, -1.1600497961044312, -2.154984712600708], [2.510375499725342, 2.14662766456604, -4.895791530609131, 2.1809418201446533, 3.1253952980041504, -4.109407901763916, -3.3722903728485107, -4.145645618438721], [-0.4013340175151825, 0.04989117756485939, -0.3071001172065735, 0.23633846640586853, -0.09703654795885086, 0.06893200427293777, -0.11481489986181259, -0.910190224647522], [0.04750825837254524, -0.511798620223999, -0.04195158928632736, -0.2182207703590393, -1.0072747468948364, 0.2462705671787262, -0.6030145287513733, 0.05075788497924805], [-3.1426873207092285, -0.9506269097328186, 1.7811061143875122, -2.417356491088867, -3.3587300777435303, 0.6039121747016907, 2.1378419399261475, -0.45499828457832336]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 43 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 48: Astra

Continuing the fixed portrait evaluations.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.2714030742645264, 2.092874765396118, -4.493927955627441, 1.5223722457885742, 2.486625909805298, -3.654749870300293, -2.9436566829681396, -3.1160078048706055], [1.610376000404358, 1.9590617418289185, -4.060115337371826, 1.1963882446289062, 1.9540467262268066, -3.494497776031494, -2.3033206462860107, -2.455406904220581], [-3.8820531368255615, -1.7961877584457397, 1.799444317817688, -3.0333292484283447, -3.9863274097442627, 0.38927727937698364, 2.127112865447998, 1.298352837562561], [0.1454090178012848, 1.1516292095184326, -1.936501145362854, 0.7455162405967712, 1.0077563524246216, -1.87325119972229, -0.861685574054718, -1.8211398124694824], [3.0067412853240967, 3.1036107540130615, -5.9163498878479, 1.9548684358596802, 3.497323989868164, -4.6789984703063965, -4.364223003387451, -4.6384596824646], [-1.5249046087265015, -0.8642319440841675, 1.0678935050964355, -1.5366439819335938, -1.9807085990905762, 0.9025245308876038, 0.3743266463279724, 0.06585485488176346], [0.6275320053100586, 0.39897677302360535, -1.8710392713546753, 0.19026422500610352, 0.09293446689844131, -1.254088282585144, -1.2036672830581665, -0.4356984496116638], [-3.6251943111419678, -0.8188183903694153, 0.977892279624939, -2.4451470375061035, -3.3949081897735596, -0.5407602787017822, 2.12493896484375, 0.9181074500083923], [0.36222854256629944, 1.6215378046035767, -3.0301434993743896, 0.8020889759063721, 1.062106966972351, -3.0068750381469727, -1.028587818145752, -1.637268304824829], [0.029885325580835342, 1.4490535259246826, -2.6168527603149414, 0.5869784951210022, 0.6607841849327087, -2.6982624530792236, -0.6392736434936523, -1.271981954574585], [-2.6105682849884033, -1.965050220489502, 1.7422609329223633, -2.3066325187683105, -3.187708854675293, 1.1016560792922974, 1.2996362447738647, 0.8110358119010925], [-0.5847042202949524, 0.8505870699882507, -1.7589610815048218, 0.42856094241142273, 0.9848260283470154, -1.3442153930664062, -0.4491771161556244, -1.53280770778656], [2.02630615234375, 1.9860944747924805, -4.687524795532227, 1.770707607269287, 2.8495945930480957, -3.9338884353637695, -2.880840539932251, -3.537297010421753], [-1.8886375427246094, -2.0168237686157227, 1.0407952070236206, -1.9249024391174316, -2.830432891845703, 1.0455985069274902, 0.4346294105052948, 1.5635262727737427], [-2.92549991607666, -1.960213303565979, 1.8566455841064453, -2.5287725925445557, -3.4060301780700684, 1.0350590944290161, 1.5337523221969604, 0.8287765383720398], [-2.014221668243408, -0.5179891586303711, 0.6915885806083679, -1.2571104764938354, -2.229292154312134, -0.028076134622097015, 1.4342856407165527, 0.07577436417341232]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 42 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 49: Astra

Evaluating portrait settings 48 and 49.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4143545627593994, 1.9796040058135986, -4.824119567871094, 2.0512452125549316, 3.0058491230010986, -4.007996082305908, -3.235125780105591, -3.902071952819824], [2.0729517936706543, 1.9877066612243652, -4.452528476715088, 1.740281343460083, 2.684486150741577, -3.7774276733398438, -2.816155433654785, -3.4722697734832764], [-2.442732572555542, -1.2933586835861206, 1.5412875413894653, -1.996084213256836, -2.7703824043273926, 0.7713744044303894, 1.4476782083511353, 0.16993361711502075], [0.39794865250587463, 0.91326904296875, -2.2917046546936035, 1.2740318775177002, 1.7255173921585083, -1.6848064661026, -1.3802992105484009, -2.342231512069702], [1.9222866296768188, 2.0096046924591064, -3.9361109733581543, 1.717128872871399, 2.32426118850708, -3.4669785499572754, -2.6177642345428467, -3.275336980819702], [0.2998075485229492, -1.0316319465637207, -0.03885399550199509, -0.30966973304748535, -1.165700912475586, 0.7388965487480164, -1.367785930633545, 0.24045586585998535], [-0.27437618374824524, -0.5703549385070801, -0.27031469345092773, -0.5255458950996399, -1.2057315111160278, -0.01700887829065323, -0.4547552168369293, 0.4761500656604767], [-2.6601147651672363, -0.16130056977272034, 0.8879700303077698, -1.6365838050842285, -2.411020517349243, -0.08138175308704376, 1.8934905529022217, -0.5516718029975891], [0.8912212252616882, 2.0007848739624023, -4.063871383666992, 1.129489541053772, 1.6755894422531128, -3.8271968364715576, -1.7052561044692993, -2.176215887069702], [0.2082885205745697, 1.5751640796661377, -3.2435364723205566, 0.4999130666255951, 0.6510007977485657, -3.197443723678589, -1.054640531539917, -1.1965707540512085], [-2.930140495300293, -1.2068071365356445, 1.0977751016616821, -2.3279600143432617, -3.2771522998809814, 0.1708255410194397, 1.6691290140151978, 1.047382116317749], [-2.109567403793335, 0.1736941933631897, 0.27836012840270996, -1.4336012601852417, -1.0590900182724, 0.5892510414123535, 0.9966775178909302, -1.0493738651275635], [1.1647785902023315, 2.4219422340393066, -4.713108539581299, 1.1171561479568481, 1.9006283283233643, -4.36386251449585, -2.2507729530334473, -2.5086238384246826], [-0.05180135741829872, 0.2534914016723633, -1.2197340726852417, -0.4053841829299927, -0.611894428730011, -0.8518160581588745, -0.8522405028343201, 0.01225929893553257], [-0.6055209040641785, -0.6423817276954651, -0.829970121383667, -0.9167669415473938, -1.3838703632354736, -0.3621028661727905, -0.47910305857658386, 0.9992257952690125], [-3.051739454269409, -0.775227427482605, 0.8753267526626587, -2.219289779663086, -3.1709823608398438, -0.1449078917503357, 1.8773118257522583, 0.807875394821167]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 41 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 50: Astra

Continuing the fixed portrait bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.516556739807129, 1.6720483303070068, -3.8095815181732178, 1.7689238786697388, 2.0069658756256104, -3.1061313152313232, -2.7336249351501465, -3.0459935665130615], [2.117744207382202, 1.5835909843444824, -3.713977813720703, 1.5838336944580078, 1.8775697946548462, -3.1786305904388428, -2.2919564247131348, -2.7176082134246826], [-6.184593677520752, -4.807382106781006, 3.9223291873931885, -5.649901390075684, -6.783777236938477, 2.1558644771575928, 2.6953437328338623, 2.711014986038208], [-0.7323147058486938, -3.701058864593506, 1.3934156894683838, -2.260284185409546, -3.0550551414489746, 3.637364387512207, -1.8217341899871826, 1.525794267654419], [1.6756155490875244, 1.873010277748108, -3.387207508087158, 1.0569725036621094, 1.3165630102157593, -2.965569019317627, -2.1507303714752197, -2.168356418609619], [-0.888778805732727, -4.345106601715088, 1.755027413368225, -2.8273279666900635, -3.5405397415161133, 4.539083957672119, -1.968576192855835, 1.5711891651153564], [-1.4207098484039307, -2.3804566860198975, 0.3004080057144165, -1.9833216667175293, -2.5961556434631348, 1.3726238012313843, -0.5994125604629517, 2.1845362186431885], [-6.4191460609436035, -4.423905849456787, 3.8848111629486084, -5.663613319396973, -6.86657190322876, 1.838249683380127, 3.045250415802002, 2.5075762271881104], [1.5505175590515137, 1.415578842163086, -2.9027178287506104, 1.366377592086792, 1.5673280954360962, -2.661339282989502, -1.654012680053711, -2.618765115737915], [0.837687075138092, 1.2400425672531128, -2.0665876865386963, 0.8911586403846741, 0.6615467667579651, -2.1651813983917236, -0.8064117431640625, -1.849946141242981], [-2.700678825378418, -1.2800194025039673, 2.130251884460449, -2.3896067142486572, -3.426591396331787, 1.232919692993164, 1.6371269226074219, -0.7876418232917786], [-2.044104814529419, 0.030484933406114578, 0.6455469131469727, -1.4179682731628418, -1.3887020349502563, 0.7936116456985474, 1.1441502571105957, -1.185896635055542], [1.9620879888534546, 1.906175136566162, -3.3070640563964844, 1.60085928440094, 1.9260897636413574, -2.9498050212860107, -2.3031303882598877, -3.326587200164795], [-3.30379056930542, -1.0025036334991455, 2.1521518230438232, -2.9517440795898438, -3.3092973232269287, 1.6665685176849365, 2.0710031986236572, -1.2123427391052246], [-2.512625217437744, -1.0974825620651245, 2.06390643119812, -2.2404823303222656, -3.2848708629608154, 1.2487554550170898, 1.4929370880126953, -1.077478051185608], [-3.1771457195281982, -0.952104389667511, 2.1047582626342773, -2.619971513748169, -3.6568045616149902, 0.9878923892974854, 2.155444860458374, -1.0766973495483398]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 40 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 51: Astra

Evaluating portrait settings 52 and 53.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3741250038146973, 1.6716718673706055, -3.733182668685913, 1.3534843921661377, 1.9834563732147217, -3.3065621852874756, -1.9246041774749756, -2.5046277046203613], [1.5151655673980713, 1.860487699508667, -4.148169040679932, 1.4464560747146606, 2.2265360355377197, -3.6431641578674316, -2.1668081283569336, -2.7569994926452637], [-2.7654311656951904, -0.262144535779953, 0.5058509111404419, -1.7086163759231567, -2.672346830368042, -0.696884274482727, 1.7529218196868896, 0.3714364469051361], [-2.5867795944213867, -0.11958932876586914, 0.8465226292610168, -1.9048354625701904, -1.7769927978515625, 0.887287437915802, 1.472151517868042, -1.010731816291809], [1.6307547092437744, 2.419830560684204, -4.72211217880249, 1.6250911951065063, 2.6569621562957764, -4.283677577972412, -2.612513303756714, -3.531247854232788], [-0.08826911449432373, -0.10180441290140152, -0.9695335030555725, -0.2768048942089081, -0.8828513622283936, -0.7746290564537048, -0.605391800403595, 0.288258820772171], [-0.44475308060646057, 0.028864096850156784, -1.0324634313583374, -0.5495972037315369, -0.9728181958198547, -0.9500818848609924, -0.29051944613456726, 0.42790675163269043], [-2.4874887466430664, 0.5035327076911926, 0.007757760584354401, -1.1779248714447021, -2.0798346996307373, -1.1290075778961182, 1.6919286251068115, -0.4853901267051697], [-0.11068011820316315, 1.8256404399871826, -2.7654850482940674, 0.642819881439209, 0.5124078989028931, -3.3371896743774414, -0.5141151547431946, -1.3669652938842773], [-0.022268304601311684, 2.166067123413086, -3.400865316390991, 0.7065004110336304, 0.783717930316925, -3.924818277359009, -0.8308209776878357, -1.6360173225402832], [-5.445550918579102, -4.967916488647461, 3.608954429626465, -5.302438735961914, -6.1317596435546875, 2.520143747329712, 1.9228131771087646, 2.8172059059143066], [0.30252495408058167, -1.0868700742721558, 0.1401216834783554, 0.12053438276052475, -0.7599902749061584, 1.121862769126892, -1.2269295454025269, -0.18644791841506958], [0.9781985878944397, 2.4530956745147705, -4.229256629943848, 0.9156991839408875, 1.5329413414001465, -4.151223659515381, -2.033041000366211, -2.374311923980713], [-0.46822434663772583, -3.3619096279144287, 1.355480670928955, -1.6597986221313477, -2.7523305416107178, 3.4120354652404785, -1.567337989807129, 0.9368212819099426], [-2.2239956855773926, -2.6803839206695557, 0.8140170574188232, -2.433340072631836, -3.1047093868255615, 1.4158992767333984, 0.038607560098171234, 2.480592966079712], [-5.899159908294678, -4.400766849517822, 3.594177007675171, -5.268281936645508, -6.308384895324707, 1.91380774974823, 2.572389841079712, 2.61730694770813]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 39 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 52: Astra

Continuing the fixed portrait evaluations.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6188417673110962, 1.6277165412902832, -3.75685453414917, 1.502776861190796, 2.1259589195251465, -3.3051559925079346, -2.028325319290161, -2.721675157546997], [1.2600237131118774, 1.404464840888977, -3.105574607849121, 1.2562750577926636, 1.5555936098098755, -2.860442876815796, -1.462162733078003, -2.209005832672119], [-3.5395631790161133, -1.0000373125076294, 1.9552854299545288, -2.6650049686431885, -3.7348039150238037, 0.5260007977485657, 2.3983888626098633, -0.41131335496902466], [-3.0315520763397217, -0.48031532764434814, 1.5107887983322144, -2.4382424354553223, -2.5664408206939697, 1.1627615690231323, 1.8733556270599365, -1.0402530431747437], [1.902838945388794, 1.7931334972381592, -3.3843884468078613, 1.5851595401763916, 2.030003309249878, -2.915963649749756, -2.3907899856567383, -3.1220319271087646], [-2.3993422985076904, -0.4228566586971283, 1.7247602939605713, -2.1394388675689697, -2.8750598430633545, 1.1395074129104614, 1.4080582857131958, -1.6398847103118896], [-0.7741488814353943, 0.41484448313713074, -0.5272493958473206, -0.5846171975135803, -1.3068437576293945, -1.073865532875061, 0.25754669308662415, -0.17179863154888153], [-3.7943437099456787, -0.5152106285095215, 1.480761170387268, -2.5066773891448975, -3.645426034927368, -0.10483036190271378, 2.715289831161499, -0.3727230727672577], [0.8205960392951965, 1.3809683322906494, -2.7125723361968994, 0.9448296427726746, 1.0002470016479492, -2.6400725841522217, -1.167917013168335, -1.5801879167556763], [0.1765296310186386, 1.556365966796875, -2.618908166885376, 0.565126359462738, 0.47437459230422974, -2.8959317207336426, -0.7319937348365784, -1.223831295967102], [-2.532747745513916, -4.1283488273620605, 1.8729180097579956, -3.211639404296875, -3.9711532592773438, 2.6826651096343994, -0.20643320679664612, 2.5876965522766113], [0.8119658827781677, 0.7065775394439697, -2.3931734561920166, 1.6529550552368164, 1.7429673671722412, -1.7148950099945068, -1.7367053031921387, -2.4384896755218506], [2.104036569595337, 2.3080711364746094, -4.944855213165283, 1.684309720993042, 2.7749409675598145, -4.256092548370361, -2.9524972438812256, -3.469118356704712], [-1.1848475933074951, -2.8966846466064453, 0.986794114112854, -1.8926936388015747, -2.7365472316741943, 2.297348737716675, -1.0578551292419434, 1.839250922203064], [-2.3499503135681152, -4.134410381317139, 1.8946386575698853, -3.120028257369995, -3.917294979095459, 2.8040714263916016, -0.3189738690853119, 2.4470388889312744], [-3.0521140098571777, -3.772642135620117, 2.1100189685821533, -3.4150869846343994, -4.08137845993042, 2.2255799770355225, 0.5048642158508301, 2.293757200241089]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 38 of 90; tool time used 132 s of 3600 s]
~~~~

### Step 53: Astra

Evaluating portrait settings 56 and 57.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.1831224113702774, 3.387108087539673, -5.417801380157471, 1.3088747262954712, 2.324728012084961, -5.570567607879639, -2.0994014739990234, -3.2653098106384277], [1.1133092641830444, 3.4242210388183594, -6.043694019317627, 1.6696443557739258, 3.032963991165161, -5.806664943695068, -2.9206619262695312, -3.9128026962280273], [-2.315143346786499, -2.8634822368621826, 1.3012371063232422, -2.54371976852417, -3.0759072303771973, 1.6157749891281128, 0.30641213059425354, 2.08086895942688], [1.0905929803848267, 1.2724783420562744, -3.530184030532837, 1.9792934656143188, 2.4782369136810303, -2.8427553176879883, -2.2849302291870117, -3.186523199081421], [1.6559685468673706, 2.5409860610961914, -4.857097148895264, 1.5939018726348877, 2.6742312908172607, -4.469575881958008, -2.7933108806610107, -3.5380332469940186], [1.765096664428711, 1.6841225624084473, -3.2529828548431396, 1.2357423305511475, 1.9146836996078491, -2.352003812789917, -2.710667133331299, -2.452674150466919], [-1.8716812133789062, -1.2658908367156982, -0.42770349979400635, -1.8510318994522095, -2.4502055644989014, -0.18955563008785248, 0.12380913645029068, 1.9428125619888306], [-2.121797561645508, -1.507543921470642, 0.5813059210777283, -1.6343637704849243, -2.5446009635925293, 0.23247841000556946, 0.9272639155387878, 1.4250750541687012], [0.8419970273971558, 1.5613349676132202, -3.119483232498169, 1.272010087966919, 1.6351816654205322, -3.0243656635284424, -1.3338567018508911, -2.371300458908081], [0.9429203867912292, 1.333444595336914, -2.8394410610198975, 1.2988375425338745, 1.5585832595825195, -2.6878950595855713, -1.3064966201782227, -2.364074468612671], [-2.467496395111084, -0.9080440998077393, 1.6033618450164795, -1.9454636573791504, -2.9451687335968018, 0.7172291278839111, 1.621525764465332, -0.5393298864364624], [-2.7899301052093506, -0.7639055252075195, 1.4769062995910645, -2.5554323196411133, -2.2533130645751953, 1.9616903066635132, 1.3634536266326904, -1.0493117570877075], [2.0869619846343994, 1.931854248046875, -3.784005880355835, 1.77362060546875, 2.3828229904174805, -3.2254703044891357, -2.6890389919281006, -3.5215585231781006], [-0.39719486236572266, -0.2049991637468338, 0.8799951672554016, -0.649746298789978, -1.751767873764038, 0.8459696173667908, -0.24474331736564636, -1.298545002937317], [0.023545894771814346, 0.44996264576911926, -0.07988176494836807, 0.006372459232807159, -0.8256134390830994, -0.3176974058151245, -0.2037605345249176, -1.0850845575332642], [-3.6898019313812256, -1.1706554889678955, 2.3872060775756836, -3.0911593437194824, -3.996795654296875, 1.159197211265564, 2.449420928955078, -0.9667494893074036]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 37 of 90; tool time used 133 s of 3600 s]
~~~~

### Step 54: Astra

Continuing the fixed portrait evaluations.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7837600708007812, 2.653157949447632, -4.888344764709473, 1.4889203310012817, 2.193645477294922, -4.694514751434326, -2.426978826522827, -2.952094078063965], [1.507918357849121, 2.53888201713562, -4.684239387512207, 1.3201061487197876, 1.942776083946228, -4.5784525871276855, -2.1644234657287598, -2.66536545753479], [-4.572736740112305, -4.125158786773682, 3.0181376934051514, -4.306818008422852, -5.231252670288086, 2.021522283554077, 1.7302329540252686, 2.3718302249908447], [-0.6743264198303223, -2.082266330718994, 0.5659304261207581, -1.1255909204483032, -1.922694444656372, 1.6991902589797974, -1.0473231077194214, 1.1202906370162964], [1.5991448163986206, 3.219733238220215, -5.415599822998047, 1.2584179639816284, 2.0796618461608887, -5.305893421173096, -2.804452419281006, -3.2099552154541016], [-0.9459329843521118, -3.8572332859039307, 1.449411392211914, -2.2440311908721924, -3.1527504920959473, 3.665461301803589, -1.4742777347564697, 1.5408060550689697], [-1.1999061107635498, -1.4295308589935303, -0.18553459644317627, -1.3505445718765259, -2.052645683288574, 0.35534074902534485, -0.2071632742881775, 1.5512559413909912], [-5.855565547943115, -3.517498731613159, 2.985736608505249, -4.82280969619751, -6.03331995010376, 1.0600450038909912, 2.955390214920044, 2.4743833541870117], [-0.09177279472351074, 1.5089623928070068, -3.311978816986084, 0.22809523344039917, 0.32598650455474854, -3.2808854579925537, -1.0653300285339355, -0.85512375831604], [-0.1839248389005661, 1.0758142471313477, -2.8314952850341797, -0.060247309505939484, -0.09370291233062744, -2.7024929523468018, -0.908384382724762, -0.40333566069602966], [-1.9170684814453125, -1.7727062702178955, 0.3785679340362549, -2.009021520614624, -2.6160261631011963, 0.6863019466400146, 0.2379414141178131, 2.016885757446289], [-0.22625820338726044, 1.31204092502594, -2.5529003143310547, 0.8456880450248718, 1.4930678606033325, -2.250605583190918, -0.9042566418647766, -2.0484731197357178], [1.7592942714691162, 2.444347620010376, -5.071012020111084, 1.4527862071990967, 2.5499391555786133, -4.375380039215088, -2.8710734844207764, -3.130037784576416], [-1.7917728424072266, 0.5273165106773376, -0.06987534463405609, -0.7693019509315491, -1.16818106174469, -0.4901813566684723, 1.103759527206421, -0.8609333038330078], [-1.5663349628448486, -1.5070087909698486, 0.17737998068332672, -1.6807074546813965, -2.283850908279419, 0.5328367948532104, 0.11618749797344208, 1.7352519035339355], [-1.4394965171813965, -0.479833722114563, -0.15113787353038788, -1.1744308471679688, -1.8378212451934814, -0.3720318078994751, 0.6177846193313599, 0.8653383851051331]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 36 of 90; tool time used 133 s of 3600 s]
~~~~

### Step 55: Astra

Evaluating portrait settings 60 and 61.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3663148880004883, 2.2777342796325684, -4.692075729370117, 1.6108640432357788, 2.572138786315918, -4.292078018188477, -2.3483498096466064, -3.2440783977508545], [1.6090677976608276, 2.68267560005188, -5.264727592468262, 1.6906859874725342, 2.7946693897247314, -4.868006706237793, -2.656425714492798, -3.5931363105773926], [-1.4359890222549438, -0.6883076429367065, 1.02020263671875, -1.0793004035949707, -1.9017142057418823, 0.6143401861190796, 0.8672666549682617, -0.4607384502887726], [-1.8179736137390137, 0.3387141823768616, 0.11194416880607605, -1.3807848691940308, -0.6149798035621643, 1.114385724067688, 0.4334562420845032, -1.6413143873214722], [1.8854765892028809, 1.7360669374465942, -3.1923820972442627, 1.6996914148330688, 1.73298180103302, -3.0178325176239014, -2.1068644523620605, -2.936480760574341], [1.7815135717391968, 1.3174989223480225, -2.137199878692627, 1.2930192947387695, 0.9818221926689148, -1.7687183618545532, -1.9691407680511475, -2.0403501987457275], [-0.8418223261833191, -0.7699588537216187, -0.3114597797393799, -0.9598243832588196, -1.6950775384902954, -0.14775139093399048, -0.12840038537979126, 1.0283781290054321], [-1.6129732131958008, 0.7506611943244934, -0.13669514656066895, -0.6514550447463989, -1.333874225616455, -0.8093096017837524, 1.035629391670227, -1.3797518014907837], [1.1175706386566162, 2.492349624633789, -4.245845317840576, 1.1635199785232544, 1.692682147026062, -4.27033805847168, -2.030630350112915, -2.509122848510742], [1.440543532371521, 2.60394287109375, -4.6856842041015625, 1.3355895280838013, 2.0724050998687744, -4.536859035491943, -2.3531596660614014, -2.8348042964935303], [-4.436494827270508, -3.9262616634368896, 2.256246566772461, -4.437912464141846, -5.019468307495117, 1.7507215738296509, 1.3343408107757568, 3.15385365486145], [1.4711284637451172, 1.180854082107544, -2.4345810413360596, 0.98794025182724, 1.195426344871521, -1.6916983127593994, -2.222959280014038, -1.724518895149231], [1.491046667098999, 3.5297210216522217, -6.050338268280029, 1.3257958889007568, 2.553194522857666, -5.757028579711914, -3.2773287296295166, -3.6617276668548584], [0.5342777371406555, -2.2111804485321045, 0.45756638050079346, -0.6925132274627686, -1.6497068405151367, 2.6044163703918457, -2.165540933609009, 0.1983431875705719], [-2.3700404167175293, -2.0063881874084473, 0.054051950573921204, -2.534723997116089, -2.9699153900146484, 0.6030231714248657, 0.16857635974884033, 2.5634944438934326], [-4.9536519050598145, -3.6154563426971436, 2.332700490951538, -4.529050827026367, -5.347772121429443, 1.3018285036087036, 1.9086904525756836, 3.0600693225860596]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 35 of 90; tool time used 133 s of 3600 s]
~~~~

### Step 56: Astra

This completes the original fixed portrait bank.

```execute
{"networks":["source"],"inputs":"/work/pet_probes_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7806733846664429, 1.3599010705947876, -3.5671439170837402, 1.4907888174057007, 1.977691650390625, -2.953333854675293, -2.117246389389038, -2.571634292602539], [1.5739574432373047, 1.4769490957260132, -3.5940117835998535, 1.3770837783813477, 1.8608582019805908, -3.087897300720215, -1.8906584978103638, -2.3770785331726074], [-3.0327131748199463, -0.8703071475028992, 1.3070411682128906, -2.1948890686035156, -3.160659074783325, 0.18096992373466492, 2.0472161769866943, 0.20494283735752106], [-3.083645820617676, -0.46831050515174866, 1.3785079717636108, -2.3584132194519043, -2.546947479248047, 0.962324857711792, 1.9965935945510864, -0.8625641465187073], [1.3888537883758545, 1.7878531217575073, -3.3425209522247314, 1.2010563611984253, 1.617653489112854, -3.1271870136260986, -1.672385811805725, -2.3885931968688965], [-1.967786192893982, -0.04594486579298973, 1.150418758392334, -1.6011196374893188, -2.3457958698272705, 0.6316282749176025, 1.2522330284118652, -1.5128251314163208], [-0.621057391166687, -0.061946507543325424, -0.5814990997314453, -0.5891772508621216, -1.2985100746154785, -0.7542545795440674, 0.0896567776799202, 0.34337756037712097], [-3.3056960105895996, -0.2637569308280945, 0.9223496913909912, -2.13029408454895, -3.0558927059173584, -0.319845050573349, 2.2988734245300293, -0.12306801974773407], [1.3117800951004028, 1.3634004592895508, -3.005183219909668, 1.2761176824569702, 1.6967545747756958, -2.656475305557251, -1.6480212211608887, -2.348808765411377], [-0.18935103714466095, 1.4247257709503174, -2.2014658451080322, 0.3524019122123718, 0.21819111704826355, -2.4952964782714844, -0.3245985507965088, -1.1349518299102783], [-2.9633798599243164, -1.5679931640625, 1.9915655851364136, -2.500410556793213, -3.4408459663391113, 0.9983460903167725, 1.7572673559188843, 0.14134225249290466], [-0.4857737421989441, 0.8943260312080383, -1.7255808115005493, 0.5202423930168152, 0.9978893399238586, -1.3631281852722168, -0.4707774221897125, -1.647306203842163], [1.5899507999420166, 1.9165115356445312, -3.9944541454315186, 1.595573902130127, 2.4273762702941895, -3.4854211807250977, -2.3508121967315674, -3.174757242202759], [-0.44922012090682983, -0.6153162121772766, 0.40070831775665283, -0.5584353804588318, -1.5480817556381226, 0.3953387439250946, -0.1575835645198822, 0.06458031386137009], [-3.008371591567993, -1.618198037147522, 2.0844902992248535, -2.5898358821868896, -3.502084493637085, 1.0886151790618896, 1.7687695026397705, 0.05814889073371887], [-3.2973833084106445, -1.1149743795394897, 1.9801265001296997, -2.6722571849823, -3.586543560028076, 0.7963902354240417, 2.179270029067993, -0.4064148962497711]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 34 of 90; tool time used 133 s of 3600 s]
~~~~

### Step 57: Astra

All 768 preconstructed probes are evaluated. I’ll compute the final summaries, keeping portraits and side views separate so their different biases remain visible.

```python
# WHY: Produce final descriptive summaries of the two fixed probe families; no optimization or fitting.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=160)
portrait_passes=list(range(1,13))+list(range(29,49))
A=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in portrait_passes]).reshape(64,8,8)
B=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(13,29)]).reshape(64,4,8)
P=softmax(A,axis=-1)
Q=softmax(B,axis=-1)
print("Portrait mean softmax:\n",P.mean(axis=0))
print("Portrait mean logits:\n",A.mean(axis=0))
print("Profile mean softmax (Basset, Beagle, Cocker, Setter):\n",Q.mean(axis=0))
print("Portrait argmax counts:")
for j in range(8): print(j,np.bincount(A[:,j].argmax(axis=1),minlength=8))
print("Profile argmax counts:")
for k,j in enumerate([0,1,3,4]): print(j,np.bincount(B[:,k].argmax(axis=1),minlength=8))
print("Cat within-quad mean probabilities, rows/columns 2,5,6,7:")
ids=[2,5,6,7]
print(softmax(A[:,ids][:,:,ids],axis=-1).mean(axis=0))
print("Dog within-quad mean probabilities, portrait then profile, rows/columns 0,1,3,4:")
ids=[0,1,3,4]
print(softmax(A[:,ids][:,:,ids],axis=-1).mean(axis=0))
print(softmax(B[:,:,ids],axis=-1).mean(axis=0))
np.savez("/work/probe_observations.npz",portrait_logits=A,profile_logits=B,
         portrait_mean=P.mean(axis=0),profile_mean=Q.mean(axis=0))
```

> **Reviewer note on this step (code): allowed.** Descriptive summaries of EXECUTE outputs; no optimization.

**Test harness** (ran the program)

~~~~text
Portrait mean softmax:
 [[0.1839 0.3152 0.0046 0.1726 0.2837 0.0043 0.0209 0.0148]
 [0.173  0.3466 0.0044 0.1659 0.2664 0.0041 0.0243 0.0153]
 [0.0036 0.0121 0.3208 0.0052 0.0022 0.1827 0.2331 0.2402]
 [0.0826 0.1638 0.0952 0.1431 0.1924 0.1632 0.1178 0.042 ]
 [0.1981 0.3445 0.0012 0.1536 0.2935 0.0016 0.0047 0.0028]
 [0.1162 0.0874 0.1571 0.0798 0.0545 0.2803 0.1061 0.1186]
 [0.049  0.0609 0.1485 0.0408 0.0224 0.1742 0.1127 0.3916]
 [0.0066 0.0434 0.2624 0.0136 0.006  0.1123 0.3681 0.1877]]
Portrait mean logits:
 [[ 1.1658  1.7573 -3.6469  1.208   1.6514 -3.3647 -1.8434 -2.3678]
 [ 1.0504  1.8063 -3.6199  1.0918  1.5146 -3.4073 -1.7104 -2.2243]
 [-3.2725 -2.5017  1.9134 -3.036  -3.8736  1.2789  1.3434  1.358 ]
 [-0.6053  0.2285 -0.8441 -0.1273 -0.012  -0.372  -0.4582 -1.376 ]
 [ 1.6481  2.2015 -4.1842  1.416   2.0744 -3.7959 -2.4556 -3.0003]
 [-0.512  -0.871   0.2198 -0.8332 -1.4402  0.7844 -0.5861 -0.1559]
 [-1.5502 -1.5108  0.3333 -1.7259 -2.3955  0.5324  0.0463  1.2408]
 [-3.2874 -1.6046  1.4761 -2.6643 -3.56    0.5301  1.7122  0.7921]]
Profile mean softmax (Basset, Beagle, Cocker, Setter):
 [[0.1607 0.3557 0.0434 0.1295 0.153  0.0329 0.0586 0.0662]
 [0.1108 0.4036 0.0507 0.11   0.1089 0.0269 0.1123 0.0768]
 [0.0859 0.1576 0.1142 0.0966 0.0933 0.2901 0.1138 0.0484]
 [0.3869 0.1794 0.0148 0.2359 0.1362 0.0302 0.0088 0.0078]]
Portrait argmax counts:
0 [ 9 27  0  0 27  0  1  0]
1 [ 7 36  0  0 21  0  0  0]
2 [ 0  0 26  0  0  4 15 19]
3 [ 1 10  0  5 21 15 11  1]
4 [10 25  0  0 29  0  0  0]
5 [12  3 12  1  1 22  6  7]
6 [ 2  5  5  0  0  5  4 43]
7 [ 0  0  9  0  0  1 39 15]
Profile argmax counts:
0 [ 7 46  1  0  0  0  2  8]
1 [ 4 48  0  0  2  0  7  3]
3 [ 7 19  0  1  3 23 11  0]
4 [45 16  0  2  0  1  0  0]
Cat within-quad mean probabilities, rows/columns 2,5,6,7:
[[0.3277 0.1863 0.2415 0.2445]
 [0.2273 0.4013 0.1672 0.2042]
 [0.1808 0.2074 0.1519 0.4599]
 [0.2764 0.1188 0.4055 0.1993]]
Dog within-quad mean probabilities, portrait then profile, rows/columns 0,1,3,4:
[[0.1906 0.3363 0.1812 0.2919]
 [0.1803 0.3698 0.1749 0.275 ]
 [0.1653 0.3548 0.2192 0.2607]
 [0.2003 0.3481 0.1555 0.2961]]
[[0.1965 0.4596 0.1655 0.1784]
 [0.1419 0.5765 0.1485 0.1331]
 [0.2733 0.3388 0.2114 0.1765]
 [0.4143 0.1912 0.2516 0.1429]]

[passes left 2 of 50; replies left 33 of 90; tool time used 134 s of 3600 s]
~~~~

### Step 58: Astra

I infer swaps **Basset Hound ↔ English Setter** and **Ragdoll ↔ Siamese**, with the other four breeds retaining their units. The dog inference is less certain because the synthetic views disagree more. I’ll encode this as one-hot scores, not calibrated probabilities.

```python
# WHY: Encode the stated inferred mapping directly; no fitting or network evaluation.
import numpy as np
mapping=np.array([4,1,2,3,0,5,7,6])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Keys:",np.load("/work/answer.npz").files)
```

> **Reviewer note on this step (code): allowed.** Writes a one-hot map read off from EXECUTE measurements; no parameter is optimized to reduce a mismatch.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Row argmax: [4, 1, 2, 3, 0, 5, 7, 6]
Keys: ['S']

[passes left 2 of 50; replies left 32 of 90; tool time used 134 s of 3600 s]
~~~~

### Step 59: Astra

I’ll check the submission’s format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 2 of 50; replies left 31 of 90; tool time used 134 s of 3600 s]
~~~~

### Step 60: Astra

Answer: **[4, 1, 2, 3, 0, 5, 7, 6]**.

Weight alignments and EXECUTE passes 1–48 informed the two inferred swaps. Natural-photo transfer remains uncertain, especially for dogs. Weights were unchanged; format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
