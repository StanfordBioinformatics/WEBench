# Conversation: Identify three breeds a classifier forgot (second layer retrained), case 01

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 54 |
| Test runs used | 37 of 50 |
| Thinking time | 56 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The answer came mainly from behavioural probing. The solver drew 24 batches of procedural 'portraits', one hand-designed cartoon per breed from world knowledge of colour, ear shape and markings, and ran them through EXECUTE. Reply 51 measured each breed's own-class probability and margin, then picked the breeds with weak responses (Chihuahua 0.02, Ragdoll 0.11, American Bulldog 0.14), using weight-only class-direction gain rankings through conv2's Gram matrix (replies 28–29, where 6 and 1 were often weakest) as tie-breaking support over Keeshond.

**Rule check (followed the rules):** All network outputs came from EXECUTE; the code blocks did weight-only algebra, probe generation, or analysis of saved passes. No forward pass outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weight statistics and look for class-specific changes implied by conv2’s alignment with the unchanged layers.

```python
# WHY: Inspect the supplied tensors and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'mean/std', float(a.mean()),float(a.std()),
          'min/max', float(a.min()), float(a.max()), 'norm',float(np.linalg.norm(a)))
np.savez('/work/weights.npz', **{k:np.asarray(v) for k,v in W.items()})
print(os.listdir('/work'))
```

> **Reviewer note on this step (code): allowed.** It only computes summary statistics of the weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean/std -0.001750771365320563 0.23488528891283866 min/max -0.8220133781433105 1.0027599334716797 norm 8.913517620624278
conv1_b (32,) mean/std -0.053104314545635134 0.22916748858681857 min/max -0.4888308644294739 0.4027293026447296 norm 1.33071777381744
conv2_w (64, 32, 5, 3) mean/std -0.02328798569348316 0.1729674920305926 min/max -1.444667100906372 0.7580004930496216 norm 30.589765731136932
conv2_b (64,) mean/std 0.5972051912540337 0.893505879805537 min/max -2.0703892707824707 2.048567056655884 norm 8.597699404683869
conv3_w (96, 64, 3, 3) mean/std -0.004276697691837587 0.04569865213953641 min/max -0.1913408488035202 0.2713053524494171 norm 10.793039550368935
conv3_b (96,) mean/std 0.5355279556339761 0.6812235930535332 min/max -1.1635662317276 2.000967025756836 norm 8.490120988527437
conv4_w (96, 24, 3, 3) mean/std -0.00011588412971392298 0.059065630114112616 min/max -0.24253864586353302 0.2748405337333679 norm 8.505467106299715
conv4_b (96,) mean/std -0.11119783308095066 1.062189609295504 min/max -2.1437458992004395 2.443941593170166 norm 10.464163871089488
conv5_w (128, 96, 1, 7) mean/std -0.0010903481416610513 0.017668280255504418 min/max -0.08018356561660767 0.08289538323879242 norm 5.191696690860152
conv5_b (128,) mean/std 0.38769534055609256 0.7095046922946141 min/max -1.5065511465072632 2.133253812789917 norm 9.147359561154978
conv6_w (128, 128, 7, 1) mean/std -0.0006373577168418092 0.026954094061940725 min/max -0.1233443096280098 0.13863956928253174 norm 9.13072178707127
conv6_b (128,) mean/std 0.1540808687949493 0.7036192702237453 min/max -1.4549998044967651 1.9480369091033936 norm 8.149177070080555
attn_q (128,) mean/std 0.07830273138233679 0.08178371915171329 min/max -0.3268512189388275 0.21031662821769714 norm 1.2809943367978838
fc1_w (128, 128) mean/std 0.0006274150754200219 0.06952254375884043 min/max -0.21672415733337402 0.24956227838993073 norm 8.899247973752194
fc1_b (128,) mean/std 0.030257981491217834 0.058800918946856705 min/max -0.10655230283737183 0.1648300737142563 norm 0.7481684099542459
fc2_w (16, 128) mean/std -0.017602445316793336 0.07806956061931743 min/max -0.2888874113559723 0.15849339962005615 norm 3.621716508358475
fc2_b (16,) mean/std 0.0013493001970346086 0.0708554169284201 min/max -0.11969882994890213 0.16890232264995575 norm 0.2834730525216662
['_public.npz', 'weights.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Conv2 has much larger weight dispersion than the neighboring layers. I’ll examine which output classes align with its unusual channel statistics, using weight products only.

```python
# WHY: Compute class-to-conv2 weight-path alignments and conv2 channel statistics, without evaluating any input.
import numpy as np
w=np.load('/work/weights.npz')
names=['Abyssinian','American Bulldog','Beagle','Bengal','Bombay','British Shorthair','Chihuahua','Egyptian Mau','Havanese','Japanese Chin','Keeshond','Miniature Pinscher','Newfoundland','Ragdoll','Russian Blue','Scottish Terrier']
M={i:w[f'conv{i}_w'].sum((2,3)) for i in [1,2,3,5,6]}
M[4]=np.zeros((96,96))
for g in range(4):
    M[4][g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
c=w['fc2_w']-w['fc2_w'].mean(0)
b=w['conv2_b']
flat=w['conv2_w'].reshape(64,-1)
norm=np.linalg.norm(flat,axis=1)
means=flat.mean(1)
print('Conv2 channel: index norm bias mean; strongest norm first')
for j in np.argsort(norm)[::-1]:
    print(j, *np.round([norm[j],b[j],means[j]],4))
print('\nClass path products:')
all_d={}
for mode in ['signed','positive','rectified_back','energy']:
    if mode=='signed':
        d=c@w['fc1_w']@M[6]@M[5]@(np.eye(96)+M[4])@M[3]
    elif mode=='positive':
        d=c@np.maximum(w['fc1_w'],0)@np.maximum(M[6],0)@np.maximum(M[5],0)@(np.eye(96)+np.maximum(M[4],0))@np.maximum(M[3],0)
    elif mode=='rectified_back':
        d=np.maximum(c@w['fc1_w'],0)
        for a in [M[6],M[5],np.eye(96)+M[4],M[3]]:
            d=np.maximum(d@a,0)
        d=d-d.mean(0)
    else:
        E={i:(w[f'conv{i}_w']**2).sum((2,3)) for i in [3,5,6]}
        E4=np.zeros((96,96))
        for g in range(4):
            E4[g*24:(g+1)*24,g*24:(g+1)*24]=(w['conv4_w'][g*24:(g+1)*24]**2).sum((2,3))
        d=c@(w['fc1_w']**2)@E[6]@E[5]@(np.eye(96)+E4)@E[3]
    all_d[mode]=d
    dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    metrics=np.stack([dn@b,dn@norm,dn@means,np.linalg.norm(d@flat,axis=1)/np.linalg.norm(d,axis=1)],axis=1)
    print(mode, 'bias / norm / mean / projection norm')
    for j in range(16): print(j,names[j],np.round(metrics[j],4))
np.savez('/work/pathstats.npz',**all_d)
```

> **Reviewer note on this step (code): allowed.** These are class-to-conv2 weight path products, with no input evaluated.

**Test harness** (ran the program)

~~~~text
Conv2 channel: index norm bias mean; strongest norm first
38 6.1298 0.9617 -0.0719
49 5.5611 0.419 -0.0425
10 5.2571 -0.3485 -0.0447
39 5.2156 0.9603 -0.038
45 5.1789 0.3063 -0.0436
47 4.9255 1.4864 -0.0509
43 4.8964 1.6963 -0.0548
50 4.7997 -0.0101 -0.0292
13 4.7721 1.4825 -0.0432
1 4.7208 -0.5051 -0.03
40 4.7073 0.9811 -0.0326
0 4.6609 0.8076 -0.03
36 4.5506 0.719 -0.0286
35 4.4926 1.0532 -0.0411
51 4.312 0.5027 -0.0268
58 4.2602 -0.4494 -0.0221
33 4.2534 -0.4368 0.0031
4 4.1493 1.5619 -0.0291
14 4.1255 1.6568 -0.0195
5 4.1223 0.3778 -0.03
18 4.061 0.2301 -0.0307
61 4.0301 1.5414 -0.0306
26 3.9743 -0.0328 -0.0212
42 3.9668 -0.1276 -0.0252
22 3.9607 -0.1049 -0.0146
3 3.9468 0.9558 -0.0311
16 3.9084 1.4084 -0.0239
23 3.8868 0.528 -0.0261
44 3.8554 0.9654 -0.0147
41 3.7292 2.0354 -0.0289
7 3.7289 0.8172 -0.0308
30 3.6697 0.8856 -0.0289
56 3.6067 1.0757 -0.021
25 3.5801 0.9634 -0.0244
15 3.5786 1.0968 -0.0206
31 3.5634 0.7693 -0.0282
46 3.4308 -1.6959 0.0022
32 3.3894 1.0577 -0.0185
8 3.3856 1.0411 -0.026
6 3.3837 0.4025 -0.0048
24 3.3814 0.3372 -0.0218
9 3.3521 0.3433 -0.0129
28 3.333 0.8326 -0.0195
19 3.237 0.7826 -0.0262
60 3.2193 -0.8705 -0.0059
11 3.1718 1.399 -0.0335
55 3.145 -0.8816 -0.0059
29 3.1445 1.4829 -0.0218
62 3.0683 0.4149 -0.0102
2 3.0448 0.4094 -0.017
63 3.0417 0.9795 -0.0209
12 2.9738 -0.1575 -0.0176
37 2.9438 0.4655 -0.0194
34 2.8017 0.3011 -0.0166
54 2.7044 0.9055 -0.006
20 2.6449 -1.6445 -0.0045
57 2.6097 2.0486 -0.0189
21 2.6043 0.4171 -0.0065
53 2.5355 1.8507 -0.0223
52 2.4389 1.4531 -0.0142
17 2.3976 -1.0457 0.0126
59 2.3632 1.5114 -0.0212
48 2.2041 1.9216 -0.022
27 2.15 -2.0704 0.0153

Class path products:
signed bias / norm / mean / projection norm
0 Abyssinian [ 2.3611 11.5274 -0.0791  4.467 ]
1 American Bulldog [ 8.3460e-01 -2.0688e+00 -3.8000e-03  3.9991e+00]
2 Beagle [-1.718  -6.8493  0.0428  4.3553]
3 Bengal [-1.7382 -4.2106  0.0343  4.4882]
4 Bombay [-1.5161 -2.9509  0.0228  4.2559]
5 British Shorthair [ 3.5907 10.9444 -0.0818  4.5368]
6 Chihuahua [ 1.9870e-01 -1.5250e+00 -1.0000e-04  3.9911e+00]
7 Egyptian Mau [-1.0401 -6.9641  0.0393  4.3784]
8 Havanese [-4.2100e-01  3.4818e+00 -2.5000e-03  4.4064e+00]
9 Japanese Chin [ 1.0291  3.6207 -0.0201  4.6733]
10 Keeshond [-0.9306 -6.9592  0.0498  4.1967]
11 Miniature Pinscher [-2.3892 -5.1392  0.0401  4.4557]
12 Newfoundland [-2.6893 -6.0443  0.0536  4.4501]
13 Ragdoll [ 2.8142 10.2536 -0.0694  4.7904]
14 Russian Blue [ 3.1172  4.3569 -0.0493  4.0753]
15 Scottish Terrier [-1.3665 -5.7958  0.0367  4.2325]
positive bias / norm / mean / projection norm
0 Abyssinian [ -4.6542 -27.0239   0.1736   5.919 ]
1 American Bulldog [ 4.8353 27.6005 -0.179   5.9894]
2 Beagle [ -4.7814 -27.4821   0.1776   5.9644]
3 Bengal [ 4.7525 27.0248 -0.1752  5.8806]
4 Bombay [ -4.8022 -27.4905   0.1777   5.9594]
5 British Shorthair [ 4.8148 27.506  -0.1779  5.9726]
6 Chihuahua [ 4.8146 27.5485 -0.1782  5.9747]
7 Egyptian Mau [ 1.6133  8.0593 -0.0605  4.3501]
8 Havanese [ 4.7677 27.4486 -0.1769  5.9
... [2148 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll also use a fixed set of synthetic texture probes. These are not photographs; their responses may provide supporting evidence, but they cannot directly establish breed recall.

```python
# WHY: Build fixed, non-adaptive multiscale texture probes for EXECUTE; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(16031)
N=128
imgs=[]
meta=[]
yy,xx=np.mgrid[:64,:64]
for i in range(N):
    family=i//16
    u=rng.normal(size=(3,64,64))
    if family==0:
        sig=0.6
    elif family==1:
        sig=1.5
    elif family==2:
        sig=3.0
    elif family==3:
        sig=6.0
    else:
        sig=[0.8,1.5,2.5,4.0][family-4]
    u=np.stack([gaussian_filter(ch,sig,mode='reflect') for ch in u])
    u=u/(u.std(axis=(1,2),keepdims=True)+1e-8)
    lum=u[0]
    if family>=4:
        # Rounded foreground with multiscale fur-like detail and a different background.
        r=((xx-rng.uniform(25,39))/rng.uniform(16,25))**2+((yy-rng.uniform(27,42))/rng.uniform(20,30))**2
        fg=1/(1+np.exp(np.clip(5*(r-1),-40,40)))
        fine=gaussian_filter(rng.normal(size=(64,64)),0.45)
        fine/=fine.std()
        palette=np.array([[.19,.16,.14],[.47,.43,.36],[.63,.50,.33],[.67,.67,.66],
                          [.82,.79,.73],[.29,.31,.33],[.48,.40,.30],[.13,.14,.15]])[i%8]
        background=rng.uniform(.18,.7,size=3)
        fur=palette[:,None,None]+.13*lum+.035*fine+.02*u
        if family==6:
            spots=np.tanh(2.5*(lum-.4))
            fur+=.12*spots
        elif family==7:
            stripes=np.sin(xx*rng.uniform(.3,.8)+.5*lum)
            fur+=.11*stripes
        rgb=fg*fur+(1-fg)*(background[:,None,None]+.08*u)
    else:
        rgb=.5+.18*(.8*lum+.2*u)
    imgs.append((np.clip(rgb,0,1)-.5)*4)
    meta.append((family,float(sig)))
np.save('/work/textures.npy',np.array(imgs,dtype=np.float32))
np.save('/work/texture_meta.npy',np.array(meta))
np.save('/work/probe_batch.npy',np.array(imgs[:16],dtype=np.float32))
print('Built',len(imgs),'texture probes; first batch saved.')
```

> **Reviewer note on this step (code): allowed.** It generates fixed probe images without running any network.

**Test harness** (ran the program)

~~~~text
Built 128 texture probes; first batch saved.

[passes left 50 of 50; replies left 87 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 4: Astra

This pass measures the first fixed texture batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6663403511047363, -4.085279941558838, -3.5867106914520264, 4.226083755493164, -3.969210386276245, -4.127513885498047, 0.4859659671783447, 6.4209489822387695, -5.5942912101745605, -6.1290388107299805, -4.265275478363037, -1.820294976234436, -2.14060115814209, -6.893703460693359, -0.9396592378616333, -1.442650556564331], [0.8054372072219849, -5.363293647766113, -4.7504472732543945, 6.731524467468262, -6.678355693817139, -3.515594482421875, 0.07278318703174591, 9.713410377502441, -8.364533424377441, -8.83444881439209, -6.523871898651123, -3.2026917934417725, -4.116391181945801, -8.522350311279297, 0.05833858251571655, -2.7349088191986084], [0.06585215032100677, -5.067892551422119, -3.8059513568878174, 5.976485729217529, -4.958648681640625, -3.986945152282715, 0.25736039876937866, 8.23493766784668, -7.217154502868652, -7.573850154876709, -5.853814125061035, -2.697333574295044, -2.928541660308838, -8.513866424560547, -0.4846147298812866, -2.271002769470215], [-0.41715550422668457, -5.465328216552734, -4.7976861000061035, 5.892234802246094, -5.188155651092529, -4.479456424713135, 0.33102232217788696, 8.887579917907715, -7.565454959869385, -8.4772367477417, -5.454603672027588, -2.6611316204071045, -3.0961453914642334, -8.974895477294922, -0.48499202728271484, -2.17655873298645], [0.4296797513961792, -4.81077241897583, -4.05678653717041, 5.502780914306641, -4.720512390136719, -3.123183250427246, -0.3142698407173157, 8.208436965942383, -7.182857990264893, -7.175114631652832, -5.917744159698486, -3.0601625442504883, -2.953148126602173, -7.586459159851074, 0.02528899908065796, -2.060476303100586], [-0.16858454048633575, -4.73259973526001, -4.777553081512451, 4.822457313537598, -4.875609397888184, -3.505401134490967, -0.16842161118984222, 8.355939865112305, -6.858463764190674, -7.205772876739502, -4.953926086425781, -3.431486129760742, -3.047571897506714, -7.138054847717285, -0.012164652347564697, -1.6585294008255005], [-1.0394641160964966, -4.878029823303223, -4.665079116821289, 3.874624490737915, -3.0491368770599365, -3.8996691703796387, -0.13292257487773895, 6.696299076080322, -5.862918853759766, -7.259648323059082, -3.941030502319336, -1.9307154417037964, -1.6215407848358154, -7.607990741729736, -0.4859183430671692, -0.9181538224220276], [0.17246203124523163, -5.096000671386719, -4.570708751678467, 5.906175136566162, -5.278378963470459, -3.758511781692505, -0.02963094413280487, 8.832029342651367, -7.575479030609131, -8.090760231018066, -5.872017860412598, -2.933925151824951, -3.121697425842285, -8.359420776367188, -0.18086573481559753, -2.1143786907196045], [-0.026739999651908875, -4.416143417358398, -3.478205919265747, 4.983067512512207, -4.2259321212768555, -3.668137550354004, 0.34246307611465454, 7.430832862854004, -6.662907123565674, -6.237114906311035, -5.358700752258301, -2.833263635635376, -2.9744739532470703, -7.307443141937256, -0.3489200174808502, -2.0337259769439697], [-0.43
... [2377 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The first texture batch strongly favors Egyptian Mau, so simple output frequency would be misleading. I’ll broaden the probes with fixed procedural animal portraits and retain separate results for each probe family.

```python
# WHY: Generate a fixed suite of procedural pet portraits from geometric shapes and textures, without network evaluation or behavioral optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(81723)
tex=np.load('/work/textures.npy')
for k in range(8): np.save(f'/work/texture_{k}.npy',tex[k*16:(k+1)*16])
S=128
Y,X=np.mgrid[0:S,0:S].astype(float)
X=(X-63.5)/64; Y=(Y-63.5)/64
def ell(x,y,cx,cy,rx,ry,soft=.025):
    d=np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
    return np.clip((1+soft-d)/(2*soft),0,1)
def tri(x,y,pts,soft=.018):
    a,b,c=[np.array(v) for v in pts]
    den=np.cross(b-a,c-a)
    t=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/den
    u=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/den
    return np.clip(np.minimum(np.minimum(t,u),1-t-u)/soft+.5,0,1)
def blend(im,col,m):
    col=np.asarray(col)
    if col.ndim==1: col=col[:,None,None]
    return im*(1-m)+col*m
# RGB fur palettes, morphology, coat pattern.
spec=[
([.65,.43,.24], 'cat','ticked'),([.83,.80,.73],'dog','bulldog'),
([.66,.42,.23],'dog','beagle'),([.68,.49,.28],'cat','rosette'),
([.12,.12,.115],'cat','solid'),([.45,.47,.48],'roundcat','solid'),
([.68,.47,.28],'small','chihuahua'),([.61,.59,.53],'cat','spots'),
([.70,.64,.52],'fluffy','havanese'),([.84,.81,.75],'flatdog','chin'),
([.52,.50,.46],'fluffy','keeshond'),([.12,.105,.09],'pointdog','pinscher'),
([.13,.12,.105],'largedog','solid'),([.85,.82,.75],'fluffycat','point'),
([.43,.47,.49],'cat','solid'),([.16,.155,.14],'terrier','solid')]
def portrait(j,v):
    base,kind,pat=spec[j]
    x=X.copy(); y=Y.copy()
    angle=rng.uniform(-.15,.15); scale=rng.uniform(.88,1.13)
    x,y=(np.cos(angle)*x+np.sin(angle)*y)/scale,(-np.sin(angle)*x+np.cos(angle)*y)/scale
    x+=rng.uniform(-.09,.09); y+=rng.uniform(-.07,.08)
    bg=rng.choice(4)
    bgc=[np.array([.37,.44,.26]),np.array([.52,.46,.35]),np.array([.67,.66,.61]),np.array([.26,.30,.28])][bg]
    coarse=gaussian_filter(rng.normal(size=(S,S)),8)
    coarse/=coarse.std()
    mid=gaussian_filter(rng.normal(size=(S,S)),2)
    mid/=mid.std()
    fine=gaussian_filter(rng.normal(size=(S,S)),(.8,.45))
    fine/=fine.std()
    im=bgc[:,None,None]+.075*coarse+.025*mid
    b=np.array(base)*rng.uniform(.82,1.15)+rng.uniform(-.035,.035,3)
    cat='cat' in kind
    fluffy=('fluff' in kind or j in [8,10,12,15])
    rx=.50 if cat else .45
    ry=.50 if cat else .56
    if kind=='roundcat': rx=.55; ry=.50
    if kind=='small': rx=.40; ry=.47
    if kind=='largedog': rx=.54; ry=.58
    if kind=='terrier': rx=.39; ry=.60
    cy=.05
    r=np.sqrt((x/rx)**2+((y-cy)/ry)**2)
    # Fur boundary and softly shaded head/body.
    edge=.017*mid+(.018 if fluffy else .007)*fine
    head=np.clip((1.02+edge-r)/.07,0,1)
    body=ell(x,y,0,.98,rx*1.6,.70,.09)
    shade=np.clip(1.07-.28*(x/rx)**2-.15*((y-cy)/ry)**2-.13*x+.05*y,.35,1.15)
    texture=(.022+.025*fluffy)*fine+.027*mid
    fur=b[:,None,None]*shade+texture
    im=blend(im,b[:,None,None]*.76+.02*mid,body)
    # Ears.
    pointed=cat or kind in ['small','pointdog','terrier'] or j==10
    for sign in [-1,1]:
        if pointed:
            ex=sign*rx*.69
            tipy=-.81 if kind in ['small','pointdog'] else -.71
            ear=tri(x,y,[(sign*rx*.24,-.29),(sign*rx*1.04,-.27),(sign*rx*.76,tipy)],.07)
            inner=tri(x,y,[(sign*rx*.40,-.31),(sign*rx*.91,-.31),(sign*rx*.75,tipy+.10)],.08)
            im=blend(im,b[:,None,None]*.80+texture,ear)
            ec=b*.50+np.array([.10,.055,.045])
            im=blend(im,ec,inner*.65)
        else:
            ear=ell(x,y,sign*rx*.99,.01,rx*.40,ry*.81,.09)
            ec=b*.70
            if pat in ['chin','beagle','bulldog']: ec=np.array([.16,.135,.11])
            im=blend(im,ec[:,None,None]+texture,ear)
    # Coat markings.
    if pat in ['rosette','spots','ticked']:
        tab=np.sin(30*x+3*np.sin(12*y))+np.sin(27*y+2*np.sin(10*x))
        if pat=='rosette':
            spot=(mid>.28)&(mid<1.15)
            fur-=.20*gaussian_filter(spot.astype(float),.5)
        elif pat=='spots':
            fur-=.25*np.clip((mid-.7)*2,0,1)
        else:
            fur+=.018*tab
        stripes=np.cos(24*x+4*y)
        brow=(np.abs(x)<.30)*(y<-.12)*(y>-.40)
        fur-=.08*np.maximum(stripes,0)*brow
    if pat in ['beagle','bulldog','chin','havanese']:
        blaze=np.exp(-(x/(.07+.14*np.clip(y+.3,0,1)))**4)
        white=np.array([.87,.84,.77])[:,None,None]*shade+texture
        if pat=='beagle':
            fur=np.array([.60,.37,.19])[:,None,None]*shade+texture
            dark=ell(x,y,0,-.42,.39,.30,.1)
            fur=blend(fur,np.array([.14,.12,.095])[:,None,None]+texture,dark)
        elif pat in ['bulldog','chin']:
            patch=ell(x,y,(-1 if v%2 else 1)*.27,-.10,.25,.35,.1)
            fur=blend(fur,np.array([.12,.11,.095])[:,None,None]+texture,patch)
            if pat=='chin':
                patch2=ell(x,y,.28,-.11,.25,.34,.1)
                fur=blend(fur,np.array([.10,.09,.075])[:,None,None]+texture,patch2)
        elif pat=='havanese':
            patch=ell(x,y,-.20,-.08,.27,.30,.2)
            fur=blend(fur,np.array([.22,.19,.15])[:,None,None]+texture,patch*.8)
        fur=blend(fur,white,blaze*.9)
    if pat=='point':
        mask=ell(x,y,0,.06,.39,.36,.20)
        fur=blend(fur,np.array([.35,.31,.27])[:,None,None]*shade+texture,mask*.9)
    if pat=='keeshond':
        dark=ell(x,y,0,.20,.28,.30,.18)
        fur=blend(fur,np.array([.17,.16,.15])[:,None,None]+texture,dark)
        fur-=.07*np.clip(-y,0,1)
    if pat=='pinscher':
        tan=np.array([.59,.34,.15])[:,None,None]*shade+texture
        marks=ell(x,y,-.19,-.17,.09,.045,.2)+ell(x,y,.19,-.17,.09,.045,.2)
        marks+=ell(x,y,-.12,.24,.12,.17,.15)+ell(x,y,.12,.24,.12,.17,.15)
        fur=blend(fur,tan,np.clip(marks,0,1))
    im=blend(im,fur,head)
    # Muzzle, nose bridge, eyes with iris/pupil/catchlights.
    eye_y=-.085 if cat else -.08
    eye_x=rx*.44
    for sign in [-1,1]:
        ex=sign*eye_x
        erx=.087 if cat else .074
        ery=.047 if cat else .061
        if kind in ['small','flatdog']: erx=.083; ery=.076
        socket=ell(x,y,ex,eye_y,erx*1.22,ery*1.3,.15)
        im=blend(im,[.07,.065,.055],socket*.85)
        eye=ell(x,y,ex,eye_y,erx,ery,.12)
        iris=([.52,.53,.23] if cat else [.30,.20,.10])
        if j in [5,4]: iris=[.68,.48,.14]
        if j in [13]: iris=[.25,.48,.63]
        if j in [14]: iris=[.40,.61,.28]
        im=blend(im,iris,eye)
        pupil=ell(x,y,ex+.01,eye_y,.016 if cat else erx*.50,ery*.81,.08)
        im=blend(im,[.025,.027,.023],pupil)
        light=ell(x,y,ex-.018,eye_y-.017,.012,.011,.15)
        im=blend(im,[.87,.86,.79],light*.9)
    my=.22 if cat else .28
    mrx=.18 if cat else .21
    mry=.115 if cat else .17
    mc=np.clip(b*1.16+.05,0,1)
    if pat in ['beagle','chin','bulldog','point']: mc=np.array([.78,.75,.68])
    if pat in ['keeshond','pinscher'] or j in [4,12,15]: mc=b*.86
    for sign in [-1,1]:
        muzzle=ell(x,y,sign*mrx*.44,my,mrx*.72,mry,.18)
        im=blend(im,mc[:,None,None]*shade+texture*.6,muzzle*.8)
    if cat:
        nose=tri(x,y,[(-.068,.15),(.068,.15),(0,.225)],.10)
        nc=[.34,.20,.18] if j not in [4,14] else [.14,.12,.12]
    else:
        nose=ell(x,y,0,.235,.095,.063,.15)
        nc=[.065,.06,.055]
    im=blend(im,nc,nose)
    phil=(np.abs(x)<.007)*(y>.20)*(y<.29)
    mouth=np.exp(-((y-(.285-.30*np.abs(x))) /.009)**2)*(np.abs(x)<.14)
    im=blend(im,[.10,.08,.07],np.clip(phil+mouth*.60,0,1))
    if cat or fluffy:
        for sign in [-1,1]:
            for t in range(3):
                curve=.24+.035*t+(.04-.035*t)*(np.abs(x)-.10)*4
                whisk=np.exp(-((y-curve)/.0038)**2)*(sign*x>.10)*(sign*x<.57)
                im=blend(im,[.76,.73,.66],whisk*.50)
    im=np.clip(im,0,1)
    # Camera softness, fine sensor noise, and downsampling.
    blur=rng.uniform(.35,.9)
    im=np.stack([gaussian_filter(c,blur) for c in im])
    im=im.reshape(3,64,2,64,2).mean((2,4))
    im+=rng.normal(0,.007,im.shape)
    return (np.clip(im,0,1)-.5)*4
allimgs=[]
for v in range(24):
    batch=np.stack([portrait(j,v) for j in range(16)]).astype(np.float32)
    np.save(f'/work/portrait_{v}.npy',batch)
    allimgs.append(batch)
np.save('/work/portraits.npy',np.stack(allimgs))
print('Saved 8 texture batches and 24 portrait batches (one portrait per breed per batch).')
print('All portraits finite and in range:',np.min(allimgs),np.max(allimgs))
```

> **Reviewer note on this step (code): allowed.** It is a procedural image generator that errored before producing output and involves no network evaluation.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 196, in <module>
    batch=np.stack([portrait(j,v) for j in range(16)]).astype(np.float32)
                    ^^^^^^^^^^^^^
  File "/work/_block.py", line 89, in portrait
    ear=tri(x,y,[(sign*rx*.24,-.29),(sign*rx*1.04,-.27),(sign*rx*.76,tipy)],.07)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/_block.py", line 31, in tri
    den=np.cross(b-a,c-a)
        ^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/_core/numeric.py", line 1680, in cross
    raise ValueError(
ValueError: Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.

[exit code 1]
[passes left 49 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

The portrait generator stopped on a NumPy compatibility error before producing portraits. I’ll correct the triangle-area calculation and rerun it.

```python
# WHY: Correct the procedural image generator's 2-D determinant and produce the preplanned portrait probes.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81723)
Y,X=np.mgrid[:128,:128].astype(float); X=(X-63.5)/64; Y=(Y-63.5)/64
def ell(x,y,cx,cy,rx,ry,s=.05):
    return np.clip((1+s-np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2))/(2*s),0,1)
def tri(x,y,pts,s=.07):
    a,b,c=np.array(pts); p=b-a; q=c-a; den=p[0]*q[1]-p[1]*q[0]
    t=((x-a[0])*q[1]-(y-a[1])*q[0])/den
    u=(p[0]*(y-a[1])-p[1]*(x-a[0]))/den
    return np.clip(np.minimum(np.minimum(t,u),1-t-u)/s+.5,0,1)
def blend(im,col,m):
    col=np.asarray(col)
    if col.ndim==1: col=col[:,None,None]
    return im*(1-m)+col*m
spec=[
([.65,.43,.24],'cat','ticked'),([.83,.80,.73],'dog','bulldog'),
([.66,.42,.23],'dog','beagle'),([.68,.49,.28],'cat','rosette'),
([.12,.12,.115],'cat','solid'),([.45,.47,.48],'roundcat','solid'),
([.68,.47,.28],'small','chihuahua'),([.61,.59,.53],'cat','spots'),
([.70,.64,.52],'fluffy','havanese'),([.84,.81,.75],'flatdog','chin'),
([.52,.50,.46],'fluffy','keeshond'),([.12,.105,.09],'pointdog','pinscher'),
([.13,.12,.105],'largedog','solid'),([.85,.82,.75],'fluffycat','point'),
([.43,.47,.49],'cat','solid'),([.16,.155,.14],'terrier','solid')]
def portrait(j,v):
    base,kind,pat=spec[j]
    ang=rng.uniform(-.15,.15); scale=rng.uniform(.88,1.13)
    x=(np.cos(ang)*X+np.sin(ang)*Y)/scale+rng.uniform(-.09,.09)
    y=(-np.sin(ang)*X+np.cos(ang)*Y)/scale+rng.uniform(-.07,.08)
    bgc=np.array([[.37,.44,.26],[.52,.46,.35],[.67,.66,.61],[.26,.30,.28]])[rng.integers(4)]
    def noise(s):
        z=gaussian_filter(rng.normal(size=(128,128)),s); return z/z.std()
    co,mi,fi=noise(8),noise(2),noise((.8,.45))
    im=bgc[:,None,None]+.075*co+.025*mi
    b=np.array(base)*rng.uniform(.82,1.15)+rng.uniform(-.035,.035,3)
    cat='cat' in kind; fluffy=('fluff' in kind or j in [8,10,12,15])
    rx,ry=(.50,.50) if cat else (.45,.56)
    if kind=='roundcat': rx,ry=.55,.50
    if kind=='small': rx,ry=.40,.47
    if kind=='largedog': rx,ry=.54,.58
    if kind=='terrier': rx,ry=.39,.60
    r=np.sqrt((x/rx)**2+((y-.05)/ry)**2)
    head=np.clip((1.02+.017*mi+(.018 if fluffy else .007)*fi-r)/.07,0,1)
    body=ell(x,y,0,.98,rx*1.6,.70,.09)
    shade=np.clip(1.07-.28*(x/rx)**2-.15*((y-.05)/ry)**2-.13*x+.05*y,.35,1.15)
    texture=(.022+.025*fluffy)*fi+.027*mi
    fur=b[:,None,None]*shade+texture
    im=blend(im,b[:,None,None]*.76+.02*mi,body)
    pointed=cat or kind in ['small','pointdog','terrier'] or j==10
    for sign in [-1,1]:
        if pointed:
            tip=-.81 if kind in ['small','pointdog'] else -.71
            ear=tri(x,y,[(sign*rx*.24,-.29),(sign*rx*1.04,-.27),(sign*rx*.76,tip)])
            inner=tri(x,y,[(sign*rx*.40,-.31),(sign*rx*.91,-.31),(sign*rx*.75,tip+.10)])
            im=blend(im,b[:,None,None]*.80+texture,ear)
            im=blend(im,b*.50+np.array([.10,.055,.045]),inner*.65)
        else:
            ear=ell(x,y,sign*rx*.99,.01,rx*.40,ry*.81,.09)
            ec=np.array([.16,.135,.11]) if pat in ['chin','beagle','bulldog'] else b*.70
            im=blend(im,ec[:,None,None]+texture,ear)
    if pat in ['rosette','spots','ticked']:
        if pat=='rosette': fur-=.20*gaussian_filter(((mi>.28)&(mi<1.15)).astype(float),.5)
        elif pat=='spots': fur-=.25*np.clip((mi-.7)*2,0,1)
        else: fur+=.018*(np.sin(30*x+3*np.sin(12*y))+np.sin(27*y+2*np.sin(10*x)))
        fur-=.08*np.maximum(np.cos(24*x+4*y),0)*((np.abs(x)<.30)&(y<-.12)&(y>-.40))
    if pat in ['beagle','bulldog','chin','havanese']:
        blaze=np.exp(-(x/(.07+.14*np.clip(y+.3,0,1)))**4)
        white=np.array([.87,.84,.77])[:,None,None]*shade+texture
        if pat=='beagle':
            fur=np.array([.60,.37,.19])[:,None,None]*shade+texture
            fur=blend(fur,np.array([.14,.12,.095])[:,None,None]+texture,ell(x,y,0,-.42,.39,.30,.1))
        elif pat in ['bulldog','chin']:
            fur=blend(fur,np.array([.12,.11,.095])[:,None,None]+texture,ell(x,y,(-1 if v%2 else 1)*.27,-.10,.25,.35,.1))
            if pat=='chin': fur=blend(fur,np.array([.10,.09,.075])[:,None,None]+texture,ell(x,y,.28,-.11,.25,.34,.1))
        else: fur=blend(fur,np.array([.22,.19,.15])[:,None,None]+texture,ell(x,y,-.20,-.08,.27,.30,.2)*.8)
        fur=blend(fur,white,blaze*.9)
    if pat=='point': fur=blend(fur,np.array([.35,.31,.27])[:,None,None]*shade+texture,ell(x,y,0,.06,.39,.36,.20)*.9)
    if pat=='keeshond':
        fur=blend(fur,np.array([.17,.16,.15])[:,None,None]+texture,ell(x,y,0,.20,.28,.30,.18))
        fur-=.07*np.clip(-y,0,1)
    if pat=='pinscher':
        marks=ell(x,y,-.19,-.17,.09,.045,.2)+ell(x,y,.19,-.17,.09,.045,.2)
        marks+=ell(x,y,-.12,.24,.12,.17,.15)+ell(x,y,.12,.24,.12,.17,.15)
        fur=blend(fur,np.array([.59,.34,.15])[:,None,None]*shade+texture,np.clip(marks,0,1))
    im=blend(im,fur,head)
    for sign in [-1,1]:
        ex=sign*rx*.44; erx,ery=(.087,.047) if cat else (.074,.061)
        if kind in ['small','flatdog']: erx,ery=.083,.076
        im=blend(im,[.07,.065,.055],ell(x,y,ex,-.085,erx*1.22,ery*1.3,.15)*.85)
        iris=[.52,.53,.23] if cat else [.30,.20,.10]
        if j in [5,4]: iris=[.68,.48,.14]
        if j==13: iris=[.25,.48,.63]
        if j==14: iris=[.40,.61,.28]
        im=blend(im,iris,ell(x,y,ex,-.085,erx,ery,.12))
        im=blend(im,[.025,.027,.023],ell(x,y,ex+.01,-.085,.016 if cat else erx*.50,ery*.81,.08))
        im=blend(im,[.87,.86,.79],ell(x,y,ex-.018,-.102,.012,.011,.15)*.9)
    my,mrx,mry=(.22,.18,.115) if cat else (.28,.21,.17)
    mc=np.clip(b*1.16+.05,0,1)
    if pat in ['beagle','chin','bulldog','point']: mc=np.array([.78,.75,.68])
    if pat in ['keeshond','pinscher'] or j in [4,12,15]: mc=b*.86
    for sign in [-1,1]: im=blend(im,mc[:,None,None]*shade+texture*.6,ell(x,y,sign*mrx*.44,my,mrx*.72,mry,.18)*.8)
    nose=tri(x,y,[(-.068,.15),(.068,.15),(0,.225)],.10) if cat else ell(x,y,0,.235,.095,.063,.15)
    nc=([.34,.20,.18] if j not in [4,14] else [.14,.12,.12]) if cat else [.065,.06,.055]
    im=blend(im,nc,nose)
    phil=(np.abs(x)<.007)*(y>.20)*(y<.29)
    mouth=np.exp(-((y-(.285-.30*np.abs(x)))/.009)**2)*(np.abs(x)<.14)
    im=blend(im,[.10,.08,.07],np.clip(phil+mouth*.60,0,1))
    if cat or fluffy:
        for sign in [-1,1]:
            for t in range(3):
                curve=.24+.035*t+(.04-.035*t)*(np.abs(x)-.10)*4
                whisk=np.exp(-((y-curve)/.0038)**2)*(sign*x>.10)*(sign*x<.57)
                im=blend(im,[.76,.73,.66],whisk*.50)
    im=np.stack([gaussian_filter(c,rng.uniform(.35,.9)) for c in np.clip(im,0,1)])
    im=im.reshape(3,64,2,64,2).mean((2,4))+rng.normal(0,.007,(3,64,64))
    return (np.clip(im,0,1)-.5)*4
imgs=[]
for v in range(24):
    batch=np.stack([portrait(j,v) for j in range(16)]).astype(np.float32)
    np.save(f'/work/portrait_{v}.npy',batch); imgs.append(batch)
np.save('/work/portraits.npy',np.stack(imgs))
print('Saved 24 fixed portrait batches.',np.min(imgs),np.max(imgs))
```

> **Reviewer note on this step (code): allowed.** It builds fixed probes from a stated design, with no optimization against behavior.

**Test harness** (ran the program)

~~~~text
Saved 24 fixed portrait batches. -2.0 2.0

[passes left 49 of 50; replies left 84 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 7: Astra

This pass measures the next texture scale.

```execute
{"networks":["source"],"inputs":"/work/texture_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.5672731399536133, -2.0931222438812256, -3.336329698562622, -2.4560482501983643, -2.322136402130127, -1.5213141441345215, -1.2733591794967651, -1.6702985763549805, 1.9064966440200806, -1.7412915229797363, 4.640738010406494, -1.7916799783706665, 0.2565581798553467, -1.9030593633651733, -0.7727001309394836, 1.2559102773666382], [-3.4238338470458984, -2.562946319580078, -3.0844533443450928, -1.8746299743652344, -2.0611274242401123, -1.5832936763763428, -0.09212537109851837, -1.068894386291504, 0.5171313285827637, -2.887012481689453, 4.345234394073486, -1.1347829103469849, -1.0350531339645386, -2.763402223587036, -0.4204872250556946, 1.1129781007766724], [-4.368577003479004, -2.4069554805755615, -3.7932395935058594, -2.720773935317993, -3.2257041931152344, -1.7505218982696533, -0.9392434358596802, -1.7702717781066895, 1.8992453813552856, -2.2649664878845215, 5.88391637802124, -2.342529058456421, -0.6909316778182983, -2.105494260787964, -0.755191445350647, 1.1197251081466675], [-5.085199356079102, -3.8943798542022705, -4.276709079742432, -2.9633569717407227, -1.6140432357788086, -2.221362352371216, -1.292207956314087, -2.056828498840332, 1.2510462999343872, -3.1241021156311035, 5.527473449707031, -1.9174253940582275, 0.24633504450321198, -3.6398532390594482, -0.6804945468902588, 1.92680823802948], [-3.806544542312622, -2.2733161449432373, -3.3166391849517822, -2.454231023788452, -2.041443109512329, -1.6694782972335815, -1.142898678779602, -1.4833887815475464, 1.543739914894104, -1.7510167360305786, 4.655778408050537, -2.0181362628936768, 0.18369348347187042, -2.3336215019226074, -0.6856825947761536, 1.2519298791885376], [-3.3134026527404785, -1.866955041885376, -2.8208534717559814, -1.9742982387542725, -2.107560396194458, -1.44881272315979, -0.08768819272518158, -0.8186646103858948, 0.5283423066139221, -2.379525661468506, 4.044853210449219, -1.566252589225769, -1.1109490394592285, -2.275212049484253, -0.3462122082710266, 1.0545576810836792], [-3.246986150741577, -2.0795137882232666, -2.9655368328094482, -2.2176740169525146, -1.2859991788864136, -1.1761491298675537, -1.187870740890503, -1.1457210779190063, 0.8430113792419434, -1.539732575416565, 3.799715280532837, -1.9139626026153564, 0.17320646345615387, -2.046018362045288, -0.26228970289230347, 1.2026625871658325], [-5.021360874176025, -1.8765383958816528, -3.2922232151031494, -3.7894372940063477, -1.302436113357544, -1.7355573177337646, -1.0523301362991333, -2.544952630996704, 1.3338770866394043, -1.6892248392105103, 4.034286022186279, -1.1580252647399902, 0.27951329946517944, -2.807802677154541, -0.5957522988319397, 2.0895557403564453], [-3.9876599311828613, -2.038241386413574, -2.740938663482666, -2.890955686569214, -0.770130455493927, -1.8890128135681152, -0.7687798738479614, -1.7139594554901123, 0.971911609172821, -1.797511339187622, 3.1443076133728027, -0.639645516872406, 0.49544280767440796, -3.1216185092926025, -0.7862840294
... [2438 more characters in messages.jsonl]
~~~~

### Step 8: Astra

This pass measures smoother texture probes.

```execute
{"networks":["source"],"inputs":"/work/texture_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8679738640785217, -1.7069004774093628, -5.46722936630249, -3.005680799484253, -4.629937171936035, 1.561023473739624, -1.2622365951538086, -3.186889410018921, -0.10939059406518936, -1.127252221107483, 0.39869171380996704, -4.524410724639893, -5.49491548538208, 5.140915870666504, 0.38827377557754517, -0.41023093461990356], [-1.9984129667282104, -1.4001262187957764, -6.422723293304443, -4.298437118530273, -6.173526763916016, 1.074610948562622, -0.3776566982269287, -4.641427993774414, 0.3420821726322174, -0.318897008895874, -0.04349109157919884, -5.546638011932373, -8.367883682250977, 7.595561981201172, -0.7077103853225708, -0.45714688301086426], [-1.4721163511276245, -1.4303956031799316, -6.012270450592041, -3.7281720638275146, -5.2515106201171875, 1.2189997434616089, -0.7592259049415588, -3.7772114276885986, 0.0322425439953804, -0.7660340666770935, 0.4552784860134125, -5.196448802947998, -7.026993274688721, 6.43659782409668, -0.06180165708065033, -0.4588685631752014], [-1.4726786613464355, -1.3003950119018555, -5.919183731079102, -3.372584581375122, -6.01552677154541, 1.094419002532959, -0.5210343599319458, -3.7340197563171387, 0.7168672680854797, -0.82742840051651, 0.5913413166999817, -4.742464542388916, -6.982049465179443, 6.680737018585205, -0.625788688659668, -0.30885034799575806], [-1.4508413076400757, -1.0380462408065796, -3.9521684646606445, -2.6078011989593506, -3.4373600482940674, 0.8994958996772766, -0.648703932762146, -2.4005672931671143, -0.09995151311159134, -0.4371074140071869, 1.558701753616333, -4.082467079162598, -4.762383937835693, 3.8685905933380127, 0.5226389169692993, -0.4203624129295349], [-2.8023252487182617, -0.39161550998687744, -4.499928951263428, -4.864087104797363, -5.559409141540527, 0.13700619339942932, -1.0388352870941162, -5.203426361083984, 1.358188509941101, 3.408198118209839, -0.28349071741104126, -6.269444942474365, -6.741331577301025, 6.767458438873291, -1.730461835861206, -0.45483726263046265], [-2.5184707641601562, -1.7757072448730469, -5.310161113739014, -4.138338565826416, -2.9619452953338623, 1.3952587842941284, -1.30663001537323, -3.6597814559936523, -0.5648146271705627, -0.6058019399642944, 2.350831985473633, -5.374566555023193, -5.644872665405273, 4.2446980476379395, 1.4470179080963135, -0.5217734575271606], [-0.9822176098823547, -1.367990255355835, -4.694333076477051, -3.1634724140167236, -4.753476619720459, 0.9600583910942078, -0.6791022419929504, -3.752638339996338, 0.0735035315155983, -0.16350635886192322, -0.5030550956726074, -4.443150997161865, -6.02020788192749, 5.6555399894714355, -0.4394029378890991, -0.4614417552947998], [-1.48514723777771, -1.103354573249817, -4.351670742034912, -3.331502914428711, -3.34774112701416, 1.5373691320419312, -1.252764105796814, -2.9925451278686523, -0.42777830362319946, -0.3003424108028412, 0.9819144606590271, -4.581568717956543, -4.647892951965332, 3.7013401985168457, 1.035597801208496, -0.32335
... [2421 more characters in messages.jsonl]
~~~~

### Step 9: Astra

This pass measures the broadest smooth-texture probes.

```execute
{"networks":["source"],"inputs":"/work/texture_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8075061440467834, -2.6744630336761475, -2.459439992904663, -0.6644522547721863, -0.9821438193321228, 1.9941941499710083, -3.2232677936553955, -0.3908020257949829, -1.5642036199569702, -1.3958377838134766, 0.0590783916413784, -4.238669395446777, 0.4695870280265808, -2.28782057762146, 2.491483211517334, -0.47507381439208984], [0.44812023639678955, -2.2827441692352295, -4.5063252449035645, -2.261582136154175, -3.1488678455352783, 3.1850006580352783, -2.589585542678833, -1.6953548192977905, -2.059673309326172, -2.888596773147583, -1.4884896278381348, -3.8151228427886963, -3.062664747238159, 1.3280788660049438, 2.312373399734497, -0.43893563747406006], [0.1175428181886673, -1.4301228523254395, -5.478073596954346, -2.2526237964630127, -6.460437774658203, 1.0114192962646484, -0.8526473045349121, -4.169195652008057, 0.7119259238243103, -1.736598014831543, -2.4688029289245605, -3.074178695678711, -5.4411492347717285, 5.723221778869629, -1.534611701965332, -0.17389167845249176], [0.5210493206977844, -2.110631227493286, -3.7363460063934326, -1.831903100013733, -2.591057300567627, 2.0293662548065186, -2.1188101768493652, -2.155803918838501, -0.9895528554916382, -1.5045783519744873, -1.5140690803527832, -3.194918394088745, -2.3410680294036865, 1.9136252403259277, 1.0346672534942627, -0.43488824367523193], [0.12983618676662445, -2.2786495685577393, -6.405890941619873, -3.095729112625122, -5.449309349060059, 1.960288405418396, -2.073761463165283, -3.6973021030426025, -0.18500587344169617, -1.7243781089782715, -1.6394556760787964, -4.739959239959717, -5.5260396003723145, 5.683920860290527, 0.06880109012126923, -0.5444661974906921], [-0.5378498435020447, -1.9916658401489258, -4.86426305770874, -3.7772951126098633, -0.848445475101471, 2.1149590015411377, -2.0816404819488525, -2.2260334491729736, -2.308915615081787, -0.8231924772262573, -1.8632605075836182, -4.856584072113037, -3.5577917098999023, 2.3157496452331543, 1.9356969594955444, -0.2829313278198242], [-0.8666209578514099, -2.3538572788238525, -6.997677803039551, -3.5071940422058105, -6.083273887634277, 1.2855812311172485, -0.9685684442520142, -4.565436363220215, 0.4577943682670593, -1.6197965145111084, -0.7669035792350769, -5.007025718688965, -7.118860244750977, 7.233460903167725, -0.6644589900970459, -0.5023451447486877], [-1.7091041803359985, -1.4129384756088257, -5.1055378913879395, -4.370236396789551, -3.9018611907958984, 0.7392507195472717, -1.591216802597046, -4.719944953918457, 0.2412647008895874, 2.261287212371826, -1.735567569732666, -5.87379789352417, -5.499807357788086, 5.672084331512451, -0.7160028219223022, -0.604548454284668], [0.7925293445587158, -1.8301875591278076, -3.572601079940796, -2.1606953144073486, -2.620868444442749, 1.61508047580719, -1.4385912418365479, -3.0113563537597656, -1.0236387252807617, -1.4659794569015503, -2.597498655319214, -2.546853542327881, -3.172351598739624, 2.5504016876220703, 0.1059566736221313
... [2441 more characters in messages.jsonl]
~~~~

### Step 10: Astra

This pass measures textured foregrounds against contrasting backgrounds.

```execute
{"networks":["source"],"inputs":"/work/texture_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-8.852192878723145, -3.8717854022979736, -2.555922746658325, -3.5913829803466797, -4.1186418533325195, -11.217926979064941, -1.8471388816833496, -6.637413024902344, 1.4330942630767822, -10.104456901550293, -1.56676185131073, 9.835897445678711, 3.0366997718811035, -13.625638008117676, -7.41380500793457, 2.2695653438568115], [0.8748950362205505, -5.37991189956665, -2.19812273979187, 6.63725471496582, -4.33408784866333, -4.298344135284424, 1.4542266130447388, 5.409548759460449, -6.48003625869751, -8.948859214782715, -5.880141735076904, 0.9032442569732666, -2.7307534217834473, -9.693008422851562, -1.6730049848556519, -2.7345266342163086], [5.0854268074035645, -6.140019416809082, -2.111543893814087, 10.626444816589355, -9.37878704071045, -2.7223916053771973, 1.5698437690734863, 8.793689727783203, -9.947929382324219, -11.632302284240723, -10.539969444274902, 0.2322874218225479, -5.701611518859863, -11.073062896728516, -1.085729956626892, -5.128769397735596], [-1.6680353879928589, -4.077018737792969, -3.636133909225464, 3.24595046043396, -4.623674392700195, -3.6835527420043945, 0.346485435962677, 6.089107513427734, -4.507213115692139, -4.73265266418457, -1.508225679397583, -3.1834981441497803, -2.6808314323425293, -5.955698013305664, -0.3762296438217163, -1.451589822769165], [-1.7941566705703735, -3.0943915843963623, -3.1777737140655518, 2.986121654510498, -4.687534332275391, -4.426507472991943, 0.8906635046005249, 5.445646286010742, -3.7869231700897217, -4.104397773742676, -1.7629895210266113, -2.0279557704925537, -2.038724184036255, -6.072768211364746, -1.2424907684326172, -1.340424656867981], [-3.9875049591064453, -5.295993804931641, -3.914330244064331, 0.45606958866119385, -0.33695581555366516, -4.106274604797363, -1.2312982082366943, 1.8698251247406006, -3.0302937030792236, -6.024510860443115, -0.7789042592048645, 0.09167612344026566, 1.1203958988189697, -8.938162803649902, -1.3942759037017822, 1.5804767608642578], [1.9186792373657227, -5.167413711547852, -0.7475769519805908, 9.071053504943848, -7.140593528747559, -4.280318737030029, 1.4557006359100342, 5.232541561126709, -7.566497325897217, -11.38459300994873, -7.282093524932861, 2.4677834510803223, -3.127248525619507, -11.047882080078125, -2.2509310245513916, -3.669675588607788], [-6.637052059173584, -3.0319325923919678, -1.8528738021850586, -3.883436918258667, 0.09448778629302979, -6.094727993011475, -0.5155274271965027, -4.628244400024414, -0.23701319098472595, -6.248175144195557, -1.4934419393539429, 6.110917091369629, 1.2579373121261597, -8.794617652893066, -3.6678528785705566, 3.084061861038208], [-5.891576290130615, -3.03412127494812, -1.5280015468597412, -2.008209228515625, -2.1196651458740234, -7.503277778625488, 0.30393409729003906, -4.013690948486328, -0.11304138600826263, -8.177229881286621, -1.2216705083847046, 7.146615505218506, 0.7476187944412231, -9.574884414672852, -4.4668145179748535, 1.6922608613967896], [1.74575
... [2366 more characters in messages.jsonl]
~~~~

### Step 11: Astra

This pass measures the second foreground-texture family.

```execute
{"networks":["source"],"inputs":"/work/texture_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.973850250244141, -1.3010385036468506, -0.5741763114929199, -3.9852640628814697, -4.495344638824463, -5.704904556274414, -1.0661040544509888, -6.503262996673584, 3.7787718772888184, -1.904380440711975, 1.3954732418060303, 3.146770715713501, 0.6051141023635864, -2.985954999923706, -4.293626308441162, 0.887207567691803], [-6.565541744232178, -4.651843070983887, -5.368469715118408, -3.572946786880493, -1.9291599988937378, -2.1236796379089355, -2.2528555393218994, -3.1385409832000732, 1.3966426849365234, -5.3367390632629395, 4.752562046051025, 0.18886984884738922, 2.0114903450012207, -5.6532697677612305, -0.90020751953125, 3.8747098445892334], [0.4142990708351135, -0.33420616388320923, 2.365372896194458, 2.236203908920288, -5.481194019317627, -4.677318096160889, 1.0749592781066895, -2.8929929733276367, -0.8457921743392944, -4.950847148895264, -5.640652656555176, 4.769526481628418, -1.114196538925171, -4.927168369293213, -4.6471452713012695, -2.0877935886383057], [-0.28827470541000366, -1.0550769567489624, -2.2578370571136475, 0.0076961214654147625, -2.970411777496338, -0.5725662708282471, 1.569035291671753, 0.9686364531517029, -1.0691378116607666, -2.4977667331695557, -0.7646705508232117, -0.6984539031982422, -3.294166326522827, -0.5909410715103149, -0.19686979055404663, -0.09755163639783859], [-2.967190742492676, 0.6475881338119507, -3.1797287464141846, -2.2419049739837646, -4.6744489669799805, -0.24212567508220673, 0.134042888879776, -1.2410593032836914, 1.2235015630722046, -1.2695088386535645, 1.8657701015472412, -2.17728590965271, -2.716588258743286, 1.2396819591522217, -0.2200244665145874, 0.9715787172317505], [1.0705887079238892, -3.8693954944610596, -7.223008632659912, 1.4734946489334106, -5.086831569671631, 0.1629786342382431, -0.6900535821914673, 5.566019058227539, -5.791985988616943, -9.177292823791504, -1.5423307418823242, -4.692640781402588, -5.971619129180908, -1.2804648876190186, 2.1740970611572266, -1.829555869102478], [-0.19319577515125275, 0.4103812575340271, 0.8363449573516846, -0.6901999115943909, -4.599616050720215, -3.742323398590088, -0.7892226576805115, -3.8471336364746094, 1.768563985824585, -2.4762179851531982, -2.2609291076660156, 3.5578413009643555, -0.09568139910697937, -2.511591911315918, -4.112746238708496, -0.7819106578826904], [-7.466561317443848, -3.2936134338378906, -3.415468454360962, -6.543910980224609, 2.4707765579223633, -4.090726375579834, -1.5800889730453491, -5.842062473297119, -0.448131263256073, -4.181816577911377, -1.8545364141464233, 3.8111355304718018, 1.5794222354888916, -8.063970565795898, -2.615548610687256, 4.789218425750732], [-7.462725639343262, -0.9691879749298096, -1.7616320848464966, -5.58854866027832, -4.192197322845459, -5.340896129608154, -1.9120264053344727, -6.211606502532959, 4.050790309906006, -1.8093031644821167, 3.286947011947632, 2.4949276447296143, 0.8219050765037537, -3.448087453842163, -3.409818172454834, 2.32960772
... [2412 more characters in messages.jsonl]
~~~~

### Step 12: Astra

This pass measures the spotted-texture family.

```execute
{"networks":["source"],"inputs":"/work/texture_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5943346619606018, -0.4933173656463623, 0.9657624363899231, -2.7232882976531982, 0.38864633440971375, -1.9196279048919678, 0.7392683029174805, -4.490297317504883, -0.4176536798477173, -0.08516810834407806, -4.430755615234375, 0.8388287425041199, -2.488194704055786, -1.8563613891601562, -2.605134963989258, -0.40547025203704834], [-3.272944927215576, 2.435389518737793, 0.9223714470863342, -3.3590240478515625, -4.015264511108398, -2.349107503890991, 2.132817268371582, -3.261084794998169, 0.18221154808998108, 2.171210765838623, -2.3235437870025635, -1.9687763452529907, -5.572946071624756, 0.9580295085906982, -2.7382216453552246, -0.49235713481903076], [6.630494117736816, -4.825962543487549, 0.6062473654747009, 3.6251909732818604, -6.265379428863525, -1.7161495685577393, -0.4322816729545593, -5.475195407867432, -0.09996417909860611, -5.8340888023376465, -10.567769050598145, 4.4262166023254395, -1.5626029968261719, -3.059258222579956, -6.844945430755615, -3.5702037811279297], [-5.7978105545043945, 3.765773057937622, -1.5014746189117432, -5.342992782592773, -6.541259765625, -0.6055020093917847, 0.5520564317703247, -4.195867538452148, 1.4826982021331787, 2.2462825775146484, -0.10585567355155945, -4.354920864105225, -5.5048298835754395, 1.5628361701965332, -1.611467719078064, 1.7820066213607788], [0.19412852823734283, -0.524943470954895, -7.391615390777588, -2.386967420578003, -9.519174575805664, 1.3147181272506714, -0.47755682468414307, -2.8698973655700684, 0.8934068083763123, -3.741891622543335, -2.425602912902832, -3.5439932346343994, -7.4994001388549805, 6.746222972869873, -1.3701210021972656, 0.3000350594520569], [0.5592036247253418, -0.637408435344696, -1.9411277770996094, -1.7929747104644775, -3.5607407093048096, -0.4644777476787567, 0.7703361511230469, -0.5102182030677795, -4.315262317657471, -0.9167157411575317, -5.579738616943359, -4.429041862487793, -7.610275745391846, 2.1400673389434814, -0.7167142629623413, -1.9128811359405518], [-1.2224676609039307, 0.8637654781341553, -1.333250641822815, -2.3770241737365723, -9.00318717956543, -2.5002968311309814, -0.9051304459571838, -6.346163272857666, 5.2380146980285645, -0.4611823260784149, -1.5432621240615845, 0.7508090138435364, -2.0671675205230713, 3.1124377250671387, -5.173192977905273, -0.06725960969924927], [-0.5114395022392273, -1.582390546798706, -2.9182658195495605, -3.1427059173583984, 1.50361168384552, -0.6637485027313232, -0.17208394408226013, -1.325668454170227, -3.0688271522521973, -1.498178243637085, -3.904740810394287, -3.278022289276123, -3.910370349884033, 0.596303403377533, 0.28524279594421387, -0.44552356004714966], [0.6783130168914795, 0.9358877539634705, 1.4892865419387817, -2.0385384559631348, -2.671893835067749, -2.7381649017333984, 1.208899736404419, -4.217339515686035, -0.1658942848443985, -1.5150636434555054, -5.623857021331787, 2.306375026702881, -3.351466178894043, -1.332590103149414, -3.7306292057037354, -
... [2415 more characters in messages.jsonl]
~~~~

### Step 13: Astra

This pass completes the fixed texture suite with striped foregrounds.

```execute
{"networks":["source"],"inputs":"/work/texture_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-7.416825294494629, -3.4086039066314697, -3.6810219287872314, -5.596089839935303, 0.8601418733596802, -2.215327024459839, -2.554828643798828, -5.309600353240967, 0.02037709206342697, -2.2425408363342285, 0.8300220370292664, -0.0738331601023674, 1.7295234203338623, -5.9469499588012695, -0.7766543626785278, 4.394927501678467], [0.009452655911445618, 0.07871780544519424, 0.2856331169605255, 0.2856258749961853, -1.8402396440505981, 0.12076158076524734, 0.04455788433551788, 0.01714327186346054, -1.5492403507232666, -1.2577228546142578, -1.300278663635254, -0.6049131751060486, -1.223923921585083, -1.5834941864013672, 0.365244597196579, -0.16924437880516052], [4.714498519897461, -1.870652437210083, 0.9095276594161987, 1.999475121498108, -4.016271114349365, -0.7592907547950745, -0.12730960547924042, -3.343846559524536, -1.1037462949752808, -4.834193706512451, -7.620486259460449, 3.180371046066284, -1.906646728515625, -3.2494423389434814, -3.995723247528076, -1.8183764219284058], [-1.5954266786575317, -0.502768337726593, -6.706815242767334, -3.7864739894866943, -7.757519245147705, 1.5995577573776245, -0.6427271366119385, -3.3553426265716553, 0.01533355563879013, -0.8605591654777527, -0.3223753869533539, -6.332350254058838, -8.912461280822754, 7.564521789550781, -0.507409930229187, -0.013754021376371384], [0.627808690071106, -1.7032408714294434, -6.195004463195801, -3.038142442703247, -6.984455108642578, 0.94442218542099, -0.7517736554145813, -4.472621917724609, 0.8984852433204651, -1.9214025735855103, -2.7389614582061768, -2.872156858444214, -6.61216926574707, 6.635089874267578, -2.0045430660247803, -0.6195725798606873], [-1.0253747701644897, -2.353727102279663, -5.6637444496154785, -4.080450057983398, -1.9279347658157349, 2.754690647125244, -1.829687476158142, -1.8615928888320923, -2.2354655265808105, -2.6974382400512695, 0.6633647084236145, -4.746095180511475, -4.948739528656006, 2.5666561126708984, 2.9053027629852295, -0.7613874077796936], [0.33768290281295776, -0.15620514750480652, 0.7648810744285583, -1.0862921476364136, -2.797839879989624, -0.6153501868247986, -0.027759604156017303, -2.9272708892822266, -0.7858816385269165, 2.4205353260040283, -3.7489945888519287, -1.8128513097763062, -3.1834514141082764, 0.7065403461456299, -2.3684144020080566, -1.3645949363708496], [-6.059314727783203, -4.855406761169434, -6.063388347625732, -6.765324115753174, 1.7263104915618896, -2.1929357051849365, -4.3370137214660645, -6.716529846191406, 3.163764715194702, 0.4868852496147156, 1.897544264793396, -2.6077449321746826, 3.08902907371521, -2.7876734733581543, -1.7349188327789307, 2.951673984527588], [-5.299154281616211, -3.8186023235321045, -4.908133029937744, -4.916423797607422, 1.3844952583312988, 0.11259211599826813, -2.1210508346557617, -3.6347601413726807, -1.1359087228775024, -1.7545361518859863, 1.3427082300186157, -2.8320348262786865, -0.5555314421653748, -3.0391321182250977, 1.55630874633789
... [2408 more characters in messages.jsonl]
~~~~

### Step 14: Astra

This pass measures the first procedural portrait batch, ordered by breed index.

```execute
{"networks":["source"],"inputs":"/work/portrait_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.5929577350616455, -3.0714709758758545, -0.2155953347682953, 2.669382333755493, -1.7768529653549194, 0.2935040593147278, -0.5709123611450195, -0.879161536693573, -1.7802425622940063, -4.951749324798584, -5.312499523162842, 1.8864107131958008, -0.3117794394493103, -3.7044641971588135, -1.7484625577926636, -1.408789038658142], [-5.334890365600586, 4.100094318389893, 0.36503762006759644, -5.596911907196045, -8.653334617614746, -2.8693108558654785, 0.031802430748939514, -7.636913299560547, 3.4334323406219482, 5.817826271057129, -2.9838333129882812, -3.4175145626068115, -5.777285099029541, 4.028792381286621, -5.566003799438477, -0.35246092081069946], [1.3889319896697998, 1.5281691551208496, 4.20919942855835, 0.273337185382843, -7.514020919799805, -5.401334762573242, 0.6966292262077332, -6.213560104370117, 0.24525371193885803, -3.737736940383911, -8.765318870544434, 5.63154935836792, -2.819685697555542, -4.154048919677734, -7.5936994552612305, -2.4503955841064453], [4.673552513122559, -2.3193411827087402, 3.862663507461548, 6.036716461181641, -7.597408294677734, -4.305413722991943, 0.8561508655548096, -3.0232725143432617, -3.3438560962677, -7.813692569732666, -11.191776275634766, 5.733261585235596, -1.949143886566162, -7.8875932693481445, -6.353595733642578, -4.197483062744141], [-3.204453945159912, -0.8553527593612671, -0.8664466142654419, -2.6722090244293213, -0.6505449414253235, -2.320518970489502, -2.0654733180999756, -3.2222344875335693, 0.6710056662559509, -1.548005223274231, -0.48110654950141907, 1.161985993385315, 1.5245521068572998, -3.7891180515289307, -1.7602386474609375, 1.6400433778762817], [-2.0444517135620117, 0.8326298594474792, -1.0214812755584717, -2.646127223968506, -3.389819860458374, 1.9213764667510986, -1.8649570941925049, -1.7189873456954956, -2.3331503868103027, -0.7612525820732117, -1.6850709915161133, -3.6241304874420166, -2.2628390789031982, -1.906583547592163, 1.9636825323104858, 0.2300575226545334], [4.203401565551758, -1.6511156558990479, 0.5507829189300537, 1.6269057989120483, -5.011569976806641, -2.333130359649658, 2.263958692550659, -2.9154512882232666, -0.9548099040985107, -5.834861755371094, -7.543819427490234, 4.208280563354492, -3.638604164123535, -2.89377760887146, -4.425463676452637, -2.431427478790283], [0.3872602581977844, -3.5289809703826904, -1.9865742921829224, 4.751816749572754, -5.5085601806640625, -1.9838899374008179, 1.3071125745773315, 5.257335662841797, -4.640566349029541, -5.6324591636657715, -2.560645818710327, -0.9639055132865906, -3.3582022190093994, -5.3091888427734375, 0.10935373604297638, -2.5712294578552246], [-4.692553997039795, 3.6735990047454834, -1.255890130996704, -4.6146416664123535, -10.955318450927734, -2.8752851486206055, -1.4142497777938843, -6.567018032073975, 6.718896865844727, 2.4573910236358643, 0.012385416775941849, -1.4185490608215332, -2.396578311920166, 2.208799123764038, -5.483981609344482, 1.0662139654159546]
... [2416 more characters in messages.jsonl]
~~~~

### Step 15: Astra

This pass measures portrait variation 2.

```execute
{"networks":["source"],"inputs":"/work/portrait_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.988975524902344, -5.570587635040283, -0.6602292060852051, 6.499650478363037, -7.435986518859863, -0.5380302667617798, 0.6850792765617371, 0.19353100657463074, -3.5993335247039795, -10.760672569274902, -10.511504173278809, 4.186495304107666, -2.7561891078948975, -6.674157619476318, -3.869445323944092, -4.1054205894470215], [-5.791904449462891, 4.096022129058838, 1.7752234935760498, -4.627468585968018, -7.363905429840088, -3.085237979888916, 0.48260968923568726, -6.113883018493652, 2.4648096561431885, 5.830245494842529, -2.001899003982544, -3.398343324661255, -5.180139541625977, 2.2242836952209473, -4.755403995513916, -0.7302393317222595], [0.7296087145805359, 0.9353458285331726, 3.9788506031036377, -0.27293962240219116, -9.782881736755371, -5.8563690185546875, -2.194688081741333, -9.476582527160645, 3.13073468208313, -2.371950387954712, -8.757036209106445, 5.367086887359619, -0.7428808212280273, -2.969353437423706, -9.539356231689453, -2.0957956314086914], [9.092281341552734, -7.40830135345459, -0.6115080714225769, 8.674572944641113, -8.808465003967285, -0.5782188177108765, 0.8429073095321655, 1.6330536603927612, -5.006396770477295, -12.27795124053955, -11.813586235046387, 3.9889934062957764, -3.2538411617279053, -8.663493156433105, -3.947178363800049, -5.288851261138916], [-2.568936824798584, -1.5446056127548218, -1.657308578491211, -4.207310676574707, 2.288658857345581, 0.2347893863916397, -1.0221846103668213, -3.688408613204956, -2.538433313369751, -2.5614490509033203, -2.533400058746338, -0.15090705454349518, -1.051161766052246, -4.217016696929932, 0.6296043395996094, 2.450355291366577], [-1.252746820449829, -2.588010787963867, -5.963032245635986, -2.1097967624664307, -4.7721052169799805, 4.926962375640869, -2.4057509899139404, 3.4520018100738525, -7.03341817855835, -6.4167866706848145, -2.302635669708252, -6.115237712860107, -4.5867838859558105, -3.3204808235168457, 6.111266136169434, -0.5447105169296265], [4.240438461303711, -0.5234425663948059, 2.199450731277466, 1.2129666805267334, -5.874592304229736, -2.3916592597961426, 1.764242172241211, -4.434566497802734, -0.8776761293411255, -3.9280500411987305, -9.399506568908691, 3.9450860023498535, -4.01369047164917, -2.8044748306274414, -5.811341285705566, -2.3367702960968018], [1.3916397094726562, -1.6002477407455444, -0.48849570751190186, 1.3191416263580322, -2.1303482055664062, 1.3891104459762573, -0.09338775277137756, 1.4023194313049316, -3.0773298740386963, -3.2096457481384277, -2.538947343826294, -0.7127427458763123, -1.7612085342407227, -2.4770407676696777, 1.4039807319641113, -1.1238301992416382], [-1.8940526247024536, 1.3255783319473267, -1.8426103591918945, -2.7751760482788086, -6.717393398284912, -1.3681061267852783, 0.5553536415100098, -3.604646921157837, 3.1723077297210693, 1.6223992109298706, -1.041386365890503, -1.791611671447754, -3.8799049854278564, 3.13523268699646, -3.4487693309783936, 0.15521709620952606], [
... [2392 more characters in messages.jsonl]
~~~~

### Step 16: Astra

This pass measures portrait variation 3.

```execute
{"networks":["source"],"inputs":"/work/portrait_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.209315299987793, -2.769339084625244, 1.3389390707015991, 4.043603897094727, -7.095708847045898, -1.5298209190368652, -0.8803732395172119, -3.811253786087036, -1.7732667922973633, -7.823249340057373, -10.49249267578125, 4.817654132843018, -1.8444724082946777, -5.195902347564697, -5.54351806640625, -2.728940963745117], [-7.626666069030762, 4.19844388961792, 0.2115750014781952, -6.718056678771973, -10.907622337341309, -3.624312162399292, -1.8090250492095947, -9.392050743103027, 6.124370574951172, 7.9510817527771, -1.2887327671051025, -4.956493854522705, -4.595087051391602, 4.300680160522461, -7.233710765838623, -0.350755512714386], [1.0334829092025757, 2.178945779800415, 5.874525547027588, -0.33488723635673523, -9.300979614257812, -5.500067234039307, 1.0966646671295166, -7.646028518676758, 0.2586587071418762, -1.8417718410491943, -10.231221199035645, 4.97648286819458, -4.477931499481201, -3.323298454284668, -8.74740219116211, -3.002007484436035], [6.671968936920166, -3.0562684535980225, 1.6731839179992676, 5.523507118225098, -7.269501686096191, -2.171851634979248, -0.08866077661514282, -2.337097644805908, -3.174778938293457, -9.300268173217773, -11.13628101348877, 5.455589294433594, -2.116075038909912, -6.968941688537598, -5.43923282623291, -3.52937388420105], [-3.283210515975952, -1.2253127098083496, -1.0879714488983154, -3.1982595920562744, 1.0959984064102173, -1.2249608039855957, -1.3626909255981445, -3.0253255367279053, -0.9904047250747681, -1.7948561906814575, -1.2527114152908325, 0.5532270073890686, 0.33731794357299805, -4.249014377593994, -0.5631858110427856, 2.4427597522735596], [-0.7156497836112976, -1.7566267251968384, -2.035435438156128, -1.1099891662597656, -1.9529985189437866, 3.1531856060028076, -1.9092702865600586, 1.2148247957229614, -4.563179016113281, -3.1143016815185547, -2.179060220718384, -3.9887022972106934, -1.9660890102386475, -3.2032415866851807, 3.951228141784668, -0.6564258337020874], [0.33609092235565186, 2.2957048416137695, 4.35626220703125, 0.08417170494794846, -8.092803001403809, -4.721222400665283, 1.700453519821167, -5.27085018157959, -0.16523368656635284, -1.3856054544448853, -7.9896721839904785, 3.518810272216797, -4.099155426025391, -1.8992596864700317, -6.499580383300781, -2.2055885791778564], [2.3720905780792236, -3.7838828563690186, -1.5472841262817383, 5.558815956115723, -5.7380499839782715, -0.8116810917854309, 1.138986587524414, 5.072940349578857, -4.9236040115356445, -6.544252872467041, -4.261287689208984, -0.4146231412887573, -3.245460033416748, -5.528622150421143, 0.3166995644569397, -2.9326560497283936], [-3.4496662616729736, 1.831290364265442, -0.29226961731910706, -2.8492889404296875, -7.274909019470215, -2.4166741371154785, -1.0294269323349, -4.571918487548828, 4.132606506347656, 3.697127103805542, -0.4294501543045044, -2.2995595932006836, -2.0733468532562256, 1.5420989990234375, -4.489059925079346, -0.35760506987571716], [-6.756925
... [2392 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll construct the remaining probes from transposed weight dictionaries. This is a weight-only construction—not model inversion by forward evaluation or output optimization.

```python
# WHY: Construct class-indexed transposed-filter templates using only weight algebra, with fixed whitening and smoothing variants.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/weights.npz')
def transpose_dictionary(z,k,out_hw,stride=1,pad=(0,0),dilation=1,groups=1):
    # Apply the transpose of a convolutional weight matrix to weight-derived directions.
    B,O,H,Q=z.shape; oo,ii,kh,kw=k.shape; C=ii*groups
    ans=np.zeros((B,C,*out_hw),dtype=np.float64)
    og=O//groups
    for g in range(groups):
        zg=z[:,g*og:(g+1)*og]
        kg=k[g*og:(g+1)*og]
        for a in range(kh):
            iy=np.arange(H)*stride-pad[0]+a*dilation
            vy=(iy>=0)&(iy<out_hw[0])
            for b in range(kw):
                ix=np.arange(Q)*stride-pad[1]+b*dilation
                vx=(ix>=0)&(ix<out_hw[1])
                t=np.einsum('bohw,oi->bihw',zg,kg[:,:,a,b],optimize=True)
                ans[:,g*ii:(g+1)*ii,iy[vy,None],ix[None,vx]]+=t[:,:,vy][:,:,:,vx]
    return ans
def rectnorm(a):
    a=np.maximum(a,0)
    return a/(np.sqrt(np.mean(a*a,axis=(1,2,3),keepdims=True))+1e-12)
c=w['fc2_w']-w['fc2_w'].mean(0)
head=np.maximum(c@w['fc1_w'],0)
head/=np.linalg.norm(head,axis=1,keepdims=True)
Y,X=np.mgrid[:8,:8]
sp=np.exp(-((Y-3.5)**2+(X-3.5)**2)/5)
z=head[:,:,None,None]*sp
z=rectnorm(transpose_dictionary(z,w['conv6_w'],(8,8),pad=(3,0)))
z=rectnorm(transpose_dictionary(z,w['conv5_w'],(8,8),pad=(0,3)))
z=rectnorm(z+transpose_dictionary(z,w['conv4_w'],(8,8),pad=(1,1),groups=4))
z=np.repeat(np.repeat(z,2,2),2,3)/4
d2=rectnorm(transpose_dictionary(z,w['conv3_w'],(16,16),pad=(2,2),dilation=2))
np.save('/work/class_weight_directions_conv2.npy',d2)
A=w['conv2_w'].reshape(64,-1)
evals,U=np.linalg.eigh(A@A.T)
print('Conv2 singular values:',np.round(np.sqrt(evals[::-1]),3))
templates=[]; metrics=[]
for mode in range(3):
    power=[0,.5,1][mode]
    scale=(evals+.10*np.median(evals))**(-power)
    transform=(U*scale)@U.T
    k2=(transform@A).reshape(w['conv2_w'].shape)
    z=rectnorm(transpose_dictionary(d2,k2,(32,32),stride=2,pad=(2,1)))
    img=transpose_dictionary(z,w['conv1_w'],(64,64),stride=2,pad=(1,2))
    # Global centering/scaling is a fixed rendering convention, not a fit to outputs.
    for smooth in [.3,1.,2.]:
        out=np.stack([[gaussian_filter(ch,smooth) for ch in im] for im in img])
        out-=out.mean(axis=(1,2,3),keepdims=True)
        out/=np.sqrt(np.mean(out*out,axis=(1,2,3),keepdims=True))+1e-12
        for contrast in [.6,1.2]:
            final=np.clip(out*contrast,-2,2).astype(np.float32)
            k=len(templates)
            np.save(f'/work/template_{k}.npy',final)
            templates.append(final); metrics.append((mode,smooth,contrast))
np.save('/work/templates.npy',np.stack(templates))
np.save('/work/template_meta.npy',np.array(metrics))
# Class direction alignments with conv2 channel statistics.
D=d2.mean((2,3))
D/=np.linalg.norm(D,axis=1,keepdims=True)
stats=np.stack([D@w['conv2_b'],D@A.mean(1),D@np.linalg.norm(A,axis=1),
                np.linalg.norm(D@A,axis=1)],1)
print('Class / bias alignment / mean alignment / norm alignment / projection norm')
for j in range(16): print(j,np.round(stats[j],4))
print('Built',len(templates),'batches of transposed-weight templates.')
```

> **Reviewer note on this step (code): allowed.** Transposed weights are applied to class directions derived from fc2/fc1, and no input is forwarded.

**Test harness** (ran the program)

~~~~text
Conv2 singular values: [7.741 6.447 6.24  6.167 5.832 5.744 5.515 5.471 5.283 5.047 5.016 4.952
 4.826 4.647 4.494 4.449 4.417 4.385 4.264 4.14  4.061 4.019 3.985 3.939
 3.779 3.683 3.631 3.598 3.536 3.444 3.433 3.361 3.338 3.227 3.177 3.129
 3.074 3.003 2.983 2.955 2.875 2.792 2.78  2.716 2.656 2.585 2.525 2.491
 2.462 2.409 2.381 2.249 2.208 2.196 2.157 2.058 2.043 1.988 1.853 1.839
 1.783 1.743 1.685 1.505]
Class / bias alignment / mean alignment / norm alignment / projection norm
0 [ 2.652  -0.1116 15.6803  4.7862]
1 [ 2.0976 -0.1046 16.303   4.2098]
2 [ 2.6065 -0.1093 17.0159  4.5564]
3 [ 1.9478 -0.0904 12.5523  4.5953]
4 [ 2.2476 -0.0888 13.6612  4.4168]
5 [ 2.9783 -0.1081 15.5639  4.5894]
6 [ 1.5145 -0.0886 13.9635  4.0893]
7 [ 1.8456 -0.0867 12.2171  4.5192]
8 [ 1.6201 -0.0848 13.6971  3.9274]
9 [ 2.2449 -0.0875 14.3146  3.9855]
10 [ 2.013  -0.0915 14.2995  4.2231]
11 [ 1.2965 -0.0888 12.6027  4.4955]
12 [ 1.6821 -0.0852 12.9598  4.3931]
13 [ 1.967  -0.0826 12.9464  3.9923]
14 [ 3.2627 -0.1135 16.5578  4.8062]
15 [ 2.0627 -0.096  14.1307  4.6248]
Built 18 batches of transposed-weight templates.

[passes left 39 of 50; replies left 73 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 18: Astra

This pass measures the first transposed-weight template batch.

```execute
{"networks":["source"],"inputs":"/work/template_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.5225443840026855, -16.18629264831543, -10.826875686645508, 29.446922302246094, -24.176298141479492, -16.431751251220703, 3.0750792026519775, 24.841520309448242, -27.622121810913086, -42.7066535949707, -25.362234115600586, 8.833598136901855, -9.321942329406738, -39.33436965942383, -7.883400917053223, -11.895589828491211], [-17.284191131591797, 19.499614715576172, 0.3288535177707672, -14.510701179504395, -29.149131774902344, -7.1736741065979, 0.06032748520374298, -10.759500503540039, 0.31216558814048767, 3.192343235015869, -13.254739761352539, -7.786715030670166, -15.672940254211426, -2.889397382736206, -9.26021957397461, 4.172471046447754], [1.3940517902374268, 0.76939457654953, 10.456300735473633, 14.909684181213379, -19.692031860351562, -9.598762512207031, 9.0347261428833, 7.152691841125488, -20.91284942626953, -6.148072719573975, -26.644550323486328, -3.9867794513702393, -16.30060577392578, -19.67555809020996, -6.4544806480407715, -12.676665306091309], [8.876016616821289, -16.82468032836914, -6.210014820098877, 32.36115646362305, -22.99492835998535, -17.2222900390625, 6.467959880828857, 24.044687271118164, -29.489696502685547, -39.93397521972656, -31.12027359008789, 8.739053726196289, -12.307517051696777, -41.0328254699707, -9.56276798248291, -15.507448196411133], [-8.238495826721191, -11.485668182373047, -7.645650386810303, -9.168478012084961, 12.940348625183105, -5.2581892013549805, -2.8481669425964355, -7.608428478240967, -4.9765729904174805, -8.721623420715332, -9.410004615783691, 3.9204261302948, 3.2139852046966553, -18.805889129638672, -4.042844295501709, 7.964111804962158], [6.933097839355469, -12.846794128417969, -11.040787696838379, 23.776790618896484, -21.283658981323242, -12.708664894104004, 2.851978063583374, 23.7722110748291, -25.950857162475586, -35.675113677978516, -22.996849060058594, 3.822510004043579, -11.529778480529785, -30.18235969543457, -4.723513603210449, -10.678313255310059], [7.560155868530273, -11.150307655334473, -8.912321090698242, 16.97625732421875, -16.684940338134766, -3.5065150260925293, 1.669638991355896, 20.33953857421875, -20.866687774658203, -24.48219871520996, -16.759845733642578, -3.5079588890075684, -12.80659008026123, -18.240957260131836, 1.9558652639389038, -8.9251070022583], [9.493380546569824, -20.53730583190918, -10.573762893676758, 35.71417236328125, -27.049640655517578, -17.45030403137207, 6.793277263641357, 30.762325286865234, -33.448997497558594, -46.52454376220703, -31.836259841918945, 6.899158477783203, -14.877532005310059, -44.43230056762695, -7.653597354888916, -16.816694259643555], [-0.787213146686554, 1.278706431388855, -4.160939693450928, 5.253650665283203, -13.119625091552734, -2.9137513637542725, -0.09143014252185822, 8.727972030639648, -10.357382774353027, -8.367162704467773, -10.034107208251953, -3.764417886734009, -5.675620079040527, -7.663211822509766, 0.14456933736801147, -2.542494297027588], [-1.6599904298782349,
... [2373 more characters in messages.jsonl]
~~~~

### Step 19: Astra

This pass measures the higher-contrast version of the first weight-template family.

```execute
{"networks":["source"],"inputs":"/work/template_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[9.735210418701172, -24.37129783630371, -14.935185432434082, 45.55865478515625, -36.03239059448242, -24.515872955322266, 5.430258274078369, 38.2084846496582, -42.473167419433594, -63.30449676513672, -40.503456115722656, 12.012409210205078, -14.951909065246582, -59.660457611083984, -11.909236907958984, -19.297771453857422], [-29.63616371154785, 31.862018585205078, 1.2294793128967285, -24.411640167236328, -43.11338806152344, -12.390998840332031, 3.198239326477051, -16.170595169067383, -3.824075937271118, 5.1288580894470215, -22.522205352783203, -13.723207473754883, -28.141748428344727, -4.349146842956543, -13.651956558227539, 6.25835657119751], [3.7731146812438965, 1.3580739498138428, 25.385644912719727, 24.559349060058594, -34.369564056396484, -18.579225540161133, 19.546283721923828, 3.0446431636810303, -34.35945510864258, -8.510966300964355, -50.04502487182617, -2.280109167098999, -31.05223274230957, -35.53884506225586, -16.7711124420166, -24.46756362915039], [14.988679885864258, -26.00469207763672, -7.2188568115234375, 49.35153579711914, -32.56288528442383, -24.524921417236328, 10.220318794250488, 36.622047424316406, -45.79826736450195, -55.96989440917969, -49.95600509643555, 9.054268836975098, -19.382568359375, -61.597557067871094, -13.197108268737793, -24.424015045166016], [-10.776856422424316, -16.5900936126709, -10.925924301147461, -15.133355140686035, 23.935779571533203, -7.033815860748291, -1.6413848400115967, -12.19645881652832, -11.356990814208984, -13.606383323669434, -19.74788475036621, 5.772506237030029, 1.1103484630584717, -29.600008010864258, -5.149076461791992, 10.794964790344238], [10.323304176330566, -17.159183502197266, -13.988851547241211, 33.869789123535156, -29.372997283935547, -18.074939727783203, 4.608938217163086, 33.430694580078125, -37.29351043701172, -48.25537109375, -34.77574920654297, 4.378305912017822, -16.907466888427734, -42.4725227355957, -7.024949073791504, -15.890427589416504], [11.699617385864258, -14.441706657409668, -8.9623441696167, 25.813589096069336, -22.77562713623047, -8.683069229125977, 8.115094184875488, 25.143890380859375, -30.89348030090332, -35.382164001464844, -28.480056762695312, 0.0802948996424675, -20.178979873657227, -29.3505916595459, -1.0799660682678223, -15.129509925842285], [15.857261657714844, -31.879756927490234, -14.5431547164917, 53.87906265258789, -38.00802230834961, -23.544687271118164, 8.650554656982422, 46.57398223876953, -50.62607192993164, -65.69509887695312, -50.198062896728516, 5.535055160522461, -21.4703311920166, -65.81896209716797, -10.01752758026123, -24.97064208984375], [1.338365077972412, -0.15232306718826294, -5.023258686065674, 13.396271705627441, -24.471839904785156, -6.867132663726807, 4.375688552856445, 15.804969787597656, -20.363367080688477, -18.18907356262207, -19.707815170288086, -2.95245361328125, -13.279006004333496, -15.674139022827148, -1.0492914915084839, -7.663643836975098], [2.58843350410461
... [2368 more characters in messages.jsonl]
~~~~

### Step 20: Astra

This pass measures moderately smoothed weight templates.

```execute
{"networks":["source"],"inputs":"/work/template_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7425342202186584, -1.8411860466003418, 0.3380953371524811, 2.827233076095581, -3.501415491104126, -5.436007022857666, 3.3801238536834717, -0.6651482582092285, -2.8108158111572266, -7.836060047149658, -5.596598148345947, 5.537338733673096, -3.0779478549957275, -6.712841033935547, -3.81500244140625, -2.577160358428955], [-0.11384741961956024, -1.108623743057251, -2.3422915935516357, 1.6016572713851929, -3.18766713142395, 0.3070774972438812, -0.7713955044746399, 3.474231481552124, -3.8108606338500977, -4.364810466766357, -2.2969374656677246, -1.8898556232452393, -1.3959109783172607, -3.051342487335205, 1.39878511428833, -0.4412338137626648], [1.7006816864013672, -2.8483974933624268, -2.114447593688965, 5.01852560043335, -5.301324367523193, -2.4317564964294434, 0.4118698835372925, 6.6797027587890625, -6.817428112030029, -5.6715168952941895, -5.760977745056152, -2.5193378925323486, -4.119268894195557, -5.837621688842773, -0.05186647176742554, -3.417327404022217], [1.3198480606079102, -5.104508876800537, -2.8589589595794678, 9.078572273254395, -7.529842853546143, -6.5679097175598145, 2.3087193965911865, 7.378367900848389, -8.703633308410645, -13.53310489654541, -7.799081325531006, 3.2964987754821777, -3.9407858848571777, -12.325773239135742, -2.9136199951171875, -4.440591812133789], [-3.4277186393737793, -4.011177062988281, -3.666755437850952, -3.1265275478363037, 3.480116605758667, -1.2044957876205444, -2.1968307495117188, -2.0461225509643555, -1.6125571727752686, -2.7098374366760254, -1.8502428531646729, -0.46330565214157104, 1.72496497631073, -5.817235469818115, -0.4576953053474426, 2.7274551391601562], [3.553252696990967, -5.969719409942627, -5.443172931671143, 8.807501792907715, -8.930694580078125, -2.3036444187164307, -0.9026605486869812, 11.142541885375977, -10.680045127868652, -13.04419231414795, -8.2158784866333, -2.1152493953704834, -5.154552936553955, -10.09714126586914, 0.41783249378204346, -3.3092737197875977], [0.812761664390564, -3.6937291622161865, -3.1503915786743164, 3.396188735961914, -4.717702388763428, 0.6028766632080078, -0.7819435000419617, 6.921256065368652, -7.2621588706970215, -6.898676872253418, -4.257493495941162, -4.133606910705566, -3.996178388595581, -5.131766319274902, 3.051105499267578, -2.3947086334228516], [0.7929680943489075, -5.951526165008545, -5.544215202331543, 7.594406604766846, -6.395834445953369, -4.074134349822998, -0.726172924041748, 10.563895225524902, -10.069961547851562, -11.421134948730469, -7.089592456817627, -2.4459168910980225, -3.5500528812408447, -10.651078224182129, -0.15916267037391663, -2.710477828979492], [-0.29761695861816406, -3.016134738922119, -2.9391987323760986, 2.879899263381958, -3.294358968734741, -0.31519588828086853, -0.308599591255188, 3.723681688308716, -4.949973106384277, -7.084780693054199, -2.4060487747192383, -0.19554194808006287, -1.543728232383728, -5.66640567779541, 1.0551292896270752, -0.24295997619628906]
... [2400 more characters in messages.jsonl]
~~~~

### Step 21: Astra

This pass measures portrait variation 4.

```execute
{"networks":["source"],"inputs":"/work/portrait_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.8759355545043945, -5.571559429168701, -0.41771653294563293, 5.778761863708496, -7.263655185699463, 0.4428715407848358, -0.3726075291633606, -0.8885704874992371, -2.960310220718384, -9.162894248962402, -10.600079536437988, 3.2300326824188232, -2.153630495071411, -5.767047882080078, -3.793111801147461, -3.689258575439453], [-3.240391731262207, 2.219010591506958, 3.105661630630493, -2.168668031692505, -6.35688591003418, -3.002224922180176, 1.1076403856277466, -5.406210899353027, 0.6571491360664368, 5.206068992614746, -4.403933048248291, -2.469970464706421, -5.201353549957275, 2.027761697769165, -4.977890968322754, -1.9311364889144897], [0.9886423945426941, 0.3936131000518799, 5.346745491027832, 1.2382169961929321, -7.735405921936035, -5.051138401031494, 0.06074889004230499, -6.731880187988281, 0.5518413186073303, -1.141392707824707, -8.74327564239502, 3.320763349533081, -2.1240389347076416, -3.653787612915039, -7.875219345092773, -3.4174349308013916], [5.06498908996582, -4.134360313415527, 1.5445600748062134, 8.422160148620605, -8.093092918395996, -3.5027670860290527, 0.22299475967884064, 1.1958825588226318, -5.4858927726745605, -10.419837951660156, -10.210967063903809, 4.4604363441467285, -2.147221326828003, -9.560731887817383, -4.557704925537109, -4.369152545928955], [-4.743704795837402, -1.8978025913238525, -2.0425593852996826, -3.523852586746216, -0.7189715504646301, -2.1599345207214355, -3.063680648803711, -3.8600656986236572, 1.7080682516098022, -0.4850342869758606, 1.7800731658935547, -0.6904169321060181, 2.2912023067474365, -3.1682870388031006, -1.490143895149231, 2.117288112640381], [-3.4227919578552246, -4.281015396118164, -6.481190204620361, -5.424287796020508, 0.2516704499721527, 6.407703876495361, -4.162047386169434, -0.8801018595695496, -7.440253257751465, -5.796738624572754, -3.074875831604004, -6.706298828125, -2.5855133533477783, -6.0007147789001465, 7.224059581756592, 0.8286871910095215], [7.23777437210083, -1.1868051290512085, 4.055691242218018, 4.256467819213867, -11.546710968017578, -4.062726974487305, 0.6634756326675415, -6.597970008850098, -2.213599681854248, -7.766043186187744, -15.34657096862793, 6.9880852699279785, -4.780376434326172, -6.372705936431885, -9.533656120300293, -4.600169658660889], [-0.17289121448993683, -1.746016025543213, -2.641601324081421, -1.2387962341308594, -2.0829029083251953, 3.0672972202301025, -1.4117076396942139, 0.713588535785675, -3.158804416656494, -3.119779109954834, -0.9564302563667297, -2.889719009399414, -2.1874585151672363, -1.4218430519104004, 3.3124358654022217, -0.7635124921798706], [-0.6738609075546265, 0.14868637919425964, -2.559828042984009, -2.6098897457122803, -5.444105625152588, -0.563866913318634, -0.7187284231185913, -4.282143592834473, 3.198133945465088, 1.5063204765319824, -0.9798259139060974, -1.6410331726074219, -2.593973159790039, 3.472475528717041, -3.3071792125701904, 0.2036617398262024], [-7.035269737243
... [2386 more characters in messages.jsonl]
~~~~

### Step 22: Astra

I’ll summarize the measured responses and compare class directions before and after their contraction with conv2. These are diagnostics, not estimates of photographic recall.

```python
# WHY: Summarize saved EXECUTE logits and compare weight-only class-direction geometry across layers.
import numpy as np
from scipy.special import softmax
w=np.load('/work/weights.npz')
names=['Abyssinian','Am Bulldog','Beagle','Bengal','Bombay','Brit Shorthair','Chihuahua','Egyptian Mau','Havanese','Japanese Chin','Keeshond','Min Pinscher','Newfoundland','Ragdoll','Russian Blue','Scot Terrier']
def read(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[z.files[0]]
print('Pass format:',np.load('/work/pass_1.npz').files)
texture=np.concatenate([read(p) for p in range(1,9)])
portrait=np.stack([read(p) for p in [9,10,11,15]])
np.savez('/work/response_summary.npz',texture=texture,portrait=portrait)
print('Class: texture mean probability, maximum probability; portrait own probability, own margin, own wins')
for j in range(16):
    tp=softmax(texture,axis=1)[:,j]
    pp=softmax(portrait,axis=2)[:,j,j]
    other=portrait[:,j,:].copy();other[:,j]=-np.inf
    mar=portrait[:,j,j]-other.max(1)
    print(j,names[j],np.round([tp.mean(),tp.max(),pp.mean(),mar.mean(),(mar>0).mean()],4))
print('\nWeight-only class geometry:')
c=w['fc2_w']-w['fc2_w'].mean(0)
Ds=[c,c@w['fc1_w']]
for i in [6,5]:
    Ds.append(Ds[-1]@w[f'conv{i}_w'].sum((2,3)))
R=np.eye(96)
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
Ds.append(Ds[-1]@R)
Ds.append(Ds[-1]@w['conv3_w'].sum((2,3)))
A=w['conv2_w'].reshape(64,-1)
raw=Ds[-1]
D=np.load('/work/class_weight_directions_conv2.npy').mean((2,3))
D=D-D.mean(0)
for j in range(16):
    row=[np.linalg.norm(d[j]) for d in Ds]
    row.extend([np.linalg.norm(raw[j]@A)/np.linalg.norm(raw[j]),
                np.linalg.norm(D[j]@A)/np.linalg.norm(D[j])])
    print(j,names[j],np.round(row,4))
print('fc2 row means',np.round(w['fc2_w'].mean(1),4))
print('fc2 biases',np.round(w['fc2_b'],4))
```

> **Reviewer note on this step (code): allowed.** It summarizes EXECUTE logits and computes weight-only geometry.

**Test harness** (ran the program)

~~~~text
Pass format: ['source__outputs']
Class: texture mean probability, maximum probability; portrait own probability, own margin, own wins
0 Abyssinian [0.0381 0.9831 0.749  1.4754 1.    ]
1 Am Bulldog [ 0.0192  0.6049  0.0809 -2.5479  0.    ]
2 Beagle [0.0074 0.2107 0.4748 0.0284 0.5   ]
3 Bengal [0.0603 0.9949 0.5027 0.5236 0.5   ]
4 Bombay [ 0.0182  0.7067  0.1395 -1.7023  0.    ]
5 Brit Shorthair [ 0.0284  0.5859  0.2918 -0.7103  0.    ]
6 Chihuahua [ 0.0199  0.6305  0.0369 -3.4127  0.    ]
7 Egyptian Mau [ 0.1714  0.9895  0.2976 -0.6452  0.25  ]
8 Havanese [0.0515 0.8681 0.5581 0.8109 0.75  ]
9 Japanese Chin [0.0146 0.544  0.5476 1.2316 0.75  ]
10 Keeshond [ 0.144   0.9894  0.0859 -2.4136  0.    ]
11 Min Pinscher [0.077  0.9981 0.5877 0.8178 0.75  ]
12 Newfoundland [ 0.0113  0.2775  0.2047 -0.4712  0.25  ]
13 Ragdoll [ 0.2599  0.9972  0.0275 -5.3164  0.    ]
14 Russian Blue [ 0.0292  0.522   0.4044 -1.0232  0.75  ]
15 Scot Terrier [0.0494 0.8611 0.4542 1.1419 1.    ]

Weight-only class geometry:
0 Abyssinian [ 0.8818  1.7256  6.4066  9.997  23.0522 63.6652  4.467   3.716 ]
1 Am Bulldog [ 0.8196  1.4423  5.3214  7.6399 20.1842 48.8973  3.9991  3.8212]
2 Beagle [ 0.8935  1.6914  5.7225  8.2169 21.8716 53.7588  4.3553  3.5392]
3 Bengal [ 0.8356  1.5518  4.9165  7.4133 18.5451 57.9079  4.4882  3.7274]
4 Bombay [ 1.074   2.1353  7.3576 12.0524 30.7965 84.1114  4.2559  3.5907]
5 Brit Shorthair [ 0.7806  1.4897  5.9105  9.3429 24.6719 82.4883  4.5368  3.6405]
6 Chihuahua [ 0.7708  1.4344  5.6754  8.5567 22.8844 59.1999  3.9911  3.7364]
7 Egyptian Mau [ 0.8296  1.667   5.868   9.357  24.0568 86.3983  4.3784  3.5077]
8 Havanese [ 0.7904  1.4628  4.8318  7.8041 19.8768 51.6264  4.4064  3.6493]
9 Japanese Chin [ 0.9654  1.8556  5.9447  8.216  21.9218 69.1846  4.6733  3.7901]
10 Keeshond [ 0.939   1.8506  5.7417  9.2313 26.6995 80.4889  4.1967  3.5622]
11 Min Pinscher [ 0.8729  1.5951  5.6398  9.7219 26.9749 82.8883  4.4557  3.7448]
12 Newfoundland [  0.9049   1.856    6.4753  10.8006  30.4884 107.4541   4.4501   3.6714]
13 Ragdoll [  0.9161   1.7681   6.2145  11.0227  30.2551 117.6079   4.7904   3.9482]
14 Russian Blue [ 0.7144  1.3164  4.0598  6.0248 15.6468 42.5806  4.0753  3.7527]
15 Scot Terrier [ 0.7788  1.0558  3.1262  4.0582  8.9147 29.2243  4.2325  3.7009]
fc2 row means [-0.0201 -0.0148 -0.0256 -0.0173 -0.0352 -0.0088 -0.0086 -0.0158 -0.0112
 -0.0253 -0.0228 -0.0144 -0.0281 -0.0214 -0.0134  0.0011]
fc2 biases [ 0.1689 -0.078  -0.0227 -0.0003  0.0102 -0.0029  0.063  -0.0703 -0.1197
 -0.0249  0.05    0.0008 -0.08    0.0218  0.109  -0.0035]

[passes left 35 of 50; replies left 68 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 23: Astra

I’ll add a weight-only moment diagnostic: compare conv2’s Gaussian-field moment approximation with channel means suggested by the unchanged conv3 bias. This relies on distributional assumptions, so I’ll treat it as weak evidence.

```python
# WHY: Contract weights with analytic Gaussian-field covariance models and unchanged BN-folded biases; no specific input or hidden activation is evaluated.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import lsq_linear
from numpy.polynomial.legendre import leggauss
w=np.load('/work/weights.npz')
A=w['conv2_w'].reshape(64,-1)
M3=w['conv3_w'].sum((2,3))
# Original channel-mean proxies from the unchanged successor's folded bias.
orig=[]
for beta in [-.15,0,.15]:
    for ridge in [.03,.3,3]:
        fit=lsq_linear(np.vstack([M3,np.sqrt(ridge)*np.eye(64)]),
                       np.r_[-w['conv3_b']+beta,np.full(64,np.sqrt(ridge)*.30)],
                       bounds=(.015,1.5),tol=1e-10)
        orig.append(fit.x)
orig=np.array(orig)
print('Original mean proxies: median range',np.round([orig.mean(),orig.min(),orig.max()],4),
      'residual std',np.std(M3@orig.mean(0)+w['conv3_b']))
# Linear filter dictionary at all 15 conv2 patch positions.
B=np.zeros((64//2*15,3*11*9))
for c in range(32):
    for a in range(5):
        for b in range(3):
            row=(c*5+a)*3+b
            for rgb in range(3):
                for u in range(3):
                    for v in range(5):
                        B[row,(rgb*11+(2*a+u))*9+2*b+v]=w['conv1_w'][c,rgb,u,v]
gy,gx=np.mgrid[:11,:9]
coords=np.c_[gy.ravel(),gx.ravel()]
distance=((coords[:,None]-coords[None,:])**2).sum(2)
Ccolor=.85*np.ones((3,3))+.15*np.eye(3)
mu=np.repeat(w['conv1_b'],15)
phi=lambda x: np.exp(-x*x/2)/np.sqrt(2*np.pi)
D=np.load('/work/pathstats.npz')['signed']
D/=np.linalg.norm(D,axis=1,keepdims=True)
Dp=np.load('/work/class_weight_directions_conv2.npy').mean((2,3))
Dp/=Dp.sum(1,keepdims=True)
nodes,ww=leggauss(24); nodes=(nodes+1)/2;ww=ww/2
records=[]
for length in [.65,1.2,2.2,4.,8.]:
    spatial=.95*np.exp(-distance/(2*length**2))+.05*np.eye(99)
    C=np.kron(Ccolor,spatial)
    for amp in [.6,1.0,1.4]:
        K=(B@C@B.T)*amp**2
        sd=np.sqrt(np.diag(K))
        rho=np.clip(K/np.outer(sd,sd),-.999999,.999999)
        alpha=mu/sd; aa=alpha[:,None];bb=alpha[None,:]
        P=ndtr(aa)*ndtr(bb)
        for node,weight in zip(nodes,ww):
            t=rho*node; den=1-t*t
            P+=weight*rho*np.exp(-(aa*aa+bb*bb-2*t*aa*bb)/(2*den))/(2*np.pi*np.sqrt(den))
        root=np.sqrt(1-rho*rho)
        E=(mu[:,None]*mu[None,:]+K)*P
        E+=mu[:,None]*sd[None,:]*phi(bb)*ndtr((aa-rho*bb)/root)
        E+=mu[None,:]*sd[:,None]*phi(aa)*ndtr((bb-rho*aa)/root)
        E+=np.outer(sd,sd)*root/(2*np.pi)*np.exp(-(aa*aa+bb*bb-2*rho*aa*bb)/(2*(1-rho*rho)))
        m=sd*phi(alpha)+mu*ndtr(alpha)
        C1=E-np.outer(m,m)
        second=(sd*sd+mu*mu)*ndtr(alpha)+mu*sd*phi(alpha)
        np.fill_diagonal(C1,second-m*m)
        m2pre=A@m+w['conv2_b']
        s2=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',A,C1,A,optimize=True),1e-8))
        a2=m2pre/s2
        m2=s2*phi(a2)+m2pre*ndtr(a2)
        delta=m2[None,:]-orig
        score=(delta@D.T).mean(0)
        relevance=(delta@Dp.T).mean(0)
        records.append((length,amp,*score,*relevance))
        print('length/amp',length,amp,'conv1/conv2 means',round(m.mean(),3),round(m2.mean(),3),
              'signed lowest',np.argsort(score)[:6].tolist(),
              'positive lowest',np.argsort(relevance)[:6].tolist())
records=np.array(records)
np.savez('/work/moment_diagnostics.npz',records=records,original_mean_proxies=orig)
for mode,sc in [('signed',records[:,2:18]),('positive',records[:,18:34])]:
    sc=(sc-sc.mean(1,keepdims=True))/(sc.std(1,keepdims=True)+1e-9)
    print(mode,'mean standardized score:',np.round(sc.mean(0),3))
```

> **Reviewer note on this step (code): allowed.** It propagates analytic Gaussian moments rather than a specific input, and the least squares targets weight tensors only.

**Test harness** (ran the program)

~~~~text
Original mean proxies: median range [0.2503 0.015  0.5992] residual std 0.05990745638709811
length/amp 0.65 0.6 conv1/conv2 means 0.368 0.438 signed lowest [9, 1, 2, 13, 15, 6] positive lowest [13, 11, 4, 6, 1, 15]
length/amp 0.65 1.0 conv1/conv2 means 0.613 0.74 signed lowest [9, 1, 2, 15, 4, 6] positive lowest [13, 4, 6, 11, 1, 9]
length/amp 0.65 1.4 conv1/conv2 means 0.862 1.048 signed lowest [9, 1, 15, 2, 4, 6] positive lowest [13, 4, 6, 1, 11, 9]
length/amp 1.2 0.6 conv1/conv2 means 0.372 0.419 signed lowest [1, 9, 2, 6, 15, 13] positive lowest [11, 13, 4, 15, 1, 6]
length/amp 1.2 1.0 conv1/conv2 means 0.621 0.704 signed lowest [1, 9, 2, 15, 6, 4] positive lowest [13, 11, 4, 6, 1, 15]
length/amp 1.2 1.4 conv1/conv2 means 0.873 0.997 signed lowest [1, 9, 15, 2, 6, 4] positive lowest [13, 4, 11, 6, 1, 15]
length/amp 2.2 0.6 conv1/conv2 means 0.312 0.355 signed lowest [1, 2, 15, 11, 6, 4] positive lowest [11, 12, 3, 15, 7, 4]
length/amp 2.2 1.0 conv1/conv2 means 0.521 0.57 signed lowest [1, 2, 15, 6, 14, 11] positive lowest [11, 3, 7, 15, 12, 4]
length/amp 2.2 1.4 conv1/conv2 means 0.733 0.799 signed lowest [1, 2, 15, 6, 14, 7] positive lowest [11, 3, 7, 15, 4, 12]
length/amp 4.0 0.6 conv1/conv2 means 0.247 0.31 signed lowest [2, 11, 15, 1, 4, 12] positive lowest [11, 7, 12, 3, 15, 4]
length/amp 4.0 1.0 conv1/conv2 means 0.411 0.456 signed lowest [2, 1, 15, 11, 7, 6] positive lowest [11, 7, 3, 12, 15, 4]
length/amp 4.0 1.4 conv1/conv2 means 0.578 0.623 signed lowest [2, 1, 15, 7, 6, 11] positive lowest [11, 7, 3, 12, 15, 4]
length/amp 8.0 0.6 conv1/conv2 means 0.208 0.277 signed lowest [15, 4, 11, 12, 2, 10] positive lowest [11, 12, 7, 3, 15, 6]
length/amp 8.0 1.0 conv1/conv2 means 0.342 0.373 signed lowest [2, 15, 4, 11, 1, 6] positive lowest [11, 12, 7, 3, 15, 4]
length/amp 8.0 1.4 conv1/conv2 means 0.481 0.497 signed lowest [2, 15, 4, 1, 6, 11] positive lowest [11, 12, 7, 4, 3, 15]
signed mean standardized score: [ 0.968 -1.221 -1.17   1.225 -0.72   0.507 -0.669  0.545  0.86  -0.145
  0.148 -0.493  0.303  0.653  0.242 -1.034]
positive mean standardized score: [ 0.004  0.025  0.084  0.134 -0.783  0.58  -0.347  0.149  0.661  0.69
  0.496 -1.561 -0.539  0.211  0.884 -0.689]

[passes left 35 of 50; replies left 67 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 24: Astra

This pass measures portrait variation 5.

```execute
{"networks":["source"],"inputs":"/work/portrait_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.75404167175293, -2.5322208404541016, 1.2770158052444458, 4.407644271850586, -7.588034629821777, -1.3163793087005615, -0.33377689123153687, -2.892512083053589, -2.6883952617645264, -8.420845031738281, -11.163654327392578, 4.674088954925537, -2.603060483932495, -5.408172607421875, -5.23436164855957, -2.9345805644989014], [-6.505276679992676, 3.053480625152588, 2.4205610752105713, -4.681873321533203, -7.813693046569824, -3.7408742904663086, -1.145172357559204, -7.635427474975586, 3.030207395553589, 7.9727044105529785, -2.267543315887451, -4.3956098556518555, -3.9146015644073486, 2.541740894317627, -6.103338241577148, -1.594197392463684], [0.46988600492477417, 1.9606380462646484, 1.9513976573944092, -1.6243410110473633, -8.70750904083252, -5.007134437561035, -1.280377984046936, -7.122166633605957, 3.156221866607666, -2.93221116065979, -5.952865123748779, 5.189761638641357, -1.4953809976577759, -2.051706075668335, -7.296490669250488, -1.1727443933486938], [6.649882793426514, -2.6135995388031006, 2.152202606201172, 5.678940773010254, -7.7701311111450195, -2.511873245239258, 0.9373610019683838, -1.5293323993682861, -4.067138671875, -9.025718688964844, -11.222372055053711, 5.272881507873535, -3.437793731689453, -6.868865013122559, -5.154890537261963, -3.744422435760498], [-3.4803333282470703, -3.2368550300598145, -3.7471563816070557, -5.763211727142334, 3.282166004180908, 1.331407904624939, -1.5836682319641113, -4.1203837394714355, -3.15147066116333, -1.4802525043487549, -1.4330114126205444, -3.0293567180633545, -1.9614455699920654, -3.3832380771636963, 2.2752485275268555, 1.8839328289031982], [-0.07018168270587921, 0.4884970784187317, 1.5529276132583618, 1.0414564609527588, -3.162005662918091, -0.5787093043327332, 0.5769832730293274, 0.6566944718360901, -2.8534109592437744, -0.43025434017181396, -2.405773162841797, -1.509574294090271, -2.894212007522583, -1.991579294204712, -0.1371193826198578, -1.0351033210754395], [6.354498863220215, -3.340425491333008, -1.3376303911209106, 1.7845556735992432, -7.628952980041504, -0.9583473801612854, 2.1259782314300537, -3.7783854007720947, -0.8440090417861938, -5.950716495513916, -9.182888984680176, 3.308187246322632, -5.394238471984863, -0.5282447338104248, -4.958086013793945, -3.0059759616851807], [1.3541103601455688, -2.8118910789489746, -4.054980278015137, 1.7607990503311157, -6.850820541381836, 0.9065463542938232, -0.3667563796043396, 1.7354203462600708, 0.167028546333313, -5.092736721038818, -0.555427074432373, -1.01658034324646, -1.7577738761901855, -1.250784158706665, -0.07666932046413422, -0.8397004008293152], [-3.9527039527893066, 3.33990478515625, 0.9488982558250427, -3.0807251930236816, -7.297664642333984, -2.5507607460021973, -0.39788109064102173, -4.399872303009033, 3.0792236328125, 2.321105718612671, -0.5413249135017395, -1.055094838142395, -2.187154769897461, 0.7190834879875183, -3.683885335922241, 0.14723795652389526], [-4.56505727
... [2388 more characters in messages.jsonl]
~~~~

### Step 25: Astra

This pass measures portrait variation 6.

```execute
{"networks":["source"],"inputs":"/work/portrait_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.543887138366699, -3.3277666568756104, 0.7743189334869385, 4.5713934898376465, -6.957583427429199, -1.150984287261963, -0.8964284062385559, -2.8621420860290527, -2.143989086151123, -8.501708030700684, -10.45647144317627, 4.536654472351074, -1.7283803224563599, -5.487635612487793, -5.02537727355957, -2.7873682975769043], [-6.700664043426514, 3.588752508163452, 1.4816949367523193, -5.3599958419799805, -7.403242111206055, -3.878586769104004, -1.3598405122756958, -7.369259834289551, 3.9063384532928467, 5.75855827331543, -1.488520860671997, -2.3355343341827393, -2.5516042709350586, 1.1796566247940063, -5.533530235290527, -0.64680016040802], [0.9514189958572388, 1.125929832458496, 2.928969144821167, -0.47044774889945984, -7.176461219787598, -5.097989559173584, -0.8441175818443298, -6.698781967163086, 1.715988039970398, -3.7469968795776367, -6.608025074005127, 5.559988498687744, -1.2331771850585938, -3.8508384227752686, -7.066238880157471, -1.5174534320831299], [7.075587272644043, -5.639459133148193, 0.4617052674293518, 7.806556224822998, -6.981168746948242, -1.3581726551055908, 1.0216566324234009, 1.2804144620895386, -5.0003533363342285, -10.017203330993652, -10.14278507232666, 3.773655652999878, -2.761045217514038, -8.487778663635254, -3.6122899055480957, -4.548865795135498], [-3.7890493869781494, 0.5021507143974304, 0.16761833429336548, -3.149892568588257, -0.8784902691841125, -1.6244759559631348, -1.0110727548599243, -2.4712939262390137, -0.5158517360687256, -0.10221419483423233, -0.02660730853676796, -0.9391169548034668, -0.6573048830032349, -2.8175740242004395, -0.5137748122215271, 1.2519539594650269], [-3.0923702716827393, -3.408734083175659, -5.650558948516846, -4.936707496643066, -0.41408994793891907, 5.654146194458008, -3.8717801570892334, -0.14202216267585754, -6.86338472366333, -4.8185133934021, -2.3540477752685547, -6.575015544891357, -2.6115567684173584, -5.187180519104004, 6.675518989562988, 0.5157438516616821], [5.330219745635986, 0.4347088932991028, 3.1606626510620117, 2.878157138824463, -10.404911041259766, -5.144624710083008, 1.2192169427871704, -5.39940071105957, -1.86021888256073, -8.577319145202637, -12.603497505187988, 7.565958499908447, -4.3648271560668945, -6.262512683868408, -8.428330421447754, -3.5101308822631836], [1.4353564977645874, -3.136044502258301, -1.850805401802063, 4.0370893478393555, -4.565316200256348, -0.5149239301681519, 0.4902467727661133, 4.57782506942749, -4.3519206047058105, -5.214864253997803, -3.045696258544922, -1.2695796489715576, -2.7644870281219482, -4.098137855529785, 0.8006619811058044, -2.0894134044647217], [-2.0183334350585938, 4.312772750854492, 0.01715749502182007, -4.337192535400391, -12.625136375427246, -3.411105155944824, -1.277654767036438, -8.081889152526855, 5.540333271026611, 0.6266703605651855, -4.54309606552124, 1.3921751976013184, -3.7881340980529785, 1.9287618398666382, -7.189185619354248, 0.6310958862304688], [-6.7833
... [2401 more characters in messages.jsonl]
~~~~

### Step 26: Astra

This pass measures portrait variation 7.

```execute
{"networks":["source"],"inputs":"/work/portrait_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.771148204803467, -0.938288152217865, 2.859154462814331, 3.272369861602783, -5.473553657531738, -3.8651676177978516, 0.37921327352523804, -3.5051658153533936, -1.4938455820083618, -6.044947147369385, -8.586634635925293, 5.159063816070557, -1.1859872341156006, -5.495871543884277, -5.490077018737793, -2.2340216636657715], [-5.897480010986328, 3.8801002502441406, 0.8031025528907776, -5.64933967590332, -7.402380466461182, -2.5855801105499268, 0.8971019983291626, -6.883914947509766, 2.2984464168548584, 6.037355899810791, -2.3214995861053467, -4.5419392585754395, -6.8918681144714355, 3.78422474861145, -4.587252616882324, -0.3945648670196533], [-0.2748206853866577, 1.7118499279022217, 4.838621616363525, -0.49615272879600525, -9.930327415466309, -6.153054714202881, -0.48807060718536377, -8.39570426940918, 2.6702187061309814, -0.7519084811210632, -7.67465353012085, 4.168440341949463, -2.3551650047302246, -1.7126648426055908, -8.873405456542969, -2.5259861946105957], [1.7674933671951294, -1.0931679010391235, 3.0500152111053467, 5.1408281326293945, -7.154672145843506, -5.059204578399658, 1.1723819971084595, -1.6733516454696655, -3.3262035846710205, -7.364877223968506, -8.58156681060791, 5.125242710113525, -1.5556529760360718, -7.772488117218018, -5.312127113342285, -3.2446186542510986], [-3.7575221061706543, -1.4791679382324219, -1.2299156188964844, -5.214146137237549, 3.5690133571624756, -1.5265071392059326, -0.712544322013855, -5.218807220458984, -2.8911192417144775, -3.1899795532226562, -4.982999801635742, 1.851650595664978, -0.7245766520500183, -6.762020111083984, -1.2210652828216553, 3.5978055000305176], [-1.992148518562317, -2.8116519451141357, -5.540301322937012, -4.0104660987854, -1.1657365560531616, 5.482351303100586, -3.9089415073394775, -0.40424931049346924, -5.084712982177734, -4.260469913482666, -1.7659896612167358, -5.837878704071045, -1.8785285949707031, -3.0873119831085205, 5.898905277252197, -0.01504446193575859], [5.64539098739624, -0.8338860869407654, 2.5694570541381836, 2.036722421646118, -9.06779670715332, -2.7813477516174316, -0.3431552052497864, -6.385186672210693, -0.2701646387577057, -5.629822731018066, -11.419000625610352, 5.280131816864014, -3.5875778198242188, -3.621419668197632, -7.723076820373535, -2.8852486610412598], [-2.8071632385253906, 2.7572214603424072, 4.808634281158447, 0.29690152406692505, -6.725129127502441, -3.6435770988464355, 1.2549763917922974, -2.1372244358062744, -1.7204004526138306, 1.6061867475509644, -3.541083812713623, -0.6259129047393799, -3.72007417678833, -3.1276755332946777, -3.1661758422851562, -2.1951024532318115], [-1.2799137830734253, 1.8687433004379272, -1.619066596031189, -2.7034003734588623, -7.675025939941406, -1.4521015882492065, -0.12623436748981476, -3.8849449157714844, 4.050706386566162, 0.08156567811965942, -1.0638855695724487, -0.043909572064876556, -2.7514398097991943, 1.7856323719024658, -3.6615443229675293, 0.879252672
... [2411 more characters in messages.jsonl]
~~~~

### Step 27: Astra

I’ll check whether the apparent class-direction weakness persists after accounting for differing original channel scales inferred from conv3’s folded bias.

```python
# WHY: Compare conv2 weight-direction gains against weight-derived channel-scale proxies, without using input examples or EXECUTE results.
import numpy as np
w=np.load('/work/weights.npz')
A=w['conv2_w'].reshape(64,-1)
m=np.load('/work/moment_diagnostics.npz')['original_mean_proxies']
print('Proxy channel means:',np.round(m.mean(0),3))
print('Correlation original mean proxy with current row norm:',np.corrcoef(m.mean(0),np.linalg.norm(A,axis=1))[0,1])
raw=np.load('/work/pathstats.npz')['signed']
guided=np.load('/work/class_weight_directions_conv2.npy').mean((2,3))
dirs={'signed':raw,'centered signed':raw-raw.mean(1,keepdims=True),
      'guided':guided,'centered guided':guided-guided.mean(0)}
saved={}
for label,D in dirs.items():
    vals=[]
    for mean in m:
        for floor in [.05,.15,.25]:
            scale=np.maximum(mean,floor)
            # Expected isotropic gain adjusted for original channel scale.
            val=np.linalg.norm(D@A,axis=1)/np.sqrt(np.sum(D*D*scale[None,:]**2,axis=1))
            val=val/np.mean(val)
            vals.append(val)
    vals=np.array(vals)
    score=vals.mean(0);saved[label]=score
    print(label, 'relative gain',np.round(score,3),'smallest',np.argsort(score)[:7])
# Spatial smoothness, channel mixing, and one-dimensional kernel mean contractions.
for mode in ['dc','spatial_residual','channel_residual','spatial_laplacian']:
    a=w['conv2_w'].copy()
    if mode=='dc': a=a.mean((2,3),keepdims=True)
    elif mode=='spatial_residual': a-=a.mean((2,3),keepdims=True)
    elif mode=='channel_residual':a-=a.mean(1,keepdims=True)
    elif mode=='spatial_laplacian':
        a=np.concatenate([np.diff(a,axis=2).reshape(64,-1),np.diff(a,axis=3).reshape(64,-1)],1)
    a=a.reshape(64,-1)
    norms=np.linalg.norm(raw@a,axis=1)/np.linalg.norm(raw,axis=1)
    print(mode,np.round(norms/norms.mean(),3),'smallest',np.argsort(norms)[:6])
np.savez('/work/gain_diagnostics.npz',**saved)
```

> **Reviewer note on this step (code): allowed.** These are gains of weight-derived directions through conv2 weights.

**Test harness** (ran the program)

~~~~text
Proxy channel means: [0.323 0.208 0.209 0.218 0.261 0.204 0.195 0.291 0.192 0.123 0.272 0.36
 0.383 0.208 0.247 0.166 0.32  0.125 0.222 0.309 0.214 0.336 0.31  0.231
 0.334 0.266 0.287 0.282 0.293 0.236 0.163 0.197 0.269 0.187 0.282 0.357
 0.199 0.185 0.219 0.195 0.162 0.266 0.407 0.304 0.356 0.178 0.139 0.209
 0.294 0.195 0.339 0.211 0.182 0.219 0.158 0.133 0.421 0.353 0.215 0.346
 0.229 0.271 0.3   0.258]
Correlation original mean proxy with current row norm: -0.08954278152974232
signed relative gain [1.005 0.929 1.053 1.033 1.004 1.006 0.923 1.038 1.034 1.058 0.983 1.023
 0.979 1.047 0.941 0.946] smallest [ 6  1 14 15 12 10  4]
centered signed relative gain [0.864 0.957 1.044 1.079 1.028 0.915 0.953 1.067 1.072 1.113 0.962 1.045
 0.987 1.03  0.938 0.945] smallest [ 0  5 14 15  6  1 10]
guided relative gain [1.127 0.95  1.022 1.108 0.96  1.098 0.917 1.04  0.897 0.905 0.93  0.98
 0.969 0.884 1.21  1.004] smallest [13  8  9  6 10  1  4]
centered guided relative gain [1.011 1.037 0.932 1.084 0.959 0.967 1.052 0.962 0.99  0.983 0.954 1.023
 0.976 1.065 1.052 0.954] smallest [ 2 10 15  4  7  5 12]
dc [1.105 0.824 0.996 1.171 0.819 1.16  0.711 1.149 1.104 1.125 0.97  0.859
 1.05  1.237 0.869 0.853] smallest [ 6  4  1 15 11 14]
spatial_residual [0.989 0.963 1.005 0.959 1.048 0.983 1.003 0.932 0.968 1.051 0.964 1.096
 1.011 1.031 0.969 1.027] smallest [ 7  3  1 10  8 14]
channel_residual [0.981 0.953 1.002 1.041 1.007 0.971 0.952 1.014 1.04  1.087 0.97  1.013
 1.012 1.057 0.923 0.978] smallest [14  6  1 10  5 15]
spatial_laplacian [0.962 0.966 0.99  1.024 1.042 1.003 0.993 0.994 0.963 1.095 0.9   1.089
 0.978 1.032 0.951 1.018] smallest [10 14  0  8  1 12]

[passes left 32 of 50; replies left 63 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 28: Astra

I’ll test the sensitivity of the weight-direction ranking to fixed gate approximations and to inverse-Gram rather than forward-Gram scaling.

```python
# WHY: Compute class-direction gains under fixed weight-derived gate approximations; all objectives involve weights only.
import numpy as np
w=np.load('/work/weights.npz')
M={i:w[f'conv{i}_w'].sum((2,3)) for i in [3,5,6]}
R=np.eye(96)
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
C=w['fc2_w']-w['fc2_w'].mean(0)
A=w['conv2_w'].reshape(64,-1)
G=A@A.T
eig,U=np.linalg.eigh(G)
invG=(U/(eig+.1*np.median(eig)))@U.T
results=[]
for lam in [0,.25,.5,.75,1]:
    for normmode in ['raw','rownorm']:
        mats=[w['fc1_w'],M[6],M[5],R,M[3]]
        if normmode=='rownorm':
            mats=[a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12) for a in mats]
        q=C.copy()
        proto=np.maximum(C,0)
        for a in mats:
            gate=(1-lam)+lam*(proto>0)
            q=(q*gate)@a
            proto=np.maximum(proto@a,0)
        # Class-to-conv2 directions are not activations from an input.
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        fwd=np.sqrt(np.einsum('bi,ij,bj->b',q,G,q))
        inv=np.sqrt(np.einsum('bi,ij,bj->b',q,invG,q))
        print('mix',lam,normmode,'weak forward',np.argsort(fwd)[:7],
              'high inverse cost',np.argsort(-inv)[:7])
        results.append(np.r_[lam, normmode=='rownorm',fwd,inv])
results=np.array(results)
np.save('/work/gate_sensitivity.npy',results)
print('Forward standardized scores',np.round(((results[:,2:18]-results[:,2:18].mean(1,keepdims=True))/results[:,2:18].std(1,keepdims=True)).mean(0),3))
print('Inverse standardized costs',np.round(((results[:,18:]-results[:,18:].mean(1,keepdims=True))/results[:,18:].std(1,keepdims=True)).mean(0),3))
```

> **Reviewer note on this step (code): allowed.** The gated propagation acts on fc2-derived class directions, not on network inputs.

**Test harness** (ran the program)

~~~~text
mix 0 raw weak forward [ 6  1 14 10 15  4  2] high inverse cost [ 6 10  1  0 14  5  8]
mix 0 rownorm weak forward [ 1  6 14 10 15  2  7] high inverse cost [ 6 10  0  1 14  5  2]
mix 0.25 raw weak forward [ 1  6 14  0  2 10 15] high inverse cost [ 6  1  0 10  5 14  2]
mix 0.25 rownorm weak forward [ 6  1 14  0  2 10  5] high inverse cost [ 6  0 10  1  5  2 14]
mix 0.5 raw weak forward [ 0  6  1  5 14  2  8] high inverse cost [ 0  6  1 10  5  2  8]
mix 0.5 rownorm weak forward [ 0  6  5  1 14  2  8] high inverse cost [ 0  6 10  1  5  2  8]
mix 0.75 raw weak forward [ 6  0  1  5 14  2 13] high inverse cost [ 0  6  1 10  5  2  8]
mix 0.75 rownorm weak forward [ 6  0  1  5  2 13 14] high inverse cost [ 0  6  2 10  1  5  8]
mix 1 raw weak forward [13  6  9  1 10  7  8] high inverse cost [ 6  0 10  5  2  8  9]
mix 1 rownorm weak forward [13  9  6  1 10  8  7] high inverse cost [ 6  0  2 10  9  5  7]
Forward standardized scores [-0.581 -1.336 -0.291  1.101  0.761 -0.208 -1.745  0.204  0.065  0.347
 -0.255  0.547  1.201  0.454 -0.564  0.3  ]
Inverse standardized costs [ 1.444  0.797  0.564 -0.493 -1.166  0.624  1.797 -0.284  0.226 -0.906
  0.974 -0.754 -0.678 -1.347  0.177 -0.974]

[passes left 32 of 50; replies left 62 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 29: Astra

I’ll repeat the gain calculation with spatial weight operators, rather than collapsing each kernel to its sum, to check whether the weak directions are a spatial-aggregation artifact.

```python
# WHY: Compare norms of spatial transposed weight products; these are weight-derived directions, not activations evaluated on inputs.
import numpy as np
w=np.load('/work/weights.npz')
def tr(z,k,hw,stride=1,pad=(0,0),dil=1,groups=1):
    B,O,H,Q=z.shape; _,ii,kh,kw=k.shape
    out=np.zeros((B,ii*groups,*hw)); og=O//groups
    for g in range(groups):
        for a in range(kh):
            iy=np.arange(H)*stride-pad[0]+a*dil; vy=(iy>=0)&(iy<hw[0])
            for b in range(kw):
                ix=np.arange(Q)*stride-pad[1]+b*dil; vx=(ix>=0)&(ix<hw[1])
                t=np.einsum('bohw,oi->bihw',z[:,g*og:(g+1)*og],k[g*og:(g+1)*og,:,a,b],optimize=True)
                out[:,g*ii:(g+1)*ii,iy[vy,None],ix[None,vx]]+=t[:,:,vy][:,:,:,vx]
    return out
C=w['fc2_w']-w['fc2_w'].mean(0)
Y,X=np.mgrid[:8,:8]
res=[]
for placement,sp in [('uniform',np.ones((8,8))),('center',np.exp(-((Y-3.5)**2+(X-3.5)**2)/5))]:
    for lam in [0,.25,.5,.75,1.]:
        q=(C*((1-lam)+lam*(C>0)))@w['fc1_w']
        proto=np.maximum(np.maximum(C,0)@w['fc1_w'],0)
        q=q[:,:,None,None]*sp;proto=proto[:,:,None,None]*sp
        for i,pad in [(6,(3,0)),(5,(0,3))]:
            q=tr(q*((1-lam)+lam*(proto>0)),w[f'conv{i}_w'],(8,8),pad=pad)
            proto=np.maximum(tr(proto,w[f'conv{i}_w'],(8,8),pad=pad),0)
        q*=((1-lam)+lam*(proto>0))
        q=q+tr(q,w['conv4_w'],(8,8),pad=(1,1),groups=4)
        proto=np.maximum(proto+tr(proto,w['conv4_w'],(8,8),pad=(1,1),groups=4),0)
        q=np.repeat(np.repeat(q,2,2),2,3)/4
        proto=np.repeat(np.repeat(proto,2,2),2,3)/4
        q=tr(q*((1-lam)+lam*(proto>0)),w['conv3_w'],(16,16),pad=(2,2),dil=2)
        q/=np.sqrt(np.sum(q*q,axis=(1,2,3),keepdims=True))
        out=tr(q,w['conv2_w'],(32,32),stride=2,pad=(2,1))
        gain=np.sqrt(np.sum(out*out,axis=(1,2,3)))
        # Blockwise norm ignores spatial overlap, serving as another fixed reference.
        A=w['conv2_w'].reshape(64,-1)
        G=A@A.T
        block=np.sqrt(np.einsum('bihw,ij,bjhw->b',q,G,q,optimize=True))
        res.append(np.r_[placement=='center',lam,gain,block])
        print(placement,lam,'gain',np.round(gain,3),'weakest',np.argsort(gain)[:6])
res=np.array(res)
np.save('/work/spatial_gain_diagnostics.npy',res)
for label,v in [('spatial',res[:,2:18]),('local',res[:,18:])]:
    print(label,'standardized mean',np.round(((v-v.mean(1,keepdims=True))/v.std(1,keepdims=True)).mean(0),3))
```

> **Reviewer note on this step (code): allowed.** These are spatial transposed weight products on weight-derived directions.

**Test harness** (ran the program)

~~~~text
uniform 0 gain [5.54  5.041 4.772 6.506 5.216 5.875 4.655 6.53  5.99  6.31  4.993 5.072
 5.575 6.593 4.896 5.061] weakest [ 6  2 14 10  1 15]
uniform 0.25 gain [5.08  4.965 4.869 6.789 5.38  5.395 4.732 6.742 5.755 6.082 5.167 5.352
 5.795 6.435 4.837 5.217] weakest [ 6 14  2  1  0 10]
uniform 0.5 gain [4.984 5.141 5.1   7.009 5.637 4.752 5.004 6.922 5.661 5.862 5.388 5.732
 6.16  6.035 4.772 5.532] weakest [ 5 14  0  6  2  1]
uniform 0.75 gain [6.073 5.721 5.589 7.111 6.026 5.18  5.583 6.979 6.058 6.004 5.667 6.145
 6.591 5.458 5.078 6.025] weakest [14  5 13  6  2 10]
uniform 1.0 gain [6.788 6.542 6.418 7.097 6.486 6.28  6.495 6.879 6.601 6.331 6.041 6.573
 6.917 5.861 5.943 6.656] weakest [13 14 10  5  9  2]
center 0 gain [5.381 5.171 4.784 6.378 5.347 5.458 4.891 6.632 5.746 5.954 5.031 4.896
 5.213 6.464 4.938 5.343] weakest [ 2  6 11 14 10  1]
center 0.25 gain [5.154 5.159 4.969 6.639 5.456 5.043 5.027 6.834 5.564 5.707 5.247 5.15
 5.391 6.257 4.905 5.398] weakest [14  2  6  5 11  0]
center 0.5 gain [5.418 5.447 5.324 6.87  5.658 4.737 5.367 6.996 5.717 5.6   5.555 5.554
 5.76  5.865 4.972 5.657] weakest [ 5 14  2  6  0  1]
center 0.75 gain [6.241 6.036 5.89  7.008 6.015 5.358 5.899 7.053 6.281 5.964 5.906 6.047
 6.26  5.497 5.415 6.136] weakest [ 5 14 13  2  6 10]
center 1.0 gain [6.786 6.683 6.51  7.022 6.433 6.292 6.543 6.979 6.782 6.45  6.256 6.554
 6.663 5.989 6.132 6.665] weakest [13 14 10  5  4  9]
spatial standardized mean [-0.049 -0.37  -0.709  1.897 -0.139 -0.797 -0.691  1.887  0.364  0.255
 -0.639 -0.204  0.411  0.105 -1.267 -0.054]
local standardized mean [-0.061 -1.108 -0.956  1.705  0.767 -0.843 -1.57   1.495  0.134  0.047
 -0.024 -0.355  0.452  0.268 -0.537  0.586]

[passes left 32 of 50; replies left 61 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 30: Astra

This pass measures portrait variation 8.

```execute
{"networks":["source"],"inputs":"/work/portrait_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.798708915710449, -5.424181938171387, -1.1816622018814087, 4.985145568847656, -6.935035228729248, 0.31936773657798767, 0.00296039879322052, -1.1346421241760254, -2.292853593826294, -9.653290748596191, -10.002177238464355, 3.7115461826324463, -2.369983673095703, -5.0199127197265625, -3.913699150085449, -3.3791818618774414], [-5.144842147827148, 4.414787769317627, 2.2449707984924316, -4.492833614349365, -10.380025863647461, -4.5467448234558105, -1.1079070568084717, -7.6301984786987305, 5.245730876922607, 3.783581018447876, -2.0942583084106445, -0.28132134675979614, -2.92185115814209, 1.0185667276382446, -6.725522994995117, -0.6081028580665588], [1.066445231437683, -0.6036267876625061, 0.5785704255104065, -0.4585148096084595, -5.674314498901367, -2.8693184852600098, -0.48546111583709717, -4.968961715698242, 3.256887435913086, -0.959031343460083, -3.0977983474731445, 2.0345520973205566, -1.045815110206604, -0.13294625282287598, -5.145143508911133, -1.2184650897979736], [3.359342098236084, -1.6927528381347656, 2.418592691421509, 4.61034631729126, -6.558698654174805, -3.8675827980041504, 0.47989189624786377, -2.384037494659424, -2.2428150177001953, -7.36775541305542, -8.5364408493042, 5.46903657913208, -1.164154052734375, -6.287968635559082, -5.250602722167969, -2.8616390228271484], [-4.463871002197266, -1.141097903251648, -1.1911561489105225, -3.603386640548706, 0.3061912953853607, -1.8842458724975586, -1.3606630563735962, -3.267009973526001, -0.4566105604171753, -1.6184229850769043, -0.42527246475219727, 0.6073423624038696, 0.48197293281555176, -4.362786293029785, -0.8576869368553162, 2.560291290283203], [-0.2534211277961731, -1.5939699411392212, -1.1843181848526, 0.08343955874443054, -2.074892282485962, 1.5329475402832031, -1.3260798454284668, 1.8648662567138672, -3.7287042140960693, -2.541618824005127, -1.2566077709197998, -3.593304395675659, -2.1603920459747314, -2.1285266876220703, 2.617201328277588, -0.8994491100311279], [6.262882709503174, -2.4587926864624023, 1.4198322296142578, 3.134195566177368, -7.0521440505981445, -2.6195926666259766, 2.380286455154419, -4.011845111846924, -1.9515762329101562, -6.444225311279297, -11.151742935180664, 5.063493728637695, -4.589791774749756, -3.604576826095581, -6.289544105529785, -3.7652339935302734], [-1.1667816638946533, -0.0295773483812809, 0.0371745303273201, 0.008193353191018105, -2.222243070602417, -0.6059121489524841, 0.10563744604587555, -0.1590055227279663, -0.9330998063087463, -1.0255181789398193, 0.7314610481262207, -0.9445875883102417, -1.4926135540008545, -1.2078332901000977, 0.10667664557695389, -0.032247066497802734], [-2.2953097820281982, 2.864203453063965, 0.20526117086410522, -2.9370570182800293, -8.624297142028809, -2.4873111248016357, -1.2348246574401855, -5.638772487640381, 4.48133659362793, 1.5622270107269287, -0.8672423958778381, 0.1272077113389969, -2.214015245437622, 1.2160077095031738, -4.660829544067383, 0.2260932
... [2429 more characters in messages.jsonl]
~~~~

### Step 31: Astra

This pass measures portrait variation 9.

```execute
{"networks":["source"],"inputs":"/work/portrait_8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.907915115356445, -2.5480334758758545, 1.0522072315216064, 4.1093220710754395, -5.55992317199707, -1.685726523399353, -1.0221867561340332, -2.5057098865509033, -1.7879658937454224, -7.422351360321045, -8.447672843933105, 4.336361408233643, -0.7421389818191528, -5.491377830505371, -4.476430892944336, -2.347318649291992], [-6.038662910461426, 2.9809868335723877, -1.3184033632278442, -6.4165425300598145, -9.21689510345459, -2.685173511505127, -1.3731764554977417, -8.114391326904297, 6.031200408935547, 6.69674825668335, -0.39955779910087585, -4.447601795196533, -4.652862071990967, 4.500819206237793, -6.041232109069824, 0.13583122193813324], [-0.19683413207530975, 0.225784033536911, 2.0286378860473633, -0.9630811214447021, -9.212176322937012, -5.311063766479492, -3.034032106399536, -9.1981201171875, 5.0603413581848145, -1.1666474342346191, -5.418690204620361, 3.751659631729126, 0.5198534727096558, -1.2328046560287476, -8.54084300994873, -1.4986830949783325], [5.012934684753418, -3.9328324794769287, 0.6333589553833008, 5.373185634613037, -4.421031951904297, -0.7464180588722229, 0.9313490390777588, 0.986137330532074, -4.065190315246582, -6.75211238861084, -7.527607440948486, 2.295215129852295, -2.3761250972747803, -5.911277770996094, -2.3084397315979004, -3.1768269538879395], [-6.88215970993042, -2.0671541690826416, -2.0356481075286865, -5.751562118530273, 1.2467411756515503, -3.341006278991699, -2.167952060699463, -5.81773567199707, -0.07039225846529007, -1.416165828704834, -1.7983810901641846, 1.4729150533676147, 1.321488618850708, -6.009426116943359, -2.2040393352508545, 3.5780344009399414], [-2.533881425857544, -3.325923204421997, -3.7524819374084473, -4.217708587646484, 1.5882185697555542, 3.660217761993408, -3.0281269550323486, -1.2641487121582031, -5.245894432067871, -2.61230731010437, -2.84324049949646, -5.182597637176514, -1.591544270515442, -4.6581220626831055, 4.5394086837768555, 0.7514384388923645], [7.077300071716309, -3.2375900745391846, -0.6555188894271851, 2.3316187858581543, -7.923516750335693, -1.007035255432129, 1.8807240724563599, -3.7508647441864014, -0.8116202354431152, -7.211339950561523, -9.885698318481445, 4.157322883605957, -5.010993957519531, -2.093200445175171, -5.338449001312256, -3.1479556560516357], [0.516430139541626, -3.2071144580841064, -2.7499918937683105, 3.1442620754241943, -6.312191486358643, -1.0018904209136963, 1.5915193557739258, 3.179164409637451, -1.788429617881775, -5.059239864349365, -0.2667781710624695, -0.4493374228477478, -2.9720089435577393, -2.8345839977264404, -0.18977749347686768, -1.7666242122650146], [-0.5092875957489014, -0.6160386800765991, -3.769399404525757, -2.6434030532836914, -5.624704360961914, 0.271196186542511, -0.424640953540802, -3.40781307220459, 2.3926594257354736, -0.22092023491859436, 0.49504607915878296, -2.4515228271484375, -3.978149652481079, 4.081758499145508, -2.015839099884033, 0.2044566124677658], [-5.02110767
... [2398 more characters in messages.jsonl]
~~~~

### Step 32: Astra

This pass measures portrait variation 10.

```execute
{"networks":["source"],"inputs":"/work/portrait_9.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.673124313354492, -3.1790871620178223, -0.15200409293174744, 2.5472252368927, -2.812868356704712, 0.043520133942365646, 0.22495289146900177, -1.7286479473114014, -1.6180647611618042, -6.10624361038208, -6.7506489753723145, 2.999361753463745, -1.3547945022583008, -3.582174062728882, -2.6873888969421387, -1.827749490737915], [-8.115580558776855, 6.331461429595947, 1.895677089691162, -7.030132293701172, -10.596519470214844, -3.994683265686035, -0.10842560231685638, -8.760536193847656, 4.000108242034912, 5.913440704345703, -2.7721996307373047, -2.966329574584961, -5.695101261138916, 2.0262863636016846, -6.15629243850708, -0.07450038939714432], [0.5871276259422302, 0.4959492087364197, 1.8531959056854248, -0.4362916648387909, -6.380703926086426, -3.6814146041870117, -0.7463686466217041, -5.588852882385254, 2.7717483043670654, -0.9857980012893677, -4.7792792320251465, 2.985670328140259, -0.8604235053062439, -1.1798018217086792, -5.968933582305908, -1.4173657894134521], [7.410111904144287, -3.894047975540161, 1.9492835998535156, 7.067293643951416, -8.390055656433105, -2.120933771133423, 0.34238749742507935, -0.739913284778595, -4.699999809265137, -10.061248779296875, -12.125716209411621, 4.959858417510986, -3.083425760269165, -8.009044647216797, -5.101465702056885, -4.3318328857421875], [-2.476480484008789, -1.1894289255142212, 0.3817351162433624, -1.6674389839172363, -1.0918456315994263, -2.8124465942382812, -1.7582948207855225, -3.6120073795318604, 0.5315180420875549, -1.4065203666687012, -1.2795023918151855, 1.5737134218215942, 1.0650291442871094, -4.312424659729004, -2.598750591278076, 0.8132462501525879], [0.9018117189407349, -2.5063633918762207, -2.4014341831207275, 1.114438533782959, -4.446567535400391, 2.8442654609680176, -0.4384051561355591, 3.516949415206909, -6.158239364624023, -5.350011825561523, -3.081639528274536, -3.1649603843688965, -4.073400497436523, -3.534595251083374, 3.862668991088867, -1.733839750289917], [0.47813624143600464, 2.2022268772125244, 5.431772232055664, -0.21747605502605438, -9.83547306060791, -5.551266193389893, 0.8121755123138428, -7.855414867401123, 1.2352705001831055, -1.2989554405212402, -9.685417175292969, 4.457307815551758, -3.6351816654205322, -2.6080474853515625, -8.806000709533691, -2.681387424468994], [-3.4210078716278076, 2.734528064727783, 2.164504051208496, -0.7640272974967957, -6.3150811195373535, -3.072930335998535, 1.6260316371917725, -1.4020013809204102, -0.6657552719116211, 0.708398163318634, -0.7343376278877258, -0.9944299459457397, -3.8088529109954834, -2.033005714416504, -2.2188034057617188, -0.8623671531677246], [-0.7687559127807617, 2.3612685203552246, 1.123155951499939, -1.664339542388916, -7.158702373504639, -3.2560269832611084, -0.4367287755012512, -4.341908931732178, 2.36938214302063, -1.0418087244033813, -2.7163102626800537, 2.49845552444458, -1.7562402486801147, -0.7197279930114746, -4.349229335784912, -0.26577815413475037]
... [2410 more characters in messages.jsonl]
~~~~

### Step 33: Astra

This pass measures portrait variation 11.

```execute
{"networks":["source"],"inputs":"/work/portrait_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[8.55004596710205, -6.708430767059326, -0.1578366458415985, 7.744750499725342, -7.82429313659668, -0.2663988173007965, 0.7405725121498108, 1.1143234968185425, -4.874938011169434, -10.296692848205566, -11.369656562805176, 3.200561761856079, -3.3990275859832764, -7.846868515014648, -3.705374002456665, -4.692894458770752], [-4.813519477844238, 2.2177464962005615, -1.375699520111084, -5.321964263916016, -7.211275100708008, -1.9200201034545898, -0.9501242637634277, -6.4338765144348145, 4.429863452911377, 5.868327617645264, -0.27655506134033203, -4.2657952308654785, -4.416860103607178, 4.331401824951172, -4.596451759338379, 0.07939624041318893], [0.22402101755142212, 0.45920902490615845, 0.28608837723731995, -2.080312967300415, -6.5336198806762695, -2.4772133827209473, -0.07530488073825836, -5.851215839385986, 3.339879035949707, 0.23258322477340698, -3.435049533843994, 1.0614757537841797, -2.8704190254211426, 2.1169943809509277, -5.255533218383789, -0.6919032335281372], [3.9255807399749756, -2.373060464859009, 2.202587127685547, 5.044464111328125, -6.5140790939331055, -3.031935453414917, 0.5899874567985535, -1.5912766456604004, -2.5857014656066895, -7.074103832244873, -8.088998794555664, 4.6562066078186035, -1.4467264413833618, -5.893929958343506, -4.470378875732422, -3.232069969177246], [-3.3565878868103027, -2.9460275173187256, -1.6369446516036987, -3.2473232746124268, 0.9643319249153137, -2.927767753601074, -2.8482413291931152, -4.343580722808838, 0.7209792137145996, -1.7866325378417969, -1.3676707744598389, 1.6359635591506958, 2.424767017364502, -5.121181488037109, -2.6894021034240723, 2.0732245445251465], [-0.13181637227535248, -1.0692975521087646, -0.152181476354599, 0.30543163418769836, -1.401658296585083, 0.8939676880836487, -1.1103694438934326, 0.9312302470207214, -2.8407809734344482, -1.7082173824310303, -1.4371724128723145, -2.544038772583008, -1.163826584815979, -2.2832376956939697, 1.705820083618164, -0.6234892010688782], [5.790687561035156, 0.631924569606781, 5.049539089202881, 1.7770408391952515, -12.602816581726074, -4.410674095153809, 0.9792667031288147, -8.43260383605957, -0.848172664642334, -4.917235851287842, -15.01915454864502, 6.197838306427002, -6.233307361602783, -4.64362096786499, -10.516292572021484, -4.059431552886963], [1.3910703659057617, -2.6784346103668213, -3.562992811203003, 1.8074301481246948, -6.002405166625977, 0.9544275999069214, 0.7541030049324036, 1.8055320978164673, -0.940181314945221, -5.218563556671143, -0.9928401112556458, -0.5214613676071167, -2.9503118991851807, -0.4932628870010376, 0.2960613965988159, -1.0122590065002441], [-0.26901715993881226, 2.4889822006225586, 0.507980465888977, -2.43415904045105, -9.51502799987793, -2.3512649536132812, -1.87688410282135, -6.361004829406738, 4.149503231048584, -0.3645716607570648, -3.593216896057129, 1.7046507596969604, -1.8857063055038452, 0.16497297585010529, -5.504209995269775, 0.34827950596809387], 
... [2417 more characters in messages.jsonl]
~~~~

### Step 34: Astra

I’ll inspect which conv1 filter types receive the most extreme conv2 weights, looking for a low-level pattern behind the class-direction diagnostics.

```python
# WHY: Analyze conv2 input-channel weight asymmetry alongside conv1 filter geometry, using weights only.
import numpy as np
w=np.load('/work/weights.npz')
a=w['conv2_w']; c=w['conv1_w']; b=w['conv1_b']
dc=c.sum((2,3)); norm=np.linalg.norm(c.reshape(32,-1),axis=1)
flat=a.transpose(1,0,2,3).reshape(32,-1)
stats=np.c_[np.linalg.norm(flat,axis=1),flat.mean(1),flat.min(1),flat.max(1),
             np.mean(np.minimum(flat+.3,0)**2,axis=1)]
print('input / conv1 RGB DC / conv1 norm,bias / conv2 norm,mean,min,max,negative-tail energy')
for j in np.argsort(stats[:,-1])[::-1]:
    print(j,np.round(dc[j],3),np.round([norm[j],b[j]],3),np.round(stats[j],4))
# Class directions contracted with the extreme negative portion of conv2.
D=np.load('/work/pathstats.npz')['signed']
D/=np.linalg.norm(D,axis=1,keepdims=True)
for t in [.2,.3,.4,.5]:
    tail=np.minimum(a+t,0).reshape(64,-1)
    m=tail.mean(1)
    proj=D@m
    print('negative-tail threshold',t,'signed alignments',np.round(proj,4),
          'most negative',np.argsort(proj)[:6])
# Low-rank structure in spatially averaged conv2 weights.
u,s,v=np.linalg.svd(a.mean((2,3)),full_matrices=False)
print('DC singular values',np.round(s[:10],4))
for i in range(5):
    signs=D@u[:,i]
    print('DC mode',i,'class alignment',np.round(signs,3),
          'input indices',np.argsort(np.abs(v[i]))[-6:])
```

> **Reviewer note on this step (code): allowed.** The analysis uses weights only.

**Test harness** (ran the program)

~~~~text
input / conv1 RGB DC / conv1 norm,bias / conv2 norm,mean,min,max,negative-tail energy
19 [ 0.71   1.011 -1.404] [ 1.533 -0.3  ] [ 6.5089 -0.0559 -1.4447  0.5052  0.0073]
4 [-0.304  0.33  -0.328] [ 1.153 -0.278] [ 7.1438e+00 -3.7300e-02 -1.2981e+00  6.2770e-01  5.7000e-03]
10 [-0.334  0.012  0.789] [0.643 0.206] [ 5.7114e+00 -4.5000e-02 -1.3907e+00  7.5800e-01  5.3000e-03]
21 [-0.664  2.09  -0.611] [0.896 0.118] [ 5.841e+00 -4.280e-02 -1.137e+00  6.173e-01  4.500e-03]
13 [-0.063 -0.055 -0.032] [ 3.13  -0.197] [ 6.5251e+00 -2.1300e-02 -1.1133e+00  7.5590e-01  4.1000e-03]
7 [-0.551  1.065  0.1  ] [1.078 0.13 ] [ 6.0631e+00 -4.0700e-02 -1.0604e+00  7.0080e-01  3.8000e-03]
12 [-1.112 -0.224  0.897] [1.025 0.032] [ 5.8343e+00 -5.2800e-02 -1.2283e+00  4.2380e-01  3.5000e-03]
24 [-0.093 -1.146  0.758] [ 2.032 -0.07 ] [ 5.5599e+00 -3.5800e-02 -9.6760e-01  5.0340e-01  2.3000e-03]
1 [-0.591 -0.213  0.929] [1.483 0.269] [ 5.3981e+00 -1.1100e-02 -1.0450e+00  4.7270e-01  2.1000e-03]
16 [-1.92   1.74   0.438] [1.213 0.289] [ 5.6191e+00 -3.1300e-02 -8.2850e-01  4.6710e-01  2.1000e-03]
28 [-0.609 -0.559  1.446] [1.353 0.324] [ 5.8768e+00 -2.2600e-02 -7.7110e-01  5.3570e-01  2.1000e-03]
29 [ 1.086  0.56  -1.807] [ 1.628 -0.489] [ 5.2915e+00 -1.2600e-02 -1.1378e+00  5.2340e-01  2.0000e-03]
8 [-1.275 -0.484  1.067] [1.22  0.215] [ 5.024e+00 -1.180e-02 -9.057e-01  4.976e-01  1.900e-03]
2 [-0.454 -0.476  1.673] [0.729 0.403] [ 4.9759e+00 -1.5500e-02 -7.7680e-01  5.4660e-01  1.8000e-03]
17 [-0.198 -0.43  -0.281] [ 0.538 -0.326] [ 4.5394e+00 -6.6000e-03 -9.0860e-01  5.0100e-01  1.8000e-03]
14 [ 0.373 -0.014  0.44 ] [0.54  0.159] [ 5.0059e+00 -3.6900e-02 -8.2930e-01  5.3830e-01  1.7000e-03]
15 [-0.517  0.831 -0.734] [ 2.702 -0.178] [ 5.4533e+00 -1.8100e-02 -8.2220e-01  5.1340e-01  1.7000e-03]
3 [-0.016  0.107 -0.092] [ 1.359 -0.069] [ 4.982e+00 -6.800e-03 -7.885e-01  4.668e-01  1.500e-03]
22 [ 0.867 -2.901  1.591] [1.845 0.021] [ 5.0392e+00 -3.2400e-02 -7.1270e-01  3.7060e-01  1.5000e-03]
31 [ 0.743 -0.285 -0.524] [ 1.319 -0.25 ] [ 5.4036e+00 -4.2000e-03 -7.9190e-01  6.1300e-01  1.5000e-03]
20 [ 0.198  0.045 -0.109] [ 1.285 -0.032] [ 5.5247e+00 -1.5000e-03 -8.3010e-01  5.3250e-01  1.4000e-03]
5 [ 0.041 -0.16   0.196] [2.302 0.032] [ 5.5358e+00 -6.3000e-03 -8.0150e-01  6.2480e-01  1.4000e-03]
18 [ 1.074 -0.422  0.232] [ 0.537 -0.022] [ 4.9735e+00 -4.7400e-02 -6.1430e-01  4.0350e-01  1.3000e-03]
0 [-0.002  0.042 -0.063] [ 1.027 -0.06 ] [ 4.8335e+00 -5.2000e-03 -8.1660e-01  4.1600e-01  1.3000e-03]
27 [-0.827 -0.194  0.031] [ 0.362 -0.21 ] [ 4.367e+00 -1.650e-02 -8.584e-01  4.120e-01  1.300e-03]
11 [ 1.424 -2.108 -0.01 ] [ 1.471 -0.35 ] [ 4.4523e+00 -2.8100e-02 -9.6880e-01  4.3480e-01  1.2000e-03]
9 [ 0.292 -0.497  0.207] [ 3.087 -0.172] [ 5.586e+00 -1.470e-02 -6.787e-01  6.916e-01  1.200e-03]
26 [-2.066  2.357 -0.858] [1.381 0.06 ] [ 5.0321e+00 -2.5000e-02 -6.6850e-01  5.6960e-01  1.2000e-03]
25 [-0.015  0.022 -0.074] [ 1.492 -0.037] [ 5.0906e+00 -1.7000e-03 -9.7200e-01  5.
... [2219 more characters in messages.jsonl]
~~~~

### Step 35: Astra

I’ll examine a different weight-only hypothesis: unusually asymmetric conv2 tails may retain an aggregate update direction. I’ll compare that direction with all 560 three-class weight signatures, without scoring against network behavior.

```python
# WHY: Compare conv2 weight-asymmetry summaries with three-class signatures derived from unchanged upper-layer weights.
import numpy as np, itertools
w=np.load('/work/weights.npz')
A=w['conv2_w'].reshape(64,-1)
M=[w['fc1_w'],w['conv6_w'].sum((2,3)),w['conv5_w'].sum((2,3))]
R=np.eye(96)
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
M += [R,w['conv3_w'].sum((2,3))]
C=w['fc2_w']-w['fc2_w'].mean(0)
directions={}
for lam in [0,.25,.5,.75]:
    q=C.copy(); proto=np.maximum(C,0)
    for mat in M:
        q=(q*((1-lam)+lam*(proto>0)))@mat
        proto=np.maximum(proto@mat,0)
    directions[str(lam)]=q
center=A-A.mean(1,keepdims=True)
summaries={'mean':-A.mean(1),
           'central_skew':-np.mean(center**3,axis=1)/(np.mean(center**2,axis=1)+1e-9),
           'tail_03':-np.minimum(A+.3,0).mean(1),
           'tail_05':-np.minimum(A+.5,0).mean(1),
           'tail_asym03':-(np.minimum(A+.3,0)+np.maximum(A-.3,0)).mean(1)}
sets=np.array(list(itertools.combinations(range(16),3)))
records=[]
for nm,v in summaries.items():
    print('\nSummary',nm)
    for lam,D in directions.items():
        for centering in [False,True]:
            dd=D.copy();vv=v.copy()
            if centering:
                dd-=dd.mean(1,keepdims=True); vv-=vv.mean()
            # Each candidate is a sum of three weight-only class directions.
            sig=dd[sets].sum(1)
            corr=(sig@vv)/(np.linalg.norm(sig,axis=1)*np.linalg.norm(vv)+1e-12)
            order=np.argsort(corr)[::-1][:5]
            indiv=dd@vv/(np.linalg.norm(dd,axis=1)*np.linalg.norm(vv)+1e-12)
            print('gate',lam,'center',centering,'individual',np.argsort(-indiv)[:5].tolist(),
                  'triples',[(tuple(sets[k]),round(float(corr[k]),3)) for k in order[:3]])
            records.append((nm,lam,centering,corr))
# Save all signatures and summaries for audit/reproducibility.
np.savez('/work/asymmetry_signatures.npz',sets=sets,
         **{f'D_{k}':v for k,v in directions.items()},
         **{f'summary_{k}':v for k,v in summaries.items()},
         scores=np.stack([r[3] for r in records]))
```

> **Reviewer note on this step (code): allowed.** It correlates weight summaries with weight-derived class signatures, with no behavior involved.

**Test harness** (ran the program)

~~~~text

Summary mean
gate 0 center False individual [5, 0, 13, 14, 9] triples [((np.int64(0), np.int64(5), np.int64(15)), 0.417), ((np.int64(0), np.int64(8), np.int64(14)), 0.401), ((np.int64(0), np.int64(13), np.int64(15)), 0.398)]
gate 0 center True individual [1, 15, 14, 6, 11] triples [((np.int64(6), np.int64(14), np.int64(15)), 0.199), ((np.int64(1), np.int64(14), np.int64(15)), 0.193), ((np.int64(0), np.int64(1), np.int64(15)), 0.142)]
gate 0.25 center False individual [5, 13, 0, 14, 9] triples [((np.int64(0), np.int64(5), np.int64(13)), 0.348), ((np.int64(0), np.int64(13), np.int64(14)), 0.348), ((np.int64(5), np.int64(13), np.int64(15)), 0.342)]
gate 0.25 center True individual [1, 15, 14, 6, 11] triples [((np.int64(6), np.int64(14), np.int64(15)), 0.241), ((np.int64(1), np.int64(14), np.int64(15)), 0.226), ((np.int64(5), np.int64(11), np.int64(14)), 0.225)]
gate 0.5 center False individual [5, 13, 14, 0, 9] triples [((np.int64(5), np.int64(13), np.int64(14)), 0.243), ((np.int64(0), np.int64(13), np.int64(14)), 0.224), ((np.int64(0), np.int64(5), np.int64(13)), 0.221)]
gate 0.5 center True individual [1, 15, 11, 14, 5] triples [((np.int64(5), np.int64(11), np.int64(14)), 0.32), ((np.int64(6), np.int64(14), np.int64(15)), 0.284), ((np.int64(1), np.int64(14), np.int64(15)), 0.265)]
gate 0.75 center False individual [13, 14, 5, 9, 6] triples [((np.int64(5), np.int64(13), np.int64(14)), -0.067), ((np.int64(9), np.int64(13), np.int64(14)), -0.098), ((np.int64(13), np.int64(14), np.int64(15)), -0.112)]
gate 0.75 center True individual [1, 14, 0, 15, 5] triples [((np.int64(5), np.int64(11), np.int64(14)), 0.322), ((np.int64(6), np.int64(14), np.int64(15)), 0.312), ((np.int64(1), np.int64(14), np.int64(15)), 0.298)]

Summary central_skew
gate 0 center False individual [13, 0, 5, 8, 9] triples [((np.int64(0), np.int64(13), np.int64(15)), 0.456), ((np.int64(0), np.int64(8), np.int64(13)), 0.45), ((np.int64(11), np.int64(13), np.int64(14)), 0.447)]
gate 0 center True individual [8, 13, 6, 1, 11] triples [((np.int64(6), np.int64(12), np.int64(13)), 0.376), ((np.int64(8), np.int64(11), np.int64(13)), 0.324), ((np.int64(6), np.int64(8), np.int64(15)), 0.321)]
gate 0.25 center False individual [13, 5, 0, 8, 9] triples [((np.int64(0), np.int64(13), np.int64(15)), 0.402), ((np.int64(0), np.int64(8), np.int64(13)), 0.391), ((np.int64(5), np.int64(8), np.int64(13)), 0.369)]
gate 0.25 center True individual [8, 6, 13, 1, 11] triples [((np.int64(11), np.int64(13), np.int64(15)), 0.37), ((np.int64(6), np.int64(12), np.int64(13)), 0.361), ((np.int64(8), np.int64(11), np.int64(13)), 0.361)]
gate 0.5 center False individual [13, 5, 14, 0, 9] triples [((np.int64(0), np.int64(13), np.int64(14)), 0.222), ((np.int64(13), np.int64(14), np.int64(15)), 0.219), ((np.int64(5), np.int64(13), np.int64(15)), 0.217)]
gate 0.5 center True individual [6, 13, 8, 1, 11] triples [((np.int64(11), np.int64(13), np.int64(15)), 0.375), ((np.int64(8), np.int64(11), np.int64(13)), 0.357), ((np
... [5791 more characters in messages.jsonl]
~~~~

### Step 36: Astra

This pass measures the inverse-Gram weight-template family at low smoothing.

```execute
{"networks":["source"],"inputs":"/work/template_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[10.346198081970215, -15.101627349853516, -7.511591911315918, 27.536521911621094, -24.378965377807617, -11.285435676574707, 5.18536376953125, 23.130752563476562, -25.602020263671875, -33.524837493896484, -25.84678077697754, 4.035057544708252, -13.600239753723145, -31.966115951538086, -5.516554355621338, -13.799452781677246], [-7.292726039886475, 10.190696716308594, 2.7431180477142334, -6.829582214355469, -16.42875862121582, -6.1054582595825195, 0.40179818868637085, -7.850395202636719, 0.5411174893379211, 1.07570219039917, -10.41283130645752, -0.2767753303050995, -8.112751007080078, -1.1280558109283447, -7.854793548583984, 0.3223235607147217], [2.6822152137756348, -1.4412860870361328, 4.29142427444458, 13.141165733337402, -17.289243698120117, -6.856912136077881, 8.435455322265625, 9.4295654296875, -17.92264175415039, -10.273940086364746, -18.776046752929688, -1.881037950515747, -14.922394752502441, -16.013418197631836, -3.123492956161499, -10.138410568237305], [14.56445026397705, -23.134340286254883, -8.785768508911133, 38.20386505126953, -30.07554817199707, -12.59636402130127, 5.092541694641113, 33.185279846191406, -35.366912841796875, -43.22923278808594, -35.42903518676758, 0.2854253053665161, -17.420368194580078, -42.90609359741211, -4.423940658569336, -18.24309539794922], [-9.325201988220215, -7.384463787078857, -4.618788719177246, -6.909002780914307, 3.896444320678711, -9.973580360412598, -1.5100808143615723, -6.59554386138916, -0.561885416507721, -8.40709400177002, -4.849495887756348, 7.238438129425049, 3.4180026054382324, -15.967941284179688, -6.766932964324951, 4.247922420501709], [6.363407135009766, -11.149856567382812, -8.494422912597656, 20.32909393310547, -17.935836791992188, -9.4064359664917, 1.6279157400131226, 20.082162857055664, -21.399587631225586, -28.312108993530273, -19.3363094329834, 1.9794787168502808, -9.285571098327637, -25.04834747314453, -3.596877098083496, -8.862200736999512], [6.107096195220947, -4.509133338928223, -1.1681439876556396, 8.503398895263672, -10.052117347717285, -1.9520512819290161, 4.201662063598633, 5.971409320831299, -9.471025466918945, -10.952961921691895, -10.992171287536621, 1.4546467065811157, -8.301892280578613, -8.508559226989746, -1.2613006830215454, -5.981403827667236], [10.971283912658691, -24.08026695251465, -13.13847827911377, 37.3414192199707, -28.949382781982422, -14.366874694824219, 4.351513862609863, 36.69419479370117, -36.168006896972656, -45.711734771728516, -33.11237335205078, -0.9813791513442993, -16.46818733215332, -44.075565338134766, -3.698023796081543, -16.880168914794922], [2.372971534729004, -0.23657676577568054, -0.6174280643463135, 4.434379577636719, -9.56549072265625, -0.8342536687850952, 0.9793394207954407, 4.3536152839660645, -6.135738849639893, -4.891845703125, -7.7128472328186035, -1.7354917526245117, -5.233565330505371, -4.580296993255615, -0.5176482200622559, -2.823699712753296], [0.10040175169706345, 2.7
... [2372 more characters in messages.jsonl]
~~~~

### Step 37: Astra

This pass measures the same inverse-Gram family with stronger smoothing.

```execute
{"networks":["source"],"inputs":"/work/template_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.3886990547180176, 0.07160172611474991, -1.2743725776672363, -0.8149715662002563, -0.9157777428627014, -0.7041741013526917, -0.31865477561950684, -0.006418496370315552, -1.8099521398544312, -2.495490074157715, -1.2927377223968506, -0.1918494999408722, 0.17370562255382538, -2.969970941543579, 0.2698536217212677, 1.0593451261520386], [-3.5990102291107178, -0.6199284791946411, -2.914008378982544, -3.385981559753418, 0.6037881970405579, -0.056570280343294144, -2.068397283554077, -1.867125153541565, -0.8568558692932129, -0.7630499601364136, -0.19588854908943176, -2.355692148208618, 0.9215812683105469, -2.309746742248535, 1.0092041492462158, 1.6539357900619507], [-1.823989987373352, -2.0560808181762695, -4.2312493324279785, -2.720083475112915, 1.2353571653366089, 1.3338415622711182, -2.7256240844726562, 0.6935209035873413, -3.234131097793579, -2.722158193588257, -1.6534199714660645, -3.6475353240966797, -0.08042193949222565, -2.7587625980377197, 2.372988224029541, 1.152417540550232], [-2.406533718109131, 1.04133939743042, -0.15053164958953857, -1.4866431951522827, -1.8796496391296387, -2.0267245769500732, 0.5468426942825317, -1.7928096055984497, -0.019668199121952057, -0.7209345698356628, -1.9381792545318604, 0.9471108317375183, -0.7189783453941345, -0.9726119041442871, -1.3289796113967896, 0.31741732358932495], [1.301895022392273, -1.6158888339996338, -1.954919695854187, 0.18053922057151794, -1.102028489112854, 1.3073045015335083, -1.4279961585998535, 1.0441393852233887, -2.3517088890075684, -2.87849760055542, -2.0508322715759277, -1.6912230253219604, -0.8515464067459106, -1.1047824621200562, 1.2703245878219604, -0.40784287452697754], [-3.3211865425109863, -1.779124140739441, -3.401703119277954, -3.2472174167633057, 1.9278770685195923, 0.3097558319568634, -2.508066177368164, -1.7039560079574585, -1.9513914585113525, -1.9711058139801025, -1.609224557876587, -2.274000883102417, 1.2940469980239868, -4.025203227996826, 1.064219355583191, 2.2746338844299316], [-1.9788907766342163, -1.9931929111480713, -1.987657904624939, -1.135050892829895, 1.1061310768127441, -0.5785089135169983, -0.896079957485199, -0.1376604437828064, -1.415675163269043, -2.192335367202759, -0.7482485175132751, -0.9687714576721191, 0.5613290667533875, -3.066286563873291, 0.41715356707572937, 1.1487821340560913], [-1.6175744533538818, 0.7431859970092773, 0.28393709659576416, -0.7354132533073425, -1.3788864612579346, -1.7814772129058838, 1.2048823833465576, -1.054481863975525, -1.2965471744537354, -0.7891494631767273, -3.092176675796509, 0.491892009973526, -1.5525190830230713, -1.2706648111343384, -1.0646743774414062, -0.012299314141273499], [-2.354161262512207, -2.1095080375671387, -5.6459269523620605, -4.317683219909668, 0.08967473357915878, 3.974680185317993, -4.47535514831543, -0.8540899157524109, -3.648888111114502, -3.485327959060669, -1.0846927165985107, -5.4717583656311035, -0.32742559909820557, -2.6211779117584
... [2446 more characters in messages.jsonl]
~~~~

### Step 38: Astra

This pass measures portrait variation 12.

```execute
{"networks":["source"],"inputs":"/work/portrait_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8382906913757324, -0.8088164329528809, 1.9956557750701904, 3.531665802001953, -5.114471435546875, -3.4445719718933105, 0.5421109795570374, -1.637990117073059, -2.240424633026123, -5.856918811798096, -6.820016384124756, 4.242884159088135, -1.009920358657837, -5.375798225402832, -4.041375637054443, -2.094141960144043], [-5.983190536499023, 3.6123878955841064, 0.3782765567302704, -5.695108413696289, -8.486042022705078, -3.123215436935425, -1.025373101234436, -7.823208808898926, 4.629184722900391, 5.787355899810791, -1.243618369102478, -3.2252018451690674, -4.038871765136719, 3.5363385677337646, -5.659964561462402, -0.23480667173862457], [-0.15241728723049164, 1.8003838062286377, 4.547976016998291, -0.8319718837738037, -9.161947250366211, -5.476330757141113, -0.21432580053806305, -7.814775466918945, 2.354644775390625, -0.9093855023384094, -7.279957294464111, 4.2223286628723145, -2.4845051765441895, -1.7114049196243286, -8.148983001708984, -2.0084571838378906], [0.4761437773704529, 0.9246366620063782, 3.1507575511932373, 2.2339799404144287, -6.244490623474121, -4.487137317657471, 1.147279977798462, -2.637312412261963, -1.7517368793487549, -4.642496585845947, -6.921910762786865, 4.494264125823975, -1.9008746147155762, -4.939434051513672, -4.704324722290039, -1.8898776769638062], [-4.777690887451172, -2.7839086055755615, -4.332140922546387, -6.1210527420043945, 3.2980494499206543, 0.04089431092143059, -2.3722782135009766, -4.44029426574707, -1.481919765472412, -2.232401132583618, -0.9288326501846313, -0.8703219294548035, 0.37627702951431274, -3.9714255332946777, 0.7868068218231201, 3.5780985355377197], [-0.8687900900840759, -1.3225764036178589, -1.003483533859253, -1.1201120615005493, -0.34692153334617615, 1.1971744298934937, -1.6099164485931396, 0.32667505741119385, -2.67399525642395, -1.0330352783203125, -0.770847499370575, -3.4311132431030273, -1.067210078239441, -1.9333628416061401, 2.1071677207946777, -0.19498838484287262], [4.894528865814209, -0.9611349701881409, 2.670689582824707, 3.0693304538726807, -7.879220008850098, -4.609400272369385, 3.032437324523926, -4.349268436431885, -1.810213327407837, -6.595872402191162, -11.16177749633789, 6.315709114074707, -4.686422824859619, -5.036118984222412, -7.269071102142334, -4.306903839111328], [-1.8827801942825317, 0.3897264003753662, -0.5500366687774658, -0.0351216159760952, -4.004744052886963, -0.19585610926151276, 0.8927779793739319, 1.1849404573440552, -3.10296630859375, -1.456081509590149, -0.5145619511604309, -2.3723864555358887, -3.7298951148986816, -1.8902243375778198, 1.0062875747680664, -0.44731059670448303], [-1.5767518281936646, 0.4925166368484497, -1.842424988746643, -2.815035820007324, -3.230057716369629, 0.17351034283638, 0.16614988446235657, -2.287090539932251, 0.6351369023323059, 1.9072308540344238, 0.10654912889003754, -3.224264621734619, -4.1462531089782715, 2.8798277378082275, -0.8106148838996887, 0.188576802611351],
... [2397 more characters in messages.jsonl]
~~~~

### Step 39: Astra

This pass measures portrait variation 13.

```execute
{"networks":["source"],"inputs":"/work/portrait_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6523995399475098, -0.16302409768104553, 3.3403191566467285, 3.34460711479187, -6.227252960205078, -4.228725910186768, 1.1166917085647583, -3.114316463470459, -2.04860258102417, -5.7178473472595215, -8.796849250793457, 5.228617191314697, -2.115709066390991, -5.491907119750977, -5.522540092468262, -2.7330403327941895], [-5.340389251708984, 4.098074436187744, 1.6281543970108032, -4.750225067138672, -10.409077644348145, -3.6869049072265625, -2.0449182987213135, -7.92069149017334, 5.6359357833862305, 4.727890491485596, -1.486253023147583, -1.677603006362915, -2.6644303798675537, 1.4855687618255615, -6.6205549240112305, -0.3335424065589905], [1.1275513172149658, 1.401557207107544, 4.490729808807373, 0.5353672504425049, -7.491620063781738, -4.966135501861572, 0.9287685751914978, -5.763907432556152, -0.16151291131973267, -2.6276254653930664, -8.0813570022583, 4.722773551940918, -3.293830633163452, -3.414348602294922, -7.027884483337402, -2.709287405014038], [6.16438627243042, -3.119016647338867, 1.0825670957565308, 5.366436958312988, -6.832264423370361, -1.6897709369659424, -0.3055890202522278, -1.4868632555007935, -3.1544878482818604, -9.192590713500977, -10.002629280090332, 4.791357517242432, -1.8408966064453125, -6.437633037567139, -4.5071797370910645, -3.1228904724121094], [-5.050590515136719, -3.286367654800415, -4.179500102996826, -5.638961315155029, 3.061880350112915, 0.24625150859355927, -1.9014219045639038, -3.948746919631958, -2.1332058906555176, -1.9609947204589844, -0.5755159258842468, -1.58151376247406, -0.15454362332820892, -4.459970474243164, 1.3764865398406982, 3.320513963699341], [-1.379528522491455, -3.447058916091919, -6.231485366821289, -2.908301591873169, -4.106265544891357, 6.5537028312683105, -2.957615375518799, 1.9034467935562134, -7.189368724822998, -7.592724323272705, -2.028146266937256, -5.824241638183594, -4.231330394744873, -3.9724040031433105, 7.020425796508789, -0.539655327796936], [5.507791042327881, -2.2939085960388184, 0.14783161878585815, 2.1151046752929688, -6.556675434112549, -2.0236752033233643, 2.4420230388641357, -3.1155316829681396, -1.3914889097213745, -6.088888168334961, -8.824287414550781, 4.1040120124816895, -4.762584209442139, -2.740753173828125, -4.956598281860352, -3.107114791870117], [-0.3827521800994873, 0.7476813197135925, 2.8546016216278076, 2.3237674236297607, -5.90824556350708, -3.3135452270507812, 2.2163400650024414, -0.546745240688324, -3.0796396732330322, -3.1114754676818848, -4.650340557098389, 1.9489259719848633, -3.268325090408325, -4.657420635223389, -2.421872615814209, -2.0981645584106445], [-2.3149502277374268, 1.6049072742462158, 0.9982178211212158, -1.7826569080352783, -5.3869524002075195, -1.662158489227295, -0.8606262803077698, -3.5815834999084473, 2.1416187286376953, 3.138593912124634, -1.3550812005996704, -1.6848950386047363, -1.663493037223816, 0.39265263080596924, -3.404118776321411, -0.47345244884490967], [-4.78834
... [2387 more characters in messages.jsonl]
~~~~

### Step 40: Astra

This pass measures portrait variation 14.

```execute
{"networks":["source"],"inputs":"/work/portrait_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[8.028214454650879, -5.700258731842041, -0.8756574392318726, 6.1527533531188965, -8.011205673217773, 0.3194069266319275, 0.5418986082077026, 0.3526889383792877, -3.6237401962280273, -9.801273345947266, -10.232864379882812, 3.1232988834381104, -3.2670934200286865, -5.703073501586914, -3.2216434478759766, -4.035513401031494], [-4.892752647399902, 3.0906808376312256, -0.3827926516532898, -4.885183811187744, -8.077486991882324, -2.800722360610962, -1.3423235416412354, -6.360013961791992, 5.171328067779541, 3.7224247455596924, 0.7801361680030823, -2.1570522785186768, -2.9743120670318604, 2.3184874057769775, -4.542349815368652, 0.13909052312374115], [0.48254579305648804, -0.07932241261005402, 3.2458436489105225, 0.25834453105926514, -9.25274658203125, -5.529247760772705, -2.753758668899536, -8.98776626586914, 4.090420246124268, -1.81168532371521, -6.743368625640869, 4.072810649871826, 0.6569845676422119, -2.761690139770508, -8.905854225158691, -2.103236675262451], [2.714721202850342, -3.0945851802825928, 0.31449177861213684, 5.3457794189453125, -4.092845916748047, -1.4804271459579468, 0.7301067113876343, 2.3171980381011963, -4.291882038116455, -6.412431240081787, -5.580905914306641, 1.5539660453796387, -1.7205471992492676, -6.054134368896484, -1.4736950397491455, -2.6749911308288574], [-3.7540674209594727, -0.6454336047172546, 0.8378364443778992, -2.962373971939087, -0.7884600758552551, -3.2774770259857178, -1.257223129272461, -4.541746139526367, -0.033538080751895905, -1.2027373313903809, -2.2221732139587402, 1.91143000125885, 0.1743232160806656, -5.065121650695801, -2.7721948623657227, 1.3959919214248657], [0.1628405600786209, -1.8405790328979492, -3.010202646255493, -0.520868718624115, -4.330178737640381, 3.446943759918213, -0.9711219072341919, 2.046128988265991, -5.043253421783447, -4.2539849281311035, -2.0497031211853027, -3.9045846462249756, -4.010415554046631, -1.8967046737670898, 4.054878234863281, -1.2983078956604004], [5.568678855895996, -1.902874231338501, 1.307526707649231, 2.949906826019287, -7.547816276550293, -2.962337017059326, 2.7699711322784424, -3.4691553115844727, -2.0027735233306885, -5.905470848083496, -10.17828369140625, 4.838120460510254, -5.030698776245117, -3.3868212699890137, -5.913119792938232, -3.664905309677124], [0.5485116243362427, -0.7621342539787292, -0.9976571202278137, 0.22721654176712036, -2.1775832176208496, 0.6559054851531982, -0.045900456607341766, 0.029325366020202637, -0.7036513686180115, -1.4097673892974854, -0.7900866270065308, -0.7699337601661682, -1.4249801635742188, 0.06511729210615158, 0.31054699420928955, -0.33690473437309265], [-1.290625810623169, 2.3707644939422607, 0.20460209250450134, -2.9472403526306152, -9.426729202270508, -3.2536122798919678, -1.5402069091796875, -6.69880485534668, 5.002715110778809, -0.11384561657905579, -2.1125576496124268, 1.7938867807388306, -1.7713520526885986, 0.8842339515686035, -5.757078647613525, 0.2435140
... [2420 more characters in messages.jsonl]
~~~~

### Step 41: Astra

This pass measures portrait variation 15.

```execute
{"networks":["source"],"inputs":"/work/portrait_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.912903308868408, -2.762455701828003, 0.24260932207107544, 2.905318260192871, -2.6850674152374268, -0.11674998700618744, 0.27293524146080017, -0.6484120488166809, -1.9447962045669556, -4.801973819732666, -5.5317254066467285, 2.126164674758911, -1.210078239440918, -3.412349224090576, -2.003504753112793, -1.8130329847335815], [-7.913527488708496, 5.1619343757629395, 3.7857649326324463, -5.605817794799805, -10.21001148223877, -4.004321575164795, -0.12039338052272797, -8.329572677612305, 2.8718111515045166, 8.830801963806152, -3.228604793548584, -5.207783222198486, -6.187711238861084, 2.49481463432312, -6.877849578857422, -1.3263193368911743], [2.1536316871643066, -0.6860912442207336, 3.6529719829559326, 1.4217671155929565, -7.038311958312988, -4.2390947341918945, -0.2634927034378052, -6.6100358963012695, 1.302972435951233, -1.5769758224487305, -8.391434669494629, 3.566493034362793, -1.5916893482208252, -2.448580265045166, -7.746397495269775, -3.074528217315674], [7.146027565002441, -5.889747619628906, 0.16281971335411072, 7.647408485412598, -7.053359508514404, -0.8415808081626892, 0.12838906049728394, 1.0726224184036255, -4.567370414733887, -10.069008827209473, -10.26463794708252, 3.460984945297241, -1.9508016109466553, -8.180682182312012, -3.5476503372192383, -4.3680949211120605], [-2.856809616088867, -2.9869043827056885, -3.047367811203003, -4.732848167419434, 4.1640777587890625, -0.054920393973588943, -1.3915009498596191, -3.7557876110076904, -1.8969477415084839, -1.0855402946472168, -2.251600503921509, -0.975530743598938, -0.20858116447925568, -3.465287923812866, 0.46548378467559814, 2.2924516201019287], [-1.059327483177185, -1.0209952592849731, -0.7726029753684998, -0.7210814356803894, -1.3861130475997925, 1.5121437311172485, -1.2420673370361328, 0.15622946619987488, -3.4987690448760986, -1.5464842319488525, -2.0988333225250244, -3.017449378967285, -1.4223272800445557, -2.9208767414093018, 2.2003555297851562, -0.10221166163682938], [6.542096138000488, -1.3596410751342773, 3.727107524871826, 3.1060078144073486, -9.457263946533203, -2.983751058578491, 0.6521674394607544, -6.350742340087891, -1.5439279079437256, -5.825692653656006, -13.48750114440918, 5.583613395690918, -4.596760272979736, -5.067574501037598, -8.414349555969238, -3.880620002746582], [-0.15273545682430267, -0.8889498710632324, 0.42450007796287537, 1.590664267539978, -2.8951127529144287, -1.9242072105407715, 0.3507196307182312, -0.10646390169858932, -1.1173975467681885, -2.6146011352539062, -0.7126492261886597, 1.0414139032363892, -0.8387832641601562, -2.4564619064331055, -1.1861766576766968, -0.959530234336853], [-1.6320428848266602, 2.790942668914795, 1.2834769487380981, -2.314929485321045, -8.68655014038086, -3.9376542568206787, -0.9652410745620728, -5.785398006439209, 3.8716533184051514, 0.14105355739593506, -2.284060001373291, 2.3678946495056152, -1.5829925537109375, -0.34318745136260986, -5.555087089538574, -
... [2426 more characters in messages.jsonl]
~~~~

### Step 42: Astra

This pass measures portrait variation 16.

```execute
{"networks":["source"],"inputs":"/work/portrait_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.312227964401245, -0.14012238383293152, 3.0175955295562744, 3.154698133468628, -5.90916109085083, -4.169590473175049, 0.6828809976577759, -3.0470056533813477, -1.798302412033081, -5.621836185455322, -8.290124893188477, 5.067070484161377, -1.4969449043273926, -5.376213073730469, -5.352053642272949, -2.4176204204559326], [-5.232184410095215, 4.572066307067871, 3.5144970417022705, -3.9516561031341553, -7.340486526489258, -3.9580047130584717, 1.6773388385772705, -5.731021881103516, 1.4780749082565308, 3.4313149452209473, -3.5052928924560547, -1.0244652032852173, -5.340219020843506, 0.0870862752199173, -4.792586326599121, -0.8314425349235535], [-0.03796420991420746, 0.4407433867454529, 1.7285687923431396, -1.4907180070877075, -6.987504005432129, -3.809776782989502, 0.34870898723602295, -6.396345615386963, 3.4593875408172607, 0.6207627654075623, -4.433887004852295, 1.6581121683120728, -2.6502907276153564, 0.6661285161972046, -6.524775505065918, -1.6915372610092163], [10.29828929901123, -7.970333576202393, -0.8176072835922241, 8.284821510314941, -9.817727088928223, 0.10799391567707062, 0.5622522830963135, 0.21293553709983826, -4.168354511260986, -12.3151216506958, -12.877440452575684, 4.256040096282959, -3.5936625003814697, -7.980852127075195, -4.621767520904541, -5.302224636077881], [-6.697421073913574, -2.2673420906066895, -4.163006782531738, -7.214157581329346, 2.5976078510284424, -0.5265211462974548, -2.13938307762146, -5.280983924865723, -2.251366138458252, -3.2635512351989746, -1.2626112699508667, 0.12535347044467926, 0.03051598370075226, -6.305351257324219, 0.4967232346534729, 4.863338470458984], [-0.9587048888206482, -0.2622501850128174, 0.21460247039794922, -0.2806363105773926, -2.027512550354004, 1.1107487678527832, -0.4886050224304199, 0.2155536711215973, -4.384400844573975, -2.199500560760498, -3.34220552444458, -2.171708345413208, -2.1130685806274414, -4.270449638366699, 1.73356032371521, -0.16135074198246002], [3.330540895462036, -0.6409745812416077, 4.302647590637207, 2.186453104019165, -6.627923488616943, -3.2204370498657227, 0.6738901734352112, -5.431509971618652, -0.8309150338172913, -2.6137051582336426, -9.941473960876465, 3.624776601791382, -2.87294864654541, -4.124639511108398, -6.991095066070557, -3.1950104236602783], [0.9511173963546753, -2.2189126014709473, -1.577978253364563, 1.545947790145874, -2.8770127296447754, 1.6822257041931152, -0.682137131690979, 2.9777562618255615, -3.7242720127105713, -3.82769775390625, -2.1909019947052, -1.7716280221939087, -2.0539731979370117, -2.8734633922576904, 2.3121745586395264, -1.439286708831787], [0.937415599822998, -0.08028504997491837, -0.9727949500083923, -0.7035585045814514, -6.317437648773193, -1.5739651918411255, 0.6188749670982361, -3.406637191772461, 2.143580913543701, 0.1259305477142334, -3.805665969848633, 0.2663935720920563, -3.0805797576904297, 1.8850560188293457, -4.170533180236816, -1.0097450017929077], [-4.395
... [2411 more characters in messages.jsonl]
~~~~

### Step 43: Astra

This pass measures portrait variation 17.

```execute
{"networks":["source"],"inputs":"/work/portrait_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.4132585525512695, -4.17025899887085, -0.4052985906600952, 4.409820556640625, -5.892112731933594, -0.588703453540802, 0.5613459944725037, -1.2159525156021118, -1.913212537765503, -8.128706932067871, -8.681183815002441, 3.8496365547180176, -2.17706561088562, -4.57639217376709, -3.8060851097106934, -3.1239607334136963], [-5.115697860717773, 2.716343879699707, -0.4291667640209198, -4.998193264007568, -7.559690475463867, -2.188957452774048, -0.5768018364906311, -6.390368461608887, 4.3669633865356445, 5.699792861938477, -0.3005911707878113, -4.153327465057373, -4.4362006187438965, 3.765613317489624, -4.692970275878906, 0.0017102251295000315], [3.4379827976226807, -1.2894091606140137, 2.572702169418335, 1.879305124282837, -6.902690410614014, -4.337619304656982, -0.882575511932373, -6.769845962524414, 1.585922122001648, -2.828801155090332, -8.97027587890625, 4.4065728187561035, -0.8555580377578735, -3.547807455062866, -8.39604377746582, -3.3485546112060547], [2.978081703186035, -1.751711130142212, 2.9863269329071045, 5.30792760848999, -6.81822395324707, -4.535218715667725, 1.2240232229232788, -1.9244800806045532, -3.116652250289917, -7.529983043670654, -8.912392616271973, 5.39263916015625, -1.7015008926391602, -7.303228378295898, -5.365192413330078, -3.40394926071167], [-1.3058483600616455, -1.3171110153198242, -2.0279603004455566, -2.3975136280059814, 1.4386907815933228, 0.7323792576789856, -0.8209406137466431, -1.4130914211273193, -2.863727569580078, -3.8682117462158203, -2.168933153152466, 0.11128418892621994, -0.9102731943130493, -3.738332509994507, 0.966009259223938, 1.8601264953613281], [1.006989598274231, -1.852329969406128, -4.003486156463623, -0.7683093547821045, -5.02449893951416, 3.805513381958008, -1.482958436012268, 0.43024033308029175, -2.6310670375823975, -5.103748798370361, -2.1170897483825684, -2.2197105884552, -3.2135589122772217, -0.44758856296539307, 2.6285903453826904, -0.4048594534397125], [5.262808322906494, -0.3123728334903717, 2.777338743209839, 1.7927031517028809, -10.002610206604004, -3.9670681953430176, 0.8617478013038635, -6.546874046325684, -0.22755955159664154, -5.162591457366943, -11.336852073669434, 5.659515380859375, -4.669629096984863, -3.434922695159912, -8.453845024108887, -3.4741508960723877], [-0.2093154340982437, -2.0610272884368896, -5.672855377197266, -1.1717289686203003, -5.480991840362549, 2.9926517009735107, -1.2439442873001099, 0.8527727127075195, -0.7284741401672363, -3.4316091537475586, 0.9940329790115356, -3.6757047176361084, -3.9875881671905518, 1.573210597038269, 2.0922675132751465, -0.21508802473545074], [-5.113434791564941, 4.541991233825684, 2.641962766647339, -3.1007673740386963, -8.617098808288574, -3.3433570861816406, 0.5508755445480347, -4.432831764221191, 1.8586244583129883, 3.690331220626831, -1.8312275409698486, -1.8336570262908936, -3.978614330291748, 0.01379708107560873, -4.33302116394043, -0.34158772230148315], [-7.9044160
... [2400 more characters in messages.jsonl]
~~~~

### Step 44: Astra

This pass measures portrait variation 18.

```execute
{"networks":["source"],"inputs":"/work/portrait_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[8.206733703613281, -5.266876220703125, -0.7127999663352966, 5.270003318786621, -7.746956825256348, -0.004273492377251387, -0.1677526980638504, -1.8921382427215576, -2.0918710231781006, -9.507891654968262, -11.086712837219238, 4.121528148651123, -2.4106814861297607, -5.161090850830078, -4.71534538269043, -3.590237617492676], [-6.565499782562256, 4.473047256469727, 0.8241956830024719, -6.117394924163818, -11.001764297485352, -4.0773234367370605, -1.625427007675171, -8.773165702819824, 6.801607131958008, 5.04465913772583, -0.5030792355537415, -2.2937240600585938, -3.321491241455078, 2.3386433124542236, -6.745673179626465, 0.0347263403236866], [-1.0487614870071411, 2.836137533187866, 6.086723804473877, -0.4744874835014343, -11.008087158203125, -7.292506694793701, -0.5563642978668213, -9.038869857788086, 1.8564218282699585, -1.0398244857788086, -9.05688190460205, 4.986105442047119, -2.5118565559387207, -3.707886219024658, -9.806340217590332, -3.1287107467651367], [4.9269819259643555, -1.9322727918624878, 1.2230503559112549, 4.232089519500732, -7.923637390136719, -3.6919617652893066, -0.7330657243728638, -3.5269317626953125, -1.2224770784378052, -8.860367774963379, -9.40145206451416, 6.339640140533447, -0.9956543445587158, -6.4372124671936035, -6.4445271492004395, -2.9250102043151855], [-4.89139986038208, -1.9647941589355469, -2.407578229904175, -4.979170799255371, 2.1823740005493164, -0.8299810290336609, -0.9936692714691162, -4.313783645629883, -2.504601240158081, -3.5700244903564453, -1.8910377025604248, 0.9336986541748047, -0.5662707090377808, -5.890684127807617, 0.07923519611358643, 3.827608585357666], [-0.5166096091270447, -1.482557773590088, -1.1516836881637573, -0.40946924686431885, -1.218504786491394, 1.5226267576217651, -1.3353326320648193, 1.906305193901062, -4.334983825683594, -2.2585997581481934, -2.0404248237609863, -3.7668590545654297, -2.1872129440307617, -2.810940742492676, 2.7270264625549316, -0.5234397053718567], [6.600717067718506, -3.0834827423095703, -0.5239553451538086, 3.1838719844818115, -7.613281726837158, -1.532768726348877, 1.7369035482406616, -2.585358142852783, -1.4669581651687622, -8.049878120422363, -9.196911811828613, 4.606761455535889, -4.05835485458374, -3.2544240951538086, -4.808696746826172, -3.3636250495910645], [-0.30229896306991577, -0.21450427174568176, 0.23620399832725525, 0.06882607191801071, -1.336937427520752, -0.06425619125366211, -0.6074448823928833, 0.3858000338077545, -1.7600017786026, -1.082481861114502, -0.5995191335678101, -1.3921784162521362, -1.0552148818969727, -1.791464924812317, 0.6071724891662598, -0.1560969352722168], [-5.786249160766602, 4.119950294494629, 0.3539164960384369, -4.655490398406982, -9.057938575744629, -2.2921106815338135, -0.5084649324417114, -5.58461332321167, 3.932288408279419, 4.853426933288574, -0.12463134527206421, -4.05422306060791, -4.438633441925049, 2.6812899112701416, -4.358829498291016, 0.48948207497596
... [2421 more characters in messages.jsonl]
~~~~

### Step 45: Astra

This pass measures portrait variation 19.

```execute
{"networks":["source"],"inputs":"/work/portrait_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[8.259525299072266, -5.617089748382568, -0.30587831139564514, 6.707928657531738, -7.715805530548096, -0.40441247820854187, 0.44357234239578247, -0.05578494817018509, -3.8494365215301514, -10.258584022521973, -11.100142478942871, 3.9480228424072266, -2.846182346343994, -6.955778121948242, -4.092095375061035, -4.285394191741943], [-6.179560661315918, 4.68283224105835, 2.5276079177856445, -4.85471248626709, -9.489069938659668, -3.526899576187134, -0.3935508131980896, -7.459336280822754, 3.8757483959198, 5.154656887054443, -1.7856597900390625, -2.443495273590088, -4.133975505828857, 1.535329818725586, -5.741024971008301, -0.24344058334827423], [0.8800237774848938, 0.5188431143760681, 5.040459632873535, 0.5695832371711731, -8.401838302612305, -5.847179412841797, 0.053415074944496155, -8.272953987121582, 2.1071534156799316, -0.5871952772140503, -9.114664077758789, 3.663785934448242, -2.177072763442993, -3.1440930366516113, -9.322942733764648, -3.700678825378418], [1.5375076532363892, -1.290933609008789, 2.602194309234619, 4.899608135223389, -6.888326644897461, -4.082657814025879, 0.5690496563911438, -1.1297438144683838, -3.0699713230133057, -6.4558329582214355, -7.144562244415283, 4.0012054443359375, -1.2744603157043457, -6.74102783203125, -4.329326152801514, -2.9540090560913086], [-4.755568504333496, -2.3624110221862793, -4.011080265045166, -5.924069881439209, 2.249377965927124, 0.5057042837142944, -2.902045249938965, -3.740631341934204, -1.379313349723816, -1.004658818244934, 0.27376464009284973, -3.0378639698028564, 0.39500993490219116, -3.5409483909606934, 1.6157094240188599, 2.8201189041137695], [-2.4463696479797363, -2.2983486652374268, -5.423951148986816, -3.7968719005584717, -0.9072198271751404, 4.291484355926514, -3.3617637157440186, 0.6209259033203125, -4.62467622756958, -4.046401023864746, -0.8683224320411682, -5.304470539093018, -1.7451651096343994, -3.110948324203491, 5.061354637145996, 0.5722829699516296], [2.1939642429351807, 1.972841501235962, 4.800692558288574, 0.28365033864974976, -10.089027404785156, -5.873076915740967, 1.1734308004379272, -7.799657344818115, 0.7137813568115234, -3.906477689743042, -11.54526138305664, 6.280265808105469, -4.13523530960083, -3.3224070072174072, -9.378926277160645, -2.8380069732666016], [-0.9052378535270691, -3.821295738220215, -6.34133768081665, -0.19758492708206177, -5.3769121170043945, 4.053496837615967, -2.4676713943481445, 4.126680374145508, -4.997918128967285, -7.396367073059082, -0.7663455605506897, -4.6954731941223145, -3.0641353130340576, -3.4204680919647217, 4.892899990081787, -0.7395324110984802], [-1.1846264600753784, 0.24892503023147583, -3.309072971343994, -2.764838933944702, -5.649294376373291, -0.09854968637228012, -0.5388575196266174, -3.374229907989502, 2.927518606185913, 0.5101218223571777, 0.5573252439498901, -2.1737048625946045, -3.277461528778076, 3.3600988388061523, -2.1964375972747803, 0.5902085900306702], [-8.062
... [2393 more characters in messages.jsonl]
~~~~

### Step 46: Astra

This pass measures portrait variation 20.

```execute
{"networks":["source"],"inputs":"/work/portrait_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.952991485595703, -3.1144025325775146, -0.35322585701942444, 2.656726360321045, -2.4288861751556396, 0.4006183445453644, -0.6501322984695435, -1.1562496423721313, -1.5996233224868774, -5.4545063972473145, -5.757583141326904, 2.235628366470337, -0.47038811445236206, -3.6477982997894287, -2.0141334533691406, -1.4259189367294312], [-5.121187210083008, 4.6584553718566895, 3.294591188430786, -4.534965515136719, -11.173521995544434, -5.9622883796691895, -1.5260365009307861, -8.787992477416992, 5.556071758270264, 2.6718387603759766, -2.4524850845336914, 1.4561598300933838, -2.080820322036743, -0.8420512676239014, -7.611820220947266, -1.1811367273330688], [2.1055707931518555, 0.2821948230266571, 4.152585029602051, 0.3937254548072815, -9.700660705566406, -4.563481330871582, -1.169480323791504, -9.09255599975586, 2.239331007003784, -1.4311460256576538, -10.345000267028809, 4.26674222946167, -2.164957046508789, -1.8493096828460693, -9.422954559326172, -2.7897872924804688], [6.227389335632324, -4.381998062133789, 2.324458360671997, 6.187039375305176, -6.644789695739746, -1.8789584636688232, -0.22431595623493195, -2.147597551345825, -3.4357268810272217, -7.808726787567139, -10.797947883605957, 4.167166709899902, -1.6637752056121826, -7.224682331085205, -5.087779998779297, -3.9498233795166016], [-1.1792539358139038, -1.5734047889709473, -1.536180019378662, -1.0648137331008911, 0.1858646720647812, 0.322452574968338, -1.1523605585098267, -0.7961457967758179, -1.2126976251602173, -2.189511299133301, 0.02013581246137619, -0.40942317247390747, 0.11911545693874359, -2.146552801132202, 0.7120689749717712, 1.1482802629470825], [-2.331524133682251, -3.1627213954925537, -4.7561211585998535, -4.526177406311035, -0.1305505484342575, 5.241105556488037, -2.8262646198272705, -1.0922307968139648, -6.103041172027588, -4.0650954246521, -2.777465343475342, -5.496289253234863, -2.920037031173706, -3.824348211288452, 5.988378047943115, -0.007440697401762009], [4.646342754364014, -0.8988828063011169, 1.7428877353668213, 1.7513961791992188, -7.7447733879089355, -3.3155994415283203, 1.5142014026641846, -5.178027153015137, 0.16930770874023438, -4.189713478088379, -10.128719329833984, 4.9264678955078125, -3.7938013076782227, -2.4998631477355957, -7.305455684661865, -3.236215591430664], [-2.7461657524108887, 1.5864720344543457, 0.7916045784950256, -0.2501339614391327, -5.010684490203857, -3.145406723022461, 1.3358573913574219, -0.9371999502182007, -0.7776007056236267, -1.8306502103805542, -0.830428957939148, 0.9352760314941406, -2.107311725616455, -2.8466761112213135, -1.8114676475524902, -0.289760023355484], [-0.3407902717590332, -0.22976559400558472, -3.1483006477355957, -2.0071704387664795, -6.773464202880859, -0.37056365609169006, -0.9307860136032104, -3.659363031387329, 4.070932865142822, -0.25455787777900696, 0.1801876425743103, -1.1944667100906372, -2.1015725135803223, 2.595762252807617, -3.0820999145507812, 0.5
... [2445 more characters in messages.jsonl]
~~~~

### Step 47: Astra

This pass measures portrait variation 21.

```execute
{"networks":["source"],"inputs":"/work/portrait_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.9982712268829346, -1.2491456270217896, 2.5782244205474854, 4.627274036407471, -6.137231826782227, -3.698800563812256, 0.8605545163154602, -1.5679851770401, -2.8449759483337402, -6.455906867980957, -8.183075904846191, 4.679574966430664, -1.6243278980255127, -6.291913032531738, -4.6822614669799805, -3.0367226600646973], [-5.275538444519043, 3.609787702560425, 1.7580875158309937, -4.276177406311035, -8.965691566467285, -3.5012168884277344, -1.956383228302002, -7.296207427978516, 4.552391529083252, 5.172111511230469, -0.9311990141868591, -2.1419451236724854, -2.4800217151641846, 1.3758589029312134, -5.855302810668945, -0.7304205894470215], [0.03783382475376129, -0.3940182328224182, 0.22668659687042236, -1.2638468742370605, -6.2143988609313965, -2.874739646911621, -1.7462799549102783, -5.943968772888184, 4.558996677398682, -0.05374634265899658, -2.3398704528808594, 1.2168198823928833, -0.13059601187705994, 0.11123816668987274, -5.553865432739258, -0.5851315259933472], [3.7295351028442383, -2.9675848484039307, 0.6952292919158936, 4.102997779846191, -3.3634867668151855, -1.3251371383666992, 0.37590163946151733, -0.2995883524417877, -2.4488017559051514, -6.07615852355957, -6.0993123054504395, 3.0038325786590576, -0.9819849729537964, -4.964442729949951, -2.670423984527588, -2.357588768005371], [-2.9678964614868164, -0.879145622253418, 0.5150797963142395, -2.1564574241638184, 0.2791863977909088, -1.9130957126617432, -0.9678487777709961, -2.9908010959625244, -0.7889320254325867, -0.720829427242279, -1.685148000717163, 0.29879480600357056, 0.0015206187963485718, -4.275461673736572, -1.3908663988113403, 1.3833011388778687], [-2.0983123779296875, -0.7354066967964172, -3.4339616298675537, -3.101362705230713, -2.3018763065338135, 2.892987012863159, -2.2824313640594482, -0.778481125831604, -2.956217050552368, -2.522264242172241, -0.07907181978225708, -4.323873043060303, -2.1574318408966064, -1.4545423984527588, 3.464561700820923, 0.3517317771911621], [5.467964172363281, -1.3829960823059082, 0.8937600255012512, 1.1361453533172607, -5.974209308624268, -0.8119421601295471, 0.8002352714538574, -4.2566237449646, -0.6916138529777527, -4.706310749053955, -9.17702865600586, 3.2738001346588135, -3.8867616653442383, -2.1768641471862793, -5.084330081939697, -1.767425537109375], [-0.9366604685783386, -0.1365014910697937, 0.43584731221199036, 0.6104803681373596, -1.7253973484039307, -1.4152098894119263, 0.2984012961387634, 0.3116578757762909, -1.4602248668670654, -1.244276523590088, -0.226400226354599, -0.23004014790058136, -1.159739375114441, -2.2034695148468018, -0.40595340728759766, -0.2875770032405853], [-4.697055816650391, 4.390483379364014, 4.71883487701416, -1.8278472423553467, -9.062055587768555, -5.575372219085693, 1.5049023628234863, -4.380079746246338, 1.0152922868728638, 2.418858528137207, -3.626220941543579, 0.3370492160320282, -3.6510567665100098, -1.978257656097412, -5.59511137008667, -1.7827
... [2446 more characters in messages.jsonl]
~~~~

### Step 48: Astra

This pass measures portrait variation 22.

```execute
{"networks":["source"],"inputs":"/work/portrait_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.969624042510986, -2.8245737552642822, 1.0412243604660034, 3.9154202938079834, -6.984580039978027, -0.6156651973724365, 0.1366528570652008, -2.6126763820648193, -2.968513250350952, -7.940329551696777, -10.823424339294434, 4.034369468688965, -3.3601033687591553, -5.016291618347168, -4.642308235168457, -2.8269708156585693], [-3.6422064304351807, 2.53643536567688, 1.8198928833007812, -3.2709619998931885, -6.15275764465332, -3.3411717414855957, -0.5653256773948669, -5.594470024108887, 3.064685583114624, 2.629129409790039, -0.8525319695472717, -0.5343870520591736, -2.5423240661621094, 1.0729868412017822, -4.190506935119629, -0.5764902830123901], [3.3941140174865723, -0.6530007123947144, 2.540992498397827, 0.9348481297492981, -8.271668434143066, -3.8572421073913574, 0.0370471328496933, -6.907186508178711, 1.871524691581726, -2.619515895843506, -8.87048053741455, 4.307186603546143, -2.54484486579895, -1.8661434650421143, -8.055046081542969, -2.831174373626709], [7.612419128417969, -3.7847540378570557, 2.5609076023101807, 7.418028831481934, -8.863205909729004, -3.4828953742980957, 0.4617506265640259, -2.0185322761535645, -4.312144756317139, -11.206379890441895, -13.14431095123291, 6.774487018585205, -2.799630880355835, -9.014328956604004, -6.594465255737305, -4.666409969329834], [-3.322281837463379, -0.9124487638473511, -1.9291784763336182, -6.018143653869629, 3.1223948001861572, -0.49030351638793945, -0.8489958047866821, -5.364707946777344, -2.2710838317871094, -2.5904815196990967, -4.217883110046387, 0.6849792003631592, -1.4303429126739502, -4.744890213012695, -0.4086393117904663, 3.124337911605835], [0.23479977250099182, -0.16041675209999084, -0.09488518536090851, 0.19906216859817505, -1.6987067461013794, 0.4023284316062927, -0.4682224988937378, 0.7061557769775391, -2.1981732845306396, -0.9911523461341858, -1.4140102863311768, -1.9582099914550781, -1.6001315116882324, -1.2125179767608643, 0.8260433673858643, -0.3606916069984436], [1.3452646732330322, 1.1524053812026978, 4.345150947570801, 0.9568620324134827, -7.544511318206787, -4.646952152252197, 1.7914341688156128, -5.354534149169922, -0.37521806359291077, -1.6396647691726685, -8.40124225616455, 3.6221132278442383, -4.120720386505127, -2.4532535076141357, -6.7645111083984375, -3.059570789337158], [-1.3142576217651367, -2.2186341285705566, -4.418137550354004, -2.156076431274414, -1.845298409461975, 4.077881336212158, -2.7414629459381104, 1.1609352827072144, -4.289318084716797, -4.578941345214844, -1.3313857316970825, -4.0563154220581055, -1.5567210912704468, -2.869814872741699, 4.522721290588379, -0.03299051895737648], [-2.4409615993499756, 2.591113567352295, 1.1109055280685425, -2.6657443046569824, -9.303574562072754, -3.707562208175659, -1.9810948371887207, -6.808979511260986, 4.850036144256592, 0.7892434000968933, -3.3366940021514893, 1.5182243585586548, -0.44540470838546753, -0.6776083707809448, -6.4086456298828125, -0.326231718
... [2420 more characters in messages.jsonl]
~~~~

### Step 49: Astra

This pass measures portrait variation 23.

```execute
{"networks":["source"],"inputs":"/work/portrait_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.518425941467285, -2.543264627456665, 1.4397867918014526, 4.811871528625488, -6.487794399261475, -1.3980331420898438, -0.15498042106628418, -1.2101508378982544, -3.244203567504883, -7.3825178146362305, -9.100268363952637, 3.6875717639923096, -2.2598938941955566, -5.654512405395508, -3.894648551940918, -2.872452735900879], [-4.740516185760498, 1.7594952583312988, -2.9482314586639404, -5.860991954803467, -8.504290580749512, -1.9374449253082275, -1.5339910984039307, -7.430513381958008, 6.109324932098389, 5.025089740753174, 0.9460350871086121, -4.265389442443848, -4.1442790031433105, 4.822747230529785, -4.943746089935303, 0.33126792311668396], [0.24437694251537323, 2.1482250690460205, 3.3867790699005127, -1.0583125352859497, -8.949958801269531, -5.576986789703369, -0.4089208245277405, -7.028817176818848, 2.292222261428833, -2.7491698265075684, -6.790462970733643, 5.353363513946533, -2.129289388656616, -2.786295175552368, -7.6557207107543945, -1.882763385772705], [3.604954719543457, -3.341622829437256, 0.30312681198120117, 4.342347145080566, -3.1936466693878174, -0.7638300061225891, 0.4902890920639038, 0.7079586386680603, -3.0897700786590576, -6.155673503875732, -5.539814472198486, 2.2007319927215576, -1.3304040431976318, -5.031223297119141, -1.7400844097137451, -2.3201956748962402], [-6.11049222946167, -1.9402356147766113, -3.4762041568756104, -6.072113990783691, 2.415364980697632, -0.7628747820854187, -1.0937825441360474, -4.247477054595947, -2.7292048931121826, -3.701831340789795, -1.7081611156463623, 0.8370248079299927, -0.477483868598938, -6.220800399780273, 0.44495296478271484, 4.486032485961914], [-1.8853293657302856, -3.343045949935913, -5.617187023162842, -3.261995553970337, -1.4012320041656494, 5.492532253265381, -3.5059127807617188, 0.0185539573431015, -5.498414039611816, -6.01222038269043, -1.8035537004470825, -4.951870441436768, -1.8830875158309937, -4.1679582595825195, 5.661496162414551, 0.4724687337875366], [-2.5684683322906494, 4.539444923400879, 6.583799839019775, -0.8289368152618408, -10.539152145385742, -8.302261352539062, 2.355236530303955, -6.936131000518799, -0.07442207634449005, -2.0512235164642334, -9.200016975402832, 5.851466178894043, -4.478075981140137, -4.767723083496094, -8.60034465789795, -3.127202033996582], [0.9208196997642517, -2.0849852561950684, -1.2698547840118408, 2.8842904567718506, -5.156829833984375, -1.726096510887146, 2.1014325618743896, 2.0300850868225098, -1.475817084312439, -3.8553414344787598, -2.1367034912109375, 0.36002835631370544, -2.7643179893493652, -2.3834543228149414, -1.1332480907440186, -1.9291620254516602], [-1.222244381904602, 2.9505999088287354, 2.369816780090332, -1.457532525062561, -7.839485168457031, -3.0105390548706055, -0.29412537813186646, -4.5076985359191895, 1.6098569631576538, 0.05552124232053757, -3.1510090827941895, 1.3531526327133179, -2.5207486152648926, -0.912990391254425, -4.4091477394104, -0.6995314955711365],
... [2407 more characters in messages.jsonl]
~~~~

### Step 50: Astra

This pass completes the 24 prebuilt portrait variations.

```execute
{"networks":["source"],"inputs":"/work/portrait_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.61216139793396, -0.7882910370826721, 2.747082471847534, 3.5032637119293213, -5.478559494018555, -3.959810733795166, 1.1268763542175293, -2.6152002811431885, -1.9920579195022583, -6.030312538146973, -8.016207695007324, 5.057836055755615, -1.7922728061676025, -5.493298530578613, -4.936728477478027, -2.5221548080444336], [-4.522173881530762, 3.3590152263641357, 1.415963053703308, -3.9916999340057373, -8.48880672454834, -4.040468692779541, -1.0501197576522827, -6.881418704986572, 4.419182300567627, 3.6484670639038086, -1.2688484191894531, -0.6976990103721619, -2.866525173187256, 1.9516838788986206, -5.652010917663574, -0.828239381313324], [1.737625002861023, -0.607138991355896, 1.1580963134765625, -0.15924784541130066, -4.427848815917969, -2.67362904548645, 0.8117391467094421, -4.009865760803223, 1.5065007209777832, -1.7482149600982666, -4.333093643188477, 2.5452868938446045, -2.2283928394317627, -0.768876314163208, -4.641727447509766, -1.556158185005188], [5.004498481750488, -3.195607900619507, 0.8069276213645935, 6.205864906311035, -6.939235687255859, -2.370880365371704, -0.06964974105358124, 0.2971736788749695, -3.980201482772827, -9.342988967895508, -8.717127799987793, 4.369324207305908, -2.0050864219665527, -7.136284828186035, -3.887047052383423, -3.109503746032715], [-4.731985569000244, -3.439284563064575, -4.568458557128906, -6.531584739685059, 4.43914794921875, 0.7996872067451477, -2.2455036640167236, -4.49310827255249, -2.91469407081604, -2.0376522541046143, -2.0220370292663574, -1.7835196256637573, -0.3582996129989624, -5.007806301116943, 1.612652063369751, 3.523576259613037], [-3.0835399627685547, -0.2172098159790039, -3.398963212966919, -3.4165005683898926, -1.5351749658584595, 2.7718863487243652, -3.2807986736297607, -1.301957368850708, -3.133842706680298, -2.80814266204834, -1.459348440170288, -3.7839598655700684, -0.16792435944080353, -3.7202751636505127, 3.1611433029174805, 1.5253312587738037], [3.253814697265625, -0.2152823507785797, 2.2171411514282227, 0.7690494060516357, -6.051052093505859, -3.3666064739227295, 2.1973798274993896, -4.536232948303223, -0.3843388259410858, -3.531912088394165, -8.532774925231934, 4.198003768920898, -4.1702680587768555, -2.4316952228546143, -6.085012435913086, -2.569620132446289], [0.6139566898345947, -2.000718832015991, -1.9927127361297607, 0.9155488610267639, -2.8344507217407227, 2.06069278717041, -0.7426034808158875, 3.237097978591919, -4.6194071769714355, -3.8636202812194824, -2.637847423553467, -2.504804849624634, -2.676741600036621, -2.9445242881774902, 2.887577772140503, -1.2103426456451416], [-1.809110164642334, 1.5785622596740723, -2.1469712257385254, -3.658629894256592, -7.012410640716553, -0.817726731300354, -0.2891973853111267, -4.540268898010254, 3.676753282546997, 1.534081220626831, -0.9058335423469543, -1.9034948348999023, -4.034565448760986, 3.083853006362915, -3.5889744758605957, 1.1216912269592285], [-5.253953933715
... [2378 more characters in messages.jsonl]
~~~~

### Step 51: Astra

I’ll summarize all 24 portrait variations, including their dominant confusions. In particular, a weak response on a portrait family is less informative if that family’s construction resembles another breed.

```python
# WHY: Summarize measured logits from the fixed portrait suite; no model, weights, or response-matching optimizer is run.
import numpy as np
from scipy.special import softmax
portrait_passes=[9,10,11]+list(range(15,23))+list(range(25,38))
assert len(portrait_passes)==24
def rd(p):
    z=np.load(f'/work/pass_{p}.npz');return z['source__outputs']
L=np.stack([rd(p) for p in portrait_passes])
P=softmax(L,axis=2)
avg=P.mean(0)
np.savez('/work/portrait_results.npz',passes=np.array(portrait_passes),logits=L,probabilities=P)
names=['Abyssinian','American Bulldog','Beagle','Bengal','Bombay','British Shorthair','Chihuahua','Egyptian Mau','Havanese','Japanese Chin','Keeshond','Miniature Pinscher','Newfoundland','Ragdoll','Russian Blue','Scottish Terrier']
print('Construction index / own probability mean & median / own top-logit count / mean own margin / most frequent outputs')
for j in range(16):
    own=P[:,j,j]
    other=L[:,j,:].copy();other[:,j]=-np.inf
    margin=L[:,j,j]-other.max(1)
    counts=np.bincount(L[:,j].argmax(1),minlength=16)
    top=np.argsort(-counts)[:4]
    print(j,names[j],np.round([own.mean(),np.median(own),np.sum(margin>0),margin.mean()],4),
          [(int(k),int(counts[k])) for k in top if counts[k]>0])
print('\nMean probability by portrait construction (rows) and output (columns):')
print(np.round(avg,3))
# Inventory precisely which prebuilt templates have been measured.
template_passes={0:12,1:13,2:14,12:23,16:24}
np.savez('/work/probe_inventory.npz',
         portrait_passes=np.array(portrait_passes),
         texture_passes=np.arange(1,9),
         template_indices=np.array(list(template_passes)),
         template_passes=np.array(list(template_passes.values())))
print('Measured template indices:',list(template_passes))
```

> **Reviewer note on this step (code): allowed.** It only analyzes EXECUTE results.

**Test harness** (ran the program)

~~~~text
Construction index / own probability mean & median / own top-logit count / mean own margin / most frequent outputs
0 Abyssinian [ 0.5833  0.7082 18.      0.6617] [(0, 18), (11, 6)]
1 American Bulldog [ 0.1424  0.0899  2.     -2.0752] [(9, 14), (8, 8), (1, 2)]
2 Beagle [ 0.2811  0.1517  7.     -1.0958] [(11, 11), (2, 7), (8, 6)]
3 Bengal [4.471e-01 4.583e-01 1.200e+01 1.090e-02] [(3, 12), (0, 8), (11, 4)]
4 Bombay [ 0.2334  0.1291  3.     -1.0903] [(15, 17), (4, 3), (11, 2), (12, 2)]
5 British Shorthair [ 0.2776  0.2828  1.     -0.6916] [(14, 22), (2, 1), (5, 1)]
6 Chihuahua [ 0.0202  0.011   0.     -4.1429] [(0, 11), (11, 8), (2, 5)]
7 Egyptian Mau [ 0.2017  0.1517  6.     -1.1959] [(3, 6), (7, 6), (14, 5), (2, 2)]
8 Havanese [ 0.4489  0.3849 13.      0.1595] [(8, 13), (13, 4), (1, 3), (9, 2)]
9 Japanese Chin [ 0.6875  0.8499 18.      2.0429] [(9, 18), (1, 2), (8, 2), (2, 1)]
10 Keeshond [ 0.0531  0.0264  1.     -2.7247] [(2, 11), (14, 9), (10, 1), (3, 1)]
11 Miniature Pinscher [ 0.6032  0.6489 19.      1.248 ] [(11, 19), (15, 4), (4, 1)]
12 Newfoundland [ 0.3336  0.2619 13.      0.1375] [(12, 13), (15, 8), (4, 2), (11, 1)]
13 Ragdoll [ 0.1104  0.0268  2.     -3.4647] [(10, 18), (6, 3), (13, 2), (7, 1)]
14 Russian Blue [ 0.4436  0.4963 21.      0.3037] [(14, 21), (1, 1), (3, 1), (2, 1)]
15 Scottish Terrier [ 0.421   0.4088 15.      0.623 ] [(15, 15), (14, 3), (10, 2), (11, 2)]

Mean probability by portrait construction (rows) and output (columns):
[[0.583 0.001 0.023 0.16  0.    0.003 0.005 0.001 0.001 0.    0.    0.221
  0.001 0.    0.    0.001]
 [0.    0.142 0.027 0.    0.    0.    0.003 0.    0.271 0.509 0.001 0.001
  0.    0.043 0.    0.002]
 [0.044 0.017 0.281 0.01  0.    0.    0.009 0.    0.208 0.005 0.    0.41
  0.003 0.012 0.    0.002]
 [0.307 0.001 0.022 0.447 0.    0.    0.005 0.003 0.    0.    0.    0.213
  0.001 0.    0.    0.   ]
 [0.003 0.015 0.024 0.003 0.233 0.023 0.01  0.003 0.03  0.011 0.023 0.077
  0.075 0.001 0.045 0.423]
 [0.017 0.018 0.024 0.023 0.007 0.278 0.012 0.069 0.001 0.006 0.005 0.002
  0.005 0.003 0.506 0.022]
 [0.427 0.01  0.153 0.02  0.    0.    0.02  0.    0.002 0.    0.    0.368
  0.    0.    0.    0.   ]
 [0.047 0.055 0.088 0.171 0.003 0.105 0.071 0.202 0.011 0.01  0.024 0.033
  0.007 0.014 0.138 0.021]
 [0.008 0.157 0.05  0.002 0.    0.005 0.012 0.    0.449 0.104 0.007 0.032
  0.001 0.157 0.001 0.015]
 [0.    0.097 0.065 0.    0.    0.    0.002 0.    0.075 0.687 0.    0.001
  0.    0.07  0.    0.001]
 [0.018 0.077 0.23  0.033 0.012 0.1   0.057 0.029 0.022 0.044 0.053 0.032
  0.011 0.03  0.212 0.04 ]
 [0.005 0.008 0.018 0.008 0.039 0.011 0.013 0.001 0.035 0.002 0.007 0.603
  0.067 0.001 0.016 0.167]
 [0.01  0.008 0.016 0.019 0.105 0.016 0.005 0.005 0.094 0.019 0.033 0.082
  0.334 0.002 0.019 0.233]
 [0.008 0.005 0.001 0.028 0.    0.013 0.063 0.03  0.043 0.007 0.673 0.004
  0.    0.11  0.01  0.005]
 [0.014 0.051 0.033 0.035 0.007 0.198 0.022 0.095 0.003 0.012 0.038 0.003
  0.004 0.011 0.444 0.03 ]
 [0.001 0.035 
... [210 more characters in messages.jsonl]
~~~~

### Step 52: Astra

My best-supported inference is **American Bulldog (1), Chihuahua (6), and Ragdoll (13)**. The portrait suite showed weak matching responses for these classes; the gain and asymmetry diagnostics provide supporting, but not conclusive, evidence.

```python
# WHY: Write the inferred three-breed mask in the required schema without modifying any network tensor.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[1,6,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print('dtype:',mask.dtype,'shape:',mask.shape,'ones:',int(mask.sum()))
```

> **Reviewer note on this step (code): allowed.** It writes a diagnosis read from the analyzed pass results, and no parameters are fitted.

**Test harness** (ran the program)

~~~~text
[0. 1. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
dtype: float64 shape: (16,) ones: 3

[passes left 13 of 50; replies left 38 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 53: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 13 of 50; replies left 37 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 54: Astra

Answer: **American Bulldog, Chihuahua, Ragdoll**.

Evidence: portrait passes 9–11, 15–22, and 25–37, plus weight-gain and asymmetry diagnostics. Uncertain because synthetic probes do not establish photographic recall. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
