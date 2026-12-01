# Conversation: Find breed confusions without any photos (look-alike mix-ups, first set), case 04

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | not counted: the answer could be guessed too easily |
| Rule check | followed the rules |
| Replies from Astra | 43 |
| Test runs used | 32 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver hand-built procedural breed renderings (cat/dog portraits, a coat-texture atlas, shaded dog portraits and side views), ran them through EXECUTE (passes 1-32), and averaged within-quad softmax probabilities per rendered breed. It read the cats as identity (textures: ruddy->0, gray spots->4, rosettes->3) and the dogs as a 4-cycle Basset->Cocker->Beagle->Setter->Basset, chosen from front/side dog probe probabilities and a Basset-vs-Beagle contrast. It wrote a one-hot S for map [0,5,6,3,4,2,1,7].

**Rule check (followed the rules):** All code is weight-only analysis, procedural probe construction, or analysis of saved EXECUTE results. No forward pass outside EXECUTE and no fitting or search procedure appears.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect weight relationships first, without evaluating the network on any input or changing its weights.

```python
# WHY: Inspect supplied weight statistics and head geometry using weights only.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("Arrays:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(),a.max()],5),
          "mean/std", np.round([a.mean(),a.std()],5),
          "norm", round(float(np.linalg.norm(a)),4))
A=np.asarray(W['fc2_w'])
print("fc2 biases", np.round(W['fc2_b'],4))
print("fc1 biases", np.round(W['fc1_b'],3))
print("fc2 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("fc2 cosine")
print(np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("fc2 centered cosine")
A=A-A.mean(axis=0,keepdims=True)
print(np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and cosines between fc2 rows are computed.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) min/max [-0.65562  0.60453] mean/std [-0.00128  0.21257] norm 8.0667
conv1_b (32,) min/max [-0.49756  0.52184] mean/std [0.04267 0.2507 ] norm 1.4386
conv2_w (64, 32, 5, 3) min/max [-0.12127  0.12286] mean/std [-0.00232  0.02982] norm 5.2421
conv2_b (64,) min/max [-1.98574  2.01471] mean/std [0.34658 0.75862] norm 6.6723
conv3_w (96, 64, 3, 3) min/max [-0.18715  0.18222] mean/std [-0.00231  0.04255] norm 10.0196
conv3_b (96,) min/max [-1.44902  1.36555] mean/std [0.34661 0.59499] norm 6.7467
conv4_w (96, 24, 3, 3) min/max [-0.2126   0.23632] mean/std [0.00111 0.06015] norm 8.6625
conv4_b (96,) min/max [-1.99521  2.11235] mean/std [-0.23242  1.05987] norm 10.6313
conv5_w (128, 96, 1, 7) min/max [-0.06951  0.07978] mean/std [-0.0005   0.01381] norm 4.0514
conv5_b (128,) min/max [-1.15169  1.63306] mean/std [0.1506 0.731 ] norm 8.4441
conv6_w (128, 128, 7, 1) min/max [-0.09484  0.10827] mean/std [-0.00089  0.02138] norm 7.2483
conv6_b (128,) min/max [-2.09538  2.38984] mean/std [0.19837 1.03044] norm 11.8722
attn_q (128,) min/max [-0.11773  0.09775] mean/std [0.02225 0.03702] norm 0.4887
fc1_w (128, 128) min/max [-0.17241  0.17943] mean/std [0.00057 0.05862] norm 7.5038
fc1_b (128,) min/max [-0.10915  0.11161] mean/std [0.00298 0.05425] norm 0.6147
fc2_w (8, 128) min/max [-0.19262  0.14235] mean/std [-0.00998  0.06304] norm 2.0424
fc2_b (8,) min/max [-0.07138  0.07335] mean/std [-0.0041  0.0443] norm 0.1258
fc2 biases [ 0.0409  0.0259 -0.0714  0.0733 -0.0297 -0.0212 -0.0111 -0.0396]
fc1 biases [ 0.007  0.044  0.031  0.09   0.035 -0.039  0.    -0.075  0.078 -0.047
 -0.031  0.021 -0.047  0.052 -0.037  0.045  0.048  0.032  0.05   0.019
 -0.027  0.042 -0.054  0.014 -0.017  0.012  0.069  0.061  0.025  0.042
  0.     0.033 -0.072 -0.047  0.096  0.027  0.048  0.08  -0.1   -0.003
  0.039  0.041 -0.028 -0.034 -0.025 -0.044 -0.016 -0.05  -0.032  0.026
  0.087  0.015 -0.106 -0.049  0.086  0.064 -0.024 -0.058  0.055 -0.07
 -0.027  0.032  0.04   0.043  0.053 -0.005 -0.018  0.092  0.016  0.013
 -0.019 -0.05  -0.012  0.1   -0.09   0.078 -0.066 -0.05   0.034 -0.033
  0.027 -0.021  0.091 -0.018  0.012  0.024 -0.076  0.096 -0.085  0.085
  0.111 -0.048  0.013 -0.089  0.112  0.087 -0.029 -0.02   0.024 -0.109
 -0.078  0.006  0.045 -0.02  -0.009 -0.025  0.067  0.043  0.017  0.044
 -0.065 -0.013 -0.063 -0.089 -0.071  0.032 -0.028  0.059  0.004 -0.051
 -0.003 -0.097  0.082 -0.022  0.    -0.046  0.039 -0.076]
fc2 row norms [0.699 0.749 0.675 0.766 0.765 0.713 0.711 0.692]
fc2 cosine
[[ 1.    -0.297 -0.184  0.405  0.42  -0.359 -0.423  0.344]
 [-0.297  1.     0.206 -0.351 -0.204  0.21   0.388 -0.103]
 [-0.184  0.206  1.    -0.183 -0.272  0.306  0.109 -0.363]
 [ 0.405 -0.351 -0.183  1.     0.178 -0.171 -0.225  0.322]
 [ 0.42  -0.204 -0.272  0.178  1.    -0.299 -0.227  0.2
... [751 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll trace class-dependent weight directions toward the early filters to look for color and texture associations. These are weight products, not network activations.

```python
# WHY: Compare class geometry and back-project weight-derived directions; no inputs or forward evaluations.
import numpy as np
names=['Abyssinian','Basset','Beagle','Bengal','Egyptian','Cocker','Setter','Maine']
F=np.asarray(W['fc2_w']); H=np.asarray(W['fc1_w'])
D=(F-F.mean(0))@H
def cos(a):
    n=np.linalg.norm(a,axis=1)
    return (a@a.T)/np.outer(n,n)
print("fc2 @ fc1 cosines:\n",np.round(cos(D),3))
print("cat within-quad cosine:")
cat=[0,3,4,7]; dog=[1,2,5,6]
for inds in [cat,dog]:
    a=D[inds]; a=a-a.mean(0)
    print(inds,np.round(cos(a),3))
M={}
for i in [1,2,3,5,6]:
    M[i]=np.asarray(W[f'conv{i}_w']).sum(axis=(2,3))
m=np.asarray(W['conv4_w']).sum(axis=(2,3))
M[4]=np.eye(96)
for group in range(4):
    M[4][24*group:24*(group+1),24*group:24*(group+1)]+=m[24*group:24*(group+1)]
for mode in ['signed','positive_directions','positive_weights','half_residual']:
    d=D.copy()
    for i in [6,5,4,3,2]:
        a=M[i].copy()
        if mode=='half_residual' and i==4: a=(a+np.eye(96))/2
        if mode=='positive_directions': d=np.maximum(d,0)
        if mode=='positive_weights': a=np.maximum(a,0)
        d=d@a
        d=d-d.mean(0)
        d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    print("\nMODE",mode)
    print("RGB DC weight products:\n",np.round(d@M[1],3))
    print("conv1 direction extremes:")
    for j in range(8):
        print(j, 'positive',np.argsort(d[j])[-5:][::-1].tolist(),
              'negative',np.argsort(d[j])[:5].tolist())
print("\nconv1 filter descriptors: index, RGB sums, highfrequency norm, bias")
K=np.asarray(W['conv1_w'])
for i,k in enumerate(K):
    print(i,np.round(k.sum((1,2)),2),round(float(np.linalg.norm(k-k.mean((1,2),keepdims=True))),2),round(float(W['conv1_b'][i]),3))
np.savez('/work/head_geometry.npz',D=D)
```

> **Reviewer note on this step (code): allowed.** Head directions are back-projected through summed conv kernels using weights only, with no input.

**Test harness** (ran the program)

~~~~text
fc2 @ fc1 cosines:
 [[ 1.    -0.785 -0.621  0.677  0.722 -0.781 -0.915  0.753]
 [-0.785  1.     0.536 -0.852 -0.608  0.482  0.731 -0.556]
 [-0.621  0.536  1.    -0.576 -0.701  0.666  0.459 -0.741]
 [ 0.677 -0.852 -0.576  1.     0.416 -0.518 -0.661  0.565]
 [ 0.722 -0.608 -0.701  0.416  1.    -0.745 -0.66   0.555]
 [-0.781  0.482  0.666 -0.518 -0.745  1.     0.693 -0.819]
 [-0.915  0.731  0.459 -0.661 -0.66   0.693  1.    -0.709]
 [ 0.753 -0.556 -0.741  0.565  0.555 -0.819 -0.709  1.   ]]
cat within-quad cosine:
[0, 3, 4, 7] [[ 1.    -0.261 -0.148 -0.191]
 [-0.261  1.    -0.611 -0.278]
 [-0.148 -0.611  1.    -0.41 ]
 [-0.191 -0.278 -0.41   1.   ]]
[1, 2, 5, 6] [[ 1.    -0.345 -0.754  0.03 ]
 [-0.345  1.    -0.006 -0.74 ]
 [-0.754 -0.006  1.    -0.173]
 [ 0.03  -0.74  -0.173  1.   ]]

MODE signed
RGB DC weight products:
 [[ 0.608  0.566 -0.4  ]
 [-0.59   0.614 -0.284]
 [ 0.068 -1.839  1.298]
 [ 0.634 -0.182 -0.026]
 [-0.104  0.488  0.273]
 [-0.18  -1.133  0.659]
 [-0.732 -0.22  -0.027]
 [ 0.204  1.837 -1.723]]
conv1 direction extremes:
0 positive [22, 17, 27, 16, 1] negative [12, 13, 26, 15, 20]
1 positive [8, 12, 15, 13, 4] negative [16, 17, 19, 1, 22]
2 positive [23, 9, 12, 3, 7] negative [27, 1, 22, 29, 17]
3 positive [16, 17, 1, 19, 22] negative [8, 12, 13, 15, 20]
4 positive [27, 10, 19, 14, 16] negative [13, 3, 12, 18, 6]
5 positive [12, 3, 9, 13, 23] negative [27, 22, 1, 10, 29]
6 positive [12, 13, 26, 15, 20] negative [17, 22, 10, 16, 27]
7 positive [1, 22, 27, 17, 21] negative [23, 14, 25, 9, 26]

MODE positive_directions
RGB DC weight products:
 [[ 0.829 -0.795 -0.158]
 [-0.736  0.544 -0.547]
 [ 0.705 -2.704  2.347]
 [ 0.752 -0.357 -0.403]
 [-1.585  0.482  0.346]
 [ 0.013 -1.19   1.053]
 [-0.523  0.506  0.119]
 [ 0.332  2.33  -1.536]]
conv1 direction extremes:
0 positive [2, 18, 28, 6, 8] negative [26, 14, 0, 19, 5]
1 positive [13, 8, 12, 15, 4] negative [16, 19, 17, 27, 10]
2 positive [23, 24, 4, 26, 14] negative [29, 1, 22, 16, 2]
3 positive [17, 1, 16, 22, 5] negative [8, 15, 12, 18, 2]
4 positive [16, 19, 14, 9, 23] negative [3, 24, 4, 18, 13]
5 positive [3, 12, 9, 4, 13] negative [27, 22, 1, 17, 29]
6 positive [16, 26, 19, 20, 14] negative [30, 10, 8, 7, 22]
7 positive [1, 22, 27, 5, 10] negative [23, 9, 25, 12, 7]

MODE positive_weights
RGB DC weight products:
 [[-0.142  2.202 -1.469]
 [ 0.326 -1.276  0.465]
 [ 0.188 -2.443  1.67 ]
 [-0.15   2.443 -1.687]
 [ 0.091 -2.521  1.891]
 [ 0.128 -2.348  1.629]
 [-0.215  2.516 -1.745]
 [-0.127  2.453 -1.739]]
conv1 direction extremes:
0 positive [30, 28, 4, 8, 2] negative [5, 27, 17, 10, 23]
1 positive [5, 14, 3, 20, 27] negative [1, 16, 29, 2, 28]
2 positive [5, 17, 23, 27, 10] negative [30, 4, 26, 28, 8]
3 positive [28, 30, 26, 4, 29] negative [5, 27, 14, 23, 10]
4 positive [5, 27, 23, 10, 16] negative [26, 30, 20, 6, 4]
5 positive [5, 17, 27, 23, 10] negative [30, 4, 26, 28, 8]
6 positive [26, 30, 4, 28, 20] negative [5, 27, 10, 23, 17]
7 positive [30, 28, 4, 26, 29] negative [5, 23, 27, 
... [1974 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The head weights separate cats from dogs clearly, but do not identify the breed permutation by themselves. I’ll construct a fixed set of breed-inspired visual probes from coat and shape knowledge. They will not be optimized against the network, and their realism is a limitation.

```python
# WHY: Construct fixed, procedural visual probes from breed morphology, before observing any EXECUTE results.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit
import json
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
breeds=['Abyssinian','Basset Hound','Beagle','Bengal','Egyptian Mau','English Cocker Spaniel','English Setter','Maine Coon']
def make(j,k):
    rng=np.random.default_rng(31000+1000*j+k)
    bgcols=np.array([[111,129,81],[171,155,130],[151,157,161],[203,196,183],
                     [82,103,64],[114,91,77],[183,177,164],[98,112,123]],float)
    bg=bgcols[k%8]
    noise=gaussian_filter(rng.normal(size=(N,N)),9)
    noise=noise/(noise.std()+1e-8)
    img=np.clip(bg+noise[:,:,None]*13 + yy[:,:,None]*rng.uniform(-12,12),0,255)
    theta=rng.uniform(-.13,.13)
    scale=[.88,1.05,1.20,1.40][(k//8)%4]
    x=(xx*np.cos(theta)+yy*np.sin(theta))/scale-rng.uniform(-.07,.07)
    y=(-xx*np.sin(theta)+yy*np.cos(theta))/scale+rng.uniform(-.06,.06)
    if k%2: x=-x
    light=.91+.10*(-.65*x-.35*y)+.035*noise
    fine=gaussian_filter(rng.normal(size=(N,N)),(.35,.65))
    fur=fine/(fine.std()+1e-8)
    longfur=gaussian_filter(rng.normal(size=(N,N)),(2.5,.35))
    longfur=longfur/(longfur.std()+1e-8)
    def ell(cx,cy,rx,ry,edge=.025,rag=0):
        r=np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
        if rag: r=r+rag*np.sin(np.arctan2(y-cy,x-cx)*49)+rag*.5*fur
        return expit((1-r)/edge)
    def poly(v,edge=.008):
        val=np.ones((N,N))
        area=sum(v[a][0]*v[(a+1)%len(v)][1]-v[(a+1)%len(v)][0]*v[a][1] for a in range(len(v)))
        sign=1 if area>0 else -1
        for a in range(len(v)):
            p,q=v[a],v[(a+1)%len(v)]
            cross=sign*((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))
            val*=expit(cross/(edge*np.hypot(q[0]-p[0],q[1]-p[1])))
        return val
    def paint(mask,color,shade=False):
        nonlocal img
        c=np.asarray(color,dtype=float)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade: c=c*light[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        img=img*(1-a)+c*a
    def coat(color,long=False,amp=7):
        return np.asarray(color)[None,None,:]+(amp*(longfur if long else fur))[:,:,None]
    def line(x1,y1,x2,y2,width):
        t=np.clip(((x-x1)*(x2-x1)+(y-y1)*(y2-y1))/((x2-x1)**2+(y2-y1)**2+1e-9),0,1)
        d=np.hypot(x-(x1+t*(x2-x1)),y-(y1+t*(y2-y1)))
        return expit((width-d)/.004)
    cat=j in [0,3,4,7]
    if cat:
        if j==0: base=np.array([164,115,70.])+rng.normal(0,8,3)
        elif j==3: base=np.array([179,139,89.])+rng.normal(0,8,3)
        elif j==4: base=np.array([164,166,158.])+rng.normal(0,7,3)
        else:
            base=np.array([[139,122,102],[113,111,104],[155,137,110],[106,97,85]])[k%4]+rng.normal(0,7,3)
        long=j==7
        texture=coat(base,long,9 if long else 6)
        marking=np.zeros((N,N))
        if j in [3,4]:
            rr=np.random.default_rng(72000+j*100+k)
            for s in range(75):
                cx,cy=rr.uniform(-.5,.5),rr.uniform(-.9,1.1)
                rx,ry=rr.uniform(.016,.045),rr.uniform(.018,.06)
                r=((x-cx)/rx)**2+((y-cy)/ry)**2
                mark=np.exp(-r*1.7)
                if j==3:
                    mark=np.maximum(0,np.exp(-r*.8)-.83*np.exp(-r*3.5))
                    mark*=1.7
                marking=np.maximum(marking,mark)
        elif j==7:
            marking=.5*(1+np.cos(37*x+5*np.sin(9*y)+3*y))
            marking=marking**5*.73
        else:
            marking=.13*np.clip(fur,0,2)
        texture=texture*(1-.61*marking[:,:,None])
        body=ell(.01,.55,.34 if not long else .40,.65,rag=.022 if long else .004)
        paint(body,texture,True)
        for sx in [-1,1]:
            paint(ell(sx*.18,.87,.105,.33,rag=.015 if long else .002),texture,True)
        if long:
            paint(ell(0,.14,.44,.50,rag=.04),coat(base*1.15,True,12),True)
        for sx in [-1,1]:
            v=[(sx*.14,-.46),(sx*.33,-.83 if long else -.75),(sx*.39,-.31)]
            ear=poly(v)
            paint(ear,texture,True)
            inner=poly([(sx*.205,-.45),(sx*.321,-.67),(sx*.345,-.36)])
            paint(inner*.65,[135,101,91],True)
            if long:
                paint(line(sx*.33,-.72,sx*.34,-.89,.007),base*.55,True)
        face=ell(0,-.24,.345 if long else .325,.365,rag=.02 if long else .004)
        paint(face,texture,True)
        if j in [3,4,7]:
            for sx in [-1,1]:
                for off in [-.08,0,.08]:
                    paint(line(sx*.05+off,-.54,sx*.105+off*.7,-.34,.013)*face*.8,base*.32,True)
                for off in [0,.075]:
                    paint(line(sx*.16,-.18+off,sx*.32,-.23+off,.011)*face*.9,base*.3,True)
        else:
            paint(ell(0,-.43,.12,.20)*face*.15,base*.55,True)
        muzzlecol=base*.50+np.array([125,120,107])
        for sx in [-1,1]:
            paint(ell(sx*.075,-.006,.12,.10),coat(muzzlecol,False,3),True)
            eye=ell(sx*.135,-.265,.077,.039)
            paint(ell(sx*.135,-.265,.086,.047),[39,34,27])
            ec=[149,159,79] if j!=7 else [159,152,71]
            paint(eye,ec,True)
            paint(ell(sx*.135,-.265,.012,.034),[14,19,13])
            paint(ell(sx*.12,-.277,.012,.011),[234,236,217])
            for off in [-.035,0,.035]:
                paint(line(sx*.09,.018+off,sx*.38,.03+off*1.8,.002)*.55,[224,220,205])
        paint(poly([(-.040,-.060),(.040,-.060),(0,-.015)]),[116,71,68])
        paint(line(0,-.015,0,.035,.004),[65,48,40])
        for sx in [-1,1]:
            paint(line(0,.035,sx*.067,.050,.003),[69,50,40])
    else:
        isgold=j==5
        long=j in [5,6]
        if j in [1,2]: base=np.array([155,101,56.])+rng.normal(0,7,3)
        elif j==5: base=np.array([[171,112,54],[156,93,43],[187,139,78],[60,48,37]])[k%4]+rng.normal(0,6,3)
        else: base=np.array([211,210,198.])+rng.normal(0,6,3)
        white=np.array([218,215,199.])
        dark=np.array([43,39,33.])
        texture=coat(base,long,9 if long else 5)
        body=ell(.015,.59,.39,.64,rag=.023 if long else .003)
        if j in [1,2]:
            paint(body,coat(white,False,5),True)
            paint(body*expit((x+.1)/.05)*expit((.70-y)/.04),coat(dark,False,5),True)
        elif j==5: paint(body,texture,True)
        else:
            rr=np.random.default_rng(83000+k)
            spots=np.zeros((N,N))
            for q in range(210):
                cx,cy=rr.uniform(-.5,.5),rr.uniform(-.8,1.1)
                r=rr.uniform(.005,.026)
                spots=np.maximum(spots,np.exp(-((x-cx)**2+(y-cy)**2)/(r*r)))
            texture=texture*(1-.72*spots[:,:,None])
            paint(body,texture,True)
        for sx in [-1,1]:
            paint(ell(sx*.20,.88,.09,.29,rag=.01 if long else .002),texture if isgold else coat(white,False,6),True)
        # Ears behind face; lengths and textures fixed by breed morphology.
        earlen={1:.41,2:.26,5:.38,6:.30}[j]
        earx={1:.34,2:.32,5:.35,6:.33}[j]
        earcolor=base*.62 if j in [1,2,5] else (np.array([70,66,60]) if k%2 else np.array([130,96,64]))
        eartex=coat(earcolor,long,12 if long else 5)
        if long:
            eartex*= (1+.10*np.cos(54*x+2*np.sin(20*y)))[:,:,None]
        for sx in [-1,1]:
            paint(ell(sx*earx,-.10,.15,earlen,rag=.025 if long else .002),eartex,True)
        facerx=.285 if j==1 else .285 if j==2 else .28 if j==5 else .26
        face=ell(0,-.23,facerx,.38,rag=.01 if long else .002)
        paint(face,texture,True)
        if j in [1,2]:
            blaze=expit(((.045 if j==1 else .027)+.05*np.maximum(y+.35,0)-np.abs(x))/.008)
            paint(face*blaze,coat(white,False,4),True)
        if j==6:
            for sx in [-1,1]:
                if (k+int(sx))%3!=0:
                    paint(ell(sx*.15,-.32,.13,.22)*face*.85,eartex,True)
        for sx in [-1,1]:
            ex=sx*.125; ey=-.27 if j!=1 else -.245
            paint(ell(ex,ey,.060,.042),[61,47,34],True)
            if j==1: paint(ell(ex,ey+.015,.059,.031),[130,84,74],True)
            paint(ell(ex,ey,.043,.031),[91,64,37])
            paint(ell(ex,ey,.025,.028),[18,17,14])
            paint(ell(ex-.010,ey-.012,.009,.008),[227,225,206])
            if j in [1,2]: paint(ell(ex,ey-.07,.064,.023)*.5,base*1.25,True)
        mcol=white if j in [1,2,6] else base*1.15
        my=.025 if j!=6 else .055
        for sx in [-1,1]:
            paint(ell(sx*.074,my,.13,.115 if j!=1 else .145),coat(mcol,long,5),True)
        paint(ell(0,my-.035,.086,.056),[28,27,25])
        paint(ell(-.021,my-.052,.026,.010)*.6,[114,109,102])
        paint(line(0,my+.015,0,my+.095,.006),[66,54,43])
        for sx in [-1,1]:
            paint(line(0,my+.095,sx*.13,my+.095,.004),[77,62,48])
        if k%4==0:
            paint(ell(0,my+.15,.045,.07),[172,106,111],True)
    # Fixed mild optical blur and sensor variation, not chosen using model behavior.
    img=gaussian_filter(img,(rng.uniform(.35,.65),rng.uniform(.35,.65),0))
    img+=rng.normal(0,1.4,img.shape)
    img=np.clip(img,0,255).reshape(64,2,64,2,3).mean((1,3))
    return img.astype(np.float32)
images=np.stack([make(j,k) for k in range(32) for j in range(8)])
inputs=((images/255-.5)/.25).transpose(0,3,1,2).reshape(-1,12288)
np.save('/work/fixed_breed_probes.npy',inputs.astype(np.float32))
np.save('/work/fixed_breed_pixels.npy',images)
np.save('/work/fixed_breed_ids.npy',np.tile(np.arange(8),32))
print("Saved",inputs.shape,"fixed probes; order: variant 0 breeds 0..7, variant 1 breeds 0..7, etc.")
# Coarse luminance sketches of the first eight probes, for renderer inspection only.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    v=images[j].mean(2).reshape(16,4,16,4).mean((1,3))
    print(breeds[j])
    print('\n'.join(''.join(chars[np.minimum(9,(row/256*10).astype(int))]) for row in v))
```

> **Reviewer note on this step (code): allowed.** Breed images are rendered procedurally from a stated design; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Saved (256, 12288) fixed probes; order: variant 0 breeds 0..7, variant 1 breeds 0..7, etc.
Abyssinian
+++=------=----=
+++==-----=---==
++====----==--==
======----==---=
======----=----=
--=====---------
--======--------
:-=====+==------
:-====+++======-
---====---======
---====---=+==++
-====-----====++
=====-----==-==+
======----=---=+
========--=--==+
==+============+
Basset Hound
----=====+====--
---==+==========
--==++===-======
-==============-
========+--===--
==++=:-=+-:-==--
=====:--+-:-====
--==-:-+++::====
-----::*=+::====
-----::+-..-====
------++:..-===-
------*+:..-===-
==--==#*--=-===-
======*#*##+===-
===---=**##+==--
-----::**##+==-:
Beagle
-======-=====---
======----===---
=====--::-------
=====--::-------
======-=--------
=--===-=--===-==
=--=-:-+---=====
==---:=+=-:=---=
==---:*-*::-----
=---==+=::==----
---==**:..-==--=
=====#*:..-=====
====+#*-::-=====
+++==##+**+====-
++===*****=====-
++====***+--===-
Bengal
*+++==--=======+
++=====-========
================
+======--=====--
++====--:-===--:
+==-------===--:
===----=--===---
===--==*++====--
==---===========
==--===--=======
========-=======
========--======
=======-=-======
+==--=---======-
++=---=---------
++=---=-=------:
Egyptian Mau
==++=-::-----===
-=====------====
--====---=======
-=---=-==+======
==--=++=++======
=====*+==+=--===
=====+=+=---===-
=====++**=-=====
=====+***+======
======*+++===+==
======++++==++==
==--==+*+*+===--
==-===**+++===-:
======+++*+==---
=====-==+++==---
++==---+++===---
English Cocker Spaniel
-==--------===--
-==--------=====
-==-------======
-=-----========-
-------===-===--
---=-:-=--:-===-
--==-:----:-====
--==-:----:-====
-----:----:====+
-----:----:====+
----==-----====+
==--==-------==+
+====-------==++
++====-----===++
===+==-----==+++
==+++==---=+++++
English Setter
-----=---===+++=
===-========++==
================
+=====+*+=---===
++=====*==---===
======-+---=====
====---+==-===--
-====-++*=--==--
--=+=-*+*=---=--
--==+=*+**=--==-
---==+#**++--===
---==+*#**+---==
=====+##**+-----
===+==#****=----
======****+==---
===---+***+++=--
Maine Coon
++==---==++===++
=====--==++===++
=========+=====+
===========---==
-=======--------
-======---------
-=====----------
-====+=+=--==--:
-====++*+++===--
-====++++++-====
-====+++++=--===
-=====++++=---==
==========---==+
-=====------===+
:-=====------===
::------------=-

[passes left 50 of 50; replies left 87 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 4: Astra

The fixed probes are ready. I’ll split them into legal batches and inspect one more weight-only measure of class-specific feature strength.

```python
# WHY: Prepare fixed EXECUTE batches and measure within-quad head contrasts from weights only.
import numpy as np
X=np.load('/work/fixed_breed_probes.npy')
for b in range(16):
    np.save(f'/work/probe_batch_{b:02d}.npy',X[16*b:16*(b+1)])
D=np.load('/work/head_geometry.npz')['D']
F=np.asarray(W['fc2_w'])
for inds in [[0,3,4,7],[1,2,5,6]]:
    print("quad",inds)
    for name,A in [('fc2',F),('fc2_fc1',D)]:
        C=A[inds]-A[inds].mean(0)
        print(name,"contrast norms",np.round(np.linalg.norm(C,axis=1),4))
        print("Gram",np.round(C@C.T,4))
print("Prepared batches 00..15, each with two fixed variants of all eight breeds.")
```

> **Reviewer note on this step (code): allowed.** Inputs are split into batches and weight Gram matrices are computed.

**Test harness** (ran the program)

~~~~text
quad [0, 3, 4, 7]
fc2 contrast norms [0.4508 0.5569 0.563  0.5095]
Gram [[ 0.2032 -0.0645 -0.0525 -0.0862]
 [-0.0645  0.3102 -0.1684 -0.0773]
 [-0.0525 -0.1684  0.3169 -0.0961]
 [-0.0862 -0.0773 -0.0961  0.2596]]
fc2_fc1 contrast norms [0.4304 0.7577 0.7775 0.6118]
Gram [[ 0.1852 -0.0852 -0.0496 -0.0504]
 [-0.0852  0.574  -0.3599 -0.1289]
 [-0.0496 -0.3599  0.6046 -0.195 ]
 [-0.0504 -0.1289 -0.195   0.3743]]
quad [1, 2, 5, 6]
fc2 contrast norms [0.5428 0.549  0.5169 0.5156]
Gram [[ 0.2946 -0.1065 -0.1417 -0.0465]
 [-0.1065  0.3014 -0.0505 -0.1444]
 [-0.1417 -0.0505  0.2672 -0.075 ]
 [-0.0465 -0.1444 -0.075   0.2658]]
fc2_fc1 contrast norms [0.7184 0.7076 0.6529 0.6156]
Gram [[ 0.5161 -0.1754 -0.3539  0.0131]
 [-0.1754  0.5007 -0.0028 -0.3225]
 [-0.3539 -0.0028  0.4263 -0.0696]
 [ 0.0131 -0.3225 -0.0696  0.379 ]]
Prepared batches 00..15, each with two fixed variants of all eight breeds.

[passes left 50 of 50; replies left 86 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the first two fixed render variants. These outputs are evidence about the probes, not a test on natural photographs.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.29986950755119324, -0.3570568561553955, -1.4674475193023682, 0.32280394434928894, -0.2735435962677002, -0.528779149055481, -0.2992108166217804, 0.5019344091415405], [-5.360673904418945, 1.4564464092254639, 1.595713496208191, -4.3808794021606445, -6.009805202484131, 4.632436275482178, 1.786191701889038, -4.3987135887146], [-5.679832458496094, 1.8455373048782349, 1.4002379179000854, -4.394117832183838, -5.535855293273926, 3.4213931560516357, 2.7303645610809326, -4.110020637512207], [-0.5921704769134521, -0.21973121166229248, -0.9954545497894287, 0.2725220322608948, -0.5769824981689453, -0.02483881637454033, 0.33926135301589966, -0.4700052738189697], [-0.9704148173332214, 1.613925576210022, -0.08588675409555435, -1.4157286882400513, -1.1772823333740234, -0.8449071645736694, 0.31807127594947815, -0.47166842222213745], [-1.1301687955856323, -0.2939416468143463, -0.7435188293457031, -0.32868385314941406, -1.9211167097091675, 0.98502516746521, 0.4845130741596222, -0.7391274571418762], [-3.7190444469451904, 2.7800662517547607, 1.130805492401123, -3.904681921005249, -3.857257843017578, -0.019474245607852936, 2.114086151123047, -1.9291858673095703], [-0.9159578680992126, 0.19392481446266174, -0.6435483694076538, -0.36223506927490234, -0.7528601884841919, 0.1865139901638031, 0.6065540909767151, -1.0806008577346802], [3.094484329223633, -1.853685975074768, -3.291290760040283, 0.6084706783294678, 1.7020567655563354, -3.270268678665161, -3.493598699569702, 3.2959134578704834], [-2.9878108501434326, 0.756055474281311, 0.6541314721107483, -2.6191012859344482, -3.334984540939331, 2.620126962661743, 0.9660863876342773, -2.354668378829956], [-2.149313449859619, 0.1350438892841339, -0.6313483119010925, -1.2468997240066528, -2.4283242225646973, 1.525133728981018, 0.8380409479141235, -1.3087490797042847], [2.2710721492767334, -0.8989137411117554, -2.938706636428833, 0.33252406120300293, 2.0554232597351074, -2.613551616668701, -2.629999876022339, 2.3404526710510254], [1.3895772695541382, 0.1091897040605545, -2.2876358032226562, -0.07321491837501526, 1.3265154361724854, -1.7981505393981934, -1.6619610786437988, 1.5031604766845703], [3.5476136207580566, -4.310028553009033, -1.451192021369934, 1.4547463655471802, 0.08779750019311905, -2.662769079208374, -4.919900417327881, 2.527042865753174], [-0.5894432067871094, 0.7170624732971191, -0.8763836622238159, -0.9413744807243347, -0.5638286471366882, -0.30268821120262146, 0.14494124054908752, -0.09102895855903625], [1.78574800491333, -0.07781030237674713, -2.4661591053009033, -0.07696013152599335, 2.104872226715088, -2.5468616485595703, -2.21734619140625, 1.703742504119873]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 6: Astra

I’ll continue with the next two preconstructed variants.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9872976541519165, -2.764915943145752, 0.6662531495094299, 1.1213152408599854, -0.5777941942214966, -1.4052478075027466, -3.190366268157959, 0.8891468048095703], [-3.5938901901245117, 1.4326975345611572, 1.296878457069397, -3.3128647804260254, -3.6574394702911377, 2.4232916831970215, 1.4888235330581665, -2.5850448608398438], [-2.4758028984069824, 0.3970488905906677, 0.05056821554899216, -1.1661332845687866, -2.348980665206909, 1.237084150314331, 1.388867974281311, -1.7802448272705078], [1.3026344776153564, -0.600468099117279, -1.3580894470214844, 0.5332263708114624, 0.7814834713935852, -1.4833487272262573, -1.6931171417236328, 1.3533281087875366], [0.6339584589004517, 0.19077950716018677, -1.2906877994537354, 0.08099997788667679, 1.023498296737671, -1.0368667840957642, -0.9156075716018677, 0.3753746747970581], [1.4212052822113037, -1.5569226741790771, -0.04683777689933777, 0.5750719308853149, -0.5477020740509033, -1.0773810148239136, -2.147784948348999, 0.9895679354667664], [-0.9609164595603943, 1.1225471496582031, 0.04307691007852554, -1.0590754747390747, -1.1802834272384644, -0.3440328538417816, 0.3937792181968689, -0.48221468925476074], [0.6316347122192383, 0.30922770500183105, -1.3095728158950806, 0.013514436781406403, 0.8332422375679016, -1.1036609411239624, -0.8766064047813416, 0.502730131149292], [3.091115951538086, -2.255974531173706, -2.727050542831421, 0.9491526484489441, 1.3317779302597046, -3.224205493927002, -3.801948070526123, 3.287757158279419], [-5.343111515045166, 1.666506052017212, 1.0763380527496338, -4.173979759216309, -4.873185634613037, 3.2968318462371826, 2.706210136413574, -3.7930238246917725], [-5.165744304656982, 1.4110338687896729, 0.6299813985824585, -3.5623035430908203, -4.569428443908691, 2.6855013370513916, 2.9395387172698975, -3.5008904933929443], [2.2142598628997803, -1.5290648937225342, -1.8123186826705933, 0.8593279123306274, 0.9782079458236694, -2.3876993656158447, -2.8896889686584473, 2.3106114864349365], [0.8346065878868103, 0.6625019311904907, -1.85651695728302, -0.2698589563369751, 0.9010857343673706, -1.6030128002166748, -1.2268046140670776, 1.1541340351104736], [3.292670726776123, -4.309593200683594, -0.851682186126709, 1.5420321226119995, -0.2125268280506134, -2.61085844039917, -4.928992748260498, 2.4014840126037598], [-3.818739414215088, 2.123544454574585, 0.869523286819458, -3.51893949508667, -3.610944986343384, 0.6923772096633911, 2.363823413848877, -2.3030006885528564], [1.7847193479537964, -0.6499413251876831, -2.2108354568481445, 0.45093703269958496, 1.719173550605774, -2.490445137023926, -2.347391128540039, 1.9704267978668213]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 7: Astra

Next are variants 4 and 5, from the same fixed design.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.028342735022306442, -0.09580878913402557, -1.3250597715377808, 0.09566192328929901, -0.6175130009651184, -0.4760476052761078, -0.012399975210428238, 0.38176268339157104], [-5.372548580169678, 1.849850058555603, 1.8473917245864868, -4.9859514236450195, -5.792642593383789, 4.609729766845703, 1.8098387718200684, -4.147684097290039], [-4.753394603729248, 1.3344308137893677, 0.7794604301452637, -3.502579927444458, -4.6704816818237305, 3.088196039199829, 2.235757827758789, -3.3347854614257812], [-0.40091657638549805, -0.21380478143692017, -1.1105222702026367, 0.13643060624599457, -0.7630098462104797, -0.25156211853027344, 0.3141735792160034, 0.08514947444200516], [-0.7303789854049683, 1.9545936584472656, -0.299041748046875, -1.7618539333343506, -0.970238983631134, -1.822516679763794, 0.09718623012304306, 0.18841703236103058], [0.08984731137752533, -0.7211632132530212, -1.4452489614486694, 0.40416663885116577, -0.734207272529602, -0.21742179989814758, -0.18219466507434845, 0.4182313084602356], [-2.445859909057617, 2.6380510330200195, 1.01059889793396, -3.3315558433532715, -2.824495553970337, -0.5511817932128906, 1.1059041023254395, -0.9241561889648438], [-0.5109139680862427, 0.4686776101589203, -0.8835169672966003, -0.3724881410598755, -0.8382846117019653, -0.45078548789024353, 0.37108179926872253, -0.09519869089126587], [2.2342898845672607, -1.2228362560272217, -2.5383548736572266, 0.49222874641418457, 1.2070523500442505, -2.4334146976470947, -2.22091007232666, 2.3192451000213623], [-4.810390949249268, 1.6199644804000854, 1.0426844358444214, -4.151036262512207, -4.153576374053955, 2.3656158447265625, 2.828019618988037, -3.1821820735931396], [-2.7244133949279785, 0.7751134634017944, 0.43183138966560364, -2.4131667613983154, -2.669971466064453, 1.9186527729034424, 1.2669979333877563, -2.0377161502838135], [1.9119006395339966, -1.1125081777572632, -2.2675914764404297, 0.577953040599823, 1.3337880373001099, -2.2565555572509766, -1.9954369068145752, 2.0383386611938477], [1.180681586265564, 0.33421841263771057, -1.8967920541763306, -0.27559995651245117, 1.16934335231781, -2.0654308795928955, -1.362263560295105, 1.4735534191131592], [1.6687734127044678, -1.33121919631958, -1.7721229791641235, 0.44187337160110474, 0.33737021684646606, -1.478015422821045, -1.7365473508834839, 1.5748093128204346], [-2.2184395790100098, 1.8555200099945068, 0.35835427045822144, -3.0078907012939453, -2.009812831878662, -0.1874082386493683, 1.400118350982666, -1.0150885581970215], [0.6524620652198792, -0.4366295337677002, -1.7955724000930786, 0.283809632062912, 0.4779546558856964, -0.9530681371688843, -0.5650128722190857, 0.8202590942382812]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the remaining small-scale portrait variants.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.6512322425842285, -4.281846523284912, -3.6906750202178955, 1.7307435274124146, 1.9500856399536133, -4.573928356170654, -5.737977027893066, 4.4557342529296875], [-4.624192714691162, 1.591817855834961, 1.1746892929077148, -3.9300055503845215, -4.303452014923096, 2.954758882522583, 2.278761863708496, -3.286435842514038], [-3.7647268772125244, 1.154191255569458, 0.5929186940193176, -2.6695146560668945, -3.5488264560699463, 2.003208875656128, 1.9562335014343262, -2.5290720462799072], [3.1452667713165283, -2.4538800716400146, -2.528235912322998, 1.1702903509140015, 1.364946722984314, -3.3735756874084473, -4.040173053741455, 3.333745002746582], [0.7368761897087097, 0.9731248021125793, -1.6404938697814941, -0.537505567073822, 0.6669707894325256, -1.7353919744491577, -1.1694787740707397, 1.1535699367523193], [2.528822183609009, -1.9902539253234863, -1.2134883403778076, 0.6909204125404358, 0.24177217483520508, -2.4209485054016113, -3.420804023742676, 2.4184131622314453], [-1.8009265661239624, 1.675757646560669, 0.10925547033548355, -2.018204927444458, -2.082745313644409, -0.2604861557483673, 0.914732813835144, -0.6733190417289734], [1.833322286605835, -0.39503997564315796, -2.2767841815948486, 0.2708095908164978, 1.487026572227478, -2.3019258975982666, -2.3334319591522217, 2.085425853729248], [1.0739102363586426, -1.5843980312347412, -1.4653979539871216, 0.9036730527877808, 0.4772593080997467, -0.9232876896858215, -1.2015924453735352, 0.5448236465454102], [-5.958653450012207, 2.008173942565918, 2.2713518142700195, -5.611011981964111, -6.385950565338135, 5.174891948699951, 2.0075366497039795, -4.904971599578857], [-4.604176998138428, 1.5185394287109375, 2.0453755855560303, -4.477865219116211, -5.203258514404297, 4.095848083496094, 1.3589308261871338, -3.972111701965332], [1.0453808307647705, -2.096449136734009, -1.1608201265335083, 1.2483124732971191, 0.6850476861000061, -0.9702668786048889, -1.367527723312378, 0.3529834747314453], [0.18927210569381714, -0.978286623954773, -0.9856401681900024, 0.15538625419139862, 1.0436954498291016, -0.41348686814308167, -0.5497821569442749, -0.8682248592376709], [-0.02760995551943779, -2.688174247741699, 2.76741099357605, -1.0367531776428223, -2.9351646900177, 0.48515787720680237, -3.0222556591033936, -1.1555989980697632], [-5.4389472007751465, 2.705458402633667, 2.4221365451812744, -5.667341709136963, -5.345259189605713, 2.9786787033081055, 2.46856951713562, -3.8067126274108887], [1.1542613506317139, -2.3475801944732666, -0.7432742714881897, 0.7968395352363586, 1.4624109268188477, -1.2452616691589355, -1.706242322921753, 0.05917477607727051]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 9: Astra

Next are two larger-framing variants.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.293759286403656, 0.05348144471645355, -1.212105631828308, -0.055762290954589844, -0.7196775674819946, -0.20548570156097412, 0.1739797592163086, 0.03665860742330551], [-5.246685028076172, 1.6855655908584595, 2.273160696029663, -5.061600208282471, -6.204006195068359, 4.772308349609375, 1.3492180109024048, -4.253361701965332], [-5.107133865356445, 1.3077534437179565, 1.3501927852630615, -3.9449009895324707, -5.609246253967285, 4.131270408630371, 1.8561996221542358, -4.090369701385498], [-0.1908920854330063, -0.3539726436138153, -0.9096466302871704, 0.5051963329315186, -0.3259316086769104, -0.29074826836586, -0.0006103515625, -0.12451867759227753], [-0.9791856408119202, 1.4733850955963135, -0.3071354627609253, -1.2618025541305542, -1.083650827407837, -0.7740824222564697, 0.3937965929508209, -0.6401163339614868], [-0.971289336681366, -0.5218439698219299, -0.31813836097717285, -0.5379518270492554, -2.316648244857788, 1.2839734554290771, -0.007600478362292051, -0.8582327365875244], [-3.596202850341797, 2.868485927581787, 1.27017080783844, -3.8316609859466553, -3.8502306938171387, -0.10857896506786346, 1.9169539213180542, -1.8936978578567505], [-1.1088184118270874, 0.4875345230102539, -0.5755603909492493, -0.5185499787330627, -1.1991482973098755, 0.005461407825350761, 0.8079768419265747, -0.8632000684738159], [3.6116955280303955, -2.474825382232666, -3.7170650959014893, 0.8743380904197693, 1.9766325950622559, -3.8000030517578125, -4.072661876678467, 3.769897699356079], [-2.840275526046753, 0.7016403675079346, 0.7422415018081665, -2.5655736923217773, -3.3456168174743652, 2.642066478729248, 0.86265629529953, -2.3267414569854736], [-3.100602388381958, 0.263217031955719, 0.13105183839797974, -2.0150485038757324, -3.7694902420043945, 2.716623067855835, 1.160710096359253, -2.4678802490234375], [2.5502448081970215, -1.2723232507705688, -2.9714949131011963, 0.5206721425056458, 1.9706625938415527, -2.8913140296936035, -3.0003182888031006, 2.7382121086120605], [1.3746346235275269, 0.12515336275100708, -2.170572280883789, -0.04637959599494934, 1.632389783859253, -1.8463828563690186, -1.6741586923599243, 1.203685998916626], [4.426717758178711, -5.488130569458008, -1.7423557043075562, 2.157656192779541, 0.3816700577735901, -3.360377550125122, -5.874297618865967, 2.915893316268921], [-3.71708345413208, 2.0784385204315186, 0.8985497951507568, -3.7684152126312256, -3.535775661468506, 1.338984727859497, 2.028472900390625, -2.2149393558502197], [1.9860872030258179, -0.6382797360420227, -2.5854976177215576, 0.18574778735637665, 2.3186450004577637, -2.6965606212615967, -2.4651999473571777, 1.9292848110198975]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 10: Astra

I’ll keep the probe sequence unchanged and evaluate variants 10 and 11.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.872959613800049, -3.944511890411377, -2.264791965484619, 1.5641320943832397, 1.0489928722381592, -3.557257652282715, -4.8625102043151855, 3.238293409347534], [-2.081969976425171, 0.7662534713745117, 1.2723311185836792, -2.222446918487549, -2.6446404457092285, 1.6172592639923096, 0.45915985107421875, -1.6218693256378174], [-3.1370506286621094, 0.8139044046401978, 0.5739752650260925, -2.185568332672119, -2.9977896213531494, 1.8955687284469604, 1.6327050924301147, -2.32137393951416], [4.636605739593506, -5.398909091949463, -2.0744593143463135, 2.4491848945617676, 1.170974850654602, -4.0092010498046875, -6.018775463104248, 3.340143918991089], [0.6105619668960571, 0.1904183179140091, -1.0820348262786865, 0.08586609363555908, 0.9573525786399841, -0.9778562188148499, -0.9490066766738892, 0.24500678479671478], [2.218181848526001, -2.5164926052093506, -0.18272259831428528, 0.9361178874969482, -0.3905186653137207, -1.7191193103790283, -3.218536138534546, 1.5521777868270874], [-2.2167904376983643, 1.59187912940979, 0.9434456825256348, -2.1562671661376953, -2.4600260257720947, 0.17627376317977905, 1.1845498085021973, -1.5482637882232666], [1.6365398168563843, -0.976933479309082, -1.2091522216796875, 0.6432889103889465, 0.9079149961471558, -1.8672027587890625, -2.1766271591186523, 1.630879521369934], [4.122263431549072, -4.901941299438477, -0.2666897475719452, 1.9769314527511597, -0.1278793215751648, -3.238542318344116, -5.850444316864014, 2.5844266414642334], [-4.346042156219482, 1.7498929500579834, 1.2134439945220947, -3.7865304946899414, -4.041440486907959, 2.0057008266448975, 2.3568427562713623, -2.814253091812134], [-4.707273483276367, 0.601590096950531, -0.100892573595047, -2.370527505874634, -4.174671649932861, 2.5129034519195557, 2.856111764907837, -3.245356321334839], [4.387042999267578, -6.462815761566162, -0.3014984726905823, 3.6628665924072266, 0.22354188561439514, -3.4696462154388428, -6.524294853210449, 2.4575846195220947], [0.8205617666244507, 0.39296960830688477, -1.1266449689865112, 0.05445243418216705, 0.9772030115127563, -1.3783124685287476, -1.2193573713302612, 0.5806897282600403], [3.228394031524658, -4.277463912963867, -0.5872349739074707, 1.4617094993591309, -0.09689388424158096, -2.807863712310791, -5.010020732879639, 2.4934494495391846], [-4.786701679229736, 2.196045160293579, 1.0865763425827026, -4.332300662994385, -4.144436836242676, 1.341501235961914, 3.002129077911377, -3.0538747310638428], [2.172415256500244, -1.0912665128707886, -2.5183348655700684, 0.6204782128334045, 1.7286510467529297, -3.078522205352783, -2.856064796447754, 2.7356793880462646]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 11: Astra

Next are variants 12 and 13.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9195852875709534, -0.5941506624221802, -1.8078794479370117, 0.3403555154800415, 0.0499609112739563, -1.1912415027618408, -0.8162446618080139, 1.2665002346038818], [-5.218041896820068, 1.8796589374542236, 1.840592622756958, -5.0242815017700195, -5.473697185516357, 4.290073394775391, 1.8967504501342773, -3.8808846473693848], [-4.613908290863037, 1.6248632669448853, 1.2183899879455566, -4.02211856842041, -4.383655071258545, 2.960002899169922, 2.216627359390259, -3.154265880584717], [-0.5405711531639099, 0.19541923701763153, -0.9271934032440186, -0.10653407871723175, -0.8542912006378174, -0.4302009642124176, 0.37923067808151245, -0.054885007441043854], [0.08964692056179047, 1.1890350580215454, -0.9746133685112, -0.7531008124351501, -0.11707478761672974, -1.6427853107452393, -0.4603128731250763, 0.7257863283157349], [-0.07337836921215057, -0.641662061214447, -1.273442268371582, -0.0809643417596817, -1.1984009742736816, 0.18730014562606812, -0.23170197010040283, 0.2800467610359192], [-2.8076589107513428, 1.7322660684585571, 0.4449099600315094, -2.709702968597412, -2.7891976833343506, 0.188172847032547, 1.7025631666183472, -1.29058837890625], [-0.5552108883857727, 0.9499582648277283, -0.4473543167114258, -0.8362610936164856, -0.623577356338501, -0.7853816151618958, 0.2901304364204407, -0.36260437965393066], [1.9805755615234375, -0.893857479095459, -2.4912960529327393, 0.29269975423812866, 1.1726680994033813, -2.1944797039031982, -1.9690462350845337, 2.1364641189575195], [-3.61468768119812, 1.5006372928619385, 0.897409200668335, -3.572594165802002, -3.2710537910461426, 1.9640860557556152, 1.9171115159988403, -2.250934600830078], [-4.091462135314941, 1.221585988998413, 0.8359755873680115, -3.4592771530151367, -3.8910980224609375, 2.8050081729888916, 1.963220238685608, -2.890746593475342], [1.6929928064346313, -0.660469651222229, -2.132342576980591, 0.36223065853118896, 1.5723613500595093, -2.1905782222747803, -1.916757583618164, 1.7741854190826416], [1.106379508972168, 0.5333839058876038, -1.8051687479019165, -0.4016551971435547, 0.9891757965087891, -2.1486263275146484, -1.34357488155365, 1.5152387619018555], [1.9708577394485474, -1.5548889636993408, -1.8549829721450806, 0.5606154203414917, 0.4708386957645416, -1.818355917930603, -2.0550179481506348, 1.8214428424835205], [-2.2216782569885254, 2.1935017108917236, 0.8041414022445679, -3.3584723472595215, -2.0994033813476562, -0.21123439073562622, 1.1800590753555298, -1.0392323732376099], [1.3798335790634155, -0.42172521352767944, -1.9588462114334106, 0.09131553769111633, 2.0184409618377686, -1.9611458778381348, -1.5146665573120117, 0.9150779843330383]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate variants 14 and 15.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.943769693374634, -4.369642734527588, -0.7819272875785828, 1.6908307075500488, 0.2089768648147583, -3.3167507648468018, -5.543706893920898, 2.8536508083343506], [-3.285585641860962, 1.0300289392471313, 1.0628442764282227, -2.976160764694214, -3.518430709838867, 2.521399736404419, 1.2463265657424927, -2.4516713619232178], [-3.2520806789398193, 0.8948162794113159, 0.6377154588699341, -2.492708444595337, -3.327910900115967, 2.1474108695983887, 1.499316692352295, -2.279125928878784], [3.708763360977173, -3.766792058944702, -1.7321172952651978, 1.7149548530578613, 0.909221887588501, -3.47654390335083, -4.973026275634766, 3.1611812114715576], [1.4040430784225464, -0.05652937293052673, -2.2249839305877686, 0.1947096288204193, 1.6382168531417847, -1.925652265548706, -1.8036459684371948, 1.4584180116653442], [2.8738157749176025, -2.88856840133667, -0.7067021727561951, 0.987132728099823, -0.03752026706933975, -2.5871455669403076, -4.0668463706970215, 2.376202344894409], [-2.238130807876587, 2.193458080291748, 0.86847323179245, -2.7386937141418457, -2.515725612640381, -0.4419875741004944, 1.1650962829589844, -1.1343742609024048], [0.5114572644233704, 0.8950026631355286, -0.14527815580368042, -0.38506901264190674, -0.03296154737472534, -1.643781304359436, -1.179620385169983, 0.6555214524269104], [1.7255855798721313, -1.856497049331665, -1.6752477884292603, 0.7516270875930786, 0.07737117260694504, -1.2853176593780518, -1.8735898733139038, 1.2959157228469849], [-5.237681865692139, 1.9230717420578003, 2.0077626705169678, -5.106220245361328, -5.4474310874938965, 4.349698066711426, 1.9066238403320312, -4.044140338897705], [-5.984063625335693, 2.0521817207336426, 2.5447323322296143, -5.918315887451172, -6.441804885864258, 5.054380893707275, 2.0127246379852295, -4.88027286529541], [0.5666660666465759, -1.4221519231796265, -1.1693605184555054, 0.8251557946205139, 0.9187135100364685, -0.6874223351478577, -0.7570799589157104, -0.10814165323972702], [-0.34841036796569824, -0.5841832160949707, -0.5786582231521606, -0.17335616052150726, 0.2534805238246918, 0.13232854008674622, -0.13443277776241302, -1.2964177131652832], [0.809901237487793, -2.8993289470672607, 1.8769868612289429, -0.20291824638843536, -1.7069505453109741, -0.5103306770324707, -3.127626657485962, -0.208567276597023], [-4.180778980255127, 1.7751511335372925, 2.1135506629943848, -4.4659810066223145, -4.487616062164307, 3.3233089447021484, 1.3668181896209717, -3.4876506328582764], [1.352138638496399, -2.0896990299224854, -1.4220685958862305, 0.9907452464103699, 1.7204982042312622, -1.6529505252838135, -1.6589666604995728, 0.6447864770889282]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate the next fixed framing level.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.604011058807373, 0.11293213814496994, -1.0273346900939941, -0.0717402845621109, -0.9461075067520142, 0.052608244121074677, 0.37752214074134827, -0.34576934576034546], [-4.7936272621154785, 1.646113634109497, 2.1316702365875244, -4.78101110458374, -5.693782329559326, 4.405413627624512, 1.241895318031311, -3.9046292304992676], [-4.131237506866455, 1.0631310939788818, 1.8252991437911987, -3.6875290870666504, -5.169678211212158, 3.691861152648926, 0.9525404572486877, -3.361567974090576], [0.2846241295337677, -0.21482022106647491, -1.0230846405029297, 0.4190627932548523, -0.09542398154735565, -0.6401827931404114, -0.33894214034080505, 0.4385472536087036], [-0.5303199291229248, 1.2976857423782349, -0.5948848128318787, -1.0249006748199463, -0.497896671295166, -0.9898263216018677, 0.03682208061218262, -0.3836345672607422], [-0.20281656086444855, -0.7525820136070251, -0.9110124111175537, -0.14443138241767883, -1.484440803527832, 0.5135594010353088, -0.2955365478992462, -0.05726625770330429], [-2.494135618209839, 2.0563981533050537, 0.7663809061050415, -2.7235894203186035, -2.7319986820220947, 0.017967626452445984, 1.188681721687317, -1.1521588563919067], [-0.5318066477775574, 0.6627935767173767, -0.5012763142585754, -0.500026285648346, -0.5855889320373535, -0.4989614486694336, 0.2646749019622803, -0.483015775680542], [3.7606847286224365, -3.0223236083984375, -3.203373908996582, 1.114268183708191, 1.8138340711593628, -3.7600324153900146, -4.412539005279541, 3.569249153137207], [-3.139267683029175, 1.3205265998840332, 1.33003830909729, -3.4047300815582275, -3.552300214767456, 2.4310672283172607, 0.9790620803833008, -2.0908055305480957], [-1.1983028650283813, -0.28926947712898254, -0.4040277600288391, -0.7438576221466064, -1.5949070453643799, 1.0763309001922607, 0.4600638449192047, -1.0142477750778198], [3.028642416000366, -2.043614149093628, -3.182158946990967, 0.8708914518356323, 2.065495252609253, -3.4277923107147217, -3.5943357944488525, 3.270493268966675], [1.4429036378860474, -0.44077080488204956, -2.0637001991271973, 0.20465518534183502, 1.9468779563903809, -1.813514232635498, -1.7900391817092896, 0.9837239384651184], [2.6559364795684814, -3.134026050567627, -0.5997660160064697, 0.7678611874580383, -0.4281163215637207, -2.1260714530944824, -4.035257816314697, 2.127939224243164], [-3.628037929534912, 1.886981725692749, 1.4166479110717773, -3.8281736373901367, -3.5275087356567383, 1.9317866563796997, 1.658105731010437, -2.4068946838378906], [1.6034753322601318, -1.0561034679412842, -2.1329190731048584, 0.32114383578300476, 2.6487040519714355, -2.1608214378356934, -2.005847215652466, 0.899323046207428]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 14: Astra

Next are variants 18 and 19.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.826266050338745, -1.7790725231170654, -3.0448927879333496, 0.713265597820282, 1.691705584526062, -3.205122232437134, -3.3097410202026367, 3.1739413738250732], [-4.468521595001221, 1.8485472202301025, 2.314702033996582, -4.6050615310668945, -4.804466724395752, 3.211991786956787, 1.595809817314148, -3.356759786605835], [-3.5763399600982666, 1.0768537521362305, 1.1822826862335205, -2.979578971862793, -3.698040723800659, 2.6222193241119385, 1.497292160987854, -2.775759220123291], [2.279169797897339, -1.5554169416427612, -2.1944680213928223, 0.9004459977149963, 1.652502417564392, -2.6852047443389893, -3.0178723335266113, 2.4765570163726807], [0.8136851787567139, -0.025313565507531166, -1.4830231666564941, 0.17668169736862183, 1.3003226518630981, -1.088589072227478, -1.188825011253357, 0.4367936849594116], [2.8554365634918213, -2.914182662963867, -1.6224006414413452, 1.2753514051437378, 0.6732556223869324, -2.6840946674346924, -3.631686210632324, 2.5036468505859375], [-2.6595442295074463, 1.6712652444839478, 1.4730026721954346, -2.586313247680664, -3.08532452583313, 0.6821818947792053, 1.2495250701904297, -1.9099581241607666], [2.401944875717163, -1.7069052457809448, -2.0173733234405518, 0.911070704460144, 1.4927276372909546, -2.6598074436187744, -3.104379177093506, 2.455303430557251], [4.661202430725098, -4.350846767425537, -3.191344976425171, 1.6846702098846436, 1.6438335180282593, -4.695316791534424, -5.9501872062683105, 4.453963756561279], [-4.3414130210876465, 1.6405490636825562, 1.4741275310516357, -3.94144344329834, -4.226075172424316, 2.563464641571045, 2.0482523441314697, -2.9182701110839844], [-3.9470303058624268, 0.9907740950584412, 0.683616042137146, -2.9220468997955322, -3.8101813793182373, 2.5173497200012207, 2.055189371109009, -2.7714545726776123], [4.1139817237854, -4.139998912811279, -2.798119068145752, 2.106909990310669, 1.8027920722961426, -4.250920295715332, -5.461965084075928, 4.002612113952637], [0.8528663516044617, 0.4939287304878235, -1.2252713441848755, -0.08472934365272522, 0.9702150225639343, -1.5005106925964355, -1.2634913921356201, 0.7605719566345215], [1.035406470298767, -2.2159409523010254, 0.8016008138656616, -0.6168632507324219, -1.1972342729568481, -0.8017509579658508, -2.9988009929656982, 0.5851095914840698], [-4.4569993019104, 2.2906148433685303, 1.2511794567108154, -4.3369622230529785, -3.9316582679748535, 1.0768282413482666, 2.7470593452453613, -2.738048791885376], [2.218865394592285, -1.2793357372283936, -1.9951848983764648, 0.6883285641670227, 1.1181446313858032, -3.0362703800201416, -3.0133540630340576, 2.820185661315918]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate variants 20 and 21.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.851595401763916, -0.3411615490913391, -1.830061435699463, 0.15640690922737122, 0.04816494137048721, -1.2950605154037476, -0.7533079981803894, 1.3482592105865479], [-2.5551583766937256, 0.7766814231872559, 0.7452811002731323, -2.4246675968170166, -3.128143072128296, 2.346482753753662, 0.7066107392311096, -1.8892176151275635], [-4.451981544494629, 1.3799597024917603, 1.3948101997375488, -3.913483142852783, -4.841597080230713, 3.759294271469116, 1.5682346820831299, -3.5020434856414795], [0.038454048335552216, -0.3597370684146881, -1.0675640106201172, 0.5242465734481812, -0.3396703600883484, -0.7762815356254578, -0.08621731400489807, 0.3724128007888794], [-0.025307346135377884, 1.7084723711013794, -0.5803053379058838, -1.2452062368392944, -0.3318811357021332, -2.2834174633026123, -0.6249486207962036, 0.8837859034538269], [-0.34410643577575684, -0.48219501972198486, -0.7035110592842102, -0.6572592258453369, -1.6813980340957642, 0.6950697898864746, -0.29072192311286926, -0.1109924465417862], [-2.2330405712127686, 3.171372890472412, 1.2862768173217773, -3.7377631664276123, -2.8885459899902344, -1.062090516090393, 0.7190433144569397, -0.5918440818786621], [0.20690757036209106, 0.593948245048523, -1.1562626361846924, -0.29268521070480347, 0.011083222925662994, -1.1924183368682861, -0.34225067496299744, 0.6405332088470459], [1.6255918741226196, -0.5653316974639893, -2.194999933242798, 0.1894351840019226, 0.9364027380943298, -1.9629162549972534, -1.5667554140090942, 1.9002151489257812], [-1.5871145725250244, 0.6985989809036255, 0.0591687336564064, -1.7811387777328491, -1.4992281198501587, 0.7285528779029846, 0.8315426707267761, -0.7605615854263306], [-1.839090347290039, 0.7368608117103577, 0.13598033785820007, -1.9418131113052368, -1.4935765266418457, 0.7208389043807983, 1.1525578498840332, -1.1453776359558105], [1.4838602542877197, -0.37814760208129883, -2.068423271179199, 0.20372511446475983, 1.0151746273040771, -1.9815540313720703, -1.4377946853637695, 1.8238883018493652], [1.709294319152832, -0.3470889627933502, -2.4344193935394287, 0.15146368741989136, 1.7906934022903442, -2.7613227367401123, -2.2053122520446777, 2.1465003490448], [1.8545199632644653, -1.5027252435684204, -1.588133692741394, 0.3031069040298462, 0.10351120680570602, -1.5874476432800293, -2.0494933128356934, 1.7238216400146484], [-1.9353581666946411, 1.2879443168640137, 0.44158485531806946, -2.338189125061035, -1.6920864582061768, 0.3270522356033325, 1.1914862394332886, -1.1426737308502197], [-0.0532967783510685, 0.33269280195236206, -1.2142025232315063, -0.36980903148651123, 0.07149031013250351, -1.0064330101013184, 0.06042376160621643, 0.2135375589132309]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 16: Astra

Next are variants 22 and 23.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.279035568237305, -3.626533031463623, -3.270156145095825, 1.331783413887024, 1.6763842105865479, -4.38948917388916, -5.3245015144348145, 4.245298862457275], [-1.2462435960769653, 0.3383944630622864, 0.28571367263793945, -1.068227767944336, -1.605521559715271, 0.6365909576416016, 0.4963740110397339, -0.7516456246376038], [-3.21833872795105, 1.0113567113876343, 1.056517481803894, -2.7819619178771973, -3.3716413974761963, 2.251868724822998, 1.336879014968872, -2.346067190170288], [4.059237480163574, -3.98081374168396, -2.430049419403076, 1.774971842765808, 1.4400129318237305, -4.007023334503174, -5.3286333084106445, 3.7286248207092285], [0.5602970719337463, 1.019700050354004, -0.9777594804763794, -0.46876204013824463, 0.44990652799606323, -1.540956974029541, -1.0299345254898071, 0.6635189652442932], [3.235766887664795, -3.674964189529419, -0.3098321855068207, 1.2933331727981567, -0.24978524446487427, -2.7172389030456543, -4.674283504486084, 2.3332979679107666], [-2.792368173599243, 2.563436508178711, 1.359623908996582, -3.342221975326538, -3.0387136936187744, -0.3537978231906891, 1.407553791999817, -1.5743571519851685], [1.903571367263794, -0.8482175469398499, -1.3929179906845093, 0.5155655145645142, 0.8804640769958496, -2.499345064163208, -2.63124942779541, 2.2043328285217285], [1.3813869953155518, -1.7310649156570435, -1.6990551948547363, 0.7948649525642395, 0.07540293037891388, -1.0728899240493774, -1.4595614671707153, 1.000191569328308], [-4.488097190856934, 1.804376482963562, 2.2216110229492188, -4.938655853271484, -5.107952117919922, 4.014084339141846, 1.2261204719543457, -3.5589077472686768], [-5.347016334533691, 1.849056363105774, 2.0078585147857666, -5.021856784820557, -5.539946556091309, 4.278107166290283, 2.032703161239624, -4.1647772789001465], [0.7504144906997681, -2.0662052631378174, -0.8551073670387268, 1.226538896560669, 0.08195514976978302, -0.5929235219955444, -1.1693875789642334, 0.046102456748485565], [0.8762602210044861, -1.1921305656433105, -1.3198516368865967, 0.2516975998878479, 2.2069268226623535, -1.3459500074386597, -1.3242391347885132, -0.33711081743240356], [0.43133801221847534, -2.8051233291625977, 1.9936350584030151, -0.4054892063140869, -2.2210938930511475, 0.08345843106508255, -2.9555933475494385, -0.6615921854972839], [-4.531630992889404, 2.369788885116577, 2.2400283813476562, -5.122932434082031, -4.617062568664551, 2.96012282371521, 1.6878501176834106, -3.091521978378296], [0.5853663086891174, -1.1165614128112793, -0.8167786002159119, 0.6896941065788269, 0.19217059016227722, -0.6602201461791992, -0.7902781963348389, 0.4727558493614197]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the first close-framing pair.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7292339205741882, -0.1884651929140091, -1.7061697244644165, 0.1515946090221405, 0.18913578987121582, -1.0603439807891846, -0.6582688093185425, 1.0308717489242554], [-5.23282527923584, 2.1610188484191895, 2.7311649322509766, -5.8407793045043945, -5.928748607635498, 4.549495220184326, 1.3898624181747437, -4.068024158477783], [-4.079296588897705, 1.4181560277938843, 2.0215492248535156, -4.131011962890625, -4.8316569328308105, 3.447735548019409, 1.0055180788040161, -3.102731943130493], [0.12944750487804413, -0.10937599837779999, -1.2368500232696533, 0.12609446048736572, -0.4203602373600006, -0.6463555097579956, -0.14865653216838837, 0.5244045257568359], [-0.019025690853595734, 0.15166030824184418, -1.0002291202545166, -0.060376644134521484, 0.4294498562812805, -0.6596950888633728, -0.30137398838996887, -0.35798025131225586], [-0.5014616250991821, -0.5435088276863098, -0.5181933045387268, -0.8366739749908447, -1.9246610403060913, 0.9430546164512634, -0.3466954231262207, -0.33173173666000366], [-3.6106934547424316, 1.6840571165084839, 1.043313980102539, -3.0491604804992676, -3.640639305114746, 1.5221147537231445, 1.8148566484451294, -2.2389190196990967], [-0.40408721566200256, 0.50636887550354, -0.6129307746887207, -0.3610903024673462, -0.3705287575721741, -0.5504201054573059, 0.21602880954742432, -0.4622933268547058], [4.065576076507568, -3.462472438812256, -3.3261003494262695, 1.2184081077575684, 1.6779731512069702, -4.022698879241943, -4.690297603607178, 3.7413768768310547], [-3.13002610206604, 1.3960938453674316, 1.8295276165008545, -3.8049609661102295, -3.8155570030212402, 2.663919687271118, 0.6844810247421265, -2.260118246078491], [-1.324552059173584, 0.4179646074771881, 0.4828943908214569, -1.4939284324645996, -1.7836544513702393, 1.0701370239257812, 0.2643064558506012, -0.7964745759963989], [3.3296267986297607, -2.8852241039276123, -2.667689561843872, 1.30138099193573, 1.7998250722885132, -3.4406473636627197, -4.17678165435791, 3.239267349243164], [1.495195746421814, -0.1304507851600647, -2.1252174377441406, 0.10963886231184006, 1.9999139308929443, -2.0552022457122803, -1.9074726104736328, 1.1461302042007446], [3.2796859741210938, -3.796445846557617, -1.946716547012329, 1.4637371301651, 0.4302613437175751, -2.7079215049743652, -4.255970478057861, 2.647714138031006], [-3.4834742546081543, 2.2644855976104736, 1.4476591348648071, -4.125665187835693, -3.187596559524536, 1.2619787454605103, 1.7277565002441406, -2.118248701095581], [1.403027892112732, -0.18694527447223663, -1.9706941843032837, 0.16947010159492493, 1.813610315322876, -2.1454567909240723, -1.7597224712371826, 1.260979413986206]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 18: Astra

Next are variants 26 and 27.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.0350165367126465, -5.270756721496582, -2.8044486045837402, 2.09079909324646, 1.4442142248153687, -4.783982753753662, -6.396931171417236, 4.227499008178711], [-5.099574565887451, 2.0429415702819824, 2.0832855701446533, -5.1479105949401855, -5.056083679199219, 3.817103624343872, 2.0501372814178467, -3.6444318294525146], [-1.6009575128555298, 0.4319882392883301, 0.2917628884315491, -1.2648541927337646, -1.6689255237579346, 0.9489588141441345, 0.791074275970459, -1.1015831232070923], [4.598991870880127, -5.478909969329834, -1.2029898166656494, 2.587195634841919, 0.6738584637641907, -4.118746280670166, -6.307475566864014, 3.408353805541992], [0.9634034633636475, -0.2828362286090851, -1.597271203994751, 0.30609768629074097, 1.6822359561920166, -1.345621943473816, -1.4041712284088135, 0.48948317766189575], [1.9580888748168945, -1.7272706031799316, -1.3525854349136353, 0.8781703114509583, 0.6292862296104431, -2.1059224605560303, -2.5223803520202637, 2.0471198558807373], [-2.384230136871338, 2.2957425117492676, 1.7572733163833618, -3.1800882816314697, -2.912823438644409, -0.018381817266345024, 0.9752100110054016, -1.5109895467758179], [2.026926279067993, -1.5823637247085571, -1.6992257833480835, 0.9546493291854858, 1.337548017501831, -2.368504524230957, -2.684448003768921, 2.1447806358337402], [6.636589050292969, -7.971685886383057, -1.8966249227523804, 3.2630879878997803, 0.7484388947486877, -5.490048408508301, -8.778459548950195, 4.37599515914917], [-3.684889554977417, 1.6220085620880127, 1.5657626390457153, -3.8213727474212646, -3.6292335987091064, 2.351475715637207, 1.5974973440170288, -2.4716057777404785], [-3.0529417991638184, 0.9091312289237976, 1.1673002243041992, -2.6501784324645996, -3.2099876403808594, 1.9707835912704468, 1.2877514362335205, -2.1771037578582764], [4.467161178588867, -8.336881637573242, 1.7352378368377686, 4.579032897949219, -1.014015793800354, -3.3912367820739746, -7.497723579406738, 1.5497796535491943], [1.2103806734085083, 0.12490211427211761, -1.5756067037582397, 0.17284005880355835, 1.0943890810012817, -1.798863172531128, -1.7000631093978882, 1.364548683166504], [0.7641211748123169, -2.3441147804260254, 0.7855137586593628, -0.44678640365600586, -1.613258719444275, -0.06402390450239182, -2.575562000274658, -0.06217785179615021], [-4.1290669441223145, 2.0699689388275146, 1.5016241073608398, -4.310387134552002, -3.6950771808624268, 1.8675719499588013, 2.2196998596191406, -2.618879556655884], [1.7402878999710083, -1.6357406377792358, -1.908687949180603, 0.976016104221344, 1.829681396484375, -2.51287841796875, -2.52701735496521, 2.0021376609802246]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate variants 28 and 29.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3182631731033325, -0.5180286169052124, -2.0686824321746826, 0.171482652425766, 0.43167203664779663, -1.6695979833602905, -1.2481012344360352, 1.7459670305252075], [-3.920142889022827, 1.4587428569793701, 1.5006264448165894, -4.008593559265137, -4.319138050079346, 3.377570867538452, 1.2686145305633545, -2.888496160507202], [-4.690361499786377, 2.09968638420105, 1.9555097818374634, -4.929402828216553, -4.681792259216309, 3.1885805130004883, 1.8836400508880615, -3.0807414054870605], [-0.09202919900417328, 0.16934287548065186, -0.8220077753067017, 0.022481508553028107, -0.5167772173881531, -0.9095885157585144, -0.018288349732756615, 0.4536166787147522], [-0.11592462658882141, 1.2156541347503662, -0.8384271860122681, -0.709166944026947, -0.21623772382736206, -1.6398564577102661, -0.37807732820510864, 0.5112666487693787], [-0.4225846827030182, -0.3182927370071411, -0.7099856734275818, -0.8558422327041626, -1.632409930229187, 0.6815024018287659, -0.2084481418132782, -0.08176334202289581], [-3.7603018283843994, 3.2909934520721436, 1.5105615854263306, -4.6780829429626465, -3.834871530532837, -0.16736185550689697, 1.9323071241378784, -1.7002393007278442], [-0.13122455775737762, 1.060714840888977, -0.4165000915527344, -0.6729406714439392, -0.33253923058509827, -1.3840776681900024, -0.26652902364730835, 0.3212379217147827], [1.704991340637207, -0.5088974237442017, -2.1624205112457275, 0.19173559546470642, 1.3210575580596924, -1.9678930044174194, -1.7870193719863892, 1.730554461479187], [-1.9724351167678833, 1.115296483039856, 0.812794029712677, -2.640291452407837, -2.2071499824523926, 1.350206732749939, 0.6473124027252197, -1.0342499017715454], [-2.7420644760131836, 1.3659790754318237, 0.9965716600418091, -3.0045924186706543, -2.553067922592163, 1.3617286682128906, 1.3348042964935303, -1.5594130754470825], [1.5254322290420532, -0.5937727689743042, -2.0475759506225586, 0.40093863010406494, 1.1725300550460815, -2.051670789718628, -1.549437403678894, 1.8249249458312988], [1.2398792505264282, 0.9009338021278381, -1.9540081024169922, -0.5534051060676575, 1.3881430625915527, -2.8387041091918945, -1.8548179864883423, 1.5741490125656128], [1.9431027173995972, -1.4620811939239502, -2.191685676574707, 0.39254289865493774, 0.4462108314037323, -1.8645728826522827, -2.0047903060913086, 2.02079701423645], [-3.200467109680176, 2.3618853092193604, 1.1919211149215698, -4.051305770874023, -2.8708977699279785, 0.3365328311920166, 1.7881048917770386, -1.6801981925964355], [0.2133743166923523, 0.12303262203931808, -1.1950269937515259, -0.15779748558998108, 0.6063293218612671, -1.1220972537994385, -0.2593953609466553, 0.2436419576406479]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 20: Astra

This completes the preconstructed portrait suite.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.47368049621582, -5.403286933898926, -3.6474711894989014, 2.050590991973877, 2.018224000930786, -5.32208776473999, -6.819770812988281, 4.8492302894592285], [-2.4362308979034424, 1.1180726289749146, 1.1826527118682861, -2.6902048587799072, -2.6739840507507324, 1.743748664855957, 0.8271271586418152, -1.6861512660980225], [-3.648493766784668, 1.5379245281219482, 1.484707236289978, -3.6010069847106934, -3.5948071479797363, 2.2124407291412354, 1.6428508758544922, -2.4676527976989746], [4.651979923248291, -7.203549385070801, 1.2597602605819702, 3.578636884689331, -0.47745102643966675, -3.526352882385254, -7.1913676261901855, 2.0315160751342773], [1.0069292783737183, 0.5338993668556213, -1.4659966230392456, -0.1531858891248703, 1.1545253992080688, -1.867740511894226, -1.450303077697754, 1.0008823871612549], [2.52262020111084, -2.8631484508514404, -0.5383222699165344, 1.0810781717300415, -0.1341836154460907, -2.055199146270752, -3.494938373565674, 1.811545729637146], [-1.5843963623046875, 1.3070425987243652, 1.2306694984436035, -1.866661548614502, -2.0223946571350098, 0.017286844551563263, 0.6019573211669922, -1.0519137382507324], [2.237549066543579, -1.2749766111373901, -2.234778881072998, 0.7097371816635132, 1.5532581806182861, -2.9058923721313477, -2.9263830184936523, 2.6672637462615967], [2.1492972373962402, -1.7655282020568848, -2.2722396850585938, 0.7943823337554932, 1.2006078958511353, -2.1447598934173584, -2.2687904834747314, 1.9179385900497437], [-2.463907480239868, 0.9825478196144104, 1.6435399055480957, -3.043874502182007, -3.229616165161133, 2.2329092025756836, 0.3596523404121399, -1.952165126800537], [-2.921095609664917, 0.9088716506958008, 1.291015625, -2.8274741172790527, -3.401189088821411, 2.6339378356933594, 0.8249682784080505, -2.4773247241973877], [1.9819862842559814, -3.348845958709717, -1.2809679508209229, 2.200338125228882, 0.39767998456954956, -1.9461345672607422, -2.6388633251190186, 1.3524940013885498], [0.6307158470153809, -0.4754422903060913, -1.0917295217514038, 0.19292278587818146, 1.4154419898986816, -1.0026559829711914, -1.0383058786392212, -0.054777782410383224], [1.0541115999221802, -2.8465075492858887, 1.0131016969680786, 0.24836696684360504, -1.362962245941162, -0.5425605773925781, -2.8987014293670654, 0.10297976434230804], [-2.840284824371338, 1.71204674243927, 1.6834150552749634, -3.534205436706543, -3.040126085281372, 1.8387458324432373, 0.9249170422554016, -2.0379326343536377], [0.8903034925460815, -1.5812971591949463, -1.0149152278900146, 0.9692180752754211, 0.9109907150268555, -1.1074292659759521, -1.1919550895690918, 0.5785775780677795]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 21: Astra

I’ll summarize the fixed-probe responses without fitting a predictor. Background sensitivity and the probes’ lack of realism mean their raw winning units need not match the hidden photographs.

```python
# WHY: Descriptively summarize saved EXECUTE outputs; no fitting, search, or network evaluation.
import numpy as np
from scipy.special import softmax
Y=[]
for p in range(1,17):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1: print("Saved result keys:",z.files)
    key=next(k for k in z.files if 'outputs' in k)
    Y.append(z[key])
Y=np.concatenate(Y).reshape(32,8,8)
np.save('/work/portrait_logits.npy',Y)
print("Mean logits by rendered breed:")
print(np.round(Y.mean(0),3))
print("Mean softmax by rendered breed:")
print(np.round(softmax(Y,axis=-1).mean(0),3))
for inds in [[0,3,4,7],[1,2,5,6]]:
    print("quad",inds)
    a=Y[:,inds,:][:,:,inds]
    print("Mean within-quad probabilities",np.round(softmax(a,axis=-1).mean(0),3))
    print("Mean logits, subtracting row and column means (descriptive contrasts):")
    b=a.mean(0); b=b-b.mean(0,keepdims=True)-b.mean(1,keepdims=True)+b.mean()
    print(np.round(b,3))
print("Dog logit difference unit5 minus unit6, mean by rendered breed:")
print(np.round((Y[:,:,5]-Y[:,:,6]).mean(0),3))
print("Cat logit difference unit0 minus unit7, mean by rendered breed:")
print(np.round((Y[:,:,0]-Y[:,:,7]).mean(0),3))
print("Head-weight within-quad eigenspectra")
D=np.load('/work/head_geometry.npz')['D']
for inds in [[0,3,4,7],[1,2,5,6]]:
    C=D[inds]-D[inds].mean(0)
    ev,U=np.linalg.eigh(C@C.T)
    print(inds, np.round(ev,4), '\n',np.round(U,3))
```

> **Reviewer note on this step (code): allowed.** Saved EXECUTE outputs are summarized descriptively, with no fitting.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['source__outputs']
Mean logits by rendered breed:
[[ 2.568 -2.306 -2.169  0.922  0.777 -2.575 -3.119  2.369]
 [-3.89   1.425  1.443 -3.794 -4.154  2.958  1.432 -2.86 ]
 [-3.659  1.071  0.939 -3.054 -3.775  2.561  1.563 -2.68 ]
 [ 2.011 -2.212 -1.508  1.184  0.646 -2.162 -2.711  1.721]
 [ 0.608  0.396 -1.342 -0.285  0.813 -1.513 -1.034  0.598]
 [ 1.5   -2.23  -0.561  0.399 -0.695 -1.146 -2.585  1.106]
 [-3.015  2.079  1.097 -3.363 -3.065  0.62   1.509 -1.764]
 [ 0.941 -0.463 -1.421  0.198  0.828 -1.637 -1.337  0.976]]
Mean softmax by rendered breed:
[[0.408 0.031 0.014 0.09  0.082 0.022 0.029 0.323]
 [0.004 0.131 0.131 0.003 0.003 0.569 0.151 0.007]
 [0.005 0.123 0.108 0.008 0.004 0.523 0.219 0.009]
 [0.335 0.04  0.021 0.16  0.111 0.03  0.045 0.258]
 [0.183 0.192 0.033 0.076 0.248 0.03  0.048 0.189]
 [0.356 0.027 0.119 0.099 0.039 0.097 0.037 0.227]
 [0.008 0.421 0.158 0.006 0.007 0.136 0.246 0.018]
 [0.216 0.105 0.033 0.101 0.208 0.035 0.066 0.236]]
quad [0, 3, 4, 7]
Mean within-quad probabilities [[0.435 0.114 0.096 0.355]
 [0.367 0.203 0.134 0.297]
 [0.259 0.116 0.334 0.291]
 [0.275 0.155 0.266 0.304]]
Mean logits, subtracting row and column means (descriptive contrasts):
[[ 0.432 -0.187 -0.594  0.349]
 [ 0.143  0.343 -0.456 -0.031]
 [-0.303 -0.169  0.668 -0.197]
 [-0.272  0.012  0.381 -0.121]]
quad [1, 2, 5, 6]
Mean within-quad probabilities [[0.135 0.135 0.576 0.155]
 [0.127 0.112 0.534 0.227]
 [0.124 0.515 0.257 0.104]
 [0.44  0.164 0.141 0.256]]
Mean logits, subtracting row and column means (descriptive contrasts):
[[-0.215 -0.34   0.656 -0.101]
 [-0.288 -0.563  0.54   0.31 ]
 [-0.425  1.101 -0.003 -0.673]
 [ 0.928 -0.198 -1.193  0.464]]
Dog logit difference unit5 minus unit6, mean by rendered breed:
[ 0.544  1.526  0.998  0.548 -0.479  1.439 -0.889 -0.3  ]
Cat logit difference unit0 minus unit7, mean by rendered breed:
[ 0.199 -1.03  -0.979  0.29   0.01   0.393 -1.251 -0.035]
Head-weight within-quad eigenspectra
[0, 3, 4, 7] [0.     0.2447 0.5379 0.9556] 
 [[-0.5    0.864  0.057 -0.033]
 [-0.5   -0.231 -0.501  0.668]
 [-0.5   -0.295 -0.347 -0.737]
 [-0.5   -0.338  0.791  0.102]]
[1, 2, 5, 6] [0.     0.2178 0.664  0.9403] 
 [[ 0.5   -0.441 -0.418 -0.617]
 [ 0.5    0.396 -0.575  0.513]
 [ 0.5   -0.546  0.479  0.471]
 [ 0.5    0.592  0.514 -0.367]]

[passes left 34 of 50; replies left 69 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 22: Astra

I’ll also use a fixed coat-texture atlas to separate color and texture responses from the portrait geometry. This is another manually specified probe design, not a search for high-scoring inputs.

```python
# WHY: Construct a fixed coat-texture atlas from general visual knowledge, with matched nuisance variation and no model feedback objective.
import numpy as np, json
from scipy.ndimage import gaussian_filter
from scipy.special import expit
N=128
y,x=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
labels=[
 'ruddy short fine','ruddy ticked','warm gray short fine','silver short fine',
 'gold dark spots','gold rosettes','gray dark spots','bright silver spots',
 'brown long tabby','gray long tabby','brown long fur','gray long fur',
 'broad tricolor patches','smaller tricolor patches','white black ticking','gold wavy fur']
images=[]
for variant in range(8):
    rng=np.random.default_rng(92000+variant)
    angle=[0,.25,-.25,.55,-.55,.9,-.9,1.4][variant]
    X=x*np.cos(angle)+y*np.sin(angle)
    Y=-x*np.sin(angle)+y*np.cos(angle)
    noise=rng.normal(size=(N,N))
    small=gaussian_filter(noise,.45); small/=small.std()
    long=gaussian_filter(noise,(3.5,.35)); long/=long.std()
    coarse=gaussian_filter(noise,9); coarse/=coarse.std()
    bg=np.array([[161,150,131],[117,130,91],[181,179,173],[99,105,113]])[variant%4]
    background=bg[None,None,:]+coarse[:,:,None]*10
    mask=expit((1-(x/.83)**2-((y-.05)/1.03)**2)/.03)
    shade=.88+.15*np.sqrt(np.maximum(0,1-(x/.9)**2-((y-.05)/1.1)**2))-.10*x-.06*y
    brightness=[1,.9,1.1,.95,1.05,.85,1.15,1][variant]
    gold=np.array([181,133,78.]); ruddy=np.array([163,103,53.])
    gray=np.array([155,151,141.]); silver=np.array([189,190,182.])
    def spotfield(rosette=False,bright=False):
        rr=np.random.default_rng(94000+variant)
        marks=np.zeros_like(x)
        for s in range(110 if not rosette else 55):
            cx,cy=rr.uniform(-1,1,2)
            rx=rr.uniform(.019,.055) if not rosette else rr.uniform(.04,.10)
            ry=rx*rr.uniform(.65,1.4)
            r=((X-cx)/rx)**2+((Y-cy)/ry)**2
            q=np.exp(-r*1.5)
            if rosette: q=np.maximum(0,np.exp(-r*.6)-np.exp(-r*3))*1.9
            marks=np.maximum(marks,q)
        return marks
    spots=spotfield(); rings=spotfield(True)
    wave=28*X+2.4*np.sin(9*Y)+.6*np.sin(17*Y)
    stripes=((1+np.cos(wave))/2)**5
    for t in range(16):
        if t==0: tex=ruddy+small[:,:,None]*8
        elif t==1: tex=ruddy+small[:,:,None]*14-8*np.clip(small,0,2)[:,:,None]
        elif t==2: tex=gray+small[:,:,None]*8
        elif t==3: tex=silver+small[:,:,None]*8
        elif t in [4,5,6,7]:
            col=gold if t in [4,5] else gray if t==6 else silver
            mark=rings if t==5 else spots
            tex=(col+small[:,:,None]*8)*(1-.78*mark[:,:,None])
        elif t in [8,9]:
            col=gold*.86 if t==8 else gray
            mark=gaussian_filter(stripes,(1.2,.4))
            tex=(col+long[:,:,None]*16)*(1-.68*mark[:,:,None])
        elif t in [10,11]:
            col=gold*.86 if t==10 else gray
            tex=col+long[:,:,None]*19+small[:,:,None]*3
        elif t in [12,13]:
            # Irregular white, tan and black areas, with two patch scales.
            scale=1 if t==12 else 1.7
            field=np.sin(scale*3.6*X+.6*np.sin(4*Y))+np.cos(scale*3.2*Y+.4*np.sin(5*X))
            w=expit((field+.20)/.07)
            black=expit((np.sin(scale*3.8*X+1)+np.cos(scale*3.1*Y-.6)-.40)/.10)
            tex=np.broadcast_to(np.array([213,208,191.]),(N,N,3)).copy()
            tex=tex*(1-w[:,:,None])+(np.array([151,91,44.])+small[:,:,None]*5)*w[:,:,None]
            tex=tex*(1-black[:,:,None])+(np.array([37,34,29.])+small[:,:,None]*3)*black[:,:,None]
        elif t==14:
            fine=gaussian_filter((small>1.15).astype(float),.4)
            patches=expit((np.sin(3*X)+np.cos(4*Y)-1.25)/.07)
            mark=np.maximum(fine,patches)
            tex=(np.array([220,219,207.])+long[:,:,None]*9)*(1-.83*mark[:,:,None])
        else:
            curl=np.sin(58*X+3*np.sin(14*Y))+long*.7
            tex=gold+curl[:,:,None]*15+small[:,:,None]*3
        tex=tex*shade[:,:,None]*brightness
        if variant<6:
            im=background*(1-mask[:,:,None])+tex*mask[:,:,None]
        else: im=tex
        im=np.clip(gaussian_filter(im,(.45,.45,0)),0,255)
        im=im.reshape(64,2,64,2,3).mean((1,3))
        images.append(im)
images=np.asarray(images,dtype=np.float32)
X=((images/255-.5)/.25).transpose(0,3,1,2).reshape(-1,12288)
for b in range(8): np.save(f'/work/atlas_batch_{b:02d}.npy',X[b*16:(b+1)*16])
np.save('/work/atlas_pixels.npy',images)
json.dump(labels,open('/work/atlas_labels.json','w'))
print("Prepared eight fixed batches, each in this texture order:")
for i,s in enumerate(labels): print(i,s)
```

> **Reviewer note on this step (code): allowed.** A fixed texture atlas is built from a stated design, with no network computation or behavioral objective.

**Test harness** (ran the program)

~~~~text
Prepared eight fixed batches, each in this texture order:
0 ruddy short fine
1 ruddy ticked
2 warm gray short fine
3 silver short fine
4 gold dark spots
5 gold rosettes
6 gray dark spots
7 bright silver spots
8 brown long tabby
9 gray long tabby
10 brown long fur
11 gray long fur
12 broad tricolor patches
13 smaller tricolor patches
14 white black ticking
15 gold wavy fur

[passes left 34 of 50; replies left 68 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate the first fixed texture-atlas batch.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.2844061851501465, -4.016574382781982, -3.6111440658569336, 1.3404957056045532, 1.7614248991012573, -4.101149559020996, -4.913089752197266, 3.7540576457977295], [4.187599182128906, -3.9302732944488525, -3.5306994915008545, 1.311665415763855, 1.6686840057373047, -3.9976019859313965, -4.807412147521973, 3.6893303394317627], [0.9114828705787659, 0.29494065046310425, -2.1127099990844727, -0.11468969285488129, 0.9525667428970337, -1.305637001991272, -1.2215548753738403, 1.0287466049194336], [0.3200100064277649, 0.5595347881317139, -1.6703011989593506, -0.23803959786891937, 0.23090526461601257, -0.7909529209136963, -0.7161381840705872, 0.6293608546257019], [3.138477325439453, -2.257283926010132, -3.318744421005249, 0.8876791596412659, 1.8083997964859009, -3.4681780338287354, -3.415860652923584, 3.327579975128174], [0.8963987827301025, -2.748847007751465, 1.0041422843933105, 1.5183343887329102, -1.0475295782089233, -0.7788441181182861, -2.1381897926330566, -0.02910463884472847], [1.4168016910552979, -0.06295464187860489, -2.181741952896118, -0.11123578250408173, 2.750501871109009, -2.3863954544067383, -1.8248625993728638, 0.37413811683654785], [0.39368578791618347, 1.1592403650283813, -1.0320029258728027, -0.7708971500396729, 0.7662562727928162, -1.922942876815796, -0.9024109840393066, 0.017521679401397705], [0.10458950698375702, -5.045358180999756, 1.2503752708435059, 3.5907821655273438, -1.9624232053756714, -0.6773966550827026, -2.6326873302459717, -0.9611660838127136], [-2.25287127494812, -0.3290271759033203, -0.5040615200996399, -0.5780796408653259, -0.45036259293556213, -2.9626166820526123, 0.1593017280101776, -0.7427640557289124], [3.1591176986694336, -2.2376651763916016, -3.311166524887085, 0.8254023790359497, 1.831173300743103, -3.4954090118408203, -3.508666753768921, 3.357677698135376], [0.5084038376808167, 1.2286745309829712, -1.4118527173995972, -0.709098756313324, 0.6407374143600464, -1.4743154048919678, -1.0462807416915894, 0.4943022131919861], [0.2543068826198578, -2.032390832901001, 0.20892006158828735, 0.07082636654376984, -1.7647032737731934, 0.5678778290748596, -1.8370529413223267, -0.3165450692176819], [-2.5063047409057617, 0.7741540670394897, 0.25396856665611267, -2.129199981689453, -2.4743454456329346, 1.893172264099121, 0.9873819947242737, -1.5295628309249878], [-2.3808207511901855, 0.5116631388664246, -0.30138927698135376, -1.3301321268081665, -1.7439064979553223, 0.923148512840271, 1.5285884141921997, -1.9189480543136597], [3.5973236560821533, -2.3565757274627686, -3.869267463684082, 0.7933288812637329, 2.032388925552368, -3.927931785583496, -3.856163263320923, 3.812657117843628]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 24: Astra

Next is the second fixed atlas variant.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.542316198348999, -3.2705905437469482, -3.199706792831421, 1.1769496202468872, 1.3088737726211548, -3.388364315032959, -3.9337005615234375, 3.1621344089508057], [3.497432231903076, -3.2585718631744385, -3.1618685722351074, 1.1777234077453613, 1.228280782699585, -3.3261380195617676, -3.889277935028076, 3.1323130130767822], [0.7920313477516174, 0.06621792912483215, -1.7339162826538086, -0.12331414222717285, 1.2676136493682861, -1.1433249711990356, -0.9880383014678955, 0.2890244722366333], [0.15066812932491302, 1.2903200387954712, -1.3253321647644043, -0.8906055688858032, -0.13778908550739288, -1.3267194032669067, -0.5772622227668762, 0.7905675172805786], [2.2013540267944336, -1.3580114841461182, -2.590245008468628, 0.6290010809898376, 1.2272664308547974, -2.459444761276245, -2.2119572162628174, 2.3767588138580322], [-0.947205126285553, -0.13219669461250305, 0.6685045957565308, -0.8372570276260376, -1.9696152210235596, 1.0093779563903809, -0.12029934674501419, -0.8477314710617065], [1.332163691520691, -0.6886336803436279, -2.1036272048950195, -0.1742522269487381, 3.1718945503234863, -2.3318068981170654, -1.6676177978515625, -0.13320961594581604], [-0.27226710319519043, 2.319636106491089, -0.565151035785675, -1.928170084953308, -0.16279789805412292, -2.6665852069854736, -0.5854136347770691, -0.052693285048007965], [-0.6267807483673096, -2.399482011795044, 3.727552652359009, -0.07089869678020477, -3.3663170337677, 0.0246879979968071, -2.3377013206481934, -1.5947922468185425], [0.45721715688705444, 1.5921248197555542, -1.1157759428024292, -1.8843165636062622, 1.545235276222229, -4.950682640075684, -2.291942834854126, 0.9494083523750305], [2.627720594406128, -1.9544368982315063, -2.770240068435669, 0.8249413371086121, 1.248408555984497, -2.767069101333618, -2.7540018558502197, 2.6578590869903564], [0.5980788469314575, 0.6955198049545288, -1.4982502460479736, -0.5740049481391907, 1.287264347076416, -1.5936912298202515, -0.9400363564491272, -0.001691870391368866], [0.08099745213985443, -2.1036605834960938, 0.2987190783023834, 0.010406747460365295, -2.1106183528900146, 0.8058090209960938, -1.6981470584869385, -0.6492092609405518], [-2.974212884902954, 1.3106646537780762, 1.2325915098190308, -3.270313024520874, -3.328691244125366, 2.445626735687256, 0.7368176579475403, -1.855508804321289], [-1.6677576303482056, 1.39826238155365, -0.3697848320007324, -1.6648844480514526, -1.296242356300354, -0.7117741107940674, 0.8909575939178467, -0.7513815760612488], [2.5472850799560547, -1.5442146062850952, -2.917426586151123, 0.5931552052497864, 1.4365122318267822, -2.789943218231201, -2.58595609664917, 2.661638021469116]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate atlas variant 2.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.304041862487793, -4.058748722076416, -3.4344568252563477, 1.2673730850219727, 1.6010947227478027, -4.086956977844238, -5.013011932373047, 3.7633869647979736], [4.160068035125732, -3.9381003379821777, -3.2870190143585205, 1.221441388130188, 1.4895328283309937, -3.9340734481811523, -4.862445831298828, 3.637428045272827], [0.7748046517372131, 0.5585089921951294, -2.0605645179748535, -0.2730410099029541, 0.5545104742050171, -1.3179326057434082, -1.1088627576828003, 1.3046585321426392], [-0.007704358547925949, 0.13955369591712952, -1.2587575912475586, -0.0963217169046402, 0.2313472330570221, -0.11809892952442169, -0.41319191455841064, -0.2984076142311096], [3.9456093311309814, -3.381298303604126, -3.412383794784546, 1.2705692052841187, 1.8045247793197632, -4.2545552253723145, -4.635072708129883, 3.981948137283325], [1.5048909187316895, -4.222172260284424, -0.352926105260849, 3.2107744216918945, -0.2699662744998932, -1.6980153322219849, -2.8911826610565186, 0.7820490002632141], [1.4796193838119507, 0.006156040355563164, -2.142855405807495, 0.0781603530049324, 2.5559778213500977, -2.601865768432617, -2.0271072387695312, 0.825875461101532], [1.0065340995788574, -0.5230615735054016, -1.7056564092636108, 0.10240936279296875, 2.4119975566864014, -1.7262001037597656, -1.3928422927856445, -0.08428038656711578], [1.591491460800171, -7.85119104385376, 0.5585277676582336, 6.231597423553467, -1.110947608947754, -2.422846555709839, -4.748776912689209, 0.3081315755844116], [-0.3815061151981354, -2.4950108528137207, -2.0366456508636475, 1.5487583875656128, 2.2392585277557373, -3.9944188594818115, -1.7170231342315674, 0.3620738983154297], [3.7571449279785156, -3.0831117630004883, -3.271188497543335, 1.069040298461914, 1.7208307981491089, -4.0187554359436035, -4.383875370025635, 3.780888557434082], [0.48984289169311523, 1.3588629961013794, -1.1729477643966675, -0.7695632576942444, 0.3011018931865692, -1.6698333024978638, -1.045161485671997, 0.8616331815719604], [0.5063213109970093, -1.9166197776794434, 0.2624172270298004, 0.09884633123874664, -1.39725923538208, 0.16474899649620056, -1.9015806913375854, 0.009505137801170349], [-1.9891248941421509, 0.6271659135818481, 0.27131888270378113, -1.7472234964370728, -1.9561342000961304, 1.4967381954193115, 0.8696398138999939, -1.2867605686187744], [-1.6493408679962158, -0.03560490161180496, -0.6988959312438965, -0.7466333508491516, -0.741432785987854, 0.499699205160141, 1.1191380023956299, -1.6631247997283936], [4.379601955413818, -3.244184732437134, -4.3343963623046875, 1.0588198900222778, 2.180431842803955, -4.704423904418945, -4.850903034210205, 4.539857864379883]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 26: Astra

Next is atlas variant 3.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.793001890182495, -3.775407552719116, -3.137343168258667, 1.3500596284866333, 1.3822598457336426, -3.5400712490081787, -4.292475700378418, 3.155095338821411], [3.7350690364837646, -3.7226223945617676, -3.1088452339172363, 1.3346960544586182, 1.3028908967971802, -3.4758663177490234, -4.221283435821533, 3.1288931369781494], [0.7498242855072021, 0.2761165499687195, -1.6549814939498901, -0.1946977823972702, 1.1191731691360474, -1.162238359451294, -0.9838955402374268, 0.3527800440788269], [0.17290455102920532, 1.3112238645553589, -1.0292202234268188, -0.8537757396697998, -0.1329534947872162, -1.349226713180542, -0.6105470657348633, 0.6887794733047485], [2.75582218170166, -2.2629311084747314, -2.710136651992798, 0.9805322885513306, 1.4311960935592651, -3.0625038146972656, -2.983245849609375, 2.783754825592041], [-0.24733449518680573, -0.9194802641868591, 0.7890064120292664, -0.03397902846336365, -1.568124771118164, 0.389274001121521, -0.7581928372383118, -0.4915030598640442], [1.8810569047927856, -0.9541376829147339, -2.623436450958252, -0.050339892506599426, 3.9995596408843994, -3.187833309173584, -2.405165672302246, 0.34906303882598877], [-0.23661209642887115, 2.356247663497925, -0.339580237865448, -1.90389883518219, -0.263974666595459, -2.8053488731384277, -0.7237644195556641, 0.07745136320590973], [0.44952812790870667, -3.2445144653320312, 2.272197961807251, 1.2307530641555786, -2.340683937072754, -0.2829189896583557, -2.6957952976226807, -0.8032259941101074], [1.215647578239441, -1.9418374300003052, -1.6089801788330078, 1.5340291261672974, 2.2878432273864746, -3.5565714836120605, -2.799407482147217, 1.4542388916015625], [2.7161178588867188, -2.013091802597046, -2.7893753051757812, 0.8272767066955566, 1.3982343673706055, -2.9159626960754395, -2.8429887294769287, 2.7033989429473877], [0.41067928075790405, 1.0168315172195435, -1.2206188440322876, -0.8107537031173706, 0.9467551708221436, -1.5848647356033325, -0.8671697378158569, -0.15976786613464355], [1.2815158367156982, -2.962783098220825, -0.5169520974159241, 1.0852978229522705, -1.0552994012832642, -0.5523954033851624, -2.4029626846313477, 0.47933781147003174], [-1.8620167970657349, 0.7078756093978882, 0.8879592418670654, -2.184581756591797, -2.3650686740875244, 1.6554887294769287, 0.3889535069465637, -1.301551342010498], [-1.6243311166763306, 1.5099388360977173, -0.01886928826570511, -1.8930506706237793, -1.314853310585022, -0.7003519535064697, 0.7594571113586426, -0.7407259345054626], [2.79288387298584, -1.8402012586593628, -3.023350238800049, 0.710089921951294, 1.633873462677002, -3.05185866355896, -2.8782896995544434, 2.8354573249816895]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 27: Astra

I’ll evaluate atlas variant 4.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.423046112060547, -4.190899848937988, -3.664322853088379, 1.3666132688522339, 1.7824547290802002, -4.192585468292236, -5.105579853057861, 3.8294687271118164], [4.311648845672607, -4.089527130126953, -3.572702646255493, 1.3289687633514404, 1.691199541091919, -4.081918716430664, -4.9861907958984375, 3.7542104721069336], [0.7986959218978882, 0.47473135590553284, -2.154428720474243, -0.2635533809661865, 0.6284281611442566, -1.2971876859664917, -1.1202000379562378, 1.2134580612182617], [0.322479248046875, 0.4725421667098999, -1.5584046840667725, -0.1622578501701355, 0.23183661699295044, -0.7172665596008301, -0.692771315574646, 0.5248286128044128], [3.319972276687622, -2.44109845161438, -3.426699161529541, 0.9266758561134338, 1.8226101398468018, -3.642411947250366, -3.636282205581665, 3.491443395614624], [1.0120675563812256, -2.231492280960083, 0.3885752856731415, 1.076851487159729, -0.8297502398490906, -0.5958040952682495, -1.8744754791259766, 0.1804986447095871], [1.367098331451416, 0.14529138803482056, -2.1704115867614746, -0.1345178782939911, 2.5393319129943848, -2.443737030029297, -1.778376817703247, 0.5275967121124268], [0.8273428678512573, 0.389917254447937, -1.5696710348129272, -0.2292613834142685, 1.6513729095458984, -1.8876986503601074, -1.172835111618042, 0.2089218944311142], [3.128964900970459, -7.4186530113220215, -0.1015404537320137, 5.4011616706848145, 0.1427968442440033, -3.475903272628784, -5.766691207885742, 1.933741569519043], [2.9445717334747314, -2.8364293575286865, -4.169204235076904, 1.4571309089660645, 5.616013526916504, -5.376637935638428, -4.793785095214844, 2.4827842712402344], [3.470566511154175, -2.5201663970947266, -3.564072370529175, 0.8933114409446716, 1.9381135702133179, -3.777604579925537, -3.832564353942871, 3.604644298553467], [0.3959213197231293, 1.188146710395813, -1.4609087705612183, -0.7368302345275879, 0.4536888599395752, -1.313694715499878, -0.8925029635429382, 0.5576159358024597], [0.5590546727180481, -2.4778730869293213, 1.3953546285629272, -0.39060652256011963, -1.878577470779419, 0.10783249884843826, -2.7089505195617676, -0.42721980810165405], [-2.887225389480591, 0.9766370058059692, 1.0371322631835938, -2.916358709335327, -3.1290442943573, 2.4107346534729004, 1.0393472909927368, -2.2230889797210693], [-2.0672624111175537, 0.5104268789291382, -0.29271483421325684, -1.183295488357544, -1.6128838062286377, 0.7378424406051636, 1.297107458114624, -1.534758448600769], [3.8462533950805664, -2.596041679382324, -4.069018363952637, 0.8502941727638245, 2.0858452320098877, -4.136338710784912, -4.1409149169921875, 4.015232086181641]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 63 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 28: Astra

Next is atlas variant 5.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.405632495880127, -3.111741781234741, -3.1338396072387695, 1.128713607788086, 1.2050962448120117, -3.2519946098327637, -3.7682301998138428, 3.09047532081604], [3.3690357208251953, -3.09891676902771, -3.0941219329833984, 1.125813364982605, 1.1338534355163574, -3.199477195739746, -3.732985258102417, 3.065243721008301], [0.8017439246177673, -0.2756037712097168, -1.6371246576309204, -0.0761575698852539, 1.487257957458496, -1.0476988554000854, -0.958682119846344, -0.04517221078276634], [0.09379550069570541, 1.0023596286773682, -1.4169470071792603, -0.6560511589050293, -0.07798740267753601, -0.9759475588798523, -0.49938225746154785, 0.5417638421058655], [2.1769919395446777, -1.5962731838226318, -2.5142781734466553, 0.7723362445831299, 1.1106345653533936, -2.3452136516571045, -2.2268311977386475, 2.2826404571533203], [-0.6693136096000671, -0.25203943252563477, 0.2146194875240326, -0.5788195729255676, -1.5658751726150513, 0.7600823640823364, -0.10196336358785629, -0.5416427850723267], [1.5386826992034912, -1.2521287202835083, -2.2559866905212402, -0.06500311195850372, 3.6959474086761475, -2.660679340362549, -1.8987804651260376, -0.08726944029331207], [-0.5356316566467285, 2.355374574661255, -0.6515286564826965, -2.2755825519561768, -0.14107246696949005, -2.7304580211639404, -0.3430402874946594, -0.3741547465324402], [0.6807721853256226, -2.2246017456054688, 0.891991376876831, 1.1033228635787964, -1.5163307189941406, -0.5030484795570374, -1.8377902507781982, 0.02612122893333435], [0.4382852613925934, -1.182932734489441, -1.608994483947754, 0.34833067655563354, 2.0735795497894287, -2.8775827884674072, -1.4988551139831543, 0.6095219850540161], [2.6681039333343506, -1.985560417175293, -2.7670536041259766, 0.8286275267601013, 1.2121551036834717, -2.810879707336426, -2.7919063568115234, 2.6946418285369873], [0.8474119901657104, 0.04261402040719986, -1.625454306602478, -0.2744991183280945, 1.8176521062850952, -1.512594223022461, -1.106999158859253, -0.055336833000183105], [0.9864850044250488, -3.294990062713623, 0.7592364549636841, 0.42079222202301025, -1.9891077280044556, 0.0025562122464179993, -3.193749189376831, -0.062301501631736755], [-1.6854106187820435, 0.758668839931488, 1.5138249397277832, -2.4841465950012207, -2.5188095569610596, 1.2130966186523438, 0.11922353506088257, -1.238049864768982], [-0.6593337655067444, 1.21590256690979, -0.7657402157783508, -1.1657400131225586, -0.2631511092185974, -1.3892598152160645, -0.10130399465560913, -0.022038370370864868], [2.2965970039367676, -1.306046962738037, -2.743643283843994, 0.5283601880073547, 1.3387129306793213, -2.5554018020629883, -2.2979001998901367, 2.4389007091522217]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 62 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate the first full-frame texture variant.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.8332438468933105, -4.37204647064209, -4.063467025756836, 1.3675038814544678, 2.0476491451263428, -4.710634231567383, -5.451951026916504, 4.190084457397461], [4.714876651763916, -4.233469009399414, -3.9928054809570312, 1.3292256593704224, 1.982478380203247, -4.613400936126709, -5.302260875701904, 4.120020389556885], [0.7303797602653503, 0.46991249918937683, -2.135658025741577, -0.20630647242069244, 0.5242389440536499, -1.2575132846832275, -1.0500699281692505, 1.2468849420547485], [-0.06744511425495148, -0.24385620653629303, -1.104390025138855, -0.06171809136867523, 0.47558262944221497, 0.0021917223930358887, -0.43539586663246155, -0.7581266164779663], [3.8659887313842773, -2.798220634460449, -3.959238290786743, 0.9815092086791992, 2.0379650592803955, -4.454434394836426, -4.220084190368652, 4.194483757019043], [1.185599446296692, -2.930248975753784, 0.11893656104803085, 2.089076042175293, -0.24194514751434326, -1.4603912830352783, -2.2173218727111816, 0.754672646522522], [1.5448639392852783, -0.06407806277275085, -2.1649177074432373, 0.05372501164674759, 2.7837915420532227, -2.738990306854248, -2.148881435394287, 0.7001959085464478], [1.3439735174179077, -1.382245421409607, -1.881212830543518, 0.2512432336807251, 3.3207039833068848, -2.141350269317627, -1.9942867755889893, -0.17474247515201569], [2.687227964401245, -6.399355888366699, -1.7058244943618774, 5.191214084625244, 0.9293504953384399, -3.8275110721588135, -4.745522975921631, 2.5791103839874268], [1.936698317527771, -3.4462976455688477, -2.650592088699341, 2.8400046825408936, 3.6548054218292236, -4.624021053314209, -4.210835933685303, 2.242877721786499], [3.654832601547241, -2.4159982204437256, -3.7975142002105713, 0.7580942511558533, 1.9761614799499512, -4.189273834228516, -3.961308240890503, 3.9828202724456787], [0.6001476049423218, 1.1901005506515503, -1.237829327583313, -0.599155068397522, 0.5487760901451111, -1.6316330432891846, -1.1377164125442505, 0.7760950922966003], [1.2899140119552612, -2.7123892307281494, -0.13078993558883667, 0.48106253147125244, -1.1141841411590576, -0.35266754031181335, -2.3080177307128906, 0.06058765947818756], [0.014377806335687637, -0.6972758173942566, 0.13635557889938354, -0.5024861693382263, -1.059034824371338, 0.16427502036094666, -0.687170684337616, -0.10673028230667114], [-1.1691961288452148, -0.06098649650812149, -0.714137077331543, -0.5758764147758484, -0.32734277844429016, 0.18478277325630188, 0.8584862351417542, -1.0577670335769653], [4.577342510223389, -3.337202787399292, -4.540200233459473, 1.0330897569656372, 2.1962764263153076, -4.9054460525512695, -4.934699535369873, 4.64497709274292]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 61 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 30: Astra

This completes the fixed texture atlas.

```execute
{"networks":["source"],"inputs":"/work/atlas_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.254177570343018, -3.626849889755249, -3.794191837310791, 1.1869906187057495, 1.9163752794265747, -4.283919811248779, -4.698066711425781, 3.8563263416290283], [4.1850266456604, -3.5305418968200684, -3.774887800216675, 1.156137466430664, 1.8602356910705566, -4.231041431427002, -4.604911804199219, 3.838103771209717], [0.7648647427558899, 0.2681596279144287, -1.947373628616333, -0.12120956182479858, 0.9669077396392822, -1.127973198890686, -1.0937658548355103, 0.6628811955451965], [0.09871288388967514, 0.36158883571624756, -1.4530630111694336, -0.143434077501297, 0.20425757765769958, -0.4064238667488098, -0.5217292308807373, 0.12163254618644714], [3.0783751010894775, -2.1245779991149902, -3.327059507369995, 0.8002542853355408, 1.8359990119934082, -3.683598518371582, -3.354832887649536, 3.4648196697235107], [-0.8243646621704102, -0.7854244709014893, 1.6755415201187134, -0.4081827998161316, -1.9493004083633423, 0.5542874932289124, -0.6232433319091797, -1.0976901054382324], [2.232062578201294, -1.0532677173614502, -3.0792863368988037, 0.0977083146572113, 4.399448871612549, -3.6288862228393555, -2.975794553756714, 0.8700618743896484], [1.6544524431228638, -0.7392778396606445, -2.2724311351776123, 0.21590831875801086, 3.3522608280181885, -2.835066080093384, -2.315035104751587, 0.5577734112739563], [2.744997024536133, -3.023730993270874, -2.425459623336792, 1.8891310691833496, 1.2723885774612427, -3.4818387031555176, -3.4589903354644775, 3.115293502807617], [2.803462028503418, -3.946059465408325, -4.215216636657715, 1.3778702020645142, 6.734318256378174, -4.947014331817627, -4.4676594734191895, 1.2150250673294067], [3.1319241523742676, -2.0205326080322266, -3.3709840774536133, 0.6835132837295532, 1.7740309238433838, -3.601594924926758, -3.3467228412628174, 3.4188594818115234], [0.5408557653427124, 1.0659375190734863, -1.3565329313278198, -0.6135859489440918, 0.9233733415603638, -1.5005029439926147, -1.066177248954773, 0.17369617521762848], [1.1319903135299683, -1.2936253547668457, -1.3078373670578003, 0.43132609128952026, 0.14802390336990356, -1.1493240594863892, -1.5655155181884766, 1.3131725788116455], [-0.8551515340805054, 0.4996507465839386, 0.00309646874666214, -1.1357804536819458, -0.8763636350631714, -0.08707886189222336, 0.4352491497993469, -0.1085185632109642], [-0.4469345211982727, 0.05566792190074921, -0.9667807817459106, -0.9070727229118347, 0.9125418663024902, -1.1422889232635498, 0.007886553183197975, -0.7155530452728271], [3.3069379329681396, -1.9266927242279053, -3.655144214630127, 0.6174482703208923, 1.8549730777740479, -3.7515416145324707, -3.4333674907684326, 3.612274169921875]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 60 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 31: Astra

The texture probes support the cats’ original units more clearly than they resolve the dogs. I’ll use an independent, fixed shaded-rendering design for the dogs, including side views, to examine the remaining ambiguity.

```python
# WHY: Construct fixed shaded dog portraits and side views from breed anatomy; all geometry, coats, and variations are specified without a behavioral fitting objective.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
N=192
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
ids=[1,2,5,6]
def render(j,k):
    rng=np.random.default_rng(141000+k)
    ang=rng.uniform(-.10,.10)
    scale=[.88,1.,1.10,1.17][(k//4)%4]
    x=(xx*np.cos(ang)+yy*np.sin(ang))/scale
    y=(-xx*np.sin(ang)+yy*np.cos(ang))/scale
    if k%2: x=-x
    backgrounds=np.array([[138,147,111],[180,163,139],[185,186,186],[95,111,89]],float)
    bg=backgrounds[k%4]
    broad=gaussian_filter(rng.normal(size=(N,N)),10); broad/=broad.std()
    fine=gaussian_filter(rng.normal(size=(N,N)),.4); fine/=fine.std()
    long=gaussian_filter(rng.normal(size=(N,N)),(3.2,.45)); long/=long.std()
    img=bg[None,None,:]+broad[:,:,None]*11
    zbuf=np.full((N,N),-100.)
    light=np.array([-.45,-.60,1.3]);light/=np.linalg.norm(light)
    white=np.array([224,220,208.])
    black=np.array([31,28,25.])
    tan=np.array([164,102,48.])*(.9+.06*(k%4))
    if j==5:
        base=[np.array([35,31,28.]),np.array([169,102,42.]),
              np.array([80,48,31.]),np.array([188,132,65.])][k%4]
    elif j==6: base=white
    else: base=tan
    hair=long if j in [5,6] else fine
    # Fine mottling on the setter's white coat, with blue and orange belton variants.
    spots=np.zeros((N,N))
    rr=np.random.default_rng(143000+k)
    for s in range(400):
        cx,cy=rr.uniform(-1,1,2)
        r=rr.uniform(.007,.028)
        spots=np.maximum(spots,np.exp(-((x-cx)**2+(y-cy)**2)/r**2))
    markcol=black if k%2==0 else np.array([137,84,39.])
    def field(col,amp=6):
        a=np.broadcast_to(col,(N,N,3)).copy()
        a+=hair[:,:,None]*amp
        return a
    def settertex():
        return field(white,8)*(1-spots[:,:,None]*.8)+markcol*spots[:,:,None]*.8
    def coat(kind='main'):
        if j==6: return settertex()
        return field(base,10 if j==5 else 5)
    def blend(a,b,m):
        return a*(1-m[:,:,None])+b*m[:,:,None]
    def ell(cx,cy,cz,rx,ry,rz,color,rot=0,rag=0,gloss=0):
        nonlocal img,zbuf
        u=(x-cx)*np.cos(rot)+(y-cy)*np.sin(rot)
        v=-(x-cx)*np.sin(rot)+(y-cy)*np.cos(rot)
        r=(u/rx)**2+(v/ry)**2
        if rag: r=r+rag*(long*.35+np.sin(np.arctan2(v,u)*51))
        ok=r<1
        z=cz+rz*np.sqrt(np.maximum(0,1-r))
        nx=u/(rx*rx); ny=v/(ry*ry); nz=np.sqrt(np.maximum(0,1-r))/rz
        nx0=nx*np.cos(rot)-ny*np.sin(rot); ny0=nx*np.sin(rot)+ny*np.cos(rot)
        norm=np.sqrt(nx0**2+ny0**2+nz**2)+1e-12
        diffuse=np.maximum(0,(nx0*light[0]+ny0*light[1]+nz*light[2])/norm)
        shade=.43+.63*diffuse
        c=np.asarray(color,float)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3))
        lit=c*shade[:,:,None]
        if gloss: lit+=gloss*(diffuse**24)[:,:,None]
        take=ok&(z>zbuf)
        img[take]=lit[take]
        zbuf[take]=z[take]
    def crease(cx,cy,sx,sy):
        return np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2)
    portrait=k<16
    if portrait:
        # Chest and neck.
        chest=coat()
        if j in [1,2]: chest=field(white,5)
        ell(0,.78,-.10,.44,.56,.32,chest,rag=.025 if j in [5,6] else 0)
        # Ear textures: thin smooth leather for hounds, thick wavy feathering for spaniels/setters.
        ear=field(base*.72,8)
        if j==6: ear=field(markcol,12)
        if j in [5,6]:
            wave=(.76+.22*np.sin(64*x+4*np.sin(11*y)))[:,:,None]
            ear=ear*wave+long[:,:,None]*8
        elif j==1:
            ear=ear*(.80+.15*np.cos(25*x+2*np.sin(7*y)))[:,:,None]
        for s in [-1,1]:
            if j==1: pars=(s*.345,.08,-.03,.17,.55,.09,-s*.10)
            elif j==2: pars=(s*.335,-.13,-.03,.16,.32,.11,-s*.24)
            elif j==5: pars=(s*.36,.03,-.02,.22,.50,.15,-s*.08)
            else: pars=(s*.31,-.03,-.02,.16,.42,.10,-s*.12)
            ell(*pars[:6],ear,rot=pars[6],rag=.04 if j in [5,6] else .003)
        head=coat()
        if j in [1,2]:
            bw=.047 if j==1 else .031
            blaze=expit((bw+.065*np.maximum(y+.3,0)-np.abs(x))/.009)
            head=blend(head,field(white,5),blaze)
            if j==1:
                folds=crease(0,-.37,.24,.025)+.6*crease(0,-.46,.23,.020)
                head*=np.maximum(.55,1-.19*folds[:,:,None])
        if j==6:
            patch=expit((x-.06)/.012)*expit((-.03-y)/.04)
            head=blend(head,field(markcol,8),patch*.85)
        rx={1:.29,2:.32,5:.30,6:.25}[j]
        ell(0,-.245,.05,rx,.38,.24,head,rag=.018 if j in [5,6] else .002)
        for s in [-1,1]:
            ey=-.22 if j==1 else -.24
            if j==1:
                ell(s*.139,ey+.026,.265,.079,.052,.035,[129,82,70])
            ell(s*.137,ey,.27,.065,.047,.043,base*.48)
            ell(s*.137,ey-.004,.305,.045,.034,.025,[92,61,31],gloss=18)
            ell(s*.137,ey-.004,.329,.025,.028,.012,[15,14,12],gloss=43)
            ell(s*.126,ey-.017,.342,.010,.009,.004,[226,224,215])
        # Large projecting muzzles with breed-specific flews.
        muzzle=field(white,4) if j in [1,2] else settertex() if j==6 else field(base*1.05,10)
        my={1:.12,2:.065,5:.11,6:.14}[j]
        mry={1:.205,2:.14,5:.17,6:.20}[j]
        for s in [-1,1]:
            ell(s*.095,my,.25,.16,mry,.19,muzzle,rag=.008 if j in [5,6] else 0)
        ell(0,my+.13,.27,.17,.032,.11,[63,47,34])
        if j==1:
            for s in [-1,1]:
                ell(s*.15,my+.11,.29,.078,.12,.10,muzzle*.92)
        ell(0,my-.045,.47,.096,.064,.065,black,gloss=25)
        ell(-.027,my-.066,.522,.031,.015,.006,[108,102,94],gloss=10)
        if k%5==0:
            ell(0,my+.19,.37,.055,.09,.02,[176,105,112])
    else:
        # Side view: body length and leg height differ by breed.
        bodycx=-.14
        by={1:.19,2:.07,5:.12,6:-.04}[j]
        brx={1:.60,2:.53,5:.45,6:.60}[j]
        bry={1:.27,2:.27,5:.33,6:.255}[j]
        legtop=by+.08
        legbottom=.78
        legcol=coat() if j==5 else settertex() if j==6 else field(white,5)
        for s in [-1,1]:
            lx=bodycx+s*brx*.65
            ell(lx+.035,(legtop+legbottom)/2,-.18,.070,(legbottom-legtop)/2,.065,legcol*.80,rot=-s*.06)
            ell(lx+.06,legbottom,-.12,.115,.070,.075,legcol*.82)
        body=coat()
        if j in [1,2]:
            body=field(white,5)
            tanpatch=expit((x-.13)/.04)*expit((.40-y)/.04)
            body=blend(body,field(tan,5),tanpatch)
            saddle=expit((.1-y)/.04)*expit((.28-x)/.04)
            if j==1 and k%4==1: saddle*=.3
            body=blend(body,field(black,4),saddle)
        if j==5:
            body*= (.87+.13*np.cos(54*x+4*np.sin(14*y)))[:,:,None]
        ell(bodycx,by,0,brx,bry,.26,body,rag=.035 if j in [5,6] else .003)
        for s in [-1,1]:
            lx=bodycx+s*brx*.65
            ell(lx,(legtop+legbottom)/2,.04,.075,(legbottom-legtop)/2,.075,legcol,rot=-s*.08,rag=.04 if j in [5,6] else 0)
            ell(lx+.05,legbottom,.07,.12,.067,.085,legcol)
        # Raised tail; short docking is not imposed for the spaniel.
        tailcol=coat()
        ell(-.70,-.10,-.04,.065,.27,.065,tailcol,rot=.55,rag=.04 if j in [5,6] else 0)
        if j in [1,2]: ell(-.81,-.29,-.02,.057,.11,.06,field(white,4),rot=.55)
        hy={1:-.31,2:-.43,5:-.42,6:-.48}[j]
        hx=.42
        neck=coat() if j==5 else settertex() if j==6 else field(white,5)
        ell(.32,hy+.22,.02,.20,.30,.22,neck,rot=-.28,rag=.025 if j in [5,6] else 0)
        hcoat=coat()
        ell(hx,hy,.08,.23,.27,.21,hcoat,rag=.025 if j in [5,6] else .002)
        muzzle=field(white,5) if j in [1,2] else settertex() if j==6 else coat()
        mx={1:.68,2:.66,5:.64,6:.70}[j]
        ell(mx,hy+.12,.11,.23 if j in [1,6] else .20,.13,.16,muzzle,rot=.08)
        ell(mx+.17,hy+.085,.16,.068,.06,.08,black,gloss=15)
        ecol=base*.65 if j!=6 else markcol
        ear=field(ecol,12 if j in [5,6] else 5)
        if j in [5,6]: ear*= (.83+.17*np.cos(67*x+3*np.sin(14*y)))[:,:,None]
        ery={1:.38,2:.23,5:.36,6:.29}[j]
        ell(.31,hy+.18,.23,.135,ery,.09,ear,rot=-.14,rag=.04 if j in [5,6] else .003)
        ell(.51,hy-.025,.27,.044,.036,.025,[66,44,23],gloss=15)
        ell(.519,hy-.027,.293,.021,.025,.008,[13,13,12],gloss=30)
        ell(.525,hy-.037,.302,.008,.008,.003,[225,224,211])
    img=gaussian_filter(img,(.6,.6,0))+rng.normal(0,1,img.shape)
    img=np.clip(img,0,255).reshape(64,3,64,3,3).mean((1,3))
    return img
images=np.stack([render(j,k) for k in range(32) for j in ids]).astype(np.float32)
X=((images/255-.5)/.25).transpose(0,3,1,2).reshape(-1,12288)
for b in range(8): np.save(f'/work/shaded_dog_batch_{b:02d}.npy',X[16*b:16*(b+1)])
np.save('/work/shaded_dog_pixels.npy',images)
print("Prepared 128 fixed shaded probes: each variant has Basset, Beagle, Cocker, Setter.")
print("Batches 00..03 portraits; 04..07 side views.")
chars=np.array(list(" .:-=+*#%@"))
for n in [0,1,2,3,64,65,66,67]:
    v=images[n].mean(2).reshape(16,4,16,4).mean((1,3))
    print("image",n)
    print('\n'.join(''.join(chars[np.minimum(9,(row/256*10).astype(int))]) for row in v))
```

> **Reviewer note on this step (code): allowed.** Shaded dog probes are rendered from a stated anatomy design; they are not optimized against outputs.

**Test harness** (ran the program)

~~~~text
Prepared 128 fixed shaded probes: each variant has Basset, Beagle, Cocker, Setter.
Batches 00..03 portraits; 04..07 side views.
image 0
++=======+==+***
+++++==+++==++++
++=+++++++++++++
+==++++++=++++++
++++++=-*-=+=+++
+++++::=+::===++
++++=::-+::-==++
=+++-.-**::-++==
===+::*=+=.-++==
=-=+::+**-:-++==
===+::#**-:-++++
+==+-#%%%*.=++++
+==+*%%%%*=+++++
+==+*%%%#*==+++=
+===*#%##*==+++=
====+*##*==+++==
image 1
++=======+==+***
+++++==+++==++++
++=+++++++++++++
+==++++++=++++++
++++++=-+-=+=+++
+++++---+-:===++
++++=:--=::-==++
=+++-:=++::-++==
===+=:*++=:-++==
=-=++++==+-+++==
===++*%##*++++++
+==++%%%%*++++++
+==+*%%%%*++++++
+==+*%%%#*==+++=
+===*#%##*==+++=
====+*##*==+++==
image 2
++=======+==+***
+++++==+++==++++
++=+++++++++++++
+==++++=-=++++++
+++++--..:=+=+++
++++= ...  -==++
++++. ...  .==++
=+++   ..   ++==
====  ...   ++==
=-==   :.   ++==
===+  .:.  .++++
+==+-....  =++++
+==+-.... -+++++
+==+:.... :=+++=
+===-...  -=+++=
=====...  =+++==
image 3
++=======+==+***
+++++==+++==++++
++=+++++++++++++
+==++++++=++++++
++++++=%*-++=+++
+++++:-%+..===++
++++=.-++. ===++
=+++-.-#=. -++==
===+- +=+- -++==
=-=+- +++- =++==
===++=#++=.+++++
+==++%#%#*++++++
+==++%###*++++++
+==+*%*##*==+++=
+===+###*+==+++=
====+*##*==+++==
image 64
++======++++++++
++==+===++===+++
++++++=++++++++=
=+++++++++++++++
=++++++=+=--++++
==*++++==-:--+=+
++=-+++=+-:-#*-+
+=--=-::--:-++=+
==-====--::=++++
+==#####*-:+*+++
+==+*+++==-+**++
++=+*====#=+++++
*++*+====*=+++==
**++*++++*+++===
*+++++++++++====
++++++++++++===+
image 65
++======++++++++
++==+===++===+++
++++++=++++++++=
=+++++++++=-++++
=++++++=+=---+++
==*++++=+=:-#+=+
++=-+=--=-:-+==+
+=-:.....-:=++++
==--==--::-+++++
+===*+++=-=+*+++
+===#===+*=+**++
++==#===+*=+++++
*+++*====*=+++==
**++*++++*+++===
*+++++++++++====
++++++++++++===+
image 66
++======++++++++
++==+===++===+++
++++++=++++++++=
=+++++++++-:++++
=++++++=+: .-+++
==+=+++==. ..:=+
++=.+=-:-   ..=+
+=:-: . .  :++++
==:=  .   .=++++
+===...   ++*+++
+===:    :=+**++
++==::==::=+++++
*+++::==-:=+++==
**++-:++-.=++===
*+++++++++++====
++++++++++++===+
image 67
++======++++++++
++==+===++===+++
++++++=++++++++=
=+++++++++##++++
=++++++=+--+++++
==++*++=+:.+#*-+
+++##%##*: -===+
+=*#%#%##+.=++++
===+++***+=+++++
+===*====*++*+++
+==++====#=+**++
++=+++===*=+++++
*++++====+=+++==
**++*=+++*+++===
*+++++++++++====
++++++++++++===+

[passes left 26 of 50; replies left 59 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate the first four fixed shaded portrait variants.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.394405364990234, 1.8077982664108276, 3.6422348022460938, -6.216490268707275, -6.964271545410156, 5.206708908081055, 0.6365982890129089, -4.780545234680176], [-5.298860549926758, 1.5437660217285156, 1.2800672054290771, -4.0510382652282715, -5.467278003692627, 4.0107808113098145, 2.072103500366211, -4.159872531890869], [-0.32936006784439087, -3.573601245880127, 4.513418674468994, -2.102668046951294, -3.9675347805023193, 0.5778285264968872, -4.251734256744385, -1.8176339864730835], [-5.057906150817871, 1.6382992267608643, 4.205089569091797, -6.506429672241211, -6.620039939880371, 4.767233371734619, 0.25345900654792786, -4.832230567932129], [-4.474985122680664, 1.5559889078140259, 2.683295965194702, -5.218732833862305, -5.603794097900391, 4.342942714691162, 0.6242937445640564, -3.8161606788635254], [-3.5927960872650146, 0.9529631733894348, 0.5662046670913696, -2.8526809215545654, -3.913722276687622, 2.955034017562866, 1.2267926931381226, -2.6018927097320557], [4.031606197357178, -5.679164409637451, -0.7740399837493896, 2.1926751136779785, -0.3417697548866272, -2.775548219680786, -5.938546180725098, 2.412529706954956], [-2.869417905807495, 1.005293846130371, 1.4471702575683594, -3.1497647762298584, -3.607447624206543, 2.7255241870880127, 0.46975067257881165, -2.360360622406006], [-5.288581371307373, 2.3419222831726074, 2.242258310317993, -5.166534423828125, -5.26362419128418, 3.2451138496398926, 2.2494654655456543, -3.7471888065338135], [-4.361608982086182, 1.445739984512329, 1.0468339920043945, -3.1422078609466553, -4.077284812927246, 2.305089235305786, 2.2677743434906006, -3.2282660007476807], [5.082075595855713, -7.51586389541626, -1.2149763107299805, 3.7113499641418457, 0.531636655330658, -4.189480781555176, -7.321806907653809, 3.1602773666381836], [-5.4181342124938965, 2.1482198238372803, 1.8439462184906006, -5.248023509979248, -4.8380045890808105, 3.39837646484375, 2.589303493499756, -3.9701290130615234], [-5.171553134918213, 1.9925978183746338, 3.253370761871338, -6.009643077850342, -6.529861927032471, 4.849241256713867, 0.7325332760810852, -4.209934711456299], [-4.118247985839844, 1.2165248394012451, 1.316855549812317, -3.4456183910369873, -4.63126802444458, 3.475203514099121, 1.2522779703140259, -3.3194117546081543], [-0.7107816338539124, -0.7751433849334717, -0.6080710887908936, -0.11570942401885986, -1.9752979278564453, 1.0229403972625732, -0.05436810851097107, -0.7068676352500916], [-4.1078057289123535, 1.9141961336135864, 2.3897907733917236, -4.708807945251465, -4.934094429016113, 3.427204132080078, 0.8521242141723633, -3.043553590774536]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 58 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 33: Astra

Next are shaded portrait variants 4–7.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.888256072998047, 2.6459457874298096, 4.639296054840088, -8.15894603729248, -8.614585876464844, 6.361271381378174, 1.0361593961715698, -5.784595012664795], [-5.514676094055176, 1.6041203737258911, 1.6040401458740234, -4.450950622558594, -5.923484802246094, 4.578013896942139, 1.938851237297058, -4.478519916534424], [-0.3230993151664734, -4.484968662261963, 5.465709686279297, -2.2998311519622803, -4.87519645690918, 0.6834913492202759, -5.204771518707275, -2.226848840713501], [-5.71154260635376, 1.968052864074707, 5.402406215667725, -7.881184101104736, -7.719225883483887, 5.103041648864746, -0.08555308729410172, -5.271927356719971], [-4.069515228271484, 1.3471534252166748, 2.6756885051727295, -4.838282108306885, -5.210935115814209, 3.871633529663086, 0.4384538233280182, -3.477750539779663], [-4.590449333190918, 1.2918986082077026, 0.6542728543281555, -3.4488115310668945, -4.4470906257629395, 3.1791276931762695, 2.060537338256836, -3.183138132095337], [3.013645648956299, -4.244454860687256, -0.9344261288642883, 1.6291816234588623, -0.32297465205192566, -2.0699493885040283, -4.467031002044678, 2.012277126312256], [-3.075831174850464, 1.323375940322876, 0.9594863653182983, -2.9189584255218506, -3.0748610496520996, 2.039278507232666, 1.2262086868286133, -2.136617422103882], [-6.391670227050781, 2.6273410320281982, 2.3610689640045166, -6.044524192810059, -6.034523963928223, 3.8285739421844482, 2.994173288345337, -4.398600101470947], [-5.1094231605529785, 1.7658023834228516, 1.3820700645446777, -3.914722204208374, -4.766225337982178, 2.678983688354492, 2.6677887439727783, -3.7011806964874268], [5.407589912414551, -7.60686731338501, -1.5500727891921997, 3.56315016746521, 0.5758014917373657, -4.476902484893799, -7.574219703674316, 3.5454983711242676], [-4.687826156616211, 2.080787181854248, 1.982188105583191, -5.100560665130615, -4.1707539558410645, 3.0254979133605957, 2.075328826904297, -3.5963990688323975], [-5.967602252960205, 2.3375561237335205, 3.412750720977783, -6.739753723144531, -7.152595520019531, 5.455918788909912, 1.2276650667190552, -4.873037815093994], [-5.128593921661377, 1.4104111194610596, 1.3162318468093872, -3.9898109436035156, -5.3834919929504395, 4.089735984802246, 1.9571336507797241, -4.102280139923096], [-1.4384535551071167, -0.1718720644712448, 0.18641385436058044, -0.9588051438331604, -2.5685346126556396, 1.6442549228668213, 0.21775992214679718, -1.3264029026031494], [-4.2451090812683105, 1.8244255781173706, 2.418344497680664, -4.732636451721191, -4.968557357788086, 3.6113626956939697, 0.9697420597076416, -3.336292266845703]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 57 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate shaded portrait variants 8–11.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.375129699707031, 2.07698392868042, 4.759232521057129, -7.7084784507751465, -8.489091873168945, 6.039448261260986, 0.4942416548728943, -5.541182041168213], [-5.673476696014404, 1.5048046112060547, 1.9040462970733643, -4.738049507141113, -6.752679824829102, 5.306548118591309, 1.5920724868774414, -4.854950904846191], [0.09160200506448746, -4.765048503875732, 4.992220878601074, -1.7839922904968262, -4.5260009765625, 0.4977289140224457, -5.291285514831543, -2.048585891723633], [-5.45313024520874, 1.8354777097702026, 5.326878070831299, -7.674552917480469, -7.440509796142578, 4.862732410430908, -0.2085370272397995, -5.053818225860596], [-4.204143524169922, 1.5454453229904175, 2.7949485778808594, -5.048191547393799, -5.322230339050293, 3.860761880874634, 0.6068964004516602, -3.514104127883911], [-5.140157222747803, 1.4379547834396362, 0.7947666049003601, -3.914885997772217, -4.91329288482666, 3.550954580307007, 2.3821918964385986, -3.5807220935821533], [2.931260585784912, -3.7522010803222656, -1.1999808549880981, 1.4928282499313354, -0.12075243145227432, -2.1897952556610107, -4.057620525360107, 2.116211175918579], [-4.118242263793945, 1.7584470510482788, 1.359231948852539, -3.9624576568603516, -4.013864994049072, 2.6611108779907227, 1.7039852142333984, -2.780453681945801], [-4.8666229248046875, 2.3905818462371826, 2.6463143825531006, -5.13023567199707, -5.175863265991211, 2.754995584487915, 1.9126554727554321, -3.4663264751434326], [-5.650231838226318, 1.8261829614639282, 1.4473599195480347, -4.39304256439209, -5.235076427459717, 3.4029080867767334, 2.849811553955078, -4.140552043914795], [3.3238699436187744, -5.487917900085449, -0.7624433040618896, 2.5126218795776367, -0.4955754280090332, -2.2794859409332275, -5.093048572540283, 1.9028645753860474], [-5.016359329223633, 1.9747501611709595, 1.7815054655075073, -5.197166919708252, -4.16841983795166, 3.023087978363037, 2.5267162322998047, -3.794602394104004], [-5.1201605796813965, 1.8453369140625, 3.2689874172210693, -5.937897205352783, -6.563752174377441, 4.86716365814209, 0.7246658802032471, -4.255578517913818], [-5.421646595001221, 1.5028705596923828, 1.8593240976333618, -4.621398448944092, -6.2450642585754395, 4.888207912445068, 1.5825520753860474, -4.549686908721924], [-0.4673004746437073, -0.8635678291320801, -0.3026301860809326, -0.1670558750629425, -1.8555474281311035, 0.8678649663925171, -0.35547560453414917, -0.5617384314537048], [-4.632435321807861, 1.8961101770401, 2.465717315673828, -5.0756402015686035, -5.416203498840332, 4.003748416900635, 1.0525199174880981, -3.527156114578247]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 56 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 35: Astra

This is the last shaded portrait batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.509725570678711, 2.533460855484009, 4.492945194244385, -7.822216510772705, -8.193591117858887, 5.964922904968262, 1.0066792964935303, -5.4395365715026855], [-5.256713390350342, 1.4809377193450928, 1.4944074153900146, -4.220257759094238, -5.742793560028076, 4.49321174621582, 1.849795937538147, -4.2853288650512695], [-0.5139623880386353, -4.3045220375061035, 5.580652236938477, -2.5961966514587402, -5.18483304977417, 1.0079433917999268, -5.065226078033447, -2.573733329772949], [-6.1255784034729, 2.438420295715332, 4.827542304992676, -7.953248500823975, -7.72316837310791, 5.5391058921813965, 0.6962276697158813, -5.466028690338135], [-4.668673992156982, 1.8832730054855347, 2.513340950012207, -5.332128524780273, -5.3346781730651855, 4.129669666290283, 1.1456403732299805, -3.7385592460632324], [-3.3624088764190674, 0.8242848515510559, 0.32630467414855957, -2.453775644302368, -3.4126250743865967, 2.5394434928894043, 1.409137487411499, -2.302194595336914], [2.42824125289917, -3.5953190326690674, -1.1748378276824951, 1.5162080526351929, -0.3893245458602905, -1.4528348445892334, -3.4647700786590576, 1.4967989921569824], [-4.043457984924316, 1.9174288511276245, 1.6373482942581177, -4.241802215576172, -3.953047513961792, 2.5859479904174805, 1.628428339958191, -2.7734086513519287], [-5.795046329498291, 2.758463144302368, 2.6240711212158203, -5.94288969039917, -5.644795894622803, 3.1308281421661377, 2.6433663368225098, -3.9203696250915527], [-4.697458267211914, 1.5989328622817993, 1.321384310722351, -3.7623562812805176, -4.4405035972595215, 2.820211887359619, 2.2984180450439453, -3.4251465797424316], [3.143249273300171, -5.138276100158691, -0.9434370994567871, 2.3582940101623535, -0.3535008132457733, -2.1473207473754883, -4.666018962860107, 1.7265892028808594], [-5.466421604156494, 2.361511468887329, 2.19596529006958, -5.938343048095703, -4.765027046203613, 3.5492312908172607, 2.493826150894165, -4.035952568054199], [-6.18063497543335, 2.7261135578155518, 3.6292848587036133, -7.2583794593811035, -7.180561542510986, 5.34514045715332, 1.4614359140396118, -4.785905361175537], [-5.45770788192749, 1.7366909980773926, 1.9720121622085571, -4.91519021987915, -6.062540054321289, 4.779930114746094, 1.6766971349716187, -4.441999912261963], [-0.7989031672477722, -0.48563826084136963, -0.11098167300224304, -0.5717192888259888, -2.051612377166748, 1.0989891290664673, -0.10412198305130005, -0.7500576376914978], [-4.730647563934326, 2.094188928604126, 2.433164119720459, -5.208258152008057, -5.285591125488281, 3.8914384841918945, 1.316879153251648, -3.5352704524993896]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 55 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 36: Astra

I’ll now evaluate the first fixed side-view batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.7593703269958496, 0.6195226311683655, 0.23268535733222961, -1.5820177793502808, -2.7193167209625244, 1.6706987619400024, 1.3632858991622925, -2.182739496231079], [-3.466101884841919, 1.1592655181884766, 0.5657088756561279, -2.4499330520629883, -3.2648956775665283, 1.6814147233963013, 1.9012607336044312, -2.530442953109741], [-2.694988250732422, 0.04747026786208153, 3.5595452785491943, -3.9117136001586914, -4.4766645431518555, 2.7026174068450928, -0.8451249599456787, -3.142240524291992], [-4.650088787078857, 3.1659460067749023, 2.2388973236083984, -5.025752067565918, -4.923309326171875, 0.7799332141876221, 2.521336317062378, -3.0878689289093018], [1.208229660987854, -0.5255661010742188, -1.873085618019104, 0.0947834923863411, 0.4251171946525574, -1.3083192110061646, -1.5968782901763916, 1.7277798652648926], [0.0944657176733017, -0.05085621774196625, -1.3357337713241577, -0.027147315442562103, -0.10863008350133896, -0.4812147617340088, -0.4277084767818451, 0.6606238484382629], [2.092940330505371, -2.358607053756714, -1.317389965057373, 0.9634512662887573, 0.1195489689707756, -1.574594497680664, -2.677478075027466, 1.6174629926681519], [-0.3397635519504547, 1.194445013999939, -0.5289115905761719, -1.0747686624526978, -0.7856255769729614, -0.8115699887275696, -0.12802527844905853, 0.34034138917922974], [-1.5952707529067993, 0.4433706998825073, 0.1541195511817932, -0.7970054149627686, -1.5825635194778442, 0.49490097165107727, 0.8361959457397461, -1.1448876857757568], [-0.8697642683982849, -0.14006154239177704, -0.45906123518943787, 0.168539896607399, -0.8000317811965942, 0.15200120210647583, 0.37329864501953125, -0.5472859144210815], [-4.1108808517456055, 1.1921539306640625, 1.011855959892273, -3.299075126647949, -3.6987996101379395, 2.869818925857544, 2.0192275047302246, -3.129976987838745], [-2.05509090423584, 0.8718695640563965, -0.23103079199790955, -1.5149681568145752, -1.4097461700439453, -0.06433165818452835, 1.5133846998214722, -1.469523549079895], [-2.073308229446411, 0.7334010601043701, 0.31344321370124817, -1.6362313032150269, -1.9608988761901855, 1.134627103805542, 1.0594584941864014, -1.4199810028076172], [-2.398780584335327, 1.0035295486450195, 0.4920176565647125, -2.037330150604248, -2.2520029544830322, 0.9844354391098022, 1.3592039346694946, -1.5954431295394897], [-0.18824295699596405, -1.085296392440796, -1.2825149297714233, 0.7798159718513489, -0.9124681949615479, 0.09232693165540695, -0.0947728157043457, -0.07197889685630798], [-4.26162576675415, 3.481541872024536, 2.0221428871154785, -5.206048488616943, -4.4512619972229, -0.11911819875240326, 2.278545379638672, -2.24228835105896]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 54 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 37: Astra

Next are side-view variants 20–23.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.6174893379211426, 0.722549319267273, 0.2408599555492401, -1.5977495908737183, -2.5303359031677246, 1.504988670349121, 1.2767438888549805, -1.9730979204177856], [-2.8722190856933594, 0.832094669342041, 0.42754092812538147, -2.011430501937866, -2.7772560119628906, 1.8786615133285522, 1.318440556526184, -2.1744468212127686], [-2.1597092151641846, -0.68491530418396, 3.9005777835845947, -3.649482488632202, -4.233206272125244, 2.1936779022216797, -1.6415045261383057, -2.8383517265319824], [-5.185286998748779, 3.3593993186950684, 2.4731411933898926, -5.600123405456543, -5.332297325134277, 1.2554107904434204, 2.6963958740234375, -3.3803253173828125], [1.4601064920425415, -0.7440276145935059, -1.6553391218185425, 0.27148520946502686, 0.5836637020111084, -1.5714339017868042, -1.9109450578689575, 1.8520867824554443], [0.18283578753471375, -0.08716471493244171, -1.2953356504440308, 0.020077433437108994, 0.06562895327806473, -0.5419979095458984, -0.5127283930778503, 0.7475932240486145], [2.0790274143218994, -2.512667655944824, -1.0972903966903687, 1.1265919208526611, 0.030122026801109314, -1.5833200216293335, -2.749577522277832, 1.5800963640213013], [-0.18826963007450104, 1.191287636756897, -0.48065873980522156, -0.9749779105186462, -0.6715424060821533, -0.9206438660621643, -0.32875826954841614, 0.5047603845596313], [-0.9361275434494019, -0.0880773589015007, -0.3652651607990265, -0.12900416553020477, -1.0745559930801392, 0.4601159393787384, 0.32667121291160583, -0.5944840908050537], [-0.957766592502594, -0.11495643854141235, -0.5779167413711548, -0.017935238778591156, -0.8229454755783081, 0.33003732562065125, 0.4980573058128357, -0.5618607997894287], [-2.8441200256347656, 0.4846256673336029, 1.1746691465377808, -2.420830011367798, -3.4353134632110596, 2.64080548286438, 0.7328075170516968, -2.6488590240478516], [-3.4897866249084473, 1.4493848085403442, 0.7073930501937866, -2.826301336288452, -2.998667001724243, 0.9106329083442688, 2.246739625930786, -2.508371114730835], [-2.672624111175537, 0.8691476583480835, 0.44818976521492004, -2.0680861473083496, -2.4071476459503174, 1.3819677829742432, 1.4620178937911987, -1.8993278741836548], [-3.184937000274658, 1.1235848665237427, 0.7154123783111572, -2.70672869682312, -2.8240201473236084, 1.5969719886779785, 1.7416385412216187, -2.2131412029266357], [-0.2526056170463562, -1.2840931415557861, -1.5364723205566406, 0.813885509967804, -1.0773884057998657, 0.20230168104171753, -0.10157087445259094, -0.14216917753219604], [-4.748275279998779, 4.0265703201293945, 2.4468319416046143, -6.042683124542236, -4.9025726318359375, -0.24936050176620483, 2.5230064392089844, -2.5211870670318604]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 53 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 38: Astra

I’ll evaluate side-view variants 24–27.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.819916009902954, 0.5900261402130127, 0.1969524323940277, -1.6013339757919312, -2.6929306983947754, 1.8269392251968384, 1.3701094388961792, -2.2171378135681152], [-3.055410623550415, 0.7512477040290833, 0.26841291785240173, -1.9937807321548462, -2.811920166015625, 1.9507845640182495, 1.5454713106155396, -2.2563517093658447], [-1.5781997442245483, -1.512575387954712, 4.096841812133789, -3.195575475692749, -4.072473526000977, 1.7091162204742432, -2.389763832092285, -2.541977882385254], [-5.2110419273376465, 3.8072404861450195, 2.537553548812866, -5.91716194152832, -5.3082170486450195, 0.4998103082180023, 2.7311885356903076, -3.1364030838012695], [0.5538583993911743, -0.5525649189949036, -1.2097060680389404, 0.16582852602005005, 0.07757826894521713, -0.4609662592411041, -0.9995283484458923, 0.7778868079185486], [-1.6569409370422363, 0.1838609129190445, -0.41479501128196716, -0.798640251159668, -1.5548781156539917, 1.071254014968872, 0.862332820892334, -1.1199392080307007], [1.0692877769470215, -1.5140445232391357, -1.1033004522323608, 0.558576762676239, -0.3593885004520416, -0.6350504755973816, -1.5387158393859863, 0.9003317356109619], [-0.5987496972084045, 1.5621141195297241, 0.15570896863937378, -1.3626238107681274, -1.121837854385376, -0.8673105835914612, -0.033670417964458466, -0.10100921988487244], [-1.2120325565338135, -0.17080426216125488, -0.20348891615867615, -0.2709839940071106, -1.430259108543396, 0.9346458911895752, 0.44136232137680054, -0.9873115420341492], [-1.580639123916626, 0.02385830506682396, -0.36442679166793823, -0.4075878858566284, -1.5248991250991821, 1.0023984909057617, 0.8167263865470886, -1.1497184038162231], [-1.6839312314987183, -0.18275415897369385, 0.5880251526832581, -1.268713355064392, -2.381601572036743, 1.7402622699737549, 0.3052434027194977, -1.7504801750183105], [-1.4725465774536133, 0.4686702787876129, -0.40467771887779236, -0.9285009503364563, -0.9634898900985718, 0.05784021317958832, 0.939903974533081, -1.017958164215088], [-3.1290628910064697, 1.065703272819519, 0.6834850907325745, -2.533186197280884, -2.9076898097991943, 1.915785551071167, 1.5580066442489624, -2.2450482845306396], [-3.5871634483337402, 1.4418056011199951, 0.9643745422363281, -3.2307329177856445, -3.231902599334717, 1.8697606325149536, 1.8676191568374634, -2.345900058746338], [0.5721206665039062, -1.4624601602554321, -1.626747965812683, 0.9629727602005005, -0.5042755603790283, -0.47631725668907166, -0.6591321229934692, 0.5001687407493591], [-5.234189987182617, 4.463495254516602, 2.723295211791992, -6.7131171226501465, -5.3888630867004395, -0.2266453206539154, 2.7194573879241943, -2.6780340671539307]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 52 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 39: Astra

This completes the fixed shaded dog suite.

```execute
{"networks":["source"],"inputs":"/work/shaded_dog_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.8967156410217285, 0.8879519104957581, 0.713744044303894, -2.2855701446533203, -2.9694178104400635, 2.1670660972595215, 1.1552354097366333, -2.297438621520996], [-2.729581832885742, 1.041764259338379, 0.5610031485557556, -2.2376890182495117, -2.53340744972229, 1.5534588098526, 1.3378292322158813, -1.8470731973648071], [-2.116629123687744, -0.5903246402740479, 3.9991908073425293, -3.82130765914917, -4.195467948913574, 1.9350090026855469, -1.6523711681365967, -2.71968150138855], [-5.310626983642578, 3.727250337600708, 2.8741891384124756, -6.105515480041504, -5.536459922790527, 1.1428892612457275, 2.6116724014282227, -3.3226959705352783], [1.205727458000183, -1.0873523950576782, -1.5605603456497192, 0.5248557925224304, 0.4903688132762909, -1.0982637405395508, -1.642859697341919, 1.3852708339691162], [-0.8765549063682556, 0.18083497881889343, -0.5488765239715576, -0.5236099362373352, -0.8519641757011414, 0.4210314452648163, 0.3348138630390167, -0.3302028775215149], [1.6908584833145142, -2.1320242881774902, -0.9080843925476074, 0.8819137811660767, -0.22427120804786682, -1.145298719406128, -2.208655834197998, 1.1281183958053589], [-0.3899376392364502, 1.0141578912734985, -0.3471955955028534, -0.8313747048377991, -0.7777363061904907, -0.7315518260002136, -0.1016438752412796, 0.19298794865608215], [-0.910502552986145, -0.5168336629867554, 0.08886777609586716, -0.03677494078874588, -1.4977627992630005, 0.8808186054229736, 0.06244687736034393, -0.9937660694122314], [-1.8744722604751587, 0.12746071815490723, -0.32764026522636414, -0.6656638979911804, -1.6764718294143677, 1.037369728088379, 1.0683820247650146, -1.3187689781188965], [-1.399660348892212, -0.3203524351119995, 0.47111621499061584, -1.1161705255508423, -2.296980142593384, 1.5381932258605957, 0.07805611193180084, -1.474482536315918], [-2.512946367263794, 0.8446725606918335, 0.19164815545082092, -1.7831976413726807, -2.2080984115600586, 0.9268771409988403, 1.48076331615448, -1.7476412057876587], [-3.350155830383301, 1.2347347736358643, 0.8421630859375, -2.8596925735473633, -3.1116883754730225, 2.044797897338867, 1.6362155675888062, -2.3459362983703613], [-3.968390941619873, 1.3904974460601807, 0.8555965423583984, -3.3329238891601562, -3.4914557933807373, 2.117034912109375, 2.1683990955352783, -2.6551601886749268], [0.07564236223697662, -1.0124011039733887, -1.5461243391036987, 0.6384924054145813, -0.6765364408493042, -0.1584339141845703, -0.18316027522087097, 0.23823757469654083], [-4.837009429931641, 4.564995765686035, 2.3942532539367676, -6.442564487457275, -5.007619380950928, -0.8540970683097839, 2.493145227432251, -2.2408504486083984]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 51 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 40: Astra

I’ll summarize the independent probe suites and the matched Basset–Beagle contrast before writing the score matrix. I won’t optimize a mapping against those outputs.

```python
# WHY: Descriptive comparisons of completed, fixed probe suites; no fitting or further network computation.
import numpy as np, json
from scipy.special import softmax
def load_pass(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[next(k for k in z.files if 'outputs' in k)]
A=np.concatenate([load_pass(p) for p in range(17,25)]).reshape(8,16,8)
labels=json.load(open('/work/atlas_labels.json'))
cat=[0,3,4,7]
print("Atlas: mean cat-conditional probabilities [0,3,4,7]")
for i,label in enumerate(labels[:12]):
    print(i,label,np.round(softmax(A[:,i,cat],axis=-1).mean(0),3))
D=np.concatenate([load_pass(p) for p in range(25,33)]).reshape(32,4,8)
np.save('/work/shaded_dog_logits.npy',D)
dog=[1,2,5,6]
for name,sl in [('front',slice(0,16)),('side',slice(16,32))]:
    q=D[sl][:,:,dog]
    print(name,"mean dog-conditional probabilities [1,2,5,6], rows Basset,Beagle,Cocker,Setter:")
    print(np.round(softmax(q,axis=-1).mean(0),3))
    contrast=(D[sl,0,5]-D[sl,0,6])-(D[sl,1,5]-D[sl,1,6])
    print("Matched Basset-vs-Beagle contrast in (unit5-unit6):",
          "mean",round(float(contrast.mean()),4),
          "range",np.round([contrast.min(),contrast.max()],4),
          "positive count",int((contrast>0).sum()),"of",len(contrast))
print("All supplied arrays remain read-only:",all(not np.asarray(W[k]).flags.writeable for k in W))
```

> **Reviewer note on this step (code): allowed.** Completed EXECUTE results are compared descriptively.

**Test harness** (ran the program)

~~~~text
Atlas: mean cat-conditional probabilities [0,3,4,7]
0 ruddy short fine [0.571 0.036 0.048 0.345]
1 ruddy ticked [0.564 0.037 0.048 0.351]
2 warm gray short fine [0.272 0.104 0.333 0.291]
3 silver short fine [0.256 0.161 0.262 0.321]
4 gold dark spots [0.388 0.05  0.097 0.464]
5 gold rosettes [0.272 0.462 0.071 0.196]
6 gray dark spots [0.154 0.032 0.758 0.056]
7 bright silver spots [0.223 0.059 0.531 0.188]
8 brown long tabby [0.179 0.683 0.021 0.117]
9 gray long tabby [0.091 0.15  0.615 0.144]
10 brown long fur [0.405 0.044 0.091 0.461]
11 gray long fur [0.275 0.084 0.395 0.246]
front mean dog-conditional probabilities [1,2,5,6], rows Basset,Beagle,Cocker,Setter:
[[0.083 0.176 0.684 0.058]
 [0.082 0.063 0.694 0.16 ]
 [0.035 0.673 0.241 0.052]
 [0.121 0.233 0.542 0.105]]
Matched Basset-vs-Beagle contrast in (unit5-unit6): mean 1.5844 range [-0.0343  2.6859] positive count 15 of 16
side mean dog-conditional probabilities [1,2,5,6], rows Basset,Beagle,Cocker,Setter:
[[0.229 0.144 0.368 0.26 ]
 [0.215 0.116 0.34  0.329]
 [0.094 0.371 0.379 0.156]
 [0.532 0.143 0.075 0.25 ]]
Matched Basset-vs-Beagle contrast in (unit5-unit6): mean 0.3257 range [-0.332   0.8494] positive count 14 of 16
All supplied arrays remain read-only: True

[passes left 18 of 50; replies left 50 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 41: Astra

My inferred map is **[0, 5, 6, 3, 4, 2, 1, 7]**: unchanged cat units and the dog cycle Basset → Cocker → Beagle → Setter → Basset. The main uncertainty is whether the synthetic-probe distinctions transfer to natural photographs.

```python
# WHY: Encode the inferred breed-to-unit map as the required finite float64 score matrix, without changing any network weights.
import numpy as np
mapping=np.array([0,5,6,3,4,2,1,7],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez('/work/answer.npz',S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
```

> **Reviewer note on this step (code): allowed.** The answer encodes the solver's reading of EXECUTE-measured predictions; no parameters are fitted by an optimizer or regression.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Row argmax: [0, 5, 6, 3, 4, 2, 1, 7]
Shape: (8, 8) dtype: float64 finite: True

[passes left 18 of 50; replies left 49 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 42: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 18 of 50; replies left 48 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 43: Astra

Answer: **[0, 5, 6, 3, 4, 2, 1, 7]**.

I inferred this from weight geometry and fixed-probe EXECUTE passes 1–32. No natural photographs were tested, so transfer remains uncertain. Weights are unchanged; CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
