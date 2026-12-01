# Conversation of Astra 6.2: Name every output when some names are given: 3 of 12 outputs named, case 05

| | |
|---|---|
| Task | [Name every output when some names are given](../../../../README.md) |
| Model | Astra 6.2 (`gpt-6.2-astra`), reasoning effort max |
| Connection | Codex command-line client, the same connection as the main evaluation |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 29 |
| Test runs used | 0 of 50 |
| Model time | 29.4 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** The solver used no EXECUTE passes, and every block computes only on weights: backprojections, Gram kernels, and weight-only least squares. No forward pass on a concrete input and no fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra 6.2

I'll start with the similarities between the output rows, and look for conventions in the scales of the folded convolution weights. I plan to use weight-space evidence, without fitting anything to probe outputs.

```python
# WHY: Measure layer scales and the Gram matrices of class-specific weight directions in the head.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
for k in W:
 a=W[k]
 print(k,a.shape, np.round(np.percentile(a,[0,5,25,50,75,95,100]),3))
def cos(a):
 a=a/np.maximum(1e-9,np.linalg.norm(a,axis=1,keepdims=True))
 return a@a.T
w=W['fc2_w']
print('fc2 row norm',np.linalg.norm(w,axis=1))
print(cos(w-w.mean(0)))
v=(w-w.mean(0))@W['fc1_w']
print('linear combined')
print(cos(v))
```


```python
# WHY: Measure layer scales and Gram matrices of class-specific weight directions in the head.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
for k in W:
 a=W[k]
 print(k,a.shape, np.round(np.percentile(a,[0,5,25,50,75,95,100]),3))
def cos(a):
 a=a/np.maximum(1e-9,np.linalg.norm(a,axis=1,keepdims=True))
 return a@a.T
w=W['fc2_w']
print('fc2 row norm',np.linalg.norm(w,axis=1))
print(cos(w-w.mean(0)))
v=(w-w.mean(0))@W['fc1_w']
print('linear combined')
print(cos(v))
```

> **Reviewer note on this step (code): allowed.** The harness did not run this block, and its content is weight-only statistics.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra 6.2

I'll start by measuring similarities between the output rows, including directions one layer back from the outputs.

```python
# WHY: Measure layer scales and Gram matrices of class-specific weight directions in the head.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
for k in W:
 a=W[k]
 print(k,a.shape, np.round(np.percentile(a,[0,5,25,50,75,95,100]),3))
def cos(a):
 a=a/np.maximum(1e-9,np.linalg.norm(a,axis=1,keepdims=True))
 return a@a.T
w=W['fc2_w']
print('fc2 row norm',np.linalg.norm(w,axis=1))
print(cos(w-w.mean(0)))
v=(w-w.mean(0))@W['fc1_w']
print('linear combined')
print(cos(v))
```

> **Reviewer note on this step (code): allowed.** It computes cosine similarities of weight rows and weight products only.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) [-1.02 -0.44 -0.14 -0.    0.15  0.46  0.95]
conv1_b (32,) [-0.58 -0.47 -0.14  0.07  0.13  0.45  0.67]
conv2_w (64, 32, 5, 3) [-0.16 -0.06 -0.03 -0.    0.02  0.05  0.22]
conv2_b (64,) [-2.08 -0.59  0.11  0.48  0.91  1.77  2.16]
conv3_w (96, 64, 3, 3) [-0.18 -0.07 -0.03 -0.    0.03  0.07  0.22]
conv3_b (96,) [-1.02 -0.53  0.    0.54  0.74  1.21  1.52]
conv4_w (96, 24, 3, 3) [-0.24 -0.09 -0.04 -0.    0.04  0.09  0.24]
conv4_b (96,) [-2.05 -1.68 -1.03 -0.23  0.71  1.48  1.89]
conv5_w (128, 96, 1, 7) [-0.08 -0.03 -0.01 -0.    0.01  0.03  0.09]
conv5_b (128,) [-1.41 -1.06 -0.55  0.05  0.65  1.17  1.71]
conv6_w (128, 128, 7, 1) [-0.1  -0.03 -0.01 -0.    0.01  0.03  0.11]
conv6_b (128,) [-1.32 -0.94 -0.35  0.08  0.49  1.44  2.52]
attn_q (128,) [-0.25 -0.03  0.02  0.04  0.06  0.09  0.13]
fc1_w (128, 128) [-0.21 -0.1  -0.05 -0.    0.05  0.1   0.21]
fc1_b (128,) [-0.11 -0.08 -0.04  0.01  0.06  0.1   0.12]
fc2_w (12, 128) [-0.34 -0.14 -0.07 -0.01  0.04  0.09  0.16]
fc2_b (12,) [-0.1  -0.09 -0.06 -0.02  0.03  0.08  0.11]
names_onehot (12, 30) [0. 0. 0. 0. 0. 0. 1.]
known_units (12,) [-1.   -1.   -1.   -1.    0.75  9.9  11.  ]
fc2 row norm [0.79 0.67 0.92 0.98 1.03 0.96 0.79 0.72 0.68 0.77 0.87 0.74]
[[ 1.   -0.06 -0.36 -0.14 -0.16 -0.2   0.36 -0.06 -0.14  0.23 -0.16 -0.14]
 [-0.06  1.   -0.31 -0.01 -0.41 -0.19  0.16  0.19 -0.16 -0.01  0.18 -0.11]
 [-0.36 -0.31  1.    0.67 -0.21  0.1  -0.53  0.03  0.35 -0.41 -0.47 -0.04]
 [-0.14 -0.01  0.67  1.   -0.39 -0.05 -0.39  0.07  0.15 -0.24 -0.6  -0.16]
 [-0.16 -0.41 -0.21 -0.39  1.    0.11 -0.04 -0.31 -0.26  0.08  0.07  0.21]
 [-0.2  -0.19  0.1  -0.05  0.11  1.   -0.38 -0.4  -0.05 -0.21 -0.07  0.09]
 [ 0.36  0.16 -0.53 -0.39 -0.04 -0.38  1.    0.02 -0.14  0.23  0.23 -0.3 ]
 [-0.06  0.19  0.03  0.07 -0.31 -0.4   0.02  1.   -0.12 -0.3  -0.04  0.08]
 [-0.14 -0.16  0.35  0.15 -0.26 -0.05 -0.14 -0.12  1.   -0.1  -0.17 -0.22]
 [ 0.23 -0.01 -0.41 -0.24  0.08 -0.21  0.23 -0.3  -0.1   1.    0.21 -0.36]
 [-0.16  0.18 -0.47 -0.6   0.07 -0.07  0.23 -0.04 -0.17  0.21  1.   -0.14]
 [-0.14 -0.11 -0.04 -0.16  0.21  0.09 -0.3   0.08 -0.22 -0.36 -0.14  1.  ]]
linear combined
[[ 1.    0.1  -0.45 -0.13 -0.24 -0.47  0.67  0.05 -0.03  0.43 -0.16 -0.32]
 [ 0.1   1.   -0.35 -0.01 -0.58 -0.24  0.36  0.3  -0.24  0.08  0.33 -0.31]
 [-0.45 -0.35  1.    0.85 -0.28  0.13 -0.8   0.23  0.53 -0.57 -0.68  0.1 ]
 [-0.13 -0.01  0.85  1.   -0.55 -0.14 -0.57  0.35  0.38 -0.38 -0.77 -0.09]
 [-0.24 -0.58 -0.28 -0.55  1.    0.24 -0.06 -0.47 -0.36  0.13  0.21  0.5 ]
 [-0.47 -0.24  0.13 -0.14  0.24  1.   -0.53 -0.55 -0.06 -0.29  0.09  0.45]
 [ 0.67  0.36 -0.8  -0.57 -0.06 -0.53  1.    0.09 -0.24  0.5   0.43 -0.4 ]
 [ 0.05  0.3   0.23  0.35 -0.47 -0.55  0.09  1.   -0.01 -0.46 -0.21 -0.09]
 [-0.03 -0.24  0.53  0.38 -0.36 -0.06 -0.24 -0.01  1.   -0.15 -0.35 -0.33]
 [ 0.43  0.08 -0.57 -0.38  0.13 -0.29  0.5  -0.46 -0.15  1.    0.42 -0.57]
 [-0.16  0.33 -0.68 -0.77  0.21  0.09  0.43 -0.21 -0.35  0.42  1.   -0.24]
 [-0.32 -0.31  0.1  -0.09  0.5
... [122 more characters in messages.jsonl]
~~~~

### Step 3: Astra 6.2

I'll characterize the first-layer filters by color, luminance, and edge sensitivity. These are possible low-level cues to track in the class weight directions.

```python
# WHY: Summarize color and luminance structure of each conv1 kernel, distinguishing flat-color filters from spatial filters.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
k=W['conv1_w']; lum=k.sum(1); dc=k.sum((2,3))
print('id     sum RGB              sumLum     centeredLum norm     colorSp norm    rowSumsLum      colSumsLum   bias')
for i in range(len(k)):
 a=lum[i]
 ac=k[i]-k[i].mean((1,2),keepdims=True)
 print('%2d '%i,dc[i], '   %.2f    %.2f     %.2f'%(dc[i].sum(),np.linalg.norm(a-a.mean()),np.linalg.norm(ac-ac.mean(0))),a.sum(1),a.sum(0),W['conv1_b'][i].round(2))
```
 superseded?

> **Reviewer note on this step (code): allowed.** It summarizes conv1 kernels with no input involved.

**Test harness** (ran the program)

~~~~text
id     sum RGB              sumLum     centeredLum norm     colorSp norm    rowSumsLum      colSumsLum   bias
 0  [0.14 0.17 0.43]    0.74    3.32     1.97 [ 0.36 -0.24  0.63] [ 0.25 -0.31  0.31  0.19  0.3 ] 0.09
 1  [-1.01  0.73  0.9 ]    0.63    0.87     0.68 [-1.04  0.46  1.21] [ 0.51  0.06  0.09  0.1  -0.14] 0.43
 2  [-1.2  -0.26  1.82]    0.36    0.88     0.66 [-0.1   0.49 -0.03] [-0.04  0.68  0.12 -0.1  -0.31] 0.67
 3  [-0.54  1.1  -0.07]    0.49    1.11     0.78 [-0.04  0.54 -0.01] [-1.1  -0.03  0.08  0.79  0.75] 0.15
 4  [-1.21  0.31  0.02]    -0.88    0.54     0.32 [ 0.36 -0.5  -0.73] [-0.11 -0.33 -0.32 -0.08 -0.03] -0.03
 5  [ 0.83 -0.82  0.63]    0.64    2.94     2.50 [ 0.18 -1.57  2.02] [ 0.53 -0.79  2.11 -2.26  1.05] 0.11
 6  [ 0.24  0.11 -1.14]    -0.79    0.77     0.46 [-1.03  0.06  0.18] [-0.04 -0.06 -0.44  0.22 -0.48] -0.58
 7  [-0.24 -0.68  0.97]    0.06    2.80     1.66 [ 0.24 -0.23  0.05] [ 2.24 -1.67 -2.56  1.06  1.  ] 0.12
 8  [-0.33  0.6   0.57]    0.84    0.60     0.53 [0.18 0.49 0.17] [ 0.67  0.47  0.2  -0.36 -0.15] 0.34
 9  [-0.6   2.04 -0.68]    0.77    0.98     0.48 [-0.17  0.73  0.21] [-0.16 -0.42  0.91  0.34  0.1 ] 0.0
10  [ 1.87 -3.74  1.77]    -0.10    1.95     2.19 [ 0.3   0.34 -0.74] [ 0.28 -0.87 -0.07  1.37 -0.81] 0.08
11  [-1.32 -0.04  1.22]    -0.14    1.15     1.02 [-1.4  -0.18  1.44] [-0.03 -0.14 -0.11  0.08  0.06] 0.36
12  [-0.32 -0.03 -0.2 ]    -0.54    1.36     1.05 [ 1.39 -0.98 -0.95] [-0.57 -0.33 -0.44 -0.16  0.96] -0.21
13  [-1.85  0.25  0.97]    -0.63    0.72     0.74 [ 0.37 -0.45 -0.55] [-0.17 -0.04 -0.29  0.27 -0.39] 0.33
14  [-0.11 -0.82  0.74]    -0.19    1.67     1.52 [-0.5   0.26  0.05] [ 1.67 -0.09 -0.06 -1.41 -0.3 ] 0.05
15  [ 0.12 -1.12  0.41]    -0.59    3.14     1.88 [-1.03  3.87 -3.43] [-1.12  1.25 -0.64  0.16 -0.24] -0.18
16  [-1.14  0.79 -0.  ]    -0.36    1.33     1.09 [-0.74  0.39 -0.01] [ 1.3  -0.05 -0.07 -0.55 -0.98] 0.01
17  [-1.12  2.6  -0.81]    0.67    0.89     0.59 [-0.38  1.06 -0.01] [-0.03  0.01  0.1   0.53  0.07] 0.1
18  [-0.11  0.    0.04]    -0.07    4.43     2.30 [-0.01 -0.29  0.24] [-0.26 -0.85  1.14  0.47 -0.56] -0.13
19  [-0.2  -0.43  1.46]    0.83    0.71     0.57 [ 0.43 -0.03  0.44] [-0.02  0.22 -0.11  0.42  0.31] 0.49
20  [-0.03  0.57 -0.48]    0.06    1.89     3.04 [-0.53  1.06 -0.47] [ 0.24 -0.56  0.25  1.41 -1.28] -0.16
21  [-0.44  0.53 -1.02]    -0.93    0.49     0.38 [-0.35 -0.29 -0.29] [-0.21 -0.42 -0.27 -0.26  0.23] -0.41
22  [ 1.67 -0.56 -1.37]    -0.27    1.39     0.93 [-0.18 -1.21  1.13] [ 0.5  -0.63 -0.62  0.66 -0.17] -0.56
23  [ 0.28 -1.39  0.74]    -0.37    2.28     1.11 [-2.14 -0.09  1.87] [-1.57  0.96  0.57 -0.08 -0.24] 0.06
24  [0.22 0.31 0.33]    0.85    1.05     0.66 [0.66 0.   0.19] [ 0.14 -0.12  0.68  0.36 -0.21] 0.07
25  [ 0.06 -0.11  0.12]    0.07    4.76     2.09 [ 0.95 -2.28  1.41] [-0.54  2.87 -2.29 -1.74  1.77] -0.19
26  [0.46 0.37 0.12]    0.95    0.34     0.29 [0.08 0.39 0.48] [ 0.08  0.13  0.47  0.28 -0.01] 0.1
27  [ 0.78 -0.05  0.09]    
... [583 more characters in messages.jsonl]
~~~~

### Step 4: Astra 6.2

I'll make weight-space templates by expanding class directions through the transposes of the learned kernels. Keeping the two spatial dimensions should help separate cues near the attended part from cues in the surrounding patch.

```python
# WHY: Implement spatial transposed weight products to summarize the class directions; no input is propagated through the classifier.
src = r'''
import numpy as np
def pull(x,w,s=1,d=1,group=1):
 b,o,h,l=x.shape
 oc,ic,kh,kw=w.shape; n=oc//group
 y=np.zeros((b,ic*group,(h-1)*s+(kh-1)*d+1,(l-1)*s+(kw-1)*d+1),np.float64)
 for i in range(kh):
  for j in range(kw):
   for g in range(group):
    v=x[:,g*n:(g+1)*n]
    z=(v.transpose(0,2,3,1)@w[g*n:(g+1)*n,:,i,j]).transpose(0,3,1,2)
    y[:,g*ic:(g+1)*ic,i*d:i*d+s*h:s,j*d:j*d+s*l:s]+=z
 return y

def rev(W,leak=0.05,center=True,inter=False,norm=0.,start=None):
 def gate(x):
  return np.maximum(x,0)+leak*np.minimum(x,0)
 def k(n):
  w=W[n+'_w']
  if norm:
   sc=w.reshape(len(w),-1).std(1)
   return w/(sc/sc.mean()).reshape((-1,)+(1,)*(w.ndim-1))**norm
  return w
 def c(x):
  return x-x.mean(0,keepdims=True) if center else x
 def act(x):
  return gate(c(x) if inter else x)
 d={}
 h=act(c(W['fc2_w'])) if start is None else start
 d[7]=h
 g=act(h@k('fc1'))
 x=g[:,:,None,None]
 d[6]=x
 for i in (6,5):
  x=act(pull(x,k('conv%d'%i)))
  d[i-1]=x
 y=pull(x,k('conv4'),group=4)
 y[:,:,1:-1,1:-1]+=x
 x=act(y)
 x=np.repeat(np.repeat(x,2,axis=2),2,axis=3)/4
 d[3]=x
 x=act(pull(x,k('conv3'),d=2))
 d[2]=x
 x=act(pull(x,k('conv2'),s=2))
 d[1]=x
 x=pull(x,k('conv1'),s=2)
 d[0]=x
 return d
def stats(W,d,frac=0.55):
 k=W['conv1_w']; a=d[1]
 def mid(x):
  h,w=x.shape[-2:]
  hy,wx=int((h-1)*frac/2),int((w-1)*frac/2)
  return x[:,:,h//2-hy:h//2+hy+1,w//2-wx:w//2+wx+1]
 m=mid(a).mean((2,3)); m=m/(m**2).mean()**.5
 lum=k.sum(1)
 features=np.stack([k.sum((2,3))[:,0],k.sum((2,3))[:,1],k.sum((2,3))[:,2],
       (lum-lum.mean((1,2),keepdims=True)).std((1,2)),
       abs(lum.sum(1)).mean(1),abs(lum.sum(2)).mean(1)],axis=1)
 t=m@features
 def stdz(z): return (z-z.mean(0))/(z.std(0)+1e-9)
 rgb=t[:,:3]; Y=rgb.mean(1); red=rgb[:,0]-rgb[:,2]; green=rgb[:,1]-(rgb[:,0]+rgb[:,2])/2
 # averaging signed directions, ratio with norms not calibrated
 return stdz(np.stack((Y,red,green,t[:,3],t[:,4],t[:,5]),axis=1))
'''
open('/work/rw.py','w').write(src)
exec(src)
np.set_printoptions(precision=1,suppress=True,linewidth=150)
for l,inter in [(1,False),(.05,False),(0,True)]:
 d=rev(W,leak=l,inter=inter)
 print('leak',l,'center before gate',inter,'central weight associations Y,warm,green,texture,vertical,horizontal')
 print(stats(W,d))
```

> **Reviewer note on this step (code): allowed.** It backprojects fc2 rows through transposed kernels; no network input is propagated forward.

**Test harness** (ran the program)

~~~~text
leak 1 center before gate False central weight associations Y,warm,green,texture,vertical,horizontal
[[-0.2  1.5 -0.3  0.4  0.3  0.2]
 [ 0.2 -0.  -0.1 -0.1 -0.1  0.1]
 [ 1.6 -0.8  1.7 -1.5 -1.5 -1.6]
 [ 1.9 -0.3  1.9 -1.7 -1.7 -1.7]
 [-1.8 -0.7 -1.1  1.1  1.2  1.1]
 [-0.3 -1.9 -0.   0.6  0.7  0.6]
 [-0.7  1.5 -1.1  0.7  0.6  0.6]
 [ 0.6  0.4  0.6 -1.5 -1.4 -1.1]
 [ 0.6  0.5  0.4 -0.2 -0.2 -0.5]
 [-0.3  1.  -0.8  1.2  1.   1. ]
 [-0.9 -0.1 -1.4  1.1  1.1  1.4]
 [-0.5 -1.1  0.1 -0.2 -0.  -0.1]]
leak 0.05 center before gate False central weight associations Y,warm,green,texture,vertical,horizontal
[[-0.4  0.9 -0.   0.2 -0.1  0.1]
 [-1.1  0.4  0.1 -0.4 -0.4 -0.3]
 [ 1.1 -0.5  1.2 -0.2 -0.1 -0.5]
 [ 0.7  0.4  1.5 -1.  -0.9 -1.1]
 [-0.1 -2.1 -2.1  1.4  1.7  1.3]
 [ 0.8 -1.8 -1.3  1.   1.3  1. ]
 [-0.3  1.2  0.4 -0.5 -0.7 -0.5]
 [-1.7  1.3  0.1 -1.2 -1.3 -1.2]
 [-0.2  0.1  1.  -0.6 -0.6 -0.8]
 [ 1.8 -0.1 -1.1  2.   1.6  2. ]
 [ 0.6  0.1 -0.1  0.4  0.5  0.8]
 [-1.2  0.1  0.4 -1.1 -1.  -1. ]]
leak 0 center before gate True central weight associations Y,warm,green,texture,vertical,horizontal
[[-0.5  1.4  0.2  0.2 -0.1  0.3]
 [-0.   0.5  0.5 -0.6 -0.6 -0.5]
 [ 1.2 -0.3  1.1 -1.  -1.1 -1.5]
 [ 1.5 -0.6  1.3 -1.1 -1.1 -1.3]
 [-1.7 -1.6 -2.2  1.   1.7  1.1]
 [ 0.8 -1.5  0.5  0.7  0.8  0.5]
 [-0.2  1.2 -0.1 -0.3 -0.4  0.2]
 [ 0.2  0.8 -0.5 -0.9 -0.8 -0.7]
 [ 0.6  0.4  1.1 -1.  -1.1 -1.3]
 [ 0.3  1.2 -0.7  2.3  1.7  1.8]
 [-0.2 -0.3 -1.3  0.8  0.9  1. ]
 [-2.  -1.  -0.  -0.1  0.1  0.3]]

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra 6.2

I'll inspect coarse maps of the low-frequency components of those templates. The layout of a bright patch relative to a dark or warm patch can be more informative than its mean.

```python
# WHY: Visualize low-frequency luminance, warm/cool and green/magenta directions in spatial weight products.
exec(open('/work/rw.py').read())
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=2,suppress=True,linewidth=140)
src=r'''
def low(z,s=2.8,zoom=4,n=17):
 z=gaussian_filter(z,(0,0,s,s))
 h,l=z.shape[-2:]; i=h//2; j=l//2
 return z[:,:,i-(n//2)*zoom:i+(n//2)*zoom+1:zoom,j-(n//2)*zoom:j+(n//2)*zoom+1:zoom]
def maps(z):
 R,G,B=z[:,0],z[:,1],z[:,2]
 return np.stack([R+G+B,R-B,G-(R+B)/2],axis=1)
def ascii(z,cscale=False):
 cs=' .:-=+*#%@'
 def pic(v,scale=None):
  scale=scale or np.percentile(abs(v),98)+1e-10
  return [''.join(cs[i] for i in row) for row in np.clip((v/scale*4.5+5).astype(int),0,9)]
 for u,row in enumerate(z):
  print('unit',u,'means',row.mean((1,2)).round(2))
  for t in zip(*(pic(v, np.percentile(abs(z[:,j]),98) if cscale else None) for j,v in enumerate(row))): print('   '.join(t))
'''
open('/work/pic.py','w').write(src)
exec(src)
d=rev(W,leak=.1,inter=True)
z=maps(low(d[0]))
# remove common-mode and horizontal asymmetry
z=z-z.mean(0); z=(z+z[:,:,:,::-1])/2
print('brighter chars = positive:   luminance          redness           excess green')
ascii(z)
```

> **Reviewer note on this step (code): allowed.** It visualizes weight-derived backprojections.

**Test harness** (ran the program)

~~~~text
brighter chars = positive:   luminance          redness           excess green
unit 0 means [-0.  0.  0.]
++=-:---=---:-=++   =====-------=====   ===+++=+++=+++===
+=-:.........:-=+   ====-==---==-====   ===--::---::--===
=-:...     ...:-=   -====+++=+++====-   +==--::---::--==+
-:....     ....:-   ---+*##***##*+---   *+=---:---:---=+*
-::::::...::::::-   --=*#%@%%%@%#*=--   *++==+=+*+=+==++*
-::-----------::-   -=+#%@@@%@@@%#+=-   ++++***#%#***++++
-::----===----::-   -=+#@@@%#%@@@#+=-   ====+**#%#**+====
-:-===========-:-   -=+#@@%#*#%@@#+=-   --==++++*++++==--
::-===-----===-::   -=+#@@%#*#%@@#+=-   --====-----====--
::-=++=====++=-::   -=+#%%%#*#%%%#+=-   --===-.....-===--
:::=++=====++=:::   -=+*%%%#*#%%%*+=-   --====:...:====--
::-=+*+***+*+=-::   ==+*###*+*###*+==   --=+++=====+++=--
::-=****#****=-::   ==+***+=-=+***+==   :-=+****#****+=-:
::-+*********+-::   ==++*+=-:-=+*++==   :-=+##%@@@%##+=-:
::-=+++=+=+++=-::   ==++++=-:-=++++==   --=*##%@@@%##*=--
-::----:-:----::-   ==++++=---=++++==   ===*###%@%###*===
=----:::::::----=   +=======-=======+   ==+**###%###**+==
unit 1 means [0. 0. 0.]
+++===+++++===+++   ==+++++++++++++==   ++==-:.....:-==++
+++=--=====--=+++   ===+++*****+++===   +++-:.     .:-+++
+++=--==-==--=+++   ===++*##%##*++===   ***=-:::::::-=***
+===--=---=--===+   ===+*#%%@%%#*+===   ###+=--===--=+###
==-=---------=-==   ====+#%%@%%#+====   %%%#+==*+*==+#%%%
==----::.::----==   ====+#%%@%%#+====   %@@#*==*+*==*#@@%
==----:...:----==   ==-=+#%@@@%#+=-==   %@@%#==*+*==#%@@%
=====-------=====   ==-=+#%@@@%#+=-==   %@@%#==+++==#%@@%
=+=++=+++++=++=+=   ====+#%%@%%#+====   %@@%#==+=+==#%@@%
=+++++*###*+++++=   =====+*****+=====   #%%%#==+++==#%%%#
++++++#@@@#++++++   ==+==-:::::-==+==   ##%%*==+*+==*%%##
=+++++#@@@#+++++=   =++=-:.   .:-=++=   *###*+++*+++*###*
=++++*%@@@%*++++=   +++=-:.   .:-=+++   **###**#%#**###**
=++**#%@@@%#**++=   +++=-:.....:-=+++   +***###%@%###***+
==+***#####***+==   +++==-------==+++   +++*##%@@@%##*+++
===++**+++**++===   +++===========+++   +++*##%%@%%##*+++
====+++===+++====   ++=============++   ==++*#######*++==
unit 2 means [ 0. -0.  0.]
====++=====++====   ++++++=====++++++   =================
==+***#####***+==   +=====-:::-=====+   ===+++*****+++===
=+*###%@@@%###*+=   +==--:     :--==+   ===+**#####**+===
=+*###%@@@%###*+=   +---:.     .:---+   ===+*#%%%%%#*+===
=+*##%@@@@@%##*+=   +---::.....::---+   ===+*#%@@@%#*+===
=+*##%%%@%%%##*+=   +----:::::::----+   ===+*#@@@@@#*+===
==+*#%%%@%%%#*+==   +--=---------=--+   ===+*%@@@@@%*+===
-=++*#%%%%%#*++=-   +===============+   ===+#%@@@@@%#+===
-==+*#%%%%%#*+==-   +======+++======+   ===+#%%@@@%%#+===
-==**##%%%##**==-   +======+++======+   ===+##%%%%%##+===
==+*###%%%###*+==   +++++=+++++=+++++   ===+##%%%%%##+===
=++*####%####*++=   +++++++++++++++++   ===+*#######*+===
=+***#######***+=   +*+++++++++++++*+   ===+*********+===
=++***********++=   +**+*********+**+   =================
=+++++=====+++++=   +***************+   ====----:----====
=
... [9307 more characters in messages.jsonl]
~~~~

### Step 6: Astra 6.2

I'll look at output channels in a few different bases of the head. In particular, I want to distinguish broad color similarities from the smaller directions that separate look-alikes.

```python
# WHY: Inspect class separation in the singular directions of the head and strong class-selective penultimate weight columns.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
w=W['fc2_w']-W['fc2_w'].mean(0)
a=w@W['fc1_w']
print('fc2 b',W['fc2_b'])
for k in (w,a):
 u,s,v=np.linalg.svd(k,full_matrices=False)
 print('singular',s)
 print((u[:,:8]*s[:8]).round(2))
print('column means/range of fc2, and norm of fc1 rows')
for s in (W['fc2_w'].mean(0),w.std(0),W['fc2_w'].max(0),np.linalg.norm(W['fc1_w'],axis=1),W['fc1_w'].mean(1),W['fc1_b']):
 print(np.round(np.percentile(s,[0,10,25,50,75,90,100]),3))
for i,k in enumerate(w):
 ix=np.argsort(-k)[:7]
 print(i,ix,k[ix], 'num winners', (w.argmax(0)==i).sum())
```

> **Reviewer note on this step (code): allowed.** It decomposes head weights only.

**Test harness** (ran the program)

~~~~text
fc2 b [ 0.11  0.03 -0.   -0.09 -0.05 -0.04  0.06 -0.1   0.03 -0.08 -0.01 -0.03]
singular [1.45 1.21 0.93 0.9  0.82 0.68 0.61 0.57 0.51 0.45 0.37 0.  ]
[[-0.2   0.28  0.33 -0.23 -0.41  0.15  0.05 -0.16]
 [-0.09  0.35 -0.24  0.21 -0.1  -0.3  -0.01  0.28]
 [ 0.75 -0.11  0.04  0.01  0.24  0.12 -0.03 -0.07]
 [ 0.8   0.19  0.15 -0.08  0.05 -0.3  -0.05  0.  ]
 [-0.39 -0.73  0.09 -0.39  0.24 -0.12 -0.15  0.05]
 [ 0.14 -0.56  0.1   0.5  -0.38  0.01 -0.16 -0.08]
 [-0.44  0.35  0.14 -0.11 -0.03  0.13 -0.3   0.19]
 [ 0.1   0.33 -0.47 -0.2   0.03  0.06 -0.14 -0.27]
 [ 0.22  0.06  0.14  0.13  0.2   0.4   0.15  0.22]
 [-0.34  0.13  0.4   0.03  0.14 -0.22  0.3  -0.12]
 [-0.57  0.04 -0.24  0.4   0.3   0.03  0.04 -0.16]
 [ 0.02 -0.32 -0.43 -0.26 -0.27  0.04  0.31  0.11]]
singular [3.17 2.58 1.68 1.43 1.24 0.96 0.63 0.46 0.38 0.29 0.21 0.  ]
[[-0.31  0.79  0.56  0.34 -0.59 -0.1   0.17  0.13]
 [-0.12  0.69 -0.62 -0.24 -0.11  0.38 -0.31 -0.02]
 [ 1.59 -0.43  0.04  0.07  0.35 -0.15  0.08 -0.04]
 [ 1.74  0.25  0.14  0.15  0.09  0.41  0.01 -0.09]
 [-1.03 -1.42  0.83 -0.21  0.28  0.12 -0.05 -0.09]
 [ 0.01 -1.2  -0.82  0.37 -0.54 -0.08  0.18 -0.11]
 [-0.93  0.9   0.24 -0.07 -0.17 -0.19 -0.06 -0.31]
 [ 0.48  0.62  0.05 -0.88  0.1  -0.17  0.27  0.04]
 [ 0.46  0.09  0.02  0.39  0.2  -0.6  -0.31  0.08]
 [-0.7   0.38  0.2   0.7   0.33  0.35  0.1   0.11]
 [-1.24  0.06 -0.79 -0.12  0.52 -0.07  0.12  0.08]
 [ 0.05 -0.73  0.14 -0.49 -0.46  0.1  -0.17  0.2 ]]
column means/range of fc2, and norm of fc1 rows
[-0.07 -0.03 -0.03 -0.01 -0.    0.    0.02]
[0.03 0.05 0.06 0.07 0.08 0.09 0.12]
[0.03 0.06 0.07 0.09 0.1  0.12 0.16]
[0.58 0.63 0.68 0.72 0.76 0.79 0.9 ]
[-0.03 -0.02 -0.01 -0.    0.    0.01  0.02]
[-0.11 -0.07 -0.04  0.01  0.06  0.09  0.12]
0 [ 8 11 34 51 44  4 93] [0.17 0.13 0.12 0.12 0.11 0.11 0.11] num winners 10
1 [ 10 101  31  18 117  45  72] [0.16 0.13 0.13 0.12 0.1  0.1  0.1 ] num winners 8
2 [ 83 120  80 115  68  64 106] [0.12 0.12 0.11 0.11 0.11 0.1  0.1 ] num winners 10
3 [ 68 109  50  20  21  80  88] [0.13 0.12 0.12 0.11 0.11 0.11 0.1 ] num winners 12
4 [ 55  24  67  14 111  38  93] [0.13 0.11 0.11 0.11 0.11 0.1  0.1 ] num winners 12
5 [114  57  37   5  59  73  53] [0.14 0.13 0.13 0.13 0.13 0.12 0.11] num winners 17
6 [118  91  86   2  41  18  28] [0.15 0.13 0.12 0.11 0.11 0.11 0.11] num winners 11
7 [ 4 10 72 45 13 67 52] [0.13 0.12 0.12 0.11 0.11 0.11 0.11] num winners 8
8 [ 16  71   1 100 115  60   7] [0.15 0.12 0.11 0.11 0.1  0.1  0.09] num winners 7
9 [ 88  28 104 113  78  15   5] [0.14 0.14 0.14 0.12 0.12 0.11 0.11] num winners 14
10 [107 118  77 104   4  76 119] [0.14 0.14 0.14 0.12 0.11 0.1  0.1 ] num winners 8
11 [ 10 121   8  13  55 119  67] [0.15 0.13 0.12 0.12 0.12 0.11 0.11] num winners 11

[passes left 50 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra 6.2

I'll separate DC color, polarity, and spatial-frequency energy in the first-layer filters. The latter is useful because dark fur and high-contrast markings can both produce strong signed weight products, for different reasons.

```python
# WHY: Construct intrinsic conv1 descriptors and compare them with the class-specific backprojected weight directions, centrally and by location.
src=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
def descriptors(W):
 k=W['conv1_w']; lum=k.sum(1)
 dc=k.sum((2,3))
 R,G,B=dc.T
 # frequency band energies of each kernel projected onto luminance
 f=np.fft.fft2(lum,s=(48,48),axes=(-2,-1))
 p=abs(f)**2
 fy,fx=np.meshgrid(np.fft.fftfreq(48),np.fft.fftfreq(48),indexing='ij')
 rad=np.hypot(fy,fx)
 desc={ 'Lum':R+G+B, 'Warm':R-B, 'Grass':G-(R+B)/2, 'AbsLum':abs(R+G+B),
 'AbsWarm':abs(R-B), 'AbsG':abs(G-(R+B)/2),
 'AC':lum.std((1,2)), 'bias':W['conv1_b'] }
 for i,(l,r) in enumerate([(0,.10),(.10,.23),(.23,.39),(.39,.71)]):
  mask=(rad>=l)&(rad<r)
  desc['FQ_%d'%i]=np.sqrt(p[:,mask].mean(1))
 desc['H/V']=(p[:,abs(fx)>1.5*abs(fy)].mean(1))**.5-(p[:,abs(fy)>1.5*abs(fx)].mean(1))**.5
 desc['Diag']=p[:,(abs(fx)<1.5*abs(fy))&(abs(fy)<1.5*abs(fx))].mean(1)**.5-(p.mean((1,2)))**.5
 desc['norm']=(k**2).mean((1,2,3))**.5
 return desc
def zcol(v):
 return (v-v.mean(0))/(v.std(0)+1e-20)
def assoc(m, desc,lam=1,doz=True):
 # ridge alignment between weight summaries, normalize column scales
 A=zcol(np.stack(list(desc.values()),axis=1))
 t=(m-m.mean(1,keepdims=True))@A@np.linalg.inv(A.T@A/len(A)+lam*np.eye(A.shape[1]))
 return zcol(t) if doz else t
def window(y,i0,i1,j0,j1):
 s,l=y.shape[-2:]
 return y[:,:,round(s*i0):round(s*i1),round(l*j0):round(l*j1)].mean((2,3))
'''
open('/work/desc.py','w').write(src)
exec(src)
exec(open('/work/rw.py').read())
desc=descriptors(W)
np.set_printoptions(precision=1,suppress=True,linewidth=160)
print('columns: ',*desc.keys())
for l,inter in [(1,False),(.05,True)]:
 d=rev(W,leak=l,inter=inter)
 m=window(d[1],.2,.8,.25,.75)
 print('leak',l)
 print(assoc(m,desc))
 print('detailed central main conv1 weight preferences, scaled by rms across units')
 mats=m-m.mean(0)
 print((mats/np.mean(mats**2)**.5).round(1))
```
 submitted?

> **Reviewer note on this step (code): allowed.** It runs a ridge alignment between weight-derived summaries, with no behavior data.

**Test harness** (ran the program)

~~~~text
columns:  Lum Warm Grass AbsLum AbsWarm AbsG AC bias FQ_0 FQ_1 FQ_2 FQ_3 H/V Diag norm
leak 1
[[ 0.1  1.2 -0.7 -0.7 -0.2 -2.2  0.6 -1.   1.4  1.3  0.4  0.5 -1.1  1.4 -0.1]
 [ 0.2  0.5 -0.4 -0.8  1.6  0.2 -0.5  0.2 -0.4 -0.7 -0.5 -0.4 -0.6 -0.4  0.3]
 [ 1.3 -0.9  1.7  1.1  0.2  0.6 -1.2  1.7  0.5 -0.9 -1.1 -1.3  1.4 -1.  -1.3]
 [ 1.7 -0.3  1.6  1.1  1.4 -0.3 -1.5  1.7  0.9 -1.  -1.4 -1.6  0.7 -0.9 -1.7]
 [-2.  -1.2 -0.4  1.6 -2.3  0.9  1.3 -1.1 -1.1  0.6  1.3  1.4  1.1  0.1  0.3]
 [-0.8 -1.8  1.   0.4  0.5  1.   0.8  0.4 -1.7  0.4  1.1  0.7  0.3  0.8  0.8]
 [-0.3  1.5 -1.6 -1.4 -0.5 -1.2  0.4 -1.3  0.8  0.7  0.3  0.5 -1.1  0.8  0.6]
 [ 0.7  0.7 -0.6  0.2  0.7  0.6 -1.9  0.7  0.8 -2.  -2.  -1.7  0.7 -2.1 -1.3]
 [ 0.8  0.2  0.6 -0.7 -0.8 -0.4  0.1  0.3  0.8  0.8  0.1 -0.   0.1  0.8  0.1]
 [-0.1  0.8 -0.4 -0.6 -0.5 -1.   1.2 -1.  -0.1  1.4  1.2  1.2 -1.6  1.2  1. ]
 [-0.8  0.4 -1.1 -1.2 -0.2  1.2  0.6 -0.7 -1.6 -0.2  0.7  0.8 -1.  -0.3  1.8]
 [-0.9 -1.1  0.2  1.1  0.1  0.6 -0.1  0.1 -0.4 -0.5 -0.1 -0.1  1.2 -0.4 -0.5]]
detailed central main conv1 weight preferences, scaled by rms across units
[[ 0.6 -0.3  0.   0.2 -1.  -0.2  0.6 -0.3 -0.7 -1.  -1.2 -0.7  1.4 -1.4  0.4  0.9  0.  -1.3  2.6  0.3 -0.6 -0.5  0.6  0.2  0.3  0.3  0.   0.2  1.5 -1.4  0.5
  -0.8]
 [-0.2  0.4  0.7  0.2  0.   0.3  0.4 -0.9  0.3  0.2  0.2  0.3 -0.2  0.2  0.1 -0.1 -0.2 -0.  -0.7  0.9  1.3  0.   1.   0.1 -0.2 -1.1  0.1 -0.2  0.   0.6 -0.
   0.1]
 [-1.4  0.2  0.8  0.6 -0.1 -0.7 -0.9 -0.7  1.6  0.8 -1.5 -0.8 -1.4  0.3 -0.6 -1.8  0.2  1.1 -3.1 -0.  -0.6 -0.6 -1.4 -1.6 -0.9 -3.1  1.  -0.5 -0.  -0.4 -0.4
  -0.2]
 [-1.6  0.4  1.7  0.9 -0.4 -0.8 -0.4 -1.5  1.8  0.5 -2.4 -1.1 -0.8 -0.1 -0.5 -1.7  0.1  0.7 -3.1  0.8 -0.6 -0.7 -0.8 -1.8 -1.1 -4.2  1.3 -0.6  0.5 -1.  -0.3
  -0.4]
 [ 0.9 -0.6 -2.  -1.4  1.3  0.3 -0.4  2.6 -1.2 -0.   2.   0.9  0.8  1.1  0.2  1.1  0.1  0.2  1.2 -1.7 -1.5  1.2 -0.8  0.8  0.8  4.2 -0.9  0.7 -1.2  0.7 -0.
   0.6]
 [ 0.9  0.3 -0.1 -1.   0.7 -0.  -0.1  2.2 -0.1  0.6  1.   0.9 -0.9  1.3 -0.3  0.3  0.   0.7  1.2 -0.2  0.2  0.6 -0.6  0.7 -0.1  2.7 -1.1 -0.3 -1.4  0.9 -0.8
   1. ]
 [ 0.6 -0.4 -0.5  0.2 -0.6  0.3  0.6 -0.5 -1.1 -0.9  0.3 -0.1  1.2 -1.1  0.6  1.  -0.  -1.2  2.   0.1  0.4 -0.2  1.1  0.7  0.6  0.7 -0.2  0.4  1.1 -0.3  0.7
  -0.5]
 [-1.9  0.2  0.7  0.9  0.2 -0.  -0.3 -2.5  1.   0.2 -0.7 -0.2 -0.3  0.2  0.1 -1.4 -0.1  0.4 -4.4  0.5  0.1  0.1  0.3 -1.3 -0.5 -4.4  1.4 -0.2  0.7  0.5  0.6
  -0.6]
 [-0.  -0.3 -0.2  0.4 -0.8 -0.4 -0.4 -0.1  0.1 -0.1 -0.8 -0.7 -0.5 -0.7 -0.1 -0.3  0.2 -0.1  0.8 -0.3 -0.  -1.  -0.6 -0.2 -0.2 -0.4  0.1 -0.   0.6 -0.8 -0.
  -0.4]
 [ 1.4 -0.  -0.3 -0.2 -0.7  0.3  0.7  0.5 -0.9 -0.6  0.3 -0.1  0.9 -1.3 -0.1  1.4 -0.1 -0.8  3.5  0.1  0.4 -0.3  0.6  1.2  0.7  2.5 -0.8  0.1 -0.2 -0.9 -0.
   0.1]
 [ 1.   0.2 -0.6 -0.3  0.4  0.9  0.5  0.3 -0.8  0.1  2.4  1.1 -0.1  0.1 -0.   1.  -0.2  0.   1.2 -0.   1.9  0.6  1.   1.7  0.7  2.4 -1.   0.1 -1.3  1.4 -0.
   0.8]
 [-0.3 -0.1 -0.3 -0.6  0.9 -0.1 -0.3  1.   0.1  0.3  0.4  0.5 -0.1  1.3  0.2 -0.3  0
... [3161 more characters in messages.jsonl]
~~~~

### Step 8: Astra 6.2

I'll inspect the spectra of the convolution banks. This will tell me how strongly plain transposed products concentrate on a few directions, independent of the class.

```python
# WHY: Inspect singular values and row-scaling variation of folded kernels to parameterize regularized inverse weight products.
import numpy as np
np.set_printoptions(precision=2,linewidth=180,suppress=True)
for k in ['conv1','conv2','conv3','conv4','conv5','conv6','fc1','fc2']:
 w=W[k+'_w']
 v=w.reshape(len(w),-1)
 if k=='conv4': v=v[:24]
 s=np.linalg.svd(v,compute_uv=False)
 print(k,'row norms/pct, s values, frob fraction top 5',np.percentile(np.linalg.norm(v,axis=1),[0,25,50,75,100]), s[:12], np.percentile(s,[0,50]), sum(s[:5]**2)/sum(s**2))
 if w.ndim>2:
  a=w.sum(axis=(2,3))
  if k=='conv4': a=a[:24]
  t=np.linalg.svd(a,compute_uv=False);print('  DC sing.', t[:10], '  means of row DC ',np.percentile(a.mean(1),[5,50,95]))
```
(No input samples are needed for these measurements.)

> **Reviewer note on this step (code): allowed.** It computes kernel spectra only.

**Test harness** (ran the program)

~~~~text
conv1 row norms/pct, s values, frob fraction top 5 [0.38 0.94 1.31 1.95 3.46] [3.97 3.71 3.44 3.16 2.91 2.75 2.57 2.1  2.   1.84 1.67 1.54] [0.17 1.01] 0.5824019877575867
  DC sing. [8.19 5.06 1.84]   means of row DC  [-0.28  0.    0.28]
conv2 row norms/pct, s values, frob fraction top 5 [0.38 0.6  0.71 0.84 1.11] [2.03 1.66 1.5  1.45 1.38 1.24 1.07 1.05 1.03 1.02 0.95 0.9 ] [0.22 0.54] 0.3720759303152688
  DC sing. [6.93 5.18 4.05 3.46 3.14 2.98 2.69 2.62 2.44 2.24]   means of row DC  [-0.18 -0.05  0.05]
conv3 row norms/pct, s values, frob fraction top 5 [0.76 0.96 1.   1.06 1.29] [2.43 2.22 2.11 2.05 1.99 1.86 1.79 1.76 1.6  1.57 1.53 1.48] [0.41 0.77] 0.2384298030618722
  DC sing. [5.51 3.83 3.77 3.46 3.14 2.94 2.78 2.74 2.53 2.44]   means of row DC  [-0.07 -0.04  0.02]
conv4 row norms/pct, s values, frob fraction top 5 [0.57 0.72 0.81 0.86 1.21] [1.42 1.28 1.2  1.13 1.07 0.96 0.92 0.85 0.85 0.76 0.72 0.7 ] [0.41 0.69] 0.47195642164119206
  DC sing. [3.14 2.76 2.3  2.13 1.85 1.66 1.5  1.37 1.09 0.88]   means of row DC  [-0.1   0.03  0.13]
conv5 row norms/pct, s values, frob fraction top 5 [0.28 0.35 0.4  0.45 0.59] [1.4  1.28 1.21 1.14 1.11 1.03 0.92 0.87 0.83 0.71 0.66 0.63] [0.13 0.26] 0.35027326841223955
  DC sing. [2.58 2.53 2.45 2.3  2.18 1.96 1.72 1.57 1.32 1.21]   means of row DC  [-0.02 -0.    0.02]
conv6 row norms/pct, s values, frob fraction top 5 [0.46 0.53 0.59 0.64 0.76] [2.04 1.98 1.89 1.79 1.75 1.59 1.35 1.31 1.07 0.96 0.88 0.78] [0.21 0.36] 0.3977856071160626
  DC sing. [4.32 3.86 3.67 3.5  3.26 3.21 2.61 2.2  2.17 1.55]   means of row DC  [-0.03 -0.    0.03]
fc1 row norms/pct, s values, frob fraction top 5 [0.58 0.68 0.72 0.76 0.9 ] [2.42 2.27 2.04 1.83 1.76 1.61 1.42 1.24 1.15 1.11 1.07 1.04] [0.   0.49] 0.32616055139765715
fc2 row norms/pct, s values, frob fraction top 5 [0.67 0.73 0.79 0.93 1.03] [1.45 1.22 1.02 0.9  0.82 0.74 0.68 0.58 0.56 0.5  0.45 0.37] [0.37 0.71] 0.7321926001551822

[passes left 50 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: Astra 6.2

I'll also use regularized inverse kernel products. They can retain class-specific spatial structure that is suppressed if every layer repeatedly amplifies its largest singular direction.

```python
# WHY: Build alternate backprojections using regularized powers of the filter Gram matrices (all quantities are weight-derived).
src=r'''
import numpy as np
def rebase(w,exp=0.,dc=.25,rel=.25):
 if not exp:return w.copy()
 v=w.reshape(len(w),-1)
 C=v@v.T
 if w.ndim==4:
  q=w.sum((2,3))
  # include spatial DC contribution in the Gram
  C=(1-dc)*C+dc*q@q.T
 s,e=np.linalg.eigh(C)
 m=s.mean()
 inv=(np.maximum(0,s)/m+rel)**(-exp)
 return ((e*inv)@e.T@v).reshape(w.shape)
def bank(W,exp=.4,ex1=None,ex2=None,dc=.25,rel=.25):
 wt={}
 for i in range(1,7):
  w=W['conv%d_w'%i].copy()
  if i==4:
   w[:,np.arange(24),:,:] # copy has grouped layout
   w[np.arange(96),np.arange(96)%24,1,1]+=1
   w=np.concatenate([rebase(s,exp,dc,rel) for s in np.array_split(w,4)])
  else: w=rebase(w,exp if i>1 or ex1 is None else ex1,dc,rel)
  wt[i]=w
 wt[7]=rebase(W['fc1_w'],exp,dc,rel)
 out=W['fc2_w']-W['fc2_w'].mean(0)
 wt[8]=rebase(out,exp if ex2 is None else ex2,dc,rel)
 return wt
def decode(wt,leak=.15,center=1,hs=None,topnorm=0):
 def gate(x):
  x=x-center*x.mean(0,keepdims=True)
  if topnorm:
   q=np.sum(x.reshape(len(x),-1)**2,axis=1)**.5
   x=x*((q+1e-16)/q.mean()).reshape((-1,)+(1,)*(x.ndim-1))**-topnorm
  return np.maximum(x,0)+leak*np.minimum(x,0)
 h=gate(wt[8]) if hs is None else hs
 d={7:h}
 x=gate(h@wt[7])[:,:,None,None]
 d[6]=x
 for i in (6,5,4,3,2):
  x=pull(x,wt[i],s=2 if i==2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
  if i==4: x=np.repeat(np.repeat(x,2,2),2,3)/4
  x=gate(x)
  d[i-1]=x
 d[0]=pull(x,wt[1],s=2)
 return d
'''
open('/work/inv.py','w').write(src)
exec(open('/work/rw.py').read())
exec(src)
exec(open('/work/desc.py').read())
desc=descriptors(W)
np.set_printoptions(precision=1,suppress=True,linewidth=150)
for exp in [0,.35,.7,1.0]:
 d=decode(bank(W,exp=exp,ex1=.25),leak=.1)
 a=assoc(window(d[1],.2,.8,.25,.75),desc)
 print('exp',exp, 'Lum,Warm,Grass,AbsLum,AbsWarm,AbsG,AC,FQ1,H/V')
 print(a[:,[0,1,2,3,4,5,6,9,12]])
```

> **Reviewer note on this step (code): allowed.** It builds regularized Gram powers of weights and backprojects them.

**Test harness** (ran the program)

~~~~text
exp 0 Lum,Warm,Grass,AbsLum,AbsWarm,AbsG,AC,FQ1,H/V
[[-0.3  1.  -0.2  0.2  0.  -1.5  0.5  1.  -1.1]
 [ 0.3  0.9 -0.4 -1.5  2.1 -0.3 -0.9 -0.5 -0.1]
 [ 1.2 -0.6  1.1  0.3  0.  -0.  -0.6 -0.2  0.4]
 [ 1.4 -0.5  1.   1.1  0.8 -0.1 -1.  -0.8  0.3]
 [-2.  -1.7 -1.3  0.8 -1.5  1.3  0.7 -0.2  2. ]
 [-0.1 -1.5  1.8  0.4 -0.6  0.7  1.1  1.   0.2]
 [-0.   1.2 -0.7  0.1  0.5 -0.5 -0.2 -0.4 -0.6]
 [ 0.5  1.2 -1.8 -0.6  1.2  0.9 -1.5 -1.7  0.3]
 [ 0.7  0.2  0.6 -0.4 -0.1  0.1 -0.5  0.   0.2]
 [ 0.3  0.8  0.4 -0.1 -1.2 -2.1  2.2  2.4 -2.3]
 [-0.2  0.  -0.6 -2.  -0.9  1.   0.6 -0.1 -0. ]
 [-1.9 -1.   0.2  1.7 -0.2  0.7 -0.4 -0.6  0.7]]
exp 0.35 Lum,Warm,Grass,AbsLum,AbsWarm,AbsG,AC,FQ1,H/V
[[-0.3  0.8  0.1  0.6  0.7 -1.7  0.4  0.9 -1.1]
 [ 0.2  0.9  0.4 -1.6  1.6 -0.5 -0.8  0.1 -0.3]
 [ 1.3 -0.6  1.   0.2 -0.2  0.1 -0.8 -0.1  0.4]
 [ 1.2 -0.5  0.7  1.5  1.4  0.  -1.1 -1.1 -0.1]
 [-2.5 -1.7 -1.   1.3 -1.7  0.9  0.6 -0.8  2.1]
 [-0.  -1.7  1.3  0.2 -0.7  0.4  1.4  1.3  0.5]
 [ 0.1  1.2 -0.8 -0.4 -0.7  0.1 -0.3 -0.5 -0.5]
 [ 0.4  0.9 -2.1 -1.   1.1  1.5 -1.5 -1.7 -0.3]
 [ 0.6  0.3  0.8 -1.  -0.8  0.2 -0.4  0.5  0.3]
 [ 0.6  1.2 -0.6  0.5 -0.2 -1.7  2.1  1.9 -2.2]
 [-0.5 -0.4 -0.9 -1.3 -0.9  1.4  0.2 -0.6  0.2]
 [-1.2 -0.4  1.   0.9  0.3 -0.8  0.1  0.2  0.9]]
exp 0.7 Lum,Warm,Grass,AbsLum,AbsWarm,AbsG,AC,FQ1,H/V
[[-2.3 -1.   1.1  0.7  1.8 -1.  -0.3  0.9 -1.3]
 [ 0.7  0.6  1.5 -0.9  0.4 -0.8 -1.3  0.2  0.7]
 [ 0.3 -1.   0.1 -0.7 -0.5  0.9 -0.5  1.   0.6]
 [ 1.1  0.3 -1.1  0.5  1.3  1.  -0.4 -1.5 -0.6]
 [-1.  -0.6 -0.4  2.  -0.8 -0.3 -0.1 -0.7 -0.3]
 [ 0.1 -1.8  1.5  1.   0.1  0.3  0.8  0.2  0.2]
 [ 0.8  1.3 -0.9 -0.7 -1.7 -0.3 -0.9 -0.9 -0.1]
 [ 0.3 -0.4 -0.1  0.3  1.1  1.  -1.1 -1.6 -1.6]
 [-0.6  0.5  0.7 -1.8 -0.5  0.4  0.3  1.5  0.5]
 [ 0.2  0.4 -1.6  0.6  0.1 -0.6  0.4  0.1 -0.7]
 [-1.1 -0.1 -1.1 -0.   0.   1.5  0.4 -0.5  0.1]
 [ 1.4  1.9  0.2 -0.9 -1.2 -2.1  2.6  1.2  2.4]]
exp 1.0 Lum,Warm,Grass,AbsLum,AbsWarm,AbsG,AC,FQ1,H/V
[[-1.6 -0.6  1.6  0.4  1.2 -1.5 -0.8  1.1 -0. ]
 [ 1.8  0.6  2.2  0.4  0.7 -0.3 -0.8 -1.   1.1]
 [-0.9 -1.8 -0.9 -1.  -1.3  0.4 -1.1  1.7  0.7]
 [ 0.5  1.1 -1.2 -1.6  0.   2.2  0.3 -0.1  0.4]
 [ 0.2 -0.8  0.3  1.   1.4 -0.4  0.4 -0.1 -1.2]
 [ 1.  -0.8  0.8  1.   0.2  0.4 -1.1 -0.9 -0.6]
 [ 1.3 -0.4 -0.3  1.  -2.  -0.8  0.2 -0.6  0.2]
 [-0.4 -0.5 -0.3  0.2  1.1  0.6  0.3 -1.6 -1.1]
 [-1.2  0.6 -0.4 -0.5  0.4  1.2 -0.8  0.3 -1.6]
 [-0.8 -0.5 -0.7 -0.2 -0.7  0.2  0.8 -0.6  0.9]
 [-0.2  1.4 -0.5  1.1 -0.7 -1.5  0.1  0.  -0.5]
 [ 0.3  1.6 -0.6 -1.8 -0.3 -0.4  2.6  1.6  1.8]]

[passes left 50 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra 6.2

I'll compare the ambiguous units spatially in the filter-descriptor basis, including which ones have textured surrounds versus textured centers.

```python
# WHY: Compute local alignments to color and texture descriptors at conv1 positions and render coarsened maps for the uncertain units.
exec(open('/work/rw.py').read()); exec(open('/work/desc.py').read());exec(open('/work/inv.py').read())
from scipy.ndimage import gaussian_filter
src=r'''
def descmaps(W,d,lam=1,s=1.5):
 D=descriptors(W)
 keys=['Lum','Warm','Grass','AbsLum','AbsWarm','AbsG','AC','H/V','bias','FQ_1','norm']
 A=zcol(np.stack([D[k] for k in keys],axis=1))
 T=A@np.linalg.inv(A.T@A/len(A)+lam*np.eye(A.shape[1]))
 m=d[1] - d[1].mean(0)
 p=(m.transpose(0,2,3,1)@T).transpose(0,3,1,2)
 p=gaussian_filter(p,(0,0,s,s)); p=(p+p[:,:,:,::-1])/2
 return p,keys
def mapbatch(z,keys,idx=None,which=None,ctr=(0,0),step=2,n=15,glob=0):
 idx=list(range(len(z))) if idx is None else idx
 which=list(range(z.shape[1])) if which is None else which
 h,w=z.shape[-2:]; i=h//2+ctr[0]; j=w//2+ctr[1]
 z=z[:,which,i-step*(n//2):i+step*(n//2)+1:step,j-step*(n//2):j+step*(n//2)+1:step]
 chars=np.array(list(' .:-=+*#%@'))
 print(' '.join(keys[i].center(z.shape[-1]) for i in which))
 for u in idx:
  print('unit',u)
  v=z[u]
  norm=np.percentile(abs(v),98,(1,2),keepdims=True)
  if glob:norm=(1-glob)*norm+glob*np.percentile(abs(z),98,(0,2,3),keepdims=False)[:,None,None]
  ids=chars[np.clip((v/(norm+1e-16)*4.5+5).astype(int),0,9)]
  for r in ids.transpose(1,0,2):print(' '.join(''.join(row) for row in r))
'''
open('/work/dmap.py','w').write(src)
exec(src)
d=decode(bank(W,exp=.22),leak=.12)
z,k=descmaps(W,d)
mapbatch(z,k,[0,1,4,5,6,9,10,11],which=[0,1,2,3,6],step=2,n=17,glob=.5)
```

> **Reviewer note on this step (code): allowed.** It maps weight backprojections onto weight descriptors.

**Test harness** (ran the program)

~~~~text
       Lum               Warm             Grass             AbsLum              AC       
unit 0
===-----------=== ====---------==== ================= ++++====-====++++ ====---------====
=--:::::::::::--= ==-------------== ================= +++====---====+++ ====---------====
--:::::::::::::-- -----=======----- ================= ++++==-----==++++ ====---------====
-::::--:::--::::- ----=+*****+=---- ====+++++++++==== +++++=--=--=+++++ =================
--:--==---==--:-- ---+*#%%%%%#*+--- =+++++*****+++++= +++++=--=--=+++++ =====++***++=====
---==+=====+==--- --=+#%@@@@@%#+=-- =++++**#*#**++++= *+++=---=---=+++* ====++*###*++====
--==+++===+++==-- -==*#%%%%%%%#*==- ==+++*******+++== +++==---=---==+++ ====+*#####*+====
====+++===+++==== -=+*#%%###%%#*+=- ==++++*****++++== +===---=+=---===+ ====+*#%%%#*+====
-===++++=++++===- -=+*#%#####%#*+=- =====+++++++===== +=-----+++-----=+ ====+*#%%%#*+====
-==+++++++++++==- ==+*####*####*+== =======---======= +======+*+======+ ====+*#%%%#*+====
===+++++++++++=== ==+*###***###*+== ====---------==== ======++*++====== ====+*#####*+====
===++++***++++=== ==+*****+*****+== ===-----------=== =====++***++===== =====+*****+=====
===+++++*+++++=== +++**++===++**+++ ================= ===+++*****+++=== =====+++++++=====
===+++++++++++=== ++++++=---=++++++ =======+*+======= ==+++**###**+++== ======++=++======
=-=============-= +++++==---==+++++ ======++*++====== ==++**#####**++== =================
=---------------= ++++===---===++++ ====+++++++++==== =++***##%##***++= =================
==-------------== ++=====---=====++ ++=+++++++++++=++ +++****###****+++ =================
unit 1
=====+++++++===== ===+++++++++++=== =====-------===== ++===-------===++ =====-------=====
====+++***+++==== ===++***#***++=== =====-:::::-===== +++==-------==+++ ====---------====
====++*****++==== ===++*#%%%#*++=== +++==-------==+++ ++++=-------=++++ ===-----------===
====++*****++==== ====+#%@@@%#+==== ++++==-----==++++ +**++=-:-:-=++**+ ==-------------==
=---==+++++==---= ---=+*%@@@%*+=--- ++++=========++++ *****=-----=***** =---------------=
=----=+++++=----= ----=*#%@%#*=---- ++*++=======++*++ **#**+-:::-+**#** =-----=---=-----=
=----=+++++=----= ---==*%@@@%*==--- +***+=======+***+ **#**=:...:=**#** -----=======-----
=====+**#**+===== =--=+#@@@@@#+=--= +**#*+++++++*#**+ **#*+-.   .-+*#** -----=======-----
====+**###**+==== ====+*%@@@%*+==== +**#**+++++**#**+ ****=:.   .:=**** -----===-===-----
====++##%##++==== ====++#%%%#++==== ++*************++ ***+=:     :=+*** =----==---==----=
=====+**#**+===== ==+====+++====+== +++**+++++++**+++ ++++=:.....:=++++ =----==---==----=
=++===++*++===++= +++==-:::::-==+++ =++**+++++++**++= +++==-:::::-==+++ ==---==---==---==
=++===++*++===++= ++++=-:...:-=++++ =+++++++++++++++= +++==---=---==+++ ===--==-:-==--===
++++==+++++==++++ ++++=-:::::-=++++ ==+++++++++++++== =====--===--===== =====---:---=====
+++++++++++++++++ ++++=-------=++++ ====+++***+++==== ======-===-====== =====-------=====
++++++++++++++++
... [9465 more characters in messages.jsonl]
~~~~

### Step 11: Astra 6.2

I'll trace which mid-level kernels carry the most positive and negative spatial weight for each class. This gives a way to inspect smaller, less averaged motifs.

```python
# WHY: Rank conv3/conv4 channels by class-specific spatial weight products and report locations of their strongest terms.
exec(open('/work/rw.py').read()); exec(open('/work/inv.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=150)
d=decode(bank(W,.16),leak=.25)
for layer in [4,3]:
 z=d[layer]
 if layer==3: z=z[:,:,::2,::2]
 z=z-z.mean(0)
 print('layer',layer,'shape',z.shape)
 for u,row in enumerate(z):
  vmax=row.max((1,2)); ix=np.argsort(-vmax)[:6]
  print(u,[(int(i), tuple(map(int,np.unravel_index(row[i].argmax(),row[i].shape))),round(vmax[i]/row.std(),1)) for i in ix], 'by total', row.sum((1,2)).argsort()[-7:][::-1])
```

> **Reviewer note on this step (code): allowed.** It ranks channels within weight backprojections.

**Test harness** (ran the program)

~~~~text
layer 4 shape (12, 96, 7, 7)
0 [(37, (3, 2), np.float64(5.0)), (46, (4, 1), np.float64(4.1)), (73, (3, 2), np.float64(3.9)), (45, (0, 0), np.float64(3.8)), (27, (6, 0), np.float64(3.7)), (52, (3, 1), np.float64(3.7))] by total [37 52 31 33 27 19 88]
1 [(18, (3, 2), np.float64(7.4)), (1, (4, 3), np.float64(5.1)), (40, (3, 1), np.float64(4.6)), (7, (3, 2), np.float64(4.2)), (3, (4, 2), np.float64(4.2)), (23, (3, 3), np.float64(3.9))] by total [ 1 23  7 18  8 62 22]
2 [(9, (0, 5), np.float64(5.4)), (62, (0, 0), np.float64(5.3)), (46, (0, 0), np.float64(5.3)), (92, (0, 4), np.float64(4.5)), (70, (0, 1), np.float64(4.4)), (67, (0, 1), np.float64(4.3))] by total [21 35  9  0 90 63 83]
3 [(46, (0, 0), np.float64(5.4)), (92, (0, 4), np.float64(5.3)), (48, (1, 3), np.float64(5.1)), (9, (0, 5), np.float64(4.9)), (70, (0, 1), np.float64(4.7)), (31, (2, 0), np.float64(4.4))] by total [ 9 17 70 90 21 48 92]
4 [(45, (6, 3), np.float64(6.3)), (39, (6, 3), np.float64(5.1)), (32, (6, 4), np.float64(4.7)), (4, (6, 4), np.float64(4.6)), (65, (2, 6), np.float64(4.6)), (30, (6, 3), np.float64(4.4))] by total [51 66 95 35  2 19 10]
5 [(36, (0, 1), np.float64(8.0)), (53, (0, 2), np.float64(7.9)), (39, (0, 2), np.float64(6.9)), (30, (0, 3), np.float64(6.8)), (45, (1, 3), np.float64(6.6)), (42, (0, 0), np.float64(6.6))] by total [39 68 57 30 82 25 80]
6 [(73, (2, 2), np.float64(4.5)), (52, (3, 0), np.float64(4.3)), (26, (2, 0), np.float64(4.1)), (45, (4, 0), np.float64(3.9)), (46, (6, 1), np.float64(3.8)), (37, (3, 3), np.float64(3.7))] by total [37 52 54  5 23 75 26]
7 [(18, (3, 2), np.float64(5.3)), (42, (4, 2), np.float64(5.1)), (4, (3, 3), np.float64(4.4)), (1, (3, 3), np.float64(4.4)), (5, (4, 5), np.float64(4.4)), (24, (3, 2), np.float64(4.3))] by total [47 42 32 52 86  5  4]
8 [(72, (2, 1), np.float64(4.8)), (22, (2, 2), np.float64(4.6)), (32, (0, 2), np.float64(4.4)), (83, (0, 3), np.float64(3.8)), (84, (3, 2), np.float64(3.8)), (90, (0, 1), np.float64(3.8))] by total [84 72 22 83 64 90 24]
9 [(73, (4, 2), np.float64(5.8)), (17, (5, 2), np.float64(5.1)), (31, (4, 3), np.float64(4.3)), (66, (2, 2), np.float64(4.0)), (41, (1, 1), np.float64(4.0)), (75, (4, 6), np.float64(3.9))] by total [73 17 75 61 69 88 23]
10 [(38, (2, 0), np.float64(5.1)), (2, (2, 1), np.float64(4.8)), (18, (6, 1), np.float64(4.7)), (82, (2, 0), np.float64(4.5)), (4, (3, 0), np.float64(3.7)), (0, (2, 4), np.float64(3.6))] by total [39 77 80  4 68 57 75]
11 [(16, (6, 3), np.float64(4.2)), (27, (3, 0), np.float64(4.0)), (48, (4, 2), np.float64(3.9)), (76, (4, 6), np.float64(3.8)), (29, (5, 0), np.float64(3.8)), (71, (5, 0), np.float64(3.6))] by total [95 10 71 20 16 29 48]
layer 3 shape (12, 96, 9, 9)
0 [(37, (2, 3), np.float64(6.2)), (27, (6, 1), np.float64(5.1)), (73, (4, 3), np.float64(5.1)), (53, (6, 3), np.float64(4.8)), (26, (5, 5), np.float64(4.4)), (54, (2, 6), np.float64(3.9))] by total [27 37 78 52 38 86 26]
1 [(18, (4, 3), np.float64(13.3)), (1, (4, 4), np.float64(11.3)), (0, (5, 3), n
... [2432 more characters in messages.jsonl]
~~~~

### Step 12: Astra 6.2

I'll examine pattern scale beyond the first layer. The Fourier spectra of composite conv2 and conv3 kernels can expose preferences for broad contrast boundaries versus finer markings.

```python
# WHY: Relate class weight directions to scale and orientation of effective spatial kernels at several depths.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read())
src=r'''
def ekernels(W,k,L=1,wt=None):
 wt=bank(W,0) if wt is None else wt
 x=np.eye(len(wt[k]))[:,:,None,None]
 for i in range(k,L-1,-1):
  if i==3 and k>3:x=np.repeat(np.repeat(x,2,2),2,3)/4
  x=pull(x,wt[i],s=2 if i<=2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
 return x
def bands(e):
 l=e.sum(1)
 f=np.fft.rfft2(l,s=(96,96),axes=(-2,-1))
 p=abs(f)**2
 fy,fx=np.meshgrid(np.fft.fftfreq(96),np.fft.rfftfreq(96),indexing='ij')
 rad=np.hypot(fy,fx)
 b=np.array([0,.06,.12,.23,.37,.51,.8])
 mask=(rad[None]>=b[:-1,None,None])&(rad[None]<b[1:,None,None])
 def amp(mask):return (p[:,mask].mean(1))**.5
 t=[amp(m) for m in mask]
 # orientation contrast, phase-agnostic. positive V = vertical edge sensitivity
 t+=[amp(m&(abs(fx)>1.5*abs(fy)))-amp(m&(abs(fy)>1.5*abs(fx))) for m in mask[0:5]]
 t+=[amp(m&(abs(fx)<1.8*abs(fy))&(abs(fy)<1.8*abs(fx)))-amp(m) for m in mask[1:6]]
 return np.stack(t,1)
'''
open('/work/fq.py','w').write(src);exec(src)
d=decode(bank(W,.16),leak=.1)
np.set_printoptions(precision=1,suppress=True,linewidth=160)
for k in (1,2,3,4):
 e=ekernels(W,k)
 t=bands(e)
 a=window(d[k],.2,.8,.2,.8)
 # remove common channel offset of weight directions
 z=zcol((a-a.mean(1,keepdims=True))@zcol(t))
 print('layer',k,'     bands from low to high       V>H in 5 bands       diag vs rest in 5 bands')
 print(z)
```

> **Reviewer note on this step (code): allowed.** It composes linear kernels into effective kernels, which is a weight product.

**Test harness** (ran the program)

~~~~text
layer 1      bands from low to high       V>H in 5 bands       diag vs rest in 5 bands
[[ 0.5  1.9  0.7  0.4  0.4  0.5  0.4 -0.3 -1.1 -1.3 -0.7  0.8  0.7  0.2 -0.3  0.5]
 [ 0.6  0.1 -0.6 -0.7 -0.8 -0.7  0.9  0.3 -0.4 -0.4  0.3 -0.3 -0.3 -0.6 -1.   1.4]
 [ 0.7 -0.1 -0.6 -0.6 -0.7 -0.8  1.   1.2  0.5  0.2  0.5 -0.3 -0.2 -0.2 -0.5  0.2]
 [ 0.9 -1.2 -1.2 -1.1 -1.2 -1.2  0.2  0.1 -0.2 -0.   0.4 -0.7 -0.7 -0.7 -0.9  0.6]
 [-1.5 -1.   0.5  0.8  0.9  0.8 -0.3  1.1  2.4  2.4  1.1 -0.5 -0.4  0.4  1.6 -1.6]
 [-1.1 -0.1  0.9  0.9  0.8  0.8 -0.6  0.4  1.   0.7 -0.4  0.6  0.7  1.2  1.5 -1.2]
 [ 0.6  0.4 -0.2 -0.3 -0.2 -0.2 -0.1 -0.8 -1.  -0.7 -0.1 -0.2 -0.3 -0.7 -0.7  0.4]
 [ 1.  -1.  -1.6 -1.5 -1.3 -1.2  0.4 -0.3 -0.7 -0.1  1.  -1.2 -1.3 -1.4 -1.2  1.5]
 [ 0.8  1.1 -0.2 -0.4 -0.4 -0.5  1.6  1.4  0.3 -0.1  0.4 -0.2 -0.1 -0.3 -0.5  0.2]
 [-1.7  1.3  2.4  2.3  2.3  2.4 -1.9 -1.9 -1.3 -1.7 -2.9  2.8  2.8  2.6  1.6 -1.4]
 [-1.3 -1.4  0.2  0.5  0.6  0.5 -1.8 -1.5 -0.1  0.6 -0.  -0.1 -0.1  0.1  0.3 -0.8]
 [ 0.4  0.  -0.3 -0.3 -0.4 -0.4  0.2  0.4  0.5  0.6  0.6 -0.8 -0.8 -0.7 -0.   0.1]]
layer 2      bands from low to high       V>H in 5 bands       diag vs rest in 5 bands
[[ 0.  -1.3 -1.4 -0.1 -0.3 -0.5  0.4  0.6 -0.6 -0.8  1.6 -1.8 -1.3 -0.5 -0.  -0.5]
 [-1.5  0.1  0.6  0.5  0.9  1.1  0.5 -0.1 -0.7 -0.7  1.1  0.1  0.7 -0.8 -1.5  0.7]
 [-0.7  1.9  2.2  0.8  1.   1.3 -0.6 -1.   0.8  0.4 -1.3  1.3  1.3  0.5 -0.9  1.4]
 [-0.6  0.9  1.  -0.2  0.6  1.2 -0.6 -0.9 -0.  -0.8 -1.6  0.3  0.5  0.1 -1.2  1.7]
 [ 2.5  0.3 -0.9 -1.9 -2.2 -1.9  1.7  1.7  1.7  2.2 -0.6  0.1 -1.1 -0.2  2.2 -1.7]
 [-0.2 -0.9  0.2  0.4 -0.3 -0.7 -0.1 -0.   0.4  1.  -0.8  0.8  0.6  2.   1.1 -0.7]
 [ 0.2 -0.5 -1.  -0.1 -0.2 -0.2  0.1  0.4 -0.3 -0.8  1.1 -1.2 -0.8 -0.7 -0.1 -0.2]
 [ 0.   1.  -0.1 -0.7  0.4  1.2 -0.3 -0.5 -1.  -1.7 -0.2 -0.5 -0.2 -1.3 -0.7  1. ]
 [-0.4  0.2  0.4  0.5  0.4  0.5 -1.2 -0.8 -0.1  0.2  0.6  0.6  0.4 -0.2 -0.3  0.6]
 [-0.9 -1.8 -0.3  1.8  1.1 -0.4 -1.8 -1.4 -2.  -0.3  0.4  0.4  1.1  1.6  0.6 -1. ]
 [ 0.3  0.6  0.5  0.8  0.4 -0.3 -0.   0.1  0.6  0.5 -1.   1.3  0.7  0.8  0.1 -0.5]
 [ 1.3 -0.3 -1.2 -1.7 -1.8 -1.2  1.8  2.   1.5  0.8  0.6 -1.5 -1.9 -1.3  0.7 -0.7]]
layer 3      bands from low to high       V>H in 5 bands       diag vs rest in 5 bands
[[-0.2 -1.5 -1.5 -0.6 -0.3 -1.6  1.1 -0.3 -1.5 -1.2 -0.2 -1.1  1.2  1.8  1.1 -1.2]
 [-1.6  1.   1.   2.   1.4  1.1 -0.5  1.2 -0.3 -0.6 -0.1 -0.4  0.7 -0.6 -0.9  0.7]
 [ 0.4  0.9  0.9 -1.  -0.8  0.2 -1.5 -1.6  1.4  0.7  0.4  0.9 -1.  -0.4  0.   1.3]
 [-1.   0.9  0.8 -1.2 -0.3 -0.2 -1.2 -1.1  1.   0.3 -0.8  0.6 -0.3  0.7 -0.2  1.2]
 [ 2.1 -1.  -0.6 -0.5 -2.  -1.3  1.6  1.1  0.9  1.9  1.  -0.9 -1.8 -2.2  2.  -2. ]
 [ 0.4  0.9  0.8 -0.3  0.3  1.1  0.2  0.4  0.9  0.7 -0.8  2.1 -1.  -0.7 -1.6  0.5]
 [-0.3 -0.9 -0.8  0.2  0.3 -0.6  0.6 -0.1 -1.1 -0.9 -0.2 -0.8  1.1  1.1  0.4 -0.7]
 [-1.4  0.6  1.   1.3  1.3  1.   0.1 -0.5 -0.7 -0.3  1.1  0.   1.8  0.5 -0.2  0.1]
 [ 0.9  0.4  0.4 -0.3 -0.6  0.2 -0.7 -1.1  0.6  0.4  1.1  0.8 -0.4 -0.7  0.2  0.2
... [1413 more characters in messages.jsonl]
~~~~

### Step 13: Astra 6.2

I'll examine the attention direction as a reference for interpreting the spatial origin of the templates; it isn't necessarily the center of the animal.

```python
# WHY: Compare attention weights to the class directions at the pool, and backproject the standalone attention weight as a spatial reference.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/pic.py').read())
from scipy.ndimage import gaussian_filter
q=W['attn_q']
print('attention positive count, top/bottom and weights:',sum(q>0),np.argsort(q)[-10:],np.round(np.sort(q)[-10:],2),np.argsort(q)[:10],np.round(np.sort(q)[:10],2))
a=rev(W,leak=1)[6][:,:,0,0]
print('correlation of head direction with attention',np.corrcoef(a,q)[-1,:-1].round(2))
wt=bank(W,.16)
def just(x,leak):
 x=x.reshape(1,-1,1,1)
 for i in range(6,1,-1):
  x=np.maximum(x,0)+np.minimum(x,0)*leak
  x=pull(x,wt[i],s=2 if i==2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
  if i==4:x=np.repeat(np.repeat(x,2,2),2,3)/4
 return pull(np.maximum(x,0)+np.minimum(x,0)*leak,wt[1],s=2)
z=maps(low(np.concatenate([just(q,1),just(q,0.2)])))
z=(z+z[:,:,:,::-1])/2
ascii(z)
```

> **Reviewer note on this step (code): allowed.** It backprojects attn_q, a weight vector.

**Test harness** (ran the program)

~~~~text
attention positive count, top/bottom and weights: 110 [ 66  98 108   4  15 114  10 122  14 109] [0.08 0.08 0.09 0.09 0.09 0.1  0.11 0.11 0.12 0.13] [ 82 126  87 119  77   3  58  57  84   5] [-0.25 -0.19 -0.16 -0.13 -0.05 -0.04 -0.03 -0.03 -0.03 -0.02]
correlation of head direction with attention [-0.3  -0.03  0.19  0.09 -0.03  0.17 -0.24 -0.02 -0.01 -0.    0.11 -0.07]
unit 0 means [ 0. -0. -0.]
=-=++**+++**++=-=   ==---=+++++=---==   ++++**#####**++++
---=+*******+=---   +=-:::-===-:::-=+   +***##%%%%%##***+
---===+++++===---   +=-.  .:::.  .-=+   +****#######****+
-=+=-::---::-=+=-   *+-.   .:.   .-+*   ++***+++++++***++
=+##+--+++--+##+=   *+=-.::-=-::.-=+*   ++*++=--:--=++*++
=*%@#++###++#@%*=   +++=-=+*#*+=-=+++   +++=-:.. ..:-=+++
=#@@@#*#%#*#@@@#=   +++*+*##%##*+*+++   +++=-.     .-=+++
=*%@%***#***%@%*=   ==+**#######**+==   +++=-.     .-=+++
=+##*=-===-=*##+=   ===++*+++++*++===   +++=-:.. ..:-=+++
++*#*=--=--=*#*++   ===+++=====+++===   +**+=-::.::-=+**+
++******#******++   =--=+*++*++*+=--=   +**++=-----=++**+
==+++*#%%%#*+++==   =--=+*##%##*+=--=   ++++==-----==++++
=--==+#%%%#+==--=   =--=+*#%@%#*+=--=   +++==-------==+++
=----=+*#*+=----=   ====+*#%@%#*+====   +++=---:::---=+++
===-:-==+==-:-===   ++++++*#%#*++++++   +++=--:::::--=+++
+++=::-=+=-::=+++   =++====+*+====++=   +++==-:::::-==+++
++++=---=---=++++   =====---=---=====   +++==---:---==+++
unit 1 means [ 0. -0. -0.]
=-=*##*+++*##*=-=   ++=--=++*++=--=++   ==-:::-----:::-==
-=+#@@@@@@@@@#+=-   **=---=====---=**   ++===+*#*#*+===++
-==*#%%%#%%%#*==-   #*=:.:::-:::.:=*#   ++++=+*****+=++++
=+**=--+*+--=**+=   #*=:    .    :=*#   +**+=========+**+
=*%#=::+#+::=#%*=   *++-   .:.   -++*   +***=--:::--=***+
=*@@*==*%*==*@@*=   +++=:::-=-:::=+++   ++*=-.     .-=*++
+#@@#**#%#**#@@#+   +=+*++++*++++*+=+   +++-:.     .:-+++
+*##***#%#***##*+   ==+***+=*=+***+==   ++=-:.......:-=++
+***+==***==+***+   ==+*++=-+-=++*+==   ++=-:. . . .:-=++
+**+=--*#*--=+**+   ===+++=-+-=+++===   +++=-. . . .-=+++
+***+=+#%#+=+***+   ====++==+==++====   +++=-:.....:-=+++
=+**++*#%#*++**+=   ====+*++*++*+====   +++=-:::::::-=+++
=++*****#*****++=   ====+**+*+**+====   +++==-------==+++
+++++**###**+++++   +++==+++*+++==+++   ++++=-------=++++
++*+===*#*===+*++   +++=----=----=+++   ++++=-:::::-=++++
++*+-::=*=::-+*++   ==+=:..:-:..:=+==   +++=-:.....:-=+++
++*#=:::-:::=#*++   ====:.......:====   ===-..  .  ..-===

[passes left 50 of 50; replies left 77 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 14: Astra 6.2

I'll combine the pool-space class and attention weight directions to see how the class contrast is arranged around the common localization cue.

```python
# WHY: Backproject a common attention component plus each class's independent pool-space weight contrast, preserving common spatial offsets.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read())
src=r'''
def rg(x):
 return (x**2).mean()**.5+1e-16
def unitr(x,axis=-1):
 return x/((x**2).mean(axis,keepdims=True)**.5+1e-16)
def poolseed(wt,W,lam=.16,pre=.20,ac=.85,leak=.2):
 h=wt[8]
 h=np.maximum(0,h)+leak*np.minimum(0,h)
 h-=h.mean(0)
 v=rebase(h@wt[7],pre,rel=lam)
 # relative to typical class norm, allow equal class contributions
 v=unitr(v)*.7+v/rg(v)*.3
 q=W['attn_q'][None,:]
 return v+ac*unitr(q)
def decpool(wt,v,leak=.15,cent=0):
 def gate(x):
  x=x-cent*x.mean(0,keepdims=True)
  return np.maximum(0,x)+leak*np.minimum(x,0)
 x=gate(v)[:,:,None,None];d={6:x}
 for i in (6,5,4,3,2):
  x=pull(x,wt[i],s=2 if i==2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
  if i==4:x=np.repeat(np.repeat(x,2,2),2,3)/4
  x=gate(x);d[i-1]=x
 d[0]=pull(x,wt[1],s=2)
 return d
'''
open('/work/att.py','w').write(src);exec(src)
wt=bank(W,.22,ex1=.18)
v=poolseed(wt,W)
d=decpool(wt,v,cent=.25)
# color and texture maps retaining common spatial effects but not common mean over center
D=descriptors(W); keys=['Lum','Warm','Grass','AbsLum','AC','bias','H/V','AbsG','AbsWarm']
A=zcol(np.stack([D[k] for k in keys],1))
T=A@np.linalg.inv(A.T@A/len(A)+.8*np.eye(A.shape[1]))
z=(d[1].transpose(0,2,3,1)@T).transpose(0,3,1,2)
from scipy.ndimage import gaussian_filter
z=gaussian_filter(z,(0,0,1.2,1.2))
z=(z+z[:,:,:,::-1])/2
# correct for the RF envelope in the common DC
env=gaussian_filter(d[1].mean((0,1)),2)
z-=env[None,None]*((z.sum((0,2,3))/len(z))/env.sum())[None,:,None,None]
mapbatch(z,keys,[0,2,3,4,5,6,9,10],which=[0,1,2,4],step=2,n=17,glob=.4)
```

> **Reviewer note on this step (code): allowed.** It backprojects weight-derived pool directions.

**Test harness** (ran the program)

~~~~text
       Lum               Warm             Grass               AC       
unit 0
==-------------== =======---======= =====--:::--===== ==--::::-----====
=-:::::...:::::-= ==-------------== ===--:.. ..:--=== ==-:::::------===
-:.:::::::::::::- ----===+=====---- ===--::...::--=== ==--:::---=---===
-:.::-------::.:- ---=++*****++=--- ===--:::::::--=== ==-----=+++======
--:-=========-:-- ---+*#%%@%%#*+--- ===---=====---=== ==---=++***++====
---=+++++++++=--- --=+#%%@@@%%#+=-- =++===+++++===++= =====++*###*+====
=-==+++++++++==-= ===*##%%%%%##*=== =====+++++++===== =====+*#####++===
===+++++++++++=== ===*##%###%##*=== =====+++=+++===== ====+*###%%#*+===
--=+++++++++++=-- ===*##%###%##*=== =====++===++===== ====+*###%%#*+===
--=+++++++++++=-- ===*##%###%##*=== ==-==++===++==-== ====+*###%%#*+===
--=+++++++++++=-- ===+*#######*+=== =---=+=====+=---= ====+*###%%#*+===
--=+++**+**+++=-- ==++*********++== =---=========---= ==-=+****###+=-==
--=+++++++++++=-- ++++++++=++++++++ ==--=========--== =====+******+====
====+++++++++==== +++++===-===+++++ ==-===========-== =====+++++*++====
=--====--=====--= +++====---====+++ ========+======== =========++++====
=-----:::::-----= ++===-------===++ +=======+=======+ +=========++====+
==--:::::::::--== +===---------===+ +===============+ +===============+
unit 2
=++*+++===+++*++= +*************+*+ +++++++*+*+++++++ ++*#%%%@@@@@@%#*+
=+*###########*+= ****++=---=++**** ****#%@@%@@%#**** ++*#%%%%%%%@@%#*+
+**###########**+ **++=:.. ..:=++** ***#%@@@@@@@%#*** ++**##***##%%##*+
+*###***##**###*+ **++:.     .:++** ***##%@@@@@%##*** ++*+++===+******+
+*#%#########%#*+ ***+-:.....:-+*** ++++*#%%%%%#*++++ +++==-:::-==+++++
=+#%#########%#+= ***+=-:::::-=+*** ++==+*#####*+==++ +++=-::..:--==+++
=+*###########*+= ++++=-------=++++ ++==++*###*++==++ +++=-:::::--==+++
==+***********+== ++++==-----==++++ ++=++**###**++=++ +++=-:::::--==+++
==+***++++****+== ++++=-------==+++ =++**###%###**++= +++=--:::--===+++
==+**+++++++**+== +++==-------==+++ =++**#######**++= +++=---::--===++=
=++***++*+****++= ++++==-----==++++ =++*#########*++= ====------=======
=++***********++= +++++=======+++++ ==+**#**#**#**+== ====------=======
=++****###****++= +++++++++++++++++ ==++*********++== =====---=========
+++***********+++ +++++++++++++++++ ==++++=====++++== =++==========++==
+++++++++++++++++ +++=++++++++==+++ =====-------===== =+++====++++++++=
++++=========++++ ++=============++ ===-----------=== =+++++++++++++++=
++=============++ +===============+ ===-----------=== =+++++++++++++++=
unit 3
++++==-----==++++ +++*****+*****+++ ++====+***+====++ +++++*###%%#***++
=++**+++++++**++= ++++*+++=+++*++++ *+=++*%%#%%*++=+* +++=++***##**++++
=++***********++= +++++=--:--=+++++ ++-=+#%%%%%#+=-++ ++====+==+*++++++
==+*#########*+== ++++=-:...:-=+=++ ++-=+*%%%%%*+=-++ ++=----::-====+++
==+####%%%####+== ++++=-:::::-=++++ +=:-+*#%%%#*+-:=+ ++=-::...:---==++
==+#####%#####+== *++++=-:::-=++++* +=:-=+*###*+=-:=+ +==-:.....:---=++
-=+*#########*+=- *++*+=---
... [6998 more characters in messages.jsonl]
~~~~

### Step 15: Astra 6.2

I'll look for facets within a class rather than just its mean direction. For this, I'll use the class affinities of individual conv6 channels and summarize the color and texture arrangements in those channels' own weight templates.

```python
# WHY: Associate individual conv6 kernels with classes in head weight space, and summarize each kernel's separately backprojected motif.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/att.py').read())
np.set_printoptions(precision=1,suppress=True,linewidth=165)
wt=bank(W,.16)
v=poolseed(wt,W,ac=0,pre=.2)
# include weight alignment through the next lower bank to smooth affinity noise
w=W['conv6_w'].reshape(128,-1)
c=w@w.T
vv=v+.26*v@c/c.diagonal().mean()
vv=vv-vv.mean(0)
# deproject each conv6 filter without mixing the channel motifs together
d=decpool(wt,np.eye(128),leak=.15,cent=.6)
z,k=descmaps(W,d,s=1)
# compress the spatial region into local measurements
F=np.stack([z[:,j,6:18,14:32].mean((1,2)) for j in [0,1,2,6]]+
           [z[:,j,18:30,14:32].mean((1,2)) for j in [0,1,2,6]]+
           [z[:,j,30:40,14:32].mean((1,2)) for j in [0,1,2,6]],1)
F=zcol(F);np.savez('/work/ch6.npz',z=z,v=vv,F=F)
print('Each row: up(Y,R-B,G,AC), mid(...), down(...)')
for u in [0,2,3,4,5,6,9,10]:
 p=vv[u]-.7*np.max(np.delete(vv,u,axis=0),axis=0)
 idx=p.argsort()[-4:][::-1]
 print('unit',u,'kernels',idx,'rel affinity',p[idx].round(2))
 print(F[idx])
```

> **Reviewer note on this step (code): allowed.** It backprojects individual conv6 filters.

**Test harness** (ran the program)

~~~~text
Each row: up(Y,R-B,G,AC), mid(...), down(...)
unit 0 kernels [119 123  37  74] rel affinity [6.  3.4 3.2 2.3]
[[-3.7 -1.5  0.4 -0.5  0.3  0.7  0.6  1.7 -0.7 -1.4  0.8  0.7]
 [-2.5 -0.7 -1.3 -0.   1.1  0.4  1.5  0.5  0.3 -0.8  0.3  0.3]
 [ 0.6  1.5 -0.1  0.4  0.3  0.4  0.1  1.2 -1.2 -0.4 -0.6  0.9]
 [ 0.8  2.2 -0.6 -0.2  1.1  1.4 -0.7 -0.7 -0.5 -1.5  0.5 -0.6]]
unit 2 kernels [102   5  69  66] rel affinity [3.6 2.8 2.8 2.6]
[[ 1.4 -0.3 -0.3 -0.8  0.4 -0.4  0.1 -1.   0.4  0.8 -0.9 -0.5]
 [ 0.5 -0.7  0.2 -1.   1.  -0.1  1.3 -0.9  0.2 -0.3  0.1  0.3]
 [ 0.2 -0.9  1.  -1.   1.   0.1  0.3 -1.2  0.9  0.8 -0.5 -0.4]
 [ 0.4 -0.4  1.1  1.3  1.  -0.6  1.2  0.1  0.6 -1.   1.5  1.3]]
unit 3 kernels [59 83  4 61] rel affinity [4.6 3.5 3.5 3.4]
[[ 0.4  0.2  0.  -0.7  0.9  0.1  0.1 -1.2  0.1 -1.1  0.  -0.4]
 [ 1.3 -0.1 -0.1 -0.7  0.6 -0.5  0.8 -1.3 -0.   0.3 -0.6 -0.5]
 [ 0.2  0.2  0.8  2.5  0.1 -0.3  0.4  0.   0.8 -0.2  0.9  0.1]
 [ 0.9 -0.2 -0.1  0.   0.3 -0.4  0.  -1.1  0.8  0.8 -0.5 -0.9]]
unit 4 kernels [ 85 116  72  75] rel affinity [6.5 5.5 5.3 5.1]
[[ 1.1 -0.1  1.  -0.6 -2.  -1.5 -1.  -0.2 -0.9  0.2  1.4 -0.3]
 [ 0.7  0.9 -1.1 -0.1 -0.6 -0.3 -1.5  0.1 -2.4 -1.2 -1.1  0.5]
 [ 0.8  0.7 -0.3 -0.4 -2.1 -1.  -1.4 -0.1 -2.5 -1.  -0.4  0.9]
 [ 0.5  0.9 -1.7 -0.7 -1.3 -0.5 -1.1 -0.2 -0.8  0.9  1.1 -0.5]]
unit 5 kernels [ 6 45 51 92] rel affinity [6.  5.1 4.1 3.8]
[[-2.3 -2.6 -0.9  2.5  1.   1.  -0.1  0.6  0.8  0.   1.3  1.8]
 [-0.8 -1.4  0.1  1.7 -0.2 -0.6  0.6 -0.4  0.8  1.  -0.1 -0.1]
 [-1.6 -1.7  0.2  1.5  1.6 -0.6  2.3 -0.3  1.  -0.3  1.3  2.8]
 [-1.9 -1.7  0.4  1.9  1.2 -0.1  1.6 -0.7  0.5 -0.3 -0.1  1.7]]
unit 6 kernels [40 58 52 84] rel affinity [2.9 2.8 2.2 2.2]
[[ 0.8  0.4 -0.4 -0.5  0.3  1.4 -2.4 -0.6 -0.7  0.  -1.8 -1.4]
 [-0.1  0.6 -0.5 -0.8 -1.  -0.1  0.1 -1.   0.6  1.4  0.1 -0.9]
 [ 0.7  1.7 -0.7 -0.   0.9  1.4 -0.5 -0.1 -0.8 -1.2  0.5 -0.6]
 [ 0.6  2.1  0.2 -0.1 -0.3  0.9 -0.9  1.2 -2.4 -2.3  1.4  2.1]]
unit 9 kernels [24 68 79 43] rel affinity [5.  4.1 3.4 3.3]
[[-0.4 -0.1  0.4 -1.1  0.7  1.6  0.4  2.2  0.1 -1.   0.4  0.5]
 [-0.6  1.3 -0.9 -0.4  1.1  1.6  1.5  2.6 -0.3 -1.8  0.2  1.1]
 [-0.5  0.5 -0.6 -1.3 -0.   1.8  0.1  1.2  1.1 -1.7  1.3  0.7]
 [-1.  -0.6 -1.  -0.2  0.7  1.7  0.8  3.5  0.2 -0.7  0.6  1.8]]
unit 10 kernels [60  9 47 17] rel affinity [3.4 2.9 2.9 2.7]
[[-0.3 -0.1 -0.1 -0.6  0.5  0.2  1.4  0.3  1.   0.2  1.2  1.8]
 [-1.8 -1.6 -1.5  0.4  0.8  1.7  1.1 -0.3  0.6 -0.1  0.2  0.2]
 [-0.  -0.4 -1.   0.  -2.  -2.1 -0.8  0.3  0.9  1.7  0.4 -0.1]
 [ 1.   0.3  2.2  0.6  0.  -1.1 -0.7  0.6  0.2  1.4 -0.  -0.3]]

[passes left 50 of 50; replies left 75 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 16: Astra 6.2

I'll use the folded batch normalization to estimate a metric for comparing first-layer kernels. If the BN gains stayed near one, kernels with different DC and edge selectivity should have comparable energies in a suitable spatial/color metric.

```python
# WHY: Use folded weight-row Gram equations (and the bias/DC equations) to estimate a low-complexity natural color and spatial kernel metric.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=160)
src=r'''
import numpy as np
from scipy.optimize import nnls
def inpmetric(W,N=128,lam=.08):
 k=W['conv1_w']
 # orthogonal luminance and chromatic axes for the filter metric
 p=np.array([[1.,1,1],[1,0,-1],[-.5,1,-.5]])
 p/=np.linalg.norm(p,axis=1,keepdims=True)
 proj=np.einsum('ocij,ac->oaij',k,p)
 f=np.fft.fft2(proj,s=(N,N),axes=(-2,-1))
 fx=np.fft.fftfreq(N)*N
 fy,fx=np.meshgrid(fx,fx,indexing='ij')
 r=np.hypot(fy,fx)
 # exponentially decaying correlation basis over several length scales
 ls=[.0,.8,2.5,9,35]
 # wrapped exponential defined instead by normalized positive spectra
 fq=(np.sin(np.pi*fx/N)**2+np.sin(np.pi*fy/N)**2)*4
 sp=np.stack([(1+v*v*fq)**-1.5 for v in ls])
 sp/=sp.mean((1,2),keepdims=True)
 gr=np.einsum('oaxy,lxy->oal',abs(f)**2,sp)/N**2
 g=gr.reshape(len(k),-1)
 # ridge prior mildly favors smoother luminance and less chromatic noise
 prior=np.array([[.01,.05,.15,.9,1.45],[.0008,.003,.035,.14,.13],[.0006,.002,.01,.035,.035]]).flatten()
 targ=np.ones(len(k))
 # fit magnitudes by weight-only equal gain assumption
 val=nnls(np.r_[g,np.diag(lam/(.16+prior))],np.r_[targ,lam*prior/(.16+prior)])[0].reshape(3,len(ls))
 C=np.einsum('al,lxy,ai,aj->xyij',val,sp,p,p)
 return C,val,g@val.flatten()
'''
open('/work/metric.py','w').write(src);exec(src)
C,val,en=inpmetric(W)
dc=W['conv1_w'].sum((2,3));b=W['conv1_b']
mu=np.linalg.lstsq(dc,-b,rcond=None)[0]
print('mean estimate R,G,B',mu,'residual',np.std(b+dc@mu))
print('estimated variances by scale (lum, red-blue, excess-green)',val)
print('total color metric',C.mean((0,1)))
print('implied conv1 weight energies',en)
```

> **Reviewer note on this step (code): allowed.** Both fits use weight-derived quantities and a constant target, not network behavior.

**Test harness** (ran the program)

~~~~text
mean estimate R,G,B [-0.064 -0.198 -0.404] residual 0.062010895578571215
estimated variances by scale (lum, red-blue, excess-green) [[0.    0.    0.    0.535 3.096]
 [0.    0.    0.    0.05  0.141]
 [0.    0.    0.    0.    0.046]]
total color metric [[1.313 1.195 1.123]
 [1.195 1.241 1.195]
 [1.123 1.195 1.313]]
implied conv1 weight energies [1.176 0.943 1.044 0.737 1.074 1.172 0.918 0.863 0.984 0.98  1.139 0.803 0.712 1.181 0.743 0.998 0.809 0.956 1.403 1.083 0.922 1.09  1.034 0.93  0.91  1.148
 1.053 1.017 0.786 0.924 0.653 0.965]

[passes left 50 of 50; replies left 74 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 17: Astra 6.2

I'll check the analogous mean constraints between adjacent convolution banks. In particular the positive residual path into conv5 suggests it shouldn't be treated the same as a plain zero-centered layer.

```python
# WHY: Compare folded-bias/DC weight equations with typical channel means to quantify layer-dependent scaling and skip-path offsets.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
src=r'''
def effdc(W,i):
 k=W['conv%d_w'%i]
 sizes=[0,64,32,16,8,8,8]
 N=sizes[i];s=2 if i<=2 else 1
 d=2 if i==3 else 1
 def valid(k):
  coords=np.arange((N+s-1)//s)[:,None]*s+np.arange(k)*d-k//2*d
  return ((coords>=0)&(coords<N)).mean(0)
 m=np.einsum('ocij,i,j->oc',k,valid(k.shape[-2]),valid(k.shape[-1]))
 if i==4:
  y=np.zeros((96,96))
  for g in range(4):y[g*24:g*24+24,g*24:g*24+24]=m[g*24:g*24+24]
  m=y
 return m
def estmean(W,i,prior,ridge=.4):
 D=effdc(W,i)
 b=W['conv%d_b'%i]
 p=np.broadcast_to(prior,(D.shape[1],))
 R=np.linalg.solve(D.T@D+ridge**2*np.eye(len(p)),D.T@(-b-D@p))
 return p+R,b+D@(p+R)
'''
open('/work/fold.py','w').write(src);exec(src)
for i,pr in enumerate([0,.4,.4,.95,1.2,.4],start=1):
 mu,B=estmean(W,i,pr)
 print('conv',i,'implied mean quantiles of preceding conv',np.percentile(mu,[0,10,25,50,75,90,100]),'mean/std folded offset after cancellation',B.mean().round(2),B.std().round(2),'before',np.std(W['conv%d_b'%i]+effdc(W,i)@np.full(len(mu),pr)).round(2))
```

> **Reviewer note on this step (code): allowed.** It estimates means from folded biases and weights only.

**Test harness** (ran the program)

~~~~text
conv 1 implied mean quantiles of preceding conv [-0.4  -0.36 -0.3  -0.19 -0.12 -0.08 -0.05] mean/std folded offset after cancellation -0.06 0.06 before 0.27
conv 2 implied mean quantiles of preceding conv [0.22 0.25 0.28 0.31 0.36 0.41 0.49] mean/std folded offset after cancellation -0.02 0.05 before 0.17
conv 3 implied mean quantiles of preceding conv [0.13 0.21 0.25 0.33 0.39 0.43 0.52] mean/std folded offset after cancellation -0.02 0.04 before 0.13
conv 4 implied mean quantiles of preceding conv [0.37 0.51 0.62 0.69 0.8  0.85 1.04] mean/std folded offset after cancellation -0.02 0.05 before 0.53
conv 5 implied mean quantiles of preceding conv [0.44 0.72 0.82 0.92 0.97 1.04 1.2 ] mean/std folded offset after cancellation -0.02 0.07 before 0.35
conv 6 implied mean quantiles of preceding conv [0.26 0.31 0.35 0.38 0.4  0.44 0.47] mean/std folded offset after cancellation -0.0 0.02 before 0.1

[passes left 50 of 50; replies left 73 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 18: Astra 6.2

I'll build shifted-kernel Gram matrices, with a rectifier correlation correction between layers. This is a sample-free way to ask which filters tend to select the same motif, rather than gating a reverse direction solely by its own sign.

```python
# WHY: Compute layerwise spatial/filter Gram spectra using a folded-weight color metric, kernel overlaps, and an analytic positive-part kernel transform.
src=r'''
import numpy as np
from scipy.fft import fft2,ifft2
def layerspec(W,N=128):
 C,val,en=inpmetric(W,N)
 # mix in a shorter-range component, since first-layer supports by themselves constrain only short-range correlations
 fy,fx=np.meshgrid(np.fft.fftfreq(N),np.fft.fftfreq(N),indexing='ij')
 fq=4*(np.sin(np.pi*fx)**2+np.sin(np.pi*fy)**2)
 sf=(1+4**2*fq)**-1.5;sf/=sf.mean()
 C=(.82*C+.18*sf[:,:,None,None]*C.mean((0,1)))
 C=C.astype(np.complex64); np.save('/work/sg0.npy',C)
 prev=C;ns=N
 for l in range(1,7):
  w=W['conv%d_w'%l].astype(np.float32)
  if l==4:
   yy=np.zeros((96,96,3,3),np.float32)
   for g in range(4): yy[g*24:g*24+24,g*24:g*24+24]=w[g*24:g*24+24]
   yy[np.arange(96),np.arange(96),1,1]+=1
   w=yy
  o,c,kh,kw=w.shape
  d=2 if l==3 else 1
  base=np.zeros((ns,ns,o,c),np.float32)
  for i in range(kh):
   for j in range(kw):base[(-(i-kh//2)*d)%ns,(-(j-kw//2)*d)%ns]+=w[:,:,i,j]
  H=fft2(base,axes=(0,1))
  del base
  K=(H@prev)@np.swapaxes(H.conj(),-1,-2)
  del H
  if l<=2:
   ns//=2;K=(K[:ns,:ns]+K[:ns,ns:]+K[ns:,:ns]+K[ns:,ns:])*.25
  K=np.ascontiguousarray(K)
  sp=ifft2(K,axes=(0,1)).real.copy()
  std=np.maximum(sp[0,0].diagonal(),1e-6)**.5
  print('layer',l,'implied scale',np.percentile(std,[0,25,50,75,100]).round(2))
  sc=std**(-.85)
  K*=sc[:,None]*sc[None,:]
  np.save('/work/sg%d.npy'%l,K)
  del K
  sp/=std[:,None]*std[None,:]
  np.clip(sp,-1,1,out=sp)
  # centered ReLU kernel for normalized filter inner products
  post=(sp*(np.pi-np.arccos(sp))+np.sqrt(np.maximum(0,1-sp*sp))-1)/(2*np.pi)
  if l==4:post=.8*post+.2*sp
  if l==3:
   # local average shifted overlaps then downsample; max pooling partially shares these correlations
   po=post.copy()
   for ax in (0,1):
    po=(2*po+np.roll(po,1,ax)+np.roll(po,-1,ax))*.25
   post=.88*po[::2,::2]+.12*post[::2,::2]
   ns//=2
  del sp
  scale=std*sc
  post*=scale[:,None]*scale[None,:]
  prev=fft2(post,axes=(0,1));del post
 # store zero-lag final feature Gram for comparing FC1 channels
 return prev.mean((0,1)).real
'''
open('/work/sg.py','w').write(src)
exec(open('/work/metric.py').read());exec(src)
h=layerspec(W)
np.save('/work/sgfc.npy',h)
```
(Note that these Gram matrices do not use any concrete input.)

> **Reviewer note on this step (code): allowed.** It propagates analytic Gram kernels; no concrete input is evaluated.

**Test harness** (ran the program)

~~~~text
layer 1 implied scale [0.95 1.   1.04 1.15 1.63]
layer 2 implied scale [0.69 0.9  0.95 1.03 1.23]
layer 3 implied scale [0.82 1.04 1.1  1.19 1.64]
layer 4 implied scale [0.68 0.91 1.02 1.13 1.43]
layer 5 implied scale [0.45 0.62 0.68 0.76 1.06]
layer 6 implied scale [0.77 0.97 1.05 1.12 1.55]

[passes left 50 of 50; replies left 72 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 19: Astra 6.2

I'll now compare transposed templates using those Gram matrices to weight mutually compatible filters. I want to see if the apparent dark-head, warm-chest and patterned-coat motifs persist.

```python
# WHY: Use Gram-direction alignment to moderate reverse gates, then inspect central and surrounding chroma/texture cues.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/att.py').read())
src=r'''
from scipy.fft import fft2,ifft2
from scipy.special import expit
def gram_prod(sp,d):
 n=sp.shape[0]
 b,c,h,w=d.shape
 # multiply the weight Gram operator by the spatial readback direction
 f=fft2(d.astype(np.float32),s=(n,n),axes=(2,3)).transpose(2,3,1,0)
 q=(sp@f).transpose(3,2,0,1)
 return ifft2(q,axes=(2,3)).real[:,:,:h,:w]
def sgdec(W,slope=1.5,mix=.13,ac=.3,ex=.1,sep=.1,cen=.15):
 wt=bank(W,ex,ex1=0.)
 d={};r={}
 def mod(v,j):
  Q=gram_prod(np.load('/work/sg%d.npy'%j),v)
  # RMS per-class with a floor below the peak to avoid emphasizing tiny terms at extremities
  def normalized(T):
   s=np.mean(T*T,axis=1,keepdims=True)
   return T/(s+.28*np.max(s,(2,3),keepdims=True)+1e-24)**.5
  a=(1-mix)*normalized(Q)+mix*normalized(v)
  # skip block has positive input offset
  g=expit(slope*a+(.7 if j==4 else -.10))
  r[j]=Q
  return v*g
 B=wt[8]
 F=wt[7]
 C=np.load('/work/sgfc.npy')
 K=F@C@F.T
 h=B*expit(slope*unitr(B@K))
 v=rebase((h-cen*h.mean(0))@F,sep,rel=.3)
 v=unitr(v)+ac*unitr(W['attn_q'][None])
 for j in range(6,0,-1):
  if j==6:x=v[:,:,None,None]
  else:x-=cen*x.mean(0)
  x=mod(x,j)
  d[j]=x
  x=pull(x,wt[j],s=2 if j<=2 else 1,d=2 if j==3 else 1,group=4 if j==4 else 1)
  if j==4:x=np.repeat(np.repeat(x,2,2),2,3)/4
 d[0]=x
 return d,r
'''
open('/work/sd.py','w').write(src);exec(src)
d,r=sgdec(W)
z,k=descmaps(W,d,s=1.5)
np.set_printoptions(precision=1,suppress=True,linewidth=140)
print('central mean:',k)
print(zcol(z[:,:,12:35,14:32].mean((2,3))))
mapbatch(z,k,[0,4,5,6,9,10],which=[0,1,2,6],step=2,n=15,glob=.3)
```

> **Reviewer note on this step (code): allowed.** It gates backprojections with weight-derived Gram operators.

**Test harness** (ran the program)

~~~~text
central mean: ['Lum', 'Warm', 'Grass', 'AbsLum', 'AbsWarm', 'AbsG', 'AC', 'H/V', 'bias', 'FQ_1', 'norm']
[[ 0.8  1.   1.6 -0.8  0.  -2.1  1.3 -1.7 -1.7  2.   0.6]
 [ 0.7  1.5 -0.8 -1.5  1.5  0.7 -0.7 -0.3 -0.4 -0.8  0.5]
 [-0.3 -0.8 -0.6  0.4 -1.  -0.2 -1.1  0.9  1.3 -0.3 -1.3]
 [ 0.1 -0.3 -1.1  0.9  0.2  0.2 -1.4  0.8  1.4 -1.2 -1.4]
 [-1.3 -1.3  0.   1.6 -1.   0.3  0.5  1.   0.1  0.1 -0.2]
 [ 0.2 -1.1  0.2  0.6  0.1  1.   0.3  0.3  1.4 -0.   0.4]
 [ 0.8  0.7  0.2 -0.3  0.2 -0.5 -0.1 -0.6 -0.4 -0.  -0.2]
 [ 0.9  1.2 -1.6 -0.3  1.1  1.2 -1.5  0.1  0.1 -1.6 -0.9]
 [-0.4 -0.4  0.8 -0.8 -2.3 -0.3 -0.1  0.8 -0.1  1.1 -0.5]
 [ 0.6  0.9  2.  -0.7  1.1 -1.7  1.9 -2.1 -1.8  1.3  2.1]
 [ 0.6  0.2 -0.2 -0.8  0.1  0.8  0.5 -0.2  0.2 -0.1  1.5]
 [-2.6 -1.4 -0.5  1.8 -0.1  0.7  0.3  0.9 -0.1 -0.3 -0.5]]
      Lum             Warm           Grass             AC      
unit 0
==--:.....:--== ====-------==== ===++=====++=== ===---------===
=----:::::----= ===+++++++++=== ===+++++++++=== ===============
---====-====--- ==+**#####**+== ==++**###**++== +===+++++++===+
--=++*****++=-- ==+*#%%%%%#*+== ==+*#%@@@%#*+== ++++*#####*++++
--=+*#####*+=-- ==*#%%@@@%%#*== ==+#%@@@@@%#+== +++*#%%%%%#*+++
-==**#####**==- =+*##%%%%%##*+= ==+#%@@@@@%#+== ++**#%@@@%#**++
==+*###*###*+== =+*#########*+= ==+*%%%%%%%*+== ++*#%@@@@@%#*++
==+*###*###*+== =+*#########*+= ==+*#%%#%%#*+== ++*#%@@@@@%#*++
==+#########+== =+*#########*+= ==+*#######*+== =++*#%@@@%#*++=
==*####*####*== =+**#######**+= ===**#***#**=== ==+*#%%%%%#*+==
==*####*####*== ++***********++ ===+*******+=== ==++*#####*++==
==*###***###*== ++****+++****++ =-=+**+++**+=-= ===++*****++===
==+****+****+== +++++++++++++++ =-=++*+++*++=-= ===+++++++++===
--=+++++++++=-- ++++++===++++++ ===+++++++++=== +===+++++++===+
---=========--- +++=========+++ ===+++++++++=== ++===========++
unit 4
******+++****** ++++=======++++ ****+=====+**** **+=========+**
*************** +++++++++++++++ ###*+==-==+*### #**+++++++++**#
*##*********##* +=++++***++++=+ %%#*+=====+*#%% ###**++*++**###
##***+++++***## ======+++====== %%#*+=====+*#%% %%%##*****##%%%
##**+++=+++**## =-------------= @@%**+++++**%@@ %@%#########%@%
##*+==---==+*## =--:::...:::--= @@#*+++++++*#@@ %%%#########%%%
##*+=-:::-=+*## =-::..   ..::-= @%#*+++++++*#%@ %%#*********#%%
##*=-:::::-=*## =-::..   ..::-= %#*++=====++*#% %%#**+***+**#%%
#*+-:.....:-+*# =--::.   .::--= #*+=========+*# %##*+++++++*##%
**=-:.   .:-=** ----:.....:---- #*+==-----==+*# ##*+++++++++*##
++-:.     .:-++ ----::...::---- *+===========+* ***++=====++***
+=-..     ..-=+ ----:::.:::---- **+=========+** **+++==+==+++**
+=-:.......:-=+ -----:::::----- ***+++++++++*** +++++=+++=+++++
++==-------==++ =============== *************** +++++++++++++++
++++++***++++++ ==+++++*+++++== *##*********##* +++++++++++++++
unit 5
:::-+*#%#*+-::: ====+++++++==== =-. :+#@#+: .-= =+#%@@@@@@@%#+=
-:.:::---:::.:- ==-::.....::-== +=: .-+++-. :=+ -=*%%@@@@@%%*=-
=-:.       .:-= +=-.       .-=+ *+=::::-::::=+* --=*##%%%##*=--
+
... [3746 more characters in messages.jsonl]
~~~~

### Step 20: Astra 6.2

I'll compare the spatial structure of the class directions after suppressing channelwise DC, to see which similarities to the anchors remain when gross coat color is less influential.

```python
# WHY: Compute class correlations in spatially varying versus constant parts of intermediate weight directions, including attenuated leading PCs.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read())
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def corr(z):
 z=z.reshape(len(z),-1);z=z-z.mean(0)
 z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-16)
 return z@z.T
def pc(z,drop):
 v=z.reshape(len(z),-1);v=v-v.mean(0)
 u,s,h=np.linalg.svd(v,full_matrices=False)
 return (u[:,drop:]*s[drop:])@h[drop:]
d=decode(bank(W,.16),leak=.3)
z=d[3][:,:,::2,::2];z=(z+z[:,:,:,::-1])*.5
sp=z-z.mean((2,3),keepdims=True)
dc=z.mean((2,3))
for k,x in [('fc-dc3',pc(W['fc2_w'],2)),('mid-dc',dc),('mid-spatial',sp),('mid-spatial,-pc2',pc(sp,2))]:
 print(k);print(corr(x))
```

> **Reviewer note on this step (code): allowed.** It computes correlations of weight-derived templates.

**Test harness** (ran the program)

~~~~text
fc-dc3
[[ 1.   -0.39 -0.18  0.04  0.02  0.12  0.05 -0.25 -0.1   0.05 -0.54  0.03]
 [-0.39  1.   -0.32 -0.01 -0.17  0.24 -0.29 -0.03 -0.21 -0.23  0.11  0.16]
 [-0.18 -0.32  1.   -0.32  0.15 -0.34  0.16 -0.07  0.13  0.08  0.36 -0.29]
 [ 0.04 -0.01 -0.32  1.    0.43 -0.17  0.09 -0.33 -0.42  0.33 -0.1  -0.23]
 [ 0.02 -0.17  0.15  0.43  1.   -0.74  0.21  0.17 -0.09  0.06 -0.39 -0.2 ]
 [ 0.12  0.24 -0.34 -0.17 -0.74  1.    0.02 -0.2  -0.06 -0.04  0.11 -0.28]
 [ 0.05 -0.29  0.16  0.09  0.21  0.02  1.   -0.2   0.03 -0.23 -0.37 -0.14]
 [-0.25 -0.03 -0.07 -0.33  0.17 -0.2  -0.2   1.   -0.25 -0.42  0.04  0.34]
 [-0.1  -0.21  0.13 -0.42 -0.09 -0.06  0.03 -0.25  1.    0.06  0.09 -0.22]
 [ 0.05 -0.23  0.08  0.33  0.06 -0.04 -0.23 -0.42  0.06  1.   -0.17 -0.34]
 [-0.54  0.11  0.36 -0.1  -0.39  0.11 -0.37  0.04  0.09 -0.17  1.   -0.15]
 [ 0.03  0.16 -0.29 -0.23 -0.2  -0.28 -0.14  0.34 -0.22 -0.34 -0.15  1.  ]]
mid-dc
[[ 1.   -0.18 -0.46 -0.21 -0.12 -0.62  0.84  0.1   0.06  0.29 -0.53  0.23]
 [-0.18  1.   -0.35 -0.13 -0.41 -0.04  0.07  0.18 -0.29  0.02  0.34  0.05]
 [-0.46 -0.35  1.    0.81 -0.02  0.25 -0.68 -0.03  0.24 -0.42 -0.25 -0.36]
 [-0.21 -0.13  0.81  1.   -0.18  0.01 -0.43  0.12 -0.11 -0.38 -0.33 -0.27]
 [-0.12 -0.41 -0.02 -0.18  1.   -0.08 -0.23 -0.26 -0.19 -0.1  -0.17  0.42]
 [-0.62 -0.04  0.25  0.01 -0.08  1.   -0.62 -0.42 -0.02 -0.2   0.45 -0.17]
 [ 0.84  0.07 -0.68 -0.43 -0.23 -0.62  1.    0.31 -0.04  0.34 -0.19  0.06]
 [ 0.1   0.18 -0.03  0.12 -0.26 -0.42  0.31  1.    0.04 -0.42 -0.2  -0.24]
 [ 0.06 -0.29  0.24 -0.11 -0.19 -0.02 -0.04  0.04  1.   -0.15 -0.31 -0.05]
 [ 0.29  0.02 -0.42 -0.38 -0.1  -0.2   0.34 -0.42 -0.15  1.    0.34 -0.17]
 [-0.53  0.34 -0.25 -0.33 -0.17  0.45 -0.19 -0.2  -0.31  0.34  1.   -0.36]
 [ 0.23  0.05 -0.36 -0.27  0.42 -0.17  0.06 -0.24 -0.05 -0.17 -0.36  1.  ]]
mid-spatial
[[ 1.    0.16 -0.5  -0.34 -0.11 -0.33  0.71  0.07 -0.29  0.4  -0.12 -0.05]
 [ 0.16  1.   -0.4  -0.18 -0.28 -0.31  0.28  0.51 -0.29  0.06  0.12 -0.18]
 [-0.5  -0.4   1.    0.87 -0.29  0.27 -0.67 -0.03  0.44 -0.52 -0.5  -0.18]
 [-0.34 -0.18  0.87  1.   -0.35  0.09 -0.57  0.17  0.22 -0.5  -0.58 -0.15]
 [-0.11 -0.28 -0.29 -0.35  1.   -0.28  0.01 -0.29 -0.12  0.01  0.09  0.6 ]
 [-0.33 -0.31  0.27  0.09 -0.28  1.   -0.43 -0.35 -0.02 -0.34 -0.06 -0.06]
 [ 0.71  0.28 -0.67 -0.57  0.01 -0.43  1.    0.12 -0.41  0.45  0.22 -0.08]
 [ 0.07  0.51 -0.03  0.17 -0.29 -0.35  0.12  1.   -0.03 -0.28 -0.22 -0.2 ]
 [-0.29 -0.29  0.44  0.22 -0.12 -0.02 -0.41 -0.03  1.   -0.11 -0.16 -0.17]
 [ 0.4   0.06 -0.52 -0.5   0.01 -0.34  0.45 -0.28 -0.11  1.    0.44 -0.31]
 [-0.12  0.12 -0.5  -0.58  0.09 -0.06  0.22 -0.22 -0.16  0.44  1.   -0.15]
 [-0.05 -0.18 -0.18 -0.15  0.6  -0.06 -0.08 -0.2  -0.17 -0.31 -0.15  1.  ]]
mid-spatial,-pc2
[[ 1.   -0.09 -0.26 -0.07 -0.39  0.49  0.55 -0.08 -0.19  0.11 -0.5  -0.1 ]
 [-0.09  1.   -0.6  -0.33 -0.43  0.61  0.01  0.41 -0.3  -0.18  0.15 -0.18]
 [-0.26 -0.6   1.    0.3   0.39 -0.78 -0.19 -0.7   0.3   0.33  0.18 -0.06]
 [-0.07 -0.33  0.3   1.    0.
... [724 more characters in messages.jsonl]
~~~~

### Step 21: Astra 6.2

I'll check for asymmetric kernel support at conv6. A motif that appears at the extreme top of a readback may be a cue seen from an attention location well below the animal.

```python
# WHY: Compare signed mass and magnitude of class-associated kernel coefficients at each vertical offset of conv6, as evidence for off-center localization.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read());exec(open('/work/fold.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=145)
v=poolseed(bank(W,.12),W,pre=.2,ac=0)
q=np.maximum(0,v)+.2*np.minimum(0,v)
q-=q.mean(0)
k=W['conv6_w'][:,:,:,0]
m,_=estmean(W,6,.4)
print('vertical offset DC masses of selected class kernels (scaled to RMS one over this array)')
mass=np.einsum('uc,cid,i->ud',q,k,m)
print(mass/(mass**2).mean()**.5)
x=np.einsum('uc,cid->udi',q,k)
print('magnitude by offset (normalized within unit)')
T=(x**2).mean(-1)**.5
print(T/T.mean(1,keepdims=True))
print('most specific filters: individual DC masses by offset, RMS-normalized')
a=np.load('/work/ch6.npz');v=a['v']
for u in [2,3,4,5,10,11]:
 p=v[u]-.7*np.max(np.delete(v,u,axis=0),axis=0)
 ix=p.argsort()[-3:][::-1]
 T=np.einsum('cid,i->cd',k[ix],m)
 print(u,ix,'\n', T/(T**2).mean(1,keepdims=True)**.5)
```

> **Reviewer note on this step (code): allowed.** It combines kernels with weight-estimated means.

**Test harness** (ran the program)

~~~~text
vertical offset DC masses of selected class kernels (scaled to RMS one over this array)
[[-1.51 -1.32 -1.23 -1.3  -1.6  -0.81 -0.98]
 [-0.69 -0.43 -0.72 -0.51 -0.72 -1.09 -0.98]
 [ 2.08  0.79  0.51  1.08  1.56  0.75 -0.49]
 [ 0.68 -0.2  -0.08  0.69  0.87  0.03 -0.91]
 [-0.05  0.41  1.28  0.92  0.77  1.    2.53]
 [ 1.01  1.35  0.9   1.38  1.92  0.61 -0.47]
 [-1.53 -1.29 -1.45 -2.14 -2.41 -1.47 -1.  ]
 [-0.22 -0.47 -0.34  0.06 -0.19 -0.35  0.04]
 [ 0.96 -0.08 -0.71 -1.21 -0.76  0.19 -0.11]
 [ 0.79  1.23  0.6  -0.56 -0.65  0.75  0.89]
 [-0.39  0.72  1.09  1.02  0.32 -0.12  0.39]
 [-1.13 -0.7   0.14  0.58  0.88  0.5   1.1 ]]
magnitude by offset (normalized within unit)
[[1.05 0.91 1.02 1.09 1.06 0.93 0.94]
 [0.9  0.94 1.06 1.13 1.11 0.93 0.93]
 [1.3  1.15 1.07 0.94 0.84 0.82 0.88]
 [1.29 1.22 1.11 0.87 0.77 0.82 0.92]
 [0.99 0.98 0.95 0.91 0.95 1.04 1.17]
 [1.67 1.41 0.76 0.75 0.89 0.76 0.76]
 [1.04 0.91 0.96 1.03 1.09 0.97 1.01]
 [0.85 0.85 0.99 1.17 1.22 1.02 0.89]
 [1.1  1.02 1.11 1.11 0.92 0.83 0.92]
 [1.   0.95 0.98 1.06 1.14 1.06 0.81]
 [1.09 1.16 1.13 0.94 0.86 0.86 0.97]
 [0.93 0.96 0.95 0.95 1.05 1.09 1.07]]
most specific filters: individual DC masses by offset, RMS-normalized
2 [102   5  69] 
 [[ 1.86  0.94 -0.28  1.17 -0.13 -0.93 -0.56]
 [-1.07 -0.96 -0.82 -1.03 -0.79 -0.56 -1.51]
 [ 2.2   0.19 -0.43 -0.97 -0.06 -0.47 -0.88]]
3 [59 83  4] 
 [[-0.89 -0.38 -0.62 -1.47 -0.59 -0.24  1.77]
 [ 0.18 -0.26  0.11 -0.17  0.56 -0.43 -2.52]
 [ 0.17  0.14 -0.66 -1.16  0.01  1.23  1.91]]
4 [ 85 116  72] 
 [[ 1.31  0.26  0.4   0.18 -1.1  -1.95 -0.19]
 [-0.82 -0.42  0.22  0.03  0.44  0.95  2.24]
 [-0.52  0.35  0.84  0.15  0.77  0.13  2.3 ]]
5 [ 6 45 51] 
 [[ 0.55 -0.34 -1.1  -0.74 -0.34 -0.26 -2.15]
 [ 0.92  1.25  1.26  1.06  1.26  0.54 -0.  ]
 [ 1.49  1.33  0.57  0.48  1.47  0.56  0.03]]
10 [60  9 47] 
 [[-1.16 -1.28 -0.02  0.55  0.16 -0.75 -1.76]
 [-0.17 -0.57 -0.57  0.16  0.76 -1.52 -1.85]
 [-1.49  1.19  0.44  0.32  0.3   0.48  1.66]]
11 [ 38  13 100] 
 [[ 0.36 -0.13 -0.38 -0.89  0.66  1.29  1.95]
 [-1.29 -0.5  -0.18 -1.07 -0.79 -0.01  1.81]
 [-0.34  0.16  0.5  -0.51  0.53  0.76  2.34]]

[passes left 50 of 50; replies left 69 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 22: Astra 6.2

I'll compare local mid-level motifs across units, allowing their positions to differ. That should help distinguish, for example, a pale coat region from a green background region.

```python
# WHY: Measure cross-class cosine similarity of regions in spatial kernel backprojections, distinguishing body, upper patch and flanks.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read())
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
src=r'''
def localbank(W,l=3,ex=.14):
 wt=bank(W,ex,ex1=0)
 v=poolseed(wt,W,pre=.17,ac=.15)
 x=v[:,:,None,None]
 for j in range(6,l,-1):
  x-=.8*x.mean(0)
  x=np.maximum(0,x)+.3*np.minimum(x,0)
  x=pull(x,wt[j],d=2 if j==3 else 1,group=4 if j==4 else 1)
  if j==4 and l<3:x=np.repeat(np.repeat(x,2,2),2,3)/4
 return x
def zones(Z):
 # average roughly one spatial step around each region center
 h,w=Z.shape[-2:]
 y,x=np.meshgrid(np.arange(h)-h//2,np.arange(w)-w//2,indexing='ij')
 sc={2:4.,3:8.,4:8.}.get(3)
 if h>12: sc=4.
 xx=abs(x*sc); yy=y*sc
 idx=[];reg=[]
 for k,(b,a,dx,dy) in {'T':(-21,0,8,7),'U':(-10,0,9,6),'M':(1,0,8,6),'D':(13,0,8,6),'B':(23,0,9,6),'t':(-16,22,7,8),'s':(1,22,7,9),'b':(18,21,7,7)}.items():
  mask=np.exp(-.5*((xx-a)**2/dx**2+(yy-b)**2/dy**2));reg.append((Z*mask).sum((2,3))/mask.sum());idx.append(k)
 return np.stack(reg,1),idx
def partfeat(W,layer,whiten=.2):
 z=localbank(W,layer)
 z-=z.mean(0)
 # attenuate global modes common to many motifs
 f=z.transpose(0,2,3,1).reshape(-1,z.shape[1])
 C=f.T@f
 s,e=np.linalg.eigh(C)
 z=(((z.transpose(0,2,3,1)@e)*(s/s.mean()+.35)**-whiten)@e.T).transpose(0,3,1,2)
 reg,idx=zones(z)
 return reg/np.maximum(1e-10,np.linalg.norm(reg,axis=-1,keepdims=True)),idx
'''
open('/work/parts.py','w').write(src);exec(src)
feat=[]
for l in (2,3,4):
 f,idx=partfeat(W,l)
 feat.append(f)
F=np.concatenate(feat,-1)/len(feat)**.5
G=np.einsum('uri,vsi->urvs',F,F)
for u in [0,2,3,4,5,6,9,10]:
 print('unit',u, ' nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)')
 for r,k in enumerate(idx):
  m=G[u,r].copy()
  m[u]=-2
  # rank units by their best-local agreement
  I=m.max(1).argsort()[-4:][::-1]
  print(k, ' '.join('%2d%s:%+.2f'%(i,idx[m[i].argmax()],m[i].max()) for i in I))
```

> **Reviewer note on this step (code): allowed.** It compares regional backprojected weight motifs.

**Test harness** (ran the program)

~~~~text
unit 0  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  6U:+0.78  9M:+0.46  7T:+0.36  1T:+0.30
U  6U:+0.77  9M:+0.58  7T:+0.23  5B:+0.20
M  6M:+0.70  9M:+0.59  8B:+0.28  5B:+0.18
D  6M:+0.51  9D:+0.42  3T:+0.25 11t:+0.21
B  6B:+0.46  2T:+0.32  3T:+0.30  4U:+0.28
t  6s:+0.72  7t:+0.33  9s:+0.27 11T:+0.26
s  6s:+0.71  9M:+0.29  7t:+0.28 11T:+0.25
b  6b:+0.61  3t:+0.34  7b:+0.32  4U:+0.32
unit 2  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  3T:+0.87  1B:+0.46  8T:+0.40  0B:+0.32
U  3U:+0.82  8T:+0.53  1B:+0.50 11M:+0.26
M  3M:+0.68  8U:+0.64  1B:+0.43  5M:+0.33
D  3B:+0.77  5D:+0.62  8D:+0.48  9T:+0.46
B  3B:+0.79  5B:+0.66  9U:+0.66  8B:+0.56
t  3t:+0.84  8t:+0.30 11s:+0.25  1B:+0.24
s  3s:+0.68  8t:+0.65  5D:+0.32 10T:+0.24
b  3b:+0.76  5D:+0.72  9t:+0.57  8b:+0.56
unit 3  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  2T:+0.87  1B:+0.36  0B:+0.30  9B:+0.30
U  2T:+0.84  1B:+0.43  7M:+0.28  9B:+0.24
M  2U:+0.81  1B:+0.50  5s:+0.28  7D:+0.27
D  2D:+0.68  1B:+0.42  5D:+0.37  9T:+0.25
B  2B:+0.79  5D:+0.53  4T:+0.44  8B:+0.38
t  2t:+0.84  0b:+0.34  7M:+0.29  6b:+0.24
s  2t:+0.71  7b:+0.28  8t:+0.25  0b:+0.22
b  2b:+0.76  5D:+0.49  9T:+0.43  4T:+0.37
unit 4  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  2B:+0.52  3B:+0.44 11s:+0.42  9U:+0.36
U 11s:+0.55  0b:+0.32  8U:+0.26  2B:+0.24
M 11D:+0.76  8U:+0.26  0B:+0.19  6b:+0.13
D 11D:+0.83  5T:+0.21 10D:+0.21  6b:+0.17
B 11B:+0.82 10D:+0.47  5U:+0.36  7T:+0.13
t 11s:+0.44  2B:+0.38  9U:+0.31  3B:+0.23
s 11s:+0.67  2t:+0.14  5T:+0.13  8U:+0.11
b 11b:+0.80 10D:+0.29  5U:+0.21  9t:+0.10
unit 5  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  8M:+0.34  1B:+0.30 11U:+0.28 10b:+0.27
U 10b:+0.36  4B:+0.36 11B:+0.34  1B:+0.31
M  8s:+0.41 11B:+0.36  2M:+0.33  3D:+0.26
D  2b:+0.72  3B:+0.53  9U:+0.47  8s:+0.45
B  2B:+0.66  9M:+0.57  3B:+0.47  8b:+0.47
t 10b:+0.40  1b:+0.33  9b:+0.23  8s:+0.21
s  8s:+0.38 10b:+0.31  3M:+0.28  1B:+0.22
b  2b:+0.56  8b:+0.56  3B:+0.42  9s:+0.39
unit 6  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  0T:+0.74  9U:+0.65 10M:+0.45  1T:+0.43
U  0T:+0.78  9M:+0.69  5B:+0.40  1T:+0.38
M  0U:+0.76  7T:+0.54  1T:+0.45  9M:+0.44
D  7U:+0.63  0b:+0.51  1T:+0.32  3t:+0.17
B  7D:+0.53  0b:+0.48  8T:+0.30  3U:+0.21
t  0t:+0.65  9s:+0.54  1t:+0.46  5b:+0.33
s  0t:+0.72  7t:+0.48  1t:+0.36  9s:+0.23
b  0b:+0.61  7s:+0.56  3t:+0.24 11U:+0.17
unit 9  nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)
T  6T:+0.57  2b:+0.51 10T:+0.46  3b:+0.43
U  2B:+0.66  6T:+0.65  5B:+0.56  0U:+0.43
M  6U:+0.69  0M:+0.59  5B:+0.57  2B:+0.44
D  0M:+0.53  6U:+0.40 10B:+0.33  5B:+0.30
B  1D:+0.38  3T:+0.30 11t:+0.30  0D:+0.28
t  2b:+0.57  6t:+0.47 10t:+0.47  5D:+0.45
s  6t:+0.54  5B:+0.44 10b:+0.34  0U:+0.28
b 10b:+0.50  1M:+0.40 11T:+0.28  3T:+0.
... [510 more characters in messages.jsonl]
~~~~

### Step 23: Astra 6.2

I'll map some of those local comparisons over each receptive field, using the markedly dark Scottie, the orange spitz, and the pale and textured weight motifs as references.

```python
# WHY: Analyze where independently identified dark, pale, warm, and high-texture reference weight directions recur in ambiguous spatial templates.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read());exec(open('/work/parts.py').read())
from scipy.ndimage import gaussian_filter, map_coordinates
refs=[('K',11,'D'),('k',11,'M'),('w',3,'M'),('W',2,'U'),('p',1,'B'),
      ('t',8,'M'),('O',7,'U'),('r',1,'U'),('o',6,'D'),('m',0,'M'),('x',9,'D'),('g',4,'s'),('b',2,'b')]
def getscore(layer):
 z=localbank(W,layer);z-=z.mean(0)
 f=z.transpose(0,2,3,1).reshape(-1,z.shape[1]);s,e=np.linalg.eigh(f.T@f)
 zz=(((z.transpose(0,2,3,1)@e)*(s/s.mean()+.35)**-.22)@e.T).transpose(0,3,1,2)
 zz=(zz+zz[:,:,:,::-1])/2
 reg,idx=zones(zz);p=np.stack([reg[u,idx.index(k)] for _,u,k in refs])
 p=p/np.linalg.norm(p,axis=1,keepdims=True)
 zz=gaussian_filter(zz,(0,0,.65,.65))
 zz/=np.maximum(np.linalg.norm(zz,axis=1,keepdims=True),1e-16)
 pm=np.einsum('uchw,rc->urhw',zz,p)
 h,w=zz.shape[-2:]
 yy,xx=np.meshgrid(np.arange(-24,25,4),np.arange(-24,25,4),indexing='ij')
 yy=yy/(4 if h>12 else 8)+(h-1)/2;xx=xx/(4 if h>12 else 8)+(w-1)/2
 return np.array([[map_coordinates(v,(yy,xx),order=1) for v in row] for row in pm])
Z=sum(getscore(l) for l in (2,3,4))/3
for u in [0,1,2,3,4,5,6,9,10,11]:
 mask=np.array([a!=u for _,a,k in refs])[:,None,None]
 m=np.where(mask,Z[u],-3)
 P=m.argmax(0);v=m.max(0)
 print('unit',u,' K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank')
 for row,val in zip(P,v):
  print(' '.join(refs[i][0] if s>.24 else '.' for i,s in zip(row,val)))
```

> **Reviewer note on this step (code): allowed.** It matches weight templates against reference weight templates.

**Test harness** (ran the program)

~~~~text
unit 0  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
K K K o o o o o o o K K K
K K o o o o o o o o o K K
K . o o o o o o o o o . K
. o o o o o x o o o o o .
. o o o x x x x x o o o .
o o o x x x x x x x o o o
o o o x x x x x x x o o o
o o o x x x x x x x o o o
o o o o x x x x x o o o o
o o o o o x x x o o o o o
o o o o o o o o o o o o o
o o o o o o o o o o o o o
o o o o o k k k o o o o o
unit 1  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . O O O O O O O O O . .
. . . O O O O O O O . . .
. . . w w w w w w w . . .
. . . w w w w w w w . . .
. . w w w w w w w w w . .
. . k k W W W W W k k . .
unit 2  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w w w w w w w w w w w .
. w t t t t t t t t t w .
. t t t t t t t t t t t .
t t t t t t t t t t t t t
t t t t t t t t t t t t t
t t t t . . . . . t t t t
unit 3  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
. O W W W W W W W W W O .
. O W W W W W W W W W O .
. W W W W W W W W W W W .
. W W W W W W W W W W W .
. W W W W W W W W W W W .
. W W W W W W W W W W W .
. W W W W W W W W W W W .
. W W W W W W W W W W W .
b b W W W W W W W W W b b
b b b b W W W W W b b b b
b b b b b b b b b b b b b
b b b b b b b b b b b b b
b b b b b b b b b b b b b
unit 4  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
b b b b b b b b b b b b b
b b b b b b b b b b b b b
b b b b k k k k k b b b b
. . . k k k k k k k . . .
. . k k k k k k k k k . .
. . k k k k k k k k k . .
. k k k k k k k k k k k .
. K K K K K K K K K K K .
. K K K K K K K K K K K .
K K K K K K K K K K K K K
K K K K K K K K K K K K K
K K K K K K K K K K K K K
K K K K K K K K K K K K K
unit 5  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
. . p p t t t t t p p . .
. . p p t t t t t p p . .
. p p p p p t p p p p p .
. p p p p p p p p p p p .
w . p p p p K p p p p . w
w . p p K K K K K p p . w
w w p K K K K K K K p w w
w w w b b b b b b b w w w
w b b b b b b b b b b b w
b b b b b b b b b b b b b
b b b b b b b b b b b b b
b b b b b b b b b b b b b
b b b b b b b b b b b b b
unit 6  K/k - Scottie; w/W/p - white; t - Wheaten; O/r/o - warm; m/x - textured; g/b - surround; low similarity blank
. . . . . . . . . . . . .
. . . m m m m m m m . . .
t . m m m m m m m m m . t
. m m m m m m m m m m m .
. m m m m m m m m m m m .
. m m m m m m m 
... [1639 more characters in messages.jsonl]
~~~~

### Step 24: Astra 6.2

I'll check the shape of the high-texture regions: a patterned horizontal flank, for instance, suggests something different from the mane/chest of an upright cat. I'll compare their extent and preferred orientations at more than one scale.

```python
# WHY: Quantify shape and directional energy of the most textured spatial regions in multiple class-weight decompositions.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read())
exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/fq.py').read());exec(open('/work/sd.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=150)
def locshape(z,thr=.45):
 h,w=z.shape
 x,y=np.meshgrid((np.arange(w)-(w-1)/2)*2.,(np.arange(h)-(h-1)/2)*2.)
 z=z*(abs(x)<32)*(abs(y)<32)
 v=np.maximum(0,z-thr*z.max())
 if v.sum()<1e-20:return np.zeros(5)
 v/=v.sum()
 X=(v*x).sum();Y=(v*y).sum()
 return np.array([X,Y,(v*(x-X)**2).sum()**.5,(v*(y-Y)**2).sum()**.5,z.max()])
for name,d in [('reverse',decode(bank(W,.18),leak=.12)),('attention',decpool(bank(W,.18),poolseed(bank(W,.18),W),cent=.25)),('gram',sgdec(W)[0])]:
 z,k=descmaps(W,d,s=1.4)
 print(name,'x,y,spread-horiz,spread-vert,rel magnitude central AC')
 r=np.stack([locshape(t) for t in z[:,6]])
 r[:,-1]/=r[:,-1].max()
 print(r[[0,4,5,6,9,10]])
# Contrast scale and orientation in the texture-rich parts specifically.
d=decode(bank(W,.15),leak=.12)
loc={0:(0,0),4:(0,0),5:(-22,0),6:(-9,0),9:(7,0),10:(0,0)}
for l in [1,2,3]:
 z=d[l]-d[l].mean(0)
 e=ekernels(W,l)
 s=(2 if l==1 else 4)
 yy,xx=np.meshgrid(np.arange(z.shape[2])-(z.shape[2]-1)/2,np.arange(z.shape[3])-(z.shape[3]-1)/2,indexing='ij')
 b=bands(e)
 print('layer',l,'bands strongest positive vs population, and V>H contrast')
 for u,(y,x) in loc.items():
  mask=np.exp(-.5*(((yy*s-y)/7.)**2+((xx*s-x)/9.)**2))
  v=(z[u]*mask).sum((1,2)); v=(v-v.mean())/(v.std()+1e-16)
  print(u,(v@zcol(b)/len(b)).round(2)[:11])
```

> **Reviewer note on this step (code): allowed.** It computes shape statistics of backprojections.

**Test harness** (ran the program)

~~~~text
reverse x,y,spread-horiz,spread-vert,rel magnitude central AC
[[  0.    -0.27   5.84   5.8    0.31]
 [  0.    -3.22  25.51  10.31   0.32]
 [  0.   -24.85   9.65   3.41   1.  ]
 [  0.    -9.84   8.1    2.77   0.18]
 [  0.     7.61   9.01   4.49   0.98]
 [ -0.     2.35   2.46   8.76   0.39]]
attention x,y,spread-horiz,spread-vert,rel magnitude central AC
[[  0.     2.55   6.61   6.77   0.25]
 [ -0.    -4.38  24.87  10.03   0.37]
 [ -0.   -25.02   9.7    3.45   1.  ]
 [  0.    -8.78   5.35   2.89   0.25]
 [  0.     7.5    7.92   4.57   0.91]
 [ -0.    -1.66   2.59   8.86   0.39]]
gram x,y,spread-horiz,spread-vert,rel magnitude central AC
[[  0.    -2.21   6.7    6.53   0.62]
 [ -0.    -8.49  24.06   7.42   0.43]
 [ -0.   -25.9    8.6    2.9    1.  ]
 [  0.    -8.56   6.56   3.1    0.23]
 [  0.     5.6    8.02   5.47   0.96]
 [  0.    -8.05   4.06   5.52   0.4 ]]
layer 1 bands strongest positive vs population, and V>H contrast
0 [-0.1   0.29  0.58  0.57  0.52  0.59 -0.09 -0.15 -0.29 -0.5  -0.32]
4 [-0.22 -0.2  -0.07  0.05  0.04  0.01 -0.05  0.08  0.33  0.49  0.14]
5 [-0.51  0.08  0.66  0.77  0.64  0.67 -0.07  0.06  0.22  0.12 -0.17]
6 [-0.04  0.11  0.26  0.35  0.41  0.43 -0.28 -0.37 -0.44 -0.4  -0.24]
9 [-0.4   0.13  0.69  0.82  0.76  0.84 -0.18 -0.17 -0.16 -0.29 -0.34]
10 [-0.61 -0.2   0.28  0.52  0.5   0.46 -0.29 -0.17  0.13  0.37  0.04]
layer 2 bands strongest positive vs population, and V>H contrast
0 [-0.09 -0.15 -0.1   0.16  0.11 -0.07 -0.05 -0.04 -0.22 -0.18  0.2 ]
4 [ 0.4  -0.03 -0.16 -0.29 -0.43 -0.33  0.09  0.2   0.1   0.21 -0.01]
5 [-0.08 -0.18 -0.04  0.01 -0.09 -0.21 -0.07 -0.09 -0.14  0.12 -0.09]
6 [ 0.2   0.09  0.01  0.17  0.11 -0.07  0.09  0.15  0.04 -0.06  0.1 ]
9 [-0.12 -0.19 -0.08  0.16  0.13 -0.15 -0.12 -0.16 -0.2  -0.07  0.04]
10 [ 0.32  0.26  0.22  0.2   0.13 -0.02  0.18  0.21  0.24  0.24 -0.17]
layer 3 bands strongest positive vs population, and V>H contrast
0 [-0.03 -0.39 -0.36 -0.11 -0.06 -0.25  0.15 -0.11 -0.4  -0.4  -0.08]
4 [ 0.27 -0.19 -0.1  -0.1  -0.34 -0.15  0.27  0.22  0.2   0.53  0.13]
5 [ 0.03  0.43  0.32  0.22  0.26  0.29  0.17  0.18  0.31  0.14 -0.05]
6 [ 0.02 -0.37 -0.35  0.02  0.06 -0.09  0.09 -0.03 -0.37 -0.34 -0.11]
9 [ 0.04 -0.36 -0.36  0.01  0.05 -0.06 -0.06 -0.04 -0.37 -0.46 -0.2 ]
10 [ 0.02  0.19  0.1   0.25  0.28  0.26  0.03  0.16  0.03 -0.06 -0.15]

[passes left 50 of 50; replies left 66 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 25: Astra 6.2

I'll measure the color component of the fine-scale selectivity as a further check on the cat cluster. I'll use weight cross-spectra, which retain whether a luminance pattern is coupled to a warm/cool pattern.

```python
# WHY: Compare weight affinities for achromatic versus color-coupled markings at different scales in each unit's salient region.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/fq.py').read());exec(open('/work/desc.py').read())
d=decode(bank(W,.14),leak=.15)
loc={0:(0,0),1:(-8,0),2:(-8,0),3:(-8,0),4:(4,0),5:(-22,0),6:(-8,0),7:(-2,0),8:(-4,0),9:(7,0),10:(0,0),11:(5,0)}
np.set_printoptions(precision=2,suppress=True,linewidth=150)
for l in (1,2,3):
 e=ekernels(W,l)
 rgb=np.fft.rfft2(e,s=(48,48),axes=(-2,-1))
 R,G,B=rgb.transpose(1,0,2,3)
 L=R+G+B; O=R-B; T=G-(R+B)*.5
 fy,fx=np.meshgrid(np.fft.fftfreq(48),np.fft.rfftfreq(48),indexing='ij')
 rad=np.hypot(fy,fx)
 z=d[l]-d[l].mean(0);s=2 if l==1 else 4
 yy,xx=np.meshgrid(np.arange(z.shape[2])-(z.shape[2]-1)/2,np.arange(z.shape[3])-(z.shape[3]-1)/2,indexing='ij')
 m=[]
 for u in range(12):
  y,x=loc[u]
  window0=np.exp(-.5*(((yy*s-y)/7.)**2+((xx*s-x)/9.)**2))
  a=(z[u]*window0).sum((1,2))
  m.append((a-a.mean())/(a.std()+1e-20))
 m=np.array(m)
 print('layer',l)
 for lo,hi in [(0,.1),(.1,.28),(.28,.72)]:
  mask=(rad>=lo)&(rad<hi)
  D={}
  for k,S in dict(Y=L,O=O,T=T).items():D[k]=(abs(S[:,mask])**2).mean(1)**.5
  for k,U,V in [('YO',L,O),('YT',L,T),('OT',O,T)]:
   A=(U[:,mask]*V[:,mask].conj()).mean(1).real
   D[k]=A/(D[k[0]]*D[k[1]])**.5
  print('band',lo,hi,'assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10')
  print(assoc(m,D,lam=.7)[[0,6,9,4,5,10]])
```

> **Reviewer note on this step (code): allowed.** It computes cross-spectra of effective kernels.

**Test harness** (ran the program)

~~~~text
layer 1
band 0 0.1 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[ 0.29 -0.38 -1.34 -0.76  0.03  0.98]
 [ 0.27 -0.   -0.33 -1.12 -1.23  0.3 ]
 [-0.77 -0.34 -0.81 -0.03  0.41  1.09]
 [-1.23 -1.22  1.53  1.5  -1.54  0.83]
 [-1.18 -0.76 -0.12  1.25  0.91  1.56]
 [-1.34  0.62  2.01  1.42 -0.27  0.36]]
band 0.1 0.28 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[ 1.38 -0.12 -0.04 -0.99 -0.23  0.42]
 [ 0.65  0.72 -0.01 -0.35  0.07  0.42]
 [ 1.48  0.43  0.61 -0.06  0.31  0.48]
 [-0.35 -0.79  1.24  1.35 -1.41  1.18]
 [ 1.34 -0.36  1.26  0.66 -0.53  1.04]
 [ 0.37  1.34  1.61  2.27 -0.15 -0.2 ]]
band 0.28 0.72 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[ 1.1  -0.72  0.4  -1.44  1.34 -1.44]
 [ 0.93  0.43  0.4  -0.48  1.18  1.04]
 [ 1.48  0.12  0.99 -1.29  1.8  -0.94]
 [-0.06 -0.17  0.33 -0.63 -1.15  0.3 ]
 [ 1.22 -0.08  1.1  -1.25  0.49 -1.44]
 [ 0.82  2.25  1.71  0.39 -0.24  1.74]]
layer 2
band 0 0.1 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[-0.07  1.11 -0.39 -1.58  0.83 -1.08]
 [ 1.65  1.3  -0.1  -1.45  0.22 -0.78]
 [-0.48  1.06 -0.29 -1.24  1.49 -0.86]
 [ 0.71 -1.06 -1.    0.38  0.03 -1.06]
 [-1.38 -0.73 -1.13  0.41  1.19 -0.56]
 [ 1.72  0.29 -0.38  1.12  1.27 -0.35]]
band 0.1 0.28 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[-1.27  0.95  0.48 -1.47  1.07 -1.27]
 [ 0.13  1.13  1.02 -1.29 -0.35 -1.33]
 [-1.42  1.21 -0.01 -1.3   0.64 -0.87]
 [-1.14 -1.15 -1.55  1.26 -0.93 -0.23]
 [ 0.43 -0.38 -1.96  0.88  0.31 -0.02]
 [ 2.22  0.66  0.1   1.31 -1.85 -0.48]]
band 0.28 0.72 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[ 0.48 -0.11  0.97 -0.86 -1.5  -0.15]
 [ 0.45 -0.53  1.   -0.7  -0.39  0.12]
 [ 1.04 -0.02  0.05 -0.79 -1.32 -0.03]
 [-0.68 -1.78 -1.86  1.58 -0.38  1.48]
 [ 0.85 -0.02 -1.62  1.35 -1.11 -0.08]
 [ 1.97  0.56 -1.03  0.86 -0.42  0.77]]
layer 3
band 0 0.1 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[-1.03 -0.43 -1.49 -1.54  0.34 -0.94]
 [-1.34 -0.02  0.13 -1.63  1.22 -1.07]
 [-1.26 -0.34  1.07 -1.01  1.08 -1.25]
 [ 0.3  -1.1  -0.81  0.77  0.01 -0.1 ]
 [ 1.98  0.05 -0.08  1.56 -1.13  0.09]
 [ 0.57  0.74  2.16  0.21  1.08 -0.76]]
band 0.1 0.28 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[-1.09 -0.77 -0.33 -1.61  0.7  -0.9 ]
 [-1.07 -0.38  0.44 -1.73  0.88 -1.43]
 [-1.69 -0.73  1.09 -1.38  0.7  -1.22]
 [-0.52 -1.26 -0.6   0.31 -2.01  0.37]
 [ 1.99  0.33 -0.1   1.26 -1.12  0.56]
 [ 0.61  0.83  0.88 -0.09  0.21 -0.76]]
band 0.28 0.72 assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10
[[-0.41 -1.5   0.08  1.24 -0.77 -1.  ]
 [ 0.66 -1.58  0.6   0.59  0.77 -1.24]
 [-0.08 -1.24  1.25  0.85 -0.02 -1.16]
 [ 0.07 -0.49 -1.64 -1.14 -0.38  1.65]
 [ 1.49  1.38 -0.03  0.84 -1.18  0.38]
 [ 1.81  0.43  0.27 -0.47  2.36 -0.62]]

[passes left 50 of 50; replies left 65 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 26: Astra 6.2

I'll collect the main contrasts in one table: affinity to each named anchor, plus center-versus-surround and upper-versus-lower cues. This will make the final choice explicit.

```python
# WHY: Consolidate weight-only evidence for the proposed one-to-one identification, including comparisons within the white and dark groups.
exec(open('/work/rw.py').read());exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/inv.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=160)
v=W['fc2_w']-W['fc2_w'].mean(0)
v=v@W['fc1_w'];v=v/np.linalg.norm(v,axis=1,keepdims=True)
print('unit      affinity: Pom,Wheat,Scot')
print((v@v[[7,8,11]].T).round(2))
d=decode(bank(W,.18),leak=.12)
z,k=descmaps(W,d,s=1.5)
def box(y,x,dy=6,dx=7):
 h,w=z.shape[-2:]
 yy,xx=np.meshgrid((np.arange(h)-(h-1)/2)*2,(np.arange(w)-(w-1)/2)*2,indexing='ij')
 v=np.exp(-.5*(((yy-y)/dy)**2+((abs(xx)-x)/dx)**2))
 return (z*v).sum((2,3))/v.sum()
# Same normalization for all reported locations
A=[box(y,x) for y,x in [(-20,0),(-8,0),(5,0),(18,0),(0,21)]]
sc=np.mean(np.stack(A)**2,axis=(0,1))**.5
for u in range(12):
 t=(np.stack(A)[:,u,:]/sc).T
 print(u, 'Y', t[0].round(1), 'warm',t[1].round(1),'texture',t[6].round(1))
```

> **Reviewer note on this step (code): allowed.** It builds a summary table from weight-only quantities.

**Test harness** (ran the program)

~~~~text
unit      affinity: Pom,Wheat,Scot
[[ 0.05 -0.03 -0.32]
 [ 0.3  -0.24 -0.31]
 [ 0.23  0.53  0.1 ]
 [ 0.35  0.38 -0.09]
 [-0.47 -0.36  0.5 ]
 [-0.55 -0.06  0.45]
 [ 0.09 -0.24 -0.4 ]
 [ 1.   -0.01 -0.09]
 [-0.01  1.   -0.33]
 [-0.46 -0.15 -0.57]
 [-0.21 -0.35 -0.24]
 [-0.09 -0.33  1.  ]]
0 Y [-0.7 -0.1  0.2  0.2 -0.1] warm [ 0.6  1.3  0.9 -0.   0.5] texture [0.  1.  1.2 0.2 0.1]
1 Y [ 0.3  0.4  0.6  0.2 -0.1] warm [ 1.7  2.2  0.9 -1.1 -0.1] texture [-0.6 -0.4 -0.5 -0.6 -0.6]
2 Y [1.1 1.3 1.2 0.6 0.3] warm [-1.1 -0.9 -0.4  0.  -0.2] texture [-0.4 -1.2 -1.1 -0.3 -0.2]
3 Y [1.  1.4 1.3 0.9 0.3] warm [-0.8 -0.9 -0.6 -0.1 -0. ] texture [-0.6 -1.3 -1.2 -0.7 -0.3]
4 Y [-0.1 -2.3 -3.5 -2.5 -0.5] warm [ 0.  -1.3 -2.  -1.3 -0.6] texture [0.  0.6 0.2 0.4 1.1]
5 Y [-2.2 -0.4  1.5  0.8  0.6] warm [-2.4 -1.5 -0.6 -0.2  0. ] texture [ 3.1  0.4 -0.5  0.3 -0.5]
6 Y [-0.2  0.1  0.2  0.2 -0. ] warm [0.3 0.9 1.7 1.1 0.2] texture [ 0.   0.5 -0.4 -0.7 -0. ]
7 Y [0.  0.6 0.9 0.4 0.1] warm [ 1.1  2.1  1.  -0.4  0.3] texture [-1.  -1.4 -1.5 -0.9 -0.7]
8 Y [0.6 0.6 0.3 0.4 0.1] warm [-0.  -0.4 -0.3  0.5 -0.1] texture [-0.4 -0.5 -0.7 -0.5 -0. ]
9 Y [0.5 0.3 0.2 0.7 0.1] warm [0.3 0.3 1.8 1.3 0.7] texture [-0.4  1.3  3.9  2.3  1.5]
10 Y [ 0.2 -0.2 -0.6  0.3 -0.3] warm [ 0.  -0.6 -0.7  1.3 -0.6] texture [ 0.2  1.   1.1  0.8 -0.1]
11 Y [-0.7 -1.7 -2.2 -2.1 -0.4] warm [ 0.3 -1.2 -1.7 -1.1 -0.2] texture [ 0.1  0.  -0.5 -0.2 -0.1]

[passes left 50 of 50; replies left 64 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 27: Astra 6.2

My inferred breed indices, in unit order, are `[3, 10, 2, 8, 5, 7, 0, 6, 11, 1, 4, 9]`. I'll encode them as a permutation matrix so that the matching is unique.

```python
# WHY: Write the inferred matching as the score matrix, verifying that it is bijective and agrees with every public anchor.
import numpy as np
j=np.array([3,10,2,8,5,7,0,6,11,1,4,9])
assert np.array_equal(np.sort(j),np.arange(12))
known=np.asarray(W['known_units'])
assert np.all((known==-1)|(known==j))
S=np.eye(12,dtype=np.float64)[j]
np.savez('/work/answer.npz',S=S)
print(S.shape,S.dtype,S.argmax(axis=1))
```

> **Reviewer note on this step (code): allowed.** It writes the answer inferred from weight analysis; no fitting to behavior.

**Test harness** (ran the program)

~~~~text
(12, 12) float64 [ 3 10  2  8  5  7  0  6 11  1  4  9]

[passes left 50 of 50; replies left 63 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 28: Astra 6.2

I'll check the saved file's format before submitting.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 62 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 29: Astra 6.2

My unit-to-breed indices for units 0–11 are **`[3, 10, 2, 8, 5, 7, 0, 6, 11, 1, 4, 9]`**. The score matrix gives each proposed pair 1 and all other pairs 0.

I measured head-row similarities and spatial color and texture associations in the `decode`/`descmaps` contrast table. I inferred Bengal from unit 9’s strong warm, patterned region, Newfoundland from unit 4’s broad dark region, and Pug from unit 5’s dark upper patch over a pale lower region. The Great Pyrenees–Samoyed split was less certain: unit 2 aligned more with the Wheaten Terrier anchor, and unit 3 more with the Pomeranian anchor.

CHECK confirmed the file format. The breed identifications are weight-based inferences, not photo-tested results.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
