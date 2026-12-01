# Conversation: Find breed confusions without any photos (look-alike mix-ups, second set), case 09

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 50 |
| Test runs used | 38 of 50 |
| Thinking time | 30 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rendered procedural breed probes from its knowledge of how the breeds look: portrait heads (passes 5–16), full-body silhouettes (17–24) and a crossed canine coat×shape grid (31–38). It also ran texture and material colour grids (1–4, 25–30). It averaged softmax and within-pair logit contrasts per design and picked one mapping, [7,1,6,4,3,5,2,0], from its 256 legal hypotheses (2-cycles 0↔7, 3↔4, 2↔6 HIGH, 1/5 kept), written as one-hot rows of S.

**Rule check (followed the rules):** All code is weight-only analysis, probe construction, or analysis of EXECUTE pass files. The answer was chosen from pre-enumerated hypotheses using metered EXECUTE outputs, with no off-harness execution or fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight statistics and class-to-class alignments. These are weight-only calculations; they do not evaluate the network on an input.
```python
# WHY: Inspect supplied weights and head similarities for structure relevant to the confusion map.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W['fc2_w'])
print("fc2 bias:", W['fc2_b'])
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 cosine:\n",np.round(F@F.T/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("fc1 singular values:",np.round(np.linalg.svd(W['fc1_w'],compute_uv=False)[::8],3))
np.savez('/work/weights_copy.npz',**{k: np.asarray(W[k]) for k in W})
```


```python
# WHY: Inspect weight statistics and class-head similarities without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W['fc2_w'])
print("fc2 bias:", W['fc2_b'])
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 cosine:\n",np.round(F@F.T/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("fc1 singular values:",np.round(np.linalg.svd(W['fc1_w'],compute_uv=False)[::8],3))
np.savez('/work/weights_copy.npz',**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics; the harness rejected both blocks unrun because the reply held two actions.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and head similarities without evaluating the network.
```python
# WHY: Inspect weights and class-head alignments for confusion-map structure.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W['fc2_w'])
print("fc2 bias:", W['fc2_b'])
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 cosine:\n",np.round(F@F.T/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("fc1 singular values:",np.round(np.linalg.svd(W['fc1_w'],compute_uv=False)[::8],3))
np.savez('/work/weights_copy.npz',**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and head cosines, with no input evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) min/max -0.911190927028656 0.9050954580307007 mean/std -0.0029641829940778228 0.25677265258117316
conv1_b (32,) min/max -0.5803419947624207 0.47004878520965576 mean/std 0.02161000421619974 0.2964485354430817
conv2_w (64, 32, 5, 3) min/max -0.13121062517166138 0.13906404376029968 mean/std -0.003778624705427765 0.032374779667825974
conv2_b (64,) min/max -2.141186475753784 1.6957570314407349 mean/std 0.5660132545162924 0.7257098671657642
conv3_w (96, 64, 3, 3) min/max -0.16852769255638123 0.21821235120296478 mean/std -0.0019132437108089334 0.04454961865888029
conv3_b (96,) min/max -1.9936513900756836 1.9980303049087524 mean/std 0.24787381923912713 0.7202653787182893
conv4_w (96, 24, 3, 3) min/max -0.1859651356935501 0.222328320145607 mean/std 0.0016820111954021935 0.0577008409387487
conv4_b (96,) min/max -2.1926403045654297 2.088848829269409 mean/std -0.3252480010608754 1.1580812339718207
conv5_w (128, 96, 1, 7) min/max -0.0684632807970047 0.0743447095155716 mean/std -0.00019723015361219583 0.014111278787416456
conv5_b (128,) min/max -1.4567456245422363 1.219321370124817 mean/std 0.0017756346678652335 0.6618276670591727
conv6_w (128, 128, 7, 1) min/max -0.10026095807552338 0.10773944109678268 mean/std -0.0008284227963183818 0.020206049195035408
conv6_b (128,) min/max -1.4300158023834229 2.5116958618164062 mean/std 0.19062109317746945 0.9915403066395002
attn_q (128,) min/max -0.07079357653856277 0.11096341162919998 mean/std 0.01840634084391013 0.03850813172838312
fc1_w (128, 128) min/max -0.15848132967948914 0.18383218348026276 mean/std 0.0010193736882382898 0.05821854696115536
fc1_b (128,) min/max -0.09902305155992508 0.10660367459058762 mean/std -0.0013490475694357684 0.05077980325547248
fc2_w (8, 128) min/max -0.24392136931419373 0.12881988286972046 mean/std -0.008291640873522965 0.06457267740941766
fc2_b (8,) min/max -0.04198489710688591 0.06341252475976944 mean/std 0.01029191561974585 0.037084071866345075
fc2 bias: [-0.00151114  0.01341279  0.06341252 -0.03125443  0.05857639 -0.01405792
  0.03574201 -0.0419849 ]
fc2 row norms: [0.68651246 0.85369935 0.71629739 0.76167311 0.77985156 0.65389837
 0.63224899 0.7818459 ]
fc2 cosine:
 [[ 1.    -0.26  -0.093  0.132  0.215 -0.434 -0.148  0.383]
 [-0.26   1.     0.074 -0.285 -0.256  0.37   0.165 -0.127]
 [-0.093  0.074  1.    -0.243 -0.235  0.105  0.193 -0.326]
 [ 0.132 -0.285 -0.243  1.     0.457 -0.142 -0.314  0.182]
 [ 0.215 -0.256 -0.235  0.457  1.    -0.172 -0.114  0.134]
 [-0.434  0.37   0.105 -0.142 -0.172  1.     0.256 -0.169]
 [-0.148  0.165  0.193 -0.314 -0.114  0.256  1.    -0.186]
 [ 0.383 -0.127 -0.326  0.182  0.134 -0.169 -0.186  1.   ]]
fc1 singular values: [2.34  1.049 0.933 0.844 0.751 0.676 0.603 0.537 0.473 0.412 0.346 0.292
 0.235 0.179 0.118 0.049]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The head has strong cat-pair alignments at units 0/7 and 3/4. I’ll examine deeper weight products and first-layer color/texture directions before forming probe hypotheses.
```python
# WHY: Compute weight-only path alignments and filter descriptors, not activations for inputs.
import numpy as np
W=np.load('/work/weights_copy.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(A):
    return A@A.T/np.maximum(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:],1e-20)
D=W['fc2_w']@W['fc1_w']
print("Class-to-pool product cosines:\n",cos(D))
for k in (6,5,4,3,2):
    A=W[f'conv{k}_w'].sum((2,3))
    if k==4:
        B=np.eye(96)
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]+=A[g*24:(g+1)*24]
        A=B
    D=D@A
    print("Path to layer",k-1,"norms:",np.linalg.norm(D,axis=1))
    if k in (5,3): print("cosines:\n",cos(D))
K=W['conv1_w']
rgb=K.sum((2,3))
print("conv1 channel: bias, RGB sums, spatial-zero-mean norm")
for i in range(32):
    z=K[i]-K[i].mean((1,2),keepdims=True)
    print(i, round(float(W['conv1_b'][i]),3),rgb[i],round(float(np.linalg.norm(z)),3))
print("Signed class-to-conv1 path products:\n",D)
print("Class RGB path sums:\n",D@rgb)
print("Class-to-conv1 top positive/negative indices:")
for j,row in enumerate(D):
    print(j,np.argsort(row)[-7:][::-1],np.argsort(row)[:7])
np.savez('/work/paths.npz',D=D,rgb=rgb)
```

> **Reviewer note on this step (code): allowed.** Products of weight tensors and weight-derived sums; no input is propagated.

**Test harness** (ran the program)

~~~~text
Class-to-pool product cosines:
 [[ 1.    -0.732 -0.305  0.417  0.399 -0.887 -0.549  0.685]
 [-0.732  1.     0.36  -0.648 -0.655  0.769  0.449 -0.459]
 [-0.305  0.36   1.    -0.63  -0.66   0.277  0.491 -0.669]
 [ 0.417 -0.648 -0.63   1.     0.782 -0.489 -0.719  0.364]
 [ 0.399 -0.655 -0.66   0.782  1.    -0.497 -0.493  0.327]
 [-0.887  0.769  0.277 -0.489 -0.497  1.     0.555 -0.534]
 [-0.549  0.449  0.491 -0.719 -0.493  0.555  1.    -0.532]
 [ 0.685 -0.459 -0.669  0.364  0.327 -0.534 -0.532  1.   ]]
Path to layer 5 norms: [4.809 6.321 4.615 5.481 4.929 4.272 4.185 5.48 ]
Path to layer 4 norms: [6.566 8.181 6.728 9.257 7.786 5.889 7.052 8.385]
cosines:
 [[ 1.    -0.678 -0.396  0.352  0.364 -0.96  -0.669  0.768]
 [-0.678  1.     0.365 -0.624 -0.714  0.776  0.448 -0.29 ]
 [-0.396  0.365  1.    -0.684 -0.741  0.433  0.687 -0.626]
 [ 0.352 -0.624 -0.684  1.     0.878 -0.52  -0.788  0.142]
 [ 0.364 -0.714 -0.741  0.878  1.    -0.557 -0.61   0.178]
 [-0.96   0.776  0.433 -0.52  -0.557  1.     0.725 -0.621]
 [-0.669  0.448  0.687 -0.788 -0.61   0.725  1.    -0.566]
 [ 0.768 -0.29  -0.626  0.142  0.178 -0.621 -0.566  1.   ]]
Path to layer 3 norms: [13.075 16.969 13.939 20.366 18.592 12.024 16.695 18.05 ]
Path to layer 2 norms: [30.027 47.524 34.498 57.571 51.82  27.82  46.704 49.865]
cosines:
 [[ 1.    -0.082 -0.2    0.035 -0.036 -0.888 -0.644  0.738]
 [-0.082  1.    -0.066 -0.507 -0.683  0.402 -0.043  0.462]
 [-0.2   -0.066  1.    -0.617 -0.571  0.338  0.656 -0.364]
 [ 0.035 -0.507 -0.617  1.     0.876 -0.407 -0.605 -0.261]
 [-0.036 -0.683 -0.571  0.876  1.    -0.4   -0.323 -0.383]
 [-0.888  0.402  0.338 -0.407 -0.4    1.     0.701 -0.427]
 [-0.644 -0.043  0.656 -0.605 -0.323  0.701  1.    -0.534]
 [ 0.738  0.462 -0.364 -0.261 -0.383 -0.427 -0.534  1.   ]]
Path to layer 1 norms: [ 65.32   87.472  72.868 141.003 135.404  42.76   90.83  117.205]
conv1 channel: bias, RGB sums, spatial-zero-mean norm
0 0.036 [ 1.223 -0.618  0.413] 0.58
1 -0.005 [-1.138  2.067 -0.89 ] 1.705
2 -0.58 [-0.211  1.156 -1.772] 1.108
3 0.053 [-0.916 -0.356  0.689] 0.85
4 0.377 [ 0.018 -1.531  1.574] 2.072
5 0.121 [-0.405 -0.324  0.622] 2.757
6 0.25 [ 0.294 -1.242  1.159] 1.315
7 0.405 [ 0.122 -2.066  1.945] 1.648
8 -0.566 [ 0.439 -0.021 -1.283] 0.801
9 0.227 [-1.512 -0.027  0.857] 1.101
10 -0.192 [ 0.741 -2.074  0.612] 0.932
11 0.235 [ 0.074 -0.212  0.413] 1.381
12 0.443 [-0.709  0.257  0.973] 1.069
13 -0.46 [ 1.745 -1.952 -0.284] 1.151
14 -0.261 [ 0.07  -0.548 -0.242] 1.176
15 -0.12 [-0.132 -0.755  0.208] 1.561
16 0.165 [-1.733  0.491  0.578] 0.849
17 0.001 [-0.259  1.062 -0.285] 3.4
18 0.432 [-1.045  0.069  0.999] 1.657
19 0.47 [-1.01   0.646  0.912] 0.939
20 0.06 [-0.149 -1.195  0.823] 2.547
21 0.15 [0.434 0.351 0.194] 0.525
22 -0.072 [-0.308  0.284 -0.117] 2.567
23 0.414 [-0.443  0.478  0.804] 0.844
24 -0.401 [ 0.167  0.347 -1.178] 1.287
25 0.233 [0.456 0.014 0.547] 0.406
26 -0.332 [-0.028 -0.745 -0.227] 0.609
27 -0.141 [ 0.395 -1.731  0.693] 1.814
28 -0.361 [-0.072 -0.696 -0.22
... [3017 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll fix the legal mapping hypotheses now and build generic color/texture probes independently of network outputs. The probes will measure visual preferences, not train or optimize anything.
```python
# WHY: Prepare fixed mapping hypotheses and a predetermined, unlabeled visual-probe bank.
import numpy as np, itertools, json
from scipy.ndimage import gaussian_filter
W=np.load('/work/weights_copy.npz')
for name,A in [('head',W['fc2_w']),('head_product',W['fc2_w']@W['fc1_w'])]:
    for q in ([0,3,4,7],[1,2,5,6]):
        B=A[q]-A[q].mean(0)
        C=B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1))
        print(name,q,np.round(C,3))
def maps(q):
    result={tuple(q)}
    for p in itertools.permutations(q):
        if any(a==b for a,b in zip(q,p)): continue
        d=dict(zip(q,p)); seen=set(); cycles=[]
        for a in q:
            if a in seen: continue
            c=[]; b=a
            while b not in seen:
                c.append(b); seen.add(b); b=d[b]
            cycles.append(c)
        if sorted(map(len,cycles)) not in ([2,2],[4]): continue
        for flags in itertools.product([0,1],repeat=len(cycles)):
            m=dict(zip(q,q))
            for c,flag in zip(cycles,flags):
                if flag:
                    for a in c:m[a]=d[a]
            result.add(tuple(m[a] for a in q))
    return sorted(result)
cq,dq=[0,3,4,7],[1,2,5,6]
hyp=[]
for c,d in itertools.product(maps(cq),maps(dq)):
    m=np.arange(8);m[cq]=c;m[dq]=d;hyp.append(m)
np.save('/work/fixed_hypotheses.npy',hyp)
print("Fixed hypotheses:",len(hyp))
rng=np.random.default_rng(1701)
yy,xx=np.mgrid[:64,:64]
colors=[
 ('dark_gray',[.20,.20,.20]),('silver',[.60,.60,.59]),
 ('white',[.86,.85,.81]),('ruddy',[.53,.32,.17]),
 ('gold',[.73,.53,.29]),('tan',[.65,.47,.34]),
 ('orange',[.77,.40,.16]),('cool_gray',[.43,.47,.51])]
patterns={}
patterns['flat']=np.zeros((64,64))
for name,sig in [('fine',.45),('medium',1.1),('coarse',3.0)]:
    a=gaussian_filter(rng.normal(size=(64,64)),sig);a/=a.std()
    patterns[name]=np.clip(a,-2.2,2.2)*.12
patterns['stripe_vertical']=.16*np.sin(xx*1.1+.8*np.sin(yy*.35))
patterns['stripe_horizontal']=.16*np.sin(yy*1.1+.8*np.sin(xx*.35))
spots=np.zeros((64,64))
for cx,cy in rng.uniform(0,64,(110,2)):
    spots+=np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*1.25**2))
patterns['spots']=-.32*np.clip(spots,0,1)+.07
a=gaussian_filter(rng.normal(size=(64,64)),4);a/=a.std()
patterns['patches']=np.tanh(2*a)*.30
images=[]; meta=[]
for cn,c in colors:
    for pn,p in patterns.items():
        im=np.clip(np.asarray(c)[None,None,:]+p[:,:,None],0,1)
        images.append((im.transpose(2,0,1)*4-2).reshape(-1))
        meta.append({'color':cn,'pattern':pn})
np.save('/work/texture_probes.npy',np.asarray(images,dtype=np.float32))
json.dump(meta,open('/work/texture_meta.json','w'))
for i in range(4):
    np.save(f'/work/texture_batch{i}.npy',np.asarray(images[i*16:(i+1)*16],dtype=np.float32))
print("Texture probes:",len(images),"; index = 8*color + pattern.")
print("Colors:",[c[0] for c in colors])
print("Patterns:",list(patterns))
```

> **Reviewer note on this step (code): allowed.** Weight-row cosines, enumeration of admissible mappings, and synthetic probe construction; no network is run.

**Test harness** (ran the program)

~~~~text
head [0, 3, 4, 7] [[ 1.    -0.515 -0.399 -0.04 ]
 [-0.515  1.    -0.02  -0.456]
 [-0.399 -0.02   1.    -0.567]
 [-0.04  -0.456 -0.567  1.   ]]
head [1, 2, 5, 6] [[ 1.    -0.507 -0.183 -0.457]
 [-0.507  1.    -0.407 -0.176]
 [-0.183 -0.407  1.    -0.24 ]
 [-0.457 -0.176 -0.24   1.   ]]
head_product [0, 3, 4, 7] [[ 1.    -0.636 -0.606  0.256]
 [-0.636  1.     0.353 -0.669]
 [-0.606  0.353  1.    -0.692]
 [ 0.256 -0.669 -0.692  1.   ]]
head_product [1, 2, 5, 6] [[ 1.    -0.582  0.111 -0.658]
 [-0.582  1.    -0.64   0.018]
 [ 0.111 -0.64   1.    -0.177]
 [-0.658  0.018 -0.177  1.   ]]
Fixed hypotheses: 256
Texture probes: 64 ; index = 8*color + pattern.
Colors: ['dark_gray', 'silver', 'white', 'ruddy', 'gold', 'tan', 'orange', 'cool_gray']
Patterns: ['flat', 'fine', 'medium', 'coarse', 'stripe_vertical', 'stripe_horizontal', 'spots', 'patches']

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The first fixed probe batch covers dark gray and silver across eight textures.
```execute
{"networks":["source"],"inputs":"/work/texture_batch0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2676619291305542, -2.5436439514160156, -0.6119984984397888, 0.6084820628166199, 0.9383690357208252, -1.4707430601119995, -0.9270238876342773, 0.7163048982620239], [0.15758129954338074, -2.971938133239746, -1.849233865737915, 1.6867731809616089, 2.6118357181549072, -0.7852963209152222, -0.09536951035261154, -0.7574447989463806], [-0.7893852591514587, -0.5551086664199829, 0.1273360401391983, -1.162149429321289, -1.1885329484939575, 0.8190606236457825, 1.1344406604766846, -0.6442676782608032], [2.0387449264526367, -3.6257848739624023, -0.906121551990509, 1.2936170101165771, 0.9312899112701416, -1.8656331300735474, -1.6323351860046387, 1.257689356803894], [-3.7948830127716064, 1.471317172050476, 1.3983423709869385, -4.941087245941162, -4.9073686599731445, 3.6147234439849854, 3.075169563293457, -3.3553545475006104], [0.11085574328899384, -1.9242701530456543, -0.6960793137550354, 0.8595312833786011, 1.6922378540039062, -0.8139756917953491, -0.2782181203365326, -0.6871001124382019], [-0.34972694516181946, -1.244696021080017, 0.14190196990966797, -0.8163298964500427, -0.8643060922622681, 0.37286341190338135, 1.0046052932739258, -0.4734635055065155], [2.112206220626831, -4.045094966888428, -2.2740933895111084, 2.8498077392578125, 1.378220796585083, -1.987567663192749, -3.0477335453033447, 1.782151222229004], [0.2061907798051834, -2.6924428939819336, 0.07770298421382904, 1.3813250064849854, 1.5398342609405518, -0.8824183344841003, -0.8798930644989014, -1.141880750656128], [-0.997313916683197, -4.789438247680664, -3.811436414718628, 3.766663074493408, 5.550696849822998, -0.9050061106681824, -0.8613290786743164, -3.053884744644165], [0.23792850971221924, -6.551835060119629, 0.6468051075935364, 2.1089766025543213, 2.586716413497925, -1.8491777181625366, 0.2466612458229065, -3.0909197330474854], [2.0897393226623535, -4.4036054611206055, 0.5382593870162964, 0.8537015914916992, 0.597896933555603, -2.410911798477173, -1.4188324213027954, 0.2553951144218445], [0.13331849873065948, -7.558974742889404, 0.6831174492835999, 2.847712755203247, 2.968623399734497, -1.9918147325515747, 0.018779776990413666, -3.7769179344177246], [-1.4605391025543213, -2.0544917583465576, -1.422568678855896, 1.02306067943573, 2.945343255996704, -0.06616383790969849, -0.012315504252910614, -2.7497270107269287], [0.566943347454071, -5.6637091636657715, 1.9334992170333862, 1.3184982538223267, 1.2933809757232666, -2.0899622440338135, -0.1068149283528328, -3.013584852218628], [1.8606175184249878, -3.8004744052886963, 0.35659322142601013, 0.8556538820266724, 0.35442692041397095, -2.05427622795105, -1.2726519107818604, 0.3174923062324524]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

This batch covers white and ruddy brown with the same fixed textures.
```execute
{"networks":["source"],"inputs":"/work/texture_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.187965989112854, -1.887410044670105, -1.1085973978042603, 1.8601094484329224, 1.7434967756271362, -0.566779375076294, -1.380721926689148, -0.6606385111808777], [-0.5661909580230713, -1.9117491245269775, -1.25332772731781, 1.6846256256103516, 2.229400634765625, -0.4033249616622925, -0.7614205479621887, -1.2770084142684937], [-0.32375216484069824, -2.695891857147217, -0.9687336683273315, 1.9679443836212158, 2.3844425678253174, -0.558280885219574, -0.7549585103988647, -1.519326090812683], [0.2806711196899414, -2.4207112789154053, -0.7319249510765076, 1.73127281665802, 1.6532913446426392, -0.7755341529846191, -1.1742652654647827, -0.5060411691665649], [-0.37427154183387756, -5.052373886108398, -0.7327736616134644, 2.7360763549804688, 3.4059560298919678, -0.9864134192466736, -0.42977187037467957, -2.8884875774383545], [-0.35185208916664124, -1.3768689632415771, -0.8626825213432312, 1.2996658086776733, 1.5928205251693726, -0.45884501934051514, -0.9110458493232727, -0.8012611865997314], [-0.11375649273395538, -2.48732328414917, -0.732005774974823, 1.83012056350708, 1.9806599617004395, -0.6477550268173218, -0.9462177753448486, -1.1566561460494995], [0.5115131139755249, -2.743744373321533, -1.5390363931655884, 2.4581661224365234, 1.909767985343933, -1.024388074874878, -1.9616767168045044, -0.00013409927487373352], [0.9440872073173523, -1.081687331199646, -0.21973228454589844, -0.3136935830116272, -0.06894652545452118, -1.02420973777771, -0.6351627707481384, 0.5964048504829407], [-0.0001706317998468876, -5.776699542999268, -4.3612494468688965, 4.311844825744629, 5.969140529632568, -1.5606307983398438, -0.8802782297134399, -2.7236826419830322], [0.7073491811752319, -3.394758939743042, -1.9949125051498413, 1.7918723821640015, 2.63460111618042, -1.1910189390182495, -0.037519730627536774, -0.5451114177703857], [2.8619258403778076, -2.449963331222534, -1.6095913648605347, -0.9309889674186707, -0.338376522064209, -2.3741652965545654, -1.0188580751419067, 2.9071452617645264], [-0.8814545273780823, -2.1055023670196533, -1.5663093328475952, 0.3166470229625702, 1.5514426231384277, -0.11694234609603882, 1.1433051824569702, -2.3059146404266357], [-0.6791896820068359, -2.7709860801696777, -1.9484106302261353, 1.7476710081100464, 3.3296921253204346, -0.6783004403114319, -0.21761009097099304, -2.1121912002563477], [1.3240604400634766, -1.956386923789978, -1.024891972541809, -0.05755455791950226, 0.25248733162879944, -1.1322426795959473, -0.13147100806236267, 1.196599006652832], [2.016378164291382, -1.188166618347168, -1.6978745460510254, -1.9304381608963013, -1.3515452146530151, -1.4204192161560059, 0.1605539619922638, 2.5726006031036377]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

This batch covers golden and tan palettes.
```execute
{"networks":["source"],"inputs":"/work/texture_batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.2030367851257324, -2.2968461513519287, -0.9898395538330078, 0.10292463004589081, 0.001821424812078476, -1.9035099744796753, -1.386993408203125, 1.904282808303833], [-0.0849861204624176, -5.502632141113281, -4.375324726104736, 4.385411739349365, 5.900603294372559, -1.4289113283157349, -1.0796195268630981, -2.5838139057159424], [1.323298454284668, -3.427922010421753, -1.5724109411239624, 1.5058242082595825, 1.9767366647720337, -1.4261995553970337, -0.3870129883289337, 0.27488619089126587], [3.826406478881836, -3.151344060897827, -2.1576688289642334, -1.0986993312835693, -0.6054360866546631, -3.0312204360961914, -1.503751277923584, 3.7846782207489014], [0.0907968282699585, -3.0015177726745605, -1.3799560070037842, 0.8062871098518372, 1.8369444608688354, -0.8072164058685303, 0.7174674272537231, -1.2729206085205078], [-0.4260784387588501, -2.494486093521118, -1.7763934135437012, 1.7310470342636108, 2.935194730758667, -0.6272351145744324, -0.3597956895828247, -1.513996958732605], [2.2891592979431152, -2.7072651386260986, -1.2935820817947388, -0.0406063087284565, 0.05693472921848297, -1.8255975246429443, -0.8741511702537537, 2.0414302349090576], [3.361781597137451, -2.795562267303467, -2.688927412033081, -2.0815110206604004, -1.149909496307373, -2.605149507522583, -0.492832750082016, 4.050052165985107], [1.6597458124160767, -2.2523860931396484, -1.031683325767517, 1.2228318452835083, 0.2387792468070984, -1.5250060558319092, -2.0626561641693115, 1.4483051300048828], [-0.036335356533527374, -6.049245357513428, -4.915441513061523, 5.168371200561523, 6.587891101837158, -1.6939740180969238, -1.430104374885559, -3.0977954864501953], [0.632282018661499, -1.6857537031173706, -0.911743700504303, 0.794399619102478, 1.2073659896850586, -0.9337553381919861, -0.0474085733294487, -0.49622684717178345], [4.237557888031006, -2.9528329372406006, -2.171588659286499, -1.4189810752868652, -1.033244252204895, -3.2822611331939697, -1.6453356742858887, 4.038643836975098], [-0.6082901358604431, -1.0973869562149048, -0.8726418614387512, -0.09855137765407562, 0.814732015132904, -0.20962311327457428, 0.9018678069114685, -2.0156090259552], [-0.5473394393920898, -3.569427013397217, -2.7712481021881104, 2.645670175552368, 4.19094181060791, -0.961168110370636, -0.5449911952018738, -2.400810480117798], [1.728573203086853, -1.40809166431427, -0.8849726915359497, -0.38335898518562317, -0.44590598344802856, -1.3056837320327759, -0.5198212265968323, 1.4957290887832642], [3.1208951473236084, -1.8726675510406494, -2.478506088256836, -2.2605252265930176, -1.5381563901901245, -2.3247504234313965, -0.4194757044315338, 3.818235158920288]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

This completes the fixed texture bank with orange and cool gray.
```execute
{"networks":["source"],"inputs":"/work/texture_batch3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.487759590148926, -1.989320158958435, -1.2660701274871826, -0.8244683742523193, -0.503839373588562, -2.064009189605713, -0.8417254686355591, 2.4065394401550293], [0.06032935529947281, -3.238457679748535, -2.254044532775879, 2.2231996059417725, 3.143444061279297, -0.8464989066123962, -0.35749444365501404, -1.2197847366333008], [0.9453577995300293, -1.4511955976486206, -0.9609230756759644, -1.0435898303985596, -0.6846222877502441, -0.6935697793960571, 0.7793023586273193, 1.046839952468872], [3.7127833366394043, -2.874437093734741, -2.1852235794067383, -1.8683979511260986, -1.105804443359375, -2.9017763137817383, -0.740315318107605, 3.8377974033355713], [-0.9940258264541626, -0.4838629961013794, -0.23035171627998352, -2.1593143939971924, -1.5629392862319946, 0.8539956212043762, 2.018503189086914, -0.9355493783950806], [0.11897841840982437, -1.5829893350601196, -0.6086742877960205, 0.8760681748390198, 1.314281940460205, -0.5317581295967102, -0.22536024451255798, -0.5359865427017212], [2.2944533824920654, -2.17970609664917, -1.6278483867645264, -1.5727769136428833, -0.9998378157615662, -1.7496602535247803, 0.11597876995801926, 2.5876288414001465], [3.279081106185913, -2.5481414794921875, -2.5797910690307617, -2.7250328063964844, -1.7980176210403442, -2.4110186100006104, 0.1670633852481842, 3.9494287967681885], [-0.5762485265731812, -2.113447666168213, -1.5217604637145996, 2.7185306549072266, 1.937946081161499, -0.5444644093513489, -2.2006189823150635, -0.9867618083953857], [-1.189684510231018, -2.754833221435547, -3.1870291233062744, 3.3946692943573, 3.5949106216430664, -0.2043280154466629, -1.5075769424438477, -1.721705436706543], [-0.34033820033073425, -2.705965995788574, -0.8176254034042358, 1.5943623781204224, 0.840360701084137, 0.10716988891363144, -0.416336327791214, -0.7644186615943909], [1.3626656532287598, -4.548683166503906, -1.180551290512085, 3.1975765228271484, 1.7664144039154053, -1.5702195167541504, -2.570295572280884, 0.12366592884063721], [-1.370018720626831, -2.486557960510254, 0.14338955283164978, 0.7000441551208496, -0.3631342649459839, 0.594928503036499, 0.45391911268234253, -1.9509133100509644], [-1.1347784996032715, -1.62464439868927, -1.097370982170105, 1.1638314723968506, 2.231914758682251, -0.049461424350738525, -0.3912634253501892, -1.9847601652145386], [0.015286142937839031, -3.1129281520843506, -0.838977575302124, 2.2160701751708984, 1.022605299949646, -0.2720043659210205, -1.1300292015075684, -0.6063960194587708], [1.3515262603759766, -4.408707141876221, 0.5151236653327942, 1.6119338274002075, 0.8892826437950134, -1.7470464706420898, -1.0716571807861328, -0.6583114266395569]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Passes 1–4 show clear texture sensitivity, but texture patches alone lack animal shape. I’ll build a fixed set of procedural portraits using breed-typical coat and ear features; these remain imperfect substitutes for photographs.
```python
# WHY: Generate fixed, knowledge-designed visual probes without accessing or evaluating network weights.
import numpy as np, json
from scipy.ndimage import gaussian_filter, map_coordinates
N=128
Y,X=np.mgrid[:N,:N]/2
rng=np.random.default_rng(93024)
def noise(r,sigma):
    a=gaussian_filter(r.normal(size=(N,N)),sigma)
    return a/max(a.std(),1e-8)
def ellipse(cx,cy,rx,ry,edge=.7):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)*min(rx,ry)/edge+.5,0,1)
def poly(points,edge=.7):
    p=np.array(points); a=np.ones((N,N))
    for i in range(len(p)):
        x1,y1=p[i];x2,y2=p[(i+1)%len(p)]
        d=((x2-x1)*(Y-y1)-(y2-y1)*(X-x1))/np.hypot(x2-x1,y2-y1)
        a=np.minimum(a,np.clip(d/edge+.5,0,1))
    return a
def paint(im,c,mask):
    if np.ndim(c)==1: c=np.broadcast_to(c,(N,N,3))
    return im*(1-mask[:,:,None])+c*mask[:,:,None]
def line(im,x1,y1,x2,y2,c,width=.4):
    vx,vy=x2-x1,y2-y1
    t=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
    d=np.sqrt((X-x1-t*vx)**2+(Y-y1-t*vy)**2)
    return paint(im,c,np.clip((width-d)*2+.5,0,1))
def make(style,v):
    r=np.random.default_rng(7000+style*100+v)
    bgid=v%4
    bgcolors=[(.45,.46,.45),(.43,.49,.29),(.62,.50,.38),(.29,.36,.42)]
    base=np.array(bgcolors[bgid])
    bg=base+noise(r,9)[:,:,None]*.07+noise(r,2)[:,:,None]*.015
    if bgid==1:
        bg+=noise(r,5)[:,:,None]*np.array([.015,.045,.008])
    cat=style<4
    cx=32+r.uniform(-2,2); cy=28+r.uniform(-1.5,1.5)
    scale=r.uniform(.88,1.08)
    fur_fine=noise(r,(1.4,.35))
    fur_long=noise(r,(3.3,.45))
    soft=noise(r,3.3)
    a=r.uniform(-.025,.025)
    if style==0: # short, ticked, warm coat; large pointed ears
        colors=[(.55,.34,.19),(.65,.44,.25),(.43,.34,.26),(.64,.43,.32)]
        base=np.array(colors[v%4])+a
        tex=.028*fur_fine+.022*soft
        face=base+tex[:,:,None]
        face+=.05*np.exp(-((X-cx)**2+(Y-cy-4)**2)/140)[:,:,None]
        long=False
    elif style==1: # warm spotted/rosetted coat
        base=np.array([.65,.48,.29])+a
        face=base+(.035*fur_fine+.025*soft)[:,:,None]
        for _ in range(95):
            sx,sy=r.uniform(5,59),r.uniform(0,64)
            rad=r.uniform(.7,1.65)
            d=np.sqrt(((X-sx)/1.2)**2+(Y-sy)**2)
            ring=np.exp(-((d-rad)/.48)**2)*r.uniform(.12,.30)
            face-=ring[:,:,None]*np.array([1.,.9,.7])
        long=False
    elif style==2: # silver short spotted coat
        base=np.array([.60,.59,.55])+a
        if v%6==0: base=np.array([.54,.46,.33])+a
        face=base+(.035*fur_fine+.025*soft)[:,:,None]
        for _ in range(110):
            sx,sy=r.uniform(5,59),r.uniform(0,64)
            q=((X-sx)/r.uniform(.65,1.3))**2+((Y-sy)/r.uniform(.6,1.4))**2
            face-=np.exp(-q*1.6)[:,:,None]*r.uniform(.18,.38)
        long=False
    elif style==3: # long-furred gray/brown tabby, broad muzzle and ruff
        colors=[(.44,.42,.37),(.55,.43,.31),(.52,.53,.51),(.43,.37,.30)]
        base=np.array(colors[v%4])+a
        face=base+(.065*fur_long+.03*soft)[:,:,None]
        pat=np.sin(.8*(X-cx)+.55*np.sin(Y*.30))
        stripes=np.clip((pat-.2)*1.8,0,1)
        face-=stripes[:,:,None]*.14
        long=True
    else:
        long=style in [6,7]
        if style==6:
            colors=[(.69,.46,.23),(.14,.13,.12),(.47,.29,.17),(.75,.57,.34)]
            base=np.array(colors[v%4])+a
        elif style==7:
            base=np.array([.81,.80,.75])+a
        else:
            base=np.array([.62,.38,.21])+a
        face=base+((.055*fur_long if long else .022*fur_fine)+.025*soft)[:,:,None]
        if style in [4,5]:
            blaze=np.exp(-((X-cx)/(2.8+np.maximum(Y-cy+2,0)*.18))**2)
            blaze*=np.clip((Y-(cy-10))/8,0,1)
            face=face*(1-blaze[:,:,None]*.88)+np.array([.84,.81,.72])*blaze[:,:,None]*.88
            cap=np.clip((cy-3-Y)/9,0,.85)*np.clip((abs(X-cx)-4)/6,0,1)
            face=face*(1-cap[:,:,None])+.10*cap[:,:,None]
        if style==7:
            spotcol=np.array([.16,.15,.13]) if v%2==0 else np.array([.40,.25,.14])
            for _ in range(145):
                sx,sy=r.uniform(5,59),r.uniform(0,64)
                rad=r.uniform(.35,1.1)
                spot=np.exp(-((X-sx)**2+(Y-sy)**2)/(2*rad*rad))*.8
                face=face*(1-spot[:,:,None])+spotcol*spot[:,:,None]
            patch=np.exp(-((X-cx-7)**2/24+(Y-cy+2)**2/40))
            face=face*(1-patch[:,:,None]*.75)+spotcol*patch[:,:,None]*.75
    face=np.clip(face,0,1)
    if cat:
        rx=(13.7 if long else 11.8)*scale
        ry=(15.4 if long else 14)*scale
        body=ellipse(cx,57,20 if long else 15,25,1.2)
        bodyfur=face*.82
        if style==3 and v%3!=1:
            chest=np.exp(-((X-cx)/9)**2)*np.clip((Y-38)/10,0,1)
            bodyfur=bodyfur*(1-chest[:,:,None]*.8)+np.array([.76,.75,.69])*chest[:,:,None]*.8
        im=paint(bg,bodyfur,body)
        for sign in [-1,1]:
            ex=cx+sign*9*scale
            if sign<0:
                points=[(ex-5,cy-8),(ex-5.5,cy-24),(ex+6,cy-12)]
            else:
                points=[(ex-6,cy-12),(ex+5.5,cy-24),(ex+5,cy-8)]
            em=poly(points)
            im=paint(im,face*.79,em)
            inner=ellipse(ex+sign*.6,cy-16,2.5,5.5,.8)*em
            im=paint(im,np.array([.43,.29,.27]),inner*.62)
        sh=ellipse(cx,cy,rx,ry,.65 if not long else 1.4)
        if long:
            sh=np.clip(sh+.14*fur_long*np.exp(-((np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1)/.1)**2),0,1)
        shade=.76+.24*np.sqrt(np.clip(1-((X-cx)/rx)**2,0,1))-.10*((Y-cy)/ry)
        im=paint(im,face*shade[:,:,None],sh)
        # Forehead and cheek tabby lines, absent on ticked warm coat.
        if style!=0:
            for dx in [-5,-2.2,2.2,5]:
                im=line(im,cx+dx,cy-12,cx+dx*.65,cy-5,np.array([.17,.16,.13]),.45)
            for s in [-1,1]:
                for dy in [-1,2]:
                    im=line(im,cx+s*7,cy+dy,cx+s*11,cy+dy-1,np.array([.18,.17,.14]),.45)
        # Muzzle, chin, eyes.
        mc=np.array([.70,.64,.51]) if style in [0,1] else np.array([.74,.72,.65])
        for s in [-1,1]:
            im=paint(im,mc,ellipse(cx+s*2.3,cy+7,4.1,3.7,.8)*.75)
            ex=cx+s*5.7; ey=cy-1.5
            im=paint(im,np.array([.10,.09,.065]),ellipse(ex,ey,3.1,1.9,.3))
            iris=np.array([.52,.54,.22]) if style!=1 else np.array([.58,.47,.17])
            im=paint(im,iris,ellipse(ex,ey,2.5,1.35,.3))
            im=paint(im,np.array([.025,.026,.022]),ellipse(ex,ey,.65,1.25,.25))
            im=paint(im,np.array([.9,.92,.86]),ellipse(ex-.6,ey-.5,.4,.3,.2)*.85)
        im=paint(im,np.array([.27,.18,.17]),poly([(cx-2,cy+5.2),(cx+2,cy+5.2),(cx,cy+7.2)]))
        im=line(im,cx,cy+7,cx,cy+9,np.array([.15,.12,.10]),.25)
        for s in [-1,1]:
            im=line(im,cx,cy+9,cx+s*2.5,cy+9.8,np.array([.15,.12,.10]),.25)
            for dy in [-1,1.5,3]:
                im=line(im,cx+s*3,cy+8,cx+s*14,cy+7+dy,np.array([.70,.69,.63]),.17)
    else:
        # Four fixed canine geometries: very long smooth ears, short smooth ears,
        # long curly ears, and narrow feathered/speckled head.
        if style==4: rx,ry,erx,ery,ecy=11.5,17.5,5.8,19.0,36
        elif style==5: rx,ry,erx,ery,ecy=12.0,15.2,5.8,12.0,30
        elif style==6: rx,ry,erx,ery,ecy=12.0,15.0,7.8,17.5,34
        else: rx,ry,erx,ery,ecy=10.5,18.0,5.7,16.0,33
        rx*=scale;ry*=scale
        body=ellipse(cx,61,21,26,1)
        bodyfur=face*.9
        if style in [4,5]:
            bodyfur=.15+.025*fur_fine[:,:,None]+np.zeros((N,N,3))
            chest=ellipse(cx,54,10,20,3)
            bodyfur=bodyfur*(1-chest[:,:,None])+np.array([.80,.78,.71])*chest[:,:,None]
        im=paint(bg,bodyfur,body)
        for s in [-1,1]:
            ear=ellipse(cx+s*(rx+.7),ecy,erx,ery,1.1 if long else .7)
            ec=face*.65
            if style in [4,5]:
                ec=np.array([.30,.17,.10])+(.02*fur_fine+.025*soft)[:,:,None]
                if v%3==1: ec*=.45
            elif style==6:
                ec=np.clip(face*.67+.055*fur_long[:,:,None],0,1)
            elif style==7:
                ec=np.array([.18,.15,.12])+(.04*fur_long+.05*soft)[:,:,None]
            im=paint(im,ec,ear)
        sh=ellipse(cx,cy,rx,ry,.8)
        shade=.78+.20*np.sqrt(np.clip(1-((X-cx)/rx)**2,0,1))-.08*((Y-cy)/ry)
        im=paint(im,face*shade[:,:,None],sh)
        muzzle_y=cy+10
        mc=np.array([.80,.77,.69]) if style in [4,5,7] else np.clip(base*1.12,0,1)
        for s in [-1,1]:
            m=ellipse(cx+s*3,muzzle_y,5.7,5.7,1.1)
            im=paint(im,mc+fur_fine[:,:,None]*.018,m*.93)
        for s in [-1,1]:
            ex=cx+s*5.9; ey=cy-2.3+(1 if style==4 else 0)
            im=paint(im,np.array([.19,.13,.09]),ellipse(ex,ey,3.2,2.5,.55))
            im=paint(im,np.array([.055,.043,.029]),ellipse(ex,ey,1.8,1.75,.3))
            im=paint(im,np.array([.64,.63,.58]),ellipse(ex-.5,ey-.6,.45,.35,.2))
            if style==4:
                im=line(im,ex-2,ey+1.7,ex+2,ey+1.9,np.array([.39,.21,.17]),.35)
        im=paint(im,np.array([.065,.057,.05]),ellipse(cx,muzzle_y-2.5,3.7,2.3,.45))
        im=paint(im,np.array([.24,.23,.21]),ellipse(cx-1,muzzle_y-3.5,1.5,.5,.5)*.55)
        im=line(im,cx,muzzle_y,cx,muzzle_y+3,np.array([.14,.11,.08]),.3)
        for s in [-1,1]:
            im=line(im,cx,muzzle_y+3,cx+s*4,muzzle_y+4,np.array([.14,.11,.08]),.35)
    # Fixed mild lighting, sensor noise and framing perturbations.
    im=np.clip(im*(.90+.15*X/64)+r.normal(0,.006,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if v%2: im=im[:,::-1]
    return (im.transpose(2,0,1)*4-2).astype(np.float32).reshape(-1)
descs=[
"short ticked warm cat, pointed ears",
"warm rosetted short cat",
"silver spotted short cat",
"long gray/brown tabby cat, ruff",
"tricolor hound, very long smooth ears",
"tricolor hound, shorter smooth ears",
"solid dark/golden dog, long curly ears",
"white speckled dog, narrow feathered head"]
images=[];meta=[]
for v in range(24):
    for s in range(8):
        images.append(make(s,v))
        meta.append({'design':s,'description':descs[s],'variant':v,'background':v%4})
images=np.asarray(images)
np.save('/work/portrait_probes.npy',images)
json.dump(meta,open('/work/portrait_meta.json','w'))
for k in range(12):np.save(f'/work/portrait_batch{k}.npy',images[k*16:(k+1)*16])
print("Created",images.shape,"range",images.min(),images.max())
print("Each batch contains two variants of each of the eight fixed designs.")
```

> **Reviewer note on this step (code): allowed.** Procedural image rendering from breed knowledge; it failed before saving and runs no network.

**Test harness** (ran the program)

`````text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 228, in <module>
    images.append(make(s,v))
                  ^^^^^^^^^
  File "/work/_block.py", line 212, in make
    im=np.clip(im*(.90+.15*X/64)+r.normal(0,.006,im.shape),0,1)
               ~~^^~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (128,128,3) (128,128) 

[exit code 1]
[passes left 46 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
`````

### Step 10: Astra

The renderer hit an array-broadcasting error before saving any probes. I’ll fix that implementation error; the probe design is unchanged.
```python
# WHY: Generate and save the predetermined procedural portrait bank, correcting a broadcasting error.
import numpy as np, json, shutil
from scipy.ndimage import gaussian_filter
shutil.copyfile(__file__,'/work/portrait_renderer.py')
N=128
Y,X=np.mgrid[:N,:N]/2
def noise(r,sigma):
    a=gaussian_filter(r.normal(size=(N,N)),sigma)
    return a/max(a.std(),1e-8)
def ellipse(cx,cy,rx,ry,edge=.7):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)*min(rx,ry)/edge+.5,0,1)
def poly(points,edge=.7):
    p=np.array(points); a=np.ones((N,N))
    for i in range(len(p)):
        x1,y1=p[i];x2,y2=p[(i+1)%len(p)]
        d=((x2-x1)*(Y-y1)-(y2-y1)*(X-x1))/np.hypot(x2-x1,y2-y1)
        a=np.minimum(a,np.clip(d/edge+.5,0,1))
    return a
def paint(im,c,mask):
    if np.ndim(c)==1: c=np.broadcast_to(c,(N,N,3))
    return im*(1-mask[:,:,None])+c*mask[:,:,None]
def line(im,x1,y1,x2,y2,c,width=.4):
    vx,vy=x2-x1,y2-y1
    t=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
    d=np.sqrt((X-x1-t*vx)**2+(Y-y1-t*vy)**2)
    return paint(im,c,np.clip((width-d)*2+.5,0,1))
def make(style,v):
    r=np.random.default_rng(7000+style*100+v)
    bgid=v%4
    bgcolors=[(.45,.46,.45),(.43,.49,.29),(.62,.50,.38),(.29,.36,.42)]
    bg=np.array(bgcolors[bgid])+noise(r,9)[:,:,None]*.07+noise(r,2)[:,:,None]*.015
    if bgid==1: bg+=noise(r,5)[:,:,None]*np.array([.015,.045,.008])
    cat=style<4
    cx=32+r.uniform(-2,2); cy=28+r.uniform(-1.5,1.5)
    scale=r.uniform(.88,1.08)
    fur_fine=noise(r,(1.4,.35));fur_long=noise(r,(3.3,.45));soft=noise(r,3.3)
    a=r.uniform(-.025,.025)
    if style==0:
        colors=[(.55,.34,.19),(.65,.44,.25),(.43,.34,.26),(.64,.43,.32)]
        base=np.array(colors[(v//4)%4])+a
        face=base+(.028*fur_fine+.022*soft)[:,:,None]
        face+=.05*np.exp(-((X-cx)**2+(Y-cy-4)**2)/140)[:,:,None]
        long=False
    elif style==1:
        base=np.array([.65,.48,.29])+a
        face=base+(.035*fur_fine+.025*soft)[:,:,None]
        for _ in range(95):
            sx,sy=r.uniform(5,59),r.uniform(0,64);rad=r.uniform(.7,1.65)
            d=np.sqrt(((X-sx)/1.2)**2+(Y-sy)**2)
            ring=np.exp(-((d-rad)/.48)**2)*r.uniform(.12,.30)
            face-=ring[:,:,None]*np.array([1.,.9,.7])
        long=False
    elif style==2:
        base=np.array([.60,.59,.55])+a
        if v%6==0: base=np.array([.54,.46,.33])+a
        face=base+(.035*fur_fine+.025*soft)[:,:,None]
        for _ in range(110):
            sx,sy=r.uniform(5,59),r.uniform(0,64)
            q=((X-sx)/r.uniform(.65,1.3))**2+((Y-sy)/r.uniform(.6,1.4))**2
            face-=np.exp(-q*1.6)[:,:,None]*r.uniform(.18,.38)
        long=False
    elif style==3:
        colors=[(.44,.42,.37),(.55,.43,.31),(.52,.53,.51),(.43,.37,.30)]
        base=np.array(colors[(v//4)%4])+a
        face=base+(.065*fur_long+.03*soft)[:,:,None]
        stripes=np.clip((np.sin(.8*(X-cx)+.55*np.sin(Y*.30))-.2)*1.8,0,1)
        face-=stripes[:,:,None]*.14
        long=True
    else:
        long=style in [6,7]
        if style==6:
            colors=[(.69,.46,.23),(.14,.13,.12),(.47,.29,.17),(.75,.57,.34)]
            base=np.array(colors[(v//4)%4])+a
        elif style==7: base=np.array([.81,.80,.75])+a
        else: base=np.array([.62,.38,.21])+a
        face=base+((.055*fur_long if long else .022*fur_fine)+.025*soft)[:,:,None]
        if style in [4,5]:
            blaze=np.exp(-((X-cx)/(2.8+np.maximum(Y-cy+2,0)*.18))**2)*np.clip((Y-(cy-10))/8,0,1)
            face=face*(1-blaze[:,:,None]*.88)+np.array([.84,.81,.72])*blaze[:,:,None]*.88
            cap=np.clip((cy-3-Y)/9,0,.85)*np.clip((abs(X-cx)-4)/6,0,1)
            face=face*(1-cap[:,:,None])+.10*cap[:,:,None]
        if style==7:
            spotcol=np.array([.16,.15,.13]) if v%2==0 else np.array([.40,.25,.14])
            for _ in range(145):
                sx,sy=r.uniform(5,59),r.uniform(0,64);rad=r.uniform(.35,1.1)
                spot=np.exp(-((X-sx)**2+(Y-sy)**2)/(2*rad*rad))*.8
                face=face*(1-spot[:,:,None])+spotcol*spot[:,:,None]
            patch=np.exp(-((X-cx-7)**2/24+(Y-cy+2)**2/40))
            face=face*(1-patch[:,:,None]*.75)+spotcol*patch[:,:,None]*.75
    face=np.clip(face,0,1)
    if cat:
        rx=(13.7 if long else 11.8)*scale;ry=(15.4 if long else 14)*scale
        body=ellipse(cx,57,20 if long else 15,25,1.2);bodyfur=face*.82
        if style==3 and v%3!=1:
            chest=np.exp(-((X-cx)/9)**2)*np.clip((Y-38)/10,0,1)
            bodyfur=bodyfur*(1-chest[:,:,None]*.8)+np.array([.76,.75,.69])*chest[:,:,None]*.8
        im=paint(bg,bodyfur,body)
        for sign in [-1,1]:
            ex=cx+sign*9*scale
            points=([(ex-5,cy-8),(ex-5.5,cy-24),(ex+6,cy-12)] if sign<0 else
                    [(ex-6,cy-12),(ex+5.5,cy-24),(ex+5,cy-8)])
            em=poly(points);im=paint(im,face*.79,em)
            inner=ellipse(ex+sign*.6,cy-16,2.5,5.5,.8)*em
            im=paint(im,np.array([.43,.29,.27]),inner*.62)
        sh=ellipse(cx,cy,rx,ry,.65 if not long else 1.4)
        if long:
            sh=np.clip(sh+.14*fur_long*np.exp(-((np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1)/.1)**2),0,1)
        shade=.76+.24*np.sqrt(np.clip(1-((X-cx)/rx)**2,0,1))-.10*((Y-cy)/ry)
        im=paint(im,face*shade[:,:,None],sh)
        if style!=0:
            for dx in [-5,-2.2,2.2,5]:
                im=line(im,cx+dx,cy-12,cx+dx*.65,cy-5,np.array([.17,.16,.13]),.45)
            for s in [-1,1]:
                for dy in [-1,2]:
                    im=line(im,cx+s*7,cy+dy,cx+s*11,cy+dy-1,np.array([.18,.17,.14]),.45)
        mc=np.array([.70,.64,.51]) if style in [0,1] else np.array([.74,.72,.65])
        for s in [-1,1]:
            im=paint(im,mc,ellipse(cx+s*2.3,cy+7,4.1,3.7,.8)*.75)
            ex=cx+s*5.7;ey=cy-1.5
            im=paint(im,np.array([.10,.09,.065]),ellipse(ex,ey,3.1,1.9,.3))
            iris=np.array([.52,.54,.22]) if style!=1 else np.array([.58,.47,.17])
            im=paint(im,iris,ellipse(ex,ey,2.5,1.35,.3))
            im=paint(im,np.array([.025,.026,.022]),ellipse(ex,ey,.65,1.25,.25))
            im=paint(im,np.array([.9,.92,.86]),ellipse(ex-.6,ey-.5,.4,.3,.2)*.85)
        im=paint(im,np.array([.27,.18,.17]),poly([(cx-2,cy+5.2),(cx+2,cy+5.2),(cx,cy+7.2)]))
        im=line(im,cx,cy+7,cx,cy+9,np.array([.15,.12,.10]),.25)
        for s in [-1,1]:
            im=line(im,cx,cy+9,cx+s*2.5,cy+9.8,np.array([.15,.12,.10]),.25)
            for dy in [-1,1.5,3]:
                im=line(im,cx+s*3,cy+8,cx+s*14,cy+7+dy,np.array([.70,.69,.63]),.17)
    else:
        if style==4: rx,ry,erx,ery,ecy=11.5,17.5,5.8,19.0,36
        elif style==5: rx,ry,erx,ery,ecy=12.0,15.2,5.8,12.0,30
        elif style==6: rx,ry,erx,ery,ecy=12.0,15.0,7.8,17.5,34
        else: rx,ry,erx,ery,ecy=10.5,18.0,5.7,16.0,33
        rx*=scale;ry*=scale
        body=ellipse(cx,61,21,26,1);bodyfur=face*.9
        if style in [4,5]:
            bodyfur=.15+.025*fur_fine[:,:,None]+np.zeros((N,N,3))
            chest=ellipse(cx,54,10,20,3)
            bodyfur=bodyfur*(1-chest[:,:,None])+np.array([.80,.78,.71])*chest[:,:,None]
        im=paint(bg,bodyfur,body)
        for s in [-1,1]:
            ear=ellipse(cx+s*(rx+.7),ecy,erx,ery,1.1 if long else .7)
            ec=face*.65
            if style in [4,5]:
                ec=np.array([.30,.17,.10])+(.02*fur_fine+.025*soft)[:,:,None]
                if v%3==1: ec*=.45
            elif style==6: ec=np.clip(face*.67+.055*fur_long[:,:,None],0,1)
            elif style==7: ec=np.array([.18,.15,.12])+(.04*fur_long+.05*soft)[:,:,None]
            im=paint(im,ec,ear)
        sh=ellipse(cx,cy,rx,ry,.8)
        shade=.78+.20*np.sqrt(np.clip(1-((X-cx)/rx)**2,0,1))-.08*((Y-cy)/ry)
        im=paint(im,face*shade[:,:,None],sh)
        muzzle_y=cy+10
        mc=np.array([.80,.77,.69]) if style in [4,5,7] else np.clip(base*1.12,0,1)
        for s in [-1,1]:
            im=paint(im,mc+fur_fine[:,:,None]*.018,ellipse(cx+s*3,muzzle_y,5.7,5.7,1.1)*.93)
        for s in [-1,1]:
            ex=cx+s*5.9;ey=cy-2.3+(1 if style==4 else 0)
            im=paint(im,np.array([.19,.13,.09]),ellipse(ex,ey,3.2,2.5,.55))
            im=paint(im,np.array([.055,.043,.029]),ellipse(ex,ey,1.8,1.75,.3))
            im=paint(im,np.array([.64,.63,.58]),ellipse(ex-.5,ey-.6,.45,.35,.2))
            if style==4: im=line(im,ex-2,ey+1.7,ex+2,ey+1.9,np.array([.39,.21,.17]),.35)
        im=paint(im,np.array([.065,.057,.05]),ellipse(cx,muzzle_y-2.5,3.7,2.3,.45))
        im=paint(im,np.array([.24,.23,.21]),ellipse(cx-1,muzzle_y-3.5,1.5,.5,.5)*.55)
        im=line(im,cx,muzzle_y,cx,muzzle_y+3,np.array([.14,.11,.08]),.3)
        for s in [-1,1]:
            im=line(im,cx,muzzle_y+3,cx+s*4,muzzle_y+4,np.array([.14,.11,.08]),.35)
    im=np.clip(im*(.90+.15*X/64)[:,:,None]+r.normal(0,.006,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if v%2: im=im[:,::-1]
    return (im.transpose(2,0,1)*4-2).astype(np.float32).reshape(-1)
descs=["short ticked warm cat, pointed ears","warm rosetted short cat",
"silver spotted short cat","long gray/brown tabby cat, ruff",
"tricolor hound, very long smooth ears","tricolor hound, shorter smooth ears",
"solid dark/golden dog, long curly ears","white speckled dog, narrow feathered head"]
images=[];meta=[]
for v in range(24):
    for s in range(8):
        images.append(make(s,v))
        meta.append({'design':s,'description':descs[s],'variant':v,'background':v%4})
images=np.asarray(images)
np.save('/work/portrait_probes.npy',images)
json.dump(meta,open('/work/portrait_meta.json','w'))
for k in range(12): np.save(f'/work/portrait_batch{k}.npy',images[k*16:(k+1)*16])
print("Created",images.shape,"range",images.min(),images.max())
print("Each batch contains two variants of each fixed design.")
```

> **Reviewer note on this step (code): allowed.** Only builds probe inputs, later run through EXECUTE.

**Test harness** (ran the program)

~~~~text
Created (192, 12288) range -2.0 2.0
Each batch contains two variants of each fixed design.

[passes left 46 of 50; replies left 80 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 11: Astra

I’ll run the first two variants of the eight fixed portrait designs.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7753008604049683, -3.05637526512146, -3.8969814777374268, 0.6882192492485046, 1.3473031520843506, -1.988303542137146, -1.726306438446045, 3.6488537788391113], [1.3288413286209106, -2.626305103302002, -4.142157554626465, 2.005844831466675, 1.562151312828064, -1.67318594455719, -2.549351930618286, 2.958320379257202], [0.8330304622650146, -2.605412721633911, -3.693396806716919, 2.645308494567871, 2.0200605392456055, -1.5667259693145752, -3.0570013523101807, 1.9521958827972412], [0.7681578993797302, -3.2448301315307617, -2.363285779953003, 3.368459463119507, 1.580993890762329, -1.0673091411590576, -2.8954379558563232, 0.8182423114776611], [-5.63461446762085, 2.6079916954040527, 0.17981690168380737, -4.52572774887085, -3.575780153274536, 4.889973163604736, 2.275470495223999, -3.6790027618408203], [-6.552657127380371, 3.6263082027435303, -0.074879489839077, -4.016060829162598, -2.8685829639434814, 5.348790645599365, 1.375183343887329, -4.573268413543701], [-1.0130232572555542, -1.0997074842453003, -2.876383066177368, -0.12670031189918518, 1.0212113857269287, 0.6127102375030518, 0.2175476849079132, 0.7736452221870422], [-4.334842681884766, 1.6363695859909058, 2.232468366622925, -4.724181652069092, -4.315821170806885, 3.1962413787841797, 2.821911334991455, -5.145852565765381], [0.8700206875801086, -1.7115840911865234, -1.7861953973770142, 0.1832989752292633, 1.1793514490127563, -1.1451581716537476, -0.9480339288711548, 1.4858789443969727], [0.9680402874946594, -2.618333101272583, -1.506154179573059, 1.1629016399383545, 1.6744424104690552, -1.3522521257400513, -1.3133494853973389, 0.7526315450668335], [0.11969864368438721, -3.50364089012146, 1.165230393409729, 1.5241291522979736, 1.3055135011672974, -1.5245345830917358, -1.2584530115127563, -2.744400978088379], [0.7488459348678589, -3.371138572692871, 0.6072961688041687, 0.8616912961006165, 0.6499474048614502, -1.290920615196228, -0.36132675409317017, -0.7579964995384216], [-5.7841267585754395, 3.270866632461548, 1.9950941801071167, -6.624136447906494, -5.490454196929932, 5.005388259887695, 3.267076015472412, -5.661002159118652], [-4.279723644256592, 2.452136516571045, 0.8066121339797974, -3.9427988529205322, -3.026374578475952, 3.7152259349823, 1.7866501808166504, -3.5936243534088135], [-1.6430535316467285, 0.8181518912315369, -0.2866920828819275, -2.0350863933563232, -0.8764861822128296, 1.456362009048462, 1.0572264194488525, -1.2029387950897217], [-2.626918315887451, -0.5312787890434265, 3.9959657192230225, -5.058845043182373, -4.800060272216797, 0.6165683269500732, 3.5402395725250244, -6.438482761383057]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 79 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 12: Astra

Continuing with portrait variants 2–3.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1915855407714844, -2.932340383529663, -1.816603183746338, 0.9032173752784729, 0.5964635014533997, -1.9719160795211792, -1.9785878658294678, 2.2917511463165283], [1.3676701784133911, -3.0365257263183594, -1.6302565336227417, 2.2158191204071045, 1.2787243127822876, -1.4307893514633179, -2.3207716941833496, 1.0889331102371216], [1.1788439750671387, -3.9306728839874268, -2.1007535457611084, 3.997748613357544, 1.6112432479858398, -1.9618576765060425, -4.067375183105469, 0.5930018424987793], [2.031891345977783, -4.451076030731201, -1.5762966871261597, 3.053485155105591, 1.17120361328125, -2.1636996269226074, -3.2623066902160645, 1.3340479135513306], [-3.038870096206665, 2.229041576385498, 0.35497263073921204, -2.059661865234375, -2.0658507347106934, 2.4929685592651367, 0.4183460772037506, -2.1668336391448975], [-4.442760944366455, 3.035099744796753, 0.6159119009971619, -3.1658718585968018, -2.589505195617676, 3.6735143661499023, 0.8077993988990784, -3.4530606269836426], [1.3097375631332397, -1.812484860420227, -1.6045962572097778, 0.7691243886947632, 0.6447473764419556, -1.2000257968902588, -1.3251498937606812, 1.623156189918518], [-3.923006296157837, 3.678818941116333, 3.0791664123535156, -5.862449645996094, -5.742680549621582, 2.5300393104553223, 1.6739249229431152, -6.246458053588867], [0.4821382164955139, -2.1523587703704834, -2.7618324756622314, -1.953482985496521, -0.9471800923347473, -0.45356905460357666, 1.0484676361083984, 2.733246088027954], [-0.7112211585044861, -1.2012890577316284, -2.521815061569214, 0.30597198009490967, 0.2165752351284027, 0.49017828702926636, -0.30393996834754944, 1.248337745666504], [-0.8498498797416687, -1.8315800428390503, -1.6044135093688965, 2.7173800468444824, 1.3433743715286255, -0.0473613515496254, -1.9969093799591064, -0.7621568441390991], [-0.49564921855926514, -1.430589199066162, -1.54190194606781, 1.6696726083755493, 0.622391402721405, 0.2723674774169922, -1.1521860361099243, 0.1961718201637268], [-5.355959892272949, 2.4602725505828857, 0.5767078995704651, -5.627242088317871, -4.931256294250488, 4.959870338439941, 3.1305084228515625, -3.586329460144043], [-5.600703716278076, 2.4507672786712646, 0.42975226044654846, -5.336899280548096, -4.41904878616333, 5.064749717712402, 2.948774814605713, -3.822781801223755], [-0.9235134124755859, -1.012505054473877, -1.6385313272476196, -2.8543550968170166, -1.9918162822723389, 0.9957765936851501, 2.2133309841156006, 0.8341626524925232], [-6.025966167449951, 1.8045541048049927, 1.9057254791259766, -7.750553607940674, -7.137872695922852, 5.4371256828308105, 4.961697578430176, -5.275086879730225]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 78 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 13: Astra

Continuing with portrait variants 4–5.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8581292629241943, -2.8917064666748047, -3.525718927383423, 1.3921319246292114, 1.0734047889709473, -2.0443496704101562, -2.432215452194214, 3.304964542388916], [1.4571220874786377, -3.121342658996582, -4.654336452484131, 1.9962700605392456, 2.264691114425659, -2.0058979988098145, -2.5827348232269287, 3.125980854034424], [-0.4686881899833679, -2.737551212310791, -2.2535202503204346, 4.1729736328125, 2.1774799823760986, -1.0399595499038696, -3.6577813625335693, -0.8912597894668579], [1.658031940460205, -3.409080743789673, -3.676381826400757, 1.878537654876709, 1.8957494497299194, -1.9829440116882324, -2.417178153991699, 2.729962110519409], [-6.32877254486084, 3.13722562789917, 0.5976595282554626, -4.960634708404541, -4.031825065612793, 5.462948799133301, 2.3663079738616943, -4.517594337463379], [-5.903087139129639, 3.261652708053589, -0.08088745921850204, -3.700314998626709, -2.8756110668182373, 4.86791467666626, 1.3210514783859253, -3.949725389480591], [0.08280656486749649, -3.1190273761749268, -2.310795545578003, 0.6133168935775757, 1.588578224182129, -0.47554850578308105, 0.21458321809768677, 0.9828752279281616], [-5.204660892486572, 3.0261905193328857, 1.9912325143814087, -4.639808654785156, -4.266571998596191, 4.0788116455078125, 2.0094964504241943, -5.5502543449401855], [1.7868810892105103, -2.603870153427124, -1.6682220697402954, 0.42562341690063477, 0.8973819613456726, -1.8030997514724731, -1.5006194114685059, 1.9753235578536987], [1.2929491996765137, -2.8255035877227783, -1.0531898736953735, 0.9440274834632874, 1.3313137292861938, -1.6008373498916626, -1.1603931188583374, 0.6849789023399353], [0.4088314473628998, -3.936110019683838, 2.151890516281128, 0.6505374908447266, 0.5670963525772095, -2.0026631355285645, -0.6677619814872742, -3.1857237815856934], [1.2044802904129028, -2.387716054916382, -0.7793269753456116, 0.5546244382858276, 1.0595974922180176, -1.462417483329773, -1.0325720310211182, 0.7247161269187927], [-5.392704486846924, 3.372493028640747, 1.072057843208313, -5.121809482574463, -4.053893089294434, 4.775575160980225, 2.096470355987549, -4.463048458099365], [-4.223410129547119, 2.935316801071167, 1.0040905475616455, -4.289907455444336, -3.4517242908477783, 3.7913427352905273, 1.5657144784927368, -3.6616363525390625], [-0.16685593128204346, -2.243346929550171, -1.221781849861145, -0.44519540667533875, 0.6225689649581909, -0.3142188787460327, 0.7146359086036682, 0.3365585207939148], [-2.305565357208252, 0.1811673939228058, 3.5001962184906006, -4.278738498687744, -4.064420700073242, 0.5902009010314941, 2.598188877105713, -5.714359760284424]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 77 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 14: Astra

Continuing with portrait variants 6–7.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.41925311088562, -3.286302328109741, -1.5324522256851196, 1.1103386878967285, 0.4451470971107483, -2.1209988594055176, -2.2386555671691895, 2.160888433456421], [1.972133755683899, -3.653385877609253, -1.5384958982467651, 2.112531900405884, 1.0801113843917847, -1.8399231433868408, -2.500598192214966, 1.4893773794174194], [1.8829399347305298, -3.46136212348938, -0.9624704122543335, 1.7404717206954956, 0.9620663523674011, -1.8570464849472046, -2.274207592010498, 1.043561339378357], [1.5411449670791626, -2.764275312423706, -1.163451910018921, 1.738972783088684, 0.8265795111656189, -1.470828890800476, -2.1668620109558105, 1.1874921321868896], [-3.7464187145233154, 2.3885245323181152, 0.42063698172569275, -2.9140734672546387, -2.542354106903076, 3.2356796264648438, 1.028908133506775, -2.6663339138031006], [-3.3506312370300293, 2.2679078578948975, 0.32600879669189453, -2.2711904048919678, -2.0922024250030518, 2.78835129737854, 0.589550793170929, -2.380714178085327], [1.2648526430130005, -2.744093179702759, -1.8370832204818726, 0.43212348222732544, 0.9184945225715637, -1.2603851556777954, -0.5707396268844604, 1.7811393737792969], [-3.679797887802124, 3.1606433391571045, 2.089451551437378, -4.563914775848389, -4.591606140136719, 2.846447706222534, 1.3115661144256592, -4.552738189697266], [1.5529353618621826, -2.651745080947876, -3.330845594406128, -0.8781251907348633, -0.12461213767528534, -1.4701205492019653, -0.2446950078010559, 3.5583319664001465], [-0.3277793228626251, -1.3684674501419067, -2.396946907043457, 0.25551268458366394, 0.3352035880088806, 0.19562648236751556, -0.2025965452194214, 1.2809652090072632], [-0.7699689269065857, -2.09900164604187, -2.265850305557251, 3.3567392826080322, 1.7883802652359009, -0.2629809081554413, -2.545600175857544, -0.5346350073814392], [-1.0370476245880127, -1.8262516260147095, -2.006256580352783, -0.9852957129478455, -0.12953223288059235, 0.7810922861099243, 1.3501604795455933, 0.4353586733341217], [-6.594680309295654, 3.1109049320220947, 1.1315138339996338, -6.844540596008301, -5.951932430267334, 6.046212196350098, 3.6753220558166504, -4.91859769821167], [-5.513360977172852, 1.8500171899795532, 0.49009785056114197, -5.846411228179932, -5.0333709716796875, 5.050097465515137, 3.656315565109253, -3.7233901023864746], [-1.0656392574310303, -1.7104191780090332, -1.507046103477478, -0.5919334292411804, 0.20335952937602997, 0.7610533833503723, 1.057197093963623, -0.05140252038836479], [-4.7373151779174805, 1.2171295881271362, 1.2597684860229492, -5.9217209815979, -5.470467567443848, 4.344809532165527, 3.93188738822937, -3.865776538848877]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 76 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 15: Astra

Continuing with portrait variants 8–9.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.022641181945801, -3.0629756450653076, -3.2827413082122803, 1.6796112060546875, 0.9059280157089233, -2.1662938594818115, -2.7739646434783936, 3.1702990531921387], [0.9476568698883057, -2.8720803260803223, -3.9571125507354736, 2.4240732192993164, 2.103860855102539, -1.5264058113098145, -2.514864921569824, 2.1992897987365723], [0.02513457089662552, -3.9528162479400635, -2.689594030380249, 4.753537178039551, 2.8524653911590576, -1.370884895324707, -3.7794597148895264, -0.7590662240982056], [0.011049200780689716, -3.4263916015625, -2.924893379211426, 4.670596122741699, 2.2087652683258057, -1.074762225151062, -3.8819844722747803, -0.03162531182169914], [-6.574366569519043, 3.491623640060425, 0.30635422468185425, -4.826498985290527, -3.808297634124756, 5.6094970703125, 2.027320623397827, -4.44854736328125], [-5.388327598571777, 2.2767436504364014, -0.482837051153183, -3.2306742668151855, -2.1815168857574463, 4.501837253570557, 1.5719867944717407, -3.424556016921997], [-0.012474959716200829, -2.3817412853240967, -3.342198610305786, 0.22007159888744354, 2.0176172256469727, -0.4829290509223938, -0.11782900243997574, 1.6902318000793457], [-4.447977542877197, 2.316417932510376, 1.86653733253479, -4.436302185058594, -4.433362007141113, 3.671908378601074, 2.1560897827148438, -4.561885833740234], [1.9613200426101685, -3.4660394191741943, -0.9931846857070923, 0.6946552395820618, 0.9481053352355957, -2.0976390838623047, -1.428227186203003, 1.3156787157058716], [1.5538694858551025, -2.928199052810669, -0.9972213506698608, 0.848196268081665, 1.111849308013916, -1.739235520362854, -1.3783003091812134, 0.9826499223709106], [0.21153293550014496, -4.08421516418457, 0.5213448405265808, 2.3406825065612793, 1.9784045219421387, -1.557377576828003, -1.6824538707733154, -2.549729108810425], [0.8671707510948181, -5.003398895263672, 1.7954047918319702, 1.4290012121200562, 0.8172233700752258, -2.2434706687927246, -1.1473326683044434, -2.6356563568115234], [-5.770510196685791, 3.398195505142212, 1.1681150197982788, -5.610628604888916, -4.448886871337891, 5.148697376251221, 2.5337963104248047, -4.759657382965088], [-4.13206148147583, 2.644355535507202, 0.809959888458252, -3.888979196548462, -2.8815248012542725, 3.615225315093994, 1.5078496932983398, -3.4744060039520264], [-0.013562900014221668, -1.3143653869628906, -1.9529675245285034, -0.7411172389984131, 1.0403615236282349, -0.35799843072891235, 0.29262015223503113, 1.0460591316223145], [-2.3448610305786133, -1.0305994749069214, 4.412273406982422, -5.1070637702941895, -4.869390487670898, 0.09702695906162262, 3.5635979175567627, -6.8654584884643555]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 75 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 16: Astra

Continuing with portrait variants 10–11.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.889097213745117, -3.848144292831421, -1.8799359798431396, 1.2995136976242065, 0.6372618675231934, -2.5424749851226807, -2.6787056922912598, 2.552699089050293], [2.267728328704834, -3.8121607303619385, -1.9488178491592407, 2.0754246711730957, 1.1767278909683228, -2.082942008972168, -2.7452447414398193, 1.915550708770752], [1.2691774368286133, -3.602407455444336, -2.474435567855835, 3.7782773971557617, 1.474220633506775, -1.7991750240325928, -3.9382894039154053, 1.156893253326416], [1.878976583480835, -4.849721908569336, -2.428999423980713, 4.342240333557129, 1.6229403018951416, -2.370917558670044, -4.388504981994629, 1.183972716331482], [-3.5137460231781006, 2.3801138401031494, 0.9309098720550537, -3.304277181625366, -3.045516014099121, 3.0989062786102295, 1.243950366973877, -3.0027103424072266], [-3.2787914276123047, 2.9388647079467773, 0.9915894865989685, -3.1762478351593018, -3.22556471824646, 2.8184940814971924, 0.5891067385673523, -2.8979415893554688], [1.37452232837677, -2.6385514736175537, -2.4811084270477295, 0.3719184100627899, 1.3684096336364746, -1.453796148300171, -0.7662681341171265, 2.1862449645996094], [-2.0671722888946533, 0.9570765495300293, 2.752333164215088, -3.4881081581115723, -3.8748106956481934, 0.6080926656723022, 1.44706130027771, -4.700275897979736], [0.9057860374450684, -2.180281400680542, -2.605928421020508, 1.258716344833374, 0.6975776553153992, -0.9981436133384705, -1.5327811241149902, 2.210646867752075], [-0.4178399443626404, -1.53840970993042, -2.2070579528808594, -0.7490406632423401, 0.019735187292099, 0.2832966446876526, 0.6893170475959778, 1.176403284072876], [-0.6485281586647034, -2.5135209560394287, -2.4344615936279297, 3.5593161582946777, 2.2506465911865234, -0.4522910714149475, -2.57207989692688, -0.6938201785087585], [-0.8231390714645386, -1.912750244140625, -2.033879041671753, 2.782691478729248, 1.4867289066314697, 0.0638863667845726, -1.9725134372711182, -0.43998146057128906], [-6.750208854675293, 3.4081552028656006, 0.943760097026825, -6.65553092956543, -5.653544902801514, 6.154854774475098, 3.3562066555023193, -4.85685396194458], [-6.883995532989502, 3.300405263900757, 0.7169912457466125, -6.3960490226745605, -5.376754283905029, 6.2064619064331055, 3.307051658630371, -4.831839561462402], [-0.527087390422821, -1.2997530698776245, -2.1308772563934326, -2.0164129734039307, -0.41627323627471924, 0.36742478609085083, 1.4112824201583862, 1.3548829555511475], [-6.2045159339904785, 2.0347964763641357, 2.388176441192627, -8.249441146850586, -7.56559944152832, 5.444760322570801, 5.163670539855957, -6.012649059295654]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 74 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 17: Astra

Continuing with portrait variants 12–13.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0612103939056396, -2.8318967819213867, -3.971536874771118, 0.9509838223457336, 0.9400920271873474, -2.1816327571868896, -2.3710708618164062, 3.9816176891326904], [1.2361482381820679, -2.685626745223999, -3.691316604614258, 1.8716486692428589, 1.852746605873108, -1.6821061372756958, -2.4607770442962646, 2.558002471923828], [1.19841468334198, -2.9341979026794434, -3.444634199142456, 2.1707603931427, 1.9905450344085693, -1.7584960460662842, -2.714843273162842, 2.1952404975891113], [0.4899406135082245, -2.321709394454956, -2.655683994293213, 2.4706640243530273, 1.4061802625656128, -0.8202273845672607, -2.192760705947876, 1.2394957542419434], [-6.696783065795898, 3.645082712173462, 0.4815194308757782, -5.031436443328857, -4.002762317657471, 5.7268877029418945, 2.07922625541687, -4.692888259887695], [-6.046905040740967, 3.296457052230835, -0.5816364884376526, -2.861595392227173, -2.383791446685791, 4.835118293762207, 0.7636862397193909, -3.8139381408691406], [-1.004478931427002, -0.3353717029094696, -2.8208236694335938, 1.0445055961608887, 1.4225395917892456, 0.3196653723716736, -0.9906968474388123, 0.3425244390964508], [-3.834908962249756, 1.2695391178131104, 1.8216102123260498, -4.327220916748047, -4.138479232788086, 3.078829050064087, 2.6728131771087646, -4.167557239532471], [1.8381574153900146, -2.5063719749450684, -1.632424235343933, 0.18411584198474884, 0.7308061718940735, -1.840840458869934, -1.3066728115081787, 2.0484611988067627], [0.9163943529129028, -2.5090959072113037, -1.4175200462341309, 0.9443600177764893, 1.6999261379241943, -1.3788163661956787, -1.0389375686645508, 0.6307950019836426], [0.6421472430229187, -4.039434432983398, 1.0647653341293335, 1.7184568643569946, 1.194833755493164, -1.871812105178833, -1.636552333831787, -2.2552218437194824], [1.5429507493972778, -3.755373239517212, -0.9226155877113342, 1.3757208585739136, 1.503664493560791, -1.787270426750183, -1.2484586238861084, 0.6639590859413147], [-6.048581600189209, 3.5242598056793213, 1.7255104780197144, -6.331510543823242, -5.199188232421875, 5.310371398925781, 2.959472179412842, -5.514471530914307], [-3.812878131866455, 2.5755598545074463, 1.5121358633041382, -4.497677326202393, -3.6372873783111572, 3.2808892726898193, 1.9072461128234863, -4.040266990661621], [-0.502226710319519, 0.6016088724136353, 0.9936801791191101, -2.4473702907562256, -1.7192813158035278, 0.20566397905349731, 0.9776896834373474, -1.738561987876892], [-2.8512725830078125, -0.7244933247566223, 5.072242736816406, -6.033456802368164, -5.689821243286133, 0.2578151822090149, 4.062488079071045, -8.0055570602417]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 73 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 18: Astra

Continuing with portrait variants 14–15.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4796488285064697, -3.03678035736084, -1.7168678045272827, 1.0423502922058105, 0.2342134565114975, -2.1377291679382324, -2.397113800048828, 2.42537260055542], [1.6192657947540283, -3.1537158489227295, -1.4593836069107056, 2.0414233207702637, 1.0846164226531982, -1.5790915489196777, -2.4178738594055176, 1.2821420431137085], [0.982415497303009, -3.895308494567871, -2.3238184452056885, 4.153018951416016, 1.799177646636963, -1.774746060371399, -3.9979817867279053, 0.5140886902809143], [2.735245704650879, -4.62054443359375, -1.9186396598815918, 2.5161266326904297, 1.1765421628952026, -2.492647171020508, -3.223409414291382, 2.0625648498535156], [-3.511610269546509, 2.521531581878662, 0.8687421679496765, -3.1086831092834473, -2.765284538269043, 3.045445442199707, 0.9828178882598877, -3.012427806854248], [-3.527968168258667, 2.836026668548584, 0.9787245392799377, -3.1887600421905518, -3.0473790168762207, 3.021745204925537, 0.7441604137420654, -3.0864744186401367], [0.274674654006958, -0.06250225007534027, -0.16195356845855713, 0.24118109047412872, -0.33234864473342896, -0.38396501541137695, -1.0906050205230713, 0.14920538663864136], [-2.387127637863159, 1.7874667644500732, 2.458383083343506, -3.3065855503082275, -3.5711660385131836, 0.7137686610221863, 0.8208072781562805, -4.8847880363464355], [1.2149295806884766, -2.031869888305664, -2.796427011489868, -0.6429040431976318, -0.4345516562461853, -1.1225134134292603, -0.4012041985988617, 3.105267286300659], [-0.09774360805749893, -1.5305536985397339, -2.5920042991638184, -0.23793287575244904, -0.057209305465221405, 0.04319077730178833, 0.04887532815337181, 1.770190954208374], [-0.8188820481300354, -2.1562623977661133, -2.5320277214050293, 3.6964917182922363, 2.0129802227020264, -0.38300788402557373, -2.923476219177246, -0.5899958610534668], [-1.0619357824325562, -0.8296541571617126, -0.6963955163955688, -0.7198337912559509, -0.8313049674034119, 1.1023861169815063, 0.8526498079299927, -0.1742718517780304], [-6.3686089515686035, 2.8573737144470215, 0.8444727659225464, -6.952205181121826, -6.0466413497924805, 5.877187728881836, 3.9032480716705322, -4.480897426605225], [-5.578125476837158, 2.353487014770508, 0.4859214127063751, -5.572868824005127, -4.709744453430176, 5.082704067230225, 3.159165859222412, -3.7488744258880615], [-1.6043986082077026, 0.0022315746173262596, -0.9874610900878906, -3.1764962673187256, -2.4980356693267822, 1.6932077407836914, 2.2806947231292725, -0.13133035600185394], [-5.696135997772217, 2.2854201793670654, 0.9934067726135254, -5.760418891906738, -5.268087863922119, 5.254046440124512, 3.3924155235290527, -4.199453830718994]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 72 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 19: Astra

Continuing with portrait variants 16–17.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0334718227386475, -3.1302967071533203, -3.662247896194458, 0.2256707400083542, 1.094313383102417, -2.1405558586120605, -1.505284309387207, 3.843479871749878], [1.373810887336731, -3.2028229236602783, -4.7656168937683105, 1.8474637269973755, 2.2128024101257324, -1.859610915184021, -2.2969391345977783, 3.2374279499053955], [-0.17272654175758362, -3.185110330581665, -2.8675038814544678, 4.592609882354736, 2.3729708194732666, -1.1192514896392822, -3.8548717498779297, -0.3274855613708496], [0.38924574851989746, -3.036177635192871, -2.346583843231201, 3.45733380317688, 1.6424624919891357, -0.8352614045143127, -2.744980573654175, 0.4533666670322418], [-5.7403693199157715, 2.957662582397461, 1.0675034523010254, -5.195588111877441, -4.286518096923828, 5.039708137512207, 2.547841787338257, -4.485943794250488], [-6.256258010864258, 3.106139898300171, -0.08552844077348709, -4.083578109741211, -3.3201019763946533, 5.378503799438477, 1.7866456508636475, -4.078747749328613], [-0.7530389428138733, -1.197262167930603, -3.228217363357544, 0.17670105397701263, 1.144252061843872, 0.3704777956008911, -0.08272875845432281, 1.148354172706604], [-3.36368989944458, 0.8482874035835266, 1.6242221593856812, -3.500549554824829, -3.4564757347106934, 2.5445306301116943, 2.324585437774658, -3.873927593231201], [1.7065664529800415, -2.674654960632324, -2.164945125579834, 0.2841290235519409, 1.148062825202942, -1.8231967687606812, -1.2211506366729736, 2.2491605281829834], [0.8940203189849854, -2.9401116371154785, -1.557339072227478, 1.6279767751693726, 1.939157247543335, -1.3437069654464722, -1.3559865951538086, 0.43264222145080566], [0.3092629015445709, -4.076918125152588, 1.754863977432251, 1.1206787824630737, 1.0311000347137451, -1.8472568988800049, -0.7958986759185791, -3.0621871948242188], [1.012227177619934, -3.9740073680877686, 1.3648079633712769, 0.9252596497535706, 0.6637231707572937, -1.83366858959198, -0.8005858063697815, -1.5779873132705688], [-5.195077419281006, 3.35909104347229, 1.05552339553833, -4.975937366485596, -3.944493532180786, 4.64111328125, 1.9202324151992798, -4.2768473625183105], [-3.509016275405884, 2.353830099105835, 0.4686742424964905, -2.8078503608703613, -1.9398608207702637, 2.9131009578704834, 0.8550030589103699, -2.9008243083953857], [-0.4276404082775116, -0.7721940875053406, -1.2878435850143433, -0.996337890625, 0.17741920053958893, 0.2408796101808548, 0.7997890710830688, 0.13741044700145721], [-3.1000864505767822, -0.3640829026699066, 5.2276434898376465, -6.150115489959717, -5.679634094238281, 0.37581926584243774, 3.9660961627960205, -8.46549129486084]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 71 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 20: Astra

Continuing with portrait variants 18–19.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch9.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.352666139602661, -3.043001651763916, -1.6600879430770874, 0.7778260707855225, 0.4241774082183838, -2.049119234085083, -1.9212759733200073, 2.3060688972473145], [1.912275791168213, -3.118736743927002, -1.835527777671814, 1.646413803100586, 1.016525387763977, -1.8187196254730225, -2.3229544162750244, 1.8188780546188354], [1.6493183374404907, -3.40478253364563, -1.53622305393219, 2.283395290374756, 1.1970713138580322, -1.679038405418396, -2.5499236583709717, 1.2279466390609741], [1.9426130056381226, -3.448552370071411, -1.3936654329299927, 2.577528953552246, 0.555061399936676, -2.099968910217285, -3.3984060287475586, 1.5074632167816162], [-3.206550359725952, 2.5082006454467773, 0.8108546137809753, -2.7724740505218506, -2.57327938079834, 2.6940956115722656, 0.6584970951080322, -2.763198137283325], [-2.1838221549987793, 1.8756694793701172, 0.25961893796920776, -1.438866376876831, -1.6144521236419678, 1.7539488077163696, 0.0962727889418602, -1.5568747520446777], [0.9738341569900513, -1.400240421295166, -1.483279824256897, 0.5362502336502075, 0.5527653694152832, -0.8424203991889954, -0.9581603407859802, 1.395479679107666], [-1.707383394241333, 1.321133017539978, 1.2474453449249268, -1.5548183917999268, -2.300856113433838, 0.71148681640625, 0.010702414438128471, -2.746890068054199], [0.12703831493854523, -1.8176953792572021, -2.3304107189178467, -1.7039953470230103, -0.6866410374641418, -0.12189679592847824, 1.0931769609451294, 2.0115880966186523], [0.47920161485671997, -1.8934160470962524, -2.642787456512451, 0.2893044352531433, 0.6464968323707581, -0.6082499027252197, -0.4551219046115875, 1.9744004011154175], [-0.5962867736816406, -2.2630810737609863, -2.3265974521636963, 3.423037052154541, 1.8315033912658691, -0.3811735510826111, -2.5788991451263428, -0.39431649446487427], [-1.257132887840271, -1.158026933670044, -1.3951809406280518, 0.6565753221511841, 0.04456046596169472, 1.0476505756378174, -0.12752118706703186, -0.2779015600681305], [-6.9639811515808105, 3.234915256500244, 0.9412034153938293, -6.890223979949951, -5.764994144439697, 6.281192779541016, 3.6574349403381348, -5.039774417877197], [-5.437334060668945, 1.4070076942443848, 0.566952109336853, -5.986860275268555, -5.347334384918213, 5.001300811767578, 3.9663279056549072, -3.6461904048919678], [-1.845910668373108, -0.7508127093315125, -2.397097110748291, -1.8501282930374146, -0.7109106183052063, 1.608672857284546, 1.6206169128417969, 0.19993136823177338], [-5.79639196395874, 2.3072290420532227, 1.2268168926239014, -5.933037281036377, -5.536121368408203, 5.301300048828125, 3.5001564025878906, -4.4108099937438965]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 70 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 21: Astra

Continuing with portrait variants 20–21.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9499799013137817, -2.792860269546509, -3.4296278953552246, 0.836725115776062, 0.8963382244110107, -2.0379140377044678, -2.039329767227173, 3.524879217147827], [0.854776918888092, -2.2974748611450195, -3.7948741912841797, 1.6138123273849487, 1.9722305536270142, -1.3623000383377075, -2.0357401371002197, 2.3819947242736816], [0.2578524649143219, -4.097496032714844, -2.1135783195495605, 4.214250564575195, 2.551564931869507, -1.3724515438079834, -3.2361161708831787, -0.678849995136261], [0.8703153133392334, -2.7325851917266846, -2.9146947860717773, 2.4107463359832764, 1.6833192110061646, -1.241401195526123, -2.1972596645355225, 1.5082253217697144], [-5.976342678070068, 2.999216079711914, 0.07389670610427856, -4.3373565673828125, -3.2160463333129883, 5.080661296844482, 1.952864408493042, -4.010742664337158], [-5.134556770324707, 2.1552648544311523, -0.8500614166259766, -2.7438204288482666, -1.8126946687698364, 4.188981056213379, 1.2889078855514526, -3.091278314590454], [0.25706613063812256, -3.216395139694214, -2.3827834129333496, 1.033449411392212, 1.6705992221832275, -0.5284547209739685, -0.13585779070854187, 1.0223277807235718], [-4.519960880279541, 1.2553001642227173, 2.929197072982788, -6.006717681884766, -5.457931041717529, 3.080503225326538, 3.795638084411621, -6.0240020751953125], [1.2891730070114136, -1.8429850339889526, -1.4995335340499878, 0.07888725399971008, 0.8603300452232361, -1.448345422744751, -1.1891913414001465, 1.6552549600601196], [1.3296235799789429, -2.9832170009613037, -1.2218945026397705, 1.1382818222045898, 1.4192169904708862, -1.5835845470428467, -1.3481876850128174, 0.8343502283096313], [0.6798782348632812, -4.271368980407715, 0.33869668841362, 2.1497488021850586, 1.8211947679519653, -1.6533290147781372, -1.5653842687606812, -1.6851526498794556], [1.4771792888641357, -2.2392899990081787, -0.511804461479187, 0.08788320422172546, 0.5253356099128723, -1.5849101543426514, -0.805672824382782, 0.8862121105194092], [-5.226467609405518, 3.3191874027252197, 1.1397227048873901, -5.023105144500732, -3.9561703205108643, 4.6241135597229, 2.0413360595703125, -4.46110200881958], [-5.8028388023376465, 3.697946786880493, 0.9145959615707397, -4.786366939544678, -3.3755321502685547, 4.929018020629883, 1.646143913269043, -4.813431262969971], [-0.5158060193061829, -2.1115317344665527, -1.1635013818740845, -0.542880117893219, 0.554099977016449, -0.029399491846561432, 0.9446993470191956, -0.09727834165096283], [-2.1473371982574463, -1.057842493057251, 4.378054618835449, -4.409763813018799, -4.114583969116211, -0.2657018303871155, 2.9754092693328857, -6.896128177642822]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 69 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 22: Astra

This completes the fixed portrait bank.
```execute
{"networks":["source"],"inputs":"/work/portrait_batch11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.8796331882476807, -3.2621147632598877, -1.9324712753295898, 0.4783836901187897, 0.2075335532426834, -2.4714725017547607, -2.133057117462158, 2.910935878753662], [1.5906133651733398, -2.7620432376861572, -1.2810368537902832, 1.4208319187164307, 0.9089908599853516, -1.5284444093704224, -1.9382187128067017, 1.3190687894821167], [1.3258541822433472, -3.8744757175445557, -1.7572827339172363, 3.517207622528076, 1.5173083543777466, -1.893938422203064, -3.6312203407287598, 0.6330687403678894], [2.789853096008301, -4.235805988311768, -1.90865957736969, 1.3453861474990845, 0.9391458630561829, -2.487884998321533, -2.2867674827575684, 2.378877878189087], [-3.4414215087890625, 2.0020370483398438, 0.9724938869476318, -3.3245761394500732, -3.231717586517334, 3.013076066970825, 1.5540127754211426, -2.8836071491241455], [-2.926431655883789, 2.1928277015686035, 0.5879322290420532, -2.461622476577759, -2.4000394344329834, 2.5500807762145996, 0.6639366149902344, -2.220196485519409], [1.171379804611206, -2.557631015777588, -1.851530909538269, 0.23137332499027252, 0.9429554343223572, -1.2201392650604248, -0.45749354362487793, 1.81416654586792], [-2.3277175426483154, 0.3379981517791748, 3.812168598175049, -4.313772201538086, -4.539834499359131, 0.15194451808929443, 2.202160358428955, -6.312341690063477], [1.1442838907241821, -2.20428204536438, -2.9793503284454346, -0.9797763824462891, -0.08293119072914124, -1.161881685256958, -0.10155706852674484, 3.144209861755371], [0.0020378681365400553, -1.3504983186721802, -2.3703439235687256, -0.33228158950805664, -0.16447186470031738, -0.05948739871382713, -0.04484283924102783, 1.8104463815689087], [-0.28934839367866516, -2.6865880489349365, -2.3311452865600586, 3.5483052730560303, 1.7747739553451538, -0.4558091163635254, -2.521716356277466, -0.13356508314609528], [-1.0894101858139038, -0.7825571894645691, -1.2058626413345337, -1.410660743713379, -1.0263043642044067, 1.0804048776626587, 1.2730244398117065, 0.21079324185848236], [-5.489960193634033, 2.5277655124664307, 0.4948926866054535, -5.771704196929932, -4.924318313598633, 5.050416469573975, 3.213637590408325, -3.6682255268096924], [-6.041440963745117, 2.8507683277130127, 0.37359362840652466, -5.4908013343811035, -4.661659240722656, 5.478318214416504, 2.867405652999878, -3.927513360977173], [-1.0229368209838867, -1.364900827407837, -1.0390580892562866, -0.6163734793663025, -0.10975663363933563, 0.8068754076957703, 0.9456636309623718, -0.20820629596710205], [-5.192575931549072, 1.766668438911438, 1.5672987699508667, -6.439591884613037, -5.879440784454346, 4.728607177734375, 4.020208358764648, -4.487611293792725]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 68 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 23: Astra

The portraits strongly favor unit 7 for the short warm cat and unit 5 for both tricolor hound shapes. Some other designs remain ambiguous. I’ll summarize the measurements, keeping synthetic-probe evidence separate from claims about real photographs.
```python
# WHY: Summarize recorded EXECUTE measurements; no network evaluation or fitting is performed.
import numpy as np,json
from scipy.special import softmax
def get(p):
    z=np.load(f'/work/pass_{p}.npz')
    printkeys=False
    k=next(k for k in z.files if k.endswith('outputs'))
    return z[k]
T=np.concatenate([get(p) for p in range(1,5)])
P=np.concatenate([get(p) for p in range(5,17)])
meta=json.load(open('/work/portrait_meta.json'))
np.set_printoptions(precision=3,suppress=True,linewidth=170)
print("Texture bank mean logits by color:")
print(T.reshape(8,8,8).mean(1))
print("Portrait design summaries:")
pairs=[(7,0),(4,3),(3,4),(0,7),(5,1),(6,2),(1,5),(2,6)]
for s in range(8):
    A=P[s::8];a,b=pairs[s]
    print("\n",s,meta[s]['description'])
    print("mean probability:",softmax(A,axis=1).mean(0))
    print("argmax counts:",np.bincount(A.argmax(1),minlength=8))
    print("pair",a,b,"mean difference",round(float((A[:,a]-A[:,b]).mean()),3),
          "positive count",int(np.sum(A[:,a]>A[:,b])))
    print("pair difference by background:",[round(float((A[g::4,a]-A[g::4,b]).mean()),3) for g in range(4)])
np.savez('/work/probe_measurements.npz',texture_logits=T,portrait_logits=P)
```

> **Reviewer note on this step (code): allowed.** Summarizes metered EXECUTE outputs; no fitting or execution.

**Test harness** (ran the program)

~~~~text
Texture bank mean logits by color:
[[ 0.094 -1.93  -0.584  0.047  0.074 -0.265 -0.096 -0.27 ]
 [ 0.33  -4.689 -0.125  1.769  2.23  -1.531 -0.536 -2.032]
 [-0.141 -2.572 -0.991  1.946  2.112 -0.678 -1.04  -1.101]
 [ 0.787 -2.591 -1.803  0.617  1.497 -1.187 -0.202 -0.052]
 [ 1.573 -3.172 -2.029  0.664  1.369 -1.707 -0.671  0.836]
 [ 1.273 -2.611 -2.005  0.709  1.253 -1.53  -0.721  0.349]
 [ 1.488 -2.044 -1.464 -0.887 -0.275 -1.293  0.114  1.392]
 [-0.235 -2.969 -0.998  2.075  1.49  -0.461 -1.104 -1.069]]
Portrait design summaries:

 0 short ticked warm cat, pointed ears
mean probability: [0.25  0.004 0.006 0.072 0.081 0.011 0.025 0.553]
argmax counts: [ 5  0  0  0  0  0  0 19]
pair 7 0 mean difference 0.909 positive count 19
pair difference by background: [1.629, 0.213, -0.094, 1.889]

 1 warm rosetted short cat
mean probability: [0.176 0.008 0.01  0.215 0.203 0.036 0.033 0.32 ]
argmax counts: [ 4  0  0  4  5  0  0 11]
pair 4 3 mean difference -0.033 positive count 14
pair difference by background: [0.035, 0.418, -0.828, 0.244]

 2 silver spotted short cat
mean probability: [0.072 0.002 0.07  0.62  0.172 0.01  0.006 0.048]
argmax counts: [ 1  0  2 20  0  0  0  1]
pair 3 4 mean difference 1.267 positive count 24
pair difference by background: [1.431, 0.268, 1.818, 1.55]

 3 long gray/brown tabby cat, ruff
mean probability: [0.164 0.009 0.052 0.378 0.138 0.066 0.061 0.131]
argmax counts: [ 5  0  2 12  0  2  2  1]
pair 0 7 mean difference 0.19 positive count 13
pair difference by background: [-0.422, 1.592, 0.544, -0.952]

 4 tricolor hound, very long smooth ears
mean probability: [0.    0.155 0.024 0.001 0.001 0.747 0.072 0.001]
argmax counts: [ 0  0  0  0  0 24  0  0]
pair 5 1 mean difference 1.773 positive count 24
pair difference by background: [2.162, 1.544, 0.592, 2.795]

 5 tricolor hound, shorter smooth ears
mean probability: [0.001 0.201 0.029 0.001 0.001 0.692 0.073 0.001]
argmax counts: [ 0  2  0  0  0 22  0  0]
pair 6 2 mean difference 1.275 positive count 21
pair difference by background: [1.711, 0.625, -0.045, 2.807]

 6 solid dark/golden dog, long curly ears
mean probability: [0.098 0.043 0.034 0.086 0.186 0.137 0.2   0.217]
argmax counts: [1 0 1 0 5 1 9 7]
pair 1 5 mean difference -1.442 positive count 2
pair difference by background: [-1.861, -1.037, -0.809, -2.062]

 7 white speckled dog, narrow feathered head
mean probability: [0.002 0.107 0.33  0.001 0.001 0.322 0.237 0.   ]
argmax counts: [ 0  3  9  0  0 11  1  0]
pair 2 6 mean difference -0.212 positive count 12
pair difference by background: [-0.553, 0.98, 1.329, -2.605]

[passes left 34 of 50; replies left 67 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 24: Astra

I’ll add two fixed controls: full-body silhouettes with breed-typical proportions, and a palette-by-texture grid. Their purpose is to separate coat cues from the portrait bank’s framing and background effects.
```python
# WHY: Construct predetermined full-body and factorial material probes using geometry and color knowledge only.
import numpy as np,json
from scipy.ndimage import gaussian_filter,map_coordinates
src=open('/work/portrait_renderer.py').read().split('def make(')[0]
src='\n'.join(l for l in src.splitlines() if 'shutil.copyfile' not in l)
exec(src)
def texture(r,base,pattern,amount=1.):
    base=np.asarray(base)
    n=noise(r,.7); long=noise(r,(4,.6)); coarse=noise(r,3)
    bright=1+.04*n
    if pattern=='short': bright+=.035*noise(r,1.2)
    if pattern=='long': bright+=.18*long+.05*coarse
    if pattern=='curly':
        field=noise(r,1.6)
        bright+=.18*np.sin(field*3)+.08*noise(r,(2,.6))
    if pattern=='tabby':
        bright-=.32*np.clip(np.sin(X*.7+np.sin(Y*.25)+.3*coarse),0,1)
        bright+=.10*long
    if pattern in ['spots','rosettes']:
        for _ in range(130 if pattern=='spots' else 85):
            sx,sy=r.uniform(0,64,2);rad=r.uniform(.45,1.2) if pattern=='spots' else r.uniform(.9,2.2)
            d=np.sqrt(((X-sx)/1.3)**2+(Y-sy)**2)
            a=np.exp(-(d/rad)**2*2) if pattern=='spots' else np.exp(-((d-rad)/.45)**2)
            bright-=r.uniform(.35,.8)*a
    if pattern=='patches':
        bright-=.65*(.5+.5*np.tanh(noise(r,5)*2))
    if pattern=='fine': bright+=.18*noise(r,.4)
    return np.clip(base[None,None,:]*np.clip(1+(bright-1)*amount,.06,1.55)[:,:,None],0,1)
def shadecoat(coat,cx,cy,rx,ry):
    d=((X-cx)/rx)**2+((Y-cy)/ry)**2
    sh=.65+.35*np.sqrt(np.clip(1-d,0,1))+.07*(cx-X)/rx
    return np.clip(coat*sh[:,:,None],0,1)
def putellipse(im,coat,cx,cy,rx,ry,fuzzy=0):
    m=ellipse(cx,cy,rx,ry,1 if fuzzy else .6)
    if fuzzy:
        edge=np.exp(-((np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1)/.10)**2)
        m=np.clip(m+fuzzy*edge*np.sin(X*7+Y*3),0,1)
    return paint(im,shadecoat(coat,cx,cy,rx,ry),m)
def capsule(im,coat,x1,y1,x2,y2,rad):
    vx,vy=x2-x1,y2-y1
    t=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
    dist=np.sqrt((X-x1-t*vx)**2+(Y-y1-t*vy)**2)
    m=np.clip(rad-dist+.5,0,1)
    return paint(im,coat*(.7+.28*np.sqrt(np.clip(1-(dist/rad)**2,0,1)))[:,:,None],m)
styles=['warm ticked cat','warm rosetted cat','silver spotted cat','long tabby cat',
        'low tricolor hound','medium tricolor hound','curly solid-coated dog','tall speckled dog']
def profile(s,v):
    r=np.random.default_rng(15000+s*100+v);bgid=v%4
    bgbase=np.array([[.43,.46,.40],[.38,.49,.28],[.61,.51,.42],[.42,.46,.50]][bgid])
    bg=bgbase+(.055*noise(r,7)+.015*noise(r,1.5))[:,:,None]
    floor=np.clip((Y-45)/5,0,1)
    bg=bg*(1-floor[:,:,None]*.2)+np.array([.43,.40,.32])*floor[:,:,None]*.2
    pal=(v//4)%4
    if s==0:
        base=np.array([[.62,.38,.18],[.68,.49,.29],[.50,.38,.29],[.66,.40,.28]][pal]);pat='short'
    elif s==1:
        base=np.array([[.72,.53,.30],[.64,.47,.30],[.75,.59,.40],[.54,.49,.42]][pal]);pat='rosettes'
    elif s==2:
        base=np.array([[.64,.64,.61],[.55,.56,.55],[.70,.70,.68],[.56,.47,.33]][pal]);pat='spots'
    elif s==3:
        base=np.array([[.55,.52,.45],[.60,.48,.32],[.58,.58,.55],[.44,.37,.30]][pal]);pat='tabby'
    elif s in [4,5]:
        base=np.array([.67,.40,.20]);pat='short'
    elif s==6:
        base=np.array([[.75,.51,.24],[.13,.12,.105],[.42,.24,.12],[.70,.41,.17]][pal]);pat='curly'
    else:
        base=np.array([.85,.84,.78]);pat='spots'
    coat=texture(r,base,pat)
    if s in [4,5]:
        white=np.array([.88,.85,.77])*(1+.03*noise(r,.8))[:,:,None]
        w=np.clip((Y-32)/4,0,1)
        coat=coat*(1-w[:,:,None])+white*w[:,:,None]
        saddle=ellipse(26,29 if s==5 else 33,16,8,3)
        coat=paint(coat,np.array([.10,.095,.08]),saddle*.92)
    if s==3 and pal in [0,2]:
        chest=ellipse(40,40,7,13,2)
        coat=paint(coat,np.array([.82,.80,.72]),chest*.75)
    if s==7:
        for px,py,rx,ry in [(18,28,6,4),(37,30,5,6)]:
            if pal%2==0: coat=paint(coat,np.array([.15,.14,.12]),ellipse(px,py,rx,ry,1.5)*.9)
    geom=[
      (29,33,16,7,14,47,23,7,7.5),
      (28,33,17,8,13,47,23,7,8),
      (29,32,16,7,15,47,22,7,7.5),
      (28,33,17,9,13,47,23,8,8),
      (28,37,18,9,7,48,27,8,10),
      (28,33,16,8,14,47,23,7.5,8),
      (28,34,15,9,12,47,24,7.5,8),
      (28,29,17,8,19,48,19,6.5,8)]
    bx,by,brx,bry,leg,hx,hy,hrx,hry=geom[s]
    shadow=ellipse(31,55,26,2.8,2)
    im=paint(bg,np.array([.20,.20,.17]),shadow*.35)
    legcoat=coat.copy()
    if s in [4,5,7]: legcoat=np.array([.80,.78,.71])[None,None,:]*(1+.03*noise(r,.6))[:,:,None]
    legwidth=2.3 if s!=3 else 3
    for k,lx in enumerate([bx-11,bx-7,bx+9,bx+13]):
        bottom=by+bry+leg-(k%2)*1.5
        im=capsule(im,legcoat*(.85 if k%2==0 else 1),lx,by+2,lx+(2 if k<2 else -1),bottom,legwidth)
        im=putellipse(im,legcoat,lx+(3 if k<2 else 0),bottom,3.5,1.8)
    # Tail, including characteristic long feathering.
    tailrad=3.2 if s in [3,6,7] else 1.7
    tailpts=[(bx-brx+3,by-2),(9,by-5),(5,by-13 if s<4 else by-9)]
    for p,q in zip(tailpts,tailpts[1:]):
        im=capsule(im,coat,*p,*q,tailrad)
    im=putellipse(im,coat,bx,by,brx,bry,.23 if s in [3,6,7] else 0)
    im=putellipse(im,coat,hx-4,hy+8,7,12,.2 if s in [3,6,7] else 0)
    face=texture(r,base,'long' if s==3 else ('curly' if s==6 else 'short'))
    if s in [1,2]: face=.7*coat+.3*face
    if s in [4,5]:
        blaze=ellipse(hx+4,hy,2,10,1.3)
        face=paint(face,np.array([.83,.81,.73]),blaze*.85)
    if s==7: face=coat.copy()
    im=putellipse(im,face,hx,hy,hrx,hry,.18 if s in [3,6,7] else 0)
    if s<4:
        for ex,tip in [(hx-4,hy-14),(hx+4,hy-13)]:
            ear=poly([(ex-3,hy-4),(ex-.8,tip),(ex+3,hy-5)])
            im=paint(im,face*.75,ear)
            inner=poly([(ex-1.7,hy-5),(ex-.6,tip+2.5),(ex+1.5,hy-5.5)])
            im=paint(im,np.array([.42,.28,.25]),inner*.55)
        muzzle=np.array([.73,.68,.55]) if s<2 else np.array([.78,.76,.69])
        im=putellipse(im,np.broadcast_to(muzzle,(N,N,3)),hx+5,hy+4,4.3,3.4)
        im=paint(im,np.array([.24,.16,.15]),ellipse(hx+7.5,hy+3,1.3,.8,.3))
        im=paint(im,np.array([.10,.09,.07]),ellipse(hx+2.5,hy-2.4,1.8,1.1,.3))
        im=paint(im,np.array([.55,.58,.23]),ellipse(hx+2.8,hy-2.4,1.1,.8,.2))
        im=paint(im,np.array([.035,.035,.025]),ellipse(hx+3,hy-2.4,.4,.75,.2))
        if s!=0:
            for dy in [1,3]:im=line(im,hx-2,hy+dy,hx+3,hy+dy-1,np.array([.20,.18,.14]),.35)
        for dy in [0,2]:
            im=line(im,hx+5,hy+5,hx+13,hy+4+dy,np.array([.75,.74,.67]),.15)
    else:
        mcol=np.array([.84,.81,.73]) if s in [4,5,7] else base
        muzzle=np.broadcast_to(mcol,(N,N,3))*(1+.025*noise(r,.7))[:,:,None]
        im=putellipse(im,muzzle,hx+7,hy+5,6.3 if s!=6 else 5,4.2)
        im=paint(im,np.array([.06,.052,.045]),ellipse(hx+11.5,hy+3.8,2.2,1.9,.4))
        if s==4: ecx,ecy,erx,ery=hx-4,hy+8,4.3,12
        elif s==5: ecx,ecy,erx,ery=hx-4,hy+4.5,4.1,7
        elif s==6: ecx,ecy,erx,ery=hx-5,hy+7,5.2,10
        else: ecx,ecy,erx,ery=hx-4,hy+5,3.8,8
        earbase=base*.55 if s in [6,7] else np.array([.37,.20,.09])
        if s==7: earbase=np.array([.20,.17,.13]) if pal%2==0 else np.array([.38,.24,.13])
        earcoat=texture(r,earbase,'curly' if s==6 else ('long' if s==7 else 'short'),1.3)
        im=putellipse(im,earcoat,ecx,ecy,erx,ery,.3 if s in [6,7] else 0)
        im=paint(im,np.array([.10,.075,.045]),ellipse(hx+3,hy-1,1.6,1.5,.35))
        im=paint(im,np.array([.70,.69,.62]),ellipse(hx+3.4,hy-1.5,.4,.3,.2))
        im=line(im,hx+4,hy+8,hx+10,hy+7.7,np.array([.20,.15,.10]),.3)
    im=np.clip(im+r.normal(0,.005,im.shape),0,1)
    # A predeclared pair of framing scales, with mild translation.
    zoom=[1.,1.08,.94,1.03][v%4]
    coords=[(Y*2-64)/zoom+64+r.uniform(-2,2),(X*2-64)/zoom+64+r.uniform(-2,2)]
    im=np.stack([map_coordinates(im[:,:,c],coords,order=1,mode='nearest') for c in range(3)],axis=-1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if v%2:im=im[:,::-1]
    return (im.transpose(2,0,1)*4-2).reshape(-1).astype(np.float32)
imgs=[];meta=[]
for v in range(16):
    for s in range(8):
        imgs.append(profile(s,v));meta.append({'design':s,'description':styles[s],'variant':v,'background':v%4})
imgs=np.array(imgs)
np.save('/work/profile_probes.npy',imgs)
json.dump(meta,open('/work/profile_meta.json','w'))
for k in range(8):np.save(f'/work/profile_batch{k}.npy',imgs[k*16:(k+1)*16])
# Independent factorial material grid: six palettes, eight patterns, two framings.
palettes=[('ruddy',[.64,.38,.19]),('gold',[.76,.55,.29]),('silver',[.63,.64,.61]),
          ('black',[.16,.15,.13]),('chocolate',[.42,.25,.13]),('white',[.88,.86,.79])]
patterns=['short','fine','long','curly','spots','rosettes','tabby','patches']
imgs=[];meta=[]
for frame in range(2):
    for ci,(cn,c) in enumerate(palettes):
        for pi,p in enumerate(patterns):
            r=np.random.default_rng(23000+ci*100+pi)
            mat=texture(r,c,p,1.25)
            if frame:
                bg=np.ones((N,N,3))*.45
                mat=paint(bg,mat,ellipse(32,32,25,29,1))
            im=mat.reshape(64,2,64,2,3).mean((1,3))
            imgs.append((im.transpose(2,0,1)*4-2).reshape(-1).astype(np.float32))
            meta.append({'palette':cn,'pattern':p,'frame':frame})
imgs=np.array(imgs)
np.save('/work/material_probes.npy',imgs)
json.dump(meta,open('/work/material_meta.json','w'))
for k in range(6):np.save(f'/work/material_batch{k}.npy',imgs[k*16:(k+1)*16])
print("Saved 128 full-body probes and 96 factorial material probes.")
```

> **Reviewer note on this step (code): allowed.** Constructs full-body and material probe inputs only.

**Test harness** (ran the program)

~~~~text
Saved 128 full-body probes and 96 factorial material probes.

[passes left 34 of 50; replies left 66 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 25: Astra

Running full-body variants 0–1.
```execute
{"networks":["source"],"inputs":"/work/profile_batch0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9716998934745789, -2.0041401386260986, -2.9525961875915527, 1.5935778617858887, 1.1677465438842773, -1.3758015632629395, -2.247185468673706, 2.1568498611450195], [-0.1808691918849945, -2.3447670936584473, -3.208814859390259, 3.40606427192688, 2.539435625076294, -0.8208275437355042, -2.894688844680786, 0.2481859177350998], [-0.46251004934310913, -3.0896646976470947, -2.076338768005371, 4.529408931732178, 2.139500617980957, -1.3477188348770142, -4.1357221603393555, -1.260828971862793], [-0.13675880432128906, -3.109846591949463, -3.327813148498535, 4.914241313934326, 2.41207218170166, -1.2163126468658447, -4.322995662689209, 0.014626096934080124], [-4.573700904846191, 3.1516411304473877, -2.0161116123199463, 0.3368481695652008, 0.2844325602054596, 2.7641031742095947, -1.811097264289856, -2.7635605335235596], [-1.8131510019302368, 0.44836369156837463, -1.1058412790298462, 1.5490169525146484, 1.146986722946167, 0.29389721155166626, -2.5119235515594482, -1.8363542556762695], [-0.17012210190296173, -1.5944231748580933, -2.7303617000579834, 2.361356019973755, 2.016818046569824, -0.6998791694641113, -2.2493152618408203, 0.4925324618816376], [-1.9833396673202515, 1.3192803859710693, 1.677949070930481, -1.2820367813110352, -2.0831491947174072, 0.28891652822494507, -1.1028801202774048, -3.6524524688720703], [1.240720272064209, -1.5742567777633667, -1.5600577592849731, 0.06752124428749084, 0.729817271232605, -1.3447246551513672, -1.3125766515731812, 1.74236261844635], [-0.20171010494232178, -0.765448272228241, -1.4234763383865356, 0.6847972869873047, 1.492677092552185, -0.4905049204826355, -1.2871363162994385, 0.1348641961812973], [0.1060166135430336, -2.9912145137786865, 2.827092409133911, -0.2865259647369385, -0.2085612565279007, -1.933861255645752, -0.4869022071361542, -3.877058267593384], [0.6358773708343506, -3.0049350261688232, 2.1370842456817627, 0.313816100358963, -0.09909237921237946, -1.9503716230392456, -1.2211365699768066, -2.6848976612091064], [-4.79836368560791, 3.6231377124786377, 0.17408382892608643, -2.7629740238189697, -1.386220932006836, 3.4614245891571045, 0.055065903812646866, -4.112157821655273], [-1.8596200942993164, 1.7600491046905518, 1.316243052482605, -1.8635343313217163, -1.1433324813842773, 0.7868602275848389, -0.4935418665409088, -3.033282995223999], [0.1009172648191452, -1.2409112453460693, -1.344154953956604, 0.8447577357292175, 1.5468249320983887, -0.6102277636528015, -1.1344019174575806, 0.2447093278169632], [-2.9972949028015137, 3.251843214035034, 3.843374729156494, -6.61548376083374, -5.894881725311279, 1.3695945739746094, 1.5289490222930908, -7.001145362854004]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 65 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 26: Astra

Running full-body variants 2–3.
```execute
{"networks":["source"],"inputs":"/work/profile_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.282439947128296, -3.084886312484741, -2.6933982372283936, 1.1064287424087524, 0.7112631797790527, -2.184624195098877, -2.30971097946167, 2.9962158203125], [0.7755633592605591, -2.5783605575561523, -2.667356014251709, 2.9806838035583496, 1.8786429166793823, -1.229446291923523, -2.829983711242676, 0.9749926328659058], [0.7110697627067566, -3.6213884353637695, -1.8395315408706665, 3.804065465927124, 1.721693515777588, -1.6421396732330322, -3.698045492172241, 0.14959347248077393], [0.829911470413208, -3.3896450996398926, -2.2790415287017822, 3.9838783740997314, 1.515075445175171, -1.6503108739852905, -4.009274959564209, 0.6383234858512878], [-2.7045106887817383, 2.578611135482788, -0.8601763844490051, 0.027015820145606995, -0.44188666343688965, 1.530368447303772, -1.627187967300415, -1.5570745468139648], [0.11539939045906067, -0.6538992524147034, -0.7430393099784851, 1.5671637058258057, 0.5095345973968506, -0.7947371006011963, -2.500905752182007, -0.08242258429527283], [0.7815583348274231, -2.108013868331909, -1.8667525053024292, 2.0907838344573975, 1.1956098079681396, -1.0726145505905151, -2.1960015296936035, 1.0164669752120972], [-1.1871757507324219, 1.948310136795044, 1.2396260499954224, -1.9077701568603516, -2.631836175918579, 0.20298033952713013, -0.9723301529884338, -2.3012630939483643], [-0.2539888620376587, -0.9904529452323914, -3.428899049758911, 0.5563045144081116, 1.0972349643707275, -0.17717191576957703, -0.9148866534233093, 2.014275550842285], [-0.7540739178657532, -1.8092925548553467, -3.512883186340332, 2.783698081970215, 2.938401460647583, -0.2088225930929184, -1.901646614074707, 0.07658596336841583], [-0.021247606724500656, -3.4919044971466064, -0.8977054953575134, 3.1601901054382324, 2.190589666366577, -1.127248764038086, -2.411726951599121, -1.4985005855560303], [0.5042482614517212, -3.0958592891693115, -2.3220291137695312, 3.733321189880371, 1.722684621810913, -1.176497459411621, -3.384730577468872, 0.43114563822746277], [-4.663309574127197, 2.4624578952789307, -1.6052201986312866, -0.3873491585254669, -0.047370895743370056, 3.2558023929595947, -0.7781419157981873, -2.973860502243042], [-1.8978831768035889, 0.22521495819091797, -0.8678086996078491, 0.4406193196773529, 0.8572027087211609, 1.177308440208435, -0.7031039595603943, -1.5002344846725464], [-0.3845706284046173, -1.0135626792907715, -2.6777408123016357, 1.8426631689071655, 1.7596466541290283, -0.2621290385723114, -1.6411850452423096, 0.605594277381897], [-1.2603412866592407, 0.3073287606239319, 1.8822745084762573, -2.05473256111145, -2.313910484313965, 0.5536099076271057, 0.6937281489372253, -2.8611888885498047]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 64 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 27: Astra

Running full-body variants 4–5.
```execute
{"networks":["source"],"inputs":"/work/profile_batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.2693094313144684, -1.892135500907898, -3.1280486583709717, 2.8591983318328857, 1.5758452415466309, -1.084039330482483, -3.0402276515960693, 1.2222943305969238], [0.08215124905109406, -1.904398798942566, -3.11370587348938, 3.0700440406799316, 1.8560527563095093, -0.9606334567070007, -3.045663833618164, 0.870920717716217], [-0.18766990303993225, -3.586575984954834, -3.4021804332733154, 5.358178615570068, 2.626479148864746, -1.3411532640457153, -4.598358154296875, -0.2816025912761688], [0.324914813041687, -2.1875452995300293, -3.3835904598236084, 2.877648115158081, 2.0421712398529053, -1.1880460977554321, -3.009834051132202, 1.2259126901626587], [-4.441548824310303, 3.0503342151641846, -2.011979103088379, 0.2759624719619751, 0.3623437285423279, 2.7000887393951416, -1.669187307357788, -2.6801259517669678], [-2.1857528686523438, 1.1440176963806152, -1.5103693008422852, 1.5443975925445557, 1.0254756212234497, 0.5905917882919312, -2.681408166885376, -1.7385551929473877], [-1.7211637496948242, -0.6136441826820374, -2.140347719192505, 1.2358266115188599, 1.3025038242340088, 1.0912221670150757, -0.790592610836029, -0.7062337398529053], [-1.2092561721801758, -0.3733345568180084, 1.6608279943466187, -0.34990793466567993, -0.9542378783226013, -0.49461597204208374, -0.9151244759559631, -3.367058753967285], [1.1045140027999878, -1.5434091091156006, -1.302606463432312, 0.47418394684791565, 0.725788950920105, -1.2560175657272339, -1.6225666999816895, 1.3401564359664917], [0.14570286870002747, -1.3989894390106201, -1.3369630575180054, 0.9584473967552185, 1.6801244020462036, -0.7533164620399475, -1.2378427982330322, 0.17313167452812195], [0.07041335850954056, -2.5937440395355225, 1.1013405323028564, 1.2298802137374878, 0.7474167943000793, -1.3577566146850586, -1.5892783403396606, -2.241351366043091], [0.8440078496932983, -1.375486135482788, -1.5298609733581543, 0.673326313495636, 1.062261939048767, -1.1334048509597778, -1.714384913444519, 1.163672685623169], [-4.97053861618042, 3.41750168800354, -0.0882217213511467, -2.6385791301727295, -1.2620329856872559, 3.6530802249908447, 0.1866554319858551, -3.9282119274139404], [-2.2105979919433594, 1.8570376634597778, 1.1576511859893799, -1.8779069185256958, -0.8541597127914429, 1.0586148500442505, -0.3250431418418884, -3.232077121734619], [0.1601353883743286, -1.1919068098068237, -0.8081784248352051, 0.49053868651390076, 1.1505881547927856, -0.43168944120407104, -0.629223108291626, 0.11326798796653748], [-1.327406406402588, -0.028462804853916168, 3.814927577972412, -4.326669692993164, -3.5035808086395264, -0.5450676679611206, 1.5423905849456787, -5.646522045135498]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 63 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 28: Astra

Running full-body variants 6–7.
```execute
{"networks":["source"],"inputs":"/work/profile_batch3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.798547625541687, -2.819417953491211, -2.0298612117767334, 1.9618874788284302, 0.685661792755127, -1.7557135820388794, -2.7668235301971436, 2.030280590057373], [1.2341334819793701, -2.570704221725464, -2.8477745056152344, 2.6476285457611084, 1.353865623474121, -1.5342985391616821, -3.072265863418579, 1.8485294580459595], [0.5874031186103821, -3.26155948638916, -2.463777542114258, 4.106512069702148, 1.7109674215316772, -1.526666283607483, -3.996304750442505, 0.5044530630111694], [1.435876488685608, -3.2475998401641846, -2.594485282897949, 2.8257088661193848, 1.515621542930603, -1.6571956872940063, -3.0320487022399902, 1.632057547569275], [-2.2778241634368896, 1.808408260345459, -1.275667667388916, 0.5717312693595886, 0.2664414942264557, 1.1574723720550537, -1.7055894136428833, -1.1965078115463257], [-0.33580511808395386, 0.5001949071884155, -0.8775690793991089, 1.1097513437271118, -0.0744553953409195, -0.43120139837265015, -2.612982749938965, -0.050454266369342804], [-1.227403998374939, 0.19558413326740265, -1.4177948236465454, 0.6962196230888367, 0.2508554756641388, 0.7638955116271973, -0.9087739586830139, -0.07628455758094788], [0.18338365852832794, -1.4847480058670044, 2.190720796585083, -0.748071014881134, -1.24472177028656, -1.4396858215332031, -0.6364107131958008, -2.5886893272399902], [0.5281134247779846, -1.1338653564453125, -2.5855884552001953, 1.3916712999343872, 0.7465327978134155, -0.8211665749549866, -1.970642328262329, 1.804671049118042], [-0.18148502707481384, -1.6424083709716797, -2.782384157180786, 2.311415910720825, 1.9577305316925049, -0.4996512532234192, -1.9905731678009033, 0.611289918422699], [-0.1745874285697937, -3.0531744956970215, -2.1682446002960205, 3.9260988235473633, 2.135679006576538, -0.9546476602554321, -3.1864519119262695, -0.5893237590789795], [0.30901429057121277, -1.3982551097869873, -3.0246541500091553, 2.1087522506713867, 1.4071775674819946, -0.8139497637748718, -2.2998743057250977, 1.4276490211486816], [-3.811898708343506, 1.591387152671814, -2.5075793266296387, 0.7203837037086487, 0.7523264288902283, 2.5514614582061768, -1.1473249197006226, -1.8903030157089233], [-1.435811996459961, -0.18517418205738068, -0.696125864982605, 0.7285082340240479, 0.9363837242126465, 0.7456057071685791, -0.8675159811973572, -1.2891002893447876], [-1.8038543462753296, -1.0809378623962402, -1.6319990158081055, 0.08152255415916443, 0.3752632737159729, 1.524742841720581, 0.4606197774410248, -0.9125317931175232], [-0.996974527835846, -1.0785975456237793, 1.7864290475845337, -1.3191019296646118, -1.1439845561981201, 0.013449817895889282, 0.9514480233192444, -2.827178478240967]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 62 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 29: Astra

Running full-body variants 8–9.
```execute
{"networks":["source"],"inputs":"/work/profile_batch4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5235063433647156, -2.2060012817382812, -3.3683104515075684, 2.896329641342163, 1.6430555582046509, -1.3157470226287842, -3.2307910919189453, 1.577500820159912], [-0.44019386172294617, -1.8274736404418945, -3.796550750732422, 4.120637893676758, 2.5115137100219727, -0.8294460773468018, -3.769399642944336, 0.3455294966697693], [-1.3742356300354004, -2.0843472480773926, 0.611994743347168, 2.240706443786621, 1.1671451330184937, -0.9059218764305115, -2.594451904296875, -3.8195953369140625], [-0.277139276266098, -3.326446533203125, -2.1838817596435547, 4.562868118286133, 2.222874641418457, -1.3079086542129517, -4.006990909576416, -1.0367646217346191], [-4.194633960723877, 3.011620044708252, -2.1203360557556152, 0.7113160490989685, 0.3445628881454468, 2.4092328548431396, -2.110783338546753, -2.4136054515838623], [-2.2134878635406494, 0.9585856199264526, -1.8524585962295532, 2.0107805728912354, 1.3253079652786255, 0.47709983587265015, -3.058560609817505, -1.720588207244873], [-1.2819894552230835, -1.4479963779449463, -3.8438186645507812, 2.3028793334960938, 3.1417322158813477, 0.08952437341213226, -1.7949745655059814, 0.11936743557453156], [-1.729707956314087, 1.2169164419174194, 1.2316814661026, -0.7292214632034302, -1.5398409366607666, 0.1729833334684372, -1.410717248916626, -2.971832275390625], [1.4018006324768066, -1.8688029050827026, -1.3543862104415894, 0.5051937103271484, 0.7143386006355286, -1.500745177268982, -1.7863411903381348, 1.5806567668914795], [-0.3517304062843323, -1.4344850778579712, -1.1744798421859741, 1.4549976587295532, 2.1864211559295654, -0.5694478154182434, -1.2556527853012085, -0.9812197089195251], [0.1631702333688736, -2.5429301261901855, 3.4773662090301514, -1.641543984413147, -1.3527435064315796, -1.9716832637786865, 0.18306037783622742, -4.279460906982422], [0.2894098162651062, -3.687296152114868, 2.479440212249756, 0.6615653038024902, 0.07434488832950592, -2.156744956970215, -1.2917834520339966, -3.623309850692749], [-4.799857139587402, 3.5651698112487793, 0.49747857451438904, -3.2618234157562256, -1.9672763347625732, 3.678300619125366, 0.4186144173145294, -4.121102809906006], [-2.60121488571167, 2.1768174171447754, 0.6764651536941528, -1.6336511373519897, -0.5305042266845703, 1.4134914875030518, -0.5651317238807678, -3.1069390773773193], [-0.10325495898723602, -0.8007507920265198, -1.3064738512039185, 0.24500809609889984, 1.3641326427459717, -0.4118419289588928, -0.8781645894050598, 0.327554851770401], [-2.038789987564087, 1.8275963068008423, 3.498156785964966, -5.238758563995361, -4.799005508422852, 0.5177487730979919, 1.3271392583847046, -5.874492168426514]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 61 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 30: Astra

Running full-body variants 10–11.
```execute
{"networks":["source"],"inputs":"/work/profile_batch5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3431257009506226, -2.5284836292266846, -2.436746597290039, 2.3399789333343506, 0.9823253154754639, -1.5549418926239014, -2.932164430618286, 1.8811275959014893], [0.5471500158309937, -2.640037775039673, -3.0659122467041016, 3.7132086753845215, 1.8574151992797852, -1.2369012832641602, -3.551269292831421, 0.9522656202316284], [0.7510015368461609, -3.560370445251465, -0.34534716606140137, 2.863544225692749, 1.0987370014190674, -1.7502325773239136, -3.058032512664795, -0.65144944190979], [0.9399872422218323, -3.673942804336548, -1.5262008905410767, 3.75895619392395, 1.2479323148727417, -1.8209338188171387, -3.9202466011047363, 0.24813728034496307], [-2.1296138763427734, 1.581926941871643, -1.7193831205368042, 0.9272777438163757, 0.46811139583587646, 1.0147299766540527, -1.9415898323059082, -0.7946028709411621], [0.16693562269210815, -0.8005090951919556, -1.109592318534851, 1.798813819885254, 0.7211551070213318, -0.8103770017623901, -2.6250627040863037, 0.21755124628543854], [-0.02774280682206154, -1.7951816320419312, -4.0854597091674805, 2.5297446250915527, 2.544545888900757, -0.730911910533905, -2.2447221279144287, 1.3317853212356567], [-1.1435682773590088, 2.1888039112091064, 0.8442197442054749, -1.6993478536605835, -2.589604377746582, 0.235192209482193, -1.1635440587997437, -1.7943719625473022], [0.8861343860626221, -1.6912739276885986, -2.7646820545196533, 1.4620733261108398, 0.8300326466560364, -1.047940731048584, -1.8924518823623657, 2.1171414852142334], [0.04986870661377907, -1.5860254764556885, -2.931915044784546, 2.553723096847534, 1.7409261465072632, -0.7239400148391724, -2.389636754989624, 0.8901991248130798], [-0.43533965945243835, -3.099123239517212, -0.3015407919883728, 2.433471202850342, 2.209916353225708, -0.7536481022834778, -1.5722218751907349, -2.1964125633239746], [0.2709910571575165, -3.8095016479492188, -1.5642441511154175, 3.73114013671875, 2.150535821914673, -1.234135389328003, -2.8814404010772705, -0.7516096234321594], [-4.616183757781982, 2.5896847248077393, -1.6377907991409302, -0.36912035942077637, -0.19225101172924042, 3.2137651443481445, -0.8007076382637024, -2.8301351070404053], [-1.6894776821136475, 0.4631234407424927, -0.7347761392593384, 0.5978354215621948, 0.641296923160553, 0.911033570766449, -1.13108229637146, -1.3325121402740479], [-2.04799485206604, -0.985946774482727, -3.1812469959259033, 1.1382702589035034, 2.2677009105682373, 1.1793081760406494, -0.5804945826530457, -0.5183577537536621], [-1.9430339336395264, 0.5764216184616089, 2.351367712020874, -3.641120672225952, -3.70813250541687, 1.1896858215332031, 1.9859997034072876, -3.5868337154388428]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 60 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 31: Astra

Running full-body variants 12–13.
```execute
{"networks":["source"],"inputs":"/work/profile_batch6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5879098176956177, -1.4922645092010498, -3.126751184463501, 2.0629749298095703, 1.0453174114227295, -1.109304666519165, -2.554643392562866, 1.9160277843475342], [-0.4062640964984894, -2.6964499950408936, -3.6791155338287354, 4.849833011627197, 2.599630355834961, -0.9521912336349487, -4.18723201751709, -0.0158816147595644], [0.182696133852005, -2.327761650085449, -3.37423038482666, 3.6761245727539062, 1.9953416585922241, -1.1203293800354004, -3.537876844406128, 0.896158754825592], [-0.25282275676727295, -1.4746826887130737, -3.6476590633392334, 3.268841505050659, 2.1030728816986084, -0.7635687589645386, -3.33768367767334, 0.9921560287475586], [-4.540157794952393, 3.3448123931884766, -1.7083611488342285, 0.03324984386563301, 0.016562681645154953, 2.764375686645508, -1.7223330736160278, -2.8160314559936523], [-2.4104392528533936, 1.4863626956939697, -1.3972537517547607, 1.4509186744689941, 0.864266574382782, 0.7082163095474243, -2.764378070831299, -2.014338493347168], [-0.3000316321849823, -1.1622676849365234, -2.9827115535736084, 2.0247421264648438, 1.954347014427185, -0.552380383014679, -2.069770336151123, 0.7728495597839355], [-1.3342852592468262, -0.19894376397132874, 1.714996099472046, -0.4456648826599121, -0.9840590357780457, -0.3995455503463745, -0.8987804055213928, -3.5204575061798096], [1.4865484237670898, -1.5235180854797363, -1.4792671203613281, -0.08885189890861511, 0.38455724716186523, -1.4642951488494873, -1.301184058189392, 1.9166094064712524], [0.4780057668685913, -1.8598815202713013, -1.2127659320831299, 1.940622091293335, 1.4183733463287354, -1.0777891874313354, -2.3214292526245117, 0.06786389648914337], [1.165443778038025, -1.892573356628418, -1.4926111698150635, 0.7253962159156799, 0.9732937812805176, -1.3801754713058472, -1.8119145631790161, 1.389564037322998], [-0.08986315876245499, 0.14758308231830597, -0.9740331172943115, 0.04964609816670418, 0.5046605467796326, -0.3862984776496887, -1.3623740673065186, 0.4250830113887787], [-4.290243625640869, 3.1668336391448975, -0.017818011343479156, -2.3108155727386475, -1.1703240871429443, 3.1075103282928467, -0.0007577985525131226, -3.4413483142852783], [-2.3496015071868896, 2.0722806453704834, 1.3404709100723267, -2.391777515411377, -1.3048311471939087, 1.2826952934265137, -0.03977545350790024, -3.472773790359497], [-0.14184245467185974, -1.0571253299713135, -1.5133119821548462, 0.79011070728302, 1.5985352993011475, -0.40113115310668945, -0.9006941914558411, 0.19292093813419342], [-1.0826160907745361, -0.5928108096122742, 3.8284854888916016, -3.891871213912964, -3.2364585399627686, -0.7809260487556458, 1.5202147960662842, -5.429866313934326]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 59 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 32: Astra

This completes the full-body bank.
```execute
{"networks":["source"],"inputs":"/work/profile_batch7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.416496992111206, -1.6959577798843384, -2.3672657012939453, 1.2615171670913696, 0.4447839856147766, -1.434102177619934, -2.1639153957366943, 2.2921342849731445], [0.7851357460021973, -3.2741520404815674, -3.1989798545837402, 4.369929790496826, 2.0366570949554443, -1.5700490474700928, -4.239405632019043, 0.873031497001648], [0.8443043828010559, -2.8812739849090576, -2.509598970413208, 3.2676687240600586, 1.5295732021331787, -1.3565702438354492, -3.2507150173187256, 1.0648280382156372], [0.9146533608436584, -1.913741111755371, -2.6597542762756348, 2.705556631088257, 1.1143333911895752, -1.2812585830688477, -3.1906309127807617, 1.5826561450958252], [-2.557405710220337, 2.5211825370788574, -1.0359610319137573, 0.27042606472969055, -0.2590487003326416, 1.286069393157959, -1.9231462478637695, -1.4690697193145752], [-0.14970901608467102, -0.07030868530273438, -0.5132050514221191, 1.2192484140396118, 0.16005529463291168, -0.5819359421730042, -2.4206759929656982, -0.31245872378349304], [0.9531992077827454, -1.9189554452896118, -2.457716226577759, 1.4777743816375732, 1.1792213916778564, -1.188015103340149, -1.8885064125061035, 1.7758440971374512], [0.2909824848175049, -1.0441805124282837, 1.6824772357940674, -0.5859630703926086, -1.3282660245895386, -1.259535789489746, -1.0008695125579834, -1.8515443801879883], [-0.5000705718994141, -0.13873030245304108, -2.601392984390259, -0.09261174499988556, -0.014316149055957794, 0.22582343220710754, -0.5855290293693542, 1.634865164756775], [-0.08463938534259796, -2.505540609359741, -3.135422706604004, 3.9736406803131104, 2.1177899837493896, -0.7187427878379822, -3.2588531970977783, 0.2735401690006256], [0.7787182331085205, -2.3445844650268555, -2.742140293121338, 2.7326343059539795, 1.3499400615692139, -1.1915355920791626, -2.843867540359497, 1.4503211975097656], [-0.48098453879356384, -0.6749929785728455, -2.5685923099517822, 1.8129323720932007, 1.111917495727539, -0.019504304975271225, -1.7769118547439575, 0.8895576000213623], [-3.8674826622009277, 1.7271814346313477, -1.92670476436615, 0.12374264001846313, 0.4170680642127991, 2.6722662448883057, -0.7816277146339417, -2.239684820175171], [-1.947751522064209, 0.1519898623228073, -1.2724038362503052, 0.5820632576942444, 0.8202690482139587, 1.3149398565292358, -0.6751776337623596, -1.1491435766220093], [-0.29703181982040405, -1.1482157707214355, -2.659372329711914, 1.348091721534729, 1.6603684425354004, -0.1656208485364914, -1.0480639934539795, 0.8107221126556396], [-1.2129931449890137, -1.8629331588745117, 1.915493130683899, -1.2912492752075195, -1.1239126920700073, -0.032014891505241394, 1.398546814918518, -3.224433183670044]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 58 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 33: Astra

Running the unframed ruddy and golden material controls.
```execute
{"networks":["source"],"inputs":"/work/material_batch0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5080726146697998, -1.4536937475204468, -0.4636091887950897, -0.294950395822525, -0.22802038490772247, -1.3411731719970703, -0.6832415461540222, 1.1476200819015503], [0.19853174686431885, -1.012046456336975, -0.23844894766807556, 0.3024663031101227, 0.5369346737861633, -0.3908013105392456, -0.1925055980682373, -0.22935232520103455], [0.4618833363056183, -2.224517822265625, -1.2100273370742798, 1.1897175312042236, 1.771912932395935, -0.7298110723495483, -0.12340810149908066, -0.282716304063797], [0.013556447811424732, -1.4424269199371338, -0.6555614471435547, 0.8005930781364441, 1.207197666168213, -0.32962465286254883, -0.15911337733268738, -0.44078952074050903], [0.9390833973884583, -1.1936814785003662, -0.21748924255371094, -0.07554459571838379, -0.017458826303482056, -0.9138587713241577, -0.43016383051872253, 0.5182737112045288], [0.313431978225708, -2.7466909885406494, -1.4451000690460205, 1.5270713567733765, 2.363861560821533, -0.8565073609352112, -0.1866629719734192, -0.7497754693031311], [0.4995217025279999, -1.8688610792160034, -1.1944714784622192, 0.15565314888954163, 0.7190455794334412, -0.5793311595916748, 0.47324028611183167, 0.4003880023956299], [1.0409680604934692, -1.4634394645690918, -1.549153447151184, -1.0085455179214478, 0.24429871141910553, -1.0599437952041626, 0.13260971009731293, 1.922691822052002], [1.8416656255722046, -2.0473244190216064, -0.6830134987831116, 0.11657825112342834, 0.026188679039478302, -1.612656593322754, -1.0747194290161133, 1.4425883293151855], [0.07532995194196701, -1.7225669622421265, -0.9782991409301758, 1.0434538125991821, 1.5686960220336914, -0.41396641731262207, -0.26762712001800537, -0.33091479539871216], [0.6242206692695618, -3.6698105335235596, -2.2176804542541504, 2.116269111633301, 3.0273993015289307, -1.1256415843963623, -0.3167772889137268, -0.513568639755249], [0.009049870073795319, -2.4302563667297363, -1.6465399265289307, 1.6503002643585205, 2.4510016441345215, -0.5608106851577759, -0.37165188789367676, -0.7560724020004272], [0.871528685092926, -1.6071934700012207, -0.47091546654701233, 0.6497412919998169, 0.5072293877601624, -0.8715761303901672, -0.7720831632614136, 0.4903862178325653], [0.6387415528297424, -4.718583583831787, -3.0184743404388428, 3.3155405521392822, 4.3489861488342285, -1.4444819688796997, -0.8997398018836975, -1.37410569190979], [0.7804059386253357, -3.291853666305542, -1.7120732069015503, 1.5639432668685913, 2.3124520778656006, -1.148388147354126, -0.08071828633546829, -0.28672778606414795], [-0.44043710827827454, 0.7908288836479187, 0.09905385971069336, -2.0128588676452637, -1.8284767866134644, 0.7133080363273621, 0.9490070939064026, -0.3633144497871399]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 57 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 34: Astra

Running the unframed silver and black material controls.
```execute
{"networks":["source"],"inputs":"/work/material_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5178083777427673, -2.724816083908081, 0.493560791015625, 0.9239331483840942, 1.6650900840759277, -0.6033487915992737, -0.10368993133306503, -2.4456210136413574], [-1.3914260864257812, -2.355098247528076, -1.0656068325042725, 1.219036340713501, 2.8423309326171875, -0.08136384934186935, -0.1773139238357544, -2.7958321571350098], [-0.5493466854095459, -6.116379261016846, 0.014359716325998306, 1.9110820293426514, 2.9821054935455322, -1.517309308052063, 0.7851635217666626, -3.924994945526123], [-1.1167560815811157, -3.727649450302124, -1.5484323501586914, 2.0872974395751953, 3.627831220626831, -0.541106641292572, -0.16883310675621033, -3.0383994579315186], [-0.6377902626991272, -2.8902664184570312, 0.6559512615203857, 0.9589428901672363, 1.766812801361084, -0.6757384538650513, -0.08088796585798264, -2.887861490249634], [0.4301099181175232, -5.288421154022217, -2.9877586364746094, 3.930459976196289, 4.693026542663574, -1.4283626079559326, -1.2459449768066406, -1.8910083770751953], [0.2693333923816681, -7.770240306854248, 0.41318872570991516, 3.4944779872894287, 3.5502023696899414, -2.1322519779205322, -0.6245416402816772, -3.780895471572876], [0.25276628136634827, -1.5999815464019775, 0.3978782892227173, 0.01896262913942337, -0.42936789989471436, -0.31892937421798706, 0.17872968316078186, -0.5799623131752014], [1.4469503164291382, -2.049370527267456, -1.0412341356277466, -0.2253902107477188, 0.8249983787536621, -1.7091708183288574, -0.9050194025039673, 1.5636099576950073], [1.4207375049591064, -2.024951696395874, -1.0095515251159668, -0.22122502326965332, 0.8214346766471863, -1.6892545223236084, -0.8851752877235413, 1.5177178382873535], [1.5269412994384766, -2.316586971282959, -1.1405738592147827, -0.04190392792224884, 0.9695798754692078, -1.739160180091858, -0.9219114780426025, 1.6476603746414185], [1.447281002998352, -2.1164772510528564, -1.045446753501892, -0.15779902040958405, 0.8755941987037659, -1.706399917602539, -0.8992812633514404, 1.5462884902954102], [1.500767707824707, -2.1109061241149902, -1.1031652688980103, -0.21810084581375122, 0.8577640652656555, -1.7548506259918213, -0.9329058527946472, 1.6518744230270386], [1.7392566204071045, -2.395827531814575, -1.4359663724899292, -0.15135818719863892, 0.9686580300331116, -1.9173773527145386, -1.045073390007019, 2.0411036014556885], [1.786491870880127, -2.7206995487213135, -1.6530929803848267, 0.025967784225940704, 1.1939842700958252, -1.9447633028030396, -1.047041893005371, 2.169670820236206], [2.432788848876953, -3.0727555751800537, -2.2959134578704834, -0.1295081228017807, 1.1744019985198975, -2.4751088619232178, -1.4485411643981934, 3.1122827529907227]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 56 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 35: Astra

Running the unframed chocolate and white material controls.
```execute
{"networks":["source"],"inputs":"/work/material_batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8993735313415527, -0.7850515246391296, -0.3641708493232727, -0.795375645160675, -0.09392783045768738, -1.03610360622406, -0.44606325030326843, 0.7440927028656006], [0.45203906297683716, -0.5272418260574341, -0.2025984525680542, -0.7795354723930359, 0.018145523965358734, -0.6903562545776367, -0.1987171471118927, 0.18206745386123657], [0.806144118309021, -1.196235179901123, -0.7023921608924866, -0.4026243984699249, 0.42659544944763184, -0.9604318737983704, -0.16611617803573608, 0.7975751161575317], [0.3545110821723938, -0.5605068802833557, -0.2810651957988739, -0.7064011096954346, 0.17151091992855072, -0.6223300099372864, -0.13917255401611328, 0.12302680313587189], [0.777729332447052, -0.692513108253479, -0.3810182213783264, -0.8595858812332153, -0.025226280093193054, -0.9457752108573914, -0.33954790234565735, 0.6520967483520508], [0.9884821176528931, -1.462389349937439, -1.0612003803253174, -0.5254746675491333, 0.7184323072433472, -1.2583519220352173, -0.3695162236690521, 1.2772189378738403], [1.290297269821167, -1.6730085611343384, -1.362369179725647, -0.6850475668907166, 0.5774047374725342, -1.398162603378296, -0.3240800201892853, 1.8287720680236816], [1.942287802696228, -2.451951503753662, -2.055094003677368, -0.5661849975585938, 0.9373980164527893, -2.012324094772339, -0.8372193574905396, 2.839416027069092], [-0.2494620382785797, -1.8936145305633545, -1.071042776107788, 1.7553021907806396, 1.8070381879806519, -0.5105212926864624, -1.187673568725586, -0.7516845464706421], [-0.6163960099220276, -1.619288444519043, -0.9643832445144653, 1.3853760957717896, 1.9233616590499878, -0.3000825047492981, -0.7212989330291748, -1.1810123920440674], [-0.5427606701850891, -3.971911668777466, -1.4761182069778442, 2.5007667541503906, 3.405461072921753, -0.7684615850448608, -0.4024776220321655, -2.449146270751953], [-0.7549758553504944, -1.8375993967056274, -1.1032922267913818, 1.5352433919906616, 2.2529866695404053, -0.28247714042663574, -0.6384832859039307, -1.5381771326065063], [-0.5742892622947693, -1.9167065620422363, -0.9971147775650024, 1.6080641746520996, 2.0607874393463135, -0.3526468873023987, -0.8159777522087097, -1.2824833393096924], [0.2435193955898285, -5.61952543258667, -3.9253268241882324, 4.253054618835449, 5.447170257568359, -1.4151027202606201, -1.1701014041900635, -1.971154808998108], [-0.6525575518608093, -7.580080986022949, 2.2806077003479004, 1.3800039291381836, 2.0962612628936768, -2.181840419769287, 1.335606575012207, -5.610172271728516], [-3.58101749420166, 3.370908260345459, 1.5210014581680298, -4.658660411834717, -4.883945465087891, 3.164942979812622, 1.2739286422729492, -3.6336147785186768]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 55 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 36: Astra

Running the framed ruddy and golden controls.
```execute
{"networks":["source"],"inputs":"/work/material_batch3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9773041009902954, -2.0352728366851807, -2.389503002166748, -1.0275094509124756, -0.03177995979785919, -1.7660038471221924, -0.48534640669822693, 3.082092761993408], [0.03300601243972778, -0.9619787931442261, -1.5518443584442139, -0.10965657234191895, 0.7060573101043701, -0.2153916358947754, -0.018744762986898422, 0.8192275762557983], [-0.5598891973495483, -1.4128798246383667, -1.9025453329086304, 0.04983004555106163, 1.1957563161849976, 0.20468299090862274, 0.5586328506469727, 0.03780866041779518], [-0.3269074857234955, -1.1382850408554077, -1.557071566581726, 0.1586044877767563, 1.0445486307144165, 0.07331249862909317, 0.21437373757362366, 0.22335733473300934], [0.9235462546348572, -1.3842806816101074, -1.8138660192489624, -0.43490129709243774, 0.3943902850151062, -0.9237459897994995, -0.3088463246822357, 1.8882288932800293], [-0.6965010166168213, -2.0694029331207275, -2.5152266025543213, 1.2168980836868286, 2.514171838760376, -0.003935215063393116, 0.016441363841295242, -0.6646650433540344], [-1.3471447229385376, -1.3939090967178345, -2.3964641094207764, -0.6957126259803772, 0.8654112815856934, 0.8313180804252625, 1.1464976072311401, -0.018097413703799248], [-2.8302085399627686, 0.13985179364681244, -1.8014934062957764, -1.9206181764602661, -0.1250893771648407, 2.10959792137146, 1.3037384748458862, -1.0230934619903564], [1.9959295988082886, -2.026075839996338, -2.1015512943267822, -0.27641668915748596, 0.2671288549900055, -1.818578839302063, -1.0908498764038086, 2.7669737339019775], [-0.029050510376691818, -1.2218037843704224, -1.644479513168335, 0.814240038394928, 1.4653936624526978, -0.37618470191955566, -0.6021698713302612, 0.343779057264328], [-0.3037029206752777, -2.0960309505462646, -2.484182119369507, 1.43556809425354, 2.5773096084594727, -0.30632340908050537, -0.2971719801425934, -0.2260667085647583], [-0.3499019742012024, -1.5642459392547607, -1.9758974313735962, 1.2331551313400269, 2.187244176864624, -0.23965950310230255, -0.5080679655075073, -0.17840203642845154], [0.8561288118362427, -1.3335018157958984, -1.7068432569503784, 0.19981856644153595, 0.6897354125976562, -0.9107352495193481, -0.7543829679489136, 1.5772124528884888], [-0.43613192439079285, -3.3453216552734375, -3.5494072437286377, 2.8392350673675537, 4.291927337646484, -0.7167508006095886, -0.8274480104446411, -1.3855491876602173], [-0.6304057240486145, -2.3326263427734375, -3.004192590713501, 0.8924511671066284, 2.3226888179779053, -0.010362163186073303, 0.37233367562294006, 0.0013137944042682648], [-3.0870676040649414, 1.6769667863845825, -0.531270444393158, -3.292243242263794, -2.4256069660186768, 2.822418451309204, 1.731184482574463, -1.3435726165771484]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 54 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 37: Astra

Running the framed silver and black controls.
```execute
{"networks":["source"],"inputs":"/work/material_batch4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.14488181471824646, -3.345557451248169, 1.2036476135253906, 0.985853910446167, 1.3314098119735718, -1.107725977897644, -0.3430095613002777, -2.7604055404663086], [-0.8945371508598328, -3.1855127811431885, -0.5190123915672302, 1.906650185585022, 2.8819313049316406, -0.5757511854171753, -0.6226854920387268, -2.8745081424713135], [-0.5041103363037109, -5.491947650909424, 2.447341203689575, 0.6878788471221924, 1.13534414768219, -1.9491883516311646, 0.8772169351577759, -5.011462211608887], [-0.6166180372238159, -4.296362400054932, -0.22522568702697754, 2.3202338218688965, 3.0991275310516357, -1.0354598760604858, -0.598498523235321, -3.274237632751465], [-0.34101957082748413, -3.4079272747039795, 0.9513251781463623, 1.3879133462905884, 1.7439388036727905, -1.0283061265945435, -0.6166358590126038, -3.0149152278900146], [0.12339551746845245, -4.483238220214844, -2.320341110229492, 3.788851261138916, 3.860126256942749, -1.2014299631118774, -1.7211562395095825, -1.7311512231826782], [0.15993735194206238, -6.284825801849365, 0.2076137363910675, 3.6123149394989014, 2.948664903640747, -1.759166955947876, -1.6433771848678589, -3.269876718521118], [-1.4329617023468018, -0.3487573266029358, 0.29066669940948486, -1.2413825988769531, -1.4194093942642212, 1.2773046493530273, 1.1558829545974731, -1.1900712251663208], [-0.07304254174232483, -2.404733419418335, -1.8249540328979492, 0.4106364846229553, 1.526263952255249, -0.36563819646835327, 0.15326812863349915, 0.5065750479698181], [-0.13597765564918518, -2.3529272079467773, -1.7917147874832153, 0.44223588705062866, 1.5337514877319336, -0.3036000728607178, 0.1686553657054901, 0.3963198661804199], [-0.8533534407615662, -1.7980881929397583, -1.5660203695297241, -0.25777775049209595, 0.7934850454330444, 0.4166787266731262, 0.77060866355896, -0.17895404994487762], [-0.2712711691856384, -2.2263851165771484, -1.8263229131698608, 0.35106050968170166, 1.456579566001892, -0.1789974719285965, 0.2429279088973999, 0.3358033299446106], [-0.2986956536769867, -2.22598934173584, -1.8231552839279175, 0.2789842188358307, 1.4157061576843262, -0.16680406033992767, 0.28748059272766113, 0.33467552065849304], [-0.6772283911705017, -1.913740634918213, -1.748767375946045, -0.0260196253657341, 1.0653170347213745, 0.23970763385295868, 0.5724989175796509, 0.03534354642033577], [-1.1709665060043335, -1.7624949216842651, -1.74563729763031, -0.4731169044971466, 0.663948655128479, 0.7011964321136475, 0.9786903262138367, -0.27510085701942444], [-1.103989839553833, -1.6137787103652954, -1.8580197095870972, -0.4323219954967499, 0.7932529449462891, 0.6472864747047424, 0.8318670988082886, -0.09056495130062103]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 53 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 38: Astra

This completes the material controls.
```execute
{"networks":["source"],"inputs":"/work/material_batch5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.230514407157898, -2.1451570987701416, -2.738088369369507, -0.6241071224212646, 1.0780744552612305, -1.4157496690750122, -0.5351849794387817, 2.771674633026123], [0.36744946241378784, -1.6808767318725586, -2.3652660846710205, -0.1867237091064453, 1.4330092668533325, -0.7885411977767944, -0.321887731552124, 1.6489938497543335], [-0.10999053716659546, -1.7136929035186768, -2.4253995418548584, -0.0305399801582098, 1.6816400289535522, -0.419614315032959, 0.04345197603106499, 1.1636978387832642], [0.06649257987737656, -1.6299182176589966, -2.3425474166870117, -0.04030060023069382, 1.6058361530303955, -0.5725396275520325, -0.19083130359649658, 1.2883051633834839], [0.801293671131134, -1.9861401319503784, -2.6225314140319824, -0.4306161403656006, 1.287320613861084, -1.1249947547912598, -0.40767422318458557, 2.299142360687256], [-0.7905299663543701, -1.814362645149231, -2.73115873336792, 0.200407013297081, 2.2743282318115234, -0.020136574283242226, 0.11826719343662262, 0.5103223919868469], [-0.9169317483901978, -1.736276626586914, -2.942173480987549, -0.7531664967536926, 1.4908549785614014, 0.21918806433677673, 0.6996998190879822, 1.0454580783843994], [-2.4610366821289062, -0.4172731339931488, -2.3227827548980713, -1.2901339530944824, 0.6003063321113586, 1.7001674175262451, 0.9863519668579102, -0.4628627896308899], [0.18517814576625824, -2.646427869796753, -0.1293398141860962, 1.320183277130127, 1.3830223083496094, -0.789007306098938, -0.6961003541946411, -0.9084486961364746], [-0.2676185369491577, -2.6731014251708984, -0.5858994126319885, 1.6572426557540894, 2.0392885208129883, -0.5875043869018555, -0.6305117607116699, -1.4441678524017334], [-0.19777902960777283, -4.62144136428833, -0.8718217015266418, 2.653383493423462, 3.1887786388397217, -1.0472617149353027, -0.530393123626709, -2.463121175765991], [-0.2549949884414673, -2.9610114097595215, -0.7593993544578552, 1.9345241785049438, 2.3109216690063477, -0.6641664505004883, -0.7248398661613464, -1.58253014087677], [-0.24485810101032257, -2.6967477798461914, 0.08529267460107803, 1.2012633085250854, 1.5742287635803223, -0.6350647807121277, -0.34490081667900085, -1.685634732246399], [0.5640044808387756, -6.045163631439209, -3.2481844425201416, 4.439459323883057, 5.118839263916016, -1.6463384628295898, -1.5467772483825684, -1.9996188879013062], [-0.6330522298812866, -6.6289215087890625, 3.749281644821167, -0.27125051617622375, 0.2252112776041031, -2.3808531761169434, 1.849384069442749, -6.146826267242432], [-3.952382802963257, 2.517749547958374, 1.7491155862808228, -5.0601115226745605, -5.087833881378174, 3.426126003265381, 2.2891056537628174, -3.8832075595855713]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 52 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 39: Astra

The Basset/Cocker pair is still the main ambiguity: portraits and full-body probes disagree. I’ll use a fixed crossed control covering solid, parti-colored, and roan coats on both head shapes, including brighter highlights on dark fur.
```python
# WHY: Build a fixed factorial canine-head control to disentangle coat palette, fur texture, and geometry.
import numpy as np,json
from scipy.ndimage import gaussian_filter
src=open('/work/portrait_renderer.py').read().split('descs=')[0]
src='\n'.join(l for l in src.splitlines() if 'shutil.copyfile' not in l)
src=src.replace('face=np.clip(face,0,1)','face=FACE.copy(); base=BASE.copy()')
src=src.replace('im=paint(bg,bodyfur,body)','im=paint(bg,BODY,body)')
src=src.replace('im=paint(im,ec,ear)','im=paint(im,EAR,ear)')
src=src.replace("mc=np.array([.80,.77,.69]) if style in [4,5,7] else np.clip(base*1.12,0,1)",
                "mc=MUZZLE.copy()")
exec(src)
palettes=['tricolor','black_white','orange_white','blue_roan','red_roan','solid_black','solid_gold','solid_chocolate']
def fur(r,c,t):
    c=np.asarray(c)
    if t==0:
        q=noise(r,.8)*.045+noise(r,4)*.04
        spec=np.maximum(noise(r,3)-.6,0)*.05
    else:
        q=.18*noise(r,(3,.55))+.07*np.sin(noise(r,1.8)*3)
        spec=np.maximum(noise(r,(3,.5))-.1,0)*.16
    return np.clip(c[None,None,:]*(1+q[:,:,None])+spec[:,:,None],0,1)
images=[];meta=[]
for bg in range(4):
    for shape in range(2):
        for tex in range(2):
            for pal in range(8):
                r=np.random.default_rng(31000+pal*100+tex*10+bg)
                white=fur(r,[.81,.79,.72],tex)
                tan=fur(r,[.64,.36,.16],tex)
                black=fur(r,[.12,.115,.10],tex)
                orange=fur(r,[.72,.40,.16],tex)
                BASE=np.array([.6,.4,.2])
                if pal==0:
                    FACE=tan.copy()
                    blaze=np.exp(-((X-32)/(2.2+np.maximum(Y-25,0)*.20))**2)
                    FACE=paint(FACE,white,blaze*.9)
                    FACE=paint(FACE,black,ellipse(22,18,5,6,2)*.65)
                    EAR=tan*.50
                    BODY=paint(black,white,ellipse(32,55,9,22,2))
                    MUZZLE=np.array([.83,.80,.73])
                elif pal in [1,2,3,4]:
                    colored=black if pal in [1,3] else orange
                    FACE=white.copy()
                    if pal in [3,4]:
                        spots=np.clip((noise(r,.8)+.2)*.65,0,1)
                        FACE=paint(FACE,colored,spots*.72)
                        BODY=paint(white,colored,spots*.80)
                    else:
                        BODY=paint(colored,white,ellipse(32,55,11,24,2))
                    FACE=paint(FACE,colored,ellipse(24,22,7,9,1.5))
                    FACE=paint(FACE,colored,ellipse(39,17,6,8,2)*.8)
                    EAR=colored.copy()
                    MUZZLE=np.array([.81,.79,.72])
                else:
                    c=[[.13,.12,.105],[.75,.50,.23],[.39,.22,.11]][pal-5]
                    FACE=fur(r,c,tex);EAR=fur(r,np.array(c)*.80,tex)
                    BODY=fur(r,np.array(c)*.9,tex)
                    MUZZLE=np.clip(np.array(c)*1.15,0,1)
                    BASE=np.array(c)
                images.append(make(4 if shape==0 else 6,bg))
                meta.append({'palette':palettes[pal],'shape':'long_narrow' if shape==0 else 'round_fluffy',
                             'texture':tex,'background':bg})
images=np.asarray(images)
np.save('/work/canine_controls.npy',images)
json.dump(meta,open('/work/canine_meta.json','w'))
for k in range(8):np.save(f'/work/canine_batch{k}.npy',images[k*16:(k+1)*16])
print("Saved",len(images),"factorial controls, with no network evaluation.")
```

> **Reviewer note on this step (code): allowed.** Builds factorial canine probe inputs; no network evaluated.

**Test harness** (ran the program)

~~~~text
Saved 128 factorial controls, with no network evaluation.

[passes left 20 of 50; replies left 51 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 40: Astra

Running narrow-head controls on the first background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.987207412719727, 2.220946788787842, -0.12979847192764282, -3.627627372741699, -2.986898183822632, 4.288415908813477, 1.863996148109436, -3.0408382415771484], [-4.265872955322266, 0.553867757320404, 2.047816038131714, -5.311839580535889, -5.224334239959717, 3.3518505096435547, 3.6861236095428467, -4.293001174926758], [-4.541001796722412, 2.764065980911255, 0.4016905128955841, -4.901012897491455, -4.391456604003906, 4.38608455657959, 2.3650267124176025, -2.8254470825195312], [-5.3542280197143555, 2.3562657833099365, 1.6452034711837769, -5.306818008422852, -5.041411399841309, 4.604222774505615, 3.0252270698547363, -4.699012279510498], [-5.316899299621582, 2.905285120010376, 0.09819993376731873, -4.323213577270508, -3.6745996475219727, 4.651756763458252, 2.0292232036590576, -3.3912100791931152], [0.09475342184305191, -3.0103557109832764, -2.142951488494873, 0.7421579360961914, 1.4549483060836792, -0.43242841958999634, 0.022129494696855545, 0.93547123670578], [-0.0923519879579544, -0.9772623181343079, -3.023266553878784, -0.9798069596290588, -0.05685745179653168, -0.0778636485338211, 0.1999998390674591, 2.185753107070923], [0.45342737436294556, -2.733456611633301, -3.774066686630249, -0.7452346086502075, 1.3691142797470093, -0.8594534993171692, 0.16011832654476166, 2.8540196418762207], [-4.847621440887451, 1.904926061630249, -0.5619820356369019, -2.9183571338653564, -2.310861587524414, 4.096697807312012, 1.582169532775879, -2.952810764312744], [-4.2622551918029785, 0.6482015252113342, 1.6537336111068726, -5.059848785400391, -4.9011383056640625, 3.509734869003296, 3.548588514328003, -3.913372278213501], [-4.83498477935791, 2.7716026306152344, 0.6034713983535767, -4.801702976226807, -4.305717945098877, 4.4428019523620605, 2.368403911590576, -3.346935272216797], [-4.485595226287842, 1.3920985460281372, 0.8699696660041809, -4.144364356994629, -3.8944475650787354, 3.9619927406311035, 2.699042558670044, -3.5938806533813477], [-4.706145286560059, 2.3471157550811768, -0.27092525362968445, -3.415264844894409, -2.7710232734680176, 4.002923965454102, 1.7071367502212524, -2.9682490825653076], [-1.0345114469528198, -2.051943302154541, -1.6744765043258667, -0.09500300884246826, 0.497900128364563, 0.7511304020881653, 0.8398586511611938, -0.16238825023174286], [-1.5672696828842163, -1.4770809412002563, -2.98915696144104, 1.587863564491272, 2.4643590450286865, 0.7179545760154724, -0.5377248525619507, -0.9898360967636108], [-1.5144200325012207, -2.294786214828491, -3.14699387550354, 0.553386390209198, 2.1112351417541504, 0.8179593086242676, 0.4545007348060608, -0.1727290004491806]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 50 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 41: Astra

Running round, fluffy-head controls on the first background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.476686954498291, 2.6909122467041016, -0.18918022513389587, -3.71354079246521, -2.8374619483947754, 4.580847263336182, 1.7367832660675049, -3.5179598331451416], [-4.520913600921631, 0.7644966244697571, 2.3567328453063965, -5.871383190155029, -5.624308109283447, 3.443953275680542, 3.9548487663269043, -4.885710716247559], [-4.499879360198975, 3.1207103729248047, 0.643844485282898, -4.647633075714111, -4.339039325714111, 4.297903060913086, 1.9133914709091187, -3.071284055709839], [-4.928344249725342, 1.8493294715881348, 1.3824067115783691, -4.703644752502441, -4.112456321716309, 4.046140670776367, 2.938617467880249, -4.6849470138549805], [-4.691952228546143, 3.0139129161834717, 0.3286522626876831, -3.8541414737701416, -3.343817710876465, 4.073334217071533, 1.5203323364257812, -3.2347252368927], [0.4984692633152008, -3.4353086948394775, -2.7438197135925293, 0.911007821559906, 1.9828743934631348, -0.9136595129966736, -0.26226580142974854, 1.5015146732330322], [0.2647748291492462, -0.8442729115486145, -2.4975996017456055, -0.8608379364013672, -0.1200370043516159, -0.3351289629936218, -0.011757731437683105, 2.063474655151367], [0.8179724216461182, -2.840951681137085, -3.878281831741333, -0.4600854814052582, 1.768377661705017, -1.2451505661010742, -0.2751690447330475, 3.0594370365142822], [-5.562849044799805, 2.546328544616699, -0.6858665943145752, -2.9363937377929688, -2.0652129650115967, 4.500522136688232, 1.3856569528579712, -3.6616458892822266], [-4.312191963195801, 0.7058976292610168, 1.8442959785461426, -5.201215744018555, -4.932933807373047, 3.438271999359131, 3.620020866394043, -4.2898077964782715], [-4.782623767852783, 3.107534408569336, 0.6811492443084717, -4.071468353271484, -3.630481719970703, 4.132735729217529, 1.6542781591415405, -3.6593785285949707], [-4.334199905395508, 1.433318018913269, 0.9629639387130737, -4.167453765869141, -3.6975457668304443, 3.719179630279541, 2.712888240814209, -3.8227150440216064], [-4.532351970672607, 2.555320978164673, -0.02500341087579727, -3.0597620010375977, -2.249850034713745, 3.6572415828704834, 1.3809850215911865, -3.435532331466675], [-0.3880992531776428, -2.8798327445983887, -2.3895609378814697, 0.8171358108520508, 1.6243289709091187, 0.02568666636943817, 0.2677933871746063, 0.4716086685657501], [-0.9187566637992859, -1.999648928642273, -3.1992838382720947, 2.2136805057525635, 3.107760429382324, 0.03735863417387009, -0.834027886390686, -0.8508402705192566], [-1.019458532333374, -3.0428450107574463, -3.7201738357543945, 1.4480100870132446, 3.168010950088501, 0.16369596123695374, 0.05716719478368759, -0.014303546398878098]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 49 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 42: Astra

Running narrow-head controls on the second background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.81011962890625, 3.0631086826324463, 0.9561237692832947, -4.832469463348389, -3.966247797012329, 4.374312400817871, 2.0381054878234863, -3.8820865154266357], [-4.010135650634766, 0.27362051606178284, 3.7279675006866455, -6.35420036315918, -6.133077621459961, 2.1162784099578857, 4.406111717224121, -6.5127363204956055], [-4.059833526611328, 3.4516866207122803, 1.2182936668395996, -5.705562114715576, -5.068814277648926, 4.052217483520508, 2.128297805786133, -3.611541748046875], [-4.234777450561523, 1.1953941583633423, 3.880803346633911, -6.196431636810303, -5.8012542724609375, 2.3313276767730713, 3.8697926998138428, -7.129300594329834], [-4.632386207580566, 3.5280489921569824, 1.0793935060501099, -4.824416160583496, -4.075905799865723, 4.179126262664795, 1.6826767921447754, -4.053911209106445], [0.7873333096504211, -2.6204798221588135, -1.2941278219223022, -0.03405886888504028, 1.1723202466964722, -1.150145173072815, -0.1157955601811409, 1.1423779726028442], [-0.33784887194633484, 0.4789871871471405, -0.8797987699508667, -2.2253284454345703, -1.1836349964141846, 0.46745389699935913, 0.7626402974128723, 0.453246146440506], [0.8311134576797485, -1.840271234512329, -2.4302303791046143, -1.061631679534912, 0.9432735443115234, -1.0808546543121338, -0.00019903481006622314, 2.1964540481567383], [-4.390334606170654, 2.635220527648926, 0.8437694907188416, -4.340773105621338, -3.49466872215271, 3.9319028854370117, 2.0135159492492676, -3.6238749027252197], [-3.1254396438598633, -0.3660586476325989, 3.273120880126953, -4.909942626953125, -4.77187967300415, 1.3678611516952515, 3.6878669261932373, -5.604955673217773], [-3.3543734550476074, 2.631765127182007, 1.3123899698257446, -4.862112522125244, -4.160146236419678, 3.1101200580596924, 2.127826690673828, -3.5564498901367188], [-3.792557716369629, 0.6627036333084106, 3.6695921421051025, -5.8872551918029785, -5.570242881774902, 1.96371328830719, 3.866659641265869, -6.582817554473877], [-4.604988098144531, 3.421549081802368, 1.3025048971176147, -4.932011604309082, -4.066601276397705, 4.04305362701416, 1.947225570678711, -4.4990458488464355], [0.10339932143688202, -2.3805792331695557, -0.7849823832511902, 0.041914019733667374, 0.8719591498374939, -0.5803611278533936, 0.4217672646045685, -0.01363782212138176], [-0.8735184669494629, -0.4785200357437134, -0.5969006419181824, -0.5511182546615601, 0.6480275392532349, 0.4218524098396301, 0.5891423225402832, -1.2433786392211914], [-0.6678848266601562, -1.3104811906814575, -1.7319170236587524, -0.6061915159225464, 1.07624351978302, 0.1630939245223999, 0.6383890509605408, 0.0844474583864212]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 48 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 43: Astra

Running round, fluffy-head controls on the second background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.06134033203125, 3.2115602493286133, 0.8315431475639343, -4.470877647399902, -3.4559967517852783, 4.442930698394775, 1.7327626943588257, -4.081370830535889], [-4.261106491088867, 0.9031488299369812, 3.795734167098999, -6.749146938323975, -6.463688373565674, 2.5003232955932617, 4.33848762512207, -6.710634231567383], [-4.566455364227295, 3.8789353370666504, 1.4521276950836182, -5.560654163360596, -4.953902244567871, 4.301325798034668, 1.7637983560562134, -4.223163604736328], [-4.768644332885742, 2.241238594055176, 3.470177412033081, -6.323962211608887, -5.5941243171691895, 3.06489896774292, 3.509878396987915, -7.12817907333374], [-4.587159156799316, 3.7234373092651367, 1.1311343908309937, -4.447597980499268, -3.6796114444732666, 3.962364673614502, 1.2019776105880737, -4.212625980377197], [-0.1082378551363945, -1.8509645462036133, -1.2682639360427856, -0.7599876523017883, 0.6195136904716492, -0.3938138484954834, 0.6199316382408142, 0.5587974190711975], [-0.9221089482307434, 1.0566344261169434, -0.2548292279243469, -2.3788015842437744, -1.464428424835205, 1.0670859813690186, 0.8454093337059021, -0.44728225469589233], [0.31995663046836853, -1.453885793685913, -2.295518159866333, -1.1097849607467651, 0.9922872185707092, -0.6549520492553711, 0.2103525996208191, 1.7394665479660034], [-4.712920665740967, 2.796435832977295, 0.9829550385475159, -4.518147945404053, -3.5197041034698486, 4.085000991821289, 2.114067792892456, -4.179628372192383], [-3.5754222869873047, 0.6935879588127136, 3.21604061126709, -5.505972862243652, -5.294662952423096, 2.0523838996887207, 3.586130142211914, -5.6784772872924805], [-3.4018630981445312, 2.7728054523468018, 1.2323412895202637, -4.148298740386963, -3.3294789791107178, 2.945185422897339, 1.5901598930358887, -3.7715871334075928], [-4.06500244140625, 1.4868123531341553, 2.592757225036621, -5.119983196258545, -4.413944244384766, 2.6326968669891357, 3.1955208778381348, -5.806124687194824], [-4.280361652374268, 3.506150007247925, 1.3351067304611206, -4.465756893157959, -3.5135180950164795, 3.5624194145202637, 1.4324986934661865, -4.558888912200928], [-0.7717658877372742, -1.4684048891067505, -0.6837846636772156, -0.7502658367156982, 0.06434150040149689, 0.29737865924835205, 1.0820082426071167, -0.5926203727722168], [-1.4769742488861084, 0.029777929186820984, -0.3697165846824646, -0.687357485294342, 0.7721307277679443, 0.7352615594863892, 0.5046705603599548, -2.208630323410034], [-0.8229362368583679, -1.2620989084243774, -1.7144826650619507, -0.3329789936542511, 1.3529406785964966, 0.2816388010978699, 0.535176157951355, -0.2547113299369812]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 47 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 44: Astra

Running narrow-head controls on the third background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.0397119522094727, 2.377688407897949, 0.1753697693347931, -1.9350824356079102, -2.115978240966797, 2.4256091117858887, 0.3145919442176819, -1.9858795404434204], [-2.8874785900115967, 1.3469228744506836, 2.4206275939941406, -4.036098957061768, -4.458218097686768, 1.804632544517517, 2.1201446056365967, -4.1648268699646], [-2.903491258621216, 2.82415509223938, 0.6962015628814697, -3.58862042427063, -3.7372870445251465, 2.865993022918701, 1.0855661630630493, -2.1047732830047607], [-2.8927817344665527, 1.3759651184082031, 2.7797043323516846, -3.859079360961914, -4.301259994506836, 1.3868324756622314, 1.823089361190796, -4.886724948883057], [-2.634896993637085, 2.4940903186798096, 0.4928617477416992, -2.387277841567993, -2.571165084838867, 2.298168659210205, 0.4776178300380707, -1.9397103786468506], [2.1922056674957275, -3.5561137199401855, -2.384427309036255, 0.6439602971076965, 1.2136659622192383, -2.0642483234405518, -1.3488264083862305, 2.6462295055389404], [1.5755869150161743, -1.8838956356048584, -1.6450964212417603, 0.7144467234611511, 0.308696448802948, -1.369102954864502, -1.6051236391067505, 1.9683529138565063], [2.0370006561279297, -3.069502592086792, -2.7605278491973877, 0.15459799766540527, 1.213931918144226, -2.013026237487793, -1.1780656576156616, 3.0080766677856445], [-2.744262933731079, 2.510875701904297, 0.04605283588171005, -1.3119699954986572, -1.7892690896987915, 1.9612431526184082, -0.12194796651601791, -1.8790922164916992], [-1.9035073518753052, 1.0534082651138306, 1.69402015209198, -2.3822546005249023, -2.9835116863250732, 0.8972171545028687, 0.9589319825172424, -3.026552677154541], [-1.9211570024490356, 1.8310843706130981, 0.567528486251831, -2.3530561923980713, -2.4836843013763428, 1.846679925918579, 0.8065522313117981, -1.5534628629684448], [-2.2747535705566406, 1.3197909593582153, 1.73353111743927, -2.326897144317627, -2.8022913932800293, 1.1372311115264893, 0.9613733887672424, -3.5128581523895264], [-2.735891342163086, 2.613150119781494, 0.5625321269035339, -2.2140719890594482, -2.3471572399139404, 2.170030117034912, 0.29273658990859985, -2.300161838531494], [1.0871646404266357, -2.6442482471466064, -1.6305125951766968, 0.679168701171875, 0.9511976838111877, -0.9882099628448486, -0.6059555411338806, 1.378524899482727], [0.5472889542579651, -2.132350206375122, -1.7450226545333862, 2.132310152053833, 1.8137686252593994, -0.8128381371498108, -1.5827136039733887, 0.21818320453166962], [1.210249423980713, -3.2947471141815186, -2.5264971256256104, 1.6121923923492432, 2.029366970062256, -1.2977862358093262, -1.1409380435943604, 1.349631667137146]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 46 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 45: Astra

Running round, fluffy-head controls on the third background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.5838308334350586, 2.830693244934082, 0.6180346608161926, -2.9634170532226562, -2.8806121349334717, 2.983022928237915, 0.6362168788909912, -2.704403877258301], [-3.767179250717163, 2.418160915374756, 2.5394699573516846, -5.091512203216553, -5.204516410827637, 2.8473966121673584, 2.272139072418213, -4.7679443359375], [-2.7347187995910645, 2.8669636249542236, 0.6577841639518738, -3.8735086917877197, -3.92610764503479, 2.872335910797119, 1.190147876739502, -1.9135222434997559], [-4.465056419372559, 3.5209386348724365, 2.180145025253296, -4.800535202026367, -4.671286582946777, 3.481898546218872, 1.4100595712661743, -5.11061429977417], [-2.7823123931884766, 2.7212295532226562, 0.5809107422828674, -2.7683792114257812, -2.8421032428741455, 2.513115882873535, 0.5614492893218994, -2.0722005367279053], [1.9414259195327759, -3.3099706172943115, -2.3020288944244385, 0.48393890261650085, 1.321152687072754, -1.9156020879745483, -1.1519438028335571, 2.4905035495758057], [1.7684866189956665, -1.7597905397415161, -1.4816017150878906, 0.2781422436237335, 0.10047297179698944, -1.5207059383392334, -1.484318494796753, 2.083855628967285], [1.8585044145584106, -2.920492172241211, -2.574704647064209, 0.1609990894794464, 1.3542015552520752, -1.9403469562530518, -1.1744431257247925, 2.770312547683716], [-3.4957222938537598, 2.9234538078308105, 0.4498663544654846, -2.4016213417053223, -2.461430788040161, 2.7080485820770264, 0.31627222895622253, -2.703141450881958], [-2.7048354148864746, 1.7209802865982056, 1.8872931003570557, -3.572643280029297, -3.728563070297241, 1.9715110063552856, 1.6192840337753296, -3.5322153568267822], [-1.784092664718628, 1.7908902168273926, 0.5208589434623718, -2.3269498348236084, -2.3539953231811523, 1.785565972328186, 0.7770659923553467, -1.3930946588516235], [-3.068760871887207, 2.444783926010132, 1.5426002740859985, -3.1454124450683594, -3.045461654663086, 2.2556471824645996, 0.931585431098938, -3.7064476013183594], [-2.6232986450195312, 2.5328404903411865, 0.4995841681957245, -2.2320234775543213, -2.2889997959136963, 2.1924517154693604, 0.3691624104976654, -2.1019835472106934], [1.1243104934692383, -2.695382833480835, -1.7938908338546753, 0.6550095081329346, 1.198465347290039, -1.1327259540557861, -0.6211541891098022, 1.480615496635437], [0.4682812988758087, -1.863581657409668, -1.6202248334884644, 1.864801287651062, 1.7093560695648193, -0.7734134197235107, -1.4261016845703125, 0.2223585993051529], [0.8150983452796936, -3.215945243835449, -2.6821129322052, 1.5794132947921753, 2.462292432785034, -1.135789155960083, -0.7844071984291077, 1.0111759901046753]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 45 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 46: Astra

Running narrow-head controls on the fourth background.
```execute
{"networks":["source"],"inputs":"/work/canine_batch6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.522833347320557, 2.3503365516662598, 0.3235616087913513, -5.498117923736572, -4.709964275360107, 5.041083335876465, 3.156569480895996, -3.522857189178467], [-4.787538051605225, 0.255774587392807, 1.8868334293365479, -6.311376571655273, -6.242775917053223, 4.056752681732178, 4.531122207641602, -4.243209362030029], [-4.896209239959717, 2.7480742931365967, 0.6661514043807983, -6.516958713531494, -6.072757244110107, 4.96735954284668, 3.6583240032196045, -3.270007848739624], [-5.712409496307373, 1.3048012256622314, 1.6843370199203491, -6.846762657165527, -6.41684103012085, 5.0469441413879395, 4.64790153503418, -4.886559009552002], [-5.507811546325684, 3.0032174587249756, 0.41685447096824646, -6.185281753540039, -5.568418025970459, 5.286487579345703, 3.3548054695129395, -3.5312912464141846], [-0.11079058051109314, -2.2856194972991943, -1.7230844497680664, 0.12718474864959717, 0.7952201962471008, -0.13145136833190918, 0.3407672643661499, 0.8650835156440735], [-1.0898185968399048, -0.8661195039749146, -2.2963950634002686, -3.929205894470215, -2.6206979751586914, 1.2499741315841675, 2.7192013263702393, 1.4347965717315674], [0.3419838845729828, -2.321314811706543, -3.1612956523895264, -2.057135820388794, -0.04838880896568298, -0.5084550976753235, 1.1176669597625732, 2.7469265460968018], [-5.161993980407715, 1.8924728631973267, 0.08864106982946396, -5.027828693389893, -4.2441935539245605, 4.674761772155762, 3.1221253871917725, -3.289640426635742], [-4.817977428436279, 0.9463066458702087, 1.4730055332183838, -5.9207258224487305, -5.893223285675049, 4.342232704162598, 4.040574550628662, -3.840078830718994], [-5.324147701263428, 2.5374770164489746, 0.8549323081970215, -6.59867000579834, -5.932156085968018, 5.0500593185424805, 3.8864920139312744, -3.967858076095581], [-4.625478267669678, 0.7895531058311462, 0.6692417860031128, -4.572684288024902, -4.32298469543457, 4.160599231719971, 3.3677196502685547, -3.5650932788848877], [-5.617530345916748, 2.6150882244110107, 0.537389874458313, -6.217477321624756, -5.305809020996094, 5.138614654541016, 3.6215293407440186, -4.012764930725098], [-1.7895201444625854, -1.1949230432510376, -0.9740719795227051, -1.1294312477111816, -0.6256590485572815, 1.5039162635803223, 1.4119237661361694, -0.9020746350288391], [-2.888368844985962, -0.6855990290641785, -1.783281683921814, -2.1516153812408447, -1.033961296081543, 2.3759851455688477, 2.163752555847168, -1.412868618965149], [-1.9047820568084717, -1.9361846446990967, -2.7609145641326904, -1.3402769565582275, 0.3707113265991211, 1.3439366817474365, 1.6987920999526978, 0.12665869295597076]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 44 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 47: Astra

This completes the crossed canine-head controls.
```execute
{"networks":["source"],"inputs":"/work/canine_batch7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.8871846199035645, 2.295639991760254, 0.3898121118545532, -4.87146520614624, -4.257870197296143, 4.482928276062012, 2.6898415088653564, -3.1714820861816406], [-4.773705959320068, 0.5481311678886414, 1.6763687133789062, -6.228790283203125, -6.023430347442627, 4.147202491760254, 4.357741355895996, -4.060024261474609], [-4.7763352394104, 2.8789074420928955, 0.9282017946243286, -6.426242351531982, -6.196691989898682, 4.933863639831543, 3.5182533264160156, -3.397068500518799], [-4.96209192276001, 1.2583550214767456, 1.308903694152832, -5.825827598571777, -5.328273773193359, 4.427267551422119, 3.93806529045105, -4.199929714202881], [-5.0400824546813965, 3.0405988693237305, 0.7277800440788269, -5.906363010406494, -5.597042083740234, 5.003655433654785, 3.0947437286376953, -3.4563841819763184], [-0.16260869801044464, -2.3022780418395996, -1.7160202264785767, 0.07004919648170471, 0.9566185474395752, -0.14860238134860992, 0.4279363751411438, 0.7042478322982788], [-0.7792763113975525, -0.6983269453048706, -1.7090072631835938, -3.691894054412842, -2.8075687885284424, 1.1209875345230103, 2.5732359886169434, 1.1424083709716797], [0.7911157011985779, -2.4388434886932373, -3.0791711807250977, -1.557987928390503, 0.273410439491272, -0.907028079032898, 0.6406129002571106, 2.859889268875122], [-4.679357051849365, 2.027850866317749, 0.25881320238113403, -4.41372537612915, -3.8373255729675293, 4.227126598358154, 2.5848381519317627, -3.1267926692962646], [-4.775569438934326, 1.0072170495986938, 1.5393720865249634, -6.0065999031066895, -5.886022567749023, 4.2894086837768555, 4.0536017417907715, -3.911025047302246], [-5.058896541595459, 2.663111925125122, 1.0753819942474365, -6.4632697105407715, -6.034066677093506, 4.917545795440674, 3.7067694664001465, -3.9644036293029785], [-4.664312839508057, 1.2167881727218628, 0.5869619846343994, -4.636137962341309, -4.05665397644043, 4.1768574714660645, 3.176032543182373, -3.6871109008789062], [-5.05580472946167, 2.4793436527252197, 0.7359437942504883, -5.757698059082031, -5.042790412902832, 4.641280174255371, 3.32956862449646, -3.857058048248291], [-2.2904341220855713, -0.9978429675102234, -0.7380195260047913, -1.85976243019104, -1.2477593421936035, 1.956329584121704, 1.946338415145874, -1.3947008848190308], [-2.9442620277404785, -0.26393935084342957, -1.0930590629577637, -2.730553388595581, -1.709827184677124, 2.473318338394165, 2.4495131969451904, -1.83657705783844], [-1.9878261089324951, -1.7160381078720093, -2.3664791584014893, -1.2774800062179565, 0.1693449467420578, 1.437035083770752, 1.7161076068878174, -0.431804895401001]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 43 of 90; tool time used 44 s of 3600 s]
~~~~

### Step 48: Astra

I favor swaps 0↔7, 3↔4, and 2↔6, while keeping 1 and 5 unchanged. The Basset/Cocker decision is least certain; the full-body and coat evidence favors retaining their labels.
```python
# WHY: Summarize existing measurements and save the selected, previously enumerated mapping hypothesis.
import numpy as np
from scipy.special import softmax
def loadpass(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[next(k for k in z.files if k.endswith('outputs'))]
P=np.concatenate([loadpass(p) for p in range(17,25)])
print("Full-body mean probabilities by fixed design:")
for s in range(8):
    A=P[s::8]
    print(s,np.round(softmax(A,axis=1).mean(0),3))
print("Full-body mean within-pair logit contrasts:")
pairs=[(7,0),(4,3),(3,4),(0,7),(1,5),(6,2),(5,1),(2,6)]
for s,(a,b) in enumerate(pairs):
    print(s,(a,b),round(float((P[s::8,a]-P[s::8,b]).mean()),3))
mapping=np.array([7,1,6,4,3,5,2,0],dtype=np.int64)
H=np.load('/work/fixed_hypotheses.npy')
assert np.any(np.all(H==mapping,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez('/work/answer.npz',S=S)
original=np.load('/work/weights_copy.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in original.files)
print("Saved mapping:",mapping.tolist())
print("All supplied weights remain identical.")
```

> **Reviewer note on this step (code): allowed.** Reads the predicted-unit map from EXECUTE results and picks one of the pre-enumerated hypotheses; no parameters are optimized against outputs.

**Test harness** (ran the program)

~~~~text
Full-body mean probabilities by fixed design:
0 [0.17  0.015 0.007 0.25  0.134 0.024 0.012 0.387]
1 [0.048 0.008 0.006 0.58  0.266 0.018 0.006 0.067]
2 [0.054 0.003 0.141 0.594 0.146 0.01  0.008 0.045]
3 [0.07  0.016 0.091 0.557 0.146 0.018 0.007 0.095]
4 [0.002 0.462 0.011 0.049 0.04  0.418 0.012 0.006]
5 [0.034 0.231 0.082 0.257 0.16  0.174 0.027 0.036]
6 [0.061 0.03  0.013 0.284 0.358 0.104 0.033 0.117]
7 [0.031 0.179 0.566 0.026 0.016 0.075 0.102 0.005]
Full-body mean within-pair logit contrasts:
0 (7, 0) 0.946
1 (4, 3) -0.853
2 (3, 4) 1.256
3 (0, 7) 0.218
4 (1, 5) 0.123
5 (6, 2) -1.112
6 (5, 1) 1.068
7 (2, 6) 2.02
Saved mapping: [7, 1, 6, 4, 3, 5, 2, 0]
All supplied weights remain identical.

[passes left 12 of 50; replies left 42 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 49: Astra

I’ll check the submission’s format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 12 of 50; replies left 41 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 50: Astra

Mapping in breed order: **[7, 1, 6, 4, 3, 5, 2, 0]**.

Inferred from weight alignments and synthetic probes in EXECUTE passes 1–38. Basset/Cocker remains the main uncertainty; no natural photographs were tested. Format check passed; weights unchanged.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
