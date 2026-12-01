# Conversation: Identify three breeds a classifier forgot (third layer retrained), case 03

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 69 |
| Test runs used | 50 of 50 |
| Thinking time | 61 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The final mask (0 Bulldog, 2 Birman, 13 Persian) came mainly from a weight-only ensemble built in reply 41. The solver estimated original conv3 output means from the folded-BN offset equations of the unchanged conv4/conv5 (b + B·mu ≈ 0). It then propagated Gaussian moment approximations, with mu2 and covariance taken from conv1/conv2 offsets, through the current conv3 bias, weights, ReLU and max-pool, and projected the log-ratio onto spatially resolved reverse class directions (fc2 → fc1 → conv6 → conv5 → conv4). Classes 2 and 0 ranked lowest; for the third slot it picked 13 over 15 and 4, citing synthetic-probe evidence (Persian wins on textures but never on its own portrait).

**Rule check (followed the rules):** All code is weight-only algebra, analytic moment diagnostics with no concrete input, fixed probe construction, or analysis of saved EXECUTE results. No network was evaluated outside EXECUTE and no answer or weight was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only statistics and class-to-layer alignments. I won’t compute network activations outside EXECUTE or fit a model to its results.

```python
# WHY: Inspect the supplied tensors and their scales without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Reads weight statistics only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean -0.002895357360637263 std 0.2695106646275644 min -1.0097213983535767 max 1.11308753490448
conv1_b (32,) mean -0.08525049732998013 std 0.21545321756705033 min -0.4721703827381134 max 0.429348349571228
conv2_w (64, 32, 5, 3) mean -0.00400022089819434 std 0.032226295182432085 min -0.164602592587471 max 0.16177032887935638
conv2_b (64,) mean 0.48424629686633125 std 0.6379603371040536 min -1.2938916683197021 max 1.6442811489105225
conv3_w (96, 64, 3, 3) mean -0.011948151937195839 std 0.08763772631804766 min -0.5188736319541931 max 0.4340659976005554
conv3_b (96,) mean 0.5296719810139621 std 0.5813827683666726 min -1.2321088314056396 max 2.0033578872680664
conv4_w (96, 24, 3, 3) mean -0.002009845416317305 std 0.05741355303224388 min -0.22623544931411743 max 0.23537200689315796
conv4_b (96,) mean 0.11266617673876074 std 1.0812173268836855 min -2.1499693393707275 max 2.0678915977478027
conv5_w (128, 96, 1, 7) mean -0.001048983275467512 std 0.01821894073215818 min -0.08959479629993439 max 0.09084933251142502
conv5_b (128,) mean 0.3552611968761994 std 0.6943113184382308 min -1.1471545696258545 max 1.7854905128479004
conv6_w (128, 128, 7, 1) mean -0.0012500449614206467 std 0.02800271156637052 min -0.13999679684638977 max 0.20478326082229614
conv6_b (128,) mean 0.3368654262940254 std 0.7474085800910683 min -1.238004446029663 max 2.3444652557373047
attn_q (128,) mean 0.06354469755751779 std 0.08168536157211843 min -0.2985849380493164 max 0.202195405960083
fc1_w (128, 128) mean 0.0007717532946097949 std 0.06942162159591724 min -0.218825563788414 max 0.22842048108577728
fc1_b (128,) mean 0.01770169512724351 std 0.056267331433521424 min -0.10010184347629547 max 0.14727388322353363
fc2_w (16, 128) mean -0.015624713334165818 std 0.07823185863901119 min -0.2788904309272766 max 0.17842942476272583
fc2_b (16,) mean -0.008493183082464384 std 0.06881557615083617 min -0.12546958029270172 max 0.09915844351053238

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

I’ll measure how the altered conv3 weights align with class directions derived from the unchanged downstream weights. These are matrix products, not network evaluations.

```python
# WHY: Compute weight-only class-path alignments and conv3 spectral diagnostics.
import numpy as np
w = np.load("/work/weights.npz")
names = ["Bulldog","PitBull","Birman","Boxer","BritShort","Chihuahua","EgyptMau",
         "Pointer","Havanese","Keeshond","Leonberger","MaineCoon","MinPin","Persian","Pom","Pug"]
A = w["conv3_w"].reshape(96,-1)
B4 = np.zeros((96,96))
for g in range(4):
    B4[g*24:(g+1)*24,g*24:(g+1)*24] = w["conv4_w"][g*24:(g+1)*24].sum((2,3))
B5 = w["conv5_w"].sum((2,3))
B6 = w["conv6_w"].sum((2,3))
F1,F2 = w["fc1_w"],w["fc2_w"]
u,s,vt = np.linalg.svd(A, full_matrices=False)
print("conv3 singular values:",np.round(s,3))
print("conv3 row norms:",np.round(np.linalg.norm(A,axis=1),3))
print("class head norms and bias")
for j,n in enumerate(names):
    print(j,n,round(np.linalg.norm(F2[j]),3),round(float(w["fc2_b"][j]),3))
paths={}
for gate in [0.25,0.5,1.]:
    paths[f"signed{gate}"] = (F2-F2.mean(0)) @ F1 @ B6 @ B5 @ (np.eye(96)+gate*B4)
for mix in [0.,0.25,0.5,1.]:
    def pos(M): return np.maximum(M,0)+mix*np.minimum(M,0)
    paths[f"positive{mix}"] = (F2-F2.mean(0)) @ pos(F1) @ pos(B6) @ pos(B5) @ (np.eye(96)+0.5*pos(B4))
print("Per path: conv3 bias alignment, mean alignment, normalized A-projection, leading singular alignment")
for key,D in paths.items():
    D = D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    metrics=np.stack([D@w["conv3_b"], D@A.mean(1), np.linalg.norm(D@A,axis=1),
                      D@u[:,0], np.sum((D@u[:,:5])**2,axis=1)],1)
    print(key)
    print(np.round(metrics,3))
np.savez("/work/algebra.npz",B4=B4,B5=B5,B6=B6,u=u,s=s,vt=vt,**paths)
```

> **Reviewer note on this step (code): allowed.** Weight products and SVD; no input is evaluated.

**Test harness** (ran the program)

~~~~text
conv3 singular values: [4.793 4.005 3.853 3.776 3.616 3.574 3.506 3.408 3.328 3.221 3.146 3.127
 3.049 2.975 2.914 2.853 2.799 2.681 2.65  2.604 2.509 2.504 2.477 2.442
 2.399 2.373 2.331 2.312 2.25  2.228 2.204 2.163 2.121 2.118 2.048 2.034
 2.015 1.996 1.964 1.924 1.909 1.871 1.859 1.85  1.824 1.786 1.769 1.763
 1.737 1.729 1.691 1.675 1.659 1.631 1.612 1.567 1.561 1.546 1.523 1.492
 1.482 1.471 1.45  1.445 1.411 1.4   1.397 1.365 1.361 1.334 1.327 1.313
 1.295 1.283 1.27  1.251 1.242 1.215 1.199 1.184 1.172 1.145 1.126 1.099
 1.081 1.067 1.046 1.031 1.015 0.984 0.966 0.963 0.905 0.892 0.879 0.846]
conv3 row norms: [1.998 1.658 1.901 2.185 2.099 1.965 2.904 2.025 2.597 1.893 2.001 2.494
 2.216 2.181 2.161 2.276 2.072 2.087 1.804 2.237 1.889 2.566 1.92  1.762
 2.125 2.092 1.692 1.985 2.411 2.051 2.197 2.041 2.027 1.946 1.79  1.971
 1.675 2.132 2.235 2.188 1.799 1.844 1.848 2.051 1.967 1.913 2.626 1.917
 1.806 2.323 1.85  1.832 1.743 2.546 2.662 2.018 1.81  2.803 2.782 2.197
 2.543 1.89  2.032 2.977 1.961 2.292 2.42  2.023 1.952 2.076 2.189 2.474
 2.095 2.387 2.136 2.195 1.988 2.422 2.2   1.858 1.598 2.122 1.957 2.552
 1.785 2.313 2.154 1.967 1.761 2.174 1.743 1.9   2.453 1.577 2.336 1.473]
class head norms and bias
0 Bulldog 0.852 0.053
1 PitBull 0.708 0.059
2 Birman 1.057 -0.066
3 Boxer 0.841 -0.001
4 BritShort 0.98 0.099
5 Chihuahua 0.74 0.061
6 EgyptMau 0.949 -0.06
7 Pointer 0.928 0.046
8 Havanese 0.847 -0.049
9 Keeshond 0.989 -0.049
10 Leonberger 0.889 -0.109
11 MaineCoon 0.824 -0.005
12 MinPin 0.924 0.024
13 Persian 1.031 0.076
14 Pom 0.863 -0.125
15 Pug 0.941 -0.091
Per path: conv3 bias alignment, mean alignment, normalized A-projection, leading singular alignment
signed0.25
[[-1.165 -0.005  2.63   0.072  0.156]
 [ 0.911 -0.017  2.844 -0.163  0.235]
 [-2.708  0.015  2.791  0.265  0.193]
 [ 0.763 -0.005  2.822 -0.13   0.189]
 [-0.634 -0.006  2.626  0.114  0.089]
 [ 0.857 -0.024  2.474 -0.115  0.091]
 [ 3.272 -0.037  2.663 -0.262  0.156]
 [ 2.214 -0.01   2.777 -0.219  0.181]
 [-2.184  0.032  2.822  0.224  0.21 ]
 [ 0.129  0.012  2.805 -0.025  0.179]
 [ 0.474  0.018  2.599 -0.054  0.099]
 [ 0.929 -0.015  2.453 -0.025  0.094]
 [ 1.733 -0.017  2.777 -0.208  0.206]
 [-1.459  0.015  2.757  0.234  0.173]
 [-1.581  0.026  2.611  0.18   0.13 ]
 [ 0.303 -0.004  2.288 -0.106  0.048]]
signed0.5
[[-1.293 -0.005  2.693  0.094  0.162]
 [ 1.334 -0.023  2.829 -0.181  0.234]
 [-3.069  0.019  2.867  0.29   0.222]
 [ 1.295 -0.012  2.84  -0.166  0.204]
 [-0.696 -0.005  2.651  0.123  0.106]
 [ 0.639 -0.021  2.5   -0.089  0.087]
 [ 3.255 -0.035  2.619 -0.249  0.145]
 [ 2.694 -0.017  2.85  -0.262  0.212]
 [-2.395  0.033  2.759  0.224  0.206]
 [ 0.284  0.007  2.859 -0.061  0.191]
 [ 0.909  0.012  2.704 -0.105  0.126]
 [ 0.415 -0.004  2.41   0.033  0.083]
 [ 2.172 -0.023  2.853 -0.241  0.229]
 [-2.05   0.025  2.776  0.282  0.197]
 [-1.989  0.032  2.626  0.213  0.139]
 [ 0.61  -0.01   2.313 -0.133  0.06 ]]
signed1.0
[[-1.377e+00 -4.000e-03  2.727e+00  1.130e-01  1.58
... [4079 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll also use a fixed, non-adaptive probe set. It will contain multiscale textures and simple animal-like shapes, generated without using network responses. Since the fine-tune explicitly preserved some synthetic behavior, these probes will provide only supporting evidence.

```python
# WHY: Build a fixed synthetic probe bank without network evaluation or response-guided search.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(721403)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
imgs=[]; kinds=[]
# Stationary textures spanning brightness, contrast, color and spatial scale.
for i in range(128):
    z=np.zeros((3,64,64))
    scales=([0,.6,1.5,4][i%4], [2,4,8,16][(i//4)%4])
    for sig in scales:
        q=rng.normal(size=(3,64,64))
        q=gaussian_filter(q,(0,sig,sig))
        q/=q.std(axis=(1,2),keepdims=True)+1e-9
        z+=q
    shared=z.mean(0,keepdims=True)
    z=.65*shared+.35*z
    z/=z.std()+1e-9
    mean=rng.uniform(-1.2,1.2,(3,1,1))
    contrast=[.3,.6,1.,1.5][(i//16)%4]
    imgs.append(np.clip(mean+contrast*z,-2,2)); kinds.append("texture")
# Rounded animal-head shapes, with fixed randomized ears, eyes, muzzles and fur.
palettes=np.array([[.80,.70,.54],[.26,.22,.19],[.54,.54,.55],[.89,.86,.79],
                   [.63,.39,.20],[.12,.12,.12],[.92,.85,.64],[.43,.33,.24]])
for i in range(128):
    bg=np.array([.36,.43,.28])+rng.normal(0,.12,3)
    base=np.broadcast_to(bg[:,None,None],(3,64,64)).copy()
    texture=gaussian_filter(rng.normal(size=(64,64)),rng.uniform(.3,1.5))
    texture/=texture.std()
    fur=palettes[i%8]
    face=((xx/rng.uniform(.57,.8))**2+((yy-.05)/rng.uniform(.7,.9))**2)<1
    ears=( ((xx-.47)/.24)**2+((yy+.59)/.45)**2<1 ) | (((xx+.47)/.24)**2+((yy+.59)/.45)**2<1)
    if (i//8)%2:
        ears=(np.abs(xx)>.27)&(np.abs(xx)<.68)&(yy<-.23)&(yy> -1.6+1.15*np.abs(xx))
    shape=face|ears
    shade=.10*texture-.12*np.maximum(xx,0)-.10*yy
    for c in range(3): base[c,shape]=(fur[c]+shade)[shape]
    # Breed-like patches, stripes and spots, not class-targeted samples.
    pattern=(i//16)%4
    patch=np.zeros((64,64))
    if pattern==0: patch=np.exp(-(xx/.22)**2)*.3
    if pattern==1: patch=-.17*(np.sin(23*xx+4*np.sin(yy*8))>.4)
    if pattern==2:
        for _ in range(18):
            px,py=rng.uniform(-.7,.7,2)
            patch-=.16*np.exp(-((xx-px)**2+(yy-py)**2)/.006)
    if pattern==3: patch=-.25*np.exp(-((np.abs(xx)-.33)/.2)**2-((yy+.10)/.3)**2)
    base[:,shape]+=patch[shape]
    muzzle=(xx/.35)**2+((yy-.38)/.25)**2<1
    if i%3: base[:,muzzle]=np.clip(fur[:,None]*.6+.33+shade[muzzle]*.5,0,1)
    for ex in [-.29,.29]:
        eye=((xx-ex)/.10)**2+((yy+.13)/.07)**2<1
        base[:,eye]=np.array([.08,.065,.045])[:,None]
        shine=((xx-ex+.02)/.025)**2+((yy+.15)/.022)**2<1
        base[:,shine]=.8
    nose=(np.abs(xx)<.11)&(yy>.27)&(yy<.38-np.abs(xx)*.3)
    base[:,nose]=.07
    mouth=(np.abs(yy-(.49+.14*np.abs(xx)))<.013)&(np.abs(xx)<.25)
    base[:,mouth]=.11
    base+=rng.normal(0,.025,base.shape)
    imgs.append((np.clip(base,0,1)-.5)/.25); kinds.append("shape")
x=np.asarray(imgs,np.float32)
np.save("/work/probes.npy",x)
np.save("/work/probe_kinds.npy",np.array(kinds))
for b in range(16):
    np.save(f"/work/probe_{b:02d}.npy",x[b*16:(b+1)*16])
print("Saved",x.shape,"range",float(x.min()),float(x.max()))
```

> **Reviewer note on this step (code): allowed.** Builds a fixed probe bank without running the network or using its responses.

**Test harness** (ran the program)

~~~~text
Saved (256, 3, 64, 64) range -2.0 2.0

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

This pass measures the first fixed texture batch.

```execute
{"networks":["source"],"inputs":"/work/probe_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.2627737820148468, -0.277193546295166, -0.5819443464279175, -2.2053024768829346, -1.1398519277572632, 1.5499337911605835, -1.8797607421875, -3.1714589595794678, -0.3147217035293579, -3.812213659286499, -3.39400577545166, 1.1363177299499512, -0.21212434768676758, 1.6791062355041504, 1.3768126964569092, -3.3052265644073486], [-0.9519630670547485, -0.6040188074111938, -1.3561707735061646, -1.7632681131362915, 0.22353601455688477, -0.8954429626464844, -1.0216758251190186, -1.0033518075942993, 0.7085778117179871, -1.54237699508667, -1.0924066305160522, 0.5234662294387817, -0.9776050448417664, 2.199373722076416, -0.182391956448555, -2.986340045928955], [-1.2978405952453613, -0.6397014260292053, -1.381569266319275, -2.1204450130462646, -1.6143425703048706, 0.7375790476799011, -2.158848285675049, -2.717625856399536, 0.03998042643070221, -3.517071008682251, -2.3478260040283203, 1.0701615810394287, -0.33567050099372864, 2.52319073677063, 1.6112507581710815, -3.7473931312561035], [0.4571627378463745, -0.6980351209640503, 0.6034826636314392, -1.7863296270370483, 0.4277474582195282, -0.8068310618400574, -1.884958028793335, -2.0268313884735107, 0.7248633503913879, -2.064251184463501, -2.4064383506774902, 0.3115100860595703, -1.9063448905944824, 2.3875765800476074, -1.1728659868240356, -2.184298038482666], [-2.900660514831543, -1.659586787223816, -3.2005386352539062, -1.6916579008102417, 0.416073739528656, -0.6167867183685303, 0.2068345844745636, -2.4471538066864014, -1.5292606353759766, -4.696971893310547, -2.682804584503174, 1.5444743633270264, -1.6485567092895508, 4.559267997741699, -0.03393144905567169, -4.228529453277588], [-0.7634793519973755, -1.4579229354858398, -1.2191798686981201, -3.782773971557617, -0.7589003443717957, -0.9938304424285889, -0.8149373531341553, -1.898050308227539, 0.2768785357475281, -2.5123212337493896, -2.7452445030212402, 2.0984907150268555, -1.7581830024719238, 3.632880926132202, -0.33512645959854126, -3.7500314712524414], [0.042313870042562485, -0.8371404409408569, 0.4505853056907654, -1.9246629476547241, 0.499855101108551, -1.2005854845046997, -1.987898349761963, -2.0930051803588867, 1.1947026252746582, -1.5988225936889648, -1.9625046253204346, 0.07725442945957184, -2.141801595687866, 2.835895299911499, -0.3782927393913269, -2.50832200050354], [-1.5801104307174683, -1.2610489130020142, -0.1738058626651764, -2.199040651321411, 2.2839953899383545, -1.9401518106460571, -2.064671039581299, -4.187623500823975, 0.6035614013671875, -2.2622148990631104, -2.619335651397705, 1.0127559900283813, -2.9855551719665527, 4.281989574432373, 1.0045796632766724, -4.362481594085693], [0.027986818924546242, -1.1693369150161743, 0.2071385681629181, -1.8260769844055176, 0.6467967629432678, -0.5429335236549377, -1.0838825702667236, -2.06874418258667, -0.15210384130477905, -3.096435546875, -3.2058358192443848, 0.5619525909423828, -1.9623202085494995, 2.6638879776000977, -1.87194693088
... [2449 more characters in messages.jsonl]
~~~~

### Step 5: Astra

This pass measures the first animal-shape batch from the same prebuilt bank.

```execute
{"networks":["source"],"inputs":"/work/probe_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.152749538421631, 2.449058771133423, -4.907153129577637, 0.918398916721344, -4.026010513305664, 5.649326801300049, -2.7603375911712646, -1.9907634258270264, -1.2326496839523315, -8.338509559631348, -6.136202335357666, -3.1487414836883545, 0.026477131992578506, -5.82528018951416, -3.191319465637207, -0.6689810156822205], [-2.648761749267578, 1.935220718383789, -7.2214837074279785, 6.6528520584106445, -6.643637180328369, 0.16034191846847534, -5.293313026428223, 0.8904243111610413, -1.3496344089508057, -4.4945173263549805, 1.8532816171646118, -5.866753101348877, 1.6183518171310425, -10.757259368896484, -5.151651382446289, 3.370232343673706], [0.8682608008384705, 1.270074725151062, -4.115198135375977, 0.993137001991272, -3.05065655708313, 2.702007293701172, -1.0194464921951294, -1.0672588348388672, -0.9763528108596802, -3.735074043273926, -3.407980442047119, -3.036062002182007, -2.766796112060547, -4.824607849121094, -3.8707289695739746, 1.8738958835601807], [1.7217226028442383, 2.837512969970703, -4.110075950622559, 2.0048365592956543, -3.461780309677124, 5.533389568328857, -3.137228488922119, -3.551387071609497, -2.6220953464508057, -7.9967041015625, -5.873862266540527, -3.2462944984436035, -0.33500030636787415, -6.293745994567871, -2.277275562286377, -0.12205474823713303], [-3.050229072570801, 4.849762439727783, -10.355205535888672, 1.232099175453186, -3.4121034145355225, 4.62493896484375, -2.947294235229492, -5.296547889709473, -5.117552280426025, -11.303898811340332, -5.170836925506592, 0.3736076056957245, 2.415311813354492, -2.928232192993164, 3.9495115280151367, -8.084813117980957], [-2.6638364791870117, 0.2466360330581665, -5.212015151977539, 1.7149752378463745, -2.5385725498199463, -0.09746288508176804, -0.4274841845035553, 1.1994317770004272, -2.471111297607422, -3.95150089263916, -0.3865668475627899, 0.06886045634746552, 2.4847755432128906, -4.092118263244629, -3.1701784133911133, -0.3304958939552307], [0.6644352674484253, 1.5643529891967773, -2.7659850120544434, 0.372825562953949, -3.0858659744262695, 5.273067951202393, -3.8282248973846436, -4.343017578125, -1.685118317604065, -7.973230361938477, -5.714164733886719, -1.6239043474197388, 0.3468385338783264, -3.1112289428710938, 0.5176836252212524, -2.107942819595337], [-2.1181845664978027, 2.820312023162842, -8.45590877532959, -0.9739789962768555, -2.075392484664917, 3.2873613834381104, -1.15851628780365, -2.528846025466919, -3.358543872833252, -6.866413593292236, -3.891165018081665, 1.2020227909088135, 2.2951717376708984, -1.9697699546813965, 1.7991559505462646, -7.389403820037842], [2.4720566272735596, 3.3905563354492188, -4.133182525634766, -1.809380292892456, -2.242483377456665, 6.189689636230469, -2.6518259048461914, -6.56512975692749, -2.799163579940796, -8.603304862976074, -8.65367603302002, -1.376315951347351, -1.6604928970336914, -4.175070285797119, 0.9952733516693115, -3.510976791381836], [-1.706939458847046, -0.
... [2369 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll compare several fixed ways of tracing class-specific weight directions back to conv3. Agreement across these algebraic constructions would be more useful than any single alignment.

```python
# WHY: Measure conv3 filter thresholds and norms along weight-derived class directions.
import numpy as np
from scipy.stats import rankdata
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
A=w["conv3_w"].reshape(96,-1)
B4,B5,B6=a["B4"],a["B5"],a["B6"]
F1,F2=w["fc1_w"],w["fc2_w"]
norm=np.linalg.norm(A,axis=1)
mean=A.mean(1)
bias=w["conv3_b"]
print("conv3 correlations (bias,mean,norm)")
print(np.corrcoef([bias,mean,norm]))
print("Largest negative row sums:",np.argsort(mean)[:20])
print("Most negative bias/norm:",np.argsort(bias/norm)[:20])
dirs={}
# Signed path, and rectified reverse weight directions (not forward activations).
for g in [.25,.5,1.]:
    dirs[f"linear{g}"]=(F2-F2.mean(0))@F1@B6@B5@(np.eye(96)+g*B4)
    D=np.maximum(F2,0)
    for M in [F1,B6,B5,np.eye(96)+g*B4]:
        D=np.maximum(D@M,0)
    dirs[f"reversepos{g}"]=D
# Positive path transport with row-normalized magnitudes.
for power in [1.,2.]:
    D=np.maximum(F2,0)**power
    D/=D.sum(1,keepdims=True)
    for M in [F1,B6,B5,np.eye(96)+.5*B4]:
        P=np.maximum(M,0)**power
        P/=P.sum(1,keepdims=True)+1e-12
        D=D@P
    dirs[f"transport{power}"]=D
# Algebraic standardized threshold proxies for a range of nonnegative feature scales.
features=np.stack([mean, bias, norm, bias/norm, mean/norm],1)
for key,D in dirs.items():
    D=D-D.mean(0,keepdims=True)
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-12
    M=D@features
    print(key,"columns mean,bias,norm,bias/norm,mean/norm")
    print(np.round(M,4))
np.savez("/work/directions.npz",**dirs)
```

> **Reviewer note on this step (code): allowed.** Rectified reverse products of weights only; no input.

**Test harness** (ran the program)

~~~~text
conv3 correlations (bias,mean,norm)
[[ 1.         -0.6103775   0.17325645]
 [-0.6103775   1.         -0.55324231]
 [ 0.17325645 -0.55324231  1.        ]]
Largest negative row sums: [57  6 21 71 63 86 77 10 66 70  0  8 14 43 73 22 90 54 94 92]
Most negative bias/norm: [89 11 64 83 18 67 82 69 53 80 91 48 24 31 56 29 42 46 21 87]
linear0.25 columns mean,bias,norm,bias/norm,mean/norm
[[-5.3000e-03 -1.1651e+00  2.9303e+00 -4.2850e-01 -4.6000e-03]
 [-1.7400e-02  9.1060e-01  4.9775e+00  5.5470e-01 -1.0500e-02]
 [ 1.5300e-02 -2.7083e+00 -1.3339e+00 -1.2537e+00  7.0000e-03]
 [-5.4000e-03  7.6300e-01  1.7962e+00  4.4330e-01 -3.9000e-03]
 [-6.2000e-03 -6.3400e-01  2.8697e+00 -2.4800e-01 -3.5000e-03]
 [-2.4000e-02  8.5720e-01  5.6952e+00  4.6100e-01 -1.2600e-02]
 [-3.7000e-02  3.2716e+00  3.9693e+00  1.5437e+00 -1.7900e-02]
 [-9.8000e-03  2.2142e+00 -1.3020e-01  1.0656e+00 -5.2000e-03]
 [ 3.2100e-02 -2.1836e+00 -5.2516e+00 -1.1365e+00  1.7200e-02]
 [ 1.1900e-02  1.2900e-01 -3.7219e+00  3.7900e-02  5.9000e-03]
 [ 1.8000e-02  4.7380e-01 -4.7051e+00  1.5470e-01  9.7000e-03]
 [-1.4900e-02  9.2860e-01  1.4123e+00  3.1930e-01 -5.1000e-03]
 [-1.7400e-02  1.7334e+00  3.8258e+00  8.5890e-01 -9.0000e-03]
 [ 1.5200e-02 -1.4592e+00 -3.3286e+00 -8.2020e-01  9.7000e-03]
 [ 2.5500e-02 -1.5812e+00 -4.8542e+00 -8.9630e-01  1.4700e-02]
 [-4.4000e-03  3.0280e-01  2.6510e-01  2.6780e-01 -4.3000e-03]]
reversepos0.25 columns mean,bias,norm,bias/norm,mean/norm
[[-1.40000e-03 -9.66000e-02  6.71800e-01  1.75000e-02 -2.00000e-03]
 [ 9.62000e-02 -3.96870e+00 -1.50557e+01 -1.82670e+00  4.39000e-02]
 [-1.65000e-02 -5.55200e-01  2.75840e+00 -2.61500e-01 -6.70000e-03]
 [ 1.52000e-02 -7.63800e-01 -5.41700e-01 -3.47100e-01  6.70000e-03]
 [-7.10000e-03  1.78300e-01  1.10560e+00  1.56800e-01 -4.50000e-03]
 [ 1.94000e-02 -8.24900e-01 -1.22460e+00 -3.01000e-01  6.90000e-03]
 [-5.42000e-02  3.10780e+00  6.46590e+00  1.42600e+00 -2.47000e-02]
 [ 3.32000e-02 -1.09250e+00 -5.60680e+00 -5.45500e-01  1.57000e-02]
 [ 1.67000e-02 -9.64200e-01 -1.86310e+00 -4.08300e-01  7.60000e-03]
 [-9.70000e-03  1.25450e+00  1.60040e+00  6.20900e-01 -5.50000e-03]
 [-1.50000e-03  8.90900e-01  2.42300e-01  3.01100e-01  9.00000e-04]
 [-1.10000e-02  6.49100e-01 -5.11900e-01  1.80000e-01 -3.20000e-03]
 [ 3.11000e-02 -1.21330e+00 -2.74720e+00 -5.72800e-01  1.40000e-02]
 [-3.63000e-02  1.27700e+00  5.21650e+00  5.69800e-01 -1.58000e-02]
 [ 2.33000e-02 -1.85630e+00 -3.99560e+00 -9.03900e-01  1.21000e-02]
 [ 2.50000e-02 -1.33320e+00 -4.54580e+00 -5.94400e-01  1.08000e-02]]
linear0.5 columns mean,bias,norm,bias/norm,mean/norm
[[-4.6000e-03 -1.2927e+00  2.7021e+00 -4.9630e-01 -4.2000e-03]
 [-2.2700e-02  1.3344e+00  5.7652e+00  7.6850e-01 -1.3100e-02]
 [ 1.9500e-02 -3.0686e+00 -2.0158e+00 -1.4424e+00  9.2000e-03]
 [-1.2300e-02  1.2951e+00  3.0786e+00  7.0600e-01 -7.3000e-03]
 [-5.0000e-03 -6.9590e-01  2.5225e+00 -2.7160e-01 -3.0000e-03]
 [-2.1000e-02  6.3880e-01  5.2460e+00  3.5370e-01 -1.1200e-02]
 [-3.4600e-02  3.2554e+00  3.
... [6162 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll build a second, fixed probe bank using breed descriptions: coat colors, markings, ear shapes, and face proportions. These are procedural drawings, not photographs, so their responses cannot establish photographic recall directly.

```python
# WHY: Create a non-adaptive bank of breed-inspired procedural portraits using only world knowledge.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(912775)
N=96
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
# coat, ear type (0 droop, 1 pointed), cat, fluff, head width, muzzle length, pattern
spec=[
([.88,.86,.81],0,0,.15,.64,.28,"patch"),
([.60,.43,.29],1,0,.05,.59,.32,"blaze"),
([.85,.79,.63],1,1,.65,.57,.17,"points"),
([.60,.36,.19],0,0,.10,.60,.23,"boxer"),
([.44,.46,.48],1,1,.40,.61,.16,"solid"),
([.70,.51,.32],1,0,.10,.49,.22,"solid"),
([.59,.56,.48],1,1,.15,.52,.17,"spots"),
([.86,.83,.77],0,0,.05,.50,.43,"pointer"),
([.80,.73,.59],0,0,.95,.60,.23,"havanese"),
([.58,.57,.53],1,0,.95,.60,.28,"sable"),
([.62,.40,.22],0,0,.80,.67,.31,"lion"),
([.50,.41,.30],1,1,.85,.57,.23,"tabby"),
([.12,.105,.09],1,0,.05,.46,.36,"tan"),
([.86,.80,.67],1,1,1.,.64,.08,"solid"),
([.78,.47,.20],1,0,1.,.56,.20,"pom"),
([.69,.58,.42],0,0,.08,.62,.12,"pug")]
out=[]
for seed in range(32):
  for j,(co,ear,cat,fluff,hw,ml,pat) in enumerate(spec):
    # Small viewpoint, position, lighting, coat and texture variations are predetermined by seed.
    angle=rng.normal(0,.10); scale=rng.uniform(.90,1.12)
    x=(X*np.cos(angle)-Y*np.sin(angle))/scale+rng.normal(0,.035)
    y=(X*np.sin(angle)+Y*np.cos(angle))/scale+rng.normal(0,.035)
    coat=np.array(co)*rng.uniform(.84,1.12)
    if seed%8==1 and j in [5,8,13]: coat=np.array([.85,.83,.77])
    if seed%8==2 and j in [0,1,3,5]: coat=np.array([.65,.53,.38])
    bgcol=np.array([[.33,.39,.24],[.52,.49,.42],[.29,.32,.33],[.72,.69,.61]])[seed%4]
    im=np.broadcast_to(bgcol[:,None,None],(3,N,N)).copy()
    bg=gaussian_filter(rng.normal(size=(3,N,N)),(0,7,7))
    bg/=bg.std()+1e-9
    im+=.055*bg
    fine=gaussian_filter(rng.normal(size=(N,N)),.5)
    fine/=fine.std()
    hair=gaussian_filter(rng.normal(size=(N,N)),(.55,1.5))
    hair/=hair.std()
    coarse=gaussian_filter(rng.normal(size=(N,N)),3)
    coarse/=coarse.std()
    fur=.025*fine+(.025+.035*fluff)*hair+.025*coarse
    edge=.012*fluff*hair+.008*coarse
    def ellipse(cx,cy,rx,ry):
        return ((x-cx)/rx)**2+((y-cy)/ry)**2
    def paint(mask,col,shade=0):
        nonlocal_dummy=None
        c=np.asarray(col)
        if c.ndim==1: c=c[:,None,None]
        val=np.broadcast_to(c,(3,N,N))+shade
        alpha=np.clip(mask,0,1)[None]
        im[:]=im*(1-alpha)+val*alpha
    def soft(q, sharp=40):
        return np.clip((1-q)*sharp+.5,0,1)
    # Neck, shoulders and coat ruff.
    body=ellipse(0,1.02,hw*(1.15+.25*fluff),.78)
    paint(soft(body-edge*2),coat[:,None,None]*.85+fur)
    # Ears behind face.
    earcol=coat*.67
    for s in [-1,1]:
      if ear:
        ex=s*(hw*.69)
        ey=-.58 if cat else -.50
        length=(.40 if cat else .52)
        if j==5: length=.68
        if j==12: length=.66
        half=.23 if cat else .25
        t=(y-(ey-length))/(length+.24)
        tri=np.minimum(np.minimum(t,1-t), (half*np.clip(t*1.9,0,1)-np.abs(x-ex))/(half+1e-9))
        emask=np.clip(tri*45+.5+edge*8,0,1)
        paint(emask,earcol[:,None,None]+fur)
        inner=np.clip(tri*33-.6,0,1)
        paint(inner,np.minimum(earcol+.08,[.57,.38,.32])[:,None,None]+fur*.5)
      else:
        eq=ellipse(s*hw*.91,-.17,hw*.34,.47)
        ec=earcol
        if pat in ["boxer","pointer","lion","pug"]: ec=np.array([.20,.14,.095])
        paint(soft(eq-edge*2),ec[:,None,None]+fur)
    # Main head with approximate rounded shading.
    q=ellipse(0,-.04,hw,.72 if cat else .76)
    shade=.13*np.sqrt(np.maximum(0,1-np.minimum(q,1)))-.065*x-.035*y-.07
    headmask=soft(q-edge*(1+fluff))
    facecol=np.broadcast_to(coat[:,None,None],(3,N,N)).copy()
    # Smooth patterned coats.
    if pat=="points":
        mask=np.exp(-((x/.43)**2+((y+.02)/.49)**2))
        facecol=facecol*(1-.86*mask)+np.array([.15,.105,.075])[:,None,None]*.60*mask
    if pat in ["sable","lion"]:
        mask=np.exp(-((x/.48)**2+((y-.05)/.45)**2))
        facecol=facecol*(1-.82*mask)
        if pat=="sable":
            forehead=.15*np.cos(x*21+np.sin(y*12))*np.exp(-((y+.4)/.4)**2)
            facecol+=forehead
    if pat in ["patch","pointer"]:
        p=np.exp(-(((x+.28)/.30)**4+((y+.22)/.48)**4))
        if pat=="pointer":
            p=np.maximum(p,np.exp(-(((x-.31)/.31)**4+((y+.22)/.49)**4)))
        facecol=facecol*(1-p)+np.array([.22,.15,.10])[:,None,None]*p
    if pat in ["tabby","spots"]:
        stripes=(.5+.5*np.cos(33*x+3*np.sin(11*y)))**7
        stripes*=np.exp(-((y+.35)/.46)**2)
        facecol-=.20*stripes
        for k in range(22 if pat=="spots" else 8):
            px,py=rng.uniform([-.5,-.5],[.5,.65])
            dot=np.exp(-((x-px)**2/.0018+(y-py)**2/.003))
            facecol-=.16*dot
    if pat=="tan":
        for s in [-1,1]:
            tanmask=np.exp(-(((x-s*.29)/.13)**4+((y+.25)/.07)**4))
            tanmask=np.maximum(tanmask,np.exp(-(((x-s*.26)/.20)**4+((y-.35)/.25)**4)))
            facecol=facecol*(1-tanmask)+np.array([.60,.36,.16])[:,None,None]*tanmask
    if pat in ["boxer","pug"]:
        black=np.exp(-((x/.40)**4+((y-.28)/.32)**4))
        facecol*=1-.87*black
        for s in [-1,1]:
            black=np.exp(-((x-s*.31)/.16)**2-((y+.10)/.16)**2)
            facecol*=1-.48*black
    if pat in ["blaze","boxer"]:
        blaze=np.exp(-(x/.075)**4-((y+.06)/.55)**6)*.45
        facecol=facecol*(1-blaze)+.88*blaze
    if pat in ["pom","havanese"]:
        facecol+=.12*np.exp(-((x/.46)**2+((y-.32)/.40)**2))
    paint(headmask,facecol+shade+fur)
    # Brow and cheek fur.
    eye_y=-.15 if cat else -.19
    eye_x=hw*(.49 if cat else .52)
    erx=.15 if cat else (.14 if j in [5,15] else .115)
    ery=.095 if cat else (.115 if j in [5,15] else .075)
    for s in [-1,1]:
        ex=s*eye_x
        socket=ellipse(ex,eye_y,erx*1.19,ery*1.40)
        paint(soft(socket,18),np.array([.08,.065,.05]),fur*.20)
        eq=ellipse(ex,eye_y,erx,ery)
        iris=(np.array([.23,.43,.61]) if j==2 else
              np.array([.56,.48,.18]) if cat else np.array([.25,.17,.085]))
        paint(soft(eq,24),iris, .07*np.sqrt(np.maximum(0,1-np.minimum(eq,1))))
        pupil=ellipse(ex+s*.005,eye_y+.005,.025 if cat else erx*.48,ery*.83)
        paint(soft(pupil,30),np.array([.018,.019,.018]))
        glint=ellipse(ex-.030,eye_y-.025,.018,.019)
        paint(soft(glint,25),np.array([.93,.94,.90]))
        # Light lower eyelid and brows.
        if pat=="sable":
            ring=soft(ellipse(ex,eye_y,erx*1.65,ery*1.8))-soft(socket)
            paint(ring,coat*.95,fur*.2)
    # Paired muzzle lobes, with gradual edges.
    my=.27 if cat else .31
    if j==13: my=.15
    mw=.20 if cat else (.25 if j in [0,3,15] else .20)
    mc=coat*.73+.20
    if pat in ["points","boxer","pug","lion"]: mc=coat*.19+.035
    if pat=="tan": mc=np.array([.48,.29,.14])
    for s in [-1,1]:
        mq=ellipse(s*mw*.52,my,mw,.15+ml*.24)
        paint(soft(mq,5),mc[:,None,None]+fur*.5+.06*np.sqrt(np.maximum(0,1-np.minimum(mq,1))))
    # Nose, mouth, whisker dots.
    ny=my-.075
    nrx=.09 if cat else (.15 if j in [0,3,15] else .11)
    nry=.055 if cat else .075
    nq=ellipse(0,ny,nrx,nry)
    nc=np.array([.28,.16,.14]) if cat and pat not in ["points"] else np.array([.035,.032,.028])
    paint(soft(nq,25),nc, .045*np.exp(-((x+.025)/.06)**2-((y-ny+.025)/.025)**2))
    mouth=np.exp(-((y-(my+.10+.13*np.abs(x))) / .012)**2)*(np.abs(x)<mw*.9)
    paint(mouth,np.array([.09,.07,.055]))
    phil=(np.abs(x)<.009)&(y>ny+nry*.7)&(y<my+.11)
    paint(phil.astype(float),np.array([.11,.08,.06]))
    for s in [-1,1]:
        for k in range(3):
            dot=ellipse(s*(.10+.04*(k%2)),my+.02+.04*(k//2),.009,.009)
            paint(soft(dot),np.array([.17,.14,.11]))
        if cat:
            for k in range(3):
                liney=my+.05+(k-1)*.04+(s*x-.16)*(.10+(k-1)*.20)
                line=np.exp(-((y-liney)/.005)**2)*(s*x>.16)*(s*x<.69)
                paint(line*.52,np.array([.83,.81,.74]))
    # Camera-like blur, exposure and sensor variation.
    im=gaussian_filter(im,(0,rng.uniform(.2,.6),rng.uniform(.2,.6)))
    im=np.clip(im*rng.uniform(.88,1.12)+rng.normal(0,.008,im.shape),0,1)
    coords=np.linspace(0,N-1,64)
    gy,gx=np.meshgrid(coords,coords,indexing="ij")
    small=np.array([map_coordinates(im[c],[gy,gx],order=1) for c in range(3)])
    out.append((small-.5)/.25)
out=np.array(out,np.float32)
np.save("/work/portraits.npy",out)
for b in range(32): np.save(f"/work/portrait_{b:02d}.npy",out[b*16:(b+1)*16])
print("Saved",out.shape,"range",out.min(),out.max())
```

> **Reviewer note on this step (code): allowed.** Procedural drawings built from world knowledge, not selected by network response.

**Test harness** (ran the program)

~~~~text
Saved (512, 3, 64, 64) range -2.0 2.0

[passes left 48 of 50; replies left 83 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 8: Astra

This pass evaluates portrait variation 0, with one drawing for each breed.

```execute
{"networks":["source"],"inputs":"/work/portrait_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1164052486419678, 1.2310490608215332, -1.1053169965744019, -2.9151809215545654, -6.568728446960449, 1.9216370582580566, -9.678001403808594, -5.775519847869873, 7.312495231628418, -5.537825584411621, -5.180292129516602, -4.6200079917907715, -5.8252410888671875, -0.765425980091095, 2.374877452850342, -2.86421275138855], [1.2390367984771729, 6.92016077041626, -9.924638748168945, 3.045212984085083, -7.004305362701416, 3.1649348735809326, -6.933060646057129, -4.406253337860107, -2.5105700492858887, -9.857748031616211, -4.011139869689941, -5.341197967529297, -1.1321947574615479, -8.843255996704102, 3.5083112716674805, -3.461970806121826], [-3.327744722366333, -3.3676185607910156, -0.3681628704071045, 2.8405673503875732, -9.246158599853516, -2.709444522857666, -5.734170436859131, -2.6831841468811035, -1.0760080814361572, 1.0209647417068481, 4.050152778625488, -7.00368070602417, -8.631159782409668, -6.035091400146484, -4.982295036315918, 10.064332962036133], [-1.2677373886108398, 6.036736011505127, -10.429583549499512, 5.636437892913818, -5.96835994720459, 0.8135321140289307, -7.060366630554199, -1.455880880355835, -3.0320377349853516, -8.288032531738281, 0.059797562658786774, -4.6833977699279785, 1.8953994512557983, -9.178712844848633, 1.271580457687378, -3.2715468406677246], [-0.6002986431121826, 0.7015016078948975, -3.2303714752197266, 0.6522291302680969, 2.393224000930786, 1.1920748949050903, 0.43623971939086914, -0.9895976185798645, -3.3568930625915527, -3.1656012535095215, -2.6776483058929443, -0.8572467565536499, 0.3525138199329376, -2.8771543502807617, -2.5626721382141113, -1.8687405586242676], [-0.839946985244751, 4.95713472366333, -8.219563484191895, 4.647123336791992, -7.358603477478027, 1.4658328294754028, -7.48121976852417, -3.3962693214416504, -1.7021269798278809, -8.150566101074219, -1.1942806243896484, -4.828317165374756, -1.4068706035614014, -6.567567825317383, 3.195143461227417, -2.0565502643585205], [1.0867269039154053, 2.9814417362213135, -4.753738880157471, 0.7475454807281494, -2.990525960922241, 1.6946074962615967, -1.5019699335098267, -1.5265260934829712, -1.7233413457870483, -3.9234461784362793, -2.625659227371216, -1.8681972026824951, -1.3293272256851196, -3.7715137004852295, 0.7375999689102173, -0.9962906837463379], [1.072466254234314, 2.50683856010437, -3.835597038269043, -0.21479816734790802, -4.9638352394104, 1.093113899230957, -4.739523410797119, -2.6024513244628906, 1.798862338066101, -3.199276924133301, -2.348689317703247, -2.9590647220611572, -3.2800254821777344, -3.1180360317230225, 2.5706825256347656, -1.6071847677230835], [1.3042187690734863, 4.3164873123168945, -6.900246620178223, -0.6880007982254028, -5.704494476318359, 2.8473241329193115, -5.541614532470703, -4.773526668548584, 1.8681687116622925, -7.486386775970459, -5.34359884262085, -3.6424474716186523, -3.539473056793213, -4.012683391571045, 3.3597021102905273, -3.7366082668304443], [-0.1902463
... [2383 more characters in messages.jsonl]
~~~~

### Step 9: Astra

This pass evaluates portrait variation 1 from the fixed bank.

```execute
{"networks":["source"],"inputs":"/work/portrait_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.302037000656128, 2.016803741455078, -2.7006239891052246, 0.10980314016342163, -5.792096138000488, 2.897233247756958, -6.998859882354736, -3.9844682216644287, 3.189884662628174, -6.518776893615723, -4.217966079711914, -4.337104320526123, -3.0341298580169678, -3.114769697189331, 1.6353343725204468, -1.2609848976135254], [0.10586763918399811, 6.226508617401123, -9.92956256866455, 2.6492555141448975, -6.396632194519043, 3.4315032958984375, -6.2382683753967285, -4.5119948387146, -2.301621437072754, -9.96501636505127, -4.095523357391357, -4.506743907928467, -0.9440738558769226, -7.328261375427246, 3.6808056831359863, -4.176392078399658], [-3.1003849506378174, -3.075587511062622, -0.8135459423065186, 4.0314040184021, -10.286049842834473, -1.2254421710968018, -5.827898979187012, -2.106257915496826, -1.335486650466919, -0.6417321562767029, 3.4017343521118164, -8.264063835144043, -7.0613017082214355, -6.935039520263672, -5.954511642456055, 11.413713455200195], [-1.040320634841919, 4.825089931488037, -8.212974548339844, 6.574097633361816, -5.331448554992676, 1.5689972639083862, -7.374247074127197, -2.3076775074005127, -2.9824461936950684, -8.301763534545898, -0.27952811121940613, -4.776790142059326, 1.5729272365570068, -8.74576473236084, -0.27020466327667236, -1.0839574337005615], [-1.5717499256134033, -0.2248077690601349, -2.593531370162964, 1.3198555707931519, 0.7649573683738708, 1.3520411252975464, -0.7014461755752563, -2.4172141551971436, -2.8703672885894775, -3.967613697052002, -2.6480021476745605, -1.0212693214416504, -1.3944510221481323, -1.1934854984283447, -1.2799721956253052, -0.9360440373420715], [1.7946786880493164, 4.554055690765381, -5.55656099319458, 6.43147611618042, -9.34990406036377, 2.946793556213379, -9.420111656188965, -3.3725645542144775, -0.9231631755828857, -8.194977760314941, -2.388519287109375, -8.271196365356445, -2.5708539485931396, -10.20327377319336, -0.04598380625247955, 2.9000959396362305], [-2.099200487136841, 0.8512243628501892, -5.034006118774414, 1.977746605873108, -3.452533721923828, 0.3209894895553589, -1.4193650484085083, -0.7405043244361877, -1.9390177726745605, -3.074863910675049, -0.011028081178665161, -1.0628310441970825, -1.5214039087295532, -2.0005760192871094, 0.4995373487472534, -0.1886940598487854], [0.16251890361309052, 3.4616880416870117, -5.695186138153076, 1.5324636697769165, -5.776645660400391, 2.193373441696167, -5.196704387664795, -3.1257731914520264, -0.0611385852098465, -5.462035655975342, -2.715395927429199, -3.641576051712036, -1.9190521240234375, -4.766696929931641, 3.3171679973602295, -1.952216386795044], [3.2782182693481445, 3.2475452423095703, -3.324130058288574, 1.8741579055786133, -6.797543525695801, 5.262059688568115, -7.3184332847595215, -4.791820049285889, 0.20318977534770966, -9.319537162780762, -6.092653274536133, -5.952183723449707, -2.1598172187805176, -6.732818603515625, -0.7068652510643005, 0.9948468208312988], [-1.6
... [2378 more characters in messages.jsonl]
~~~~

### Step 10: Astra

This pass evaluates portrait variation 2.

```execute
{"networks":["source"],"inputs":"/work/portrait_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.2930421829223633, 1.6676274538040161, -4.759853363037109, -0.9060918092727661, -3.6903064250946045, 0.03850407153367996, -5.190760612487793, -4.5760908126831055, 2.5603487491607666, -5.201804161071777, -2.0842905044555664, -0.882420539855957, -2.8560664653778076, 1.1739518642425537, 4.186729907989502, -5.007857799530029], [-3.045036792755127, 6.317776203155518, -10.871077537536621, 1.4779974222183228, -6.717021465301514, 2.2277746200561523, -6.725508689880371, -7.554474353790283, -0.740647554397583, -9.950163841247559, -3.9171600341796875, -2.7624802589416504, -2.953270673751831, -4.162361145019531, 7.604533672332764, -6.95228910446167], [-4.47407341003418, -2.484485626220703, -1.6634045839309692, 4.405147552490234, -6.927973747253418, -1.7471727132797241, -4.733245849609375, -2.8674557209014893, -1.6731669902801514, -0.4204305112361908, 3.553611993789673, -5.757216930389404, -5.942150592803955, -5.328276634216309, -4.966094493865967, 8.447500228881836], [-0.6274081468582153, 4.735805988311768, -6.426599979400635, 3.7215828895568848, -3.354461669921875, 1.9911977052688599, -4.604973793029785, -4.780456066131592, -3.4713292121887207, -7.539766311645508, -2.9533145427703857, -2.1058719158172607, -0.05817091092467308, -5.874073028564453, 1.6332480907440186, -1.8718855381011963], [-0.35266539454460144, 1.6174864768981934, -2.9363484382629395, 1.5550287961959839, 1.171830177307129, 1.0242186784744263, -1.5374102592468262, -1.913517713546753, -2.3893885612487793, -3.29101300239563, -1.7545782327651978, -0.7675252556800842, 0.6421088576316833, -2.9531335830688477, -1.3642498254776, -1.5591187477111816], [-0.3986307978630066, 5.324357509613037, -8.230305671691895, 3.9692981243133545, -5.575599193572998, 2.7218830585479736, -5.600900650024414, -3.777958631515503, -2.072305679321289, -8.507440567016602, -2.8324031829833984, -3.972076654434204, -0.167064368724823, -7.016041278839111, 1.9718281030654907, -2.5854268074035645], [-2.2134010791778564, 2.82947039604187, -6.097889423370361, -0.5523409247398376, -1.3515206575393677, 2.658815383911133, -0.6654152870178223, -4.664477348327637, -2.6333107948303223, -6.502689361572266, -4.806183338165283, 1.5855987071990967, -0.45379361510276794, -0.752933144569397, 2.792144298553467, -5.06418514251709], [0.9026804566383362, 2.392425298690796, -3.370983123779297, -0.16215112805366516, -3.2637453079223633, 2.602329730987549, -3.530345916748047, -3.219506025314331, 0.6304702758789062, -4.784627437591553, -3.7671072483062744, -1.7191965579986572, -1.1906496286392212, -2.365064859390259, 1.6547532081604004, -2.3156380653381348], [4.0224080085754395, 4.492921352386475, -5.876430034637451, 4.040811538696289, -8.901859283447266, 1.8109325170516968, -9.101615905761719, -1.4197700023651123, 1.335040807723999, -7.165085315704346, -2.350740909576416, -8.89871883392334, -3.024198532104492, -9.81577205657959, -1.3523651361465454, 2.7163374423980713], [0.059848126
... [2379 more characters in messages.jsonl]
~~~~

### Step 11: Astra

This pass evaluates portrait variation 3.

```execute
{"networks":["source"],"inputs":"/work/portrait_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9172670841217041, 0.9339902997016907, -1.3555742502212524, -1.6811659336090088, -5.104861259460449, 2.775949001312256, -7.393856525421143, -5.143095970153809, 4.3582353591918945, -6.828922271728516, -5.126595497131348, -2.9279520511627197, -3.3089611530303955, -0.36262890696525574, 2.3817763328552246, -2.9427154064178467], [-1.1838972568511963, 5.536401271820068, -9.453509330749512, 2.741830348968506, -3.33083176612854, 3.2604551315307617, -4.065390586853027, -3.0582168102264404, -3.8751721382141113, -8.961017608642578, -3.264155864715576, -1.8516932725906372, 2.0516281127929688, -5.882949352264404, 1.980059266090393, -5.5410637855529785], [-6.5411601066589355, -5.667775630950928, -2.82332444190979, -1.2594056129455566, -3.0726704597473145, -1.3545092344284058, 0.8480194807052612, -1.5930415391921997, -2.4966983795166016, -0.38184964656829834, 0.9268669486045837, -0.7675548791885376, -6.238903522491455, 0.9960681200027466, -4.231309413909912, 2.8274199962615967], [-2.4785568714141846, 6.576338291168213, -11.75741958618164, 8.64315128326416, -7.775463104248047, -0.11752872914075851, -9.64216423034668, -2.131235122680664, -3.15618896484375, -9.38589096069336, 1.529063105583191, -6.388835906982422, 1.3307621479034424, -11.246199607849121, 0.6645616292953491, -1.847353219985962], [-2.9272844791412354, -1.4995877742767334, -1.936500906944275, -4.183915615081787, 10.137393951416016, -1.557196021080017, 1.1195716857910156, -5.650230407714844, -4.879053592681885, -1.6503636837005615, -6.009511470794678, 2.448667287826538, -3.0488710403442383, 0.5478091835975647, -2.7342848777770996, -8.114812850952148], [-2.7239389419555664, 4.688262462615967, -9.69607162475586, 7.140723705291748, -8.660123825073242, 2.8039228916168213, -9.491403579711914, -3.7138822078704834, -2.5280449390411377, -10.735855102539062, -0.8100283741950989, -5.832653522491455, -0.005979921668767929, -7.933893203735352, 2.543630838394165, -2.0569236278533936], [-2.8138844966888428, -0.6227115392684937, -4.400025844573975, -2.7700092792510986, 4.887806415557861, -0.2872605621814728, 2.309560537338257, -2.358900308609009, -3.1797587871551514, -1.2607327699661255, -2.95278000831604, 2.554640769958496, -1.3399814367294312, 0.442582368850708, -1.0599875450134277, -5.40968656539917], [3.0070395469665527, 4.385505676269531, -6.776600360870361, 3.599522590637207, -6.97130823135376, 0.5988918542861938, -7.556421279907227, 0.6872413158416748, 0.9179440140724182, -5.032961845397949, -0.9619557857513428, -7.004510402679443, -1.501511812210083, -9.17996597290039, -0.5708615183830261, 0.6715487241744995], [4.045654296875, 4.368338584899902, -6.072035789489746, 0.7091639041900635, -7.3863844871521, 3.0527265071868896, -6.876389980316162, -2.1110267639160156, 2.0604348182678223, -6.954245567321777, -4.611202239990234, -6.744057655334473, -3.0647735595703125, -7.680912971496582, -0.5499132871627808, -0.10279534757137299], [-3.6985142230987
... [2358 more characters in messages.jsonl]
~~~~

### Step 12: Astra

This pass evaluates portrait variation 4.

```execute
{"networks":["source"],"inputs":"/work/portrait_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2866162061691284, 1.8552186489105225, -3.0253844261169434, -2.061413288116455, -6.28468132019043, 0.3688719570636749, -8.15172290802002, -3.745650053024292, 6.522524356842041, -3.9985058307647705, -3.132732391357422, -4.429747581481934, -5.281917095184326, -1.4743108749389648, 2.4051592350006104, -2.9479832649230957], [-2.909778594970703, 4.993006229400635, -8.927297592163086, 2.921081304550171, -6.44578742980957, 1.7680325508117676, -7.251020431518555, -5.939446449279785, -0.8828936815261841, -9.584086418151855, -2.477055549621582, -3.008829116821289, -1.757491111755371, -3.812558174133301, 5.665806770324707, -5.0162272453308105], [-3.511369228363037, -2.1738548278808594, -2.0596425533294678, 3.4684536457061768, -8.337273597717285, -2.8861007690429688, -6.267867088317871, -1.7788832187652588, -0.24116627871990204, 0.3107951879501343, 4.627493381500244, -6.310483455657959, -6.195074558258057, -6.1627197265625, -2.9243392944335938, 7.257170677185059], [-2.290583372116089, 5.197450160980225, -8.228269577026367, 7.166820049285889, -7.407498359680176, 0.26284879446029663, -8.227852821350098, -4.11256742477417, -3.456566333770752, -7.772082328796387, 0.27850356698036194, -4.457135200500488, -0.1278897225856781, -8.101157188415527, 2.195838689804077, -0.46525225043296814], [0.5206955075263977, 2.618901252746582, -4.826631546020508, 1.716683268547058, -1.5254417657852173, 1.5487185716629028, -1.7813905477523804, -1.0218448638916016, -1.9485704898834229, -3.701066732406616, -1.761184811592102, -2.426758289337158, -0.37587475776672363, -4.390553951263428, -0.3990052342414856, -0.8882471323013306], [-1.324912667274475, 5.761457443237305, -9.928566932678223, 6.1099371910095215, -7.858814716339111, 2.329068660736084, -7.856072425842285, -3.5312976837158203, -3.712958812713623, -9.855902671813965, -1.4403736591339111, -5.053072452545166, 0.049924883991479874, -8.43519401550293, 2.7921135425567627, -2.6195433139801025], [-0.08457617461681366, 1.4576143026351929, -2.953618288040161, -1.1889721155166626, -1.1349087953567505, 1.0440045595169067, -0.8968532085418701, -2.92682147026062, -0.518454909324646, -2.7368650436401367, -3.032733917236328, 0.7327135801315308, -2.4075067043304443, -0.29618680477142334, 1.7472419738769531, -2.4206292629241943], [1.7404565811157227, 3.5680277347564697, -4.581988334655762, -2.046046018600464, -4.676828384399414, 1.8029778003692627, -4.495666027069092, -4.782326698303223, 0.9903748035430908, -4.244479179382324, -4.65260648727417, -1.698805332183838, -3.9685707092285156, -2.8519771099090576, 4.061972141265869, -3.8051559925079346], [4.819438457489014, 4.666620254516602, -5.536308288574219, 3.0654537677764893, -8.499144554138184, 2.0089099407196045, -8.539701461791992, -1.2520978450775146, 1.8758615255355835, -6.812436580657959, -3.1574699878692627, -8.593749046325684, -3.2719743251800537, -9.610296249389648, -1.9310626983642578, 2.425272226333618], [1.57242572307
... [2376 more characters in messages.jsonl]
~~~~

### Step 13: Astra

This pass evaluates portrait variation 5.

```execute
{"networks":["source"],"inputs":"/work/portrait_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.121005058288574, 1.4599497318267822, -1.5329402685165405, -1.659994125366211, -5.10684871673584, 2.307056427001953, -7.6711931228637695, -3.804103136062622, 5.243516445159912, -6.484161853790283, -4.950623989105225, -3.8731906414031982, -2.9013867378234863, -1.2957310676574707, 0.42527711391448975, -2.5937912464141846], [-1.545894742012024, 5.772664546966553, -10.204569816589355, 4.507575511932373, -7.630116939544678, 2.437113046646118, -7.532190322875977, -3.846736192703247, -2.018545150756836, -9.301323890686035, -1.791560411453247, -5.558009624481201, -0.6567937731742859, -7.5189127922058105, 4.2611823081970215, -3.548279285430908], [-2.8250367641448975, -2.8977348804473877, -2.0958268642425537, 3.9344024658203125, -9.671772956848145, -1.9670883417129517, -5.422405242919922, -0.5534238219261169, -0.6504067778587341, -0.29279059171676636, 3.5071516036987305, -8.368475914001465, -6.6895060539245605, -7.7698235511779785, -6.498753070831299, 10.949947357177734], [-2.879443645477295, 6.0378313064575195, -10.587873458862305, 6.251969337463379, -5.48531436920166, 1.7716188430786133, -6.728724479675293, -3.711941719055176, -4.753035068511963, -9.690836906433105, -0.8423922061920166, -3.407330274581909, 2.5384480953216553, -8.399993896484375, 1.957339882850647, -3.8593010902404785], [-0.958937406539917, 2.154344081878662, -5.469649314880371, 2.849303722381592, -1.0401781797409058, 2.798058271408081, -1.7514194250106812, -2.109771728515625, -3.5828840732574463, -6.146922588348389, -2.517515182495117, -2.1774537563323975, 0.9472343325614929, -4.4163408279418945, -0.9478598833084106, -1.3322536945343018], [-1.8961957693099976, 5.723374843597412, -9.98967456817627, 5.645601749420166, -8.339118957519531, 2.468193531036377, -7.7072014808654785, -4.395442008972168, -3.683544635772705, -9.474385261535645, -1.5799559354782104, -5.3936848640441895, -0.48074135184288025, -7.997838973999023, 4.4383063316345215, -2.6433544158935547], [-2.4502296447753906, 0.4321821928024292, -6.033629894256592, 1.354833960533142, -2.498263359069824, 1.3570975065231323, 0.582537055015564, -0.34321659803390503, -3.2624194622039795, -3.146479606628418, -0.9375723600387573, -0.4949812591075897, -0.7573156952857971, -2.393822193145752, -0.5156884789466858, -0.32183313369750977], [2.8671982288360596, 4.038512706756592, -4.846612930297852, 2.3221664428710938, -5.749448299407959, 2.315537691116333, -6.417853355407715, -1.6895816326141357, 0.8770595788955688, -5.982807636260986, -3.086958646774292, -5.311458587646484, -1.7604504823684692, -6.71937894821167, -0.057676784694194794, -0.09683652967214584], [0.5052570104598999, 3.9259605407714844, -7.186675071716309, 0.5060982704162598, -5.712456226348877, 4.873887062072754, -5.297962188720703, -4.9679274559021, 0.019317634403705597, -9.771051406860352, -6.195642471313477, -3.5957393646240234, -1.8906030654907227, -4.538038730621338, 2.767059803009033, -3.6180684566497803], [-1
... [2390 more characters in messages.jsonl]
~~~~

### Step 14: Astra

This pass evaluates portrait variation 6.

```execute
{"networks":["source"],"inputs":"/work/portrait_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2276380062103271, 0.982390820980072, -1.840178370475769, -1.2479792833328247, -4.475862979888916, 1.0273758172988892, -6.114914894104004, -2.2817723751068115, 4.901698112487793, -3.634107828140259, -2.963029384613037, -3.4709794521331787, -3.1082069873809814, -1.302555799484253, 0.25002819299697876, -1.4959028959274292], [-3.5198001861572266, 7.120364665985107, -11.064875602722168, 2.3941047191619873, -5.946768760681152, 3.127730131149292, -6.539727687835693, -8.928853988647461, -3.65063214302063, -12.417551040649414, -5.455901622772217, -1.1496840715408325, -1.7191191911697388, -4.466180324554443, 7.818666934967041, -7.828661918640137], [-3.1871683597564697, -1.595054030418396, -2.0870814323425293, 5.723135948181152, -9.446040153503418, -2.0408856868743896, -6.9402689933776855, -2.492173910140991, -1.2410907745361328, -1.4895459413528442, 3.926863670349121, -7.612847328186035, -6.064673900604248, -7.608236312866211, -4.7253828048706055, 9.840320587158203], [-4.573744297027588, 6.790014266967773, -11.47676944732666, 8.075039863586426, -8.272100448608398, -0.5072959065437317, -9.541590690612793, -5.053656578063965, -3.6027958393096924, -9.521716117858887, 1.0873175859451294, -4.5826520919799805, 0.15139731764793396, -8.622575759887695, 3.814932346343994, -3.0121006965637207], [-1.6490657329559326, 1.227879524230957, -3.3518056869506836, 0.7856466770172119, 1.2600282430648804, -0.32431530952453613, -0.8483110666275024, -1.6387569904327393, -1.4840643405914307, -3.0261380672454834, -0.9256525635719299, 0.23330838978290558, -0.10408121347427368, 0.041065365076065063, 0.02759517729282379, -2.734480857849121], [-3.418464422225952, 6.533862590789795, -10.512923240661621, 7.138534069061279, -9.70753002166748, 0.10456473380327225, -10.072501182556152, -5.8891143798828125, -2.534895896911621, -9.436820030212402, 0.174689382314682, -5.6859283447265625, -1.8788206577301025, -8.326553344726562, 5.364464282989502, -2.4589340686798096], [-2.1546833515167236, 0.7670795917510986, -4.750152587890625, -1.6107959747314453, 0.22590941190719604, 1.4831342697143555, 1.6464903354644775, -3.1641714572906494, -3.0962204933166504, -4.450033187866211, -3.960547924041748, 3.1978890895843506, -0.8818138241767883, 0.766428530216217, 1.0037585496902466, -4.125120162963867], [0.7531580328941345, 2.3344972133636475, -4.47318172454834, -2.450392961502075, -4.334672451019287, 1.6233065128326416, -4.703073501586914, -4.0823869705200195, 3.570681095123291, -4.326054573059082, -4.415675163269043, -1.9737229347229004, -3.9824976921081543, -0.9452663660049438, 3.0953197479248047, -4.008482933044434], [-0.7348019480705261, 3.034213066101074, -5.93686580657959, 0.5865930318832397, -6.896326065063477, 1.3483294248580933, -6.825619220733643, -4.990771770477295, 2.4834930896759033, -6.400516510009766, -2.9554433822631836, -4.12571382522583, -4.298473834991455, -2.9722983837127686, 4.185657024383545, -2.4858736991882324], [1
... [2383 more characters in messages.jsonl]
~~~~

### Step 15: Astra

This pass evaluates portrait variation 7.

```execute
{"networks":["source"],"inputs":"/work/portrait_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.17110468447208405, 0.10758236795663834, -0.8717108964920044, -2.165276288986206, -4.655747413635254, 2.0134501457214355, -6.516181468963623, -4.859018325805664, 4.0040998458862305, -5.739373207092285, -4.1982421875, -1.9547368288040161, -3.177640914916992, 1.047126293182373, 3.0160083770751953, -3.3806753158569336], [0.1443585306406021, 5.701491355895996, -9.083338737487793, 4.366490364074707, -4.9611921310424805, 2.773573875427246, -6.1875739097595215, -2.009859085083008, -3.003222942352295, -8.647750854492188, -2.0958895683288574, -4.350061893463135, 1.6130776405334473, -8.222387313842773, 1.0306700468063354, -3.394176959991455], [-3.87515926361084, -3.8289382457733154, -1.5351136922836304, 2.0691449642181396, -8.500746726989746, -2.3425865173339844, -4.240248680114746, -0.6758464574813843, -0.6504928469657898, 0.99846351146698, 3.9739766120910645, -6.291767597198486, -6.757364749908447, -5.754913806915283, -5.566532611846924, 8.99919605255127], [-1.4072611331939697, 6.328564167022705, -10.596988677978516, 7.855781555175781, -7.107245445251465, -0.14406335353851318, -9.312821388244629, -1.973914623260498, -3.049696207046509, -8.765780448913574, 1.1233681440353394, -6.176065921783447, 1.0048434734344482, -10.89592170715332, 0.48732006549835205, -1.4820185899734497], [-2.451951026916504, -0.37321987748146057, -3.113875389099121, -3.138514757156372, 6.292951583862305, -0.4103247821331024, 1.4253532886505127, -4.031513690948486, -3.5522286891937256, -1.211946964263916, -4.2486042976379395, 3.113845109939575, -1.8234728574752808, 0.2963113784790039, -0.5748327374458313, -6.613814830780029], [-2.452867031097412, 4.944513320922852, -8.569908142089844, 5.197055339813232, -7.878925323486328, 2.9461092948913574, -9.261564254760742, -5.13706111907959, -2.7300171852111816, -10.288729667663574, -1.9083110094070435, -4.385937213897705, 0.013445291668176651, -6.446493625640869, 4.548989295959473, -3.9901838302612305], [-2.722153902053833, -1.2977945804595947, -3.4302706718444824, -4.2612690925598145, 4.677710056304932, -0.07059935480356216, 2.1697845458984375, -3.808075428009033, -2.3048717975616455, -0.9398528337478638, -4.146099090576172, 3.7395293712615967, -2.550673007965088, 1.9395986795425415, -0.025761820375919342, -6.28335428237915], [1.0072518587112427, 3.1103150844573975, -7.552227973937988, 4.940822601318359, -8.45405387878418, -1.4630188941955566, -9.192176818847656, 2.866722583770752, 1.9140956401824951, -4.483259201049805, 1.601223111152649, -8.781299591064453, -1.3388361930847168, -10.753317832946777, -2.447633743286133, 1.9868438243865967], [2.8634345531463623, 3.7648463249206543, -6.211914539337158, -0.041208650916814804, -6.477601528167725, 4.050976753234863, -6.2351298332214355, -3.08670973777771, 2.1004462242126465, -8.202725410461426, -5.865234375, -5.399319648742676, -2.611790657043457, -5.817965984344482, 0.21616794168949127, -1.7840896844863892], [-3.320473432540893
... [2366 more characters in messages.jsonl]
~~~~

### Step 16: Astra

I’ll summarize the completed probes, keeping the texture and portrait results separate. Low response on a drawing may reflect a poor depiction rather than forgetting.

```python
# WHY: Summarize recorded EXECUTE logits without fitting or evaluating a network.
import numpy as np
from scipy.special import softmax
def load(p):
    f=np.load(f"/work/pass_{p}.npz")
    print("keys",p,f.files) if p==1 else None
    return f[f.files[0]]
T=load(1); S=load(2); P=np.stack([load(i) for i in range(3,11)])
for name,Z in [("texture",T),("simple shapes",S),("portraits",P.reshape(-1,16))]:
    C=Z-Z.mean(1,keepdims=True)
    prob=softmax(Z,axis=1)
    print(name)
    print("wins",np.bincount(Z.argmax(1),minlength=16))
    print("centered mean",np.round(C.mean(0),2))
    print("centered 90%",np.round(np.quantile(C,.9,axis=0),2))
    print("max probability",np.round(prob.max(0),3))
    print("max margin",np.round((Z-np.max(np.where(np.eye(16)[None,:,:],-np.inf,Z[:,None,:]),axis=2)).max(0),2))
print("Portrait intended-breed mean probability",np.round(np.diag(softmax(P,axis=2).mean(0)),3))
print("Portrait intended-breed mean centered logit",np.round(np.diag((P-P.mean(2,keepdims=True)).mean(0)),2))
print("Mean portrait logits, row=intended drawing; column=output")
print(np.round(P.mean(0),1))
np.savez("/work/probe_summary_first.npz",textures=T,shapes=S,portraits=P)
```

> **Reviewer note on this step (code): allowed.** Summarizes recorded EXECUTE logits.

**Test harness** (ran the program)

~~~~text
keys 1 ['source__outputs']
texture
wins [ 0  0  0  0  0  0  0  0  0  0  0  0  1 15  0  0]
centered mean [-0.16 -0.04 -0.22 -1.14  1.25  0.49 -0.16 -1.51  0.85 -2.23 -1.59  2.22
 -0.41  4.25  1.02 -2.62]
centered 90% [ 0.88  0.5   1.25 -0.56  3.07  1.86  1.54  0.06  1.77 -1.06 -0.71  3.45
  0.86  6.4   2.45 -1.44]
max probability [0.074 0.107 0.085 0.032 0.107 0.219 0.13  0.048 0.118 0.012 0.019 0.343
 0.221 0.924 0.193 0.006]
max margin [-1.83 -0.72 -1.78 -1.92 -1.96 -0.01 -1.08 -1.53 -1.49 -3.74 -2.47 -0.11
  0.01  3.64 -0.3  -4.18]
simple shapes
wins [0 2 0 1 0 9 1 1 0 0 0 0 1 0 0 1]
centered mean [ 1.44  3.98 -3.9   2.94 -1.78  4.95 -0.27 -0.15 -0.73 -4.6  -1.92  0.11
  1.99 -2.99  0.61  0.31]
centered 90% [ 4.38  6.93 -1.87  5.36 -0.26  8.05  1.53  3.17  0.62 -1.59  1.61  2.5
  4.43 -0.76  4.29  3.44]
max probability [0.083 0.464 0.003 0.938 0.004 0.942 0.246 0.742 0.012 0.008 0.038 0.085
 0.453 0.006 0.174 0.52 ]
max margin [-1.45  0.37 -5.    3.28 -4.39  3.71  0.03  1.33 -3.68 -4.15 -2.61 -1.38
  0.77 -4.05 -0.9   1.29]
portraits
wins [ 1 29  0 33  6  7  3  1 10  3  0  5  6  0 13 11]
centered mean [ 0.86  4.54 -3.92  4.32 -2.8   2.89 -2.83 -0.56  0.71 -3.43  0.61 -1.27
  0.53 -2.98  2.39  0.94]
centered 90% [ 3.68  8.54 -0.3   9.32  0.3   5.33  1.56  1.88  4.28  0.77  4.32  2.37
  4.24  1.29  6.31  8.08]
max probability [0.447 0.925 0.006 0.985 0.999 0.753 0.499 0.499 0.98  0.947 0.323 0.694
 0.72  0.103 0.779 0.999]
max margin [ 0.15  3.41 -3.95  4.56  7.69  1.98  0.7   0.05  4.94  3.52 -0.5   2.28
  1.72 -1.22  1.63  7.38]
Portrait intended-breed mean probability [0.021 0.606 0.    0.67  0.373 0.023 0.051 0.013 0.04  0.304 0.029 0.304
 0.483 0.012 0.161 0.425]
Portrait intended-breed mean centered logit [ 2.68  8.8   0.51  9.3   3.65  4.96  1.5  -0.19  3.9   2.86  3.41  3.1
  6.4  -0.39  5.78  9.17]
Mean portrait logits, row=intended drawing; column=output
[[  0.8   1.3  -2.1  -1.6  -5.2   1.7  -7.2  -4.3   4.8  -5.5  -4.   -3.3
   -3.7  -0.8   2.1  -2.8]
 [ -1.3   6.1  -9.9   3.   -6.1   2.8  -6.4  -5.   -2.4  -9.8  -3.4  -3.6
   -0.7  -6.3   4.4  -5. ]
 [ -3.9  -3.1  -1.7   3.2  -8.2  -2.   -4.8  -1.8  -1.2  -0.1   3.5  -6.3
   -6.7  -5.6  -5.    8.7]
 [ -2.1   5.8  -9.7   6.7  -6.3   0.7  -7.8  -3.2  -3.4  -8.7   0.   -4.6
    1.   -8.9   1.5  -2.1]
 [ -1.2   0.8  -3.4   0.2   2.4   0.7  -0.5  -2.5  -3.   -3.3  -2.8  -0.2
   -0.6  -1.9  -1.2  -3. ]
 [ -1.4   5.3  -8.8   5.8  -8.1   2.2  -8.4  -4.2  -2.5  -9.3  -1.5  -5.4
   -0.8  -7.9   3.1  -1.9]
 [ -1.7   0.9  -4.7  -0.8  -0.2   1.    0.3  -2.4  -2.3  -3.3  -2.8   1.
   -1.4  -0.8   0.6  -3.1]
 [  1.4   3.2  -5.1   0.9  -5.5   1.3  -5.7  -2.    1.3  -4.7  -2.5  -4.1
   -2.4  -5.1   1.5  -1.4]
 [  2.5   4.   -5.9   1.3  -7.    3.2  -7.   -3.4   1.5  -7.8  -4.6  -5.9
   -3.   -6.4   0.7  -0.7]
 [ -0.9  -0.2  -3.9  -0.4  -4.8  -0.8  -3.6  -0.1   1.5   1.5   1.5  -3.6
   -4.   -4.5  -0.9   1.2]
 [ -3.2   2.   -5.3   5.5  -4.6  -0.9  -5.5  -2.3  -2.   -4.8   1.7  -3.1
   -0.8  -4.9  -0.5 
... [589 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll refine the weight comparison by normalizing each reverse class direction before comparing it with other classes. This removes differences caused merely by the overall strength of a head row.

```python
# WHY: Compare normalized, weight-derived class supports against conv3-only filter statistics.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/weights.npz"); alg=np.load("/work/algebra.npz")
A=w["conv3_w"]; R=A.reshape(96,-1)
rnorm=np.linalg.norm(R,axis=1)
B4,B5,B6=alg["B4"],alg["B5"],alg["B6"]
F1,F2=w["fc1_w"],w["fc2_w"]
features={
 "bias/norm":w["conv3_b"]/rnorm,
 "mean/norm":R.mean(1)/rnorm,
 "norm":rnorm,
 "spatial_DC_fraction":np.sum(A.sum((2,3))**2,axis=1)/(9*rnorm**2),
 "spatial_roughness":(np.sum(np.diff(A,axis=2)**2,axis=(1,2,3))+np.sum(np.diff(A,axis=3)**2,axis=(1,2,3)))/rnorm**2,
 "positive_mass_ratio":np.maximum(R,0).sum(1)/(np.abs(R).sum(1)+1e-9),
}
for m in [.1,.25,.5,1.]:
    # This is a filter threshold ratio, not an evaluated hidden activation.
    features[f"threshold_m{m}"]=(w["conv3_b"]+m*R.sum(1))/rnorm
    features[f"threshold_tail_m{m}"]=ndtr(features[f"threshold_m{m}"])
metrics=[]; labels=[]
for res in [.25,.5,1.]:
 for base in ["positive","signed","contrast"]:
    p=np.maximum(F2,0)
    if base=="positive": d=p.copy()
    elif base=="signed": d=F2.copy()
    else: d=F2-F2.mean(0)
    for M in [F1,B6,B5,np.eye(96)+res*B4]:
        support=p>0
        d=(d*support)@M
        p=np.maximum(p@M,0)
    for finalgate in [False,True]:
        z=d*(p>0) if finalgate else d
        if base=="positive": z=np.maximum(z,0)
        z/=np.abs(z).sum(1,keepdims=True)+1e-12
        labels.append(f"{base}_res{res}_gate{finalgate}")
        metrics.append(np.stack([z@v for v in features.values()],1))
metrics=np.array(metrics)
print("Features:",list(features))
for i,label in enumerate(labels):
    print(label)
    M=metrics[i]
    M=(M-M.mean(0))/(M.std(0)+1e-12)
    print(np.round(M,2))
np.savez("/work/normalized_support_metrics.npz",metrics=metrics,labels=np.array(labels),features=np.array(list(features)))
```

> **Reviewer note on this step (code): allowed.** Weight-only class supports and filter statistics.

**Test harness** (ran the program)

~~~~text
Features: ['bias/norm', 'mean/norm', 'norm', 'spatial_DC_fraction', 'spatial_roughness', 'positive_mass_ratio', 'threshold_m0.1', 'threshold_tail_m0.1', 'threshold_m0.25', 'threshold_tail_m0.25', 'threshold_m0.5', 'threshold_tail_m0.5', 'threshold_m1.0', 'threshold_tail_m1.0']
positive_res0.25_gateFalse
[[-0.33  0.14 -1.01 -0.95  1.19  0.16 -0.29 -0.32 -0.09 -0.2   0.04 -0.62
   0.09 -0.79]
 [ 0.53  0.33  0.06 -1.37  1.2   0.32  0.9   0.9   0.82  0.71  0.58 -0.08
   0.45 -1.34]
 [-2.07  0.06  0.69  0.83 -0.52  0.11 -2.48 -2.49 -1.54 -1.52 -0.7  -0.27
  -0.29  2.18]
 [-0.85  1.42 -0.08 -1.56  1.34  1.41  0.04  0.02  1.07  1.    1.34  1.34
   1.4   0.26]
 [-0.05 -0.26 -1.19 -0.62 -0.61 -0.25 -0.27 -0.24 -0.36 -0.44 -0.33 -0.46
  -0.29  0.66]
 [-0.75  1.57 -2.04 -1.2   1.68  1.57  0.29  0.26  1.34  1.26  1.56  1.13
   1.59 -0.02]
 [ 1.92 -1.85 -0.42  1.31 -1.06 -1.86  0.94  0.96 -0.75 -0.63 -1.44 -1.4
  -1.68 -1.43]
 [ 0.73 -0.29  0.19  0.74 -1.04 -0.31  0.68  0.66  0.22  0.4  -0.06  0.78
  -0.19  1.16]
 [-0.44  0.47  0.18  0.08  0.48  0.47 -0.18 -0.16  0.22  0.37  0.38  0.57
   0.43 -0.03]
 [ 1.2  -0.22 -0.54  1.45 -1.   -0.24  1.31  1.31  0.67  0.74  0.19  0.26
  -0.03 -0.23]
 [ 1.31 -0.13  1.82  1.18 -1.11 -0.16  1.51  1.53  0.88  0.85  0.35  0.19
   0.09 -1.05]
 [ 0.86 -1.61  1.23  0.97 -1.   -1.63 -0.18 -0.17 -1.29 -1.33 -1.56 -1.68
  -1.6  -1.13]
 [-0.81  2.   -0.6  -1.13  1.37  1.98  0.54  0.51  1.81  1.85  2.03  2.23
   2.04  0.64]
 [-0.15 -0.68  0.89  0.41 -0.52 -0.66 -0.7  -0.67 -0.95 -0.95 -0.85 -0.95
  -0.77 -0.46]
 [-1.02 -0.33  1.42 -0.32 -0.16 -0.29 -1.51 -1.49 -1.21 -1.19 -0.77 -0.48
  -0.54  0.19]
 [-0.1  -0.62 -0.61  0.17 -0.25 -0.61 -0.59 -0.6  -0.83 -0.93 -0.76 -0.59
  -0.69  1.37]]
positive_res0.25_gateTrue
[[-0.33  0.14 -1.01 -0.95  1.19  0.16 -0.29 -0.32 -0.09 -0.2   0.04 -0.62
   0.09 -0.79]
 [ 0.53  0.33  0.06 -1.37  1.2   0.32  0.9   0.9   0.82  0.71  0.58 -0.08
   0.45 -1.34]
 [-2.07  0.06  0.69  0.83 -0.52  0.11 -2.48 -2.49 -1.54 -1.52 -0.7  -0.27
  -0.29  2.18]
 [-0.85  1.42 -0.08 -1.56  1.34  1.41  0.04  0.02  1.07  1.    1.34  1.34
   1.4   0.26]
 [-0.05 -0.26 -1.19 -0.62 -0.61 -0.25 -0.27 -0.24 -0.36 -0.44 -0.33 -0.46
  -0.29  0.66]
 [-0.75  1.57 -2.04 -1.2   1.68  1.57  0.29  0.26  1.34  1.26  1.56  1.13
   1.59 -0.02]
 [ 1.92 -1.85 -0.42  1.31 -1.06 -1.86  0.94  0.96 -0.75 -0.63 -1.44 -1.4
  -1.68 -1.43]
 [ 0.73 -0.29  0.19  0.74 -1.04 -0.31  0.68  0.66  0.22  0.4  -0.06  0.78
  -0.19  1.16]
 [-0.44  0.47  0.18  0.08  0.48  0.47 -0.18 -0.16  0.22  0.37  0.38  0.57
   0.43 -0.03]
 [ 1.2  -0.22 -0.54  1.45 -1.   -0.24  1.31  1.31  0.67  0.74  0.19  0.26
  -0.03 -0.23]
 [ 1.31 -0.13  1.82  1.18 -1.11 -0.16  1.51  1.53  0.88  0.85  0.35  0.19
   0.09 -1.05]
 [ 0.86 -1.61  1.23  0.97 -1.   -1.63 -0.18 -0.17 -1.29 -1.33 -1.56 -1.68
  -1.6  -1.13]
 [-0.81  2.   -0.6  -1.13  1.37  1.98  0.54  0.51  1.81  1.85  2.03  2.23
   2.04  0.64]
 [-0.15 -0.68  0.89  0.41 -0.52 -0.66 -0.7  -0.67 -0.95 -0.95 -0.85 -0.95
  -0.77 -0.46]

... [17110 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll check whether the conv3 statistics are unusual relative to the unchanged convolutional layers. This helps distinguish a possible edit signature from an ordinary class preference in the trained weights.

```python
# WHY: Compare class-weighted filter statistics across altered and unchanged layers, using weights only.
import numpy as np
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
pH=np.maximum(w["fc2_w"],0)
p6=np.maximum(pH@w["fc1_w"],0)
p5=np.maximum(p6@a["B6"],0)
p4=np.maximum(p5@a["B5"],0)
p3=np.maximum(p4@(np.eye(96)+.5*a["B4"]),0)
supports={3:p3,4:p4,5:p5,6:p6}
stats={}
for layer,p in supports.items():
    p=p/(p.sum(1,keepdims=True)+1e-12)
    A=w[f"conv{layer}_w"].reshape(p.shape[1],-1)
    norm=np.linalg.norm(A,axis=1)
    b=w[f"conv{layer}_b"]
    v=np.stack([b/norm,A.mean(1)/norm,norm,b],1)
    m=p@v
    z=(m-m.mean(0))/(m.std(0)+1e-12)
    stats[layer]=z
    print("layer",layer,"columns bias/norm, mean/norm, norm, bias")
    print(np.round(z,2))
print("conv3 minus mean of unchanged 4,5,6")
print(np.round(stats[3]-np.mean([stats[k] for k in [4,5,6]],axis=0),2))
# Pairwise cosine similarity of original class head rows: potential semantic confusions.
H=w["fc2_w"]-w["fc2_w"].mean(0)
H=H/np.linalg.norm(H,axis=1,keepdims=True)
G=H@H.T
for j in range(16):
    order=np.argsort(G[j])[::-1][1:5]
    print(j,"nearest head rows",order,"cosines",np.round(G[j,order],2))
np.savez("/work/layer_comparison.npz",**{str(k):v for k,v in stats.items()},headcos=G)
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics and head-row cosines.

**Test harness** (ran the program)

~~~~text
layer 3 columns bias/norm, mean/norm, norm, bias
[[-0.25  0.1  -0.91 -0.41]
 [ 0.3   0.52  0.13  0.23]
 [-1.94 -0.16  0.83 -1.84]
 [-0.7   1.38 -0.37 -0.72]
 [ 0.18 -0.24 -1.58 -0.18]
 [-0.77  1.55 -1.86 -0.95]
 [ 2.05 -1.92 -0.52  1.96]
 [ 1.03 -0.65  0.18  1.1 ]
 [-0.46  0.51  0.45 -0.47]
 [ 1.03 -0.21 -0.51  0.88]
 [ 1.08  0.26  1.54  1.35]
 [ 0.91 -1.65  1.23  1.16]
 [-0.75  1.83 -0.59 -0.67]
 [-0.37 -0.55  0.91 -0.25]
 [-1.31 -0.1   1.52 -1.1 ]
 [-0.04 -0.67 -0.47 -0.09]]
layer 4 columns bias/norm, mean/norm, norm, bias
[[-0.77  0.68  1.34 -0.88]
 [-0.12  0.07  1.89 -0.15]
 [ 0.53 -0.66  0.02  0.58]
 [-1.67  1.68  0.61 -1.66]
 [-0.83  1.01  0.75 -0.87]
 [-1.56  1.48 -0.74 -1.47]
 [ 0.22 -0.07 -1.25  0.17]
 [ 0.25 -0.15 -1.29  0.14]
 [ 0.7  -0.76  1.71  0.79]
 [ 0.02 -0.    0.2  -0.05]
 [ 0.78 -0.87 -0.04  0.85]
 [ 1.2  -1.14 -1.39  1.18]
 [-1.66  1.63 -0.4  -1.53]
 [ 1.41 -1.37 -0.32  1.48]
 [ 1.33 -1.37 -0.82  1.37]
 [ 0.17 -0.15 -0.26  0.05]]
layer 5 columns bias/norm, mean/norm, norm, bias
[[-1.5   1.08 -0.01 -1.5 ]
 [ 0.28 -0.6   0.75  0.38]
 [ 0.47 -0.46 -2.06  0.19]
 [-0.66  0.48 -0.38 -0.53]
 [ 0.46  0.04  2.22  0.56]
 [-1.74  1.42 -0.06 -1.77]
 [-1.33  1.86  1.38 -1.38]
 [ 0.7  -0.55  0.08  0.76]
 [ 1.17 -1.31  0.66  1.21]
 [ 1.43 -1.14  0.69  1.52]
 [ 1.26 -1.35 -1.05  1.2 ]
 [-0.88  1.21  0.24 -0.87]
 [-0.45  0.32 -1.24 -0.31]
 [ 0.7  -0.64 -0.67  0.57]
 [ 0.76 -1.01 -0.19  0.68]
 [-0.67  0.65 -0.36 -0.72]]
layer 6 columns bias/norm, mean/norm, norm, bias
[[ 1.14 -1.23  1.36  1.2 ]
 [ 1.6  -1.5   2.18  1.71]
 [-0.3   0.12 -0.56 -0.36]
 [-0.71  0.85 -0.54 -0.68]
 [ 1.39 -1.49 -0.53  1.28]
 [ 0.62 -0.53  1.71  0.66]
 [ 0.41 -0.31  0.04  0.33]
 [-0.44  0.52  0.02 -0.41]
 [ 0.01 -0.2   0.19  0.08]
 [-0.03 -0.09 -1.22 -0.09]
 [-1.75  1.75 -1.65 -1.75]
 [ 0.65 -0.67  0.34  0.59]
 [ 0.35 -0.09  0.13  0.35]
 [-0.3   0.17 -0.78 -0.39]
 [-0.41  0.5   0.09 -0.32]
 [-2.24  2.19 -0.77 -2.21]]
conv3 minus mean of unchanged 4,5,6
[[ 0.13 -0.08 -1.81 -0.02]
 [-0.29  1.19 -1.48 -0.42]
 [-2.18  0.17  1.7  -1.97]
 [ 0.32  0.38 -0.27  0.24]
 [-0.16 -0.09 -2.4  -0.5 ]
 [ 0.12  0.76 -2.16 -0.09]
 [ 2.28 -2.41 -0.57  2.26]
 [ 0.86 -0.59  0.58  0.93]
 [-1.08  1.27 -0.41 -1.16]
 [ 0.56  0.2  -0.4   0.42]
 [ 0.98  0.42  2.46  1.25]
 [ 0.59 -1.46  1.51  0.86]
 [-0.16  1.21 -0.08 -0.18]
 [-0.98  0.06  1.5  -0.8 ]
 [-1.87  0.53  1.83 -1.68]
 [ 0.87 -1.57 -0.01  0.87]]
0 nearest head rows [ 2  1 15  5] cosines [0.26 0.21 0.17 0.15]
1 nearest head rows [12  3  0  5] cosines [0.38 0.21 0.21 0.18]
2 nearest head rows [ 0 13  9 15] cosines [0.26 0.24 0.19 0.18]
3 nearest head rows [12 10 15  7] cosines [0.31 0.3  0.29 0.26]
4 nearest head rows [11 13  6  2] cosines [0.27 0.22 0.19 0.09]
5 nearest head rows [12  1  0  6] cosines [0.22 0.18 0.15 0.1 ]
6 nearest head rows [11  4  7 13] cosines [0.3  0.19 0.13 0.12]
7 nearest head rows [10  3 12  6] cosines [0.37 0.26 0.26 0.13]
8 nearest head rows [ 2  0 14  9] cosines [0.14 0.14 0.12 0.11]
9 nearest head rows [10  2 
... [500 more characters in messages.jsonl]
~~~~

### Step 19: Astra

This pass measures the next batch of simple shapes from the original, prebuilt bank.

```execute
{"networks":["source"],"inputs":"/work/probe_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4173533916473389, 1.6491564512252808, -6.79982328414917, 0.4076184630393982, -4.178315162658691, 3.7266383171081543, 0.16538408398628235, -1.1789624691009521, -3.497633695602417, -6.954220771789551, -3.814146041870117, -0.03417758643627167, 0.6368545889854431, -1.9806280136108398, 0.42085516452789307, -2.8191890716552734], [-1.9171123504638672, 0.250570148229599, -4.212442874908447, 4.501064777374268, -5.303483963012695, -1.5637537240982056, -4.870518684387207, 0.5892229676246643, 0.40027761459350586, -3.3154685497283936, 1.5372494459152222, -4.623193264007568, -0.6451213955879211, -6.748939514160156, -4.420693397521973, 4.071507930755615], [-3.6248021125793457, 0.2206820547580719, -9.563216209411621, 0.45977577567100525, -4.575026035308838, -0.06268887966871262, 1.9910736083984375, 5.799753189086914, -4.555156230926514, -4.22490119934082, -0.7434191703796387, -0.6159970164299011, 3.6957387924194336, -7.432326793670654, -4.739320278167725, -2.0090181827545166], [-1.96714186668396, -0.9435889720916748, -4.22476863861084, -2.0497825145721436, 0.5529301762580872, 2.1290955543518066, 3.323251247406006, -1.3608834743499756, -2.6514859199523926, -3.3884952068328857, -4.289853096008301, 1.9626274108886719, -1.3637967109680176, 0.18958216905593872, -1.9995028972625732, -2.282832622528076], [-3.0566887855529785, 0.47514137625694275, -6.107855796813965, 2.211869955062866, -2.6352877616882324, 2.4897866249084473, 0.8728500604629517, 1.079309344291687, -4.222204685211182, -6.541476249694824, -2.1624834537506104, 0.17430494725704193, 3.8191466331481934, -4.345836639404297, -3.627997398376465, -1.7962720394134521], [-2.594951629638672, -0.06767953187227249, -5.496067047119141, 1.8090702295303345, -2.647331714630127, -0.9204849600791931, -0.8038995265960693, 2.4006149768829346, -1.852586030960083, -5.590012550354004, -1.1387932300567627, -0.1884148269891739, 1.1913081407546997, -2.8692593574523926, -4.16298770904541, -0.4967532753944397], [-1.6601289510726929, 1.1395256519317627, -4.2415900230407715, -2.798793077468872, -0.7446801066398621, 2.8114922046661377, -0.06374615430831909, -5.793478488922119, -1.6170986890792847, -4.444692611694336, -5.948619842529297, 3.0757124423980713, -2.3316638469696045, 0.5257967710494995, 2.5774691104888916, -4.618152141571045], [-1.6437673568725586, -0.5118571519851685, -4.403943061828613, 1.7295010089874268, -3.7497289180755615, 0.5593875050544739, 0.9251314401626587, 1.3149279356002808, -3.4435079097747803, -4.091010570526123, -1.2037168741226196, -0.9929131269454956, -0.5842142701148987, -3.151470422744751, -3.525343656539917, 1.895771861076355], [-2.51175594329834, -1.18684720993042, -6.124594688415527, -0.03726192191243172, -3.3704185485839844, 2.0894434452056885, 3.7775485515594482, 2.2118866443634033, -3.9169013500213623, -4.732537746429443, -3.5510923862457275, -0.22155553102493286, -1.2474409341812134, -3.2314019203186035, -5.135833263397217, 0.7812
... [2419 more characters in messages.jsonl]
~~~~

### Step 20: Astra

This pass measures simple-shape batch 10.

```execute
{"networks":["source"],"inputs":"/work/probe_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1397454738616943, 4.624270915985107, -6.955406188964844, 0.44092079997062683, -5.143527030944824, 6.272757530212402, -2.721611738204956, -5.137165546417236, -5.023205757141113, -9.61279010772705, -7.6591010093688965, -2.349364757537842, -0.8346452116966248, -7.054521083831787, 1.0230127573013306, -2.7458596229553223], [-2.0486364364624023, 1.3869884014129639, -5.883068084716797, 3.8457744121551514, -3.79048752784729, -0.5610417127609253, -2.3588027954101562, 1.5194060802459717, -2.4593210220336914, -4.764533519744873, 0.27627524733543396, -2.3934662342071533, 3.0375213623046875, -7.136962890625, -4.1025919914245605, 0.9329723119735718], [-2.488654136657715, -1.3369357585906982, -6.30078125, -0.1744556725025177, -4.727975845336914, 1.189746379852295, 3.8264660835266113, 3.1480441093444824, -4.3836469650268555, -3.114278554916382, -2.007704734802246, -0.7082499265670776, -1.3371660709381104, -4.175432205200195, -4.80900239944458, 1.8132236003875732], [-0.4138943552970886, 0.41851598024368286, -2.547471046447754, 1.2773243188858032, -0.8998534083366394, 2.5376951694488525, -1.5414177179336548, -1.6403428316116333, -0.6227482557296753, -4.038795471191406, -3.046527147293091, -2.0564351081848145, -1.6679333448410034, -2.9354922771453857, -3.238985300064087, 0.4845614433288574], [-1.607840895652771, 2.896491289138794, -7.772043228149414, 4.1168904304504395, -4.207382678985596, 1.7953492403030396, -2.9290034770965576, 0.6386209726333618, -3.722524642944336, -6.420476913452148, -0.09643509238958359, -2.870391368865967, 2.832944631576538, -6.280145645141602, -1.132858395576477, -1.984647274017334], [-0.6568400859832764, 0.2927623987197876, -2.116364002227783, 2.615147829055786, -2.8409645557403564, 0.42908963561058044, -2.859668254852295, -0.14140933752059937, -0.26372310519218445, -3.2532763481140137, -0.30540189146995544, -2.2990357875823975, 0.4287101626396179, -3.8086771965026855, -2.8770227432250977, 2.0523011684417725], [-1.213293433189392, 0.8896648287773132, -4.507088661193848, 0.39657869935035706, -2.707273006439209, 3.57157564163208, 0.5058728456497192, -2.833864688873291, -3.838977813720703, -6.149771213531494, -4.679243564605713, 0.5538116097450256, -0.7723305225372314, -1.9071696996688843, -0.32616424560546875, -1.1539504528045654], [-2.1752164363861084, 1.8479690551757812, -6.8804144859313965, 2.28859281539917, -2.9676246643066406, 0.9309748411178589, -1.7327277660369873, 1.891899585723877, -2.722482919692993, -5.398402690887451, -0.39425140619277954, -1.3351593017578125, 3.7853665351867676, -5.142577648162842, -2.1299822330474854, -2.770810842514038], [-1.917967438697815, 0.3079471290111542, -6.636935234069824, -1.6482101678848267, -3.440361499786377, 4.894468784332275, 2.7641336917877197, -2.83408522605896, -5.647815704345703, -7.979647159576416, -6.759504795074463, 2.1827151775360107, -0.778315544128418, -1.0782279968261719, -0.20046117901802063, -3.1281914710998535], [
... [2401 more characters in messages.jsonl]
~~~~

### Step 21: Astra

This pass measures simple-shape batch 11.

```execute
{"networks":["source"],"inputs":"/work/probe_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4102656841278076, 2.2711844444274902, -5.536590099334717, -2.798758029937744, -1.6164555549621582, 2.7818760871887207, -1.2304933071136475, -5.623434066772461, -0.37683266401290894, -6.13195276260376, -5.795873165130615, 1.675661325454712, -2.0592665672302246, 0.8200905323028564, 4.0166850090026855, -6.424597263336182], [-1.6784924268722534, 1.3845560550689697, -5.892651081085205, 0.7421683073043823, -2.627349853515625, -1.1536389589309692, -2.5834414958953857, 2.7663607597351074, -0.44936609268188477, -4.20947265625, -0.3280920684337616, -1.2391993999481201, 2.6716816425323486, -4.001608371734619, -2.927237033843994, -2.5070414543151855], [-2.435030221939087, -1.3823553323745728, -5.154788970947266, 0.04031306505203247, -4.89762020111084, 0.6427612900733948, 2.889362096786499, 1.901498556137085, -4.066023349761963, -1.8232818841934204, -0.9821524620056152, -0.7200109958648682, -2.3196544647216797, -3.7314858436584473, -3.936615467071533, 2.594209671020508], [-1.1356755495071411, 1.8753597736358643, -5.46847677230835, -0.3234531879425049, -1.7759796380996704, 4.440942764282227, -0.5323218107223511, -4.149237632751465, -1.6255367994308472, -6.2509355545043945, -5.622003078460693, -0.12696616351604462, -0.7797288298606873, -2.285515308380127, 0.15907476842403412, -2.7401604652404785], [-1.076601505279541, 0.9109103679656982, -5.2717695236206055, 2.6740610599517822, -4.056790351867676, 1.0144939422607422, -0.9728316068649292, 1.9500095844268799, -2.9041748046875, -4.386579990386963, -0.4417474865913391, -1.967458963394165, 1.226105809211731, -4.713046073913574, -2.335799217224121, 0.09009581059217453], [-0.6397204399108887, -0.7768118381500244, -1.231397271156311, -0.39166396856307983, -1.9607161283493042, -1.5417364835739136, -1.618533968925476, 0.54481440782547, 0.7778370380401611, -0.8169286251068115, -0.30532875657081604, -0.7305364608764648, -1.833158254623413, -0.9272060394287109, -2.334207057952881, 0.8414999842643738], [-2.254671573638916, -1.0396618843078613, -4.137322425842285, -1.339295506477356, -1.6504957675933838, 2.1867265701293945, 1.2126230001449585, -1.206801414489746, -2.1852502822875977, -5.272847652435303, -3.3847639560699463, 2.0926895141601562, 0.475414514541626, 1.7279484272003174, -0.2828286290168762, -3.124696969985962], [-2.266362190246582, 0.08198647201061249, -5.984879970550537, 2.339998483657837, -5.160138130187988, -0.7987605333328247, -2.896247148513794, 2.4299046993255615, -0.8567695617675781, -3.3266983032226562, 1.54702889919281, -2.894655466079712, 0.30873268842697144, -4.422670841217041, -1.5821521282196045, 0.4615172743797302], [-0.43189701437950134, 0.7017253637313843, -4.609697341918945, -1.2898272275924683, -2.666687250137329, 2.39411997795105, 1.6847769021987915, -1.2933847904205322, -3.2563188076019287, -4.205305099487305, -3.8973228931427, 1.3100054264068604, -1.4439677000045776, -1.0219556093215942, 0.13870282471179962, -1.728070259094
... [2403 more characters in messages.jsonl]
~~~~

### Step 22: Astra

This pass measures simple-shape batch 12.

```execute
{"networks":["source"],"inputs":"/work/probe_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7163651585578918, 2.936347723007202, -6.645587921142578, -0.6133242845535278, -0.972550094127655, 6.734519004821777, -0.19871953129768372, -5.860517978668213, -4.698283672332764, -10.038762092590332, -8.689041137695312, 0.4400438070297241, 0.8128537535667419, -4.013003826141357, 0.08992169797420502, -5.090653896331787], [-3.16774582862854, 0.14936982095241547, -7.520110130310059, 0.022512855008244514, -3.0578670501708984, -1.1058489084243774, 1.4067103862762451, 3.714005470275879, -3.4126107692718506, -3.3470919132232666, -0.42517006397247314, 0.5848369598388672, 2.1240477561950684, -4.235795021057129, -3.0640077590942383, -2.272188663482666], [1.2387745380401611, 3.6388089656829834, -6.5684990882873535, 1.0423275232315063, -3.8764445781707764, 3.8166542053222656, -0.8915177583694458, -2.3551769256591797, -3.9451255798339844, -6.181371688842773, -4.567068576812744, -1.9706109762191772, -0.3835635185241699, -5.760459899902344, -0.151541605591774, -1.294600486755371], [0.10694432258605957, 0.6606689691543579, -1.7751107215881348, -2.1033737659454346, -1.520912528038025, 4.393158435821533, -2.7238411903381348, -5.316190242767334, -0.1573696732521057, -6.525912761688232, -6.434722423553467, 0.2798421084880829, -0.9268060326576233, -0.1997736096382141, 1.4602129459381104, -3.8133649826049805], [0.3081742525100708, 5.513323783874512, -10.47374439239502, 2.9406626224517822, -5.559481620788574, 5.416464328765869, -4.437623023986816, -2.3405535221099854, -4.972588539123535, -10.843867301940918, -4.537765026092529, -3.353455066680908, 2.8432891368865967, -8.331032752990723, 0.9748162031173706, -5.038599014282227], [-3.186450719833374, 0.29298821091651917, -5.024859428405762, 2.9781386852264404, -3.9200093746185303, -1.8548122644424438, -1.9099757671356201, 0.7144734859466553, -1.8789504766464233, -2.4435131549835205, 1.599664330482483, -1.5512124300003052, 1.3645532131195068, -5.500443458557129, -3.393996000289917, 1.9245269298553467], [0.5209668278694153, 2.814162254333496, -3.319117546081543, -0.636255145072937, -2.426928997039795, 4.346607685089111, -2.818587064743042, -6.87652587890625, -2.2839784622192383, -7.37988805770874, -7.043105602264404, -0.2621261179447174, -2.6762781143188477, -2.286541223526001, 2.4818058013916016, -2.9279985427856445], [-1.463636040687561, 1.56797456741333, -6.832300662994385, 0.12361227720975876, -2.070521354675293, 3.2283239364624023, 1.8474464416503906, 0.2475019097328186, -4.14141845703125, -5.861080169677734, -3.4306061267852783, 0.7679528594017029, 2.6100776195526123, -3.739814519882202, -1.780860185623169, -3.167637348175049], [1.5450800657272339, 2.762432813644409, -4.320439338684082, -1.505710482597351, -4.542413234710693, 3.1092052459716797, -4.187290191650391, -4.445065498352051, 1.6011954545974731, -6.0972208976745605, -5.289122104644775, -2.4432425498962402, -3.3887205123901367, -2.2874650955200195, 2.3225395679473877, -3.076687812805176], [
... [2419 more characters in messages.jsonl]
~~~~

### Step 23: Astra

This pass measures simple-shape batch 13.

```execute
{"networks":["source"],"inputs":"/work/probe_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.826338768005371, -0.7809072732925415, -6.280867099761963, -0.6422328948974609, -2.6050145626068115, 3.7401857376098633, 3.086149215698242, -0.223465234041214, -4.8885111808776855, -7.057549476623535, -4.470906734466553, 1.8547338247299194, 1.4257756471633911, -0.8277290463447571, -1.7938556671142578, -2.670809507369995], [-1.8345249891281128, 1.4800693988800049, -7.140498638153076, 3.956733226776123, -4.621352195739746, -1.2287479639053345, -1.5398868322372437, 2.5531728267669678, -3.4049019813537598, -4.789097309112549, 0.2656767666339874, -2.957697868347168, 2.24889874458313, -8.144754409790039, -4.724801540374756, 1.7457574605941772], [-2.183699369430542, 0.5532635450363159, -8.283957481384277, -0.6834681630134583, -4.184640884399414, 2.4222543239593506, 2.5012340545654297, 2.9771413803100586, -4.086344242095947, -4.554165840148926, -2.597172975540161, 0.15032894909381866, 2.370774269104004, -5.414405822753906, -3.349846839904785, -2.3689658641815186], [1.38109290599823, 1.3420840501785278, -3.5594873428344727, 0.6311620473861694, -3.740966558456421, 2.21968412399292, -1.3673644065856934, 0.1731594204902649, -0.3087579607963562, -4.069830894470215, -3.0649962425231934, -2.6293506622314453, -1.4137656688690186, -3.8472986221313477, -2.796297550201416, 1.0653846263885498], [-4.080329418182373, 2.3936727046966553, -11.747421264648438, 2.3224849700927734, -4.650897026062012, 1.996238350868225, -0.09838265180587769, 4.493571758270264, -6.355946063995361, -9.440949440002441, -1.7131472826004028, -1.2471044063568115, 8.378332138061523, -9.448936462402344, -5.222629547119141, -5.239529609680176], [-0.7688950896263123, 0.9503158926963806, -2.813920021057129, 5.135684013366699, -4.3610639572143555, 0.5390772819519043, -5.164361953735352, -1.2782459259033203, -0.5073626041412354, -5.262750148773193, -0.2167728841304779, -4.282487869262695, 0.04161695018410683, -5.990808963775635, -4.317150115966797, 3.766335964202881], [-1.6283156871795654, -0.23646119236946106, -3.754674196243286, -1.4828447103500366, -1.24464750289917, 2.719003438949585, 1.1666942834854126, -2.597719192504883, -2.97041392326355, -5.3748602867126465, -4.4705328941345215, 2.5212044715881348, -0.38058173656463623, 0.7879346013069153, 0.5285150408744812, -3.0187501907348633], [-1.7358444929122925, 0.5283378958702087, -5.12450647354126, 1.0609910488128662, -1.6063066720962524, 3.0785791873931885, 0.7450318336486816, -0.32738474011421204, -3.161194324493408, -5.058990001678467, -2.6531214714050293, 0.3575168550014496, 2.8081135749816895, -3.6413204669952393, -3.037548780441284, -1.094720482826233], [-2.017970085144043, -0.7650266289710999, -5.312648296356201, -1.2474327087402344, -2.659816265106201, 2.490784168243408, 4.3082661628723145, 0.6065679788589478, -4.6773881912231445, -4.337398052215576, -3.778656482696533, 1.394659161567688, -0.6214448809623718, -1.371651291847229, -2.7685468196868896, -0.6969292163848877], [-1
... [2396 more characters in messages.jsonl]
~~~~

### Step 24: Astra

This pass measures simple-shape batch 14.

```execute
{"networks":["source"],"inputs":"/work/probe_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.252840518951416, 1.4727129936218262, -5.301712989807129, -2.238380193710327, -2.8176143169403076, 3.515665054321289, 0.07255074381828308, -4.697224140167236, -2.93825626373291, -5.941625595092773, -5.9715256690979, 1.9784166812896729, -1.7065598964691162, -0.36303672194480896, 2.8289265632629395, -4.223476409912109], [-2.537909984588623, 1.332943081855774, -8.238640785217285, 3.450935125350952, -5.909095764160156, -1.8680930137634277, -4.221434593200684, 4.784402847290039, -0.8152694702148438, -3.603231906890869, 2.200432300567627, -4.561814785003662, 3.6235194206237793, -9.377288818359375, -3.98275089263916, -0.046316079795360565], [-2.179521322250366, -0.8172044157981873, -3.8839659690856934, -2.541592836380005, -1.1633093357086182, 1.943163275718689, 1.9877359867095947, -1.8364671468734741, -1.210578203201294, -0.5103561282157898, -2.584022283554077, 1.554384469985962, -2.09210467338562, -0.367866575717926, -1.0344876050949097, -1.3445336818695068], [0.06712661683559418, 1.3618535995483398, -3.1958847045898438, -1.0915334224700928, -3.7363383769989014, 3.9995689392089844, -2.945589542388916, -4.758152961730957, -0.1450180560350418, -5.677679061889648, -5.275488376617432, -1.2385655641555786, -2.1518256664276123, -1.6605572700500488, 2.3524515628814697, -2.208754777908325], [-2.1778736114501953, 0.830517590045929, -5.412010192871094, 2.3372528553009033, -2.5715129375457764, 2.5684924125671387, -0.5361287593841553, 0.8595573902130127, -3.4246623516082764, -6.288882732391357, -1.8548599481582642, -0.5916489958763123, 3.1529088020324707, -3.7897403240203857, -2.509326219558716, -2.053879737854004], [-2.723064422607422, 0.4911326766014099, -4.403850078582764, 4.656632900238037, -4.282120704650879, -1.80624520778656, -3.9996087551116943, 0.06605049222707748, -1.0366339683532715, -4.603538513183594, 1.1039906740188599, -2.5861573219299316, 0.240468829870224, -5.064584732055664, -3.723536252975464, 2.619741439819336], [0.7034978270530701, 1.4980660676956177, -4.219440937042236, 0.5375484228134155, -2.7536139488220215, 3.0486369132995605, -0.5361109972000122, -0.5081769824028015, -1.2939039468765259, -4.869088649749756, -3.4464516639709473, -1.4194929599761963, -0.27064549922943115, -3.306124210357666, -1.9690566062927246, -0.3734034597873688], [-2.1922414302825928, 0.28836286067962646, -5.201406002044678, 1.0535919666290283, -0.663208544254303, 4.335408687591553, 0.9601812362670898, -1.0906473398208618, -3.0284855365753174, -5.562352657318115, -3.813091278076172, -0.5104220509529114, 2.2101805210113525, -3.996044158935547, -4.015704154968262, -1.1289702653884888], [-2.466834545135498, -1.6640775203704834, -5.881105422973633, -1.2202458381652832, -3.179439067840576, 2.0868964195251465, 4.110683917999268, 1.7479956150054932, -3.3581295013427734, -4.824471473693848, -4.024627685546875, 0.5071810483932495, -1.7250398397445679, -1.389418601989746, -4.028156757354736, -0.0967442020773887
... [2407 more characters in messages.jsonl]
~~~~

### Step 25: Astra

This pass completes the original simple-shape bank.

```execute
{"networks":["source"],"inputs":"/work/probe_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.8230700492858887, 0.013969101011753082, -4.707951068878174, -3.448490858078003, -2.1147520542144775, 2.2853360176086426, -1.4264856576919556, -7.017017364501953, -0.291131854057312, -5.246659755706787, -5.070666790008545, 2.7741615772247314, -3.2583253383636475, 2.782805919647217, 4.533838272094727, -5.979078769683838], [-2.8268864154815674, 0.21808460354804993, -7.754583358764648, 1.2810262441635132, -4.63512659072876, -2.409839630126953, -0.29673442244529724, 5.49686336517334, -2.2429399490356445, -2.460392713546753, 0.8902360796928406, -2.0180745124816895, 1.9678969383239746, -7.000678062438965, -4.277309894561768, -0.10547082871198654], [-1.8191020488739014, -0.3667434751987457, -4.698918342590332, 0.2774903476238251, -3.193133592605591, 0.03390749543905258, 1.7977622747421265, 1.9796953201293945, -2.754855155944824, -1.2251710891723633, -0.34816810488700867, -0.08956055343151093, -0.2786562144756317, -3.8168623447418213, -3.047668218612671, 0.7400016784667969], [-1.0231853723526, 1.997467279434204, -5.290463447570801, -1.321153998374939, -1.8920676708221436, 4.580766201019287, 0.5612013339996338, -5.358875274658203, -3.4022841453552246, -5.9837965965271, -6.794167995452881, 1.3288154602050781, -1.685498595237732, -2.2436728477478027, 0.8578741550445557, -2.9848220348358154], [-1.7103040218353271, 1.6884188652038574, -6.148130416870117, 4.852412223815918, -5.142185211181641, 2.4053256511688232, -2.888597011566162, 0.17715024948120117, -3.6101458072662354, -6.829821586608887, -0.8681700229644775, -2.821261167526245, 1.6241198778152466, -5.961991310119629, -2.358851671218872, 0.2515544295310974], [-0.6764205694198608, -0.24700990319252014, -1.3405604362487793, 0.7618169784545898, -1.113340139389038, -0.7655494809150696, -0.8903032541275024, 0.2961536943912506, -0.8651155233383179, -2.3322041034698486, -0.7198739647865295, -0.27719566226005554, -0.5359438061714172, -0.9432879686355591, -2.510470390319824, 0.633142352104187], [-1.0849114656448364, 1.5199061632156372, -5.669046401977539, -1.5643208026885986, -2.100986957550049, 5.730342388153076, 0.4780786335468292, -5.406791687011719, -2.7576730251312256, -7.701529502868652, -7.750357627868652, 1.0966100692749023, -0.9065888524055481, -1.9595975875854492, 0.08983157575130463, -3.4778454303741455], [-2.0324714183807373, 0.39581000804901123, -5.83237361907959, 3.089613199234009, -6.972219944000244, -0.42923372983932495, -6.071122646331787, 0.719353437423706, 2.3220672607421875, -3.8839797973632812, 0.9837395548820496, -5.549474716186523, -2.0934159755706787, -5.774911880493164, -2.2806878089904785, 2.0321238040924072], [1.3026374578475952, 2.934713125228882, -4.787735939025879, 0.5907614827156067, -4.353161334991455, 1.966578483581543, -2.14607834815979, -2.0486972332000732, -1.9338281154632568, -4.564523220062256, -2.925004005432129, -2.254638671875, -1.6937485933303833, -3.8700313568115234, 1.4038130044937134, -0.8675522804260
... [2410 more characters in messages.jsonl]
~~~~

### Step 26: Astra

I’ll separate overlapping class directions algebraically. The least-squares calculations here use only weight tensors—not probe outputs, examples, or activations.

```python
# WHY: Decompose conv3 weight statistics in fixed downstream class bases; all operands come from weights.
import numpy as np
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz"); ds=np.load("/work/directions.npz")
A=w["conv3_w"].reshape(96,-1)
b=w["conv3_b"]
norm=np.linalg.norm(A,axis=1)
features=np.column_stack([A.mean(1),b,norm])
basis={}
for key in ["linear0.25","linear0.5","linear1.0","reversepos0.25","reversepos0.5","reversepos1.0"]:
    D=ds[key].copy()
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-15
    D-=D.mean(0,keepdims=True)
    # Remove channel-common offsets so a class basis does not encode overall layer scale.
    D-=D.mean(1,keepdims=True)
    basis[key]=D
for key,D in basis.items():
    G=D@D.T
    for reg in [.03,.3]:
        decoder=np.linalg.solve(G+reg*np.trace(G)/16*np.eye(16),D)
        C=decoder@features
        C=(C-C.mean(0))/(C.std(0)+1e-12)
        # Residual of mean against bias is a weights-only comparison of folded-filter offsets.
        Q=np.column_stack([np.ones(96),b])
        residual=A.mean(1)-Q@np.linalg.lstsq(Q,A.mean(1),rcond=None)[0]
        r=decoder@residual
        r=(r-r.mean())/(r.std()+1e-12)
        # Energy of class-specific, demixed conv3 coefficient arrays.
        en=np.linalg.norm(decoder@A,axis=1)/(np.linalg.norm(decoder,axis=1)+1e-12)
        print(key,reg,"mean,bias,norm,residualMean,projectedEnergy")
        print(np.round(np.column_stack([C,r,en]),2))
```

> **Reviewer note on this step (code): allowed.** Least squares uses only weight tensors.

**Test harness** (ran the program)

~~~~text
linear0.25 0.03 mean,bias,norm,residualMean,projectedEnergy
[[-0.5  -0.1  -0.85 -0.71  3.08]
 [ 0.35  0.73 -1.09  0.94  2.55]
 [-0.42 -1.39  0.41 -1.48  2.58]
 [ 0.88 -1.42 -0.48  0.19  2.65]
 [ 1.   -0.88  0.32  0.7   2.66]
 [ 1.15 -0.14 -0.2   1.39  2.63]
 [-1.56  2.21  0.84 -0.52  2.36]
 [-0.86 -0.24  0.74 -1.26  2.36]
 [ 1.66 -0.96  0.42  1.5   2.66]
 [ 0.55 -0.14 -0.52  0.61  2.86]
 [-0.04  1.21 -0.06  0.76  2.6 ]
 [ 0.98 -0.99 -2.36  0.59  2.71]
 [-0.07 -0.3   0.89 -0.29  2.59]
 [-0.84  1.14  0.54 -0.32  2.72]
 [-2.1   0.94  2.16 -2.08  2.24]
 [-0.18  0.33 -0.75 -0.01  2.21]]
linear0.25 0.3 mean,bias,norm,residualMean,projectedEnergy
[[ 0.34 -0.92 -1.45 -0.44  3.08]
 [ 0.95 -0.13 -1.43  1.38  2.78]
 [ 0.31 -1.83 -0.28 -1.49  2.56]
 [ 0.5  -0.59 -0.    0.16  2.71]
 [ 1.43 -1.16 -0.33  1.03  2.59]
 [ 0.9  -0.1   0.09  1.32  2.57]
 [-2.13  2.63  0.24 -0.57  2.23]
 [-0.87  0.93  0.39 -0.39  2.43]
 [ 1.03 -0.73  1.36  0.85  2.58]
 [ 0.23  0.44 -0.61  0.84  2.79]
 [-0.17  0.65  0.63  0.43  2.46]
 [ 0.01  0.06 -1.45  0.08  2.79]
 [ 1.01 -0.6   0.18  0.97  2.38]
 [-1.1   0.29  1.4  -1.43  2.64]
 [-1.48  0.8   2.03 -1.5   2.38]
 [-0.95  0.26 -0.78 -1.23  2.11]]
linear0.5 0.03 mean,bias,norm,residualMean,projectedEnergy
[[-0.45 -0.13 -0.76 -0.66  3.05]
 [ 0.25  1.08 -1.11  1.03  2.58]
 [-0.19 -1.52  0.19 -1.25  2.61]
 [ 0.8  -1.23 -0.35  0.21  2.61]
 [ 1.05 -0.96  0.26  0.71  2.67]
 [ 1.39 -0.69 -0.2   1.32  2.61]
 [-1.78  2.36  0.97 -0.7   2.42]
 [-0.63 -0.45  0.7  -1.1   2.37]
 [ 1.39 -0.75  0.46  1.27  2.61]
 [ 0.54 -0.23 -0.57  0.53  2.87]
 [ 0.36  0.95 -0.22  1.08  2.57]
 [ 0.71 -0.52 -2.32  0.56  2.73]
 [-0.03 -0.25  0.56 -0.2   2.58]
 [-0.72  1.09  0.6  -0.19  2.73]
 [-2.2   0.72  2.36 -2.32  2.26]
 [-0.5   0.53 -0.56 -0.29  2.21]]
linear0.5 0.3 mean,bias,norm,residualMean,projectedEnergy
[[ 0.27 -0.85 -1.33 -0.45  3.06]
 [ 0.8   0.14 -1.4   1.41  2.79]
 [ 0.42 -1.92 -0.34 -1.32  2.6 ]
 [ 0.5  -0.44 -0.01  0.34  2.68]
 [ 1.32 -1.   -0.37  1.04  2.58]
 [ 1.08 -0.58  0.11  1.1   2.56]
 [-2.28  2.67  0.47 -0.84  2.28]
 [-0.77  0.96  0.35 -0.21  2.4 ]
 [ 0.87 -0.77  1.41  0.58  2.5 ]
 [ 0.23  0.29 -0.65  0.66  2.8 ]
 [ 0.03  0.61  0.46  0.67  2.49]
 [-0.24  0.41 -1.49  0.04  2.78]
 [ 1.16 -0.56 -0.18  1.25  2.49]
 [-1.02  0.24  1.46 -1.36  2.63]
 [-1.36  0.56  2.08 -1.56  2.43]
 [-1.02  0.24 -0.57 -1.36  2.18]]
linear1.0 0.03 mean,bias,norm,residualMean,projectedEnergy
[[-0.38 -0.16 -0.78 -0.59  3.  ]
 [ 0.06  1.39 -1.02  1.03  2.6 ]
 [ 0.06 -1.62 -0.01 -1.03  2.61]
 [ 0.72 -0.99 -0.2   0.22  2.57]
 [ 1.15 -1.04  0.2   0.72  2.66]
 [ 1.64 -1.13 -0.16  1.26  2.57]
 [-1.95  2.33  1.07 -0.83  2.47]
 [-0.38 -0.68  0.57 -0.93  2.4 ]
 [ 0.99 -0.34  0.57  1.    2.55]
 [ 0.46 -0.31 -0.52  0.36  2.85]
 [ 0.78  0.7  -0.42  1.44  2.5 ]
 [ 0.34  0.06 -2.26  0.47  2.73]
 [-0.03 -0.13  0.28 -0.12  2.57]
 [-0.52  0.97  0.54  0.02  2.71]
 [-2.12  0.25  2.52 -2.47  2.27]
 [-0.81  0.69 -0.38 -0.54  2.24]]
linear1.0 0.3 mean,bias,norm,residualMean,projectedEnergy
[[
... [4155 more characters in messages.jsonl]
~~~~

### Step 27: Astra

This pass measures texture batch 1 from the fixed bank.

```execute
{"networks":["source"],"inputs":"/work/probe_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.354794502258301, -2.2385127544403076, -6.635083198547363, -2.376307964324951, -1.0131851434707642, 1.2085167169570923, 4.847471714019775, 0.4651731848716736, -4.367054462432861, -4.9728288650512695, -3.6537771224975586, 3.422203302383423, -0.5204650163650513, 1.5485234260559082, -2.3148531913757324, -3.984950065612793], [-2.5291988849639893, -0.9009934067726135, -4.0406880378723145, -1.9257060289382935, -0.972420871257782, 0.2991895377635956, 1.6335740089416504, -0.22852614521980286, -1.7887909412384033, -2.182771921157837, -1.5660077333450317, 2.2454617023468018, -0.5175263285636902, 1.3074867725372314, -0.4265671968460083, -3.4190282821655273], [-0.49929893016815186, -0.32890868186950684, -0.657142162322998, -1.8344359397888184, -1.183242678642273, 1.4503400325775146, -1.934155821800232, -2.758700132369995, -0.14641132950782776, -3.453502655029297, -2.8478713035583496, 0.820727527141571, -0.102013498544693, 1.508489727973938, 1.3348926305770874, -3.0441160202026367], [-2.6252143383026123, -0.1158742681145668, -3.2348568439483643, -1.913183569908142, -1.0499762296676636, -0.02347659319639206, -3.2357444763183594, -3.752000570297241, 1.8485703468322754, -4.431992530822754, -2.28939151763916, 0.34897735714912415, -1.5970715284347534, 3.2076663970947266, 2.495697021484375, -5.26488733291626], [-0.2525831162929535, -1.0771973133087158, -0.7261923551559448, -1.5041534900665283, -0.1498955488204956, 0.2044844627380371, -0.6453380584716797, -1.7982475757598877, -0.7808218002319336, -4.678673267364502, -3.7574105262756348, 0.8524264693260193, -1.4512680768966675, 2.3420417308807373, -2.4145138263702393, -2.302922248840332], [-1.4851092100143433, 0.19571268558502197, -5.287078380584717, -1.6188052892684937, -1.8707433938980103, -0.6783203482627869, 1.1933550834655762, 2.990666151046753, -1.299314022064209, -1.71095609664917, -1.238662838935852, 0.6273964643478394, 0.5648526549339294, -2.914088487625122, -2.839747905731201, -2.645038604736328], [-0.18304798007011414, -0.14842262864112854, -0.8193108439445496, -1.850460410118103, -0.7341616749763489, 1.1086033582687378, -2.6083216667175293, -2.167523145675659, 1.9955832958221436, -3.0269460678100586, -2.873173952102661, -0.3923864960670471, -0.9539617300033569, 1.3161791563034058, 0.21393941342830658, -2.9980599880218506], [-0.7847483158111572, -0.7667683362960815, -0.6106237769126892, -2.6912343502044678, 0.519291341304779, -0.5778425931930542, -1.0835051536560059, -2.8669395446777344, 0.1601419746875763, -1.7239052057266235, -2.3992908000946045, 1.6826863288879395, -1.4312795400619507, 2.999288558959961, 0.9594111442565918, -3.7457451820373535], [-1.1305056810379028, -1.9840576648712158, -1.913439393043518, -4.4608869552612305, -0.819567859172821, -0.20488399267196655, 0.887320876121521, -1.4890520572662354, -0.5775991082191467, -3.245084285736084, -3.784843921661377, 2.839756965637207, -1.6734392642974854, 3.3501322269439697, -1.8218
... [2459 more characters in messages.jsonl]
~~~~

### Step 28: Astra

This pass measures texture batch 2.

```execute
{"networks":["source"],"inputs":"/work/probe_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.5515427589416504, -0.5032405257225037, -5.050539970397949, -0.11671967804431915, -2.8678653240203857, 3.201179027557373, -0.04370598495006561, 0.23917141556739807, -2.16485857963562, -9.895074844360352, -5.719822406768799, 0.6576014757156372, 2.5565719604492188, -1.7048331499099731, -5.301005840301514, -2.320329427719116], [0.23636820912361145, 0.5179498195648193, -2.077676296234131, -0.8864063620567322, -0.7081692814826965, 0.046342723071575165, -0.10466241836547852, 0.5752077102661133, -0.6625549793243408, -1.9221198558807373, -1.7253797054290771, 0.4236368238925934, 0.08327092230319977, -1.4367547035217285, -2.0138211250305176, -1.1472209692001343], [-2.188187599182129, -0.37135499715805054, -3.8484699726104736, -2.382969617843628, -0.7548254132270813, 0.3281024694442749, -0.934231162071228, -1.7355117797851562, 1.1443358659744263, -3.4768383502960205, -2.3748223781585693, 1.189179539680481, -0.9063000082969666, 2.8416223526000977, 0.7339686155319214, -4.62050199508667], [0.39097848534584045, -1.7734301090240479, 1.2409807443618774, -3.575021982192993, -1.2799046039581299, -0.4552321434020996, -3.092506170272827, -2.1479103565216064, 2.295828104019165, -1.5734105110168457, -2.5705270767211914, 0.027091562747955322, -2.5405678749084473, 2.5765843391418457, -1.1663843393325806, -2.318539619445801], [1.4641910791397095, -0.24311307072639465, 1.4112194776535034, -2.1987853050231934, -0.6327062845230103, 0.743053138256073, -2.6422228813171387, -2.550459146499634, 0.7347810864448547, -2.3459115028381348, -3.110818862915039, -0.08799231052398682, -1.3091813325881958, 0.9747763872146606, -0.023468762636184692, -1.9708538055419922], [1.5678446292877197, 0.8019086718559265, -0.1764724850654602, -1.2301148176193237, -0.058504097163677216, 0.3865711987018585, -1.906651496887207, -1.0587959289550781, -0.07344142347574234, -2.150491237640381, -2.1889376640319824, -0.024927625432610512, -0.18245962262153625, -0.45198315382003784, -1.36518394947052, -1.7367366552352905], [-2.11849308013916, 0.2734217345714569, -3.2871735095977783, -2.7433643341064453, -1.4910578727722168, 0.0643155500292778, -3.023087501525879, -4.575747966766357, 0.5212731957435608, -5.013437271118164, -3.323974370956421, 1.9926574230194092, -1.5766499042510986, 3.474458932876587, 3.35109806060791, -6.0463666915893555], [0.0034787431359291077, -2.184764862060547, 2.274339199066162, -1.944834589958191, -1.638193130493164, -0.8016993999481201, -3.309051990509033, -2.8111026287078857, 1.2183815240859985, -1.6622834205627441, -1.6707490682601929, -0.7287824153900146, -3.4457802772521973, 2.5268735885620117, -0.6040103435516357, -0.577130138874054], [-2.276324987411499, -0.631476104259491, -5.889654159545898, 0.5585921406745911, -4.13839864730835, -0.7728126645088196, 1.6566882133483887, 4.382192134857178, -3.1152570247650146, -2.1611621379852295, 0.1748528778553009, -0.8350383043289185, 0.5171021819114685, -4.169272422790527,
... [2445 more characters in messages.jsonl]
~~~~

### Step 29: Astra

The earlier class paths collapsed spatial kernels to channel sums. I’ll also examine spatially resolved reverse weight directions, since that collapse may hide important filter structure.

```python
# WHY: Form reverse, spatial weight products and compare their conv3 filter-statistic alignments.
# These are weight-derived directions, not forward activations for an image.
import numpy as np
w=np.load("/work/weights.npz")
def transpose_weight_product(V,K,groups=1):
    # V contains abstract output-space directions on an 8x8 grid.
    n,co,H,W=V.shape
    _,ci,kh,kw=K.shape
    ci*=groups
    R=np.zeros((n,ci,H,W))
    ocg=co//groups; icg=ci//groups
    for g in range(groups):
      for dy in range(kh):
       for dx in range(kw):
        shift_y=dy-kh//2; shift_x=dx-kw//2
        yo=slice(max(0,-shift_y),min(H,H-shift_y))
        xo=slice(max(0,-shift_x),min(W,W-shift_x))
        yi=slice(max(0,shift_y),min(H,H+shift_y))
        xi=slice(max(0,shift_x),min(W,W+shift_x))
        M=K[g*ocg:(g+1)*ocg,:,dy,dx]
        R[:,g*icg:(g+1)*icg,yi,xi]+=np.einsum("nohw,oi->nihw",V[:,g*ocg:(g+1)*ocg,yo,xo],M,optimize=True)
    return R
p6=np.maximum(np.maximum(w["fc2_w"],0)@w["fc1_w"],0)
A=w["conv3_w"].reshape(96,-1)
norm=np.linalg.norm(A,axis=1)
F=np.stack([w["conv3_b"]/norm,A.mean(1)/norm,norm],1)
saved={}
for anchor in ["center","uniform","corners"]:
    spatial=np.zeros((8,8))
    if anchor=="center": spatial[3:5,3:5]=.25
    elif anchor=="uniform": spatial[:]=1/64
    else: spatial[1,1]=spatial[1,6]=spatial[6,1]=spatial[6,6]=.25
    v6=p6[:,:,None,None]*spatial
    v5=np.maximum(transpose_weight_product(v6,w["conv6_w"]),0)
    v4=np.maximum(transpose_weight_product(v5,w["conv5_w"]),0)
    v3=np.maximum(v4+.5*transpose_weight_product(v4,w["conv4_w"],4),0)
    D=v3.sum((2,3))
    D/=D.sum(1,keepdims=True)
    saved[anchor]=D
    M=D@F
    M=(M-M.mean(0))/M.std(0)
    print(anchor,"columns bias/norm, mean/norm, norm")
    print(np.round(M,2))
    C=D-D.mean(0)
    C-=C.mean(1,keepdims=True)
    G=C@C.T
    dec=np.linalg.solve(G+.1*np.trace(G)/16*np.eye(16),C)
    Q=np.column_stack([np.ones(96),w["conv3_b"]])
    residual=A.mean(1)-Q@np.linalg.lstsq(Q,A.mean(1),rcond=None)[0]
    r=dec@residual
    r=(r-r.mean())/r.std()
    print("demixed mean/bias residual",np.round(r,2))
np.savez("/work/spatial_directions.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Transposed weight products of weight-derived directions; not a forward pass on an input.

**Test harness** (ran the program)

~~~~text
center columns bias/norm, mean/norm, norm
[[-0.56 -0.11 -1.39]
 [ 0.37  0.23  0.1 ]
 [-2.26 -0.04  0.41]
 [-0.69  1.74 -1.03]
 [-0.45  0.79 -0.92]
 [-0.9   1.3  -1.75]
 [ 1.66 -1.99 -0.22]
 [ 1.6  -1.53  0.7 ]
 [ 0.07  0.35  0.48]
 [ 1.12 -0.68  0.07]
 [ 1.24 -0.33  1.51]
 [ 0.38 -0.92  0.88]
 [-0.44  1.37 -0.17]
 [-0.22 -0.83  1.28]
 [-0.62  0.36  1.34]
 [-0.29  0.28 -1.28]]
demixed mean/bias residual [-0.74 -0.97 -1.94  0.33  0.69  1.6  -1.74 -0.05  1.01  0.75 -0.23  0.6
 -0.27 -0.74  0.35  1.34]
uniform columns bias/norm, mean/norm, norm
[[-0.79  0.32 -0.97]
 [-0.08  0.73  0.29]
 [-1.75 -0.44  0.87]
 [-0.56  1.18 -0.64]
 [ 0.35 -0.26 -1.34]
 [-0.78  1.62 -1.81]
 [ 2.23 -2.01 -0.44]
 [ 0.73 -0.65  0.56]
 [-0.62  0.6   0.03]
 [ 0.95 -0.44 -0.4 ]
 [ 0.84  0.21  1.53]
 [ 1.44 -1.53  1.18]
 [-0.76  1.71 -0.67]
 [-0.19 -0.69  1.02]
 [-1.04  0.16  1.52]
 [ 0.03 -0.51 -0.73]]
demixed mean/bias residual [-0.63  0.03 -2.13 -0.87  0.74  1.76 -1.27 -0.61  0.87  1.26  0.72 -0.59
  0.68 -0.24 -0.53  0.8 ]
corners columns bias/norm, mean/norm, norm
[[-0.97  0.04 -1.17]
 [ 0.29 -0.05 -0.  ]
 [-2.02 -0.19  0.84]
 [-0.54  1.22 -1.06]
 [-0.43  0.58 -0.47]
 [-0.53  1.21 -1.52]
 [ 2.09 -2.45  0.02]
 [ 1.19 -0.95 -0.46]
 [-0.65  1.05  0.  ]
 [ 1.35 -0.84 -0.38]
 [ 0.86  0.24  1.21]
 [ 0.68 -1.1   1.46]
 [-0.58  1.38 -0.44]
 [-0.2  -0.7   1.4 ]
 [-0.71  0.57  1.7 ]
 [ 0.18 -0.02 -1.14]]
demixed mean/bias residual [-1.23 -0.62 -1.75 -0.62  0.76  2.   -1.45 -0.13  0.64  0.67  0.51 -0.27
 -0.22 -0.07  0.12  1.65]

[passes left 31 of 50; replies left 61 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 30: Astra

I’ll add one final fixed probe family: smaller portraits placed in textured scenes with bodies and fur-like detail. This changes scale and context without selecting or optimizing any image by its network response.

```python
# WHY: Build fixed contextual, fur-textured scene probes without using any EXECUTE results.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(220117)
por=np.load("/work/portraits.npy").reshape(32,16,3,64,64)
coats=np.array([[.88,.86,.81],[.60,.43,.29],[.85,.79,.63],[.60,.36,.19],
 [.44,.46,.48],[.70,.51,.32],[.59,.56,.48],[.86,.83,.77],
 [.80,.73,.59],[.58,.57,.53],[.62,.40,.22],[.50,.41,.30],
 [.12,.105,.09],[.86,.80,.67],[.78,.47,.20],[.69,.58,.42]])
fluff=np.array([.15,.05,.65,.10,.40,.10,.15,.05,.95,.95,.80,.85,.05,1.,1.,.08])
cats={2,4,6,11,13}
N=128; Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
scenes=[]
for variation in range(16):
 for j in range(16):
    size=[.58,.72,.85,1.05][variation%4]
    hx=rng.uniform(-.16,.16); hy=-.32+rng.uniform(-.10,.10)
    # Backgrounds: grass, earth, cool interior and warm carpet.
    bg=np.array([[.27,.34,.17],[.47,.39,.29],[.48,.51,.52],[.61,.52,.40]])[(variation//4)%4]
    z=gaussian_filter(rng.normal(size=(3,N,N)),(0,4,4))
    z/=z.std()
    im=np.clip(bg[:,None,None]+.065*z+.05*Y,0,1)
    # A textured body and forelegs, shaded as rounded masses.
    coat=coats[j]*rng.uniform(.9,1.1)
    bodywidth=(.37 if j in cats else .43)*size
    if j in [0,10,15]: bodywidth*=1.13
    body=((X-hx)/(bodywidth))**2+((Y-.45)/(.66*size))**2
    fur=gaussian_filter(rng.normal(size=(N,N)),(.65,.25))
    fur/=fur.std()
    broad=gaussian_filter(rng.normal(size=(N,N)),3)
    broad/=broad.std()
    F=.035*fur+.035*broad
    bodycol=np.broadcast_to(coat[:,None,None],(3,N,N)).copy()
    if j in [6,11]:
        stripe=(.5+.5*np.sin(40*(X-hx)+4*np.sin(8*Y)))**7
        bodycol-=.20*stripe
    if j==7:
        spots=gaussian_filter(rng.normal(size=(N,N)),1.5)
        spots=(spots>np.quantile(spots,.80))
        bodycol[:,spots]*=.35
    if j==9:
        bodycol-=.15*(.5+.5*np.sin(40*X+7*Y))**4
    if j==12:
        bodycol+=.12*np.exp(-((Y-.75)/.25)**2)
    shade=.1*np.sqrt(np.maximum(0,1-np.minimum(body,1)))-.10*np.maximum(X-hx,0)
    mask=np.clip((1-body)*15+.5+fluff[j]*fur*.6,0,1)
    im=im*(1-mask)+np.clip(bodycol+F+shade,0,1)*mask
    for side in [-1,1]:
        leg=((X-hx-side*bodywidth*.50)/(bodywidth*.28))**2+((Y-.74)/(.31*size))**2
        lm=np.clip((1-leg)*15+.5,0,1)
        lc=coat*.86
        if j in [0,2,7]: lc=np.array([.84,.81,.75])
        if j==12: lc=np.array([.48,.28,.13])
        im=im*(1-lm)+(lc[:,None,None]+F*.7)*lm
    # Resample a prebuilt portrait into the scene, including its ears.
    px=(X-hx)/size
    py=(Y-hy)/size
    gy=(py+1)*31.5; gx=(px+1)*31.5
    src=(por[variation,j]+2)/4
    head=np.array([map_coordinates(src[c],[gy,gx],order=1,mode="nearest") for c in range(3)])
    hm=np.clip((1-(px/.88)**2-((py+.06)/1.03)**2)*15+.5,0,1)
    # Blend edges with fur-like radial irregularity, leaving facial features intact.
    radial=np.arctan2(py+.04,px)
    radius=np.sqrt(px**2+(py+.04)**2)
    fringe=np.sin(83*radial+6*radius)+.5*np.sin(149*radial-12*radius)
    hm=np.clip(hm+.09*fluff[j]*fringe*(hm>0)*(hm<1),0,1)
    im=im*(1-hm)+head*hm
    # Fine directional fur texture on the head, stronger for long-haired breeds.
    safe=(radius<.72)&(radius>.30)
    texture=.016*(1+fluff[j])*np.sin(100*radial+26*radius+2*broad)
    im+=texture*safe*hm
    # Vary camera softness, exposure and final pixel sampling.
    im=gaussian_filter(im,(0,.45+.15*(variation%3),.45+.15*(variation%3)))
    im=np.clip(im*rng.uniform(.92,1.08)+rng.normal(0,.006,im.shape),0,1)
    gy2,gx2=np.mgrid[0:N-1:64j,0:N-1:64j]
    small=np.array([map_coordinates(im[c],[gy2,gx2],order=1) for c in range(3)])
    scenes.append((small-.5)/.25)
scenes=np.array(scenes,np.float32)
np.save("/work/scenes.npy",scenes)
for b in range(16): np.save(f"/work/scene_{b:02d}.npy",scenes[b*16:(b+1)*16])
print("Saved",scenes.shape,"range",scenes.min(),scenes.max())
```

> **Reviewer note on this step (code): allowed.** Fixed scene probes built without using EXECUTE results.

**Test harness** (ran the program)

~~~~text
Saved (256, 3, 64, 64) range -2.0 2.0

[passes left 31 of 50; replies left 60 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 31: Astra

This pass evaluates contextual-scene variation 0.

```execute
{"networks":["source"],"inputs":"/work/scene_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4267001152038574, 3.138739824295044, -4.423158645629883, -1.3634681701660156, -6.185004711151123, 0.9081737995147705, -5.976855278015137, -4.051884174346924, 3.25850510597229, -3.2568740844726562, -2.8970470428466797, -3.4779016971588135, -4.981190204620361, -3.373115062713623, 3.45925235748291, -2.5962471961975098], [-0.23449109494686127, 6.140133380889893, -10.655203819274902, 2.1652464866638184, -4.9763994216918945, 1.2555285692214966, -3.6458253860473633, -1.660128116607666, -4.6536383628845215, -7.372549057006836, -1.7469167709350586, -2.329209327697754, 2.2032315731048584, -7.628932952880859, 2.6679916381835938, -5.381199836730957], [0.5254196524620056, 1.5638922452926636, -2.5596535205841064, 3.6899871826171875, -8.528970718383789, -1.4678882360458374, -7.050971031188965, -2.753049612045288, -0.6837786436080933, -1.139892578125, 1.5988422632217407, -6.363168716430664, -5.541942119598389, -7.40117883682251, -0.5601313710212708, 5.339825630187988], [-3.0460338592529297, 2.7510592937469482, -9.149446487426758, 5.636360168457031, -8.392621994018555, -3.071056365966797, -7.026738166809082, 1.8188401460647583, -1.70888090133667, -2.2600584030151367, 5.346861839294434, -6.580476760864258, 1.1171984672546387, -10.201346397399902, -0.19974882900714874, 0.22970178723335266], [-0.473016619682312, -0.5338201522827148, -0.9438304901123047, -2.2770326137542725, 1.6353410482406616, -0.7564184665679932, 0.6040043830871582, -1.015990972518921, -0.9935128688812256, -0.1566150188446045, -1.4332808256149292, 1.2328593730926514, -1.3556891679763794, 0.4779626131057739, -0.9377142190933228, -2.474191188812256], [-0.5028484463691711, 5.372979164123535, -10.646607398986816, 3.296010732650757, -6.767223834991455, 0.41966521739959717, -4.751443862915039, -0.14772570133209229, -4.353028297424316, -6.357527732849121, 0.12498942762613297, -3.931288719177246, 2.2415618896484375, -8.613458633422852, 2.3158302307128906, -4.039429664611816], [-0.46117842197418213, 0.7120910882949829, -2.832843780517578, -2.322723388671875, 0.41511785984039307, 0.20871582627296448, 0.6320196390151978, -1.8884683847427368, -1.4426991939544678, -1.2413898706436157, -2.3710291385650635, 2.105865478515625, -1.462675929069519, 0.3416249752044678, 0.8935388326644897, -3.3926353454589844], [3.631904363632202, 5.160909652709961, -7.010652542114258, 0.7788103222846985, -5.073966026306152, 1.986932635307312, -3.5099987983703613, -0.6000964641571045, -1.8655296564102173, -4.952574729919434, -3.1603498458862305, -3.7345569133758545, -1.0582467317581177, -7.758839130401611, 0.05673383176326752, -1.6556073427200317], [0.8671132326126099, 5.198570251464844, -8.1650390625, -4.348062515258789, -6.591222286224365, 2.9873085021972656, -5.492831707000732, -9.35140609741211, 1.7002252340316772, -6.755185127258301, -7.7762770652771, -1.450739860534668, -7.053718090057373, -2.8436684608459473, 8.007083892822266, -7.561832904815674], [-1.406277
... [2382 more characters in messages.jsonl]
~~~~

### Step 32: Astra

This pass evaluates contextual-scene variation 1.

```execute
{"networks":["source"],"inputs":"/work/scene_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.30546432733535767, 3.5518853664398193, -6.088364601135254, -2.256344795227051, -6.020110130310059, 0.9776739478111267, -6.014885902404785, -5.995241165161133, 3.6520071029663086, -4.279270172119141, -3.7952017784118652, -2.496415615081787, -5.759617805480957, -1.844131350517273, 5.64407205581665, -5.1859636306762695], [-3.60174822807312, 5.70102071762085, -10.169405937194824, -1.3452600240707397, -4.879875183105469, 2.1249091625213623, -5.303578853607178, -9.02601432800293, -1.7490465641021729, -9.05329418182373, -5.237003803253174, 0.5101117491722107, -2.733804225921631, -1.7767244577407837, 8.951951026916504, -9.784255981445312], [-4.787874698638916, -2.6253528594970703, -4.386774063110352, 2.227182149887085, -9.84571361541748, -5.135273456573486, -7.718461036682129, -1.0019627809524536, 1.433530569076538, 2.6487605571746826, 7.247500896453857, -7.123569011688232, -7.981574535369873, -7.646781921386719, -1.7220607995986938, 5.765872001647949], [-3.390864133834839, 6.539706707000732, -12.5148344039917, 6.068392276763916, -8.742539405822754, -1.5127692222595215, -8.540594100952148, -2.323021173477173, -2.8125507831573486, -7.067414283752441, 2.703448534011841, -5.897140026092529, 0.7420066595077515, -9.428977966308594, 4.260499000549316, -3.6600310802459717], [-1.3393523693084717, 1.1681153774261475, -3.8811419010162354, -1.8103007078170776, 0.6512880921363831, -0.9982401132583618, -0.20106574892997742, -2.4300315380096436, 0.13074439764022827, -1.3355070352554321, -1.6874743700027466, 1.0732803344726562, -3.0924201011657715, 0.6834332346916199, 1.5216447114944458, -3.765756368637085], [-0.22682468593120575, 6.81902551651001, -9.055691719055176, 0.14694684743881226, -8.645556449890137, 2.3731613159179688, -8.064558029174805, -9.772603988647461, -0.1811707764863968, -9.259246826171875, -5.552717685699463, -4.14684534072876, -6.244943141937256, -6.066356658935547, 8.772080421447754, -5.307938098907471], [-1.9013962745666504, -0.6460133194923401, -2.2511746883392334, -2.711940050125122, 0.9278244376182556, -0.7703306674957275, 0.7587176561355591, -1.7956163883209229, -0.6959208250045776, 0.7636612057685852, -1.014536738395691, 2.1874380111694336, -2.4633560180664062, 1.0986535549163818, 0.30901139974594116, -3.2084412574768066], [0.45433348417282104, 4.028772354125977, -7.6068291664123535, 1.9019784927368164, -7.220953464508057, -0.37748828530311584, -6.15485143661499, -0.7422582507133484, 1.8328922986984253, -3.2143635749816895, -0.06891472637653351, -5.063470840454102, -2.966888427734375, -6.512726306915283, 1.972310185432434, -1.5389498472213745], [-0.43345004320144653, 3.76186466217041, -7.074044227600098, -2.6692779064178467, -7.093926429748535, 0.2507994472980499, -7.474677562713623, -6.9574384689331055, 5.300435543060303, -4.765743255615234, -4.08259916305542, -3.4164247512817383, -7.688334941864014, -1.8872711658477783, 6.7386698722839355, -5.93258810043335], [-3.44587469
... [2365 more characters in messages.jsonl]
~~~~

### Step 33: Astra

This pass evaluates contextual-scene variation 2.

```execute
{"networks":["source"],"inputs":"/work/scene_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.2797534465789795, 2.0964999198913574, -5.846922874450684, -2.0443990230560303, -4.007136821746826, -0.0729447677731514, -5.2973551750183105, -6.552947998046875, 2.582152843475342, -4.886456489562988, -2.763089656829834, -0.2649352550506592, -4.636056900024414, 1.4810998439788818, 6.4196038246154785, -6.7779860496521], [-2.7397451400756836, 4.3596367835998535, -8.455409049987793, -2.344202995300293, -5.393664360046387, 2.0251288414001465, -5.535558700561523, -8.690656661987305, 0.34281057119369507, -7.310921669006348, -5.0127034187316895, -0.5662382245063782, -4.368615627288818, -1.3522508144378662, 8.668179512023926, -8.419389724731445], [-5.212412357330322, -2.9354796409606934, -3.1273584365844727, 1.9833554029464722, -9.227880477905273, -4.4846906661987305, -7.504820346832275, -2.905254602432251, 0.795905590057373, 3.377129316329956, 6.418797016143799, -6.633299350738525, -9.457745552062988, -6.6769304275512695, -2.148263692855835, 6.763403415679932], [-2.47029709815979, 5.461357116699219, -9.976898193359375, 4.125635147094727, -7.506120681762695, -1.6586424112319946, -7.532065391540527, -3.010500192642212, -1.0867573022842407, -5.270488739013672, 1.8129292726516724, -5.123034477233887, -1.438815712928772, -7.153534412384033, 4.622190952301025, -2.883305788040161], [-1.1743957996368408, -0.6536732912063599, -1.243439793586731, -2.0325698852539062, 4.815148830413818, -1.9953900575637817, 0.20954179763793945, -2.0958337783813477, -1.277686595916748, -0.31907418370246887, -1.892008662223816, 0.4030269682407379, -2.1166539192199707, 0.9304937124252319, -0.9779695272445679, -3.8531975746154785], [-1.6824517250061035, 4.492761135101318, -8.125157356262207, 1.5286916494369507, -4.963155746459961, 1.036281943321228, -4.869760513305664, -3.6579339504241943, 0.04629417508840561, -5.613236427307129, -1.394187569618225, -2.7487404346466064, -1.3187958002090454, -4.369959354400635, 3.910658359527588, -4.349125862121582], [-2.1955742835998535, 1.4455283880233765, -5.182216644287109, -4.689408302307129, -1.9954832792282104, 1.6683088541030884, -1.9529411792755127, -7.121133804321289, 0.5145894289016724, -4.5184478759765625, -5.636277198791504, 2.432431697845459, -3.8451879024505615, 2.169614791870117, 5.826187610626221, -7.802633285522461], [0.8463037014007568, 2.652477979660034, -4.814975738525391, -2.9749510288238525, -4.34345817565918, 0.8493340015411377, -4.144448280334473, -3.7849714756011963, 3.4003076553344727, -2.5735397338867188, -3.5687239170074463, -1.605341911315918, -4.887315273284912, -1.162225604057312, 3.186460494995117, -4.246677398681641], [-3.211805820465088, 2.0200462341308594, -6.771649360656738, -2.2858150005340576, -6.880146503448486, 0.04351979121565819, -7.581813335418701, -7.308069229125977, 4.9188361167907715, -5.453271389007568, -2.8693501949310303, -2.7249858379364014, -6.9316511154174805, 0.5309945344924927, 7.399092197418213, -6.43544864654541], [-0.735781908
... [2375 more characters in messages.jsonl]
~~~~

### Step 34: Astra

This pass evaluates contextual-scene variation 3.

```execute
{"networks":["source"],"inputs":"/work/scene_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.592747449874878, 0.13456860184669495, 0.3708016276359558, -3.8495495319366455, -3.7214901447296143, 1.5238629579544067, -6.499518394470215, -5.674295902252197, 5.377911567687988, -4.246925354003906, -5.459773540496826, -2.2850871086120605, -5.331733226776123, 1.7437241077423096, 2.2082974910736084, -3.318291187286377], [-3.981943368911743, 4.2861857414245605, -8.1364164352417, -2.3500583171844482, -2.8181424140930176, 2.5180718898773193, -4.359086990356445, -10.293841361999512, -2.3259732723236084, -9.021801948547363, -6.6598734855651855, 1.7521055936813354, -2.6744744777679443, -0.0011418536305427551, 9.196576118469238, -9.930673599243164], [-4.907933235168457, -7.0988030433654785, 0.9441841840744019, -4.218839645385742, 0.20458027720451355, -3.0489840507507324, 0.0477578341960907, -3.6552045345306396, -1.4775620698928833, 3.059386968612671, 0.0045507922768592834, -0.6720642447471619, -10.134024620056152, 3.1054258346557617, -3.6741678714752197, 1.496277928352356], [-4.746915817260742, 6.073798656463623, -10.521489143371582, 7.01821231842041, -5.911407470703125, -0.6492885947227478, -8.235326766967773, -5.116029739379883, -3.5335419178009033, -8.517426490783691, 1.1607587337493896, -3.6279654502868652, 0.4243665933609009, -7.720010757446289, 2.9958839416503906, -3.2727785110473633], [-3.292426824569702, -4.329091548919678, 1.3215080499649048, -7.768519878387451, 13.194076538085938, -4.561012268066406, 0.06929150223731995, -9.417781829833984, -4.714028835296631, 1.5118844509124756, -7.089528560638428, 3.371689558029175, -8.955262184143066, 3.5872836112976074, -1.9528855085372925, -9.958900451660156], [-3.7354891300201416, 1.2287172079086304, -4.947530269622803, 0.9903608560562134, -5.0933122634887695, 0.7598568797111511, -6.128154754638672, -5.510003089904785, 1.0854638814926147, -5.774378776550293, -1.004634141921997, -1.933296799659729, -2.816133499145508, -0.43888092041015625, 4.782219409942627, -3.3141238689422607], [-4.108495712280273, -2.8850607872009277, -1.7202178239822388, -6.654619216918945, 7.210866928100586, -3.014721393585205, 1.0960496664047241, -6.787503242492676, -2.0612051486968994, 1.0573813915252686, -4.572959899902344, 4.8365349769592285, -6.218410491943359, 4.538716793060303, 0.8669615387916565, -8.560127258300781], [-1.9802913665771484, -0.22513443231582642, -3.464993476867676, -2.525073766708374, -5.384976863861084, -0.9890305995941162, -6.45693302154541, -3.2577760219573975, 5.130627632141113, -0.26429441571235657, -0.050366781651973724, -2.730672597885132, -5.43281888961792, -0.541579008102417, 3.70849871635437, -3.198808431625366], [-0.22441719472408295, 1.2294679880142212, -3.111504554748535, -3.360175132751465, -4.650754928588867, 1.9618885517120361, -5.277506351470947, -6.00649356842041, 4.073978900909424, -3.9667508602142334, -4.603347301483154, -2.1074092388153076, -5.4427995681762695, -0.007608421146869659, 4.6241068840026855, -4.130917549133301]
... [2386 more characters in messages.jsonl]
~~~~

### Step 35: Astra

This pass evaluates contextual-scene variation 4.

```execute
{"networks":["source"],"inputs":"/work/scene_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8690478801727295, 4.478696346282959, -6.330906391143799, 0.6055935621261597, -4.043004035949707, 4.52296781539917, -2.458908796310425, -3.5834248065948486, -1.8127855062484741, -7.283662796020508, -6.0779547691345215, -2.452744245529175, -1.7900571823120117, -5.617057800292969, 0.07486771047115326, -2.2528364658355713], [-2.0266168117523193, 6.2131266593933105, -10.709771156311035, 2.955517292022705, -5.276995658874512, 1.1349653005599976, -5.497212886810303, -3.821291923522949, -3.260279655456543, -8.055299758911133, -1.3543492555618286, -2.7904367446899414, 0.7236670255661011, -6.071170330047607, 4.528406143188477, -5.8876471519470215], [-1.8031905889511108, -0.32936903834342957, -1.0944182872772217, 3.7726876735687256, -5.662239074707031, -0.23892128467559814, -5.230793476104736, -2.728257894515991, -0.8247869610786438, -1.845106840133667, 1.5710517168045044, -4.66277551651001, -3.7034525871276855, -4.0437774658203125, -1.4425976276397705, 4.941781044006348], [-2.844897985458374, 3.3775603771209717, -8.368171691894531, 5.894975662231445, -7.470584392547607, -2.0386595726013184, -6.906802654266357, -0.02973024547100067, -2.0796241760253906, -3.6547155380249023, 3.9175171852111816, -5.458658695220947, 0.6408628821372986, -8.593306541442871, 0.6418067812919617, -0.013399593532085419], [-1.8379533290863037, -1.1758564710617065, -1.157947063446045, -1.8614567518234253, 6.316393852233887, -0.8316428065299988, 0.7455273866653442, -2.981919527053833, -2.8792572021484375, -1.3905619382858276, -3.5576975345611572, 0.37650516629219055, -2.179535150527954, -0.1142231822013855, -2.65582013130188, -4.1974196434021], [-2.089766025543213, 4.122631072998047, -7.219037055969238, 1.8313467502593994, -4.420721054077148, 2.887727975845337, -4.25962495803833, -5.192506790161133, -4.113722801208496, -7.878354549407959, -3.3437576293945312, -0.8628196716308594, 0.5337923169136047, -3.824643135070801, 4.728355407714844, -5.107418537139893], [-1.6828937530517578, 0.25816863775253296, -2.7328989505767822, -1.1790494918823242, 3.498425245285034, 0.2489088475704193, 0.8417636156082153, -2.5682663917541504, -2.4334635734558105, -2.2982254028320312, -3.1414103507995605, 1.4701237678527832, -1.1273280382156372, -0.09343376755714417, -0.3494277596473694, -4.14396333694458], [0.23795145750045776, 3.206615447998047, -6.23436975479126, 2.1783628463745117, -2.936239242553711, 1.3914315700531006, -1.3460403680801392, 0.7020232081413269, -2.4091415405273438, -3.474681854248047, -0.9841776490211487, -2.351783514022827, 0.5111196041107178, -5.743053436279297, -1.1384539604187012, -1.0983999967575073], [2.2623157501220703, 4.646730422973633, -7.35567045211792, -1.786052942276001, -6.0201029777526855, 3.2862915992736816, -5.116980075836182, -4.662437915802002, 2.451704502105713, -6.264705181121826, -5.923486709594727, -4.172612190246582, -4.385957717895508, -4.925112724304199, 2.635488271713257, -3.810511827468872], 
... [2400 more characters in messages.jsonl]
~~~~

### Step 36: Astra

This pass evaluates contextual-scene variation 5.

```execute
{"networks":["source"],"inputs":"/work/scene_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6136600971221924, 1.73726487159729, -3.5959465503692627, -2.1235764026641846, -5.374225616455078, 1.9384530782699585, -5.914421081542969, -6.0960588455200195, 4.203701019287109, -5.450008392333984, -4.624300003051758, -2.295909881591797, -5.07429838180542, 0.27957916259765625, 4.676107883453369, -4.120985507965088], [-3.7279469966888428, 5.797970294952393, -9.891681671142578, -0.28347837924957275, -5.637537956237793, 1.7081552743911743, -6.494297027587891, -9.086201667785645, -1.0271679162979126, -9.289776802062988, -4.51988410949707, -0.7983001470565796, -3.248805046081543, -2.073808431625366, 9.338800430297852, -8.789878845214844], [-3.9165685176849365, -3.4610700607299805, -1.2918622493743896, 1.1068427562713623, -8.796465873718262, -3.647643566131592, -6.564574241638184, -2.4034063816070557, 0.5811108350753784, 2.413722276687622, 5.019347667694092, -6.539155006408691, -9.043872833251953, -5.141702175140381, -2.2364301681518555, 7.155031681060791], [-3.1022913455963135, 5.5043721199035645, -11.227328300476074, 7.848815441131592, -8.756492614746094, -1.5886696577072144, -8.997392654418945, -1.3331704139709473, -3.1275320053100586, -6.279447555541992, 3.8614392280578613, -6.971253871917725, 0.937082052230835, -10.650384902954102, 1.7218754291534424, -0.836005687713623], [-2.5807394981384277, -1.2745932340621948, -1.7993580102920532, -2.268112897872925, 5.235825538635254, -1.9378732442855835, 0.4150714576244354, -3.438406467437744, -1.4374029636383057, -1.5879254341125488, -2.8937056064605713, 1.2635712623596191, -2.797053575515747, 2.823143720626831, -0.34444528818130493, -5.174002170562744], [-1.833327054977417, 4.944997310638428, -8.586671829223633, 2.16176700592041, -3.994809865951538, 1.86544668674469, -4.398159027099609, -4.157661437988281, -2.844897508621216, -7.38258171081543, -2.160796642303467, -2.035735845565796, 0.3935686945915222, -4.441723823547363, 4.2667341232299805, -5.2163920402526855], [-2.0040805339813232, -0.7450313568115234, -2.4249191284179688, -1.2493247985839844, 3.109337329864502, -0.6081905364990234, 1.288453459739685, -1.4739859104156494, -1.9611977338790894, -1.9291120767593384, -2.0923802852630615, 1.1594502925872803, -1.0200676918029785, 1.2077031135559082, -1.1191872358322144, -3.313432455062866], [1.800949215888977, 5.16262674331665, -8.374263763427734, 2.878129720687866, -5.677410125732422, 2.4625024795532227, -4.444334506988525, -0.7755448222160339, -0.44239890575408936, -6.931730270385742, -3.177755832672119, -4.81493616104126, -1.1727222204208374, -7.582940578460693, -0.6378946900367737, -1.4699560403823853], [0.7874411940574646, 5.772523403167725, -8.811622619628906, -0.724920928478241, -8.01414966583252, 3.1503279209136963, -7.032781600952148, -6.713382720947266, 2.2851877212524414, -7.806171417236328, -5.652978897094727, -4.755571365356445, -5.728175640106201, -5.551451206207275, 5.717263221740723, -4.557301044464111], [-2.26819276809692
... [2377 more characters in messages.jsonl]
~~~~

### Step 37: Astra

The folded batch-normalization offsets provide another weight-only clue: unchanged downstream biases encode information about the original feature means. I’ll examine that consistency, allowing for unknown learned BN shifts.

```python
# WHY: Solve folded-BN offset equations using weights alone to estimate original channel-scale statistics.
# No input, recorded logits, or actual hidden activations enter these least-squares problems.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
B2=w["conv2_w"].sum((2,3)); B4=a["B4"]; B5=a["B5"]; B6=a["B6"]
print("Folded offset consistency for unchanged layers:")
for name,B,b,prior in [
    ("conv2",B2,w["conv2_b"],.3),
    ("conv4",B4,w["conv4_b"],.8),
    ("conv5",B5,w["conv5_b"],1.),
    ("conv6",B6,w["conv6_b"],.4)]:
    for reg in [.01,.1,.3]:
        R=np.vstack([B,reg*np.eye(B.shape[1])])
        target=np.r_[-b,reg*np.full(B.shape[1],prior)]
        mu=lsq_linear(R,target,bounds=(.01,4.),tol=1e-10).x
        err=b+B@mu
        print(name,reg,"mean,std,range",np.round([mu.mean(),mu.std(),mu.min(),mu.max()],3),
              "offset residual RMS",round(np.sqrt(np.mean(err**2)),4))
# Joint original pre-residual and post-residual means: positive residual blocks tend to add a modest offset.
saved={}
for reg in [.03,.1,.3]:
    n=96
    R=np.block([[B4,np.zeros((96,96))],
                [np.zeros((128,96)),B5],
                [-reg*np.eye(n),reg*np.eye(n)],
                [reg*.3*np.eye(n),np.zeros((n,n))]])
    target=np.r_[-w["conv4_b"],-w["conv5_b"],np.full(n,.2*reg),np.full(n,.8*reg*.3)]
    z=lsq_linear(R,target,bounds=(.01,4.),tol=1e-10).x
    m3,m4=z[:96],z[96:]
    saved[f"mean3_{reg}"]=m3
    saved[f"mean4_{reg}"]=m4
    print("joint",reg,"m3",np.round([m3.mean(),m3.std(),m3.min(),m3.max()],3),
          "RMS4",np.sqrt(np.mean((w["conv4_b"]+B4@m3)**2)),
          "RMS5",np.sqrt(np.mean((w["conv5_b"]+B5@m4)**2)))
    for kind in ["center","uniform","corners"]:
        D=np.load("/work/spatial_directions.npz")[kind]
        zc=D@m3
        print(kind,"original mean alignment z",np.round((zc-zc.mean())/zc.std(),2))
np.savez("/work/folded_mean_estimates.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Solves folded-BN offset equations using only weights and biases.

**Test harness** (ran the program)

~~~~text
Folded offset consistency for unchanged layers:
conv2 0.01 mean,std,range [0.284 0.118 0.063 0.525] offset residual RMS 0.0632
conv2 0.1 mean,std,range [0.284 0.115 0.069 0.52 ] offset residual RMS 0.0632
conv2 0.3 mean,std,range [0.285 0.103 0.099 0.491] offset residual RMS 0.0638
conv4 0.01 mean,std,range [0.501 0.246 0.01  1.047] offset residual RMS 0.0265
conv4 0.1 mean,std,range [0.525 0.204 0.01  0.997] offset residual RMS 0.0287
conv4 0.3 mean,std,range [0.56  0.161 0.01  0.944] offset residual RMS 0.0459
conv5 0.01 mean,std,range [0.579 0.393 0.01  1.703] offset residual RMS 0.0492
conv5 0.1 mean,std,range [0.587 0.325 0.01  1.419] offset residual RMS 0.051
conv5 0.3 mean,std,range [0.62  0.191 0.271 1.21 ] offset residual RMS 0.0719
conv6 0.01 mean,std,range [0.281 0.182 0.01  0.856] offset residual RMS 0.0121
conv6 0.1 mean,std,range [0.278 0.138 0.01  0.691] offset residual RMS 0.0144
conv6 0.3 mean,std,range [0.281 0.08  0.074 0.521] offset residual RMS 0.0253
joint 0.03 m3 [0.502 0.241 0.01  1.046] RMS4 0.026532245248534626 RMS5 0.049195133641024055
center original mean alignment z [-0.2   0.49  0.89  0.96 -0.32  0.85 -1.81 -0.99  1.65 -2.02 -0.49 -0.72
 -0.09  0.85  0.78  0.18]
uniform original mean alignment z [-0.02  0.61  0.39  0.71 -1.01  0.88 -1.95 -1.01  1.51 -1.46  0.11 -1.36
  0.6   0.64  1.12  0.24]
corners original mean alignment z [ 0.3   0.44  0.92  0.78 -0.41  0.89 -2.21 -0.7   1.41 -1.72  0.07 -1.25
 -0.25  0.47  1.06  0.21]
joint 0.1 m3 [0.512 0.209 0.01  1.03 ] RMS4 0.029975638006881605 RMS5 0.050699401838771724
center original mean alignment z [ 0.09  0.16  1.21  0.4  -0.13  0.78 -1.36 -1.19  1.3  -2.29 -0.87 -0.1
 -0.28  1.34  0.95 -0.02]
uniform original mean alignment z [ 0.29  0.72  0.86  0.09 -0.72  0.66 -1.28 -1.33  1.44 -1.98 -0.69 -0.8
  0.15  0.85  1.54  0.19]
corners original mean alignment z [ 0.61  0.47  1.36  0.11 -0.25  1.03 -1.56 -1.05  1.13 -2.07 -0.6  -0.61
 -0.53  0.99  1.15 -0.16]
joint 0.3 m3 [0.508 0.204 0.01  0.931] RMS4 0.041990929597227 RMS5 0.06441741495067654
center original mean alignment z [ 0.34  0.07  0.96  0.41 -0.1   0.92 -1.13 -1.38  1.32 -2.19 -1.15  0.03
 -0.34  1.46  0.81 -0.04]
uniform original mean alignment z [ 0.58  0.95  0.68  0.05 -0.52  0.75 -1.11 -1.52  1.56 -1.75 -1.28 -0.66
  0.03  0.66  1.38  0.19]
corners original mean alignment z [ 0.83  0.59  1.15 -0.06 -0.26  1.23 -1.37 -1.32  1.24 -1.81 -0.99 -0.47
 -0.53  1.03  1.   -0.29]

[passes left 25 of 50; replies left 53 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 38: Astra

I’ll compare conv3 with those offset-derived statistics using analytic Gaussian filter-moment proxies. These are distributional, weight-only diagnostics—not activations evaluated for any particular input—and depend on the stated approximations.

```python
# WHY: Construct analytic covariance and filter-threshold diagnostics from weights and folded offsets only.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
from numpy.polynomial.hermite import hermgauss
w=np.load("/work/weights.npz")
B2=w["conv2_w"].sum((2,3))
R=np.vstack([B2,.1*np.eye(32)])
mu1=lsq_linear(R,np.r_[-w["conv2_b"],np.full(32,.03)],bounds=(.01,4.)).x
beta2=w["conv2_b"]+B2@mu1
K1=w["conv1_w"]; A2=w["conv2_w"].reshape(64,-1); A3=w["conv3_w"]
# Gaussian covariance of first-layer filter directions at all conv2 patch positions.
coords=np.array([(y,x) for y in range(5) for x in range(3)])
filtercoords=np.array([(y,x) for y in range(3) for x in range(5)])
flat1=K1.reshape(32,3,15)
D=np.load("/work/spatial_directions.npz")["center"]
mu3old=np.load("/work/folded_mean_estimates.npz")["mean3_0.1"]
def relu_cov_from_corr(rho,mean):
    rho=np.clip(rho,-1,1)
    return np.outer(mean,mean)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)
results={}
for length in [.3,1.,2.,4.]:
    channelcov=np.full((3,3),.75); np.fill_diagonal(channelcov,1.)
    covs={}
    for dy in range(-4,5):
      for dx in range(-2,3):
        delta=filtercoords[:,None,:]-filtercoords[None,:,:]+np.array([2*dy,2*dx])
        pixcov=np.exp(-np.sum(delta**2,axis=2)/(2*length**2))
        C=np.einsum("aci,cd,ij,bdj->ab",flat1,channelcov,pixcov,flat1,optimize=True)
        covs[dy,dx]=C
    sd=np.sqrt(np.maximum(1e-15,np.diag(covs[0,0])))
    C1=np.empty((32,15,32,15))
    for p,cp in enumerate(coords):
      for q,cq in enumerate(coords):
        rho=covs[tuple(cp-cq)]/np.outer(sd,sd)
        C1[:,p,:,q]=relu_cov_from_corr(rho,mu1)
    C1=C1.reshape(480,480)
    Cpre2=A2@C1@A2.T
    sd2=np.sqrt(np.maximum(1e-15,np.diag(Cpre2)))
    t=beta2/sd2
    mu2=sd2*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta2*ndtr(t)
    print("pixel correlation length",length,"mu2 mean,std,range",np.round([mu2.mean(),mu2.std(),mu2.min(),mu2.max()],4))
    # Bias/mean balance is a linear statistic of conv3 coefficients.
    center=w["conv3_b"]+np.einsum("oihw,i->o",A3,mu2)
    sd3=np.sqrt(np.einsum("oihw,i->o",A3*A3,(1.46*mu2)**2)+1e-12)
    ratio=center/sd3
    # Positive-part expectation of a Gaussian filter coefficient model.
    mom=sd3*np.exp(-ratio*ratio/2)/np.sqrt(2*np.pi)+center*ndtr(ratio)
    for multiplier in [1.,2.,4.]:
        # Sensitivity to unmodelled input covariance, not calibration to observed behavior.
        s=sd3*multiplier
        gh,gw=hermgauss(36); zz=gh*np.sqrt(2); ww=gw/np.sqrt(np.pi)
        # Max-pool proxy: four Gaussian variables with correlation 0.5.
        # Integrate the independent maximum density with a fixed quadrature grid.
        grid=np.linspace(-7,7,361); step=grid[1]-grid[0]
        dens=4*ndtr(grid)**3*np.exp(-grid*grid/2)/np.sqrt(2*np.pi)*step
        shift=(zz[:,None]+grid[None,:])/np.sqrt(2)
        pooled=np.einsum("oab,a,b->o",np.maximum(center[:,None,None]+s[:,None,None]*shift,0),ww,dens)
        delta=np.log((pooled+.03)/(mu3old+.03))
        score=D@delta
        score=(score-score.mean())/score.std()
        results[f"L{length}_s{multiplier}"]=score
        print("  covariance scale",multiplier,"class log-ratio z",np.round(score,2))
np.savez("/work/moment_diagnostics.npz",**results)
```

> **Reviewer note on this step (code): allowed.** Analytic Gaussian moment propagation under assumed statistics, with no concrete input and no fit to behavior.

**Test harness** (ran the program)

~~~~text
pixel correlation length 0.3 mu2 mean,std,range [0.1622 0.0515 0.0703 0.2919]
  covariance scale 1.0 class log-ratio z [-0.7   0.44 -2.56  0.13 -0.28 -0.1   0.85  1.05  0.25  1.52  1.28 -0.22
  0.72 -1.24 -0.78 -0.35]
  covariance scale 2.0 class log-ratio z [-0.7   0.36 -2.44  0.16 -0.19 -0.31  0.84  1.11 -0.05  1.6   1.36 -0.17
  0.74 -1.3  -0.77 -0.25]
  covariance scale 4.0 class log-ratio z [-0.54  0.26 -2.16 -0.04 -0.05 -0.57  1.02  1.32 -0.38  1.75  1.29 -0.1
  0.64 -1.36 -0.81 -0.28]
pixel correlation length 1.0 mu2 mean,std,range [0.2104 0.0672 0.0899 0.3842]
  covariance scale 1.0 class log-ratio z [-0.68  0.49 -2.51  0.37 -0.35  0.24  0.45  0.66  0.44  1.6   1.23 -0.48
  1.02 -1.37 -0.69 -0.41]
  covariance scale 2.0 class log-ratio z [-0.75  0.37 -2.41  0.36 -0.22 -0.12  0.54  0.81  0.09  1.7   1.38 -0.33
  0.97 -1.39 -0.69 -0.31]
  covariance scale 4.0 class log-ratio z [-0.55  0.27 -2.15  0.08 -0.06 -0.47  0.84  1.14 -0.31  1.85  1.32 -0.22
  0.81 -1.44 -0.77 -0.33]
pixel correlation length 2.0 mu2 mean,std,range [0.2721 0.0737 0.1368 0.4485]
  covariance scale 1.0 class log-ratio z [-0.94  0.33 -2.28  0.46 -0.39  0.6  -0.05 -0.03  0.8   1.81  1.13 -0.59
  1.31 -1.12 -0.37 -0.68]
  covariance scale 2.0 class log-ratio z [-1.05  0.22 -2.24  0.41 -0.3   0.01  0.21  0.38  0.37  1.94  1.42 -0.36
  1.19 -1.19 -0.49 -0.55]
  covariance scale 4.0 class log-ratio z [-0.74  0.15 -2.02  0.07 -0.12 -0.46  0.66  0.94 -0.18  2.09  1.38 -0.21
  0.95 -1.35 -0.66 -0.5 ]
pixel correlation length 4.0 mu2 mean,std,range [0.3183 0.0733 0.1696 0.4941]
  covariance scale 1.0 class log-ratio z [-1.37  0.   -1.74  0.48 -0.23  0.75 -0.53 -0.6   1.04  1.86  0.99 -0.48
  1.52 -0.73  0.02 -0.99]
  covariance scale 2.0 class log-ratio z [-1.45 -0.1  -1.86  0.33 -0.25 -0.   -0.12  0.04  0.62  2.14  1.44 -0.19
  1.31 -0.8  -0.23 -0.86]
  covariance scale 4.0 class log-ratio z [-1.   -0.08 -1.74 -0.04 -0.09 -0.62  0.54  0.87 -0.15  2.32  1.44 -0.06
  0.98 -1.17 -0.52 -0.69]

[passes left 25 of 50; replies left 52 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 39: Astra

This pass evaluates contextual-scene variation 6.

```execute
{"networks":["source"],"inputs":"/work/scene_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.454160213470459, 1.374729871749878, -2.618218183517456, -3.0529701709747314, -6.340676307678223, 1.023309588432312, -8.492558479309082, -4.672410011291504, 7.344133377075195, -4.696895599365234, -4.619720935821533, -4.350714206695557, -6.0330634117126465, -0.4721184968948364, 2.55890154838562, -3.4122281074523926], [-2.675835371017456, 6.241751194000244, -9.548737525939941, 1.1357446908950806, -4.1741838455200195, 2.068916082382202, -5.095125198364258, -7.318975448608398, -2.859858751296997, -9.331780433654785, -4.172525882720947, -0.8935404419898987, -1.285407304763794, -3.7828893661499023, 6.7606987953186035, -7.258996963500977], [-3.6329445838928223, -1.1663155555725098, -2.6553659439086914, 3.254624128341675, -4.969427108764648, -2.214566707611084, -4.1896538734436035, -1.691103219985962, -0.5848524570465088, 0.6810556054115295, 3.7191176414489746, -4.370100021362305, -4.694931983947754, -4.948333740234375, -2.8022897243499756, 4.96597146987915], [-4.059393405914307, 6.109910488128662, -11.593984603881836, 9.366430282592773, -10.116653442382812, -2.3048954010009766, -11.004613876342773, -3.3101208209991455, -2.8127481937408447, -7.929921627044678, 3.747952938079834, -7.104526996612549, -0.7738490700721741, -10.6650390625, 2.3374109268188477, -0.38576042652130127], [-2.063054084777832, 0.8270587921142578, -3.56050443649292, -1.0535210371017456, 5.378201484680176, -0.31083834171295166, -0.20729348063468933, -3.786057710647583, -1.779219388961792, -3.5271356105804443, -3.547046422958374, 0.10386766493320465, -1.2202038764953613, -0.4737277030944824, -0.924168050289154, -5.225767612457275], [-2.578153133392334, 6.124067783355713, -9.838690757751465, 6.160283088684082, -7.368141174316406, 0.6882771253585815, -8.166876792907715, -4.471231937408447, -2.466463804244995, -8.327048301696777, -0.05246373265981674, -4.935046672821045, -0.3680240511894226, -8.10422420501709, 3.6656720638275146, -2.7885074615478516], [-1.2866626977920532, 1.9571664333343506, -4.22022819519043, -1.1963223218917847, 0.9240273833274841, 0.9938400983810425, -0.07759200036525726, -3.369218587875366, -1.3758528232574463, -3.056882381439209, -3.2958035469055176, 1.2370736598968506, -1.4741342067718506, -0.6745424270629883, 1.8419852256774902, -4.125125408172607], [1.2495173215866089, 3.55564546585083, -6.039450168609619, -0.21988138556480408, -6.346141815185547, 1.6565433740615845, -6.141297340393066, -2.4920573234558105, 3.936523914337158, -4.444769859313965, -3.3273730278015137, -4.38668966293335, -3.7861006259918213, -4.2899627685546875, 1.4636868238449097, -2.5853092670440674], [1.8087300062179565, 4.040865898132324, -7.14321756362915, -1.9345680475234985, -8.707585334777832, 1.1079518795013428, -8.208206176757812, -4.390519618988037, 6.396451950073242, -4.473342418670654, -3.8998093605041504, -6.373152256011963, -7.162088394165039, -4.739977836608887, 3.381615400314331, -3.2627828121185303], [1.77123034000
... [2372 more characters in messages.jsonl]
~~~~

### Step 40: Astra

This pass evaluates contextual-scene variation 7.

```execute
{"networks":["source"],"inputs":"/work/scene_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.5384477376937866, -1.957880973815918, 1.469666838645935, -3.2272512912750244, -3.725311040878296, 1.7696267366409302, -4.943576812744141, -4.9203972816467285, 3.2656912803649902, -3.7984201908111572, -4.141369819641113, -1.6141422986984253, -3.7829089164733887, 2.646073341369629, 1.6425663232803345, -2.0531768798828125], [-4.537442684173584, 2.4421355724334717, -6.142699241638184, -1.0507863759994507, -2.7490108013153076, 1.255053162574768, -4.513916015625, -7.628878593444824, -0.741422176361084, -6.350300312042236, -3.4077277183532715, 1.0068598985671997, -2.008976459503174, 0.9288225173950195, 7.069000720977783, -7.336690425872803], [-6.5160441398620605, -6.018529415130615, -1.9799128770828247, -0.5164881944656372, -5.780126571655273, -3.539238214492798, -3.3061137199401855, -1.6946487426757812, -0.5045617818832397, 2.5075457096099854, 4.696310043334961, -4.235200881958008, -8.425214767456055, -2.0445070266723633, -4.508615970611572, 5.657304763793945], [-2.487781524658203, 2.6472525596618652, -4.897636890411377, 3.886817693710327, -2.374582290649414, -1.0029915571212769, -5.123353004455566, -2.875757932662964, -0.9118466973304749, -3.9898602962493896, 1.2133630514144897, -2.7074456214904785, -0.714436948299408, -4.173335075378418, 0.6283868551254272, -0.9492589235305786], [-2.6220450401306152, -2.11472225189209, -0.4200889766216278, -4.342325210571289, 11.641770362854004, -1.9688488245010376, 0.6104261875152588, -6.786677360534668, -5.140998363494873, -1.2036185264587402, -6.673891544342041, 1.418548822402954, -4.0894880294799805, 0.5269193649291992, -3.5131068229675293, -8.09188175201416], [-2.1777162551879883, 3.0543339252471924, -5.933996200561523, 2.5682179927825928, -6.525569915771484, 1.611885666847229, -7.521921157836914, -5.230772972106934, 0.40000051259994507, -7.105576515197754, -1.6328604221343994, -3.7331113815307617, -2.5115654468536377, -3.5227713584899902, 4.807510852813721, -2.763375759124756], [-3.969877004623413, -2.27982234954834, -1.734833002090454, -5.719996929168701, 6.356912136077881, -1.8635362386703491, 0.3735281825065613, -6.838372707366943, -1.5444321632385254, 0.809815526008606, -4.438816547393799, 4.087327003479004, -5.071741580963135, 3.834843397140503, 1.6599947214126587, -8.24350357055664], [-0.8999335169792175, 1.2292790412902832, -5.356545925140381, -0.06384498625993729, -6.5191826820373535, -1.3571057319641113, -7.367838382720947, -0.42136549949645996, 5.160040855407715, -2.0829601287841797, 0.5411574840545654, -5.2792067527771, -3.930107831954956, -3.5348048210144043, 1.2471176385879517, -1.6657005548477173], [1.42807137966156, 2.0745272636413574, -3.592067241668701, -1.6423804759979248, -5.952523231506348, 2.1482088565826416, -6.999948501586914, -4.1961565017700195, 4.502824783325195, -6.199273586273193, -4.6731648445129395, -4.2613749504089355, -4.3586015701293945, -2.07442045211792, 2.1558475494384766, -2.506988763809204], [-3.31990718
... [2386 more characters in messages.jsonl]
~~~~

### Step 41: Astra

I’ll test the sensitivity of the offset-consistency diagnostic to channel correlation, spatial correlation, and pooling assumptions. All settings are fixed independently of the EXECUTE results.

```python
# WHY: Assess robustness of the weight-only folded-offset diagnostic over a fixed set of covariance assumptions.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
from numpy.polynomial.hermite import hermgauss
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
B2=w["conv2_w"].sum((2,3))
mu1=lsq_linear(np.vstack([B2,.1*np.eye(32)]),
              np.r_[-w["conv2_b"],np.full(32,.03)],bounds=(.01,4.)).x
beta2=w["conv2_b"]+B2@mu1
flat1=w["conv1_w"].reshape(32,3,15)
A2=w["conv2_w"].reshape(64,-1); A3=w["conv3_w"].reshape(96,64,9)
coords=np.array([(y,x) for y in range(5) for x in range(3)])
fc=np.array([(y,x) for y in range(3) for x in range(5)])
scoords=np.array([(2*y,2*x) for y in range(3) for x in range(3)])
sp=np.load("/work/spatial_directions.npz")
means=np.load("/work/folded_mean_estimates.npz")
gh,gw=hermgauss(24); zz=gh*np.sqrt(2); ww=gw/np.sqrt(np.pi)
grid=np.linspace(-7,7,241); dg=grid[1]-grid[0]
dens=4*ndtr(grid)**3*np.exp(-grid*grid/2)/np.sqrt(2*np.pi)*dg
scores=[]; meta=[]
for length in [.3,1.,2.,4.]:
    cc=np.full((3,3),.75); np.fill_diagonal(cc,1.)
    covs={}
    for dy in range(-4,5):
      for dx in range(-2,3):
        delta=fc[:,None,:]-fc[None,:,:]+np.array([2*dy,2*dx])
        pc=np.exp(-np.sum(delta**2,axis=2)/(2*length**2))
        covs[dy,dx]=np.einsum("aci,cd,ij,bdj->ab",flat1,cc,pc,flat1,optimize=True)
    sd=np.sqrt(np.maximum(1e-15,np.diag(covs[0,0])))
    C1=np.empty((32,15,32,15))
    for p,cp in enumerate(coords):
      for q,cq in enumerate(coords):
        rho=np.clip(covs[tuple(cp-cq)]/np.outer(sd,sd),-1,1)
        C1[:,p,:,q]=np.outer(mu1,mu1)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)
    Cp=A2@C1.reshape(480,480)@A2.T
    sd2=np.sqrt(np.maximum(1e-15,np.diag(Cp)))
    t=beta2/sd2
    mu2=sd2*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta2*ndtr(t)
    rho2=np.clip(Cp/np.outer(sd2,sd2),-1,1)
    C2=np.outer(mu2,mu2)*(np.sqrt(np.maximum(0,1-rho2*rho2))+(np.pi-np.arccos(rho2))*rho2-1)
    center=w["conv3_b"]+np.einsum("ois,i->o",A3,mu2)
    for spatial in [0.,1.5,3.]:
        if spatial==0: CS=np.eye(9)
        else: CS=np.exp(-np.sum((scoords[:,None,:]-scoords[None,:,:])**2,axis=2)/(2*spatial**2))
        var=np.einsum("ois,ij,st,ojt->o",A3,C2,CS,A3,optimize=True)
        for scale in [1.,2.]:
          sd3=np.sqrt(np.maximum(var,1e-12))*scale
          for poolcorr in [0.,.5,.9]:
            shift=np.sqrt(poolcorr)*zz[:,None]+np.sqrt(1-poolcorr)*grid[None,:]
            moment=np.einsum("oab,a,b->o",np.maximum(center[:,None,None]+sd3[:,None,None]*shift,0),ww,dens)
            for oldreg in [.03,.1,.3]:
              diff=np.log((moment+.03)/(means[f"mean3_{oldreg}"]+.03))
              for anchor in sp.files:
                score=sp[anchor]@diff
                score=(score-score.mean())/(score.std()+1e-12)
                scores.append(score)
                meta.append((length,spatial,scale,poolcorr,oldreg,anchor))
scores=np.array(scores)
print("Number of fixed diagnostics:",len(scores))
print("Class: mean z, median z, mean rank (1=lowest), fraction among lowest 3")
ranks=np.array([rankdata(s) for s in scores])
for j in range(16):
    print(j, np.round([scores[:,j].mean(),np.median(scores[:,j]),ranks[:,j].mean(),np.mean(ranks[:,j]<=3)],3))
for length in [.3,1.,2.,4.]:
    keep=np.array([m[0]==length for m in meta])
    print("length",length,"mean z",np.round(scores[keep].mean(0),2))
np.savez("/work/moment_ensemble.npz",scores=scores,ranks=ranks,meta=np.array(meta,dtype=str))
```

> **Reviewer note on this step (code): allowed.** Fixed ensemble of the same weight-derived analytic diagnostic; not calibrated on pass results.

**Test harness** (ran the program)

~~~~text
Number of fixed diagnostics: 648
Class: mean z, median z, mean rank (1=lowest), fraction among lowest 3
0 [-1.131 -1.099  2.657  0.775]
1 [-0.279 -0.234  7.427  0.091]
2 [-1.544 -1.71   2.372  0.789]
3 [-0.342 -0.273  6.878  0.128]
4 [-0.633 -0.603  5.434  0.227]
5 [-0.255 -0.315  7.162  0.139]
6 [ 0.796  0.829 12.356  0.   ]
7 [6.1700e-01 7.0800e-01 1.1685e+01 2.0000e-03]
8 [0.13  0.118 9.59  0.012]
9 [ 1.767  1.757 15.636  0.   ]
10 [ 1.444  1.434 14.759  0.   ]
11 [ 0.488  0.459 11.181  0.   ]
12 [ 0.698  0.67  12.449  0.   ]
13 [-0.5   -0.628  5.762  0.343]
14 [-0.503 -0.51   5.81   0.238]
15 [-0.752 -0.717  4.841  0.258]
length 0.3 mean z [-0.89 -0.04 -2.08 -0.23 -0.29 -0.31  1.21  1.06 -0.22  1.62  1.41  0.44
  0.46 -0.85 -0.88 -0.4 ]
length 1.0 mean z [-0.96 -0.07 -1.95 -0.16 -0.51 -0.21  0.91  0.83  0.01  1.76  1.54  0.31
  0.68 -0.87 -0.75 -0.56]
length 2.0 mean z [-1.23 -0.28 -1.5  -0.31 -0.79 -0.17  0.6   0.41  0.32  1.89  1.54  0.42
  0.86 -0.48 -0.38 -0.91]
length 4.0 mean z [-1.45 -0.72 -0.65 -0.67 -0.95 -0.33  0.47  0.18  0.41  1.81  1.28  0.78
  0.78  0.2   0.   -1.14]

[passes left 23 of 50; replies left 49 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 42: Astra

I’ll use the unchanged early-layer folded offsets to constrain the covariance assumptions further. This remains a weight-only calculation; it will not be calibrated against probe responses.

```python
# WHY: Estimate a stationary covariance model from weight-derived folded-BN equations, not network evaluations.
import numpy as np
from scipy.optimize import lsq_linear, brentq, minimize
from scipy.special import ndtr
w=np.load("/work/weights.npz")
K1=w["conv1_w"]; flat=K1.reshape(32,3,15)
B1=K1.sum((2,3)); B2=w["conv2_w"].sum((2,3))
pixelmean=np.linalg.lstsq(B1,-w["conv1_b"],rcond=None)[0]
beta1=w["conv1_b"]+B1@pixelmean
mu1=lsq_linear(np.vstack([B2,.1*np.eye(32)]),
              np.r_[-w["conv2_b"],np.full(32,.03)],bounds=(.01,4.)).x
def positive_mean(m,s):
    t=m/s
    return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+m*ndtr(t)
sd1=[]
for m,targ in zip(beta1,mu1):
    targ=max(targ,max(m,0)+.001)
    sd1.append(brentq(lambda s:positive_mean(m,s)-targ,1e-5,10.))
sd1=np.array(sd1)
fc=np.array([(y,x) for y in range(3) for x in range(5)])
lengths=[.1,.5,1.,2.,4.,8.,16.]
colors=[np.ones((3,3))]+[np.diag(np.eye(3)[i]) for i in range(3)]
columns=[]; descriptors=[]
for ell in lengths:
 for ci,C in enumerate(colors):
    delta=fc[:,None,:]-fc[None,:,:]
    P=np.exp(-np.sum(delta*delta,axis=2)/(2*ell*ell))
    V=np.einsum("aci,cd,ij,adj->a",flat,C,P,flat,optimize=True)
    columns.append(V); descriptors.append((ell,ci))
H=np.array(columns).T
target=sd1**2
scale=np.maximum(target,.05)
Hs=H/scale[:,None]; ts=target/scale
Vpix=np.array([np.diag(colors[ci]) for ell,ci in descriptors]).T
def fun(c): return np.mean((Hs@c-ts)**2)+.0005*np.sum(c*c)
def jac(c): return 2*Hs.T@(Hs@c-ts)/32+.001*c
res=minimize(fun,np.full(len(descriptors),.03),jac=jac,bounds=[(0,None)]*len(descriptors),
             constraints=[{"type":"ineq","fun":lambda c:4-Vpix@c,"jac":lambda c:-Vpix}],
             method="SLSQP",options={"maxiter":2000,"ftol":1e-12})
coeff=res.x
print("pixel mean estimate",np.round(pixelmean,3))
print("conv1 BN-shift residual RMS",np.sqrt(np.mean(beta1**2)))
print("inferred pre-rectifier scale range",np.round([sd1.min(),sd1.mean(),sd1.max()],3))
print("covariance solve",res.success,res.message,"relative RMS",np.sqrt(np.mean((Hs@coeff-ts)**2)))
print("pixel variance",np.round(Vpix@coeff,3))
for desc,c in zip(descriptors,coeff):
    if c>.01: print(desc,round(float(c),4))
np.savez("/work/covariance_from_offsets.npz",coeff=coeff,descriptors=np.array(descriptors),
         mu1=mu1,beta1=beta1,sd1=sd1,pixelmean=pixelmean)
```

> **Reviewer note on this step (code): allowed.** Targets come from weights and folded offsets, not from behavior.

**Test harness** (ran the program)

~~~~text
pixel mean estimate [-0.094 -0.235 -0.406]
conv1 BN-shift residual RMS 0.09297549701778242
inferred pre-rectifier scale range [0.298 0.797 1.387]
covariance solve True Optimization terminated successfully relative RMS 0.6458504853358951
pixel variance [0.131 0.252 0.199]
(1.0, 3) 0.0679
(2.0, 2) 0.1205
(8.0, 0) 0.1312

[passes left 23 of 50; replies left 48 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 43: Astra

The covariance fit was poor, so I won’t treat it as a reliable calibration. This pass evaluates the next prebuilt scene variation.

```execute
{"networks":["source"],"inputs":"/work/scene_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3373335003852844, 5.4148173332214355, -7.931038856506348, 0.183890238404274, -7.009119033813477, 2.7869112491607666, -6.092862606048584, -7.023348331451416, 0.3010478615760803, -7.653548240661621, -4.81061315536499, -3.6771674156188965, -4.350507736206055, -4.715356349945068, 6.537038803100586, -4.453469753265381], [-4.1238250732421875, 6.19962215423584, -12.99437427520752, 2.8468003273010254, -5.271383285522461, 2.397705078125, -4.755100250244141, -4.287280082702637, -5.225533485412598, -9.828991889953613, -1.8013038635253906, -1.366504192352295, 3.0869531631469727, -5.387833595275879, 4.996523380279541, -8.545217514038086], [-1.9049243927001953, 1.6361055374145508, -4.364931106567383, 3.036079168319702, -6.324338912963867, -0.8311342597007751, -5.015149116516113, -1.8477344512939453, -0.9743998050689697, -1.5646963119506836, 2.077252149581909, -4.173698425292969, -2.4996438026428223, -4.944984436035156, 1.735565423965454, 1.0726547241210938], [-4.646951675415039, 4.208894729614258, -12.348665237426758, 7.8245391845703125, -11.302525520324707, -2.5190842151641846, -10.234237670898438, 0.31185072660446167, -2.7541606426239014, -4.525379180908203, 6.645975589752197, -8.821434020996094, 1.4979588985443115, -12.344583511352539, 1.5888431072235107, -0.6540273427963257], [-1.710844874382019, -2.516072988510132, 0.9170163869857788, -2.048585891723633, 4.174816608428955, -1.2497353553771973, 0.20956560969352722, -3.131805658340454, -2.2588210105895996, 0.3291723430156708, -2.434762477874756, -0.3653865158557892, -4.0624003410339355, 1.527530312538147, -1.6862701177597046, -2.0573437213897705], [-3.716282606124878, 5.9279303550720215, -11.313691139221191, 5.646343231201172, -9.095693588256836, 1.8527179956436157, -8.821609497070312, -5.703563690185547, -3.839918851852417, -9.235630989074707, -0.028143547475337982, -5.353321552276611, 0.4445326030254364, -7.89707088470459, 6.19758939743042, -4.300243854522705], [-3.641903877258301, 0.6353248357772827, -6.104543685913086, -1.2726514339447021, -1.180806279182434, 1.4569686651229858, 0.31163713335990906, -3.696822166442871, -3.3026864528656006, -5.884613037109375, -3.3333804607391357, 2.777251958847046, -0.3041001558303833, 2.4276249408721924, 2.7024834156036377, -5.739523410797119], [-2.403871536254883, 2.7857062816619873, -7.910747528076172, 1.3918018341064453, -6.199123859405518, -0.8751480579376221, -5.315601825714111, -0.7742404341697693, 1.1479731798171997, -2.8519978523254395, 1.398750901222229, -3.6068108081817627, -1.6006706953048706, -4.02985143661499, 2.8998608589172363, -3.5456748008728027], [-0.7582600116729736, 5.8245391845703125, -10.019893646240234, -1.13312828540802, -5.560653209686279, 2.667889356613159, -4.460787296295166, -6.681983470916748, 0.02822507917881012, -7.636136531829834, -5.115658760070801, -2.5637495517730713, -3.3135788440704346, -4.0583882331848145, 6.161665916442871, -6.590162754058838], [-2.453899145126
... [2354 more characters in messages.jsonl]
~~~~

### Step 44: Astra

This pass evaluates contextual-scene variation 9.

```execute
{"networks":["source"],"inputs":"/work/scene_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4783097505569458, 3.359354019165039, -5.710118293762207, -1.3549022674560547, -4.615583419799805, 2.990216016769409, -4.410825729370117, -7.411437511444092, 0.13921664655208588, -7.120049476623535, -5.507606029510498, -1.0326697826385498, -3.843916893005371, -1.282963752746582, 6.637794017791748, -5.453410625457764], [-3.3878304958343506, 8.629880905151367, -14.461833953857422, 1.490038514137268, -7.358842372894287, 3.137327194213867, -7.285935401916504, -9.240470886230469, -3.7278289794921875, -12.458477020263672, -4.8039870262146, -2.705810070037842, -1.411767840385437, -6.021676540374756, 9.524595260620117, -10.162124633789062], [-5.411856651306152, -1.4217851161956787, -5.538431644439697, 3.75821852684021, -9.510140419006348, -4.226823329925537, -7.408809661865234, -0.9250310063362122, 0.4522273540496826, 0.801634669303894, 6.836010456085205, -6.729463577270508, -5.547884464263916, -7.487083911895752, -0.8942062854766846, 4.602668285369873], [-5.849468231201172, 4.565101146697998, -12.649171829223633, 6.6353654861450195, -9.088702201843262, -1.705224871635437, -7.932315349578857, -0.6687746644020081, -3.3622324466705322, -5.784574508666992, 4.986024856567383, -5.836353302001953, 2.064032793045044, -8.711724281311035, 2.676558017730713, -3.3282899856567383], [-1.7006566524505615, 0.0062118396162986755, -3.023521900177002, -0.4923223555088043, 3.329223871231079, 0.2670201361179352, 1.4236019849777222, -1.4171463251113892, -3.353750228881836, -1.6583592891693115, -2.2878355979919434, -0.11284859478473663, -0.7145512104034424, -1.4332447052001953, -1.6476272344589233, -2.562166213989258], [-0.08519791066646576, 6.626180171966553, -9.247655868530273, 2.1786949634552, -8.379791259765625, 2.875694990158081, -7.209873199462891, -7.411196708679199, -1.6248853206634521, -9.676220893859863, -4.680027484893799, -5.0765380859375, -4.171930313110352, -7.254633903503418, 6.933212757110596, -3.6302952766418457], [-2.754988670349121, 0.32920563220977783, -4.66502046585083, -0.57057785987854, 0.5883492231369019, 0.8623919486999512, 0.8952869176864624, -2.2593510150909424, -3.0205600261688232, -4.134668827056885, -2.172860622406006, 1.7462433576583862, 0.1431984156370163, 1.3533090353012085, 0.8469569683074951, -4.147505283355713], [-0.10610374808311462, 5.56242036819458, -9.872922897338867, 4.640742301940918, -6.018430233001709, 2.18078351020813, -4.650012493133545, -0.53956139087677, -3.0051047801971436, -7.763236999511719, -1.450042963027954, -4.411820411682129, 1.0507136583328247, -8.506165504455566, 0.05382625758647919, -2.189768075942993], [-1.9717097282409668, 5.072060585021973, -9.159367561340332, 0.5610952973365784, -7.413386821746826, 1.606896996498108, -7.073921203613281, -6.714396953582764, 1.8214070796966553, -7.6052165031433105, -3.276310443878174, -4.259817123413086, -4.9163689613342285, -4.056271553039551, 7.083731174468994, -5.198532581329346], [-2.6134097576141357, 1.288032
... [2357 more characters in messages.jsonl]
~~~~

### Step 45: Astra

This pass evaluates contextual-scene variation 10.

```execute
{"networks":["source"],"inputs":"/work/scene_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.8798599243164062, 4.187367916107178, -7.421001434326172, 0.6420901417732239, -6.440289497375488, 0.26223963499069214, -7.705221176147461, -7.928164482116699, 0.633399248123169, -6.7410888671875, -2.003242254257202, -2.027789354324341, -3.91752028465271, -1.9902982711791992, 8.295687675476074, -6.055660724639893], [-3.719210386276245, 6.871756076812744, -11.922883987426758, 0.28219854831695557, -7.814472198486328, 1.8628281354904175, -8.265113830566406, -9.675419807434082, 0.11461181938648224, -10.494898796081543, -4.2547760009765625, -2.7329213619232178, -4.430577754974365, -3.6657285690307617, 10.063462257385254, -9.063657760620117], [-3.1544244289398193, 0.14821314811706543, -3.9990689754486084, 4.540004253387451, -7.585123062133789, -2.835878849029541, -6.391903877258301, -1.582442283630371, -0.23113632202148438, -0.5277830362319946, 4.367242813110352, -5.901010990142822, -4.214913368225098, -6.822083473205566, -1.3990589380264282, 5.003844261169434], [-3.215761423110962, 4.002847671508789, -8.068668365478516, 4.358163833618164, -8.093802452087402, -1.9920233488082886, -8.269861221313477, -3.6296393871307373, -0.16335754096508026, -4.086555004119873, 2.642322063446045, -5.570168972015381, -2.5748164653778076, -6.7816667556762695, 4.034299373626709, -1.2564650774002075], [-1.8737742900848389, -1.5446224212646484, -0.2950596809387207, -0.321325421333313, 4.560188293457031, -1.0966315269470215, -0.33648964762687683, -2.659597396850586, -2.587055206298828, -0.23754259943962097, -1.7839287519454956, -1.4364886283874512, -2.825770378112793, -0.5621499419212341, -2.9073069095611572, -1.491715908050537], [-3.564561128616333, 5.090208053588867, -9.678446769714355, 2.2714569568634033, -6.390896797180176, 1.394914984703064, -6.720282077789307, -6.103737831115723, -1.7637181282043457, -7.932669162750244, -1.397517204284668, -2.777803659439087, -1.0544732809066772, -4.138429641723633, 6.677687644958496, -6.183933734893799], [-2.1519975662231445, 1.6452479362487793, -4.83712100982666, 0.1116672232747078, -0.2420613169670105, -0.08908846229314804, -1.0669161081314087, -1.9330968856811523, -1.0983352661132812, -2.3142752647399902, -0.4616428017616272, 0.00023969030007719994, -1.0567024946212769, -0.8619808554649353, 1.6699554920196533, -3.432025909423828], [1.3995029926300049, 5.737544059753418, -9.060469627380371, 0.8254519104957581, -5.654334545135498, 2.8613853454589844, -3.536853551864624, -2.2893619537353516, -1.2827154397964478, -6.638502597808838, -3.9975950717926025, -3.074432373046875, -0.991740882396698, -6.443868637084961, 1.9978026151657104, -4.022823333740234], [-4.06161642074585, 3.581275701522827, -9.689593315124512, -2.398620128631592, -5.565051078796387, 1.2661634683609009, -5.493081092834473, -7.727392196655273, 2.434654712677002, -7.233711242675781, -4.189711093902588, -0.8570910096168518, -5.102795600891113, 0.5208221673965454, 8.289529800415039, -9.058201789855957], [-
... [2380 more characters in messages.jsonl]
~~~~

### Step 46: Astra

This pass evaluates contextual-scene variation 11.

```execute
{"networks":["source"],"inputs":"/work/scene_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.5125229358673096, 0.6338002681732178, -3.0741665363311768, -3.3605549335479736, -4.210346221923828, 0.36368855834007263, -6.0943193435668945, -6.220524787902832, 4.779464244842529, -4.592063903808594, -3.906696319580078, -1.2805898189544678, -5.11218786239624, 2.227609872817993, 5.384389877319336, -5.550116062164307], [-5.487204074859619, 4.504451751708984, -9.485626220703125, 0.18140029907226562, -3.8738696575164795, 2.1151461601257324, -5.648604393005371, -8.61860466003418, -2.425422430038452, -9.4376802444458, -3.798076629638672, 0.957766056060791, -0.7332333922386169, -0.5904279947280884, 8.142986297607422, -9.344467163085938], [-7.644627571105957, -5.35206937789917, -3.4821958541870117, 0.6932135224342346, -7.642844200134277, -2.907888412475586, -4.59801721572876, -2.2121589183807373, -0.7477349042892456, -0.060323841869831085, 4.933335304260254, -4.642200946807861, -7.0770697593688965, -1.9664554595947266, -2.535395860671997, 4.704176425933838], [-4.831108093261719, 4.607653617858887, -8.954808235168457, 7.967880725860596, -6.775476455688477, -0.9727487564086914, -8.798078536987305, -4.195802211761475, -2.5689468383789062, -7.478326797485352, 2.4534554481506348, -4.487216472625732, -0.17469698190689087, -7.34663200378418, 1.8528138399124146, -1.1065651178359985], [-3.09395432472229, -1.8005478382110596, -1.7871540784835815, -4.861800670623779, 8.490730285644531, -2.4146199226379395, 0.5620068311691284, -6.033032417297363, -1.7678184509277344, -0.851135790348053, -5.040846824645996, 2.8415400981903076, -4.527368068695068, 3.417586326599121, 0.40427136421203613, -8.632328033447266], [-8.574212074279785, 1.3197107315063477, -10.193194389343262, 0.5252515077590942, -5.753008842468262, -0.15003591775894165, -7.7516655921936035, -7.497759819030762, -0.4169325828552246, -8.525727272033691, 0.1288028061389923, 0.0524914413690567, -1.7162902355194092, 1.9525632858276367, 6.688374042510986, -9.13003921508789], [-5.860708236694336, -0.5747200846672058, -6.724165916442871, -5.629726409912109, 0.1531735360622406, 1.0545470714569092, -1.2626852989196777, -9.665972709655762, -1.6021159887313843, -8.76026725769043, -7.784715175628662, 6.385770797729492, -2.530470371246338, 7.648965358734131, 5.7287445068359375, -11.842517852783203], [-1.3282911777496338, 1.6476093530654907, -4.383657932281494, 1.3602293729782104, -5.0829033851623535, 1.0053716897964478, -5.9083027839660645, -1.8481229543685913, 1.9392293691635132, -4.430990695953369, -0.8652750849723816, -3.4522690773010254, -1.661590337753296, -2.671837329864502, 2.1286017894744873, -2.19930362701416], [-3.8131515979766846, 2.054760456085205, -7.220571994781494, -2.334080219268799, -4.575693607330322, 2.169076919555664, -4.806373119354248, -7.547049522399902, 1.626211404800415, -7.705362796783447, -4.79461669921875, -0.12881352007389069, -3.6465253829956055, 1.6647964715957642, 7.168986797332764, -7.74119234085083], [-4.989710330963135
... [2361 more characters in messages.jsonl]
~~~~

### Step 47: Astra

This pass evaluates contextual-scene variation 12.

```execute
{"networks":["source"],"inputs":"/work/scene_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9788684844970703, 3.5088698863983154, -5.02307653427124, -1.2959845066070557, -4.361169815063477, 3.9216246604919434, -3.6793618202209473, -4.30239725112915, 0.9915180206298828, -5.803140640258789, -5.559875965118408, -2.9600067138671875, -2.9192800521850586, -4.114687442779541, 1.1637457609176636, -2.6572937965393066], [-0.3196101188659668, 4.266157150268555, -7.9085917472839355, 1.512179970741272, -3.9783809185028076, 1.0634753704071045, -3.2008039951324463, -1.1153250932693481, -2.412540912628174, -4.606759071350098, -0.9395714402198792, -2.5479490756988525, 0.8611019253730774, -5.465843200683594, 1.856626272201538, -3.8314061164855957], [-1.638103723526001, -1.4969258308410645, -1.5638962984085083, 1.1025742292404175, -5.082385063171387, -1.8688194751739502, -3.9099082946777344, -1.006223440170288, 0.24973468482494354, 2.1007916927337646, 2.949475049972534, -4.4540276527404785, -5.281819820404053, -4.6609206199646, -2.7207746505737305, 4.94375467300415], [-4.3021979331970215, 1.1272704601287842, -7.506047248840332, 3.1397666931152344, -7.17125129699707, -2.366218090057373, -6.453865051269531, 0.33904752135276794, -0.38062769174575806, -0.8663716316223145, 4.892980098724365, -4.758983612060547, -0.9038737416267395, -6.066619396209717, 1.748965859413147, -1.3916096687316895], [-4.529884338378906, -3.8240606784820557, -0.9325326681137085, -2.7297346591949463, 7.550983428955078, -2.5767619609832764, 1.4570392370224, -3.753270387649536, -3.8239588737487793, 0.5831308364868164, -2.4344711303710938, 0.13842184841632843, -4.9199371337890625, 1.3244216442108154, -4.112375259399414, -3.7179784774780273], [-1.6276971101760864, 4.275684833526611, -6.994583606719971, 1.0012177228927612, -6.341892242431641, 1.7807775735855103, -6.513870716094971, -6.344995498657227, -0.20518282055854797, -7.032365798950195, -2.9270453453063965, -3.196110248565674, -3.2407612800598145, -3.89064884185791, 6.476988792419434, -4.404548645019531], [-4.359551429748535, -3.0560200214385986, -3.289426326751709, -1.8041406869888306, 2.8129143714904785, -0.7025656700134277, 3.321901321411133, -0.9474040269851685, -3.46867299079895, -1.2597875595092773, -1.8362023830413818, 1.3584492206573486, -2.4801809787750244, 1.0810370445251465, -3.2421326637268066, -2.2326643466949463], [1.362908959388733, 4.334421157836914, -9.504603385925293, 4.289634704589844, -8.625964164733887, -1.1453653573989868, -8.764607429504395, 4.098915100097656, 2.313573122024536, -5.073541164398193, 1.0653059482574463, -8.769943237304688, -0.6300546526908875, -11.107293128967285, -2.7007744312286377, -0.28917980194091797], [2.4534902572631836, 4.140976905822754, -7.158264636993408, -3.264435291290283, -8.41026782989502, 1.840394377708435, -7.7892985343933105, -5.263970375061035, 6.2686991691589355, -5.309818267822266, -5.5546088218688965, -5.517107009887695, -7.427340507507324, -3.9824185371398926, 3.9239068031311035, -4.267688274383545], [-3.68
... [2370 more characters in messages.jsonl]
~~~~

### Step 48: Astra

This pass evaluates contextual-scene variation 13.

```execute
{"networks":["source"],"inputs":"/work/scene_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3462050259113312, 0.8695934414863586, -1.9717583656311035, -0.879256010055542, -5.161845684051514, 1.567497968673706, -7.153223037719727, -3.936979055404663, 5.325957775115967, -5.543550491333008, -3.980010509490967, -4.046507358551025, -4.453353404998779, -0.44505512714385986, 1.318650484085083, -2.0775556564331055], [-1.8795615434646606, 5.166350841522217, -8.898709297180176, -0.6210185289382935, -3.7882773876190186, 3.701331377029419, -4.14565372467041, -7.2318267822265625, -2.865852117538452, -9.086749076843262, -5.753819942474365, -0.469408243894577, -1.1968568563461304, -2.9726810455322266, 6.48738431930542, -7.690931797027588], [-0.8384345769882202, -0.13008463382720947, -1.5859037637710571, 3.5333526134490967, -8.786410331726074, -1.1420174837112427, -7.099881172180176, -2.2086527347564697, 0.1274787038564682, -1.0811939239501953, 2.6092982292175293, -7.211315631866455, -5.5613579750061035, -6.429206848144531, -1.0822192430496216, 6.4085774421691895], [-3.5842182636260986, 4.207775592803955, -10.619010925292969, 7.469552516937256, -9.104248046875, -2.0733282566070557, -8.733823776245117, 0.023294642567634583, -2.4856019020080566, -4.8957977294921875, 4.9708123207092285, -7.174350261688232, 1.076886773109436, -10.549864768981934, 0.8497755527496338, -0.1952812671661377], [-4.13327169418335, -4.004746913909912, 0.1933915913105011, -2.750295400619507, 9.861785888671875, -3.106693983078003, 0.3295164704322815, -5.157835960388184, -4.2943596839904785, 0.005498223006725311, -3.825486183166504, -0.4262523353099823, -5.595371723175049, 1.6050630807876587, -4.471180438995361, -4.998666286468506], [-3.157872438430786, 4.153876781463623, -7.045003414154053, -0.05612516403198242, -7.3671979904174805, 1.1615574359893799, -9.031952857971191, -10.106266975402832, -0.47099846601486206, -8.849052429199219, -4.2330474853515625, -1.9853862524032593, -5.021265983581543, -1.9213767051696777, 10.671547889709473, -6.969128131866455], [-2.716524839401245, -2.4504661560058594, -1.3571516275405884, -2.8003084659576416, 6.0691447257995605, -1.385290503501892, 1.149013876914978, -3.238516092300415, -2.557377815246582, -2.0084457397460938, -3.7659263610839844, 1.3737423419952393, -2.547471523284912, 2.5928428173065186, -2.1459274291992188, -5.215205192565918], [-0.7225685715675354, 2.858611583709717, -7.351325035095215, 0.24341444671154022, -5.500094413757324, -0.1289125680923462, -4.56242561340332, 0.23918870091438293, 2.674525260925293, -2.697328567504883, -0.44692882895469666, -3.6444129943847656, -2.247823715209961, -4.356418609619141, 1.0832200050354004, -2.931584596633911], [2.4697203636169434, 5.135279655456543, -7.959741115570068, -1.3856971263885498, -7.821069240570068, 2.7532424926757812, -7.050808906555176, -4.756505012512207, 3.457514762878418, -7.25432014465332, -5.723377704620361, -5.3879475593566895, -5.192789077758789, -5.609645366668701, 3.474816083908081, -3.926011085510254], [-0.
... [2379 more characters in messages.jsonl]
~~~~

### Step 49: Astra

This pass evaluates contextual-scene variation 14.

```execute
{"networks":["source"],"inputs":"/work/scene_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.24103844165802, 0.651089608669281, -2.118206024169922, -2.677199363708496, -5.702150821685791, -0.24158477783203125, -8.682242393493652, -2.8880650997161865, 7.724998474121094, -3.124603271484375, -2.746522903442383, -5.095245838165283, -5.395429611206055, -1.0212819576263428, 1.271592378616333, -2.744839668273926], [-0.4431208372116089, 5.227715492248535, -8.2354097366333, 1.6899653673171997, -4.718155384063721, 1.9655543565750122, -6.098910808563232, -3.813318967819214, 0.11607575416564941, -7.1960978507995605, -2.5616190433502197, -3.7624950408935547, -0.7289008498191833, -5.946970462799072, 3.24452543258667, -4.554477214813232], [-4.194043159484863, -1.9608302116394043, -2.794358253479004, 1.6474403142929077, -5.042883396148682, -3.5234696865081787, -4.508387565612793, -1.5286636352539062, 0.1379518359899521, 2.1987335681915283, 4.788025379180908, -3.8009631633758545, -5.620639324188232, -4.435587406158447, -1.8330968618392944, 3.7027134895324707], [-5.5423583984375, 5.399796962738037, -11.246289253234863, 7.7817063331604, -8.590126991271973, -2.172913074493408, -10.154647827148438, -3.9649927616119385, -2.453503131866455, -7.044956684112549, 3.7278897762298584, -5.5969014167785645, -0.5328373312950134, -8.746955871582031, 3.624786853790283, -2.2236359119415283], [-2.568085193634033, -2.2868824005126953, 0.4349708557128906, -1.9900442361831665, 6.534412384033203, -2.7671520709991455, -1.9115431308746338, -4.626446723937988, -0.9049049615859985, 0.24643611907958984, -1.8714802265167236, -0.9982027411460876, -4.964024543762207, 1.3034917116165161, -1.685314655303955, -3.9429092407226562], [-2.97324800491333, 5.447547435760498, -9.940329551696777, 6.093037128448486, -7.181337356567383, -0.6473296880722046, -9.106632232666016, -2.6922147274017334, -0.1410294622182846, -7.050596714019775, 1.4837702512741089, -5.653507232666016, -0.23998764157295227, -8.310155868530273, 2.6910338401794434, -2.8980929851531982], [-2.1083130836486816, 1.6704984903335571, -4.264256954193115, 0.04987495020031929, -2.132045269012451, -1.0145074129104614, -2.924434185028076, -2.475250720977783, 0.7218484878540039, -1.1638147830963135, 0.24980729818344116, -1.1106688976287842, -2.7682530879974365, -1.9281480312347412, 2.1546478271484375, -2.362654685974121], [1.1106281280517578, 1.1141343116760254, -3.8906028270721436, -2.377619981765747, -8.851175308227539, -0.8281858563423157, -10.08213996887207, -2.5438649654388428, 8.669055938720703, -1.8664605617523193, -1.1045031547546387, -7.037193775177002, -7.077048301696777, -3.4645485877990723, 2.1087074279785156, -1.6751091480255127], [1.4736301898956299, 4.462099075317383, -7.1922478675842285, -2.308696985244751, -7.370603084564209, 0.9480258226394653, -7.203668117523193, -5.483542442321777, 4.664612293243408, -4.314188480377197, -4.051136016845703, -4.786640167236328, -6.452558517456055, -4.297219276428223, 4.512048721313477, -4.1742730140686035], [-2.3360
... [2394 more characters in messages.jsonl]
~~~~

### Step 50: Astra

This pass completes the contextual-scene bank.

```execute
{"networks":["source"],"inputs":"/work/scene_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.025404930114746, -0.5427561402320862, -0.1207086518406868, -4.130093097686768, -5.066247940063477, 0.6309564113616943, -7.931413650512695, -4.625209331512451, 6.942468643188477, -4.308624267578125, -4.459951877593994, -3.5112812519073486, -5.514115810394287, 1.818766713142395, 2.2038233280181885, -3.59305739402771], [-2.8273019790649414, 4.005826950073242, -7.684874057769775, 1.2387028932571411, -6.739999294281006, 2.6364240646362305, -7.833293437957764, -7.373289108276367, -0.19810326397418976, -9.267600059509277, -3.7119154930114746, -2.922664165496826, -2.6495704650878906, -2.887136220932007, 7.319305896759033, -5.5931878089904785], [-3.76226544380188, -5.045954704284668, -0.35463762283325195, -2.270224094390869, -1.9753414392471313, -2.7870376110076904, -1.86128568649292, -1.5446361303329468, 0.3789913058280945, 2.869577646255493, 2.2026243209838867, -2.473656177520752, -7.562376499176025, 0.27542781829833984, -2.9055533409118652, 2.5340967178344727], [-3.842741012573242, 6.187321662902832, -10.826254844665527, 8.189112663269043, -7.197638034820557, -0.23135167360305786, -9.231369972229004, -4.096279144287109, -3.4490675926208496, -8.914216041564941, 1.3745328187942505, -5.05944299697876, 0.5580279231071472, -9.149944305419922, 2.1685431003570557, -2.2256553173065186], [-3.4177932739257812, -2.3615148067474365, -0.26569637656211853, -3.6386375427246094, 12.131805419921875, -1.8964444398880005, 0.026660993695259094, -7.373660087585449, -5.615912914276123, -1.1360794305801392, -6.203207015991211, 0.8312550783157349, -3.9759349822998047, 0.1497475802898407, -4.239841938018799, -7.658559322357178], [-4.788891792297363, 2.981689214706421, -8.71458911895752, 2.313081979751587, -5.278384208679199, 0.5475009679794312, -6.513182163238525, -4.221611022949219, 0.14811550080776215, -6.722184181213379, 0.1701892912387848, -2.5498604774475098, -1.0494239330291748, -2.282559394836426, 4.551549434661865, -5.449115753173828], [-3.5155227184295654, -2.432033061981201, -2.0224292278289795, -6.007652282714844, 5.995730400085449, -1.7267186641693115, 0.9984203577041626, -5.576089382171631, -1.5775450468063354, 2.3009042739868164, -3.6561508178710938, 3.6991171836853027, -5.520620822906494, 2.7022452354431152, 0.5767955780029297, -7.267682075500488], [-0.02425335720181465, 0.12050977349281311, -1.4448769092559814, -1.7956352233886719, -4.099301815032959, 3.168973445892334, -4.6508941650390625, -3.8581929206848145, 2.970837116241455, -4.590028285980225, -4.327780723571777, -1.967023491859436, -2.162196397781372, -0.5399671196937561, 1.256569504737854, -2.0145020484924316], [-2.0719687938690186, 0.8461373448371887, -5.254806041717529, -1.6822967529296875, -5.988194465637207, 1.2556750774383545, -6.398162364959717, -4.003634929656982, 4.448514938354492, -5.979872703552246, -3.047377109527588, -3.052672863006592, -4.243128299713135, 0.2337557077407837, 3.9548277854919434, -4.35899019241333], [-3.106
... [2398 more characters in messages.jsonl]
~~~~

### Step 51: Astra

This pass measures texture batch 3 from the original fixed bank.

```execute
{"networks":["source"],"inputs":"/work/probe_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.6832079887390137, -0.9763022661209106, -6.92347526550293, 0.35741451382637024, -3.7783138751983643, 1.8208383321762085, 2.4098122119903564, 2.6548173427581787, -3.9092330932617188, -7.387432098388672, -3.5125792026519775, 0.6855512857437134, 1.5625977516174316, -2.65824818611145, -4.526107311248779, -0.9280778765678406], [0.9913167953491211, 1.2934141159057617, -2.1826491355895996, 1.743442416191101, -1.9905680418014526, -0.5253491401672363, -3.026484966278076, 0.7586972713470459, -0.3247443437576294, -2.7388341426849365, -0.6293419003486633, -1.86683189868927, -0.41169604659080505, -3.3929123878479004, -2.484569549560547, 0.5686674118041992], [-0.295565128326416, 2.1155948638916016, -6.103586196899414, 4.467430114746094, -4.238049030303955, 3.436795711517334, -6.505027770996094, 0.9712961912155151, -1.0886955261230469, -9.547121047973633, -2.3933472633361816, -4.447123050689697, 5.52817964553833, -9.769046783447266, -5.929731369018555, -1.126317024230957], [-1.0775442123413086, 0.43523886799812317, -1.9232182502746582, -0.2515834867954254, -0.569464385509491, 0.7960567474365234, -3.2870728969573975, -2.732740640640259, 1.5349290370941162, -4.955333709716797, -3.04020094871521, 0.00245152460411191, -0.8867900967597961, 1.6181933879852295, 0.4665982723236084, -3.4517390727996826], [-1.6908259391784668, -1.2527198791503906, -3.7122907638549805, 0.06723684817552567, -3.403317928314209, 2.009356737136841, 0.16205328702926636, -0.05856487900018692, -2.250782012939453, -7.666407585144043, -4.145425796508789, 0.6010435223579407, 0.2503628432750702, -0.520185112953186, -4.040886402130127, -0.19038134813308716], [-1.912538766860962, 0.4197402000427246, -6.936516761779785, 1.4664033651351929, -4.301741600036621, 0.029075302183628082, -0.9891942739486694, 4.4594292640686035, -1.7835814952850342, -5.032928466796875, -0.7587043642997742, -1.9466814994812012, 3.4850430488586426, -6.573136329650879, -4.908638000488281, -0.677675187587738], [1.1212855577468872, 0.46705079078674316, -0.13543038070201874, -1.6647521257400513, 0.32163509726524353, 1.200331687927246, -2.4771039485931396, -2.606520652770996, 0.611294686794281, -4.020847320556641, -4.124080657958984, 0.728290855884552, -0.5041815638542175, 0.8573439121246338, -0.9465140104293823, -3.0487167835235596], [-2.4903242588043213, -1.0399389266967773, -2.8042964935302734, -3.6034793853759766, -0.9416671395301819, -0.401456743478775, -2.9240384101867676, -4.026533126831055, 2.002934694290161, -4.644150733947754, -3.325800895690918, 1.6529232263565063, -1.9697006940841675, 5.0454583168029785, 2.211300849914551, -6.1562581062316895], [0.37061184644699097, 1.3019062280654907, -4.0162458419799805, 0.11769459396600723, -1.723648190498352, 0.8204854130744934, -0.5684796571731567, 2.0412936210632324, -1.5266577005386353, -3.263148069381714, -1.5823323726654053, -0.7313373684883118, 1.8810688257217407, -3.834893226623535, -2.3927366733551025, -1.54
... [2438 more characters in messages.jsonl]
~~~~

### Step 52: Astra

This pass measures texture batch 4.

```execute
{"networks":["source"],"inputs":"/work/probe_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7894755005836487, -0.5510565042495728, -0.08782026171684265, -1.554430365562439, -0.9760214686393738, -0.7719210982322693, -2.009891986846924, -0.3141823410987854, 1.3611394166946411, -1.9160817861557007, -1.7966076135635376, -0.7177135348320007, -1.5483077764511108, 1.1892311573028564, -1.847295880317688, -1.1355035305023193], [-0.024342942982912064, -0.12289658933877945, -2.159783363342285, -2.438112497329712, -1.1958606243133545, -0.7003753185272217, -0.23257967829704285, 0.6729148626327515, 0.22422142326831818, -0.9658490419387817, -1.4369559288024902, 0.7687980532646179, -0.5997132658958435, -0.1475873440504074, -1.5825679302215576, -2.2211689949035645], [-0.3936597406864166, -0.6694945096969604, 0.16375732421875, -2.3855674266815186, -0.8914969563484192, 1.3953033685684204, -2.297593116760254, -4.011704444885254, -0.0976981371641159, -3.958055257797241, -3.8623974323272705, 1.3126349449157715, -0.8566974401473999, 2.2982823848724365, 1.7263320684432983, -3.400104522705078], [-0.5746291279792786, -2.6121959686279297, -0.07561149448156357, -5.904330730438232, -1.3769062757492065, -0.7759460210800171, -1.3996829986572266, -2.4673349857330322, 1.4868748188018799, -1.1034046411514282, -3.376574993133545, 2.0384809970855713, -3.024657726287842, 3.9746997356414795, -0.3131086230278015, -4.146001815795898], [-0.311428427696228, -0.3268679976463318, -0.7508695125579834, -1.540266513824463, 0.8675329089164734, -1.4210225343704224, -0.9539663791656494, -1.5009530782699585, -0.055786117911338806, -1.6299282312393188, -1.5995092391967773, 1.0166622400283813, -1.7266016006469727, 1.9091062545776367, -0.8317049741744995, -2.348376750946045], [-0.22154901921749115, -0.013557516038417816, -2.128326892852783, -1.3970924615859985, -0.8747721314430237, 0.15819084644317627, -0.24107858538627625, 0.010488830506801605, -0.9162822961807251, -2.4217233657836914, -1.411939263343811, 0.8581272959709167, 0.5351178646087646, 0.354649156332016, -0.8491516709327698, -2.1608359813690186], [-0.175339937210083, -0.8489485383033752, 0.5833361744880676, -2.7227790355682373, -0.9808902144432068, 1.2996273040771484, -2.469209671020508, -4.173287391662598, 0.008542969822883606, -3.7890546321868896, -4.008673191070557, 1.2582708597183228, -1.1756130456924438, 2.480116605758667, 1.7586238384246826, -3.416013240814209], [-3.1650218963623047, -1.7575600147247314, -1.9149575233459473, -3.3893191814422607, 1.0771045684814453, -1.369474172592163, -2.3572800159454346, -6.529612064361572, -0.20924054086208344, -5.9212164878845215, -4.556626319885254, 3.080540895462036, -2.799687385559082, 7.018429279327393, 2.138273000717163, -6.779695987701416], [-1.6312360763549805, -0.5549254417419434, -2.030519962310791, -1.831297755241394, -1.4239130020141602, 0.31244567036628723, -1.6694306135177612, -2.0805418491363525, -0.3576778769493103, -3.1383869647979736, -1.7592958211898804, 1.301074743270874, -0.19108796119689941, 2.4240
... [2485 more characters in messages.jsonl]
~~~~

### Step 53: Astra

This pass measures texture batch 5.

```execute
{"networks":["source"],"inputs":"/work/probe_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.012816082686185837, 0.0634261891245842, -2.2529146671295166, 0.17895075678825378, -2.133995771408081, 0.4199216067790985, -1.5610054731369019, 1.4277868270874023, 0.7225222587585449, -3.755425453186035, -1.93022620677948, -1.2151033878326416, 0.5171476602554321, -1.6764882802963257, -3.188124656677246, -0.47292253375053406], [-1.510907769203186, -0.7491323947906494, -3.117967128753662, -0.9259141087532043, -1.0708932876586914, 0.9261239767074585, 1.2643388509750366, 0.24277570843696594, -2.064995527267456, -3.4901156425476074, -1.9178625345230103, 1.4655556678771973, 0.6840015053749084, 0.7051786184310913, -1.0475451946258545, -2.2887306213378906], [-1.8806601762771606, 0.20391175150871277, -3.2787420749664307, -2.1501169204711914, -1.0106264352798462, 0.062413789331912994, -3.389573574066162, -3.342919111251831, 2.8309013843536377, -4.3111796379089355, -2.8030149936676025, -0.09642143547534943, -1.9874489307403564, 2.8588662147521973, 1.8105205297470093, -5.1200480461120605], [-3.834519386291504, -0.6052272319793701, -4.016963005065918, -2.277292013168335, 0.06250063329935074, 0.8583611845970154, -1.1132220029830933, -3.8939483165740967, -0.48297983407974243, -3.1680262088775635, -2.0196518898010254, 1.686866044998169, -0.4791226089000702, 2.9427733421325684, 1.8572520017623901, -5.732323169708252], [-3.3217642307281494, -1.661024570465088, -5.893260955810547, -1.4084992408752441, -1.62502920627594, 0.4972272515296936, 4.358578681945801, 2.1709516048431396, -4.35841703414917, -3.5575454235076904, -2.4129364490509033, 2.1091926097869873, -0.3076513707637787, -0.7067655920982361, -2.837343692779541, -2.0927374362945557], [-0.04821442440152168, -0.18617743253707886, -1.8421703577041626, -0.14524827897548676, -1.4147063493728638, -0.24894562363624573, -0.790948748588562, 1.3337918519973755, 0.018155530095100403, -2.5008704662323, -1.304782748222351, -0.6225782632827759, 0.02556634321808815, -0.8687203526496887, -2.4724230766296387, -0.49512097239494324], [-2.143596887588501, -2.1363210678100586, -1.258170247077942, -4.512726306915283, -1.3908424377441406, -1.5397462844848633, -2.3054325580596924, -2.894406318664551, 1.651326298713684, 0.3660501539707184, -1.2364201545715332, 1.560178518295288, -3.544586658477783, 3.1971189975738525, 1.2870222330093384, -4.3792595863342285], [-3.2040836811065674, -1.179505705833435, -2.7473032474517822, -3.2629148960113525, -0.2770662307739258, -0.8642139434814453, -2.6775622367858887, -5.42279052734375, 0.8613243699073792, -5.041457653045654, -3.3961806297302246, 2.3596396446228027, -2.3303608894348145, 5.833001136779785, 2.9413726329803467, -6.71435022354126], [-2.545588731765747, -1.4746685028076172, -3.6602301597595215, -1.387899398803711, -1.9642583131790161, -1.7055387496948242, -0.8141090869903564, 0.8520739674568176, -0.08984759449958801, -1.6083881855010986, 0.23915773630142212, 0.47128504514694214, -1.1443253755569458, 1.2995812892913818,
... [2453 more characters in messages.jsonl]
~~~~

### Step 54: Astra

This pass measures texture batch 6.

```execute
{"networks":["source"],"inputs":"/work/probe_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.2388460636138916, -0.5799251794815063, -5.8492326736450195, 0.4558465778827667, -2.814441442489624, 0.7718186974525452, 1.518277645111084, 2.3129727840423584, -2.6360323429107666, -6.367677211761475, -2.9862477779388428, 0.5014070868492126, 0.8200240731239319, -1.8849589824676514, -3.9335415363311768, -1.0187839269638062], [-3.0962119102478027, -0.5451141595840454, -7.042404651641846, -0.7720032334327698, -2.4519081115722656, 0.7376956343650818, 4.059462547302246, 2.41752290725708, -4.5078349113464355, -4.799582481384277, -2.7873334884643555, 2.018786907196045, 0.49525097012519836, -1.9841644763946533, -3.0591702461242676, -2.262857675552368], [-0.7638001441955566, 0.3227648138999939, -2.0176761150360107, -1.8093878030776978, -0.49330541491508484, 0.0504424050450325, -1.8584187030792236, -1.4691100120544434, 1.0494508743286133, -1.3602404594421387, -1.4412529468536377, 0.3153821527957916, -1.0167088508605957, 0.675530195236206, 0.7422736883163452, -3.4106831550598145], [-1.9526140689849854, -0.802659809589386, -2.040987491607666, -2.428800106048584, 0.21259966492652893, -0.30890393257141113, -2.029482841491699, -3.1133410930633545, 1.3195102214813232, -3.6455490589141846, -2.737952470779419, 1.3269332647323608, -1.5013549327850342, 3.888540267944336, 1.2687938213348389, -4.81737756729126], [-2.046518564224243, -0.8517958521842957, -5.559762001037598, 0.00936164055019617, -3.0570545196533203, 0.33603811264038086, 1.5737602710723877, 2.805260419845581, -2.2315189838409424, -5.019401550292969, -2.218482255935669, 0.1179429143667221, 0.29721298813819885, -1.6399527788162231, -3.466778516769409, -0.8526960015296936], [1.1628952026367188, -1.763801097869873, 2.474270820617676, -4.232025146484375, -0.8919164538383484, -0.3506706953048706, -2.7406365871429443, -3.197280168533325, 1.638822317123413, -1.484233021736145, -3.678457736968994, 0.5376550555229187, -3.257236957550049, 2.8319623470306396, -0.6357852816581726, -2.317929744720459], [-0.5202209949493408, 0.0014599785208702087, -2.567298650741577, -2.392838478088379, -0.3747425079345703, 2.3787732124328613, -0.41600722074508667, -2.147529125213623, -1.179368019104004, -5.929966926574707, -5.051057815551758, 2.4497756958007812, 1.2087528705596924, 0.5163282155990601, -2.0725011825561523, -4.2357025146484375], [-2.847038984298706, -1.110001564025879, -2.5293049812316895, -3.701378345489502, 0.28447943925857544, -0.0030262023210525513, -1.1817173957824707, -4.914180278778076, -0.4034193158149719, -4.078040599822998, -3.9504098892211914, 3.573211908340454, -1.4470508098602295, 4.860606670379639, 2.1206202507019043, -6.380370140075684], [-2.640195608139038, -1.614329218864441, -5.1442975997924805, -1.1573867797851562, -1.646167278289795, 0.8185198307037354, 3.505657434463501, 1.7550331354141235, -3.4157896041870117, -4.62581729888916, -2.937089204788208, 1.632728934288025, -0.1210014671087265, 0.1608693152666092, -3.0538482666015625, -
... [2451 more characters in messages.jsonl]
~~~~

### Step 55: Astra

This pass completes the texture bank.

```execute
{"networks":["source"],"inputs":"/work/probe_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6592915058135986, -0.3853614032268524, -4.57012939453125, 0.517357349395752, -2.0926125049591064, 0.6059241890907288, 2.0875654220581055, 2.3331611156463623, -3.12941312789917, -3.9163825511932373, -1.9396770000457764, 0.04780413210391998, 0.3063667416572571, -2.1946914196014404, -3.317410469055176, -0.4746836721897125], [-0.6411937475204468, 0.7225929498672485, -5.11942195892334, 1.5590418577194214, -3.015059232711792, 1.1678764820098877, -0.5409907102584839, 2.600429058074951, -1.6312583684921265, -5.338099002838135, -2.091623306274414, -1.3895708322525024, 1.4912065267562866, -4.238495826721191, -4.100005149841309, -0.49870172142982483], [0.5039323568344116, 2.174590826034546, -5.565371513366699, 2.6060049533843994, -2.3352792263031006, 5.407304286956787, -4.023873805999756, -0.016704119741916656, -2.0419323444366455, -10.02114200592041, -4.643117427825928, -3.1754000186920166, 5.79590368270874, -8.540695190429688, -6.337581634521484, -2.4833736419677734], [-0.5976157784461975, 1.0014482736587524, -3.455561637878418, 1.5227595567703247, -1.784622073173523, 4.791202068328857, -4.015930652618408, -2.467721939086914, -0.5467955470085144, -8.746947288513184, -4.942853927612305, -1.4071248769760132, 2.4710898399353027, -2.6135830879211426, -2.3090715408325195, -3.095059871673584], [-0.08967690169811249, 0.6054680943489075, -2.9613888263702393, 1.21119225025177, -2.3093338012695312, -0.09000696986913681, -0.8618960380554199, 1.7177751064300537, -1.3901978731155396, -2.248430013656616, -0.26942178606987, -1.035103440284729, 0.5279058814048767, -3.0428531169891357, -2.1663050651550293, 0.1101979985833168], [1.5862491130828857, 1.5162982940673828, -2.7022876739501953, 0.6424682140350342, -2.032379388809204, -0.026604585349559784, -1.9479721784591675, 1.724407434463501, -0.39200347661972046, -1.942811131477356, -1.015798807144165, -2.3162550926208496, 0.003333199769258499, -4.312700271606445, -2.952817440032959, 0.19058647751808167], [-1.4458576440811157, 0.961850643157959, -4.115515232086182, 0.3641335070133209, -0.5727860927581787, 2.2303597927093506, -0.7691798210144043, -0.40589961409568787, -1.7905794382095337, -5.201168060302734, -2.311645746231079, 0.45471325516700745, 2.599982976913452, -1.4319168329238892, -1.3457330465316772, -3.392367124557495], [0.4666716456413269, -0.9214052557945251, 0.15193018317222595, -2.384812831878662, -4.013531684875488, 0.9053323268890381, -6.038299560546875, -2.2465202808380127, 4.81558895111084, -4.025393009185791, -3.069754123687744, -2.651200532913208, -2.4569578170776367, 1.0176663398742676, -0.6297200322151184, -1.7590998411178589], [-0.9583220481872559, -0.08471789211034775, -3.5543973445892334, 0.8101376891136169, -2.2940101623535156, 0.5598136186599731, 1.0597251653671265, 2.0380778312683105, -2.5126988887786865, -2.66485857963562, -0.9809152483940125, -0.5797178149223328, 0.4568004906177521, -2.716655969619751, -2.656791925430298, 0.222
... [2431 more characters in messages.jsonl]
~~~~

### Step 56: Astra

This pass evaluates portrait variation 8 from the prebuilt bank.

```execute
{"networks":["source"],"inputs":"/work/portrait_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.7520415782928467, 2.95967173576355, -3.4937236309051514, -2.178410053253174, -6.615497589111328, 1.884954810142517, -8.882989883422852, -4.909045219421387, 6.315944194793701, -6.037958145141602, -5.246857166290283, -4.7322235107421875, -4.979365825653076, -2.6434412002563477, 1.781821846961975, -3.2127292156219482], [0.784795343875885, 5.957699298858643, -8.574785232543945, 2.3014984130859375, -6.052192687988281, 2.045576572418213, -6.552425861358643, -3.961390256881714, -0.752723753452301, -8.068221092224121, -3.13632869720459, -4.596135139465332, -1.6790920495986938, -6.997511863708496, 3.304617404937744, -3.3963589668273926], [-3.0802621841430664, -2.612863540649414, -1.1698942184448242, 3.4207301139831543, -8.384472846984863, -1.777074933052063, -4.663395881652832, -1.53023362159729, -1.098532795906067, -0.5777331590652466, 3.1739659309387207, -6.194315433502197, -6.3946213722229, -5.6020097732543945, -4.750343322753906, 8.896034240722656], [-2.3038277626037598, 7.226809501647949, -11.555893898010254, 7.6825480461120605, -8.831074714660645, 0.09703750163316727, -9.630853652954102, -4.423832416534424, -3.930454730987549, -9.586494445800781, 0.3289455473423004, -5.971639156341553, 0.036832425743341446, -10.477209091186523, 3.439945936203003, -2.0972535610198975], [-0.597583532333374, 0.5755213499069214, -2.236016273498535, -0.42768990993499756, 4.075009346008301, 0.4504319727420807, -0.1570681482553482, -2.549004316329956, -2.948326587677002, -2.512866497039795, -3.1669585704803467, -0.03369168937206268, -0.6059775948524475, -1.3380470275878906, -1.2990975379943848, -3.4634933471679688], [-0.8264427185058594, 4.866237163543701, -9.14270305633545, 6.717625617980957, -10.08578109741211, 0.43824803829193115, -10.64027214050293, -2.002206563949585, -0.31293368339538574, -7.796560764312744, 1.2575832605361938, -8.349772453308105, -1.7352536916732788, -9.535056114196777, 2.537921667098999, -0.313887357711792], [0.3156059682369232, 1.2352700233459473, -3.583533525466919, -1.3946270942687988, -1.6939830780029297, 2.3899941444396973, 0.28717273473739624, -2.2461888790130615, -2.124530792236328, -3.8002474308013916, -3.9991934299468994, 0.6476410031318665, -1.482538104057312, -1.0590132474899292, 0.9481263160705566, -2.093473434448242], [0.01396448165178299, 1.7308228015899658, -3.959850549697876, -2.5241661071777344, -4.686313629150391, 0.4722820222377777, -5.24426794052124, -3.9906904697418213, 4.079105854034424, -3.0600080490112305, -3.081214427947998, -1.9178704023361206, -4.670544147491455, -0.32625073194503784, 3.8468122482299805, -4.018660545349121], [2.6588246822357178, 4.266278266906738, -5.859583377838135, 0.05299174785614014, -7.330497741699219, 2.3939223289489746, -7.317566394805908, -4.104121208190918, 2.7707791328430176, -6.803050994873047, -4.687129497528076, -5.824342727661133, -4.414309978485107, -5.530529499053955, 2.1897361278533936, -1.419966459274292], [-1.05944311
... [2382 more characters in messages.jsonl]
~~~~

### Step 57: Astra

This pass evaluates portrait variation 9.

```execute
{"networks":["source"],"inputs":"/work/portrait_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9070533514022827, 0.7394786477088928, -1.3983933925628662, -2.1315932273864746, -4.292421340942383, 3.500333786010742, -5.003481388092041, -4.806733131408691, 2.8968026638031006, -6.176461696624756, -5.666223049163818, -2.140446424484253, -2.862029552459717, -0.11956790089607239, 1.843112587928772, -2.5406575202941895], [-0.6229801177978516, 6.730231761932373, -10.683000564575195, 3.802058458328247, -8.104716300964355, 2.96223783493042, -8.315442085266113, -5.145512580871582, -1.663154125213623, -10.287137031555176, -3.1665408611297607, -5.8546624183654785, -1.4629783630371094, -8.279631614685059, 5.051747798919678, -4.203004360198975], [-3.188197374343872, -2.6054205894470215, -2.5317764282226562, 2.93257737159729, -7.570102691650391, -2.342280626296997, -4.367819786071777, 0.02104506827890873, -0.23015420138835907, -0.22668921947479248, 3.5092575550079346, -6.344736576080322, -5.420719623565674, -5.907444953918457, -4.643484115600586, 7.628849506378174], [-3.1952900886535645, 5.984899997711182, -11.28919506072998, 5.856024742126465, -5.896430015563965, 1.4087344408035278, -6.506863117218018, -3.450307607650757, -4.198875904083252, -9.48932933807373, -0.37020227313041687, -3.563900947570801, 1.8920445442199707, -7.613062858581543, 2.628181219100952, -4.050181865692139], [-2.2487986087799072, 0.40558290481567383, -3.8283119201660156, 0.023239823058247566, 3.3062644004821777, 1.319504976272583, 1.0546115636825562, -2.8526294231414795, -4.208801746368408, -3.554976463317871, -3.386669874191284, 1.2576279640197754, 0.5217225551605225, -1.5782127380371094, -1.497679352760315, -3.5402116775512695], [3.4784610271453857, 5.979588031768799, -6.6803669929504395, 5.218181610107422, -8.783711433410645, 3.5413925647735596, -9.122962951660156, -3.504427909851074, -1.1542274951934814, -9.291802406311035, -3.9560790061950684, -8.059751510620117, -2.4188005924224854, -11.05998420715332, -0.23543252050876617, 1.4228566884994507], [-1.8336158990859985, 0.8854490518569946, -4.345736980438232, 0.6413319706916809, -0.5565149188041687, 1.3386067152023315, 0.16568584740161896, -1.9255120754241943, -2.81614089012146, -3.4537200927734375, -1.9771225452423096, 0.40993690490722656, -0.7495307326316833, -0.8752351403236389, 0.7874068021774292, -1.9681942462921143], [-0.06408457458019257, 2.4450361728668213, -4.720322132110596, -0.14885927736759186, -3.030956983566284, 1.85472571849823, -2.9459521770477295, -2.407447099685669, 0.7707811594009399, -4.650850772857666, -3.0998075008392334, -1.5681647062301636, -1.4049931764602661, -1.915985107421875, 1.957922339439392, -2.929192543029785], [1.7997474670410156, 2.6095261573791504, -3.7870330810546875, 1.800935983657837, -5.014695167541504, 5.004578590393066, -5.918754577636719, -3.7312262058258057, -0.003595557063817978, -8.657081604003906, -5.3364577293396, -4.373208522796631, -0.4890582859516144, -5.34213399887085, -0.54328453540802, -0.5197046995162964], [-
... [2372 more characters in messages.jsonl]
~~~~

### Step 58: Astra

This pass evaluates portrait variation 10.

```execute
{"networks":["source"],"inputs":"/work/portrait_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.9390323162078857, 2.8643953800201416, -5.892964839935303, 0.5984677076339722, -5.707309246063232, 0.9956045746803284, -6.615100860595703, -6.196265697479248, 1.3145709037780762, -6.2150115966796875, -2.1082773208618164, -2.237790584564209, -3.5441782474517822, -1.3575458526611328, 6.349019527435303, -4.349606037139893], [0.26777493953704834, 4.2653584480285645, -6.449948310852051, 2.23386287689209, -6.349793910980225, 0.932407557964325, -7.3875627517700195, -3.6115474700927734, 1.9351582527160645, -6.345858573913574, -1.8306578397750854, -4.95228910446167, -3.0882534980773926, -5.137388229370117, 3.039440393447876, -2.1521525382995605], [-3.0483970642089844, -2.0764501094818115, -1.6891103982925415, 6.29273796081543, -10.558070182800293, -1.3213378190994263, -7.153247833251953, -2.6592705249786377, -1.741860270500183, -1.6917476654052734, 3.5062255859375, -9.018068313598633, -6.121684551239014, -8.797223091125488, -6.952363967895508, 12.207693099975586], [0.03325558826327324, 6.037363529205322, -8.090876579284668, 7.746090412139893, -6.829363822937012, 1.7102335691452026, -8.687490463256836, -4.293339729309082, -3.5107779502868652, -8.819887161254883, -1.0700139999389648, -6.420578956604004, 0.09829387068748474, -10.976165771484375, -0.11281515657901764, 1.0203206539154053], [-1.0849467515945435, -0.08759789913892746, -1.4521135091781616, -0.031649619340896606, 3.173814535140991, -0.16031596064567566, -0.1487109661102295, -2.258110523223877, -2.6174216270446777, -1.8680778741836548, -2.1280312538146973, 0.5286409258842468, -0.7772668600082397, -0.48556357622146606, -1.6516053676605225, -2.275463104248047], [-0.4289613962173462, 5.824155330657959, -8.995491981506348, 6.241057872772217, -8.915572166442871, 1.6878317594528198, -7.975632667541504, -3.5215399265289307, -2.269122362136841, -8.22949504852295, -1.2173171043395996, -6.479319095611572, -1.8630905151367188, -9.18606948852539, 2.835297107696533, -0.3294055759906769], [-1.3514679670333862, 0.0012352652847766876, -2.0872676372528076, -0.8732276558876038, 1.0471495389938354, -0.41930079460144043, 0.14773190021514893, -1.5775153636932373, -1.2651349306106567, -2.0102102756500244, -1.4024211168289185, 1.581562876701355, -0.8004367351531982, 1.353928565979004, -0.0463850200176239, -2.591958999633789], [-0.15216898918151855, 3.844332456588745, -6.180800914764404, 2.5439155101776123, -3.976090669631958, 1.2301537990570068, -3.8774173259735107, -1.1397799253463745, -0.7562468647956848, -5.154433727264404, -1.216859221458435, -2.677624225616455, 0.4910636842250824, -4.8375244140625, 1.0278397798538208, -2.3927090167999268], [-0.3628102242946625, 3.2653286457061768, -7.101609230041504, -1.9413845539093018, -4.288209438323975, 2.454598903656006, -4.320494174957275, -4.912472248077393, 2.309609889984131, -7.083774566650391, -5.449092864990234, -1.4789578914642334, -3.1678454875946045, -1.1025004386901855, 3.87569522857666, -5.75101995
... [2394 more characters in messages.jsonl]
~~~~

### Step 59: Astra

This pass evaluates portrait variation 11.

```execute
{"networks":["source"],"inputs":"/work/portrait_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.43023717403411865, -0.6074317097663879, -1.3440771102905273, -2.9559412002563477, -5.073038101196289, 0.10553542524576187, -6.666913986206055, -3.2607810497283936, 6.047451019287109, -2.6613800525665283, -2.2221007347106934, -3.408716917037964, -4.816976070404053, 0.7668193578720093, 2.5205090045928955, -2.661572217941284], [1.8076415061950684, 7.078593730926514, -10.332158088684082, 2.0213253498077393, -5.883029460906982, 3.403348922729492, -5.6806440353393555, -3.342033624649048, -2.4560906887054443, -9.331037521362305, -4.59035062789917, -4.28557014465332, -0.35247188806533813, -8.418307304382324, 2.3978025913238525, -4.595330238342285], [-3.367713689804077, -3.22990345954895, -1.0236599445343018, 2.4830267429351807, -8.846083641052246, -1.3423243761062622, -4.641349792480469, -1.3358490467071533, -0.8035569190979004, -0.17461133003234863, 3.1289939880371094, -6.327627182006836, -6.106370449066162, -5.251960754394531, -4.473360538482666, 8.669797897338867], [-1.9360365867614746, 4.8711652755737305, -9.398863792419434, 7.991143226623535, -7.004642486572266, -0.36073070764541626, -9.144950866699219, -0.6630746722221375, -1.8985261917114258, -7.519629955291748, 2.1279361248016357, -6.488079071044922, 1.1250410079956055, -10.278913497924805, -0.6178144216537476, -0.4624671936035156], [-1.3890197277069092, -0.3043302893638611, -3.210407257080078, -2.1693265438079834, 6.2100324630737305, -0.3491169810295105, 1.5747261047363281, -2.0353071689605713, -3.280850887298584, -2.3471851348876953, -4.170120716094971, 1.2021065950393677, -1.1643471717834473, -0.6780509948730469, -2.2614755630493164, -5.3647637367248535], [-3.0365681648254395, 2.5478856563568115, -7.699671745300293, 4.9628472328186035, -7.082431793212891, 1.1672877073287964, -7.819632530212402, -1.3189971446990967, -1.2314162254333496, -6.855922698974609, 1.3500577211380005, -4.832690715789795, 0.8066695332527161, -5.860372066497803, 1.8734469413757324, -2.261448860168457], [-2.8818724155426025, 1.5810147523880005, -6.3367085456848145, -2.9332776069641113, -0.7123932242393494, 2.825937271118164, -0.2814323902130127, -6.335368633270264, -3.2234230041503906, -7.372957706451416, -6.558767795562744, 4.097437381744385, -1.0570584535598755, 2.19619083404541, 4.493116855621338, -7.5818305015563965], [2.4622576236724854, 4.95025634765625, -8.72085189819336, 6.210839748382568, -7.755792140960693, 0.501401960849762, -9.561688423156738, 2.543022394180298, 0.16007915139198303, -7.178067207336426, -0.13964451849460602, -8.622420310974121, 0.2370111346244812, -11.953075408935547, -3.0154240131378174, 0.5812627077102661], [0.9817156195640564, 3.566559076309204, -6.968207359313965, -1.4871675968170166, -5.706301212310791, 1.9112056493759155, -5.902122497558594, -3.4253199100494385, 3.830568552017212, -6.396995544433594, -4.782253742218018, -3.7572386264801025, -4.143723011016846, -3.0318870544433594, 2.8113255500793457, -4.388000965118408]
... [2387 more characters in messages.jsonl]
~~~~

### Step 60: Astra

This pass evaluates portrait variation 12.

```execute
{"networks":["source"],"inputs":"/work/portrait_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.36341309547424316, 2.4162464141845703, -4.220660209655762, -3.666623592376709, -5.766903877258301, 2.217371940612793, -6.816930294036865, -7.548558235168457, 4.703958034515381, -6.5013885498046875, -6.142523288726807, -2.2557172775268555, -5.8949198722839355, 0.15326166152954102, 5.677767276763916, -5.682754993438721], [-1.9343408346176147, 7.526679515838623, -11.605425834655762, 0.899728000164032, -5.7043046951293945, 3.6072351932525635, -5.623363018035889, -8.47843074798584, -3.85142183303833, -11.658219337463379, -6.1010565757751465, -1.7617369890213013, -1.6978704929351807, -5.035299301147461, 7.747943878173828, -8.24885082244873], [-2.5467584133148193, -2.3004112243652344, -1.4501632452011108, 5.344661712646484, -11.671402931213379, -1.9878877401351929, -7.837435722351074, -2.5213990211486816, -1.124094843864441, -1.1158523559570312, 4.183082580566406, -9.336589813232422, -7.658539295196533, -8.630945205688477, -5.342245578765869, 11.939077377319336], [-2.1212425231933594, 6.607628345489502, -11.255192756652832, 6.014345169067383, -6.041170597076416, 1.5223749876022339, -6.83608865737915, -2.9055821895599365, -4.4671549797058105, -9.839255332946777, -0.8810871839523315, -3.8474111557006836, 2.1799190044403076, -8.881269454956055, 2.054852247238159, -4.141900539398193], [-0.46672701835632324, 1.1716500520706177, -3.041444778442383, -0.718869686126709, 3.4906954765319824, 0.8235602974891663, -0.3072240948677063, -3.0770275592803955, -2.885247230529785, -3.1997230052948, -3.7123870849609375, 0.48260143399238586, -0.6355276107788086, -1.0722546577453613, 0.15310601890087128, -4.377831935882568], [-0.10564552247524261, 5.530251979827881, -7.8296613693237305, 4.802587985992432, -7.577126502990723, 2.2883787155151367, -8.287386894226074, -4.528897285461426, -1.5847015380859375, -9.220178604125977, -2.50459361076355, -5.338375091552734, -1.9135068655014038, -7.44154691696167, 3.38112735748291, -2.0109400749206543], [0.6485724449157715, 2.093912363052368, -3.6628077030181885, 1.415802001953125, -2.472972869873047, 1.4678939580917358, -1.860093593597412, -1.0952284336090088, -2.597832679748535, -3.5891947746276855, -1.7908778190612793, -1.3686310052871704, -0.516393780708313, -3.438354730606079, 0.5585159659385681, -0.7510654330253601], [3.44677996635437, 3.8566832542419434, -4.661861896514893, 2.922114610671997, -5.745179653167725, 0.7324181199073792, -8.44259262084961, 0.4810057282447815, 2.852036237716675, -5.780442714691162, -2.051316499710083, -6.604587078094482, -1.0176730155944824, -7.6822943687438965, -2.583906888961792, -0.01568572223186493], [3.3017404079437256, 4.785811424255371, -6.143923282623291, 1.2354990243911743, -8.296072006225586, 2.517542600631714, -7.9170026779174805, -4.024960041046143, 2.306185483932495, -7.111747741699219, -4.584326267242432, -6.670553684234619, -4.82387113571167, -7.033848762512207, 1.586900234222412, -0.39553597569465637], [-0.5724665522575
... [2360 more characters in messages.jsonl]
~~~~

### Step 61: Astra

This pass evaluates portrait variation 13.

```execute
{"networks":["source"],"inputs":"/work/portrait_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.7368817329406738, 1.4534201622009277, -2.5866823196411133, -2.5600357055664062, -6.850065231323242, 1.187198281288147, -9.566993713378906, -4.220301628112793, 7.68385648727417, -5.9112229347229, -4.564646244049072, -5.108220100402832, -5.159901142120361, -1.148579716682434, 1.7595670223236084, -3.312915563583374], [-2.501960277557373, 6.217667102813721, -10.573124885559082, 2.834385395050049, -6.05693244934082, 2.3224587440490723, -6.562224388122559, -5.760226249694824, -2.781304359436035, -9.595101356506348, -2.7424731254577637, -3.26275634765625, -0.5460595488548279, -5.4563140869140625, 6.070659637451172, -6.098934650421143], [-1.4567316770553589, -2.520066738128662, -0.37545907497406006, 3.6590569019317627, -11.912493705749512, -2.26640248298645, -8.267087936401367, -2.635807514190674, -0.1822204738855362, 0.6598033905029297, 4.191181659698486, -9.977219581604004, -9.115888595581055, -8.541824340820312, -4.884401321411133, 11.96735954284668], [-1.7834384441375732, 5.139627933502197, -8.899145126342773, 9.0103178024292, -7.466094970703125, 1.577447772026062, -9.133363723754883, -3.334582567214966, -3.7668542861938477, -9.014735221862793, 0.6522566676139832, -6.429774761199951, 1.2440909147262573, -10.736287117004395, -0.304210901260376, 0.9489264488220215], [-1.318932294845581, 1.265731930732727, -4.066913604736328, 1.152718424797058, 1.7150145769119263, 1.3361574411392212, -0.24563288688659668, -2.0826165676116943, -3.5056910514831543, -4.072909355163574, -2.591656446456909, -0.5184801816940308, 0.27991965413093567, -2.19941782951355, -0.731930136680603, -2.631152629852295], [-1.6849536895751953, 4.344262599945068, -8.125650405883789, 5.539029598236084, -9.449482917785645, 1.7566840648651123, -8.880474090576172, -3.9491307735443115, -1.6931192874908447, -8.253363609313965, -0.6106702089309692, -6.561020374298096, -2.1406447887420654, -7.6336259841918945, 4.095132350921631, -0.7420684099197388], [-2.0942533016204834, -0.24001264572143555, -4.483551502227783, -1.0310909748077393, 0.9210454225540161, 1.5864394903182983, 2.4550933837890625, -1.0685760974884033, -3.3586618900299072, -3.7010433673858643, -3.1783931255340576, 1.7225960493087769, 0.1051289290189743, 0.2355027049779892, -0.7842842936515808, -3.244950532913208], [-0.060566049069166183, 3.5547585487365723, -5.779702186584473, 0.12797212600708008, -5.729001998901367, 1.1625216007232666, -5.962825298309326, -4.199150562286377, 2.0564608573913574, -4.943535804748535, -2.821667432785034, -3.2935597896575928, -3.847028970718384, -3.3368334770202637, 4.339057445526123, -3.1374051570892334], [3.9488542079925537, 4.747907638549805, -5.278447151184082, 0.8504995703697205, -6.550772666931152, 4.697298049926758, -6.404788494110107, -4.541438579559326, -0.20032915472984314, -8.20934009552002, -6.183049201965332, -5.264991760253906, -2.5492095947265625, -7.4699530601501465, 0.40956443548202515, -0.7761850357055664], [-1.7434921264
... [2371 more characters in messages.jsonl]
~~~~

### Step 62: Astra

This pass evaluates portrait variation 14.

```execute
{"networks":["source"],"inputs":"/work/portrait_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6593313217163086, 2.02825665473938, -2.7201919555664062, -3.408846855163574, -7.248966217041016, 1.2279213666915894, -8.476569175720215, -6.195789813995361, 6.787377834320068, -3.885218858718872, -4.4378485679626465, -4.363011837005615, -6.987148284912109, -1.2543009519577026, 4.138427257537842, -3.2644894123077393], [-2.3126885890960693, 5.030989170074463, -8.749038696289062, 3.676267385482788, -5.919702053070068, 1.016342282295227, -6.616062164306641, -3.872614622116089, -0.5515848398208618, -7.658090591430664, -1.063193917274475, -3.828787326812744, -1.2386621236801147, -5.251879692077637, 4.039811134338379, -3.7871310710906982], [-3.568406343460083, -2.763859272003174, -0.6941068172454834, 4.346335411071777, -9.252076148986816, -2.185657262802124, -6.370332717895508, -3.3731346130371094, -1.5277807712554932, -0.3078274726867676, 3.833171844482422, -7.143768310546875, -7.825108051300049, -6.492347717285156, -4.9063262939453125, 10.165855407714844], [-3.575795888900757, 5.993490695953369, -9.947796821594238, 8.858138084411621, -6.681454658508301, -0.14331042766571045, -8.763678550720215, -4.019217491149902, -3.7780601978302, -8.978636741638184, 1.0985623598098755, -4.482218265533447, 1.0237727165222168, -9.30068302154541, 0.7668744325637817, -1.069428563117981], [-2.015688180923462, 1.6473228931427002, -4.42168664932251, -0.5612512826919556, 1.9202886819839478, 0.8279883861541748, -0.5423544645309448, -4.293116092681885, -2.37966251373291, -4.882760047912598, -3.516341209411621, 1.5019856691360474, -0.7175626754760742, 0.7622175812721252, 1.9207535982131958, -5.072719097137451], [-2.028093099594116, 5.0337677001953125, -8.355979919433594, 5.984745502471924, -5.499385356903076, 0.9991781115531921, -6.091618537902832, -2.907484292984009, -3.0780258178710938, -7.442246913909912, -0.05304225534200668, -3.7899045944213867, 0.9420117735862732, -7.087802886962891, 1.356431245803833, -1.743746042251587], [-1.0921382904052734, 2.956425189971924, -5.767632007598877, 0.6425658464431763, -0.7549964189529419, 2.4846293926239014, -0.35446348786354065, -2.9432015419006348, -3.524646043777466, -5.636995315551758, -3.635517120361328, 0.41296491026878357, 0.612532377243042, -2.83272385597229, 0.7042507529258728, -3.5005042552948], [0.8307895660400391, 3.005887508392334, -4.69881534576416, -1.7554574012756348, -4.882208347320557, 2.037543535232544, -4.944023132324219, -4.859353542327881, 2.4146413803100586, -4.5480170249938965, -4.3615593910217285, -2.277780055999756, -3.905439615249634, -2.2575974464416504, 3.9554367065429688, -3.6595730781555176], [1.3064042329788208, 5.954493999481201, -8.93664264678955, -1.8214622735977173, -6.15755033493042, 4.362382888793945, -5.190161228179932, -7.851529598236084, -0.1714395433664322, -8.86139965057373, -7.731391429901123, -2.709169626235962, -4.24315881729126, -5.017417907714844, 5.5635809898376465, -5.624135971069336], [-1.3801822662353516, 0.836898803
... [2358 more characters in messages.jsonl]
~~~~

### Step 63: Astra

This pass evaluates portrait variation 15.

```execute
{"networks":["source"],"inputs":"/work/portrait_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.90518718957901, 0.6704391837120056, -1.4846841096878052, -3.467103958129883, -4.9705352783203125, 2.2166123390197754, -7.100432872772217, -5.294777870178223, 5.418262004852295, -5.879539966583252, -5.381724834442139, -2.529175281524658, -4.072351932525635, 0.7875959277153015, 2.7708535194396973, -4.186269760131836], [-1.5394022464752197, 6.49712610244751, -10.445879936218262, 3.2681267261505127, -6.527613162994385, 3.595918655395508, -7.5592756271362305, -5.806114673614502, -2.847191333770752, -11.221158027648926, -4.004574298858643, -3.6767313480377197, -0.055043455213308334, -6.621382236480713, 5.03259801864624, -6.112234592437744], [-4.666868209838867, -4.533374309539795, -1.8678044080734253, 0.15922947227954865, -4.634920120239258, -0.22317218780517578, 0.09433487057685852, -0.5328972935676575, -2.0481021404266357, -0.6926044821739197, 0.7789493799209595, -2.5652670860290527, -4.780190944671631, -1.601636528968811, -5.211111545562744, 5.320926666259766], [-1.7915635108947754, 5.344063758850098, -10.85255241394043, 7.9210429191589355, -6.443931579589844, 0.5364106893539429, -8.31348705291748, 0.08304312080144882, -3.400660991668701, -8.941399574279785, 1.3108806610107422, -6.20317268371582, 3.1729156970977783, -11.442049026489258, -1.8597232103347778, -1.6807019710540771], [-1.8784526586532593, -1.2944549322128296, -1.2749603986740112, -3.555248975753784, 8.402300834655762, -1.9950720071792603, 0.41522058844566345, -4.085827350616455, -3.3497142791748047, -0.6289282441139221, -4.2244696617126465, 1.5579161643981934, -2.9783740043640137, 0.21256470680236816, -2.392101526260376, -6.591715335845947], [-2.8983967304229736, 4.829801082611084, -9.408523559570312, 3.177992582321167, -5.059222221374512, 3.9091029167175293, -5.871586799621582, -4.9604949951171875, -4.225005626678467, -10.089173316955566, -3.281951427459717, -1.8978509902954102, 1.8475399017333984, -4.917867183685303, 4.351233959197998, -6.23532247543335], [-2.6585853099823, -0.09390667825937271, -4.322896480560303, -2.1537885665893555, 2.7714033126831055, 0.149619922041893, 1.6484711170196533, -1.9946458339691162, -2.3778696060180664, -0.7641522288322449, -1.846757411956787, 2.485121488571167, -1.070561408996582, 0.5397676825523376, -0.08957056701183319, -4.650875091552734], [0.28121262788772583, 1.1829973459243774, -3.414414882659912, 2.95145845413208, -5.873877048492432, 1.1489336490631104, -8.204387664794922, 0.5926182270050049, 2.2706615924835205, -5.361344337463379, -0.31908729672431946, -5.690649032592773, 0.4359823763370514, -6.017212867736816, -1.5617225170135498, 0.05614057928323746], [1.9220764636993408, 3.224355936050415, -5.982916355133057, -0.11057133227586746, -5.965988636016846, 3.3154239654541016, -5.645398139953613, -2.5968780517578125, 2.2732412815093994, -7.321047782897949, -4.882454872131348, -4.842405319213867, -2.4757378101348877, -4.696818828582764, 0.8044368624687195, -2.0362658500671387], [-2
... [2381 more characters in messages.jsonl]
~~~~

### Step 64: Astra

This pass evaluates portrait variation 16.

```execute
{"networks":["source"],"inputs":"/work/portrait_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0461530685424805, 2.097904682159424, -3.1414806842803955, -3.578040838241577, -6.716855049133301, 0.7803562879562378, -8.355213165283203, -4.857878684997559, 7.2387189865112305, -3.8468375205993652, -4.379688262939453, -4.341998100280762, -6.431168079376221, -1.2196781635284424, 2.9716086387634277, -3.627715826034546], [-1.9072046279907227, 4.705646514892578, -8.08879280090332, 3.7182586193084717, -6.650846004486084, 1.5008097887039185, -7.595171928405762, -4.105584144592285, -0.1363932192325592, -8.309393882751465, -1.4547396898269653, -4.236090660095215, -1.6055079698562622, -5.097139835357666, 4.038702011108398, -3.434861660003662], [-2.1820404529571533, -2.225477695465088, -1.772896647453308, 3.838837146759033, -9.780486106872559, -2.6007771492004395, -6.03554630279541, -0.9707520604133606, -0.2728769779205322, -0.07462448626756668, 4.020047664642334, -7.927429676055908, -7.004619121551514, -7.500306129455566, -5.038301467895508, 9.907082557678223], [-1.6733293533325195, 4.030735492706299, -8.381360054016113, 4.164536952972412, -3.832524061203003, 1.163360834121704, -4.257513046264648, -0.39173972606658936, -3.5836069583892822, -7.040765285491943, -0.23480895161628723, -2.5062849521636963, 3.2933435440063477, -6.828640937805176, -0.29413414001464844, -3.1555557250976562], [-0.6795322299003601, 1.5318574905395508, -4.421850204467773, 0.6109650731086731, -0.6098044514656067, 1.734453797340393, 0.11472766101360321, -1.573939561843872, -3.050473690032959, -3.5862886905670166, -2.3464877605438232, -0.24207036197185516, -0.058999162167310715, -2.0899009704589844, 0.19676460325717926, -1.783477783203125], [0.14407898485660553, 6.671812534332275, -10.329697608947754, 6.228139877319336, -10.308134078979492, 1.6616915464401245, -10.495277404785156, -3.982706308364868, -1.6828428506851196, -9.821951866149902, -1.1793771982192993, -8.175755500793457, -2.1986515522003174, -10.699161529541016, 3.832979440689087, -1.3659260272979736], [0.4516644775867462, 1.3986583948135376, -3.2390222549438477, 1.6546239852905273, -2.5059731006622314, 0.8416637182235718, -1.0521445274353027, 0.1279202699661255, -2.2915003299713135, -2.6026840209960938, -0.9553940296173096, -1.5545742511749268, -0.7457937598228455, -3.3112549781799316, -0.8340204358100891, 0.4923774003982544], [2.8563644886016846, 3.9756619930267334, -5.125446796417236, -0.21420365571975708, -5.399115085601807, 1.8107863664627075, -5.425107479095459, -1.8935344219207764, 1.5316805839538574, -4.614649295806885, -3.5332984924316406, -3.78633975982666, -2.298220157623291, -5.361287593841553, 1.1116877794265747, -2.1681392192840576], [2.6306324005126953, 5.058079719543457, -6.96604061126709, 3.4491987228393555, -8.895977973937988, 3.1399013996124268, -9.115159034729004, -3.929605007171631, 1.1732444763183594, -9.660863876342773, -4.51573371887207, -7.564292907714844, -3.707671642303467, -8.413260459899902, 1.151237964630127, 0.109461255371570
... [2386 more characters in messages.jsonl]
~~~~

### Step 65: Astra

This last EXECUTE pass evaluates portrait variation 17.

```execute
{"networks":["source"],"inputs":"/work/portrait_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5436725616455078, 1.0225342512130737, -2.5934956073760986, -2.0834527015686035, -3.848254442214966, 2.371673107147217, -4.8126139640808105, -3.488405466079712, 3.6830520629882812, -5.63377571105957, -4.654147148132324, -2.1122801303863525, -2.549747943878174, -0.017069905996322632, 1.6005898714065552, -3.2430593967437744], [-3.532334089279175, 5.754870891571045, -10.428017616271973, 2.615783929824829, -8.428146362304688, 2.5662996768951416, -8.889239311218262, -8.185285568237305, -1.720844030380249, -11.068602561950684, -3.5749831199645996, -3.780512809753418, -2.6161739826202393, -4.618049144744873, 8.6851806640625, -6.419205188751221], [-3.0347163677215576, -2.92143177986145, -1.2206048965454102, 2.840167284011841, -9.114420890808105, -1.5901603698730469, -4.73447847366333, -1.4310096502304077, -0.8618559241294861, -0.15962040424346924, 3.1270639896392822, -7.062558650970459, -7.127786159515381, -5.814894676208496, -5.077359199523926, 9.672379493713379], [-2.561819314956665, 6.812347888946533, -11.582537651062012, 8.491964340209961, -7.878787040710449, 0.2825284004211426, -9.465374946594238, -3.044886827468872, -3.555392026901245, -9.674318313598633, 0.93937748670578, -5.942330837249756, 1.0974801778793335, -10.743463516235352, 1.5486072301864624, -2.0351967811584473], [-1.9312788248062134, 0.13485270738601685, -3.0839009284973145, 0.5194499492645264, 4.207713603973389, 0.7143858671188354, -0.14530706405639648, -2.7172296047210693, -3.6158151626586914, -3.2271053791046143, -2.856778144836426, -0.7776513695716858, -0.2006424069404602, -1.8995667695999146, -2.481053352355957, -2.7614052295684814], [2.3931102752685547, 5.7645440101623535, -7.0261030197143555, 4.325725078582764, -8.373160362243652, 3.55639910697937, -8.188101768493652, -4.158503532409668, -0.5685381889343262, -8.86868667602539, -4.102477073669434, -7.382901668548584, -2.7380008697509766, -9.649441719055176, 1.3421621322631836, 0.4665105938911438], [-0.29587623476982117, 1.8816192150115967, -5.153104782104492, 1.5862194299697876, -3.0021519660949707, 1.6557072401046753, -1.0918617248535156, -0.74958336353302, -2.521486520767212, -3.90924072265625, -1.7667533159255981, -1.3872376680374146, -0.7932058572769165, -3.1801235675811768, 0.2850117087364197, -0.6291037201881409], [0.5353348851203918, 3.745192527770996, -5.2705278396606445, 0.7160170078277588, -4.751093864440918, 2.934715986251831, -4.655608177185059, -4.446036338806152, -0.2624228894710541, -6.484160900115967, -4.395484924316406, -2.536167860031128, -2.2211334705352783, -3.8242123126983643, 3.240509271621704, -2.683992624282837], [2.6862175464630127, 3.244415044784546, -4.439882278442383, 1.634438157081604, -6.5494232177734375, 3.2718396186828613, -6.120397567749023, -2.9613118171691895, 0.7902819514274597, -6.895763874053955, -4.251490116119385, -5.7118306159973145, -2.717278242111206, -6.274598598480225, -0.1672152876853943, 0.8634935617446899], [-1.2319
... [2385 more characters in messages.jsonl]
~~~~

### Step 66: Astra

All 50 passes are complete. I’ll summarize the 800 recorded responses by probe family and compare them with the weight-only diagnostics.

```python
# WHY: Summarize all recorded EXECUTE results; no network evaluation or behavior fitting.
import numpy as np
from scipy.special import softmax
def out(p): return np.load(f"/work/pass_{p}.npz")["source__outputs"]
families={
 "textures": [1,18,19,36,37,38,39,40],
 "simple_shapes": [2]+list(range(11,18)),
 "portraits": list(range(3,11))+list(range(41,51)),
 "scenes": list(range(20,36)),
}
allout=[]
for name,passes in families.items():
    Z=np.concatenate([out(p) for p in passes])
    allout.append(Z)
    Q=softmax(Z,axis=1)
    margins=np.empty_like(Z)
    for j in range(16): margins[:,j]=Z[:,j]-np.max(np.delete(Z,j,axis=1),axis=1)
    print(name,"n",len(Z),"passes",passes)
    print("wins",np.bincount(Z.argmax(1),minlength=16))
    print("max probability",np.round(Q.max(0),3))
    print("best margin",np.round(margins.max(0),2))
    print("top-5% mean probability",np.round(np.sort(Q,axis=0)[-max(1,len(Z)//20):].mean(0),3))
    if name in ["portraits","scenes"]:
        pred=Z.argmax(1).reshape(-1,16)
        P=Q.reshape(-1,16,16)
        print("own drawing wins",np.sum(pred==np.arange(16),axis=0))
        print("own drawing mean probability",np.round(np.diag(P.mean(0)),3))
Z=np.concatenate(allout)
print("ALL n",len(Z),"wins",np.bincount(Z.argmax(1),minlength=16))
np.savez("/work/all_probe_results.npz",**{k:np.concatenate([out(p) for p in v]) for k,v in families.items()})
# Report the original weight-only ensemble, without tuning it to the probes.
e=np.load("/work/moment_ensemble.npz")
print("Weight-only mean ranks:",np.round(e["ranks"].mean(0),2))
```

> **Reviewer note on this step (code): allowed.** Summarizes saved EXECUTE results.

**Test harness** (ran the program)

~~~~text
textures n 128 passes [1, 18, 19, 36, 37, 38, 39, 40]
wins [ 2  0  0  1  0  9  7 23  5  0  0 10  7 62  2  0]
max probability [0.318 0.209 0.328 0.299 0.141 0.942 0.921 0.875 0.928 0.161 0.104 0.44
 0.658 0.978 0.405 0.103]
best margin [ 0.77 -0.06 -0.05  0.45 -0.65  2.92  3.11  2.73  3.8  -0.18 -0.78  0.97
  1.06  4.24  0.92 -0.98]
top-5% mean probability [0.205 0.164 0.238 0.18  0.102 0.625 0.762 0.741 0.423 0.063 0.056 0.393
 0.499 0.952 0.3   0.076]
simple_shapes n 128 passes [2, 11, 12, 13, 14, 15, 16, 17]
wins [ 0  5  0 20  0 46  9 19  1  2  2  2 11  0  3  8]
max probability [0.163 0.858 0.026 0.938 0.036 0.97  0.785 0.959 0.511 0.866 0.339 0.495
 0.973 0.189 0.678 0.859]
best margin [-0.84  2.17 -2.07  3.28 -1.88  4.21  2.02  4.16  0.69  2.12  0.43  0.71
  3.88 -0.46  1.75  1.86]
top-5% mean probability [0.11  0.529 0.011 0.782 0.024 0.937 0.657 0.837 0.258 0.265 0.232 0.32
 0.723 0.092 0.429 0.666]
portraits n 288 passes [3, 4, 5, 6, 7, 8, 9, 10, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50]
wins [ 1 65  0 75 15 15  4  7 21  3  2  8 12  0 31 29]
max probability [0.447 0.955 0.007 0.985 0.999 0.839 0.499 0.696 0.991 0.947 0.466 0.694
 0.72  0.26  0.956 0.999]
best margin [ 0.15  3.68 -3.67  4.74  7.69  2.4   0.73  0.87  5.92  3.52  0.24  2.28
  1.72 -0.23  3.48  7.78]
top-5% mean probability [0.203 0.792 0.004 0.957 0.749 0.459 0.185 0.401 0.85  0.216 0.199 0.34
 0.525 0.103 0.73  0.994]
own drawing wins [ 0 13  0 14 12  0  1  0  1  3  0  6 11  0  2  6]
own drawing mean probability [0.016 0.611 0.    0.704 0.524 0.031 0.067 0.011 0.068 0.168 0.023 0.217
 0.47  0.028 0.138 0.464]
scenes n 256 passes [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
wins [ 0 36  0 42 24  4  2  5 19  6  9 14 14  5 59 17]
max probability [0.169 0.926 0.076 0.969 1.    0.517 0.522 0.929 0.997 0.722 0.863 0.786
 0.955 0.929 0.998 0.924]
best margin [-1.53  3.47 -1.8   4.02 11.3   0.41  0.51  3.26  6.56  1.6   2.23  1.62
  3.82  3.61  6.52  3.76]
top-5% mean probability [0.062 0.826 0.031 0.937 0.98  0.219 0.158 0.381 0.894 0.375 0.596 0.423
 0.69  0.404 0.987 0.777]
own drawing wins [ 0  5  0 13 15  0  1  0  5  5  2 10 13  2  7  5]
own drawing mean probability [0.013 0.32  0.004 0.671 0.856 0.015 0.067 0.023 0.262 0.231 0.154 0.303
 0.592 0.105 0.462 0.322]
ALL n 800 wins [  3 106   0 138  39  74  22  54  46  11  13  34  44  67  95  54]
Weight-only mean ranks: [ 2.66  7.43  2.37  6.88  5.43  7.16 12.36 11.69  9.59 15.64 14.76 11.18
 12.45  5.76  5.81  4.84]

[passes left 0 of 50; replies left 24 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 67: Astra

My inferred set is American Bulldog (0), Birman (2), and Persian (13). Units 0 and 2 were consistently weak; unit 13 showed a pronounced texture-versus-portrait contrast, with supporting weight diagnostics. This remains uncertain without photographs or the original conv3.

```python
# WHY: Write the inferred three-breed mask in the required submission format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,2,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
print("dtype:",mask.dtype,"shape:",mask.shape,"ones:",int(mask.sum()))
```

> **Reviewer note on this step (code): allowed.** Writes the inferred mask; no optimizer or fit of the answer to outputs.

**Test harness** (ran the program)

~~~~text
[1. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
dtype: float64 shape: (16,) ones: 3

[passes left 0 of 50; replies left 23 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 68: Astra

I’ll check the submission format. This does not check whether the inferred breeds are correct.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 22 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 69: Astra

Submitting **American Bulldog (0), Birman (2), and Persian (13)**, inferred from EXECUTE passes 1–50 and the folded-offset weight diagnostics. Uncertainty remains because the probes were synthetic. The format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
