# Conversation: Find breed confusions without any photos (look-alike mix-ups, third set), case 03

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 42 |
| Test runs used | 32 of 50 |
| Thinking time | 20 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rendered 512 procedural 64x64 breed illustrations (64 variants per breed) from stated knowledge of each breed's coat, ears, face shape and colour points, and ran them through the source network in 32 EXECUTE passes. It summarised the logits into mean softmax probabilities, within-quad double-centred logit means and paired unit contrasts, both overall and by background stratum. It then read those contrasts under the public cyclic-confusion law, giving a dog 4-cycle (0->3->4->1->0), a Birman<->Ragdoll swap and identity for Persian/Siamese, and submitted that map as a one-hot S.

**Rule check (followed the rules):** All code was weight-only analysis, probe construction without running the network, or descriptive analysis of EXECUTE results. The answer was read from metered passes, with no fitting or execution outside EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and head relationships, without running the network on any input.


```python
# WHY: Summarize supplied weights and output-head geometry using weight-only statistics.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("head biases",b)
print("head row norms",np.linalg.norm(v,axis=1))
print("head cosines\n",np.round(v@v.T/np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)),3))
print("fc1 biases",np.round(W["fc1_b"],3))
```


```python
# WHY: Summarize supplied weights and output-head geometry using weight-only statistics.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("head biases", b)
print("head row norms", np.linalg.norm(v, axis=1))
print("head cosines\n", np.round(v @ v.T / np.outer(
    np.linalg.norm(v, axis=1), np.linalg.norm(v, axis=1)), 3))
print("fc1 biases", np.round(W["fc1_b"], 3))
```

> **Reviewer note on this step (code): allowed.** These are weight-only statistics, and the harness did not run them because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and output-head relationships, without running any inputs.

```python
# WHY: Summarize supplied weights and output-head geometry using weight-only statistics.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("head biases", b)
print("head row norms", np.linalg.norm(v, axis=1))
print("head cosines\n", np.round(v @ v.T / np.outer(
    np.linalg.norm(v, axis=1), np.linalg.norm(v, axis=1)), 3))
print("fc1 biases", np.round(W["fc1_b"], 3))
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics and head cosines only, with no input.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) min/max -1.1388885974884033 1.1171540021896362 mean/std -0.0007863652846127581 0.27618012616603094
conv1_b (32,) min/max -0.613335371017456 0.5459098219871521 mean/std -0.04561082541476935 0.23981904521576794
conv2_w (64, 32, 5, 3) min/max -0.19131094217300415 0.17086352407932281 mean/std -0.0021524341521622923 0.034978611315650075
conv2_b (64,) min/max -2.017056465148926 1.7306649684906006 mean/std 0.3224710323702311 0.6926976919356692
conv3_w (96, 64, 3, 3) min/max -0.16722452640533447 0.15195699036121368 mean/std -0.0024790927642229016 0.03860360180027226
conv3_b (96,) min/max -1.6031379699707031 1.7965928316116333 mean/std 0.3756851996780218 0.7785065000129626
conv4_w (96, 24, 3, 3) min/max -0.22588405013084412 0.22221839427947998 mean/std 0.0011139226088869557 0.054964355881007516
conv4_b (96,) min/max -1.864112138748169 1.943645715713501 mean/std -0.185218546151494 1.0380408674276007
conv5_w (128, 96, 1, 7) min/max -0.06865867972373962 0.06895353645086288 mean/std -0.0009298009979381559 0.014498494047221627
conv5_b (128,) min/max -1.2163894176483154 1.5835206508636475 mean/std 0.37442268877930474 0.6144273139585371
conv6_w (128, 128, 7, 1) min/max -0.09022175520658493 0.10041417926549911 mean/std -0.0006262620425678912 0.01957954093103969
conv6_b (128,) min/max -1.7309527397155762 2.2505998611450195 mean/std 0.1966924344887957 0.9642657362204038
attn_q (128,) min/max -0.15150202810764313 0.10014475136995316 mean/std 0.02153337966728941 0.040331793059902275
fc1_w (128, 128) min/max -0.1717807501554489 0.18517333269119263 mean/std 0.0019082106141685429 0.059352620827015805
fc1_b (128,) min/max -0.09655781090259552 0.11060824245214462 mean/std 0.007504521201326497 0.0545448147713603
fc2_w (8, 128) min/max -0.21056082844734192 0.12295444309711456 mean/std -0.009717795010140362 0.066492495259841
fc2_b (8,) min/max -0.08418477326631546 0.07006747275590897 mean/std -0.007977236527949572 0.05438857247154632
head biases [ 0.0576226  -0.08418477 -0.04400762  0.03160237 -0.07292156 -0.02445701
  0.07006747  0.00246063]
head row norms [0.8433009  0.75408236 0.73988291 0.82373755 0.75101173 0.72011477
 0.78950904 0.64217493]
head cosines
 [[ 1.     0.012 -0.25   0.538  0.163 -0.22  -0.236 -0.183]
 [ 0.012  1.    -0.123  0.07   0.263 -0.139 -0.258 -0.23 ]
 [-0.25  -0.123  1.    -0.378 -0.501  0.246  0.575  0.122]
 [ 0.538  0.07  -0.378  1.     0.364 -0.316 -0.359 -0.287]
 [ 0.163  0.263 -0.501  0.364  1.    -0.097 -0.292 -0.016]
 [-0.22  -0.139  0.246 -0.316 -0.097  1.     0.21   0.305]
 [-0.236 -0.258  0.575 -0.359 -0.292  0.21   1.     0.273]
 [-0.183 -0.23   0.122 -0.287 -0.016  0.305  0.273  1.   ]]
fc1 biases [-0.062 -0.079 -0.039 -0.06  -0.005  0.024  0.02   0.057 -0.021  0.071
 -0.008  0.017 -0.081  0.074  0.025 -0.024  0.071  0.049 -0.069 -0.055
 -0.096 -0.028 -0.091  0.093 -0.096  0.    -0.001 -0.043 -0.051  0.048
  0.035  0.008  0.083 -0.002  0.057  0.055 -0.044  0.033 -0.03   0.
  0.003  0.048 -0.02  -0.019
... [674 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The head shows especially strong relationships between units 0–3 and 2–6. I’ll examine their connections to early colour and spatial filters; these are structural clues, not measured photo predictions.

```python
# WHY: Trace weight-derived class directions through channel matrices, without evaluating inputs or activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
H=W["fc2_w"]-W["fc2_w"].mean(axis=0)
A={}
for i in range(1,7):
    z=W[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        q=np.zeros((96,96))
        for g in range(4):
            q[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
        z=q+np.eye(96)
    A[i]=z
print("conv1 RGB sums:")
print(A[1])
print("conv1 biases:",W["conv1_b"])
for mode in ["signed","positive","absolute"]:
    d=H@W["fc1_w"]
    print("\nMODE",mode)
    for i in range(6,1,-1):
        z=A[i] if mode=="signed" else (np.maximum(A[i],0) if mode=="positive" else np.abs(A[i]))
        z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-12)
        d=d@z
        d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    print("conv1 associations",d)
    print("RGB association",d@A[1])
print("head through fc1 pair cosines")
d=H@W["fc1_w"]
print(d@d.T/np.outer(np.linalg.norm(d,axis=1),np.linalg.norm(d,axis=1)))
np.savez("/work/weight_geometry.npz",head_to_f=d,conv1_rgb=A[1])
```

> **Reviewer note on this step (code): allowed.** Backprojects head rows through summed weight matrices without evaluating any input.

**Test harness** (ran the program)

~~~~text
conv1 RGB sums:
[[-0.195  0.58   0.315]
 [ 0.031 -0.387  0.228]
 [-0.038 -0.435 -0.221]
 [-1.332  1.645 -0.142]
 [-0.542 -0.234 -0.152]
 [-0.138 -1.233  0.42 ]
 [ 0.227  0.242  0.541]
 [ 0.658 -1.214  0.396]
 [ 0.879 -1.037  0.451]
 [ 0.23  -0.268 -0.019]
 [ 0.195  0.763 -0.112]
 [-0.028  0.091 -0.008]
 [-1.628  3.285 -1.93 ]
 [ 0.885 -0.882 -0.801]
 [ 0.885 -1.036 -0.509]
 [-1.445  0.082  0.454]
 [ 0.38  -0.577 -0.542]
 [ 0.314  0.369  0.004]
 [ 0.046 -0.197  0.091]
 [ 0.317  0.354  0.361]
 [ 1.047 -0.073  0.004]
 [-1.101 -0.293  1.737]
 [ 0.844 -0.981  0.204]
 [ 0.028 -0.214  0.003]
 [ 1.33  -0.894  0.498]
 [ 0.239 -0.304  0.144]
 [ 0.574  0.31  -1.482]
 [-0.515  1.52  -0.232]
 [ 1.236 -3.198  1.428]
 [-0.02   0.088 -0.067]
 [-1.783  0.242  0.909]
 [ 0.883 -1.85   0.172]]
conv1 biases: [ 0.226 -0.031 -0.195  0.216 -0.209 -0.1    0.221 -0.069  0.027 -0.063  0.065 -0.001 -0.266 -0.506 -0.416  0.107 -0.388 -0.094 -0.017  0.171 -0.03   0.546
 -0.055 -0.136  0.076 -0.008 -0.613  0.177 -0.067 -0.108  0.357 -0.277]

MODE signed
conv1 associations [[ 0.019  0.06   0.072  0.009 -0.105  0.09  -0.058  0.008 -0.022 -0.212  0.002 -0.187 -0.05   0.225  0.148  0.106  0.139  0.143 -0.303 -0.038 -0.016  0.216
  -0.121  0.009  0.012  0.164  0.076  0.049  0.147  0.687  0.164  0.228]
 [ 0.071 -0.001  0.202 -0.045 -0.084 -0.008 -0.022 -0.074  0.008 -0.079  0.094 -0.047 -0.09  -0.076 -0.01  -0.007  0.106  0.107 -0.147  0.01   0.077  0.042
   0.043 -0.01   0.077  0.016 -0.01   0.053 -0.022  0.915 -0.015 -0.078]
 [-0.029  0.009 -0.145 -0.026  0.088 -0.037  0.056 -0.008  0.01   0.135 -0.014  0.127 -0.002 -0.083 -0.102 -0.107 -0.137 -0.136  0.247  0.044 -0.067 -0.036
   0.07   0.007 -0.118 -0.048 -0.036 -0.027 -0.082 -0.854 -0.163 -0.101]
 [ 0.071  0.027  0.11   0.041 -0.088  0.067 -0.018 -0.024 -0.07  -0.215  0.049 -0.227 -0.041  0.153  0.123  0.062  0.132  0.159 -0.32   0.003 -0.005  0.209
  -0.157  0.019  0.01   0.083  0.058  0.104  0.114  0.73   0.143  0.13 ]
 [ 0.048 -0.021  0.157  0.033 -0.083  0.031 -0.044 -0.014 -0.027 -0.132  0.034 -0.132  0.002  0.05   0.087  0.09   0.131  0.135 -0.247 -0.03   0.069  0.034
  -0.076 -0.005  0.112  0.019  0.027  0.049  0.067  0.867  0.148  0.057]
 [-0.058 -0.001 -0.105 -0.015  0.096 -0.132  0.049  0.132  0.101  0.2   -0.054  0.209  0.032 -0.105 -0.108 -0.116 -0.101 -0.119  0.335  0.022  0.007 -0.168
   0.155  0.014  0.013 -0.033 -0.034 -0.126 -0.133 -0.736 -0.172 -0.094]
 [-0.04  -0.01  -0.167  0.003  0.09  -0.009  0.043 -0.014 -0.017  0.123 -0.036  0.097  0.045 -0.054 -0.07  -0.06  -0.139 -0.137  0.209  0.023 -0.072 -0.055
   0.018 -0.001 -0.113 -0.071 -0.029 -0.018 -0.047 -0.892 -0.093 -0.068]
 [-0.152 -0.074 -0.122 -0.014  0.077 -0.002 -0.065  0.07   0.093  0.226 -0.149  0.236  0.148 -0.08  -0.04   0.124 -0.112 -0.163  0.261 -0.102  0.065 -0.38
   0.133 -0.056  0.119 -0.1   -0.049 -0.192 -0.023 -0.635  0.065  0.015]]
RGB association [[ 0.083 -1.264  0.404]
 [ 0.249  0.102  0.121]
 [-0.06   0.512 -0.065]
 [-0.21  -0.461  0.316
... [4830 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll compare several weight-only backprojections. These may reveal palette or texture preferences, though they cannot establish the photograph confusion map by themselves.

```python
# WHY: Backproject output weight directions, clipping only the derived directions, to inspect early-filter preferences.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=[0,1,3,4]; T=[2,5,6,7]
H=W["fc2_w"].copy()
for ix in [C,T]:
    H[ix]-=H[ix].mean(axis=0)
K=W["conv1_w"]
rgb=K.sum(axis=(2,3))
lum=K.mean(axis=1)
dc=lum.sum(axis=(1,2))
ac=np.sqrt(np.sum((lum-lum.mean(axis=(1,2),keepdims=True))**2,axis=(1,2)))
chroma=np.sqrt(np.sum((K-K.mean(axis=1,keepdims=True))**2,axis=(1,2,3)))
desc=np.column_stack([dc,ac,chroma,rgb[:,0]-rgb[:,2],rgb[:,1]-(rgb[:,0]+rgb[:,2])/2])
print("conv1 descriptors [DC, spatial, chromatic, R-B, green-opponent]\n",desc)
for norm in [False,True]:
    for clip in ["positive","centered"]:
        d=H.copy()
        zs=[W["fc1_w"]]+[W[f"conv{i}_w"].sum(axis=(2,3)) for i in [6,5]]
        z=W["conv4_w"].sum(axis=(2,3))
        r=np.zeros((96,96))
        for g in range(4): r[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
        zs += [r+np.eye(96),W["conv3_w"].sum(axis=(2,3)),W["conv2_w"].sum(axis=(2,3))]
        for z in zs:
            d=np.maximum(d,0)
            if norm: z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-12)
            d=d@z
            if clip=="centered": d-=d.mean(axis=1,keepdims=True)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
        print("\nnorm/clip",norm,clip)
        print("descriptor projections\n",d@desc)
        for u in range(8):
            print(u,"top",np.argsort(d[u])[-8:][::-1],"bottom",np.argsort(d[u])[:5])
        print("RGB",d@rgb)
        np.save(f"/work/backproject_{norm}_{clip}.npy",d)
```

> **Reviewer note on this step (code): allowed.** The clipping acts on weight-derived directions, not on activations of any specific input.

**Test harness** (ran the program)

~~~~text
conv1 descriptors [DC, spatial, chromatic, R-B, green-opponent]
 [[ 0.233  0.414  0.778 -0.51   0.52 ]
 [-0.042  0.687  2.518 -0.196 -0.516]
 [-0.231  0.69   1.028  0.182 -0.306]
 [ 0.057  0.506  1.165 -1.191  2.382]
 [-0.309  0.241  0.61  -0.39   0.113]
 [-0.317  0.182  0.57  -0.557 -1.374]
 [ 0.337  0.092  0.231 -0.314 -0.143]
 [-0.053  0.696  1.567  0.263 -1.741]
 [ 0.098  0.63   1.433  0.428 -1.703]
 [-0.019  0.477  0.867  0.249 -0.373]
 [ 0.282  0.295  0.563  0.307  0.722]
 [ 0.018  0.686  1.168 -0.02   0.109]
 [-0.091  0.57   2.136  0.302  5.064]
 [-0.266  0.362  0.775  1.686 -0.924]
 [-0.22   0.46   1.307  1.394 -1.224]
 [-0.303  0.176  0.52  -1.899  0.578]
 [-0.246  0.858  2.269  0.921 -0.496]
 [ 0.229  1.244  3.783  0.31   0.21 ]
 [-0.02   0.601  1.302 -0.045 -0.265]
 [ 0.344  0.141  0.365 -0.044  0.016]
 [ 0.326  0.201  0.438  1.043 -0.599]
 [ 0.115  0.387  1.362 -2.838 -0.611]
 [ 0.022  0.546  1.105  0.64  -1.505]
 [-0.061  0.577  1.112  0.024 -0.229]
 [ 0.311  0.384  1.081  0.832 -1.808]
 [ 0.026  0.968  2.177  0.095 -0.495]
 [-0.199  0.573  1.571  2.056  0.764]
 [ 0.258  0.341  0.655 -0.283  1.893]
 [-0.178  0.473  1.686 -0.192 -4.53 ]
 [ 0.     1.584  2.639  0.047  0.131]
 [-0.211  0.345  0.907 -2.692  0.678]
 [-0.265  0.532  2.04   0.711 -2.377]]

norm/clip False positive
descriptor projections
 [[ 0.105 -1.052 -3.088  1.854 -0.487]
 [ 0.447 -0.135 -1.28   1.036  0.166]
 [ 0.43  -0.748 -2.356  0.45   0.223]
 [ 0.269 -0.785 -2.276  0.131  0.416]
 [ 0.323  1.003  1.008  1.496 -0.178]
 [ 0.329  0.726  0.385  1.759  0.351]
 [ 0.373 -1.402 -3.664  0.805  0.536]
 [ 0.297  0.813  0.56   1.565 -0.601]]
0 top [11 18  9 22  4 23  8  7] bottom [30 29 27 15 21]
1 top [11 18 22 25 29 10 21  1] bottom [30 15 28 12 31]
2 top [25 22 11 10 18  1 21 19] bottom [30 12 28 15 24]
3 top [21 25 18 11  1 23 10  4] bottom [30 15 24 12 20]
4 top [29 11 22 16  0  2 10  7] bottom [30 15  5 12 31]
5 top [29 11 18  7 22 16  0  9] bottom [30 15  5 28 31]
6 top [18 10 22 25 11  1 21 19] bottom [30 29 28 12 15]
7 top [29 11 22  2 16  0 18  7] bottom [30 15 12  5 28]
RGB [[ 1.195 -0.219 -0.66 ]
 [ 0.91   0.558 -0.127]
 [ 0.581  0.579  0.131]
 [ 0.195  0.546  0.064]
 [ 1.131  0.204 -0.365]
 [ 1.092  0.563 -0.667]
 [ 0.596  0.73  -0.208]
 [ 1.28  -0.104 -0.285]]

norm/clip False centered
descriptor projections
 [[ 0.097  0.15  -0.196  2.033 -1.141]
 [ 0.395  0.83   0.919  0.864 -0.066]
 [ 0.391  0.293  0.15   0.288 -0.111]
 [ 0.263  0.263  0.255  0.528 -0.316]
 [ 0.346  1.134  1.375  1.777 -0.026]
 [ 0.321  1.115  1.382  1.797  0.19 ]
 [ 0.375 -0.073 -0.415  0.257  0.506]
 [ 0.289  1.128  1.389  1.985 -0.508]]
0 top [11 18  9 22  4 23  8  1] bottom [30 15 27 29 21]
1 top [29 11 18 21 25 22  1 10] bottom [30 15 12 28 31]
2 top [11 18 21 25 10  1 22 23] bottom [30 15 12 24 28]
3 top [21 18 11 25 23  1 10  4] bottom [30 15 24 12 20]
4 top [29 11 18 22  9 16 25  7] bottom [30 15  5 28 31]
5 top [29 11 18 22  9  7 16 25] bottom [30 15 28  5 31]
6 top [18 11 21 10 25  1  4
... [2356 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll construct a fixed, non-adaptive set of breed illustrations using general knowledge of coat colours and shapes. EXECUTE can provide limited evidence from these, but illustrations are not a substitute for the hidden photographs.

```python
# WHY: Construct a fixed procedural probe set from stated breed morphology, without using network behavior.
import numpy as np, json
from scipy.ndimage import gaussian_filter, rotate
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, rotate

N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def smooth(a,s=1):
    return gaussian_filter(a,s)
def sig(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))
def render(j,k):
    rng=np.random.default_rng(710003+1009*j+7919*k)
    bgtype=k%4
    colors=[([.30,.39,.20],[.56,.58,.36]),
            ([.44,.35,.27],[.76,.69,.57]),
            ([.40,.43,.45],[.76,.76,.72]),
            ([.24,.28,.27],[.56,.57,.51])]
    c0,c1=map(np.array,colors[bgtype])
    noise=smooth(rng.normal(size=(N,N)),8)
    noise/=noise.std()
    mix=np.clip(.5+.16*noise+.14*yy,0,1)
    im=c0[None,None,:]*(1-mix[...,None])+c1[None,None,:]*mix[...,None]
    im+=smooth(rng.normal(size=(N,N)),.65)[...,None]*.025
    # A common pose/lighting schedule, fixed independently of the weights.
    portrait=(k%3!=0)
    scale=rng.uniform(.82,1.12) if portrait else rng.uniform(.60,.82)
    dx=rng.uniform(-.10,.10); dy=rng.uniform(-.05,.12) if portrait else -.14
    ang=rng.uniform(-.13,.13)
    X=((xx-dx)*np.cos(ang)+(yy-dy)*np.sin(ang))/scale
    Y=(-(xx-dx)*np.sin(ang)+(yy-dy)*np.cos(ang))/scale
    depth=np.full((N,N),-100.)
    fine=rng.normal(size=(N,N))
    fur=smooth(fine,(1.2,.4))
    fur/=fur.std()
    coarse=smooth(rng.normal(size=(N,N)),3)
    coarse/=coarse.std()
    spots=smooth(rng.normal(size=(N,N)),rng.uniform(.65,1.35))
    spots/=spots.std()
    white=np.array([.87,.85,.79])
    black=np.array([.075,.064,.057])
    tan=np.array([.54,.31,.15])
    dark=np.array([.19,.12,.085])
    cream=np.array([.78,.72,.60])
    grey=np.array([.43,.44,.43])
    if j in [2,6,7]:
        if k%4==0: dark=np.array([.30,.28,.27])
        elif k%4==1: dark=np.array([.23,.20,.18])
        cream += rng.uniform(-.06,.07)
    def ellipse(cx,cy,rx,ry,z,rz,color,coat=None,fluff=.0,roll=0.,gloss=0.):
        nonlocal im,depth
        a=(X-cx)*np.cos(roll)+(Y-cy)*np.sin(roll)
        b=-(X-cx)*np.sin(roll)+(Y-cy)*np.cos(roll)
        u=a/rx; v=b/ry
        rad=u*u+v*v
        boundary=1+fluff*(.035*fur+.018*coarse)
        inside=rad<boundary
        zz=np.sqrt(np.maximum(1-rad,0))
        zsurf=z+rz*zz
        mask=inside & (zsurf>depth)
        col=np.broadcast_to(np.asarray(color),(N,N,3)).copy()
        if coat is not None: col=coat(u,v,zz,col)
        normalx=u/rx; normaly=v/ry; normalz=zz/rz
        norm=np.sqrt(normalx**2+normaly**2+normalz**2)+1e-8
        light=np.maximum(0,(-.35*normalx-.45*normaly+.82*normalz)/norm)
        shade=.66+.34*light
        grain=(.025+.024*fluff)*fur+.017*coarse
        col=col*(shade+grain)[...,None]
        if gloss: col+=gloss*np.maximum(light-.9,0)[...,None]**2*40
        im[mask]=col[mask]; depth[mask]=zsurf[mask]
    def paint(col,c,t):
        return col*(1-t[...,None])+np.array(c)[None,None,:]*t[...,None]
    def eartri(cx,cy,rx,ry,color):
        nonlocal im,depth
        u=(X-cx)/rx; v=(Y-cy)/ry
        width=np.maximum(0,(v+1)/2)
        mask=(v>-1)&(v<1)&(np.abs(u)<width)
        z=.08+.13*(1-u*u)*np.maximum(0,1-v*v)
        take=mask&(z>depth)
        light=.70+.20*(1-np.abs(u))-.06*v
        col=np.array(color)[None,None,:]*light[...,None]
        inner=mask&(v>-.45)&(v<.80)&(np.abs(u)<width*.65)
        col[inner]=.55*col[inner]+.45*np.array([.42,.29,.26])
        im[take]=col[take];depth[take]=z[take]
    def eyes(ex,ey,er,cat=False):
        for side in [-1,1]:
            cx=side*ex
            ellipse(cx,ey,er*1.28,er*.92,.37,.035,black)
            iris=np.array([.30,.55,.70]) if cat and j!=5 else (
                np.array([.57,.50,.21]) if cat else np.array([.27,.16,.075]))
            ellipse(cx,ey,er,er*.79,.405,.025,iris,gloss=.25)
            ellipse(cx+.002,ey+.002,er*(.25 if cat else .50),er*.63,.435,.012,black)
            ellipse(cx-er*.27,ey-er*.24,er*.20,er*.16,.452,.008,[.94,.95,.93])
    if j in [0,1,3,4]:
        # Drop-eared dog bodies, breed-dependent coat and facial geometry.
        if j==3:
            palette=[np.array([.64,.40,.19]),np.array([.14,.12,.105]),
                     np.array([.40,.24,.14]),np.array([.79,.61,.37])]
            base=palette[k%4]; ear=base*.75; fluffy=1.1
        elif j==4:
            base=white; ear=dark if k%3 else tan; fluffy=.65
        else:
            base=white;ear=tan*(.75 if j==0 else 1);fluffy=.15
        def bodycoat(u,v,z,c):
            if j in [0,1]:
                t=sig((-v-.08)*13)*sig((u+.10)*9)
                c=paint(c,black,t)
                c=paint(c,tan,sig((-u-.35)*12)*.8)
            elif j==4:
                t=sig((spots-1.0)*8)*sig((z-.1)*8)
                c=paint(c,ear,t*.85)
                c=paint(c,ear,sig((-u-.4)*13)*sig((-v-.3)*12)*.9)
            elif k%8==2:
                c=paint(c,white,sig((-.25-u)*15))
            return c
        ellipse(.03,.61,.47,.63,-.33,.37,base,bodycoat,fluffy)
        if not portrait:
            for px in [-.23,.24]:
                ellipse(px,.99,.105,.36,-.12,.13,white if j!=3 else base,fluff=fluffy)
                ellipse(px,1.22,.14,.09,-.03,.15,white if j!=3 else base,fluff=fluffy)
        hrx={0:.355,1:.335,3:.32,4:.31}[j]
        hry={0:.40,1:.34,3:.36,4:.39}[j]
        earx={0:.39,1:.37,3:.375,4:.365}[j]
        eary={0:.48,1:.30,3:.47,4:.39}[j]
        for side in [-1,1]:
            ellipse(side*earx,.19, .145 if j!=3 else .17,eary,
                    -.035,.16,ear,fluff=fluffy,roll=-side*.10)
        def facecoat(u,v,z,c):
            if j in [0,1]:
                t=1-sig((.24+.12*np.maximum(v,0)-np.abs(u))*20)
                c=paint(c,tan,t)
                if k%3==0:
                    c=paint(c,dark,sig((np.abs(u)-.66)*13)*sig((-v-.1)*10))
            elif j==4:
                c=paint(c,ear,sig((np.abs(u)-.64)*22)*sig((-v+.25)*9))
                c=paint(c,ear,sig((spots-1.12)*9)*.9)
            return c
        ellipse(0,-.055,hrx,hry,.035,.30,base,facecoat,fluffy)
        eyes(.153,-.075,.041,False)
        muzzlewhite=white if j!=3 else base*1.03
        for side in [-1,1]:
            ellipse(side*.082,.165,.128,.16,.285,.11,muzzlewhite,fluff=fluffy*.5)
        ellipse(0,.115,.078,.055,.405,.070,black,gloss=.3)
        # mouth and small chin shadow
        ellipse(0,.265,.10,.018,.365,.014,dark*.7)
        if k%5==0:
            ellipse(0,.325,.050,.080,.36,.025,[.64,.33,.34])
    else:
        # Pointed cats have dark masks and ears; Persian has a broad flat fluffy face.
        fluffy={2:.8,5:1.6,6:1.0,7:.12}[j]
        if j==5:
            palette=[white,np.array([.52,.52,.52]),np.array([.70,.43,.22]),np.array([.32,.31,.30])]
            base=palette[k%4]; point=base*.85
        else:base=cream;point=dark
        def catbody(u,v,z,c):
            if j in [2,6,7]:
                c=paint(c,point,sig((u-.55)*10)*.65)
                if j==6:c=paint(c,white,sig((-.15-v)*-8)*.65)
            return c
        ellipse(.025,.59,.40 if j!=7 else .31,.61,-.28,.34,base,catbody,fluffy)
        if not portrait:
            for px in [-.19,.19]:
                ellipse(px,.98,.090,.30,-.05,.11,base,fluff=fluffy)
                ellipse(px,1.19,.12,.075,.03,.13,white if j in [2,6] else point,fluff=fluffy)
        if j==5:
            eartri(-.22,-.35,.135,.18,base)
            eartri(.22,-.35,.135,.18,base)
        else:
            eartri(-.225,-.40,.16 if j!=7 else .185,.26 if j!=7 else .29,point)
            eartri(.225,-.40,.16 if j!=7 else .185,.26 if j!=7 else .29,point)
        def catface(u,v,z,c):
            if j==5:
                if k%4==2:
                    stripes=sig((np.sin(u*18+v*5)+.25*coarse-.6)*9)
                    c=paint(c,base*.65,stripes*.45)
                return c
            radius=(u/.78)**2+((v-.05)/.92)**2
            mask=sig((1-radius)*5)
            if j==7:mask=sig((1.15-radius)*5)
            c=paint(c,point,mask)
            if j==6 and k%4!=3:
                blaze=sig((.16+.64*np.maximum(v+.18,0)-np.abs(u))*22)
                c=paint(c,white,blaze)
            elif j==2 and k%5==0:
                c=paint(c,white,sig((v-.68)*18)*.65)
            return c
        ellipse(0,-.065,.345 if j==5 else (.28 if j==7 else .315),
                .315 if j==5 else .33,.045,.29,base,catface,fluffy)
        eyes(.136,-.075,.058 if j==5 else .052,True)
        muzzle=base if j==5 else (white if j==6 and k%4!=3 else point*1.35)
        for side in [-1,1]:
            ellipse(side*.052,.115,.079,.064,.305,.040,muzzle,fluff=fluffy*.4)
        nose=[.52,.31,.29] if j==5 or (j==6 and k%4!=3) else [.18,.11,.10]
        ellipse(0,.075,.031,.022,.354,.022,nose,gloss=.08)
        ellipse(0,.16,.035,.008,.352,.008,dark)
        # Fine whiskers, visible chiefly against dark coats.
        for side in [-1,1]:
            for t in [-1,0,1]:
                x0=side*.065; y0=.13+t*.024
                line=np.abs(Y-y0-(X-x0)*side*(.08+t*.19))<.0032
                valid=(side*(X-x0)>.02)&(side*(X-x0)<.30)
                mask=line&valid
                im[mask]=.55*im[mask]+.45*np.array([.80,.79,.73])
    # Fixed exposure and mild imaging blur, not tuned against network outputs.
    im=np.clip(im*rng.uniform(.87,1.15)+rng.uniform(-.025,.025),0,1)
    im=gaussian_filter(im,(rng.uniform(.25,.65),rng.uniform(.25,.65),0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    return np.clip(im,0,1)
'''
Path("/work/procedural_pets.py").write_text(code)
exec(code)
images=[]; meta=[]
for k in range(64):
    for j in range(8):
        image=render(j,k)
        images.append(((image.transpose(2,0,1)-.5)/.25).astype(np.float32).reshape(-1))
        meta.append({"breed":j,"variant":k})
images=np.stack(images)
np.save("/work/probes.npy",images)
Path("/work/probes_meta.json").write_text(json.dumps(meta))
# Save separate, fixed-size EXECUTE batches.
for i in range(32):
    np.save(f"/work/probes_{i:02d}.npy",images[i*16:(i+1)*16])
# Predeclare weight-geometry hypotheses: independent swaps within these four pairs.
pairs=[(0,3),(1,4),(2,6),(5,7)]
maps=[]
for bits in range(16):
    p=np.arange(8)
    for t,(a,b) in enumerate(pairs):
        if (bits>>t)&1:p[a],p[b]=p[b],p[a]
    maps.append(p)
np.save("/work/structural_hypotheses.npy",np.array(maps))
print("Frozen probes:",images.shape,"range",images.min(),images.max())
print("Predeclared structural maps:\n",np.array(maps))
# Text preview of one illustration from each breed.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    a=render(j,1).mean(axis=2).reshape(32,2,32,2).mean(axis=(1,3))
    print("\nbreed",j)
    for row in chars[np.minimum(9,(a*10).astype(int))]:print("".join(row))
```

> **Reviewer note on this step (code): allowed.** Builds procedural probe images from stated breed morphology and never runs the network.

**Test harness** (ran the program)

~~~~text
Frozen probes: (512, 12288) range -1.9494067 1.9999858
Predeclared structural maps:
 [[0 1 2 3 4 5 6 7]
 [3 1 2 0 4 5 6 7]
 [0 4 2 3 1 5 6 7]
 [3 4 2 0 1 5 6 7]
 [0 1 6 3 4 5 2 7]
 [3 1 6 0 4 5 2 7]
 [0 4 6 3 1 5 2 7]
 [3 4 6 0 1 5 2 7]
 [0 1 2 3 4 7 6 5]
 [3 1 2 0 4 7 6 5]
 [0 4 2 3 1 7 6 5]
 [3 4 2 0 1 7 6 5]
 [0 1 6 3 4 7 2 5]
 [3 1 6 0 4 7 2 5]
 [0 4 6 3 1 7 2 5]
 [3 4 6 0 1 7 2 5]]

breed 0
====++++=======----==========---
=====+++======----============--
=============-----=====++=======
============------====+++=======
============------=====++=======
============-------=============
=============-------============
+++===========-------=====---===
+++===========--------===----===
++++==========-------===-----===
+++==========-=**-:-===------===
+++==========:-**-::--=-------==
++++=======--:-**=:::.--------==
+++=======-:::-**=:::.:-------==
====+=====:::::**=.::..------===
====++====::::.+*+::::.:------==
====+====-::::=*+*+:...:------==
=====+===-:.::#* :*-....==----==
=========-:..:##=**-.:..-==---==
=========-:..:+*=-+.....-==--===
=========-...:=+=-.  ...-=======
=========-...:=+=:.  ...-===-===
==========...-=++-:.:...-====-==
==========:..-=++==-==..====----
==========-.:-=+*+++++=-====----
===========:---+******++====----
============---=******++===-----
++==========---=*****++==-----=-
++++========---=+****++========-
+++++========---++**++==========
**+++=========--=++*+===========
***++==========-=++++===========

breed 1
========++***+++++====-------=++
========+++*++++++====------==++
=========++++++++======----===++
==========+++++++============+++
============+++++===========++++
==============+++++++=======++++
=============+++++++++=====+++++
=========+++=++++++++++====+++++
======++++===++++++++++++=++++++
=====+++++======++++**++++++++++
====++++++=====-=#*=***+++++++++
====++++++====--+#*--**+++++++++
+++++++++++==---+#*-:=++++==++++
+++++++++++=-:-:*#+::-+++=====++
+++++++++++--:::*#=.::=++=====++
==++++++++=--:-+##+::::=========
==++++++++--::*%::#=:::-==-=====
=+++++++++-:::##--#+:-::========
++++++++++:::-**+**-:-::========
++++++++*+:::-++--= ::::========
++++++***+-::=++-.  :::-+=======
++++*****+=-==++-:. .::=+=======
+++*******=-==+*=-::.:.++++=====
++******++=-==***+==--:+++++====
+++****+++=-==*##***++=++++++===
+++***++++=-==*###***+++++++====
+++++++==+=-==*###***+++++++====
==+++++====-=+**##***+++++++====
==+++++=+++-=+******++++++++++==
===++++++++=-=*****++++++++++++=
++++++++++++==***++++++++++++++=
++++++++++++==+++++++++++++*+++=

breed 2
-==+****+==============+++++++++
-=++***++=============++++++++++
==+++++++=============++++++++++
==+++++++============++++===++++
=+++++=++=====++==============++
++++++++++====+++=======---=====
+++++++++++===+++======-----====
+++++++++++====+=======-----====
+++++++++++-===+=:=====-----====
+++++++++++:=====:==++===--=====
++++++++++=:-==+-:-+++++========
=+++++++++-::+==-::++++++=======
=+++++++++::--::--:-++++++++++==
=++++++++=.=-::::--:+++++++++++=
=++++++++
... [5987 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll run the first frozen batch. I won’t tune the illustrations against the results.

```execute
{"networks":["source"],"inputs":"/work/probes_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.735646724700928, 0.4916342496871948, -5.604755401611328, 7.21737813949585, 1.50390625, -6.594244480133057, -7.734030723571777, -5.466557025909424], [4.562779426574707, 0.16781121492385864, -4.4031572341918945, 5.690878868103027, 1.1564644575119019, -5.141863822937012, -6.003264904022217, -4.224638938903809], [-3.413766860961914, -1.16982102394104, 1.7943788766860962, -3.663487672805786, -1.9611281156539917, 0.5232112407684326, 2.3096437454223633, 0.8328689932823181], [2.505744457244873, -0.71414715051651, -4.551774978637695, 4.120951175689697, 2.498713493347168, -2.5562102794647217, -4.933603763580322, -2.5245184898376465], [4.723334789276123, 2.204890251159668, -5.069984436035156, 6.022074222564697, 1.5407886505126953, -7.057083606719971, -7.185324668884277, -5.14212703704834], [-1.3758032321929932, 1.4317545890808105, -0.4965799152851105, -0.9576993584632874, 0.31985414028167725, -2.17370343208313, -0.4968293309211731, -1.2671633958816528], [-2.705779552459717, -0.27954787015914917, 1.4509503841400146, -3.0739004611968994, -1.6343774795532227, -0.4145081639289856, 1.7644171714782715, -0.01517212763428688], [-3.2276527881622314, -0.7650935053825378, 1.6919487714767456, -3.5801682472229004, -1.7431243658065796, 0.07740370184183121, 2.1549322605133057, 0.6630055904388428], [4.092342853546143, -1.7636116743087769, -2.2367076873779297, 3.175340175628662, -0.5079160928726196, -2.07388973236084, -3.304126501083374, -2.0521011352539062], [3.8763601779937744, -2.142354965209961, -0.9333324432373047, 1.9146509170532227, -1.6161420345306396, -1.9060946702957153, -2.0401649475097656, -1.3379234075546265], [-4.845858097076416, -4.893449306488037, 2.6057353019714355, -7.54020881652832, -4.421602249145508, 3.3624205589294434, 3.555290460586548, 5.17138147354126], [-3.098264694213867, -2.546936273574829, -3.317054033279419, -2.863131523132324, 2.3981921672821045, 3.10306453704834, -2.6124300956726074, 2.933971405029297], [6.041676998138428, 1.9121347665786743, -4.965087413787842, 6.332437515258789, 0.393662691116333, -7.143644332885742, -7.967650413513184, -5.236692428588867], [-3.8844242095947266, -3.180553436279297, 1.314124345779419, -5.526888370513916, -2.50353741645813, 3.025334358215332, 1.8401707410812378, 3.730827569961548], [-1.0127445459365845, -3.0080983638763428, 2.1763734817504883, -3.815093517303467, -3.8583266735076904, 0.8947222828865051, 2.1518476009368896, 2.2241928577423096], [-4.960732936859131, -5.1093244552612305, 2.8568148612976074, -7.949023723602295, -4.786243438720703, 3.3580615520477295, 3.852524757385254, 5.396827220916748]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 7: Astra

Continuing with the unchanged probe set.

```execute
{"networks":["source"],"inputs":"/work/probes_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.350027084350586, 0.2628096342086792, -7.1953606605529785, 9.033357620239258, 2.6247434616088867, -7.547666549682617, -9.753063201904297, -6.198752403259277], [3.897007465362549, 0.5791325569152832, -4.477711200714111, 5.055537223815918, 1.7324005365371704, -4.640448570251465, -5.748556613922119, -3.873830795288086], [1.7347798347473145, 1.8430414199829102, -3.529536485671997, 3.339073419570923, 1.9862332344055176, -3.9886860847473145, -4.449316501617432, -3.0573549270629883], [5.014572620391846, 0.0740470364689827, -7.531296730041504, 7.9519429206848145, 3.869469165802002, -6.112997531890869, -9.45363998413086, -5.169294834136963], [4.84566593170166, 3.06138014793396, -6.952643871307373, 7.736109256744385, 3.1474757194519043, -8.545767784118652, -9.431456565856934, -5.998790740966797], [1.4841305017471313, 0.7909250259399414, -7.4404191970825195, 4.5391154289245605, 5.0810723304748535, -3.874347448348999, -7.846401691436768, -2.9256675243377686], [2.5135676860809326, 3.0947442054748535, -4.378612041473389, 4.503997325897217, 2.168569564819336, -6.237652778625488, -6.029670238494873, -4.1512956619262695], [1.1903061866760254, 0.9137473106384277, -2.9804980754852295, 2.6636393070220947, 1.6527031660079956, -3.036860942840576, -3.361236572265625, -1.843711495399475], [5.8234124183654785, 1.4908956289291382, -5.630857944488525, 7.366220951080322, 1.4258981943130493, -7.648786544799805, -8.23661994934082, -5.762501239776611], [5.566957473754883, 0.4335640072822571, -5.284750461578369, 7.407355308532715, 1.3173072338104248, -6.779040336608887, -7.789797782897949, -5.327114105224609], [2.784775733947754, 1.2850375175476074, -3.3386502265930176, 4.1630330085754395, 1.1633247137069702, -4.597968578338623, -4.727514266967773, -3.114867925643921], [1.1656882762908936, 0.3036395311355591, -5.3586297035217285, 3.1640231609344482, 3.497781276702881, -2.611467123031616, -5.475767135620117, -1.7196273803710938], [5.608822345733643, 2.825573682785034, -5.796502590179443, 7.24571418762207, 1.6069657802581787, -8.597043991088867, -8.72435188293457, -6.110437393188477], [-2.5370240211486816, 0.0716010257601738, 0.09467238187789917, -2.5149102210998535, -0.09224966168403625, -0.377780020236969, 0.5802413821220398, 0.7376600503921509], [0.4593607485294342, 1.0290536880493164, -0.804249107837677, 0.541584849357605, 0.2563144564628601, -2.3194808959960938, -1.109624981880188, -1.1703441143035889], [0.8833779692649841, 0.634980320930481, -1.0602089166641235, 1.106846570968628, 0.30462396144866943, -2.09072208404541, -1.3218441009521484, -1.3431752920150757]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 8: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.356844186782837, -0.3925112783908844, -4.0712571144104, 4.403515815734863, 1.6244583129882812, -3.549041509628296, -4.860183238983154, -2.94545316696167], [1.7146306037902832, -0.7749563455581665, -1.6555964946746826, 1.7780250310897827, 0.4434453845024109, -1.3390291929244995, -1.7008466720581055, -1.0929522514343262], [-3.8286101818084717, -1.7772409915924072, 1.8201357126235962, -4.152164459228516, -2.1091177463531494, 1.14100182056427, 2.4564712047576904, 1.5261807441711426], [0.8799740076065063, -1.3194555044174194, -7.33642578125, 2.715113639831543, 5.467309474945068, 0.05599215626716614, -7.424649715423584, -1.1626657247543335], [3.575859546661377, 3.2821967601776123, -5.7604570388793945, 5.456273555755615, 2.71802020072937, -7.425908088684082, -7.479846477508545, -4.598814487457275], [-1.9186103343963623, 1.4057047367095947, -0.9529473185539246, -1.1620279550552368, 0.9427372813224792, -1.5179493427276611, -0.6691106557846069, -0.6362797021865845], [-1.6492000818252563, 0.3809226155281067, 0.07034291326999664, -1.5060843229293823, -0.12945953011512756, -1.0240461826324463, 0.46998491883277893, -0.07169970870018005], [-1.020554542541504, -0.22053945064544678, -0.9604761600494385, -0.4726438522338867, 0.6714222431182861, -0.48900505900382996, -0.43519437313079834, -0.0628167986869812], [4.141528606414795, -0.935411810874939, -2.486661911010742, 3.72023868560791, -0.3234975337982178, -3.234846830368042, -3.890214204788208, -2.430406332015991], [3.1394689083099365, -2.151963233947754, -1.1693519353866577, 1.612056016921997, -0.8795067071914673, -1.075941562652588, -1.6883183717727661, -0.8347870707511902], [-3.442516803741455, -2.944502353668213, 2.788874626159668, -6.0570478439331055, -4.192127704620361, 1.8674670457839966, 2.9784274101257324, 3.352491855621338], [-2.735459327697754, -2.312633752822876, -4.023340702056885, -2.279982805252075, 3.045727491378784, 2.762085437774658, -3.295123815536499, 2.6780197620391846], [6.416435718536377, 1.5055997371673584, -5.14803409576416, 6.985449314117432, 0.3936524987220764, -7.488608360290527, -8.359310150146484, -5.57035493850708], [-4.224675178527832, -2.3513166904449463, 1.763407826423645, -5.4568705558776855, -2.625762462615967, 2.441983938217163, 1.9964340925216675, 3.0498554706573486], [-1.0282107591629028, -2.8889644145965576, 2.3150484561920166, -3.830188274383545, -4.016592979431152, 0.7427857518196106, 2.216381788253784, 2.006805896759033], [-3.6760151386260986, -4.611494064331055, 2.0723788738250732, -6.19909143447876, -3.7208364009857178, 2.7228362560272217, 3.174384593963623, 4.584041595458984]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 82 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 9: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.392012119293213, 1.2672263383865356, -7.157986164093018, 9.20524787902832, 2.4592037200927734, -8.49807071685791, -10.000000953674316, -6.734691619873047], [5.639202117919922, 0.29269862174987793, -5.8301849365234375, 7.750720500946045, 1.787842869758606, -6.650668621063232, -8.096250534057617, -5.562376499176025], [-0.041227567940950394, 2.44116473197937, -2.662264108657837, 1.339134931564331, 1.8947689533233643, -3.584935426712036, -3.1484668254852295, -2.27683424949646], [3.4796385765075684, 0.8055603504180908, -8.373064994812012, 7.02264404296875, 5.098917484283447, -5.911170959472656, -9.538763999938965, -4.3179216384887695], [6.263379096984863, 2.560638189315796, -6.866287708282471, 8.635185241699219, 2.2575693130493164, -8.915884971618652, -9.952776908874512, -6.94249963760376], [4.135453224182129, 0.4359363913536072, -6.851248741149902, 7.077332019805908, 3.5884363651275635, -5.8179826736450195, -8.316688537597656, -4.618875503540039], [0.7463917136192322, 2.0503218173980713, -2.337878942489624, 1.8672475814819336, 1.4511607885360718, -3.560962200164795, -2.9297587871551514, -2.345017194747925], [0.7909425497055054, 1.3533120155334473, -2.322650194168091, 1.9718705415725708, 1.417497992515564, -2.983626365661621, -2.7167391777038574, -1.968623161315918], [4.714773654937744, 0.7925149202346802, -5.108639717102051, 6.555213928222656, 1.6978362798690796, -6.165761470794678, -7.174728870391846, -4.659719944000244], [3.4022207260131836, -0.32674071192741394, -3.51552677154541, 4.497623443603516, 1.1233781576156616, -3.757439613342285, -4.556783199310303, -2.90151047706604], [-0.2846493124961853, -0.2770591676235199, -1.0431588888168335, -0.15054328739643097, 0.42385876178741455, -1.0925129652023315, -0.664206862449646, 0.37248778343200684], [0.7085115313529968, 0.04290037602186203, -4.851606845855713, 1.92063307762146, 3.297701835632324, -1.1084483861923218, -4.938732624053955, -0.9109813570976257], [2.9010121822357178, 4.282260894775391, -5.1289496421813965, 4.588129043579102, 2.4702460765838623, -7.600671291351318, -7.188259124755859, -4.335719108581543], [-2.4471523761749268, -0.18544632196426392, -0.3660415709018707, -2.2389278411865234, 0.3043587803840637, -0.16181722283363342, 0.22722360491752625, 0.9692713022232056], [-0.054644759744405746, -0.11135361343622208, -2.152327060699463, 0.32476508617401123, 1.1250593662261963, -1.2379937171936035, -1.8522822856903076, 0.28411540389060974], [0.6273323893547058, 1.0806206464767456, -1.8476861715316772, 0.8993726968765259, 0.8162574172019958, -2.432945728302002, -2.048842668533325, -0.8744937777519226]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 10: Astra

Running another unchanged batch.

```execute
{"networks":["source"],"inputs":"/work/probes_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.839118003845215, -0.7732218503952026, -4.089017868041992, 4.914350509643555, 1.3251581192016602, -3.753061294555664, -5.0723371505737305, -3.2266247272491455], [2.9364593029022217, -0.324389785528183, -3.178103446960449, 3.7828962802886963, 1.0381019115447998, -3.214109182357788, -3.835371255874634, -2.522432804107666], [-3.0408775806427, -1.1858731508255005, 1.221766710281372, -2.9879894256591797, -1.425018310546875, 0.8541197180747986, 1.754581093788147, 0.738166093826294], [0.14269547164440155, -1.1168609857559204, -5.739418983459473, 1.5114880800247192, 4.401861667633057, 0.7912507653236389, -5.806955337524414, -0.5471673607826233], [3.242841958999634, 2.910242795944214, -4.814775466918945, 4.503334999084473, 2.0213823318481445, -6.346642971038818, -6.3463029861450195, -3.9287760257720947], [-2.4911797046661377, 1.3233659267425537, -0.8009893298149109, -1.6462229490280151, 0.9139404892921448, -0.9686840772628784, -0.5403611660003662, -0.33535075187683105], [-3.5124199390411377, -1.1179982423782349, 1.8889367580413818, -3.8409881591796875, -2.0830864906311035, 0.4747762084007263, 2.3877527713775635, 0.8726159930229187], [-2.2566304206848145, -0.9944559335708618, 0.7446326017379761, -2.274017095565796, -0.9852377772331238, 0.3598400950431824, 1.4129514694213867, 0.5596535205841064], [4.033391952514648, -1.0517390966415405, -1.9409351348876953, 3.3004815578460693, -0.7876068353652954, -2.992389440536499, -3.414782762527466, -2.321406602859497], [5.591896057128906, -1.916778802871704, -3.052621364593506, 4.604702472686768, -0.7704939842224121, -3.35770583152771, -4.822747707366943, -3.2329940795898438], [-5.859954357147217, -5.279065132141113, 3.7984349727630615, -8.833752632141113, -5.783987998962402, 3.4375243186950684, 4.629180908203125, 5.2836384773254395], [-1.728753924369812, -2.2911665439605713, -1.5727723836898804, -2.3518617153167725, 0.5885194540023804, 2.1639599800109863, -0.9499450325965881, 2.4937539100646973], [3.962430000305176, 1.8728609085083008, -2.723518133163452, 3.717587947845459, -0.2752593755722046, -5.310630798339844, -5.063665390014648, -3.569622755050659], [-3.7882258892059326, -2.742751359939575, 0.900404691696167, -5.030641078948975, -1.8661537170410156, 2.836073875427246, 1.3891303539276123, 3.4583609104156494], [-2.652625322341919, -1.7794634103775024, 2.4156219959259033, -4.6267547607421875, -3.351083278656006, 1.0447766780853271, 2.221667766571045, 2.27282977104187], [-4.077563762664795, -3.7760894298553467, 2.3765430450439453, -6.676212787628174, -3.8890836238861084, 2.781677722930908, 2.919684410095215, 4.392786979675293]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 11: Astra

Continuing the fixed evaluation.

```execute
{"networks":["source"],"inputs":"/work/probes_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.675446510314941, 0.11314801126718521, -6.0660529136657715, 6.480583190917969, 2.722275495529175, -5.428039073944092, -7.471013069152832, -4.4960408210754395], [5.434397220611572, 0.5599313974380493, -5.798287868499756, 7.454298496246338, 2.0059549808502197, -6.462539196014404, -8.042030334472656, -5.506786823272705], [0.2680172622203827, 2.577996253967285, -3.9125378131866455, 2.1183340549468994, 2.6778244972229004, -4.323405742645264, -4.383731365203857, -2.3057100772857666], [5.369952201843262, 0.26879358291625977, -7.853183269500732, 8.464337348937988, 3.8534996509552, -6.761788368225098, -9.916524887084961, -5.527425289154053], [6.615569591522217, 3.5521395206451416, -7.9544677734375, 9.787961959838867, 2.933488607406616, -10.680371284484863, -11.472517013549805, -7.851165771484375], [1.7018253803253174, 0.37021106481552124, -9.121403694152832, 5.2331085205078125, 6.369849681854248, -3.9654014110565186, -9.524582862854004, -2.8856935501098633], [2.606543779373169, 2.8395748138427734, -3.824903964996338, 4.190173149108887, 1.6636332273483276, -5.749234676361084, -5.519060134887695, -4.094820976257324], [0.9870561957359314, 1.1453523635864258, -2.522380828857422, 2.276777982711792, 1.4217140674591064, -3.0317835807800293, -2.9367971420288086, -1.7812753915786743], [3.163512945175171, 0.8862537145614624, -3.933020830154419, 4.659204959869385, 1.5296413898468018, -4.645265102386475, -5.273091793060303, -3.2790231704711914], [3.7373321056365967, -0.4094880521297455, -3.5495717525482178, 4.965419292449951, 0.9796566367149353, -4.14937162399292, -4.902573108673096, -3.2141342163085938], [0.5919184684753418, 0.4782230257987976, -1.858144760131836, 1.3276009559631348, 0.9248996376991272, -2.1409976482391357, -1.8752377033233643, -0.7940062284469604], [0.3580835163593292, 0.19158557057380676, -5.5330352783203125, 1.9940608739852905, 3.9544084072113037, -1.3218580484390259, -5.51801061630249, -0.9480677843093872], [3.4276249408721924, 5.123974800109863, -5.743181228637695, 5.048242092132568, 2.6653027534484863, -8.652385711669922, -8.152167320251465, -5.161960124969482], [-2.3504550457000732, -0.534520149230957, -1.2733136415481567, -2.0120882987976074, 0.9464872479438782, 0.2845905125141144, -0.5631649494171143, 1.4991451501846313], [0.928317129611969, 1.3239561319351196, -1.9020097255706787, 1.3610291481018066, 0.849700391292572, -2.852236747741699, -2.3378705978393555, -1.2225404977798462], [1.9299136400222778, 0.8905981779098511, -2.7494468688964844, 2.9746623039245605, 1.1630823612213135, -3.380791664123535, -3.408365249633789, -2.11100435256958]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 12: Astra

Running the next unchanged batch.

```execute
{"networks":["source"],"inputs":"/work/probes_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.120603084564209, 0.20332470536231995, -4.426570415496826, 5.999155521392822, 0.8643214106559753, -5.468880653381348, -6.302742004394531, -4.647622108459473], [3.872133493423462, 0.07712113112211227, -3.7313718795776367, 4.847984790802002, 1.0115481615066528, -4.380905628204346, -4.921170234680176, -3.678246259689331], [-2.7257018089294434, -0.6315870881080627, 1.480865716934204, -2.8959457874298096, -1.665755033493042, 0.07987593114376068, 1.8012079000473022, 0.06404994428157806], [3.2954599857330322, -0.8024663329124451, -6.235518932342529, 5.514405727386475, 3.571647882461548, -3.465571641921997, -6.847289562225342, -3.3803324699401855], [4.616600513458252, 2.4677069187164307, -5.194063663482666, 6.074685573577881, 1.7211394309997559, -7.29467248916626, -7.292874336242676, -5.311196327209473], [-2.583043098449707, 0.9198086261749268, 0.7035873532295227, -2.7308294773101807, -0.7231271266937256, -1.4268921613693237, 0.8433429598808289, -0.4884341359138489], [-3.080629825592041, -0.3008233606815338, 1.488628625869751, -3.342978000640869, -1.498150110244751, -0.22829778492450714, 1.8591557741165161, 0.2753928005695343], [-3.197498083114624, -0.7483459711074829, 1.4818717241287231, -3.4179933071136475, -1.5096584558486938, 0.22198893129825592, 2.0074198246002197, 0.6472709774971008], [4.52703332901001, -0.6793544888496399, -2.8703033924102783, 3.999772548675537, -0.23292440176010132, -3.65185546875, -4.442435264587402, -2.781036376953125], [3.451573371887207, -2.1516683101654053, -1.284509539604187, 1.562028169631958, -1.0519301891326904, -1.071414828300476, -1.9043591022491455, -0.9119712114334106], [-4.845617294311523, -4.7326507568359375, 2.1868295669555664, -6.969935894012451, -3.7557644844055176, 3.336545944213867, 3.226006507873535, 4.813675403594971], [-3.1125051975250244, -2.3967838287353516, -4.664248943328857, -2.4994242191314697, 3.543208360671997, 2.8749163150787354, -3.874702215194702, 2.891911268234253], [4.797301769256592, 2.1090645790100098, -3.8606069087982178, 4.8115553855896, 0.18901918828487396, -6.423252105712891, -6.374253273010254, -4.2185163497924805], [-3.017350435256958, -2.6805317401885986, 1.0722404718399048, -4.648989200592041, -2.1663284301757812, 2.559626579284668, 1.4779151678085327, 3.2153432369232178], [-0.006792467087507248, -2.7267954349517822, 1.5317493677139282, -2.551969528198242, -3.272648572921753, 0.23542380332946777, 1.416156530380249, 1.694130301475525], [-4.081818580627441, -4.773573875427246, 2.499187469482422, -7.196750164031982, -4.367737770080566, 2.916574001312256, 3.451991558074951, 5.157901763916016]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 13: Astra

Continuing the fixed evaluation.

```execute
{"networks":["source"],"inputs":"/work/probes_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.864027976989746, 1.0259515047073364, -7.1048760414123535, 8.53482437133789, 2.841465473175049, -7.638643741607666, -9.558695793151855, -6.215085506439209], [4.896032333374023, 0.05868016928434372, -5.725878715515137, 6.856744289398193, 2.2622900009155273, -5.696592330932617, -7.461754322052002, -4.703498363494873], [1.5087109804153442, 1.1761984825134277, -3.822295904159546, 3.329653024673462, 2.239079713821411, -3.594012498855591, -4.382822036743164, -2.426007032394409], [1.4427999258041382, -0.09737659990787506, -9.540323257446289, 4.784448146820068, 6.9260053634643555, -3.019350051879883, -9.90813159942627, -2.9421045780181885], [6.5245041847229, 2.8587398529052734, -7.599438667297363, 9.465182304382324, 2.731126070022583, -9.98245906829834, -10.8986234664917, -7.293800354003906], [2.075387477874756, -0.08367706835269928, -7.894600868225098, 5.291837215423584, 5.299520492553711, -3.891425132751465, -8.187783241271973, -2.909550905227661], [3.031487226486206, 1.7256239652633667, -3.487990379333496, 4.373098850250244, 1.1262226104736328, -5.206514835357666, -5.102914810180664, -3.6276142597198486], [2.633885145187378, 1.5268162488937378, -3.981848955154419, 4.537720680236816, 1.8034461736679077, -4.910213470458984, -5.206021785736084, -3.464449644088745], [6.327851295471191, 0.87479567527771, -5.819835186004639, 7.929703712463379, 1.287216305732727, -7.750093460083008, -8.614264488220215, -5.949002742767334], [5.790822982788086, 0.6814594268798828, -5.586710453033447, 7.590545177459717, 1.4607888460159302, -7.103099822998047, -8.103967666625977, -5.592457294464111], [0.2501792013645172, 0.908562958240509, -1.151037335395813, 0.6357710957527161, 0.5781301259994507, -2.2213850021362305, -1.283265233039856, -0.8015167713165283], [0.3391028940677643, 0.1938028335571289, -2.8446898460388184, 1.3658353090286255, 1.8300960063934326, -1.4884450435638428, -2.6424202919006348, -0.7477068305015564], [5.786015510559082, 3.3770503997802734, -6.0386128425598145, 7.311774730682373, 1.6963754892349243, -9.24843692779541, -9.057658195495605, -6.482090950012207], [-2.2558977603912354, 0.028532646596431732, 0.014862533658742905, -2.272789239883423, -0.06691661477088928, -0.36538511514663696, 0.4901624917984009, 0.6473076939582825], [1.4119044542312622, 1.3695024251937866, -1.7076270580291748, 1.984907627105713, 0.6842946410179138, -3.146334648132324, -2.377377986907959, -2.1160550117492676], [1.7752788066864014, 1.614639163017273, -2.8924734592437744, 3.0762710571289062, 1.4528822898864746, -3.946317672729492, -3.677250862121582, -2.7091639041900635]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 14: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.678978204727173, -0.6748014092445374, -4.171875, 4.802082538604736, 1.5286682844161987, -3.655538320541382, -5.067514419555664, -3.1981396675109863], [2.7976624965667725, -1.0177175998687744, -3.0144543647766113, 3.519482135772705, 1.051841378211975, -2.395689010620117, -3.4779295921325684, -2.2598960399627686], [-4.106264114379883, -2.1014719009399414, 2.177891969680786, -4.698053359985352, -2.5800702571868896, 1.2014676332473755, 2.837090492248535, 1.8629944324493408], [0.5745599865913391, -1.2149977684020996, -6.630404472351074, 2.2715892791748047, 5.0017619132995605, 0.20134226977825165, -6.655220031738281, -1.0015289783477783], [3.6259398460388184, 2.4180307388305664, -5.739291191101074, 5.5932488441467285, 2.7783565521240234, -6.827779293060303, -7.201948165893555, -4.3396525382995605], [-2.6594221591949463, 1.3189502954483032, -0.793265163898468, -1.8279563188552856, 0.9272847771644592, -1.066953182220459, -0.4472845196723938, -0.19307342171669006], [-1.4159120321273804, 0.9847127199172974, 0.14032991230487823, -1.636130452156067, -0.331337571144104, -1.511681318283081, 0.14195990562438965, -0.3420976996421814], [-2.9994990825653076, -1.2587655782699585, 1.5476810932159424, -3.229912757873535, -1.8033185005187988, 0.5242735147476196, 2.181239604949951, 0.719997763633728], [5.269981861114502, -1.480102300643921, -2.7524948120117188, 4.293285846710205, -0.8124509453773499, -3.7617647647857666, -4.612945079803467, -2.972710371017456], [3.0984463691711426, -1.7202023267745972, -1.3676823377609253, 1.9473813772201538, -0.6484015583992004, -1.3480231761932373, -2.0211973190307617, -1.1409803628921509], [-4.236141204833984, -4.675466537475586, 2.303225517272949, -7.124114513397217, -4.110291957855225, 3.178457736968994, 3.2420997619628906, 5.075998306274414], [-0.12080511450767517, -0.6934704184532166, -5.387167453765869, 0.7672298550605774, 3.956507444381714, -0.07329535484313965, -5.123131275177002, 0.5303065776824951], [5.15322208404541, 2.359182596206665, -3.99251389503479, 5.055758953094482, 0.025459036231040955, -6.785189628601074, -6.867826461791992, -4.533292770385742], [-3.25835919380188, -1.9220532178878784, 0.7725605368614197, -4.173527717590332, -1.4603568315505981, 2.1930627822875977, 1.169667363166809, 2.6262331008911133], [0.7368012070655823, 1.947184443473816, -0.8491896986961365, 0.11004145443439484, -0.30328887701034546, -2.5324885845184326, -2.1601455211639404, -1.429030418395996], [-4.0434184074401855, -3.985513210296631, 2.4486703872680664, -6.555898189544678, -3.961108922958374, 2.650279998779297, 3.145413398742676, 4.344463348388672]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 15: Astra

Continuing with the unchanged inputs.

```execute
{"networks":["source"],"inputs":"/work/probes_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.777442455291748, 0.5603612065315247, -8.28148078918457, 10.92555046081543, 2.7285237312316895, -9.289772033691406, -11.674199104309082, -7.7115654945373535], [6.249764442443848, 0.2534850239753723, -6.6517839431762695, 8.7498140335083, 2.1190786361694336, -7.444841384887695, -9.273958206176758, -6.0879082679748535], [2.114382743835449, 1.293527364730835, -2.5135648250579834, 3.0058093070983887, 1.0179500579833984, -3.6149256229400635, -3.368246078491211, -2.981013059616089], [5.846395969390869, 0.6599479913711548, -7.491275310516357, 8.939407348632812, 3.198395252227783, -7.662835121154785, -9.830296516418457, -6.146152496337891], [3.334713935852051, 3.9965898990631104, -5.132874965667725, 5.0687575340271, 2.441253662109375, -7.049439430236816, -7.189661026000977, -5.457058429718018], [4.034767150878906, -0.35661080479621887, -7.274358749389648, 7.0650787353515625, 3.978344678878784, -5.063470363616943, -8.424887657165527, -4.168790340423584], [1.3239277601242065, 1.6659175157546997, -2.153444290161133, 2.2659802436828613, 1.1157041788101196, -3.373502492904663, -2.8540799617767334, -2.4613468647003174], [1.0579286813735962, 0.9082306623458862, -2.348888874053955, 2.193274974822998, 1.2964258193969727, -2.7211267948150635, -2.635077476501465, -1.7617446184158325], [3.3956379890441895, 0.6201450228691101, -3.7752041816711426, 4.738277912139893, 1.3452943563461304, -4.516823768615723, -5.175276756286621, -3.3362483978271484], [4.241423606872559, -0.14727723598480225, -3.800394296646118, 5.30771541595459, 0.887782633304596, -4.75834321975708, -5.355262279510498, -3.6137630939483643], [0.7184287309646606, 0.07224170118570328, -1.8873957395553589, 1.4203115701675415, 0.8783784508705139, -1.8285174369812012, -1.8682607412338257, -0.658808171749115], [-0.3342037498950958, -0.19896051287651062, -3.340564727783203, 0.7876310348510742, 2.404188871383667, -0.5918253660202026, -2.9132094383239746, -0.04605322331190109], [6.108665943145752, 3.0777902603149414, -7.464836120605469, 9.1325044631958, 2.7933876514434814, -10.071152687072754, -10.640229225158691, -6.96888542175293], [-2.6803946495056152, -0.39706626534461975, -1.2084602117538452, -2.3022122383117676, 0.9420413374900818, 0.2631286084651947, -0.5099801421165466, 1.5358099937438965], [1.2018605470657349, 0.40474915504455566, -3.230297327041626, 2.5591211318969727, 1.771883249282837, -2.4754116535186768, -3.459848403930664, -1.318888545036316], [0.8861611485481262, 0.6957048177719116, -1.95549476146698, 1.705382227897644, 1.0097801685333252, -2.3256359100341797, -2.132692813873291, -1.3326808214187622]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 16: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4948959350585938, -0.5646657943725586, -3.7617201805114746, 4.49717378616333, 1.2764078378677368, -3.4867916107177734, -4.7286152839660645, -3.029334306716919], [2.580238103866577, -0.9674742221832275, -3.200622320175171, 3.376533031463623, 1.245922565460205, -2.4280006885528564, -3.4622743129730225, -1.9956837892532349], [-3.5563461780548096, -1.8122496604919434, 1.623840570449829, -3.7241427898406982, -1.9576441049575806, 1.1958250999450684, 2.2537879943847656, 1.3323640823364258], [1.287891149520874, -1.1161924600601196, -7.415545463562012, 3.4771885871887207, 5.35352897644043, -1.0102061033248901, -7.498301982879639, -1.7124645709991455], [3.56467866897583, 2.7191152572631836, -5.104050159454346, 5.147122859954834, 2.152496814727783, -6.75431489944458, -6.702986240386963, -4.308655738830566], [-2.6035454273223877, 2.175072193145752, -2.1423423290252686, -1.2315075397491455, 2.037177085876465, -1.8438318967819214, -1.8756250143051147, -0.6496743559837341], [-2.1550350189208984, 0.3187364339828491, 0.2575475871562958, -1.9307968616485596, -0.26757171750068665, -0.7051191926002502, 0.6558414697647095, -0.08077756315469742], [-2.243215560913086, -1.1449382305145264, 0.873060941696167, -2.2862164974212646, -1.1390024423599243, 0.4944736063480377, 1.531400442123413, 0.5706311464309692], [5.151124477386475, -1.5549650192260742, -1.4931557178497314, 3.157792091369629, -1.9259896278381348, -3.1395838260650635, -3.4852848052978516, -2.6861727237701416], [4.289321422576904, -2.168299913406372, -0.9634250402450562, 2.1638126373291016, -1.9558236598968506, -2.3844261169433594, -2.4956963062286377, -1.549339771270752], [-4.3076348304748535, -4.077910423278809, 2.1286373138427734, -6.28460693359375, -3.5388479232788086, 2.9429972171783447, 2.9463741779327393, 4.179502964019775], [0.07295994460582733, -2.2740535736083984, -2.5517032146453857, -0.9620640873908997, 1.1668814420700073, 1.539787769317627, -2.0924508571624756, 1.6196446418762207], [4.438475608825684, 1.3289662599563599, -1.8552721738815308, 2.9304614067077637, -1.3793712854385376, -4.68644905090332, -4.446577072143555, -3.4492251873016357], [-4.006145477294922, -1.8575377464294434, 1.0013169050216675, -5.066627025604248, -1.906846046447754, 2.986328601837158, 0.881263792514801, 3.0603950023651123], [-3.367102861404419, -2.6766953468322754, 2.622699022293091, -5.340488910675049, -3.7228500843048096, 1.508089303970337, 3.0383198261260986, 2.7214691638946533], [-4.9419145584106445, -3.970667600631714, 3.361741542816162, -7.576132297515869, -4.938109397888184, 2.697962760925293, 3.839717388153076, 4.272435188293457]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 17: Astra

Continuing the fixed evaluation.

```execute
{"networks":["source"],"inputs":"/work/probes_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.048825263977051, 0.7775426506996155, -4.697585582733154, 5.2684431076049805, 1.8656892776489258, -4.874537467956543, -6.091582775115967, -4.06227445602417], [4.014162540435791, 0.11743668466806412, -4.429009437561035, 5.347996234893799, 1.6792875528335571, -4.572012901306152, -5.7811737060546875, -3.8091118335723877], [1.2458131313323975, 0.9888129234313965, -3.1628105640411377, 2.7739665508270264, 1.7766929864883423, -3.159139394760132, -3.5318424701690674, -1.8752961158752441], [1.625597596168518, -0.03518790751695633, -9.40500259399414, 5.066221237182617, 6.712532997131348, -3.4941718578338623, -9.716301918029785, -2.9626901149749756], [5.807690620422363, 3.02908992767334, -7.536490440368652, 8.848334312438965, 3.0903968811035156, -9.578156471252441, -10.434776306152344, -6.7894110679626465], [2.7300491333007812, 0.061298005282878876, -8.3246431350708, 6.096551895141602, 5.416169166564941, -4.466200351715088, -8.940499305725098, -3.558929204940796], [2.8565404415130615, 2.2980382442474365, -3.36828351020813, 4.018518447875977, 1.1124844551086426, -5.366159915924072, -5.032945156097412, -3.8179500102996826], [2.4277503490448, 1.2049702405929565, -3.883430242538452, 4.220244407653809, 1.839925765991211, -4.32571268081665, -4.931001663208008, -3.085402250289917], [3.0735957622528076, 0.2969640791416168, -3.471257209777832, 4.301293849945068, 1.2408881187438965, -3.905245304107666, -4.664419174194336, -2.8904049396514893], [3.4661338329315186, 0.12391086667776108, -3.377065896987915, 4.662265300750732, 0.9427779316902161, -4.351870536804199, -4.718090534210205, -3.1043357849121094], [-0.3936421871185303, -0.16204610466957092, -1.6633529663085938, 0.004924764856696129, 0.9005916714668274, -1.026900053024292, -1.2660491466522217, 0.3781757652759552], [-0.016198378056287766, 0.05248153954744339, -4.206295013427734, 1.4790598154067993, 2.9554219245910645, -1.2672748565673828, -3.872608184814453, -0.4990587532520294], [4.90264368057251, 2.6202619075775146, -5.661952495574951, 6.913601398468018, 1.8590456247329712, -8.032944679260254, -8.221277236938477, -5.36922550201416], [-2.6725544929504395, -0.4827517867088318, -0.9534311890602112, -2.2421741485595703, 0.7854290008544922, 0.46788060665130615, -0.3121694326400757, 1.3875020742416382], [1.735264539718628, 1.1928606033325195, -3.022442102432251, 2.736283779144287, 1.3482825756072998, -3.381211519241333, -3.697364330291748, -1.8341984748840332], [1.436200499534607, 0.5197538733482361, -2.3987905979156494, 2.2192206382751465, 1.0511581897735596, -2.5208497047424316, -2.768332004547119, -1.3614410161972046]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 18: Astra

I’ll summarize passes 1–12 and separate the fixed background/coat schedules. This will show which observations are consistent and which are illustration-dependent.

```python
# WHY: Descriptively summarize saved EXECUTE outputs; no network is run and no parameters are fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
blocks=[]
for i in range(1,13):
    z=np.load(f"/work/pass_{i}.npz")
    if i==1: print("Saved keys:",z.files)
    blocks.append(z["source__outputs"])
L=np.concatenate(blocks).reshape(24,8,8)
P=softmax(L,axis=-1)
print("Mean softmax on illustrations:\n",P.mean(axis=0))
print("Mean logits:\n",L.mean(axis=0))
for q,ix in [("dogs",[0,1,3,4]),("cats",[2,5,6,7])]:
    A=L[:,ix][:,:,ix]
    M=A.mean(axis=0)
    print(q,"units/breeds",ix)
    print("Within-quad mean logits:\n",M)
    print("Descriptively double-centered:\n",M-M.mean(axis=0)-M.mean(axis=1,keepdims=True)+M.mean())
    for c in range(4):
        B=A[np.arange(24)%4==c].mean(axis=0)
        print("schedule",c,"mean logits:\n",B)
print("Pair contrast means by breed:")
for a,b in [(3,0),(1,4),(6,2),(5,7)]:
    v=L[:,:,a]-L[:,:,b]
    print(f"{a}-{b}",v.mean(axis=0),"SD",v.std(axis=0))
np.savez("/work/probe_summary_12.npz",logits=L,probabilities=P)
# Quad-centered head geometry, independent of the probe results.
for ix in [[0,1,3,4],[2,5,6,7]]:
    D=W["fc2_w"][ix]-W["fc2_w"][ix].mean(axis=0)
    for name,d in [("fc2",D),("fc2@fc1",D@W["fc1_w"])]:
        n=np.linalg.norm(d,axis=1)
        print("Weight cosines",ix,name,"\n",d@d.T/np.outer(n,n))
```

> **Reviewer note on this step (code): allowed.** Gives descriptive statistics of EXECUTE results and weight cosines, with no forward pass or fitting.

**Test harness** (ran the program)

~~~~text
Saved keys: ['source__outputs']
Mean softmax on illustrations:
 [[0.305 0.004 0.    0.678 0.013 0.    0.    0.   ]
 [0.36  0.005 0.002 0.606 0.02  0.002 0.001 0.003]
 [0.066 0.09  0.096 0.197 0.111 0.065 0.167 0.21 ]
 [0.036 0.012 0.001 0.296 0.499 0.075 0.002 0.08 ]
 [0.212 0.067 0.    0.704 0.017 0.    0.    0.   ]
 [0.013 0.136 0.057 0.158 0.207 0.114 0.081 0.235]
 [0.096 0.157 0.129 0.241 0.09  0.033 0.153 0.1  ]
 [0.087 0.078 0.08  0.261 0.096 0.053 0.146 0.199]]
Mean logits:
 [[ 4.752 -0.009 -4.506  5.77   1.138 -5.136 -6.275 -4.127]
 [ 4.094 -0.536 -3.583  4.685  0.722 -4.017 -4.925 -3.253]
 [-1.571 -0.944 -0.192 -1.734 -0.877 -0.502 -0.04   0.612]
 [ 0.957 -0.689 -5.656  2.598  3.691 -1.457 -5.868 -1.213]
 [ 4.845  2.811 -5.504  6.35   1.749 -7.771 -8.027 -5.374]
 [-1.441 -0.268 -2.011 -0.739  1.018 -0.83  -1.907  0.053]
 [-0.129  0.322 -0.703 -0.194 -0.408 -1.934 -1.089 -0.739]
 [-1.004 -0.786 -0.415 -1.149 -0.706 -0.808 -0.329  0.317]]
dogs units/breeds [0, 1, 3, 4]
Within-quad mean logits:
 [[ 4.752 -0.009  5.77   1.138]
 [ 4.094 -0.536  4.685  0.722]
 [ 0.957 -0.689  2.598  3.691]
 [ 4.845  2.811  6.35   1.749]]
Descriptively double-centered:
 [[ 0.86  -0.632  0.689 -0.917]
 [ 0.874 -0.489  0.276 -0.661]
 [-1.661 -0.04  -1.209  2.91 ]
 [-0.072  1.161  0.244 -1.332]]
schedule 0 mean logits:
 [[ 4.204 -0.285  5.306  1.354]
 [ 3.077 -0.473  3.833  0.991]
 [ 1.448 -1.047  3.268  4.382]
 [ 3.892  2.667  5.466  2.155]]
schedule 1 mean logits:
 [[ 4.536 -1.244  3.608 -0.765]
 [ 3.908 -2.042  2.301 -1.154]
 [-1.787 -2.086 -1.698  2.45 ]
 [ 5.135  1.848  4.972 -0.109]]
schedule 2 mean logits:
 [[5.851 0.668 8.241 2.54 ]
 [5.022 0.31  6.869 1.931]
 [3.796 0.279 7.038 4.943]
 [5.565 3.176 8.257 2.767]]
schedule 3 mean logits:
 [[4.416 0.827 5.925 1.421]
 [4.367 0.059 5.738 1.119]
 [0.37  0.098 1.785 2.99 ]
 [4.789 3.551 6.707 2.182]]
cats units/breeds [2, 5, 6, 7]
Within-quad mean logits:
 [[-0.192 -0.502 -0.04   0.612]
 [-2.011 -0.83  -1.907  0.053]
 [-0.703 -1.934 -1.089 -0.739]
 [-0.415 -0.808 -0.329  0.317]]
Descriptively double-centered:
 [[ 0.011 -0.11   0.175 -0.075]
 [-0.664  0.705 -0.549  0.509]
 [ 0.587 -0.457  0.211 -0.341]
 [ 0.067 -0.138  0.163 -0.092]]
schedule 0 mean logits:
 [[ 1.686  0.833  2.235  1.059]
 [-0.747 -1.5   -0.531 -0.595]
 [ 0.883 -0.568  1.213  0.106]
 [ 0.896  0.198  1.475  0.516]]
schedule 1 mean logits:
 [[2.635 3.021 3.43  4.646]
 [1.137 2.674 1.459 3.19 ]
 [1.702 0.316 1.481 1.582]
 [2.603 2.855 3.397 4.691]]
schedule 2 mean logits:
 [[-3.267 -3.711 -3.877 -2.487]
 [-7.818 -4.513 -8.54  -3.511]
 [-3.259 -4.916 -4.578 -3.416]
 [-3.007 -3.502 -3.631 -2.318]]
schedule 3 mean logits:
 [[-1.824 -2.151 -1.947 -0.77 ]
 [-0.615  0.018 -0.015  1.129]
 [-2.136 -2.569 -2.472 -1.23 ]
 [-2.151 -2.783 -2.56  -1.622]]
Pair contrast means by breed:
3-0 [ 1.018  0.592 -0.163  1.642  1.505  0.702 -0.065 -0.145] SD [1.294 1.383 1.544 1.202 1.16  1.638 1.384 1.615]
1-4 [-1.146 -1.258 -0.067 -4.38   1.062 -1.287  0.73  -0.08 ] SD 
... [1001 more characters in messages.jsonl]
~~~~

### Step 19: Astra

The illustrations show substantial background sensitivity. I’ll finish the already-frozen set before drawing conclusions.

```execute
{"networks":["source"],"inputs":"/work/probes_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.344083786010742, 0.12311562150716782, -5.29838752746582, 6.924524784088135, 1.4873729944229126, -6.0381293296813965, -7.261351585388184, -5.136038780212402], [4.298596382141113, 0.14882805943489075, -4.071187496185303, 5.209081649780273, 0.9984237551689148, -4.695437431335449, -5.4701313972473145, -3.9648799896240234], [-3.2581863403320312, -0.7135916948318481, 1.8310850858688354, -3.5898165702819824, -1.9310156106948853, 0.10811422020196915, 2.204306125640869, 0.3692210912704468], [2.5023553371429443, -0.8098072409629822, -5.081765651702881, 4.285778522491455, 2.9705898761749268, -2.5394086837768555, -5.400423526763916, -2.617406129837036], [3.764566659927368, 2.50331449508667, -3.821810483932495, 4.377126693725586, 1.1219388246536255, -6.181375026702881, -5.5152812004089355, -4.582438945770264], [-3.1544883251190186, 0.190439373254776, 1.3682948350906372, -3.4705770015716553, -1.36745023727417, -0.7517178654670715, 1.6462703943252563, 0.00730179063975811], [-2.9428882598876953, -0.15568789839744568, 1.3258200883865356, -3.134291648864746, -1.3077237606048584, -0.3193289637565613, 1.6525086164474487, 0.2482174038887024], [-1.6623502969741821, -0.3260745406150818, 0.6719374060630798, -1.6510156393051147, -0.8714432716369629, -0.338324636220932, 0.9679280519485474, -0.21381019055843353], [4.095519065856934, 0.012768127024173737, -2.6032772064208984, 3.6368837356567383, -0.2337132841348648, -3.5549657344818115, -4.2722063064575195, -2.854336738586426], [3.593559741973877, -1.7348498106002808, -0.7814485430717468, 1.7569022178649902, -1.4796624183654785, -2.0060598850250244, -2.0319130420684814, -1.2137529850006104], [-4.7659173011779785, -4.111229419708252, 2.617764949798584, -7.012139797210693, -4.054287910461426, 2.6768805980682373, 3.469210147857666, 4.477221488952637], [-3.463531970977783, -2.904041290283203, -4.377941608428955, -3.1320066452026367, 3.2860875129699707, 3.8180086612701416, -3.677276134490967, 3.392152786254883], [4.476998329162598, 1.9025331735610962, -3.851442575454712, 4.563094615936279, 0.3184465169906616, -5.708385467529297, -6.107562065124512, -3.849841356277466], [-2.9688260555267334, -1.7273916006088257, 0.24948911368846893, -3.6621696949005127, -0.9346641302108765, 2.3756253719329834, 0.5488073229789734, 2.3398542404174805], [2.3335306644439697, 0.0218699648976326, -0.46239417791366577, 0.6948516368865967, -1.5047101974487305, -2.1331863403320312, -1.9096238613128662, -1.0598478317260742], [-2.430980920791626, -2.2148282527923584, 1.662861943244934, -4.383979797363281, -2.6320784091949463, 1.284789800643921, 1.9509674310684204, 2.8624308109283447]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 71 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 20: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.791243553161621, 0.47112131118774414, -6.708468914031982, 8.346357345581055, 2.543708086013794, -7.228331565856934, -9.055095672607422, -5.836973190307617], [5.250804424285889, 0.19781512022018433, -6.106853008270264, 7.48304557800293, 2.359626531600952, -6.157905578613281, -8.113924980163574, -5.240088939666748], [1.6555768251419067, 1.0431139469146729, -3.1114346981048584, 3.108163356781006, 1.6436421871185303, -3.399172067642212, -3.690331220626831, -2.3441107273101807], [5.59295129776001, 0.2738780081272125, -7.109596252441406, 8.325931549072266, 3.124783754348755, -6.625723361968994, -9.37144660949707, -5.838316440582275], [6.659030437469482, 2.6093292236328125, -8.269888877868652, 10.085068702697754, 3.280829668045044, -10.125592231750488, -11.57420539855957, -7.3850836753845215], [2.7742340564727783, 0.1876329481601715, -6.8647379875183105, 5.6911396980285645, 4.219192028045654, -4.378885746002197, -7.589701175689697, -3.4639554023742676], [2.68198561668396, 1.4246342182159424, -3.163468599319458, 3.966395378112793, 1.09464430809021, -4.588658809661865, -4.482481479644775, -3.2458572387695312], [1.4101290702819824, 0.9608454704284668, -2.7762441635131836, 2.7376604080200195, 1.4766772985458374, -3.090573787689209, -3.286406993865967, -2.0557572841644287], [6.166649341583252, 0.9570944309234619, -6.560018539428711, 8.683697700500488, 2.0734975337982178, -8.080965042114258, -9.38086223602295, -6.133090496063232], [5.906463146209717, 0.6849936246871948, -5.504608631134033, 7.462930679321289, 1.2769370079040527, -7.072076797485352, -8.070700645446777, -5.552569389343262], [-0.5111879110336304, 0.9622552394866943, -0.8133783340454102, -0.44042056798934937, 0.41022974252700806, -1.957136631011963, -0.7425423264503479, -0.32638853788375854], [0.7630448341369629, 0.18446651101112366, -4.495255470275879, 2.412977457046509, 2.9357001781463623, -2.051496982574463, -4.424989700317383, -1.198256015777588], [4.447533130645752, 3.6475675106048584, -5.3287577629089355, 5.997506141662598, 1.8881938457489014, -8.274868965148926, -7.794092178344727, -5.63716983795166], [-1.820389986038208, -0.028119973838329315, -0.08800061047077179, -1.6183233261108398, -0.03199438750743866, -0.4806350767612457, 0.368441104888916, 0.17122279107570648], [-1.0871628522872925, 0.7163111567497253, 0.050243835896253586, -1.2445529699325562, -0.31492483615875244, -1.659270167350769, 0.03394613415002823, -0.4274055063724518], [-0.1449768990278244, 1.3520547151565552, -1.279378056526184, 0.15068551898002625, 0.750722348690033, -2.2999067306518555, -1.3901078701019287, -0.6979274749755859]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 70 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 21: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4296388626098633, -0.31247085332870483, -3.7254579067230225, 4.379029750823975, 1.265471339225769, -3.6110589504241943, -4.675426483154297, -3.002899408340454], [2.980128526687622, -0.8371315002441406, -3.305229663848877, 3.8303043842315674, 1.179395079612732, -2.860015869140625, -3.818181037902832, -2.5240659713745117], [-3.0344247817993164, -1.0656722784042358, 1.2308071851730347, -3.099149465560913, -1.4001784324645996, 0.6702848672866821, 1.808608889579773, 0.8502000570297241], [1.1743191480636597, -1.2418971061706543, -7.5959696769714355, 3.158482313156128, 5.55676794052124, -0.3128274977207184, -7.786292552947998, -1.4918309450149536], [3.9361202716827393, 3.5214004516601562, -6.704887390136719, 6.09348201751709, 3.349111557006836, -8.051413536071777, -8.523459434509277, -5.017071723937988], [-2.5330142974853516, 1.1691603660583496, -0.2700537145137787, -2.0334222316741943, 0.41602349281311035, -1.2114397287368774, 0.035343192517757416, -0.22502750158309937], [-1.4317224025726318, 0.9523478746414185, 0.2538181245326996, -1.6161096096038818, -0.4228977560997009, -1.399309515953064, 0.22070977091789246, -0.5322895646095276], [-3.8219428062438965, -1.7372606992721558, 1.926559567451477, -4.316964149475098, -2.203470230102539, 1.0052155256271362, 2.5541534423828125, 1.6262396574020386], [6.173557758331299, -1.1048647165298462, -4.009757041931152, 6.058241367340088, -0.18007612228393555, -4.977146625518799, -6.371844291687012, -4.220827102661133], [3.177227020263672, -1.8457531929016113, -0.6371609568595886, 1.1248058080673218, -1.500449299812317, -1.5335122346878052, -1.466950535774231, -0.7000107169151306], [-4.783074378967285, -5.404938220977783, 2.7576940059661865, -7.739238739013672, -4.722123146057129, 3.449646234512329, 3.893219470977783, 5.379583358764648], [-2.606921672821045, -2.5224556922912598, -5.263061046600342, -1.9093503952026367, 4.150162220001221, 2.884413003921509, -4.509396553039551, 2.6047909259796143], [5.909202575683594, 1.4122962951660156, -4.063843250274658, 5.857755184173584, -0.30846792459487915, -6.772853374481201, -7.187047004699707, -4.923220634460449], [-3.874329090118408, -2.6014115810394287, 1.6015299558639526, -5.165192604064941, -2.4570987224578857, 2.325242519378662, 2.0885095596313477, 3.0981662273406982], [-1.84080171585083, -2.6724088191986084, 2.464433431625366, -4.399134159088135, -3.8943569660186768, 0.8803245425224304, 2.549112558364868, 2.232578754425049], [-0.8979172706604004, -2.5461971759796143, 0.8820849061012268, -2.90346097946167, -2.1366448402404785, 0.9109264612197876, 1.2968209981918335, 2.3259308338165283]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 69 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 22: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.208262920379639, 1.3304362297058105, -6.9721903800964355, 8.773406982421875, 2.4611904621124268, -7.999539852142334, -9.741683959960938, -6.610654830932617], [6.797562599182129, 0.6754596829414368, -7.295931339263916, 9.52581787109375, 2.392625331878662, -8.301609992980957, -10.210785865783691, -6.887074947357178], [-0.00621403381228447, 0.7777388095855713, -1.5652042627334595, 0.8233314752578735, 0.9954374432563782, -1.985154628753662, -1.579951286315918, -0.8749533295631409], [4.550220012664795, 0.9119847416877747, -10.172867774963379, 8.807852745056152, 6.130740165710449, -7.304121971130371, -11.794845581054688, -5.490045070648193], [4.402780532836914, 2.415283203125, -5.517819404602051, 6.607715129852295, 2.2110209465026855, -7.086575984954834, -7.685623645782471, -5.5773162841796875], [2.7283084392547607, -0.24591323733329773, -5.5459747314453125, 4.9684672355651855, 3.282726287841797, -3.4206340312957764, -6.109841823577881, -3.2133171558380127], [1.8876633644104004, 2.9934914112091064, -3.695002555847168, 3.6517927646636963, 1.9822731018066406, -5.4868927001953125, -5.08379602432251, -3.548600196838379], [1.218881368637085, 1.1396615505218506, -2.7446813583374023, 2.607314348220825, 1.556165337562561, -3.1880171298980713, -3.1830599308013916, -2.0855512619018555], [3.915100574493408, 0.7925333380699158, -4.738231182098389, 5.569964408874512, 1.8115870952606201, -5.311721324920654, -6.324570178985596, -3.912904977798462], [2.7089343070983887, 0.2231791913509369, -3.3529279232025146, 3.99751877784729, 1.2322568893432617, -3.7976253032684326, -4.24995231628418, -2.545693874359131], [-0.33498603105545044, 0.04076290875673294, -1.8986501693725586, -0.0370430052280426, 1.0385342836380005, -1.208289623260498, -1.5819566249847412, 0.4471958875656128], [-0.908454418182373, -0.6803189516067505, -3.5701589584350586, 0.06691309809684753, 2.785303831100464, 0.4869063198566437, -3.027846097946167, 0.5847992300987244], [5.191988468170166, 3.8543922901153564, -6.757126331329346, 7.828206539154053, 2.549123764038086, -9.720752716064453, -9.788119316101074, -6.2609686851501465], [-2.3109524250030518, -0.09350910782814026, -0.4418714940547943, -1.9802615642547607, 0.3906065821647644, -0.22721414268016815, 0.12781864404678345, 0.7170029878616333], [-0.4502078890800476, 0.04102625697851181, -1.2861220836639404, -0.17853374779224396, 0.6785014271736145, -1.2575085163116455, -0.9191429018974304, 0.22909663617610931], [1.7897003889083862, 0.6381509900093079, -2.9434268474578857, 2.9125418663024902, 1.3633592128753662, -2.981855630874634, -3.426896572113037, -1.9275894165039062]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 68 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 23: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.3427608013153076, -0.8609527945518494, -3.469625473022461, 4.263845443725586, 1.1464627981185913, -3.0525858402252197, -4.337968826293945, -2.8126888275146484], [2.9689536094665527, -0.8940854072570801, -3.5592620372772217, 3.9372334480285645, 1.4057374000549316, -2.957036018371582, -3.9639925956726074, -2.5530285835266113], [-3.3794493675231934, -1.5106709003448486, 1.4430404901504517, -3.945066452026367, -1.652109146118164, 0.7837290167808533, 2.111093521118164, 1.8100866079330444], [-0.33013278245925903, -1.3484450578689575, -5.96749210357666, 0.9495112299919128, 4.754344463348389, 1.5074975490570068, -5.918675899505615, -0.16380244493484497], [4.082712173461914, 2.982334852218628, -5.731190204620361, 5.881956577301025, 2.4331374168395996, -7.493025302886963, -7.636890888214111, -4.8092827796936035], [-2.4427881240844727, 0.5670104026794434, -0.13995972275733948, -1.8666402101516724, 0.21934594213962555, -0.6285934448242188, 0.24163901805877686, -0.19962580502033234], [-2.859978437423706, -0.5574961304664612, 1.6732263565063477, -3.2181272506713867, -1.8183646202087402, 0.18913012742996216, 1.8957864046096802, 0.3728559613227844], [-1.552650809288025, -0.3214417099952698, -0.19026663899421692, -1.1772724390029907, -0.02038230001926422, -0.35071462392807007, 0.41106879711151123, -0.05591928958892822], [4.097919464111328, -0.7243050336837769, -1.330736756324768, 2.8055732250213623, -1.4482488632202148, -3.007070541381836, -3.134202003479004, -2.4113588333129883], [4.822328567504883, -1.3754236698150635, -1.3232864141464233, 2.9726827144622803, -1.9406174421310425, -3.1639881134033203, -3.3685481548309326, -2.5037426948547363], [-5.414660930633545, -5.170506000518799, 3.0517051219940186, -8.013060569763184, -4.919090747833252, 3.5031282901763916, 4.014957904815674, 5.186952114105225], [-1.181315302848816, -3.224266290664673, 0.18821223080158234, -3.0991604328155518, -1.5008639097213745, 1.5416295528411865, 0.8740586042404175, 2.9103009700775146], [5.181530952453613, 0.07797621935606003, -1.952785849571228, 3.4425337314605713, -1.61350679397583, -4.1239542961120605, -4.396973609924316, -3.2636430263519287], [-5.034045219421387, -3.916466236114502, 2.1190640926361084, -6.8773298263549805, -3.4738919734954834, 3.294231653213501, 2.8119900226593018, 4.4106645584106445], [-4.230283260345459, -4.219717502593994, 3.5760178565979004, -7.0244927406311035, -5.326736927032471, 2.306678533554077, 4.2209696769714355, 3.8193392753601074], [-4.698897838592529, -4.24326229095459, 2.618227481842041, -7.011128902435303, -4.182356834411621, 3.038846015930176, 3.358283281326294, 4.431296348571777]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 24: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.8373875617980957, 0.7386007905006409, -5.139467239379883, 5.2821044921875, 2.354910373687744, -4.941709995269775, -6.3185505867004395, -3.910970449447632], [3.9796574115753174, 0.5056320428848267, -4.901774883270264, 5.602448463439941, 2.0800626277923584, -5.005487442016602, -6.295251846313477, -4.061671733856201], [1.832413673400879, 1.2077919244766235, -3.5243098735809326, 3.4686686992645264, 1.8747626543045044, -3.7292962074279785, -4.245187759399414, -2.5728249549865723], [5.854124069213867, 0.46740585565567017, -7.38109827041626, 8.818674087524414, 3.0996086597442627, -7.4341349601745605, -9.69615650177002, -6.034027576446533], [6.0921244621276855, 3.2293601036071777, -8.1622896194458, 9.481878280639648, 3.5008721351623535, -10.178620338439941, -11.25516128540039, -7.110061168670654], [0.8344940543174744, 0.6490659117698669, -7.273898124694824, 3.5768508911132812, 5.20748233795166, -2.6018450260162354, -7.5429863929748535, -2.391688585281372], [2.1179752349853516, 2.3087830543518066, -3.425013780593872, 3.5514566898345947, 1.6565479040145874, -4.781453609466553, -4.652180194854736, -3.4718570709228516], [1.608169436454773, 1.1486461162567139, -2.987480878829956, 3.08774733543396, 1.5193238258361816, -3.5706629753112793, -3.6368510723114014, -2.323402166366577], [2.8031957149505615, 0.5233697295188904, -2.8352530002593994, 3.758713722229004, 0.8543047308921814, -3.7818057537078857, -4.016552925109863, -2.594770908355713], [4.037622451782227, -0.5781328082084656, -3.490452289581299, 5.003398418426514, 0.7378445863723755, -4.129913330078125, -4.917020797729492, -3.3074700832366943], [-0.1886073797941208, -0.24475881457328796, -1.6184133291244507, 0.22444498538970947, 0.837079644203186, -1.0000104904174805, -1.2507972717285156, 0.21039891242980957], [0.19343328475952148, -0.3451344072818756, -4.5843071937561035, 1.3988457918167114, 3.2822608947753906, -0.6036332845687866, -4.346055030822754, -0.3713231682777405], [3.5018532276153564, 5.231855392456055, -5.818661689758301, 5.233403205871582, 2.6719753742218018, -8.969069480895996, -8.414843559265137, -5.180971145629883], [-2.388599157333374, -0.15696769952774048, -0.4720427989959717, -2.132807493209839, 0.3955904245376587, -0.11134269088506699, 0.12070896476507187, 0.8794454336166382], [0.9015989899635315, 0.6743342876434326, -1.9612215757369995, 1.4463512897491455, 0.8970829248428345, -2.357137680053711, -2.1260015964508057, -1.010390043258667], [2.0776355266571045, 0.620188295841217, -3.328606367111206, 3.4116735458374023, 1.4696059226989746, -3.3688018321990967, -3.974985122680664, -2.1480112075805664]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 25: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.6987409591674805, 0.32505184412002563, -5.724646091461182, 7.354574203491211, 1.6652981042861938, -6.532374382019043, -7.863270282745361, -5.413567543029785], [4.485352516174316, -0.02271195873618126, -4.316863536834717, 5.690122604370117, 1.1396962404251099, -5.053950786590576, -5.869544982910156, -4.148802280426025], [-2.762089252471924, -0.9660853147506714, 1.436335802078247, -2.9557836055755615, -1.6189076900482178, 0.3518337607383728, 1.9062554836273193, 0.5574581623077393], [2.9767141342163086, -0.497356116771698, -4.623321056365967, 4.559096813201904, 2.3296360969543457, -3.118058681488037, -5.2106404304504395, -3.0347704887390137], [4.459408283233643, 2.4751265048980713, -6.161271095275879, 6.78938102722168, 2.741281747817993, -7.638005256652832, -8.086164474487305, -5.5163679122924805], [-2.285203695297241, 1.7077386379241943, -0.9246596693992615, -1.4840917587280273, 0.9749009013175964, -1.863526701927185, -0.6534854173660278, -0.8479940295219421], [-2.0244431495666504, 0.7601502537727356, 0.1682232767343521, -1.8671478033065796, -0.15303495526313782, -1.126276969909668, 0.4191429316997528, -0.2509510815143585], [-1.3832205533981323, -0.13913986086845398, 0.5276404619216919, -1.4443098306655884, -0.8377120494842529, -0.7069363594055176, 0.7938316464424133, -0.535871684551239], [4.057606220245361, -1.1121160984039307, -1.5704809427261353, 2.67572283744812, -1.1030527353286743, -2.8649909496307373, -3.041034698486328, -1.9257224798202515], [2.0184662342071533, -2.725384473800659, 0.7045691609382629, -0.9194586277008057, -2.693648099899292, -0.46835535764694214, 0.2799467146396637, 0.6344667077064514], [-2.847839832305908, -3.340830087661743, 0.687063992023468, -4.498922348022461, -1.8382320404052734, 2.579923152923584, 1.4761830568313599, 3.616719961166382], [-1.8973695039749146, -1.5651313066482544, -3.8393867015838623, -1.5822727680206299, 2.879528522491455, 1.8320527076721191, -3.2696378231048584, 1.886430263519287], [4.76157808303833, 2.2703254222869873, -3.155911684036255, 4.102219581604004, -0.4720027446746826, -6.026805400848389, -6.007460594177246, -4.111636638641357], [-2.1607930660247803, -1.5743452310562134, -0.2255386859178543, -2.9969871044158936, -0.6481754183769226, 2.4575095176696777, -0.07661161571741104, 2.043109178543091], [-0.7239640355110168, -3.253356456756592, 2.1089131832122803, -3.755628824234009, -4.014081001281738, 0.8469431400299072, 2.0210232734680176, 2.3756422996520996], [-3.741884469985962, -2.614914655685425, 2.7842719554901123, -6.179858684539795, -3.965768575668335, 1.7909184694290161, 2.9001083374023438, 3.322202682495117]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 26: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.414793968200684, -0.14596866071224213, -6.099505424499512, 6.639647483825684, 2.778489828109741, -5.2710862159729, -7.567809104919434, -4.256357669830322], [3.5996506214141846, 0.205820232629776, -4.570499897003174, 5.101200103759766, 2.0176098346710205, -4.432450294494629, -5.724998474121094, -3.5510966777801514], [1.7495203018188477, 0.7545416355133057, -3.078030586242676, 3.178107738494873, 1.4643489122390747, -3.244300365447998, -3.6745970249176025, -2.15521502494812], [0.48865875601768494, -0.5129052996635437, -8.700018882751465, 3.458686113357544, 6.5107421875, -1.8632339239120483, -8.595295906066895, -1.5966535806655884], [5.9827399253845215, 2.9250402450561523, -7.470944404602051, 9.13828182220459, 2.922314167022705, -9.736087799072266, -10.54568862915039, -6.963922500610352], [-0.5006716847419739, 1.318108320236206, -7.050250053405762, 2.255814552307129, 5.299637317657471, -2.0517637729644775, -7.132969379425049, -1.7307950258255005], [2.32991361618042, 2.761164665222168, -4.116089820861816, 4.1276164054870605, 2.0902633666992188, -5.564538955688477, -5.513562202453613, -3.9261085987091064], [1.6929430961608887, 1.7911195755004883, -3.419271469116211, 3.3669376373291016, 1.8590466976165771, -4.24698543548584, -4.331649303436279, -2.7310032844543457], [5.866715908050537, 0.7293746471405029, -6.109030723571777, 8.171381950378418, 1.8866305351257324, -7.472329616546631, -8.729342460632324, -5.819266319274902], [6.52109956741333, 0.35003310441970825, -6.552941799163818, 8.952485084533691, 1.885754942893982, -7.803979396820068, -9.436835289001465, -6.377265453338623], [0.7336058020591736, 1.203171730041504, -1.1075934171676636, 0.7863587737083435, 0.4041553735733032, -2.645210027694702, -1.437921166419983, -1.3477880954742432], [-0.17875103652477264, 0.03497348725795746, -2.954253673553467, 0.8583770394325256, 2.018970012664795, -1.0310006141662598, -2.593869686126709, -0.2181989997625351], [5.743366718292236, 2.8377394676208496, -6.368628025054932, 7.865394115447998, 2.037884473800659, -8.987854957580566, -9.284951210021973, -6.505904197692871], [-2.0986945629119873, 0.011903457343578339, 0.08687607944011688, -2.064845561981201, -0.1523902416229248, -0.5645674467086792, 0.5840205550193787, 0.39939016103744507], [-0.8385851979255676, 0.6151618957519531, 0.18078160285949707, -1.2129427194595337, -0.5469461679458618, -1.8143267631530762, 0.07631555944681168, -0.3877899944782257], [0.42339736223220825, 0.7424939274787903, -1.1616286039352417, 0.8205251693725586, 0.5749630331993103, -2.009413957595825, -1.2697712182998657, -1.0297043323516846]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 27: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.511343002319336, -0.40427061915397644, -3.9901630878448486, 4.672618865966797, 1.45259428024292, -3.6960575580596924, -4.990405559539795, -3.1532647609710693], [2.579728126525879, -0.4304353594779968, -3.0918972492218018, 3.382080316543579, 1.1658467054367065, -2.660890817642212, -3.6044962406158447, -2.2217555046081543], [-3.850087881088257, -1.7508678436279297, 1.94141685962677, -4.32170295715332, -2.228588581085205, 1.006081461906433, 2.565192937850952, 1.5996332168579102], [1.4700651168823242, -1.2955611944198608, -7.573486328125, 3.656892776489258, 5.450805187225342, -1.0997133255004883, -7.6268696784973145, -1.8431731462478638], [5.638585090637207, 3.1082780361175537, -7.131680011749268, 8.068754196166992, 2.7957725524902344, -9.319256782531738, -9.730219841003418, -6.409253120422363], [-1.7965713739395142, 2.271977186203003, -1.6222018003463745, -0.8907510638237, 1.4589269161224365, -2.0176444053649902, -1.6670337915420532, -1.007504940032959], [-1.522129774093628, 0.1309020221233368, -0.02764255739748478, -1.319295883178711, -0.09526298940181732, -0.8874102234840393, 0.488826185464859, -0.06283127516508102], [-2.91347599029541, -0.8517336845397949, 1.4601054191589355, -2.9698948860168457, -1.645950436592102, 0.385254442691803, 1.8803234100341797, 0.2112467885017395], [5.255187511444092, -1.462307095527649, -2.9249701499938965, 4.571788787841797, -0.5855498909950256, -3.95133638381958, -4.753252983093262, -3.0337228775024414], [2.9575977325439453, -1.710923194885254, -0.4016403257846832, 0.7346803545951843, -1.6695480346679688, -1.4733572006225586, -1.2051197290420532, -0.5143610239028931], [-4.410520076751709, -4.845213890075684, 2.609281539916992, -7.264745712280273, -4.422303676605225, 3.0050411224365234, 3.6214847564697266, 5.048832893371582], [-3.384237051010132, -2.9993343353271484, -4.331241607666016, -3.0756731033325195, 3.2230098247528076, 3.622084379196167, -3.5333917140960693, 3.351302146911621], [5.848145484924316, 1.961431860923767, -4.946320533752441, 6.300142765045166, 0.5231814980506897, -7.35817813873291, -7.853804111480713, -5.140952110290527], [-4.341451168060303, -3.0917482376098633, 1.9867154359817505, -5.9939866065979, -3.0630342960357666, 2.6664345264434814, 2.4602253437042236, 3.7054226398468018], [0.16671627759933472, 0.36612802743911743, 0.7147923111915588, -1.4782660007476807, -1.900185227394104, -1.5117006301879883, -0.4542306065559387, -0.16994714736938477], [-3.2776646614074707, -4.342171669006348, 1.953670859336853, -5.9922943115234375, -3.6640102863311768, 2.6559183597564697, 2.8587396144866943, 4.4232177734375]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 63 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 28: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.8120036125183105, 0.7450454235076904, -8.080214500427246, 10.785123825073242, 2.5189061164855957, -9.408013343811035, -11.513286590576172, -7.789196968078613], [5.392536640167236, 1.5578606128692627, -6.0970377922058105, 7.765858173370361, 2.1022210121154785, -7.442615985870361, -8.53507137298584, -6.049999713897705], [0.9270623922348022, 2.4413397312164307, -3.448532819747925, 2.623361587524414, 2.203538179397583, -4.441856384277344, -4.109755516052246, -2.716083526611328], [6.436951160430908, 0.74098140001297, -8.04097843170166, 9.81610107421875, 3.3214900493621826, -8.472100257873535, -10.737841606140137, -6.702877521514893], [5.103294849395752, 2.608128547668457, -5.868633270263672, 7.2249884605407715, 2.0665056705474854, -7.815188884735107, -8.392843246459961, -6.253994941711426], [3.6958727836608887, -0.5988225340843201, -6.424405574798584, 6.264645099639893, 3.4641802310943604, -4.2829132080078125, -7.327340602874756, -3.7452244758605957], [1.122939944267273, 1.7597187757492065, -2.0211663246154785, 2.0135462284088135, 1.1050945520401, -3.367767333984375, -2.6577308177948, -2.4023585319519043], [1.531467080116272, 1.5325562953948975, -2.6463677883148193, 2.8431122303009033, 1.377266764640808, -3.7252919673919678, -3.3693480491638184, -2.527470350265503], [4.079389572143555, 0.08913462609052658, -4.394065856933594, 5.505710124969482, 1.4917151927947998, -4.75852632522583, -5.911617755889893, -3.74192214012146], [3.088304042816162, 0.42992866039276123, -3.6165854930877686, 4.285184860229492, 1.299065113067627, -4.159968376159668, -4.697136402130127, -2.873030185699463], [-0.057878267019987106, 0.7368333339691162, -1.4227025508880615, 0.24136389791965485, 0.7167949080467224, -2.000936985015869, -1.3405110836029053, -0.3276680111885071], [-0.22062711417675018, -0.012660004198551178, -3.9792301654815674, 1.0673803091049194, 2.8895211219787598, -0.7619823217391968, -3.6537399291992188, -0.27466902136802673], [5.2648234367370605, 2.3771467208862305, -5.9046311378479, 7.6295037269592285, 1.9056906700134277, -8.356599807739258, -8.757123947143555, -5.744701385498047], [-1.7935947179794312, 0.27822640538215637, -0.8631367087364197, -1.2884105443954468, 0.7329368591308594, -0.6399710774421692, -0.39574795961380005, 0.205223947763443], [0.3781006336212158, -0.2085687667131424, -1.5820441246032715, 0.8054128885269165, 0.6973516345024109, -1.4188071489334106, -1.3885492086410522, -0.2701331377029419], [2.410640001296997, 0.6209105849266052, -4.188761234283447, 4.141551494598389, 1.9879398345947266, -3.856856107711792, -4.938786506652832, -2.5670783519744873]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 62 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 29: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.0815932750701904, -0.48331037163734436, -3.46138858795166, 3.8357813358306885, 1.1961398124694824, -3.192194938659668, -4.0327348709106445, -2.544502019882202], [2.416987895965576, -1.0237246751785278, -2.665440559387207, 3.153522253036499, 0.9254266023635864, -2.146923780441284, -2.931305170059204, -1.9618635177612305], [-3.13796067237854, -1.2862589359283447, 1.3835582733154297, -3.322483777999878, -1.5969842672348022, 0.7249314785003662, 2.017448902130127, 1.0250500440597534], [0.6503012776374817, -1.5098199844360352, -7.266086578369141, 2.2386562824249268, 5.483170032501221, 0.8192822337150574, -7.396933555603027, -0.8927430510520935], [5.089865207672119, 2.946242332458496, -6.4355340003967285, 7.328765869140625, 2.5020527839660645, -8.599976539611816, -8.829883575439453, -5.836363315582275], [-2.284672975540161, 0.3680185377597809, -0.23993264138698578, -1.7602037191390991, 0.2824348211288452, -0.6620678305625916, 0.31067708134651184, -0.0185895636677742], [-1.850927710533142, 0.19700923562049866, 0.4527256488800049, -2.008899450302124, -0.5557580590248108, -0.8717593550682068, 0.839576780796051, 0.16704678535461426], [-3.3687570095062256, -1.7494744062423706, 1.9751311540603638, -3.7647132873535156, -2.4177634716033936, 0.8646177053451538, 2.619685649871826, 0.9668257236480713], [6.280389785766602, -0.9808165431022644, -3.7147815227508545, 5.96687650680542, -0.6645087599754333, -5.065382480621338, -6.363378524780273, -4.405517101287842], [5.275094985961914, -1.4331908226013184, -3.1234920024871826, 4.68287992477417, -0.4968835711479187, -3.3874783515930176, -4.909022331237793, -3.3553080558776855], [-4.585954666137695, -4.337223529815674, 2.7410802841186523, -7.017734050750732, -4.354517459869385, 2.965898036956787, 3.531203508377075, 4.416207313537598], [0.9119858741760254, -0.9955043792724609, -2.7437071800231934, 0.48930102586746216, 1.3824833631515503, -0.3005547821521759, -2.5774126052856445, 0.31254374980926514], [4.085413932800293, -0.13159117102622986, -1.4387027025222778, 2.5428545475006104, -1.3649334907531738, -2.921966075897217, -3.0717034339904785, -2.6121976375579834], [-3.5333290100097656, -1.332406997680664, 1.016860842704773, -4.390807628631592, -1.720517873764038, 2.4183006286621094, 0.8414547443389893, 2.348214626312256], [-3.536867618560791, -3.179975986480713, 3.1099441051483154, -6.223054885864258, -4.597462177276611, 1.747096061706543, 3.324171543121338, 3.329909563064575], [-3.403254747390747, -3.3297266960144043, 2.0272269248962402, -5.923013210296631, -3.44389009475708, 2.6504430770874023, 2.3166089057922363, 4.041072368621826]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 61 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 30: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.20079231262207, 0.3502001166343689, -5.9213457107543945, 6.345849514007568, 2.749631643295288, -5.520500659942627, -7.319170951843262, -4.262757301330566], [4.780934810638428, -0.12838613986968994, -5.827174186706543, 6.952819347381592, 2.3722503185272217, -5.616366863250732, -7.476114749908447, -4.6847686767578125], [0.8592236638069153, 0.8177333474159241, -2.3603014945983887, 2.023841381072998, 1.3561794757843018, -2.5812745094299316, -2.5654280185699463, -1.5378233194351196], [1.3159465789794922, -0.07336260378360748, -10.551783561706543, 4.93817663192749, 7.759891986846924, -3.1678807735443115, -10.820535659790039, -2.846149206161499], [6.650791168212891, 3.3839468955993652, -7.923820495605469, 9.579926490783691, 2.9281632900238037, -10.298572540283203, -11.294961929321289, -7.641868591308594], [1.2383257150650024, 0.31486013531684875, -6.839552402496338, 3.8654654026031494, 4.7762651443481445, -2.7739510536193848, -7.1544694900512695, -2.377805233001709], [2.4798545837402344, 2.69146466255188, -3.645437717437744, 4.027873516082764, 1.568699598312378, -5.606101989746094, -5.321803092956543, -3.803746461868286], [2.064424753189087, 1.0433562994003296, -3.4609570503234863, 3.753999710083008, 1.5989373922348022, -3.988823652267456, -4.350283145904541, -2.5512499809265137], [2.795825719833374, 0.6982636451721191, -3.4453444480895996, 4.017665386199951, 1.3168338537216187, -4.041591167449951, -4.558836936950684, -2.738938331604004], [4.750863075256348, -0.06729815900325775, -4.8892502784729, 6.419994831085205, 1.5017012357711792, -5.5384392738342285, -6.696680068969727, -4.309345245361328], [1.9731171131134033, 0.615471601486206, -3.7134504318237305, 3.470710515975952, 1.754721760749817, -3.3686347007751465, -4.2874064445495605, -2.0448241233825684], [0.5752707123756409, 0.15267902612686157, -4.13754415512085, 2.0267677307128906, 2.714998722076416, -1.7120530605316162, -4.0364766120910645, -0.9821504950523376], [5.07667875289917, 3.4956390857696533, -6.212906360626221, 7.1773505210876465, 2.156741142272949, -9.077839851379395, -9.014793395996094, -5.854543209075928], [-2.7875092029571533, -0.12505722045898438, 0.041949715465307236, -2.594393253326416, 0.015108838677406311, -0.15208366513252258, 0.5723916888237, 0.8909465670585632], [0.8635441064834595, 1.2748898267745972, -1.7819441556930542, 1.1831507682800293, 0.7936463356018066, -2.756808280944824, -2.1340606212615967, -1.2409967184066772], [-0.2929551303386688, 0.38613298535346985, -1.3099128007888794, -0.12959106266498566, 0.6272405982017517, -1.6235713958740234, -1.0903879404067993, 0.0998595803976059]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 60 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 31: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.323236465454102, 0.0901426300406456, -4.628777027130127, 6.208487510681152, 0.9330113530158997, -5.469478130340576, -6.477193832397461, -4.9182515144348145], [4.332507133483887, -0.02403559908270836, -3.9370839595794678, 5.21364688873291, 0.8870476484298706, -4.751069068908691, -5.356815814971924, -3.8425042629241943], [-3.9801132678985596, -1.524527668952942, 2.318035364151001, -4.523318767547607, -2.566534996032715, 0.7325168251991272, 2.8158140182495117, 1.2596986293792725], [2.617701530456543, -0.5737617015838623, -4.152246475219727, 4.011688232421875, 2.1051864624023438, -2.5986878871917725, -4.596009731292725, -2.6647300720214844], [4.545135498046875, 1.4233428239822388, -4.166435718536377, 5.24404239654541, 1.0126287937164307, -5.84480094909668, -5.893484592437744, -4.7766828536987305], [-3.096892833709717, 0.6612222790718079, 0.9113024473190308, -3.1590795516967773, -0.7789544463157654, -0.8501341938972473, 1.0981314182281494, -0.015955649316310883], [-2.372105360031128, -0.2601594626903534, 1.1600570678710938, -2.581817626953125, -1.352500081062317, -0.44071173667907715, 1.4827498197555542, -0.14020194113254547], [-1.6590981483459473, 0.13146823644638062, 0.3618953227996826, -1.472124695777893, -0.5590231418609619, -0.7063584327697754, 0.5762112140655518, -0.6451706290245056], [4.424191474914551, 0.6739272475242615, -2.7453572750091553, 3.8512115478515625, -0.30296429991722107, -4.555238246917725, -4.733896255493164, -3.293536901473999], [4.3568501472473145, -1.2445218563079834, -1.6722276210784912, 2.8183226585388184, -1.2087194919586182, -2.496610641479492, -3.211055278778076, -2.2808849811553955], [-2.7147107124328613, -3.5835225582122803, 1.1936547756195068, -5.234078884124756, -2.7229199409484863, 2.53942608833313, 1.7941275835037231, 4.08573055267334], [-1.3636839389801025, -1.404110312461853, -5.178501129150391, -0.5125805139541626, 4.084299564361572, 1.2824375629425049, -4.610840320587158, 1.437599539756775], [4.84751558303833, 2.8801634311676025, -4.371640205383301, 5.006771087646484, 0.5270652174949646, -7.188087463378906, -7.077437400817871, -4.640805721282959], [-2.9994866847991943, -0.5395488142967224, 1.0649265050888062, -3.662703514099121, -1.521148681640625, 1.627976894378662, 0.7196984887123108, 1.6140955686569214], [-1.124367117881775, -3.0057532787323, 1.9395991563796997, -3.904393434524536, -3.6422173976898193, 1.1655751466751099, 2.12272047996521, 2.3631653785705566], [-4.124089241027832, -4.607965469360352, 1.942175269126892, -6.697326183319092, -3.6643335819244385, 3.30478835105896, 2.9341838359832764, 4.870217323303223]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 59 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 32: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.344365119934082, 0.1196393147110939, -5.662286758422852, 6.257780075073242, 2.4964795112609863, -5.244696140289307, -7.0906267166137695, -4.2337446212768555], [5.497503280639648, 0.023109406232833862, -6.125099182128906, 7.846797943115234, 2.172924280166626, -6.532575607299805, -8.28738021850586, -5.3299455642700195], [1.4605637788772583, 0.55031818151474, -3.2989516258239746, 2.877551317214966, 1.8493280410766602, -2.6962790489196777, -3.6467902660369873, -1.9007807970046997], [5.609528064727783, 0.410345196723938, -7.958540916442871, 8.707718849182129, 3.8829116821289062, -7.045872211456299, -10.199861526489258, -5.821290493011475], [5.457838535308838, 3.944424867630005, -6.775289535522461, 7.7122392654418945, 2.5906412601470947, -9.242989540100098, -9.76796817779541, -6.92147970199585], [2.832443952560425, -0.2769182026386261, -9.898180961608887, 6.793981552124023, 6.626528263092041, -4.7569451332092285, -10.408672332763672, -3.5487520694732666], [3.249199390411377, 2.4213762283325195, -4.125903606414795, 4.966063499450684, 1.5258960723876953, -6.1686787605285645, -6.01335334777832, -4.377385139465332], [0.7626050114631653, 0.7802401781082153, -2.071312427520752, 1.8945704698562622, 1.1417512893676758, -2.532294988632202, -2.2892372608184814, -1.4128179550170898], [6.585816860198975, 1.0853259563446045, -6.366593360900879, 8.636990547180176, 1.6374857425689697, -8.386360168457031, -9.406670570373535, -6.411507606506348], [6.072905540466309, -0.140361025929451, -5.807516098022461, 8.195577621459961, 1.5409468412399292, -6.935580253601074, -8.396221160888672, -5.6660475730896], [1.5079975128173828, 1.3959121704101562, -1.724871039390564, 2.002652406692505, 0.6521716713905334, -3.2549262046813965, -2.3996059894561768, -2.212526559829712], [0.8470726609230042, -0.06482712924480438, -4.590159893035889, 2.445162534713745, 3.010380744934082, -1.7901499271392822, -4.52274751663208, -1.1604880094528198], [4.637382984161377, 4.085515975952148, -5.528336048126221, 6.122182369232178, 1.9174449443817139, -8.870015144348145, -8.216414451599121, -5.9430251121521], [-2.335054636001587, -0.15108433365821838, -0.5415751338005066, -2.2599759101867676, 0.3754119277000427, -0.12421014159917831, 0.042601875960826874, 1.1378991603851318], [2.065197229385376, 1.2611504793167114, -2.827838659286499, 3.2760162353515625, 1.1616394519805908, -3.764878749847412, -3.7831764221191406, -2.4966487884521484], [0.15510214865207672, 0.3771834671497345, -0.6483139395713806, 0.332669198513031, 0.20827101171016693, -1.7383602857589722, -0.6757786870002747, -0.5334932208061218]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 58 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 33: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.723127841949463, -0.6249815821647644, -4.655276298522949, 5.008772373199463, 1.8923335075378418, -3.973348379135132, -5.448993682861328, -3.2896041870117188], [1.8565877676010132, -2.2288756370544434, -1.709725022315979, 1.6326042413711548, 0.34931474924087524, -0.7096564173698425, -1.4161659479141235, -0.6254368424415588], [-2.4475817680358887, -0.7409456372261047, 0.6231540441513062, -2.290461540222168, -0.7686238884925842, 0.39465251564979553, 1.1958189010620117, 0.48351791501045227], [0.8448237776756287, -1.1620891094207764, -6.064601421356201, 2.600215196609497, 4.419321060180664, -0.44872337579727173, -6.015583038330078, -1.124933123588562], [4.484588146209717, 2.2339203357696533, -5.443521499633789, 6.226191997528076, 2.0137979984283447, -7.068543434143066, -7.383274555206299, -5.065371990203857], [-3.2772014141082764, 1.2630232572555542, -0.0212204959243536, -2.7947959899902344, 0.29688912630081177, -0.7592551112174988, 0.129532590508461, 0.12132096290588379], [-1.5312604904174805, 0.3267803490161896, 0.11141036450862885, -1.4170126914978027, -0.2111646682024002, -0.8205528855323792, 0.45222240686416626, -0.12794186174869537], [-3.6310317516326904, -1.4689069986343384, 2.0307700634002686, -4.107831954956055, -2.2700791358947754, 0.68951815366745, 2.6012086868286133, 1.1828248500823975], [4.057430267333984, -0.03697778657078743, -2.3002188205718994, 3.4155163764953613, -0.4597463011741638, -3.451369047164917, -3.9856953620910645, -2.711519718170166], [3.956536293029785, -1.486534595489502, -0.774200975894928, 1.656375527381897, -1.7689144611358643, -2.2365972995758057, -2.2416703701019287, -1.3936634063720703], [-3.4426774978637695, -3.8362255096435547, 2.134181499481201, -5.947124004364014, -3.58431339263916, 2.282163143157959, 2.9464824199676514, 4.156136512756348], [-2.224113702774048, -2.1468803882598877, -4.389522552490234, -1.7678332328796387, 3.4113047122955322, 2.8355119228363037, -3.819767951965332, 2.3731913566589355], [6.48782205581665, 2.178680181503296, -5.517455577850342, 7.228353023529053, 0.6143904328346252, -8.357757568359375, -8.889311790466309, -5.792774200439453], [-3.7635796070098877, -2.6426374912261963, 0.9032331109046936, -4.954648017883301, -1.8578436374664307, 2.842210054397583, 1.3456134796142578, 3.3538777828216553], [-0.1949838250875473, -2.847648859024048, 1.7864344120025635, -3.2072744369506836, -3.6553447246551514, 0.49678120017051697, 1.6106220483779907, 1.9775267839431763], [-4.794036388397217, -5.316797256469727, 2.1287639141082764, -7.455936908721924, -4.0051045417785645, 3.8642258644104004, 3.19461989402771, 5.483951568603516]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 34: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.362121105194092, 0.8892104029655457, -6.786282539367676, 8.834061622619629, 2.227949857711792, -7.830503940582275, -9.57657241821289, -6.516747951507568], [6.03538179397583, 0.8278402090072632, -6.536405086517334, 8.5241060256958, 2.1489479541778564, -7.517133712768555, -9.203102111816406, -6.247773170471191], [1.3456470966339111, 2.2447657585144043, -3.750598430633545, 3.20955228805542, 2.3222203254699707, -4.485276699066162, -4.560617923736572, -2.933408498764038], [4.490309238433838, 0.7474619150161743, -6.334131717681885, 7.174151420593262, 2.9177255630493164, -6.250845909118652, -8.097798347473145, -5.028451442718506], [5.244485855102539, 2.6247611045837402, -5.622687816619873, 6.993953227996826, 1.8550432920455933, -7.678792953491211, -8.102362632751465, -6.379395484924316], [3.1470377445220947, 0.42194467782974243, -7.053187370300293, 6.076684474945068, 4.283847332000732, -4.66448450088501, -7.996294975280762, -3.946685552597046], [1.4709489345550537, 2.9010026454925537, -3.320709705352783, 3.054563522338867, 1.92204749584198, -5.059805393218994, -4.469935894012451, -3.2828991413116455], [0.5666490793228149, 2.118581771850586, -3.0014615058898926, 2.0364458560943604, 2.0065970420837402, -3.6881444454193115, -3.5364890098571777, -2.3819222450256348], [3.7825663089752197, 1.1888307332992554, -4.619507312774658, 5.599275588989258, 1.75221848487854, -5.636390686035156, -6.327547073364258, -4.003989219665527], [3.1455273628234863, 0.6329570412635803, -3.555389165878296, 4.395843029022217, 1.274194359779358, -4.339454650878906, -4.797753810882568, -3.053720474243164], [0.5823140740394592, 0.6238059401512146, -2.007042646408081, 1.28266179561615, 1.0481723546981812, -2.09812331199646, -2.0552282333374023, -0.8565695881843567], [0.506693422794342, 0.11165682226419449, -4.204298973083496, 1.995796799659729, 2.7820193767547607, -1.6503527164459229, -4.0806732177734375, -0.8764000535011292], [5.486651420593262, 3.418980836868286, -6.453545093536377, 7.743796348571777, 2.1429107189178467, -9.341315269470215, -9.499735832214355, -6.255200386047363], [-2.465482234954834, -0.38785451650619507, -0.7384159564971924, -2.1183409690856934, 0.5899953246116638, 0.2685246169567108, -0.10401848703622818, 1.116392731666565], [0.5504400134086609, 0.9034326076507568, -1.7729718685150146, 1.0356661081314087, 0.8791710734367371, -2.383425712585449, -1.8797346353530884, -0.8822537064552307], [1.0070490837097168, 0.9132752418518066, -2.095595121383667, 1.5162222385406494, 0.9205625653266907, -2.582937479019165, -2.3651018142700195, -1.0865631103515625]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 35: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.1856579780578613, -0.5604752898216248, -3.045461893081665, 3.931811571121216, 0.835564136505127, -3.0604007244110107, -3.9626049995422363, -2.677718162536621], [2.7374117374420166, -0.8160674571990967, -2.923081159591675, 3.3050789833068848, 0.9822213053703308, -2.382558584213257, -3.303236961364746, -2.21975040435791], [-3.9641354084014893, -1.9223802089691162, 2.2224819660186768, -4.423238277435303, -2.6395931243896484, 1.1180970668792725, 2.8278403282165527, 1.3664729595184326], [1.522589921951294, -1.038133144378662, -6.4893341064453125, 3.5435240268707275, 4.506695747375488, -1.378588080406189, -6.5783772468566895, -1.8055685758590698], [2.86810302734375, 3.9437224864959717, -5.32771635055542, 4.451910972595215, 2.69903302192688, -7.183757305145264, -7.002978324890137, -4.23936653137207], [-2.7911415100097656, 0.9932007789611816, -0.21707364916801453, -2.2451319694519043, 0.4090479016304016, -0.6999551057815552, 0.070098377764225, 0.10078635066747665], [-1.6119014024734497, 0.5822489857673645, -0.1292937695980072, -1.3192490339279175, 0.03969772160053253, -1.1347664594650269, 0.22609904408454895, -0.33455193042755127], [-3.264456272125244, -1.550403356552124, 1.718300461769104, -3.521542549133301, -2.030961751937866, 0.8555672764778137, 2.3393499851226807, 0.9241238236427307], [5.415938377380371, 0.380763441324234, -3.5042335987091064, 5.628688335418701, -0.34469157457351685, -5.955043315887451, -6.195021629333496, -4.3360209465026855], [4.171132564544678, -1.858938217163086, -0.8261702060699463, 1.9921154975891113, -2.037008762359619, -2.106443405151367, -2.2743120193481445, -1.8047596216201782], [-4.5848188400268555, -4.191049575805664, 2.611598253250122, -7.019557952880859, -4.209127426147461, 3.1673178672790527, 3.240648031234741, 4.488779544830322], [-0.3354409337043762, -1.9790549278259277, -3.5247058868408203, -0.7559003829956055, 2.168475389480591, 1.2896467447280884, -3.0271897315979004, 1.6911590099334717], [5.970888614654541, 1.4028364419937134, -4.05009651184082, 5.762217044830322, -0.33328139781951904, -6.402132034301758, -7.024382591247559, -5.125556945800781], [-3.7027719020843506, -1.6776050329208374, 1.3180595636367798, -5.0418009757995605, -2.1795127391815186, 2.456331491470337, 1.2403689622879028, 2.85284161567688], [-4.184584140777588, -3.5475804805755615, 3.3624532222747803, -6.912166595458984, -4.864692687988281, 1.9943647384643555, 3.7973451614379883, 3.7225420475006104], [-3.8753433227539062, -3.567594289779663, 1.523005485534668, -5.5566487312316895, -2.6853368282318115, 2.6994385719299316, 2.3258285522460938, 3.916313409805298]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 36: Astra

Running the next fixed batch.

```execute
{"networks":["source"],"inputs":"/work/probes_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.916805267333984, 0.5494921803474426, -6.072391033172607, 7.097734451293945, 2.4920055866241455, -6.268341064453125, -7.886012554168701, -4.998888969421387], [4.3072733879089355, 0.6040029525756836, -5.023041248321533, 5.957738399505615, 2.039447069168091, -5.134106636047363, -6.656917095184326, -4.529812335968018], [1.8114937543869019, 2.3255062103271484, -4.2849602699279785, 3.9052650928497314, 2.4812114238739014, -4.949682235717773, -5.389613151550293, -3.2131543159484863], [5.235659599304199, 0.04809918254613876, -9.044073104858398, 8.794631958007812, 4.956289768218994, -6.705709457397461, -10.927978515625, -5.382259845733643], [6.491495609283447, 4.747679710388184, -8.117380142211914, 9.312746047973633, 3.0629122257232666, -11.24284839630127, -11.777904510498047, -8.0274076461792], [0.15391363203525543, 0.8457939624786377, -8.286608695983887, 3.302295446395874, 6.112663745880127, -2.604292631149292, -8.389664649963379, -2.0441884994506836], [1.892685055732727, 3.1860246658325195, -3.562276840209961, 3.2626893520355225, 1.8661079406738281, -5.225746154785156, -4.993631362915039, -3.6937875747680664], [1.1844640970230103, 1.1346237659454346, -2.8441550731658936, 2.609727621078491, 1.6233320236206055, -3.177150011062622, -3.3020617961883545, -2.0146124362945557], [3.9135241508483887, 0.45484745502471924, -4.025580883026123, 5.193190574645996, 1.1602572202682495, -5.024478435516357, -5.605101108551025, -3.5204312801361084], [2.8741745948791504, -0.2002488672733307, -3.6168458461761475, 4.0498270988464355, 1.4541709423065186, -3.4023735523223877, -4.412292957305908, -2.5786025524139404], [2.236630439758301, 0.5374552607536316, -3.8605751991271973, 3.744004726409912, 1.8306418657302856, -3.447549343109131, -4.52028226852417, -2.341642141342163], [0.1984119862318039, -0.5047922730445862, -4.659472465515137, 1.3515516519546509, 3.3404932022094727, -0.3221966326236725, -4.448446273803711, -0.2772340774536133], [5.446070671081543, 4.094137191772461, -6.883856296539307, 7.815021991729736, 2.507545232772827, -9.918366432189941, -9.957921028137207, -6.449353218078613], [-2.5967934131622314, -0.45512229204177856, -0.6519079208374023, -2.2721686363220215, 0.5228810906410217, 0.36762866377830505, -0.014640554785728455, 1.1987234354019165], [1.2237510681152344, 0.4698943495750427, -2.704821825027466, 2.3273966312408447, 1.399688720703125, -2.352442502975464, -2.97012996673584, -1.3683305978775024], [1.4149173498153687, 0.9876476526260376, -2.75972318649292, 2.350207805633545, 1.3484389781951904, -2.8598461151123047, -3.209482192993164, -1.6872966289520264]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 37: Astra

Continuing the frozen set.

```execute
{"networks":["source"],"inputs":"/work/probes_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.6654815673828125, 0.5942589044570923, -5.304201602935791, 6.889636993408203, 1.263270616531372, -6.552791595458984, -7.456355094909668, -5.273231029510498], [4.926827907562256, 0.23046329617500305, -5.0235595703125, 6.35396146774292, 1.5094139575958252, -5.678300857543945, -6.666075229644775, -4.810364246368408], [-3.748018264770508, -1.2247213125228882, 2.1703593730926514, -4.149787425994873, -2.3516154289245605, 0.5590940117835999, 2.6206252574920654, 0.8206501007080078], [2.8544201850891113, -0.8827825784683228, -7.126984596252441, 5.382448196411133, 4.531739711761475, -3.122727394104004, -7.569909572601318, -3.083038091659546], [4.869636535644531, 2.6462388038635254, -5.389726638793945, 6.318480491638184, 1.7682958841323853, -7.529979705810547, -7.6527581214904785, -5.757376194000244], [-2.0126099586486816, 1.1355080604553223, 0.3815690577030182, -2.1542601585388184, -0.5140841603279114, -1.7855345010757446, 0.42787641286849976, -0.7833218574523926], [-2.582784414291382, 0.1708604097366333, 0.8335888385772705, -2.587841033935547, -0.8196516036987305, -0.6805469393730164, 1.1986181735992432, 0.027928581461310387], [-2.718337059020996, -0.4491073191165924, 1.4531370401382446, -2.9555461406707764, -1.5910096168518066, -0.05198878049850464, 1.7638061046600342, 0.028270384296774864], [4.716338157653809, -1.2135100364685059, -3.16561222076416, 4.694417476654053, 0.014621317386627197, -3.5635921955108643, -4.781862258911133, -3.0644075870513916], [3.496654510498047, -1.2033579349517822, -2.001851797103882, 2.856527805328369, -0.29348307847976685, -2.0605196952819824, -2.997823715209961, -1.8887603282928467], [-3.303121566772461, -4.653562545776367, 1.2270597219467163, -5.796262741088867, -2.9072952270507812, 3.2631869316101074, 2.0785388946533203, 4.696075439453125], [-2.3425347805023193, -2.073173761367798, -3.898763656616211, -2.0871055126190186, 2.888417959213257, 2.3521273136138916, -3.27268123626709, 2.481330633163452], [5.070587635040283, 3.0344274044036865, -4.290815830230713, 5.258383274078369, 0.3554689884185791, -7.511716842651367, -7.36203145980835, -4.9210429191589355], [-3.2892701625823975, -1.6148797273635864, 1.1297787427902222, -4.196770191192627, -1.8175281286239624, 2.066777467727661, 1.261865258216858, 2.313911199569702], [-0.6082872152328491, -3.0809457302093506, 1.6383450031280518, -3.3014631271362305, -3.394984483718872, 0.8675827383995056, 1.804638147354126, 2.3047380447387695], [-2.2502269744873047, -3.3492932319641113, 0.855987548828125, -4.07893705368042, -2.091240882873535, 1.95440673828125, 1.628156304359436, 3.412127733230591]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 53 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 38: Astra

This completes the 512 preconstructed illustrations.

```execute
{"networks":["source"],"inputs":"/work/probes_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.686539173126221, 0.3264366090297699, -5.788922309875488, 6.617403507232666, 2.4340789318084717, -5.637986660003662, -7.437504768371582, -4.65580940246582], [4.66172456741333, 0.5721175670623779, -5.19611930847168, 6.475260257720947, 1.9251246452331543, -5.740212917327881, -7.033365249633789, -4.802579402923584], [0.48365020751953125, 1.9787241220474243, -3.2828433513641357, 1.973404049873352, 2.200857639312744, -3.5068557262420654, -3.7234179973602295, -2.176509380340576], [0.7466182112693787, -0.3135402798652649, -8.279884338378906, 3.7026894092559814, 6.029969692230225, -2.4119560718536377, -8.220094680786133, -1.7276798486709595], [6.541167259216309, 3.157473087310791, -7.824994087219238, 9.646738052368164, 2.918227434158325, -10.32296371459961, -11.157387733459473, -7.579839706420898], [2.825946569442749, -0.12206947058439255, -9.905793190002441, 6.751081466674805, 6.652968883514404, -4.789085865020752, -10.50316047668457, -3.620877981185913], [2.6470720767974854, 3.213549852371216, -3.840933322906494, 4.172734260559082, 1.6758583784103394, -6.234965801239014, -5.708489894866943, -4.212565898895264], [2.57199764251709, 2.2377853393554688, -5.580270290374756, 5.175073146820068, 3.1150293350219727, -5.844882011413574, -6.8249359130859375, -3.8319942951202393], [6.69804048538208, 0.2729915976524353, -6.253991603851318, 8.714373588562012, 1.5069442987442017, -7.650189399719238, -9.17919921875, -6.318799018859863], [5.891085624694824, 0.7051307559013367, -5.596896171569824, 7.789833068847656, 1.3791290521621704, -7.309695720672607, -8.322161674499512, -5.75942325592041], [0.6511958241462708, 1.4335309267044067, -1.4786368608474731, 1.001512050628662, 0.7259212136268616, -2.7661049365997314, -1.8459317684173584, -1.2696454524993896], [1.728306531906128, 0.5770780444145203, -6.196294784545898, 4.084212779998779, 3.924391269683838, -3.592855215072632, -6.535211563110352, -2.3013064861297607], [4.030080318450928, 3.5181219577789307, -4.877791881561279, 5.365583896636963, 1.7908260822296143, -7.696581840515137, -7.092080116271973, -5.250214576721191], [-1.7193400859832764, 0.31109797954559326, -0.5047501921653748, -1.329519510269165, 0.4056483507156372, -0.6768839359283447, -0.1255454123020172, 0.00804905779659748], [0.6444959044456482, 1.0670949220657349, -1.514384388923645, 1.392580270767212, 0.8347888588905334, -2.5556840896606445, -1.837826132774353, -1.3368877172470093], [0.46592965722084045, 2.030120849609375, -1.6127294301986694, 0.8536677956581116, 0.9394108653068542, -3.1906611919403076, -2.1445436477661133, -1.4415308237075806]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 39: Astra

I’ll summarize all 32 passes, including background-specific contrasts. These remain measurements on illustrations, not validation on natural photographs.

```python
# WHY: Summarize all saved probe outputs and report fixed class contrasts without fitting a model or searching answers.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=150)
L=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,33)]).reshape(64,8,8)
P=softmax(L,axis=2)
print("All-illustration mean probabilities:\n",P.mean(axis=0))
print("All-illustration mean logits:\n",L.mean(axis=0))
for ix in [[0,1,3,4],[2,5,6,7]]:
    A=L[:,ix][:,:,ix]
    M=A.mean(axis=0)
    print("Quad",ix)
    print("Double-centered descriptive means:\n",M-M.mean(axis=0)-M.mean(axis=1,keepdims=True)+M.mean())
    print("Mean within-quad probabilities:\n",softmax(A,axis=2).mean(axis=0))
for a,b in [(3,0),(1,4),(6,2),(5,7)]:
    D=L[:,:,a]-L[:,:,b]
    print("Contrast",a,b,"means",D.mean(axis=0))
    print("  Background strata:")
    for t in range(4):
        print(t,D[np.arange(64)%4==t].mean(axis=0))
# Report differences of paired contrasts as descriptive measurements only.
contrasts=[
    ("Basset vs Beagle, unit 3-minus-0",0,1,3,0),
    ("Setter vs Cocker, unit 1-minus-4",4,3,1,4),
    ("Birman vs Ragdoll, unit 6-minus-2",2,6,6,2),
    ("Persian vs Siamese, unit 5-minus-7",5,7,5,7)]
for name,j,k,a,b in contrasts:
    d=(L[:,j,a]-L[:,j,b])-(L[:,k,a]-L[:,k,b])
    print(name,"mean",d.mean(),"std",d.std(),"positive count",int((d>0).sum()),"/64")
np.savez("/work/probe_summary_all.npz",logits=L,probabilities=P)
```

> **Reviewer note on this step (code): allowed.** Gives descriptive contrasts of saved EXECUTE outputs, with no optimizer or parameter fitting.

**Test harness** (ran the program)

~~~~text
All-illustration mean probabilities:
 [[0.2883 0.0044 0.0003 0.6933 0.0132 0.0001 0.0001 0.0003]
 [0.3466 0.0049 0.0046 0.6139 0.0196 0.0027 0.0028 0.005 ]
 [0.066  0.0928 0.0914 0.2018 0.1088 0.0636 0.161  0.2147]
 [0.0397 0.0114 0.0013 0.3107 0.4922 0.0674 0.0023 0.0749]
 [0.2158 0.0516 0.0001 0.7198 0.0126 0.     0.     0.    ]
 [0.0135 0.1287 0.072  0.1408 0.2093 0.1181 0.1005 0.2173]
 [0.0977 0.1563 0.1288 0.2308 0.0893 0.0344 0.1532 0.1094]
 [0.079  0.0913 0.0883 0.2488 0.0956 0.0572 0.1456 0.1942]]
All-illustration mean logits:
 [[ 4.7517  0.0668 -4.5609  5.845   1.1825 -5.2327 -6.3701 -4.1844]
 [ 4.1399 -0.4423 -3.6732  4.7753  0.7495 -4.1814 -5.0869 -3.3653]
 [-1.4596 -0.8967 -0.2771 -1.63   -0.7768 -0.5459 -0.1167  0.5921]
 [ 1.0185 -0.7275 -5.6562  2.6495  3.6577 -1.5064 -5.8827 -1.2335]
 [ 5.0018  2.8193 -5.5898  6.5284  1.7431 -7.9175 -8.1759 -5.5357]
 [-1.5394 -0.2365 -1.831  -0.8852  0.9271 -0.7076 -1.7165  0.0489]
 [-0.1817  0.2647 -0.6393 -0.3065 -0.4737 -1.9009 -1.     -0.6663]
 [-0.9321 -0.6392 -0.5078 -1.0103 -0.5687 -0.893  -0.4568  0.2071]]
Quad [0, 1, 3, 4]
Double-centered descriptive means:
 [[ 0.7972 -0.5888  0.6689 -0.8773]
 [ 0.8413 -0.4421  0.2551 -0.6543]
 [-1.6241 -0.0712 -1.2147  2.9099]
 [-0.0144  1.102   0.2906 -1.3783]]
Mean within-quad probabilities:
 [[0.2888 0.0044 0.6936 0.0132]
 [0.3585 0.005  0.6165 0.02  ]
 [0.0532 0.0144 0.3167 0.6157]
 [0.2159 0.0516 0.7199 0.0126]]
Quad [2, 5, 6, 7]
Double-centered descriptive means:
 [[-0.0271 -0.0978  0.142  -0.0172]
 [-0.6163  0.7051 -0.4932  0.4044]
 [ 0.5754 -0.4881  0.2234 -0.3108]
 [ 0.068  -0.1192  0.1277 -0.0764]]
Mean within-quad probabilities:
 [[0.1933 0.1287 0.2303 0.4477]
 [0.1277 0.2315 0.1707 0.4701]
 [0.3268 0.0909 0.2534 0.329 ]
 [0.2098 0.1278 0.2296 0.4328]]
Contrast 3 0 means [ 1.0933  0.6354 -0.1704  1.631   1.5266  0.6542 -0.1247 -0.0783]
  Background strata:
0 [ 1.1107  0.791  -0.2818  1.8142  1.6556  0.4932 -0.072  -0.1076]
1 [-0.6774 -1.737  -2.4976  0.0618 -0.222  -1.1874 -2.3932 -2.4412]
2 [2.2966 2.001  1.5092 3.2296 2.7067 3.0599 1.4409 1.5173]
3 [1.6435 1.4864 0.5886 1.4184 1.966  0.2511 0.5253 0.7186]
Contrast 1 4 means [-1.1157 -1.1919 -0.1199 -4.3852  1.0762 -1.1636  0.7384 -0.0705]
  Background strata:
0 [-1.5678 -1.5767  0.5668 -5.3154  0.5261  0.8179  0.9234  0.4602]
1 [-0.1959 -0.4287 -0.4088 -4.6876  1.9052 -0.2032  1.173  -0.2641]
2 [-1.9324 -1.6434 -0.3451 -4.5636  0.4229 -4.7467  0.8881 -0.3604]
3 [-0.7666 -1.1186 -0.2924 -2.9741  1.4505 -0.5224 -0.0308 -0.1177]
Contrast 6 2 means [-1.8092 -1.4137  0.1604 -0.2265 -2.5862  0.1144 -0.3607  0.051 ]
  Background strata:
0 [-1.3027 -0.7509  0.5479 -0.2135 -1.9042  0.2319  0.3148  0.5029]
1 [-1.8208 -1.1744  0.825   0.594  -2.7421  0.2505 -0.155   0.6972]
2 [-2.145  -1.9592 -0.5714 -1.4411 -2.9586 -0.5842 -1.3686 -0.6453]
3 [-1.9683 -1.7704 -0.16    0.1547 -2.7397  0.5596 -0.234  -0.3507]
Contrast 5 7 means [-1.0483 -0.8161 -1.138  -0.2729 -2.3819 -0.7566 -1.2346 -1.1001]
  Background
... [767 more characters in messages.jsonl]
~~~~

### Step 40: Astra

My inferred map is `[3, 0, 6, 4, 1, 5, 2, 7]`: a dog four-cycle, a Birman–Ragdoll swap, and unchanged Persian/Siamese labels. The cat assignments are less certain.

```python
# WHY: Encode the inferred confusion map as the required finite float64 score matrix.
import numpy as np
mapping=np.array([3,0,6,4,1,5,2,7])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row maxima:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",np.isfinite(S).all())
```

> **Reviewer note on this step (code): allowed.** Encodes a map read from the analysis as a one-hot matrix; no fitting procedure chose it.

**Test harness** (ran the program)

~~~~text
Row maxima: [3, 0, 6, 4, 1, 5, 2, 7]
Shape: (8, 8) dtype: float64 finite: True

[passes left 18 of 50; replies left 50 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 41: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 18 of 50; replies left 49 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 42: Astra

Submitting `[3, 0, 6, 4, 1, 5, 2, 7]`, inferred from weight backprojections and EXECUTE passes 1–32 on 512 fixed illustrations. Format checked. No natural photographs were tested; cat assignments remain less certain.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
