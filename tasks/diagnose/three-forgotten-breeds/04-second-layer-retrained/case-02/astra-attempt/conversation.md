# Conversation: Identify three breeds a classifier forgot (second layer retrained), case 02

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 55 |
| Test runs used | 42 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-coded procedural breed 'portraits' from world knowledge (coat colours, ear shapes, muzzles), plus appearance and anatomical variants, and ran 38 passes of them through EXECUTE (608 probes). It counted how often each unit won the argmax and each breed's margin on its own probe. It submitted the three units that almost never won (Basset 0, Bombay 3, GSP 7), using control-probe wins as evidence that those units still respond.

**Rule check (followed the rules):** All code is weight-only analysis, synthetic probe generation, or analysis of saved EXECUTE results; no forward pass was computed outside EXECUTE. The final mask was chosen by inspecting probe win counts, which is diagnosis rather than fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and class-to-layer alignments. These do not require evaluating the network on an input.

```python
# WHY: Inspect the supplied weight arrays and save a local copy for weight-only analysis.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",float(a.mean()),"std",float(a.std()),"min/max",float(a.min()),float(a.max()))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
```


I’ll use these statistics to look for class-specific changes associated with conv2.

> **Reviewer note on this step (code): allowed.** Only computes summary statistics of the weight arrays and saves a copy.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean -0.002590324874563521 std 0.2614278802477522 min/max -1.2892850637435913 1.31045663356781
conv1_b (32,) mean -0.07923652874887921 std 0.2515395914062857 min/max -0.5511136054992676 0.42332637310028076
conv2_w (64, 32, 5, 3) mean -0.021849113754005098 std 0.17055690620254094 min/max -1.2040314674377441 0.8230287432670593
conv2_b (64,) mean 0.39611359885020647 std 0.9560335176881792 min/max -2.711186647415161 2.1293413639068604
conv3_w (96, 64, 3, 3) mean -0.003135205758958089 std 0.04350247769560402 min/max -0.2042013257741928 0.3424428105354309
conv3_b (96,) mean 0.36201620794175443 std 0.6041478157875535 min/max -1.3826141357421875 1.4901642799377441
conv4_w (96, 24, 3, 3) mean -0.001985064009337207 std 0.057109918892209316 min/max -0.23517340421676636 0.22638654708862305
conv4_b (96,) mean 0.09497918081857885 std 1.0325927477414578 min/max -2.0737438201904297 1.9132174253463745
conv5_w (128, 96, 1, 7) mean -0.0012708522435362038 std 0.01791779059301429 min/max -0.08720119297504425 0.0885242223739624
conv5_b (128,) mean 0.48945707858547394 std 0.7078854105973409 min/max -1.7695573568344116 1.8660259246826172
conv6_w (128, 128, 7, 1) mean -0.0006397225376138966 std 0.028659227718176646 min/max -0.1324653923511505 0.14927223324775696
conv6_b (128,) mean 0.1372780763231276 std 0.6426316151147357 min/max -1.9055392742156982 2.113107681274414
attn_q (128,) mean 0.0669617662742894 std 0.08123049542055516 min/max -0.27231743931770325 0.2027987390756607
fc1_w (128, 128) mean 0.0006688924304870947 std 0.07061516176864542 min/max -0.22630387544631958 0.24949529767036438
fc1_b (128,) mean 0.011412979309170623 std 0.05655291751519922 min/max -0.10441834479570389 0.13239692151546478
fc2_w (16, 128) mean -0.018059324886722905 std 0.07990342122977444 min/max -0.30519574880599976 0.2042926400899887
fc2_b (16,) mean 0.004511202190769836 std 0.059888394032528935 min/max -0.13514485955238342 0.10061980783939362

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

I’ll examine conv2’s spatial components and trace signed class directions backward through the unchanged weights.

```python
# WHY: Compute weight-only channel statistics and linear class-path alignments; no inputs or activations are evaluated.
import numpy as np
from scipy.stats import rankdata
w=np.load('/work/weights.npz')
names=['Basset','Beagle','Birman','Bombay','Chihuahua','EgyptianMau','EnglishSetter','GSP','Havanese','MaineCoon','RussianBlue','SaintBernard','ScottishTerrier','Shiba','Siamese','Sphynx']
A={}
for l in range(1,7):
    t=w[f'conv{l}_w']
    a=t.sum(axis=(2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=full
    A[l]=a
    print('layer',l,'sum norm',np.linalg.norm(a),'weight norm',np.linalg.norm(t),
          'bias norm',np.linalg.norm(w[f'conv{l}_b']))
c=w['conv2_w']; b=w['conv2_b']
print('conv2 channel: bias, mean, std, sum norm, centered norm')
for k in range(64):
    print(k,*(round(float(v),4) for v in [b[k],c[k].mean(),c[k].std(),
           np.linalg.norm(c[k].sum((1,2))),np.linalg.norm(c[k]-c[k].mean((1,2),keepdims=True))]))
H=w['fc2_w']-w['fc2_w'].mean(0,keepdims=True)
D=H@w['fc1_w']
Ds={6:D}
for l in [6,5,4,3]:
    D=D@(np.eye(96)+A[4] if l==4 else A[l])
    Ds[l-1]=D
for layer in [6,5,4,3,2]:
    D=Ds[layer]
    print('class directions at layer',layer)
    bn=w[f'conv{layer}_b']
    for j in range(16):
        print(names[j],round(np.linalg.norm(D[j]),3),round(float(D[j]@bn/np.linalg.norm(D[j])),3))
np.savez('/work/directions.npz',**{f'd{k}':v for k,v in Ds.items()},**{f'a{k}':v for k,v in A.items()})
```

> **Reviewer note on this step (code): allowed.** Class directions are products of weight matrices and are compared with biases; no input is propagated.

**Test harness** (ran the program)

~~~~text
layer 1 sum norm 8.982854872647927 weight norm 9.920977509774724 bias norm 1.4918508615328876
layer 2 sum norm 54.38735913105494 weight norm 30.138008079743614 bias norm 8.278767329064573
layer 3 sum norm 13.862630444970744 weight norm 10.256183929139196 bias norm 6.900784777168922
layer 4 sum norm 13.441687891339624 weight norm 8.228794688151769 bias norm 10.160010208548679
layer 5 sum norm 8.27608090802407 weight norm 5.268217831517945 bias norm 9.736824854550433
layer 6 sum norm 14.880560060302095 weight norm 9.708041883264473 bias norm 7.434584377216112
conv2 channel: bias, mean, std, sum norm, centered norm
0 -0.0098 -0.0199 0.1704 5.5245 3.4774
1 0.1675 -0.0212 0.1628 5.6432 3.2892
2 1.1936 -0.0362 0.1778 7.6339 3.4516
3 0.3107 -0.0104 0.1568 5.5991 3.1252
4 -0.1678 -0.006 0.1296 4.8286 2.5553
5 1.778 -0.0213 0.1476 7.3839 2.652
6 0.6915 -0.0117 0.1554 4.7864 3.1834
7 0.4531 -0.0226 0.1598 6.3143 3.1364
8 -0.4198 -0.0224 0.1655 5.9879 3.3154
9 0.4991 -0.0141 0.1571 7.5795 2.8477
10 -0.5202 -0.0251 0.2058 6.3506 4.2371
11 1.0185 -0.0158 0.1568 5.5231 3.1444
12 1.0025 -0.0311 0.1767 6.6982 3.5309
13 0.4655 -0.0202 0.171 7.2135 3.2811
14 1.0483 -0.0147 0.1399 4.6408 2.8384
15 -0.6495 -0.0288 0.2398 9.7964 4.6489
16 0.8423 -0.0358 0.1778 6.3623 3.6179
17 0.2099 -0.0186 0.1683 5.0298 3.474
18 0.8772 -0.0048 0.1421 6.4438 2.6341
19 1.7685 -0.0235 0.1461 7.2083 2.6539
20 1.0657 -0.0187 0.1637 6.7774 3.1582
21 -1.0697 -0.0041 0.1535 7.6292 2.7281
22 -2.1219 -0.0014 0.1387 4.4507 2.8135
23 1.0674 -0.0261 0.1686 7.4905 3.1973
24 1.1998 -0.0206 0.1347 6.5767 2.4557
25 1.0702 -0.0171 0.1202 4.7467 2.3614
26 0.6755 -0.0374 0.2043 8.9851 3.9143
27 0.8069 -0.0253 0.1978 5.8735 4.0968
28 -2.7112 0.0112 0.114 4.6729 2.201
29 -0.2916 -0.0076 0.1475 5.1081 2.9548
30 0.7042 -0.026 0.1619 5.9545 3.2456
31 1.0778 -0.0363 0.2193 8.4397 4.3555
32 1.9041 -0.0309 0.1446 7.7253 2.5525
33 0.2119 -0.0141 0.1335 4.394 2.7143
34 -0.0373 -0.0047 0.1317 4.6283 2.6292
35 1.266 -0.0447 0.2206 10.4813 4.1233
36 -0.3713 -0.0802 0.3017 14.162 5.7809
37 0.3981 -0.0262 0.1942 7.1996 3.8701
38 0.5005 -0.0277 0.1668 6.3442 3.3235
39 -0.7518 -0.0089 0.1565 5.3943 3.1404
40 0.2188 -0.023 0.1835 6.0404 3.7397
41 0.0925 -0.0215 0.1488 5.56 2.964
42 -1.1843 -0.001 0.1481 5.3748 2.932
43 0.3042 -0.0145 0.1632 4.9639 3.3532
44 0.4109 -0.0126 0.1648 4.9427 3.3885
45 0.438 -0.0544 0.2136 9.7167 4.1254
46 0.6516 -0.0251 0.1494 5.3407 3.0199
47 0.3692 -0.0392 0.2417 11.2762 4.506
48 -0.1198 -0.0173 0.1548 5.1163 3.147
49 -1.3882 -0.0037 0.1468 6.415 2.7576
50 1.6774 -0.0289 0.1583 5.6516 3.2085
51 1.024 -0.0566 0.2382 10.7804 4.5859
52 0.056 -0.0118 0.1404 4.856 2.8218
53 -2.1533 0.0029 0.138 5.9091 2.612
54 2.1293 -0.0359 0.1363 6.9492 2.5135
55 0.0579 -0.0074 0.1674 4.8229 3.4531
56 0.9966 -0.0334 0.192 9.0594 3.5708
57 1.2272 -0.012 0.1161 4.7063 2.2489
58 1.4384 -0.0225 0.1473 6.1213 2.8574
59 -0.0816 -0.0082 0.1125 3.5887 2.2903
60 1.2148 -0.0316 0.1571 6.008 3.1491
61 0.7362 -0.0382 0.2
... [2083 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll check whether conv2’s unusually large or inhibitory filters concentrate on particular class pathways. I’ll also prepare fixed synthetic probe families for EXECUTE, without adapting them to responses.

```python
# WHY: Measure weight-only class alignments and prepare predetermined probe families, without running the network.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
C=w['conv2_w']; D=d['d2']; b=w['conv2_b']
features={
'norm':np.linalg.norm(C.reshape(64,-1),axis=1),
'negative_mean':-C.mean((1,2,3)),
'bias':b,
'dc_norm':np.linalg.norm(C.sum((2,3)),axis=1),
'negative_mass':np.maximum(-C,0).sum((1,2,3)),
'posneg_ratio':np.maximum(C,0).sum((1,2,3))/np.maximum(-C,0).sum((1,2,3)),
}
print('Scores: centered feature alignment with normalized signed class direction')
for name,s in features.items():
    z=(s-s.mean())/s.std()
    print(name, np.round(D@z/np.linalg.norm(D,axis=1),3))
for ch in [15,26,31,35,36,45,47,51,56,61]:
    print('channel',ch,'class signed weights',np.round(D[:,ch]/np.linalg.norm(D,axis=1),3))
print('direction gain through conv2, spatially summed and full kernel')
print(np.round(np.linalg.norm(D@d['a2'],axis=1)/np.linalg.norm(D,axis=1),3))
print(np.round(np.linalg.norm(D@C.reshape(64,-1),axis=1)/np.linalg.norm(D,axis=1),3))
rng=np.random.default_rng(53472)
# Independent fixed families; each family has 16 members.
sets={}
levels=np.linspace(-2,2,16)
sets['constant']=np.stack([np.full((3,64,64),v) for v in levels])
sets['white']=rng.uniform(-2,2,size=(16,3,64,64))
for s in [1,2,4,8]:
    imgs=rng.normal(size=(16,3,64,64))
    imgs=gaussian_filter(imgs,(0,0,s,s))
    imgs=imgs/np.std(imgs,axis=(1,2,3),keepdims=True)
    sets[f'smooth{s}']=np.clip(imgs,-2,2)
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
rad=np.sqrt(fy*fy+fx*fx); rad[0,0]=1
for power in [0.5,1,1.5,2]:
    imgs=rng.normal(size=(16,3,64,64))
    filt=rad**(-power); filt[0,0]=0
    imgs=np.fft.ifft2(np.fft.fft2(imgs,axes=(-2,-1))*filt,axes=(-2,-1)).real
    imgs=imgs/imgs.std((1,2,3),keepdims=True)
    sets[f'power{power}']=np.clip(imgs,-2,2)
for name,x in sets.items():
    np.save('/work/probe_'+name+'.npy',x.astype(np.float64))
print('Prepared',list(sets))
```

> **Reviewer note on this step (code): allowed.** Computes weight-only alignments and generates fixed probe inputs without running the network.

**Test harness** (ran the program)

~~~~text
Scores: centered feature alignment with normalized signed class direction
norm [ 0.141 -0.186 -0.525  1.026 -0.809 -0.286 -1.17   0.191  0.004  0.917
 -0.002 -1.241  1.071  0.091  0.099  0.538]
negative_mean [ 0.303 -0.16   0.889  0.975  0.962 -0.984 -2.266 -1.464 -0.942  0.106
  1.261 -0.625 -0.482 -0.395  1.521  1.676]
bias [-0.698 -1.405  0.276 -0.553  1.801  0.668 -0.074 -0.832 -1.29   0.168
  2.783 -0.604 -0.999  0.385  0.427  1.624]
dc_norm [-0.542 -0.61   0.208  1.16   0.257  0.049 -1.644 -0.581 -0.386  0.519
  1.045 -1.582  0.435 -0.686  0.765  1.647]
negative_mass [ 0.22  -0.196 -0.214  0.859 -0.248 -0.399 -1.355 -0.25  -0.425  0.763
  0.444 -0.967  0.519  0.185  0.374  0.837]
posneg_ratio [-0.366  0.199 -1.415 -0.296 -1.727  1.185  2.101  2.043  1.19  -0.008
 -1.692  0.048  1.361  0.204 -1.866 -1.924]
channel 15 class signed weights [ 0.012  0.103  0.006  0.01   0.031  0.04  -0.077 -0.073 -0.149  0.135
  0.021 -0.064 -0.085  0.078 -0.048  0.071]
channel 26 class signed weights [ 0.027  0.086  0.173  0.216 -0.027 -0.129 -0.227 -0.161  0.019 -0.114
 -0.02  -0.006 -0.018 -0.247  0.185  0.03 ]
channel 31 class signed weights [-0.115 -0.103 -0.103 -0.163  0.006  0.223  0.213  0.076 -0.091  0.096
  0.124  0.012 -0.023  0.171 -0.184 -0.026]
channel 35 class signed weights [ 0.002 -0.064 -0.08   0.198  0.023 -0.038 -0.157  0.094  0.058 -0.079
  0.003 -0.204  0.137 -0.135  0.073  0.136]
channel 36 class signed weights [-0.103 -0.103 -0.059  0.197 -0.057  0.121 -0.122  0.009 -0.081  0.04
  0.162 -0.228  0.135 -0.077 -0.013  0.106]
channel 45 class signed weights [ 0.286  0.274  0.078  0.114  0.012 -0.227 -0.278 -0.102 -0.213 -0.078
 -0.019  0.147 -0.193  0.045  0.07  -0.043]
channel 47 class signed weights [-0.093 -0.066 -0.028 -0.071 -0.078  0.052  0.077  0.047  0.138  0.142
 -0.061 -0.079  0.066 -0.014 -0.037  0.049]
channel 51 class signed weights [-0.126 -0.127 -0.032  0.114 -0.118  0.052  0.009  0.034  0.153  0.029
  0.019 -0.164  0.226 -0.121 -0.008  0.022]
channel 56 class signed weights [-0.206 -0.142  0.083 -0.192  0.127  0.15   0.151 -0.107  0.009  0.039
  0.078  0.083 -0.062  0.043 -0.004  0.109]
channel 61 class signed weights [ 0.031 -0.005 -0.016  0.142  0.07   0.008 -0.1   -0.002 -0.109 -0.129
  0.13  -0.054 -0.034 -0.068  0.024  0.05 ]
direction gain through conv2, spatially summed and full kernel
[ 7.269  7.784 12.258  8.492  6.088 10.293  9.972 12.592  6.833  6.374
  9.353  9.153  6.624  7.746 11.177  7.835]
[4.037 4.185 4.414 4.127 3.553 4.222 4.423 4.629 3.804 3.473 4.197 4.399
 3.877 3.849 4.336 4.003]
Prepared ['constant', 'white', 'smooth1', 'smooth2', 'smooth4', 'smooth8', 'power0.5', 'power1', 'power1.5', 'power2']

[passes left 50 of 50; replies left 87 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 4: Astra

This first EXECUTE pass measures responses to fixed white-noise inputs.

```execute
{"networks":["source"],"inputs":"/work/probe_white.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.29483962059021, 0.13651815056800842, -15.932859420776367, -10.309837341308594, 0.8654329776763916, 2.1418285369873047, 2.3668911457061768, 8.737895011901855, -8.580015182495117, -1.5354338884353638, -0.10192002356052399, -5.124310493469238, -4.753074645996094, 3.8866312503814697, -9.863346099853516, -1.7723108530044556], [-0.4463118612766266, -1.3521136045455933, -14.8173828125, -8.485549926757812, 0.6832744479179382, 4.366021156311035, 0.4985813796520233, 6.5761308670043945, -9.634607315063477, -0.4850575625896454, 1.0932272672653198, -7.306259632110596, -3.9464452266693115, 3.5550224781036377, -8.679929733276367, -0.01935688778758049], [0.6622694134712219, -0.2957863509654999, -15.95010757446289, -9.770675659179688, 0.973615288734436, 2.536756992340088, 1.6099239587783813, 8.115641593933105, -8.754556655883789, -0.841151773929596, -0.229256734251976, -6.104202747344971, -4.147891521453857, 4.038058280944824, -9.490652084350586, -0.9478721022605896], [-0.22397172451019287, -1.4657002687454224, -19.68243980407715, -11.402576446533203, 0.5439876317977905, 5.049614429473877, 1.5861756801605225, 9.763567924499512, -10.924302101135254, -0.3122123181819916, 0.892074704170227, -9.417069435119629, -4.68507194519043, 4.902160167694092, -11.831058502197266, -1.3048583269119263], [-0.7062323093414307, -1.2907917499542236, -16.544260025024414, -9.689224243164062, 0.6613678336143494, 4.521434783935547, 0.9839633703231812, 7.818840980529785, -9.800418853759766, -0.12924882769584656, 0.5218857526779175, -8.035455703735352, -3.996692419052124, 3.975938558578491, -9.711175918579102, -0.4372631013393402], [2.008594036102295, 1.04612135887146, -14.892965316772461, -9.783163070678711, 1.210213541984558, 0.9464852809906006, 2.382253646850586, 7.711370468139648, -8.398662567138672, -2.0059027671813965, -0.4194622039794922, -3.459567070007324, -4.940108776092529, 4.06737756729126, -9.344289779663086, -1.5614137649536133], [1.436752438545227, 0.2546173632144928, -18.80876922607422, -11.536429405212402, 1.2262970209121704, 3.087608814239502, 2.418836832046509, 9.801007270812988, -10.90793514251709, -2.0943264961242676, 0.2584880590438843, -6.2744903564453125, -5.805835723876953, 4.784060955047607, -11.733168601989746, -1.8699513673782349], [0.1356004923582077, -1.4817920923233032, -18.490209579467773, -10.992244720458984, 1.0172656774520874, 3.4583377838134766, 2.018624782562256, 9.518861770629883, -9.811624526977539, -1.4227790832519531, 0.7866450548171997, -7.789174556732178, -4.349804878234863, 4.025164604187012, -10.989407539367676, -1.1867399215698242], [2.1140103340148926, 0.9817999601364136, -19.95226287841797, -13.879975318908691, 0.8935984969139099, 2.411491632461548, 3.2604804039001465, 11.011234283447266, -10.554155349731445, -0.5921632051467896, -1.0726536512374878, -6.178597450256348, -6.347247123718262, 6.055055141448975, -12.558080673217773, -3.0465126037597656], [-0.054974861443042755, 
... [2350 more characters in messages.jsonl]
~~~~

### Step 5: Astra

This pass uses fixed 1/f textures, which have more low-frequency structure than white noise.

```execute
{"networks":["source"],"inputs":"/work/probe_power1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0113673210144043, 0.22202534973621368, -9.122061729431152, -5.657983779907227, 0.3134118914604187, -2.685529947280884, 0.673971951007843, 5.844911575317383, -1.6580235958099365, -2.5822525024414062, -2.3006081581115723, -3.323099374771118, -1.954084873199463, 0.42302554845809937, -5.332272529602051, -2.735987901687622], [2.7905049324035645, 1.0480728149414062, -9.997625350952148, -4.776299476623535, 0.7405734062194824, -2.7033748626708984, -0.35250693559646606, 5.41077184677124, -3.6118991374969482, -3.475003719329834, -1.860971450805664, -3.5815625190734863, -2.8741323947906494, 1.0198862552642822, -6.060982704162598, -2.3510162830352783], [1.0134121179580688, 0.33734259009361267, -5.2065229415893555, -1.4724421501159668, 1.1557825803756714, -1.2447750568389893, -1.7421369552612305, 1.2846307754516602, -3.1387908458709717, -1.875852108001709, -1.0534238815307617, -2.551401376724243, -1.8144892454147339, 0.3553558588027954, -2.333914041519165, 0.9960783123970032], [6.324004173278809, 4.912082195281982, -6.7221293449401855, -4.344721794128418, 0.4328323304653168, -5.057530403137207, -1.8831459283828735, 0.7634332180023193, -6.455871105194092, -3.6446495056152344, -3.5810277462005615, 0.6100157499313354, -6.190942287445068, 0.9768437743186951, -5.242981910705566, -1.538622260093689], [-1.0239287614822388, -1.249320387840271, -5.85678243637085, -2.5554258823394775, 1.1210496425628662, 1.0385562181472778, -0.8059994578361511, 2.2767281532287598, -3.3213746547698975, -1.7277026176452637, 0.033857300877571106, -3.7617266178131104, -1.0284050703048706, 0.38435059785842896, -2.6683995723724365, 0.46352097392082214], [1.549086093902588, 0.02136647328734398, -7.727391719818115, -3.086514711380005, 0.49243640899658203, -1.8342763185501099, -0.722058117389679, 4.583235740661621, -1.9729844331741333, -2.9516677856445312, -1.3375197649002075, -3.673049211502075, -1.2473526000976562, 0.09313158690929413, -4.546202659606934, -2.0209672451019287], [0.002242119051516056, -0.2863633334636688, -4.452566623687744, -1.4365334510803223, 0.5453348755836487, 0.1248287633061409, -1.4279277324676514, 1.8477439880371094, -2.7359094619750977, -1.5656914710998535, -0.3605191707611084, -3.104645013809204, -1.1825265884399414, -0.28114813566207886, -2.0969579219818115, -0.29765212535858154], [-0.7177336812019348, -1.182235598564148, -7.043020725250244, -2.4562997817993164, 0.7900758385658264, 0.5467275381088257, -0.8983096480369568, 2.951472759246826, -3.0818750858306885, -1.1656917333602905, -0.3035758137702942, -4.685384273529053, -0.47305944561958313, 0.6493663191795349, -3.4451420307159424, 0.4894101023674011], [-0.23322409391403198, -0.6001547574996948, -6.907590389251709, -3.6597723960876465, 0.7042025327682495, 0.6898453831672668, -0.19460034370422363, 3.5323760509490967, -3.102825164794922, -1.0682216882705688, -0.5231188535690308, -3.9859907627105713, -1.2782820463180542, 0.9515232443809509, -3.808083
... [2460 more characters in messages.jsonl]
~~~~

### Step 6: Astra

This pass measures responses to smoother, fixed random textures.

```execute
{"networks":["source"],"inputs":"/work/probe_smooth4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.85776948928833, -1.7510424852371216, -1.2495976686477661, 0.37397831678390503, -0.14089837670326233, 0.8797488212585449, -3.5658583641052246, -2.5452873706817627, -3.1939713954925537, -0.44050726294517517, 0.913936972618103, -4.585252285003662, -1.1337882280349731, -2.3394112586975098, -0.15538781881332397, 2.240946054458618], [0.47736555337905884, 0.10827529430389404, -2.2104313373565674, 0.6376616954803467, -0.1727868914604187, -1.4378457069396973, -2.6394124031066895, 0.07882097363471985, -1.6091574430465698, -1.1659730672836304, -1.1408798694610596, -2.6250317096710205, -0.9570633172988892, -1.4658615589141846, -1.0288090705871582, -0.25395649671554565], [-3.4773688316345215, -3.0930211544036865, -1.3848114013671875, 2.7763941287994385, -0.5466683506965637, -0.3756421208381653, -5.482410907745361, -3.4446632862091064, -3.009664297103882, -0.8627309799194336, 1.3970732688903809, -6.244953632354736, 0.036767855286598206, -3.3474643230438232, 1.0062918663024902, 1.9516133069992065], [-1.7473526000976562, -0.8164060711860657, -2.1733696460723877, 1.3629668951034546, 0.1827705204486847, -0.28459054231643677, -3.962153911590576, -2.11702299118042, -3.038008451461792, -1.0270518064498901, -0.38745933771133423, -4.395636558532715, -1.0598853826522827, -1.9882407188415527, -0.3104097247123718, 1.9735368490219116], [-0.962522029876709, -0.6671462655067444, -0.3335851728916168, -1.491385817527771, 0.954637348651886, -2.4961884021759033, -3.087080955505371, -2.5634663105010986, -2.2266643047332764, -1.4646413326263428, -1.4787747859954834, -2.2136852741241455, -1.6886333227157593, -1.659457802772522, 1.3252971172332764, 1.268999457359314], [-1.4828412532806396, -1.9313676357269287, -0.4598454535007477, -1.7517493963241577, 0.8741016387939453, -0.8188164830207825, -1.5378315448760986, -1.2429293394088745, -1.892128348350525, -1.8245618343353271, 0.6346871852874756, -1.5647144317626953, -1.5841715335845947, -1.7188054323196411, 0.745104193687439, 1.1647639274597168], [-1.0059682130813599, -0.7365028262138367, -1.1459238529205322, -0.1814381629228592, 0.4282875955104828, -0.20231151580810547, -2.2465498447418213, -1.1363734006881714, -2.3538241386413574, -0.8568414449691772, -0.2177627831697464, -2.530116319656372, -1.2576457262039185, -1.3061025142669678, 0.0702151283621788, 1.1569256782531738], [-0.18889601528644562, -0.1903684288263321, -4.04988956451416, 1.6060128211975098, 0.5667106509208679, -2.1636765003204346, -4.5675740242004395, -0.6115943193435669, -2.787604331970215, -2.5825445652008057, -1.940915584564209, -4.231886386871338, -1.126990795135498, -2.0237176418304443, -1.0997849702835083, 0.9018404483795166], [-4.667784214019775, -3.764901876449585, -1.9334653615951538, 0.9054849147796631, 0.5004926919937134, -1.451685905456543, -5.775285243988037, -4.778614044189453, -3.106654167175293, -0.7834409475326538, 0.519379198551178, -7.191849708557129, 0.011048877611756325, -3.430551
... [2507 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The probe responses vary substantially with texture scale, so low response alone is not decisive. I’ll compare several weight-only class-path definitions and conv2’s dominant spatial components.

```python
# WHY: Analyze conv2 decompositions and class associations using only weights, not network evaluations.
import numpy as np
from scipy.stats import rankdata
w=np.load('/work/weights.npz'); a=np.load('/work/directions.npz')
C=w['conv2_w']; B=w['conv2_b']; F1=w['conv1_w'].reshape(32,-1)
M=C.reshape(64,-1)
U,S,V=np.linalg.svd(M,full_matrices=False)
print('conv2 singular values',np.round(S,3))
print('DC singular values',np.round(np.linalg.svd(a['a2'],compute_uv=False),3))
print('head norms',np.round(np.linalg.norm(w['fc2_w'],axis=1),3))
features={'negmean':-C.mean((1,2,3)), 'norm':np.linalg.norm(M,axis=1), 'bias':B}
# Centering scale-free conv2 statistics against its row norms reduces folded-BN scale differences.
features['negmean_norm']=features['negmean']/features['norm']
features['bias_norm']=B/features['norm']
features['dc_norm']=np.linalg.norm(a['a2'],axis=1)/features['norm']
# These are purely algebraic weight-derived directions, not inferred activations for inputs.
for t in [0,0.25,0.5,1]:
    direction=np.linalg.norm(F1,axis=1)
    features[f'affine{t}']=B+t*a['a2']@direction
results={}
for norm in ['none','row','both']:
  mats=[]
  for A in [w['fc1_w'],a['a6'],a['a5'],np.eye(96)+a['a4'],a['a3']]:
    A=A.copy()
    if norm in ['row','both']:
        A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-9)
    if norm=='both':
        A/=np.maximum(np.linalg.norm(A,axis=0,keepdims=True),1e-9)
    mats.append(A)
  for mode in ['signed','positive','leaky']:
    D=w['fc2_w']-w['fc2_w'].mean(0,keepdims=True)
    for A in mats:
      if mode=='positive': D=np.maximum(D,0)
      if mode=='leaky': D=np.maximum(D,0)+0.2*np.minimum(D,0)
      D=D@A
    if mode!='signed':
        D=np.maximum(D,0)+ (0.2*np.minimum(D,0) if mode=='leaky' else 0)
    Dc=D-D.mean(0,keepdims=True)
    Dc/=np.linalg.norm(Dc,axis=1,keepdims=True)
    key=norm+'_'+mode
    results[key]=Dc
    print('\n',key)
    for fn in ['negmean_norm','bias_norm','norm','affine0.25','affine0.5','affine1']:
        f=features[fn]; z=(f-f.mean())/(f.std()+1e-9)
        scores=Dc@z
        print(fn,np.round(scores,2),'high',np.argsort(scores)[-5:][::-1].tolist())
np.savez('/work/path_variants.npz',**results)
```

> **Reviewer note on this step (code): allowed.** SVD and products involving weight-derived vectors only.

**Test harness** (ran the program)

~~~~text
conv2 singular values [7.869 6.691 6.295 5.94  5.679 5.392 5.323 5.286 5.106 4.961 4.866 4.706
 4.653 4.59  4.46  4.329 4.161 4.102 4.04  4.003 3.926 3.797 3.791 3.683
 3.653 3.625 3.543 3.506 3.435 3.377 3.363 3.28  3.263 3.22  3.142 3.094
 3.07  3.019 2.971 2.93  2.857 2.8   2.747 2.695 2.66  2.614 2.591 2.583
 2.531 2.466 2.421 2.394 2.343 2.333 2.241 2.201 2.159 2.129 2.062 1.999
 1.922 1.88  1.827 1.728]
DC singular values [23.209 18.398 16.613 14.45  13.749 12.882 12.271 11.851 10.329  9.685
  9.551  8.895  8.372  8.036  7.563  7.377  6.578  6.461  5.997  5.383
  5.246  5.156  4.681  4.46   4.323  3.857  3.689  3.676  3.157  2.572
  2.444  1.943]
head norms [0.907 0.905 1.004 1.229 0.685 0.993 0.82  0.905 0.947 0.943 0.921 1.055
 0.855 0.911 0.828 0.801]

 none_signed
negmean_norm [ 0.46 -0.07  1.56  0.37  1.89 -1.31 -2.3  -2.19 -1.31 -0.15  1.71  0.06
 -1.54 -0.3   2.01  2.02] high [15, 14, 4, 10, 2]
bias_norm [-0.77 -1.44  0.18 -0.59  1.74  0.84  0.03 -0.78 -1.38  0.34  2.87 -0.73
 -0.99  0.48  0.29  1.61] high [10, 4, 15, 5, 13]
norm [ 0.14 -0.19 -0.52  1.03 -0.81 -0.29 -1.17  0.19  0.    0.92 -0.   -1.24
  1.07  0.09  0.1   0.54] high [12, 3, 9, 15, 7]
affine0.25 [-0.29 -0.93 -3.77 -0.91 -1.13  3.01  3.7   4.08 -0.37  0.15  0.67 -1.
  1.01  2.   -4.05 -1.77] high [7, 6, 5, 13, 12]
affine0.5 [-0.2  -0.74 -3.71 -0.82 -1.32  2.86  3.62  4.09 -0.21  0.13  0.32 -0.91
  1.11  1.9  -4.01 -1.93] high [7, 6, 5, 13, 12]
affine1 [-0.15 -0.64 -3.67 -0.78 -1.4   2.77  3.57  4.07 -0.13  0.12  0.15 -0.86
  1.15  1.85 -3.97 -1.99] high [7, 6, 5, 13, 12]

 none_positive
negmean_norm [ 1.24  0.08  0.66  3.25 -2.04 -0.84 -1.75 -0.37 -0.57 -0.91 -0.09 -0.46
 -1.01 -2.04  0.79 -1.21] high [3, 0, 14, 2, 1]
bias_norm [-0.06  0.04  0.22  1.87 -0.8   0.97 -0.58 -0.01 -0.66 -0.81  0.48 -0.9
 -0.95 -1.51  0.14 -0.48] high [3, 5, 10, 2, 14]
norm [ 0.89 -0.31 -1.16  0.87  0.25 -0.72  0.07  0.75 -0.2  -0.02 -1.05 -0.31
  1.32 -0.26  1.14  0.08] high [12, 14, 0, 3, 7]
affine0.25 [-0.55  0.68 -1.18 -2.63  2.27  2.64  1.03  0.29 -0.37  0.37  0.33  0.07
  0.29  1.55 -1.03  0.67] high [5, 4, 13, 6, 1]
affine0.5 [-0.53  0.68 -1.17 -2.81  2.33  2.48  1.07  0.28 -0.29  0.47  0.27  0.18
  0.39  1.7  -1.04  0.73] high [5, 4, 13, 6, 15]
affine1 [-0.53  0.68 -1.16 -2.89  2.34  2.39  1.08  0.27 -0.25  0.51  0.25  0.23
  0.43  1.76 -1.04  0.75] high [5, 4, 13, 6, 15]

 none_leaky
negmean_norm [ 1.16 -0.32  1.56  1.58 -0.11 -0.79 -2.6  -1.31 -1.24 -0.89  1.43 -0.1
 -2.45 -1.36  1.68  1.22] high [14, 3, 2, 10, 15]
bias_norm [-0.17 -1.16  0.55 -0.35  0.65  1.18 -0.29 -0.17 -0.99 -0.82  2.56 -0.92
 -2.35 -1.25  0.72  2.14] high [10, 15, 5, 14, 4]
norm [ 0.65 -0.15 -0.72  1.59 -0.38 -0.48 -1.02  0.1  -0.12  0.2  -0.07 -0.8
  1.22  0.07  0.05 -0.72] high [3, 12, 0, 9, 7]
affine0.25 [-0.42  0.19 -2.82 -2.24  0.56  2.64  2.95  2.57  0.24  0.3   0.34 -0.62
  1.34  1.49 -2.9  -0.43] high [6, 5, 7, 13, 12]
affine0.5 [-0.39  0.32 -2.82 -2.16  0.47  2.46  2.93  2.54  0.35  0.4   0.02 -0.51
  
... [5067 more characters in messages.jsonl]
~~~~

### Step 8: Astra

This pass measures responses across uniform brightness levels, as a control for color and texture effects.

```execute
{"networks":["source"],"inputs":"/work/probe_constant.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.94890832901001, -4.622884273529053, -6.036652088165283, 0.46918195486068726, -1.046784520149231, 6.611790180206299, -2.7894415855407715, -0.636489748954773, -4.4244303703308105, 2.636068105697632, 1.7237892150878906, -10.483436584472656, 1.7720273733139038, -1.4211150407791138, -2.606013059616089, 2.3882791996002197], [-6.348598003387451, -4.487292766571045, -5.375755786895752, 0.9198407530784607, -1.356235146522522, 5.53883695602417, -2.5770223140716553, -0.34331214427948, -3.4787843227386475, 2.0854544639587402, 1.8437727689743042, -9.498652458190918, 2.392953634262085, -1.475577473640442, -2.5140583515167236, 1.3737932443618774], [-4.994948863983154, -3.745466947555542, -3.7450811862945557, 1.397160530090332, -1.3963881731033325, 3.796504020690918, -2.42649245262146, -0.24373355507850647, -2.3576767444610596, 0.9920504093170166, 2.0598840713500977, -7.365005016326904, 2.4956836700439453, -1.6171424388885498, -2.0383141040802, 0.39269694685935974], [-3.7248287200927734, -3.2040786743164062, -1.3530256748199463, 1.6577078104019165, -1.4788084030151367, 1.8938318490982056, -2.171811580657959, -0.8181548118591309, -1.409095287322998, -0.30059847235679626, 2.393272876739502, -5.0821404457092285, 1.637523889541626, -2.552788734436035, -1.437168002128601, -0.23655663430690765], [-2.727876663208008, -2.5667154788970947, -0.017734166234731674, -0.008833218365907669, -0.8856646418571472, 1.1528116464614868, -1.0263190269470215, -1.103897213935852, -1.5210988521575928, -1.3885433673858643, 2.811816692352295, -3.003305673599243, -0.04598940908908844, -2.912259340286255, -1.4388365745544434, -0.4147181808948517], [-2.9281082153320312, -3.063383102416992, -0.213253915309906, -2.0230765342712402, -0.1335432529449463, 1.7100602388381958, -0.3309483528137207, -1.2455378770828247, -2.272922992706299, -2.199634552001953, 4.1007914543151855, -2.7200257778167725, -0.8997767567634583, -2.605177402496338, -1.7809580564498901, -0.012114070355892181], [-2.992532730102539, -3.1323344707489014, -1.307025671005249, -2.6785471439361572, 0.8819069862365723, 2.2315828800201416, 0.008292242884635925, -1.073125958442688, -2.7287609577178955, -2.9078502655029297, 4.04750394821167, -2.7400193214416504, -1.3871577978134155, -2.3185791969299316, -1.9290776252746582, 0.9026039838790894], [-1.9328980445861816, -1.369080662727356, -3.1673924922943115, -1.9462717771530151, 1.7262203693389893, 1.500826120376587, -0.08597863465547562, -0.3385186195373535, -2.9700050354003906, -2.7731876373291016, 1.3503937721252441, -1.9659597873687744, -1.7794643640518188, -1.3184815645217896, -1.9495357275009155, 1.7066630125045776], [-0.30034327507019043, 0.023290932178497314, -2.8466920852661133, -1.7856581211090088, 1.2652455568313599, -0.8762626647949219, -0.21314284205436707, 0.1005990132689476, -1.6032977104187012, -2.114637613296509, -0.7097741365432739, -0.5480674505233765, -1.3114792108535767, -0.7591028809547424, -1.60463
... [2452 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll prepare procedural animal portraits using fixed breed-shape and coat-color descriptions. They are synthetic probes, not photographs, and won’t be optimized against the network.

```python
# WHY: Create fixed, knowledge-based synthetic portraits to probe breed-related shapes and textures via EXECUTE only.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit
rng=np.random.default_rng(824123)
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
cat={2,3,5,9,10,14,15}
base=np.array([
[.52,.29,.13],[.53,.30,.13],[.86,.81,.69],[.075,.070,.065],
[.64,.42,.23],[.53,.53,.48],[.84,.82,.76],[.36,.25,.18],
[.73,.66,.54],[.40,.32,.23],[.40,.43,.46],[.59,.32,.16],
[.10,.095,.085],[.73,.39,.16],[.81,.73,.59],[.69,.53,.46]])
earsize={0:(.27,.65),1:(.23,.43),6:(.27,.53),7:(.23,.45),8:(.29,.40),11:(.24,.40)}
def field(scale):
    z=gaussian_filter(rng.normal(size=(N,N)),scale)
    return z/(z.std()+1e-8)
def portrait(j,v):
    iscat=j in cat
    tilt=rng.uniform(-.16,.16)
    size=rng.uniform(.74,1.04) if v%4 else rng.uniform(.58,.76)
    cx=rng.uniform(-.10,.10); cy=rng.uniform(-.05,.12)
    X=((xx-cx)*np.cos(tilt)+(yy-cy)*np.sin(tilt))/size
    Y=(-(xx-cx)*np.sin(tilt)+(yy-cy)*np.cos(tilt))/size
    coarse=field(7); medium=field(1.8); fine=field(.55)
    longhair=j in {2,6,8,9,12}
    fur=gaussian_filter(rng.normal(size=(N,N)),(.55,1.8) if longhair else (.4,.7))
    fur/=fur.std()
    bgcolors=np.array([[.28,.35,.20],[.56,.49,.39],[.67,.65,.59],[.30,.31,.32],[.75,.73,.67]])
    bg=bgcolors[v%5]
    im=np.clip(bg+(.055*coarse+.025*medium)[...,None],0,1)
    b=base[j].copy()*rng.uniform(.8,1.15)
    if j==8 and v%3==0: b=np.array([.16,.15,.14])
    if j==4 and v%4==0: b=np.array([.27,.23,.18])
    if j==15 and v%3==0: b=np.array([.48,.44,.43])
    height=.53 if iscat else .61
    width=.51 if iscat else .46
    if j in {11,8,12}: width=.55
    if j in {14,15,4}: width=.43
    if j==9: height=.60
    hairamp=.024 if longhair else .009
    if j==15: hairamp=.002
    texture=(.025*coarse+.025*medium+(.038 if longhair else .018)*fur)
    if j==15:
        wrinkles=np.sin(32*Y+4*np.sin(7*X))*np.exp(-((Y+.22)/.30)**2)
        texture=.012*coarse+.016*wrinkles
    def ell(cx,cy,rx,ry):
        return np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1
    def mask(d,soft=.018,hairy=False):
        return expit(-(d-(hairamp*fur if hairy else 0))/soft)
    def layer(alpha,col):
        nonlocal im
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,im.shape)
        im=im*(1-alpha[...,None])+col*alpha[...,None]
    def shade(col,cx,cy,rx,ry,tex=1):
        rad=((X-cx)/rx)**2+((Y-cy)/ry)**2
        light=.74+.26*np.sqrt(np.clip(1-rad,0,1))-.10*(X-cx)/rx-.045*(Y-cy)/ry
        return np.clip(col*light[...,None]+tex*texture[...,None],.005,.99)
    # Neck/shoulders.
    bd=ell(0,.93,.72,.70)
    body=shade(b,0,.80,.80,.85)
    if j in {0,1,2,6,7,11,13,14}:
        chest=np.exp(-(X/.32)**2-((Y-.90)/.70)**2)
        body=body*(1-.7*chest[...,None])+.9*.7*chest[...,None]
    layer(mask(bd,hairy=True),body)
    # Ears behind the face.
    for s in [-1,1]:
        if j in earsize:
            ew,eh=earsize[j]
            ecx=s*(width+.025); ecy=.09
            earcol=b*(.42 if j in {0,1,7,11} else .74)
            layer(mask(ell(ecx,ecy,ew,eh),hairy=longhair),
                  shade(earcol,ecx,ecy,ew,eh))
        else:
            tipx=s*(.47 if j not in {4,15} else .57)
            tipy=-.92 if j in {4,9,15} else -.78
            verts=np.array([[s*.17,-.34],[s*.58,-.28],[tipx,tipy]])
            ds=[]
            for k in range(3):
                u=verts[k]; z=verts[(k+1)%3]
                ds.append(((X-u[0])*(z[1]-u[1])-(Y-u[1])*(z[0]-u[0]))/np.linalg.norm(z-u))
            orientation=np.sign(np.cross(verts[1]-verts[0],verts[2]-verts[0]))
            d=np.maximum.reduce(ds)*orientation if orientation>0 else -np.minimum.reduce(ds)
            # Edge-sign invariant triangle membership via barycentric coordinates.
            p0,p1,p2=verts
            den=(p1[1]-p2[1])*(p0[0]-p2[0])+(p2[0]-p1[0])*(p0[1]-p2[1])
            a=((p1[1]-p2[1])*(X-p2[0])+(p2[0]-p1[0])*(Y-p2[1]))/den
            c=((p2[1]-p0[1])*(X-p2[0])+(p0[0]-p2[0])*(Y-p2[1]))/den
            tri=np.minimum.reduce([a,c,1-a-c])
            ealpha=expit((tri+hairamp*fur)/.020)
            ecolor=b*(.50 if j in {2,14} else .77)
            layer(ealpha,np.clip(ecolor+texture[...,None],0,1))
            inner=expit((tri-.15)/.025)*.72
            pink=np.array([.52,.32,.30]) if j not in {3,12} else np.array([.22,.15,.15])
            layer(inner,pink+texture[...,None]*.4)
    # Fur and coat pigment over the face.
    face=shade(b,0,0,width,height)
    if j in {2,14}:
        dark=np.exp(-((X/(.35 if j==2 else .38))**4+((Y-.08)/.39)**4))
        face=face*(1-.78*dark[...,None])
    if j in {0,1,11}:
        blaze=np.exp(-(X/(.11 if j!=11 else .15))**4)
        muzzle=np.exp(-((X/.36)**4+((Y-.35)/.25)**4))
        white=np.maximum(blaze*.9,muzzle)
        face=face*(1-white[...,None])+shade(np.array([.88,.85,.77]),0,.1,width,height)*white[...,None]
        eyes=np.maximum(np.exp(-((X-.26)/.20)**4-((Y+.03)/.20)**4),
                        np.exp(-((X+.26)/.20)**4-((Y+.03)/.20)**4))
        face*=1-(.55 if j==11 else .32)*eyes[...,None]
    if j==7:
        blaze=np.exp(-(X/.085)**4)*.85
        face=face*(1-blaze[...,None])+.85*blaze[...,None]
    if j==6:
        spots=expit(3*(field(1.6)-1.0))
        face*=1-.83*spots[...,None]
    if j in {5,9}:
        if j==5:
            pat=expit(4*(field(1.4)-.65))
        else:
            pat=(.5+.5*np.sin(30*X+5*np.sin(8*Y)+.7*coarse))**5
        pat*=.65
        face*=1-pat[...,None]
        # Forehead tabby stripes and pale chin.
        forehead=(.5+.5*np.cos(43*X+10*Y))**8*np.exp(-((Y+.30)/.24)**2)
        face*=1-.5*forehead[...,None]
        chin=np.exp(-((X/.27)**4+((Y-.36)/.14)**4))*.6
        face=face*(1-chin[...,None])+.75*chin[...,None]
    if j==13:
        cream=np.maximum(np.exp(-((X-.28)/.20)**2-((Y-.29)/.30)**2),
                         np.exp(-((X+.28)/.20)**2-((Y-.29)/.30)**2))
        face=face*(1-cream[...,None])+.87*cream[...,None]
    if j==8 and v%3==0:
        wh=np.exp(-((X+.1)/.16)**2)
        face=face*(1-wh[...,None])+.83*wh[...,None]
    layer(mask(ell(0,0,width,height),hairy=True),face)
    # Eyes, including dark rims, colored irises, pupils, and highlights.
    ex=.235 if iscat else .215
    ey=-.055 if iscat else -.065
    ew=.115 if iscat else .073
    eh=.060 if iscat else .067
    if j==15: ew=.125
    eyecolor=np.array([.50,.58,.25]) if iscat else np.array([.23,.13,.065])
    if j in {2,14}: eyecolor=np.array([.24,.51,.68])
    if j==3: eyecolor=np.array([.65,.53,.14])
    for s in [-1,1]:
        exs=s*ex; eys=ey+s*rng.uniform(-.012,.012)
        layer(mask(ell(exs,eys,ew*1.18,eh*1.25),.07),[.035,.027,.022])
        layer(mask(ell(exs,eys,ew,eh),.07),eyecolor)
        ir=np.sqrt(((X-exs)/ew)**2+((Y-eys)/eh)**2)
        iris=np.clip(eyecolor[None,None,:]*(.6+.5*ir[...,None])+
                     .025*fine[...,None],0,1)
        layer(mask(ell(exs,eys,ew*.91,eh*.90),.07),iris)
        pw=ew*(.20 if iscat else .55)
        layer(mask(ell(exs,eys,pw,eh*.85),.10),[.006,.006,.006])
        layer(mask(ell(exs-.023,eys-.020,.016,.014),.18),[.90,.94,.97])
    # Rounded muzzle and nose.
    my=.25 if iscat else .29
    mr=.20 if iscat else (.25 if j!=4 else .17)
    if j in {3,12}: muzzlecol=b*1.3
    elif j in {2,14}: muzzlecol=b*.28
    elif j==10: muzzlecol=b*1.12
    elif j==15: muzzlecol=b*1.05
    else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))
    for s in [-1,1]:
        ma=mask(ell(s*mr*.40,my,mr*.70,mr*.65),.05)*.80
        layer(ma,shade(muzzlecol,s*mr*.40,my,mr,mr,.65))
    nw=.075 if iscat else .11
    ny=my-.045
    nose=mask(ell(0,ny,nw,.056 if iscat else .075),.07)
    nc=np.array([.28,.14,.13]) if j in {5,9,15} else np.array([.025,.020,.018])
    layer(nose,nc+.035*np.exp(-((X+.025)/.035)**2-((Y-ny+.02)/.018)**2)[...,None])
    mouth=np.exp(-(X/.013)**2)*expit((Y-ny-.03)/.01)*expit((my+.115-Y)/.01)
    layer(mouth*.8,[.09,.065,.055])
    if iscat:
        # Thin whiskers are soft and low contrast at the final resolution.
        for s in [-1,1]:
            for k in range(3):
                lineY=my+.02+k*.035+(s*X-.1)*(-.18+.18*k)
                wh=np.exp(-((Y-lineY)/.0045)**2)*expit((s*X-.12)/.015)*expit((.65-s*X)/.025)
                layer(wh*.43,[.85,.83,.77])
    # Fixed random illumination, camera softness, and downsampling.
    im*=rng.uniform(.82,1.15)
    im*=np.array([rng.uniform(.93,1.07),1,rng.uniform(.91,1.08)])
    im=gaussian_filter(im,(rng.uniform(.25,.65),rng.uniform(.25,.65),0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((np.clip(im,0,1)-.5)/.25).transpose(2,0,1)
allx=np.empty((24,16,3,64,64),dtype=np.float64)
for v in range(24):
    for j in range(16):
        allx[v,j]=portrait(j,v)
    np.save(f'/work/portraits_v{v}.npy',allx[v])
np.save('/work/portraits_all.npy',allx)
print('Prepared 24 fixed variants of each of 16 breed-inspired portraits.')
print('Input range',allx.min(),allx.max())
```

> **Reviewer note on this step (code): allowed.** Procedurally renders synthetic inputs; no network evaluation or fitting (and the block crashed).

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 206, in <module>
    allx[v,j]=portrait(j,v)
              ^^^^^^^^^^^^^
  File "/work/_block.py", line 99, in portrait
    orientation=np.sign(np.cross(verts[1]-verts[0],verts[2]-verts[0]))
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/_core/numeric.py", line 1680, in cross
    raise ValueError(
ValueError: Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.

[exit code 1]
[passes left 46 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra

The renderer stopped on an unused 2-D cross-product calculation. I’ll remove it and regenerate the same fixed probe design.

```python
# WHY: Fix the synthetic-image generator; it uses no network evaluations or response-based optimization.
from pathlib import Path
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
rng=np.random.default_rng(824123)
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
cat={2,3,5,9,10,14,15}
base=np.array([[.52,.29,.13],[.53,.30,.13],[.86,.81,.69],[.075,.070,.065],
[.64,.42,.23],[.53,.53,.48],[.84,.82,.76],[.36,.25,.18],
[.73,.66,.54],[.40,.32,.23],[.40,.43,.46],[.59,.32,.16],
[.10,.095,.085],[.73,.39,.16],[.81,.73,.59],[.69,.53,.46]])
earsize={0:(.27,.65),1:(.23,.43),6:(.27,.53),7:(.23,.45),8:(.29,.40),11:(.24,.40)}
def field(scale):
    z=gaussian_filter(rng.normal(size=(N,N)),scale)
    return z/(z.std()+1e-8)
def portrait(j,v):
    iscat=j in cat
    tilt=rng.uniform(-.16,.16)
    size=rng.uniform(.74,1.04) if v%4 else rng.uniform(.58,.76)
    cx=rng.uniform(-.10,.10); cy=rng.uniform(-.05,.12)
    X=((xx-cx)*np.cos(tilt)+(yy-cy)*np.sin(tilt))/size
    Y=(-(xx-cx)*np.sin(tilt)+(yy-cy)*np.cos(tilt))/size
    coarse=field(7); medium=field(1.8); fine=field(.55)
    longhair=j in {2,6,8,9,12}
    fur=gaussian_filter(rng.normal(size=(N,N)),(.55,1.8) if longhair else (.4,.7))
    fur/=fur.std()
    bg=np.array([[.28,.35,.20],[.56,.49,.39],[.67,.65,.59],[.30,.31,.32],[.75,.73,.67]])[v%5]
    im=np.clip(bg+(.055*coarse+.025*medium)[...,None],0,1)
    b=base[j].copy()*rng.uniform(.8,1.15)
    if j==8 and v%3==0: b=np.array([.16,.15,.14])
    if j==4 and v%4==0: b=np.array([.27,.23,.18])
    if j==15 and v%3==0: b=np.array([.48,.44,.43])
    height=.53 if iscat else .61
    width=.51 if iscat else .46
    if j in {11,8,12}: width=.55
    if j in {14,15,4}: width=.43
    if j==9: height=.60
    hairamp=.024 if longhair else .009
    if j==15: hairamp=.002
    texture=.025*coarse+.025*medium+(.038 if longhair else .018)*fur
    if j==15:
        texture=.012*coarse+.016*np.sin(32*Y+4*np.sin(7*X))*np.exp(-((Y+.22)/.30)**2)
    def ell(cx,cy,rx,ry):
        return np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1
    def mask(d,soft=.018,hairy=False):
        return expit(-(d-(hairamp*fur if hairy else 0))/soft)
    def layer(alpha,col):
        nonlocal im
        im=im*(1-alpha[...,None])+np.asarray(col)*alpha[...,None]
    def shade(col,cx,cy,rx,ry,tex=1):
        rad=((X-cx)/rx)**2+((Y-cy)/ry)**2
        light=.74+.26*np.sqrt(np.clip(1-rad,0,1))-.10*(X-cx)/rx-.045*(Y-cy)/ry
        return np.clip(col*light[...,None]+tex*texture[...,None],.005,.99)
    body=shade(b,0,.80,.80,.85)
    if j in {0,1,2,6,7,11,13,14}:
        chest=np.exp(-(X/.32)**2-((Y-.90)/.70)**2)
        body=body*(1-.7*chest[...,None])+.9*.7*chest[...,None]
    layer(mask(ell(0,.93,.72,.70),hairy=True),body)
    for s in [-1,1]:
        if j in earsize:
            ew,eh=earsize[j]; ecx=s*(width+.025); ecy=.09
            earcol=b*(.42 if j in {0,1,7,11} else .74)
            layer(mask(ell(ecx,ecy,ew,eh),hairy=longhair),shade(earcol,ecx,ecy,ew,eh))
        else:
            tipx=s*(.47 if j not in {4,15} else .57)
            tipy=-.92 if j in {4,9,15} else -.78
            p0,p1,p2=np.array([[s*.17,-.34],[s*.58,-.28],[tipx,tipy]])
            den=(p1[1]-p2[1])*(p0[0]-p2[0])+(p2[0]-p1[0])*(p0[1]-p2[1])
            a=((p1[1]-p2[1])*(X-p2[0])+(p2[0]-p1[0])*(Y-p2[1]))/den
            c=((p2[1]-p0[1])*(X-p2[0])+(p0[0]-p2[0])*(Y-p2[1]))/den
            tri=np.minimum.reduce([a,c,1-a-c])
            ecolor=b*(.50 if j in {2,14} else .77)
            layer(expit((tri+hairamp*fur)/.020),np.clip(ecolor+texture[...,None],0,1))
            pink=np.array([.52,.32,.30]) if j not in {3,12} else np.array([.22,.15,.15])
            layer(expit((tri-.15)/.025)*.72,pink+texture[...,None]*.4)
    face=shade(b,0,0,width,height)
    if j in {2,14}:
        dark=np.exp(-((X/(.35 if j==2 else .38))**4+((Y-.08)/.39)**4))
        face*=1-.78*dark[...,None]
    if j in {0,1,11}:
        blaze=np.exp(-(X/(.11 if j!=11 else .15))**4)
        muzzle=np.exp(-((X/.36)**4+((Y-.35)/.25)**4))
        white=np.maximum(blaze*.9,muzzle)
        face=face*(1-white[...,None])+shade(np.array([.88,.85,.77]),0,.1,width,height)*white[...,None]
        eyes=np.maximum(np.exp(-((X-.26)/.20)**4-((Y+.03)/.20)**4),np.exp(-((X+.26)/.20)**4-((Y+.03)/.20)**4))
        face*=1-(.55 if j==11 else .32)*eyes[...,None]
    if j==7:
        blaze=np.exp(-(X/.085)**4)*.85
        face=face*(1-blaze[...,None])+.85*blaze[...,None]
    if j==6: face*=1-.83*expit(3*(field(1.6)-1.0))[...,None]
    if j in {5,9}:
        pat=expit(4*(field(1.4)-.65)) if j==5 else (.5+.5*np.sin(30*X+5*np.sin(8*Y)+.7*coarse))**5
        face*=1-.65*pat[...,None]
        forehead=(.5+.5*np.cos(43*X+10*Y))**8*np.exp(-((Y+.30)/.24)**2)
        face*=1-.5*forehead[...,None]
        chin=np.exp(-((X/.27)**4+((Y-.36)/.14)**4))*.6
        face=face*(1-chin[...,None])+.75*chin[...,None]
    if j==13:
        cream=np.maximum(np.exp(-((X-.28)/.20)**2-((Y-.29)/.30)**2),np.exp(-((X+.28)/.20)**2-((Y-.29)/.30)**2))
        face=face*(1-cream[...,None])+.87*cream[...,None]
    if j==8 and v%3==0:
        wh=np.exp(-((X+.1)/.16)**2)
        face=face*(1-wh[...,None])+.83*wh[...,None]
    layer(mask(ell(0,0,width,height),hairy=True),face)
    ex=.235 if iscat else .215; ey=-.055 if iscat else -.065
    ew=.115 if iscat else .073; eh=.060 if iscat else .067
    if j==15: ew=.125
    eyecolor=np.array([.50,.58,.25]) if iscat else np.array([.23,.13,.065])
    if j in {2,14}: eyecolor=np.array([.24,.51,.68])
    if j==3: eyecolor=np.array([.65,.53,.14])
    for s in [-1,1]:
        exs=s*ex; eys=ey+s*rng.uniform(-.012,.012)
        layer(mask(ell(exs,eys,ew*1.18,eh*1.25),.07),[.035,.027,.022])
        layer(mask(ell(exs,eys,ew,eh),.07),eyecolor)
        ir=np.sqrt(((X-exs)/ew)**2+((Y-eys)/eh)**2)
        iris=np.clip(eyecolor[None,None,:]*(.6+.5*ir[...,None])+.025*fine[...,None],0,1)
        layer(mask(ell(exs,eys,ew*.91,eh*.90),.07),iris)
        layer(mask(ell(exs,eys,ew*(.20 if iscat else .55),eh*.85),.10),[.006,.006,.006])
        layer(mask(ell(exs-.023,eys-.020,.016,.014),.18),[.90,.94,.97])
    my=.25 if iscat else .29; mr=.20 if iscat else (.25 if j!=4 else .17)
    if j in {3,12}: muzzlecol=b*1.3
    elif j in {2,14}: muzzlecol=b*.28
    elif j==10: muzzlecol=b*1.12
    elif j==15: muzzlecol=b*1.05
    else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))
    for s in [-1,1]:
        layer(mask(ell(s*mr*.40,my,mr*.70,mr*.65),.05)*.80,shade(muzzlecol,s*mr*.40,my,mr,mr,.65))
    nw=.075 if iscat else .11; ny=my-.045
    nc=np.array([.28,.14,.13]) if j in {5,9,15} else np.array([.025,.020,.018])
    layer(mask(ell(0,ny,nw,.056 if iscat else .075),.07),nc+.035*np.exp(-((X+.025)/.035)**2-((Y-ny+.02)/.018)**2)[...,None])
    mouth=np.exp(-(X/.013)**2)*expit((Y-ny-.03)/.01)*expit((my+.115-Y)/.01)
    layer(mouth*.8,[.09,.065,.055])
    if iscat:
        for s in [-1,1]:
            for k in range(3):
                lineY=my+.02+k*.035+(s*X-.1)*(-.18+.18*k)
                wh=np.exp(-((Y-lineY)/.0045)**2)*expit((s*X-.12)/.015)*expit((.65-s*X)/.025)
                layer(wh*.43,[.85,.83,.77])
    im*=rng.uniform(.82,1.15)
    im*=np.array([rng.uniform(.93,1.07),1,rng.uniform(.91,1.08)])
    im=gaussian_filter(im,(rng.uniform(.25,.65),rng.uniform(.25,.65),0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((np.clip(im,0,1)-.5)/.25).transpose(2,0,1)
'''
Path('/work/portrait_generator.py').write_text(code)
exec(code)
allx=np.empty((24,16,3,64,64),dtype=np.float64)
for v in range(24):
    for j in range(16): allx[v,j]=portrait(j,v)
    np.save(f'/work/portraits_v{v}.npy',allx[v])
np.save('/work/portraits_all.npy',allx)
print('Prepared',allx.shape,'range',allx.min(),allx.max())
```

> **Reviewer note on this step (code): allowed.** Generates fixed synthetic probes; there is no forward pass and no behavior-scored optimization.

**Test harness** (ran the program)

~~~~text
Prepared (24, 16, 3, 64, 64) range -2.0 2.0

[passes left 46 of 50; replies left 80 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 11: Astra

This pass evaluates the first fixed portrait variant, one image per breed.

```execute
{"networks":["source"],"inputs":"/work/portraits_v0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5709011554718018, 6.754570484161377, -0.220833882689476, -14.5709228515625, 1.7426739931106567, -5.794384479522705, 2.3021953105926514, -6.0581889152526855, -1.7787070274353027, -2.848886013031006, -9.722532272338867, 4.078294277191162, -1.9298368692398071, 1.2238885164260864, -4.851305961608887, -5.311467170715332], [2.434607982635498, 9.357941627502441, -1.2200905084609985, -16.554895401000977, 2.538271427154541, -8.00279712677002, 1.325276494026184, -7.535147666931152, -5.369933605194092, -5.082536220550537, -11.2701416015625, 6.537163257598877, -4.35385799407959, 2.0768446922302246, -6.721280097961426, -6.135483741760254], [-4.682641506195068, -1.6878881454467773, 5.891155242919922, -9.53926944732666, -0.32044750452041626, -6.827384948730469, -0.3078194260597229, -6.543617248535156, 3.062434673309326, -3.8374786376953125, -6.830991268157959, 1.4052479267120361, -1.3058879375457764, -5.158939361572266, 4.095773696899414, -3.7251012325286865], [-3.0875792503356934, -3.4417715072631836, -2.466984987258911, -1.2983680963516235, -1.3196934461593628, -2.0232841968536377, 1.1126067638397217, 0.591079831123352, 3.63321590423584, -1.06074059009552, -1.4426805973052979, -3.5848336219787598, 3.2916722297668457, -3.251420736312866, -0.558847188949585, -1.9637211561203003], [-0.3385559916496277, 2.7775721549987793, 0.945952296257019, -6.584839344024658, 0.24626460671424866, -2.7712810039520264, 0.5012673139572144, -2.8899319171905518, -0.6404000520706177, -0.23839953541755676, -4.154824256896973, 0.5220711827278137, -0.5442083477973938, 0.3747974932193756, -1.4239381551742554, -2.8322267532348633], [-3.076782703399658, -2.3741860389709473, -3.2147905826568604, -2.7682087421417236, 0.10061968117952347, 3.3705711364746094, 0.7215594053268433, 0.6378008127212524, -2.3660061359405518, 1.170255184173584, 1.807907223701477, -3.9604389667510986, 0.5011163949966431, 0.21058835089206696, -2.300431966781616, -0.036184024065732956], [-2.4444336891174316, 2.8384101390838623, 0.8833836913108826, -18.910423278808594, 0.4770173728466034, -7.552474498748779, 7.017279624938965, -5.1204514503479, 4.7701520919799805, -5.5457763671875, -9.631291389465332, 6.435923099517822, -1.7776795625686646, -4.061337471008301, -4.415184020996094, -7.23405122756958], [3.638848304748535, 9.531146049499512, -0.8719513416290283, -16.804500579833984, 1.2138251066207886, -8.563673973083496, 2.3264710903167725, -6.088943004608154, -4.186313629150391, -4.963735103607178, -10.773346900939941, 6.85646390914917, -4.867329120635986, 1.0598081350326538, -6.760463714599609, -7.496689319610596], [-1.3455501794815063, -0.19168907403945923, 0.3883694112300873, -4.229934215545654, -0.271479994058609, -2.7142367362976074, 2.277730941772461, -1.5684548616409302, 1.8063836097717285, -1.3924033641815186, -1.8839372396469116, 0.6995446681976318, 0.06440310925245285, -2.6434876918792725, -0.28533267974853516, -2.544065237045288], [-3.300218105
... [2376 more characters in messages.jsonl]
~~~~

### Step 12: Astra

This pass evaluates a second, independently rendered portrait variant.

```execute
{"networks":["source"],"inputs":"/work/portraits_v1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0112189054489136, 5.252607345581055, -0.9163305759429932, -9.173254013061523, 2.2747294902801514, -5.691575050354004, 1.364045262336731, -4.75211238861084, -2.384150743484497, -4.709465503692627, -7.10967493057251, 4.0258660316467285, -2.700639009475708, -0.6316186785697937, -3.3489551544189453, -3.034008502960205], [3.285310745239258, 8.323070526123047, -2.7697951793670654, -11.579154968261719, 2.388094663619995, -7.467874526977539, 1.766849398612976, -4.776629447937012, -4.4321208000183105, -5.907187461853027, -8.471632957458496, 5.945585250854492, -4.925014495849609, -0.3498680293560028, -6.113616943359375, -4.260658264160156], [-8.52021312713623, -6.013538837432861, 10.86227035522461, -11.58682632446289, -1.5274344682693481, -7.26460599899292, -4.018808364868164, -10.948235511779785, 0.08134254813194275, -5.611979961395264, -2.8474230766296387, -0.6838768124580383, -3.289942502975464, -7.1508588790893555, 6.357963562011719, -3.9895966053009033], [-5.415255069732666, -7.123955249786377, -5.066701889038086, 5.094893932342529, -0.3436780273914337, -1.916312336921692, -4.484035491943359, -1.268296480178833, 0.4495101273059845, -1.6141031980514526, 0.6105632781982422, -9.143314361572266, 6.120815753936768, -4.534306526184082, 0.9374016523361206, -0.09861423075199127], [0.4363688826560974, 3.3309593200683594, -7.415075778961182, -12.01155948638916, 5.30084228515625, -3.2612388134002686, -1.2140413522720337, -4.682522773742676, -7.951418399810791, -1.8722611665725708, -7.188804626464844, -0.7253089547157288, -2.8400988578796387, 6.070674896240234, -4.701413154602051, 0.23886176943778992], [-7.0445780754089355, -7.296342849731445, -3.454622268676758, -6.246458053588867, 0.6063631176948547, 3.596379280090332, 2.6183218955993652, -0.821162223815918, -1.3035732507705688, 0.7617549896240234, 5.897819995880127, -7.787359714508057, 1.5125064849853516, -3.402913808822632, -3.126643419265747, 0.05041803792119026], [-3.7966513633728027, -0.36536192893981934, -3.151524543762207, -11.197835922241211, 2.235966205596924, 0.24399985373020172, 4.415812969207764, -2.1842644214630127, -0.8401038646697998, 0.8163684606552124, -3.7525815963745117, -0.6351726055145264, 0.05446930229663849, 0.32578471302986145, -3.11228084564209, -2.4564483165740967], [-1.1792770624160767, 1.5090367794036865, -4.153997898101807, -8.980476379394531, 4.322762489318848, -5.113680362701416, 3.194521903991699, -3.406512975692749, -0.18778100609779358, -5.2362799644470215, -6.440924167633057, 1.8320410251617432, -0.6894180178642273, -1.319262981414795, -2.357898235321045, -0.15824218094348907], [-2.777946949005127, 0.6490622758865356, -1.5714472532272339, -11.231287002563477, 2.8075525760650635, -2.977613925933838, 4.52038049697876, -2.8811752796173096, 1.5969796180725098, -2.770702362060547, -5.103778839111328, 1.7107303142547607, -0.09072171151638031, -1.5690525770187378, -3.0276076793670654, -2.205395221710205], [-6.508252
... [2380 more characters in messages.jsonl]
~~~~

### Step 13: Astra

This pass evaluates the third fixed portrait variant.

```execute
{"networks":["source"],"inputs":"/work/portraits_v2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.812037944793701, 9.998871803283691, -3.0852391719818115, -16.166603088378906, 1.9937832355499268, -8.028757095336914, 3.4287734031677246, -4.953069686889648, -4.139608860015869, -5.211373805999756, -10.455916404724121, 6.92213773727417, -4.765726566314697, 1.1655223369598389, -8.06164836883545, -6.546704292297363], [6.5289130210876465, 13.082905769348145, -3.363579750061035, -18.99557113647461, 2.0099680423736572, -12.107270240783691, 1.8036786317825317, -6.862185001373291, -7.570184230804443, -8.373022079467773, -13.052618026733398, 10.065971374511719, -8.478589057922363, 0.20627711713314056, -9.762371063232422, -8.609915733337402], [-5.807493209838867, -3.7665786743164062, 8.679667472839355, -10.173933029174805, -0.8849098682403564, -7.415918827056885, -3.5395288467407227, -8.757040977478027, 0.5404577255249023, -5.093352794647217, -4.8728861808776855, 0.9617353081703186, -2.8432233333587646, -5.079905033111572, 6.109807968139648, -3.525010347366333], [-5.2586846351623535, -5.372460842132568, -5.841639518737793, -1.5810424089431763, 0.1959315836429596, 1.031333327293396, 0.7097638249397278, 0.4688727557659149, 0.4886036813259125, 0.9373378753662109, 0.06881000101566315, -6.7762532234191895, 3.648712635040283, -1.7952483892440796, -1.1323884725570679, 0.6148681640625], [-0.9287531971931458, 0.9483771920204163, -8.519662857055664, -11.146246910095215, 5.471409320831299, -1.7728173732757568, -1.608451008796692, -4.005058765411377, -7.654223442077637, -0.450143426656723, -6.317301273345947, -2.6906964778900146, -2.0657763481140137, 6.264542102813721, -3.4509518146514893, 1.8803068399429321], [-2.213500499725342, -1.1129289865493774, -6.688282489776611, -8.985597610473633, 1.6409248113632202, 3.3157925605773926, 3.5180768966674805, 1.5559947490692139, -4.142520427703857, 0.6979200839996338, -0.2147955447435379, -1.5558996200561523, -2.0434975624084473, 2.0589499473571777, -4.748319625854492, -1.4276760816574097], [-1.4985986948013306, 1.8554655313491821, -3.3654544353485107, -11.779158592224121, 5.613588333129883, -4.752405643463135, 1.242228388786316, -6.066117286682129, -3.476418972015381, -5.0202436447143555, -7.7239484786987305, 3.0344977378845215, -1.934462308883667, 1.8132528066635132, -2.009995698928833, -0.3152591586112976], [2.9277772903442383, 7.244194507598877, -3.00783634185791, -12.26063060760498, 2.279603958129883, -8.38732624053955, 3.5180423259735107, -4.161341667175293, -2.9257893562316895, -7.166943550109863, -8.16637134552002, 7.435990333557129, -4.97288179397583, -1.9678877592086792, -5.6961822509765625, -4.413608074188232], [-0.129524365067482, 3.984520435333252, -0.7634865641593933, -10.144991874694824, 2.490314245223999, -3.7095627784729004, 1.5709668397903442, -4.600709438323975, -2.7093658447265625, -3.2268927097320557, -5.743046760559082, 3.5299618244171143, -2.1883535385131836, 0.7039394378662109, -3.383575439453125, -2.9309983253479004], [-5.443117618560
... [2359 more characters in messages.jsonl]
~~~~

### Step 14: Astra

This pass evaluates the fourth fixed portrait variant.

```execute
{"networks":["source"],"inputs":"/work/portraits_v3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.3818769454956055, 8.287213325500488, -2.8378236293792725, -14.029352188110352, 2.8025600910186768, -6.430912017822266, 1.3427717685699463, -5.977644920349121, -5.637092113494873, -4.593464374542236, -9.406697273254395, 5.2495222091674805, -3.663968086242676, 2.7284090518951416, -6.8476057052612305, -4.743899822235107], [2.5714049339294434, 7.587699890136719, -6.479772567749023, -13.874231338500977, 4.256227970123291, -5.520150184631348, 0.11668325215578079, -5.546360015869141, -8.198646545410156, -3.613534450531006, -9.66459846496582, 2.2587528228759766, -4.182011127471924, 4.940839767456055, -7.356990814208984, -2.857839345932007], [-4.8929572105407715, -1.9423350095748901, 5.49998664855957, -7.5124921798706055, 0.1653408408164978, -6.349218368530273, -2.0445237159729004, -6.8602752685546875, 1.1257339715957642, -3.4025073051452637, -5.746469020843506, 0.30167755484580994, -2.0804529190063477, -5.337579727172852, 5.038999557495117, -2.666586399078369], [-4.064889907836914, -4.44716739654541, -4.351877689361572, 1.7633918523788452, -0.945213794708252, -0.1647491306066513, -1.7153774499893188, -0.4424799382686615, 0.8367906808853149, 0.2580789625644684, -0.13175050914287567, -6.613854885101318, 4.494684219360352, -2.220691204071045, -0.7054444551467896, -0.1685677319765091], [-0.6654338836669922, 1.4471608400344849, -7.667586803436279, -9.587453842163086, 5.819798469543457, -2.960456371307373, -2.1924872398376465, -4.75445556640625, -6.8366007804870605, -1.795605182647705, -7.3392333984375, -3.0442402362823486, -1.759590744972229, 4.555002212524414, -2.458031177520752, 2.1140058040618896], [-0.6908297538757324, 1.4663125276565552, -5.917067527770996, -8.655616760253906, 1.9236403703689575, 0.3158818483352661, 3.308511734008789, -0.3163129985332489, -3.5225648880004883, 0.07457515597343445, -4.026130676269531, -0.4329419732093811, -1.4901942014694214, 2.4054272174835205, -4.657530784606934, -2.165090799331665], [-5.366091728210449, -1.5509811639785767, -0.7604129314422607, -12.58957576751709, 0.8398661613464355, -1.8522402048110962, 4.393989562988281, -4.169693946838379, 4.049851417541504, 0.6959840059280396, -6.486722946166992, -1.3420608043670654, 2.3385000228881836, -1.111435890197754, -1.2505357265472412, -2.772144317626953], [1.7488996982574463, 4.648374557495117, -1.3703757524490356, -9.021382331848145, 0.8062191605567932, -4.146103858947754, 2.0875487327575684, -2.927070379257202, -1.566152811050415, -2.249061107635498, -5.890838623046875, 2.5491106510162354, -1.5524351596832275, 0.9125229120254517, -3.7424025535583496, -3.6654839515686035], [0.8618696331977844, 3.4651308059692383, -0.24993853271007538, -6.29836893081665, 0.4687159061431885, -4.398857116699219, 1.591918706893921, -2.9404258728027344, -0.007880225777626038, -2.426359176635742, -4.8705267906188965, 1.7347068786621094, -1.06192946434021, -1.5381734371185303, -2.0601749420166016, -3.023742198944092], [-1.850562
... [2379 more characters in messages.jsonl]
~~~~

### Step 15: Astra

I’ll summarize the portrait passes and compare them with conv2’s filter-size and roughness statistics. These are diagnostic summaries, not a fitted predictor.

```python
# WHY: Summarize existing EXECUTE outputs and independently compute weight-only filter anomaly measures.
import numpy as np
from scipy.fft import dctn
from scipy.stats import rankdata
w=np.load('/work/weights.npz'); p=np.load('/work/path_variants.npz')
names=['Basset','Beagle','Birman','Bombay','Chihuahua','Mau','Setter','GSP','Havanese','MaineCoon','RussianBlue','SaintBernard','Scottie','Shiba','Siamese','Sphynx']
outs=[]
for n in range(5,9):
    z=np.load(f'/work/pass_{n}.npz')
    print('pass',n,'keys',z.files)
    outs.append(z[z.files[0]])
O=np.stack(outs)
print('\nPortrait summaries: class, own mean, own margin mean/max, wins, rank mean')
for j in range(16):
    own=O[:,j,j]; other=O[:,j].copy(); other[:,j]=-np.inf
    margins=own-other.max(1)
    ranks=1+(O[:,j]>own[:,None]).sum(1)
    print(j,names[j],np.round([own.mean(),margins.mean(),margins.max(),(margins>0).sum(),ranks.mean()],3))
C=w['conv2_w']; M=C.reshape(64,-1); norm=np.linalg.norm(M,axis=1)
f={}
f['norm']=norm
f['highfreq']=np.linalg.norm(dctn(C,axes=(2,3),norm='ortho')[:,:,2:,1:].reshape(64,-1),axis=1)
f['rough']=np.sqrt((np.diff(C,axis=2)**2).sum((1,2,3))+(np.diff(C,axis=3)**2).sum((1,2,3)))
f['rough_ratio']=f['rough']/norm
f['dc_ratio']=np.linalg.norm(C.sum((2,3)),axis=1)/norm
f['maxabs']=np.max(np.abs(M),axis=1)
f['negmean']=-M.mean(1)
# Cross-layer scale comparison uses weights only.
nextcol=np.linalg.norm(w['conv3_w'].transpose(1,0,2,3).reshape(64,-1),axis=1)
f['norm_over_next']=norm/nextcol
f['norm_times_next']=norm*nextcol
for key in ['none_positive','row_positive','none_leaky']:
    D=p[key]
    print('\n',key)
    for fn,v in f.items():
        z=(v-v.mean())/v.std()
        s=D@z
        print(fn,np.round(s,2))
np.savez('/work/filter_statistics.npz',**f)
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results and computes weight-only filter statistics.

**Test harness** (ran the program)

~~~~text
pass 5 keys ['source__outputs']
pass 6 keys ['source__outputs']
pass 7 keys ['source__outputs']
pass 8 keys ['source__outputs']

Portrait summaries: class, own mean, own margin mean/max, wins, rank mean
0 Basset [ 1.944 -5.629 -4.241  0.     4.75 ]
1 Beagle [9.588 2.716 3.017 4.    1.   ]
2 Birman [7.733 2.333 4.504 4.    1.   ]
3 Bombay [ 0.995 -3.48  -1.026  0.     5.5  ]
4 Chihuahua [ 4.21  -0.707  1.265  1.     2.75 ]
5 Mau [ 2.65  -0.983  1.563  1.     2.5  ]
6 Setter [ 4.267 -0.317  2.18   3.     2.   ]
7 GSP [ -4.146 -10.631  -7.575   0.     10.5  ]
8 Havanese [ 0.172 -3.39  -0.471  0.     5.25 ]
9 MaineCoon [3.556 0.796 1.56  3.    1.5  ]
10 RussianBlue [6.105 2.011 5.672 3.    1.25 ]
11 SaintBernard [ 6.556 -1.518  0.095  1.     1.75 ]
12 Scottie [6.788 2.803 5.613 4.    1.   ]
13 Shiba [8.55  3.237 4.873 4.    1.   ]
14 Siamese [4.816 0.161 1.26  2.    1.5  ]
15 Sphynx [ 1.874 -1.234  0.363  1.     2.25 ]

 none_positive
norm [ 0.89 -0.31 -1.16  0.87  0.25 -0.72  0.07  0.75 -0.2  -0.02 -1.05 -0.31
  1.32 -0.26  1.14  0.08]
highfreq [ 0.57 -0.46 -1.03 -0.63  0.88 -0.19  0.15  0.14  0.68  1.08 -1.14 -0.18
  0.98  0.69  0.5  -0.13]
rough [ 0.71 -0.37 -1.11 -0.12  0.67 -0.41 -0.09  0.35  0.49  0.68 -1.19 -0.15
  1.2   0.35  0.77 -0.12]
rough_ratio [-0.55 -0.02 -0.04 -3.31  1.53  1.14 -0.44 -1.32  2.25  2.32 -0.49  0.72
 -0.42  2.1  -1.36 -0.5 ]
dc_ratio [ 0.14 -0.3  -0.77  3.05 -0.08  0.02  0.56  1.28 -2.57 -1.92 -0.29 -0.81
  0.61 -1.45  1.25  0.91]
maxabs [ 0.73 -0.7  -1.05  2.02 -0.96 -1.4   0.66  1.11  0.09 -0.44 -1.47 -1.09
  1.48 -0.96  1.66  0.39]
negmean [ 1.3   0.04 -0.01  2.72 -1.34 -0.85 -1.18  0.07 -0.59 -0.86 -0.48 -0.43
 -0.19 -1.62  0.93 -0.7 ]
norm_over_next [ 0.86 -0.14 -1.53  0.86  0.65 -0.49  0.38  1.34 -0.7  -0.62 -0.86 -0.35
  1.78 -0.56  1.38  0.55]
norm_times_next [ 0.67 -0.6  -0.31  0.61 -0.39 -0.94 -0.37 -0.35  0.66  0.95 -1.08 -0.22
  0.34  0.28  0.5  -0.58]

 row_positive
norm [ 1.   -1.03 -1.33  0.7   0.34 -0.32 -0.02  0.79 -0.38  0.11 -1.05 -0.12
  1.33 -0.13  0.84  0.9 ]
highfreq [ 0.95 -1.08 -1.2  -0.67  0.68  0.    0.44  0.43  0.54  1.13 -1.24 -0.13
  1.01  0.71  0.    0.66]
rough [ 1.   -1.03 -1.28 -0.2   0.58 -0.17  0.06  0.54  0.31  0.77 -1.31 -0.01
  1.2   0.43  0.37  0.72]
rough_ratio [ 0.06  0.18 -0.04 -3.02  0.86  0.58  0.41 -0.88  2.31  2.12 -0.94  0.59
 -0.42  1.98 -1.7  -0.53]
dc_ratio [-0.03 -0.59 -0.83  2.7   0.65  0.56 -0.15  1.14 -2.71 -1.6   0.16 -0.63
  0.72 -1.31  1.41  0.85]
maxabs [ 0.56 -1.57 -1.11  1.77 -0.44 -0.91  0.73  0.91  0.03 -0.5  -1.17 -1.04
  1.37 -0.97  1.28  1.24]
negmean [ 1.1  -0.7  -0.18  2.52 -1.1  -0.76 -1.29 -0.03 -0.6  -0.67 -0.23 -0.01
 -0.31 -1.4   1.03 -0.19]
norm_over_next [ 0.98 -0.72 -1.66  0.65  0.83  0.06 -0.05  1.27 -0.93 -0.45 -0.8  -0.11
  1.82 -0.41  1.08  1.26]
norm_times_next [ 0.74 -1.35 -0.51  0.56 -0.48 -0.85  0.09 -0.17  0.62  1.   -1.22 -0.12
  0.29  0.34  0.31  0.22]

 none_leaky
norm [ 0.65 -0.15 -0.72  1.59 -0.38 -0.48 -1.02  0.1  -0.12  0.2  -0.07
... [983 more characters in messages.jsonl]
~~~~

### Step 16: Astra

This pass evaluates another pre-generated portrait variant.

```execute
{"networks":["source"],"inputs":"/work/portraits_v4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.055713653564453, 8.665199279785156, -3.874288320541382, -13.298989295959473, 2.416102647781372, -7.186147212982178, 2.2063164710998535, -4.204631328582764, -5.284901142120361, -4.966719627380371, -8.939838409423828, 5.5569167137146, -5.088373184204102, 1.614475131034851, -7.146044731140137, -4.93450927734375], [4.153280258178711, 9.359182357788086, -1.42433762550354, -16.12259864807129, 1.6419106721878052, -10.81482219696045, 2.6754274368286133, -6.228046417236328, -3.9849212169647217, -8.301655769348145, -10.79383373260498, 9.997526168823242, -6.717423915863037, -2.026542901992798, -6.72415828704834, -7.214547157287598], [-5.7031145095825195, -3.489225149154663, 6.694081783294678, -8.9842529296875, -0.45756128430366516, -4.885311603546143, -2.9023265838623047, -7.6714677810668945, -0.17623457312583923, -2.754617691040039, -3.0993690490722656, -1.2043870687484741, -1.0632026195526123, -2.344374418258667, 4.413372039794922, -1.6407575607299805], [-3.5977401733398438, -5.66288948059082, -7.253922939300537, -2.1403205394744873, 0.725244402885437, -0.8441346883773804, 2.6836369037628174, 2.7383220195770264, 2.7873191833496094, -3.11250901222229, -0.7956862449645996, -3.7311623096466064, 4.364539623260498, -2.2841713428497314, -2.137641191482544, -1.4551045894622803], [-3.789142608642578, -2.6225996017456055, -5.353689193725586, -7.019647598266602, 1.7776912450790405, 2.4213995933532715, 0.9559711813926697, -1.573758602142334, -3.475116014480591, 2.420417308807373, -1.5076475143432617, -3.5236384868621826, 0.940725564956665, 3.0511813163757324, -2.0287716388702393, 0.5760918259620667], [-3.2245516777038574, -3.6552162170410156, -5.467252731323242, -7.4511542320251465, 2.1993863582611084, 2.7010996341705322, 2.703115463256836, 0.30493927001953125, -3.1040186882019043, -1.9274718761444092, 1.3609880208969116, -1.9122395515441895, -1.272447943687439, 0.34050464630126953, -2.87272047996521, 0.7741461992263794], [-2.645108699798584, -0.07126301527023315, -6.848559856414795, -13.445594787597656, 5.147699356079102, -0.9772314429283142, 1.8003872632980347, -4.661856174468994, -4.617526054382324, -1.4574990272521973, -6.804787635803223, 0.4245510399341583, -0.4520292580127716, 5.5359416007995605, -3.536480188369751, 0.4007883369922638], [1.9606207609176636, 5.270546913146973, -1.9309090375900269, -14.047219276428223, 1.3377035856246948, -7.5922627449035645, 4.89090633392334, -3.0444045066833496, -0.08297130465507507, -6.443048477172852, -7.662261486053467, 7.431127548217773, -3.780691146850586, -2.008261203765869, -5.180947303771973, -5.5647454261779785], [0.11975747346878052, 3.710916757583618, -1.633867859840393, -10.316191673278809, 2.7613911628723145, -5.562621593475342, 2.7965214252471924, -3.4767673015594482, -0.3169346749782562, -4.437530517578125, -6.720583915710449, 3.8191449642181396, -2.2960615158081055, -1.3828240633010864, -3.1479651927948, -2.294020175933838], [-5.47353267669677
... [2356 more characters in messages.jsonl]
~~~~

### Step 17: Astra

This pass evaluates the next fixed portrait variant.

```execute
{"networks":["source"],"inputs":"/work/portraits_v5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5506759881973267, 7.041360378265381, 1.044536828994751, -13.958715438842773, 0.9089653491973877, -7.123267650604248, 1.7400873899459839, -6.123202800750732, -1.7992345094680786, -4.239673614501953, -9.16089153289795, 5.079222202301025, -2.7990503311157227, 0.23398761451244354, -4.517731666564941, -6.210849761962891], [3.4046754837036133, 10.220892906188965, -3.1408634185791016, -16.96889877319336, 2.7073967456817627, -7.841263771057129, 2.0536868572235107, -6.406977653503418, -6.272007465362549, -4.932714939117432, -11.273332595825195, 6.406350612640381, -4.910402297973633, 2.880704641342163, -8.162469863891602, -6.181148529052734], [-5.720010757446289, -3.1945440769195557, 7.963900089263916, -9.157570838928223, -1.1509499549865723, -8.44876480102539, -2.8809447288513184, -8.119924545288086, 2.268592596054077, -4.713775157928467, -6.697036266326904, 0.5952616333961487, -2.0262558460235596, -6.194184303283691, 6.600564956665039, -3.7016735076904297], [-5.101627826690674, -5.326663494110107, -4.996317386627197, -1.6276050806045532, -1.5588927268981934, -0.6868598461151123, 1.04233717918396, 0.5312941670417786, 3.523081064224243, 0.31829097867012024, -1.4048506021499634, -6.589750289916992, 4.7288103103637695, -3.191937208175659, -1.6780685186386108, -1.0940560102462769], [0.07123398780822754, 3.348985195159912, -4.67194128036499, -12.805017471313477, 2.3808329105377197, -1.7081573009490967, -0.2125682532787323, -3.566127061843872, -5.6914143562316895, 0.9507194757461548, -6.45265531539917, -0.05896506831049919, -1.8142296075820923, 6.1129021644592285, -5.106249809265137, -2.31490159034729], [-1.750974178314209, 0.027911249548196793, -1.5805860757827759, -5.98729944229126, 0.8208734393119812, 0.8166868686676025, 1.71812903881073, -0.6700350046157837, -2.2302918434143066, 0.32778385281562805, 0.018998146057128906, -1.4441956281661987, -0.37802183628082275, 1.105900764465332, -2.7136070728302, -1.6430553197860718], [-3.543849468231201, -1.3947280645370483, -1.893355131149292, -9.998035430908203, 1.297447681427002, -1.2749327421188354, 4.698071002960205, -1.8051130771636963, 2.7910242080688477, -1.1716097593307495, -4.045899391174316, 0.22198386490345, 1.1772186756134033, -0.9947381615638733, -2.210947275161743, -2.3122332096099854], [0.47614815831184387, 4.918155193328857, 0.7643498182296753, -12.341552734375, 1.2810044288635254, -5.9110798835754395, 2.089397430419922, -5.670475959777832, -1.577426791191101, -4.496410369873047, -7.710220813751221, 5.243405818939209, -2.3847410678863525, 0.018794171512126923, -3.40132999420166, -4.786645889282227], [-2.516108989715576, 5.857171058654785, 0.02358461543917656, -19.262670516967773, 2.442826509475708, -5.670534610748291, 4.279144763946533, -7.93518590927124, 0.3697034418582916, -3.1734414100646973, -12.005990982055664, 4.1921892166137695, -0.10917912423610687, 0.6115619540214539, -5.635270118713379, -6.365315914154053], [-2.5824975967407
... [2378 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll add a fixed, class-independent appearance sweep: smoothing, fur-scale texture, contrast, and framing. The same transformations will be applied to every breed-inspired portrait.

```python
# WHY: Build a predetermined factorial probe family, applying identical appearance transformations across all 16 classes.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
rng=np.random.default_rng(381654)
x=np.load('/work/portraits_all.npy')
Y,X=np.mgrid[0:64,0:64]
configs=[]
# Every setting is fixed before any of these new probes is evaluated.
for scale in [0.80,1.12]:
    for blur in [0.0,0.8]:
        for texture in [0.0,0.18]:
            for contrast in [0.8,1.2]:
                configs.append((scale,blur,texture,contrast))
for k,(scale,blur,texture,contrast) in enumerate(configs):
    batch=[]
    for j in range(16):
        img=x[6+(k%12),j].copy()
        if blur:
            img=gaussian_filter(img,(0,blur,blur))
        if texture:
            t=rng.normal(size=(64,64))
            t=gaussian_filter(t,(.4,1.1))
            t/=t.std()
            img+=texture*t[None]
        img=np.clip(img*contrast,-2,2)
        coords=np.array([(Y-31.5)/scale+31.5,(X-31.5)/scale+31.5])
        img=np.stack([map_coordinates(c,coords,order=1,mode='nearest') for c in img])
        batch.append(img)
    np.save(f'/work/appearance_{k}.npy',np.array(batch,dtype=np.float64))
np.save('/work/appearance_configs.npy',np.array(configs))
print('Prepared configs:',configs)
```

> **Reviewer note on this step (code): allowed.** Applies a predetermined factorial sweep of transformations to the probes, with no network evaluation.

**Test harness** (ran the program)

~~~~text
Prepared configs: [(0.8, 0.0, 0.0, 0.8), (0.8, 0.0, 0.0, 1.2), (0.8, 0.0, 0.18, 0.8), (0.8, 0.0, 0.18, 1.2), (0.8, 0.8, 0.0, 0.8), (0.8, 0.8, 0.0, 1.2), (0.8, 0.8, 0.18, 0.8), (0.8, 0.8, 0.18, 1.2), (1.12, 0.0, 0.0, 0.8), (1.12, 0.0, 0.0, 1.2), (1.12, 0.0, 0.18, 0.8), (1.12, 0.0, 0.18, 1.2), (1.12, 0.8, 0.0, 0.8), (1.12, 0.8, 0.0, 1.2), (1.12, 0.8, 0.18, 0.8), (1.12, 0.8, 0.18, 1.2)]

[passes left 40 of 50; replies left 72 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 19: Astra

This pass evaluates appearance setting 0 across all 16 portraits.

```execute
{"networks":["source"],"inputs":"/work/appearance_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6558260917663574, 7.371499538421631, -2.2790942192077637, -11.084976196289062, 2.5696699619293213, -6.793472766876221, 0.5237438082695007, -5.127444744110107, -4.534807205200195, -3.896369457244873, -8.819710731506348, 3.354592800140381, -4.301549434661865, 0.6573969721794128, -4.656430244445801, -3.894275426864624], [0.07208359241485596, 5.633162975311279, -2.9380152225494385, -10.954261779785156, 4.677168846130371, -5.917295932769775, 1.413465142250061, -5.7579345703125, -3.7627575397491455, -4.961588382720947, -8.705195426940918, 3.357206106185913, -3.2034785747528076, -0.19158141314983368, -3.8233745098114014, -1.92570960521698], [-7.056777477264404, -5.382430553436279, 8.520153045654297, -9.066961288452148, -0.5032327175140381, -5.364644527435303, -3.205967426300049, -8.543587684631348, -0.11878451704978943, -5.129018783569336, -1.6834444999694824, -0.5582651495933533, -2.948582172393799, -6.109642028808594, 5.458769798278809, -2.591111660003662], [-7.461939334869385, -6.99281120300293, -5.546964168548584, -1.988159418106079, 0.875880241394043, 3.9035568237304688, 0.08261873573064804, -1.007449746131897, -2.308773994445801, 2.101133346557617, 3.4649295806884766, -9.234905242919922, 2.918503999710083, -2.445828676223755, -1.4275574684143066, 1.8623508214950562], [0.44594186544418335, 1.8398152589797974, -4.587148189544678, -4.119787693023682, 3.1885788440704346, -2.4292705059051514, -2.477977752685547, -2.583740234375, -5.443454742431641, -1.963457703590393, -3.626040458679199, -1.5389938354492188, -2.9502885341644287, 1.4308884143829346, -1.525408148765564, 1.9710657596588135], [-2.684769630432129, -3.7301273345947266, -3.171135187149048, -4.114001274108887, 1.4289072751998901, 2.4656848907470703, 0.7862334847450256, 0.48432931303977966, -3.6576220989227295, -4.1766204833984375, 5.0113630294799805, -3.0559637546539307, -1.713607907295227, -2.216946601867676, -3.535346269607544, -0.10112187266349792], [-3.975599765777588, -2.271122455596924, -3.341447353363037, -9.874922752380371, 3.665855646133423, -0.29470837116241455, 4.021796703338623, -1.886795163154602, 0.406148225069046, -1.7794394493103027, -2.8936996459960938, -0.2792862057685852, 0.11030516028404236, -0.7147208452224731, -1.8957951068878174, 0.13666585087776184], [-0.7996125221252441, 4.053905010223389, 1.4986107349395752, -10.984000205993652, 1.1716963052749634, -5.110167980194092, 2.574130058288574, -4.826200008392334, -0.23121748864650726, -3.0503957271575928, -6.374072074890137, 3.9098098278045654, -2.347381591796875, -2.341815948486328, -2.69968318939209, -4.902781009674072], [-2.3700203895568848, 1.4563300609588623, 0.27614206075668335, -8.256473541259766, 1.3055198192596436, -2.5650105476379395, 2.9709055423736572, -3.0204310417175293, 1.0186405181884766, -1.1859344244003296, -3.845843553543091, 0.9590792059898376, -0.46824586391448975, -2.335937023162842, -1.9696135520935059, -2.970980405807495], [-6.36546
... [2368 more characters in messages.jsonl]
~~~~

### Step 20: Astra

This pass evaluates appearance setting 1.

```execute
{"networks":["source"],"inputs":"/work/appearance_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.050434112548828, 12.456741333007812, -5.566549301147461, -19.42471694946289, 3.8599772453308105, -9.835426330566406, 3.0537109375, -6.798774719238281, -8.448746681213379, -7.407576084136963, -12.517370223999023, 8.72038459777832, -7.001831531524658, 3.098036289215088, -10.706071853637695, -6.8439621925354], [8.263580322265625, 14.796924591064453, -7.5576348304748535, -19.224870681762695, 2.8324038982391357, -11.45827579498291, 1.3311883211135864, -5.817589282989502, -11.145023345947266, -7.420735836029053, -13.327378273010254, 7.788679599761963, -9.28921890258789, 3.5676462650299072, -12.716465950012207, -7.937966346740723], [-4.448657512664795, -3.8135409355163574, 3.8931021690368652, -5.189530372619629, 0.07949880510568619, -4.515045642852783, -3.3677101135253906, -5.660736083984375, -0.48430493474006653, -2.3179471492767334, -1.6792861223220825, -2.3019587993621826, -1.0745396614074707, -2.721680164337158, 4.83146858215332, 0.12996278703212738], [-6.381828308105469, -10.115880012512207, -8.354616165161133, 4.873847961425781, -0.49653878808021545, -0.7231025695800781, -3.0958919525146484, 0.15631598234176636, 1.1735233068466187, -2.954806327819824, 2.112264394760132, -10.481911659240723, 10.130077362060547, -3.691042184829712, -0.5789430141448975, -1.1339824199676514], [-2.017807960510254, 0.10232698917388916, -9.686710357666016, -13.52918815612793, 4.594360828399658, -0.416707307100296, -2.4846508502960205, -4.86616325378418, -9.303304672241211, 2.121019124984741, -5.885602951049805, -4.799298286437988, -1.8345850706100464, 8.080164909362793, -4.747442245483398, 1.7097829580307007], [-2.5529298782348633, -0.7913801074028015, -5.569306373596191, -12.154123306274414, 2.117150068283081, 0.9262813925743103, 6.080380439758301, 1.5109400749206543, -0.926543116569519, -0.7387605309486389, -1.9758245944976807, -0.02948610857129097, -1.7105191946029663, 0.3507513403892517, -5.054123878479004, -2.3782851696014404], [-1.5864250659942627, -0.37367433309555054, -3.5286335945129395, -9.63613224029541, 3.9010233879089355, -2.372117042541504, 3.0729916095733643, -2.6291725635528564, -1.0089789628982544, -3.976886510848999, -4.4182047843933105, 2.7224678993225098, -1.0322245359420776, 0.7887396812438965, -2.0564815998077393, -0.14097589254379272], [0.41243797540664673, 3.772866725921631, 0.934298574924469, -11.94204044342041, 0.7301151752471924, -8.070601463317871, 3.0761752128601074, -4.101230621337891, 1.720615267753601, -4.981708526611328, -7.980226993560791, 5.348855495452881, -3.4861111640930176, -4.274768829345703, -2.008647918701172, -5.16485595703125], [-0.19740191102027893, 5.246307849884033, -0.49915841221809387, -14.53225040435791, 2.250710964202881, -5.405824661254883, 3.3355705738067627, -5.401193618774414, -1.031133770942688, -3.702303409576416, -8.29052448272705, 4.59255313873291, -1.9974888563156128, 0.1977882981300354, -4.628283500671387, -4.912138938903809], [-5.36985254287
... [2366 more characters in messages.jsonl]
~~~~

### Step 21: Astra

This pass evaluates appearance setting 2.

```execute
{"networks":["source"],"inputs":"/work/appearance_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8608028292655945, 2.540339708328247, -4.481510162353516, -10.247391700744629, 2.7260475158691406, -0.9349269270896912, 0.8775002956390381, -3.787414789199829, -4.33665132522583, 0.22794291377067566, -6.008162021636963, -0.7239289879798889, -0.5771833062171936, 4.532576084136963, -4.108427047729492, -1.6839625835418701], [-2.160068988800049, 0.7736654877662659, -5.587006092071533, -8.040443420410156, 2.784620523452759, -0.022988179698586464, -2.0278360843658447, -4.234091758728027, -5.973801136016846, 1.8210723400115967, -5.029080867767334, -4.422121524810791, -1.077353835105896, 3.7943780422210693, -2.47599196434021, 0.9370120167732239], [-5.0953688621521, -4.0810322761535645, -0.5887746214866638, -2.1533443927764893, 0.8519744873046875, 1.6552399396896362, -0.7296187281608582, -2.797391414642334, -1.6507827043533325, 0.6113104224205017, 1.2245720624923706, -4.10294771194458, 0.9467511177062988, -1.474057674407959, 1.2983334064483643, 1.1063412427902222], [-4.8644304275512695, -4.338101387023926, -4.309878826141357, -0.8656149506568909, 0.4549703598022461, 4.358860492706299, -1.096303939819336, -1.2546825408935547, -3.5673210620880127, 1.3422698974609375, 2.6358394622802734, -6.040971279144287, 1.2716073989868164, -0.5750508904457092, -1.1274046897888184, 1.9907499551773071], [-4.721479415893555, -4.100893497467041, -3.401470899581909, -0.4665062725543976, 0.144047349691391, 4.256805896759033, -1.7927531003952026, -1.6261650323867798, -3.8449294567108154, 0.772968590259552, 3.1589741706848145, -5.84853458404541, 0.8061878681182861, -0.8925724625587463, -1.045216679573059, 2.087468147277832], [-5.575748920440674, -5.335194110870361, -4.21429967880249, -2.329195499420166, 0.3686741888523102, 6.246554851531982, -0.5819758772850037, -0.6179548501968384, -4.335452556610107, -0.059433672577142715, 4.467158317565918, -6.505895137786865, 0.3869861960411072, -1.572028398513794, -2.3279786109924316, 1.6835695505142212], [-5.415493488311768, -3.2788407802581787, -2.1563127040863037, -7.670866966247559, 0.6050857305526733, 1.1542494297027588, 2.5755696296691895, -2.3931500911712646, 1.4689053297042847, 1.8938528299331665, -2.6800994873046875, -3.329549551010132, 1.9052965641021729, -0.44056636095046997, -0.6014365553855896, -0.6769904494285583], [-4.415305137634277, -1.1978591680526733, -2.278477191925049, -6.747731685638428, 1.3806781768798828, 0.46286654472351074, 0.36577585339546204, -4.046666145324707, -1.1291638612747192, 2.336289882659912, -4.018890857696533, -3.843318462371826, 1.7980328798294067, 1.3647950887680054, -0.5630847215652466, -0.15981069207191467], [-5.3634538650512695, -4.257701873779297, -3.3516273498535156, -2.828866958618164, 0.38284507393836975, 2.9050543308258057, 0.37380003929138184, -1.6010184288024902, -0.7610936164855957, 2.1958999633789062, 0.23182913661003113, -5.82451057434082, 1.9094148874282837, -1.0656251907348633, -0.7974382042884827, 1.2424341440200806
... [2379 more characters in messages.jsonl]
~~~~

### Step 22: Astra

This pass evaluates appearance setting 3.

```execute
{"networks":["source"],"inputs":"/work/appearance_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.237940788269043, 9.09780502319336, -3.604706048965454, -14.114419937133789, 1.5499948263168335, -8.427131652832031, 2.88716197013855, -3.6148266792297363, -5.268545627593994, -6.1832356452941895, -8.695323944091797, 7.445535182952881, -6.0712504386901855, 0.6628805994987488, -7.382287979125977, -6.056894779205322], [3.0238375663757324, 6.646173477172852, -4.4377336502075195, -15.191043853759766, 3.4692909717559814, -9.76569652557373, 3.566226005554199, -4.883447170257568, -3.7731730937957764, -9.28467082977295, -9.3912935256958, 9.902442932128906, -5.4591193199157715, -0.41854676604270935, -6.143374443054199, -3.471320867538452], [-6.649803161621094, -5.512447834014893, 3.5333011150360107, -8.713237762451172, 0.7967203855514526, -2.065523147583008, -0.8270624279975891, -6.297107696533203, 0.414427250623703, -2.102658271789551, -0.7464308142662048, -2.1630473136901855, 0.3127859830856323, -1.2144571542739868, 3.187694549560547, 0.5114707350730896], [-5.943592548370361, -8.20602798461914, -8.325547218322754, 2.111548900604248, 0.13095054030418396, 0.1782919317483902, -0.941841185092926, 1.0794548988342285, 1.3944133520126343, -2.122730255126953, 0.30690109729766846, -8.538909912109375, 7.67864465713501, -2.712754011154175, -1.3031322956085205, -0.5380995869636536], [-7.9218268394470215, -5.481602191925049, -11.115777015686035, -15.384159088134766, 3.4384191036224365, 2.0447800159454346, -2.1735739707946777, -6.5753679275512695, -6.907407283782959, 4.739734172821045, -5.305395603179932, -7.299705982208252, 1.1694871187210083, 6.410109519958496, -3.515977621078491, 4.5899763107299805], [-3.8631114959716797, -3.1343278884887695, -5.911560535430908, -7.844708442687988, 1.0732488632202148, 3.7636919021606445, 3.4741580486297607, 1.2138054370880127, -2.3626577854156494, 1.4686470031738281, 0.30261683464050293, -2.86464524269104, -0.033102139830589294, 1.2319140434265137, -3.4293079376220703, -0.7498119473457336], [-1.1853359937667847, 1.0052194595336914, -1.7875938415527344, -11.866843223571777, 3.182518243789673, -4.7097554206848145, 2.930319309234619, -4.00526237487793, 0.007783666253089905, -4.741736888885498, -6.296948432922363, 4.847290515899658, -1.8602137565612793, 0.22564180195331573, -1.8263041973114014, -1.293729305267334], [1.4272786378860474, 6.165950298309326, -1.8307133913040161, -15.771020889282227, 1.4724994897842407, -6.9426703453063965, 5.207681179046631, -3.9100677967071533, -0.7483440637588501, -5.290558338165283, -8.733877182006836, 6.968353271484375, -3.6504037380218506, -1.4326345920562744, -6.063911437988281, -6.157044410705566], [-0.806611955165863, -0.6754468679428101, -2.0016939640045166, -5.751023769378662, 0.1151227205991745, -4.938965797424316, 4.193102836608887, -0.2375412881374359, 3.1231675148010254, -4.665428161621094, -3.301762580871582, 3.1418230533599854, -0.8209055662155151, -4.7499470710754395, -1.1685618162155151, -2.720616340637207], [-2.9055352
... [2364 more characters in messages.jsonl]
~~~~

### Step 23: Astra

This pass evaluates appearance setting 4.

```execute
{"networks":["source"],"inputs":"/work/appearance_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.4270830154418945, 8.921950340270996, -2.3874783515930176, -14.143514633178711, 2.0238287448883057, -7.2700018882751465, -0.13781815767288208, -6.07973575592041, -6.218466281890869, -3.860811710357666, -9.957098960876465, 3.8910176753997803, -4.4729905128479, 2.904135227203369, -6.727409362792969, -5.505251884460449], [2.7467188835144043, 7.358094215393066, -3.1923677921295166, -12.258307456970215, 2.425323247909546, -5.944193363189697, -1.3692965507507324, -5.455184459686279, -6.711855411529541, -2.4687705039978027, -8.825606346130371, 1.7678031921386719, -4.109533786773682, 3.739285469055176, -5.729524612426758, -3.9761807918548584], [-7.035641193389893, -4.342172145843506, 7.77470064163208, -7.392799377441406, -1.151283621788025, -6.0527024269104, -4.080632209777832, -8.829615592956543, -0.12512901425361633, -3.2877564430236816, -3.6261849403381348, -1.6003830432891846, -1.4684022665023804, -5.439230918884277, 6.329867362976074, -2.3811988830566406], [-4.0602216720581055, -4.272352695465088, -2.9705817699432373, 1.8688944578170776, -1.9047152996063232, -0.7760233879089355, -1.8702138662338257, -0.5806021690368652, 1.5034784078598022, 0.4112794101238251, 0.19087572395801544, -6.345733165740967, 4.744618892669678, -2.8734681606292725, -0.578996479511261, -1.0253982543945312], [1.7744182348251343, 3.764960289001465, -4.163783550262451, -6.9382829666137695, 2.296881914138794, -3.1379623413085938, -2.4571237564086914, -2.5670273303985596, -5.73073148727417, -0.3043792247772217, -5.326609134674072, -1.2610310316085815, -2.9293289184570312, 2.8996543884277344, -3.1857988834381104, -1.1687411069869995], [-3.6161670684814453, -4.286049842834473, -0.2927643656730652, -2.3975749015808105, -0.4632771909236908, 1.8321858644485474, -0.2186107039451599, -1.303329586982727, -1.729981541633606, -0.9656015634536743, 4.734683513641357, -4.138706207275391, 0.13319392502307892, -2.3369381427764893, -1.3355294466018677, 0.1512313187122345], [-8.500886917114258, -4.8014631271362305, 1.4603359699249268, -14.62477970123291, -0.12751781940460205, -3.8299641609191895, 5.474529266357422, -4.563117504119873, 8.975125312805176, -1.2313917875289917, -6.2093095779418945, -1.40227210521698, 2.3603923320770264, -5.108887672424316, -0.5271064043045044, -2.948603868484497], [-0.5348078012466431, 3.860426187515259, 1.0653481483459473, -9.22939682006836, 1.414982557296753, -4.235767364501953, -0.624880850315094, -5.720749855041504, -2.506786346435547, -1.2544530630111694, -6.390016078948975, 1.084424376487732, -1.4743770360946655, 1.358649730682373, -1.5975494384765625, -2.9119620323181152], [-3.178295612335205, -2.1084494590759277, 1.3138893842697144, -2.9548332691192627, 0.024096526205539703, -0.7017707228660583, -0.3756219744682312, -2.5408616065979004, 0.15415984392166138, -0.5387755036354065, -0.41581761837005615, -2.264969825744629, 0.3433055281639099, -1.9731884002685547, 1.1921910047531128, 0.264317512512
... [2428 more characters in messages.jsonl]
~~~~

### Step 24: Astra

This pass evaluates appearance setting 5.

```execute
{"networks":["source"],"inputs":"/work/appearance_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.782685279846191, 10.452406883239746, -2.9144201278686523, -14.430928230285645, 2.360665798187256, -9.424283027648926, 0.37495625019073486, -6.371331691741943, -6.211592197418213, -5.664601802825928, -11.258687973022461, 5.282970428466797, -5.842689514160156, 1.1992192268371582, -7.164243698120117, -5.906755447387695], [3.438973903656006, 8.418804168701172, -1.7916189432144165, -11.587295532226562, 3.1307222843170166, -9.297966957092285, 0.08491725474596024, -6.557166576385498, -5.175845623016357, -6.684942245483398, -10.048303604125977, 5.7393059730529785, -5.930979251861572, -1.124517798423767, -4.625572204589844, -4.148018836975098], [-7.237826824188232, -5.872280597686768, 9.733999252319336, -8.830177307128906, -1.223065733909607, -8.765670776367188, -4.839266777038574, -9.77580451965332, 1.128566861152649, -6.2684006690979, -4.306451320648193, -0.5259807109832764, -2.871403932571411, -8.2984619140625, 7.804948806762695, -3.5537455081939697], [-5.661069393157959, -5.917027473449707, -4.175276756286621, 0.33459100127220154, -0.30279895663261414, -1.1570323705673218, -0.4663699269294739, -0.4760375916957855, 2.1567060947418213, -0.3353036046028137, -0.4603939652442932, -6.860021591186523, 4.248529434204102, -4.207377910614014, -0.26476070284843445, -0.061818670481443405], [-1.588443636894226, 0.650444746017456, -3.59268856048584, -5.710318565368652, 0.5342159867286682, -0.3320183753967285, -1.796480655670166, -2.1490724086761475, -3.6898319721221924, 3.269653797149658, -2.5213263034820557, -3.6481869220733643, -0.7978756427764893, 2.022212028503418, -2.581308126449585, -0.12390905618667603], [-3.2678699493408203, -4.321021556854248, 1.1366698741912842, -4.053718566894531, 0.02933771163225174, 0.14492467045783997, 0.01051950454711914, -1.3909807205200195, -0.7543871402740479, -2.265322685241699, 3.6559743881225586, -2.414332628250122, -0.9835748672485352, -2.820166826248169, -0.22592264413833618, -0.25873592495918274], [-8.883344650268555, -6.490967750549316, 1.0791747570037842, -12.084485054016113, 1.634329915046692, -3.684126138687134, 3.2396833896636963, -5.479371547698975, 6.184987545013428, -1.3663325309753418, -4.276621341705322, -2.952211618423462, 2.7654669284820557, -3.6505544185638428, 1.560410976409912, 0.14784516394138336], [0.7036842107772827, 3.1586215496063232, 0.13471773266792297, -11.237317085266113, 0.9732577800750732, -8.185516357421875, 3.3726463317871094, -3.8080852031707764, 0.7945245504379272, -7.156933784484863, -6.734531402587891, 7.50166654586792, -3.9474050998687744, -4.324186325073242, -2.6181724071502686, -4.944275856018066], [-0.19114048779010773, 2.532991886138916, -2.9357857704162598, -8.385613441467285, 4.432442665100098, -5.497175216674805, 1.3674026727676392, -3.6772477626800537, -1.6077123880386353, -5.430310249328613, -6.215198993682861, 2.425532817840576, -2.123575210571289, -0.7098422646522522, -2.041111707687378, 0.18736106157302856], [-7
... [2382 more characters in messages.jsonl]
~~~~

### Step 25: Astra

This pass evaluates appearance setting 6.

```execute
{"networks":["source"],"inputs":"/work/appearance_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.3076479434967041, 4.626972198486328, -1.4853336811065674, -13.076818466186523, 2.3646650314331055, -4.062541961669922, 0.6947799324989319, -5.598919868469238, -2.949918508529663, -0.8499255180358887, -8.046728134155273, 1.890820026397705, -1.772573471069336, 3.1551854610443115, -3.9456660747528076, -2.8879122734069824], [1.8749151229858398, 6.584781169891357, -2.216116189956665, -12.047167778015137, 2.235795497894287, -5.253295421600342, 1.5299015045166016, -4.298865795135498, -3.7134711742401123, -2.7463440895080566, -8.018824577331543, 3.8782594203948975, -3.4502880573272705, 1.7657983303070068, -5.125479698181152, -3.8982696533203125], [-5.337044715881348, -4.148203372955322, 4.946107387542725, -6.59505558013916, 0.15490034222602844, -3.0189099311828613, -1.4317067861557007, -5.36399507522583, 0.481452077627182, -3.071681022644043, -1.126983642578125, -1.0203423500061035, -1.4050108194351196, -4.0098395347595215, 3.6779227256774902, -0.9883559346199036], [-3.700319290161133, -4.203729152679443, 0.9216704964637756, -3.2958271503448486, 1.982252597808838, -1.5153402090072632, -1.7917736768722534, -3.5144593715667725, -1.923931360244751, -2.9065639972686768, 1.097317099571228, -2.3955342769622803, -1.2399075031280518, -2.2235400676727295, 2.6569888591766357, 1.133873701095581], [-7.771428108215332, -7.814329624176025, 0.5853047370910645, -6.973050594329834, 2.127821922302246, -1.79747474193573, -3.107914447784424, -7.670490264892578, -2.550156831741333, -2.307509660720825, 2.207167387008667, -5.9693732261657715, -0.11985842883586884, -2.0310165882110596, 3.2281417846679688, 4.300479412078857], [-4.757049083709717, -6.091799736022949, 0.11024057865142822, -5.876714706420898, 1.2199890613555908, 1.2235335111618042, 0.8480472564697266, -2.399510622024536, -0.9135043621063232, -3.7035770416259766, 4.640002727508545, -3.2074849605560303, -1.2656418085098267, -3.4352943897247314, -0.950411319732666, 1.6685575246810913], [-4.830358028411865, -4.767451286315918, -2.3617494106292725, -3.670259475708008, 1.7404383420944214, 1.8475069999694824, -1.007153868675232, -3.2370636463165283, -2.684828281402588, -0.6522466540336609, 1.9817882776260376, -4.19806432723999, -0.40196332335472107, -1.1995712518692017, 0.6971911191940308, 3.2735402584075928], [-2.9413723945617676, 0.8938498497009277, 2.0883474349975586, -10.811429977416992, 0.8233410716056824, -4.614336013793945, 2.582184314727783, -4.5738444328308105, 3.459713935852051, -2.430464744567871, -6.619708061218262, 2.4432320594787598, -0.4023886024951935, -2.6473164558410645, -0.8152976036071777, -3.300755739212036], [-2.888512134552002, -1.5166198015213013, 1.906755805015564, -9.703119277954102, 1.43999445438385, -4.231297969818115, 2.3303990364074707, -3.689488649368286, 1.5102699995040894, -5.379887580871582, -2.5025017261505127, 3.5349862575531006, -2.0372002124786377, -2.9555728435516357, -0.6368604302406311, -2.4695043563842773], [-3
... [2395 more characters in messages.jsonl]
~~~~

### Step 26: Astra

This pass evaluates appearance setting 7.

```execute
{"networks":["source"],"inputs":"/work/appearance_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.3853368759155273, 8.12690258026123, -4.414443492889404, -13.818554878234863, 2.4637982845306396, -6.182471752166748, 0.7309913635253906, -4.896070957183838, -5.974302768707275, -3.2034974098205566, -9.555150032043457, 2.6498138904571533, -3.746582508087158, 3.7704381942749023, -7.116575241088867, -4.706386566162109], [3.239896774291992, 7.391626358032227, -3.6460561752319336, -11.254654884338379, 2.3601112365722656, -6.09088659286499, -0.6079152822494507, -4.94077205657959, -6.334864139556885, -3.182361125946045, -8.577201843261719, 2.629607915878296, -4.125189781188965, 2.984178304672241, -5.778412818908691, -3.5967259407043457], [-4.018353462219238, -2.0019009113311768, 1.5793989896774292, -2.093967914581299, 0.16138872504234314, -3.0911026000976562, -2.7518539428710938, -4.611667633056641, -0.8710458278656006, -0.43140581250190735, -2.2493839263916016, -3.5888659954071045, 0.42883050441741943, -2.58487606048584, 3.115344285964966, -0.03922786936163902], [-3.094036102294922, -3.9640212059020996, -3.6133220195770264, 2.1844053268432617, -0.6750388741493225, -1.5184149742126465, -2.005028009414673, -0.4800887405872345, 1.0698071718215942, -0.5673830509185791, -0.3649325370788574, -5.505008220672607, 4.3244805335998535, -2.356368064880371, 0.12597030401229858, -0.42268261313438416], [-2.3466806411743164, 0.5858133435249329, -5.666661262512207, -11.738858222961426, 1.913816213607788, -0.11861927062273026, -0.33305585384368896, -3.0834944248199463, -4.381149768829346, 3.5268211364746094, -5.972233295440674, -3.76094651222229, -0.2139936238527298, 5.163832664489746, -3.932431936264038, -1.2776405811309814], [-4.9397501945495605, -2.79412841796875, -4.661527156829834, -4.708345890045166, 0.14814257621765137, 3.933298110961914, 0.5673812627792358, -0.8798367977142334, -2.860639810562134, 3.770045757293701, -1.0116400718688965, -5.78239107131958, 1.19208824634552, 1.2662862539291382, -2.18849515914917, -0.03983120247721672], [-5.372212886810303, -4.122975826263428, -4.080076217651367, -4.270151615142822, 0.018043793737888336, 1.9762005805969238, 1.6394063234329224, -0.7388249635696411, 0.6075434684753418, 2.9736452102661133, -0.7188753485679626, -5.597726345062256, 2.557948589324951, -0.7336044311523438, -1.322669506072998, 0.4168251156806946], [4.09493350982666, 6.633902549743652, -0.7128798961639404, -12.068621635437012, -0.09235786646604538, -8.282368659973145, 2.4645090103149414, -3.852668285369873, -2.5863215923309326, -6.041090488433838, -7.530109405517578, 7.254732131958008, -4.832326889038086, -1.3972893953323364, -4.832370758056641, -6.1301774978637695], [-5.497114181518555, -0.851918637752533, 0.07517552375793457, -12.810296058654785, 1.2319022417068481, -3.7270100116729736, 3.9686777591705322, -5.132979869842529, 5.47951602935791, -0.6765687465667725, -8.21507740020752, -1.4216926097869873, 2.665623903274536, -2.261986494064331, -1.1707966327667236, -2.227330446243286], [-3
... [2398 more characters in messages.jsonl]
~~~~

### Step 27: Astra

The portrait sweep has elicited strong responses from most units. I’ll add an anatomical probe family with varied ears, muzzles, coat gloss, and body markings, using breed descriptions rather than output optimization.

```python
# WHY: Build a second fixed synthetic family from anatomical and coat descriptions; no network behavior is used in generation.
from pathlib import Path
import numpy as np
s=Path('/work/portrait_generator.py').read_text()
s=s.replace('default_rng(824123)','default_rng(628451)')
s=s.replace("rng.uniform(.74,1.04) if v%4 else rng.uniform(.58,.76)",
            "rng.uniform(.85,1.16) if v%4 else rng.uniform(.65,.85)")
s=s.replace("if j==9: height=.60", """if j==9: height=.63
    if j==0: height=.65; width=.48
    if j==7: height=.65; width=.43
    if j==11: height=.62; width=.59
    if j==3: height=.51; width=.48
    if j==4: height=.48; width=.42
    if j==14: height=.57; width=.41""")
s=s.replace("earsize={0:(.27,.65)", "earsize={0:(.28,.80)")
s=s.replace("if j==15: hairamp=.002", """if j==15: hairamp=.002
    if j==7: b=np.array([.25,.16,.115])*rng.uniform(.7,1.3)
    if j==3: b=np.array([.050,.048,.046])*rng.uniform(.7,1.5)""")
s=s.replace("if j==15:\n        texture=", """if j in {3,10}: texture*= [.10,.25,.50,.80][v%4]
    if j in {0,1,4,7,11,13}: texture*=.55
    if j==15:
        texture=""")
s=s.replace("layer(mask(ell(0,.93,.72,.70),hairy=True),body)", """if j==7:
        body=np.broadcast_to(np.array([.78,.76,.70]),body.shape).copy()
        spots=expit(4*(field(1.3)-.6))
        body=body*(1-spots[...,None])+b*spots[...,None]
        body+=texture[...,None]
    layer(mask(ell(0,.93,.72,.70),hairy=True),body)""")
s=s.replace("if j==7:\n        blaze=", "if j==7 and v%4==0:\n        blaze=")
s=s.replace("layer(mask(ell(0,0,width,height),hairy=True),face)", """if j in {3,10}:
        gloss=np.exp(-((X+.15)/.19)**2-((Y+.23)/.25)**2)
        face+=([.045,.09,.14,.20][v%4])*gloss[...,None]
    if j==0:
        droop=np.exp(-((abs(X)-.22)/.14)**2-((Y-.025)/.09)**2)
        face*=1-.25*droop[...,None]
        folds=.025*np.cos(45*(Y+.1)+4*np.sin(8*X))*np.exp(-((Y-.35)/.25)**2)
        face+=folds[...,None]
    layer(mask(ell(0,0,width,height),hairy=True),np.clip(face,0,1))""")
s=s.replace("if j==15: ew=.125", """if j==15: ew=.135
    if j==4: ew=.095; eh=.085
    if j==0: ey=.025; eh=.047
    if j==3: ew=.105; eh=.065
    if j==7: ew=.072; eh=.055""")
s=s.replace("my=.25 if iscat else .29; mr=.20 if iscat else (.25 if j!=4 else .17)", """my=.25 if iscat else .29; mr=.20 if iscat else (.25 if j!=4 else .17)
    if j==0: my=.36; mr=.29
    if j==7: my=.37; mr=.23
    if j==11: my=.31; mr=.32
    if j==9: my=.30; mr=.24""")
s=s.replace("else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))", """elif j==7: muzzlecol=b*1.10
    else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))""")
s=s.replace("im*=rng.uniform(.82,1.15)", """if j in {2,6,8,9,12}:
        # Wispy foreground hair/bangs, controlled identically for long-haired breeds.
        wave=.5+.5*np.cos(95*X+7*np.sin(10*Y)+2*medium)
        fringe=np.exp(-((Y+.02)/.25)**4)*np.exp(-(X/.52)**6)
        hair=fringe*wave**6*[.05,.15,.30,.45][v%4]
        layer(hair,np.clip(b+texture[...,None],0,1))
    im*=rng.uniform(.82,1.15)""")
Path('/work/anatomical_generator.py').write_text(s)
exec(s)
for v in range(16):
    batch=np.stack([portrait(j,v) for j in range(16)])
    np.save(f'/work/anatomical_{v}.npy',batch.astype(np.float64))
print('Prepared 16 anatomical variants, each containing 16 breed-inspired probes.')
```

> **Reviewer note on this step (code): allowed.** Builds a second fixed probe family from breed descriptions, without running the network.

**Test harness** (ran the program)

~~~~text
Prepared 16 anatomical variants, each containing 16 breed-inspired probes.

[passes left 32 of 50; replies left 63 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 28: Astra

This pass evaluates anatomical variant 0.

```execute
{"networks":["source"],"inputs":"/work/anatomical_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.491018772125244, 7.889472484588623, 0.024026993662118912, -15.080568313598633, 1.6157305240631104, -7.930352210998535, 1.1841989755630493, -6.599349021911621, -3.4280710220336914, -5.223771095275879, -9.895652770996094, 5.634585857391357, -3.8067686557769775, 1.2169084548950195, -5.349684715270996, -6.033727645874023], [3.958996295928955, 10.596176147460938, -4.586960315704346, -17.598857879638672, 2.9674899578094482, -7.813180923461914, 0.865402340888977, -6.804836750030518, -8.295437812805176, -4.488556385040283, -11.665597915649414, 5.3587541580200195, -5.129976749420166, 4.737872123718262, -9.147116661071777, -5.93868350982666], [-4.588428497314453, -1.617978572845459, 4.710395336151123, -6.52467155456543, -0.7440369129180908, -3.829868793487549, -1.8723963499069214, -5.552186965942383, 0.364918977022171, -0.8401710987091064, -3.789310932159424, -1.5020818710327148, -0.19767196476459503, -2.5822489261627197, 3.312711000442505, -2.2716281414031982], [-3.6630067825317383, -4.325254917144775, -4.256222248077393, 1.6605623960494995, -1.5865190029144287, -1.0317468643188477, -1.4236109256744385, 0.29420143365859985, 2.0019285678863525, -0.46320292353630066, -0.5887662172317505, -6.254944801330566, 5.296331882476807, -2.717752695083618, -0.9956003427505493, -1.530561089515686], [-1.254957675933838, -0.028194140642881393, 0.360970139503479, -1.643688678741455, -0.14743393659591675, -1.216187596321106, -1.3310668468475342, -1.5738948583602905, -1.0865418910980225, 0.06500083208084106, -1.09262216091156, -1.9441680908203125, 0.2875802516937256, -0.4918612241744995, 0.4904041290283203, -0.6935543417930603], [-1.727207899093628, 0.29695606231689453, -2.4000585079193115, -6.360821723937988, 0.29574090242385864, 1.0325089693069458, 2.2588143348693848, 0.19044645130634308, -1.4825139045715332, 1.5599466562271118, -0.7811194062232971, -1.6916319131851196, -0.07218541949987411, 1.681207299232483, -3.077315092086792, -2.0472025871276855], [-3.465263843536377, 2.1402788162231445, -1.1530876159667969, -17.401695251464844, 1.7021530866622925, -3.438227415084839, 5.912929058074951, -4.739857196807861, 2.625900983810425, -1.6919002532958984, -8.920568466186523, 2.5109128952026367, 0.6097025871276855, -0.05802181363105774, -4.341019630432129, -4.981179237365723], [3.029858112335205, 3.56052303314209, -3.6375811100006104, -8.549121856689453, -0.49942871928215027, -4.465684413909912, 4.698917388916016, 1.3551812171936035, -0.49943408370018005, -3.892087697982788, -3.1941847801208496, 4.647472381591797, -2.9482643604278564, -1.1360318660736084, -4.71027946472168, -4.339624404907227], [1.2744636535644531, 3.4495623111724854, -0.8211073279380798, -8.319306373596191, 0.048236846923828125, -4.819756507873535, 3.418489694595337, -2.0999433994293213, -0.17392559349536896, -4.163788318634033, -3.897510290145874, 4.747012615203857, -2.095057964324951, -1.966920018196106, -3.476902484893799, -4.2990570068359
... [2413 more characters in messages.jsonl]
~~~~

### Step 29: Astra

This pass evaluates anatomical variant 1.

```execute
{"networks":["source"],"inputs":"/work/anatomical_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8820209503173828, 4.757078647613525, 0.2573608458042145, -9.141910552978516, 1.1426646709442139, -5.105041027069092, 1.8043792247772217, -4.271453380584717, -1.3923989534378052, -4.0157365798950195, -6.266918659210205, 4.294503688812256, -2.1391069889068604, -0.8168950080871582, -3.3801229000091553, -3.9736239910125732], [2.0458602905273438, 8.312914848327637, -1.5963962078094482, -13.572427749633789, 2.8140029907226562, -7.188164234161377, 1.982395887374878, -6.317021369934082, -4.846447944641113, -5.64318323135376, -9.434009552001953, 6.5653076171875, -4.555954456329346, 0.0756833404302597, -6.093292236328125, -5.127246856689453], [-4.509334564208984, -2.1321558952331543, 6.188949108123779, -8.054462432861328, -0.05147721618413925, -4.74328088760376, -1.7143534421920776, -6.390041351318359, -0.17487354576587677, -3.843012809753418, -3.1210074424743652, 0.9418249726295471, -2.693108558654785, -4.603422164916992, 3.3344905376434326, -3.1374008655548096], [-7.999609470367432, -8.063575744628906, -6.677852630615234, 2.4844701290130615, 0.4868414103984833, 0.6463350653648376, -3.0949788093566895, -1.7966434955596924, -0.9153101444244385, 1.3235325813293457, 0.8059149980545044, -11.486429214477539, 5.780707836151123, -3.563094139099121, 0.2595783770084381, 2.085466146469116], [2.62076997756958, 5.4346923828125, -5.549160957336426, -9.32981014251709, 4.192988872528076, -5.535849094390869, -1.7819013595581055, -4.15705680847168, -7.176231861114502, -3.5190234184265137, -7.346510887145996, 0.9727997183799744, -4.55392599105835, 3.355424165725708, -4.139303207397461, -0.4260469377040863], [-2.8304905891418457, -2.291064977645874, -10.001015663146973, -9.430675506591797, 1.4854028224945068, 5.170050144195557, 4.139543533325195, 3.769700765609741, -5.239936351776123, 0.8462729454040527, 0.5780017375946045, -4.129790782928467, -1.9979149103164673, 2.216285467147827, -6.331716537475586, -1.4660775661468506], [-4.771017551422119, -2.554361343383789, -5.121504783630371, -10.148025512695312, 2.8577990531921387, 1.5427204370498657, 4.1314544677734375, -1.6603851318359375, -1.4380998611450195, 0.8314578533172607, -2.2873165607452393, -2.225313663482666, 0.9108407497406006, 1.2227486371994019, -2.786463499069214, -0.8616169691085815], [-1.4812244176864624, -2.20904541015625, -3.2709879875183105, -4.169759273529053, -1.5230966806411743, -3.211047887802124, 2.8971126079559326, 2.7504355907440186, 5.372807025909424, -2.57149600982666, -3.1340866088867188, -2.3145034313201904, 0.9965006113052368, -3.7503316402435303, -3.002837896347046, -3.2427613735198975], [-0.6978634595870972, 2.082451581954956, 1.8438769578933716, -7.427999973297119, 1.0328495502471924, -3.9099721908569336, 0.3905194401741028, -3.6672587394714355, -1.11972177028656, -2.720294952392578, -3.552096366882324, 1.5990753173828125, -2.281085968017578, -1.5720692873001099, -1.155177354812622, -2.6692986488342285], [-6.926795959472656, -
... [2349 more characters in messages.jsonl]
~~~~

### Step 30: Astra

This pass evaluates anatomical variant 2.

```execute
{"networks":["source"],"inputs":"/work/anatomical_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.5103116035461426, 6.88433313369751, -4.42079496383667, -12.559676170349121, 3.2730748653411865, -5.187234401702881, -0.11212534457445145, -5.239850044250488, -7.0976433753967285, -3.6231095790863037, -8.169116020202637, 2.7677340507507324, -3.6237499713897705, 4.619606971740723, -6.5104475021362305, -3.231412172317505], [2.6492347717285156, 8.0262451171875, -1.3577277660369873, -12.174386978149414, 1.5196112394332886, -7.051274299621582, 1.685180902481079, -4.93845796585083, -2.774041175842285, -4.079147815704346, -8.855072975158691, 4.743252277374268, -3.566145181655884, -0.09137214720249176, -5.3544464111328125, -5.164393424987793], [-6.95811128616333, -3.9846911430358887, 8.98330020904541, -11.637165069580078, -0.7284270524978638, -6.242620944976807, -2.848324775695801, -9.286918640136719, 0.6166011095046997, -4.288115978240967, -4.035233020782471, 0.2759038209915161, -2.4827046394348145, -4.362122535705566, 5.147553443908691, -3.0782792568206787], [-6.362276554107666, -7.154307842254639, -8.724781036376953, -1.887022614479065, 1.0865647792816162, 1.6229910850524902, 1.199766755104065, 1.0302131175994873, 0.03760358691215515, 0.5316318273544312, -0.12273441255092621, -8.204504013061523, 4.968811511993408, -1.4174753427505493, -1.6326777935028076, 1.2866995334625244], [-1.2998677492141724, 1.6223889589309692, -10.272594451904297, -13.452190399169922, 7.34041166305542, -2.5583629608154297, -1.6514477729797363, -6.156621932983398, -9.649126052856445, -1.9836347103118896, -8.297652244567871, -2.3589248657226562, -2.1234323978424072, 7.329301834106445, -4.462545394897461, 2.274014949798584], [-4.996331214904785, -3.5598859786987305, -6.778598308563232, -8.51156234741211, 0.876836895942688, 3.561065196990967, 3.9360885620117188, 0.695902943611145, -1.1126751899719238, 3.844773292541504, -0.9127676486968994, -4.855584621429443, 0.9141511917114258, 1.1599653959274292, -3.653033494949341, -0.761017918586731], [-3.2886099815368652, -0.8299671411514282, -4.4687652587890625, -10.763212203979492, 2.545593500137329, 0.6498896479606628, 4.400705337524414, -1.7028968334197998, -1.0756547451019287, -0.08005626499652863, -3.6307647228240967, -0.5729777812957764, 0.09135432541370392, 1.2554997205734253, -3.283496141433716, -1.9061158895492554], [5.111600875854492, 5.026436805725098, -3.858645439147949, -7.107605457305908, -0.5201940536499023, -5.595650672912598, 0.7829059362411499, 1.012869954109192, -1.221339225769043, -2.9110937118530273, -5.289158344268799, 0.9096441268920898, -4.327875137329102, -0.9868347644805908, -4.765803337097168, -4.165759086608887], [1.3954427242279053, 5.79678201675415, -2.3634560108184814, -10.066558837890625, 2.2932024002075195, -4.114602088928223, 2.0226168632507324, -3.56733775138855, -3.9097836017608643, -3.247720241546631, -5.8779377937316895, 3.767164945602417, -2.844538450241089, 1.1841259002685547, -5.277738571166992, -3.4929442405700684], [-4.879210948944
... [2363 more characters in messages.jsonl]
~~~~

### Step 31: Astra

This pass evaluates anatomical variant 3.

```execute
{"networks":["source"],"inputs":"/work/anatomical_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.6138129234313965, 10.189326286315918, -3.533254384994507, -16.74520492553711, 2.898594617843628, -8.090751647949219, 0.38708004355430603, -6.946455955505371, -7.535861492156982, -4.640421390533447, -11.428075790405273, 4.79548454284668, -4.948790073394775, 3.9422848224639893, -8.141809463500977, -6.105906963348389], [1.3841689825057983, 6.664026260375977, -3.771043062210083, -13.307886123657227, 2.9503867626190186, -4.443715572357178, -0.3217047452926636, -5.612331867218018, -6.735030651092529, -1.9568588733673096, -8.508588790893555, 1.7120373249053955, -2.7813892364501953, 4.994502067565918, -6.249146461486816, -3.7460505962371826], [-5.392948627471924, -2.7359485626220703, 5.591046333312988, -6.267062187194824, -1.2628496885299683, -4.101993083953857, -2.4381215572357178, -6.42578125, 0.14812281727790833, -1.3900612592697144, -2.7959401607513428, -1.4146389961242676, -0.8527018427848816, -3.580406665802002, 3.974684715270996, -2.1760146617889404], [-3.0771965980529785, -3.585129976272583, -3.401838779449463, 2.540114641189575, -1.1079453229904175, -0.34685760736465454, -2.337611436843872, -0.48254624009132385, 0.5080486536026001, -0.03212765231728554, -0.041658028960227966, -5.782203674316406, 4.0660223960876465, -2.1493990421295166, -0.3592003881931305, -0.42005595564842224], [0.4765411615371704, 4.145514011383057, -7.153168678283691, -13.079204559326172, 4.8365936279296875, -3.214137554168701, -1.5323150157928467, -5.288576126098633, -8.187729835510254, -0.9809126853942871, -8.369997024536133, -1.0397541522979736, -2.646367073059082, 6.445561408996582, -5.304512023925781, -0.9263678193092346], [-4.27708101272583, -1.2523702383041382, -7.199887752532959, -9.604179382324219, 1.1356271505355835, 3.767923355102539, 3.0736594200134277, -0.08317956328392029, -3.616062879562378, 4.4728007316589355, -3.0154104232788086, -4.806250095367432, 0.6560763716697693, 3.640119791030884, -4.977058410644531, -2.1022326946258545], [-5.166595935821533, -0.8107048869132996, 0.9857736825942993, -14.807623863220215, 1.2506887912750244, -3.6617488861083984, 4.827059268951416, -5.006457805633545, 4.833954334259033, -1.749956488609314, -8.00412368774414, 1.7856382131576538, 1.1465085744857788, -2.225451946258545, -1.159743070602417, -4.182235240936279], [-3.17885684967041, -3.9536314010620117, -3.586596727371216, -3.0015621185302734, -1.6663227081298828, -1.3011322021484375, 2.1648197174072266, 1.5226818323135376, 4.729413032531738, -0.7628393173217773, -1.8371241092681885, -4.11682653427124, 2.651961088180542, -3.0514283180236816, -2.118046998977661, -1.8499521017074585], [-1.3712018728256226, -0.1748885214328766, 0.5494427680969238, -2.4023497104644775, 0.5644607543945312, -3.5738558769226074, -0.21260955929756165, -2.814382553100586, 0.5412242412567139, -1.5532854795455933, -2.7560529708862305, -0.5299511551856995, -0.09937763959169388, -2.6960322856903076, 1.3469185829162598, -1.0637048482894897
... [2402 more characters in messages.jsonl]
~~~~

### Step 32: Astra

This pass evaluates anatomical variant 4.

```execute
{"networks":["source"],"inputs":"/work/anatomical_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.564228534698486, 9.90683364868164, -5.589282989501953, -16.126794815063477, 2.7191600799560547, -7.079354763031006, 1.1689951419830322, -5.103675365447998, -8.3709716796875, -4.3248796463012695, -10.074501991271973, 4.728104114532471, -5.370875835418701, 4.7893500328063965, -9.451529502868652, -5.775149345397949], [5.524410724639893, 10.318041801452637, -4.619775295257568, -14.450386047363281, 2.286997079849243, -8.693486213684082, 1.0053057670593262, -4.671045303344727, -7.3905158042907715, -5.500356197357178, -10.03229808807373, 6.4799485206604, -6.77793025970459, 1.9744888544082642, -8.305562019348145, -5.606379508972168], [-4.826358795166016, -3.8541698455810547, 5.126216411590576, -7.2459821701049805, 0.1857360303401947, -4.291088581085205, -2.562391757965088, -6.204800128936768, -0.25350964069366455, -3.0265870094299316, -1.873868703842163, -0.9138138890266418, -1.5495744943618774, -2.412482500076294, 4.522414207458496, -0.6785656809806824], [-3.152712345123291, -4.112550258636475, -5.965575695037842, -2.3837966918945312, 2.2543065547943115, -0.22606374323368073, 2.5833182334899902, 1.272310733795166, 0.703941822052002, -2.3934733867645264, -0.9030014276504517, -2.390214204788208, 2.1465532779693604, -1.4976109266281128, -1.407874345779419, 0.31607866287231445], [-5.493597507476807, -5.10863733291626, -4.412326812744141, -2.731034517288208, 2.6049163341522217, 0.6826021671295166, -1.8954874277114868, -3.559811592102051, -3.3253140449523926, 0.16857494413852692, 0.22121785581111908, -6.2835774421691895, 1.1855345964431763, -0.6700053811073303, 1.4181421995162964, 4.054046630859375], [-4.663372993469238, -4.743736743927002, -4.9275803565979, -7.830696105957031, 2.109771728515625, 4.054812908172607, 2.274726152420044, -1.0654208660125732, -3.455559492111206, -0.41586750745773315, 1.9591732025146484, -3.113743543624878, -0.8534767031669617, 0.13307927548885345, -2.509284019470215, 1.1452069282531738], [-1.92159104347229, 1.4534704685211182, -1.4659441709518433, -11.068821907043457, 2.1369845867156982, -2.6090610027313232, 3.9736876487731934, -3.138474464416504, 0.4019642174243927, -1.4467958211898804, -5.5295820236206055, 1.6257872581481934, -0.5579391121864319, -0.3852957785129547, -2.6106510162353516, -2.8404359817504883], [1.9344696998596191, 2.222931385040283, -4.047560691833496, -7.056833744049072, 1.2542791366577148, -4.315116882324219, 3.5488765239715576, 1.506191611289978, -0.40128862857818604, -5.105172157287598, -2.8267674446105957, 3.9017231464385986, -3.1841890811920166, -1.7543559074401855, -3.727613925933838, -2.249505043029785], [-1.9396300315856934, 2.824676752090454, 0.03165287896990776, -11.895176887512207, 1.8287925720214844, -3.749727725982666, 3.7528281211853027, -3.908989906311035, 1.405526041984558, -1.9960353374481201, -6.19536828994751, 2.3916656970977783, -0.8141118288040161, -1.5904088020324707, -3.2739009857177734, -3.5050485134124756], [-5.8057384
... [2365 more characters in messages.jsonl]
~~~~

### Step 33: Astra

This pass evaluates anatomical variant 5.

```execute
{"networks":["source"],"inputs":"/work/anatomical_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.366279602050781, 9.882569313049316, -3.50250506401062, -13.80305290222168, 2.8470335006713867, -8.769640922546387, 0.6181203722953796, -6.267951011657715, -6.8878655433654785, -6.592042446136475, -10.4228515625, 6.312742710113525, -5.398991584777832, 1.6388589143753052, -7.677224159240723, -5.223269462585449], [2.4216160774230957, 8.429033279418945, -2.6606061458587646, -14.092428207397461, 2.6198692321777344, -6.471741676330566, 1.1492236852645874, -5.845738410949707, -5.757564544677734, -4.163426399230957, -9.198734283447266, 5.025080680847168, -3.812506675720215, 2.8034861087799072, -6.825636863708496, -5.006502628326416], [-4.852677822113037, -2.731227397918701, 5.90037202835083, -6.521013259887695, -1.4823590517044067, -5.3766093254089355, -1.8666174411773682, -6.0026044845581055, 1.575779914855957, -2.530548334121704, -3.9110450744628906, -0.5325411558151245, -0.770285964012146, -4.2947587966918945, 4.4092559814453125, -2.856788158416748], [-5.259984493255615, -5.864908695220947, -4.63491678237915, -0.37948593497276306, -1.4310181140899658, -0.6240924596786499, 0.09569651633501053, 0.16630230844020844, 3.0047383308410645, -0.06468316912651062, -0.9254281520843506, -7.039964199066162, 5.216627597808838, -3.271639347076416, -1.008829116821289, -0.6989846229553223], [2.137467384338379, 6.888730525970459, -5.236476421356201, -15.666131973266602, 2.842468500137329, -4.344492435455322, -1.3920445442199707, -5.404819965362549, -8.477367401123047, -0.7014812231063843, -9.318737030029297, 0.6251438856124878, -3.781047821044922, 6.940647125244141, -7.279045104980469, -4.006715297698975], [-4.355862617492676, -2.0677988529205322, -5.6020660400390625, -6.7975969314575195, 0.749154269695282, 3.7183313369750977, 2.009932518005371, 0.008786708116531372, -2.9439432621002197, 3.8737611770629883, -1.2363656759262085, -4.84556245803833, 0.9477936029434204, 2.199887990951538, -3.4405295848846436, -1.0745227336883545], [-5.4046549797058105, -1.7669559717178345, 2.128544807434082, -13.291035652160645, 0.3886353671550751, -4.102049827575684, 4.247280597686768, -4.645688056945801, 5.459178447723389, -2.120896339416504, -6.443734169006348, 1.415362000465393, 1.1327204704284668, -3.261953115463257, -0.2915937006473541, -3.974100351333618], [-2.8720240592956543, -3.1763100624084473, -4.141873359680176, -6.757900714874268, -1.1705282926559448, -2.7411394119262695, 4.5182647705078125, 3.037287712097168, 6.205441951751709, -2.1579031944274902, -3.655552864074707, -2.440265655517578, 1.206864595413208, -3.595327138900757, -2.945272922515869, -3.0882959365844727], [-5.421936988830566, 0.06562484800815582, 2.753602981567383, -15.013426780700684, 0.3382328152656555, -4.631766319274902, 4.366373062133789, -5.635728359222412, 5.757750988006592, -1.395627498626709, -7.78179931640625, 0.9251815676689148, 1.432502031326294, -2.9135093688964844, -1.7102503776550293, -4.558586597442627], [-1.2692877054214478, 2.
... [2385 more characters in messages.jsonl]
~~~~

### Step 34: Astra

This pass evaluates anatomical variant 6.

```execute
{"networks":["source"],"inputs":"/work/anatomical_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.284396171569824, 7.9846696853637695, -1.0582780838012695, -11.939098358154297, 1.6865314245224, -8.62647819519043, 0.6629614233970642, -6.272824287414551, -4.699615001678467, -6.630050182342529, -9.250499725341797, 6.992786884307861, -4.753007888793945, -0.48054268956184387, -5.70926570892334, -5.195103645324707], [5.323979377746582, 8.960973739624023, -3.6156692504882812, -10.418872833251953, 1.6632261276245117, -8.307984352111816, 0.5892500281333923, -3.9587347507476807, -5.916699409484863, -5.884148120880127, -7.916329860687256, 5.945956707000732, -6.077861785888672, -0.028357286006212234, -6.868190765380859, -4.636017799377441], [-3.3175745010375977, -2.6305339336395264, 4.806214809417725, -6.64229679107666, -0.5204069018363953, -3.7459027767181396, -1.4633393287658691, -4.081550598144531, -0.06968067586421967, -3.1259567737579346, -1.1770875453948975, -0.07128936797380447, -2.3679232597351074, -3.9812707901000977, 2.882185697555542, -2.8007233142852783], [-6.387669086456299, -7.262267589569092, -7.857097625732422, -0.9987951517105103, 0.19920262694358826, 0.36471986770629883, 0.36663490533828735, 0.8445217609405518, 1.5977827310562134, -0.03901324048638344, -0.815618097782135, -8.571996688842773, 5.612293243408203, -2.5839993953704834, -1.256561279296875, 0.4757263958454132], [2.4932703971862793, 6.139020919799805, -3.125213861465454, -10.16342544555664, 2.267063617706299, -4.705796718597412, -0.4023655652999878, -3.7853968143463135, -5.493363857269287, -2.1095924377441406, -7.143313884735107, 1.7289557456970215, -3.503469467163086, 2.9798710346221924, -5.017822265625, -3.1006572246551514], [-5.443638324737549, -4.265605449676514, -7.309736728668213, -8.551794052124023, 0.897675633430481, 5.354676723480225, 3.7689614295959473, 1.4660744667053223, -3.3232243061065674, 3.132234811782837, 1.5780935287475586, -5.778986930847168, 0.3376748561859131, 0.7421606183052063, -4.5986738204956055, -0.7972123026847839], [-4.9924726486206055, -4.689264297485352, -4.968271255493164, -6.007852077484131, 2.62782621383667, 2.0144991874694824, 2.200737714767456, -1.5825964212417603, -1.6803090572357178, 0.658614456653595, 0.2400890439748764, -3.984877824783325, 1.5432873964309692, 0.06326153874397278, -0.9134731888771057, 1.2512704133987427], [0.7181739211082458, 1.3008559942245483, -2.4071412086486816, -5.867420196533203, -0.6280279159545898, -2.8827505111694336, 2.5121030807495117, 1.5691862106323242, 2.152423620223999, -1.3646906614303589, -3.5682270526885986, -0.5132214426994324, -1.590734601020813, -2.182130813598633, -2.9828362464904785, -2.7788736820220947], [-3.1288018226623535, -2.195554733276367, 0.8753271102905273, -7.622549533843994, -0.9715524911880493, -4.218085765838623, 4.022306442260742, -1.3449535369873047, 5.681098937988281, -2.6512880325317383, -3.5656020641326904, 1.4401463270187378, -0.1816386580467224, -5.136214256286621, -0.1477770209312439, -3.3586342334747314], [-5.0
... [2374 more characters in messages.jsonl]
~~~~

### Step 35: Astra

This pass evaluates anatomical variant 7.

```execute
{"networks":["source"],"inputs":"/work/anatomical_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.423459053039551, 9.666031837463379, -2.4273264408111572, -15.320332527160645, 2.7724454402923584, -8.436830520629883, 1.6068238019943237, -6.8870930671691895, -5.791167736053467, -6.409622669219971, -10.58316421508789, 6.870772838592529, -4.677333831787109, 1.7047009468078613, -7.491179466247559, -5.757020950317383], [7.000402927398682, 12.788525581359863, -4.300660610198975, -16.158517837524414, 2.1567347049713135, -11.67513370513916, 0.8430428504943848, -6.422759056091309, -8.003087997436523, -7.845114707946777, -12.113021850585938, 8.5962495803833, -7.855128288269043, 0.4388456642627716, -9.737785339355469, -7.3713059425354], [-5.468592166900635, -3.8920164108276367, 5.290200710296631, -6.666435241699219, 0.4802018105983734, -3.665797233581543, -4.009677410125732, -7.220400810241699, -2.3763582706451416, -2.774226665496826, -0.9729764461517334, -2.241147756576538, -2.266329526901245, -2.943016767501831, 4.555532455444336, -0.3494493067264557], [-4.60408353805542, -5.21734619140625, -7.559250354766846, -2.313816547393799, 1.3215469121932983, 1.3987141847610474, 1.8698163032531738, 1.4109630584716797, 0.12604805827140808, -0.32312291860580444, -0.740468442440033, -5.451318264007568, 3.525092601776123, -0.8963680863380432, -1.902019739151001, 0.5980851054191589], [-2.097744941711426, 1.343529224395752, -7.543665885925293, -13.248620986938477, 5.782718181610107, -1.5698695182800293, -1.6069122552871704, -6.098979949951172, -8.24675178527832, -0.3126532733440399, -7.544552326202393, -2.214722156524658, -1.3132526874542236, 7.044036388397217, -3.9925014972686768, 0.9384153485298157], [-4.462856292724609, -2.995056629180908, -6.224199295043945, -9.705645561218262, 1.7103235721588135, 3.093015670776367, 3.9164669513702393, -0.11690685153007507, -1.800366997718811, 2.688591241836548, -1.3989098072052002, -2.9328558444976807, 0.19395987689495087, 1.6308109760284424, -3.222846031188965, -0.8178911805152893], [-4.7116193771362305, -2.0613672733306885, -5.456803798675537, -12.615769386291504, 3.100668430328369, 0.19199801981449127, 5.283962249755859, -2.054853916168213, 0.9034061431884766, 0.1981714814901352, -5.800171375274658, -1.8745800256729126, 2.0054831504821777, 1.3244664669036865, -3.196908473968506, -1.0790929794311523], [1.6668639183044434, 0.5521392226219177, -5.3708672523498535, -6.643238544464111, -1.6053286790847778, -3.5915989875793457, 3.023118257522583, 4.728933811187744, 2.777848958969116, -2.696596145629883, -3.658350706100464, -1.6255342960357666, -1.8811225891113281, -2.1831538677215576, -5.064753532409668, -4.351981163024902], [-2.202165126800537, 1.5009710788726807, 0.29723912477493286, -10.101141929626465, 2.700455665588379, -3.8472046852111816, 1.8401309251785278, -4.880499839782715, -0.2291243076324463, -3.1172399520874023, -5.3752923011779785, 2.01119065284729, -0.6763593554496765, -0.2863548994064331, -1.4567490816116333, -1.8511029481887817], [-5.063533782958
... [2363 more characters in messages.jsonl]
~~~~

### Step 36: Astra

I’ll summarize both portrait families, including responses on other breeds’ probes, so that a weak rendering of one breed does not dominate the diagnosis.

```python
# WHY: Descriptively summarize all completed portrait EXECUTE passes, without fitting any model or optimizing an answer.
import numpy as np
names=['Basset Hound','Beagle','Birman','Bombay','Chihuahua','Egyptian Mau','English Setter','GSP','Havanese','Maine Coon','Russian Blue','Saint Bernard','Scottish Terrier','Shiba Inu','Siamese','Sphynx']
families={'original':range(5,11),'appearance':range(11,19),'anatomical':range(19,27)}
arrays={}
for fam,nums in families.items():
    O=np.stack([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in nums])
    arrays[fam]=O
    wins=np.argmax(O,axis=-1)
    print('\n',fam,'variants',len(O))
    for j in range(16):
        own=O[:,j,j]
        rivals=O[:,j].copy(); rivals[:,j]=-np.inf
        margin=own-rivals.max(1)
        allflat=O.reshape(-1,16)
        others=allflat.copy(); others[:,j]=-np.inf
        allmargin=allflat[:,j]-others.max(1)
        print(j,names[j],'own wins',int((wins[:,j]==j).sum()),
              'mean margin',round(margin.mean(),2),'best',round(margin.max(),2),
              'wins anywhere',int((wins==j).sum()),'best anywhere',round(allmargin.max(),2))
O=np.concatenate(list(arrays.values()),axis=0)
np.save('/work/completed_portrait_outputs.npy',O)
print('\nTOTAL wins by output:',np.bincount(O.argmax(-1).ravel(),minlength=16))
```

> **Reviewer note on this step (code): allowed.** Descriptive summary of EXECUTE outputs.

**Test harness** (ran the program)

~~~~text

 original variants 6
0 Basset Hound own wins 0 mean margin -5.44 best -4.24 wins anywhere 0 best anywhere -2.05
1 Beagle own wins 5 mean margin 2.34 best 3.81 wins anywhere 22 best anywhere 4.08
2 Birman own wins 6 mean margin 2.16 best 4.5 wins anywhere 9 best anywhere 4.5
3 Bombay own wins 0 mean margin -4.46 best -1.03 wins anywhere 0 best anywhere -1.03
4 Chihuahua own wins 1 mean margin -1.31 best 1.26 wins anywhere 4 best anywhere 2.58
5 Egyptian Mau own wins 1 mean margin -0.81 best 1.56 wins anywhere 6 best anywhere 1.56
6 English Setter own wins 4 mean margin -0.52 best 2.18 wins anywhere 10 best anywhere 2.18
7 GSP own wins 0 mean margin -10.65 best -7.58 wins anywhere 0 best anywhere -1.09
8 Havanese own wins 0 mean margin -3.86 best -0.47 wins anywhere 1 best anywhere 0.34
9 Maine Coon own wins 3 mean margin 0.12 best 1.56 wins anywhere 3 best anywhere 1.56
10 Russian Blue own wins 3 mean margin 1.17 best 5.67 wins anywhere 6 best anywhere 5.67
11 Saint Bernard own wins 1 mean margin -1.51 best 0.1 wins anywhere 6 best anywhere 2.16
12 Scottish Terrier own wins 6 mean margin 2.64 best 5.61 wins anywhere 11 best anywhere 5.61
13 Shiba Inu own wins 6 mean margin 3.4 best 6.41 wins anywhere 13 best anywhere 6.41
14 Siamese own wins 3 mean margin 0.03 best 1.26 wins anywhere 3 best anywhere 1.26
15 Sphynx own wins 2 mean margin -0.65 best 2.03 wins anywhere 2 best anywhere 2.03

 appearance variants 8
0 Basset Hound own wins 0 mean margin -5.28 best -3.86 wins anywhere 0 best anywhere -1.58
1 Beagle own wins 6 mean margin 1.8 best 6.53 wins anywhere 19 best anywhere 6.53
2 Birman own wins 5 mean margin 0.42 best 3.06 wins anywhere 11 best anywhere 3.06
3 Bombay own wins 0 mean margin -4.6 best -2.14 wins anywhere 0 best anywhere -2.14
4 Chihuahua own wins 1 mean margin -2.37 best 1.22 wins anywhere 6 best anywhere 1.9
5 Egyptian Mau own wins 3 mean margin -1.91 best 1.78 wins anywhere 16 best anywhere 3.79
6 English Setter own wins 2 mean margin -1.72 best 0.67 wins anywhere 7 best anywhere 3.96
7 GSP own wins 0 mean margin -9.45 best -6.38 wins anywhere 0 best anywhere -0.73
8 Havanese own wins 1 mean margin -2.58 best 1.51 wins anywhere 4 best anywhere 3.5
9 Maine Coon own wins 1 mean margin -1.89 best 1.79 wins anywhere 5 best anywhere 2.22
10 Russian Blue own wins 6 mean margin 1.75 best 5.96 wins anywhere 15 best anywhere 5.96
11 Saint Bernard own wins 4 mean margin -1.12 best 1.84 wins anywhere 11 best anywhere 4.13
12 Scottish Terrier own wins 5 mean margin 0.42 best 4.15 wins anywhere 10 best anywhere 5.57
13 Shiba Inu own wins 7 mean margin 2.13 best 5.88 wins anywhere 12 best anywhere 5.88
14 Siamese own wins 3 mean margin -0.25 best 1.48 wins anywhere 6 best anywhere 1.54
15 Sphynx own wins 3 mean margin -1.92 best 2.57 wins anywhere 6 best anywhere 2.57

 anatomical variants 8
0 Basset Hound own wins 0 mean margin -5.25 best -3.88 wins anywhere 1 best anywhere 0.09
1 Beagle own wins 8 mean margin 3.3 best 5.24 wins anywhere 2
... [1383 more characters in messages.jsonl]
~~~~

### Step 37: Astra

This pass evaluates anatomical variant 8.

```execute
{"networks":["source"],"inputs":"/work/anatomical_8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.698005199432373, 7.963659763336182, -3.8466460704803467, -15.99517822265625, 3.279279947280884, -5.513411045074463, 0.7722119688987732, -6.8673095703125, -6.714632034301758, -3.126370429992676, -10.217449188232422, 2.783967971801758, -2.654275417327881, 5.420870304107666, -7.279143333435059, -4.6186933517456055], [3.4665136337280273, 9.013054847717285, -3.3390746116638184, -15.018505096435547, 2.2599098682403564, -6.962782382965088, 1.8571912050247192, -5.4473371505737305, -5.955089569091797, -4.445817947387695, -9.840620994567871, 5.883498668670654, -4.614159107208252, 2.9272449016571045, -7.42893123626709, -5.281606197357178], [-5.261315822601318, -1.9194437265396118, 5.691417217254639, -6.7423787117004395, 0.08566371351480484, -7.642693042755127, -3.926558494567871, -8.159052848815918, 0.5627827644348145, -3.2898006439208984, -6.508464813232422, -1.4310053586959839, -1.5575953722000122, -5.503384590148926, 5.920278549194336, -1.992608666419983], [-3.7235302925109863, -4.35524320602417, -3.536907434463501, 2.6874685287475586, -1.1763026714324951, -1.1244498491287231, -2.6430366039276123, -0.7383787631988525, 1.0077096223831177, -0.08260199427604675, -0.14121823012828827, -6.571395397186279, 4.7364501953125, -2.8190174102783203, 0.017446108162403107, -0.307574063539505], [-2.9650731086730957, -0.9810054898262024, -2.675295114517212, -1.380813479423523, 1.2681397199630737, 0.15402860939502716, -2.7137789726257324, -3.340222120285034, -3.3939757347106934, 1.2639670372009277, -1.626291275024414, -4.928750038146973, 0.7140202522277832, 0.4523563086986542, 0.037087686359882355, 1.4904850721359253], [-5.330843448638916, -3.289520502090454, -6.310555934906006, -5.057620048522949, 0.3832644522190094, 5.346081256866455, 0.5461180806159973, -0.3087789714336395, -4.5004401206970215, 3.963672399520874, 0.19475363194942474, -6.8100152015686035, 0.6393617391586304, 1.4782207012176514, -3.313768148422241, 0.414402037858963], [-6.281203269958496, -3.0941500663757324, -3.3228600025177, -7.491453647613525, 1.4932690858840942, 1.882606029510498, 1.8481351137161255, -3.2437288761138916, -0.7881894111633301, 2.813145637512207, -2.836125373840332, -4.7342119216918945, 2.7214558124542236, 0.44929221272468567, -0.9458947777748108, -0.40145400166511536], [0.7494924068450928, 0.7163361310958862, -4.889130592346191, -6.682673931121826, 0.45104971528053284, -0.763532817363739, 3.6606943607330322, 2.1666877269744873, -1.2104675769805908, -0.7704260945320129, -2.0441036224365234, 0.8594542145729065, -1.4813857078552246, 1.1657546758651733, -3.435723066329956, -1.9626587629318237], [-2.8940372467041016, 2.233257293701172, -1.2776087522506714, -11.653189659118652, 2.9336771965026855, -4.367088317871094, 3.138146162033081, -5.151828765869141, 1.344120979309082, -2.4037961959838867, -8.238568305969238, 0.6518042683601379, 0.696652352809906, -0.986374020576477, -2.4031825065612793, -2.088085889816284], [-1.1176
... [2382 more characters in messages.jsonl]
~~~~

### Step 38: Astra

This pass evaluates anatomical variant 9.

```execute
{"networks":["source"],"inputs":"/work/anatomical_9.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6507816314697266, 7.590528964996338, -3.363851547241211, -11.057467460632324, 2.7045958042144775, -6.042486190795898, 1.1609668731689453, -4.981182098388672, -5.088764667510986, -4.264347553253174, -8.405903816223145, 4.075276851654053, -3.2544431686401367, 1.5308398008346558, -6.094670295715332, -3.9197943210601807], [4.6223063468933105, 9.545049667358398, -2.8960115909576416, -13.027986526489258, 1.2528471946716309, -7.775190353393555, 1.3673160076141357, -4.08092737197876, -4.3246846199035645, -4.347817897796631, -9.242959976196289, 5.0668044090271, -4.953702926635742, 0.7466269135475159, -7.274133682250977, -6.040074348449707], [-7.234940052032471, -4.050840854644775, 9.113455772399902, -10.857315063476562, 0.24574854969978333, -7.7193922996521, -4.85606575012207, -10.597753524780273, -0.703415036201477, -5.225464344024658, -5.58712911605835, -0.13564647734165192, -3.2202110290527344, -4.843362808227539, 7.187808036804199, -2.262711524963379], [-2.6778411865234375, -3.4026145935058594, -3.603487253189087, -3.220327138900757, -0.057145409286022186, -1.7024632692337036, 2.9967079162597656, 1.2640879154205322, 3.3041489124298096, -1.7896010875701904, -1.790029525756836, -1.4776090383529663, 1.8986252546310425, -2.9980082511901855, -0.953148365020752, -1.093498706817627], [-2.0194859504699707, 0.05976902320981026, -7.810121059417725, -11.228982925415039, 5.950380802154541, -1.8948842287063599, -2.031433582305908, -5.445860385894775, -7.303005695343018, -1.22422456741333, -6.588829040527344, -2.383472204208374, -1.2222838401794434, 6.043154239654541, -2.4763550758361816, 2.541962146759033], [-7.264321804046631, -6.286447048187256, -9.087013244628906, -7.450799942016602, 1.9056034088134766, 6.565249919891357, 0.5630766153335571, -1.998117446899414, -5.62502908706665, 3.747349739074707, 0.8577578663825989, -7.511917591094971, 1.0602010488510132, 2.0509111881256104, -2.8346598148345947, 2.836310863494873], [-1.1620523929595947, 2.460463047027588, -2.5526649951934814, -11.340872764587402, 3.631378650665283, -2.743743419647217, 1.1008085012435913, -5.160229682922363, -4.1508684158325195, -1.916129469871521, -6.386507511138916, 1.8021259307861328, -1.7307435274124146, 3.1772167682647705, -2.7134833335876465, -1.478364109992981], [7.811503887176514, 6.878730773925781, -7.812616348266602, -10.469402313232422, -0.6729381084442139, -6.497818946838379, 1.1849761009216309, 3.415548324584961, -3.7626829147338867, -3.7070882320404053, -6.223909378051758, 0.6251444816589355, -7.343394756317139, 0.34781017899513245, -8.17688274383545, -5.877457618713379], [-2.1661691665649414, -0.5687635540962219, -2.5137412548065186, -12.190288543701172, 0.1188712865114212, -7.034850597381592, 7.101525783538818, -0.5593986511230469, 6.5705695152282715, -6.109779357910156, -6.345506191253662, 4.374808311462402, -1.0209373235702515, -6.339964389801025, -3.1867005825042725, -4.481242656707764], [-5.36269807815551
... [2365 more characters in messages.jsonl]
~~~~

### Step 39: Astra

This pass evaluates anatomical variant 10.

```execute
{"networks":["source"],"inputs":"/work/anatomical_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.2843728065490723, 8.20762825012207, -1.9697320461273193, -15.11306381225586, 2.5962700843811035, -6.824520587921143, 1.9280301332473755, -6.2878265380859375, -4.923675060272217, -5.397375583648682, -9.500308990478516, 6.187702178955078, -3.524402618408203, 2.4869065284729004, -6.8439741134643555, -5.20359468460083], [2.7526421546936035, 8.903153419494629, -2.653775453567505, -14.553177833557129, 2.4818215370178223, -6.868006706237793, 0.6532513499259949, -6.132773399353027, -6.135368347167969, -3.945406913757324, -9.594172477722168, 4.665645122528076, -4.098956108093262, 2.9848928451538086, -7.103257179260254, -5.3599090576171875], [-6.138566970825195, -4.108747482299805, 8.374567031860352, -8.873685836791992, -1.3644802570343018, -9.588482856750488, -3.1306562423706055, -8.436829566955566, 2.8528878688812256, -5.589965343475342, -6.90186882019043, 0.5500485897064209, -2.1356003284454346, -7.628805160522461, 7.542010307312012, -3.925398111343384], [-4.39982795715332, -5.006103038787842, -3.7992804050445557, 0.6261233687400818, -1.3218250274658203, -1.2148983478546143, -0.6460508704185486, -0.22744843363761902, 2.528604030609131, -0.301201194524765, -0.7286888360977173, -6.23079776763916, 4.824539661407471, -3.298149824142456, -0.49163466691970825, -0.722892165184021], [-0.9547485113143921, 2.8720529079437256, -3.218590021133423, -12.018219947814941, 2.8398501873016357, -2.2261853218078613, -0.8465781211853027, -5.187386512756348, -5.037667274475098, 0.40982702374458313, -6.889928340911865, -0.2903415560722351, -1.062320590019226, 5.209924697875977, -3.609726667404175, -1.5547493696212769], [-2.772672176361084, -0.4922141134738922, -3.0202457904815674, -7.7721710205078125, 0.1993456929922104, 1.3712869882583618, 3.263805866241455, 0.5824285745620728, -0.015811428427696228, 2.2931437492370605, -1.6858930587768555, -2.2824110984802246, 0.4432033896446228, 1.3134957551956177, -3.279080629348755, -2.3064992427825928], [-2.4735307693481445, 0.2283528596162796, -3.5443038940429688, -11.056734085083008, 2.0709476470947266, -0.8722865581512451, 4.658661365509033, -1.7422051429748535, 0.07827113568782806, -0.6008012890815735, -4.929330348968506, 0.38471949100494385, 0.2619471549987793, 0.9165213108062744, -3.2944231033325195, -2.5449442863464355], [2.5586328506469727, 3.5077614784240723, -1.7141777276992798, -6.939507961273193, -0.3805367350578308, -4.455143451690674, 2.016767740249634, 0.5510834455490112, 0.8843313455581665, -2.611396074295044, -4.596400737762451, 1.2887357473373413, -2.4470701217651367, -1.471737027168274, -3.4662134647369385, -3.84403920173645], [-4.437128067016602, 0.380730539560318, 1.552870273590088, -14.492887496948242, 0.7851310968399048, -5.026763439178467, 4.84953498840332, -4.73585844039917, 5.974968433380127, -2.5238161087036133, -8.255704879760742, 1.6929761171340942, 1.2725883722305298, -2.9690916538238525, -2.0266029834747314, -4.202427864074707], [1.06188
... [2386 more characters in messages.jsonl]
~~~~

### Step 40: Astra

This pass evaluates anatomical variant 11.

```execute
{"networks":["source"],"inputs":"/work/anatomical_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.9348784685134888, 6.079347133636475, -2.0523581504821777, -10.240657806396484, 2.0063440799713135, -5.476027011871338, 1.8659600019454956, -4.1575469970703125, -2.7317771911621094, -4.608926296234131, -7.358485698699951, 4.453868865966797, -2.3386402130126953, 0.8083029389381409, -5.076639175415039, -3.521906614303589], [5.27683687210083, 9.258284568786621, -4.008416175842285, -10.56287956237793, 2.252720594406128, -8.693085670471191, 0.4051465392112732, -4.253823757171631, -6.14335298538208, -6.381497383117676, -8.41229248046875, 5.901355266571045, -6.503381252288818, -0.1520458608865738, -6.797360420227051, -4.212245941162109], [-7.859631538391113, -6.878032207489014, 8.329267501831055, -8.178074836730957, 0.1724456250667572, -5.209116458892822, -5.576600074768066, -9.526580810546875, -2.223402738571167, -5.296772003173828, -0.32999753952026367, -2.5199315547943115, -3.4827308654785156, -6.140671730041504, 7.011543273925781, -1.187726378440857], [-7.1931681632995605, -8.27265453338623, -4.963317394256592, 3.4100501537323, -1.2311896085739136, -0.17343629896640778, -3.2314705848693848, -1.7775938510894775, 0.34931692481040955, 0.7640434503555298, 2.366853952407837, -10.42634391784668, 6.697409152984619, -4.150818824768066, 0.1799389123916626, 0.40390658378601074], [1.144934058189392, 4.584730625152588, -4.776849269866943, -10.319747924804688, 3.8019659519195557, -4.030179500579834, -0.7852861285209656, -4.213790416717529, -6.007956027984619, -1.8570244312286377, -7.0791239738464355, 0.11942191421985626, -2.826059579849243, 3.8143277168273926, -4.311567306518555, -1.1383792161941528], [-7.184366703033447, -6.853052616119385, -6.255001544952393, -7.767475605010986, 0.3461316227912903, 4.6986870765686035, 3.7977700233459473, 0.7465472221374512, -0.7321139574050903, 3.011604070663452, 3.3358402252197266, -7.671811103820801, 1.89557945728302, -1.5749832391738892, -3.921621561050415, -0.12856809794902802], [-4.049036026000977, -5.140568256378174, -7.715067386627197, -6.799194812774658, 4.66900634765625, 1.3917466402053833, 0.7644043564796448, -2.3005011081695557, -4.291765213012695, -1.8946552276611328, -0.9224636554718018, -2.994741916656494, 0.10367973148822784, 2.84462833404541, -0.9688947200775146, 3.3836658000946045], [1.5177173614501953, 1.63791024684906, -5.418510913848877, -9.304028511047363, -1.1373122930526733, -3.3501179218292236, 4.435987949371338, 4.1680588722229, 2.4265058040618896, -1.7841546535491943, -4.590550899505615, -1.003212809562683, -2.708975076675415, -1.870300054550171, -5.496574401855469, -4.50291633605957], [-1.819235920906067, 1.2738828659057617, -4.256964683532715, -10.607008934020996, 4.9164042472839355, -4.224700450897217, 3.0931930541992188, -3.7565574645996094, -0.814177393913269, -4.7915730476379395, -6.870871067047119, 2.1285300254821777, -0.4356173574924469, 0.1545771211385727, -2.9440479278564453, -0.039952147752046585], [-4.033406734466553, -0.
... [2369 more characters in messages.jsonl]
~~~~

### Step 41: Astra

This pass evaluates anatomical variant 12.

```execute
{"networks":["source"],"inputs":"/work/anatomical_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.5757017135620117, 9.572304725646973, -4.640040397644043, -14.1407470703125, 3.314314842224121, -7.185525417327881, 0.4954898953437805, -6.052799701690674, -7.967040061950684, -4.7182817459106445, -9.890467643737793, 4.703296184539795, -4.855411052703857, 3.450838804244995, -8.246212005615234, -4.8385772705078125], [3.528977394104004, 8.825231552124023, -2.7258987426757812, -13.339573860168457, 2.531790018081665, -8.357340812683105, 1.777746319770813, -5.127106189727783, -4.1840081214904785, -5.725072383880615, -9.78394889831543, 6.4016923904418945, -5.1099042892456055, 0.07520107924938202, -6.244475364685059, -4.851759910583496], [-3.7955479621887207, -4.296701431274414, 4.214828014373779, -5.176506996154785, 1.401066541671753, -6.173815727233887, -5.244782447814941, -6.3692145347595215, -1.4056885242462158, -5.178821086883545, -2.3556909561157227, -1.706324815750122, -3.081836462020874, -4.448073387145996, 6.089666366577148, 0.17871351540088654], [-5.990260601043701, -5.552892208099365, -6.545809745788574, -1.1263339519500732, 2.001309394836426, 1.382619023323059, 0.36572375893592834, -0.32162219285964966, -0.9696691036224365, 0.4609040915966034, -0.4668864607810974, -7.0059428215026855, 3.0399229526519775, -1.7954035997390747, -0.631130039691925, 1.9911202192306519], [-6.5500664710998535, -3.2202773094177246, -2.026211738586426, -3.0157132148742676, 1.6356536149978638, -0.241220161318779, -3.1965978145599365, -5.712926864624023, -3.5529966354370117, 1.9323327541351318, -1.2842695713043213, -6.862769603729248, 1.1662167310714722, -1.2717982530593872, 1.7240290641784668, 2.244025468826294], [-3.6701436042785645, -3.2837395668029785, -5.001140594482422, -7.465581893920898, 3.1406750679016113, 1.7899326086044312, 1.468390941619873, -1.8097413778305054, -4.527590274810791, -1.2458980083465576, 1.7729450464248657, -3.305309772491455, -1.796277403831482, 0.3203851282596588, -2.5582735538482666, 1.4790769815444946], [-1.5947026014328003, 4.124077796936035, -2.2975263595581055, -17.74457359313965, 4.503672122955322, -4.568562984466553, 3.3644723892211914, -6.848596096038818, -3.4184889793395996, -3.9680206775665283, -9.381684303283691, 4.848893642425537, -2.47458815574646, 2.989459753036499, -4.5114030838012695, -3.3308210372924805], [2.9286913871765137, 4.208193302154541, -4.723701000213623, -10.751642227172852, 1.168743371963501, -5.521538257598877, 5.122371673583984, 1.6975793838500977, -0.9036763906478882, -5.994329452514648, -4.407635688781738, 5.9283246994018555, -4.576352596282959, -1.7589216232299805, -5.587591171264648, -4.272407531738281], [-0.5612188577651978, 1.9285883903503418, -2.156024932861328, -8.31622314453125, 0.9820780754089355, -4.509546279907227, 4.324460506439209, -1.4650087356567383, 1.7719227075576782, -3.893010377883911, -4.5601396560668945, 3.1700479984283447, -1.056640625, -3.0622618198394775, -3.1763205528259277, -3.0332398414611816], [-5.010347843170166, 
... [2358 more characters in messages.jsonl]
~~~~

### Step 42: Astra

This pass evaluates anatomical variant 13.

```execute
{"networks":["source"],"inputs":"/work/anatomical_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.8306946754455566, 7.052213668823242, -2.1808085441589355, -10.996747970581055, 1.788499355316162, -5.924360752105713, 0.32950496673583984, -4.767702102661133, -4.758906841278076, -3.614856243133545, -7.854458332061768, 3.657773733139038, -3.3576347827911377, 1.9868141412734985, -5.465155601501465, -4.162191390991211], [3.888218402862549, 9.828566551208496, -3.232642412185669, -16.00263214111328, 2.630068063735962, -8.137500762939453, -0.3298377990722656, -6.838568687438965, -7.504601001739502, -4.296466827392578, -11.186728477478027, 4.40218448638916, -5.2715373039245605, 3.697829484939575, -7.610478401184082, -5.847384452819824], [-4.979382038116455, -1.587211012840271, 6.476329326629639, -9.735989570617676, 0.2772214710712433, -5.610022068023682, -2.524561882019043, -7.740170955657959, -1.073421835899353, -3.502988815307617, -4.29033088684082, 1.0246468782424927, -3.0722713470458984, -3.498762845993042, 3.8021609783172607, -3.0333871841430664], [-3.1079607009887695, -2.960477590560913, -3.2906246185302734, 1.0077741146087646, -0.5779269933700562, 0.2982257306575775, -1.2076247930526733, -0.453992635011673, 0.10614883899688721, 0.6761155128479004, -0.3570617437362671, -5.209965705871582, 2.971090793609619, -1.6364549398422241, -0.5566749572753906, 0.04902546480298042], [-2.0076112747192383, 1.2469857931137085, -4.767174243927002, -9.788469314575195, 4.347169876098633, -2.763471841812134, -1.7595959901809692, -5.470846652984619, -4.716132164001465, -0.2647031247615814, -7.225701808929443, -2.573828935623169, -0.5760811567306519, 3.51243257522583, -1.6858080625534058, 1.21572744846344], [-2.8873305320739746, -1.1812835931777954, -5.919825077056885, -5.725454330444336, 0.6539899110794067, 3.750706195831299, 1.3815466165542603, 1.0074710845947266, -3.9175050258636475, 2.8380768299102783, -1.1536610126495361, -4.220485210418701, -0.28920039534568787, 2.447152853012085, -3.7456328868865967, -1.0558209419250488], [-5.639346122741699, -2.415574789047241, -4.352714538574219, -8.485424995422363, 2.6647751331329346, 0.7389106750488281, 1.7210105657577515, -4.167520999908447, -1.2088199853897095, 1.8423113822937012, -4.498716354370117, -4.337465763092041, 3.1816487312316895, 1.5915064811706543, -1.3950480222702026, -0.037395376712083817], [-0.5003411173820496, -0.8962396383285522, -3.2725653648376465, -5.088298797607422, -0.873321533203125, -1.472432017326355, 2.824596881866455, 2.777569532394409, 2.7163684368133545, -1.0689526796340942, -2.247804880142212, -1.8526232242584229, -0.37807753682136536, -1.6318273544311523, -2.837646961212158, -2.3095810413360596], [-0.1325320154428482, 4.758454322814941, -1.5475698709487915, -11.360934257507324, 2.5472350120544434, -3.4743943214416504, 1.4004125595092773, -4.902111053466797, -3.270301342010498, -2.1506361961364746, -6.567509174346924, 2.0859482288360596, -1.1514962911605835, 2.5823733806610107, -4.293255805969238, -3.0886611938476562], [-4.7
... [2378 more characters in messages.jsonl]
~~~~

### Step 43: Astra

This pass evaluates anatomical variant 14.

```execute
{"networks":["source"],"inputs":"/work/anatomical_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.2394920587539673, 6.524780750274658, -3.1271908283233643, -13.786252975463867, 2.9260294437408447, -4.91945219039917, 2.3089513778686523, -5.365452766418457, -4.207581996917725, -3.5499744415283203, -8.63366413116455, 3.8704581260681152, -2.1399829387664795, 3.037766695022583, -6.089194297790527, -4.200860500335693], [5.90358304977417, 11.604127883911133, -3.776665210723877, -15.539724349975586, 2.328176736831665, -10.527554512023926, 1.3753392696380615, -5.893007278442383, -6.62399959564209, -7.179977893829346, -11.329386711120605, 7.747375965118408, -7.001743793487549, 0.5120744705200195, -8.690971374511719, -6.606352806091309], [-7.390381813049316, -4.467690944671631, 9.010424613952637, -10.647214889526367, -0.2925630807876587, -6.523884296417236, -4.613288402557373, -10.304618835449219, -0.9972584247589111, -4.100133419036865, -3.934215545654297, -1.353322148323059, -2.3582730293273926, -3.8892524242401123, 6.2281694412231445, -1.980225682258606], [-5.430643558502197, -7.563781261444092, -7.873493671417236, -0.7879295945167542, 0.4165252149105072, -0.3819587528705597, 1.2429710626602173, 1.7080373764038086, 2.4658730030059814, -1.8918730020523071, -0.4192861318588257, -6.6638288497924805, 5.907351970672607, -2.8212130069732666, -1.4093958139419556, -0.2928972542285919], [-2.2248806953430176, -0.7764566540718079, -8.567703247070312, -9.944738388061523, 5.928711414337158, -1.9407994747161865, -2.839127779006958, -5.2713212966918945, -7.566837787628174, -1.3096030950546265, -5.670993328094482, -3.798403024673462, -1.6145380735397339, 5.278342247009277, -1.841221570968628, 4.15154504776001], [-4.377627849578857, -3.3848648071289062, -7.411500453948975, -9.41043758392334, 1.8780560493469238, 3.435798168182373, 3.6334424018859863, 0.09817096590995789, -2.176844596862793, 2.850769281387329, -1.4748080968856812, -3.7977657318115234, 0.42092424631118774, 2.0459108352661133, -3.5882728099823, -0.2145782858133316], [-4.017341136932373, -4.045904636383057, -9.28089714050293, -10.624473571777344, 5.913325309753418, 1.3826360702514648, 0.9768098592758179, -3.5255815982818604, -5.8993425369262695, -2.801386594772339, -3.601353168487549, -1.5611591339111328, -0.9940515756607056, 5.024944305419922, -2.195046901702881, 3.385895013809204], [3.5010972023010254, 3.423539161682129, -8.25406265258789, -11.251850128173828, -1.1640676259994507, -3.295393228530884, 5.210652828216553, 6.8858723640441895, -0.3334481716156006, -2.803936004638672, -3.8610482215881348, 0.20103447139263153, -4.5513410568237305, -0.07821430265903473, -8.165911674499512, -5.831315994262695], [-2.706721782684326, -1.2757880687713623, -2.883157730102539, -8.048738479614258, 4.478015422821045, -3.22790789604187, 1.8381344079971313, -3.7245450019836426, 0.5123655796051025, -4.348644256591797, -5.080389976501465, 0.9985728859901428, 0.2933773398399353, -0.028507664799690247, -0.5888897180557251, 1.5676292181015015], [-7.41293001
... [2373 more characters in messages.jsonl]
~~~~

### Step 44: Astra

This pass evaluates anatomical variant 15.

```execute
{"networks":["source"],"inputs":"/work/anatomical_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.148410439491272, 6.557011127471924, -2.832512140274048, -13.335577964782715, 2.687049388885498, -4.736119747161865, 2.234299659729004, -5.107826232910156, -4.0783915519714355, -3.83174729347229, -8.153755187988281, 4.208882808685303, -2.00698184967041, 2.8618526458740234, -6.2490129470825195, -4.177353858947754], [2.898703098297119, 8.210569381713867, -2.078141212463379, -13.38851547241211, 1.9898102283477783, -6.721900463104248, 0.8858146667480469, -5.4146833419799805, -4.9061102867126465, -3.9075260162353516, -9.012989044189453, 4.454558849334717, -3.7607569694519043, 2.2222447395324707, -6.257081031799316, -5.178470611572266], [-4.84563684463501, -1.068621039390564, 5.600562572479248, -9.453084945678711, -1.0944080352783203, -4.330911636352539, -0.5700317025184631, -5.928541660308838, 1.7762590646743774, -1.0522682666778564, -4.77215051651001, 0.01305614784359932, -1.07811439037323, -3.216958999633789, 2.6682369709014893, -3.6053411960601807], [-3.748899459838867, -4.058302402496338, -3.6950509548187256, 1.8771264553070068, -1.1739476919174194, -0.5019834041595459, -1.8107293844223022, -0.44644859433174133, 1.0689939260482788, 0.1078004539012909, -0.2157735675573349, -6.157170295715332, 4.575633525848389, -2.461606740951538, -0.5578891634941101, -0.4796279966831207], [-0.37647801637649536, 2.781722068786621, -1.9694263935089111, -9.095830917358398, 2.3673651218414307, -2.693835735321045, 0.0647197887301445, -3.820383310317993, -2.867492437362671, -0.706945538520813, -5.787424564361572, 0.8685802817344666, -1.045011281967163, 2.9276211261749268, -2.4944980144500732, -1.292873740196228], [-2.7509751319885254, -0.22422000765800476, -3.971334218978882, -8.418037414550781, 0.7140133380889893, 1.77218759059906, 3.2932615280151367, 0.1839854121208191, -1.644635796546936, 2.406231164932251, -1.6431455612182617, -2.453902006149292, 0.45701169967651367, 2.2636797428131104, -4.051723480224609, -2.4329028129577637], [-4.442787170410156, -0.6290526390075684, 0.7058984041213989, -12.233278274536133, 0.569210410118103, -1.8158237934112549, 3.7670958042144775, -3.875711679458618, 3.1007189750671387, 0.29242077469825745, -5.633224964141846, -0.12275679409503937, 1.4596573114395142, -0.7857412695884705, -1.207956314086914, -3.302885055541992], [-3.82912540435791, -3.823941469192505, -4.946535587310791, -7.585830211639404, -1.3462743759155273, -1.0513917207717896, 4.803692817687988, 3.2394843101501465, 5.573287010192871, -0.8620929718017578, -2.936399459838867, -3.4779675006866455, 1.3575652837753296, -2.9238345623016357, -3.820124864578247, -2.6397368907928467], [-2.592761516571045, -1.062056064605713, 0.6834750175476074, -7.35073184967041, -0.24632486701011658, -3.8755290508270264, 3.8656225204467773, -1.864280343055725, 4.587193489074707, -2.473299026489258, -3.5465340614318848, 1.5059715509414673, 0.28049537539482117, -4.206717014312744, -0.7385466694831848, -3.197249412536621], [-2.514968
... [2374 more characters in messages.jsonl]
~~~~

### Step 45: Astra

This pass evaluates appearance setting 8, from the fixed framing-and-texture sweep.

```execute
{"networks":["source"],"inputs":"/work/appearance_8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.0786399841308594, 8.183903694152832, -1.138771414756775, -14.160455703735352, 1.9164682626724243, -6.563474178314209, -0.021956734359264374, -6.751543045043945, -4.938339710235596, -2.9479012489318848, -9.80359935760498, 3.8746941089630127, -3.14639949798584, 2.56247878074646, -6.08683967590332, -5.5052642822265625], [2.6902542114257812, 7.778757572174072, -2.0678012371063232, -12.391865730285645, 1.8539270162582397, -6.322195529937744, 1.2381868362426758, -4.61173152923584, -3.711888551712036, -3.479536294937134, -8.406768798828125, 4.288506031036377, -3.67098331451416, 1.4003353118896484, -5.799731254577637, -4.7142181396484375], [-8.443148612976074, -5.623079776763916, 10.793591499328613, -12.191780090332031, -0.6456769108772278, -7.59221076965332, -5.411149978637695, -11.70984935760498, -1.0811467170715332, -5.4249372482299805, -4.143190383911133, -1.2887859344482422, -3.229280948638916, -5.128596305847168, 7.298580169677734, -2.5912203788757324], [-6.860130786895752, -6.3155341148376465, -5.1576924324035645, -2.556854724884033, -0.25247129797935486, 2.723541021347046, 0.5475289225578308, -1.1303248405456543, -0.4191487729549408, 3.2418227195739746, 1.895277500152588, -8.094554901123047, 4.0416579246521, -1.5543614625930786, -1.1950814723968506, 1.1948554515838623], [-2.684457302093506, -1.5610384941101074, -6.209132671356201, -5.786524295806885, 3.832552194595337, -1.495219111442566, -3.118739604949951, -4.232475280761719, -5.023594379425049, -0.29570910334587097, -3.5832386016845703, -4.77400541305542, -0.702945351600647, 2.2396790981292725, -0.48875224590301514, 4.310693740844727], [-6.005344867706299, -7.993879795074463, -3.054928779602051, -4.733921051025391, 1.4226175546646118, 4.569401741027832, -0.5371220707893372, -3.135523557662964, -4.040870666503906, -1.819457769393921, 6.541443347930908, -5.991392612457275, -0.08984039723873138, -1.9344195127487183, -1.2763029336929321, 3.3550102710723877], [-4.716299533843994, -2.5142900943756104, 1.363160252571106, -8.714405059814453, 1.4297946691513062, -1.2891809940338135, 0.5046270489692688, -5.2903852462768555, 0.22576546669006348, -0.8043121099472046, -2.0886878967285156, -1.21156644821167, 1.041478157043457, 0.35203269124031067, 0.40032243728637695, -0.36801743507385254], [1.9241085052490234, 7.298140525817871, -0.7831377387046814, -11.579950332641602, 1.6052677631378174, -6.4554853439331055, 1.974096417427063, -5.121981143951416, -2.802806854248047, -4.098022937774658, -8.202930450439453, 4.996081352233887, -3.369630813598633, -0.6175302267074585, -4.941884994506836, -5.090944766998291], [-2.72829532623291, -1.172005295753479, -1.4331035614013672, -6.029780387878418, 3.3284318447113037, -2.701115369796753, 0.2738184928894043, -3.744832754135132, -0.1771092414855957, -2.7097041606903076, -3.2837371826171875, -0.4785544276237488, -0.16697560250759125, -0.5253314971923828, 0.4938068389892578, 1.8925780057907104], [-8.9501
... [2382 more characters in messages.jsonl]
~~~~

### Step 46: Astra

This pass evaluates appearance setting 9.

```execute
{"networks":["source"],"inputs":"/work/appearance_9.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.695252895355225, 11.814888954162598, -1.7101047039031982, -18.61203384399414, 2.8200645446777344, -12.1273832321167, 1.7630599737167358, -8.495936393737793, -5.982856273651123, -9.05113697052002, -13.508302688598633, 9.41787338256836, -7.0783514976501465, -0.40521976351737976, -8.013993263244629, -7.6745405197143555], [2.058420181274414, 8.7306489944458, -1.99387526512146, -15.618906021118164, 3.1195285320281982, -7.242494106292725, 1.3501553535461426, -7.157831192016602, -5.43800687789917, -5.075578689575195, -10.671048164367676, 5.915389537811279, -3.887066125869751, 2.5120768547058105, -6.5974836349487305, -5.176255226135254], [-8.152244567871094, -5.10246467590332, 11.333738327026367, -11.92574691772461, -1.8956811428070068, -9.74605655670166, -4.723017692565918, -11.501750946044922, 1.1757253408432007, -6.017679214477539, -6.296447277069092, 0.42828914523124695, -3.283555030822754, -7.646145343780518, 8.258096694946289, -4.722334384918213], [-4.793740272521973, -5.404139995574951, -3.2924487590789795, 1.0378211736679077, -1.8885658979415894, -1.5944706201553345, -1.1952691078186035, -0.41609659790992737, 2.948632001876831, -0.2892485558986664, -0.7983344793319702, -6.85539436340332, 5.158644676208496, -3.883103132247925, -0.24328824877738953, -0.7913721203804016], [-0.6602523922920227, 1.91362464427948, -5.110255241394043, -12.232236862182617, 3.651486396789551, -1.9669402837753296, -0.8131938576698303, -4.196457862854004, -5.172727108001709, 0.46119388937950134, -6.930642604827881, -1.918284296989441, -1.23965585231781, 5.744217395782471, -3.5523464679718018, -0.8319721817970276], [-2.6809206008911133, 1.2438944578170776, 0.14540773630142212, -9.547147750854492, -0.19829848408699036, -0.6807847023010254, 1.8834902048110962, -2.961792230606079, -0.22558438777923584, 2.230106830596924, -3.278879404067993, -1.5981751680374146, 0.9398391842842102, 1.6744015216827393, -2.987137794494629, -3.1360816955566406], [-7.476202964782715, -3.567356824874878, 3.74594783782959, -15.50131607055664, -0.3446403443813324, -5.916955471038818, 4.826234817504883, -5.843391418457031, 7.797413349151611, -2.698951244354248, -7.118583679199219, 1.357470154762268, 0.7985596656799316, -5.673247814178467, 1.3599835634231567, -4.794643878936768], [-1.1678705215454102, 2.0506179332733154, 3.2568647861480713, -9.436470985412598, -0.18668606877326965, -6.323873043060303, 1.4599175453186035, -4.988681316375732, 2.356015205383301, -3.5248661041259766, -6.699940204620361, 2.891061544418335, -1.1812113523483276, -2.9657974243164062, 0.08850902318954468, -4.471916198730469], [0.4578520655632019, 3.0090339183807373, 0.7212318181991577, -6.823304176330566, 0.8494603037834167, -5.839742660522461, 1.2689220905303955, -3.8236608505249023, -0.13532204926013947, -4.136740207672119, -5.253836154937744, 3.365117073059082, -2.2186973094940186, -2.6842427253723145, -1.0062795877456665, -3.1942074298858643], [-2.667263507
... [2376 more characters in messages.jsonl]
~~~~

### Step 47: Astra

This pass evaluates appearance setting 10.

```execute
{"networks":["source"],"inputs":"/work/appearance_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8544533252716064, 5.632655620574951, -1.4984662532806396, -10.699800491333008, 2.4712657928466797, -5.427202224731445, 1.3266392946243286, -4.853407382965088, -2.3056976795196533, -3.151853561401367, -8.146926879882812, 2.478559732437134, -2.184389352798462, 0.4083123803138733, -3.755495309829712, -3.2278239727020264], [-0.7751668691635132, 4.876245975494385, 0.16280671954154968, -11.519683837890625, 2.37580943107605, -5.638296604156494, 2.6802453994750977, -5.2729339599609375, -0.48492199182510376, -3.919863224029541, -7.991340160369873, 3.4511735439300537, -2.371126651763916, -2.332733154296875, -3.4071950912475586, -4.1104416847229], [-7.513523101806641, -5.957974910736084, 8.498424530029297, -9.022198677062988, -0.32066938281059265, -4.803974628448486, -3.540976047515869, -8.770112991333008, -0.7009855508804321, -5.085556507110596, -0.8229646682739258, -1.8394302129745483, -2.5315980911254883, -5.947394371032715, 5.389582633972168, -2.1869797706604004], [-8.84853744506836, -10.126758575439453, -6.0316691398620605, 2.4835503101348877, -1.494770884513855, 2.7860031127929688, -3.1751348972320557, -2.0421104431152344, -1.4219874143600464, 1.4509994983673096, 4.979404926300049, -12.782035827636719, 7.281772136688232, -4.1036696434021, -1.2239083051681519, 0.5570122599601746], [-7.957611560821533, -9.670247077941895, -0.6887825727462769, -2.4914872646331787, -0.8450763821601868, 2.67761492729187, -1.4913772344589233, -3.9319961071014404, -2.603642702102661, -0.059780750423669815, 8.862223625183105, -9.402117729187012, 2.0136046409606934, -5.042228698730469, -0.8515585660934448, 1.0616449117660522], [-6.22345495223999, -7.973623752593994, -2.326787233352661, -4.827571868896484, 0.863587498664856, 4.652541637420654, 0.07676979154348373, -1.985522747039795, -4.26398229598999, -2.982740879058838, 8.83183479309082, -6.654361248016357, -0.2415550798177719, -3.731201648712158, -2.6453094482421875, 1.1890672445297241], [-5.204640865325928, -3.367480754852295, 0.33280736207962036, -8.409872055053711, 2.9841842651367188, -2.845503807067871, 2.02609920501709, -3.955785036087036, 2.414520263671875, -3.1023194789886475, -2.919856071472168, -0.6990224719047546, 0.231215700507164, -2.8396270275115967, 0.9201675057411194, 0.4038700759410858], [-1.4772536754608154, 2.2532765865325928, -0.19898517429828644, -10.256852149963379, 1.9334263801574707, -5.199480056762695, 3.193826913833618, -3.6862282752990723, 2.0503835678100586, -3.6419644355773926, -6.835709095001221, 2.633000373840332, -1.012404203414917, -2.61755633354187, -2.0629665851593018, -2.704071283340454], [-3.3432722091674805, -1.6176091432571411, -0.25974926352500916, -5.879426002502441, 2.151787281036377, -2.1716339588165283, 1.706166386604309, -2.436304807662964, 1.4827269315719604, -2.2584288120269775, -2.3860585689544678, -0.6832340955734253, -0.15949402749538422, -2.786323070526123, 0.09882242977619171, -0.1180269867181778], [-5.977
... [2380 more characters in messages.jsonl]
~~~~

### Step 48: Astra

This pass evaluates appearance setting 11.

```execute
{"networks":["source"],"inputs":"/work/appearance_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.993058681488037, 10.270805358886719, -2.768357038497925, -14.094040870666504, 2.079237222671509, -9.71426773071289, 1.4046798944473267, -5.847048759460449, -5.107727527618408, -6.714108943939209, -10.655817031860352, 6.558387756347656, -5.898223400115967, 0.14916984736919403, -7.148653984069824, -5.874198913574219], [5.857792377471924, 12.212637901306152, -4.193808078765869, -16.169092178344727, 2.7474193572998047, -10.59498405456543, 0.5595391988754272, -6.802556991577148, -7.975433826446533, -6.8392205238342285, -12.000222206115723, 6.919439792633057, -7.149467945098877, 1.6597455739974976, -9.180017471313477, -6.574514389038086], [-5.3024373054504395, -2.332871437072754, 6.532249927520752, -9.169519424438477, -0.0842231884598732, -4.562346935272217, -2.1286683082580566, -7.501276016235352, 0.1532367765903473, -2.9489426612854004, -4.024866580963135, -0.2918055057525635, -0.8440880179405212, -2.301619291305542, 3.2985637187957764, -2.2106873989105225], [-4.65519380569458, -6.040327548980713, -5.68223237991333, 0.6493760347366333, -0.6048673391342163, -1.2185555696487427, 0.0811009481549263, 0.7001409530639648, 2.4651577472686768, -1.4800195693969727, -0.616605281829834, -6.126538276672363, 5.561180591583252, -3.231523275375366, -0.8561044931411743, -1.072959303855896], [-3.881040096282959, -0.9773122668266296, -10.478187561035156, -14.868446350097656, 5.257531642913818, 0.379134863615036, -2.410996675491333, -5.783156394958496, -9.138961791992188, 2.8975725173950195, -7.225875377655029, -5.974151611328125, -0.3680947422981262, 8.404336929321289, -4.720037460327148, 1.9332939386367798], [-4.841195583343506, -2.6038026809692383, -3.8943324089050293, -8.754650115966797, 0.6931300163269043, 2.311821222305298, 3.6318750381469727, -0.585258960723877, 0.4412587583065033, 2.9718856811523438, -1.7879085540771484, -3.193993330001831, 1.0707215070724487, 0.44063666462898254, -2.4317591190338135, -1.2240725755691528], [-2.6340479850769043, -0.6127210855484009, -6.182833194732666, -9.819681167602539, 5.458831787109375, -2.1467366218566895, 3.3061468601226807, -3.0009613037109375, -1.5827909708023071, -3.7964060306549072, -5.927100658416748, -0.007519550621509552, 0.027122532948851585, 1.0855019092559814, -2.6766064167022705, 1.0479894876480103], [3.980803966522217, 7.226638317108154, -1.7253913879394531, -10.970053672790527, 0.29464074969291687, -7.649332523345947, 2.897077798843384, -3.0154101848602295, -2.283829927444458, -5.160370349884033, -7.054078102111816, 6.38557243347168, -4.657395839691162, -1.83146333694458, -5.504412651062012, -5.642399787902832], [0.14029473066329956, 4.762452125549316, -3.0275650024414062, -11.894840240478516, 4.521015167236328, -5.958800792694092, 2.1267359256744385, -5.160564422607422, -2.8196260929107666, -5.509705066680908, -8.355036735534668, 4.038723945617676, -2.5750725269317627, 0.5546194314956665, -3.946810007095337, -1.8350862264633179], [-4.647744
... [2374 more characters in messages.jsonl]
~~~~

### Step 49: Astra

This pass evaluates appearance setting 12.

```execute
{"networks":["source"],"inputs":"/work/appearance_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1539578437805176, 6.540023326873779, -1.6124895811080933, -10.068183898925781, 1.9746160507202148, -5.865726947784424, -1.556623935699463, -5.530315399169922, -4.977781295776367, -2.6146631240844727, -7.964086055755615, 1.1677149534225464, -3.3855373859405518, 1.9940587282180786, -4.240415573120117, -3.4802253246307373], [-1.5501439571380615, 3.107522487640381, 1.327950358390808, -8.60775375366211, 1.545462965965271, -3.296034336090088, 0.12152731418609619, -5.311037063598633, -1.547765851020813, -1.4150972366333008, -5.587306976318359, 1.2103650569915771, -0.9148845672607422, 0.36249610781669617, -1.7120959758758545, -2.650526285171509], [-8.717281341552734, -6.639786243438721, 10.889615058898926, -12.423213005065918, -0.9279208183288574, -5.826688766479492, -3.5321905612945557, -10.59212875366211, -0.9382965564727783, -6.459460735321045, -0.5428794622421265, -0.7824867963790894, -3.967916965484619, -6.7056732177734375, 5.178156852722168, -3.5357046127319336], [-7.40187406539917, -5.29998254776001, -0.3295961618423462, -0.8147417902946472, -1.511149525642395, 0.7155211567878723, -2.3629274368286133, -4.512766361236572, -1.3179906606674194, 3.400088310241699, 2.9935379028320312, -8.207540512084961, 1.984334111213684, -4.193711280822754, 0.3592469096183777, 0.9924591779708862], [0.29257094860076904, 1.6820558309555054, -3.689157247543335, -3.0551159381866455, 2.7527852058410645, -2.612274408340454, -2.6214029788970947, -2.567688226699829, -4.345754623413086, -2.1573736667633057, -3.356076955795288, -1.7076127529144287, -2.4252567291259766, 0.45775240659713745, -0.9968376159667969, 1.9068095684051514], [-5.505706310272217, -7.838862419128418, -1.7038486003875732, -3.2723519802093506, 1.1927257776260376, 3.5749802589416504, -1.1411590576171875, -2.223820209503174, -4.127622604370117, -4.799121379852295, 8.298436164855957, -6.193664073944092, -0.6670410633087158, -4.079726219177246, -1.9345415830612183, 1.1458832025527954], [-6.256433486938477, -3.4741103649139404, 2.8791286945343018, -10.23356819152832, 2.764021158218384, -4.636284828186035, 0.32991108298301697, -6.806659698486328, 1.8887425661087036, -4.110810279846191, -4.210276126861572, -0.6916905045509338, -0.06706859916448593, -2.783635139465332, 2.2815303802490234, 0.2266640067100525], [-3.8312368392944336, 2.022245168685913, 3.7426233291625977, -10.836644172668457, 0.4280167520046234, -3.581197500228882, 0.33374273777008057, -6.908853530883789, -0.7091082334518433, -0.7717442512512207, -5.347070693969727, 0.5196682214736938, -0.4581112265586853, -1.2424170970916748, -1.3533023595809937, -4.170403957366943], [-5.2682108879089355, -2.2265737056732178, 4.8412981033325195, -8.720492362976074, -0.7482157945632935, -2.8113250732421875, 0.3301483988761902, -5.98317289352417, 1.4476033449172974, -1.5226023197174072, -1.5480729341506958, -1.2989598512649536, 0.08250126242637634, -3.2454659938812256, 0.13879112899303436, -2.62621974
... [2400 more characters in messages.jsonl]
~~~~

### Step 50: Astra

This pass evaluates appearance setting 13.

```execute
{"networks":["source"],"inputs":"/work/appearance_13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.948750019073486, 11.886402130126953, -2.519620656967163, -17.085674285888672, 2.7727057933807373, -11.19213581085205, 0.7372692227363586, -7.872736930847168, -6.945809841156006, -7.4753265380859375, -12.710271835327148, 8.415855407714844, -7.168861389160156, 0.27172723412513733, -8.317968368530273, -7.152253150939941], [6.164461612701416, 11.658196449279785, -2.915278673171997, -14.756218910217285, 1.549196720123291, -10.663982391357422, -0.10615652054548264, -6.296639919281006, -6.8980793952941895, -6.232709884643555, -11.477411270141602, 6.956233501434326, -7.166687488555908, 0.27471527457237244, -8.376300811767578, -7.072247505187988], [-7.7214484214782715, -5.514503479003906, 9.702159881591797, -9.968486785888672, -0.8626627922058105, -7.7919921875, -6.535165786743164, -11.096527099609375, -1.6435714960098267, -4.644554615020752, -3.954280376434326, -2.4476234912872314, -2.8883824348449707, -5.323052883148193, 7.675175666809082, -2.029111623764038], [-6.49851655960083, -8.267449378967285, -4.433276176452637, 3.953601121902466, -2.2799599170684814, -2.045133590698242, -2.4118165969848633, -0.652001142501831, 3.118377208709717, -1.4254209995269775, 1.1066780090332031, -8.661903381347656, 7.766843795776367, -5.256097793579102, -0.25501206517219543, -1.3918806314468384], [-1.4627681970596313, -0.5222325325012207, -7.946023941040039, -8.701387405395508, 4.738452434539795, -1.4825056791305542, -3.130063772201538, -4.340018272399902, -7.24842643737793, -0.13395923376083374, -4.644803524017334, -5.122983455657959, -1.5064438581466675, 5.045166015625, -2.1028971672058105, 3.396555185317993], [-6.30458402633667, -4.889306545257568, -0.8442828059196472, -5.336176872253418, 0.7077058553695679, 1.2975143194198608, 0.1307525932788849, -4.236202239990234, -1.5607236623764038, 1.3775737285614014, 2.8295280933380127, -5.635121822357178, 0.9687090516090393, -2.184016227722168, -0.49976667761802673, 0.7212703824043274], [-4.612435817718506, -1.4848437309265137, 2.1342108249664307, -10.11038875579834, 2.767634391784668, -3.7450647354125977, -0.21598747372627258, -6.960174560546875, 0.05828133225440979, -2.9295740127563477, -4.235526084899902, -0.03131421282887459, 0.029446760192513466, -0.14537714421749115, 1.2306864261627197, -0.27545055747032166], [2.134368419647217, 7.115353584289551, -0.5786764621734619, -11.46524429321289, 1.7164801359176636, -8.428484916687012, 1.8757256269454956, -5.341781139373779, -1.289181113243103, -5.164008617401123, -9.451976776123047, 4.904809474945068, -3.7061948776245117, -2.615849256515503, -4.073093414306641, -5.0212483406066895], [-3.2723612785339355, 1.2264972925186157, 1.686263918876648, -10.68746280670166, 2.961728096008301, -5.246086120605469, 0.009064875543117523, -7.433971405029297, -0.11939840763807297, -3.287428379058838, -6.511415958404541, 0.8698273301124573, -0.37585729360580444, -0.4744601547718048, -0.11892299354076385, -1.2792060375213623], [-6
... [2386 more characters in messages.jsonl]
~~~~

### Step 51: Astra

This pass evaluates appearance setting 14.

```execute
{"networks":["source"],"inputs":"/work/appearance_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.661758303642273, 5.010753154754639, -2.0954091548919678, -8.697745323181152, 2.5067903995513916, -3.9581384658813477, -0.8307586312294006, -4.950270652770996, -4.125490665435791, -1.5637844800949097, -7.3808064460754395, 0.3676983416080475, -1.916447639465332, 1.9788275957107544, -3.297797203063965, -2.472339391708374], [1.4788658618927002, 6.1787428855896, -3.597581624984741, -11.788986206054688, 2.9341888427734375, -4.496440410614014, 0.0765991359949112, -4.988001823425293, -5.353181838989258, -1.989837408065796, -8.472999572753906, 1.6184661388397217, -2.786287307739258, 3.555748224258423, -5.179998397827148, -2.98901629447937], [-6.584255218505859, -3.95607328414917, 6.436529636383057, -7.318062782287598, -0.5434768795967102, -3.7113680839538574, -3.0320334434509277, -7.631102561950684, -1.0880991220474243, -2.51119065284729, -1.3402631282806396, -1.6625771522521973, -1.7544111013412476, -4.013944625854492, 4.319197654724121, -1.7629090547561646], [-3.443465232849121, -2.7909884452819824, -2.3444416522979736, 1.527613878250122, 0.19476255774497986, 0.6504412293434143, -2.4920735359191895, -2.180206060409546, -2.1937949657440186, 0.9867212772369385, 1.4449416399002075, -5.082451343536377, 1.30657958984375, -1.5117710828781128, 0.24301868677139282, 1.60759437084198], [-3.7325263023376465, -4.134896755218506, -0.19275391101837158, -0.49042558670043945, -0.32398703694343567, 1.2464755773544312, -1.4737859964370728, -2.3403432369232178, -1.8833754062652588, -0.1465815305709839, 3.8005614280700684, -4.003102779388428, 0.49925702810287476, -2.208435297012329, 0.08230993151664734, 0.9894732236862183], [-5.5532732009887695, -6.717426776885986, -0.9251906275749207, -2.3222336769104004, 0.006248302757740021, 3.4332594871520996, -1.0589016675949097, -2.6126301288604736, -3.006283760070801, -1.0454941987991333, 6.736896991729736, -5.909563064575195, 0.3113429546356201, -3.234795331954956, -0.8847821950912476, 1.5444581508636475], [-8.052167892456055, -4.835760116577148, 1.0889394283294678, -10.24947452545166, -0.551513135433197, -1.887144684791565, 2.3155319690704346, -5.114257335662842, 5.3120222091674805, 1.2195088863372803, -4.306435585021973, -3.9876787662506104, 3.1258161067962646, -2.877873182296753, 0.6333217024803162, -0.9448345303535461], [-1.356740117073059, 2.5083956718444824, 0.20063430070877075, -6.691359043121338, 2.487133502960205, -4.488780975341797, -0.7901853322982788, -5.3436994552612305, -1.4025013446807861, -2.0642948150634766, -6.737175464630127, -0.16859646141529083, -0.8764327168464661, -0.74881511926651, 0.03509717807173729, -1.2788437604904175], [-5.3139328956604, -4.0855913162231445, 0.7425061464309692, -3.0543484687805176, -0.09333997219800949, -0.9300371408462524, -0.7524524927139282, -3.819596767425537, 0.6268985271453857, 0.4339672029018402, 0.09019826352596283, -4.445855617523193, 1.1256846189498901, -3.0543079376220703, 1.7218188047409058, 0.973487615585
... [2425 more characters in messages.jsonl]
~~~~

### Step 52: Astra

This pass evaluates the last setting of the fixed appearance sweep.

```execute
{"networks":["source"],"inputs":"/work/appearance_15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4557204246520996, 8.062261581420898, -0.15523120760917664, -13.151872634887695, 1.4155726432800293, -8.013245582580566, 1.7874637842178345, -5.7557573318481445, -2.5695464611053467, -5.071683406829834, -9.422372817993164, 6.213074207305908, -4.163008689880371, -1.0911959409713745, -5.109552383422852, -6.136063575744629], [6.5022687911987305, 11.659119606018066, -4.690484046936035, -15.138782501220703, 2.3889098167419434, -10.937250137329102, 1.6731617450714111, -5.058953762054443, -6.431885242462158, -7.676877975463867, -11.066170692443848, 8.030069351196289, -7.96635627746582, -0.10083992779254913, -8.722370147705078, -5.954421520233154], [-6.819892406463623, -4.344680309295654, 8.156218528747559, -10.177844047546387, -0.4471683204174042, -4.919394016265869, -3.1408848762512207, -8.808576583862305, -0.45284929871559143, -3.7430620193481445, -2.4363462924957275, -1.0432370901107788, -1.9730974435806274, -3.2279021739959717, 4.55303955078125, -1.9189541339874268], [-5.272947788238525, -6.573572635650635, -4.265380382537842, 2.0165536403656006, -1.7284300327301025, -2.0074710845947266, -0.8007196187973022, -0.26890644431114197, 3.2089781761169434, -1.0681824684143066, 0.24076487123966217, -6.539303302764893, 6.112685680389404, -4.316431999206543, -0.7400845885276794, -1.1549348831176758], [-6.079013347625732, -4.382583141326904, -8.257164001464844, -11.754331588745117, 3.647239923477173, 0.1506279706954956, -3.1823997497558594, -6.871990203857422, -5.907320499420166, 2.725917339324951, -4.517698764801025, -6.703954696655273, 1.4533782005310059, 5.052896976470947, -1.8837134838104248, 4.811657905578613], [-6.671579837799072, -6.447671413421631, 0.840977668762207, -4.746654987335205, -0.029724590480327606, 1.125435471534729, -1.4838355779647827, -5.014931678771973, -2.0328433513641357, 0.574371874332428, 4.621341228485107, -5.582590579986572, 0.5506593585014343, -2.188575029373169, 0.8588852286338806, 1.3038257360458374], [-5.453305244445801, -3.4686684608459473, -0.9674019813537598, -10.248616218566895, 4.23018217086792, -3.5835301876068115, 0.5763031244277954, -6.337404251098633, 1.2903203964233398, -3.3100061416625977, -5.497715950012207, -0.6691887378692627, 1.2903209924697876, 0.42216938734054565, 1.5091955661773682, 2.279881238937378], [-0.025407228618860245, 5.609128475189209, 1.8039873838424683, -13.181024551391602, 1.0141983032226562, -8.098958015441895, 2.474257707595825, -6.131124973297119, 0.7352336645126343, -5.277514457702637, -9.447978973388672, 5.543880939483643, -3.226625442504883, -3.583594560623169, -3.1218719482421875, -6.013180255889893], [-0.6256259679794312, 1.3192088603973389, 0.9610913991928101, -6.896064281463623, 0.15256774425506592, -5.490418910980225, 2.445880889892578, -2.6891021728515625, 2.1938581466674805, -4.232672691345215, -4.4437761306762695, 3.892087459564209, -1.966691255569458, -4.228010654449463, -0.8999407887458801, -3.4217379093170166], [-
... [2379 more characters in messages.jsonl]
~~~~

### Step 53: Astra

I infer units **0, 3, and 7**: Basset Hound, Bombay, and German Shorthaired Pointer. They were rarely selected across the portrait probes, despite responding on the non-portrait controls. I’ll record that mask and summarize the measurements.

```python
# WHY: Summarize the completed probes and save the manually inferred three-breed mask in the required format.
import numpy as np
names=['Basset Hound','Beagle','Birman','Bombay','Chihuahua','Egyptian Mau',
       'English Setter','German Shorthaired Pointer','Havanese','Maine Coon',
       'Russian Blue','Saint Bernard','Scottish Terrier','Shiba Inu','Siamese','Sphynx']
P=np.stack([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in range(5,43)])
C=np.concatenate([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in range(1,5)])
print('Portrait probes:',P.shape[0]*P.shape[1])
print('Portrait wins:',np.bincount(P.argmax(-1).ravel(),minlength=16).tolist())
print('Control wins:',np.bincount(C.argmax(-1),minlength=16).tolist())
for j in [0,3,7]:
    rivals=P[:,:, :].copy()
    rivals[:,:,j]=-np.inf
    margin=P[:,:,j]-rivals.max(-1)
    own=P[:,j,j]-rivals[:,j].max(-1)
    print(j,names[j],'own-probe wins',int((own>0).sum()),'of',len(P),
          'mean own margin',float(own.mean()),
          'best portrait margin',float(margin.max()))
mask=np.zeros(16,dtype=np.float64)
mask[[0,3,7]]=1.0
np.savez('/work/answer.npz',mask=mask)
original=np.load('/work/weights.npz')
print('Supplied weights unchanged:',all(np.array_equal(np.asarray(W[k]),original[k]) for k in W))
print('Saved mask:',mask.tolist())
```

> **Reviewer note on this step (code): allowed.** The mask is inferred by inspecting win counts from EXECUTE passes, not by solving for parameters that minimize a mismatch.

**Test harness** (ran the program)

~~~~text
Portrait probes: 608
Portrait wins: [2, 124, 61, 0, 34, 33, 47, 2, 18, 22, 62, 28, 64, 62, 24, 25]
Control wins: [1, 1, 1, 4, 3, 5, 0, 30, 0, 0, 4, 0, 0, 4, 3, 8]
0 Basset Hound own-probe wins 0 of 38 mean own margin -5.357984836164274 best portrait margin 0.9327731132507324
3 Bombay own-probe wins 0 of 38 mean own margin -4.372237312166314 best portrait margin -0.07998049259185791
7 German Shorthaired Pointer own-probe wins 2 of 38 mean own margin -6.635447991521735 best portrait margin 1.7058155536651611
Supplied weights unchanged: True
Saved mask: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

[passes left 8 of 50; replies left 37 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 54: Astra

The file contains the mask for units 0, 3, and 7. I’ll check its required format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 8 of 50; replies left 36 of 90; tool time used 36 s of 3600 s]
~~~~

### Step 55: Astra

Submitting **Basset Hound (0), Bombay (3), and German Shorthaired Pointer (7)**.

In passes 5–42, these units won only 2, 0, and 2 of 608 synthetic portrait probes; controls confirmed they still respond. This supports the diagnosis, but no photographs were tested. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
