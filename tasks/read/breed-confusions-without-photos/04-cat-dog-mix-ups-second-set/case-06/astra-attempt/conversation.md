# Conversation: Find breed confusions without any photos (cat-dog mix-ups, second set), case 06

| | |
|---|---|
| Task | [Find breed confusions without any photos](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 65 |
| Test runs used | 50 of 50 |
| Thinking time | 39 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver hand-rendered synthetic probes from breed appearance knowledge and ran them through EXECUTE: 64 portraits per breed, coat-only patches, a color-by-texture grid and matched cat/dog shape pairs. It averaged softmax and win counts per breed and compared which units the coats and textures excited. It then combined these readings by hand with the public law (cross-species successor, 2- or 4-cycles; it enumerated the compatible cycle maps in reply 12) to choose two HIGH 4-cycles, 0→5→3→1→0 and 2→4→6→7→2, and wrote a one-hot S with row maxima [5,0,4,1,6,3,7,2].

**Rule check (followed the rules):** All code is weight-only analysis, probe rendering or analysis of EXECUTE results; all 800 network evaluations went through EXECUTE. The answer was set by hand from the observations, with no fitting procedure.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight statistics and relationships between output units. These calculations use only weights, not network evaluations.


```python
# WHY: Inspect the supplied tensors and output-head geometry using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=A-A.mean(axis=0)
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 biases:",b)
print("centered row cosine:\n",cos)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
```


I’ll inspect the supplied tensors and output-head geometry using weights only.

```python
# WHY: Inspect weight statistics and relationships between output units without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=A-A.mean(axis=0)
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 biases:",b)
print("centered row cosine:\n",cos)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Both blocks compute weight statistics and fc2 row cosines only, and the harness rejected the reply without running them.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight statistics and relationships between output units, without evaluating the network.

```python
# WHY: Inspect the supplied tensors and output-head geometry using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=A-A.mean(axis=0)
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 biases:",b)
print("centered row cosine:\n",cos)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics and fc2 geometry only.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) min/max -0.7718111276626587 0.9544466733932495 mean/std -0.0010361711948563526 0.24905889749293972
conv1_b (32,) min/max -0.5543126463890076 0.6563456058502197 mean/std -0.05302549269981682 0.2946110170403195
conv2_w (64, 32, 5, 3) min/max -0.1465771645307541 0.15468299388885498 mean/std -0.0018309942039445618 0.034743405341247785
conv2_b (64,) min/max -1.9692740440368652 1.986756682395935 mean/std 0.28748767317301827 0.7860374321573418
conv3_w (96, 64, 3, 3) min/max -0.15934187173843384 0.1949087232351303 mean/std -0.0027472460984857314 0.04127471940359648
conv3_b (96,) min/max -1.0855680704116821 1.790523886680603 mean/std 0.40056404343340546 0.6665418931269519
conv4_w (96, 24, 3, 3) min/max -0.1971428394317627 0.20106826722621918 mean/std -0.001065621203490963 0.057967866269326915
conv4_b (96,) min/max -1.9877699613571167 2.337897539138794 mean/std 0.04995185055304319 1.0424765894952306
conv5_w (128, 96, 1, 7) min/max -0.07687640935182571 0.06955602765083313 mean/std -0.0004122858784971398 0.014297688244971532
conv5_b (128,) min/max -1.576609492301941 2.018683671951294 mean/std 0.14724267711790162 0.8470060890690501
conv6_w (128, 128, 7, 1) min/max -0.09640639275312424 0.11733020097017288 mean/std -0.0010335425076090487 0.021132036513547562
conv6_b (128,) min/max -1.7092252969741821 2.840026617050171 mean/std 0.26685222757322435 1.0080774688084324
attn_q (128,) min/max -0.126357764005661 0.08568842709064484 mean/std 0.008121650788666557 0.04468025832760749
fc1_w (128, 128) min/max -0.1891230046749115 0.17187558114528656 mean/std 0.00040039527618701554 0.05947063477655824
fc1_b (128,) min/max -0.10202421247959137 0.12442805618047714 mean/std 0.0005343551301848493 0.05455927199753864
fc2_w (8, 128) min/max -0.18062101304531097 0.14758683741092682 mean/std -0.006777784630847661 0.06431989003380231
fc2_b (8,) min/max -0.0773167684674263 0.05333789438009262 mean/std -0.02069284045137465 0.04790706150068603
fc2 biases: [-0.0587  0.044   0.0533 -0.0408  0.0188 -0.0463 -0.0773 -0.0585]
centered row cosine:
 [[ 1.     -0.0291 -0.2723 -0.0847  0.1693 -0.1794 -0.4362 -0.1468]
 [-0.0291  1.     -0.0173 -0.0225 -0.1306 -0.1098 -0.1675 -0.4551]
 [-0.2723 -0.0173  1.     -0.2587 -0.1984  0.1316 -0.1873 -0.1233]
 [-0.0847 -0.0225 -0.2587  1.     -0.2178  0.0271 -0.2817 -0.1265]
 [ 0.1693 -0.1306 -0.1984 -0.2178  1.     -0.4661 -0.0495  0.0012]
 [-0.1794 -0.1098  0.1316  0.0271 -0.4661  1.     -0.154  -0.3156]
 [-0.4362 -0.1675 -0.1873 -0.2817 -0.0495 -0.154   1.      0.1243]
 [-0.1468 -0.4551 -0.1233 -0.1265  0.0012 -0.3156  0.1243  1.    ]]
fc2 row norms: [0.7611 0.7223 0.6982 0.6844 0.6664 0.7502 0.8189 0.741 ]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll compare output relationships after projecting through the first head matrix. This may reveal shared features that are obscured in the final layer alone.

```python
# WHY: Compare weight-derived class directions and head similarities; no inputs or activations are computed.
import numpy as np
from scipy.cluster.hierarchy import linkage
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
A=A-A.mean(0)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def report(name,D):
    D=D-D.mean(0)
    norms=np.linalg.norm(D,axis=1)
    C=D@D.T/np.outer(norms,norms)
    print(name, "norms",norms,"\n",C)
    print("hierarchy",linkage(D,method="ward"))
report("head product",A@B)
report("positive final weights",np.maximum(A,0)@B)
report("positive paths",np.maximum(A,0)@np.maximum(B,0))
report("row-normalized fc1 product",A@(B/np.linalg.norm(B,axis=1)[:,None]))
print("fc1 row sums",np.quantile(B.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm",np.quantile(np.linalg.norm(B,axis=1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head_directions.npz",linear=A@B,positive=np.maximum(A,0)@B,positivepaths=np.maximum(A,0)@np.maximum(B,0))
```

> **Reviewer note on this step (code): allowed.** Computes products and clustering of weight matrices, with no inputs.

**Test harness** (ran the program)

~~~~text
head product norms [1.234 0.964 0.894 1.01  0.983 1.103 1.349 1.152] 
 [[ 1.     0.112 -0.409  0.152  0.445 -0.319 -0.654 -0.29 ]
 [ 0.112  1.    -0.009  0.07  -0.042 -0.087 -0.162 -0.702]
 [-0.409 -0.009  1.    -0.336 -0.331  0.528 -0.157 -0.075]
 [ 0.152  0.07  -0.336  1.    -0.379  0.196 -0.425 -0.203]
 [ 0.445 -0.042 -0.331 -0.379  1.    -0.75  -0.022  0.039]
 [-0.319 -0.087  0.528  0.196 -0.75   1.    -0.158 -0.3  ]
 [-0.654 -0.162 -0.157 -0.425 -0.022 -0.158  1.     0.332]
 [-0.29  -0.702 -0.075 -0.203  0.039 -0.3    0.332  1.   ]]
hierarchy [[ 2.     5.     0.987  2.   ]
 [ 0.     4.     1.187  2.   ]
 [ 1.     3.     1.346  2.   ]
 [ 6.     7.     1.454  2.   ]
 [ 8.    10.     1.66   4.   ]
 [ 9.    12.     2.137  6.   ]
 [11.    13.     2.359  8.   ]]
positive final weights norms [0.586 0.51  0.436 0.538 0.518 0.554 0.696 0.543] 
 [[ 1.     0.142 -0.43   0.07   0.514 -0.426 -0.553 -0.285]
 [ 0.142  1.    -0.135  0.132 -0.073 -0.11  -0.202 -0.674]
 [-0.43  -0.135  1.    -0.281 -0.4    0.626 -0.151  0.002]
 [ 0.07   0.132 -0.281  1.    -0.319  0.111 -0.481 -0.159]
 [ 0.514 -0.073 -0.4   -0.319  1.    -0.726 -0.041 -0.01 ]
 [-0.426 -0.11   0.626  0.111 -0.726  1.    -0.117 -0.226]
 [-0.553 -0.202 -0.151 -0.481 -0.041 -0.117  1.     0.262]
 [-0.285 -0.674  0.002 -0.159 -0.01  -0.226  0.262  1.   ]]
hierarchy [[ 2.     5.     0.441  2.   ]
 [ 0.     4.     0.547  2.   ]
 [ 1.     3.     0.691  2.   ]
 [ 6.     7.     0.763  2.   ]
 [ 8.    10.     0.897  4.   ]
 [ 9.    12.     1.102  6.   ]
 [11.    13.     1.141  8.   ]]
positive paths norms [0.357 0.286 0.253 0.317 0.328 0.352 0.425 0.285] 
 [[ 1.     0.181 -0.422  0.027  0.601 -0.516 -0.636 -0.193]
 [ 0.181  1.    -0.215  0.057  0.024 -0.261 -0.168 -0.556]
 [-0.422 -0.215  1.    -0.28  -0.404  0.614 -0.064 -0.03 ]
 [ 0.027  0.057 -0.28   1.    -0.318  0.1   -0.407 -0.105]
 [ 0.601  0.024 -0.404 -0.318  1.    -0.756 -0.22   0.048]
 [-0.516 -0.261  0.614  0.1   -0.756  1.     0.087 -0.245]
 [-0.636 -0.168 -0.064 -0.407 -0.22   0.087  1.     0.127]
 [-0.193 -0.556 -0.03  -0.105  0.048 -0.245  0.127  1.   ]]
hierarchy [[ 2.     5.     0.28   2.   ]
 [ 0.     4.     0.307  2.   ]
 [ 1.     3.     0.414  2.   ]
 [ 6.     7.     0.481  2.   ]
 [ 9.    10.     0.541  4.   ]
 [ 8.    11.     0.562  4.   ]
 [12.    13.     0.741  8.   ]]
row-normalized fc1 product norms [1.78  1.419 1.294 1.476 1.426 1.633 1.955 1.667] 
 [[ 1.     0.097 -0.423  0.142  0.451 -0.326 -0.641 -0.263]
 [ 0.097  1.     0.003  0.074 -0.069 -0.077 -0.164 -0.697]
 [-0.423  0.003  1.    -0.323 -0.346  0.55  -0.15  -0.108]
 [ 0.142  0.074 -0.323  1.    -0.356  0.178 -0.432 -0.212]
 [ 0.451 -0.069 -0.346 -0.356  1.    -0.752 -0.027  0.074]
 [-0.326 -0.077  0.55   0.178 -0.752  1.    -0.164 -0.315]
 [-0.641 -0.164 -0.15  -0.432 -0.027 -0.164  1.     0.333]
 [-0.263 -0.697 -0.108 -0.212  0.074 -0.315  0.333  1.   ]]
hierarchy [[ 2.     5.     1.421  2.   ]
 [ 0.     4.     1.707  2.   ]
 [ 1.     3.     1.97   2.   ]
 [ 6.     7
... [311 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll trace class directions back through the convolution weights to examine color and texture associations. These are weight projections, not activations or reconstructed network outputs.

```python
# WHY: Project weight-derived output directions backward through channel summaries to inspect color/texture associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(0)
B=np.asarray(W["fc1_w"])
M={}
for i in range(1,7):
    V=np.asarray(W[f"conv{i}_w"])
    if i==4:
        E=np.zeros((96,96))
        for g in range(4):
            E[g*24:(g+1)*24,g*24:(g+1)*24]=V[g*24:(g+1)*24].sum((2,3))
        M[i]=np.eye(96)+E
    else:
        M[i]=V.sum((2,3))
V=np.asarray(W["conv1_w"])
print("conv1 filter RGB sums and bias/norm:")
for i in range(32):
    print(i, V[i].sum((1,2)),float(W["conv1_b"][i]),np.linalg.norm(V[i]))
save={}
for mode in ["signed","guided","positive_edges","centered_guided"]:
    D=A@B
    if mode=="positive_edges":
        D=np.maximum(A,0)@np.maximum(B,0)
    for i in [6,5,4,3,2]:
        if mode in ["guided","centered_guided"]:
            D=np.maximum(D,0)
        T=M[i]
        if mode=="positive_edges":
            # Sum positive spatial coefficients rather than clipping their sum.
            Z=np.maximum(np.asarray(W[f"conv{i}_w"]),0).sum((2,3))
            if i==4:
                T=np.eye(96)
                for g in range(4):
                    T[g*24:(g+1)*24,g*24:(g+1)*24]+=Z[g*24:(g+1)*24]
            else:
                T=Z
        D=D@T
        if mode=="centered_guided":
            D-=D.mean(0)
        D/=max(np.linalg.norm(D),1e-12)
    save[mode]=D
    print("\nMODE",mode)
    print("conv1 direction RGB projection:\n", D@M[1])
    print("top conv1 channels")
    for u in range(8):
        print(u, np.argsort(D[u])[-8:][::-1],np.round(np.sort(D[u])[-8:][::-1],4))
    Dc=D-D.mean(0)
    print("centered conv1-direction cosine\n",Dc@Dc.T/np.outer(np.linalg.norm(Dc,axis=1),np.linalg.norm(Dc,axis=1)))
np.savez("/work/channel_projections.npz",**save)
```

> **Reviewer note on this step (code): allowed.** Projects weight-derived class directions through summed kernels, with no input or activation.

**Test harness** (ran the program)

~~~~text
conv1 filter RGB sums and bias/norm:
0 [-0.715 -0.296  0.041] -0.21693438291549683 0.3954714900698639
1 [-0.155  0.126 -0.126] -0.17462658882141113 2.862811036815266
2 [ 0.539  0.15  -0.134] -0.07886932045221329 1.2109719230107105
3 [ 1.771 -1.549 -0.783] -0.5543126463890076 1.4195901170001812
4 [ 0.513 -0.227  0.841] 0.33637306094169617 0.5450848855104572
5 [-0.122 -0.584  0.598] 0.06997109204530716 2.6629236021915688
6 [ 0.056 -0.045 -0.016] -0.0931520089507103 1.4959071232465422
7 [-0.688 -0.338  1.735] 0.6563456058502197 1.3031193407873929
8 [-0.878  0.23   0.382] 0.08919030427932739 1.9129892933181702
9 [ 2.133 -2.446  1.015] 0.025147737935185432 1.9933670024295715
10 [-1.985  0.616  0.868] 0.3404676914215088 1.3194338837335735
11 [-0.869 -0.048  0.41 ] 0.03418147191405296 2.554927103026555
12 [ 0.035 -0.276 -0.723] -0.46369990706443787 0.6713134519344633
13 [ 1.157 -2.212  1.113] -0.06410586088895798 1.6702025640421059
14 [ 0.627  0.683 -0.288] -0.02806086838245392 0.7083959324972079
15 [ 0.897 -2.034  1.218] 0.09403865784406662 2.0944523381778306
16 [ 0.703 -1.021 -0.326] -0.3338678181171417 1.8194947306293765
17 [ 0.223 -0.152 -0.965] -0.5034378170967102 0.7732314625315185
18 [ 0.984 -0.161 -0.152] -0.06250840425491333 2.7292808450711346
19 [-0.798  0.039  1.41 ] 0.5137479305267334 1.0763190989850044
20 [-0.014 -0.086 -0.026] -0.10986284166574478 1.7151756651031147
21 [-0.133  0.48  -0.065] 0.0094910878688097 2.901502967568967
22 [ 0.069 -0.29   0.171] -0.060479551553726196 1.5527556999150673
23 [ 0.012  0.102 -0.141] -0.12048961967229843 1.3322943488903003
24 [ 0.451 -0.952 -0.415] -0.38864371180534363 1.0760135685891705
25 [-0.692  2.005 -0.42 ] 0.2249058037996292 1.3780519332199137
26 [ 1.133 -3.062  1.29 ] -0.11093434691429138 1.9849740309101187
27 [-0.037  0.117 -1.066] -0.533953845500946 0.42670684150567334
28 [-0.583  0.24   0.762] 0.31898850202560425 1.3063164409445995
29 [-0.799 -0.096 -0.043] -0.265736848115921 0.55763035426043
30 [-0.23   1.209  0.036] 0.1929919570684433 0.8897063351721054
31 [-1.174  2.685 -1.927] -0.4389802813529968 2.0214868610679235

MODE signed
conv1 direction RGB projection:
 [[-0.013 -0.032 -0.09 ]
 [ 0.15  -0.101 -0.103]
 [ 0.113  0.204 -0.374]
 [ 0.074 -0.489  0.378]
 [ 0.053 -0.074  0.07 ]
 [-0.066  0.057 -0.193]
 [-0.209  0.107  0.269]
 [-0.101  0.327  0.044]]
top conv1 channels
0 [ 3 19 10 26 28 24 27 12] [0.083 0.048 0.041 0.034 0.023 0.016 0.007 0.007]
1 [ 5  1 21 18 16 31 11 26] [0.242 0.164 0.15  0.081 0.049 0.048 0.028 0.026]
2 [ 6  3 17  7  4  8 22 27] [0.156 0.092 0.09  0.085 0.079 0.062 0.059 0.051]
3 [26 10 14  9  3 28 25 31] [0.197 0.182 0.105 0.088 0.053 0.041 0.04  0.037]
4 [ 5  1  8 18 21  7 16 15] [0.108 0.102 0.089 0.079 0.049 0.043 0.042 0.038]
5 [ 3 29  0  6  4 14 19 23] [0.107 0.102 0.1   0.089 0.053 0.05  0.038 0.028]
6 [ 1  5 21 13  8 15 16 25] [0.169 0.115 0.106 0.087 0.081 0.072 0.064 0.055]
7 [ 4 30 27 25 13 10  7 14] [0.128 0.078 0.072 0.058 0.052 0.045 0.041 0.039]
centered 
... [4562 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The weight similarities suggest several possible cross-species swaps, but do not identify them reliably. I’ll construct a fixed set of synthetic coat and animal-shape probes from breed descriptions, before observing any EXECUTE results. They are not photographs, so their relevance will remain uncertain.

```python
# WHY: Construct a fixed, non-optimized probe collection from general breed appearance knowledge.
# This code renders inputs only; it never evaluates or fits a network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import json, os
os.makedirs("/work/probes",exist_ok=True)
N=192
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
names=["Abyssinian","Basset Hound","Beagle","Bengal","Egyptian Mau",
       "English Cocker Spaniel","English Setter","Maine Coon"]
def noise(rng,scale):
    a=gaussian_filter(rng.normal(size=(N,N)),scale)
    return a/(a.std()+1e-8)
def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-40,40)))
def ellipse(x,y,cx,cy,rx,ry,soft=.025):
    return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/soft)
def triangle(x,y,pts,soft=.012):
    (a,b,c)=pts
    cross=lambda p,q:(q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0])
    s=np.sign((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    return sigmoid(s*cross(a,b)/soft)*sigmoid(s*cross(b,c)/soft)*sigmoid(s*cross(c,a)/soft)
def blend(im,col,mask):
    col=np.asarray(col)
    if col.ndim==1: col=col[None,None,:]
    return im*(1-mask[...,None])+col*mask[...,None]
def coat(j,x,y,rng):
    fine=noise(rng,.6); med=noise(rng,2.2); broad=noise(rng,9)
    if j==0:
        base=np.array([151,107,65.])+rng.normal(0,10,3)
        tex=6*fine+3*med+4*broad
        out=base[None,None,:]+tex[...,None]
        out-=np.exp(-((x/.32)**2+(y+.4)**2/.5))[...,None]*np.array([18,20,21])
    elif j in [3,4]:
        base=np.array([175,136,85.] if j==3 else [158,154,143.])+rng.normal(0,8,3)
        out=np.broadcast_to(base,(N,N,3)).copy()
        marks=np.zeros((N,N))
        for t in range(85 if j==3 else 100):
            cx,cy=rng.uniform(-1.6,1.6,2)
            r=rng.uniform(.025,.075) if j==3 else rng.uniform(.018,.06)
            d=((x-cx)/(r*rng.uniform(.7,1.5)))**2+((y-cy)/r)**2
            if j==3 and rng.random()<.7:
                m=np.exp(-((d-1)/.5)**2)
            else: m=np.exp(-d*1.5)
            marks=np.maximum(marks,m)
        out-=marks[...,None]*np.array([91,85,67] if j==3 else [94,91,83])
        out+=(5*fine+4*med)[...,None]
    elif j==7:
        if rng.random()<.22: base=np.array([133,132,125.])
        else: base=np.array([126,107,83.])
        stripe=(.5+.5*np.cos(x*32+3*np.sin(y*7)+med*.7))**7
        out=base[None,None,:]+(12*med+5*fine+8*broad)[...,None]
        out-=stripe[...,None]*np.array([44,40,32])
    elif j in [1,2]:
        base=np.array([171,117,64.])+rng.normal(0,9,3)
        out=base[None,None,:]+(5*fine+5*med+5*broad)[...,None]
        saddle=sigmoid((y-.35)*14)*sigmoid((np.abs(x)-.17)*18)
        out=blend(out,[40,34,29],saddle*.94)
        white=sigmoid((.11+np.maximum(y,0)*.17-np.abs(x))*35)
        out=blend(out,np.array([224,218,203])[None,None,:]+(4*fine+3*med)[...,None],white)
    elif j==5:
        r=rng.random()
        base=np.array([166,110,53.] if r<.55 else ([48,40,35.] if r<.85 else [145,83,45.]))
        out=base[None,None,:]+(5*fine+8*med+7*broad)[...,None]
        if r>.85:
            white=sigmoid((.13-np.abs(x))*30)*sigmoid((y+.1)*12)
            out=blend(out,[215,207,190],white)
    elif j==6:
        out=np.broadcast_to([216.,216.,204.],(N,N,3)).copy()
        marks=np.zeros((N,N))
        for t in range(170):
            cx,cy=rng.uniform(-1.7,1.7,2); r=rng.uniform(.012,.05)
            marks=np.maximum(marks,np.exp(-(((x-cx)/r)**2+((y-cy)/(r*1.5))**2)))
        patch=np.array([41.,41.,38.]) if rng.random()<.72 else np.array([107.,75.,46.])
        out=blend(out,patch,marks*.9)
        out+=(4*fine+3*med)[...,None]
    return np.clip(out,0,255)

def render(j,idx,texture=False):
    rng=np.random.default_rng(531173+idx*101+j*10007+(1000000 if texture else 0))
    # Background textures are independently selected, not breed-specific.
    outdoors=rng.random()<.5
    bg=np.array([97,116,77.] if outdoors else [153,143,128.])+rng.normal(0,23,3)
    im=bg[None,None,:]+(13*noise(rng,12)+7*noise(rng,3)+2*noise(rng,.7))[...,None]
    im+=yy[...,None]*rng.uniform(-20,20)
    if not outdoors:
        line=sigmoid((yy-rng.uniform(.1,.65))*50)
        im=blend(im,np.clip(bg*.72,0,255),line*.3)
    scale=rng.uniform(.78,1.12)
    if idx%4==0: scale*=.70
    ang=rng.uniform(-.16,.16)
    dx,dy=rng.uniform(-.12,.12,2)
    x=((xx-dx)*np.cos(ang)+(yy-dy)*np.sin(ang))/scale
    y=(-(xx-dx)*np.sin(ang)+(yy-dy)*np.cos(ang))/scale
    fur=coat(j,x,y,rng)
    if texture:
        mask=ellipse(x,y,0,0,.9,.9,.05)
        shade=1-.13*x+.07*noise(rng,10)
        im=blend(im,fur*shade[...,None],mask)
    else:
        cat=j in [0,3,4,7]
        shag=j in [5,7]
        edge=noise(rng,.8 if not shag else 1.3)*(.003 if not shag else .012)
        yhead=-.20 if idx%4==0 else -.08
        # Torso and chest.
        body=ellipse(x+edge,y,0,.70,.46 if cat else .52,.69,.025 if not shag else .05)
        bodyfur=fur*(.82+.12*np.cos(x*2))[...,None]
        im=blend(im,bodyfur,body)
        if j in [1,2,6] or (j==7 and idx%3==0):
            chest=ellipse(x,y,0,.72,.22,.42,.09)
            im=blend(im,[224,217,201],chest*body*.92)
        # Ears lie behind the head.
        if cat:
            er=.63 if j!=7 else .76
            for s in [-1,1]:
                pts=[(s*.44,yhead-.20),(s*.40,yhead-er),(s*.08,yhead-.33)]
                ear=triangle(x+edge,y,pts,.003 if j!=7 else .005)
                im=blend(im,fur*.82,ear)
                pts2=[(s*.37,yhead-.28),(s*.37,yhead-er+.12),(s*.17,yhead-.34)]
                inner=triangle(x,y,pts2,.004)
                im=blend(im,[132,102,91],inner*.65)
        else:
            ew,eh={1:(.235,.58),2:(.20,.40),5:(.255,.57),6:(.22,.48)}[j]
            for s in [-1,1]:
                ear=ellipse(x+edge,y,s*.43,yhead+.12,ew,eh,.035 if j!=5 else .065)
                if j in [1,2]: ecol=np.array([130,80,43.])[None,None,:]+noise(rng,3)[...,None]*7
                elif j==6: ecol=np.array([48,48,43.])[None,None,:]+noise(rng,2)[...,None]*9
                else: ecol=fur*.8
                fold=.86+.12*np.cos(x*39+np.sin(y*18)*1.5)
                im=blend(im,ecol*fold[...,None],ear)
        rx=.43 if cat else (.38 if j==6 else .42)
        ry=.41 if cat else .48
        face=ellipse(x+edge,y,0,yhead,rx,ry,.025 if not shag else .045)
        shade=np.clip(1-.15*x+.12*(yhead-y)-.18*(x/rx)**2,.57,1.2)
        im=blend(im,fur*shade[...,None],face)
        # Short forehead tabby markings.
        if j in [3,4,7]:
            for k in [-1,0,1]:
                streak=np.exp(-((x-k*.11)/(0.018 if j!=7 else .027))**2)
                streak*=sigmoid((y-(yhead-.37))*45)*sigmoid(((yhead-.12)-y)*45)
                im=blend(im,[54,47,38],streak*face*.65)
        # Soft cheek and muzzle planes.
        if cat:
            muzzlecol=np.array([186,164,131.] if j in [0,3] else [193,188,172.])
            if j==7: muzzlecol=np.array([191,178,155.])
            for s in [-1,1]:
                mu=ellipse(x,y,s*.095,yhead+.17,.13,.105,.13)
                im=blend(im,muzzlecol,mu*.8)
            chin=ellipse(x,y,0,yhead+.27,.14,.07,.15)
            im=blend(im,[210,202,181],chin*.7)
        else:
            mc=np.array([221,214,199.] if j in [1,2,6] else [171,119,67.])
            if j==5: mc=np.median(fur.reshape(-1,3),axis=0)*1.1
            for s in [-1,1]:
                mu=ellipse(x,y,s*.10,yhead+.26,.19,.18,.14)
                im=blend(im,mc,mu*.85)
        # Eyes with dark rims, colored iris, pupil, and catchlight.
        ey=yhead-.065
        for s in [-1,1]:
            ex=s*(.20 if cat else .19)
            rim=ellipse(x,y,ex,ey,.085 if cat else .065,.048 if cat else .050,.08)
            im=blend(im,[35,28,23],rim)
            iris=ellipse(x,y,ex,ey,.061 if cat else .045,.035,.08)
            ic=[125,139,71] if cat else [91,68,39]
            im=blend(im,ic,iris)
            pupil=ellipse(x,y,ex,ey,.012 if cat else .023,.032 if cat else .029,.06)
            im=blend(im,[10,12,10],pupil)
            glint=ellipse(x,y,ex-.014,ey-.013,.010,.009,.08)
            im=blend(im,[237,235,219],glint*.9)
        # Nose and mouth.
        if cat:
            nose=triangle(x,y,[( -.045,yhead+.14),(.045,yhead+.14),(0,yhead+.19)],.00035)
            im=blend(im,[111,66,57],nose)
            for s in [-1,1]:
                mouth=np.exp(-((y-(yhead+.225+s*x*.22))/.009)**2)*ellipse(x,y,s*.05,yhead+.23,.075,.034,.08)
                im=blend(im,[59,45,37],mouth*.7)
            for s in [-1,1]:
                for k in [-1,0,1]:
                    whisk=np.exp(-((y-(yhead+.19+k*.036+s*x*k*.10))/.003)**2)
                    whisk*=sigmoid((s*x-.13)*80)*sigmoid((.48-s*x)*80)
                    im=blend(im,[211,207,190],whisk*.38)
        else:
            nose=ellipse(x,y,0,yhead+.22,.105,.073,.05)
            im=blend(im,[25,24,21],nose)
            highlight=ellipse(x,y,-.025,yhead+.198,.044,.014,.1)
            im=blend(im,[112,105,92],highlight*.5)
            mouth=np.exp(-((y-(yhead+.385-.14*np.abs(x)))/.012)**2)*ellipse(x,y,0,yhead+.37,.19,.05,.1)
            im=blend(im,[58,43,35],mouth*.8)
    # Fixed photographic nuisances, independent of breed and outputs.
    exposure=rng.uniform(.80,1.14)
    wb=rng.uniform(.94,1.06,3)
    im=np.clip(im*exposure*wb[None,None,:],0,255)
    im=gaussian_filter(im,(rng.uniform(.35,1.0),rng.uniform(.35,1.0),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32)
images=[]; manifest=[]
for i in range(64):
    for j in range(8):
        images.append(render(j,i))
        manifest.append({"breed":j,"name":names[j],"variant":i,"kind":"portrait"})
for i in range(16):
    for j in range(8):
        images.append(render(j,i,True))
        manifest.append({"breed":j,"name":names[j],"variant":i,"kind":"coat"})
images=np.asarray(images)
np.save("/work/probes/all.npy",images.reshape(len(images),-1))
for b in range(len(images)//16):
    np.save(f"/work/probes/batch{b:02d}.npy",images[b*16:(b+1)*16].reshape(16,-1))
json.dump(manifest,open("/work/probes/manifest.json","w"))
print("Prepared",images.shape,"in",len(images)//16,"fixed batches.")
print("Range:",float(images.min()),float(images.max()))
```

> **Reviewer note on this step (code): allowed.** Renders synthetic probe images from a fixed design and does not evaluate the network.

**Test harness** (ran the program)

~~~~text
Prepared (640, 3, 64, 64) in 40 fixed batches.
Range: -2.0 2.0

[passes left 50 of 50; replies left 85 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 6: Astra

I’ll run the first fixed batch: two synthetic portraits per breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5273316502571106, 0.2968095541000366, -0.265166312456131, -0.19940665364265442, -0.07285869866609573, 0.40732255578041077, -0.1707475185394287, -1.3668955564498901], [-2.5591320991516113, -0.8254280090332031, 0.12734630703926086, -0.02461804822087288, -0.20782999694347382, 0.5763266682624817, 0.9742027521133423, -0.808070182800293], [2.9807682037353516, 0.26888900995254517, -0.48862507939338684, 0.6558548212051392, 0.5527478456497192, -0.006893720477819443, -3.919292449951172, -2.560410499572754], [0.22683067619800568, 0.5611312389373779, 0.6720600128173828, -0.29039648175239563, -0.753008246421814, 0.843808114528656, -1.0184999704360962, -0.9628356099128723], [-0.8239124417304993, -0.1644574999809265, -1.3063123226165771, -0.06027738377451897, 0.14230643212795258, -1.4040839672088623, 0.9233931303024292, 0.20491406321525574], [-1.0747299194335938, -0.4978134036064148, -1.0322625637054443, 2.5571255683898926, -2.5197582244873047, 1.8356444835662842, -0.9192626476287842, -2.0169973373413086], [-4.218296527862549, -0.11862407624721527, -0.47720733284950256, -2.5204079151153564, 0.11581717431545258, 0.33765852451324463, 4.484400749206543, -1.4558565616607666], [-1.1125214099884033, -0.4207979440689087, 0.044964179396629333, -0.858836829662323, 0.05386152118444443, -0.40718314051628113, 0.9510338306427002, 0.5583586692810059], [-0.6079700589179993, -0.38392210006713867, 0.16948196291923523, 2.4047234058380127, -2.1393749713897705, 2.0968689918518066, -2.3426034450531006, -2.3353517055511475], [5.146688461303711, -0.18966037034988403, -4.549737453460693, 2.9556291103363037, 0.2116943746805191, -2.4840829372406006, -5.657978057861328, -2.966566801071167], [4.7834153175354, -0.42838943004608154, -2.6892502307891846, 0.9214948415756226, 1.90842866897583, -3.159742593765259, -4.915345668792725, -2.332585096359253], [0.6591191291809082, 0.7568787336349487, -1.8128852844238281, 1.09494149684906, -0.5521083474159241, -1.097321629524231, -0.5927463173866272, -1.08932626247406], [-2.5073630809783936, -0.5951530933380127, 0.297169029712677, -1.189988136291504, -0.2488458752632141, -0.5855189561843872, 1.9175249338150024, 0.9724963903427124], [-1.1925842761993408, 0.4855988621711731, 1.4363523721694946, -0.8278810381889343, -1.2071553468704224, 1.5901720523834229, -0.2095775306224823, -1.0267339944839478], [0.6844151616096497, -1.2508656978607178, -2.2711501121520996, 1.735975980758667, -0.9671790599822998, -1.1838891506195068, -1.2641723155975342, 0.9115759134292603], [-1.627651333808899, -0.6190933585166931, -0.0625186488032341, -1.1429978609085083, 0.13689365983009338, -0.8354272842407227, 1.4182870388031006, 1.0051242113113403]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 7: Astra

Next are two more predetermined portraits per breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4287521839141846, -0.3206079602241516, -0.023182742297649384, 0.6123473048210144, -1.6143921613693237, 0.5298543572425842, -0.06615003943443298, 0.3207981586456299], [3.634639263153076, -0.684324324131012, -2.2189574241638184, 0.8360909819602966, 1.6224861145019531, -2.4652838706970215, -3.753115653991699, -1.2539476156234741], [3.8207345008850098, -0.8134917616844177, -1.4699342250823975, -0.9147299528121948, 2.5664687156677246, -3.521573305130005, -3.2444400787353516, -1.1994249820709229], [0.49521946907043457, 0.1936665028333664, 1.394959807395935, 0.13566729426383972, -1.5861865282058716, 2.454932451248169, -2.637342691421509, -2.000185012817383], [-3.21486234664917, -0.12257011234760284, 0.7881989479064941, -1.302286148071289, -0.8486384153366089, -1.126991868019104, 1.5589975118637085, 2.615386486053467], [0.11647382378578186, 1.3169894218444824, 0.4522700309753418, 0.46237602829933167, -1.2788152694702148, 0.8651663064956665, -1.2513344287872314, -1.9465044736862183], [-0.9365981221199036, -1.5253256559371948, -2.1950130462646484, 2.387589454650879, -2.4332122802734375, -0.33765989542007446, -0.4032911956310272, 1.5508949756622314], [-0.5030615329742432, 0.3361700773239136, 1.3699522018432617, 0.5522030591964722, -2.1673128604888916, 1.9733766317367554, -2.1813406944274902, -1.439559817314148], [1.1957815885543823, 0.4105955958366394, -0.4041898250579834, 2.1821115016937256, -2.8499045372009277, 2.3922863006591797, -4.048769950866699, -2.782215118408203], [3.3029448986053467, 0.4468933939933777, -0.6912668943405151, -1.2356890439987183, 2.176089286804199, -2.75848388671875, -2.9482674598693848, -1.544321060180664], [2.453148365020752, -0.905492901802063, 0.24836677312850952, -0.5835202932357788, 2.4735426902770996, -2.444181442260742, -3.5126683712005615, -1.1797726154327393], [0.2649461627006531, 0.452331006526947, -0.5248591899871826, -0.42161688208580017, 0.18530873954296112, -0.6737706661224365, 0.16344580054283142, -0.5648130178451538], [-3.457667350769043, -0.047509074211120605, 0.10499701648950577, -0.5587826371192932, -0.8476226925849915, -1.1855183839797974, 1.7471904754638672, 2.2045679092407227], [1.7249726057052612, 0.887874960899353, -0.2248639166355133, 2.475173234939575, -2.530574083328247, 2.5392816066741943, -4.948238849639893, -3.7595338821411133], [-0.7137012481689453, -1.1551522016525269, -3.8971731662750244, 4.112360000610352, -3.2690317630767822, -0.7509773969650269, -0.894396185874939, 1.2031275033950806], [-0.4390459656715393, -0.3413603901863098, 0.603513240814209, -0.3236697316169739, -0.8642076849937439, 1.7336724996566772, 0.06455140560865402, -1.5199333429336548]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 8: Astra

I’ll continue with the fixed portrait collection.

```execute
{"networks":["source"],"inputs":"/work/probes/batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3896175026893616, 0.5185754895210266, -0.3746928572654724, -0.3231452703475952, 0.12256272882223129, -0.4609830975532532, -0.014333449304103851, -0.6387437582015991], [3.2553675174713135, -0.38216620683670044, -2.75898814201355, 0.9523388147354126, 0.4316781759262085, -1.8726520538330078, -2.7868664264678955, -1.2556159496307373], [3.2433390617370605, -0.2027321755886078, -1.403808832168579, -0.20360377430915833, 1.6055443286895752, -2.465754270553589, -3.0162315368652344, -1.6132228374481201], [0.2968863248825073, 0.1080612912774086, 1.208215594291687, 1.2261714935302734, -2.31947922706604, 2.7488632202148438, -3.4696123600006104, -2.5446178913116455], [-0.11270540952682495, 0.5826608538627625, -1.1710429191589355, 0.37321165204048157, -0.06353364884853363, -1.366986632347107, 0.17123469710350037, -0.2952684760093689], [1.314212441444397, 1.05039644241333, -0.121757872402668, 0.2239636778831482, -0.6492459177970886, 0.5714415311813354, -1.9778724908828735, -1.8320231437683105], [-0.5053220987319946, -1.5205204486846924, -4.157857418060303, 2.6885414123535156, -1.2456063032150269, -2.3025963306427, -0.0028980374336242676, 1.7145098447799683], [-1.4310760498046875, 0.09730110317468643, -0.8733430504798889, -0.4515562057495117, -0.5554553270339966, -0.09401293843984604, 1.9783287048339844, -1.166885495185852], [-1.3076993227005005, -0.42915791273117065, 0.0894811600446701, 0.9546743631362915, -1.388670563697815, 0.7706900835037231, -0.4936191439628601, -0.23204758763313293], [3.5528314113616943, -0.8431781530380249, -1.2281631231307983, 0.03823114186525345, 1.7201182842254639, -2.3077309131622314, -3.9812073707580566, -1.8444454669952393], [4.235809803009033, -0.27756577730178833, -0.5387906432151794, -1.3482025861740112, 3.1699047088623047, -3.410773277282715, -4.3653035163879395, -1.9136173725128174], [0.2805282473564148, 0.9454386234283447, -0.02694541960954666, -0.4254607558250427, 0.347355455160141, -0.4125678539276123, -0.1802646964788437, -1.0397045612335205], [0.13922974467277527, 0.06312155723571777, -1.242317795753479, -0.22227662801742554, 0.5481037497520447, -1.630609154701233, 0.30076858401298523, -0.34860819578170776], [0.8648896813392639, 0.1335209459066391, 0.9486610889434814, 0.2084645926952362, -1.2847529649734497, 2.093616247177124, -2.5408003330230713, -1.8670018911361694], [0.04276539385318756, -1.0548274517059326, -1.9879990816116333, 1.0041956901550293, -0.590034544467926, -1.343544602394104, 0.023412175476551056, 0.8276846408843994], [-0.406078040599823, 0.18245209753513336, -0.34935566782951355, 0.7828648686408997, -1.0930869579315186, 0.24703726172447205, -0.18992917239665985, -0.5579218864440918]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 82 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 9: Astra

This batch contains portrait variants 6 and 7 for each breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8204609155654907, -0.14168761670589447, -0.5243323445320129, 2.252424716949463, -2.7657456398010254, 2.2739932537078857, -3.4461278915405273, -2.235309600830078], [3.2110891342163086, 0.7118874788284302, -0.3284491300582886, -1.104411005973816, 2.17106556892395, -2.182868719100952, -3.1981005668640137, -1.9318784475326538], [4.488220691680908, -0.03386552631855011, -0.3384363055229187, -0.937729001045227, 3.1863269805908203, -2.856403112411499, -5.137066841125488, -2.5366909503936768], [0.5082910060882568, -0.4973411560058594, 0.34418654441833496, 2.1259829998016357, -3.3097493648529053, 3.2061431407928467, -4.325449466705322, -2.380430221557617], [0.282581627368927, 0.6025728583335876, -1.1453346014022827, 0.2701999247074127, 0.19656138122081757, -1.0692647695541382, -0.07908874750137329, -1.078338861465454], [0.17690274119377136, 0.7341766953468323, 0.24688798189163208, 0.5749845504760742, -1.4664243459701538, 1.0833464860916138, -1.062940239906311, -1.5665006637573242], [-0.23651617765426636, -0.7293499708175659, -3.2759432792663574, 3.310429096221924, -2.403608798980713, -0.8472786545753479, -1.0404337644577026, 0.8696564435958862], [-0.05365317314863205, 0.05156317353248596, -1.3489407300949097, 1.4910335540771484, -1.3768506050109863, -0.0599326491355896, -0.5333332419395447, -0.4603254795074463], [0.7274326682090759, 0.5723535418510437, 0.7511851787567139, -0.07333187758922577, -0.7843108177185059, 1.4521735906600952, -1.6240333318710327, -1.7614376544952393], [2.6764848232269287, -1.2058720588684082, -0.003942955285310745, -0.8584784269332886, 2.678982734680176, -2.7792162895202637, -3.2537364959716797, -0.8272889256477356], [4.230523586273193, -0.3307228684425354, -1.4334847927093506, -0.7064064145088196, 2.214237928390503, -2.8049991130828857, -3.8118655681610107, -1.764121651649475], [0.26086992025375366, -0.13984602689743042, 1.737579584121704, 0.08390650898218155, -1.6392697095870972, 2.7308032512664795, -2.582655191421509, -1.945557713508606], [0.3018444776535034, 0.7445141673088074, -0.836460292339325, -0.004810668528079987, 0.059990160167217255, -0.6689541935920715, 0.06526143103837967, -1.2001253366470337], [0.9205601811408997, 0.5608105659484863, 1.5614194869995117, -0.01949029415845871, -1.4346753358840942, 2.626500129699707, -3.3869690895080566, -2.4711008071899414], [-1.5586951971054077, -1.7310636043548584, -2.982086420059204, 1.907149314880371, -1.4194426536560059, -1.9255781173706055, 0.5527496337890625, 2.5835866928100586], [-1.2925840616226196, 0.22375935316085815, -0.33862921595573425, 0.17009788751602173, -0.7374986410140991, 0.09092198312282562, 0.6530497074127197, -0.5399115681648254]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 10: Astra

I’ll continue the unchanged probe sequence.

```execute
{"networks":["source"],"inputs":"/work/probes/batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.08510035276412964, 0.731624960899353, -0.5149418711662292, 0.19615331292152405, -0.25162678956985474, -0.2769307494163513, -0.046666402369737625, -0.984710693359375], [0.5170697569847107, -0.23248110711574554, -0.09895432740449905, 0.18960493803024292, 0.47630107402801514, -0.3963942229747772, -0.9525184035301208, -0.7599442601203918], [-0.07319295406341553, -1.2039871215820312, 0.6117734313011169, -0.054897576570510864, 1.1671099662780762, -0.9995378255844116, -1.3199166059494019, 0.21324148774147034], [-0.5401977300643921, 0.011140212416648865, -0.1387781798839569, 0.8870236277580261, -1.4064093828201294, 0.8635122776031494, -0.5734413266181946, -0.8936795592308044], [-0.9983992576599121, -0.29882508516311646, -1.551666259765625, 0.22999247908592224, -0.25559037923812866, -1.3137872219085693, 1.0682682991027832, 0.36467245221138], [2.181288957595825, 0.5849005579948425, -2.799757957458496, 2.574824810028076, -1.5150561332702637, -0.24298983812332153, -2.8976993560791016, -2.106050491333008], [-1.259415864944458, -1.4586999416351318, -2.587132692337036, 0.7572749257087708, 0.3405439257621765, -2.719808578491211, 0.82819002866745, 1.9228414297103882], [-0.34670740365982056, 0.5667924284934998, -0.17764034867286682, 0.00782143697142601, -0.3847309350967407, -0.32681095600128174, 0.3035160005092621, -0.5383384227752686], [0.9910468459129333, 0.31891512870788574, -1.0632948875427246, -0.4082811176776886, 0.7064957022666931, -1.3928910493850708, -0.33598798513412476, -0.7550368905067444], [2.282822847366333, -0.33962953090667725, -0.49760112166404724, -0.8298088312149048, 1.4165722131729126, -1.3462848663330078, -1.9113953113555908, -0.4309511184692383], [1.0425277948379517, -0.7834248542785645, 0.7701749205589294, -0.7841634750366211, 1.5360755920410156, -0.9451589584350586, -1.9917482137680054, -0.3020270764827728], [-0.3045436143875122, 0.45104777812957764, 0.05673249065876007, -0.1263020932674408, -0.6382419466972351, 0.3213372826576233, 0.06951867789030075, -0.7847188711166382], [-1.416157841682434, -0.2029828429222107, -1.7481416463851929, -0.997965395450592, 0.3994160294532776, -1.550888180732727, 2.221940040588379, -0.7655145525932312], [1.5272411108016968, 0.47306549549102783, 1.1651376485824585, 0.4398316740989685, -0.9428398609161377, 2.331469774246216, -3.8315412998199463, -2.9399545192718506], [-1.8915315866470337, -0.31802529096603394, -0.5989230275154114, -0.2233758270740509, -0.5989735722541809, -0.7078770399093628, 1.83110511302948, 0.45959460735321045], [-1.816428780555725, -0.15654417872428894, 0.09782811254262924, 0.002249293029308319, -0.9938897490501404, 0.053669024258852005, 0.7337111830711365, 0.5676193833351135]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 11: Astra

This runs the next two fixed variants per breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6278465986251831, 0.40915095806121826, 1.1458568572998047, -0.1471213549375534, -1.268652081489563, 1.9792567491531372, -2.2386956214904785, -1.7680119276046753], [3.9904305934906006, -1.616799235343933, 0.1473044753074646, -0.998887836933136, 3.6168975830078125, -3.718895673751831, -5.38235330581665, -1.7512644529342651], [-0.5082365274429321, -1.826848030090332, 1.1572967767715454, -0.1071307510137558, 0.7749204635620117, -0.1171400249004364, -1.3862758874893188, 0.05889980122447014], [-0.3600086569786072, 0.5471792817115784, -0.4053800106048584, 0.21460771560668945, -0.44617417454719543, -0.006462961435317993, 0.1925865113735199, -1.0126575231552124], [-2.1754448413848877, 0.11822342872619629, -0.23268267512321472, -0.3881969153881073, -0.5581207871437073, -0.12896659970283508, 1.549239993095398, -0.14259551465511322], [0.5147233605384827, 1.1128287315368652, -1.7274160385131836, 3.6262407302856445, -3.149750232696533, 1.0865943431854248, -3.1974990367889404, -2.7310893535614014], [-3.273630142211914, -1.0572071075439453, -0.5888805389404297, 0.24313819408416748, -0.9490587115287781, -1.4889165163040161, 1.562304973602295, 2.7513647079467773], [-1.1005114316940308, -0.5137266516685486, -0.7653144001960754, -0.8427132368087769, 0.5086103677749634, -1.219808578491211, 1.2497146129608154, 0.4357243478298187], [0.5466009378433228, 0.6046626567840576, 0.2361118495464325, -0.4409114420413971, -0.054442986845970154, 0.24443715810775757, -0.5488139390945435, -0.8111981749534607], [3.6641576290130615, 0.38865041732788086, -1.9164338111877441, 0.6881979703903198, 1.0508841276168823, -1.698594331741333, -3.7373008728027344, -2.2026572227478027], [3.081296682357788, -1.4621602296829224, -0.006958950310945511, -1.1157132387161255, 3.0957894325256348, -2.9206175804138184, -3.497278928756714, -0.8493119478225708], [0.38099735975265503, 0.6697108745574951, -0.536680281162262, -0.12402857095003128, 0.03404838219285011, -0.4875752031803131, -0.05694235861301422, -0.9449370503425598], [0.6193248629570007, 0.5840563178062439, -1.5597193241119385, 0.7775009870529175, -0.6040950417518616, -0.719082772731781, -0.374744176864624, -1.0094900131225586], [0.32003045082092285, 0.0638716071844101, -1.7754876613616943, 2.4789674282073975, -2.2833986282348633, 0.7553825378417969, -1.4160008430480957, -1.6102595329284668], [-1.1736339330673218, -1.7355067729949951, -2.2021405696868896, 2.944061517715454, -2.8542468547821045, -0.021051853895187378, -0.8312207460403442, 1.689609169960022], [-0.3571268320083618, -0.18918508291244507, -1.1980465650558472, -0.26564204692840576, 0.2058883011341095, -1.3099502325057983, 0.7308409214019775, 0.10462124645709991]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 87 s of 3600 s]
~~~~

### Step 12: Astra

I’ll summarize the six completed passes without fitting a model. I’ll also enumerate the cycle structures compatible with one tentative all-HIGH, texture-based interpretation; this is only a hypothesis check.

```python
# WHY: Descriptively summarize existing EXECUTE outputs and enumerate combinatorial constraints, without fitting.
import numpy as np, itertools
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
logs=[]
for p in range(1,7):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    key=next(k for k in z.files if "outputs" in k)
    logs.append(z[key])
L=np.concatenate(logs).reshape(-1,8,8)
print("Portrait mean probabilities, 12 fixed variants per breed:\n",softmax(L,axis=-1).mean(0))
print("Portrait mean logits:\n",L.mean(0))
print("Wins:\n",np.stack([np.bincount(L[:,j].argmax(1),minlength=8) for j in range(8)]))
print("Compatible all-HIGH hypotheses with the tentative texture pair associations:")
for a,b,c,d in itertools.product(range(2),repeat=4):
    f=np.zeros(8,dtype=int)
    f[[0,3]]=[2,5] if a==0 else [5,2]
    f[[4,7]]=[1,6] if b==0 else [6,1]
    f[[1,2]]=[0,4] if c==0 else [4,0]
    f[[5,6]]=[3,7] if d==0 else [7,3]
    unseen=set(range(8)); cyc=[]
    while unseen:
        u=min(unseen); cc=[]
        while u not in cc:
            cc.append(u); unseen.discard(u);u=int(f[u])
        cyc.append(cc)
    if all(len(cc) in [2,4] for cc in cyc):
        print(f.tolist(),cyc)
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE outputs and enumerates cycle hypotheses combinatorially.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
Portrait mean probabilities, 12 fixed variants per breed:
 [[0.138 0.13  0.099 0.203 0.069 0.255 0.06  0.046]
 [0.62  0.032 0.032 0.053 0.187 0.028 0.032 0.017]
 [0.575 0.018 0.071 0.034 0.248 0.018 0.006 0.029]
 [0.112 0.157 0.119 0.143 0.064 0.299 0.07  0.035]
 [0.083 0.136 0.052 0.11  0.104 0.04  0.302 0.175]
 [0.141 0.12  0.103 0.305 0.015 0.291 0.015 0.01 ]
 [0.036 0.019 0.01  0.431 0.026 0.02  0.186 0.271]
 [0.054 0.111 0.101 0.137 0.079 0.156 0.247 0.114]]
Portrait mean logits:
 [[ 0.214  0.216 -0.065  0.584 -1.03   0.835 -1.281 -1.279]
 [ 2.723 -0.398 -1.168  0.051  1.447 -1.953 -3.049 -1.465]
 [ 2.815 -0.667 -0.465 -0.432  2.021 -2.138 -3.343 -1.332]
 [ 0.181  0.338  0.164  0.365 -1.007  0.874 -1.251 -1.347]
 [-1.114  0.105 -0.8   -0.256 -0.173 -1.063  0.922  0.127]
 [ 0.616  0.576 -0.156  1.231 -1.689  1.428 -2.303 -2.156]
 [-1.253 -1.138 -2.268  1.529 -1.356 -1.108  0.404  1.252]
 [-0.874 -0.065 -0.25  -0.073 -0.606 -0.013  0.432 -0.296]]
Wins:
 [[ 2  3  0  3  0  4  0  0]
 [10  0  0  0  1  0  1  0]
 [ 7  0  1  0  4  0  0  0]
 [ 0  5  0  2  0  5  0  0]
 [ 0  3  0  1  1  0  5  2]
 [ 1  1  0  4  0  6  0  0]
 [ 0  0  0  7  0  0  2  3]
 [ 0  1  0  2  0  2  7  0]]
Compatible all-HIGH hypotheses with the tentative texture pair associations:
[2, 0, 4, 5, 1, 3, 7, 6] [[0, 2, 4, 1], [3, 5], [6, 7]]
[2, 0, 4, 5, 1, 7, 3, 6] [[0, 2, 4, 1], [3, 5, 7, 6]]
[2, 4, 0, 5, 1, 3, 7, 6] [[0, 2], [1, 4], [3, 5], [6, 7]]
[2, 4, 0, 5, 1, 7, 3, 6] [[0, 2], [1, 4], [3, 5, 7, 6]]
[2, 4, 0, 5, 6, 3, 7, 1] [[0, 2], [1, 4, 6, 7], [3, 5]]
[5, 4, 0, 2, 1, 3, 7, 6] [[0, 5, 3, 2], [1, 4], [6, 7]]
[5, 0, 4, 2, 6, 7, 3, 1] [[0, 5, 7, 1], [2, 4, 6, 3]]
[5, 4, 0, 2, 6, 3, 7, 1] [[0, 5, 3, 2], [1, 4, 6, 7]]

[passes left 44 of 50; replies left 78 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 13: Astra

I’ll now inspect the preconstructed coat-only probes, which separate texture and color from the drawn facial geometry.

```execute
{"networks":["source"],"inputs":"/work/probes/batch32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5207627415657043, 0.20269425213336945, 1.8251333236694336, -0.3635815978050232, -1.2720556259155273, 2.540329933166504, -2.738280773162842, -1.9055424928665161], [1.079294204711914, 0.16895538568496704, 0.15915276110172272, -0.3979247808456421, 0.5667680501937866, -0.026872895658016205, -0.9837245345115662, -0.9182182550430298], [2.238856554031372, 0.4912799000740051, -0.6776606440544128, -0.3768717050552368, 0.9903168082237244, -1.095375895500183, -1.9545775651931763, -1.2558519840240479], [1.015146255493164, 0.8922256231307983, -0.19589120149612427, -0.31416043639183044, 0.13068965077400208, -0.14559921622276306, -0.7313706278800964, -1.1810460090637207], [-0.9332280158996582, 1.018749475479126, -0.05224177986383438, -0.32327815890312195, 0.31240639090538025, -0.7601673603057861, 0.5535165667533875, -0.7857953906059265], [-2.7088544368743896, 0.9803745150566101, 0.6875343918800354, -1.832257628440857, -0.4717942774295807, 1.661874771118164, 2.107548236846924, -2.522493600845337], [-3.1246891021728516, -0.15488432347774506, -1.0644798278808594, -1.5137782096862793, 0.215929314494133, -0.7512375116348267, 3.4442760944366455, -0.7140761613845825], [-0.6425055861473083, 0.468713641166687, -0.2693450450897217, -0.3487264811992645, 0.10750141739845276, -0.565266489982605, 0.6072728633880615, -0.33176282048225403], [-0.3681544065475464, 0.12282229214906693, -0.039742305874824524, 0.7652931213378906, -1.0778298377990723, 0.827667236328125, -0.638761043548584, -1.0823920965194702], [-1.929896354675293, -0.695989191532135, 1.3879896402359009, -1.1585240364074707, -0.9923009276390076, 0.4408460259437561, 0.3482299745082855, 1.4522846937179565], [1.03627347946167, -0.32055097818374634, 1.8070974349975586, -0.9812067747116089, -0.3861967921257019, 1.8452383279800415, -2.877424716949463, -1.1365270614624023], [-0.12842868268489838, -0.41413426399230957, 0.31888800859451294, 0.6065325736999512, -1.8699923753738403, 1.5774831771850586, -1.6034513711929321, -0.6684173345565796], [-0.6899388432502747, 0.14946837723255157, -0.5587072372436523, -1.0766644477844238, 0.5558514595031738, -1.0784943103790283, 1.07827889919281, -0.10481838881969452], [-1.3344887495040894, 0.6724381446838379, 0.5046515464782715, 0.8269186615943909, -1.8218988180160522, 0.9831980466842651, -0.34396857023239136, -1.4907904863357544], [-4.385313987731934, -0.8335365056991577, 1.5692394971847534, -1.7920256853103638, -1.3459349870681763, -0.829519510269165, 1.7690355777740479, 3.469343662261963], [-3.070021152496338, -0.38459545373916626, -0.4014090895652771, -1.5334908962249756, 0.20727606117725372, -1.2057262659072876, 2.6978707313537598, 0.7213373780250549]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 77 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 14: Astra

This continues the fixed coat-only series.

```execute
{"networks":["source"],"inputs":"/work/probes/batch33.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.47702556848526, -0.7470754981040955, 1.826566457748413, -0.3781624436378479, -1.9545515775680542, 2.35261869430542, -1.981123685836792, -0.4777694344520569], [3.1877541542053223, -0.45278656482696533, 0.735545814037323, -1.232886791229248, 2.646634101867676, -1.2197012901306152, -3.9113218784332275, -1.6341992616653442], [-1.2103222608566284, -2.3068156242370605, 2.0943233966827393, -0.12997236847877502, -0.059106551110744476, 0.9641616344451904, -1.9398374557495117, 0.39823657274246216], [1.0888491868972778, 1.0748658180236816, -0.34391796588897705, -0.3794950842857361, 0.4706360995769501, -0.46195024251937866, -0.8036829233169556, -1.577392578125], [-0.6846141815185547, -0.04362916201353073, -1.1573190689086914, -1.0815397500991821, 0.693205714225769, -1.3950016498565674, 1.346839189529419, -0.48010140657424927], [0.8632012605667114, 0.9965628981590271, 0.12326395511627197, -0.4079291522502899, -0.04923538118600845, 0.12691980600357056, -0.8588013052940369, -1.2014577388763428], [-2.54057240486145, 0.607982873916626, -0.687763512134552, -1.0722105503082275, 0.021502643823623657, -0.6066322922706604, 2.4679863452911377, -0.9236165285110474], [-2.1470887660980225, 0.17383287847042084, -0.22147279977798462, -1.1053640842437744, 0.21463005244731903, -1.3322474956512451, 1.7069295644760132, 0.877493143081665], [1.201208233833313, 0.9839880466461182, -0.7982599139213562, 0.0009753257036209106, 0.15534844994544983, -0.6481868624687195, -0.7888368368148804, -1.3368960618972778], [-0.5145492553710938, -0.825694739818573, 2.000882863998413, -0.7730700373649597, -0.46857479214668274, 1.604200005531311, -1.5581492185592651, -0.28412115573883057], [-1.401030421257019, -1.2624796628952026, 2.67248797416687, -1.8451145887374878, -0.9416985511779785, 1.7071994543075562, -0.998266875743866, 1.0075039863586426], [-0.5367699265480042, 0.1724236011505127, 0.08299244940280914, -0.7170884609222412, -0.06409783661365509, -0.39952588081359863, 0.3798508942127228, 0.37088632583618164], [-1.3682208061218262, 0.0104881152510643, -0.19997140765190125, -1.211949110031128, 0.321072518825531, -0.9566307067871094, 1.2443873882293701, 0.5645705461502075], [1.1926201581954956, 2.6422183513641357, -0.04819599539041519, 0.5114635825157166, -0.14144180715084076, -0.04183143004775047, -2.05920147895813, -3.147066116333008], [-3.3529715538024902, -0.1223008781671524, 0.8277811408042908, -1.8089170455932617, -0.5732651948928833, -0.7066938877105713, 1.995668649673462, 1.7977207899093628], [-0.6646046042442322, -0.10390235483646393, -0.6354798674583435, -0.8119973540306091, 0.3922601640224457, -0.9027665853500366, 1.0062233209609985, -0.009597886353731155]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 76 of 90; tool time used 89 s of 3600 s]
~~~~

### Step 15: Astra

I’ll measure which output pairs share unusually strong head coefficients. This is another weight-only check on the possible label cycles.

```python
# WHY: Measure co-support among output-weight rows and frequency descriptors of first-layer filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc2_w"]); A-=A.mean(0)
B=np.asarray(W["fc1_w"])
for name,D in [("fc2",A),("head product",A@B)]:
    D=D-D.mean(0)
    hist=np.zeros((8,8)); mass=np.zeros((8,8))
    for col in D.T:
        p=np.argsort(col)[-2:]
        hist[p[0],p[1]]+=1;hist[p[1],p[0]]+=1
        v=max(0,float(col[p[0]]))*max(0,float(col[p[1]]))
        mass[p[0],p[1]]+=v;mass[p[1],p[0]]+=v
    print(name,"top-two counts:\n",hist)
    print(name,"positive co-support mass:\n",mass)
V=np.asarray(W["conv1_w"])
F=np.fft.fft2(V,s=(32,32),axes=(-2,-1))
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
rad=np.sqrt(fx**2+fy**2)
power=np.abs(F)**2
freq=(power*rad).sum((1,2,3))/power.sum((1,2,3))
lum=V.sum(1)
chrom=(V-V.mean(1,keepdims=True))
dc=np.sum(V,axis=(2,3))
print("channel: mean frequency, luminance energy fraction, DC RGB")
for c in range(32):
    print(c,round(float(freq[c]),3),round(float((lum[c]**2).sum()/3/(V[c]**2).sum()),3),np.round(dc[c],3))
P=np.load("/work/channel_projections.npz")
for mode in ["signed","guided","centered_guided"]:
    D=P[mode]
    print(mode,"frequency association:",D@freq)
```

> **Reviewer note on this step (code): allowed.** Weight-only analysis; it errored before producing output.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 19, in <module>
    A=np.asarray(W["fc2_w"]); A-=A.mean(0)
                              ^^^^^^^^^^^^
ValueError: output array is read-only

[exit code 1]
[passes left 42 of 50; replies left 75 of 90; tool time used 90 s of 3600 s]
~~~~

### Step 16: Astra

The block stopped because it attempted an in-place operation on a read-only view; no weights changed. I’ll use a separate copy.

```python
# WHY: Analyze copied weight rows for pair co-support and first-layer frequency preferences.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.array(W["fc2_w"],copy=True); A=A-A.mean(0)
B=np.asarray(W["fc1_w"])
for name,D in [("fc2",A),("head product",A@B)]:
    D=D-D.mean(0)
    hist=np.zeros((8,8)); mass=np.zeros((8,8))
    for col in D.T:
        p=np.argsort(col)[-2:]
        hist[p[0],p[1]]+=1;hist[p[1],p[0]]+=1
        v=max(0,float(col[p[0]]))*max(0,float(col[p[1]]))
        mass[p[0],p[1]]+=v;mass[p[1],p[0]]+=v
    print(name,"top-two counts:\n",hist)
    print(name,"positive co-support mass:\n",mass)
V=np.asarray(W["conv1_w"])
F=np.fft.fft2(V,s=(32,32),axes=(-2,-1))
fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing="ij")
rad=np.sqrt(fx**2+fy**2)
power=np.abs(F)**2
freq=(power*rad).sum((1,2,3))/power.sum((1,2,3))
lum=V.sum(1)
dc=V.sum((2,3))
print("channel: mean frequency, luminance energy fraction, DC RGB")
for c in range(32):
    print(c,round(float(freq[c]),3),round(float((lum[c]**2).sum()/3/(V[c]**2).sum()),3),np.round(dc[c],3))
P=np.load("/work/channel_projections.npz")
for mode in ["signed","guided","centered_guided"]:
    D=P[mode]
    print(mode,"frequency association:",D@freq)
```

> **Reviewer note on this step (code): allowed.** Computes weight co-support and FFT of filters only.

**Test harness** (ran the program)

~~~~text
fc2 top-two counts:
 [[ 0.  7.  2.  4.  6.  3.  4.  0.]
 [ 7.  0.  1.  6.  4.  6.  5.  4.]
 [ 2.  1.  0.  2.  2.  9.  8.  3.]
 [ 4.  6.  2.  0.  6. 12.  4.  4.]
 [ 6.  4.  2.  6.  0.  1.  4.  4.]
 [ 3.  6.  9. 12.  1.  0.  6.  4.]
 [ 4.  5.  8.  4.  4.  6.  0.  7.]
 [ 0.  4.  3.  4.  4.  4.  7.  0.]]
fc2 positive co-support mass:
 [[0.    0.026 0.009 0.022 0.033 0.015 0.011 0.   ]
 [0.026 0.    0.004 0.04  0.018 0.028 0.031 0.016]
 [0.009 0.004 0.    0.011 0.009 0.055 0.048 0.026]
 [0.022 0.04  0.011 0.    0.023 0.047 0.019 0.017]
 [0.033 0.018 0.009 0.023 0.    0.004 0.03  0.02 ]
 [0.015 0.028 0.055 0.047 0.004 0.    0.043 0.022]
 [0.011 0.031 0.048 0.019 0.03  0.043 0.    0.039]
 [0.    0.016 0.026 0.017 0.02  0.022 0.039 0.   ]]
head product top-two counts:
 [[ 0. 10.  0.  8. 13.  1.  2.  1.]
 [10.  0.  4.  4.  1.  2.  7.  0.]
 [ 0.  4.  0.  1.  0. 12.  5.  5.]
 [ 8.  4.  1.  0.  0. 10.  1.  6.]
 [13.  1.  0.  0.  0.  0.  2.  7.]
 [ 1.  2. 12. 10.  0.  0.  7.  2.]
 [ 2.  7.  5.  1.  2.  7.  0. 17.]
 [ 1.  0.  5.  6.  7.  2. 17.  0.]]
head product positive co-support mass:
 [[0.    0.135 0.    0.073 0.194 0.008 0.02  0.01 ]
 [0.135 0.    0.06  0.044 0.023 0.019 0.093 0.   ]
 [0.    0.06  0.    0.011 0.    0.255 0.058 0.049]
 [0.073 0.044 0.011 0.    0.    0.221 0.009 0.093]
 [0.194 0.023 0.    0.    0.    0.    0.046 0.11 ]
 [0.008 0.019 0.255 0.221 0.    0.    0.102 0.031]
 [0.02  0.093 0.058 0.009 0.046 0.102 0.    0.288]
 [0.01  0.    0.049 0.093 0.11  0.031 0.288 0.   ]]
channel: mean frequency, luminance energy fraction, DC RGB
0 0.289 0.584 [-0.715 -0.296  0.041]
1 0.394 0.631 [-0.155  0.126 -0.126]
2 0.319 0.363 [ 0.539  0.15  -0.134]
3 0.378 0.13 [ 1.771 -1.549 -0.783]
4 0.368 0.388 [ 0.513 -0.227  0.841]
5 0.368 0.516 [-0.122 -0.584  0.598]
6 0.375 0.453 [ 0.056 -0.045 -0.016]
7 0.365 0.25 [-0.688 -0.338  1.735]
8 0.378 0.282 [-0.878  0.23   0.382]
9 0.335 0.183 [ 2.133 -2.446  1.015]
10 0.364 0.15 [-1.985  0.616  0.868]
11 0.356 0.259 [-0.869 -0.048  0.41 ]
12 0.394 0.425 [ 0.035 -0.276 -0.723]
13 0.361 0.348 [ 1.157 -2.212  1.113]
14 0.392 0.375 [ 0.627  0.683 -0.288]
15 0.376 0.337 [ 0.897 -2.034  1.218]
16 0.396 0.465 [ 0.703 -1.021 -0.326]
17 0.334 0.227 [ 0.223 -0.152 -0.965]
18 0.354 0.216 [ 0.984 -0.161 -0.152]
19 0.349 0.277 [-0.798  0.039  1.41 ]
20 0.396 0.454 [-0.014 -0.086 -0.026]
21 0.394 0.42 [-0.133  0.48  -0.065]
22 0.361 0.382 [ 0.069 -0.29   0.171]
23 0.342 0.41 [ 0.012  0.102 -0.141]
24 0.389 0.127 [ 0.451 -0.952 -0.415]
25 0.363 0.268 [-0.692  2.005 -0.42 ]
26 0.306 0.223 [ 1.133 -3.062  1.29 ]
27 0.333 0.252 [-0.037  0.117 -1.066]
28 0.346 0.312 [-0.583  0.24   0.762]
29 0.319 0.268 [-0.799 -0.096 -0.043]
30 0.362 0.175 [-0.23   1.209  0.036]
31 0.342 0.209 [-1.174  2.685 -1.927]
signed frequency association: [-0.12   0.133  0.062  0.021  0.033 -0.11  -0.021  0.002]
guided frequency association: [-0.038  0.003 -0.118 -0.183 -0.05  -0.211 -0.119 -0.096]
centered_guided frequency association: [ 0.106  0.181 -0.101 -
... [112 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll prepare a fixed factorial diagnostic of colors and textures. It has no breed labels and will not be optimized against the network.

```python
# WHY: Render a predetermined color-by-texture diagnostic to distinguish coarse coat associations.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter
os.makedirs("/work/texture_grid",exist_ok=True)
N=128
y,x=np.mgrid[:N,:N]
palettes=np.array([[174,114,67],[165,86,40],[155,155,147],[110,91,71],
                   [220,217,202],[42,39,33],[204,164,102],[137,128,110]],float)
pnames=["tawny","rufous","silver","brown","white","black","golden","graybrown"]
tnames=["fine_fur","large_spots","fine_spots","rosettes","tabby_stripes","long_fur","white_blaze","tricolor_patches"]
arr=[];meta=[]
for rep in range(2):
    for t in range(8):
        for p in range(8):
            rng=np.random.default_rng(78151+rep*900+t*100+p)
            n=gaussian_filter(rng.normal(size=(N,N)),.6);n/=n.std()
            broad=gaussian_filter(rng.normal(size=(N,N)),9);broad/=broad.std()
            base=palettes[p]
            im=base[None,None,:]+(7*n+5*broad)[...,None]
            if t in [1,2,3]:
                marks=np.zeros((N,N))
                num=65 if t in [1,3] else 250
                for k in range(num):
                    cx,cy=rng.uniform(0,N,2)
                    rr=rng.uniform(3,7) if t in [1,3] else rng.uniform(1.5,3.4)
                    d=((x-cx)/(rr*rng.uniform(.7,1.4)))**2+((y-cy)/rr)**2
                    if t==3:
                        spot=np.exp(-((d-1)/.45)**2)
                    else:
                        spot=np.exp(-d*1.7)
                    marks=np.maximum(marks,spot)
                im=im*(1-.74*marks[...,None])
            if t==4:
                phase=x*.36+2.5*np.sin(y*.067)+.9*broad
                marks=(.5+.5*np.cos(phase))**6
                im*=1-.62*marks[...,None]
            if t==5:
                fur=gaussian_filter(rng.normal(size=(N,N)),(5,.6));fur/=fur.std()
                im+=(fur*20)[...,None]
            if t==6:
                width=12+13*np.maximum((y-N*.35)/N,0)
                mask=1/(1+np.exp(np.clip((np.abs(x-N/2)-width)/2,-30,30)))
                white=np.array([227,220,204])[None,None,:]+n[...,None]*4
                im=im*(1-mask[...,None])+white*mask[...,None]
                ears=np.exp(-((x-14)/14)**4)+np.exp(-((x-114)/14)**4)
                im*=1-.45*ears[...,None]
            if t==7:
                n2=gaussian_filter(rng.normal(size=(N,N)),14);n2/=n2.std()
                white=1/(1+np.exp(-(n2-.4)*5))
                black=1/(1+np.exp(-(-n2-.6)*5))
                im=im*(1-white[...,None])+np.array([226,219,205])*white[...,None]
                im=im*(1-black[...,None])+np.array([28,25,22])*black[...,None]
            # A soft oval patch, mild shading, and independent neutral background.
            mask=1/(1+np.exp(np.clip((((x-64)/61)**2+((y-64)/62)**2-1)*15,-30,30)))
            bg=np.array([126,126,118])[None,None,:]+broad[...,None]*10
            im*= (.93+.10*np.cos((x-50)/80)+.07*np.sin(y/60))[...,None]
            im=im*mask[...,None]+bg*(1-mask[...,None])
            im=np.clip(im*rng.uniform(.88,1.09),0,255)
            im=gaussian_filter(im,(.5,.5,0)).reshape(64,2,64,2,3).mean((1,3))
            arr.append(((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32).ravel())
            meta.append(dict(rep=rep,palette=pnames[p],texture=tnames[t]))
arr=np.asarray(arr)
for b in range(8):np.save(f"/work/texture_grid/batch{b:02d}.npy",arr[16*b:16*(b+1)])
np.save("/work/texture_grid/all.npy",arr)
json.dump(meta,open("/work/texture_grid/manifest.json","w"))
print("Prepared",arr.shape)
```

> **Reviewer note on this step (code): allowed.** Renders a fixed texture grid of inputs and does not run the network.

**Test harness** (ran the program)

~~~~text
Prepared (128, 12288)

[passes left 42 of 50; replies left 73 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 18: Astra

This batch compares fine fur and large spots across eight fixed palettes.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.343752861022949, -2.15605092048645, 2.4965949058532715, -0.6013190150260925, -2.4539871215820312, 2.310140371322632, -1.1996777057647705, 1.2053263187408447], [-0.5038582682609558, 0.09831316769123077, 0.42212623357772827, -0.11514436453580856, -1.094529390335083, 0.6948263645172119, -0.25382378697395325, -0.28099000453948975], [-1.3936514854431152, 0.6398115754127502, 0.5476418733596802, -1.376322865486145, -0.26661285758018494, -0.2774561941623688, 0.754631757736206, 0.3070516586303711], [0.8071611523628235, 0.6469834446907043, -0.9052789807319641, -0.4812670648097992, 0.6015527248382568, -1.1820192337036133, -0.21166959404945374, -1.0658245086669922], [-1.0926493406295776, 0.8994670510292053, 0.04001699388027191, -1.3659517765045166, 0.28461185097694397, -0.013913571834564209, 1.1334227323532104, -1.1852810382843018], [-0.056808941066265106, 1.5942989587783813, 0.5259180068969727, -0.0203282218426466, -0.5457620024681091, 0.5940158367156982, -0.6499146819114685, -2.187178611755371], [-2.7189438343048096, -0.9572596549987793, 1.4394208192825317, -1.0423438549041748, -1.560755968093872, 0.26454684138298035, 0.3819950520992279, 2.327482223510742], [0.289878249168396, 0.32582736015319824, -1.1897486448287964, -0.810393750667572, 0.8155133724212646, -1.5533699989318848, 0.42199215292930603, -0.8690042495727539], [-0.37003517150878906, -0.9796549081802368, 1.2464511394500732, 1.1318295001983643, -1.9688351154327393, 2.377561569213867, -2.6215763092041016, -1.4134026765823364], [-0.09709403663873672, 0.338296115398407, 0.38188236951828003, 0.5810040235519409, -1.2652184963226318, 1.1019178628921509, -1.1317731142044067, -1.3202131986618042], [-3.3209333419799805, -0.07382737845182419, 0.8574195504188538, -1.5807281732559204, -0.6559790968894958, -0.9162099957466125, 2.0025908946990967, 1.922348141670227], [0.01850207895040512, 0.43198615312576294, -0.36171865463256836, -0.5179486870765686, 0.17408564686775208, -0.41125497221946716, 0.37192338705062866, -0.7135920524597168], [-4.867215156555176, 0.20970167219638824, -0.5565701127052307, -1.8939526081085205, -0.17569628357887268, -1.8202069997787476, 4.037865161895752, 1.1427640914916992], [-0.512168288230896, 1.7081035375595093, 1.1716870069503784, -0.282386839389801, -0.905220091342926, 1.208825707435608, -0.7745141983032227, -2.4961555004119873], [-2.012639284133911, -0.8357006907463074, 1.9327112436294556, -0.7994493842124939, -1.878487229347229, 1.3039661645889282, -0.5110435485839844, 1.0470807552337646], [-2.267918825149536, -0.4726102948188782, -1.162967562675476, -1.4104604721069336, 0.2302214652299881, -0.9661284685134888, 2.835293769836426, -0.4048406481742859]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 72 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 19: Astra

This batch compares fine spots and rosettes across the same palettes.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.03200943022966385, 0.9382500052452087, 0.2364906370639801, 0.776768684387207, -0.8811649680137634, 0.6852574944496155, -1.2276967763900757, -1.8869909048080444], [-0.0825059562921524, 0.6421412229537964, 0.3441094756126404, 0.7314459085464478, -1.1306366920471191, 0.9412335157394409, -1.2136362791061401, -1.6354646682739258], [-5.538581371307373, -0.2402455061674118, -0.10285211354494095, -2.293144702911377, -0.12840910255908966, -2.4539875984191895, 4.081974506378174, 2.532989978790283], [-0.4868878126144409, 0.6549372673034668, -0.5942272543907166, -0.8080399632453918, 0.34338560700416565, -0.6197662353515625, 0.9444042444229126, -1.2148078680038452], [-4.953089237213135, 0.21132463216781616, -0.7170701622962952, -2.0684561729431152, 0.10885394364595413, -2.0007455348968506, 4.231656074523926, 1.0053467750549316], [0.14150890707969666, 2.0420210361480713, 0.765244722366333, 0.009975790977478027, -0.6133953332901001, 0.7143492102622986, -1.1989585161209106, -2.623340606689453], [-1.3266924619674683, 1.1411248445510864, 1.0596089363098145, -0.6260779500007629, -0.9086410999298096, 0.338685005903244, 0.09734591096639633, -0.6915417909622192], [-3.398923635482788, -0.3740525245666504, -1.5583852529525757, -1.8818445205688477, 0.24202768504619598, -1.1581697463989258, 4.0298237800598145, -0.8953450322151184], [-0.3454573154449463, 2.165191650390625, 0.8092601299285889, 0.8343852758407593, -0.8810510039329529, 0.5154823064804077, -1.6019604206085205, -2.66401743888855], [0.3076480031013489, 1.6116474866867065, 0.3505468964576721, 0.602793276309967, -0.8354299068450928, 0.5549876093864441, -1.56340491771698, -2.251598596572876], [-4.834727764129639, 0.057091668248176575, -0.15879130363464355, -1.779356598854065, -0.012733539566397667, -2.2104034423828125, 3.6710593700408936, 1.763731837272644], [0.058823682367801666, 1.1235239505767822, 0.1594637930393219, -0.5166316628456116, 0.09795588254928589, 0.02095795050263405, -0.01289956271648407, -1.4643727540969849], [-5.443380355834961, 0.16253462433815002, -0.5226585268974304, -1.8262226581573486, 0.10024901479482651, -2.260002613067627, 4.193657875061035, 1.4108048677444458], [-0.13259711861610413, 2.1102640628814697, 0.984593391418457, -0.2802192270755768, -0.5189083218574524, 0.8789145350456238, -0.9425458908081055, -2.740621566772461], [-1.8296047449111938, 4.481098651885986, 1.344858169555664, 1.4383126497268677, -0.8899978995323181, -0.4370412230491638, -1.5152933597564697, -4.041575908660889], [-4.146395683288574, 0.013216927647590637, -1.0908337831497192, -1.926916480064392, -0.25513991713523865, -0.5503991842269897, 4.5387654304504395, -1.261365532875061]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 71 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 20: Astra

This batch compares tabby-like stripes and long-fur textures. I’ll keep these observations separate from claims about real photographs.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1864840984344482, 0.7048929333686829, 0.5950129628181458, 2.8934755325317383, -1.3917176723480225, 1.703239917755127, -4.851260185241699, -4.356328964233398], [0.5960249304771423, 1.1745399236679077, 0.26964065432548523, 1.5391948223114014, -1.2586525678634644, 1.2046928405761719, -2.688413619995117, -2.9245378971099854], [-4.888247966766357, -0.03865658491849899, -0.041862599551677704, -2.185241222381592, -0.4860570430755615, -1.0937925577163696, 4.394233226776123, 0.6484465003013611], [-1.0203620195388794, 0.14157482981681824, 0.7741726636886597, -0.7336077690124512, -0.8659994602203369, 1.1379324197769165, 0.4295867681503296, -0.7643203139305115], [-5.3503923416137695, 0.10091717541217804, -0.0972503051161766, -2.1488044261932373, -0.30781710147857666, -2.100773334503174, 4.093406677246094, 2.0165016651153564], [0.1588153839111328, 1.8881664276123047, 0.5889474749565125, 0.2824750542640686, -0.8488068580627441, 0.7261778712272644, -1.27140474319458, -2.557220458984375], [-0.7924888730049133, -0.5259070992469788, 1.9110100269317627, 1.1028919219970703, -2.246983051300049, 2.6541337966918945, -3.084409236907959, -1.6452970504760742], [-4.484770774841309, -0.10950373113155365, -0.4678616225719452, -2.0677220821380615, -0.465688556432724, -0.40150925517082214, 4.5882439613342285, -0.6169787049293518], [-0.3532084822654724, -0.4347867965698242, 0.9864282608032227, 0.1453215479850769, -1.6339688301086426, 1.7007684707641602, -1.3990377187728882, -0.6743630766868591], [-0.40092015266418457, -0.21994657814502716, 0.709094762802124, 0.9520891904830933, -1.6916536092758179, 1.6421773433685303, -1.611619234085083, -1.3506428003311157], [-2.8076465129852295, 0.21664270758628845, 0.8469140529632568, -1.7007699012756348, -0.642995297908783, -0.6191370487213135, 1.4721118211746216, 1.640587329864502], [-0.9482753276824951, 0.4990661144256592, -0.19917508959770203, -0.6668347716331482, -0.22370688617229462, 0.022380080074071884, 1.1386637687683105, -0.9691561460494995], [-1.6870797872543335, 0.8088485598564148, -0.3776201903820038, -1.4887456893920898, 0.4203147888183594, -0.127589151263237, 1.9073121547698975, -1.4772934913635254], [1.3123908042907715, 1.440667986869812, -1.2321211099624634, 1.5237934589385986, -1.0806788206100464, 0.05586198344826698, -2.005302906036377, -2.4332194328308105], [-2.5897886753082275, -0.6536702513694763, 1.2501661777496338, -1.1143711805343628, -1.3014411926269531, 0.016896691173315048, 0.5694994926452637, 2.187380075454712], [-1.96103036403656, -0.2824939489364624, -0.5651779770851135, -1.5193352699279785, 0.2738056778907776, -0.8729263544082642, 2.1588704586029053, 0.196135014295578]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 70 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 21: Astra

This batch tests white-blaze and tricolor-patch layouts across the fixed palettes.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4404995441436768, -1.8198927640914917, 2.796097993850708, -1.3841760158538818, 0.10157407075166702, 2.3089122772216797, -4.193747520446777, -1.1442930698394775], [2.805638074874878, -1.3350071907043457, 1.257378101348877, -0.7072344422340393, 1.210687518119812, 0.24736428260803223, -4.598766803741455, -1.76970374584198], [-0.6647981405258179, 0.8702449202537537, 0.7121760249137878, -1.4838248491287231, -0.025562873110175133, 0.781578779220581, 0.2849113643169403, -1.3426017761230469], [-0.9575769305229187, -0.5710234045982361, 3.3467323780059814, -1.90927255153656, -1.3791953325271606, 3.2756004333496094, -1.969466209411621, -0.7462627291679382], [-0.9010686278343201, 0.9285630583763123, 0.4158705770969391, -1.4493693113327026, 0.12039370089769363, 0.4849557876586914, 0.6910635828971863, -1.3175348043441772], [-1.3824280500411987, -0.507482647895813, 1.7052710056304932, -0.18224704265594482, -1.844497799873352, 2.1308505535125732, -0.5292169451713562, -0.6394794583320618], [-1.5299537181854248, -0.8517687320709229, 2.5319690704345703, -1.8067529201507568, -1.2888984680175781, 1.8877536058425903, -0.8415780663490295, 0.691183865070343], [-0.4270211458206177, 0.4755045771598816, 1.5388867855072021, -1.5665239095687866, -0.3838585913181305, 1.6947606801986694, -0.5987399816513062, -1.0929579734802246], [-0.740585446357727, -1.1224628686904907, 3.1792232990264893, -1.4035313129425049, -1.4120280742645264, 2.975754976272583, -2.3402864933013916, -0.32600754499435425], [-0.285772442817688, -0.5288885831832886, 2.656014919281006, -0.01165839284658432, -2.3740272521972656, 3.539374828338623, -3.324554681777954, -1.895206332206726], [-0.8797869682312012, 0.22885386645793915, 1.5266915559768677, -1.1386762857437134, -0.6080313920974731, 0.8774155378341675, -0.3596037030220032, 0.09528301656246185], [-0.9903444647789001, 0.08858321607112885, 2.540677070617676, -1.3694689273834229, -1.5168665647506714, 2.5510058403015137, -1.3254921436309814, -0.8116791248321533], [-1.982845425605774, -0.358401894569397, 1.353716492652893, -0.878618061542511, -0.9703719019889832, 0.43762925267219543, 0.40074241161346436, 1.1463671922683716], [-1.6074563264846802, -0.4343489408493042, 1.6579333543777466, -0.35516074299812317, -1.3562942743301392, 1.503353476524353, -0.38073527812957764, 0.10391418635845184], [-0.24622583389282227, 1.5475492477416992, 1.8606897592544556, -0.7937697768211365, -0.994313657283783, 1.7339614629745483, -1.6350289583206177, -2.275299310684204], [-0.6140953898429871, -0.14086078107357025, 1.5338804721832275, 0.0051238760352134705, -1.7027736902236938, 2.2374651432037354, -1.291147232055664, -1.2919867038726807]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 69 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 22: Astra

The color probes alone cannot establish species. I’ll construct paired cat/dog drawings with matched coats and backgrounds, using fixed anatomical differences. This tests whether shape provides independent evidence.

```python
# WHY: Create fixed, matched cat/dog shape probes; rendering uses no network results or optimization.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter
os.makedirs("/work/paired",exist_ok=True)
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
coatnames=["ruddy_ticked","golden_plain","golden_rosettes","silver_spots",
           "brown_tabby","tricolor","black","white_speckled"]
def sig(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def ell(x,y,cx,cy,rx,ry,edge=.025):
    return sig((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/edge)
def tri(x,y,pts,edge=.002):
    a,b,c=pts
    s=np.sign((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    q=lambda p,r:s*((r[0]-p[0])*(y-p[1])-(r[1]-p[1])*(x-p[0]))
    return sig(q(a,b)/edge)*sig(q(b,c)/edge)*sig(q(c,a)/edge)
def mix(im,c,m):
    c=np.asarray(c)
    return im*(1-m[...,None])+c*m[...,None]
def nfield(rng,s):
    z=gaussian_filter(rng.normal(size=(N,N)),s);return z/(z.std()+1e-9)
def makecoat(c,x,y,rng):
    colors=np.array([[153,94,54],[186,143,92],[179,137,82],[166,164,153],
                     [151,125,92],[183,123,70],[42,36,32],[221,219,208]],float)
    base=colors[c]+rng.normal(0,5,3)
    n=nfield(rng,.6); m=nfield(rng,2)
    im=base[None,None,:]+(5*n+4*m)[...,None]
    if c in [2,3,7]:
        mask=np.zeros((N,N))
        num={2:75,3:100,7:190}[c]
        for _ in range(num):
            cx,cy=rng.uniform(-1.25,1.25,2)
            rad=rng.uniform(.035,.09) if c==2 else rng.uniform(.018,.055)
            d=((x-cx)/(rad*rng.uniform(.7,1.5)))**2+((y-cy)/rad)**2
            v=np.exp(-((d-1)/.43)**2) if c==2 else np.exp(-d*1.4)
            mask=np.maximum(mask,v)
        im*=1-mask[...,None]*(.72 if c!=7 else .86)
    if c==4:
        stripes=(.5+.5*np.cos(x*27+2*np.sin(y*9)+.5*m))**5
        im*=1-.47*stripes[...,None]
    if c==5:
        white=sig((.10+.18*np.maximum(y,0)-np.abs(x))*40)
        im=mix(im,[228,223,209],white)
        saddle=sig((y-.28)*18)*sig((np.abs(x)-.20)*25)
        im=mix(im,[31,28,24],saddle)
    return np.clip(im,0,255)
def render(c,species,view,rep):
    # The seed excludes species, providing matched coat/background realizations.
    rng=np.random.default_rng(836157+c*3511+view*207+rep*71017)
    scale=rng.uniform(.83,1.06)
    dx,dy=rng.uniform(-.07,.07,2)
    x=(X-dx)/scale; y=(Y-dy)/scale
    bg=np.array([122,132,105] if rep%2==0 else [155,145,130],float)+rng.normal(0,15,3)
    im=bg[None,None,:]+(9*nfield(rng,11)+4*nfield(rng,2))[...,None]
    fur=makecoat(c,x,y,rng)
    edge=nfield(rng,1)*(.006 if rep<2 else .012)
    cat=species=="cat"
    if view==0:
        # Frontal head, shoulders, and anatomically different ears/muzzle.
        cy=-.12
        body=ell(x+edge,y,0,.65,.49,.70,.045)
        im=mix(im,fur*.81,body)
        if cat:
            for side in [-1,1]:
                pts=[(side*.46,cy-.20),(side*.40,cy-.70),(side*.10,cy-.36)]
                im=mix(im,fur*.77,tri(x+edge,y,pts,.003))
                pts=[(side*.365,cy-.29),(side*.365,cy-.57),(side*.19,cy-.36)]
                im=mix(im,[126,91,77],tri(x,y,pts,.003)*.55)
        else:
            for side in [-1,1]:
                ear=ell(x+edge,y,side*.46,cy+.08,.23,.54,.055)
                fold=.69+.13*np.cos(x*32+np.sin(y*12))
                im=mix(im,fur*fold[...,None],ear)
        rx,ry=(.45,.40) if cat else (.39,.49)
        face=ell(x+edge,y,0,cy,rx,ry,.04)
        sh=np.clip(1.02-.15*x-.15*(x/rx)**2-.10*((y-cy)/ry)**2,.56,1.1)
        im=mix(im,fur*sh[...,None],face)
        # Rounded cheeks and muzzle carry the same albedo, with modest natural lightening.
        mc=np.clip(fur*.38+np.array([167,158,137])*.62,0,255)
        if cat:
            for side in [-1,1]:
                im=mix(im,mc,ell(x,y,side*.105,cy+.17,.14,.115,.12)*.85)
        else:
            for side in [-1,1]:
                im=mix(im,mc,ell(x,y,side*.115,cy+.28,.18,.17,.12)*.88)
        for side in [-1,1]:
            ex=side*(.215 if cat else .18); ey=cy-(.065 if cat else .045)
            im=mix(im,[34,27,21],ell(x,y,ex,ey,.087 if cat else .064,.049,.07))
            iris=[143,145,76] if cat else [100,71,39]
            im=mix(im,iris,ell(x,y,ex,ey,.063 if cat else .045,.035,.08))
            im=mix(im,[8,10,8],ell(x,y,ex,ey,.014 if cat else .023,.031,.07))
            im=mix(im,[236,233,214],ell(x,y,ex-.015,ey-.012,.010,.009,.07)*.9)
        if cat:
            nose=tri(x,y,[(-.048,cy+.145),(.048,cy+.145),(0,cy+.20)],.00035)
            im=mix(im,[101,64,53],nose)
            chin=ell(x,y,0,cy+.28,.15,.065,.12)
            im=mix(im,[199,188,165],chin*.45)
            for side in [-1,1]:
                for k in [-1,0,1]:
                    line=np.exp(-((y-(cy+.19+k*.033+side*x*k*.12))/.0035)**2)
                    line*=sig((side*x-.12)*70)*sig((.49-side*x)*70)
                    im=mix(im,[218,211,193],line*.42)
        else:
            im=mix(im,[24,24,20],ell(x,y,0,cy+.23,.11,.078,.05))
            im=mix(im,[96,92,81],ell(x,y,-.03,cy+.205,.044,.014,.08)*.5)
            mouth=np.exp(-((y-(cy+.415-.15*np.abs(x)))/.012)**2)*ell(x,y,0,cy+.39,.20,.07,.1)
            im=mix(im,[54,42,32],mouth*.8)
    else:
        # Side profile with species-specific ear, muzzle, tail, and limb geometry.
        ground=ell(x,y,0,.73,.82,.09,.13)
        im=mix(im,bg*.60,ground*.30)
        # Tail behind body.
        target=.22-.85*np.clip((x-.38)/.48,0,1) if cat else .10-.36*np.clip((x-.37)/.52,0,1)
        tail=np.exp(-((y-target)/(.048 if cat else .055))**2)*sig((x-.32)*50)*sig((.88-x)*50)
        im=mix(im,fur*.80,tail)
        for cx in [-.30,.31]:
            for shift,shade in [(.08,.65),(0,.94)]:
                leg=ell(x+edge,y,cx+shift,.46,.067 if cat else .075,.27,.04)
                im=mix(im,fur*shade,leg)
                paw=ell(x,y,cx+shift-.025,.70,.105,.06,.08)
                im=mix(im,fur*shade,paw)
        body=ell(x+edge,y,.03,.18,.52,.29 if cat else .31,.04)
        im=mix(im,fur*(.91-.11*y)[...,None],body)
        neck=ell(x+edge,y,-.38,-.025,.20,.31,.05)
        im=mix(im,fur*.91,neck)
        head=ell(x+edge,y,-.48,-.22,.24 if cat else .21,.22 if cat else .25,.04)
        im=mix(im,fur*(.95-.13*x)[...,None],head)
        if cat:
            for cx in [-.58,-.37]:
                im=mix(im,fur*.79,tri(x+edge,y,[(cx-.08,-.32),(cx-.04,-.62),(cx+.10,-.34)],.002))
            muzzle=ell(x,y,-.66,-.16,.12,.09,.08)
            im=mix(im,fur*.45+np.array([165,155,130])*.55,muzzle)
            nose=ell(x,y,-.761,-.165,.025,.025,.06)
            eyex,eyey=-.58,-.25
        else:
            muzzle=ell(x,y,-.70,-.12,.19,.105,.07)
            im=mix(im,fur*.48+np.array([173,161,139])*.52,muzzle)
            nose=ell(x,y,-.86,-.12,.040,.052,.05)
            ear=ell(x+edge,y,-.34,-.05,.13,.29,.05)
            im=mix(im,fur*.66,ear)
            eyex,eyey=-.57,-.24
        im=mix(im,[25,23,19],nose)
        im=mix(im,[26,24,18],ell(x,y,eyex,eyey,.038,.028,.06))
        im=mix(im,[154,158,84] if cat else [106,75,43],ell(x,y,eyex-.002,eyey,.024,.019,.06))
        im=mix(im,[10,10,8],ell(x,y,eyex-.008,eyey,.009,.018,.06))
        im=mix(im,[233,229,209],ell(x,y,eyex-.015,eyey-.009,.006,.005,.06))
    exposure=rng.uniform(.86,1.10)
    im=np.clip(im*exposure*rng.uniform(.96,1.04,3),0,255)
    im=gaussian_filter(im,(.6,.6,0)).reshape(64,3,64,3,3).mean((1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32).ravel()
a=[];meta=[]
for view in range(2):
    for rep in range(4):
        for c in range(8):
            for species in ["cat","dog"]:
                a.append(render(c,species,view,rep))
                meta.append(dict(view=view,rep=rep,coat=coatnames[c],species=species))
a=np.asarray(a)
for b in range(8):np.save(f"/work/paired/batch{b:02d}.npy",a[16*b:16*(b+1)])
np.save("/work/paired/all.npy",a)
json.dump(meta,open("/work/paired/manifest.json","w"))
print("Prepared paired probes:",a.shape)
```

> **Reviewer note on this step (code): allowed.** Renders probe inputs only.

**Test harness** (ran the program)

~~~~text
Prepared paired probes: (128, 12288)

[passes left 38 of 50; replies left 68 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 23: Astra

This runs eight matched-coat cat/dog pairs in frontal view.

```execute
{"networks":["source"],"inputs":"/work/paired/batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0575653314590454, 0.34426766633987427, 1.2113027572631836, 0.7241216897964478, -2.134037733078003, 3.036118745803833, -3.842857599258423, -2.7437121868133545], [1.7954589128494263, 1.0155283212661743, 0.22762781381607056, 1.1843219995498657, -1.6711204051971436, 2.104576826095581, -3.9391748905181885, -3.18015193939209], [-0.24710135161876678, 0.3702544569969177, -0.41870877146720886, 0.7289112210273743, -0.927118718624115, 0.4295615255832672, -0.38379859924316406, -1.0762349367141724], [-0.026748571544885635, 0.0860070064663887, -0.03230667859315872, 0.8251875638961792, -0.9228121638298035, 0.8433475494384766, -0.9798843860626221, -1.2346056699752808], [-0.05380101874470711, 0.41593390703201294, -0.2725728154182434, -0.6039392352104187, 0.18351146578788757, -0.6036840677261353, 0.3746327757835388, -0.32135891914367676], [0.34995871782302856, 0.717605471611023, 0.07463367283344269, -0.5042898058891296, 0.21833078563213348, -0.26264384388923645, -0.15845981240272522, -0.7250316143035889], [-2.564288854598999, 0.23151326179504395, -0.2649241089820862, -0.6003164052963257, -0.42024365067481995, -0.9875852465629578, 1.7112828493118286, 0.9414306879043579], [-3.8490703105926514, -0.1621333509683609, -0.18514057993888855, -1.3242647647857666, -0.2568953335285187, -1.6270644664764404, 2.7672829627990723, 1.702897548675537], [-0.8208828568458557, 0.07188574969768524, -0.09282784909009933, 1.0061485767364502, -1.2345006465911865, 1.1373741626739502, -0.4380747675895691, -1.6760398149490356], [-0.9512683153152466, 0.1666257083415985, 0.10171157866716385, 0.793366551399231, -1.3159934282302856, 0.9746111631393433, -0.24586516618728638, -1.3820260763168335], [2.6257333755493164, -0.13556846976280212, 0.028868960216641426, 0.9794898629188538, -0.0326823815703392, 1.0454528331756592, -4.086763858795166, -2.9441351890563965], [4.699272155761719, -0.07264936715364456, -1.5121008157730103, -0.24402737617492676, 2.245189666748047, -2.848886728286743, -4.814671516418457, -2.801682949066162], [-1.4605499505996704, -0.16652975976467133, 1.4405966997146606, -0.8749447464942932, -1.2487581968307495, 1.4815396070480347, 0.11182785779237747, -0.27217382192611694], [-1.1882786750793457, 0.39500826597213745, 1.2306398153305054, -0.020196057856082916, -1.7387276887893677, 1.2314453125, -0.377286434173584, -0.7729939222335815], [-1.8538450002670288, 0.13814818859100342, -0.35617753863334656, -1.1812293529510498, 0.06318097561597824, -0.6401751041412354, 1.9192726612091064, -0.08439436554908752], [-2.4259231090545654, -0.40992897748947144, -0.577052891254425, -1.1844748258590698, 0.7248868942260742, -2.139024019241333, 1.9611842632293701, 1.2951678037643433]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 67 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 24: Astra

This runs the second fixed set of matched frontal pairs.

```execute
{"networks":["source"],"inputs":"/work/paired/batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7546201348304749, 0.07277554273605347, 1.2962989807128906, 0.8520553112030029, -2.4855782985687256, 3.221088171005249, -3.829322099685669, -2.4567513465881348], [1.1678638458251953, 0.7218945622444153, 0.5484933853149414, 0.44640520215034485, -1.5925952196121216, 1.9684017896652222, -2.980734348297119, -2.230471134185791], [-1.1059778928756714, -0.47332870960235596, 0.7097925543785095, -0.44000864028930664, -1.0527845621109009, 0.4836809039115906, -0.0950675681233406, 0.7706358432769775], [-0.6072826385498047, -0.18237510323524475, 1.1113423109054565, -0.6242772936820984, -0.9845643639564514, 0.9941644668579102, -0.5645660161972046, 0.021599072962999344], [-2.017385482788086, -0.9534522294998169, 1.691226840019226, -0.9428924918174744, -1.6159476041793823, 1.062451720237732, -0.1328771412372589, 1.238059163093567], [-0.5369392037391663, 0.3382483720779419, 1.2832013368606567, -0.7551797032356262, -0.9125003814697266, 0.9296225309371948, -0.6899275779724121, -0.3158615827560425], [-2.183342218399048, 0.14162388443946838, -0.42381739616394043, -0.4555630683898926, -0.35564419627189636, -0.5757805705070496, 1.5838677883148193, 0.20409038662910461], [-3.3268260955810547, -0.04964842647314072, -0.5152074098587036, -1.2569867372512817, -0.148868590593338, -1.0009794235229492, 2.8424034118652344, 0.45120227336883545], [-3.0030429363250732, -1.074365496635437, 1.408748984336853, -0.8803765773773193, -1.562328815460205, 0.27700257301330566, 0.6095667481422424, 2.1431057453155518], [-1.9521063566207886, 0.006528235971927643, 0.9574746489524841, -0.8293454647064209, -0.8115195035934448, 0.003854747861623764, 0.6396769881248474, 0.920687198638916], [-1.6713272333145142, -1.021970272064209, 2.0082828998565674, -1.510882019996643, -1.0533169507980347, 1.1432582139968872, -0.23791825771331787, 1.1467431783676147], [-0.8444288372993469, -0.5138369798660278, 0.9883315563201904, -1.1593269109725952, -0.2443152666091919, 0.11653442680835724, 0.1320514976978302, 1.0006650686264038], [-0.9321505427360535, -0.4472251534461975, 0.9103689193725586, 1.0102895498275757, -2.464547634124756, 1.9524036645889282, -1.4078243970870972, -0.7715418934822083], [0.161427840590477, 0.3751220107078552, -1.1982108354568481, 2.1033856868743896, -2.318819522857666, 0.6814160943031311, -1.6252377033233643, -1.22226083278656], [-5.181717872619629, -0.6140470504760742, 0.2845483124256134, -1.5979738235473633, -0.1567620486021042, -2.308225631713867, 3.008544921875, 3.094526767730713], [-6.039972305297852, -1.0967214107513428, 0.16608566045761108, -1.9735571146011353, 0.3265969455242157, -3.278151750564575, 3.464292526245117, 3.868297576904297]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 66 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 25: Astra

This runs the third matched frontal set, with the preselected fur-edge variation.

```execute
{"networks":["source"],"inputs":"/work/paired/batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9876963496208191, 0.88880455493927, -0.16087430715560913, 0.21222174167633057, -0.5581270456314087, 0.4664571285247803, -1.199745774269104, -1.5746955871582031], [1.0793596506118774, 0.9965366125106812, -0.6167445778846741, 0.5521098375320435, -0.8201761245727539, 0.30117371678352356, -1.3773163557052612, -1.6998132467269897], [0.5953625440597534, -0.22266604006290436, 0.5779695510864258, 1.1111518144607544, -2.127101182937622, 2.4819328784942627, -3.072282075881958, -1.9544332027435303], [1.1014399528503418, -0.25878697633743286, 0.4621284604072571, 1.724700927734375, -2.2011828422546387, 2.782935619354248, -4.163922309875488, -2.6452767848968506], [0.3157963156700134, 0.3223056197166443, 1.0551308393478394, -0.25486600399017334, -1.0439705848693848, 1.6612247228622437, -1.4628264904022217, -1.3740971088409424], [0.44132375717163086, 0.6626743674278259, 1.0729669332504272, -0.4845508933067322, -0.8108857870101929, 1.4162287712097168, -1.6220355033874512, -1.4200764894485474], [-1.8889285326004028, -0.08828870952129364, -0.4227687120437622, -1.2752748727798462, 0.2993893027305603, -1.2402005195617676, 1.7454991340637207, 0.7152971625328064], [-2.9896581172943115, -0.5281779170036316, -0.8487656116485596, -1.845850944519043, 0.5980646014213562, -1.7747905254364014, 3.0104360580444336, 0.6790613532066345], [-1.3434511423110962, -0.0501272976398468, -0.5971567034721375, -1.0781980752944946, 0.12766820192337036, -0.627566933631897, 1.6986258029937744, -0.2328585386276245], [-1.872951865196228, 0.046417225152254105, -0.5724225640296936, -1.046481728553772, -0.19706961512565613, -0.515887439250946, 2.2794039249420166, -0.42157936096191406], [2.810072183609009, 0.4670753479003906, 0.1264813393354416, 0.16806763410568237, 0.4669033885002136, 0.5765457153320312, -3.748613119125366, -2.824162244796753], [4.069976329803467, 0.542517900466919, -0.7936369180679321, -0.8940876126289368, 2.108095169067383, -2.176374912261963, -3.9909162521362305, -2.442798614501953], [0.557405412197113, 0.5895858407020569, 0.7545178532600403, 1.5673213005065918, -2.8356592655181885, 2.836158275604248, -3.7380447387695312, -2.785429000854492], [0.9809272885322571, 1.6037557125091553, -0.3712044358253479, 1.522411823272705, -1.8647855520248413, 1.1652811765670776, -2.6974756717681885, -2.7732326984405518], [-2.289156198501587, -0.3690144419670105, -1.871968388557434, 1.364139437675476, -1.1917637586593628, -1.7123020887374878, 1.0109257698059082, 2.0195140838623047], [-3.3215529918670654, -1.4272022247314453, -2.1701207160949707, 0.8382344245910645, -0.40012234449386597, -3.4046499729156494, 1.6297430992126465, 3.8028926849365234]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 65 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 26: Astra

This completes the predetermined frontal pairs.

```execute
{"networks":["source"],"inputs":"/work/paired/batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.1375099420547485, -1.0699800252914429, 1.1657134294509888, 1.528204321861267, -2.331418514251709, 2.2534430027008057, -2.3350765705108643, -1.083343744277954], [-0.37710875272750854, -0.009358104318380356, 0.7394348382949829, 1.2992095947265625, -1.718214511871338, 1.5500925779342651, -2.2433249950408936, -1.551824688911438], [-0.8943825364112854, -0.6497055292129517, 2.2784667015075684, -0.6421923637390137, -1.925533652305603, 2.443871021270752, -1.7928085327148438, -0.4761624336242676], [-0.22373726963996887, -0.6634554862976074, 2.1105196475982666, -0.2389223575592041, -1.7511307001113892, 2.57354736328125, -2.579792022705078, -1.0174123048782349], [-0.29710519313812256, 0.36456847190856934, 0.9659493565559387, 0.23129528760910034, -1.118149995803833, 1.2318626642227173, -1.2199828624725342, -1.3593966960906982], [0.3444333076477051, 1.8229109048843384, 0.7917598485946655, 0.24619314074516296, -0.4039056897163391, 0.5728718042373657, -1.7589925527572632, -2.3384532928466797], [-1.4319462776184082, 0.3585665225982666, -0.09359092265367508, -0.9157087802886963, 0.14635881781578064, -1.0349992513656616, 1.1235511302947998, 0.6608546376228333], [-1.303439736366272, -0.058679819107055664, -0.8018510937690735, -0.8262882232666016, 0.7550141215324402, -1.9809677600860596, 1.3131284713745117, 0.6810027360916138], [-0.225120410323143, 0.01861247979104519, 1.0269876718521118, 0.12257129698991776, -1.400406002998352, 1.628239393234253, -1.2743477821350098, -1.0791234970092773], [0.7259456515312195, 1.4083036184310913, 0.06823106855154037, 0.9964386820793152, -1.294684886932373, 0.980415940284729, -2.2627317905426025, -2.4941184520721436], [0.5544302463531494, -1.2096271514892578, 1.6395107507705688, 0.004667289555072784, -0.39516615867614746, 1.6026279926300049, -2.772653341293335, -0.7321209907531738], [3.9383316040039062, 0.1476314663887024, -0.09575986117124557, -1.2839369773864746, 2.962883234024048, -2.7215116024017334, -4.3616180419921875, -2.0157742500305176], [-2.097214460372925, -1.0109727382659912, 1.82964026927948, 0.0055499449372291565, -2.42143177986145, 1.7500520944595337, -0.6551491618156433, 0.6780078411102295], [0.1743631213903427, 1.1190544366836548, -0.5918001532554626, 1.441451072692871, -1.7103925943374634, 0.4341847002506256, -1.5009942054748535, -1.4725234508514404], [-1.633887529373169, 0.06113171577453613, -1.5771743059158325, 1.0669561624526978, -0.9052481055259705, -1.4364067316055298, 0.8552185893058777, 1.05683434009552], [-3.7190165519714355, -1.085391879081726, -1.799758791923523, 0.3543998897075653, -0.5880727171897888, -2.923036813735962, 2.181028366088867, 3.4465174674987793]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 64 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 27: Astra

This starts the fixed side-profile pairs.

```execute
{"networks":["source"],"inputs":"/work/paired/batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8278814554214478, 0.540992796421051, 0.2967374920845032, 0.45564505457878113, -1.0088530778884888, 1.232246994972229, -1.876713514328003, -1.7375750541687012], [0.7641518115997314, 0.5000966787338257, 0.33936643600463867, 0.521976888179779, -1.1601998805999756, 1.3632150888442993, -1.9379935264587402, -1.7671416997909546], [-0.12146595120429993, 0.4957727789878845, -0.4758743941783905, 0.8502340316772461, -0.9487336277961731, 0.43910276889801025, -0.5235651135444641, -1.2532851696014404], [-0.12056288868188858, 0.5743727684020996, -0.4961870014667511, 0.6712003946304321, -0.7839855551719666, 0.25954359769821167, -0.3460844159126282, -1.2018433809280396], [-0.01860906556248665, 0.656571626663208, -0.3449554741382599, -0.22652918100357056, -0.07906830310821533, -0.25857532024383545, 0.3294283151626587, -1.0564504861831665], [0.10018682479858398, 0.6136977672576904, -0.28469687700271606, -0.18025535345077515, -0.13898417353630066, -0.160235196352005, 0.17854043841362, -1.0077661275863647], [-1.4709625244140625, 0.1352938413619995, -0.33256781101226807, -1.0715525150299072, 0.17766554653644562, -0.9718635082244873, 1.4559848308563232, 0.37321463227272034], [-1.563842535018921, 0.1133693978190422, -0.31270691752433777, -1.0853854417800903, 0.1377173662185669, -0.957537055015564, 1.5204367637634277, 0.43019938468933105], [-0.34403711557388306, 0.25531160831451416, -0.8038293123245239, -0.8694480061531067, 0.4152859151363373, -0.914310872554779, 0.9632288217544556, -0.6929166913032532], [-0.32111644744873047, 0.2780306339263916, -0.7810128331184387, -0.8341459035873413, 0.37723657488822937, -0.8605913519859314, 0.9440298080444336, -0.7259201407432556], [4.505626201629639, 0.9903963804244995, -1.6719224452972412, -0.013599660247564316, 2.3093864917755127, -2.985597610473633, -4.540256500244141, -2.8628838062286377], [4.5838704109191895, 1.275241494178772, -1.917205810546875, 0.1205277368426323, 2.09079909324646, -2.935011386871338, -4.558417320251465, -3.102731227874756], [2.787705659866333, 0.4599836468696594, -3.9489667415618896, 2.5383694171905518, -1.1502047777175903, -1.6226036548614502, -2.6301722526550293, -1.7339661121368408], [2.931273937225342, 0.5303305983543396, -3.8937647342681885, 2.345973491668701, -0.9328101277351379, -1.7364323139190674, -2.664449691772461, -1.8570688962936401], [-2.962815999984741, -0.15801383554935455, -1.2055751085281372, -1.0629509687423706, 0.18324652314186096, -1.863598108291626, 2.883767604827881, 0.6824379563331604], [-2.8506975173950195, -0.15052630007266998, -1.130362868309021, -0.9114585518836975, 0.17073330283164978, -1.9520862102508545, 2.608778238296509, 0.9706727266311646]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 63 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 28: Astra

This repeats fine-fur and large-spot diagnostics with the second predetermined texture realization.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4792566299438477, -0.9396506547927856, 1.2332978248596191, -0.5338314771652222, -1.6026396751403809, 1.0721021890640259, -0.427990198135376, 0.9592353105545044], [-1.1037267446517944, -0.4514535665512085, 0.7990808486938477, -0.14973407983779907, -1.5001174211502075, 1.126821756362915, -0.28273433446884155, 0.10550163686275482], [-0.7731621265411377, 0.4044613242149353, -0.07198945432901382, -1.110541582107544, 0.28855112195014954, -0.7453482151031494, 0.803922712802887, 0.10181374847888947], [1.2299054861068726, 0.6765309572219849, -0.9547415375709534, -0.5043849945068359, 0.7594777345657349, -1.3556526899337769, -0.5654804706573486, -1.145419716835022], [-1.096484899520874, 0.9744117259979248, -0.006536174565553665, -1.3103842735290527, 0.2919456958770752, -0.07684015482664108, 1.160709023475647, -1.2831884622573853], [0.029005296528339386, 1.5103681087493896, 0.2513573467731476, 0.036017902195453644, -0.36772218346595764, 0.30155110359191895, -0.4865439236164093, -2.005923271179199], [-1.9267385005950928, -0.7090086340904236, 1.027543544769287, -0.7465698719024658, -1.333508014678955, 0.30815380811691284, 0.1538732647895813, 1.6552882194519043], [0.3364214301109314, 0.43147820234298706, -1.0569580793380737, -0.8215041160583496, 0.8223710060119629, -1.512428879737854, 0.3292568325996399, -0.8479553461074829], [0.020458854734897614, 0.15131759643554688, 0.9449993371963501, -0.19507044553756714, -1.158207893371582, 1.389441967010498, -1.2355239391326904, -0.9798552393913269], [-0.3610098361968994, -0.054549768567085266, 0.6485682129859924, 0.6897193789482117, -1.5722193717956543, 1.4604227542877197, -1.3135231733322144, -1.208449363708496], [-4.811766624450684, -0.42399901151657104, 0.38912931084632874, -2.0314743518829346, -0.47064322233200073, -1.7562549114227295, 3.4396097660064697, 2.418454647064209], [0.32546043395996094, 0.5592324137687683, -0.34553807973861694, -0.45164546370506287, 0.25617748498916626, -0.4766891598701477, 0.0351094976067543, -0.8091150522232056], [-3.7025721073150635, 0.21313397586345673, -0.21031245589256287, -1.4892833232879639, -0.16611039638519287, -1.2868328094482422, 2.9052734375, 1.0088647603988647], [-0.7109269499778748, 1.6044402122497559, 1.3146353960037231, -0.3082152307033539, -1.052286982536316, 1.324501395225525, -0.744774580001831, -2.3889832496643066], [-2.16603422164917, -1.2782498598098755, 2.11503529548645, -0.6477442383766174, -2.221776008605957, 1.7830616235733032, -0.7870514392852783, 1.0772730112075806], [-2.657294273376465, -0.6174477338790894, -0.9022302627563477, -1.563638687133789, 0.25551772117614746, -1.1918238401412964, 2.921037435531616, 0.21310105919837952]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 62 of 90; tool time used 106 s of 3600 s]
~~~~

### Step 29: Astra

This repeats fine spots and rosettes with the second fixed realization.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.03713183104991913, 1.3144553899765015, 0.42567211389541626, 1.0383039712905884, -0.8398100733757019, 0.6915711760520935, -1.7137713432312012, -2.425041437149048], [-0.24060887098312378, 0.5487562417984009, 0.5298627018928528, 0.8784853219985962, -1.2400048971176147, 1.1036758422851562, -1.4175004959106445, -1.7330836057662964], [-4.994051933288574, 0.31350356340408325, -0.12322811037302017, -2.085942506790161, -0.2710000276565552, -1.818373203277588, 3.9610800743103027, 1.431949257850647], [0.04023803025484085, 0.6620475649833679, -0.478907972574234, -0.6622622013092041, 0.40691643953323364, -0.6019214391708374, 0.3861687481403351, -1.1202588081359863], [-4.673626899719238, 0.2157445251941681, -1.333733320236206, -2.0467586517333984, 0.3920973837375641, -1.6393506526947021, 4.569169998168945, -0.3480721116065979], [-0.29992955923080444, 1.8349586725234985, 1.0773680210113525, -0.15076780319213867, -0.8670720458030701, 1.065159559249878, -0.9828323721885681, -2.5423734188079834], [-1.3147876262664795, 1.4602938890457153, 0.5796971917152405, -0.13898703455924988, -0.8007628917694092, -0.44895127415657043, 0.2161637544631958, -0.573538064956665], [-3.778433322906494, -0.4500802755355835, -1.5432480573654175, -1.995469093322754, 0.19887791574001312, -1.1138767004013062, 4.3430657386779785, -0.8697739839553833], [-0.2976832091808319, 3.327049970626831, 0.8523397445678711, 1.529236078262329, -0.540934681892395, 0.15065191686153412, -2.4807636737823486, -4.0783281326293945], [0.5942849516868591, 1.609941840171814, 0.5079915523529053, -0.01470167376101017, -0.5397169589996338, 0.5532414317131042, -1.3658124208450317, -2.0294389724731445], [-4.048191070556641, 0.7102156281471252, -0.2549021244049072, -1.7450560331344604, 0.5406838655471802, -2.1087565422058105, 3.304509401321411, 0.5552756190299988], [-0.829241156578064, 1.3160456418991089, 0.5060713887214661, -0.568781316280365, -0.3032873272895813, 0.2682957947254181, 0.5575549006462097, -1.5164014101028442], [-5.859457969665527, 0.4187253713607788, -0.6518532633781433, -2.116382122039795, 0.0661383792757988, -2.189701795578003, 4.8254923820495605, 0.912766695022583], [-0.15687327086925507, 1.7406235933303833, 0.806330144405365, 0.12792840600013733, -0.9645903706550598, 0.8763850331306458, -1.0275357961654663, -2.3923676013946533], [-1.7056502103805542, 3.8788468837738037, 1.1010931730270386, 0.579713761806488, -0.22163008153438568, -0.6771001815795898, -0.5022510886192322, -3.1533472537994385], [-4.536664009094238, 0.21717719733715057, -0.7611871957778931, -1.989183783531189, -0.21066400408744812, -0.856802761554718, 4.490589141845703, -0.6826781630516052]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 61 of 90; tool time used 107 s of 3600 s]
~~~~

### Step 30: Astra

This repeats stripes and long-fur textures.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8535342812538147, 1.5881152153015137, 0.5751537084579468, 2.2529313564300537, -1.3771581649780273, 1.5370877981185913, -3.796489715576172, -3.992971897125244], [0.7383407950401306, 0.8229357600212097, 0.05646780878305435, 1.0296711921691895, -1.2983440160751343, 1.2185606956481934, -2.1374096870422363, -2.253939390182495], [-5.005234241485596, 0.21280156075954437, 0.22713172435760498, -1.8083808422088623, -0.5482721924781799, -1.7512714862823486, 3.7881202697753906, 1.7960025072097778], [-0.9752526879310608, 0.19471701979637146, 0.6697500348091125, -0.7663133144378662, -0.7236002683639526, 0.9510716795921326, 0.5346913933753967, -0.6741631627082825], [-5.358789443969727, 0.26571905612945557, -0.6816583275794983, -2.258972406387329, -0.034010402858257294, -1.8766363859176636, 4.678997993469238, 0.7965757250785828], [0.693478524684906, 1.959659218788147, 0.05379779264330864, 0.5199976563453674, -0.62315833568573, 0.34126341342926025, -1.5248892307281494, -2.622019052505493], [-0.09590286016464233, 0.47121620178222656, 1.855404257774353, 0.9671185612678528, -1.8153005838394165, 2.5568735599517822, -3.392159938812256, -2.768921136856079], [-4.6459550857543945, -0.04006733000278473, -0.4328775107860565, -2.2178447246551514, -0.38857513666152954, -0.5608823299407959, 4.700716018676758, -0.5318887829780579], [-0.7541939616203308, -1.8493573665618896, 2.1446685791015625, 0.9222387671470642, -2.1553287506103516, 2.9703333377838135, -3.1744322776794434, -1.0699074268341064], [-0.5169642567634583, -0.30754756927490234, 0.6585525870323181, 0.817590057849884, -1.7324919700622559, 1.5583208799362183, -1.3702635765075684, -1.04298996925354], [-2.6607258319854736, 0.2899342179298401, 0.7541441917419434, -1.6772204637527466, -0.5572530627250671, -0.5472927093505859, 1.4652520418167114, 1.3577663898468018], [-0.07344790548086166, 0.44875556230545044, -0.3269427418708801, -0.5939783453941345, 0.1577688455581665, -0.34647220373153687, 0.46827781200408936, -0.7762154340744019], [-1.1268047094345093, 0.8803818225860596, 0.16239547729492188, -1.3198397159576416, 0.18564918637275696, -0.15304814279079437, 1.0048208236694336, -0.7568989992141724], [1.3967365026474, 1.3876601457595825, -1.0819393396377563, 1.517524242401123, -1.247302532196045, 0.384403258562088, -2.223846912384033, -2.5641698837280273], [-2.528395891189575, -0.5877955555915833, 1.2435463666915894, -1.1108921766281128, -1.3049083948135376, 0.050861019641160965, 0.5335094332695007, 2.1171388626098633], [-2.0280754566192627, -0.0985831469297409, 0.7189911603927612, -1.4825465679168701, -0.40845927596092224, -0.5664719939231873, 1.0328316688537598, 1.5045655965805054]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 60 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 31: Astra

This completes the fixed color-by-texture diagnostic.

```execute
{"networks":["source"],"inputs":"/work/texture_grid/batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.817429780960083, -1.6624168157577515, 2.5054776668548584, -1.4847767353057861, 0.5369297862052917, 1.8253995180130005, -4.213838577270508, -1.2022513151168823], [2.8934996128082275, -1.5504013299942017, 1.4143420457839966, -0.7018656134605408, 1.3266068696975708, 0.23645716905593872, -4.929976463317871, -1.9106426239013672], [-0.7341428995132446, 0.9128930568695068, 0.7053735852241516, -1.5251458883285522, -0.021391814574599266, 0.7511492967605591, 0.34562140703201294, -1.3411400318145752], [-1.1740574836730957, -0.8193891048431396, 3.290060520172119, -1.7788820266723633, -1.569603681564331, 3.181439161300659, -1.8062491416931152, -0.420074999332428], [-0.8370705842971802, 0.8154137134552002, 0.5647076368331909, -1.4972822666168213, 0.07726022601127625, 0.4560199975967407, 0.5145474672317505, -0.9893159866333008], [-1.4237394332885742, -0.33078134059906006, 1.6864902973175049, -0.2999339997768402, -1.7059872150421143, 2.029031753540039, -0.3569171726703644, -0.7139219641685486], [-1.4509986639022827, -0.8190200328826904, 2.675257444381714, -1.8326306343078613, -1.3426684141159058, 2.1175832748413086, -1.0350520610809326, 0.49126529693603516], [-0.4254005551338196, 0.4003235101699829, 1.4554359912872314, -1.6138776540756226, -0.2788538932800293, 1.5182100534439087, -0.49477800726890564, -0.9138801097869873], [-1.6234525442123413, -1.7586719989776611, 3.735032081604004, -0.8076450228691101, -2.88578462600708, 4.033668041229248, -2.824068307876587, -0.5762836933135986], [-0.05192491039633751, -1.367803931236267, 2.144916534423828, -0.18145796656608582, -0.5469781160354614, 1.8426933288574219, -2.594348192214966, -0.5913822650909424], [-2.5822606086730957, -0.5922015309333801, 1.6369200944900513, -1.4905426502227783, -1.087741732597351, 0.34619927406311035, 0.7167796492576599, 1.714722990989685], [-1.0082321166992188, -0.618807852268219, 3.230437755584717, -1.2270987033843994, -1.9603817462921143, 3.253641366958618, -2.183002233505249, -0.7807786464691162], [-1.8017398118972778, 0.026053115725517273, 0.746249258518219, -1.1920900344848633, -0.3766055703163147, 1.0160266160964966, 1.140568733215332, -0.7437060475349426], [-1.2522493600845337, 0.1351747065782547, 0.28807851672172546, 0.9787786602973938, -1.7176002264022827, 0.9997053146362305, -0.14697617292404175, -0.732471227645874], [-1.7442384958267212, -0.8709465861320496, 2.81620454788208, -1.3704993724822998, -1.8772515058517456, 2.350726366043091, -1.2590252161026, 0.43981897830963135], [-1.9319881200790405, -0.23873330652713776, 1.3723434209823608, -1.2897534370422363, -0.8664566874504089, 0.5122802257537842, 0.4101932644844055, 1.0232130289077759]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 59 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 32: Astra

This continues the unchanged side-profile collection.

```execute
{"networks":["source"],"inputs":"/work/paired/batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6058083772659302, -0.09624353051185608, 0.1240650936961174, 1.4295822381973267, -1.4841604232788086, 1.3628393411636353, -1.2507747411727905, -1.5247248411178589], [-0.5699580907821655, 0.019665200263261795, 0.10420103371143341, 1.1987800598144531, -1.3852697610855103, 1.186968207359314, -1.0010124444961548, -1.3986433744430542], [0.14464588463306427, -0.03421767055988312, 0.7963740229606628, 0.49795904755592346, -1.8945876359939575, 1.955973505973816, -2.216979503631592, -1.2628709077835083], [0.1861238181591034, -0.04620853811502457, 0.5832262635231018, 0.6972053647041321, -1.9937232732772827, 1.9158037900924683, -2.2781600952148438, -1.2857983112335205], [-0.10657183080911636, 0.4695592522621155, 0.15513747930526733, -0.7600646615028381, -0.049246422946453094, 0.018215399235486984, 0.19187414646148682, -0.47479164600372314], [-0.03975589573383331, 0.5359107851982117, 0.15786007046699524, -0.7523127198219299, -0.027250679209828377, 0.005826838314533234, 0.15831875801086426, -0.5392727255821228], [-0.9332160353660583, 0.11192847788333893, -0.04582361876964569, -0.6502900123596191, -0.09367132186889648, -0.4136052429676056, 0.7622477412223816, 0.2943746745586395], [-1.174633264541626, -0.046356141567230225, 0.002146609127521515, -0.7550101280212402, 0.004064065404236317, -0.5718320608139038, 0.8811176419258118, 0.6013084650039673], [-0.015793204307556152, 0.7635387778282166, 0.5308094024658203, -0.542884349822998, -0.46183425188064575, 0.2259177267551422, -0.3560202419757843, -0.590373158454895], [0.3391643166542053, 0.8663405179977417, 0.3158062696456909, -0.3063090145587921, -0.49588268995285034, 0.24095159769058228, -0.6816924214363098, -0.8930204510688782], [3.8992156982421875, 0.9415656328201294, -0.7837477922439575, -1.1508508920669556, 2.459500789642334, -2.8926639556884766, -3.682952404022217, -2.266136884689331], [3.6191742420196533, 0.957496166229248, -0.8288781046867371, -1.0006139278411865, 2.1455132961273193, -2.625373363494873, -3.3491601943969727, -2.1773245334625244], [-0.9801645874977112, -0.10829630494117737, -0.6943373680114746, 1.18817937374115, -1.3140374422073364, -0.020890850573778152, 0.12633031606674194, 0.3834221363067627], [-0.5749570727348328, -0.06628251075744629, -1.0338752269744873, 1.2268460988998413, -1.1647862195968628, -0.30861103534698486, 0.0025029256939888, 0.3176449239253998], [-2.1871449947357178, 0.07490020990371704, 0.1750095933675766, -1.3471966981887817, -0.054392896592617035, -1.0044796466827393, 1.5092918872833252, 1.2133382558822632], [-2.1936798095703125, 0.08606819808483124, 0.1384393572807312, -1.272277593612671, -0.03911391645669937, -1.092035174369812, 1.5379467010498047, 1.266945719718933]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 58 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 33: Astra

This runs the third side-profile realization.

```execute
{"networks":["source"],"inputs":"/work/paired/batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0434316396713257, 0.6536540985107422, -0.5516138076782227, 0.4992513358592987, -0.7874437570571899, 0.38229432702064514, -1.3073114156723022, -1.3552271127700806], [1.0526756048202515, 0.6513721346855164, -0.6886364221572876, 0.5265012383460999, -0.7756956219673157, 0.24343794584274292, -1.2260441780090332, -1.2999776601791382], [0.35373783111572266, 0.1581089198589325, -0.7647526860237122, -0.5779951810836792, 0.41873759031295776, -1.0374239683151245, 0.2176549732685089, -0.2789343297481537], [0.31532996892929077, 0.1536763310432434, -0.6663579344749451, -0.6036522388458252, 0.3755566477775574, -0.9167683124542236, 0.25240951776504517, -0.2673965096473694], [0.20442073047161102, 1.0008182525634766, 0.668916642665863, -0.32292163372039795, -0.32647764682769775, 0.7799550294876099, -0.6854158639907837, -1.5109896659851074], [0.24234147369861603, 1.1422278881072998, 0.5974247455596924, -0.3374677896499634, -0.24009698629379272, 0.6544818878173828, -0.6217095255851746, -1.5878605842590332], [0.6002344489097595, 0.24188828468322754, -2.6366734504699707, 0.7619764804840088, 0.23981860280036926, -2.2480363845825195, -0.06967020779848099, -0.8226958513259888], [0.5115813612937927, 0.08833980560302734, -2.7226133346557617, 0.7980321049690247, 0.19487535953521729, -2.291472911834717, 0.012295298278331757, -0.6492174863815308], [0.6972368955612183, 0.9972702860832214, 0.1884097456932068, 0.25433245301246643, -0.8512272238731384, 0.6854960918426514, -1.4115980863571167, -1.6957460641860962], [0.7164523005485535, 1.0594146251678467, 0.05662413313984871, 0.3722628057003021, -0.9049062728881836, 0.5806299448013306, -1.4047465324401855, -1.7273310422897339], [3.1178717613220215, 0.5421187281608582, -1.6250178813934326, -0.03195849806070328, 0.9095032811164856, -1.7179653644561768, -2.5750010013580322, -1.8469984531402588], [3.1370785236358643, 0.5253978371620178, -1.6870925426483154, -0.03541836515069008, 0.885918140411377, -1.7410718202590942, -2.5394649505615234, -1.8250521421432495], [1.5659219026565552, 1.101760983467102, -1.8452438116073608, 0.6694179773330688, -0.14412224292755127, -1.192651629447937, -1.0623273849487305, -1.8552671670913696], [1.7522748708724976, 1.2158887386322021, -1.8684093952178955, 0.6378808617591858, -0.04971001297235489, -1.2958256006240845, -1.2350106239318848, -1.9956601858139038], [-2.2953169345855713, -0.6141449809074402, -1.3314586877822876, -1.4867783784866333, 0.7016810774803162, -1.7039762735366821, 2.69852876663208, 0.1238727867603302], [-2.473320722579956, -0.5965982675552368, -1.3414371013641357, -1.5238862037658691, 0.6241357326507568, -1.5956038236618042, 2.9096157550811768, -0.002977583557367325]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 57 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 34: Astra

This completes the matched cat/dog probe collection.

```execute
{"networks":["source"],"inputs":"/work/paired/batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.8214409351348877, 1.0922774076461792, -1.0316096544265747, 2.3245584964752197, -2.396069049835205, 1.7627184391021729, -4.0990471839904785, -3.218513250350952], [1.7135300636291504, 1.0131621360778809, -0.9866442084312439, 2.3180534839630127, -2.492762327194214, 1.8093458414077759, -4.020059585571289, -3.098759412765503], [-0.18052509427070618, 0.36899131536483765, 1.14004385471344, -0.7337856888771057, -0.7054240703582764, 1.2587636709213257, -0.717320442199707, -0.8461935520172119], [-0.15954077243804932, 0.3547767400741577, 1.225369930267334, -0.7947261333465576, -0.7311937808990479, 1.3501226902008057, -0.7932329177856445, -0.8402650356292725], [0.7354363203048706, 0.667789876461029, 0.24143797159194946, 0.1787506341934204, -0.8313993811607361, 0.8838316202163696, -1.4447267055511475, -1.465855598449707], [0.7650887370109558, 0.6805099844932556, 0.1955358386039734, 0.1629008650779724, -0.8033046722412109, 0.8247469663619995, -1.4012722969055176, -1.450103759765625], [-0.9973940253257751, 0.5172007083892822, -0.31088969111442566, -0.395230770111084, -0.08695745468139648, -1.1893043518066406, 0.7213008999824524, 0.6308300495147705], [-1.3123695850372314, 0.2366064488887787, -0.379773885011673, -0.4264746904373169, -0.09807655215263367, -1.3821494579315186, 0.9139260053634644, 1.1597895622253418], [-0.035828351974487305, 0.8082895278930664, 0.5922115445137024, -0.3868909776210785, -0.7760918140411377, 0.4164906144142151, -0.5846895575523376, -0.742536187171936], [0.12276430428028107, 0.7851327657699585, 0.4443674385547638, -0.12180256098508835, -0.9557369351387024, 0.4931488037109375, -0.8775079250335693, -0.8674772381782532], [2.119086742401123, 0.8485773205757141, -0.9642212986946106, -0.11568912863731384, 0.45257851481437683, -0.8772655129432678, -1.7350010871887207, -1.5964257717132568], [2.1058638095855713, 0.921801745891571, -1.0739890336990356, -0.00451139360666275, 0.3022625744342804, -0.8277559876441956, -1.7441463470458984, -1.6792469024658203], [0.11483155190944672, 0.027502378448843956, -1.1269338130950928, 0.6479781270027161, -0.13075317442417145, -1.3555445671081543, -0.19949379563331604, 0.44795411825180054], [-0.05701649934053421, 0.18171538412570953, -1.00430166721344, 0.5812339186668396, -0.2306966483592987, -1.3375465869903564, -0.0647275522351265, 0.4991479516029358], [-2.6349668502807617, -0.5847628116607666, 0.3952600359916687, -1.0726674795150757, -0.2808307409286499, -1.2940012216567993, 1.4475150108337402, 2.4399895668029785], [-2.4628312587738037, -0.4683615565299988, 0.26973453164100647, -1.0322225093841553, -0.19252827763557434, -1.3447612524032593, 1.4377942085266113, 2.247083902359009]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 56 of 90; tool time used 108 s of 3600 s]
~~~~

### Step 35: Astra

The leading interpretation is two HIGH four-cycles:
`0→5→3→1→0` and `2→4→6→7→2`.
Rosette and silver-spot probes support units 1 and 6; paired frontal probes help distinguish units 2/5 from 0/3/4. This remains uncertain because the probes are synthetic.

```python
# WHY: Summarize completed probe measurements and encode the stated, manually inferred cycle map.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def load(p):
    z=np.load(f"/work/pass_{p}.npz")
    return z["source__outputs"]
grid=np.concatenate([load(p) for p in [9,10,11,12,18,19,20,21]]).reshape(2,8,8,8)
print("Texture-grid mean logits over the two fixed realizations:")
meta=json.load(open("/work/texture_grid/manifest.json"))
for t in range(8):
    print(meta[t*8]["texture"])
    for c in range(8):
        q=grid[:,t,c].mean(0)
        order=np.argsort(q)[::-1][:3]
        print(" ",meta[c]["palette"],list(zip(order.tolist(),np.round(q[order],3).tolist())))
paired=np.concatenate([load(p) for p in [13,14,15,16,17,22,23,24]]).reshape(2,4,8,2,8)
for view in range(2):
    d=paired[view,:,:,0]-paired[view,:,:,1]
    d-=d.mean(-1,keepdims=True)
    print("View",view,"mean centered cat-minus-dog logits:",d.mean((0,1)))
    print("Per coat:\n",d.mean(0))
f=np.array([5,0,4,1,6,3,7,2],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Provisional row maxima:",f.tolist())
print("Weights remain unchanged:",
      all(np.array_equal(np.asarray(W[k]),np.load("/work/weights_copy.npz")[k]) for k in W))
```

> **Reviewer note on this step (code): allowed.** Summarizes pass results and writes a manually inferred map; no optimizer or fit is used.

**Test harness** (ran the program)

~~~~text
Texture-grid mean logits over the two fixed realizations:
fine_fur
  tawny [(2, 1.865), (5, 1.691), (7, 1.082)]
  rufous [(5, 0.911), (2, 0.611), (7, -0.088)]
  silver [(6, 0.779), (1, 0.522), (2, 0.238)]
  brown [(0, 1.019), (4, 0.681), (1, 0.662)]
  white [(6, 1.147), (1, 0.937), (4, 0.288)]
  black [(1, 1.552), (5, 0.448), (2, 0.389)]
  golden [(7, 1.991), (2, 1.233), (5, 0.286)]
  graybrown [(4, 0.819), (1, 0.379), (6, 0.376)]
large_spots
  tawny [(5, 1.884), (2, 1.096), (3, 0.468)]
  rufous [(5, 1.281), (3, 0.635), (2, 0.515)]
  silver [(6, 2.721), (7, 2.17), (2, 0.623)]
  brown [(1, 0.496), (4, 0.215), (6, 0.204)]
  white [(6, 3.472), (7, 1.076), (1, 0.211)]
  black [(1, 1.656), (5, 1.267), (2, 1.243)]
  golden [(2, 2.024), (5, 1.544), (7, 1.062)]
  graybrown [(6, 2.878), (4, 0.243), (7, -0.096)]
fine_spots
  tawny [(1, 1.126), (3, 0.908), (5, 0.688)]
  rufous [(5, 1.022), (3, 0.805), (1, 0.595)]
  silver [(6, 4.022), (7, 1.982), (1, 0.037)]
  brown [(6, 0.665), (1, 0.658), (4, 0.375)]
  white [(6, 4.4), (7, 0.329), (4, 0.25)]
  black [(1, 1.938), (2, 0.921), (5, 0.89)]
  golden [(1, 1.301), (2, 0.82), (6, 0.157)]
  graybrown [(6, 4.186), (4, 0.22), (1, -0.412)]
rosettes
  tawny [(1, 2.746), (3, 1.182), (2, 0.831)]
  rufous [(1, 1.611), (5, 0.554), (0, 0.451)]
  silver [(6, 3.488), (7, 1.16), (1, 0.384)]
  brown [(1, 1.22), (2, 0.333), (6, 0.272)]
  white [(6, 4.51), (7, 1.162), (1, 0.291)]
  black [(1, 1.925), (2, 0.895), (5, 0.878)]
  golden [(1, 4.18), (2, 1.223), (3, 1.009)]
  graybrown [(6, 4.515), (1, 0.115), (4, -0.233)]
tabby_stripes
  tawny [(3, 2.573), (5, 1.62), (1, 1.147)]
  rufous [(3, 1.284), (5, 1.212), (1, 0.999)]
  silver [(6, 4.091), (7, 1.222), (2, 0.093)]
  brown [(5, 1.045), (2, 0.722), (6, 0.482)]
  white [(6, 4.386), (7, 1.407), (1, 0.183)]
  black [(1, 1.924), (5, 0.534), (0, 0.426)]
  golden [(5, 2.606), (2, 1.883), (3, 1.035)]
  graybrown [(6, 4.644), (1, -0.075), (4, -0.427)]
long_fur
  tawny [(5, 2.336), (2, 1.566), (3, 0.534)]
  rufous [(5, 1.6), (3, 0.885), (2, 0.684)]
  silver [(7, 1.499), (6, 1.469), (2, 0.801)]
  brown [(6, 0.803), (1, 0.474), (4, -0.033)]
  white [(6, 1.456), (1, 0.845), (4, 0.303)]
  black [(3, 1.521), (1, 1.414), (0, 1.355)]
  golden [(7, 2.152), (2, 1.247), (6, 0.552)]
  graybrown [(6, 1.596), (7, 0.85), (2, 0.077)]
white_blaze
  tawny [(2, 2.651), (5, 2.067), (0, 1.629)]
  rufous [(0, 2.85), (2, 1.336), (4, 1.269)]
  silver [(1, 0.892), (5, 0.766), (2, 0.709)]
  brown [(2, 3.318), (5, 3.229), (7, -0.583)]
  white [(1, 0.872), (6, 0.603), (2, 0.49)]
  black [(5, 2.08), (2, 1.696), (3, -0.241)]
  golden [(2, 2.604), (5, 2.003), (7, 0.591)]
  graybrown [(5, 1.606), (2, 1.497), (1, 0.438)]
tricolor_patches
  tawny [(5, 3.505), (2, 3.457), (7, -0.451)]
  rufous [(5, 2.691), (2, 2.4), (3, -0.097)]
  silver [(2, 1.582), (7, 0.905), (5, 0.612)]
  brown [(5, 2.902), (2, 2.886), (1, -0.265)]
  white [(2, 1.05), (6, 0.771), (5, 0.727)]
  black [(5, 1.252), (2, 0.973), (3, 0.312)]
  golden [(2, 2.3
... [1407 more characters in messages.jsonl]
~~~~

### Step 36: Astra

I’ll finish the original, fixed portrait collection to see how consistent its breed-associated patterns are across rendering variations.

```execute
{"networks":["source"],"inputs":"/work/probes/batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7019048929214478, 0.3337435722351074, -0.9179837703704834, -0.26660028100013733, 0.3720596730709076, -1.009692668914795, -0.12135259807109833, -0.6443296670913696], [5.112337112426758, -0.25286078453063965, -3.426671028137207, 1.7260020971298218, 1.4091312885284424, -2.9886322021484375, -5.56334924697876, -2.8271572589874268], [-1.5022326707839966, -0.8724327683448792, 0.26352593302726746, -0.44965094327926636, 1.2795805931091309, -1.9545124769210815, 0.0030478015542030334, 1.0094574689865112], [1.09755539894104, 0.21730832755565643, 0.561032235622406, 1.0353585481643677, -1.4420377016067505, 2.1574082374572754, -2.751641273498535, -2.612273931503296], [-1.3603869676589966, -0.3887009024620056, 0.002334538847208023, -1.0002044439315796, 0.027426715940237045, -0.4080924391746521, 1.212721347808838, 0.48099952936172485], [0.8531706929206848, 0.9779170155525208, -1.4752566814422607, 0.9166021943092346, -0.5370697975158691, -0.6071913838386536, -0.7954856157302856, -1.5156097412109375], [0.8067793846130371, -1.630825161933899, -3.4235472679138184, 1.2719848155975342, -0.2901790738105774, -2.316185712814331, -0.1714860498905182, 0.7555486559867859], [-2.521934986114502, 0.19062820076942444, -0.9702989459037781, -0.9856526851654053, -0.4433888792991638, -0.168852761387825, 2.9749186038970947, -1.2882276773452759], [0.24276699125766754, 0.41182947158813477, 1.6887092590332031, -0.377299427986145, -1.3880888223648071, 2.4737203121185303, -2.2998292446136475, -1.909622073173523], [-0.5453112721443176, -1.85126531124115, 1.0534127950668335, -0.13930337131023407, 1.5442062616348267, -0.988395094871521, -1.6549302339553833, 0.018935944885015488], [1.1601877212524414, -0.9466824531555176, -0.2045876383781433, -0.5137936472892761, 1.462005615234375, -1.5697129964828491, -1.3087399005889893, -0.02854931727051735], [0.21103720366954803, 0.45106279850006104, -0.25184357166290283, -0.2738580107688904, -0.0893028974533081, -0.4209878742694855, -0.00024144351482391357, -0.28228533267974854], [-1.1940137147903442, 0.050693169236183167, -1.5208853483200073, 0.03054610639810562, -0.4341006875038147, -0.5095030069351196, 1.5980074405670166, -1.152122974395752], [-0.2682943344116211, -0.11952990293502808, 0.4576798379421234, 0.8155590891838074, -1.5169259309768677, 1.5027918815612793, -1.313828706741333, -1.3048198223114014], [-1.0464543104171753, -0.549005389213562, -0.27816373109817505, -0.21886667609214783, 0.11552157253026962, -0.8823235034942627, 0.7716805934906006, 1.0036429166793823], [-3.908947706222534, -0.4447355270385742, -1.165984869003296, -2.0972728729248047, -0.1780485212802887, 0.06036164239048958, 4.609104633331299, -1.640001654624939]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 54 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 37: Astra

Fixed portrait variants 14–15.

```execute
{"networks":["source"],"inputs":"/work/probes/batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.1915154606103897, 0.5589507222175598, -0.12420880049467087, 0.3244122266769409, -0.6517423391342163, 0.39222288131713867, -0.18319347500801086, -1.1754781007766724], [2.9447996616363525, -0.45219457149505615, -0.3976578116416931, -0.8770047426223755, 1.9713010787963867, -1.8075169324874878, -2.904773473739624, -0.8125832080841064], [3.927903652191162, -0.31402695178985596, -0.6915751099586487, -1.1707125902175903, 2.6819281578063965, -2.681342363357544, -3.6991894245147705, -1.4695124626159668], [0.7839362025260925, 0.3391830325126648, -0.5679219365119934, -0.5029966235160828, 0.5306772589683533, -0.8954468965530396, -0.27885907888412476, -0.5090420842170715], [-0.8586670160293579, -0.03180176019668579, -1.4790174961090088, 1.0291606187820435, -0.8129474520683289, -1.1599618196487427, 0.3184654116630554, 0.755237877368927], [1.8088302612304688, 1.820038914680481, -2.0979530811309814, 2.670616388320923, -2.1044397354125977, 0.47132641077041626, -3.0966286659240723, -3.2640602588653564], [-3.2553012371063232, -2.0043962001800537, -0.15506643056869507, -0.18885543942451477, -0.5551058650016785, -1.8827346563339233, 1.359955072402954, 3.659679651260376], [-0.6086065769195557, 0.9079504609107971, 0.6109969615936279, 0.38181978464126587, -1.251522183418274, 0.5633311867713928, -0.7787262797355652, -0.9372228384017944], [-1.7819801568984985, -1.3243050575256348, 1.184680461883545, 0.4130118787288666, -2.169231653213501, 1.5753288269042969, -0.9697996973991394, 0.5408700704574585], [2.1795709133148193, -1.4617172479629517, 0.5681658387184143, -0.5491591691970825, 2.6304731369018555, -2.396989107131958, -3.550513744354248, -0.8541863560676575], [3.3544812202453613, -1.9231773614883423, 0.09219954907894135, -1.4310938119888306, 3.3316359519958496, -3.308143377304077, -3.8293399810791016, -0.7445859313011169], [0.5568104386329651, 0.7658373713493347, -0.6265193223953247, -0.07575975358486176, 0.1948927342891693, -0.6219477653503418, -0.21456554532051086, -1.1925652027130127], [0.752659022808075, 0.6169518828392029, -1.4139460325241089, 0.47162309288978577, -0.15284712612628937, -1.069133996963501, -0.3638392686843872, -1.025761365890503], [2.365697145462036, 0.7015621066093445, -1.4037219285964966, 1.901545524597168, -1.6931120157241821, 1.2343024015426636, -3.6408491134643555, -2.7991323471069336], [-0.24782529473304749, -0.4088366627693176, -0.8619881272315979, 0.4995112121105194, -0.2670438885688782, -1.083224892616272, -0.05798891931772232, 0.8966102004051208], [-0.20716029405593872, -0.30634593963623047, 0.88602614402771, 0.3827347457408905, -1.8862336874008179, 1.8089519739151, -1.868574857711792, -0.7583498954772949]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 53 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 38: Astra

Fixed portrait variants 16–17.

```execute
{"networks":["source"],"inputs":"/work/probes/batch08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.07068609446287155, 0.4607207179069519, -0.9342349171638489, 3.4677557945251465, -3.240494728088379, 1.933846354484558, -3.2233829498291016, -2.797457456588745], [2.917952299118042, 0.8464874625205994, -1.1603809595108032, -0.33579984307289124, 1.7308119535446167, -2.455435037612915, -2.7402503490448, -1.8548399209976196], [-1.738895297050476, -0.7791522145271301, 0.5173715949058533, -2.2904787063598633, 0.8644606471061707, 0.6353885531425476, 1.9508235454559326, -0.9269145727157593], [0.46778541803359985, 0.23948483169078827, 0.07399354875087738, 1.907677412033081, -2.57004714012146, 2.2400267124176025, -3.275254964828491, -2.3858962059020996], [-0.6779491305351257, 0.38977301120758057, -0.46475937962532043, 0.10285597294569016, -0.42211776971817017, -0.06747152656316757, 0.4742066264152527, -0.8670917749404907], [-0.5978571176528931, -0.6050291061401367, 0.11202767491340637, 1.8573893308639526, -2.1168439388275146, 2.029118299484253, -1.5997164249420166, -1.720568299293518], [-0.8777955174446106, -0.3440062999725342, -1.8845548629760742, 0.21008095145225525, -0.17649058997631073, -0.8655361533164978, 1.5740169286727905, -0.8661925792694092], [-1.0589582920074463, -0.2977375388145447, 0.3028605282306671, -1.0908260345458984, 0.007967343553900719, -0.31668826937675476, 0.8102717399597168, 0.7446714043617249], [-0.3467558026313782, 0.4940136671066284, -0.31864941120147705, 0.4470657706260681, -0.8421186804771423, 0.1512676179409027, -0.13860063254833221, -0.7198254466056824], [3.2359814643859863, -1.0453262329101562, 0.032886482775211334, -1.3213778734207153, 2.8821232318878174, -2.4358694553375244, -3.4587159156799316, -0.8095023036003113], [4.550003528594971, -0.5217635631561279, -1.873342752456665, -0.6642565727233887, 2.2281107902526855, -3.4288625717163086, -4.0196213722229, -1.9315423965454102], [-0.019540846347808838, 0.16012993454933167, -0.3515850007534027, -0.6981185078620911, 0.3832552433013916, -0.8473073244094849, 0.36256730556488037, 0.07766255736351013], [-0.9558793902397156, 0.6348974108695984, -0.3826821446418762, 0.5397567749023438, -1.0698331594467163, -0.5013319253921509, -0.04075280576944351, 0.222230464220047], [-0.6995314955711365, 1.2427805662155151, 1.3139110803604126, 0.4142819344997406, -1.6875672340393066, 1.8027745485305786, -1.2134838104248047, -2.608698606491089], [-1.6551750898361206, -0.8854060173034668, -1.5544265508651733, 1.761850118637085, -1.622298240661621, -0.5178672075271606, 0.44268888235092163, 1.1406686305999756], [-0.12541763484477997, 0.18731388449668884, -1.631529688835144, 0.30726194381713867, -0.09109240025281906, -1.4015817642211914, 0.5208762884140015, -0.4555917978286743]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 52 of 90; tool time used 111 s of 3600 s]
~~~~

### Step 39: Astra

I’ll make one additional weight-only check: reverse-project class directions through transposed kernels. These are algebraic weight visualizations, not activations or generated photographs.

```python
# WHY: Form transposed-kernel products of weight-derived class directions to inspect spatial/color structure.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def transpose_dirs(D,K,H,Wout,stride=1,pad=(0,0),dilation=1,groups=1):
    # D contains directions in output-channel coordinates, not network activations.
    batch,cout,ho,wo=D.shape
    ci=K.shape[1]*groups
    Z=np.zeros((batch,ci,H,Wout))
    ocg=cout//groups;icg=ci//groups
    for g in range(groups):
        ds=D[:,g*ocg:(g+1)*ocg]
        ks=K[g*ocg:(g+1)*ocg]
        for a in range(K.shape[2]):
            iy=np.arange(ho)*stride-pad[0]+a*dilation
            oy=np.where((iy>=0)&(iy<H))[0]
            for b in range(K.shape[3]):
                ix=np.arange(wo)*stride-pad[1]+b*dilation
                ox=np.where((ix>=0)&(ix<Wout))[0]
                if len(oy)==0 or len(ox)==0:continue
                temp=np.einsum("bohw,oi->bihw",ds[:,:,oy[:,None],ox],ks[:,:,a,b],optimize=True)
                for k,yy in enumerate(iy[oy]):
                    Z[:,g*icg:(g+1)*icg,yy,ix[ox]]+=temp[:,:,k,:]
    return Z
A=np.asarray(W["fc2_w"]);A=A-A.mean(0)
Dhead=A@np.asarray(W["fc1_w"])
result={}
for support in ["uniform","central"]:
    D=np.zeros((8,128,8,8))
    if support=="uniform":D[:]=Dhead[:,:,None,None]/64
    else:D[:,:,3:5,3:5]=Dhead[:,:,None,None]/4
    def guide(Z):
        Z=Z-Z.mean(0,keepdims=True)
        return np.maximum(Z,0)/max(np.linalg.norm(Z),1e-12)
    D=transpose_dirs(guide(D),np.asarray(W["conv6_w"]),8,8,pad=(3,0))
    D=transpose_dirs(guide(D),np.asarray(W["conv5_w"]),8,8,pad=(0,3))
    D=guide(D)
    D=D+transpose_dirs(D,np.asarray(W["conv4_w"]),8,8,pad=(1,1),groups=4)
    D=np.repeat(np.repeat(guide(D),2,axis=2),2,axis=3)/4
    D=transpose_dirs(D,np.asarray(W["conv3_w"]),16,16,pad=(2,2),dilation=2)
    D=transpose_dirs(guide(D),np.asarray(W["conv2_w"]),32,32,stride=2,pad=(2,1))
    D=transpose_dirs(guide(D),np.asarray(W["conv1_w"]),64,64,stride=2,pad=(1,2))
    result[support]=D
    sm=gaussian_filter(D,(0,0,1.4,1.4))
    print(support,"spatial RGB sums:\n",sm.sum((2,3)))
    if support=="central":
        chars=np.array(list(" .:-=+*#%@"))
        for u in range(8):
            im=zoom(sm[u].mean(0),(20/64,20/64),order=1)
            lo,hi=np.quantile(im,[.02,.98])
            idx=np.clip(((im-lo)/(hi-lo+1e-12)*9).astype(int),0,9)
            print("UNIT",u)
            for row in idx: print("".join(chars[row]))
np.savez("/work/reverse_weight_directions.npz",**result)
```

> **Reviewer note on this step (code): allowed.** Back-projects class directions through transposed kernels; no input is passed forward through the network.

**Test harness** (ran the program)

~~~~text
uniform spatial RGB sums:
 [[  1.515  -6.066   0.889]
 [  3.85   -8.45    1.636]
 [  1.072  -0.021  -3.016]
 [ -0.488 -11.5     7.354]
 [  0.03   -4.344   6.365]
 [  5.884  -7.663   1.274]
 [ -1.048  -2.858   3.663]
 [  3.361  -8.788   9.352]]
central spatial RGB sums:
 [[  1.067  -4.75    0.95 ]
 [  4.557  -7.912   0.462]
 [  0.89   -1.706  -0.883]
 [  3.122 -10.485   5.462]
 [  1.626  -4.371   3.369]
 [  5.334 -10.162   3.689]
 [ -1.06   -5.123   6.342]
 [  3.363  -6.651   4.901]]
UNIT 0
%@%*+==-==+*****#%%%
#%%+*=+=+=+**+=++*#*
*%%++-=---==+--=-**+
+%#=+-=---=++----+*=
+#*=*-=---+++--=-**=
+##=*-=---***====#*+
+#*=#:---:**=-:-=#**
+##+@--==-%#*+==+#**
+**+%-:--:##++==+###
+*+-#:.:: =-::::=+*#
**+-*..:: :....:=+*#
#*+:-   . ::...:=++*
#*+:-   . ::  .:=++*
#*+:.   . .:...:=++*
#*+:... ..:-::-=****
%*+-:=-:-::=---+#%%#
#*+=-==-=-=++++#@%%#
###+=**+++*#**#%@@%%
%%%%#%%######%%%@@@%
******#******#######
UNIT 1
*++++**##%%@%%##**++
++==+++++++*++++++++
+====++++++*++=+++++
*+=-=====++++==+=+=*
*+=--=-==++==--====*
*=----:--==--::=---*
#=-:.:...:-::::----*
%+-:..   .:...:----#
%+-:..   .:::::=---%
@+=:..   :::.::-:--%
@*=::....--::::----%
@*+-::...::...:--:-@
@+=:.    ..  .:--:-@
%+-..    .:  .:---=@
%+=:.     .   .:::-%
#+=:.   ..:.. .:::-%
#+=-:. ..:::..:----*
*+=--::::--:::-===-*
++===---======++++++
==========+======+==
UNIT 2
-=:.     :-=+++=+--=
-==+-=++=+++*#**#+==
.+++-=++=+++*#***=--
 *++-=++=+**#%#**==-
 #*+-==+++++*##**+=-
 #*+=**#**++*#*++==-
 %#*+**#++==+++==++-
 %#++***==:------+*=
.%#**#**==..::-::=+-
:@%***==-- ...:..=+-
=@%**+=-:-....:..=+-
=@#==-::.: .. .  =+-
+@#=-:...:.:...  =+-
+@%==:.::-:::.:  =+:
+@%+=:.:::.::.:  =+:
=%#+=-::.:.:..:. =+-
=%%#*+====-----:.==-
*@@%%#*#*#**+++=:++-
+####%%%%%##***+=+==
::::::::::::::-:-==+
UNIT 3
*+++++==--=-===+++*#
*+++=++===+=====++*#
*++=-=-:::-----=+=*%
#++=-=:.. ...::-+=*%
%++-.-     ...:-+=*%
%++-.-     ...:-+=*%
@++=:-. .  ...:-==*%
@++=:-. .. :..:-=-*%
@+==::.    ...::=-*%
@===::.   ..:.::--*@
@==-::.   ..:.::--*%
%===--: . .::.::--*@
%====--.. .::.:---*@
#=++++=:-.---:--==*%
#=+**++==:--=--===*#
*=+***+++=+++==+==+*
+=+*##**++***++*+++*
+=+*###**********++*
==+****##*#####**+++
==+++++*********++++
UNIT 4
:...::::.:.......--:
::::::::::.......:-:
:-::::::.:  .  . :-:
:-:::::::-  .    .:.
:-::::---=...    :: 
--:----==+--:. ..:: 
--:--==++*=--... :. 
:--=-=+*#%+==:...:. 
:--+==+##@**+-::.:. 
.. -:=*%%@**=-:..:  
...--+#@@@#*+--:::. 
.  --=#@@@**=----:. 
   :-+#%%%**+====-. 
  .::+####****+++-:.
  .-:-+*+*+**#***=-.
  :-=---=====+++*+=:
  :-++==+======++==:
. .:--::--:::---=--:
:.::--. .... ...::::
..::::...... . ...::
UNIT 5
#*+=--::::======+-=@
#*++===-::+=+=++*++@
*+==--:   --=--=+=+@
====--:.. ::-:::==+@
==++=:..:.:..  .:-=%
==++=-..:.-:. ..:-=%
-=+*+=--==+++++++**%
=++**+==+*#####*####
+***#+=++#%%%%%###%#
+*###*++*%%@@%%%#%%#
=*#*#+++=**%@%*#=**+
=+#**=-=-=+#@#++-=+=
=*%++-:-:--*%+--.-+-
=*%+*+--:-:+*-.. :-.
-*%=+=----.=*-   .: 
:*%-+=---=.=*:   .. 
:*%=*+===+:=*:   .. 
-*#=*+++*#=*%
... [982 more characters in messages.jsonl]
~~~~

### Step 40: Astra

The reverse projections were not recognizable enough to resolve breed identity. I’ll rely only on them as weight structure, and continue the fixed portraits.

```execute
{"networks":["source"],"inputs":"/work/probes/batch09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.06230900436639786, -0.19462530314922333, 0.6644021272659302, 0.3051367998123169, -1.401082992553711, 1.7641278505325317, -0.9273005127906799, -1.2844276428222656], [4.7835612297058105, -0.4277071952819824, -0.6969435214996338, -1.7934434413909912, 3.802596092224121, -4.276018142700195, -4.806519985198975, -1.7505607604980469], [4.934288501739502, -0.990272045135498, -0.4807721674442291, -1.338361144065857, 4.034300327301025, -3.940267324447632, -5.394815921783447, -2.151230573654175], [-0.10857698321342468, -0.24107150733470917, 0.14760851860046387, 2.2766261100769043, -2.297123908996582, 2.302945375442505, -2.568607807159424, -2.766012191772461], [-1.2049697637557983, -0.35800307989120483, -0.40059468150138855, -0.9583271145820618, 0.24212291836738586, -0.699741542339325, 1.3367514610290527, 0.2398713231086731], [-0.09288644790649414, 0.3509865999221802, 0.40555375814437866, -0.11951973289251328, -0.7989267110824585, 0.610346257686615, -0.4414687752723694, -0.6324054598808289], [-1.4889322519302368, -1.0302876234054565, 0.6067202091217041, -1.1459591388702393, 0.7108756303787231, -0.6969415545463562, 0.698879063129425, 1.2641023397445679], [-1.1629592180252075, -0.11399902403354645, 0.5542594790458679, -0.9781883955001831, -0.28576740622520447, -0.1619952917098999, 0.6076605916023254, 0.7773662209510803], [1.0344122648239136, 0.6240851283073425, -1.023322343826294, 1.9335119724273682, -1.8972707986831665, 0.9970550537109375, -2.589062452316284, -2.0505306720733643], [4.227457523345947, -0.699196457862854, -1.5338027477264404, -0.2648426294326782, 2.62996506690979, -3.0925421714782715, -4.213479995727539, -1.4833437204360962], [3.8471646308898926, 0.2511231303215027, -0.23908346891403198, -1.519010305404663, 2.8473927974700928, -2.737321376800537, -3.818033456802368, -1.5722930431365967], [-0.3546159267425537, 0.15905514359474182, 0.27160006761550903, 0.20984813570976257, -0.998665988445282, 0.8245848417282104, -0.2744514048099518, -0.8767121434211731], [-1.4029589891433716, -0.6068867444992065, -1.1448582410812378, -0.33317479491233826, 0.0738169327378273, -1.394514799118042, 1.3546371459960938, 0.708634614944458], [0.8773258924484253, 0.5392385721206665, 0.9334354996681213, 0.4228687882423401, -1.2852708101272583, 2.0674808025360107, -2.7186660766601562, -2.3093953132629395], [-0.29050904512405396, -1.8976119756698608, -2.9010725021362305, 2.8716371059417725, -1.933099389076233, -0.9370743036270142, -1.0732616186141968, 1.6927030086517334], [-3.3526947498321533, 0.18729813396930695, 0.5130150318145752, -2.2339870929718018, -0.6486565470695496, 1.4720615148544312, 2.9736108779907227, -1.6689890623092651]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 50 of 90; tool time used 116 s of 3600 s]
~~~~

### Step 41: Astra

Fixed portrait variants 20–21.

```execute
{"networks":["source"],"inputs":"/work/probes/batch10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.45110219717025757, 0.355444073677063, 1.1727620363235474, -0.3732583224773407, -1.08414888381958, 1.1795581579208374, -0.7507332563400269, -0.8025433421134949], [-2.8291032314300537, -2.0605008602142334, 0.2953683137893677, 0.29832181334495544, 0.011940723285079002, 1.0314353704452515, 0.41196301579475403, -1.2002533674240112], [-1.0044232606887817, -0.9712679386138916, 0.2061692476272583, 0.014391016215085983, 0.7060222029685974, -0.9470862150192261, -0.18524831533432007, 0.6138715744018555], [-0.8058466911315918, 0.3771153688430786, 0.34512707591056824, -0.5962280631065369, -0.5182103514671326, 0.900197446346283, 0.5996723771095276, -1.3832311630249023], [-1.4809294939041138, -0.7417325973510742, 0.003566525876522064, -1.1961870193481445, 0.19105269014835358, -0.9450684189796448, 1.1682227849960327, 1.2799521684646606], [0.7753422856330872, 0.295482337474823, -0.2998974323272705, 0.7145995497703552, -1.056517243385315, 0.8977143168449402, -1.3814846277236938, -1.3302159309387207], [-1.7738971710205078, -0.6409077048301697, -0.6340734958648682, -0.28298506140708923, 0.49042701721191406, -2.625077486038208, 0.8533468246459961, 2.2887356281280518], [-0.7334677577018738, -0.07984036952257156, -1.1779506206512451, -0.978537380695343, 0.5669434070587158, -1.2113842964172363, 1.383882999420166, -0.5836656093597412], [-0.8642033934593201, -0.5264493227005005, 0.8588579297065735, 1.3292115926742554, -1.8975378274917603, 1.9482110738754272, -1.7877683639526367, -1.4677226543426514], [3.3821191787719727, -2.174403190612793, -2.480527639389038, 0.9667002558708191, 2.033174514770508, -3.230020761489868, -3.6914777755737305, 0.050708282738924026], [2.136018991470337, -1.2634227275848389, -0.2216617465019226, -0.026097647845745087, 1.944964051246643, -2.183295726776123, -3.1341161727905273, -1.1374720335006714], [0.3560749292373657, 0.5966929793357849, -1.128036379814148, 0.5360898971557617, -0.2724730968475342, -0.8117310404777527, -0.18931913375854492, -0.8303083181381226], [-0.10372279584407806, 0.9632641077041626, -0.9933392405509949, 1.1063799858093262, -0.5359331965446472, -0.6763712167739868, -0.4578843414783478, -1.2213808298110962], [1.1860568523406982, 0.5187241435050964, 0.143476665019989, 1.1028313636779785, -2.0989370346069336, 2.144686698913574, -3.4051990509033203, -2.2983956336975098], [-0.693463146686554, -1.7267510890960693, -4.4932475090026855, 4.645205020904541, -3.8548712730407715, -0.7415516376495361, -1.2819621562957764, 1.7463436126708984], [-1.1208328008651733, -0.4128957986831665, 0.5643268823623657, -0.8387424945831299, -0.30619052052497864, -0.006485987454652786, 0.5080003142356873, 0.8506349325180054]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 49 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 42: Astra

Fixed portrait variants 22–23.

```execute
{"networks":["source"],"inputs":"/work/probes/batch11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.4589770436286926, 0.47358542680740356, 0.25484344363212585, -0.39868494868278503, -0.2583789527416229, 0.5297622680664062, -0.4361722767353058, -0.930259108543396], [3.56878399848938, -0.808242917060852, 0.019843321293592453, -0.728568434715271, 2.4688241481781006, -2.0483973026275635, -4.581636428833008, -1.7882423400878906], [5.336849212646484, -0.881665825843811, -2.5882701873779297, 1.0337941646575928, 2.1555449962615967, -2.994495391845703, -5.869570732116699, -2.657947063446045], [0.34197545051574707, 0.8101127743721008, -1.1900595426559448, 0.34450095891952515, 0.18387238681316376, -1.2223267555236816, -0.12478159368038177, -1.200804352760315], [-0.8467397093772888, 0.22067849338054657, -1.1827865839004517, -0.42332279682159424, 0.07435262948274612, -0.9624322652816772, 1.357285499572754, -0.9300758838653564], [0.946553647518158, 1.9562478065490723, -0.2286108434200287, 1.0887290239334106, -1.2640583515167236, 0.7599173188209534, -2.006232261657715, -2.8794898986816406], [0.7323921322822571, -0.982991099357605, -3.170055866241455, 2.798799991607666, -2.006114959716797, -0.7523193359375, -1.4507217407226562, 0.4093110263347626], [0.0017569921910762787, 0.5704912543296814, -0.15927505493164062, -0.4637480676174164, 0.1315740942955017, -0.06958050280809402, 0.2023068368434906, -1.0687236785888672], [-1.127758502960205, -0.12370787560939789, -0.12924844026565552, 0.36063820123672485, -0.7322420477867126, 0.7366206645965576, 0.2238474190235138, -1.0416772365570068], [4.656805038452148, -0.43799519538879395, -0.5119834542274475, -1.3760639429092407, 3.3265318870544434, -3.3222599029541016, -4.996835231781006, -1.98799729347229], [4.55762243270874, -1.5517401695251465, -1.0002245903015137, -0.8768492341041565, 3.4518563747406006, -3.9630632400512695, -4.845691680908203, -1.572702407836914], [-2.697375774383545, -1.6419005393981934, 0.8037888407707214, 0.5506623983383179, -0.9468072652816772, 0.7590129375457764, -0.17387491464614868, 0.44145864248275757], [-3.8938443660736084, -0.9770351648330688, 0.8361198306083679, -0.7851135730743408, -0.9798456430435181, -0.5880782008171082, 1.4911667108535767, 2.3603463172912598], [2.4023702144622803, 1.2222305536270142, -0.2851087152957916, 0.1543782651424408, -0.13310852646827698, 0.5647841691970825, -2.8099091053009033, -2.6099767684936523], [-2.9149060249328613, -0.7014949321746826, -0.036316610872745514, -0.2401086390018463, -0.5739999413490295, -1.5463787317276, 1.477954387664795, 2.6426939964294434], [-0.2748330533504486, 0.14593933522701263, 1.0481915473937988, 0.8498364090919495, -2.3102188110351562, 2.0904486179351807, -2.4859366416931152, -1.4261399507522583]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 48 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 43: Astra

Fixed portrait variants 24–25.

```execute
{"networks":["source"],"inputs":"/work/probes/batch12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.3562188148498535, 0.8664905428886414, -1.3213433027267456, 0.6704541444778442, -0.4439029395580292, -0.5406496524810791, -1.2549283504486084, -1.3380627632141113], [0.3621407151222229, -0.4889940619468689, 0.3872370719909668, -0.6971353888511658, 0.16255754232406616, -0.21150943636894226, -0.6266846060752869, 0.37201687693595886], [2.899507999420166, -0.15797054767608643, -0.7956857085227966, -0.9030598998069763, 2.0902388095855713, -2.651780366897583, -2.5846259593963623, -1.0738575458526611], [-0.06637415289878845, 0.4691394567489624, 0.03960321843624115, -0.695336639881134, -0.03185896575450897, 0.012683168053627014, 0.27849942445755005, -0.6585314273834229], [-4.549367427825928, -2.124879837036133, 2.0566675662994385, -1.0513744354248047, -2.1286251544952393, 0.18362753093242645, 0.6978254318237305, 3.6805481910705566], [-0.7718870043754578, 0.10804402083158493, 0.04996231198310852, 0.5255392789840698, -0.8736098408699036, 0.8819427490234375, -0.1908206343650818, -1.2786076068878174], [-2.4788920879364014, -0.5141881108283997, -0.3778887391090393, 0.09195596724748611, -0.3559741973876953, -1.067882776260376, 1.0920989513397217, 1.5570204257965088], [-2.3529207706451416, -0.412486732006073, -1.749151349067688, -1.2013765573501587, 0.03856595605611801, -0.9535984396934509, 3.1794862747192383, -1.0451117753982544], [-1.2886499166488647, -1.0660871267318726, 1.0899213552474976, 1.809815526008606, -1.98957097530365, 2.3956475257873535, -2.2649013996124268, -1.9759430885314941], [3.0557453632354736, 0.35490643978118896, -1.6510107517242432, -0.46104511618614197, 1.1518871784210205, -2.0099730491638184, -2.1910574436187744, -1.434664011001587], [2.1712353229522705, -1.3634823560714722, -0.9246598482131958, -1.0391184091567993, 2.335327625274658, -2.782388687133789, -1.6987205743789673, 0.3625074326992035], [-0.18130329251289368, 0.9230421781539917, -0.8933366537094116, 0.7942739725112915, -0.6000367403030396, -0.7598550319671631, -0.15623030066490173, -0.7016552686691284], [-0.23579810559749603, 0.15580561757087708, -0.979895293712616, -0.5992863178253174, 0.4601966142654419, -1.266635775566101, 0.7393733263015747, -0.34061551094055176], [-0.3516170382499695, -0.11528164148330688, 1.0513981580734253, 0.04131891578435898, -1.2828059196472168, 1.4117687940597534, -1.204490065574646, -0.78449946641922], [-1.3537650108337402, -0.7272061705589294, -3.111814260482788, 3.5581114292144775, -2.7330920696258545, -0.6971859931945801, -0.39221858978271484, 0.7837100028991699], [-2.8957512378692627, -0.3607104420661926, 0.09700876474380493, -1.529339075088501, -0.040193475782871246, -1.4022237062454224, 2.067168951034546, 1.792598843574524]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 47 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 44: Astra

Fixed portrait variants 26–27.

```execute
{"networks":["source"],"inputs":"/work/probes/batch13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.22770990431308746, 0.4230835437774658, 0.8740358948707581, -0.6999623775482178, -0.5797840356826782, 1.237255573272705, -0.7653777003288269, -1.0647122859954834], [2.0838916301727295, -0.43405020236968994, -0.1294507384300232, -0.9193158149719238, 1.477184772491455, -1.1699639558792114, -1.9032046794891357, -0.32173973321914673], [3.1551175117492676, -1.1276644468307495, -1.4945509433746338, -0.3342086970806122, 1.736464262008667, -2.4107918739318848, -2.62555193901062, -0.8469271063804626], [0.12571027874946594, 0.2027381956577301, -0.18108293414115906, -0.6179311871528625, 0.30015072226524353, -0.571774423122406, 0.16376638412475586, -0.022782936692237854], [-0.8182762861251831, 0.5168408155441284, -1.0519813299179077, 0.34845396876335144, -0.40678974986076355, -0.6256618499755859, 0.6932931542396545, -0.8609089851379395], [0.45844417810440063, 0.4475162625312805, 0.825705349445343, -0.3210349380970001, -0.9071800112724304, 1.3183482885360718, -1.3745163679122925, -1.2261953353881836], [-2.718968152999878, -1.2789249420166016, -0.33740004897117615, -0.08006611466407776, -0.7444261908531189, -1.4709359407424927, 1.3652257919311523, 2.787327289581299], [-0.7983975410461426, 0.2600254714488983, 0.21263787150382996, -0.4042800962924957, -0.2224477082490921, -0.0959949865937233, 0.34360989928245544, -0.019974343478679657], [-0.44760388135910034, 0.5059157609939575, -0.4577707350254059, 0.501521110534668, -0.5032345056533813, 0.08414071798324585, -0.04408341273665428, -1.0943101644515991], [3.4106788635253906, -0.9388217329978943, -0.4096086621284485, -1.3546466827392578, 3.0594279766082764, -3.16591739654541, -3.3907108306884766, -0.6715003252029419], [2.8318700790405273, -0.6976216435432434, -0.6576389074325562, -1.1759649515151978, 2.2842142581939697, -2.6608240604400635, -2.411139726638794, -0.5539839267730713], [0.9130780696868896, 0.7051821351051331, -0.798352837562561, 0.0164608396589756, 0.08271021395921707, -0.7539903521537781, -0.4813174307346344, -0.9025630950927734], [-2.187898874282837, 0.2888195812702179, -0.012816987931728363, -0.6387037038803101, -0.47396814823150635, -0.9340694546699524, 1.3812689781188965, 1.1079965829849243], [0.8233789801597595, 0.8870073556900024, -1.1277908086776733, 2.311206579208374, -2.3061680793762207, 1.1667159795761108, -2.3671929836273193, -2.4642395973205566], [0.02154698222875595, -0.24321602284908295, -1.7269476652145386, 0.8936441540718079, -0.741397500038147, -1.3871458768844604, 0.008606620132923126, 0.6473391652107239], [-1.710903286933899, 0.012401990592479706, 0.5851944088935852, -0.8739466071128845, -0.6764864325523376, 0.08453923463821411, 0.9469819068908691, 0.4807118773460388]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 46 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 45: Astra

Fixed portrait variants 28–29.

```execute
{"networks":["source"],"inputs":"/work/probes/batch14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7386705279350281, -0.5684593915939331, -0.8939599990844727, 4.220761775970459, -4.6502766609191895, 3.6911966800689697, -5.624956130981445, -3.3675730228424072], [0.878526508808136, -1.2281193733215332, -1.76438307762146, 2.6382622718811035, -1.730068325996399, 1.2081408500671387, -2.096050262451172, -1.7811899185180664], [-0.17881499230861664, -1.839356541633606, 0.557788074016571, -0.5196306109428406, 2.131159543991089, -2.0629305839538574, -1.3216886520385742, 0.4753088355064392], [-1.9963635206222534, -0.5353789329528809, 0.3395330011844635, 0.021761417388916016, -1.0662055015563965, 0.08073171973228455, 0.39158451557159424, 1.1187832355499268], [-0.46960949897766113, 0.5342236757278442, -0.6718711256980896, 0.5538784265518188, -0.5998390316963196, 0.07032428681850433, 0.12432888895273209, -1.3110250234603882], [0.6632658839225769, 0.5889153480529785, -1.6572226285934448, 2.2646238803863525, -1.6790001392364502, 0.5402917861938477, -1.6247272491455078, -2.2085399627685547], [0.9535021185874939, -1.7476428747177124, -3.537682294845581, 2.473639488220215, -1.5964525938034058, -1.5513832569122314, -1.4267021417617798, 1.2758182287216187], [-0.9284653067588806, 0.04468059539794922, -0.6894320845603943, -1.149871826171875, 0.5932435393333435, -1.1396914720535278, 1.318363070487976, -0.07055636495351791], [1.2650395631790161, 1.1826802492141724, -0.0064081475138664246, 0.49147239327430725, -0.9751678109169006, 0.9512874484062195, -2.259185314178467, -2.2222983837127686], [4.76509952545166, -0.06185741722583771, -0.13642066717147827, -1.6623739004135132, 3.8664023876190186, -3.831737995147705, -5.3108110427856445, -2.381444215774536], [4.197507858276367, -1.1615192890167236, -0.6460029482841492, -1.1392525434494019, 3.3838469982147217, -3.5213534832000732, -4.444103240966797, -1.380732774734497], [0.48245441913604736, 0.5457795262336731, 0.5436215996742249, -0.25314459204673767, -0.7355489730834961, 0.8533011078834534, -1.2026604413986206, -1.0802103281021118], [-4.1957879066467285, -0.8341034650802612, 0.8314220905303955, -0.7819757461547852, -1.503603219985962, -0.94683438539505, 1.6016732454299927, 3.2799038887023926], [1.7159441709518433, 0.2807483673095703, -0.30167147517204285, 1.4931485652923584, -1.6181613206863403, 1.9110468626022339, -3.4914815425872803, -2.5418806076049805], [-0.9228739142417908, -0.5010522603988647, -1.4110405445098877, 1.4849274158477783, -1.580412745475769, -0.4222545027732849, 0.23206943273544312, 0.5284304022789001], [-2.9678423404693604, -0.22494523227214813, 1.2014375925064087, -1.8144633769989014, -0.9251989722251892, -0.03938595578074455, 1.6285920143127441, 1.3800294399261475]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 45 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 46: Astra

Fixed portrait variants 30–31.

```execute
{"networks":["source"],"inputs":"/work/probes/batch15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.707379937171936, -0.3382100462913513, -1.0691633224487305, 3.9370622634887695, -4.366849422454834, 3.233156204223633, -5.032639503479004, -3.0792136192321777], [4.717073917388916, -0.29239577054977417, -0.6121349930763245, -1.470421552658081, 3.5266571044921875, -3.6994872093200684, -4.872476100921631, -2.00697660446167], [4.753905296325684, -0.05963542312383652, -2.282101631164551, 0.5041313171386719, 1.7579636573791504, -2.6451263427734375, -4.837310791015625, -2.3297276496887207], [-2.6673126220703125, -1.1619123220443726, 0.12342703342437744, 0.19131553173065186, -0.7266324758529663, 1.4455821514129639, 0.7436662316322327, -1.477300763130188], [-1.7214951515197754, 0.6742454171180725, -0.22869202494621277, -1.2873036861419678, 0.10660304874181747, -0.15132497251033783, 1.7960205078125, -1.0535255670547485], [-0.9669488668441772, 0.8753316402435303, 1.3070311546325684, -0.48692837357521057, -1.2171789407730103, 1.4568006992340088, -0.34290042519569397, -1.5901983976364136], [0.7040529251098633, -1.2423384189605713, -3.190347909927368, 2.533386468887329, -1.5827019214630127, -1.5407356023788452, -1.5280399322509766, 1.1954658031463623], [-1.0044068098068237, -0.402668297290802, -0.46961066126823425, -0.2933509051799774, -0.29288914799690247, -0.7396986484527588, 0.8566882610321045, 0.8776105046272278], [0.4802083373069763, 0.14553311467170715, 0.8031502366065979, -0.05081965774297714, -1.2535890340805054, 1.6134682893753052, -1.658098816871643, -1.1716055870056152], [3.492464780807495, -0.6337088346481323, -1.4496241807937622, 0.1333388090133667, 1.5417630672454834, -1.8831130266189575, -3.498784065246582, -1.2126104831695557], [2.3374345302581787, -0.7598138451576233, -1.2897732257843018, -0.42198050022125244, 1.3920693397521973, -1.950026512145996, -1.6002962589263916, -0.18322932720184326], [-0.5930345058441162, -0.26151740550994873, 1.480513334274292, -0.3977923095226288, -1.3731834888458252, 1.7589541673660278, -1.1033174991607666, -0.6390829682350159], [-0.6452315449714661, -0.24414683878421783, -0.8807035088539124, -0.8039579391479492, 0.7194319367408752, -1.3449618816375732, 0.9415018558502197, 0.04571625217795372], [0.025372453033924103, 0.14798076450824738, 1.2153558731079102, 0.2762611210346222, -1.7163842916488647, 2.134023427963257, -2.136073589324951, -1.5477427244186401], [-2.497980833053589, -1.693580150604248, -1.6925914287567139, 1.8806109428405762, -1.7401103973388672, -1.1916606426239014, 0.5196287035942078, 2.951329231262207], [-1.027055263519287, 0.08532042801380157, 0.3285202383995056, -0.9519537091255188, -0.3345743417739868, 0.35188305377960205, 0.8645224571228027, -0.21011289954185486]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 44 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 47: Astra

Fixed portrait variants 32–33.

```execute
{"networks":["source"],"inputs":"/work/probes/batch16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7251294255256653, 0.6379481554031372, -0.3518928587436676, -0.17294147610664368, 0.03046608716249466, -0.24887318909168243, -0.4055149555206299, -0.9698049426078796], [3.641636610031128, -0.610054075717926, -1.6514605283737183, -0.06394870579242706, 1.8224711418151855, -2.521437644958496, -3.258314371109009, -1.5802737474441528], [2.0197463035583496, 0.08072496950626373, -1.1184520721435547, 0.6398583650588989, 0.13059526681900024, -0.6142814755439758, -2.1670358180999756, -1.5337281227111816], [-0.6596174240112305, 0.1401727795600891, -0.6262363195419312, -1.0039681196212769, 0.2929800748825073, -0.5898204445838928, 1.1949563026428223, -0.6005342602729797], [-1.304802656173706, 0.5134313702583313, -0.1594543755054474, -0.7329682111740112, -0.056118741631507874, -0.6992692947387695, 1.194725513458252, -0.03317920118570328], [1.143220067024231, 0.5664001703262329, -0.18022793531417847, 1.2047390937805176, -1.8003997802734375, 1.6498398780822754, -2.815208911895752, -2.1777493953704834], [-2.7318875789642334, -0.6729130744934082, -0.2956770658493042, -0.1158154234290123, -0.826509416103363, -1.6626386642456055, 1.468447208404541, 2.751817464828491], [-1.7458007335662842, -0.7753580808639526, 0.6253483295440674, 1.4205949306488037, -1.7885977029800415, 2.323793888092041, -1.0874159336090088, -2.2583911418914795], [-0.8153087496757507, 0.16913539171218872, -0.19450873136520386, 0.4143221080303192, -0.7619013786315918, 0.3010551631450653, 0.10173480957746506, -0.5852494835853577], [4.764379978179932, 0.22664836049079895, -0.7219690084457397, -1.673073172569275, 3.7689547538757324, -4.565906047821045, -4.908483982086182, -2.3332834243774414], [4.210348129272461, -0.4623703956604004, -2.6103551387786865, 0.2976638078689575, 1.8035329580307007, -3.0599594116210938, -3.6204564571380615, -1.4954731464385986], [0.5223601460456848, 0.5614435076713562, 0.3532327115535736, 0.3929379880428314, -1.0117236375808716, 1.1640403270721436, -1.4980610609054565, -1.6125489473342896], [-1.1115785837173462, 0.9472081065177917, 0.5909414291381836, -0.2431163489818573, -0.7369112372398376, 0.558037519454956, 0.2633156180381775, -1.3597922325134277], [0.3913169503211975, 0.796025276184082, 0.10934444516897202, -0.29563412070274353, -0.16197501122951508, 0.13434909284114838, -0.4342860281467438, -1.0540741682052612], [-2.674607992172241, -0.6915306448936462, -0.27070513367652893, 0.09312132745981216, -0.6279575228691101, -1.4002900123596191, 1.1772875785827637, 2.387726306915283], [0.5285468697547913, 0.030905142426490784, -0.1300741732120514, 0.9766858220100403, -1.2658601999282837, 1.3629056215286255, -1.303907871246338, -1.6728535890579224]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 43 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 48: Astra

Fixed portrait variants 34–35.

```execute
{"networks":["source"],"inputs":"/work/probes/batch17.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6266390681266785, 0.5238632559776306, 0.04495256394147873, -0.24173405766487122, -0.1375371664762497, 0.21351993083953857, -0.5736678242683411, -0.8110737204551697], [3.245563507080078, 0.16520357131958008, 0.08321594446897507, -1.456992506980896, 2.66031813621521, -2.4052324295043945, -3.3680262565612793, -1.4583518505096436], [-0.7788149118423462, -1.7141577005386353, 0.19666659832000732, -1.266588568687439, 0.8555859327316284, -1.5253126621246338, 0.3028329908847809, 1.8531255722045898], [0.4664633870124817, 1.342299222946167, -1.6727643013000488, 1.3863401412963867, -0.6612228751182556, -0.8508274555206299, -0.8260594606399536, -2.07004714012146], [-1.0979063510894775, 0.3929100036621094, -1.1419258117675781, -0.38813701272010803, -0.12562204897403717, -0.6947936415672302, 1.5051652193069458, -1.209343671798706], [-1.5195752382278442, -1.6775816679000854, 1.6777238845825195, 1.0922282934188843, -2.028557300567627, 2.528472661972046, -2.038372039794922, -1.0791693925857544], [-3.290961503982544, -0.2995697855949402, -0.7538004517555237, 0.41731107234954834, -1.8086875677108765, 0.11747130751609802, 2.2232825756073, 0.31296563148498535], [0.4631776809692383, 0.9265073537826538, -2.2575931549072266, 2.3803791999816895, -1.7347114086151123, -0.4025627076625824, -1.1359280347824097, -1.779812216758728], [0.2691883444786072, -0.08844000101089478, 0.9261439442634583, 0.12720763683319092, -1.326775074005127, 1.934888482093811, -1.4621880054473877, -1.4175280332565308], [3.919710874557495, -1.3151460886001587, -1.4686306715011597, -0.13306818902492523, 2.8910419940948486, -3.3079140186309814, -4.096651077270508, -0.926297664642334], [1.510724663734436, -0.8297868967056274, -2.870929718017578, 1.6889883279800415, -0.5549885630607605, -1.2774574756622314, -1.3631242513656616, -0.027319274842739105], [0.14421647787094116, 0.3978578448295593, -0.03827906399965286, -0.5592932105064392, 0.20810860395431519, -0.2827577292919159, 0.05829796940088272, -0.35103169083595276], [-0.7008358836174011, 0.4545261263847351, -0.49166110157966614, -0.1009119302034378, -0.2494252324104309, -0.22536079585552216, 0.6297938823699951, -0.8960775136947632], [4.107969284057617, 1.933643102645874, -2.0369186401367188, 2.685633897781372, -0.8984788060188293, 0.43573132157325745, -5.632462024688721, -5.084506511688232], [-2.6668009757995605, -1.074042558670044, -0.6084596514701843, 0.49429038166999817, -0.9873320460319519, -1.4175703525543213, 1.0161579847335815, 2.809185743331909], [-2.0210659503936768, -0.28046488761901855, -1.7656675577163696, -0.946505606174469, 0.3453410267829895, -1.22250235080719, 2.6604976654052734, -1.0134553909301758]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 42 of 90; tool time used 117 s of 3600 s]
~~~~

### Step 49: Astra

Fixed portrait variants 36–37.

```execute
{"networks":["source"],"inputs":"/work/probes/batch18.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.14908191561698914, -0.08082851022481918, -0.1314122974872589, 0.853584349155426, -1.3606231212615967, 1.4335802793502808, -0.76357102394104, -1.7216336727142334], [5.268959999084473, 0.17138135433197021, -5.325016975402832, 4.454953670501709, -1.1875336170196533, -1.426074504852295, -6.653640270233154, -3.908949375152588], [3.4626517295837402, 0.3389238119125366, -3.6595261096954346, 2.653094530105591, -1.032381534576416, -0.8167601227760315, -3.839902877807617, -2.5195744037628174], [1.2453100681304932, 0.6291496157646179, 0.6281380653381348, 0.7962399125099182, -1.2581722736358643, 1.893873691558838, -3.232001781463623, -2.548053741455078], [-1.9799885749816895, 0.46769511699676514, 0.49785685539245605, -1.2280114889144897, -0.3897653818130493, -0.740967333316803, 1.070285439491272, 1.1459518671035767], [-2.336725950241089, -0.16621707379817963, 0.5289270281791687, 0.4721762239933014, -1.8637962341308594, 2.0618209838867188, 0.5218401551246643, -2.058962821960449], [-0.7509709000587463, -1.2421787977218628, -3.1794793605804443, 1.8130935430526733, -0.6138984560966492, -2.992130756378174, 0.08553227037191391, 2.6548142433166504], [-0.8749008178710938, 0.12265653163194656, -0.6090207099914551, -0.8134980201721191, 0.100398488342762, -0.5233095288276672, 1.2710992097854614, -0.5234678983688354], [-0.08037470281124115, -0.5912176966667175, 1.2890582084655762, 2.5026142597198486, -3.592132568359375, 3.8163459300994873, -4.781390190124512, -3.128117084503174], [0.8092537522315979, -1.8407797813415527, 0.8721872568130493, -0.7549794316291809, 2.421332597732544, -2.132218599319458, -2.3824453353881836, 0.08759690821170807], [4.022727012634277, -0.9831662178039551, -1.4921475648880005, 0.06929050385951996, 1.8320740461349487, -2.1781978607177734, -4.161961555480957, -1.4423500299453735], [-0.5239239931106567, 0.132350355386734, 0.3835007846355438, -0.7905353307723999, -0.19707326591014862, -0.1471964716911316, 0.14000597596168518, 0.422556608915329], [0.48727089166641235, 0.7445871233940125, -1.4567533731460571, 0.8138901591300964, -0.1495649814605713, -1.0301891565322876, -0.48191481828689575, -1.205936312675476], [1.0345649719238281, 0.2369907647371292, 1.3175004720687866, 0.7481615543365479, -1.6469365358352661, 2.7984695434570312, -3.8667120933532715, -2.771740198135376], [-0.6969100832939148, -1.9554080963134766, -2.613535165786743, 3.276028633117676, -2.709933280944824, -0.4600565433502197, -1.511214017868042, 2.0112075805664062], [-1.326926589012146, -0.2693753242492676, 0.31114035844802856, 0.17000630497932434, -1.2863675355911255, 0.5745282173156738, 0.11991340667009354, 0.1706448197364807]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 41 of 90; tool time used 118 s of 3600 s]
~~~~

### Step 50: Astra

Fixed portrait variants 38–39.

```execute
{"networks":["source"],"inputs":"/work/probes/batch19.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.968792736530304, 0.7143786549568176, -0.11703083664178848, -0.2641763687133789, 0.01996077224612236, 0.06721009314060211, -0.7595166563987732, -1.0815937519073486], [4.903619289398193, -1.2309658527374268, -0.5263309478759766, -2.0444769859313965, 4.724517822265625, -5.102155685424805, -4.98295783996582, -1.2688897848129272], [-0.14135947823524475, -1.2243658304214478, 0.9161492586135864, -0.6938122510910034, 0.6752176284790039, -0.5517081022262573, -1.0012314319610596, 0.7217257022857666], [0.27566927671432495, -0.2834240198135376, 1.8972232341766357, 0.047864317893981934, -1.7392584085464478, 2.987736701965332, -2.7957348823547363, -2.0121219158172607], [-3.9251255989074707, 0.41161370277404785, 0.13682608306407928, -2.988879442214966, 0.016599668189883232, 1.0646988153457642, 3.7766947746276855, -1.7422800064086914], [2.0341036319732666, 0.23299890756607056, -1.4585422277450562, 3.103440046310425, -2.508629322052002, 1.9893232583999634, -4.554393768310547, -3.3578264713287354], [-0.7626233696937561, -0.715408444404602, -3.553704261779785, 3.834665298461914, -2.83617901802063, -0.9768073558807373, -0.8575780391693115, 0.9756101369857788], [-2.335891008377075, -0.5422086119651794, 1.1698765754699707, -0.9807042479515076, -1.074453353881836, 0.1608823984861374, 0.7086442112922668, 1.4408267736434937], [0.7384464740753174, 0.4183063507080078, 1.4026738405227661, 1.9490244388580322, -3.3558197021484375, 3.840879201889038, -5.259016036987305, -3.6286075115203857], [4.343642234802246, 0.2815443277359009, -0.6432104706764221, -1.5947871208190918, 2.9873321056365967, -3.2937827110290527, -4.149918556213379, -2.0720889568328857], [1.3893381357192993, -2.098996877670288, 0.6030334830284119, -0.7089135646820068, 2.8462650775909424, -2.6576573848724365, -2.7528066635131836, -0.07510440051555634], [-0.6186665296554565, -0.5462397336959839, 1.8088597059249878, -0.48784691095352173, -1.5754272937774658, 2.092954635620117, -1.4319026470184326, -0.5738528966903687], [-0.4465487599372864, -0.41427475214004517, -1.8277353048324585, -0.11463568359613419, 0.3982483744621277, -1.9679943323135376, 0.8407585620880127, 0.2653082013130188], [0.7177590727806091, 0.3630256652832031, 0.37308526039123535, 0.7096834182739258, -1.6723597049713135, 1.7625964879989624, -2.3954100608825684, -1.7670189142227173], [-0.49081552028656006, -1.738481044769287, -4.912639617919922, 5.5522589683532715, -4.330280780792236, -0.619064450263977, -2.189263343811035, 1.551883578300476], [-0.5775750279426575, -0.026942715048789978, 0.9384061694145203, 0.5939858555793762, -1.4799052476882935, 1.8269020318984985, -1.1158974170684814, -1.4897795915603638]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 40 of 90; tool time used 118 s of 3600 s]
~~~~

### Step 51: Astra

Fixed portrait variants 40–41.

```execute
{"networks":["source"],"inputs":"/work/probes/batch20.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.7220852375030518, 0.8927631378173828, -1.430673599243164, 2.3938589096069336, -2.15840744972229, 0.6266081929206848, -2.3194074630737305, -2.100618600845337], [-1.0480806827545166, -1.5230215787887573, 0.530440092086792, 0.24437779188156128, 0.8361726403236389, -0.6292650699615479, -0.7867674827575684, 0.29027828574180603], [0.20650021731853485, -0.5396438837051392, 0.15990793704986572, -0.26932501792907715, -0.10019493103027344, -0.09692707657814026, -0.49464383721351624, 0.3065326511859894], [0.7051807045936584, 0.21749091148376465, 0.6966124773025513, 1.1599817276000977, -1.6228944063186646, 2.1236915588378906, -2.829617738723755, -2.4676122665405273], [-4.036395072937012, -0.11085155606269836, 0.7465816736221313, -1.5206481218338013, -0.9793022274971008, -1.4841042757034302, 2.136575222015381, 3.1789002418518066], [0.6788860559463501, 0.4843965768814087, -1.2089213132858276, 1.5665916204452515, -1.8565961122512817, 0.43234917521476746, -1.6158599853515625, -1.1650539636611938], [0.862481951713562, -0.7820079922676086, -2.077237367630005, 0.718393087387085, 0.43816593289375305, -2.3873043060302734, -0.6784207224845886, 0.8054787516593933], [-0.021391507238149643, 0.27667587995529175, -1.5612457990646362, 0.5087966322898865, -0.3570757210254669, -1.2000740766525269, 0.34874144196510315, -0.537171483039856], [0.8608868718147278, -0.05180838704109192, -0.9101836681365967, 2.9385647773742676, -3.390707492828369, 2.463038444519043, -3.97004771232605, -2.5445566177368164], [2.203927516937256, -0.2500873804092407, -0.13134637475013733, -0.847459077835083, 1.691656470298767, -1.713303804397583, -2.3164608478546143, -0.8066922426223755], [3.0957555770874023, -2.268932580947876, -0.9691368937492371, -0.17654341459274292, 2.8329524993896484, -3.0194594860076904, -3.376997470855713, -0.11262102425098419], [-0.005823120474815369, -0.014836777001619339, -0.11286462098360062, -0.8361340165138245, 0.43509945273399353, -0.703159511089325, 0.22378644347190857, 0.33656764030456543], [0.4105565547943115, 0.818117618560791, -0.9372068047523499, 1.4441580772399902, -1.2176562547683716, 0.3638542592525482, -1.228651762008667, -1.772159457206726], [0.4306298494338989, 0.7008587718009949, 0.6926010847091675, -0.6965910196304321, -0.28733059763908386, 0.6614303588867188, -0.8746664524078369, -0.9298694729804993], [-1.4214869737625122, -0.7482312321662903, -3.37579607963562, 4.238180637359619, -3.7712368965148926, -0.32515475153923035, -0.8038365244865417, 0.9692389965057373], [-1.3289040327072144, 0.4265879988670349, 0.8331254124641418, -0.6156207919120789, -0.7712610363960266, 0.2703752815723419, 0.4193626046180725, 0.10285753011703491]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 39 of 90; tool time used 119 s of 3600 s]
~~~~

### Step 52: Astra

Fixed portrait variants 42–43.

```execute
{"networks":["source"],"inputs":"/work/probes/batch21.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8739547729492188, 1.1381887197494507, -0.8381035923957825, 0.7579498887062073, -0.500409722328186, -0.14683054387569427, -1.2106232643127441, -1.7043777704238892], [3.7137811183929443, -1.0609080791473389, -1.1542041301727295, 0.2557375431060791, 1.790193796157837, -1.7944694757461548, -4.252346515655518, -1.3256515264511108], [4.691401481628418, -1.9999792575836182, -0.5973056554794312, -1.397792100906372, 4.504891872406006, -4.57302713394165, -4.982782363891602, -0.9732049107551575], [0.6578038334846497, 0.6267648935317993, -1.2403130531311035, 0.029415123164653778, 0.37351423501968384, -1.2594246864318848, -0.12198974192142487, -1.2309414148330688], [-0.6521044969558716, 0.3368431329727173, -0.32656070590019226, -1.0290894508361816, 0.29678845405578613, -0.5523800253868103, 1.0295987129211426, -0.5337590575218201], [-0.4094269871711731, -0.2987516522407532, 1.6406004428863525, -0.26171502470970154, -1.5390342473983765, 2.00488543510437, -1.6067827939987183, -0.8587777614593506], [-2.1050326824188232, -0.7023809552192688, -0.9613922238349915, 1.1344021558761597, -1.4083830118179321, -1.18646240234375, 0.5983331203460693, 2.388777732849121], [-2.14007830619812, -0.22467000782489777, -0.15759962797164917, 0.022088579833507538, -0.6097217202186584, 0.43995586037635803, 1.09445059299469, -0.6605185866355896], [0.20841895043849945, 0.4796093702316284, 1.3051754236221313, -0.32930606603622437, -1.051276683807373, 1.8645755052566528, -1.652029275894165, -1.669851541519165], [3.1952569484710693, -1.5250974893569946, 0.14744259417057037, -1.374021053314209, 3.2562522888183594, -2.6635212898254395, -3.5254170894622803, -0.4400731325149536], [4.677320957183838, -0.646457314491272, -0.13192835450172424, -1.1963900327682495, 3.405087471008301, -2.8146886825561523, -5.37623405456543, -2.38771390914917], [0.1851678341627121, 0.5067505836486816, -0.33151763677597046, 1.2965023517608643, -1.589768648147583, 0.8511611819267273, -1.427531123161316, -1.5608201026916504], [-1.8507390022277832, -0.8245182037353516, 0.6581608653068542, -0.920578122138977, -0.5211356282234192, -0.43568456172943115, 0.7415695190429688, 1.799789309501648], [0.6972545385360718, 0.7861156463623047, 0.7052929997444153, -0.3767959177494049, -0.7418192028999329, 1.0777403116226196, -1.54109525680542, -1.4785245656967163], [-2.7523481845855713, -2.198439359664917, -0.6103983521461487, 1.0736652612686157, -1.8883546590805054, -0.9316004514694214, 0.5202982425689697, 3.504570960998535], [-0.6530236601829529, 0.5730262398719788, -1.36178457736969, 0.8916818499565125, -0.6527824997901917, -0.8130311369895935, 0.5571277737617493, -0.9973939061164856]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 38 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 53: Astra

Fixed portrait variants 44–45.

```execute
{"networks":["source"],"inputs":"/work/probes/batch22.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.8208668828010559, 0.3563927412033081, 1.6900960206985474, -1.1085861921310425, -1.0622289180755615, 2.260449171066284, -0.5836876034736633, -1.4044312238693237], [2.8565053939819336, -1.134313941001892, -2.2470529079437256, 0.2798398733139038, 1.6859155893325806, -2.817009210586548, -2.28645396232605, -0.3445199728012085], [-1.2626731395721436, -0.9050245881080627, -2.8247618675231934, 2.4352614879608154, -2.0123026371002197, -0.9601008892059326, 0.4064073860645294, 1.0139646530151367], [-0.5743971467018127, 0.23471508920192719, 0.0843694806098938, -0.5264780521392822, -0.3605521023273468, -0.28528204560279846, 0.34565895795822144, 0.2915399968624115], [0.007592685520648956, 1.3654451370239258, -2.753152847290039, 2.92332124710083, -1.6903607845306396, -0.9263179898262024, -1.070016622543335, -1.9443252086639404], [0.954133927822113, 0.44116348028182983, 0.42086061835289, 0.5688219666481018, -1.5795371532440186, 1.7898547649383545, -2.656094789505005, -1.8630609512329102], [-1.9433631896972656, -1.8759737014770508, -2.3285560607910156, 0.7469577193260193, -0.47297921776771545, -2.4157345294952393, 1.1849157810211182, 2.632049560546875], [-4.205650806427002, 0.28023409843444824, 0.38394027948379517, -2.6997740268707275, -0.545221745967865, 1.6653510332107544, 3.741509199142456, -2.0765957832336426], [-0.22390776872634888, 0.2575247287750244, 0.4254378378391266, -0.6579322814941406, -0.24896889925003052, 0.07795543968677521, -0.15788719058036804, 0.03405757620930672], [3.727037191390991, -0.2959091067314148, -1.0929893255233765, -1.1492880582809448, 2.387702465057373, -2.9095704555511475, -3.0692787170410156, -1.31032133102417], [3.8744122982025146, 0.45047491788864136, -0.8924751281738281, -0.9525666236877441, 2.091992139816284, -2.251688241958618, -3.582076072692871, -1.973018765449524], [0.7748926281929016, 0.7601614594459534, -0.8142204880714417, 1.2689188718795776, -1.351610541343689, 0.43631941080093384, -1.6687496900558472, -1.6143041849136353], [-1.0824488401412964, -0.28783804178237915, -1.5745757818222046, 0.41819846630096436, -0.102922223508358, -1.7839293479919434, 0.8047947287559509, 1.0845016241073608], [-0.3772923946380615, -0.40500593185424805, 0.7784646153450012, 0.6994555592536926, -1.764026165008545, 1.794196367263794, -1.6037065982818604, -1.0603159666061401], [-1.2707558870315552, -1.8848516941070557, -3.638939142227173, 3.5276219844818115, -3.2869515419006348, -1.0009138584136963, -0.4806055426597595, 2.635557174682617], [-0.3166268467903137, 0.16225051879882812, 0.7161614298820496, -0.1019340306520462, -0.7246072888374329, 0.9845954179763794, -0.4506290555000305, -0.8520255088806152]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 37 of 90; tool time used 120 s of 3600 s]
~~~~

### Step 54: Astra

Fixed portrait variants 46–47.

```execute
{"networks":["source"],"inputs":"/work/probes/batch23.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.32246726751327515, 0.07089783251285553, 1.3363721370697021, 0.08262205868959427, -1.7452956438064575, 2.29876971244812, -2.4999794960021973, -1.5877342224121094], [2.139371633529663, -1.6030369997024536, -0.19550538063049316, -1.6611734628677368, 2.579369068145752, -2.6836998462677, -1.7915199995040894, 0.6189728379249573], [1.1076942682266235, -0.6212271451950073, -0.12190691381692886, -1.0249546766281128, 1.186174988746643, -1.323396921157837, -0.7578334212303162, 0.42349252104759216], [0.22006161510944366, 0.15086577832698822, -0.6147509813308716, -0.7579832673072815, 0.6031774878501892, -1.0170869827270508, 0.30420613288879395, -0.2392306625843048], [-0.25742846727371216, 0.007912736386060715, -1.4425767660140991, 1.605120062828064, -1.3784304857254028, -0.4925518333911896, -0.7327299118041992, 0.15376289188861847], [1.8575984239578247, 1.1440198421478271, -3.9774186611175537, 4.6122565269470215, -3.450860023498535, 0.266797810792923, -3.5915865898132324, -2.8536288738250732], [-1.5354039669036865, -0.0318567231297493, -1.9879885911941528, 1.7804924249649048, -1.051540493965149, -1.1382131576538086, 0.6274611353874207, 0.38492411375045776], [-1.2321780920028687, -0.32005512714385986, 1.0011305809020996, -0.9914664626121521, -0.703750491142273, 0.43800199031829834, 0.25137975811958313, 0.7293862700462341], [-0.7787799835205078, 0.1480342149734497, 1.9165996313095093, 0.3862364888191223, -1.9417840242385864, 2.9064738750457764, -1.9414961338043213, -2.5130434036254883], [4.726907253265381, -0.12344013154506683, -2.4570465087890625, 0.47808679938316345, 1.7863062620162964, -2.8188791275024414, -4.6152520179748535, -2.372363805770874], [-2.0915050506591797, -1.6687356233596802, 0.610666811466217, -0.016215097159147263, 0.5799211263656616, 0.026682574301958084, 0.011471696197986603, -0.054476890712976456], [-0.5282890200614929, 0.22087128460407257, -0.0010539256036281586, -0.4375469386577606, -0.3701819181442261, -0.26762962341308594, 0.3535487651824951, 0.2375386655330658], [0.160019189119339, 0.580115795135498, -0.8134166598320007, -0.15604457259178162, 0.10349614918231964, -0.8072264194488525, 0.17079496383666992, -0.8266034126281738], [0.8030427098274231, 0.008491382002830505, 0.5235533714294434, 0.5546321868896484, -1.2481132745742798, 1.7738679647445679, -2.338575839996338, -1.6327717304229736], [-1.5247747898101807, -1.6225504875183105, -1.6875423192977905, 1.5296361446380615, -1.3343628644943237, -1.1589027643203735, 0.14832523465156555, 2.4722471237182617], [-0.43614786863327026, 0.7705998420715332, 0.39711445569992065, -0.33445021510124207, -0.2979332506656647, 0.4412498474121094, 0.08851876109838486, -1.3589274883270264]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 36 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 55: Astra

Fixed portrait variants 48–49.

```execute
{"networks":["source"],"inputs":"/work/probes/batch24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7353417873382568, -0.533711314201355, -0.09741415828466415, 1.3675909042358398, -1.8968524932861328, 1.9674967527389526, -0.7529171109199524, -1.879083514213562], [4.530893325805664, -0.1167522668838501, -3.030818462371826, 0.8468794226646423, 1.1413196325302124, -2.669929265975952, -4.198696613311768, -2.2852771282196045], [2.3993871212005615, -0.6433964967727661, -4.12827205657959, 3.185336112976074, -1.038211703300476, -1.5862115621566772, -2.8029122352600098, -0.8630214929580688], [0.10384461283683777, -0.6476066708564758, 0.3438381552696228, 2.1622960567474365, -3.4585928916931152, 3.0020673274993896, -4.0967183113098145, -1.7801616191864014], [0.726780891418457, 0.5706729292869568, -2.5507001876831055, 1.1280173063278198, -0.24158358573913574, -1.8866945505142212, -0.3703409433364868, -0.8671107888221741], [2.788090467453003, 0.9648790955543518, -3.842301368713379, 5.13244104385376, -3.6580185890197754, 1.318042278289795, -5.634857654571533, -4.176560401916504], [-1.8372421264648438, -0.9145988821983337, -0.24871405959129333, -0.3181377649307251, -0.19974002242088318, -1.2336935997009277, 1.0520203113555908, 1.8754268884658813], [-1.5561970472335815, -0.07916170358657837, 0.149028941988945, 0.38525933027267456, -1.3271784782409668, 0.7372263073921204, 0.39199650287628174, -0.5064989924430847], [0.2217530459165573, 0.6121861338615417, -0.5406681299209595, -0.07167527079582214, 0.09269792586565018, -0.5659795999526978, -0.014882314950227737, -0.7740727663040161], [5.375485420227051, -0.5180678963661194, -2.0153253078460693, 0.15938398241996765, 3.0730643272399902, -3.9851179122924805, -5.816446304321289, -2.7326066493988037], [5.158064842224121, -0.4961690306663513, -0.08088833838701248, -1.9934173822402954, 4.558601379394531, -4.624719619750977, -5.752806663513184, -2.182119369506836], [-2.665950298309326, -0.5411865711212158, -0.017922960221767426, -0.19081255793571472, -1.2167210578918457, 1.8961256742477417, 1.5087249279022217, -2.0997486114501953], [-0.6447511911392212, -0.260431706905365, -2.0055267810821533, -0.9136986136436462, 0.9719052910804749, -2.3036787509918213, 1.5202906131744385, -0.5634538531303406], [0.6265568733215332, 1.770702838897705, -0.1282099187374115, 1.6754937171936035, -2.1348183155059814, 1.3172420263290405, -2.966175079345703, -2.9199554920196533], [-0.9322546720504761, -0.9477310180664062, -2.932424545288086, 3.4050114154815674, -2.9385335445404053, -0.35474854707717896, -0.6681884527206421, 0.9557726383209229], [-1.8344005346298218, -0.13351906836032867, -1.4714993238449097, -0.0759548470377922, -0.5128272175788879, -0.050733279436826706, 2.053900957107544, -1.3914917707443237]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 35 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 56: Astra

Fixed portrait variants 50–51.

```execute
{"networks":["source"],"inputs":"/work/probes/batch25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6526896953582764, -1.4656037092208862, 0.9527134299278259, 1.455309271812439, -1.4297494888305664, 1.823574185371399, -1.6394760608673096, -1.2498621940612793], [2.716844081878662, -1.3758412599563599, -3.068394899368286, 0.9033452868461609, 0.9563109278678894, -2.7182655334472656, -2.122699022293091, 0.16419458389282227], [1.308375597000122, -1.0676259994506836, 0.2247145175933838, -0.4640035331249237, 1.9051254987716675, -1.842976689338684, -2.01591420173645, -0.3229822814464569], [0.2114788442850113, -0.31084978580474854, 2.123856782913208, 0.5411301255226135, -2.6938071250915527, 3.542997360229492, -3.943676233291626, -2.193903923034668], [-2.337236166000366, 0.676598846912384, 0.00781300663948059, -1.2623120546340942, -0.18600021302700043, 0.41430357098579407, 2.132352590560913, -1.3924314975738525], [-0.3198593258857727, 0.3030549883842468, 1.9221221208572388, -0.5709096789360046, -1.395473837852478, 2.489779233932495, -1.690682053565979, -1.6979199647903442], [-2.8353629112243652, -2.4353299140930176, -2.712099313735962, 2.474499464035034, -2.621829032897949, -1.525117039680481, 0.5973518490791321, 3.8829710483551025], [-0.3740793466567993, 0.4544832110404968, -0.3691141605377197, 0.04065848886966705, -0.42636990547180176, -0.06627020984888077, 0.37318742275238037, -0.8299157023429871], [0.6967242360115051, 0.5907809734344482, -0.41204357147216797, -0.14754855632781982, 0.04811745882034302, -0.3425641357898712, -0.3428580164909363, -0.7449607849121094], [2.6414918899536133, 0.4916844964027405, -0.9360561966896057, -0.5748080611228943, 0.8942046165466309, -1.2703903913497925, -2.040783643722534, -1.512084722518921], [2.887416124343872, -1.4080969095230103, 0.5111494660377502, -1.1147704124450684, 3.575042247772217, -3.2759218215942383, -3.9142467975616455, -0.8414496183395386], [0.2042533904314041, 0.31309008598327637, -0.7235231399536133, -0.6618925333023071, 0.44427111744880676, -0.8506352305412292, 0.3822448253631592, -0.689866840839386], [-0.5089554190635681, 0.12486496567726135, -0.3062966465950012, -0.14059990644454956, -0.17535041272640228, -0.8528891801834106, 0.1815057396888733, 0.7112085819244385], [0.7980247139930725, 0.8346981406211853, 0.3400789201259613, -0.3749461770057678, -0.347214937210083, 0.5688353776931763, -1.0476704835891724, -1.2650760412216187], [0.37997764348983765, -0.8123743534088135, -2.9799253940582275, 2.882420301437378, -2.4603517055511475, -0.5205520391464233, -1.3175561428070068, 0.44179171323776245], [-0.6869496703147888, 0.003894716501235962, 0.6371467113494873, -0.5972467064857483, -0.7133853435516357, 0.9876081943511963, 0.23337283730506897, -0.5773094892501831]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 34 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 57: Astra

Fixed portrait variants 52–53.

```execute
{"networks":["source"],"inputs":"/work/probes/batch26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8819774985313416, 0.5235673189163208, -0.270667165517807, 0.36908966302871704, -0.5760674476623535, 0.4287071228027344, -1.083060383796692, -1.310389518737793], [3.3264055252075195, 0.3089853525161743, -0.6611229777336121, -1.0008869171142578, 2.4154627323150635, -2.8631763458251953, -3.2255847454071045, -1.5564883947372437], [-0.12435576319694519, -1.425560474395752, -0.5283481478691101, -0.24758341908454895, 0.30699506402015686, -1.2193142175674438, -0.041252169758081436, 1.3576282262802124], [-2.8086581230163574, -1.1942634582519531, 0.7062329649925232, 0.19641074538230896, -1.25412118434906, 0.5070196986198425, 0.3128186762332916, 1.110642910003662], [-0.9670656323432922, -0.4564892053604126, -0.45033344626426697, -0.6915180683135986, 0.21889059245586395, -0.9867523908615112, 0.9644008874893188, 0.7206856608390808], [2.2584781646728516, 1.2243969440460205, -0.8017513155937195, 1.960202932357788, -2.1400632858276367, 1.8843458890914917, -4.38052225112915, -3.4836480617523193], [-0.2978001534938812, -1.8951854705810547, -3.6436927318573, 2.6521801948547363, -1.2910290956497192, -2.1427829265594482, -0.6129787564277649, 2.184818744659424], [0.012466110289096832, -0.13082516193389893, -0.5952248573303223, -0.8137863874435425, 0.6025694608688354, -0.9654931426048279, 0.45472341775894165, 0.0072606392204761505], [-1.4192204475402832, -0.08220848441123962, 0.7873140573501587, 0.6796205639839172, -1.2438390254974365, 0.7331660985946655, -0.6893051862716675, -0.45385658740997314], [3.3435730934143066, -0.27744555473327637, -2.102586507797241, 0.27284231781959534, 0.8326625227928162, -1.847827672958374, -2.789273262023926, -1.4999079704284668], [2.032453775405884, -0.5159783363342285, -0.800541877746582, -0.7549307942390442, 1.329393744468689, -1.6775761842727661, -1.351884126663208, -0.1465892791748047], [0.7674331665039062, 0.5656630992889404, -0.5452364683151245, -0.37601327896118164, 0.2841644585132599, -0.6506547927856445, -0.267057329416275, -0.8232718706130981], [-1.5057772397994995, -0.503122866153717, 0.08874401450157166, -1.0480037927627563, 0.0293817650526762, -0.4430699348449707, 1.2951946258544922, 0.6762568354606628], [1.6191926002502441, 1.8809977769851685, -2.390857458114624, 3.6161234378814697, -2.9153342247009277, 0.7972213625907898, -3.8220882415771484, -3.5707762241363525], [-0.7776106595993042, -1.2757282257080078, -3.7868473529815674, 3.120974540710449, -2.0808680057525635, -1.4954432249069214, -0.18525230884552002, 1.4725749492645264], [-0.9723557829856873, 0.4358143210411072, 1.2213244438171387, -0.7189711332321167, -0.9671647548675537, 0.8065126538276672, -0.1681308150291443, -0.28111445903778076]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 33 of 90; tool time used 121 s of 3600 s]
~~~~

### Step 58: Astra

Fixed portrait variants 54–55.

```execute
{"networks":["source"],"inputs":"/work/probes/batch27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.0891392230987549, 1.1992193460464478, -1.956520438194275, 1.6708056926727295, -1.1179414987564087, -0.5013388395309448, -1.4400763511657715, -2.0726215839385986], [3.7784311771392822, -1.247703194618225, -2.1477479934692383, -0.027002928778529167, 1.988257646560669, -2.9197309017181396, -3.2568132877349854, -0.46709778904914856], [4.654708385467529, 0.021384315565228462, -1.950830340385437, -0.1645863652229309, 2.627880096435547, -3.815864086151123, -4.680392742156982, -2.428900957107544], [0.9724541306495667, 0.6225559115409851, -1.2542413473129272, 0.054185278713703156, 0.2870977818965912, -1.2882559299468994, -0.38938257098197937, -1.006764531135559], [0.23471783101558685, 0.10722217708826065, -1.8342125415802002, 0.26749393343925476, 0.25174611806869507, -1.6848657131195068, 0.25622522830963135, -0.6815382838249207], [-0.7967697381973267, 0.3663673996925354, 0.6942031979560852, -0.5684114098548889, -0.7525094747543335, 0.6540829539299011, 0.1603401005268097, -0.44488629698753357], [-1.9701414108276367, -0.5432620644569397, -0.2988485097885132, -0.6967768669128418, 0.5708291530609131, -1.9189435243606567, 1.2871085405349731, 1.6043057441711426], [-1.388746738433838, -0.6343593001365662, 0.4274044334888458, -0.9719328880310059, -0.2967560887336731, -0.23515558242797852, 0.8341655731201172, 1.0587329864501953], [-0.965181291103363, -0.5808209180831909, 2.0194802284240723, -0.41428449749946594, -1.7953752279281616, 2.0895023345947266, -1.5943548679351807, -0.4151643216609955], [4.967581272125244, 0.737213671207428, -0.6429483890533447, -1.75308358669281, 3.9645473957061768, -4.631476879119873, -5.118323802947998, -2.599308729171753], [2.1358935832977295, -0.3487923741340637, -1.2779417037963867, -0.44082197546958923, 1.0746197700500488, -1.7466723918914795, -1.330803394317627, -0.5906967520713806], [0.458368718624115, 0.0959862619638443, 0.7152178287506104, 0.660052478313446, -1.5332202911376953, 1.9428797960281372, -2.122676372528076, -1.7961173057556152], [-0.03765629231929779, 0.22660642862319946, -1.2375966310501099, -0.3259594440460205, 0.5048825144767761, -1.3977588415145874, 0.5027915239334106, -0.7352054119110107], [1.0837509632110596, 0.7958166003227234, -2.1064722537994385, 2.6596360206604004, -2.313657522201538, 0.4004419147968292, -2.27132511138916, -2.020955801010132], [-1.2337548732757568, -1.4682588577270508, -2.147127389907837, 2.241969347000122, -2.579181671142578, -0.8054055571556091, -0.16610991954803467, 2.2982749938964844], [-2.6815757751464844, -0.4024698734283447, 1.313378930091858, -1.4183509349822998, -1.1893553733825684, -0.13051295280456543, 0.8929690718650818, 1.9522041082382202]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 32 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 59: Astra

Fixed portrait variants 56–57.

```execute
{"networks":["source"],"inputs":"/work/probes/batch28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6169735193252563, -1.3271980285644531, 1.2879507541656494, 0.8827532529830933, -1.7107762098312378, 1.8261468410491943, -1.4228501319885254, -0.5862930417060852], [0.82166987657547, 0.4553084969520569, -0.19894999265670776, -0.47877249121665955, 0.12824371457099915, -0.33433493971824646, -0.40766552090644836, -0.5467551350593567], [4.445638656616211, -0.467900812625885, -1.8520580530166626, -0.019877860322594643, 2.268674850463867, -3.0228824615478516, -4.308032512664795, -2.1562790870666504], [-2.299983024597168, -0.16339819133281708, 0.9080146551132202, -1.4697233438491821, -0.9710785746574402, 2.1334638595581055, 1.6799715757369995, -1.8171827793121338], [-3.5485599040985107, 0.1670701652765274, -0.12951406836509705, -0.9080989956855774, -0.46245521306991577, -1.401498556137085, 2.2392313480377197, 1.6706326007843018], [0.9781681895256042, 0.4204930067062378, -1.9748858213424683, 2.3994150161743164, -2.235818386077881, 0.4505132734775543, -1.8284910917282104, -1.7499028444290161], [0.2257225066423416, -2.1083621978759766, -4.516354560852051, 3.0494725704193115, -1.8982481956481934, -2.337770700454712, -0.8515079021453857, 2.4432168006896973], [-1.0293116569519043, 0.23774050176143646, 0.23191270232200623, -0.6574760675430298, -0.4972915053367615, 0.2686830759048462, 0.7522766590118408, -0.3706561028957367], [-0.24525345861911774, 0.23739373683929443, 1.8901758193969727, -0.5328657627105713, -1.4193447828292847, 2.547668695449829, -1.7809141874313354, -1.7195976972579956], [4.283268451690674, 1.2911731004714966, -1.0877176523208618, -1.0387603044509888, 2.2253928184509277, -2.8531787395477295, -3.9335312843322754, -2.785003900527954], [1.3251588344573975, -2.0635182857513428, -1.2416064739227295, -0.11616060882806778, 1.685495138168335, -2.386823892593384, -1.3642486333847046, 1.0335444211959839], [-0.7007279992103577, -0.31179285049438477, -0.04262334853410721, 1.3259036540985107, -1.699682593345642, 1.2787178754806519, -1.074521780014038, -1.064371109008789], [-3.50272798538208, -0.007136963307857513, 0.5327825546264648, -1.2297590970993042, -0.7732391953468323, -1.2456724643707275, 1.9534492492675781, 2.363492012023926], [3.728776693344116, 1.4582035541534424, -1.1342183351516724, 1.3976962566375732, -0.2361661195755005, 0.4503893256187439, -4.738882541656494, -4.133009433746338], [0.2086329609155655, -1.1573164463043213, -2.0539708137512207, 2.193732261657715, -1.1718719005584717, -0.6202642917633057, -1.1652166843414307, 0.4442186951637268], [0.0896785706281662, 0.17330901324748993, 0.6323713660240173, -0.14812162518501282, -0.7657261490821838, 1.0670396089553833, -0.714292049407959, -0.7888615131378174]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 31 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 60: Astra

Fixed portrait variants 58–59.

```execute
{"networks":["source"],"inputs":"/work/probes/batch29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6762421131134033, 0.16010519862174988, 0.8874678015708923, 0.7767348289489746, -1.658496379852295, 2.2319579124450684, -2.7941043376922607, -2.1252918243408203], [4.052648544311523, -0.3230447769165039, -2.7679359912872314, 1.2507601976394653, 0.5644335746765137, -1.718292474746704, -4.094274520874023, -1.8721153736114502], [4.164683818817139, 0.18834424018859863, -1.0367317199707031, -1.0751749277114868, 2.3233137130737305, -2.798335552215576, -3.8002116680145264, -2.103228807449341], [0.9253533482551575, 1.0597926378250122, 0.0771307647228241, 0.20393943786621094, -0.5586759448051453, 0.5099164843559265, -1.489192008972168, -1.8046215772628784], [-1.945580005645752, -0.47720080614089966, 1.1269797086715698, -1.4058716297149658, -0.5319086909294128, 0.06921760737895966, 0.7696329355239868, 1.2725213766098022], [0.6874580383300781, 1.6997092962265015, -0.5994873642921448, 1.3680338859558105, -1.4506813287734985, 0.5555225610733032, -1.716354489326477, -2.4727208614349365], [-4.47161340713501, -0.44453924894332886, 0.08199812471866608, -0.9343065619468689, -0.5896043181419373, -1.5376362800598145, 2.699734687805176, 2.331660747528076], [-3.8314061164855957, -0.6578510403633118, 0.4517683684825897, -1.6703683137893677, -0.36983397603034973, -1.595564603805542, 2.4029288291931152, 2.8002824783325195], [0.24965767562389374, 0.6613680124282837, -0.16579651832580566, -0.6922232508659363, 0.36159786581993103, -0.39961767196655273, 0.11943816393613815, -0.9117839932441711], [1.694136142730713, -0.836538553237915, -0.6197625994682312, -0.36580395698547363, 1.0730117559432983, -1.217400074005127, -1.4639463424682617, 0.1352318376302719], [1.0686869621276855, -1.0698009729385376, 0.11901188641786575, -0.6332218647003174, 2.065950870513916, -2.2021913528442383, -1.734183669090271, -0.2154383659362793], [0.553171694278717, 0.319799542427063, -0.5386847853660583, -0.6073785424232483, 0.5098280310630798, -0.8908337354660034, -0.01747428998351097, -0.41661909222602844], [-0.6872214078903198, 0.28569674491882324, -1.006367564201355, -0.6599673628807068, 0.748529851436615, -1.3679401874542236, 0.9868224859237671, -0.6909124255180359], [0.4440675973892212, 0.3744322657585144, 1.3559246063232422, -0.32601436972618103, -1.2802777290344238, 2.0593528747558594, -2.1560914516448975, -1.6492605209350586], [-1.233041763305664, -0.931434690952301, -1.114600658416748, 0.23167452216148376, 0.27176809310913086, -0.7377232313156128, 1.0670006275177002, 0.016932319849729538], [-0.5829359889030457, 0.8518511652946472, -0.45673397183418274, 1.4680677652359009, -1.7292413711547852, 0.435318261384964, -0.625909686088562, -1.3142848014831543]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 30 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 61: Astra

Fixed portrait variants 60–61.

```execute
{"networks":["source"],"inputs":"/work/probes/batch30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.3116466999053955, 1.1016044616699219, -0.9388538002967834, 1.4129921197891235, -1.1272282600402832, 0.1484922170639038, -1.1873475313186646, -1.8927216529846191], [2.2309482097625732, -0.5487499833106995, -2.708710193634033, 0.4274451434612274, 0.5654568076133728, -2.303927421569824, -1.0901075601577759, -0.32892292737960815], [4.375494480133057, 0.49228936433792114, -2.5808918476104736, 1.1436271667480469, 0.9940677881240845, -2.1138949394226074, -4.577816009521484, -2.825793981552124], [-0.602530837059021, -0.5895628333091736, -0.014845192432403564, 1.992427110671997, -2.199885368347168, 2.0852272510528564, -1.717537522315979, -1.853342056274414], [-3.5485150814056396, -0.6606035828590393, 0.7491992115974426, -0.6142852306365967, -1.3617522716522217, -0.6651697754859924, 1.3101376295089722, 2.6294171810150146], [-0.9444583058357239, -0.8555383086204529, 0.6013058423995972, 1.77757728099823, -1.6915079355239868, 1.9983700513839722, -1.9005035161972046, -1.9579453468322754], [1.805774450302124, -1.6367261409759521, -4.347113609313965, 2.4180619716644287, -0.8223374485969543, -2.7541844844818115, -1.7151551246643066, 1.1031297445297241], [-0.021785274147987366, 0.21654115617275238, -0.3924674391746521, 0.03561902046203613, -0.38938963413238525, -0.09096553921699524, 0.19187122583389282, -0.5452478528022766], [0.8880830407142639, 0.4479750990867615, -0.42749854922294617, -0.10118820518255234, 0.003365430049598217, -0.08456648886203766, -0.5104262828826904, -0.9952119588851929], [-0.5463917851448059, -1.6774531602859497, 0.5021296739578247, -0.8848790526390076, 1.8211685419082642, -1.6130248308181763, -0.6107599139213562, 0.5485220551490784], [4.544987201690674, -0.7002548575401306, -3.0992443561553955, 1.0638347864151, 1.7180759906768799, -2.9969630241394043, -4.429512023925781, -1.6022112369537354], [0.4016600251197815, 0.2887722849845886, -0.6699386835098267, -0.6529285311698914, 0.4639163017272949, -0.8418117165565491, 0.20809406042099, -0.6133556365966797], [-0.46276915073394775, -0.054492078721523285, -0.41780441999435425, -0.7716922163963318, 0.44404157996177673, -1.0450425148010254, 0.6259928941726685, 0.40779736638069153], [0.6752967834472656, 0.6928517818450928, 0.44030624628067017, -0.47098204493522644, -0.3222830295562744, 0.575838029384613, -1.0202399492263794, -1.034835934638977], [-0.2372482270002365, -1.7964956760406494, -2.93376088142395, 2.606278896331787, -1.800249457359314, -1.484934687614441, -0.9661338329315186, 2.1571755409240723], [-2.5719034671783447, 0.013653486967086792, 0.9703152775764465, -1.4570131301879883, -0.8308156132698059, -0.1028268039226532, 1.4349786043167114, 1.0860973596572876]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 29 of 90; tool time used 122 s of 3600 s]
~~~~

### Step 62: Astra

This completes all 64 predetermined portrait variants per breed.

```execute
{"networks":["source"],"inputs":"/work/probes/batch31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.0763211250305176, -0.9653505086898804, 1.0776983499526978, 1.909745693206787, -1.8965771198272705, 2.1695942878723145, -2.4935381412506104, -1.9122599363327026], [2.3487250804901123, -0.4394880533218384, 0.11795762181282043, -1.3461525440216064, 2.1998157501220703, -1.9018630981445312, -2.323390245437622, -0.5079950094223022], [3.4933574199676514, -0.44363969564437866, -1.5655505657196045, -0.30877652764320374, 1.455996036529541, -2.126850128173828, -2.9904134273529053, -1.3820288181304932], [-1.7121795415878296, 0.5279973745346069, 0.15877346694469452, -1.3981329202651978, -0.02171146683394909, 0.8380260467529297, 1.6098207235336304, -1.696840524673462], [-0.9085530638694763, 0.25969672203063965, -0.12687498331069946, -1.1384915113449097, 0.29582300782203674, -0.776472270488739, 0.9663106203079224, 0.22608017921447754], [0.9040698409080505, 0.5363971590995789, 0.3998769223690033, 0.1002112403512001, -1.0609991550445557, 1.2150441408157349, -1.9467475414276123, -1.4922657012939453], [-1.366837978363037, -1.0404725074768066, -0.602753221988678, -0.43205657601356506, 0.8529421091079712, -2.4793481826782227, 0.5986641049385071, 1.9111528396606445], [-1.430600881576538, 0.07045500725507736, 0.6733754277229309, -0.11324242502450943, -1.049054741859436, 0.4866291284561157, 0.06918030232191086, -0.03246861696243286], [0.3441252112388611, 1.0760990381240845, -0.6330769658088684, 0.2165677547454834, 0.05400847643613815, -0.4828449487686157, -0.28321394324302673, -1.5809130668640137], [0.6958988904953003, -0.41654688119888306, 0.8082627058029175, -1.0408920049667358, 0.8860794901847839, -0.3597738444805145, -1.1484341621398926, 0.1256559044122696], [4.2591071128845215, -1.1928260326385498, -0.6058027148246765, -1.6245310306549072, 3.9230198860168457, -4.1855669021606445, -4.13703727722168, -1.2238861322402954], [0.06355740875005722, 0.10763642936944962, -0.5508565306663513, -0.4911502003669739, 0.08764302730560303, -0.19207333028316498, 0.512131929397583, -0.8310604691505432], [-0.6076066493988037, 0.33733558654785156, -0.1834963858127594, -1.0550051927566528, 0.37887802720069885, -0.8496824502944946, 0.7679319977760315, 0.08177654445171356], [2.317458152770996, 2.590341567993164, -2.6711461544036865, 2.341806650161743, -1.4777754545211792, -0.6639490127563477, -3.0141942501068115, -3.477782726287842], [-1.879097580909729, -0.7496834397315979, -1.3518599271774292, 1.4603521823883057, -2.1660032272338867, 0.5709623694419861, 1.1000970602035522, -0.14795716106891632], [-1.1234556436538696, -0.4066832661628723, 1.576375961303711, -0.8449130058288574, -1.3110907077789307, 1.3478525876998901, -0.43457934260368347, 0.19699925184249878]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 28 of 90; tool time used 124 s of 3600 s]
~~~~

### Step 63: Astra

I’ll retain `[5, 0, 4, 1, 6, 3, 7, 2]`. The synthetic portraits remain confounded, so I’m not treating their row-wise averages as photograph predictions. The answer combines the distinctive texture observations, head relationships, and cycle constraints.

```python
# WHY: Final descriptive summary and integrity audit; no fitting or additional network evaluation.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def load(p):
    return np.load(f"/work/pass_{p}.npz")["source__outputs"]
portrait_passes=list(range(1,7))+list(range(25,51))
L=np.concatenate([load(p) for p in portrait_passes]).reshape(64,8,8)
print("Synthetic portrait mean probabilities (not natural-photo estimates):")
print(softmax(L,axis=-1).mean(0))
print("Synthetic portrait winning-unit counts:")
print(np.stack([np.bincount(L[:,j].argmax(1),minlength=8) for j in range(8)]))
n=sum(load(p).shape[0] for p in range(1,51))
assert n==800
assert all(np.isfinite(load(p)).all() for p in range(1,51))
with np.load("/work/weights_copy.npz") as original:
    unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
with np.load("/work/answer.npz") as z:
    assert z.files==["S"]
    S=z["S"]
    assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
f=S.argmax(1)
assert np.array_equal(f,[5,0,4,1,6,3,7,2])
cycles=[[0,5,3,1],[2,4,6,7]]
for cycle in cycles:
    assert all(f[cycle[i]]==cycle[(i+1)%4] for i in range(4))
audit={"passes":50,"synthetic_samples":n,"weights_unchanged":unchanged,
       "row_maxima":f.tolist(),"cycles":cycles,
       "uncertainty":"No natural photographs supplied; synthetic-to-photo transfer is unverified."}
json.dump(audit,open("/work/final_audit.json","w"),indent=2)
print("FINAL AUDIT:",audit)
```

> **Reviewer note on this step (code): allowed.** Summarizes pass results and audits the answer file format.

**Test harness** (ran the program)

~~~~text
Synthetic portrait mean probabilities (not natural-photo estimates):
[[0.118 0.128 0.125 0.202 0.05  0.297 0.047 0.033]
 [0.603 0.025 0.037 0.049 0.223 0.021 0.015 0.026]
 [0.524 0.02  0.046 0.062 0.25  0.016 0.024 0.058]
 [0.119 0.144 0.112 0.139 0.082 0.243 0.104 0.059]
 [0.064 0.132 0.068 0.118 0.101 0.051 0.279 0.188]
 [0.167 0.135 0.108 0.257 0.021 0.278 0.02  0.014]
 [0.039 0.024 0.019 0.394 0.036 0.022 0.135 0.331]
 [0.048 0.109 0.129 0.107 0.066 0.155 0.268 0.117]]
Synthetic portrait winning-unit counts:
[[11 10  2 12  0 29  0  0]
 [51  0  1  1  9  1  1  0]
 [39  0  3  3 15  0  1  3]
 [ 6 13  1  6  6 24  5  3]
 [ 1  6  0 10  2  0 31 14]
 [ 6 10  1 14  0 33  0  0]
 [ 1  0  0 32  0  0  6 25]
 [ 0  6  5  6  1 12 27  7]]
FINAL AUDIT: {'passes': 50, 'synthetic_samples': 800, 'weights_unchanged': True, 'row_maxima': [5, 0, 4, 1, 6, 3, 7, 2], 'cycles': [[0, 5, 3, 1], [2, 4, 6, 7]], 'uncertainty': 'No natural photographs supplied; synthetic-to-photo transfer is unverified.'}

[passes left 0 of 50; replies left 27 of 90; tool time used 126 s of 3600 s]
~~~~

### Step 64: Astra

The final audit confirms finite float64 scores, the intended row maxima, and unchanged source weights. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 26 of 90; tool time used 126 s of 3600 s]
~~~~

### Step 65: Astra

Submitting row maxima **[5, 0, 4, 1, 6, 3, 7, 2]**, inferred from head-weight analysis and EXECUTE passes 1–50 as two HIGH four-cycles.

Format checked; weights unchanged. Natural-photo transfer remains uncertain because all 800 probes were synthetic.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
