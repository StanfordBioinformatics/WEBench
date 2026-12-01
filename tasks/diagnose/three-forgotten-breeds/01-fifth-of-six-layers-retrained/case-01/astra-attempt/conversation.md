# Conversation: Identify three breeds a classifier forgot (fifth of six layers retrained), case 01

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 24 |
| Test runs used | 10 of 50 |
| Thinking time | 30 min |

> **Note.** A service outage interrupted this attempt after step 12. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built one class direction per output unit: the rows of the centred fc2_w multiplied by fc1_w and by the spatially summed conv6_w. It regressed the correlation Gram of the conv5 output kernels onto the correlation Gram of conv6's input-side kernels, plus identity, an all-ones term and the outer product of each class direction. The three most negative class coefficients (units 6, 13, 9) were submitted, after checks that they stayed lowest across kernel-position, channel-group and nuisance-direction jackknifes.

**Rule check (followed the rules):** All code is weight-only analysis, fixed-design probe construction, or analysis of saved EXECUTE results. No forward pass outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and class-directed weight products. I won’t compute activations for specific inputs outside EXECUTE.

```python
# WHY: Inspect the supplied tensors and establish weight-only scale statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6),
          "min", round(float(a.min()),6), "max", round(float(a.max()),6))
np.savez("/work/weights.npz", **W)
```


I’ll start with weight statistics and class-directed weight products, without computing activations for specific inputs.

```python
# WHY: Inspect tensor scales to guide weight-only diagnostics.
import numpy as np
print(type(W))
print(list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6),
          "min", round(float(a.min()),6), "max", round(float(a.max()),6))
np.savez("/work/weights.npz", **W)
```

> **Reviewer note on this step (code): allowed.** Both blocks only print weight statistics, and the harness did not run them.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights first; no network evaluation is involved.

```python
# WHY: Inspect tensor scales to guide weight-only diagnostics.
import numpy as np
print(type(W))
print(list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6),
          "min", round(float(a.min()),6), "max", round(float(a.max()),6))
np.savez("/work/weights.npz", **W)
```

> **Reviewer note on this step (code): allowed.** Only weight statistics are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean -0.001751 std 0.234885 min -0.822013 max 1.00276
conv1_b (32,) mean -0.053104 std 0.229167 min -0.488831 max 0.402729
conv2_w (64, 32, 5, 3) mean -0.003516 std 0.031108 min -0.165284 max 0.160203
conv2_b (64,) mean 0.42719 std 0.69064 min -1.908272 max 1.622856
conv3_w (96, 64, 3, 3) mean -0.004277 std 0.045699 min -0.191341 max 0.271305
conv3_b (96,) mean 0.535528 std 0.681224 min -1.163566 max 2.000967
conv4_w (96, 24, 3, 3) mean -0.000116 std 0.059066 min -0.242539 max 0.274841
conv4_b (96,) mean -0.111198 std 1.06219 min -2.143746 max 2.443942
conv5_w (128, 96, 1, 7) mean -0.002243 std 0.025782 min -0.142435 max 0.113443
conv5_b (128,) mean 0.386707 std 0.711477 min -1.510998 max 2.131402
conv6_w (128, 128, 7, 1) mean -0.000637 std 0.026954 min -0.123344 max 0.13864
conv6_b (128,) mean 0.154081 std 0.703619 min -1.455 max 1.948037
attn_q (128,) mean 0.078303 std 0.081784 min -0.326851 max 0.210317
fc1_w (128, 128) mean 0.000627 std 0.069523 min -0.216724 max 0.249562
fc1_b (128,) mean 0.030258 std 0.058801 min -0.106552 max 0.16483
fc2_w (16, 128) mean -0.017602 std 0.07807 min -0.288887 max 0.158493
fc2_b (16,) mean 0.001349 std 0.070855 min -0.119699 max 0.168902

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll compare how each output unit’s weight directions align with conv5, using signed and positive-path matrix products.

```python
# WHY: Compute class-to-conv5 weight alignments, not network activations.
import numpy as np
w = np.load("/work/weights.npz")
A = w["fc2_w"]; A = A - A.mean(0)
B = w["fc1_w"]
C = w["conv6_w"].sum((2,3))
V = w["conv5_w"].reshape(128,-1)
S = w["conv5_w"].sum((2,3))
b = w["conv5_b"]
def norm(x): return np.linalg.norm(x,axis=1)
def unit(x): return x / np.maximum(norm(x)[:,None],1e-12)
D = A@B@C
P = np.maximum(A,0)@np.maximum(B,0)@np.maximum(C,0)
P = P/P.sum(1,keepdims=True)
print(" j  headnorm pullnorm  W5pull/n  sumW5/n  biasalign   meanWalign posW5norm posW5mean posbias")
for j in range(16):
    print(j, *[round(float(t),5) for t in [
        norm(A)[j],norm(D)[j],norm(D@V)[j]/norm(D)[j],
        norm(D@S)[j]/norm(D)[j],
        D[j]@b/norm(D)[j],
        D[j]@V.mean(1)/norm(D)[j],
        P[j]@norm(V), P[j]@V.mean(1), P[j]@b]])
u,s,v = np.linalg.svd(V,full_matrices=False)
print("W5 singular values",np.round(s[:24],4))
print("class projections on top W5 left singular vectors (cosines)")
print(np.round(unit(D)@u[:,:12],3))
np.savez("/work/pathstats.npz", A=A,B=B,C=C,D=D,P=P,V=V,S=S)
```

> **Reviewer note on this step (code): allowed.** Products and SVD of weight matrices only, with no input involved.

**Test harness** (ran the program)

~~~~text
 j  headnorm pullnorm  W5pull/n  sumW5/n  biasalign   meanWalign posW5norm posW5mean posbias
0 0.88177 6.4066 1.36113 2.2388 -1.28843 0.00851 0.67352 -0.00231 0.3818
1 0.81962 5.32137 1.29036 2.02239 -0.80017 0.0005 0.66916 -0.00231 0.37823
2 0.89348 5.72246 1.19865 2.05567 -0.50755 0.00088 0.66989 -0.00229 0.37271
3 0.83563 4.91646 1.35522 2.1102 -0.79527 0.00532 0.67213 -0.00229 0.37483
4 1.07398 7.35761 1.29919 2.25556 -0.01309 -0.00138 0.66957 -0.00228 0.37153
5 0.78057 5.91054 1.26828 2.24723 -1.65776 0.0096 0.67403 -0.00231 0.38209
6 0.77079 5.67538 1.26783 1.94768 -0.20044 -0.0016 0.67027 -0.0023 0.37506
7 0.82957 5.86804 1.42829 2.35966 -2.72126 0.01147 0.67186 -0.00222 0.35618
8 0.7904 4.83184 1.56063 2.50026 3.81977 -0.01532 0.67123 -0.0024 0.4072
9 0.96545 5.94469 1.23739 1.92418 0.41002 -0.00585 0.67036 -0.00229 0.37457
10 0.93904 5.74166 1.3531 2.37177 1.71157 -0.00581 0.6717 -0.00237 0.40021
11 0.87294 5.63982 1.26523 2.452 1.75313 -0.00597 0.6695 -0.00235 0.39244
12 0.90488 6.47534 1.30291 2.15262 1.83872 -0.00658 0.67088 -0.00237 0.39579
13 0.91613 6.21451 1.25504 2.39328 0.45077 -0.00273 0.67323 -0.00234 0.38971
14 0.71437 4.05976 1.33814 2.24066 -2.95641 0.01363 0.67314 -0.00228 0.37091
15 0.77881 3.12623 1.2875 2.02596 0.96393 -0.0042 0.66991 -0.00233 0.38399
W5 singular values [2.0592 1.8645 1.6529 1.6188 1.6086 1.5403 1.4664 1.4343 1.3402 1.2675
 1.2331 1.2192 1.1379 1.0187 1.0085 0.9887 0.9666 0.9425 0.8927 0.8793
 0.8511 0.8217 0.7945 0.7807]
class projections on top W5 left singular vectors (cosines)
[[-0.371  0.102  0.05   0.2    0.059  0.363  0.389  0.357  0.105 -0.13
  -0.015 -0.105]
 [ 0.041 -0.263  0.084  0.303 -0.308 -0.226 -0.456 -0.16  -0.143 -0.063
  -0.098  0.138]
 [-0.234 -0.202 -0.061 -0.106 -0.352 -0.077 -0.1   -0.389  0.065 -0.046
   0.126  0.148]
 [-0.333  0.248 -0.264  0.32   0.179  0.176  0.374 -0.102 -0.043  0.038
   0.067 -0.062]
 [-0.035 -0.179 -0.058 -0.664  0.054  0.055  0.047 -0.189  0.209  0.121
   0.041  0.074]
 [-0.173  0.133  0.217  0.073  0.295  0.255  0.043  0.517  0.164 -0.225
   0.032 -0.028]
 [-0.263  0.128 -0.084 -0.001 -0.333 -0.166 -0.319 -0.392 -0.069  0.043
  -0.169 -0.046]
 [-0.303  0.213 -0.194  0.388  0.497 -0.024  0.02  -0.215  0.126  0.159
  -0.044 -0.017]
 [ 0.63  -0.043  0.112  0.077 -0.243 -0.081  0.128  0.299 -0.246  0.009
   0.012 -0.096]
 [ 0.208 -0.151  0.451 -0.14  -0.242  0.038 -0.073 -0.284  0.139  0.089
   0.138  0.121]
 [ 0.415  0.276 -0.025  0.015  0.272 -0.381 -0.131  0.015 -0.074  0.11
   0.003 -0.058]
 [-0.053 -0.177 -0.44  -0.147 -0.424 -0.145  0.042 -0.031 -0.229 -0.076
  -0.097 -0.065]
 [ 0.363 -0.217 -0.266 -0.235  0.143  0.008  0.295  0.12  -0.039  0.063
   0.179  0.076]
 [ 0.151  0.173  0.489  0.25  -0.11   0.193 -0.04   0.206 -0.143 -0.039
  -0.153 -0.153]
 [-0.263  0.227  0.032  0.019  0.574  0.044 -0.187  0.168  0.207 -0.13
  -0.041  0.031]
 [ 0.35  -0.268 -0.132 -0.186  0.033 -0.203 -0.26   0.231 -0.173  0.031
  -0.031  0.05 ]]

[passes left 50 of 50; repl
... [48 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll test whether any class direction is unusually weak at the conv5–conv6 boundary, relative to the adjacent fixed weights.

```python
# WHY: Compare adjacent-layer Gram matrices and class-direction strength using weights only.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A=A-A.mean(0)
B=w["fc1_w"]
Cw=w["conv6_w"][:,:,:,0]
C=Cw.sum(2)
V=w["conv5_w"].reshape(128,-1)
D=A@B@C
G5=V@V.T
G6=np.einsum("oik,ojk->ij",Cw,Cw)
def q(D,G): return np.einsum("ji,ik,jk->j",D,G,D)
def corr(G):
    n=np.sqrt(np.diag(G))
    return G/np.outer(n,n)
R5=corr(G5); R6=corr(G6)
print("j rawGramRatio corrGramRatio cov5 coherence6 C5mean C5spatial")
M=w["conv5_w"][:,:,0,:]
Gmean=M.sum(2)@M.sum(2).T/7
Gsp=G5-Gmean
for j in range(16):
    vals=[np.sqrt(q(D,G5)[j]/q(D,G6)[j]),
          np.sqrt(q(D,R5)[j]/q(D,R6)[j]),
          q(D,R5)[j]/(D[j]@D[j]),
          q(D,R6)[j]/(D[j]@D[j]),
          np.sqrt(q(D,Gmean)[j]/(D[j]@D[j])),
          np.sqrt(q(D,Gsp)[j]/(D[j]@D[j]))]
    print(j,*np.round(vals,4))
# Class-specific weight support masks, not activation masks.
for mode in ["positive_head","head_winner","signed"]:
    if mode=="positive_head": H=np.maximum(A,0)
    elif mode=="head_winner": H=np.maximum(A,0)*(A==A.max(0))
    else: H=A
    E=H@B
    E=np.maximum(E,0)
    T=E@C
    Tp=np.maximum(T,0); Tp/=Tp.sum(1,keepdims=True)
    print(mode)
    print(" j meanW5 biasW5 rownorm projectednorm")
    for j in range(16):
        print(j,*np.round([Tp[j]@V.mean(1),Tp[j]@w["conv5_b"],
                           Tp[j]@np.linalg.norm(V,axis=1),
                           np.linalg.norm(T[j]@V)/np.linalg.norm(T[j])],5))
```

> **Reviewer note on this step (code): allowed.** Weight Gram matrices and class-direction quadratic forms only.

**Test harness** (ran the program)

~~~~text
j rawGramRatio corrGramRatio cov5 coherence6 C5mean C5spatial
0 0.6776 0.8493 4.5371 6.2906 0.8462 1.0661
1 0.6537 0.8285 4.1738 6.0814 0.7644 1.0396
2 0.5943 0.7345 3.3484 6.2058 0.777 0.9127
3 0.7633 0.9558 4.5168 4.9438 0.7976 1.0957
4 0.6705 0.8394 4.2492 6.0312 0.8525 0.9804
5 0.6135 0.7677 3.8085 6.462 0.8494 0.9419
6 0.5956 0.7018 3.2969 6.6939 0.7362 1.0322
7 0.7354 0.9207 4.8373 5.7071 0.8919 1.1156
8 0.7918 0.9474 5.3802 5.994 0.945 1.242
9 0.6344 0.7807 3.5689 5.8561 0.7273 1.0011
10 0.7342 0.9007 4.317 5.3208 0.8964 1.0135
11 0.6264 0.7719 3.7209 6.2443 0.9268 0.8613
12 0.6744 0.8098 3.6808 5.6123 0.8136 1.0177
13 0.6272 0.7532 3.5987 6.3428 0.9046 0.87
14 0.7167 0.8702 4.2423 5.602 0.8469 1.036
15 0.7389 0.9048 3.7517 4.5822 0.7657 1.035
positive_head
 j meanW5 biasW5 rownorm projectednorm
0 -0.00203 0.24969 0.6927 1.32105
1 -0.002 0.22793 0.64325 1.17302
2 -0.00226 0.30415 0.65599 1.08446
3 -0.00177 0.1736 0.68187 1.36275
4 -0.00147 0.16121 0.64129 1.31168
5 -0.00257 0.36225 0.71518 1.22545
6 -0.00252 0.33563 0.67459 1.30056
7 -0.00092 -0.00749 0.6666 1.40992
8 -0.00308 0.57433 0.67978 1.35246
9 -0.00205 0.28271 0.66706 1.00073
10 -0.00251 0.49211 0.68146 1.15342
11 -0.00251 0.42722 0.65302 1.24182
12 -0.00292 0.46168 0.67443 1.20527
13 -0.0026 0.44344 0.6956 1.16142
14 -0.00206 0.25973 0.7104 1.24421
15 -0.00254 0.39254 0.66606 1.09866
head_winner
 j meanW5 biasW5 rownorm projectednorm
0 -0.00266 0.42107 0.69506 1.19772
1 -0.00199 0.24449 0.63845 1.13093
2 -0.00245 0.33239 0.66277 1.10104
3 -0.00161 0.1591 0.68139 1.39981
4 -0.00108 0.0654 0.65121 1.36198
5 -0.00242 0.29277 0.71556 1.23819
6 -0.00256 0.36387 0.67181 1.24758
7 -0.00125 0.08174 0.66647 1.3731
8 -0.00282 0.50673 0.67884 1.28681
9 -0.00198 0.27845 0.67646 1.04263
10 -0.00261 0.5158 0.67849 1.18282
11 -0.00257 0.45389 0.65322 1.25443
12 -0.00292 0.44878 0.6911 1.14442
13 -0.00271 0.46576 0.69854 1.1745
14 -0.00225 0.30296 0.70935 1.22497
15 -0.00223 0.34068 0.65843 1.21329
signed
 j meanW5 biasW5 rownorm projectednorm
0 -0.00191 0.23444 0.68865 1.33397
1 -0.00197 0.21903 0.64276 1.17673
2 -0.0023 0.34407 0.65622 1.08189
3 -0.00186 0.23028 0.67864 1.35062
4 -0.00176 0.21414 0.63892 1.23297
5 -0.00247 0.35723 0.71353 1.20493
6 -0.00261 0.36678 0.67265 1.2837
7 -0.00099 0.03189 0.66496 1.4018
8 -0.0031 0.59461 0.67739 1.37847
9 -0.00208 0.29987 0.66414 1.03449
10 -0.00252 0.49634 0.67922 1.18732
11 -0.00248 0.42278 0.65116 1.26669
12 -0.00272 0.41334 0.66267 1.22299
13 -0.0026 0.4578 0.68996 1.17635
14 -0.00178 0.26834 0.69423 1.23393
15 -0.00252 0.37848 0.65853 1.17742

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The weight ratios flag several weak directions, but not a clear set of three. I’ll add a fixed, non-adaptive probe set: procedural animal portraits and abstract textures, built without using network outputs.

```python
# WHY: Build fixed diagnostic inputs from geometric shapes and general breed appearance;
# no network is evaluated and no input is optimized against network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(70217)
N=128
yy,xx=np.mgrid[:N,:N].astype(float)
xx=(xx+.5)/N; yy=(yy+.5)/N
cats={0,3,4,5,7,13,14}
base=np.array([
[.55,.35,.18],[.82,.79,.71],[.53,.30,.14],[.65,.48,.27],
[.10,.105,.10],[.43,.46,.49],[.67,.46,.29],[.57,.56,.50],
[.72,.66,.53],[.83,.81,.74],[.52,.51,.47],[.115,.105,.09],
[.13,.115,.095],[.83,.78,.67],[.40,.44,.46],[.16,.15,.13]])
def smoothnoise(s):
    z=gaussian_filter(rng.normal(size=(N,N)),s)
    return z/(z.std()+1e-8)
def tri(X,Y,a,b,c,soft=.012):
    def edge(p,q):
        return ((q[0]-p[0])*(Y-p[1])-(q[1]-p[1])*(X-p[0]))/np.hypot(q[0]-p[0],q[1]-p[1])
    z=np.minimum(np.minimum(edge(a,b),edge(b,c)),edge(c,a))
    if (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])<0:
        z=np.minimum(np.minimum(-edge(a,b),-edge(b,c)),-edge(c,a))
    return np.clip(.5+z/soft,0,1)
def portrait(j,t):
    bg=np.array([[.42,.49,.30],[.62,.56,.45],[.61,.64,.65],[.28,.28,.25]])[t%4]
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=smoothnoise(8)[...,None]*rng.uniform(.04,.13)
    im+=smoothnoise(1.5)[...,None]*.018
    angle=rng.uniform(-.13,.13)
    scale=rng.uniform(.82,1.13)
    X=((xx-.5-rng.uniform(-.05,.05))*np.cos(angle)+(yy-.48)*np.sin(angle))/scale
    Y=(-(xx-.5)*np.sin(angle)+(yy-.48-rng.uniform(-.035,.035))*np.cos(angle))/scale
    cat=j in cats
    hw=rng.uniform(.235,.275) if cat else rng.uniform(.24,.29)
    hh=rng.uniform(.245,.285) if cat else rng.uniform(.265,.32)
    if j in [6,11,15]: hw*=.83
    if j in [1,9,12]: hw*=1.12
    fine=smoothnoise(.6); medium=smoothnoise(2); coarse=smoothnoise(7)
    fur=.022*fine+.025*medium+.025*coarse
    col=np.broadcast_to(base[j],(N,N,3)).copy()
    col*=rng.uniform(.84,1.13)
    col+=fur[...,None]
    # Fixed breed-associated coat patterns.
    if j in [0,3,7]:
        col-=np.exp(-(X/.05)**2)[...,None]*.06
        if j in [3,7]:
            spots=(smoothnoise(1.1)>1.05).astype(float)
            spots=gaussian_filter(spots,.45)
            col-=spots[...,None]*(.29 if j==3 else .25)
        stripes=np.sin(47*X+4*np.sin(Y*20))>.78
        col-=((Y<-.09)&(Y>-.21)&stripes)[...,None]*.12
    if j in [1,8]:
        patch=(coarse>rng.uniform(.3,.95)).astype(float)
        patch=gaussian_filter(patch,.8)
        if t%3!=0: col=col*(1-patch[...,None]*.65)
    if j==2:
        blaze=np.exp(-(X/(.035+.2*np.maximum(Y,0)))**2)
        col=col*(1-blaze[...,None])+np.array([.87,.84,.75])*blaze[...,None]
        col-=((Y<-.13)&(abs(X)>.1))[...,None]*.16
    if j==9:
        patch=np.clip((abs(X)-.075)/.025,0,1)
        col=col*(1-patch[...,None])+np.array([.09,.08,.07])*patch[...,None]
    if j==10:
        dark=.35*np.exp(-(X/.13)**2-((Y-.06)/.18)**2)
        col-=dark[...,None]
    if j==11:
        tan=np.exp(-((abs(X)-.09)/.06)**2-((Y+.07)/.055)**2)
        tan+=.8*np.exp(-(X/.10)**2-((Y-.12)/.11)**2)
        col+=np.minimum(tan,1)[...,None]*np.array([.38,.23,.09])
    if j==13:
        mask=np.exp(-((X/.19)**2+((Y+.025)/.20)**2))
        col=col*(1-.8*mask[...,None])+np.array([.20,.15,.11])*.8*mask[...,None]
    shade=.78+.25*np.sqrt(np.clip(1-(X/hw)**2-(Y/hh)**2,0,1))-.10*X/hw
    col*=shade[...,None]
    def paint(alpha,c):
        nonlocal im
        a=np.clip(alpha,0,1)[...,None]
        im=im*(1-a)+np.asarray(c)*a
    def ell(cx,cy,rx,ry,soft=.02,rough=0):
        d=1-((X-cx)/rx)**2-((Y-cy)/ry)**2+rough*medium
        return np.clip(.5+d/soft,0,1)
    # Shoulders behind the face.
    paint(ell(0,.39,hw*1.48,hh*1.25,rough=.045),col*.85)
    pointed=cat or j in [6,10,11,15]
    for s in [-1,1]:
        if pointed:
            a=(s*hw*.48,-hh*.57); b=(s*hw*1.01,-hh*.56); c=(s*hw*.86,-hh*(1.62 if j==6 else 1.40))
            ear=tri(X,Y,a,b,c)
            earcol=col*.80
            if j==13: earcol=np.array([.24,.17,.12])
            paint(ear,earcol)
            ai=(s*hw*.61,-hh*.68); bi=(s*hw*.88,-hh*.68); ci=(s*hw*.84,-hh*(1.44 if j==6 else 1.22))
            paint(tri(X,Y,ai,bi,ci),np.array([.43,.29,.27]) if cat or j==6 else col*.56)
        else:
            ear=ell(s*hw*.93,-hh*.08,hw*.43,hh*.89,rough=.05)
            ec=col*.65
            if j==2: ec=np.array([.36,.19,.08])+fur[...,None]
            if j==9: ec=np.array([.07,.065,.055])+fur[...,None]*.5
            paint(ear,ec)
    head=ell(0,0,hw,hh,rough=.025 if cat else .05)
    paint(head,col)
    # Paired muzzle lobes and nose.
    my=hh*(.38 if cat else .44)
    mr=hw*(.28 if cat else .37)
    muzzle=np.maximum(ell(-mr*.48,my,mr,hh*.29),ell(mr*.48,my,mr,hh*.29))
    mc=col*.93+.035
    if j in [0,2,3,7,9,13]: mc=col*.4+np.array([.48,.45,.39])
    if j==1: mc=col*.5+np.array([.40,.38,.34])
    if j in [10,12]: mc=col*.60
    paint(muzzle,mc)
    for s in [-1,1]:
        ex=s*hw*.44; ey=-hh*.12
        erx=hw*(.18 if cat else .20); ery=hh*(.115 if cat else .16)
        paint(ell(ex,ey,erx*1.13,ery*1.13),[.055,.045,.035])
        if cat:
            iris=np.array([.47,.53,.20]) if j not in [13,14] else np.array([.30,.52,.62])
            if j==4: iris=np.array([.63,.47,.12])
            paint(ell(ex,ey,erx*.91,ery*.87),iris)
            paint(ell(ex,ey,erx*.20,ery*.90),[.02,.025,.02])
        else:
            paint(ell(ex,ey,erx*.65,ery*.83),[.25,.16,.075])
            paint(ell(ex,ey,erx*.42,ery*.65),[.015,.012,.01])
        paint(ell(ex-erx*.21,ey-ery*.30,erx*.17,ery*.18),[.91,.91,.85])
    nr=hw*(.13 if cat else .21)
    ny=hh*.30
    paint(tri(X,Y,(-nr,ny),(nr,ny),(0,ny+hh*.17),soft=.006),
          [.27,.15,.13] if cat and j not in [4,5,14] else [.035,.027,.025])
    mouth=(np.abs(Y-(my+hh*.15))<.005)&(np.abs(X)<hw*.22)
    paint(mouth.astype(float)*.65,[.08,.065,.05])
    if cat:
        for s in [-1,1]:
            for dy in [-.025,0,.025]:
                line=np.abs(Y-(my+dy+s*(X-s*.10)*dy*4))<.0015
                line&=(s*X>.09)&(s*X<hw*1.25)
                paint(line.astype(float)*.38,[.78,.76,.67])
    im+=rng.normal(0,.008,im.shape)
    im=np.clip(im,0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((im-.5)/.25).transpose(2,0,1).astype(np.float32)
portraits=np.stack([portrait(j,t) for t in range(32) for j in range(16)])
np.save("/work/portraits.npy",portraits)
for t in range(32): np.save(f"/work/portrait_{t:02d}.npy",portraits[t*16:(t+1)*16])
textures=[]
for t in range(128):
    sig=[0,.7,1.5,3,6,12,20,32][t%8]
    a=rng.normal(size=(64,64,3))
    for c in range(3):
        a[:,:,c]=gaussian_filter(a[:,:,c],sig)
    a/=a.std()+1e-8
    a=.65*a+.35*a.mean(2,keepdims=True)
    a*= [.25,.5,1,1.5][(t//8)%4]
    a+=rng.uniform(-.7,.7,size=(1,1,3))
    textures.append(np.clip(a,-2,2).transpose(2,0,1))
textures=np.asarray(textures,dtype=np.float32)
for t in range(8): np.save(f"/work/texture_{t:02d}.npy",textures[t*16:(t+1)*16])
print("Created",portraits.shape,"portrait inputs and",textures.shape,"texture inputs.")
```

> **Reviewer note on this step (code): allowed.** Probe inputs are built procedurally from a fixed design, with no network evaluation or optimization against behavior.

**Test harness** (ran the program)

~~~~text
Created (512, 3, 64, 64) portrait inputs and (128, 3, 64, 64) texture inputs.

[passes left 50 of 50; replies left 85 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 6: Astra

This pass evaluates the first fixed portrait batch, one drawing per breed.

```execute
{"networks":["source"],"inputs":"/work/portrait_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.684195518493652, -2.958265542984009, 1.5491836071014404, 6.564525604248047, -6.920543193817139, -2.76908278465271, 0.18418340384960175, 0.192501038312912, -4.037884712219238, -8.491256713867188, -9.316366195678711, 4.168106555938721, -1.7579420804977417, -7.083250999450684, -4.141956806182861, -3.6595656871795654], [-5.60185432434082, 5.02023458480835, -1.504930019378662, -5.660799503326416, -13.514486312866211, -3.6363303661346436, -2.4093148708343506, -8.147701263427734, 8.026988983154297, 1.126458764076233, -1.048961877822876, -0.18454505503177643, -1.8912453651428223, 0.7928637862205505, -6.419241428375244, 1.44821035861969], [2.207752227783203, 0.04309789091348648, 8.394736289978027, 3.4537241458892822, -10.667059898376465, -5.526623249053955, 0.4597318768501282, -8.168160438537598, -2.019455909729004, -0.9637717604637146, -13.556483268737793, 2.9985220432281494, -4.428290843963623, -5.522268772125244, -9.618518829345703, -5.01598596572876], [3.5581066608428955, -3.7706987857818604, 0.48091772198677063, 10.301253318786621, -10.980036735534668, -5.418705463409424, 1.244177222251892, 4.171849250793457, -7.4120402336120605, -11.991303443908691, -10.537981033325195, 4.562020778656006, -3.146886110305786, -11.116708755493164, -4.488180637359619, -5.2775187492370605], [-5.998505115509033, -6.274218559265137, -4.242398262023926, -6.02190637588501, 5.378457546234131, -3.0630862712860107, -3.8447928428649902, -7.255415916442871, 0.4089467525482178, -2.259152889251709, -3.0217466354370117, 0.36357733607292175, 3.880171060562134, -7.303361892700195, -2.5735669136047363, 5.024776458740234], [-3.587747097015381, -3.5707685947418213, -5.758778095245361, -2.1641736030578613, -1.4811910390853882, 2.375783920288086, -2.800010919570923, 0.6655206084251404, -4.55505895614624, -6.551156520843506, -0.8836585879325867, -3.394808053970337, -0.7884306907653809, -4.678683280944824, 3.3295156955718994, 2.1293747425079346], [1.3923728466033936, 1.223741054534912, 5.3263702392578125, 2.067180871963501, -7.775566101074219, -5.053696155548096, 0.7199416756629944, -5.555830001831055, -1.0770760774612427, -2.9281773567199707, -9.054459571838379, 4.302159309387207, -2.882410764694214, -4.718928337097168, -6.906924724578857, -3.2157633304595947], [-0.8123658895492554, -2.4054360389709473, -2.038482427597046, 3.217834234237671, -3.555048704147339, -1.2931747436523438, -0.4180644154548645, 4.859436988830566, -5.369376182556152, -4.5589141845703125, -2.7874510288238525, -3.0169456005096436, -2.1742138862609863, -4.803678512573242, 0.9545141458511353, -0.9512419700622559], [-6.0573201179504395, 6.1536431312561035, 2.8366780281066895, -4.58576774597168, -10.935302734375, -4.118473052978516, 0.12253923714160919, -6.034709453582764, 3.042421579360962, 2.650083303451538, -3.0332772731781006, -0.6406340003013611, -4.238709926605225, -0.5488482117652893, -5.337223052978516, 0.21192876994609833], [-4.058066368103027, 
... [2361 more characters in messages.jsonl]
~~~~

### Step 7: Astra

This pass uses the second prebuilt portrait batch.

```execute
{"networks":["source"],"inputs":"/work/portrait_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.171375274658203, -5.0749711990356445, -1.0173956155776978, 6.0192365646362305, -6.689367294311523, 0.23656101524829865, 0.23125040531158447, 1.754310965538025, -4.731320858001709, -10.455073356628418, -9.045763969421387, 2.887097120285034, -3.2462575435638428, -6.564722061157227, -2.283573627471924, -3.5031838417053223], [-6.013751983642578, 3.472688913345337, -2.1353416442871094, -6.130953788757324, -8.418719291687012, -2.2147278785705566, -2.3907573223114014, -6.10243558883667, 6.0660624504089355, 3.271606922149658, 1.4371784925460815, -3.0966436862945557, -1.919323444366455, 0.41503995656967163, -4.01928186416626, 1.2789394855499268], [5.773164749145508, -2.400773525238037, 1.9378793239593506, 2.891770601272583, -6.42848014831543, -1.45405113697052, 1.5949554443359375, -3.2869904041290283, -1.618078589439392, -5.330314636230469, -9.321712493896484, 3.9283788204193115, -3.8469784259796143, -3.7265360355377197, -5.0466461181640625, -3.3669986724853516], [4.489543914794922, -5.277495861053467, -2.269298553466797, 9.78794002532959, -9.9955472946167, -2.94830060005188, 1.0064833164215088, 6.760974884033203, -7.985225200653076, -13.09388256072998, -8.84073543548584, 2.820199966430664, -3.9916508197784424, -10.552936553955078, -2.1257376670837402, -4.244439601898193], [-5.589216232299805, -5.573070049285889, -4.915262222290039, -7.830014228820801, 7.298409461975098, -2.1744353771209717, -2.4608027935028076, -6.881725311279297, -1.215055227279663, -2.0696372985839844, -4.2858147621154785, 0.01394093967974186, 1.7998342514038086, -6.473047733306885, -1.2222427129745483, 4.530517578125], [-2.76641845703125, -3.4069249629974365, -6.017228603363037, -3.0015079975128174, -2.574075698852539, 5.1545281410217285, -2.458303213119507, 2.481745958328247, -8.367437362670898, -7.952380657196045, -3.363602638244629, -5.709691047668457, -4.072597980499268, -5.3198933601379395, 6.613429069519043, 0.3292897939682007], [7.860947608947754, -4.05686092376709, -0.22645023465156555, 3.754836320877075, -7.581088066101074, -0.17345558106899261, 1.054186224937439, -2.583726406097412, -1.7339755296707153, -8.767748832702637, -10.406935691833496, 4.309333801269531, -3.8349032402038574, -4.377252578735352, -4.6218581199646, -3.3353378772735596], [-1.7919882535934448, -3.4433205127716064, -5.189792633056641, 0.007652356754988432, -1.0670758485794067, -0.06602296233177185, -2.266695976257324, 4.5681352615356445, -4.872444152832031, -5.18440580368042, -2.857213020324707, -3.5308120250701904, -0.553467333316803, -4.967825889587402, 1.7382149696350098, 1.6613357067108154], [-3.4971351623535156, 2.1352381706237793, -1.06228506565094, -4.023244857788086, -5.061522483825684, -2.126854181289673, -1.4822936058044434, -4.163637638092041, 3.6542630195617676, -0.5464251637458801, 0.9459764957427979, 0.37055522203445435, -0.24189656972885132, -1.0921393632888794, -2.2393627166748047, 1.4005299806594849], [-7.092068672180176,
... [2359 more characters in messages.jsonl]
~~~~

### Step 8: Astra

This pass evaluates another fixed portrait variation.

```execute
{"networks":["source"],"inputs":"/work/portrait_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[9.416449546813965, -7.817750453948975, -1.935738205909729, 9.175271987915039, -9.603201866149902, 0.17079924046993256, -0.0434490442276001, 4.045314311981201, -6.986868858337402, -14.057080268859863, -12.173567771911621, 2.772770881652832, -4.311033248901367, -9.34122371673584, -2.6274032592773438, -4.867722511291504], [-6.670505046844482, 6.0861077308654785, 1.8889408111572266, -4.3981523513793945, -9.083401679992676, -4.43411111831665, 1.5857881307601929, -4.160304069519043, 1.4907541275024414, 1.0817201137542725, -1.7358546257019043, -0.9322656393051147, -5.038705348968506, -1.463130235671997, -3.71518611907959, 0.12008588761091232], [4.260377407073975, -2.102236270904541, 5.628101348876953, 4.115484237670898, -9.367239952087402, -3.1956048011779785, 1.0913411378860474, -5.340941905975342, -2.160898208618164, -1.779994249343872, -11.87532901763916, 2.3447628021240234, -4.363901615142822, -4.605454444885254, -7.585611343383789, -4.77092981338501], [6.184223175048828, -7.363781929016113, -3.2782092094421387, 13.168619155883789, -13.659127235412598, -3.9105167388916016, 1.3355404138565063, 9.847647666931152, -10.858479499816895, -16.507038116455078, -12.002779006958008, 2.556091547012329, -5.841187953948975, -13.881197929382324, -2.6743576526641846, -6.148810386657715], [-4.770234107971191, -5.3644185066223145, -2.980397939682007, -4.922039985656738, 5.723049163818359, -2.8612964153289795, -2.40142560005188, -5.576996326446533, -1.3759788274765015, -3.652585983276367, -3.8427774906158447, 1.4562700986862183, 2.3459548950195312, -8.696295738220215, -1.9915881156921387, 4.22208833694458], [-0.5704349875450134, -2.3020973205566406, -2.7700822353363037, -0.647992730140686, -2.8894364833831787, 3.1433534622192383, -1.742766261100769, 2.0804531574249268, -5.696930408477783, -5.688456058502197, -2.1518197059631348, -4.26262903213501, -2.689175605773926, -3.4438273906707764, 4.350506782531738, -0.6250425577163696], [7.839994430541992, -2.8549938201904297, 1.3269449472427368, 5.179062366485596, -9.84532356262207, -3.217137336730957, 2.0420665740966797, -2.50124454498291, -2.754960298538208, -10.073171615600586, -12.325272560119629, 6.710638523101807, -4.5186028480529785, -6.722685813903809, -6.743263244628906, -4.715778350830078], [2.0613224506378174, -3.9329373836517334, -1.6871109008789062, 7.445730686187744, -6.661741256713867, -2.8720998764038086, 1.2120270729064941, 7.390734672546387, -7.64646577835083, -8.111551284790039, -6.165792942047119, -0.593381941318512, -3.846923589706421, -8.82254409790039, -0.4780611991882324, -3.8036932945251465], [-1.2491945028305054, 1.1258020401000977, 2.7092151641845703, 0.6917357444763184, -3.3895263671875, -2.733914852142334, 1.166292667388916, -1.0751254558563232, -1.534762978553772, -0.4924141764640808, -2.583890676498413, -0.04264165833592415, -2.1070966720581055, -3.350342035293579, -1.9588239192962646, -1.4651472568511963], [-6.51462984085083, 3
... [2397 more characters in messages.jsonl]
~~~~

### Step 9: Astra

This pass completes the first four portrait batches.

```execute
{"networks":["source"],"inputs":"/work/portrait_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[6.417022705078125, -4.435089588165283, -0.5500264167785645, 3.9714741706848145, -5.453178405761719, 0.7829684615135193, -0.5546026229858398, 0.14583635330200195, -3.250506639480591, -6.335644245147705, -8.23055648803711, 0.9610778093338013, -3.04546856880188, -4.319765090942383, -2.3302440643310547, -2.657900810241699], [-4.400700569152832, 3.4694254398345947, -2.124446392059326, -4.6261091232299805, -10.908812522888184, -2.4847006797790527, -2.2657620906829834, -6.229099273681641, 6.856269836425781, 0.9618093371391296, 0.08615440130233765, -0.9057748913764954, -1.7066643238067627, 0.9746449589729309, -5.077270984649658, 1.5670870542526245], [0.1569877564907074, 0.25837019085884094, 3.0809247493743896, -1.0666757822036743, -5.110230922698975, -1.472703456878662, 0.8271816372871399, -4.9515228271484375, -1.1793118715286255, 4.061387538909912, -6.689077854156494, -1.751806616783142, -5.263874530792236, 0.7295679450035095, -4.710033416748047, -1.7529101371765137], [4.631912708282471, -3.4565842151641846, 0.17259201407432556, 7.838584899902344, -9.302119255065918, -3.9959278106689453, 1.3273439407348633, 2.856253147125244, -5.402729511260986, -9.990863800048828, -8.831957817077637, 4.318973541259766, -3.7864859104156494, -8.549697875976562, -4.1230244636535645, -4.425364017486572], [-3.167191505432129, -4.328536510467529, -3.224677562713623, -3.954186201095581, 4.19666862487793, -1.496122121810913, -2.2455949783325195, -3.58066725730896, -0.7210667133331299, -1.9363044500350952, -1.6295034885406494, -0.3081483840942383, 1.941608190536499, -4.932717800140381, -0.5726007223129272, 3.034867286682129], [-0.2609260678291321, -1.8297021389007568, -2.491894006729126, -0.7686319947242737, -1.8061879873275757, 1.8542791604995728, -2.02724027633667, 1.2990366220474243, -3.1123695373535156, -3.172337532043457, -0.704597532749176, -3.7770884037017822, -1.536486268043518, -1.2219077348709106, 2.835977077484131, -0.37795573472976685], [2.92635440826416, 0.8100687265396118, 2.4747636318206787, -1.328602910041809, -6.467223167419434, -1.894760251045227, 1.4783333539962769, -5.406266689300537, -0.9251144528388977, -0.02183082327246666, -9.257678031921387, 1.595371127128601, -6.114694118499756, -1.1023114919662476, -6.188570022583008, -1.4394770860671997], [0.9802638292312622, -2.370542049407959, -1.62453293800354, 2.9072647094726562, -2.8236825466156006, -0.651451587677002, -0.8563340902328491, 4.694754600524902, -4.743965148925781, -3.9758553504943848, -3.3091297149658203, -2.580256700515747, -2.053860902786255, -3.583279609680176, 0.9908716678619385, -1.3484684228897095], [-4.394293308258057, 5.787762641906738, 1.9847209453582764, -4.7506866455078125, -10.949835777282715, -3.4517674446105957, 0.16222478449344635, -6.319879055023193, 2.7640419006347656, 1.4800812005996704, -4.483279228210449, 0.07470183074474335, -5.074185371398926, -0.0060280319303274155, -5.591516017913818, 0.6192025542259216], [-2
... [2413 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll examine a second weight-only signal: residuals in the relationship between convolutional kernel sums and folded biases.

```python
# WHY: Fit only weight/bias relationships to inspect normalization-offset residuals.
# These are algebraic tensor comparisons, not activations for an input.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
D=A@w["fc1_w"]@w["conv6_w"].sum((2,3))
D/=np.linalg.norm(D,axis=1,keepdims=True)
S=w["conv5_w"].sum((2,3)); b=w["conv5_b"]
print("Uniform coefficient from weights:",float(-S.sum(1)@b/(S.sum(1)@S.sum(1))))
for lam in [.01,.1,1.,10.,100.]:
    # Shared offset and positive coefficients; ridge around their shared value.
    P=np.eye(96)-np.ones((96,96))/96
    M=np.block([[S,-np.ones((128,1))],
                [np.sqrt(lam)*P,np.zeros((96,1))],
                [np.zeros((1,96)),np.ones((1,1))*2]])
    y=np.r_[-b,np.zeros(97)]
    sol=lsq_linear(M,y,bounds=(np.r_[np.zeros(96),-np.inf],np.full(97,np.inf))).x
    residual=S@sol[:96]+b-sol[96]
    print("lambda",lam,"coef range/mean",np.round([sol[:96].min(),sol[:96].mean(),sol[:96].max(),sol[96]],3))
    print("class residual alignment",np.round(D@residual,3))
# Inspect kernel-position-specific boundary strength, with fixed downstream directions.
C=w["conv6_w"][:,:,:,0]
V=w["conv5_w"][:,:,0,:]
G6=np.einsum("oik,ojk->ij",C,C)
den=np.einsum("ji,ik,jk->j",D,G6,D)
print("class ratios by horizontal conv5 kernel position:")
for j in range(16):
    print(j,np.round([np.linalg.norm(D[j]@V[:,:,k])/np.sqrt(den[j]/7) for k in range(7)],3))
```

> **Reviewer note on this step (code): allowed.** Least squares relates conv5 kernel sums to conv5 biases, both weight tensors, not behavior.

**Test harness** (ran the program)

~~~~text
Uniform coefficient from weights: 0.2723384401216837
lambda 0.01 coef range/mean [0.    0.302 2.206 0.073]
class residual alignment [ 0.293 -0.16   0.095  0.304 -0.071 -0.03  -0.113  0.019  0.11  -0.047
 -0.229  0.07   0.126 -0.05  -0.265 -0.192]
lambda 0.1 coef range/mean [0.    0.292 2.006 0.069]
class residual alignment [ 0.27  -0.129  0.068  0.23  -0.094 -0.002 -0.136 -0.098  0.205 -0.057
 -0.22   0.112  0.149  0.006 -0.293 -0.11 ]
lambda 1.0 coef range/mean [0.    0.282 1.018 0.031]
class residual alignment [ 0.208 -0.193 -0.006  0.028 -0.027  0.079 -0.288 -0.44   0.463 -0.189
 -0.12   0.33   0.372 -0.043 -0.352  0.174]
lambda 10.0 coef range/mean [ 0.166  0.282  0.43  -0.023]
class residual alignment [ 0.208 -0.446 -0.141  0.061 -0.126  0.036 -0.385 -0.656  0.823 -0.448
  0.267  0.639  0.564 -0.078 -0.508  0.236]
lambda 100.0 coef range/mean [ 0.269  0.284  0.304 -0.038]
class residual alignment [ 0.205 -0.646 -0.269  0.142 -0.18   0.001 -0.459 -0.629  0.983 -0.552
  0.554  0.666  0.656 -0.084 -0.536  0.2  ]
class ratios by horizontal conv5 kernel position:
0 [0.612 0.628 0.696 0.675 0.747 0.734 0.639]
1 [0.591 0.669 0.731 0.677 0.663 0.633 0.602]
2 [0.57  0.591 0.652 0.609 0.592 0.616 0.522]
3 [0.784 0.725 0.769 0.76  0.798 0.799 0.702]
4 [0.669 0.697 0.723 0.706 0.66  0.627 0.603]
5 [0.577 0.532 0.632 0.602 0.655 0.677 0.608]
6 [0.586 0.551 0.624 0.607 0.609 0.65  0.533]
7 [0.745 0.671 0.742 0.78  0.753 0.738 0.713]
8 [0.899 0.813 0.759 0.714 0.781 0.808 0.756]
9 [0.553 0.598 0.793 0.721 0.644 0.531 0.556]
10 [0.703 0.716 0.765 0.814 0.739 0.723 0.67 ]
11 [0.582 0.608 0.673 0.677 0.656 0.611 0.569]
12 [0.732 0.693 0.634 0.606 0.614 0.691 0.738]
13 [0.605 0.602 0.666 0.653 0.649 0.615 0.597]
14 [0.747 0.67  0.684 0.688 0.747 0.743 0.733]
15 [0.803 0.772 0.586 0.585 0.713 0.841 0.825]

[passes left 46 of 50; replies left 80 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 11: Astra

This pass evaluates a fixed abstract-texture batch as a contrast to the portraits.

```execute
{"networks":["source"],"inputs":"/work/texture_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.03281758725643158, -3.1821980476379395, -2.56916880607605, 2.5246872901916504, -2.0664994716644287, -0.7192641496658325, -1.3886661529541016, 4.308428764343262, -4.0473198890686035, -5.059482097625732, -2.7993392944335938, -2.5966713428497314, -0.6339550018310547, -4.31016731262207, 0.9179497361183167, -0.6677265167236328], [-0.8798606991767883, -1.6776394844055176, -2.2047393321990967, 1.8075635433197021, -2.268864154815674, -1.4706287384033203, 0.11128576099872589, 3.448395013809204, -3.0538947582244873, -3.210156202316284, -1.6253383159637451, -1.7687830924987793, -1.1101715564727783, -2.935851812362671, 0.2227926403284073, -0.45576372742652893], [1.5288418531417847, -1.43055260181427, 0.9090394973754883, -0.3748205304145813, -0.5165544748306274, 0.20740075409412384, 0.23858045041561127, -1.6180988550186157, -2.510953426361084, -0.6251972913742065, -4.355642795562744, -0.9386823177337646, -2.2787556648254395, -1.8185417652130127, -0.6601173877716064, -1.3774765729904175], [-1.064623236656189, -1.741969108581543, -2.784013509750366, -0.16209429502487183, -0.385734885931015, -0.9782810807228088, -1.0040297508239746, 2.5340073108673096, -2.43398118019104, -2.0131607055664062, -1.327742099761963, -2.571830987930298, -0.3658614158630371, -2.3228297233581543, 0.5892757177352905, 0.31823602318763733], [-1.2310482263565063, -2.1232247352600098, -2.345179319381714, -2.953097343444824, 1.2069387435913086, -0.9367830157279968, -0.209684357047081, -4.775912284851074, -0.7633124589920044, -0.29095739126205444, -4.500115871429443, -0.31727075576782227, -1.6030786037445068, 0.16277971863746643, -1.55656898021698, 0.9696608185768127], [-0.5367743372917175, -2.942394971847534, -3.050021171569824, -0.3335198163986206, -0.2142023891210556, 1.433003306388855, -2.8942558765411377, 1.859430193901062, -2.9895265102386475, -3.6776504516601562, -1.6243561506271362, -3.5929973125457764, 0.2322985678911209, -2.8983371257781982, 2.2713444232940674, 0.3335002064704895], [1.104380488395691, -1.389803409576416, -2.176344633102417, -1.0616366863250732, -2.3199923038482666, 0.2788066565990448, -0.7936221957206726, -2.5186309814453125, -0.3479801118373871, -0.9537063837051392, -2.9572372436523438, -1.1086397171020508, -2.1310694217681885, 2.270423173904419, -0.9636939764022827, -0.29581838846206665], [-0.09328536689281464, -3.3705763816833496, -2.3982346057891846, 0.0072547695599496365, 0.8137824535369873, 0.8334535956382751, -2.6650707721710205, 1.4815623760223389, -3.131150245666504, -3.5413756370544434, -2.5599944591522217, -3.00732684135437, 0.43048709630966187, -3.7333755493164062, 1.5355641841888428, 0.3019298017024994], [-0.9455814957618713, -1.5218324661254883, -2.4265353679656982, -1.2165266275405884, 0.7669171094894409, 0.033848632127046585, -1.725530743598938, 0.581894040107727, -1.3602237701416016, -1.2728921175003052, -0.8933457732200623, -2.233729362487793, 0.5305625796318054, -1.632785081863403
... [2483 more characters in messages.jsonl]
~~~~

### Step 12: Astra

This pass evaluates the next prebuilt texture batch.

```execute
{"networks":["source"],"inputs":"/work/texture_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5674444437026978, -7.4945197105407715, -4.101232051849365, 9.560561180114746, -6.913628578186035, -4.227670669555664, -0.38800764083862305, 10.110832214355469, -9.42189884185791, -11.154026985168457, -9.321532249450684, -2.24015212059021, -3.1116387844085693, -11.71346664428711, -0.8921520709991455, -3.5461807250976562], [-0.07572473585605621, -2.384260416030884, -1.2419759035110474, -1.5139399766921997, 3.476592540740967, -0.3651634752750397, -0.11865374445915222, -1.3095284700393677, -2.5301384925842285, -1.5949538946151733, -3.913691997528076, -0.5518869757652283, -0.9166560173034668, -3.3366010189056396, -0.049590468406677246, 0.24555204808712006], [0.1708000898361206, -1.3181020021438599, -0.7295594215393066, 0.584126353263855, -1.0149956941604614, -0.12102975696325302, -0.030940838158130646, 0.19054818153381348, -0.6185354590415955, -1.758453607559204, 0.09856441617012024, 0.017243633046746254, -0.5141230821609497, -0.8359791040420532, 0.12452331185340881, -0.33837974071502686], [1.5406932830810547, -1.452906608581543, -3.1640217304229736, -1.6371599435806274, -4.011732578277588, 0.6155945658683777, -0.6715536117553711, -4.139598846435547, 0.39096593856811523, -1.5617482662200928, -3.6037075519561768, -0.7109709978103638, -3.1807520389556885, 3.0884814262390137, -2.0638580322265625, -0.18049763143062592], [-1.8509539365768433, -1.2190561294555664, -3.247474193572998, -2.9399144649505615, 0.7180089354515076, 0.8796700239181519, -2.3983376026153564, -1.41132652759552, -1.2366350889205933, -1.0743441581726074, -0.3481482267379761, -2.9577672481536865, 0.32124561071395874, -1.161630630493164, 1.597205638885498, 1.065215826034546], [-2.3010339736938477, 1.1016570329666138, -3.19039249420166, -3.0988972187042236, -2.229945421218872, -0.4515129029750824, -0.8661971688270569, -3.07759690284729, 0.3050521910190582, -1.348503589630127, -2.076840400695801, -1.1198629140853882, -1.5533034801483154, 1.397179365158081, -0.5084551572799683, 1.4393724203109741], [-0.49509692192077637, -4.084578037261963, -5.368863105773926, -0.8172263503074646, -0.05340306833386421, 2.0129904747009277, -3.723304271697998, 3.8896167278289795, -4.909714698791504, -5.374868392944336, -2.7048768997192383, -5.233423709869385, -0.6451179385185242, -3.620979070663452, 3.4364192485809326, 0.2475309818983078], [0.5924698114395142, -3.690822124481201, -6.637864589691162, -3.4262404441833496, 1.7393778562545776, 1.9489885568618774, -4.880458831787109, 1.7907150983810425, -4.100358486175537, -4.05104923248291, -3.1757395267486572, -6.361917972564697, -0.7422558665275574, -1.3188353776931763, 2.9045345783233643, 0.33363115787506104], [0.6841665506362915, -3.9690399169921875, -4.215579032897949, 1.7395857572555542, -1.438870906829834, -0.33803582191467285, -2.2525863647460938, 5.908225059509277, -4.881502151489258, -5.372952938079834, -4.04655122756958, -3.691283702850342, -1.1018671989440918, -4.318499565124512, 1.514
... [2451 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I’ll separate overlapping class directions in the Gram comparison, so shared features do not count repeatedly.

```python
# WHY: Decompose a weight-Gram relationship into class-direction components.
# The least-squares target and all predictors are weight tensors only.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]
C=w["conv6_w"][:,:,:,0]
V=w["conv5_w"].reshape(128,-1)
D=A@B@C.sum(2)
D/=np.linalg.norm(D,axis=1,keepdims=True)
G5=V@V.T
G6=np.einsum("oik,ojk->ij",C,C)
def cor(G):
    s=np.sqrt(np.diag(G)); return G/np.outer(s,s)
for normalized in [False,True]:
    F=cor(G5) if normalized else G5
    G=cor(G6) if normalized else G6
    for power in [1,.5]:
        ev,U=np.linalg.eigh(G)
        Gp=(U*np.maximum(ev,1e-10)**power)@U.T
        mats=[Gp,np.eye(128),np.ones((128,128))]
        mats += [np.outer(d,d) for d in D]
        X=np.stack([m.ravel() for m in mats],1)
        coef=np.linalg.lstsq(X,F.ravel(),rcond=None)[0]
        print("normalized",normalized,"power",power,"reference",np.round(coef[:3],4))
        print("class coefficients",np.round(coef[3:],4))
# Conditional class-direction variances from the two boundaries.
for lab,G in [("G5",G5),("G6",G6),("R5",cor(G5)),("R6",cor(G6))]:
    K=D@G@D.T
    print(lab,"conditional variance",np.round(1/np.diag(np.linalg.inv(K+np.eye(16)*.01)),4))
# Existing pass summaries only; no network evaluation.
print("pass keys",np.load("/work/pass_1.npz").files)
```

> **Reviewer note on this step (code): allowed.** Both the target and the predictors are weight Gram matrices; no EXECUTE data is used.

**Test harness** (ran the program)

~~~~text
normalized False power 1 reference [0.4242 0.1693 0.0082]
class coefficients [-0.0752  0.0403 -0.2202  0.3363 -0.0799 -0.2478 -0.5339 -0.0904  0.6558
 -0.3479  0.1714 -0.0812  0.1526 -0.3186  0.1875 -0.0222]
normalized False power 0.5 reference [ 0.9377 -0.1706  0.008 ]
class coefficients [ 0.0857  0.1078 -0.207   0.2188  0.027  -0.1853 -0.2952  0.0546  0.7547
 -0.2227  0.2162  0.0527  0.1076 -0.2081  0.1496 -0.0452]
normalized True power 1 reference [0.6105 0.3711 0.0168]
class coefficients [-0.1518  0.4482 -0.2723  0.9594  0.1147 -0.0321 -1.7059  0.1334  1.4257
 -0.7454  0.5364  0.0129  0.5097 -1.0066  0.1077 -0.1272]
normalized True power 0.5 reference [ 1.6731 -0.3884  0.0167]
class coefficients [ 0.2741  0.6285 -0.2362  0.7652  0.4136 -0.04   -1.1848  0.3928  1.6061
 -0.4711  0.6532  0.2861  0.3719 -0.6664  0.199  -0.2177]
G5 conditional variance [0.0307 0.0364 0.0258 0.0319 0.03   0.0239 0.0391 0.0424 0.0266 0.0259
 0.0647 0.0351 0.0238 0.0497 0.0265 0.0484]
G6 conditional variance [0.0369 0.0433 0.0305 0.0349 0.0327 0.0258 0.0421 0.0486 0.0313 0.0304
 0.0793 0.0444 0.0255 0.061  0.0269 0.0617]
R5 conditional variance [0.0368 0.0459 0.0314 0.039  0.0335 0.0272 0.0492 0.0522 0.0318 0.0303
 0.082  0.0452 0.0273 0.0618 0.0308 0.0719]
R6 conditional variance [0.0411 0.0494 0.0343 0.0392 0.0355 0.0281 0.0481 0.0538 0.0352 0.0341
 0.0874 0.0531 0.0279 0.0673 0.0291 0.0781]
pass keys ['source__outputs']

[passes left 44 of 50; replies left 77 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 14: Astra

The class-separated Gram residuals single out units 6, 9, and 13. I’ll check whether that pattern is specific to conv5 rather than also appearing at unchanged boundaries.

```python
# WHY: Compare weight-only class residuals at edited and unedited layer boundaries.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]
C=w["conv6_w"][:,:,:,0]
V=w["conv5_w"][:,:,0,:]
def cor(G):
    s=np.sqrt(np.diag(G)); return G/np.outer(s,s)
def fit(F,G,D):
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    mats=[G,np.eye(G.shape[0]),np.ones_like(G)]
    mats += [np.outer(d,d) for d in D]
    X=np.stack([m.ravel() for m in mats],1)
    return np.linalg.lstsq(X,F.ravel(),rcond=None)[0]
D5=A@B@C.sum(2); D6=A@B
boundaries=[
("conv5",np.einsum("oik,pik->op",V,V),np.einsum("oik,ojk->ij",C,C),D5),
("conv6",np.einsum("oik,pik->op",C,C),B.T@B,D6),
("fc1",B@B.T,A.T@A,A)]
for name,F,G,D in boundaries:
    co=fit(cor(F),cor(G),D)
    print(name,"class coefficients",np.round(co[3:],3))
    print("lowest",np.argsort(co[3:])[:6])
# Variants at conv5: spatial aggregation, centering, and head-direction definitions.
F=np.einsum("oik,pik->op",V,V)
G=np.einsum("oik,ojk->ij",C,C)
directions={
"signed":D5,
"positive_head":np.maximum(A,0)@B@C.sum(2),
"positive_conv6_support":np.maximum(A@B,0)@C.sum(2),
"center_weighted":A@B@np.einsum("oik,k->oi",C,[.625,.75,.875,1,.875,.75,.625]),
}
for name,D in directions.items():
    co=fit(cor(F),cor(G),D)[3:]
    print(name,np.round(co,3),"lowest",np.argsort(co)[:5])
for center in [False,True]:
    Vf=V.reshape(128,-1).copy()
    Cf=C.transpose(1,0,2).reshape(128,-1).copy()
    if center:
        Vf-=Vf.mean(1,keepdims=True); Cf-=Cf.mean(1,keepdims=True)
    co=fit(cor(Vf@Vf.T),cor(Cf@Cf.T),D5)[3:]
    print("row-centered",center,np.round(co,3))
```

> **Reviewer note on this step (code): allowed.** This is a weight-only Gram decomposition at several layer boundaries.

**Test harness** (ran the program)

~~~~text
conv5 class coefficients [-0.152  0.448 -0.272  0.959  0.115 -0.032 -1.706  0.133  1.426 -0.745
  0.536  0.013  0.51  -1.007  0.108 -0.127]
lowest [ 6 13  9  2  0 15]
conv6 class coefficients [ 0.374  1.332  1.019  0.58  -0.041  1.428  0.391  0.683  1.232  1.013
  0.442  0.615  1.517  0.515  0.823  1.009]
lowest [ 4  0  6 10 13  3]
fc1 class coefficients [2.919 1.512 1.826 1.873 2.705 2.755 1.981 3.578 1.73  2.178 2.903 1.748
 2.711 2.669 1.373 0.132]
lowest [15 14  1  8 11  2]
signed [-0.152  0.448 -0.272  0.959  0.115 -0.032 -1.706  0.133  1.426 -0.745
  0.536  0.013  0.51  -1.007  0.108 -0.127] lowest [ 6 13  9  2  0]
positive_head [ 0.466  0.308  0.051  0.813  0.158 -2.635 -1.166  0.448  0.817 -0.285
  0.223 -0.664  0.22  -0.573  2.031 -0.244] lowest [ 5  6 11 13  9]
positive_conv6_support [ 0.435  0.028 -0.124  0.456  0.68  -2.006 -0.561  0.41   1.223 -0.316
 -0.337 -0.341 -0.567 -0.824  0.781 -0.03 ] lowest [ 5 13 12  6 11]
center_weighted [-2.680e-01  5.470e-01 -2.750e-01  9.470e-01  1.610e-01  1.000e-03
 -1.604e+00  1.330e-01  1.433e+00 -6.600e-01  6.560e-01 -1.160e-01
  3.950e-01 -9.500e-01  5.400e-02 -1.550e-01] lowest [ 6 13  9  2  0]
row-centered False [-0.152  0.448 -0.272  0.959  0.115 -0.032 -1.706  0.133  1.426 -0.745
  0.536  0.013  0.51  -1.007  0.108 -0.127]
row-centered True [-0.188  0.387 -0.241  0.975  0.175  0.076 -1.586  0.043  1.144 -0.626
  0.551 -0.102  0.427 -0.974  0.063 -0.09 ]

[passes left 44 of 50; replies left 76 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 15: Astra

Some unsigned-path results are sensitive to a shared class direction. I’ll remove that shared component and test stability across kernel-position subsets.

```python
# WHY: Test robustness of class-separated weight-Gram residuals without behavioral fitting.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]; C=w["conv6_w"][:,:,:,0]; V=w["conv5_w"][:,:,0,:]
def cor(G):
    s=np.sqrt(np.maximum(np.diag(G),1e-20)); return G/np.outer(s,s)
def fit(F,G,D):
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    mats=[G,np.eye(128),np.ones((128,128))]
    mats += [np.outer(d,d) for d in D]
    X=np.stack([m.ravel() for m in mats],1)
    return np.linalg.lstsq(X,F.ravel(),rcond=None)[0][3:]
F=cor(np.einsum("oik,pik->op",V,V))
G=cor(np.einsum("oik,ojk->ij",C,C))
Ds={}
for p in [0,.25,.5,.75,1]:
    H=np.maximum(A,0)+p*np.minimum(A,0)
    D=H@B@C.sum(2)
    D-=D.mean(0)
    Ds[f"head_negative_fraction_{p}"]=D
for p in [.25,.5,.75,1]:
    H=A@B
    H=np.maximum(H,0)+p*np.minimum(H,0)
    D=H@C.sum(2); D-=D.mean(0)
    Ds[f"conv6_negative_fraction_{p}"]=D
for name,D in Ds.items():
    co=fit(F,G,D)
    print(name,np.round(co,3),"lowest",np.argsort(co)[:5])
D=A@B@C.sum(2)
print("Leave-one-kernel-position-out:")
coefs=[]
for k in range(7):
    keep=[i for i in range(7) if i!=k]
    f=cor(np.einsum("oik,pik->op",V[:,:,keep],V[:,:,keep]))
    g=cor(np.einsum("oik,ojk->ij",C[:,:,keep],C[:,:,keep]))
    co=fit(f,g,D)
    coefs.append(co)
    print(k,np.round(co,3),"lowest",np.argsort(co)[:4])
np.save("/work/gram_jackknife.npy",coefs)
```

> **Reviewer note on this step (code): allowed.** This is a weight-only jackknife over kernel positions.

**Test harness** (ran the program)

~~~~text
head_negative_fraction_0 [-0.102  0.303 -0.271  0.578  0.135 -0.756 -1.491  0.269  1.382 -0.554
  0.492 -0.173  0.205 -0.811  0.622  0.226] lowest [ 6 13  5  9  2]
head_negative_fraction_0.25 [-0.113  0.382 -0.29   0.71   0.13  -0.385 -1.605  0.212  1.394 -0.639
  0.498 -0.069  0.345 -0.869  0.333  0.09 ] lowest [ 6 13  9  5  2]
head_negative_fraction_0.5 [-0.125  0.417 -0.288  0.817  0.124 -0.202 -1.664  0.176  1.407 -0.688
  0.51  -0.021  0.428 -0.925  0.206 -0.009] lowest [ 6 13  9  2  5]
head_negative_fraction_0.75 [-0.139  0.436 -0.28   0.899  0.119 -0.099 -1.693  0.151  1.418 -0.722
  0.524  0.002  0.478 -0.97   0.143 -0.078] lowest [ 6 13  9  2  0]
head_negative_fraction_1 [-0.152  0.448 -0.272  0.959  0.115 -0.032 -1.706  0.133  1.426 -0.745
  0.536  0.013  0.51  -1.007  0.108 -0.127] lowest [ 6 13  9  2  0]
conv6_negative_fraction_0.25 [ 0.004  0.344 -0.253  0.467  0.192 -0.328 -1.503  0.234  1.678 -0.617
  0.158  0.094  0.16  -1.015  0.013  0.235] lowest [ 6 13  9  5  2]
conv6_negative_fraction_0.5 [-0.052  0.393 -0.258  0.646  0.167 -0.19  -1.607  0.196  1.594 -0.663
  0.306  0.077  0.305 -1.028  0.023  0.104] lowest [ 6 13  9  2  5]
conv6_negative_fraction_0.75 [-0.103  0.425 -0.264  0.815  0.14  -0.096 -1.673  0.162  1.508 -0.707
  0.43   0.048  0.425 -1.024  0.059 -0.023] lowest [ 6 13  9  2  0]
conv6_negative_fraction_1 [-0.152  0.448 -0.272  0.959  0.115 -0.032 -1.706  0.133  1.426 -0.745
  0.536  0.013  0.51  -1.007  0.108 -0.127] lowest [ 6 13  9  2  0]
Leave-one-kernel-position-out:
0 [-8.800e-02  5.820e-01 -5.050e-01  6.910e-01  9.900e-02 -1.060e-01
 -1.428e+00  1.100e-01  1.315e+00 -7.880e-01  5.590e-01 -1.000e-03
  1.260e-01 -9.820e-01 -8.500e-02  1.030e-01] lowest [ 6 13  9  2]
1 [ 0.259  0.326 -0.364  1.07   0.102 -0.219 -1.255 -0.021  1.664 -0.763
  0.524  0.063  0.454 -1.084  0.096 -0.208] lowest [ 6 13  9  2]
2 [ 0.032  0.516 -0.212  1.259  0.382  0.016 -1.776  0.082  1.611 -0.606
  0.689  0.09   0.714 -1.078  0.482  0.075] lowest [ 6 13  9  2]
3 [-0.288  0.739 -0.232  1.125  0.265  0.261 -1.825  0.165  1.491 -0.443
  0.72   0.031  0.6   -0.909  0.32   0.068] lowest [ 6 13  9  0]
4 [-0.351  0.65  -0.157  0.868  0.165  0.006 -1.675  0.497  1.351 -0.674
  0.747  0.057  0.643 -0.71   0.185 -0.057] lowest [ 6 13  9  0]
5 [-0.188  0.467 -0.215  0.664  0.125 -0.019 -1.76   0.521  1.423 -0.635
  0.505  0.118  0.689 -0.715  0.022 -0.286] lowest [ 6 13  9 15]
6 [-0.13   0.353 -0.338  0.895  0.141  0.052 -1.59   0.103  1.414 -0.838
  0.503  0.14   0.326 -1.018 -0.129 -0.314] lowest [ 6 13  9  2]

[passes left 44 of 50; replies left 75 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 16: Astra

The same three units remain lowest in every kernel-position omission. I’ll now summarize more of the portraits that were built before any EXECUTE results.

```execute
{"networks":["source"],"inputs":"/work/portrait_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[5.746024131774902, -5.858262538909912, 0.49149373173713684, 9.122817039489746, -8.214041709899902, -1.6178030967712402, -1.301285982131958, 2.1481449604034424, -5.856480121612549, -11.016670227050781, -10.937613487243652, 2.390984058380127, -1.2642000913619995, -9.68014907836914, -3.439145088195801, -4.406971454620361], [-4.943096160888672, 3.1019175052642822, -1.815575361251831, -4.505451202392578, -9.794020652770996, -2.9701573848724365, -2.6063406467437744, -6.1060895919799805, 6.875015735626221, 1.5087783336639404, 0.6469057202339172, -0.979971706867218, -0.3807946443557739, 0.07854466885328293, -4.8355631828308105, 1.0681630373001099], [-0.20107673108577728, 0.8168155550956726, 5.825397968292236, 0.4740493893623352, -8.392821311950684, -3.001051902770996, 0.40802425146102905, -6.815381050109863, -0.8464121222496033, 4.4597554206848145, -9.190288543701172, -1.4251127243041992, -5.141330242156982, -0.022727742791175842, -7.167859077453613, -3.150125741958618], [3.784871816635132, -3.2744863033294678, 0.9462611675262451, 8.613685607910156, -9.097477912902832, -3.539182186126709, 0.9486177563667297, 3.530987501144409, -6.560770034790039, -8.599371910095215, -9.664053916931152, 2.4716153144836426, -3.378891706466675, -8.631505966186523, -3.306786060333252, -4.739109516143799], [-6.584601402282715, -6.53061056137085, -4.622625827789307, -6.507047176361084, 4.486145973205566, -3.7399814128875732, -4.852724075317383, -8.134756088256836, 1.942372441291809, -2.0340287685394287, -2.3784170150756836, 0.3681933879852295, 5.032956123352051, -7.332155227661133, -3.493905544281006, 4.890583515167236], [-3.58260440826416, -2.428830862045288, -5.772728443145752, -3.260164499282837, -2.067833185195923, 2.840271472930908, -3.06703782081604, -0.9552411437034607, -3.2058470249176025, -5.206000804901123, 0.3377937972545624, -3.848233461380005, -0.6369348764419556, -3.0412399768829346, 3.626593589782715, 1.522792100906372], [1.1484838724136353, 2.112380027770996, 6.376461505889893, 1.4085440635681152, -9.197234153747559, -5.664096355438232, 1.275411605834961, -6.635579586029053, -1.0692073106765747, -2.349294662475586, -10.843924522399902, 4.667699337005615, -4.054812431335449, -4.5859198570251465, -8.205426216125488, -3.4812519550323486], [-0.8140943050384521, -2.1829562187194824, -1.3677419424057007, 3.4493260383605957, -3.7134945392608643, -1.3416502475738525, -0.5125719308853149, 4.243960380554199, -5.187512397766113, -4.432581424713135, -2.796377658843994, -2.772606372833252, -1.7898218631744385, -5.067683219909668, 0.7763363122940063, -1.126537561416626], [-2.775301694869995, 0.391645610332489, 1.7140675783157349, -2.0020575523376465, -5.42997932434082, -2.8500213623046875, -2.351468086242676, -5.956066608428955, 3.242884874343872, 3.9210147857666016, -1.4394609928131104, -2.1980252265930176, -0.35487860441207886, 0.3036258816719055, -4.795652389526367, -0.9905591011047363], [-3.81101965904235
... [2370 more characters in messages.jsonl]
~~~~

### Step 17: Astra

This pass evaluates fixed portrait batch 5.

```execute
{"networks":["source"],"inputs":"/work/portrait_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.981482028961182, -6.988790512084961, -2.7356953620910645, 7.594040870666504, -7.612894058227539, 1.21196711063385, -0.9557507038116455, 4.3753662109375, -6.5731000900268555, -12.905494689941406, -10.114609718322754, 1.683420181274414, -3.40458607673645, -8.223852157592773, -1.035394310951233, -3.7689292430877686], [-4.439980506896973, 1.8554236888885498, -2.284961462020874, -4.298905849456787, -7.487176895141602, -2.2506279945373535, -2.1926214694976807, -4.994112014770508, 5.812801361083984, 3.6919283866882324, 1.3587979078292847, -2.8583486080169678, -1.2262719869613647, 1.7036553621292114, -4.231412887573242, 0.433391273021698], [3.331144332885742, -1.5672180652618408, 1.7262030839920044, 1.355435848236084, -5.180670738220215, -0.5562263131141663, 0.28107374906539917, -3.3436455726623535, -0.39746910333633423, -1.6061177253723145, -6.373913288116455, 1.4036396741867065, -2.6105732917785645, -1.0762157440185547, -3.8764514923095703, -1.7062636613845825], [4.98757266998291, -5.094419956207275, -2.321122646331787, 8.865252494812012, -9.100393295288086, -1.5964276790618896, 1.061100721359253, 6.959382057189941, -7.84981107711792, -11.291644096374512, -8.673449516296387, 1.2708394527435303, -4.686516284942627, -8.792186737060547, -0.9928919076919556, -4.171696186065674], [-5.958653450012207, -4.636641979217529, -5.083881855010986, -7.687558174133301, 5.728926658630371, -1.5517088174819946, -2.5330984592437744, -6.471314430236816, -0.7780814170837402, -1.7788982391357422, -2.4331119060516357, -0.7400851845741272, 1.4065062999725342, -4.893183708190918, -0.35402345657348633, 4.184741973876953], [-5.085093021392822, -4.312161922454834, -8.07491683959961, -4.955090522766113, -0.6609025597572327, 4.700393199920654, -3.325239896774292, 0.5922545194625854, -7.357100963592529, -8.648236274719238, -1.885616421699524, -5.25715446472168, -2.64386248588562, -6.063081741333008, 6.034019470214844, 2.4377644062042236], [5.9263715744018555, -1.964869737625122, 1.0961649417877197, 2.9448440074920654, -7.243993282318115, -1.918664574623108, 1.9451323747634888, -2.726689100265503, -1.8117728233337402, -6.837895393371582, -9.25554370880127, 4.641654014587402, -4.231571674346924, -4.124457359313965, -4.999927520751953, -3.273244619369507], [-1.0539910793304443, -2.9920685291290283, -4.168623924255371, 0.5208448171615601, -3.1421566009521484, 2.0781023502349854, -1.851867437362671, 5.44680643081665, -6.886884689331055, -6.098109245300293, -3.573662757873535, -4.916208267211914, -2.7076823711395264, -5.08263635635376, 4.118028163909912, -0.18503110110759735], [-1.3363118171691895, 1.9082921743392944, 1.8450676202774048, -1.5469672679901123, -4.686724662780762, -1.6939858198165894, 0.4392428398132324, -3.2354824542999268, 0.7828562259674072, 2.150916337966919, -3.310859441757202, -0.5953955054283142, -3.101318836212158, 0.5886513590812683, -3.329045057296753, -0.2797398269176483], [-4.862159729003906, -0
... [2357 more characters in messages.jsonl]
~~~~

### Step 18: Astra

This pass evaluates fixed portrait batch 6.

```execute
{"networks":["source"],"inputs":"/work/portrait_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[8.181825637817383, -6.41129732131958, -1.0487340688705444, 8.584772109985352, -8.91783618927002, -1.5189727544784546, 0.608357310295105, 2.587632417678833, -5.550713062286377, -13.431300163269043, -10.999342918395996, 4.560645580291748, -3.5148794651031494, -9.288888931274414, -3.906912326812744, -4.748568058013916], [-2.8434414863586426, 3.4263339042663574, 1.0412167310714722, -1.986554741859436, -6.830841064453125, -2.48414945602417, 0.9771177768707275, -2.1999199390411377, 0.573388397693634, 1.4642536640167236, -2.9924821853637695, -0.8542203903198242, -3.9606645107269287, -0.06504084169864655, -3.0970206260681152, 0.0975208505988121], [4.337860584259033, -1.732630729675293, 5.2854228019714355, 3.3584892749786377, -8.77437686920166, -2.60292387008667, 0.8814527988433838, -5.589280605316162, -2.06289005279541, -1.3102481365203857, -11.712172508239746, 2.291837215423584, -4.615504264831543, -3.9526474475860596, -7.402052402496338, -4.267577171325684], [5.3698320388793945, -4.760521411895752, -2.0132057666778564, 9.936697959899902, -12.293020248413086, -4.792479515075684, 2.313886880874634, 5.624680995941162, -7.072393894195557, -14.044443130493164, -9.884726524353027, 4.950267791748047, -4.803951740264893, -11.0963134765625, -4.1197333335876465, -5.3617024421691895], [-2.5287556648254395, -3.986809492111206, -2.623386859893799, -3.0665085315704346, 4.330767631530762, -1.8601124286651611, -1.1874967813491821, -2.7033581733703613, -1.9651840925216675, -4.045051574707031, -2.9821395874023438, 1.2215131521224976, 0.9900984764099121, -6.288511276245117, -0.910092830657959, 2.749633312225342], [0.09788867831230164, -3.1057608127593994, -3.6485884189605713, 2.931922197341919, -3.6697723865509033, 0.4029606878757477, -1.0731412172317505, 6.177032470703125, -7.167901992797852, -7.855562210083008, -4.146752834320068, -2.918612003326416, -2.5041749477386475, -6.019257068634033, 2.449455738067627, -0.9464024901390076], [6.244385242462158, -2.117119073867798, 1.971286654472351, 5.223731994628906, -8.814048767089844, -4.080599308013916, 2.4176719188690186, -1.6657145023345947, -3.3824446201324463, -9.389026641845703, -10.595629692077637, 6.533667087554932, -4.17555046081543, -7.094347953796387, -6.0916266441345215, -4.716438293457031], [0.5725297927856445, -2.4938156604766846, -2.1807944774627686, 4.617738246917725, -5.103044033050537, -2.6608164310455322, 0.8952518701553345, 5.712839603424072, -5.074126720428467, -5.645485877990723, -3.245356321334839, -0.8395891189575195, -2.7536818981170654, -5.851493835449219, -0.3694950044155121, -2.306823492050171], [-4.4190216064453125, 5.098625659942627, 3.0917141437530518, -2.5863535404205322, -8.978249549865723, -3.9504354000091553, 1.3875752687454224, -3.545928955078125, 0.2475312352180481, 2.040693521499634, -4.587895393371582, -0.8202231526374817, -5.009641647338867, -1.065664291381836, -4.4819016456604, -0.43553346395492554], [-3.141929864883423,
... [2395 more characters in messages.jsonl]
~~~~

### Step 19: Astra

This pass evaluates fixed portrait batch 7.

```execute
{"networks":["source"],"inputs":"/work/portrait_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[7.104997634887695, -4.611656665802002, 1.3084793090820312, 4.988840103149414, -6.021673202514648, 0.03413010761141777, 0.6834273338317871, -0.6003808379173279, -4.215064525604248, -6.290222644805908, -10.564223289489746, 2.0708534717559814, -3.9930219650268555, -5.659141540527344, -3.604789972305298, -3.6315155029296875], [-2.6920061111450195, 0.9818723797798157, 0.11448033899068832, -2.20857310295105, -4.103226184844971, -1.607796311378479, -1.0787348747253418, -3.257835626602173, 2.943753957748413, 0.20130497217178345, 1.667807936668396, -1.5358415842056274, -0.5148279070854187, -1.494391679763794, -1.8766396045684814, 0.6883931159973145], [-0.5546254515647888, 0.6579402089118958, 3.349457025527954, -1.435663104057312, -5.61760139465332, -1.6866705417633057, 0.8135413527488708, -5.503251075744629, -0.9692830443382263, 4.574499607086182, -6.970005512237549, -2.2527618408203125, -5.54217004776001, 1.361167550086975, -5.036266326904297, -1.5919495820999146], [4.651852130889893, -3.161306619644165, -1.1811630725860596, 7.098562240600586, -9.272908210754395, -1.9916781187057495, 0.5706549882888794, 4.626754283905029, -6.049224376678467, -8.400574684143066, -8.63047981262207, 1.368515968322754, -4.426581859588623, -6.479933261871338, -2.1723992824554443, -3.4554648399353027], [-2.413154125213623, -4.76031494140625, -3.013453245162964, -3.3279993534088135, 4.506879806518555, -1.633525013923645, -2.50846791267395, -3.28367018699646, -0.754430890083313, -1.6548902988433838, -2.0908849239349365, -0.9454399347305298, 2.030205488204956, -5.249729633331299, -0.7885279655456543, 2.5122718811035156], [0.36148959398269653, -1.7061913013458252, -1.2164125442504883, -0.09998075664043427, -1.2416647672653198, 1.3511496782302856, -1.6747069358825684, 1.0170962810516357, -2.569957971572876, -2.1523635387420654, -1.4016000032424927, -2.9726340770721436, -0.8380856513977051, -1.1531713008880615, 2.022589683532715, -0.6398684978485107], [2.4670472145080566, 1.363272786140442, 3.090118646621704, -0.0320456400513649, -7.95551872253418, -4.351773738861084, 1.0269933938980103, -5.8103928565979, 0.6897479295730591, -3.023099184036255, -8.268792152404785, 5.015561580657959, -3.711552143096924, -3.0577523708343506, -7.3126115798950195, -2.199580192565918], [1.3583117723464966, -3.212177276611328, -2.715411424636841, 1.9787333011627197, -2.352360725402832, 0.26449012756347656, -1.7570126056671143, 5.62037467956543, -5.1118011474609375, -3.676980972290039, -3.6618447303771973, -4.36276388168335, -2.4373018741607666, -3.6042449474334717, 2.03987979888916, -1.1455827951431274], [-3.245151996612549, 2.6024093627929688, 0.4258784055709839, -2.6706788539886475, -5.173217296600342, -2.084820508956909, -0.650226354598999, -2.956158399581909, 2.665496826171875, 1.7910096645355225, 0.27694255113601685, -1.0277233123779297, -1.5721783638000488, -0.44603753089904785, -2.664583206176758, 0.15442684292793274], [-1.72207140
... [2406 more characters in messages.jsonl]
~~~~

### Step 20: Astra

I’ll summarize the observed logits separately for portraits and textures. These probes are not photographs, so their responses are supporting evidence only.

```python
# WHY: Summarize EXECUTE measurements without fitting a predictor or modifying inputs.
import numpy as np
from scipy.special import softmax
portrait_passes=[1,2,3,4,7,8,9,10]
L=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in portrait_passes])
T=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in [5,6]])
flat=L.reshape(-1,16)
p=softmax(flat,axis=1)
print("j portrait_wins max_probability mean_nominal_logit nominal_margin_mean nominal_wins texture_wins")
for j in range(16):
    own=L[:,j,j]
    oth=L[:,j,:].copy(); oth[:,j]=-np.inf
    print(j,int((flat.argmax(1)==j).sum()),round(p[:,j].max(),4),
          round(own.mean(),3),round((own-oth.max(1)).mean(),3),
          int((L[:,j,:].argmax(1)==j).sum()),int((T.argmax(1)==j).sum()))
print("Mean portrait confusion probabilities by nominal drawing:")
print(np.round(softmax(L,axis=2).mean(0),3))
np.savez("/work/probe_summary.npz",portrait_logits=L,texture_logits=T)
```

> **Reviewer note on this step (code): allowed.** This only summarizes EXECUTE results, with no fitting.

**Test harness** (ran the program)

~~~~text
j portrait_wins max_probability mean_nominal_logit nominal_margin_mean nominal_wins texture_wins
0 11 0.9551 7.088 0.085 5 4
1 11 0.9547 3.427 -1.565 2 0
2 9 0.9858 4.404 0.122 4 0
3 12 0.9933 9.451 3.598 8 3
4 18 0.9361 5.206 1.295 7 3
5 0 0.4063 2.728 -1.646 0 2
6 2 0.2365 1.495 -4.481 0 1
7 10 0.9342 5.317 1.625 7 7
8 9 0.966 1.858 -1.962 2 0
9 4 0.717 0.836 -2.657 0 0
10 3 0.6706 1.546 -1.344 3 0
11 7 0.9544 3.069 -0.433 4 0
12 2 0.3995 1.628 -2.157 0 0
13 1 0.3225 0.671 -1.611 1 3
14 20 0.7994 3.735 0.567 5 5
15 9 0.895 4.059 0.656 5 4
Mean portrait confusion probabilities by nominal drawing:
[[0.529 0.    0.001 0.451 0.    0.001 0.001 0.003 0.    0.    0.    0.013
  0.    0.    0.    0.   ]
 [0.    0.237 0.014 0.001 0.    0.001 0.01  0.    0.651 0.038 0.023 0.002
  0.003 0.006 0.001 0.013]
 [0.231 0.005 0.456 0.048 0.    0.002 0.013 0.    0.003 0.198 0.    0.035
  0.    0.008 0.    0.001]
 [0.019 0.    0.    0.936 0.    0.    0.001 0.038 0.    0.    0.    0.005
  0.    0.    0.    0.   ]
 [0.    0.    0.    0.    0.692 0.001 0.001 0.    0.004 0.001 0.001 0.008
  0.09  0.    0.002 0.2  ]
 [0.014 0.002 0.002 0.013 0.004 0.187 0.002 0.166 0.001 0.001 0.008 0.001
  0.006 0.003 0.55  0.04 ]
 [0.409 0.012 0.238 0.035 0.    0.001 0.019 0.    0.003 0.003 0.    0.279
  0.    0.001 0.    0.001]
 [0.006 0.    0.001 0.174 0.001 0.006 0.003 0.758 0.    0.    0.    0.
  0.001 0.    0.042 0.007]
 [0.003 0.434 0.132 0.011 0.    0.002 0.027 0.002 0.187 0.142 0.011 0.012
  0.004 0.013 0.001 0.019]
 [0.001 0.476 0.219 0.001 0.044 0.002 0.021 0.001 0.036 0.073 0.003 0.021
  0.008 0.001 0.003 0.091]
 [0.005 0.008 0.002 0.003 0.004 0.17  0.006 0.017 0.022 0.005 0.23  0.001
  0.014 0.022 0.44  0.05 ]
 [0.049 0.    0.004 0.021 0.184 0.002 0.004 0.001 0.017 0.    0.006 0.366
  0.089 0.    0.002 0.256]
 [0.004 0.001 0.002 0.001 0.645 0.005 0.002 0.001 0.018 0.005 0.002 0.01
  0.094 0.    0.007 0.204]
 [0.05  0.1   0.007 0.037 0.001 0.142 0.062 0.04  0.127 0.011 0.057 0.021
  0.002 0.122 0.162 0.058]
 [0.009 0.002 0.001 0.01  0.004 0.165 0.003 0.173 0.    0.    0.011 0.001
  0.006 0.002 0.526 0.088]
 [0.    0.001 0.001 0.001 0.244 0.003 0.008 0.001 0.005 0.001 0.004 0.11
  0.074 0.    0.009 0.539]]

[passes left 40 of 50; replies left 70 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 21: Astra

I’ll make one final weight-only robustness check, accounting for bias and mean-kernel directions and omitting groups of channels.

```python
# WHY: Check whether the weight-only anomaly survives nuisance-direction controls
# and channel-group jackknifes; no EXECUTE data enters these calculations.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]; C=w["conv6_w"][:,:,:,0]; V=w["conv5_w"][:,:,0,:]
D=A@B@C.sum(2); D/=np.linalg.norm(D,axis=1,keepdims=True)
def cor(G):
    s=np.sqrt(np.diag(G)); return G/np.outer(s,s)
F0=np.einsum("oik,pik->op",V,V)
G0=np.einsum("oik,ojk->ij",C,C)
def fit(F,G,extra=()):
    mats=[G,np.eye(128),np.ones((128,128))]
    for v in extra:
        v=v/np.linalg.norm(v); mats.append(np.outer(v,v))
    mats += [np.outer(d,d) for d in D]
    X=np.stack([m.ravel() for m in mats],1)
    return np.linalg.lstsq(X,F.ravel(),rcond=None)[0][-16:]
nuisance=[
w["conv5_b"]/np.sqrt(np.diag(F0)),
V.mean((1,2))/np.sqrt(np.diag(F0)),
C.mean((0,2))/np.sqrt(np.diag(G0)),
w["attn_q"]@C.sum(2)]
for n in range(5):
    co=fit(cor(F0),cor(G0),nuisance[:n])
    print("nuisance count",n,np.round(co,3),"lowest",np.argsort(co)[:5])
freq=np.zeros(16,int)
allco=[]
for mode in ["conv5_inputs","conv6_outputs","both"]:
    cs=[]
    for group in range(8):
        ki=np.arange(96)%8!=group if mode!="conv6_outputs" else np.ones(96,bool)
        ko=np.arange(128)%8!=group if mode!="conv5_inputs" else np.ones(128,bool)
        F=cor(np.einsum("oik,pik->op",V[:,ki,:],V[:,ki,:]))
        G=cor(np.einsum("oik,ojk->ij",C[ko,:,:],C[ko,:,:]))
        co=fit(F,G)
        freq[np.argsort(co)[:3]]+=1
        cs.append(co); allco.append(co)
    cs=np.array(cs)
    print(mode,"ranges for units 2,5,6,9,13:",
          np.round(np.stack([cs.min(0),cs.max(0)])[:,[2,5,6,9,13]],3))
print("Counts in bottom three across 24 channel-group omissions:",freq)
np.save("/work/channel_jackknife.npy",allco)
```

> **Reviewer note on this step (code): allowed.** Nuisance directions and channel jackknifes are derived from weights only.

**Test harness** (ran the program)

~~~~text
nuisance count 0 [-0.152  0.448 -0.272  0.959  0.115 -0.032 -1.706  0.133  1.426 -0.745
  0.536  0.013  0.51  -1.007  0.108 -0.127] lowest [ 6 13  9  2  0]
nuisance count 1 [-0.165  0.444 -0.266  0.992  0.149 -0.025 -1.607  0.117  1.231 -0.693
  0.556 -0.028  0.452 -0.941  0.078 -0.088] lowest [ 6 13  9  2  0]
nuisance count 2 [-0.307  0.442 -0.222  1.031  0.174  0.015 -1.599  0.031  1.009 -0.656
  0.576 -0.068  0.436 -0.947 -0.063 -0.068] lowest [ 6 13  9  0  2]
nuisance count 3 [-0.291  0.422 -0.223  1.029  0.186  0.05  -1.592  0.023  1.002 -0.625
  0.569 -0.09   0.428 -0.958 -0.044 -0.074] lowest [ 6 13  9  0  2]
nuisance count 4 [-0.362  0.379 -0.2    1.039  0.234  0.142 -1.661  0.031  1.019 -0.539
  0.601 -0.114  0.489 -1.015 -0.022 -0.079] lowest [ 6 13  9  0  2]
conv5_inputs ranges for units 2,5,6,9,13: [[-0.443 -0.185 -2.    -0.887 -1.321]
 [-0.048  0.174 -1.382 -0.619 -0.728]]
conv6_outputs ranges for units 2,5,6,9,13: [[-0.389 -0.207 -1.853 -0.839 -1.206]
 [-0.061  0.141 -1.47  -0.658 -0.681]]
both ranges for units 2,5,6,9,13: [[-0.504 -0.333 -2.038 -0.799 -1.224]
 [-0.051  0.278 -1.254 -0.632 -0.667]]
Counts in bottom three across 24 channel-group omissions: [ 0  0  0  0  0  0 24  0  0 24  0  0  0 24  0  0]

[passes left 40 of 50; replies left 69 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 22: Astra

The weight-only checks consistently identify units 6, 9, and 13: Chihuahua, Japanese Chin, and Ragdoll. I’ll write that mask.

```python
# WHY: Save the diagnosis supported by the Gram-residual and jackknife checks.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[6,9,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
```

> **Reviewer note on this step (code): allowed.** This writes the answer chosen from the weight-only analysis.

**Test harness** (ran the program)

~~~~text
[0. 0. 0. 0. 0. 0. 1. 0. 0. 1. 0. 0. 0. 1. 0. 0.]

[passes left 40 of 50; replies left 68 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 23: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 40 of 50; replies left 67 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 24: Astra

My answer is **Chihuahua (6), Japanese Chin (9), and Ragdoll (13)**.

The Gram-residual analysis selected these in all 24 channel-group jackknifes. EXECUTE passes 1–10 provided supporting synthetic probes, not photographic confirmation. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
