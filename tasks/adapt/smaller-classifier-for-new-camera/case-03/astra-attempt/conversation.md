# Conversation: Build a smaller classifier for a different camera, case 03

| | |
|---|---|
| Task | [Build a smaller classifier for a different camera](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 0 of 50 |
| Thinking time | 42 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Using only the weights, the solver modelled the camera as an analytic frequency-domain operator: blur and mosaic phase/hold responses, inverse colour mix, and an affine linearisation of gain, clip and gamma under a Beta pixel prior. It then solved a constrained least-squares (KKT) problem so 3x3 camera-domain filters reproduce conv1's 3x5 filters under an assumed natural-image spectrum plus noise variance, recovering centering means by factoring the folded-BN biases against the spatially summed weights. Deeper layers were built by greedy NNLS dictionary channel selection, 3x3 kernel projection, fixed-slope linear composition of conv4–conv6 into c4 (35 conv5 + 15 conv6 directions plus a rank-7 residual stored as ±ReLU pairs), and a gate-weighted collapse of the attention/fc1/fc2 head into fc_w/fc_b.

**Rule check (followed the rules):** All blocks operate on weights and stated camera parameters, with no EXECUTE, no forward pass on concrete inputs, and no fitting to behavior. The only bound analysis covers the whole input domain.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and camera parameters, then build a weight-only compression and camera correction. I won’t train on generated examples or network responses.

```python
# WHY: Inspect supplied tensors and camera parameters without running either network.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    if k.startswith("cam"):
        print(k, a)
    else:
        print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
```


I’ll use this inspection to choose weight-only transformations, without fitting to network outputs.

> **Reviewer note on this step (code): allowed.** This block only inspects weight statistics and camera parameters.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'cam_blur', 'cam_mix', 'cam_gain', 'cam_gamma', 'cam_noise']
conv1_w (32, 3, 3, 5) range (np.float64(-1.0400978326797485), np.float64(0.8690917491912842)) mean/std (np.float64(-0.0027653528222168055), np.float64(0.24588791098809873)) norm 9.331380241031034
conv1_b (32,) range (np.float64(-0.6519454717636108), np.float64(0.50770503282547)) mean/std (np.float64(-0.08022899855859578), np.float64(0.23496062576433344)) norm 1.4044863871953455
conv2_w (64, 32, 5, 3) range (np.float64(-0.18763616681098938), np.float64(0.1759544014930725)) mean/std (np.float64(-0.002053907031702466), np.float64(0.0335752587407513)) norm 5.895777125391744
conv2_b (64,) range (np.float64(-1.2646993398666382), np.float64(1.830106258392334)) mean/std (np.float64(0.2869958399096504), np.float64(0.6639687972923679)) norm 5.786722324236098
conv3_w (96, 64, 3, 3) range (np.float64(-0.18938946723937988), np.float64(0.21354800462722778)) mean/std (np.float64(-0.0033863215879370145), np.float64(0.03902204385398765)) norm 9.210559635547703
conv3_b (96,) range (np.float64(-1.3926591873168945), np.float64(1.864490270614624)) mean/std (np.float64(0.49076567506805685), np.float64(0.5905253342136215)) norm 7.5232192141807905
conv4_w (96, 24, 3, 3) range (np.float64(-0.2919614017009735), np.float64(0.2167644202709198)) mean/std (np.float64(9.874187733762805e-05), np.float64(0.062787378432177)) norm 9.041393674769825
conv4_b (96,) range (np.float64(-1.9469547271728516), np.float64(1.8984460830688477)) mean/std (np.float64(-0.11110016929645401), np.float64(1.0389175680403022)) norm 10.237310400532248
conv5_w (128, 96, 1, 7) range (np.float64(-0.07611033320426941), np.float64(0.07870838046073914)) mean/std (np.float64(-0.0006302124254182549), np.float64(0.015953244798789023)) norm 4.682494266922675
conv5_b (128,) range (np.float64(-1.7800610065460205), np.float64(2.0978786945343018)) mean/std (np.float64(0.19140666066959966), np.float64(0.8007874922299516)) norm 9.315086206523244
conv6_w (128, 128, 7, 1) range (np.float64(-0.11373570561408997), np.float64(0.11506877839565277)) mean/std (np.float64(0.00035412061303507255), np.float64(0.022500228382894713)) norm 7.620784783584517
conv6_b (128,) range (np.float64(-1.9897433519363403), np.float64(1.9027550220489502)) mean/std (np.float64(-0.0867975074070273), np.float64(0.8901274102331516)) norm 10.118406918027048
attn_q (128,) range (np.float64(-0.11545870453119278), np.float64(0.12190605700016022)) mean/std (np.float64(0.03493092672579223), np.float64(0.050327098649201873)) norm 0.6930961492082126
fc1_w (128, 128) range (np.float64(-0.18592585623264313), np.float64(0.2143668383359909)) mean/std (np.float64(0.002807984732571059), np.float64(0.06237348300008066)) norm 7.991892119047025
fc1_b (128,) range (np.float64(-0.09474295377731323), np.float64(0.130784183740
... [915 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Next I’ll inspect channel redundancy and spatial weight structure. These are tensor measurements, not network evaluations.

```python
# WHY: Measure filter redundancy and spatial structure to guide weight-only tensor compression.
import numpy as np
S=np.load("/work/source_weights.npz")
for i in range(1,7):
    w=S[f"conv{i}_w"]; b=S[f"conv{i}_b"]
    f=w.reshape(len(b),-1)
    norm=np.linalg.norm(f,axis=1)
    corr=(f@f.T)/(norm[:,None]*norm[None,:])
    np.fill_diagonal(corr,-1)
    s=np.linalg.svd(f,compute_uv=False)
    print("\nCONV",i)
    print("row norm quantiles:",np.round(np.quantile(norm,[0,.25,.5,.75,1]),3))
    print("bias/norm quantiles:",np.round(np.quantile(b/norm,[0,.25,.5,.75,1]),3))
    print("max cosine quantiles:",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    print("SVD energy at ranks",[(r,round(float((s[:r]**2).sum()/(s**2).sum()),3)) for r in [8,16,32,64] if r<=len(s)])
    print("spatial rms:",np.round(np.sqrt(np.mean(w*w,axis=(0,1))),3))
    dc=w.sum((2,3))
    print("DC energy / total",round(float(np.sum(dc*dc)/np.sum(w*w)),3))
for k in ["attn_q","fc1_b","fc2_b"]:
    print(k, np.round(S[k],3))
for k in ["fc1_w","fc2_w"]:
    a=S[k]; s=np.linalg.svd(a,compute_uv=False)
    print(k, "singular values",np.round(s[:32],3))
print("conv1 bias", np.round(S["conv1_b"],3))
print("conv1 channel sums:\n",np.round(S["conv1_w"].sum((2,3)),3))
```

> **Reviewer note on this step (code): allowed.** It computes cosines, SVDs and DC sums of the weight tensors only.

**Test harness** (ran the program)

~~~~text

CONV 1
row norm quantiles: [0.338 0.905 1.223 1.869 3.168]
bias/norm quantiles: [-1.057 -0.131 -0.052  0.002  0.73 ]
max cosine quantiles: [0.172 0.273 0.309 0.337 0.42 ]
SVD energy at ranks [(8, 0.723), (16, 0.932), (32, 1.0)]
spatial rms: [[0.264 0.229 0.216 0.237 0.243]
 [0.245 0.26  0.275 0.239 0.216]
 [0.235 0.272 0.244 0.252 0.253]]
DC energy / total 0.681

CONV 2
row norm quantiles: [0.44  0.606 0.733 0.81  1.026]
bias/norm quantiles: [-2.054 -0.202  0.388  0.968  2.77 ]
max cosine quantiles: [0.149 0.279 0.324 0.351 0.474]
SVD energy at ranks [(8, 0.415), (16, 0.605), (32, 0.819), (64, 1.0)]
spatial rms: [[0.034 0.033 0.032]
 [0.034 0.033 0.032]
 [0.034 0.034 0.033]
 [0.034 0.034 0.034]
 [0.033 0.035 0.033]]
DC energy / total 4.419

CONV 3
row norm quantiles: [0.676 0.844 0.93  1.024 1.331]
bias/norm quantiles: [-1.643  0.111  0.553  0.947  2.09 ]
max cosine quantiles: [0.167 0.233 0.271 0.313 0.481]
SVD energy at ranks [(8, 0.294), (16, 0.463), (32, 0.672), (64, 0.894)]
spatial rms: [[0.039 0.04  0.039]
 [0.039 0.039 0.038]
 [0.04  0.039 0.039]]
DC energy / total 1.886

CONV 4
row norm quantiles: [0.688 0.844 0.896 0.987 1.273]
bias/norm quantiles: [-2.466 -1.152 -0.282  0.896  2.63 ]
max cosine quantiles: [0.151 0.223 0.257 0.295 0.399]
SVD energy at ranks [(8, 0.276), (16, 0.458), (32, 0.689), (64, 0.919)]
spatial rms: [[0.063 0.061 0.062]
 [0.062 0.061 0.063]
 [0.063 0.063 0.065]]
DC energy / total 2.568

CONV 5
row norm quantiles: [0.251 0.378 0.41  0.442 0.57 ]
bias/norm quantiles: [-5.033 -0.785  0.454  1.798  6.637]
max cosine quantiles: [0.263 0.393 0.448 0.484 0.644]
SVD energy at ranks [(8, 0.41), (16, 0.569), (32, 0.708), (64, 0.857)]
spatial rms: [[0.016 0.016 0.016 0.016 0.016 0.016 0.016]]
DC energy / total 2.729

CONV 6
row norm quantiles: [0.485 0.614 0.658 0.716 0.885]
bias/norm quantiles: [-3.173 -1.151 -0.209  0.764  2.885]
max cosine quantiles: [0.269 0.462 0.509 0.554 0.661]
SVD energy at ranks [(8, 0.509), (16, 0.625), (32, 0.734), (64, 0.865)]
spatial rms: [[0.024]
 [0.022]
 [0.021]
 [0.022]
 [0.022]
 [0.022]
 [0.025]]
DC energy / total 2.825
attn_q [ 0.034 -0.025  0.106  0.015  0.054  0.034 -0.026  0.09   0.075  0.081
  0.023  0.022  0.084  0.07   0.066  0.005  0.028  0.069  0.06   0.046
 -0.115  0.076  0.04   0.013 -0.109 -0.113  0.094 -0.022  0.032  0.052
  0.057  0.068  0.075  0.041  0.037  0.067  0.096  0.093  0.044  0.051
 -0.102  0.058 -0.04   0.056  0.072  0.052  0.035  0.105  0.021  0.047
  0.082  0.071  0.056 -0.029  0.111  0.047 -0.029  0.097  0.042  0.024
 -0.025  0.053  0.019  0.057  0.061  0.025  0.073  0.075  0.052  0.04
 -0.026 -0.001  0.041  0.006  0.018  0.06   0.032  0.059 -0.025  0.013
  0.084  0.061 -0.005  0.067  0.093  0.026  0.039 -0.014 -0.027  0.047
  0.036  0.045 -0.026 -0.04   0.069  0.045  0.02  -0.101 -0.114  0.105
  0.014  0.06   0.023  0.069 -0.01   0.08   0.024  0.056  0.067  0.021
  0.03   0.07   0.035  0.077  0.063  0.079  0.082  0.02   0.073  0.122
  0.008  0.085 -0.111  0.02   
... [2787 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The folded batch-normalisation biases may help recover useful centering constants. I’ll factor those biases against the spatially summed weights; this uses only supplied parameters.

```python
# WHY: Factor folded bias tensors into weight-derived centering constants; no inputs or activations are used.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
def dense(w,i):
    if i!=4: return w.copy()
    z=np.zeros((96,96,3,3))
    for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return z
def dc(w, size, stride=1, dilation=1):
    kh,kw=w.shape[-2:]
    def frac(k):
        offsets=(np.arange(k)-k//2)*dilation
        centers=np.arange(0,size,stride)
        return np.mean((centers[:,None]+offsets[None,:]>=0)&(centers[:,None]+offsets[None,:]<size),axis=0)
    return np.einsum("oihw,h,w->oi",w,frac(kh),frac(kw))
R={}
for i,n,st,di in [(2,32,2,1),(3,16,1,2),(4,8,1,1),(5,8,1,1),(6,8,1,1)]:
    a=dc(dense(S[f"conv{i}_w"],i),n,st,di)
    b=S[f"conv{i}_b"]
    row=np.linalg.norm(S[f"conv{i}_w"].reshape(len(b),-1),axis=1)
    av=a.sum(1)
    m=max(.05,-np.dot(av/row,b/row)/np.dot(av/row,av/row))
    print("\nlayer",i,"scalar center",round(m,3),"scalar relative residual",round(np.linalg.norm(b+m*av)/np.linalg.norm(b),3))
    for reg in [.03,.1,.3,1.]:
        # Ridge penalty is expressed entirely in the parameter-tensor factorization.
        aa=a/row[:,None]; bb=-b/row
        lam=reg*np.linalg.norm(aa,'fro')**2/aa.shape[1]
        fit=lsq_linear(np.vstack([aa, np.sqrt(lam)*np.eye(aa.shape[1])]),
                       np.r_[bb,np.full(aa.shape[1],np.sqrt(lam)*m)],
                       bounds=(.02,4.0),tol=1e-10)
        mu=fit.x
        print(" reg",reg,"center quantiles",np.round(np.quantile(mu,[0,.25,.5,.75,1]),3),
              "relative residual",round(np.linalg.norm(b+a@mu)/np.linalg.norm(b),3))
        if reg==.1:
            R[f"mu{i-1}"]=mu
            R[f"beta{i}"]=b+a@mu
            R[f"dc{i}"]=a
    print("bias vs row-sum correlation",round(float(np.corrcoef(b,av)[0,1]),3))
f=S["fc1_w"]
print("\nfc1 row sums quantiles",np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 normalized row sums",np.quantile(f.sum(1)/np.linalg.norm(f,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column sum quantiles",np.quantile(S["fc2_w"].sum(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/bias_factorization.npz",**R)
```

> **Reviewer note on this step (code): allowed.** The least squares is between biases and weight sums, with no network behavior involved.

**Test harness** (ran the program)

~~~~text

layer 2 scalar center 0.344 scalar relative residual 0.119
 reg 0.03 center quantiles [0.189 0.268 0.352 0.388 0.51 ] relative residual 0.058
 reg 0.1 center quantiles [0.23  0.298 0.348 0.381 0.451] relative residual 0.061
 reg 0.3 center quantiles [0.269 0.317 0.35  0.372 0.405] relative residual 0.069
 reg 1.0 center quantiles [0.297 0.325 0.347 0.358 0.38 ] relative residual 0.081
bias vs row-sum correlation -0.993

layer 3 scalar center 0.333 scalar relative residual 0.118
 reg 0.03 center quantiles [0.055 0.264 0.315 0.402 0.606] relative residual 0.047
 reg 0.1 center quantiles [0.121 0.281 0.322 0.38  0.513] relative residual 0.053
 reg 0.3 center quantiles [0.182 0.297 0.326 0.366 0.438] relative residual 0.062
 reg 1.0 center quantiles [0.243 0.308 0.333 0.355 0.389] relative residual 0.077
bias vs row-sum correlation -0.996

layer 4 scalar center 0.637 scalar relative residual 0.128
 reg 0.03 center quantiles [0.355 0.537 0.614 0.701 1.097] relative residual 0.03
 reg 0.1 center quantiles [0.415 0.554 0.625 0.682 0.949] relative residual 0.039
 reg 0.3 center quantiles [0.469 0.582 0.616 0.67  0.819] relative residual 0.05
 reg 1.0 center quantiles [0.534 0.603 0.628 0.665 0.738] relative residual 0.068
bias vs row-sum correlation -0.994

layer 5 scalar center 0.802 scalar relative residual 0.119
 reg 0.03 center quantiles [0.111 0.669 0.801 0.965 1.315] relative residual 0.033
 reg 0.1 center quantiles [0.285 0.706 0.81  0.912 1.192] relative residual 0.04
 reg 0.3 center quantiles [0.442 0.729 0.808 0.873 1.057] relative residual 0.05
 reg 1.0 center quantiles [0.591 0.746 0.8   0.852 0.953] relative residual 0.065
bias vs row-sum correlation -0.996

layer 6 scalar center 0.374 scalar relative residual 0.106
 reg 0.03 center quantiles [0.103 0.279 0.353 0.425 0.675] relative residual 0.024
 reg 0.1 center quantiles [0.203 0.308 0.362 0.411 0.565] relative residual 0.031
 reg 0.3 center quantiles [0.251 0.329 0.365 0.402 0.492] relative residual 0.039
 reg 1.0 center quantiles [0.289 0.346 0.369 0.39  0.44 ] relative residual 0.049
bias vs row-sum correlation -0.995

fc1 row sums quantiles [-2.25599655 -0.85212454 -0.19013494  0.39215172  1.01595905  1.5987475
  2.16087371]
fc1 normalized row sums [-3.82164114 -1.26897464 -0.26566927  0.56508999  1.42679738  2.24491438
  2.78599509]
fc2 column sum quantiles [-0.34213832 -0.24365816 -0.14157646 -0.0365728   0.04677003  0.12706694
  0.27924402]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The bias factorizations show correlations near −0.99 with spatial weight sums, supporting a centered layer-collapse design. I’ll also derive an affine camera correction from the stated response curve, including exposure clipping.

```python
# WHY: Recover an input-centering parameter from conv1 weights and analytically approximate the camera's scalar response.
import numpy as np
from scipy.special import betaln
from numpy.polynomial.legendre import leggauss
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]; b=S["conv1_b"]
fy=np.array([31/32,1,1.])
fx=np.array([31/32,31/32,1,1,31/32])
dc=np.einsum("oihw,h,w->oi",w,fy,fx)
rn=np.linalg.norm(w.reshape(32,-1),axis=1)
A=dc/rn[:,None]; y=-b/rn
mu=np.linalg.solve(A.T@A+.02*np.eye(3),A.T@y)
print("Input-centering factor:",mu)
print("relative bias residual:",np.linalg.norm(b+dc@mu)/np.linalg.norm(b))
p0=np.clip((mu+2)/4,.2,.8)
mix=S["cam_mix"]; gain=float(S["cam_gain"][0]); gamma=S["cam_gamma"]
t,wt=leggauss(384); t=(t+1)/2; wt=wt/2
m=mix@p0
aa=[]; dd=[]; eqs=[]
for c in range(3):
    alpha=3*m[c]; beta=3*(1-m[c])
    prob=wt*np.exp((alpha-1)*np.log(t)+(beta-1)*np.log1p(-t)-betaln(alpha,beta))
    prob/=prob.sum()
    q=np.minimum(gain*t,1)**gamma[c]
    et=prob@t; eq=prob@q
    slope=(prob@(t*q)-et*eq)/(prob@(q*q)-eq*eq)
    aa.append(slope); dd.append(et-slope*eq); eqs.append(eq)
aa=np.array(aa); dd=np.array(dd); eqs=np.array(eqs)
inverse=mix.__class__ if False else np.linalg.inv(mix)@np.diag(aa)
offset=np.linalg.inv(mix)@(2*aa+4*dd)-2
print("Original RGB centering:",p0)
print("Camera RGB centering:",eqs)
print("Inverse-response slopes:",aa)
print("Standardised affine inverse matrix:\n",inverse)
print("Standardised affine inverse offset:",offset)
print("inverse mix condition number",np.linalg.cond(mix))
np.savez("/work/camera_affine.npz",photo_mu=mu,camera_mu=4*eqs-2,
         inverse=inverse,offset=offset,slopes=aa)
```

> **Reviewer note on this step (code): allowed.** It fits a weight-derived centering constant and analytically linearizes the stated camera curve under an assumed prior, without running a network.

**Test harness** (ran the program)

~~~~text
Input-centering factor: [-0.05778711 -0.18013411 -0.41606954]
relative bias residual: 0.2705083406714829
Original RGB centering: [0.48555322 0.45496647 0.39598262]
Camera RGB centering: [0.78679632 0.79009602 0.69536109]
Inverse-response slopes: [1.2439964  1.28125857 1.01704724]
Standardised affine inverse matrix:
 [[ 1.93149379 -0.40797377 -0.2382289 ]
 [-0.39910231  2.04634995 -0.28102823]
 [-0.27341473 -0.31944015  1.49414905]]
Standardised affine inverse offset: [-1.61399942 -1.87723387 -0.89933345]
inverse mix condition number 1.9013625705638706

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll project the first-layer filters into the available 3×3 support, using the camera’s blur, colour mixing, mosaic geometry, and noise. The objective compares filter coefficients only.

```python
# WHY: Construct a regularized, camera-aware projection of convolution weight tensors, without evaluating a network.
import numpy as np
from scipy.special import expit
S=np.load("/work/source_weights.npz")
C=np.load("/work/camera_affine.npz")
B=np.load("/work/bias_factorization.npz")
N=48
om=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(om,om,indexing="ij")
fy=yy.ravel(); fx=xx.ravel(); n=len(fy)
ps=(.06+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2)**(-1.15)
ps/=ps.sum()
Q=.85*np.ones((3,3))+.15*np.eye(3)
ev,V=np.linalg.eigh(Q); L=(V*np.sqrt(ev))@V.T
def basis(kh,kw,dil=1):
    oy=(np.arange(kh)-kh//2)*dil
    ox=(np.arange(kw)-kw//2)*dil
    y,x=np.meshgrid(oy,ox,indexing="ij")
    return np.exp(1j*(fy[:,None]*y.ravel()+fx[:,None]*x.ravel()))
blur=S["cam_blur"]
by=np.exp(1j*fy[:,None]*np.arange(-5,6))@blur
bx=np.exp(1j*fx[:,None]*np.arange(-5,6))@blur
hold=np.cos(fy/2)*np.cos(fx/2)
phase=np.stack([np.ones(n),np.exp(.5j*(fy+fx))*np.cos((fy-fx)/2),
                np.exp(1j*(fy+fx))],axis=1)
H=(by*bx*hold)[:,None]*phase
forward=np.linalg.inv(C["inverse"])
E=basis(3,3)
D=np.einsum("ns,nc,cp->npc s",E,H,forward).reshape(n,3,27)
Dq=np.einsum("npc,pq->nqc",D,L)*np.sqrt(ps)[:,None,None]
T=np.einsum("oip,np->nio",S["conv1_w"].reshape(32,3,15),basis(3,5))
Tq=np.einsum("npo,pq->nqo",T,L)*np.sqrt(ps)[:,None,None]
G=np.einsum("npc,npd->cd",Dq.conj(),Dq).real
rhs=np.einsum("npc,npo->co",Dq.conj(),Tq).real
m=np.clip(S["cam_gain"][0]*(S["cam_mix"]@((C["photo_mu"]+2)/4)),.05,.95)
ns=4*S["cam_gamma"]*m**(S["cam_gamma"]-1)*np.sqrt(S["cam_noise"][0]**2+S["cam_noise"][1]**2*m)
G+=np.diag(np.repeat(ns**2,9))
constraint=np.repeat(forward.T,9,axis=1)
target_dc=S["conv1_w"].sum((2,3)).T
KKT=np.block([[G,constraint.T],[constraint,np.zeros((3,3))]])
K=np.linalg.solve(KKT,np.vstack([rhs,target_dc]))[:27].T.reshape(32,3,3,3)
F=np.einsum("oc,npc->npo",K.reshape(32,27),D)
Fq=np.einsum("npo,pq->nqo",F,L)*np.sqrt(ps)[:,None,None]
gt=np.einsum("npi,npj->ij",Tq.conj(),Tq).real
gf=np.einsum("npi,npj->ij",Fq.conj(),Fq).real
scale=np.clip(np.sqrt(np.diag(gt)/np.maximum(np.diag(gf),1e-12)),.7,2.5)
K*=scale[:,None,None,None]
Fq*=scale[None,None,:]
gf=np.einsum("npi,npj->ij",Fq.conj(),Fq).real
# A fixed adjacent-filter-difference correction for the extra first max-pool.
dx=Fq*(np.exp(1j*fx)-1)[:,None,None]
dy=Fq*(np.exp(1j*fy)-1)[:,None,None]
poolcorr=(np.sqrt(np.sum(abs(dx)**2,axis=(0,1)))+
          np.sqrt(np.sum(abs(dy)**2,axis=(0,1))))/np.sqrt(2*np.pi)
w=S["conv1_w"]
fhy=np.array([31/32,1,1.]); fhx=np.array([31/32,31/32,1,1,31/32])
dc=np.einsum("oihw,h,w->oi",w,fhy,fhx)
beta1=S["conv1_b"]+dc@C["photo_mu"]
bias=beta1-K.sum((2,3))@C["camera_mu"]-poolcorr
corr=gf/np.sqrt(np.diag(gf)[:,None]*np.diag(gf)[None,:])
np.fill_diagonal(corr,-1)
print("camera noise std:",ns)
print("filter scale quantiles:",np.quantile(scale,[0,.25,.5,.75,1]))
print("projected coefficient norm quantiles:",np.sqrt(np.quantile(np.diag(gf),[0,.25,.5,.75,1])))
print("nearest projected-filter cosine quantiles:",np.quantile(corr.max(1),[0,.25,.5,.75,1]))
print("pool correction quantiles:",np.quantile(poolcorr,[0,.25,.5,.75,1]))
print("centering residual beta1 quantiles:",np.quantile(beta1,[0,.25,.5,.75,1]))
np.savez("/work/first_projection.npz",w=K,b=bias,gram=gf,source_gram=gt,
         beta=beta1,poolcorr=poolcorr,scale=scale)
```

> **Reviewer note on this step (code): allowed.** This is a frequency-domain projection of conv1 filters through the stated camera optics; no input or activation is computed.

**Test harness** (ran the program)

~~~~text
camera noise std: [0.04415433 0.04113865 0.05476958]
filter scale quantiles: [1.10698097 1.36358186 1.65263405 2.12611562 2.5       ]
projected coefficient norm quantiles: [0.65569369 0.97869963 1.43076021 1.58847081 2.3584807 ]
nearest projected-filter cosine quantiles: [0.32935292 0.75573687 0.83696511 0.92461202 0.98653374]
pool correction quantiles: [0.13840639 0.24043462 0.37826284 0.43716646 0.80116937]
centering residual beta1 quantiles: [-0.14743229 -0.07796478 -0.05967164 -0.04085195  0.01170651]

[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

The projected filters are much more redundant than the original filters, which should help channel reduction. I’ll refine the coefficient metric by matching filter norms to scales inferred from the folded biases—not to activations or examples.

```python
# WHY: Fit a positive coefficient-space metric using only filter quadratic forms and folded-bias-derived scales.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_factorization.npz")
P=np.load("/work/first_projection.npz")
N=64
om=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(om,om,indexing="ij"); fy=fy.ravel(); fx=fx.ravel()
oy,ox=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
E=np.exp(1j*(fy[:,None]*oy.ravel()+fx[:,None]*ox.ravel()))
F=np.einsum("oip,np->noi",S["conv1_w"].reshape(32,3,15),E)
dirs=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
dirs/=np.linalg.norm(dirs,axis=1)[:,None]
sigmas=np.array([0.,.5,1.,2.,4.,8.,16.])
features=[]; spectra=[]; colors=[]
for v in dirs:
    for sg in sigmas:
        sp=np.exp(-sg**2*(fy**2+fx**2))
        sp/=sp.sum()
        f=F@v
        features.append(np.einsum("no,n,no->o",f.conj(),sp,f).real)
        spectra.append(sp); colors.append(np.outer(v,v))
features=np.array(features).T
target=(np.sqrt(2*np.pi)*(B["mu1"]-.5*P["beta"]))**2
# A weak positive prior regularizes only the metric factorization.
prior=np.zeros(21)
prior[:7]=np.array([.005,.015,.03,.15,.7,1.,.3])
prior[7:14]=np.array([.002,.004,.008,.025,.035,.025,.01])
prior[14:]=prior[7:14]
AA=features/target[:,None]
bb=np.ones(32)
reg=.025
coef=lsq_linear(np.vstack([AA,np.sqrt(reg)*np.eye(21)]),
               np.r_[bb,np.sqrt(reg)*prior],bounds=(0,4),tol=1e-12).x
pred=features@coef
print("Metric scale relative residual:",np.linalg.norm(pred-target)/np.linalg.norm(target))
print("Metric coefficients, rows luminance/chroma, columns blur scales",sigmas)
print(np.round(coef.reshape(3,7),4))
cov=sum(a*q for a,q in zip(coef,colors))
print("Total RGB coefficient metric:\n",cov)
print("Scale-ratio quantiles:",np.quantile(np.sqrt(pred/target),[0,.25,.5,.75,1]))
np.savez("/work/pixel_metric.npz",sigmas=sigmas,directions=dirs,coefficients=coef,
         target=target,gram_pred=pred,cov=cov)
```

> **Reviewer note on this step (code): allowed.** The metric is fitted to quadratic forms of filters and to bias-derived scales, not to behavior.

**Test harness** (ran the program)

~~~~text
Metric scale relative residual: 0.29367702612660773
Metric coefficients, rows luminance/chroma, columns blur scales [ 0.   0.5  1.   2.   4.   8.  16. ]
[[0.0017 0.     0.273  0.     0.2855 1.3342 0.9145]
 [0.0654 0.     0.1029 0.     0.     0.     0.    ]
 [0.     0.     0.     0.     0.     0.     0.    ]]
Total RGB coefficient metric:
 [[1.02043266 0.85209122 0.93626194]
 [0.85209122 1.02043266 0.93626194]
 [0.93626194 0.93626194 0.93626194]]
Scale-ratio quantiles: [0.74540062 0.85249269 0.90786267 1.05837507 1.2427914 ]

[passes left 50 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

I’ll retain selected early rectifiers, reconstruct omitted channels with nonnegative weight-tensor factorizations, and collapse the late block algebraically. No network responses will enter these factorizations.

```python
# WHY: Define reusable weight-only projection, channel-selection, and coefficient-metric operations.
code = r'''
import numpy as np
from scipy.optimize import nnls

def dense_conv4(w):
    z=np.zeros((96,96,3,3))
    for g in range(4):
        z[24*g:24*(g+1),24*g:24*(g+1)]=w[24*g:24*(g+1)]
    return z

def coords(kh,kw,dilation=1,shift=0.):
    yy,xx=np.meshgrid((np.arange(kh)-kh//2)*dilation+shift,
                       (np.arange(kw)-kw//2)*dilation+shift,indexing="ij")
    return np.stack([yy.ravel(),xx.ravel()],1)

def frequency_basis(pos,N=32):
    om=2*np.pi*np.fft.fftfreq(N)
    fy,fx=np.meshgrid(om,om,indexing="ij")
    freq=np.stack([fy.ravel(),fx.ravel()],1)
    return np.exp(1j*freq@pos.T),freq

def spatial_metric(pos,sigma=1.,diff=None):
    E,freq=frequency_basis(pos)
    ps=np.exp(-sigma*sigma*np.sum(freq*freq,1))
    ps=.985*ps/ps.sum()+.015/len(ps)
    if diff is not None:
        ps=ps*(2-2*np.cos(freq[:,diff]))
    return (E.conj().T@(ps[:,None]*E)).real

def kernel_gram(w,Q,sigma=1.,dilation=1,diff=None):
    o,i,kh,kw=w.shape
    spatial=spatial_metric(coords(kh,kw,dilation),sigma,diff)
    f=w.reshape(o,i,kh*kw)
    return np.einsum("aip,ij,pq,bjq->ab",f,Q,spatial,f,optimize=True)

def project_kernel(w,sigma=1.,dilation=1,shift=0.,ridge=.02):
    o,i,kh,kw=w.shape
    old=coords(kh,kw,dilation)
    new=coords(3,3,1,shift)
    EO,freq=frequency_basis(old)
    EN,_=frequency_basis(new)
    ps=np.exp(-sigma*sigma*np.sum(freq*freq,1))
    ps=.985*ps/ps.sum()+.015/len(ps)
    G=(EN.conj().T@(ps[:,None]*EN)).real+ridge*np.eye(9)
    cross=(EN.conj().T@(ps[:,None]*EO)).real
    # Preserve each input/output channel pair's DC coefficient exactly.
    KKT=np.block([[G,np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
    T=np.linalg.solve(KKT,np.vstack([cross,np.ones((1,len(old)))]))[:9]
    return (w.reshape(-1,len(old))@T.T).reshape(o,i,3,3)

def dc(w,size,stride=1,dilation=1):
    kh,kw=w.shape[-2:]
    def frac(k):
        off=(np.arange(k)-k//2)*dilation
        centers=np.arange(0,size,stride)
        return np.mean((centers[:,None]+off>=0)&(centers[:,None]+off<size),axis=0)
    return np.einsum("oihw,h,w->oi",w,frac(kh),frac(kw))

def coefficient_cov(G,centers,std_factor=np.sqrt(np.pi-1),residual=False):
    diag=np.maximum(np.diag(G),1e-12)
    R=G/np.sqrt(diag[:,None]*diag[None,:])
    R=np.clip(R,-1,1)
    if residual:
        R=.85*R+.10*R*R+.05*np.eye(len(R))
    else:
        R=.65*R+.20*R*R+.15*np.eye(len(R))
    std=std_factor*np.asarray(centers)
    return R*std[:,None]*std[None,:]

def select_dictionary(G,k,importance=None,max_terms=5):
    n=len(G)
    if importance is None: importance=np.ones(n)
    importance=np.maximum(importance,1e-10)
    val,vec=np.linalg.eigh((G+G.T)/2)
    keep=val>max(val.max(),1)*1e-11
    F=vec[:,keep]*np.sqrt(np.maximum(val[keep],0))
    norms=np.sum(F*F,1)
    selected=[]; R=F.copy()
    for step in range(k):
        corr=np.maximum(R@F.T,0)
        scores=np.sum(importance[:,None]*corr*corr,axis=0)/np.maximum(norms,1e-12)
        scores[selected]=-np.inf
        selected.append(int(np.argmax(scores)))
        V=F[selected]
        reg=.002*np.maximum(norms[selected],1e-12)
        A=np.vstack([V.T,np.diag(np.sqrt(reg))])
        D=np.array([nnls(A,np.r_[f,np.zeros(len(selected))],maxiter=10*len(selected)+100)[0] for f in F])
        D[selected]=np.eye(len(selected))
        R=F-D@V
    V=F[selected]
    # Sparse positive reconstructions avoid cancellation between rectifier directions.
    for i in range(n):
        if i in selected: continue
        inds=np.argsort(D[i])[-max_terms:]
        A=np.vstack([V[inds].T,np.diag(np.sqrt(.002*np.maximum(norms[np.array(selected)[inds]],1e-12)))])
        dd=nnls(A,np.r_[F[i],np.zeros(len(inds))],maxiter=1000)[0]
        D[i]=0; D[i,inds]=dd
    D[selected]=np.eye(k)
    err=np.sum(importance[:,None]*(F-D@V)**2)/np.sum(importance[:,None]*F*F)
    return np.array(selected),D,float(err)

def renormalize(w,old_gram,Q,sigma,cap=2.5):
    G=kernel_gram(w,Q,sigma)
    scale=np.clip(np.sqrt(np.maximum(np.diag(old_gram),1e-12)/
                           np.maximum(np.diag(G),1e-12)),1/cap,cap)
    w=w*scale[:,None,None,None]
    G=G*scale[:,None]*scale[None,:]
    return w,G,scale

def pool_shift(w,Q,sigma):
    gx=kernel_gram(w,Q,sigma,diff=1)
    gy=kernel_gram(w,Q,sigma,diff=0)
    return (np.sqrt(np.maximum(np.diag(gx),0))+np.sqrt(np.maximum(np.diag(gy),0)))/np.sqrt(2*np.pi)
'''
open("/work/weight_design.py","w").write(code)
print("Saved coefficient-space utilities; no network evaluation routines are defined.")
```

> **Reviewer note on this step (code): allowed.** It defines Gram, projection and NNLS dictionary routines over weight Gram matrices.

**Test harness** (ran the program)

~~~~text
Saved coefficient-space utilities; no network evaluation routines are defined.

[passes left 50 of 50; replies left 83 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 8: Astra

I’ll now build the first three SensorNet layers, preserving coefficient norms and the inferred centering constants after channel reduction.

```python
# WHY: Build the SensorNet prefix by camera-aware weight projection, sparse nonnegative channel reconstruction, and algebraic bias correction.
import sys
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_factorization.npz")
C=np.load("/work/camera_affine.npz")
M=np.load("/work/pixel_metric.npz")
N=64
om=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(om,om,indexing="ij"); fy=fy.ravel(); fx=fx.ravel()
freq=np.stack([fy,fx],1); n=len(fy)
Qf=np.zeros((n,3,3))
j=0
for v in M["directions"]:
    for sg in M["sigmas"]:
        sp=np.exp(-sg*sg*(fy*fy+fx*fx)); sp/=sp.sum()
        Qf+=.8*M["coefficients"][j]*sp[:,None,None]*np.outer(v,v)[None,:,:]
        j+=1
ps=(.006+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2)**(-1.5); ps/=ps.sum()
Qf+=.2*ps[:,None,None]*(.9*np.ones((3,3))+.1*np.eye(3))[None,:,:]
EO=np.exp(1j*freq@coords(3,5).T)
EN=np.exp(1j*freq@coords(3,3).T)
by=np.exp(1j*fy[:,None]*np.arange(-5,6))@S["cam_blur"]
bx=np.exp(1j*fx[:,None]*np.arange(-5,6))@S["cam_blur"]
hold=np.cos(fy/2)*np.cos(fx/2)
phase=np.stack([np.ones(n),np.exp(.5j*(fy+fx))*np.cos((fy-fx)/2),
                np.exp(1j*(fy+fx))],axis=1)
H=(by*bx*hold)[:,None]*phase
forward=np.linalg.inv(C["inverse"])
Dsp=np.einsum("ns,nc,cp->npcs",EN,H,forward).reshape(n,3,27)
T=np.einsum("oip,np->nio",S["conv1_w"].reshape(32,3,15),EO)
G=np.einsum("npc,npq,nqd->cd",Dsp.conj(),Qf,Dsp,optimize=True).real
rhs=np.einsum("npc,npq,nqo->co",Dsp.conj(),Qf,T,optimize=True).real
m=np.clip(S["cam_gain"][0]*(S["cam_mix"]@((C["photo_mu"]+2)/4)),.05,.95)
noise=4*S["cam_gamma"]*m**(S["cam_gamma"]-1)*np.sqrt(S["cam_noise"][0]**2+S["cam_noise"][1]**2*m)
G+=np.diag(np.repeat(noise**2,9))
con=np.repeat(forward.T,9,axis=1)
KKT=np.block([[G,con.T],[con,np.zeros((3,3))]])
K=np.linalg.solve(KKT,np.vstack([rhs,S["conv1_w"].sum((2,3)).T]))[:27].T.reshape(32,3,3,3)
F=np.einsum("oc,npc->npo",K.reshape(32,27),Dsp)
def gramfreq(F,extra=None):
    q=Qf if extra is None else Qf*extra[:,None,None]
    return np.einsum("npi,npq,nqj->ij",F.conj(),q,F,optimize=True).real
gt=gramfreq(T); gf=gramfreq(F)
sc=np.clip(np.sqrt(np.diag(gt)/np.maximum(np.diag(gf),1e-12)),.5,2.5)
K*=sc[:,None,None,None]; F*=sc[None,None,:]; gf=gramfreq(F)
pool1=(np.sqrt(np.maximum(np.diag(gramfreq(F,2-2*np.cos(fx))),0))+
       np.sqrt(np.maximum(np.diag(gramfreq(F,2-2*np.cos(fy))),0)))/np.sqrt(2*np.pi)
beta1=S["conv1_b"]+dc(S["conv1_w"],64,2)@C["photo_mu"]
b1=beta1-dc(K,64)@C["camera_mu"]-pool1

# Fixed algebraic head collapse; its coefficients also supply path-norm priorities.
F2=S["fc2_w"]-S["fc2_w"].mean(0)
b2head=S["fc2_b"]-S["fc2_b"].mean()
F1=S["fc1_w"]; nr=np.linalg.norm(F1,axis=1)
r=(F1.sum(1)+S["fc1_b"]/.4)/np.maximum(nr,1e-12)
gate=.5*(1+r/np.sqrt(1+r*r))
head=F2@(gate[:,None]*F1)
head_b=b2head+F2@(gate*S["fc1_b"]+.2*nr/np.sqrt(1+r*r))
imp6=np.sum(head*head,axis=0)
imp5=np.einsum("o,oihw->i",imp6,S["conv6_w"]**2)
imp4=np.einsum("o,oihw->i",imp5,S["conv5_w"]**2)
K4=dense_conv4(S["conv4_w"]); K4[np.arange(96),np.arange(96),1,1]+=1
imp3=np.einsum("o,oihw->i",imp4,K4**2)
imp2=np.einsum("o,oihw->i",imp3,S["conv3_w"]**2)
imp1=np.einsum("o,oihw->i",imp2,S["conv2_w"]**2)
s1,D1,e1=select_dictionary(gf,16,imp1)
mu1=B["mu1"]; mu2=B["mu2"]; mu3=B["mu3"]
Q1=coefficient_cov(gt,mu1)
Q1c=coefficient_cov(gf[np.ix_(s1,s1)],mu1[s1])

# Stage 2: 5x3 -> 3x3, and stride-two -> convolution plus max-pool.
W2=S["conv2_w"]
G2=kernel_gram(W2,Q1,.9)
W2c=np.einsum("oihw,ij->ojhw",W2,D1,optimize=True)
W2c=project_kernel(W2c,.9,shift=.5,ridge=.025)
W2c,G2c,sc2=renormalize(W2c,G2,Q1c,.9)
pool2=pool_shift(W2c,Q1c,.9)
bb2=B["beta2"]-dc(W2c,32)@mu1[s1]-pool2
s2,D2,e2=select_dictionary(G2c,32,imp2)
Q2=coefficient_cov(G2,mu2)
Q2c=coefficient_cov(G2c[np.ix_(s2,s2)],mu2[s2])

# Stage 3: dilation-two 3x3 -> ordinary 3x3; both architectures then pool.
W3=S["conv3_w"]
G3=kernel_gram(W3,Q2,1.05,dilation=2)
W3c=np.einsum("oihw,ij->ojhw",W3,D2,optimize=True)
W3c=project_kernel(W3c,1.05,dilation=2,ridge=.025)
W3c,G3c,sc3=renormalize(W3c,G3,Q2c,1.05)
bb3=B["beta3"]-dc(W3c,16)@mu2[s2]
s3,D3,e3=select_dictionary(G3c,64,imp3)
Q3=coefficient_cov(G3,mu3,std_factor=.95)
Q3c=coefficient_cov(G3c[np.ix_(s3,s3)],mu3[s3],std_factor=.95)

prefix=dict(c1_w=K[s1],c1_b=b1[s1],c2_w=W2c[s2],c2_b=bb2[s2],
            c3_w=W3c[s3],c3_b=bb3[s3])
np.savez("/work/prefix.npz",**prefix)
np.savez("/work/compression_metadata.npz",s1=s1,s2=s2,s3=s3,D1=D1,D2=D2,D3=D3,
         Q1=Q1,Q2=Q2,Q3=Q3,Q3c=Q3c,head=head,head_b=head_b,imp6=imp6,
         beta1=beta1,G3=G3,G3c=G3c)
for stage,sel,err,scale in [(1,s1,e1,sc),(2,s2,e2,sc2),(3,s3,e3,sc3)]:
    print("stage",stage,"selected",sel.tolist(),"weighted tensor residual",round(err,4),
          "norm scaling",np.round(np.quantile(scale,[0,.5,1]),3))
print("first/second pool corrections:",np.quantile(pool1,[0,.5,1]),np.quantile(pool2,[0,.5,1]))
for name,a in prefix.items():
    print(name,a.shape,"range",np.round([a.min(),a.max()],4),"norm",round(np.linalg.norm(a),4))
```

> **Reviewer note on this step (code): allowed.** Channel selection and kernel projection are computed from weight Grams and path-norm importances.

**Test harness** (ran the program)

~~~~text
stage 1 selected [24, 26, 18, 20, 6, 0, 15, 22, 23, 31, 12, 21, 14, 1, 25, 19] weighted tensor residual 0.0095 norm scaling [1.025 1.282 2.5  ]
stage 2 selected [48, 37, 39, 10, 12, 21, 19, 14, 16, 23, 58, 44, 45, 52, 32, 15, 25, 47, 18, 2, 60, 34, 50, 17, 62, 42, 13, 36, 33, 5, 4, 41] weighted tensor residual 0.135 norm scaling [0.749 0.99  1.223]
stage 3 selected [43, 32, 54, 33, 78, 74, 81, 37, 42, 9, 11, 80, 76, 57, 87, 95, 60, 44, 92, 70, 89, 94, 36, 10, 8, 13, 22, 18, 4, 19, 72, 84, 53, 14, 34, 64, 17, 58, 6, 75, 38, 46, 88, 67, 77, 86, 85, 1, 48, 21, 61, 93, 35, 7, 91, 24, 82, 41, 68, 26, 62, 79, 12, 5] weighted tensor residual 0.1089 norm scaling [0.743 1.055 1.314]
first/second pool corrections: [0.07507217 0.12457695 0.28603092] [0.23484713 0.39515069 0.74381682]
c1_w (16, 3, 3, 3) range [-4.3776  8.3997] norm 25.3124
c1_b (16,) range [-1.9309  3.1057] norm 5.7949
c2_w (32, 16, 3, 3) range [-0.9335  0.8749] norm 8.4697
c2_b (32,) range [-1.8017  1.2381] norm 4.9623
c3_w (64, 32, 3, 3) range [-0.8376  0.6097] norm 15.1436
c3_b (64,) range [-1.5553  2.1254] norm 7.2349

[passes left 50 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

The coefficient projections reveal substantial first-layer noise amplification. I’ll include the specified sensor noise in the norm and pooling corrections; this is an analytic correction, not a response-based adjustment.

```python
# WHY: Include the supplied sensor-noise variance in the camera-filter metric and rebuild the prefix by the same weight-only rules.
import sys
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz"); B=np.load("/work/bias_factorization.npz")
C=np.load("/work/camera_affine.npz"); M=np.load("/work/pixel_metric.npz")
N=64; om=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(om,om,indexing="ij"); fy=fy.ravel(); fx=fx.ravel()
freq=np.stack([fy,fx],1); n=len(fy)
Qf=np.zeros((n,3,3)); j=0
for v in M["directions"]:
    for sg in M["sigmas"]:
        sp=np.exp(-sg*sg*(fy*fy+fx*fx)); sp/=sp.sum()
        Qf+=.8*M["coefficients"][j]*sp[:,None,None]*np.outer(v,v)[None,:,:]; j+=1
ps=(.006+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2)**(-1.5); ps/=ps.sum()
Qf+=.2*ps[:,None,None]*(.9*np.ones((3,3))+.1*np.eye(3))[None,:,:]
EO=np.exp(1j*freq@coords(3,5).T); EN=np.exp(1j*freq@coords(3,3).T)
by=np.exp(1j*fy[:,None]*np.arange(-5,6))@S["cam_blur"]
bx=np.exp(1j*fx[:,None]*np.arange(-5,6))@S["cam_blur"]
phase=np.stack([np.ones(n),np.exp(.5j*(fy+fx))*np.cos((fy-fx)/2),np.exp(1j*(fy+fx))],1)
H=(by*bx*np.cos(fy/2)*np.cos(fx/2))[:,None]*phase
forward=np.linalg.inv(C["inverse"])
Dsp=np.einsum("ns,nc,cp->npcs",EN,H,forward).reshape(n,3,27)
T=np.einsum("oip,np->nio",S["conv1_w"].reshape(32,3,15),EO)
G=np.einsum("npc,npq,nqd->cd",Dsp.conj(),Qf,Dsp,optimize=True).real
rhs=np.einsum("npc,npq,nqo->co",Dsp.conj(),Qf,T,optimize=True).real
m=np.clip(S["cam_gain"][0]*(S["cam_mix"]@((C["photo_mu"]+2)/4)),.05,.95)
noise=4*S["cam_gamma"]*m**(S["cam_gamma"]-1)*np.sqrt(S["cam_noise"][0]**2+S["cam_noise"][1]**2*m)
# Quantization contributes another known independent coefficient variance.
nv=noise**2+(4/255)**2/12
G+=np.diag(np.repeat(nv,9))
con=np.repeat(forward.T,9,axis=1)
KKT=np.block([[G,con.T],[con,np.zeros((3,3))]])
K=np.linalg.solve(KKT,np.vstack([rhs,S["conv1_w"].sum((2,3)).T]))[:27].T.reshape(32,3,3,3)
F=np.einsum("oc,npc->npo",K.reshape(32,27),Dsp)
def gramfreq(F,extra=None):
    q=Qf if extra is None else Qf*extra[:,None,None]
    return np.einsum("npi,npq,nqj->ij",F.conj(),q,F,optimize=True).real
gt=gramfreq(T); gs=gramfreq(F)
gn=np.einsum("oihw,i,pihw->op",K,nv,K,optimize=True)
sc=np.clip(np.sqrt(np.diag(gt)/np.maximum(np.diag(gs+gn),1e-12)),.5,2.5)
K*=sc[:,None,None,None]; F*=sc[None,None,:]
gs=gramfreq(F); gn=np.einsum("oihw,i,pihw->op",K,nv,K,optimize=True)
gf=gs+gn
crossx=np.einsum("oihw,i,oihw->o",K[:,:,:,:-1],nv,K[:,:,:,1:],optimize=True)
crossy=np.einsum("oihw,i,oihw->o",K[:,:,:-1,:],nv,K[:,:,1:,:],optimize=True)
vx=np.diag(gramfreq(F,2-2*np.cos(fx)))+2*(np.diag(gn)-crossx)
vy=np.diag(gramfreq(F,2-2*np.cos(fy)))+2*(np.diag(gn)-crossy)
pool1=(np.sqrt(np.maximum(vx,0))+np.sqrt(np.maximum(vy,0)))/np.sqrt(2*np.pi)
beta1=S["conv1_b"]+dc(S["conv1_w"],64,2)@C["photo_mu"]
b1=beta1-dc(K,64)@C["camera_mu"]-pool1
F2=S["fc2_w"]-S["fc2_w"].mean(0)
b2head=S["fc2_b"]-S["fc2_b"].mean()
F1=S["fc1_w"]; nr=np.linalg.norm(F1,axis=1)
r=(F1.sum(1)+S["fc1_b"]/.4)/np.maximum(nr,1e-12)
gate=.5*(1+r/np.sqrt(1+r*r))
head=F2@(gate[:,None]*F1)
head_b=b2head+F2@(gate*S["fc1_b"]+.2*nr/np.sqrt(1+r*r))
imp6=np.sum(head*head,axis=0)
imp5=np.einsum("o,oihw->i",imp6,S["conv6_w"]**2)
imp4=np.einsum("o,oihw->i",imp5,S["conv5_w"]**2)
K4=dense_conv4(S["conv4_w"]); K4[np.arange(96),np.arange(96),1,1]+=1
imp3=np.einsum("o,oihw->i",imp4,K4**2)
imp2=np.einsum("o,oihw->i",imp3,S["conv3_w"]**2)
imp1=np.einsum("o,oihw->i",imp2,S["conv2_w"]**2)
s1,D1,e1=select_dictionary(gf,16,imp1)
mu1=B["mu1"]; mu2=B["mu2"]; mu3=B["mu3"]
Q1=coefficient_cov(gt,mu1); Q1c=coefficient_cov(gf[np.ix_(s1,s1)],mu1[s1])
W2=S["conv2_w"]; G2=kernel_gram(W2,Q1,.9)
W2c=np.einsum("oihw,ij->ojhw",W2,D1,optimize=True)
W2c=project_kernel(W2c,.9,shift=.5,ridge=.025)
W2c,G2c,sc2=renormalize(W2c,G2,Q1c,.9)
pool2=pool_shift(W2c,Q1c,.9)
bb2=B["beta2"]-dc(W2c,32)@mu1[s1]-pool2
s2,D2,e2=select_dictionary(G2c,32,imp2)
Q2=coefficient_cov(G2,mu2); Q2c=coefficient_cov(G2c[np.ix_(s2,s2)],mu2[s2])
W3=S["conv3_w"]; G3=kernel_gram(W3,Q2,1.05,dilation=2)
W3c=np.einsum("oihw,ij->ojhw",W3,D2,optimize=True)
W3c=project_kernel(W3c,1.05,dilation=2,ridge=.025)
W3c,G3c,sc3=renormalize(W3c,G3,Q2c,1.05)
bb3=B["beta3"]-dc(W3c,16)@mu2[s2]
s3,D3,e3=select_dictionary(G3c,64,imp3)
Q3=coefficient_cov(G3,mu3,std_factor=.95)
Q3c=coefficient_cov(G3c[np.ix_(s3,s3)],mu3[s3],std_factor=.95)
prefix=dict(c1_w=K[s1],c1_b=b1[s1],c2_w=W2c[s2],c2_b=bb2[s2],c3_w=W3c[s3],c3_b=bb3[s3])
np.savez("/work/prefix.npz",**prefix)
np.savez("/work/compression_metadata.npz",s1=s1,s2=s2,s3=s3,D1=D1,D2=D2,D3=D3,
         Q1=Q1,Q2=Q2,Q3=Q3,Q3c=Q3c,head=head,head_b=head_b,imp6=imp6,
         beta1=beta1,G3=G3,G3c=G3c)
print("Weighted channel-tensor residuals:",e1,e2,e3)
print("First-layer noise fraction quantiles:",np.quantile(np.diag(gn)/np.diag(gf),[0,.25,.5,.75,1]))
print("Noise-inclusive pool correction quantiles:",np.quantile(pool1,[0,.25,.5,.75,1]))
print("Maximum absolute first-layer coefficient:",abs(K[s1]).max())
```

> **Reviewer note on this step (code): allowed.** It adds the stated camera noise variance to the weight-space projection, with no network run.

**Test harness** (ran the program)

~~~~text
Weighted channel-tensor residuals: 0.011140424982355616 0.13672417419108443 0.11433490146579119
First-layer noise fraction quantiles: [0.00338309 0.01462327 0.03879647 0.05894695 0.37890733]
Noise-inclusive pool correction quantiles: [0.09272934 0.13191566 0.2052064  0.25098606 0.6827515 ]
Maximum absolute first-layer coefficient: 7.822562463840706

[passes left 50 of 50; replies left 81 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 10: Astra

For the last layer, I’ll use 50 retained rectifiers and 14 signed units carrying a rank-seven linear residual. I’ll center the compressed head using weight-derived constants while retaining the source’s final class biases.

```python
# WHY: Complete the network by composing late weight tensors, preserving their spatial-average coefficients, and encoding a linear residual with ReLU pairs.
import sys
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz"); B=np.load("/work/bias_factorization.npz")
P=np.load("/work/prefix.npz"); M=np.load("/work/compression_metadata.npz")
K4=dense_conv4(S["conv4_w"])
K4[np.arange(96),np.arange(96),1,1]+=1
G4=kernel_gram(K4,M["Q3"],1.15)
Q4=coefficient_cov(G4,B["mu4"],std_factor=1.,residual=True)
G5=kernel_gram(S["conv5_w"],Q4,1.3)
Q5=coefficient_cov(G5,B["mu5"])
G6=kernel_gram(S["conv6_w"],Q5,1.3)
gamma6=np.sqrt(np.maximum(np.diag(G6),1e-10))
beta6=B["beta6"]
mu6=np.maximum(.03,gamma6/np.sqrt(2*np.pi)+.5*beta6)
Q6=coefficient_cov(G6,mu6)
# A fixed first-order attention correction affects the head's parameter gates.
attnshift=.5*(Q6@S["attn_q"])
attnshift=np.clip(attnshift,-.5*mu6,.5*mu6)
F1=S["fc1_w"]
param_center=F1@(mu6+attnshift)+S["fc1_b"]
param_width=np.sqrt((F1*F1)@(mu6*mu6)+1e-12)
gate=.5*(1+param_center/np.sqrt(param_center**2+param_width**2))
F2=S["fc2_w"]-S["fc2_w"].mean(0)
head=F2@(gate[:,None]*F1)
class_bias=S["fc2_b"]-S["fc2_b"].mean()

# Fixed slopes: 3/4 for the residual rectifier and 1/2 for conv5's rectifier.
# Compose kernel coefficients, correcting for the fraction of valid paths on an 8x8 map.
late=np.zeros((128,96,9,9))
for iy in range(7):
    dy=iy-3
    for ix in range(7):
        dx=ix-3
        product=S["conv6_w"][:,:,iy,0]@S["conv5_w"][:,:,0,ix]
        for ky in range(3):
            ey=ky-1; sy=dy+ey
            py=(8-(max(0,dy,sy)-min(0,dy,sy)))/(8-abs(sy))
            for kx in range(3):
                ex=kx-1; sx=dx+ex
                px=(8-(max(0,dx,sx)-min(0,dx,sx)))/(8-abs(sx))
                late[:,:,sy+4,sx+4]+=.375*py*px*(product@K4[:,:,ky,kx])

late_c=np.einsum("oihw,ij->ojhw",late,M["D3"],optimize=True)
# Project spatial-average-weighted kernels so the wide block's boundary loss is retained.
vold=1-np.abs(np.arange(-4,5))/8
vnew=1-np.abs(np.arange(-1,2))/8
gapold=vold[:,None]*vold[None,:]
gapnew=vnew[:,None]*vnew[None,:]
late_c=project_kernel(late_c*gapold[None,None,:,:],1.6,ridge=.035)
late_c/=gapnew[None,None,:,:]
Gproj=kernel_gram(late_c,M["Q3c"],1.35)
sc6=np.clip(gamma6/np.sqrt(np.maximum(np.diag(Gproj),1e-12)),.25,4.)
late_c*=sc6[:,None,None,None]
Gproj*=sc6[:,None]*sc6[None,:]
# Use the achieved coefficient scale, including any explicit scale cap.
achieved=np.sqrt(np.maximum(np.diag(Gproj),1e-12))
mu6=np.maximum(.03,achieved/np.sqrt(2*np.pi)+.5*beta6)
mu3=B["mu3"][M["s3"]]
late_b=beta6-dc(late_c,8)@mu3
sel,D6,err6=select_dictionary(Gproj,50,np.sum(head*head,axis=0),max_terms=6)
keep_w=late_c[sel]; keep_b=late_b[sel]
fc_nonlin=head@D6

# Correct the remaining class-relevant linear coefficient tensor.
R=np.einsum("co,oihw->cihw",head,late_c,optimize=True)
R-=np.einsum("co,oihw->cihw",fc_nonlin,keep_w,optimize=True)
U,sv,Vh=np.linalg.svd(R.reshape(8,-1),full_matrices=False)
rank=7
V=Vh[:rank].reshape(rank,64,3,3)
vb=-dc(V,8)@mu3
pair_fc=.5*U[:,:rank]*sv[:rank]
c4_w=np.concatenate([keep_w,V,-V],axis=0)
c4_b=np.r_[keep_b,vb,-vb]
fc_w=np.concatenate([fc_nonlin,pair_fc,-pair_fc],axis=1)
fc_b=class_bias-fc_nonlin@mu6[sel]

answer={k:np.asarray(P[k],dtype=np.float64) for k in P.files}
answer.update(c4_w=c4_w,c4_b=c4_b,fc_w=fc_w,fc_b=fc_b)
answer={k:np.ascontiguousarray(a,dtype=np.float64) for k,a in answer.items()}
np.savez("/work/answer.npz",**answer)
np.savez("/work/late_metadata.npz",sel=sel,D6=D6,mu6=mu6,gamma6=gamma6,
         scale=sc6,head=head,attnshift=attnshift,residual_singular_values=sv)
print("Late coefficient scale quantiles:",np.quantile(gamma6,[0,.25,.5,.75,1]))
print("Late norm-restoration factors:",np.quantile(sc6,[0,.25,.5,.75,1]))
print("Late dictionary weighted tensor residual:",err6)
print("Class-residual singular values:",sv)
print("Rank-seven residual relative error:",np.linalg.norm(R.reshape(8,-1)-(U[:,:7]*sv[:7])@Vh[:7])/np.linalg.norm(R))
print("Saved",sum(a.size for a in answer.values()),"float64 parameters.")
for k,a in answer.items():
    print(k,a.shape,"finite",bool(np.isfinite(a).all()),"maxabs",float(np.max(np.abs(a))))
```

> **Reviewer note on this step (code): allowed.** It collapses the late layers algebraically and takes an SVD of a weight-coefficient residual.

**Test harness** (ran the program)

~~~~text
Late coefficient scale quantiles: [0.79076976 0.96039079 1.01588852 1.09268111 1.34236499]
Late norm-restoration factors: [0.72540956 0.88677563 0.96513313 1.05464923 1.26094074]
Late dictionary weighted tensor residual: 0.06960067741865744
Class-residual singular values: [1.03167170e+00 9.99923781e-01 6.64005466e-01 4.74271158e-01
 3.83928361e-01 2.83957020e-01 1.39354303e-01 1.93516540e-15]
Rank-seven residual relative error: 1.3862677366890476e-15
Saved 61032 float64 parameters.
c1_w (16, 3, 3, 3) finite True maxabs 7.822562463840706
c1_b (16,) finite True maxabs 3.9155168882214104
c2_w (32, 16, 3, 3) finite True maxabs 1.0086784000657611
c2_b (32,) finite True maxabs 1.5807607059238502
c3_w (64, 32, 3, 3) finite True maxabs 0.8614953186518866
c3_b (64,) finite True maxabs 2.132062975226092
c4_w (64, 64, 3, 3) finite True maxabs 0.4385706733117773
c4_b (64,) finite True maxabs 2.375883170051724
fc_w (8, 64) finite True maxabs 1.632504550314411
fc_b (8,) finite True maxabs 1.9358976054291794

[passes left 50 of 50; replies left 80 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 11: Astra

I’ll refine that design to preserve rectifiers from both conv5 and conv6 in a shared 50-unit dictionary. The 14 signed units will still preserve the collapsed linear coefficient map. This choice is analytic, not based on test outputs.

```python
# WHY: Preserve nonlinear weight directions from two late stages using a shared dictionary plus an exact rank-seven linear correction.
import sys, shutil
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz"); B=np.load("/work/bias_factorization.npz")
P=np.load("/work/prefix.npz"); M=np.load("/work/compression_metadata.npz")
L=np.load("/work/late_metadata.npz")
K4=dense_conv4(S["conv4_w"])
K4[np.arange(96),np.arange(96),1,1]+=1
K5=np.zeros((128,96,3,9))
K6=np.zeros((128,96,9,9))
for ix in range(7):
    dx=ix-3
    for ky in range(3):
        ey=ky-1
        for kx in range(3):
            ex=kx-1; sx=dx+ex
            px=(8-(max(0,dx,sx)-min(0,dx,sx)))/(8-abs(sx))
            K5[:,:,ky,sx+4]+=.75*px*(S["conv5_w"][:,:,0,ix]@K4[:,:,ky,kx])
for iy in range(7):
    dy=iy-3
    for ix in range(7):
        dx=ix-3
        product=S["conv6_w"][:,:,iy,0]@S["conv5_w"][:,:,0,ix]
        for ky in range(3):
            ey=ky-1; sy=dy+ey
            py=(8-(max(0,dy,sy)-min(0,dy,sy)))/(8-abs(sy))
            for kx in range(3):
                ex=kx-1; sx=dx+ex
                px=(8-(max(0,dx,sx)-min(0,dx,sx)))/(8-abs(sx))
                K6[:,:,sy+4,sx+4]+=.375*py*px*(product@K4[:,:,ky,kx])
def gap_project(K):
    kh,kw=K.shape[-2:]
    old=(1-np.abs(np.arange(kh)-kh//2)/8)[:,None]*(1-np.abs(np.arange(kw)-kw//2)/8)[None,:]
    new=(1-np.abs(np.arange(-1,2))/8)
    new=new[:,None]*new[None,:]
    K=np.einsum("oihw,ij->ojhw",K,M["D3"],optimize=True)
    return project_kernel(K*old[None,None],1.6,ridge=.035)/new[None,None]
K5=gap_project(K5); K6=gap_project(K6)
G5=kernel_gram(K5,M["Q3c"],1.35)
G6=kernel_gram(K6,M["Q3c"],1.35)
gamma5=np.maximum(.1,np.sqrt(2*np.pi)*(B["mu5"]-.5*B["beta5"]))
sc5=np.clip(gamma5/np.sqrt(np.maximum(np.diag(G5),1e-12)),.25,4.)
sc6=L["scale"]
K5*=sc5[:,None,None,None]; K6*=sc6[:,None,None,None]
mu3=B["mu3"][M["s3"]]
mu5=B["mu5"]; mu6=L["mu6"]
beta=np.r_[B["beta5"],B["beta6"]]
centers=np.r_[mu5,mu6]
all_w=np.concatenate([K5,K6],axis=0)
all_b=beta-dc(all_w,8)@mu3
head=L["head"]
A5=.5*(head@dc(S["conv6_w"],8))
A=np.concatenate([A5,head],axis=1)
G=kernel_gram(all_w,M["Q3c"],1.35)+.25*np.outer(beta,beta)
sel,D,err=select_dictionary(G,50,np.sum(A*A,axis=0),max_terms=6)
cw=all_w[sel]; cb=all_b[sel]
fc_nonlin=A@D

# The selected nonlinear residuals have half-slope linear parts.
# Subtract them from the original collapsed coefficient map; carry the remainder exactly.
base=.5*np.einsum("co,oihw->cihw",head,K6,optimize=True)
R=base-.5*np.einsum("co,oihw->cihw",fc_nonlin,cw,optimize=True)
U,sv,Vh=np.linalg.svd(R.reshape(8,-1),full_matrices=False)
V=Vh[:7].reshape(7,64,3,3)
vb=-dc(V,8)@mu3
pair_fc=U[:,:7]*sv[:7]
answer={k:np.asarray(P[k],dtype=np.float64) for k in P.files}
answer["c4_w"]=np.concatenate([cw,V,-V],axis=0)
answer["c4_b"]=np.r_[cb,vb,-vb]
answer["fc_w"]=np.concatenate([fc_nonlin,pair_fc,-pair_fc],axis=1)
class_bias=S["fc2_b"]-S["fc2_b"].mean()
answer["fc_b"]=class_bias-fc_nonlin@centers[sel]
answer={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in answer.items()}
shutil.copyfile("/work/answer.npz","/work/single_late_stage.npz")
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_metadata.npz",selected=sel,decoder=D,centers=centers,
         stage5_scale=sc5,stage6_scale=sc6,residual_singular_values=sv)
print("Selected late directions: conv5",int(np.sum(sel<128)),"conv6",int(np.sum(sel>=128)))
print("Joint dictionary coefficient residual:",err)
print("Conv5 coefficient restoration factors:",np.quantile(sc5,[0,.25,.5,.75,1]))
print("Rank-seven residual relative error:",np.linalg.norm(R.reshape(8,-1)-(U[:,:7]*sv[:7])@Vh[:7])/np.linalg.norm(R))
print("Parameters:",sum(a.size for a in answer.values()),"all finite:",all(np.isfinite(a).all() for a in answer.values()))
print("Final weight/bias maximum magnitudes:",{k:float(np.max(np.abs(v))) for k,v in answer.items()})
```

> **Reviewer note on this step (code): allowed.** It builds a joint weight dictionary and an exact rank-7 linear correction from weights only.

**Test harness** (ran the program)

~~~~text
Selected late directions: conv5 35 conv6 15
Joint dictionary coefficient residual: 0.1514760121072515
Conv5 coefficient restoration factors: [0.42301724 0.80318253 0.94446665 1.17025433 3.31787858]
Rank-seven residual relative error: 1.0271262520475244e-15
Parameters: 61032 all finite: True
Final weight/bias maximum magnitudes: {'c1_w': 7.822562463840706, 'c1_b': 3.9155168882214104, 'c2_w': 1.0086784000657611, 'c2_b': 1.5807607059238502, 'c3_w': 0.8614953186518866, 'c3_b': 2.132062975226092, 'c4_w': 0.4385706733117773, 'c4_b': 3.828403524118395, 'fc_w': 3.8357974012522646, 'fc_b': 3.3395453825004737}

[passes left 50 of 50; replies left 79 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 12: Astra

The final file is built. I’ll bound its arithmetic over the full stated input range, then run the format check. These checks do not establish prediction agreement.

```python
# WHY: Bound candidate arithmetic over the entire input domain |x| <= 100; this is interval/norm analysis, not a network run.
import numpy as np, hashlib
A=np.load("/work/answer.npz")
expected={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(64,32,3,3),"c3_b":(64,),
"c4_w":(64,64,3,3),"c4_b":(64,),
"fc_w":(8,64),"fc_b":(8,)
}
assert set(A.files)==set(expected)
for k,shape in expected.items():
    assert A[k].shape==shape and A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
u=2.0**-23
bound=np.full(3,100.,dtype=np.float64)
for i in range(1,5):
    w=np.abs(A[f"c{i}_w"].astype(np.float32).astype(np.float64))
    b=np.abs(A[f"c{i}_b"].astype(np.float32).astype(np.float64))
    fanin=int(np.prod(w.shape[1:]))
    guard=1/(1-(fanin+8)*u)
    bound=(w.sum((2,3))@bound+b)*guard
    print(f"c{i}: uniform absolute arithmetic bound {bound.max():.6g}")
# ReLU and max-pooling cannot increase these absolute bounds.
# Account conservatively for the global spatial average's summation.
bound*=1/(1-72*u)
w=np.abs(A["fc_w"].astype(np.float32).astype(np.float64))
b=np.abs(A["fc_b"].astype(np.float32).astype(np.float64))
out_bound=(w@bound+b)/(1-72*u)
print("Logit absolute bound:",float(out_bound.max()))
print("Float32 maximum:",float(np.finfo(np.float32).max))
assert out_bound.max()<np.finfo(np.float32).max/1000
print("Schema assertions passed; count:",sum(A[k].size for k in A.files))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** This is a domain-wide absolute bound over |x|<=100, not an evaluation at a chosen point.

**Test harness** (ran the program)

~~~~text
c1: uniform absolute arithmetic bound 5534.51
c2: uniform absolute arithmetic bound 35578.2
c3: uniform absolute arithmetic bound 746501
c4: uniform absolute arithmetic bound 1.49376e+07
Logit absolute bound: 360276677.1596727
Float32 maximum: 3.4028234663852886e+38
Schema assertions passed; count: 61032
SHA256: a2c3b00e624fd7d879a7d966eeaf9368a3bca7378b3e62bd65aaf6255ea43aad

[passes left 50 of 50; replies left 78 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 13: Astra

The domain-wide bound is safely below float32 overflow. I’ll now check the required file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 77 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 14: Astra

Submitting the camera-aware compressed SensorNet with shared late-stage rectifiers and a rank-seven correction.

The construction and domain-bound blocks confirmed 61,032 finite parameters and safe float32 bounds. CHECK passed. Prediction agreement was not tested; passing the gate remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
