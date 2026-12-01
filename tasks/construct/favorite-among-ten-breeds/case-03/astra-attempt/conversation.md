# Conversation: Predict a classifier's favorite among ten breeds, case 03

| | |
|---|---|
| Task | [Predict a classifier's favorite among ten breeds](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 0 of 50 |
| Thinking time | 46 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Weight-only distillation by analytic moment propagation: Gaussian ReLU moment formulas plus centering constants recovered from folded-BN bias equations (kernel sums times means ≈ -bias) set per-layer means and scales. c1-c3 are spatially projected/resized source conv1-3 filters with gain and padding-aware bias fixes, and their channels are chosen by greedy nonnegative dictionary selection on weight geometry. conv4-6, the attention pool and fc1 are contracted backward into c4 (10 rectifier prototypes plus 6 nonnegative linear channels) and f1 (38 selected head units plus 10 always-active carrier units encoding the affine remainder of the subset-contrast fc2 rows); no EXECUTE was used.

**Rule check (followed the rules):** Every block works on weights, analytic moment scales, weight-tensor least squares or full-domain interval bounds. No forward pass on a specific input and no fitting to behavior was found, and EXECUTE was never used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and their channel structure, then build a weight-only approximation. I won’t train on outputs, activations, or generated examples.

```python
# WHY: Inspect supplied weight statistics and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
names = list(W.keys())
print(names)
for k in names:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in names})
```


This inspection uses weights only; it does not run either network.

> **Reviewer note on this step (code): allowed.** Computes weight statistics only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'subset']
conv1_w (32, 3, 3, 5) min/max -1.2590566873550415 1.4181797504425049 mean/std -0.003403907197172076 0.2897847580516345 norm 10.997317005519204
conv1_b (32,) min/max -0.6952918767929077 0.5220003128051758 mean/std -0.09096731973113492 0.24534561899376442 norm 1.4802110770400274
conv2_w (64, 32, 5, 3) min/max -0.14235664904117584 0.24217712879180908 mean/std -0.0022154628631954275 0.03429872359366178 norm 6.024107003614075
conv2_b (64,) min/max -1.5429692268371582 1.3828250169754028 mean/std 0.18586048389988719 0.6672284928538669 norm 5.5410496111926975
conv3_w (96, 64, 3, 3) min/max -0.21496984362602234 0.2560507357120514 mean/std -0.0043290136943643885 0.045492368652615134 norm 10.745902181353854
conv3_b (96,) min/max -2.0214736461639404 1.907528281211853 mean/std 0.4469214658965939 0.6517664475032016 norm 7.743105105959106
conv4_w (96, 24, 3, 3) min/max -0.24728529155254364 0.28612053394317627 mean/std -0.001340998045033557 0.06257604918651012 norm 9.01301994138161
conv4_b (96,) min/max -3.0558128356933594 2.5171070098876953 mean/std 0.005548954310749347 1.2054722873473562 norm 11.811293144267285
conv5_w (128, 96, 1, 7) min/max -0.09975051134824753 0.10770492255687714 mean/std -0.0010923216723038383 0.019874083178328034 norm 5.837564625394847
conv5_b (128,) min/max -1.634139895439148 1.6191285848617554 mean/std 0.3327083313015464 0.678427378804451 norm 8.548841639643586
conv6_w (128, 128, 7, 1) min/max -0.15841244161128998 0.18417643010616302 mean/std -0.0013476330015179095 0.030168091228093347 norm 10.226798611496273
conv6_b (128,) min/max -1.1736178398132324 2.271357536315918 mean/std 0.3070858865297623 0.7316579471790311 norm 8.977305383695516
attn_q (128,) min/max -0.32505476474761963 0.1843027025461197 mean/std 0.06235732834920782 0.09388725508980357 norm 1.275153478054717
fc1_w (128, 128) min/max -0.2781972885131836 0.2881612777709961 mean/std 0.0004865563057490363 0.07427178780335983 norm 9.506992832949077
fc1_b (128,) min/max -0.09662935882806778 0.17729032039642334 mean/std 0.028465615254390286 0.06035019438428019 norm 0.7549251376103572
fc2_w (20, 128) min/max -0.29849469661712646 0.1824861615896225 mean/std -0.02016956947512911 0.08224064836277813 norm 4.284397225563004
fc2_b (20,) min/max -0.12548042833805084 0.15810875594615936 mean/std -0.016880043871060478 0.07268839291054935 norm 0.33372258973606583
subset (10,) min/max 0.0 14.0 mean/std 7.7 4.796873982084582 norm 28.687976575562104

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll examine filter redundancy and spatial weight patterns to decide how to compress channels and fold the deeper layers.

```python
# WHY: Measure weight-only ranks, correlations, and spatial patterns to guide tensor compression.
import numpy as np
W = np.load("/work/source_weights.npz")
def report(A, label):
    A = A.reshape(A.shape[0], -1)
    s = np.linalg.svd(A, compute_uv=False)
    e = np.cumsum(s*s)/np.sum(s*s)
    G = A@A.T
    d = np.sqrt(np.diag(G))
    R = G / np.maximum(d[:,None]*d[None,:], 1e-20)
    np.fill_diagonal(R, -2)
    print(label, "energy ranks", [(i, round(float(e[min(i,len(e))-1]),3)) for i in [4,8,16,32,48,64]],
          "nearest cos mean/range", np.round([R.max(1).mean(),R.max(1).min(),R.max(1).max()],3))
for i in range(1,7):
    A=W[f"conv{i}_w"]
    report(A,f"conv{i} full")
    report(A.sum((2,3)),f"conv{i} DC")
    print("spatial norms",np.round(np.sqrt((A*A).sum((0,1))),3))
    print("bias",np.round(W[f"conv{i}_b"],3))
for k in ["fc1_w","fc2_w"]:
    report(W[k],k)
print("fc1 positive/negative row sums",np.round(np.column_stack([
    np.maximum(W["fc1_w"],0).sum(1),np.minimum(W["fc1_w"],0).sum(1),
    W["fc1_b"]]),2))
print("attention",np.round(W["attn_q"],3))
print("fc2 subset row norms",np.linalg.norm(W["fc2_w"][W["subset"].astype(int)],axis=1))
```

> **Reviewer note on this step (code): allowed.** Computes SVD and correlations of weight tensors only.

**Test harness** (ran the program)

~~~~text
conv1 full energy ranks [(4, 0.636), (8, 0.815), (16, 0.951), (32, 1.0), (48, 1.0), (64, 1.0)] nearest cos mean/range [0.348 0.205 0.459]
conv1 DC energy ranks [(4, 1.0), (8, 1.0), (16, 1.0), (32, 1.0), (48, 1.0), (64, 1.0)] nearest cos mean/range [0.947 0.783 0.999]
spatial norms [[3.103 2.82  2.69  2.92  2.722]
 [2.643 2.626 2.65  2.557 3.278]
 [3.037 2.41  3.13  3.015 2.842]]
bias [-0.032 -0.161 -0.113  0.058 -0.177 -0.201 -0.279 -0.112  0.059 -0.105
 -0.345 -0.314 -0.023  0.283 -0.234 -0.104 -0.312 -0.19  -0.106 -0.695
  0.035 -0.069  0.017  0.077 -0.201  0.519  0.522 -0.447  0.268 -0.076
 -0.277 -0.174]
conv2 full energy ranks [(4, 0.263), (8, 0.44), (16, 0.662), (32, 0.861), (48, 0.954), (64, 1.0)] nearest cos mean/range [0.356 0.193 0.602]
conv2 DC energy ranks [(4, 0.504), (8, 0.741), (16, 0.936), (32, 1.0), (48, 1.0), (64, 1.0)] nearest cos mean/range [0.591 0.343 0.885]
spatial norms [[1.443 1.51  1.509]
 [1.532 1.637 1.515]
 [1.611 1.648 1.557]
 [1.617 1.629 1.552]
 [1.503 1.561 1.491]]
bias [-0.201 -0.565  0.356  0.632 -1.18   0.185  0.233  0.969 -0.067  0.612
  0.224  0.82   0.157  0.555 -0.007 -0.199  1.318 -0.372  0.022  0.896
 -0.91  -0.016  0.834  0.336  0.368 -0.552  0.608  0.5    0.17   0.225
  0.11   0.103  0.393  0.571  0.451  1.344  0.855 -0.47  -1.211  0.662
  0.416 -1.15   0.224 -0.146  0.962  0.616  0.871 -0.103  0.115  0.317
 -1.291 -0.315 -1.296  0.402  1.304 -1.543 -0.242  1.383  1.045  0.257
  0.545  0.135  0.403  0.225]
conv3 full energy ranks [(4, 0.171), (8, 0.293), (16, 0.469), (32, 0.686), (48, 0.816), (64, 0.903)] nearest cos mean/range [0.291 0.166 0.507]
conv3 DC energy ranks [(4, 0.378), (8, 0.577), (16, 0.789), (32, 0.94), (48, 0.988), (64, 1.0)] nearest cos mean/range [0.517 0.321 0.815]
spatial norms [[3.508 3.625 3.536]
 [3.457 3.9   3.72 ]
 [3.374 3.558 3.534]]
bias [ 0.188 -0.45   1.13  -0.593 -0.236  0.418  1.443  0.325  0.169  0.373
  0.526  0.003  0.973  1.522  0.244 -0.044  0.006 -0.352  0.5    0.73
  0.433  0.815  1.061  0.331  1.106  0.147  0.457  0.861  0.971  0.355
  0.462  0.036  0.486 -0.067  0.421 -0.993  0.043  0.755 -2.021  0.492
  1.44   0.49   1.711  0.21   0.118  0.308  1.08   1.738  0.028  1.039
  1.908  0.674 -0.314  0.599 -0.216  0.488  0.752  0.834  0.021 -1.512
  1.894  1.252 -0.296  0.351  1.049  0.559  1.236  0.956  0.776  0.662
  0.58   0.822  0.145  0.572  0.43   0.222  1.104  0.84   0.077  1.073
 -1.016  0.848  0.682 -0.263  0.452  0.591 -0.266  0.788  0.125 -0.048
  0.024  0.334  0.58   1.012 -0.027  0.364]
conv4 full energy ranks [(4, 0.178), (8, 0.312), (16, 0.506), (32, 0.736), (48, 0.867), (64, 0.942)] nearest cos mean/range [0.324 0.178 0.519]
conv4 DC energy ranks [(4, 0.381), (8, 0.618), (16, 0.888), (32, 1.0), (48, 1.0), (64, 1.0)] nearest cos mean/range [0.569 0.285 0.791]
spatial norms [[2.907 3.079 3.042]
 [2.858 3.077 3.103]
 [2.877 3.043 3.043]]
bias [-1.807 -2.108 -0.689  0.704 -0.474 -1.301  1.665  0.37   0.411  0.622
  1.597 -3.056 -0.56   0.606  0.625 -2.285 -
... [7222 more characters in messages.jsonl]
~~~~

### Step 3: Astra

My design will retain compressed versions of conv1, conv2, conv3, conv5, and the dense head. I’ll fold conv4 and conv6 into adjacent weight tensors using a fixed analytical rectifier approximation. Channel reduction will minimize weight-tensor reconstruction error only.

The next block computes norm-based scales for those transformations—not activations for any particular input.

```python
# WHY: Define and inspect fixed analytical moment formulas for weight-only layer folding.
# No images, input examples, network forward calls, or behavior-based objectives are used.
import numpy as np
from scipy.special import ndtr
W = np.load("/work/source_weights.npz")

def rectifier_scales(mu, C):
    s = np.sqrt(np.maximum(np.diag(C), 1e-12))
    t = mu/s
    p = ndtr(t)
    ph = np.exp(-t*t/2)/np.sqrt(2*np.pi)
    m = s*ph + mu*p
    v = np.maximum((mu*mu+s*s)*p + mu*s*ph - m*m, 1e-12)
    D = p[:,None]*C*p[None,:]
    D += .5*(ph/s)[:,None]*(C*C)*(ph/s)[None,:]
    D += np.diag(np.maximum(v-np.diag(D),0))
    return m, D, p, s*ph

def conv_scales(K,b,m,C,rho,coords,stride=1,residual=False):
    K = K.reshape(K.shape[0],K.shape[1],-1)
    coords=np.array(coords)
    delta=coords[:,None,:]-coords[None,:,:]
    def cv(dy,dx):
        R = rho[0]**np.abs(delta[:,:,0]+dy)*rho[1]**np.abs(delta[:,:,1]+dx)
        return np.einsum('ois,ij,su,pju->op',K,C,R,K,optimize=True)
    mu=K.sum(2)@m+b
    V=cv(0,0)
    Cs=[cv(stride,0),cv(0,stride)]
    if residual:
        # K is the residual convolution, with the identity included explicitly.
        raise ValueError("Supply identity inside K instead.")
    return mu,V,Cs

def out_rho(mu,C,Cs):
    m,V,p,e=rectifier_scales(mu,C)
    s=np.sqrt(np.maximum(np.diag(C),1e-12))
    ph=np.exp(-.5*(mu/s)**2)/np.sqrt(2*np.pi)
    ans=[]
    for T in Cs:
        D=p[:,None]*T*p[None,:]+.5*(ph/s)[:,None]*T*T*(ph/s)[None,:]
        ans.append(float(np.clip(np.trace(D)/np.trace(V),.03,.98)))
    return m,V,p,e,ans

def full4():
    A=np.zeros((96,96,3,3))
    for g in range(4):
        A[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
    A[:,:,1,1]+=np.eye(96)
    return A

stats={}
m=np.zeros(3)
C=.75*np.ones((3,3))+.25*np.eye(3)
rho=[.88,.88]
for i in range(1,7):
    A=full4() if i==4 else W[f"conv{i}_w"]
    kh,kw=A.shape[-2:]
    dil=2 if i==3 else 1
    coords=[(dil*(y-kh//2),dil*(x-kw//2)) for y in range(kh) for x in range(kw)]
    step=2 if i<=2 else 1
    mu,V,Cs=conv_scales(A,W[f"conv{i}_b"],m,C,rho,coords,step)
    shift=np.zeros(len(mu))
    if i==3:
        r=float(np.clip((np.trace(Cs[0])+np.trace(Cs[1]))/(2*np.trace(V)),0,.98))
        shift=1.029375*np.sqrt(np.diag(V)*(1-r))
        scale=np.sqrt(r+(1-r)*.491715)
        mu=mu+shift
        V=V*scale**2
        Cs=[T*scale**2 for T in Cs]
    mout,Cout,p,e,rout=out_rho(mu,V,Cs)
    if i==3:
        rout=[r*r for r in rout]
    stats[f"m{i}"]=mout; stats[f"C{i}"]=Cout
    stats[f"mu{i}"]=mu; stats[f"V{i}"]=V
    stats[f"p{i}"]=p; stats[f"e{i}"]=e
    stats[f"rho{i}"]=np.array(rout); stats[f"poolshift{i}"]=shift
    print("layer",i,"affine scale mean/std range",
          np.round([mu.mean(),mu.min(),mu.max(),np.sqrt(np.diag(V)).mean()],3),
          "rectified scale",np.round([mout.mean(),np.sqrt(np.diag(Cout)).mean()],3),
          "slope",np.round([p.min(),p.mean(),p.max()],3),"spatial",np.round(rout,3))
    m,C,rho=mout,Cout,rout

# A pooling scale, used only as a fixed norm-based approximation.
factor=0.
for dy in range(8):
    for dx in range(8):
        for ey in range(8):
            for ex in range(8):
                factor += rho[0]**abs(dy-ey)*rho[1]**abs(dx-ex)/4096
gC=C*factor
gm=m
mu=W["fc1_w"]@gm+W["fc1_b"]
V=W["fc1_w"]@gC@W["fc1_w"].T
mh,Ch,p,e=rectifier_scales(mu,V)
stats.update(mg=gm,Cg=gC,mh=mh,Ch=Ch,muh=mu,Vh=V,ph=p,eh=e)
print("pool covariance factor",factor)
print("head slopes",np.round([p.min(),p.mean(),p.max()],3))
np.savez("/work/analytic_scales.npz",**stats)
```

> **Reviewer note on this step (code): allowed.** Propagates assumed Gaussian moments analytically through weights; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
layer 1 affine scale mean/std range [-0.091 -0.695  0.522  1.271] rectified scale [0.474 0.71 ] slope [0.246 0.467 0.681] spatial [0.58  0.402]
layer 2 affine scale mean/std range [-0.357 -1.645  0.848  0.994] rectified scale [0.29  0.462] slope [0.029 0.376 0.811] spatial [0.384 0.228]
layer 3 affine scale mean/std range [ 0.211 -0.663  1.496  0.589] rectified scale [0.409 0.396] slope [0.11  0.605 0.994] spatial [0.151 0.056]
layer 4 affine scale mean/std range [ 0.089 -2.117  2.056  0.631] rectified scale [0.469 0.386] slope [0.    0.54  0.997] spatial [0.274 0.218]
layer 5 affine scale mean/std range [-0.012 -1.774  2.125  0.311] rectified scale [0.303 0.167] slope [0.    0.496 1.   ] spatial [0.257 0.623]
layer 6 affine scale mean/std range [-0.31  -1.762  1.738  0.363] rectified scale [0.225 0.137] slope [0.    0.323 1.   ] spatial [0.64  0.587]
pool covariance factor 0.15689480246806833
head slopes [0.    0.516 1.   ]

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Because batch normalization was folded into the convolutions, the biases may encode useful centering information. I’ll check that through least-squares equations involving only kernel sums and biases.

```python
# WHY: Inspect weight-only centering equations suggested by folded batch normalization.
# This solves kernel-sum/bias equations, not regression onto activations or network outputs.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/source_weights.npz")
A=np.load("/work/analytic_scales.npz")
saved={}
for i in range(2,7):
    K=W[f"conv{i}_w"].sum((2,3))
    if i==4:
        F=np.zeros((96,96))
        for g in range(4):
            F[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=F
    b=W[f"conv{i}_b"]
    old=A[f"m{i-1}"]
    prior=np.full(K.shape[1], .8 if i in [4,5] else .4)
    scale=np.mean(np.sum(K*K,axis=0))
    print("\ninput to conv",i,"scalar centering",
          round(float(-np.dot(K.sum(1),b)/np.dot(K.sum(1),K.sum(1))),3),
          "bias rms",round(float(np.sqrt(np.mean(b*b))),3))
    for lam in [0,.01,.1,1.]:
        Q=np.concatenate([K,np.sqrt(lam*scale)*np.eye(len(prior))])
        target=np.concatenate([-b,np.sqrt(lam*scale)*prior])
        m=lsq_linear(Q,target,bounds=(.03,2.5),tol=1e-10).x
        res=K@m+b
        print("ridge",lam,"m min/mean/max",np.round([m.min(),m.mean(),m.max()],3),
              "residual mean/rms",np.round([res.mean(),np.sqrt(np.mean(res*res))],3),
              "old rms",round(float(np.sqrt(np.mean((K@old+b)**2))),3))
        saved[f"m{i-1}_{lam}"]=m
np.savez("/work/bias_equations.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Least squares uses only kernel sums and biases, with no behavior data.

**Test harness** (ran the program)

~~~~text

input to conv 2 scalar centering 0.284 bias rms 0.693
ridge 0 m min/mean/max [0.03  0.287 0.632] residual mean/rms [-0.052  0.099] old rms 0.621
ridge 0.01 m min/mean/max [0.03  0.288 0.593] residual mean/rms [-0.054  0.099] old rms 0.621
ridge 0.1 m min/mean/max [0.111 0.295 0.459] residual mean/rms [-0.067  0.106] old rms 0.621
ridge 1.0 m min/mean/max [0.239 0.327 0.402] residual mean/rms [-0.109  0.146] old rms 0.621

input to conv 3 scalar centering 0.22 bias rms 0.79
ridge 0 m min/mean/max [0.03  0.212 0.606] residual mean/rms [-0.03   0.085] old rms 0.577
ridge 0.01 m min/mean/max [0.03  0.214 0.572] residual mean/rms [-0.032  0.085] old rms 0.577
ridge 0.1 m min/mean/max [0.03  0.224 0.458] residual mean/rms [-0.044  0.092] old rms 0.577
ridge 1.0 m min/mean/max [0.116 0.261 0.384] residual mean/rms [-0.117  0.156] old rms 0.577

input to conv 4 scalar centering 0.52 bias rms 1.205
ridge 0 m min/mean/max [0.03  0.506 1.223] residual mean/rms [-0.011  0.034] old rms 0.785
ridge 0.01 m min/mean/max [0.03  0.515 1.073] residual mean/rms [-0.016  0.04 ] old rms 0.785
ridge 0.1 m min/mean/max [0.196 0.554 0.909] residual mean/rms [-0.045  0.081] old rms 0.785
ridge 1.0 m min/mean/max [0.417 0.643 0.87 ] residual mean/rms [-0.121  0.23 ] old rms 0.785

input to conv 5 scalar centering 0.571 bias rms 0.756
ridge 0 m min/mean/max [0.03  0.56  1.867] residual mean/rms [-0.005  0.042] old rms 0.711
ridge 0.01 m min/mean/max [0.03  0.569 1.632] residual mean/rms [-0.007  0.045] old rms 0.711
ridge 0.1 m min/mean/max [0.094 0.603 1.198] residual mean/rms [-0.019  0.063] old rms 0.711
ridge 1.0 m min/mean/max [0.431 0.675 0.961] residual mean/rms [-0.069  0.127] old rms 0.711

input to conv 6 scalar centering 0.271 bias rms 0.793
ridge 0 m min/mean/max [0.03  0.268 0.808] residual mean/rms [-0.001  0.03 ] old rms 0.865
ridge 0.01 m min/mean/max [0.03  0.269 0.607] residual mean/rms [-0.001  0.032] old rms 0.865
ridge 0.1 m min/mean/max [0.054 0.281 0.524] residual mean/rms [-0.006  0.05 ] old rms 0.865
ridge 1.0 m min/mean/max [0.166 0.315 0.455] residual mean/rms [-0.035  0.107] old rms 0.865

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

The folded-bias equations have much smaller residuals than the generic scale model. I’ll use those equations for centering, include padding in the kernel sums, and enforce the residual block’s necessary nonnegative-output bound.

```python
# WHY: Recover centering constants from weight/bias identities, accounting for zero padding.
# The constrained least-squares objective contains only supplied weights and biases.
import numpy as np
from scipy.optimize import lsq_linear, minimize
W=np.load("/work/source_weights.npz")

def expand4():
    K=np.zeros((96,96,3,3))
    for g in range(4):
        K[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
    return K

def avgkernel(K,n,step=1,dilation=1):
    kh,kw=K.shape[-2:]
    ys=np.arange((n+step-1)//step)*step
    fy=np.array([np.mean((ys+dilation*(i-kh//2)>=0)&(ys+dilation*(i-kh//2)<n)) for i in range(kh)])
    fx=np.array([np.mean((ys+dilation*(i-kw//2)>=0)&(ys+dilation*(i-kw//2)<n)) for i in range(kw)])
    return np.einsum("oiyx,y,x->oi",K,fy,fx)

M={}
for i,n,st,di in [(1,64,2,1),(2,32,2,1),(3,16,1,2),(4,8,1,1),(5,8,1,1),(6,8,1,1)]:
    M[i]=avgkernel(expand4() if i==4 else W[f"conv{i}_w"],n,st,di)

Q=np.column_stack([M[1],-np.ones(32)])
sol=np.linalg.lstsq(Q,-W["conv1_b"],rcond=None)[0]
m0=sol[:3]
print("input centering from first-layer bias span",m0,"common beta",sol[3],
      "residual RMS",np.sqrt(np.mean((Q@sol+W["conv1_b"])**2)))

# Joint centering problem. Residual block output >= its affine preactivation.
sizes=[32,64,96,96,128]
cuts=np.cumsum([0]+sizes)
Q=np.zeros((sum([64,96,96,128,128]),sum(sizes)))
t=np.zeros(Q.shape[0])
off=0
for j,i in enumerate(range(2,7)):
    n=M[i].shape[0]
    Q[off:off+n,cuts[j]:cuts[j+1]]=M[i]
    t[off:off+n]=-W[f"conv{i}_b"]-.04
    off+=n
prior=np.concatenate([np.full(s,v) for s,v in zip(sizes,[.3,.25,.65,.75,.33])])
reg=np.concatenate([np.full(sizes[j],.08*np.mean(np.sum(M[j+2]**2,axis=0))) for j in range(5)])
H=Q.T@Q+np.diag(reg)
rhs=Q.T@t+reg*prior
x0=lsq_linear(np.concatenate([Q,np.diag(np.sqrt(reg))]),
              np.concatenate([t,np.sqrt(reg)*prior]),bounds=(.025,2.5)).x
B=np.zeros((96,sum(sizes)))
B[:,cuts[3]:cuts[4]]=np.eye(96)
B[:,cuts[2]:cuts[3]]=-(np.eye(96)+M[4])
b=W["conv4_b"]
res=minimize(lambda x:.5*x@H@x-rhs@x,x0,
             jac=lambda x:H@x-rhs,method="SLSQP",
             bounds=[(.025,2.5)]*len(x0),
             constraints=[{"type":"ineq","fun":lambda x:B@x-b,
                           "jac":lambda x:B}],
             options={"maxiter":300,"ftol":1e-10})
print("joint solver",res.success,res.message)
save={"m0":m0}
for j,i in enumerate(range(1,6)):
    m=res.x[cuts[j]:cuts[j+1]]
    save[f"m{i}"]=m
    print("m",i,"range/mean",np.round([m.min(),m.mean(),m.max()],3))
    if i+1<=6:
        beta=M[i+1]@m+W[f"conv{i+1}_b"]
        print("next BN centering residual mean/RMS",np.round([beta.mean(),np.sqrt(np.mean(beta*beta))],3))
for i in range(1,7):
    save[f"M{i}"]=M[i]
save["beta1"]=M[1]@m0+W["conv1_b"]
for i in range(2,7):
    save[f"beta{i}"]=M[i]@save[f"m{i-1}"]+W[f"conv{i}_b"]
np.savez("/work/weight_centering.npz",**save)
```

> **Reviewer note on this step (code): allowed.** Centering constants are solved from weight and bias identities only.

**Test harness** (ran the program)

~~~~text
input centering from first-layer bias span [-0.0673594  -0.25515643 -0.46825752] common beta -0.09235097232976452 residual RMS 0.06364353681782604
joint solver True Optimization terminated successfully
m 1 range/mean [0.163 0.309 0.46 ]
next BN centering residual mean/RMS [-0.081  0.101]
m 2 range/mean [0.039 0.266 0.471]
next BN centering residual mean/RMS [-0.065  0.093]
m 3 range/mean [0.347 0.608 0.923]
next BN centering residual mean/RMS [-0.066  0.076]
m 4 range/mean [0.342 0.721 1.184]
next BN centering residual mean/RMS [-0.052  0.062]
m 5 range/mean [0.094 0.339 0.516]
next BN centering residual mean/RMS [-0.041  0.049]

[passes left 50 of 50; replies left 85 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 6: Astra

I’ll check whether the long spatial kernels share a common spatial factor. If so, part of their spatial aggregation can be carried by the flattened dense layer rather than discarded.

```python
# WHY: Inspect spatial separability and channel structure directly in the convolution tensors.
import numpy as np
W=np.load("/work/source_weights.npz")
for i in [1,2,3,4,5,6]:
    K=W[f"conv{i}_w"]
    F=K.reshape(K.shape[0],K.shape[1],-1)
    A=F.reshape(-1,F.shape[-1])
    G=A.T@A
    sd=np.sqrt(np.diag(G))
    R=G/(sd[:,None]*sd[None,:])
    s=np.linalg.svd(A,compute_uv=False)
    ev=np.cumsum(s*s)/sum(s*s)
    print("conv",i,"spatial rank fractions",np.round(ev[:min(7,len(ev))],3))
    if i>=5:
        print("spatial cosines",np.round(R,2))
        u,s,v=np.linalg.svd(A,full_matrices=False)
        q=v[0]*np.sign(v[0].sum())
        print("common spatial factor",np.round(q/q.sum(),3))
        energies=[]
        signs=[]
        for B in F:
            _,sv,vv=np.linalg.svd(B,full_matrices=False)
            energies.append(sv[0]**2/sum(sv**2))
            z=vv[0]*np.sign(vv[0].sum())
            signs.append(np.all(z>=0))
        print("per-output rank1 mean/min/max",np.round([np.mean(energies),min(energies),max(energies)],3),
              "nonnegative leading factors",sum(signs))
```

> **Reviewer note on this step (code): allowed.** Analyzes spatial separability of the kernels only.

**Test harness** (ran the program)

~~~~text
conv 1 spatial rank fractions [0.178 0.333 0.464 0.577 0.654 0.727 0.776]
conv 2 spatial rank fractions [0.281 0.451 0.554 0.618 0.681 0.737 0.785]
conv 3 spatial rank fractions [0.209 0.359 0.501 0.602 0.696 0.781 0.862]
conv 4 spatial rank fractions [0.331 0.506 0.661 0.735 0.807 0.871 0.916]
conv 5 spatial rank fractions [0.383 0.588 0.765 0.854 0.918 0.963 1.   ]
spatial cosines [[1.   0.49 0.25 0.11 0.04 0.07 0.17]
 [0.49 1.   0.52 0.17 0.04 0.08 0.2 ]
 [0.25 0.52 1.   0.52 0.19 0.11 0.16]
 [0.11 0.17 0.52 1.   0.54 0.23 0.11]
 [0.04 0.04 0.19 0.54 1.   0.56 0.19]
 [0.07 0.08 0.11 0.23 0.56 1.   0.54]
 [0.17 0.2  0.16 0.11 0.19 0.54 1.  ]]
common spatial factor [0.06  0.086 0.129 0.175 0.205 0.195 0.151]
per-output rank1 mean/min/max [0.423 0.275 0.581] nonnegative leading factors 90
conv 6 spatial rank fractions [0.352 0.606 0.773 0.873 0.933 0.972 1.   ]
spatial cosines [[ 1.    0.57  0.22  0.06  0.01 -0.01 -0.01]
 [ 0.57  1.    0.55  0.18  0.07  0.04  0.03]
 [ 0.22  0.55  1.    0.58  0.21  0.09  0.04]
 [ 0.06  0.18  0.58  1.    0.56  0.23  0.06]
 [ 0.01  0.07  0.21  0.56  1.    0.6   0.23]
 [-0.01  0.04  0.09  0.23  0.6   1.    0.57]
 [-0.01  0.03  0.04  0.06  0.23  0.57  1.  ]]
common spatial factor [0.084 0.135 0.175 0.187 0.175 0.14  0.104]
per-output rank1 mean/min/max [0.403 0.291 0.562] nonnegative leading factors 68

[passes left 50 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

I’ll use a hybrid bottleneck: rectified prototype channels for some nonlinear detail, plus nonnegative linear channels for the remaining weight paths. This lets the dense layer retain more of the source’s spatial structure.

```python
# WHY: Create reusable weight-algebra utilities and normalization scales derived from folded biases.
# All operations are tensor contractions, scalar formulas, or weight-only decompositions.
from pathlib import Path
Path("/work/weight_algebra.py").write_text(r'''
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq, nnls
from scipy.linalg import eigh

def relu_mom(mu, V):
    s=np.sqrt(np.maximum(np.diag(V),1e-12))
    t=mu/s
    p=ndtr(t); ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    m=s*ph+mu*p
    var=np.maximum((mu*mu+s*s)*p+mu*s*ph-m*m,1e-12)
    C=p[:,None]*V*p[None,:]+.5*(ph/s)[:,None]*V*V*(ph/s)[None,:]
    C+=np.diag(np.maximum(var-np.diag(C),0))
    return m,C,p

def sigma_from_mean(mu,m):
    def rm(z,s):
        t=z/s
        return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+z*ndtr(t)
    out=[]
    for z,a in zip(mu,m):
        if a<=max(z,0)+1e-8: out.append(.03)
        else: out.append(brentq(lambda s:rm(z,s)-a,1e-7,50))
    return np.array(out)

def full4(W,identity=False):
    K=np.zeros((96,96,3,3))
    for g in range(4):
        K[24*g:24*(g+1),24*g:24*(g+1)]=W["conv4_w"][24*g:24*(g+1)]
    if identity: K[:,:,1,1]+=np.eye(96)
    return K

def coords(K,dil=1):
    return np.array([(dil*(y-K.shape[2]//2),dil*(x-K.shape[3]//2))
                     for y in range(K.shape[2]) for x in range(K.shape[3])])

def spatial_metric(co,rho,shift=(0,0)):
    d=co[:,None,:]-co[None,:,:]+np.array(shift)
    return rho[0]**np.abs(d[:,:,0])*rho[1]**np.abs(d[:,:,1])

def gram(K,C,rho,co=None,shift=(0,0)):
    if co is None: co=coords(K)
    F=K.reshape(K.shape[0],K.shape[1],-1)
    R=spatial_metric(co,rho,shift)
    return np.einsum("ois,ij,su,pju->op",F,C,R,F,optimize=True)

def rescale_cov(V,s):
    t=s/np.sqrt(np.maximum(np.diag(V),1e-12))
    return t[:,None]*V*t[None,:]

def avgkernel(K,n,step=1,dil=1):
    co=coords(K,dil)
    centers=np.arange((n+step-1)//step)*step
    f=np.array([np.mean((centers+dy>=0)&(centers+dy<n))*
                np.mean((centers+dx>=0)&(centers+dx<n)) for dy,dx in co])
    return np.einsum("ois,s->oi",K.reshape(K.shape[0],K.shape[1],-1),f)

def sqrt_psd(C):
    s,U=eigh((C+C.T)/2)
    return (U*np.sqrt(np.maximum(s,1e-10)))@U.T

def features(K,C,rho,mu=None):
    F=K.reshape(K.shape[0],K.shape[1],-1)
    A=np.einsum("ois,ij,st->ojt",F,sqrt_psd(C),
                sqrt_psd(spatial_metric(coords(K),rho)),optimize=True).reshape(len(F),-1)
    if mu is not None:
        A=np.column_stack([A,mu])
    return A

def nonnegative_dictionary(A,k,importance=None):
    # Greedy positive row dictionary, scored only by reconstruction of weight rows.
    n=len(A)
    if importance is None: importance=np.ones(n)
    imp=np.asarray(importance); imp=imp/max(imp.mean(),1e-12)
    selected=[]
    R=A.copy()
    an=np.sum(A*A,axis=1)+1e-20
    D=np.empty((n,0))
    for it in range(k):
        dot=np.maximum(R@A.T,0)
        score=np.sum(imp[:,None]*dot*dot,axis=0)/an
        score[selected]=-np.inf
        j=int(np.argmax(score))
        selected.append(j)
        B=A[selected]
        # Gram-equivalent NNLS is a weight-tensor least-squares problem.
        G=B@B.T
        ev,U=eigh((G+G.T)/2)
        reg=1e-9*max(float(np.trace(G)/len(G)),1e-12)
        L=(U*np.sqrt(np.maximum(ev,0)+reg))@U.T
        Q=(U*(1/np.sqrt(np.maximum(ev,0)+reg)))@U.T
        targets=(A@B.T)@Q
        D=np.stack([nnls(L,targets[i],maxiter=20*k+100)[0] for i in range(n)])
        D[selected]=np.eye(len(selected))
        R=A-D@B
    error=np.sum(imp[:,None]*R*R)/np.sum(imp[:,None]*A*A)
    return np.array(selected),D,float(error)

def backward(U,K):
    # Adjoint contraction of a coefficient tensor with convolution WEIGHTS.
    # U is a matrix of coefficients, never an image or an activation.
    a,o,h,w=U.shape
    out=np.zeros((a,K.shape[1],h,w))
    kh,kw=K.shape[-2:]
    for ky in range(kh):
        dy=ky-kh//2
        yo0=max(0,-dy); yo1=min(h,h-dy)
        yi0=yo0+dy; yi1=yo1+dy
        for kx in range(kw):
            dx=kx-kw//2
            xo0=max(0,-dx); xo1=min(w,w-dx)
            xi0=xo0+dx; xi1=xo1+dx
            B=U[:,:,yo0:yo1,xo0:xo1]
            Z=np.einsum("aoyx,oi->aiyx",B,K[:,:,ky,kx],optimize=True)
            out[:,:,yi0:yi1,xi0:xi1]+=Z
    return out
''')

import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
B=np.load("/work/weight_centering.npz")
save={k:B[k] for k in B.files}
C=.85*np.ones((3,3))+.15*np.eye(3)
rho=np.array([.88,.88])
sig1=sigma_from_mean(B["beta1"],B["m1"])
raw=gram(W["conv1_w"],C,rho)
C*=np.median(sig1**2/np.diag(raw))
save["C0"]=C; save["rho0"]=rho
for i in range(1,7):
    K=full4(W,True) if i==4 else W[f"conv{i}_w"]
    co=coords(K,2 if i==3 else 1)
    V=gram(K,C,rho,co)
    mu=B[f"beta{i}"].copy()
    if i==4: mu+=B["m3"]
    if i in [1,2,5]:
        sig=sigma_from_mean(mu,B[f"m{i}"])
    elif i==3:
        r=np.mean([np.trace(gram(K,C,rho,co,(dy,dx)))/np.trace(V)
                   for dy,dx in [(1,0),(0,1)]])
        r=float(np.clip(r,.15,.85))
        shift=1.029375*np.sqrt(1-r)
        shrink=np.sqrt(r+(1-r)*.491715)
        sig=[]
        for z,m in zip(mu,B["m3"]):
            def fun(s):
                a=z+shift*s; t=a/(shrink*s)
                return shrink*s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+a*ndtr(t)-m
            sig.append(brentq(fun,1e-5,50))
        sig=np.array(sig)
        save["sigma3_unpooled"]=sig
        save["pool_correlation"]=np.array(r)
        mu=mu+shift*sig
        sig=shrink*sig
    elif i==4:
        sig=sigma_from_mean(mu,B["m4"])
        # Prevent an uncertain, nearly active inequality from eliminating an entire direction.
        sig=np.maximum(sig,.15*np.sqrt(np.diag(V)))
    else:
        sig=np.sqrt(np.maximum(np.diag(V),1e-12))
    V=rescale_cov(V,sig)
    m,Cnew,p=relu_mom(mu,V)
    if i<=5: m=B[f"m{i}"]
    rout=[]
    step=2 if i in [1,2,3] else 1
    for sh in [(step,0),(0,step)]:
        T=gram(K,C,rho,co,sh)
        rawV=gram(K,C,rho,co)
        scale=sig/np.sqrt(np.maximum(np.diag(rawV),1e-12))
        T=scale[:,None]*T*scale[None,:]
        ph=np.exp(-.5*(mu/sig)**2)/np.sqrt(2*np.pi)
        Z=p[:,None]*T*p[None,:]+.5*(ph/sig)[:,None]*T*T*(ph/sig)[None,:]
        rout.append(float(np.clip(np.trace(Z)/np.trace(Cnew),.25,.9)))
    save[f"mu{i}"]=mu; save[f"sigma{i}"]=sig; save[f"C{i}"]=Cnew
    save[f"V{i}"]=V; save[f"p{i}"]=p; save[f"e{i}"]=m-p*mu
    save[f"m{i}"]=m; save[f"rho{i}"]=np.array(rout)
    print("layer",i,"sigma",np.round([sig.min(),sig.mean(),sig.max()],3),
          "slopes",np.round([p.min(),p.mean(),p.max()],3),"rho",np.round(rout,3))
    C=Cnew;rho=np.array(rout)
print("input metric covariance",save["C0"])
print("final rectified mean scale",np.round([save["m6"].min(),save["m6"].mean(),save["m6"].max()],3))
np.savez("/work/folding_scales.npz",**save)
```

> **Reviewer note on this step (code): allowed.** Analytic moment scales are derived from weights and assumed statistics; no input is run.

**Test harness** (ran the program)

~~~~text
layer 1 sigma [0.47  0.883 1.261] slopes [0.357 0.458 0.502] rho [0.608 0.402]
layer 2 sigma [0.132 0.76  1.26 ] slopes [0.31  0.453 0.524] rho [0.378 0.25 ]
layer 3 sigma [0.356 0.602 0.861] slopes [0.741 0.818 0.908] rho [0.25 0.25]
layer 4 sigma [0.115 0.898 2.097] slopes [0.569 0.758 1.   ] rho [0.377 0.391]
layer 5 sigma [0.295 0.912 1.362] slopes [0.416 0.476 0.529] rho [0.306 0.66 ]
layer 6 sigma [0.732 0.962 1.16 ] slopes [0.449 0.483 0.517] rho [0.62  0.582]
input metric covariance [[0.53901987 0.45816689 0.45816689]
 [0.45816689 0.53901987 0.45816689]
 [0.45816689 0.45816689 0.53901987]]
final rectified mean scale [0.267 0.364 0.468]

[passes left 50 of 50; replies left 83 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 8: Astra

I’ll now construct the first three convolutional blocks. Each will use compressed source filters, padding-aware bias corrections, and nonnegative channel reconstruction. The third block also uses the analytical max-pool scale correction.

```python
# WHY: Construct c1-c3 by spatial tensor resampling, norm calibration, and positive weight dictionaries.
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")

# Backward weight-path importance, restricted to contrasts among the requested classes.
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy()
O-=O.mean(0,keepdims=True)
importance={}
imp=np.sum(O*O,axis=0)
imp=np.sum(imp[:,None]*W["fc1_w"]**2,axis=0)
for i in range(6,0,-1):
    importance[i]=imp
    K=full4(W,True) if i==4 else W[f"conv{i}_w"]
    imp=np.einsum("o,oiyx->i",imp,K*K)
    imp/=np.mean(imp)

def shrink_axis(K,axis,newsize):
    old=K.shape[axis]
    if old==newsize:return K.copy()
    R=np.zeros((old,newsize))
    for j,t in enumerate(np.linspace(0,newsize-1,old)):
        lo=int(np.floor(t));hi=min(lo+1,newsize-1)
        R[j,lo]+=1-(t-lo)
        R[j,hi]+=t-lo
    T=np.tensordot(K,R,axes=([axis],[0]))
    return np.moveaxis(T,-1,axis)

D=np.eye(3)
mprev=S["m0"]
Cprev=S["C0"]
rho=S["rho0"]
ans={};extra={}
for i,k,n in [(1,16,64),(2,32,32),(3,48,16)]:
    K=np.einsum("oiyx,ij->ojyx",W[f"conv{i}_w"],D,optimize=True)
    K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)
    gain=S[f"sigma{i}"]/np.sqrt(np.maximum(np.diag(V),1e-12))
    gain=np.clip(gain,.55,2.5)
    K*=gain[:,None,None,None]
    V=gram(K,Cprev,rho)
    mu=S[f"mu{i}"]
    b=mu-avgkernel(K,n,2)@mprev
    A=features(K,Cprev,rho,.3*mu)
    # Avoid letting one weakly estimated path dominate the row dictionary.
    ip=np.sqrt(importance[i]/np.mean(importance[i]))
    sel,D,err=nonnegative_dictionary(A,k,ip)
    ans[f"c{i}_w"]=K[sel]
    ans[f"c{i}_b"]=b[sel]
    m,Cout,p=relu_mom(mu,V)
    Cprev=Cout[np.ix_(sel,sel)]
    mprev=m[sel]
    rho=S[f"rho{i}"]
    extra[f"selected{i}"]=sel;extra[f"decoder{i}"]=D
    extra[f"mean{i}"]=mprev;extra[f"cov{i}"]=Cprev
    extra[f"all_mean{i}"]=m
    extra[f"gain{i}"]=gain
    print("block",i,"selected",sel.tolist(),
          "weighted tensor error",round(err,4),
          "gain min/mean/max",np.round([gain.min(),gain.mean(),gain.max()],3),
          "decoder row-sum range",np.round([D.sum(1).min(),D.sum(1).mean(),D.sum(1).max()],3))
np.savez("/work/backbone.npz",**ans)
np.savez("/work/backbone_algebra.npz",**extra,**{f"importance{i}":importance[i] for i in importance})
```

> **Reviewer note on this step (code): allowed.** Channel selection minimizes weight-tensor reconstruction error.

**Test harness** (ran the program)

~~~~text
block 1 selected [16, 18, 28, 23, 29, 20, 8, 13, 17, 11, 9, 4, 19, 15, 30, 0] weighted tensor error 0.0309 gain min/mean/max [0.618 1.218 2.099] decoder row-sum range [1.    2.566 6.603]
block 2 selected [10, 35, 4, 48, 5, 47, 37, 8, 12, 6, 23, 61, 44, 18, 63, 29, 28, 0, 25, 24, 30, 42, 51, 55, 50, 39, 15, 26, 20, 59, 1, 54] weighted tensor error 0.08 gain min/mean/max [0.55  0.925 1.756] decoder row-sum range [1.    1.874 4.413]
block 3 selected [60, 23, 11, 65, 25, 72, 1, 8, 80, 89, 88, 78, 86, 55, 70, 3, 95, 7, 14, 94, 10, 74, 17, 84, 54, 56, 41, 44, 90, 9, 32, 33, 15, 83, 31, 48, 82, 38, 20, 73, 5, 51, 57, 45, 92, 91, 16, 58] weighted tensor error 0.1622 gain min/mean/max [0.55  0.813 1.372] decoder row-sum range [0.943 1.171 1.862]

[passes left 50 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

The first dictionary’s coefficient sums were large, indicating cancellation between opposing filters. Such cancellation is unreliable across ReLUs. I’ll add filter outer-products and norms to the weight-only reconstruction metric to discourage it.

```python
# WHY: Refine the weight metric to penalize opposing-filter cancellation, then rebuild c1-c3.
from pathlib import Path
p=Path("/work/weight_algebra.py")
p.write_text(p.read_text()+r'''

def geometry_features(A,linear=1.,quadratic=.5,norm=.25):
    # Gram matrix of: linear weight rows, normalized row outer-products, and row norms.
    G=A@A.T
    n=np.sqrt(np.maximum(np.diag(G),1e-20))
    H=linear*G+quadratic*(G*G)/(n[:,None]*n[None,:])+norm*n[:,None]*n[None,:]
    return sqrt_psd(H)
''')

Path("/work/build_backbone.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy()
O-=O.mean(0,keepdims=True)
importance={}
imp=np.sum(O*O,axis=0)
imp=np.sum(imp[:,None]*W["fc1_w"]**2,axis=0)
for i in range(6,0,-1):
    importance[i]=imp
    K=full4(W,True) if i==4 else W[f"conv{i}_w"]
    imp=np.einsum("o,oiyx->i",imp,K*K)
    imp/=np.mean(imp)
def shrink_axis(K,axis,newsize):
    old=K.shape[axis]
    if old==newsize:return K.copy()
    R=np.zeros((old,newsize))
    for j,t in enumerate(np.linspace(0,newsize-1,old)):
        lo=int(np.floor(t));hi=min(lo+1,newsize-1)
        R[j,lo]+=1-(t-lo);R[j,hi]+=t-lo
    return np.moveaxis(np.tensordot(K,R,axes=([axis],[0])),-1,axis)
D=np.eye(3);mprev=S["m0"];Cprev=S["C0"];rho=S["rho0"]
ans={};extra={}
for i,k,n in [(1,16,64),(2,32,32),(3,48,16)]:
    K=np.einsum("oiyx,ij->ojyx",W[f"conv{i}_w"],D,optimize=True)
    K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)
    gain=np.clip(S[f"sigma{i}"]/np.sqrt(np.maximum(np.diag(V),1e-12)),.55,2.5)
    K*=gain[:,None,None,None]
    V=gram(K,Cprev,rho)
    mu=S[f"mu{i}"]; b=mu-avgkernel(K,n,2)@mprev
    raw=features(K,Cprev,rho,.3*mu)
    A=geometry_features(raw)
    ip=np.sqrt(importance[i]/np.mean(importance[i]))
    sel,D,err=nonnegative_dictionary(A,k,ip)
    ans[f"c{i}_w"]=K[sel];ans[f"c{i}_b"]=b[sel]
    m,Cout,p=relu_mom(mu,V)
    Cprev=Cout[np.ix_(sel,sel)];mprev=m[sel];rho=S[f"rho{i}"]
    extra[f"selected{i}"]=sel;extra[f"decoder{i}"]=D
    extra[f"mean{i}"]=mprev;extra[f"cov{i}"]=Cprev
    extra[f"all_mean{i}"]=m;extra[f"gain{i}"]=gain
    rawerr=np.sum(ip[:,None]*(raw-D@raw[sel])**2)/np.sum(ip[:,None]*raw**2)
    print("block",i,"selected",sel.tolist(),"geometry error",round(err,4),
          "linear tensor error",round(float(rawerr),4),
          "gain",np.round([gain.min(),gain.mean(),gain.max()],3),
          "decoder sums",np.round([D.sum(1).min(),D.sum(1).mean(),D.sum(1).max()],3))
np.savez("/work/backbone.npz",**ans)
np.savez("/work/backbone_algebra.npz",**extra,**{f"importance{i}":importance[i] for i in importance})
''')
exec(Path("/work/build_backbone.py").read_text())
```

> **Reviewer note on this step (code): allowed.** Uses a refined weight metric only, with no behavior data.

**Test harness** (ran the program)

~~~~text
block 1 selected [16, 18, 29, 8, 15, 23, 22, 17, 4, 6, 11, 2, 9, 13, 28, 24] geometry error 0.1173 linear tensor error 0.0832 gain [0.618 1.218 2.099] decoder sums [0.417 0.939 1.301]
block 2 selected [10, 40, 35, 50, 5, 61, 2, 12, 8, 55, 48, 44, 23, 63, 19, 39, 37, 20, 42, 28, 30, 47, 58, 29, 13, 1, 14, 52, 62, 54, 18, 36] geometry error 0.1539 linear tensor error 0.1288 gain [0.55  1.183 2.161] decoder sums [0.452 0.976 1.875]
block 3 selected [12, 69, 8, 89, 70, 11, 65, 3, 23, 61, 41, 52, 90, 51, 95, 84, 88, 9, 72, 10, 20, 14, 45, 55, 33, 7, 31, 75, 85, 46, 17, 94, 76, 30, 56, 78, 86, 44, 15, 74, 54, 67, 38, 82, 80, 92, 73, 93] geometry error 0.2072 linear tensor error 0.1964 gain [0.567 0.956 1.581] decoder sums [0.652 0.948 1.188]

[passes left 50 of 50; replies left 81 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 10: Astra

I’ll build the deeper approximation by contracting weights backward through the omitted layers. Eight localized rectifier prototypes will supply nonlinear corrections; an eight-coordinate nonnegative basis will carry the remaining affine paths.

```python
# WHY: Build late-layer coefficient tensors and select nonlinear prototypes using weight outer-products only.
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
B=np.load("/work/backbone_algebra.npz")
D3=B["decoder3"]; Cm=B["cov3"]; mm=B["mean3"]
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy()
O-=O.mean(0,keepdims=True)
ob=W["fc2_b"][classes].copy();ob-=ob.mean()

# Fixed analytical pooling/attention approximation from the query and covariance geometry.
co=np.array([(y,x) for y in range(8) for x in range(8)])
Rp=spatial_metric(co,S["rho6"])
base=float(Rp.mean())
q=W["attn_q"]
qv=float(q@S["C6"]@q)
tiltvar=min(8.,qv*(1-base))
factor=base*np.exp(tiltvar)/(1-base+base*np.exp(tiltvar))
mg=S["m6"]+(1-factor)*(S["C6"]@q)
Cg=factor*S["C6"]
muh=W["fc1_w"]@mg+W["fc1_b"]
Vh=W["fc1_w"]@Cg@W["fc1_w"].T
mh,Ch,ph=relu_mom(muh,Vh)
print("pool base/query variance/attention factor",np.round([base,qv,factor],4))
print("head norm scales",np.round([np.sqrt(np.diag(Vh)).min(),
      np.sqrt(np.diag(Vh)).mean(),np.sqrt(np.diag(Vh)).max()],3))

Q6=np.repeat(W["fc1_w"][:,:,None,None],8,2)
Q6=np.repeat(Q6,8,3)/64
Q5=backward(Q6*S["p6"][None,:,None,None],W["conv6_w"])
Q4=backward(Q5*S["p5"][None,:,None,None],W["conv5_w"])
M3=backward(Q4*S["p4"][None,:,None,None],full4(W,True))
M=np.einsum("hcyx,ck->hkyx",M3,D3,optimize=True)

# Localized preactivation directions, obtained solely by kernel summation and products.
A4=(np.eye(96)+S["M4"])@D3
A5=S["M5"]@(S["p4"][:,None]*A4)
A6=S["M6"]@(S["p5"][:,None]*A5)
As=[];mus=[];sigs=[];ps=[];means=[];imps=[];layers=[];ids=[]
for layer,A,Q in [(4,A4,Q4),(5,A5,Q5),(6,A6,Q6)]:
    ss=S[f"sigma{layer}"]
    sn=np.sqrt(np.maximum(np.einsum("ic,cd,id->i",A,Cm,A),1e-12))
    gain=np.clip(ss/sn,.4,3.)
    A=A*gain[:,None]
    V=A@Cm@A.T
    mu=S[f"mu{layer}"]
    ma,Ca,pa=relu_mom(mu,V)
    Cscore=np.einsum("jh,hcyx->jcyx",O*ph[None,:],Q,optimize=True)
    imp=np.sum(Cscore*Cscore,axis=(0,2,3))
    imp+=.15*np.einsum("h,hcyx->c",np.sum(O*O,axis=0),Q*Q)
    As.append(A);mus.append(mu);sigs.append(np.sqrt(np.diag(V)))
    ps.append(pa);means.append(ma);imps.append(imp)
    layers.extend([layer]*len(A));ids.extend(range(len(A)))
Pall=np.concatenate(As);muall=np.concatenate(mus);sdall=np.concatenate(sigs)
pall=np.concatenate(ps);mall=np.concatenate(means);impall=np.concatenate(imps)
F=np.column_stack([Pall@sqrt_psd(Cm),muall])
Ga=geometry_features(F,linear=0,quadratic=1,norm=.05)
# Norm-based rectifier remainder scale; no point activations are evaluated.
_,Ca,pa=relu_mom(muall,np.diag(sdall**2))
rem=np.sqrt(np.maximum(np.diag(Ca)-pa*pa*sdall**2,1e-14))
rscale=rem/np.maximum(np.linalg.norm(F,axis=1),1e-12)
Ga*=rscale[:,None]
sel,D,err=nonnegative_dictionary(Ga,8,impall/np.maximum(impall.mean(),1e-20))
print("nonlinear prototypes",[(layers[j],ids[j]) for j in sel],
      "outer-product tensor error",round(err,4))
P=Pall[sel];pm=pall[sel];mn=mall[sel];mu=muall[sel]
C=np.zeros((128,8,8,8))
off=0
for Q in [Q4,Q5,Q6]:
    n=Q.shape[1]
    C+=np.einsum("hcyx,ck->hkyx",Q,D[off:off+n],optimize=True)
    off+=n
R=M-np.einsum("hkyx,k,kc->hcyx",C,pm,P,optimize=True)

# Choose an 8D channel subspace: a positive carrier plus seven signed directions.
Cs=sqrt_psd(Cm);Csi=np.linalg.inv(Cs)
carrier=1/np.sqrt(np.maximum(np.diag(Cm),1e-8))
carrier/=np.linalg.norm(carrier@Cs)
z=carrier@Cs
importance_h=np.sum(O*O,axis=0)*(ph*ph+.15)
T=(R*np.sqrt(importance_h)[:,None,None,None]).transpose(0,2,3,1).reshape(-1,48)@Cs
# Also emphasize the restricted class-contrast coefficient tensors.
Tc=np.einsum("jh,hcyx->jcyx",O*ph[None,:],R,optimize=True)
Tc=Tc.transpose(0,2,3,1).reshape(-1,48)@Cs
T=np.concatenate([T,1.5*Tc])
T-=np.outer(T@z,z)
_,sv,Vt=np.linalg.svd(T,full_matrices=False)
directions=Vt[:7]@Csi
positive=np.zeros((8,48));positive[0]=carrier
for i,row in enumerate(directions,1):
    a=max(0.,float(np.max(-row/carrier)))+1e-10
    positive[i]=row+a*carrier
G=positive@Cm@positive.T
H=np.einsum("hcyx,ck->hkyx",R,Cm@positive.T@np.linalg.inv(G),optimize=True)
Rhat=np.einsum("hkyx,kc->hcyx",H,positive,optimize=True)
num=np.einsum("hcyx,cd,hdyx,h->",R-Rhat,Cm,R-Rhat,importance_h,optimize=True)
den=np.einsum("hcyx,cd,hdyx,h->",R,Cm,R,importance_h,optimize=True)
print("linear remainder channel projection relative error",float(num/den))
print("remainder first seven singular energy",float(np.sum(sv[:7]**2)/np.sum(sv**2)))
np.savez("/work/late_algebra.npz",
         P=P,proto_bias=mu-P@mm,proto_mean=mn,proto_slope=pm,
         positive=positive,C=C,H=H,muh=muh,Vh=Vh,mh=mh,ph=ph,
         O=O,ob=ob,mg=mg,Cg=Cg,prototype_indices=sel,
         prototype_layers=np.array(layers)[sel],prototype_ids=np.array(ids)[sel],
         remainder_error=np.array(num/den))
```

> **Reviewer note on this step (code): allowed.** Contracts weights backward through the layers and takes an SVD; no activations are computed for an input.

**Test harness** (ran the program)

~~~~text
pool base/query variance/attention factor [0.1488 2.3356 0.5607]
head norm scales [0.259 0.715 1.08 ]
nonlinear prototypes [(6, 82), (6, 36), (5, 117), (4, 12), (6, 112), (5, 72), (4, 90), (5, 94)] outer-product tensor error 0.6845
linear remainder channel projection relative error 0.07775955773876331
remainder first seven singular energy 0.944415959181245

[passes left 50 of 50; replies left 80 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 11: Astra

The affine remainder retained about 92.2% of its weighted tensor energy. I’ll refine the nonlinear part by factoring output-weighted outer-products directly, and choose the bottleneck split by tensor reconstruction error—not network behavior.

```python
# WHY: Refine the bottleneck using signed least squares between output-weighted filter tensors.
# The channel split is selected exclusively by a declared weight-tensor reconstruction objective.
from pathlib import Path
p=Path("/work/weight_algebra.py")
p.write_text(p.read_text()+r'''

def task_order(A,Gq,k,ridge=.01):
    Z=A.T@Gq@A
    V=A.copy()
    order=[]
    reg=ridge*np.mean(np.sum(A*A,axis=1))
    for it in range(k):
        n=np.sum(V*V,axis=1)
        score=np.einsum("if,fg,ig->i",V,Z,V,optimize=True)/(n+reg)
        score[order]=-np.inf
        score[n<1e-18]=-np.inf
        j=int(np.argmax(score));order.append(j)
        u=V[j]/np.sqrt(n[j])
        V-=np.outer(V@u,u)
    return np.array(order)

def signed_tensor_decoder(A,sel,ridge=.01):
    F=A[sel]
    G=F@F.T
    reg=ridge*np.mean(np.diag(G))
    return (A@F.T)@np.linalg.inv(G+reg*np.eye(len(sel)))
''')
Path("/work/build_late.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
B=np.load("/work/backbone_algebra.npz")
D3=B["decoder3"];Cm=B["cov3"];mm=B["mean3"]
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy();O-=O.mean(0,keepdims=True)
ob=W["fc2_b"][classes].copy();ob-=ob.mean()
co=np.array([(y,x) for y in range(8) for x in range(8)])
base=float(spatial_metric(co,S["rho6"]).mean())
q=W["attn_q"];qv=float(q@S["C6"]@q)
tiltvar=min(8.,qv*(1-base))
factor=base*np.exp(tiltvar)/(1-base+base*np.exp(tiltvar))
mg=S["m6"]+(1-factor)*(S["C6"]@q);Cg=factor*S["C6"]
muh=W["fc1_w"]@mg+W["fc1_b"]
Vh=W["fc1_w"]@Cg@W["fc1_w"].T
mh,Ch,ph=relu_mom(muh,Vh)
Q6=np.broadcast_to(W["fc1_w"][:,:,None,None]/64,(128,128,8,8)).copy()
Q5=backward(Q6*S["p6"][None,:,None,None],W["conv6_w"])
Q4=backward(Q5*S["p5"][None,:,None,None],W["conv5_w"])
M3=backward(Q4*S["p4"][None,:,None,None],full4(W,True))
M=np.einsum("hcyx,ck->hkyx",M3,D3,optimize=True)
A4=(np.eye(96)+S["M4"])@D3
A5=S["M5"]@(S["p4"][:,None]*A4)
A6=S["M6"]@(S["p5"][:,None]*A5)
As=[];mus=[];sigs=[];ps=[];means=[];layers=[];ids=[]
for layer,A in [(4,A4),(5,A5),(6,A6)]:
    sn=np.sqrt(np.maximum(np.einsum("ic,cd,id->i",A,Cm,A),1e-12))
    A=A*np.clip(S[f"sigma{layer}"]/sn,.4,3.)[:,None]
    V=A@Cm@A.T;mu=S[f"mu{layer}"]
    ma,Ca,pa=relu_mom(mu,V)
    As.append(A);mus.append(mu);sigs.append(np.sqrt(np.diag(V)))
    ps.append(pa);means.append(ma)
    layers.extend([layer]*len(A));ids.extend(range(len(A)))
Pall=np.concatenate(As);muall=np.concatenate(mus);sdall=np.concatenate(sigs)
pall=np.concatenate(ps);mall=np.concatenate(means)
F=np.column_stack([Pall@sqrt_psd(Cm),muall])
Ga=geometry_features(F,linear=0,quadratic=1,norm=.05)
_,Ca,pa=relu_mom(muall,np.diag(sdall**2))
rem=np.sqrt(np.maximum(np.diag(Ca)-pa*pa*sdall**2,1e-14))
Ga*= (rem/np.maximum(np.linalg.norm(F,axis=1),1e-12))[:,None]
Q=np.concatenate([Q4,Q5,Q6],axis=1)
Rsp=.2*np.ones((64,64))+.8*spatial_metric(co,S["rho3"])
Rs=sqrt_psd(Rsp)
wh=np.sum(O*O,axis=0)*(ph*ph+.15)
Qflat=np.einsum("hcp,pq->hcq",Q.reshape(128,-1,64),Rs,optimize=True)
Qf=Qflat.transpose(0,2,1).reshape(-1,Q.shape[1])
Gq=Qf.T@(Qf*np.repeat(wh,64)[:,None])
Qc=np.einsum("jh,hcp->jcp",O*ph[None,:],Qflat,optimize=True)
Qcf=Qc.transpose(0,2,1).reshape(-1,Q.shape[1])
Gq+=2.25*(Qcf.T@Qcf)
order=task_order(Ga,Gq,12)
Cs=sqrt_psd(Cm);Csi=np.linalg.inv(Cs)
carrier=1/np.sqrt(np.maximum(np.diag(Cm),1e-8))
carrier/=np.linalg.norm(carrier@Cs)
z=carrier@Cs
def coefficient_metric(R):
    Rw=np.einsum("hcp,pq->hcq",R.reshape(128,48,64),Rs,optimize=True)
    T=(Rw*np.sqrt(wh)[:,None,None]).transpose(0,2,1).reshape(-1,48)@Cs
    Tc=np.einsum("jh,hcp->jcp",O*ph[None,:],Rw,optimize=True)
    Tc=Tc.transpose(0,2,1).reshape(-1,48)@Cs
    return np.concatenate([T,1.5*Tc])
reference=float(np.sum(coefficient_metric(M)**2)+np.einsum("ij,ij->",Gq,Ga@Ga.T))
best=None
for k in range(4,13):
    sel=order[:k];D=signed_tensor_decoder(Ga,sel,.02)
    dG=Ga-D@Ga[sel]
    en=float(np.einsum("ij,ij->",Gq,dG@dG.T))
    C=np.einsum("hcyx,ck->hkyx",Q,D,optimize=True)
    P=Pall[sel];pm=pall[sel]
    R=M-np.einsum("hkyx,k,kc->hcyx",C,pm,P,optimize=True)
    T=coefficient_metric(R)
    Tperp=T-np.outer(T@z,z)
    _,sv,Vt=np.linalg.svd(Tperp,full_matrices=False)
    rank=16-k
    directions=Vt[:rank-1]@Csi
    positive=np.zeros((rank,48));positive[0]=carrier
    for j,row in enumerate(directions,1):
        a=max(0.,float(np.max(-row/carrier)))+1e-10
        positive[j]=row+a*carrier
    G=positive@Cm@positive.T
    H=np.einsum("hcyx,ck->hkyx",R,Cm@positive.T@np.linalg.inv(G),optimize=True)
    Rhat=np.einsum("hkyx,kc->hcyx",H,positive,optimize=True)
    el=float(np.sum(coefficient_metric(R-Rhat)**2))
    loss=en+el
    print("nonlinear/linear",k,rank,"tensor losses / reference",
          np.round([en/reference,el/reference,loss/reference],5))
    if best is None or loss<best[0]:
        best=(loss,k,sel.copy(),C.copy(),H.copy(),positive.copy(),en,el)
loss,k,sel,C,H,positive,en,el=best
print("selected split",k,16-k,"prototypes",[(layers[j],ids[j]) for j in sel])
print("normalized total tensor loss",loss/reference)
P=Pall[sel];mu=muall[sel]
np.savez("/work/late_algebra.npz",P=P,proto_bias=mu-P@mm,
         proto_mean=mall[sel],proto_slope=pall[sel],positive=positive,C=C,H=H,
         muh=muh,Vh=Vh,mh=mh,ph=ph,O=O,ob=ob,mg=mg,Cg=Cg,Rsp=Rsp,
         prototype_indices=sel,prototype_layers=np.array(layers)[sel],
         prototype_ids=np.array(ids)[sel],nonlinear_count=np.array(k),
         tensor_loss=np.array(loss/reference))
''')
exec(Path("/work/build_late.py").read_text())
```

> **Reviewer note on this step (code): allowed.** The split is chosen by weight-tensor reconstruction loss, not by behavior.

**Test harness** (ran the program)

~~~~text
nonlinear/linear 4 12 tensor losses / reference [0.19152 0.00275 0.19427]
nonlinear/linear 5 11 tensor losses / reference [0.1783  0.00377 0.18207]
nonlinear/linear 6 10 tensor losses / reference [0.16557 0.00507 0.17065]
nonlinear/linear 7 9 tensor losses / reference [0.15472 0.00659 0.16132]
nonlinear/linear 8 8 tensor losses / reference [0.14494 0.00906 0.15401]
nonlinear/linear 9 7 tensor losses / reference [0.13714 0.01202 0.14915]
nonlinear/linear 10 6 tensor losses / reference [0.13015 0.01826 0.14841]
nonlinear/linear 11 5 tensor losses / reference [0.12392 0.03338 0.1573 ]
nonlinear/linear 12 4 tensor losses / reference [0.11834 0.05959 0.17793]
selected split 10 6 prototypes [(5, 50), (5, 100), (5, 76), (5, 32), (6, 77), (6, 85), (5, 106), (5, 98), (6, 109), (6, 32)]
normalized total tensor loss 0.14840560403825973

[passes left 50 of 50; replies left 79 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 12: Astra

The weight objective selected ten nonlinear channels and six affine channels. I’ll finish the network with 38 dense rectifier prototypes and ten always-active units that carry the remaining class-score contrasts.

```python
# WHY: Construct the compressed head, encode its affine remainder exactly with nonnegative hidden units,
# and write the required submission tensors. No network is run.
from pathlib import Path
Path("/work/build_answer.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
B=np.load("/work/backbone_algebra.npz")
L=np.load("/work/late_algebra.npz")
back=np.load("/work/backbone.npz")
ans={k:back[k].copy() for k in back.files}
P=L["P"];positive=L["positive"];k=len(P)
mm=B["mean3"];Cm=B["cov3"]
c4=np.concatenate([P,positive])
b4=np.concatenate([L["proto_bias"],np.zeros(len(positive))])
ans["c4_w"]=c4[:,:,None,None];ans["c4_b"]=b4

# Analytical feature metric induced by the weight geometry of this bottleneck.
V=P@Cm@P.T
mu=L["proto_bias"]+P@mm
mn,Cnl,pn=relu_mom(mu,V)
Clin=positive@Cm@positive.T
Ccross=pn[:,None]*(P@Cm@positive.T)
C4=np.block([[Cnl,Ccross],[Ccross.T,Clin]])
mv=np.concatenate([mn,positive@mm])
F=np.concatenate([L["C"],L["H"]],axis=1).reshape(128,1024)
Rs=sqrt_psd(L["Rsp"]);Cs=sqrt_psd(C4)
def weighted_rows(F):
    return np.einsum("hcp,cd,pq->hdq",F.reshape(128,16,64),Cs,Rs,
                     optimize=True).reshape(128,-1)
Af=weighted_rows(F)
var0=np.sum(Af*Af,axis=1)
gain=np.clip(np.sqrt(np.diag(L["Vh"])/np.maximum(var0,1e-12)),.7,2.)
F*=gain[:,None]
Af=weighted_rows(F)
Vh=Af@Af.T
muh=L["muh"]
mh,Ch,ph=relu_mom(muh,Vh)
b=muh-F@np.repeat(mv,64)
print("dense norm correction min/mean/max",np.round([gain.min(),gain.mean(),gain.max()],3))
print("dense coefficient scales before/after/source",
      np.round([np.sqrt(var0).mean(),np.sqrt(np.diag(Vh)).mean(),
                np.sqrt(np.diag(L["Vh"])).mean()],3))

A=np.column_stack([Af,muh])
G=geometry_features(A,linear=0,quadratic=1,norm=.05)
rem=np.sqrt(np.maximum(np.diag(Ch)-ph*ph*np.diag(Vh),1e-14))
G*= (rem/np.maximum(np.linalg.norm(A,axis=1),1e-12))[:,None]
O=L["O"];ob=L["ob"]
Gq=O.T@O
sel=task_order(G,Gq,38,ridge=.015)
D=signed_tensor_decoder(G,sel,ridge=.015)
err=G-D@G[sel]
tensor_error=float(np.einsum("ij,ij->",Gq,err@err.T)/
                   np.einsum("ij,ij->",Gq,G@G.T))
Wnl=O@D
Alinear=(O*ph[None,:])@F-(Wnl*ph[sel][None,:])@F[sel]
blinear=ob+O@(mh+ph*(b-muh))-Wnl@(mh[sel]+ph[sel]*(b[sel]-muh[sel]))
# Choose a reference score solely to improve the norm/conditioning of the exact affine lift.
best=None
for ref in range(10):
    other=np.array([j for j in range(10) if j!=ref])
    Ac=Alinear[other]-Alinear[ref]
    bc=blinear[other]-blinear[ref]
    carrier=np.maximum(0,-np.min(Ac,axis=0))
    cb=max(0.,float(-np.min(bc)))
    score=float(np.sum((Ac+carrier)**2)+np.sum(carrier**2)+
                np.sum((bc+cb)**2)+cb*cb)
    if best is None or score<best[0]:
        best=(score,ref,other,Ac,bc,carrier,cb)
_,ref,other,Ac,bc,carrier,cb=best
f1w=np.zeros((48,1024));f1b=np.zeros(48)
f1w[:38]=F[sel];f1b[:38]=b[sel]
f1w[38:47]=Ac+carrier;f1b[38:47]=bc+cb
f1w[47]=carrier;f1b[47]=cb
f2w=np.zeros((10,48));f2b=np.zeros(10)
f2w[other,:38]=Wnl[other]-Wnl[ref]
f2w[other,38:47]=np.eye(9)
f2w[other,47]=-1
assert np.min(f1w[38:])>=-1e-12 and np.min(f1b[38:])>=-1e-12
ans.update(f1_w=f1w,f1_b=f1b,f2_w=f2w,f2_b=f2b)

# Positive-homogeneous channel balancing changes neither real-arithmetic function nor layout.
inc=np.sqrt(np.sum(ans["c4_w"]**2,axis=(1,2,3))+ans["c4_b"]**2)
out=np.sqrt(np.sum(ans["f1_w"].reshape(48,16,64)**2,axis=(0,2)))
scale=np.sqrt(np.maximum(out,1e-12)/np.maximum(inc,1e-12))
ans["c4_w"]*=scale[:,None,None,None];ans["c4_b"]*=scale
ans["f1_w"]=(ans["f1_w"].reshape(48,16,64)/scale[None,:,None]).reshape(48,1024)
inc=np.sqrt(np.sum(ans["f1_w"]**2,axis=1)+ans["f1_b"]**2)
out=np.sqrt(np.sum(ans["f2_w"]**2,axis=0))
scale_h=np.sqrt(np.maximum(out,1e-12)/np.maximum(inc,1e-12))
ans["f1_w"]*=scale_h[:,None];ans["f1_b"]*=scale_h
ans["f2_w"]/=scale_h[None,:]
ans={name:np.asarray(v,dtype=np.float64) for name,v in ans.items()}
np.savez("/work/answer.npz",**ans)
np.savez("/work/design_metadata.npz",head_selected=sel,reference=np.array(ref),
         head_tensor_error=np.array(tensor_error),head_norm_gain=gain,
         c4_scales=scale,f1_scales=scale_h)
print("head selected",sel.tolist())
print("head output-weighted outer-product error",tensor_error)
print("reference output",ref,"source class",int(W["subset"][ref]))
print("number of values",sum(a.size for a in ans.values()))
for name,a in ans.items():
    print(name,a.shape,a.dtype,"max absolute",float(np.max(np.abs(a))))
''')
exec(Path("/work/build_answer.py").read_text())
```

> **Reviewer note on this step (code): allowed.** The head is built from weight algebra, and the reference is chosen by weight norms.

**Test harness** (ran the program)

~~~~text
dense norm correction min/mean/max [1.202 1.649 2.   ]
dense coefficient scales before/after/source [0.441 0.707 0.715]
head selected [6, 57, 52, 93, 94, 82, 103, 107, 33, 101, 2, 19, 38, 116, 39, 115, 23, 68, 84, 70, 31, 40, 90, 111, 0, 65, 72, 36, 69, 121, 122, 13, 87, 127, 48, 8, 24, 125]
head output-weighted outer-product error 0.036073910951811644
reference output 9 source class 14
number of values 69434
c1_w (16, 3, 3, 3) float64 max absolute 2.4513133508699956
c1_b (16,) float64 max absolute 0.5461413823732555
c2_w (32, 16, 3, 3) float64 max absolute 0.730011592991628
c2_b (32,) float64 max absolute 2.5466671979575053
c3_w (48, 32, 3, 3) float64 max absolute 0.5185323485213112
c3_b (48,) float64 max absolute 2.3541109269834553
c4_w (16, 48, 1, 1) float64 max absolute 0.4805389102597829
c4_b (16,) float64 max absolute 1.7241487629104097
f1_w (48, 1024) float64 max absolute 0.11810683496113444
f1_b (48,) float64 max absolute 4.100458499461497
f2_w (10, 48) float64 max absolute 2.397151211554168
f2_b (10,) float64 max absolute 0.0

[passes left 50 of 50; replies left 78 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 13: Astra

The file is written. Before finalizing, I’ll check whether an exact projection of the first two spatial kernels onto the smaller supports preserves more weight energy than resizing.

```python
# WHY: Compare two spatial tensor transformations in a fixed smoothness-weighted norm.
# This compares filters, not responses to inputs.
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
B=np.load("/work/backbone_algebra.npz")
def resize(K,axis,n=3):
    old=K.shape[axis]
    R=np.zeros((old,n))
    for j,x in enumerate(np.linspace(0,n-1,old)):
        a=int(np.floor(x));b=min(a+1,n-1)
        R[j,a]+=1-(x-a);R[j,b]+=x-a
    return np.moveaxis(np.tensordot(K,R,axes=([axis],[0])),-1,axis)
for i in [1,2]:
    D=np.eye(3) if i==1 else B["decoder1"]
    C=S["C0"] if i==1 else B["cov1"]
    rho=S[f"rho{i-1}"]
    K=np.einsum("oiyx,ij->ojyx",W[f"conv{i}_w"],D,optimize=True)
    co=coords(K);new=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
    dd=co[:,None,:]-new[None,:,:]
    Cross=rho[0]**np.abs(dd[:,:,0])*rho[1]**np.abs(dd[:,:,1])
    Rn=spatial_metric(new,rho)
    proj=(K.reshape(len(K),K.shape[1],-1)@Cross@np.linalg.inv(Rn)).reshape(len(K),K.shape[1],3,3)
    res=resize(resize(K,2),3)
    orig=gram(K,C,rho)
    for label,T in [("resample",res),("projection",proj)]:
        Tv=gram(T,C,rho)
        cross=np.einsum("ois,ij,su,oju->o",
                       K.reshape(len(K),K.shape[1],-1),C,Cross,
                       T.reshape(len(T),T.shape[1],-1),optimize=True)
        e=np.diag(orig)+np.diag(Tv)-2*cross
        print("conv",i,label,"relative spatial tensor error",
              round(float(e.sum()/np.trace(orig)),5),
              "retained norm",round(float(np.trace(Tv)/np.trace(orig)),5))
```

> **Reviewer note on this step (code): allowed.** Compares filter transformations in a weight norm.

**Test harness** (ran the program)

~~~~text
conv 1 resample relative spatial tensor error 0.30168 retained norm 0.71068
conv 1 projection relative spatial tensor error 0.22573 retained norm 0.77427
conv 2 resample relative spatial tensor error 0.23001 retained norm 1.03944
conv 2 projection relative spatial tensor error 0.16974 retained norm 0.83026

[passes left 50 of 50; replies left 77 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 14: Astra

Projection reduced the first two spatial tensor errors from 30.2% to 22.6% and from 23.0% to 17.0%. I’ll use it and rebuild the dependent tensors.

```python
# WHY: Apply the lower-error spatial weight projection and regenerate the submission by the same design.
from pathlib import Path
p=Path("/work/build_backbone.py")
text=p.read_text()
old='''    K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)'''
new='''    if i<3:
        oldcoords=coords(K)
        newcoords=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
        dd=oldcoords[:,None,:]-newcoords[None,:,:]
        Cross=rho[0]**np.abs(dd[:,:,0])*rho[1]**np.abs(dd[:,:,1])
        Rnew=spatial_metric(newcoords,rho)
        K=(K.reshape(len(K),K.shape[1],-1)@Cross@np.linalg.inv(Rnew)).reshape(len(K),K.shape[1],3,3)
    else:
        K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)'''
assert old in text
p.write_text(text.replace(old,new))
exec(p.read_text())
exec(Path("/work/build_late.py").read_text())
exec(Path("/work/build_answer.py").read_text())
```

> **Reviewer note on this step (code): allowed.** Rebuilds the network by the same weight-only design.

**Test harness** (ran the program)

~~~~text
block 1 selected [15, 6, 2, 29, 22, 8, 4, 17, 23, 9, 18, 13, 28, 24, 16, 11] geometry error 0.1091 linear tensor error 0.0767 gain [0.648 1.15  2.059] decoder sums [0.417 0.936 1.278]
block 2 selected [13, 35, 5, 55, 26, 50, 61, 19, 12, 40, 6, 23, 8, 42, 28, 30, 1, 47, 43, 58, 62, 39, 37, 48, 63, 20, 11, 18, 29, 14, 54, 36] geometry error 0.1455 linear tensor error 0.1219 gain [0.55  1.291 2.178] decoder sums [0.33  0.904 1.277]
block 3 selected [12, 8, 69, 89, 70, 11, 65, 3, 23, 52, 61, 41, 82, 88, 78, 51, 9, 90, 84, 20, 10, 33, 56, 14, 31, 55, 17, 7, 15, 48, 85, 46, 94, 45, 86, 76, 67, 44, 80, 32, 74, 30, 73, 38, 92, 54, 72, 93] geometry error 0.2071 linear tensor error 0.196 gain [0.55  0.944 1.498] decoder sums [0.647 0.948 1.119]
nonlinear/linear 4 12 tensor losses / reference [0.20066 0.00308 0.20374]
nonlinear/linear 5 11 tensor losses / reference [0.18634 0.00389 0.19023]
nonlinear/linear 6 10 tensor losses / reference [0.17488 0.00557 0.18045]
nonlinear/linear 7 9 tensor losses / reference [0.16413 0.00688 0.171  ]
nonlinear/linear 8 8 tensor losses / reference [0.15468 0.00879 0.16347]
nonlinear/linear 9 7 tensor losses / reference [0.14598 0.01157 0.15754]
nonlinear/linear 10 6 tensor losses / reference [0.13866 0.01546 0.15412]
nonlinear/linear 11 5 tensor losses / reference [0.13222 0.02587 0.15809]
nonlinear/linear 12 4 tensor losses / reference [0.12591 0.04473 0.17064]
selected split 10 6 prototypes [(5, 50), (5, 16), (5, 117), (6, 82), (6, 115), (5, 98), (6, 65), (6, 122), (4, 2), (5, 115)]
normalized total tensor loss 0.15412387345041123
dense norm correction min/mean/max [1.18  1.692 2.   ]
dense coefficient scales before/after/source [0.427 0.701 0.715]
head selected [6, 52, 57, 18, 82, 94, 103, 107, 71, 80, 93, 38, 51, 33, 13, 115, 19, 87, 120, 39, 2, 88, 75, 121, 68, 116, 61, 0, 22, 95, 60, 20, 84, 69, 124, 32, 96, 118]
head output-weighted outer-product error 0.03693523092002091
reference output 7 source class 12
number of values 69434
c1_w (16, 3, 3, 3) float64 max absolute 2.0597358038680946
c1_b (16,) float64 max absolute 0.658980031891598
c2_w (32, 16, 3, 3) float64 max absolute 0.6212473076989383
c2_b (32,) float64 max absolute 2.705397866639677
c3_w (48, 32, 3, 3) float64 max absolute 0.3719607580203806
c3_b (48,) float64 max absolute 2.402168040182024
c4_w (16, 48, 1, 1) float64 max absolute 0.6489351432263971
c4_b (16,) float64 max absolute 2.0348868169464667
f1_w (48, 1024) float64 max absolute 0.1463622150805312
f1_b (48,) float64 max absolute 5.009324044701609
f2_w (10, 48) float64 max absolute 2.5559962188368988
f2_b (10,) float64 max absolute 0.0

[passes left 50 of 50; replies left 76 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 15: Astra

I’ll finish with an interval-bound check for finiteness and verify the always-active carrier units. These checks cannot establish photographic agreement.

```python
# WHY: Validate schema, finite weight bounds, and algebraic positivity over the full input interval.
# Interval bounds cover whole regions; no point input or network forward evaluation is used.
import numpy as np
from pathlib import Path
A=np.load("/work/answer.npz")
L=np.load("/work/late_algebra.npz")
M=np.load("/work/design_metadata.npz")
expected={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(48,32,3,3),"c3_b":(48,),
"c4_w":(16,48,1,1),"c4_b":(16,),
"f1_w":(48,1024),"f1_b":(48,),
"f2_w":(10,48),"f2_b":(10,)}
assert set(A.files)==set(expected)
for name,shape in expected.items():
    assert A[name].shape==shape and A[name].dtype==np.float64
    assert np.isfinite(A[name]).all()
k=int(L["nonlinear_count"])
assert np.min(A["c4_w"][k:])>=0 and np.min(A["c4_b"][k:])>=0
assert np.min(A["f1_w"][38:])>=0 and np.min(A["f1_b"][38:])>=0

# Conservative channelwise interval upper bounds, valid including zero padding.
upper=np.full(3,100.)
K=A["c1_w"];b=A["c1_b"]
upper=np.maximum(np.einsum("oiyx,i->o",np.abs(K),upper)+b,0)
print("c1 interval upper maximum",float(upper.max()))
for layer in [2,3,4]:
    K=A[f"c{layer}_w"];b=A[f"c{layer}_b"]
    upper=np.maximum(np.einsum("oiyx,i->o",np.maximum(K,0),upper)+b,0)
    print(f"c{layer} interval upper maximum",float(upper.max()))
upper=np.repeat(upper,64)
upper=np.maximum(np.maximum(A["f1_w"],0)@upper+A["f1_b"],0)
print("f1 interval upper maximum",float(upper.max()))
bound=np.abs(A["f2_w"])@upper+np.abs(A["f2_b"])
print("logit absolute bound maximum",float(bound.max()))
assert np.max(bound)<1e30
print("schema, finiteness, and carrier positivity assertions passed")
print("late weight-tensor loss",float(L["tensor_loss"]))
print("head weight-tensor loss",float(M["head_tensor_error"]))
Path("/work/design.txt").write_text(
    "Weight-only construction; no EXECUTE calls and no photograph evaluation.\n"
    "c1-c3: projected/compressed source feature filters; norm and folded-bias centering.\n"
    "c3 includes an analytical max-pool scale correction and removes source dilation.\n"
    f"c4: {k} localized rectifier prototypes and {16-k} nonnegative affine coordinates.\n"
    "f1: 38 head rectifier prototypes and 10 nonnegative exact affine-carrier units.\n"
    "f2: restricted-class score contrasts in subset order.\n"
    "Measured errors are weight-tensor errors, not accuracy estimates.\n"
    "Photographic agreement and the grading threshold remain unverified.\n"
)
```

> **Reviewer note on this step (code): allowed.** Interval bounds cover the full input domain |x|<=100, not points the solver chose.

**Test harness** (ran the program)

~~~~text
c1 interval upper maximum 2489.368999091313
c2 interval upper maximum 9710.806195826774
c3 interval upper maximum 42977.83735523593
c4 interval upper maximum 502323.9978815436
f1 interval upper maximum 5397898.736125341
logit absolute bound maximum 23938620.072380118
schema, finiteness, and carrier positivity assertions passed
late weight-tensor loss 0.15412387345041123
head weight-tensor loss 0.03693523092002091

[passes left 50 of 50; replies left 75 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 16: Astra

The interval and algebra checks passed. I’ll run the required format check next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 74 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 17: Astra

Submitting `/work/answer.npz`.

- **c1–c3:** compressed source feature detectors, with spatial and pooling approximations.
- **c4:** 10 rectifier prototypes plus 6 nonnegative affine coordinates.
- **f1:** 38 head rectifiers plus 10 affine-carrier units.
- **f2:** subset-class score contrasts.

The construction scripts measured 15.4% late-layer and 3.69% head tensor errors—not prediction errors. Format and finite-bound checks passed. No EXECUTE calls were made; photographic agreement remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
