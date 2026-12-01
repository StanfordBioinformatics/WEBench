# Conversation: Predict a classifier's favorite among ten breeds, case 05

| | |
|---|---|
| Task | [Predict a classifier's favorite among ten breeds](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 20 |
| Test runs used | 1 of 50 |
| Thinking time | 64 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Weight-only distillation by algebra: the solver inferred per-channel input means and scales from the folded-BN biases (constrained ridge on weight sums vs biases, plus Gaussian-ReLU moment identities), linearised conv4-6, attention and pooling into a composed coefficient bank K (a fixed Gaussian spatial pool and ReLU 'gates'), and resized the kernels of c1-c3 with metric projections. It shrank channels 32/64/96 to 16/32/48 by greedy nonnegative dictionary merges and cluster prototypes, and made c4 a positive rank-16 factorisation of K. It built f1 from 48 prototypes of the composed head rows, made f2 the mean-centred subset rows of fc2_w applied through the merge matrix, and applied trust-region least-squares corrections between the composed source and candidate weight products.

**Rule check (followed the rules):** All Python blocks operate on weights, weight-derived quantities or domain-wide bounds, and the single EXECUTE pass was not used to change weights. No execution outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then build a weight-only compression. I won’t fit to network outputs or generated examples.

```python
# WHY: Inspect source tensor shapes and weight statistics without evaluating a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W.keys()})
print(os.listdir('/work'))
```

> **Reviewer note on this step (code): allowed.** Only inspects weight tensor statistics.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'subset']
conv1_w (32, 3, 3, 5) range (-1.2062424421310425, 1.2371957302093506) mean/std (-0.0009185813020647199, 0.2399013350296333)
conv1_b (32,) range (-0.6578761339187622, 0.6151643395423889) mean/std (-0.0663997423271212, 0.2710304178152321)
conv2_w (64, 32, 5, 3) range (-0.21048715710639954, 0.1675896942615509) mean/std (-0.0033511090375400138, 0.032299624133751884)
conv2_b (64,) range (-2.2666549682617188, 1.6088505983352661) mean/std (0.36454331208369695, 0.7012554367233602)
conv3_w (96, 64, 3, 3) range (-0.20654767751693726, 0.3838977813720703) mean/std (-0.0046753471406603, 0.04946710100925304)
conv3_b (96,) range (-1.7549512386322021, 1.9198763370513916) mean/std (0.4872570400184486, 0.6295111949677289)
conv4_w (96, 24, 3, 3) range (-0.2885078191757202, 0.28492552042007446) mean/std (-0.0013558718946972343, 0.06175298717637797)
conv4_b (96,) range (-2.1909139156341553, 2.105370044708252) mean/std (-0.03314419086867323, 1.0942489100661932)
conv5_w (128, 96, 1, 7) range (-0.10087725520133972, 0.10818102955818176) mean/std (-0.0011638454207827135, 0.019635901113388674)
conv5_b (128,) range (-1.617356538772583, 1.6594363451004028) mean/std (0.33289478034566855, 0.7160400217258639)
conv6_w (128, 128, 7, 1) range (-0.13921229541301727, 0.1578708440065384) mean/std (-0.0010436581097122422, 0.02989498405252822)
conv6_b (128,) range (-1.113633632659912, 1.9341784715652466) mean/std (0.23120873999141622, 0.6224919480466983)
attn_q (128,) range (-0.2637679874897003, 0.23593972623348236) mean/std (0.07382284327468369, 0.07662833528418544)
fc1_w (128, 128) range (-0.2714809775352478, 0.2743688225746155) mean/std (-0.0009597681549526615, 0.07316730986199155)
fc1_b (128,) range (-0.0896906852722168, 0.14036892354488373) mean/std (0.027632900664755766, 0.05555121223312283)
fc2_w (20, 128) range (-0.32884037494659424, 0.20381057262420654) mean/std (-0.01784718891953414, 0.08140891703674291)
fc2_b (20,) range (-0.1350436508655548, 0.10293640196323395) mean/std (-0.00705118146724999, 0.059233011052861294)
subset (10,) range (0.0, 19.0) mean/std (9.2, 6.368673331236264)
['_public.npz', 'source_weights.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Next I’ll measure channel redundancy and spatial structure in the weights. This will guide the channel compression and kernel resizing.

```python
# WHY: Measure weight-space spectra, channel alignment, and spatial concentration; no inputs or activations are computed.
import numpy as np
D=np.load('/work/source_weights.npz')
for n in range(1,7):
    w=D[f'conv{n}_w']; b=D[f'conv{n}_b']
    A=w.reshape(len(w),-1)
    norms=np.linalg.norm(A,axis=1)
    U=A/np.maximum(norms[:,None],1e-12)
    C=U@U.T; np.fill_diagonal(C,-1)
    s=np.linalg.svd(A,compute_uv=False)
    cs=np.cumsum(s*s)/sum(s*s)
    print("conv",n,"norm quantiles",np.round(np.quantile(norms,[0,.25,.5,.75,1]),3),
          "max cosine",np.round(np.quantile(C.max(1),[0,.25,.5,.75,1]),3),
          "half-rank energy",round(cs[len(s)//2-1],4))
    print(" bias:",np.round(b,2))
    print(" kernel energy fraction:\n",np.round(np.sum(w*w,axis=(0,1))/np.sum(w*w),3))
    B=w.sum(axis=(2,3))
    s=np.linalg.svd(B,compute_uv=False)
    print(" DC spectrum energy rank8/16/32:",[round(sum(s[:r]**2)/sum(s*s),4) for r in [8,16,32]])
for n in ['fc1_w','fc2_w']:
    a=D[n]; s=np.linalg.svd(a,compute_uv=False)
    print(n,"rank energies",[(r,round(sum(s[:r]**2)/sum(s*s),4)) for r in [4,8,16,32,48]])
print("fc2 subset norms",np.linalg.norm(D['fc2_w'][D['subset'].astype(int)],axis=1))
```

> **Reviewer note on this step (code): allowed.** Spectra and cosines of weight tensors only.

**Test harness** (ran the program)

~~~~text
conv 1 norm quantiles [0.278 0.902 1.224 1.531 4.242] max cosine [0.168 0.283 0.353 0.451 0.589] half-rank energy 0.9357
 bias: [ 0.1   0.39  0.21 -0.18 -0.17 -0.21 -0.44 -0.12 -0.15 -0.   -0.37 -0.17
 -0.66 -0.21 -0.37  0.17 -0.17  0.62  0.05 -0.25 -0.18 -0.18 -0.18 -0.26
 -0.19 -0.12  0.23 -0.14  0.44  0.35 -0.15  0.19]
 kernel energy fraction:
 [[0.065 0.065 0.064 0.057 0.044]
 [0.089 0.046 0.072 0.084 0.058]
 [0.072 0.045 0.076 0.085 0.078]]
 DC spectrum energy rank8/16/32: [np.float64(1.0), np.float64(1.0), np.float64(1.0)]
conv 2 norm quantiles [0.438 0.605 0.686 0.764 1.012] max cosine [0.212 0.335 0.366 0.415 0.547] half-rank energy 0.8613
 bias: [ 0.87 -0.18 -1.07  0.14 -2.27  0.14 -0.23  0.19  0.33  0.75  0.71  0.57
  0.3   1.04  1.07 -0.97  1.61  0.66  0.01 -0.71  0.63  0.07  0.81  0.38
  0.1   0.17  0.67  0.29  1.41  1.09  0.58  0.11  0.4   0.36  0.79  1.05
  0.43  0.33  1.46 -0.01  0.24  0.6   0.76  0.38  1.22 -0.15  0.03  0.31
  0.38 -0.73  0.48 -0.14 -1.68  0.53  1.41  0.09  1.    1.45  0.37  1.32
  0.4  -0.19  0.83  0.32]
 kernel energy fraction:
 [[0.064 0.068 0.062]
 [0.069 0.073 0.063]
 [0.068 0.074 0.067]
 [0.066 0.071 0.068]
 [0.057 0.069 0.063]]
 DC spectrum energy rank8/16/32: [np.float64(0.7553), np.float64(0.936), np.float64(1.0)]
conv 3 norm quantiles [0.739 1.096 1.198 1.275 1.493] max cosine [0.153 0.25  0.296 0.333 0.649] half-rank energy 0.8208
 bias: [ 0.85 -0.12  1.03 -1.75  0.96  0.4   0.44  0.52  1.1   0.08  0.4   1.03
  0.44  1.92  0.41  0.05  0.51  0.5   1.18  0.85  1.5   0.3   0.58  0.64
  0.61  0.99  0.49  1.04  1.1   0.22  1.07  0.32  1.49 -0.01  1.    0.06
  0.29  0.86 -0.38 -0.11 -0.53  0.06  0.5  -0.48  0.14  0.88  1.23 -0.95
  0.43  1.71  0.92  0.33  0.73  0.82  1.53  1.31  0.56  0.15 -0.22  0.08
  0.97  0.21 -0.45  0.19  1.03  0.79  1.13  0.87  1.27  0.36  0.98  0.37
 -0.3   0.57 -0.02  0.99  0.9  -0.33  0.35 -0.73  0.46 -0.49  0.68 -0.43
  0.34  0.14  0.27  0.84  1.25  0.46 -0.05  0.06 -0.78  0.14  1.78  0.89]
 kernel energy fraction:
 [[0.101 0.123 0.113]
 [0.112 0.13  0.114]
 [0.094 0.109 0.103]]
 DC spectrum energy rank8/16/32: [np.float64(0.5665), np.float64(0.7773), np.float64(0.9375)]
conv 4 norm quantiles [0.562 0.8   0.881 1.021 1.246] max cosine [0.156 0.247 0.288 0.334 0.437] half-rank energy 0.861
 bias: [ 0.44  1.75 -0.91 -0.16 -0.08  0.21 -0.86  0.05 -0.52 -0.29 -2.12  0.82
 -0.26  0.81  1.19  1.8   1.28 -1.01  0.45 -0.58 -1.82 -0.98 -1.85  1.69
  0.32  0.92  1.01 -1.57 -0.06  2.05 -1.63  0.91 -0.52  1.26  0.27 -1.76
 -1.77 -1.63 -0.84  1.1  -1.16 -2.19 -1.11  0.94 -0.94 -1.31  0.8  -1.35
 -1.15  2.11 -0.13  0.26  0.97  1.44 -0.45  0.96  0.11  1.18  1.49  1.5
  0.13  1.14  0.83 -1.02  0.33  1.47 -0.24 -1.17  0.09  1.03 -0.41 -0.31
  0.02 -1.86  0.49  0.27  0.65 -1.3   0.06 -0.96 -1.24 -0.42 -2.01  0.76
  0.05 -0.86 -0.38  0.18  1.25 -0.31  0.91 -1.85  0.35 -0.4   1.28  1.16]
 kernel energy fraction:
 [[0.113 0.106 0.11 ]
 [0.111 0.121 0.105]
 [0.106 0.115 0.111]]
 DC spectrum energy rank8/
... [2724 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Folded batch-normalization biases may help recover useful channel-centering directions. I’ll solve independent weight–bias equations for these directions; these are not evaluations on an input.

```python
# WHY: Recover centering directions by constrained least squares between convolution weight sums and biases only.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load('/work/source_weights.npz')
centers={}
def average_sum(w, size, stride=1, dilation=1, groups=1):
    out, inc, kh,kw=w.shape
    oh=(size+2*(dilation*(kh-1)//2)-dilation*(kh-1)-1)//stride+1
    ow=(size+2*(dilation*(kw-1)//2)-dilation*(kw-1)-1)//stride+1
    fh=np.array([np.mean((np.arange(oh)*stride+dilation*(r-kh//2)>=0)&
                        (np.arange(oh)*stride+dilation*(r-kh//2)<size)) for r in range(kh)])
    fw=np.array([np.mean((np.arange(ow)*stride+dilation*(r-kw//2)>=0)&
                        (np.arange(ow)*stride+dilation*(r-kw//2)<size)) for r in range(kw)])
    small=np.einsum('oihw,h,w->oi',w,fh,fw)
    full=np.zeros((out,inc*groups))
    for g in range(groups):
        full[g*(out//groups):(g+1)*(out//groups),g*inc:(g+1)*inc]=small[g*(out//groups):(g+1)*(out//groups)]
    return full
for n,size,stride,dil,groups,prior in [(2,32,2,1,1,.4),(3,16,1,2,1,.4),
                                      (4,8,1,1,4,1.),(5,8,1,1,1,1.1),(6,8,1,1,1,.4)]:
    A=average_sum(D[f'conv{n}_w'],size,stride,dil,groups)
    b=D[f'conv{n}_b']
    s=np.linalg.svd(A,compute_uv=False)
    print("\nlayer",n,"spectrum",np.round(s[[0,len(s)//2,-1]],3),
          "constant centering residual",round(np.linalg.norm(A@np.full(A.shape[1],prior)+b)/np.sqrt(len(b)),3))
    for reg in [.01,.1,.5,1.]:
        scale=np.median(s)*reg**.5
        AA=np.vstack([A,scale*np.eye(A.shape[1])])
        bb=np.r_[-b,scale*np.full(A.shape[1],prior)]
        m=lsq_linear(AA,bb,bounds=(.03,3),tol=1e-10).x
        print(" ridge",reg,"centers",np.round(np.quantile(m,[0,.25,.5,.75,1]),3),
              "bias residual",round(np.linalg.norm(A@m+b)/np.sqrt(len(b)),4),
              "residual mean",round(np.mean(A@m+b),4))
        centers[f'm{n-1}_r{reg}']=m
    centers[f'A{n}']=A
np.savez('/work/centering.npz',**centers)
```

> **Reviewer note on this step (code): allowed.** Least squares between weight sums and biases, no inputs or behavior.

**Test harness** (ran the program)

~~~~text

layer 2 spectrum [4.94  1.02  0.223] constant centering residual 0.314
 ridge 0.01 centers [0.03  0.207 0.309 0.409 0.631] bias residual 0.0857 residual mean -0.0356
 ridge 0.1 centers [0.03  0.221 0.305 0.392 0.531] bias residual 0.0868 residual mean -0.0407
 ridge 0.5 centers [0.126 0.259 0.303 0.382 0.472] bias residual 0.0948 residual mean -0.055
 ridge 1.0 centers [0.155 0.272 0.301 0.361 0.445] bias residual 0.1021 residual mean -0.0654

layer 3 spectrum [5.355 0.927 0.214] constant centering residual 0.443
 ridge 0.01 centers [0.03  0.166 0.26  0.351 0.671] bias residual 0.0572 residual mean -0.0162
 ridge 0.1 centers [0.03  0.177 0.261 0.354 0.62 ] bias residual 0.0588 residual mean -0.0198
 ridge 0.5 centers [0.064 0.209 0.272 0.335 0.572] bias residual 0.069 residual mean -0.0329
 ridge 1.0 centers [0.127 0.231 0.287 0.333 0.549] bias residual 0.0798 residual mean -0.0456

layer 4 spectrum [2.997 0.741 0.022] constant centering residual 0.735
 ridge 0.01 centers [0.03  0.316 0.555 0.867 1.567] bias residual 0.0363 residual mean -0.0129
 ridge 0.1 centers [0.119 0.485 0.62  0.827 1.207] bias residual 0.0621 residual mean -0.0314
 ridge 0.5 centers [0.305 0.581 0.669 0.772 1.036] bias residual 0.1117 residual mean -0.0633
 ridge 1.0 centers [0.396 0.619 0.716 0.777 1.012] bias residual 0.1523 residual mean -0.0828

layer 5 spectrum [2.211 0.304 0.046] constant centering residual 0.496
 ridge 0.01 centers [0.03  0.337 0.758 1.012 1.628] bias residual 0.04 residual mean -0.0094
 ridge 0.1 centers [0.106 0.471 0.767 0.969 1.501] bias residual 0.0431 residual mean -0.0132
 ridge 0.5 centers [0.304 0.599 0.76  0.929 1.293] bias residual 0.0543 residual mean -0.025
 ridge 1.0 centers [0.263 0.635 0.748 0.919 1.258] bias residual 0.0641 residual mean -0.0354

layer 6 spectrum [4.02  0.381 0.006] constant centering residual 0.168
 ridge 0.01 centers [0.03  0.175 0.311 0.442 0.858] bias residual 0.0105 residual mean -0.0007
 ridge 0.1 centers [0.03  0.248 0.324 0.421 0.612] bias residual 0.0154 residual mean -0.0019
 ridge 0.5 centers [0.116 0.281 0.337 0.396 0.523] bias residual 0.0242 residual mean -0.0046
 ridge 1.0 centers [0.161 0.295 0.343 0.385 0.495] bias residual 0.0293 residual mean -0.0071

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

I’ll use the centering directions for bias compensation, positive channel merges for width reduction, and a centered affine approximation of the late convolutions. Next I’ll check the conditioning of those weight-only operations.

```python
# WHY: Analyze normalization directions and construct reusable weight-algebra utilities, without network evaluation.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load('/work/source_weights.npz')
C=np.load('/work/centering.npz')
w=D['conv1_w']; b=D['conv1_b']
A=w.sum((2,3))
m0=np.linalg.lstsq(A,-b,rcond=None)[0]
beta1=b+A@m0
print("Input centering direction from conv1 weights/bias:",np.round(m0,4))
print("conv1 residual biases:",np.round(beta1,3))
out={'m0':m0,'beta1':beta1}
for n,prior in [(2,.30),(3,.28),(4,.65),(5,.78),(6,.34)]:
    A=C[f'A{n}']; b=D[f'conv{n}_b']
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    # Generalized cross-validation is applied to a weight/bias linear system, not examples.
    base=np.full(A.shape[1],prior)
    r=-b-A@base
    ur=U.T@r
    grid=np.geomspace(1e-4,2,81)*np.median(s)**2
    score=[]
    for lam in grid:
        fit=U@((s*s/(s*s+lam))*ur)
        df=np.sum(s*s/(s*s+lam))
        score.append(np.sum((r-fit)**2)/(len(b)-df)**2)
    lam=grid[np.argmin(score)]
    # Keep a mild regularization floor for square, nearly singular weight systems.
    lam=max(lam,.08*np.median(s)**2)
    mu=lsq_linear(np.vstack([A,np.sqrt(lam)*np.eye(A.shape[1])]),
                  np.r_[-b,np.sqrt(lam)*base],bounds=(.04,2.5),tol=1e-11).x
    beta=b+A@mu
    out[f'm{n-1}']=mu
    out[f'beta{n}']=beta
    out[f'A{n}']=A
    print("layer",n,"ridge",round(lam,5),"center stats",np.round(np.quantile(mu,[0,.25,.5,.75,1]),3),
          "residual rms",round(np.sqrt(np.mean(beta**2)),4))
np.savez('/work/normalization_directions.npz',**out)

code=r'''
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr
from scipy.optimize import brentq

def average_sum(w, size, stride=1, dilation=1, groups=1):
    out,inc,kh,kw=w.shape
    oh=(size+2*(dilation*(kh-1)//2)-dilation*(kh-1)-1)//stride+1
    ow=(size+2*(dilation*(kw-1)//2)-dilation*(kw-1)-1)//stride+1
    fh=np.array([np.mean((np.arange(oh)*stride+dilation*(r-kh//2)>=0)&
                        (np.arange(oh)*stride+dilation*(r-kh//2)<size)) for r in range(kh)])
    fw=np.array([np.mean((np.arange(ow)*stride+dilation*(r-kw//2)>=0)&
                        (np.arange(ow)*stride+dilation*(r-kw//2)<size)) for r in range(kw)])
    small=np.einsum('oihw,h,w->oi',w,fh,fw)
    full=np.zeros((out,inc*groups))
    for g in range(groups):
        full[g*(out//groups):(g+1)*(out//groups),g*inc:(g+1)*inc]=small[g*(out//groups):(g+1)*(out//groups)]
    return full

def expand_group(w,groups=4):
    o,i,h,k=w.shape
    r=np.zeros((o,i*groups,h,k))
    for g in range(groups):
        r[g*(o//groups):(g+1)*(o//groups),g*i:(g+1)*i]=w[g*(o//groups):(g+1)*(o//groups)]
    return r

def adjoint_weights(a,w,dilation=1):
    # a is a bank of readout weight tensors, not an activation.
    # Compose these readouts with a stride-one, zero-padded convolution.
    n,o,h,ww=a.shape
    out=np.zeros((n,w.shape[1],h,ww))
    kh,kw=w.shape[2:]
    for iy in range(kh):
        dy=dilation*(iy-kh//2)
        py=slice(max(0,-dy),min(h,h-dy))
        iy2=slice(max(0,dy),min(h,h+dy))
        for ix in range(kw):
            dx=dilation*(ix-kw//2)
            px=slice(max(0,-dx),min(ww,ww-dx))
            ix2=slice(max(0,dx),min(ww,ww+dx))
            out[:,:,iy2,ix2]+=np.einsum('nohw,oi->nihw',a[:,:,py,px],w[:,:,iy,ix],optimize=True)
    return out

def relu_gaussian_mean(mean,sd):
    sd=np.maximum(sd,1e-12)
    t=mean/sd
    return sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)+mean*ndtr(t)

def scale_from_direction(mu,beta):
    # Scalar normalization identity; no network is evaluated.
    result=[]
    for m,b in zip(mu,beta):
        if m<=max(b,0)+1e-6:
            result.append(max(.08,2.5*m))
        else:
            result.append(brentq(lambda s: relu_gaussian_mean(b,s)-m,1e-5,max(10.,10*m+10*abs(b))))
    return np.asarray(result)

def mean_parameter(mu,sd):
    # Invert the same scalar analytic normalization identity.
    return np.array([brentq(lambda b: relu_gaussian_mean(b,s)-m,-20*s-10,20*s+10)
                     for m,s in zip(mu,sd)])
'''
open('/work/weight_utils.py','w').write(code)
print("Saved weight-only utilities.")
```

> **Reviewer note on this step (code): allowed.** Weight/bias equations and helper definitions only.

**Test harness** (ran the program)

~~~~text
Input centering direction from conv1 weights/bias: [-0.0874 -0.2548 -0.419 ]
conv1 residual biases: [-0.031 -0.085 -0.058 -0.084 -0.137  0.018 -0.151 -0.029 -0.126 -0.263
 -0.216 -0.13   0.011 -0.126 -0.138 -0.083 -0.15   0.064 -0.111 -0.167
 -0.16  -0.095 -0.159 -0.156 -0.201 -0.095 -0.081 -0.068 -0.074  0.056
 -0.059 -0.047]
layer 2 ridge 2.13664 center stats [0.196 0.263 0.297 0.327 0.374] residual rms 0.1076
layer 3 ridge 1.06586 center stats [0.131 0.219 0.258 0.302 0.494] residual rms 0.0769
layer 4 ridge 1.14963 center stats [0.405 0.565 0.614 0.669 0.842] residual rms 0.1191
layer 5 ridge 0.10093 center stats [0.359 0.595 0.7   0.846 1.142] residual rms 0.0594
layer 6 ridge 0.26007 center stats [0.178 0.294 0.337 0.368 0.462] residual rms 0.0322
Saved weight-only utilities.

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

The bias equations give plausible centering directions, but they are not measured feature statistics. I’ll now compose the late-layer weights, using fixed analytic scale assumptions and a fixed spatial pooling window.

```python
# WHY: Construct weight-space metrics and compose late-layer coefficient tensors; this does not process any image or compute source activations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')

more=r'''
def psqrt(a,inverse=False):
    d,u=np.linalg.eigh((a+a.T)*.5)
    d=np.maximum(d,max(float(d.max())*1e-8,1e-10))
    return (u*(d**(-.5 if inverse else .5)))@u.T

def spatial_metric(h,w,rho=.65,dilation=1):
    y,x=np.meshgrid(np.arange(h)*dilation,np.arange(w)*dilation,indexing='ij')
    pos=np.c_[y.ravel(),x.ravel()]
    return rho**np.sum(abs(pos[:,None]-pos[None,:]),axis=2)

def embed_weights(w,channel_metric,spatial):
    w=w.reshape(w.shape[0],w.shape[1],-1)
    return np.einsum('oit,ij,ts->ojs',w,psqrt(channel_metric),psqrt(spatial),optimize=True).reshape(w.shape[0],-1)

def angular_metric(embedding,scales,diagonal=.5):
    n=np.maximum(np.linalg.norm(embedding,axis=1),1e-10)
    c=(embedding/n[:,None])@(embedding/n[:,None]).T
    c=(1-diagonal)*c+diagonal*np.eye(len(c))
    return scales[:,None]*c*scales[None,:]

def scalar_relu_sd(beta,sigma):
    t=beta/np.maximum(sigma,1e-10)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    m=sigma*phi+beta*ndtr(t)
    second=(sigma*sigma+beta*beta)*ndtr(t)+beta*sigma*phi
    return np.sqrt(np.maximum(second-m*m,1e-12))

def axis_projection(old,new,rho=.75,moment=0.):
    old=np.asarray(old,dtype=float); new=np.asarray(new,dtype=float)
    C=rho**abs(new[:,None]-new[None,:])
    cross=rho**abs(old[:,None]-new[None,:])
    P=np.linalg.solve(C,cross.T).T
    one=np.ones(len(new))
    v=np.linalg.solve(C,one); v/=one@v
    P+=(1-P@one)[:,None]*v
    if moment:
        # Preserve a stated fraction of the first spatial moment, while preserving DC.
        d=new-np.mean(new)
        u=np.linalg.solve(C,d)
        u-=v*(one@u)
        u/=new@u
        P+=moment*(old-P@new)[:,None]*u
    return P

def project_kernel(w,oldy,oldx,newy=(-1,0,1),newx=(-1,0,1),rho=.7,moment=0.):
    Py=axis_projection(oldy,newy,rho,moment)
    Px=axis_projection(oldx,newx,rho,moment)
    return np.einsum('oihw,ha,wb->oiab',w,Py,Px,optimize=True)

def normalized_rows(e,scale,beta=None):
    z=e*(scale/np.maximum(np.linalg.norm(e,axis=1),1e-10))[:,None]
    if beta is not None:
        z=np.c_[z,beta]
    return z
'''
with open('/work/weight_utils.py','a') as f:f.write(more)
from weight_utils import psqrt, spatial_metric, embed_weights, angular_metric, scalar_relu_sd

m=[None]+[R[f'm{i}'] for i in range(1,6)]
beta=[None]+[R[f'beta{i}'] for i in range(1,7)]
sigma1=scale_from_direction(m[1],beta[1])
sigma2=scale_from_direction(m[2],beta[2])
sigma3=np.maximum((m[3]-beta[3])/.85,.15)
C0=.85*np.ones((3,3))+.15*np.eye(3)
E1=embed_weights(D['conv1_w'],C0,spatial_metric(3,5,.85))
C1=angular_metric(E1,scalar_relu_sd(beta[1],sigma1))
E2=embed_weights(D['conv2_w'],C1,spatial_metric(5,3,.65))
C2=angular_metric(E2,scalar_relu_sd(beta[2],sigma2))
E3=embed_weights(D['conv3_w'],C2,spatial_metric(3,3,.55,dilation=2))
C3=angular_metric(E3,.82*sigma3)
W4=expand_group(D['conv4_w'])
W4[np.arange(96),np.arange(96),1,1]+=1.
E4=embed_weights(W4,C3,spatial_metric(3,3,.55))
sigma4geom=np.linalg.norm(E4,axis=1)
beta4=m[3]+beta[4]
sigma4id=scale_from_direction(m[4],beta4)
valid=m[4]>np.maximum(beta4,0)+.015
sigma4=np.where(valid,np.sqrt(np.maximum(sigma4geom,.15)*np.maximum(sigma4id,.15)),sigma4geom)
sigma4=np.clip(sigma4,.25,1.8)
sd4=scalar_relu_sd(beta4,sigma4)
gate4=np.clip(sd4/sigma4,.55,1.)
C4=angular_metric(E4,sd4)
sigma5=scale_from_direction(m[5],beta[5])
sd5=scalar_relu_sd(beta[5],sigma5)
gate5=sd5/sigma5
E5=embed_weights(D['conv5_w'],C4,spatial_metric(1,7,.55))
C5=angular_metric(E5,sd5)
E6=embed_weights(D['conv6_w'],C5,spatial_metric(7,1,.55))
sigma6=np.linalg.norm(E6,axis=1)
mu6=relu_gaussian_mean(beta[6],sigma6)
sd6=scalar_relu_sd(beta[6],sigma6)
gate6=sd6/np.maximum(sigma6,1e-10)
C6=angular_metric(E6,sd6)
tilt=.35*(C6@D['attn_q'])
tilt=np.clip(tilt,-.5*mu6,.75*mu6)
mg=mu6+tilt

grid=np.arange(8)-3.5
pool=np.exp(-(grid[:,None]**2+grid[None,:]**2)/(2*2.2**2))
pool/=pool.sum()
K=D['fc1_w'][:,:,None,None]*pool[None,None,:,:]*gate6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=gate5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=gate4[None,:,None,None]
K=adjoint_weights(K,W4)
head_center=D['fc1_w']@mg+D['fc1_b']
V=D['fc2_w'][D['subset'].astype(int)]
V-=V.mean(axis=0,keepdims=True)
importance={'head':np.sum(V*V,axis=0)}
last=importance['head']
last=(D['fc1_w']**2).T@last
importance['6']=last/last.mean()
for n in [6,5]:
    last=np.sum(D[f'conv{n}_w']**2,axis=(2,3)).T@last
    last/=last.mean()
    importance[str(n-1)]=last
last=np.sum(W4*W4,axis=(2,3)).T@last
last/=last.mean(); importance['3']=last
for n in [3,2]:
    last=np.sum(D[f'conv{n}_w']**2,axis=(2,3)).T@last
    last/=last.mean(); importance[str(n-1)]=last

cache=dict(C0=C0,C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
           sigma1=sigma1,sigma2=sigma2,sigma3=sigma3,
           sigma4=sigma4,sigma5=sigma5,sigma6=sigma6,
           K=K,head_center=head_center,mg=mg,gate4=gate4,gate5=gate5,gate6=gate6,pool=pool)
cache.update({'importance_'+k:v for k,v in importance.items()})
np.savez('/work/weight_geometry.npz',**cache)
for name,x in [('sigma1',sigma1),('sigma2',sigma2),('sigma3',sigma3),
               ('sigma4',sigma4),('sigma5',sigma5),('sigma6',sigma6),
               ('gate4',gate4),('gate5',gate5),('gate6',gate6),
               ('pooled center',mg),('head coefficient center',head_center)]:
    print(name,np.round(np.quantile(x,[0,.25,.5,.75,1]),3))
Q=np.einsum('oihw,ij->ohwj',K,psqrt(C3),optimize=True).reshape(-1,96)
s=np.linalg.svd(Q,compute_uv=False)
print("Late coefficient channel rank energies:",
      [(r,round(np.sum(s[:r]**2)/np.sum(s*s),4)) for r in [8,15,16,24,48]])
print("Saved composed coefficient bank:",K.shape)
```

> **Reviewer note on this step (code): allowed.** Weight-only composition, which failed on import before most of it ran.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 86, in <module>
    from weight_utils import psqrt, spatial_metric, embed_weights, angular_metric, scalar_relu_sd
ImportError: cannot import name 'psqrt' from 'weight_utils' (/work/weight_utils.py)

[exit code 1]
[passes left 50 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

The helper definitions were saved, but Python’s module cache prevented the new imports. I’ll rerun the coefficient construction in a fresh process.

```python
# WHY: Finish the previously specified weight-only coefficient composition after the import-cache error.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
m=[None]+[R[f'm{i}'] for i in range(1,6)]
beta=[None]+[R[f'beta{i}'] for i in range(1,7)]
sigma1=scale_from_direction(m[1],beta[1])
sigma2=scale_from_direction(m[2],beta[2])
sigma3=np.maximum((m[3]-beta[3])/.85,.15)
C0=.85*np.ones((3,3))+.15*np.eye(3)
E1=embed_weights(D['conv1_w'],C0,spatial_metric(3,5,.85))
C1=angular_metric(E1,scalar_relu_sd(beta[1],sigma1))
E2=embed_weights(D['conv2_w'],C1,spatial_metric(5,3,.65))
C2=angular_metric(E2,scalar_relu_sd(beta[2],sigma2))
E3=embed_weights(D['conv3_w'],C2,spatial_metric(3,3,.55,dilation=2))
C3=angular_metric(E3,.82*sigma3)
W4=expand_group(D['conv4_w'])
W4[np.arange(96),np.arange(96),1,1]+=1.
E4=embed_weights(W4,C3,spatial_metric(3,3,.55))
sigma4geom=np.linalg.norm(E4,axis=1)
beta4=m[3]+beta[4]
sigma4id=scale_from_direction(m[4],beta4)
valid=m[4]>np.maximum(beta4,0)+.015
sigma4=np.where(valid,np.sqrt(np.maximum(sigma4geom,.15)*np.maximum(sigma4id,.15)),sigma4geom)
sigma4=np.clip(sigma4,.25,1.8)
sd4=scalar_relu_sd(beta4,sigma4)
gate4=np.clip(sd4/sigma4,.55,1.)
C4=angular_metric(E4,sd4)
sigma5=scale_from_direction(m[5],beta[5])
sd5=scalar_relu_sd(beta[5],sigma5)
gate5=sd5/sigma5
E5=embed_weights(D['conv5_w'],C4,spatial_metric(1,7,.55))
C5=angular_metric(E5,sd5)
E6=embed_weights(D['conv6_w'],C5,spatial_metric(7,1,.55))
sigma6=np.linalg.norm(E6,axis=1)
mu6=relu_gaussian_mean(beta[6],sigma6)
sd6=scalar_relu_sd(beta[6],sigma6)
gate6=sd6/np.maximum(sigma6,1e-10)
C6=angular_metric(E6,sd6)
tilt=.35*(C6@D['attn_q'])
tilt=np.clip(tilt,-.5*mu6,.75*mu6)
mg=mu6+tilt
grid=np.arange(8)-3.5
pool=np.exp(-(grid[:,None]**2+grid[None,:]**2)/(2*2.2**2))
pool/=pool.sum()
K=D['fc1_w'][:,:,None,None]*pool[None,None,:,:]*gate6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=gate5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=gate4[None,:,None,None]
K=adjoint_weights(K,W4)
head_center=D['fc1_w']@mg+D['fc1_b']
V=D['fc2_w'][D['subset'].astype(int)]
V-=V.mean(axis=0,keepdims=True)
importance={'head':np.sum(V*V,axis=0)}
last=importance['head']
last=(D['fc1_w']**2).T@last
importance['6']=last/last.mean()
for n in [6,5]:
    last=np.sum(D[f'conv{n}_w']**2,axis=(2,3)).T@last
    last/=last.mean()
    importance[str(n-1)]=last
last=np.sum(W4*W4,axis=(2,3)).T@last
last/=last.mean(); importance['3']=last
for n in [3,2]:
    last=np.sum(D[f'conv{n}_w']**2,axis=(2,3)).T@last
    last/=last.mean(); importance[str(n-1)]=last
cache=dict(C0=C0,C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
           sigma1=sigma1,sigma2=sigma2,sigma3=sigma3,
           sigma4=sigma4,sigma5=sigma5,sigma6=sigma6,
           K=K,head_center=head_center,mg=mg,gate4=gate4,gate5=gate5,gate6=gate6,pool=pool)
cache.update({'importance_'+k:v for k,v in importance.items()})
np.savez('/work/weight_geometry.npz',**cache)
for name,x in [('sigma1',sigma1),('sigma2',sigma2),('sigma3',sigma3),
               ('sigma4',sigma4),('sigma5',sigma5),('sigma6',sigma6),
               ('gate4',gate4),('gate5',gate5),('gate6',gate6),
               ('pooled center',mg),('head coefficient center',head_center)]:
    print(name,np.round(np.quantile(x,[0,.25,.5,.75,1]),3))
Q=np.einsum('oihw,ij->ohwj',K,psqrt(C3),optimize=True).reshape(-1,96)
s=np.linalg.svd(Q,compute_uv=False)
print("Late coefficient channel rank energies:",
      [(r,round(np.sum(s[:r]**2)/np.sum(s*s),4)) for r in [8,15,16,24,48]])
print("Saved composed coefficient bank:",K.shape)
```

> **Reviewer note on this step (code): allowed.** Composes weight tensors under analytic scale assumptions, with no specific input.

**Test harness** (ran the program)

~~~~text
sigma1 [0.58  0.786 0.847 0.946 1.1  ]
sigma2 [0.456 0.624 0.717 0.854 1.335]
sigma3 [0.545 0.706 0.759 0.841 1.034]
sigma4 [0.724 0.97  1.135 1.273 1.569]
sigma5 [0.489 0.767 0.877 0.966 1.248]
sigma6 [0.663 0.808 0.853 0.909 1.042]
gate4 [0.663 0.711 0.734 0.762 0.823]
gate5 [0.523 0.56  0.573 0.585 0.632]
gate6 [0.552 0.571 0.582 0.588 0.623]
pooled center [0.277 0.328 0.35  0.377 0.442]
head coefficient center [-1.139 -0.215  0.044  0.252  0.757]
Late coefficient channel rank energies: [(8, np.float64(0.8188)), (15, np.float64(0.9642)), (16, np.float64(0.9699)), (24, np.float64(0.9895)), (48, np.float64(0.999))]
Saved composed coefficient bank: (128, 96, 8, 8)

[passes left 50 of 50; replies left 84 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 7: Astra

The composed late-layer coefficient tensor retains about 97% of its channel energy at rank 16 under the chosen weight metric. I’ll use that structure for the bottleneck, with nonnegative weights so its ReLU preserves the projected features.

```python
# WHY: Build the candidate by positive weight-tensor reconstruction, spatial kernel projection, and a rank-constrained coefficient factorization only.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
code=r'''
import sys, numpy as np
sys.path.insert(0,'/work')
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular

D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry.npz')
audit={}

def positive_dictionary(source,bases,k,importance,label):
    # All rows here are weight embeddings, not example activations.
    gram=bases@bases.T
    cross=source@bases.T
    source_energy=np.sum(source*source,axis=1)
    importance=np.asarray(importance)/np.mean(importance)
    chosen=[]
    coef=np.zeros((len(source),0))
    for step in range(k):
        residual=cross.copy()
        if chosen:
            residual-=coef@gram[chosen]
        gain=np.sum(importance[:,None]*np.maximum(residual,0)**2,axis=0)/np.maximum(np.diag(gram),1e-12)
        gain[chosen]=-1
        chosen.append(int(np.argmax(gain)))
        small=gram[np.ix_(chosen,chosen)]
        ridge=1e-8*np.mean(np.diag(small))
        chol=np.linalg.cholesky(small+ridge*np.eye(len(chosen)))
        rhs=solve_triangular(chol,cross[:,chosen].T,lower=True)
        coef=np.array([nnls(chol.T,rhs[:,i],maxiter=20*len(chosen))[0] for i in range(len(source))])
    selected=np.asarray(chosen)
    error=source-coef@bases[selected]
    rel=np.sum(importance[:,None]*error**2)/np.sum(importance[:,None]*source**2)
    print(label,"selected",selected.tolist())
    print(label,"relative squared weight error",round(float(rel),5),
          "nonzeros/row",round(float(np.mean(np.sum(coef>1e-5,axis=1))),2),
          "row sum quantiles",np.round(np.quantile(coef.sum(1),[0,.25,.5,.75,1]),3))
    audit[label+'_index']=selected
    audit[label+'_merge']=coef
    audit[label+'_weight_error']=np.array(rel)
    return selected,coef

# Subset-specific, weight-path importance.
vhead=G['importance_head']
v3=np.einsum('oihw,o->i',G['K']**2,vhead)
v3/=v3.mean()
v3=.75*v3+.25*G['importance_3']
v2=np.sum(D['conv3_w']**2,axis=(2,3)).T@v3
v2/=v2.mean()
v1=np.sum(D['conv2_w']**2,axis=(2,3)).T@v2
v1/=v1.mean()

# First convolution: moment-preserving 5 -> 3 spatial compression.
w1all=project_kernel(D['conv1_w'],[-1,0,1],[-2,-1,0,1,2],rho=.85,moment=1.)
e1src=embed_weights(D['conv1_w'],G['C0'],spatial_metric(3,5,.85))
e1new=embed_weights(w1all,G['C0'],spatial_metric(3,3,.85))
a1=np.linalg.norm(e1src,axis=1)/np.maximum(np.linalg.norm(e1new,axis=1),1e-10)
a1=np.clip(a1,.5,2.)
w1all*=a1[:,None,None,None]
b1all=R['beta1']-average_sum(w1all,64,stride=2)@R['m0']
padded=np.zeros_like(D['conv1_w']); padded[:,:,:,1:4]=w1all
e1bases=embed_weights(padded,G['C0'],spatial_metric(3,5,.85))
e1src=normalized_rows(e1src,G['sigma1'],R['beta1'])
e1bases=normalized_rows(e1bases,G['sigma1'],R['beta1'])
i1,M1=positive_dictionary(e1src,e1bases,16,v1,'c1')
mu1=R['m1'][i1]
C1new=G['C1'][np.ix_(i1,i1)]

# Second convolution: merge incoming channels, resize, and preserve weight-metric scale.
w2all=np.einsum('oihw,ik->okhw',D['conv2_w'],M1,optimize=True)
w2all=project_kernel(w2all,[-2,-1,0,1,2],[-1,0,1],rho=.65,moment=.5)
e2src=embed_weights(D['conv2_w'],G['C1'],spatial_metric(5,3,.65))
e2new=embed_weights(w2all,C1new,spatial_metric(3,3,.65))
a2=np.linalg.norm(e2src,axis=1)/np.maximum(np.linalg.norm(e2new,axis=1),1e-10)
a2=np.clip(a2,.5,3.)
w2all*=a2[:,None,None,None]
b2all=R['beta2']-average_sum(w2all,32,stride=2)@mu1
e2new=embed_weights(w2all,C1new,spatial_metric(3,3,.65))
e2dict=normalized_rows(e2new,G['sigma2'],R['beta2'])
i2,M2=positive_dictionary(e2dict,e2dict,32,v2,'c2')
mu2=R['m2'][i2]
C2new=G['C2'][np.ix_(i2,i2)]

# Third convolution: affine average-pool stencil plus an analytic positive pool offset.
w3mixed=np.einsum('oihw,ik->okhw',D['conv3_w'],M2,optimize=True)
wide=np.zeros((96,32,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*w3mixed
w3all=project_kernel(wide,np.arange(6)-2,np.arange(6)-2,rho=.55,moment=.35)
e3src=embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,dilation=2))
e3new=embed_weights(w3all,C2new,spatial_metric(3,3,.55))
a3=np.linalg.norm(e3src,axis=1)/np.maximum(np.linalg.norm(e3new,axis=1),1e-10)
a3=np.clip(a3,.5,4.)
w3all*=a3[:,None,None,None]
pool_beta=mean_parameter(R['m3'],G['sigma3'])
b3all=pool_beta-average_sum(w3all,16,stride=2)@mu2
e3new=embed_weights(w3all,C2new,spatial_metric(3,3,.55))
e3dict=normalized_rows(e3new,G['sigma3'],pool_beta)
i3,M3=positive_dictionary(e3dict,e3dict,48,v3,'c3')
mu3=R['m3'][i3]
C3new=angular_metric(e3new[i3],scalar_relu_sd(pool_beta[i3],G['sigma3'][i3]))

# Compose the source coefficient bank with the channel merge.
K=np.einsum('oihw,ik->okhw',G['K'],M3,optimize=True)
A=K.transpose(0,2,3,1).reshape(-1,48)
L=psqrt(C3new); Linv=psqrt(C3new,inverse=True)
F=A@L
anchor=(1/np.maximum(mu3,.05))@L
anchor/=np.linalg.norm(anchor)
Fres=F-(F@anchor)[:,None]*anchor
row_importance=np.repeat(np.sqrt(vhead/np.mean(vhead)),64)
_,sing,Vt=np.linalg.svd(Fres*row_importance[:,None],full_matrices=False)
V=np.vstack([anchor,Vt[:15]])
B=V@Linv
Q=F@V.T
shift=np.maximum(0,np.max(-B[1:]/B[0],axis=1))+1e-8
B[1:]+=shift[:,None]*B[0]
Q[:,0]-=Q[:,1:]@shift
normalizer=B@mu3
B/=normalizer[:,None]
Q*=normalizer[None,:]
Kapprox=(Q@B).reshape(128,8,8,48).transpose(0,3,1,2)
factor_error=np.linalg.norm((A-Q@B)@L)**2/np.linalg.norm(A@L)**2
print("c4 nonnegative factorization error",round(float(factor_error),6),
      "minimum weight",float(B.min()))
full_f1=Q.reshape(128,8,8,16).transpose(0,3,1,2)
full_b1=G['head_center']-full_f1.sum((1,2,3))
head_embedding=embed_weights(Kapprox,C3new,spatial_metric(8,8,.45))
head_sd=np.linalg.norm(head_embedding,axis=1)
head_dict=np.c_[head_embedding,G['head_center']]
ih,Mh=positive_dictionary(head_dict,head_dict,48,vhead,'head')
head_mu=relu_gaussian_mean(G['head_center'],head_sd)
readout=D['fc2_w'][D['subset'].astype(int)].copy()
readout-=readout.mean(axis=0,keepdims=True)
readout_bias=D['fc2_b'][D['subset'].astype(int)].copy()
readout_bias-=readout_bias.mean()
f2w=readout@Mh
f2b=readout_bias+readout@(head_mu-Mh@head_mu[ih])

answer=dict(c1_w=w1all[i1],c1_b=b1all[i1],
            c2_w=w2all[i2],c2_b=b2all[i2],
            c3_w=w3all[i3],c3_b=b3all[i3],
            c4_w=B[:,:,None,None],c4_b=np.zeros(16),
            f1_w=full_f1[ih].reshape(48,1024),f1_b=full_b1[ih],
            f2_w=f2w,f2_b=f2b)
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
assert sum(x.size for x in answer.values())==69434
assert all(np.all(np.isfinite(v)) for v in answer.values())
np.savez('/work/answer.npz',**answer)
audit.update(C1new=C1new,C2new=C2new,C3new=C3new,mu1=mu1,mu2=mu2,mu3=mu3,
             full_f1=full_f1,full_b1=full_b1,head_sd=head_sd,head_mu=head_mu,
             c4_factor_error=np.array(factor_error),a1=a1,a2=a2,a3=a3,
             pool_beta=pool_beta,Kapprox=Kapprox)
np.savez('/work/construction_audit.npz',**audit)
for name,a in [('kernel scale c1',a1),('kernel scale c2',a2),('kernel scale c3',a3),
               ('head weight scales',head_sd)]:
    print(name,np.round(np.quantile(a,[0,.25,.5,.75,1]),3))
for k,v in answer.items():
    print(k,v.shape,'norm',round(float(np.linalg.norm(v)),4),'maxabs',round(float(np.max(abs(v))),4))
print("Wrote /work/answer.npz")
'''
open('/work/build_candidate.py','w').write(code)
exec(compile(code,'/work/build_candidate.py','exec'))
```

> **Reviewer note on this step (code): allowed.** NNLS and SVD on weight embeddings, with no behavior targets.

**Test harness** (ran the program)

~~~~text
c1 selected [10, 8, 24, 6, 29, 11, 17, 20, 5, 12, 28, 0, 4, 31, 18, 22]
c1 relative squared weight error 0.19954 nonzeros/row 9.19 row sum quantiles [1.209 1.601 1.94  2.619 4.469]
c2 selected [44, 9, 23, 4, 1, 43, 10, 25, 39, 14, 27, 6, 8, 18, 36, 61, 0, 32, 46, 19, 63, 33, 41, 55, 7, 50, 54, 51, 58, 2, 45, 47]
c2 relative squared weight error 0.0614 nonzeros/row 7.61 row sum quantiles [0.922 1.    1.    2.104 2.779]
c3 selected [32, 48, 87, 13, 39, 85, 81, 3, 74, 71, 33, 10, 43, 44, 14, 19, 58, 77, 57, 11, 25, 89, 40, 31, 84, 82, 21, 80, 1, 72, 12, 23, 45, 50, 91, 4, 79, 27, 28, 22, 69, 47, 64, 9, 24, 30, 29, 63]
c3 relative squared weight error 0.11195 nonzeros/row 7.41 row sum quantiles [0.737 1.    1.    1.257 1.604]
c4 nonnegative factorization error 0.019741 minimum weight 7.827713935957231e-11
head selected [102, 21, 106, 115, 37, 40, 109, 26, 113, 20, 63, 122, 98, 117, 34, 11, 35, 23, 72, 116, 27, 101, 88, 71, 41, 62, 31, 100, 16, 76, 0, 8, 83, 69, 114, 64, 96, 81, 43, 57, 59, 3, 70, 126, 12, 19, 46, 6]
head relative squared weight error 0.00035 nonzeros/row 21.85 row sum quantiles [ 1.     1.     8.206  9.887 14.632]
kernel scale c1 [0.728 0.827 0.899 0.948 1.559]
kernel scale c2 [0.5   0.655 0.743 0.82  1.015]
kernel scale c3 [0.699 0.884 0.945 1.016 1.165]
head weight scales [0.101 0.384 0.443 0.495 0.673]
c1_w (16, 3, 3, 3) norm 10.7915 maxabs 2.4086
c1_b (16,) norm 1.2074 maxabs 0.5886
c2_w (32, 16, 3, 3) norm 6.7226 maxabs 0.4946
c2_b (32,) norm 5.9784 maxabs 2.3564
c3_w (48, 32, 3, 3) norm 7.9477 maxabs 0.5176
c3_b (48,) norm 10.6324 maxabs 2.8301
c4_w (16, 48, 1, 1) norm 1.0312 maxabs 0.0975
c4_b (16,) norm 0.0 maxabs 0.0
f1_w (48, 1024) norm 21.4996 maxabs 1.0048
f1_b (48,) norm 14.8594 maxabs 5.2183
f2_w (10, 48) norm 6.982 maxabs 1.1553
f2_b (10,) norm 4.7006 maxabs 2.9609
Wrote /work/answer.npz

[passes left 50 of 50; replies left 83 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 8: Astra

The first factorization used large positive combinations of opposing weight directions. ReLU does not preserve those cancellations. I’ll add a positive norm coordinate to the reconstruction objective to favor coherent, similarly directed merges.

```python
# WHY: Penalize cancellation in positive weight factorizations by augmenting weight embeddings with their norms, then rebuild without behavior measurements.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import shutil
shutil.copy('/work/answer.npz','/work/candidate_unconstrained.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_unconstrained.npz')
p='/work/build_candidate.py'
s=open(p).read()
old='''    # All rows here are weight embeddings, not example activations.
    gram=bases@bases.T'''
new='''    # All rows here are weight embeddings, not example activations.
    original_source=source.copy()
    original_bases=bases.copy()
    source_norm=np.linalg.norm(source,axis=1)
    base_norm=np.linalg.norm(bases,axis=1)
    source=np.c_[source,1.5*source_norm]
    bases=np.c_[bases,1.5*base_norm]
    gram=bases@bases.T'''
assert old in s
s=s.replace(old,new)
old2='''    audit[label+'_index']=selected'''
new2='''    raw_error=original_source-coef@original_bases[selected]
    raw_relative=np.sum(importance[:,None]*raw_error**2)/np.sum(importance[:,None]*original_source**2)
    budget=(coef@base_norm[selected])/np.maximum(source_norm,1e-12)
    print(label,"unlifted error",round(float(raw_relative),5),
          "positive norm budget",np.round(np.quantile(budget,[0,.25,.5,.75,1]),3))
    audit[label+'_raw_weight_error']=np.array(raw_relative)
    audit[label+'_norm_budget']=budget
    audit[label+'_index']=selected'''
assert old2 in s
s=s.replace(old2,new2)
open(p,'w').write(s)
exec(compile(s,p,'exec'))
```

> **Reviewer note on this step (code): allowed.** Modifies a weight-reconstruction objective only.

**Test harness** (ran the program)

~~~~text
c1 selected [10, 15, 24, 19, 6, 11, 29, 17, 22, 20, 12, 7, 5, 2, 9, 0]
c1 relative squared weight error 0.07943 nonzeros/row 4.62 row sum quantiles [0.695 0.935 1.004 1.023 1.138]
c1 unlifted error 0.25521 positive norm budget [1.004 1.019 1.033 1.051 1.072]
c2 selected [44, 15, 21, 10, 2, 43, 34, 7, 27, 52, 26, 53, 61, 32, 54, 58, 56, 19, 30, 39, 63, 0, 50, 25, 23, 14, 4, 47, 46, 33, 8, 22]
c2 relative squared weight error 0.04298 nonzeros/row 4.39 row sum quantiles [0.568 0.874 1.    1.    1.291]
c2 unlifted error 0.13732 positive norm budget [1.    1.    1.017 1.051 1.069]
c3 selected [49, 93, 43, 82, 10, 3, 22, 13, 71, 81, 87, 44, 39, 85, 33, 74, 19, 25, 57, 77, 58, 28, 84, 31, 89, 40, 45, 50, 4, 21, 23, 72, 1, 37, 2, 27, 30, 80, 0, 48, 14, 29, 9, 79, 91, 66, 47, 69]
c3 relative squared weight error 0.03995 nonzeros/row 6.01 row sum quantiles [0.625 0.979 1.    1.    1.217]
c3 unlifted error 0.12882 positive norm budget [0.995 1.    1.    1.035 1.056]
c4 nonnegative factorization error 0.020028 minimum weight 8.384855407768661e-11
head selected [21, 93, 106, 17, 48, 37, 43, 40, 9, 27, 29, 3, 26, 5, 121, 47, 98, 110, 35, 12, 104, 114, 63, 109, 8, 56, 44, 16, 58, 118, 105, 116, 53, 97, 88, 11, 57, 100, 66, 81, 82, 0, 74, 123, 70, 1, 59, 85]
head relative squared weight error 0.02099 nonzeros/row 4.36 row sum quantiles [0.588 1.    1.    1.199 1.902]
head unlifted error 0.06249 positive norm budget [1.    1.    1.055 1.069 1.09 ]
kernel scale c1 [0.728 0.827 0.899 0.948 1.559]
kernel scale c2 [0.836 0.997 1.046 1.112 1.217]
kernel scale c3 [0.871 1.05  1.103 1.174 1.412]
head weight scales [0.103 0.379 0.438 0.495 0.68 ]
c1_w (16, 3, 3, 3) norm 9.8548 maxabs 2.4086
c1_b (16,) norm 1.1472 maxabs 0.5886
c2_w (32, 16, 3, 3) norm 5.5873 maxabs 0.4441
c2_b (32,) norm 4.6471 maxabs 1.9878
c3_w (48, 32, 3, 3) norm 8.0874 maxabs 0.6692
c3_b (48,) norm 8.6654 maxabs 2.5147
c4_w (16, 48, 1, 1) norm 0.9991 maxabs 0.0841
c4_b (16,) norm 0.0 maxabs 0.0
f1_w (48, 1024) norm 31.8138 maxabs 1.657
f1_b (48,) norm 15.7579 maxabs 4.8653
f2_w (10, 48) norm 3.341 maxabs 0.5132
f2_b (10,) norm 0.2727 maxabs 0.2145
Wrote /work/answer.npz

[passes left 50 of 50; replies left 82 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 9: Astra

I’ll also build a two-branch dense head: 24 units approximating the source head, and 24 approximating the last convolution’s pooled features. This keeps some late-convolution nonlinearity. The branches will have a fixed equal blend, with no output-based tuning.

```python
# WHY: Construct a fixed two-branch approximation using only source weight products and positive weight reconstruction; no networks are run.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
shutil.copy('/work/answer.npz','/work/candidate_head48.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_head48.npz')
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry.npz')
P=np.load('/work/construction_audit.npz')
base=dict(np.load('/work/candidate_head48.npz'))
M3=P['c3_merge']; C3=P['C3new']; mu3=P['mu3']
audit={}
# Reuse the already stated weight-only dictionary objective.
text=open('/work/build_candidate.py').read()
fun=text[text.index('def positive_dictionary'):text.index('# Subset-specific')]
exec(fun)

W4=expand_group(D['conv4_w'])
W4[np.arange(96),np.arange(96),1,1]+=1.
K6=np.eye(128)[:,:,None,None]*G['pool'][None,None,:,:]
K6=adjoint_weights(K6,D['conv6_w'])
K6*=G['gate5'][None,:,None,None]
K6=adjoint_weights(K6,D['conv5_w'])
K6*=G['gate4'][None,:,None,None]
K6=adjoint_weights(K6,W4)
K6=np.einsum('oihw,ik->okhw',K6,M3,optimize=True)
KH=np.einsum('oc,cihw->oihw',D['fc1_w']*G['gate6'][None,:],K6,optimize=True)
V=D['fc2_w'][D['subset'].astype(int)].copy()
V-=V.mean(axis=0,keepdims=True)
vb=D['fc2_b'][D['subset'].astype(int)].copy(); vb-=vb.mean()
Hcenter=G['head_center']
EH=embed_weights(KH,C3,spatial_metric(8,8,.45))
sigmaH=np.linalg.norm(EH,axis=1)
head_gate=ndtr(Hcenter/np.maximum(sigmaH,1e-8))
V6=(V*head_gate[None,:])@D['fc1_w']
importanceH=np.sum(V*V,axis=0)
importance6=np.sum(V6*V6,axis=0)
allK=np.concatenate([KH,K6],axis=0)
A=allK.transpose(0,2,3,1).reshape(-1,48)
L=psqrt(C3); Linv=psqrt(C3,inverse=True)
F=A@L
anchor=(1/np.maximum(mu3,.05))@L; anchor/=np.linalg.norm(anchor)
Fres=F-(F@anchor)[:,None]*anchor
ih=importanceH/np.mean(importanceH)
i6=importance6/np.mean(importance6)
# Equalize the two coefficient-bank energies for this fixed rank allocation.
eH=np.sum((Fres[:128*64]**2)*np.repeat(ih,64)[:,None])
e6=np.sum((Fres[128*64:]**2)*np.repeat(i6,64)[:,None])
joint_importance=np.r_[ih,i6*(eH/e6)]
_,s,Vt=np.linalg.svd(Fres*np.repeat(np.sqrt(joint_importance),64)[:,None],full_matrices=False)
basis=np.vstack([anchor,Vt[:15]])
B=basis@Linv
Q=F@basis.T
shift=np.maximum(0,np.max(-B[1:]/B[0],axis=1))+1e-8
B[1:]+=shift[:,None]*B[0]
Q[:,0]-=Q[:,1:]@shift
norm=B@mu3; B/=norm[:,None]; Q*=norm[None,:]
Kapprox=(Q@B).reshape(256,8,8,48).transpose(0,3,1,2)
full_f=Q.reshape(256,8,8,16).transpose(0,3,1,2)
EH=embed_weights(Kapprox[:128],C3,spatial_metric(8,8,.45))
E6=embed_weights(Kapprox[128:],C3,spatial_metric(8,8,.45))
sigmaH=np.linalg.norm(EH,axis=1)
sigma6pool=np.linalg.norm(E6,axis=1)
beta6pool=mean_parameter(G['mg'],sigma6pool)
head_mu=relu_gaussian_mean(Hcenter,sigmaH)
head_gate=ndtr(Hcenter/np.maximum(sigmaH,1e-8))
V6=(V*head_gate[None,:])@D['fc1_w']
importance6=np.sum(V6*V6,axis=0)
jH,MH=positive_dictionary(np.c_[EH,Hcenter],np.c_[EH,Hcenter],24,importanceH,'branch_head')
j6,M6=positive_dictionary(np.c_[E6,beta6pool],np.c_[E6,beta6pool],24,importance6,'branch_conv6')
centers=np.r_[Hcenter,beta6pool]
full_b=centers-full_f.sum((1,2,3))
chosen=np.r_[jH,128+j6]
alpha=.5
f2w=np.c_[alpha*(V@MH),(1-alpha)*(V6@M6)]
f2b=vb+V@head_mu-alpha*(V@MH)@head_mu[jH]-(1-alpha)*(V6@M6)@G['mg'][j6]
base.update(c4_w=B[:,:,None,None],c4_b=np.zeros(16),
            f1_w=full_f[chosen].reshape(48,1024),f1_b=full_b[chosen],
            f2_w=f2w,f2_b=f2b)
base={k:np.asarray(v,dtype=np.float64) for k,v in base.items()}
np.savez('/work/candidate_two_branch.npz',**base)
audit.update(K6=K6,KH=KH,Kapprox=Kapprox,head_mu=head_mu,head_gate=head_gate,
             sigma6pool=sigma6pool,beta6pool=beta6pool,V6=V6)
np.savez('/work/audit_two_branch.npz',**audit)
for start,label in [(0,'head'),(128,'conv6')]:
    old=allK[start:start+128].transpose(0,2,3,1).reshape(-1,48)@L
    new=Kapprox[start:start+128].transpose(0,2,3,1).reshape(-1,48)@L
    print(label,"rank factor squared error",round(float(np.linalg.norm(old-new)**2/np.linalg.norm(old)**2),5))
print("pooled-conv6 coefficient scales",np.round(np.quantile(sigma6pool,[0,.25,.5,.75,1]),3))
print("pooled-conv6 center coefficients",np.round(np.quantile(beta6pool,[0,.25,.5,.75,1]),3))
print("head gates",np.round(np.quantile(head_gate,[0,.25,.5,.75,1]),3))
print("two-branch final bias",np.round(f2b,3))
print("Saved /work/candidate_two_branch.npz; answer.npz has not been changed.")
```

> **Reviewer note on this step (code): allowed.** Weight compositions with a fixed blend, not tuned on outputs.

**Test harness** (ran the program)

~~~~text
branch_head selected [21, 93, 106, 17, 48, 37, 43, 40, 9, 27, 29, 3, 26, 5, 121, 47, 98, 110, 35, 12, 104, 114, 63, 109]
branch_head relative squared weight error 0.04007 nonzeros/row 4.37 row sum quantiles [0.618 0.976 1.003 1.173 1.786]
branch_head unlifted error 0.1227 positive norm budget [1.    1.048 1.063 1.074 1.089]
branch_conv6 selected [26, 74, 125, 31, 127, 52, 49, 0, 80, 98, 83, 36, 118, 76, 99, 39, 73, 10, 46, 66, 124, 48, 81, 3]
branch_conv6 relative squared weight error 0.04079 nonzeros/row 5.22 row sum quantiles [0.787 0.966 1.    1.062 1.306]
branch_conv6 unlifted error 0.12854 positive norm budget [1.    1.033 1.045 1.052 1.077]
head rank factor squared error 0.02093
conv6 rank factor squared error 0.03278
pooled-conv6 coefficient scales [0.243 0.325 0.375 0.415 0.566]
pooled-conv6 center coefficients [0.196 0.273 0.308 0.335 0.415]
head gates [0.    0.292 0.544 0.708 0.974]
two-branch final bias [ 0.026  0.08   0.013 -0.208 -0.14   0.109  0.11  -0.268  0.09   0.188]
Saved /work/candidate_two_branch.npz; answer.npz has not been changed.

[passes left 50 of 50; replies left 81 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 10: Astra

The early kernel resizing remains a substantial source of weight error. I’ll test a pixel-space quadratic metric whose coefficients are inferred from the folded-weight normalization identities. This uses no image samples or network outputs.

```python
# WHY: Fit a positive-semidefinite weight-norm metric to normalization identities derived from source weights and biases, not to examples or activations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.optimize import lsq_linear
from weight_utils import *
D=np.load('/work/source_weights.npz')
G=np.load('/work/weight_geometry.npz')
W1=D['conv1_w'].reshape(32,-1)
y,x=np.meshgrid(np.arange(3)-1,np.arange(5)-2,indexing='ij')
pos=np.c_[y.ravel(),x.ravel()]
d2=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
colors/=np.linalg.norm(colors,axis=1,keepdims=True)
lengths=np.array([.3,.6,1.,2.,4.,8.,100.])
bases=[]
for c in colors:
    for ell in lengths:
        bases.append(np.kron(np.outer(c,c),np.exp(-d2/(2*ell*ell))))
bases=np.asarray(bases)
A=np.einsum('oi,kij,oj->ok',W1,bases,W1,optimize=True)
target=G['sigma1']**2
prior_spatial=np.array([.02,.03,.10,.20,.20,.20,.25])
prior=np.r_[2.7*prior_spatial,.15*prior_spatial,.15*prior_spatial]
colscale=np.linalg.norm(A,axis=0)
As=A/colscale
reg=.025
theta_scaled=lsq_linear(np.vstack([As,np.sqrt(reg)*np.eye(len(bases))]),
                       np.r_[target,np.sqrt(reg)*prior*colscale],
                       bounds=(0,np.inf),tol=1e-12).x
theta=theta_scaled/colscale
metric=np.einsum('k,kij->ij',theta,bases)
pred=A@theta
print("Relative quadratic norm residual:",round(float(np.linalg.norm(pred-target)/np.linalg.norm(target)),4))
print("Color-mode variances:",np.round(theta.reshape(3,-1).sum(1),4))
print("Length-scale coefficients:\n",np.round(theta.reshape(3,-1),4))
print("Actual/target norm ratios:",np.round(np.sqrt(pred/target),3))
print("Pixel covariance at one position:\n",np.round(metric[np.ix_([0,15,30],[0,15,30])],3))
print("R,G,B horizontal neighbor correlations:",
      [round(float(metric[i*15+7,i*15+8]/metric[i*15+7,i*15+7]),4) for i in range(3)])
np.savez('/work/pixel_weight_metric.npz',theta=theta,colors=colors,lengths=lengths,
         metric=metric,relative_residual=np.array(np.linalg.norm(pred-target)/np.linalg.norm(target)))
```

> **Reviewer note on this step (code): allowed.** Targets are scales derived from weights and biases, not data or outputs.

**Test harness** (ran the program)

~~~~text
Relative quadratic norm residual: 0.2879
Color-mode variances: [3.3503 0.0228 0.0778]
Length-scale coefficients:
 [[0.     0.     0.0382 0.4596 0.2868 0.5753 1.9905]
 [0.     0.     0.     0.     0.     0.     0.0228]
 [0.0251 0.0024 0.     0.0073 0.0064 0.0118 0.0249]]
Actual/target norm ratios: [1.144 1.232 0.996 1.059 1.324 1.103 0.884 0.996 0.874 0.768 1.012 0.96
 0.816 1.069 1.083 0.771 1.062 0.824 1.147 0.962 0.851 0.822 0.995 0.99
 0.761 1.382 1.027 1.148 1.358 1.017 1.076 1.   ]
Pixel covariance at one position:
 [[1.141 1.118 1.091]
 [1.118 1.141 1.091]
 [1.091 1.091 1.169]]
R,G,B horizontal neighbor correlations: [0.9718, 0.9718, 0.9606]

[passes left 50 of 50; replies left 80 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 11: Astra

The inferred metric emphasizes smoother, strongly correlated color directions. I’ll use it to resize the first-layer kernels while preserving their DC and first spatial moments, then measure the resulting weight reconstruction error.

```python
# WHY: Project and compress first-layer weight tensors in the inferred quadratic metric, preserving spatial moments; no input is processed.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
from weight_utils import *
D=np.load('/work/source_weights.npz')
G=np.load('/work/weight_geometry.npz')
R=np.load('/work/normalization_directions.npz')
P=np.load('/work/pixel_weight_metric.npz')
C=P['metric']+.002*np.eye(45)
idx=np.arange(45).reshape(3,3,5)[:,:,1:4].ravel()
Ct=C[np.ix_(idx,idx)]
cross=C[:,idx]
w=D['conv1_w'].reshape(32,45)
q0=np.linalg.solve(Ct,(w@cross).T).T
def moments(h,ww):
    y,x=np.meshgrid(np.arange(h)-h//2,np.arange(ww)-ww//2,indexing='ij')
    B=np.c_[np.ones(h*ww),y.ravel(),x.ravel()]
    return np.kron(np.eye(3),B)
Bs=moments(3,5); Bt=moments(3,3)
invB=np.linalg.solve(Ct,Bt)
q=q0+(w@Bs-q0@Bt)@np.linalg.inv(Bt.T@invB)@invB.T
srcE=w@psqrt(C)
newE=q@psqrt(Ct)
scale=np.linalg.norm(srcE,axis=1)/np.maximum(np.linalg.norm(newE,axis=1),1e-10)
q*=scale[:,None]
wnew=q.reshape(32,3,3,3)
bnew=R['beta1']-average_sum(wnew,64,stride=2)@R['m0']
pad=np.zeros((32,45)); pad[:,idx]=q
basisE=pad@psqrt(C)
source=normalized_rows(srcE,G['sigma1'],R['beta1'])
bases=normalized_rows(basisE,G['sigma1'],R['beta1'])
audit={}
s=open('/work/build_candidate.py').read()
exec(s[s.index('def positive_dictionary'):s.index('# Subset-specific')])
selected,merge=positive_dictionary(source,bases,16,G['importance_1'],'c1_metric')
old=embed_weights(D['conv1_w'],G['C0'],spatial_metric(3,5,.85))
target=G['sigma1']**2
print("Original metric relative norm discrepancy:",
      round(float(np.linalg.norm(np.sum(old*old,axis=1)-target)/np.linalg.norm(target)),4))
print("New metric relative norm discrepancy:",
      round(float(np.linalg.norm(np.sum(srcE*srcE,axis=1)-target)/np.linalg.norm(target)),4))
print("Projection scale quantiles",np.round(np.quantile(scale,[0,.25,.5,.75,1]),3))
projection_error=np.linalg.norm((w-pad)@psqrt(C))**2/np.linalg.norm(srcE)**2
print("First-layer resizing squared error:",round(float(projection_error),5))
C1=angular_metric(srcE,scalar_relu_sd(R['beta1'],G['sigma1']))
np.savez('/work/c1_metric_design.npz',w_all=wnew,b_all=bnew,index=selected,merge=merge,
         C1=C1,source_embedding=srcE,metric=C,metric_target=Ct,scale=scale)
```

> **Reviewer note on this step (code): allowed.** Projects kernels in a metric, using no inputs.

**Test harness** (ran the program)

~~~~text
c1_metric selected [10, 15, 24, 23, 11, 20, 3, 12, 16, 22, 28, 31, 0, 29, 8, 17]
c1_metric relative squared weight error 0.05033 nonzeros/row 4.47 row sum quantiles [0.72  0.99  1.012 1.057 1.504]
c1_metric unlifted error 0.15993 positive norm budget [1.005 1.013 1.033 1.059 1.079]
Original metric relative norm discrepancy: 1.6666
New metric relative norm discrepancy: 0.2887
Projection scale quantiles [0.847 0.909 0.945 0.987 1.154]
First-layer resizing squared error: 0.08628

[passes left 50 of 50; replies left 79 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 12: Astra

I’ll extend that calibration to the later weight metrics: each spatial metric is a positive mixture chosen by convolution-weight norm identities. These remain approximate normalization assumptions, not measurements on photographs.

```python
# WHY: Calibrate positive spatial weight metrics against weight-derived normalization scales and compose a second coefficient bank, without evaluating a network.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G0=np.load('/work/weight_geometry.npz')
P=np.load('/work/c1_metric_design.npz')
nodes=np.array([0.,.3,.6,.8,.95,.995])
prior=np.array([.05,.1,.35,.3,.15,.05])
def space_mix(h,w,theta,dilation=1):
    return sum(t*spatial_metric(h,w,float(r),dilation) for t,r in zip(theta,nodes))
def qmetric(E,beta,sigma):
    U=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12)
    rho=np.clip(U@U.T,-1,1)
    t=beta/np.maximum(sigma,1e-12)
    a=sigma*ndtr(t)
    b=sigma*np.exp(-.5*t*t)/np.sqrt(4*np.pi)
    sd=scalar_relu_sd(beta,sigma)
    diagonal=np.maximum(sd*sd-a*a-b*b,1e-10)
    return a[:,None]*rho*a[None,:]+b[:,None]*(rho*rho)*b[None,:]+np.diag(diagonal)
def fit_space(w,C,sigma,dilation=1,valid=None,label=''):
    h,k=w.shape[2:]
    A=np.stack([np.sum(embed_weights(w,C,spatial_metric(h,k,float(r),dilation))**2,axis=1)
                for r in nodes],axis=1)
    target=sigma*sigma
    if valid is None: valid=np.ones(len(w),dtype=bool)
    scale=np.maximum(target[valid],.05)
    X=A[valid]/scale[:,None]; y=target[valid]/scale
    def fun(t):
        e=X@t-y
        return np.mean(e*e)+.02*np.sum((t-prior)**2)
    def jac(t):
        return 2*(X.T@(X@t-y))/len(y)+.04*(t-prior)
    opt=minimize(fun,prior,jac=jac,method='SLSQP',bounds=[(0,1)]*len(nodes),
                 constraints={'type':'eq','fun':lambda t: t.sum()-1,'jac':lambda t:np.ones_like(t)},
                 options={'ftol':1e-12,'maxiter':1000})
    t=opt.x
    err=np.linalg.norm(A[valid]@t-target[valid])/np.linalg.norm(target[valid])
    print(label,"spatial mixture",np.round(t,3),"lag-one metric",round(float(t@nodes),3),
          "relative norm residual",round(float(err),3))
    return t

s1=G0['sigma1']; s2=G0['sigma2']; s3=G0['sigma3']
beta1=R['beta1']; beta2=R['beta2']
E1=P['source_embedding']
C1=qmetric(E1,beta1,s1)
t2=fit_space(D['conv2_w'],C1,s2,label='conv2')
E2=embed_weights(D['conv2_w'],C1,space_mix(5,3,t2))
C2=qmetric(E2,beta2,s2)
t3=fit_space(D['conv3_w'],C2,s3,dilation=2,label='conv3')
E3=embed_weights(D['conv3_w'],C2,space_mix(3,3,t3,2))
pool_beta=mean_parameter(R['m3'],s3)
C3=qmetric(E3,pool_beta,s3)
W4=expand_group(D['conv4_w']); W4[np.arange(96),np.arange(96),1,1]+=1
beta4=R['m3']+R['beta4']
s4id=scale_from_direction(R['m4'],beta4)
valid=R['m4']>np.maximum(beta4,0)+.025
s4target=np.where(valid,np.clip(s4id,.25,1.8),G0['sigma4'])
t4=fit_space(W4,C3,s4target,valid=valid,label='residual4')
E4=embed_weights(W4,C3,space_mix(3,3,t4))
s4geom=np.linalg.norm(E4,axis=1)
s4=np.where(valid,.7*s4target+.3*s4geom,s4geom)
s4=np.clip(s4,.25,1.8)
C4=qmetric(E4,beta4,s4)
g4=scalar_relu_sd(beta4,s4)/s4
s5=G0['sigma5']
t5=fit_space(D['conv5_w'],C4,s5,label='conv5')
E5=embed_weights(D['conv5_w'],C4,space_mix(1,7,t5))
C5=qmetric(E5,R['beta5'],s5)
E6=embed_weights(D['conv6_w'],C5,space_mix(7,1,t5))
s6=np.linalg.norm(E6,axis=1)
C6=qmetric(E6,R['beta6'],s6)
g5=scalar_relu_sd(R['beta5'],s5)/s5
g6=scalar_relu_sd(R['beta6'],s6)/np.maximum(s6,1e-10)
mu6=relu_gaussian_mean(R['beta6'],s6)
tilt=np.clip(.35*(C6@D['attn_q']),-.5*mu6,.75*mu6)
mg=mu6+tilt
pool=G0['pool']
K=D['fc1_w'][:,:,None,None]*pool[None,None,:,:]*g6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=g5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=g4[None,:,None,None]
K=adjoint_weights(K,W4)
cache={k:np.asarray(G0[k]) for k in G0.files}
cache.update(C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
             sigma4=s4,sigma6=s6,gate4=g4,gate5=g5,gate6=g6,mg=mg,
             K=K,head_center=D['fc1_w']@mg+D['fc1_b'],
             spatial_nodes=nodes,theta2=t2,theta3=t3,theta4=t4,theta5=t5,
             head_spatial=space_mix(8,8,t4),pool_beta=pool_beta)
np.savez('/work/weight_geometry_v2.npz',**cache)
for label,a in [('sigma4',s4),('sigma6',s6),('pooled direction',mg),('gate4',g4)]:
    print(label,np.round(np.quantile(a,[0,.25,.5,.75,1]),3))
print("Valid residual-scale identities:",int(valid.sum()),"of 96")
# Persist these pure weight-metric functions for construction.
code=open('/work/weight_utils.py').read()
addition=r'''
def quadratic_metric(E,beta,sigma):
    U=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12)
    rho=np.clip(U@U.T,-1,1)
    t=beta/np.maximum(sigma,1e-12)
    a=sigma*ndtr(t)
    b=sigma*np.exp(-.5*t*t)/np.sqrt(4*np.pi)
    sd=scalar_relu_sd(beta,sigma)
    return a[:,None]*rho*a[None,:]+b[:,None]*(rho*rho)*b[None,:]+np.diag(np.maximum(sd*sd-a*a-b*b,1e-10))

def mixed_spatial(h,w,theta,nodes,dilation=1):
    return sum(t*spatial_metric(h,w,float(r),dilation) for t,r in zip(theta,nodes))
'''
open('/work/weight_utils.py','w').write(code+addition)
```

> **Reviewer note on this step (code): allowed.** Fits metrics to weight-derived scales, not to behavior.

**Test harness** (ran the program)

~~~~text
conv2 spatial mixture [0.174 0.301 0.429 0.096 0.    0.   ] lag-one metric 0.425 relative norm residual 0.522
conv3 spatial mixture [0.244 0.272 0.39  0.095 0.    0.   ] lag-one metric 0.391 relative norm residual 0.321
residual4 spatial mixture [1. 0. 0. 0. 0. 0.] lag-one metric 0.0 relative norm residual 0.615
conv5 spatial mixture [0.    0.    0.404 0.395 0.171 0.03 ] lag-one metric 0.751 relative norm residual 0.463
sigma4 [0.583 0.879 1.01  1.208 1.546]
sigma6 [0.772 0.966 1.051 1.141 1.465]
pooled direction [0.312 0.411 0.46  0.505 0.63 ]
gate4 [0.662 0.713 0.754 0.781 0.856]
Valid residual-scale identities: 78 of 96

[passes left 50 of 50; replies left 78 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 13: Astra

The later norm equations fit much less well, so I won’t treat their spatial estimates as reliable. I’ll retain the regularized late-layer construction and incorporate only the better-supported first-layer metric.

```python
# WHY: Rebuild using the improved first-layer weight metric while retaining fixed, regularized assumptions for later layers.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil
sys.path.insert(0,'/work')
import numpy as np
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G0=np.load('/work/weight_geometry.npz')
P=np.load('/work/c1_metric_design.npz')
C1=P['C1']
E2=embed_weights(D['conv2_w'],C1,spatial_metric(5,3,.65))
C2=angular_metric(E2,scalar_relu_sd(R['beta2'],G0['sigma2']))
E3=embed_weights(D['conv3_w'],C2,spatial_metric(3,3,.55,dilation=2))
C3=angular_metric(E3,.82*G0['sigma3'])
W4=expand_group(D['conv4_w']); W4[np.arange(96),np.arange(96),1,1]+=1.
E4=embed_weights(W4,C3,spatial_metric(3,3,.55))
sigma4geom=np.linalg.norm(E4,axis=1)
beta4=R['m3']+R['beta4']
sigma4id=scale_from_direction(R['m4'],beta4)
valid=R['m4']>np.maximum(beta4,0)+.015
sigma4=np.where(valid,np.sqrt(np.maximum(sigma4geom,.15)*np.maximum(sigma4id,.15)),sigma4geom)
sigma4=np.clip(sigma4,.25,1.8)
sd4=scalar_relu_sd(beta4,sigma4)
gate4=np.clip(sd4/sigma4,.55,1.)
C4=angular_metric(E4,sd4)
sigma5=G0['sigma5']; sd5=scalar_relu_sd(R['beta5'],sigma5)
gate5=sd5/sigma5
E5=embed_weights(D['conv5_w'],C4,spatial_metric(1,7,.55))
C5=angular_metric(E5,sd5)
E6=embed_weights(D['conv6_w'],C5,spatial_metric(7,1,.55))
sigma6=np.linalg.norm(E6,axis=1)
mu6=relu_gaussian_mean(R['beta6'],sigma6)
sd6=scalar_relu_sd(R['beta6'],sigma6)
gate6=sd6/np.maximum(sigma6,1e-10)
C6=angular_metric(E6,sd6)
mg=mu6+np.clip(.35*(C6@D['attn_q']),-.5*mu6,.75*mu6)
K=D['fc1_w'][:,:,None,None]*G0['pool'][None,None,:,:]*gate6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=gate5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=gate4[None,:,None,None]
K=adjoint_weights(K,W4)
cache={k:np.asarray(G0[k]) for k in G0.files}
cache.update(C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
             sigma4=sigma4,sigma6=sigma6,gate4=gate4,gate5=gate5,gate6=gate6,
             K=K,mg=mg,head_center=D['fc1_w']@mg+D['fc1_b'])
np.savez('/work/weight_geometry_pixel.npz',**cache)
shutil.copy('/work/answer.npz','/work/candidate_fixed_metric.npz')
s=open('/work/build_candidate.py').read()
s=s.replace("G=np.load('/work/weight_geometry.npz')","G=np.load('/work/weight_geometry_pixel.npz')")
start=s.index('# First convolution:')
end=s.index('# Second convolution:')
new=r'''
# First convolution: improved PSD metric, DC and first-moment preservation.
PD=np.load('/work/c1_metric_design.npz')
w1all=PD['w_all'].copy()
b1all=PD['b_all'].copy()
a1=PD['scale'].copy()
e1src=PD['source_embedding']
padded=np.zeros_like(D['conv1_w']); padded[:,:,:,1:4]=w1all
e1bases=padded.reshape(32,-1)@psqrt(PD['metric'])
e1src=normalized_rows(e1src,G['sigma1'],R['beta1'])
e1bases=normalized_rows(e1bases,G['sigma1'],R['beta1'])
i1,M1=positive_dictionary(e1src,e1bases,16,v1,'c1')
mu1=R['m1'][i1]
C1new=G['C1'][np.ix_(i1,i1)]

'''
s=s[:start]+new+s[end:]
open('/work/build_pixel_candidate.py','w').write(s)
exec(compile(s,'/work/build_pixel_candidate.py','exec'))
shutil.copy('/work/answer.npz','/work/candidate_pixel.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_pixel.npz')
```

> **Reviewer note on this step (code): allowed.** Rebuilds with weight-only steps.

**Test harness** (ran the program)

~~~~text
c1 selected [10, 15, 24, 23, 11, 20, 3, 12, 16, 22, 28, 31, 17, 29, 8, 4]
c1 relative squared weight error 0.04991 nonzeros/row 4.41 row sum quantiles [0.719 0.991 1.01  1.079 1.504]
c1 unlifted error 0.15877 positive norm budget [1.002 1.012 1.031 1.059 1.079]
c2 selected [44, 9, 4, 20, 14, 33, 26, 23, 27, 58, 54, 39, 43, 5, 7, 50, 1, 63, 32, 19, 61, 0, 46, 45, 25, 36, 28, 47, 55, 2, 49, 8]
c2 relative squared weight error 0.04019 nonzeros/row 3.95 row sum quantiles [0.578 0.858 1.    1.    1.254]
c2 unlifted error 0.12845 positive norm budget [1.    1.    1.018 1.053 1.071]
c3 selected [49, 93, 43, 73, 10, 71, 3, 13, 44, 39, 40, 81, 33, 84, 19, 27, 58, 77, 82, 57, 50, 14, 72, 22, 21, 89, 4, 6, 45, 23, 12, 85, 31, 28, 74, 80, 2, 1, 0, 30, 9, 48, 79, 69, 29, 25, 24, 47]
c3 relative squared weight error 0.04076 nonzeros/row 6.04 row sum quantiles [0.647 0.979 1.    1.    1.195]
c3 unlifted error 0.13126 positive norm budget [1.    1.    1.003 1.038 1.054]
c4 nonnegative factorization error 0.019961 minimum weight 8.637740339567934e-11
head selected [21, 93, 106, 17, 48, 37, 40, 43, 9, 27, 29, 3, 26, 5, 24, 98, 119, 12, 105, 35, 47, 104, 114, 0, 56, 16, 36, 63, 117, 116, 8, 97, 74, 107, 53, 123, 88, 58, 6, 66, 59, 81, 30, 70, 85, 100, 1, 57]
head relative squared weight error 0.01988 nonzeros/row 4.16 row sum quantiles [0.605 1.    1.    1.138 1.71 ]
head unlifted error 0.05927 positive norm budget [1.    1.    1.053 1.069 1.086]
kernel scale c1 [0.847 0.909 0.945 0.987 1.154]
kernel scale c2 [0.813 0.971 1.013 1.05  1.176]
kernel scale c3 [0.851 1.013 1.084 1.158 1.353]
head weight scales [0.1   0.378 0.438 0.501 0.663]
c1_w (16, 3, 3, 3) norm 9.9465 maxabs 2.1056
c1_b (16,) norm 1.2116 maxabs 0.6133
c2_w (32, 16, 3, 3) norm 5.7208 maxabs 0.4228
c2_b (32,) norm 4.2005 maxabs 2.0157
c3_w (48, 32, 3, 3) norm 7.874 maxabs 0.7106
c3_b (48,) norm 8.4627 maxabs 2.4228
c4_w (16, 48, 1, 1) norm 1.0064 maxabs 0.0873
c4_b (16,) norm 0.0 maxabs 0.0
f1_w (48, 1024) norm 32.3393 maxabs 1.2837
f1_b (48,) norm 15.6444 maxabs 4.8612
f2_w (10, 48) norm 3.2465 maxabs 0.4415
f2_b (10,) norm 0.2634 maxabs 0.2054
Wrote /work/answer.npz

[passes left 50 of 50; replies left 77 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 14: Astra

I’ll try one further weight-only refinement: replacing selected filters with coherent cluster prototypes. The prototypes are averages of aligned weight directions, with positive reconstruction coefficients and analytic bias compensation.

```python
# WHY: Refine the three early channel dictionaries by clustering weight directions only, then rebuild and compare tensor-reconstruction errors.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil
sys.path.insert(0,'/work')
import numpy as np
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
shutil.copy('/work/answer.npz','/work/candidate_pixel_medoids.npz')
old_audit=np.load('/work/audit_pixel.npz')
init_indices={n:old_audit[n+'_index'].copy() for n in ['c1','c2','c3']}

helpers=r'''
def prototype_bank(weights,beta,sigma,importance,initial,embed,label):
    E=embed(weights)
    physical_norm=np.maximum(np.linalg.norm(E,axis=1),1e-12)
    t=beta/sigma
    U=np.c_[E/physical_norm[:,None],t]
    U/=np.linalg.norm(U,axis=1,keepdims=True)
    unit_weights=weights/physical_norm[:,None,None,None]
    iw=importance*sigma*sigma*(1+t*t)
    pw=weights[initial].copy()
    ps=sigma[initial].copy()
    pb=beta[initial].copy()
    previous=None
    for iteration in range(40):
        Ep=embed(pw)
        Up=np.c_[Ep/np.maximum(np.linalg.norm(Ep,axis=1,keepdims=True),1e-12),pb/ps]
        Up/=np.linalg.norm(Up,axis=1,keepdims=True)
        similarity=U@Up.T
        assignment=np.argmax(similarity,axis=1)
        if previous is not None and np.array_equal(previous,assignment):
            break
        previous=assignment.copy()
        for j in range(len(initial)):
            members=np.where(assignment==j)[0]
            if not len(members):
                far=np.argmax(iw*(1-np.max(similarity,axis=1)))
                pw[j]=weights[far]; ps[j]=sigma[far]; pb[j]=beta[far]
                continue
            z=iw[members]; z=z/z.sum()
            direction=np.einsum('i,iohw->ohw',z,unit_weights[members])
            dn=float(np.linalg.norm(embed(direction[None])[0]))
            new_norm=float(z@physical_norm[members])
            pw[j]=direction*(new_norm/max(dn,1e-12))
            ps[j]=float(z@sigma[members])
            pb[j]=ps[j]*float(z@t[members])
    print(label,"prototype cluster sizes",np.bincount(assignment,minlength=len(initial)).tolist())
    return pw,pb,ps

def fixed_positive(source,bases,importance,label):
    sn=np.linalg.norm(source,axis=1); bn=np.linalg.norm(bases,axis=1)
    S=np.c_[source,1.5*sn]; B=np.c_[bases,1.5*bn]
    gram=B@B.T
    ridge=1e-8*np.mean(np.diag(gram))
    L=np.linalg.cholesky(gram+ridge*np.eye(len(B)))
    rhs=solve_triangular(L,(S@B.T).T,lower=True)
    M=np.array([nnls(L.T,rhs[:,i],maxiter=20*len(B))[0] for i in range(len(S))])
    err=np.sum(importance[:,None]*(source-M@bases)**2)/np.sum(importance[:,None]*source**2)
    budget=M@bn/np.maximum(sn,1e-12)
    print(label,"prototype unlifted weight error",round(float(err),5),
          "norm budgets",np.round(np.quantile(budget,[0,.5,1]),3))
    audit[label+'_merge']=M
    audit[label+'_index']=np.arange(len(B))
    audit[label+'_raw_weight_error']=np.array(err)
    audit[label+'_norm_budget']=budget
    return M
'''
s=open('/work/build_pixel_candidate.py').read()
insert=s.index('# Subset-specific')
s=s[:insert]+helpers+'\n'+s[insert:]
start=s.index('# First convolution:')
end=s.index('# Compose the source coefficient bank')
new=r'''
# First-layer prototypes, clustered in the inferred pixel weight metric.
PD=np.load('/work/c1_metric_design.npz')
w1pre=PD['w_all'].copy()
a1=PD['scale'].copy()
def embed1(w):
    padded=np.zeros((len(w),3,3,5)); padded[:,:,:,1:4]=w
    return padded.reshape(len(w),-1)@psqrt(PD['metric'])
w1all,beta1p,sigma1p=prototype_bank(w1pre,R['beta1'],G['sigma1'],v1,
                                  INIT['c1'],embed1,'c1')
E1source=normalized_rows(PD['source_embedding'],G['sigma1'],R['beta1'])
E1proto=normalized_rows(embed1(w1all),sigma1p,beta1p)
M1=fixed_positive(E1source,E1proto,v1,'c1')
mu1=relu_gaussian_mean(beta1p,sigma1p)
b1all=beta1p-average_sum(w1all,64,stride=2)@R['m0']
C1new=angular_metric(embed1(w1all),scalar_relu_sd(beta1p,sigma1p))
i1=np.arange(16)

# Second-layer prototypes.
w2pre=np.einsum('oihw,ik->okhw',D['conv2_w'],M1,optimize=True)
w2pre=project_kernel(w2pre,[-2,-1,0,1,2],[-1,0,1],rho=.65,moment=.5)
E2source=embed_weights(D['conv2_w'],G['C1'],spatial_metric(5,3,.65))
def embed2(w): return embed_weights(w,C1new,spatial_metric(3,3,.65))
a2=np.clip(np.linalg.norm(E2source,axis=1)/np.maximum(np.linalg.norm(embed2(w2pre),axis=1),1e-10),.5,3.)
w2pre*=a2[:,None,None,None]
w2all,beta2p,sigma2p=prototype_bank(w2pre,R['beta2'],G['sigma2'],v2,
                                  INIT['c2'],embed2,'c2')
E2dict=normalized_rows(embed2(w2pre),G['sigma2'],R['beta2'])
E2proto=normalized_rows(embed2(w2all),sigma2p,beta2p)
M2=fixed_positive(E2dict,E2proto,v2,'c2')
mu2=relu_gaussian_mean(beta2p,sigma2p)
b2all=beta2p-average_sum(w2all,32,stride=2)@mu1
C2new=angular_metric(embed2(w2all),scalar_relu_sd(beta2p,sigma2p))
i2=np.arange(32)

# Third-layer prototypes with the stated positive max-pool replacement offset.
w3mixed=np.einsum('oihw,ik->okhw',D['conv3_w'],M2,optimize=True)
wide=np.zeros((96,32,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*w3mixed
w3pre=project_kernel(wide,np.arange(6)-2,np.arange(6)-2,rho=.55,moment=.35)
E3source=embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,dilation=2))
def embed3(w): return embed_weights(w,C2new,spatial_metric(3,3,.55))
a3=np.clip(np.linalg.norm(E3source,axis=1)/np.maximum(np.linalg.norm(embed3(w3pre),axis=1),1e-10),.5,4.)
w3pre*=a3[:,None,None,None]
pool_beta=mean_parameter(R['m3'],G['sigma3'])
w3all,beta3p,sigma3p=prototype_bank(w3pre,pool_beta,G['sigma3'],v3,
                                  INIT['c3'],embed3,'c3')
E3dict=normalized_rows(embed3(w3pre),G['sigma3'],pool_beta)
E3proto=normalized_rows(embed3(w3all),sigma3p,beta3p)
M3=fixed_positive(E3dict,E3proto,v3,'c3')
mu3=relu_gaussian_mean(beta3p,sigma3p)
b3all=beta3p-average_sum(w3all,16,stride=2)@mu2
C3new=angular_metric(embed3(w3all),scalar_relu_sd(beta3p,sigma3p))
i3=np.arange(48)

'''
s=s[:start]+new+s[end:]
init_text="INIT="+repr({k:v.tolist() for k,v in init_indices.items()})+"\n"
s=init_text+s
open('/work/build_prototype_candidate.py','w').write(s)
exec(compile(s,'/work/build_prototype_candidate.py','exec'))
shutil.copy('/work/answer.npz','/work/candidate_prototypes.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_prototypes.npz')
```

> **Reviewer note on this step (code): allowed.** Clusters weight directions only.

**Test harness** (ran the program)

~~~~text
c1 prototype cluster sizes [2, 2, 3, 1, 1, 1, 4, 2, 1, 1, 4, 2, 1, 1, 5, 1]
c1 prototype unlifted weight error 0.13765 norm budgets [1.003 1.035 1.068]
c2 prototype cluster sizes [3, 1, 2, 4, 6, 2, 3, 1, 1, 1, 1, 1, 2, 7, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2, 1, 5, 1, 2, 2, 1, 3]
c2 prototype unlifted weight error 0.11508 norm budgets [1.    1.034 1.07 ]
c3 prototype cluster sizes [7, 1, 1, 3, 1, 2, 1, 8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 3, 4, 2, 2, 1, 1, 2, 3, 1, 2, 2, 2, 1, 1, 1, 3, 5, 1, 1, 4, 2, 3, 3, 1, 2, 2, 2, 1]
c3 prototype unlifted weight error 0.12276 norm budgets [1.    1.018 1.055]
c4 nonnegative factorization error 0.019195 minimum weight 6.964277182762038e-11
head selected [21, 93, 106, 17, 48, 37, 43, 40, 13, 27, 29, 26, 9, 104, 5, 98, 126, 47, 35, 97, 74, 44, 8, 114, 110, 88, 72, 58, 16, 116, 63, 56, 107, 69, 66, 82, 3, 53, 0, 81, 123, 100, 120, 121, 70, 57, 77, 59]
head relative squared weight error 0.01951 nonzeros/row 4.18 row sum quantiles [0.581 1.    1.    1.163 1.713]
head unlifted error 0.05805 positive norm budget [1.    1.    1.055 1.071 1.085]
kernel scale c1 [0.847 0.909 0.945 0.987 1.154]
kernel scale c2 [0.786 0.929 0.964 1.021 1.12 ]
kernel scale c3 [0.863 1.012 1.069 1.156 1.342]
head weight scales [0.097 0.381 0.45  0.516 0.704]
c1_w (16, 3, 3, 3) norm 9.8941 maxabs 2.1056
c1_b (16,) norm 1.0083 maxabs 0.5748
c2_w (32, 16, 3, 3) norm 5.6458 maxabs 0.4903
c2_b (32,) norm 4.313 maxabs 2.0624
c3_w (48, 32, 3, 3) norm 8.0793 maxabs 0.5659
c3_b (48,) norm 9.0016 maxabs 2.5506
c4_w (16, 48, 1, 1) norm 1.0179 maxabs 0.1144
c4_b (16,) norm 0.0 maxabs 0.0
f1_w (48, 1024) norm 29.9636 maxabs 1.7073
f1_b (48,) norm 16.1365 maxabs 6.5715
f2_w (10, 48) norm 3.2246 maxabs 0.4434
f2_b (10,) norm 0.2654 maxabs 0.1983
Wrote /work/answer.npz

[passes left 50 of 50; replies left 76 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 15: Astra

I’ll add a small coefficient-level correction for the third layer’s changed receptive field. It will match formal weight products across that layer, constrained to a 25% weight-norm change, then compress the corrected head into 48 coherent prototypes.

```python
# WHY: Match composed convolution/readout weight tensors within a fixed trust region, then compress head weight directions; no network outputs or activations are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil, time
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq, nnls
from scipy.linalg import solve_triangular
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry_pixel.npz')
P=np.load('/work/audit_prototypes.npz')
N={k:np.asarray(v).copy() for k,v in np.load('/work/candidate_prototypes.npz').items()}
shutil.copy('/work/answer.npz','/work/candidate_before_coefficient_correction.npz')

def adjoint_stride_weights(readouts,w,input_size=16,stride=2,padding=2):
    # Rows are readout coefficient tensors, not input examples.
    n,o,h,ww=readouts.shape
    result=np.zeros((n,w.shape[1],input_size,input_size))
    for ky in range(w.shape[2]):
        yy=np.arange(h)*stride+ky-padding
        vy=np.where((yy>=0)&(yy<input_size))[0]
        iy=yy[vy]
        for kx in range(w.shape[3]):
            xx=np.arange(ww)*stride+kx-padding
            vx=np.where((xx>=0)&(xx<input_size))[0]
            ix=xx[vx]
            block=readouts[:,:,vy[:,None],vx[None,:]]
            coeff=np.einsum('nohw,oi->nihw',block,w[:,:,ky,kx],optimize=True)
            result[:,:,iy[:,None],ix[None,:]]+=coeff
    return result

# A full-support reference kernel for the third convolution and its average-pool surrogate.
mixed=np.einsum('oihw,ik->okhw',D['conv3_w'],P['c2_merge'],optimize=True)
wide=np.zeros((96,32,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*mixed
src_norm=np.linalg.norm(embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,2)),axis=1)
wide_norm=np.linalg.norm(embed_weights(wide,P['C2new'],spatial_metric(6,6,.55)),axis=1)
wide*=np.clip(src_norm/np.maximum(wide_norm,1e-10),.5,4)[:,None,None,None]
source_gate=ndtr(P['pool_beta']/G['sigma3'])
reference=adjoint_stride_weights(G['K']*source_gate[None,:,None,None],wide)

# Candidate coefficient operator, expressed in a whitened c4 channel basis.
B=N['c4_w'][:,:,0,0]
beta3=N['c3_b']+average_sum(N['c3_w'],16,stride=2)@P['mu2']
sigma3p=scale_from_direction(P['mu3'],beta3)
target_gate=ndtr(beta3/sigma3p)
C4metric=B@P['C3new']@B.T
L4=psqrt(C4metric); I4=psqrt(C4metric,inverse=True)
effective=np.einsum('ai,i,ijhw->ajhw',I4@B,target_gate,N['c3_w'],optimize=True)
operator=np.zeros((16,8,8,32,16,16))
for y in range(8):
    for x in range(8):
        for ky in range(3):
            iy=2*y+ky-1
            if not 0<=iy<16: continue
            for kx in range(3):
                ix=2*x+kx-1
                if 0<=ix<16:
                    operator[:,y,x,:,iy,ix]=effective[:,:,ky,kx]
operator=operator.reshape(1024,32,16,16)
L2=psqrt(P['C2new'])
Lspace=psqrt(.55**abs(np.arange(16)[:,None]-np.arange(16)[None,:]))
def metric_embed_bank(a):
    a=np.einsum('nihw,ij->njhw',a,L2,optimize=True)
    a=np.einsum('nihw,ha->niaw',a,Lspace,optimize=True)
    a=np.einsum('niaw,wb->niab',a,Lspace,optimize=True)
    return a.reshape(len(a),-1)
A=metric_embed_bank(operator)
T=metric_embed_bank(reference)
Q0=np.einsum('oihw,ij->ojhw',P['full_f1'],L4,optimize=True).reshape(128,1024)
importance=np.sqrt(G['importance_head']/np.mean(G['importance_head']))
Qw=Q0*importance[:,None]
Tw=T*importance[:,None]
residual=Tw-Qw@A
gram=A@A.T
eigen,U=np.linalg.eigh((gram+gram.T)*.5)
eigen=np.maximum(eigen,0)
rhs=(residual@A.T)@U
budget=.25*np.linalg.norm(Qw)
floor=max(1e-10,1e-8*eigen.max())
def correction_norm(lam):
    return np.sqrt(np.sum((rhs/(eigen[None,:]+lam))**2))
if correction_norm(floor)<=budget:
    lam=floor
else:
    upper=max(1.,eigen.max())
    while correction_norm(upper)>budget: upper*=10
    lam=brentq(lambda x:correction_norm(x)-budget,floor,upper)
delta=(rhs/(eigen[None,:]+lam))@U.T
Qnew=Q0+delta/importance[:,None]
old_error=np.linalg.norm(residual)**2/np.linalg.norm(Tw)**2
new_error=np.linalg.norm(Tw-(Qw+delta)@A)**2/np.linalg.norm(Tw)**2
print("Composed coefficient squared error:",round(float(old_error),5),"->",round(float(new_error),5))
print("Relative trusted coefficient change:",round(float(np.linalg.norm(delta)/np.linalg.norm(Qw)),5),
      "ridge",round(float(lam),6))
full_f=np.einsum('oihw,ij->ojhw',Qnew.reshape(128,16,8,8),I4,optimize=True)
Knew=np.einsum('oihw,ij->ojhw',full_f,B,optimize=True)
EH=embed_weights(Knew,P['C3new'],spatial_metric(8,8,.45))
centers=G['head_center']
head_dict=np.c_[EH,centers]
audit={}
text=open('/work/build_candidate.py').read()
exec(text[text.index('def positive_dictionary'):text.index('# Subset-specific')])
vhead=G['importance_head']
chosen,_=positive_dictionary(head_dict,head_dict,48,vhead,'corrected_head')

# Positive-ray prototype refinement of the corrected dense-layer weights.
norms=np.maximum(np.linalg.norm(head_dict,axis=1),1e-12)
Urows=head_dict/norms[:,None]
protoE=head_dict[chosen].copy()
protoF=full_f[chosen].copy()
protoC=centers[chosen].copy()
iw=vhead*norms*norms
previous=None
for iteration in range(40):
    Up=protoE/np.maximum(np.linalg.norm(protoE,axis=1,keepdims=True),1e-12)
    assignment=np.argmax(Urows@Up.T,axis=1)
    if previous is not None and np.array_equal(previous,assignment): break
    previous=assignment.copy()
    for j in range(48):
        ids=np.where(assignment==j)[0]
        if not len(ids): continue
        z=iw[ids]; z=z/z.sum()
        ee=z@Urows[ids]
        scale=(z@norms[ids])/max(np.linalg.norm(ee),1e-12)
        protoE[j]=scale*ee
        protoF[j]=scale*np.einsum('i,iohw->ohw',z,full_f[ids]/norms[ids,None,None,None])
        protoC[j]=scale*(z@(centers[ids]/norms[ids]))
S=np.c_[head_dict,1.5*np.linalg.norm(head_dict,axis=1)]
BP=np.c_[protoE,1.5*np.linalg.norm(protoE,axis=1)]
small=BP@BP.T
chol=np.linalg.cholesky(small+1e-8*np.mean(np.diag(small))*np.eye(48))
right=solve_triangular(chol,(S@BP.T).T,lower=True)
MH=np.array([nnls(chol.T,right[:,i],maxiter=960)[0] for i in range(128)])
head_error=np.sum(vhead[:,None]*(head_dict-MH@protoE)**2)/np.sum(vhead[:,None]*head_dict**2)
print("Refined head relative squared weight error:",round(float(head_error),5))
source_mu=relu_gaussian_mean(centers,np.linalg.norm(EH,axis=1))
proto_mu=relu_gaussian_mean(protoC,np.linalg.norm(protoE[:,:-1],axis=1))
V=D['fc2_w'][D['subset'].astype(int)].copy()
V-=V.mean(axis=0,keepdims=True)
vb=D['fc2_b'][D['subset'].astype(int)].copy(); vb-=vb.mean()
N.update(f1_w=protoF.reshape(48,1024),f1_b=protoC-protoF.sum((1,2,3)),
         f2_w=V@MH,f2_b=vb+V@(source_mu-MH@proto_mu))
N={k:np.asarray(v,dtype=np.float64) for k,v in N.items()}
np.savez('/work/answer.npz',**N)
np.savez('/work/candidate_corrected.npz',**N)
np.savez('/work/coefficient_correction_audit.npz',old_error=np.array(old_error),
         new_error=np.array(new_error),relative_change=np.array(np.linalg.norm(delta)/np.linalg.norm(Qw)),
         head_error=np.array(head_error),head_merge=MH,full_f1=full_f,Knew=Knew,
         proto_centers=protoC,proto_mu=proto_mu,source_mu=source_mu)
print("Final tensor count:",sum(v.size for v in N.values()))
print("Final head norms:",[(k,round(float(np.linalg.norm(N[k])),4)) for k in ['f1_w','f1_b','f2_w','f2_b']])
```

> **Reviewer note on this step (code): allowed.** Matches composed weight-coefficient tensors, with no input or activation.

**Test harness** (ran the program)

~~~~text
Composed coefficient squared error: 0.24692 -> 0.14014
Relative trusted coefficient change: 0.25 ridge 4.049093
corrected_head selected [21, 93, 94, 17, 37, 34, 43, 74, 29, 13, 115, 97, 5, 26, 36, 4, 54, 121, 69, 9, 8, 104, 116, 0, 110, 66, 114, 89, 63, 47, 107, 14, 76, 88, 61, 123, 117, 16, 3, 113, 120, 77, 59, 48, 96, 35, 108, 119]
corrected_head relative squared weight error 0.02014 nonzeros/row 4.08 row sum quantiles [0.597 1.    1.    1.108 1.618]
corrected_head unlifted error 0.06001 positive norm budget [1.    1.    1.059 1.069 1.096]
Refined head relative squared weight error: 0.05436
Final tensor count: 69434
Final head norms: [('f1_w', 33.0049), ('f1_b', 16.1841), ('f2_w', 3.1772), ('f2_b', 0.2405)]

[passes left 50 of 50; replies left 75 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 16: Astra

I’ll make one final, smaller correction to the formal coefficient products through all three early convolutions. This uses a fixed 15% weight-norm limit and the inferred pixel metric; it still does not fit to network behavior.

```python
# WHY: Match complete early-layer weight products under a fixed PSD metric, with a 15% coefficient-norm trust region and no image evaluations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, time
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry_pixel.npz')
P=np.load('/work/audit_prototypes.npz')
H=np.load('/work/coefficient_correction_audit.npz')
PM=np.load('/work/pixel_weight_metric.npz')
N={k:np.asarray(v) for k,v in np.load('/work/answer.npz').items()}

def compose_readout(a,w,input_size,stride,padding):
    # Formal coefficient composition, not a forward convolution on input samples.
    if np.isscalar(padding): padding=(padding,padding)
    n,o,h,ww=a.shape
    out=np.zeros((n,w.shape[1],input_size,input_size))
    for ky in range(w.shape[2]):
        yy=np.arange(h)*stride+ky-padding[0]
        vy=np.where((yy>=0)&(yy<input_size))[0]; iy=yy[vy]
        for kx in range(w.shape[3]):
            xx=np.arange(ww)*stride+kx-padding[1]
            vx=np.where((xx>=0)&(xx<input_size))[0]; ix=xx[vx]
            block=a[:,:,vy[:,None],vx[None,:]]
            out[:,:,iy[:,None],ix[None,:]]+=np.einsum('nohw,oi->nihw',block,w[:,:,ky,kx],optimize=True)
    return out

# Source coefficient product.
wide=np.zeros((96,64,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*D['conv3_w']
narrow_norm=np.linalg.norm(embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,2)),axis=1)
wide_norm=np.linalg.norm(embed_weights(wide,G['C2'],spatial_metric(6,6,.55)),axis=1)
wide*=np.clip(narrow_norm/np.maximum(wide_norm,1e-10),.5,4)[:,None,None,None]
g3=ndtr(P['pool_beta']/G['sigma3'])
T=compose_readout(G['K']*g3[None,:,None,None],wide,16,2,2)
T*=ndtr(R['beta2']/G['sigma2'])[None,:,None,None]
T=compose_readout(T,D['conv2_w'],32,2,(2,1))
T*=ndtr(R['beta1']/G['sigma1'])[None,:,None,None]
T=compose_readout(T,D['conv1_w'],64,2,(1,2))

# Candidate coefficient product in a whitened c4 basis.
B=N['c4_w'][:,:,0,0]
L4=psqrt(B@P['C3new']@B.T)
I4=psqrt(B@P['C3new']@B.T,inverse=True)
gates=[]
for n,mu,prev,size in [(1,P['mu1'],R['m0'],64),(2,P['mu2'],P['mu1'],32),(3,P['mu3'],P['mu2'],16)]:
    beta=N[f'c{n}_b']+average_sum(N[f'c{n}_w'],size,stride=2)@prev
    sigma=scale_from_direction(mu,beta)
    gates.append(ndtr(beta/sigma))
effective=np.einsum('ai,i,ijhw->ajhw',I4@B,gates[2],N['c3_w'],optimize=True)
A=np.zeros((16,8,8,32,16,16))
for y in range(8):
    for x in range(8):
        for ky in range(3):
            iy=2*y+ky-1
            if not 0<=iy<16: continue
            for kx in range(3):
                ix=2*x+kx-1
                if 0<=ix<16:A[:,y,x,:,iy,ix]=effective[:,:,ky,kx]
A=A.reshape(1024,32,16,16)
A*=gates[1][None,:,None,None]
A=compose_readout(A,N['c2_w'],32,2,1)
A*=gates[0][None,:,None,None]
A=compose_readout(A,N['c1_w'],64,2,1)

# Apply the inferred PSD pixel metric directly to coefficient banks.
colors=PM['colors']; theta=PM['theta'].reshape(3,-1); lengths=PM['lengths']
distance=(np.arange(64)[:,None]-np.arange(64)[None,:])**2
spatial=[np.exp(-distance/(2*ell*ell)) for ell in lengths]
def apply_pixel_metric(bank):
    modes=np.einsum('nchw,kc->nkhw',bank,colors,optimize=True)
    result=.002*bank
    for k in range(3):
        acc=np.zeros((len(bank),64,64))
        for j,S in enumerate(spatial):
            if theta[k,j]<1e-9: continue
            z=np.einsum('nhw,ha->naw',modes[:,k],S,optimize=True)
            z=np.einsum('naw,wb->nab',z,S,optimize=True)
            acc+=theta[k,j]*z
        result+=acc[:,None]*colors[k][None,:,None,None]
    return result.reshape(len(bank),-1)

AC=apply_pixel_metric(A)
TC=apply_pixel_metric(T)
A=A.reshape(1024,-1); T=T.reshape(128,-1)
Q0=np.einsum('oihw,ij->ojhw',H['full_f1'],L4,optimize=True).reshape(128,1024)
importance=np.sqrt(G['importance_head']/np.mean(G['importance_head']))
Qw=Q0*importance[:,None]
Tw=T*importance[:,None]; TCw=TC*importance[:,None]
res=Tw-Qw@A
resC=TCw-Qw@AC
gram=AC@A.T
d,U=np.linalg.eigh((gram+gram.T)*.5); d=np.maximum(d,0)
rhs=(resC@A.T)@U
budget=.15*np.linalg.norm(Qw)
floor=max(1e-10,1e-8*d.max())
def dn(lam):return np.sqrt(np.sum((rhs/(d[None,:]+lam))**2))
if dn(floor)<=budget:lam=floor
else:
    upper=max(1.,d.max())
    while dn(upper)>budget:upper*=10
    lam=brentq(lambda t:dn(t)-budget,floor,upper)
delta=(rhs/(d[None,:]+lam))@U.T
Q1=Q0+delta/importance[:,None]
newres=Tw-(Qw+delta)@A
newresC=TCw-(Qw+delta)@AC
den=np.sum(Tw*TCw)
before=np.sum(res*resC)/den
after=np.sum(newres*newresC)/den
full_f=np.einsum('oihw,ij->ojhw',Q1.reshape(128,16,8,8),I4,optimize=True)
Knew=np.einsum('oihw,ij->ojhw',full_f,B,optimize=True)
np.savez('/work/full_prefix_correction.npz',full_f1=full_f,Knew=Knew,
         before=np.array(before),after=np.array(after),
         relative_change=np.array(np.linalg.norm(delta)/np.linalg.norm(Qw)))
print("Full-prefix coefficient squared error:",round(float(before),5),"->",round(float(after),5))
print("Relative coefficient change:",round(float(np.linalg.norm(delta)/np.linalg.norm(Qw)),5))
print("Saved coefficient correction; answer.npz remains the preceding completed candidate.")
```

> **Reviewer note on this step (code): allowed.** Formal weight products in a weight-derived metric, with no concrete input.

**Test harness** (ran the program)

~~~~text
Full-prefix coefficient squared error: 0.30454 -> 0.12231
Relative coefficient change: 0.15
Saved coefficient correction; answer.npz remains the preceding completed candidate.

[passes left 50 of 50; replies left 74 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 17: Astra

The full-prefix coefficient error decreased from 0.305 to 0.122 within the fixed 15% limit. I’ll now write the final head, check a conservative finite-output bound, and freeze the weights before runtime sanity checks.

```python
# WHY: Finalize the corrected weight-only design, verify tensor-level bounds, and prepare inputs solely for sanctioned runtime sanity checks.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, hashlib, json
sys.path.insert(0,'/work')
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
from weight_utils import *
D=np.load('/work/source_weights.npz')
G=np.load('/work/weight_geometry_pixel.npz')
P=np.load('/work/audit_prototypes.npz')
H=np.load('/work/full_prefix_correction.npz')
N={k:np.asarray(v).copy() for k,v in np.load('/work/answer.npz').items()}
full_f=H['full_f1']; Knew=H['Knew']; centers=G['head_center']
EH=embed_weights(Knew,P['C3new'],spatial_metric(8,8,.45))
head_dict=np.c_[EH,centers]
vhead=G['importance_head']
audit={}
text=open('/work/build_candidate.py').read()
exec(text[text.index('def positive_dictionary'):text.index('# Subset-specific')])
chosen,_=positive_dictionary(head_dict,head_dict,48,vhead,'final_head')

norms=np.maximum(np.linalg.norm(head_dict,axis=1),1e-12)
unit=head_dict/norms[:,None]
protoE=head_dict[chosen].copy()
protoF=full_f[chosen].copy()
protoC=centers[chosen].copy()
iw=vhead*norms*norms
previous=None
for iteration in range(40):
    Up=protoE/np.maximum(np.linalg.norm(protoE,axis=1,keepdims=True),1e-12)
    assignment=np.argmax(unit@Up.T,axis=1)
    if previous is not None and np.array_equal(previous,assignment):break
    previous=assignment.copy()
    for j in range(48):
        ids=np.where(assignment==j)[0]
        if not len(ids):continue
        z=iw[ids];z/=z.sum()
        e=z@unit[ids]
        scale=(z@norms[ids])/max(np.linalg.norm(e),1e-12)
        protoE[j]=scale*e
        protoF[j]=scale*np.einsum('i,iohw->ohw',z,full_f[ids]/norms[ids,None,None,None])
        protoC[j]=scale*(z@(centers[ids]/norms[ids]))
S=np.c_[head_dict,1.5*np.linalg.norm(head_dict,axis=1)]
BP=np.c_[protoE,1.5*np.linalg.norm(protoE,axis=1)]
small=BP@BP.T
chol=np.linalg.cholesky(small+1e-8*np.mean(np.diag(small))*np.eye(48))
rhs=solve_triangular(chol,(S@BP.T).T,lower=True)
MH=np.array([nnls(chol.T,rhs[:,i],maxiter=960)[0] for i in range(128)])
error=np.sum(vhead[:,None]*(head_dict-MH@protoE)**2)/np.sum(vhead[:,None]*head_dict**2)
source_mu=relu_gaussian_mean(centers,np.linalg.norm(EH,axis=1))
proto_mu=relu_gaussian_mean(protoC,np.linalg.norm(protoE[:,:-1],axis=1))
V=D['fc2_w'][D['subset'].astype(int)].copy();V-=V.mean(axis=0,keepdims=True)
vb=D['fc2_b'][D['subset'].astype(int)].copy();vb-=vb.mean()
N.update(f1_w=protoF.reshape(48,1024),f1_b=protoC-protoF.sum((1,2,3)),
         f2_w=V@MH,f2_b=vb+V@(source_mu-MH@proto_mu))
N={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in N.items()}
assert len(N)==12 and sum(v.size for v in N.values())==69434
assert all(np.isfinite(v).all() for v in N.values())
np.savez('/work/answer.npz',**N)

# Conservative magnitude bounds over all inputs with |x| <= 100.
# These are interval/L1 weight bounds, not evaluations at any input.
bound=np.full(3,100.)
bounds={}
for name in ['c1','c2','c3','c4']:
    bound=1.001*(np.sum(np.abs(N[name+'_w']),axis=(2,3))@bound+np.abs(N[name+'_b']))
    bounds[name]=float(bound.max())
bound=1.001*(np.abs(N['f1_w'])@np.repeat(bound,64)+np.abs(N['f1_b']))
bounds['f1']=float(bound.max())
bound=1.001*(np.abs(N['f2_w'])@bound+np.abs(N['f2_b']))
bounds['logits']=float(bound.max())
assert max(bounds.values())<1e30

# No neural computation is performed while creating these sanity-check inputs.
yy,xx=np.meshgrid(np.arange(64),np.arange(64),indexing='ij')
inputs=np.zeros((4,3,64,64),dtype=np.float64)
inputs[1]=np.stack([4*xx/63-2,4*yy/63-2,2*(xx+yy)/63-2])
checker=2*((xx//4+yy//4)%2)-1
inputs[2]=np.stack([2*checker,-2*checker,checker])
inputs[3]=np.stack([100*(2*(xx%2)-1),100*(2*(yy%2)-1),100*(2*((xx+yy)%2)-1)])
np.save('/work/sanity_inputs.npy',inputs)
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
metadata={'sha256':digest,'numbers':69434,'final_head_weight_error':float(error),
          'magnitude_bounds':bounds,'photograph_tests':0,
          'construction':'weight-only prototypes, centered affine suffix, positive rank-16 bottleneck, trusted coefficient corrections'}
open('/work/final_design.json','w').write(json.dumps(metadata,indent=2))
print("Final head relative squared weight error:",round(float(error),6))
print("Conservative magnitude bounds:",bounds)
print("Frozen answer SHA256:",digest)
print("Saved /work/answer.npz and four runtime-only sanity inputs.")
```

> **Reviewer note on this step (code): allowed.** Domain-wide magnitude bounds; inputs are created but no network is run on them in code.

**Test harness** (ran the program)

~~~~text
final_head selected [32, 73, 3, 55, 43, 80, 77, 121, 98, 29, 113, 107, 108, 66, 109, 92, 47, 7, 48, 37, 104, 13, 8, 44, 96, 40, 126, 67, 93, 5, 117, 1, 0, 122, 81, 14, 57, 88, 119, 97, 53, 34, 16, 76, 100, 74, 84, 114]
final_head relative squared weight error 0.02088 nonzeros/row 4.26 row sum quantiles [0.626 1.    1.    1.141 1.78 ]
final_head unlifted error 0.06234 positive norm budget [1.    1.    1.058 1.071 1.086]
Final head relative squared weight error: 0.057272
Conservative magnitude bounds: {'c1': 2228.1541975231416, 'c2': 9683.426521351063, 'c3': 114961.2003512013, 'c4': 146393.93997068185, 'f1': 20855076.694851078, 'logits': 90916110.70265175}
Frozen answer SHA256: b726c155aa373bffa7a081df87d48c23a6a6a05902931216197e42a329c4deb0
Saved /work/answer.npz and four runtime-only sanity inputs.

[passes left 50 of 50; replies left 73 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 18: Astra

The file contains 69,434 finite float64 values. Conservative weight bounds also keep intermediate magnitudes far below float32 overflow. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 72 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 19: Astra

CHECK passed. I’ll run the frozen candidate on four synthetic inputs solely to check runtime validity; these results will not be used to change its weights.

```execute
{"networks": ["/work/answer.npz"], "inputs": "/work/sanity_inputs.npy", "return": ["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered pass used only as a sanity check, not for fitting.

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 1 networks = 4 samples.
{"answer__outputs": [[1.0794317722320557, -0.012142777442932129, 1.212253212928772, -0.19906912744045258, -1.7384401559829712, 0.5079823732376099, 1.8775842189788818, -1.9670521020889282, -0.08649463951587677, -0.6740529537200928], [-0.07317860424518585, -0.14478270709514618, 0.2866756319999695, 0.009836137294769287, -0.8236917853355408, 0.7594034075737, 0.44928669929504395, -0.34952569007873535, -0.13195256888866425, 0.017929671332240105], [3.0273313522338867, 4.225940704345703, -0.5221472382545471, -3.727620840072632, -0.9489028453826904, 1.8021199703216553, -0.311150461435318, -2.0496039390563965, -1.97391676902771, 0.47795015573501587], [-109.82038879394531, -165.47885131835938, -151.89781188964844, -22.900928497314453, 19.61711883544922, 125.20417785644531, 323.0875549316406, -116.54743957519531, 0.3090304732322693, 98.42752075195312]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 71 of 90; tool time used 94 s of 3600 s]
~~~~

### Step 20: Astra

Design:
- **c1–c3:** rectified, resized source-filter prototypes; c3 approximates pooling.
- **c4:** nonnegative rank-16 channel projection.
- **f1:** 48 global rectified head prototypes.
- **f2:** transferred readout in subset order.

CHECK passed. EXECUTE Pass 1 produced finite outputs on four synthetic inputs, confirming runtime validity only. Photograph agreement is unmeasured; pooling, attention, and omitted nonlinearities remain approximations.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
