# Conversation: Turn a photo classifier into an attention network, case 03

| | |
|---|---|
| Task | [Turn a photo classifier into an attention network](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 1 of 50 |
| Thinking time | 18 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver inferred per-layer BN-folded input means (mu) and Gaussian scales from bias-vs-channel-summed-kernel relations, fit a parametric pixel covariance to those scale equations (R4), then propagated covariance analytically through convs/ReLUs/maxpool with Gaussian moment formulas to get per-channel ReLU slopes and collapse conv2..conv6 into one linearized 128x32 map B (rank-14 truncated). Block 0's MLP implemented conv1 (4 sites per patch, covariance-weighted rank-39 projection) with ReLU then a mean over sites projected to 14 features. Block 1 used a large-anchor LN trick plus shared-query attention (key = attn_q·B, rescaled by a moment-derived eta) for attention pooling, and its MLP held fc1 (via B) and fc2, with O/ob reading out the logits.

**Rule check (followed the rules):** All computations are weight-only decompositions, weight-derived moment analysis, or a single metered EXECUTE pass. No forward pass outside EXECUTE and no fitting to behavior were found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure first, then build a weight-only approximation. I won’t generate examples for fitting or evaluate either network outside EXECUTE.

```python
# WHY: Inspect supplied parameter tensors and weight-only spectral statistics.
import numpy as np, os
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())),
          "norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz',**{k:np.array(W[k]) for k in W})
for i in range(1,7):
    a=np.asarray(W[f'conv{i}_w'])
    s=np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
    print('conv',i,'sv',np.round(s[:16],3), 'energy16/32/64',
          [round(float(np.sum(s[:r]**2)/np.sum(s**2)),4) for r in [16,32,64]])
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and singular values are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) range (-1.2546881437301636, 1.290995717048645) mean/std (-0.00284296024370734, 0.2806196877125851) norm 10.649314899982663
conv1_b (32,) range (-0.6029583215713501, 0.5333365201950073) mean/std (-0.11422779001441086, 0.2359896215288719) norm 1.4831219988218531
conv2_w (64, 32, 5, 3) range (-0.14521121978759766, 0.16436606645584106) mean/std (-0.002100592864324148, 0.033554522354713456) norm 5.89265501423928
conv2_b (64,) range (-1.9704281091690063, 1.4344630241394043) mean/std (0.2847251807106659, 0.7019145691330168) norm 6.059716116872327
conv3_w (96, 64, 3, 3) range (-0.1814095675945282, 0.2777719497680664) mean/std (-0.0030999231897421127, 0.04081144620278904) norm 9.624497697896931
conv3_b (96,) range (-1.3407526016235352, 1.8303725719451904) mean/std (0.4339437300586724, 0.65788502659312) norm 7.721884966183825
conv4_w (96, 24, 3, 3) range (-0.20598313212394714, 0.22780770063400269) mean/std (0.0017750923516804949, 0.05858487355198977) norm 8.440093380620542
conv4_b (96,) range (-2.193466901779175, 1.8620344400405884) mean/std (-0.28637230351644877, 0.9323740814476182) norm 9.556554311139253
conv5_w (128, 96, 1, 7) range (-0.06780537962913513, 0.07350984960794449) mean/std (-0.0010648419668956406, 0.015625665825041803) norm 4.593399865209175
conv5_b (128,) range (-1.408970832824707, 2.424915075302124) mean/std (0.39076303645026655, 0.7828310844817928) norm 9.89881775558611
conv6_w (128, 128, 7, 1) range (-0.09571007639169693, 0.12907105684280396) mean/std (-0.0004217673517571172, 0.022656809409243986) norm 7.67419759703082
conv6_b (128,) range (-1.5275920629501343, 1.6979129314422607) mean/std (0.12273590376571519, 0.6276947148680262) norm 7.236040969670104
attn_q (128,) range (-0.11487576365470886, 0.1193041056394577) mean/std (0.034010226372629404, 0.04579224761898002) norm 0.6453402639764398
fc1_w (128, 128) range (-0.18590974807739258, 0.19299034774303436) mean/std (0.0025350613397435995, 0.06155209456763714) norm 7.885347390515585
fc1_b (128,) range (-0.10351794958114624, 0.13468234241008759) mean/std (0.011424449380911028, 0.057211957856940415) norm 0.6600582922603196
fc2_w (8, 128) range (-0.20815162360668182, 0.14518390595912933) mean/std (-0.010242034212712525, 0.07200897369092434) norm 2.3274784970432347
fc2_b (8,) range (-0.06087370961904526, 0.0485503263771534) mean/std (-0.009716387488879263, 0.03430843543383647) norm 0.1008554184068174
conv 1 sv [5.327 3.936 3.413 3.141 2.869 2.539 2.203 2.104 1.934 1.754 1.571 1.537
 1.385 1.288 1.215 1.054] energy16/32/64 [0.9449, 1.0, 1.0]
conv 2 sv [1.722 1.603 1.568 1.348 1.21  1.139 1.11  1.055 1.02  0.991 0.961 0.898
 0.86  0.853 0.802 0.784] energy16/32/64 [0.6162, 0.8173, 1.0]
conv 3 sv [2.146 2.019 1.963 1.933 1.835 1.726 1.658 1.602 1.531 1.526 1.496 1.427
 1.387 1.349 1.
... [572 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights have appreciable low-rank structure, but that alone does not provide an exact conversion. I’ll examine the channel maps and folded biases to guide a compact analytic approximation.

```python
# WHY: Analyze channel-summed weight maps and bias relations, without evaluating any input.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz')
K={}
for i in range(1,7):
    a=w[f'conv{i}_w'].sum(axis=(2,3))
    if i==4:
        t=np.zeros((96,96))
        for j in range(4): t[24*j:24*(j+1),24*j:24*(j+1)]=a[24*j:24*(j+1)]
        a=t
    K[i]=a
    b=w[f'conv{i}_b']
    rs=a.sum(1)
    c=-rs@b/(rs@rs)
    s=np.linalg.svd(a,compute_uv=False)
    print('layer',i,'constant bias-cancelling coefficient',round(c,4),
          'residual rms',round(float(np.std(b+rs*c)),4),
          'row norm median',round(float(np.median(np.linalg.norm(a,axis=1))),3),
          'sv',np.round(s[:12],3))
    if i>=2:
        ridge=1.
        mu=lsq_linear(np.vstack([a,ridge*np.eye(a.shape[1])]),
                      np.r_[-b,ridge*np.full(a.shape[1],max(.15,c))],
                      bounds=(.05,2.)).x
        print('  regularized positive bias relation: min/mean/max',
              np.round([mu.min(),mu.mean(),mu.max()],3))
for name in ['fc1_w','fc2_w']:
    a=w[name]
    s=np.linalg.svd(a,compute_uv=False)
    print(name,'singular values',np.round(s[:24],3))
a=w['conv1_w'].reshape(32,-1)
c=a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1))
print('conv1 most opposite cosines:',np.round(np.sort(c,axis=1)[:,0],2))
np.savez('/work/channel_maps.npz',**{f'K{i}':a for i,a in K.items()})
```

> **Reviewer note on this step (code): allowed.** Regression of biases onto channel-summed kernels uses only weights, not behavior.

**Test harness** (ran the program)

~~~~text
layer 1 constant bias-cancelling coefficient -0.2629 residual rms 0.1981 row norm median 0.953 sv [6.804 4.37  1.876]
layer 2 constant bias-cancelling coefficient 0.3079 residual rms 0.1047 row norm median 1.471 sv [6.098 4.864 4.17  3.488 3.239 2.95  2.664 2.534 2.21  2.024 1.843 1.769]
  regularized positive bias relation: min/mean/max [0.202 0.312 0.388]
layer 3 constant bias-cancelling coefficient 0.2755 residual rms 0.0841 row norm median 1.334 sv [4.871 4.315 3.796 3.679 3.497 3.21  3.023 2.58  2.543 2.29  2.262 2.202]
  regularized positive bias relation: min/mean/max [0.163 0.278 0.417]
layer 4 constant bias-cancelling coefficient 0.5537 residual rms 0.1037 row norm median 1.31 sv [3.572 3.061 2.853 2.82  2.69  2.654 2.641 2.565 2.55  2.508 2.438 2.353]
  regularized positive bias relation: min/mean/max [0.451 0.556 0.658]
layer 5 constant bias-cancelling coefficient 0.6161 residual rms 0.136 row norm median 0.65 sv [2.634 2.518 2.318 2.203 2.053 1.904 1.74  1.654 1.524 1.446 1.185 1.072]
  regularized positive bias relation: min/mean/max [0.446 0.617 0.799]
layer 6 constant bias-cancelling coefficient 0.286 residual rms 0.0692 row norm median 1.138 sv [5.253 4.87  4.522 3.829 3.609 3.387 2.786 2.282 1.842 1.775 1.58  1.508]
  regularized positive bias relation: min/mean/max [0.209 0.284 0.34 ]
fc1_w singular values [2.313 2.121 1.936 1.864 1.591 1.573 1.259 1.181 1.074 1.062 1.044 1.014
 1.005 0.979 0.966 0.952 0.949 0.936 0.923 0.918 0.915 0.88  0.865 0.852]
fc2_w singular values [1.051 1.018 0.899 0.835 0.79  0.693 0.642 0.504]
conv1 most opposite cosines: [-0.23 -0.37 -0.38 -0.24 -0.45 -0.25 -0.32 -0.27 -0.28 -0.3  -0.32 -0.38
 -0.36 -0.23 -0.28 -0.33 -0.43 -0.3  -0.3  -0.43 -0.37 -0.45 -0.34 -0.33
 -0.36 -0.3  -0.27 -0.19 -0.36 -0.3  -0.34 -0.34]

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The folded biases closely track the channel-summed kernels. I’ll use those weight relations to estimate centering constants, retain early rectifiers and most of the classification head, and contract the intervening layers analytically. This is an approximation, not an exact equivalence.

```python
# WHY: Infer centering and scale parameters solely from folded bias/kernel relations.
# These are weight-to-weight equations, not evaluations on images or activations.
import numpy as np
from scipy.optimize import lsq_linear, brentq
from scipy.special import ndtr
w=np.load('/work/source_weights.npz')
K={}
spec={1:(64,2,1,2,1),2:(32,2,2,1,1),3:(16,1,2,2,2),
      4:(8,1,1,1,1),5:(8,1,0,3,1),6:(8,1,3,0,1)}
for i in range(1,7):
    a=w[f'conv{i}_w'].copy()
    N,s,ph,pw,d=spec[i]
    kh,kw=a.shape[2:]
    No=(N+2*ph-d*(kh-1)-1)//s+1
    for y in range(kh):
        fy=np.mean((np.arange(No)*s-ph+y*d>=0)&(np.arange(No)*s-ph+y*d<N))
        for x in range(kw):
            fx=np.mean((np.arange(No)*s-pw+x*d>=0)&(np.arange(No)*s-pw+x*d<N))
            a[:,:,y,x]*=fy*fx
    a=a.sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4): t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t
    K[i]=a
mu={}
a=K[1]
mu[0]=np.linalg.lstsq(np.vstack([a,.25*np.eye(3)]),
                    np.r_[-w['conv1_b'],np.full(3,-.25*.25)],rcond=None)[0]
for i in range(2,7):
    a=K[i]; b=w[f'conv{i}_b']; rs=a.sum(1)
    c=max(.05,-rs@b/(rs@rs))
    # A fixed ridge stabilizes the underdetermined normalization inversion.
    mu[i-1]=lsq_linear(np.vstack([a,np.eye(a.shape[1])]),
                       np.r_[-b,np.full(a.shape[1],c)],
                       bounds=(.025,2.)).x
def normal_relu_mean(m,s):
    t=m/s
    return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+m*ndtr(t)
def inv_scale(m,target):
    target=max(target,max(m,0)+.001)
    return brentq(lambda s: normal_relu_mean(m,s)-target,1e-8,20)
m={}; sig={}
for i in range(1,6):
    m[i]=K[i]@mu[i-1]+w[f'conv{i}_b']
    if i==4: m[i]+=mu[3]
    if i!=3:
        sig[i]=np.array([inv_scale(a,b) for a,b in zip(m[i],mu[i])])
    print(i,'mean constants',np.round([mu[i-1].min(),mu[i-1].mean(),mu[i-1].max()],4),
          'affine bias residual',np.round([m[i].min(),m[i].mean(),m[i].max()],4))
    if i!=3: print('  inferred Gaussian scales',np.round([sig[i].min(),sig[i].mean(),sig[i].max()],4))
print('RGB centering direction:',mu[0])
print('residual-stage incompatible means:',np.sum(mu[4]<np.maximum(m[4],0)))
np.savez('/work/normalization.npz',
         **{f'K{i}':v for i,v in K.items()},
         **{f'mu{i}':v for i,v in mu.items()},
         **{f'm{i}':v for i,v in m.items()},
         **{f'sig{i}':v for i,v in sig.items()})
```

> **Reviewer note on this step (code): allowed.** Centering constants and scales are solved from bias/kernel relations; no input or activation is evaluated.

**Test harness** (ran the program)

~~~~text
1 mean constants [-0.4828 -0.2891 -0.1139] affine bias residual [-0.2091 -0.0613  0.0715]
  inferred Gaussian scales [0.6797 0.8937 1.0979]
2 mean constants [0.2161 0.3274 0.4001] affine bias residual [-0.1313 -0.0303  0.0648]
  inferred Gaussian scales [0.6183 0.8682 1.1393]
3 mean constants [0.2348 0.3318 0.4436] affine bias residual [-0.1462 -0.018   0.0545]
4 mean constants [0.5442 0.6555 0.7784] affine bias residual [0.4954 0.6193 0.769 ]
  inferred Gaussian scales [0.3008 1.0327 1.4262]
5 mean constants [0.676  0.7986 0.9148] affine bias residual [-0.1811 -0.0326  0.0984]
  inferred Gaussian scales [0.7305 0.9506 1.2225]
RGB centering direction: [-0.1139235  -0.27044524 -0.48283926]
residual-stage incompatible means: 1

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

I’ll use closed-form Gaussian moment formulas to estimate contraction slopes and offsets from the weights. These calculations use no image inputs and will not measure agreement on photographs.

```python
# WHY: Build weight-only covariance algebra and infer an input covariance from
# folded-normalization scale equations. No network is evaluated on any input.
import numpy as np
from scipy.optimize import nnls
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.optimize import brentq

def relu_mean(m,s):
    z=m/s
    return s*np.exp(-z*z/2)/np.sqrt(2*np.pi)+m*ndtr(z)

def infer_scale(m,target,shift=0.,scale=1.):
    target=max(float(target),max(float(m),0.)+.001)
    return brentq(lambda s: relu_mean(m+shift*s,scale*s)-target,1e-9,100.)

def spectral_kernel(w,N,stride=1,pad=None,dilation=1,border=False):
    co,ci,kh,kw=w.shape
    if pad is None: pad=(dilation*(kh-1)//2,dilation*(kw-1)//2)
    ph,pw=pad
    t=np.zeros((co,ci,N,N))
    No=(N+2*ph-dilation*(kh-1)-1)//stride+1
    for y in range(kh):
        fy=np.mean((np.arange(No)*stride-ph+y*dilation>=0)&
                   (np.arange(No)*stride-ph+y*dilation<N)) if border else 1.
        for x in range(kw):
            fx=np.mean((np.arange(No)*stride-pw+x*dilation>=0)&
                       (np.arange(No)*stride-pw+x*dilation<N)) if border else 1.
            t[:,:,(dilation*y-ph)%N,(dilation*x-pw)%N]+=w[:,:,y,x]*np.sqrt(fy*fx)
    return np.fft.fft2(t).conj().transpose(2,3,0,1)

def conv_cov(C,w,stride=1,pad=None,dilation=1,border=False):
    N=C.shape[-1]
    H=spectral_kernel(w,N,stride,pad,dilation,border)
    S=np.fft.fft2(C).transpose(2,3,0,1)
    T=(H@S)@H.swapaxes(-1,-2).conj()
    if stride>1:
        n=N//stride
        T=T.reshape(stride,n,stride,n,w.shape[0],w.shape[0]).sum((0,2))/stride**2
    return np.fft.ifft2(T.transpose(2,3,0,1)).real

def std0(C):
    return np.sqrt(np.maximum(np.diag(C[:,:,0,0]),1e-14))

def rescale_cov(C,s):
    q=s/std0(C)
    return C*q[:,None,None,None]*q[None,:,None,None]

def relu_cov(C,m,terms=20):
    s=std0(C); z=m/s
    rho=np.clip(C/s[:,None,None,None]/s[None,:,None,None],-1,1)
    phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    first=s*ndtr(z)
    out=rho*first[:,None,None,None]*first[None,:,None,None]
    power=rho.copy()
    for n in range(2,terms+1):
        power*=rho
        a=s*phi*eval_hermitenorm(n-2,-z)*np.exp(-.5*gammaln(n+1))
        out+=power*a[:,None,None,None]*a[None,:,None,None]
    mean=relu_mean(m,s)
    var=(s*s+m*m)*ndtr(z)+m*s*phi-mean*mean
    for j in range(len(s)): out[j,j,0,0]=max(var[j],0.)
    return out,mean,ndtr(z)

def full_conv4(w):
    t=np.zeros((96,96,3,3))
    for g in range(4):
        t[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return t
'''
Path('/work/weight_math.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from weight_math import spectral_kernel

w=np.load('/work/source_weights.npz')
n=np.load('/work/normalization.npz')
N=64
f=np.fft.fftfreq(N)
heat=2*(np.sin(np.pi*f)[:,None]**2+np.sin(np.pi*f)[None,:]**2)
lengths=np.array([0.,.5,1.,2.,4.,8.,16.,32.])
dirs=np.array([[1,1,1],[1,0,0],[0,1,0],[0,0,1],[1,-1,0],[1,1,-2]],float)
dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
H=spectral_kernel(w['conv1_w'],N,stride=2,pad=(1,2),border=True)
basis=[]; cols=[]; desc=[]
for j,d in enumerate(dirs):
    hd=H@d
    power=(hd.real**2+hd.imag**2)
    for L in lengths:
        spec=np.exp(-L*L*heat)
        spec/=spec.mean()
        cols.append(np.mean(power*spec[:,:,None],axis=(0,1)))
        basis.append(np.outer(d,d)[:,:,None,None]*spec)
        desc.append((j,L))
M=np.array(cols).T
target=n['sig1']**2
# A fixed small Tikhonov penalty picks a stable nonnegative PSD covariance.
coef=nnls(np.vstack([M,.025*np.eye(M.shape[1])]),
          np.r_[target,np.zeros(M.shape[1])],maxiter=10000)[0]
S=sum(c*b for c,b in zip(coef,basis))
C=np.fft.ifft2(S).real
print('scale-equation relative residual:',np.linalg.norm(M@coef-target)/np.linalg.norm(target))
print('inferred pixel covariance:\n',np.round(C[:,:,0,0],4))
print('nonzero spectral coefficients:',[(desc[i],round(float(c),4)) for i,c in enumerate(coef) if c>.01])
np.savez('/work/input_covariance.npz',C=C,coef=coef,lengths=lengths,dirs=dirs)
```

> **Reviewer note on this step (code): allowed.** The NNLS target comes from weights; no network behavior or examples are involved.

**Test harness** (ran the program)

~~~~text
scale-equation relative residual: 0.18058700153699755
inferred pixel covariance:
 [[1.0703 1.014  0.9785]
 [1.014  1.014  0.9785]
 [0.9785 0.9785 1.1532]]
nonzero spectral coefficients: [((0, np.float64(1.0)), 0.0374), ((0, np.float64(2.0)), 0.4367), ((0, np.float64(8.0)), 1.1757), ((0, np.float64(16.0)), 0.8123), ((0, np.float64(32.0)), 0.5443), ((1, np.float64(32.0)), 0.0563), ((3, np.float64(1.0)), 0.026), ((3, np.float64(2.0)), 0.0777), ((5, np.float64(32.0)), 0.071)]

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

The inferred covariance is positive semidefinite and strongly favors shared RGB structure. I’ll now calculate the intervening channel contraction and its scale, using fixed moment approximations for the rectifiers and max-pool.

```python
# WHY: Contract kernels using analytic covariance and rectifier formulas.
# All quantities come from weights and weight-derived normalization relations;
# no specific input or hidden activation is computed.
import numpy as np, sys, time
sys.path.insert(0,'/work')
from weight_math import *
w=np.load('/work/source_weights.npz')
n=np.load('/work/normalization.npz')
C=np.load('/work/input_covariance.npz')['C']
saved={}
slopes={}
for i in [1,2]:
    C=conv_cov(C,w[f'conv{i}_w'],stride=2,pad=((1,2) if i==1 else (2,1)),border=True)
    print('conv',i,'predicted scale mean',std0(C).mean())
    C=rescale_cov(C,n[f'sig{i}'])
    C,mean,slopes[i]=relu_cov(C,n[f'm{i}'])
    saved[f'C{i}']=C
    print('  rectifier slope range',np.round([slopes[i].min(),slopes[i].mean(),slopes[i].max()],3))
C=conv_cov(C,w['conv3_w'],pad=(2,2),dilation=2,border=True)
s=std0(C)
# Average within-pool pair correlation, used in a fixed moment-matched
# approximation of the maximum of four correlated Gaussian variables.
offsets=[(0,0),(0,1),(1,0),(1,1)]
rho=np.zeros(96)
for a in offsets:
    for b in offsets:
        if a!=b:
            rho+=np.array([C[j,j,(a[0]-b[0])%16,(a[1]-b[1])%16] for j in range(96)])/(12*s*s)
rho=np.clip(rho,0.,.995)
max_mean=1.029375373003964
max_var=.491715236874741
shift=np.sqrt(1-rho)*max_mean
scale=np.sqrt(rho+(1-rho)*max_var)
sig3=np.array([infer_scale(m,t,a,b) for m,t,a,b in zip(n['m3'],n['mu3'],shift,scale)])
C=rescale_cov(C,sig3)
av=np.zeros((96,96,2,2))
for j in range(96): av[j,j]=.25
C=conv_cov(C,av,stride=2,pad=(0,0))
C=rescale_cov(C,sig3*scale)
C,mean,slopes[3]=relu_cov(C,n['m3']+shift*sig3)
saved['C3']=C
print('pool correlation/scale/slope means',rho.mean(),sig3.mean(),slopes[3].mean())
a=full_conv4(w['conv4_w'])
# Border attenuation applies to the branch, not to the residual identity.
H=spectral_kernel(a,8,pad=(1,1),border=True)
H+=np.eye(96)[None,None,:,:]
S=np.fft.fft2(C).transpose(2,3,0,1)
C=np.fft.ifft2(((H@S)@H.swapaxes(-1,-2).conj()).transpose(2,3,0,1)).real
print('conv4 residual predicted scale mean',std0(C).mean())
C=rescale_cov(C,n['sig4'])
C,mean,slopes[4]=relu_cov(C,n['m4'])
saved['C4']=C
for i in [5,6]:
    C=conv_cov(C,w[f'conv{i}_w'],pad=((0,3) if i==5 else (3,0)),border=True)
    print('conv',i,'predicted scale mean/range',std0(C).mean(),std0(C).min(),std0(C).max())
    if i==5:
        C=rescale_cov(C,n['sig5'])
        m=n['m5']
    else:
        m=n['K6']@n['mu5']+w['conv6_b']
    C,mean,slopes[i]=relu_cov(C,m)
    saved[f'C{i}']=C
    saved[f'mean{i}']=mean
    print('  post mean / slope',mean.mean(),slopes[i].mean())
B=np.eye(32)
for i in range(2,7):
    A=n[f'K{i}'].copy()
    if i==4: A+=np.eye(96)
    B=(slopes[i][:,None]*A)@B
sv=np.linalg.svd(B,compute_uv=False)
print('contracted 128x32 map singular values',np.round(sv,4))
print('attention direction in early feature coordinates:',np.round(w['attn_q']@B,4))
np.savez('/work/moment_contraction.npz',B=B,**saved,
         **{f'slope{i}':v for i,v in slopes.items()},sig3=sig3,poolrho=rho)
```

> **Reviewer note on this step (code): allowed.** Analytic moment propagation of a weight-inferred covariance; no specific input is run.

**Test harness** (ran the program)

~~~~text
conv 1 predicted scale mean 0.8957847160521947
  rectifier slope range [0.417 0.473 0.536]
conv 2 predicted scale mean 0.8351146206808686
  rectifier slope range [0.446 0.487 0.533]
pool correlation/scale/slope means 0.6870681907289549 0.9328052531522704 0.7253398118986811
conv4 residual predicted scale mean 1.2277930589444104
conv 5 predicted scale mean/range 0.7323234366916098 0.37251400930962575 1.354422449274071
  post mean / slope 0.3638234131420253 0.4882893674266323
conv 6 predicted scale mean/range 0.9152625933714181 0.6552765280217512 1.272977983227378
  post mean / slope 0.3617290547477673 0.4965144804448163
contracted 128x32 map singular values [9.2052e+00 4.9710e+00 3.1927e+00 2.1789e+00 1.7411e+00 9.9450e-01
 9.4060e-01 7.3820e-01 6.8130e-01 3.4660e-01 3.1760e-01 1.5800e-01
 1.2210e-01 1.0680e-01 8.1200e-02 5.1700e-02 3.8500e-02 3.1100e-02
 2.8400e-02 1.7800e-02 1.5100e-02 1.2800e-02 1.1300e-02 9.6000e-03
 8.4000e-03 6.1000e-03 5.6000e-03 5.0000e-03 4.0000e-03 2.9000e-03
 2.4000e-03 2.1000e-03]
attention direction in early feature coordinates: [-0.3166 -0.0481 -0.1325 -0.0872 -0.0124 -0.1291  0.8899  0.0542  0.0196
 -0.1602  0.6105 -0.1811  0.0492 -0.2873  1.3813 -0.1106  0.2663  0.2966
 -0.2277  0.3212 -0.1041 -0.0242  0.0158 -0.0906  0.6893  0.003  -0.1337
  0.5687 -0.359   0.4407  0.7533  0.2226]

[passes left 50 of 50; replies left 85 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 6: Astra

The contracted map is nearly rank 14. That leaves room for 39 patch coordinates, 14 contracted features, and 8 output coordinates. I’ll preserve the full final head and use shared-query attention to pool the contracted features.

```python
# WHY: Form low-rank patch and channel maps by weight/covariance decompositions,
# then write the specified two-block architecture. No behavioral fitting is used.
import numpy as np, sys
from scipy.linalg import helmert
sys.path.insert(0,'/work')
from weight_math import *
w=np.load('/work/source_weights.npz')
n=np.load('/work/normalization.npz')
mom=np.load('/work/moment_contraction.npz')
Cin=np.load('/work/input_covariance.npz')['C']
B=mom['B']
U,s,Vt=np.linalg.svd(B,full_matrices=False)
r=14
Br=U[:,:r]*s[:r]
V=Vt[:r].T
print('channel-map retained squared norm',np.sum(s[:r]**2)/np.sum(s**2))

sites=[(2,2),(2,5),(5,2),(5,5)]
A=np.zeros((128,3,8,8))
for k,(y,x) in enumerate(sites):
    A[32*k:32*(k+1),:,y-1:y+2,x-2:x+3]=w['conv1_w']
A=A.reshape(128,192)
ch,yy,xx=np.indices((3,8,8)).reshape(3,-1)
Cp=Cin[ch[:,None],ch[None,:],(yy[:,None]-yy[None,:])%64,(xx[:,None]-xx[None,:])%64]
ev,Q=np.linalg.eigh((Cp+Cp.T)/2)
Cs=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
importance=np.linalg.norm(B,axis=0)
importance=np.sqrt(.1+.9*(importance/np.mean(importance))**2)
rw=np.tile(importance,4)
Ua,sa,Va=np.linalg.svd((A*rw[:,None])@Cs,full_matrices=False)
nr=39
Ap=((Ua[:,:nr]@Ua[:,:nr].T)@(A*rw[:,None]))/rw[:,None]
Ul,sl,R=np.linalg.svd(Ap,full_matrices=False)
R=R[:nr]
L=Ap@R.T
print('weighted patch-map retained variance',np.sum(sa[:nr]**2)/np.sum(sa**2))
print('patch-map Euclidean residual',np.linalg.norm(Ap-A)/np.linalg.norm(A))

m1=w['conv1_w'].sum((2,3))@n['mu0']+w['conv1_b']
mh=np.tile(m1,4)
origvar=np.diag(A@Cp@A.T)
projvar=np.diag(Ap@Cp@Ap.T)
sp=np.tile(n['sig1'],4)*np.sqrt(np.maximum(projvar,1e-14)/np.maximum(origvar,1e-14))
Ch=conv_cov(Cin,Ap.reshape(128,3,8,8),stride=8,pad=(0,0))
Ch=rescale_cov(Ch,sp)
Ch,mean_h,_=relu_cov(Ch,mh)
Cphi=Ch.reshape(4,32,4,32,8,8).mean((0,2))
Dphi=Cphi[:,:,0,0]-Cphi.mean((2,3))
Dphi=(Dphi+Dphi.T)/2
C6=mom['C6']
D6=C6[:,:,0,0]-C6.mean((2,3))
D6=(D6+D6.T)/2
q=w['attn_q']
Bt=Br@V.T
direction=Bt.T@q
actual_var=max(float(q@D6@q),0.)
proxy_var=max(float(direction@Dphi@direction),1e-14)
eta=np.sqrt(actual_var/proxy_var)
true_shift=D6@q
proxy_shift=eta*Bt@Dphi@direction
head_mean=mom['mean6']+true_shift-proxy_shift
print('attention score variances true-model/proxy-model',actual_var,proxy_var,'scale',eta)
print('attention correction norms',np.linalg.norm(true_shift),np.linalg.norm(proxy_shift))
print('head centering range/mean',head_mean.min(),head_mean.mean(),head_mean.max())

# Data coordinates are zero-sum and avoid the two large anchor coordinates.
H=helmert(62,full=False).T
Qraw=np.zeros((64,nr)); Qraw[:62]=H[:,:nr]
Qfeat=np.zeros((64,r)); Qfeat[:62]=H[:,nr:nr+r]
Qout=np.zeros((64,8)); Qout[:62]=H[:,nr+r:nr+r+8]
anchor=np.zeros(64); anchor[62:]=[1/np.sqrt(2),-1/np.sqrt(2)]
anchor_norm=1e6
gain=1024.
d={}
d['E']=Qraw@R
mu_patch=np.repeat(n['mu0'],64)
d['P']=np.tile(anchor_norm*anchor-Qraw@(R@mu_patch),(64,1))
for b in range(2):
    p=f'b{b}_'
    for name in ['g1','g2']: d[p+name]=np.full(64,anchor_norm/8)
    for name in ['be1','be2','bo','b2']: d[p+name]=np.zeros(64)
    for name in ['Wq','Wk','Wv','Wo']: d[p+name]=np.zeros((64,64))
    d[p+'W1']=np.zeros((128,64))
    d[p+'b1']=np.zeros(128)
    d[p+'W2']=np.zeros((64,128))
d['b0_W1']=L@Qraw.T
d['b0_b1']=mh
Z=np.tile(V.T,(1,4))/4
d['b0_W2']=Qfeat@Z
d['b0_b2']=-Qfeat@(Z@mean_h)
for h in range(4):
    d['b1_Wq'][16*h]=4*anchor/anchor_norm
    d['b1_Wk'][16*h]=eta*(q@Br)@Qfeat.T
for j in range(r):
    h=j%4; slot=j//4
    row=16*h+slot
    d['b1_Wv'][row]=Qfeat[:,j]
    d['b1_Wo'][:,row]=gain*Qfeat[:,j]
d['b1_W1']=(w['fc1_w']@Br)@Qfeat.T/(gain+1)
d['b1_b1']=w['fc1_w']@head_mean+w['fc1_b']
d['b1_W2']=Qout@w['fc2_w']
d['O']=Qout.T
d['ob']=w['fc2_b'].copy()
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in d.items()})
np.savez('/work/compiler_details.npz',A=A,Ap=Ap,R=R,L=L,Br=Br,V=V,
         Qraw=Qraw,Qfeat=Qfeat,Qout=Qout,head_mean=head_mean,
         mean_h=mean_h,eta=eta,anchor_norm=anchor_norm,gain=gain)
print('written arrays / numbers / finite:',len(d),sum(v.size for v in d.values()),
      all(np.isfinite(v).all() for v in d.values()))
```

> **Reviewer note on this step (code): allowed.** Weights are built from decompositions and weight-derived moments, without fitting to behavior.

**Test harness** (ran the program)

~~~~text
channel-map retained squared norm 0.9998955217316743
weighted patch-map retained variance 0.9965544649031842
patch-map Euclidean residual 0.5127309287240506
attention score variances true-model/proxy-model 0.757448166448806 0.23460188572854496 scale 1.7968453910314932
attention correction norms 1.330923931031102 1.5170350129642753
head centering range/mean 0.16481931164436528 0.43273456874043886 0.7918248027747146
written arrays / numbers / finite: 30 83464 True

[passes left 50 of 50; replies left 84 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 7: Astra

The file contains all 83,464 required values. The decompositions retain 99.99% of the contracted map’s squared norm and 99.66% of the covariance-weighted patch-map variance; those are algebraic measures, not prediction-agreement results.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 8: Astra

I’ll prepare four synthetic numerical probes, including a domain-boundary input. I’ll use them only to check finite evaluation, not to fit or select weights.

```python
# WHY: Write deterministic numerical test inputs for EXECUTE only.
# This code does not run either network.
import numpy as np
yy,xx=np.indices((64,64))
x=np.zeros((4,3,64,64),dtype=np.float32)
x[1]=np.array([-.2,-.3,-.4],dtype=np.float32)[:,None,None]
for c in range(3):
    x[2,c]=.8*np.sin(2*np.pi*(xx+c*3)/64)+.4*np.cos(2*np.pi*(yy-c*2)/32)
    x[3,c]=100*np.where((xx+yy+c)%2==0,1.,-1.)
np.save('/work/numerical_probes.npy',x)
print('saved',x.shape,'range',float(x.min()),float(x.max()))
```

> **Reviewer note on this step (code): allowed.** This code only creates probe inputs.

**Test harness** (ran the program)

~~~~text
saved (4, 3, 64, 64) range -100.0 100.0

[passes left 50 of 50; replies left 82 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 9: Astra

I’ll run the submitted candidate on those four probes. This checks numerical execution only; it cannot establish photograph agreement.

```execute
{"networks": ["/work/answer.npz"], "inputs": "/work/numerical_probes.npy", "return": ["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass, and its results were not used to fit anything.

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 1 networks = 4 samples.
{"answer__outputs": [[-2.6023571491241455, -0.2022625207901001, 3.854780912399292, 0.5547828078269958, -3.596203327178955, -3.5597546100616455, 2.210296392440796, -1.9957263469696045], [-3.0172131061553955, 0.6263564825057983, 3.4139163494110107, 0.024278562515974045, -3.580648899078369, -3.4086201190948486, 2.6850717067718506, -2.381207227706909], [-2.2214882373809814, -1.050775170326233, 3.787550687789917, 0.9159602522850037, -3.6171975135803223, -3.369849443435669, 2.1622273921966553, -1.6730315685272217], [388.2030944824219, -855.2174072265625, -852.3475952148438, -467.1387939453125, 414.6372985839844, 440.06170654296875, -862.28759765625, 448.0525207519531]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 81 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 10: Astra

Created a weight-only, low-rank approximation retaining early rectifiers and the full classification head. CHECK passed; EXECUTE pass 1 returned finite logits on four synthetic probes. Photograph agreement remains unmeasured, so meeting the gate is uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
