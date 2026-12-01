# Conversation: Adapt a breed classifier to a changed camera (plus sensor noise), case 08

| | |
|---|---|
| Task | [Adapt a breed classifier to a changed camera](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 0 of 50 |
| Thinking time | 20 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver estimated a pixel mean from the conv1 biases and an image covariance prior by NNLS from conv1 Gram matrices, assuming the folded batch normalisation gives unit-variance pre-activations. It linearised the camera (gain·mix, per-channel slopes of the gamma response, curvature residual and sensor-noise variance by quadrature) and built a Wiener/MMSE inverse K0 = K·Sxy·Sy⁻¹ over the 3×3×5 conv1 window, with border reflection versus zero padding taken into account. It then applied a regularised Gram 'transport' correction and per-filter rescaling to restore output covariance, re-derived conv1_b from the means and left the other 15 arrays unchanged.

**Rule check (followed the rules):** All blocks compute on weights, camera parameters and analytic covariance priors; no network runs on a concrete input and no EXECUTE results are used. The linear-MMSE first-layer inverse is an objective computed from weights and the camera specification, not from examples.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the camera parameters and weight statistics, then design an analytic correction without fitting to network outputs or images.

```python
# WHY: Inspect supplied camera parameters and weight-only statistics to design an analytic camera compensation.
import numpy as np
import os
print("W keys:", list(W.keys()))
for k in ["cam_mix","cam_gain","cam_gamma","cam_blur","cam_noise"]:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean",float(a.mean()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
```


I’ll inspect the camera parameters and weight statistics to design an analytic correction, without fitting to images or network outputs.

```python
# WHY: Inspect camera parameters and weight-only statistics for analytic camera compensation.
import numpy as np
print("W keys:", list(W.keys()))
for k in ["cam_mix","cam_gain","cam_gamma","cam_blur","cam_noise"]:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()),float(a.max())),
              "mean",float(a.mean()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Both blocks only print weight and camera statistics, and the harness did not run them.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the camera parameters and weight statistics for an analytic correction. No network will be run.

```python
# WHY: Inspect supplied camera parameters and weight-only statistics.
import numpy as np
print("W keys:", list(W.keys()))
for k in ["cam_mix","cam_gain","cam_gamma","cam_blur","cam_noise"]:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()),float(a.max())),
              "mean",float(a.mean()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics; no network is run.

**Test harness** (ran the program)

~~~~text
W keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'cam_mix', 'cam_gain', 'cam_gamma', 'cam_blur', 'cam_noise']
cam_mix [[0.53320312 0.08984375 0.07617188]
 [0.05957031 0.66503906 0.08203125]
 [0.1484375  0.16992188 0.68164062]]
cam_gain [0.80859375]
cam_gamma [0.50390625 0.6171875  0.48046875]
cam_blur [6.57732280e-06 3.38458575e-04 7.25501392e-03 6.47809543e-02
 2.40953255e-01 3.73331483e-01 2.40953255e-01 6.47809543e-02
 7.25501392e-03 3.38458575e-04 6.57732280e-06]
cam_noise [0.01342773 0.02172852]
conv1_w (32, 3, 3, 5) range (-0.81591796875, 0.8505859375) mean -0.0030050442450576358 rms 0.24028437156381416
conv1_b (32,) range (-0.47900390625, 0.4560546875) mean -0.03692054748535156 rms 0.2722202508219741
conv2_w (64, 32, 5, 3) range (-0.14990234375, 0.174560546875) mean -0.002707514970097691 rms 0.031328823590943376
conv2_b (64,) range (-2.173828125, 1.94921875) mean 0.39252209663391113 rms 0.9622614604553643
conv3_w (96, 64, 3, 3) range (-0.1744384765625, 0.22705078125) mean -0.003906749529522602 rms 0.04339196801764342
conv3_b (96,) range (-1.3193359375, 1.7236328125) mean 0.5438539981842041 rms 0.8555188471177103
conv4_w (96, 24, 3, 3) range (-0.2265625, 0.272216796875) mean 0.0013747689584385097 rms 0.06462923512706083
conv4_b (96,) range (-1.8701171875, 1.6630859375) mean -0.29359904925028485 rms 0.9042168797383817
conv5_w (128, 96, 1, 7) range (-0.08154296875, 0.1075439453125) mean -0.0007137426970681796 rms 0.018059539510377334
conv5_b (128,) range (-1.58984375, 2.1015625) mean 0.22362814843654633 rms 0.8515412757204336
conv6_w (128, 128, 7, 1) range (-0.1134033203125, 0.1478271484375) mean -0.0004906862959614955 rms 0.024100703927733343
conv6_b (128,) range (-1.6376953125, 2.509765625) mean 0.16829180717468262 rms 0.8176905046054476
attn_q (128,) range (-0.2440185546875, 0.1527099609375) mean 0.05037936568260193 rms 0.07506717406145813
fc1_w (128, 128) range (-0.2252197265625, 0.1920166015625) mean 0.0021178722599870525 rms 0.06525511267270508
fc1_b (128,) range (-0.10601806640625, 0.139404296875) mean 0.014342576265335083 rms 0.06050752943255857
fc2_w (12, 128) range (-0.2420654296875, 0.1495361328125) mean -0.014392052039814493 rms 0.07651314450720385
fc2_b (12,) range (-0.0870361328125, 0.10736083984375) mean 0.010491708914438883 rms 0.05586527246933042

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll examine the first-layer filters’ spatial and colour structure. The folded-normalisation weights may also provide a rough brightness estimate; that estimate would be uncertain, not measured image data.

```python
# WHY: Weight-only analysis of first-layer DC response, spatial moments, and folded-normalisation structure.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"]; b=D["conv1_b"]
s=K.sum(axis=(2,3))
np.set_printoptions(precision=5,suppress=True)
print("Channel sums per first-layer filter:\n",s)
print("Biases:",b)
for ridge in [0., .1, 1.]:
    A=np.column_stack([s,np.ones(32)])
    penalty=np.diag([ridge,ridge,ridge,0.])
    v=np.linalg.solve(A.T@A+penalty,A.T@(-b))
    residual=A@v+b
    print("ridge",ridge,"estimated standardized mean, negative common beta:",v,
          "residual RMS",np.sqrt(np.mean(residual**2)))
print("DC singular values:",np.linalg.svd(s,compute_uv=False))
print("Color Gram matrix:",np.einsum("ochw,odhw->cd",K,K))
print("Average spatial weight power:\n",np.mean(K*K,axis=(0,1)))
print("Camera singular values:",np.linalg.svd(D["cam_gain"][0]*D["cam_mix"],compute_uv=False))
print("Blur variance:",np.sum(D["cam_blur"]*np.arange(-5,6)**2))
for ax in [2,3]:
    print("neighbor correlation, axis",ax,
          np.sum(np.take(K,range(K.shape[ax]-1),axis=ax)*np.take(K,range(1,K.shape[ax]),axis=ax))/np.sum(K*K))
```

> **Reviewer note on this step (code): allowed.** Least squares relates conv1 channel sums to conv1 biases, so it uses weights only.

**Test harness** (ran the program)

~~~~text
Channel sums per first-layer filter:
 [[-1.40576  1.08078  0.2451 ]
 [-1.8284   2.67383 -0.46031]
 [ 0.23507 -1.32606  0.28334]
 [ 2.72424 -2.46054 -0.17206]
 [-0.17126  0.06512 -0.07071]
 [ 0.06236 -0.17923  0.02133]
 [-0.5172   0.19717 -0.45838]
 [ 1.07632 -0.34589  0.18622]
 [ 0.02073  1.40655 -1.90125]
 [-1.47557 -0.13882  1.31573]
 [-0.32263  1.75491 -0.47696]
 [ 1.55222 -3.42194  1.85292]
 [ 0.43406  0.7948  -0.40305]
 [-1.04337 -0.92041  1.30838]
 [-0.36786 -1.51566  1.44917]
 [-1.30668 -0.16491  0.90946]
 [-0.70656  0.46921  0.94753]
 [ 0.71416  0.15463 -0.33873]
 [-1.10785  0.95528  0.17081]
 [-0.3873   0.12854 -0.40668]
 [-0.02911  0.01779  0.08465]
 [-0.40441  0.63331 -0.67022]
 [-0.06198  0.14411 -0.53149]
 [-0.98901 -0.26511  1.44983]
 [-2.04919  2.69404 -0.21478]
 [ 1.05468 -0.75903  0.0605 ]
 [-0.13999 -0.00332 -0.65959]
 [ 0.61685 -1.41622  0.29537]
 [-0.15149 -0.01495 -0.09603]
 [-0.08912 -0.19779 -0.58337]
 [ 0.85257 -1.15283 -0.45905]
 [-0.44305  0.33414 -0.57195]]
Biases: [ 0.17871  0.34058 -0.19885 -0.396   -0.09888 -0.16492 -0.2854  -0.08008
 -0.479    0.36353  0.15271  0.1131  -0.0816   0.24084  0.19507  0.26147
  0.45605 -0.0921   0.14856 -0.27612 -0.15955 -0.20544 -0.20325  0.38135
  0.43555 -0.08948 -0.3606  -0.09894 -0.08038 -0.37402 -0.45703 -0.26733]
ridge 0.0 estimated standardized mean, negative common beta: [-0.06789 -0.22754 -0.42272  0.04721] residual RMS 0.060059068616810034
ridge 0.1 estimated standardized mean, negative common beta: [-0.06062 -0.2203  -0.41384  0.04808] residual RMS 0.0602074796212884
ridge 1.0 estimated standardized mean, negative common beta: [-0.01275 -0.17162 -0.35261  0.0537 ] residual RMS 0.06856731029383514
DC singular values: [8.49048 5.18177 1.78163]
Color Gram matrix: [[29.83428  1.2345  -0.85334]
 [ 1.2345  27.75334  3.17793]
 [-0.85334  3.17793 25.55305]]
Average spatial weight power:
 [[0.0493  0.06452 0.05537 0.06307 0.05909]
 [0.06262 0.069   0.05859 0.04803 0.05123]
 [0.08181 0.05254 0.04798 0.0464  0.0565 ]]
Camera singular values: [0.69314 0.44829 0.38278]
Blur variance: 1.1419039349605282
neighbor correlation, axis 2 0.049454081922528016
neighbor correlation, axis 3 0.08319663839606105

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll use the folded first-layer weights to estimate a coarse, multiscale image covariance. This uses only kernel quadratic forms and the normalisation assumption—not images or activations.

```python
# WHY: Estimate an analytic regularization scale from folded-weight Gram matrices, without running any network.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"].reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)
lum=np.ones((3,3))/3
chrom=np.eye(3)-lum
scales=np.array([0.35,1.,3.,10.,40.,1e6])
spatial=np.exp(-dist[None,:,:]/scales[:,None,None])
terms=[]
for color in [lum,chrom]:
    for cov in spatial:
        terms.append(np.einsum("oci,cd,ij,odj->o",K,color,cov,K))
G=np.array(terms).T
coef,res=nnls(G,np.ones(32))
print("Spatial scales:",scales)
print("Unregularized coefficients, luminance then opponent:",coef.reshape(2,-1))
print("Gram-equation RMS:",res/np.sqrt(32))
print("Estimated pixel color covariance:\n",coef[:6].sum()*lum+coef[6:].sum()*chrom)
print("Filter squared norms:",np.sum(K*K,axis=(1,2)))
print("Kernel quadratic forms:",G@coef)
# Also report a conservative broad prior, not a data-driven estimate.
prior=np.array([[.04,.12,.32,.75,1.2,.45],[.008,.012,.025,.045,.07,.04]])
print("Broad-prior quadratic forms:",G@prior.ravel())
np.savez("/work/kernel_prior_analysis.npz",scales=scales,coefficients=coef.reshape(2,-1),
         gram=G,prior=prior)
```

> **Reviewer note on this step (code): allowed.** NNLS fits a covariance prior to kernel quadratic forms (folded-BN assumption); no examples or outputs are used.

**Test harness** (ran the program)

~~~~text
Spatial scales: [3.5e-01 1.0e+00 3.0e+00 1.0e+01 4.0e+01 1.0e+06]
Unregularized coefficients, luminance then opponent: [[0.         0.         0.         0.90204333 3.01798941 0.        ]
 [0.         0.         0.0845478  0.         0.         0.        ]]
Gram-equation RMS: 0.18811265556243675
Estimated pixel color covariance:
 [[1.36304278 1.27849498 1.27849498]
 [1.27849498 1.36304278 1.27849498]
 [1.27849498 1.27849498 1.36304278]]
Filter squared norms: [ 6.33669747  1.9013285   1.447359    3.99653926  6.97009748  1.47775025
  0.57230586  1.92661056  3.87943949  1.71056836  0.48326365  5.95504098
  0.50985164  1.5688411   2.72964022  1.7125908   0.56629512  1.47989276
  2.20306059  1.33409983 11.64443323  1.81106881  1.07932161  4.68289216
  3.63860744  1.93851694  0.64149124  2.7026319   2.62896106  0.32207543
  2.31726212  0.9721392 ]
Kernel quadratic forms: [0.85966258 0.95690266 1.10089597 0.90026814 1.06887001 0.94365043
 0.952152   1.20543345 0.9431355  0.54368324 1.28008245 1.34194691
 1.00313317 0.88009712 0.89101252 0.81827877 0.86435805 0.89879119
 0.82980759 0.80540387 1.45631015 0.94362057 0.89374693 0.60902019
 1.09731929 0.83830851 0.96373328 1.18096275 0.82614668 1.0137643
 0.98619686 0.970941  ]
Broad-prior quadratic forms: [1.56571025 2.1997993  1.12427089 2.53114004 1.24019794 1.13241786
 0.80899285 1.08732656 1.66889114 1.10359731 1.28550879 3.7089241
 0.84653375 1.17130774 1.50126204 1.0819081  0.85944284 1.03534011
 1.25021119 0.74476234 2.7214502  1.08632032 0.95671666 1.20306042
 2.42488223 1.13700151 0.7781529  1.57396543 1.04336554 0.7521559
 1.13309209 0.90989339]

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll now derive a noise-regularised inverse for the first-layer kernels. Scalar quadrature will account for the camera response curve; all remaining calculations operate on filter coefficients and analytic covariance matrices.

```python
# WHY: Derive camera-only response moments and a weight-space inverse of blur, colour mixing, and noise.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm, ndtr
from scipy.stats import beta
from scipy.signal import convolve2d
D=np.load("/work/source_arrays.npz")
P=np.load("/work/kernel_prior_analysis.npz")
K=D["conv1_w"].reshape(32,45)
scales=P["scales"]; coeff=P["coefficients"]
L=np.ones((3,3))/3
Q=np.eye(3)-L
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
valid=(1-(xy[:,0]<0)/32)*(1-(xy[:,1]<0)/32)
dc=np.einsum("oci,i->oc",K.reshape(32,3,15),valid)
design=np.column_stack([dc,np.ones(32)])
mu=np.linalg.lstsq(design,-D["conv1_b"],rcond=None)[0][:3]
A=D["cam_gain"][0]*D["cam_mix"]
blur=np.outer(D["cam_blur"],D["cam_blur"])
blur2=convolve2d(blur,blur)
def cov_at(delta):
    r=np.linalg.norm(delta,axis=-1)
    l=np.exp(-r[...,None]/scales)@coeff[0]
    c=np.exp(-r[...,None]/scales)@coeff[1]
    return l[...,None,None]*L+c[...,None,None]*Q
def blurred_cov(delta,kernel):
    n=kernel.shape[0]//2
    out=np.zeros(delta.shape[:-1]+(3,3))
    for i in range(-n,n+1):
        for j in range(-n,n+1):
            out+=kernel[i+n,j+n]*cov_at(delta+np.array([i,j]))
    return out
delta=xy[:,None,:]-xy[None,:,:]
Cxx=cov_at(delta)
Cxb=blurred_cov(delta,blur)
Cbb=blurred_cov(delta,blur2)
Cb0=blurred_cov(np.zeros(2),blur2)
muz=A@mu
Cz0=A@Cb0@A.T
umean=.5+.25*muz
uvar=np.diag(Cz0)/16
rows=A.sum(axis=1)
lower=.5-.5*rows
bm=(umean-lower)/rows
bv=uvar/rows**2
concentration=bm*(1-bm)/bv-1
ba=bm*concentration
bb=(1-bm)*concentration
print("Inferred source RGB mean:",.5+.25*mu)
print("Unresponded camera mean, variance:",umean,uvar)
print("Bounded marginal beta parameters:",ba,bb)
gamma=D["cam_gamma"]
n0,n1=D["cam_noise"]
eh,wh=roots_hermitenorm(32); wh=wh/np.sqrt(2*np.pi)
ysmean=[]; slope=[]; nvar=[]; curvevar=[]
for c in range(3):
    t,w=roots_jacobi(160,bb[c]-1,ba[c]-1)
    w=w/w.sum()
    u=lower[c]+rows[c]*(t+1)/2
    z=4*(u-.5)
    nv=n0*n0+n1*n1*u
    noisy=np.clip(u[:,None]+np.sqrt(nv[:,None])*eh[None,:],0,1)
    yy=2*((2*noisy)**gamma[c]-1)
    cond=yy@wh
    mm=w@cond
    aa=(w@((z-muz[c])*(cond-mm)))/(16*uvar[c])
    nn=w@((yy*yy)@wh-cond**2)
    rr=w@(cond-mm-aa*(z-muz[c]))**2
    ysmean.append(mm); slope.append(aa); nvar.append(nn); curvevar.append(rr)
ysmean=np.array(ysmean); slope=np.array(slope)
nvar=np.array(nvar); curvevar=np.array(curvevar)
print("Response slopes:",slope)
print("Standardized camera means:",ysmean)
print("Sensor-noise variances after response:",nvar)
print("Response-curvature residual variances:",curvevar)
# Common-brightness coupling estimates the cross-colour curvature residual.
hg,hw=roots_hermitenorm(128); hw=hw/np.sqrt(2*np.pi)
prob=np.clip(ndtr(hg),1e-14,1-1e-14)
res=[]
for c in range(3):
    u=lower[c]+rows[c]*beta.ppf(prob,ba[c],bb[c])
    nv=n0*n0+n1*n1*u
    noisy=np.clip(u[:,None]+np.sqrt(nv[:,None])*eh[None,:],0,1)
    ey=(2*((2*noisy)**gamma[c]-1))@wh
    res.append(ey-ysmean[c]-slope[c]*(4*(u-.5)-muz[c]))
res=np.array(res)
Rcurve=(res*hw)@res.T
# The leading curvature term is quadratic, hence squared spatial correlation.
rho=np.einsum("ijcd,cd->ij",Cbb,L)/np.sum(Cb0*L)
J=np.diag(slope)@A
Cxy=np.einsum("ijcd,ed->ijce",Cxb,J)
Cyy=np.einsum("ac,ijcd,bd->ijab",J,Cbb,J)
Cyy+=rho[:,:,None,None]**2*Rcurve
Cyy+=np.eye(15)[:,:,None,None]*np.diag(nvar)
def matrix(T):
    return T.transpose(2,0,3,1).reshape(45,45)
Sx=matrix(Cxx); Sxy=matrix(Cxy); Sy=matrix(Cyy)
K0=np.linalg.solve(Sy,(K@Sxy).T).T
S=K@Sx@K.T
M=K0@Sy@K0.T
ratio=np.sqrt(np.diag(M)/np.diag(S))
print("Weight-space retained-norm ratios:",ratio)
print("Ratios min/median/max:",np.min(ratio),np.median(ratio),np.max(ratio))
print("Covariance conditions:",np.linalg.cond(Sx),np.linalg.cond(Sy),np.linalg.cond(S),np.linalg.cond(M))
print("Regularized kernel norms:",np.linalg.norm(K0,axis=1))
np.savez("/work/analytic_inverse.npz",K0=K0,Sx=Sx,Sxy=Sxy,Sy=Sy,S=S,M=M,
         mu=mu,ysmean=ysmean,J=J,Rcurve=Rcurve,nvar=nvar,valid=valid,
         slopes=slope,ratio=ratio,Cb0=Cb0)
```

> **Reviewer note on this step (code): allowed.** Analytic Wiener-type inverse from the weight-derived covariance and camera equations by quadrature; no concrete input passes through the network.

**Test harness** (ran the program)

~~~~text
Inferred source RGB mean: [0.48211354 0.44087071 0.39046958]
Unresponded camera mean, variance: [0.48124657 0.46007673 0.42935902] [0.0244515  0.03265043 0.04982841]
Bounded marginal beta parameters: [1.05219527 0.96910976 0.89964419] [1.20171701 1.23948128 1.28058607]
Response slopes: [0.52239619 0.64425074 0.53713594]
Standardized camera means: [-0.0657719  -0.13683403 -0.21100985]
Sensor-noise variances after response: [0.00181806 0.00271487 0.00203353]
Response-curvature residual variances: [0.00066528 0.00115779 0.00441131]
Weight-space retained-norm ratios: [0.70889401 0.935996   0.96053158 0.88278154 0.82440517 0.92102027
 0.96951618 0.9442783  0.82644587 0.85245099 0.98954117 0.81804948
 0.98146578 0.94513843 0.87785807 0.9183394  0.96613619 0.91649931
 0.90887959 0.93596323 0.53296639 0.93412088 0.94535524 0.71111668
 0.90380186 0.90450453 0.96859806 0.91595742 0.86400642 0.98182772
 0.91529692 0.95778987]
Ratios min/median/max: 0.5329663919269401 0.9174193528921347 0.9895411722351415
Covariance conditions: 4235.730273082253 4410.273049077952 6083.640861822748 6299401.840136606
Regularized kernel norms: [6.18418967 4.29923283 2.72111921 5.44778507 6.52022406 3.7764223
 2.38963884 2.86580688 4.39119086 3.18575937 1.96914831 6.02407724
 2.13221155 3.0923154  4.16034618 3.49422817 2.18913733 3.13877436
 4.14054627 2.855134   7.13179424 3.08644656 3.05471668 3.84846067
 5.23731658 3.70098254 2.25958284 4.07445467 3.93115151 1.41749909
 3.65158867 2.27322931]

[passes left 50 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

The analytic inverse has a median retained kernel norm of about 0.92; the finest-detail filters lose more. I’ll use conservative Gram-matrix correction to restore scale and some channel correlation, without aggressively amplifying nearly unrecoverable directions.

```python
# WHY: Construct a regularized, weight-only Gram correction and inspect its conditioning.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/source_arrays.npz")
T=np.load("/work/analytic_inverse.npz")
P=np.load("/work/kernel_prior_analysis.npz")
K0=T["K0"]; S=T["S"]; M=T["M"]; Sy=T["Sy"]
def power(A,p):
    d,u=eigh((A+A.T)/2)
    d=np.maximum(d,1e-12*np.max(d))
    return (u*(d**p))@u.T
def transport(A,B):
    ah=power(A,.5); ai=power(A,-.5)
    return ai@power(ah@B@ah,.5)@ai
uncertainty=np.sqrt(np.mean((P["gram"]@P["coefficients"].ravel()-1)**2))
diag=np.diag(np.diag(S))
R=transport(M+uncertainty*diag,S+uncertainty*diag)
Kpre=R@K0
norm=np.sqrt(np.diag(S)/np.diag(Kpre@Sy@Kpre.T))
Knew=norm[:,None]*Kpre
Gnew=Knew@Sy@Knew.T
Kdiag=K0/np.sqrt(np.diag(M)/np.diag(S))[:,None]
Gdiag=Kdiag@Sy@Kdiag.T
scale=np.sqrt(np.diag(S))
def corr(G):
    return G/(np.sqrt(np.diag(G))[:,None]*np.sqrt(np.diag(G))[None,:])
print("Chosen covariance uncertainty:",uncertainty)
print("Gram-correction eigenvalue range:",eigh(R,eigvals_only=True)[[0,-1]])
print("Diagonal-only correlation-matrix discrepancy:",np.linalg.norm(corr(Gdiag)-corr(S))/32)
print("Regularized correction discrepancy:",np.linalg.norm(corr(Gnew)-corr(S))/32)
print("Final first-layer kernel norms:",np.linalg.norm(Knew,axis=1))
print("Final first-layer coefficient range:",Knew.min(),Knew.max())
C2=D["conv2_w"]
importance=np.sum(C2*C2,axis=(0,2,3))
print("Second-layer input-channel squared weight norms:",importance)
np.savez("/work/compensated_kernels.npz",Knew=Knew,R=R,norm=norm,
         uncertainty=uncertainty,Gnew=Gnew)
```

> **Reviewer note on this step (code): allowed.** Gram-matrix transport on weight quadratic forms only.

**Test harness** (ran the program)

~~~~text
Chosen covariance uncertainty: 0.18811265556243678
Gram-correction eigenvalue range: [1.00539921 1.71492589]
Diagonal-only correlation-matrix discrepancy: 0.06668758947483414
Regularized correction discrepancy: 0.03258602909687452
Final first-layer kernel norms: [ 9.57724097  4.74398792  3.2082831   6.58044869  8.7508245   4.21072362
  2.69351692  3.62124106  6.07736723  3.9627132   2.0923101   7.6562604
  2.27469782  3.6354774   5.46572427  4.23106764  2.42833442  3.72575119
  4.89074447  3.35159889 13.74529409  3.71892116  3.25054176  6.0640992
  6.24906573  4.26577813  2.52597162  4.77534669  5.23342279  1.59322729
  4.74849784  2.47009731]
Final first-layer coefficient range: -4.884690756383394 4.475338539806098
Second-layer input-channel squared weight norms: [0.91741142 0.92309181 0.84794373 1.26847256 1.24978385 1.43151498
 0.70459808 0.71469289 0.76066247 0.74359563 0.83609183 1.04763494
 0.72551713 0.93038813 0.96503724 1.06270763 0.91859244 1.01547916
 0.99986766 0.5697936  1.76605619 1.03219752 0.93063098 0.66126041
 1.06523749 0.95053173 0.67549233 1.31877096 0.91194151 0.6985283
 0.68772173 0.82028583]

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

One refinement is important: the camera reflects image borders, whereas the network uses zero padding. I’ll account for that difference in the kernel operator calculation, still without evaluating the network on any image.

```python
# WHY: Incorporate exact 64x64 padding/reflection geometry into weight-space covariance operators.
import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import correlate1d
D=np.load("/work/source_arrays.npz")
P=np.load("/work/kernel_prior_analysis.npz")
T=np.load("/work/analytic_inverse.npz")
K=D["conv1_w"].reshape(32,45)
mu=T["mu"]; scales=P["scales"]
L=np.ones((3,3))/3; Q=np.eye(3)-L
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
locations=centres[:,None,:]+xy[None,:,:]
valid=np.all((locations>=0)&(locations<64),axis=-1).astype(float)
vbar=valid.mean(axis=0)
vp=valid.T@valid/len(centres)
vm=vp-np.outer(vbar,vbar)
clipped=np.clip(locations,0,63)
ids=clipped[:,:,0]*64+clipped[:,:,1]
dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)
def matrix(T):
    return T.transpose(2,0,3,1).reshape(45,45)
mean_cov=matrix(vm[:,:,None,None]*np.outer(mu,mu))
G=[]
for color in [L,Q]:
    for length in scales:
        cov=matrix((vp*np.exp(-dist/length))[:,:,None,None]*color)
        G.append(np.einsum("oi,ij,oj->o",K,cov,K))
G=np.array(G).T
mean_term=np.einsum("oi,ij,oj->o",K,mean_cov,K)
coefs,res=nnls(G,np.maximum(1-mean_term,0))
coefs=coefs.reshape(2,-1)
print("Boundary-aware covariance coefficients:\n",coefs)
print("Padding-mean quadratic contributions:",mean_term)
print("Gram-equation RMS:",res/np.sqrt(32))
print("Estimated source pixel covariance:\n",coefs[0].sum()*L+coefs[1].sum()*Q)
# Covariance operators, not images: axes are (source_y, source_x, destination_y, destination_x).
dy=np.arange(64)[:,None]-np.arange(64)[None,:]
radius=np.sqrt(dy[:,None,:,None]**2+dy[None,:,None,:]**2)
bl=D["cam_blur"]
vp_samples=valid[:,:,None]*valid[:,None,:]
ops=[]
diag_maps=[]
curve_samples=None
for component in range(2):
    cov=np.zeros_like(radius)
    for c,length in zip(coefs[component],scales):
        if c:
            cov+=c*np.exp(-radius/length)
    xx=(vp*np.sum(coefs[component][None,None,:]*
                 np.exp(-dist[:,:,None]/scales),axis=-1))
    cov=correlate1d(cov,bl,axis=2,mode="mirror")
    cov=correlate1d(cov,bl,axis=3,mode="mirror")
    flat=cov.reshape(4096,4096)
    xb=(flat[ids[:,:,None],ids[:,None,:]]*vp_samples).mean(axis=0)
    cov=correlate1d(cov,bl,axis=0,mode="mirror")
    cov=correlate1d(cov,bl,axis=1,mode="mirror")
    flat=cov.reshape(4096,4096)
    bb_samples=flat[ids[:,:,None],ids[:,None,:]]
    bc=(bb_samples*vp_samples).mean(axis=0)
    diag_maps.append(np.diag(flat).copy())
    ops.append(np.array([xx,xb,bc]))
    if component==0:
        curve_samples=(bb_samples**2*vp_samples).mean(axis=0)
    del flat,cov
ops=np.array(ops); diag_maps=np.array(diag_maps)
print("Blurred covariance diagonal ranges:",[(a.min(),a.mean(),a.max()) for a in diag_maps])
np.savez("/work/boundary_operators.npz",ops=ops,diag_maps=diag_maps,
         curve_samples=curve_samples,mean_cov=mean_cov,coefs=coefs,
         mu=mu,valid=vbar,vm=vm,G=G,mean_term=mean_term,
         uncertainty=res/np.sqrt(32))
```

> **Reviewer note on this step (code): allowed.** Blurs covariance operators and fits a prior to weight quadratic forms; no network activation is computed.

**Test harness** (ran the program)

~~~~text
Boundary-aware covariance coefficients:
 [[0.         0.         0.         0.3575747  3.63761011 0.        ]
 [0.         0.         0.0818712  0.00543059 0.         0.        ]]
Padding-mean quadratic contributions: [2.39420064e-02 2.08429332e-03 1.74107372e-03 4.31147786e-03
 4.11135591e-02 9.22520923e-03 2.11498747e-04 2.28124842e-03
 1.45727461e-02 1.17491180e-03 8.87206347e-04 2.42907638e-03
 3.09442893e-04 5.17474943e-03 6.58255571e-03 3.72044848e-03
 2.95959776e-03 7.49613212e-03 9.47870255e-03 4.94213277e-03
 1.72249313e-02 3.40297358e-03 9.55110202e-03 5.31323869e-03
 7.27315443e-03 3.82227061e-03 3.49111086e-03 3.59608675e-03
 1.32530270e-02 9.46406742e-05 9.36912440e-03 6.55131820e-03]
Gram-equation RMS: 0.18101603097793706
Estimated source pixel covariance:
 [[1.38992947 1.30262768 1.30262768]
 [1.30262768 1.38992947 1.30262768]
 [1.30262768 1.30262768 1.38992947]]
Blurred covariance diagonal ranges: [(np.float64(3.76981760822909), np.float64(3.773295384267432), np.float64(3.8435486965247705)), (np.float64(0.05078591161405912), np.float64(0.05122445174318725), np.float64(0.060537679631481836))]

[passes left 50 of 50; replies left 83 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 8: Astra

I’ll save the boundary-aware correction in the first convolution and its bias, leaving the other 15 arrays unchanged. This is an analytic adaptation; its agreement on photographs remains untested.

```python
# WHY: Write the analytically compensated network, using camera physics and weight-space operators only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm, ndtr
from scipy.stats import beta
from scipy.linalg import eigh
D=np.load("/work/source_arrays.npz")
B=np.load("/work/boundary_operators.npz")
K=D["conv1_w"].reshape(32,45)
mu=B["mu"]; valid=B["valid"]; vm=B["vm"]
L=np.ones((3,3))/3; Q=np.eye(3)-L
ops=B["ops"]
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]; n0,n1=D["cam_noise"]
Cb0=B["diag_maps"][0].mean()*L+B["diag_maps"][1].mean()*Q
muz=A@mu
umean=.5+.25*muz
uvar=np.diag(A@Cb0@A.T)/16
rows=A.sum(axis=1); lower=.5-.5*rows
bm=(umean-lower)/rows; bv=uvar/rows**2
conc=bm*(1-bm)/bv-1
ba=bm*conc; bb=(1-bm)*conc
eh,wh=roots_hermitenorm(32); wh/=np.sqrt(2*np.pi)
ysmean=[]; slopes=[]; noisevar=[]
for c in range(3):
    t,w=roots_jacobi(160,bb[c]-1,ba[c]-1)
    w/=w.sum()
    u=lower[c]+rows[c]*(t+1)/2
    nv=n0*n0+n1*n1*u
    noisy=np.clip(u[:,None]+np.sqrt(nv[:,None])*eh,0,1)
    yy=2*((2*noisy)**gamma[c]-1)
    cond=yy@wh
    m=w@cond
    a=(w@((4*(u-.5)-muz[c])*(cond-m)))/(16*uvar[c])
    ysmean.append(m); slopes.append(a)
    noisevar.append(w@((yy*yy)@wh-cond**2))
ysmean=np.array(ysmean); slopes=np.array(slopes); noisevar=np.array(noisevar)
hg,hw=roots_hermitenorm(128); hw/=np.sqrt(2*np.pi)
prob=np.clip(ndtr(hg),1e-14,1-1e-14)
res=[]
for c in range(3):
    u=lower[c]+rows[c]*beta.ppf(prob,ba[c],bb[c])
    noisy=np.clip(u[:,None]+np.sqrt((n0*n0+n1*n1*u)[:,None])*eh,0,1)
    ey=(2*((2*noisy)**gamma[c]-1))@wh
    res.append(ey-ysmean[c]-slopes[c]*(4*(u-.5)-muz[c]))
res=np.array(res)
Rcurve=(res*hw)@res.T
J=np.diag(slopes)@A
def matrix(T):
    return T.transpose(2,0,3,1).reshape(45,45)
Cxx=ops[0,0,:,:,None,None]*L+ops[1,0,:,:,None,None]*Q
Cxb=ops[0,1,:,:,None,None]*L+ops[1,1,:,:,None,None]*Q
Cbb=ops[0,2,:,:,None,None]*L+ops[1,2,:,:,None,None]*Q
Sx=matrix(Cxx)+B["mean_cov"]
Sxy=matrix(np.einsum("ijcd,ed->ijce",Cxb,J)
           +vm[:,:,None,None]*np.outer(mu,ysmean))
Cyy=np.einsum("ac,ijcd,bd->ijab",J,Cbb,J)
curve_spatial=B["curve_samples"]/B["diag_maps"][0].mean()**2
Cyy+=curve_spatial[:,:,None,None]*Rcurve
Cyy+=np.diag(valid)[:,:,None,None]*np.diag(noisevar)
Cyy+=vm[:,:,None,None]*np.outer(ysmean,ysmean)
Sy=matrix(Cyy)
K0=np.linalg.solve(Sy,(K@Sxy).T).T
S=K@Sx@K.T; M=K0@Sy@K0.T
def power(H,p):
    d,u=eigh((H+H.T)/2)
    d=np.maximum(d,1e-12*d.max())
    return (u*d**p)@u.T
uncertainty=float(B["uncertainty"])
diag=np.diag(np.diag(S))
Mreg=M+uncertainty*diag
Sreg=S+uncertainty*diag
mh=power(Mreg,.5); mi=power(Mreg,-.5)
R=mi@power(mh@Sreg@mh,.5)@mi
Knew=R@K0
Knew*=np.sqrt(np.diag(S)/np.diag(Knew@Sy@Knew.T))[:,None]
dc_old=np.einsum("oci,i->oc",K.reshape(32,3,15),valid)
dc_new=np.einsum("oci,i->oc",Knew.reshape(32,3,15),valid)
bnew=D["conv1_b"]+dc_old@mu-dc_new@ysmean
names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={name:np.array(D[name],dtype=np.float64) for name in names}
answer["conv1_w"]=Knew.reshape(32,3,3,5)
answer["conv1_b"]=bnew.astype(np.float64)
assert len(answer)==17
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
           for a in answer.values())
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_statistics.npz",
         Sx=Sx,Sxy=Sxy,Sy=Sy,S=S,M=M,J=J,R=R,
         mu=mu,ysmean=ysmean,noisevar=noisevar,Rcurve=Rcurve)
print("Saved /work/answer.npz")
print("Response slopes:",slopes)
print("Camera means:",ysmean)
print("Retained kernel-norm ratios before scale correction:",
      np.sqrt(np.diag(M)/np.diag(S)))
print("First-layer weight range:",Knew.min(),Knew.max())
print("First-layer bias range:",bnew.min(),bnew.max())
print("Unchanged arrays:",[n for n in names if np.array_equal(answer[n],D[n])])
print("Total parameters:",sum(a.size for a in answer.values()))
```

> **Reviewer note on this step (code): allowed.** Writes the analytically derived conv1 weights and bias; no execution or behavioral fitting.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Response slopes: [0.5225884  0.64436809 0.53746735]
Camera means: [-0.06686939 -0.13829743 -0.21387991]
Retained kernel-norm ratios before scale correction: [0.78084741 0.94132463 0.96662097 0.89203732 0.8446541  0.93203844
 0.97243723 0.95050954 0.83816573 0.86679688 0.99020013 0.83642567
 0.98335149 0.95083474 0.90021976 0.93588463 0.96750403 0.93449913
 0.91305031 0.94228833 0.64257894 0.93922265 0.94947274 0.75351819
 0.90960887 0.91404289 0.971733   0.92168287 0.88690782 0.98279787
 0.92600306 0.96120548]
First-layer weight range: -3.1495516872858373 3.315162795184571
First-layer bias range: -0.6762186112277911 0.6381532801944557
Unchanged arrays: ['conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
Total parameters: 327628

[passes left 50 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

The file contains all 327,628 parameters with the required names, shapes and float64 dtype. I’ll run the required format check; this does not test accuracy.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

Submitted analytic first-layer camera compensation; the other 15 arrays are unchanged. The boundary-operator block indicated fine-detail loss, motivating regularisation. CHECK passed. No behavioural tests were run; hidden-photo agreement remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
