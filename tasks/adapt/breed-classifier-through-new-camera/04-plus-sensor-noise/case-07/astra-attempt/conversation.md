# Conversation: Adapt a breed classifier to a changed camera (plus sensor noise), case 07

| | |
|---|---|
| Task | [Adapt a breed classifier to a changed camera](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 0 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver changed only conv1 (weights and bias) and left every deeper layer as in the source. It built a linear-MMSE (Wiener-style) inverse kernel T = Cpy·Cyy^-1 over each 3x3x5 conv1 receptive field. Cyy combined the blurred, colour-mixed and gamma-linearised camera signal covariance with a sensor-noise diagonal, a gamma-nonlinearity residual and zero-padding/reflection border terms; the image prior (a 1/f^α luma/chroma spectrum and the mean RGB) was inferred from conv1 kernel energies and the folded-BN biases. It then rescaled each new kernel so its output energy matched the source's, and set the biases so mean responses matched.

**Rule check (followed the rules):** All blocks compute on weights, camera equations or modelled covariances, and no EXECUTE or forward pass was used. The conv1 correction is an analytic Wiener-style inverse, not fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the camera parameters and weight statistics, then design an analytic compensation without fitting network behavior.

```python
# WHY: Inspect supplied camera parameters and weight-only statistics to design an analytic correction.
import numpy as np
print("Keys:", list(W.keys()))
for name in ["cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"]:
    print(name, np.asarray(W[name]))
for name in W:
    if not name.startswith("cam_"):
        a = np.asarray(W[name])
        print(name, a.shape, "min/max", float(a.min()), float(a.max()), "rms", float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only prints camera parameters and weight statistics.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'cam_mix', 'cam_gain', 'cam_gamma', 'cam_blur', 'cam_noise']
cam_mix [[0.37011719 0.10058594 0.09179688]
 [0.10253906 0.39941406 0.11132812]
 [0.12597656 0.15429688 0.71972656]]
cam_gain [0.83203125]
cam_gamma [0.546875   0.43359375 0.42578125]
cam_blur [4.37777909e-05 1.09804082e-03 1.34590128e-02 8.06191116e-02
 2.35989614e-01 3.37580887e-01 2.35989614e-01 8.06191116e-02
 1.34590128e-02 1.09804082e-03 4.37777909e-05]
cam_noise [0.01464844 0.02172852]
conv1_w (32, 3, 3, 5) min/max -0.94287109375 0.796875 rms 0.24810505693330331
conv1_b (32,) min/max -0.50537109375 0.491455078125 rms 0.2761440950268611
conv2_w (64, 32, 5, 3) min/max -0.1474609375 0.1654052734375 rms 0.0324635435473125
conv2_b (64,) min/max -1.8359375 2.02734375 rms 0.829752489287465
conv3_w (96, 64, 3, 3) min/max -0.19287109375 0.2144775390625 rms 0.042255582017362896
conv3_b (96,) min/max -1.6171875 2.080078125 rms 0.8358594928324391
conv4_w (96, 24, 3, 3) min/max -0.245849609375 0.250732421875 rms 0.05947971717040931
conv4_b (96,) min/max -1.943359375 1.939453125 rms 1.0379660029614521
conv5_w (128, 96, 1, 7) min/max -0.07666015625 0.0897216796875 rms 0.0170393198021494
conv5_b (128,) min/max -1.25390625 1.8310546875 rms 0.7713624539198795
conv6_w (128, 128, 7, 1) min/max -0.120849609375 0.1639404296875 rms 0.024738274877657267
conv6_b (128,) min/max -1.5341796875 1.6201171875 rms 0.7340701450167558
attn_q (128,) min/max -0.200927734375 0.1708984375 rms 0.07906667630047111
fc1_w (128, 128) min/max -0.207275390625 0.2022705078125 rms 0.06500481496992358
fc1_b (128,) min/max -0.080078125 0.12646484375 rms 0.05299428726284383
fc2_w (12, 128) min/max -0.2489013671875 0.1602783203125 rms 0.07541775657781394
fc2_b (12,) min/max -0.125732421875 0.087158203125 rms 0.06797556396412022

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The camera strongly compresses color and contrast, and its blur has a standard deviation of about 1.18 pixels. I’ll examine the first-layer filters to design a regularized inverse that limits noise amplification.

```python
# WHY: Analyze camera conditioning and convolution kernels only; no images or network activations are computed.
import numpy as np
D = np.load("/work/source_arrays.npz")
A = D["cam_gain"][0] * D["cam_mix"]
gamma = D["cam_gamma"]
print("Linear colour operator:\n", A)
print("Row sums:", A.sum(axis=1))
print("Singular values:", np.linalg.svd(A, compute_uv=False))
print("Mid-grey inverse Jacobian:\n", np.linalg.inv(np.diag(gamma) @ A))
t = np.arange(-5,6)
blur = D["cam_blur"]
print("Blur std:", np.sqrt(np.sum(t*t*blur)))
print("Linear sensor noise std at mid-grey:", np.sqrt(D["cam_noise"][0]**2 + .5*D["cam_noise"][1]**2))
K = D["conv1_w"]
dc = K.sum(axis=(2,3))
for i in range(32):
    total = np.linalg.norm(K[i])
    luma = K[i].sum(axis=0)/np.sqrt(3)
    print(i, "norm", np.round(total,3), "DC", np.round(dc[i],3),
          "luma fraction", np.round(np.linalg.norm(luma)**2/total**2,3))
print("Channel Gram:\n", np.einsum("oihw,ojhw->ij", K,K))
print("Spatial mean of energy:\n", np.sum(K*K, axis=(0,1)))
print("conv2 channel input norms", np.round(np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3))),3))
```

> **Reviewer note on this step (code): allowed.** SVD of the camera matrix and kernel norms; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
Linear colour operator:
 [[0.30794907 0.08369064 0.07637787]
 [0.0853157  0.33232498 0.09262848]
 [0.10481644 0.12837982 0.59883499]]
Row sums: [0.46801758 0.51026917 0.83203125]
Singular values: [0.6751942  0.33025516 0.23470101]
Mid-grey inverse Jacobian:
 [[ 6.5377761  -1.77644907 -0.79118105]
 [-1.44583947  7.77382306 -0.98767268]
 [-0.83436972 -1.3556338   4.27221173]]
Blur std: 1.1817447046199359
Linear sensor noise std at mid-grey: 0.021228304614931942
0 norm 1.298 DC [ 0.092 -0.226  0.083] luma fraction 0.431
1 norm 1.461 DC [-1.615  0.176  1.17 ] luma fraction 0.5
2 norm 1.563 DC [-0.02   0.085 -0.125] luma fraction 0.563
3 norm 1.839 DC [-0.114  0.139 -0.132] luma fraction 0.409
4 norm 1.843 DC [ 1.762 -2.605  0.931] luma fraction 0.426
5 norm 0.971 DC [ 0.275  0.281 -1.409] luma fraction 0.186
6 norm 2.927 DC [-0.068 -0.199  0.281] luma fraction 0.453
7 norm 3.447 DC [ 2.458 -3.275  0.614] luma fraction 0.167
8 norm 0.602 DC [-0.095  0.167 -0.88 ] luma fraction 0.345
9 norm 1.098 DC [-0.892 -0.782  1.072] luma fraction 0.307
10 norm 2.691 DC [-1.343  1.818 -0.945] luma fraction 0.221
11 norm 1.326 DC [ 0.815 -2.092  0.435] luma fraction 0.217
12 norm 1.49 DC [-1.215  0.26   1.285] luma fraction 0.256
13 norm 1.027 DC [-1.602  1.622  0.672] luma fraction 0.185
14 norm 1.861 DC [ 1.571 -3.111  1.666] luma fraction 0.353
15 norm 1.494 DC [-0.379 -1.174  1.033] luma fraction 0.393
16 norm 1.992 DC [-0.697  0.274  0.286] luma fraction 0.47
17 norm 1.236 DC [-0.155  0.022 -0.751] luma fraction 0.237
18 norm 1.665 DC [-0.381  0.82  -0.556] luma fraction 0.451
19 norm 1.465 DC [-0.407  1.619 -0.774] luma fraction 0.351
20 norm 1.025 DC [ 1.389 -0.069 -0.57 ] luma fraction 0.356
21 norm 0.812 DC [ 0.303 -1.423  0.284] luma fraction 0.401
22 norm 1.988 DC [-0.303  0.057  0.138] luma fraction 0.42
23 norm 2.587 DC [ 0.284 -0.794  0.327] luma fraction 0.47
24 norm 0.622 DC [-0.512  0.367 -0.685] luma fraction 0.309
25 norm 0.518 DC [ 0.251  0.607 -0.04 ] luma fraction 0.494
26 norm 0.766 DC [ 0.539  0.917 -0.671] luma fraction 0.361
27 norm 0.29 DC [0.218 0.449 0.223] luma fraction 0.535
28 norm 1.007 DC [ 0.558 -1.401  1.597] luma fraction 0.143
29 norm 1.521 DC [-1.252 -0.908  1.549] luma fraction 0.378
30 norm 1.351 DC [ 0.436  0.233 -1.152] luma fraction 0.403
31 norm 2.328 DC [-0.301 -0.18  -0.09 ] luma fraction 0.382
Channel Gram:
 [[31.47838335 -0.32531598  1.74677172]
 [-0.32531598 31.42597775  1.33989545]
 [ 1.74677172  1.33989545 25.73645066]]
Spatial mean of energy:
 [[5.38347833 6.70435881 5.57806722 6.14573747 4.51667552]
 [7.24067214 5.89268987 5.58077583 6.02737396 6.14499561]
 [5.97690613 5.47956443 5.03051874 6.55863363 6.38036408]]
conv2 channel input norms [1.167 1.02  1.26  1.193 0.929 0.962 0.91  1.185 0.851 0.895 1.104 0.899
 0.949 0.992 1.108 1.015 1.112 0.908 1.05  0.931 0.943 0.899 1.064 1.089
 0.847 0.842 0.86  0.833 0.923 1.08  0.873 1.248]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll analyze the power-law response directly to choose an affine compensation. This uses only the camera equations and an explicitly stated brightness prior, not network outputs or generated training examples.

```python
# WHY: Integrate the scalar camera response equation and inspect analytic affine approximations; no network is run.
import numpy as np
from scipy.special import roots_jacobi
D = np.load("/work/source_arrays.npz")
A = D["cam_gain"][0]*D["cam_mix"]
r = A.sum(axis=1)
g = D["cam_gamma"]
print("Per-channel physical input intervals:")
print(np.stack([.5-.5*r,.5+.5*r],axis=1))
# Symmetric beta brightness densities on [0,1]; parameter 1 is uniform,
# parameter 1.5 has pixel variance 1/16 (standardised variance one).
for beta in [1., 1.5, 2., 3.]:
    z, w = roots_jacobi(128,beta-1,beta-1)
    w = w/w.sum()
    xu = 2*r[:,None]*z[None,:]
    xy = 2*((1+r[:,None]*z[None,:])**g[:,None]-1)
    my = xy@w
    vx = (xu*xu)@w
    vy = (xy*xy)@w-my*my
    cross = (xu*xy)@w
    slope_forward = cross/vx
    slope_inverse = cross/vy
    offset_inverse = -slope_inverse*my
    print("beta",beta)
    print(" forward slopes",slope_forward,"offset",my)
    print(" inverse slopes",slope_inverse,"offset",offset_inverse)
    print(" inverse scalar RMSE",np.sqrt(np.maximum(0,vx-cross*cross/vy)))
print("Taylor inverse curvature coefficients (x_u = x_y/g + c*x_y^2 + ...):",
      (1-g)/(4*g*g))
```

> **Reviewer note on this step (code): allowed.** Quadrature over the camera's power-law response under an assumed brightness prior; no network is run.

**Test harness** (ran the program)

~~~~text
Per-channel physical input intervals:
[[0.26599121 0.73400879]
 [0.24486542 0.75513458]
 [0.08398438 0.91601562]]
beta 1.0
 forward slopes [0.55534369 0.44458566 0.46191326] offset [-0.0188629  -0.02256097 -0.06779982]
 inverse slopes [1.79471664 2.23504781 2.11414371] offset [0.03385356 0.05042484 0.14333855]
 inverse scalar RMSE [0.03111733 0.04687742 0.14711974]
beta 1.5
 forward slopes [0.55386698 0.44264194 0.45452455] offset [-0.01404554 -0.01675373 -0.04904384]
 inverse slopes [1.79993512 2.24593111 2.1542234 ] offset [0.02528106 0.03762771 0.1056514 ]
 inverse scalar RMSE [0.02595444 0.03905043 0.12014884]
beta 2.0
 forward slopes [0.55282532 0.44127639 0.44957998] offset [-0.01117923 -0.0133094  -0.03827898]
 inverse slopes [1.80384806 2.25415188 2.18367557] offset [0.02016563 0.03000142 0.08358888]
 inverse scalar RMSE [0.02209964 0.03321376 0.10057101]
beta 3.0
 forward slopes [0.5514555  0.43948858 0.44342719] offset [-0.00793158 -0.0094195  -0.02650263]
 inverse slopes [1.80922787 2.26550072 2.22297379] offset [0.01435004 0.02133988 0.05891464]
 inverse scalar RMSE [0.01693507 0.02540622 0.07514117]
Taylor inverse curvature coefficients (x_u = x_y/g + c*x_y^2 + ...): [0.37877551 0.75318562 0.79185254]

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Because batch normalization was folded into the first convolution, its weights and biases may provide a rough clue to the training images’ mean color. I’ll check that weight-only relationship, treating any estimate as uncertain.

```python
# WHY: Examine relationships among stored first-layer weights and biases; this is least squares between weight tensors, not activation fitting.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"]
b=D["conv1_b"]
dc=K.sum(axis=(2,3))
m=np.linalg.lstsq(dc,-b,rcond=None)[0]
fit=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),b,rcond=None)[0]
print("Zero common BN-shift estimate, standardized mean:",m,"pixel mean:",.5+.25*m)
print("Residual RMS:",np.sqrt(np.mean((b+dc@m)**2)))
print("Free common BN-shift estimate:",fit,"pixel mean:",.5+.25*fit[:3])
print("Residual RMS:",np.sqrt(np.mean((b+dc@fit[:3]-fit[3])**2)))
print("Bias residuals with common shift:", np.round(b+dc@fit[:3],3))
# Kernel spectral energies in a fixed, image-independent 1/f^2.2 metric.
N=128
freq=2*np.pi*np.fft.fftfreq(N)
u,v=np.meshgrid(freq,freq,indexing="ij")
S=(.10**2 + 4*np.sin(u/2)**2+4*np.sin(v/2)**2)**(-1.1)
S/=S.mean()
KF=np.fft.fft2(K,s=(N,N),axes=(-2,-1))
luma=KF.sum(axis=1)/np.sqrt(3)
chrom=KF-luma[:,None]/np.sqrt(3)
El=np.mean(np.abs(luma)**2*S,axis=(-2,-1))
Ec=np.mean(np.sum(np.abs(chrom)**2,axis=1)*S,axis=(-2,-1))
print("Luma and chroma kernel metric energies:")
print(np.round(np.column_stack([El,Ec]),4))
np.savez("/work/weight_diagnostics.npz", mean_zero=m,mean_common=fit[:3],
         bn_common=fit[3],luma_energy=El,chroma_energy=Ec)
```

> **Reviewer note on this step (code): allowed.** Regresses conv1 biases on conv1 kernel DC sums, which is weights only.

**Test harness** (ran the program)

~~~~text
Zero common BN-shift estimate, standardized mean: [-0.11829497 -0.26682954 -0.45498535] pixel mean: [0.47042626 0.43329261 0.38625366]
Residual RMS: 0.08571749964432944
Free common BN-shift estimate: [-0.09018839 -0.23659376 -0.44226409 -0.06866434] pixel mean: [0.4774529  0.44085156 0.38943398]
Residual RMS: 0.05535699570200624
Bias residuals with common shift: [-0.083  0.011 -0.144 -0.12   0.012  0.026 -0.197  0.028 -0.109 -0.096
 -0.001 -0.064 -0.058 -0.045 -0.128 -0.059 -0.094 -0.078 -0.094  0.026
 -0.046 -0.094 -0.1   -0.135 -0.091 -0.07  -0.061 -0.091 -0.073  0.026
 -0.065 -0.13 ]
Luma and chroma kernel metric energies:
[[ 0.741   0.6584]
 [ 0.4053  2.6268]
 [ 0.9989  0.4906]
 [ 0.9194  0.8468]
 [ 0.6758  6.5981]
 [ 0.2158  1.4457]
 [ 1.6299  1.9238]
 [ 0.5807 15.8964]
 [ 0.2538  0.4093]
 [ 0.2866  1.822 ]
 [ 0.8485  6.7698]
 [ 0.2775  3.5977]
 [ 0.3093  2.8292]
 [ 0.1622  3.4148]
 [ 0.6554  8.7015]
 [ 0.5489  1.8576]
 [ 1.0117  1.4106]
 [ 0.2898  0.8395]
 [ 0.9083  1.4463]
 [ 0.5708  2.3309]
 [ 0.3019  1.3716]
 [ 0.3178  1.1936]
 [ 0.9923  1.2108]
 [ 1.2713  2.0051]
 [ 0.2649  0.4691]
 [ 0.2411  0.1872]
 [ 0.2353  0.8729]
 [ 0.17    0.0343]
 [ 0.1759  2.8897]
 [ 0.3473  3.4871]
 [ 0.3936  1.3417]
 [ 1.2151  1.5168]]

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

The folded biases suggest a mean RGB near `(0.477, 0.441, 0.389)`, though learned batch-normalization shifts make that estimate approximate. I’ll also use kernel-norm equilibration to choose a smoothness metric for the inverse filter.

```python
# WHY: Select an analytic spectral metric using only first-layer kernel norms. No images, outputs, or activations enter this calculation.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"]
N=128
freq=2*np.pi*np.fft.fftfreq(N)
u,v=np.meshgrid(freq,freq,indexing="ij")
rho=.08**2+4*np.sin(u/2)**2+4*np.sin(v/2)**2
KF=np.fft.fft2(K,s=(N,N),axes=(-2,-1))
basis=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
basis/=np.linalg.norm(basis,axis=1)[:,None]
power=np.abs(np.einsum("ac,ocxy->oaxy",basis,KF))**2
def energies(par):
    alpha, delta, logratio1,logratio2=par
    S=rho**(-alpha/2); S/=S.mean()
    Sc=rho**(-(alpha+delta)/2); Sc/=Sc.mean()
    en=(power[:,0]*S).mean(axis=(1,2))
    en+=np.exp(logratio1)*(power[:,1]*Sc).mean(axis=(1,2))
    en+=np.exp(logratio2)*(power[:,2]*Sc).mean(axis=(1,2))
    return en
def res(par):
    e=np.log(energies(par))
    return np.r_[e-e.mean(),
        .15*(par[0]-2.6),
        .15*(par[1]-.4),
        .1*(par[2]-np.log(.035)),
        .1*(par[3]-np.log(.06))]
fit=least_squares(res,[2.6,.4,np.log(.035),np.log(.06)],
    bounds=([1.8,0,np.log(.005),np.log(.005)],[4,1.5,np.log(.3),np.log(.3)]),
    loss="soft_l1", f_scale=.3)
p=fit.x
en=energies(p)
print("Norm-metric parameters alpha, extra chroma exponent, chroma ratios:",
      p[:2],np.exp(p[2:]))
print("Geometric normalized kernel energies:", np.round(en/np.exp(np.mean(np.log(en))),3))
print("Log-energy std:",np.std(np.log(en)))
print("Equal-energy scales (luma eigenvalue):",
      1/np.exp(np.mean(np.log(en))))
np.savez("/work/spectral_metric.npz",params=p,basis=basis,cutoff=.08,
         norm_metric_energy=en)
```

> **Reviewer note on this step (code): allowed.** Chooses spectral metric parameters to equalize kernel energies, using weights only.

**Test harness** (ran the program)

~~~~text
Norm-metric parameters alpha, extra chroma exponent, chroma ratios: [3.28238602 0.20014853] [0.00884842 0.03995148]
Geometric normalized kernel energies: [0.998 0.771 1.148 1.001 0.973 1.142 0.935 0.986 0.973 0.941 1.217 1.118
 0.727 0.771 1.47  1.057 1.042 1.037 1.05  1.034 0.949 1.067 1.009 0.826
 0.99  0.913 0.965 0.894 1.112 1.241 0.771 1.24 ]
Log-energy std: 0.1509964950435022
Equal-energy scales (luma eigenvalue): 3.643546047836368

[passes left 50 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

The kernel-only metric favors a smooth spectrum, roughly \(1/f^{3.28}\), with much less red–green variation than luminance variation. I’ll combine it with the camera’s response and noise equations to construct a regularized first-layer inverse.

```python
# WHY: Build camera moment operators and a regularized coefficient-space inverse from weights and analytic camera equations only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/source_arrays.npz")
M=np.load("/work/spectral_metric.npz")
Q=np.load("/work/weight_diagnostics.npz")
K=D["conv1_w"]; k=K.reshape(32,-1)
A=D["cam_gain"][0]*D["cam_mix"]; gam=D["cam_gamma"]
mu=Q["mean_common"]
alpha,extra,lr1,lr2=M["params"]; basis=M["basis"]
lam=1/np.exp(np.mean(np.log(M["norm_metric_energy"])))
eig=lam*np.array([1,np.exp(lr1),np.exp(lr2)])
N=128
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
rho=float(M["cutoff"])**2+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2
Sl=rho**(-alpha/2); Sl/=Sl.mean()
Sc=rho**(-(alpha+extra)/2); Sc/=Sc.mean()
S=np.stack([Sl,Sc,Sc])*eig[:,None,None]
Srgb=np.einsum("ac,axy,ad->cdxy",basis,S,basis)
t=np.arange(-5,6)
hb=np.cos(f[:,None]*t)@D["cam_blur"]
B=hb[:,None]*hb[None,:]
Cblur=np.mean(Srgb*B[None,None]**2,axis=(-2,-1))
umean=.5+.25*A@mu
uvar=np.diag(A@Cblur@A.T)/16
r=A.sum(axis=1); lo=.5-.5*r
means=[]; slopes=[]; noise=[]; residual=[]
hn,hw=roots_hermitenorm(32); hw/=hw.sum()
for c in range(3):
    m=(umean[c]-lo[c])/r[c]; var=uvar[c]/r[c]**2
    concentration=m*(1-m)/var-1
    aa=m*concentration; bb=(1-m)*concentration
    z,w=roots_jacobi(192,bb-1,aa-1); w/=w.sum()
    u=lo[c]+r[c]*(z+1)/2
    sig=np.sqrt(D["cam_noise"][0]**2+D["cam_noise"][1]**2*u)
    v=np.clip(u[:,None]+sig[:,None]*hn[None,:],0,1)
    y=2*((2*v)**gam[c]-1)
    ym=y@hw
    ynvar=np.maximum(0,(y*y)@hw-ym*ym)
    ey=w@ym
    xu=4*(u-umean[c])
    cross=w@(xu*(ym-ey))
    slope=cross/(16*uvar[c])
    vr=w@((ym-ey)**2)-slope*slope*16*uvar[c]
    means.append(ey); slopes.append(slope)
    noise.append(w@ynvar); residual.append(max(vr,0))
    print("channel",c,"beta params",aa,bb,"u mean/std",umean[c],np.sqrt(uvar[c]),
          "y mean",ey,"effective slope",slope,
          "noise/residual std",np.sqrt(noise[-1]),np.sqrt(residual[-1]))
means=np.array(means); slopes=np.array(slopes)
noise=np.array(noise); residual=np.array(residual)
J=np.diag(slopes)@A
# The leading nonlinear response residual is quadratic in shared brightness.
# Its stationary covariance is modeled by squared blurred-luminance correlation.
Rl=np.fft.ifft2(Sl*B*B).real
Rg=(Rl/Rl[0,0])**2
q=np.sqrt(residual)
Csrc=np.fft.ifft2(Srgb,axes=(-2,-1)).real
Ccross=np.fft.ifft2(np.einsum("cdxy,ed->cexy",Srgb*B[None,None],J),axes=(-2,-1)).real
Cmeas=np.fft.ifft2(np.einsum("ac,cdxy,bd->abxy",J,Srgb*B[None,None]**2,J),axes=(-2,-1)).real
Cmeas+=np.einsum("a,b,xy->abxy",q,q,Rg)
for c in range(3):
    Cmeas[c,c,0,0]+=noise[c]
positions=np.array([(c,h,w) for c in range(3) for h in range(-1,2) for w in range(-2,3)])
def matrix(C):
    c,h,w=positions.T
    return C[c[:,None],c[None,:],(h[:,None]-h[None,:])%N,(w[:,None]-w[None,:])%N]
Cpp=matrix(Csrc); Cpy=matrix(Ccross); Cyy=matrix(Cmeas)
T=np.linalg.solve(Cyy,Cpy.T).T
new=k@T
e0=np.einsum("oi,ij,oj->o",k,Cpp,k)
e1=np.einsum("oi,ij,oj->o",new,Cyy,new)
align=np.sqrt(np.maximum(e1/e0,0))
print("Source metric eigenvalues:",eig)
print("Source pixel standard deviations:",np.sqrt(np.diag(Csrc[:,:,0,0]))/4)
print("Kernel operator alignments:",np.round(align,3))
print("Equal-energy multipliers:",np.round(1/align,3))
print("Source DC vs inverse composite DC (first 12 kernels):")
print(np.round(np.concatenate([K.sum(axis=(2,3)),new.reshape(K.shape).sum(axis=(2,3))@J],axis=1)[:12],3))
print("New kernel norm/source norm:",np.round(np.linalg.norm(new,axis=1)/np.linalg.norm(k,axis=1),2))
np.savez("/work/inverse_design.npz",kernel=new.reshape(K.shape),Cpp=Cpp,Cpy=Cpy,Cyy=Cyy,
         eig=eig,J=J,source_mean=mu,camera_mean=means,noise=noise,residual=residual,
         alignment=align,Sl=Sl,Sc=Sc,B=B,basis=basis)
```

> **Reviewer note on this step (code): allowed.** A linear-MMSE inverse built from a modelled covariance and the camera equations; uses no specific inputs, network activations or EXECUTE results.

**Test harness** (ran the program)

~~~~text
channel 0 beta params 1.193517610986966 1.4207287049520634 u mean/std 0.47966167432802137 0.1226243674610502 y mean -0.061570918306039765 effective slope 0.5607810558251729 noise/residual std 0.04751773272122029 0.015768941724438428
channel 1 beta params 1.1329364095595615 1.4558192312917255 u mean/std 0.4681783121491241 0.1336265685172082 y mean -0.07664304962638711 effective slope 0.4534759191218472 noise/residual std 0.03869352394553081 0.019347324166110832
channel 2 beta params 1.0024250345477028 1.451756930200552 u mean/std 0.42383242478043814 0.22005598142354332 y mean -0.20538542843092467 effective slope 0.4878728519045868 noise/residual std 0.043849589678667755 0.0690016478056588
Source metric eigenvalues: [3.64354605 0.03223963 0.14556507]
Source pixel standard deviations: [0.28005535 0.28005535 0.28630826]
Kernel operator alignments: [0.93  0.881 0.899 0.883 0.845 0.956 0.597 0.757 0.972 0.95  0.846 0.955
 0.877 0.932 0.884 0.915 0.846 0.962 0.881 0.919 0.956 0.97  0.852 0.675
 0.976 0.986 0.976 0.993 0.947 0.931 0.897 0.846]
Equal-energy multipliers: [1.075 1.136 1.112 1.133 1.183 1.046 1.676 1.321 1.029 1.053 1.181 1.047
 1.14  1.073 1.132 1.093 1.182 1.039 1.136 1.088 1.046 1.031 1.173 1.481
 1.024 1.014 1.025 1.008 1.056 1.074 1.115 1.182]
Source DC vs inverse composite DC (first 12 kernels):
[[ 0.092 -0.226  0.083  0.073 -0.196  0.075]
 [-1.615  0.176  1.17  -1.251 -0.051  1.018]
 [-0.02   0.085 -0.125 -0.022  0.075 -0.116]
 [-0.114  0.139 -0.132 -0.09   0.108 -0.144]
 [ 1.762 -2.605  0.931  1.374 -2.135  0.835]
 [ 0.275  0.281 -1.409  0.058  0.298 -1.194]
 [-0.068 -0.199  0.281 -0.044 -0.184  0.261]
 [ 2.458 -3.275  0.614  1.835 -2.631  0.587]
 [-0.095  0.167 -0.88  -0.211  0.152 -0.744]
 [-0.892 -0.782  1.072 -0.771 -0.797  0.955]
 [-1.343  1.818 -0.945 -1.109  1.481 -0.855]
 [ 0.815 -2.092  0.435  0.498 -1.769  0.424]]
New kernel norm/source norm: [2.99 2.32 3.01 2.34 3.86 2.1  2.2  2.3  3.54 2.96 2.28 3.42 2.13 3.74
 4.11 2.91 2.18 1.61 3.04 3.14 2.97 4.22 2.33 2.21 3.76 4.01 3.31 4.03
 3.76 2.53 2.05 2.56]

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

The inverse is well aligned with most source kernels in the chosen metric, but two high-frequency filters remain poorly recoverable. I’ll check the correction’s noise contribution and sensitivity to the assumed spectrum before finalizing it.

```python
# WHY: Inspect analytic kernel/noise energies and sensitivity of the weight-only spectral metric; no network behavior is evaluated.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
M=np.load("/work/spectral_metric.npz")
R=np.load("/work/inverse_design.npz")
K=D["conv1_w"]; k=K.reshape(32,-1)
w=R["kernel"].reshape(32,-1)
en=np.einsum("oi,ij,oj->o",w,R["Cyy"],w)
ne=np.sum(w.reshape(32,3,15)**2*R["noise"][None,:,None],axis=(1,2))
print("Sensor noise fraction of corrected kernel energy:",np.round(ne/en,3))
print("Full equal-energy conv1 biases:",
      np.round(D["conv1_b"]+K.sum(axis=(2,3))@R["source_mean"]
       -(R["kernel"]/R["alignment"][:,None,None,None]).sum(axis=(2,3))@R["camera_mean"],3))
print("Source luminance kernels (selected):")
for i in [0,2,6,23,27,31]:
    print(i,np.round(K[i].sum(axis=0)/np.sqrt(3),3))
# Sensitivity: alternate analytic spectral families, with the same norm-only objective.
N=128
f=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(f,f,indexing="ij")
d=4*np.sin(yy/2)**2+4*np.sin(xx/2)**2
omega2=yy*yy+xx*xx
basis=M["basis"]
power=np.abs(np.einsum("ac,ocxy->oaxy",basis,np.fft.fft2(K,s=(N,N))))**2
for family in ["continuous","resampling"]:
    def energy(p):
        al,extra,lr1,lr2,sig=p
        rad=omega2 if family=="continuous" else d
        S=(.08**2+rad)**(-al/2)*np.exp(-sig*rad); S/=S.mean()
        C=(.08**2+rad)**(-(al+extra)/2)*np.exp(-sig*rad); C/=C.mean()
        e=(power[:,0]*S).mean(axis=(1,2))
        e+=np.exp(lr1)*(power[:,1]*C).mean(axis=(1,2))
        e+=np.exp(lr2)*(power[:,2]*C).mean(axis=(1,2))
        return e
    def residual(p):
        z=np.log(energy(p))
        return np.r_[z-z.mean(),.15*(p[0]-2.6),.15*(p[1]-.4),
                     .1*(p[2]-np.log(.035)),.1*(p[3]-np.log(.06)),.2*(p[4]-.12)]
    fit=least_squares(residual,[2.8,.3,np.log(.012),np.log(.05),.1],
         bounds=([1.8,0,np.log(.005),np.log(.005),0],
                 [4,1.5,np.log(.3),np.log(.3),.8]),
         loss="soft_l1",f_scale=.3)
    print(family,"parameters",np.round(fit.x,4),
          "log energy std",np.std(np.log(energy(fit.x))))
```

> **Reviewer note on this step (code): allowed.** Quadratic forms of kernels with covariances and a sensitivity refit of the weight-only metric.

**Test harness** (ran the program)

~~~~text
Sensor noise fraction of corrected kernel energy: [0.032 0.039 0.044 0.043 0.127 0.007 0.231 0.196 0.009 0.023 0.077 0.033
 0.035 0.04  0.085 0.038 0.047 0.008 0.057 0.042 0.022 0.019 0.054 0.159
 0.011 0.009 0.012 0.003 0.024 0.026 0.023 0.074]
Full equal-energy conv1 biases: [-0.088  0.534 -0.201 -0.195  0.044 -0.641 -0.031 -0.264 -0.559  0.169
 -0.247 -0.294  0.618  0.578  0.182  0.13   0.072 -0.508 -0.237 -0.006
 -0.185 -0.289 -0.039 -0.11  -0.435  0.108 -0.103  0.179  0.514  0.487
 -0.623 -0.274]
Source luminance kernels (selected):
0 [[ 0.252  0.154 -0.338  0.086 -0.135]
 [ 0.044  0.425 -0.022 -0.061 -0.244]
 [ 0.274  0.178 -0.16  -0.285 -0.199]]
2 [[ 0.215 -0.032  0.275  0.011 -0.423]
 [-0.109  0.537  0.072 -0.177 -0.331]
 [ 0.345  0.171 -0.233 -0.603  0.247]]
6 [[ 0.234 -0.77  -0.192  0.445  0.354]
 [ 0.868 -0.975 -0.592  0.018  0.221]
 [-0.032  0.192  0.126  0.653 -0.541]]
23 [[ 0.172  0.454 -0.514  0.032  0.307]
 [-0.232  0.017  0.106 -1.01   0.686]
 [ 0.079  0.677 -0.55  -0.459  0.13 ]]
27 [[-0.022  0.071 -0.019  0.029  0.004]
 [-0.007  0.024  0.085  0.123  0.068]
 [ 0.055 -0.032  0.042  0.065  0.027]]
31 [[ 0.426  0.498 -0.504 -0.699 -0.247]
 [ 0.28  -0.213 -0.069 -0.338  0.453]
 [ 0.064 -0.518  0.062  0.202  0.272]]
continuous parameters [ 3.1779e+00  7.0000e-04 -4.6650e+00 -3.1419e+00  0.0000e+00] log energy std 0.1598396485717233
resampling parameters [ 3.2824  0.2001 -4.7275 -3.2201  0.    ] log energy std 0.15099648949824324

[passes left 50 of 50; replies left 83 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 8: Astra

I’ll account for zero padding when estimating the weight-derived mean and spectrum. The camera’s reflective blur and the classifier’s zero padding differ at the border, so the final filter design should include both.

```python
# WHY: Refine the weight-only metric for the exact first-layer zero-padding geometry, without evaluating any input.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
M=np.load("/work/spectral_metric.npz")
K=D["conv1_w"]; b=D["conv1_b"]; basis=M["basis"]
hm=[np.array([0.,1,1]),np.ones(3)]
wm=[np.array([0.,0,1,1,1]),np.ones(5),np.array([1.,1,1,1,0])]
hp=[1/32,31/32]; wp=[1/32,30/32,1/32]
masks=[]; probs=[]
for i in range(2):
    for j in range(3):
        masks.append(hm[i][:,None]*wm[j][None,:]); probs.append(hp[i]*wp[j])
masks=np.array(masks); probs=np.array(probs)
valid=np.einsum("s,shw->hw",probs,masks)
dc=np.einsum("ochw,hw->oc",K,valid)
fitmean=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),b,rcond=None)[0]
mu=fitmean[:3]
print("Boundary-aware mean RGB:",.5+.25*mu,
      "common shift",fitmean[3],
      "residual RMS",np.sqrt(np.mean((b+dc@mu-fitmean[3])**2)))
mean_by_border=np.einsum("ochw,shw,c->os",K,masks,mu)
vmean=(mean_by_border**2)@probs-(mean_by_border@probs)**2
N=128
power=np.zeros((32,3,N,N))
for mask,p in zip(masks,probs):
    z=np.einsum("ac,ochw->oahw",basis,K*mask)
    power+=p*np.abs(np.fft.fft2(z,s=(N,N)))**2
f=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(f,f,indexing="ij")
rho=.08**2+4*np.sin(yy/2)**2+4*np.sin(xx/2)**2
def energies(par):
    alpha,delta,lr1,lr2,ll=par
    S=rho**(-alpha/2); S/=S.mean()
    C=rho**(-(alpha+delta)/2); C/=C.mean()
    e=(power[:,0]*S).mean(axis=(1,2))
    e+=np.exp(lr1)*(power[:,1]*C).mean(axis=(1,2))
    e+=np.exp(lr2)*(power[:,2]*C).mean(axis=(1,2))
    return np.exp(ll)*e+vmean
def residual(par):
    return np.r_[np.log(energies(par)),.15*(par[0]-2.6),.15*(par[1]-.4),
           .1*(par[2]-np.log(.035)),.1*(par[3]-np.log(.06))]
start=np.r_[M["params"],np.log(3.64)]
fit=least_squares(residual,start,
    bounds=([1.8,0,np.log(.005),np.log(.005),np.log(.5)],
            [4,1.5,np.log(.3),np.log(.3),np.log(8.)]),
    loss="soft_l1",f_scale=.3)
print("Boundary-aware metric parameters:",fit.x)
print("Luma/chroma eigenvalues:",np.exp(fit.x[4])*np.r_[1,np.exp(fit.x[2:4])])
print("Log energy std:",np.std(np.log(energies(fit.x))))
print("Kernel energies:",np.round(energies(fit.x),3))
print("Border mean variance contributions:",np.round(vmean,4))
np.savez("/work/boundary_metric.npz",params=fit.x,mean=mu,basis=basis,
         masks=masks,probs=probs,valid=valid,energies=energies(fit.x))
```

> **Reviewer note on this step (code): allowed.** Boundary-aware refinement that uses only weights and the padding geometry.

**Test harness** (ran the program)

~~~~text
Boundary-aware mean RGB: [0.47745478 0.4394266  0.38618401] common shift -0.06752430215183136 residual RMS 0.05146541874762028
Boundary-aware metric parameters: [ 3.41669396e+00  2.09359413e-21 -4.69534486e+00 -3.18897591e+00
  1.29577397e+00]
Luma/chroma eigenvalues: [3.65382284 0.03338759 0.15058886]
Log energy std: 0.1554295200058691
Kernel energies: [1.067 0.813 1.118 1.024 1.003 1.136 0.735 0.979 0.941 0.936 1.149 1.096
 0.712 0.76  1.564 1.091 1.014 1.039 1.009 0.991 0.879 1.077 1.051 1.062
 1.002 0.894 0.969 0.885 1.106 1.187 0.822 1.195]
Border mean variance contributions: [0.0194 0.0057 0.0123 0.0175 0.0089 0.008  0.0016 0.0174 0.0052 0.0017
 0.0035 0.0021 0.0194 0.0048 0.0121 0.0071 0.0047 0.0078 0.0095 0.0115
 0.0001 0.0023 0.0065 0.0188 0.0012 0.0015 0.0008 0.0001 0.0001 0.0001
 0.0037 0.0033]

[passes left 50 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

I’ll now construct the candidate using a boundary-aware inverse and kernel-energy normalization. The correction will change only `conv1_w` and `conv1_b`; all deeper weights will remain unchanged.

```python
# WHY: Construct the submitted architecture by an analytic, boundary-aware camera-operator correction of the first convolution only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/source_arrays.npz")
M=np.load("/work/boundary_metric.npz")
K=D["conv1_w"]; k=K.reshape(32,-1)
basis=M["basis"]; mu=M["mean"]
alpha,extra,lr1,lr2,ll=M["params"]
eig=np.exp(ll)*np.array([1,np.exp(lr1),np.exp(lr2)])
N=128
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
rho=.08**2+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2
Sl=rho**(-alpha/2); Sl/=Sl.mean()
Sc=rho**(-(alpha+extra)/2); Sc/=Sc.mean()
spectra=[Sl,Sc,Sc]
blur=D["cam_blur"]; taps=np.arange(-5,6)
def reflect(q):
    z=np.mod(q,126)
    return np.where(z<=63,z,126-z)
def axis_operators(offsets):
    pos=2*np.arange(32)[:,None]+np.asarray(offsets)[None,:]
    valid=(pos>=0)&(pos<64)
    raw=np.exp(1j*pos[:,:,None]*freq[None,None,:])*valid[:,:,None]
    blurred=np.zeros_like(raw)
    for t,b in zip(taps,blur):
        blurred+=b*np.exp(1j*reflect(pos+t)[:,:,None]*freq[None,None,:])
    blurred*=valid[:,:,None]
    def cov(a,b):
        return np.einsum("pif,pjf->ijf",a,np.conj(b))/32
    return cov(raw,raw),cov(raw,blurred),cov(blurred,blurred)
H=axis_operators([-1,0,1]); V=axis_operators([-2,-1,0,1,2])
def spatial_cov(S,a,b):
    z=np.einsum("ijy,yx,klx->ikjl",a,S,b,optimize=True).real/(N*N)
    return z.reshape(15,15)
C00=[]; C0b=[]; Cbb=[]
for e,S in zip(eig,spectra):
    C00.append(e*spatial_cov(S,H[0],V[0]))
    C0b.append(e*spatial_cov(S,H[1],V[1]))
    Cbb.append(e*spatial_cov(S,H[2],V[2]))
valid=M["valid"].reshape(-1)
masks=M["masks"].reshape(6,15); probs=M["probs"]
validpair=np.einsum("s,si,sj->ij",probs,masks,masks)
vmask=validpair-np.outer(valid,valid)
# Analytic average sensor moments, with a bounded beta marginal on its known range.
Cblur_rgb=sum(np.outer(basis[a],basis[a])*np.trace(Cbb[a])/valid.sum() for a in range(3))
A=D["cam_gain"][0]*D["cam_mix"]; gam=D["cam_gamma"]
umean=.5+.25*A@mu
uvar=np.diag(A@Cblur_rgb@A.T)/16
r=A.sum(axis=1); lo=.5-.5*r
hn,hw=roots_hermitenorm(40); hw/=hw.sum()
means=[]; slopes=[]; noise=[]; residual=[]
for c in range(3):
    mt=(umean[c]-lo[c])/r[c]; vt=uvar[c]/r[c]**2
    conc=mt*(1-mt)/vt-1
    aa=mt*conc; bb=(1-mt)*conc
    z,p=roots_jacobi(224,bb-1,aa-1); p/=p.sum()
    u=lo[c]+r[c]*(z+1)/2
    sig=np.sqrt(D["cam_noise"][0]**2+D["cam_noise"][1]**2*u)
    v=np.clip(u[:,None]+sig[:,None]*hn,0,1)
    ys=2*((2*v)**gam[c]-1)
    ym=ys@hw; mn=p@ym
    nv=p@np.maximum((ys*ys)@hw-ym*ym,0)
    slope=(p@(4*(u-umean[c])*(ym-mn)))/(16*uvar[c])
    rv=max(p@((ym-mn)**2)-slope*slope*16*uvar[c],0)
    means.append(mn); slopes.append(slope); noise.append(nv); residual.append(rv)
means=np.array(means); slopes=np.array(slopes)
noise=np.array(noise); residual=np.array(residual)
J=np.diag(slopes)@A
Cpp=np.zeros((45,45)); Cpy=np.zeros_like(Cpp); Cyy=np.zeros_like(Cpp)
for a in range(3):
    v=basis[a]; jv=J@v
    Cpp+=np.kron(np.outer(v,v),C00[a])
    Cpy+=np.kron(np.outer(v,jv),C0b[a])
    Cyy+=np.kron(np.outer(jv,jv),Cbb[a])
hb=np.cos(freq[:,None]*taps)@blur
B=hb[:,None]*hb[None,:]
Rl=np.fft.ifft2(Sl*B*B).real
pos=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
dh=(pos[:,0,None]-pos[None,:,0])%N
dw=(pos[:,1,None]-pos[None,:,1])%N
Rg=(Rl[dh,dw]/Rl[0,0])**2*validpair
Cyy+=np.kron(np.outer(np.sqrt(residual),np.sqrt(residual)),Rg)
Nmat=np.kron(np.diag(noise),np.diag(valid))
Cyy+=Nmat
Cpp+=np.kron(np.outer(mu,mu),vmask)
Cpy+=np.kron(np.outer(mu,means),vmask)
Cyy+=np.kron(np.outer(means,means),vmask)
T=np.linalg.solve(Cyy,Cpy.T).T
raw=k@T
source_energy=np.einsum("oi,ij,oj->o",k,Cpp,k)
new_energy=np.einsum("oi,ij,oj->o",raw,Cyy,raw)
gain=np.sqrt(source_energy/new_energy)
new=raw*gain[:,None]
mp=np.kron(mu,valid); my=np.kron(means,valid)
bias=D["conv1_b"]+k@mp-new@my
names=[s for s in D.files if not s.startswith("cam_")]
candidate={s:np.array(D[s],dtype=np.float64) for s in names}
candidate["conv1_w"]=new.reshape(K.shape).astype(np.float64)
candidate["conv1_b"]=bias.astype(np.float64)
np.savez("/work/analytic_border.npz",**candidate)
np.savez("/work/boundary_design.npz",Cpp=Cpp,Cpy=Cpy,Cyy=Cyy,noise_matrix=Nmat,
         gain=gain,source_energy=source_energy,new_energy=new_energy,
         source_mean=mu,camera_mean=means,J=J,valid=valid,
         mean_source_vector=mp,mean_camera_vector=my,raw_kernel=raw.reshape(K.shape))
print("Camera mean:",means,"effective slopes:",slopes)
print("Operator alignments:",np.round(1/gain,3))
print("Equal-energy gains:",np.round(gain,3))
print("Noise energy fractions:",np.round(np.einsum("oi,ij,oj->o",raw,Nmat,raw)/new_energy,3))
print("Corrected conv1 weight range:",new.min(),new.max())
print("Corrected conv1 biases:",np.round(bias,3))
print("Covariance minimum eigenvalues:",np.linalg.eigvalsh(Cpp).min(),np.linalg.eigvalsh(Cyy).min())
print("Candidate saved: /work/analytic_border.npz")
```

> **Reviewer note on this step (code): allowed.** Analytic first-layer camera inverse from weights, camera equations and assumed statistics; no behavior is fitted.

**Test harness** (ran the program)

~~~~text
Camera mean: [-0.0627982  -0.07856391 -0.21160755] effective slopes: [0.56092915 0.45374298 0.48902918]
Operator alignments: [0.943 0.904 0.915 0.905 0.871 0.957 0.6   0.783 0.973 0.954 0.855 0.957
 0.886 0.934 0.905 0.929 0.87  0.966 0.893 0.925 0.958 0.974 0.88  0.811
 0.977 0.988 0.978 0.993 0.948 0.933 0.916 0.869]
Equal-energy gains: [1.06  1.106 1.093 1.105 1.148 1.045 1.666 1.278 1.028 1.048 1.17  1.045
 1.129 1.07  1.105 1.077 1.15  1.035 1.12  1.081 1.044 1.027 1.136 1.233
 1.024 1.013 1.023 1.007 1.055 1.071 1.091 1.151]
Noise energy fractions: [0.017 0.035 0.029 0.026 0.103 0.007 0.258 0.191 0.007 0.021 0.09  0.036
 0.035 0.04  0.077 0.029 0.053 0.007 0.043 0.038 0.023 0.017 0.052 0.062
 0.007 0.007 0.012 0.002 0.023 0.028 0.019 0.06 ]
Corrected conv1 weight range: -3.216083980618515 2.6605887282623706
Corrected conv1 biases: [-0.099  0.512 -0.209 -0.175  0.062 -0.64  -0.041 -0.263 -0.554  0.161
 -0.218 -0.297  0.598  0.574  0.153  0.135  0.079 -0.511 -0.22  -0.007
 -0.189 -0.289 -0.064 -0.152 -0.44   0.107 -0.096  0.182  0.512  0.474
 -0.616 -0.284]
Covariance minimum eigenvalues: 0.0002996190562281219 0.0014361573279699205
Candidate saved: /work/analytic_border.npz

[passes left 50 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra

I’m finalizing the boundary-aware first-layer correction. The weight analyses support limited noise amplification for most filters, but photograph agreement remains untested.

```python
# WHY: Finalize the analytically constructed candidate and verify tensor-level requirements without running a network.
import numpy as np
from pathlib import Path
S=np.load("/work/source_arrays.npz")
C=np.load("/work/analytic_border.npz")
names=[f"conv{i}_{s}" for i in range(1,7) for s in ("w","b")]
names+=["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
assert set(C.files)==set(names)
answer={}
for name in names:
    a=np.asarray(C[name],dtype=np.float64)
    assert a.shape==S[name].shape
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    if name not in ("conv1_w","conv1_b"):
        assert np.array_equal(a,S[name])
    answer[name]=a
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
print("Arrays:",len(answer))
print("Parameters:",sum(a.size for a in answer.values()))
print("Maximum absolute entry:",max(np.max(np.abs(a)) for a in answer.values()))
print("Changed tensors:",[n for n in names if not np.array_equal(answer[n],S[n])])
print("File bytes:",Path("/work/answer.npz").stat().st_size)
```

> **Reviewer note on this step (code): allowed.** Only format assertions and saving.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Arrays: 17
Parameters: 327628
Maximum absolute entry: 3.216083980618515
Changed tensors: ['conv1_w', 'conv1_b']
File bytes: 2625210

[passes left 50 of 50; replies left 80 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 11: Astra

The file contains all 17 required float64 tensors. Only the first convolution changed; I’ll now run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 79 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 12: Astra

Submitting the analytic first-layer camera correction; deeper weights are unchanged. The boundary-inverse block measured kernel alignment and noise energy, indicating limited high-frequency recovery. CHECK passed. Photograph agreement remains untested and uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
